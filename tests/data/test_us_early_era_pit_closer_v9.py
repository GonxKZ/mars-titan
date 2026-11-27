"""Offline hermetic tests for Wave-9A-Early US 2000-2013 Pre-XBRL, Bloomberg, ECall & 8-K Closer.

ZERO live network calls. Verifies every strict ML4T Point-in-Time, accounting-identity, and
anti-false-positive invariant:
  1. Official SEC `master.idx` exact `Date_Filed + 1d` parsing & `< 2024` seal rejection.
  2. Fail-closed rejection of unmatched `edgar-corpus` 10-K rows (NEVER `year-01-01` or fiscal end!)
     and accurate fiscal-year-end / auditor-date disambiguation across `Y` vs `Y+1`.
  3. Accounting-identity-verified pre-XBRL 10-K table parsing (both Markdown pipe tables and
     plain-text ASCII tables): scale detection (`in thousands`, `in millions`, `in billions`),
     ascending & descending year-column selection (`<= filing_year`), implied `Liabilities = A - E`,
     and HARD REJECTION of corrupt/violating balance sheets (`|A - (L + E)| / A > 0.12`,
     negative assets, extreme equity/liability ratios, or scale-corrupted sub-items).
  4. Deterministic Loughran-McDonald MD&A + Risk-Factor scoring and strictly causal
     `mda_log_length_delta` (zero lookahead from future filings).
  5. Strict anti-false-positive Bloomberg ticker/entity matching: explicit US exchange tags,
     corporate-name-corroborated parenthetical `(TICKER)`, unambiguous full corporate legal names,
     and strict rejection of stopword tickers (`A`, `ALL`, `FOR`, `GO`, `IS`, `IT`, `US`, `WAY`)
     and foreign parentheticals (`(SH)`, `(MER)`).
  6. Strict `America/New_York` `16:00 ET` close & midnight/date-only `+1` trading day causality,
     earnings call `+1` trading day alignment, SEC 8-K `filed + 1d` alignment, and `< 2024` seal.
  7. Year-by-year Before vs After audit & zero NaN/Inf invariants.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
import pytest

from mars_titan.data.external_multimodal_harvester_sota import (
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _iso_to_epoch_day,
)
from mars_titan.data.us_early_era_pit_closer_v9 import (
    BLOOMBERG_STOPWORD_TICKERS,
    BloombergEntityMatcher,
    Mda10KRecord,
    PreXbrl10KFinancialRecord,
    align_mda_10k_to_panel,
    align_prexbrl_10k_fundamentals_to_panel,
    build_kl3m_byte_decoder,
    compute_early_era_year_by_year_audit,
    decode_kl3m_tokens,
    detect_latest_year_column,
    detect_table_scale,
    extract_doc_latest_anchor_epoch,
    map_ecall_date_plus1_trading_day,
    map_sec_8k_filed_plus1d,
    match_edgar_corpus_filing_date,
    parse_prexbrl_10k_financials,
    parse_sec_master_idx_10k_index,
    score_mda_10k_loughran_mcdonald,
    verify_balance_sheet_accounting_identity,
)
from mars_titan.data.us_historical_pit_harvester_v9 import (
    US_SEC_FUND_CONCEPT_NAMES,
    map_news_timestamp_pit_us,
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
    return dates, np.asarray([_iso_to_epoch_day(d) for d in dates], dtype=np.int32)


# ---------------------------------------------------------------------------
# 1. SEC master.idx Date_Filed + 1d & Fail-Closed edgar-corpus Disambiguation
# ---------------------------------------------------------------------------


def test_master_idx_10k_index_strict_pit_and_2024_seal() -> None:
    lines = [
        "Description: Master Index",
        "CIK|Company Name|Form Type|Date Filed|Filename",
        "--------------------------------------------------------------------------------",
        "320193|APPLE INC|10-K|2008-11-05|edgar/data/320193/0001193125-08-224958.txt",
        "320193|APPLE INC|8-K|2008-10-21|edgar/data/320193/0001193125-08-214000.txt",
        "1099800|EDWARDS LIFESCIENCES|10-K|2008-02-29|edgar/data/1099800/0001047469-08-001956.txt",
        "1099800|EDWARDS LIFESCIENCES|10-K|2009-03-02|edgar/data/1099800/0001047469-09-002037.txt",
        # Sealed >= 2024-01-01 MUST be dropped (and raise when strict_fail_on_2024=True)
        "320193|APPLE INC|10-K|2024-02-01|edgar/data/320193/0000320193-24-000010.txt",
        # 2023-12-31 filed -> available_epoch = 2024-01-01 -> MUST be dropped!
        "320193|APPLE INC|10-K|2023-12-31|edgar/data/320193/0000320193-23-999999.txt",
    ]
    by_accn, by_year, st = parse_sec_master_idx_10k_index(lines, target_ciks={"320193", "1099800"})
    assert st["n_10k_matched"] == 3
    assert st["n_sealed_2024_dropped"] == 2
    aapl = by_accn[("320193", "0001193125-08-224958")]
    assert aapl.filed_epoch == _iso_to_epoch_day("2008-11-05")
    assert aapl.available_epoch == _iso_to_epoch_day("2008-11-06")
    assert aapl.available_epoch < PRE_2024_EPOCH_DAY_LIMIT

    with pytest.raises(SealedHoldoutViolationError):
        parse_sec_master_idx_10k_index(lines, target_ciks={"320193"}, strict_fail_on_2024=True)

    # edgar-corpus FY2008 document for CIK 1099800 says "as of December 31, 2008":
    # MUST match 2009-03-02 (NOT 2008-02-29 which would be 1-year lookahead!)
    doc_fy08 = "Consolidated Balance Sheets as of December 31, 2008 and December 31, 2007."
    m08 = match_edgar_corpus_filing_date("1099800", 2008, doc_fy08, by_year)
    assert m08 is not None
    assert m08.filed_epoch == _iso_to_epoch_day("2009-03-02")
    assert m08.available_epoch == _iso_to_epoch_day("2009-03-03")

    # FAIL CLOSED: unmatched CIK returns None (NEVER fabricates year-01-01!)
    assert match_edgar_corpus_filing_date("9999999", 2008, doc_fy08, by_year) is None

    # FAIL CLOSED: ambiguous CIK with both 2008 & 2009 filings and NO date anchor in text -> None!
    assert (
        match_edgar_corpus_filing_date("1099800", 2008, "No dates mentioned at all.", by_year)
        is None
    )

    # Anchor date extractor ignores far-future debt maturity dates
    assert extract_doc_latest_anchor_epoch(
        "As of December 31, 2005. Senior notes due on December 31, 2015.", 2005
    ) == _iso_to_epoch_day("2005-12-31")


# ---------------------------------------------------------------------------
# 2. Pre-XBRL 10-K Accounting-Identity Table Parser (Markdown + ASCII)
# ---------------------------------------------------------------------------


def test_scale_and_column_year_detection() -> None:
    assert detect_table_scale("(In thousands, except per share data)") == (1e3, 1.0)
    assert detect_table_scale("(Dollars in millions, shares in thousands)") == (1e6, 1e3)
    assert detect_table_scale("($ in billions)") == (1e9, 1e9)
    assert detect_table_scale("Exact dollar amounts") == (1.0, 1.0)

    # Descending columns (2008 | 2007) -> pick column 0 (2008)
    assert detect_latest_year_column([["", "2008", "2007"]], max_allowed_year=2009) == (0, 2008)
    # Ascending columns (2005 | 2006 | 2007 | 2008) -> pick column 3 (2008)
    assert detect_latest_year_column(
        [["", "2005", "2006", "2007", "2008"]], max_allowed_year=2009
    ) == (3, 2008)
    # Never pick future projection column (> filing_year)
    assert detect_latest_year_column(
        [["", "2007", "2008", "2012"]], max_allowed_year=2009
    ) == (1, 2008)


def test_accounting_identity_verification_accepts_clean_and_rejects_corrupt() -> None:
    # Exact identity A = L + E
    ok, err, implied, clean = verify_balance_sheet_accounting_identity(
        {
            "assets": 100_000_000.0,
            "liabilities": 60_000_000.0,
            "stockholders_equity": 40_000_000.0,
            "assets_current": 35_000_000.0,
            "cash_and_cash_equivalents": 12_000_000.0,
            "liabilities_current": 20_000_000.0,
        }
    )
    assert ok and err == pytest.approx(0.0) and not implied
    assert clean["assets"] == pytest.approx(100_000_000.0)
    assert clean["cash_and_cash_equivalents"] == pytest.approx(12_000_000.0)

    # Implied liabilities when missing but A & E clean and 0 < E/A <= 1.0
    ok2, err2, implied2, clean2 = verify_balance_sheet_accounting_identity(
        {
            "assets": 500_000_000.0,
            "liabilities": None,
            "stockholders_equity": 200_000_000.0,
            "liabilities_and_equity": 500_000_000.0,
        }
    )
    assert ok2 and implied2 and err2 == pytest.approx(0.0)
    assert clean2["liabilities"] == pytest.approx(300_000_000.0)

    # REJECT corrupt parse violating |A - (L + E)| / A <= 0.12 (here 50% off!)
    ok_bad1, err_bad1, _, _ = verify_balance_sheet_accounting_identity(
        {"assets": 100_000_000.0, "liabilities": 30_000_000.0, "stockholders_equity": 20_000_000.0}
    )
    assert not ok_bad1 and err_bad1 == pytest.approx(0.5)

    # REJECT negative / tiny / implausible assets (e.g. accidental year number `2008`)
    assert not verify_balance_sheet_accounting_identity(
        {"assets": 2008.0, "liabilities": 1004.0, "stockholders_equity": 1004.0}
    )[0]
    assert not verify_balance_sheet_accounting_identity(
        {"assets": -50_000_000.0, "liabilities": 20_000_000.0, "stockholders_equity": -70_000_000.0}
    )[0]

    # REJECT extreme ratios (Equity/Assets > 1.5 or Liabilities/Assets > 2.5)
    assert not verify_balance_sheet_accounting_identity(
        {
            "assets": 100_000_000.0,
            "liabilities": 280_000_000.0,
            "stockholders_equity": -180_000_000.0,
        }
    )[0]

    # Drop corrupt sub-item (`cash > assets`) while keeping verified core balance sheet
    ok_sub, _, _, clean_sub = verify_balance_sheet_accounting_identity(
        {
            "assets": 100_000_000.0,
            "liabilities": 60_000_000.0,
            "stockholders_equity": 40_000_000.0,
            "cash_and_cash_equivalents": 999_000_000.0,
        }
    )
    assert ok_sub and clean_sub["cash_and_cash_equivalents"] is None


def test_parse_prexbrl_markdown_and_ascii_10k_tables() -> None:
    md_10k = """
CONSOLIDATED BALANCE SHEETS
(In thousands, except per share amounts)
|  | December 31, 2006 | December 31, 2007 |
| --- | --- | --- |
| Cash and cash equivalents | $45,000 | $62,500 |
| Total current assets | 120,000 | 150,000 |
| Total assets | $400,000 | $500,000 |
| Total current liabilities | 80,000 | 95,000 |
| Total liabilities | 220,000 | 260,000 |
| Total stockholders' equity | 180,000 | 240,000 |
| Total liabilities and stockholders' equity | $400,000 | $500,000 |

CONSOLIDATED STATEMENTS OF OPERATIONS
(In thousands, except share amounts)
|  | 2006 | 2007 |
| --- | --- | --- |
| Net revenues | $310,000 | $420,000 |
| Net income | $25,000 | $41,500 |
| Weighted-average shares outstanding | 20,000,000 | 21,500,000 |

CONSOLIDATED STATEMENTS OF CASH FLOWS
(In thousands)
|  | 2006 | 2007 |
| --- | --- | --- |
| Net cash provided by operating activities | $38,000 | $55,000 |
"""
    f_ep = _iso_to_epoch_day("2008-02-28")
    rec = parse_prexbrl_10k_financials(
        md_10k,
        ticker="TEST",
        cik="12345",
        accn="0000012345-08-000001",
        form="10-K",
        filed_epoch=f_ep,
        available_epoch=f_ep + 1,
    )
    assert rec is not None
    idx = {name: i for i, name in enumerate(US_SEC_FUND_CONCEPT_NAMES)}
    # Ascending columns 2006 | 2007 -> MUST pick 2007 column, scaled by 1e3!
    assert rec.fiscal_year == 2007
    assert rec.values[idx["assets"]] == pytest.approx(500_000_000.0)
    assert rec.values[idx["liabilities"]] == pytest.approx(260_000_000.0)
    assert rec.values[idx["stockholders_equity"]] == pytest.approx(240_000_000.0)
    assert rec.values[idx["cash_and_cash_equivalents"]] == pytest.approx(62_500_000.0)
    assert rec.values[idx["revenues"]] == pytest.approx(420_000_000.0)
    assert rec.values[idx["net_income_loss"]] == pytest.approx(41_500_000.0)
    assert rec.values[idx["operating_cash_flow"]] == pytest.approx(55_000_000.0)
    # "except share amounts" -> share scale stays 1.0!
    assert rec.values[idx["common_stock_shares_outstanding"]] == pytest.approx(21_500_000.0)
    assert rec.accounting_identity_error == pytest.approx(0.0)

    # Corrupt balance sheet table MUST be rejected (returns None!)
    corrupt_md = """
CONSOLIDATED BALANCE SHEETS (In thousands)
|  | 2007 | 2006 |
| --- | --- | --- |
| Total assets | $500,000 | $400,000 |
| Total liabilities | $100,000 | $90,000 |
| Total stockholders' equity | $100,000 | $80,000 |
"""
    assert (
        parse_prexbrl_10k_financials(
            corrupt_md,
            ticker="BAD",
            cik="99999",
            accn="0000099999-08-000001",
            form="10-K",
            filed_epoch=f_ep,
            available_epoch=f_ep + 1,
        )
        is None
    )

    # Plain-text SGML <TABLE> with dot-leaders & equity (deficit) label (2000-2003 style)
    ascii_10k = """
CONSOLIDATED BALANCE SHEETS (In millions)
<TABLE>
                                                 2001        2000
Cash and cash equivalents......................$  120      $   95
Total current assets...........................   450         400
Total assets................................... 1,200       1,100
Total current liabilities......................   300         280
Total liabilities..............................   700         650
Stockholders' equity (deficit).................   500         450
</TABLE>
"""
    f_ep2 = _iso_to_epoch_day("2002-03-15")
    rec_ascii = parse_prexbrl_10k_financials(
        ascii_10k,
        ticker="OLD",
        cik="54321",
        accn="0000054321-02-000001",
        form="10-K",
        filed_epoch=f_ep2,
        available_epoch=f_ep2 + 1,
    )
    assert rec_ascii is not None
    assert rec_ascii.values[idx["assets"]] == pytest.approx(1_200_000_000.0)
    assert rec_ascii.values[idx["liabilities"]] == pytest.approx(700_000_000.0)
    assert rec_ascii.values[idx["stockholders_equity"]] == pytest.approx(500_000_000.0)

    # Split two-table Markdown Balance Sheet with `=======` bottom rules inside total cells
    split_md = """
CONSOLIDATED BALANCE SHEETS (In thousands)
|  | 2007 | 2006 |
| --- | --- | --- |
| Total assets | $ 800,000 ======= | $ 720,000 ======= |

LIABILITIES AND SHAREHOLDERS' EQUITY
|  | 2007 | 2006 |
| --- | --- | --- |
| Total liabilities | $ 480,000 ======= | $ 430,000 ======= |
| Total shareholders' equity | $ 320,000 ======= | $ 290,000 ======= |
"""
    rec_split = parse_prexbrl_10k_financials(
        split_md,
        ticker="SPLT",
        cik="77777",
        accn="0000077777-08-000001",
        form="10-K",
        filed_epoch=f_ep,
        available_epoch=f_ep + 1,
    )
    assert rec_split is not None
    assert rec_split.values[idx["assets"]] == pytest.approx(800_000_000.0)
    assert rec_split.values[idx["liabilities"]] == pytest.approx(480_000_000.0)
    assert rec_split.values[idx["stockholders_equity"]] == pytest.approx(320_000_000.0)


def test_prexbrl_and_mda_panel_alignment_strict_pit_and_causal_length_delta() -> None:
    dates, epochs = _make_weekdays("2001-03-01", "2003-06-30")
    f1 = _iso_to_epoch_day("2001-03-15")  # avail 2001-03-16
    f2 = _iso_to_epoch_day("2002-03-14")  # avail 2002-03-15
    rec1 = PreXbrl10KFinancialRecord(
        ticker="IBM",
        cik="51143",
        accn="a1",
        form="10-K",
        filed_epoch=f1,
        available_epoch=f1 + 1,
        fiscal_year=2000,
        scale_used=1e6,
        values=[100e6, 60e6, 40e6, None, None, 10e6, 80e6, 8e6, 12e6, None],
        accounting_identity_error=0.0,
        liabilities_implied=False,
        source="kl3m_10k",
    )
    aligned = align_prexbrl_10k_fundamentals_to_panel(
        {"IBM": [rec1]}, ["IBM"], epochs, max_carry_days=400
    )
    assert aligned["audit"]["n_lookahead_violations"] == 0
    assert aligned["audit"]["n_nan_or_inf"] == 0
    d_filed = dates.index("2001-03-15")
    d_avail = dates.index("2001-03-16")
    # ZERO lookahead on filing date itself; FIRST visible on filed + 1d!
    assert aligned["real_prexbrl_fund_mask"][d_filed, 0] == 0
    assert aligned["real_prexbrl_fund_mask"][d_avail, 0] == 1
    assert aligned["fundamentals"][d_avail, 0, 0] == pytest.approx(100e6)
    # After max_carry_days=400 (~May 2002), stale filing expires cleanly!
    assert aligned["real_prexbrl_fund_mask"][-1, 0] == 0

    # MD&A causal length delta: 0.0 on first filing, log(400/200) on second filing (ZERO lookahead!)
    mda1 = Mda10KRecord("IBM", "51143", "a1", f1, f1 + 1, 0.2, 0.01, 0.005, 200, "edgar_corpus")
    mda2 = Mda10KRecord("IBM", "51143", "a2", f2, f2 + 1, -0.1, 0.03, 0.015, 400, "edgar_corpus")
    m_al = align_mda_10k_to_panel({"IBM": [mda1, mda2]}, ["IBM"], epochs, max_carry_days=460)
    assert m_al["audit"]["n_lookahead_violations"] == 0
    assert m_al["mda_observed_mask"][d_filed, 0] == 0
    assert m_al["mda_observed_mask"][d_avail, 0] == 1
    assert m_al["mda_10k_features"][d_avail, 0, 3] == pytest.approx(0.0)
    d_avail2 = dates.index("2002-03-15")
    assert m_al["mda_10k_features"][d_avail2, 0, 3] == pytest.approx(np.log(2.0), rel=1e-4)

    # Deterministic Loughran-McDonald MD&A scorer sanity
    t_pos, u_pos, l_pos, n_pos = score_mda_10k_loughran_mcdonald(
        "Strong growth profit revenue gain achieved strong improvement " * 10
    )
    t_neg, u_neg, l_neg, n_neg = score_mda_10k_loughran_mcdonald(
        "Litigation lawsuit adverse bankruptcy risk uncertainty uncertain claim " * 10
    )
    assert n_pos >= 60 and n_neg >= 60
    assert t_pos > 0.5 and t_neg < -0.5 and l_neg > l_pos and u_neg > u_pos


# ---------------------------------------------------------------------------
# 3. Bloomberg Anti-False-Positive Entity Matcher & Timestamp Causality
# ---------------------------------------------------------------------------


def test_bloomberg_entity_matcher_blocks_stopwords_and_foreign_tags() -> None:
    tickers = ["A", "ALL", "FOR", "GO", "IS", "IT", "US", "WAY", "AAPL", "GS", "IBM", "TGT", "SH"]
    meta = {
        "A": {"name": "AGILENT TECHNOLOGIES, INC.", "entity_class": "operating_sec_filer"},
        "ALL": {"name": "ALLSTATE CORP", "entity_class": "operating_sec_filer"},
        "FOR": {"name": "FORESTAR GROUP INC.", "entity_class": "operating_sec_filer"},
        "GO": {"name": "GROCERY OUTLET HOLDING CORP.", "entity_class": "operating_sec_filer"},
        "IS": {"name": "IRONSOURCE LTD.", "entity_class": "operating_sec_filer"},
        "IT": {"name": "GARTNER INC", "entity_class": "operating_sec_filer"},
        "US": {"name": "US BANCORP", "entity_class": "operating_sec_filer"},
        "WAY": {"name": "WAYSTAR HOLDING CORP.", "entity_class": "operating_sec_filer"},
        "AAPL": {"name": "Apple Inc.", "entity_class": "operating_sec_filer"},
        "GS": {"name": "GOLDMAN SACHS GROUP INC", "entity_class": "operating_sec_filer"},
        "IBM": {
            "name": "INTERNATIONAL BUSINESS MACHINES CORP",
            "entity_class": "operating_sec_filer",
        },
        "TGT": {"name": "TARGET CORP", "entity_class": "operating_sec_filer"},
        "SH": {"name": "PROSHARES SHORT S&P500", "entity_class": "etf_etn_fund"},
    }
    matcher = BloombergEntityMatcher(tickers, meta)
    for sw in ("A", "ALL", "FOR", "GO", "IS", "IT", "US", "WAY"):
        assert sw in BLOOMBERG_STOPWORD_TICKERS

    # Prose full of English stopword tickers MUST match ZERO tickers!
    assert (
        matcher.match_article(
            "ALL investors GO FOR a new WAY as IT IS clear US markets will see A rally",
            "Even if someone writes (US) or (ALL) or (IT) without corporate names, block it!",
        )
        == []
    )

    # Foreign parenthetical `(SH)` for Shanghai MUST NOT match ProShares ETF `SH`!
    assert (
        matcher.match_article(
            "Hong Kong Short Selling Turnover Recorded 11/15/2012",
            "Shanghai Composite Index (SH) rose 1 percent in Hong Kong trading.",
        )
        == []
    )

    # Explicit US exchange tags match cleanly
    m1 = matcher.match_article("Tech rally led by AAPL:US and NYSE:IBM", "NASDAQ:AAPL rises.")
    assert set(m1) == {tickers.index("AAPL"), tickers.index("IBM")}

    # Corroborated Bloomberg parentheticals match even 1-letter `A` and 2-letter `GS`!
    m2 = matcher.match_article(
        "Agilent Technologies and Goldman Sachs Beat Estimates",
        "Agilent Technologies Inc. (A) and Goldman Sachs Group Inc. (GS) rose in New York.",
    )
    assert set(m2) == {tickers.index("A"), tickers.index("GS")}

    # Unambiguous full corporate name matching works even without a ticker tag
    m3 = matcher.match_article(
        "International Business Machines Announces Cloud Deal",
        "Allstate Corp reported higher quarterly earnings today.",
    )
    assert set(m3) == {tickers.index("IBM"), tickers.index("ALL")}


def test_news_ecall_and_8k_strict_pit_timestamps_and_2024_seal() -> None:
    dates, epochs = _make_weekdays("2011-10-03", "2023-12-29")

    # Bloomberg 15:14:20 UTC = 11:14:20 EDT (< 16:00 ET) -> SAME trading day!
    idx_in, r_in = map_news_timestamp_pit_us("2011-10-06 15:14:20 UTC", epochs)
    assert r_in == "intraday_same_day" and idx_in is not None and dates[idx_in] == "2011-10-06"

    # Bloomberg 20:22:42 UTC = 16:22:42 EDT (>= 16:00 ET) -> NEXT trading day (2011-10-07)!
    idx_ah, r_ah = map_news_timestamp_pit_us("2011-10-06 20:22:42 UTC", epochs)
    assert r_ah == "after_close_plus1d" and idx_ah is not None and dates[idx_ah] == "2011-10-07"

    # Date-only / 00:00:00 UTC -> ALWAYS +1 trading day!
    idx_mid, r_mid = map_news_timestamp_pit_us("2011-10-06 00:00:00 UTC", epochs)
    assert r_mid == "midnight_plus1d" and idx_mid is not None and dates[idx_mid] == "2011-10-07"

    # Earnings call ALWAYS maps to +1 trading day strictly AFTER call_date!
    idx_ec, r_ec = map_ecall_date_plus1_trading_day("2011-10-06 14:45:00", epochs)
    assert (
        r_ec == "ecall_plus1_trading_day"
        and idx_ec is not None
        and dates[idx_ec] == "2011-10-07"
    )
    # Friday call -> Monday next trading day
    idx_fri, _ = map_ecall_date_plus1_trading_day("2011-10-07", epochs)
    assert idx_fri is not None and dates[idx_fri] == "2011-10-10"
    # Post-2024 earnings call (like Rogersurf 2024-02-15) -> STRICTLY DROPPED!
    idx_24, r_24 = map_ecall_date_plus1_trading_day("2024-02-15", epochs)
    assert idx_24 is None and r_24 == "sealed_2024_dropped"
    with pytest.raises(SealedHoldoutViolationError):
        map_ecall_date_plus1_trading_day("2024-02-15", epochs, strict_fail_on_2024=True)

    # SEC 8-K knowledge_date aligned strictly filed_date + 1d & < 2024 seal
    idx_8k, r_8k = map_sec_8k_filed_plus1d(
        datetime.datetime(2011, 10, 6, 11, 30, 0, tzinfo=datetime.UTC), epochs
    )
    assert r_8k == "filed_plus1d" and idx_8k is not None and dates[idx_8k] == "2011-10-07"
    assert map_sec_8k_filed_plus1d("2023-12-31T10:00:00Z", epochs) == (None, "sealed_2024_dropped")
    with pytest.raises(SealedHoldoutViolationError):
        map_sec_8k_filed_plus1d("2024-01-01T00:00:00Z", epochs, strict_fail_on_2024=True)


def test_kl3m_pure_python_byte_decoder_roundtrip() -> None:
    # Minimal ByteLevel BPE tokenizer JSON with space (`Ġ` -> 0x20) and newline (`Ċ` -> 0x0A)
    tok_doc = {
        "model": {"type": "BPE", "vocab": {"Total": 0, "Ġassets": 1, "Ċ": 2, "100": 3}},
        "added_tokens": [],
    }
    id2b = build_kl3m_byte_decoder(json.dumps(tok_doc).encode("utf-8"))
    assert decode_kl3m_tokens([0, 1, 2, 3], id2b) == "Total assets\n100"


def test_early_era_year_by_year_audit_before_vs_after() -> None:
    dates = ["2005-06-01", "2005-06-02", "2010-06-01", "2010-06-02"]
    tickers = ["AAPL", "SPY"]
    act = np.ones((4, 2), dtype=bool)
    op = np.asarray([True, False], dtype=bool)
    before_f = np.asarray([[0, 0], [0, 0], [1, 0], [1, 0]], dtype=bool)
    prexbrl_f = np.asarray([[1, 0], [1, 0], [0, 0], [0, 0]], dtype=bool)
    mda = np.asarray([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=bool)
    before_n = np.zeros((4, 2), dtype=bool)
    bb = np.asarray([[0, 0], [1, 0], [1, 0], [0, 0]], dtype=bool)
    ec = np.asarray([[0, 0], [0, 0], [1, 0], [0, 0]], dtype=bool)
    s8k = np.asarray([[1, 0], [0, 0], [0, 0], [1, 0]], dtype=bool)

    yby = compute_early_era_year_by_year_audit(
        session_dates=dates,
        tickers=tickers,
        active_mask=act,
        operating_stock_mask=op,
        before_fund_mask=before_f,
        prexbrl_fund_mask=prexbrl_f,
        mda_10k_mask=mda,
        before_news_mask=before_n,
        bloomberg_mask=bb,
        ecall_mask=ec,
        sec_8k_mask=s8k,
    )
    assert yby["by_year"]["2005"]["operating_fund_before_pct"] == 0.0
    assert yby["by_year"]["2005"]["operating_fund_after_union_pct"] == 100.0
    assert yby["by_year"]["2005"]["mda_10k_operating_pct"] == 100.0
    assert yby["by_year"]["2005"]["bloomberg_news_pct"] == 25.0
    assert yby["n_tickers_prexbrl_fund"] == 1
    assert yby["n_tickers_sec_8k"] == 1


def test_w9f_p2_accounting_nan_le_and_tz_aware_bloomberg_timestamp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regressions for Wave-9F P2 polish: non-finite L+E fail-closed & tz-aware Bloomberg UTC."""
    import shutil
    from zoneinfo import ZoneInfo

    import pyarrow as pa
    import pyarrow.parquet as pq

    import mars_titan.data.us_early_era_pit_closer_v9 as mod

    # 1) Explicit non-finite liabilities_and_equity MUST fail closed in BOTH Case 1 and Case 2!
    for bad_le in (float("nan"), float("inf"), float("-inf")):
        ok_c1, _, _, out_c1 = verify_balance_sheet_accounting_identity(
            {
                "assets": 100_000_000.0,
                "liabilities": 60_000_000.0,
                "stockholders_equity": 40_000_000.0,
                "liabilities_and_equity": bad_le,
            }
        )
        assert not ok_c1 and out_c1 == {}
        ok_c2, _, _, out_c2 = verify_balance_sheet_accounting_identity(
            {
                "assets": 100_000_000.0,
                "liabilities": None,
                "stockholders_equity": 40_000_000.0,
                "liabilities_and_equity": bad_le,
            }
        )
        assert not ok_c2 and out_c2 == {}

    # 2) _harvest_bloomberg_financial_news converts tz-aware non-UTC datetime via .astimezone(UTC)
    dates, epochs = _make_weekdays("2011-10-03", "2023-12-29")
    ny_tz = ZoneInfo("America/New_York")
    # 16:22:42 EDT (UTC-4) == 20:22:42 UTC (AFTER 16:00 ET close -> MUST map to 2011-10-07!)
    # Without .astimezone(UTC), naive strftime would label it 16:22:42 UTC = 12:22 EDT (lookahead!)
    dt_after_close_edt = datetime.datetime(2011, 10, 6, 16, 22, 42, tzinfo=ny_tz)
    # 2023-12-31 20:00:00 EST (UTC-5) == 2024-01-01 01:00:00 UTC -> MUST be sealed & dropped!
    dt_sealed_est = datetime.datetime(2023, 12, 31, 20, 0, 0, tzinfo=ny_tz)

    src_pq = tmp_path / "src_bloomberg_tz.parquet"
    tbl = pa.table(
        {
            "Headline": [
                "Apple Beats Quarterly Profit Estimates NASDAQ:AAPL",
                "Apple New Year Outlook NASDAQ:AAPL",
            ],
            "Date": pa.array(
                [dt_after_close_edt, dt_sealed_est],
                type=pa.timestamp("us", tz="America/New_York"),
            ),
            "Article": [
                "Strong profit growth improvement for Apple Inc. (AAPL).",
                "Post-seal 2024 UTC timestamp MUST be dropped.",
            ],
        }
    )
    pq.write_table(tbl, src_pq)

    work_dir = tmp_path / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        mod,
        "_curl_download_file",
        lambda _url, dest, **_kw: shutil.copyfile(src_pq, dest),
    )
    matcher = BloombergEntityMatcher(
        ["AAPL"],
        {"AAPL": {"name": "Apple Inc.", "entity_class": "operating_sec_filer"}},
    )
    counts, _tone, _unc, _neg, st = mod._harvest_bloomberg_financial_news(
        matcher=matcher,
        session_epochs=epochs,
        t_len=len(epochs),
        n_assets=1,
        tmp_dir=work_dir,
    )
    assert st["n_sealed_2024_dropped"] == 1
    assert st["n_after_close_plus1d"] == 1
    assert st["n_intraday_same_day"] == 0
    assert counts[dates.index("2011-10-06"), 0] == 0
    assert counts[dates.index("2011-10-07"), 0] == 1
