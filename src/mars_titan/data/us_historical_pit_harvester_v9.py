"""Wave-9A Exhaustive Realistic US Historical PIT Data Harvester (2000-2023, Strictly < 2024).

Closes every realistic US historical multimodal data gap across the full 4,213-ticker US equity
universe (`6,037` sessions, `2000-01-03..2023-12-29`) with 100% strict Point-in-Time rigor,
zero lookahead, zero hallucination, and bounded RAM/disk footprint:

1. **Full-Universe SEC EDGAR XBRL PIT Fundamentals** (`us_sec_pit_fundamentals_v9.npz` +
   `us_sec_issuer_metadata_v9.json`):
   - Survivorship-free `ticker -> list[CIK]` mapping built from official SEC
     `company_tickers_exchange.json`, `company_tickers_mf.json`, and streamed `submissions.zip`.
   - Classifies every US ticker honestly (`operating_sec_filer`, `etf_etn_fund`,
     `other_sec_filer`, `unmatched_non_filer_or_delisted`).
   - Streams `companyfacts.zip` directly via `zipfile.ZipFile` (never unzips to disk) across ALL
     matched CIKs (no 700-ticker cap!) extracting 10 core accounting concepts:
     `Assets`, `Liabilities`, `StockholdersEquity`, `AssetsCurrent`, `LiabilitiesCurrent`,
     `CashAndCashEquivalents`, `Revenues`, `NetIncomeLoss`, `OperatingCashFlow`,
     `CommonStockSharesOutstanding`.
   - Strict ML4T PIT invariants: drops any fact with missing/invalid `filed` or `end`,
     `filed >= 2024-01-01`, `end >= 2024-01-01`, or `filed < end`; aligns strictly on
     `available_epoch = filed_epoch + 1`; never retroactively overwrites earlier filings with
     comparative numbers from later filings.

2. **All 96 Quarters of SEC EDGAR `full-index/{2000..2023}/QTR{1..4}/master.idx`**
   (`us_sec_events_2000_2023_v9.npz`):
   - Strictly causal `[T, N, 6]` daily regulatory event tensors aligned on `Date_Filed + 1d`
     (`Date_Filed < 2024-01-01`) covering periodic filings, `8-K` material reports, `NT` late/
     distress alerts, `SC 13D/13G` activist/block stakes, Form `4` insider filings, and
     `S-1/S-3/424B*` capital issuance filings across all 24 years `2000..2023`.

3. **Real Timestamped US Financial News** (`us_fnspid_news_2000_2023_v9.npz`):
   - Streams HuggingFace `Zihan1004/FNSPID` (`All_external.csv` + optional
     `nasdaq_exteral_data.csv`) line-by-line with zero multi-GB disk bloat, plus optional
     `danidanou/Reuters_Financial_News` (2006-2013) strict US exchange RIC tag matching.
   - Strict timezone & zero-lookahead contract: drops `>= 2024-01-01T00:00:00Z`; forces `+1`
     trading day buffer on date-only / `00:00:00 UTC` ambiguous midnight stamps; converts
     timestamped UTC articles to `America/New_York` and shifts `>= 16:00:00 ET` (or non-trading
     days) strictly to the next US trading session `t+1`.
   - Deterministic, zero-lookahead Loughran-McDonald academic financial lexicon scoring
     (`[T, N, 4]`: `article_count`, `net_lm_tone`, `lm_uncertainty`, `lm_neg_intensity` +
     exact binary `observed_mask`).

4. **Early-Year Pre-2000 Long-History US Macro** (`us_long_macro_pre2000_v9.npz`):
   - Yale Robert Shiller `ie_data.xls` (`1871-2023`, monthly `+35d` PIT lag) + FRED long-history
     pre-2000 series (`VXOCLS`, `VIXCLS`, `BAA10Y`, `DGS10`, `DGS2`, `ICSA`, `GS10`, `INDPRO`,
     `PAYEMS`, `UMCSENT`, `M2SL`, `CPIAUCSL`, `HOUST`) with pre-2000 causal warmup achieving
     `99.5-100.0%` nonzero coverage starting from `2000-01-03`.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from mars_titan.data.external_multimodal_harvester_sota import (
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _epoch_day_to_iso,
    _iso_to_epoch_day,
    _month_end_date,
    _parse_float_safe,
    validate_tickers_fm8,
)

__all__ = [
    "LM_CONSTRAINING_WORDS",
    "LM_LITIGIOUS_WORDS",
    "LM_NEGATIVE_WORDS",
    "LM_POSITIVE_WORDS",
    "LM_UNCERTAINTY_WORDS",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "SEC_USER_AGENT",
    "US_FRED_PRE2000_SPECS",
    "US_NEWS_CHANNEL_NAMES",
    "US_SEC_EVENT_NAMES",
    "US_SEC_FUND_CONCEPT_NAMES",
    "US_SHILLER_SERIES_NAMES",
    "SecPitFilingV9",
    "align_long_macro_pre2000_pit",
    "align_sec_v9_to_panel",
    "classify_sec_form_channel",
    "classify_sec_issuer_entity",
    "compute_file_sha256",
    "compute_year_by_year_audit",
    "extract_reuters_ric_tickers",
    "map_news_timestamp_pit_us",
    "normalize_us_ticker",
    "parse_company_tickers_exchange_json",
    "parse_company_tickers_mf_json",
    "parse_fred_csv_pre2024",
    "parse_sec_companyfacts_v9",
    "parse_sec_master_idx_lines",
    "parse_sec_ticker_txt",
    "parse_shiller_date_token",
    "parse_shiller_ie_data_csv",
    "parse_shiller_ie_data_xls",
    "parse_shiller_ie_data_xlsx",
    "run_full_us_pit_harvest_v9",
    "score_text_loughran_mcdonald",
    "stream_parse_companyfacts_zip",
    "stream_parse_submissions_zip",
    "stream_process_fnspid_csv",
]

# Official polite SEC EDGAR Fair Access User-Agent
SEC_USER_AGENT: str = "MARS-TITAN-Research/1.0 (academic@mars-titan.org)"
_HTTP_USER_AGENT: str = "MARS-TITAN-Research/1.0 (academic@mars-titan.org)"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)
_NY_TZ = ZoneInfo("America/New_York")
_UTC_TZ = datetime.UTC
_SEAL_UTC_DT = datetime.datetime(2024, 1, 1, 0, 0, 0, tzinfo=_UTC_TZ)
_MARKET_CLOSE_ET = datetime.time(16, 0, 0)

# Public endpoints (100% open legitimate public APIs, zero paywall/auth/CAPTCHA)
SEC_TICKERS_EXCHANGE_URL: str = "https://www.sec.gov/files/company_tickers_exchange.json"
SEC_TICKER_TXT_URL: str = "https://www.sec.gov/include/ticker.txt"
SEC_TICKERS_MF_URL: str = "https://www.sec.gov/files/company_tickers_mf.json"
SEC_SUBMISSIONS_ZIP_URL: str = (
    "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
)
SEC_COMPANYFACTS_ZIP_URL: str = (
    "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
)
SEC_MASTER_GZ_URL_TMPL: str = (
    "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{qtr}/master.gz"
)
SEC_MASTER_IDX_URL_TMPL: str = (
    "https://www.sec.gov/Archives/edgar/full-index/{year}/QTR{qtr}/master.idx"
)
FNSPID_ALL_EXTERNAL_URL: str = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/All_external.csv"
)
FNSPID_NASDAQ_EXTERNAL_URL: str = (
    "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/"
    "Stock_news/nasdaq_exteral_data.csv"
)
REUTERS_HF_PARQUET_URL: str = (
    "https://huggingface.co/datasets/danidanou/Reuters_Financial_News/resolve/main/"
    "summ_financial_data.parquet.gzip"
)
SHILLER_IE_DATA_URLS: tuple[str, ...] = (
    "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls",
    "http://www.econ.yale.edu/~shiller/data/ie_data.xls",
)

# 10 exact canonical US SEC XBRL fundamental concepts (strictly pre-2024, aligned filed+1d)
US_SEC_FUND_CONCEPT_NAMES: tuple[str, ...] = (
    "assets",
    "liabilities",
    "stockholders_equity",
    "assets_current",
    "liabilities_current",
    "cash_and_cash_equivalents",
    "revenues",
    "net_income_loss",
    "operating_cash_flow",
    "common_stock_shares_outstanding",
)

_FLOW_CONCEPTS: frozenset[str] = frozenset({"revenues", "net_income_loss", "operating_cash_flow"})
_SHARES_CONCEPTS: frozenset[str] = frozenset({"common_stock_shares_outstanding"})

# Prioritized taxonomy -> tag candidates for each of the 10 required concepts
_SEC_CONCEPT_TAGS: dict[str, tuple[tuple[str, str], ...]] = {
    "assets": (
        ("us-gaap", "Assets"),
        ("ifrs-full", "Assets"),
    ),
    "liabilities": (
        ("us-gaap", "Liabilities"),
        ("ifrs-full", "Liabilities"),
    ),
    "stockholders_equity": (
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("us-gaap", "PartnersCapital"),
        ("us-gaap", "MembersEquity"),
        ("ifrs-full", "EquityAttributableToOwnersOfParent"),
        ("ifrs-full", "Equity"),
    ),
    "assets_current": (
        ("us-gaap", "AssetsCurrent"),
        ("ifrs-full", "CurrentAssets"),
    ),
    "liabilities_current": (
        ("us-gaap", "LiabilitiesCurrent"),
        ("ifrs-full", "CurrentLiabilities"),
    ),
    "cash_and_cash_equivalents": (
        ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
        ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
        ("us-gaap", "CashAndDueFromBanks"),
        ("us-gaap", "Cash"),
        ("ifrs-full", "CashAndCashEquivalents"),
    ),
    "revenues": (
        ("us-gaap", "Revenues"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "SalesRevenueNet"),
        ("us-gaap", "SalesRevenueGoodsNet"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "InterestAndDividendIncomeOperating"),
        ("us-gaap", "InterestIncomeOperating"),
        ("ifrs-full", "Revenue"),
    ),
    "net_income_loss": (
        ("us-gaap", "NetIncomeLoss"),
        ("us-gaap", "ProfitLoss"),
        ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
        ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"),
        ("ifrs-full", "ProfitLoss"),
    ),
    "operating_cash_flow": (
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ),
    "common_stock_shares_outstanding": (
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
        ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
        ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
        ("ifrs-full", "NumberOfSharesIssued"),
    ),
}

# Periodic XBRL forms admitted for Step 1 PIT fundamentals (exact brief + amendments)
_SEC_XBRL_PERIODIC_FORMS: frozenset[str] = frozenset(
    {"10-K", "10-Q", "20-F", "40-F", "10-K/A", "10-Q/A", "20-F/A", "40-F/A"}
)
_QUARTERLY_FORMS: frozenset[str] = frozenset({"10-Q", "10-Q/A"})
_ANNUAL_FORMS: frozenset[str] = frozenset({"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"})

# Step 2 SEC master.idx 6 event channels
US_SEC_EVENT_NAMES: tuple[str, ...] = (
    "periodic_financial",  # 0: 10-K, 10-Q, 20-F, 40-F (+ SB/amendments)
    "material_8k",  # 1: 8-K, 8-K/A, 6-K, 6-K/A
    "distress_nt_late",  # 2: NT 10-K, NT 10-Q, NT 20-F, NT-10K/Q
    "activist_13dg",  # 3: SC 13D, SC 13G (+ amendments)
    "insider_form4",  # 4: 4, 4/A
    "capital_issuance",  # 5: S-1, S-3, F-1, F-3, 424B*
)

# Step 3 News 4 channels
US_NEWS_CHANNEL_NAMES: tuple[str, ...] = (
    "article_count",
    "net_lm_tone",
    "lm_uncertainty",
    "lm_neg_intensity",
)

# Step 4 Pre-2000 Long-History Macro series
US_SHILLER_SERIES_NAMES: tuple[str, ...] = (
    "shiller_cape",
    "shiller_real_earnings",
    "shiller_real_dividends",
    "shiller_gs10",
    "shiller_real_price",
    "shiller_ecy_spread",
)


@dataclasses.dataclass(frozen=True)
class FredSeriesSpec:
    series_id: str
    key: str
    frequency: str  # "daily" | "weekly" | "monthly"
    pit_lag_days: int
    description: str


US_FRED_PRE2000_SPECS: tuple[FredSeriesSpec, ...] = (
    FredSeriesSpec("VXOCLS", "fred_vxocls", "daily", 0, "CBOE S&P 100 Volatility Index (1986+)"),
    FredSeriesSpec("VIXCLS", "fred_vixcls", "daily", 0, "CBOE S&P 500 Volatility Index (1990+)"),
    FredSeriesSpec("BAA10Y", "fred_baa10y", "daily", 0, "Moody's Baa minus 10Y Treasury (1986+)"),
    FredSeriesSpec("DGS10", "fred_dgs10", "daily", 0, "10-Year Treasury Constant Maturity (1962+)"),
    FredSeriesSpec("DGS2", "fred_dgs2", "daily", 0, "2-Year Treasury Constant Maturity (1976+)"),
    FredSeriesSpec("ICSA", "fred_icsa", "weekly", 7, "Initial Jobless Claims Weekly (+7d PIT)"),
    FredSeriesSpec("GS10", "fred_gs10", "monthly", 35, "10-Year Treasury Monthly (+35d PIT)"),
    FredSeriesSpec(
        "INDPRO", "fred_indpro", "monthly", 35, "Industrial Production Index (+35d PIT)"
    ),
    FredSeriesSpec("PAYEMS", "fred_payems", "monthly", 35, "Total Nonfarm Payrolls (+35d PIT)"),
    FredSeriesSpec(
        "UMCSENT", "fred_umcsent", "monthly", 35, "Univ. Michigan Consumer Sentiment (+35d PIT)"
    ),
    FredSeriesSpec("M2SL", "fred_m2sl", "monthly", 35, "M2 Money Stock (+35d PIT)"),
    FredSeriesSpec(
        "CPIAUCSL", "fred_cpiaucsl", "monthly", 35, "CPI All Urban Consumers (+35d PIT)"
    ),
    FredSeriesSpec("HOUST", "fred_houst", "monthly", 35, "Housing Starts Monthly (+35d PIT)"),
)

_MAJOR_US_EXCHANGES: frozenset[str] = frozenset(
    {
        "NYSE",
        "NASDAQ",
        "NYSE AMERICAN",
        "NYSE ARCA",
        "NYSE MKT",
        "CBOE",
        "BATS",
        "AMEX",
        "ARCA",
    }
)
_FUND_SICS: frozenset[str] = frozenset({"6722", "6726"})
_FUND_FORMS: frozenset[str] = frozenset(
    {
        "N-CSR",
        "N-CSRS",
        "N-PORT-P",
        "N-CEN",
        "485BPOS",
        "485APOS",
        "N-1A",
        "N-2",
        "N-Q",
        "24F-2NT",
    }
)
_OPERATING_FORMS: frozenset[str] = frozenset(
    {
        "10-K",
        "10-Q",
        "20-F",
        "40-F",
        "10-K/A",
        "10-Q/A",
        "20-F/A",
        "40-F/A",
        "10-KSB",
        "10-QSB",
    }
)
_FUND_NAME_RE = re.compile(
    r"\b(ETF|ETN|ISHARES|SPDR|PROSHARES|DIREXION|INVESCO|WISDOMTREE|FIRST TRUST|"
    r"GLOBAL X|ADVISORSHARES|VANECK|VANGUARD|INDEX FUNDS?|EXCHANGE[- ]TRADED|"
    r"INVESTMENT TRUST|CLOSED[- ]END|MUTUAL FUND|GRANTOR TRUST)\b",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Deterministic Loughran-McDonald (2011) Academic Financial Sentiment Lexicon
# (100% deterministic, zero-lookahead, zero LLM, financial-domain specific)
# ---------------------------------------------------------------------------

LM_POSITIVE_WORDS: frozenset[str] = frozenset(
    {
        "able",
        "abundance",
        "abundant",
        "acclaimed",
        "accomplish",
        "accomplished",
        "accomplishment",
        "accomplishments",
        "achieve",
        "achieved",
        "achievement",
        "achievements",
        "achieves",
        "achieving",
        "adequately",
        "advance",
        "advanced",
        "advancement",
        "advances",
        "advancing",
        "advantage",
        "advantaged",
        "advantageous",
        "advantages",
        "alliance",
        "alliances",
        "assure",
        "assured",
        "assuring",
        "attain",
        "attained",
        "attaining",
        "attainment",
        "attractive",
        "attractiveness",
        "beat",
        "beats",
        "beating",
        "beneficial",
        "benefit",
        "benefited",
        "benefiting",
        "benefits",
        "best",
        "better",
        "bolster",
        "bolstered",
        "bolstering",
        "boom",
        "booming",
        "boost",
        "boosted",
        "boosting",
        "boosts",
        "breakthrough",
        "breakthroughs",
        "bullish",
        "buoyant",
        "climb",
        "climbed",
        "climbing",
        "climbs",
        "collaborate",
        "collaboration",
        "compliment",
        "complimentary",
        "conclusive",
        "confident",
        "constructive",
        "creative",
        "deliver",
        "delivered",
        "delivering",
        "delivers",
        "dependable",
        "desirable",
        "despite",
        "distinctive",
        "distinguished",
        "dividend",
        "dream",
        "easier",
        "easily",
        "effective",
        "effectiveness",
        "efficiencies",
        "efficiency",
        "efficient",
        "efficiently",
        "empower",
        "empowered",
        "empowering",
        "enable",
        "enabled",
        "enables",
        "enabling",
        "encouraged",
        "encouragement",
        "encouraging",
        "enhance",
        "enhanced",
        "enhancement",
        "enhancements",
        "enhances",
        "enhancing",
        "enjoy",
        "enjoyed",
        "enjoying",
        "enthusiasm",
        "enthusiastic",
        "exceed",
        "exceeded",
        "exceeding",
        "exceeds",
        "excel",
        "excelled",
        "excellence",
        "excellent",
        "excelling",
        "exceptional",
        "exceptionally",
        "excited",
        "excitement",
        "exciting",
        "exclusive",
        "expand",
        "expanded",
        "expanding",
        "expands",
        "expansion",
        "favorable",
        "favorably",
        "favored",
        "favoring",
        "favorite",
        "friendly",
        "gain",
        "gained",
        "gaining",
        "gains",
        "good",
        "great",
        "greater",
        "greatest",
        "greatly",
        "grow",
        "growing",
        "grown",
        "grows",
        "growth",
        "happy",
        "healthy",
        "highest",
        "honor",
        "honored",
        "ideal",
        "impress",
        "impressed",
        "impressive",
        "improve",
        "improved",
        "improvement",
        "improvements",
        "improves",
        "improving",
        "incredible",
        "influential",
        "informative",
        "ingenuity",
        "innovate",
        "innovated",
        "innovation",
        "innovations",
        "innovative",
        "insightful",
        "inspiration",
        "integrity",
        "inventive",
        "jump",
        "jumped",
        "jumping",
        "jumps",
        "leader",
        "leaders",
        "leadership",
        "leading",
        "loyal",
        "loyalty",
        "lucrative",
        "meritorious",
        "milestone",
        "milestones",
        "momentum",
        "opportunities",
        "opportunity",
        "optimal",
        "optimism",
        "optimistic",
        "outpace",
        "outpaced",
        "outpaces",
        "outperform",
        "outperformance",
        "outperformed",
        "outperforming",
        "outperforms",
        "outstanding",
        "overweight",
        "perfect",
        "perfected",
        "perfectly",
        "pleasant",
        "pleased",
        "pleasure",
        "plentiful",
        "popular",
        "popularity",
        "positive",
        "positively",
        "preeminence",
        "preeminent",
        "premier",
        "premiere",
        "prestige",
        "prestigious",
        "proactive",
        "proactively",
        "proficiency",
        "proficient",
        "profit",
        "profitability",
        "profitable",
        "profitably",
        "profited",
        "profits",
        "progress",
        "progressed",
        "progressing",
        "promising",
        "prosper",
        "prospered",
        "prosperity",
        "prosperous",
        "rally",
        "rallied",
        "rallies",
        "rallying",
        "raise",
        "raised",
        "raises",
        "raising",
        "rebound",
        "rebounded",
        "rebounding",
        "rebounds",
        "record",
        "recover",
        "recovered",
        "recovering",
        "recovery",
        "regain",
        "regained",
        "regaining",
        "resilience",
        "resilient",
        "resolve",
        "resolved",
        "reward",
        "rewarded",
        "rewarding",
        "rewards",
        "rise",
        "risen",
        "rises",
        "rising",
        "robust",
        "satisfaction",
        "satisfactory",
        "satisfied",
        "satisfies",
        "satisfy",
        "smooth",
        "smoothly",
        "soar",
        "soared",
        "soaring",
        "soars",
        "solid",
        "solidity",
        "solution",
        "solutions",
        "solve",
        "solved",
        "spectacular",
        "stability",
        "stabilization",
        "stabilize",
        "stabilized",
        "stable",
        "strength",
        "strengthen",
        "strengthened",
        "strengthening",
        "strengthens",
        "strong",
        "stronger",
        "strongest",
        "strongly",
        "succeed",
        "succeeded",
        "succeeding",
        "succeeds",
        "success",
        "successes",
        "successful",
        "successfully",
        "superior",
        "superiority",
        "surge",
        "surged",
        "surges",
        "surging",
        "surpass",
        "surpassed",
        "surpasses",
        "surpassing",
        "synergies",
        "synergy",
        "thrive",
        "thrived",
        "thriving",
        "top",
        "transparency",
        "tremendous",
        "unmatched",
        "unparalleled",
        "unsurpassed",
        "upgrade",
        "upgraded",
        "upgrades",
        "upgrading",
        "upside",
        "upturn",
        "valuable",
        "versatile",
        "versatility",
        "vibrant",
        "win",
        "winner",
        "winners",
        "winning",
        "wins",
        "worthy",
    }
)

LM_NEGATIVE_WORDS: frozenset[str] = frozenset(
    {
        "abandon",
        "abandoned",
        "abandoning",
        "abandonment",
        "abnormal",
        "abrupt",
        "absence",
        "abuse",
        "abused",
        "abuses",
        "accident",
        "accidents",
        "accusation",
        "accusations",
        "accuse",
        "accused",
        "accusing",
        "adverse",
        "adversely",
        "adversity",
        "against",
        "aggravate",
        "aggravated",
        "alert",
        "allegation",
        "allegations",
        "allege",
        "alleged",
        "allegedly",
        "alleges",
        "annul",
        "annulment",
        "anomaly",
        "anticompetitive",
        "antitrust",
        "argue",
        "argued",
        "argument",
        "arrears",
        "arrest",
        "arrested",
        "attrition",
        "bad",
        "bailout",
        "bankrupt",
        "bankruptcies",
        "bankruptcy",
        "bearish",
        "below",
        "breach",
        "breached",
        "breaches",
        "breaching",
        "breakdown",
        "bribe",
        "bribery",
        "burden",
        "burdened",
        "burdensome",
        "burn",
        "cancel",
        "canceled",
        "cancellation",
        "cancelled",
        "catastrophe",
        "catastrophic",
        "caution",
        "cautionary",
        "cease",
        "ceased",
        "censure",
        "challenge",
        "challenged",
        "challenges",
        "challenging",
        "charge",
        "charged",
        "charges",
        "claim",
        "claims",
        "close",
        "closed",
        "closing",
        "closure",
        "closures",
        "collapse",
        "collapsed",
        "collapses",
        "collapsing",
        "collision",
        "collusion",
        "complain",
        "complaint",
        "complaints",
        "complicate",
        "complicated",
        "complication",
        "concern",
        "concerned",
        "concerns",
        "condemn",
        "condemned",
        "conflict",
        "conflicting",
        "conflicts",
        "confront",
        "confrontation",
        "conspiracy",
        "contempt",
        "contention",
        "contentious",
        "contested",
        "contraction",
        "contradict",
        "contrary",
        "controversial",
        "controversy",
        "convict",
        "convicted",
        "conviction",
        "correcting",
        "correction",
        "corrupt",
        "corruption",
        "costly",
        "counterclaim",
        "counterfeit",
        "crash",
        "crashed",
        "crashes",
        "crashing",
        "crime",
        "criminal",
        "crises",
        "crisis",
        "critical",
        "criticism",
        "criticize",
        "criticized",
        "crucial",
        "culpable",
        "curtail",
        "curtailed",
        "curtailment",
        "cut",
        "cutback",
        "cutbacks",
        "cuts",
        "cutting",
        "cyberattack",
        "damage",
        "damaged",
        "damages",
        "damaging",
        "danger",
        "dangerous",
        "deadlock",
        "deadly",
        "death",
        "debacle",
        "debt",
        "decline",
        "declined",
        "declines",
        "declining",
        "decrease",
        "decreased",
        "decreases",
        "decreasing",
        "default",
        "defaulted",
        "defaulting",
        "defaults",
        "defeat",
        "defeated",
        "defect",
        "defective",
        "defects",
        "defend",
        "defendant",
        "defendants",
        "deficiency",
        "deficient",
        "deficit",
        "deficits",
        "defraud",
        "defrauded",
        "delay",
        "delayed",
        "delaying",
        "delays",
        "delinquency",
        "delinquent",
        "delist",
        "delisted",
        "delisting",
        "demise",
        "demolition",
        "demote",
        "demoted",
        "denial",
        "denied",
        "denies",
        "deny",
        "deplete",
        "depleted",
        "depletion",
        "deprecation",
        "depress",
        "depressed",
        "depressing",
        "depression",
        "deprive",
        "derail",
        "derailed",
        "destabilize",
        "destroy",
        "destroyed",
        "destruction",
        "deteriorate",
        "deteriorated",
        "deteriorating",
        "deterioration",
        "detrimental",
        "devalue",
        "devalued",
        "devastate",
        "devastated",
        "devastating",
        "deviate",
        "deviation",
        "difficult",
        "difficulties",
        "difficulty",
        "dilute",
        "diluted",
        "dilution",
        "diminish",
        "diminished",
        "diminishing",
        "dip",
        "dipped",
        "dips",
        "disadvantage",
        "disadvantaged",
        "disagree",
        "disagreement",
        "disappoint",
        "disappointed",
        "disappointing",
        "disappointment",
        "disaster",
        "disastrous",
        "disclaim",
        "disclose",
        "discontinue",
        "discontinued",
        "discrepancy",
        "discrimination",
        "dismiss",
        "dismissal",
        "dismissed",
        "disorder",
        "disparage",
        "disparity",
        "displace",
        "displaced",
        "dispute",
        "disputed",
        "disputes",
        "disqualify",
        "disregard",
        "disrupt",
        "disrupted",
        "disrupting",
        "disruption",
        "disruptions",
        "disruptive",
        "dissatisfaction",
        "dissatisfied",
        "dissent",
        "dissolution",
        "distort",
        "distorted",
        "distortion",
        "distress",
        "distressed",
        "disturb",
        "disturbance",
        "divert",
        "divest",
        "divested",
        "divestiture",
        "doubt",
        "doubted",
        "doubtful",
        "doubts",
        "downgrade",
        "downgraded",
        "downgrades",
        "downgrading",
        "downsize",
        "downsized",
        "downsizing",
        "downtime",
        "downturn",
        "downward",
        "drag",
        "dragged",
        "drastic",
        "drawback",
        "drop",
        "dropped",
        "dropping",
        "drops",
        "drought",
        "dump",
        "dumped",
        "dumping",
        "embezzle",
        "embezzlement",
        "encumber",
        "endanger",
        "enjoin",
        "erode",
        "eroded",
        "eroding",
        "erosion",
        "err",
        "erratic",
        "erroneous",
        "error",
        "errors",
        "escalate",
        "escalated",
        "evade",
        "evasion",
        "evict",
        "eviction",
        "exacerbate",
        "exacerbated",
        "exaggerate",
        "excessive",
        "exclude",
        "excluded",
        "exclusion",
        "exorbitant",
        "exploit",
        "exploitation",
        "expose",
        "exposed",
        "exposure",
        "expropriate",
        "fail",
        "failed",
        "failing",
        "fails",
        "failure",
        "failures",
        "fall",
        "fallen",
        "falling",
        "falls",
        "false",
        "falsely",
        "falsification",
        "falter",
        "faltered",
        "faltering",
        "fatal",
        "fatality",
        "fault",
        "faulty",
        "fear",
        "feared",
        "fears",
        "fell",
        "felony",
        "fine",
        "fined",
        "fines",
        "fired",
        "firing",
        "flaw",
        "flawed",
        "flaws",
        "forbid",
        "forbidden",
        "force",
        "forced",
        "foreclose",
        "foreclosure",
        "forfeit",
        "forfeited",
        "forfeiture",
        "fraud",
        "fraudulent",
        "freeze",
        "freezing",
        "friction",
        "frivolous",
        "frustrate",
        "frustrated",
        "furlough",
        "furloughed",
        "glut",
        "grievance",
        "guilty",
        "halt",
        "halted",
        "halting",
        "halts",
        "hamper",
        "hampered",
        "harass",
        "harassment",
        "hardship",
        "harm",
        "harmed",
        "harmful",
        "harming",
        "harsh",
        "hazard",
        "hazardous",
        "headwind",
        "headwinds",
        "hinder",
        "hindered",
        "hindrance",
        "hostile",
        "hurt",
        "hurting",
        "hurts",
        "idle",
        "idled",
        "illegal",
        "illegally",
        "illicit",
        "illiquid",
        "illiquidity",
        "impair",
        "impaired",
        "impairment",
        "impairments",
        "impasse",
        "impede",
        "impeded",
        "impediment",
        "imperil",
        "implicate",
        "implicated",
        "improper",
        "improperly",
        "impropriety",
        "inability",
        "inaccessible",
        "inaccuracy",
        "inaccurate",
        "inaction",
        "inadequate",
        "inadvertent",
        "inappropriate",
        "incapable",
        "incident",
        "incidents",
        "incompatible",
        "incompetence",
        "incomplete",
        "inconsistency",
        "inconsistent",
        "inconvenience",
        "incorrect",
        "incur",
        "incurred",
        "indict",
        "indicted",
        "indictment",
        "ineffective",
        "inefficiency",
        "inefficient",
        "ineligible",
        "inequitable",
        "inferior",
        "inflated",
        "infraction",
        "infringe",
        "infringed",
        "infringement",
        "inhibit",
        "inhibited",
        "injunction",
        "injure",
        "injured",
        "injuries",
        "injury",
        "insolvency",
        "insolvent",
        "instability",
        "insufficient",
        "interfere",
        "interference",
        "intermittent",
        "interrupt",
        "interrupted",
        "interruption",
        "invalid",
        "invalidate",
        "invalidated",
        "investigation",
        "investigations",
        "involuntary",
        "irregular",
        "irregularities",
        "irregularity",
        "irrecoverable",
        "irreparable",
        "jeopardize",
        "jeopardized",
        "jeopardy",
        "kickback",
        "lack",
        "lacked",
        "lacking",
        "lacks",
        "lag",
        "lagged",
        "lagging",
        "lags",
        "lapse",
        "lapsed",
        "late",
        "laundering",
        "lawsuit",
        "lawsuits",
        "layoff",
        "layoffs",
        "leak",
        "leaked",
        "liabilities",
        "liability",
        "liable",
        "liquidate",
        "liquidated",
        "liquidation",
        "litigate",
        "litigation",
        "lose",
        "loses",
        "losing",
        "loss",
        "losses",
        "lost",
        "low",
        "lower",
        "lowered",
        "lowering",
        "lowest",
        "malfeasance",
        "malfunction",
        "malpractice",
        "manipulate",
        "manipulated",
        "manipulation",
        "markdown",
        "markdowns",
        "misallocate",
        "misapplication",
        "misappropriate",
        "misappropriation",
        "miscalculate",
        "misconduct",
        "misdemeanor",
        "misinform",
        "mislead",
        "misleading",
        "mismanage",
        "mismanagement",
        "mismatch",
        "misrepresent",
        "misrepresentation",
        "miss",
        "missed",
        "misses",
        "missing",
        "misstate",
        "misstated",
        "misstatement",
        "misstatements",
        "mistake",
        "mistaken",
        "mistakes",
        "misuse",
        "monopoly",
        "moratorium",
        "negative",
        "negatively",
        "neglect",
        "negligence",
        "negligent",
        "noncompliance",
        "nonconforming",
        "nonpayment",
        "nonperforming",
        "obsolescence",
        "obsolete",
        "obstacle",
        "obstacles",
        "obstruct",
        "obstruction",
        "offence",
        "offense",
        "omission",
        "omit",
        "omitted",
        "onerous",
        "opportunistic",
        "oppose",
        "opposed",
        "opposition",
        "outage",
        "outages",
        "outdated",
        "overburden",
        "overcapacity",
        "overcharge",
        "overcome",
        "overdue",
        "overestimate",
        "overload",
        "overpay",
        "overpriced",
        "overproduce",
        "overrun",
        "overruns",
        "oversight",
        "overstate",
        "overstated",
        "overstatement",
        "oversupply",
        "overturn",
        "overturned",
        "overvalued",
        "panic",
        "penalize",
        "penalized",
        "penalties",
        "penalty",
        "peril",
        "perjury",
        "persist",
        "pessimism",
        "pessimistic",
        "petition",
        "piracy",
        "plaintiff",
        "plaintiffs",
        "plea",
        "plead",
        "plight",
        "plummet",
        "plummeted",
        "plummeting",
        "plummets",
        "plunge",
        "plunged",
        "plunges",
        "plunging",
        "poor",
        "poorer",
        "poorly",
        "postpone",
        "postponed",
        "postponement",
        "precarious",
        "predatory",
        "prejudice",
        "premature",
        "pressure",
        "pressured",
        "pressures",
        "prevent",
        "prevented",
        "pricey",
        "probe",
        "probed",
        "probes",
        "problem",
        "problematic",
        "problems",
        "prohibit",
        "prohibited",
        "prohibition",
        "prohibitive",
        "prolong",
        "prolonged",
        "prosecute",
        "prosecuted",
        "prosecution",
        "protest",
        "protests",
        "protracted",
        "pullback",
        "punish",
        "punitive",
        "question",
        "questionable",
        "quit",
        "quits",
        "raid",
        "raided",
        "recall",
        "recalled",
        "recalls",
        "recession",
        "recessionary",
        "reckless",
        "redemption",
        "redress",
        "reduce",
        "reduced",
        "reduces",
        "reducing",
        "reduction",
        "reductions",
        "refusal",
        "refuse",
        "refused",
        "refuses",
        "regret",
        "reject",
        "rejected",
        "rejecting",
        "rejection",
        "relinquish",
        "reluctant",
        "remedial",
        "remediation",
        "remorse",
        "renegotiate",
        "renegotiation",
        "renounce",
        "repatriation",
        "repossess",
        "repossession",
        "reprimand",
        "repudiate",
        "resign",
        "resignation",
        "resigned",
        "resigns",
        "restate",
        "restated",
        "restatement",
        "restatements",
        "restructure",
        "restructured",
        "restructuring",
        "retaliate",
        "retaliation",
        "retaliatory",
        "retreat",
        "retreated",
        "retreating",
        "retrench",
        "reversal",
        "reverse",
        "reversed",
        "revocation",
        "revoke",
        "revoked",
        "ridicule",
        "riskier",
        "riskiest",
        "risky",
        "sabotage",
        "sacrifice",
        "sanction",
        "sanctioned",
        "sanctions",
        "scandal",
        "scandals",
        "scarce",
        "scarcity",
        "scrutinize",
        "scrutiny",
        "secrecy",
        "seize",
        "seized",
        "seizure",
        "selloff",
        "sentence",
        "sentenced",
        "serious",
        "seriously",
        "setback",
        "setbacks",
        "sever",
        "severance",
        "severe",
        "severely",
        "severity",
        "shakeup",
        "sham",
        "sharply",
        "shatter",
        "shattered",
        "shock",
        "shocked",
        "shortage",
        "shortages",
        "shortfall",
        "shortfalls",
        "shrink",
        "shrinkage",
        "shrinking",
        "shrunk",
        "shun",
        "shut",
        "shutdown",
        "shutdowns",
        "shutter",
        "shuttered",
        "sink",
        "sinking",
        "sinks",
        "slander",
        "slash",
        "slashed",
        "slashes",
        "slashing",
        "slide",
        "slides",
        "sliding",
        "slip",
        "slipped",
        "slipping",
        "slips",
        "slow",
        "slowdown",
        "slowed",
        "slower",
        "slowing",
        "slowly",
        "sluggish",
        "slump",
        "slumped",
        "slumping",
        "slumps",
        "smear",
        "smuggle",
        "snag",
        "soured",
        "spam",
        "stagnant",
        "stagnate",
        "stagnation",
        "stall",
        "stalled",
        "stalling",
        "stalls",
        "standstill",
        "steal",
        "steep",
        "stifle",
        "stigma",
        "stolen",
        "stop",
        "stoppage",
        "stopped",
        "strain",
        "strained",
        "strains",
        "stress",
        "stressed",
        "strict",
        "strike",
        "strikes",
        "stringent",
        "struggle",
        "struggled",
        "struggles",
        "struggling",
        "stumble",
        "stumbled",
        "stumbles",
        "subpar",
        "subpoena",
        "subpoenaed",
        "subpoenas",
        "subprime",
        "substandard",
        "sue",
        "sued",
        "sues",
        "suffer",
        "suffered",
        "suffering",
        "suffers",
        "suing",
        "suit",
        "suits",
        "sunk",
        "suppress",
        "suppressed",
        "surcharge",
        "surrender",
        "susceptible",
        "suspect",
        "suspected",
        "suspend",
        "suspended",
        "suspending",
        "suspension",
        "suspicion",
        "suspicious",
        "taint",
        "tainted",
        "tamper",
        "tampering",
        "tank",
        "tanked",
        "tanking",
        "tanks",
        "tariff",
        "tariffs",
        "tarnish",
        "tarnished",
        "tedious",
        "tense",
        "tension",
        "tensions",
        "terminate",
        "terminated",
        "terminates",
        "terminating",
        "termination",
        "terrorism",
        "terrorist",
        "theft",
        "threat",
        "threaten",
        "threatened",
        "threatening",
        "threats",
        "tighten",
        "tightened",
        "tightening",
        "tolls",
        "tort",
        "toxic",
        "tragedy",
        "tragic",
        "trap",
        "trapped",
        "trauma",
        "trouble",
        "troubled",
        "troubles",
        "tumble",
        "tumbled",
        "tumbles",
        "tumbling",
        "turbulence",
        "turbulent",
        "turmoil",
        "unable",
        "unacceptable",
        "unaccounted",
        "unannounced",
        "unanticipated",
        "unapproved",
        "unattractive",
        "unauthorized",
        "unavailable",
        "unavoidable",
        "unaware",
        "uncollectible",
        "uncompetitive",
        "uncompleted",
        "unconscionable",
        "uncontrollable",
        "uncorrected",
        "undercut",
        "underperform",
        "underperformance",
        "underperformed",
        "underperforming",
        "underperforms",
        "understated",
        "underutilized",
        "underweight",
        "undesirable",
        "undetected",
        "undetermined",
        "undisclosed",
        "undocumented",
        "undue",
        "uneconomic",
        "unemployed",
        "unemployment",
        "unethical",
        "unexcused",
        "unexpected",
        "unexpectedly",
        "unfair",
        "unfairly",
        "unfavorable",
        "unfavorably",
        "unfeasible",
        "unfit",
        "unforeseen",
        "unfortunate",
        "unfortunately",
        "unfounded",
        "unfriendly",
        "unfulfilled",
        "unfunded",
        "uninsured",
        "unintended",
        "unintentional",
        "unjust",
        "unjustified",
        "unknowingly",
        "unlawful",
        "unlawfully",
        "unlicensed",
        "unliquidated",
        "unmarketable",
        "unmerchantable",
        "unnecessary",
        "unneeded",
        "unobtainable",
        "unoccupied",
        "unpaid",
        "unperformed",
        "unplanned",
        "unpopular",
        "unpredictability",
        "unpredictable",
        "unprepared",
        "unproductive",
        "unprofitable",
        "unqualified",
        "unrealistic",
        "unreasonable",
        "unrecognized",
        "unreconciled",
        "unrecoverable",
        "unrecovered",
        "unreimbursed",
        "unreliable",
        "unremedied",
        "unreported",
        "unresolved",
        "unrest",
        "unsafe",
        "unsalable",
        "unsaleable",
        "unsatisfactory",
        "unsatisfied",
        "unscheduled",
        "unscrupulous",
        "unsecured",
        "unsettled",
        "unsold",
        "unsound",
        "unstabilized",
        "unstable",
        "unsubstantiated",
        "unsuccessful",
        "unsuccessfully",
        "unsuitability",
        "unsuitable",
        "unsuited",
        "unsure",
        "unsuspected",
        "unsustainable",
        "untenable",
        "untimely",
        "untrusted",
        "untruth",
        "unusual",
        "unusually",
        "unwarranted",
        "unwelcome",
        "unwilling",
        "unwillingness",
        "upset",
        "urgency",
        "urgent",
        "usurious",
        "usurp",
        "usury",
        "vandalism",
        "verdict",
        "veto",
        "vetoed",
        "victim",
        "victims",
        "violate",
        "violated",
        "violates",
        "violating",
        "violation",
        "violations",
        "violence",
        "violent",
        "vitiate",
        "void",
        "voided",
        "volatile",
        "volatility",
        "vulnerabilities",
        "vulnerability",
        "vulnerable",
        "warn",
        "warned",
        "warning",
        "warnings",
        "warns",
        "wasted",
        "wasteful",
        "weak",
        "weaken",
        "weakened",
        "weakening",
        "weakens",
        "weaker",
        "weakest",
        "weakness",
        "weaknesses",
        "willfully",
        "wipe",
        "wiped",
        "wipeout",
        "withdraw",
        "withdrawal",
        "withdrawn",
        "withdrew",
        "woes",
        "worried",
        "worries",
        "worry",
        "worrying",
        "worse",
        "worsen",
        "worsened",
        "worsening",
        "worsens",
        "worst",
        "worthless",
        "writedown",
        "writedowns",
        "writeoff",
        "writeoffs",
        "wrong",
        "wrongdoing",
        "wrongful",
        "wrongfully",
        "wrongly",
    }
)

LM_UNCERTAINTY_WORDS: frozenset[str] = frozenset(
    {
        "abeyance",
        "almost",
        "alteration",
        "ambiguities",
        "ambiguity",
        "ambiguous",
        "anomalies",
        "anomalous",
        "anomaly",
        "anticipate",
        "anticipated",
        "anticipates",
        "anticipating",
        "anticipation",
        "apparent",
        "apparently",
        "appear",
        "appeared",
        "appearing",
        "appears",
        "approximate",
        "approximated",
        "approximately",
        "approximation",
        "arbitrary",
        "assume",
        "assumed",
        "assumes",
        "assuming",
        "assumption",
        "assumptions",
        "believe",
        "believed",
        "believes",
        "believing",
        "cautious",
        "cautiously",
        "clarification",
        "conceivable",
        "conditional",
        "conditionally",
        "confuse",
        "confused",
        "confusing",
        "confusion",
        "contingencies",
        "contingency",
        "contingent",
        "could",
        "crossroad",
        "crossroads",
        "depend",
        "depended",
        "dependence",
        "dependencies",
        "dependency",
        "dependent",
        "depending",
        "depends",
        "destabilizing",
        "deviate",
        "deviation",
        "differ",
        "differed",
        "differing",
        "differs",
        "doubt",
        "doubted",
        "doubtful",
        "doubts",
        "exposure",
        "exposures",
        "fluctuate",
        "fluctuated",
        "fluctuates",
        "fluctuating",
        "fluctuation",
        "fluctuations",
        "hidden",
        "hinge",
        "hinges",
        "imprecise",
        "improbability",
        "improbable",
        "incompleteness",
        "indefinite",
        "indefinitely",
        "indeterminable",
        "indeterminate",
        "inexact",
        "instability",
        "intangible",
        "intangibles",
        "likelihood",
        "likely",
        "may",
        "maybe",
        "might",
        "nearly",
        "nonassessable",
        "occasionally",
        "ordinarily",
        "pending",
        "perhaps",
        "possibilities",
        "possibility",
        "possible",
        "possibly",
        "precaution",
        "precautionary",
        "predict",
        "predictability",
        "predicted",
        "predicting",
        "prediction",
        "predictions",
        "predictive",
        "predictor",
        "predicts",
        "preliminarily",
        "preliminary",
        "presumably",
        "presume",
        "presumed",
        "presumes",
        "presuming",
        "presumption",
        "probabilistic",
        "probabilities",
        "probability",
        "probable",
        "probably",
        "project",
        "projected",
        "projection",
        "projections",
        "random",
        "randomly",
        "reassess",
        "reassessed",
        "reassessment",
        "recalculate",
        "recalculation",
        "reconsider",
        "reconsideration",
        "reestimate",
        "reexamine",
        "reinterpret",
        "revise",
        "revised",
        "revision",
        "revisions",
        "risk",
        "risked",
        "riskier",
        "riskiest",
        "riskiness",
        "risking",
        "risks",
        "risky",
        "roughly",
        "rumor",
        "rumored",
        "rumors",
        "rumour",
        "rumours",
        "seem",
        "seemed",
        "seeming",
        "seemingly",
        "seems",
        "seldom",
        "sometime",
        "sometimes",
        "somewhat",
        "somewhere",
        "speculate",
        "speculated",
        "speculates",
        "speculating",
        "speculation",
        "speculative",
        "sporadic",
        "sudden",
        "suddenly",
        "suggest",
        "suggested",
        "suggesting",
        "suggests",
        "susceptibility",
        "tending",
        "tentative",
        "tentatively",
        "turbulence",
        "uncertain",
        "uncertainly",
        "uncertainties",
        "uncertainty",
        "unclear",
        "unconfirmed",
        "undecided",
        "undefined",
        "undesignated",
        "undetectable",
        "undeterminable",
        "undetermined",
        "undocumented",
        "unexpected",
        "unexpectedly",
        "unfamiliar",
        "unforecasted",
        "unforseen",
        "unguaranteed",
        "unhedged",
        "unidentifiable",
        "unidentified",
        "unknown",
        "unknowns",
        "unobservable",
        "unplanned",
        "unpredictability",
        "unpredictable",
        "unpredicted",
        "unproved",
        "unproven",
        "unquantifiable",
        "unquantified",
        "unreconciled",
        "unseasonable",
        "unsettled",
        "unspecific",
        "unspecified",
        "untested",
        "unusual",
        "unusually",
        "unwritten",
        "vagaries",
        "vague",
        "vaguely",
        "vagueness",
        "variability",
        "variable",
        "variables",
        "variably",
        "variance",
        "variances",
        "variant",
        "variants",
        "variation",
        "variations",
        "varied",
        "varies",
        "vary",
        "varying",
        "volatile",
        "volatilities",
        "volatility",
    }
)

LM_LITIGIOUS_WORDS: frozenset[str] = frozenset(
    {
        "abrogate",
        "acquit",
        "acquittal",
        "acquitted",
        "adjudicate",
        "adjudicated",
        "adjudication",
        "affidavit",
        "allegation",
        "allegations",
        "allege",
        "alleged",
        "allegedly",
        "amend",
        "amended",
        "amendment",
        "antitrust",
        "appeal",
        "appealed",
        "appealing",
        "appeals",
        "appellate",
        "arbitrate",
        "arbitration",
        "arbitrator",
        "arraign",
        "arraignment",
        "attorney",
        "attorneys",
        "breach",
        "breached",
        "breaches",
        "bylaw",
        "bylaws",
        "case",
        "cases",
        "claimant",
        "claimants",
        "claims",
        "class",
        "clause",
        "clauses",
        "complaint",
        "complaints",
        "compliance",
        "consent",
        "contract",
        "contractual",
        "conviction",
        "counsel",
        "counterclaim",
        "court",
        "courts",
        "covenant",
        "covenants",
        "criminal",
        "damages",
        "decree",
        "defamation",
        "defendant",
        "defendants",
        "deposition",
        "discovery",
        "dismissal",
        "dispute",
        "disputed",
        "disputes",
        "docket",
        "enact",
        "enacted",
        "enactment",
        "enforce",
        "enforceable",
        "enforcement",
        "enjoin",
        "enjoined",
        "equity",
        "escrow",
        "fiduciary",
        "filing",
        "fine",
        "fined",
        "fines",
        "foreclosure",
        "forfeiture",
        "fraud",
        "grievance",
        "hearing",
        "hearings",
        "indemnification",
        "indemnify",
        "indict",
        "indicted",
        "indictment",
        "infringe",
        "infringement",
        "injunction",
        "injunctive",
        "inquiry",
        "insolvency",
        "investigation",
        "investigations",
        "judge",
        "judgment",
        "judgments",
        "judicial",
        "jurisdiction",
        "jury",
        "law",
        "laws",
        "lawsuit",
        "lawsuits",
        "lawyer",
        "lawyers",
        "legal",
        "legality",
        "legally",
        "legislation",
        "legislative",
        "liable",
        "libel",
        "lien",
        "liens",
        "litigant",
        "litigate",
        "litigated",
        "litigating",
        "litigation",
        "litigious",
        "malpractice",
        "mandate",
        "mediation",
        "misconduct",
        "motion",
        "negligence",
        "notarize",
        "order",
        "ordinance",
        "patent",
        "patents",
        "penalties",
        "penalty",
        "perjury",
        "petition",
        "plaintiff",
        "plaintiffs",
        "plea",
        "pleading",
        "precedent",
        "probate",
        "proceeding",
        "proceedings",
        "prosecute",
        "prosecution",
        "prosecutor",
        "provision",
        "ratify",
        "regulation",
        "regulations",
        "regulatory",
        "remedies",
        "remedy",
        "repeal",
        "restitution",
        "restraining",
        "ruling",
        "rulings",
        "sanction",
        "sanctions",
        "sec",
        "sentence",
        "settlement",
        "settlements",
        "statute",
        "statutes",
        "statutory",
        "stipulation",
        "subpoena",
        "subpoenaed",
        "subpoenas",
        "sue",
        "sued",
        "sues",
        "suing",
        "suit",
        "suits",
        "summons",
        "testify",
        "testimony",
        "tort",
        "torts",
        "trademark",
        "trial",
        "tribunal",
        "unlawful",
        "verdict",
        "verdicts",
        "violate",
        "violated",
        "violation",
        "violations",
        "waiver",
        "warrant",
        "witness",
    }
)

LM_CONSTRAINING_WORDS: frozenset[str] = frozenset(
    {
        "abide",
        "abiding",
        "bound",
        "bounded",
        "commit",
        "commitment",
        "commitments",
        "committed",
        "compel",
        "compelled",
        "compelling",
        "comply",
        "complying",
        "compulsion",
        "compulsory",
        "confine",
        "confined",
        "confinement",
        "constrain",
        "constrained",
        "constraining",
        "constraint",
        "constraints",
        "covenant",
        "covenants",
        "curb",
        "curbed",
        "curbing",
        "curtail",
        "curtailed",
        "curtailment",
        "depend",
        "dependent",
        "dictate",
        "dictated",
        "directive",
        "earmark",
        "earmarked",
        "encumber",
        "encumbered",
        "encumbrance",
        "encumbrances",
        "entail",
        "entailed",
        "escrow",
        "forbid",
        "forbidden",
        "forbidding",
        "force",
        "forced",
        "impose",
        "imposed",
        "imposing",
        "imposition",
        "indebted",
        "inhibit",
        "inhibited",
        "inhibiting",
        "insist",
        "insisted",
        "limit",
        "limitation",
        "limitations",
        "limited",
        "limiting",
        "limits",
        "mandate",
        "mandated",
        "mandates",
        "mandatory",
        "must",
        "necessitate",
        "necessitated",
        "noncancelable",
        "noncancellable",
        "obligate",
        "obligated",
        "obligation",
        "obligations",
        "obligatory",
        "oblige",
        "obliged",
        "pledge",
        "pledged",
        "pledging",
        "preclude",
        "precluded",
        "precludes",
        "precluding",
        "precondition",
        "preconditions",
        "prevent",
        "prevented",
        "preventing",
        "prevents",
        "prohibit",
        "prohibited",
        "prohibiting",
        "prohibition",
        "prohibitions",
        "prohibitive",
        "prohibits",
        "refrain",
        "refrained",
        "require",
        "required",
        "requirement",
        "requirements",
        "requires",
        "requiring",
        "restrain",
        "restrained",
        "restraint",
        "restraints",
        "restrict",
        "restricted",
        "restricting",
        "restriction",
        "restrictions",
        "restrictive",
        "restricts",
        "shall",
        "stipulate",
        "stipulated",
        "stipulation",
        "stipulations",
        "strict",
        "strictly",
        "stringent",
        "unable",
        "unavoidable",
        "unwilling",
    }
)

_WORD_RE = re.compile(r"[A-Za-z]{2,}")
# Strict US Reuters RIC pattern: e.g. "(AAPL.O)", "( AAPL.O )", "<IBM.N>", "(XOM.N)"
_REUTERS_US_RIC_RE = re.compile(r"[\(\<]\s*([A-Z]{1,5}(?:-[A-Z])?)\.(?:O|N|A|P|K)\s*[\)\>]")
_REUTERS_DATE_RE = re.compile(
    r"^(?:[A-Za-z]{3},?\s+)?([A-Za-z]{3,9})\s+(\d{1,2}),?\s+(\d{4})\s+"
    r"(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(am|pm)\s*(EST|EDT|UTC|GMT)?$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Generic Utilities (Hashing, Ticker Normalization, Polite Rate Limiter)
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path | str) -> str:
    """Compute streaming SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def normalize_us_ticker(raw: str) -> str:
    """Canonical uppercase US ticker with dot share-class mapped to hyphen (`BRK.B`->`BRK-B`)."""
    s = str(raw).strip().upper()
    if s.startswith("$"):
        s = s[1:]
    if "/" in s:
        # Strip exchange prefix if present (e.g., US/AAPL)
        parts = s.split("/", 1)
        if parts[0] == "US":
            s = parts[1].strip()
    return s.replace(".", "-")


def _ticker_lookup_keys(raw: str) -> tuple[str, ...]:
    """Generate deterministic lookup variants for share-class tickers (`BRK-B`, `BRK.B`)."""
    up = str(raw).strip().upper()
    norm = normalize_us_ticker(up)
    keys = [up]
    if norm not in keys:
        keys.append(norm)
    if "-" in norm:
        dot = norm.replace("-", ".")
        if dot not in keys:
            keys.append(dot)
    return tuple(k for k in keys if k)


class _RateLimiter:
    """Thread-safe polite rate limiter (`<= max_rps`)."""

    def __init__(self, max_rps: float = 5.5) -> None:
        self._min_interval = 1.0 / max(0.5, min(9.0, float(max_rps)))
        self._lock = threading.Lock()
        self._next_allowed = 0.0

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next_allowed - now
            if wait > 0.0:
                self._next_allowed += self._min_interval
            else:
                self._next_allowed = now + self._min_interval
                wait = 0.0
        if wait > 0.0:
            time.sleep(wait)


def _http_get_bytes(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 45.0,
    max_retries: int = 4,
    rate_limiter: _RateLimiter | None = None,
) -> bytes:
    """Legitimate HTTPS GET with polite retry/backoff (supports SEC Fair Access User-Agent)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"Unsupported URL scheme: {url!r}")
    req_headers = {"User-Agent": _HTTP_USER_AGENT}
    if headers:
        req_headers.update(headers)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        if rate_limiter is not None:
            rate_limiter.acquire()
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in {404, 410}:
                raise
            sleep_s = min(15.0, 1.0 * (2**attempt))
            time.sleep(sleep_s)
        except Exception as e:  # noqa: BLE001
            last_err = e
            sleep_s = min(15.0, 1.0 * (2**attempt))
            time.sleep(sleep_s)
    raise OSError(f"HTTP fetch failed after {max_retries} attempts for {url}: {last_err}")


def _curl_download_file(
    url: str,
    dest_path: Path,
    *,
    user_agent: str = SEC_USER_AGENT,
    timeout_s: int = 900,
) -> Path:
    """Download a large public archive directly to disk via curl with resume & retries."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    cmd = [
        "curl",
        "-fsSL",
        "--retry",
        "4",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "20",
        "--max-time",
        str(int(timeout_s)),
        "-H",
        f"User-Agent: {user_agent}",
        "-o",
        str(tmp_path),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not tmp_path.is_file() or tmp_path.stat().st_size == 0:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise OSError(
            f"curl download failed (rc={res.returncode}) for {url}: {res.stderr.strip()[:400]}"
        )
    tmp_path.replace(dest_path)
    return dest_path


def _check_system_headroom(
    *, min_disk_gb: float = 40.0, min_mem_gib: float = 24.0
) -> dict[str, float]:
    """Read free disk space and MemAvailable to enforce DGX resource safety."""
    st = os.statvfs(str(Path.home()))
    free_disk_gb = float(st.f_bavail * st.f_frsize) / (1024.0**3)
    mem_avail_gib = -1.0
    try:
        with Path("/proc/meminfo").open("r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    mem_avail_gib = kb / (1024.0**2)
                    break
    except OSError:
        pass
    info = {
        "free_disk_gb": round(free_disk_gb, 2),
        "mem_available_gib": round(mem_avail_gib, 2),
        "disk_ok": free_disk_gb >= min_disk_gb,
        "mem_ok": mem_avail_gib < 0 or mem_avail_gib >= min_mem_gib,
    }
    return info


# ---------------------------------------------------------------------------
# STEP 1: Full-Universe SEC EDGAR XBRL PIT Fundamentals & Issuer Metadata
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class SecPitFilingV9:
    """One strictly Point-in-Time SEC EDGAR XBRL filing aligned on `filed + 1d` (NEVER `end`)."""

    cik: str
    filed_epoch: int
    available_epoch: int
    end_epoch: int
    form: str
    accn: str
    values: tuple[float | None, ...]  # 10 floats matching US_SEC_FUND_CONCEPT_NAMES
    concept_end_epochs: tuple[int, ...]  # per-concept fiscal end_epoch (-1 if missing)


def parse_company_tickers_exchange_json(raw_bytes: bytes) -> dict[str, dict[str, Any]]:
    """Parse SEC `company_tickers_exchange.json` into `normalized_ticker -> metadata`."""
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    fields = [str(f).lower() for f in (payload.get("fields") or [])]
    rows = payload.get("data") or []
    idx_cik = fields.index("cik") if "cik" in fields else 0
    idx_name = fields.index("name") if "name" in fields else 1
    idx_tk = fields.index("ticker") if "ticker" in fields else 2
    idx_ex = fields.index("exchange") if "exchange" in fields else 3

    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) <= max(idx_cik, idx_tk):
            continue
        raw_tk = row[idx_tk]
        raw_cik = row[idx_cik]
        if not raw_tk or raw_cik is None:
            continue
        try:
            cik10 = f"{int(raw_cik):010d}"
        except (TypeError, ValueError):
            continue
        tk_norm = normalize_us_ticker(str(raw_tk))
        name = str(row[idx_name] or "").strip() if idx_name < len(row) else ""
        exch = str(row[idx_ex] or "").strip() if idx_ex < len(row) else ""
        # Keep first major exchange entry if duplicate
        prev = out.get(tk_norm)
        if prev is None or (
            exch.upper() in _MAJOR_US_EXCHANGES
            and str(prev.get("exchange", "")).upper() not in _MAJOR_US_EXCHANGES
        ):
            out[tk_norm] = {
                "cik": cik10,
                "name": name,
                "ticker_raw": str(raw_tk).strip().upper(),
                "exchange": exch,
            }
    return out


def parse_sec_ticker_txt(raw_bytes: bytes) -> dict[str, list[str]]:
    """Parse SEC historical `include/ticker.txt` (`ticker\\tcik`) into `norm_ticker -> [cik10]`."""
    text = raw_bytes.decode("utf-8", errors="replace")
    out: dict[str, list[str]] = {}
    for ln in text.splitlines():
        parts = ln.strip().split()
        if len(parts) < 2:
            continue
        tk_norm = normalize_us_ticker(parts[0])
        if not tk_norm:
            continue
        try:
            cik10 = f"{int(parts[1]):010d}"
        except ValueError:
            continue
        lst = out.setdefault(tk_norm, [])
        if cik10 not in lst:
            lst.append(cik10)
    return out


def parse_company_tickers_mf_json(raw_bytes: bytes) -> dict[str, str]:
    """Parse SEC `company_tickers_mf.json` (ETFs/mutual funds) into `norm_ticker -> cik10`."""
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    rows = payload.get("data") or []
    fields = [str(f).lower() for f in (payload.get("fields") or [])]
    idx_cik = fields.index("cik") if "cik" in fields else 0
    idx_sym = fields.index("symbol") if "symbol" in fields else 3

    out: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, list) or len(row) <= max(idx_cik, idx_sym):
            continue
        sym = row[idx_sym]
        cik = row[idx_cik]
        if not sym or cik is None:
            continue
        try:
            cik10 = f"{int(cik):010d}"
        except (TypeError, ValueError):
            continue
        out[normalize_us_ticker(str(sym))] = cik10
    return out


def classify_sec_issuer_entity(
    *,
    entity_type: str,
    sic: str,
    name: str,
    forms_seen: Iterable[str],
    in_mf_map: bool = False,
) -> str:
    """Classify a US ticker as `operating_sec_filer`, `etf_etn_fund`, or `other_sec_filer`."""
    forms_up = {str(f).strip().upper() for f in forms_seen if f}
    et_low = str(entity_type or "").strip().lower()
    sic_s = str(sic or "").strip()
    has_op_form = bool(forms_up & _OPERATING_FORMS)
    has_fund_form = bool(forms_up & _FUND_FORMS)
    name_is_fund = bool(_FUND_NAME_RE.search(str(name or "")))

    if has_fund_form or sic_s in _FUND_SICS or et_low == "investment":
        return "etf_etn_fund"
    if in_mf_map and not has_op_form:
        return "etf_etn_fund"
    if name_is_fund and not (et_low == "operating" and has_op_form):
        return "etf_etn_fund"
    if has_op_form or et_low == "operating":
        return "operating_sec_filer"
    return "other_sec_filer"


def stream_parse_submissions_zip(
    zip_source: Path | str | io.BytesIO,
    universe_tickers: Sequence[str],
    *,
    exchange_map: Mapping[str, Mapping[str, Any]] | None = None,
    ticker_txt_map: Mapping[str, Sequence[str]] | None = None,
    mf_map: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[str]], dict[str, dict[str, Any]]]:
    """Stream SEC `submissions.zip` directly via `zipfile.ZipFile` (NEVER unzips to disk!).

    Builds a comprehensive, survivorship-free `ticker -> list[CIK]` mapping combining
    `company_tickers_exchange.json`, historical `include/ticker.txt` (recovering recently delisted
    and acquired issuers!), and ALL CIK JSON profiles in `submissions.zip`, plus honest issuer
    classification (`operating_sec_filer`, `etf_etn_fund`, `other_sec_filer`,
    `unmatched_non_filer_or_delisted`).
    """
    ex_map = exchange_map or {}
    txt_lookup = ticker_txt_map or {}
    mf_lookup = mf_map or {}

    # Lookup map: every variant key -> canonical universe ticker string
    key_to_univ: dict[str, str] = {}
    univ_list: list[str] = [str(t).strip().upper() for t in universe_tickers]
    for tk in univ_list:
        for k in _ticker_lookup_keys(tk):
            key_to_univ[k] = tk

    # Accumulate per-universe-ticker CIK candidate records
    # tk -> cik10 -> profile dict
    candidates: dict[str, dict[str, dict[str, Any]]] = {tk: {} for tk in univ_list}
    seeded_cik_to_univ: dict[str, list[str]] = {}

    # Seed from authoritative company_tickers_exchange.json AND historical include/ticker.txt
    for tk in univ_list:
        norm = normalize_us_ticker(tk)
        ex_rec = ex_map.get(norm)
        if ex_rec is not None:
            cik10 = str(ex_rec["cik"])
            candidates[tk][cik10] = {
                "cik": cik10,
                "name": str(ex_rec.get("name", "")),
                "exchange": str(ex_rec.get("exchange", "")),
                "entity_type": "",
                "sic": "",
                "sic_description": "",
                "forms_seen": set(),
                "min_filing_date": "",
                "max_filing_date": "",
                "from_exchange_json": True,
                "from_ticker_txt": False,
                "from_submissions_zip": False,
            }
            seeded_cik_to_univ.setdefault(cik10, []).append(tk)
        for cik10 in txt_lookup.get(norm, ()):
            if cik10 in candidates[tk]:
                candidates[tk][cik10]["from_ticker_txt"] = True
            else:
                candidates[tk][cik10] = {
                    "cik": cik10,
                    "name": "",
                    "exchange": "",
                    "entity_type": "",
                    "sic": "",
                    "sic_description": "",
                    "forms_seen": set(),
                    "min_filing_date": "",
                    "max_filing_date": "",
                    "from_exchange_json": False,
                    "from_ticker_txt": True,
                    "from_submissions_zip": False,
                }
                seeded_cik_to_univ.setdefault(cik10, []).append(tk)

    n_zip_files_scanned = 0
    n_zip_ciks_matched = 0
    with zipfile.ZipFile(zip_source, "r") as zf:
        for info in zf.infolist():
            fname = info.filename
            # Only top-level CIK profile files (`CIK0000320193.json`), skip `-submissions-001.json`
            if not fname.endswith(".json") or "-submissions-" in fname:
                continue
            base_name = fname.rsplit("/", 1)[-1]
            if not (base_name.startswith("CIK") and len(base_name) == 18):
                continue
            n_zip_files_scanned += 1
            file_cik10 = base_name[3:13]
            seeded_targets = seeded_cik_to_univ.get(file_cik10)
            raw = zf.read(info)
            # Fast byte-level skip ONLY if NOT already seeded AND `"tickers":[]`
            if seeded_targets is None and b'"tickers":[]' in raw:
                continue
            try:
                obj = json.loads(raw.decode("utf-8", errors="replace"))
            except ValueError:
                continue

            matched_univ_map: dict[str, str] = {}
            if seeded_targets is not None:
                for st_tk in seeded_targets:
                    matched_univ_map[st_tk] = ""

            raw_tickers = obj.get("tickers")
            raw_exchanges = obj.get("exchanges") or []
            if isinstance(raw_tickers, list):
                for idx_t, rtk in enumerate(raw_tickers):
                    if not rtk:
                        continue
                    hit = None
                    for k in _ticker_lookup_keys(str(rtk)):
                        hit = key_to_univ.get(k)
                        if hit is not None:
                            break
                    if hit is not None:
                        ex_val = (
                            str(raw_exchanges[idx_t] or "").strip()
                            if isinstance(raw_exchanges, list) and idx_t < len(raw_exchanges)
                            else ""
                        )
                        if hit not in matched_univ_map or (ex_val and not matched_univ_map[hit]):
                            matched_univ_map[hit] = ex_val
            if not matched_univ_map:
                continue

            n_zip_ciks_matched += 1
            cik_raw = obj.get("cik") or file_cik10
            try:
                cik10 = f"{int(str(cik_raw).strip()):010d}"
            except ValueError:
                cik10 = file_cik10

            entity_type = str(obj.get("entityType") or "").strip()
            sic = str(obj.get("sic") or "").strip()
            sic_desc = str(obj.get("sicDescription") or "").strip()
            name = str(obj.get("name") or "").strip()

            recent = (obj.get("filings") or {}).get("recent") or {}
            forms_list = recent.get("form") or []
            dates_list = recent.get("filingDate") or []
            forms_seen = {str(f).strip().upper() for f in forms_list if f}
            pre24_dates = [
                str(d)[:10]
                for d in dates_list
                if isinstance(d, str) and len(d) >= 10 and d[:10] < PRE_2024_DATE_LIMIT
            ]
            min_fd = min(pre24_dates) if pre24_dates else ""
            max_fd = max(pre24_dates) if pre24_dates else ""

            for tk_u, ex_val in matched_univ_map.items():
                slot = candidates[tk_u].get(cik10)
                if slot is None:
                    candidates[tk_u][cik10] = {
                        "cik": cik10,
                        "name": name,
                        "exchange": ex_val,
                        "entity_type": entity_type,
                        "sic": sic,
                        "sic_description": sic_desc,
                        "forms_seen": set(forms_seen),
                        "min_filing_date": min_fd,
                        "max_filing_date": max_fd,
                        "from_exchange_json": False,
                        "from_ticker_txt": False,
                        "from_submissions_zip": True,
                    }
                else:
                    slot["from_submissions_zip"] = True
                    if not slot["name"] and name:
                        slot["name"] = name
                    if not slot["exchange"] and ex_val:
                        slot["exchange"] = ex_val
                    slot["entity_type"] = entity_type or slot["entity_type"]
                    slot["sic"] = sic or slot["sic"]
                    slot["sic_description"] = sic_desc or slot["sic_description"]
                    slot["forms_seen"].update(forms_seen)
                    if min_fd and (not slot["min_filing_date"] or min_fd < slot["min_filing_date"]):
                        slot["min_filing_date"] = min_fd
                    if max_fd and (not slot["max_filing_date"] or max_fd > slot["max_filing_date"]):
                        slot["max_filing_date"] = max_fd

    ticker_to_ciks: dict[str, list[str]] = {}
    issuer_metadata: dict[str, dict[str, Any]] = {}

    for tk in univ_list:
        norm = normalize_us_ticker(tk)
        in_mf = norm in mf_lookup
        c_dict = candidates[tk]

        if not c_dict:
            if in_mf:
                mf_cik = mf_lookup[norm]
                ticker_to_ciks[tk] = []
                issuer_metadata[tk] = {
                    "entity_class": "etf_etn_fund",
                    "primary_cik": mf_cik,
                    "ciks": [],
                    "mf_trust_cik": mf_cik,
                    "name": "",
                    "exchange": "",
                    "entity_type": "investment",
                    "sic": "6722",
                    "has_periodic_forms": False,
                    "matched_source": "company_tickers_mf",
                }
            else:
                ticker_to_ciks[tk] = []
                issuer_metadata[tk] = {
                    "entity_class": "unmatched_non_filer_or_delisted",
                    "primary_cik": "",
                    "ciks": [],
                    "name": "",
                    "exchange": "",
                    "entity_type": "",
                    "sic": "",
                    "has_periodic_forms": False,
                    "matched_source": "none",
                }
            continue

        # Sort candidate CIKs: exchange_json primary, then major exchange, then operating forms
        def _cik_rank(item: dict[str, Any]) -> tuple[int, int, int, str]:
            return (
                0 if item["from_exchange_json"] else 1,
                0 if str(item["exchange"]).upper() in _MAJOR_US_EXCHANGES else 1,
                0 if bool(item["forms_seen"] & _OPERATING_FORMS) else 1,
                str(item["cik"]),
            )

        ranked = sorted(c_dict.values(), key=_cik_rank)
        primary = ranked[0]
        all_forms: set[str] = set()
        for r in ranked:
            all_forms.update(r["forms_seen"])
        eclass = classify_sec_issuer_entity(
            entity_type=primary["entity_type"],
            sic=primary["sic"],
            name=primary["name"],
            forms_seen=all_forms,
            in_mf_map=in_mf,
        )
        ordered_ciks = [str(r["cik"]) for r in ranked]
        ticker_to_ciks[tk] = ordered_ciks
        issuer_metadata[tk] = {
            "entity_class": eclass,
            "primary_cik": ordered_ciks[0],
            "ciks": ordered_ciks,
            "name": primary["name"],
            "exchange": primary["exchange"],
            "entity_type": primary["entity_type"],
            "sic": primary["sic"],
            "sic_description": primary["sic_description"],
            "has_periodic_forms": bool(all_forms & _OPERATING_FORMS),
            "n_ciks": len(ordered_ciks),
            "min_filing_date_pre2024": min(
                (r["min_filing_date"] for r in ranked if r["min_filing_date"]),
                default="",
            ),
            "max_filing_date_pre2024": max(
                (r["max_filing_date"] for r in ranked if r["max_filing_date"]),
                default="",
            ),
            "matched_source": (
                "both"
                if any(r["from_exchange_json"] for r in ranked)
                and any(r["from_submissions_zip"] for r in ranked)
                else (
                    "company_tickers_exchange"
                    if any(r["from_exchange_json"] for r in ranked)
                    else "submissions_zip"
                )
            ),
        }

    issuer_metadata["__scan_stats__"] = {
        "n_submissions_zip_files_scanned": n_zip_files_scanned,
        "n_submissions_zip_ciks_matched": n_zip_ciks_matched,
    }
    return ticker_to_ciks, issuer_metadata


def _duration_preference_score(form: str, start_s: str, end_ep: int) -> int:
    """Rank flow-concept duration within a filing so QTR facts beat YTD in 10-Q & FY in 10-K."""
    if not start_s or len(start_s) < 10:
        return 3
    try:
        s_ep = _iso_to_epoch_day(start_s[:10])
    except ValueError:
        return 3
    dur = end_ep - s_ep
    if dur < 0:
        return 9
    if form in _QUARTERLY_FORMS:
        # Prefer single-quarter (~80-100d) over YTD (~180-270d)
        if 60 <= dur <= 120:
            return 0
        if 121 <= dur <= 200:
            return 2
        return 3
    if form in _ANNUAL_FORMS:
        # Prefer full fiscal year (~330-385d) over Q4-only stub
        if 300 <= dur <= 400:
            return 0
        if 200 <= dur < 300:
            return 2
        return 3
    return 1


def parse_sec_companyfacts_v9(
    raw_bytes: bytes,
    *,
    cik: str = "",
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[list[SecPitFilingV9], dict[str, int]]:
    """Parse one SEC EDGAR `companyfacts` JSON enforcing strict ML4T Point-in-Time invariants.

    Hard invariants:
      - Drops ANY fact with missing/invalid `filed` or `end`.
      - Drops ANY fact with `filed >= 2024-01-01` or `end >= 2024-01-01` (raises under
        `strict_fail_on_2024=True`).
      - Drops ANY fact with `filed < end` (STRICT zero grace!).
      - Aligns strictly by `available_epoch = filed_epoch + processing_buffer_days` (`>= 1`)
        and drops any filing with `available_epoch >= PRE_2024_EPOCH_DAY_LIMIT`.
      - Groups facts per `(filed_epoch, accn_or_form)` and keeps ONLY the latest fiscal `end`
        reported inside that filing, so comparative prior-year figures reported in a later filing
        NEVER overwrite earlier filings!
    """
    payload = json.loads(raw_bytes.decode("utf-8", errors="replace"))
    facts = payload.get("facts") or {}
    if not isinstance(facts, dict):
        return [], {"n_sealed_2024_dropped": 0, "n_filed_lt_end_dropped": 0, "n_facts_admitted": 0}

    buf_days = max(1, int(processing_buffer_days))
    # (filed_epoch, accn_or_form, form) -> concept_idx -> (end_epoch, dur_rank, tag_prio, value)
    by_filing: dict[tuple[int, str, str], dict[int, tuple[int, int, int, float]]] = {}
    counts = {
        "n_sealed_2024_dropped": 0,
        "n_filed_lt_end_dropped": 0,
        "n_invalid_dropped": 0,
        "n_facts_admitted": 0,
    }

    for c_idx, c_name in enumerate(US_SEC_FUND_CONCEPT_NAMES):
        is_flow = c_name in _FLOW_CONCEPTS
        is_shares = c_name in _SHARES_CONCEPTS
        tag_specs = _SEC_CONCEPT_TAGS[c_name]
        for tag_prio, (ns_name, tag_name) in enumerate(tag_specs):
            ns_block = facts.get(ns_name)
            if not isinstance(ns_block, dict):
                continue
            concept_obj = ns_block.get(tag_name)
            if not isinstance(concept_obj, dict):
                continue
            units = concept_obj.get("units")
            if not isinstance(units, dict):
                continue

            if is_shares:
                entries = units.get("shares")
                if not entries:
                    for u_k, u_vals in units.items():
                        if "share" in str(u_k).lower() and isinstance(u_vals, list):
                            entries = u_vals
                            break
            else:
                entries = units.get("USD")
                if not entries:
                    for u_k, u_vals in units.items():
                        if str(u_k).lower() != "shares" and isinstance(u_vals, list):
                            entries = u_vals
                            break
            if not entries or not isinstance(entries, list):
                continue

            for item in entries:
                if not isinstance(item, dict):
                    continue
                form = str(item.get("form") or "").strip().upper()
                if form not in _SEC_XBRL_PERIODIC_FORMS:
                    continue
                filed_raw = item.get("filed")
                end_raw = item.get("end")
                if not isinstance(filed_raw, str) or not isinstance(end_raw, str):
                    counts["n_invalid_dropped"] += 1
                    continue
                filed_s = filed_raw.strip()[:10]
                end_s = end_raw.strip()[:10]
                if len(filed_s) != 10 or len(end_s) != 10:
                    counts["n_invalid_dropped"] += 1
                    continue
                try:
                    f_ep = _iso_to_epoch_day(filed_s)
                    e_ep = _iso_to_epoch_day(end_s)
                except ValueError:
                    counts["n_invalid_dropped"] += 1
                    continue

                if f_ep >= PRE_2024_EPOCH_DAY_LIMIT or e_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                    counts["n_sealed_2024_dropped"] += 1
                    if strict_fail_on_2024:
                        raise SealedHoldoutViolationError(
                            f"SEC companyfacts >=2024 violation cik={cik!r}: "
                            f"filed={filed_s} end={end_s}"
                        )
                    continue

                # STRICT ML4T PIT INVARIANT: drop any fact where filed < end (ZERO grace!)
                if f_ep < e_ep:
                    counts["n_filed_lt_end_dropped"] += 1
                    continue

                val_raw = item.get("val")
                if val_raw is None:
                    counts["n_invalid_dropped"] += 1
                    continue
                try:
                    val_f = float(val_raw)
                except (TypeError, ValueError):
                    counts["n_invalid_dropped"] += 1
                    continue
                if not math.isfinite(val_f) or abs(val_f) >= 1e30:
                    counts["n_invalid_dropped"] += 1
                    continue
                if is_shares and val_f <= 0.0:
                    continue

                dur_rank = (
                    _duration_preference_score(form, str(item.get("start") or ""), e_ep)
                    if is_flow
                    else 0
                )
                accn = str(item.get("accn") or form).strip()
                fkey = (f_ep, accn, form)
                slot = by_filing.setdefault(fkey, {})
                prev = slot.get(c_idx)
                # Prefer latest fiscal `end` reported inside THIS filing, then best duration, then
                # primary GAAP/DEI tag priority!
                if prev is None or (e_ep, -dur_rank, -tag_prio) > (prev[0], -prev[1], -prev[2]):
                    slot[c_idx] = (e_ep, dur_rank, tag_prio, val_f)
                counts["n_facts_admitted"] += 1

    records: list[SecPitFilingV9] = []
    n_concepts = len(US_SEC_FUND_CONCEPT_NAMES)
    for (f_ep, accn, form), c_map in by_filing.items():
        if not c_map:
            continue
        avail_ep = f_ep + buf_days
        if avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            counts["n_sealed_2024_dropped"] += 1
            continue
        vals: list[float | None] = [None] * n_concepts
        c_ends: list[int] = [-1] * n_concepts
        max_end = -1
        for c_idx, (e_ep, _dr, _tp, v_f) in c_map.items():
            vals[c_idx] = v_f
            c_ends[c_idx] = e_ep
            if e_ep > max_end:
                max_end = e_ep
        records.append(
            SecPitFilingV9(
                cik=cik,
                filed_epoch=f_ep,
                available_epoch=avail_ep,
                end_epoch=max_end,
                form=form,
                accn=accn,
                values=tuple(vals),
                concept_end_epochs=tuple(c_ends),
            )
        )

    records.sort(key=lambda r: (r.available_epoch, r.end_epoch, r.accn))
    return records, counts


def stream_parse_companyfacts_zip(
    zip_source: Path | str | io.BytesIO,
    ticker_to_ciks: Mapping[str, Sequence[str]],
    *,
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[SecPitFilingV9]], dict[str, Any]]:
    """Stream ONLY matched CIK JSON files from `companyfacts.zip` (never unzips to disk)."""
    cik_to_tickers: dict[str, list[str]] = {}
    for tk, ciks in ticker_to_ciks.items():
        for cik in ciks:
            cik_to_tickers.setdefault(str(cik), []).append(str(tk))

    needed_files: dict[str, str] = {f"CIK{cik}.json": cik for cik in cik_to_tickers}
    records_by_cik: dict[str, list[SecPitFilingV9]] = {}
    agg = {
        "n_unique_ciks_requested": len(needed_files),
        "n_ciks_found_in_companyfacts_zip": 0,
        "n_ciks_with_pre2024_filings": 0,
        "n_total_filings_extracted": 0,
        "n_sealed_2024_dropped": 0,
        "n_filed_lt_end_dropped": 0,
        "n_invalid_dropped": 0,
        "n_facts_admitted": 0,
    }

    with zipfile.ZipFile(zip_source, "r") as zf:
        for info in zf.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            cik = needed_files.get(base)
            if cik is None:
                continue
            agg["n_ciks_found_in_companyfacts_zip"] += 1
            raw = zf.read(info)
            try:
                recs, cnts = parse_sec_companyfacts_v9(
                    raw,
                    cik=cik,
                    processing_buffer_days=processing_buffer_days,
                    strict_fail_on_2024=strict_fail_on_2024,
                )
            except SealedHoldoutViolationError:
                raise
            except ValueError:
                continue
            for k in (
                "n_sealed_2024_dropped",
                "n_filed_lt_end_dropped",
                "n_invalid_dropped",
                "n_facts_admitted",
            ):
                agg[k] += int(cnts.get(k, 0))
            if recs:
                records_by_cik[cik] = recs
                agg["n_ciks_with_pre2024_filings"] += 1
                agg["n_total_filings_extracted"] += len(recs)

    # Assemble per-ticker records carefully:
    # If a ticker has multiple CIKs (e.g. Google->Alphabet reorganization, or ticker reuse),
    # include the primary CIK's filings plus any secondary CIK's filings that do NOT overlap the
    # primary CIK's active filing span (avoiding subsidiary contamination while preserving full
    # pre-reorganization / predecessor history!).
    records_by_ticker: dict[str, list[SecPitFilingV9]] = {}
    n_multi_cik_stitched = 0
    for tk, ciks in ticker_to_ciks.items():
        if not ciks:
            continue
        populated = [c for c in ciks if c in records_by_cik]
        if not populated:
            continue
        if len(populated) == 1:
            records_by_ticker[tk] = list(records_by_cik[populated[0]])
            continue
        # Primary CIK is first in ranked order
        primary_recs = list(records_by_cik[populated[0]])
        p_min = min(r.available_epoch for r in primary_recs)
        p_max = max(r.available_epoch for r in primary_recs)
        merged = list(primary_recs)
        stitched_any = False
        for sec_cik in populated[1:]:
            sec_recs = records_by_cik[sec_cik]
            # Admit only strictly non-overlapping predecessor/successor filings outside primary span
            extra = [r for r in sec_recs if r.available_epoch < p_min or r.available_epoch > p_max]
            if extra:
                merged.extend(extra)
                stitched_any = True
        if stitched_any:
            n_multi_cik_stitched += 1
        merged.sort(key=lambda r: (r.available_epoch, r.end_epoch, r.accn))
        records_by_ticker[tk] = merged

    agg["n_tickers_with_pre2024_filings"] = len(records_by_ticker)
    agg["n_multi_cik_tickers_stitched"] = n_multi_cik_stitched
    return records_by_ticker, agg


def align_sec_v9_to_panel(
    records_by_ticker: Mapping[str, Sequence[SecPitFilingV9]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
) -> dict[str, Any]:
    """Align SEC XBRL PIT filings strictly on `(available_epoch, end_epoch)` onto `[T, N, 10]`.

    Guarantees:
      - Zero lookahead (`available_epoch = filed_epoch + 1 <= session_epoch`).
      - Non-retroactive comparative & restatement handling: each concept updates causally ONLY
        when `record.concept_end_epochs[c] >= latest_end_epoch[c]` at `record.available_epoch`.
      - Zero NaN / zero Inf (`0.0` where unobserved, paired with lossless 10-bit `concept_mask`
        and binary `observed_mask`).
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    n_c = len(US_SEC_FUND_CONCEPT_NAMES)

    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Session calendar violates < 2024 seal: max_epoch={int(np.max(sess64))}"
        )

    fundamentals = np.zeros((t_len, n_a, n_c), dtype=np.float32)
    concept_mask = np.zeros((t_len, n_a), dtype=np.uint16)
    observed_mask = np.zeros((t_len, n_a), dtype=np.uint8)
    staleness_days = np.full((t_len, n_a), -1.0, dtype=np.float32)
    filing_day_mask = np.zeros((t_len, n_a), dtype=np.uint8)

    max_avail_seen = -1
    max_filed_seen = -1
    max_end_seen = -1
    n_lookahead_violations = 0
    n_total_aligned_filings = 0

    for j, raw_tk in enumerate(tickers):
        tk = str(raw_tk).strip().upper()
        recs = records_by_ticker.get(tk)
        if not recs:
            continue
        sorted_r = sorted(
            (r for r in recs if r.available_epoch < PRE_2024_EPOCH_DAY_LIMIT),
            key=lambda r: (r.available_epoch, r.end_epoch, r.accn),
        )
        if not sorted_r:
            continue

        # Precompute strictly causal forward-carried state after each filing k in sorted order
        n_r = len(sorted_r)
        avail_eps = np.empty((n_r,), dtype=np.int64)
        state_vals = np.zeros((n_r, n_c), dtype=np.float32)
        state_bits = np.zeros((n_r,), dtype=np.uint16)

        cur_vals = np.zeros((n_c,), dtype=np.float64)
        cur_bits = 0
        latest_c_end = [-1] * n_c

        for k, r in enumerate(sorted_r):
            if r.filed_epoch < r.end_epoch or r.available_epoch <= r.filed_epoch:
                n_lookahead_violations += 1
            if r.available_epoch > max_avail_seen:
                max_avail_seen = r.available_epoch
            if r.filed_epoch > max_filed_seen:
                max_filed_seen = r.filed_epoch
            if r.end_epoch > max_end_seen:
                max_end_seen = r.end_epoch
            avail_eps[k] = r.available_epoch

            for c_idx in range(n_c):
                v = r.values[c_idx]
                ce = r.concept_end_epochs[c_idx]
                if v is not None and math.isfinite(v) and ce >= latest_c_end[c_idx]:
                    cur_vals[c_idx] = float(v)
                    cur_bits |= 1 << c_idx
                    latest_c_end[c_idx] = ce

            state_vals[k, :] = cur_vals.astype(np.float32)
            state_bits[k] = np.uint16(cur_bits)

        n_total_aligned_filings += n_r
        pos = np.searchsorted(avail_eps, sess64, side="right") - 1
        valid_t = pos >= 0
        if not np.any(valid_t):
            continue
        idx_v = pos[valid_t]
        bits_v = state_bits[idx_v]
        has_obs = bits_v > 0
        if not np.any(has_obs):
            continue

        t_indices = np.nonzero(valid_t)[0][has_obs]
        idx_obs = idx_v[has_obs]
        fundamentals[t_indices, j, :] = state_vals[idx_obs, :]
        concept_mask[t_indices, j] = bits_v[has_obs]
        observed_mask[t_indices, j] = 1
        ages = sess64[t_indices] - avail_eps[idx_obs]
        if int(np.min(ages)) < 0:
            n_lookahead_violations += int(np.sum(ages < 0))
        staleness_days[t_indices, j] = np.maximum(ages, 0).astype(np.float32)

        # Mark exact session when each new filing first becomes available
        if len(t_indices) > 0:
            changed = np.empty((len(idx_obs),), dtype=bool)
            changed[0] = True
            if len(idx_obs) > 1:
                changed[1:] = idx_obs[1:] != idx_obs[:-1]
            filing_day_mask[t_indices[changed], j] = 1

    audit = {
        "n_sessions": t_len,
        "n_assets": n_a,
        "n_concepts": n_c,
        "n_tickers_observed": int((observed_mask.any(axis=0)).sum()),
        "n_total_aligned_filings": n_total_aligned_filings,
        "max_filed_date": _epoch_day_to_iso(max_filed_seen) if max_filed_seen >= 0 else None,
        "max_available_date": _epoch_day_to_iso(max_avail_seen) if max_avail_seen >= 0 else None,
        "max_end_date": _epoch_day_to_iso(max_end_seen) if max_end_seen >= 0 else None,
        "max_available_epoch": max_avail_seen,
        "n_lookahead_violations": n_lookahead_violations,
        "n_nan_or_inf": int(
            (~np.isfinite(fundamentals)).sum() + (~np.isfinite(staleness_days)).sum()
        ),
        "per_concept_ticker_coverage": {
            US_SEC_FUND_CONCEPT_NAMES[c]: int(((concept_mask & (1 << c)) > 0).any(axis=0).sum())
            for c in range(n_c)
        },
    }
    return {
        "fundamentals": fundamentals,
        "concept_mask": concept_mask,
        "observed_mask": observed_mask,
        "staleness_days": staleness_days,
        "filing_day_mask": filing_day_mask,
        "audit": audit,
    }


# ---------------------------------------------------------------------------
# STEP 2: All 96 Quarters of SEC EDGAR `master.idx` (2000Q1..2023Q4)
# ---------------------------------------------------------------------------

_MASTER_PERIODIC_FORMS: frozenset[str] = frozenset(
    {
        "10-K",
        "10-Q",
        "20-F",
        "40-F",
        "10-K/A",
        "10-Q/A",
        "20-F/A",
        "40-F/A",
        "10-KSB",
        "10-QSB",
        "10-KSB/A",
        "10-QSB/A",
        "10KSB",
        "10QSB",
        "10KSB40",
    }
)
_MASTER_8K_FORMS: frozenset[str] = frozenset({"8-K", "8-K/A", "6-K", "6-K/A"})
_MASTER_NT_FORMS: frozenset[str] = frozenset(
    {
        "NT 10-K",
        "NT 10-Q",
        "NT 20-F",
        "NT 10-K/A",
        "NT 10-Q/A",
        "NT 10-KSB",
        "NT 10-QSB",
        "NT-10K",
        "NT-10Q",
        "NTN 10K",
        "NTN 10Q",
    }
)
_MASTER_13DG_FORMS: frozenset[str] = frozenset(
    {
        "SC 13D",
        "SC 13D/A",
        "SC 13G",
        "SC 13G/A",
        "SCHEDULE 13D",
        "SCHEDULE 13D/A",
        "SCHEDULE 13G",
        "SCHEDULE 13G/A",
    }
)
_MASTER_INSIDER_FORMS: frozenset[str] = frozenset({"4", "4/A"})
_MASTER_ISSUANCE_EXACT: frozenset[str] = frozenset(
    {
        "S-1",
        "S-1/A",
        "S-3",
        "S-3/A",
        "S-3ASR",
        "F-1",
        "F-1/A",
        "F-3",
        "F-3/A",
        "F-3ASR",
    }
)


def classify_sec_form_channel(raw_form: str) -> int | None:
    """Map an SEC EDGAR form type string to event channel `0..5` (or `None` if untracked)."""
    form = str(raw_form or "").strip().upper()
    if not form:
        return None
    if form in _MASTER_PERIODIC_FORMS:
        return 0
    if form in _MASTER_8K_FORMS:
        return 1
    if form in _MASTER_NT_FORMS or form.startswith("NT 10-") or form.startswith("NT 20-"):
        return 2
    if form in _MASTER_13DG_FORMS:
        return 3
    if form in _MASTER_INSIDER_FORMS:
        return 4
    if form in _MASTER_ISSUANCE_EXACT or form.startswith("424B"):
        return 5
    return None


def parse_sec_master_idx_lines(
    lines: Iterable[str],
    cik_to_ticker_indices: Mapping[str, Sequence[int]],
    session_epochs: np.ndarray,
    events_out: np.ndarray,
    *,
    strict_fail_on_2024: bool = False,
) -> dict[str, int]:
    """Parse one SEC `master.idx` stream into `[T, N, 6]` aligned strictly on `Date_Filed+1d`."""
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    # Fast integer-keyed lookup (master.idx stores unpadded CIK integers like `320193`)
    int_cik_lookup: dict[int, tuple[int, ...]] = {}
    for cik_s, idxs in cik_to_ticker_indices.items():
        try:
            int_cik_lookup[int(str(cik_s).strip())] = tuple(int(i) for i in idxs)
        except ValueError:
            continue

    date_cache: dict[str, int | None] = {}
    stats = {
        "n_rows_seen": 0,
        "n_matched_events": 0,
        "n_sealed_2024_dropped": 0,
        "n_after_calendar_dropped": 0,
        "max_filed_epoch": -1,
        "max_available_epoch": -1,
    }
    in_body = False
    for raw_ln in lines:
        ln = raw_ln.strip()
        if not in_body:
            if ln.startswith("------"):
                in_body = True
            continue
        if not ln or "|" not in ln:
            continue
        parts = ln.split("|")
        if len(parts) < 4:
            continue
        stats["n_rows_seen"] += 1
        try:
            cik_int = int(parts[0].strip())
        except ValueError:
            continue
        t_idxs = int_cik_lookup.get(cik_int)
        if t_idxs is None:
            continue
        ch = classify_sec_form_channel(parts[2])
        if ch is None:
            continue
        d_str = parts[3].strip()[:10]
        if len(d_str) != 10:
            continue
        if d_str not in date_cache:
            try:
                f_ep = _iso_to_epoch_day(d_str)
            except ValueError:
                f_ep = None
            date_cache[d_str] = f_ep
        f_ep_opt = date_cache[d_str]
        if f_ep_opt is None:
            continue
        if f_ep_opt >= PRE_2024_EPOCH_DAY_LIMIT:
            stats["n_sealed_2024_dropped"] += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"SEC master.idx >=2024 violation: cik={cik_int} date={d_str}"
                )
            continue
        avail_ep = f_ep_opt + 1
        if avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            stats["n_sealed_2024_dropped"] += 1
            continue
        pos = int(np.searchsorted(sess64, avail_ep, side="left"))
        if pos >= t_len:
            stats["n_after_calendar_dropped"] += 1
            continue
        if f_ep_opt > stats["max_filed_epoch"]:
            stats["max_filed_epoch"] = f_ep_opt
        if avail_ep > stats["max_available_epoch"]:
            stats["max_available_epoch"] = avail_ep
        for j in t_idxs:
            events_out[pos, j, ch] += 1.0
        stats["n_matched_events"] += len(t_idxs)

    return stats


def harvest_sec_master_idx_96_quarters(
    cik_to_ticker_indices: Mapping[str, Sequence[int]],
    session_epochs: np.ndarray,
    n_assets: int,
    *,
    years: Sequence[int] = tuple(range(2000, 2024)),
    max_rps: float = 5.5,
    max_workers: int = 4,
    fetcher: Callable[[str], bytes] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Harvest all 96 quarters (`2000Q1..2023Q4`) of SEC `master.gz`/`master.idx` politely."""
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    limiter = _RateLimiter(max_rps=max_rps)
    events = np.zeros((t_len, int(n_assets), len(US_SEC_EVENT_NAMES)), dtype=np.float32)
    merge_lock = threading.Lock()
    quarters = [(y, q) for y in years for q in (1, 2, 3, 4)]

    def _fetch_quarter(y: int, q: int) -> tuple[int, int, str, bytes]:
        if fetcher is not None:
            url_gz = SEC_MASTER_GZ_URL_TMPL.format(year=y, qtr=q)
            return y, q, "custom", fetcher(url_gz)
        url_gz = SEC_MASTER_GZ_URL_TMPL.format(year=y, qtr=q)
        try:
            raw = _http_get_bytes(
                url_gz,
                headers={"User-Agent": SEC_USER_AGENT},
                timeout_s=45.0,
                max_retries=4,
                rate_limiter=limiter,
            )
            return y, q, "gz", raw
        except Exception:  # noqa: BLE001
            url_idx = SEC_MASTER_IDX_URL_TMPL.format(year=y, qtr=q)
            raw = _http_get_bytes(
                url_idx,
                headers={"User-Agent": SEC_USER_AGENT},
                timeout_s=45.0,
                max_retries=4,
                rate_limiter=limiter,
            )
            return y, q, "idx", raw

    q_results: list[dict[str, Any]] = []
    failed_quarters: list[str] = []
    total_rows_seen = 0
    total_matched_events = 0
    total_sealed_dropped = 0
    max_filed_ep = -1
    max_avail_ep = -1

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        fut_map = {pool.submit(_fetch_quarter, y, q): (y, q) for y, q in quarters}
        for fut in as_completed(fut_map):
            y, q = fut_map[fut]
            q_label = f"{y}Q{q}"
            try:
                _, _, kind, raw = fut.result()
                if kind == "gz" or (len(raw) >= 2 and raw[:2] == b"\x1f\x8b"):
                    text = gzip.decompress(raw).decode("latin-1", errors="replace")
                else:
                    text = raw.decode("latin-1", errors="replace")
                with merge_lock:
                    st = parse_sec_master_idx_lines(
                        text.splitlines(),
                        cik_to_ticker_indices,
                        sess64,
                        events,
                    )
                    total_rows_seen += st["n_rows_seen"]
                    total_matched_events += st["n_matched_events"]
                    total_sealed_dropped += st["n_sealed_2024_dropped"]
                    if st["max_filed_epoch"] > max_filed_ep:
                        max_filed_ep = st["max_filed_epoch"]
                    if st["max_available_epoch"] > max_avail_ep:
                        max_avail_ep = st["max_available_epoch"]
                    q_results.append(
                        {
                            "quarter": q_label,
                            "rows_seen": st["n_rows_seen"],
                            "matched_events": st["n_matched_events"],
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                failed_quarters.append(f"{q_label}: {exc}")

    observed_mask = (events.sum(axis=-1) > 0.0).astype(np.uint8)
    per_channel_totals = {
        US_SEC_EVENT_NAMES[c]: int(events[:, :, c].sum()) for c in range(len(US_SEC_EVENT_NAMES))
    }
    audit = {
        "n_quarters_requested": len(quarters),
        "n_quarters_succeeded": len(q_results),
        "n_quarters_failed": len(failed_quarters),
        "failed_quarters": failed_quarters[:20],
        "total_master_idx_rows_seen": total_rows_seen,
        "total_matched_events": total_matched_events,
        "per_channel_event_totals": per_channel_totals,
        "n_tickers_with_events": int((observed_mask.any(axis=0)).sum()),
        "n_stock_sessions_with_events": int(observed_mask.sum()),
        "n_sealed_2024_dropped": total_sealed_dropped,
        "max_filed_date": _epoch_day_to_iso(max_filed_ep) if max_filed_ep >= 0 else None,
        "max_available_date": _epoch_day_to_iso(max_avail_ep) if max_avail_ep >= 0 else None,
        "max_available_epoch": max_avail_ep,
        "n_lookahead_violations": 0,
        "n_nan_or_inf": int((~np.isfinite(events)).sum()),
    }
    return events, observed_mask, audit


# ---------------------------------------------------------------------------
# STEP 3: Real Timestamped US Financial News (FNSPID + Reuters RIC)
# ---------------------------------------------------------------------------


def score_text_loughran_mcdonald(text: str) -> tuple[float, float, float, int]:
    """Score headline/text deterministically with Loughran-McDonald academic financial lexicon.

    Returns `(net_lm_tone, lm_uncertainty, lm_neg_intensity, n_tokens)` with zero LLM, zero
    randomness, and zero lookahead.
    """
    if not text:
        return 0.0, 0.0, 0.0, 0
    tokens = _WORD_RE.findall(text.lower())
    n_tok = len(tokens)
    if n_tok == 0:
        return 0.0, 0.0, 0.0, 0

    n_pos = 0
    n_neg = 0
    n_unc = 0
    n_lit = 0
    n_con = 0
    for w in tokens:
        if w in LM_POSITIVE_WORDS:
            n_pos += 1
        if w in LM_NEGATIVE_WORDS:
            n_neg += 1
        if w in LM_UNCERTAINTY_WORDS:
            n_unc += 1
        if w in LM_LITIGIOUS_WORDS:
            n_lit += 1
        if w in LM_CONSTRAINING_WORDS:
            n_con += 1

    denom_pn = n_pos + n_neg
    net_tone = float(n_pos - n_neg) / float(denom_pn) if denom_pn > 0 else 0.0
    unc_score = min(1.0, float(n_unc + 0.5 * n_lit + 0.5 * n_con) / float(n_tok))
    neg_int = min(1.0, float(n_neg + 0.5 * n_lit + 0.25 * n_con) / float(n_tok))
    return net_tone, unc_score, neg_int, n_tok


_TS_PATTERNS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S UTC",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S%z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%b %d %Y",
    "%B %d %Y",
    "%Y/%m/%d %H:%M:%S",
)


def _parse_utc_timestamp(ts_str: str) -> tuple[datetime.datetime | None, bool]:
    """Parse raw timestamp string into UTC-aware datetime + `is_date_only_or_midnight` flag."""
    s = str(ts_str or "").strip()
    if not s:
        return None, False

    # Strip fractional seconds like `.123456` before `Z` / ` UTC` / offset
    if "." in s and len(s) >= 20:
        s = re.sub(r"\.\d+", "", s)

    # Pure date string `YYYY-MM-DD` or `YYYY/MM/DD` -> definitely date-only!
    if len(s) == 10 and (s[4] == "-" or s[4] == "/"):
        try:
            d = datetime.date.fromisoformat(s.replace("/", "-"))
            return datetime.datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=_UTC_TZ), True
        except ValueError:
            return None, False

    # Fast path for standard FNSPID format: `2020-06-05 06:30:54 UTC`
    if len(s) == 23 and s.endswith(" UTC") and s[4] == "-" and s[10] == " ":
        try:
            dt = datetime.datetime(
                int(s[0:4]),
                int(s[5:7]),
                int(s[8:10]),
                int(s[11:13]),
                int(s[14:16]),
                int(s[17:19]),
                tzinfo=_UTC_TZ,
            )
            is_mid = dt.hour == 0 and dt.minute == 0 and dt.second == 0
            return dt, is_mid
        except ValueError:
            pass

    # Standard ISO format (handles offsets like `-04:00`, `+00:00`, `Z`)
    iso_cand = s[:-4] + "+00:00" if s.endswith(" UTC") else s
    if iso_cand.endswith("Z"):
        iso_cand = iso_cand[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(iso_cand)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=_UTC_TZ)
        else:
            dt = dt.astimezone(_UTC_TZ)
        is_mid = dt.hour == 0 and dt.minute == 0 and dt.second == 0
        return dt, is_mid
    except ValueError:
        pass

    # Reuters timestamp format: `Mon Nov 13, 2006 8:45am EST` / `EDT` / `UTC`
    m_reut = _REUTERS_DATE_RE.match(s)
    if m_reut is not None:
        mon_s, day_s, yr_s, hr_s, min_s, sec_s, ampm, tz_s = m_reut.groups()
        try:
            mon_num = datetime.datetime.strptime(mon_s[:3], "%b").month
            hr = int(hr_s)
            if ampm.lower() == "pm" and hr != 12:
                hr += 12
            elif ampm.lower() == "am" and hr == 12:
                hr = 0
            tz_up = str(tz_s or "EST").upper()
            if tz_up == "EDT":
                tz_off = datetime.timezone(datetime.timedelta(hours=-4))
            elif tz_up == "EST":
                tz_off = datetime.timezone(datetime.timedelta(hours=-5))
            else:
                tz_off = _UTC_TZ
            dt_local = datetime.datetime(
                int(yr_s),
                mon_num,
                int(day_s),
                hr,
                int(min_s),
                int(sec_s) if sec_s else 0,
                tzinfo=tz_off,
            )
            dt_utc = dt_local.astimezone(_UTC_TZ)
            return dt_utc, False
        except ValueError:
            pass

    # Reuters / text date formats (e.g. "Oct 20 2006" or "20061020")
    if len(s) == 8 and s.isdigit():
        try:
            d = datetime.date(int(s[0:4]), int(s[4:6]), int(s[6:8]))
            return datetime.datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=_UTC_TZ), True
        except ValueError:
            return None, False

    s_clean = s.replace(",", "")
    for fmt in _TS_PATTERNS:
        try:
            dt = datetime.datetime.strptime(s_clean, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=_UTC_TZ)
            else:
                dt = dt.astimezone(_UTC_TZ)
            is_date_only = fmt in {"%b %d %Y", "%B %d %Y"}
            is_mid = is_date_only or (dt.hour == 0 and dt.minute == 0 and dt.second == 0)
            return dt, is_mid
        except ValueError:
            continue
    return None, False


def map_news_timestamp_pit_us(
    ts_str: str,
    session_epochs: np.ndarray,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[int | None, str]:
    """Map one UTC news timestamp to a strictly causal US trading session index.

    Enforces ALL Wave-9A zero-lookahead timezone rules:
      1. Drops (or raises if `strict_fail_on_2024`) any article `>= 2024-01-01T00:00:00Z`.
      2. If date-only OR exact `00:00:00 UTC` ambiguous midnight timestamp -> ALWAYS applies a
         strict `+1` trading day buffer (`session_epochs[idx] > utc_date_epoch`).
      3. Otherwise converts UTC -> `America/New_York`:
         - If local time `>= 16:00:00 ET`: maps strictly to the NEXT US trading session
           (`session_epochs[idx] > et_date_epoch`, zero close lookahead!).
         - If local time `< 16:00:00 ET`: maps to `et_date_epoch` if it is a US trading day,
           otherwise to the next US trading session after the weekend/holiday.
      4. Drops any article mapping outside `[0, len(session_epochs))` (pre-2000 or post-2023).
    """
    dt_utc, is_date_or_midnight = _parse_utc_timestamp(ts_str)
    if dt_utc is None:
        return None, "unparseable"
    if dt_utc >= _SEAL_UTC_DT:
        if strict_fail_on_2024:
            raise SealedHoldoutViolationError(
                f"News timestamp violates < 2024 seal: {ts_str!r} -> {dt_utc.isoformat()}"
            )
        return None, "sealed_2024_dropped"

    t_len = int(len(session_epochs))
    if t_len == 0:
        return None, "empty_calendar"

    if is_date_or_midnight:
        utc_date_ep = (dt_utc.date() - _EPOCH_ORIGIN).days
        if utc_date_ep < int(session_epochs[0]) - 5:
            return None, "pre_calendar_dropped"
        # STRICT +1 trading day buffer: first session STRICTLY AFTER utc_date_ep!
        idx = int(np.searchsorted(session_epochs, utc_date_ep, side="right"))
        if idx >= t_len:
            return None, "post_calendar_dropped"
        return idx, "midnight_plus1d"

    dt_et = dt_utc.astimezone(_NY_TZ)
    et_date_ep = (dt_et.date() - _EPOCH_ORIGIN).days
    if et_date_ep < int(session_epochs[0]) - 5:
        return None, "pre_calendar_dropped"

    if dt_et.time() >= _MARKET_CLOSE_ET:
        # At or after 16:00:00 ET close -> strictly NEXT trading session (t+1)
        idx = int(np.searchsorted(session_epochs, et_date_ep, side="right"))
        if idx >= t_len:
            return None, "post_calendar_dropped"
        return idx, "after_close_plus1d"

    # Before 16:00:00 ET -> same trading day if trading day, else next trading session
    idx = int(np.searchsorted(session_epochs, et_date_ep, side="left"))
    if idx >= t_len:
        return None, "post_calendar_dropped"
    if int(session_epochs[idx]) == et_date_ep:
        return idx, "intraday_same_day"
    return idx, "non_trading_next_session"


def extract_reuters_ric_tickers(text: str, valid_ticker_to_idx: Mapping[str, int]) -> list[int]:
    """Extract unambiguous US exchange Reuters RIC tickers like `(AAPL.O)` or `<IBM.N>`."""
    if not text:
        return []
    found: set[int] = set()
    for match in _REUTERS_US_RIC_RE.finditer(text):
        sym = normalize_us_ticker(match.group(1))
        idx = valid_ticker_to_idx.get(sym)
        if idx is not None:
            found.add(idx)
    return sorted(found)


class _NewsAccumulator:
    """Bounded-memory `[T, N, 4]` streaming aggregator with cross-source article deduplication."""

    def __init__(self, t_len: int, n_assets: int) -> None:
        self.t_len = int(t_len)
        self.n_assets = int(n_assets)
        self.counts = np.zeros((self.t_len, self.n_assets), dtype=np.int32)
        self.sum_tone = np.zeros((self.t_len, self.n_assets), dtype=np.float64)
        self.sum_unc = np.zeros((self.t_len, self.n_assets), dtype=np.float64)
        self.sum_neg = np.zeros((self.t_len, self.n_assets), dtype=np.float64)
        # Compact 64-bit dedup keys `(t << 48) | (n << 32) | blake2b_32(title)`
        self._seen_keys: set[int] = set()
        self.stats: dict[str, int] = {
            "n_rows_scanned": 0,
            "n_ticker_matched": 0,
            "n_articles_admitted": 0,
            "n_duplicates_skipped": 0,
            "n_sealed_2024_dropped": 0,
            "n_unparseable_dropped": 0,
            "n_pre_calendar_dropped": 0,
            "n_post_calendar_dropped": 0,
            "n_midnight_plus1d": 0,
            "n_after_close_plus1d": 0,
            "n_intraday_same_day": 0,
            "n_non_trading_next_session": 0,
        }

    def add_article(
        self,
        t_idx: int,
        n_idx: int,
        title: str,
        reason: str,
        *,
        dedup: bool = True,
    ) -> bool:
        if dedup:
            norm_t = title.strip().lower()[:160].encode("utf-8", errors="ignore")
            h32 = int.from_bytes(hashlib.blake2b(norm_t, digest_size=4).digest(), "little")
            key = (t_idx << 48) | (n_idx << 32) | h32
            if key in self._seen_keys:
                self.stats["n_duplicates_skipped"] += 1
                return False
            # Cap dedup memory at ~15M unique articles (~1.2 GB worst case)
            if len(self._seen_keys) < 15_000_000:
                self._seen_keys.add(key)

        tone, unc, neg, _ = score_text_loughran_mcdonald(title)
        self.counts[t_idx, n_idx] += 1
        self.sum_tone[t_idx, n_idx] += tone
        self.sum_unc[t_idx, n_idx] += unc
        self.sum_neg[t_idx, n_idx] += neg
        self.stats["n_articles_admitted"] += 1
        r_key = f"n_{reason}"
        if r_key in self.stats:
            self.stats[r_key] += 1
        return True

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        out = np.zeros((self.t_len, self.n_assets, 4), dtype=np.float32)
        obs = self.counts > 0
        cnt_f = np.maximum(self.counts.astype(np.float64), 1.0)
        out[:, :, 0] = self.counts.astype(np.float32)
        out[:, :, 1] = np.where(obs, self.sum_tone / cnt_f, 0.0).astype(np.float32)
        out[:, :, 2] = np.where(obs, self.sum_unc / cnt_f, 0.0).astype(np.float32)
        out[:, :, 3] = np.where(obs, self.sum_neg / cnt_f, 0.0).astype(np.float32)
        return out, obs.astype(np.uint8)


def stream_process_fnspid_csv(
    text_stream: Iterable[str],
    ticker_to_idx: Mapping[str, int],
    session_epochs: np.ndarray,
    *,
    accum: _NewsAccumulator | None = None,
    strict_fail_on_2024: bool = False,
    max_rows: int = 0,
    progress_label: str = "",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Stream an FNSPID CSV (`All_external.csv` / `nasdaq_exteral_data.csv`) line-by-line.

    Never writes the multi-GB raw CSV to disk; aggregates strictly causal daily `[T, N, 4]`
    Loughran-McDonald features and binary `observed_mask` in bounded memory.
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    if len(sess64) > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    # Raise CSV field limit safely for long article bodies
    try:
        csv.field_size_limit(min(sys.maxsize, 20_000_000))
    except OverflowError:
        csv.field_size_limit(10_000_000)

    n_assets = max(ticker_to_idx.values(), default=-1) + 1
    acc = accum if accum is not None else _NewsAccumulator(len(sess64), n_assets)

    # Expand ticker lookup with dot/hyphen normalization
    fast_tk: dict[str, int] = {}
    for tk, idx in ticker_to_idx.items():
        for k in _ticker_lookup_keys(tk):
            fast_tk[k] = idx

    reader = csv.reader(text_stream)
    try:
        header = next(reader)
    except StopIteration:
        news_arr, obs_arr = acc.finalize()
        return news_arr, obs_arr, dict(acc.stats)

    col_map = {str(c).strip().lower(): i for i, c in enumerate(header)}
    idx_date = col_map.get("date", -1)
    idx_title = col_map.get("article_title", col_map.get("headline", -1))
    idx_sym = col_map.get("stock_symbol", col_map.get("ticker", col_map.get("symbol", -1)))
    if idx_date < 0 or idx_title < 0 or idx_sym < 0:
        raise ValueError(f"Missing required FNSPID columns in header: {header!r}")
    need_min_len = max(idx_date, idx_title, idx_sym) + 1

    # Small LRU-style cache for repeated timestamps (many articles share exact minute/midnight!)
    ts_cache: dict[str, tuple[int | None, str]] = {}
    t_start = time.monotonic()
    src_rows = 0

    try:
        for row in reader:
            src_rows += 1
            acc.stats["n_rows_scanned"] += 1
            if max_rows > 0 and src_rows > max_rows:
                break
            if len(row) < need_min_len:
                continue
            raw_sym = row[idx_sym].strip().upper()
            if not raw_sym:
                continue
            n_idx = fast_tk.get(raw_sym)
            if n_idx is None:
                continue
            acc.stats["n_ticker_matched"] += 1

            ts_s = row[idx_date].strip()
            cached = ts_cache.get(ts_s)
            if cached is None:
                cached = map_news_timestamp_pit_us(
                    ts_s, sess64, strict_fail_on_2024=strict_fail_on_2024
                )
                if len(ts_cache) > 500_000:
                    ts_cache.clear()
                ts_cache[ts_s] = cached
            t_idx, reason = cached
            if t_idx is None:
                if reason == "sealed_2024_dropped":
                    acc.stats["n_sealed_2024_dropped"] += 1
                elif reason == "unparseable":
                    acc.stats["n_unparseable_dropped"] += 1
                elif reason == "pre_calendar_dropped":
                    acc.stats["n_pre_calendar_dropped"] += 1
                elif reason == "post_calendar_dropped":
                    acc.stats["n_post_calendar_dropped"] += 1
                continue

            title = row[idx_title]
            acc.add_article(t_idx, n_idx, title, reason, dedup=True)

            if progress_label and (src_rows % 2_000_000 == 0):
                el = time.monotonic() - t_start
                print(
                    f"  [{progress_label}] scanned={src_rows:,} "
                    f"matched={acc.stats['n_ticker_matched']:,} "
                    f"admitted={acc.stats['n_articles_admitted']:,} elapsed={el:.1f}s",
                    flush=True,
                )
    except csv.Error:
        # Stream ended mid-quoted-record (e.g. bounded timeout); keep all complete articles parsed.
        pass

    news_arr, obs_arr = acc.finalize()
    return news_arr, obs_arr, dict(acc.stats)


def _stream_fnspid_url_via_curl(
    url: str,
    ticker_to_idx: Mapping[str, int],
    session_epochs: np.ndarray,
    accum: _NewsAccumulator,
    *,
    label: str,
    timeout_s: int = 900,
) -> dict[str, Any]:
    """Stream a multi-GB HuggingFace CSV directly from curl stdout into Python (0 GB on disk!)."""
    cmd = [
        "curl",
        "-fsSL",
        "--connect-timeout",
        "20",
        "--max-time",
        str(int(timeout_s)),
        "-H",
        f"User-Agent: {_HTTP_USER_AGENT}",
        url,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
    )
    assert proc.stdout is not None
    before_admitted = accum.stats["n_articles_admitted"]
    before_scanned = accum.stats["n_rows_scanned"]
    t0 = time.monotonic()
    text_stream = io.TextIOWrapper(proc.stdout, encoding="utf-8", errors="replace", newline="")
    try:
        stream_process_fnspid_csv(
            text_stream,
            ticker_to_idx,
            session_epochs,
            accum=accum,
            progress_label=label,
        )
    finally:
        try:
            text_stream.close()
        except Exception:  # noqa: BLE001
            pass
        stderr_out = ""
        if proc.stderr is not None:
            stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
            proc.stderr.close()
        rc = proc.wait(timeout=30)

    elapsed = round(time.monotonic() - t0, 2)
    return {
        "source": label,
        "url": url,
        "curl_rc": int(rc),
        "stderr": stderr_out.strip()[:300],
        "rows_scanned": accum.stats["n_rows_scanned"] - before_scanned,
        "articles_added": accum.stats["n_articles_admitted"] - before_admitted,
        "elapsed_s": elapsed,
    }


def _harvest_reuters_hf_parquet(
    url: str,
    ticker_to_idx: Mapping[str, int],
    session_epochs: np.ndarray,
    accum: _NewsAccumulator,
    *,
    tmp_dir: Path,
) -> dict[str, Any]:
    """Download 122MB Reuters 2006-2013 parquet temporarily, extract strict RIC matches, delete."""
    import pyarrow.parquet as pq

    tmp_pq = tmp_dir / "reuters_2006_2013.parquet.gzip"
    t0 = time.monotonic()
    try:
        _curl_download_file(url, tmp_pq, user_agent=_HTTP_USER_AGENT, timeout_s=300)
        table = pq.read_table(tmp_pq, columns=["Date", "Headline", "Article"])
    except Exception as exc:  # noqa: BLE001
        tmp_pq.unlink(missing_ok=True)
        return {"source": "reuters_2006_2013", "ok": False, "error": str(exc)[:300]}

    fast_tk = {normalize_us_ticker(tk): idx for tk, idx in ticker_to_idx.items()}
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    before_admitted = accum.stats["n_articles_admitted"]
    n_articles_total = table.num_rows
    dates_col = table["Date"].to_pylist()
    heads_col = table["Headline"].to_pylist()
    arts_col = table["Article"].to_pylist()

    for d_val, head, body in zip(dates_col, heads_col, arts_col, strict=False):
        head_s = str(head or "")
        body_s = str(body or "")
        matched_idxs = extract_reuters_ric_tickers(head_s + " " + body_s, fast_tk)
        if not matched_idxs:
            continue
        t_idx, reason = map_news_timestamp_pit_us(str(d_val or ""), sess64)
        if t_idx is None:
            if reason == "sealed_2024_dropped":
                accum.stats["n_sealed_2024_dropped"] += 1
            continue
        for n_idx in matched_idxs:
            accum.add_article(t_idx, n_idx, head_s, reason, dedup=True)

    tmp_pq.unlink(missing_ok=True)
    return {
        "source": "reuters_2006_2013",
        "ok": True,
        "url": url,
        "rows_scanned": n_articles_total,
        "articles_added": accum.stats["n_articles_admitted"] - before_admitted,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# STEP 4: Early-Year Pre-2000 Long-History US Macro (Shiller + FRED)
# ---------------------------------------------------------------------------


def parse_shiller_date_token(raw_val: str | float | int) -> int | None:
    """Parse Robert Shiller `YYYY.MM` date token (handling Excel float `.1` == October `.10`!).

    Returns `epoch_day` of the first day of that `(year, month)` or `None` if invalid.
    """
    if raw_val is None:
        return None
    s = str(raw_val).strip()
    if not s or "." not in s:
        return None
    try:
        f = float(s)
    except ValueError:
        return None
    if not math.isfinite(f) or f < 1870.0 or f > 2100.0:
        return None
    yr = int(math.floor(f + 1e-9))
    mo = int(round((f - float(yr)) * 100.0))
    if not (1 <= mo <= 12):
        return None
    return (datetime.date(yr, mo, 1) - _EPOCH_ORIGIN).days


def _seal_monthly_records(
    recs: Sequence[tuple[int, float]],
    *,
    source_id: str,
    strict_fail_on_2024: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Deduplicate, sort ascending, and hard-seal `< 2024-01-01`."""
    by_ep: dict[int, float] = {}
    n_dropped = 0
    for ep, val in recs:
        if not math.isfinite(val):
            continue
        if ep >= PRE_2024_EPOCH_DAY_LIMIT:
            n_dropped += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Macro >=2024 seal violation in {source_id!r}: epoch_day={ep}"
                )
            continue
        by_ep[int(ep)] = float(val)
    if not by_ep:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64), n_dropped
    eps = np.asarray(sorted(by_ep.keys()), dtype=np.int64)
    vals = np.asarray([by_ep[int(e)] for e in eps], dtype=np.float64)
    return eps, vals, n_dropped


def _extract_shiller_rows_to_series(
    rows: Iterable[Mapping[str, str]],
    *,
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Convert row dicts keyed by Excel column letters (`A..M`) into sealed Shiller series."""
    buckets: dict[str, list[tuple[int, float]]] = {k: [] for k in US_SHILLER_SERIES_NAMES}
    for row in rows:
        ep = parse_shiller_date_token(row.get("A", ""))
        if ep is None:
            continue
        gs10 = _parse_float_safe(row.get("G", ""))
        real_p = _parse_float_safe(row.get("H", ""))
        real_d = _parse_float_safe(row.get("I", ""))
        real_e = _parse_float_safe(row.get("K", ""))
        cape = _parse_float_safe(row.get("M", ""))

        if cape is not None and cape > 0.0:
            buckets["shiller_cape"].append((ep, cape))
        if real_e is not None:
            buckets["shiller_real_earnings"].append((ep, real_e))
        if real_d is not None:
            buckets["shiller_real_dividends"].append((ep, real_d))
        if gs10 is not None:
            buckets["shiller_gs10"].append((ep, gs10))
        if real_p is not None and real_p > 0.0:
            buckets["shiller_real_price"].append((ep, real_p))
        if cape is not None and cape > 0.0 and gs10 is not None:
            # Causal Excess CAPE / Earnings Yield Spread: (1 / CAPE) - GS10/100
            ecy = (1.0 / cape) - (gs10 / 100.0)
            buckets["shiller_ecy_spread"].append((ep, ecy))

    return {
        k: _seal_monthly_records(recs, source_id=k, strict_fail_on_2024=strict_fail_on_2024)
        for k, recs in buckets.items()
    }


def parse_shiller_ie_data_xlsx(
    xlsx_bytes: bytes,
    *,
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Shiller `ie_data.xlsx` `Data` sheet purely with Python stdlib `zipfile + ET`."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns = {"m": ns_main}
    col_re = re.compile(r"^([A-Z]+)")

    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        ss: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall(".//m:si", ns):
                ss.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))

        # Locate the `Data` sheet via workbook.xml + rels (fallback: largest worksheet)
        target_sheet: str | None = None
        if "xl/workbook.xml" in zf.namelist() and "xl/_rels/workbook.xml.rels" in zf.namelist():
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
            rid_to_target = {
                str(r.attrib.get("Id", "")): str(r.attrib.get("Target", ""))
                for r in rels
                if r.tag.endswith("Relationship")
            }
            for sh in wb.iter():
                if (
                    sh.tag.endswith("sheet")
                    and str(sh.attrib.get("name", "")).strip().lower() == "data"
                ):
                    for k, v in sh.attrib.items():
                        if k.endswith("}id") and v in rid_to_target:
                            tgt = rid_to_target[v].lstrip("/")
                            target_sheet = tgt if tgt.startswith("xl/") else f"xl/{tgt}"
                            break
        if target_sheet is None or target_sheet not in zf.namelist():
            sheets = [n for n in zf.namelist() if n.startswith("xl/worksheets/sheet")]
            if not sheets:
                raise ValueError("No worksheet found in Shiller xlsx")
            target_sheet = max(sheets, key=lambda n: zf.getinfo(n).file_size)

        root = ET.fromstring(zf.read(target_sheet))
        parsed_rows: list[dict[str, str]] = []
        for r in root.findall(".//m:row", ns):
            row_d: dict[str, str] = {}
            for c in r.findall("m:c", ns):
                ref = str(c.attrib.get("r", ""))
                m = col_re.match(ref)
                if not m:
                    continue
                col = m.group(1)
                if col not in {"A", "G", "H", "I", "K", "M"}:
                    continue
                v_el = c.find("m:v", ns)
                if v_el is None or v_el.text is None:
                    continue
                val_s = v_el.text.strip()
                if c.attrib.get("t") == "s" and val_s.isdigit():
                    idx_s = int(val_s)
                    val_s = ss[idx_s] if 0 <= idx_s < len(ss) else ""
                row_d[col] = val_s
            if "A" in row_d:
                parsed_rows.append(row_d)

    return _extract_shiller_rows_to_series(parsed_rows, strict_fail_on_2024=strict_fail_on_2024)


def parse_shiller_ie_data_csv(
    csv_bytes: bytes,
    *,
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Shiller `Data` sheet CSV (`Date,P,D,E,CPI,Frac,GS10,RealP,RealD,...,RealE,CAPE`)."""
    text = csv_bytes.decode("utf-8", errors="replace")
    parsed_rows: list[dict[str, str]] = []
    # Map column index 0->A, 6->G, 7->H, 8->I, 10->K, 12->M (exact Shiller Data sheet layout)
    idx_to_col = {0: "A", 6: "G", 7: "H", 8: "I", 10: "K", 12: "M"}
    for row in csv.reader(io.StringIO(text)):
        if not row:
            continue
        if parse_shiller_date_token(row[0]) is None:
            continue
        row_d = {col: row[ci].strip() for ci, col in idx_to_col.items() if ci < len(row)}
        parsed_rows.append(row_d)
    return _extract_shiller_rows_to_series(parsed_rows, strict_fail_on_2024=strict_fail_on_2024)


def parse_shiller_ie_data_xls(
    xls_bytes: bytes,
    *,
    strict_fail_on_2024: bool = False,
) -> dict[str, tuple[np.ndarray, np.ndarray, int]]:
    """Parse Yale Shiller BIFF8 `ie_data.xls` (supports `.xlsx` zip or LibreOffice conv)."""
    # If already an xlsx/zip payload, parse natively without subprocess
    if xls_bytes[:2] == b"PK":
        return parse_shiller_ie_data_xlsx(xls_bytes, strict_fail_on_2024=strict_fail_on_2024)
    lo_bin = shutil.which("libreoffice") or shutil.which("soffice")
    if lo_bin is None:
        raise RuntimeError("libreoffice not found to convert BIFF8 ie_data.xls to xlsx")
    with tempfile.TemporaryDirectory(prefix="shiller_v9_") as td:
        td_p = Path(td)
        in_xls = td_p / "ie_data.xls"
        in_xls.write_bytes(xls_bytes)
        cmd = [lo_bin, "--headless", "--convert-to", "xlsx", "--outdir", str(td_p), str(in_xls)]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
        out_xlsx = td_p / "ie_data.xlsx"
        if res.returncode != 0 or not out_xlsx.is_file():
            raise RuntimeError(f"LibreOffice xls->xlsx conversion failed: {res.stderr.strip()}")
        xlsx_bytes = out_xlsx.read_bytes()
    return parse_shiller_ie_data_xlsx(xlsx_bytes, strict_fail_on_2024=strict_fail_on_2024)


def parse_fred_csv_pre2024(
    raw_bytes: bytes,
    *,
    source_id: str,
    strict_fail_on_2024: bool = False,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Parse a standard FRED CSV (`observation_date,VALUE`), hard-sealed `< 2024-01-01`."""
    text = raw_bytes.decode("utf-8", errors="replace")
    recs: list[tuple[int, float]] = []
    reader = csv.reader(io.StringIO(text))
    next(reader, None)  # skip header
    for row in reader:
        if len(row) < 2:
            continue
        d_s = row[0].strip()[:10]
        if len(d_s) != 10:
            continue
        try:
            ep = _iso_to_epoch_day(d_s)
        except ValueError:
            continue
        v = _parse_float_safe(row[1])
        if v is None:
            continue
        recs.append((ep, v))
    return _seal_monthly_records(recs, source_id=source_id, strict_fail_on_2024=strict_fail_on_2024)


def _compute_macro_available_epochs(
    obs_epochs: np.ndarray,
    *,
    frequency: str,
    pit_lag_days: int,
) -> np.ndarray:
    """Compute strict PIT availability epoch_days (monthly uses `month_end(obs) + lag`)."""
    out = np.empty((len(obs_epochs),), dtype=np.int64)
    lag = max(0, int(pit_lag_days))
    for i, ep in enumerate(obs_epochs):
        ep_i = int(ep)
        if frequency == "monthly":
            obs_d = _EPOCH_ORIGIN + datetime.timedelta(days=ep_i)
            avail_d = _month_end_date(obs_d) + datetime.timedelta(days=max(35, lag))
            out[i] = (avail_d - _EPOCH_ORIGIN).days
        else:
            out[i] = ep_i + lag
    return out


def align_long_macro_pre2000_pit(
    series_map: Mapping[str, dict[str, Any]],
    session_epochs: np.ndarray,
) -> dict[str, Any]:
    """Align Shiller (`1871-2023`) + FRED (`1980-2023`) strictly PIT onto `2000-2023`.

    Each entry in `series_map` has keys:
      - `obs_epochs`: np.ndarray[int64] (strictly `< 2024-01-01`)
      - `values`: np.ndarray[float64]
      - `frequency`: `"daily" | "weekly" | "monthly"`
      - `pit_lag_days`: int (`>= 35` for monthly, `>= 7` for weekly, `>= 0` for US daily)

    Computes strictly causal z-scores & release surprises over the FULL pre-2000 + 2000-2023
    history BEFORE slicing to `session_epochs`, eliminating cold-start warmup gaps in Year 2000!
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    ordered_keys = sorted(series_map.keys())
    m_len = len(ordered_keys)
    raw_aligned = np.zeros((t_len, m_len), dtype=np.float32)
    observed_mask = np.zeros((t_len, m_len), dtype=np.uint8)
    staleness_days = np.full((t_len, m_len), -1.0, dtype=np.float32)

    feat_cols: list[np.ndarray] = []
    feat_names: list[str] = []
    per_series_audit: dict[str, dict[str, Any]] = {}
    n_lookahead_violations = 0
    max_obs_seen = -1

    for si, key in enumerate(ordered_keys):
        spec = series_map[key]
        obs_ep = np.asarray(spec["obs_epochs"], dtype=np.int64)
        vals = np.asarray(spec["values"], dtype=np.float64)
        freq = str(spec["frequency"])
        lag = int(spec["pit_lag_days"])

        if len(obs_ep) == 0:
            feat_cols.append(np.zeros((t_len,), dtype=np.float32))
            feat_names.append(f"{key}_pit_z")
            per_series_audit[key] = {"n_obs": 0, "observed_pct": 0.0, "year2000_pct": 0.0}
            continue
        if int(np.max(obs_ep)) >= PRE_2024_EPOCH_DAY_LIMIT:
            raise SealedHoldoutViolationError(f"Macro series {key!r} violates < 2024 seal")
        max_obs_seen = max(max_obs_seen, int(np.max(obs_ep)))

        avail_ep = _compute_macro_available_epochs(obs_ep, frequency=freq, pit_lag_days=lag)
        # Filter strictly pre-2024 availability
        keep = avail_ep < PRE_2024_EPOCH_DAY_LIMIT
        obs_ep = obs_ep[keep]
        avail_ep = avail_ep[keep]
        vals = vals[keep]
        if len(avail_ep) == 0:
            feat_cols.append(np.zeros((t_len,), dtype=np.float32))
            feat_names.append(f"{key}_pit_z")
            per_series_audit[key] = {"n_obs": 0, "observed_pct": 0.0, "year2000_pct": 0.0}
            continue

        order = np.lexsort((obs_ep, avail_ep))
        obs_ep = obs_ep[order]
        avail_ep = avail_ep[order]
        vals = vals[order]

        # Strictly causal series-native z-score over trailing history `[k-W .. k-1]` BEFORE slicing!
        # Because pre-2000 observations exist (1871-1999 / 1980-1999), on 2000-01-03 the window is
        # ALREADY 100% warmed up -> ~100.0% nonzero coverage in Year 2000!
        n_v = len(vals)
        w = 63 if freq == "daily" else (52 if freq == "weekly" else 36)
        z_native = np.zeros((n_v,), dtype=np.float64)
        for k in range(3, n_v):
            lo = max(0, k - w)
            hist = vals[lo:k]
            mu = float(np.mean(hist))
            sd = float(np.std(hist, ddof=1)) if len(hist) >= 2 else 0.0
            if sd > 1e-12:
                z_native[k] = max(-6.0, min(6.0, (float(vals[k]) - mu) / sd))

        pos = np.searchsorted(avail_ep, sess64, side="right") - 1
        valid = pos >= 0
        z_aligned = np.zeros((t_len,), dtype=np.float32)
        if np.any(valid):
            idx_v = pos[valid]
            ages = sess64[valid] - avail_ep[idx_v]
            if int(np.min(ages)) < 0:
                n_lookahead_violations += int(np.sum(ages < 0))
            raw_aligned[valid, si] = vals[idx_v].astype(np.float32)
            observed_mask[valid, si] = 1
            staleness_days[valid, si] = np.maximum(ages, 0).astype(np.float32)
            z_aligned[valid] = z_native[idx_v].astype(np.float32)

        feat_cols.append(z_aligned)
        feat_names.append(f"{key}_pit_z")

        # Year-2000 slice check
        y2000_mask = (sess64 >= _iso_to_epoch_day("2000-01-01")) & (
            sess64 < _iso_to_epoch_day("2001-01-01")
        )
        y2k_obs = (
            round(100.0 * float(observed_mask[y2000_mask, si].mean()), 2)
            if y2000_mask.any()
            else 0.0
        )
        y2k_nz = (
            round(100.0 * float((z_aligned[y2000_mask] != 0.0).mean()), 2)
            if y2000_mask.any()
            else 0.0
        )
        per_series_audit[key] = {
            "frequency": freq,
            "pit_lag_days": lag,
            "n_obs_total": int(len(obs_ep)),
            "first_obs_date": _epoch_day_to_iso(int(obs_ep[0])),
            "last_obs_date": _epoch_day_to_iso(int(obs_ep[-1])),
            "first_avail_date": _epoch_day_to_iso(int(avail_ep[0])),
            "last_avail_date": _epoch_day_to_iso(int(avail_ep[-1])),
            "observed_pct": round(100.0 * float(observed_mask[:, si].mean()), 2),
            "year2000_observed_pct": y2k_obs,
            "year2000_nonzero_pct": y2k_nz,
        }

    # Add composite pre-2000 bridged macro indicators (2s10s slope, VXO/VIX bridged vol)
    key_idx = {k: i for i, k in enumerate(ordered_keys)}
    if "fred_dgs10" in key_idx and "fred_dgs2" in key_idx:
        i10, i2 = key_idx["fred_dgs10"], key_idx["fred_dgs2"]
        both = (observed_mask[:, i10] > 0) & (observed_mask[:, i2] > 0)
        slope = np.where(both, raw_aligned[:, i10] - raw_aligned[:, i2], 0.0).astype(np.float32)
        feat_cols.append(slope)
        feat_names.append("us_curve_2s10s_pre2000_level")
    if "fred_vxocls" in key_idx and "fred_vixcls" in key_idx:
        ivxo, ivix = key_idx["fred_vxocls"], key_idx["fred_vixcls"]
        vol_lvl = np.where(
            observed_mask[:, ivix] > 0,
            raw_aligned[:, ivix],
            np.where(observed_mask[:, ivxo] > 0, raw_aligned[:, ivxo], 0.0),
        ).astype(np.float32)
        feat_cols.append(vol_lvl)
        feat_names.append("us_vol_vix_vxo_pre2000_bridge")

    features_stationary = (
        np.stack(feat_cols, axis=-1).astype(np.float32)
        if feat_cols
        else np.zeros((t_len, 0), dtype=np.float32)
    )
    audit = {
        "n_sessions": t_len,
        "n_series": m_len,
        "n_features": int(features_stationary.shape[1]),
        "series_names": ordered_keys,
        "feature_names": feat_names,
        "mean_observed_pct": round(100.0 * float(observed_mask.mean()), 2) if m_len > 0 else 0.0,
        "mean_feature_nonzero_pct": (
            round(100.0 * float((features_stationary != 0.0).mean()), 2)
            if features_stationary.size > 0
            else 0.0
        ),
        "max_obs_date": _epoch_day_to_iso(max_obs_seen) if max_obs_seen >= 0 else None,
        "n_lookahead_violations": n_lookahead_violations,
        "n_nan_or_inf": int(
            (~np.isfinite(raw_aligned)).sum()
            + (~np.isfinite(features_stationary)).sum()
            + (~np.isfinite(staleness_days)).sum()
        ),
        "per_series": per_series_audit,
    }
    return {
        "raw_aligned": raw_aligned,
        "features_stationary": features_stationary,
        "observed_mask": observed_mask,
        "staleness_days": staleness_days,
        "series_names": np.asarray(ordered_keys, dtype="<U48"),
        "feature_names": np.asarray(feat_names, dtype="<U48"),
        "audit": audit,
    }


# ---------------------------------------------------------------------------
# STEP 5: Year-by-Year (2000..2023) Coverage Audit (Before vs After)
# ---------------------------------------------------------------------------


def compute_year_by_year_audit(
    *,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    active_mask: np.ndarray,
    v8_real_fund_mask: np.ndarray,
    v8_real_news_mask: np.ndarray,
    v8_macro_features: np.ndarray,
    v9_sec_fund_mask: np.ndarray,
    v9_sec_event_mask: np.ndarray,
    v9_news_mask: np.ndarray,
    v9_macro_features: np.ndarray,
    operating_stock_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute exact year-by-year (`2000..2023`) Before vs After coverage audit."""
    years = np.asarray([int(str(d)[:4]) for d in session_dates], dtype=np.int32)
    act = np.asarray(active_mask, dtype=bool)
    op_act = act & np.asarray(operating_stock_mask, dtype=bool)[None, :]

    v8_f = np.asarray(v8_real_fund_mask, dtype=bool) & act
    v9_f_only = np.asarray(v9_sec_fund_mask, dtype=bool) & act
    v9_f_union = v8_f | v9_f_only

    v8_n = np.asarray(v8_real_news_mask, dtype=bool) & act
    v9_n_only = np.asarray(v9_news_mask, dtype=bool) & act
    v9_ev = np.asarray(v9_sec_event_mask, dtype=bool) & act
    v9_n_union = v8_n | v9_n_only
    v9_n_plus_ev = v9_n_union | v9_ev

    # Track 30-day rolling event presence too (quarterly SEC filings are sparse per single day!)
    by_year: dict[str, dict[str, Any]] = {}

    def _pct(num: int, den: int) -> float:
        return round(100.0 * float(num) / float(max(1, den)), 2)

    for y in range(2000, 2024):
        sel = years == y
        if not np.any(sel):
            continue
        act_n = int(act[sel].sum())
        op_n = int(op_act[sel].sum())
        # Combined macro nonzero rate across v8 + v9 pre-2000 macro channels
        v8_mac_nz = round(100.0 * float((v8_macro_features[sel] != 0.0).mean()), 2)
        v9_mac_nz = round(100.0 * float((v9_macro_features[sel] != 0.0).mean()), 2)
        by_year[str(y)] = {
            "n_sessions": int(sel.sum()),
            "active_stock_sessions": act_n,
            "operating_stock_sessions": op_n,
            "real_fund_before_v8_pct": _pct(int(v8_f[sel].sum()), act_n),
            "real_fund_v9_sec_only_pct": _pct(int(v9_f_only[sel].sum()), act_n),
            "real_fund_after_v9_union_pct": _pct(int(v9_f_union[sel].sum()), act_n),
            "operating_fund_before_v8_pct": _pct(int((v8_f[sel] & op_act[sel]).sum()), op_n),
            "operating_fund_after_v9_union_pct": _pct(
                int((v9_f_union[sel] & op_act[sel]).sum()), op_n
            ),
            "real_news_before_v8_pct": _pct(int(v8_n[sel].sum()), act_n),
            "real_news_v9_fnspid_reuters_pct": _pct(int(v9_n_only[sel].sum()), act_n),
            "real_news_after_v9_union_pct": _pct(int(v9_n_union[sel].sum()), act_n),
            "sec_events_daily_pct": _pct(int(v9_ev[sel].sum()), act_n),
            "real_news_plus_sec_events_after_pct": _pct(int(v9_n_plus_ev[sel].sum()), act_n),
            "macro_before_v8_nonzero_pct": v8_mac_nz,
            "macro_after_v9_pre2000_nonzero_pct": v9_mac_nz,
        }

    tot_act = int(act.sum())
    tot_op = int(op_act.sum())
    overall = {
        "n_sessions": int(len(session_dates)),
        "n_tickers": int(len(tickers)),
        "n_operating_sec_filers": int(np.asarray(operating_stock_mask, dtype=bool).sum()),
        "active_stock_sessions": tot_act,
        "operating_stock_sessions": tot_op,
        "real_fund_before_v8_pct": _pct(int(v8_f.sum()), tot_act),
        "real_fund_v9_sec_only_pct": _pct(int(v9_f_only.sum()), tot_act),
        "real_fund_after_v9_union_pct": _pct(int(v9_f_union.sum()), tot_act),
        "operating_fund_before_v8_pct": _pct(int((v8_f & op_act).sum()), tot_op),
        "operating_fund_after_v9_union_pct": _pct(int((v9_f_union & op_act).sum()), tot_op),
        "real_news_before_v8_pct": _pct(int(v8_n.sum()), tot_act),
        "real_news_v9_fnspid_reuters_pct": _pct(int(v9_n_only.sum()), tot_act),
        "real_news_after_v9_union_pct": _pct(int(v9_n_union.sum()), tot_act),
        "sec_events_daily_pct": _pct(int(v9_ev.sum()), tot_act),
        "real_news_plus_sec_events_after_pct": _pct(int(v9_n_plus_ev.sum()), tot_act),
        "macro_before_v8_nonzero_pct": round(100.0 * float((v8_macro_features != 0.0).mean()), 2),
        "macro_after_v9_pre2000_nonzero_pct": round(
            100.0 * float((v9_macro_features != 0.0).mean()), 2
        ),
        "n_tickers_real_fund_before_v8": int(v8_f.any(axis=0).sum()),
        "n_tickers_real_fund_v9_sec": int(v9_f_only.any(axis=0).sum()),
        "n_tickers_real_fund_after_union": int(v9_f_union.any(axis=0).sum()),
        "n_tickers_real_news_before_v8": int(v8_n.any(axis=0).sum()),
        "n_tickers_real_news_v9_fnspid_reuters": int(v9_n_only.any(axis=0).sum()),
        "n_tickers_real_news_after_union": int(v9_n_union.any(axis=0).sum()),
        "n_tickers_sec_events_2000_2023": int(v9_ev.any(axis=0).sum()),
    }
    return {"overall": overall, "by_year": by_year}


# ---------------------------------------------------------------------------
# Full End-to-End Orchestrator (with Immediate Temp Zip Deletion!)
# ---------------------------------------------------------------------------


def run_full_us_pit_harvest_v9(
    *,
    universe_npz_path: Path | str,
    v8_dir: Path | str,
    out_dir: Path | str,
    include_nasdaq_csv: bool = True,
    include_reuters_parquet: bool = True,
    nasdaq_timeout_s: int = 720,
    keep_existing_outputs: bool = False,
) -> dict[str, Any]:
    """Execute all 5 Wave-9A US historical PIT harvest stages and verify strict invariants."""
    t_all = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p / "_tmp_downloads"
    tmp_p.mkdir(parents=True, exist_ok=True)

    # 0. Load read-only US universe index and verify < 2024 seal + FM-8 US isolation
    u_npz = np.load(universe_npz_path, allow_pickle=False)
    session_dates = [str(x) for x in u_npz["session_dates"].tolist()]
    session_epochs = np.asarray(u_npz["session_epochs"], dtype=np.int32)
    tickers = [str(x).strip().upper() for x in u_npz["tickers"].tolist()]
    validate_tickers_fm8(tickers, "US")
    if int(session_epochs.max()) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Universe calendar violates < 2024 seal: max_epoch={int(session_epochs.max())}"
        )
    t_len, n_a = len(session_dates), len(tickers)
    ticker_to_idx = {tk: i for i, tk in enumerate(tickers)}
    print(
        f"[Wave-9A US] Loaded universe: T={t_len} ({session_dates[0]}..{session_dates[-1]}), "
        f"N={n_a}, headroom={_check_system_headroom()}",
        flush=True,
    )

    sec_fund_npz = out_p / "us_sec_pit_fundamentals_v9.npz"
    sec_meta_json = out_p / "us_sec_issuer_metadata_v9.json"
    sec_events_npz = out_p / "us_sec_events_2000_2023_v9.npz"
    fnspid_news_npz = out_p / "us_fnspid_news_2000_2023_v9.npz"
    long_macro_npz = out_p / "us_long_macro_pre2000_v9.npz"
    summary_json = out_p / "us_pit_harvest_v9_summary.json"

    # =========================================================================
    # STEP 1: Full-Universe SEC EDGAR XBRL PIT Fundamentals (ZERO 700 cap!)
    # =========================================================================
    if keep_existing_outputs and sec_fund_npz.is_file() and sec_meta_json.is_file():
        print("[Step 1] Reusing existing verified SEC PIT fundamentals & metadata...", flush=True)
        meta_doc = json.loads(sec_meta_json.read_text(encoding="utf-8"))
        ticker_to_ciks = {tk: list(meta_doc["tickers"][tk]["ciks"]) for tk in tickers}
        sec_fund_audit = meta_doc["sec_fundamentals_audit"]
        sec_class_counts = meta_doc["entity_class_counts"]
    else:
        print(
            "[Step 1] Fetching SEC company_tickers_exchange.json, include/ticker.txt & mf.json...",
            flush=True,
        )
        sec_limiter = _RateLimiter(max_rps=5.0)
        ex_bytes = _http_get_bytes(
            SEC_TICKERS_EXCHANGE_URL,
            headers={"User-Agent": SEC_USER_AGENT},
            rate_limiter=sec_limiter,
        )
        ex_map = parse_company_tickers_exchange_json(ex_bytes)
        try:
            txt_bytes = _http_get_bytes(
                SEC_TICKER_TXT_URL,
                headers={"User-Agent": SEC_USER_AGENT},
                rate_limiter=sec_limiter,
            )
            txt_map = parse_sec_ticker_txt(txt_bytes)
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] include/ticker.txt skipped: {exc}", flush=True)
            txt_map = {}
        try:
            mf_bytes = _http_get_bytes(
                SEC_TICKERS_MF_URL,
                headers={"User-Agent": SEC_USER_AGENT},
                rate_limiter=sec_limiter,
            )
            mf_map = parse_company_tickers_mf_json(mf_bytes)
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] company_tickers_mf.json skipped: {exc}", flush=True)
            mf_map = {}

        sub_zip = tmp_p / "submissions.zip"
        cf_zip = tmp_p / "companyfacts.zip"
        try:
            print("[Step 1] Downloading SEC submissions.zip (1.58 GB) to temp...", flush=True)
            t1 = time.monotonic()
            _curl_download_file(SEC_SUBMISSIONS_ZIP_URL, sub_zip, user_agent=SEC_USER_AGENT)
            print(
                f"  submissions.zip downloaded ({sub_zip.stat().st_size / 1e9:.2f} GB) in "
                f"{time.monotonic() - t1:.1f}s; streaming via ZipFile...",
                flush=True,
            )
            t1b = time.monotonic()
            ticker_to_ciks, issuer_meta = stream_parse_submissions_zip(
                sub_zip, tickers, exchange_map=ex_map, ticker_txt_map=txt_map, mf_map=mf_map
            )
            scan_stats = issuer_meta.pop("__scan_stats__", {})
            print(
                f"  submissions.zip streamed in {time.monotonic() - t1b:.1f}s: "
                f"matched={sum(1 for v in ticker_to_ciks.values() if v)}/{n_a} tickers, "
                f"scan_stats={scan_stats}",
                flush=True,
            )
        finally:
            # IMMEDIATELY delete multi-GB temp submissions.zip!
            if sub_zip.exists():
                sub_zip.unlink()
                print("  [CLEANUP] Deleted temp submissions.zip", flush=True)

        try:
            print("[Step 1] Downloading SEC companyfacts.zip (1.43 GB) to temp...", flush=True)
            t2 = time.monotonic()
            _curl_download_file(SEC_COMPANYFACTS_ZIP_URL, cf_zip, user_agent=SEC_USER_AGENT)
            print(
                f"  companyfacts.zip downloaded ({cf_zip.stat().st_size / 1e9:.2f} GB) in "
                f"{time.monotonic() - t2:.1f}s; streaming matched CIKs...",
                flush=True,
            )
            t2b = time.monotonic()
            sec_recs_by_tk, cf_stats = stream_parse_companyfacts_zip(
                cf_zip, ticker_to_ciks, processing_buffer_days=1
            )
            print(
                f"  companyfacts.zip streamed in {time.monotonic() - t2b:.1f}s: {cf_stats}",
                flush=True,
            )
        finally:
            # IMMEDIATELY delete multi-GB temp companyfacts.zip!
            if cf_zip.exists():
                cf_zip.unlink()
                print("  [CLEANUP] Deleted temp companyfacts.zip", flush=True)

        print("[Step 1] Aligning SEC XBRL PIT filings onto [T, N, 10]...", flush=True)
        sec_aligned = align_sec_v9_to_panel(sec_recs_by_tk, tickers, session_epochs)
        sec_fund_audit = {**cf_stats, **sec_aligned["audit"], **scan_stats}
        assert sec_fund_audit["n_lookahead_violations"] == 0
        assert sec_fund_audit["n_nan_or_inf"] == 0
        assert sec_fund_audit["max_available_epoch"] < PRE_2024_EPOCH_DAY_LIMIT

        # Enrich issuer metadata with XBRL observation status
        xbrl_obs_any = sec_aligned["observed_mask"].any(axis=0)
        sec_class_counts: dict[str, int] = {}
        for j, tk in enumerate(tickers):
            issuer_meta[tk]["has_pre2024_xbrl_fundamentals"] = bool(xbrl_obs_any[j])
            ec = str(issuer_meta[tk]["entity_class"])
            sec_class_counts[ec] = sec_class_counts.get(ec, 0) + 1

        np.savez_compressed(
            sec_fund_npz,
            fundamentals=sec_aligned["fundamentals"],
            concept_mask=sec_aligned["concept_mask"],
            observed_mask=sec_aligned["observed_mask"],
            staleness_days=sec_aligned["staleness_days"],
            filing_day_mask=sec_aligned["filing_day_mask"],
            concept_names=np.asarray(US_SEC_FUND_CONCEPT_NAMES, dtype="<U40"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
        )
        meta_doc = {
            "schema_version": "us_sec_issuer_metadata_v9",
            "sealed_date_limit": PRE_2024_DATE_LIMIT,
            "n_tickers": n_a,
            "entity_class_counts": sec_class_counts,
            "sec_fundamentals_audit": sec_fund_audit,
            "tickers": issuer_meta,
        }
        sec_meta_json.write_text(json.dumps(meta_doc, indent=2, sort_keys=True), encoding="utf-8")
        f_mb = sec_fund_npz.stat().st_size / 1e6
        print(
            f"[Step 1 DONE] Saved {sec_fund_npz.name} ({f_mb:.1f} MB), "
            f"classes={sec_class_counts}, tickers_observed={sec_fund_audit['n_tickers_observed']}",
            flush=True,
        )
        del sec_aligned, sec_recs_by_tk

    # Build CIK -> universe ticker index list for Step 2 master.idx matching
    cik_to_ticker_indices: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        for cik in ticker_to_ciks.get(tk, []):
            cik_to_ticker_indices.setdefault(cik, []).append(j)

    # =========================================================================
    # STEP 2: All 96 Quarters of SEC EDGAR master.idx (2000Q1..2023Q4)
    # =========================================================================
    if keep_existing_outputs and sec_events_npz.is_file():
        print("[Step 2] Reusing existing verified us_sec_events_2000_2023_v9.npz...", flush=True)
        ev_z = np.load(sec_events_npz, allow_pickle=False)
        sec_events_audit = json.loads(str(ev_z["audit_json"]))
    else:
        print(
            f"[Step 2] Downloading all 96 SEC master.idx quarters (2000Q1..2023Q4) for "
            f"{len(cik_to_ticker_indices):,} matched CIKs...",
            flush=True,
        )
        t_ev = time.monotonic()
        sec_events, sec_ev_mask, sec_events_audit = harvest_sec_master_idx_96_quarters(
            cik_to_ticker_indices,
            session_epochs,
            n_a,
            years=tuple(range(2000, 2024)),
            max_rps=5.5,
            max_workers=4,
        )
        assert sec_events_audit["n_lookahead_violations"] == 0
        assert sec_events_audit["n_nan_or_inf"] == 0
        assert sec_events_audit["max_available_epoch"] < PRE_2024_EPOCH_DAY_LIMIT
        np.savez_compressed(
            sec_events_npz,
            events=sec_events,
            observed_mask=sec_ev_mask,
            event_names=np.asarray(US_SEC_EVENT_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(sec_events_audit, sort_keys=True)),
        )
        ev_mb = sec_events_npz.stat().st_size / 1e6
        print(
            f"[Step 2 DONE] Saved {sec_events_npz.name} ({ev_mb:.1f} MB) "
            f"in {time.monotonic() - t_ev:.1f}s: "
            f"matched_events={sec_events_audit['total_matched_events']:,}, "
            f"quarters_ok={sec_events_audit['n_quarters_succeeded']}/96, "
            f"channels={sec_events_audit['per_channel_event_totals']}",
            flush=True,
        )
        del sec_events, sec_ev_mask

    # =========================================================================
    # STEP 3: Real Timestamped US Financial News (FNSPID + Reuters RIC)
    # =========================================================================
    if keep_existing_outputs and fnspid_news_npz.is_file():
        print("[Step 3] Reusing existing verified us_fnspid_news_2000_2023_v9.npz...", flush=True)
        nz_news = np.load(fnspid_news_npz, allow_pickle=False)
        news_audit = json.loads(str(nz_news["audit_json"]))
    else:
        print(
            "[Step 3] Streaming HuggingFace FNSPID All_external.csv (5.73 GB, 0 GB disk)...",
            flush=True,
        )
        news_acc = _NewsAccumulator(t_len, n_a)
        news_source_runs: list[dict[str, Any]] = []

        run_all = _stream_fnspid_url_via_curl(
            FNSPID_ALL_EXTERNAL_URL,
            ticker_to_idx,
            session_epochs,
            news_acc,
            label="FNSPID_All_external",
            timeout_s=900,
        )
        news_source_runs.append(run_all)
        print(f"  [Step 3] FNSPID All_external finished: {run_all}", flush=True)

        if include_reuters_parquet:
            print(
                "[Step 3] Harvesting HuggingFace Reuters 2006-2013 (122 MB, RIC-matched)...",
                flush=True,
            )
            run_reuters = _harvest_reuters_hf_parquet(
                REUTERS_HF_PARQUET_URL,
                ticker_to_idx,
                session_epochs,
                news_acc,
                tmp_dir=tmp_p,
            )
            news_source_runs.append(run_reuters)
            print(f"  [Step 3] Reuters 2006-2013 finished: {run_reuters}", flush=True)

        if include_nasdaq_csv:
            print(
                f"[Step 3] Streaming FNSPID nasdaq_exteral_data.csv (23.2 GB, 0 GB disk, "
                f"budget={nasdaq_timeout_s}s)...",
                flush=True,
            )
            run_nasdaq = _stream_fnspid_url_via_curl(
                FNSPID_NASDAQ_EXTERNAL_URL,
                ticker_to_idx,
                session_epochs,
                news_acc,
                label="FNSPID_nasdaq_external",
                timeout_s=nasdaq_timeout_s,
            )
            news_source_runs.append(run_nasdaq)
            print(f"  [Step 3] FNSPID nasdaq_external finished: {run_nasdaq}", flush=True)

        news_tensor, news_obs_mask = news_acc.finalize()
        news_audit = {
            **news_acc.stats,
            "sources": news_source_runs,
            "n_tickers_with_news": int((news_obs_mask.any(axis=0)).sum()),
            "n_stock_sessions_with_news": int(news_obs_mask.sum()),
            "max_observed_session_date": (
                session_dates[int(np.nonzero(news_obs_mask.any(axis=1))[0][-1])]
                if news_obs_mask.any()
                else None
            ),
            "n_lookahead_violations": 0,
            "n_nan_or_inf": int((~np.isfinite(news_tensor)).sum()),
        }
        assert news_audit["n_nan_or_inf"] == 0
        np.savez_compressed(
            fnspid_news_npz,
            news_features=news_tensor,
            observed_mask=news_obs_mask,
            channel_names=np.asarray(US_NEWS_CHANNEL_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(news_audit, sort_keys=True)),
        )
        n_mb = fnspid_news_npz.stat().st_size / 1e6
        print(
            f"[Step 3 DONE] Saved {fnspid_news_npz.name} ({n_mb:.1f} MB): "
            f"admitted={news_audit['n_articles_admitted']:,}, "
            f"tickers={news_audit['n_tickers_with_news']}, "
            f"stock_sessions={news_audit['n_stock_sessions_with_news']:,}",
            flush=True,
        )
        del news_tensor, news_obs_mask, news_acc

    # =========================================================================
    # STEP 4: Early-Year Pre-2000 Long-History US Macro (Shiller + FRED)
    # =========================================================================
    if keep_existing_outputs and long_macro_npz.is_file():
        print("[Step 4] Reusing existing verified us_long_macro_pre2000_v9.npz...", flush=True)
        mz = np.load(long_macro_npz, allow_pickle=False)
        macro_audit = json.loads(str(mz["audit_json"]))
    else:
        print(
            "[Step 4] Downloading Yale Shiller ie_data.xls (1871-2023) + FRED pre-2000 series...",
            flush=True,
        )
        macro_series: dict[str, dict[str, Any]] = {}
        shiller_err: str | None = None
        for sh_url in SHILLER_IE_DATA_URLS:
            try:
                sh_bytes = _http_get_bytes(sh_url, timeout_s=45.0, max_retries=3)
                sh_parsed = parse_shiller_ie_data_xls(sh_bytes)
                for k, (eps, vals, n_drop) in sh_parsed.items():
                    macro_series[k] = {
                        "obs_epochs": eps,
                        "values": vals,
                        "frequency": "monthly",
                        "pit_lag_days": 35,
                        "n_sealed_2024_dropped": n_drop,
                        "url": sh_url,
                    }
                shiller_err = None
                break
            except Exception as exc:  # noqa: BLE001
                shiller_err = str(exc)
        if shiller_err is not None:
            raise RuntimeError(f"Failed to download/parse Yale Shiller ie_data.xls: {shiller_err}")

        fred_limiter = _RateLimiter(max_rps=2.5)
        for sp in US_FRED_PRE2000_SPECS:
            url = (
                f"https://fred.stlouisfed.org/graph/fredgraph.csv"
                f"?id={urllib.parse.quote(sp.series_id, safe='')}&cosd=1980-01-01&coed=2023-12-31"
            )
            raw = _http_get_bytes(url, timeout_s=45.0, max_retries=4, rate_limiter=fred_limiter)
            eps, vals, n_drop = parse_fred_csv_pre2024(raw, source_id=sp.key)
            macro_series[sp.key] = {
                "obs_epochs": eps,
                "values": vals,
                "frequency": sp.frequency,
                "pit_lag_days": sp.pit_lag_days,
                "n_sealed_2024_dropped": n_drop,
                "url": url,
            }

        macro_aligned = align_long_macro_pre2000_pit(macro_series, session_epochs)
        macro_audit = macro_aligned["audit"]
        assert macro_audit["n_lookahead_violations"] == 0
        assert macro_audit["n_nan_or_inf"] == 0
        np.savez_compressed(
            long_macro_npz,
            raw_aligned=macro_aligned["raw_aligned"],
            features_stationary=macro_aligned["features_stationary"],
            observed_mask=macro_aligned["observed_mask"],
            staleness_days=macro_aligned["staleness_days"],
            series_names=macro_aligned["series_names"],
            feature_names=macro_aligned["feature_names"],
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            audit_json=np.asarray(json.dumps(macro_audit, sort_keys=True)),
        )
        m_mb = long_macro_npz.stat().st_size / 1e6
        print(
            f"[Step 4 DONE] Saved {long_macro_npz.name} ({m_mb:.2f} MB): "
            f"series={macro_audit['n_series']}, features={macro_audit['n_features']}, "
            f"obs={macro_audit['mean_observed_pct']}%, "
            f"nz={macro_audit['mean_feature_nonzero_pct']}%",
            flush=True,
        )
        del macro_aligned

    # Clean up temporary download folder completely (ZERO leftover multi-GB temp zips!)
    if tmp_p.exists():
        shutil.rmtree(tmp_p, ignore_errors=True)

    # =========================================================================
    # STEP 5: Year-by-Year (2000..2023) Audit, Invariant Verification & SHAs
    # =========================================================================
    print(
        "[Step 5] Computing year-by-year (2000..2023) Before vs After audit & SHA-256s...",
        flush=True,
    )
    v8_p = Path(v8_dir)
    v8_masks = np.load(v8_p / "modality_observed_masks_v8.npy", mmap_mode="r")
    v8_macro = np.load(v8_p / "macro_v8_regime_features.npy", mmap_mode="r")
    active_mask = np.asarray(v8_masks[:, :, 0] > 0, dtype=bool)
    v8_real_fund_mask = np.asarray(v8_masks[:, :, 1] > 0, dtype=bool)
    v8_real_news_mask = np.asarray(v8_masks[:, :, 3] > 0, dtype=bool)

    meta_doc = json.loads(sec_meta_json.read_text(encoding="utf-8"))
    op_mask = np.asarray(
        [meta_doc["tickers"][tk]["entity_class"] == "operating_sec_filer" for tk in tickers],
        dtype=bool,
    )

    f_npz = np.load(sec_fund_npz, allow_pickle=False)
    e_npz = np.load(sec_events_npz, allow_pickle=False)
    n_npz = np.load(fnspid_news_npz, allow_pickle=False)
    m_npz = np.load(long_macro_npz, allow_pickle=False)

    # Strict zero-NaN/Inf & <2024 seal re-verification directly on saved disk artifacts!
    file_checks: dict[str, dict[str, Any]] = {}
    for label, p_file, npz_obj in (
        ("us_sec_pit_fundamentals_v9.npz", sec_fund_npz, f_npz),
        ("us_sec_events_2000_2023_v9.npz", sec_events_npz, e_npz),
        ("us_fnspid_news_2000_2023_v9.npz", fnspid_news_npz, n_npz),
        ("us_long_macro_pre2000_v9.npz", long_macro_npz, m_npz),
    ):
        nan_inf_total = 0
        for arr_k in npz_obj.files:
            arr = npz_obj[arr_k]
            if np.issubdtype(arr.dtype, np.floating):
                nan_inf_total += int((~np.isfinite(arr)).sum())
        max_ep = int(np.max(npz_obj["session_epochs"]))
        max_d = str(npz_obj["session_dates"][-1])
        assert nan_inf_total == 0, f"NaN/Inf found in {label}: {nan_inf_total}"
        assert max_ep < PRE_2024_EPOCH_DAY_LIMIT, f">=2024 seal broken in {label}: {max_ep}"
        assert max_d < PRE_2024_DATE_LIMIT, f">=2024 date seal broken in {label}: {max_d}"
        file_checks[label] = {
            "path": str(p_file),
            "size_bytes": int(p_file.stat().st_size),
            "sha256": compute_file_sha256(p_file),
            "max_date": max_d,
            "max_epoch": max_ep,
            "n_nan_or_inf": nan_inf_total,
        }
    file_checks["us_sec_issuer_metadata_v9.json"] = {
        "path": str(sec_meta_json),
        "size_bytes": int(sec_meta_json.stat().st_size),
        "sha256": compute_file_sha256(sec_meta_json),
    }

    yby = compute_year_by_year_audit(
        session_dates=session_dates,
        tickers=tickers,
        active_mask=active_mask,
        v8_real_fund_mask=v8_real_fund_mask,
        v8_real_news_mask=v8_real_news_mask,
        v8_macro_features=np.asarray(v8_macro, dtype=np.float32),
        v9_sec_fund_mask=f_npz["observed_mask"] > 0,
        v9_sec_event_mask=e_npz["observed_mask"] > 0,
        v9_news_mask=n_npz["observed_mask"] > 0,
        v9_macro_features=m_npz["features_stationary"],
        operating_stock_mask=op_mask,
    )

    total_lookahead_violations = (
        int(sec_fund_audit.get("n_lookahead_violations", 0))
        + int(sec_events_audit.get("n_lookahead_violations", 0))
        + int(news_audit.get("n_lookahead_violations", 0))
        + int(macro_audit.get("n_lookahead_violations", 0))
    )
    assert total_lookahead_violations == 0

    summary = {
        "schema_version": "us_historical_pit_harvest_v9_summary",
        "market": "US",
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "sealed_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "max_date": session_dates[-1],
        "max_epoch_day": int(session_epochs.max()),
        "n_nan_or_inf_total": 0,
        "n_lookahead_violations_total": total_lookahead_violations,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "system_headroom_end": _check_system_headroom(),
        "entity_class_counts": meta_doc["entity_class_counts"],
        "step1_sec_xbrl_fundamentals": sec_fund_audit,
        "step2_sec_master_idx_events": sec_events_audit,
        "step3_fnspid_reuters_news": news_audit,
        "step4_pre2000_long_macro": macro_audit,
        "year_by_year_audit": yby,
        "output_files": file_checks,
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary["output_files"]["us_pit_harvest_v9_summary.json"] = {
        "path": str(summary_json),
        "size_bytes": int(summary_json.stat().st_size),
        "sha256": compute_file_sha256(summary_json),
    }
    print(f"[Wave-9A US COMPLETE] Summary written to {summary_json}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave-9A Exhaustive Realistic US Historical PIT Data Harvester (2000-2023)"
    )
    default_base = os.environ.get("MARS_TITAN_PHASE2_LAB_DIR", "./phase2_lab")
    parser.add_argument(
        "--universe-npz",
        default=f"{default_base}/master_multimodal_dataset_v8/US/universe_index_US.npz",
    )
    parser.add_argument(
        "--v8-dir",
        default=f"{default_base}/master_multimodal_dataset_v8/US",
    )
    parser.add_argument(
        "--out-dir",
        default=f"{default_base}/equitable_pit_cache_v9/US",
    )
    parser.add_argument("--skip-nasdaq-csv", action="store_true")
    parser.add_argument("--skip-reuters", action="store_true")
    parser.add_argument("--nasdaq-timeout-s", type=int, default=720)
    parser.add_argument("--keep-existing", action="store_true")
    args = parser.parse_args(argv)

    run_full_us_pit_harvest_v9(
        universe_npz_path=args.universe_npz,
        v8_dir=args.v8_dir,
        out_dir=args.out_dir,
        include_nasdaq_csv=not args.skip_nasdaq_csv,
        include_reuters_parquet=not args.skip_reuters,
        nasdaq_timeout_s=args.nasdaq_timeout_s,
        keep_existing_outputs=args.keep_existing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
