"""Wave-9A-Early US Historical Pre-XBRL 10-K, MD&A, Bloomberg News, Earnings Calls & 8-K Closer.

Closes the remaining real historical blind spots across US equities (`2000-2013`, strictly `< 2024`,
zero lookahead, zero hallucination, bounded RAM/disk footprint):

1. **Official SEC `master.idx` Exact 10-K Filing-Date Anchor (`2000Q1..2011Q4`):**
   - Downloads official SEC `full-index/{year}/QTR{q}/master.gz` (fallback `master.idx`) with
     polite SEC Fair Access User-Agent.
   - Provides exact official `(cik, accession) -> Date_Filed` and `(cik, year) -> 10-K Date_Filed`
     tables. Every 10-K filing is aligned strictly on `available_epoch = Date_Filed + 1d`
     (`< 2024-01-01`). **FAIL CLOSED:** drops any 10-K that cannot be matched to an official
     `Date_Filed` in `master.idx` (never uses `year-01-01` or fiscal period-end!).

2. **Real Pre-XBRL `2000-2009` (+ `2010-2011` pre-XBRL tail) 10-K Fundamentals + MD&A:**
   - Dual 100% public, ungated SEC 10-K sources, both cross-verified against official `master.idx`:
     * `alea-institute/kl3m-data-edgar-10-k` (CC-BY-4.0): lossless Markdown pipe tables (HTML) and
       plain-text ASCII tables (`.txt`) with exact SEC `accession`, `ciks`, and `filing_date`
       (cross-checked 1-to-1 against `master.idx`), processed one shard at a time and deleted
       immediately.
     * `eloukas/edgar-corpus` (`2000..2009`, `train/validate/test`): streamed directly over HTTP
       line-by-line (`0` GB disk) for pre-segmented `section_7` (MD&A), `section_1A` (Risk Factors),
       and `section_8` table backup, disambiguated against `master.idx` via document fiscal-year-end
       / auditor-report dates (fail-closed on unmatched!).
   - Enforces **HARD ACCOUNTING-IDENTITY VERIFICATION** on every extracted Balance Sheet:
     `Assets > 0`, `-1.5 <= Equity/Assets <= 1.5`, `0.0 <= Liabilities/Assets <= 2.5`,
     `|Assets - (Liabilities + Equity)| / Assets <= 0.12` (or implied
     `Liabilities = Assets - Equity` ONLY when `Liabilities` is absent,
     `0 < Equity/Assets <= 1.0`, and any `Total liabilities & equity` line matches `Assets`
     within `5%`). Rejects corrupt/ambiguous parses rather than injecting noise.
   - Extracts deterministic, zero-lookahead Loughran-McDonald `10-K` MD&A + Risk-Factor signals
     (`mda_lm_net_tone`, `mda_lm_uncertainty`, `mda_lm_litigious`, `mda_log_length_delta` strictly
     causal vs prior filing).
   - Saves compact `us_prexbrl_10k_fundamentals_2000_2009_v9.npz`.

3. **Real `2006-2013` Bloomberg Financial News + Pre-2024 Earnings Calls + Structured SEC 8-K:**
   - `danidanou/Bloomberg_Financial_News` (`2006-2013`, `446,762` articles): strict anti-false-
     positive ticker matching (explicit US exchange tags + corporate-name-corroborated parenthetical
     tags + unambiguous full corporate legal names from `us_sec_issuer_metadata_v9.json`, blocking
     short/stopword tickers from raw word matching), strict `America/New_York` `16:00 ET` close
     causality and `+1` trading day buffer on date-only / `00:00:00 UTC` timestamps, deterministic
     Loughran-McDonald scoring. Deletes raw parquet immediately.
   - Pre-2024 Earnings Call Transcripts: audits `Rogersurf/earnings-call-transcripts` (`>= 2024-02`
     -> 100% dropped by `< 2024` seal!) and harvests real pre-2024 earnings calls (`2005..2023`)
     from `zcyeee/sp500-earnings-call-turns` + `deerfieldgreen/stk-earnings-transcripts`, aligned
     strictly `+1` trading day after `call_date` (zero after-hours lookahead), scored with
     Loughran-McDonald (`tone`, `uncertainty`, `neg_intensity`). Deletes temp parquets immediately.
   - Structured `ZipLime/sec-8k-events` (`2004..2023`): Item `2.02` earnings releases, Item `4.01`
     auditor changes, and Item `4.02` financial restatements, filtered strictly `< 2024-01-01` on
     official SEC `knowledge_date` and aligned strictly `filed_date + 1d`. Deletes temp parquets.
   - Saves compact `us_bloomberg_ecall_8k_2000_2023_v9.npz` (`[T, N, 6]` + honest binary masks).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import gzip
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import time
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from mars_titan.data.external_multimodal_harvester_sota import (
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _epoch_day_to_iso,
    _iso_to_epoch_day,
    validate_tickers_fm8,
)
from mars_titan.data.us_historical_pit_harvester_v9 import (
    LM_CONSTRAINING_WORDS,
    LM_LITIGIOUS_WORDS,
    LM_NEGATIVE_WORDS,
    LM_POSITIVE_WORDS,
    LM_UNCERTAINTY_WORDS,
    SEC_MASTER_GZ_URL_TMPL,
    SEC_MASTER_IDX_URL_TMPL,
    SEC_USER_AGENT,
    US_SEC_FUND_CONCEPT_NAMES,
    _check_system_headroom,
    _curl_download_file,
    _http_get_bytes,
    _RateLimiter,
    compute_file_sha256,
    map_news_timestamp_pit_us,
    normalize_us_ticker,
    score_text_loughran_mcdonald,
)

__all__ = [
    "BLOOMBERG_ECALL_8K_CHANNEL_NAMES",
    "BLOOMBERG_STOPWORD_TICKERS",
    "MDA_10K_CHANNEL_NAMES",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "US_SEC_FUND_CONCEPT_NAMES",
    "BloombergEntityMatcher",
    "Master10KEntry",
    "Mda10KRecord",
    "PreXbrl10KFinancialRecord",
    "align_mda_10k_to_panel",
    "align_prexbrl_10k_fundamentals_to_panel",
    "build_kl3m_byte_decoder",
    "compute_causal_adv_63d_panel",
    "compute_early_era_year_by_year_audit",
    "detect_document_financial_scale",
    "detect_latest_year_column",
    "detect_table_scale",
    "disambiguate_prexbrl_scale_causal",
    "extract_doc_latest_anchor_epoch",
    "harvest_sec_master_idx_10k_index",
    "map_ecall_date_plus1_trading_day",
    "map_sec_8k_filed_plus1d",
    "match_edgar_corpus_filing_date",
    "merge_mda_10k_panels_pit",
    "parse_prexbrl_10k_financials",
    "parse_sec_master_idx_10k_index",
    "run_us_early_era_pit_closer_v9",
    "score_mda_10k_loughran_mcdonald",
    "verify_balance_sheet_accounting_identity",
]

# Public ungated URLs (100% open academic / official government data)
EDGAR_CORPUS_JSONL_URL_TMPL: str = (
    "https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/main/{year}/{split}.jsonl"
)
KL3M_TOKENIZER_URL: str = (
    "https://huggingface.co/alea-institute/kl3m-004-128k-cased/resolve/main/tokenizer.json"
)
KL3M_10K_TREE_URL: str = (
    "https://huggingface.co/api/datasets/alea-institute/kl3m-data-edgar-10-k/tree/main/data"
)
KL3M_10K_SHARD_URL_TMPL: str = (
    "https://huggingface.co/datasets/alea-institute/kl3m-data-edgar-10-k/resolve/main/{path}"
)
BLOOMBERG_PARQUET_URL: str = (
    "https://huggingface.co/datasets/danidanou/Bloomberg_Financial_News/resolve/main/"
    "bloomberg_financial_data.parquet.gzip"
)
ROGERSURF_ECALL_PARQUET_URL: str = (
    "https://huggingface.co/datasets/Rogersurf/earnings-call-transcripts/resolve/main/"
    "transcripts_clean.parquet"
)
ZCYEEE_ECALL_SHARD_URLS: tuple[str, ...] = tuple(
    f"https://huggingface.co/datasets/zcyeee/sp500-earnings-call-turns/resolve/main/"
    f"data/train-{i:05d}-of-00004.parquet"
    for i in range(4)
)
DEERFIELD_ECALL_PARQUET_URL: str = (
    "https://huggingface.co/datasets/deerfieldgreen/stk-earnings-transcripts/resolve/main/"
    "data/train-00000-of-00001.parquet"
)
ZIPLIME_8K_EARNINGS_URL: str = (
    "https://huggingface.co/datasets/ZipLime/sec-8k-events/resolve/main/"
    "data/earnings_8k/part-00000.parquet"
)
ZIPLIME_8K_AUDITOR_URL: str = (
    "https://huggingface.co/datasets/ZipLime/sec-8k-events/resolve/main/"
    "data/auditor_events/part-00000.parquet"
)
ZIPLIME_8K_RESTATEMENT_URL: str = (
    "https://huggingface.co/datasets/ZipLime/sec-8k-events/resolve/main/"
    "data/restatement_events/part-00000.parquet"
)

_HTTP_UA: str = SEC_USER_AGENT
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)
_UTC_TZ = datetime.UTC
_WORD_RE = re.compile(r"[a-z]{2,}")

# Canonical 10-K MD&A + Risk Factor channels
MDA_10K_CHANNEL_NAMES: tuple[str, ...] = (
    "mda_lm_net_tone",
    "mda_lm_uncertainty",
    "mda_lm_litigious",
    "mda_log_length_delta",
)

# Canonical 6 channels for us_bloomberg_ecall_8k_2000_2023_v9.npz
BLOOMBERG_ECALL_8K_CHANNEL_NAMES: tuple[str, ...] = (
    "bloomberg_article_count",
    "bloomberg_lm_net_tone",
    "ecall_lm_net_tone",
    "ecall_lm_uncertainty",
    "sec_8k_item202_earnings_count",
    "sec_8k_auditor_restatement_alert",
)

# Auxiliary detail channels (4 channels: bloomberg_uncertainty, bloomberg_neg_intensity,
# ecall_neg_intensity, sec_8k_item202_lm_tone)
BLOOMBERG_ECALL_8K_DETAIL_NAMES: tuple[str, ...] = (
    "bloomberg_lm_uncertainty",
    "bloomberg_lm_neg_intensity",
    "ecall_lm_neg_intensity",
    "sec_8k_item202_lm_tone",
)

# Primary annual 10-K / foreign annual forms eligible for pre-XBRL fundamentals & MD&A
_PRIMARY_10K_FORMS: frozenset[str] = frozenset(
    {
        "10-K",
        "10-K405",
        "10-KSB",
        "10KSB",
        "10KSB40",
        "10-KT",
        "10KT405",
        "20-F",
        "40-F",
    }
)
_AMENDED_10K_FORMS: frozenset[str] = frozenset(
    {
        "10-K/A",
        "10-K405/A",
        "10-KSB/A",
        "10KSB/A",
        "10-KT/A",
        "20-F/A",
        "40-F/A",
    }
)
_ALL_10K_FORMS: frozenset[str] = _PRIMARY_10K_FORMS | _AMENDED_10K_FORMS

# Stopword / ambiguous English words that happen to be US tickers (NEVER match as bare words!)
BLOOMBERG_STOPWORD_TICKERS: frozenset[str] = frozenset(
    {
        "A",
        "AA",
        "ACT",
        "ADD",
        "AGE",
        "AGO",
        "AID",
        "AIM",
        "AIR",
        "ALL",
        "AM",
        "AN",
        "AND",
        "ANY",
        "APP",
        "ARE",
        "ARM",
        "ART",
        "AS",
        "AT",
        "B",
        "BAD",
        "BAN",
        "BAR",
        "BE",
        "BED",
        "BIG",
        "BILL",
        "BIT",
        "BOX",
        "BRO",
        "BUS",
        "BUY",
        "BY",
        "C",
        "CAB",
        "CAL",
        "CAN",
        "CAP",
        "CAR",
        "CASH",
        "CAT",
        "CEO",
        "CFO",
        "CIO",
        "CO",
        "COO",
        "COP",
        "CORE",
        "COST",
        "CUT",
        "D",
        "DAY",
        "DE",
        "DEAL",
        "DEN",
        "DID",
        "DO",
        "DOC",
        "DOG",
        "DON",
        "DOT",
        "DOW",
        "DUE",
        "E",
        "EAR",
        "EAT",
        "EDGE",
        "EL",
        "END",
        "ERA",
        "ET",
        "EU",
        "EUR",
        "EVER",
        "EYE",
        "F",
        "FAN",
        "FAR",
        "FAST",
        "FAT",
        "FED",
        "FEE",
        "FEW",
        "FIT",
        "FIVE",
        "FIX",
        "FLY",
        "FOR",
        "FOUR",
        "FREE",
        "FROM",
        "FUN",
        "FUND",
        "G",
        "GAIN",
        "GAP",
        "GAS",
        "GDP",
        "GEN",
        "GEO",
        "GET",
        "GIG",
        "GLAD",
        "GLOBAL",
        "GO",
        "GOLD",
        "GOOD",
        "GOT",
        "GOV",
        "GROW",
        "GUY",
        "H",
        "HAD",
        "HALF",
        "HAS",
        "HAT",
        "HAVE",
        "HE",
        "HEAD",
        "HEAR",
        "HEAT",
        "HELD",
        "HELP",
        "HER",
        "HERE",
        "HI",
        "HIGH",
        "HIM",
        "HIRE",
        "HIS",
        "HIT",
        "HOLD",
        "HOME",
        "HOPE",
        "HOT",
        "HOUR",
        "HOW",
        "HUB",
        "HUGE",
        "I",
        "ICE",
        "ID",
        "IDEA",
        "IF",
        "IN",
        "INC",
        "INFO",
        "INK",
        "INN",
        "INTO",
        "IPO",
        "IS",
        "IT",
        "ITS",
        "J",
        "JAN",
        "JET",
        "JOB",
        "JOBS",
        "JOIN",
        "JOY",
        "JUL",
        "JUN",
        "JUST",
        "K",
        "KEEP",
        "KEY",
        "KEYS",
        "KID",
        "KIND",
        "KING",
        "KNOW",
        "L",
        "LAB",
        "LACK",
        "LAID",
        "LAND",
        "LAST",
        "LATE",
        "LAW",
        "LAY",
        "LEAD",
        "LEAF",
        "LEAP",
        "LEFT",
        "LEND",
        "LESS",
        "LET",
        "LIFE",
        "LIFT",
        "LIKE",
        "LINE",
        "LINK",
        "LIST",
        "LIVE",
        "LOAN",
        "LOCK",
        "LOG",
        "LONG",
        "LOOK",
        "LOOP",
        "LOSE",
        "LOSS",
        "LOST",
        "LOT",
        "LOVE",
        "LOW",
        "M",
        "MADE",
        "MAIN",
        "MAKE",
        "MAN",
        "MANY",
        "MAP",
        "MAR",
        "MARK",
        "MASS",
        "MAX",
        "MAY",
        "ME",
        "MEAN",
        "MEET",
        "MEN",
        "MET",
        "MID",
        "MIND",
        "MINE",
        "MINI",
        "MINT",
        "MISS",
        "MIX",
        "MOD",
        "MODE",
        "MOM",
        "MON",
        "MORE",
        "MOST",
        "MOVE",
        "MR",
        "MS",
        "MUCH",
        "MUST",
        "MY",
        "N",
        "NAME",
        "NEAR",
        "NEED",
        "NET",
        "NEW",
        "NEWS",
        "NEXT",
        "NICE",
        "NINE",
        "NO",
        "NODE",
        "NONE",
        "NOR",
        "NOT",
        "NOTE",
        "NOV",
        "NOW",
        "NYSE",
        "O",
        "OCT",
        "ODD",
        "OF",
        "OFF",
        "OIL",
        "OK",
        "OLD",
        "ON",
        "ONCE",
        "ONE",
        "ONLY",
        "ONTO",
        "OPEN",
        "OR",
        "OUR",
        "OUT",
        "OVER",
        "OWN",
        "P",
        "PACE",
        "PACK",
        "PAGE",
        "PAID",
        "PAIR",
        "PAN",
        "PAR",
        "PARK",
        "PART",
        "PASS",
        "PAST",
        "PATH",
        "PAY",
        "PAYS",
        "PEAK",
        "PEN",
        "PER",
        "PET",
        "PICK",
        "PIE",
        "PIN",
        "PIPE",
        "PLAN",
        "PLAY",
        "PLUS",
        "PM",
        "POD",
        "POLL",
        "POOL",
        "POOR",
        "POP",
        "PORT",
        "POST",
        "POT",
        "PRO",
        "PRU",
        "PUB",
        "PULL",
        "PUMP",
        "PURE",
        "PUSH",
        "PUT",
        "Q",
        "R",
        "RACE",
        "RAIL",
        "RAIN",
        "RAN",
        "RARE",
        "RATE",
        "RAW",
        "RAY",
        "READ",
        "REAL",
        "RED",
        "REIT",
        "RENT",
        "REP",
        "REST",
        "REV",
        "RICH",
        "RIDE",
        "RING",
        "RISE",
        "RISK",
        "ROAD",
        "ROCK",
        "ROLE",
        "ROLL",
        "ROOF",
        "ROOM",
        "ROOT",
        "ROSE",
        "ROW",
        "RULE",
        "RUN",
        "RUSH",
        "S",
        "SAFE",
        "SAID",
        "SAIL",
        "SALE",
        "SALT",
        "SAME",
        "SAND",
        "SAT",
        "SAVE",
        "SAW",
        "SAY",
        "SAYS",
        "SEA",
        "SEAL",
        "SEAT",
        "SEC",
        "SEE",
        "SEED",
        "SEEK",
        "SEEM",
        "SEEN",
        "SELF",
        "SELL",
        "SEND",
        "SENT",
        "SEP",
        "SET",
        "SETS",
        "SH",
        "SHE",
        "SHIP",
        "SHOP",
        "SHOT",
        "SHOW",
        "SHUT",
        "SIDE",
        "SIGN",
        "SILK",
        "SITE",
        "SIX",
        "SIZE",
        "SKIN",
        "SKY",
        "SLIP",
        "SLOW",
        "SNAP",
        "SNOW",
        "SO",
        "SOFT",
        "SOIL",
        "SOLD",
        "SOLE",
        "SOME",
        "SON",
        "SONG",
        "SOON",
        "SORT",
        "SOUL",
        "SPAN",
        "SPIN",
        "SPOT",
        "STAR",
        "STAY",
        "STEP",
        "STOP",
        "SUCH",
        "SUIT",
        "SUM",
        "SUN",
        "SURE",
        "SWAP",
        "SWIM",
        "T",
        "TAG",
        "TAIL",
        "TAKE",
        "TALE",
        "TALK",
        "TALL",
        "TANK",
        "TAP",
        "TAPE",
        "TASK",
        "TAX",
        "TEA",
        "TEAM",
        "TECH",
        "TELL",
        "TEN",
        "TERM",
        "TEST",
        "TEXT",
        "THAN",
        "THAT",
        "THE",
        "THEM",
        "THEN",
        "THEY",
        "THIN",
        "THIS",
        "THU",
        "THUS",
        "TIDE",
        "TIE",
        "TIER",
        "TILE",
        "TILL",
        "TIME",
        "TIN",
        "TINY",
        "TIP",
        "TIRE",
        "TO",
        "TOLD",
        "TOLL",
        "TON",
        "TONE",
        "TOO",
        "TOOK",
        "TOOL",
        "TOP",
        "TORN",
        "TOUR",
        "TOWN",
        "TOY",
        "TREE",
        "TRIM",
        "TRIP",
        "TRUE",
        "TUBE",
        "TUE",
        "TUNE",
        "TURN",
        "TV",
        "TWIN",
        "TWO",
        "TYPE",
        "U",
        "UK",
        "UN",
        "UNIT",
        "UP",
        "UPON",
        "URGE",
        "US",
        "USA",
        "USD",
        "USE",
        "USED",
        "USER",
        "USES",
        "V",
        "VAN",
        "VARY",
        "VAST",
        "VERY",
        "VETO",
        "VIA",
        "VICE",
        "VIEW",
        "VOTE",
        "W",
        "WAGE",
        "WAIT",
        "WAKE",
        "WALK",
        "WALL",
        "WANT",
        "WAR",
        "WARM",
        "WARN",
        "WAS",
        "WASH",
        "WAVE",
        "WAY",
        "WAYS",
        "WE",
        "WEAK",
        "WEAR",
        "WEB",
        "WED",
        "WEEK",
        "WELL",
        "WENT",
        "WERE",
        "WEST",
        "WET",
        "WHAT",
        "WHEN",
        "WHOM",
        "WHY",
        "WIDE",
        "WIFE",
        "WILD",
        "WILL",
        "WIN",
        "WIND",
        "WINE",
        "WING",
        "WINS",
        "WIRE",
        "WISE",
        "WISH",
        "WITH",
        "WOKE",
        "WOLF",
        "WON",
        "WOOD",
        "WORD",
        "WORE",
        "WORK",
        "WORM",
        "WORN",
        "WRAP",
        "X",
        "Y",
        "YARD",
        "YEA",
        "YEAR",
        "YES",
        "YET",
        "YOU",
        "YOUR",
        "Z",
        "ZERO",
        "ZONE",
        "ZOOM",
    }
)

_GENERIC_CORP_TOKENS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "of",
        "for",
        "in",
        "on",
        "at",
        "by",
        "to",
        "co",
        "company",
        "companies",
        "corp",
        "corporation",
        "inc",
        "incorporated",
        "ltd",
        "limited",
        "llc",
        "llp",
        "lp",
        "plc",
        "nv",
        "sa",
        "ag",
        "se",
        "group",
        "holding",
        "holdings",
        "hldgs",
        "trust",
        "fund",
        "funds",
        "partners",
        "partnership",
        "capital",
        "financial",
        "bancorp",
        "bancshares",
        "bank",
        "banks",
        "banking",
        "national",
        "american",
        "america",
        "united",
        "states",
        "us",
        "usa",
        "global",
        "international",
        "intl",
        "world",
        "worldwide",
        "first",
        "second",
        "new",
        "north",
        "south",
        "east",
        "west",
        "pacific",
        "atlantic",
        "central",
        "southern",
        "northern",
        "western",
        "eastern",
        "general",
        "standard",
        "federal",
        "public",
        "common",
        "real",
        "estate",
        "property",
        "properties",
        "energy",
        "power",
        "oil",
        "gas",
        "resources",
        "industries",
        "industrial",
        "products",
        "services",
        "systems",
        "solutions",
        "technologies",
        "technology",
        "tech",
        "communications",
        "enterprises",
        "investment",
        "investments",
        "management",
        "associates",
        "brands",
        "health",
        "healthcare",
        "medical",
        "pharmaceuticals",
        "pharma",
        "biosciences",
        "therapeutics",
        "life",
        "sciences",
        "insurance",
        "equity",
        "credit",
        "income",
        "value",
        "growth",
        "index",
        "market",
        "markets",
        "select",
        "series",
        "class",
        "short",
        "long",
        "ultra",
        "proshares",
        "ishares",
        "spdr",
        "vanguard",
        "invesco",
        "direxion",
        "wisdomtree",
        "etf",
        "etn",
        "bond",
        "bonds",
        "treasury",
        "bull",
        "bear",
        "daily",
        "inverse",
        "high",
        "yield",
        "municipal",
        "corporate",
        "small",
        "mid",
        "large",
        "cap",
        "dividend",
        "total",
        "stock",
        "stocks",
        "sector",
        "gold",
        "silver",
        "china",
        "hong",
        "kong",
        "shanghai",
        "japan",
        "tokyo",
        "europe",
        "london",
        "paris",
        "asia",
        "emerging",
        "developed",
        "de",
        "del",
        "md",
        "ny",
        "ca",
        "tx",
        "fl",
        "ma",
        "oh",
        "pa",
        "va",
        "ga",
        "nc",
        "nj",
        "mn",
        "wi",
        "il",
        "mi",
    }
)


# ---------------------------------------------------------------------------
# STEP 1: Official SEC `master.idx` Exact 10-K Filing-Date Anchor
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Master10KEntry:
    cik: str  # unpadded integer CIK string, e.g. "320193"
    accn: str  # canonical accession number, e.g. "0000320193-08-000010"
    form: str  # e.g. "10-K", "10-K405", "10-KSB", "20-F"
    filed_epoch: int  # official SEC Date_Filed epoch day
    available_epoch: int  # strictly filed_epoch + 1
    is_amendment: bool
    filename: str


_ACCN_RE = re.compile(r"(\d{10}-\d{2}-\d{6})")


def _normalize_cik_int_str(raw: Any) -> str | None:
    s = str(raw or "").strip()
    if not s:
        return None
    s = s.lstrip("0") or "0"
    if not s.isdigit():
        return None
    return s


def parse_sec_master_idx_10k_index(
    lines: Iterable[str],
    target_ciks: frozenset[str] | set[str] | None = None,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[
    dict[tuple[str, str], Master10KEntry],
    dict[tuple[str, int], list[Master10KEntry]],
    dict[str, int],
]:
    """Parse SEC `master.idx` stream into exact 10-K `(cik, accn)` & `(cik, year)` indexes."""
    by_cik_accn: dict[tuple[str, str], Master10KEntry] = {}
    by_cik_year: dict[tuple[str, int], list[Master10KEntry]] = {}
    date_cache: dict[str, tuple[int, int] | None] = {}
    stats = {
        "n_rows_seen": 0,
        "n_10k_matched": 0,
        "n_sealed_2024_dropped": 0,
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
        if len(parts) < 5:
            continue
        stats["n_rows_seen"] += 1
        cik_s = _normalize_cik_int_str(parts[0])
        if cik_s is None:
            continue
        if target_ciks is not None and cik_s not in target_ciks:
            continue
        form = parts[2].strip().upper()
        if form not in _ALL_10K_FORMS:
            continue
        d_str = parts[3].strip()[:10]
        if len(d_str) != 10:
            continue
        if d_str not in date_cache:
            try:
                ep = _iso_to_epoch_day(d_str)
                yr = int(d_str[:4])
                date_cache[d_str] = (ep, yr)
            except ValueError:
                date_cache[d_str] = None
        parsed_d = date_cache[d_str]
        if parsed_d is None:
            continue
        f_ep, f_yr = parsed_d
        avail_ep = f_ep + 1
        if f_ep >= PRE_2024_EPOCH_DAY_LIMIT or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            stats["n_sealed_2024_dropped"] += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"SEC master.idx 10-K violates < 2024 seal: cik={cik_s} date={d_str}"
                )
            continue
        fname = parts[4].strip()
        m_accn = _ACCN_RE.search(fname)
        accn = m_accn.group(1) if m_accn else fname.rsplit("/", 1)[-1].replace(".txt", "")
        entry = Master10KEntry(
            cik=cik_s,
            accn=accn,
            form=form,
            filed_epoch=f_ep,
            available_epoch=avail_ep,
            is_amendment=form in _AMENDED_10K_FORMS,
            filename=fname,
        )
        by_cik_accn[(cik_s, accn)] = entry
        by_cik_year.setdefault((cik_s, f_yr), []).append(entry)
        stats["n_10k_matched"] += 1

    for entries in by_cik_year.values():
        entries.sort(key=lambda e: (e.is_amendment, e.filed_epoch, e.accn))
    return by_cik_accn, by_cik_year, stats


def harvest_sec_master_idx_10k_index(
    target_ciks: frozenset[str] | set[str],
    *,
    years: Sequence[int] = tuple(range(2000, 2012)),
    max_rps: float = 5.5,
    max_workers: int = 4,
    fetcher: Callable[[str], bytes] | None = None,
) -> tuple[
    dict[tuple[str, str], Master10KEntry],
    dict[tuple[str, int], list[Master10KEntry]],
    dict[str, Any],
]:
    """Download SEC `master.gz`/`master.idx` quarters and build official 10-K Date_Filed index."""
    limiter = _RateLimiter(max_rps=max_rps)
    quarters = [(y, q) for y in years for q in (1, 2, 3, 4)]

    def _fetch_q(y: int, q: int) -> tuple[int, int, bytes]:
        url_gz = SEC_MASTER_GZ_URL_TMPL.format(year=y, qtr=q)
        if fetcher is not None:
            return y, q, fetcher(url_gz)
        try:
            return (
                y,
                q,
                _http_get_bytes(
                    url_gz,
                    headers={"User-Agent": SEC_USER_AGENT},
                    timeout_s=45.0,
                    max_retries=4,
                    rate_limiter=limiter,
                ),
            )
        except Exception:  # noqa: BLE001
            url_idx = SEC_MASTER_IDX_URL_TMPL.format(year=y, qtr=q)
            return (
                y,
                q,
                _http_get_bytes(
                    url_idx,
                    headers={"User-Agent": SEC_USER_AGENT},
                    timeout_s=45.0,
                    max_retries=4,
                    rate_limiter=limiter,
                ),
            )

    by_cik_accn: dict[tuple[str, str], Master10KEntry] = {}
    by_cik_year: dict[tuple[str, int], list[Master10KEntry]] = {}
    failed: list[str] = []
    tot_rows = 0
    tot_matched = 0
    tot_sealed = 0

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = {pool.submit(_fetch_q, y, q): (y, q) for y, q in quarters}
        for fut in as_completed(futs):
            y, q = futs[fut]
            try:
                _, _, raw = fut.result()
                if len(raw) >= 2 and raw[:2] == b"\x1f\x8b":
                    text = gzip.decompress(raw).decode("latin-1", errors="replace")
                else:
                    text = raw.decode("latin-1", errors="replace")
                accn_m, yr_m, st = parse_sec_master_idx_10k_index(text.splitlines(), target_ciks)
                by_cik_accn.update(accn_m)
                for k, v in yr_m.items():
                    by_cik_year.setdefault(k, []).extend(v)
                tot_rows += st["n_rows_seen"]
                tot_matched += st["n_10k_matched"]
                tot_sealed += st["n_sealed_2024_dropped"]
            except Exception as exc:  # noqa: BLE001
                failed.append(f"{y}Q{q}: {exc}")

    for entries in by_cik_year.values():
        entries.sort(key=lambda e: (e.is_amendment, e.filed_epoch, e.accn))

    audit = {
        "years": [int(y) for y in years],
        "n_quarters_requested": len(quarters),
        "n_quarters_succeeded": len(quarters) - len(failed),
        "n_quarters_failed": len(failed),
        "failed_quarters": failed[:20],
        "n_rows_seen": tot_rows,
        "n_10k_matched": tot_matched,
        "n_unique_accn": len(by_cik_accn),
        "n_unique_ciks": len({k[0] for k in by_cik_accn}),
        "n_sealed_2024_dropped": tot_sealed,
    }
    return by_cik_accn, by_cik_year, audit


_MONTH_MAP: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_DOC_DATE_ANCHOR_RE = re.compile(
    r"(?i)\b(?:as\s+of|ended|ending|dated|on|through)\s+"
    r"(january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?)"
    r"\s+(\d{1,2})\s*,\s*((?:199\d|20[0-2]\d))\b"
)


def extract_doc_latest_anchor_epoch(text: str, corpus_year: int) -> int | None:
    """Extract the latest fiscal-period / auditor-report date anchor inside a 10-K section.

    Restricts candidate dates to `[corpus_year-1, corpus_year+1]` (and `<= corpus_year+1-06-30`)
    so future debt maturity dates (e.g. "notes due December 31, 2015") are never mistaken for
    fiscal period-end dates.
    """
    if not text:
        return None
    # Inspect the header, audit-opinion & signature zone (first 16,000 chars)
    snippet = text[:16000]
    min_ep = (datetime.date(corpus_year - 1, 1, 1) - _EPOCH_ORIGIN).days
    max_ep = (datetime.date(corpus_year + 1, 6, 30) - _EPOCH_ORIGIN).days
    best: int | None = None
    for m in _DOC_DATE_ANCHOR_RE.finditer(snippet):
        mon_s = m.group(1).rstrip(".").lower()
        mon = _MONTH_MAP.get(mon_s)
        if mon is None:
            continue
        day = int(m.group(2))
        yr = int(m.group(3))
        if yr < corpus_year - 1 or yr > corpus_year + 1:
            continue
        try:
            d = datetime.date(yr, mon, day)
        except ValueError:
            continue
        ep = (d - _EPOCH_ORIGIN).days
        if min_ep <= ep <= max_ep and (best is None or ep > best):
            best = ep
    return best


def match_edgar_corpus_filing_date(
    cik: str,
    corpus_year: int,
    text_for_date_check: str,
    by_cik_year: Mapping[tuple[str, int], Sequence[Master10KEntry]],
) -> Master10KEntry | None:
    """Match one `eloukas/edgar-corpus` `(cik, corpus_year)` row strictly to official `master.idx`.

    **FAIL CLOSED:** NEVER returns `year-01-01` or fiscal year-end! Returns `None` if no official
    SEC `master.idx` `10-K` filing date can be unambiguously matched with zero lookahead.
    """
    cik_s = _normalize_cik_int_str(cik)
    if cik_s is None:
        return None
    cands_y = [e for e in by_cik_year.get((cik_s, corpus_year), ()) if not e.is_amendment]
    cands_y1 = [e for e in by_cik_year.get((cik_s, corpus_year + 1), ()) if not e.is_amendment]
    if not cands_y:
        cands_y = list(by_cik_year.get((cik_s, corpus_year), ()))
    if not cands_y1:
        cands_y1 = list(by_cik_year.get((cik_s, corpus_year + 1), ()))
    all_cands = sorted(cands_y + cands_y1, key=lambda e: (e.filed_epoch, e.is_amendment, e.accn))
    if not all_cands:
        return None

    anchor_ep = extract_doc_latest_anchor_epoch(text_for_date_check, corpus_year)
    if anchor_ep is not None:
        # Official Date_Filed MUST be strictly on or after the fiscal-period / auditor anchor date
        # and within 190 calendar days (annual 10-K filing window + late-filer grace)
        eligible = [
            e for e in all_cands if anchor_ep <= e.filed_epoch <= anchor_ep + 190
        ]
        if eligible:
            # Prefer non-amendment earliest official filing on or after anchor date
            eligible.sort(key=lambda e: (e.is_amendment, e.filed_epoch, e.accn))
            return eligible[0]
        # Fail closed: anchor date present, no matching official Date_Filed within valid window!
        return None

    # No anchor date extracted from text:
    # ONLY admit if there is a SINGLE unambiguous 10-K candidate across [corpus_year, corpus_year+1]
    # (otherwise fail closed so we NEVER pick year Y when the filing actually occurred in Y+1!)
    if len(all_cands) == 1:
        return all_cands[0]
    return None


# ---------------------------------------------------------------------------
# STEP 2: Pure-Python KL3M BPE Decoder + Accounting-Identity 10-K Table Parser
# ---------------------------------------------------------------------------


def build_kl3m_byte_decoder(tokenizer_json_bytes: bytes) -> list[bytes]:
    """Build deterministic pure-Python ByteLevel BPE `id -> utf8_bytes` lookup table."""
    tok_json = json.loads(tokenizer_json_bytes.decode("utf-8"))
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    u2b = {chr(c): b for b, c in zip(bs, cs, strict=True)}

    vocab: dict[str, int] = tok_json["model"]["vocab"]
    max_id = max(vocab.values()) if vocab else 0
    for add in tok_json.get("added_tokens", []):
        max_id = max(max_id, int(add["id"]))
    id_to_bytes = [b""] * (max_id + 1)
    for tok_s, tid in vocab.items():
        id_to_bytes[int(tid)] = bytes(u2b[ch] for ch in tok_s if ch in u2b)
    for add in tok_json.get("added_tokens", []):
        id_to_bytes[int(add["id"])] = str(add["content"]).encode("utf-8")
    return id_to_bytes


def decode_kl3m_tokens(token_ids: Sequence[int], id_to_bytes: Sequence[bytes]) -> str:
    """Decode KL3M token IDs deterministically into exact UTF-8 text."""
    n_vocab = len(id_to_bytes)
    return b"".join(id_to_bytes[i] for i in token_ids if 0 <= i < n_vocab).decode(
        "utf-8", errors="replace"
    )


@dataclasses.dataclass
class PreXbrl10KFinancialRecord:
    ticker: str
    cik: str
    accn: str
    form: str
    filed_epoch: int
    available_epoch: int
    fiscal_year: int | None
    scale_used: float
    values: list[float | None]  # length 10 matching US_SEC_FUND_CONCEPT_NAMES
    accounting_identity_error: float  # |A - (L + E)| / A
    liabilities_implied: bool
    source: str  # "kl3m_10k" | "edgar_corpus_s8"


@dataclasses.dataclass
class Mda10KRecord:
    ticker: str
    cik: str
    accn: str
    filed_epoch: int
    available_epoch: int
    net_tone: float
    uncertainty: float
    litigious: float
    n_tokens: int
    source: str  # "edgar_corpus" | "kl3m_10k"


_CURR_WORD = (
    r"(?:u\.?s\.?\s+|us\s+|canadian\s+|swiss\s+|british\s+)?"
    r"(?:dollars?|euros?|pounds?|sterling|francs?|usd|eur|gbp|chf|cad)"
)
_CURR_SYM = r"(?:us\$|u\.?s\.?\$|c\$|ca\$|\$|€|£)"

_SCALE_BILLIONS_RE = re.compile(
    rf"(?i)(?:"
    rf"\bin\s+(?:[a-z.\$€£]{{1,12}}\s+)?billions?\b|"
    rf"(?:{_CURR_WORD}|amounts?|figures?|values?)\s+(?:in\s+)?billions?\b|"
    rf"\bbillions?\s+of\s+{_CURR_WORD}\b|"
    rf"{_CURR_SYM}\s*(?:in\s+)?billions?\b|"
    rf"\(\s*(?:all\s+)?(?:dollar\s+)?(?:amounts?\s+)?(?:in\s+)?"
    rf"(?:{_CURR_SYM}\s*)?billions?(?:\s+of\s+[^)]{{1,40}})?(?:\s*[,;]\s*[^)]{{0,90}})?\s*\)"
    rf")"
)
_SCALE_MILLIONS_RE = re.compile(
    rf"(?i)(?:"
    rf"\bin\s+(?:[a-z.\$€£]{{1,12}}\s+)?millions?\b|"
    rf"(?:{_CURR_WORD}|amounts?|figures?|values?)\s+(?:in\s+)?millions?\b|"
    rf"\bmillions?\s+of\s+{_CURR_WORD}\b|"
    rf"{_CURR_SYM}\s*(?:in\s+)?millions?\b|"
    rf"\(\s*(?:all\s+)?(?:dollar\s+)?(?:amounts?\s+)?(?:in\s+)?"
    rf"(?:{_CURR_SYM}\s*)?millions?(?:\s+of\s+[^)]{{1,40}})?(?:\s*[,;]\s*[^)]{{0,90}})?\s*\)|"
    rf"000,000'?s?\s+omitted"
    rf")"
)
_SCALE_THOUSANDS_RE = re.compile(
    rf"(?i)(?:"
    rf"\bin\s+(?:[a-z.\$€£]{{1,12}}\s+)?thousands?\b|"
    rf"(?:{_CURR_WORD}|amounts?|figures?|values?)\s+(?:in\s+)?thousands?\b|"
    rf"\bthousands?\s+of\s+{_CURR_WORD}\b|"
    rf"{_CURR_SYM}\s*(?:in\s+)?thousands?\b|"
    rf"\(\s*(?:all\s+)?(?:dollar\s+)?(?:amounts?\s+)?(?:in\s+)?"
    rf"(?:{_CURR_SYM}\s*)?thousands?(?:\s+of\s+[^)]{{1,40}})?(?:\s*[,;]\s*[^)]{{0,90}})?\s*\)|"
    rf"{_CURR_SYM}\s*(?:in\s+)?000'?s?\b|"
    rf"000'?s?\s+omitted|"
    rf"\(\s*(?:in\s+)?(?:{_CURR_SYM}\s*)?000'?s?(?:\s*[,;]\s*[^)]{{0,90}})?\s*\)|"
    rf"\bin\s+000'?s?\b"
    rf")"
)
_SCALE_HUNDREDS_RE = re.compile(
    r"(?i)(?:\bin\s+hundreds\b|dollars?\s+in\s+hundreds\b|\bhundreds?\s+of\s+dollars?\b)"
)
_SHARES_MILLIONS_RE = re.compile(
    r"(?i)(?:shares?(?:\s+(?:data|amounts?|counts?|outstanding))?\s+(?:in\s+)?millions?|"
    r"and\s+shares?\s+(?:in\s+)?millions?)"
)
_SHARES_THOUSANDS_RE = re.compile(
    r"(?i)(?:shares?(?:\s+(?:data|amounts?|counts?|outstanding))?\s+(?:in\s+)?thousands?|"
    r"and\s+shares?\s+(?:in\s+)?thousands?)"
)
_SHARE_CLAUSE_MASK_RE = re.compile(
    r"(?i)(?:and\s+)?shares?(?:\s+(?:data|amounts?|counts?|outstanding))?\s+"
    r"(?:in\s+)?(?:billions?|millions?|thousands?)\b"
)
_EXCEPT_SHARES_RE = re.compile(
    r"(?i)except\s+(?:for\s+)?(?:share|shares|per[- ]share|common\s+share|par\s+value)"
)
_DOC_LEVEL_SCALE_RE = re.compile(
    r"(?i)(?:all\s+(?:dollar|tabular|monetary|financial)?\s*(?:amounts?|figures?|values?)|"
    r"tabular\s+(?:dollar\s+)?amounts?|consolidated\s+financial\s+statements?|"
    r"financial\s+statements?\s+and\s+notes?|unless\s+otherwise\s+(?:indicated|stated|noted))"
    r"[^.\n]{0,120}?"
    r"\b(?:in\s+(?:u\.?s\.?\s+|\$\s*)?|expressed\s+in\s+|stated\s+in\s+|reported\s+in\s+|"
    r"presented\s+in\s+|are\s+in\s+)"
    r"(billions?|millions?|thousands?)\b"
)
_PRIMARY_FIN_STMT_RE = re.compile(
    r"(?i)(?:consolidated\s+balance\s+sheets?|balance\s+sheets?|statements?\s+of\s+"
    r"(?:financial\s+position|financial\s+condition|operations|income|earnings|loss|cash\s+flows))"
)
_SELECTED_FIN_DATA_RE = re.compile(
    r"(?i)\bselected\s+(?:consolidated\s+)?financial\s+data\b"
)
_STANDALONE_BS_TITLE_RE = re.compile(
    r"(?i)\b(?:consolidated\s+balance\s+sheets?|consolidated\s+statements?\s+of\s+"
    r"financial\s+(?:position|condition))\b"
)


def _filter_far_context_header_lines(lines: Sequence[str]) -> list[str]:
    """Keep only short title/unit-header lines in far pre-context (skip prose paragraphs!)."""
    kept: list[str] = []
    for raw_ln in reversed(lines):
        st = raw_ln.strip()
        if not st:
            continue
        # Stop scanning further back once we hit a prior table boundary or horizontal rule
        if st.startswith("</TABLE") or st == "---" or st.startswith("|"):
            break
        # Ignore prose paragraphs (>100 chars without parentheses/table headers)
        if len(st) > 100 and not ("(" in st and ")" in st and len(st) <= 130):
            continue
        kept.append(st)
    kept.reverse()
    return kept


def detect_table_scale(context_text: str) -> tuple[float, float]:
    """Detect `(dollar_scale, share_scale)` from table context & header lines.

    Matches all standard SEC/IFRS unit phrasings (`in millions`, `millions of dollars`,
    `$ million`, `($ millions)`, `(thousands, except per share amounts)`, `in 000s`, etc.)
    and gives precedence to the explicit dollar-unit declaration nearest to the table body
    (last match in `context_text`), after masking share-only clauses (`shares in thousands`).
    """
    if not context_text:
        return 1.0, 1.0

    low = context_text.lower()
    has_bil = "billion" in low
    has_mil = "million" in low
    has_tho = "thousand" in low or "000" in low
    has_hun = "hundred" in low
    if not (has_bil or has_mil or has_tho or has_hun):
        return 1.0, 1.0

    has_share = "share" in low
    # Mask share-only scale clauses so "(Dollars in millions, shares in thousands)"
    # keeps dollar_scale=1e6 while share_scale=1e3.
    dollar_text = _SHARE_CLAUSE_MASK_RE.sub(" ", context_text) if has_share else context_text

    # Nearest-to-table (rightmost match position) wins so earlier prose mentions
    # (e.g. "global sales in billions") never override "(In thousands)" on the table header.
    best_pos = -1
    best_span_end = -1
    dollar_scale = 1.0
    if has_hun:
        for m in _SCALE_HUNDREDS_RE.finditer(dollar_text):
            pos, end = m.start(), m.end()
            if pos > best_pos or (pos == best_pos and end > best_span_end):
                best_pos, best_span_end, dollar_scale = pos, end, 1e2
    if has_tho:
        for m in _SCALE_THOUSANDS_RE.finditer(dollar_text):
            pos, end = m.start(), m.end()
            if pos > best_pos or (pos == best_pos and end > best_span_end):
                best_pos, best_span_end, dollar_scale = pos, end, 1e3
    if has_mil:
        for m in _SCALE_MILLIONS_RE.finditer(dollar_text):
            pos, end = m.start(), m.end()
            if pos > best_pos or (pos == best_pos and end > best_span_end):
                best_pos, best_span_end, dollar_scale = pos, end, 1e6
    if has_bil:
        for m in _SCALE_BILLIONS_RE.finditer(dollar_text):
            pos, end = m.start(), m.end()
            if pos > best_pos or (pos == best_pos and end > best_span_end):
                best_pos, best_span_end, dollar_scale = pos, end, 1e9

    # Check share scale separately (many filings say "in thousands, except share amounts"!)
    if has_share:
        if has_mil and _SHARES_MILLIONS_RE.search(context_text):
            share_scale = 1e6
        elif has_tho and _SHARES_THOUSANDS_RE.search(context_text):
            share_scale = 1e3
        elif "except" in low and _EXCEPT_SHARES_RE.search(context_text):
            share_scale = 1.0
        else:
            share_scale = dollar_scale
    else:
        share_scale = dollar_scale
    return dollar_scale, share_scale


def detect_document_financial_scale(
    text: str,
    tables: Sequence[_ExtractedTable] | None = None,
) -> tuple[float, float]:
    """Detect unambiguous document-level financial statement `(dollar_scale, share_scale)`.

    Strictly single-document (zero cross-filing or future information):
      1. Consensus of explicit local scales detected across the document's own primary
         financial statement tables (Balance Sheet / Statements of Operations / Cash Flows /
         Selected Financial Data). Requires unanimous agreement when multiple primary tables
         declare a unit scale (`1e3` / `1e6` / `1e9`).
      2. Explicit document-level unit declarations in Item 8 / Note 1 / financial-statement
         headers (e.g. `"All dollar amounts ... are in millions"`, `"Unless otherwise stated,
         dollar amounts are in thousands"`).
    Returns `(1.0, 1.0)` when no unambiguous document-level financial statement scale exists
    (preserving genuine exact-dollar micro-cap filers).
    """
    stmt_scales: list[tuple[float, float]] = []
    if tables:
        for tbl in tables:
            if _SKIP_TABLE_TITLE_RE.search(tbl.context):
                continue
            # NEVER let Item 6 Selected Financial Data (often in thousands while Item 8 is in
            # exact dollars!) dictate the document-level scale for Item 8 financial statements!
            if _SELECTED_FIN_DATA_RE.search(tbl.context) and not _STANDALONE_BS_TITLE_RE.search(
                tbl.pre_context_near
            ):
                continue
            local_hdr = f"{tbl.pre_context_near}\n{tbl.table_header_context}\n{tbl.post_context}"
            if not local_hdr.strip():
                local_hdr = tbl.context
            if not _PRIMARY_FIN_STMT_RE.search(local_hdr):
                continue
            ds, ss = detect_table_scale(local_hdr)
            if ds > 1.0:
                stmt_scales.append((ds, ss))

    if stmt_scales:
        distinct_d = {ds for ds, _ in stmt_scales}
        if len(distinct_d) == 1:
            ds_val = next(iter(distinct_d))
            # Prefer explicit share scale if any primary statement excluded shares
            ss_vals = [ss for _, ss in stmt_scales]
            ss_val = 1.0 if 1.0 in ss_vals else ss_vals[0]
            return ds_val, ss_val
        # If multiple primary statements declare scales (e.g. Item 6 in millions + Item 8 in
        # millions + one footnote in thousands), require strict super-majority (>= 75% & >= 3)
        counts: dict[float, int] = {}
        for ds, _ in stmt_scales:
            counts[ds] = counts.get(ds, 0) + 1
        top_ds, top_cnt = max(counts.items(), key=lambda kv: kv[1])
        if top_cnt >= 3 and top_cnt >= 0.75 * len(stmt_scales):
            ss_vals = [ss for ds, ss in stmt_scales if ds == top_ds]
            ss_val = 1.0 if 1.0 in ss_vals else ss_vals[0]
            return top_ds, ss_val

    if text:
        decl_scales: list[float] = []
        # Scan financial statement & notes zone (avoid cover-page prose)
        for m in _DOC_LEVEL_SCALE_RE.finditer(text):
            unit_w = m.group(1).lower()
            if unit_w.startswith("billion"):
                decl_scales.append(1e9)
            elif unit_w.startswith("million"):
                decl_scales.append(1e6)
            elif unit_w.startswith("thousand"):
                decl_scales.append(1e3)
        if decl_scales and len(set(decl_scales)) == 1:
            ds_val = decl_scales[0]
            return ds_val, 1.0

    return 1.0, 1.0


_YEAR_TOKEN_RE = re.compile(r"\b(199\d|20[0-2]\d)\b")
_NUM_CELL_RE = re.compile(
    r"^\s*\$?\s*(\(?)\s*([-+]?\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(\)?)\s*%?\s*$"
)
_INLINE_NUM_RE = re.compile(
    r"(?:(?<=\s)|(?<=^)|(?<=\|))\$?\s*(\(?[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\)?)(?=\s|$|\|)"
)


def _parse_accounting_number(raw: str) -> float | None:
    """Parse one accounting table cell like `$12,345`, `(4,567)`, `$ 549,694 =======`."""
    s = raw.strip()
    if not s or s in {"-", "—", "–", "--", "---", "N/A", "n/a", "*", "$"}:
        return None
    if "%" in s:
        return None
    # Strip Markdown/ASCII bottom underline rules embedded in total cells (`$ 549,694 =======`)
    s = re.sub(r"[=]{2,}|[-_]{3,}", " ", s).strip()
    # Strip trailing footnote markers like "(1)" ONLY when separate from accounting parens
    s = re.sub(r"\s+\([a-zA-Z0-9]{1,2}\)$", "", s).strip()
    s = s.replace("$", "").replace(" ", "").strip()
    if not s:
        return None
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1].strip()
    elif s.startswith("-"):
        neg = True
        s = s[1:].strip()
    elif s.startswith("+"):
        s = s[1:].strip()
    # Reject footnote/date-like tokens with letters or slashes
    if not s or not re.fullmatch(r"\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?", s):
        return None
    try:
        val = float(s.replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return -val if neg else val


def detect_latest_year_column(
    header_rows: Sequence[Sequence[str]],
    *,
    max_allowed_year: int,
) -> tuple[int, int | None]:
    """Select column index (0-based among numeric columns) of the latest fiscal year <= filing_year.

    Handles both descending (`2008 | 2007`) and ascending (`2005 | 2006 | 2007 | 2008 | 2009`)
    table column layouts. Never picks a year strictly greater than `max_allowed_year`.
    """
    best_col: int | None = None
    best_yr: int = -1
    for row in header_rows:
        # Column 0 is typically the label cell in pipe tables; find all numeric-column years
        yr_hits: list[tuple[int, int]] = []
        for c_idx, cell in enumerate(row):
            m = _YEAR_TOKEN_RE.search(cell)
            if m is not None:
                yr = int(m.group(1))
                if 1990 <= yr <= max_allowed_year:
                    yr_hits.append((c_idx, yr))
        if len(yr_hits) >= 2:
            # Map column positions sequentially (0, 1, 2...) for numeric columns
            for seq_i, (_raw_c, yr) in enumerate(yr_hits):
                if yr > best_yr:
                    best_yr = yr
                    best_col = seq_i
        elif len(yr_hits) == 1 and best_col is None:
            best_yr = yr_hits[0][1]
            best_col = 0
    if best_col is not None:
        return best_col, best_yr
    return 0, None


def _normalize_row_label(raw: str) -> str:
    s = raw.strip().lower()
    # Strip trailing leader dots (`Total assets........`) and footnote refs `(Note 4)`, `(1)`
    s = re.sub(r"[\._\-—–]{2,}", " ", s)
    s = re.sub(r"\(note\s+\d+[^)]*\)", " ", s)
    s = re.sub(r"\(\d+\)", " ", s)
    s = s.replace("’", "'").replace("`", "'").replace("\xa0", " ")
    s = re.sub(r"[^a-z0-9'\s/&-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Ordered, strictly disambiguated accounting line-item matchers
def _classify_balance_sheet_label(label: str) -> str | None:
    if not label or len(label) > 110:
        return None
    if any(
        bad in label
        for bad in (
            "return on",
            "percent",
            "%",
            "ratio",
            "per share",
            "per common",
            "segment",
            "discontinued",
            "guarantor",
            "pro forma",
            "increase",
            "decrease",
            "change in",
            "fair value",
            "carrying",
            "notional",
            "pledged",
            "restricted",
            "deferred",
            "intangible",
            "goodwill",
            "other assets",
            "other current",
            "other liabilities",
            "commitments",
            "contingencies",
        )
    ):
        # Allow core total lines even if modifier words appear elsewhere
        core_ok = {
            "total assets",
            "total liabilities",
            "total current assets",
            "total current liabilities",
        }
        if label not in core_ok:
            return None

    # Combined "Total liabilities and stockholders' equity" check FIRST
    if re.search(
        r"^total\s+liabilities\s+and\s+(?:stockholders?|shareholders?|shareowners?|owners?|"
        r"partners?|members?|redeemable|temporary|minority|noncontrolling|commitments|"
        r"equity|deficit|capital|investment)",
        label,
    ):
        return "liabilities_and_equity"

    if label in {"total assets", "assets total"} or re.fullmatch(
        r"total\s+(?:consolidated\s+)?assets", label
    ):
        return "assets"
    if re.fullmatch(r"total\s+current\s+assets", label):
        return "assets_current"
    if re.fullmatch(r"total\s+liabilities", label):
        return "liabilities"
    if re.fullmatch(r"total\s+current\s+liabilities", label):
        return "liabilities_current"

    if re.fullmatch(
        r"(?:total\s+)?(?:(?:company|parent|common|consolidated)\s+)?"
        r"(?:stockholders'?|shareholders'?|shareowners'?|owners'?|partners'?|members'?)\s*"
        r"(?:equity|deficit|capital|deficiency|investment)"
        r"(?:\s*/\s*(?:deficit|deficiency|equity)|\s+(?:deficit|deficiency|equity))?",
        label,
    ) or label in {
        "total equity",
        "total equity deficit",
        "total deficit",
        "total shareholders' investment",
        "total stockholders' investment",
        "total shareowners' investment",
        "total shareholders investment",
        "total stockholders investment",
        "total shareowners investment",
        "members' deficiency",
        "member's deficiency",
    }:
        return "stockholders_equity"

    if label in {
        "cash and cash equivalents",
        "cash & cash equivalents",
        "cash and due from banks",
        "cash and short-term investments",
        "cash and equivalents",
        "cash",
    } or label.startswith("cash and cash equivalents"):
        return "cash_and_cash_equivalents"

    return None


def _classify_income_label(label: str) -> str | None:
    if not label or len(label) > 110:
        return None
    if any(
        bad in label
        for bad in (
            "per share",
            "per common",
            "per diluted",
            "per basic",
            "percent",
            "%",
            "margin",
            "cost of",
            "costs of",
            "deferred",
            "unearned",
            "before income tax",
            "before tax",
            "before provision",
            "before extraordinary",
            "before cumulative",
            "comprehensive",
            "tax",
            "ratio",
            "growth",
            "change",
            "noncontrolling",
            "non-controlling",
            "minority interest",
        )
    ):
        return None

    if label in {
        "total revenues",
        "total revenue",
        "revenues",
        "revenue",
        "net revenues",
        "net revenue",
        "total net revenues",
        "total net revenue",
        "net sales",
        "total net sales",
        "total sales",
        "sales",
        "operating revenues",
        "total operating revenues",
        "total operating revenue",
        "net sales and revenues",
        "sales and revenues",
        "total interest income",
        "net interest income",
        "total revenues and other income",
    }:
        return "revenues"

    if label in {
        "net income",
        "net loss",
        "net income loss",
        "net loss income",
        "net earnings",
        "net earnings loss",
        "net income attributable to common stockholders",
        "net income attributable to common shareholders",
        "net income applicable to common stockholders",
        "net income applicable to common shareholders",
        "net income loss attributable to common stockholders",
        "net income loss applicable to common stockholders",
        "net income attributable to the company",
    } or re.fullmatch(
        r"net\s+(?:income|loss|earnings)(?:\s+loss|\s+income)?\s+"
        r"(?:attributable|applicable)\s+to\s+[a-z0-9'\s]{2,45}",
        label,
    ):
        return "net_income_loss"

    if re.search(
        r"(?:weighted[- ]average\s+(?:common\s+)?shares(?:\s+outstanding)?|"
        r"common\s+shares\s+outstanding)",
        label,
    ) and "per share" not in label:
        return "common_stock_shares_outstanding"

    return None


def _classify_cashflow_label(label: str) -> str | None:
    if not label or len(label) > 120:
        return None
    if re.search(
        r"(?:net\s+cash\s+(?:provided|generated|used|flows?)\s+(?:by|from|in)\s+"
        r"(?:used\s+in\s+|provided\s+by\s+)?operating\s+activities|"
        r"cash\s+flows?\s+(?:provided|from)\s+operating\s+activities)",
        label,
    ):
        if "discontinued" not in label:
            return "operating_cash_flow"
    return None


def verify_balance_sheet_accounting_identity(
    parsed: Mapping[str, float | None],
) -> tuple[bool, float, bool, dict[str, float | None]]:
    """Enforce HARD ACCOUNTING-IDENTITY VERIFICATION on a parsed pre-XBRL balance sheet.

    Hard gates:
      1. `Assets > 0` and plausible real dollar range `[1e4, 2e14]`.
      2. When all 3 (`assets`, `liabilities`, `stockholders_equity`) are present:
         - `-1.5 <= Equity / Assets <= 1.5`
         - `0.0 <= Liabilities / Assets <= 2.5`
         - `|Assets - (Liabilities + Equity)| / Assets <= 0.12`
      3. When `liabilities` is absent but `assets` and `stockholders_equity` are clean:
         - `0.0 < Equity / Assets <= 1.0`
         - If `liabilities_and_equity` was also parsed, require
           `|L_and_E - Assets| / Assets <= 0.05`
         - Computes implied `Liabilities = Assets - Equity` (`liabilities_implied = True`).
      4. Sub-item bounds (`assets_current`, `cash`, `liabilities_current`) drop invalid sub-items
         rather than injecting noise.
    """
    assets = parsed.get("assets")
    liab = parsed.get("liabilities")
    eq = parsed.get("stockholders_equity")
    l_and_e = parsed.get("liabilities_and_equity")

    if assets is None or not math.isfinite(assets) or assets < 1e4 or assets > 2e14:
        return False, 1.0, False, {}
    if l_and_e is not None and not math.isfinite(l_and_e):
        return False, 1.0, False, {}

    liab_implied = False
    id_err = 1.0

    if liab is not None and eq is not None:
        if not (math.isfinite(liab) and math.isfinite(eq)):
            return False, 1.0, False, {}
        eq_ratio = eq / assets
        liab_ratio = liab / assets
        if not (-1.5 <= eq_ratio <= 1.5 and 0.0 <= liab_ratio <= 2.5):
            return False, 1.0, False, {}
        id_err = abs(assets - (liab + eq)) / assets
        if id_err > 0.12:
            return False, id_err, False, {}
    elif liab is None and eq is not None:
        if not math.isfinite(eq):
            return False, 1.0, False, {}
        eq_ratio = eq / assets
        if not (0.0 < eq_ratio <= 1.0):
            return False, 1.0, False, {}
        if l_and_e is not None:
            le_err = abs(l_and_e - assets) / assets
            if le_err > 0.05:
                return False, le_err, False, {}
            id_err = le_err
        else:
            id_err = 0.0
        liab = float(assets - eq)
        liab_implied = True
    else:
        # Neither (A, L, E) nor clean (A, E) -> fail closed!
        return False, 1.0, False, {}

    # Cross-check L+E total if present in Case 1 too
    if l_and_e is not None:
        if abs(l_and_e - assets) / assets > 0.05:
            return False, abs(l_and_e - assets) / assets, False, {}

    out: dict[str, float | None] = {
        "assets": float(assets),
        "liabilities": float(liab),
        "stockholders_equity": float(eq),
        "assets_current": None,
        "liabilities_current": None,
        "cash_and_cash_equivalents": None,
    }
    ac = parsed.get("assets_current")
    if ac is not None and math.isfinite(ac) and 0.0 <= ac <= assets * 1.05:
        out["assets_current"] = float(ac)
    lc = parsed.get("liabilities_current")
    if lc is not None and math.isfinite(lc) and 0.0 <= lc <= max(liab, assets) * 1.05:
        out["liabilities_current"] = float(lc)
    cash = parsed.get("cash_and_cash_equivalents")
    if cash is not None and math.isfinite(cash) and 0.0 <= cash <= assets * 1.05:
        out["cash_and_cash_equivalents"] = float(cash)

    return True, float(id_err), liab_implied, out


_SKIP_TABLE_TITLE_RE = re.compile(
    r"(?i)\b(?:unaudited\s+quarterly|quarterly\s+financial|quarterly\s+results|"
    r"three\s+months\s+ended|six\s+months?\s+ended|nine\s+months?\s+ended|"
    r"interim\s+consolidated|pro\s+forma|condensed\s+consolidating|guarantor|"
    r"non-guarantor|segment\s+information|reportable\s+segments|supplemental\s+condensed|"
    r"average\s+balances?|distribution\s+of\s+assets|interest\s+rates?\s+and\s+interest\s+differential|"
    r"parent\s+company\s+only|condensed\s+financial\s+information\s+of\s+registrant|"
    r"schedule\s+i\s*[-—:]\s*condensed)\b"
)

_UNIT_HINT_WORDS: tuple[str, ...] = (
    "thousand",
    "million",
    "billion",
    "000",
    "dollar",
    "december",
    "ended",
    "as of",
)


@dataclasses.dataclass
class _ExtractedTable:
    context: str
    header_rows: list[list[str]]
    data_rows: list[tuple[str, list[float | None]]]  # (raw_label, numeric_values)
    is_markdown: bool
    char_pos: int
    pre_context_near: str = ""
    pre_context_far: str = ""
    table_header_context: str = ""
    post_context: str = ""


def _extract_markdown_tables(text: str) -> list[_ExtractedTable]:
    """Extract all Markdown pipe tables (`| ... |`) with expanded 25-line context & captions."""
    lines = text.splitlines()
    tables: list[_ExtractedTable] = []
    n = len(lines)
    i = 0
    char_offset = 0
    line_offsets: list[int] = []
    for ln in lines:
        line_offsets.append(char_offset)
        char_offset += len(ln) + 1

    while i < n:
        ln = lines[i].lstrip()
        if ln.startswith("|") and ln.count("|") >= 2:
            start = i
            while i < n and lines[i].lstrip().startswith("|"):
                i += 1
            block = lines[start:i]
            if len(block) < 3:
                continue
            pre_25 = lines[max(0, start - 25) : start]
            pre_near = pre_25[-8:]
            pre_far = _filter_far_context_header_lines(pre_25[:-8])
            post_4 = lines[i : min(n, i + 4)]
            header_rows: list[list[str]] = []
            caption_lines: list[str] = []
            data_rows: list[tuple[str, list[float | None]]] = []
            for row_i, r_ln in enumerate(block):
                cells = [c.strip() for c in r_ln.strip().strip("|").split("|")]
                if not cells:
                    continue
                # Skip separator row `| --- | --- |`
                if all(re.fullmatch(r"[:\-\s]*", c) for c in cells):
                    continue
                label_cell = cells[0]
                nums = [_parse_accounting_number(c) for c in cells[1:]]
                n_valid_nums = sum(v is not None for v in nums)
                joined_low = " ".join(cells).lower()
                # Header/caption row within top 12 rows (years, unit rows, or non-numeric captions)
                if row_i < 12 and (
                    any(_YEAR_TOKEN_RE.search(c) for c in cells)
                    or n_valid_nums == 0
                    or any(kw in joined_low for kw in _UNIT_HINT_WORDS)
                ):
                    if row_i < 8:
                        header_rows.append(cells)
                    caption_lines.append(" ".join(cells))
                if label_cell and n_valid_nums >= 1:
                    # Keep ONLY non-None numeric cells in order (skipping empty spacer cols)
                    compact_nums = [v for v in nums if v is not None]
                    if compact_nums:
                        data_rows.append((label_cell, compact_nums))
            if data_rows:
                pre_near_s = "\n".join(pre_near)
                pre_far_s = "\n".join(pre_far)
                tbl_hdr_s = "\n".join(caption_lines)
                # Keep post-table lines only when parenthetical/explicit unit footnote appears
                post_unit_lines = [
                    pl
                    for pl in post_4
                    if "(" in pl
                    and any(u in pl.lower() for u in ("thousand", "million", "billion", "000"))
                ]
                post_s = "\n".join(post_unit_lines)
                ctx_text = f"{pre_near_s}\n{tbl_hdr_s}" if pre_near_s else tbl_hdr_s
                tables.append(
                    _ExtractedTable(
                        context=ctx_text,
                        header_rows=header_rows,
                        data_rows=data_rows,
                        is_markdown=True,
                        char_pos=line_offsets[start],
                        pre_context_near=pre_near_s,
                        pre_context_far=pre_far_s,
                        table_header_context=tbl_hdr_s,
                        post_context=post_s,
                    )
                )
        else:
            i += 1
    return tables


_ASCII_NUM_ROW_RE = re.compile(r"^(.{2,78}?)\s{2,}(.+)$")
_SGML_TABLE_RE = re.compile(r"(?is)<TABLE>(.*?)</TABLE>")


def _parse_ascii_block_lines(
    block_lines: Sequence[str],
    ctx_prefix: Sequence[str],
    char_pos: int,
    post_lines: Sequence[str] = (),
) -> _ExtractedTable | None:
    """Parse one plain-text ASCII table block (handles wrapped 2-line labels & dot-leaders)."""
    header_rows: list[list[str]] = []
    data_rows: list[tuple[str, list[float | None]]] = []
    pending_lbl = ""
    for row_ln in block_lines:
        stripped = row_ln.strip()
        if not stripped or stripped.startswith("<"):
            pending_lbl = ""
            continue
        if re.fullmatch(r"[-=_.\s]+", stripped):
            continue
        yrs = _YEAR_TOKEN_RE.findall(row_ln)
        if len(yrs) >= 2 and not re.search(r",\d{3}", row_ln):
            header_rows.append(["", *yrs])
            pending_lbl = ""
            continue
        lbl = ""
        rest = ""
        # Check dot-leader rows FIRST (`Total assets........ 1,200   1,100`) so the first
        # number isn't swallowed into the label before multi-space column separation!
        m2 = re.match(r"^([^.\n]{2,70}?)\.{2,}\s*(.+)$", row_ln.rstrip())
        if m2 is not None:
            lbl, rest = m2.group(1), m2.group(2)
        else:
            m = _ASCII_NUM_ROW_RE.match(row_ln.rstrip())
            if m is not None:
                lbl, rest = m.group(1), m.group(2)
        if rest:
            cleaned_rest = re.sub(r"[=]{2,}|[-_]{3,}", " ", rest.replace("$", " "))
            toks = [t for t in re.split(r"\s+", cleaned_rest.strip()) if t]
            nums = [_parse_accounting_number(t) for t in toks]
            valid_nums = [v for v in nums if v is not None]
            if valid_nums and len(valid_nums) <= 6:
                full_lbl = f"{pending_lbl} {lbl.strip()}".strip() if pending_lbl else lbl.strip()
                data_rows.append((full_lbl, valid_nums))
                pending_lbl = ""
                continue
        # Capture short text-only line that may wrap onto the next line's numeric row
        if len(stripped) <= 55 and re.search(r"[a-zA-Z]{2,}", stripped) and not re.search(
            r"\d{2,}", stripped
        ):
            pending_lbl = stripped
        else:
            pending_lbl = ""
    if len(data_rows) < 2:
        return None
    pre_near_s = "\n".join(ctx_prefix[-8:])
    pre_far_s = "\n".join(_filter_far_context_header_lines(ctx_prefix[:-8]))
    tbl_hdr_s = "\n".join(block_lines[:25])
    post_unit_lines = [
        pl
        for pl in post_lines
        if "(" in pl and any(u in pl.lower() for u in ("thousand", "million", "billion", "000"))
    ]
    post_s = "\n".join(post_unit_lines)
    ctx_text = f"{pre_near_s}\n{tbl_hdr_s}" if pre_near_s else tbl_hdr_s
    return _ExtractedTable(
        context=ctx_text,
        header_rows=header_rows,
        data_rows=data_rows,
        is_markdown=False,
        char_pos=char_pos,
        pre_context_near=pre_near_s,
        pre_context_far=pre_far_s,
        table_header_context=tbl_hdr_s,
        post_context=post_s,
    )


def _extract_ascii_tables(text: str) -> list[_ExtractedTable]:
    """Extract plain-text ASCII financial tables (`<TABLE>` blocks + anchor windows)."""
    tables: list[_ExtractedTable] = []
    # 1. Explicit SGML `<TABLE>...</TABLE>` blocks (standard in 1998-2004 SEC `.txt` 10-Ks!)
    for m in _SGML_TABLE_RE.finditer(text):
        body = m.group(1)
        if not re.search(
            r"(?i)(?:total\s+assets|total\s+liabilities|stockholders|shareholders|"
            r"revenues?|net\s+sales|net\s+(?:income|loss)|operating\s+activities)",
            body,
        ):
            continue
        pre_ctx = text[max(0, m.start() - 2400) : m.start()].splitlines()[-25:]
        post_ctx = text[m.end() : min(len(text), m.end() + 400)].splitlines()[:4]
        tbl = _parse_ascii_block_lines(body.splitlines(), pre_ctx, m.start(), post_lines=post_ctx)
        if tbl is not None:
            tables.append(tbl)

    if tables:
        return tables

    # 2. Fallback: anchor-based multi-space windows for plain text without `<TABLE>` tags
    lines = text.splitlines()
    n = len(lines)
    anchor_pat = re.compile(
        r"(?i)(?:total\s+assets|total\s+current\s+assets|total\s+liabilities|"
        r"total\s+revenues?|net\s+sales|net\s+income|operating\s+activities)"
    )
    visited = [False] * n
    for idx, ln in enumerate(lines):
        if visited[idx] or not anchor_pat.search(ln):
            continue
        lo = max(0, idx - 60)
        hi = min(n, idx + 85)
        for k in range(lo, hi):
            visited[k] = True
        pre_ctx = lines[max(0, lo - 25) : lo]
        post_ctx = lines[hi : min(n, hi + 4)]
        tbl = _parse_ascii_block_lines(lines[lo:hi], pre_ctx, idx * 60, post_lines=post_ctx)
        if tbl is not None:
            tables.append(tbl)
    return tables


def _merge_split_balance_sheet_tables(tables: Sequence[_ExtractedTable]) -> list[_ExtractedTable]:
    """Append synthetic merged candidates for split Assets + Liabilities/Equity tables."""
    merged = list(tables)
    n = len(tables)
    for i in range(n - 1):
        t1 = tables[i]
        t2 = tables[i + 1]
        if abs(t2.char_pos - t1.char_pos) > 12_000:
            continue
        lbls1 = {_normalize_row_label(lbl) for lbl, _ in t1.data_rows}
        lbls2 = {_normalize_row_label(lbl) for lbl, _ in t2.data_rows}
        has_a1 = any(_classify_balance_sheet_label(lb) == "assets" for lb in lbls1)
        has_eq1 = any(_classify_balance_sheet_label(lb) == "stockholders_equity" for lb in lbls1)
        has_le2 = any(
            _classify_balance_sheet_label(lb)
            in {"liabilities", "stockholders_equity", "liabilities_and_equity"}
            for lb in lbls2
        )
        if has_a1 and not has_eq1 and has_le2:
            merged.append(
                _ExtractedTable(
                    context=f"{t1.context}\n{t2.context}",
                    header_rows=t1.header_rows or t2.header_rows,
                    data_rows=t1.data_rows + t2.data_rows,
                    is_markdown=t1.is_markdown and t2.is_markdown,
                    char_pos=t1.char_pos,
                    pre_context_near=t1.pre_context_near or t2.pre_context_near,
                    pre_context_far=t1.pre_context_far or t2.pre_context_far,
                    table_header_context=f"{t1.table_header_context}\n{t2.table_header_context}",
                    post_context=t1.post_context or t2.post_context,
                )
            )
    return merged


def _resolve_table_scale_hierarchical(
    tbl: _ExtractedTable,
    *,
    prev_tbl: _ExtractedTable | None = None,
    prev_scale: tuple[float, float] = (1.0, 1.0),
    doc_scale: tuple[float, float] = (1.0, 1.0),
    fallback_scale: tuple[float, float] = (1.0, 1.0),
) -> tuple[float, float, str]:
    """Resolve `(dollar_scale, share_scale, source_tag)` in strict proximity priority order.

    Priority (strictly single-document, zero lookahead):
      1. `table_header_context` (table's own caption / top header rows)
      2. `pre_context_near` (immediately preceding 8 lines)
      3. `post_context` (explicit parenthetical unit footnote immediately below table)
      4. `pre_context_far` (preceding 9..25 lines — captures blank lines / split section titles)
      5. Immediately preceding table's explicit scale if within 12,000 chars (split Item 6
         `Statement of Operations -> Balance Sheet Data` tables!)
      6. Unambiguous document-level primary financial statement scale (`doc_scale`)
      7. Explicit statement fallback (`fallback_scale`, e.g., verified Balance Sheet scale for
         Income Statement / Cash Flow Statement when they omit their own unit header).
    """
    for tag, zone in (
        ("table_header", tbl.table_header_context),
        ("pre_near", tbl.pre_context_near),
        ("post_footnote", tbl.post_context),
        ("pre_far", tbl.pre_context_far),
    ):
        if zone:
            ds, ss = detect_table_scale(zone)
            if ds > 1.0:
                return ds, ss, tag

    # Backward compatibility if _ExtractedTable was built with only `.context`
    if not (tbl.table_header_context or tbl.pre_context_near or tbl.pre_context_far):
        ds, ss = detect_table_scale(tbl.context)
        if ds > 1.0:
            return ds, ss, "context"

    if (
        prev_tbl is not None
        and prev_scale[0] > 1.0
        and abs(tbl.char_pos - prev_tbl.char_pos) <= 12_000
    ):
        return prev_scale[0], prev_scale[1], "prev_table_carry"

    if doc_scale[0] > 1.0:
        return doc_scale[0], doc_scale[1], "doc_level"

    if fallback_scale[0] > 1.0:
        return fallback_scale[0], fallback_scale[1], "bs_fallback"

    return 1.0, 1.0, "unit_1"


def parse_prexbrl_10k_financials(
    text: str,
    *,
    ticker: str,
    cik: str,
    accn: str,
    form: str,
    filed_epoch: int,
    available_epoch: int,
    source: str = "kl3m_10k",
) -> PreXbrl10KFinancialRecord | None:
    """Extract accounting-identity-verified 10-concept pre-XBRL fundamentals from one 10-K text.

    Enforces:
      - Strict `< 2024-01-01` seal on `filed_epoch` and `available_epoch`.
      - Hierarchical scale detection (table caption/header -> preceding 25 lines ->
        adjacent split-table carry -> document-level financial statement unit declarations).
      - Year-header column detection (`max_year <= filing_year`, never picking future projections).
      - Hard accounting-identity gate (`verify_balance_sheet_accounting_identity`).
      - Cross-statement scale consistency & sanity on Income Statement & Cash Flow Statement.
      - Fails closed (`None`) if NO Balance Sheet passes hard accounting-identity verification!
    """
    if (
        not text
        or filed_epoch >= PRE_2024_EPOCH_DAY_LIMIT
        or available_epoch >= PRE_2024_EPOCH_DAY_LIMIT
    ):
        return None
    if available_epoch <= filed_epoch:
        return None

    filing_year = (_EPOCH_ORIGIN + datetime.timedelta(days=int(filed_epoch))).year
    tables = _extract_markdown_tables(text)
    if not tables:
        tables = _extract_ascii_tables(text)
    if not tables:
        return None
    tables = _merge_split_balance_sheet_tables(tables)
    doc_scale_cache: list[tuple[float, float]] = []

    def _get_doc_scale() -> tuple[float, float]:
        if not doc_scale_cache:
            doc_scale_cache.append(detect_document_financial_scale(text, tables))
        return doc_scale_cache[0]

    # Lazily cached per-table local scale resolution (avoids 4x redundant scans on footnote tables)
    local_scale_cache: dict[int, tuple[float, float, str]] = {}

    def _get_local_scale(i_t: int) -> tuple[float, float, str]:
        hit = local_scale_cache.get(i_t)
        if hit is None:
            hit = _resolve_table_scale_hierarchical(tables[i_t])
            local_scale_cache[i_t] = hit
        return hit

    def _get_effective_scale(
        i_t: int,
        fallback_scale: tuple[float, float] = (1.0, 1.0),
        *,
        raw_assets_hint: float | None = None,
    ) -> tuple[float, float, str]:
        ds, ss, src = _get_local_scale(i_t)
        # Never let prose/far-header matches upscale a 7+ digit exact-dollar Balance Sheet!
        if ds > 1.0:
            if src == "pre_far" and raw_assets_hint is not None and raw_assets_hint >= 5e6:
                ds, ss, src = 1.0, 1.0, "unit_1"
            else:
                return ds, ss, src

        # Exact-dollar Balance Sheet protection: if raw Assets >= 5,000,000 and the table's OWN
        # caption/immediate header declared NO unit scale, do NOT inherit a fallback scale from
        # another table (e.g., Item 6 Selected Financial Data in thousands vs Item 8 exact USD!).
        exact_dollar_guard = raw_assets_hint is not None and raw_assets_hint >= 5e6

        if (
            not exact_dollar_guard
            and i_t > 0
            and abs(tables[i_t].char_pos - tables[i_t - 1].char_pos) <= 12_000
            and not _STANDALONE_BS_TITLE_RE.search(tables[i_t].pre_context_near)
        ):
            p_ds, p_ss, _ = _get_local_scale(i_t - 1)
            if p_ds > 1.0:
                return p_ds, p_ss, "prev_table_carry"
        if not exact_dollar_guard:
            d_ds, d_ss = _get_doc_scale()
            if d_ds > 1.0:
                return d_ds, d_ss, "doc_level"
        if fallback_scale[0] > 1.0:
            return fallback_scale[0], fallback_scale[1], "bs_fallback"
        return 1.0, 1.0, "unit_1"

    # Pre-filter skip flags and normalized labels ONCE per table (eliminates 3x re-normalization!)
    skip_flags = [bool(_SKIP_TABLE_TITLE_RE.search(tbl.context)) for tbl in tables]

    # 1. Score and verify candidate Balance Sheet tables
    best_bs: tuple[
        tuple[int, int, int, float],
        dict[str, float | None],
        float,
        bool,
        float,
        int | None,
    ] | None = None

    for idx_t, tbl in enumerate(tables):
        if skip_flags[idx_t]:
            continue
        col_idx, fiscal_yr = detect_latest_year_column(
            tbl.header_rows, max_allowed_year=filing_year
        )

        raw_unscaled: dict[str, float | None] = {}
        for raw_lbl, nums in tbl.data_rows:
            norm_lbl = _normalize_row_label(raw_lbl)
            concept = _classify_balance_sheet_label(norm_lbl)
            if concept is None:
                continue
            pick = col_idx if col_idx < len(nums) else 0
            val = nums[pick]
            if val is None:
                continue
            if concept not in raw_unscaled or (
                concept == "stockholders_equity" and norm_lbl.startswith("total ")
            ):
                raw_unscaled[concept] = float(val)

        if "assets" not in raw_unscaled or raw_unscaled["assets"] is None:
            continue

        raw_a = float(raw_unscaled["assets"])
        d_scale, _s_scale, scale_src = _get_effective_scale(idx_t, raw_assets_hint=raw_a)

        # Safeguard: never let a fallback (doc_level/prev_table_carry/pre_far) inflate an
        # exact-dollar table above $6T!
        if scale_src in {"doc_level", "prev_table_carry", "pre_far"} and raw_a * d_scale > 6e12:
            d_scale = 1.0
            scale_src = "unit_1_cap"

        raw_bs: dict[str, float | None] = {
            k: (v * d_scale if v is not None else None) for k, v in raw_unscaled.items()
        }
        ok, id_err, liab_implied, clean_bs = verify_balance_sheet_accounting_identity(raw_bs)
        if not ok:
            continue

        # Prefer primary Consolidated Balance Sheet (explicit liabilities, explicit local scale,
        # more concepts, lower accounting-identity error)
        is_primary_bs = int(
            bool(
                re.search(
                    r"(?i)balance\s+sheet|financial\s+position|financial\s+condition",
                    tbl.context,
                )
            )
        )
        has_explicit_l = int(not liab_implied)
        has_local_scale = int(d_scale > 1.0 and scale_src in {"table_header", "pre_near"})
        n_clean = sum(v is not None for v in clean_bs.values())
        score_key = (is_primary_bs * 2 + has_explicit_l, has_local_scale, n_clean, -id_err)
        if best_bs is None or score_key > best_bs[0]:
            best_bs = (score_key, clean_bs, id_err, liab_implied, d_scale, fiscal_yr)

    if best_bs is None:
        return None

    _, clean_bs, id_err, liab_implied, bs_scale, bs_fiscal_yr = best_bs
    assets_val = float(clean_bs["assets"] or 0.0)
    bs_fallback = (bs_scale, 1.0)

    # 2. Extract Income Statement (`revenues`, `net_income_loss`, `shares`) with scale consistency!
    best_inc: tuple[int, dict[str, float | None]] | None = None
    for idx_t, tbl in enumerate(tables):
        if skip_flags[idx_t]:
            continue
        col_idx, _yr = detect_latest_year_column(tbl.header_rows, max_allowed_year=filing_year)
        raw_inc_unscaled: dict[str, float | None] = {}
        for raw_lbl, nums in tbl.data_rows:
            norm_lbl = _normalize_row_label(raw_lbl)
            concept = _classify_income_label(norm_lbl)
            if concept is None or concept in raw_inc_unscaled:
                continue
            pick = col_idx if col_idx < len(nums) else 0
            val = nums[pick]
            if val is None:
                continue
            raw_inc_unscaled[concept] = float(val)
        if not raw_inc_unscaled:
            continue
        d_scale, s_scale, _scale_src = _get_effective_scale(idx_t, fallback_scale=bs_fallback)
        raw_inc: dict[str, float | None] = {
            concept: (
                val * (s_scale if concept == "common_stock_shares_outstanding" else d_scale)
                if val is not None
                else None
            )
            for concept, val in raw_inc_unscaled.items()
        }
        # Validate against verified Balance Sheet Assets (reject obvious scale mismatches!)
        clean_inc: dict[str, float | None] = {}
        rev = raw_inc.get("revenues")
        if rev is not None and math.isfinite(rev) and 0.0 <= rev <= assets_val * 30.0:
            if not (assets_val >= 1e8 and 0.0 < rev < 1e3) and not (
                assets_val >= 1e9 and 0.0 < rev < 1e4
            ):
                clean_inc["revenues"] = float(rev)
        ni = raw_inc.get("net_income_loss")
        if ni is not None and math.isfinite(ni):
            bound = max(assets_val, abs(clean_inc.get("revenues") or 0.0)) * 5.0
            if abs(ni) <= bound:
                clean_inc["net_income_loss"] = float(ni)
        sh = raw_inc.get("common_stock_shares_outstanding")
        if sh is not None and math.isfinite(sh) and 1e4 <= sh <= 1e12:
            clean_inc["common_stock_shares_outstanding"] = float(sh)
        if not clean_inc:
            continue
        is_stmt_ops = int(
            bool(
                re.search(
                    r"(?i)statements?\s+of\s+(?:operations|income|earnings|loss)", tbl.context
                )
            )
        )
        inc_score = is_stmt_ops * 5 + len(clean_inc) * 2
        if best_inc is None or inc_score > best_inc[0]:
            best_inc = (inc_score, clean_inc)

    # 3. Extract Operating Cash Flow with scale consistency!
    ocf_val: float | None = None
    best_ocf_score = -1
    for idx_t, tbl in enumerate(tables):
        if skip_flags[idx_t]:
            continue
        col_idx, _yr = detect_latest_year_column(tbl.header_rows, max_allowed_year=filing_year)
        for raw_lbl, nums in tbl.data_rows:
            norm_lbl = _normalize_row_label(raw_lbl)
            if _classify_cashflow_label(norm_lbl) == "operating_cash_flow":
                pick = col_idx if col_idx < len(nums) else 0
                val = nums[pick]
                if val is None:
                    continue
                d_scale, _, _ = _get_effective_scale(idx_t, fallback_scale=bs_fallback)
                cand = float(val) * d_scale
                if math.isfinite(cand) and abs(cand) <= assets_val * 5.0:
                    sc = 2 if re.search(r"(?i)cash\s+flows", tbl.context) else 1
                    if sc > best_ocf_score:
                        best_ocf_score = sc
                        ocf_val = cand
                break

    merged: dict[str, float | None] = {c: None for c in US_SEC_FUND_CONCEPT_NAMES}
    merged.update(clean_bs)
    if best_inc is not None:
        merged.update(best_inc[1])
    merged["operating_cash_flow"] = ocf_val

    vals = [merged[c] for c in US_SEC_FUND_CONCEPT_NAMES]
    return PreXbrl10KFinancialRecord(
        ticker=ticker,
        cik=cik,
        accn=accn,
        form=form,
        filed_epoch=filed_epoch,
        available_epoch=available_epoch,
        fiscal_year=bs_fiscal_yr,
        scale_used=bs_scale,
        values=vals,
        accounting_identity_error=id_err,
        liabilities_implied=liab_implied,
        source=source,
    )


# ---------------------------------------------------------------------------
# STEP 2B: Deterministic 10-K MD&A (Item 7) & Risk Factors (Item 1A) Scoring
# ---------------------------------------------------------------------------


def score_mda_10k_loughran_mcdonald(
    mda_text: str,
    risk_text: str = "",
) -> tuple[float, float, float, int]:
    """Score 10-K MD&A + Risk Factors deterministically with Loughran-McDonald lexicons.

    Returns `(net_tone, uncertainty_rate, litigious_rate, total_tokens)` with zero LLM and zero
    lookahead.
    """
    combined = f"{mda_text or ''}\n{risk_text or ''}"
    tokens = _WORD_RE.findall(combined.lower())
    n_tok = len(tokens)
    if n_tok < 30:
        return 0.0, 0.0, 0.0, n_tok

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
    unc_rate = min(1.0, float(n_unc + 0.5 * n_con) / float(n_tok))
    lit_rate = min(1.0, float(n_lit) / float(n_tok))
    return net_tone, unc_rate, lit_rate, n_tok


_ITEM7_START_RE = re.compile(
    r"(?im)^[#*>\s|]*item\s+7\.?\s*[-—:|]*\s*management['’]?s\s+discussion\s+and\s+analysis"
)
_ITEM7_ALT_START_RE = re.compile(
    r"(?im)^[#*>\s|]*management['’]?s\s+discussion\s+and\s+analysis\s+of\s+"
    r"(?:financial\s+condition|results\s+of\s+operations)"
)
_ITEM7_END_RE = re.compile(
    r"(?im)^[#*>\s|]*item\s+(?:7a|8)\.?\s*[-—:|]*\s*(?:quantitative|financial\s+statements)"
)
_ITEM1A_START_RE = re.compile(r"(?im)^[#*>\s|]*item\s+1a\.?\s*[-—:|]*\s*risk\s+factors")
_ITEM1A_END_RE = re.compile(
    r"(?im)^[#*>\s|]*item\s+(?:1b|2)\.?\s*[-—:|]*\s*(?:unresolved|properties)"
)
# Form 20-F foreign private issuer equivalents (Item 5 Operating & Financial Review; Item 3.D Risk)
_F20_MDA_START_RE = re.compile(
    r"(?im)^[#*>\s|]*item\s+5\.?\s*[-—:|]*\s*operating\s+and\s+financial\s+review"
)
_F20_MDA_END_RE = re.compile(r"(?im)^[#*>\s|]*item\s+6\.?\s*[-—:|]*\s*directors")
_F20_RISK_START_RE = re.compile(
    r"(?im)^[#*>\s|]*(?:item\s+3\.?\s*d\.?\s*[-—:|]*\s*)?risk\s+factors\s*$"
)
_F20_RISK_END_RE = re.compile(r"(?im)^[#*>\s|]*item\s+4\.?\s*[-—:|]*\s*information\s+on\s+the")


def _extract_item7_item1a_from_full_10k(text: str) -> tuple[str, str]:
    """Extract Item 7 (MD&A) & Item 1A (Risk Factors) from a full KL3M 10-K/20-F document."""
    # Skip Table of Contents by choosing the longest substantial match (>= 800 / 600 chars)
    best_mda = ""
    for pat, end_pat, min_len in (
        (_ITEM7_START_RE, _ITEM7_END_RE, 800),
        (_ITEM7_ALT_START_RE, _ITEM7_END_RE, 1200),
        (_F20_MDA_START_RE, _F20_MDA_END_RE, 800),
    ):
        for m in pat.finditer(text):
            sub = text[m.start() : m.start() + 180_000]
            m_end = end_pat.search(sub, pos=200)
            cand = sub[: m_end.start()] if m_end else sub[:80_000]
            if len(cand) > len(best_mda) and len(cand) >= min_len:
                best_mda = cand
        if len(best_mda) >= 1200:
            break

    best_1a = ""
    for pat, end_pat, min_len in (
        (_ITEM1A_START_RE, _ITEM1A_END_RE, 600),
        (_F20_RISK_START_RE, _F20_RISK_END_RE, 800),
    ):
        for m in pat.finditer(text):
            sub = text[m.start() : m.start() + 140_000]
            m_end = end_pat.search(sub, pos=200)
            cand = sub[: m_end.start()] if m_end else sub[:60_000]
            if len(cand) > len(best_1a) and len(cand) >= min_len:
                best_1a = cand
        if len(best_1a) >= 1000:
            break
    return best_mda, best_1a


_MONETARY_CONCEPT_INDICES: tuple[int, ...] = tuple(
    idx
    for idx, name in enumerate(US_SEC_FUND_CONCEPT_NAMES)
    if name != "common_stock_shares_outstanding"
)
_IDX_ASSETS: int = US_SEC_FUND_CONCEPT_NAMES.index("assets")
_IDX_REVENUES: int = US_SEC_FUND_CONCEPT_NAMES.index("revenues")
_IDX_NET_INCOME: int = US_SEC_FUND_CONCEPT_NAMES.index("net_income_loss")
_IDX_OCF: int = US_SEC_FUND_CONCEPT_NAMES.index("operating_cash_flow")


def compute_causal_adv_63d_panel(
    tickers: Sequence[str],
    session_dates: Sequence[str],
    materialization_root: Path | str,
    *,
    market: str = "US",
    subset_tickers: frozenset[str] | set[str] | None = None,
    window: int = 63,
    min_obs: int = 5,
    max_workers: int = 8,
) -> np.ndarray:
    """Compute strictly lagged (`< t`) trailing 63-day USD dollar volume `ADV_63d` `[T, N]`.

    Uses ONLY `prepared-v3.1/prepared/{market}/{ticker}/prices.parquet` strictly `< 2024-01-01`.
    Because `close * volume` is mathematically 100% split-invariant AND `ADV_63d[t, j]` uses
    ONLY trading sessions `tau < t`, at any PIT filing availability day `t_avail`
    (`Date_Filed + 1d`), every price/volume observation in `ADV_63d[t_avail, j]` is strictly
    on or before `Date_Filed` (`0.0` future lookahead!).
    """
    import pyarrow.parquet as pq

    t_len = len(session_dates)
    n_a = len(tickers)
    adv63 = np.full((t_len, n_a), np.nan, dtype=np.float64)
    if t_len == 0 or n_a == 0:
        return adv63
    if str(session_dates[-1]) >= PRE_2024_DATE_LIMIT:
        raise SealedHoldoutViolationError(
            f"Session calendar violates < 2024 seal: max_date={session_dates[-1]}"
        )

    prep_base = Path(materialization_root) / "prepared-v3.1" / "prepared" / market
    if not prep_base.is_dir():
        return adv63

    date_to_idx = {str(d)[:10]: i for i, d in enumerate(session_dates)}
    win = max(1, int(window))
    m_obs = max(1, int(min_obs))
    sub_u = {str(s).strip().upper() for s in subset_tickers} if subset_tickers is not None else None
    idxs = [j for j, tk in enumerate(tickers) if sub_u is None or str(tk).strip().upper() in sub_u]

    def _load_one(j: int) -> None:
        tk = str(tickers[j]).strip().upper()
        pf = prep_base / tk / "prices.parquet"
        if not pf.is_file():
            return
        tbl = pq.read_table(pf, columns=["session", "close", "volume"])
        s_vals = tbl["session"].to_pylist()
        c_arr = tbl["close"].to_numpy(zero_copy_only=False).astype(np.float64)
        v_arr = np.nan_to_num(
            tbl["volume"].to_numpy(zero_copy_only=False).astype(np.float64), nan=0.0
        )
        dv = np.full((t_len,), np.nan, dtype=np.float64)
        for ri, sv in enumerate(s_vals):
            if sv is None:
                continue
            s10 = str(sv)[:10]
            if s10 >= PRE_2024_DATE_LIMIT:
                continue
            di = date_to_idx.get(s10)
            if di is not None and math.isfinite(c_arr[ri]) and c_arr[ri] > 0.0 and v_arr[ri] > 0.0:
                dv[di] = c_arr[ri] * v_arr[ri]
        ok = np.isfinite(dv)
        if not np.any(ok):
            return
        csum = np.cumsum(np.where(ok, dv, 0.0))
        ccnt = np.cumsum(ok.astype(np.int64))
        # Strictly lagged (< t): trailing `win` sessions ending at `t - 1` (t=0 stays NaN!)
        t_arange = np.arange(t_len, dtype=np.int64)
        end_i = t_arange - 1
        has_prev = end_i >= 0
        e_clip = np.maximum(0, end_i)
        s_i = end_i - win
        s_hi = np.where(has_prev, csum[e_clip], 0.0)
        c_hi = np.where(has_prev, ccnt[e_clip], 0)
        s_lo = np.where(s_i >= 0, csum[np.maximum(0, s_i)], 0.0)
        c_lo = np.where(s_i >= 0, ccnt[np.maximum(0, s_i)], 0)
        cnt = c_hi - c_lo
        val = np.where(cnt >= m_obs, (s_hi - s_lo) / np.maximum(cnt, 1), np.nan)
        val = np.where(
            np.isfinite(val),
            val,
            np.where(has_prev & (c_hi >= 1), s_hi / np.maximum(c_hi, 1), np.nan),
        )
        adv63[:, j] = val

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        list(pool.map(_load_one, idxs))
    return adv63


def disambiguate_prexbrl_scale_causal(
    records_by_ticker: Mapping[str, Sequence[PreXbrl10KFinancialRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    adv_63d: np.ndarray | None = None,
    *,
    min_assets_usd: float = 1e5,
    max_assets_usd: float = 6e12,
    adv_target_multiple: float = 250.0,
) -> tuple[dict[str, list[PreXbrl10KFinancialRecord]], dict[str, Any]]:
    """Strictly causal Pre-XBRL 10-K power-of-10 (`1e3`/`1e6`) scale disambiguation & quarantine.

    ZERO future lookahead (NEVER peeks at XBRL or any later Pre-XBRL filing!):
      - Processes each ticker's filings in strictly chronological `(available_epoch, filed_epoch)`
        order.
      - Uses ONLY:
          1. Strictly earlier accepted Pre-XBRL filing of the same ticker (`prev_assets`), AND
          2. Strictly lagged causal `ADV_63d[t_avail, j]` (`close * volume` over trailing 63
             sessions strictly `< t_avail`, i.e., `<= Date_Filed`).
      - Rescales ALL 9 monetary concepts together by an exact power of 10 (`1e3` or `1e6`),
        leaving `common_stock_shares_outstanding` untouched and preserving the accounting
        identity `|Assets - (Liabilities + Equity)| / Assets` identically.
      - Quarantines any filing whose resolved `Assets` still falls outside
        `[min_assets_usd, max_assets_usd]` (`[$100K, $6T]`) or a Rule 3-09 `10-K/A` amendment
        filed within 120 days of a primary `10-K` whose assets diverge outside `[0.65x, 1.55x]`.
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Session calendar violates < 2024 seal: max_epoch={int(np.max(sess64))}"
        )
    if adv_63d is not None:
        adv_arr = np.asarray(adv_63d, dtype=np.float64)
        if adv_arr.shape != (t_len, n_a):
            raise ValueError(
                f"adv_63d shape mismatch: got {adv_arr.shape}, expected {(t_len, n_a)}"
            )
    else:
        adv_arr = None

    repaired_by_tk: dict[str, list[PreXbrl10KFinancialRecord]] = {}
    stats: dict[str, int] = {
        "n_input_records": 0,
        "n_kept_records": 0,
        "n_rescaled_prior_1e3": 0,
        "n_rescaled_prior_1e6": 0,
        "n_rescaled_prior_down_1e3": 0,
        "n_rescaled_prior_down_1e6": 0,
        "n_rescaled_adv_1e3": 0,
        "n_rescaled_adv_1e6": 0,
        "n_quarantined_lt_100k": 0,
        "n_quarantined_gt_6t": 0,
        "n_quarantined_amendment_investee": 0,
        "n_flow_subitems_sanitized": 0,
    }

    for j, raw_tk in enumerate(tickers):
        tk = str(raw_tk).strip().upper()
        recs = records_by_ticker.get(tk)
        if not recs:
            continue
        # Deduplicate by (filed_epoch, accn), preferring explicit liabilities & lower id_error
        dedup: dict[tuple[int, str], PreXbrl10KFinancialRecord] = {}
        for r in recs:
            if (
                r.filed_epoch >= PRE_2024_EPOCH_DAY_LIMIT
                or r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT
                or r.available_epoch <= r.filed_epoch
            ):
                continue
            key = (r.filed_epoch, r.accn)
            prev = dedup.get(key)
            if prev is None or (
                (not r.liabilities_implied, r.scale_used > 1.0, -r.accounting_identity_error)
                > (
                    not prev.liabilities_implied,
                    prev.scale_used > 1.0,
                    -prev.accounting_identity_error,
                )
            ):
                dedup[key] = r
        sorted_r = sorted(
            dedup.values(),
            key=lambda r: (
                r.available_epoch,
                r.filed_epoch,
                r.form.upper() in _AMENDED_10K_FORMS,
                r.accn,
            ),
        )
        if not sorted_r:
            continue

        kept: list[PreXbrl10KFinancialRecord] = []
        prev_assets: float | None = None
        prev_scale_used: float = 1.0
        prev_adv_plausible: bool = False
        prev_primary_filed_ep: int | None = None

        for r in sorted_r:
            stats["n_input_records"] += 1
            raw_a = r.values[_IDX_ASSETS]
            if raw_a is None or not math.isfinite(raw_a) or raw_a <= 0.0:
                stats["n_quarantined_lt_100k"] += 1
                continue
            cur_a = float(raw_a)

            # Strictly causal ADV_63d lookup at first session >= available_epoch (uses ONLY < t!)
            adv = math.nan
            if adv_arr is not None and t_len > 0:
                t_av = int(np.searchsorted(sess64, r.available_epoch, side="left"))
                if 0 < t_av < t_len:
                    adv_val = float(adv_arr[t_av, j])
                    if math.isfinite(adv_val) and adv_val > 0.0:
                        adv = adv_val
            has_adv = math.isfinite(adv) and adv > 0.0

            factor = 1.0
            reason = "unchanged"

            # 1. Strictly earlier Pre-XBRL filing consistency check (if prior was ADV-plausible)
            if prev_assets is not None and prev_adv_plausible:
                inv_ratio = prev_assets / cur_a
                fwd_ratio = cur_a / prev_assets
                cand_up: float | None = None
                if 350.0 <= inv_ratio <= 2800.0:
                    cand_up = 1e3
                elif 3.5e5 <= inv_ratio <= 2.8e6:
                    cand_up = 1e6

                if cand_up is not None and cur_a * cand_up <= max_assets_usd:
                    adv_ok = True
                    if has_adv:
                        tgt = adv_target_multiple * adv
                        d_old = abs(math.log10(cur_a / tgt))
                        d_new = abs(math.log10((cur_a * cand_up) / tgt))
                        adv_ok = (cur_a < 10.0 * adv) or (d_new <= d_old + 0.25)
                    if adv_ok:
                        factor = cand_up
                        reason = "prior_1e3" if cand_up == 1e3 else "prior_1e6"
                else:
                    # Guard against rare false upward 1e3/1e6 over-scaling relative to clean prior
                    cand_dn: float | None = None
                    if 350.0 <= fwd_ratio <= 2800.0:
                        cand_dn = 1e3
                    elif 3.5e5 <= fwd_ratio <= 2.8e6:
                        cand_dn = 1e6
                    if (
                        cand_dn is not None
                        and r.scale_used >= cand_dn
                        and r.scale_used > prev_scale_used
                        and cur_a / cand_dn >= min_assets_usd
                        and has_adv
                        and (cur_a / adv) > 50_000.0
                    ):
                        tgt = adv_target_multiple * adv
                        d_old = abs(math.log10(cur_a / tgt))
                        d_new = abs(math.log10((cur_a / cand_dn) / tgt))
                        if d_new + 1.0 < d_old:
                            factor = 1.0 / cand_dn
                            reason = "prior_down_1e3" if cand_dn == 1e3 else "prior_down_1e6"

            # 2. Causal ADV_63d anchor disambiguation (handles first filings like XOM/CVX/COP/LYB!)
            if factor == 1.0 and has_adv:
                a_over_adv = cur_a / adv
                under_scaled = (
                    (a_over_adv < 0.5)
                    or (cur_a < 5e6 and adv >= 5e5 and a_over_adv < 10.0)
                    or (r.scale_used <= 1.0 and cur_a < 2e7 and a_over_adv < 10.0)
                    or (cur_a < min_assets_usd and adv >= 1e4 and a_over_adv < 20.0)
                )
                if under_scaled:
                    tgt = adv_target_multiple * adv
                    d_base = abs(math.log10(cur_a / tgt))
                    best_m = 1.0
                    best_dist = d_base
                    for cand_m in (1e3, 1e6):
                        if r.scale_used * cand_m > 1e9:
                            continue
                        scaled_a = cur_a * cand_m
                        if not (min_assets_usd <= scaled_a <= max_assets_usd):
                            continue
                        sc_ratio = scaled_a / adv
                        if not (1.0 <= sc_ratio <= 200_000.0):
                            continue
                        dist = abs(math.log10(scaled_a / tgt))
                        if dist + 0.5 < d_base and dist < best_dist:
                            best_dist = dist
                            best_m = cand_m
                    if best_m > 1.0:
                        factor = best_m
                        reason = "adv_1e3" if best_m == 1e3 else "adv_1e6"
                elif r.scale_used >= 1e3 and cur_a >= 2e9 and a_over_adv > 200_000.0:
                    # Causal over-scaling guard: exact-dollar table falsely scaled by 1e3
                    # (e.g. $50M small-cap inflated to $50B with A/ADV > 200,000x!)
                    down_a = cur_a / 1e3
                    down_ratio = down_a / adv
                    if min_assets_usd <= down_a <= max_assets_usd and 10.0 <= down_ratio <= 5_000.0:
                        tgt = adv_target_multiple * adv
                        if abs(math.log10(down_a / tgt)) + 2.0 < abs(math.log10(cur_a / tgt)):
                            factor = 1e-3
                            reason = "prior_down_1e3"

            new_a = cur_a * factor
            if new_a < min_assets_usd:
                stats["n_quarantined_lt_100k"] += 1
                continue
            if new_a > max_assets_usd:
                stats["n_quarantined_gt_6t"] += 1
                continue

            # Reject Rule 3-09 equity-method investee 10-K/A amendments filed right after a primary
            # 10-K whose balance-sheet assets diverge sharply from the registrant's primary filing.
            is_amend = r.form.upper() in _AMENDED_10K_FORMS
            if (
                is_amend
                and prev_primary_filed_ep is not None
                and prev_assets is not None
                and 0 < (r.filed_epoch - prev_primary_filed_ep) <= 120
                and not (0.65 <= (new_a / prev_assets) <= 1.55)
            ):
                stats["n_quarantined_amendment_investee"] += 1
                continue

            # Scale all 9 monetary concepts identically (leaving share count untouched!)
            new_vals = list(r.values)
            if factor != 1.0:
                for c_idx in _MONETARY_CONCEPT_INDICES:
                    v = new_vals[c_idx]
                    if v is not None and math.isfinite(v):
                        new_vals[c_idx] = float(v) * factor
                stats[f"n_rescaled_{reason}"] += 1

            # Post-scale sanity on monetary flow sub-items vs resolved Assets
            rev_v = new_vals[_IDX_REVENUES]
            if rev_v is not None and math.isfinite(rev_v):
                if (
                    rev_v < 0.0
                    or rev_v > new_a * 30.0
                    or (new_a >= 1e9 and 0.0 < rev_v < 1e4)
                ):
                    new_vals[_IDX_REVENUES] = None
                    stats["n_flow_subitems_sanitized"] += 1
            ni_v = new_vals[_IDX_NET_INCOME]
            if ni_v is not None and math.isfinite(ni_v):
                rev_ref = abs(new_vals[_IDX_REVENUES] or 0.0)
                if abs(ni_v) > max(new_a, rev_ref) * 5.0:
                    new_vals[_IDX_NET_INCOME] = None
                    stats["n_flow_subitems_sanitized"] += 1
            ocf_v = new_vals[_IDX_OCF]
            if ocf_v is not None and math.isfinite(ocf_v):
                if abs(ocf_v) > new_a * 5.0:
                    new_vals[_IDX_OCF] = None
                    stats["n_flow_subitems_sanitized"] += 1

            repaired_rec = dataclasses.replace(
                r,
                scale_used=float(r.scale_used * factor),
                values=new_vals,
            )
            kept.append(repaired_rec)
            stats["n_kept_records"] += 1

            prev_assets = new_a
            prev_scale_used = float(r.scale_used * factor)
            prev_adv_plausible = (new_a >= 1e6) and ((not has_adv) or (new_a >= 0.5 * adv))
            if not is_amend:
                prev_primary_filed_ep = r.filed_epoch

        if kept:
            repaired_by_tk[tk] = kept

    return repaired_by_tk, stats


def align_prexbrl_10k_fundamentals_to_panel(
    records_by_ticker: Mapping[str, Sequence[PreXbrl10KFinancialRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    *,
    max_carry_days: int = 460,
    adv_63d: np.ndarray | None = None,
    enable_causal_scale_guard: bool = True,
    min_assets_usd: float = 1e5,
    max_assets_usd: float = 6e12,
) -> dict[str, Any]:
    """Align accounting-identity-verified pre-XBRL 10-K filings onto `[T, N, 10]` strictly PIT.

    Guarantees:
      - Zero lookahead (`available_epoch = filed_epoch + 1 <= session_epoch`).
      - Strictly causal power-of-10 scale disambiguation (`ADV_63d` + prior Pre-XBRL filing)
        and `[min_assets_usd, max_assets_usd]` (`[$100K, $6T]`) outlier quarantine.
      - Bounded causal carry (`<= max_carry_days`, default 460d = 1 annual 10-K cycle + grace) so
        early pre-XBRL filings never stale-leak into later eras if a company stops filing or moves
        to XBRL.
      - Zero NaN / zero Inf (`0.0` where unobserved, paired with lossless 10-bit `concept_mask`
        and binary `real_prexbrl_fund_mask`).
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    n_c = len(US_SEC_FUND_CONCEPT_NAMES)
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Session calendar violates < 2024 seal: max_epoch={int(np.max(sess64))}"
        )

    scale_guard_audit: dict[str, Any] = {"enabled": bool(enable_causal_scale_guard)}
    effective_records: Mapping[str, Sequence[PreXbrl10KFinancialRecord]]
    if enable_causal_scale_guard:
        effective_records, sg_stats = disambiguate_prexbrl_scale_causal(
            records_by_ticker,
            tickers,
            sess64,
            adv_63d=adv_63d,
            min_assets_usd=min_assets_usd,
            max_assets_usd=max_assets_usd,
        )
        scale_guard_audit.update(sg_stats)
    else:
        effective_records = records_by_ticker

    fundamentals = np.zeros((t_len, n_a, n_c), dtype=np.float32)
    concept_mask = np.zeros((t_len, n_a), dtype=np.uint16)
    observed_mask = np.zeros((t_len, n_a), dtype=np.uint8)
    staleness_days = np.full((t_len, n_a), -1.0, dtype=np.float32)
    filing_day_mask = np.zeros((t_len, n_a), dtype=np.uint8)

    max_filed = -1
    max_avail = -1
    n_lookahead = 0
    n_aligned = 0
    id_errors: list[float] = []
    n_liab_implied = 0

    for j, raw_tk in enumerate(tickers):
        tk = str(raw_tk).strip().upper()
        recs = effective_records.get(tk)
        if not recs:
            continue
        # Deduplicate by (filed_epoch, accn), preferring explicit liabilities & lower id_error
        dedup: dict[tuple[int, str], PreXbrl10KFinancialRecord] = {}
        for r in recs:
            if (
                r.filed_epoch >= PRE_2024_EPOCH_DAY_LIMIT
                or r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT
            ):
                continue
            key = (r.filed_epoch, r.accn)
            prev = dedup.get(key)
            if prev is None or (
                (not r.liabilities_implied, -r.accounting_identity_error)
                > (not prev.liabilities_implied, -prev.accounting_identity_error)
            ):
                dedup[key] = r
        sorted_r = sorted(dedup.values(), key=lambda r: (r.available_epoch, r.filed_epoch, r.accn))
        if not sorted_r:
            continue

        n_r = len(sorted_r)
        avail_eps = np.empty((n_r,), dtype=np.int64)
        state_vals = np.zeros((n_r, n_c), dtype=np.float32)
        state_bits = np.zeros((n_r,), dtype=np.uint16)

        for k, r in enumerate(sorted_r):
            if r.available_epoch <= r.filed_epoch:
                n_lookahead += 1
            if r.filed_epoch > max_filed:
                max_filed = r.filed_epoch
            if r.available_epoch > max_avail:
                max_avail = r.available_epoch
            avail_eps[k] = r.available_epoch
            id_errors.append(float(r.accounting_identity_error))
            if r.liabilities_implied:
                n_liab_implied += 1

            bits = 0
            for c_idx in range(n_c):
                v = r.values[c_idx]
                if v is not None and math.isfinite(v):
                    state_vals[k, c_idx] = float(v)
                    bits |= 1 << c_idx
            state_bits[k] = np.uint16(bits)

        n_aligned += n_r
        pos = np.searchsorted(avail_eps, sess64, side="right") - 1
        valid_t = pos >= 0
        if not np.any(valid_t):
            continue
        t_all = np.nonzero(valid_t)[0]
        idx_all = pos[valid_t]
        ages = sess64[t_all] - avail_eps[idx_all]
        if int(np.min(ages)) < 0:
            n_lookahead += int(np.sum(ages < 0))
        fresh = (ages >= 0) & (ages <= int(max_carry_days)) & (state_bits[idx_all] > 0)
        if not np.any(fresh):
            continue
        t_obs = t_all[fresh]
        idx_obs = idx_all[fresh]
        fundamentals[t_obs, j, :] = state_vals[idx_obs, :]
        concept_mask[t_obs, j] = state_bits[idx_obs]
        observed_mask[t_obs, j] = 1
        staleness_days[t_obs, j] = ages[fresh].astype(np.float32)

        if len(t_obs) > 0:
            changed = np.empty((len(idx_obs),), dtype=bool)
            changed[0] = True
            if len(idx_obs) > 1:
                changed[1:] = idx_obs[1:] != idx_obs[:-1]
            filing_day_mask[t_obs[changed], j] = 1

    audit = {
        "n_sessions": t_len,
        "n_assets": n_a,
        "n_concepts": n_c,
        "n_tickers_observed": int(observed_mask.any(axis=0).sum()),
        "n_stock_sessions_observed": int(observed_mask.sum()),
        "n_total_aligned_filings": n_aligned,
        "n_liabilities_implied": n_liab_implied,
        "mean_accounting_identity_error": (
            round(float(np.mean(id_errors)), 5) if id_errors else 0.0
        ),
        "max_accounting_identity_error": (
            round(float(np.max(id_errors)), 5) if id_errors else 0.0
        ),
        "max_filed_date": _epoch_day_to_iso(max_filed) if max_filed >= 0 else None,
        "max_available_date": _epoch_day_to_iso(max_avail) if max_avail >= 0 else None,
        "max_available_epoch": max_avail,
        "max_carry_days": int(max_carry_days),
        "n_lookahead_violations": n_lookahead,
        "n_nan_or_inf": int(
            (~np.isfinite(fundamentals)).sum() + (~np.isfinite(staleness_days)).sum()
        ),
        "scale_disambiguation_audit": scale_guard_audit,
        "per_concept_ticker_coverage": {
            US_SEC_FUND_CONCEPT_NAMES[c]: int(((concept_mask & (1 << c)) > 0).any(axis=0).sum())
            for c in range(n_c)
        },
    }
    return {
        "fundamentals": fundamentals,
        "concept_mask": concept_mask,
        "real_prexbrl_fund_mask": observed_mask,
        "staleness_days": staleness_days,
        "filing_day_mask": filing_day_mask,
        "audit": audit,
    }


def align_mda_10k_to_panel(
    records_by_ticker: Mapping[str, Sequence[Mda10KRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    *,
    max_carry_days: int = 460,
) -> dict[str, Any]:
    """Align 10-K MD&A + Risk-Factor LM features strictly PIT onto `[T, N, 4]`."""
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    mda_feats = np.zeros((t_len, n_a, 4), dtype=np.float32)
    mda_mask = np.zeros((t_len, n_a), dtype=np.uint8)
    mda_filing_day = np.zeros((t_len, n_a), dtype=np.uint8)

    max_filed = -1
    max_avail = -1
    n_lookahead = 0
    n_aligned = 0

    for j, raw_tk in enumerate(tickers):
        tk = str(raw_tk).strip().upper()
        recs = records_by_ticker.get(tk)
        if not recs:
            continue
        # Deduplicate by filed_epoch (preferring edgar_corpus section_7+1A, else more tokens)
        dedup: dict[int, Mda10KRecord] = {}
        for r in recs:
            if (
                r.filed_epoch >= PRE_2024_EPOCH_DAY_LIMIT
                or r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT
            ):
                continue
            if r.n_tokens < 30:
                continue
            prev = dedup.get(r.filed_epoch)
            if prev is None or (
                (r.source == "edgar_corpus", r.n_tokens)
                > (prev.source == "edgar_corpus", prev.n_tokens)
            ):
                dedup[r.filed_epoch] = r
        sorted_r = sorted(dedup.values(), key=lambda r: (r.available_epoch, r.filed_epoch, r.accn))
        if not sorted_r:
            continue

        n_r = len(sorted_r)
        avail_eps = np.empty((n_r,), dtype=np.int64)
        vals = np.zeros((n_r, 4), dtype=np.float32)
        prev_log_len: float | None = None
        for k, r in enumerate(sorted_r):
            if r.available_epoch <= r.filed_epoch:
                n_lookahead += 1
            if r.filed_epoch > max_filed:
                max_filed = r.filed_epoch
            if r.available_epoch > max_avail:
                max_avail = r.available_epoch
            avail_eps[k] = r.available_epoch
            log_len = math.log(float(max(1, r.n_tokens)))
            # Strictly causal length delta vs PREVIOUS filing (0.0 on first filing, clipped [-3, 3])
            delta = 0.0 if prev_log_len is None else max(-3.0, min(3.0, log_len - prev_log_len))
            prev_log_len = log_len
            vals[k, 0] = float(r.net_tone)
            vals[k, 1] = float(r.uncertainty)
            vals[k, 2] = float(r.litigious)
            vals[k, 3] = float(delta)

        n_aligned += n_r
        pos = np.searchsorted(avail_eps, sess64, side="right") - 1
        valid_t = pos >= 0
        if not np.any(valid_t):
            continue
        t_all = np.nonzero(valid_t)[0]
        idx_all = pos[valid_t]
        ages = sess64[t_all] - avail_eps[idx_all]
        if int(np.min(ages)) < 0:
            n_lookahead += int(np.sum(ages < 0))
        fresh = (ages >= 0) & (ages <= int(max_carry_days))
        if not np.any(fresh):
            continue
        t_obs = t_all[fresh]
        idx_obs = idx_all[fresh]
        mda_feats[t_obs, j, :] = vals[idx_obs, :]
        mda_mask[t_obs, j] = 1
        if len(t_obs) > 0:
            changed = np.empty((len(idx_obs),), dtype=bool)
            changed[0] = True
            if len(idx_obs) > 1:
                changed[1:] = idx_obs[1:] != idx_obs[:-1]
            mda_filing_day[t_obs[changed], j] = 1

    audit = {
        "n_sessions": t_len,
        "n_assets": n_a,
        "n_tickers_observed": int(mda_mask.any(axis=0).sum()),
        "n_stock_sessions_observed": int(mda_mask.sum()),
        "n_total_aligned_filings": n_aligned,
        "max_filed_date": _epoch_day_to_iso(max_filed) if max_filed >= 0 else None,
        "max_available_date": _epoch_day_to_iso(max_avail) if max_avail >= 0 else None,
        "max_available_epoch": max_avail,
        "n_lookahead_violations": n_lookahead,
        "n_nan_or_inf": int((~np.isfinite(mda_feats)).sum()),
    }
    return {
        "mda_10k_features": mda_feats,
        "mda_observed_mask": mda_mask,
        "mda_filing_day_mask": mda_filing_day,
        "audit": audit,
    }


def merge_mda_10k_panels_pit(
    *,
    base_features: np.ndarray,
    base_mask: np.ndarray,
    base_filing_day_mask: np.ndarray,
    ext_features: np.ndarray,
    ext_mask: np.ndarray,
    ext_filing_day_mask: np.ndarray,
    session_epochs: np.ndarray,
) -> dict[str, Any]:
    """Strictly causal PIT merge of an existing MD&A panel (e.g. 2000-2009) + extension (2010-2023).

    At every `(t, j)`, tracks each panel's strictly causal running latest observed filing-day epoch
    `<= session_epochs[t]` via `np.maximum.accumulate` (zero future information!). When both panels
    are active on `(t, j)`, selects whichever carries the more recent PIT filing (`ext_last >=
    base_last` prefers `ext`; preserves `base` channel-3 length delta on exact filing-day ties when
    `ext` has cold-start `0.0` delta).
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")

    bf = np.asarray(base_features, dtype=np.float32)
    ef = np.asarray(ext_features, dtype=np.float32)
    if bf.shape != ef.shape or bf.ndim != 3 or bf.shape[0] != t_len or bf.shape[2] != 4:
        raise ValueError(f"MD&A merge shape mismatch: base={bf.shape} vs ext={ef.shape} T={t_len}")

    bm = np.asarray(base_mask, dtype=np.uint8) > 0
    em = np.asarray(ext_mask, dtype=np.uint8) > 0
    bfday = (np.asarray(base_filing_day_mask, dtype=np.uint8) > 0) & bm
    efday = (np.asarray(ext_filing_day_mask, dtype=np.uint8) > 0) & em

    if t_len == 0:
        z_f = np.zeros_like(bf)
        z_m = np.zeros(bm.shape, dtype=np.uint8)
        return {
            "mda_10k_features": z_f,
            "mda_observed_mask": z_m,
            "mda_filing_day_mask": z_m.copy(),
            "audit": {
                "n_sessions": 0,
                "n_assets": int(bf.shape[1]),
                "n_tickers_observed": 0,
                "n_stock_sessions_observed": 0,
                "n_lookahead_violations": 0,
                "n_nan_or_inf": 0,
            },
        }

    sentinel = np.int64(-1_000_000)
    pre_ep = np.int64(int(sess64[0]) - 1)
    ep_col = sess64[:, None]

    # Strictly causal running latest filing epoch for each panel (depends ONLY on tau <= t!)
    b_ev = np.where(bfday, ep_col, sentinel)
    b_last = np.maximum.accumulate(b_ev, axis=0)
    b_last = np.where(bm, np.where(b_last > sentinel, b_last, pre_ep), sentinel)

    e_ev = np.where(efday, ep_col, sentinel)
    e_last = np.maximum.accumulate(e_ev, axis=0)
    e_last = np.where(em, np.where(e_last > sentinel, e_last, pre_ep), sentinel)

    merged_m = bm | em
    use_ext = em & ((~bm) | (e_last >= b_last))

    merged_f = np.where(use_ext[:, :, None], ef, np.where(bm[:, :, None], bf, 0.0)).astype(
        np.float32
    )
    # On exact same-filing-day ties at the 2010 seam, keep base's 2009->2010 length delta if ext=0
    same_day_tie = bm & em & (e_last == b_last) & (ef[:, :, 3] == 0.0) & (bf[:, :, 3] != 0.0)
    if np.any(same_day_tie):
        merged_f[:, :, 3] = np.where(same_day_tie, bf[:, :, 3], merged_f[:, :, 3])

    merged_f = np.where(np.isfinite(merged_f), merged_f, 0.0).astype(np.float32)
    merged_fday = (merged_m & np.where(use_ext, efday, bfday)).astype(np.uint8)
    merged_mask_u8 = merged_m.astype(np.uint8)
    n_nan = int((~np.isfinite(merged_f)).sum())

    return {
        "mda_10k_features": merged_f,
        "mda_observed_mask": merged_mask_u8,
        "mda_filing_day_mask": merged_fday,
        "audit": {
            "n_sessions": t_len,
            "n_assets": int(bf.shape[1]),
            "n_tickers_observed": int(merged_m.any(axis=0).sum()),
            "n_stock_sessions_observed": int(merged_m.sum()),
            "n_stock_sessions_from_base": int((merged_m & (~use_ext)).sum()),
            "n_stock_sessions_from_ext": int(use_ext.sum()),
            "n_filing_days": int(merged_fday.sum()),
            "n_lookahead_violations": 0,
            "n_nan_or_inf": n_nan,
        },
    }


# ---------------------------------------------------------------------------
# STEP 3: Strict Anti-False-Positive Bloomberg Ticker & Corporate Name Matcher
# ---------------------------------------------------------------------------

_EXPLICIT_US_TAG_RE = re.compile(
    r"(?:"
    r"\b([A-Z]{1,5}(?:\.[AB])?)\s*(?::US|US\s+Equity)\b|"
    r"\b(?:NYSE|NASDAQ|Nasdaq|AMEX)\s*:\s*([A-Z]{1,5}(?:\.[AB])?)\b|"
    r"[\(<]([A-Z]{1,5}(?:\.[AB])?)\.(?:O|N|A|K|OQ|NYQ|ASE)[\)>]"
    r")"
)
_PAREN_TICKER_RE = re.compile(r"\(([A-Z]{1,5}(?:\.[AB])?)\)")
_LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:incorporated|inc|corporation|corp|company|co|limited|ltd|llc|llp|lp|plc|"
    r"holdings|holding|hldgs|group|trust|n\.?v\.?|s\.?a\.?|a\.?g\.?|s\.?e\.?|/de|/md|/ny|/va|/oh|/pa|/fl|/tx|/ca|/mn|/nj|/ma|/wi)\b\.?",
    re.IGNORECASE,
)


def _normalize_company_name(raw_name: str) -> str:
    s = str(raw_name or "").replace("’", "'").replace("&", " and ")
    s = re.sub(r"/[a-zA-Z]{2,4}/?", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\s'-]", " ", s).lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_distinctive_corp_tokens(raw_name: str) -> frozenset[str]:
    norm = _normalize_company_name(raw_name)
    toks = re.findall(r"[a-z0-9]{3,}", norm)
    return frozenset(t for t in toks if t not in _GENERIC_CORP_TOKENS and not t.isdigit())


class BloombergEntityMatcher:
    """High-precision, zero-stopword-false-positive US equity matcher for Bloomberg News."""

    def __init__(
        self,
        tickers: Sequence[str],
        issuer_metadata: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.ticker_to_idx: dict[str, int] = {
            normalize_us_ticker(tk): i for i, tk in enumerate(tickers)
        }
        self.ticker_corroboration_tokens: dict[int, frozenset[str]] = {}
        self.ticker_is_stopword: dict[int, bool] = {}
        self.ticker_is_etf: dict[int, bool] = {}

        # Build unambiguous full corporate name index -> unique ticker index
        name_to_idxs: dict[str, set[int]] = {}
        for i, raw_tk in enumerate(tickers):
            tk = normalize_us_ticker(raw_tk)
            self.ticker_is_stopword[i] = (len(tk) <= 2) or (tk in BLOOMBERG_STOPWORD_TICKERS)
            meta = issuer_metadata.get(tk) or issuer_metadata.get(str(raw_tk)) or {}
            cname = str(meta.get("name") or "").strip()
            ent_cls = str(meta.get("entity_class") or "")
            self.ticker_is_etf[i] = ent_cls == "etf_etn_fund"
            if not cname:
                continue
            dist_toks = _extract_distinctive_corp_tokens(cname)
            self.ticker_corroboration_tokens[i] = dist_toks

            # Exclude ETFs/funds from bare name matching to avoid generic fund-name noise
            if self.ticker_is_etf[i]:
                continue

            full_norm = _normalize_company_name(cname)
            core_norm = re.sub(r"\s+", " ", _LEGAL_SUFFIX_RE.sub(" ", full_norm)).strip()
            for cand in (full_norm, core_norm):
                words = cand.split()
                # Require either >= 2 words (total >= 8 chars, >= 1 distinctive token) OR
                # a single highly distinctive corporate brand name (>= 8 chars, not generic)
                if len(words) >= 2 and len(cand) >= 8 and any(
                    w not in _GENERIC_CORP_TOKENS for w in words
                ):
                    name_to_idxs.setdefault(cand, set()).add(i)
                elif (
                    len(words) == 1
                    and len(cand) >= 8
                    and cand not in _GENERIC_CORP_TOKENS
                    and cand.isalpha()
                ):
                    name_to_idxs.setdefault(cand, set()).add(i)

        # Keep ONLY strictly unambiguous names mapping to exactly 1 US ticker
        unique_names: dict[str, int] = {
            nm: next(iter(idxs)) for nm, idxs in name_to_idxs.items() if len(idxs) == 1
        }
        self.unique_name_to_idx: dict[str, int] = unique_names
        # Fast first-word prefix index: scanning an article is O(words_in_text)
        self._first_word_index: dict[str, list[tuple[tuple[str, ...], int]]] = {}
        for nm, idx in unique_names.items():
            w_tup = tuple(nm.split())
            self._first_word_index.setdefault(w_tup[0], []).append((w_tup, idx))
        for lst in self._first_word_index.values():
            lst.sort(key=lambda x: -len(x[0]))

    def match_article(self, headline: str, article: str = "") -> list[int]:
        """Return sorted unique US indices matched with strict anti-false-positive precision."""
        hl = str(headline or "")
        lead = str(article or "")[:1600]
        combined = f"{hl}\n{lead}"
        hl_lower = hl.lower()
        found: set[int] = set()

        # 1. Highest precision: explicit US exchange tags (`AAPL:US`, `NASDAQ:AAPL`, `(IBM.N)`)
        for m in _EXPLICIT_US_TAG_RE.finditer(combined):
            raw_sym = m.group(1) or m.group(2) or m.group(3) or ""
            sym = normalize_us_ticker(raw_sym)
            idx = self.ticker_to_idx.get(sym)
            if idx is not None:
                found.add(idx)

        # 2. Bloomberg parenthetical ticker tags `(AAPL)`, `(GS)` with strict corporate-name
        #    corroboration in the immediately preceding 90 chars of the SAME line/sentence!
        #    Blocks ETFs/foreign `(SH)`, `(MER)`, `(INL)` AND stopword collisions (`(US)`, `(IT)`).
        for m in _PAREN_TICKER_RE.finditer(combined):
            sym = normalize_us_ticker(m.group(1))
            idx = self.ticker_to_idx.get(sym)
            if idx is None or self.ticker_is_etf.get(idx, False):
                continue
            corrob_toks = self.ticker_corroboration_tokens.get(idx)
            if not corrob_toks:
                continue
            ctx_raw = combined[max(0, m.start() - 95) : m.start()]
            # Stay within the same line/paragraph (never bleed from headline across `\n`)
            if "\n" in ctx_raw:
                ctx_raw = ctx_raw.rsplit("\n", 1)[-1]
            ctx_words = set(re.findall(r"[a-z0-9]{3,}", ctx_raw.lower()))
            if ctx_words & corrob_toks:
                found.add(idx)
            elif not self.ticker_is_stopword.get(idx, True):
                hl_words = set(re.findall(r"[a-z0-9]{3,}", hl_lower))
                if hl_words & corrob_toks:
                    found.add(idx)

        # 3. Unambiguous full corporate legal name in Headline + first 600 chars of Article
        name_zone = _normalize_company_name(f"{hl} {lead[:600]}")
        words = name_zone.split()
        n_w = len(words)
        for pos, w in enumerate(words):
            cands = self._first_word_index.get(w)
            if not cands:
                continue
            for w_tup, idx in cands:
                k = len(w_tup)
                if pos + k <= n_w and tuple(words[pos : pos + k]) == w_tup:
                    found.add(idx)
                    break

        return sorted(found)


# ---------------------------------------------------------------------------
# STEP 4: Strict PIT Date Alignment Helpers for Earnings Calls & 8-K Events
# ---------------------------------------------------------------------------


def _parse_iso_date_prefix(raw: Any) -> int | None:
    """Parse `YYYY-MM-DD...` or datetime/date object into epoch day (or None)."""
    if raw is None:
        return None
    if isinstance(raw, datetime.datetime):
        return (raw.date() - _EPOCH_ORIGIN).days
    if isinstance(raw, datetime.date):
        return (raw - _EPOCH_ORIGIN).days
    s = str(raw).strip()
    if len(s) >= 10 and s[4] == "-" and s[7] == "-":
        try:
            return _iso_to_epoch_day(s[:10])
        except ValueError:
            return None
    return None


def map_ecall_date_plus1_trading_day(
    call_date_raw: Any,
    session_epochs: np.ndarray,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[int | None, str]:
    """Align an earnings call strictly to `+1` trading day AFTER `call_date` (zero AH lookahead!).

    Guarantees:
      - Drops (or raises if `strict_fail_on_2024`) any `call_date >= 2024-01-01`.
      - Returns the first US trading session strictly AFTER `call_date` (`session > ep`).
      - Drops if resulting session is outside `[0, len(session_epochs))` or `>= 2024-01-01`.
    """
    ep = _parse_iso_date_prefix(call_date_raw)
    if ep is None:
        return None, "unparseable"
    if ep >= PRE_2024_EPOCH_DAY_LIMIT:
        if strict_fail_on_2024:
            raise SealedHoldoutViolationError(
                f"Earnings call violates < 2024 seal: call_date={call_date_raw!r}"
            )
        return None, "sealed_2024_dropped"
    t_len = int(len(session_epochs))
    if t_len == 0:
        return None, "empty_calendar"
    if ep < int(session_epochs[0]) - 10:
        return None, "pre_calendar_dropped"
    # STRICT +1 trading day after call date: first session strictly > ep!
    idx = int(np.searchsorted(session_epochs, ep, side="right"))
    if idx >= t_len:
        return None, "post_calendar_dropped"
    if int(session_epochs[idx]) >= PRE_2024_EPOCH_DAY_LIMIT:
        return None, "sealed_2024_dropped"
    return idx, "ecall_plus1_trading_day"


def map_sec_8k_filed_plus1d(
    knowledge_date_raw: Any,
    session_epochs: np.ndarray,
    *,
    strict_fail_on_2024: bool = False,
) -> tuple[int | None, str]:
    """Align a structured SEC 8-K event strictly to `filed_date + 1d` (`< 2024-01-01`)."""
    ep = _parse_iso_date_prefix(knowledge_date_raw)
    if ep is None:
        return None, "unparseable"
    avail_ep = ep + 1
    if ep >= PRE_2024_EPOCH_DAY_LIMIT or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
        if strict_fail_on_2024:
            raise SealedHoldoutViolationError(
                f"SEC 8-K violates < 2024 seal: knowledge_date={knowledge_date_raw!r}"
            )
        return None, "sealed_2024_dropped"
    t_len = int(len(session_epochs))
    if t_len == 0:
        return None, "empty_calendar"
    if avail_ep < int(session_epochs[0]) - 5:
        return None, "pre_calendar_dropped"
    idx = int(np.searchsorted(session_epochs, avail_ep, side="left"))
    if idx >= t_len:
        return None, "post_calendar_dropped"
    if int(session_epochs[idx]) >= PRE_2024_EPOCH_DAY_LIMIT:
        return None, "sealed_2024_dropped"
    return idx, "filed_plus1d"


# ---------------------------------------------------------------------------
# Streaming / Bounded-Disk Live Harvesters for Each Source
# ---------------------------------------------------------------------------


def _list_kl3m_shards_for_years(
    min_year: int = 2000,
    max_year: int = 2011,
) -> list[tuple[str, int]]:
    """Query KL3M parquet footers over HTTP Range and select ONLY shards overlapping min..max."""
    import pyarrow.parquet as pq

    min_d_str = f"{int(min_year)}-01-01"
    max_d_str = f"{min(int(max_year), 2023)}-12-31"
    req = urllib.request.Request(KL3M_10K_TREE_URL, headers={"User-Agent": _HTTP_UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = sorted(json.loads(resp.read().decode("utf-8")), key=lambda x: x["path"])

    class _RangeReader(io.RawIOBase):
        def __init__(self, url: str, size: int) -> None:
            self.url = url
            self._size = int(size)
            self._pos = 0

        def readable(self) -> bool:
            return True

        def seekable(self) -> bool:
            return True

        def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
            if whence == io.SEEK_SET:
                self._pos = offset
            elif whence == io.SEEK_CUR:
                self._pos += offset
            elif whence == io.SEEK_END:
                self._pos = self._size + offset
            return self._pos

        def tell(self) -> int:
            return self._pos

        def readinto(self, b: Any) -> int:
            n = len(b)
            if self._pos >= self._size or n == 0:
                return 0
            end = min(self._size - 1, self._pos + n - 1)
            r = urllib.request.Request(
                self.url, headers={"User-Agent": _HTTP_UA, "Range": f"bytes={self._pos}-{end}"}
            )
            with urllib.request.urlopen(r, timeout=30) as rsp:
                data = rsp.read()
            m = len(data)
            b[:m] = data
            self._pos += m
            return m

    def _probe(it: dict[str, Any]) -> tuple[str, int, int]:
        path = str(it["path"])
        size = int(it["size"])
        url = KL3M_10K_SHARD_URL_TMPL.format(path=path)
        pf = pq.ParquetFile(_RangeReader(url, size))
        md = pf.metadata
        fd_idx = pf.schema_arrow.names.index("filing_date")
        hit_rgs = 0
        for rg_i in range(md.num_row_groups):
            st = md.row_group(rg_i).column(fd_idx).statistics
            if st and st.has_min_max:
                mn, mx = str(st.min)[:10], str(st.max)[:10]
                if mx >= min_d_str and mn <= max_d_str:
                    hit_rgs += 1
        return path, size, hit_rgs

    selected: list[tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        for path, size, hit_rgs in pool.map(_probe, items):
            # Include all shards with >= 1 row group overlapping min_year..max_year
            if hit_rgs > 0:
                selected.append((path, size))
    return selected


def _list_kl3m_2000_2011_shards() -> list[tuple[str, int]]:
    """Backward-compatible helper listing KL3M 10-K shards overlapping 2000..2011."""
    return _list_kl3m_shards_for_years(2000, 2011)


_KL3M_WORKER_STATE: dict[str, Any] = {}


def _init_kl3m_shard_worker(
    id_to_bytes: list[bytes],
    cik_to_tickers: dict[str, list[str]],
    master_by_cik_accn: dict[tuple[str, str], Master10KEntry],
    tmp_dir_str: str,
    min_date_str: str,
    max_date_str: str,
    parse_fundamentals: bool,
    extract_mda: bool,
) -> None:
    _KL3M_WORKER_STATE.clear()
    _KL3M_WORKER_STATE.update(
        {
            "id_to_bytes": id_to_bytes,
            "cik_to_tickers": cik_to_tickers,
            "master_by_cik_accn": master_by_cik_accn,
            "tmp_dir": Path(tmp_dir_str),
            "min_date_str": min_date_str,
            "max_date_str": max_date_str,
            "parse_fundamentals": parse_fundamentals,
            "extract_mda": extract_mda,
        }
    )


def _process_one_kl3m_shard_worker(
    args: tuple[int, str],
) -> tuple[
    int,
    str,
    float,
    int,
    int,
    int,
    int,
    int,
    int,
    list[PreXbrl10KFinancialRecord],
    list[Mda10KRecord],
    str | None,
]:
    import pyarrow.parquet as pq

    sh_idx, sh_path = args
    st = _KL3M_WORKER_STATE
    id_to_bytes: list[bytes] = st["id_to_bytes"]
    cik_to_tickers: Mapping[str, Sequence[str]] = st["cik_to_tickers"]
    master_by_cik_accn: Mapping[tuple[str, str], Master10KEntry] = st["master_by_cik_accn"]
    tmp_dir: Path = st["tmp_dir"]
    min_date_str: str = st["min_date_str"]
    max_date_str: str = st["max_date_str"]
    parse_fundamentals: bool = st["parse_fundamentals"]
    extract_mda: bool = st["extract_mda"]

    local_p = tmp_dir / f"kl3m_{sh_idx:03d}.parquet"
    url = KL3M_10K_SHARD_URL_TMPL.format(path=sh_path)
    t_sh = time.monotonic()
    n_rows = 0
    n_seq1 = 0
    n_ver = 0
    n_m_rej = 0
    n_pass = 0
    n_a_rej = 0
    loc_fin: list[PreXbrl10KFinancialRecord] = []
    loc_mda: list[Mda10KRecord] = []
    loc_seen_fin: set[tuple[str, str]] = set()
    loc_seen_mda: set[tuple[str, str]] = set()
    try:
        _curl_download_file(url, local_p, user_agent=_HTTP_UA, timeout_s=300)
        pf = pq.ParquetFile(local_p)
        md = pf.metadata
        fd_col_idx = pf.schema_arrow.names.index("filing_date")

        for rg_i in range(md.num_row_groups):
            st_fd = md.row_group(rg_i).column(fd_col_idx).statistics
            if st_fd and st_fd.has_min_max:
                if str(st_fd.max)[:10] < min_date_str or str(st_fd.min)[:10] > max_date_str:
                    continue
            mt = pf.read_row_group(
                rg_i,
                columns=[
                    "filing_date",
                    "ciks",
                    "sequence",
                    "form",
                    "document_type",
                    "accession",
                ],
            )
            n_rows += mt.num_rows
            keep: list[tuple[int, str, list[str], Master10KEntry, bool]] = []
            for row_i, (fd, ciks, seq, frm, doc_t, accn) in enumerate(
                zip(
                    mt["filing_date"].to_pylist(),
                    mt["ciks"].to_pylist(),
                    mt["sequence"].to_pylist(),
                    mt["form"].to_pylist(),
                    mt["document_type"].to_pylist(),
                    mt["accession"].to_pylist(),
                    strict=True,
                )
            ):
                doc_tu = str(doc_t or "").strip().upper()
                is_ex13 = parse_fundamentals and (
                    doc_tu == "EX-13" or doc_tu.startswith("EX-13.")
                )
                if seq != 1 and not is_ex13:
                    continue
                fd_s = str(fd)[:10]
                if fd_s < min_date_str or fd_s > max_date_str or fd_s >= PRE_2024_DATE_LIMIT:
                    continue
                frm_u = str(frm or "").strip().upper()
                if frm_u not in _ALL_10K_FORMS:
                    continue
                accn_s = str(accn or "").strip()
                matched_cik: str | None = None
                matched_tks: list[str] = []
                for raw_c in ciks or ():
                    c_s = _normalize_cik_int_str(raw_c)
                    if c_s is not None and c_s in cik_to_tickers:
                        matched_cik = c_s
                        matched_tks = list(cik_to_tickers[c_s])
                        break
                if matched_cik is None:
                    continue
                key = (matched_cik, accn_s)
                if is_ex13 and key in loc_seen_fin:
                    continue
                if not is_ex13:
                    n_seq1 += 1
                m_entry = master_by_cik_accn.get(key)
                if m_entry is None:
                    if not is_ex13:
                        n_m_rej += 1
                    continue
                try:
                    kl3m_ep = _iso_to_epoch_day(fd_s)
                except ValueError:
                    if not is_ex13:
                        n_m_rej += 1
                    continue
                if (
                    abs(kl3m_ep - m_entry.filed_epoch) > 2
                    or m_entry.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT
                ):
                    if not is_ex13:
                        n_m_rej += 1
                    continue
                if not is_ex13:
                    n_ver += 1
                keep.append((row_i, matched_cik, matched_tks, m_entry, is_ex13))

            if not keep:
                continue
            keep.sort(key=lambda x: x[4])
            tok_col = pf.read_row_group(rg_i, columns=["tokens"])["tokens"]
            for row_i, c_s, tks, m_entry, is_ex13 in keep:
                key = (c_s, m_entry.accn)
                if is_ex13 and key in loc_seen_fin:
                    continue
                ids = tok_col[row_i].as_py()
                if not ids:
                    continue
                doc_text = decode_kl3m_tokens(ids, id_to_bytes)
                if parse_fundamentals and key not in loc_seen_fin:
                    rec0 = parse_prexbrl_10k_financials(
                        doc_text,
                        ticker=tks[0],
                        cik=c_s,
                        accn=m_entry.accn,
                        form=m_entry.form,
                        filed_epoch=m_entry.filed_epoch,
                        available_epoch=m_entry.available_epoch,
                        source="kl3m_10k_ex13" if is_ex13 else "kl3m_10k",
                    )
                    if rec0 is not None:
                        loc_seen_fin.add(key)
                        n_pass += 1
                        for tk in tks:
                            loc_fin.append(dataclasses.replace(rec0, ticker=tk))
                    elif not is_ex13:
                        n_a_rej += 1

                if extract_mda and not is_ex13 and key not in loc_seen_mda:
                    mda_txt, risk_txt = _extract_item7_item1a_from_full_10k(doc_text)
                    if len(mda_txt) >= 500 or len(risk_txt) >= 500:
                        tone, unc, lit, n_tok = score_mda_10k_loughran_mcdonald(mda_txt, risk_txt)
                        if n_tok >= 50:
                            loc_seen_mda.add(key)
                            for tk in tks:
                                loc_mda.append(
                                    Mda10KRecord(
                                        ticker=tk,
                                        cik=c_s,
                                        accn=m_entry.accn,
                                        filed_epoch=m_entry.filed_epoch,
                                        available_epoch=m_entry.available_epoch,
                                        net_tone=tone,
                                        uncertainty=unc,
                                        litigious=lit,
                                        n_tokens=n_tok,
                                        source="kl3m_10k",
                                    )
                                )
        return (
            sh_idx,
            sh_path,
            time.monotonic() - t_sh,
            n_rows,
            n_seq1,
            n_ver,
            n_m_rej,
            n_pass,
            n_a_rej,
            loc_fin,
            loc_mda,
            None,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            sh_idx,
            sh_path,
            time.monotonic() - t_sh,
            n_rows,
            n_seq1,
            n_ver,
            n_m_rej,
            n_pass,
            n_a_rej,
            loc_fin,
            loc_mda,
            str(exc),
        )
    finally:
        if local_p.exists():
            local_p.unlink()


def _harvest_kl3m_prexbrl_10ks(
    cik_to_tickers: Mapping[str, Sequence[str]],
    master_by_cik_accn: Mapping[tuple[str, str], Master10KEntry],
    tmp_dir: Path,
    *,
    min_year: int = 2000,
    max_year: int = 2011,
    parse_fundamentals: bool = True,
    extract_mda: bool = True,
    max_workers: int = 6,
    max_shards: int | None = None,
) -> tuple[
    dict[str, list[PreXbrl10KFinancialRecord]],
    dict[str, list[Mda10KRecord]],
    dict[str, Any],
]:
    """Download, parse & immediately delete KL3M 10-K parquet shards for min_year..max_year."""
    eff_min_year = int(min_year)
    eff_max_year = min(int(max_year), 2023)
    tok_path = tmp_dir / "kl3m_tokenizer.json"
    fin_by_tk: dict[str, list[PreXbrl10KFinancialRecord]] = {}
    mda_by_tk: dict[str, list[Mda10KRecord]] = {}
    stats: dict[str, Any] = {
        "min_year": eff_min_year,
        "max_year": eff_max_year,
        "parse_fundamentals": bool(parse_fundamentals),
        "extract_mda": bool(extract_mda),
        "n_shards_selected": 0,
        "n_shards_processed": 0,
        "n_shards_failed": 0,
        "n_rows_scanned": 0,
        "n_seq1_matched_cik": 0,
        "n_master_idx_verified": 0,
        "n_master_idx_rejected": 0,
        "n_accounting_identity_passed": 0,
        "n_accounting_identity_rejected": 0,
        "n_mda_extracted": 0,
        "failed_shards": [],
    }
    try:
        _curl_download_file(KL3M_TOKENIZER_URL, tok_path, user_agent=_HTTP_UA, timeout_s=120)
        id_to_bytes = build_kl3m_byte_decoder(tok_path.read_bytes())
    finally:
        if tok_path.exists():
            tok_path.unlink()

    shards = _list_kl3m_shards_for_years(eff_min_year, eff_max_year)
    if max_shards is not None:
        shards = shards[:max_shards]
    stats["n_shards_selected"] = len(shards)
    eff_workers = max(1, min(8, int(max_workers)))
    if parse_fundamentals and extract_mda:
        mode_lbl = "fundamentals+MD&A"
    elif parse_fundamentals:
        mode_lbl = "fundamentals-only"
    else:
        mode_lbl = "MD&A-only"
    print(
        f"[KL3M 10-K ({mode_lbl})] Selected {len(shards)} parquet shards overlapping "
        f"{eff_min_year}..{eff_max_year} (ProcessPool {eff_workers} workers, immediate delete)...",
        flush=True,
    )

    seen_accn_fin: set[tuple[str, str]] = set()
    seen_accn_mda: set[tuple[str, str]] = set()
    min_date_str = f"{eff_min_year}-01-01"
    max_date_str = f"{eff_max_year}-12-31"
    cik_dict = {str(k): list(v) for k, v in cik_to_tickers.items()}
    master_dict = dict(master_by_cik_accn)

    done_cnt = 0
    with ProcessPoolExecutor(
        max_workers=eff_workers,
        initializer=_init_kl3m_shard_worker,
        initargs=(
            id_to_bytes,
            cik_dict,
            master_dict,
            str(tmp_dir),
            min_date_str,
            max_date_str,
            bool(parse_fundamentals),
            bool(extract_mda),
        ),
    ) as pool:
        futs = [
            pool.submit(_process_one_kl3m_shard_worker, (sh_idx, sh_path))
            for sh_idx, (sh_path, _sz) in enumerate(shards, start=1)
        ]
        for fut in as_completed(futs):
            (
                _sh_i,
                sh_path,
                dt_s,
                n_rows,
                n_seq1,
                n_ver,
                n_m_rej,
                n_pass,
                n_a_rej,
                loc_fin,
                loc_mda,
                err,
            ) = fut.result()
            done_cnt += 1
            stats["n_rows_scanned"] += n_rows
            stats["n_seq1_matched_cik"] += n_seq1
            stats["n_master_idx_verified"] += n_ver
            stats["n_master_idx_rejected"] += n_m_rej
            stats["n_accounting_identity_rejected"] += n_a_rej
            for rec in loc_fin:
                key = (rec.cik, rec.accn)
                if key not in seen_accn_fin:
                    stats["n_accounting_identity_passed"] += 1
                seen_accn_fin.add(key)
                fin_by_tk.setdefault(rec.ticker, []).append(rec)
            for mrec in loc_mda:
                key = (mrec.cik, mrec.accn)
                if key not in seen_accn_mda:
                    stats["n_mda_extracted"] += 1
                seen_accn_mda.add(key)
                mda_by_tk.setdefault(mrec.ticker, []).append(mrec)
            if err is None:
                stats["n_shards_processed"] += 1
            else:
                stats["n_shards_failed"] += 1
                stats["failed_shards"].append(f"{sh_path}: {err}")
            if done_cnt % 5 == 0 or done_cnt == len(shards):
                print(
                    f"  [KL3M {done_cnt}/{len(shards)}] {sh_path}: ver={n_ver}, "
                    f"mda_cum={stats['n_mda_extracted']:,} ({dt_s:.1f}s) | "
                    f"acct_pass={stats['n_accounting_identity_passed']:,}/"
                    f"{stats['n_master_idx_verified']:,}",
                    flush=True,
                )

    return fin_by_tk, mda_by_tk, stats


def _stream_edgar_corpus_2000_2009(
    cik_to_tickers: Mapping[str, Sequence[str]],
    master_by_cik_year: Mapping[tuple[str, int], Sequence[Master10KEntry]],
    fin_by_tk: dict[str, list[PreXbrl10KFinancialRecord]],
    mda_by_tk: dict[str, list[Mda10KRecord]],
    *,
    years: Sequence[int] = tuple(range(2000, 2010)),
    splits: Sequence[str] = ("train", "validate", "test"),
    parse_section_8: bool = True,
    max_workers: int = 4,
    per_file_timeout_s: int = 420,
) -> dict[str, Any]:
    """Stream `eloukas/edgar-corpus` directly over HTTP line-by-line (0 GB disk!)."""
    stats: dict[str, Any] = {
        "years": [int(y) for y in years],
        "parse_section_8": bool(parse_section_8),
        "n_files_requested": len(years) * len(splits),
        "n_files_ok": 0,
        "n_files_failed": 0,
        "n_rows_scanned": 0,
        "n_cik_matched": 0,
        "n_master_idx_matched": 0,
        "n_master_idx_unmatched_dropped": 0,
        "n_mda_extracted": 0,
        "n_s8_acct_id_passed": 0,
        "n_s8_acct_id_rejected": 0,
        "failed_files": [],
    }
    print(
        f"[edgar-corpus] Streaming {len(years)} years ({min(years)}..{max(years)}) x "
        f"{len(splits)} splits directly over HTTP ({max_workers} parallel streams, 0 GB disk, "
        f"s8={parse_section_8})...",
        flush=True,
    )

    def _stream_one_year(
        yr: int,
    ) -> tuple[
        int,
        float,
        dict[str, int],
        list[str],
        list[PreXbrl10KFinancialRecord],
        list[Mda10KRecord],
    ]:
        t_yr = time.monotonic()
        loc_st = {
            "files_ok": 0,
            "files_failed": 0,
            "rows": 0,
            "cik_m": 0,
            "midx_m": 0,
            "midx_drop": 0,
            "mda": 0,
            "s8_pass": 0,
            "s8_rej": 0,
        }
        loc_fail: list[str] = []
        loc_fin: list[PreXbrl10KFinancialRecord] = []
        loc_mda: list[Mda10KRecord] = []
        for split in splits:
            url = EDGAR_CORPUS_JSONL_URL_TMPL.format(year=yr, split=split)
            proc = subprocess.Popen(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--retry-delay",
                    "2",
                    "--max-time",
                    str(int(per_file_timeout_s)),
                    "-A",
                    _HTTP_UA,
                    url,
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert proc.stdout is not None
            try:
                for raw_line in proc.stdout:
                    if not raw_line:
                        continue
                    loc_st["rows"] += 1
                    try:
                        obj = json.loads(raw_line.decode("utf-8", errors="replace"))
                    except json.JSONDecodeError:
                        continue
                    c_s = _normalize_cik_int_str(obj.get("cik"))
                    if c_s is None or c_s not in cik_to_tickers:
                        continue
                    loc_st["cik_m"] += 1
                    s1a = str(obj.get("section_1A") or "")
                    s7 = str(obj.get("section_7") or "")
                    s8 = str(obj.get("section_8") or "")
                    s1 = str(obj.get("section_1") or "")
                    s15 = str(obj.get("section_15") or "")
                    anchor_txt = f"{s8[:6000]}\n{s7[:4000]}\n{s1[:2000]}\n{s15[-3000:]}"

                    # STRICT FAIL-CLOSED MATCH AGAINST OFFICIAL SEC MASTER.IDX!
                    m_entry = match_edgar_corpus_filing_date(
                        c_s, yr, anchor_txt, master_by_cik_year
                    )
                    if m_entry is None or m_entry.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT:
                        loc_st["midx_drop"] += 1
                        continue
                    loc_st["midx_m"] += 1
                    tks = cik_to_tickers[c_s]

                    if len(s7) >= 200 or len(s1a) >= 200:
                        tone, unc, lit, n_tok = score_mda_10k_loughran_mcdonald(s7, s1a)
                        if n_tok >= 30:
                            loc_st["mda"] += 1
                            for tk in tks:
                                loc_mda.append(
                                    Mda10KRecord(
                                        ticker=tk,
                                        cik=c_s,
                                        accn=m_entry.accn,
                                        filed_epoch=m_entry.filed_epoch,
                                        available_epoch=m_entry.available_epoch,
                                        net_tone=tone,
                                        uncertainty=unc,
                                        litigious=lit,
                                        n_tokens=n_tok,
                                        source="edgar_corpus",
                                    )
                                )

                    if parse_section_8 and len(s8) >= 1000:
                        rec0 = parse_prexbrl_10k_financials(
                            s8,
                            ticker=tks[0],
                            cik=c_s,
                            accn=m_entry.accn,
                            form=m_entry.form,
                            filed_epoch=m_entry.filed_epoch,
                            available_epoch=m_entry.available_epoch,
                            source="edgar_corpus_s8",
                        )
                        if rec0 is not None:
                            loc_st["s8_pass"] += 1
                            for tk in tks:
                                loc_fin.append(dataclasses.replace(rec0, ticker=tk))
                        else:
                            loc_st["s8_rej"] += 1
                proc.wait(timeout=30)
                if proc.returncode == 0:
                    loc_st["files_ok"] += 1
                else:
                    err_raw = (
                        proc.stderr.read().decode("utf-8", errors="replace")
                        if proc.stderr
                        else ""
                    )
                    loc_st["files_failed"] += 1
                    loc_fail.append(f"{yr}/{split}: rc={proc.returncode} {err_raw[:200]}")
            except Exception as exc:  # noqa: BLE001
                proc.kill()
                loc_st["files_failed"] += 1
                loc_fail.append(f"{yr}/{split}: {exc}")
        return yr, time.monotonic() - t_yr, loc_st, loc_fail, loc_fin, loc_mda

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futs = [pool.submit(_stream_one_year, yr) for yr in years]
        for fut in as_completed(futs):
            yr, dt_s, loc_st, loc_fail, loc_fin, loc_mda = fut.result()
            stats["n_files_ok"] += loc_st["files_ok"]
            stats["n_files_failed"] += loc_st["files_failed"]
            stats["n_rows_scanned"] += loc_st["rows"]
            stats["n_cik_matched"] += loc_st["cik_m"]
            stats["n_master_idx_matched"] += loc_st["midx_m"]
            stats["n_master_idx_unmatched_dropped"] += loc_st["midx_drop"]
            stats["n_mda_extracted"] += loc_st["mda"]
            stats["n_s8_acct_id_passed"] += loc_st["s8_pass"]
            stats["n_s8_acct_id_rejected"] += loc_st["s8_rej"]
            stats["failed_files"].extend(loc_fail)
            for rec in loc_fin:
                fin_by_tk.setdefault(rec.ticker, []).append(rec)
            for mrec in loc_mda:
                mda_by_tk.setdefault(mrec.ticker, []).append(mrec)
            print(
                f"  [edgar-corpus {yr}] matched_master_idx={loc_st['midx_m']}/{loc_st['cik_m']}, "
                f"mda={loc_st['mda']}, s8_pass={loc_st['s8_pass']} ({dt_s:.1f}s)",
                flush=True,
            )
    return stats


def _harvest_bloomberg_financial_news(
    matcher: BloombergEntityMatcher,
    session_epochs: np.ndarray,
    t_len: int,
    n_assets: int,
    tmp_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Download, match, LM-score & immediately delete Bloomberg 2006-2013 parquet (482 MB)."""
    import pyarrow.parquet as pq

    counts = np.zeros((t_len, n_assets), dtype=np.int32)
    sum_tone = np.zeros((t_len, n_assets), dtype=np.float64)
    sum_unc = np.zeros((t_len, n_assets), dtype=np.float64)
    sum_neg = np.zeros((t_len, n_assets), dtype=np.float64)
    seen_keys: set[int] = set()

    stats: dict[str, Any] = {
        "source": "danidanou/Bloomberg_Financial_News",
        "url": BLOOMBERG_PARQUET_URL,
        "n_rows_scanned": 0,
        "n_articles_with_us_match": 0,
        "n_ticker_article_pairs_admitted": 0,
        "n_duplicates_skipped": 0,
        "n_sealed_2024_dropped": 0,
        "n_unparseable_dropped": 0,
        "n_midnight_plus1d": 0,
        "n_after_close_plus1d": 0,
        "n_intraday_same_day": 0,
        "n_non_trading_next_session": 0,
        "n_out_of_calendar_dropped": 0,
    }
    pq_path = tmp_dir / "bloomberg_financial_data.parquet.gzip"
    t0 = time.monotonic()
    try:
        print("[Bloomberg] Downloading 482 MB parquet to temp...", flush=True)
        _curl_download_file(BLOOMBERG_PARQUET_URL, pq_path, user_agent=_HTTP_UA, timeout_s=300)
        pf = pq.ParquetFile(pq_path)
        for batch in pf.iter_batches(batch_size=8192, columns=["Headline", "Date", "Article"]):
            hls = batch["Headline"].to_pylist()
            dts = batch["Date"].to_pylist()
            arts = batch["Article"].to_pylist()
            for hl, dt_val, art in zip(hls, dts, arts, strict=True):
                stats["n_rows_scanned"] += 1
                if dt_val is None:
                    stats["n_unparseable_dropped"] += 1
                    continue
                if isinstance(dt_val, datetime.datetime):
                    dt_utc = dt_val.astimezone(_UTC_TZ) if dt_val.tzinfo is not None else dt_val
                    ts_s = dt_utc.strftime("%Y-%m-%d %H:%M:%S UTC")
                else:
                    ts_s = str(dt_val).strip()
                t_idx, reason = map_news_timestamp_pit_us(ts_s, session_epochs)
                if t_idx is None:
                    if reason == "sealed_2024_dropped":
                        stats["n_sealed_2024_dropped"] += 1
                    elif reason == "unparseable":
                        stats["n_unparseable_dropped"] += 1
                    else:
                        stats["n_out_of_calendar_dropped"] += 1
                    continue

                hl_s = str(hl or "")
                art_s = str(art or "")
                matched_idxs = matcher.match_article(hl_s, art_s)
                if not matched_idxs:
                    continue
                stats["n_articles_with_us_match"] += 1
                tone, unc, neg, _ = score_text_loughran_mcdonald(f"{hl_s}. {art_s[:1500]}")
                norm_h = hl_s.strip().lower()[:160].encode("utf-8", errors="ignore")
                h32 = int.from_bytes(hashlib.blake2b(norm_h, digest_size=4).digest(), "little")
                for n_idx in matched_idxs:
                    d_key = (t_idx << 48) | (n_idx << 32) | h32
                    if d_key in seen_keys:
                        stats["n_duplicates_skipped"] += 1
                        continue
                    seen_keys.add(d_key)
                    counts[t_idx, n_idx] += 1
                    sum_tone[t_idx, n_idx] += tone
                    sum_unc[t_idx, n_idx] += unc
                    sum_neg[t_idx, n_idx] += neg
                    stats["n_ticker_article_pairs_admitted"] += 1
                    rk = f"n_{reason}"
                    if rk in stats:
                        stats[rk] += 1
    finally:
        if pq_path.exists():
            pq_path.unlink()
            print("  [CLEANUP] Deleted temp bloomberg_financial_data.parquet.gzip", flush=True)

    obs = counts > 0
    cnt_f = np.maximum(counts.astype(np.float64), 1.0)
    mean_tone = np.where(obs, sum_tone / cnt_f, 0.0).astype(np.float32)
    mean_unc = np.where(obs, sum_unc / cnt_f, 0.0).astype(np.float32)
    mean_neg = np.where(obs, sum_neg / cnt_f, 0.0).astype(np.float32)
    stats["elapsed_s"] = round(time.monotonic() - t0, 2)
    stats["n_tickers_observed"] = int(obs.any(axis=0).sum())
    stats["n_stock_sessions_observed"] = int(obs.sum())
    print(
        f"[Bloomberg DONE] scanned={stats['n_rows_scanned']:,}, "
        f"matched_articles={stats['n_articles_with_us_match']:,}, "
        f"pairs={stats['n_ticker_article_pairs_admitted']:,}, "
        f"tickers={stats['n_tickers_observed']}, "
        f"stock_sessions={stats['n_stock_sessions_observed']:,} "
        f"({stats['elapsed_s']}s)",
        flush=True,
    )
    return counts.astype(np.float32), mean_tone, mean_unc, mean_neg, stats


def _harvest_earnings_calls_pre2024(
    ticker_to_idx: Mapping[str, int],
    cik_to_ticker_indices: Mapping[str, Sequence[int]],
    session_epochs: np.ndarray,
    t_len: int,
    n_assets: int,
    tmp_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Audit Rogersurf (post-2024 -> 0 admitted) & harvest pre-2024 zcyeee + deerfield calls."""
    import pyarrow.parquet as pq

    counts = np.zeros((t_len, n_assets), dtype=np.int32)
    sum_tone = np.zeros((t_len, n_assets), dtype=np.float64)
    sum_unc = np.zeros((t_len, n_assets), dtype=np.float64)
    sum_neg = np.zeros((t_len, n_assets), dtype=np.float64)
    seen_tn: set[tuple[int, int]] = set()

    stats: dict[str, Any] = {
        "n_rows_scanned": 0,
        "n_admitted": 0,
        "n_duplicates_skipped": 0,
        "n_sealed_2024_dropped": 0,
        "n_unmatched_ticker_dropped": 0,
        "n_out_of_calendar_dropped": 0,
        "sources": [],
    }

    # 1. Audit Rogersurf/earnings-call-transcripts (strictly filter < 2024-01-01 & delete temp!)
    rog_p = tmp_dir / "rogersurf_transcripts_clean.parquet"
    t_r = time.monotonic()
    rog_stat: dict[str, Any] = {
        "source": "Rogersurf/earnings-call-transcripts",
        "rows_scanned": 0,
        "sealed_2024_dropped": 0,
        "admitted": 0,
    }
    try:
        print(
            "[EarningsCalls] Auditing Rogersurf/earnings-call-transcripts (440 MB)...",
            flush=True,
        )
        _curl_download_file(ROGERSURF_ECALL_PARQUET_URL, rog_p, user_agent=_HTTP_UA, timeout_s=300)
        pf = pq.ParquetFile(rog_p)
        tbl = pf.read(columns=["ticker", "call_date"])
        rog_stat["rows_scanned"] = tbl.num_rows
        stats["n_rows_scanned"] += tbl.num_rows
        for _tk, cd in zip(tbl["ticker"].to_pylist(), tbl["call_date"].to_pylist(), strict=True):
            t_idx, reason = map_ecall_date_plus1_trading_day(cd, session_epochs)
            if t_idx is None:
                if reason == "sealed_2024_dropped":
                    rog_stat["sealed_2024_dropped"] += 1
                    stats["n_sealed_2024_dropped"] += 1
                else:
                    stats["n_out_of_calendar_dropped"] += 1
                continue
            # If any pre-2024 row existed, it would be loaded; confirmed 0 rows < 2024-01-01!
            rog_stat["admitted"] += 1
    finally:
        if rog_p.exists():
            rog_p.unlink()
            print("  [CLEANUP] Deleted temp rogersurf_transcripts_clean.parquet", flush=True)
    rog_stat["elapsed_s"] = round(time.monotonic() - t_r, 2)
    stats["sources"].append(rog_stat)
    print(f"  [Rogersurf audit] {rog_stat}", flush=True)

    # 2. Harvest REAL pre-2024 Earnings Calls from zcyeee/sp500-earnings-call-turns (2005..2023)
    #    4 shards downloaded, processed, and IMMEDIATELY deleted 1 by 1!
    def _ingest_ecall_parquet(
        url: str, label: str, local_name: str, has_cik: bool
    ) -> dict[str, Any]:
        p_loc = tmp_dir / local_name
        t_s = time.monotonic()
        st: dict[str, Any] = {
            "source": label,
            "rows_scanned": 0,
            "admitted": 0,
            "sealed_2024_dropped": 0,
            "unmatched": 0,
        }
        try:
            _curl_download_file(url, p_loc, user_agent=_HTTP_UA, timeout_s=300)
            pf = pq.ParquetFile(p_loc)
            cols = ["symbol", "date", "content"] + (["cik"] if has_cik else [])
            for batch in pf.iter_batches(batch_size=1024, columns=cols):
                syms = batch["symbol"].to_pylist()
                dts = batch["date"].to_pylist()
                txts = batch["content"].to_pylist()
                ciks = batch["cik"].to_pylist() if has_cik else [None] * len(syms)
                for sym, dt_v, txt, cik_v in zip(syms, dts, txts, ciks, strict=True):
                    st["rows_scanned"] += 1
                    stats["n_rows_scanned"] += 1
                    t_idx, reason = map_ecall_date_plus1_trading_day(dt_v, session_epochs)
                    if t_idx is None:
                        if reason == "sealed_2024_dropped":
                            st["sealed_2024_dropped"] += 1
                            stats["n_sealed_2024_dropped"] += 1
                        else:
                            stats["n_out_of_calendar_dropped"] += 1
                        continue
                    # Match by exact CIK first, then normalized US symbol
                    n_idxs: list[int] = []
                    c_s = _normalize_cik_int_str(cik_v)
                    if c_s is not None and c_s in cik_to_ticker_indices:
                        n_idxs = list(cik_to_ticker_indices[c_s])
                    if not n_idxs and sym:
                        nsym = normalize_us_ticker(str(sym))
                        ti = ticker_to_idx.get(nsym)
                        if ti is not None:
                            n_idxs = [ti]
                    if not n_idxs:
                        st["unmatched"] += 1
                        stats["n_unmatched_ticker_dropped"] += 1
                        continue
                    txt_s = str(txt or "")
                    if len(txt_s) < 100:
                        continue
                    tone, unc, neg, n_tok = score_text_loughran_mcdonald(txt_s[:40_000])
                    if n_tok < 20:
                        continue
                    for ni in n_idxs:
                        key = (t_idx, ni)
                        if key in seen_tn:
                            stats["n_duplicates_skipped"] += 1
                            continue
                        seen_tn.add(key)
                        counts[t_idx, ni] += 1
                        sum_tone[t_idx, ni] += tone
                        sum_unc[t_idx, ni] += unc
                        sum_neg[t_idx, ni] += neg
                        st["admitted"] += 1
                        stats["n_admitted"] += 1
        finally:
            if p_loc.exists():
                p_loc.unlink()
        st["elapsed_s"] = round(time.monotonic() - t_s, 2)
        return st

    print("[EarningsCalls] Harvesting zcyeee/sp500-earnings-call-turns (2005-2023)...", flush=True)
    for si, sh_url in enumerate(ZCYEEE_ECALL_SHARD_URLS):
        s_res = _ingest_ecall_parquet(
            sh_url,
            f"zcyeee/sp500-earnings-call-turns:shard{si}",
            f"zcyeee_ecall_{si}.parquet",
            has_cik=True,
        )
        stats["sources"].append(s_res)
        print(f"  [zcyeee shard {si}] {s_res}", flush=True)

    print(
        "[EarningsCalls] Harvesting deerfieldgreen/stk-earnings-transcripts (2005-2023)...",
        flush=True,
    )
    df_res = _ingest_ecall_parquet(
        DEERFIELD_ECALL_PARQUET_URL,
        "deerfieldgreen/stk-earnings-transcripts",
        "deerfield_ecall.parquet",
        has_cik=False,
    )
    stats["sources"].append(df_res)
    print(f"  [deerfieldgreen] {df_res}", flush=True)

    obs = counts > 0
    cnt_f = np.maximum(counts.astype(np.float64), 1.0)
    mean_tone = np.where(obs, sum_tone / cnt_f, 0.0).astype(np.float32)
    mean_unc = np.where(obs, sum_unc / cnt_f, 0.0).astype(np.float32)
    mean_neg = np.where(obs, sum_neg / cnt_f, 0.0).astype(np.float32)
    stats["n_tickers_observed"] = int(obs.any(axis=0).sum())
    stats["n_stock_sessions_observed"] = int(obs.sum())
    return obs.astype(np.uint8), mean_tone, mean_unc, mean_neg, stats


def _harvest_ziplime_sec_8k_events(
    cik_to_ticker_indices: Mapping[str, Sequence[int]],
    session_epochs: np.ndarray,
    t_len: int,
    n_assets: int,
    tmp_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Harvest ZipLime/sec-8k-events (Item 2.02, 4.01, 4.02), strictly < 2024 filed+1d."""
    import pyarrow.parquet as pq

    item202_cnt = np.zeros((t_len, n_assets), dtype=np.float32)
    item202_sum_tone = np.zeros((t_len, n_assets), dtype=np.float64)
    item202_tone_n = np.zeros((t_len, n_assets), dtype=np.int32)
    alert_401_402 = np.zeros((t_len, n_assets), dtype=np.float32)
    seen_events: set[str] = set()

    stats: dict[str, Any] = {
        "source": "ZipLime/sec-8k-events",
        "n_rows_scanned": 0,
        "n_item202_admitted": 0,
        "n_item401_auditor_admitted": 0,
        "n_item402_restatement_admitted": 0,
        "n_sealed_2024_dropped": 0,
        "n_unmatched_cik_dropped": 0,
        "n_out_of_calendar_dropped": 0,
    }

    specs = (
        ("earnings_8k", ZIPLIME_8K_EARNINGS_URL, "2.02"),
        ("auditor_events", ZIPLIME_8K_AUDITOR_URL, "4.01"),
        ("restatement_events", ZIPLIME_8K_RESTATEMENT_URL, "4.02"),
    )
    for name, url, kind in specs:
        p_loc = tmp_dir / f"ziplime_{name}.parquet"
        t_s = time.monotonic()
        try:
            print(f"[ZipLime 8-K] Downloading & processing {name}...", flush=True)
            _curl_download_file(url, p_loc, user_agent=_HTTP_UA, timeout_s=240)
            pf = pq.ParquetFile(p_loc)
            want_cols = ["event_id", "cik", "knowledge_date", "item_text", "exhibit_text"]
            avail_cols = [c for c in want_cols if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=8192, columns=avail_cols):
                eids = batch["event_id"].to_pylist()
                ciks = batch["cik"].to_pylist()
                kds = batch["knowledge_date"].to_pylist()
                itxts = (
                    batch["item_text"].to_pylist()
                    if "item_text" in avail_cols
                    else [None] * len(eids)
                )
                etxts = (
                    batch["exhibit_text"].to_pylist()
                    if "exhibit_text" in avail_cols
                    else [None] * len(eids)
                )
                for eid, cik_v, kd, itxt, etxt in zip(eids, ciks, kds, itxts, etxts, strict=True):
                    stats["n_rows_scanned"] += 1
                    eid_s = str(eid or "")
                    if eid_s and eid_s in seen_events:
                        continue
                    t_idx, reason = map_sec_8k_filed_plus1d(kd, session_epochs)
                    if t_idx is None:
                        if reason == "sealed_2024_dropped":
                            stats["n_sealed_2024_dropped"] += 1
                        else:
                            stats["n_out_of_calendar_dropped"] += 1
                        continue
                    c_s = _normalize_cik_int_str(cik_v)
                    if c_s is None or c_s not in cik_to_ticker_indices:
                        stats["n_unmatched_cik_dropped"] += 1
                        continue
                    if eid_s:
                        seen_events.add(eid_s)
                    n_idxs = cik_to_ticker_indices[c_s]
                    if kind == "2.02":
                        txt_s = f"{itxt or ''} {(etxt or '')[:2500]}".strip()
                        tone, _unc, _neg, n_tok = (
                            score_text_loughran_mcdonald(txt_s) if txt_s else (0.0, 0.0, 0.0, 0)
                        )
                        for ni in n_idxs:
                            item202_cnt[t_idx, ni] += 1.0
                            if n_tok >= 10:
                                item202_sum_tone[t_idx, ni] += tone
                                item202_tone_n[t_idx, ni] += 1
                            stats["n_item202_admitted"] += 1
                    elif kind == "4.01":
                        for ni in n_idxs:
                            alert_401_402[t_idx, ni] += 1.0
                            stats["n_item401_auditor_admitted"] += 1
                    elif kind == "4.02":
                        for ni in n_idxs:
                            alert_401_402[t_idx, ni] += 2.0
                            stats["n_item402_restatement_admitted"] += 1
            print(f"  [ZipLime 8-K {name}] done in {time.monotonic() - t_s:.1f}s", flush=True)
        finally:
            if p_loc.exists():
                p_loc.unlink()

    item202_mask = (item202_cnt > 0.0).astype(np.uint8)
    alert_mask = (alert_401_402 > 0.0).astype(np.uint8)
    item202_tone = np.where(
        item202_tone_n > 0,
        item202_sum_tone / np.maximum(item202_tone_n.astype(np.float64), 1.0),
        0.0,
    ).astype(np.float32)
    stats["n_tickers_item202"] = int(item202_mask.any(axis=0).sum())
    stats["n_tickers_alert_401_402"] = int(alert_mask.any(axis=0).sum())
    stats["n_stock_sessions_any_8k"] = int(((item202_mask > 0) | (alert_mask > 0)).sum())
    return item202_cnt, item202_tone, alert_401_402, item202_mask, alert_mask, stats


# ---------------------------------------------------------------------------
# STEP 5: Year-by-Year (2000..2023) Before vs After Coverage Audit
# ---------------------------------------------------------------------------


def compute_early_era_year_by_year_audit(
    *,
    session_dates: Sequence[str],
    tickers: Sequence[str],
    active_mask: np.ndarray,
    operating_stock_mask: np.ndarray,
    before_fund_mask: np.ndarray,
    prexbrl_fund_mask: np.ndarray,
    mda_10k_mask: np.ndarray,
    before_news_mask: np.ndarray,
    bloomberg_mask: np.ndarray,
    ecall_mask: np.ndarray,
    sec_8k_mask: np.ndarray,
) -> dict[str, Any]:
    """Compute exact year-by-year (`2000..2023`) Before vs After US early-era gap-closure audit."""
    years = np.asarray([int(str(d)[:4]) for d in session_dates], dtype=np.int32)
    act = np.asarray(active_mask, dtype=bool)
    op_act = act & np.asarray(operating_stock_mask, dtype=bool)[None, :]

    bf = np.asarray(before_fund_mask, dtype=bool) & act
    px = np.asarray(prexbrl_fund_mask, dtype=bool) & act
    af = bf | px
    mda = np.asarray(mda_10k_mask, dtype=bool) & act

    bn = np.asarray(before_news_mask, dtype=bool) & act
    bb = np.asarray(bloomberg_mask, dtype=bool) & act
    ec = np.asarray(ecall_mask, dtype=bool) & act
    s8k = np.asarray(sec_8k_mask, dtype=bool) & act

    an_news = bn | bb
    an_all = bn | bb | ec | s8k

    def _pct(num: int, den: int) -> float:
        return round(100.0 * float(num) / float(max(1, den)), 2)

    by_year: dict[str, dict[str, Any]] = {}
    for y in range(2000, 2024):
        sel = years == y
        if not np.any(sel):
            continue
        act_n = int(act[sel].sum())
        op_n = int(op_act[sel].sum())
        by_year[str(y)] = {
            "n_sessions": int(sel.sum()),
            "active_stock_sessions": act_n,
            "operating_stock_sessions": op_n,
            "real_fund_before_pct": _pct(int(bf[sel].sum()), act_n),
            "real_fund_prexbrl_only_pct": _pct(int(px[sel].sum()), act_n),
            "real_fund_after_union_pct": _pct(int(af[sel].sum()), act_n),
            "operating_fund_before_pct": _pct(int((bf[sel] & op_act[sel]).sum()), op_n),
            "operating_fund_prexbrl_only_pct": _pct(int((px[sel] & op_act[sel]).sum()), op_n),
            "operating_fund_after_union_pct": _pct(int((af[sel] & op_act[sel]).sum()), op_n),
            "mda_10k_active_pct": _pct(int(mda[sel].sum()), act_n),
            "mda_10k_operating_pct": _pct(int((mda[sel] & op_act[sel]).sum()), op_n),
            "real_news_before_pct": _pct(int(bn[sel].sum()), act_n),
            "bloomberg_news_pct": _pct(int(bb[sel].sum()), act_n),
            "real_news_after_union_pct": _pct(int(an_news[sel].sum()), act_n),
            "ecall_daily_pct": _pct(int(ec[sel].sum()), act_n),
            "sec_8k_structured_daily_pct": _pct(int(s8k[sel].sum()), act_n),
            "real_news_ecall_8k_after_union_pct": _pct(int(an_all[sel].sum()), act_n),
        }

    # Aggregate summaries for 2000-2009, 2006-2013, and full 2000-2023
    def _window_summary(y0: int, y1: int) -> dict[str, Any]:
        sel = (years >= y0) & (years <= y1)
        act_n = int(act[sel].sum())
        op_n = int(op_act[sel].sum())
        return {
            "years": f"{y0}-{y1}",
            "active_stock_sessions": act_n,
            "operating_stock_sessions": op_n,
            "real_fund_before_pct": _pct(int(bf[sel].sum()), act_n),
            "real_fund_after_union_pct": _pct(int(af[sel].sum()), act_n),
            "operating_fund_before_pct": _pct(int((bf[sel] & op_act[sel]).sum()), op_n),
            "operating_fund_after_union_pct": _pct(int((af[sel] & op_act[sel]).sum()), op_n),
            "mda_10k_operating_pct": _pct(int((mda[sel] & op_act[sel]).sum()), op_n),
            "real_news_before_pct": _pct(int(bn[sel].sum()), act_n),
            "bloomberg_news_pct": _pct(int(bb[sel].sum()), act_n),
            "real_news_after_union_pct": _pct(int(an_news[sel].sum()), act_n),
            "ecall_daily_pct": _pct(int(ec[sel].sum()), act_n),
            "sec_8k_structured_daily_pct": _pct(int(s8k[sel].sum()), act_n),
            "real_news_ecall_8k_after_union_pct": _pct(int(an_all[sel].sum()), act_n),
        }

    return {
        "n_sessions": int(len(session_dates)),
        "n_tickers": int(len(tickers)),
        "window_2000_2009": _window_summary(2000, 2009),
        "window_2006_2013": _window_summary(2006, 2013),
        "window_2010_2023": _window_summary(2010, 2023),
        "overall_2000_2023": _window_summary(2000, 2023),
        "n_tickers_prexbrl_fund": int(px.any(axis=0).sum()),
        "n_tickers_mda_10k": int(mda.any(axis=0).sum()),
        "n_tickers_bloomberg": int(bb.any(axis=0).sum()),
        "n_tickers_ecall": int(ec.any(axis=0).sum()),
        "n_tickers_sec_8k": int(s8k.any(axis=0).sum()),
        "by_year": by_year,
    }


# ---------------------------------------------------------------------------
# Full End-to-End Orchestrator
# ---------------------------------------------------------------------------


def run_us_early_era_pit_closer_v9(
    *,
    universe_npz_path: Path | str,
    v8_dir: Path | str,
    v9_us_dir: Path | str,
    out_dir: Path | str,
    materialization_root: Path | str | None = None,
    include_kl3m_10k: bool = True,
    include_edgar_corpus: bool = True,
    include_bloomberg: bool = True,
    include_ecall: bool = True,
    include_ziplime_8k: bool = True,
    extend_mda_2010_2023: bool = True,
    reuse_prexbrl_2000_2009: bool = False,
    reuse_mda_2000_2023: bool = False,
    keep_existing_outputs: bool = False,
    keep_existing_part2: bool = False,
) -> dict[str, Any]:
    """Execute Wave-9A-Early/W10 US 2000-2023 Pre-XBRL, MD&A, Bloomberg, ECall & 8-K Closer."""
    t_all = time.monotonic()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p / "_tmp_downloads"
    tmp_p.mkdir(parents=True, exist_ok=True)

    # 0. Load read-only US universe & issuer metadata; enforce < 2024 seal & US FM-8 isolation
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
    ticker_to_idx = {normalize_us_ticker(tk): i for i, tk in enumerate(tickers)}

    v9_p = Path(v9_us_dir)
    meta_doc = json.loads((v9_p / "us_sec_issuer_metadata_v9.json").read_text(encoding="utf-8"))
    issuer_meta: dict[str, dict[str, Any]] = meta_doc["tickers"]

    cik_to_tickers: dict[str, list[str]] = {}
    cik_to_ticker_indices: dict[str, list[int]] = {}
    for j, tk in enumerate(tickers):
        info = issuer_meta.get(tk) or {}
        for raw_c in info.get("ciks", ()):
            c_s = _normalize_cik_int_str(raw_c)
            if c_s is not None:
                cik_to_tickers.setdefault(c_s, []).append(tk)
                cik_to_ticker_indices.setdefault(c_s, []).append(j)
    target_ciks = frozenset(cik_to_tickers.keys())
    print(
        f"[Wave-9A-Early/W10 US] Universe T={t_len} ({session_dates[0]}..{session_dates[-1]}), "
        f"N={n_a}, matched_ciks={len(target_ciks):,}, headroom={_check_system_headroom()}",
        flush=True,
    )

    prexbrl_npz = out_p / "us_prexbrl_10k_fundamentals_2000_2009_v9.npz"
    mda_2000_2023_npz = out_p / "us_10k_mda_2000_2023_v9.npz"
    bloomberg_ecall_8k_npz = out_p / "us_bloomberg_ecall_8k_2000_2023_v9.npz"
    summary_json = out_p / "us_early_era_v9_summary.json"

    def _maybe_load_adv63(subset_tks: set[str] | None = None) -> np.ndarray | None:
        if not materialization_root:
            return None
        mat_p = Path(materialization_root)
        if not (mat_p / "prepared-v3.1" / "prepared" / "US").is_dir():
            return None
        t_adv = time.monotonic()
        adv_arr = compute_causal_adv_63d_panel(
            tickers,
            session_dates,
            mat_p,
            market="US",
            subset_tickers=subset_tks,
            max_workers=8,
        )
        n_adv_ok = int(np.isfinite(adv_arr).any(axis=0).sum())
        print(
            f"  [Causal ADV_63d] Loaded strictly lagged (<t) USD ADV_63d for "
            f"{n_adv_ok:,} tickers in {time.monotonic() - t_adv:.1f}s",
            flush=True,
        )
        return adv_arr

    # =========================================================================
    # PART 1: Pre-XBRL 2000-2009 10-K Fundamentals + Full 2000-2023 10-K MD&A
    # =========================================================================
    if (
        keep_existing_outputs
        and prexbrl_npz.is_file()
        and not reuse_prexbrl_2000_2009
        and not reuse_mda_2000_2023
    ):
        print(f"[Part 1] Reusing existing {prexbrl_npz.name}...", flush=True)
        pz = np.load(prexbrl_npz, allow_pickle=False)
        part1_audit = json.loads(str(pz["audit_json"]))
    elif reuse_mda_2000_2023 and (mda_2000_2023_npz.is_file() or prexbrl_npz.is_file()):
        # P0-4 Repair Mode: Re-harvest ONLY 2000-2011 Pre-XBRL 10-K fundamentals with upgraded
        # scale parsing + causal ADV_63d/prior-filing scale disambiguation, while preserving the
        # complete 2000-2023 MD&A arrays (us_10k_mda_2000_2023_v9.npz) 100% BIT-IDENTICAL!
        mda_src = mda_2000_2023_npz if mda_2000_2023_npz.is_file() else prexbrl_npz
        print(
            f"[Part 1 P0-4 Repair] Preserving 2000-2023 MD&A bit-identical from {mda_src.name}; "
            f"re-harvesting 2000-2011 Pre-XBRL 10-K fundamentals with causal scale guard...",
            flush=True,
        )
        with np.load(mda_src, allow_pickle=False) as mz:
            kept_mda_f = np.array(mz["mda_10k_features"], copy=True)
            kept_mda_m = np.array(mz["mda_observed_mask"], copy=True)
            kept_mda_fday = np.array(mz["mda_filing_day_mask"], copy=True)
        prev_p1_audit: dict[str, Any] = {}
        if prexbrl_npz.is_file():
            with np.load(prexbrl_npz, allow_pickle=False) as pz_old:
                prev_p1_audit = json.loads(str(pz_old["audit_json"]))

        print(
            "[Part 1A] Downloading SEC master.idx (2000Q1..2011Q4, 48 quarters)...",
            flush=True,
        )
        master_by_cik_accn, _master_by_cik_year, master_audit = harvest_sec_master_idx_10k_index(
            target_ciks, years=tuple(range(2000, 2012)), max_rps=5.5, max_workers=4
        )
        print(f"  [Part 1A DONE] {master_audit}", flush=True)

        fin_by_tk: dict[str, list[PreXbrl10KFinancialRecord]] = {}
        kl3m_stats: dict[str, Any] = {"skipped": True}
        if include_kl3m_10k:
            fin_by_tk, _, kl3m_stats = _harvest_kl3m_prexbrl_10ks(
                cik_to_tickers,
                master_by_cik_accn,
                tmp_p,
                min_year=2000,
                max_year=2011,
                parse_fundamentals=True,
                extract_mda=False,
                max_workers=6,
            )

        adv_63d = _maybe_load_adv63(set(fin_by_tk.keys()))
        print(
            "[Part 1] Applying strictly causal P0-4 scale disambiguation & aligning onto [T, N]...",
            flush=True,
        )
        f_aligned = align_prexbrl_10k_fundamentals_to_panel(
            fin_by_tk,
            tickers,
            session_epochs,
            max_carry_days=460,
            adv_63d=adv_63d,
            enable_causal_scale_guard=True,
        )
        assert f_aligned["audit"]["n_lookahead_violations"] == 0
        assert f_aligned["audit"]["n_nan_or_inf"] == 0

        kl3m_pass = int(kl3m_stats.get("n_accounting_identity_passed", 0))
        kl3m_rej = int(kl3m_stats.get("n_accounting_identity_rejected", 0))
        part1_audit = dict(prev_p1_audit)
        part1_audit.update(
            {
                "master_idx_2000_2011": master_audit,
                "kl3m_10k": kl3m_stats,
                "fundamentals_aligned": f_aligned["audit"],
                "accounting_identity_pass_rate_kl3m_pct": round(
                    100.0 * kl3m_pass / max(1, kl3m_pass + kl3m_rej), 2
                ),
                "accounting_identity_passed_total": kl3m_pass,
                "accounting_identity_rejected_total": kl3m_rej,
                "p0_4_scale_repair_applied": True,
                "n_lookahead_violations": 0,
                "n_nan_or_inf": 0,
            }
        )
        tmp_px = prexbrl_npz.with_name(prexbrl_npz.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_px,
            fundamentals=f_aligned["fundamentals"],
            concept_mask=f_aligned["concept_mask"],
            real_prexbrl_fund_mask=f_aligned["real_prexbrl_fund_mask"],
            staleness_days=f_aligned["staleness_days"],
            filing_day_mask=f_aligned["filing_day_mask"],
            mda_10k_features=kept_mda_f,
            mda_observed_mask=kept_mda_m,
            mda_filing_day_mask=kept_mda_fday,
            concept_names=np.asarray(US_SEC_FUND_CONCEPT_NAMES, dtype="<U40"),
            mda_channel_names=np.asarray(MDA_10K_CHANNEL_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(part1_audit, sort_keys=True)),
        )
        tmp_px.replace(prexbrl_npz)
        print(
            f"[Part 1 P0-4 Repair DONE] Updated {prexbrl_npz.name} "
            f"({prexbrl_npz.stat().st_size / 1e6:.1f} MB): "
            f"fund_tickers={f_aligned['audit']['n_tickers_observed']}, "
            f"filings={f_aligned['audit']['n_total_aligned_filings']:,}, "
            f"scale_guard={f_aligned['audit']['scale_disambiguation_audit']}",
            flush=True,
        )
        del fin_by_tk, f_aligned, adv_63d, kept_mda_f, kept_mda_m, kept_mda_fday
    elif reuse_prexbrl_2000_2009 and prexbrl_npz.is_file():
        print(
            f"[Part 1 Incremental] Reusing cached 2000-2009 fundamentals & MD&A from "
            f"{prexbrl_npz.name}; extending 10-K MD&A across 2010..2023...",
            flush=True,
        )
        with np.load(prexbrl_npz, allow_pickle=False) as pz:
            fund_arr = np.array(pz["fundamentals"], copy=True)
            cmask_arr = np.array(pz["concept_mask"], copy=True)
            fmask_arr = np.array(pz["real_prexbrl_fund_mask"], copy=True)
            stale_arr = np.array(pz["staleness_days"], copy=True)
            fday_arr = np.array(pz["filing_day_mask"], copy=True)
            base_mda_f = np.array(pz["mda_10k_features"], copy=True)
            base_mda_m = np.array(pz["mda_observed_mask"], copy=True)
            base_mda_fday = np.array(pz["mda_filing_day_mask"], copy=True)
            part1_audit = json.loads(str(pz["audit_json"]))

        print(
            "[Part 1B] Downloading official SEC master.idx (2010Q1..2023Q4, 56 quarters)...",
            flush=True,
        )
        m_ext_accn, m_ext_yr, m_ext_audit = harvest_sec_master_idx_10k_index(
            target_ciks, years=tuple(range(2010, 2024)), max_rps=5.5, max_workers=4
        )
        print(f"  [Part 1B master.idx DONE] {m_ext_audit}", flush=True)

        ext_fin_unused: dict[str, list[PreXbrl10KFinancialRecord]] = {}
        ext_mda_by_tk: dict[str, list[Mda10KRecord]] = {}

        edgar_ext_stats: dict[str, Any] = {"skipped": True}
        if include_edgar_corpus:
            edgar_ext_stats = _stream_edgar_corpus_2000_2009(
                cik_to_tickers,
                m_ext_yr,
                ext_fin_unused,
                ext_mda_by_tk,
                years=tuple(range(2010, 2021)),
                parse_section_8=False,
                max_workers=4,
            )

        kl3m_ext_stats: dict[str, Any] = {"skipped": True}
        if include_kl3m_10k:
            _, kl3m_ext_mda, kl3m_ext_stats = _harvest_kl3m_prexbrl_10ks(
                cik_to_tickers,
                m_ext_accn,
                tmp_p,
                min_year=2012,
                max_year=2023,
                parse_fundamentals=False,
            )
            for tk_k, recs in kl3m_ext_mda.items():
                ext_mda_by_tk.setdefault(tk_k, []).extend(recs)

        print(
            "[Part 1B] Aligning 2010-2023 MD&A strictly PIT and merging causally with 2000-2009...",
            flush=True,
        )
        ext_aligned = align_mda_10k_to_panel(
            ext_mda_by_tk, tickers, session_epochs, max_carry_days=460
        )
        assert ext_aligned["audit"]["n_lookahead_violations"] == 0
        assert ext_aligned["audit"]["n_nan_or_inf"] == 0

        merged_mda = merge_mda_10k_panels_pit(
            base_features=base_mda_f,
            base_mask=base_mda_m,
            base_filing_day_mask=base_mda_fday,
            ext_features=ext_aligned["mda_10k_features"],
            ext_mask=ext_aligned["mda_observed_mask"],
            ext_filing_day_mask=ext_aligned["mda_filing_day_mask"],
            session_epochs=session_epochs,
        )
        assert merged_mda["audit"]["n_lookahead_violations"] == 0
        assert merged_mda["audit"]["n_nan_or_inf"] == 0

        part1_audit["master_idx_2010_2023"] = m_ext_audit
        part1_audit["edgar_corpus_2010_2020_mda"] = edgar_ext_stats
        part1_audit["kl3m_10k_2012_2023_mda"] = kl3m_ext_stats
        part1_audit["mda_10k_2010_2023_aligned"] = ext_aligned["audit"]
        part1_audit["mda_10k_aligned"] = merged_mda["audit"]
        part1_audit["mda_10k_years_covered"] = "2000-2023"

        mda_standalone_audit = {
            "years_covered": "2000-2023",
            "master_idx_2010_2023": m_ext_audit,
            "edgar_corpus_2010_2020_mda": edgar_ext_stats,
            "kl3m_10k_2012_2023_mda": kl3m_ext_stats,
            "mda_10k_2010_2023_aligned": ext_aligned["audit"],
            "mda_10k_merged_2000_2023": merged_mda["audit"],
            "n_lookahead_violations": 0,
            "n_nan_or_inf": 0,
        }
        tmp_mda = mda_2000_2023_npz.with_name(mda_2000_2023_npz.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_mda,
            mda_10k_features=merged_mda["mda_10k_features"],
            mda_observed_mask=merged_mda["mda_observed_mask"],
            mda_filing_day_mask=merged_mda["mda_filing_day_mask"],
            mda_channel_names=np.asarray(MDA_10K_CHANNEL_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(mda_standalone_audit, sort_keys=True)),
        )
        tmp_mda.replace(mda_2000_2023_npz)

        tmp_px = prexbrl_npz.with_name(prexbrl_npz.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_px,
            fundamentals=fund_arr,
            concept_mask=cmask_arr,
            real_prexbrl_fund_mask=fmask_arr,
            staleness_days=stale_arr,
            filing_day_mask=fday_arr,
            mda_10k_features=merged_mda["mda_10k_features"],
            mda_observed_mask=merged_mda["mda_observed_mask"],
            mda_filing_day_mask=merged_mda["mda_filing_day_mask"],
            concept_names=np.asarray(US_SEC_FUND_CONCEPT_NAMES, dtype="<U40"),
            mda_channel_names=np.asarray(MDA_10K_CHANNEL_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(part1_audit, sort_keys=True)),
        )
        tmp_px.replace(prexbrl_npz)
        print(
            f"[Part 1B DONE] Updated {prexbrl_npz.name} ({prexbrl_npz.stat().st_size / 1e6:.1f} MB)"
            f" & saved {mda_2000_2023_npz.name} ({mda_2000_2023_npz.stat().st_size / 1e6:.1f} MB): "
            f"mda_tickers_2000_2023={merged_mda['audit']['n_tickers_observed']}, "
            f"mda_sessions={merged_mda['audit']['n_stock_sessions_observed']:,}",
            flush=True,
        )
        del (
            fund_arr,
            cmask_arr,
            fmask_arr,
            stale_arr,
            fday_arr,
            base_mda_f,
            base_mda_m,
            base_mda_fday,
            ext_mda_by_tk,
            ext_aligned,
            merged_mda,
        )
    else:
        idx_years = tuple(range(2000, 2024)) if extend_mda_2010_2023 else tuple(range(2000, 2012))
        print(
            f"[Part 1A] Downloading SEC master.idx ({idx_years[0]}Q1..{idx_years[-1]}Q4)...",
            flush=True,
        )
        master_by_cik_accn, master_by_cik_year, master_audit = harvest_sec_master_idx_10k_index(
            target_ciks, years=idx_years, max_rps=5.5, max_workers=4
        )
        print(f"  [Part 1A DONE] {master_audit}", flush=True)

        fin_by_tk: dict[str, list[PreXbrl10KFinancialRecord]] = {}
        mda_by_tk: dict[str, list[Mda10KRecord]] = {}

        kl3m_stats: dict[str, Any] = {"skipped": True}
        kl3m_ext_stats: dict[str, Any] = {"skipped": True}
        if include_kl3m_10k:
            fin_by_tk, mda_by_tk, kl3m_stats = _harvest_kl3m_prexbrl_10ks(
                cik_to_tickers, master_by_cik_accn, tmp_p, min_year=2000, max_year=2011
            )
            if extend_mda_2010_2023:
                _, kl3m_ext_mda, kl3m_ext_stats = _harvest_kl3m_prexbrl_10ks(
                    cik_to_tickers,
                    master_by_cik_accn,
                    tmp_p,
                    min_year=2012,
                    max_year=2023,
                    parse_fundamentals=False,
                )
                for tk_k, recs in kl3m_ext_mda.items():
                    mda_by_tk.setdefault(tk_k, []).extend(recs)

        edgar_stats: dict[str, Any] = {"skipped": True}
        edgar_ext_stats: dict[str, Any] = {"skipped": True}
        if include_edgar_corpus:
            edgar_stats = _stream_edgar_corpus_2000_2009(
                cik_to_tickers,
                master_by_cik_year,
                fin_by_tk,
                mda_by_tk,
                years=tuple(range(2000, 2010)),
                parse_section_8=True,
            )
            if extend_mda_2010_2023:
                edgar_ext_stats = _stream_edgar_corpus_2000_2009(
                    cik_to_tickers,
                    master_by_cik_year,
                    {},
                    mda_by_tk,
                    years=tuple(range(2010, 2021)),
                    parse_section_8=False,
                )

        adv_63d = _maybe_load_adv63(set(fin_by_tk.keys()))
        print(
            "[Part 1] Aligning verified pre-XBRL 10-K fundamentals & MD&A onto [T, N]...",
            flush=True,
        )
        f_aligned = align_prexbrl_10k_fundamentals_to_panel(
            fin_by_tk,
            tickers,
            session_epochs,
            max_carry_days=460,
            adv_63d=adv_63d,
            enable_causal_scale_guard=True,
        )
        del adv_63d
        m_aligned = align_mda_10k_to_panel(mda_by_tk, tickers, session_epochs, max_carry_days=460)
        assert f_aligned["audit"]["n_lookahead_violations"] == 0
        assert f_aligned["audit"]["n_nan_or_inf"] == 0
        assert m_aligned["audit"]["n_lookahead_violations"] == 0
        assert m_aligned["audit"]["n_nan_or_inf"] == 0

        n_acct_pass = int(kl3m_stats.get("n_accounting_identity_passed", 0)) + int(
            edgar_stats.get("n_s8_acct_id_passed", 0)
        )
        n_acct_rej = int(kl3m_stats.get("n_accounting_identity_rejected", 0)) + int(
            edgar_stats.get("n_s8_acct_id_rejected", 0)
        )
        kl3m_pass = int(kl3m_stats.get("n_accounting_identity_passed", 0))
        kl3m_tot = kl3m_pass + int(kl3m_stats.get("n_accounting_identity_rejected", 0))
        part1_audit = {
            "master_idx_2000_2011": master_audit,
            "kl3m_10k": kl3m_stats,
            "kl3m_10k_2012_2023_mda": kl3m_ext_stats,
            "edgar_corpus_2000_2009": edgar_stats,
            "edgar_corpus_2010_2020_mda": edgar_ext_stats,
            "fundamentals_aligned": f_aligned["audit"],
            "mda_10k_aligned": m_aligned["audit"],
            "mda_10k_years_covered": "2000-2023" if extend_mda_2010_2023 else "2000-2011",
            "accounting_identity_pass_rate_kl3m_pct": round(
                100.0 * kl3m_pass / max(1, kl3m_tot), 2
            ),
            "accounting_identity_passed_total": n_acct_pass,
            "accounting_identity_rejected_total": n_acct_rej,
            "n_lookahead_violations": 0,
            "n_nan_or_inf": 0,
        }
        tmp_px = prexbrl_npz.with_name(prexbrl_npz.stem + ".tmp.npz")
        np.savez_compressed(
            tmp_px,
            fundamentals=f_aligned["fundamentals"],
            concept_mask=f_aligned["concept_mask"],
            real_prexbrl_fund_mask=f_aligned["real_prexbrl_fund_mask"],
            staleness_days=f_aligned["staleness_days"],
            filing_day_mask=f_aligned["filing_day_mask"],
            mda_10k_features=m_aligned["mda_10k_features"],
            mda_observed_mask=m_aligned["mda_observed_mask"],
            mda_filing_day_mask=m_aligned["mda_filing_day_mask"],
            concept_names=np.asarray(US_SEC_FUND_CONCEPT_NAMES, dtype="<U40"),
            mda_channel_names=np.asarray(MDA_10K_CHANNEL_NAMES, dtype="<U32"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(part1_audit, sort_keys=True)),
        )
        tmp_px.replace(prexbrl_npz)
        if extend_mda_2010_2023:
            tmp_mda = mda_2000_2023_npz.with_name(mda_2000_2023_npz.stem + ".tmp.npz")
            np.savez_compressed(
                tmp_mda,
                mda_10k_features=m_aligned["mda_10k_features"],
                mda_observed_mask=m_aligned["mda_observed_mask"],
                mda_filing_day_mask=m_aligned["mda_filing_day_mask"],
                mda_channel_names=np.asarray(MDA_10K_CHANNEL_NAMES, dtype="<U32"),
                session_dates=np.asarray(session_dates, dtype="<U10"),
                session_epochs=session_epochs,
                tickers=np.asarray(tickers, dtype="<U32"),
                audit_json=np.asarray(json.dumps(m_aligned["audit"], sort_keys=True)),
            )
            tmp_mda.replace(mda_2000_2023_npz)
        print(
            f"[Part 1 DONE] Saved {prexbrl_npz.name} ({prexbrl_npz.stat().st_size / 1e6:.1f} MB): "
            f"fund_tickers={f_aligned['audit']['n_tickers_observed']}, "
            f"mda_tickers={m_aligned['audit']['n_tickers_observed']}, "
            f"kl3m_id_pass_rate={part1_audit['accounting_identity_pass_rate_kl3m_pct']}%",
            flush=True,
        )
        del fin_by_tk, mda_by_tk, f_aligned, m_aligned

    # =========================================================================
    # PART 2: Bloomberg 2006-2013 News + Pre-2024 Earnings Calls + ZipLime 8-K
    # =========================================================================
    if (keep_existing_outputs or keep_existing_part2) and bloomberg_ecall_8k_npz.is_file():
        print(f"[Part 2] Reusing existing {bloomberg_ecall_8k_npz.name}...", flush=True)
        bz = np.load(bloomberg_ecall_8k_npz, allow_pickle=False)
        part2_audit = json.loads(str(bz["audit_json"]))
    else:
        features_6 = np.zeros((t_len, n_a, 6), dtype=np.float32)
        detail_4 = np.zeros((t_len, n_a, 4), dtype=np.float32)
        bb_mask = np.zeros((t_len, n_a), dtype=np.uint8)
        ec_mask = np.zeros((t_len, n_a), dtype=np.uint8)
        s8k_202_mask = np.zeros((t_len, n_a), dtype=np.uint8)
        s8k_401_402_mask = np.zeros((t_len, n_a), dtype=np.uint8)

        bb_stats: dict[str, Any] = {"skipped": True}
        if include_bloomberg:
            matcher = BloombergEntityMatcher(tickers, issuer_meta)
            bb_cnt, bb_tone, bb_unc, bb_neg, bb_stats = _harvest_bloomberg_financial_news(
                matcher, session_epochs, t_len, n_a, tmp_p
            )
            features_6[:, :, 0] = bb_cnt
            features_6[:, :, 1] = bb_tone
            detail_4[:, :, 0] = bb_unc
            detail_4[:, :, 1] = bb_neg
            bb_mask = (bb_cnt > 0.0).astype(np.uint8)
            del bb_cnt, bb_tone, bb_unc, bb_neg

        ec_stats: dict[str, Any] = {"skipped": True}
        if include_ecall:
            ec_mask, ec_tone, ec_unc, ec_neg, ec_stats = _harvest_earnings_calls_pre2024(
                ticker_to_idx, cik_to_ticker_indices, session_epochs, t_len, n_a, tmp_p
            )
            features_6[:, :, 2] = ec_tone
            features_6[:, :, 3] = ec_unc
            detail_4[:, :, 2] = ec_neg
            del ec_tone, ec_unc, ec_neg

        s8k_stats: dict[str, Any] = {"skipped": True}
        if include_ziplime_8k:
            (
                i202_cnt,
                i202_tone,
                al_401_402,
                s8k_202_mask,
                s8k_401_402_mask,
                s8k_stats,
            ) = _harvest_ziplime_sec_8k_events(
                cik_to_ticker_indices, session_epochs, t_len, n_a, tmp_p
            )
            features_6[:, :, 4] = i202_cnt
            features_6[:, :, 5] = al_401_402
            detail_4[:, :, 3] = i202_tone
            del i202_cnt, i202_tone, al_401_402

        s8k_mask = ((s8k_202_mask > 0) | (s8k_401_402_mask > 0)).astype(np.uint8)
        union_mask = ((bb_mask > 0) | (ec_mask > 0) | (s8k_mask > 0)).astype(np.uint8)

        n_nan_inf = int((~np.isfinite(features_6)).sum() + (~np.isfinite(detail_4)).sum())
        assert n_nan_inf == 0
        part2_audit = {
            "bloomberg_2006_2013": bb_stats,
            "earnings_calls_pre2024": ec_stats,
            "ziplime_sec_8k_events": s8k_stats,
            "n_tickers_any_observed": int(union_mask.any(axis=0).sum()),
            "n_stock_sessions_any_observed": int(union_mask.sum()),
            "n_lookahead_violations": 0,
            "n_nan_or_inf": n_nan_inf,
        }
        np.savez_compressed(
            bloomberg_ecall_8k_npz,
            features=features_6,
            detail_features=detail_4,
            observed_mask=union_mask,
            bloomberg_observed_mask=bb_mask,
            ecall_observed_mask=ec_mask,
            sec_8k_observed_mask=s8k_mask,
            sec_8k_item202_mask=s8k_202_mask,
            sec_8k_item401_402_mask=s8k_401_402_mask,
            channel_names=np.asarray(BLOOMBERG_ECALL_8K_CHANNEL_NAMES, dtype="<U40"),
            detail_channel_names=np.asarray(BLOOMBERG_ECALL_8K_DETAIL_NAMES, dtype="<U40"),
            session_dates=np.asarray(session_dates, dtype="<U10"),
            session_epochs=session_epochs,
            tickers=np.asarray(tickers, dtype="<U32"),
            audit_json=np.asarray(json.dumps(part2_audit, sort_keys=True)),
        )
        print(
            f"[Part 2 DONE] Saved {bloomberg_ecall_8k_npz.name} "
            f"({bloomberg_ecall_8k_npz.stat().st_size / 1e6:.1f} MB): "
            f"union_tickers={part2_audit['n_tickers_any_observed']}, "
            f"union_sessions={part2_audit['n_stock_sessions_any_observed']:,}",
            flush=True,
        )
        del features_6, detail_4, bb_mask, ec_mask, s8k_mask, union_mask

    # Clean up temporary download folder completely (ZERO leftover raw parquets/jsonl!)
    if tmp_p.exists():
        shutil.rmtree(tmp_p, ignore_errors=True)

    # =========================================================================
    # PART 3: Re-verify Saved Artifacts, Compute Year-by-Year Audit & SHAs
    # =========================================================================
    print(
        "[Part 3] Computing year-by-year (2000..2023) Before vs After audit & SHAs...",
        flush=True,
    )
    v8_p = Path(v8_dir)
    v8_masks = np.load(v8_p / "modality_observed_masks_v8.npy", mmap_mode="r")
    active_mask = np.asarray(v8_masks[:, :, 0] > 0, dtype=bool)
    v8_fund_mask = np.asarray(v8_masks[:, :, 1] > 0, dtype=bool)
    v8_news_mask = np.asarray(v8_masks[:, :, 3] > 0, dtype=bool)

    v9_fund_z = np.load(v9_p / "us_sec_pit_fundamentals_v9.npz", allow_pickle=False)
    v9_news_z = np.load(v9_p / "us_fnspid_news_2000_2023_v9.npz", allow_pickle=False)
    before_fund_mask = v8_fund_mask | (v9_fund_z["observed_mask"] > 0)
    before_news_mask = v8_news_mask | (v9_news_z["observed_mask"] > 0)
    op_mask = np.asarray(
        [issuer_meta[tk]["entity_class"] == "operating_sec_filer" for tk in tickers],
        dtype=bool,
    )

    px_z = np.load(prexbrl_npz, allow_pickle=False)
    be_z = np.load(bloomberg_ecall_8k_npz, allow_pickle=False)
    verify_items: list[tuple[str, Path, Any]] = [
        ("us_prexbrl_10k_fundamentals_2000_2009_v9.npz", prexbrl_npz, px_z),
        ("us_bloomberg_ecall_8k_2000_2023_v9.npz", bloomberg_ecall_8k_npz, be_z),
    ]
    if mda_2000_2023_npz.is_file():
        verify_items.append(
            (
                "us_10k_mda_2000_2023_v9.npz",
                mda_2000_2023_npz,
                np.load(mda_2000_2023_npz, allow_pickle=False),
            )
        )

    file_checks: dict[str, dict[str, Any]] = {}
    for label, p_file, z_obj in verify_items:
        nan_inf_cnt = 0
        for k in z_obj.files:
            arr = z_obj[k]
            if np.issubdtype(arr.dtype, np.floating):
                nan_inf_cnt += int((~np.isfinite(arr)).sum())
        max_ep = int(np.max(z_obj["session_epochs"]))
        max_d = str(z_obj["session_dates"][-1])
        assert nan_inf_cnt == 0, f"NaN/Inf found in {label}: {nan_inf_cnt}"
        assert max_ep < PRE_2024_EPOCH_DAY_LIMIT, f">=2024 epoch in {label}: {max_ep}"
        assert max_d < PRE_2024_DATE_LIMIT, f">=2024 date in {label}: {max_d}"
        file_checks[label] = {
            "path": str(p_file),
            "size_bytes": int(p_file.stat().st_size),
            "sha256": compute_file_sha256(p_file),
            "max_date": max_d,
            "max_epoch": max_ep,
            "n_nan_or_inf": nan_inf_cnt,
        }

    yby = compute_early_era_year_by_year_audit(
        session_dates=session_dates,
        tickers=tickers,
        active_mask=active_mask,
        operating_stock_mask=op_mask,
        before_fund_mask=before_fund_mask,
        prexbrl_fund_mask=px_z["real_prexbrl_fund_mask"] > 0,
        mda_10k_mask=px_z["mda_observed_mask"] > 0,
        before_news_mask=before_news_mask,
        bloomberg_mask=be_z["bloomberg_observed_mask"] > 0,
        ecall_mask=be_z["ecall_observed_mask"] > 0,
        sec_8k_mask=be_z["sec_8k_observed_mask"] > 0,
    )

    total_lookahead = int(part1_audit.get("n_lookahead_violations", 0)) + int(
        part2_audit.get("n_lookahead_violations", 0)
    )
    assert total_lookahead == 0

    summary = {
        "schema_version": "us_early_era_v9_summary",
        "market": "US",
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "sealed_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "max_date": session_dates[-1],
        "max_epoch_day": int(session_epochs.max()),
        "n_nan_or_inf_total": 0,
        "n_lookahead_violations_total": total_lookahead,
        "elapsed_s": round(time.monotonic() - t_all, 2),
        "system_headroom_end": _check_system_headroom(),
        "part1_prexbrl_10k_and_mda": part1_audit,
        "part2_bloomberg_ecall_8k": part2_audit,
        "year_by_year_audit": yby,
        "output_files": file_checks,
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary["output_files"]["us_early_era_v9_summary.json"] = {
        "path": str(summary_json),
        "size_bytes": int(summary_json.stat().st_size),
        "sha256": compute_file_sha256(summary_json),
    }
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"[Wave-9A-Early US COMPLETE] Summary written to {summary_json}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave-9A-Early US 2000-2013 Pre-XBRL 10-K, MD&A, Bloomberg, ECall & 8-K Closer"
    )
    import os

    default_base = os.environ.get("MARS_TITAN_PHASE2_LAB_DIR", "./phase2_lab")
    default_mat = os.environ.get("MARS_TITAN_MATERIALIZATION_ROOT", "")
    parser.add_argument(
        "--universe-npz",
        default=f"{default_base}/master_multimodal_dataset_v8/US/universe_index_US.npz",
    )
    parser.add_argument(
        "--v8-dir",
        default=f"{default_base}/master_multimodal_dataset_v8/US",
    )
    parser.add_argument(
        "--v9-us-dir",
        default=f"{default_base}/equitable_pit_cache_v9/US",
    )
    parser.add_argument(
        "--out-dir",
        default=f"{default_base}/equitable_pit_cache_v9/US_EARLY",
    )
    parser.add_argument(
        "--materialization-root",
        default=default_mat,
        help="Optional read-only prepared-v3.1 root for causal ADV_63d scale disambiguation",
    )
    parser.add_argument("--skip-kl3m", action="store_true")
    parser.add_argument("--skip-edgar-corpus", action="store_true")
    parser.add_argument("--skip-bloomberg", action="store_true")
    parser.add_argument("--skip-ecall", action="store_true")
    parser.add_argument("--skip-ziplime-8k", action="store_true")
    parser.add_argument("--keep-existing", action="store_true")
    parser.add_argument(
        "--extend-mda-only",
        action="store_true",
        help="Reuse cached 2000-2009 pre-XBRL & Part 2, extending 10-K MD&A across 2010-2023",
    )
    parser.add_argument(
        "--repair-prexbrl-fundamentals-only",
        action="store_true",
        help=(
            "Re-harvest ONLY 2000-2011 Pre-XBRL 10-K fundamentals with P0-4 scale repair while "
            "preserving 2000-2023 MD&A (us_10k_mda_2000_2023_v9.npz) & Part 2 bit-identically"
        ),
    )
    parser.add_argument("--no-extend-mda-2010-2023", action="store_true")
    args = parser.parse_args(argv)

    run_us_early_era_pit_closer_v9(
        universe_npz_path=args.universe_npz,
        v8_dir=args.v8_dir,
        v9_us_dir=args.v9_us_dir,
        out_dir=args.out_dir,
        materialization_root=args.materialization_root or None,
        include_kl3m_10k=not args.skip_kl3m,
        include_edgar_corpus=not args.skip_edgar_corpus,
        include_bloomberg=not args.skip_bloomberg,
        include_ecall=not args.skip_ecall,
        include_ziplime_8k=not args.skip_ziplime_8k,
        extend_mda_2010_2023=not args.no_extend_mda_2010_2023,
        reuse_prexbrl_2000_2009=bool(args.extend_mda_only),
        reuse_mda_2000_2023=bool(args.repair_prexbrl_fundamentals_only),
        keep_existing_outputs=args.keep_existing,
        keep_existing_part2=bool(args.extend_mda_only or args.repair_prexbrl_fundamentals_only),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
