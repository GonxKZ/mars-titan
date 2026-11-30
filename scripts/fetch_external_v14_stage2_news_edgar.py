"""Stage 2 real-data harvester for ``external_v14`` (pre-2024 strictly sealed).

Acquires, stream-processes, strictly seals (``< 2024-01-01`` on BOTH event date and
publication/filing/acceptance/release timestamp), and verifies SHA-256 integrity for:

1. ``edgar_xbrl_carry/`` — Official SEC EDGAR bulk ``companyfacts.zip`` + ``submissions.zip``
   streamed directly from ZIP in Python (NEVER unpacking ~33 GB raw JSON to disk; raw ZIPs
   deleted immediately after sealed parquet verification). Produces:
   - ``cik_ticker_map.parquet`` (active & delisted pre-2024 CIKs + SIC/exchanges/formerNames)
   - ``edgar_filings_2000_2023.parquet`` (8-K/10-K/10-Q/20-F/40-F/6-K/DEF14A/SC13D-G 1994-2023)
   - ``us_pit_carry_facts.parquet`` (PIT Shares, Divs, Buybacks, NI, Equity, Rev, OCF, Assets, Debt)
2. ``us_sec_8k/`` — ``ZipLime/sec-8k-events`` (8 configs: filings, items, earnings_8k,
   management_events, auditor_events, restatement_events, amendment_links, entity_map;
   skips 2026+ documents/exhibits; strictly sealed ``knowledge_date < 2024-01-01T00:00:00Z``).
3. ``us_news_benzinga/`` — ``ashraq/financial-news`` +
   ``khaihernlow/massive-stock-news-analysis-db-for-nlpbacktests`` (``2009-01-01 <= date < 2024``,
   deduplicated) + ``luckycat37/financial-news-dataset`` (Yahoo 2017-2023, ``< 2024-01-01``).
4. ``us_earnings_calls/`` — ``RudrakshNanavaty/earnings-call-data`` (STRICT allowlist dropping ALL
   ``y_*``, ``d_plus_*``, ``next_qtr*``, ``move_*``, ``gap_open_*``, ``volume_surge_*``,
   ``sentiment_label``, and non-PIT ``xbrl_*`` cols on read; strictly ``< 2024-01-01``;
   retains ``earnings_transcript``, ``press_release_8k_body``, ``press_release_ex991`` + metadata).
5. ``us_fomc/`` — Complete FOMC 1976-2023: ``vtasca/fomc-statements-minutes`` (sealed on
   ``Release Date < 2024-01-01``), ``brishen/fomc-meeting-transcripts``, ``ZipLime/fomc-events``,
   and GitHub ``fomc/statements``.
6. ``us_gdelt_1979_2013/`` — ``GDELT 1.0`` streamed directly from ZIP without unpacking:
   ``GDELT.MASTERREDUCEDV2.1979-2013.zip`` (daily macro/geopolitical event counts & Goldstein
   1979-2013) + annual full-schema ``2000.zip..2005.zip`` (daily AvgTone, Goldstein, NumMentions
   across GLOBAL/USA/CHN/BUS_FIN closing the 2000-2006 gap).
7. ``cn_news_chfinann_dojo/`` — ``dolphin-zs/Doc2EDAG`` (ChFinAnn 2008-2018) +
   ``AlphaDojo/dojo_stock_news`` (strictly sealed ``publish_date < 2024-01-01``).
8. ``cn_eastmoney_reports/`` — Eastmoney Industry (``qType=1``) + Macro (``qType=3``) research
   reports (2017-01-01..2023-12-31, polite pacing, month-by-month resumable).

Usage:
    /usr/bin/python3 scripts/fetch_external_v14_stage2_news_edgar.py --all
    /usr/bin/python3 scripts/fetch_external_v14_stage2_news_edgar.py --only edgar sec8k
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import fcntl
import hashlib
import io
import itertools
import json
import lzma
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_external_v13_common import (  # noqa: E402
    SEAL_ISO,
    SealViolation,
    sha256_file,
    utc_now_iso,
    write_json_atomic,
    write_text_atomic,
)

DEFAULT_ROOT = Path.home() / ".local" / "state" / "mars-titan" / "external_v14"
SEC_USER_AGENT = "MARS-TITAN-Research academic-research@titans-ia.org"
WEB_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
SEAL_TS_UTC = pd.Timestamp("2024-01-01T00:00:00Z")
SEAL_TS_NAIVE = pd.Timestamp("2024-01-01T00:00:00")
ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
YYYYMMDD_RE = re.compile(r"(19\d{2}|20\d{2})(\d{2})(\d{2})")

STAGE2_SUBDIRS = (
    "edgar_xbrl_carry",
    "us_sec_8k",
    "us_news_benzinga",
    "us_earnings_calls",
    "us_fomc",
    "us_gdelt_1979_2013",
    "cn_news_chfinann_dojo",
    "cn_eastmoney_reports",
)

# Comprehensive curated SEC XBRL concept map for US PIT Equity Carry & Fundamentals
XBRL_CONCEPT_GROUPS: dict[tuple[str, str], str] = {
    # Shares Outstanding
    ("dei", "EntityCommonStockSharesOutstanding"): "shares_out",
    ("us-gaap", "CommonStockSharesOutstanding"): "shares_out",
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"): "shares_basic",
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"): "shares_diluted",
    ("us-gaap", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted"): "shares_basic",
    ("ifrs-full", "NumberOfSharesIssued"): "shares_out",
    ("ifrs-full", "WeightedAverageShares"): "shares_basic",
    # Dividends Paid / Declared / Per Share
    ("us-gaap", "PaymentsOfDividendsCommonStock"): "dividends_paid",
    ("us-gaap", "PaymentsOfDividends"): "dividends_paid",
    ("us-gaap", "PaymentsOfOrdinaryDividends"): "dividends_paid",
    ("us-gaap", "DividendsCommonStockCash"): "dividends_declared",
    ("us-gaap", "DividendsCommonStock"): "dividends_declared",
    ("us-gaap", "DividendsCash"): "dividends_declared",
    ("us-gaap", "CommonStockDividendsPerShareDeclared"): "dividends_per_share",
    ("us-gaap", "CommonStockDividendsPerShareCashPaid"): "dividends_per_share",
    ("ifrs-full", "DividendsPaid"): "dividends_paid",
    ("ifrs-full", "DividendsPaidClassifiedAsFinancingActivities"): "dividends_paid",
    ("ifrs-full", "DividendsRecognisedAsDistributionsToOwnersPerShare"): "dividends_per_share",
    # Share Repurchases & Issuance (for Net Buyback Yield / Shareholder Yield / Net Share Issues)
    ("us-gaap", "PaymentsForRepurchaseOfCommonStock"): "share_repurchases",
    ("us-gaap", "PaymentsForRepurchaseOfEquity"): "share_repurchases",
    ("us-gaap", "StockRepurchasedDuringPeriodValue"): "share_repurchases",
    ("us-gaap", "StockRepurchasedAndRetiredDuringPeriodValue"): "share_repurchases",
    ("us-gaap", "TreasuryStockValueAcquiredCostMethod"): "share_repurchases",
    ("us-gaap", "StockRepurchasedDuringPeriodShares"): "share_repurchases_shares",
    ("us-gaap", "ProceedsFromIssuanceOfCommonStock"): "share_issuance",
    ("us-gaap", "ProceedsFromIssuanceOrSaleOfEquity"): "share_issuance",
    ("us-gaap", "ProceedsFromStockOptionsExercised"): "share_issuance",
    ("ifrs-full", "PaymentsToAcquireOrRedeemEntitysShares"): "share_repurchases",
    ("ifrs-full", "ProceedsFromIssuingShares"): "share_issuance",
    # Net Income & Profitability (E/P, ROE, QMJ)
    ("us-gaap", "NetIncomeLoss"): "net_income",
    ("us-gaap", "ProfitLoss"): "net_income",
    ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"): "net_income",
    ("us-gaap", "IncomeLossFromContinuingOperations"): "net_income_cont",
    ("ifrs-full", "ProfitLoss"): "net_income",
    ("ifrs-full", "ProfitLossAttributableToOwnersOfParent"): "net_income",
    ("us-gaap", "OperatingIncomeLoss"): "operating_income",
    ("ifrs-full", "ProfitLossFromOperatingActivities"): "operating_income",
    ("us-gaap", "GrossProfit"): "gross_profit",
    ("ifrs-full", "GrossProfit"): "gross_profit",
    ("us-gaap", "EarningsPerShareBasic"): "eps_basic",
    ("us-gaap", "EarningsPerShareDiluted"): "eps_diluted",
    ("ifrs-full", "BasicEarningsLossPerShare"): "eps_basic",
    ("ifrs-full", "DilutedEarningsLossPerShare"): "eps_diluted",
    # Book Equity (B/P, ROE)
    ("us-gaap", "StockholdersEquity"): "book_equity",
    (
        "us-gaap",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ): "book_equity",
    ("us-gaap", "CommonStockholdersEquity"): "book_equity",
    ("us-gaap", "PreferredStockValue"): "preferred_stock",
    ("us-gaap", "RetainedEarningsAccumulatedDeficit"): "retained_earnings",
    ("ifrs-full", "Equity"): "book_equity",
    ("ifrs-full", "EquityAttributableToOwnersOfParent"): "book_equity",
    # Revenue (S/P, GP/A)
    ("us-gaap", "Revenues"): "revenue",
    ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"): "revenue",
    ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"): "revenue",
    ("us-gaap", "SalesRevenueNet"): "revenue",
    ("us-gaap", "SalesRevenueGoodsNet"): "revenue",
    ("us-gaap", "SalesRevenueServicesNet"): "revenue",
    ("us-gaap", "InterestAndDividendIncomeOperating"): "revenue",
    ("ifrs-full", "Revenue"): "revenue",
    # Operating Cash Flow & CapEx (CF/P, FCF/P, Accruals)
    ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"): "ocf",
    ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"): "ocf",
    ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"): "ocf",
    ("us-gaap", "PaymentsToAcquirePropertyPlantAndEquipment"): "capex",
    ("us-gaap", "PaymentsToAcquireProductiveAssets"): "capex",
    ("ifrs-full", "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"): "capex",
    # Assets, Liabilities, Debt, Cash (IA = Asset Growth, Leverage, Cash)
    ("us-gaap", "Assets"): "assets",
    ("ifrs-full", "Assets"): "assets",
    ("us-gaap", "AssetsCurrent"): "assets_current",
    ("us-gaap", "Liabilities"): "liabilities",
    ("ifrs-full", "Liabilities"): "liabilities",
    ("us-gaap", "LiabilitiesCurrent"): "liabilities_current",
    ("us-gaap", "LongTermDebt"): "long_term_debt",
    ("us-gaap", "LongTermDebtNoncurrent"): "long_term_debt",
    ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"): "long_term_debt",
    ("us-gaap", "ShortTermBorrowings"): "short_term_debt",
    ("us-gaap", "DebtCurrent"): "short_term_debt",
    ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"): "cash",
    ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"): "cash",
    ("ifrs-full", "CashAndCashEquivalents"): "cash",
    ("us-gaap", "DepreciationDepletionAndAmortization"): "dda",
    ("us-gaap", "DepreciationAndAmortization"): "dda",
}

EDGAR_KEEP_FORMS = frozenset(
    {
        "8-K",
        "8-K/A",
        "10-K",
        "10-K/A",
        "10-KSB",
        "10-KSB/A",
        "10-Q",
        "10-Q/A",
        "10-QSB",
        "10-QSB/A",
        "20-F",
        "20-F/A",
        "40-F",
        "40-F/A",
        "6-K",
        "6-K/A",
        "DEF 14A",
        "DEFA14A",
        "SC 13D",
        "SC 13D/A",
        "SC 13G",
        "SC 13G/A",
        "S-1",
        "S-1/A",
        "424B4",
    }
)

EARNINGS_SAFE_COLS = frozenset(
    {
        "episode_id",
        "symbol",
        "company_name",
        "company_id",
        "year",
        "quarter",
        "date",
        "earnings_date",
        "sector",
        "earnings_transcript",
        "press_release_8k_body",
        "press_release_ex991",
        "press_release_ex992",
        "press_release_sources",
        "guidance_mentioned",
        "beat_mentioned",
        "accession_number",
        "accession_no",
        "cik",
        "filing_date",
        "report_date",
        "accepted_at",
        "form",
        "item_code",
        "source",
        "url",
    }
)

EARNINGS_FORBIDDEN_SUBSTRINGS = (
    "y_",
    "d_plus_",
    "next_qtr",
    "move_",
    "gap_open",
    "volume_surge",
    "sentiment_label",
    "future_",
    "fwd_",
    "target",
    "label",
    "ret_",
    "return_",
    "xbrl_",
)


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.UTC).strftime("%H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def write_parquet_atomic(table: pa.Table | pd.DataFrame, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    if isinstance(table, pd.DataFrame):
        pa_tbl = pa.Table.from_pandas(table, preserve_index=False)
    else:
        pa_tbl = table
    pq.write_table(pa_tbl, tmp, compression="zstd", compression_level=3)
    os.replace(tmp, dest)


def curl_download(
    url: str, dest: Path, user_agent: str = WEB_USER_AGENT, expected_md5: str | None = None
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.exists() and dest.stat().st_size > 0:
        if expected_md5:
            h = hashlib.md5()
            with dest.open("rb") as f:
                while b := f.read(1 << 20):
                    h.update(b)
            if h.hexdigest() == expected_md5:
                return dest
            dest.unlink()
        else:
            return dest
    for attempt in range(6):
        cmd = [
            "curl",
            "-4",
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--retry",
            "4",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "30",
            "--max-time",
            "1200",
            "-C",
            "-",
            "-A",
            user_agent,
            "-o",
            str(part),
            url,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            if expected_md5:
                h = hashlib.md5()
                with part.open("rb") as f:
                    while b := f.read(1 << 20):
                        h.update(b)
                if h.hexdigest() != expected_md5:
                    part.unlink(missing_ok=True)
                    log(f"MD5 mismatch on {url} (attempt {attempt + 1}), retrying...")
                    time.sleep(2 * (attempt + 1))
                    continue
            os.replace(part, dest)
            return dest
        # If HTTP 416 (range error), restart clean
        if "416" in res.stderr:
            part.unlink(missing_ok=True)
        log(f"curl retry {attempt + 1} for {url}: rc={res.returncode} {res.stderr.strip()[:200]}")
        time.sleep(min(30, 3 * (attempt + 1)))
    raise RuntimeError(f"Failed to download {url}")


def valid_pre2024_iso_date(val: Any) -> str | None:
    if not val or not isinstance(val, str):
        return None
    m = ISO_DATE_RE.match(val.strip())
    if not m:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y < 1900 or y >= 2024 or not (1 <= mo <= 12) or not (1 <= d <= 31):
        return None
    try:
        dt.date(y, mo, d)
    except ValueError:
        return None
    return f"{y:04d}-{mo:02d}-{d:02d}"


def _parse_ts_utc_series(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


# ---------------------------------------------------------------------------
# 1. SEC EDGAR BULK STREAMING (companyfacts.zip + submissions.zip)
# ---------------------------------------------------------------------------


def _process_companyfacts_shard(
    args: tuple[str, list[str]],
) -> tuple[dict[str, list[Any]], int, int]:
    zip_path, names = args
    cols: dict[str, list[Any]] = {
        "cik": [],
        "taxonomy": [],
        "tag": [],
        "concept_group": [],
        "unit": [],
        "start": [],
        "end": [],
        "filed": [],
        "val": [],
        "accn": [],
        "form": [],
        "fy": [],
        "fp": [],
        "frame": [],
    }
    n_ciks = 0
    n_dropped_post2024 = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in names:
            try:
                raw = zf.read(name)
                data = json.loads(raw)
            except Exception:
                continue
            cik_raw = data.get("cik")
            if cik_raw is None:
                m = re.search(r"CIK(\d+)\.json", name)
                if not m:
                    continue
                cik_int = int(m.group(1))
            else:
                try:
                    cik_int = int(cik_raw)
                except (TypeError, ValueError):
                    continue
            facts = data.get("facts")
            if not isinstance(facts, dict):
                continue
            kept_any = False
            for tax, tags_dict in facts.items():
                if not isinstance(tags_dict, dict):
                    continue
                for tag, tag_obj in tags_dict.items():
                    grp = XBRL_CONCEPT_GROUPS.get((tax, tag))
                    if grp is None:
                        continue
                    units = tag_obj.get("units")
                    if not isinstance(units, dict):
                        continue
                    for unit_name, items in units.items():
                        if not isinstance(items, list):
                            continue
                        for obs in items:
                            filed_raw = obs.get("filed")
                            end_raw = obs.get("end")
                            filed = valid_pre2024_iso_date(filed_raw)
                            end = valid_pre2024_iso_date(end_raw)
                            if filed is None or end is None:
                                if filed_raw and isinstance(filed_raw, str) and filed_raw >= "2024":
                                    n_dropped_post2024 += 1
                                continue
                            start_raw = obs.get("start")
                            start: str | None = None
                            if start_raw:
                                start = valid_pre2024_iso_date(start_raw)
                                if start is None or start > end:
                                    continue
                            val_raw = obs.get("val")
                            if val_raw is None or isinstance(val_raw, bool):
                                continue
                            try:
                                val_f = float(val_raw)
                            except (TypeError, ValueError):
                                continue
                            if not math.isfinite(val_f):
                                continue
                            fy_raw = obs.get("fy")
                            try:
                                fy_i = int(fy_raw) if fy_raw is not None else None
                            except (TypeError, ValueError):
                                fy_i = None
                            if fy_i is not None and fy_i > 2024:
                                # Guard malformed future fiscal years
                                fy_i = None
                            cols["cik"].append(cik_int)
                            cols["taxonomy"].append(tax)
                            cols["tag"].append(tag)
                            cols["concept_group"].append(grp)
                            cols["unit"].append(str(unit_name))
                            cols["start"].append(start)
                            cols["end"].append(end)
                            cols["filed"].append(filed)
                            cols["val"].append(val_f)
                            cols["accn"].append(str(obs.get("accn") or ""))
                            cols["form"].append(str(obs.get("form") or ""))
                            cols["fy"].append(fy_i)
                            fp_val = obs.get("fp")
                            cols["fp"].append(str(fp_val) if fp_val is not None else None)
                            fr_val = obs.get("frame")
                            cols["frame"].append(str(fr_val) if fr_val is not None else None)
                            kept_any = True
            if kept_any:
                n_ciks += 1
    return cols, n_ciks, n_dropped_post2024


def _extract_filings_arrays(
    cik_int: int,
    block: dict[str, Any],
    filings_cols: dict[str, list[Any]],
) -> tuple[str | None, str | None, int, int, int, int, str | None, str | None, str | None]:
    accns = block.get("accessionNumber") or []
    fdates = block.get("filingDate") or []
    rdates = block.get("reportDate") or []
    adts = block.get("acceptanceDateTime") or []
    forms = block.get("form") or []
    items_list = block.get("items") or []
    pdocs = block.get("primaryDocument") or []
    n = min(len(accns), len(fdates), len(forms))
    min_fd: str | None = None
    max_fd: str | None = None
    n_pre = 0
    n_8k = 0
    n_10k = 0
    n_10q = 0
    last_8k: str | None = None
    last_10k: str | None = None
    last_10q: str | None = None
    for i in range(n):
        fd = valid_pre2024_iso_date(fdates[i])
        if fd is None:
            continue
        adt_raw = adts[i] if i < len(adts) else None
        adt_clean: str | None = None
        if adt_raw and isinstance(adt_raw, str):
            adt_s = adt_raw.strip()
            if len(adt_s) >= 10:
                if adt_s[:10] >= "2024-01-01":
                    continue
                if valid_pre2024_iso_date(adt_s[:10]) is not None:
                    adt_clean = adt_s
        n_pre += 1
        if min_fd is None or fd < min_fd:
            min_fd = fd
        if max_fd is None or fd > max_fd:
            max_fd = fd
        form = str(forms[i] or "").strip()
        if form in ("8-K", "8-K/A"):
            n_8k += 1
            if last_8k is None or fd > last_8k:
                last_8k = fd
        elif form in ("10-K", "10-K/A", "10-KSB", "20-F", "40-F"):
            n_10k += 1
            if last_10k is None or fd > last_10k:
                last_10k = fd
        elif form in ("10-Q", "10-Q/A", "10-QSB"):
            n_10q += 1
            if last_10q is None or fd > last_10q:
                last_10q = fd
        if fd >= "1994-01-01" and form in EDGAR_KEEP_FORMS:
            rd_raw = rdates[i] if i < len(rdates) else None
            rd = valid_pre2024_iso_date(rd_raw) if rd_raw else None
            it_raw = items_list[i] if i < len(items_list) else None
            if isinstance(it_raw, list):
                it_str = ",".join(str(x) for x in it_raw) if it_raw else None
            elif it_raw:
                it_str = str(it_raw)
            else:
                it_str = None
            pdoc = str(pdocs[i]) if i < len(pdocs) and pdocs[i] else None
            filings_cols["cik"].append(cik_int)
            filings_cols["accession_number"].append(str(accns[i]))
            filings_cols["form"].append(form)
            filings_cols["filing_date"].append(fd)
            filings_cols["report_date"].append(rd)
            filings_cols["acceptance_datetime"].append(adt_clean)
            filings_cols["items"].append(it_str)
            filings_cols["primary_document"].append(pdoc)
    return min_fd, max_fd, n_pre, n_8k, n_10k, n_10q, last_8k, last_10k, last_10q


def _process_submissions_shard(
    args: tuple[str, list[tuple[str, list[str]]]],
) -> tuple[dict[str, list[Any]], dict[str, list[Any]]]:
    zip_path, groups = args
    entity_cols: dict[str, list[Any]] = {
        "cik": [],
        "name": [],
        "entity_type": [],
        "sic": [],
        "sic_description": [],
        "tickers": [],
        "exchanges": [],
        "ein": [],
        "category": [],
        "state_of_incorporation": [],
        "fiscal_year_end": [],
        "former_names_pre2024_json": [],
        "first_filing_date_pre2024": [],
        "last_filing_date_pre2024": [],
        "n_filings_pre2024": [],
        "n_8k_pre2024": [],
        "n_10k_pre2024": [],
        "n_10q_pre2024": [],
        "last_8k_date_pre2024": [],
        "last_10k_date_pre2024": [],
        "last_10q_date_pre2024": [],
    }
    filings_cols: dict[str, list[Any]] = {
        "cik": [],
        "accession_number": [],
        "form": [],
        "filing_date": [],
        "report_date": [],
        "acceptance_datetime": [],
        "items": [],
        "primary_document": [],
    }
    with zipfile.ZipFile(zip_path, "r") as zf:
        for primary_name, overflow_names in groups:
            try:
                data = json.loads(zf.read(primary_name))
            except Exception:
                continue
            cik_raw = data.get("cik")
            if cik_raw is None:
                m = re.search(r"CIK(\d+)\.json", primary_name)
                if not m:
                    continue
                cik_int = int(m.group(1))
            else:
                try:
                    cik_int = int(cik_raw)
                except (TypeError, ValueError):
                    continue

            blocks: list[dict[str, Any]] = []
            recent = (data.get("filings") or {}).get("recent")
            if isinstance(recent, dict):
                blocks.append(recent)
            for ov in overflow_names:
                try:
                    ov_data = json.loads(zf.read(ov))
                    if isinstance(ov_data, dict):
                        blocks.append(ov_data)
                except Exception:
                    continue

            min_fd: str | None = None
            max_fd: str | None = None
            n_pre = n_8k = n_10k = n_10q = 0
            last_8k = last_10k = last_10q = None
            for blk in blocks:
                b_min, b_max, b_pre, b_8k, b_10k, b_10q, b_l8k, b_l10k, b_l10q = (
                    _extract_filings_arrays(cik_int, blk, filings_cols)
                )
                n_pre += b_pre
                n_8k += b_8k
                n_10k += b_10k
                n_10q += b_10q
                if b_min and (min_fd is None or b_min < min_fd):
                    min_fd = b_min
                if b_max and (max_fd is None or b_max > max_fd):
                    max_fd = b_max
                if b_l8k and (last_8k is None or b_l8k > last_8k):
                    last_8k = b_l8k
                if b_l10k and (last_10k is None or b_l10k > last_10k):
                    last_10k = b_l10k
                if b_l10q and (last_10q is None or b_l10q > last_10q):
                    last_10q = b_l10q

            # Strictly exclude post-2024 newly created entities (zero pre-2024 filings)
            if n_pre == 0:
                continue

            # Seal formerNames strictly < 2024-01-01
            fnames_clean = []
            for fn in data.get("formerNames") or []:
                if not isinstance(fn, dict):
                    continue
                fn_from = valid_pre2024_iso_date(fn.get("from"))
                fn_to_raw = fn.get("to")
                fn_to = valid_pre2024_iso_date(fn_to_raw) if fn_to_raw else None
                if fn.get("from") and fn_from is None:
                    # Formed >= 2024-01-01 -> skip
                    continue
                fnames_clean.append({"name": fn.get("name"), "from": fn_from, "to": fn_to})

            tickers = [str(t).strip() for t in (data.get("tickers") or []) if t]
            exchanges = [str(e).strip() for e in (data.get("exchanges") or []) if e]

            entity_cols["cik"].append(cik_int)
            entity_cols["name"].append(str(data.get("name") or ""))
            entity_cols["entity_type"].append(str(data.get("entityType") or ""))
            entity_cols["sic"].append(str(data.get("sic") or ""))
            entity_cols["sic_description"].append(str(data.get("sicDescription") or ""))
            entity_cols["tickers"].append(",".join(tickers) if tickers else None)
            entity_cols["exchanges"].append(",".join(exchanges) if exchanges else None)
            entity_cols["ein"].append(str(data.get("ein") or "") or None)
            entity_cols["category"].append(str(data.get("category") or "") or None)
            entity_cols["state_of_incorporation"].append(
                str(data.get("stateOfIncorporation") or "") or None
            )
            entity_cols["fiscal_year_end"].append(str(data.get("fiscalYearEnd") or "") or None)
            entity_cols["former_names_pre2024_json"].append(
                json.dumps(fnames_clean, ensure_ascii=False) if fnames_clean else None
            )
            entity_cols["first_filing_date_pre2024"].append(min_fd)
            entity_cols["last_filing_date_pre2024"].append(max_fd)
            entity_cols["n_filings_pre2024"].append(n_pre)
            entity_cols["n_8k_pre2024"].append(n_8k)
            entity_cols["n_10k_pre2024"].append(n_10k)
            entity_cols["n_10q_pre2024"].append(n_10q)
            entity_cols["last_8k_date_pre2024"].append(last_8k)
            entity_cols["last_10k_date_pre2024"].append(last_10k)
            entity_cols["last_10q_date_pre2024"].append(last_10q)
    return entity_cols, filings_cols


def fetch_edgar(root: Path, workers: int = 10) -> None:
    out_dir = root / "edgar_xbrl_carry"
    tmp_dir = root / "_tmp" / "edgar"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    facts_out = out_dir / "us_pit_carry_facts.parquet"
    cik_out = out_dir / "cik_ticker_map.parquet"
    filings_out = out_dir / "edgar_filings_2000_2023.parquet"

    # 1A. companyfacts.zip -> us_pit_carry_facts.parquet
    if not facts_out.exists():
        cf_zip = tmp_dir / "companyfacts.zip"
        log("EDGAR: downloading companyfacts.zip (~1.33 GiB)...")
        curl_download(
            "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
            cf_zip,
            user_agent=SEC_USER_AGENT,
        )
        log(f"EDGAR: streaming companyfacts.zip ({cf_zip.stat().st_size / 1e9:.2f} GB) from zip...")
        with zipfile.ZipFile(cf_zip, "r") as zf:
            members = [n for n in zf.namelist() if n.endswith(".json")]
        log(f"EDGAR companyfacts: {len(members)} JSON members; parsing across {workers} workers...")
        chunk_sz = max(1, (len(members) + workers * 4 - 1) // (workers * 4))
        shards = [
            (str(cf_zip), members[i : i + chunk_sz]) for i in range(0, len(members), chunk_sz)
        ]

        schema = pa.schema(
            [
                ("cik", pa.int64()),
                ("taxonomy", pa.string()),
                ("tag", pa.string()),
                ("concept_group", pa.string()),
                ("unit", pa.string()),
                ("start", pa.string()),
                ("end", pa.string()),
                ("filed", pa.string()),
                ("val", pa.float64()),
                ("accn", pa.string()),
                ("form", pa.string()),
                ("fy", pa.int32()),
                ("fp", pa.string()),
                ("frame", pa.string()),
            ]
        )
        tables: list[pa.Table] = []
        tot_ciks = 0
        tot_dropped = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_companyfacts_shard, s) for s in shards]
            for fut in as_completed(futs):
                cols, nc, nd = fut.result()
                tot_ciks += nc
                tot_dropped += nd
                if cols["cik"]:
                    tables.append(pa.table(cols, schema=schema))
        full_tbl = pa.concat_tables(tables)
        df = full_tbl.to_pandas()
        before_dedup = len(df)
        df.drop_duplicates(
            subset=["cik", "taxonomy", "tag", "unit", "start", "end", "filed", "accn", "val"],
            inplace=True,
        )
        df.sort_values(
            ["cik", "concept_group", "tag", "end", "filed", "accn"], inplace=True, kind="mergesort"
        )
        # Mark earliest PIT filing per (cik, tag, unit, start, end)
        df["is_first_filed"] = ~df.duplicated(
            subset=["cik", "tag", "unit", "start", "end"], keep="first"
        )
        # Hard seal check
        if len(df) == 0 or df["filed"].max() >= SEAL_ISO or df["end"].max() >= SEAL_ISO:
            raise SealViolation(
                f"EDGAR companyfacts seal failed: "
                f"max filed={df['filed'].max()}, max end={df['end'].max()}"
            )
        write_parquet_atomic(df, facts_out)
        log(
            f"EDGAR companyfacts DONE: {len(df):,} rows (dedup from {before_dedup:,}), "
            f"{tot_ciks:,} CIKs, dropped {tot_dropped:,} post-2024 obs, "
            f"filed=[{df['filed'].min()}..{df['filed'].max()}], "
            f"size={facts_out.stat().st_size / 1048576:.1f} MiB"
        )
        del df, full_tbl, tables
        # Delete raw zip immediately after verification
        cf_zip.unlink(missing_ok=True)
        log("EDGAR: deleted raw companyfacts.zip (kept sealed parquet only).")
    else:
        log(f"EDGAR: {facts_out.name} already exists, skipping.")

    # 1B. submissions.zip -> cik_ticker_map.parquet + edgar_filings_2000_2023.parquet
    if not (cik_out.exists() and filings_out.exists()):
        sub_zip = tmp_dir / "submissions.zip"
        log("EDGAR: downloading submissions.zip (~1.47 GiB)...")
        curl_download(
            "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
            sub_zip,
            user_agent=SEC_USER_AGENT,
        )
        log(f"EDGAR: indexing submissions.zip ({sub_zip.stat().st_size / 1e9:.2f} GB) from zip...")
        with zipfile.ZipFile(sub_zip, "r") as zf:
            all_names = zf.namelist()
        primaries: dict[str, list[str]] = {}
        overflows: dict[str, list[str]] = defaultdict(list)
        for n in all_names:
            if not n.endswith(".json"):
                continue
            if "-submissions-" in n:
                prefix = n.split("-submissions-")[0] + ".json"
                overflows[prefix].append(n)
            else:
                primaries[n] = []
        groups = [(p, sorted(overflows.get(p, []))) for p in sorted(primaries.keys())]
        n_ov = sum(len(v) for _, v in groups)
        log(
            f"EDGAR submissions: {len(groups):,} primary CIK + "
            f"{n_ov:,} overflow files; streaming across {workers} workers..."
        )
        chunk_sz = max(1, (len(groups) + workers * 6 - 1) // (workers * 6))
        shards = [(str(sub_zip), groups[i : i + chunk_sz]) for i in range(0, len(groups), chunk_sz)]

        ent_schema = pa.schema(
            [
                ("cik", pa.int64()),
                ("name", pa.string()),
                ("entity_type", pa.string()),
                ("sic", pa.string()),
                ("sic_description", pa.string()),
                ("tickers", pa.string()),
                ("exchanges", pa.string()),
                ("ein", pa.string()),
                ("category", pa.string()),
                ("state_of_incorporation", pa.string()),
                ("fiscal_year_end", pa.string()),
                ("former_names_pre2024_json", pa.string()),
                ("first_filing_date_pre2024", pa.string()),
                ("last_filing_date_pre2024", pa.string()),
                ("n_filings_pre2024", pa.int32()),
                ("n_8k_pre2024", pa.int32()),
                ("n_10k_pre2024", pa.int32()),
                ("n_10q_pre2024", pa.int32()),
                ("last_8k_date_pre2024", pa.string()),
                ("last_10k_date_pre2024", pa.string()),
                ("last_10q_date_pre2024", pa.string()),
            ]
        )
        fil_schema = pa.schema(
            [
                ("cik", pa.int64()),
                ("accession_number", pa.string()),
                ("form", pa.string()),
                ("filing_date", pa.string()),
                ("report_date", pa.string()),
                ("acceptance_datetime", pa.string()),
                ("items", pa.string()),
                ("primary_document", pa.string()),
            ]
        )
        ent_tables: list[pa.Table] = []
        fil_tables: list[pa.Table] = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_process_submissions_shard, s) for s in shards]
            for fut in as_completed(futs):
                ec, fc = fut.result()
                if ec["cik"]:
                    ent_tables.append(pa.table(ec, schema=ent_schema))
                if fc["cik"]:
                    fil_tables.append(pa.table(fc, schema=fil_schema))
        ent_df = pa.concat_tables(ent_tables).to_pandas()
        ent_df.sort_values("cik", inplace=True)
        if ent_df["last_filing_date_pre2024"].max() >= SEAL_ISO:
            raise SealViolation(
                f"EDGAR cik_ticker_map seal failed: {ent_df['last_filing_date_pre2024'].max()}"
            )
        write_parquet_atomic(ent_df, cik_out)

        fil_df = pa.concat_tables(fil_tables).to_pandas()
        fil_df.drop_duplicates(subset=["cik", "accession_number", "form"], inplace=True)
        fil_df.sort_values(
            ["filing_date", "cik", "accession_number"], inplace=True, kind="mergesort"
        )
        if fil_df["filing_date"].max() >= SEAL_ISO:
            raise SealViolation(f"EDGAR filings seal failed: {fil_df['filing_date'].max()}")
        write_parquet_atomic(fil_df, filings_out)
        cik_mb = cik_out.stat().st_size / 1048576
        fil_mb = filings_out.stat().st_size / 1048576
        log(
            f"EDGAR submissions DONE: {len(ent_df):,} CIKs ({cik_mb:.1f} MiB), "
            f"{len(fil_df):,} filings 1994-2023 ({fil_mb:.1f} MiB), "
            f"max filing_date={fil_df['filing_date'].max()}"
        )
        del ent_df, fil_df, ent_tables, fil_tables
        sub_zip.unlink(missing_ok=True)
        log("EDGAR: deleted raw submissions.zip (kept sealed parquets only).")
    else:
        log("EDGAR: cik_ticker_map & filings already exist, skipping.")
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 2. US SEC 8-K EVENTS (ZipLime/sec-8k-events)
# ---------------------------------------------------------------------------


def fetch_sec8k(root: Path) -> None:
    out_dir = root / "us_sec_8k"
    tmp_dir = root / "_tmp" / "sec8k"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        "filings",
        "items",
        "earnings_8k",
        "management_events",
        "auditor_events",
        "restatement_events",
        "amendment_links",
        "entity_map",
    ]
    if all((out_dir / f"{c}.parquet").exists() for c in configs):
        log("ZipLime/sec-8k-events: all 8 configs already sealed, skipping.")
        return

    api = HfApi()
    info = api.dataset_info("ZipLime/sec-8k-events")
    by_cfg: dict[str, list[str]] = defaultdict(list)
    for s in info.siblings:
        parts = s.rfilename.split("/")
        if (
            len(parts) == 3
            and parts[0] == "data"
            and parts[1] in configs
            and parts[2].endswith(".parquet")
        ):
            by_cfg[parts[1]].append(s.rfilename)

    pre2024_ciks: set[str] = set()
    # Process filings first so entity_map can restrict null-valid_from CIKs to pre-2024 filers
    for cfg in configs:
        dest = out_dir / f"{cfg}.parquet"
        if dest.exists():
            if cfg == "filings":
                t = pq.read_table(dest, columns=["cik"])
                pre2024_ciks = set(t["cik"].to_pylist())
            log(f"sec8k/{cfg}: already exists, skipping.")
            continue
        files = sorted(by_cfg[cfg])
        log(f"sec8k/{cfg}: downloading {len(files)} parquet file(s)...")
        dfs: list[pd.DataFrame] = []
        for rf in files:
            local = Path(
                hf_hub_download(
                    "ZipLime/sec-8k-events", rf, repo_type="dataset", local_dir=str(tmp_dir)
                )
            )
            df = pd.read_parquet(local)
            # Drop scraper-audit timestamps that reflect 2026 build time
            for drop_c in ("ingested_at", "first_seen_at"):
                if drop_c in df.columns:
                    df.drop(columns=[drop_c], inplace=True)

            if cfg == "amendment_links":
                akd = _parse_ts_utc_series(df["amendment_knowledge_date"])
                okd = _parse_ts_utc_series(df["original_knowledge_date"])
                mask = akd.notna() & (akd < SEAL_TS_UTC) & okd.notna() & (okd < SEAL_TS_UTC)
                df = df.loc[mask].copy()
            elif cfg == "entity_map":
                vf = pd.to_datetime(df["valid_from"], errors="coerce")
                # Exclude entities whose ticker validity started >= 2024-01-01
                keep = (vf.notna() & (vf < SEAL_TS_NAIVE)) | (
                    vf.isna() & df["cik"].isin(pre2024_ciks)
                )
                df = df.loc[keep].copy()
                # Clamp valid_to >= 2024-01-01 to NaT (not known as of 2023-12-31)
                vt_f = pd.to_datetime(df["valid_to"], errors="coerce")
                df.loc[vt_f >= SEAL_TS_NAIVE, "valid_to"] = pd.NaT
            else:
                kd = _parse_ts_utc_series(df["knowledge_date"])
                mask = kd.notna() & (kd < SEAL_TS_UTC)
                for col in ("accepted_at",):
                    if col in df.columns:
                        ts = _parse_ts_utc_series(df[col])
                        mask &= ts.isna() | (ts < SEAL_TS_UTC)
                for col in ("filing_date", "event_date", "report_date"):
                    if col in df.columns:
                        dcol = pd.to_datetime(df[col], utc=True, errors="coerce")
                        mask &= dcol.isna() | (dcol < SEAL_TS_UTC)
                df = df.loc[mask].copy()
                # Null out next_regular_session_open if >= 2024-01-01 (e.g. 2023-12-29 AH)
                if "next_regular_session_open" in df.columns:
                    nrs = _parse_ts_utc_series(df["next_regular_session_open"])
                    df.loc[nrs >= SEAL_TS_UTC, "next_regular_session_open"] = pd.NaT
                if "accepted_at_et" in df.columns:
                    aet = pd.to_datetime(df["accepted_at_et"], errors="coerce")
                    df = df.loc[aet.isna() | (aet < SEAL_TS_NAIVE)].copy()
            if len(df) > 0:
                dfs.append(df)
            # Remove downloaded raw shard right away to keep zero post-2024 raw files
            local.unlink(missing_ok=True)
        out_df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        if cfg == "filings" and len(out_df) > 0:
            pre2024_ciks = set(out_df["cik"].dropna().astype(str))
        write_parquet_atomic(out_df, dest)
        log(f"sec8k/{cfg}: sealed {len(out_df):,} rows -> {dest.stat().st_size / 1048576:.1f} MiB")
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. US NEWS BENZINGA / PARTNER / LUCKYCAT37 YAHOO
# ---------------------------------------------------------------------------


def fetch_benzinga_and_yahoo(root: Path) -> None:
    out_dir = root / "us_news_benzinga"
    tmp_dir = root / "_tmp" / "benzinga"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    dedup_out = out_dir / "us_news_benzinga_partner_dedup_2009_2023.parquet"
    yahoo_out = out_dir / "luckycat37_yahoo_2017_2023.parquet"

    if not dedup_out.exists():
        log("us_news_benzinga: downloading ashraq/financial-news + khaihernlow Benzinga...")
        ash_path = Path(
            hf_hub_download(
                "ashraq/financial-news",
                "data/train-00000-of-00001-8ec327f23bbe0948.parquet",
                repo_type="dataset",
                local_dir=str(tmp_dir / "ashraq"),
            )
        )
        df_ash = pd.read_parquet(ash_path)
        df_ash["source_dataset"] = "ashraq/financial-news"
        df_ash = df_ash[["stock", "date", "headline", "publisher", "url", "source_dataset"]]

        khai_path = Path(
            hf_hub_download(
                "khaihernlow/massive-stock-news-analysis-db-for-nlpbacktests",
                "data/raw_analyst_ratings.jsonl",
                repo_type="dataset",
                local_dir=str(tmp_dir / "khaihernlow"),
            )
        )
        log("us_news_benzinga: streaming khaihernlow JSONL...")
        rows_stock: list[str] = []
        rows_date: list[str] = []
        rows_head: list[str] = []
        rows_pub: list[str] = []
        rows_url: list[str] = []
        with khai_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows_stock.append(str(rec.get("stock") or ""))
                rows_date.append(str(rec.get("date") or ""))
                rows_head.append(str(rec.get("headline") or ""))
                rows_pub.append(str(rec.get("publisher") or ""))
                rows_url.append(str(rec.get("url") or ""))
        df_khai = pd.DataFrame(
            {
                "stock": rows_stock,
                "date": rows_date,
                "headline": rows_head,
                "publisher": rows_pub,
                "url": rows_url,
                "source_dataset": "khaihernlow/massive-stock-news-analysis-db-for-nlpbacktests",
            }
        )
        df = pd.concat([df_ash, df_khai], ignore_index=True)
        raw_total = len(df)
        ts = pd.to_datetime(df["date"], utc=True, errors="coerce", format="mixed")
        df["published_at_utc"] = ts
        df["date_str"] = ts.dt.strftime("%Y-%m-%d")
        mask = ts.notna() & (ts >= pd.Timestamp("2009-01-01T00:00:00Z")) & (ts < SEAL_TS_UTC)
        df = df.loc[mask].copy()
        df["stock"] = df["stock"].astype(str).str.strip().str.upper()
        df["headline"] = df["headline"].astype(str).str.strip()
        df = df.loc[(df["stock"] != "") & (df["headline"] != "")].copy()
        # Deduplicate cleanly on (stock, date_str, normalized_headline)
        df["_norm_hl"] = df["headline"].str.lower().str.replace(r"\s+", " ", regex=True)
        # Prefer khaihernlow when timestamps carry exact HH:MM:SS over ashraq midnight timestamps
        df["_has_time"] = (df["published_at_utc"].dt.hour != 0) | (
            df["published_at_utc"].dt.minute != 0
        )
        df.sort_values(
            ["stock", "date_str", "_norm_hl", "_has_time"],
            ascending=[True, True, True, False],
            inplace=True,
        )
        df.drop_duplicates(subset=["stock", "date_str", "_norm_hl"], keep="first", inplace=True)
        df.drop(columns=["_norm_hl", "_has_time", "date"], inplace=True)
        df.sort_values(["published_at_utc", "stock"], inplace=True, kind="mergesort")
        if df["published_at_utc"].max() >= SEAL_TS_UTC:
            raise SealViolation(f"Benzinga/partner seal failed: {df['published_at_utc'].max()}")
        write_parquet_atomic(df, dedup_out)
        d_min, d_max = df["date_str"].min(), df["date_str"].max()
        log(
            f"us_news_benzinga DONE: {len(df):,} dedup rows (from {raw_total:,} raw), "
            f"tickers={df['stock'].nunique():,}, range=[{d_min}..{d_max}], "
            f"size={dedup_out.stat().st_size / 1048576:.1f} MiB"
        )
        del df, df_ash, df_khai
        shutil.rmtree(tmp_dir / "ashraq", ignore_errors=True)
        shutil.rmtree(tmp_dir / "khaihernlow", ignore_errors=True)
    else:
        log("us_news_benzinga: dedup benzinga/partner already exists, skipping.")

    # luckycat37/financial-news-dataset (2017..2023 Yahoo Finance full articles)
    if not yahoo_out.exists():
        log("luckycat37/financial-news-dataset: downloading 2017-2023 .json.xz archives...")
        records: list[dict[str, Any]] = []
        for yr in range(2017, 2024):
            rf = f"{yr}_processed.json.xz"
            local = Path(
                hf_hub_download(
                    "luckycat37/financial-news-dataset",
                    rf,
                    repo_type="dataset",
                    local_dir=str(tmp_dir / "luckycat"),
                )
            )
            with lzma.open(local, "rt", encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            if isinstance(data, dict):
                items = list(data.values())
            elif isinstance(data, list):
                items = data
            else:
                items = []
            for rec in items:
                if not isinstance(rec, dict):
                    continue
                dp = rec.get("date_publish") or rec.get("date") or rec.get("published_at")
                if not dp:
                    continue
                dp_s = str(dp).strip()
                # Strict pre-2024 check
                ts_val = pd.to_datetime(dp_s, utc=True, errors="coerce")
                if (
                    pd.isna(ts_val)
                    or ts_val >= SEAL_TS_UTC
                    or ts_val < pd.Timestamp("2016-01-01T00:00:00Z")
                ):
                    continue
                mc = rec.get("mentioned_companies")
                if isinstance(mc, (list, dict)):
                    mc_str = json.dumps(mc, ensure_ascii=False)
                elif mc is None:
                    mc_str = None
                else:
                    mc_str = str(mc)
                records.append(
                    {
                        "date_publish_utc": ts_val,
                        "date_str": ts_val.strftime("%Y-%m-%d"),
                        "source_year_file": yr,
                        "title": str(rec.get("title") or "").strip(),
                        "description": str(rec.get("description") or "").strip() or None,
                        "maintext": str(rec.get("maintext") or rec.get("text") or "").strip()
                        or None,
                        "source_domain": str(rec.get("source_domain") or "").strip() or None,
                        "url": str(rec.get("url") or "").strip() or None,
                        "language": str(rec.get("language") or "").strip() or None,
                        "mentioned_companies": mc_str,
                    }
                )
            local.unlink(missing_ok=True)
        df_y = pd.DataFrame(records)
        before = len(df_y)
        df_y.drop_duplicates(subset=["date_str", "title", "url"], keep="first", inplace=True)
        df_y.sort_values(["date_publish_utc", "title"], inplace=True, kind="mergesort")
        if len(df_y) == 0 or df_y["date_publish_utc"].max() >= SEAL_TS_UTC:
            mx_y = df_y["date_publish_utc"].max() if len(df_y) else None
            raise SealViolation(f"luckycat37 seal failed: max={mx_y}")
        write_parquet_atomic(df_y, yahoo_out)
        log(
            f"luckycat37 Yahoo DONE: {len(df_y):,} rows (from {before:,}), "
            f"range=[{df_y['date_str'].min()}..{df_y['date_str'].max()}], "
            f"size={yahoo_out.stat().st_size / 1048576:.1f} MiB"
        )
        del df_y, records
        shutil.rmtree(tmp_dir / "luckycat", ignore_errors=True)
    else:
        log("luckycat37 Yahoo already exists, skipping.")
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. US EARNINGS CALLS & 8-K PRESS RELEASES (RudrakshNanavaty/earnings-call-data)
# ---------------------------------------------------------------------------


def _is_safe_earnings_col(col: str) -> bool:
    cl = col.lower()
    if any(bad in cl for bad in EARNINGS_FORBIDDEN_SUBSTRINGS):
        return False
    return cl in EARNINGS_SAFE_COLS


def fetch_earnings_calls(root: Path) -> None:
    out_dir = root / "us_earnings_calls"
    tmp_dir = root / "_tmp" / "earnings"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("episodes.parquet", out_dir / "episodes_pre2024.parquet"),
        (
            "episodes_press_release_8k.parquet",
            out_dir / "episodes_press_release_8k_pre2024.parquet",
        ),
    ]
    if all(dst.exists() for _, dst in targets):
        log("us_earnings_calls: both sealed parquets already exist, skipping.")
        return

    for remote_name, dest in targets:
        if dest.exists():
            log(f"us_earnings_calls/{dest.name}: already exists, skipping.")
            continue
        log(f"us_earnings_calls: downloading {remote_name} into _tmp...")
        local = Path(
            hf_hub_download(
                "RudrakshNanavaty/earnings-call-data",
                remote_name,
                repo_type="dataset",
                local_dir=str(tmp_dir),
            )
        )
        pf = pq.ParquetFile(local)
        all_cols = list(pf.schema_arrow.names)
        keep_cols = [c for c in all_cols if _is_safe_earnings_col(c)]
        dropped_cols = [c for c in all_cols if c not in keep_cols]
        log(
            f"us_earnings_calls/{remote_name}: keeping {len(keep_cols)} safe cols "
            f"({keep_cols}), DROPPED {len(dropped_cols)} cols (incl. future/y_/d_plus/move)"
        )

        # Double-check zero forbidden columns in keep_cols
        for c in keep_cols:
            if any(bad in c.lower() for bad in EARNINGS_FORBIDDEN_SUBSTRINGS):
                raise RuntimeError(f"Forbidden leakage column survived filter: {c}")

        tbl = pq.read_table(local, columns=keep_cols)
        df = tbl.to_pandas()
        raw_n = len(df)
        mask = pd.Series(True, index=df.index)
        if "year" in df.columns:
            yr_num = pd.to_numeric(df["year"], errors="coerce")
            mask &= yr_num.notna() & (yr_num < 2024) & (yr_num >= 1995)
        if "earnings_date" in df.columns:
            ed = _parse_ts_utc_series(df["earnings_date"])
            mask &= ed.notna() & (ed < SEAL_TS_UTC)
        if "date" in df.columns:
            dt_c = _parse_ts_utc_series(df["date"])
            mask &= dt_c.isna() | (dt_c < SEAL_TS_UTC)
        for dcol in ("filing_date", "accepted_at", "report_date"):
            if dcol in df.columns:
                ts_c = _parse_ts_utc_series(df[dcol])
                mask &= ts_c.isna() | (ts_c < SEAL_TS_UTC)
        df = df.loc[mask].copy()
        # Require at least one valid pre-2024 date column present
        if "earnings_date" in df.columns:
            df["earnings_date_str"] = _parse_ts_utc_series(df["earnings_date"]).dt.strftime(
                "%Y-%m-%d"
            )
            if df["earnings_date_str"].max() >= SEAL_ISO:
                raise SealViolation(
                    f"Earnings seal failed on {remote_name}: {df['earnings_date_str'].max()}"
                )
        write_parquet_atomic(df, dest)
        log(
            f"us_earnings_calls/{dest.name} DONE: {len(df):,} pre-2024 rows (from {raw_n:,}), "
            f"size={dest.stat().st_size / 1048576:.1f} MiB"
        )
        del df, tbl
        local.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 5. COMPLETE US FOMC 1976-2023 (vtasca + brishen + ZipLime + github fomc/statements)
# ---------------------------------------------------------------------------


def fetch_fomc(root: Path) -> None:
    out_dir = root / "us_fomc"
    tmp_dir = root / "_tmp" / "fomc"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 5A. vtasca/fomc-statements-minutes (SEAL ON Release Date < 2024-01-01!)
    vt_out = out_dir / "vtasca_statements_minutes_pre2024.parquet"
    if not vt_out.exists():
        log("us_fomc: fetching vtasca/fomc-statements-minutes...")
        local = Path(
            hf_hub_download(
                "vtasca/fomc-statements-minutes",
                "communications.csv",
                repo_type="dataset",
                local_dir=str(tmp_dir / "vtasca"),
            )
        )
        df = pd.read_csv(local)
        raw_n = len(df)
        d_meet = pd.to_datetime(df["Date"], errors="coerce")
        d_rel = pd.to_datetime(df["Release Date"], errors="coerce")
        has_text = df["Text"].notna() & (df["Text"].astype(str).str.strip() != "")
        mask = (
            d_meet.notna()
            & (d_meet < SEAL_TS_NAIVE)
            & d_rel.notna()
            & (d_rel < SEAL_TS_NAIVE)
            & has_text
        )
        df = df.loc[mask].copy()
        df["meeting_date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")
        df["release_date"] = pd.to_datetime(df["Release Date"]).dt.strftime("%Y-%m-%d")
        df = df[["meeting_date", "release_date", "Type", "Text"]].rename(
            columns={"Type": "doc_type", "Text": "text"}
        )
        df.sort_values(["release_date", "meeting_date"], inplace=True)
        if df["release_date"].max() >= SEAL_ISO or df["meeting_date"].max() >= SEAL_ISO:
            raise SealViolation("vtasca FOMC seal violation")
        write_parquet_atomic(df, vt_out)
        r_min, r_max = df["release_date"].min(), df["release_date"].max()
        log(f"us_fomc/vtasca DONE: {len(df):,} rows (from {raw_n:,}), release=[{r_min}..{r_max}]")
        local.unlink(missing_ok=True)

    # 5B. brishen/fomc-meeting-transcripts (1976-2020)
    br_out = out_dir / "brishen_transcripts_1976_2020.parquet"
    if not br_out.exists():
        log("us_fomc: fetching brishen/fomc-meeting-transcripts...")
        local = Path(
            hf_hub_download(
                "brishen/fomc-meeting-transcripts",
                "data/transcripts.parquet",
                repo_type="dataset",
                local_dir=str(tmp_dir / "brishen"),
            )
        )
        df = pd.read_parquet(local)
        d_ts = pd.to_datetime(df["date"], errors="coerce")
        yr = pd.to_numeric(df["year"], errors="coerce")
        mask = d_ts.notna() & (d_ts < SEAL_TS_NAIVE) & yr.notna() & (yr < 2024)
        df = df.loc[mask].copy()
        df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        # FOMC verbatim transcripts have a 5-year release lag; max meeting date <= 2020
        df.sort_values("date", inplace=True)
        write_parquet_atomic(df, br_out)
        b_min, b_max = df["date"].min(), df["date"].max()
        log(f"us_fomc/brishen DONE: {len(df):,} transcripts [{b_min}..{b_max}]")
        local.unlink(missing_ok=True)

    # 5C. ZipLime/fomc-events (all 8 configs)
    zl_cfgs = ["calendar", "documents", "dot_plot", "events", "meetings", "pit", "sep", "votes"]
    for cfg in zl_cfgs:
        dest = out_dir / f"ziplime_fomc_{cfg}_pre2024.parquet"
        if dest.exists():
            continue
        rf = f"data/{cfg}/part-00000.parquet"
        local = Path(
            hf_hub_download(
                "ZipLime/fomc-events",
                rf,
                repo_type="dataset",
                local_dir=str(tmp_dir / "ziplime_fomc"),
            )
        )
        df = pd.read_parquet(local)
        for drop_c in ("ingested_at", "first_seen_at"):
            if drop_c in df.columns:
                df.drop(columns=[drop_c], inplace=True)
        kd = _parse_ts_utc_series(df["knowledge_date"])
        mask = kd.notna() & (kd < SEAL_TS_UTC)
        for ts_col in ("release_at", "knowledge_at", "scheduled_at"):
            if ts_col in df.columns:
                s_ts = _parse_ts_utc_series(df[ts_col])
                mask &= s_ts.isna() | (s_ts < SEAL_TS_UTC)
        for d_col in ("meeting_start_date", "meeting_end_date", "release_date_et"):
            if d_col in df.columns:
                s_d = pd.to_datetime(df[d_col], utc=True, errors="coerce")
                mask &= s_d.isna() | (s_d < SEAL_TS_UTC)
        if "meeting_id" in df.columns:
            # meeting_id like US_FOMC_2023-12-13
            m_dates = df["meeting_id"].astype(str).str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
            m_ts = pd.to_datetime(m_dates, errors="coerce")
            mask &= m_ts.isna() | (m_ts < SEAL_TS_NAIVE)
        df = df.loc[mask].copy()
        # Rename projection target date in pit to separate forecast horizon from PIT date
        if cfg == "pit" and "event_date" in df.columns:
            df.rename(columns={"event_date": "projection_target_date"}, inplace=True)
        write_parquet_atomic(df, dest)
        log(f"us_fomc/ziplime_{cfg}: sealed {len(df):,} rows")
        local.unlink(missing_ok=True)

    # 5D. GitHub fomc/statements
    gh_out = out_dir / "github_fomc_statements_pre2024.parquet"
    if not gh_out.exists():
        log("us_fomc: fetching GitHub fomc/statements zipball...")
        zip_p = tmp_dir / "fomc_statements.zip"
        curl_download("https://codeload.github.com/fomc/statements/legacy.zip/HEAD", zip_p)
        rows: list[dict[str, Any]] = []
        with zipfile.ZipFile(zip_p, "r") as zf:
            for name in zf.namelist():
                if name.endswith("/") or not any(
                    name.endswith(ext) for ext in (".md", ".txt", ".html", ".htm")
                ):
                    continue
                base = Path(name).name
                if base.lower() in ("readme.md", "license", "license.md"):
                    continue
                m = re.search(r"(19\d{2}|20\d{2})[-_]?(\d{2})[-_]?(\d{2})", name)
                if not m:
                    continue
                d_str = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                if valid_pre2024_iso_date(d_str) is None:
                    continue
                text = zf.read(name).decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                rows.append(
                    {
                        "statement_date": d_str,
                        "repo_path": "/".join(Path(name).parts[1:]),
                        "text": text,
                        "num_chars": len(text),
                    }
                )
        df_gh = pd.DataFrame(rows)
        if len(df_gh) > 0:
            df_gh.sort_values(["statement_date", "repo_path"], inplace=True)
        write_parquet_atomic(df_gh, gh_out)
        gh_min = df_gh["statement_date"].min() if len(df_gh) else None
        gh_max = df_gh["statement_date"].max() if len(df_gh) else None
        log(f"us_fomc/github_statements DONE: {len(df_gh):,} docs, range=[{gh_min}..{gh_max}]")
        zip_p.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 6. GDELT 1.0 1979-2013 STREAM-AGGREGATED (MASTERREDUCEDV2 + 2000-2005 FULL TONE)
# ---------------------------------------------------------------------------

# Macro/financial/economic/geopolitical CAMEO root codes
CAMEO_ECON_ROOTS = frozenset(
    {"03", "06", "07", "10", "12", "13", "16"}
)  # coop/aid/demands/reject/threaten/sanctions-reduce
CAMEO_CONFLICT_ROOTS = frozenset(
    {"14", "15", "16", "17", "18", "19", "20"}
)  # protest/posture/reduce/coerce/assault/fight/mass
BUS_FIN_TOKENS = ("BUS", "MNC", "FIN", "BNK", "TRD", "LAB")


def _agg_gdelt_reduced(zip_path: Path) -> pd.DataFrame:
    # GDELT.MASTERREDUCEDV2.1979-2013.zip columns (tab-separated, with header):
    # Date Source Target CAMEOCode NumEvents NumArts QuadClass Goldstein SourceGeoType ...
    # Aggregate by (date_str, slice)
    # Accumulators: [n_rows, sum_ev, sum_art, sum_g_w, sum_g2_w, q1..q4, n_conf, n_econ]
    acc: dict[tuple[str, str], list[float]] = {}

    def bump(
        d_str: str, sl: str, ne: float, na: float, gold: float, qc: int, is_conf: int, is_econ: int
    ) -> None:
        key = (d_str, sl)
        st = acc.get(key)
        if st is None:
            st = [0.0] * 11
            acc[key] = st
        st[0] += 1.0
        st[1] += ne
        st[2] += na
        st[3] += gold * ne
        st[4] += (gold * gold) * ne
        if 1 <= qc <= 4:
            st[4 + qc] += ne
        st[9] += is_conf * ne
        st[10] += is_econ * ne

    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_members = [
            n
            for n in zf.namelist()
            if n.endswith(".txt") or n.endswith(".csv") or n.endswith(".CSV")
        ]
        if not txt_members:
            txt_members = [n for n in zf.namelist() if not n.endswith("/")]
        for member in txt_members:
            log(f"GDELT reduced: streaming {member} directly from zip...")
            with zf.open(member, "r") as raw_f:
                reader = io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace")
                header = reader.readline()
                # Check if first line is header or data
                if header and header[:4].isdigit():
                    lines_iter = [header]
                else:
                    lines_iter = []

                n_lines = 0
                for line in itertools.chain(lines_iter, reader):
                    n_lines += 1
                    parts = line.split("\t")
                    if len(parts) < 8:
                        continue
                    d_raw = parts[0]
                    if len(d_raw) != 8 or not d_raw.isdigit():
                        continue
                    yr = int(d_raw[:4])
                    if yr < 1979 or yr > 2013:
                        continue
                    d_str = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
                    src = parts[1]
                    tgt = parts[2]
                    cameo = parts[3]
                    try:
                        ne = float(parts[4])
                        na = float(parts[5])
                        qc = int(parts[6])
                        gold = float(parts[7])
                    except ValueError:
                        continue
                    root_c = cameo[:2]
                    is_conf = 1 if root_c in CAMEO_CONFLICT_ROOTS else 0
                    is_econ = 1 if root_c in CAMEO_ECON_ROOTS else 0

                    bump(d_str, "GLOBAL", ne, na, gold, qc, is_conf, is_econ)
                    has_usa = src.startswith("USA") or tgt.startswith("USA")
                    has_chn = src.startswith("CHN") or tgt.startswith("CHN")
                    if has_usa:
                        bump(d_str, "USA", ne, na, gold, qc, is_conf, is_econ)
                    if has_chn:
                        bump(d_str, "CHN", ne, na, gold, qc, is_conf, is_econ)
                    if has_usa and has_chn:
                        bump(d_str, "USA_CHN", ne, na, gold, qc, is_conf, is_econ)
                    if any(tok in src for tok in BUS_FIN_TOKENS) or any(
                        tok in tgt for tok in BUS_FIN_TOKENS
                    ):
                        bump(d_str, "BUS_FIN", ne, na, gold, qc, is_conf, is_econ)
                log(
                    f"GDELT reduced: streamed {n_lines:,} lines -> "
                    f"{len(acc):,} (date, slice) buckets."
                )

    rows = []
    for (d_str, sl), st in sorted(acc.items()):
        ne = max(st[1], 1.0)
        mean_g = st[3] / ne
        var_g = max(0.0, st[4] / ne - mean_g * mean_g)
        q_tot = max(st[5] + st[6] + st[7] + st[8], 1.0)
        rows.append(
            {
                "date": d_str,
                "region_slice": sl,
                "n_records": int(st[0]),
                "num_events": int(st[1]),
                "num_articles": int(st[2]),
                "goldstein_mean": round(mean_g, 5),
                "goldstein_std": round(math.sqrt(var_g), 5),
                "quad1_verbal_coop": int(st[5]),
                "quad2_material_coop": int(st[6]),
                "quad3_verbal_conflict": int(st[7]),
                "quad4_material_conflict": int(st[8]),
                "conflict_share": round((st[7] + st[8]) / q_tot, 6),
                "material_conflict_share": round(st[8] / q_tot, 6),
                "cameo_conflict_events": int(st[9]),
                "cameo_econ_events": int(st[10]),
            }
        )
    return pd.DataFrame(rows)


def _agg_gdelt_full_year(zip_path: Path, expected_year: int) -> pd.DataFrame:
    # GDELT 1.0 annual full 57-col TSV (no header):
    # 1: SQLDATE (YYYYMMDD), 7: Actor1CountryCode, 12: Actor1Type1Code,
    # 17: Actor2CountryCode, 22: Actor2Type1Code, 28: EventRootCode,
    # 29: QuadClass, 30: GoldsteinScale, 31: NumMentions, 32: NumSources,
    # 33: NumArticles, 34: AvgTone
    # Accumulators: [n_ev, sum_m, sum_src, sum_art, sum_g_w, sum_t_w, sum_t2_w, q1..q4]
    acc: dict[tuple[str, str], list[float]] = {}

    def bump(
        d_str: str, sl: str, nm: float, ns: float, na: float, gold: float, tone: float, qc: int
    ) -> None:
        key = (d_str, sl)
        st = acc.get(key)
        if st is None:
            st = [0.0] * 11
            acc[key] = st
        st[0] += 1.0
        st[1] += nm
        st[2] += ns
        st[3] += na
        st[4] += gold * nm
        st[5] += tone * nm
        st[6] += (tone * tone) * nm
        if 1 <= qc <= 4:
            st[6 + qc] += 1.0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [n for n in zf.namelist() if not n.endswith("/")]
        for member in members:
            with zf.open(member, "r") as raw_f:
                reader = io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace")
                for line in reader:
                    parts = line.split("\t")
                    if len(parts) < 35:
                        continue
                    d_raw = parts[1]
                    if len(d_raw) != 8 or not d_raw.isdigit():
                        continue
                    yr = int(d_raw[:4])
                    if yr != expected_year:
                        continue
                    d_str = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
                    try:
                        qc = int(parts[29])
                        gold = float(parts[30])
                        nm = float(parts[31])
                        ns = float(parts[32])
                        na = float(parts[33])
                        tone = float(parts[34])
                    except ValueError:
                        continue
                    a1c = parts[7]
                    a2c = parts[17]
                    a1t = parts[12]
                    a2t = parts[22]
                    bump(d_str, "GLOBAL", nm, ns, na, gold, tone, qc)
                    has_usa = (a1c == "USA") or (a2c == "USA")
                    has_chn = (a1c == "CHN") or (a2c == "CHN")
                    if has_usa:
                        bump(d_str, "USA", nm, ns, na, gold, tone, qc)
                    if has_chn:
                        bump(d_str, "CHN", nm, ns, na, gold, tone, qc)
                    if has_usa and has_chn:
                        bump(d_str, "USA_CHN", nm, ns, na, gold, tone, qc)
                    if a1t in BUS_FIN_TOKENS or a2t in BUS_FIN_TOKENS:
                        bump(d_str, "BUS_FIN", nm, ns, na, gold, tone, qc)

    rows = []
    for (d_str, sl), st in sorted(acc.items()):
        nm = max(st[1], 1.0)
        mean_g = st[4] / nm
        mean_t = st[5] / nm
        var_t = max(0.0, st[6] / nm - mean_t * mean_t)
        q_tot = max(st[7] + st[8] + st[9] + st[10], 1.0)
        rows.append(
            {
                "date": d_str,
                "region_slice": sl,
                "num_events": int(st[0]),
                "num_mentions": int(st[1]),
                "num_sources": int(st[2]),
                "num_articles": int(st[3]),
                "goldstein_mention_weighted": round(mean_g, 5),
                "avg_tone_mention_weighted": round(mean_t, 5),
                "avg_tone_std": round(math.sqrt(var_t), 5),
                "quad1_verbal_coop": int(st[7]),
                "quad2_material_coop": int(st[8]),
                "quad3_verbal_conflict": int(st[9]),
                "quad4_material_conflict": int(st[10]),
                "conflict_share": round((st[9] + st[10]) / q_tot, 6),
            }
        )
    return pd.DataFrame(rows)


def fetch_gdelt(root: Path) -> None:
    out_dir = root / "us_gdelt_1979_2013"
    tmp_dir = root / "_tmp" / "gdelt"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    red_out = out_dir / "gdelt_daily_macro_1979_2013.parquet"
    tone_out = out_dir / "gdelt_daily_tone_2000_2005.parquet"

    if not red_out.exists():
        red_zip = tmp_dir / "GDELT.MASTERREDUCEDV2.1979-2013.zip"
        log("GDELT: downloading GDELT.MASTERREDUCEDV2.1979-2013.zip (~1.09 GiB)...")
        curl_download(
            "http://data.gdeltproject.org/events/GDELT.MASTERREDUCEDV2.1979-2013.zip",
            red_zip,
            expected_md5="f6fcb7e955e35f93c9dae427c07b545d",
        )
        df_red = _agg_gdelt_reduced(red_zip)
        if len(df_red) == 0 or df_red["date"].max() >= SEAL_ISO:
            raise SealViolation(
                f"GDELT reduced seal failed: {df_red['date'].max() if len(df_red) else None}"
            )
        write_parquet_atomic(df_red, red_out)
        r_min, r_max = df_red["date"].min(), df_red["date"].max()
        log(
            f"GDELT reduced DONE: {len(df_red):,} rows, range=[{r_min}..{r_max}], "
            f"size={red_out.stat().st_size / 1048576:.2f} MiB"
        )
        red_zip.unlink(missing_ok=True)
    else:
        log("GDELT reduced already exists, skipping.")

    if not tone_out.exists():
        year_md5s = {
            2000: "48fde26009b5242885eee7d0064ed342",
            2001: "3c8fd163dd23e460f4e2a7e3504ee2d0",
            2002: "84ad8ba787878f012b5f070ba30ab60c",
            2003: "0d2f3e0b66cef2e622097ab9933f9cd1",
            2004: "f84d8ae8c9e07c11c9b7df0fd8ffeeec",
            2005: "412cb83d1ed2b445eb9797dd6732e060",
        }
        dfs_tone: list[pd.DataFrame] = []
        for yr, md5 in year_md5s.items():
            yz = tmp_dir / f"{yr}.zip"
            log(f"GDELT full {yr}: downloading {yr}.zip...")
            curl_download(f"http://data.gdeltproject.org/events/{yr}.zip", yz, expected_md5=md5)
            df_y = _agg_gdelt_full_year(yz, yr)
            log(f"GDELT full {yr}: {len(df_y):,} daily-slice rows (with AvgTone).")
            dfs_tone.append(df_y)
            yz.unlink(missing_ok=True)
        df_tone = pd.concat(dfs_tone, ignore_index=True).sort_values(["date", "region_slice"])
        if len(df_tone) == 0 or df_tone["date"].max() >= SEAL_ISO:
            raise SealViolation(
                f"GDELT tone seal failed: {df_tone['date'].max() if len(df_tone) else None}"
            )
        write_parquet_atomic(df_tone, tone_out)
        log(
            f"GDELT full tone 2000-2005 DONE: {len(df_tone):,} rows, "
            f"range=[{df_tone['date'].min()}..{df_tone['date'].max()}], "
            f"size={tone_out.stat().st_size / 1048576:.2f} MiB"
        )
    else:
        log("GDELT tone 2000-2005 already exists, skipping.")
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 7. CN CHFINANN (dolphin-zs/Doc2EDAG) + ALPHADOJO (dojo_stock_news)
# ---------------------------------------------------------------------------

CN_DATE_RE = re.compile(r"(20[012]\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")


def _extract_cn_doc_date(text: str) -> str | None:
    # Extract announcement dates inside ChFinAnn text (strictly 2006..2023)
    matches = CN_DATE_RE.findall(text)
    valid_dates: list[str] = []
    for y_s, m_s, d_s in matches:
        y, mo, d = int(y_s), int(m_s), int(d_s)
        if 2006 <= y <= 2023 and 1 <= mo <= 12 and 1 <= d <= 31:
            try:
                dt.date(y, mo, d)
                valid_dates.append(f"{y:04d}-{mo:02d}-{d:02d}")
            except ValueError:
                pass
    # Publication date in CN announcements usually appears near the end (<= 2019 in ChFinAnn)
    if not valid_dates:
        return None
    # ChFinAnn corpus covers 2008-2018 announcements
    pre2020 = [d for d in valid_dates if d <= "2019-12-31"]
    return max(pre2020) if pre2020 else max(valid_dates)


def fetch_chfinann_and_dojo(root: Path) -> None:
    out_dir = root / "cn_news_chfinann_dojo"
    tmp_dir = root / "_tmp" / "cn_chfinann_dojo"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 7A. ChFinAnn (dolphin-zs/Doc2EDAG)
    chf_out = out_dir / "chfinann_2008_2018.parquet"
    if not chf_out.exists():
        log("cn_news_chfinann_dojo: downloading dolphin-zs/Doc2EDAG master.zip...")
        mz = tmp_dir / "Doc2EDAG-master.zip"
        curl_download("https://github.com/dolphin-zs/Doc2EDAG/archive/refs/heads/master.zip", mz)
        rows: list[dict[str, Any]] = []
        with zipfile.ZipFile(mz, "r") as outer_zf:
            data_zips = [n for n in outer_zf.namelist() if n.endswith("Data.zip")]
            if not data_zips:
                raise RuntimeError("Data.zip not found inside Doc2EDAG-master.zip")
            inner_bytes = outer_zf.read(data_zips[0])
        with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zf:
            for split_name in ("train.json", "dev.json", "test.json"):
                matches = [
                    n for n in inner_zf.namelist() if n.endswith(split_name) and "typed_" not in n
                ]
                if not matches:
                    continue
                payload = json.loads(inner_zf.read(matches[0]).decode("utf-8"))
                split_tag = split_name.replace(".json", "")
                for item in payload:
                    if not isinstance(item, list) or len(item) != 2:
                        continue
                    doc_id, doc_obj = item
                    sents = doc_obj.get("sentences") or []
                    full_text = "\n".join(str(s) for s in sents)
                    rec_events = doc_obj.get("recguid_eventname_eventdict_list") or []
                    event_types = sorted(
                        {str(ev[1]) for ev in rec_events if isinstance(ev, list) and len(ev) >= 2}
                    )
                    doc_date = _extract_cn_doc_date(full_text)
                    # Extract stock code if present
                    m_code = re.search(r"(?:证券代码|股票代码)[：:\s]*([036]\d{5})", full_text)
                    sec_code = m_code.group(1) if m_code else None
                    rows.append(
                        {
                            "doc_id": str(doc_id),
                            "split": split_tag,
                            "doc_date_extracted": doc_date,
                            "sec_code_extracted": sec_code,
                            "event_types": ",".join(event_types) if event_types else None,
                            "n_events": len(rec_events),
                            "n_sentences": len(sents),
                            "text": full_text,
                            "events_json": json.dumps(rec_events, ensure_ascii=False),
                        }
                    )
        df_chf = pd.DataFrame(rows)
        # Verify strict pre-2024 on extracted dates
        valid_d = df_chf["doc_date_extracted"].dropna()
        if len(valid_d) > 0 and valid_d.max() >= SEAL_ISO:
            raise SealViolation(f"ChFinAnn extracted date violation: {valid_d.max()}")
        write_parquet_atomic(df_chf, chf_out)
        c_min = valid_d.min() if len(valid_d) else None
        c_max = valid_d.max() if len(valid_d) else None
        log(
            f"ChFinAnn DONE: {len(df_chf):,} docs, dated={valid_d.shape[0]:,}, "
            f"range=[{c_min}..{c_max}], size={chf_out.stat().st_size / 1048576:.1f} MiB"
        )
        mz.unlink(missing_ok=True)
    else:
        log("ChFinAnn already exists, skipping.")

    # 7B. AlphaDojo/dojo_stock_news (STRICTLY filter publish_date < 2024-01-01!)
    dojo_out = out_dir / "dojo_stock_news_pre2024.parquet"
    if not dojo_out.exists():
        log("cn_news_chfinann_dojo: downloading AlphaDojo/dojo_stock_news data.parquet...")
        local = Path(
            hf_hub_download(
                "AlphaDojo/dojo_stock_news",
                "data.parquet",
                repo_type="dataset",
                local_dir=str(tmp_dir / "dojo"),
            )
        )
        df = pd.read_parquet(local)
        raw_n = len(df)
        # Fail-closed strict parsing of mixed date formats ("Jun 19, 2026" vs ISO timestamps)
        pub_ts = pd.to_datetime(df["publish_date"], utc=True, errors="coerce", format="mixed")
        mask = (
            pub_ts.notna()
            & (pub_ts >= pd.Timestamp("2000-01-01T00:00:00Z"))
            & (pub_ts < SEAL_TS_UTC)
        )
        df = df.loc[mask].copy()
        df["publish_date_utc"] = pub_ts.loc[mask]
        df["publish_date_str"] = df["publish_date_utc"].dt.strftime("%Y-%m-%d")
        # Drop relative 'ago' scrape text & keep clean columns
        if "ago" in df.columns:
            df.drop(columns=["ago"], inplace=True)
        if len(df) > 0:
            df.drop_duplicates(
                subset=["symbol", "publish_date_str", "title", "url"], keep="first", inplace=True
            )
            df.sort_values(["publish_date_utc", "symbol"], inplace=True, kind="mergesort")
            if df["publish_date_utc"].max() >= SEAL_TS_UTC:
                raise SealViolation(f"AlphaDojo seal failed: {df['publish_date_utc'].max()}")
        write_parquet_atomic(df, dojo_out)
        src_counts = (
            df["source"].value_counts().head(5).to_dict()
            if len(df) and "source" in df.columns
            else {}
        )
        dj_min = df["publish_date_str"].min() if len(df) else None
        dj_max = df["publish_date_str"].max() if len(df) else None
        log(
            f"AlphaDojo DONE: {len(df):,} pre-2024 rows (filtered from {raw_n:,} raw), "
            f"range=[{dj_min}..{dj_max}], "
            f"sources={src_counts}, size={dojo_out.stat().st_size / 1048576:.1f} MiB"
        )
        local.unlink(missing_ok=True)
    else:
        log("AlphaDojo already exists, skipping.")
    shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 8. CN EASTMONEY INDUSTRY (qType=1) + MACRO (qType=3) RESEARCH REPORTS (2017-2023)
# ---------------------------------------------------------------------------


def _eastmoney_fetch_month(
    session: requests.Session,
    qtype: int,
    year: int,
    month: int,
    delay: float = 0.25,
) -> tuple[list[dict[str, Any]], int]:
    last_day = calendar.monthrange(year, month)[1]
    beg = f"{year:04d}-{month:02d}-01"
    end = f"{year:04d}-{month:02d}-{last_day:02d}"
    base_url = (
        "https://reportapi.eastmoney.com/report/list"
        if qtype == 1
        else "https://reportapi.eastmoney.com/report/jg"
    )
    rows: list[dict[str, Any]] = []
    page = 1
    total_pages = 1
    hits = 0
    while page <= total_pages:
        params: dict[str, Any] = {
            "pageSize": 100,
            "beginTime": beg,
            "endTime": end,
            "pageNo": page,
            "qType": qtype,
        }
        if qtype == 1:
            params["industryCode"] = "*"
            params["industry"] = "*"
        payload = None
        for attempt in range(6):
            try:
                r = session.get(base_url, params=params, timeout=25)
                if r.status_code == 200:
                    payload = r.json()
                    break
                time.sleep(min(30.0, 1.5 * (2**attempt)))
            except Exception:
                time.sleep(min(30.0, 1.5 * (2**attempt)))
        if payload is None:
            raise RuntimeError(
                f"Eastmoney qType={qtype} {beg}..{end} page={page} failed after retries"
            )
        if page == 1:
            hits = int(payload.get("hits") or 0)
            total_pages = int(payload.get("TotalPage") or math.ceil(hits / 100)) if hits > 0 else 0
            if hits == 0:
                break
        data = payload.get("data") or []
        if not data:
            break
        for rec in data:
            pd_raw = str(rec.get("publishDate") or "").strip()
            pdate = valid_pre2024_iso_date(pd_raw)
            if pdate is None:
                continue
            rows.append(
                {
                    "publish_date": pdate,
                    "publish_datetime_raw": pd_raw,
                    "qtype": qtype,
                    "title": str(rec.get("title") or "").strip(),
                    "info_code": str(rec.get("infoCode") or rec.get("id") or "").strip() or None,
                    "encode_url": str(rec.get("encodeUrl") or "").strip() or None,
                    "org_code": str(rec.get("orgCode") or "").strip() or None,
                    "org_name": str(rec.get("orgName") or "").strip() or None,
                    "org_sname": str(rec.get("orgSName") or "").strip() or None,
                    "industry_code": str(rec.get("industryCode") or "").strip() or None,
                    "industry_name": str(rec.get("industryName") or "").strip() or None,
                    "em_rating_name": str(rec.get("emRatingName") or "").strip() or None,
                    "s_rating_name": str(rec.get("sRatingName") or "").strip() or None,
                    "researcher": str(rec.get("researcher") or rec.get("author") or "").strip()
                    or None,
                    "column": str(rec.get("column") or "").strip() or None,
                    "count": rec.get("count"),
                }
            )
        page += 1
        if page <= total_pages:
            time.sleep(delay)
    return rows, hits


def fetch_eastmoney_reports(root: Path, delay: float = 0.25) -> None:
    out_dir = root / "cn_eastmoney_reports"
    stage_dir = out_dir / "_monthly_staging"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": WEB_USER_AGENT,
            "Referer": "https://data.eastmoney.com/report/",
        }
    )

    specs = [
        (1, "industry", out_dir / "eastmoney_industry_reports_2017_2023.parquet"),
        (3, "macro", out_dir / "eastmoney_macro_reports_2017_2023.parquet"),
    ]
    for qtype, label, final_out in specs:
        if final_out.exists():
            log(f"eastmoney/{label}: already exists, skipping.")
            continue
        log(f"eastmoney/{label} (qType={qtype}): harvesting 84 months (2017-01..2023-12)...")
        month_files: list[Path] = []
        tot_hits = 0
        tot_rows = 0
        for year in range(2017, 2024):
            for month in range(1, 13):
                mf = stage_dir / f"qtype{qtype}_{year:04d}-{month:02d}.parquet"
                if mf.exists():
                    month_files.append(mf)
                    continue
                rows, hits = _eastmoney_fetch_month(session, qtype, year, month, delay=delay)
                tot_hits += hits
                tot_rows += len(rows)
                df_m = (
                    pd.DataFrame(rows)
                    if rows
                    else pd.DataFrame(
                        columns=[
                            "publish_date",
                            "publish_datetime_raw",
                            "qtype",
                            "title",
                            "info_code",
                            "encode_url",
                            "org_code",
                            "org_name",
                            "org_sname",
                            "industry_code",
                            "industry_name",
                            "em_rating_name",
                            "s_rating_name",
                            "researcher",
                            "column",
                            "count",
                        ]
                    )
                )
                write_parquet_atomic(df_m, mf)
                month_files.append(mf)
                if month in (6, 12):
                    log(
                        f"  eastmoney/{label} through {year}-{month:02d}: "
                        f"cumulative={tot_rows:,} (hits={tot_hits:,})"
                    )
                time.sleep(delay)

        dfs = [pd.read_parquet(p) for p in month_files]
        dfs = [d for d in dfs if len(d) > 0]
        df_all = pd.concat(dfs, ignore_index=True)
        before = len(df_all)
        df_all.drop_duplicates(
            subset=["publish_date", "info_code", "encode_url", "title"], keep="first", inplace=True
        )
        df_all.sort_values(["publish_date", "info_code", "title"], inplace=True, kind="mergesort")
        if len(df_all) == 0 or df_all["publish_date"].max() >= SEAL_ISO:
            raise SealViolation(f"Eastmoney {label} seal failed: {df_all['publish_date'].max()}")
        write_parquet_atomic(df_all, final_out)
        log(
            f"eastmoney/{label} DONE: {len(df_all):,} dedup rows (from {before:,}), "
            f"range=[{df_all['publish_date'].min()}..{df_all['publish_date'].max()}], "
            f"size={final_out.stat().st_size / 1048576:.1f} MiB"
        )
    # Clean staging once both final files are verified
    if all(spec[2].exists() for spec in specs):
        shutil.rmtree(stage_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# 9. STRICT POST-WRITE AUDIT + STAGE2_MANIFEST.json + SHA256SUMS.txt
# ---------------------------------------------------------------------------

DATE_CHECK_COLS = (
    "filed",
    "end",
    "start",
    "filing_date",
    "report_date",
    "acceptance_datetime",
    "first_filing_date_pre2024",
    "last_filing_date_pre2024",
    "last_8k_date_pre2024",
    "last_10k_date_pre2024",
    "last_10q_date_pre2024",
    "knowledge_date",
    "accepted_at",
    "accepted_at_et",
    "event_date",
    "amendment_knowledge_date",
    "original_knowledge_date",
    "valid_from",
    "valid_to",
    "next_regular_session_open",
    "published_at_utc",
    "date_str",
    "date_publish_utc",
    "earnings_date",
    "earnings_date_str",
    "date",
    "meeting_date",
    "release_date",
    "release_at",
    "knowledge_at",
    "scheduled_at",
    "meeting_start_date",
    "meeting_end_date",
    "release_date_et",
    "statement_date",
    "doc_date_extracted",
    "publish_date",
    "publish_date_utc",
    "publish_date_str",
    "publish_datetime_raw",
)


def audit_sealed_parquet(path: Path) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    n_rows = pf.metadata.num_rows
    cols = list(schema.names)

    # Check zero forbidden leakage columns on earnings files
    if "us_earnings_calls" in path.parts:
        for c in cols:
            if any(bad in c.lower() for bad in EARNINGS_FORBIDDEN_SUBSTRINGS):
                raise SealViolation(f"Forbidden leakage column {c!r} found in {path}")

    # Inspect every date/timestamp column present
    check_cols = [
        c
        for c in cols
        if c in DATE_CHECK_COLS
        or pa.types.is_timestamp(schema.field(c).type)
        or pa.types.is_date(schema.field(c).type)
    ]
    date_summary: dict[str, dict[str, str | None]] = {}
    overall_min: str | None = None
    overall_max: str | None = None

    if n_rows > 0 and check_cols:
        tbl = pq.read_table(path, columns=check_cols)
        for c in check_cols:
            if c == "projection_target_date":
                continue
            s = tbl[c].to_pandas()
            s_nonnull = s.dropna()
            if len(s_nonnull) == 0:
                date_summary[c] = {"min": None, "max": None}
                continue
            if pd.api.types.is_datetime64_any_dtype(s_nonnull):
                ts = pd.to_datetime(s_nonnull, utc=True)
                mx = ts.max()
                mn = ts.min()
                if mx >= SEAL_TS_UTC:
                    raise SealViolation(f"SEAL VIOLATION in {path} col={c}: max={mx}")
                mn_s = mn.strftime("%Y-%m-%d")
                mx_s = mx.strftime("%Y-%m-%d")
            else:
                # Parse string dates/timestamps
                ts = pd.to_datetime(
                    s_nonnull.astype(str), utc=True, errors="coerce", format="mixed"
                )
                valid = ts.dropna()
                if len(valid) > 0:
                    mx = valid.max()
                    mn = valid.min()
                    if mx >= SEAL_TS_UTC:
                        raise SealViolation(f"SEAL VIOLATION in {path} col={c}: max={mx}")
                    mn_s = mn.strftime("%Y-%m-%d")
                    mx_s = mx.strftime("%Y-%m-%d")
                else:
                    mn_s = str(s_nonnull.min())[:10]
                    mx_s = str(s_nonnull.max())[:10]
                    if mx_s >= SEAL_ISO:
                        raise SealViolation(f"SEAL VIOLATION in {path} col={c}: max={mx_s}")
            date_summary[c] = {"min": mn_s, "max": mx_s}
            if overall_min is None or (mn_s and mn_s < overall_min):
                overall_min = mn_s
            if overall_max is None or (mx_s and mx_s > overall_max):
                overall_max = mx_s

    return {
        "rows": n_rows,
        "columns": cols,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "min_date": overall_min,
        "max_date": overall_max,
        "date_columns": date_summary,
        "seal_verified_lt_2024_01_01": True,
    }


def write_stage2_manifest(root: Path) -> dict[str, Any]:
    log("Auditing all Stage 2 sealed parquet outputs & computing SHA-256...")
    entries: dict[str, dict[str, Any]] = {}
    stage2_sums: list[tuple[str, str]] = []
    total_bytes = 0
    total_rows = 0

    for subdir in STAGE2_SUBDIRS:
        d = root / subdir
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.parquet")):
            if "_monthly_staging" in p.parts or p.name.endswith(".tmp"):
                continue
            rel = str(p.relative_to(root))
            info = audit_sealed_parquet(p)
            entries[rel] = info
            stage2_sums.append((info["sha256"], rel))
            total_bytes += info["bytes"]
            total_rows += info["rows"]

    manifest = {
        "stage": "stage2_news_edgar_pre2024",
        "generated_at_utc": utc_now_iso(),
        "holdout_seal_cutoff": SEAL_ISO,
        "seal_verified_all_files": True,
        "file_count": len(entries),
        "total_rows": total_rows,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / 1048576.0, 2),
        "files": entries,
    }
    write_json_atomic(root / "STAGE2_MANIFEST.json", manifest)
    stage2_sum_text = "".join(
        f"{digest}  {rel}\n" for digest, rel in sorted(stage2_sums, key=lambda x: x[1])
    )
    write_text_atomic(root / "STAGE2_SHA256SUMS.txt", stage2_sum_text)

    # Merge safely into shared SHA256SUMS.txt under lock so Stage 1 & Stage 2 never clobber
    lock_path = root / ".sha256sums.lock"
    sums_path = root / "SHA256SUMS.txt"
    with lock_path.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        merged: dict[str, str] = {}
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split("  ", 1)
                if len(parts) == 2:
                    merged[parts[1]] = parts[0]
        # Replace any Stage 2 paths with fresh digests while preserving Stage 1 / Stage 3 entries
        for rel in list(merged.keys()):
            if any(rel.startswith(sd + "/") for sd in STAGE2_SUBDIRS):
                del merged[rel]
        for digest, rel in stage2_sums:
            merged[rel] = digest
        merged_text = "".join(f"{merged[rel]}  {rel}\n" for rel in sorted(merged.keys()))
        write_text_atomic(sums_path, merged_text)
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    log(
        f"STAGE2 MANIFEST COMPLETE: {len(entries)} files, {total_rows:,} total rows, "
        f"{total_bytes / 1048576:.1f} MiB, 100% seal-verified < {SEAL_ISO}!"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 2 real-data harvester for external_v14 (pre-2024 sealed)."
    )
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Target external_v14 directory.")
    p.add_argument("--all", action="store_true", help="Run all Stage 2 components + manifest.")
    p.add_argument(
        "--only",
        nargs="+",
        choices=[
            "edgar",
            "sec8k",
            "benzinga",
            "earnings",
            "fomc",
            "gdelt",
            "chfinann_dojo",
            "eastmoney",
            "manifest",
        ],
        help="Run only specified component(s).",
    )
    p.add_argument(
        "--edgar-workers",
        type=int,
        default=10,
        help="Multiprocessing workers for SEC zip streaming.",
    )
    p.add_argument(
        "--eastmoney-delay",
        type=float,
        default=0.25,
        help="Polite sleep between Eastmoney API calls.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root: Path = args.root.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    steps = (
        [
            "edgar",
            "sec8k",
            "benzinga",
            "earnings",
            "fomc",
            "gdelt",
            "chfinann_dojo",
            "eastmoney",
            "manifest",
        ]
        if args.all or not args.only
        else args.only
    )
    for step in steps:
        t0 = time.monotonic()
        log(f"=== START {step} ===")
        if step == "edgar":
            fetch_edgar(root, workers=args.edgar_workers)
        elif step == "sec8k":
            fetch_sec8k(root)
        elif step == "benzinga":
            fetch_benzinga_and_yahoo(root)
        elif step == "earnings":
            fetch_earnings_calls(root)
        elif step == "fomc":
            fetch_fomc(root)
        elif step == "gdelt":
            fetch_gdelt(root)
        elif step == "chfinann_dojo":
            fetch_chfinann_and_dojo(root)
        elif step == "eastmoney":
            fetch_eastmoney_reports(root, delay=args.eastmoney_delay)
        elif step == "manifest":
            write_stage2_manifest(root)
        log(f"=== END {step} ({time.monotonic() - t0:.1f}s) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
