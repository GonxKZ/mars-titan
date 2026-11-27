"""Wave-9B Exhaustive China A-Share Historical Point-in-Time (PIT) Data Harvester (2006-2023).

Harvests legitimate, public, zero-API-key China A-share historical financial statements,
earnings pre-announcements, dividend/split proposals, quarterly shareholder counts, CSRC
statutory corporate disclosures, and pre-2006 long-history China/Asia/Global macro series
strictly sealed `< 2024-01-01` (`epoch_day < 19723`).

Hard ML4T Point-in-Time & Zero-Lookahead Invariants:
  1. **Strict `NOTICE_DATE` Requirement (ZERO Pre-IPO Backfill Leakage):**
     Every fundamental statement row with `NOTICE_DATE is None`/empty is HARD-REJECTED.
     `NOTICE_DATE` is NEVER inferred or imputed from `REPORT_DATE`.
     Similarly, `RPT_SHAREBONUS_DET` requires non-null `PLAN_NOTICE_DATE`,
     `RPT_HOLDERNUM_DET` requires non-null `HOLD_NOTICE_DATE` (NEVER `END_DATE`),
     `RPT_PUBLIC_OP_NEWPREDICT` requires non-null `NOTICE_DATE`, and CSRC disclosures
     require non-null `notice_date`.
  2. **Strict `< 2024-01-01` Temporal Seal (`epoch_day < 19723`):**
     Any record with `notice_date >= 2024-01-01`, `report_date >= 2024-01-01`, or
     `available_epoch >= 19723` is dropped at parse time (or raises
     `SealedHoldoutViolationError` under `strict_fail_on_2024=True`).
  3. **Strict `+1` Calendar-Day Processing Buffer (`available_epoch = notice_epoch + 1`):**
     All filings and corporate events become visible strictly on `NOTICE_DATE + 1d` (NEVER
     `REPORT_DATE`!). Fundamental, dividend, and shareholder-count records with
     `NOTICE_DATE < REPORT_DATE` are HARD-REJECTED.
  4. **Non-Retroactive Restatement Ordering:**
     Filings are sorted strictly by `(available_epoch, report_epoch)`. On any trading day `t`,
     ONLY filings with `available_epoch <= t` are visible; a later restatement takes effect
     strictly on its own `NOTICE_DATE + 1d`, NEVER retroactively, and older comparative rows
     NEVER overwrite a newer already-announced fiscal period.
  5. **Pre-2006 Causal Macro Warmup (`2004-2005 -> 2006-2023`):**
     Long-history FRED China/Asia/Global series (`1990-2023`, strictly `< 2024-01-01`) use
     conservative release lags (`+1d` US/FX daily, `month_end + 35d` monthly,
     `quarter_end + 65d` quarterly) warmed up causally on pre-2006 calendar history so `2006`
     CN macro coverage starts near `100%` on `2006-01-04` with zero lookahead.
"""

from __future__ import annotations

import argparse
import calendar
import dataclasses
import datetime
import gzip
import hashlib
import json
import math
import random
import subprocess
import threading
import time
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np

from mars_titan.data.external_multimodal_harvester_sota import (
    PRE_2024_DATE_LIMIT,
    PRE_2024_EPOCH_DAY_LIMIT,
    SealedHoldoutViolationError,
    _causal_diff_1d,
    _causal_log_ret_1d,
    _causal_rolling_zscore_1d,
    _clip_f32,
    _iso_to_epoch_day,
    _parse_float_safe,
    parse_fred_csv,
)

__all__ = [
    "CN_DISCLOSURE_NEG_TERMS",
    "CN_DISCLOSURE_POS_TERMS",
    "CN_LONG_MACRO_CATALOG",
    "CN_LONG_MACRO_FEATURE_NAMES",
    "CN_PIT_EVENT_DIM",
    "CN_PIT_EVENT_NAMES",
    "CN_PIT_FUNDAMENTAL_DIM",
    "CN_PIT_FUNDAMENTAL_NAMES",
    "CN_PIT_V9_SCHEMA_VERSION",
    "EASTMONEY_DATACENTER_TABLES",
    "PREDICT_TYPE_POLARITY",
    "PRE_2024_DATE_LIMIT",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "CnDisclosureRecord",
    "CnDividendEventRecord",
    "CnEastmoneyPitHarvester",
    "CnHolderNumRecord",
    "CnLongMacroSpec",
    "CnPitFundamentalRecord",
    "CnPredictEventRecord",
    "PitParseAudit",
    "SealedHoldoutViolationError",
    "align_cn_pit_events_to_panel",
    "align_cn_pit_fundamentals_to_panel",
    "build_cn_long_macro_pre2006",
    "compute_cn_pit_year_by_year_audit",
    "compute_file_sha256",
    "parse_cninfo_announcements_to_rows",
    "parse_eastmoney_announcements_pit",
    "parse_eastmoney_financial_tables_pit",
    "parse_eastmoney_holdernum_pit",
    "parse_eastmoney_predict_pit",
    "parse_eastmoney_sharebonus_pit",
    "run_full_cn_pit_harvest_v9",
    "score_cn_disclosure_title",
]

CN_PIT_V9_SCHEMA_VERSION: str = "cn_historical_pit_v9_sota_v1"
_EPOCH_ORIGIN = datetime.date(1970, 1, 1)
_DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
_EASTMONEY_DATACENTER_BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
_EASTMONEY_ANN_BASE = "https://np-anotice-stock.eastmoney.com/api/security/ann"
_CNINFO_STOCK_JSON_URL = "https://www.cninfo.com.cn/new/data/szse_stock.json"
_CNINFO_ANN_QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

CN_PIT_FUNDAMENTAL_NAMES: tuple[str, ...] = (
    "cn_pit_equity_to_assets",
    "cn_pit_debt_to_assets",
    "cn_pit_cash_to_assets",
    "cn_pit_current_ratio",
    "cn_pit_log_assets",
    "cn_pit_roe",
    "cn_pit_net_margin",
    "cn_pit_ocf_to_assets",
    "cn_pit_eps_yoy_surprise",
    "cn_pit_filing_fresh_flag",
)
CN_PIT_FUNDAMENTAL_DIM: int = len(CN_PIT_FUNDAMENTAL_NAMES)  # 10

CN_PIT_EVENT_NAMES: tuple[str, ...] = (
    "cn_evt_predict_polarity",
    "cn_evt_predict_amplitude",
    "cn_evt_dividend_split_intensity",
    "cn_evt_shareholder_concentration",
    "cn_evt_disclosure_intensity",
    "cn_evt_disclosure_sentiment",
)
CN_PIT_EVENT_DIM: int = len(CN_PIT_EVENT_NAMES)  # 6

# Deterministic CSRC / Eastmoney statutory earnings pre-announcement polarity mapping
PREDICT_TYPE_POLARITY: dict[str, float] = {
    "预增": 1.0,
    "扭亏": 1.0,
    "略增": 0.5,
    "减亏": 0.4,
    "续盈": 0.3,
    "不确定": 0.0,
    "略减": -0.5,
    "续亏": -0.7,
    "增亏": -0.9,
    "预减": -1.0,
    "首亏": -1.0,
}

# Deterministic Chinese CSRC statutory corporate disclosure financial lexicon
CN_DISCLOSURE_POS_TERMS: tuple[tuple[str, float], ...] = (
    ("业绩预增", 1.0),
    ("预增", 0.9),
    ("扭亏", 1.0),
    ("大幅增长", 0.9),
    ("业绩增长", 0.8),
    ("超预期", 0.9),
    ("回购", 0.7),
    ("增持", 0.7),
    ("股权激励", 0.6),
    ("员工持股", 0.5),
    ("中标", 0.7),
    ("重大合同", 0.7),
    ("战略合作", 0.5),
    ("分红", 0.5),
    ("派息", 0.5),
    ("权益分派", 0.5),
    ("利润分配", 0.4),
    ("获批", 0.6),
    ("核准", 0.5),
    ("获得认证", 0.5),
    ("复牌", 0.4),
    ("政府补助", 0.4),
    ("新产品", 0.4),
    ("专利", 0.4),
    ("略增", 0.4),
    ("续盈", 0.3),
    ("盈利", 0.4),
)

CN_DISCLOSURE_NEG_TERMS: tuple[tuple[str, float], ...] = (
    ("首亏", -1.0),
    ("续亏", -0.9),
    ("业绩预减", -1.0),
    ("预减", -0.9),
    ("业绩亏损", -1.0),
    ("亏损", -0.8),
    ("立案调查", -1.0),
    ("行政处罚", -1.0),
    ("退市风险", -1.0),
    ("警示函", -0.9),
    ("监管函", -0.8),
    ("问询函", -0.7),
    ("关注函", -0.7),
    ("纪律处分", -0.9),
    ("公开谴责", -0.9),
    ("通报批评", -0.8),
    ("违规", -0.8),
    ("诉讼", -0.7),
    ("仲裁", -0.7),
    ("违约", -0.9),
    ("冻结", -0.8),
    ("减值", -0.7),
    ("计提", -0.5),
    ("减持", -0.7),
    ("停牌", -0.6),
    ("风险提示", -0.7),
    ("异常波动", -0.4),
    ("终止", -0.6),
    ("更正", -0.4),
    ("道歉", -0.6),
    ("质押", -0.3),
    ("延期回复", -0.4),
    ("略减", -0.4),
    ("辞职", -0.3),
    ("下修", -0.6),
)

EASTMONEY_DATACENTER_TABLES: dict[str, dict[str, str]] = {
    "balance": {
        "reportName": "RPT_DMSK_FN_BALANCE",
        "columns": (
            "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,TOTAL_ASSETS,"
            "TOTAL_LIABILITIES,TOTAL_EQUITY,MONETARYFUNDS,CURRENT_RATIO,DEBT_ASSET_RATIO"
        ),
        "sortColumns": "REPORT_DATE",
    },
    "income": {
        "reportName": "RPT_DMSK_FN_INCOME",
        "columns": (
            "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,"
            "TOTAL_OPERATE_INCOME,PARENT_NETPROFIT,OPERATE_PROFIT"
        ),
        "sortColumns": "REPORT_DATE",
    },
    "cashflow": {
        "reportName": "RPT_DMSK_FN_CASHFLOW",
        "columns": "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,NETCASH_OPERATE",
        "sortColumns": "REPORT_DATE",
    },
    "cpd": {
        "reportName": "RPT_LICO_FN_CPD",
        "columns": (
            "SECURITY_CODE,REPORTDATE,NOTICE_DATE,BASIC_EPS,"
            "WEIGHTAVG_ROE,BPS,TOTAL_OPERATE_INCOME,PARENT_NETPROFIT"
        ),
        "sortColumns": "REPORTDATE",
    },
    "predict": {
        "reportName": "RPT_PUBLIC_OP_NEWPREDICT",
        "columns": (
            "SECURITY_CODE,REPORT_DATE,NOTICE_DATE,PREDICT_TYPE,"
            "PREDICT_AMT_LOWER,PREDICT_AMT_UPPER,ADD_AMP_LOWER,ADD_AMP_UPPER,IS_LATEST"
        ),
        "sortColumns": "NOTICE_DATE",
    },
    "sharebonus": {
        "reportName": "RPT_SHAREBONUS_DET",
        "columns": (
            "SECURITY_CODE,REPORT_DATE,PLAN_NOTICE_DATE,NOTICE_DATE,"
            "PRETAX_BONUS_RMB,BONUS_IT_RATIO,BONUS_RATIO,IT_RATIO"
        ),
        "sortColumns": "REPORT_DATE",
    },
    "holdernum": {
        "reportName": "RPT_HOLDERNUM_DET",
        "columns": (
            "SECURITY_CODE,END_DATE,HOLD_NOTICE_DATE,"
            "HOLDER_NUM,HOLDER_NUM_CHANGE,HOLDER_NUM_RATIO,PRE_HOLDER_NUM"
        ),
        "sortColumns": "END_DATE",
    },
}

_ANN_ERAS: tuple[tuple[str, str], ...] = (
    ("2006-01-01", "2011-12-31"),
    ("2012-01-01", "2017-12-31"),
    ("2018-01-01", "2023-12-31"),
)


@dataclasses.dataclass(frozen=True)
class CnLongMacroSpec:
    """Metadata for one pre-2006 long-history China/Asia/Global macro series."""

    key: str
    fred_id: str
    frequency: Literal["daily", "monthly", "quarterly"]
    pit_lag_days: int
    description: str


CN_LONG_MACRO_CATALOG: tuple[CnLongMacroSpec, ...] = (
    # Daily US/Global/FX series (+1d calendar lag for CN 15:00 CST close causality)
    CnLongMacroSpec("dexchus", "DEXCHUS", "daily", 1, "China/US Foreign Exchange Rate (1981-2023)"),
    CnLongMacroSpec("dexjpus", "DEXJPUS", "daily", 1, "Japan/US Foreign Exchange Rate (1971-2023)"),
    CnLongMacroSpec(
        "vxocls", "VXOCLS", "daily", 1, "CBOE S&P 100 Volatility Index VXO (1986-2021)"
    ),
    CnLongMacroSpec(
        "vixcls", "VIXCLS", "daily", 1, "CBOE S&P 500 Volatility Index VIX (1990-2023)"
    ),
    CnLongMacroSpec("baa10y", "BAA10Y", "daily", 1, "Moody's Baa minus 10Y Treasury (1986-2023)"),
    CnLongMacroSpec("aaa10y", "AAA10Y", "daily", 1, "Moody's Aaa minus 10Y Treasury (1983-2023)"),
    CnLongMacroSpec("dgs10", "DGS10", "daily", 1, "US 10Y Treasury Constant Maturity (1962-2023)"),
    CnLongMacroSpec("dgs2", "DGS2", "daily", 1, "US 2Y Treasury Constant Maturity (1976-2023)"),
    CnLongMacroSpec("t10y2y", "T10Y2Y", "daily", 1, "US 10Y-2Y Treasury Spread (1976-2023)"),
    CnLongMacroSpec("dff", "DFF", "daily", 1, "Federal Funds Effective Rate (1954-2023)"),
    # Monthly China/Global macro series (month_end + 35d conservative PIT lag)
    CnLongMacroSpec("cn_cpi", "CHNCPIALLMINMEI", "monthly", 35, "China CPI All Items (1993-2023)"),
    CnLongMacroSpec("cn_m2", "MYAGM2CNM189N", "monthly", 35, "China M2 Money Supply (1998-2023)"),
    CnLongMacroSpec(
        "cn_exports", "XTEXVA01CNM667S", "monthly", 35, "China Exports USD (1992-2023)"
    ),
    CnLongMacroSpec(
        "cn_imports", "XTIMVA01CNM667S", "monthly", 35, "China Imports USD (1992-2023)"
    ),
    CnLongMacroSpec(
        "cn_disc_rate", "INTDSRCNM193N", "monthly", 35, "China Discount Rate (1990-2023)"
    ),
    CnLongMacroSpec(
        "cn_rate3m", "IR3TIB01CNM156N", "monthly", 35, "China 3M Interbank Rate (1990-2023)"
    ),
    CnLongMacroSpec(
        "us_lt_yield", "IRLTLT01USM156N", "monthly", 35, "US 10Y Gov Bond Monthly (1953-2023)"
    ),
    CnLongMacroSpec(
        "us_gs10", "GS10", "monthly", 35, "US 10Y Constant Maturity Monthly (1953-2023)"
    ),
    CnLongMacroSpec(
        "cn_bis_reer", "RBCNBIS", "monthly", 35, "BIS China Real Broad EER (1994-2023)"
    ),
    CnLongMacroSpec("cn_oecd_cli", "CHNLOLITONOSTSAM", "monthly", 35, "OECD China CLI (1990-2023)"),
    CnLongMacroSpec("us_oecd_cli", "USALOLITONOSTSAM", "monthly", 35, "OECD US CLI (1990-2023)"),
    # Quarterly China macro series (quarter_end + 65d conservative PIT lag)
    CnLongMacroSpec(
        "cn_gdp_q", "CHNGDPNQDSMEI", "quarterly", 65, "China Nominal GDP Quarterly (1992-2023)"
    ),
    CnLongMacroSpec(
        "cn_credit_gdp_q", "QCNPAM770A", "quarterly", 65, "BIS China Credit-to-GDP (1995-2023)"
    ),
)

CN_LONG_MACRO_FEATURE_NAMES: tuple[str, ...] = (
    "cn_mac9_usdcny_ret21_z63",
    "cn_mac9_usdjpy_ret21_z63",
    "cn_mac9_global_vol_z63",
    "cn_mac9_global_vol_chg5_z63",
    "cn_mac9_baa10y_level_z63",
    "cn_mac9_credit_quality_spread_z63",
    "cn_mac9_us10y_chg21_z63",
    "cn_mac9_us_curve_2s10s_z63",
    "cn_mac9_cn_us_rate_diff_z63",
    "cn_mac9_cn_cpi_surprise",
    "cn_mac9_cn_m2_surprise",
    "cn_mac9_cn_trade_bal_surprise",
    "cn_mac9_cn_exports_surprise",
    "cn_mac9_cn_bis_reer_surprise",
    "cn_mac9_cn_oecd_cli_mom_z126",
    "cn_mac9_cn_gdp_credit_surprise",
)


# ---------------------------------------------------------------------------
# Strict PIT Dataclasses & Date / Audit Helpers
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CnPitFundamentalRecord:
    """Strictly Point-in-Time CN A-share financial disclosure (`available = NOTICE_DATE + 1d`)."""

    code6: str
    report_epoch: int
    notice_epoch: int
    available_epoch: int
    lag_days: int
    is_long_lag_restated: bool
    total_assets: float | None = None
    total_liabilities: float | None = None
    total_equity: float | None = None
    monetary_funds: float | None = None
    current_ratio: float | None = None
    debt_asset_ratio: float | None = None
    total_operate_income: float | None = None
    parent_netprofit: float | None = None
    operate_profit: float | None = None
    netcash_operate: float | None = None
    basic_eps: float | None = None
    weightavg_roe: float | None = None
    bps: float | None = None


@dataclasses.dataclass(frozen=True)
class CnPredictEventRecord:
    """One strictly Point-in-Time CN earnings pre-announcement (`业绩预告`)."""

    code6: str
    report_epoch: int
    notice_epoch: int
    available_epoch: int
    predict_type: str
    polarity: float
    amplitude_pct: float | None = None


@dataclasses.dataclass(frozen=True)
class CnDividendEventRecord:
    """One strictly Point-in-Time CN dividend & split plan (`PLAN_NOTICE_DATE + 1d`)."""

    code6: str
    report_epoch: int
    plan_notice_epoch: int
    available_epoch: int
    pretax_bonus_rmb: float = 0.0
    bonus_it_ratio: float = 0.0


@dataclasses.dataclass(frozen=True)
class CnHolderNumRecord:
    """One strictly Point-in-Time CN shareholder count disclosure (`HOLD_NOTICE_DATE + 1d`)."""

    code6: str
    end_epoch: int
    hold_notice_epoch: int
    available_epoch: int
    holder_num: float
    holder_num_ratio: float | None = None


@dataclasses.dataclass(frozen=True)
class CnDisclosureRecord:
    """One strictly Point-in-Time CSRC statutory corporate disclosure (`notice_date + 1d`)."""

    code6: str
    notice_epoch: int
    available_epoch: int
    title: str
    sentiment: float
    column_name: str = ""
    art_code: str = ""


@dataclasses.dataclass
class PitParseAudit:
    """Exact audit counters for PIT filtering & lag diagnostics."""

    source: str
    n_raw_rows: int = 0
    n_kept_rows: int = 0
    n_dropped_null_notice: int = 0
    n_dropped_null_report: int = 0
    n_dropped_post_2024: int = 0
    n_dropped_notice_before_report: int = 0
    n_dropped_invalid_values: int = 0
    n_long_lag_gt365: int = 0
    max_notice_epoch: int = -1
    max_available_epoch: int = -1
    lag_days_all: list[int] = dataclasses.field(default_factory=list)
    lag_days_early_annual_2006_2009: list[int] = dataclasses.field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        def _quantiles(vals: list[int]) -> dict[str, Any]:
            if not vals:
                return {"count": 0}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "count": int(len(arr)),
                "min": int(np.min(arr)),
                "p05": round(float(np.percentile(arr, 5)), 1),
                "p25": round(float(np.percentile(arr, 25)), 1),
                "p50": round(float(np.percentile(arr, 50)), 1),
                "p75": round(float(np.percentile(arr, 75)), 1),
                "p95": round(float(np.percentile(arr, 95)), 1),
                "max": int(np.max(arr)),
                "gt_365d_count": int(np.sum(arr > 365.0)),
                "gt_365d_pct": round(100.0 * float(np.mean(arr > 365.0)), 2),
            }

        return {
            "source": self.source,
            "n_raw_rows": int(self.n_raw_rows),
            "n_kept_rows": int(self.n_kept_rows),
            "n_dropped_null_notice": int(self.n_dropped_null_notice),
            "n_dropped_null_report": int(self.n_dropped_null_report),
            "n_dropped_post_2024": int(self.n_dropped_post_2024),
            "n_dropped_notice_before_report": int(self.n_dropped_notice_before_report),
            "n_dropped_invalid_values": int(self.n_dropped_invalid_values),
            "n_long_lag_gt365": int(self.n_long_lag_gt365),
            "max_notice_date": (
                _epoch_day_to_iso(self.max_notice_epoch) if self.max_notice_epoch >= 0 else None
            ),
            "max_available_date": (
                _epoch_day_to_iso(self.max_available_epoch)
                if self.max_available_epoch >= 0
                else None
            ),
            "max_available_epoch": int(self.max_available_epoch),
            "strictly_pre_2024": bool(
                self.max_available_epoch < PRE_2024_EPOCH_DAY_LIMIT
                and self.max_notice_epoch < PRE_2024_EPOCH_DAY_LIMIT
            ),
            "lag_days_distribution": _quantiles(self.lag_days_all),
            "early_2006_2009_annual_lag_days": _quantiles(self.lag_days_early_annual_2006_2009),
        }


def _epoch_day_to_iso(ep: int) -> str:
    return (_EPOCH_ORIGIN + datetime.timedelta(days=int(ep))).isoformat()


def _epoch_day_to_date(ep: int) -> datetime.date:
    return _EPOCH_ORIGIN + datetime.timedelta(days=int(ep))


def _parse_eastmoney_date_strict(raw: Any) -> int | None:
    """Parse Eastmoney `YYYY-MM-DD` / `YYYY-MM-DD HH:MM:SS` date strictly (None if missing/bad)."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in {"none", "null", "nan", "-", "--", "nat"}:
        return None
    day_part = s[:10]
    if len(day_part) != 10 or day_part[4] != "-" or day_part[7] != "-":
        return None
    try:
        return _iso_to_epoch_day(day_part)
    except ValueError:
        return None


def _normalize_code6(raw: Any) -> str:
    s = str(raw or "").strip().upper()
    if "." in s:
        s = s.split(".", 1)[0]
    digits = "".join(ch for ch in s if ch.isdigit())
    return digits.zfill(6) if digits else ""


def _safe_float(raw: Any) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        v = float(raw)
        return v if math.isfinite(v) else None
    return _parse_float_safe(str(raw))


def _annualize_ytd_factor(report_epoch: int) -> float:
    """Convert China A-share YTD cumulative flow metrics (Q1/H1/9M/FY) to annualized scale."""
    month = _epoch_day_to_date(report_epoch).month
    if month <= 3:
        return 4.0
    if month <= 6:
        return 2.0
    if month <= 9:
        return 4.0 / 3.0
    return 1.0


def compute_file_sha256(path: Path | str) -> str:
    """Compute streaming SHA-256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Strict Offline-Testable Eastmoney PIT Parsers (ZERO Lookahead!)
# ---------------------------------------------------------------------------


def parse_eastmoney_financial_tables_pit(
    *,
    balance_rows: Sequence[Mapping[str, Any]] = (),
    income_rows: Sequence[Mapping[str, Any]] = (),
    cashflow_rows: Sequence[Mapping[str, Any]] = (),
    cpd_rows: Sequence[Mapping[str, Any]] = (),
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[CnPitFundamentalRecord]], PitParseAudit]:
    """Parse & merge Eastmoney 4 financial tables strictly by `NOTICE_DATE + 1d`.

    Enforces HARD ML4T PIT invariants:
      - Drops EVERY row with `NOTICE_DATE is None` / empty / unparseable (NEVER imputed!).
      - Drops EVERY row with `REPORT_DATE` / `REPORTDATE` missing / unparseable.
      - Drops EVERY row with `NOTICE_DATE >= 2024-01-01` OR `REPORT_DATE >= 2024-01-01` OR
        `available_epoch >= 2024-01-01` (raises under `strict_fail_on_2024=True`).
      - Drops EVERY row with `NOTICE_DATE < REPORT_DATE`.
      - Merges fields from Balance/Income/Cashflow/CPD strictly on
        `(code6, available_epoch, report_epoch)`.
    """
    buf_days = max(1, int(processing_buffer_days))
    audit = PitParseAudit(source="eastmoney_financial_statements")

    # Keyed by (code6, available_epoch, report_epoch) -> merged field dict
    merged: dict[tuple[str, int, int], dict[str, Any]] = {}

    table_specs: list[tuple[str, Sequence[Mapping[str, Any]], str]] = [
        ("balance", balance_rows, "REPORT_DATE"),
        ("income", income_rows, "REPORT_DATE"),
        ("cashflow", cashflow_rows, "REPORT_DATE"),
        ("cpd", cpd_rows, "REPORTDATE"),
    ]

    for tbl_name, rows, rep_col in table_specs:
        for row in rows:
            audit.n_raw_rows += 1
            code6 = _normalize_code6(row.get("SECURITY_CODE"))
            if len(code6) != 6:
                audit.n_dropped_invalid_values += 1
                continue

            notice_ep = _parse_eastmoney_date_strict(row.get("NOTICE_DATE"))
            if notice_ep is None:
                audit.n_dropped_null_notice += 1
                continue

            rep_raw = row.get(rep_col)
            if rep_raw is None and rep_col == "REPORTDATE":
                rep_raw = row.get("REPORT_DATE")
            report_ep = _parse_eastmoney_date_strict(rep_raw)
            if report_ep is None:
                audit.n_dropped_null_report += 1
                continue

            avail_ep = notice_ep + buf_days
            if (
                notice_ep >= PRE_2024_EPOCH_DAY_LIMIT
                or report_ep >= PRE_2024_EPOCH_DAY_LIMIT
                or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT
            ):
                audit.n_dropped_post_2024 += 1
                if strict_fail_on_2024:
                    raise SealedHoldoutViolationError(
                        f"Eastmoney {tbl_name} >=2024 seal violation for {code6}: "
                        f"notice={_epoch_day_to_iso(notice_ep)} "
                        f"report={_epoch_day_to_iso(report_ep)}"
                    )
                continue

            if notice_ep < report_ep:
                audit.n_dropped_notice_before_report += 1
                continue

            key = (code6, avail_ep, report_ep)
            slot = merged.setdefault(
                key,
                {
                    "code6": code6,
                    "report_epoch": report_ep,
                    "notice_epoch": notice_ep,
                    "available_epoch": avail_ep,
                },
            )

            if tbl_name == "balance":
                for src_k, dst_k in (
                    ("TOTAL_ASSETS", "total_assets"),
                    ("TOTAL_LIABILITIES", "total_liabilities"),
                    ("TOTAL_EQUITY", "total_equity"),
                    ("MONETARYFUNDS", "monetary_funds"),
                    ("CURRENT_RATIO", "current_ratio"),
                    ("DEBT_ASSET_RATIO", "debt_asset_ratio"),
                ):
                    v = _safe_float(row.get(src_k))
                    if v is not None:
                        slot[dst_k] = v
            elif tbl_name == "income":
                for src_k, dst_k in (
                    ("TOTAL_OPERATE_INCOME", "total_operate_income"),
                    ("PARENT_NETPROFIT", "parent_netprofit"),
                    ("OPERATE_PROFIT", "operate_profit"),
                ):
                    v = _safe_float(row.get(src_k))
                    if v is not None:
                        slot[dst_k] = v
            elif tbl_name == "cashflow":
                v = _safe_float(row.get("NETCASH_OPERATE"))
                if v is not None:
                    slot["netcash_operate"] = v
            elif tbl_name == "cpd":
                for src_k, dst_k in (
                    ("BASIC_EPS", "basic_eps"),
                    ("WEIGHTAVG_ROE", "weightavg_roe"),
                    ("BPS", "bps"),
                ):
                    v = _safe_float(row.get(src_k))
                    if v is not None:
                        slot[dst_k] = v
                # Use CPD income/profit ONLY as fallback when primary INCOME table lacked it
                for src_k, dst_k in (
                    ("TOTAL_OPERATE_INCOME", "total_operate_income"),
                    ("PARENT_NETPROFIT", "parent_netprofit"),
                ):
                    if dst_k not in slot:
                        v = _safe_float(row.get(src_k))
                        if v is not None:
                            slot[dst_k] = v

    by_code: dict[str, list[CnPitFundamentalRecord]] = {}
    for (code6, avail_ep, report_ep), slot in sorted(merged.items()):
        # Ensure at least one genuine accounting number is present
        has_core = any(
            slot.get(k) is not None
            for k in (
                "total_assets",
                "total_equity",
                "total_operate_income",
                "parent_netprofit",
                "basic_eps",
                "netcash_operate",
            )
        )
        if not has_core:
            audit.n_dropped_invalid_values += 1
            continue

        notice_ep = int(slot["notice_epoch"])
        lag_d = int(notice_ep - report_ep)
        is_long_lag = bool(lag_d > 365)
        if is_long_lag:
            audit.n_long_lag_gt365 += 1
        audit.lag_days_all.append(lag_d)
        rep_dt = _epoch_day_to_date(report_ep)
        if 2006 <= rep_dt.year <= 2009 and rep_dt.month == 12:
            audit.lag_days_early_annual_2006_2009.append(lag_d)

        audit.n_kept_rows += 1
        audit.max_notice_epoch = max(audit.max_notice_epoch, notice_ep)
        audit.max_available_epoch = max(audit.max_available_epoch, avail_ep)

        rec = CnPitFundamentalRecord(
            code6=code6,
            report_epoch=report_ep,
            notice_epoch=notice_ep,
            available_epoch=avail_ep,
            lag_days=lag_d,
            is_long_lag_restated=is_long_lag,
            total_assets=slot.get("total_assets"),
            total_liabilities=slot.get("total_liabilities"),
            total_equity=slot.get("total_equity"),
            monetary_funds=slot.get("monetary_funds"),
            current_ratio=slot.get("current_ratio"),
            debt_asset_ratio=slot.get("debt_asset_ratio"),
            total_operate_income=slot.get("total_operate_income"),
            parent_netprofit=slot.get("parent_netprofit"),
            operate_profit=slot.get("operate_profit"),
            netcash_operate=slot.get("netcash_operate"),
            basic_eps=slot.get("basic_eps"),
            weightavg_roe=slot.get("weightavg_roe"),
            bps=slot.get("bps"),
        )
        by_code.setdefault(code6, []).append(rec)

    for recs in by_code.values():
        recs.sort(key=lambda r: (r.available_epoch, r.report_epoch))

    return by_code, audit


def parse_eastmoney_predict_pit(
    rows: Sequence[Mapping[str, Any]],
    *,
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[CnPredictEventRecord]], PitParseAudit]:
    """Parse Eastmoney `RPT_PUBLIC_OP_NEWPREDICT` earnings pre-announcements (`NOTICE_DATE + 1d`).

    Note: Earnings pre-announcements (`业绩预告`) legitimately announce BEFORE `REPORT_DATE`
    (e.g., guiding Q4 earnings in October Q3 filings), so `NOTICE_DATE < REPORT_DATE` is valid
    guidance while `NOTICE_DATE is None` and `>= 2024-01-01` are strictly rejected!
    """
    buf_days = max(1, int(processing_buffer_days))
    audit = PitParseAudit(source="eastmoney_predict")
    dedup: dict[tuple[str, int, int, str], CnPredictEventRecord] = {}

    for row in rows:
        audit.n_raw_rows += 1
        code6 = _normalize_code6(row.get("SECURITY_CODE"))
        if len(code6) != 6:
            audit.n_dropped_invalid_values += 1
            continue

        notice_ep = _parse_eastmoney_date_strict(row.get("NOTICE_DATE"))
        if notice_ep is None:
            audit.n_dropped_null_notice += 1
            continue

        report_ep = _parse_eastmoney_date_strict(row.get("REPORT_DATE"))
        if report_ep is None:
            audit.n_dropped_null_report += 1
            continue

        avail_ep = notice_ep + buf_days
        if (
            notice_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or report_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT
        ):
            audit.n_dropped_post_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney predict >=2024 seal violation for {code6}: "
                    f"notice={_epoch_day_to_iso(notice_ep)}"
                )
            continue

        ptype = str(row.get("PREDICT_TYPE") or "").strip()
        polarity = float(PREDICT_TYPE_POLARITY.get(ptype, 0.0))

        lo = _safe_float(row.get("ADD_AMP_LOWER"))
        hi = _safe_float(row.get("ADD_AMP_UPPER"))
        amp: float | None = None
        if lo is not None and hi is not None:
            amp = 0.5 * (lo + hi)
        elif lo is not None:
            amp = lo
        elif hi is not None:
            amp = hi

        dkey = (code6, avail_ep, report_ep, ptype)
        rec = CnPredictEventRecord(
            code6=code6,
            report_epoch=report_ep,
            notice_epoch=notice_ep,
            available_epoch=avail_ep,
            predict_type=ptype,
            polarity=polarity,
            amplitude_pct=amp,
        )
        # Prefer records with finite amplitude when deduplicating identical notices
        prev = dedup.get(dkey)
        if prev is None or (prev.amplitude_pct is None and amp is not None):
            dedup[dkey] = rec

    by_code: dict[str, list[CnPredictEventRecord]] = {}
    for rec in sorted(dedup.values(), key=lambda r: (r.code6, r.available_epoch, r.report_epoch)):
        audit.n_kept_rows += 1
        audit.max_notice_epoch = max(audit.max_notice_epoch, rec.notice_epoch)
        audit.max_available_epoch = max(audit.max_available_epoch, rec.available_epoch)
        audit.lag_days_all.append(int(rec.notice_epoch - rec.report_epoch))
        by_code.setdefault(rec.code6, []).append(rec)

    return by_code, audit


def parse_eastmoney_sharebonus_pit(
    rows: Sequence[Mapping[str, Any]],
    *,
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[CnDividendEventRecord]], PitParseAudit]:
    """Parse Eastmoney `RPT_SHAREBONUS_DET` strictly by `PLAN_NOTICE_DATE + 1d`."""
    buf_days = max(1, int(processing_buffer_days))
    audit = PitParseAudit(source="eastmoney_sharebonus")
    dedup: dict[tuple[str, int, int], CnDividendEventRecord] = {}

    for row in rows:
        audit.n_raw_rows += 1
        code6 = _normalize_code6(row.get("SECURITY_CODE"))
        if len(code6) != 6:
            audit.n_dropped_invalid_values += 1
            continue

        # STRICT: PLAN_NOTICE_DATE is mandatory (NEVER infer from REPORT_DATE / EX_DIVIDEND_DATE!)
        plan_ep = _parse_eastmoney_date_strict(row.get("PLAN_NOTICE_DATE"))
        if plan_ep is None:
            audit.n_dropped_null_notice += 1
            continue

        report_ep = _parse_eastmoney_date_strict(row.get("REPORT_DATE"))
        if report_ep is None:
            audit.n_dropped_null_report += 1
            continue

        avail_ep = plan_ep + buf_days
        if (
            plan_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or report_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT
        ):
            audit.n_dropped_post_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney sharebonus >=2024 seal violation for {code6}: "
                    f"plan_notice={_epoch_day_to_iso(plan_ep)}"
                )
            continue

        if plan_ep < report_ep:
            audit.n_dropped_notice_before_report += 1
            continue

        cash_rmb = _safe_float(row.get("PRETAX_BONUS_RMB"))
        cash_val = max(0.0, cash_rmb) if cash_rmb is not None else 0.0

        b_it = _safe_float(row.get("BONUS_IT_RATIO"))
        if b_it is None:
            b_r = _safe_float(row.get("BONUS_RATIO")) or 0.0
            i_r = _safe_float(row.get("IT_RATIO")) or 0.0
            b_it = b_r + i_r
        split_val = max(0.0, float(b_it))

        if cash_val <= 0.0 and split_val <= 0.0:
            audit.n_dropped_invalid_values += 1
            continue

        dkey = (code6, avail_ep, report_ep)
        dedup[dkey] = CnDividendEventRecord(
            code6=code6,
            report_epoch=report_ep,
            plan_notice_epoch=plan_ep,
            available_epoch=avail_ep,
            pretax_bonus_rmb=cash_val,
            bonus_it_ratio=split_val,
        )

    by_code: dict[str, list[CnDividendEventRecord]] = {}
    for rec in sorted(dedup.values(), key=lambda r: (r.code6, r.available_epoch, r.report_epoch)):
        audit.n_kept_rows += 1
        audit.max_notice_epoch = max(audit.max_notice_epoch, rec.plan_notice_epoch)
        audit.max_available_epoch = max(audit.max_available_epoch, rec.available_epoch)
        lag_d = int(rec.plan_notice_epoch - rec.report_epoch)
        if lag_d > 365:
            audit.n_long_lag_gt365 += 1
        audit.lag_days_all.append(lag_d)
        by_code.setdefault(rec.code6, []).append(rec)

    return by_code, audit


def parse_eastmoney_holdernum_pit(
    rows: Sequence[Mapping[str, Any]],
    *,
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[CnHolderNumRecord]], PitParseAudit]:
    """Parse `RPT_HOLDERNUM_DET` strictly by `HOLD_NOTICE_DATE + 1d` (never `END_DATE`)."""
    buf_days = max(1, int(processing_buffer_days))
    audit = PitParseAudit(source="eastmoney_holdernum")
    dedup: dict[tuple[str, int, int], CnHolderNumRecord] = {}

    for row in rows:
        audit.n_raw_rows += 1
        code6 = _normalize_code6(row.get("SECURITY_CODE"))
        if len(code6) != 6:
            audit.n_dropped_invalid_values += 1
            continue

        # STRICT: require explicit announcement date (`HOLD_NOTICE_DATE` or `NOTICE_DATE`)
        # NEVER fall back to `END_DATE`!
        raw_nd = row.get("HOLD_NOTICE_DATE")
        if raw_nd is None and "HOLD_NOTICE_DATE" not in row:
            raw_nd = row.get("NOTICE_DATE")
        notice_ep = _parse_eastmoney_date_strict(raw_nd)
        if notice_ep is None:
            audit.n_dropped_null_notice += 1
            continue

        end_ep = _parse_eastmoney_date_strict(row.get("END_DATE"))
        if end_ep is None:
            audit.n_dropped_null_report += 1
            continue

        avail_ep = notice_ep + buf_days
        if (
            notice_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or end_ep >= PRE_2024_EPOCH_DAY_LIMIT
            or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT
        ):
            audit.n_dropped_post_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney holdernum >=2024 seal violation for {code6}: "
                    f"hold_notice={_epoch_day_to_iso(notice_ep)}"
                )
            continue

        if notice_ep < end_ep:
            audit.n_dropped_notice_before_report += 1
            continue

        h_num = _safe_float(row.get("HOLDER_NUM"))
        if h_num is None or h_num <= 0.0:
            audit.n_dropped_invalid_values += 1
            continue
        h_ratio = _safe_float(row.get("HOLDER_NUM_RATIO"))

        dkey = (code6, avail_ep, end_ep)
        dedup[dkey] = CnHolderNumRecord(
            code6=code6,
            end_epoch=end_ep,
            hold_notice_epoch=notice_ep,
            available_epoch=avail_ep,
            holder_num=float(h_num),
            holder_num_ratio=h_ratio,
        )

    by_code: dict[str, list[CnHolderNumRecord]] = {}
    for rec in sorted(dedup.values(), key=lambda r: (r.code6, r.available_epoch, r.end_epoch)):
        audit.n_kept_rows += 1
        audit.max_notice_epoch = max(audit.max_notice_epoch, rec.hold_notice_epoch)
        audit.max_available_epoch = max(audit.max_available_epoch, rec.available_epoch)
        lag_d = int(rec.hold_notice_epoch - rec.end_epoch)
        if lag_d > 365:
            audit.n_long_lag_gt365 += 1
        audit.lag_days_all.append(lag_d)
        by_code.setdefault(rec.code6, []).append(rec)

    return by_code, audit


def score_cn_disclosure_title(title: str, column_name: str = "") -> float:
    """Deterministic Chinese CSRC statutory disclosure sentiment scorer in `[-1.0, 1.0]`."""
    text = f"{title or ''} {column_name or ''}".strip()
    if not text:
        return 0.0
    score = 0.0
    matched_pos = 0
    matched_neg = 0
    for term, weight in CN_DISCLOSURE_POS_TERMS:
        if term in text:
            score += weight
            matched_pos += 1
    for term, weight in CN_DISCLOSURE_NEG_TERMS:
        if term in text:
            score += weight
            matched_neg += 1
    if matched_pos == 0 and matched_neg == 0:
        return 0.0
    return float(math.tanh(score))


def parse_cninfo_announcements_to_rows(
    items: Sequence[Mapping[str, Any]], *, code6: str
) -> list[dict[str, Any]]:
    """Convert official CSRC CNINFO announcement items to canonical CST `notice_date` rows.

    CRITICAL TIMEZONE CAUSALITY: CNINFO `announcementTime` is a Unix epoch in milliseconds
    representing Beijing midnight (`UTC+8`). Converting strictly in `Asia/Shanghai` prevents
    a `-1d` UTC shift (which would otherwise introduce 1-day lookahead!).
    """
    c6 = _normalize_code6(code6)
    out: list[dict[str, Any]] = []
    for item in items:
        ts_ms = item.get("announcementTime")
        if ts_ms is None:
            continue
        try:
            dt_cst = datetime.datetime.fromtimestamp(float(ts_ms) / 1000.0, tz=_SHANGHAI_TZ)
        except (TypeError, ValueError, OSError, OverflowError):
            continue
        title = str(item.get("announcementTitle") or "").strip()
        art_id = str(item.get("announcementId") or "").strip()
        col_name = str(item.get("announcementTypeName") or "").strip()
        out.append(
            {
                "stock_code": c6,
                "art_code": f"CNINFO_{art_id}" if art_id else "",
                "notice_date": dt_cst.date().isoformat(),
                "title": title,
                "col_name": col_name,
            }
        )
    return out


def parse_eastmoney_announcements_pit(
    rows: Sequence[Mapping[str, Any]],
    *,
    default_code6: str = "",
    processing_buffer_days: int = 1,
    strict_fail_on_2024: bool = False,
) -> tuple[dict[str, list[CnDisclosureRecord]], PitParseAudit]:
    """Parse Eastmoney CSRC statutory corporate disclosures strictly by `notice_date + 1d`."""
    buf_days = max(1, int(processing_buffer_days))
    audit = PitParseAudit(source="eastmoney_csrc_announcements")
    seen_keys: set[tuple[str, str]] = set()
    by_code: dict[str, list[CnDisclosureRecord]] = {}
    fallback_c6 = _normalize_code6(default_code6)

    for row in rows:
        audit.n_raw_rows += 1
        c6 = fallback_c6
        if not c6:
            c6 = _normalize_code6(row.get("stock_code") or row.get("SECURITY_CODE"))
        if not c6:
            codes_lst = row.get("codes")
            if isinstance(codes_lst, list) and codes_lst:
                c6 = _normalize_code6(codes_lst[0].get("stock_code"))
        if len(c6) != 6:
            audit.n_dropped_invalid_values += 1
            continue

        notice_ep = _parse_eastmoney_date_strict(row.get("notice_date"))
        if notice_ep is None:
            audit.n_dropped_null_notice += 1
            continue

        avail_ep = notice_ep + buf_days
        if notice_ep >= PRE_2024_EPOCH_DAY_LIMIT or avail_ep >= PRE_2024_EPOCH_DAY_LIMIT:
            audit.n_dropped_post_2024 += 1
            if strict_fail_on_2024:
                raise SealedHoldoutViolationError(
                    f"Eastmoney announcement >=2024 seal violation for {c6}: "
                    f"notice={_epoch_day_to_iso(notice_ep)}"
                )
            continue

        title = str(row.get("title") or row.get("title_ch") or "").strip()
        col_name = str(row.get("col_name") or "").strip()
        if not col_name:
            cols = row.get("columns")
            if isinstance(cols, list) and cols and isinstance(cols[0], Mapping):
                col_name = str(cols[0].get("column_name") or "").strip()
        art_code = str(row.get("art_code") or "").strip()
        dedup_id = art_code if art_code else f"{notice_ep}:{title[:80]}"
        dk = (c6, dedup_id)
        if dk in seen_keys:
            continue
        seen_keys.add(dk)

        sent = score_cn_disclosure_title(title, col_name)
        audit.n_kept_rows += 1
        audit.max_notice_epoch = max(audit.max_notice_epoch, notice_ep)
        audit.max_available_epoch = max(audit.max_available_epoch, avail_ep)
        by_code.setdefault(c6, []).append(
            CnDisclosureRecord(
                code6=c6,
                notice_epoch=notice_ep,
                available_epoch=avail_ep,
                title=title,
                sentiment=sent,
                column_name=col_name,
                art_code=art_code,
            )
        )

    for recs in by_code.values():
        recs.sort(key=lambda r: (r.available_epoch, r.notice_epoch, r.art_code))

    return by_code, audit


# ---------------------------------------------------------------------------
# Strictly Causal Panel Alignment Engines (`[T, N, F]`, ZERO Lookahead!)
# ---------------------------------------------------------------------------


def align_cn_pit_fundamentals_to_panel(
    records_by_code6: Mapping[str, Sequence[CnPitFundamentalRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
) -> dict[str, Any]:
    """Align CN Eastmoney PIT fundamentals strictly by `available_epoch = NOTICE_DATE + 1d`.

    Non-retroactive restatement guarantee:
      - Events are ordered by `(available_epoch, report_epoch)`.
      - Latest-period accounting state updates ONLY when `r.report_epoch >= latest_report_epoch`
        (so same-period restatements take effect strictly on their own `NOTICE_DATE + 1d`,
        newer periods advance causally, and stale comparative rows never overwrite a newer
        already-announced quarter!).
      - `eps_yoy_surprise` compares `BASIC_EPS` against the causally-known same-fiscal-quarter
        prior-year `BASIC_EPS` ALREADY disclosed prior to `r.available_epoch`!

    Returns dict containing:
      - `features`: float32 `[T, N, 10]` (bounded finite economic coordinates, 0.0 when unobserved)
      - `feature_names`: tuple[str, ...]
      - `real_fund_mask`: bool `[T, N]` (`True` ONLY when a real PIT filing has `available <= t`)
      - `is_filing_day`: bool `[T, N]` (`True` on exact session a new filing becomes available)
      - `staleness_days`: float32 `[T, N]` (days since latest `available_epoch`, `-1.0` unobserved)
      - `max_available_epoch`: int
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target CN session calendar violates < 2024 seal: max_epoch={int(np.max(sess64))}"
        )

    feats = np.zeros((t_len, n_a, CN_PIT_FUNDAMENTAL_DIM), dtype=np.float32)
    real_mask = np.zeros((t_len, n_a), dtype=bool)
    is_fday = np.zeros((t_len, n_a), dtype=bool)
    stale = np.full((t_len, n_a), -1.0, dtype=np.float32)
    max_avail_ep = -1

    if t_len == 0 or n_a == 0 or not records_by_code6:
        return {
            "features": feats,
            "feature_names": CN_PIT_FUNDAMENTAL_NAMES,
            "real_fund_mask": real_mask,
            "is_filing_day": is_fday,
            "staleness_days": stale,
            "max_available_epoch": max_avail_ep,
        }

    for j, raw_tk in enumerate(tickers):
        code6 = _normalize_code6(raw_tk)
        recs = records_by_code6.get(code6)
        if not recs:
            continue
        valid_r = sorted(
            (
                r
                for r in recs
                if r.available_epoch < PRE_2024_EPOCH_DAY_LIMIT
                and r.notice_epoch < PRE_2024_EPOCH_DAY_LIMIT
                and r.report_epoch < PRE_2024_EPOCH_DAY_LIMIT
                and r.notice_epoch >= r.report_epoch
            ),
            key=lambda r: (r.available_epoch, r.report_epoch),
        )
        if not valid_r:
            continue

        n_r = len(valid_r)
        avail_eps = np.asarray([r.available_epoch for r in valid_r], dtype=np.int64)
        max_avail_ep = max(max_avail_ep, int(avail_eps[-1]))

        # Causal state vectors at each sequential filing event k = 0 .. n_r - 1
        s_eq_a = np.zeros((n_r,), dtype=np.float64)
        s_debt_a = np.zeros((n_r,), dtype=np.float64)
        s_cash_a = np.zeros((n_r,), dtype=np.float64)
        s_curr = np.zeros((n_r,), dtype=np.float64)
        s_log_a = np.zeros((n_r,), dtype=np.float64)
        s_roe = np.zeros((n_r,), dtype=np.float64)
        s_nm = np.zeros((n_r,), dtype=np.float64)
        s_ocf_a = np.zeros((n_r,), dtype=np.float64)
        s_eps_surp = np.zeros((n_r,), dtype=np.float64)
        s_valid = np.zeros((n_r,), dtype=bool)

        latest_rep_ep = -(10**9)
        cur_assets = math.nan
        cur_liab = math.nan
        cur_eq = math.nan
        cur_cash = math.nan
        cur_cr = math.nan
        cur_dar = math.nan
        cur_rev = math.nan
        cur_np = math.nan
        cur_ocf = math.nan
        cur_roe = math.nan
        cur_ann_f = 1.0
        cur_eps_surp = 0.0

        # Causally known EPS indexed strictly by (fiscal_year, fiscal_month) as announced
        known_eps_ym: dict[tuple[int, int], float] = {}

        for k, r in enumerate(valid_r):
            rep_dt = _epoch_day_to_date(r.report_epoch)
            ym = (rep_dt.year, rep_dt.month)

            # Update causal YoY EPS surprise using strictly prior-announced same-quarter EPS
            if r.basic_eps is not None and math.isfinite(r.basic_eps):
                prev_yoy_eps = known_eps_ym.get((rep_dt.year - 1, rep_dt.month))
                if r.report_epoch >= latest_rep_ep and prev_yoy_eps is not None:
                    raw_surp = (float(r.basic_eps) - prev_yoy_eps) / (abs(prev_yoy_eps) + 0.10)
                    cur_eps_surp = max(-5.0, min(5.0, raw_surp))
                # Record EPS causally at this announcement time (available_epoch)
                known_eps_ym[ym] = float(r.basic_eps)

            # Update active latest-period accounting state ONLY for same-or-newer fiscal period!
            if r.report_epoch >= latest_rep_ep:
                latest_rep_ep = r.report_epoch
                cur_ann_f = _annualize_ytd_factor(r.report_epoch)
                if r.total_assets is not None and r.total_assets > 0.0:
                    cur_assets = float(r.total_assets)
                if r.total_liabilities is not None and r.total_liabilities >= 0.0:
                    cur_liab = float(r.total_liabilities)
                if r.total_equity is not None:
                    cur_eq = float(r.total_equity)
                if r.monetary_funds is not None and r.monetary_funds >= 0.0:
                    cur_cash = float(r.monetary_funds)
                if r.current_ratio is not None and r.current_ratio >= 0.0:
                    cur_cr = float(r.current_ratio)
                if r.debt_asset_ratio is not None and r.debt_asset_ratio >= 0.0:
                    cur_dar = float(r.debt_asset_ratio)
                if r.total_operate_income is not None:
                    cur_rev = float(r.total_operate_income)
                if r.parent_netprofit is not None:
                    cur_np = float(r.parent_netprofit)
                if r.netcash_operate is not None:
                    cur_ocf = float(r.netcash_operate)
                if r.weightavg_roe is not None:
                    cur_roe = float(r.weightavg_roe)

            # Compute bounded finite coordinates from causal state at filing k
            has_any = False
            if math.isfinite(cur_assets) and cur_assets > 0.0:
                has_any = True
                s_log_a[k] = math.log1p(cur_assets)
                if math.isfinite(cur_eq):
                    s_eq_a[k] = max(-2.0, min(2.0, cur_eq / cur_assets))
                elif math.isfinite(cur_dar):
                    s_eq_a[k] = max(-2.0, min(2.0, 1.0 - cur_dar / 100.0))
                if math.isfinite(cur_liab):
                    s_debt_a[k] = max(0.0, min(3.0, cur_liab / cur_assets))
                elif math.isfinite(cur_dar):
                    s_debt_a[k] = max(0.0, min(3.0, cur_dar / 100.0))
                if math.isfinite(cur_cash):
                    s_cash_a[k] = max(0.0, min(2.0, cur_cash / cur_assets))
                if math.isfinite(cur_ocf):
                    s_ocf_a[k] = max(-2.0, min(2.0, (cur_ann_f * cur_ocf) / cur_assets))
            elif math.isfinite(cur_dar):
                has_any = True
                s_debt_a[k] = max(0.0, min(3.0, cur_dar / 100.0))
                s_eq_a[k] = max(-2.0, min(2.0, 1.0 - cur_dar / 100.0))

            if math.isfinite(cur_cr):
                has_any = True
                s_curr[k] = math.log1p(min(20.0, max(0.0, cur_cr)))

            if math.isfinite(cur_roe):
                has_any = True
                s_roe[k] = max(-2.0, min(2.0, (cur_ann_f * cur_roe) / 100.0))
            elif math.isfinite(cur_np) and math.isfinite(cur_eq) and cur_eq > 0.0:
                has_any = True
                s_roe[k] = max(-2.0, min(2.0, (cur_ann_f * cur_np) / cur_eq))

            if math.isfinite(cur_np) and math.isfinite(cur_rev) and abs(cur_rev) > 1e-6:
                has_any = True
                s_nm[k] = max(-3.0, min(3.0, cur_np / abs(cur_rev)))

            if cur_eps_surp != 0.0:
                has_any = True
            s_eps_surp[k] = cur_eps_surp
            s_valid[k] = has_any

        # Strict backward PIT join (`available_epoch <= session_epoch`)
        pos = np.searchsorted(avail_eps, sess64, side="right") - 1
        last_idx = -1
        for t in range(t_len):
            idx = int(pos[t])
            if idx < 0 or not s_valid[idx]:
                continue
            age_d = float(max(0, int(sess64[t]) - int(avail_eps[idx])))
            real_mask[t, j] = True
            stale[t, j] = np.float32(age_d)
            if idx != last_idx:
                is_fday[t, j] = True
                last_idx = idx
            fresh = math.exp(-age_d / 14.0)
            feats[t, j, 0] = np.float32(s_eq_a[idx])
            feats[t, j, 1] = np.float32(s_debt_a[idx])
            feats[t, j, 2] = np.float32(s_cash_a[idx])
            feats[t, j, 3] = np.float32(s_curr[idx])
            feats[t, j, 4] = np.float32(s_log_a[idx])
            feats[t, j, 5] = np.float32(s_roe[idx])
            feats[t, j, 6] = np.float32(s_nm[idx])
            feats[t, j, 7] = np.float32(s_ocf_a[idx])
            feats[t, j, 8] = np.float32(s_eps_surp[idx])
            feats[t, j, 9] = np.float32(fresh)

    return {
        "features": feats,
        "feature_names": CN_PIT_FUNDAMENTAL_NAMES,
        "real_fund_mask": real_mask,
        "is_filing_day": is_fday,
        "staleness_days": stale,
        "max_available_epoch": int(max_avail_ep),
    }


def align_cn_pit_events_to_panel(
    *,
    predict_by_code6: Mapping[str, Sequence[CnPredictEventRecord]],
    dividend_by_code6: Mapping[str, Sequence[CnDividendEventRecord]],
    holder_by_code6: Mapping[str, Sequence[CnHolderNumRecord]],
    ann_by_code6: Mapping[str, Sequence[CnDisclosureRecord]],
    tickers: Sequence[str],
    session_epochs: np.ndarray,
    event_window_sessions: int = 20,
) -> dict[str, Any]:
    """Align all 4 CN statutory corporate event streams strictly by `announce_date + 1d`.

    Produces `[T, N, 6]` FP32 features (ZERO NaN/Inf) + exact honest observation masks:
      0. `cn_evt_predict_polarity`: earnings guidance polarity decayed causally (20 sessions)
      1. `cn_evt_predict_amplitude`: signed log profit-change midpoint amplitude (20 sessions)
      2. `cn_evt_dividend_split_intensity`: cash dividend + bonus/transfer intensity (20 sessions)
      3. `cn_evt_shareholder_concentration`: `-log(holder_num_t / holder_num_prev)` carried causally
      4. `cn_evt_disclosure_intensity`: CSRC disclosure `log1p(count)` with 5-session causal decay
      5. `cn_evt_disclosure_sentiment`: CSRC disclosure lexicon sentiment (5-session causal decay)
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    n_a = int(len(tickers))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError(
            f"Target CN session calendar violates < 2024 seal: max_epoch={int(np.max(sess64))}"
        )

    feats = np.zeros((t_len, n_a, CN_PIT_EVENT_DIM), dtype=np.float32)
    predict_day = np.zeros((t_len, n_a), dtype=bool)
    dividend_day = np.zeros((t_len, n_a), dtype=bool)
    holder_day = np.zeros((t_len, n_a), dtype=bool)
    holder_obs = np.zeros((t_len, n_a), dtype=bool)
    ann_day = np.zeros((t_len, n_a), dtype=bool)
    event_window_mask = np.zeros((t_len, n_a), dtype=bool)
    ann_window_mask = np.zeros((t_len, n_a), dtype=bool)
    max_avail_ep = -1

    if t_len == 0 or n_a == 0:
        return {
            "features": feats,
            "feature_names": CN_PIT_EVENT_NAMES,
            "real_event_day_mask": np.zeros((t_len, n_a), dtype=bool),
            "real_event_active_mask": np.zeros((t_len, n_a), dtype=bool),
            "predict_day_mask": predict_day,
            "dividend_day_mask": dividend_day,
            "holder_day_mask": holder_day,
            "holder_observed_mask": holder_obs,
            "ann_day_mask": ann_day,
            "ann_window_mask": ann_window_mask,
            "max_available_epoch": max_avail_ep,
        }

    win_s = max(1, int(event_window_sessions))
    decay_20 = math.exp(-math.log(2.0) / 7.0)  # ~7-session halflife over 20-session window
    decay_5 = 0.70

    def _map_to_session(avail_ep: int) -> int:
        if avail_ep > int(sess64[-1]):
            return -1
        idx = int(np.searchsorted(sess64, avail_ep, side="left"))
        if idx >= t_len:
            return -1
        # If event landed long before calendar start (> 30d before session[0]), skip burst
        if idx == 0 and int(sess64[0]) - avail_ep > 30:
            return -1
        return idx

    for j, raw_tk in enumerate(tickers):
        code6 = _normalize_code6(raw_tk)

        # --- 1. Earnings Pre-Announcements (`RPT_PUBLIC_OP_NEWPREDICT`) ---
        p_recs = predict_by_code6.get(code6)
        if p_recs:
            day_pol: dict[int, list[float]] = {}
            day_amp: dict[int, list[float]] = {}
            for r in p_recs:
                if r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT:
                    continue
                max_avail_ep = max(max_avail_ep, r.available_epoch)
                t_idx = _map_to_session(r.available_epoch)
                if t_idx < 0:
                    continue
                predict_day[t_idx, j] = True
                day_pol.setdefault(t_idx, []).append(float(r.polarity))
                if r.amplitude_pct is not None and math.isfinite(r.amplitude_pct):
                    sgn = 1.0 if r.amplitude_pct >= 0.0 else -1.0
                    amp_s = sgn * math.log1p(min(abs(r.amplitude_pct), 5000.0) / 100.0)
                    day_amp.setdefault(t_idx, []).append(max(-3.0, min(3.0, amp_s)))
                elif r.polarity != 0.0:
                    day_amp.setdefault(t_idx, []).append(0.35 * float(r.polarity))

            if day_pol:
                cur_p = 0.0
                cur_a = 0.0
                rem = 0
                for t in range(t_len):
                    if t in day_pol:
                        cur_p = float(np.mean(day_pol[t]))
                        cur_a = float(np.mean(day_amp[t])) if t in day_amp else 0.0
                        rem = win_s
                    if rem > 0:
                        feats[t, j, 0] = np.float32(max(-3.0, min(3.0, cur_p)))
                        feats[t, j, 1] = np.float32(max(-3.0, min(3.0, cur_a)))
                        event_window_mask[t, j] = True
                        cur_p *= decay_20
                        cur_a *= decay_20
                        rem -= 1

        # --- 2. Dividend & Split Plans (`RPT_SHAREBONUS_DET`) ---
        d_recs = dividend_by_code6.get(code6)
        if d_recs:
            day_div: dict[int, float] = {}
            for r in d_recs:
                if r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT:
                    continue
                max_avail_ep = max(max_avail_ep, r.available_epoch)
                t_idx = _map_to_session(r.available_epoch)
                if t_idx < 0:
                    continue
                dividend_day[t_idx, j] = True
                # Combine cash dividend per 10 shares + bonus/transfer shares per 10 shares
                val = math.log1p(max(0.0, r.pretax_bonus_rmb)) + 0.5 * math.log1p(
                    max(0.0, r.bonus_it_ratio)
                )
                day_div[t_idx] = max(day_div.get(t_idx, 0.0), min(5.0, val))

            if day_div:
                cur_d = 0.0
                rem = 0
                for t in range(t_len):
                    if t in day_div:
                        cur_d = day_div[t]
                        rem = win_s
                    if rem > 0:
                        feats[t, j, 2] = np.float32(cur_d)
                        event_window_mask[t, j] = True
                        cur_d *= decay_20
                        rem -= 1

        # --- 3. Quarterly Shareholder Concentration (`RPT_HOLDERNUM_DET`) ---
        h_recs = holder_by_code6.get(code6)
        if h_recs:
            valid_h = sorted(
                (
                    r
                    for r in h_recs
                    if r.available_epoch < PRE_2024_EPOCH_DAY_LIMIT
                    and r.hold_notice_epoch >= r.end_epoch
                    and r.holder_num > 0.0
                ),
                key=lambda r: (r.available_epoch, r.end_epoch),
            )
            if valid_h:
                h_avail = np.asarray([r.available_epoch for r in valid_h], dtype=np.int64)
                max_avail_ep = max(max_avail_ep, int(h_avail[-1]))
                n_h = len(valid_h)
                h_conc = np.zeros((n_h,), dtype=np.float64)
                latest_end = -(10**9)
                prev_hnum = math.nan
                cur_conc = 0.0
                for k, r in enumerate(valid_h):
                    if r.end_epoch >= latest_end:
                        if (
                            math.isfinite(prev_hnum)
                            and prev_hnum > 0.0
                            and r.end_epoch > latest_end
                        ):
                            # Positive = fewer shareholders = institutional chip concentration!
                            cur_conc = max(-3.0, min(3.0, -math.log(r.holder_num / prev_hnum)))
                        elif r.holder_num_ratio is not None and math.isfinite(r.holder_num_ratio):
                            # ratio is % change (e.g. -22.6% -> +0.226 concentration!)
                            cur_conc = max(-3.0, min(3.0, -float(r.holder_num_ratio) / 100.0))
                        latest_end = r.end_epoch
                        prev_hnum = float(r.holder_num)
                    h_conc[k] = cur_conc

                pos_h = np.searchsorted(h_avail, sess64, side="right") - 1
                last_hi = -1
                for t in range(t_len):
                    hi = int(pos_h[t])
                    if hi < 0:
                        continue
                    holder_obs[t, j] = True
                    if hi != last_hi:
                        if int(h_avail[hi]) >= int(sess64[0]):
                            holder_day[t, j] = True
                        last_hi = hi
                    age_d = float(max(0, int(sess64[t]) - int(h_avail[hi])))
                    # Freshness-attenuated chip concentration (180d halflife, stays finite & smooth)
                    feats[t, j, 3] = np.float32(h_conc[hi] * math.exp(-age_d / 180.0))

        # --- 4. Official CSRC Statutory Disclosures (`np-anotice-stock`) ---
        a_recs = ann_by_code6.get(code6)
        if a_recs:
            day_cnt: dict[int, int] = {}
            day_sent_sum: dict[int, float] = {}
            for r in a_recs:
                if r.available_epoch >= PRE_2024_EPOCH_DAY_LIMIT:
                    continue
                max_avail_ep = max(max_avail_ep, r.available_epoch)
                t_idx = _map_to_session(r.available_epoch)
                if t_idx < 0:
                    continue
                ann_day[t_idx, j] = True
                day_cnt[t_idx] = day_cnt.get(t_idx, 0) + 1
                day_sent_sum[t_idx] = day_sent_sum.get(t_idx, 0.0) + float(r.sentiment)

            if day_cnt:
                cur_int = 0.0
                cur_snt = 0.0
                rem5 = 0
                rem20 = 0
                for t in range(t_len):
                    if t in day_cnt:
                        cnt = day_cnt[t]
                        cur_int = min(4.0, math.log1p(float(cnt)) + 0.35 * cur_int)
                        mean_s = day_sent_sum[t] / float(cnt)
                        cur_snt = max(-1.5, min(1.5, mean_s))
                        rem5 = 5
                        rem20 = win_s
                    if rem5 > 0:
                        feats[t, j, 4] = np.float32(cur_int)
                        feats[t, j, 5] = np.float32(cur_snt)
                        cur_int *= decay_5
                        cur_snt *= decay_5
                        rem5 -= 1
                    if rem20 > 0:
                        ann_window_mask[t, j] = True
                        event_window_mask[t, j] = True
                        rem20 -= 1

    real_event_day = predict_day | dividend_day | holder_day | ann_day
    real_event_active = real_event_day | event_window_mask | holder_obs
    return {
        "features": feats,
        "feature_names": CN_PIT_EVENT_NAMES,
        "real_event_day_mask": real_event_day,
        "real_event_active_mask": real_event_active,
        "predict_day_mask": predict_day,
        "dividend_day_mask": dividend_day,
        "holder_day_mask": holder_day,
        "holder_observed_mask": holder_obs,
        "ann_day_mask": ann_day,
        "ann_window_mask": ann_window_mask,
        "max_available_epoch": int(max_avail_ep),
    }


# ---------------------------------------------------------------------------
# Pre-2006 Long-History China / Asia / Global Macro Closure (`2006` -> ~100%)
# ---------------------------------------------------------------------------


def _macro_available_epoch(
    obs_epoch: int, *, frequency: Literal["daily", "monthly", "quarterly"], pit_lag_days: int
) -> int:
    """Compute conservative PIT availability epoch for CN macro alignment."""
    d = _epoch_day_to_date(obs_epoch)
    if frequency == "daily":
        return int(obs_epoch) + max(1, int(pit_lag_days))
    if frequency == "monthly":
        last_dom = calendar.monthrange(d.year, d.month)[1]
        m_end = datetime.date(d.year, d.month, last_dom)
        avail_d = m_end + datetime.timedelta(days=max(35, int(pit_lag_days)))
        return (avail_d - _EPOCH_ORIGIN).days
    # quarterly
    q_end_m = ((d.month - 1) // 3 + 1) * 3
    last_dom = calendar.monthrange(d.year, q_end_m)[1]
    q_end = datetime.date(d.year, q_end_m, last_dom)
    avail_d = q_end + datetime.timedelta(days=max(65, int(pit_lag_days)))
    return (avail_d - _EPOCH_ORIGIN).days


def _align_single_long_macro_series(
    obs_epochs: np.ndarray,
    values: np.ndarray,
    ext_epochs: np.ndarray,
    *,
    frequency: Literal["daily", "monthly", "quarterly"],
    pit_lag_days: int,
    surprise_window: int = 12,
    surprise_halflife: float = 10.0,
) -> dict[str, np.ndarray]:
    """Strictly PIT-align one long-history macro series onto `ext_epochs`."""
    t_ext = int(len(ext_epochs))
    vals_out = np.full((t_ext,), np.nan, dtype=np.float64)
    obs_out = np.zeros((t_ext,), dtype=bool)
    surp_out = np.zeros((t_ext,), dtype=np.float64)
    if t_ext == 0 or len(obs_epochs) == 0:
        return {"values": vals_out, "observed": obs_out, "release_surprise": surp_out}

    if int(np.max(obs_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Long-macro series violates < 2024 seal")

    avail = np.asarray(
        [
            _macro_available_epoch(int(ep), frequency=frequency, pit_lag_days=pit_lag_days)
            for ep in obs_epochs
        ],
        dtype=np.int64,
    )
    order = np.lexsort((obs_epochs.astype(np.int64), avail))
    avail_s = avail[order]
    val_s = values[order].astype(np.float64, copy=False)

    # Strictly causal release innovation z-score (uses ONLY prior releases [lo .. k-1]!)
    n_rel = len(val_s)
    rel_z = np.zeros((n_rel,), dtype=np.float64)
    w_r = max(3, int(surprise_window))
    for k in range(2, n_rel):
        lo = max(0, k - w_r)
        hist = val_s[lo:k]
        mu = float(np.mean(hist))
        sd = float(np.std(hist, ddof=1)) if len(hist) >= 2 else 0.0
        if sd > 1e-12:
            rel_z[k] = max(-6.0, min(6.0, (float(val_s[k]) - mu) / sd))

    pos = np.searchsorted(avail_s, ext_epochs, side="right") - 1
    decay_k = math.log(2.0) / max(1.0, float(surprise_halflife))
    last_i = -1
    sessions_since = 0
    for t in range(t_ext):
        idx = int(pos[t])
        if idx < 0:
            continue
        obs_out[t] = True
        vals_out[t] = float(val_s[idx])
        if idx != last_i:
            last_i = idx
            sessions_since = 0
        else:
            sessions_since += 1
        # Keep gentle floor (0.15) on carried release surprise so monthly/quarterly channels
        # retain causal regime sign between releases without decaying to exact 0.0!
        decay_wt = 0.15 + 0.85 * math.exp(-decay_k * float(sessions_since))
        surp_out[t] = float(rel_z[idx]) * decay_wt

    return {"values": vals_out, "observed": obs_out, "release_surprise": surp_out}


def build_cn_long_macro_pre2006(
    series_by_key: Mapping[str, tuple[np.ndarray, np.ndarray]],
    session_epochs: np.ndarray,
    *,
    warmup_start_iso: str = "2004-01-02",
) -> dict[str, Any]:
    """Build strictly causal pre-2006 warmed CN/Asia/Global macro features (`[T, 16]` FP32).

    Prepends weekday warmup epochs (`2004-01-02 .. day before session_epochs[0]`) so every
    rolling z-score (`z63`/`z126`) and 21d change is already 100% warmed up causally on
    `2006-01-04`, closing 2006 CN macro coverage to ~100% with ZERO lookahead!
    """
    sess64 = np.asarray(session_epochs, dtype=np.int64)
    t_len = int(len(sess64))
    if t_len > 0 and int(np.max(sess64)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Session calendar violates < 2024 seal")
    if t_len == 0:
        return {
            "features": np.zeros((0, len(CN_LONG_MACRO_FEATURE_NAMES)), dtype=np.float32),
            "feature_names": CN_LONG_MACRO_FEATURE_NAMES,
            "raw_values": np.zeros((0, len(CN_LONG_MACRO_CATALOG)), dtype=np.float32),
            "raw_observed_mask": np.zeros((0, len(CN_LONG_MACRO_CATALOG)), dtype=bool),
            "raw_series_names": tuple(sp.key for sp in CN_LONG_MACRO_CATALOG),
            "per_series_coverage": {},
            "max_obs_epoch": -1,
        }

    # Build weekday warmup calendar strictly BEFORE session_epochs[0]
    w_start_ep = _iso_to_epoch_day(warmup_start_iso)
    first_ep = int(sess64[0])
    warmup_list: list[int] = []
    cur_ep = w_start_ep
    while cur_ep < first_ep:
        if _epoch_day_to_date(cur_ep).weekday() < 5:
            warmup_list.append(cur_ep)
        cur_ep += 1
    n_warm = len(warmup_list)
    ext_epochs = (
        np.concatenate([np.asarray(warmup_list, dtype=np.int64), sess64]) if n_warm > 0 else sess64
    )
    t_ext = int(len(ext_epochs))

    aligned: dict[str, dict[str, np.ndarray]] = {}
    max_obs_ep = -1
    raw_vals_2006 = np.zeros((t_len, len(CN_LONG_MACRO_CATALOG)), dtype=np.float32)
    raw_obs_2006 = np.zeros((t_len, len(CN_LONG_MACRO_CATALOG)), dtype=bool)
    per_series_cov: dict[str, dict[str, Any]] = {}

    for si, spec in enumerate(CN_LONG_MACRO_CATALOG):
        pair = series_by_key.get(spec.key)
        if pair is None or len(pair[0]) == 0:
            aligned[spec.key] = {
                "values": np.full((t_ext,), np.nan, dtype=np.float64),
                "observed": np.zeros((t_ext,), dtype=bool),
                "release_surprise": np.zeros((t_ext,), dtype=np.float64),
            }
            per_series_cov[spec.key] = {
                "fred_id": spec.fred_id,
                "n_obs": 0,
                "observed_pct_all": 0.0,
                "observed_pct_2006": 0.0,
            }
            continue

        obs_ep, vals = pair
        obs_ep64 = np.asarray(obs_ep, dtype=np.int64)
        vals64 = np.asarray(vals, dtype=np.float64)
        max_obs_ep = max(max_obs_ep, int(np.max(obs_ep64)))
        al = _align_single_long_macro_series(
            obs_ep64,
            vals64,
            ext_epochs,
            frequency=spec.frequency,
            pit_lag_days=spec.pit_lag_days,
        )
        aligned[spec.key] = al
        v_sl = al["values"][n_warm:]
        o_sl = al["observed"][n_warm:]
        raw_vals_2006[:, si] = np.where(o_sl & np.isfinite(v_sl), v_sl, 0.0).astype(np.float32)
        raw_obs_2006[:, si] = o_sl
        yr_2006 = np.asarray([_epoch_day_to_date(int(e)).year == 2006 for e in sess64], dtype=bool)
        per_series_cov[spec.key] = {
            "fred_id": spec.fred_id,
            "frequency": spec.frequency,
            "pit_lag_days": spec.pit_lag_days,
            "n_obs": int(len(obs_ep64)),
            "first_obs_date": _epoch_day_to_iso(int(np.min(obs_ep64))),
            "last_obs_date": _epoch_day_to_iso(int(np.max(obs_ep64))),
            "observed_pct_all": round(100.0 * float(o_sl.mean()), 2),
            "observed_pct_2006": (
                round(100.0 * float(o_sl[yr_2006].mean()), 2) if yr_2006.any() else 0.0
            ),
        }

    def _v(k: str) -> np.ndarray:
        return aligned[k]["values"]

    def _s(k: str) -> np.ndarray:
        return aligned[k]["release_surprise"]

    def _blend(*arrs: np.ndarray) -> np.ndarray:
        out = np.full((t_ext,), np.nan, dtype=np.float64)
        for a in arrs:
            out = np.where(np.isfinite(out), out, a)
        return out

    def _mean_nz(*arrs: np.ndarray) -> np.ndarray:
        st = np.stack(arrs, axis=0)
        ok = np.isfinite(st) & (np.abs(st) > 1e-12)
        cnt = ok.sum(axis=0)
        return np.where(cnt > 0, np.where(ok, st, 0.0).sum(axis=0) / np.maximum(cnt, 1), 0.0)

    # 0. USD/CNY 21d log-return z63 (fallback: REER surprise when RMB pegged pre-July 2005)
    usdcny_r21 = _causal_rolling_zscore_1d(_causal_log_ret_1d(_v("dexchus"), 21), 63, min_obs=15)
    f0 = np.where(np.abs(usdcny_r21) > 1e-12, usdcny_r21, _s("cn_bis_reer"))

    # 1. USD/JPY 21d log-return z63
    f1 = _causal_rolling_zscore_1d(_causal_log_ret_1d(_v("dexjpus"), 21), 63, min_obs=15)

    # 2 & 3. Global implied vol (VIX bridged seamlessly by VXO pre-2006)
    gvol = _blend(_v("vixcls"), _v("vxocls"))
    f2 = _causal_rolling_zscore_1d(np.log(np.maximum(gvol, 1.0)), 63, min_obs=15)
    f3 = _causal_rolling_zscore_1d(_causal_diff_1d(gvol, 5), 63, min_obs=15)

    # 4 & 5. Global credit spreads (BAA10Y level & BAA-AAA quality spread)
    baa = _v("baa10y")
    aaa = _v("aaa10y")
    f4 = _causal_rolling_zscore_1d(baa, 63, min_obs=15)
    baa_aaa = np.where(np.isfinite(baa) & np.isfinite(aaa), baa - aaa, baa)
    f5 = _causal_rolling_zscore_1d(baa_aaa, 63, min_obs=15)

    # 6 & 7. US 10Y yield 21d change & 2s10s curve slope
    us10 = _blend(_v("dgs10"), _v("us_gs10"), _v("us_lt_yield"))
    f6 = _causal_rolling_zscore_1d(_causal_diff_1d(us10, 21), 63, min_obs=15)
    curve = _blend(
        _v("t10y2y"),
        np.where(
            np.isfinite(_v("dgs10")) & np.isfinite(_v("dgs2")), _v("dgs10") - _v("dgs2"), np.nan
        ),
    )
    f7 = _causal_rolling_zscore_1d(curve, 63, min_obs=15)

    # 8. China minus US short-rate policy differential z63
    cn_r = _blend(_v("cn_rate3m"), _v("cn_disc_rate"))
    us_r = _blend(_v("dff"), _v("dgs2"))
    r_diff = np.where(np.isfinite(cn_r) & np.isfinite(us_r), cn_r - us_r, np.nan)
    f8_z = _causal_rolling_zscore_1d(r_diff, 126, min_obs=20)
    f8 = np.where(np.abs(f8_z) > 1e-12, f8_z, _s("cn_rate3m") - _s("cn_disc_rate"))

    # 9..15. China monthly/quarterly macro innovations (warmed on 2004-2005 -> 100% in 2006!)
    f9 = _s("cn_cpi")
    f10 = _s("cn_m2")
    exp_v = _v("cn_exports")
    imp_v = _v("cn_imports")
    trade_bal = np.where(
        np.isfinite(exp_v) & np.isfinite(imp_v),
        np.log(np.maximum(exp_v, 1.0) / np.maximum(imp_v, 1.0)),
        np.nan,
    )
    f11_z = _causal_rolling_zscore_1d(trade_bal, 126, min_obs=20)
    f11 = np.where(np.abs(f11_z) > 1e-12, f11_z, _s("cn_exports") - _s("cn_imports"))
    f12 = _s("cn_exports")
    f13 = _s("cn_bis_reer")
    cli_cn = _v("cn_oecd_cli")
    f14_z = _causal_rolling_zscore_1d(_causal_diff_1d(cli_cn, 21), 126, min_obs=20)
    f14 = np.where(np.abs(f14_z) > 1e-12, f14_z, _s("cn_oecd_cli"))
    f15 = _mean_nz(_s("cn_gdp_q"), _s("cn_credit_gdp_q"), _s("us_oecd_cli"))

    cols_ext = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15]
    assert len(cols_ext) == len(CN_LONG_MACRO_FEATURE_NAMES)
    feats_2006 = np.stack([_clip_f32(c[n_warm:], limit=8.0) for c in cols_ext], axis=-1).astype(
        np.float32, copy=False
    )

    return {
        "features": feats_2006,
        "feature_names": CN_LONG_MACRO_FEATURE_NAMES,
        "raw_values": raw_vals_2006,
        "raw_observed_mask": raw_obs_2006,
        "raw_series_names": tuple(sp.key for sp in CN_LONG_MACRO_CATALOG),
        "per_series_coverage": per_series_cov,
        "max_obs_epoch": int(max_obs_ep),
    }


# ---------------------------------------------------------------------------
# Polite Concurrent Eastmoney & FRED Harvester with Persistent Resume Cache
# ---------------------------------------------------------------------------


class CnEastmoneyPitHarvester:
    """Polite, rate-limited, resumable public harvester for Eastmoney & FRED CN PIT data.

    Uses only Python stdlib + `curl --http1.1 --compressed` (injectable `fetcher` for
    hermetic offline tests), bounded concurrency (`max_workers=6`), exponential backoff,
    and per-ticker persistent gzip-JSON resume cache!
    """

    def __init__(
        self,
        *,
        cache_dir: Path | str,
        offline: bool = False,
        max_workers: int = 6,
        max_retries: int = 4,
        timeout_s: float = 25.0,
        batch_size: int = 4,
        ann_max_pages_per_era: int = 6,
        ann_source: Literal["eastmoney", "cninfo"] = "eastmoney",
        readonly_fred_cache_dirs: Sequence[Path | str] = (),
        strict_fail_on_2024: bool = False,
        fetcher: Callable[[str, Mapping[str, str], float], bytes] | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.dc_cache_dir = self.cache_dir / "raw_cache" / "per_ticker_dc"
        self.ann_cache_dir = self.cache_dir / "raw_cache" / "per_ticker_ann"
        self.macro_cache_dir = self.cache_dir / "raw_cache" / "macro_fred"
        for d in (self.cache_dir, self.dc_cache_dir, self.ann_cache_dir, self.macro_cache_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.offline = bool(offline)
        self.max_workers = max(1, min(12, int(max_workers)))
        self.max_retries = max(1, int(max_retries))
        self.timeout_s = float(timeout_s)
        self.batch_size = max(1, min(8, int(batch_size)))
        self.ann_max_pages_per_era = max(1, int(ann_max_pages_per_era))
        self.ann_source: Literal["eastmoney", "cninfo"] = ann_source
        self.readonly_fred_cache_dirs: tuple[Path, ...] = tuple(
            Path(p) for p in readonly_fred_cache_dirs
        )
        self.strict_fail_on_2024 = bool(strict_fail_on_2024)
        self._fetcher = fetcher if fetcher is not None else self._default_curl_fetch
        self._print_lock = threading.Lock()
        self._cninfo_org_map: dict[str, str] | None = None

    @staticmethod
    def _default_curl_fetch(url: str, headers: Mapping[str, str], timeout_s: float) -> bytes:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "https":
            raise ValueError(f"Only HTTPS endpoints permitted; got {url!r}")
        cmd = [
            "curl",
            "--http1.1",
            "-fsSL",
            "--compressed",
            "--proto",
            "=https",
            "--connect-timeout",
            "8",
            "--max-time",
            str(int(math.ceil(timeout_s))),
        ]
        for k, v in headers.items():
            cmd.extend(["-H", f"{k}: {v}"])
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and res.stdout:
            return res.stdout
        err_snip = res.stderr.decode("utf-8", errors="replace").strip()[:160]
        raise OSError(f"HTTPS fetch failed (rc={res.returncode}) for {url[:120]}: {err_snip}")

    def _fetch_with_retry(self, url: str, *, headers: Mapping[str, str]) -> bytes:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self._fetcher(url, headers, self.timeout_s)
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    delay = (0.55 * (2.0**attempt)) + random.uniform(0.05, 0.35)
                    time.sleep(min(8.0, delay))
        raise OSError(f"Exhausted {self.max_retries} retries for {url[:120]}: {last_err}")

    def _fetch_datacenter_table_for_codes(
        self, table_key: str, codes6: Sequence[str], *, page_size: int = 500
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch all pages of one Eastmoney Datacenter table for 1..N stock codes."""
        spec = EASTMONEY_DATACENTER_TABLES[table_key]
        headers = {
            "User-Agent": _DEFAULT_USER_AGENT,
            "Referer": "https://data.eastmoney.com/",
        }
        if len(codes6) == 1:
            flt = f'(SECURITY_CODE="{codes6[0]}")'
        else:
            in_expr = ",".join(f'"{c}"' for c in codes6)
            flt = f"(SECURITY_CODE in ({in_expr}))"

        grouped: dict[str, list[dict[str, Any]]] = {c: [] for c in codes6}
        page = 1
        max_pages_cap = 20
        while page <= max_pages_cap:
            qs = urllib.parse.urlencode(
                {
                    "reportName": spec["reportName"],
                    "columns": spec["columns"],
                    "filter": flt,
                    "pageSize": page_size,
                    "pageNumber": page,
                    "sortColumns": spec["sortColumns"],
                    "sortTypes": "-1",
                }
            )
            raw = self._fetch_with_retry(f"{_EASTMONEY_DATACENTER_BASE}?{qs}", headers=headers)
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            api_code = obj.get("code")
            if not obj.get("success") and api_code not in (None, 0, 9201):
                raise OSError(
                    f"Eastmoney API transient error code={api_code} msg={obj.get('message')!r}"
                )
            res = obj.get("result")
            if not res:
                break
            rows = res.get("data") or []
            for r in rows:
                c = _normalize_code6(r.get("SECURITY_CODE"))
                if c in grouped:
                    grouped[c].append(r)
            total_pages = int(res.get("pages") or 1)
            if page >= total_pages or not rows:
                break
            page += 1
        return grouped

    def _save_gz_json_atomic(self, path: Path, payload: Any) -> None:
        tmp = path.with_name(f"{path.name}.tmp.{threading.get_ident()}")
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        tmp.write_bytes(gzip.compress(raw, compresslevel=5))
        tmp.replace(path)

    def _load_gz_json(self, path: Path) -> Any:
        return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))

    def harvest_datacenter_all_tickers(
        self,
        tickers: Sequence[str],
        *,
        progress_every: int = 100,
    ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
        """Harvest all 7 Eastmoney Datacenter tables for all tickers with per-ticker resume."""
        codes_all = sorted({_normalize_code6(t) for t in tickers if len(_normalize_code6(t)) == 6})
        missing_codes = [c for c in codes_all if not (self.dc_cache_dir / f"{c}.json.gz").is_file()]
        n_cached = len(codes_all) - len(missing_codes)
        n_fetched_ok = 0
        n_failed = 0
        failed_codes: list[str] = []

        if missing_codes and not self.offline:
            batches = [
                missing_codes[i : i + self.batch_size]
                for i in range(0, len(missing_codes), self.batch_size)
            ]

            def _run_batch(batch_codes: list[str]) -> tuple[list[str], list[str]]:
                ok_c: list[str] = []
                bad_c: list[str] = []
                # Try batched fetch across all 7 tables; fallback to single-code on error
                per_code: dict[str, dict[str, list[dict[str, Any]]]] = {c: {} for c in batch_codes}
                batch_failed = False
                for tkey in EASTMONEY_DATACENTER_TABLES:
                    try:
                        tbl_res = self._fetch_datacenter_table_for_codes(tkey, batch_codes)
                        for c in batch_codes:
                            per_code[c][tkey] = tbl_res.get(c, [])
                    except Exception:  # noqa: BLE001
                        batch_failed = True
                        break

                if not batch_failed:
                    for c in batch_codes:
                        self._save_gz_json_atomic(self.dc_cache_dir / f"{c}.json.gz", per_code[c])
                        ok_c.append(c)
                    return ok_c, bad_c

                # Fallback: individual stock fetch so one problematic ticker never taints neighbors
                for c in batch_codes:
                    single_res: dict[str, list[dict[str, Any]]] = {}
                    c_ok = True
                    for tkey in EASTMONEY_DATACENTER_TABLES:
                        try:
                            one = self._fetch_datacenter_table_for_codes(tkey, [c], page_size=200)
                            single_res[tkey] = one.get(c, [])
                        except Exception:  # noqa: BLE001
                            c_ok = False
                            break
                    if c_ok:
                        self._save_gz_json_atomic(self.dc_cache_dir / f"{c}.json.gz", single_res)
                        ok_c.append(c)
                    else:
                        bad_c.append(c)
                return ok_c, bad_c

            t0 = time.monotonic()
            done_cnt = n_cached
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(_run_batch, b) for b in batches]
                for fut in as_completed(futs):
                    ok_c, bad_c = fut.result()
                    n_fetched_ok += len(ok_c)
                    n_failed += len(bad_c)
                    failed_codes.extend(bad_c)
                    done_cnt += len(ok_c) + len(bad_c)
                    if progress_every > 0 and (
                        done_cnt % progress_every < self.batch_size or done_cnt == len(codes_all)
                    ):
                        dt = time.monotonic() - t0
                        with self._print_lock:
                            print(
                                f"[DC] {done_cnt}/{len(codes_all)} "
                                f"(ok={n_fetched_ok}, cached={n_cached}, "
                                f"fail={n_failed}, {dt:.1f}s)",
                                flush=True,
                            )

        # Load all cached per-ticker records into combined table lists
        combined: dict[str, list[dict[str, Any]]] = {k: [] for k in EASTMONEY_DATACENTER_TABLES}
        n_loaded = 0
        for c in codes_all:
            p = self.dc_cache_dir / f"{c}.json.gz"
            if not p.is_file():
                continue
            try:
                obj = self._load_gz_json(p)
                n_loaded += 1
                for k in EASTMONEY_DATACENTER_TABLES:
                    combined[k].extend(obj.get(k) or [])
            except (OSError, ValueError):
                continue

        stats = {
            "n_tickers_requested": len(codes_all),
            "n_tickers_loaded": n_loaded,
            "n_from_cache": n_cached,
            "n_fetched_ok": n_fetched_ok,
            "n_failed": n_failed,
            "failed_codes": sorted(failed_codes),
            "raw_row_counts": {k: len(v) for k, v in combined.items()},
        }
        return combined, stats

    def _load_cninfo_org_map(self) -> dict[str, str]:
        """Load public CSRC CNINFO `code6 -> orgId` registry (cached locally)."""
        if self._cninfo_org_map is not None:
            return self._cninfo_org_map
        cache_p = self.cache_dir / "raw_cache" / "cninfo_stock_list.json"
        raw: bytes | None = None
        if cache_p.is_file() and cache_p.stat().st_size > 1000:
            raw = cache_p.read_bytes()
        elif not self.offline:
            raw = self._fetch_with_retry(
                _CNINFO_STOCK_JSON_URL,
                headers={"User-Agent": _DEFAULT_USER_AGENT},
            )
            tmp = cache_p.with_suffix(".json.tmp")
            tmp.write_bytes(raw)
            tmp.replace(cache_p)
        out: dict[str, str] = {}
        if raw:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
            for item in obj.get("stockList") or []:
                c = _normalize_code6(item.get("code"))
                oid = str(item.get("orgId") or "").strip()
                if len(c) == 6 and oid:
                    out[c] = oid
        self._cninfo_org_map = out
        return out

    def _post_form_with_retry(self, url: str, form_data: str) -> bytes:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                cmd = [
                    "curl",
                    "--http1.1",
                    "-fsSL",
                    "--proto",
                    "=https",
                    "--connect-timeout",
                    "8",
                    "--max-time",
                    str(int(math.ceil(self.timeout_s))),
                    "-X",
                    "POST",
                    "-H",
                    "Content-Type: application/x-www-form-urlencoded",
                    "-H",
                    f"User-Agent: {_DEFAULT_USER_AGENT}",
                    "-d",
                    form_data,
                    url,
                ]
                res = subprocess.run(cmd, capture_output=True, check=False)
                if res.returncode == 0 and res.stdout:
                    return res.stdout
                err_s = res.stderr.decode("utf-8", errors="replace").strip()[:120]
                raise OSError(f"CNINFO POST failed rc={res.returncode}: {err_s}")
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(min(8.0, 0.55 * (2.0**attempt) + random.uniform(0.05, 0.35)))
        raise OSError(f"Exhausted {self.max_retries} CNINFO POST retries: {last_err}")

    def _fetch_announcements_one_ticker_cninfo(self, code6: str) -> list[dict[str, Any]]:
        """Fetch era-sliced official CSRC CNINFO disclosures (`2006..2023`) for one CN stock."""
        org_map = self._load_cninfo_org_map()
        org_id = org_map.get(code6)
        if not org_id:
            return []
        is_sh = code6.startswith(("6", "9"))
        column = "sse" if is_sh else "szse"
        plate = "sh" if is_sh else "sz"

        compact_rows: list[dict[str, Any]] = []
        seen_art: set[str] = set()
        for begin_t, end_t in _ANN_ERAS:
            page = 1
            while page <= self.ann_max_pages_per_era:
                form = urllib.parse.urlencode(
                    {
                        "stock": f"{code6},{org_id}",
                        "tabName": "fulltext",
                        "pageSize": 30,
                        "pageNum": page,
                        "column": column,
                        "plate": plate,
                        "seDate": f"{begin_t}~{end_t}",
                        "isHLtitle": "false",
                    }
                )
                raw = self._post_form_with_retry(_CNINFO_ANN_QUERY_URL, form)
                obj = json.loads(raw.decode("utf-8", errors="replace"))
                anns = obj.get("announcements") or []
                total = int(obj.get("totalAnnouncement") or 0)
                if not anns:
                    break
                for row in parse_cninfo_announcements_to_rows(anns, code6=code6):
                    dk = row["art_code"] or f"{row['notice_date']}:{row['title'][:80]}"
                    if dk in seen_art:
                        continue
                    seen_art.add(dk)
                    compact_rows.append(row)
                if page * 30 >= total or len(anns) < 30:
                    break
                page += 1
        return compact_rows

    def _fetch_announcements_one_ticker(self, code6: str) -> list[dict[str, Any]]:
        """Fetch era-sliced CSRC statutory announcements (`2006..2023`) for one CN stock."""
        if self.ann_source == "cninfo":
            return self._fetch_announcements_one_ticker_cninfo(code6)
        headers = {
            "User-Agent": _DEFAULT_USER_AGENT,
            "Referer": "https://data.eastmoney.com/",
        }
        compact_rows: list[dict[str, Any]] = []
        seen_art: set[str] = set()
        for begin_t, end_t in _ANN_ERAS:
            page = 1
            while page <= self.ann_max_pages_per_era:
                qs = urllib.parse.urlencode(
                    {
                        "sr": -1,
                        "page_size": 100,
                        "page_index": page,
                        "ann_type": "A",
                        "stock_list": code6,
                        "f_node": "0",
                        "s_node": "0",
                        "begin_time": begin_t,
                        "end_time": end_t,
                    }
                )
                raw = self._fetch_with_retry(f"{_EASTMONEY_ANN_BASE}?{qs}", headers=headers)
                obj = json.loads(raw.decode("utf-8", errors="replace"))
                data = obj.get("data") or {}
                lst = data.get("list") or []
                total_hits = int(data.get("total_hits") or 0)
                if not lst:
                    break
                for item in lst:
                    art_code = str(item.get("art_code") or "").strip()
                    nd = item.get("notice_date")
                    title = str(item.get("title") or item.get("title_ch") or "").strip()
                    cols = item.get("columns")
                    col_name = (
                        str(cols[0].get("column_name") or "").strip()
                        if isinstance(cols, list) and cols and isinstance(cols[0], Mapping)
                        else ""
                    )
                    dedup_k = art_code or f"{nd}:{title[:80]}"
                    if dedup_k in seen_art:
                        continue
                    seen_art.add(dedup_k)
                    compact_rows.append(
                        {
                            "stock_code": code6,
                            "art_code": art_code,
                            "notice_date": nd,
                            "title": title,
                            "col_name": col_name,
                        }
                    )
                if page * 100 >= total_hits or len(lst) < 100:
                    break
                page += 1
        return compact_rows

    def harvest_announcements_all_tickers(
        self,
        tickers: Sequence[str],
        *,
        progress_every: int = 80,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Harvest era-sliced CSRC disclosures (`2006..2023`) for all tickers with resume."""
        codes_all = sorted({_normalize_code6(t) for t in tickers if len(_normalize_code6(t)) == 6})
        missing_codes = [
            c for c in codes_all if not (self.ann_cache_dir / f"{c}.json.gz").is_file()
        ]
        n_cached = len(codes_all) - len(missing_codes)
        n_fetched_ok = 0
        n_failed = 0
        failed_codes: list[str] = []

        if missing_codes and not self.offline:
            if self.ann_source == "cninfo":
                # Pre-load CNINFO stock->orgId map once on main thread before spawning workers
                self._load_cninfo_org_map()

            def _run_one(c: str) -> tuple[str, bool]:
                try:
                    rows = self._fetch_announcements_one_ticker(c)
                    self._save_gz_json_atomic(self.ann_cache_dir / f"{c}.json.gz", rows)
                    return c, True
                except Exception:  # noqa: BLE001
                    return c, False

            t0 = time.monotonic()
            done_cnt = n_cached
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = [pool.submit(_run_one, c) for c in missing_codes]
                for fut in as_completed(futs):
                    c, ok = fut.result()
                    if ok:
                        n_fetched_ok += 1
                    else:
                        n_failed += 1
                        failed_codes.append(c)
                    done_cnt += 1
                    if progress_every > 0 and (
                        done_cnt % progress_every == 0 or done_cnt == len(codes_all)
                    ):
                        dt = time.monotonic() - t0
                        with self._print_lock:
                            print(
                                f"[ANN] {done_cnt}/{len(codes_all)} "
                                f"(ok={n_fetched_ok}, cached={n_cached}, "
                                f"fail={n_failed}, {dt:.1f}s)",
                                flush=True,
                            )

        all_rows: list[dict[str, Any]] = []
        n_loaded = 0
        for c in codes_all:
            p = self.ann_cache_dir / f"{c}.json.gz"
            if not p.is_file():
                continue
            try:
                rows = self._load_gz_json(p)
                n_loaded += 1
                if isinstance(rows, list):
                    all_rows.extend(rows)
            except (OSError, ValueError):
                continue

        stats = {
            "n_tickers_requested": len(codes_all),
            "n_tickers_loaded": n_loaded,
            "n_from_cache": n_cached,
            "n_fetched_ok": n_fetched_ok,
            "n_failed": n_failed,
            "failed_codes": sorted(failed_codes),
            "total_raw_announcements": len(all_rows),
        }
        return all_rows, stats

    def _lookup_readonly_fred_cache(self, fred_id: str) -> bytes | None:
        """Reuse pre-2024 cached FRED CSVs from read-only v7/v8 caches if available."""
        if not self.readonly_fred_cache_dirs:
            return None
        cand_urls = (
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}&cosd=1990-01-01&coed=2023-12-31",
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={fred_id}",
        )
        for u in cand_urls:
            h = hashlib.sha256(u.encode("utf-8")).hexdigest()[:24]
            for cd in self.readonly_fred_cache_dirs:
                raw_p = cd / f"{h}.raw"
                if raw_p.is_file() and raw_p.stat().st_size > 20:
                    return raw_p.read_bytes()
        return None

    def _fetch_fred_csv(self, url: str) -> bytes:
        """Fetch FRED CSV cleanly via injectable fetcher or plain `curl --http1.1` (timeout 35s)."""
        if self._fetcher is not self._default_curl_fetch:
            return self._fetch_with_retry(url, headers={"User-Agent": _DEFAULT_USER_AGENT})
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            cmd = [
                "curl",
                "--http1.1",
                "-fsSL",
                "--proto",
                "=https",
                "--connect-timeout",
                "10",
                "--max-time",
                "35",
                url,
            ]
            res = subprocess.run(cmd, capture_output=True, check=False)
            if res.returncode == 0 and res.stdout:
                return res.stdout
            last_err = OSError(f"FRED fetch failed rc={res.returncode} for {url[:100]}")
            if attempt + 1 < self.max_retries:
                time.sleep(min(8.0, 0.75 * (2.0**attempt)))
        raise OSError(f"Exhausted FRED retries for {url[:100]}: {last_err}")

    def harvest_long_macro_pre2006(
        self,
    ) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
        """Download & seal (`< 2024-01-01`) pre-2006 long-history FRED China/Asia/Global macro."""
        series_out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        n_cached = 0
        n_readonly_reused = 0
        n_fetched = 0
        n_failed = 0
        n_sealed_dropped = 0
        failed_ids: list[str] = []

        for spec in CN_LONG_MACRO_CATALOG:
            cache_p = self.macro_cache_dir / f"{spec.fred_id}.csv"
            raw: bytes | None = None
            if cache_p.is_file() and cache_p.stat().st_size > 20:
                raw = cache_p.read_bytes()
                n_cached += 1
            else:
                ro_bytes = self._lookup_readonly_fred_cache(spec.fred_id)
                if ro_bytes is not None:
                    raw = ro_bytes
                    tmp = cache_p.with_suffix(".csv.tmp")
                    tmp.write_bytes(raw)
                    tmp.replace(cache_p)
                    n_readonly_reused += 1
                elif not self.offline:
                    url = (
                        "https://fred.stlouisfed.org/graph/fredgraph.csv"
                        f"?id={urllib.parse.quote(spec.fred_id, safe='')}"
                        "&cosd=1990-01-01&coed=2023-12-31"
                    )
                    try:
                        raw = self._fetch_fred_csv(url)
                        tmp = cache_p.with_suffix(".csv.tmp")
                        tmp.write_bytes(raw)
                        tmp.replace(cache_p)
                        n_fetched += 1
                        time.sleep(0.15)
                    except Exception:  # noqa: BLE001
                        n_failed += 1
                        failed_ids.append(spec.fred_id)
                        continue
            if raw is None:
                continue
            try:
                parsed = parse_fred_csv(
                    raw,
                    series_map={spec.key: spec.fred_id},
                    source_id=f"fred_v9_{spec.fred_id}",
                    strict_fail_on_2024=self.strict_fail_on_2024,
                )
                eps, vals, dropped = parsed[spec.key]
                n_sealed_dropped += int(dropped)
                series_out[spec.key] = (eps, vals)
            except SealedHoldoutViolationError:
                raise
            except Exception:  # noqa: BLE001
                n_failed += 1
                failed_ids.append(spec.fred_id)

        stats = {
            "n_catalog_series": len(CN_LONG_MACRO_CATALOG),
            "n_loaded": len(series_out),
            "n_from_cache": n_cached,
            "n_readonly_reused": n_readonly_reused,
            "n_fetched": n_fetched,
            "n_failed": n_failed,
            "failed_ids": failed_ids,
            "n_sealed_2024_dropped": n_sealed_dropped,
        }
        return series_out, stats


# ---------------------------------------------------------------------------
# Year-by-Year Audit (`2006..2023`) & End-to-End Orchestrator
# ---------------------------------------------------------------------------


def compute_cn_pit_year_by_year_audit(
    *,
    session_dates: Sequence[str],
    v8_active_mask: np.ndarray | None,
    v8_real_fund_mask: np.ndarray | None,
    v8_real_news_mask: np.ndarray | None,
    v8_macro_features: np.ndarray | None,
    v9_fund_res: Mapping[str, Any],
    v9_event_res: Mapping[str, Any],
    v9_macro_res: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute exact year-by-year (`2006..2023`) Before vs After coverage audit."""
    years = np.asarray([int(str(d)[:4]) for d in session_dates], dtype=np.int32)
    v9_rf = np.asarray(v9_fund_res["real_fund_mask"], dtype=bool)
    v9_fday = np.asarray(v9_fund_res["is_filing_day"], dtype=bool)
    v9_ev_day = np.asarray(v9_event_res["real_event_day_mask"], dtype=bool)
    v9_ev_act = np.asarray(v9_event_res["real_event_active_mask"], dtype=bool)
    v9_pred = np.asarray(v9_event_res["predict_day_mask"], dtype=bool)
    v9_div = np.asarray(v9_event_res["dividend_day_mask"], dtype=bool)
    v9_hobs = np.asarray(v9_event_res["holder_observed_mask"], dtype=bool)
    v9_ann_d = np.asarray(v9_event_res["ann_day_mask"], dtype=bool)
    v9_ann_w = np.asarray(v9_event_res["ann_window_mask"], dtype=bool)
    v9_mac = np.asarray(v9_macro_res["features"], dtype=np.float32)

    t_len, n_a = v9_rf.shape
    active = (
        np.asarray(v8_active_mask, dtype=bool)
        if v8_active_mask is not None
        else np.ones((t_len, n_a), dtype=bool)
    )
    v8_rf = (
        np.asarray(v8_real_fund_mask, dtype=bool) & active
        if v8_real_fund_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )
    v8_rn = (
        np.asarray(v8_real_news_mask, dtype=bool) & active
        if v8_real_news_mask is not None
        else np.zeros((t_len, n_a), dtype=bool)
    )

    comb_rf = (v8_rf | v9_rf) & active
    comb_ev_act = (v8_rn | v9_ev_act) & active
    comb_ev_day = (v8_rn | v9_ev_day | v9_fday) & active

    def _pct(mask: np.ndarray, denom: np.ndarray) -> float:
        d_sum = int(denom.sum())
        if d_sum <= 0:
            return 0.0
        return round(100.0 * float((mask & denom).sum()) / float(d_sum), 2)

    yearly: dict[str, dict[str, Any]] = {}
    for y in range(2006, 2024):
        iy = years == y
        if not iy.any():
            continue
        act_y = active[iy]
        all_y = np.ones_like(act_y, dtype=bool)
        v8_mac_pct = (
            round(100.0 * float((np.abs(v8_macro_features[iy]) > 1e-12).mean()), 2)
            if v8_macro_features is not None
            else None
        )
        v9_mac_pct = round(100.0 * float((np.abs(v9_mac[iy]) > 1e-12).mean()), 2)
        yearly[str(y)] = {
            "n_sessions": int(iy.sum()),
            "active_stock_sessions": int(act_y.sum()),
            "real_fund_before_v8_active_pct": _pct(v8_rf[iy], act_y),
            "real_fund_v9_only_active_pct": _pct(v9_rf[iy], act_y),
            "real_fund_after_combined_active_pct": _pct(comb_rf[iy], act_y),
            "real_fund_v9_all_cells_pct": _pct(v9_rf[iy], all_y),
            "real_fund_filing_days": int((v9_fday[iy] & act_y).sum()),
            "real_news_before_v8_active_pct": _pct(v8_rn[iy], act_y),
            "real_events_v9_day_active_pct": _pct(v9_ev_day[iy], act_y),
            "real_events_v9_window_active_pct": _pct(v9_ev_act[iy], act_y),
            "real_events_after_combined_window_active_pct": _pct(comb_ev_act[iy], act_y),
            "real_events_after_combined_day_active_pct": _pct(comb_ev_day[iy], act_y),
            "predict_event_days": int((v9_pred[iy] & act_y).sum()),
            "dividend_event_days": int((v9_div[iy] & act_y).sum()),
            "holder_observed_active_pct": _pct(v9_hobs[iy], act_y),
            "csrc_ann_event_days": int((v9_ann_d[iy] & act_y).sum()),
            "csrc_ann_window20_active_pct": _pct(v9_ann_w[iy], act_y),
            "macro_before_v8_nonzero_pct": v8_mac_pct,
            "macro_v9_pre2006_nonzero_pct": v9_mac_pct,
        }

    # Global totals
    overall = {
        "n_sessions": t_len,
        "n_assets": n_a,
        "active_stock_sessions": int(active.sum()),
        "real_fund_before_v8_active_pct": _pct(v8_rf, active),
        "real_fund_v9_only_active_pct": _pct(v9_rf, active),
        "real_fund_after_combined_active_pct": _pct(comb_rf, active),
        "real_fund_tickers_covered": int((v9_rf & active).any(axis=0).sum()),
        "real_news_before_v8_active_pct": _pct(v8_rn, active),
        "real_events_v9_day_active_pct": _pct(v9_ev_day, active),
        "real_events_v9_window_active_pct": _pct(v9_ev_act, active),
        "real_events_after_combined_window_active_pct": _pct(comb_ev_act, active),
        "real_events_tickers_covered": int((v9_ev_act & active).any(axis=0).sum()),
        "holder_tickers_covered": int((v9_hobs & active).any(axis=0).sum()),
        "csrc_ann_tickers_covered": int((v9_ann_d & active).any(axis=0).sum()),
        "macro_before_v8_overall_nonzero_pct": (
            round(100.0 * float((np.abs(v8_macro_features) > 1e-12).mean()), 2)
            if v8_macro_features is not None
            else None
        ),
        "macro_v9_pre2006_overall_nonzero_pct": round(
            100.0 * float((np.abs(v9_mac) > 1e-12).mean()), 2
        ),
    }

    return {"overall": overall, "year_by_year": yearly}


def _read_mem_available_gib() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = float(line.split()[1])
                return round(kb / (1024.0 * 1024.0), 2)
    except OSError:
        return None
    return None


def run_full_cn_pit_harvest_v9(
    *,
    universe_npz_path: Path | str,
    output_dir: Path | str,
    v8_cn_dir: Path | str | None = None,
    offline: bool = False,
    max_workers: int = 6,
    batch_size: int = 4,
    ann_max_pages_per_era: int = 6,
    ann_source: Literal["eastmoney", "cninfo"] = "eastmoney",
    readonly_fred_cache_dirs: Sequence[Path | str] = (),
    strict_fail_on_2024: bool = False,
    fetcher: Callable[[str, Mapping[str, str], float], bytes] | None = None,
) -> dict[str, Any]:
    """Run full Wave-9B CN historical PIT harvest, align onto `[T, N]`, save `.npz` & audit JSON."""
    t_start = time.monotonic()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    u_npz = np.load(Path(universe_npz_path), allow_pickle=False)
    session_dates = [str(x) for x in u_npz["session_dates"].tolist()]
    session_epochs = np.asarray(u_npz["session_epochs"], dtype=np.int32)
    tickers = [str(x) for x in u_npz["tickers"].tolist()]
    if int(np.max(session_epochs)) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise SealedHoldoutViolationError("Universe index violates < 2024 temporal seal")

    harvester = CnEastmoneyPitHarvester(
        cache_dir=out_dir,
        offline=offline,
        max_workers=max_workers,
        batch_size=batch_size,
        ann_max_pages_per_era=ann_max_pages_per_era,
        ann_source=ann_source,
        readonly_fred_cache_dirs=readonly_fred_cache_dirs,
        strict_fail_on_2024=strict_fail_on_2024,
        fetcher=fetcher,
    )

    # 1. Harvest all 7 Eastmoney Datacenter tables
    dc_tables, dc_stats = harvester.harvest_datacenter_all_tickers(tickers)

    # 2. Harvest era-sliced CSRC statutory corporate disclosures (2006..2023)
    ann_rows, ann_stats = harvester.harvest_announcements_all_tickers(tickers)

    # 3. Harvest pre-2006 long-history FRED China/Asia/Global macro series
    macro_series, macro_dl_stats = harvester.harvest_long_macro_pre2006()

    # 4. Strict ML4T PIT parsing (hard-reject NOTICE_DATE=None, < REPORT_DATE, >= 2024-01-01)
    fund_by_code, fund_audit = parse_eastmoney_financial_tables_pit(
        balance_rows=dc_tables["balance"],
        income_rows=dc_tables["income"],
        cashflow_rows=dc_tables["cashflow"],
        cpd_rows=dc_tables["cpd"],
        processing_buffer_days=1,
        strict_fail_on_2024=strict_fail_on_2024,
    )
    predict_by_code, predict_audit = parse_eastmoney_predict_pit(
        dc_tables["predict"],
        processing_buffer_days=1,
        strict_fail_on_2024=strict_fail_on_2024,
    )
    div_by_code, div_audit = parse_eastmoney_sharebonus_pit(
        dc_tables["sharebonus"],
        processing_buffer_days=1,
        strict_fail_on_2024=strict_fail_on_2024,
    )
    holder_by_code, holder_audit = parse_eastmoney_holdernum_pit(
        dc_tables["holdernum"],
        processing_buffer_days=1,
        strict_fail_on_2024=strict_fail_on_2024,
    )
    ann_by_code, ann_audit = parse_eastmoney_announcements_pit(
        ann_rows,
        processing_buffer_days=1,
        strict_fail_on_2024=strict_fail_on_2024,
    )

    # 5. Strictly causal panel alignment (`available_epoch = notice_epoch + 1 <= session_epoch`)
    fund_panel = align_cn_pit_fundamentals_to_panel(fund_by_code, tickers, session_epochs)
    event_panel = align_cn_pit_events_to_panel(
        predict_by_code6=predict_by_code,
        dividend_by_code6=div_by_code,
        holder_by_code6=holder_by_code,
        ann_by_code6=ann_by_code,
        tickers=tickers,
        session_epochs=session_epochs,
    )
    macro_panel = build_cn_long_macro_pre2006(macro_series, session_epochs)

    # 6. Hard 0-NaN/Inf & <2024 seal assertions before writing outputs
    for name, arr in (
        ("fundamentals_features", fund_panel["features"]),
        ("fundamentals_staleness_days", fund_panel["staleness_days"]),
        ("events_features", event_panel["features"]),
        ("macro_features", macro_panel["features"]),
        ("macro_raw_values", macro_panel["raw_values"]),
    ):
        nonfin = int((~np.isfinite(arr)).sum())
        if nonfin != 0:
            raise RuntimeError(f"Non-finite values detected in {name}: count={nonfin}")

    for label, ep_val in (
        ("fundamentals_max_available_epoch", fund_panel["max_available_epoch"]),
        ("events_max_available_epoch", event_panel["max_available_epoch"]),
        ("macro_max_obs_epoch", macro_panel["max_obs_epoch"]),
    ):
        if int(ep_val) >= PRE_2024_EPOCH_DAY_LIMIT:
            raise SealedHoldoutViolationError(f"{label}={ep_val} >= {PRE_2024_EPOCH_DAY_LIMIT}")

    # 7. Save compact compressed verified `.npz` deliverables atomically
    fund_npz_path = out_dir / "cn_eastmoney_pit_fundamentals_v9.npz"
    event_npz_path = out_dir / "cn_eastmoney_events_2006_2023_v9.npz"
    macro_npz_path = out_dir / "cn_long_macro_pre2006_v9.npz"

    np.savez_compressed(
        fund_npz_path,
        features=fund_panel["features"],
        feature_names=np.asarray(fund_panel["feature_names"]),
        real_fund_mask=fund_panel["real_fund_mask"].astype(np.uint8),
        is_filing_day=fund_panel["is_filing_day"].astype(np.uint8),
        staleness_days=fund_panel["staleness_days"],
        session_dates=np.asarray(session_dates),
        session_epochs=session_epochs,
        tickers=np.asarray(tickers),
        max_available_epoch=np.int64(fund_panel["max_available_epoch"]),
        schema_version=np.asarray(CN_PIT_V9_SCHEMA_VERSION),
    )

    np.savez_compressed(
        event_npz_path,
        features=event_panel["features"],
        feature_names=np.asarray(event_panel["feature_names"]),
        real_event_day_mask=event_panel["real_event_day_mask"].astype(np.uint8),
        real_event_active_mask=event_panel["real_event_active_mask"].astype(np.uint8),
        predict_day_mask=event_panel["predict_day_mask"].astype(np.uint8),
        dividend_day_mask=event_panel["dividend_day_mask"].astype(np.uint8),
        holder_day_mask=event_panel["holder_day_mask"].astype(np.uint8),
        holder_observed_mask=event_panel["holder_observed_mask"].astype(np.uint8),
        ann_day_mask=event_panel["ann_day_mask"].astype(np.uint8),
        ann_window_mask=event_panel["ann_window_mask"].astype(np.uint8),
        session_dates=np.asarray(session_dates),
        session_epochs=session_epochs,
        tickers=np.asarray(tickers),
        max_available_epoch=np.int64(event_panel["max_available_epoch"]),
        schema_version=np.asarray(CN_PIT_V9_SCHEMA_VERSION),
    )

    np.savez_compressed(
        macro_npz_path,
        features=macro_panel["features"],
        feature_names=np.asarray(macro_panel["feature_names"]),
        raw_values=macro_panel["raw_values"],
        raw_observed_mask=macro_panel["raw_observed_mask"].astype(np.uint8),
        raw_series_names=np.asarray(macro_panel["raw_series_names"]),
        session_dates=np.asarray(session_dates),
        session_epochs=session_epochs,
        max_obs_epoch=np.int64(macro_panel["max_obs_epoch"]),
        schema_version=np.asarray(CN_PIT_V9_SCHEMA_VERSION),
    )

    # 8. Optional read-only Wave-8A baseline comparison for Before vs After audit
    v8_active: np.ndarray | None = None
    v8_rf: np.ndarray | None = None
    v8_rn: np.ndarray | None = None
    v8_mac: np.ndarray | None = None
    if v8_cn_dir is not None:
        v8_p = Path(v8_cn_dir)
        masks_p = v8_p / "modality_observed_masks_v8.npy"
        mac_p = v8_p / "macro_v8_regime_features.npy"
        if masks_p.is_file():
            m8 = np.load(masks_p, mmap_mode="r")
            v8_active = np.asarray(m8[:, :, 0] > 0, dtype=bool)
            v8_rf = np.asarray(m8[:, :, 1] > 0, dtype=bool)
            v8_rn = np.asarray(m8[:, :, 3] > 0, dtype=bool)
        if mac_p.is_file():
            v8_mac = np.asarray(np.load(mac_p, mmap_mode="r"), dtype=np.float32)

    yby_audit = compute_cn_pit_year_by_year_audit(
        session_dates=session_dates,
        v8_active_mask=v8_active,
        v8_real_fund_mask=v8_rf,
        v8_real_news_mask=v8_rn,
        v8_macro_features=v8_mac,
        v9_fund_res=fund_panel,
        v9_event_res=event_panel,
        v9_macro_res=macro_panel,
    )

    output_files = {
        "cn_eastmoney_pit_fundamentals_v9.npz": {
            "path": str(fund_npz_path),
            "size_bytes": int(fund_npz_path.stat().st_size),
            "sha256": compute_file_sha256(fund_npz_path),
            "shape": list(fund_panel["features"].shape),
        },
        "cn_eastmoney_events_2006_2023_v9.npz": {
            "path": str(event_npz_path),
            "size_bytes": int(event_npz_path.stat().st_size),
            "sha256": compute_file_sha256(event_npz_path),
            "shape": list(event_panel["features"].shape),
        },
        "cn_long_macro_pre2006_v9.npz": {
            "path": str(macro_npz_path),
            "size_bytes": int(macro_npz_path.stat().st_size),
            "sha256": compute_file_sha256(macro_npz_path),
            "shape": list(macro_panel["features"].shape),
        },
    }

    summary = {
        "schema_version": CN_PIT_V9_SCHEMA_VERSION,
        "market": "CN",
        "strictly_pre_2024": True,
        "sealed_date_limit": PRE_2024_DATE_LIMIT,
        "sealed_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "min_session_date": session_dates[0],
        "max_session_date": session_dates[-1],
        "max_session_epoch": int(np.max(session_epochs)),
        "n_sessions": len(session_dates),
        "n_tickers": len(tickers),
        "zero_nan_inf_verified": True,
        "zero_null_notice_date_kept": True,
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "mem_available_gib": _read_mem_available_gib(),
        "harvest_stats": {
            "eastmoney_datacenter": dc_stats,
            "eastmoney_announcements": ann_stats,
            "fred_long_macro": macro_dl_stats,
        },
        "pit_parse_audits": {
            "fundamentals": fund_audit.to_summary_dict(),
            "predict": predict_audit.to_summary_dict(),
            "sharebonus": div_audit.to_summary_dict(),
            "holdernum": holder_audit.to_summary_dict(),
            "announcements": ann_audit.to_summary_dict(),
        },
        "macro_per_series_coverage": macro_panel["per_series_coverage"],
        "coverage_audit": yby_audit,
        "output_files": output_files,
    }

    summary_path = out_dir / "cn_pit_harvest_v9_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wave-9B China A-Share Exhaustive Historical PIT Harvester (2006-2023)"
    )
    import os

    default_base = os.environ.get("MARS_TITAN_PHASE2_LAB_DIR", "./phase2_lab")
    parser.add_argument(
        "--universe-npz",
        default=f"{default_base}/master_multimodal_dataset_v8/CN/universe_index_CN.npz",
    )
    parser.add_argument(
        "--v8-cn-dir",
        default=f"{default_base}/master_multimodal_dataset_v8/CN",
    )
    parser.add_argument(
        "--output-dir",
        default=f"{default_base}/equitable_pit_cache_v9/CN",
    )
    parser.add_argument("--max-workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ann-max-pages-per-era", type=int, default=6)
    parser.add_argument(
        "--ann-source",
        choices=("eastmoney", "cninfo"),
        default="cninfo",
    )
    parser.add_argument(
        "--readonly-fred-cache-dir",
        action="append",
        default=[
            f"{default_base}/external_multimodal_data/_raw_cache",
            f"{default_base}/master_multimodal_dataset_v8/_raw_cache",
        ],
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = run_full_cn_pit_harvest_v9(
        universe_npz_path=args.universe_npz,
        output_dir=args.output_dir,
        v8_cn_dir=args.v8_cn_dir,
        offline=args.offline,
        max_workers=args.max_workers,
        batch_size=args.batch_size,
        ann_max_pages_per_era=args.ann_max_pages_per_era,
        ann_source=args.ann_source,
        readonly_fred_cache_dirs=args.readonly_fred_cache_dir,
    )
    ov = summary["coverage_audit"]["overall"]
    y06 = summary["coverage_audit"]["year_by_year"].get("2006", {})
    print(
        f"[DONE] CN PIT v9 complete in {summary['elapsed_seconds']}s | "
        f"RealFund: {ov['real_fund_before_v8_active_pct']}% -> "
        f"{ov['real_fund_after_combined_active_pct']}% | "
        f"RealEvents(win): {ov['real_news_before_v8_active_pct']}% -> "
        f"{ov['real_events_after_combined_window_active_pct']}% | "
        f"Macro2006: {y06.get('macro_before_v8_nonzero_pct')}% -> "
        f"{y06.get('macro_v9_pre2006_nonzero_pct')}%",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
