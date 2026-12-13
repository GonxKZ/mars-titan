"""Hard column allowlist + denylist validator for Eastmoney CN corporate-action parquets.

Forensic audit of Stage-1 raw Eastmoney CN parquets in ``external_v14/cn_pit_carry/``
and Codex Astra Pass 1A (P1-10) confirmed two leakage classes embedded in source tables:
1. **Explicit future-return / scrape-snapshot columns:**
   - ``em_cn_dividends.parquet``: ``D10_CLOSE_ADJCHRATE``, ``BD10_CLOSE_ADJCHRATE``,
     ``D30_CLOSE_ADJCHRATE``, ``EX_DIVIDEND_DAYS``.
   - ``em_cn_buybacks.parquet``: ``RCHANGE1DCP``, ``RCHANGE20DCP_CP``, ``RCHANGE20DC_CP``,
     ``RCHANGE20DC``, ``RCHANGE20DCP``, plus scrape-time snapshot price/mcap columns
     (``NEWPRICE``, ``CPRICE``, ``ZSZ``, ``ZSZXX``, ``ZSZSX``, ``LTSZXX``, ``LTSZSX``).
2. **Mutable post-announcement outcome / completion fields mixed onto announcement rows:**
   - ``em_cn_buybacks.parquet`` joins initial board plan announcements (``DIM_DATE``) with
     months-later completion/execution state (``REPURPROGRESS``, ``FINISHDATE``,
     ``UPDATEDATE``, ``UPD``, ``EDATE``, ``DIM_DATE3``, ``REPURADVANCEDATE``, executed
     amounts/shares/prices ``REPURAMOUNT``, ``REPURNUM``, ``REPURPRICECAP1``,
     ``REPURPRICELOWER1``, ``ZJJG``, ``ZJSL``, ``ZJJE``, ``ZJSZBL``, ``ZJLTBL``, ``ZGJ``,
     ``ZDJ``, ``SLSX``, ``SLXX``, ``JESX``, ``JEXX``, ``HGJG_VAG``, ``REMARK2``).
   - ``em_cn_dividends.parquet`` carries mutable ``ASSIGN_PROGRESS`` completion state on
     the same row as ``PLAN_NOTICE_DATE``.

This module enforces:
- Fail-closed announcement-time column allowlist + hard denylist (stripping both
  post-event returns/snapshots AND post-announcement mutable completion fields!).
- Mandatory valid announcement clock (fail-closed if no announcement date column exists;
  quarantining any row with missing or unparseable announcement/event dates).
- Explicit ``announcement_date``, ``avail_date`` (conservative ``T+1`` open),
  ``avail_ts_ns``, and ``disclosure_edition`` versioning (with optional separate
  ``buybacks_outcome`` edition gated strictly on completion disclosure date!).
- Strict Mode A (``< 2024-01-01T00:00:00Z``) sealing and atomic zstd parquet output.
"""

from __future__ import annotations

import bisect
import datetime as dt
import functools
import hashlib
import os
import re
import unicodedata
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _fsync_dir_best_effort(dir_path: Path) -> None:
    """Best-effort POSIX directory fsync after atomic ``os.replace``."""
    try:
        dir_fd = os.open(dir_path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


SEAL_DATE_ISO: str = "2024-01-01"
SEAL_TS_NS: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Hard denylist patterns: any column matching one of these is strictly forbidden in
# announcement-time V15 tables regardless of table type.
DENYLIST_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("post_event_close_adjchrate", re.compile(r"^B?D\d+_CLOSE_ADJCHRATE$", re.IGNORECASE)),
    ("post_event_rchange", re.compile(r"^RCHANGE", re.IGNORECASE)),
    ("scrape_age_ex_dividend_days", re.compile(r"^EX_DIVIDEND_DAYS$", re.IGNORECASE)),
    (
        "scrape_snapshot_price_or_mcap",
        re.compile(r"^(NEWPRICE|CPRICE|ZSZ|ZSZXX|ZSZSX|LTSZXX|LTSZSX)$", re.IGNORECASE),
    ),
    (
        "explicit_future_or_label_prefix",
        re.compile(r"^(Y_|D_PLUS_|POST_|FUTURE_|FORWARD_|NEXT_)", re.IGNORECASE),
    ),
)

# Mutable post-announcement outcome/completion fields forbidden on announcement-time rows!
# These may ONLY appear in a separately dated completion edition (e.g. ``buybacks_outcome``)
# gated strictly at ``max(FINISHDATE, UPDATEDATE)``.
MUTABLE_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "ASSIGN_PROGRESS",
        "REPURPROGRESS",
        "FINISHDATE",
        "UPDATEDATE",
        "UPD",
        "EDATE",
        "DIM_DATE3",
        "REPURADVANCEDATE",
        "REPURAMOUNT",
        "REPURNUM",
        "REPURPRICECAP1",
        "REPURPRICELOWER1",
        "ZJJG",
        "ZJSL",
        "ZJJE",
        "ZJSZBL",
        "ZJLTBL",
        "ZGJ",
        "ZDJ",
        "SLSX",
        "SLXX",
        "JESX",
        "JEXX",
        "HGJG_VAG",
        "REMARK2",
        "SHMRSLTNOTICEDATE",
    }
)

# Canonical derived PIT clock & schema columns appended to sanitized output tables.
CANONICAL_CLOCK_COLUMNS: frozenset[str] = frozenset(
    {
        "announcement_date",
        "avail_date",
        "avail_ts_ns",
        "disclosure_edition",
    }
)

# Verified PIT announcement-time column allowlists per Eastmoney CN corporate action table.
DIVIDENDS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "SECUCODE",
        "SECURITY_NAME_ABBR",
        "SECURITY_INNER_CODE",
        "ORG_CODE",
        "SECURITY_CODE",
        "BONUS_IT_RATIO",
        "BONUS_RATIO",
        "IT_RATIO",
        "PRETAX_BONUS_RMB",
        "PLAN_NOTICE_DATE",
        "EQUITY_RECORD_DATE",
        "EX_DIVIDEND_DATE",
        "REPORT_DATE",
        "IMPL_PLAN_PROFILE",
        "NOTICE_DATE",
        "MARKET_TYPE",
        "IS_KCB",
        "BASIC_EPS",
        "BVPS",
        "PER_CAPITAL_RESERVE",
        "PER_UNASSIGN_PROFIT",
        "PNP_YOY_RATIO",
        "TOTAL_SHARES",
        "PUBLISH_DATE",
        "DIVIDENT_RATIO",
    }
)

BUYBACKS_ALLOWLIST: frozenset[str] = frozenset(
    {
        "SECUCODE",
        "SECURITY_CODE",
        "SECURITYSHORTNAME",
        "COMPANYCODE",
        "COMPANYCODE2",
        "DIM_SCODE",
        "DIM_SCODE2",
        "DIM_UCODE",
        "MARKET",
        "SHARETYPE",
        "REPURCODE",
        "REPUROBJECTIVE",
        "REPURAMOUNTLIMIT",
        "REPURAMOUNTLOWER",
        "REPURNUMCAP",
        "REPURNUMLOWER",
        "REPURPRICECAP",
        "REPURPRICELOWER",
        "REPURSTARTDATE",
        "REPURENDDATE",
        "NOTICEDATE",
        "REPORTDATE",
        "DIM_DATE",
        "LBRQ",
        "REMARK",
        "BZ",
        "SFFHSP",
        "AGSZBHXS",
        "JHJG_VAG",
        "JHSL_VAG",
        "JHJE_VAG",
    }
)

# Separate disclosure edition for post-completion buyback outcomes, gated ONLY on completion clock!
BUYBACKS_OUTCOME_ALLOWLIST: frozenset[str] = frozenset(
    {
        "SECUCODE",
        "SECURITY_CODE",
        "SECURITYSHORTNAME",
        "COMPANYCODE",
        "DIM_SCODE",
        "REPURCODE",
        "REPURPROGRESS",
        "FINISHDATE",
        "UPDATEDATE",
        "REPURAMOUNT",
        "REPURNUM",
        "REPURPRICECAP1",
        "REPURPRICELOWER1",
        "ZJJG",
        "ZJSL",
        "ZJJE",
        "ZJSZBL",
        "ZJLTBL",
    }
)

SHARE_CAPITAL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "SECUCODE",
        "SECURITY_CODE",
        "ORG_CODE",
        "SECURITY_NAME_ABBR",
        "INFO_CODE",
        "MARKET_CODE",
        "SECURITY_TYPE_CODE",
        "IS_USE",
        "END_DATE",
        "NOTICE_DATE",
        "LISTING_DATE",
        "CHANGE_REASON",
        "CHANGE_REASON_EXPLAIN",
        "LIMITED_SHARES",
        "UNLIMITED_SHARES",
        "TOTAL_SHARES",
        "LIMITED_SHARES_RATIO",
        "LISTED_SHARES_RATIO",
        "TOTAL_SHARES_RATIO",
        "LISTED_A_SHARES",
        "LIMITED_A_SHARES",
        "LISTED_A_SHARES_RATIO",
        "LIMITED_A_SHARES_RATIO",
        "B_FREE_SHARE",
        "H_FREE_SHARE",
        "B_FREE_SHARE_RATIO",
        "H_FREE_SHARE_RATIO",
        "NON_FREE_SHARES",
        "NON_FREESHARES_RATIO",
        "LIMITED_B_SHARES",
        "LIMITED_BSHARES_RATIO",
        "OTHER_FREE_SHARES",
        "OTHER_FREESHARES_RATIO",
        "LIMITED_STATE_SHARES",
        "LIMITED_STATE_LEGAL",
        "LIMITED_OTHARS",
        "LIMITED_DOMESTIC_NOSTATE",
        "LIMITED_DOMESTIC_NATURAL",
        "LOCK_SHARES",
        "LIMITED_FOREIGN_SHARES",
        "LIMITED_OVERSEAS_NOSTATE",
        "LIMITED_OVERSEAS_NATURAL",
        "LIMITED_H_SHARES",
        "SPONSOR_SHARES",
        "STATE_SPONSOR_SHARES",
        "SPONSOR_SOCIAL_SHARES",
        "RAISE_SHARES",
        "RAISE_STATE_SHARES",
        "RAISE_DOMESTIC_SHARES",
        "RAISE_OVERSEAS_SHARES",
        "LIMITED_SHARES_CHANGE",
        "UNLIMITED_SHARES_CHANGE",
        "TOTAL_SHARES_CHANGE",
        "LISTED_ASHARES_CHANGE",
        "LIMITED_ASHARES_CHANGE",
        "B_FREESHARE_CHANGE",
        "H_FREESHARE_CHANGE",
        "LIMITED_BSHARES_CHANGE",
        "NONFREE_SHARES_CHANGE",
        "OTHERFREE_SHARES_CHANGE",
        "FREE_SHARES",
        "LIMITED_H_SHARES_RATIO",
        "LIMITED_H_SHARES_CHANGE",
        "IS_FREE_WINDOW",
        "IS_LIMITED_WINDOW",
        "LISTED_A_RATIOPC",
        "LISTED_B_RATIOPC",
        "LISTED_H_RATIOPC",
        "LISTED_OTHER_RATIOPC",
        "LISTED_SUM_RATIOPC",
        "TOTAL_A_SHARES",
        "FREELIQCI_SHARES",
        "PREFERRED_SHARES",
    }
)

TABLE_ALLOWLISTS: dict[str, frozenset[str]] = {
    "dividends": DIVIDENDS_ALLOWLIST,
    "buybacks": BUYBACKS_ALLOWLIST,
    "buybacks_outcome": BUYBACKS_OUTCOME_ALLOWLIST,
    "share_capital": SHARE_CAPITAL_ALLOWLIST,
}

TABLE_DATE_COLUMNS: dict[str, tuple[str, ...]] = {
    "dividends": (
        "PLAN_NOTICE_DATE",
        "NOTICE_DATE",
        "EQUITY_RECORD_DATE",
        "EX_DIVIDEND_DATE",
        "REPORT_DATE",
        "PUBLISH_DATE",
    ),
    "buybacks": (
        "DIM_DATE",
        "NOTICEDATE",
        "REPURSTARTDATE",
        "REPURENDDATE",
        "REPORTDATE",
        "LBRQ",
    ),
    "buybacks_outcome": (
        "FINISHDATE",
        "UPDATEDATE",
    ),
    "share_capital": (
        "NOTICE_DATE",
        "END_DATE",
        "LISTING_DATE",
    ),
}

# Primary public announcement / disclosure clock priority per table_kind (P1-10 -> P0!).
# CRITICAL (spec §16.4 L1067):
# - dividends: canonical NOTICE_DATE is REQUIRED (NEVER fall back to PLAN_NOTICE_DATE for a whole
#   implementation row when NOTICE_DATE is null; conservative max ceiling also bounds PUBLISH_DATE).
# - buybacks: NOTICEDATE is REQUIRED (DIM_DATE NEVER releases earlier than NOTICEDATE).
# - buybacks_outcome: UPDATEDATE is REQUIRED (FINISHDATE alone is NEVER sufficient).
TABLE_ANNOUNCEMENT_CLOCK_PRIORITY: dict[str, tuple[str, ...]] = {
    "dividends": ("NOTICE_DATE",),
    "buybacks": ("NOTICEDATE",),
    "buybacks_outcome": ("UPDATEDATE",),
    "share_capital": ("NOTICE_DATE",),
}

# Secondary date columns that must also be <= announcement_date ceiling (max-bounded!)
TABLE_CONSERVATIVE_CLOCK_CEILING: dict[str, tuple[str, ...]] = {
    "dividends": ("NOTICE_DATE", "PLAN_NOTICE_DATE", "PUBLISH_DATE"),
    "buybacks": ("NOTICEDATE", "DIM_DATE"),
    "buybacks_outcome": ("UPDATEDATE", "FINISHDATE"),
    "share_capital": ("NOTICE_DATE",),
}


class EastmoneyLeakageError(ValueError):
    """Raised when a forbidden lookahead/mutable column or missing clock is detected."""


@dataclass(frozen=True)
class EastmoneyValidationReport:
    """Audit receipt returned by column validation / sanitization."""

    table_kind: str
    input_columns: tuple[str, ...]
    kept_columns: tuple[str, ...]
    stripped_denylisted: tuple[str, ...]
    stripped_non_allowlisted: tuple[str, ...]
    denylist_reasons: dict[str, str]
    rows_input: int = 0
    rows_output: int = 0
    rows_dropped_by_seal: int = 0
    rows_quarantined_undated: int = 0
    rows_quarantined_unparseable: int = 0
    mode: str = "modeA_pre2024"
    seal_date: str = SEAL_DATE_ISO
    schema_version: str = "em_announcement_v2"

    def to_dict(self) -> dict[str, Any]:
        return {
            "table_kind": self.table_kind,
            "schema_version": self.schema_version,
            "n_input_columns": len(self.input_columns),
            "n_kept_columns": len(self.kept_columns),
            "kept_columns": list(self.kept_columns),
            "stripped_denylisted": list(self.stripped_denylisted),
            "stripped_non_allowlisted": list(self.stripped_non_allowlisted),
            "denylist_reasons": dict(self.denylist_reasons),
            "rows_input": self.rows_input,
            "rows_output": self.rows_output,
            "rows_dropped_by_seal": self.rows_dropped_by_seal,
            "rows_quarantined_undated": self.rows_quarantined_undated,
            "rows_quarantined_unparseable": self.rows_quarantined_unparseable,
            "mode": self.mode,
            "seal_date": self.seal_date,
        }


def match_denylist_reason(col_name: str, *, table_kind: str | None = None) -> str | None:
    """Return the denylist rule name if ``col_name`` is forbidden, else ``None``."""
    norm = unicodedata.normalize("NFKC", str(col_name))
    col = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf").strip()
    for rule_name, pattern in DENYLIST_REGEXES:
        if pattern.search(col):
            return rule_name
    kind = "" if table_kind is None else table_kind.strip().lower()
    if kind != "buybacks_outcome" and col.upper() in MUTABLE_OUTCOME_COLUMNS:
        return "post_announcement_mutable_outcome"
    return None


def validate_columns(
    columns: Iterable[str],
    table_kind: str,
    *,
    strict_allowlist: bool = True,
) -> EastmoneyValidationReport:
    """Classify columns into kept, denylisted (lookahead/mutable), and unknown non-allowlisted."""
    kind = table_kind.strip().lower()
    if kind not in TABLE_ALLOWLISTS:
        allowed = sorted(TABLE_ALLOWLISTS)
        raise ValueError(f"Unknown Eastmoney table_kind {table_kind!r}; expected one of {allowed}")
    allow = TABLE_ALLOWLISTS[kind] | CANONICAL_CLOCK_COLUMNS
    in_cols = tuple(str(c) for c in columns)
    kept: list[str] = []
    denied: list[str] = []
    unknown: list[str] = []
    reasons: dict[str, str] = {}

    for col in in_cols:
        reason = match_denylist_reason(col, table_kind=kind)
        if reason is not None:
            denied.append(col)
            reasons[col] = reason
            continue
        if strict_allowlist and col not in allow:
            unknown.append(col)
            continue
        kept.append(col)

    return EastmoneyValidationReport(
        table_kind=kind,
        input_columns=in_cols,
        kept_columns=tuple(kept),
        stripped_denylisted=tuple(denied),
        stripped_non_allowlisted=tuple(unknown),
        denylist_reasons=reasons,
        schema_version=f"em_{kind}_v2",
    )


def assert_no_lookahead_columns(
    columns: Iterable[str],
    table_kind: str | None = None,
) -> None:
    """Fail-closed gate asserting zero denylisted (and, if typed, zero unknown) columns."""
    cols = [str(c) for c in columns]
    bad_denied: dict[str, str] = {}
    for col in cols:
        reason = match_denylist_reason(col, table_kind=table_kind)
        if reason is not None:
            bad_denied[col] = reason
    if bad_denied:
        raise EastmoneyLeakageError(
            f"Forbidden Eastmoney lookahead/mutable columns detected: {sorted(bad_denied.items())}"
        )
    if table_kind is not None:
        report = validate_columns(cols, table_kind, strict_allowlist=True)
        if report.stripped_non_allowlisted:
            raise EastmoneyLeakageError(
                f"Non-allowlisted columns for Eastmoney table {table_kind!r}: "
                f"{list(report.stripped_non_allowlisted)}"
            )


_EPOCH_DATE = dt.date(1970, 1, 1)
_NS_PER_SEC = 1_000_000_000


def _iso_utc_to_ns(iso_date: str, *, hour: int = 0, minute: int = 0) -> int:
    """Convert UTC ISO date (+ optional hour/minute) to exact integer nanoseconds (0 float drift)."""
    days = (dt.date.fromisoformat(iso_date) - _EPOCH_DATE).days
    return (days * 86_400 + hour * 3_600 + minute * 60) * _NS_PER_SEC


@functools.lru_cache(maxsize=1)
def _xshg_session_isos() -> tuple[str, ...]:
    """Sorted official XSHG trading session ISO dates via exchange_calendars."""
    try:
        import exchange_calendars as xcals

        cal = xcals.get_calendar("XSHG")
        return tuple(ts.strftime("%Y-%m-%d") for ts in cal.sessions)
    except Exception:
        return ()


def _next_weekday_iso(iso_date: str) -> str:
    d = dt.date.fromisoformat(iso_date) + dt.timedelta(days=1)
    while d.weekday() >= 5:
        d += dt.timedelta(days=1)
    return d.isoformat()


def _next_xshg_session_iso(iso_date: str) -> str:
    """Strictly next XSHG trading session > ``iso_date`` (skips CN statutory holidays)."""
    sessions = _xshg_session_isos()
    if sessions and sessions[0] <= iso_date < sessions[-1]:
        idx = bisect.bisect_right(sessions, iso_date)
        if idx < len(sessions):
            return sessions[idx]
    return _next_weekday_iso(iso_date)


def _parse_iso_date_strict(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Parse ``YYYY-MM-DD`` prefixes strictly, flagging any non-null unparseable value."""
    is_null = series.isna()
    raw_str = series.astype("string").str.strip()
    is_blank = raw_str.isna() | (raw_str == "") | raw_str.str.lower().isin(["none", "nan", "nat"])
    effectively_null = is_null | is_blank
    prefix = raw_str.str.slice(0, 10)
    matches = prefix.str.match(_ISO_RE, na=False)

    valid_vals: list[str | None] = []
    bad_flags: list[bool] = []
    for null_flag, ok_fmt, pref in zip(
        effectively_null.to_list(), matches.to_list(), prefix.to_list(), strict=True
    ):
        if null_flag:
            valid_vals.append(None)
            bad_flags.append(False)
            continue
        if not ok_fmt or pref is None:
            valid_vals.append(None)
            bad_flags.append(True)
            continue
        try:
            dt.date.fromisoformat(str(pref))
            valid_vals.append(str(pref))
            bad_flags.append(False)
        except ValueError:
            valid_vals.append(None)
            bad_flags.append(True)

    return (
        pd.Series(valid_vals, index=series.index, dtype="string"),
        pd.Series(bad_flags, index=series.index, dtype=bool),
    )


def _apply_clock_validation_and_mode_seal(
    df: pd.DataFrame,
    table_kind: str,
    *,
    mode: str,
    seal_date: str,
    raise_on_missing_clock: bool = False,
) -> tuple[pd.DataFrame, int, int, int]:
    """Require valid announcement clock, quarantine undated/unparseable rows, and seal mode.

    Returns ``(clean_df, n_dropped_by_seal, n_quarantined_undated, n_quarantined_unparseable)``.
    """
    if mode not in ("modeA_pre2024", "modeB_live_t0", "unfiltered"):
        raise ValueError(f"Unsupported mode {mode!r}")

    clock_priority = TABLE_ANNOUNCEMENT_CLOCK_PRIORITY[table_kind]
    present_clock_cols = [c for c in clock_priority if c in df.columns]
    if not present_clock_cols:
        if raise_on_missing_clock:
            raise EastmoneyLeakageError(
                f"Eastmoney {table_kind!r} table is missing required announcement clock columns "
                f"(expected at least one of {clock_priority})"
            )
        # Fail-closed quarantine: NEVER admit rows lacking an announcement clock!
        out = df.iloc[0:0].copy()
        out["announcement_date"] = pd.Series(dtype="string")
        out["avail_date"] = pd.Series(dtype="string")
        out["avail_ts_ns"] = pd.Series(dtype=np.int64)
        out["disclosure_edition"] = pd.Series(dtype="string")
        return out, 0, int(len(df)), 0

    if len(df) == 0:
        out = df.copy()
        out["announcement_date"] = pd.Series(dtype="string")
        out["avail_date"] = pd.Series(dtype="string")
        out["avail_ts_ns"] = pd.Series(dtype=np.int64)
        out["disclosure_edition"] = pd.Series(dtype="string")
        return out, 0, 0, 0

    date_cols = [c for c in TABLE_DATE_COLUMNS[table_kind] if c in df.columns]
    parsed_map: dict[str, pd.Series] = {}
    any_unparseable = pd.Series(False, index=df.index, dtype=bool)
    for col in date_cols:
        iso_s, bad_s = _parse_iso_date_strict(df[col])
        parsed_map[col] = iso_s
        any_unparseable |= bad_s

    # Resolve row public announcement / disclosure clock conservatively (P1-10 -> P0):
    # 1. Require a valid primary public disclosure clock (NOTICEDATE for buybacks; UPDATEDATE for
    #    buybacks_outcome; NOTICE_DATE/PLAN_NOTICE_DATE for dividends; NOTICE_DATE for share_cap).
    #    Rows missing their required public clock are quarantined as undated!
    # 2. Take the conservative max across ceiling columns (e.g. max(NOTICEDATE, DIM_DATE),
    #    max(UPDATEDATE, FINISHDATE), max(NOTICE_DATE, PLAN_NOTICE_DATE)) so an earlier board/dim
    #    date NEVER releases a row before its public notice or update disclosure date!
    ann_date = pd.Series(pd.NA, index=df.index, dtype="string")
    for col in present_clock_cols:
        ann_date = ann_date.fillna(parsed_map[col])

    ceiling_cols = [c for c in TABLE_CONSERVATIVE_CLOCK_CEILING[table_kind] if c in parsed_map]
    for col in ceiling_cols:
        s_c = parsed_map[col]
        # Only raise already-valid ann_date to a later ceiling date (never fill missing primary!)
        ann_date = ann_date.where(
            ann_date.isna() | s_c.isna() | (ann_date >= s_c),
            s_c,
        )

    # Fail-closed quarantine: drop any row with unparseable date OR missing announcement clock!
    n_unparseable = int(any_unparseable.sum())
    undated_mask = (~any_unparseable) & ann_date.isna()
    n_undated = int(undated_mask.sum())
    clock_ok = (~any_unparseable) & ann_date.notna()

    work = df.loc[clock_ok].copy()
    ann_ok = ann_date.loc[clock_ok].astype(str).to_list()
    # Conservative T+1 XSHG session open (09:30 CST = 01:30 UTC) availability clock (CN-01)
    av_dates = [_next_xshg_session_iso(d) for d in ann_ok]
    av_ts = np.array(
        [_iso_utc_to_ns(d, hour=1, minute=30) for d in av_dates],
        dtype=np.int64,
    )
    work["announcement_date"] = pd.Series(ann_ok, index=work.index, dtype="string")
    work["avail_date"] = pd.Series(av_dates, index=work.index, dtype="string")
    work["avail_ts_ns"] = av_ts
    work["disclosure_edition"] = f"em_{table_kind}_v2"

    if len(work) == 0 or mode == "unfiltered":
        return work.reset_index(drop=True), 0, n_undated, n_unparseable

    if mode == "modeA_pre2024":
        seal_ts_ns = _iso_utc_to_ns(seal_date)
        keep = pd.Series(
            work["avail_ts_ns"].to_numpy(dtype=np.int64) < seal_ts_ns,
            index=work.index,
        )
        keep &= work["announcement_date"] < seal_date
        keep &= work["avail_date"] < seal_date
        for col in date_cols:
            iso = parsed_map[col].loc[work.index]
            keep &= iso.isna() | (iso < seal_date)
        sealed = work.loc[keep].reset_index(drop=True)
        return sealed, int(len(work) - len(sealed)), n_undated, n_unparseable

    # Mode B: rows where announcement/availability or event date >= seal_date
    seal_ts_ns = _iso_utc_to_ns(seal_date)
    has_post = pd.Series(
        work["avail_ts_ns"].to_numpy(dtype=np.int64) >= seal_ts_ns, index=work.index
    )
    has_post |= work["announcement_date"] >= seal_date
    for col in date_cols:
        iso = parsed_map[col].loc[work.index]
        has_post |= iso.notna() & (iso >= seal_date)
    sealed = work.loc[has_post].reset_index(drop=True)
    return sealed, int(len(work) - len(sealed)), n_undated, n_unparseable


TABLE_SECURITY_KEY_COLUMNS: dict[str, tuple[str, ...]] = {
    "dividends": ("SECURITY_CODE", "SECUCODE"),
    "buybacks": ("SECUCODE", "SECURITY_CODE", "COMPANYCODE", "DIM_SCODE"),
    "buybacks_outcome": ("SECUCODE", "SECURITY_CODE", "COMPANYCODE", "DIM_SCODE"),
    "share_capital": ("SECUCODE", "SECURITY_CODE"),
}


def _enforce_security_identifier_columns(df: pd.DataFrame, table_kind: str) -> pd.DataFrame:
    """6A-P1-1: Fail closed if a non-empty Eastmoney table has no surviving security key column,
    and drop rows where all surviving security identifiers are null/blank.
    """
    req_keys = TABLE_SECURITY_KEY_COLUMNS[table_kind]
    sec_keys = [c for c in req_keys if c in df.columns]
    if len(df) > 0 and not sec_keys:
        raise EastmoneyLeakageError(
            f"Eastmoney {table_kind!r} table lost all security identifier columns "
            f"after allowlist projection (expected at least one of {req_keys}) (6A-P1-1)."
        )
    if len(df) > 0 and sec_keys:
        # 8A-P2-6: Reject literal null-like sentinel strings ("None", "nan", "NaT", "null", "na")
        # in addition to real NaN/None and empty strings!
        _null_tokens = {"", "none", "nan", "nat", "null", "na", "n/a"}
        has_any_id = pd.Series(False, index=df.index, dtype=bool)
        for sk in sec_keys:
            s_id = df[sk]
            s_norm = s_id.astype(str).str.strip().str.lower()
            has_any_id |= s_id.notna() & (~s_norm.isin(_null_tokens))
        return df.loc[has_any_id].copy()
    return df


def sanitize_eastmoney_dataframe(
    df: pd.DataFrame,
    table_kind: str,
    *,
    mode: str = "modeA_pre2024",
    seal_date: str = SEAL_DATE_ISO,
    strict_allowlist: bool = True,
    raise_on_missing_clock: bool = False,
) -> tuple[pd.DataFrame, EastmoneyValidationReport]:
    """Strip all lookahead/mutable/non-allowlisted columns, validate clocks, and seal mode."""
    col_report = validate_columns(df.columns, table_kind, strict_allowlist=strict_allowlist)
    clean_df = df.loc[:, list(col_report.kept_columns)].copy()
    assert_no_lookahead_columns(
        clean_df.columns,
        table_kind=col_report.table_kind if strict_allowlist else None,
    )
    clean_df = _enforce_security_identifier_columns(clean_df, col_report.table_kind)

    sealed_df, n_dropped, n_undated, n_unparseable = _apply_clock_validation_and_mode_seal(
        clean_df,
        col_report.table_kind,
        mode=mode,
        seal_date=seal_date,
        raise_on_missing_clock=raise_on_missing_clock,
    )
    assert_no_lookahead_columns(
        sealed_df.columns,
        table_kind=col_report.table_kind if strict_allowlist else None,
    )

    if mode == "modeA_pre2024" and len(sealed_df) > 0:
        seal_ts_ns = int(dt.datetime.fromisoformat(f"{seal_date}T00:00:00+00:00").timestamp() * 1e9)
        if int(sealed_df["avail_ts_ns"].max()) >= seal_ts_ns:
            raise EastmoneyLeakageError("Mode A seal violation after filter on avail_ts_ns")
        for col in (*TABLE_DATE_COLUMNS[col_report.table_kind], "announcement_date", "avail_date"):
            if col in sealed_df.columns:
                iso, bad = _parse_iso_date_strict(sealed_df[col])
                if bool(bad.any()):
                    raise EastmoneyLeakageError(
                        f"Unparseable date survived sanitization in col {col!r}"
                    )
                iso_nn = iso.dropna()
                if len(iso_nn) > 0 and str(iso_nn.max()) >= seal_date:
                    raise EastmoneyLeakageError(
                        f"Mode A seal violation after filter in col {col!r}: max={iso_nn.max()}"
                    )

    full_report = EastmoneyValidationReport(
        table_kind=col_report.table_kind,
        input_columns=col_report.input_columns,
        kept_columns=tuple(str(c) for c in sealed_df.columns),
        stripped_denylisted=col_report.stripped_denylisted,
        stripped_non_allowlisted=col_report.stripped_non_allowlisted,
        denylist_reasons=col_report.denylist_reasons,
        rows_input=int(len(df)),
        rows_output=int(len(sealed_df)),
        rows_dropped_by_seal=n_dropped,
        rows_quarantined_undated=n_undated,
        rows_quarantined_unparseable=n_unparseable,
        mode=mode,
        seal_date=seal_date,
        schema_version=col_report.schema_version,
    )
    return sealed_df, full_report


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sanitize_eastmoney_parquet(
    src_path: Path | str,
    dst_path: Path | str,
    table_kind: str,
    *,
    mode: str = "modeA_pre2024",
    seal_date: str = SEAL_DATE_ISO,
    strict_allowlist: bool = True,
    raise_on_missing_clock: bool = True,
) -> dict[str, Any]:
    """Read a raw Eastmoney parquet read-only, strip leakage/mutable columns, and write cleanly."""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source Eastmoney parquet not found: {src}")

    schema_cols = pq.read_schema(src).names
    col_report = validate_columns(schema_cols, table_kind, strict_allowlist=strict_allowlist)
    raw_df = pq.read_table(src, columns=list(col_report.kept_columns)).to_pandas()
    # 6A-P1-1: Enforce identical surviving security identifier check on the Parquet path too!
    clean_df = _enforce_security_identifier_columns(raw_df, col_report.table_kind)

    sealed_df, n_dropped, n_undated, n_unparseable = _apply_clock_validation_and_mode_seal(
        clean_df,
        col_report.table_kind,
        mode=mode,
        seal_date=seal_date,
        raise_on_missing_clock=raise_on_missing_clock,
    )
    assert_no_lookahead_columns(
        sealed_df.columns,
        table_kind=col_report.table_kind if strict_allowlist else None,
    )

    if dst.is_symlink():
        raise PermissionError(f"Refusing to overwrite symlink destination: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        pa_tbl = pa.Table.from_pandas(sealed_df, preserve_index=False)
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            pq.write_table(pa_tbl, fh, compression="zstd")
            fh.flush()
            os.fsync(fh.fileno())
        # Re-verify written parquet schema, size, and SHA-256 on tmp BEFORE atomic replace!
        written_cols = pq.read_schema(tmp).names
        assert_no_lookahead_columns(
            written_cols,
            table_kind=col_report.table_kind if strict_allowlist else None,
        )
        size_bytes = int(tmp.stat().st_size)
        sha256_hex = _sha256_file(tmp)
        if dst.is_symlink():
            raise PermissionError(f"Refusing to overwrite symlink destination: {dst}")
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(dst.parent)

    full_report = EastmoneyValidationReport(
        table_kind=col_report.table_kind,
        input_columns=col_report.input_columns,
        kept_columns=tuple(str(c) for c in sealed_df.columns),
        stripped_denylisted=col_report.stripped_denylisted,
        stripped_non_allowlisted=col_report.stripped_non_allowlisted,
        denylist_reasons=col_report.denylist_reasons,
        rows_input=int(len(raw_df)),
        rows_output=int(len(sealed_df)),
        rows_dropped_by_seal=n_dropped,
        rows_quarantined_undated=n_undated,
        rows_quarantined_unparseable=n_unparseable,
        mode=mode,
        seal_date=seal_date,
        schema_version=col_report.schema_version,
    )
    out = full_report.to_dict()
    out["src_path"] = str(src)
    out["dst_path"] = str(dst)
    out["size_bytes"] = size_bytes
    out["sha256"] = sha256_hex
    return out


__all__ = [
    "BUYBACKS_ALLOWLIST",
    "BUYBACKS_OUTCOME_ALLOWLIST",
    "CANONICAL_CLOCK_COLUMNS",
    "DENYLIST_REGEXES",
    "DIVIDENDS_ALLOWLIST",
    "EastmoneyLeakageError",
    "EastmoneyValidationReport",
    "MUTABLE_OUTCOME_COLUMNS",
    "SEAL_DATE_ISO",
    "SEAL_TS_NS",
    "SHARE_CAPITAL_ALLOWLIST",
    "TABLE_ALLOWLISTS",
    "TABLE_ANNOUNCEMENT_CLOCK_PRIORITY",
    "TABLE_DATE_COLUMNS",
    "assert_no_lookahead_columns",
    "match_denylist_reason",
    "sanitize_eastmoney_dataframe",
    "sanitize_eastmoney_parquet",
    "validate_columns",
]
