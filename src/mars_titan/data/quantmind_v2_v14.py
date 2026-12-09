"""Expanded sparse CSR QuantMind v2 causal news & disclosures block (Dataset V14).

Schema: CSR ``v14_csr_block_1`` with ``24`` observed-only FP32 channels and ``mask_shape=(1,)``
(storing ONLY ``(session, asset)`` cells with an event or active 21-session decaying state!).

Hard invariants (fail-closed):
  * **FAIL-CLOSED POST-2024 BLOCKLIST (TRAP #1 from ``#946``):** Rejects ANY file path
    matching ``jevm_cls_jinshi_all``, ``finrpt_cn``, ``holdout_2024``, ``financial_news_2024``,
    or any post-2023 year file (``>= 2024``), AND drops/rejects ANY row stamped
    ``>= 2024-01-01`` (UTC OR exchange-local midnight, whichever comes first!).
  * **Exact Exchange-Timezone Market-Close Cutoff (EXACT ``0.0`` future leakage!):**
      - US (``America/New_York``): timestamped events strictly ``< 16:00 ET`` (or ``< 13:00 ET``
        on early closes) map to session ``d``; events ``>= 16:00 ET`` (or weekend/holiday) shift
        strictly to the next trading session ``d + 1``.
      - CN (``Asia/Shanghai``): timestamped events strictly ``< 15:00 CST`` map to session ``d``;
        events ``>= 15:00 CST`` (or weekend/holiday) shift strictly to the next trading session
        ``d + 1``.
      - Date-only events (no time-of-day) conservatively shift strictly to the next session
        ``> date`` so afternoon/after-hours releases never leak into ``date``.
  * **FinMultiTime Hygiene Traps Fixed:**
      - US FinMultiTime: **HEADLINE (``title``) ONLY — NEVER reads article ``body``/``Article``**
        (completely bypasses the ``A..AFG`` body-misalignment defect!).
      - CN FinMultiTime: falls back cleanly from empty / ``NaN`` / ``"nan"`` titles to
        ``summary[:200]`` with exact ``Asia/Shanghai`` timestamps.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import zipfile
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow.parquet as pq

from mars_titan.data import quantmind_knowledge_enrichment_v11 as qm
from mars_titan.data.crypto_context_v13 import (
    SealViolationError,
    assert_pre2024_days,
    refuse_sealed_path,
)
from mars_titan.data.csr_block_v14 import write_csr_feature_block
from mars_titan.data.multires_10tf_vectorized_v13 import US_EARLY_CLOSE_DATES
from mars_titan.data.quantmind_block_v13 import CN_RATING_SENTIMENT, seal_cutoff_us

__all__ = [
    "BLOCK_NAME",
    "BLOCKLISTED_PATH_TOKENS",
    "QUANTMIND_V2_FEATURE_NAMES",
    "QUANTMIND_V2_NUM_FEATURES",
    "NewsEventV2",
    "QuantMindV2CSR",
    "assert_path_allowed",
    "assign_causal_session_index",
    "compute_quantmind_v2_csr",
    "load_all_market_events_v2",
    "load_cn_finmultitime_events",
    "load_us_finmultitime_headline_only",
    "normalize_cn_ticker",
    "resolve_cn_finmultitime_headline",
    "score_bilingual_financial_sentiment",
    "write_quantmind_v2_csr",
]

BLOCK_NAME: str = "quantmind_v2"
US_PER_DAY: int = 86_400_000_000
EPOCH_UTC: dt.datetime = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)

MARKET_TZ: dict[str, ZoneInfo] = {
    "US": ZoneInfo("America/New_York"),
    "CN": ZoneInfo("Asia/Shanghai"),
}
MARKET_CLOSE_HOUR: dict[str, int] = {"US": 16, "CN": 15}
_US_EARLY_CLOSE_DATE_SET: frozenset[dt.date] = frozenset(
    dt.date.fromisoformat(d) for d in US_EARLY_CLOSE_DATES
)

# TRAP #1 hard-coded fail-closed blocklist: 100% post-2024 or sealed holdout files
BLOCKLISTED_PATH_TOKENS: tuple[str, ...] = (
    "jevm_cls_jinshi_all",
    "finrpt_cn",
    "holdout_2024",
    "financial_news_2024",
)

# Forbidden leakage columns on earnings-call datasets
_EARNINGS_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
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
)

QUANTMIND_V2_FEATURE_NAMES: tuple[str, ...] = (
    # Channels 0..13: preserved v13 QuantMind core 14
    *qm.ENRICHMENT_FEATURE_NAMES,
    # Channels 14..23: v14 expanded rate, novelty, dispersion, filings, macro, multi-horizon decay
    "qm_event_rate_log1p",
    "qm_headline_novelty",
    "qm_sentiment_dispersion",
    "qm_filing_8k_disclosure_intensity",
    "qm_macro_policy_event_intensity",
    "qm_decay_sentiment_1d",
    "qm_decay_sentiment_5d",
    "qm_decay_sentiment_21d",
    "qm_decay_attention_5d",
    "qm_decay_attention_21d",
)
QUANTMIND_V2_NUM_FEATURES: int = len(QUANTMIND_V2_FEATURE_NAMES)
assert QUANTMIND_V2_NUM_FEATURES == 24

_FILING_SOURCES: frozenset[str] = frozenset(
    {
        "us_sec_8k",
        "us_earnings_call",
        "us_earnings_calls_v14",
        "cn_cninfo_disclosures",
        "cn_chfinann",
    }
)
_MACRO_SOURCES: frozenset[str] = frozenset(
    {
        "us_fomc",
        "us_gdelt",
        "us_wire_bloomberg_macro",
        "us_wire_reuters_macro",
        "cn_eastmoney_macro",
    }
)

# Extended bilingual EN + ZH financial sentiment lexicons (building on v11)
_EXTRA_POS_EN: frozenset[str] = frozenset(
    {
        "accretive",
        "beat",
        "beats",
        "boost",
        "boosted",
        "bullish",
        "buyback",
        "dividend",
        "exceed",
        "exceeded",
        "exceeds",
        "expand",
        "expansion",
        "gain",
        "gains",
        "growth",
        "higher",
        "improved",
        "momentum",
        "outperform",
        "outperforms",
        "profit",
        "profitable",
        "raised",
        "raises",
        "rally",
        "record",
        "resilient",
        "soar",
        "soars",
        "strong",
        "surge",
        "surged",
        "surges",
        "upgrade",
        "upgraded",
        "upside",
    }
)
_EXTRA_NEG_EN: frozenset[str] = frozenset(
    {
        "bankrupt",
        "bankruptcy",
        "bearish",
        "crash",
        "crisis",
        "cut",
        "decline",
        "declines",
        "default",
        "delist",
        "delisting",
        "dilution",
        "downgrade",
        "downgraded",
        "drop",
        "drops",
        "fine",
        "fraud",
        "impairment",
        "investigation",
        "lawsuit",
        "layoff",
        "layoffs",
        "loss",
        "losses",
        "miss",
        "missed",
        "misses",
        "penalty",
        "plunge",
        "plunges",
        "probe",
        "recall",
        "restate",
        "restatement",
        "sanction",
        "sanctions",
        "shortage",
        "slash",
        "slashed",
        "slump",
        "subpoena",
        "sued",
        "tariff",
        "tumble",
        "underperform",
        "warning",
        "warns",
        "weak",
        "weakness",
    }
)
_EXTRA_POS_ZH: tuple[str, ...] = (
    "超预期",
    "预增",
    "扭亏",
    "增长",
    "盈利",
    "利好",
    "回购",
    "分红",
    "获批",
    "上调",
    "买入",
    "增持",
    "推荐",
    "中标",
    "签约",
    "扩张",
    "景气",
    "降准",
    "降息",
    "刺激",
    "突破",
    "新高",
    "领涨",
)
_EXTRA_NEG_ZH: tuple[str, ...] = (
    "预亏",
    "亏损",
    "下滑",
    "暴跌",
    "立案",
    "处罚",
    "违约",
    "风险",
    "退市",
    "诉讼",
    "警示",
    "利空",
    "减持",
    "下调",
    "制裁",
    "关税",
    "破产",
    "冲突",
    "停产",
    "减值",
    "问询函",
    "监管函",
    "违规",
    "跌停",
    "质疑",
)

_EN_TOK_RE = re.compile(r"[a-z0-9]{2,}")
_ZH_BIGRAM_RE = re.compile(r"[\u4e00-\u9fff]{2,}")
_BLOOMBERG_TICKER_RE = re.compile(r"\(([A-Z]{1,5})\s+US\)")
_REUTERS_TICKER_RE = re.compile(r"\(\s*([A-Z]{1,5})\.(?:N|O|A)\s*\)")

# SEC 8-K item codes -> taxonomy & sentiment hints
_SEC8K_ITEM_TEXT: dict[str, tuple[str, float]] = {
    "2.02": ("earnings results operations financial condition", 0.0),
    "1.01": ("material definitive agreement merger contract", 0.2),
    "1.02": ("termination material agreement", -0.4),
    "1.03": ("bankruptcy receivership distress", -1.0),
    "2.01": ("acquisition disposition merger assets", 0.1),
    "2.04": ("triggering events default acceleration distress", -0.9),
    "2.05": ("restructuring layoff exit costs", -0.5),
    "2.06": ("material impairment loss", -0.8),
    "3.01": ("delisting notice regulatory non-compliance", -0.9),
    "4.01": ("changes certifying accountant auditor", -0.4),
    "4.02": ("non-reliance restatement financial statements regulatory", -0.95),
    "5.02": ("departure election directors officers management", -0.1),
    "7.01": ("regulation fd disclosure guidance", 0.0),
    "8.01": ("other events corporate update", 0.0),
}


@dataclass(frozen=True, slots=True)
class NewsEventV2:
    """One strictly sealed pre-2024 news/filing/macro event."""

    source: str
    key: str
    timestamp_us: int
    headline: str
    ticker: str | None = None
    sentiment_hint: float | None = None  # explicit [-1, +1] when source has rating/score
    has_exact_time: bool = True
    is_filing: bool = False
    is_macro: bool = False
    materiality: float = 1.0


@dataclass(frozen=True)
class QuantMindV2CSR:
    """Sparse CSR ``v14_csr_block_1`` output of ``compute_quantmind_v2_csr``."""

    indptr: np.ndarray  # int64 [T + 1]
    asset_ids: np.ndarray  # int32 [NNZ]
    features: np.ndarray  # float32 [NNZ, 24]
    mask: np.ndarray  # uint8 [NNZ, 1]
    stats: dict[str, Any]


# ---------------------------------------------------------------------------
# Fail-Closed Blocklist, Seal & Market-Close Cutoff Helpers
# ---------------------------------------------------------------------------


def assert_path_allowed(path: Path | str) -> Path:
    """Fail-closed guard rejecting TRAP #1 post-2024 files, holdout_2024, and >=2024 year files."""
    p = refuse_sealed_path(path)
    norm = str(p).lower().replace("\\", "/")
    for token in BLOCKLISTED_PATH_TOKENS:
        if token in norm:
            raise SealViolationError(
                f"FAIL-CLOSED BLOCKLIST: refusing to read post-2024/sealed path matching "
                f"{token!r}: {p}"
            )
    if p.stem.isdigit() and len(p.stem) == 4 and int(p.stem) >= 2024:
        raise SealViolationError(f"FAIL-CLOSED SEAL: refusing post-2023 year file: {p}")
    return p


def _normalize_market(market: str) -> str:
    mkt = str(market).strip().upper()
    if mkt not in MARKET_TZ:
        raise ValueError(f"unsupported market {market!r}; expected 'US' or 'CN'")
    return mkt


def normalize_cn_ticker(raw_code: str, panel_lookup: Mapping[str, str] | None = None) -> str | None:
    """Normalize CN A-share code (``000001``, ``sh.600000``, ``000001.SZ``) to canonical form."""
    s = str(raw_code or "").strip().upper()
    if not s:
        return None
    if panel_lookup is not None and s in panel_lookup:
        return panel_lookup[s]
    # Handle sh.600000 / sz.000001 / SH600000 / SZ000001
    m = re.match(r"^(SH|SZ|BJ)[._-]?(\d{6})$", s)
    if m:
        cand = f"{m.group(2)}.{m.group(1)}"
        return panel_lookup.get(cand, cand) if panel_lookup is not None else cand
    m2 = re.match(r"^(\d{6})(?:\.(SH|SZ|BJ|SS))?$", s)
    if m2:
        code = m2.group(1)
        exch = m2.group(2)
        if exch == "SS":
            exch = "SH"
        if not exch:
            if code.startswith(("6", "9")):
                exch = "SH"
            elif code.startswith(("0", "2", "3")):
                exch = "SZ"
            elif code.startswith(("4", "8")):
                exch = "BJ"
            else:
                return None
        cand = f"{code}.{exch}"
        if panel_lookup is not None:
            return panel_lookup.get(cand) or panel_lookup.get(code)
        return cand
    return None


def resolve_cn_finmultitime_headline(title: Any, summary: Any, max_chars: int = 200) -> str:
    """Return clean CN FinMultiTime headline, falling back to ``summary[:200]`` on empty/``nan``."""
    t_str = ""
    if title is not None and not (isinstance(title, float) and math.isnan(title)):
        cand = str(title).strip()
        if cand and cand.lower() not in ("nan", "none", "null", "nat"):
            t_str = cand
    if t_str:
        return t_str
    if summary is not None and not (isinstance(summary, float) and math.isnan(summary)):
        s_str = str(summary).strip()
        if s_str and s_str.lower() not in ("nan", "none", "null", "nat"):
            return s_str[: int(max_chars)].strip()
    return ""


def assign_causal_session_index(
    timestamp_us: int,
    *,
    has_exact_time: bool,
    market: str,
    session_epochs: np.ndarray,
    respect_us_early_close: bool = True,
) -> int:
    """Map a UTC microsecond stamp strictly causally to a session index in ``session_epochs``.

    * **Timestamped events (``has_exact_time=True``):**
      - US: ``< 16:00 ET`` (or ``< 13:00 ET`` on NYSE early closes) on date ``d`` -> earliest
        session ``>= d`` (session ``d`` if ``d`` is a trading day); ``>= 16:00 ET`` (or Sat/Sun)
        -> earliest session strictly ``> d`` (next trading session ``d + 1``).
      - CN: ``< 15:00 CST`` on date ``d`` -> earliest session ``>= d``; ``>= 15:00 CST`` (or
        Sat/Sun) -> earliest session strictly ``> d`` (next trading session ``d + 1``).
    * **Date-only events (``has_exact_time=False``):**
      - Conservatively treated as post-close on date ``d`` -> earliest session strictly ``> d``
        so afternoon/after-hours releases never leak into session ``d``.

    Returns ``-1`` if the mapped session lies outside ``session_epochs`` (before start/after end).
    """
    mkt = _normalize_market(market)
    cutoff = seal_cutoff_us(mkt)
    if int(timestamp_us) >= cutoff:
        raise SealViolationError(
            f"2024 seal violation: timestamp_us={timestamp_us} >= cutoff={cutoff} ({mkt})"
        )
    ts_utc = EPOCH_UTC + dt.timedelta(microseconds=int(timestamp_us))
    local = ts_utc.astimezone(MARKET_TZ[mkt])
    local_date = local.date()

    if not has_exact_time:
        # P0-2: date-only event on date d becomes observable strictly AFTER d (session > d).
        # Anchor UTC-midnight strings in UTC date (avoiding UTC->ET -1d shift!),
        # while local-midnight stamps (CNINFO 00:00:00 CST == 16:00:00 UTC) use local date.
        if ts_utc.hour == 0 and ts_utc.minute == 0 and ts_utc.second == 0:
            src_date = ts_utc.date()
        else:
            src_date = local_date
        day_int = (src_date - _EPOCH_DATE).days
        pos = int(np.searchsorted(session_epochs, day_int, side="right"))
    elif local_date.weekday() >= 5:
        day_int = (local_date - _EPOCH_DATE).days
        pos = int(np.searchsorted(session_epochs, day_int, side="right"))
    else:
        day_int = (local_date - _EPOCH_DATE).days
        close_hr = MARKET_CLOSE_HOUR[mkt]
        if mkt == "US" and respect_us_early_close and local_date in _US_EARLY_CLOSE_DATE_SET:
            close_hr = 13
        if local.hour < close_hr:
            pos = int(np.searchsorted(session_epochs, day_int, side="left"))
        else:
            pos = int(np.searchsorted(session_epochs, day_int, side="right"))

    if pos < 0 or pos >= int(session_epochs.size):
        return -1
    return pos


def score_bilingual_financial_sentiment(text: str) -> float:
    """Deterministic EN + ZH financial sentiment polarity in ``[-1.0, +1.0]``."""
    if not text:
        return 0.0
    lower = text.lower()
    words = _EN_TOK_RE.findall(lower)
    pos_en = sum(1 for w in words if w in _EXTRA_POS_EN)
    neg_en = sum(1 for w in words if w in _EXTRA_NEG_EN)
    if "rate cut" in lower:
        # "rate cut" is monetary easing (positive) rather than earnings/guidance cut
        pos_en += 1
        neg_en = max(0, neg_en - 1)
    pos_zh = sum(1 for tok in _EXTRA_POS_ZH if tok in text)
    neg_zh = sum(1 for tok in _EXTRA_NEG_ZH if tok in text)
    pos = pos_en + pos_zh
    neg = neg_en + neg_zh
    tot = pos + neg
    return float((pos - neg) / tot) if tot > 0 else 0.0


def _headline_tokens(text: str) -> set[str]:
    """Extract normalized EN words + ZH 2-char shingles for causal headline novelty."""
    toks: set[str] = set(_EN_TOK_RE.findall(text.lower()))
    for seg in _ZH_BIGRAM_RE.findall(text):
        for i in range(len(seg) - 1):
            toks.add(seg[i : i + 2])
    return toks


def _parse_iso_to_us(
    raw: Any,
    *,
    default_tz: dt.tzinfo = dt.UTC,
) -> tuple[int, bool] | None:
    """Parse string/datetime/Timestamp into ``(timestamp_us_utc, has_exact_time)``."""
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    if isinstance(raw, dt.datetime):
        d = raw
        if d.tzinfo is None:
            d = d.replace(tzinfo=default_tz)
        d_utc = d.astimezone(dt.UTC)
        has_time = not (d.hour == 0 and d.minute == 0 and d.second == 0)
        ts_us = (d_utc - EPOCH_UTC) // dt.timedelta(microseconds=1)
        return int(ts_us), has_time
    if isinstance(raw, dt.date):
        d_utc = dt.datetime(raw.year, raw.month, raw.day, tzinfo=default_tz).astimezone(dt.UTC)
        ts_us = (d_utc - EPOCH_UTC) // dt.timedelta(microseconds=1)
        return int(ts_us), False
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "none", "null", "nat"):
        return None
    # Fast ISO parser: YYYY-MM-DD or YYYY-MM-DD[T ]HH:MM:SS[...][Z|+HH:MM]
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        try:
            d0 = dt.date.fromisoformat(s)
        except ValueError:
            return None
        d_utc = dt.datetime(d0.year, d0.month, d0.day, tzinfo=default_tz).astimezone(dt.UTC)
        return int((d_utc - EPOCH_UTC) // dt.timedelta(microseconds=1)), False
    s_norm = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        d = dt.datetime.fromisoformat(s_norm)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=default_tz)
    has_time = not (d.hour == 0 and d.minute == 0 and d.second == 0)
    d_utc = d.astimezone(dt.UTC)
    ts_us = (d_utc - EPOCH_UTC) // dt.timedelta(microseconds=1)
    return int(ts_us), has_time


# ---------------------------------------------------------------------------
# Multi-Source Readers (ALL fail-closed on blocklist + strict < 2024 seal)
# ---------------------------------------------------------------------------


def load_us_finmultitime_headline_only(
    source_path: Path | str,
    *,
    tickers: Sequence[str] | None = None,
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    """Ingest FinMultiTime US **HEADLINE (``title``) ONLY — NEVER article body!**

    Supports either ``derived/us_news_index.parquet`` or ``raw/text/sp500_news.zip`` (or a single
    JSONL/parquet file in unit tests). Strictly ignores ``Article``/``body``/``content`` fields
    to eliminate the ``A..AFG`` body-misalignment trap, and drops any row ``>= 2024-01-01``.
    """
    p = assert_path_allowed(source_path)
    cutoff = seal_cutoff_us("US")
    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None
    events: list[NewsEventV2] = []
    n_post2024_dropped = 0
    n_empty = 0

    if p.suffix == ".parquet":
        schema_names = set(pq.read_schema(p).names)
        # Strictly NEVER read any body/article/content column!
        read_cols = [
            c for c in ("ticker", "symbol_ok", "date", "title", "url_hash") if c in schema_names
        ]
        tbl = pq.read_table(p, columns=read_cols)
        tks = tbl["ticker"].to_pylist()
        dates = tbl["date"].to_pylist()
        titles = tbl["title"].to_pylist()
        sym_ok = tbl["symbol_ok"].to_pylist() if "symbol_ok" in schema_names else [True] * len(tks)
        uhash = tbl["url_hash"].to_pylist() if "url_hash" in schema_names else list(range(len(tks)))
        for tk, ok, d_raw, ti, uh in zip(tks, sym_ok, dates, titles, uhash, strict=True):
            if not ok:
                continue
            tk_u = str(tk or "").strip().upper()
            if not tk_u or (wanted is not None and tk_u not in wanted):
                continue
            parsed = _parse_iso_to_us(d_raw, default_tz=dt.UTC)
            if parsed is None:
                continue
            ts_us, has_time = parsed
            if ts_us >= cutoff:
                n_post2024_dropped += 1
                continue
            hl = str(ti or "").strip()
            if not hl or hl.lower() in ("nan", "none"):
                n_empty += 1
                continue
            events.append(
                NewsEventV2(
                    source="us_finmultitime_hl",
                    key=f"{tk_u}|{ts_us}|{uh}",
                    timestamp_us=ts_us,
                    headline=hl,
                    ticker=tk_u,
                    has_exact_time=has_time,
                )
            )
    elif p.suffix == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.endswith(".jsonl"):
                    continue
                tk_u = Path(member).stem.strip().upper()
                if not tk_u or (wanted is not None and tk_u not in wanted):
                    continue
                raw_text = zf.read(member).decode("utf-8", errors="replace")
                for line_i, line in enumerate(raw_text.splitlines()):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    # STRICTLY headline/title ONLY — explicitly NEVER read Article/body/content!
                    hl = str(
                        rec.get("title") or rec.get("Title") or rec.get("headline") or ""
                    ).strip()
                    if not hl or hl.lower() in ("nan", "none"):
                        n_empty += 1
                        continue
                    parsed = _parse_iso_to_us(
                        rec.get("Date") or rec.get("date") or rec.get("datetime"), default_tz=dt.UTC
                    )
                    if parsed is None:
                        continue
                    ts_us, has_time = parsed
                    if ts_us >= cutoff:
                        n_post2024_dropped += 1
                        continue
                    events.append(
                        NewsEventV2(
                            source="us_finmultitime_hl",
                            key=f"{tk_u}|{ts_us}|{line_i}",
                            timestamp_us=ts_us,
                            headline=hl,
                            ticker=tk_u,
                            has_exact_time=has_time,
                        )
                    )
    elif p.suffix == ".jsonl":
        tk_u = p.stem.strip().upper()
        for line_i, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            tk_row = str(rec.get("ticker") or rec.get("symbol") or tk_u).strip().upper()
            if not tk_row or (wanted is not None and tk_row not in wanted):
                continue
            hl = str(rec.get("title") or rec.get("Title") or rec.get("headline") or "").strip()
            if not hl or hl.lower() in ("nan", "none"):
                n_empty += 1
                continue
            parsed = _parse_iso_to_us(
                rec.get("Date") or rec.get("date") or rec.get("datetime"), default_tz=dt.UTC
            )
            if parsed is None:
                continue
            ts_us, has_time = parsed
            if ts_us >= cutoff:
                n_post2024_dropped += 1
                continue
            events.append(
                NewsEventV2(
                    source="us_finmultitime_hl",
                    key=f"{tk_row}|{ts_us}|{line_i}",
                    timestamp_us=ts_us,
                    headline=hl,
                    ticker=tk_row,
                    has_exact_time=has_time,
                )
            )
    else:
        raise ValueError(f"unsupported FinMultiTime US path: {p}")

    return events, {
        "path": str(p),
        "events": len(events),
        "dropped_post2024": n_post2024_dropped,
        "dropped_empty_title": n_empty,
        "headline_only": True,
    }


def load_cn_finmultitime_events(
    source_path: Path | str,
    *,
    tickers: Sequence[str] | None = None,
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    """Ingest FinMultiTime CN (``hs300news_summary.zip`` or JSONL) with ``summary[:200]`` fallback.

    Enforces exact ``Asia/Shanghai`` timestamps, strict ``< 2024-01-01 00:00:00 CST`` seal,
    and deduplication on ``(ticker, timestamp_us, headline)``.
    """
    p = assert_path_allowed(source_path)
    cutoff = seal_cutoff_us("CN")
    cn_tz = MARKET_TZ["CN"]
    panel_lookup = (
        {str(t).strip().upper(): str(t).strip().upper() for t in tickers}
        if tickers is not None
        else None
    )
    if panel_lookup is not None:
        for tk in list(panel_lookup):
            if "." in tk:
                panel_lookup.setdefault(tk.split(".")[0], tk)

    events: list[NewsEventV2] = []
    seen: set[tuple[str, int, str]] = set()
    n_post2024 = 0
    n_fallback_summary = 0
    n_dup = 0

    def _consume_jsonl(raw_ticker: str, lines: Iterable[str]) -> None:
        nonlocal n_post2024, n_fallback_summary, n_dup
        tk_norm = normalize_cn_ticker(raw_ticker, panel_lookup)
        if tk_norm is None:
            return
        if panel_lookup is not None and tk_norm not in panel_lookup.values():
            return
        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            parsed = _parse_iso_to_us(rec.get("datetime") or rec.get("date"), default_tz=cn_tz)
            if parsed is None:
                continue
            ts_us, has_time = parsed
            if ts_us >= cutoff:
                n_post2024 += 1
                continue
            raw_title = rec.get("title")
            has_title = (
                raw_title is not None
                and not (isinstance(raw_title, float) and math.isnan(raw_title))
                and str(raw_title).strip().lower() not in ("", "nan", "none", "null", "nat")
            )
            hl = resolve_cn_finmultitime_headline(raw_title, rec.get("summary"), max_chars=200)
            if not hl:
                continue
            dedup_key = (tk_norm, ts_us, hl)
            if dedup_key in seen:
                n_dup += 1
                continue
            seen.add(dedup_key)
            if not has_title:
                n_fallback_summary += 1
            events.append(
                NewsEventV2(
                    source="cn_finmultitime",
                    key=f"{tk_norm}|{ts_us}|{idx}",
                    timestamp_us=ts_us,
                    headline=hl,
                    ticker=tk_norm,
                    has_exact_time=has_time,
                )
            )

    if p.suffix == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or not member.endswith(".jsonl"):
                    continue
                base = Path(member).name
                # Filename looks like "000001.SZ_....jsonl"
                raw_tk = base.split("_", 1)[0]
                text = zf.read(member).decode("utf-8", errors="replace")
                _consume_jsonl(raw_tk, text.splitlines())
    elif p.suffix == ".jsonl":
        raw_tk = p.name.split("_", 1)[0].replace(".jsonl", "")
        _consume_jsonl(raw_tk, p.read_text(encoding="utf-8", errors="replace").splitlines())
    else:
        raise ValueError(f"unsupported FinMultiTime CN path: {p}")

    return events, {
        "path": str(p),
        "events": len(events),
        "fallback_summary_used": n_fallback_summary,
        "dropped_post2024": n_post2024,
        "dropped_duplicates": n_dup,
    }


def _load_parquet_generic_events(
    path: Path,
    *,
    market: str,
    source: str,
    ticker_col: str | None,
    ts_col: str,
    headline_col: str,
    tickers: Sequence[str] | None,
    default_tz: dt.tzinfo = dt.UTC,
    is_filing: bool = False,
    is_macro: bool = False,
    rating_col: str | None = None,
    extra_text_col: str | None = None,
    strict_fail_on_post2024: bool = False,
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    p = assert_path_allowed(path)
    mkt = _normalize_market(market)
    cutoff = seal_cutoff_us(mkt)
    schema_names = set(pq.read_schema(p).names)
    if "us_earnings_calls" in str(p):
        for col in schema_names:
            if any(bad in col.lower() for bad in _EARNINGS_FORBIDDEN_SUBSTRINGS):
                raise SealViolationError(f"forbidden leakage column {col!r} in {p}")
    cols = [ts_col, headline_col]
    if ticker_col and ticker_col in schema_names:
        cols.append(ticker_col)
    if rating_col and rating_col in schema_names:
        cols.append(rating_col)
    if extra_text_col and extra_text_col in schema_names:
        cols.append(extra_text_col)
    tbl = pq.read_table(p, columns=list(dict.fromkeys(c for c in cols if c in schema_names)))

    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None
    cn_lookup = {t: t for t in wanted} if (mkt == "CN" and wanted is not None) else None
    if cn_lookup is not None:
        for tk in list(cn_lookup):
            if "." in tk:
                cn_lookup.setdefault(tk.split(".")[0], tk)

    ts_vals = tbl[ts_col].to_pylist() if ts_col in tbl.column_names else []
    hl_vals = (
        tbl[headline_col].to_pylist() if headline_col in tbl.column_names else [""] * len(ts_vals)
    )
    tk_vals = (
        tbl[ticker_col].to_pylist()
        if (ticker_col and ticker_col in tbl.column_names)
        else [None] * len(ts_vals)
    )
    rt_vals = (
        tbl[rating_col].to_pylist()
        if (rating_col and rating_col in tbl.column_names)
        else [None] * len(ts_vals)
    )
    ex_vals = (
        tbl[extra_text_col].to_pylist()
        if (extra_text_col and extra_text_col in tbl.column_names)
        else [None] * len(ts_vals)
    )

    events: list[NewsEventV2] = []
    n_post = 0
    for idx, (ts_raw, hl_raw, tk_raw, rt_raw, ex_raw) in enumerate(
        zip(ts_vals, hl_vals, tk_vals, rt_vals, ex_vals, strict=True)
    ):
        # Handle epoch-ms integer timestamps (CNINFO announcement_time_ms: 83% 00:00:00 CST!)
        if isinstance(ts_raw, (int, np.integer)):
            ts_us = int(ts_raw) * 1000
            ts_dt = EPOCH_UTC + dt.timedelta(microseconds=ts_us)
            loc_dt = ts_dt.astimezone(default_tz)
            has_time = not (
                (loc_dt.hour == 0 and loc_dt.minute == 0 and loc_dt.second == 0)
                or (ts_dt.hour == 0 and ts_dt.minute == 0 and ts_dt.second == 0)
            )
        else:
            parsed = _parse_iso_to_us(ts_raw, default_tz=default_tz)
            if parsed is None:
                continue
            ts_us, has_time = parsed
        if ts_us >= cutoff:
            if strict_fail_on_post2024:
                raise SealViolationError(f"2024 seal violation in {p} row {idx}: ts_us={ts_us}")
            n_post += 1
            continue

        tk_final: str | None = None
        if not is_macro and tk_raw is not None:
            if mkt == "CN":
                tk_final = normalize_cn_ticker(str(tk_raw), cn_lookup)
                if tk_final is None or (wanted is not None and tk_final not in wanted):
                    continue
            else:
                tk_u = str(tk_raw).strip().upper()
                if not tk_u or (wanted is not None and tk_u not in wanted):
                    continue
                tk_final = tk_u
        elif not is_macro and ticker_col is not None:
            continue

        hl = str(hl_raw or "").strip()
        if ex_raw is not None and str(ex_raw).strip():
            hl = f"{hl} {str(ex_raw).strip()[:160]}".strip()
        if not hl:
            continue

        sent_hint: float | None = None
        if rt_raw is not None:
            r_label = str(rt_raw).strip()
            mapped = CN_RATING_SENTIMENT.get(r_label)
            if mapped == "positive":
                sent_hint = 0.75
            elif mapped == "negative":
                sent_hint = -0.75

        events.append(
            NewsEventV2(
                source=source,
                key=f"{source}|{tk_final or 'MKT'}|{ts_us}|{idx}",
                timestamp_us=ts_us,
                headline=hl,
                ticker=tk_final,
                sentiment_hint=sent_hint,
                has_exact_time=has_time,
                is_filing=is_filing,
                is_macro=is_macro,
            )
        )
    return events, {"path": str(p), "events": len(events), "dropped_post2024": n_post}


def _load_us_wires_bloomberg_reuters(
    wires_dir: Path,
    tickers: Sequence[str] | None,
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    """Ingest Bloomberg/Reuters 2006-2013 wires (explicit ticker tags + macro wire events)."""
    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None
    cutoff = seal_cutoff_us("US")
    events: list[NewsEventV2] = []
    info: dict[str, Any] = {}
    for fname, src, regex in (
        ("bloomberg_2006_2013.parquet", "us_wire_bloomberg", _BLOOMBERG_TICKER_RE),
        ("reuters_2006_2013.parquet", "us_wire_reuters", _REUTERS_TICKER_RE),
    ):
        p = wires_dir / fname
        if not p.is_file():
            continue
        assert_path_allowed(p)
        schema_names = set(pq.read_schema(p).names)
        read_cols = [
            c for c in ("Headline", "Summary", "Article", "timestamp_utc") if c in schema_names
        ]
        tbl = pq.read_table(p, columns=read_cols)
        ts_list = tbl["timestamp_utc"].to_pylist()
        hl_list = tbl["Headline"].to_pylist()
        sum_list = (
            tbl["Summary"].to_pylist() if "Summary" in schema_names else [None] * len(hl_list)
        )
        art_list = (
            tbl["Article"].to_pylist() if "Article" in schema_names else [None] * len(hl_list)
        )
        n_tk = 0
        n_mac = 0
        n_post = 0
        for i, (ts_raw, hl_raw, sm_raw, ar_raw) in enumerate(
            zip(ts_list, hl_list, sum_list, art_list, strict=True)
        ):
            parsed = _parse_iso_to_us(ts_raw, default_tz=dt.UTC)
            if parsed is None:
                continue
            ts_us, has_time = parsed
            if ts_us >= cutoff:
                n_post += 1
                continue
            hl = str(hl_raw or "").strip()
            if not hl:
                continue
            probe_txt = f"{hl} {str(sm_raw or '')[:400]} {str(ar_raw or '')[:400]}"
            matched = sorted({m for m in regex.findall(probe_txt) if wanted is None or m in wanted})
            if matched:
                for tk in matched[:5]:
                    events.append(
                        NewsEventV2(
                            source=src,
                            key=f"{src}|{tk}|{ts_us}|{i}",
                            timestamp_us=ts_us,
                            headline=hl,
                            ticker=tk,
                            has_exact_time=has_time,
                        )
                    )
                    n_tk += 1
            else:
                cats = qm.classify_quantmind_news_taxonomy(hl)
                if cats["macro_central_bank_shock"] > 0.0 or cats["regulatory_policy_shock"] > 0.0:
                    events.append(
                        NewsEventV2(
                            source=f"{src}_macro",
                            key=f"{src}_macro|{ts_us}|{i}",
                            timestamp_us=ts_us,
                            headline=hl,
                            ticker=None,
                            has_exact_time=has_time,
                            is_macro=True,
                        )
                    )
                    n_mac += 1
        info[src] = {"ticker_events": n_tk, "macro_events": n_mac, "dropped_post2024": n_post}
    return events, info


def _load_us_sec_8k(
    sec8k_dir: Path,
    edgar_dir: Path | None,
    tickers: Sequence[str] | None,
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    filings_p = sec8k_dir / "filings.parquet"
    if not filings_p.is_file():
        return [], {"skipped": "filings.parquet not found"}
    assert_path_allowed(filings_p)
    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None
    cutoff = seal_cutoff_us("US")

    # Build CIK -> ticker map from entity_map.parquet or edgar/cik_ticker_map.parquet
    cik_to_tk: dict[str, str] = {}
    emap_p = sec8k_dir / "entity_map.parquet"
    if emap_p.is_file():
        assert_path_allowed(emap_p)
        etbl = pq.read_table(emap_p)
        ecols = set(etbl.column_names)
        if {"cik", "ticker"} <= ecols:
            for c, t in zip(etbl["cik"].to_pylist(), etbl["ticker"].to_pylist(), strict=True):
                if c is not None and t:
                    tu = str(t).strip().upper()
                    if wanted is None or tu in wanted:
                        cik_to_tk[str(int(c)) if str(c).isdigit() else str(c).lstrip("0")] = tu
    if not cik_to_tk and edgar_dir is not None and (edgar_dir / "cik_ticker_map.parquet").is_file():
        cp = assert_path_allowed(edgar_dir / "cik_ticker_map.parquet")
        ctbl = pq.read_table(cp, columns=["cik", "tickers"])
        for c, ts in zip(ctbl["cik"].to_pylist(), ctbl["tickers"].to_pylist(), strict=True):
            if c is None or not ts:
                continue
            for cand in str(ts).split(","):
                tu = cand.strip().upper()
                if tu and (wanted is None or tu in wanted):
                    cik_to_tk[str(int(c))] = tu
                    break

    if not cik_to_tk:
        return [], {"skipped": "no CIK->ticker mapping available yet"}

    schema_names = set(pq.read_schema(filings_p).names)
    ts_col = "accepted_at" if "accepted_at" in schema_names else "knowledge_date"
    read_cols = [
        c for c in ("cik", "accession_no", ts_col, "items_raw", "form") if c in schema_names
    ]
    tbl = pq.read_table(filings_p, columns=read_cols)
    events: list[NewsEventV2] = []
    n_post = 0
    for idx, (c_raw, acc, ts_raw, items_raw) in enumerate(
        zip(
            tbl["cik"].to_pylist(),
            tbl["accession_no"].to_pylist()
            if "accession_no" in schema_names
            else range(tbl.num_rows),
            tbl[ts_col].to_pylist(),
            tbl["items_raw"].to_pylist() if "items_raw" in schema_names else [""] * tbl.num_rows,
            strict=True,
        )
    ):
        if c_raw is None:
            continue
        ck = str(int(c_raw)) if str(c_raw).isdigit() else str(c_raw).lstrip("0")
        tk = cik_to_tk.get(ck)
        if tk is None:
            continue
        parsed = _parse_iso_to_us(ts_raw, default_tz=dt.UTC)
        if parsed is None:
            continue
        ts_us, has_time = parsed
        if ts_us >= cutoff:
            n_post += 1
            continue
        it_s = str(items_raw or "")
        desc_parts: list[str] = ["sec 8-k filing"]
        sent_acc: list[float] = []
        for code, (desc, s_val) in _SEC8K_ITEM_TEXT.items():
            if code in it_s:
                desc_parts.append(desc)
                if s_val != 0.0:
                    sent_acc.append(s_val)
        hl = " ".join(desc_parts)
        s_hint = float(sum(sent_acc) / len(sent_acc)) if sent_acc else None
        events.append(
            NewsEventV2(
                source="us_sec_8k",
                key=f"8k|{tk}|{acc}|{idx}",
                timestamp_us=ts_us,
                headline=hl,
                ticker=tk,
                sentiment_hint=s_hint,
                has_exact_time=has_time,
                is_filing=True,
                materiality=1.25,
            )
        )
    return events, {
        "events": len(events),
        "dropped_post2024": n_post,
        "ciks_mapped": len(cik_to_tk),
    }


def load_all_market_events_v2(
    market: str,
    *,
    tickers: Sequence[str] | None = None,
    news_dataset_root: Path | str | None = None,
    lake_news_root: Path | str | None = None,
    finmultitime_root: Path | str | None = None,
    external_v14_root: Path | str | None = None,
    extra_paths: Sequence[Path | str] = (),
) -> tuple[list[NewsEventV2], dict[str, Any]]:
    """Gracefully ingest all present pre-2024 news/filing/macro sources for ``market`` (US/CN).

    Enforces ``assert_path_allowed`` fail-closed on EVERY file path before reading!
    """
    mkt = _normalize_market(market)
    for ep in extra_paths:
        assert_path_allowed(ep)

    events: list[NewsEventV2] = []
    stats: dict[str, Any] = {}

    if mkt == "US":
        # 1. Existing FNSPID + earnings transcripts
        if news_dataset_root is not None:
            ndir = Path(news_dataset_root) / "US" / "noticias_y_politica"
            fnspid_dir = ndir / "fnspid_news"
            if fnspid_dir.is_dir():
                fn_ev: list[NewsEventV2] = []
                for fp in sorted(fnspid_dir.glob("*.parquet")):
                    if fp.stem.isdigit() and int(fp.stem) >= 2024:
                        continue
                    evs, _ = _load_parquet_generic_events(
                        fp,
                        market="US",
                        source="us_fnspid",
                        ticker_col="ticker",
                        ts_col="timestamp_utc",
                        headline_col="title",
                        tickers=tickers,
                    )
                    fn_ev.extend(evs)
                events.extend(fn_ev)
                stats["us_fnspid"] = {"events": len(fn_ev)}
            ec_p = ndir / "earnings_transcripts" / "sp500_earnings_transcripts.parquet"
            if ec_p.is_file():
                evs, st = _load_parquet_generic_events(
                    ec_p,
                    market="US",
                    source="us_earnings_call",
                    ticker_col="ticker",
                    ts_col="timestamp_utc",
                    headline_col="company_name",
                    tickers=tickers,
                    is_filing=True,
                )
                events.extend(evs)
                stats["us_earnings_call"] = st

        # 2. Local Bloomberg & Reuters 2006-2013
        if lake_news_root is not None:
            wires = Path(lake_news_root) / "US" / "institutional_wires"
            if wires.is_dir():
                evs, st = _load_us_wires_bloomberg_reuters(wires, tickers)
                events.extend(evs)
                stats["us_wires_2006_2013"] = st

        # 3. FinMultiTime US (STRICTLY HEADLINE-ONLY!)
        if finmultitime_root is not None:
            fmt = Path(finmultitime_root)
            idx_p = fmt / "derived" / "us_news_index.parquet"
            zip_p = fmt / "raw" / "text" / "sp500_news.zip"
            src_p = idx_p if idx_p.is_file() else (zip_p if zip_p.is_file() else None)
            if src_p is not None:
                evs, st = load_us_finmultitime_headline_only(src_p, tickers=tickers)
                events.extend(evs)
                stats["us_finmultitime_hl"] = st

        # 4. External V14 US sources (graceful ingestion when present)
        if external_v14_root is not None:
            e14 = Path(external_v14_root)
            if (e14 / "us_sec_8k").is_dir():
                evs, st = _load_us_sec_8k(e14 / "us_sec_8k", e14 / "edgar_xbrl_carry", tickers)
                events.extend(evs)
                stats["us_sec_8k"] = st
            bz_p = e14 / "us_news_benzinga" / "us_news_benzinga_partner_dedup_2009_2023.parquet"
            if bz_p.is_file():
                evs, st = _load_parquet_generic_events(
                    bz_p,
                    market="US",
                    source="us_news_benzinga",
                    ticker_col="stock",
                    ts_col="published_at_utc",
                    headline_col="headline",
                    tickers=tickers,
                )
                events.extend(evs)
                stats["us_news_benzinga"] = st
            ep_p = e14 / "us_earnings_calls" / "episodes_pre2024.parquet"
            if ep_p.is_file():
                evs, st = _load_parquet_generic_events(
                    ep_p,
                    market="US",
                    source="us_earnings_calls_v14",
                    ticker_col="symbol",
                    ts_col="earnings_date",
                    headline_col="symbol",
                    extra_text_col="press_release_8k_body",
                    tickers=tickers,
                    is_filing=True,
                )
                events.extend(evs)
                stats["us_earnings_calls_v14"] = st
            fomc_dir = e14 / "us_fomc"
            if fomc_dir.is_dir():
                fomc_ev: list[NewsEventV2] = []
                for fp, tcol, hcol in (
                    (
                        fomc_dir / "vtasca_statements_minutes_pre2024.parquet",
                        "release_date",
                        "doc_type",
                    ),
                    (
                        fomc_dir / "ziplime_fomc_documents_pre2024.parquet",
                        "knowledge_at",
                        "title",
                    ),
                    (
                        fomc_dir / "github_fomc_statements_pre2024.parquet",
                        "statement_date",
                        "repo_path",
                    ),
                ):
                    if fp.is_file():
                        evs, _ = _load_parquet_generic_events(
                            fp,
                            market="US",
                            source="us_fomc",
                            ticker_col=None,
                            ts_col=tcol,
                            headline_col=hcol,
                            extra_text_col="text",
                            tickers=None,
                            is_macro=True,
                        )
                        fomc_ev.extend(evs)
                if fomc_ev:
                    events.extend(fomc_ev)
                    stats["us_fomc"] = {"events": len(fomc_ev)}
            gd_p = e14 / "us_gdelt_1979_2013" / "gdelt_daily_macro_1979_2013.parquet"
            if gd_p.is_file():
                assert_path_allowed(gd_p)
                gtbl = pq.read_table(
                    gd_p, columns=["date", "region_slice", "goldstein_mean", "conflict_share"]
                )
                gd_ev: list[NewsEventV2] = []
                cutoff = seal_cutoff_us("US")
                for i, (d_s, reg, gold, conf) in enumerate(
                    zip(
                        gtbl["date"].to_pylist(),
                        gtbl["region_slice"].to_pylist(),
                        gtbl["goldstein_mean"].to_pylist(),
                        gtbl["conflict_share"].to_pylist(),
                        strict=True,
                    )
                ):
                    if reg != "USA":
                        continue
                    parsed = _parse_iso_to_us(d_s, default_tz=dt.UTC)
                    if parsed is None or parsed[0] >= cutoff:
                        continue
                    s_hint = float(
                        np.clip(float(gold or 0.0) / 10.0 - float(conf or 0.0), -1.0, 1.0)
                    )
                    gd_ev.append(
                        NewsEventV2(
                            source="us_gdelt",
                            key=f"gdelt|{d_s}|{i}",
                            timestamp_us=parsed[0],
                            headline="macro geopolitical conflict economic activity",
                            ticker=None,
                            sentiment_hint=s_hint,
                            has_exact_time=False,
                            is_macro=True,
                        )
                    )
                events.extend(gd_ev)
                stats["us_gdelt"] = {"events": len(gd_ev)}
    else:
        # CN sources
        cn_tz = MARKET_TZ["CN"]
        if news_dataset_root is not None:
            br_p = (
                Path(news_dataset_root)
                / "CN"
                / "noticias_y_politica"
                / "cn_broker_research"
                / "eastmoney_broker_reports_810.parquet"
            )
            if br_p.is_file():
                evs, st = _load_parquet_generic_events(
                    br_p,
                    market="CN",
                    source="cn_broker_research",
                    ticker_col="ticker",
                    ts_col="timestamp_utc",
                    headline_col="title",
                    rating_col="rating",
                    tickers=tickers,
                )
                events.extend(evs)
                stats["cn_broker_research"] = st

        if finmultitime_root is not None:
            zip_cn = Path(finmultitime_root) / "raw" / "text" / "hs300news_summary.zip"
            if zip_cn.is_file():
                evs, st = load_cn_finmultitime_events(zip_cn, tickers=tickers)
                events.extend(evs)
                stats["cn_finmultitime"] = st

        if external_v14_root is not None:
            e14 = Path(external_v14_root)
            chf_p = e14 / "cn_news_chfinann_dojo" / "chfinann_2008_2018.parquet"
            if chf_p.is_file():
                evs, st = _load_parquet_generic_events(
                    chf_p,
                    market="CN",
                    source="cn_chfinann",
                    ticker_col="sec_code_extracted",
                    ts_col="doc_date_extracted",
                    headline_col="event_types",
                    extra_text_col="text",
                    tickers=tickers,
                    default_tz=cn_tz,
                    is_filing=True,
                )
                events.extend(evs)
                stats["cn_chfinann"] = st
            dojo_p = e14 / "cn_news_chfinann_dojo" / "dojo_stock_news_pre2024.parquet"
            if dojo_p.is_file():
                evs, st = _load_parquet_generic_events(
                    dojo_p,
                    market="CN",
                    source="cn_dojo",
                    ticker_col="symbol",
                    ts_col="publish_date_utc",
                    headline_col="title",
                    tickers=tickers,
                )
                events.extend(evs)
                stats["cn_dojo"] = st
            em_mac = e14 / "cn_eastmoney_reports" / "eastmoney_macro_reports_2017_2023.parquet"
            if em_mac.is_file():
                evs, st = _load_parquet_generic_events(
                    em_mac,
                    market="CN",
                    source="cn_eastmoney_macro",
                    ticker_col=None,
                    ts_col="publish_date",
                    headline_col="title",
                    rating_col="em_rating_name",
                    tickers=None,
                    default_tz=cn_tz,
                    is_macro=True,
                )
                events.extend(evs)
                stats["cn_eastmoney_macro"] = st
            cninfo_m = e14 / "cn_cninfo_disclosures" / "monthly"
            if cninfo_m.is_dir():
                ci_ev: list[NewsEventV2] = []
                for fp in sorted(cninfo_m.glob("cninfo_*.parquet")):
                    evs, _ = _load_parquet_generic_events(
                        fp,
                        market="CN",
                        source="cn_cninfo_disclosures",
                        ticker_col="sec_code",
                        ts_col="announcement_time_ms",
                        headline_col="announcement_title",
                        tickers=tickers,
                        default_tz=cn_tz,
                        is_filing=True,
                    )
                    ci_ev.extend(evs)
                if ci_ev:
                    events.extend(ci_ev)
                    stats["cn_cninfo_disclosures"] = {"events": len(ci_ev)}

    return events, stats


# ---------------------------------------------------------------------------
# Sparse Causal Feature Engine (24 channels, CSR observed-only!)
# ---------------------------------------------------------------------------


def compute_quantmind_v2_csr(
    events: Sequence[NewsEventV2],
    *,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    market: str,
    active_mask: np.ndarray | None = None,
    max_events_per_ticker_day: int | None = 100,
    decay_carry_sessions: int = 21,
    ewma_decay: float = 0.70,
    smooth_bound: float = 8.0,
    respect_us_early_close: bool = True,
    source_scoped_flood_quarantine: bool = False,
    max_fanout_tickers_per_headline: int = 5,
    emit_dual_mask: bool = False,
    use_asinh_compression: bool = False,
) -> QuantMindV2CSR:
    """Compute 24-channel causal ``quantmind_v2`` directly into sparse CSR (observed-only!).

    Never allocates a dense ``[T, N, 24]`` array. Stores ONLY ``(t, a)`` cells where an
    event occurred at ``t`` OR decaying state from a prior event within ``decay_carry_sessions``
    is active (and optionally ``active_mask[t, a]`` is True).
    """
    mkt = _normalize_market(market)
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    assert_pre2024_days(se, f"quantmind_v2 {mkt}")
    t_len = int(se.size)
    tick_list = [str(t).strip().upper() for t in tickers]
    n_assets = len(tick_list)
    tick_to_id = {tk: i for i, tk in enumerate(tick_list)}
    if active_mask is not None and active_mask.shape != (t_len, n_assets):
        raise ValueError(f"active_mask shape {active_mask.shape} != {(t_len, n_assets)}")

    # 1. Assign every event strictly causally to a session index & route firm vs macro
    macro_count = np.zeros(t_len, dtype=np.float64)
    macro_sent_num = np.zeros(t_len, dtype=np.float64)
    macro_sent_den = np.zeros(t_len, dtype=np.float64)
    # asset_id -> {session_idx: list[NewsEventV2]}
    by_asset: dict[int, dict[int, list[NewsEventV2]]] = {}

    n_mapped_asset = 0
    n_mapped_macro = 0
    n_out_of_range = 0
    n_flood_dropped = 0
    n_events_quarantined = 0
    n_primaries_preserved_in_flood = 0

    for ev in events:
        s_idx = assign_causal_session_index(
            ev.timestamp_us,
            has_exact_time=ev.has_exact_time,
            market=mkt,
            session_epochs=se,
            respect_us_early_close=respect_us_early_close,
        )
        if s_idx < 0:
            n_out_of_range += 1
            continue
        if ev.is_macro or ev.ticker is None:
            pol = (
                float(np.clip(ev.sentiment_hint, -1.0, 1.0))
                if ev.sentiment_hint is not None
                else score_bilingual_financial_sentiment(ev.headline)
            )
            macro_count[s_idx] += 1.0
            macro_sent_num[s_idx] += ev.materiality * pol
            macro_sent_den[s_idx] += ev.materiality
            n_mapped_macro += 1
            continue
        aid = tick_to_id.get(ev.ticker.strip().upper())
        if aid is None:
            n_out_of_range += 1
            continue
        by_asset.setdefault(aid, {}).setdefault(s_idx, []).append(ev)
        n_mapped_asset += 1

    # V15 surgical fix: Source-scoped fan-out & burst quarantine preserving protected primaries
    # (Benzinga, SEC 8-K, earnings, CNINFO, FOMC) instead of destructive `del sess_map[s_idx]`!
    if max_events_per_ticker_day is not None and int(max_events_per_ticker_day) > 0:
        cap = int(max_events_per_ticker_day)
        if source_scoped_flood_quarantine:
            from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
                PRIMARY_PROTECTED_SOURCES,
                normalize_headline,
            )

            # Group by session first, then filter strictly ONLINE / CAUSALLY in chronological
            # arrival order (7A-P1-6: adding a 6th later ticker NEVER retroactively reverses the
            # first 5 admitted copies of a headline!).
            by_session: dict[int, dict[int, list[NewsEventV2]]] = {}
            for aid, sess_map in by_asset.items():
                for s_idx, evs in sess_map.items():
                    by_session.setdefault(s_idx, {})[aid] = evs

            rebuilt: dict[int, dict[int, list[NewsEventV2]]] = {}
            for s_idx, asset_buckets in by_session.items():
                # 1. Preserve ALL protected primaries unconditionally (zero collateral loss!).
                prot_by_aid: dict[int, list[NewsEventV2]] = {}
                sec_stream: list[tuple[int, int, int, str, NewsEventV2]] = []
                seq_i = 0
                for aid, evs in asset_buckets.items():
                    over_cap = len(evs) > cap
                    for ev in evs:
                        src_l = ev.source.strip().lower()
                        is_prot = bool(
                            ev.is_filing
                            or src_l in PRIMARY_PROTECTED_SOURCES
                            or ev.source in _FILING_SOURCES
                        )
                        if is_prot:
                            prot_by_aid.setdefault(aid, []).append(ev)
                            if over_cap:
                                n_primaries_preserved_in_flood += 1
                        else:
                            sec_stream.append((int(ev.timestamp_us), aid, seq_i, src_l, ev))
                            seq_i += 1

                # 2. Online chronological pass over secondary events (NEVER retroactive!)
                sec_stream.sort(key=lambda item: (item[0], item[1], item[2]))
                hl_seen_aids: dict[str, set[int]] = {}
                seen_nh_by_aid_src: dict[tuple[int, str], set[str]] = {}
                raw_cnt_by_aid: dict[int, int] = {}
                kept_cnt_by_aid_src: dict[tuple[int, str], int] = {}
                sec_kept_by_aid: dict[int, list[NewsEventV2]] = {}
                for _ts, aid, _seq, src_l, ev in sec_stream:
                    raw_cnt_by_aid[aid] = raw_cnt_by_aid.get(aid, 0) + 1
                    nh = normalize_headline(ev.headline)
                    seen_aids = hl_seen_aids.setdefault(nh, set())
                    if aid not in seen_aids and len(seen_aids) >= max_fanout_tickers_per_headline:
                        n_events_quarantined += 1
                        continue
                    seen_aids.add(aid)

                    key_as = (aid, src_l)
                    seen_nh = seen_nh_by_aid_src.setdefault(key_as, set())
                    cur_cnt = kept_cnt_by_aid_src.get(key_as, 0)
                    if cur_cnt >= cap:
                        n_events_quarantined += 1
                        continue
                    if raw_cnt_by_aid[aid] > cap and nh in seen_nh:
                        n_events_quarantined += 1
                        continue
                    seen_nh.add(nh)
                    kept_cnt_by_aid_src[key_as] = cur_cnt + 1
                    sec_kept_by_aid.setdefault(aid, []).append(ev)

                for aid in asset_buckets:
                    combined = prot_by_aid.get(aid, []) + sec_kept_by_aid.get(aid, [])
                    if combined:
                        rebuilt.setdefault(aid, {})[s_idx] = combined
            by_asset = rebuilt
        else:
            for aid in list(by_asset):
                sess_map = by_asset[aid]
                for s_idx in list(sess_map):
                    if len(sess_map[s_idx]) > cap:
                        n_flood_dropped += len(sess_map[s_idx])
                        del sess_map[s_idx]
                if not sess_map:
                    del by_asset[aid]

    # 2. Compute 24 causal channels sparsely per asset (O(active_events) memory & time!)
    # Store rows grouped by session_idx -> list of (asset_id, feat_vec_24, is_event_day)
    rows_by_session: list[list[tuple[int, np.ndarray, int]]] = [[] for _ in range(t_len)]
    lam_1 = 0.5
    lam_5 = math.exp(-math.log(2.0) / 5.0)
    lam_21 = math.exp(-math.log(2.0) / 21.0)
    lim = float(smooth_bound)
    carry_max = max(0, int(decay_carry_sessions))

    def _smooth(x: float) -> float:
        if not math.isfinite(x):
            return 0.0
        if use_asinh_compression:
            return float(np.clip(math.asinh(x), -lim, lim))
        return float(lim * math.tanh(x / lim))

    n_cats = len(qm.QUANTMIND_EVENT_TAXONOMY)
    for aid in sorted(by_asset):
        sess_map = by_asset[aid]
        event_days = sorted(sess_map)
        if not event_days:
            continue

        # Causal per-asset state variables
        burst_ewma = 0.0
        sent_1d = 0.0
        sent_5d = 0.0
        sent_21d = 0.0
        att_5d = 0.0
        att_21d = 0.0
        # Trailing 21-session token history for causal headline novelty
        token_window: deque[tuple[int, set[str]]] = deque()
        token_counts: Counter[str] = Counter()

        # Walk only sessions within [first_event, min(t_len - 1, last_event + carry_max)]
        # jumping across inactive spans > carry_max in O(1)!
        idx_ptr = 0
        cur_t = event_days[0]
        last_event_t = -(10**9)

        while idx_ptr < len(event_days) or (cur_t - last_event_t <= carry_max and cur_t < t_len):
            if cur_t >= t_len:
                break
            # If t is beyond decay horizon and before next event, jump directly to next event.
            if cur_t - last_event_t > carry_max:
                if idx_ptr >= len(event_days):
                    break
                next_t = event_days[idx_ptr]
                gap = next_t - cur_t
                if gap > 0:
                    # Decay states cleanly across skipped quiet sessions
                    burst_ewma *= ewma_decay**gap
                    sent_1d *= lam_1**gap
                    sent_5d *= lam_5**gap
                    sent_21d *= lam_21**gap
                    att_5d *= lam_5**gap
                    att_21d *= lam_21**gap
                cur_t = next_t

            # Evict tokens older than 21 sessions strictly causally
            while token_window and cur_t - token_window[0][0] > 21:
                _, old_toks = token_window.popleft()
                for tk_w in old_toks:
                    token_counts[tk_w] -= 1
                    if token_counts[tk_w] <= 0:
                        del token_counts[tk_w]

            day_events: list[NewsEventV2] | None = None
            if idx_ptr < len(event_days) and event_days[idx_ptr] == cur_t:
                day_events = sess_map[cur_t]
                idx_ptr += 1
                last_event_t = cur_t

            vec = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=np.float32)
            if day_events:
                signed_sum = np.zeros(n_cats, dtype=np.float64)
                count_sum = np.zeros(n_cats, dtype=np.float64)
                pols: list[float] = []
                mat_sum = 0.0
                sent_num = 0.0
                filing_cnt = 0.0
                asset_macro_cnt = 0.0
                day_toks: set[str] = set()
                novel_hits = 0
                total_toks = 0

                for ev in day_events:
                    lex_pol = score_bilingual_financial_sentiment(ev.headline)
                    if ev.sentiment_hint is not None and math.isfinite(ev.sentiment_hint):
                        pol = 0.65 * float(np.clip(ev.sentiment_hint, -1.0, 1.0)) + 0.35 * lex_pol
                    else:
                        pol = lex_pol
                    pols.append(pol)
                    mw = float(ev.materiality)
                    sent_num += mw * pol
                    mat_sum += mw
                    cats = qm.classify_quantmind_news_taxonomy(ev.headline)
                    for c_i, cname in enumerate(qm.QUANTMIND_EVENT_TAXONOMY):
                        hit = cats[cname]
                        if hit > 0.0:
                            signed_sum[c_i] += hit * mw * pol
                            count_sum[c_i] += hit * mw
                    if ev.is_filing or ev.source in _FILING_SOURCES:
                        filing_cnt += 1.0
                    if (
                        cats["macro_central_bank_shock"] > 0.0
                        or cats["regulatory_policy_shock"] > 0.0
                    ):
                        asset_macro_cnt += 1.0
                    toks = _headline_tokens(ev.headline)
                    day_toks.update(toks)
                    for tk_w in toks:
                        total_toks += 1
                        if token_counts.get(tk_w, 0) == 0:
                            novel_hits += 1

                # Update token history AFTER scoring novelty against strictly prior sessions
                if day_toks:
                    token_window.append((cur_t, day_toks))
                    for tk_w in day_toks:
                        token_counts[tk_w] += 1

                net_sent = sent_num / max(mat_sum, 1e-12)
                cnt_log = math.log1p(float(len(day_events)))
                burst_ewma = ewma_decay * burst_ewma + (1.0 - ewma_decay) * cnt_log
                burst_val = cnt_log - burst_ewma

                sent_1d = lam_1 * sent_1d + (1.0 - lam_1) * net_sent
                sent_5d = lam_5 * sent_5d + (1.0 - lam_5) * net_sent
                sent_21d = lam_21 * sent_21d + (1.0 - lam_21) * net_sent
                att_5d = lam_5 * att_5d + (1.0 - lam_5) * cnt_log
                att_21d = lam_21 * att_21d + (1.0 - lam_21) * cnt_log

                novelty = float(novel_hits / max(total_toks, 1)) if total_toks > 0 else 0.0
                disp = float(np.std(pols)) if len(pols) >= 2 else 0.0

                for c_i in range(n_cats):
                    vec[c_i] = _smooth(float(signed_sum[c_i]))
                    vec[n_cats + c_i] = _smooth(math.log1p(max(float(count_sum[c_i]), 0.0)))
                vec[12] = _smooth(net_sent)
                vec[13] = _smooth(burst_val)
                vec[14] = _smooth(cnt_log)
                vec[15] = float(np.clip(novelty, 0.0, 1.0))
                vec[16] = float(np.clip(disp, 0.0, 2.0))
                vec[17] = _smooth(math.log1p(filing_cnt))
                vec[18] = _smooth(math.log1p(asset_macro_cnt + float(macro_count[cur_t])))
                vec[19] = _smooth(sent_1d)
                vec[20] = _smooth(sent_5d)
                vec[21] = _smooth(sent_21d)
                vec[22] = _smooth(att_5d)
                vec[23] = _smooth(att_21d)
            else:
                # Decaying state within carry window (no new event at cur_t)
                burst_ewma *= ewma_decay
                sent_1d *= lam_1
                sent_5d *= lam_5
                sent_21d *= lam_21
                att_5d *= lam_5
                att_21d *= lam_21
                if att_21d <= 1e-6 and abs(sent_21d) <= 1e-6:
                    cur_t += 1
                    continue
                vec[18] = _smooth(math.log1p(float(macro_count[cur_t])))
                vec[19] = _smooth(sent_1d)
                vec[20] = _smooth(sent_5d)
                vec[21] = _smooth(sent_21d)
                vec[22] = _smooth(att_5d)
                vec[23] = _smooth(att_21d)

            if active_mask is None or bool(active_mask[cur_t, aid]):
                rows_by_session[cur_t].append((aid, vec, 1 if day_events else 0))
            cur_t += 1

    # 3. Assemble strictly ordered CSR arrays (asset_ids strictly increasing per session!)
    indptr = np.zeros(t_len + 1, dtype=np.int64)
    for t in range(t_len):
        indptr[t + 1] = indptr[t] + len(rows_by_session[t])
    nnz = int(indptr[-1])
    aids = np.empty(nnz, dtype=np.int32)
    feats = np.empty((nnz, QUANTMIND_V2_NUM_FEATURES), dtype=np.float32)
    mask = (
        np.zeros((nnz, 2), dtype=np.uint8)
        if emit_dual_mask
        else np.ones((nnz, 1), dtype=np.uint8)
    )
    pos = 0
    for t in range(t_len):
        row_items = rows_by_session[t]
        if not row_items:
            continue
        # Already iterated aid in ascending order -> strictly increasing!
        for aid, vec, is_ev_day in row_items:
            aids[pos] = aid
            feats[pos] = vec
            if emit_dual_mask:
                mask[pos, 0] = is_ev_day
                mask[pos, 1] = 1
            pos += 1

    stats = {
        "market": mkt,
        "n_sessions": t_len,
        "n_assets": n_assets,
        "nnz": nnz,
        "mask_shape": [2] if emit_dual_mask else [1],
        "n_events_given": len(events),
        "n_events_mapped_asset": n_mapped_asset,
        "n_events_mapped_macro": n_mapped_macro,
        "n_events_out_of_range": n_out_of_range,
        "n_events_flood_dropped": n_flood_dropped,
        "n_events_quarantined": n_events_quarantined,
        "n_primaries_preserved_in_flood": n_primaries_preserved_in_flood,
        "source_scoped_flood_quarantine": bool(source_scoped_flood_quarantine),
        "use_asinh_compression": bool(use_asinh_compression),
        "decay_carry_sessions": carry_max,
    }
    return QuantMindV2CSR(indptr=indptr, asset_ids=aids, features=feats, mask=mask, stats=stats)


def write_quantmind_v2_csr(
    out_dir: Path | str,
    *,
    csr: QuantMindV2CSR,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    extra: Mapping[str, Any] | None = None,
    allow_dead_columns: bool = False,
) -> dict[str, Any]:
    """Write ``quantmind_v2`` as observed-only CSR ``v14_csr_block_1`` with ``mask_shape=(1,)``."""
    return write_csr_feature_block(
        out_dir,
        indptr=csr.indptr,
        asset_ids=csr.asset_ids,
        features=csr.features,
        mask=csr.mask,
        feature_names=QUANTMIND_V2_FEATURE_NAMES,
        session_epochs=session_epochs,
        n_assets=len(tickers),
        bitpack_mask=False,
        tickers=tickers,
        extra=extra,
        allow_dead_columns=allow_dead_columns,
    )
