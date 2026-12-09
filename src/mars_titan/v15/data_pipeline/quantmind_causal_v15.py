"""Clean-room V15 Causal QuantMind Event Engine (``quantmind_causal_v15``).

Directly resolves all three forensic failure modes audited in ``memoria_investigacion_2``
§20.3 and Codex Astra Pass #5:
1. **Source-scoped fan-out & entity quarantine (eliminating the ``855,413`` US wipeout):**
   Replaces ``del sess_map[s_idx]`` with strictly causal ``[t_cut - 24h, t_cut]``
   per-source deduplication + SimHash-64 + fan-out quarantine (``K_hl(t_cut) > 5``).
   Noisy scraper floods (``us_fnspid``, ``us_finmultitime_hl`` on ``BPYPO``/``BHFAL``)
   are routed exclusively to ``EventScope.QUARANTINED_AMBIGUOUS`` and NEVER wipe
   protected primary sources (``us_news_benzinga``, ``us_sec_8k``, ``us_earnings_calls_v14``,
   ``cn_cninfo_disclosures``, ``us_fomc``). Primary filings/earnings deduplicate strictly
   by ``accession_id`` / ``event_id`` so material amendments are never collapsed.
2. **``mask_shape = [2]`` active-only normalization + ``asinh`` anti-saturation:**
   Emits dual masks ``[event_day_mask, carry_state_mask]`` and fits robust IQR scaling
   exclusively on active rows (``event_day_mask==1`` for ``ch00..17``, active macro for
   ``ch18``, and ``carry_state_mask==1 & |x|>1e-3`` for ``ch19..23``) with floor
   ``scale_min=0.05`` and ``clip(asinh((x - c0) / s0), -8.0, +8.0)``, eliminating the
   ``47.70%`` CN / ``23.77%`` US ``|z| >= 8`` saturation collapse caused by decaying
   ``0.5**21`` tails in ``mask_shape=[1]``.
3. **``Gate_QM_4`` dual ``pub_ts_ns`` + ``arrival_ts_ns`` causality & ``FM-8`` isolation:**
   Partitions strictly by ``(market, instrument_type)`` before deduplication or fan-out,
   reserves ``asset_uid = -1`` solely for padding (using separate ``EventScope`` enum
   for ``MACRO_ROOT`` and ``QUARANTINED_AMBIGUOUS``), and enforces BOTH
   ``pub_ts_ns <= decision_cutoff_ts_ns`` AND (when present)
   ``arrival_ts_ns <= decision_cutoff_ts_ns``.
"""

from __future__ import annotations

import bisect
import datetime as dt
import hashlib
import math
import re
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from mars_titan.data import quantmind_knowledge_enrichment_v11 as qm
from mars_titan.data.quantmind_v2_v14 import (
    QUANTMIND_V2_FEATURE_NAMES,
    QUANTMIND_V2_NUM_FEATURES,
    score_bilingual_financial_sentiment,
)
from mars_titan.v15.contracts.asset_uid import (
    ASSET_UID_MASK_62,
    build_canonical_asset_descriptor,
    build_crypto_asset_descriptor,
    build_equity_asset_descriptor,
)
from mars_titan.v15.contracts.types import InstrumentType, MarketId

SEAL_TS_NS: int = 1_704_067_200_000_000_000  # 2024-01-01T00:00:00Z
SEAL_EPOCH_DAY: int = 19723  # (2024-01-01 - 1970-01-01).days
NS_PER_SECOND: int = 1_000_000_000
NS_PER_HOUR: int = 3_600 * NS_PER_SECOND
NS_PER_DAY: int = 86_400 * NS_PER_SECOND
WINDOW_24H_NS: int = 24 * NS_PER_HOUR
SO_A_PADDING_ASSET_UID: int = -1

PRIMARY_PROTECTED_SOURCES: frozenset[str] = frozenset(
    {
        "us_sec_8k",
        "us_earnings_calls_v14",
        "us_earnings_call",
        "us_news_benzinga",
        "cn_cninfo_disclosures",
        "us_fomc",
        "cn_pboc_official",
    }
)

SECONDARY_SCRAPER_SOURCES: frozenset[str] = frozenset(
    {
        "us_fnspid",
        "us_finmultitime_hl",
        "us_finmultitime",
        "fnspid",
        "finmultitime",
        "cn_finmultitime",
        "us_news_scraper",
    }
)

ACCREDITED_MACRO_SOURCES: frozenset[str] = frozenset(
    {
        "us_fomc",
        "cn_pboc_official",
        "us_bls",
        "us_bea",
        "us_treasury",
        "us_fed",
        "ecb_official",
        "boj_official",
        "macro_official",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}")
_WS_RE = re.compile(r"\s+")
_TZ_MAP = {
    "US": ZoneInfo("America/New_York"),
    "CN": ZoneInfo("Asia/Shanghai"),
    "CRYPTO": dt.UTC,
}
_OPEN_HOUR_MIN = {
    "US": (9, 30),
    "CN": (9, 30),
    "CRYPTO": (0, 0),
}
_CLOSE_HOUR_MIN = {
    "US": (16, 0),
    "CN": (15, 0),
    "CRYPTO": (0, 0),
}


class TimestampPrecision(IntEnum):
    """Canonical V15 timestamp precision enum (§12.3 / §20.3.3)."""

    EXACT_NS = 0
    SECOND = 1
    MINUTE = 2
    DATE_ONLY_SHIFTED_T_PLUS_1 = 3


class EventScope(IntEnum):
    """Strict event-node scope separating assets, macro root, and quarantine (never -1)."""

    ASSET = 0
    MACRO_ROOT = 1
    QUARANTINED_AMBIGUOUS = 2


@dataclass(frozen=True)
class CausalNewsEventV15:
    """Penta-temporal news/filing event record for V15 causal ingestion."""

    source: str
    event_id: str
    headline: str
    pub_ts_ns: int
    market: str
    ticker: str | None = None
    arrival_ts_ns: int | None = None
    effective_ts_ns: int | None = None
    period_end_ts_ns: int | None = None
    retrieved_at_ts_ns: int | None = None
    precision: TimestampPrecision = TimestampPrecision.SECOND
    instrument_type: str | None = None
    accession_id: str | None = None
    is_filing: bool = False
    is_macro: bool = False
    sentiment_hint: float | None = None
    materiality: float = 1.0
    civil_date: str | None = None
    asset_uid: int | None = None

    @property
    def effective_visible_ts_ns(self) -> int:
        """Exact timestamp when the event becomes causally visible: ``max(pub, arrival)``."""
        if self.arrival_ts_ns is None:
            return int(self.pub_ts_ns)
        return max(int(self.pub_ts_ns), int(self.arrival_ts_ns))


def normalize_headline(headline: str) -> str:
    """Canonical lowercase whitespace-collapsed headline for deterministic dedup."""
    return _WS_RE.sub(" ", str(headline).strip().lower())


def headline_blake2b_64(norm_title: str) -> int:
    """64-bit unsigned BLAKE2b digest of normalized headline."""
    digest = hashlib.blake2b(norm_title.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False)


def simhash_64(text: str) -> int:
    """Deterministic 64-bit SimHash over headline tokens (Hamming <= 3 near-duplicate detector)."""
    tokens = _TOKEN_RE.findall(normalize_headline(text))
    if not tokens:
        return 0
    acc = [0] * 64
    for tok in tokens:
        h = int.from_bytes(
            hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(),
            byteorder="little",
            signed=False,
        )
        for bit in range(64):
            if (h >> bit) & 1:
                acc[bit] += 1
            else:
                acc[bit] -= 1
    out = 0
    for bit in range(64):
        if acc[bit] > 0:
            out |= 1 << bit
    return out


def hamming_distance_64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit SimHash integers."""
    return int((a ^ b).bit_count())


def is_primary_protected_source(ev: CausalNewsEventV15) -> bool:
    """Return True if ``ev`` belongs to a primary statutory or high-trust source."""
    return bool(ev.is_filing or ev.source.strip().lower() in PRIMARY_PROTECTED_SOURCES)


def is_accredited_macro_event(ev: CausalNewsEventV15) -> bool:
    """Return True iff ``ev`` is an explicitly accredited macro release (P1-19).

    Unresolved tickerless scraper items MUST NEVER enter ``MACRO_ROOT`` / ``ch18``.
    """
    return bool(ev.is_macro and ev.source.strip().lower() in ACCREDITED_MACRO_SOURCES)


def classify_event_scope(ev: CausalNewsEventV15) -> EventScope:
    """Classify an event strictly into ASSET, accredited MACRO_ROOT, or QUARANTINED_AMBIGUOUS."""
    if is_accredited_macro_event(ev):
        return EventScope.MACRO_ROOT
    if ev.is_macro:
        # Unaccredited source claiming macro scope -> quarantine (never pollute ch18!)
        return EventScope.QUARANTINED_AMBIGUOUS
    if ev.ticker is None or not str(ev.ticker).strip():
        return EventScope.QUARANTINED_AMBIGUOUS
    return EventScope.ASSET


def _canonical_market_key(market: str) -> str:
    """Normalize market aliases (``US_EQ -> US``, ``CN_A -> CN``, ``CRYPTO_24X7 -> CRYPTO``)."""
    mkt_s = str(market).strip().upper()
    if mkt_s in ("US", "US_EQ"):
        return "US"
    if mkt_s in ("CN", "CN_A"):
        return "CN"
    if mkt_s in ("CRYPTO", "CRYPTO_24X7"):
        return "CRYPTO"
    raise ValueError(f"Unsupported QuantMind market {market!r}")


def _default_instrument_type_for_market(market: str) -> str:
    """Market-canonical default instrument_type (P1-19: US/CN equities, CRYPTO spot!)."""
    mkt = _canonical_market_key(market)
    if mkt == "US":
        return InstrumentType.SINGLE_STOCK_US.name
    if mkt == "CN":
        return InstrumentType.SINGLE_STOCK_CN.name
    return InstrumentType.CRYPTO_SPOT.name


def _resolve_contract_market_and_instrument(
    market: str, instrument_type: str | None
) -> tuple[MarketId, InstrumentType]:
    """Map string market & instrument_type tags to canonical closed V15 contract enums.

    5A-P0-4: Enforces explicit market-legal instrument & ETF pairing (e.g., ``CN_ETF`` is
    forbidden on US events; ``US_ETF`` is forbidden on CN events; omitted/None ``instrument_type``
    is rejected unless resolved explicitly by asset scope!).
    """
    mkt_canon = _canonical_market_key(market)
    if mkt_canon == "US":
        mkt_id = MarketId.US_EQ
    elif mkt_canon == "CN":
        mkt_id = MarketId.CN_A
    else:
        mkt_id = MarketId.CRYPTO_24X7

    if instrument_type is None or not str(instrument_type).strip():
        raise ValueError(
            f"Missing required QuantMind instrument_type ({instrument_type!r}) "
            f"for market {market!r}"
        )
    it_s = str(instrument_type).strip().upper()
    if it_s == "EQUITY_CS":
        if mkt_id == MarketId.US_EQ:
            inst = InstrumentType.SINGLE_STOCK_US
        elif mkt_id == MarketId.CN_A:
            inst = InstrumentType.SINGLE_STOCK_CN
        else:
            inst = InstrumentType.CRYPTO_SPOT
    elif it_s == "SINGLE_STOCK_US":
        if mkt_id != MarketId.US_EQ:
            raise ValueError(f"Cross-market instrument_type {it_s!r} forbidden on {market!r}")
        inst = InstrumentType.SINGLE_STOCK_US
    elif it_s == "SINGLE_STOCK_CN":
        if mkt_id != MarketId.CN_A:
            raise ValueError(f"Cross-market instrument_type {it_s!r} forbidden on {market!r}")
        inst = InstrumentType.SINGLE_STOCK_CN
    elif it_s == "CRSP_PORTFOLIO_1926":
        if mkt_id != MarketId.US_EQ:
            raise ValueError(f"Cross-market instrument_type {it_s!r} forbidden on {market!r}")
        inst = InstrumentType.CRSP_PORTFOLIO_1926
    elif it_s == "CRYPTO_SPOT":
        if mkt_id != MarketId.CRYPTO_24X7:
            raise ValueError(f"Cross-market instrument_type {it_s!r} forbidden on {market!r}")
        inst = InstrumentType.CRYPTO_SPOT
    elif it_s == "CRYPTO_PERP":
        if mkt_id != MarketId.CRYPTO_24X7:
            raise ValueError(f"Cross-market instrument_type {it_s!r} forbidden on {market!r}")
        inst = InstrumentType.CRYPTO_PERP
    elif it_s == "US_ETF":
        if mkt_id != MarketId.US_EQ:
            raise ValueError(f"Cross-market ETF tag {it_s!r} forbidden on {market!r} (5A-P0-4)")
        inst = InstrumentType.INDEX_ETF_HEDGE
    elif it_s == "CN_ETF":
        if mkt_id != MarketId.CN_A:
            raise ValueError(f"Cross-market ETF tag {it_s!r} forbidden on {market!r} (5A-P0-4)")
        inst = InstrumentType.INDEX_ETF_HEDGE
    elif it_s in ("ETF", "INDEX_ETF_HEDGE"):
        inst = InstrumentType.INDEX_ETF_HEDGE
    elif it_s in ("FUTURE", "INDEX_FUTURE_HEDGE"):
        inst = InstrumentType.INDEX_FUTURE_HEDGE
    else:
        # 5A-P0-4: Fail closed on unrecognized instrument_type tags (NEVER silently map unknown
        # tags to SINGLE_STOCK / CRYPTO_SPOT where they would leak into ch18 or asset buckets!).
        raise ValueError(
            f"Unrecognized QuantMind instrument_type {instrument_type!r} for market {market!r}"
        )
    return mkt_id, inst


def _resolve_event_instrument_type_key(ev: CausalNewsEventV15, mkt_canon: str) -> str:
    """Resolve event ``instrument_type`` strictly by scope (5A-P0-4).

    - Accredited ``MACRO_ROOT`` events MUST supply an explicit market-legal ``instrument_type``
      (omitted ``None`` fails closed — NEVER silently defaulted to stock scope / ``ch18``!).
    - Non-macro ``ASSET`` events with omitted ``None`` default to the market's primary asset type.
    """
    scope = classify_event_scope(ev)
    raw_it = ev.instrument_type
    if raw_it is None:
        if scope == EventScope.MACRO_ROOT:
            raise ValueError(
                f"Accredited MACRO_ROOT event {ev.event_id!r} omitted required instrument_type "
                "(5A-P0-4)"
            )
        raw_it = _default_instrument_type_for_market(mkt_canon)
    return _canonical_instrument_type_key(mkt_canon, raw_it)


def _canonical_instrument_type_key(market: str, instrument_type: str | None) -> str:
    """Normalize instrument-type aliases (e.g. ``EQUITY_CS <-> SINGLE_STOCK_US``) for CSR joins."""
    _, inst = _resolve_contract_market_and_instrument(market, instrument_type)
    return inst.name


def compute_event_asset_uid(
    market: str,
    instrument_type: str,
    ticker: str,
    *,
    listing_date_iso: str = "UNKNOWN",
    exchange_code: str | None = None,
    listing_epoch_id: int = 1,
) -> int:
    """Canonical 62-bit BLAKE2b ``asset_uid`` bit-identical to ``AssetUIDRegistry`` (P1-19 / P0).

    Delegates directly to ``contracts.asset_uid`` descriptor factories so QuantMind's default
    UID for e.g. ``("US", "EQUITY_CS", "AAPL", "UNKNOWN")`` equals ``AssetUIDRegistry`` AAPL
    (``0x1192001181e8213c``) bit-for-bit, strictly in ``[0, ASSET_UID_MASK_62]``, never ``-1``,
    and distinct across ``(market, instrument_type, ticker)``.
    """
    mkt_id, inst_type = _resolve_contract_market_and_instrument(market, instrument_type)
    sym = ticker.strip().upper()
    d_iso = str(listing_date_iso).strip().upper() or "UNKNOWN"
    if inst_type in (
        InstrumentType.SINGLE_STOCK_US,
        InstrumentType.SINGLE_STOCK_CN,
        InstrumentType.CRSP_PORTFOLIO_1926,
    ):
        desc = build_equity_asset_descriptor(
            mkt_id,
            sym,
            listing_date_iso=d_iso,
            exchange_code=exchange_code,
            is_crsp_portfolio_1926=(inst_type == InstrumentType.CRSP_PORTFOLIO_1926),
            listing_epoch_id=listing_epoch_id,
        )
    elif inst_type in (InstrumentType.CRYPTO_SPOT, InstrumentType.CRYPTO_PERP):
        desc = build_crypto_asset_descriptor(
            sym,
            listing_date_iso=d_iso,
            is_perp_only=(inst_type == InstrumentType.CRYPTO_PERP),
            exchange_code=exchange_code or "BINANCE",
            listing_epoch_id=listing_epoch_id,
        )
    else:
        default_exch = (
            "US_MODERN"
            if mkt_id == MarketId.US_EQ
            else ("CN_MODERN" if mkt_id == MarketId.CN_A else "BINANCE")
        )
        desc = build_canonical_asset_descriptor(
            market_id=mkt_id,
            instrument_type=inst_type,
            canonical_symbol=sym,
            exchange_code=exchange_code or default_exch,
            listing_date_iso=d_iso,
            listing_epoch_id=listing_epoch_id,
        )
    uid = int(desc.asset_uid)
    if not (0 <= uid <= ASSET_UID_MASK_62 and uid != SO_A_PADDING_ASSET_UID):
        raise RuntimeError(
            f"Derived asset_uid {uid:#x} outside valid 62-bit non-padding contract "
            f"[0, {ASSET_UID_MASK_62:#x}]"
        )
    return uid


def _safe_std_fp64(vals: Sequence[float], *, ddof: int = 0) -> float:
    """Overflow- and cancellation-free FP64 std via 0-ULP dyadic frexp/ldexp + anchor shift."""
    arr = np.asarray(vals, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0 or n <= ddof:
        return 0.0
    if not bool(np.all(np.isfinite(arr))):
        return float("nan")
    mag = float(np.max(np.abs(arr)))
    if mag == 0.0:
        return 0.0
    _, exp = math.frexp(mag)
    xs = np.ldexp(arr, -exp)
    shifted = xs - float(xs[0])
    d_mean = math.fsum(shifted.tolist()) / float(n)
    resid = shifted - d_mean
    r_max = float(np.max(np.abs(resid)))
    if r_max == 0.0:
        return 0.0
    _, r_exp = math.frexp(r_max)
    rn = np.ldexp(resid, -r_exp)
    ss = math.fsum((rn * rn).tolist())
    return math.ldexp(math.sqrt(ss / float(n - ddof)), exp + r_exp)


def compute_session_decision_cutoffs_ns(
    session_epochs: np.ndarray | Sequence[int],
    market: str,
) -> np.ndarray:
    """Compute exact DST-aware UTC decision cutoff ns (session open) per epoch day."""
    mkt = _canonical_market_key(market)
    tz = _TZ_MAP.get(mkt, dt.UTC)
    open_h, open_m = _OPEN_HOUR_MIN.get(mkt, (0, 0))
    se = np.asarray(session_epochs, dtype=np.int64)
    epoch0 = dt.date(1970, 1, 1)
    out = np.empty(se.size, dtype=np.int64)
    for i, day_int in enumerate(se.tolist()):
        d = epoch0 + dt.timedelta(days=int(day_int))
        local_open = dt.datetime(d.year, d.month, d.day, open_h, open_m, tzinfo=tz)
        out[i] = int(round(local_open.astimezone(dt.UTC).timestamp() * 1e9))
    return out


def check_gate_qm4_causality(
    event: CausalNewsEventV15,
    decision_cutoff_ts_ns: int,
    *,
    seal_ts_ns: int | None = SEAL_TS_NS,
) -> tuple[bool, str]:
    """``Gate_QM_4`` dual ``pub_ts_ns`` + ``arrival_ts_ns`` causality & Mode A seal gate.

    Enforces (P1-18):
    1. When ``arrival_ts_ns`` is present: ``pub_ts_ns <= arrival_ts_ns`` (reject impossible
       back-dated arrivals with ``"arrival_before_pub"``!).
    2. When ``seal_ts_ns`` is set (Mode A): ``pub_ts_ns < seal_ts_ns``,
       ``arrival_ts_ns < seal_ts_ns`` (if present), AND ``decision_cutoff_ts_ns < seal_ts_ns``
       so NO pre-seal event can ever emit into a post-seal row.
    3. ``pub_ts_ns <= decision_cutoff_ts_ns`` and (if present)
       ``arrival_ts_ns <= decision_cutoff_ts_ns``.
    4. ``DATE_ONLY_SHIFTED_T_PLUS_1`` requires ``effective_visible_ts_ns < decision_cutoff_ts_ns``.
    """
    pub = int(event.pub_ts_ns)
    arr = None if event.arrival_ts_ns is None else int(event.arrival_ts_ns)
    cutoff = int(decision_cutoff_ts_ns)

    if arr is not None and arr < pub:
        return False, "arrival_before_pub"

    if seal_ts_ns is not None:
        if pub >= seal_ts_ns:
            return False, "pub_violates_modeA_seal"
        if arr is not None and arr >= seal_ts_ns:
            return False, "arrival_violates_modeA_seal"
        if cutoff >= seal_ts_ns:
            return False, "cutoff_violates_modeA_seal"

    if pub > cutoff:
        return False, "pub_after_cutoff"
    if arr is not None and arr > cutoff:
        return False, "arrival_after_cutoff"

    if event.precision == TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1:
        # Must strictly precede the cutoff (fail-closed if exact equality on unshifted date)
        if event.effective_visible_ts_ns >= cutoff:
            return False, "date_only_not_strictly_prior"

    return True, "ok"


def assign_causal_session_index_v15(
    event: CausalNewsEventV15,
    *,
    session_epochs: np.ndarray,
    market: str,
) -> int:
    """Map an event to the earliest session index ``s`` whose decision cutoff is strictly after
    ``max(pub_ts_ns, arrival_ts_ns)``, returning ``-1`` if outside the grid.

    For ``DATE_ONLY_SHIFTED_T_PLUS_1`` (P1-18), preserves the exact source civil date
    (``event.civil_date`` or UTC calendar date of ``pub_ts_ns``; max with UTC date of
    ``arrival_ts_ns`` when present) so Monday ``00:00Z`` NEVER shifts backward to Sunday
    local NY time and NEVER leaks into Monday itself!
    """
    mkt = _canonical_market_key(market)
    tz = _TZ_MAP.get(mkt, dt.UTC)
    visible_ts_ns = event.effective_visible_ts_ns
    utc_dt = dt.datetime.fromtimestamp(visible_ts_ns / 1e9, tz=dt.UTC)
    local_dt = utc_dt.astimezone(tz)
    epoch0 = dt.date(1970, 1, 1)

    if event.precision == TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1:
        # Preserve exact source civil date (never convert 00:00Z to previous local day!)
        if event.civil_date is not None and str(event.civil_date).strip():
            civil_d = dt.date.fromisoformat(str(event.civil_date).strip()[:10])
        else:
            civil_d = dt.datetime.fromtimestamp(int(event.pub_ts_ns) / 1e9, tz=dt.UTC).date()
        if event.arrival_ts_ns is not None:
            arr_d = dt.datetime.fromtimestamp(int(event.arrival_ts_ns) / 1e9, tz=dt.UTC).date()
            if arr_d > civil_d:
                civil_d = arr_d
        day_int = (civil_d - epoch0).days
        # 7A-P1-5: Drop date-only events whose T+1 actionable session strictly predates the
        # grid's first session (NEVER replay a historic 2015 filing onto grid session 0!).
        if mkt == "CRYPTO":
            next_avail_d = civil_d + dt.timedelta(days=1)
        elif mkt == "US":
            from mars_titan.v15.data_pipeline.public_harvesters import next_us_trading_session

            next_avail_d = next_us_trading_session(civil_d)
        else:
            from mars_titan.v15.data_pipeline.public_harvesters import next_weekday

            next_avail_d = next_weekday(civil_d)
        if (next_avail_d - epoch0).days < int(session_epochs[0]):
            return -1
        idx = int(bisect.bisect_right(session_epochs, day_int))
        return idx if idx < len(session_epochs) else -1

    if mkt == "CRYPTO":
        # CRYPTO 24/7 daily bars close at 00:00 UTC of day+1; an event during day D
        # is visible for the decision at open of D+1 (00:00 UTC of D+1).
        day_int = (utc_dt.date() - epoch0).days
        # 7A-P1-5: Drop events strictly predating the grid's first session window!
        if day_int < int(session_epochs[0]) - 1:
            return -1
        idx = int(bisect.bisect_right(session_epochs, day_int))
        return idx if idx < len(session_epochs) else -1

    close_h, close_m = _CLOSE_HOUR_MIN[mkt]
    close_t = dt.time(close_h, close_m)
    day = local_dt.date()
    if local_dt.weekday() >= 5 or local_dt.time() >= close_t:
        day += dt.timedelta(days=1)
        while day.weekday() >= 5:
            day += dt.timedelta(days=1)
    day_int = (day - epoch0).days
    # 7A-P1-5: Drop/skip equity news timestamped before the grid's first session (NEVER map
    # bisect_left == 0 -> target = 1 and replay years-old filings onto grid row 2!).
    if day_int < int(session_epochs[0]):
        return -1
    # First session close on/after ``day``, then features become actionable on the next session
    # (matching V13/V14 causal alignment: row t contains events before close of t-1).
    pos = int(bisect.bisect_left(session_epochs, day_int))
    target = pos + 1
    return target if target < len(session_epochs) else -1


@dataclass(frozen=True)
class QuarantineResult:
    """Exact-accounting output of source-scoped causal deduplication & fan-out quarantine."""

    accepted_events: tuple[CausalNewsEventV15, ...]
    quarantined_events: tuple[CausalNewsEventV15, ...]
    dedup_lineage: dict[str, list[str]]
    rejected_causality: tuple[tuple[str, str], ...]
    accounting: dict[str, int]


def filter_and_quarantine_events_causal(
    events: Sequence[CausalNewsEventV15],
    *,
    decision_cutoff_ts_ns: int | None = None,
    seal_ts_ns: int | None = SEAL_TS_NS,
    max_fanout_tickers: int = 5,
    scraper_cap_per_ticker_24h: int = 50,
    simhash_hamming_threshold: int = 3,
    require_entity_mention_on_scraper_burst: bool = False,
) -> QuarantineResult:
    """Run strictly causal source-scoped deduplication and anti-flood fan-out quarantine.

    Guarantees:
    1. **FM-8 isolation:** Partitioned by ``(market, instrument_type)`` before dedup/fan-out.
    2. **Causal intra-session invariance:** Events are sorted ascending by
       ``(effective_visible_ts_ns, pub_ts_ns, event_id)``. Fan-out ``K_hl(t_cut)`` uses
       ONLY events with ``visible_ts_ns in [t_ev - 24h, t_ev]`` — a 6th ticker arriving
       later at ``10:10`` NEVER alters the ``10:00`` disposition!
    3. **Zero primary collateral loss:** Protected sources (Benzinga, SEC 8-K, earnings,
       CNINFO, FOMC) are NEVER quarantined by scraper floods and deduplicate strictly by
       ``accession_id`` / ``event_id``.
    4. **Exact accounting conservation (``Gate_QM_1``):**
       ``n_in == n_primaries_kept + n_dedup_with_lineage + n_quarantined +``
       ``n_emitted_news + n_rejected_causality`` and ``n_events_flood_dropped == 0``.
    """
    n_in = len(events)
    rejected: list[tuple[str, str]] = []
    admitted_pre: list[CausalNewsEventV15] = []

    for ev in events:
        if decision_cutoff_ts_ns is not None:
            cutoff = int(decision_cutoff_ts_ns)
        else:
            cutoff = ev.effective_visible_ts_ns + 1
            if seal_ts_ns is not None and cutoff >= seal_ts_ns:
                cutoff = int(seal_ts_ns) - 1
        ok, reason = check_gate_qm4_causality(ev, cutoff, seal_ts_ns=seal_ts_ns)
        if not ok:
            rejected.append((ev.event_id, reason))
            continue
        admitted_pre.append(ev)

    # Sort strictly causally by visible timestamp (deterministic tie-break by event_id)
    admitted_pre.sort(key=lambda e: (e.effective_visible_ts_ns, int(e.pub_ts_ns), str(e.event_id)))

    # Partition by canonical (market, instrument_type) (FM-8 / P1-19: aliases EQUITY_CS <->
    # SINGLE_STOCK_US/CN MUST share one deduplication partition BEFORE fan-out/dedup!)
    partitions: dict[tuple[str, str], list[CausalNewsEventV15]] = {}
    for ev in admitted_pre:
        try:
            ev_mkt_c = _canonical_market_key(ev.market)
            ev_itype_c = _resolve_event_instrument_type_key(ev, ev_mkt_c)
        except ValueError:
            # 5A-P0-4: Never silently default missing/unrecognized macro or cross-market tags!
            rejected.append((ev.event_id, "unrecognized_market_or_instrument_type"))
            continue
        key = (ev_mkt_c, ev_itype_c)
        partitions.setdefault(key, []).append(ev)

    accepted: list[CausalNewsEventV15] = []
    quarantined: list[CausalNewsEventV15] = []
    dedup_lineage: dict[str, list[str]] = {}
    n_primaries_kept = 0
    n_emitted_news = 0
    n_dedup_with_lineage = 0
    n_quarantined_unresolved_tickerless = 0

    for _part_key, part_events in sorted(partitions.items()):
        seen_primary_keys: dict[str, str] = {}
        # Rolling 24h causal queues for secondary sources ONLY (keyed by permanent asset_uid!)
        hl_fanout_window: dict[int, deque[tuple[int, tuple[str, int | str]]]] = {}
        ticker_hash_window: dict[tuple[tuple[str, int | str], int], deque[tuple[int, str]]] = {}
        ticker_simhash_window: dict[tuple[str, int | str], deque[tuple[int, int, str]]] = {}
        source_ticker_rate: dict[tuple[str, tuple[str, int | str]], deque[int]] = {}
        recent_simhashes: deque[tuple[int, int, tuple[str, int | str]]] = deque()

        for ev in part_events:
            t_vis = ev.effective_visible_ts_ns
            win_lo = t_vis - WINDOW_24H_NS
            scope = classify_event_scope(ev)

            if scope == EventScope.QUARANTINED_AMBIGUOUS:
                # P1-19: unresolved tickerless or unaccredited macro scraper events MUST route
                # strictly to QUARANTINED_AMBIGUOUS and NEVER enter MACRO_ROOT / ch18!
                quarantined.append(ev)
                n_quarantined_unresolved_tickerless += 1
                continue

            if scope == EventScope.MACRO_ROOT:
                # Explicitly accredited macro events ONLY go to MACRO_ROOT
                # 7A-P1-9: Canonicalize source capitalization in primary dedup keys!
                src_canon = ev.source.strip().upper()
                pkey = f"MACRO|{src_canon}|{ev.accession_id or ev.event_id}"
                if pkey in seen_primary_keys:
                    root_id = seen_primary_keys[pkey]
                    dedup_lineage.setdefault(root_id, []).append(ev.event_id)
                    n_dedup_with_lineage += 1
                else:
                    seen_primary_keys[pkey] = ev.event_id
                    accepted.append(ev)
                    n_primaries_kept += 1
                continue

            if ev.ticker is None:
                raise RuntimeError(
                    f"Non-macro event {ev.event_id!r} missing required ticker after scope guard"
                )
            tk = ev.ticker.strip().upper()
            # P1-19 & Pass 4A-FDA P1-4 parity: key BOTH dedup & cross-entity fan-out strictly by
            # permanent asset_uid when present so reused tickers with distinct UIDs NEVER collide!
            ent_key: tuple[str, int | str] = (
                ("uid", int(ev.asset_uid)) if ev.asset_uid is not None else ("tk", tk)
            )
            if is_primary_protected_source(ev):
                # Primary filings/earnings/Benzinga: dedup ONLY by accession_id/event_id!
                # NEVER collapse distinct amendments and NEVER quarantine due to scraper flood!
                # 7A-P1-9: Canonicalize source capitalization (us_sec_8k == US_SEC_8K)!
                src_canon = ev.source.strip().upper()
                acc_tok = ev.accession_id or ev.event_id
                pkey = f"PRIM|{src_canon}|{ent_key[0]}:{ent_key[1]}|{acc_tok}"
                if pkey in seen_primary_keys:
                    root_id = seen_primary_keys[pkey]
                    dedup_lineage.setdefault(root_id, []).append(ev.event_id)
                    n_dedup_with_lineage += 1
                else:
                    seen_primary_keys[pkey] = ev.event_id
                    accepted.append(ev)
                    n_primaries_kept += 1
                continue

            # Secondary / scraper news source: strict causal 24h dedup + fan-out quarantine
            norm_hl = normalize_headline(ev.headline)
            h64 = headline_blake2b_64(norm_hl)
            sh64 = simhash_64(norm_hl)
            src_key = ev.source.strip().lower()

            # 1. Evict expired (>24h) entries strictly causally
            th_q = ticker_hash_window.setdefault((ent_key, h64), deque())
            while th_q and th_q[0][0] < win_lo:
                th_q.popleft()

            ts_q = ticker_simhash_window.setdefault(ent_key, deque())
            while ts_q and ts_q[0][0] < win_lo:
                ts_q.popleft()

            # 2. Check exact or SimHash near-duplicate for same entity in [t_vis - 24h, t_vis]
            dup_root: str | None = None
            if th_q:
                dup_root = th_q[0][1]
            elif sh64 != 0:
                for _prev_t, prev_sh, prev_id in ts_q:
                    if hamming_distance_64(sh64, prev_sh) <= simhash_hamming_threshold:
                        dup_root = prev_id
                        break

            if dup_root is not None:
                dedup_lineage.setdefault(dup_root, []).append(ev.event_id)
                n_dedup_with_lineage += 1
                continue

            # 3. Update causal 24h fan-out counter K_hl(t_vis) BEFORE checking threshold
            fq = hl_fanout_window.setdefault(h64, deque())
            while fq and fq[0][0] < win_lo:
                fq.popleft()
            fq.append((t_vis, ent_key))
            distinct_exact_entities = {e_i for _, e_i in fq}

            while recent_simhashes and recent_simhashes[0][0] < win_lo:
                recent_simhashes.popleft()
            if sh64 != 0:
                for _rt, rsh, rent in recent_simhashes:
                    if hamming_distance_64(sh64, rsh) <= simhash_hamming_threshold:
                        distinct_exact_entities.add(rent)
            recent_simhashes.append((t_vis, sh64, ent_key))

            k_fanout = len(distinct_exact_entities)

            # 4. Per-(source, entity) 24h rate check for scraper burst protection
            rq = source_ticker_rate.setdefault((src_key, ent_key), deque())
            while rq and rq[0] < win_lo:
                rq.popleft()
            cur_rate = len(rq)

            # 5. Optional entity check during bursts (anti-BPYPO/BHFAL mis-tagging)
            entity_missing = False
            if require_entity_mention_on_scraper_burst and cur_rate >= 10:
                if tk.lower() not in norm_hl:
                    entity_missing = True

            if (
                k_fanout > max_fanout_tickers
                or cur_rate >= scraper_cap_per_ticker_24h
                or entity_missing
            ):
                quarantined.append(ev)
                continue

            # Accepted non-duplicate secondary news event
            rq.append(t_vis)
            th_q.append((t_vis, ev.event_id))
            ts_q.append((t_vis, sh64, ev.event_id))
            accepted.append(ev)
            n_emitted_news += 1

    accounting = {
        "n_in": n_in,
        "n_primaries_kept": n_primaries_kept,
        "n_emitted_news": n_emitted_news,
        "n_dedup_with_lineage": n_dedup_with_lineage,
        "n_quarantined": len(quarantined),
        "n_quarantined_unresolved_tickerless": n_quarantined_unresolved_tickerless,
        "n_rejected_causality": len(rejected),
        "n_events_flood_dropped": 0,
    }
    total_accounted = (
        accounting["n_primaries_kept"]
        + accounting["n_emitted_news"]
        + accounting["n_dedup_with_lineage"]
        + accounting["n_quarantined"]
        + accounting["n_rejected_causality"]
    )
    if total_accounted != n_in:
        raise RuntimeError(f"Accounting mismatch: {total_accounted} != {n_in}")

    return QuarantineResult(
        accepted_events=tuple(accepted),
        quarantined_events=tuple(quarantined),
        dedup_lineage=dedup_lineage,
        rejected_causality=tuple(rejected),
        accounting=accounting,
    )


@dataclass
class QuantMindV15CSR:
    """Observed-only sparse CSR block with ``mask_shape = [2]`` (event_day, carry_state)."""

    indptr: np.ndarray  # int64 [T + 1]
    asset_ids: np.ndarray  # int32 [nnz]
    features: np.ndarray  # float32 [nnz, 24]
    mask: np.ndarray  # uint8 [nnz, 2]: col 0 = event_day_mask, col 1 = carry_state_mask
    stats: dict[str, Any]
    asset_uids: np.ndarray | None = None  # int64 [nnz], keyed by (market, instrument_type, ticker)


@dataclass(frozen=True)
class QuantMindAsinhScalerV15:
    """Active-only robust IQR + ``asinh`` variance-stabilizing scaler (anti-saturation)."""

    center: np.ndarray  # float64 [24]
    scale: np.ndarray  # float64 [24]
    n_active_fit: np.ndarray  # int64 [24]
    fallback_mask: np.ndarray  # bool [24]
    scale_min: float = 0.05
    clip_bound: float = 8.0

    def transform(self, features: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Apply ``clip(asinh((x - c0) / s0), -clip_bound, +clip_bound)`` respecting ``mask[2]``."""
        x = np.asarray(features, dtype=np.float64)
        m = np.asarray(mask, dtype=np.uint8)
        if x.ndim != 2 or x.shape[1] != QUANTMIND_V2_NUM_FEATURES:
            raise ValueError(f"Expected [N, 24] features, got {x.shape}")
        if m.ndim != 2 or m.shape != (x.shape[0], 2):
            raise ValueError(f"Expected [N, 2] dual mask, got {m.shape}")

        z = np.arcsinh((x - self.center[None, :]) / self.scale[None, :])
        z = np.clip(np.where(np.isfinite(z), z, 0.0), -self.clip_bound, self.clip_bound)

        # Enforce strict channel-group mask semantics (§20.3.3 #3 / Pass 2A-2 #1651):
        # ch00..17 active iff event_day_mask == 1
        # ch18 (macro) active iff macro value observed (|x[:, 18]| > 1e-6); inactive -> 0.0!
        # ch19..23 active iff carry_state_mask == 1
        ev_active = (m[:, 0] > 0)[:, None]
        macro_active = np.isfinite(x[:, 18]) & (np.abs(x[:, 18]) > 1e-6)
        carry_active = (m[:, 1] > 0)[:, None]
        z[:, :18] = np.where(ev_active, z[:, :18], 0.0)
        z[:, 18] = np.where(macro_active, z[:, 18], 0.0)
        z[:, 19:] = np.where(carry_active, z[:, 19:], 0.0)
        return z.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(QUANTMIND_V2_FEATURE_NAMES),
            "center": [float(v) for v in self.center],
            "scale": [float(v) for v in self.scale],
            "n_active_fit": [int(v) for v in self.n_active_fit],
            "fallback_mask": [bool(v) for v in self.fallback_mask],
            "scale_min": float(self.scale_min),
            "clip_bound": float(self.clip_bound),
            "transform": "clip(asinh((x - center) / scale), -clip_bound, +clip_bound)",
            "mask_shape": [2],
        }


def fit_quantmind_v15_asinh_scaler(
    features: np.ndarray,
    mask: np.ndarray,
    *,
    fit_row_mask: np.ndarray | None = None,
    scale_min: float = 0.05,
    clip_bound: float = 8.0,
    min_active_obs: int = 32,
    carry_active_eps: float = 1e-3,
) -> QuantMindAsinhScalerV15:
    """Fit active-only IQR scaler on training rows eliminating ``|z| >= 8`` saturation.

    Follows §20.3.3 #3 exactly:
    - ``ch00..17``: fit strictly over rows with ``event_day_mask == 1``.
    - ``ch18`` (macro): fit over rows with ``|x| > 1e-6``.
    - ``ch19..23`` (carry/decay): fit strictly over rows with
      ``carry_state_mask == 1`` AND ``|x| > carry_active_eps`` (prevents ``0.5**21``
      tiny carry tails from collapsing IQR to ``1e-11``!).
    - ``s_0 = max(IQR_active / 1.34898, scale_min)``.
    """
    if int(min_active_obs) < 32:
        raise ValueError(
            f"min_active_obs must be >= 32 per §20.3.3 L1567 (got {min_active_obs}; 5A-P1-5)"
        )
    x = np.asarray(features, dtype=np.float64)
    m = np.asarray(mask, dtype=np.uint8)
    if x.ndim != 2 or x.shape[1] != QUANTMIND_V2_NUM_FEATURES:
        raise ValueError(f"Expected [N, 24] features, got {x.shape}")
    if m.ndim != 2 or m.shape != (x.shape[0], 2):
        raise ValueError(f"Expected [N, 2] dual mask, got {m.shape}")

    if fit_row_mask is None:
        base_rows = np.ones(x.shape[0], dtype=bool)
    else:
        base_rows = np.asarray(fit_row_mask, dtype=bool)
        if base_rows.shape != (x.shape[0],):
            raise ValueError(f"fit_row_mask shape {base_rows.shape} != ({x.shape[0]},)")

    center = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=np.float64)
    scale = np.ones(QUANTMIND_V2_NUM_FEATURES, dtype=np.float64)
    n_active = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=np.int64)
    fallback = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=bool)

    ev_rows = base_rows & (m[:, 0] > 0)
    carry_rows = base_rows & (m[:, 1] > 0)

    for ch in range(QUANTMIND_V2_NUM_FEATURES):
        col = x[:, ch]
        finite = np.isfinite(col)
        if ch < 18:
            sel = ev_rows & finite
        elif ch == 18:
            sel = base_rows & finite & (np.abs(col) > 1e-6)
        else:
            sel = carry_rows & finite & (np.abs(col) > carry_active_eps)

        vals = col[sel]
        n_active[ch] = int(vals.size)
        if vals.size < min_active_obs:
            # Spec §20.3.3 L1567 (5A-P1-5): under-32 low-support fallback -> center=0, scale=1!
            center[ch] = 0.0
            scale[ch] = 1.0
            fallback[ch] = True
        else:
            q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
            iqr_scale = (q75 - q25) / 1.3489795003921634
            center[ch] = float(q50)
            scale[ch] = float(max(iqr_scale, scale_min))
            fallback[ch] = False

    return QuantMindAsinhScalerV15(
        center=center,
        scale=scale,
        n_active_fit=n_active,
        fallback_mask=fallback,
        scale_min=scale_min,
        clip_bound=clip_bound,
    )


def compute_quantmind_causal_v15_csr(
    events: Sequence[CausalNewsEventV15],
    *,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    market: str,
    instrument_types: Sequence[str] | None = None,
    asset_uids: Sequence[int] | None = None,
    session_cutoff_ts_ns: np.ndarray | Sequence[int] | None = None,
    seal_ts_ns: int | None = SEAL_TS_NS,
    max_fanout_tickers: int = 5,
    scraper_cap_per_ticker_24h: int = 50,
    decay_carry_sessions: int = 21,
    ewma_decay: float = 0.70,
    smooth_bound: float = 8.0,
) -> tuple[QuantMindV15CSR, QuarantineResult]:
    """Build strictly causal V15 24-channel QuantMind CSR with ``mask_shape=[2]``.

    Enforces Astra Pass 1A P1-18 and P1-19:
    - Gates every admitted event against its exact session row cutoff ``row_cutoffs_ns[s_idx]``
      via ``check_gate_qm4_causality`` (validating ``pub <= arrival <= row_cutoff < seal_ts_ns``).
    - Halts BOTH event emission and decay carry strictly before any session with
      ``row_cutoffs_ns[t] >= seal_ts_ns`` so ZERO pre-seal events emit or carry into 2024+.
    - Carries ``(market, instrument_type, asset_uid)`` strictly through catalog indexing and CSR
      aggregation so two distinct instrument types sharing a ticker NEVER collide in one cell.
    - Routes ONLY accredited ``MACRO_ROOT`` events into ``macro_count`` / ``ch18``; unresolved
      tickerless scraper events remain strictly in ``QUARANTINED_AMBIGUOUS``.
    """
    mkt = _canonical_market_key(market)
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    t_len = int(se.size)

    canonical_open_ns = compute_session_decision_cutoffs_ns(se, mkt)
    seal_epoch_day: int | None = None
    if seal_ts_ns is not None:
        seal_date = dt.datetime.fromtimestamp(int(seal_ts_ns) / 1e9, tz=dt.UTC).date()
        seal_epoch_day = (seal_date - dt.date(1970, 1, 1)).days

    if session_cutoff_ts_ns is not None:
        row_cutoffs_ns = np.asarray(session_cutoff_ts_ns, dtype=np.int64)
        if row_cutoffs_ns.shape != (t_len,):
            raise ValueError(f"session_cutoff_ts_ns shape {row_cutoffs_ns.shape} != ({t_len},)")
        if t_len > 1 and bool(np.any(np.diff(row_cutoffs_ns) < 0)):
            raise ValueError("session_cutoff_ts_ns must be monotonically non-decreasing")
        # P1-18: cross-check EVERY custom cutoff against exact local market-timezone civil date!
        tz = _TZ_MAP.get(mkt, dt.UTC)
        epoch0 = dt.date(1970, 1, 1)
        for t_i in range(t_len):
            d_obj = epoch0 + dt.timedelta(days=int(se[t_i]))
            d_next = d_obj + dt.timedelta(days=1)
            local_start_ns = int(
                dt.datetime(d_obj.year, d_obj.month, d_obj.day, 0, 0, tzinfo=tz).timestamp() * 1e9
            )
            local_end_excl_ns = int(
                dt.datetime(d_next.year, d_next.month, d_next.day, 0, 0, tzinfo=tz).timestamp()
                * 1e9
            )
            c_i = int(row_cutoffs_ns[t_i])
            if c_i < local_start_ns or c_i >= local_end_excl_ns:
                raise ValueError(
                    f"Custom session_cutoff_ts_ns[{t_i}]={c_i} contradicts civil date "
                    f"{d_obj.isoformat()} in market timezone {tz}"
                )
            if seal_ts_ns is not None and seal_epoch_day is not None:
                if int(se[t_i]) >= seal_epoch_day and c_i < int(seal_ts_ns):
                    raise ValueError(
                        f"Custom session_cutoff_ts_ns[{t_i}]={c_i} < seal_ts_ns contradicts "
                        f"post-seal civil date {d_obj.isoformat()}"
                    )
    else:
        row_cutoffs_ns = canonical_open_ns

    tick_list = [str(t).strip().upper() for t in tickers]
    n_assets = len(tick_list)
    if instrument_types is not None:
        raw_itype_list = [str(it).strip().upper() for it in instrument_types]
        if len(raw_itype_list) != n_assets:
            raise ValueError(
                f"instrument_types length {len(raw_itype_list)} != tickers length {n_assets}"
            )
        itype_list = [_canonical_instrument_type_key(mkt, it) for it in raw_itype_list]
    else:
        # P1-19: Market-canonical default (US/CN stocks, CRYPTO -> CRYPTO_SPOT!)
        itype_list = [_default_instrument_type_for_market(mkt)] * n_assets

    if asset_uids is not None:
        if len(asset_uids) != n_assets:
            raise ValueError(f"asset_uids length {len(asset_uids)} != tickers length {n_assets}")
        slot_uids = [int(u) for u in asset_uids]
    else:
        slot_uids = [
            compute_event_asset_uid(mkt, itype, tk)
            for tk, itype in zip(tick_list, itype_list, strict=True)
        ]

    uid_to_slot: dict[tuple[str, str, int], int] = {}
    key_to_slots: dict[tuple[str, str, str], list[int]] = {}
    for slot_idx, (tk, itype, auid) in enumerate(
        zip(tick_list, itype_list, slot_uids, strict=True)
    ):
        if auid == SO_A_PADDING_ASSET_UID:
            raise ValueError(
                f"asset_uid={SO_A_PADDING_ASSET_UID} is reserved for SoA padding (slot {slot_idx})"
            )
        if not (0 <= auid <= ASSET_UID_MASK_62):
            raise ValueError(
                f"asset_uid={auid:#x} at slot {slot_idx} exceeds 62-bit contract "
                f"ASSET_UID_MASK_62 ({ASSET_UID_MASK_62:#x})"
            )
        ukey = (mkt, itype, auid)
        if ukey in uid_to_slot:
            raise ValueError(f"Duplicate (market, instrument_type, asset_uid) key: {ukey}")
        uid_to_slot[ukey] = slot_idx
        key_to_slots.setdefault((mkt, itype, tk), []).append(slot_idx)

    # Determine tightest upper cutoff across admissible sessions strictly respecting seal_ts_ns
    if seal_ts_ns is not None and seal_epoch_day is not None:
        pre_mask = (row_cutoffs_ns < seal_ts_ns) & (se < seal_epoch_day)
        valid_cutoffs = row_cutoffs_ns[pre_mask]
        pre_cutoff_ns = int(valid_cutoffs.max()) if valid_cutoffs.size > 0 else int(seal_ts_ns) - 1
    else:
        pre_cutoff_ns = int(row_cutoffs_ns.max())

    qres = filter_and_quarantine_events_causal(
        events,
        decision_cutoff_ts_ns=pre_cutoff_ns,
        seal_ts_ns=seal_ts_ns,
        max_fanout_tickers=max_fanout_tickers,
        scraper_cap_per_ticker_24h=scraper_cap_per_ticker_24h,
    )

    # 5A-P0-4: Scope channel 18 macro counter strictly by canonical (market, instrument_type)
    # so stock-scoped FOMC events never leak onto ETF rows (exact 1:1 parity with disk replay)!
    macro_count_by_itype: dict[str, np.ndarray] = {}
    zero_macro_row = np.zeros(t_len, dtype=np.float64)
    by_asset: dict[int, dict[int, list[CausalNewsEventV15]]] = {}
    n_mapped_asset = 0
    n_mapped_macro = 0
    n_out_of_grid = 0
    n_events_blocked_by_row_cutoff = 0
    n_events_blocked_ambiguous_ticker = 0
    rejected_row_cutoff: list[tuple[str, str]] = []

    def _session_violates_seal(t_idx: int) -> bool:
        if seal_ts_ns is None:
            return False
        if int(row_cutoffs_ns[t_idx]) >= int(seal_ts_ns):
            return True
        return seal_epoch_day is not None and int(se[t_idx]) >= seal_epoch_day

    for ev in qres.accepted_events:
        try:
            ev_mkt = _canonical_market_key(ev.market)
        except ValueError:
            continue
        if ev_mkt != mkt:
            # FM-8: ignore events belonging to other markets
            continue
        scope = classify_event_scope(ev)
        if scope == EventScope.QUARANTINED_AMBIGUOUS:
            continue
        s_idx = assign_causal_session_index_v15(ev, session_epochs=se, market=mkt)
        if s_idx < 0:
            n_out_of_grid += 1
            continue
        if _session_violates_seal(s_idx):
            n_events_blocked_by_row_cutoff += 1
            rejected_row_cutoff.append((ev.event_id, "row_civil_date_violates_modeA_seal"))
            continue
        # P1-18: gate admission strictly against the actual destination row cutoff & seal!
        ok_row, reason_row = check_gate_qm4_causality(
            ev, int(row_cutoffs_ns[s_idx]), seal_ts_ns=seal_ts_ns
        )
        if not ok_row:
            n_events_blocked_by_row_cutoff += 1
            rejected_row_cutoff.append((ev.event_id, reason_row))
            continue

        if scope == EventScope.MACRO_ROOT:
            try:
                ev_itype_m = _resolve_event_instrument_type_key(ev, mkt)
            except ValueError:
                n_events_blocked_by_row_cutoff += 1
                rejected_row_cutoff.append((ev.event_id, "unrecognized_macro_instrument_type"))
                continue
            mc_arr = macro_count_by_itype.setdefault(ev_itype_m, np.zeros(t_len, dtype=np.float64))
            mc_arr[s_idx] += 1.0
            n_mapped_macro += 1
            continue

        # P1-19: strict canonical (market, instrument_type, asset_uid/ticker) resolution —
        # normalizes aliases (EQUITY_CS <-> SINGLE_STOCK_US/CN) before lookup & fails closed
        # on ambiguous ticker reuse when multiple asset_uids share (market, instrument_type, tk)!
        try:
            ev_itype = _resolve_event_instrument_type_key(ev, mkt)
        except ValueError:
            n_events_blocked_by_row_cutoff += 1
            rejected_row_cutoff.append((ev.event_id, "unrecognized_asset_instrument_type"))
            continue
        if ev.asset_uid is not None:
            aid = uid_to_slot.get((mkt, ev_itype, int(ev.asset_uid)))
        else:
            if ev.ticker is None:
                raise RuntimeError(
                    f"Non-macro event {ev.event_id!r} missing both asset_uid and ticker"
                )
            cand_slots = key_to_slots.get((mkt, ev_itype, ev.ticker.strip().upper()))
            if cand_slots is None:
                aid = None
            elif len(cand_slots) > 1:
                n_events_blocked_ambiguous_ticker += 1
                rejected_row_cutoff.append((ev.event_id, "ambiguous_ticker_requires_asset_uid"))
                continue
            else:
                aid = cand_slots[0]
        if aid is None:
            n_out_of_grid += 1
            continue
        by_asset.setdefault(aid, {}).setdefault(s_idx, []).append(ev)
        n_mapped_asset += 1

    rows_by_session: list[list[tuple[int, np.ndarray, int, int]]] = [[] for _ in range(t_len)]
    lam_1 = 0.5
    lam_5 = math.exp(-math.log(2.0) / 5.0)
    lam_21 = math.exp(-math.log(2.0) / 21.0)
    lim = float(smooth_bound)
    carry_max = max(0, int(decay_carry_sessions))
    n_cats = len(qm.QUANTMIND_EVENT_TAXONOMY)
    n_carry_rows_blocked_by_seal = 0

    def _asinh_bound(x: float) -> float:
        if not math.isfinite(x):
            return 0.0
        return float(np.clip(math.asinh(x), -lim, lim))

    for aid in sorted(by_asset):
        sess_map = by_asset[aid]
        event_days = sorted(sess_map)
        if not event_days:
            continue
        asset_macro_arr = macro_count_by_itype.get(itype_list[aid], zero_macro_row)

        burst_ewma = 0.0
        sent_1d = 0.0
        sent_5d = 0.0
        sent_21d = 0.0
        att_5d = 0.0
        att_21d = 0.0
        token_window: deque[tuple[int, set[str]]] = deque()
        token_counts: Counter[str] = Counter()

        idx_ptr = 0
        cur_t = event_days[0]
        last_event_t = -(10**9)

        while idx_ptr < len(event_days) or (cur_t - last_event_t <= carry_max and cur_t < t_len):
            if cur_t >= t_len:
                break
            if _session_violates_seal(cur_t):
                n_carry_rows_blocked_by_seal += 1
                break
            if cur_t - last_event_t > carry_max:
                if idx_ptr >= len(event_days):
                    break
                next_t = event_days[idx_ptr]
                gap = next_t - cur_t
                if gap > 0:
                    burst_ewma *= ewma_decay**gap
                    sent_1d *= lam_1**gap
                    sent_5d *= lam_5**gap
                    sent_21d *= lam_21**gap
                    att_5d *= lam_5**gap
                    att_21d *= lam_21**gap
                cur_t = next_t
                if cur_t >= t_len:
                    break
                if _session_violates_seal(cur_t):
                    n_carry_rows_blocked_by_seal += 1
                    break

            while token_window and cur_t - token_window[0][0] > 21:
                _, old_toks = token_window.popleft()
                for tk_w in old_toks:
                    token_counts[tk_w] -= 1
                    if token_counts[tk_w] <= 0:
                        del token_counts[tk_w]

            day_events: list[CausalNewsEventV15] | None = None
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
                    if ev.is_filing:
                        filing_cnt += 1.0
                    toks = set(_TOKEN_RE.findall(ev.headline.lower()))
                    day_toks.update(toks)
                    for tk_w in toks:
                        total_toks += 1
                        if token_counts.get(tk_w, 0) == 0:
                            novel_hits += 1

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
                disp = _safe_std_fp64(pols, ddof=0) if len(pols) >= 2 else 0.0

                for c_i in range(n_cats):
                    vec[c_i] = _asinh_bound(float(signed_sum[c_i]))
                    vec[n_cats + c_i] = _asinh_bound(math.log1p(max(float(count_sum[c_i]), 0.0)))
                vec[12] = _asinh_bound(net_sent)
                vec[13] = _asinh_bound(burst_val)
                vec[14] = _asinh_bound(cnt_log)
                vec[15] = float(np.clip(novelty, 0.0, 1.0))
                vec[16] = float(np.clip(disp, 0.0, 2.0))
                vec[17] = _asinh_bound(math.log1p(filing_cnt))
                # 5A-P0-4: Channel 18 admits ONLY accredited MACRO_ROOT events in the same
                # (market, instrument_type) scope (NEVER single-stock headlines mentioning
                # "inflation", and NEVER cross-instrument leakage from stocks to ETFs!).
                vec[18] = _asinh_bound(math.log1p(float(asset_macro_arr[cur_t])))
                vec[19] = _asinh_bound(sent_1d)
                vec[20] = _asinh_bound(sent_5d)
                vec[21] = _asinh_bound(sent_21d)
                vec[22] = _asinh_bound(att_5d)
                vec[23] = _asinh_bound(att_21d)
                rows_by_session[cur_t].append((aid, vec, 1, 1))
            else:
                burst_ewma *= ewma_decay
                sent_1d *= lam_1
                sent_5d *= lam_5
                sent_21d *= lam_21
                att_5d *= lam_5
                att_21d *= lam_21
                if att_21d <= 1e-6 and abs(sent_21d) <= 1e-6:
                    cur_t += 1
                    continue
                vec[18] = _asinh_bound(math.log1p(float(asset_macro_arr[cur_t])))
                vec[19] = _asinh_bound(sent_1d)
                vec[20] = _asinh_bound(sent_5d)
                vec[21] = _asinh_bound(sent_21d)
                vec[22] = _asinh_bound(att_5d)
                vec[23] = _asinh_bound(att_21d)
                rows_by_session[cur_t].append((aid, vec, 0, 1))

            cur_t += 1

    indptr = np.zeros(t_len + 1, dtype=np.int64)
    for t in range(t_len):
        indptr[t + 1] = indptr[t] + len(rows_by_session[t])
    nnz = int(indptr[-1])
    aids = np.empty(nnz, dtype=np.int32)
    auids = np.empty(nnz, dtype=np.int64)
    feats = np.empty((nnz, QUANTMIND_V2_NUM_FEATURES), dtype=np.float32)
    mask = np.zeros((nnz, 2), dtype=np.uint8)
    pos = 0
    max_emitted_cutoff: int | None = None
    for t in range(t_len):
        if rows_by_session[t]:
            c_t = int(row_cutoffs_ns[t])
            if _session_violates_seal(t):
                raise RuntimeError(
                    f"QuantMind V15 Mode A seal violated at session {t}: "
                    f"cutoff={c_t}, epoch={int(se[t])}, seal_ts_ns={seal_ts_ns}"
                )
            if max_emitted_cutoff is None or c_t > max_emitted_cutoff:
                max_emitted_cutoff = c_t
        for aid, vec, m_ev, m_carry in rows_by_session[t]:
            aids[pos] = aid
            auids[pos] = slot_uids[int(aid)]
            feats[pos] = vec
            mask[pos, 0] = m_ev
            mask[pos, 1] = m_carry
            pos += 1

    stats: dict[str, Any] = {
        "market": mkt,
        "n_sessions": t_len,
        "n_assets": len(tick_list),
        "nnz": nnz,
        "mask_shape": [2],
        "n_event_day_rows": int((mask[:, 0] == 1).sum()) if nnz else 0,
        "n_carry_only_rows": int(((mask[:, 0] == 0) & (mask[:, 1] == 1)).sum()) if nnz else 0,
        "n_mapped_asset": n_mapped_asset,
        "n_mapped_macro": n_mapped_macro,
        "n_out_of_grid": n_out_of_grid,
        "n_events_blocked_by_row_cutoff": n_events_blocked_by_row_cutoff,
        "n_events_blocked_ambiguous_ticker": n_events_blocked_ambiguous_ticker,
        "n_carry_rows_blocked_by_seal": n_carry_rows_blocked_by_seal,
        "rejected_row_cutoff": rejected_row_cutoff,
        "max_emitted_row_cutoff_ts_ns": max_emitted_cutoff,
        "catalog_instrument_types": list(itype_list),
        "catalog_asset_uids": list(slot_uids),
        "accounting": dict(qres.accounting),
    }
    return (
        QuantMindV15CSR(
            indptr=indptr,
            asset_ids=aids,
            features=feats,
            mask=mask,
            stats=stats,
            asset_uids=auids,
        ),
        qres,
    )


def summarize_saturation_stats(
    z_scaled: np.ndarray,
    mask: np.ndarray,
    *,
    raw_features: np.ndarray | None = None,
    sat_threshold: float = 8.0,
) -> dict[str, Any]:
    """Compute Gate_QM_3 anti-collapse & saturation diagnostics on scaled features."""
    z = np.asarray(z_scaled, dtype=np.float64)
    m = np.asarray(mask, dtype=np.uint8)
    raw = None if raw_features is None else np.asarray(raw_features, dtype=np.float64)
    sat_rate_all = float(np.mean(np.abs(z) >= sat_threshold - 1e-6)) if z.size else 0.0
    per_ch_sat: dict[str, float] = {}
    per_ch_iqr: dict[str, float] = {}
    for ch, name in enumerate(QUANTMIND_V2_FEATURE_NAMES):
        if ch < 18:
            sel = m[:, 0] > 0
            iqr_sel = sel
        elif ch == 18:
            ref_c = raw[:, ch] if raw is not None else z[:, ch]
            sel = np.abs(ref_c) > 1e-6
            iqr_sel = sel
        else:
            # Saturation measured across ALL carry rows (proving zero tail blow-up!),
            # while active dispersion IQR is measured strictly on active event/non-vanishing rows
            # (using raw |x| > 1e-3 when available, or event_day_mask == 1).
            sel = m[:, 1] > 0
            if raw is not None:
                iqr_sel = (m[:, 1] > 0) & (np.abs(raw[:, ch]) > 1e-3)
            else:
                iqr_sel = m[:, 0] > 0
        vals = z[sel, ch]
        iqr_vals = z[iqr_sel, ch]
        if vals.size:
            per_ch_sat[name] = float(np.mean(np.abs(vals) >= sat_threshold - 1e-6))
        else:
            per_ch_sat[name] = 0.0
        if iqr_vals.size:
            q25, q75 = np.quantile(iqr_vals, [0.25, 0.75])
            per_ch_iqr[name] = float(q75 - q25)
        else:
            per_ch_iqr[name] = 0.0
    return {
        "overall_saturation_rate": sat_rate_all,
        "max_channel_saturation_rate": max(per_ch_sat.values(), default=0.0),
        "ch19_saturation_rate": per_ch_sat.get("qm_decay_sentiment_1d", 0.0),
        "ch20_saturation_rate": per_ch_sat.get("qm_decay_sentiment_5d", 0.0),
        "per_channel_saturation": per_ch_sat,
        "per_channel_active_iqr": per_ch_iqr,
    }


def quarantine_legacy_event_bucket(
    session_events: Mapping[int, Sequence[Any]],
    *,
    cap: int = 100,
    max_fanout_tickers: int = 5,
    protected_sources: frozenset[str] = PRIMARY_PROTECTED_SOURCES,
) -> tuple[dict[int, list[Any]], int, int]:
    """Strictly online / causal source-scoped quarantine helper for legacy buckets (8A-P2-5).

    Preserves 100% of protected primary events (Benzinga, SEC 8-K, earnings, CNINFO, FOMC)
    and processes non-protected scraper events strictly chronologically by arrival timestamp
    (``timestamp_us`` / ``effective_visible_ts_ns``), quarantining ONLY subsequent copies once
    cross-asset fan-out exceeds ``max_fanout_tickers`` or per-``(asset, source)`` count hits
    ``cap`` (NEVER retroactively reversing earlier admitted copies!).

    Returns ``(kept_by_asset, n_quarantined, n_primaries_preserved_in_flood_cells)``.
    """
    prot_by_aid: dict[int, list[Any]] = {}
    sec_stream: list[tuple[int, int, int, str, Any]] = []
    n_quarantined = 0
    n_primaries_preserved_in_flood = 0
    seq_i = 0

    for aid, evs in session_events.items():
        was_over_cap = len(evs) > cap
        for ev in evs:
            src = str(getattr(ev, "source", "")).strip().lower()
            is_prot = bool(getattr(ev, "is_filing", False) or src in protected_sources)
            if is_prot:
                prot_by_aid.setdefault(aid, []).append(ev)
                if was_over_cap:
                    n_primaries_preserved_in_flood += 1
            else:
                ts_ord = int(
                    getattr(
                        ev,
                        "timestamp_us",
                        getattr(ev, "effective_visible_ts_ns", getattr(ev, "pub_ts_ns", 0)),
                    )
                )
                sec_stream.append((ts_ord, aid, seq_i, src, ev))
                seq_i += 1

    # Online chronological pass (ZERO retroactive reversal when later tickers arrive!)
    sec_stream.sort(key=lambda item: (item[0], item[1], item[2]))
    hl_seen_aids: dict[str, set[int]] = {}
    seen_nh_by_aid_src: dict[tuple[int, str], set[str]] = {}
    kept_cnt_by_aid_src: dict[tuple[int, str], int] = {}
    sec_kept_by_aid: dict[int, list[Any]] = {}

    for _ts, aid, _seq, src, ev in sec_stream:
        nh = normalize_headline(getattr(ev, "headline", ""))
        seen_aids = hl_seen_aids.setdefault(nh, set())
        if aid not in seen_aids and len(seen_aids) >= max_fanout_tickers:
            n_quarantined += 1
            continue
        seen_aids.add(aid)

        key_as = (aid, src)
        seen_nh = seen_nh_by_aid_src.setdefault(key_as, set())
        cur_cnt = kept_cnt_by_aid_src.get(key_as, 0)
        if nh in seen_nh or cur_cnt >= cap:
            n_quarantined += 1
            continue
        seen_nh.add(nh)
        kept_cnt_by_aid_src[key_as] = cur_cnt + 1
        sec_kept_by_aid.setdefault(aid, []).append(ev)

    kept_by_asset: dict[int, list[Any]] = {}
    for aid in session_events:
        combined = prot_by_aid.get(aid, []) + sec_kept_by_aid.get(aid, [])
        if combined:
            kept_by_asset[aid] = combined

    return kept_by_asset, n_quarantined, n_primaries_preserved_in_flood


__all__ = [
    "ACCREDITED_MACRO_SOURCES",
    "CausalNewsEventV15",
    "EventScope",
    "PRIMARY_PROTECTED_SOURCES",
    "QuantMindAsinhScalerV15",
    "QuantMindV15CSR",
    "QuarantineResult",
    "SEAL_TS_NS",
    "SECONDARY_SCRAPER_SOURCES",
    "SO_A_PADDING_ASSET_UID",
    "TimestampPrecision",
    "assign_causal_session_index_v15",
    "check_gate_qm4_causality",
    "classify_event_scope",
    "compute_event_asset_uid",
    "compute_quantmind_causal_v15_csr",
    "compute_session_decision_cutoffs_ns",
    "filter_and_quarantine_events_causal",
    "fit_quantmind_v15_asinh_scaler",
    "hamming_distance_64",
    "headline_blake2b_64",
    "is_accredited_macro_event",
    "is_primary_protected_source",
    "normalize_headline",
    "quarantine_legacy_event_bucket",
    "simhash_64",
    "summarize_saturation_stats",
]
