"""Causal QuantMind news block on the V13 panel grid (``blocks/{MKT}/quantmind``).

Deterministic pipeline, no LLM and no network:

    real, timestamped news rows of the pre-2024 dataset edition
      -> ``RealNewsEvent``   one source row, tagged with at most one panel ticker
      -> ``NewsRecord``      validated QuantMind card with a deterministic UUID5 identifier
      -> ``CausalQuantMindKnowledgeIndex(strictly_pre_2024=True)``
      -> ``extract_causal_news_factor_enrichment`` on the exact panel grid (module unchanged)
      -> ``features.npy`` [T, N, 14] float32 and ``mask.npy`` [T, N] uint8

Alignment, exactly as the extractor implements it: an event is first attached to the first
weekday whose market close (16:00 America/New_York, 15:00 Asia/Shanghai) is still ahead of it,
the grid then moves that day to the first real session on or after it, and the features land one
session later. Row ``t`` therefore only holds news published before the close of session
``t - 1``: news printed during session ``t`` reaches ``t + 1``, news printed after that close
(or before the next open, or on a weekend) reaches ``t + 2``. A date-only stamp (midnight UTC
in the US feed, midnight Shanghai in the CN feed) reaches the first session after its date when
that date is a session, and the second one when it is a weekend day or a market holiday.

Cells without a real event are exact zeros with mask 0. Nothing is filled, carried or imputed.
Events of tickers outside the panel are never passed to the extractor, because its market-wide
rule would broadcast them to every asset whenever their headline matches the macro vocabulary.

The extractor works column by column (sums, the mask and the burst recursion of an asset only
read that asset's events), so the grid can be processed in groups of assets with bounded memory
and a result that is bit-identical to a single pass; ``compute_block`` and the tests rely on it.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import multiprocessing
import os
import resource
import time
import uuid
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads

from mars_titan.data import quantmind_knowledge_enrichment_v11 as qm
from mars_titan.data.crypto_context_v13 import (
    BLOCK_SCHEMA_VERSION,
    PRE_2024_EPOCH_DAY,
    SealViolationError,
    assert_pre2024_days,
    epoch_day_to_iso,
    refuse_sealed_path,
    sha256_file,
)

__all__ = [
    "BLOCK_NAME",
    "CAUSAL_SHIFT_SESSIONS",
    "CN_RATING_SENTIMENT",
    "DEFAULT_SOURCES",
    "FEATURE_NAMES",
    "MARKET_WIDE_SOURCES",
    "PRE_2024_CUTOFF_US",
    "SOURCE_SPECS",
    "BlockArrays",
    "PanelGrid",
    "RealNewsEvent",
    "SourceSpec",
    "apply_active_gate",
    "assert_events_sealed",
    "build_causal_index",
    "build_news_record",
    "compute_block",
    "coverage_by_year_cells",
    "finalize_quantmind_block",
    "load_market_events",
    "load_panel_grid",
    "materialize_quantmind_block",
    "read_parquet_pre2024",
    "route_events",
    "seal_cutoff_us",
    "split_asset_groups",
    "summarize_events",
    "validate_records_with_bridge",
]

BLOCK_NAME: str = "quantmind"
FEATURE_NAMES: tuple[str, ...] = tuple(qm.ENRICHMENT_FEATURE_NAMES)
CAUSAL_SHIFT_SESSIONS: int = 1
US_PER_DAY: int = 86_400_000_000
PRE_2024_CUTOFF_US: int = PRE_2024_EPOCH_DAY * US_PER_DAY  # 2024-01-01T00:00:00Z in microseconds
EPOCH_UTC: dt.datetime = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
RECORD_NAMESPACE: uuid.UUID = uuid.uuid5(uuid.NAMESPACE_URL, "mars-titan/quantmind_block_v13")
MARKET_TZ: dict[str, str] = {"US": "America/New_York", "CN": "Asia/Shanghai"}
MARKET_CLOSE_MINUTE: dict[str, int] = {"US": 16 * 60, "CN": 15 * 60}

_STATE = Path.home() / ".local" / "state" / "mars-titan"
DEFAULT_OUT_ROOT: Path = _STATE / "dataset_v13_launch"
DEFAULT_NEWS_DATASET: Path = _STATE / "dataset_v10_moderno_2000_2023"
_READ_ONLY_PREFIXES: tuple[str, ...] = (
    str(Path.home() / ".gemini"),
    str(_STATE / "multiframe_market_lake_v10"),
    str(_STATE / "dataset_v10_"),
    str(_STATE / "dataset_v11_crypto_24x7_pre2024"),
    "/home/gonzalo/.local/state/mars-titan",
)


@dataclass(frozen=True)
class SourceSpec:
    """How one real news source is written as a QuantMind ``News`` card."""

    name: str
    market: str
    event_type: str
    source_kind: str
    entity_tagged: bool
    description: str

    @property
    def tags(self) -> tuple[str, ...]:
        return (f"src:{self.name}",)


SOURCE_SPECS: dict[str, SourceSpec] = {
    "us_fnspid": SourceSpec(
        name="us_fnspid",
        market="US",
        event_type="press_article",
        source_kind="local",
        entity_tagged=True,
        description="FNSPID press articles tagged with a ticker (title; mostly date-only stamps)",
    ),
    "us_earnings_call": SourceSpec(
        name="us_earnings_call",
        market="US",
        event_type="earnings_call",
        source_kind="transcript",
        entity_tagged=True,
        description="S&P 500 earnings call transcripts (ticker, quarter, call time in New York)",
    ),
    "us_wire_bloomberg": SourceSpec(
        name="us_wire_bloomberg",
        market="US",
        event_type="wire_article",
        source_kind="http",
        entity_tagged=False,
        description="Bloomberg wire 2006-2013 (headline, time; no ticker tag)",
    ),
    "us_wire_reuters": SourceSpec(
        name="us_wire_reuters",
        market="US",
        event_type="wire_article",
        source_kind="http",
        entity_tagged=False,
        description="Reuters wire 2006-2013 (headline, time; no ticker tag)",
    ),
    "cn_broker_research": SourceSpec(
        name="cn_broker_research",
        market="CN",
        event_type="broker_research_report",
        source_kind="local",
        entity_tagged=True,
        description="Eastmoney broker research reports (title, rating, broker; date-only)",
    ),
}
DEFAULT_SOURCES: dict[str, tuple[str, ...]] = {
    "US": ("us_fnspid", "us_earnings_call"),
    "CN": ("cn_broker_research",),
}
MARKET_WIDE_SOURCES: dict[str, tuple[str, ...]] = {
    "US": ("us_wire_bloomberg", "us_wire_reuters"),
    "CN": (),
}

# The analyst rating of a broker report is the source's own explicit stance.
CN_RATING_SENTIMENT: dict[str, str] = {
    "买入": "positive",
    "增持": "positive",
    "强烈推荐": "positive",
    "推荐": "positive",
    "谨慎推荐": "positive",
    "审慎推荐": "positive",
    "谨慎买入": "positive",
    "谨慎增持": "positive",
    "BUY": "positive",
    "持有": "neutral",
    "中性": "neutral",
    "HOLD": "neutral",
    "": "neutral",
    "卖出": "negative",
    "减持": "negative",
    "回避": "negative",
    "沽出": "negative",
    "SELL": "negative",
}


@dataclass(frozen=True, slots=True)
class RealNewsEvent:
    """One real news row: where it comes from, when it was published and what it says."""

    source: str
    key: str
    timestamp_us: int
    headline: str
    ticker: str | None = None
    sentiment: str = "neutral"


@dataclass(frozen=True)
class PanelGrid:
    """Sessions and asset order of one market panel."""

    market: str
    session_epochs: np.ndarray  # int64 [T], days since 1970-01-01
    tickers: tuple[str, ...]
    tickers_sha256: str
    session_epochs_sha256: str
    source_dir: str


@dataclass
class BlockArrays:
    features: np.ndarray  # float32 [T, N, 14]
    mask: np.ndarray  # bool [T, N]
    info: dict[str, Any]


# ---------------------------------------------------------------------------
# Seal, grid and small helpers
# ---------------------------------------------------------------------------


def _log(message: str) -> None:
    print(f"[v13-quantmind {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _utc_now() -> str:
    return dt.datetime.now(tz=dt.UTC).isoformat(timespec="seconds")


def _rss_mb() -> float:
    with open("/proc/self/statm", encoding="ascii") as fh:
        pages = int(fh.read().split()[1])
    return round(pages * os.sysconf("SC_PAGE_SIZE") / 2**20, 1)


def _peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)


def _refuse_read_only(path: Path) -> Path:
    resolved = str(Path(path).resolve())
    refuse_sealed_path(resolved)
    for prefix in _READ_ONLY_PREFIXES:
        if resolved.startswith(prefix):
            raise PermissionError(f"refusing to write inside a read-only data root: {path}")
    return Path(path)


def _normalize_market(market: str) -> str:
    mkt = str(market).strip().upper()
    if mkt not in MARKET_TZ:
        raise ValueError(f"unsupported market {market!r}; expected one of {sorted(MARKET_TZ)}")
    return mkt


def seal_cutoff_us(market: str) -> int:
    """First sealed instant in microseconds: 2024-01-01 00:00 in UTC or at the exchange.

    Whichever comes first is used, so a Shanghai report dated 2024-01-01 (16:00 UTC of the day
    before) is already sealed.
    """
    local = dt.datetime(2024, 1, 1, tzinfo=ZoneInfo(MARKET_TZ[_normalize_market(market)]))
    return min(PRE_2024_CUTOFF_US, (local - EPOCH_UTC) // dt.timedelta(microseconds=1))


def assert_events_sealed(events: Iterable[RealNewsEvent], market: str) -> None:
    """Fail closed if any event is stamped on or after the 2024 seal of its market."""
    cutoff = seal_cutoff_us(market)
    for event in events:
        if int(event.timestamp_us) >= cutoff:
            raise SealViolationError(
                f"2024 seal violation: event {event.source}:{event.key} is stamped on or after "
                f"2024-01-01 ({market})"
            )


def validate_grid(session_epochs: np.ndarray | Sequence[int], tickers: Sequence[str]) -> np.ndarray:
    """Return the sessions as int64 after the calendar, seal and asset-name checks."""
    se = np.asarray(session_epochs)
    if se.ndim != 1 or se.size == 0:
        raise ValueError(f"session epochs must be a non-empty 1-D array; got shape {se.shape}")
    se = se.astype(np.int64)
    if se.size > 1 and bool(np.any(np.diff(se) <= 0)):
        raise ValueError("session epochs must be strictly increasing")
    assert_pre2024_days(se, "panel session epochs")
    names = [str(t) for t in tickers]
    if not names:
        raise ValueError("the panel has no tickers")
    canon = [t.strip().upper() for t in names]
    if canon != names:
        raise ValueError("panel tickers must be upper-case without surrounding blanks")
    if len(set(canon)) != len(canon):
        raise ValueError("panel tickers must be unique")
    return se


def load_panel_grid(panel_dir: Path | str, market: str) -> PanelGrid:
    """Read ``session_epochs.npy`` and ``tickers.json`` of one market panel (fail closed)."""
    root = refuse_sealed_path(panel_dir)
    mkt = _normalize_market(market)
    raw = (root / "tickers.json").read_bytes()
    tickers = tuple(str(t) for t in json.loads(raw.decode("utf-8")))
    epochs = validate_grid(np.load(root / "session_epochs.npy", allow_pickle=False), tickers)
    return PanelGrid(
        market=mkt,
        session_epochs=epochs,
        tickers=tickers,
        tickers_sha256=hashlib.sha256(raw).hexdigest(),
        session_epochs_sha256=hashlib.sha256(epochs.astype("<i8").tobytes()).hexdigest(),
        source_dir=str(root),
    )


def split_asset_groups(n_assets: int, n_groups: int) -> list[tuple[int, int]]:
    """Contiguous column ranges ``[lo, hi)`` covering ``n_assets`` in at most ``n_groups`` parts."""
    if n_assets < 1:
        raise ValueError("n_assets must be positive")
    parts = max(1, min(int(n_groups), int(n_assets)))
    edges = np.linspace(0, n_assets, parts + 1).round().astype(np.int64)
    return [(int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi > lo]


# ---------------------------------------------------------------------------
# Real news sources (pre-2024 edition; fail closed on anything later)
# ---------------------------------------------------------------------------


def read_parquet_pre2024(
    paths: Path | str | Sequence[Path | str],
    columns: Sequence[str],
    *,
    ts_column: str = "timestamp_utc",
    tickers: Sequence[str] | None = None,
    ticker_column: str = "ticker",
    cutoff_us: int = PRE_2024_CUTOFF_US,
) -> tuple[pa.Table, np.ndarray, dict[str, int]]:
    """Read news rows dated before 2024 and return ``(table, timestamp_us, counts)``.

    The files must belong to the pre-2024 edition: a single row stamped on or after the seal
    (``cutoff_us``: 2024-01-01T00:00:00Z, or earlier when the market starts 2024 before UTC)
    raises ``SealViolationError`` before any other column is read. The scan still carries the
    seal as a filter, and the rows that come back are checked once more.
    """
    files = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else list(paths))]
    if not files:
        raise FileNotFoundError("no parquet file to read")
    for p in files:
        refuse_sealed_path(p)
        if p.stem.isdigit() and len(p.stem) == 4 and int(p.stem) >= 2024:
            raise SealViolationError(f"refusing to open a post-2023 year file: {p}")
    dataset = pads.dataset([str(p) for p in files], format="parquet")
    ts_type = dataset.schema.field(ts_column).type
    if not pa.types.is_timestamp(ts_type) or ts_type.tz is None:
        raise ValueError(f"{ts_column} must be a timezone-aware timestamp; got {ts_type}")
    seal_us = min(int(cutoff_us), PRE_2024_CUTOFF_US)
    cutoff = pa.scalar(EPOCH_UTC + dt.timedelta(microseconds=seal_us), type=ts_type)
    field = pc.field(ts_column)
    n_post = int(dataset.count_rows(filter=field >= cutoff))
    if n_post:
        raise SealViolationError(
            f"2024 seal violation: {n_post} rows stamped >= 2024-01-01 in {files[0].parent}"
        )
    n_null = int(dataset.count_rows(filter=field.is_null()))
    keep = field < cutoff
    if tickers is not None:
        keep = keep & pc.field(ticker_column).isin(pa.array(list(tickers), type=pa.string()))
    table = dataset.to_table(columns=[*columns, ts_column], filter=keep)
    stamps = pc.cast(table[ts_column], pa.timestamp("us", tz="UTC"), safe=False)
    ts_us = np.asarray(pc.cast(stamps, pa.int64()).to_numpy(), dtype=np.int64)
    if ts_us.size and int(ts_us.max()) >= seal_us:
        raise SealViolationError("2024 seal violation after the read filter")
    return table.drop_columns([ts_column]), ts_us, {"rows": int(ts_us.size), "null_ts": n_null}


def _strings(table: pa.Table, name: str) -> list[str]:
    return ["" if v is None else str(v) for v in table[name].to_pylist()]


def _load_us_fnspid(
    news_dir: Path, tickers: Sequence[str] | None, cutoff_us: int
) -> tuple[list[RealNewsEvent], dict[str, Any]]:
    root = news_dir / "fnspid_news"
    files = sorted(
        p
        for p in root.glob("*.parquet")
        if p.stem.isdigit() and len(p.stem) == 4 and int(p.stem) <= 2023
    )
    table, ts_us, counts = read_parquet_pre2024(
        files, ["ticker", "title", "title_hash"], tickers=tickers, cutoff_us=cutoff_us
    )
    tick, title, thash = (
        _strings(table, "ticker"),
        _strings(table, "title"),
        _strings(table, "title_hash"),
    )
    events = [
        RealNewsEvent("us_fnspid", f"{tk}|{int(ts)}|{th}", int(ts), ti.strip(), tk)
        for tk, ts, ti, th in zip(tick, ts_us.tolist(), title, thash, strict=True)
    ]
    return events, {**counts, "files": [str(p) for p in files]}


def _load_us_earnings_calls(
    news_dir: Path, tickers: Sequence[str] | None, cutoff_us: int
) -> tuple[list[RealNewsEvent], dict[str, Any]]:
    path = news_dir / "earnings_transcripts" / "sp500_earnings_transcripts.parquet"
    table, ts_us, counts = read_parquet_pre2024(
        path, ["ticker", "quarter", "year", "company_name"], tickers=tickers, cutoff_us=cutoff_us
    )
    tick, name = _strings(table, "ticker"), _strings(table, "company_name")
    quarter, year = table["quarter"].to_pylist(), table["year"].to_pylist()
    events = []
    for tk, ts, nm, qq, yy in zip(tick, ts_us.tolist(), name, quarter, year, strict=True):
        label = f"Q{int(qq)} {int(yy)}" if qq is not None and yy is not None else ""
        headline = " ".join(
            part for part in (nm.strip(), label, "earnings call transcript") if part
        )
        events.append(
            RealNewsEvent("us_earnings_call", f"{tk}|{label}|{int(ts)}", int(ts), headline, tk)
        )
    return events, {**counts, "files": [str(path)]}


def _load_us_wire(
    news_dir: Path, source: str, file_name: str, cutoff_us: int
) -> tuple[list[RealNewsEvent], dict[str, Any]]:
    path = news_dir / "institutional_wires" / file_name
    table, ts_us, counts = read_parquet_pre2024(path, ["Headline", "Link"], cutoff_us=cutoff_us)
    head, link = _strings(table, "Headline"), _strings(table, "Link")
    events = [
        RealNewsEvent(source, f"{int(ts)}|{ln.strip() or hd.strip()}", int(ts), hd.strip(), None)
        for ts, hd, ln in zip(ts_us.tolist(), head, link, strict=True)
    ]
    return events, {**counts, "files": [str(path)]}


def _load_cn_broker_research(
    news_dir: Path, tickers: Sequence[str] | None, cutoff_us: int
) -> tuple[list[RealNewsEvent], dict[str, Any]]:
    path = news_dir / "cn_broker_research" / "eastmoney_broker_reports_810.parquet"
    table, ts_us, counts = read_parquet_pre2024(
        path, ["ticker", "title", "rating", "info_code"], tickers=tickers, cutoff_us=cutoff_us
    )
    tick, title = _strings(table, "ticker"), _strings(table, "title")
    rating, code = _strings(table, "rating"), _strings(table, "info_code")
    unmapped: Counter[str] = Counter()
    events = []
    for tk, ts, ti, rt, cd in zip(tick, ts_us.tolist(), title, rating, code, strict=True):
        label = rt.strip()
        sentiment = CN_RATING_SENTIMENT.get(label)
        if sentiment is None:
            unmapped[label] += 1
            sentiment = "neutral"
        events.append(
            RealNewsEvent("cn_broker_research", f"{tk}|{cd}", int(ts), ti.strip(), tk, sentiment)
        )
    return events, {**counts, "files": [str(path)], "unmapped_ratings": dict(unmapped)}


def load_market_events(
    market: str,
    news_dir: Path | str,
    *,
    sources: Sequence[str] | None = None,
    tickers: Sequence[str] | None = None,
    max_events_per_ticker_day: int | None = None,
) -> tuple[list[RealNewsEvent], dict[str, Any]]:
    """Load the real events of one market, cleaned and in a deterministic order.

    ``tickers`` restricts ticker-tagged sources at read time (asset-group runs). Rows with an
    empty headline or a repeated key are dropped and counted. ``max_events_per_ticker_day`` is a
    hygiene guard: when one ticker receives more articles than that on a single UTC day the feed
    is attaching generic market news to it, so that whole (ticker, day) group is dropped.
    """
    mkt = _normalize_market(market)
    root = refuse_sealed_path(news_dir)
    names = tuple(DEFAULT_SOURCES[mkt] if sources is None else sources)
    cutoff = seal_cutoff_us(mkt)
    events: list[RealNewsEvent] = []
    stats: dict[str, Any] = {}
    for name in names:
        spec = SOURCE_SPECS[name]
        if spec.market != mkt:
            raise ValueError(f"source {name} belongs to {spec.market}, not {mkt}")
        if name == "us_fnspid":
            rows, info = _load_us_fnspid(root, tickers, cutoff)
        elif name == "us_earnings_call":
            rows, info = _load_us_earnings_calls(root, tickers, cutoff)
        elif name == "us_wire_bloomberg":
            rows, info = _load_us_wire(root, name, "bloomberg_2006_2013.parquet", cutoff)
        elif name == "us_wire_reuters":
            rows, info = _load_us_wire(root, name, "reuters_2006_2013.parquet", cutoff)
        else:
            rows, info = _load_cn_broker_research(root, tickers, cutoff)
        kept, clean = _clean_source_events(rows, max_events_per_ticker_day)
        stats[name] = {**info, **clean}
        events.extend(kept)
    events.sort(key=lambda ev: (ev.timestamp_us, ev.source, ev.key))
    return events, stats


def _clean_source_events(
    rows: list[RealNewsEvent], max_events_per_ticker_day: int | None
) -> tuple[list[RealNewsEvent], dict[str, int]]:
    seen: set[str] = set()
    kept: list[RealNewsEvent] = []
    n_empty = n_dup = 0
    for ev in rows:
        if not ev.headline:
            n_empty += 1
        elif ev.key in seen:
            n_dup += 1
        else:
            seen.add(ev.key)
            kept.append(ev)
    n_flood_events = n_flood_groups = 0
    if max_events_per_ticker_day is not None:
        per_day = Counter((ev.ticker, ev.timestamp_us // US_PER_DAY) for ev in kept if ev.ticker)
        flooded = {key for key, n in per_day.items() if n > int(max_events_per_ticker_day)}
        if flooded:
            n_flood_groups = len(flooded)
            before = len(kept)
            kept = [
                ev
                for ev in kept
                if not ev.ticker or (ev.ticker, ev.timestamp_us // US_PER_DAY) not in flooded
            ]
            n_flood_events = before - len(kept)
    return kept, {
        "events": len(kept),
        "dropped_empty_headline": n_empty,
        "dropped_duplicate_key": n_dup,
        "dropped_flood_events": n_flood_events,
        "dropped_flood_ticker_days": n_flood_groups,
    }


# ---------------------------------------------------------------------------
# Events -> validated records -> causal index -> extractor
# ---------------------------------------------------------------------------


def build_news_record(event: RealNewsEvent) -> qm.NewsRecord:
    """Validated QuantMind news card of one real event (deterministic identifier)."""
    spec = SOURCE_SPECS[event.source]
    stamp = EPOCH_UTC + dt.timedelta(microseconds=int(event.timestamp_us))
    return qm.NewsRecord(
        as_of=stamp,
        timestamp=stamp,
        source=qm.SourceRefRecord(kind=spec.source_kind, uri=f"{event.source}:{event.key}"),  # type: ignore[arg-type]
        headline=event.headline,
        event_type=spec.event_type,
        entities=(event.ticker,) if event.ticker else (),
        sentiment=event.sentiment,  # type: ignore[arg-type]
        tags=spec.tags,
        record_id=str(uuid.uuid5(RECORD_NAMESPACE, f"{event.source}|{event.key}")),
    )


def build_causal_index(events: Iterable[RealNewsEvent]) -> qm.CausalQuantMindKnowledgeIndex:
    """Ingest every event into a sealed index; a post-2023 event or a repeated key raises."""
    index = qm.CausalQuantMindKnowledgeIndex(strictly_pre_2024=True)
    n_events = 0
    for event in events:
        index.ingest(build_news_record(event))
        n_events += 1
    if len(index) != n_events:
        raise ValueError(f"{n_events - len(index)} events share a key with another event")
    return index


def route_events(events: Sequence[RealNewsEvent], tickers: Sequence[str]) -> list[RealNewsEvent]:
    """Events that concern ``tickers``: their own plus the ones without a ticker (order kept)."""
    wanted = {str(t).strip().upper() for t in tickers}
    return [ev for ev in events if ev.ticker is None or ev.ticker.strip().upper() in wanted]


def _extract(
    events: Sequence[RealNewsEvent],
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    market: str,
) -> tuple[qm.CausalNewsFactorEnrichmentResult, qm.CausalQuantMindKnowledgeIndex]:
    index = build_causal_index(events)
    result = qm.extract_causal_news_factor_enrichment(
        index,
        session_epoch_days=session_epochs,
        asset_ids=tickers,
        market=market,  # type: ignore[arg-type]
        causal_shift_sessions=CAUSAL_SHIFT_SESSIONS,
        strictly_pre_2024=True,
        on_post_cutoff="raise",
    )
    return result, index


def compute_block(
    events: Sequence[RealNewsEvent],
    *,
    session_epochs: np.ndarray | Sequence[int],
    tickers: Sequence[str],
    market: str,
    n_groups: int = 1,
) -> BlockArrays:
    """Features [T, N, 14] and mask [T, N] of the given events on the given grid.

    ``n_groups > 1`` runs the extractor once per contiguous group of assets; the output is
    bit-identical to ``n_groups = 1``. Events of tickers outside the grid are dropped first.
    """
    mkt = _normalize_market(market)
    se = validate_grid(session_epochs, tickers)
    names = tuple(str(t) for t in tickers)
    assert_events_sealed(events, mkt)
    ordered = sorted(events, key=lambda ev: (ev.timestamp_us, ev.source, ev.key))
    usable = route_events(ordered, names)
    features = np.zeros((se.size, len(names), len(FEATURE_NAMES)), dtype=np.float32)
    mask = np.zeros((se.size, len(names)), dtype=bool)
    groups: list[dict[str, Any]] = []
    for lo, hi in split_asset_groups(len(names), n_groups):
        sub = usable if n_groups <= 1 else route_events(usable, names[lo:hi])
        result, index = _extract(sub, se, names[lo:hi], mkt)
        features[:, lo:hi, :] = result.features
        mask[:, lo:hi] = result.observed_mask
        groups.append(
            {
                "columns": [lo, hi],
                "index_sha256": index.index_sha256,
                "provenance_sha256": result.provenance_sha256,
                **{k: result.metadata[k] for k in _EXTRACTOR_COUNT_KEYS},
            }
        )
    info = {
        "market": mkt,
        "n_events_given": len(events),
        "n_events_off_grid_ticker": len(events) - len(usable),
        "n_events_used": len(usable),
        "groups": groups,
    }
    return BlockArrays(features=features, mask=mask, info=info)


_EXTRACTOR_COUNT_KEYS: tuple[str, ...] = (
    "n_events_ingested",
    "n_events_mapped",
    "n_events_dropped_post_cutoff",
    "n_events_dropped_out_of_range",
    "observed_cells",
)


def apply_active_gate(features: np.ndarray, mask: np.ndarray, active: np.ndarray) -> int:
    """Zero, in place, the cells whose asset is not in the panel that session; return how many."""
    act = np.asarray(active, dtype=bool)
    if act.shape != mask.shape:
        raise ValueError(f"active mask {act.shape} does not match the block mask {mask.shape}")
    off = np.asarray(mask, dtype=bool) & ~act
    n_off = int(off.sum())
    if n_off:
        features[off] = 0.0
        mask[off] = False
    return n_off


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def _years_of_us(timestamp_us: np.ndarray) -> np.ndarray:
    days = (np.asarray(timestamp_us, dtype=np.int64) // US_PER_DAY).astype("datetime64[D]")
    return days.astype("datetime64[Y]").astype(np.int64) + 1970


def _timing_classes(timestamp_us: np.ndarray, market: str) -> np.ndarray:
    """Per event: date_only, weekend, pre_open, session or post_close (exchange local time)."""
    import pandas as pd

    ts = np.asarray(timestamp_us, dtype=np.int64)
    out = np.full(ts.shape, "session", dtype=object)
    if ts.size == 0:
        return out
    local = pd.to_datetime(ts, unit="us", utc=True).tz_convert(MARKET_TZ[market])
    minute = np.asarray(local.hour * 60 + local.minute)
    weekday = np.asarray(local.weekday)
    out[minute < 570] = "pre_open"
    out[minute >= MARKET_CLOSE_MINUTE[market]] = "post_close"
    out[weekday >= 5] = "weekend"
    local_midnight = (minute == 0) & (np.asarray(local.second) == 0)
    out[(ts % US_PER_DAY == 0) | local_midnight] = "date_only"
    return out


def summarize_events(events: Sequence[RealNewsEvent], market: str) -> dict[str, Any]:
    """Counts by publication year: events per source, taxonomy category, tone and timing."""
    mkt = _normalize_market(market)
    by_source: dict[str, Counter[int]] = {}
    by_category: dict[str, Counter[int]] = {c: Counter() for c in qm.QUANTMIND_EVENT_TAXONOMY}
    no_category: Counter[int] = Counter()
    tone: dict[str, Counter[int]] = {k: Counter() for k in ("positive", "negative", "zero")}
    sentiment: Counter[str] = Counter()
    if not events:
        return {"n_events": 0}
    ts = np.fromiter((ev.timestamp_us for ev in events), dtype=np.int64, count=len(events))
    years = _years_of_us(ts).tolist()
    cache: dict[tuple[str, str], tuple[tuple[str, ...], float]] = {}
    for ev, year in zip(events, years, strict=True):
        spec = SOURCE_SPECS[ev.source]
        by_source.setdefault(ev.source, Counter())[year] += 1
        sentiment[ev.sentiment] += 1
        hit = cache.get((ev.source, ev.headline))
        if hit is None:
            flags = qm.classify_quantmind_news_taxonomy(
                ev.headline, event_type=spec.event_type, tags=spec.tags
            )
            hit = (
                tuple(c for c, v in flags.items() if v > 0.0),
                qm.score_financial_text_polarity(ev.headline),
            )
            cache[(ev.source, ev.headline)] = hit
        cats, lexical = hit
        for cat in cats:
            by_category[cat][year] += 1
        if not cats:
            no_category[year] += 1
        tone["positive" if lexical > 0 else ("negative" if lexical < 0 else "zero")][year] += 1
    timing = Counter(_timing_classes(ts, mkt).tolist())

    def _table(counter: Counter[int]) -> dict[str, int]:
        return {str(y): int(counter[y]) for y in sorted(counter)}

    return {
        "n_events": len(events),
        "first_event_utc": (EPOCH_UTC + dt.timedelta(microseconds=int(ts.min()))).isoformat(),
        "last_event_utc": (EPOCH_UTC + dt.timedelta(microseconds=int(ts.max()))).isoformat(),
        "events_by_source_and_year": {s: _table(c) for s, c in sorted(by_source.items())},
        "events_by_category_and_year": {c: _table(v) for c, v in by_category.items()},
        "events_by_category": {c: int(sum(v.values())) for c, v in by_category.items()},
        "events_without_category_by_year": _table(no_category),
        "events_without_category": int(sum(no_category.values())),
        "headline_tone_by_year": {k: _table(v) for k, v in tone.items()},
        "source_sentiment_labels": dict(sorted(sentiment.items())),
        "timing_classes": dict(sorted(timing.items())),
    }


def _merge_counts(into: dict[str, Any], other: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively add integer leaves of ``other`` into ``into`` (strings keep min/max order)."""
    for key, value in other.items():
        if isinstance(value, Mapping):
            _merge_counts(into.setdefault(key, {}), value)
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            if key.startswith("first_"):
                into[key] = min(into.get(key, value), value)
            elif key.startswith("last_"):
                into[key] = max(into.get(key, value), value)
            else:
                into.setdefault(key, value)
        else:
            into[key] = into.get(key, 0) + value
    return into


def coverage_by_year_cells(
    mask: np.ndarray,
    session_epochs: np.ndarray | Sequence[int],
    active: np.ndarray | None = None,
) -> dict[str, dict[str, float | int]]:
    """Observed cells per calendar year, over all cells and over the cells active in the panel."""
    se = np.asarray(session_epochs, dtype=np.int64)
    years = se.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    out: dict[str, dict[str, float | int]] = {}
    for year in np.unique(years).tolist():
        sel = np.nonzero(years == year)[0]
        lo, hi = int(sel[0]), int(sel[-1]) + 1
        block = np.asarray(mask[lo:hi]).astype(bool)
        row: dict[str, float | int] = {
            "sessions": int(hi - lo),
            "cells": int(block.size),
            "observed_cells": int(block.sum()),
            "pct_of_cells": round(100.0 * float(block.sum()) / max(block.size, 1), 4),
            "assets_with_events": int(block.any(axis=0).sum()),
            "sessions_with_events": int(block.any(axis=1).sum()),
        }
        if active is not None:
            act = np.asarray(active[lo:hi]).astype(bool)
            n_act = int(act.sum())
            row["active_cells"] = n_act
            row["observed_active_cells"] = int((block & act).sum())
            row["pct_of_active_cells"] = round(
                100.0 * float((block & act).sum()) / max(n_act, 1), 4
            )
        out[str(int(year))] = row
    return out


def validate_records_with_bridge(
    records: Sequence[qm.NewsRecord], *, batch: int = 2000, timeout_s: float = 300.0
) -> dict[str, Any]:
    """Round-trip real records through the installed QuantMind models (native Pydantic v2)."""
    bridge = qm.QuantMindSubprocessBridge(timeout_s=timeout_s)
    out: dict[str, Any] = {
        "python": str(bridge.python_executable),
        "available": bool(bridge.is_available()),
        "n_sent": 0,
        "n_validated": 0,
        "n_round_trip_mismatch": 0,
    }
    if not out["available"]:
        out["reason"] = "QuantMind virtualenv python not found"
        return out
    out["probe"] = bridge.probe()
    checked = ("id", "headline", "event_type", "timestamp", "as_of", "entities", "sentiment")
    for lo in range(0, len(records), max(1, int(batch))):
        chunk = list(records[lo : lo + batch])
        reply = bridge.validate_records(chunk)
        out["n_sent"] += len(chunk)
        for rec, item in zip(chunk, reply["results"], strict=True):
            sent, back = rec.to_quantmind_dict(), item["dumped"]
            out["n_validated"] += int(bool(item["validated"]))
            out["n_round_trip_mismatch"] += int(any(sent[k] != back[k] for k in checked))
    return out


# ---------------------------------------------------------------------------
# Block writer
# ---------------------------------------------------------------------------


def finalize_quantmind_block(
    out_dir: Path | str,
    *,
    session_epochs: np.ndarray | Sequence[int],
    tickers_sha256: str,
    extra: Mapping[str, Any] | None = None,
    active: np.ndarray | None = None,
    chunk_sessions: int = 128,
) -> dict[str, Any]:
    """Validate ``features.npy`` / ``mask.npy`` already in ``out_dir`` and write the manifest.

    Same manifest keys as the other V13 blocks, with one mask value per (session, asset) cell:
    strict float32 [T, N, K] features, uint8 0/1 mask [T, N], finite values and exact zeros
    wherever the mask is 0.
    """
    root = _refuse_read_only(Path(out_dir))
    se = np.asarray(session_epochs, dtype=np.int64)
    assert_pre2024_days(se, "block session epochs")
    features = np.load(root / "features.npy", mmap_mode="r")
    mask = np.load(root / "mask.npy", mmap_mode="r")
    if features.dtype != np.float32 or mask.dtype != np.uint8:
        raise ValueError(
            f"features must be float32 and mask uint8; got {features.dtype}, {mask.dtype}"
        )
    if features.ndim != 3 or mask.shape != features.shape[:2]:
        raise ValueError(
            f"features {features.shape} / mask {mask.shape}: expected [T, N, K] and [T, N]"
        )
    if features.shape[0] != se.size or features.shape[2] != len(FEATURE_NAMES):
        raise ValueError(f"block shape {features.shape} does not match the grid or the channels")
    observed = 0
    for lo in range(0, int(se.size), max(1, int(chunk_sessions))):
        f_chunk = np.asarray(features[lo : lo + chunk_sessions])
        m_chunk = np.asarray(mask[lo : lo + chunk_sessions])
        if not bool(np.isfinite(f_chunk).all()):
            raise ValueError("features must be finite everywhere")
        if int(m_chunk.max(initial=0)) > 1:
            raise ValueError("mask must contain only 0 and 1")
        if bool(np.any(f_chunk[m_chunk == 0] != 0.0)):
            raise ValueError("masked cells must be stored as exact zeros")
        observed += int(m_chunk.sum(dtype=np.int64))
    cells = coverage_by_year_cells(mask, se, active)
    per_year = {year: round(float(row["pct_of_cells"]), 2) for year, row in cells.items()}
    manifest: dict[str, Any] = {
        "schema_version": BLOCK_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "shape": [int(x) for x in features.shape],
        "mask_shape": [int(x) for x in mask.shape],
        "dtype_features": "float32",
        "dtype_mask": "uint8",
        "n_sessions": int(se.size),
        "n_assets": int(features.shape[1]),
        "min_session_epoch_day": int(se[0]),
        "max_session_epoch_day": int(se[-1]),
        "min_session_date": epoch_day_to_iso(int(se[0])),
        "max_session_date": epoch_day_to_iso(int(se[-1])),
        "pre2024_epoch_day_limit": PRE_2024_EPOCH_DAY,
        "session_epochs_sha256": hashlib.sha256(se.astype("<i8").tobytes()).hexdigest(),
        "tickers_sha256": str(tickers_sha256),
        "observed_fraction": round(float(observed) / max(int(mask.size), 1), 6),
        "observed_cells": int(observed),
        "coverage_pct_by_year": {name: dict(per_year) for name in FEATURE_NAMES},
        "coverage_cells_by_year": cells,
        "files": {
            fname: {
                "sha256": sha256_file(root / fname),
                "bytes": int((root / fname).stat().st_size),
            }
            for fname in ("features.npy", "mask.npy")
        },
    }
    for key, value in (extra or {}).items():
        if key in manifest:
            raise ValueError(f"extra manifest key collides with a reserved key: {key}")
        manifest[str(key)] = value
    manifest = json.loads(json.dumps(manifest, sort_keys=True))
    tmp = root / "manifest.json.tmp"
    tmp.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", "utf-8"
    )
    os.replace(tmp, root / "manifest.json")
    return manifest


# ---------------------------------------------------------------------------
# Materializer (one extractor call per group of assets, optional worker processes)
# ---------------------------------------------------------------------------

ALIGNMENT_NOTE: str = (
    "row t holds only news published before the close of session t-1 (16:00 America/New_York, "
    "15:00 Asia/Shanghai): news printed during session t lands on t+1; news printed after that "
    "close, before the next open or on a weekend lands on t+2; a date-only stamp lands on the "
    "first session after its date when that date is a session and on the second one when it is "
    "a weekend day or a market holiday; nothing is carried to later rows except through the "
    "extractor's causal burst recursion"
)


MARKET_NOTES: dict[str, tuple[str, ...]] = {
    "US": (
        "Earnings calls have no headline in the source: the card headline is '<company> Q<q> "
        "<year> earnings call transcript', built from the source fields, so a call feeds the "
        "earnings intensity channel and carries no tone.",
        "The FNSPID feed tags many more tickers per article from mid-2023 and stops on "
        "2023-12-16 for almost every ticker; event counts are not comparable across that change.",
    ),
    "CN": (
        "The only pre-2024 CN source with text and date is broker research (from 2017); its "
        "tone is the analyst rating, which is positive in most reports.",
    ),
}


@dataclass(frozen=True)
class GroupJob:
    """Everything one extractor call needs (picklable for worker processes)."""

    market: str
    news_dir: str
    sources: tuple[str, ...]
    session_epochs: np.ndarray
    tickers: tuple[str, ...]
    col_lo: int
    max_events_per_ticker_day: int | None
    restrict_to_tickers: bool
    bridge_sample: int


def _run_extractor(
    index: qm.CausalQuantMindKnowledgeIndex,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    market: str,
) -> qm.CausalNewsFactorEnrichmentResult:
    return qm.extract_causal_news_factor_enrichment(
        index,
        session_epoch_days=session_epochs,
        asset_ids=tickers,
        market=market,  # type: ignore[arg-type]
        causal_shift_sessions=CAUSAL_SHIFT_SESSIONS,
        strictly_pre_2024=True,
        on_post_cutoff="raise",
    )


def run_group_job(job: GroupJob) -> dict[str, Any]:
    """Load, validate, index and extract the events of one group of assets."""
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    t_start = time.time()
    rss_start = _rss_mb()
    events, load_stats = load_market_events(
        job.market,
        job.news_dir,
        sources=job.sources,
        tickers=job.tickers if job.restrict_to_tickers else None,
        max_events_per_ticker_day=job.max_events_per_ticker_day,
    )
    assert_events_sealed(events, job.market)
    usable = route_events(events, job.tickers)
    n_off_grid = len(events) - len(usable)
    del events
    t_loaded, rss_events = time.time(), _rss_mb()
    index = qm.CausalQuantMindKnowledgeIndex(strictly_pre_2024=True)
    fingerprint = 0
    for event in usable:
        fingerprint ^= int(index.ingest(build_news_record(event)).record_sha256, 16)
    if len(index) != len(usable):
        raise ValueError(f"{len(usable) - len(index)} events share a key with another event")
    t_indexed, rss_index = time.time(), _rss_mb()
    as_of_check: dict[str, Any] = {}
    if usable:
        mid = usable[len(usable) // 2].timestamp_us
        cutoff = EPOCH_UTC + dt.timedelta(microseconds=int(mid))
        expected = sum(1 for ev in usable if ev.timestamp_us <= mid)
        seen = len(index.query_as_of(cutoff, item_types=("news",)))
        as_of_check = {
            "cutoff_utc": cutoff.isoformat(),
            "records_visible": seen,
            "events_published_by_cutoff": expected,
            "ok": seen == expected,
        }
        if seen != expected:
            raise RuntimeError(f"point-in-time index check failed: {as_of_check}")
    result = _run_extractor(index, job.session_epochs, job.tickers, job.market)
    t_extracted = time.time()
    summary = summarize_events(usable, job.market)
    step = max(1, len(usable) // max(1, int(job.bridge_sample)))
    sample = [build_news_record(ev) for ev in usable[::step][: max(0, int(job.bridge_sample))]]
    index_manifest = index.export_manifest()
    return {
        "col_lo": int(job.col_lo),
        "col_hi": int(job.col_lo) + len(job.tickers),
        "features": result.features,
        "mask": result.observed_mask,
        "load_stats": load_stats,
        "event_summary": summary,
        "sample_records": sample,
        "group": {
            "columns": [int(job.col_lo), int(job.col_lo) + len(job.tickers)],
            "n_events": len(usable),
            "n_events_off_grid_ticker": int(n_off_grid),
            "index_sha256": index_manifest["index_sha256"],
            "index_records": int(index_manifest["total_records"]),
            "min_effective_time_utc": index_manifest["min_effective_time_utc"],
            "max_effective_time_utc": index_manifest["max_effective_time_utc"],
            "records_fingerprint_xor": f"{fingerprint:064x}",
            "point_in_time_check": as_of_check,
            "provenance_sha256": result.provenance_sha256,
            **{k: int(result.metadata[k]) for k in _EXTRACTOR_COUNT_KEYS},
            "seconds_load": round(t_loaded - t_start, 2),
            "seconds_index": round(t_indexed - t_loaded, 2),
            "seconds_extract": round(t_extracted - t_indexed, 2),
            "rss_mb_start": rss_start,
            "rss_mb_after_events": rss_events,
            "rss_mb_after_index": rss_index,
            "peak_rss_mb": _peak_rss_mb(),
        },
    }


def _iter_group_results(jobs: Sequence[GroupJob], workers: int) -> Iterable[dict[str, Any]]:
    if int(workers) <= 1 or len(jobs) <= 1:
        for job in jobs:
            yield run_group_job(job)
        return
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(workers), mp_context=ctx) as pool:
        yield from pool.map(run_group_job, jobs)


def materialize_quantmind_block(
    market: str,
    *,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    panels_root: Path | str | None = None,
    news_root: Path | str = DEFAULT_NEWS_DATASET,
    sources: Sequence[str] | None = None,
    block_name: str = BLOCK_NAME,
    n_groups: int = 1,
    workers: int = 1,
    max_events_per_ticker_day: int | None = 200,
    gate_inactive: bool = True,
    verify_columns: int = 64,
    bridge_sample: int = 2000,
) -> dict[str, Any]:
    """Write ``blocks/{MKT}/{block_name}`` on the exact panel grid and return its manifest."""
    mkt = _normalize_market(market)
    names = tuple(DEFAULT_SOURCES[mkt] if sources is None else sources)
    if any(not SOURCE_SPECS[s].entity_tagged for s in names):
        raise ValueError("sources without a ticker tag cannot feed a per-asset block")
    root = Path(out_root)
    panel_dir = (Path(panels_root) if panels_root is not None else root / "panels") / mkt
    grid = load_panel_grid(panel_dir, mkt)
    canonical: dict[str, Any] = {"dir": str(root / "grid" / mkt), "checked": False}
    if all((root / "grid" / mkt / f).is_file() for f in ("tickers.json", "session_epochs.npy")):
        other = load_panel_grid(root / "grid" / mkt, mkt)
        same = other.tickers == grid.tickers and np.array_equal(
            other.session_epochs, grid.session_epochs
        )
        if not same:
            raise ValueError(f"the panel grid of {mkt} differs from the canonical grid directory")
        canonical.update(checked=True, matches=True, tickers_sha256=other.tickers_sha256)
    news_dir = refuse_sealed_path(Path(news_root) / mkt / "noticias_y_politica")
    n_sessions, n_assets = int(grid.session_epochs.size), len(grid.tickers)
    active = None
    if gate_inactive:
        active = np.load(panel_dir / "active_mask.npy", mmap_mode="r")
        if active.shape != (n_sessions, n_assets):
            raise ValueError(f"active mask {active.shape} is not on the panel grid")
    out_dir = _refuse_read_only(root / "blocks" / mkt / str(block_name))
    out_dir.mkdir(parents=True, exist_ok=True)
    # a rewrite invalidates whatever described the previous arrays
    for stale in ("manifest.json", "VERIFIED.json"):
        (out_dir / stale).unlink(missing_ok=True)
    tmp_f, tmp_m = out_dir / "features.npy.tmp", out_dir / "mask.npy.tmp"
    feats = np.lib.format.open_memmap(
        tmp_f, mode="w+", dtype=np.float32, shape=(n_sessions, n_assets, len(FEATURE_NAMES))
    )
    mask = np.lib.format.open_memmap(tmp_m, mode="w+", dtype=np.uint8, shape=(n_sessions, n_assets))
    n_jobs = len(split_asset_groups(n_assets, n_groups))
    per_group_sample = 0 if int(bridge_sample) <= 0 else max(1, int(bridge_sample) // n_jobs)
    jobs = [
        GroupJob(
            market=mkt,
            news_dir=str(news_dir),
            sources=names,
            session_epochs=grid.session_epochs,
            tickers=grid.tickers[lo:hi],
            col_lo=lo,
            max_events_per_ticker_day=max_events_per_ticker_day,
            restrict_to_tickers=True,
            bridge_sample=per_group_sample,
        )
        for lo, hi in split_asset_groups(n_assets, n_groups)
    ]
    _log(
        f"{mkt} {block_name}: grid {n_sessions} x {n_assets}, {len(jobs)} groups, {workers} workers"
    )
    t_start = time.time()
    groups: list[dict[str, Any]] = []
    source_stats: dict[str, Any] = {}
    event_stats: dict[str, Any] = {}
    sample_records: list[qm.NewsRecord] = []
    cells_before_gate = cells_gated = 0
    fingerprint = 0
    for res in _iter_group_results(jobs, workers):
        lo, hi = int(res["col_lo"]), int(res["col_hi"])
        f_blk, m_blk = res["features"], res["mask"]
        cells_before_gate += int(m_blk.sum())
        if active is not None:
            cells_gated += apply_active_gate(f_blk, m_blk, np.asarray(active[:, lo:hi]))
        feats[:, lo:hi, :] = f_blk
        mask[:, lo:hi] = m_blk.astype(np.uint8)
        groups.append(res["group"])
        fingerprint ^= int(res["group"]["records_fingerprint_xor"], 16)
        files = {name: info.pop("files") for name, info in res["load_stats"].items()}
        _merge_counts(source_stats, res["load_stats"])
        for name, paths in files.items():
            source_stats[name]["files"] = paths
        _merge_counts(event_stats, res["event_summary"])
        sample_records.extend(res["sample_records"])
        _log(
            f"{mkt} {block_name}: columns [{lo}, {hi}) done, {res['group']['n_events']} events, "
            f"peak {res['group']['peak_rss_mb']} MB, {time.time() - t_start:.0f}s elapsed"
        )
    feats.flush()
    mask.flush()
    del feats, mask
    engine_seconds = round(time.time() - t_start, 1)

    # the arrays only get their final names once the sampled columns have been reproduced
    verification = _verify_sampled_columns(
        (tmp_f, tmp_m),
        grid,
        news_dir,
        names,
        max_events_per_ticker_day,
        active,
        int(verify_columns),
    )
    _log(f"{mkt} {block_name}: sampled-column check {verification}")
    os.replace(tmp_f, out_dir / "features.npy")
    os.replace(tmp_m, out_dir / "mask.npy")
    if sample_records:
        bridge = validate_records_with_bridge(sample_records)
        _log(
            f"{mkt} {block_name}: QuantMind bridge validated {bridge['n_validated']} of "
            f"{bridge['n_sent']} sampled records"
        )
    else:
        bridge = {"skipped": True, "reason": "bridge_sample=0"}
    news_files = sorted({p for info in source_stats.values() for p in info.get("files", [])})
    extra = {
        "block": str(block_name),
        "market": mkt,
        "generated_utc": _utc_now(),
        "alignment": ALIGNMENT_NOTE,
        "parameters": {
            "causal_shift_sessions": CAUSAL_SHIFT_SESSIONS,
            "strictly_pre_2024": True,
            "on_post_cutoff": "raise",
            "ewma_decay": 0.70,
            "smooth_bound_limit": 8.0,
            "materiality": "medium for every event (the sources carry no materiality field)",
            "sentiment": "CN: analyst rating of the report; US: neutral, so the tone comes only "
            "from the extractor's own headline lexicon",
            "max_events_per_ticker_day": max_events_per_ticker_day,
            "gate_inactive": bool(gate_inactive),
            "asset_groups": len(jobs),
            "workers": int(workers),
            "cn_rating_sentiment": CN_RATING_SENTIMENT if mkt == "CN" else None,
        },
        "grid": {
            "panel_dir": grid.source_dir,
            "canonical_grid": canonical,
            "first_tickers": list(grid.tickers[:5]),
        },
        "news_edition": {
            "dir": str(news_dir),
            "files": {
                p: {"sha256": sha256_file(p), "bytes": int(Path(p).stat().st_size)}
                for p in news_files
            },
        },
        "sources": {
            name: {
                "description": SOURCE_SPECS[name].description,
                "event_type": SOURCE_SPECS[name].event_type,
                "source_kind": SOURCE_SPECS[name].source_kind,
                "tags": list(SOURCE_SPECS[name].tags),
                **{k: v for k, v in source_stats.get(name, {}).items() if k != "files"},
            }
            for name in names
        },
        "quantmind": {
            "module": qm.__name__,
            "module_sha256": sha256_file(str(qm.__file__)),
            "schema_version": qm.SCHEMA_VERSION,
            "taxonomy": list(qm.QUANTMIND_EVENT_TAXONOMY),
            "native_models_importable_in_this_interpreter": bool(qm.QUANTMIND_NATIVE_AVAILABLE),
            "records_validated_and_indexed": int(sum(g["index_records"] for g in groups)),
            "records_fingerprint_xor": f"{fingerprint:064x}",
            "bridge_validation": bridge,
        },
        "event_stats": event_stats,
        "extractor": {
            **{k: int(sum(g[k] for g in groups)) for k in _EXTRACTOR_COUNT_KEYS},
            "observed_cells_before_gate": int(cells_before_gate),
            "cells_zeroed_by_active_gate": int(cells_gated),
            "groups": groups,
            "seconds": engine_seconds,
        },
        "self_verification": verification,
        "resources": {
            "peak_rss_mb_parent": _peak_rss_mb(),
            "peak_rss_mb_largest_group": max(g["peak_rss_mb"] for g in groups),
        },
        "notes": [
            *MARKET_NOTES[mkt],
            "Events are routed to a cell only through the ticker tag of the source; tickers "
            "outside the panel are dropped before the extractor runs.",
            "The active gate zeroes cells whose asset has no bar in the panel that session "
            "(news of a previous user of the same ticker, or of an unlisted asset).",
            "The taxonomy is a keyword vocabulary on the headline; it is deterministic, not "
            "a reading of the article body.",
        ],
    }
    manifest = finalize_quantmind_block(
        out_dir,
        session_epochs=grid.session_epochs,
        tickers_sha256=grid.tickers_sha256,
        extra=extra,
        active=active,
    )
    _log(
        f"{mkt} {block_name}: observed_fraction={manifest['observed_fraction']} "
        f"features.sha256={manifest['files']['features.npy']['sha256']}"
    )
    return manifest


def _verify_sampled_columns(
    files: tuple[Path, Path],
    grid: PanelGrid,
    news_dir: Path,
    sources: Sequence[str],
    max_events_per_ticker_day: int | None,
    active: np.ndarray | None,
    n_columns: int,
) -> dict[str, Any]:
    """Recompute a random set of columns in one extractor call and compare them bit by bit."""
    n_assets = len(grid.tickers)
    if n_columns <= 0:
        return {"checked": False}
    rng = np.random.default_rng(int(grid.session_epochs_sha256[:8], 16))
    cols = np.sort(rng.choice(n_assets, size=min(int(n_columns), n_assets), replace=False))
    tickers = tuple(grid.tickers[int(c)] for c in cols)
    events, _ = load_market_events(
        grid.market,
        news_dir,
        sources=sources,
        tickers=tickers,
        max_events_per_ticker_day=max_events_per_ticker_day,
    )
    block = compute_block(
        events, session_epochs=grid.session_epochs, tickers=tickers, market=grid.market
    )
    if active is not None:
        apply_active_gate(block.features, block.mask, np.asarray(active)[:, cols])
    stored_f = np.load(files[0], mmap_mode="r")
    stored_m = np.load(files[1], mmap_mode="r")
    same_f = bool(np.array_equal(np.asarray(stored_f[:, cols, :]), block.features))
    same_m = bool(np.array_equal(np.asarray(stored_m[:, cols]).astype(bool), block.mask))
    if not (same_f and same_m):
        raise RuntimeError("sampled columns differ from the stored block")
    return {
        "checked": True,
        "what": "random columns recomputed alone in one extractor call, compared bit by bit",
        "columns": int(cols.size),
        "events": len(events),
        "observed_cells": int(block.mask.sum()),
        "features_identical": same_f,
        "mask_identical": same_m,
    }
