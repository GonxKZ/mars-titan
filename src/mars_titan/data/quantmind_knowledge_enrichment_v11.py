"""Causal, provenance-tracked QuantMind v0.2.0 knowledge & news-factor enrichment adapter (Wave 11).

Integrates the locally installed ``QuantMind`` (``LLMQuant/quant-mind``) knowledge standard
(``PaperStructureTree``, ``Factor``, ``Thesis``, ``News``, ``Citation``, ``SourceRef``) into
``MARS-TITAN`` with:

1. **Zero hard dependency on the QuantMind virtualenv:** When ``quantmind.knowledge`` is importable
   in the active Python environment, native Pydantic v2 models are used directly; otherwise, a
   strictly schema-compatible pure-Python fallback runs transparently, and
   ``QuantMindSubprocessBridge`` can invoke the isolated QuantMind ``.venv`` via JSON stdin/stdout
   for full native Pydantic v2 validation and round-tripping.
2. **Fail-closed point-in-time causality (``as_of`` & ``< 2024-01-01`` seal):** Every knowledge
   record requires a timezone-aware ``as_of`` timestamp. When ``strictly_pre_2024=True`` (the
   default for all development/selection pipelines), any record or target session at or after
   ``2024-01-01T00:00:00Z`` raises ``CausalViolationError`` fail-closed.
3. **Zero-leak, zero-synthetic causal news-factor enrichment:** Maps real pre-2024 US and CN
   news/event feeds across QuantMind's 6-category taxonomy (``earnings_surprise``,
   ``macro_central_bank_shock``, ``regulatory_policy_shock``, ``mna_distress``,
   ``sector_contagion``, ``uncertainty_conflict``) with market-close cutoffs
   (``16:00 America/New_York`` for US, ``15:00 Asia/Shanghai`` for CN), mandatory ``T+1`` shift
   (``causal_shift_sessions >= 1``), honest ``observed_mask`` (zero synthetic backfill), and
   deterministic ``sha256`` provenance.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np

try:
    import pandas as pd
except ImportError:  # pragma: no cover - pandas is a core mars-titan dependency
    pd = None  # type: ignore[assignment]

try:
    import quantmind.knowledge as _qm_knowledge  # type: ignore[import-not-found]

    QUANTMIND_NATIVE_AVAILABLE: bool = True
except ImportError:
    _qm_knowledge = None
    QUANTMIND_NATIVE_AVAILABLE = False

SCHEMA_VERSION: str = "quantmind_enrichment_v11_0"
PRE_2024_CUTOFF_UTC: dt.datetime = dt.datetime(2024, 1, 1, 0, 0, 0, tzinfo=dt.UTC)
PRE_2024_EPOCH_DAY_LIMIT: int = 19723  # 2024-01-01 (days since 1970-01-01)
EPOCH_DATE: dt.date = dt.date(1970, 1, 1)

US_EXCHANGE_TZ = ZoneInfo("America/New_York")
CN_EXCHANGE_TZ = ZoneInfo("Asia/Shanghai")

QUANTMIND_EVENT_TAXONOMY: tuple[str, ...] = (
    "earnings_surprise",
    "macro_central_bank_shock",
    "regulatory_policy_shock",
    "mna_distress",
    "sector_contagion",
    "uncertainty_conflict",
)

ENRICHMENT_FEATURE_NAMES: tuple[str, ...] = (
    "qm_earnings_surprise_signed",
    "qm_macro_central_bank_shock_signed",
    "qm_regulatory_policy_shock_signed",
    "qm_mna_distress_signed",
    "qm_sector_contagion_signed",
    "qm_uncertainty_conflict_signed",
    "qm_earnings_surprise_intensity",
    "qm_macro_central_bank_shock_intensity",
    "qm_regulatory_policy_shock_intensity",
    "qm_mna_distress_intensity",
    "qm_sector_contagion_intensity",
    "qm_uncertainty_conflict_intensity",
    "qm_net_materiality_sentiment",
    "qm_causal_event_burst_ewma",
)

VALID_SOURCE_KINDS: frozenset[str] = frozenset(
    {"arxiv", "http", "doi", "local", "rss", "transcript", "manual"}
)
VALID_SENTIMENTS: frozenset[str] = frozenset({"positive", "neutral", "negative"})
VALID_MATERIALITIES: frozenset[str] = frozenset({"low", "medium", "high"})
VALID_CONFIDENCES: frozenset[str] = frozenset({"low", "medium", "high"})
VALID_ITEM_TYPES: frozenset[str] = frozenset(
    {"paper_structure_tree", "factor", "thesis", "news"}
)

_MATERIALITY_WEIGHT: dict[str, float] = {"low": 0.5, "medium": 1.0, "high": 1.5}
_SENTIMENT_SIGN: dict[str, float] = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

# Deterministic EN + ZH financial taxonomy patterns (transparent, zero LLM hallucination)
# A keyword only counts when it starts a word: without the guard "eps" fires inside "PepsiCo",
# "ban " inside "Suburban ", "strike" inside "CrowdStrike" and "sued" inside "Issued".
_WORD_START: str = r"(?<![A-Za-z])"
_TAXONOMY_PATTERNS: dict[str, re.Pattern[str]] = {
    "earnings_surprise": re.compile(
        _WORD_START
        + r"(earnings|eps|revenue|quarter|f?q[1-4]|guidance|outlook|beat|miss|profit|margin|"
        r"surprise|preliminary results|fiscal|业绩|财报|净利润|营收|超预期|预增|预亏|季报|年报)",
        re.I,
    ),
    "macro_central_bank_shock": re.compile(
        _WORD_START
        + r"(fed |federal reserve|fomc|powell|cpi|inflation|gdp|payroll|rate hike|rate cut|"
        r"quantitative tightening|quantitative easing|treasury yield|ecb|boj|pboc|central bank|"
        r"央行|降准|降息|利率|货币政策|流动性|美联储|通胀|社融|mlf|lpr)",
        re.I,
    ),
    "regulatory_policy_shock": re.compile(
        _WORD_START
        + r"(sec |ftc |doj |csrc|antitrust|regulator|regulation|tariff|sanction|export control|"
        r"ban |entity list|fine |penalty|probe|investigation|crackdown|subsidy|policy tighten|"
        r"监管|立案|处罚|反垄断|关税|制裁|出口管制|禁令|证监会|新规|政策收紧|集采)",
        re.I,
    ),
    "mna_distress": re.compile(
        _WORD_START
        + r"(merger|acquir|acquisition|buyout|takeover|spin[- ]?off|divest|restructur|"
        r"bankrupt|chapter 11|default|insolvenc|delist|liquidation|distress|credit downgrade|"
        r"并购|收购|重组|兼并|剥离|破产|违约|退市|债务重组|重整|st警示)",
        re.I,
    ),
    "sector_contagion": re.compile(
        _WORD_START
        + r"(supply chain|peer|sector[- ]wide|industry[- ]wide|contagion|spillover|rival|"
        r"competitor|upstream|downstream|semiconductor cycle|banking crisis|systemic|"
        r"产业链|板块|同行|行业景气|传导|蔓延|上下游|全行业|系统性|联动)",
        re.I,
    ),
    "uncertainty_conflict": re.compile(
        _WORD_START
        + r"(war |conflict|geopolitic|missile|military|strike|lawsuit|sued|litigation|"
        r"uncertainty|volatility spike|warning|recall|cyberattack|outage|disruption|shortage|"
        r"战争|冲突|地缘|诉讼|风险|警示|不确定性|波动|召回|停产|短缺|危机)",
        re.I,
    ),
}

_POS_LEXICON: frozenset[str] = frozenset(
    {
        "beat",
        "beats",
        "beating",
        "surge",
        "surges",
        "surged",
        "soar",
        "upgrade",
        "upgraded",
        "outperform",
        "bullish",
        "record",
        "strong",
        "growth",
        "profit",
        "rally",
        "raises",
        "raised",
        "boost",
        "buyback",
        "dividend",
        "approval",
        "approved",
        "exceeds",
        "exceeded",
        "positive",
        "expansion",
        "cut",  # contextually handled below for rate cut vs guidance cut
        "stimulus",
        "easing",
    }
)
_NEG_LEXICON: frozenset[str] = frozenset(
    {
        "miss",
        "misses",
        "missed",
        "plunge",
        "plunges",
        "crash",
        "tumble",
        "downgrade",
        "downgraded",
        "underperform",
        "bearish",
        "loss",
        "losses",
        "weak",
        "decline",
        "declines",
        "slashed",
        "lawsuit",
        "sued",
        "investigation",
        "probe",
        "fraud",
        "bankruptcy",
        "default",
        "delist",
        "recall",
        "layoff",
        "layoffs",
        "warning",
        "warns",
        "slump",
        "drop",
        "negative",
        "risk",
        "tariff",
        "sanction",
        "sanctions",
        "fine",
        "penalty",
        "ban",
        "crackdown",
        "war",
        "conflict",
        "crisis",
        "shortage",
        "hike",
        "tightening",
    }
)
_CN_POS_TOKENS: tuple[str, ...] = (
    "超预期",
    "预增",
    "增长",
    "盈利",
    "利好",
    "回购",
    "分红",
    "获批",
    "上调",
    "买入",
    "增持",
    "降准",
    "降息",
    "刺激",
    "突破",
)
_CN_NEG_TOKENS: tuple[str, ...] = (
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
)
_EN_WORD_RE = re.compile(r"[a-z]{2,}")


class CausalViolationError(ValueError):
    """Raised fail-closed whenever a timestamp, cutoff, or shift violates causal integrity."""


def default_quantmind_root() -> Path:
    """Resolve the local QuantMind repository root via env var or XDG user data path."""
    override = os.environ.get("MARS_TITAN_QUANTMIND_ROOT", "").strip()
    if override:
        return Path(override)
    return Path.home() / ".local" / "share" / "mars-titan" / "tools" / "quant-mind"


def default_quantmind_python(root: Path | None = None) -> Path:
    """Resolve the isolated QuantMind virtualenv Python executable without hardcoded user paths."""
    override = os.environ.get("MARS_TITAN_QUANTMIND_PYTHON", "").strip()
    if override:
        return Path(override)
    base = default_quantmind_root() if root is None else Path(root)
    return base / ".venv" / "bin" / "python"


def _stable_json_sha256(obj: Any) -> str:
    """Compute deterministic SHA-256 hex digest over canonical JSON."""
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_aware_utc(
    value: dt.datetime | str | int | float | None, *, field_name: str
) -> dt.datetime:
    """Parse a mandatory timezone-aware timestamp and normalize it to UTC (fail-closed)."""
    if value is None:
        raise CausalViolationError(f"Mandatory timezone-aware timestamp `{field_name}` is missing")
    if isinstance(value, dt.datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise CausalViolationError(f"Timestamp `{field_name}` is empty")
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = dt.datetime.fromisoformat(raw)
        except ValueError as exc:
            raise CausalViolationError(
                f"Unable to parse ISO-8601 timestamp `{field_name}`={value!r}"
            ) from exc
    else:
        raise CausalViolationError(
            f"Timestamp `{field_name}` must be timezone-aware datetime or ISO-8601 str, "
            f"got {type(value).__name__}"
        )
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CausalViolationError(
            f"Timestamp `{field_name}`={value!r} must be timezone-aware (naive timestamps rejected)"
        )
    return parsed.astimezone(dt.UTC)


def _format_utc(value: dt.datetime) -> str:
    return value.astimezone(dt.UTC).isoformat().replace("+00:00", "Z")


def epoch_day_to_date(epoch_day: int) -> dt.date:
    return EPOCH_DATE + dt.timedelta(days=int(epoch_day))


def date_to_epoch_day(day: dt.date) -> int:
    return int((day - EPOCH_DATE).days)


# ---------------------------------------------------------------------------
# Pure-Python Schema Records Mirroring QuantMind v0.2.0 (`quantmind.knowledge`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceRefRecord:
    """Typed provenance reference matching ``quantmind.knowledge.SourceRef``."""

    kind: Literal["arxiv", "http", "doi", "local", "rss", "transcript", "manual"]
    uri: str | None = None
    fetched_at: dt.datetime | None = None
    content_hash: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_SOURCE_KINDS:
            raise ValueError(f"Invalid SourceRef kind={self.kind!r}; valid={VALID_SOURCE_KINDS}")
        if self.fetched_at is not None:
            object.__setattr__(
                self, "fetched_at", parse_aware_utc(self.fetched_at, field_name="source.fetched_at")
            )
        if self.content_hash is not None and not re.fullmatch(r"[0-9a-f]{64}", self.content_hash):
            raise ValueError("source.content_hash must be a lowercase 64-char hex sha256 digest")

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "uri": self.uri,
            "fetched_at": _format_utc(self.fetched_at) if self.fetched_at is not None else None,
            "content_hash": self.content_hash,
        }


@dataclass(frozen=True)
class CitationRecord:
    """Exact source span citation matching ``quantmind.knowledge.Citation``."""

    source_id: str
    page: int | None = None
    char_offset: int | None = None
    quote: str | None = None
    tree_id: str | None = None
    node_id: str | None = None

    def __post_init__(self) -> None:
        if not self.source_id or not str(self.source_id).strip():
            raise ValueError("Citation.source_id must be non-empty")
        if self.page is not None and int(self.page) < 1:
            raise ValueError(f"Citation.page must be >= 1, got {self.page}")
        if self.char_offset is not None and int(self.char_offset) < 0:
            raise ValueError(f"Citation.char_offset must be >= 0, got {self.char_offset}")
        if self.quote is not None and len(self.quote) > 500:
            raise ValueError("Citation.quote exceeds QuantMind 500-char limit")

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "page": self.page,
            "char_offset": self.char_offset,
            "quote": self.quote,
            "tree_id": self.tree_id,
            "node_id": self.node_id,
        }


@dataclass(frozen=True)
class ExtractionRefRecord:
    """Flow/model extraction provenance matching ``quantmind.knowledge.ExtractionRef``."""

    flow: str
    model: str
    extracted_at: dt.datetime
    run_id: str | None = None

    def __post_init__(self) -> None:
        if not self.flow.strip() or not self.model.strip():
            raise ValueError("ExtractionRef.flow and model must be non-empty")
        object.__setattr__(
            self,
            "extracted_at",
            parse_aware_utc(self.extracted_at, field_name="extraction.extracted_at"),
        )

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "flow": self.flow,
            "model": self.model,
            "run_id": self.run_id,
            "extracted_at": _format_utc(self.extracted_at),
        }


@dataclass(frozen=True)
class TreeNodeRecord:
    """One node in a hierarchical ``PaperStructureTreeRecord`` matching ``TreeNode``."""

    node_id: str
    title: str
    summary: str
    parent_id: str | None = None
    position: int = 0
    content: str | None = None
    citations: tuple[CitationRecord, ...] = ()
    children_ids: tuple[str, ...] = ()

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "position": int(self.position),
            "title": self.title,
            "summary": self.summary,
            "content": self.content,
            "citations": [c.to_quantmind_dict() for c in self.citations],
            "children_ids": list(self.children_ids),
        }


@dataclass(frozen=True)
class PaperStructureTreeRecord:
    """Causal wrapper around QuantMind's ``PaperStructureTree`` hierarchical artifact."""

    as_of: dt.datetime
    source: SourceRefRecord
    root_node_id: str
    nodes: Mapping[str, TreeNodeRecord]
    source_content_hash: str
    source_title: str | None = None
    available_at: dt.datetime | None = None
    record_id: str = field(default_factory=lambda: str(uuid4()))
    tags: tuple[str, ...] = ()
    item_type: Literal["paper_structure_tree"] = "paper_structure_tree"

    def __post_init__(self) -> None:
        as_of_utc = parse_aware_utc(self.as_of, field_name="as_of")
        object.__setattr__(self, "as_of", as_of_utc)
        if self.available_at is not None:
            avail_utc = parse_aware_utc(self.available_at, field_name="available_at")
            if avail_utc < as_of_utc:
                raise CausalViolationError(
                    f"available_at ({_format_utc(avail_utc)}) precedes as_of "
                    f"({_format_utc(as_of_utc)})"
                )
            object.__setattr__(self, "available_at", avail_utc)
        if not re.fullmatch(r"[0-9a-f]{64}", self.source_content_hash):
            raise ValueError("source_content_hash must be a 64-char lowercase hex sha256")
        if self.source.content_hash is not None and (
            self.source.content_hash != self.source_content_hash
        ):
            raise ValueError("source.content_hash does not match source_content_hash")
        self.validate_topology()

    def validate_topology(self) -> None:
        """Mirror ``quantmind.knowledge._tree.StructureTree.validate()`` fail-closed."""
        if not self.nodes:
            raise ValueError("PaperStructureTree has no nodes")
        if self.root_node_id not in self.nodes:
            raise ValueError("PaperStructureTree root_node_id not present in nodes")
        roots = [n for n in self.nodes.values() if n.parent_id is None]
        if len(roots) != 1 or roots[0].node_id != self.root_node_id:
            raise ValueError("PaperStructureTree must have exactly one declared root")
        for key, node in self.nodes.items():
            if key != node.node_id:
                raise ValueError("PaperStructureTree node map key does not match node_id")
            if node.parent_id is not None:
                parent = self.nodes.get(node.parent_id)
                if parent is None or node.node_id not in parent.children_ids:
                    raise ValueError("PaperStructureTree parent/children links inconsistent")
            if len(set(node.children_ids)) != len(node.children_ids):
                raise ValueError("PaperStructureTree contains duplicate child links")
            for cid in node.children_ids:
                child = self.nodes.get(cid)
                if child is None or child.parent_id != node.node_id:
                    raise ValueError("PaperStructureTree child/parent link mismatch")
        # Cycle + reachability + QuantMind child-page containment check
        page_sets: dict[str, set[int]] = {
            nid: {int(c.page) for c in nd.citations if c.page is not None}
            for nid, nd in self.nodes.items()
        }
        visited: set[str] = set()
        active: set[str] = set()

        def _visit(nid: str) -> None:
            if nid in active:
                raise ValueError("PaperStructureTree contains a cycle")
            if nid in visited:
                return
            active.add(nid)
            for cid in self.nodes[nid].children_ids:
                if not page_sets[cid].issubset(page_sets[nid]):
                    raise ValueError(
                        "PaperStructureTree child citation pages are not contained in parent"
                    )
                _visit(cid)
            active.remove(nid)
            visited.add(nid)

        _visit(self.root_node_id)
        if visited != set(self.nodes.keys()):
            raise ValueError("PaperStructureTree contains unreachable nodes")

    @property
    def effective_time(self) -> dt.datetime:
        return self.available_at if self.available_at is not None else self.as_of

    @property
    def citations(self) -> tuple[CitationRecord, ...]:
        collected: list[CitationRecord] = []
        for nid in sorted(self.nodes.keys()):
            collected.extend(self.nodes[nid].citations)
        return tuple(collected)

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "id": self.record_id,
            "item_type": self.item_type,
            "as_of": _format_utc(self.as_of),
            "available_at": (
                _format_utc(self.available_at) if self.available_at is not None else None
            ),
            "source": self.source.to_quantmind_dict(),
            "source_title": self.source_title,
            "source_content_hash": self.source_content_hash,
            "root_node_id": self.root_node_id,
            "nodes": {
                nid: self.nodes[nid].to_quantmind_dict() for nid in sorted(self.nodes.keys())
            },
            "tags": list(self.tags),
        }


@dataclass(frozen=True)
class FactorRecord:
    """Causal factor card matching ``quantmind.knowledge.Factor``."""

    as_of: dt.datetime
    source: SourceRefRecord
    factor_name: str
    universe: str | None = None
    available_at: dt.datetime | None = None
    extraction: ExtractionRefRecord | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    citations: tuple[CitationRecord, ...] = ()
    tags: tuple[str, ...] = ()
    disclaimers: tuple[str, ...] = ()
    record_id: str = field(default_factory=lambda: str(uuid4()))
    item_type: Literal["factor"] = "factor"

    def __post_init__(self) -> None:
        as_of_utc = parse_aware_utc(self.as_of, field_name="as_of")
        object.__setattr__(self, "as_of", as_of_utc)
        if self.available_at is not None:
            avail_utc = parse_aware_utc(self.available_at, field_name="available_at")
            if avail_utc < as_of_utc:
                raise CausalViolationError("available_at precedes as_of on FactorRecord")
            object.__setattr__(self, "available_at", avail_utc)
        if not self.factor_name.strip():
            raise ValueError("FactorRecord.factor_name must be non-empty")
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence={self.confidence!r}")

    @property
    def effective_time(self) -> dt.datetime:
        return self.available_at if self.available_at is not None else self.as_of

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "id": self.record_id,
            "item_type": "factor",
            "schema_version": "1.0",
            "as_of": _format_utc(self.as_of),
            "available_at": (
                _format_utc(self.available_at) if self.available_at is not None else None
            ),
            "source": self.source.to_quantmind_dict(),
            "extraction": (
                self.extraction.to_quantmind_dict() if self.extraction is not None else None
            ),
            "confidence": self.confidence,
            "citations": [c.to_quantmind_dict() for c in self.citations],
            "tags": list(self.tags),
            "disclaimers": list(self.disclaimers),
            "factor_name": self.factor_name,
            "universe": self.universe,
        }

    def to_canonical_dict(self) -> dict[str, Any]:
        return self.to_quantmind_dict()


@dataclass(frozen=True)
class ThesisRecord:
    """Causal investment thesis card matching ``quantmind.knowledge.Thesis``."""

    as_of: dt.datetime
    source: SourceRefRecord
    claim: str
    available_at: dt.datetime | None = None
    extraction: ExtractionRefRecord | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    citations: tuple[CitationRecord, ...] = ()
    tags: tuple[str, ...] = ()
    disclaimers: tuple[str, ...] = ()
    record_id: str = field(default_factory=lambda: str(uuid4()))
    item_type: Literal["thesis"] = "thesis"

    def __post_init__(self) -> None:
        as_of_utc = parse_aware_utc(self.as_of, field_name="as_of")
        object.__setattr__(self, "as_of", as_of_utc)
        if self.available_at is not None:
            avail_utc = parse_aware_utc(self.available_at, field_name="available_at")
            if avail_utc < as_of_utc:
                raise CausalViolationError("available_at precedes as_of on ThesisRecord")
            object.__setattr__(self, "available_at", avail_utc)
        if not self.claim.strip():
            raise ValueError("ThesisRecord.claim must be non-empty")
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence={self.confidence!r}")

    @property
    def effective_time(self) -> dt.datetime:
        return self.available_at if self.available_at is not None else self.as_of

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "id": self.record_id,
            "item_type": "thesis",
            "schema_version": "1.0",
            "as_of": _format_utc(self.as_of),
            "available_at": (
                _format_utc(self.available_at) if self.available_at is not None else None
            ),
            "source": self.source.to_quantmind_dict(),
            "extraction": (
                self.extraction.to_quantmind_dict() if self.extraction is not None else None
            ),
            "confidence": self.confidence,
            "citations": [c.to_quantmind_dict() for c in self.citations],
            "tags": list(self.tags),
            "disclaimers": list(self.disclaimers),
            "claim": self.claim,
        }

    def to_canonical_dict(self) -> dict[str, Any]:
        return self.to_quantmind_dict()


@dataclass(frozen=True)
class NewsRecord:
    """Causal semantic news event card matching ``quantmind.knowledge.News``."""

    as_of: dt.datetime
    source: SourceRefRecord
    headline: str
    event_type: str
    timestamp: dt.datetime
    entities: tuple[str, ...] = ()
    sentiment: Literal["positive", "neutral", "negative"] = "neutral"
    materiality: Literal["low", "medium", "high"] = "medium"
    available_at: dt.datetime | None = None
    extraction: ExtractionRefRecord | None = None
    confidence: Literal["low", "medium", "high"] = "medium"
    citations: tuple[CitationRecord, ...] = ()
    tags: tuple[str, ...] = ()
    disclaimers: tuple[str, ...] = ()
    record_id: str = field(default_factory=lambda: str(uuid4()))
    item_type: Literal["news"] = "news"

    def __post_init__(self) -> None:
        as_of_utc = parse_aware_utc(self.as_of, field_name="as_of")
        ts_utc = parse_aware_utc(self.timestamp, field_name="timestamp")
        object.__setattr__(self, "as_of", as_of_utc)
        object.__setattr__(self, "timestamp", ts_utc)
        if self.available_at is not None:
            avail_utc = parse_aware_utc(self.available_at, field_name="available_at")
            if avail_utc < as_of_utc:
                raise CausalViolationError("available_at precedes as_of on NewsRecord")
            object.__setattr__(self, "available_at", avail_utc)
        if not self.headline.strip():
            raise ValueError("NewsRecord.headline must be non-empty")
        if self.sentiment not in VALID_SENTIMENTS:
            raise ValueError(f"Invalid sentiment={self.sentiment!r}")
        if self.materiality not in VALID_MATERIALITIES:
            raise ValueError(f"Invalid materiality={self.materiality!r}")
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(f"Invalid confidence={self.confidence!r}")

    @property
    def effective_time(self) -> dt.datetime:
        return max(self.as_of, self.timestamp, self.available_at or self.as_of)

    def to_quantmind_dict(self) -> dict[str, Any]:
        return {
            "id": self.record_id,
            "item_type": "news",
            "schema_version": "1.0",
            "as_of": _format_utc(self.as_of),
            "available_at": (
                _format_utc(self.available_at) if self.available_at is not None else None
            ),
            "source": self.source.to_quantmind_dict(),
            "extraction": (
                self.extraction.to_quantmind_dict() if self.extraction is not None else None
            ),
            "confidence": self.confidence,
            "citations": [c.to_quantmind_dict() for c in self.citations],
            "tags": list(self.tags),
            "disclaimers": list(self.disclaimers),
            "headline": self.headline,
            "event_type": self.event_type,
            "timestamp": _format_utc(self.timestamp),
            "entities": list(self.entities),
            "sentiment": self.sentiment,
            "materiality": self.materiality,
        }

    def to_canonical_dict(self) -> dict[str, Any]:
        return self.to_quantmind_dict()


KnowledgeRecord = PaperStructureTreeRecord | FactorRecord | ThesisRecord | NewsRecord


def _coerce_source_ref(raw: Any) -> SourceRefRecord:
    if isinstance(raw, SourceRefRecord):
        return raw
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump(mode="python")
    if not isinstance(raw, Mapping):
        raise ValueError("Record requires a typed `source` mapping or SourceRefRecord")
    return SourceRefRecord(
        kind=str(raw["kind"]),  # type: ignore[arg-type]
        uri=raw.get("uri"),
        fetched_at=raw.get("fetched_at"),
        content_hash=raw.get("content_hash"),
    )


def _coerce_citations(raw: Any) -> tuple[CitationRecord, ...]:
    if not raw:
        return ()
    out: list[CitationRecord] = []
    for item in raw:
        if isinstance(item, CitationRecord):
            out.append(item)
            continue
        if hasattr(item, "model_dump"):
            item = item.model_dump(mode="python")
        if not isinstance(item, Mapping):
            raise ValueError("Citation entry must be a CitationRecord or mapping")
        out.append(
            CitationRecord(
                source_id=str(item["source_id"]),
                page=None if item.get("page") is None else int(item["page"]),
                char_offset=(
                    None if item.get("char_offset") is None else int(item["char_offset"])
                ),
                quote=item.get("quote"),
                tree_id=None if item.get("tree_id") is None else str(item["tree_id"]),
                node_id=None if item.get("node_id") is None else str(item["node_id"]),
            )
        )
    return tuple(out)


def _coerce_extraction(raw: Any) -> ExtractionRefRecord | None:
    if raw is None:
        return None
    if isinstance(raw, ExtractionRefRecord):
        return raw
    if hasattr(raw, "model_dump"):
        raw = raw.model_dump(mode="python")
    if not isinstance(raw, Mapping):
        raise ValueError("ExtractionRef must be an ExtractionRefRecord or mapping")
    return ExtractionRefRecord(
        flow=str(raw["flow"]),
        model=str(raw["model"]),
        extracted_at=raw["extracted_at"],
        run_id=None if raw.get("run_id") is None else str(raw["run_id"]),
    )


def coerce_knowledge_record(raw: KnowledgeRecord | Mapping[str, Any] | Any) -> KnowledgeRecord:
    """Coerce a native QuantMind model, pure-Python record, or dict into a validated record."""
    if isinstance(raw, (PaperStructureTreeRecord, FactorRecord, ThesisRecord, NewsRecord)):
        return raw
    if hasattr(raw, "model_dump"):
        data: Mapping[str, Any] = raw.model_dump(mode="python")
    elif isinstance(raw, Mapping):
        data = raw
    else:
        raise ValueError(f"Unsupported knowledge record type: {type(raw).__name__}")

    item_type = str(data.get("item_type") or data.get("artifact_kind") or "").strip().lower()
    if item_type == "paper_structure_tree":
        nodes_raw = data.get("nodes")
        if not isinstance(nodes_raw, Mapping) or not nodes_raw:
            raise ValueError("PaperStructureTree requires non-empty `nodes` mapping")
        nodes: dict[str, TreeNodeRecord] = {}
        for nid, nd in nodes_raw.items():
            nd_map = nd.model_dump(mode="python") if hasattr(nd, "model_dump") else nd
            if not isinstance(nd_map, Mapping):
                raise ValueError("TreeNode entry must be a mapping")
            nid_s = str(nid)
            nodes[nid_s] = TreeNodeRecord(
                node_id=str(nd_map.get("node_id", nid_s)),
                parent_id=(
                    None if nd_map.get("parent_id") is None else str(nd_map["parent_id"])
                ),
                position=int(nd_map.get("position", 0)),
                title=str(nd_map["title"]),
                summary=str(nd_map["summary"]),
                content=nd_map.get("content"),
                citations=_coerce_citations(nd_map.get("citations")),
                children_ids=tuple(str(c) for c in (nd_map.get("children_ids") or ())),
            )
        return PaperStructureTreeRecord(
            record_id=str(data.get("id", uuid4())),
            as_of=data.get("as_of"),  # type: ignore[arg-type]
            available_at=data.get("available_at"),
            source=_coerce_source_ref(data.get("source")),
            source_title=data.get("source_title"),
            source_content_hash=str(data["source_content_hash"]),
            root_node_id=str(data["root_node_id"]),
            nodes=nodes,
            tags=tuple(str(t) for t in (data.get("tags") or ())),
        )
    if item_type == "factor":
        return FactorRecord(
            record_id=str(data.get("id", uuid4())),
            as_of=data.get("as_of"),  # type: ignore[arg-type]
            available_at=data.get("available_at"),
            source=_coerce_source_ref(data.get("source")),
            extraction=_coerce_extraction(data.get("extraction")),
            confidence=str(data.get("confidence", "medium")),  # type: ignore[arg-type]
            citations=_coerce_citations(data.get("citations")),
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            disclaimers=tuple(str(d) for d in (data.get("disclaimers") or ())),
            factor_name=str(data["factor_name"]),
            universe=data.get("universe"),
        )
    if item_type == "thesis":
        return ThesisRecord(
            record_id=str(data.get("id", uuid4())),
            as_of=data.get("as_of"),  # type: ignore[arg-type]
            available_at=data.get("available_at"),
            source=_coerce_source_ref(data.get("source")),
            extraction=_coerce_extraction(data.get("extraction")),
            confidence=str(data.get("confidence", "medium")),  # type: ignore[arg-type]
            citations=_coerce_citations(data.get("citations")),
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            disclaimers=tuple(str(d) for d in (data.get("disclaimers") or ())),
            claim=str(data["claim"]),
        )
    if item_type == "news":
        return NewsRecord(
            record_id=str(data.get("id", uuid4())),
            as_of=data.get("as_of"),  # type: ignore[arg-type]
            available_at=data.get("available_at"),
            source=_coerce_source_ref(data.get("source")),
            extraction=_coerce_extraction(data.get("extraction")),
            confidence=str(data.get("confidence", "medium")),  # type: ignore[arg-type]
            citations=_coerce_citations(data.get("citations")),
            tags=tuple(str(t) for t in (data.get("tags") or ())),
            disclaimers=tuple(str(d) for d in (data.get("disclaimers") or ())),
            headline=str(data["headline"]),
            event_type=str(data.get("event_type", "general")),
            timestamp=data.get("timestamp", data.get("as_of")),  # type: ignore[arg-type]
            entities=tuple(
                str(e).strip().upper()
                for e in (data.get("entities") or ())
                if str(e).strip()
            ),
            sentiment=str(data.get("sentiment", "neutral")),  # type: ignore[arg-type]
            materiality=str(data.get("materiality", "medium")),  # type: ignore[arg-type]
        )
    raise ValueError(
        f"Unsupported knowledge item_type={item_type!r}; expected one of {sorted(VALID_ITEM_TYPES)}"
    )


# ---------------------------------------------------------------------------
# Subprocess Bridge to Isolated QuantMind v0.2.0 Virtualenv
# ---------------------------------------------------------------------------

_BRIDGE_PROBE_CODE = r"""
import json, sys
import quantmind
from quantmind import knowledge as qk

payload = json.loads(sys.stdin.read() or "{}")
action = payload.get("action", "probe")

if action == "probe":
    out = {
        "ok": True,
        "quantmind_version": getattr(quantmind, "__version__", "unknown"),
        "available_models": [
            n
            for n in (
                "News",
                "Factor",
                "Thesis",
                "PaperStructureTree",
                "Citation",
                "SourceRef",
                "TreeNode",
            )
            if hasattr(qk, n)
        ],
    }
    sys.stdout.write(json.dumps(out, sort_keys=True))
elif action == "validate_records":
    results = []
    for rec in payload.get("records", []):
        kind = rec.get("item_type") or rec.get("artifact_kind")
        if kind == "news":
            obj = qk.News.model_validate(rec)
            dumped = obj.model_dump(mode="json")
        elif kind == "factor":
            obj = qk.Factor.model_validate(rec)
            dumped = obj.model_dump(mode="json")
        elif kind == "thesis":
            obj = qk.Thesis.model_validate(rec)
            dumped = obj.model_dump(mode="json")
        elif kind == "paper_structure_tree":
            # Validate StructureTree topology + SourceRef + Citation via QuantMind models
            src = qk.SourceRef.model_validate(rec["source"])
            nodes = {}
            for nid, nd in rec["nodes"].items():
                tn = qk.TreeNode.model_validate(nd)
                nodes[tn.node_id] = tn
            tree = qk.StructureTree(root_node_id=rec["root_node_id"], nodes=nodes)
            tree.validate()
            dumped = {
                "item_type": "paper_structure_tree",
                "root_node_id": str(tree.root_node_id),
                "node_count": len(tree.nodes),
                "source": src.model_dump(mode="json"),
            }
        else:
            raise ValueError(f"Unsupported kind={kind!r}")
        results.append({"item_type": kind, "validated": True, "dumped": dumped})
    sys.stdout.write(
        json.dumps({"ok": True, "count": len(results), "results": results}, sort_keys=True)
    )
else:
    raise ValueError(f"Unknown action={action!r}")
"""


class QuantMindSubprocessBridge:
    """CPU-only JSON bridge invoking the isolated QuantMind v0.2.0 ``.venv`` when present."""

    def __init__(
        self,
        *,
        quantmind_python: Path | str | None = None,
        quantmind_root: Path | str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.root = (
            default_quantmind_root() if quantmind_root is None else Path(quantmind_root)
        )
        self.python_executable = (
            default_quantmind_python(self.root)
            if quantmind_python is None
            else Path(quantmind_python)
        )
        self.timeout_s = float(timeout_s)

    def is_available(self) -> bool:
        return self.python_executable.is_file()

    def _run_bridge(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        if not self.is_available():
            raise FileNotFoundError(
                f"QuantMind virtualenv python not found at {self.python_executable}; "
                "use pure-Python schema fallback or set MARS_TITAN_QUANTMIND_PYTHON."
            )
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        proc = subprocess.run(
            [str(self.python_executable), "-c", _BRIDGE_PROBE_CODE],
            input=json.dumps(payload, ensure_ascii=False),
            text=True,
            capture_output=True,
            timeout=self.timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"QuantMind bridge failed (exit={proc.returncode}): {proc.stderr.strip()}"
            )
        return dict(json.loads(proc.stdout))

    def probe(self) -> dict[str, Any]:
        """Inspect QuantMind runtime version and exported knowledge schemas."""
        return self._run_bridge({"action": "probe"})

    def validate_records(self, records: Sequence[KnowledgeRecord]) -> dict[str, Any]:
        """Round-trip records through native QuantMind Pydantic v2 ``extra='forbid'`` schemas."""
        serialized: list[dict[str, Any]] = []
        for rec in records:
            if isinstance(rec, PaperStructureTreeRecord):
                serialized.append(rec.to_canonical_dict())
            else:
                serialized.append(rec.to_quantmind_dict())
        return self._run_bridge({"action": "validate_records", "records": serialized})


# ---------------------------------------------------------------------------
# (a) CausalQuantMindKnowledgeIndex
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndexedKnowledgeEntry:
    """One immutable entry inside ``CausalQuantMindKnowledgeIndex`` with SHA-256 provenance."""

    record: KnowledgeRecord
    record_sha256: str
    effective_time: dt.datetime


class CausalQuantMindKnowledgeIndex:
    """Strictly causal, provenance-tracked index over QuantMind knowledge artifacts.

    Enforces:
      - Mandatory timezone-aware ``as_of`` on every ingested ``PaperStructureTree``,
        ``Factor``, ``Thesis``, or ``News`` record.
      - Fail-closed ``strictly_pre_2024`` seal (``effective_time < 2024-01-01T00:00:00Z``).
      - Deterministic per-record and index-wide ``sha256`` provenance hashes.
      - Strict point-in-time retrieval via ``query_as_of(cutoff_utc)``.
    """

    def __init__(
        self,
        *,
        strictly_pre_2024: bool = True,
        max_cutoff_utc: dt.datetime | None = None,
        require_citations: bool = False,
    ) -> None:
        self.strictly_pre_2024: bool = bool(strictly_pre_2024)
        self.require_citations: bool = bool(require_citations)
        self.max_cutoff_utc: dt.datetime | None = (
            PRE_2024_CUTOFF_UTC
            if self.strictly_pre_2024
            else (
                None
                if max_cutoff_utc is None
                else parse_aware_utc(max_cutoff_utc, field_name="max_cutoff_utc")
            )
        )
        if self.strictly_pre_2024 and max_cutoff_utc is not None:
            cand = parse_aware_utc(max_cutoff_utc, field_name="max_cutoff_utc")
            self.max_cutoff_utc = min(cand, PRE_2024_CUTOFF_UTC)
        self._entries: dict[str, IndexedKnowledgeEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def ingest(
        self, raw_record: KnowledgeRecord | Mapping[str, Any] | Any
    ) -> IndexedKnowledgeEntry:
        """Validate causality + citation provenance and add one record (idempotent by digest)."""
        record = coerce_knowledge_record(raw_record)
        eff_time = record.effective_time
        if self.strictly_pre_2024 and eff_time >= PRE_2024_CUTOFF_UTC:
            raise CausalViolationError(
                f"Fail-closed pre-2024 seal violation on {record.item_type} "
                f"(id={record.record_id}): effective_time={_format_utc(eff_time)} >= 2024-01-01Z"
            )
        if self.max_cutoff_utc is not None and eff_time >= self.max_cutoff_utc:
            raise CausalViolationError(
                f"Record {record.record_id} effective_time={_format_utc(eff_time)} "
                f">= max_cutoff_utc={_format_utc(self.max_cutoff_utc)}"
            )
        if self.require_citations and not record.citations:
            raise CausalViolationError(
                f"Record {record.record_id} ({record.item_type}) has no citations "
                "while require_citations=True"
            )

        canonical = record.to_canonical_dict()
        digest = _stable_json_sha256(canonical)
        entry = IndexedKnowledgeEntry(
            record=record,
            record_sha256=digest,
            effective_time=eff_time,
        )
        self._entries[record.record_id] = entry
        return entry

    def ingest_many(
        self, records: Iterable[KnowledgeRecord | Mapping[str, Any] | Any]
    ) -> list[IndexedKnowledgeEntry]:
        return [self.ingest(rec) for rec in records]

    def query_as_of(
        self,
        cutoff_utc: dt.datetime | str,
        *,
        item_types: Sequence[str] | None = None,
        entity: str | None = None,
        tags: Sequence[str] | None = None,
        require_citations: bool = False,
    ) -> list[IndexedKnowledgeEntry]:
        """Return all records causally observable at or before ``cutoff_utc`` (sorted by time)."""
        cutoff = parse_aware_utc(cutoff_utc, field_name="cutoff_utc")
        if self.strictly_pre_2024 and cutoff >= PRE_2024_CUTOFF_UTC:
            raise CausalViolationError(
                f"query_as_of cutoff={_format_utc(cutoff)} violates strictly_pre_2024 seal"
            )
        type_filter = None if item_types is None else {str(t).lower() for t in item_types}
        tag_filter = None if tags is None else {str(t).lower() for t in tags}
        ent_upper = None if entity is None else str(entity).strip().upper()

        matched: list[IndexedKnowledgeEntry] = []
        for entry in self._entries.values():
            if entry.effective_time > cutoff:
                continue
            rec = entry.record
            if type_filter is not None and rec.item_type not in type_filter:
                continue
            if require_citations and not rec.citations:
                continue
            if tag_filter is not None:
                rec_tags = {t.lower() for t in rec.tags}
                if not (rec_tags & tag_filter):
                    continue
            if ent_upper is not None:
                if isinstance(rec, NewsRecord):
                    if ent_upper not in rec.entities:
                        continue
                elif isinstance(rec, FactorRecord):
                    if (rec.universe or "").upper() != ent_upper and ent_upper not in rec.tags:
                        continue
                else:
                    if ent_upper not in {t.upper() for t in rec.tags}:
                        continue
            matched.append(entry)
        matched.sort(key=lambda e: (e.effective_time, e.record_sha256))
        return matched

    @property
    def index_sha256(self) -> str:
        digests = sorted(e.record_sha256 for e in self._entries.values())
        return _stable_json_sha256(
            {
                "schema_version": SCHEMA_VERSION,
                "strictly_pre_2024": self.strictly_pre_2024,
                "record_digests": digests,
            }
        )

    def export_manifest(self) -> dict[str, Any]:
        """Export a deterministic provenance manifest (zero local paths, git-safe)."""
        counts: dict[str, int] = {k: 0 for k in sorted(VALID_ITEM_TYPES)}
        times: list[dt.datetime] = []
        n_cited = 0
        for entry in self._entries.values():
            counts[entry.record.item_type] = counts.get(entry.record.item_type, 0) + 1
            times.append(entry.effective_time)
            if entry.record.citations:
                n_cited += 1
        return {
            "schema_version": SCHEMA_VERSION,
            "quantmind_native_available": QUANTMIND_NATIVE_AVAILABLE,
            "strictly_pre_2024": self.strictly_pre_2024,
            "total_records": len(self._entries),
            "cited_records": n_cited,
            "counts_by_type": counts,
            "min_effective_time_utc": _format_utc(min(times)) if times else None,
            "max_effective_time_utc": _format_utc(max(times)) if times else None,
            "index_sha256": self.index_sha256,
        }


# ---------------------------------------------------------------------------
# (b) Causal News-Factor Enrichment (`extract_causal_news_factor_enrichment`)
# ---------------------------------------------------------------------------


def score_financial_text_polarity(text: str) -> float:
    """Deterministic bilingual (EN + ZH) financial polarity in ``[-1.0, +1.0]``."""
    if not text:
        return 0.0
    lower = text.lower()
    words = _EN_WORD_RE.findall(lower)
    pos_en = sum(1 for w in words if w in _POS_LEXICON)
    neg_en = sum(1 for w in words if w in _NEG_LEXICON)
    # Disambiguate "guidance cut" / "dividend cut" (negative) vs "rate cut" (positive easing)
    if "rate cut" in lower:
        pass
    elif "cut" in words:
        pos_en = max(0, pos_en - words.count("cut"))
        neg_en += words.count("cut")
    pos_zh = sum(1 for tok in _CN_POS_TOKENS if tok in text)
    neg_zh = sum(1 for tok in _CN_NEG_TOKENS if tok in text)
    pos = pos_en + pos_zh
    neg = neg_en + neg_zh
    tot = pos + neg
    return float((pos - neg) / tot) if tot > 0 else 0.0


def classify_quantmind_news_taxonomy(
    text: str,
    *,
    event_type: str = "",
    tags: Sequence[str] = (),
) -> dict[str, float]:
    """Map headline/event text + QuantMind ``event_type``/``tags`` onto the 6 taxonomy channels."""
    combined = " ".join([text or "", event_type or "", " ".join(str(t) for t in tags)])
    hits: dict[str, float] = {}
    et_norm = (event_type or "").strip().lower()
    for cat in QUANTMIND_EVENT_TAXONOMY:
        matched = bool(_TAXONOMY_PATTERNS[cat].search(combined)) or (et_norm == cat)
        hits[cat] = 1.0 if matched else 0.0
    return hits


def assign_strictly_causal_session_date(
    timestamp_utc: dt.datetime,
    *,
    market: Literal["US", "CN"],
) -> dt.date:
    """Map an aware UTC timestamp to the first trading weekday AFTER market-close cutoff.

    - US: events at or after ``16:00 America/New_York`` (or Sat/Sun) roll to the next weekday.
    - CN: events at or after ``15:00 Asia/Shanghai`` (or Sat/Sun) roll to the next weekday.
    """
    ts_utc = parse_aware_utc(timestamp_utc, field_name="timestamp_utc")
    mkt = market.upper()
    if mkt == "US":
        local = ts_utc.astimezone(US_EXCHANGE_TZ)
        close_hour = 16
    elif mkt == "CN":
        local = ts_utc.astimezone(CN_EXCHANGE_TZ)
        close_hour = 15
    else:
        raise ValueError(f"Unsupported market={market!r}; expected 'US' or 'CN'")

    day = local.date()
    if local.weekday() >= 5:
        while day.weekday() >= 5:
            day += dt.timedelta(days=1)
        return day
    if local.hour >= close_hour:
        day += dt.timedelta(days=1)
        while day.weekday() >= 5:
            day += dt.timedelta(days=1)
    return day


@dataclass(frozen=True)
class CausalNewsFactorEnrichmentResult:
    """Strictly causal, zero-leak numerical news-factor enrichment aligned to ``(T, N)``."""

    features: np.ndarray  # float32 [T, N, 14]
    observed_mask: np.ndarray  # bool [T, N]
    feature_names: tuple[str, ...]
    session_epoch_days: np.ndarray  # int64 [T]
    asset_ids: tuple[str, ...]
    provenance_sha256: str
    metadata: dict[str, Any]


def _normalize_raw_events(
    events: (
        CausalQuantMindKnowledgeIndex
        | Sequence[NewsRecord | Mapping[str, Any]]
        | Any
    ),
) -> list[dict[str, Any]]:
    """Normalize heterogeneous real news inputs (index, records, dicts, DataFrame) cleanly."""
    if isinstance(events, CausalQuantMindKnowledgeIndex):
        out: list[dict[str, Any]] = []
        for entry in events._entries.values():
            rec = entry.record
            if isinstance(rec, NewsRecord):
                out.append(
                    {
                        "headline": rec.headline,
                        "event_type": rec.event_type,
                        "as_of": rec.as_of,
                        "available_at": rec.available_at,
                        "timestamp": rec.timestamp,
                        "entities": list(rec.entities),
                        "sentiment": rec.sentiment,
                        "materiality": rec.materiality,
                        "tags": list(rec.tags),
                        "source_id": rec.source.uri or rec.record_id,
                    }
                )
        return out

    if pd is not None and isinstance(events, pd.DataFrame):
        return [dict(row) for row in events.to_dict(orient="records")]

    out_list: list[dict[str, Any]] = []
    for item in events:
        if isinstance(item, NewsRecord):
            out_list.append(
                {
                    "headline": item.headline,
                    "event_type": item.event_type,
                    "as_of": item.as_of,
                    "available_at": item.available_at,
                    "timestamp": item.timestamp,
                    "entities": list(item.entities),
                    "sentiment": item.sentiment,
                    "materiality": item.materiality,
                    "tags": list(item.tags),
                    "source_id": item.source.uri or item.record_id,
                }
            )
        elif hasattr(item, "model_dump"):
            out_list.append(dict(item.model_dump(mode="python")))
        elif isinstance(item, Mapping):
            out_list.append(dict(item))
        else:
            raise ValueError(f"Unsupported event element type: {type(item).__name__}")
    return out_list


def extract_causal_news_factor_enrichment(
    events: CausalQuantMindKnowledgeIndex | Sequence[NewsRecord | Mapping[str, Any]] | Any,
    *,
    session_epoch_days: Sequence[int] | np.ndarray,
    asset_ids: Sequence[str],
    market: Literal["US", "CN"] = "US",
    causal_shift_sessions: int = 1,
    strictly_pre_2024: bool = True,
    on_post_cutoff: Literal["raise", "drop"] = "raise",
    ewma_decay: float = 0.70,
    smooth_bound_limit: float = 8.0,
) -> CausalNewsFactorEnrichmentResult:
    """Convert raw pre-2024 US/CN news feeds into strictly causal ``T+1`` numerical features.

    Zero synthetic data, zero future leakage:
      - Every event MUST carry a timezone-aware ``as_of`` (or ``timestamp``/``published_at``).
      - Events with ``effective_time >= 2024-01-01T00:00:00Z`` fail closed when
        ``strictly_pre_2024=True`` and ``on_post_cutoff="raise"`` (default).
      - Any target session ``epoch_day >= 19723`` fails closed when ``strictly_pre_2024=True``.
      - ``causal_shift_sessions`` MUST be ``>= 1`` (enforced fail-closed so news arriving on
        session ``t`` can ONLY affect session ``t + causal_shift_sessions`` and later!).
      - Macro/central-bank and market-wide events with empty ``entities`` (or ``"MARKET"``/``"*"``)
        broadcast across all active assets at ``t + shift``; firm-specific events attach strictly to
        their matched ``entities`` tickers.
      - Cells with zero real causal events remain ``0.0`` with ``observed_mask[t, n] = False``.
    """
    mkt = market.upper()
    if mkt not in ("US", "CN"):
        raise ValueError(f"Unsupported market={market!r}; expected 'US' or 'CN'")
    if int(causal_shift_sessions) < 1:
        raise CausalViolationError(
            f"causal_shift_sessions must be >= 1 to enforce T+1 zero-leakage, "
            f"got {causal_shift_sessions}"
        )
    if on_post_cutoff not in ("raise", "drop"):
        raise ValueError(f"Invalid on_post_cutoff={on_post_cutoff!r}; expected 'raise' or 'drop'")
    if not (0.0 < float(ewma_decay) < 1.0):
        raise ValueError(f"ewma_decay must be in (0, 1), got {ewma_decay}")

    days_arr = np.asarray(session_epoch_days, dtype=np.int64)
    if days_arr.ndim != 1 or len(days_arr) == 0:
        raise ValueError("session_epoch_days must be a non-empty 1D sequence")
    if len(days_arr) > 1 and not bool(np.all(np.diff(days_arr) > 0)):
        raise ValueError("session_epoch_days must be strictly increasing")
    if strictly_pre_2024 and int(days_arr[-1]) >= PRE_2024_EPOCH_DAY_LIMIT:
        raise CausalViolationError(
            f"Target session_epoch_days contains post-2023 day {int(days_arr[-1])} >= 19723"
        )

    assets = tuple(str(a).strip().upper() for a in asset_ids)
    if not assets:
        raise ValueError("asset_ids must be non-empty")
    asset_to_col = {a: idx for idx, a in enumerate(assets)}

    t_len = len(days_arr)
    n_assets = len(assets)
    n_cats = len(QUANTMIND_EVENT_TAXONOMY)

    signed_sum = np.zeros((t_len, n_assets, n_cats), dtype=np.float64)
    count_sum = np.zeros((t_len, n_assets, n_cats), dtype=np.float64)
    net_sent_num = np.zeros((t_len, n_assets), dtype=np.float64)
    net_sent_den = np.zeros((t_len, n_assets), dtype=np.float64)
    total_events = np.zeros((t_len, n_assets), dtype=np.float64)
    observed_mask = np.zeros((t_len, n_assets), dtype=bool)

    raw_events = _normalize_raw_events(events)
    n_ingested = 0
    n_mapped = 0
    n_dropped_post_cutoff = 0
    n_dropped_out_of_range = 0
    max_source_time: dt.datetime | None = None
    event_digests: list[str] = []

    for idx, ev in enumerate(raw_events):
        raw_as_of = ev.get("as_of", ev.get("timestamp", ev.get("published_at")))
        as_of_utc = parse_aware_utc(raw_as_of, field_name=f"events[{idx}].as_of")
        ts_val = ev.get("timestamp", ev.get("published_at", raw_as_of))
        ts_utc = parse_aware_utc(ts_val, field_name=f"events[{idx}].timestamp")
        avail_raw = ev.get("available_at")
        avail_utc = (
            None
            if avail_raw is None
            else parse_aware_utc(avail_raw, field_name=f"events[{idx}].available_at")
        )
        if avail_utc is not None and avail_utc < as_of_utc:
            raise CausalViolationError(
                f"events[{idx}].available_at precedes as_of"
            )
        eff_time = max(as_of_utc, ts_utc, avail_utc or as_of_utc)
        if strictly_pre_2024 and eff_time >= PRE_2024_CUTOFF_UTC:
            if on_post_cutoff == "raise":
                raise CausalViolationError(
                    f"Fail-closed pre-2024 seal violation at events[{idx}]: "
                    f"effective_time={_format_utc(eff_time)} >= 2024-01-01Z"
                )
            n_dropped_post_cutoff += 1
            continue

        n_ingested += 1
        if max_source_time is None or eff_time > max_source_time:
            max_source_time = eff_time

        headline = str(ev.get("headline") or ev.get("title") or "").strip()
        event_type = str(ev.get("event_type") or "").strip()
        tags_raw = ev.get("tags") or ()
        tags = (
            (tags_raw,) if isinstance(tags_raw, str) else tuple(str(t) for t in tags_raw)
        )
        ents_raw = ev.get("entities")
        if ents_raw is None and ev.get("ticker") is not None:
            ents_raw = [ev["ticker"]]
        if isinstance(ents_raw, str):
            ents = tuple(e.strip().upper() for e in ents_raw.split(",") if e.strip())
        elif ents_raw:
            ents = tuple(str(e).strip().upper() for e in ents_raw if str(e).strip())
        else:
            ents = ()

        # Map effective UTC time -> market-close-adjusted base session date -> T+shift index!
        base_date = assign_strictly_causal_session_date(eff_time, market=mkt)  # type: ignore[arg-type]
        base_day = date_to_epoch_day(base_date)
        if base_day < int(days_arr[0]):
            n_dropped_out_of_range += 1
            continue
        base_pos = int(np.searchsorted(days_arr, base_day, side="left"))
        target_pos = base_pos + int(causal_shift_sessions)
        if target_pos >= t_len:
            n_dropped_out_of_range += 1
            continue

        # Sentiment polarity: combine QuantMind explicit sentiment (if provided) + lexical polarity
        lex_pol = score_financial_text_polarity(headline)
        raw_sent = ev.get("sentiment")
        if isinstance(raw_sent, str) and raw_sent.lower() in _SENTIMENT_SIGN:
            qm_pol = _SENTIMENT_SIGN[raw_sent.lower()]
            polarity = 0.65 * qm_pol + 0.35 * lex_pol if raw_sent.lower() != "neutral" else lex_pol
        elif isinstance(raw_sent, (int, float)) and math.isfinite(float(raw_sent)):
            polarity = float(np.clip(float(raw_sent), -1.0, 1.0))
        else:
            polarity = lex_pol

        mat_str = str(ev.get("materiality", "medium")).strip().lower()
        mat_w = _MATERIALITY_WEIGHT.get(mat_str, 1.0)
        cat_hits = classify_quantmind_news_taxonomy(headline, event_type=event_type, tags=tags)

        # Resolve target asset columns (firm-specific vs market-wide macro/policy broadcast)
        # A broadcast keyword that is also an asset of the grid is that asset ("ALL" = Allstate)
        is_market_wide = (
            not ents
            or any(e in ("*", "MARKET", "ALL") and e not in asset_to_col for e in ents)
            or (
                cat_hits["macro_central_bank_shock"] > 0.0
                and not any(e in asset_to_col for e in ents)
            )
        )
        if is_market_wide:
            cols = np.arange(n_assets, dtype=np.int64)
        else:
            matched_cols = [asset_to_col[e] for e in ents if e in asset_to_col]
            if not matched_cols:
                n_dropped_out_of_range += 1
                continue
            cols = np.asarray(sorted(set(matched_cols)), dtype=np.int64)

        for c_idx, cat_name in enumerate(QUANTMIND_EVENT_TAXONOMY):
            hit = cat_hits[cat_name]
            if hit > 0.0:
                signed_sum[target_pos, cols, c_idx] += hit * mat_w * polarity
                count_sum[target_pos, cols, c_idx] += hit * mat_w

        net_sent_num[target_pos, cols] += mat_w * polarity
        net_sent_den[target_pos, cols] += mat_w
        total_events[target_pos, cols] += 1.0
        observed_mask[target_pos, cols] = True
        n_mapped += 1
        event_digests.append(
            _stable_json_sha256(
                {
                    "eff": _format_utc(eff_time),
                    "target_day": int(days_arr[target_pos]),
                    "headline": headline,
                    "event_type": event_type,
                    "entities": list(ents),
                    "sentiment": round(polarity, 6),
                    "materiality": mat_str,
                }
            )
        )

    # Assemble strictly finite smooth-bounded FP32 [T, N, 14] tensor (0.0 wherever unobserved!)
    lim = float(smooth_bound_limit)

    def _smooth(x: np.ndarray) -> np.ndarray:
        clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return (lim * np.tanh(clean / lim)).astype(np.float32)

    feats = np.zeros((t_len, n_assets, len(ENRICHMENT_FEATURE_NAMES)), dtype=np.float32)
    for c_idx in range(n_cats):
        feats[:, :, c_idx] = _smooth(signed_sum[:, :, c_idx])
        feats[:, :, n_cats + c_idx] = _smooth(np.log1p(np.maximum(count_sum[:, :, c_idx], 0.0)))

    net_sent = np.where(net_sent_den > 1e-12, net_sent_num / np.maximum(net_sent_den, 1e-12), 0.0)
    feats[:, :, 12] = _smooth(net_sent)

    # Causal EWMA event-burst indicator: depends strictly on <= t!
    ewma_state = np.zeros(n_assets, dtype=np.float64)
    burst = np.zeros((t_len, n_assets), dtype=np.float64)
    alpha_e = 1.0 - float(ewma_decay)
    for t in range(t_len):
        cnt_t = np.log1p(np.maximum(total_events[t], 0.0))
        ewma_state = float(ewma_decay) * ewma_state + alpha_e * cnt_t
        # Only populate burst where genuinely observed at t (zero synthetic leakage on quiet days)
        burst[t] = np.where(observed_mask[t], cnt_t - ewma_state, 0.0)
    feats[:, :, 13] = _smooth(burst)

    # Hard invariant: strictly 0.0 on all unobserved cells and 0 NaN/Inf
    feats[~observed_mask] = 0.0
    if not bool(np.isfinite(feats).all()):
        raise RuntimeError("Non-finite values generated in causal news-factor enrichment")

    provenance_sha256 = _stable_json_sha256(
        {
            "schema_version": SCHEMA_VERSION,
            "market": mkt,
            "causal_shift_sessions": int(causal_shift_sessions),
            "strictly_pre_2024": bool(strictly_pre_2024),
            "n_sessions": t_len,
            "first_day": int(days_arr[0]),
            "last_day": int(days_arr[-1]),
            "asset_ids": list(assets),
            "event_digests": sorted(event_digests),
            "features_sha256": hashlib.sha256(feats.tobytes()).hexdigest(),
            "mask_sha256": hashlib.sha256(observed_mask.tobytes()).hexdigest(),
        }
    )

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "market": mkt,
        "causal_shift_sessions": int(causal_shift_sessions),
        "strictly_pre_2024": bool(strictly_pre_2024),
        "n_events_ingested": int(n_ingested),
        "n_events_mapped": int(n_mapped),
        "n_events_dropped_post_cutoff": int(n_dropped_post_cutoff),
        "n_events_dropped_out_of_range": int(n_dropped_out_of_range),
        "max_source_as_of_utc": (
            _format_utc(max_source_time) if max_source_time is not None else None
        ),
        "observed_cells": int(observed_mask.sum()),
        "total_cells": int(t_len * n_assets),
        "observed_rate": float(observed_mask.mean()) if observed_mask.size else 0.0,
        "zero_synthetic_fill": True,
        "quantmind_native_available": QUANTMIND_NATIVE_AVAILABLE,
    }

    return CausalNewsFactorEnrichmentResult(
        features=feats,
        observed_mask=observed_mask,
        feature_names=ENRICHMENT_FEATURE_NAMES,
        session_epoch_days=days_arr,
        asset_ids=assets,
        provenance_sha256=provenance_sha256,
        metadata=metadata,
    )


__all__ = [
    "CausalNewsFactorEnrichmentResult",
    "CausalQuantMindKnowledgeIndex",
    "CausalViolationError",
    "CitationRecord",
    "ENRICHMENT_FEATURE_NAMES",
    "ExtractionRefRecord",
    "FactorRecord",
    "IndexedKnowledgeEntry",
    "KnowledgeRecord",
    "NewsRecord",
    "PRE_2024_CUTOFF_UTC",
    "PRE_2024_EPOCH_DAY_LIMIT",
    "PaperStructureTreeRecord",
    "QUANTMIND_EVENT_TAXONOMY",
    "QUANTMIND_NATIVE_AVAILABLE",
    "QuantMindSubprocessBridge",
    "SCHEMA_VERSION",
    "SourceRefRecord",
    "ThesisRecord",
    "TreeNodeRecord",
    "assign_strictly_causal_session_date",
    "classify_quantmind_news_taxonomy",
    "coerce_knowledge_record",
    "default_quantmind_python",
    "default_quantmind_root",
    "extract_causal_news_factor_enrichment",
    "parse_aware_utc",
    "score_financial_text_polarity",
]
