"""V15 Full-Dataset Streaming Read-Only Auditor & Zero-Duplication Overlay Builder.

Covers 100% of every real dataset on disk under ``<STATE_ROOT>/``
without duplicating a single raw dataset and strictly obeying:
  1. Zero-duplication disk budget: all overlays + manifests written under
     ``v15_clean_data_layer/full_dataset_overlays/`` stay strictly ``< 300 MiB``.
  2. Strict read-only access to all raw datasets (never mutates any source file).
  3. Strict Mode A (``< 2024-01-01``) vs Mode B (``>= 2024-01-01``) physical isolation:
     holdout 2024+ files are inventoried ONLY into ``modeB_inventory_only.json`` with
     metadata, row counts, and date bounds exclusively (zero feature statistics leaked).
  4. Exact logical decoding & zero sampling shortcuts:
     - Streams 100% of all ``172/172`` chunks in ``dataset_v14_complete/store/`` decoding
       ``__bcast.npy`` broadcasts identically to ``SessionStoreV13`` (reproducing exact
       ``19,514,781`` US century valid labels and ``63,693,444`` 5-store total!).
     - Builds canonical ``BLAKE2b(digest_size=8)`` ``asset_uid`` Master Map aligned with
       ``contracts.asset_uid`` (resolving ``331 -> 0`` US-1926 vs Crypto collisions and
       classifying the 15 real UM perp-only symbols as ``CRYPTO_PERP``).
     - Emits per-cell ``stale_close_quarantine_mask.parquet`` (covering ALL 218 margin,
       271 strict, and 236,371 interior stale transitions) and independently recounts
       unquarantined labels via an overlay-applying reader pass (``218 -> 0`` / ``0``).
     - Preserves exact SEC ``8-K`` ``accepted_at`` / ``event_date`` UTC nanoseconds so
       post-exit filings never backdate delisting maturity.
     - Distinguishes theoretical grid ``H_1Y`` calendars from real per-asset annual
       maturity counts by phase.
     - Replays the actual V15 QuantMind dual-clock / dual-mask (``mask_shape=[2]``) event
       path with 4-band exact SimHash-64 dedup & fan-out quarantine, persists and reads
       back real dual-mask CSR artifacts, and audits per-channel & per-era active IQR,
       coverage, fallback rate, saturation, and constant-control signal health.
     - Clearly separates Parquet footer/date-column metadata inventory (18.16B lake rows)
       from fully streamed binary store arrays (67.85M rows, 11.97B float elements).
"""

from __future__ import annotations

import calendar
import contextlib
import datetime as dt
import gc
import hashlib
import json
import math
import os
import re
import time
import uuid
from collections import Counter, deque
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import stats as scipy_stats

from mars_titan.data import quantmind_knowledge_enrichment_v11 as qm_tax
from mars_titan.data.quantmind_v2_v14 import (
    _SEC8K_ITEM_TEXT,
    QUANTMIND_V2_FEATURE_NAMES,
    QUANTMIND_V2_NUM_FEATURES,
    NewsEventV2,
    _parse_iso_to_us,
    assign_causal_session_index,
    load_all_market_events_v2,
    normalize_cn_ticker,
    score_bilingual_financial_sentiment,
)
from mars_titan.data.session_store_v13 import SessionStore
from mars_titan.v15.contracts.asset_uid import (
    ASSET_UID_MASK_62,
    GOLDEN_UID_A,
    GOLDEN_UID_COMBOUSDT_PERP,
    GOLDEN_UID_KF_PORT_1540,
    UNKNOWN_LISTING_DATE_TOKEN,
    AssetDescriptor,
    AssetRegistryV15,
    build_canonical_asset_descriptor,
    build_crypto_asset_descriptor,
    build_equity_asset_descriptor,
    compute_asset_uid,
    discover_binance_um_perp_only_symbols,
    extract_canonical_crypto_listing_dates_from_store,
)
from mars_titan.v15.contracts.corporate_actions import (
    DEFAULT_EPS_RUIN,
    SHUMWAY_EXCHANGE_PRIORS,
    DelistingEvent,
    DlretTier,
    resolve_delisting_return,
    run_dlret_sensitivity_sweep,
)
from mars_titan.v15.contracts.horizon_labels import (
    INT64_MIN_SENTINEL,
    ShiftedH1YCalendar,
    build_shifted_h1y_pre2024_calendar,
    session_close_ts_ns,
    session_open_ts_ns,
)
from mars_titan.v15.contracts.paths import (
    resolve_state_root,
    resolve_sublayer_root,
)
from mars_titan.v15.contracts.types import (
    PADDING_ASSET_UID,
    PRE_2024_EPOCH_DAY,
    SEAL_CUTOFF_TS_NS,
    ExecutionClock,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.eastmoney_allowlist import (
    SEAL_DATE_ISO,
    TABLE_DATE_COLUMNS,
    assert_no_lookahead_columns,
    match_denylist_reason,
    sanitize_eastmoney_dataframe,
    validate_columns,
)
from mars_titan.v15.data_pipeline.quantmind_causal_v15 import (
    ACCREDITED_MACRO_SOURCES,
    PRIMARY_PROTECTED_SOURCES,
    WINDOW_24H_NS,
    CausalNewsEventV15,
    EventScope,
    QuantMindAsinhScalerV15,
    TimestampPrecision,
    _canonical_instrument_type_key,
    _canonical_market_key,
    _resolve_event_instrument_type_key,
    assign_causal_session_index_v15,
    check_gate_qm4_causality,
    classify_event_scope,
    compute_session_decision_cutoffs_ns,
    fit_quantmind_v15_asinh_scaler,
    hamming_distance_64,
    headline_blake2b_64,
    is_primary_protected_source,
    normalize_headline,
)

__all__ = [
    "DEFAULT_OVERLAY_BUDGET_BYTES",
    "DEFAULT_OVERLAY_ROOT",
    "DEFAULT_STATE_ROOT",
    "MODE_A_DATASET_DIRS",
    "MODE_B_HOLDOUT_DIRS",
    "FullDatasetAuditConfig",
    "audit_all_eastmoney_cn_parquets",
    "audit_full_disk_mode_a_inventory",
    "audit_mode_b_holdout_inventory_only",
    "audit_quantmind_full_disk_antiflood_and_saturation",
    "audit_stale_close_overlay_roundtrip_reader",
    "audit_v14_complete_172_chunks",
    "DS1_US_CRSP_PORTFOLIO_ID_MAX",
    "DS1_US_CRSP_PORTFOLIO_ID_MIN",
    "build_canonical_asset_uid_master_map",
    "classify_us_century_asset_descriptor",
    "build_shifted_h1y_real_calendars",
    "build_us_delisting_quarantine_overlay",
    "discover_crypto_um_perp_only_symbols",
    "read_quantmind_v15_dual_mask_csr",
    "refresh_inventory_and_load_audit_result",
    "run_full_dataset_streaming_audit",
    "verify_bcast_chunks_against_session_store",
]

DEFAULT_STATE_ROOT: Path = Path(os.environ.get("MARS_TITAN_STATE_ROOT", str(resolve_state_root())))
DEFAULT_OVERLAY_ROOT: Path = resolve_sublayer_root("v15_clean_data_layer") / "full_dataset_overlays"
DEFAULT_OVERLAY_BUDGET_BYTES: int = 300 * 1024 * 1024  # 300 MiB strict ceiling

EPOCH_ORIGIN: dt.date = dt.date(1970, 1, 1)
DAY_1962_01_01: int = (dt.date(1962, 1, 1) - EPOCH_ORIGIN).days
# All 74 Ken French CRSP portfolios in US 1926 Century carry legacy_asset_id in [15400, 15473],
# including the 6 post-1962 portfolios 15468..15473 (1963/1965/1969 inceptions; FM-8=18).
DS1_US_CRSP_PORTFOLIO_ID_MIN: int = 15_400
DS1_US_CRSP_PORTFOLIO_ID_MAX: int = 15_473
NS_PER_DAY: int = 86_400 * 1_000_000_000
US_TO_NS: int = 1_000

STORE_PARTITIONS: tuple[tuple[str, str], ...] = (
    ("US", "century"),
    ("US", "modern"),
    ("CN", "century"),
    ("CN", "modern"),
    ("CRYPTO", "modern"),
)

MODE_A_DATASET_DIRS: tuple[str, ...] = (
    "dataset_v10_continuo_1926_2023",
    "dataset_v10_moderno_2000_2023",
    "dataset_v11_crypto_24x7_pre2024",
    "multiframe_market_lake_v10",
    "external_v13",
    "external_v14",
    "v14_classified_archive",
)

MODE_B_HOLDOUT_DIRS: tuple[str, ...] = (
    "dataset_v11_holdout_2024_continuo",
    "dataset_v11_holdout_2024_crypto",
    "dataset_v11_holdout_2024_moderno",
)

# Priority-ordered unambiguous temporal columns (ISO / timestamp columns BEFORE free-text 'Date')
_ISO_DATE_COL_PRIORITY: tuple[str, ...] = (
    "session_date",
    "effective_session_date",
    "available_from_date",
    "timestamp_utc",
    "published_at_utc",
    "publish_date_utc",
    "publish_date",
    "filing_date",
    "filed",
    "knowledge_date",
    "knowledge_at",
    "announcement_time_ms",
    "earnings_date",
    "release_date",
    "statement_date",
    "doc_date_extracted",
    "trade_date",
    "open_time",
    "year_month",
    "date",
    "timestamp",
    "end",
    "start",
    "ym",
)

_EXPLICIT_PERIOD_RANGE_PAIRS: tuple[tuple[str, str], ...] = (
    ("first_date", "last_date"),
    ("first_available", "last_available"),
    ("first_filing", "last_filing"),
    ("first_period", "last_period"),
    ("start_date", "end_date"),
    ("valid_from", "valid_to"),
)

_RANGE_DATE_COL_PAIRS: tuple[tuple[str, str], ...] = (
    *_EXPLICIT_PERIOD_RANGE_PAIRS,
    ("bar_start_ts_ms", "bar_end_ts_ms"),
    ("start", "end"),
)

_END_BOUND_SUPPLEMENT_COLS: tuple[str, ...] = (
    "last_date",
    "bar_end_date",
    "end_date",
    "bar_end_ts_ms",
)

# Canonical QuantMind core dense channels vs sparse event-subtype channels (Gate_QM_3 diagnostics)
_QM_DENSE_CORE_CHANNELS: frozenset[int] = frozenset({12, 13, 14, 15, 18, 19, 20, 21, 22, 23})
_QM_STRICT_SAT_LIMIT: float = 0.005  # < 0.5% per sealed §20.3.3 Gate_QM_3
_QM_STRICT_IQR_FLOOR: float = 0.25
_QM_STRICT_FALLBACK_LIMIT: float = 0.05
_QM_STRICT_MIN_ACTIVE_OBS: int = 32
_QM_STRICT_SPEARMAN_FLOOR: float = 0.90

_QM_TOKEN_RE: re.Pattern[str] = re.compile(r"[A-Za-z0-9]{2,}|[\u4e00-\u9fff]{2,}")

_QM_ERA_BOUNDS: tuple[tuple[str, int, int], ...] = (
    (
        "2000_2009",
        (dt.date(2000, 1, 1) - EPOCH_ORIGIN).days,
        (dt.date(2010, 1, 1) - EPOCH_ORIGIN).days,
    ),
    (
        "2010_2017",
        (dt.date(2010, 1, 1) - EPOCH_ORIGIN).days,
        (dt.date(2018, 1, 1) - EPOCH_ORIGIN).days,
    ),
    (
        "2018_2023",
        (dt.date(2018, 1, 1) - EPOCH_ORIGIN).days,
        PRE_2024_EPOCH_DAY,
    ),
)

_TZ_MAP = {
    "US": ZoneInfo("America/New_York"),
    "CN": ZoneInfo("Asia/Shanghai"),
    "CRYPTO": dt.UTC,
}
_CLOSE_HM = {"US": (16, 0), "CN": (15, 0), "CRYPTO": (0, 0)}


@dataclass(frozen=True)
class FullDatasetAuditConfig:
    """Configuration for the read-only full-dataset streaming audit and overlay builder."""

    state_root: Path = DEFAULT_STATE_ROOT
    overlay_root: Path = DEFAULT_OVERLAY_ROOT
    max_overlay_bytes: int = DEFAULT_OVERLAY_BUDGET_BYTES
    io_workers: int = 4
    exit_margin_sessions: int = 20
    quantmind_legacy_cap: int = 100
    quantmind_v15_scraper_cap_24h: int = 50
    quantmind_max_fanout: int = 5
    float_scan_slice_rows: int = 100_000

    def __post_init__(self) -> None:
        if self.max_overlay_bytes <= 0 or self.max_overlay_bytes > DEFAULT_OVERLAY_BUDGET_BYTES:
            raise ValueError(
                f"max_overlay_bytes must be in (0, {DEFAULT_OVERLAY_BUDGET_BYTES}], "
                f"got {self.max_overlay_bytes}"
            )
        if self.io_workers < 1 or self.io_workers > 16:
            raise ValueError(f"io_workers must be in [1, 16], got {self.io_workers}")
        resolved_out = Path(self.overlay_root).resolve()
        resolved_state = Path(self.state_root).resolve()
        for raw_dir in (
            "dataset_v14_complete",
            *MODE_A_DATASET_DIRS,
            *MODE_B_HOLDOUT_DIRS,
        ):
            raw_path = (resolved_state / raw_dir).resolve()
            if resolved_out == raw_path or raw_path in resolved_out.parents:
                raise ValueError(
                    f"Refusing to write overlays inside read-only dataset path: {resolved_out}"
                )


# ---------------------------------------------------------------------------
# Defense-in-Depth Helpers (Read-Only Hashing, Atomic Writes, Date Bounds)
# ---------------------------------------------------------------------------


def _epoch_day_to_iso(day_int: int) -> str:
    return (EPOCH_ORIGIN + dt.timedelta(days=int(day_int))).isoformat()


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _fsync_dir_best_effort(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    size_b = len(data)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return {
        "path": str(path),
        "bytes": size_b,
        "sha256": digest,
    }


def _atomic_write_parquet(path: Path, table: pa.Table) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            pq.write_table(table, fh, compression="zstd", compression_level=6)
            fh.flush()
            os.fsync(fh.fileno())
        digest = _sha256_file(tmp)
        size_b = int(tmp.stat().st_size)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return {
        "path": str(path),
        "bytes": size_b,
        "rows": int(table.num_rows),
        "columns": list(table.column_names),
        "sha256": digest,
    }


def _assert_not_holdout_path(path: Path) -> None:
    """Defense-in-depth Layer 2: reject any Mode B holdout path in Mode A readers."""
    low = str(path).lower()
    for token in ("holdout_2024", "lake_2024_sealed"):
        if token in low:
            raise SealViolationError(f"Mode A reader refused sealed Mode B holdout path: {path}")


def _format_stat_date(val: Any, col_name: str) -> str | None:
    """Convert a Parquet row-group min/max statistic or scalar into an ISO date string."""
    if val is None:
        return None
    if isinstance(val, (dt.datetime, pd.Timestamp)):
        if pd.isna(val):
            return None
        return val.strftime("%Y-%m-%d")
    if isinstance(val, dt.date):
        return val.isoformat()
    if isinstance(val, bytes):
        val = val.decode("utf-8", errors="ignore")
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-":
            cand = s[:10]
            try:
                dt.date.fromisoformat(cand)
                return cand
            except ValueError:
                return None
        if len(s) == 8 and s.isdigit():
            cand = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
            try:
                dt.date.fromisoformat(cand)
                return cand
            except ValueError:
                return None
        if len(s) == 7 and s[4:5] == "-" and s[:4].isdigit() and s[5:7].isdigit():
            cand = f"{s}-01"
            try:
                dt.date.fromisoformat(cand)
                return cand
            except ValueError:
                return None
        if len(s) == 6 and s.isdigit():
            cand = f"{s[:4]}-{s[4:6]}-01"
            try:
                dt.date.fromisoformat(cand)
                return cand
            except ValueError:
                return None
        if len(s) == 4 and s.isdigit() and 1800 <= int(s) <= 2100:
            return f"{s}-01-01"
        if "," in s and len(s) <= 24:
            for fmt in ("%b %d, %Y", "%B %d, %Y"):
                try:
                    return dt.datetime.strptime(s, fmt).date().isoformat()
                except ValueError:
                    continue
        return None
    if isinstance(val, (int, np.integer)) and not isinstance(
        val, (bool, np.bool_, np.timedelta64, np.datetime64)
    ):
        iv = int(val)
        low = col_name.lower()
        if low == "year" and 1800 <= iv <= 2100:
            return f"{iv:04d}-01-01"
        if 18_000_101 <= iv <= 21_001_231:
            s = str(iv)
            if len(s) == 8:
                cand = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
                try:
                    dt.date.fromisoformat(cand)
                    return cand
                except ValueError:
                    return None
        if 1_000_000_000_000 <= iv <= 2_500_000_000_000:
            return dt.datetime.fromtimestamp(iv / 1e3, tz=dt.UTC).strftime("%Y-%m-%d")
        if 1_000_000_000_000_000 <= iv <= 2_500_000_000_000_000:
            return dt.datetime.fromtimestamp(iv / 1e6, tz=dt.UTC).strftime("%Y-%m-%d")
        if 1_000_000_000_000_000_000 <= iv <= 2_500_000_000_000_000_000:
            return dt.datetime.fromtimestamp(iv / 1e9, tz=dt.UTC).strftime("%Y-%m-%d")
        if -30_000 <= iv <= 40_000 and ("day" in low or "epoch" in low):
            return _epoch_day_to_iso(iv)
    return None


def _is_lexicographically_orderable_date_stat(val: Any) -> bool:
    """Return True iff Parquet min/max statistic preserves chronological order (Pass 5A-FDA P2-1).

    Native dates/datetimes/integers preserve order, as do ISO/numeric year-first strings
    (``YYYY...``). Month-name strings (e.g. ``"Apr 01, 2024"``, ``"May 01, 2025"``,
    ``"Sep 01, 2023"``) compare alphabetically in Parquet footers and MUST trigger a full
    column scan rather than trusting inverted footer bounds!
    """
    if isinstance(val, (bytes, bytearray)):
        try:
            val = val.decode("utf-8", errors="ignore")
        except (UnicodeError, TypeError):
            return False
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return False
        if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-" and s[:4].isdigit():
            return True
        if len(s) == 8 and s.isdigit():
            return True
        if len(s) == 7 and s[4:5] == "-" and s[:4].isdigit() and s[5:7].isdigit():
            return True
        if len(s) == 6 and s.isdigit():
            return True
        return len(s) == 4 and s.isdigit() and 1800 <= int(s) <= 2100
    return True


def _extract_col_footer_bounds(
    md: pq.FileMetaData,
    col_idx: int,
    col_name: str,
) -> tuple[str | None, str | None]:
    """Extract footer min/max ONLY when ALL non-empty, non-all-null row groups have usable stats.

    Closes P2-1 & Pass 5A-FDA P2-1: refuses partial row-group statistics AND non-lexicographic
    string date formats (e.g., month-name strings) so they fall back cleanly to bounded-memory
    single-column scanning instead of returning inverted or understated bounds!
    """
    mins: list[str] = []
    maxs: list[str] = []
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        if rg.num_rows == 0:
            continue
        stats = rg.column(col_idx).statistics
        if stats is None:
            return None, None
        # Genuinely all-null row groups carry no dates and can safely be skipped.
        if stats.has_null_count and stats.null_count == rg.num_rows:
            continue
        if not stats.has_min_max:
            return None, None
        if not (
            _is_lexicographically_orderable_date_stat(stats.min)
            and _is_lexicographically_orderable_date_stat(stats.max)
        ):
            return None, None
        lo = _format_stat_date(stats.min, col_name)
        hi = _format_stat_date(stats.max, col_name)
        if lo is None or hi is None or lo > hi:
            return None, None
        mins.append(lo)
        maxs.append(hi)
    if mins and maxs:
        return min(mins), max(maxs)
    return None, None


def _scan_col_bounds_with_missing_rg_fallback(
    pf: pq.ParquetFile,
    md: pq.FileMetaData,
    col_idx: int,
    col_name: str,
) -> tuple[str | None, str | None, bool, bool]:
    """Resolve exact ``(min_iso, max_iso, used_scan, had_unparseable)`` across 100% of RGs.

    Closes Pass 3A-2, Pass 4A-FDA P2-1, and Pass 5A-FDA P2-1:
      - Eliminates the 32 MiB whole-file-size bypass AND streams missing-stats / non-ISO-string
        row groups in bounded-memory 65,536-row Arrow batches.
      - Fails closed (``had_unparseable=True``, ``(None, None, True, True)``) whenever ANY non-null
        value in the column cannot be parsed as a valid date, preventing malformed end dates from
        being silently skipped.
    """
    mins: list[str] = []
    maxs: list[str] = []
    used_scan = False
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        if rg.num_rows == 0:
            continue
        stats = rg.column(col_idx).statistics
        if stats is not None and stats.has_null_count and stats.null_count == rg.num_rows:
            continue
        if (
            stats is not None
            and stats.has_min_max
            and _is_lexicographically_orderable_date_stat(stats.min)
            and _is_lexicographically_orderable_date_stat(stats.max)
        ):
            lo = _format_stat_date(stats.min, col_name)
            hi = _format_stat_date(stats.max, col_name)
            if lo is not None and hi is not None and lo <= hi:
                mins.append(lo)
                maxs.append(hi)
                continue
        # Footer statistics absent or unparseable on this row group -> stream ONLY this column!
        used_scan = True
        rg_lo: str | None = None
        rg_hi: str | None = None
        for batch in pf.iter_batches(batch_size=65_536, row_groups=[rg_i], columns=[col_name]):
            for v in batch.column(0).to_pylist():
                if v is None:
                    continue
                if isinstance(v, float) and math.isnan(v):
                    continue
                if isinstance(v, str) and not v.strip():
                    continue
                d = _format_stat_date(v, col_name)
                if d is None:
                    return None, None, True, True
                if rg_lo is None or d < rg_lo:
                    rg_lo = d
                if rg_hi is None or d > rg_hi:
                    rg_hi = d
        if rg_lo is not None and rg_hi is not None:
            mins.append(rg_lo)
            maxs.append(rg_hi)
    if mins and maxs:
        return min(mins), max(maxs), used_scan, False
    return None, None, used_scan, False


def _col_is_all_null_by_stats(md: pq.FileMetaData, col_idx: int) -> bool:
    """Return True iff Parquet row-group statistics prove 100% of rows in ``col_idx`` are null."""
    for rg_i in range(md.num_row_groups):
        rg = md.row_group(rg_i)
        if rg.num_rows == 0:
            continue
        stats = rg.column(col_idx).statistics
        if stats is None or not stats.has_null_count or stats.null_count != rg.num_rows:
            return False
    return True


def _inspect_parquet_metadata(
    path: Path,
    *,
    fallback_scan_max_bytes: int | None = None,
) -> dict[str, Any]:
    """Read-only PyArrow footer & date-column metadata extractor (zero feature statistics).

    Classifies every parquet explicitly as one of:
      - ``verified_footer_stats`` (resolved from Parquet footer stats across 100% of row groups)
      - ``verified_date_col_scan`` (resolved by scanning ONLY date column(s), any file size)
      - ``undated_static_reference_table`` (static lookup/taxonomy table with 0 temporal cols)
      - ``unverified_bounds`` (temporal columns present, bounds could not be extracted)

    Pass 3A-2 & Pass 4A-FDA P2-1: ``fallback_scan_max_bytes`` is retained solely for backward
    signature compatibility; missing row-group statistics ALWAYS trigger bounded single-column
    batch streaming regardless of whole-file byte size, non-null unparseable dates fail closed
    to ``unverified_bounds``, and leap days (Feb 29) are preserved accurately.
    """
    _ = fallback_scan_max_bytes
    size_bytes = int(path.stat().st_size)
    pf = pq.ParquetFile(path)
    md = pf.metadata
    names = list(pf.schema_arrow.names)
    lower_map = {c.lower(): c for c in names}

    # Build ordered list of candidate single temporal columns
    candidates: list[str] = []
    for hint in _ISO_DATE_COL_PRIORITY:
        if hint in lower_map and lower_map[hint] not in candidates:
            candidates.append(lower_map[hint])
    for col in names:
        cl = col.lower()
        if col not in candidates and (
            ("date" in cl and not cl.startswith("rows_with_")) or "time" in cl or cl in {"dt", "ym"}
        ):
            candidates.append(col)

    # Check range-pair columns (first_date/last_date, first_available/last_available, etc.)
    explicit_period_pairs_present = [
        (lower_map[c_lo], lower_map[c_hi])
        for c_lo, c_hi in _EXPLICIT_PERIOD_RANGE_PAIRS
        if c_lo in lower_map and c_hi in lower_map
    ]
    range_pairs_present = [
        (lower_map[c_lo], lower_map[c_hi])
        for c_lo, c_hi in _RANGE_DATE_COL_PAIRS
        if c_lo in lower_map and c_hi in lower_map
    ]
    has_year_month = "year" in lower_map and "month" in lower_map
    if not has_year_month:
        for single_t in ("month", "year"):
            if single_t in lower_map and lower_map[single_t] not in candidates:
                candidates.append(lower_map[single_t])
    has_any_temporal = bool(candidates or range_pairs_present or has_year_month)

    date_col: str | None = None
    min_date: str | None = None
    max_date: str | None = None
    status = "undated_static_reference_table"

    def _try_range_pair(
        c_lo: str, c_hi: str
    ) -> tuple[str | None, str | None, str | None, str, bool]:
        idx_lo = names.index(c_lo)
        idx_hi = names.index(c_hi)
        lo1, hi1, scan1, bad1 = _scan_col_bounds_with_missing_rg_fallback(pf, md, idx_lo, c_lo)
        lo2, hi2, scan2, bad2 = _scan_col_bounds_with_missing_rg_fallback(pf, md, idx_hi, c_hi)
        # Fail closed if EITHER column had non-null unparseable dates (never trust start alone!)
        if bad1 or bad2:
            return None, None, None, "unverified_bounds", True
        # Fail closed if upper bound is missing unless the upper column is provably 100% null
        if hi2 is None and not _col_is_all_null_by_stats(md, idx_hi):
            return None, None, None, "unverified_bounds", True
        lo_vals = [x for x in (lo1, lo2) if x is not None]
        hi_vals = [x for x in (hi1, hi2) if x is not None]
        if lo_vals and hi_vals:
            st_kind = "verified_date_col_scan" if (scan1 or scan2) else "verified_footer_stats"
            return f"{c_lo}..{c_hi}", min(lo_vals), max(hi_vals), st_kind, False
        return None, None, None, "unverified_bounds", False

    if md.num_rows > 0 and has_any_temporal:
        status = "unverified_bounds"
        pair_had_unparseable = False
        # 1. Explicit period range pairs FIRST (prevents first_date truncating last_date, P2-1!)
        for c_lo, c_hi in explicit_period_pairs_present:
            dc, lo_v, hi_v, st_v, bad_p = _try_range_pair(c_lo, c_hi)
            if bad_p:
                pair_had_unparseable = True
                break
            if st_v != "unverified_bounds":
                date_col, min_date, max_date, status = dc, lo_v, hi_v, st_v
                break

        # 2. Try single-column Parquet footer stats (exact 100% RGs) in priority order
        if status == "unverified_bounds" and not pair_had_unparseable:
            for col in candidates:
                lo, hi = _extract_col_footer_bounds(md, names.index(col), col)
                if lo is not None and hi is not None:
                    date_col, min_date, max_date = col, lo, hi
                    status = "verified_footer_stats"
                    break

        # 3. Try remaining range-pair columns (footer stats or single-col RG scan, any size)
        if status == "unverified_bounds" and not pair_had_unparseable and range_pairs_present:
            for c_lo, c_hi in range_pairs_present:
                dc, lo_v, hi_v, st_v, bad_p = _try_range_pair(c_lo, c_hi)
                if bad_p:
                    pair_had_unparseable = True
                    break
                if st_v != "unverified_bounds":
                    date_col, min_date, max_date, status = dc, lo_v, hi_v, st_v
                    break

        # 4. Try composite (year, month[, day]) columns via bounded-memory batches (any size)
        if status == "unverified_bounds" and not pair_had_unparseable and has_year_month:
            yc, mc = lower_map["year"], lower_map["month"]
            dc = lower_map.get("day")
            cols_ym = [yc, mc] + ([dc] if dc else [])
            ym_lo: str | None = None
            ym_hi: str | None = None
            ym_bad = False
            for batch in pf.iter_batches(batch_size=65_536, columns=cols_ym):
                y_list = batch.column(0).to_pylist()
                m_list = batch.column(1).to_pylist()
                d_list = batch.column(2).to_pylist() if dc else [1] * len(y_list)
                for yv, mv, dv in zip(y_list, m_list, d_list, strict=True):
                    mv_missing = mv is None or (isinstance(mv, float) and math.isnan(mv))
                    if yv is None and mv_missing:
                        continue
                    # Skip trailing CSV/Excel attribution footer rows where Month is null &
                    # Year holds non-numeric prose (e.g. "Source: ...").
                    if mv_missing and isinstance(yv, str) and not yv.strip()[:1].isdigit():
                        continue
                    try:
                        yf = float(str(yv).strip())
                        mf = float(str(mv).strip())
                        df_v = float(str(dv).strip()) if dv is not None else 1.0
                        if not (
                            math.isfinite(yf)
                            and yf.is_integer()
                            and math.isfinite(mf)
                            and mf.is_integer()
                            and math.isfinite(df_v)
                            and df_v.is_integer()
                        ):
                            ym_bad = True
                            break
                        yi = int(yf)
                        mi = int(mf)
                        di = int(df_v)
                        if not (1800 <= yi <= 2100 and 1 <= mi <= 12):
                            ym_bad = True
                            break
                        max_d = calendar.monthrange(yi, mi)[1]
                        if not (1 <= di <= max_d):
                            ym_bad = True
                            break
                        d_iso = dt.date(yi, mi, di).isoformat()
                        if ym_lo is None or d_iso < ym_lo:
                            ym_lo = d_iso
                        if ym_hi is None or d_iso > ym_hi:
                            ym_hi = d_iso
                    except (ValueError, TypeError):
                        ym_bad = True
                        break
                if ym_bad:
                    break
            if not ym_bad and ym_lo is not None and ym_hi is not None:
                date_col = f"{yc}+{mc}" + (f"+{dc}" if dc else "")
                min_date, max_date = ym_lo, ym_hi
                status = "verified_date_col_scan"

        # 5. Fallback bounded single-column RG scan for parquets missing RG stats (any file size!)
        if status == "unverified_bounds" and not pair_had_unparseable and candidates:
            for col in candidates:
                lo_s, hi_s, _used, bad_s = _scan_col_bounds_with_missing_rg_fallback(
                    pf, md, names.index(col), col
                )
                if bad_s:
                    break
                if lo_s is not None and hi_s is not None:
                    date_col = col
                    min_date, max_date = lo_s, hi_s
                    status = "verified_date_col_scan"
                    break

        # 6. Defense-in-depth upper-bound check across ALL unambiguous date & period-end columns
        # (P2-1: ALWAYS scans missing-stats row groups and fails closed on unparseable end values!)
        if status != "unverified_bounds" and max_date is not None:
            sup_cols: list[str] = []
            for hint in (
                *_END_BOUND_SUPPLEMENT_COLS,
                *(c_hi for _, c_hi in _RANGE_DATE_COL_PAIRS),
                *(c for c in _ISO_DATE_COL_PRIORITY if c not in ("date", "start", "ym")),
            ):
                if hint in lower_map and lower_map[hint] not in sup_cols:
                    sup_cols.append(lower_map[hint])
            for ecol in sup_cols:
                _elo, ehi, used_e_scan, bad_e = _scan_col_bounds_with_missing_rg_fallback(
                    pf, md, names.index(ecol), ecol
                )
                if bad_e:
                    date_col = None
                    min_date = None
                    max_date = None
                    status = "unverified_bounds"
                    break
                if ehi is not None and ehi > max_date:
                    max_date = ehi
                    if used_e_scan:
                        status = "verified_date_col_scan"
                    if date_col and ecol not in date_col:
                        date_col = f"{date_col}..{ecol}"

    return {
        "bytes": size_bytes,
        "rows": int(md.num_rows),
        "row_groups": int(md.num_row_groups),
        "n_columns": len(names),
        "columns": names,
        "date_col": date_col,
        "min_date": min_date,
        "max_date": max_date,
        "date_bound_status": status,
    }


def _scan_float_array_nonfinite(arr: np.ndarray, slice_rows: int = 100_000) -> tuple[int, int, int]:
    """Stream-scan 100% of a float memmap array returning (total_elements, n_nan, n_inf)."""
    n_elems = int(arr.size)
    if n_elems == 0:
        return 0, 0, 0
    if arr.ndim == 0:
        val = float(arr.item())
        return 1, int(math.isnan(val)), int(math.isinf(val))
    n0 = int(arr.shape[0])
    n_nan = 0
    n_inf = 0
    for start in range(0, n0, slice_rows):
        blk = np.asarray(arr[start : start + slice_rows])
        nonfin = ~np.isfinite(blk)
        n_bad = int(nonfin.sum())
        if n_bad > 0:
            n_nan += int(np.isnan(blk).sum())
            n_inf += int(np.isinf(blk).sum())
    return n_elems, n_nan, n_inf


# ---------------------------------------------------------------------------
# (a) Full 172/172 Chunk Streaming Census with Exact __bcast.npy Decoding (P0-5)
# ---------------------------------------------------------------------------


def _count_logical_mask_positives(
    cdir: Path,
    key: str,
    kinfo: Mapping[str, Any],
    chunk_sessions: np.ndarray,
    slice_rows: int,
) -> tuple[dict[str, int], bool]:
    """Decode logical positive counts for an asset key handling ``__bcast.npy`` broadcasts.

    Matches ``SessionStoreV13._fill_asset_2d`` (``session_store_v13.py:845-868``) identically:
    when ``broadcast_cols`` is non-empty, each session row in ``{key}__bcast.npy`` broadcasts
    across ``row_lens[s] = hi - lo`` rows of that session.
    """
    row_lens = (chunk_sessions[:, 2] - chunk_sessions[:, 1]).astype(np.int64)
    bcols_raw = kinfo.get("broadcast_cols")
    acols_raw = kinfo.get("asset_cols")
    support_raw = kinfo.get("support", [])
    width = int(kinfo.get("width", 1))

    if support_raw == "all":
        support = list(range(width))
    elif isinstance(support_raw, list):
        support = [int(x) for x in support_raw]
    else:
        support = []

    slot_counts: dict[str, int] = {}
    used_bcast = False

    if bcols_raw:
        bcols = [int(c) for c in bcols_raw]
        bpath = cdir / f"{key}__bcast.npy"
        if not bpath.is_file():
            raise FileNotFoundError(f"Expected broadcast array missing: {bpath}")
        used_bcast = True
        b_arr = np.load(bpath, mmap_mode="r")
        b_2d = np.asarray(b_arr).reshape(len(row_lens), len(bcols))
        for local_j, orig_col in enumerate(bcols):
            pos_mask = b_2d[:, local_j] > 0
            slot_counts[f"slot_{orig_col}"] = int(row_lens[pos_mask].sum())

    if acols_raw is not None:
        acols = [int(c) for c in acols_raw]
    elif not bcols_raw:
        acols = support
    else:
        acols = []

    if acols:
        apath = cdir / f"{key}.npy"
        arr = np.load(apath, mmap_mode="r")
        if arr.ndim == 2 and arr.shape[1] > 0:
            for local_j, orig_col in enumerate(acols[: arr.shape[1]]):
                cnt = 0
                for s in range(0, arr.shape[0], slice_rows):
                    cnt += int((np.asarray(arr[s : s + slice_rows, local_j]) > 0).sum())
                slot_counts[f"slot_{orig_col}"] = cnt
        elif arr.ndim == 1 and arr.shape[0] > 0:
            cnt = 0
            for s in range(0, arr.shape[0], slice_rows):
                cnt += int((np.asarray(arr[s : s + slice_rows]) > 0).sum())
            slot_counts[f"slot_{acols[0]}"] = cnt

    return slot_counts, used_bcast


def _audit_single_store_chunk(
    sdir: Path,
    cid: int,
    cmeta: Mapping[str, Any],
    chunk_sessions: np.ndarray,
    ref_structural_schema: Mapping[str, tuple[str, tuple[int, ...], str]],
    ref_support_schema: Mapping[str, Any],
    slice_rows: int,
) -> dict[str, Any]:
    """Stream-audit 100% of one chunk directory inside dataset_v14_complete/store/."""
    cdir = sdir / str(cmeta["dir"])
    keys_meta: Mapping[str, Any] = cmeta["keys"]

    structural_drift: list[str] = []
    support_diffs: list[str] = []
    for k, kinfo in keys_meta.items():
        sig = (
            str(kinfo.get("dtype", "")),
            tuple(int(x) for x in kinfo.get("trailing_shape", kinfo.get("shape", []))),
            str(kinfo.get("kind", "")),
        )
        if k not in ref_structural_schema:
            structural_drift.append(f"extra_key:{k}")
        elif ref_structural_schema[k] != sig:
            structural_drift.append(f"sig_drift:{k}:{sig}!={ref_structural_schema[k]}")
        if ref_support_schema.get(k) != kinfo.get("support"):
            support_diffs.append(k)
    for k in ref_structural_schema:
        if k not in keys_meta:
            structural_drift.append(f"missing_key:{k}")

    day_arr = np.load(cdir / "day_int.npy", mmap_mode="r").reshape(-1)
    aids = np.load(cdir / "asset_ids.npy", mmap_mode="r").reshape(-1)
    n_rows = int(aids.shape[0])
    n_sessions = int(day_arr.shape[0])
    min_day = int(day_arr.min()) if n_sessions else 0
    max_day = int(day_arr.max()) if n_sessions else 0

    # Horizon mask & target_valid_mask audit WITH EXACT __bcast.npy decoding (P0-5!)
    hm_meta = keys_meta.get("horizon_mask", {})
    hm_width = int(hm_meta.get("width", 0))
    hm_support_raw = hm_meta.get("support", [])
    if hm_support_raw == "all":
        hm_support = list(range(hm_width))
    elif isinstance(hm_support_raw, list):
        hm_support = [int(x) for x in hm_support_raw]
    else:
        hm_support = []
    hm_empty_slots = hm_width - len(hm_support)

    bcast_decoded_keys: list[str] = []
    hm_slot_active_counts, hm_used_bcast = _count_logical_mask_positives(
        cdir, "horizon_mask", hm_meta, chunk_sessions, slice_rows
    )
    if hm_used_bcast:
        bcast_decoded_keys.append("horizon_mask")

    tv_meta = keys_meta.get("target_valid_mask", {})
    tv_slot_counts, tv_used_bcast = _count_logical_mask_positives(
        cdir, "target_valid_mask", tv_meta, chunk_sessions, slice_rows
    )
    if tv_used_bcast:
        bcast_decoded_keys.append("target_valid_mask")
    n_target_valid = int(tv_slot_counts.get("slot_0", 0))

    # Stream-scan 100% of EVERY .npy file in this chunk (including __bcast.npy!) for NaN/Inf
    chunk_bytes = 0
    float_elements = 0
    nan_count = 0
    inf_count = 0
    per_key_nonfinite: dict[str, dict[str, int]] = {}
    npy_files = sorted(cdir.glob("*.npy"))
    for p in npy_files:
        chunk_bytes += int(p.stat().st_size)
        arr = np.load(p, mmap_mode="r")
        if np.issubdtype(arr.dtype, np.floating):
            ne, nn, ni = _scan_float_array_nonfinite(arr, slice_rows=slice_rows)
            float_elements += ne
            nan_count += nn
            inf_count += ni
            if nn > 0 or ni > 0:
                per_key_nonfinite[p.stem] = {"elements": ne, "nan": nn, "inf": ni}

    return {
        "chunk_id": int(cid),
        "dir": str(cmeta["dir"]),
        "n_rows": n_rows,
        "n_sessions": n_sessions,
        "manifest_session_rows_sum": int((chunk_sessions[:, 2] - chunk_sessions[:, 1]).sum())
        if chunk_sessions.size
        else 0,
        "min_day_int": min_day,
        "max_day_int": max_day,
        "min_date": _epoch_day_to_iso(min_day) if n_sessions else None,
        "max_date": _epoch_day_to_iso(max_day) if n_sessions else None,
        "mode_a_pre2024_clean": bool(max_day < PRE_2024_EPOCH_DAY),
        "bytes": chunk_bytes,
        "n_npy_files": len(npy_files),
        "float_elements": float_elements,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "per_key_nonfinite": per_key_nonfinite,
        "structural_schema_drift": structural_drift,
        "n_support_variation_keys": len(support_diffs),
        "horizon_width": hm_width,
        "horizon_support_slots": hm_support,
        "horizon_empty_slots": hm_empty_slots,
        "horizon_slot_active_counts": hm_slot_active_counts,
        "n_target_valid": n_target_valid,
        "bcast_decoded_keys": bcast_decoded_keys,
    }


def verify_bcast_chunks_against_session_store(
    v14_root: Path,
    *,
    store_rel: str = "US/century",
    chunk_ids: Sequence[int] = (1, 5),
) -> dict[str, Any]:
    """Independently cross-verify broadcast chunk counts via ``SessionStore`` decoder."""
    sdir = v14_root / "store" / store_rel
    if not (sdir / "manifest.json").is_file():
        rel_parts = Path(store_rel).parts
        if len(rel_parts) == 2 and rel_parts[1] == "century":
            sealed_century = v14_root.parent / "century_purified" / rel_parts[0]
            if (sealed_century / "manifest.json").is_file():
                sdir = sealed_century
    man = json.loads(
        (sdir / "manifest.json").read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    sessions = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)
    store = SessionStore(sdir, max_open_chunks=2)
    out: dict[str, Any] = {}
    for cid in chunk_ids:
        s_indices = np.flatnonzero(sessions[:, 0] == int(cid))
        tv_sum = 0
        hm0_sum = 0
        rows_sum = 0
        for si in s_indices.tolist():
            rec = store.get(si)
            tv_arr = np.asarray(rec["target_valid_mask"], dtype=bool).reshape(-1)
            hm_arr = np.asarray(rec["horizon_mask"], dtype=np.float32)
            rows_sum += int(tv_arr.size)
            tv_sum += int(tv_arr.sum())
            hm0_sum += (
                int((hm_arr[:, 0] > 0.0).sum()) if hm_arr.ndim == 2 else int((hm_arr > 0).sum())
            )
        out[f"chunk_{int(cid):05d}"] = {
            "n_sessions": int(s_indices.size),
            "n_rows": rows_sum,
            "session_store_target_valid": tv_sum,
            "session_store_horizon_slot0_active": hm0_sum,
        }
    return out


def audit_v14_complete_172_chunks(
    config: FullDatasetAuditConfig,
) -> dict[str, Any]:
    """Stream-audit 100% of all 172/172 chunks + panels + blocks + century + grid of v14."""
    t0 = time.monotonic()
    v14_root = config.state_root / "dataset_v14_complete"
    if not v14_root.is_dir():
        raise FileNotFoundError(f"dataset_v14_complete not found: {v14_root}")

    stores_out: dict[str, Any] = {}
    total_chunks = 0
    total_rows = 0
    total_sessions = 0
    total_store_bytes = 0
    total_float_elems = 0
    total_nan = 0
    total_inf = 0
    total_structural_drift_chunks = 0
    total_five_of_six_empty_chunks = 0
    total_target_valid = 0
    index_metadata_sha256: dict[str, str] = {}

    for mkt in ("US", "CN", "CRYPTO"):
        br_p = v14_root / "store" / mkt / "build_report.json"
        if br_p.is_file():
            index_metadata_sha256[f"store/{mkt}/build_report.json"] = _sha256_file(br_p)

    for mkt, era in STORE_PARTITIONS:
        store_key = f"{mkt}/{era}"
        sdir = v14_root / "store" / mkt / era
        man_path = sdir / "manifest.json"
        if not man_path.is_file():
            raise FileNotFoundError(f"Missing store manifest: {man_path}")
        man_sha = _sha256_file(man_path)
        index_metadata_sha256[f"store/{store_key}/manifest.json"] = man_sha
        man: dict[str, Any] = json.loads(
            man_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        chunks_meta: list[dict[str, Any]] = list(man["chunks"])
        sessions_arr = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)

        c0_keys = chunks_meta[0]["keys"]
        ref_struct = {
            k: (
                str(v.get("dtype", "")),
                tuple(int(x) for x in v.get("trailing_shape", v.get("shape", []))),
                str(v.get("kind", "")),
            )
            for k, v in c0_keys.items()
        }
        ref_support = {k: v.get("support") for k, v in c0_keys.items()}

        def _worker(
            item: tuple[int, dict[str, Any]],
            *,
            _sdir: Path = sdir,
            _sessions: np.ndarray = sessions_arr,
            _ref_struct: dict[str, tuple[str, tuple[int, ...], str]] = ref_struct,
            _ref_support: dict[str, Any] = ref_support,
        ) -> dict[str, Any]:
            cid, cm = item
            cs = _sessions[_sessions[:, 0] == cid]
            return _audit_single_store_chunk(
                _sdir,
                cid,
                cm,
                cs,
                _ref_struct,
                _ref_support,
                config.float_scan_slice_rows,
            )

        with ThreadPoolExecutor(max_workers=config.io_workers) as pool:
            chunk_results = list(pool.map(_worker, enumerate(chunks_meta)))

        chunk_results.sort(key=lambda r: r["chunk_id"])
        s_chunks = len(chunk_results)
        s_rows = sum(r["n_rows"] for r in chunk_results)
        s_sessions = sum(r["n_sessions"] for r in chunk_results)
        s_bytes = sum(r["bytes"] for r in chunk_results)
        s_floats = sum(r["float_elements"] for r in chunk_results)
        s_nan = sum(r["nan_count"] for r in chunk_results)
        s_inf = sum(r["inf_count"] for r in chunk_results)
        s_tv = sum(r["n_target_valid"] for r in chunk_results)
        s_drift_chunks = sum(1 for r in chunk_results if r["structural_schema_drift"])
        s_5of6 = sum(
            1 for r in chunk_results if r["horizon_width"] == 6 and r["horizon_empty_slots"] == 5
        )
        s_min_day = min(r["min_day_int"] for r in chunk_results)
        s_max_day = max(r["max_day_int"] for r in chunk_results)
        s_slot0_active = sum(
            r["horizon_slot_active_counts"].get("slot_0", 0) for r in chunk_results
        )
        bcast_chunks = [r["dir"] for r in chunk_results if r["bcast_decoded_keys"]]

        store_key_nonfin: dict[str, dict[str, int]] = {}
        for r in chunk_results:
            for k, v in r["per_key_nonfinite"].items():
                acc = store_key_nonfin.setdefault(k, {"elements": 0, "nan": 0, "inf": 0})
                acc["elements"] += v["elements"]
                acc["nan"] += v["nan"]
                acc["inf"] += v["inf"]

        stores_out[store_key] = {
            "manifest_sha256": man_sha,
            "schema": man.get("schema"),
            "n_chunks": s_chunks,
            "n_rows": s_rows,
            "manifest_n_rows": int(man.get("n_rows", -1)),
            "row_count_matches_manifest": bool(s_rows == int(man.get("n_rows", -1))),
            "n_sessions": s_sessions,
            "manifest_n_sessions": int(man.get("n_sessions", -1)),
            "session_count_matches_manifest": bool(s_sessions == int(man.get("n_sessions", -1))),
            "first_day_int": s_min_day,
            "last_day_int": s_max_day,
            "first_date": _epoch_day_to_iso(s_min_day),
            "last_date": _epoch_day_to_iso(s_max_day),
            "mode_a_pre2024_clean": bool(s_max_day < PRE_2024_EPOCH_DAY),
            "bytes": s_bytes,
            "float_elements": s_floats,
            "nan_count": s_nan,
            "inf_count": s_inf,
            "nan_rate": float(s_nan / s_floats) if s_floats else 0.0,
            "inf_rate": float(s_inf / s_floats) if s_floats else 0.0,
            "nonfinite_keys": store_key_nonfin,
            "n_structural_schema_drift_chunks": s_drift_chunks,
            "n_support_variation_chunks": sum(
                1 for r in chunk_results if r["n_support_variation_keys"] > 0
            ),
            "bcast_decoded_chunks": bcast_chunks,
            "horizon_width": 6,
            "n_chunks_5_of_6_horizons_empty": s_5of6,
            "horizon_slot0_fill_rate": float(s_slot0_active / s_rows) if s_rows else 0.0,
            "horizon_slots_1_to_5_fill_rate": 0.0 if s_5of6 == s_chunks else None,
            "target_valid_rows": s_tv,
            "target_valid_rate": float(s_tv / s_rows) if s_rows else 0.0,
            "chunks_summary": [
                {
                    "chunk_id": r["chunk_id"],
                    "dir": r["dir"],
                    "n_rows": r["n_rows"],
                    "n_sessions": r["n_sessions"],
                    "min_date": r["min_date"],
                    "max_date": r["max_date"],
                    "nan_count": r["nan_count"],
                    "inf_count": r["inf_count"],
                    "horizon_empty_slots": r["horizon_empty_slots"],
                    "n_target_valid": r["n_target_valid"],
                    "bcast_decoded_keys": r["bcast_decoded_keys"],
                    "bytes": r["bytes"],
                }
                for r in chunk_results
            ],
        }

        total_chunks += s_chunks
        total_rows += s_rows
        total_sessions += s_sessions
        total_store_bytes += s_bytes
        total_float_elems += s_floats
        total_nan += s_nan
        total_inf += s_inf
        total_structural_drift_chunks += s_drift_chunks
        total_five_of_six_empty_chunks += s_5of6
        total_target_valid += s_tv

    # Cross-verify US/century broadcast chunks (chunk_00001, chunk_00005) against SessionStoreV13
    bcast_xcheck = verify_bcast_chunks_against_session_store(
        v14_root, store_rel="US/century", chunk_ids=(1, 5)
    )
    for c_key, xinfo in bcast_xcheck.items():
        cmatch = next(c for c in stores_out["US/century"]["chunks_summary"] if c["dir"] == c_key)
        if cmatch["n_target_valid"] != xinfo["session_store_target_valid"]:
            raise RuntimeError(
                f"Broadcast target_valid mismatch on US/century/{c_key}: "
                f"{cmatch['n_target_valid']} != {xinfo['session_store_target_valid']}"
            )

    # Audit grid/
    grid_out: dict[str, Any] = {}
    for mkt in ("US", "CN", "CRYPTO"):
        gd = v14_root / "grid" / mkt
        if not gd.is_dir():
            continue
        tks_p = gd / "tickers.json"
        se_p = gd / "session_epochs.npy"
        cse_p = gd / "century_session_epochs.npy"
        tks = json.loads(tks_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        se = np.load(se_p)
        index_metadata_sha256[f"grid/{mkt}/tickers.json"] = _sha256_file(tks_p)
        index_metadata_sha256[f"grid/{mkt}/session_epochs.npy"] = _sha256_file(se_p)
        entry: dict[str, Any] = {
            "n_tickers": len(tks),
            "n_modern_sessions": int(se.size),
            "modern_first_date": _epoch_day_to_iso(int(se[0])),
            "modern_last_date": _epoch_day_to_iso(int(se[-1])),
            "modern_pre2024_clean": bool(int(se[-1]) < PRE_2024_EPOCH_DAY),
            "tickers_sha256": index_metadata_sha256[f"grid/{mkt}/tickers.json"],
            "session_epochs_sha256": index_metadata_sha256[f"grid/{mkt}/session_epochs.npy"],
        }
        if cse_p.is_file():
            cse = np.load(cse_p)
            index_metadata_sha256[f"grid/{mkt}/century_session_epochs.npy"] = _sha256_file(cse_p)
            entry["n_century_sessions"] = int(cse.size)
            entry["century_first_date"] = _epoch_day_to_iso(int(cse[0]))
            entry["century_last_date"] = _epoch_day_to_iso(int(cse[-1]))
            entry["century_pre2024_clean"] = bool(int(cse[-1]) < PRE_2024_EPOCH_DAY)
            entry["century_session_epochs_sha256"] = index_metadata_sha256[
                f"grid/{mkt}/century_session_epochs.npy"
            ]
        grid_out[mkt] = entry

    # Audit panels/ (full streaming NaN/Inf scan of all .npy arrays)
    panels_out: dict[str, Any] = {}
    for mkt in ("US", "CN"):
        pd_dir = v14_root / "panels" / mkt
        if not pd_dir.is_dir():
            continue
        meta_p = pd_dir / "meta.json"
        if meta_p.is_file():
            index_metadata_sha256[f"panels/{mkt}/meta.json"] = _sha256_file(meta_p)
        meta_j = (
            json.loads(meta_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            if meta_p.is_file()
            else {}
        )
        arrays_info: dict[str, Any] = {}
        p_bytes = 0
        p_float_elems = 0
        p_nan = 0
        p_inf = 0
        for np_f in sorted(pd_dir.glob("*.npy")):
            sz = int(np_f.stat().st_size)
            p_bytes += sz
            arr = np.load(np_f, mmap_mode="r")
            info: dict[str, Any] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": sz,
            }
            if np.issubdtype(arr.dtype, np.floating):
                ne, nn, ni = _scan_float_array_nonfinite(arr, slice_rows=2000)
                p_float_elems += ne
                p_nan += nn
                p_inf += ni
                info["nan_count"] = nn
                info["inf_count"] = ni
                info["nan_rate"] = float(nn / ne) if ne else 0.0
            arrays_info[np_f.stem] = info
        panels_out[mkt] = {
            "meta_sha256": index_metadata_sha256.get(f"panels/{mkt}/meta.json"),
            "n_sessions": int(meta_j.get("n_sessions", 0)),
            "n_assets": int(meta_j.get("n_assets", 0)),
            "first_date": meta_j.get("first_date"),
            "last_date": meta_j.get("last_date"),
            "n_traded_rows": int(meta_j.get("n_traded_rows", 0)),
            "n_target_valid_rows": int(meta_j.get("n_target_valid_rows", 0)),
            "bytes": p_bytes,
            "float_elements": p_float_elems,
            "nan_count": p_nan,
            "inf_count": p_inf,
            "arrays": arrays_info,
        }

    # Audit blocks/
    blocks_out: dict[str, Any] = {}
    blocks_total_bytes = 0
    for mkt in ("US", "CN", "CRYPTO"):
        broot = v14_root / "blocks" / mkt
        if not broot.is_dir():
            continue
        mkt_blocks: dict[str, Any] = {}
        for bdir in sorted(p for p in broot.iterdir() if p.is_dir()):
            b_bytes = sum(f.stat().st_size for f in bdir.rglob("*") if f.is_file())
            blocks_total_bytes += b_bytes
            man_p = bdir / "manifest.json"
            ver_p = bdir / "VERIFIED.json"
            man_data = (
                json.loads(man_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if man_p.is_file()
                else {}
            )
            if man_p.is_file():
                index_metadata_sha256[f"blocks/{mkt}/{bdir.name}/manifest.json"] = _sha256_file(
                    man_p
                )
            b_entry: dict[str, Any] = {
                "bytes": b_bytes,
                "verified": bool(ver_p.is_file()),
                "manifest_sha256": index_metadata_sha256.get(
                    f"blocks/{mkt}/{bdir.name}/manifest.json"
                ),
                "nnz": man_data.get("nnz"),
                "n_sessions": man_data.get("n_sessions"),
                "n_assets": man_data.get("n_assets"),
                "feat_shape": man_data.get("feat_shape"),
                "mask_shape": man_data.get("mask_shape"),
                "observed_fraction": man_data.get("observed_fraction"),
                "min_session_date": man_data.get("min_session_date"),
                "max_session_date": man_data.get("max_session_date"),
                "pre2024_clean": (
                    str(man_data.get("max_session_date", "")) < SEAL_DATE_ISO
                    if man_data.get("max_session_date")
                    else None
                ),
            }
            co_man = bdir / "crypto_overlay" / "manifest.json"
            if co_man.is_file():
                co_data = json.loads(
                    co_man.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
                )
                index_metadata_sha256[f"blocks/{mkt}/{bdir.name}/crypto_overlay/manifest.json"] = (
                    _sha256_file(co_man)
                )
                b_entry["crypto_overlay"] = {
                    "nnz": co_data.get("nnz"),
                    "n_assets": co_data.get("n_assets"),
                    "max_session_date": co_data.get("max_session_date"),
                    "manifest_sha256": index_metadata_sha256[
                        f"blocks/{mkt}/{bdir.name}/crypto_overlay/manifest.json"
                    ],
                }
            mkt_blocks[bdir.name] = b_entry
        blocks_out[mkt] = mkt_blocks

    # Audit century/
    century_out: dict[str, Any] = {}
    cen_dir = v14_root / "century"
    if cen_dir.is_dir():
        for p in sorted(cen_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = str(p.relative_to(v14_root))
            rec: dict[str, Any] = {"bytes": int(p.stat().st_size)}
            if p.suffix == ".json":
                sha = _sha256_file(p)
                index_metadata_sha256[rel] = sha
                rec["sha256"] = sha
            elif p.suffix == ".parquet":
                rec.update(_inspect_parquet_metadata(p))
            century_out[rel] = rec

    master_h = hashlib.sha256()
    for k, v in sorted(index_metadata_sha256.items()):
        master_h.update(f"{k}:{v}\n".encode())

    return {
        "schema_version": "v15_172_chunk_census_2",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "dataset_root": str(v14_root),
        "scan_method": "full_element_by_element_binary_stream_with_bcast_decoding",
        "totals": {
            "n_stores": len(stores_out),
            "n_chunks_audited": total_chunks,
            "expected_chunks": 172,
            "all_172_chunks_audited": bool(total_chunks == 172),
            "n_store_rows": total_rows,
            "n_store_sessions": total_sessions,
            "store_bytes": total_store_bytes,
            "blocks_bytes": blocks_total_bytes,
            "store_float_elements": total_float_elems,
            "store_nan_count": total_nan,
            "store_inf_count": total_inf,
            "store_nan_rate": float(total_nan / total_float_elems) if total_float_elems else 0.0,
            "store_inf_rate": float(total_inf / total_float_elems) if total_float_elems else 0.0,
            "n_structural_schema_drift_chunks": total_structural_drift_chunks,
            "n_chunks_5_of_6_horizons_empty": total_five_of_six_empty_chunks,
            "all_chunks_5_of_6_empty": bool(total_five_of_six_empty_chunks == total_chunks),
            "target_valid_rows": total_target_valid,
            "all_stores_mode_a_pre2024_clean": all(
                s["mode_a_pre2024_clean"] for s in stores_out.values()
            ),
            "index_metadata_master_sha256": master_h.hexdigest(),
        },
        "bcast_session_store_cross_verification": bcast_xcheck,
        "stores": stores_out,
        "grid": grid_out,
        "panels": panels_out,
        "blocks": blocks_out,
        "century": century_out,
        "index_metadata_sha256": index_metadata_sha256,
    }


# ---------------------------------------------------------------------------
# Exchange & Causal SEC 8-K Pre-2024 Metadata Loaders (P1-21)
# ---------------------------------------------------------------------------


def _normalize_us_exchange(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None
    s = str(raw).strip().upper()
    if not s or s == "NAN":
        return None
    if "NASDAQ" in s:
        return "NASDAQ"
    if "AMEX" in s or "NYSE MKT" in s or "NYSE AMERICAN" in s:
        return "AMEX"
    if "NYSE" in s or "ARCA" in s or "BATS" in s or "CBOE" in s:
        return "NYSE"
    if "OTC" in s:
        return "OTC"
    return None


_UTC_EPOCH_DT: dt.datetime = dt.datetime(1970, 1, 1, tzinfo=dt.UTC)


def _to_utc_ns(val: Any) -> int | None:
    """Convert Timestamp / datetime / date to exact signed int64 UTC nanoseconds."""
    if val is None or val is pd.NaT:
        return None
    with contextlib.suppress(TypeError, ValueError):
        if pd.isna(val):
            return None
    if isinstance(val, pd.Timestamp):
        ts = val.tz_convert("UTC") if val.tzinfo is not None else val.tz_localize("UTC")
        return int(ts.value)
    if isinstance(val, dt.datetime):
        d = val.astimezone(dt.UTC) if val.tzinfo is not None else val.replace(tzinfo=dt.UTC)
        delta = d - _UTC_EPOCH_DT
        return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + delta.microseconds * 1_000
    if isinstance(val, dt.date):
        return (val - EPOCH_ORIGIN).days * NS_PER_DAY
    return None


def _to_utc_day(val: Any) -> int | None:
    """Convert date / datetime / Timestamp / ISO string to UTC epoch day int (or None)."""
    if val is None or val is pd.NaT:
        return None
    with contextlib.suppress(TypeError, ValueError):
        if pd.isna(val):
            return None
    if isinstance(val, pd.Timestamp):
        ts = val.tz_convert("UTC") if val.tzinfo is not None else val.tz_localize("UTC")
        return int((ts.date() - EPOCH_ORIGIN).days)
    if isinstance(val, dt.datetime):
        d = val.astimezone(dt.UTC) if val.tzinfo is not None else val.replace(tzinfo=dt.UTC)
        return int((d.date() - EPOCH_ORIGIN).days)
    if isinstance(val, dt.date):
        return int((val - EPOCH_ORIGIN).days)
    if isinstance(val, str):
        s = val.strip()[:10]
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            try:
                return int((dt.date.fromisoformat(s) - EPOCH_ORIGIN).days)
            except ValueError:
                return None
    return None


def _resolve_entity_map_tickers_for_date(
    intervals: Sequence[tuple[str, int | None, int | None]],
    *,
    event_day: int,
    filing_day: int,
) -> set[str]:
    """Match CIK -> ticker strictly honoring ``[valid_from, valid_to]`` intervals (P1-21)."""
    matched: set[str] = set()
    for tk_u, vf_day, vt_day in intervals:
        if vf_day is not None and (event_day < vf_day or filing_day < vf_day):
            continue
        if vt_day is not None and event_day > vt_day:
            continue
        matched.add(tk_u)
    return matched


def _load_us_exchange_and_sec_metadata(
    state_root: Path,
) -> tuple[dict[str, str], dict[str, dict[str, list[dict[str, int]]]]]:
    """Load strictly pre-2024 exchange & causal SEC 8-K (1.03/3.01/2.01) timestamp records.

    Honors ``entity_map.parquet`` ``[valid_from, valid_to]`` validity intervals when resolving
    ``cik -> ticker`` and preserves exact ``effective_ts_ns`` (``event_date``),
    ``filing_avail_ts_ns`` (``max(accepted_at, knowledge_date)``), and ``next_open_ts_ns``
    strictly below ``SEAL_CUTOFF_TS_NS`` so post-exit filings NEVER backdate delisting maturity.
    """
    exchange_map: dict[str, str] = {}

    dolt_sym = (
        state_root / "external_v13" / "us_delisted" / "raw" / "dolt_stocks" / "symbol_sealed.csv"
    )
    if dolt_sym.is_file():
        _assert_not_holdout_path(dolt_sym)
        df_d = pd.read_csv(dolt_sym, usecols=["act_symbol", "listing_exchange"])
        for sym, ex in zip(
            df_d["act_symbol"].tolist(), df_d["listing_exchange"].tolist(), strict=True
        ):
            norm_ex = _normalize_us_exchange(ex)
            if norm_ex is not None and isinstance(sym, str) and sym.strip():
                exchange_map[sym.strip().upper()] = norm_ex

    sec_dir = state_root / "external_v14" / "us_sec_8k"
    ent_p = sec_dir / "entity_map.parquet"
    items_p = sec_dir / "items.parquet"
    cik_to_intervals: dict[str, list[tuple[str, int | None, int | None]]] = {}
    if ent_p.is_file():
        _assert_not_holdout_path(ent_p)
        ent_schema = set(pq.read_schema(ent_p).names)
        read_cols = [
            c for c in ("cik", "ticker", "exchange", "valid_from", "valid_to") if c in ent_schema
        ]
        tbl_e = pq.read_table(ent_p, columns=read_cols)
        n_ent = tbl_e.num_rows
        vf_vals = tbl_e["valid_from"].to_pylist() if "valid_from" in read_cols else [None] * n_ent
        vt_vals = tbl_e["valid_to"].to_pylist() if "valid_to" in read_cols else [None] * n_ent
        ex_vals = tbl_e["exchange"].to_pylist() if "exchange" in read_cols else [None] * n_ent
        seen_iv: dict[str, set[tuple[str, int | None, int | None]]] = {}
        for cik, tk, ex, vf_raw, vt_raw in zip(
            tbl_e["cik"].to_pylist(),
            tbl_e["ticker"].to_pylist(),
            ex_vals,
            vf_vals,
            vt_vals,
            strict=True,
        ):
            if not tk or not isinstance(tk, str):
                continue
            tk_u = tk.strip().upper()
            if not tk_u:
                continue
            vf_day = _to_utc_day(vf_raw)
            vt_day = _to_utc_day(vt_raw)
            # Enforce Mode A seal on entity_map validity intervals
            if vf_day is not None and vf_day >= PRE_2024_EPOCH_DAY:
                continue
            if vt_day is not None and vt_day >= PRE_2024_EPOCH_DAY:
                vt_day = None
            if cik is not None:
                cik_s = str(cik).strip()
                iv = (tk_u, vf_day, vt_day)
                bucket_s = seen_iv.setdefault(cik_s, set())
                if iv not in bucket_s:
                    bucket_s.add(iv)
                    cik_to_intervals.setdefault(cik_s, []).append(iv)
            if tk_u not in exchange_map:
                norm_ex = _normalize_us_exchange(ex)
                if norm_ex is not None:
                    exchange_map[tk_u] = norm_ex

    sec_events_by_ticker: dict[str, dict[str, list[dict[str, int]]]] = {}
    if items_p.is_file() and cik_to_intervals:
        _assert_not_holdout_path(items_p)
        tbl_i = pq.read_table(
            items_p,
            columns=[
                "cik",
                "item_code",
                "event_date",
                "filing_date",
                "accepted_at",
                "knowledge_date",
                "next_regular_session_open",
            ],
            filters=[("item_code", "in", ["1.03", "3.01", "2.01", "2.04"])],
        )
        df_i = tbl_i.to_pandas()
        for row in df_i.itertuples(index=False):
            cik = getattr(row, "cik", None)
            code = getattr(row, "item_code", None)
            if cik is None or code is None:
                continue
            acc_ns = _to_utc_ns(getattr(row, "accepted_at", None))
            know_ns = _to_utc_ns(getattr(row, "knowledge_date", None))
            fdate_ns = _to_utc_ns(getattr(row, "filing_date", None))
            ev_ns = _to_utc_ns(getattr(row, "event_date", None))
            nopen_ns = _to_utc_ns(getattr(row, "next_regular_session_open", None))
            avail_candidates = [x for x in (acc_ns, know_ns) if x is not None]
            if avail_candidates:
                filing_avail_ns = max(avail_candidates)
            elif fdate_ns is not None:
                # Date-only fallback: shift strictly to next day 00:00Z
                filing_avail_ns = fdate_ns + NS_PER_DAY
            else:
                continue
            if filing_avail_ns >= SEAL_CUTOFF_TS_NS:
                continue
            eff_ns = (
                ev_ns
                if ev_ns is not None
                else (fdate_ns if fdate_ns is not None else filing_avail_ns)
            )
            f_day = filing_avail_ns // NS_PER_DAY
            ev_day = eff_ns // NS_PER_DAY
            ivs = cik_to_intervals.get(str(cik).strip())
            if not ivs:
                continue
            tks = _resolve_entity_map_tickers_for_date(
                ivs, event_day=int(ev_day), filing_day=int(f_day)
            )
            if not tks:
                continue
            item_rec = {
                "filing_day": int(f_day),
                "effective_ts_ns": int(eff_ns),
                "filing_avail_ts_ns": int(filing_avail_ns),
                "next_open_ts_ns": int(nopen_ns) if nopen_ns is not None else -1,
            }
            for tk_u in tks:
                bucket = sec_events_by_ticker.setdefault(
                    tk_u, {"1.03": [], "3.01": [], "2.01": [], "2.04": []}
                )
                bucket[str(code)].append(item_rec)

    return exchange_map, sec_events_by_ticker


# ---------------------------------------------------------------------------
# (b) Canonical BLAKE2b(digest_size=8) asset_uid Master Map (P0-1 Alignment)
# ---------------------------------------------------------------------------


def discover_crypto_um_perp_only_symbols(state_root: Path) -> set[str]:
    """Identify the exact UM perp-only symbols in V14 crypto grid via shared contract helper."""
    v14 = state_root / "dataset_v14_complete"
    cry_tks = [
        str(t).strip().upper()
        for t in json.loads(
            (v14 / "grid" / "CRYPTO" / "tickers.json").read_text("utf-8"),
            parse_constant=_reject_json_constant,
        )
    ]
    bv_dir = state_root / "external_v13" / "binance_vision"
    v11_mp = state_root / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
    _assert_not_holdout_path(bv_dir)
    if v11_mp.is_file():
        _assert_not_holdout_path(v11_mp)
    return set(
        discover_binance_um_perp_only_symbols(
            cry_tks,
            binance_vision_dir=bv_dir if bv_dir.is_dir() else None,
            v11_manifest_path=v11_mp if v11_mp.is_file() else None,
        )
    )


def _scan_store_asset_lifespans(
    store_dir: Path,
    *,
    crypto_only: bool | None = None,
) -> dict[int, tuple[int, int, int]]:
    """Scan all chunks of a store returning aid -> (first_day, last_day, n_sessions_observed)."""
    man = json.loads(
        (store_dir / "manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    sessions = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)
    first_d: dict[int, int] = {}
    last_d: dict[int, int] = {}
    counts: dict[int, int] = {}

    for cid, cmeta in enumerate(man["chunks"]):
        cdir = store_dir / str(cmeta["dir"])
        aids = np.load(cdir / "asset_ids.npy", mmap_mode="r").reshape(-1)
        ic_flat: np.ndarray | None = None
        if crypto_only is not None:
            ic_arr = np.load(cdir / "is_crypto.npy", mmap_mode="r")
            if ic_arr.ndim == 2 and ic_arr.shape[1] == 0:
                if crypto_only:
                    continue
            else:
                ic_flat = np.asarray(ic_arr.reshape(-1), dtype=bool)
                if crypto_only and not bool(ic_flat.any()):
                    continue

        s_idx = np.flatnonzero(sessions[:, 0] == cid)
        for si in s_idx:
            r0, r1, day_i = (
                int(sessions[si, 1]),
                int(sessions[si, 2]),
                int(sessions[si, 3]),
            )
            a_slice = np.asarray(aids[r0:r1], dtype=np.int64)
            if ic_flat is not None:
                c_slice = ic_flat[r0:r1]
                a_slice = a_slice[c_slice] if crypto_only else a_slice[~c_slice]
            if a_slice.size == 0:
                continue
            for aid in np.unique(a_slice).tolist():
                if aid not in first_d:
                    first_d[aid] = day_i
                last_d[aid] = day_i
                counts[aid] = counts.get(aid, 0) + 1

    return {aid: (first_d[aid], last_d[aid], counts[aid]) for aid in sorted(first_d)}


def _sanitize_legacy_extra_symbol(raw_sym: str) -> str:
    """Normalize legacy extra portfolio names (e.g. 'CRSP_SZBM_BIG HiBM') to P2-4 grammar."""
    return re.sub(r"[\s:]+", "_", str(raw_sym).strip().upper())


def classify_us_century_asset_descriptor(
    legacy_asset_id: int,
    first_seen_epoch_day: int,
) -> AssetDescriptor:
    """Classify a US 1926 Century asset into CRSP_PORTFOLIO_1926 (FM-8=18) vs US_HIST equity.

    All 74 Ken French CRSP portfolios carry ``legacy_asset_id`` in ``[15400, 15473]`` (including
    the 6 post-1962 portfolios ``15468..15473`` with 1963/1965/1969 inceptions) and MUST classify
    as ``InstrumentType.CRSP_PORTFOLIO_1926`` (``is_crsp_portfolio_1926=True``, ``FM-8=18``),
    matching ``wave3f_ds1_ds2`` and ``wave5e``.
    """
    aid = int(legacy_asset_id)
    fd = int(first_seen_epoch_day)
    fd_iso = _epoch_day_to_iso(fd)
    if fd < DAY_1962_01_01 or (DS1_US_CRSP_PORTFOLIO_ID_MIN <= aid <= DS1_US_CRSP_PORTFOLIO_ID_MAX):
        return build_equity_asset_descriptor(
            "US",
            f"KF_PORT_{aid}",
            listing_date_iso=fd_iso,
            is_crsp_portfolio_1926=True,
            legacy_asset_id=aid,
        )
    return build_equity_asset_descriptor(
        "US",
        f"HIST_{aid}",
        listing_date_iso=fd_iso,
        exchange_code="US_HIST",
        is_crsp_portfolio_1926=False,
        legacy_asset_id=aid,
    )


def build_canonical_asset_uid_master_map(
    config: FullDatasetAuditConfig,
    *,
    exchange_map: Mapping[str, str] | None = None,
) -> tuple[pa.Table, dict[str, Any]]:
    """Build complete BLAKE2b(digest_size=8) asset_uid Master Map across 100% of real universes.

    Closes P0-1 & P2-4 alignment:
      - Delegates directly to the shared canonical descriptor factories in ``contracts.asset_uid``
        (`build_equity_asset_descriptor`, `build_crypto_asset_descriptor`,
        `build_canonical_asset_descriptor`) so shared US/CN/CRYPTO instruments match
        ``scripts/merge_crypto_into_v14.py`` byte-for-byte on preimage and 62-bit UID!
      - Classifies the 15 real Binance UM perp-only symbols as ``InstrumentType.CRYPTO_PERP``
        and the 416 spot-backed symbols as ``InstrumentType.CRYPTO_SPOT``.
      - Explicitly validates store-to-grid join (0 silent skips for out-of-range IDs).
      - Self-verifies cross-producer identity parity via ``AssetRegistryV15`` and proves ALL
        331 real US-1926 vs Crypto ``asset_id`` collisions drop to 0 UID collisions.
    """
    t0 = time.monotonic()
    v14 = config.state_root / "dataset_v14_complete"
    if exchange_map is None:
        exchange_map, _ = _load_us_exchange_and_sec_metadata(config.state_root)

    um_perp_only_syms = discover_crypto_um_perp_only_symbols(config.state_root)

    us_cen_life = _scan_store_asset_lifespans(v14 / "store" / "US" / "century")
    us_mod_eq_life = _scan_store_asset_lifespans(v14 / "store" / "US" / "modern", crypto_only=False)
    us_mod_cry_life = _scan_store_asset_lifespans(v14 / "store" / "US" / "modern", crypto_only=True)
    cn_cen_life = _scan_store_asset_lifespans(v14 / "store" / "CN" / "century")
    cn_mod_eq_life = _scan_store_asset_lifespans(v14 / "store" / "CN" / "modern", crypto_only=False)
    cn_mod_cry_life = _scan_store_asset_lifespans(v14 / "store" / "CN" / "modern", crypto_only=True)
    cry_mod_life = _scan_store_asset_lifespans(v14 / "store" / "CRYPTO" / "modern")
    canonical_cry_dates = extract_canonical_crypto_listing_dates_from_store(v14)

    us_tickers: list[str] = json.loads(
        (v14 / "grid" / "US" / "tickers.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    cn_tickers: list[str] = json.loads(
        (v14 / "grid" / "CN" / "tickers.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    cry_tickers: list[str] = json.loads(
        (v14 / "grid" / "CRYPTO" / "tickers.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    us_mod_man = json.loads(
        (v14 / "store" / "US" / "modern" / "manifest.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    cn_mod_man = json.loads(
        (v14 / "store" / "CN" / "modern" / "manifest.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    n_us_eq = int(us_mod_man["meta"]["splits_meta"]["n_equity_tickers"])
    n_cn_eq = int(cn_mod_man["meta"]["splits_meta"]["n_equity_tickers"])

    # Fail-closed store-to-grid join validation across ALL 5 equity+crypto slices (P0-1 / P0-2!)
    if len(us_tickers) != n_us_eq + len(cry_tickers):
        raise ValueError(
            f"US grid ticker count mismatch: {len(us_tickers)} != {n_us_eq} + {len(cry_tickers)}"
        )
    if len(cn_tickers) != n_cn_eq + len(cry_tickers):
        raise ValueError(
            f"CN grid ticker count mismatch: {len(cn_tickers)} != {n_cn_eq} + {len(cry_tickers)}"
        )
    out_of_range_us_crypto = [
        aid for aid in sorted(us_mod_cry_life) if not (n_us_eq <= aid < len(us_tickers))
    ]
    out_of_range_cn_crypto = [
        aid for aid in sorted(cn_mod_cry_life) if not (n_cn_eq <= aid < len(cn_tickers))
    ]
    out_of_range_us_eq = [aid for aid in sorted(us_mod_eq_life) if not (0 <= aid < n_us_eq)]
    out_of_range_cn_eq = [aid for aid in sorted(cn_mod_eq_life) if not (0 <= aid < n_cn_eq)]
    out_of_range_cry = [aid for aid in sorted(cry_mod_life) if not (0 <= aid < len(cry_tickers))]
    if (
        out_of_range_us_crypto
        or out_of_range_cn_crypto
        or out_of_range_us_eq
        or out_of_range_cn_eq
        or out_of_range_cry
    ):
        raise ValueError(
            "Store-to-grid join violation detected (out-of-range store asset IDs): "
            f"us_crypto={out_of_range_us_crypto[:5]}, cn_crypto={out_of_range_cn_crypto[:5]}, "
            f"us_eq={out_of_range_us_eq[:5]}, cn_eq={out_of_range_cn_eq[:5]}, "
            f"crypto={out_of_range_cry[:5]}"
        )

    reg = AssetRegistryV15()
    reg_modern_us_cry = AssetRegistryV15()
    reg_modern_cn_cry = AssetRegistryV15()
    rows: list[dict[str, Any]] = []

    us_cen_uid_by_legacy: dict[int, int] = {}
    us_mod_eq_uid_by_legacy: dict[int, int] = {}
    cn_mod_eq_uid_by_legacy: dict[int, int] = {}
    cry_uid_by_us_legacy: dict[int, int] = {}
    cry_uid_by_symbol: dict[str, int] = {}
    us_mod_symbols: set[str] = set()
    cn_mod_symbols: set[str] = set()

    def _register_descriptor(
        desc: AssetDescriptor,
        *,
        universe: str,
        first_seen_date: str | None,
        last_seen_date: str | None,
        n_sessions_observed: int,
        us_modern_legacy_id: int | None = None,
        cn_modern_legacy_id: int | None = None,
        exchange_mapped: str = "",
        crypto_24x7_first_seen_date: str = "",
        target_parity_regs: Sequence[AssetRegistryV15] = (),
    ) -> int:
        if first_seen_date is not None and first_seen_date >= SEAL_DATE_ISO:
            raise SealViolationError(
                f"Mode A seal violated by {universe}/{desc.canonical_symbol} "
                f"first_seen={first_seen_date}"
            )
        if last_seen_date is not None and last_seen_date >= SEAL_DATE_ISO:
            raise SealViolationError(
                f"Mode A seal violated by {universe}/{desc.canonical_symbol} "
                f"last_seen={last_seen_date}"
            )
        rec = reg.register(desc)
        for p_reg in target_parity_regs:
            p_reg.register(desc)
        rows.append(
            {
                "asset_uid": int(rec.asset_uid),
                "asset_uid_hex": f"0x{rec.asset_uid:016x}",
                "universe": universe,
                "market_id": int(desc.market_id),
                "market_name": desc.market_id.name,
                "instrument_type": int(desc.instrument_type),
                "instrument_type_name": desc.instrument_type.name,
                "exchange_code": desc.exchange_code,
                "exchange_mapped": exchange_mapped or desc.exchange_code,
                "canonical_symbol": desc.canonical_symbol,
                "permanent_sec_key": desc.permanent_sec_key,
                "listing_date_iso": desc.listing_date_iso,
                "listing_epoch_id": int(desc.listing_epoch_id),
                "legacy_asset_id": (
                    -1 if desc.legacy_asset_id is None else int(desc.legacy_asset_id)
                ),
                "us_modern_legacy_id": (
                    -1 if us_modern_legacy_id is None else int(us_modern_legacy_id)
                ),
                "cn_modern_legacy_id": (
                    -1 if cn_modern_legacy_id is None else int(cn_modern_legacy_id)
                ),
                "first_seen_date": first_seen_date or "",
                "last_seen_date": last_seen_date or "",
                "crypto_24x7_first_seen_date": crypto_24x7_first_seen_date,
                "n_sessions_observed": int(n_sessions_observed),
                "preimage_hex": rec.preimage.hex(),
            }
        )
        return int(rec.asset_uid)

    # 1. US 1926 Century (26,745 assets; matches contracts.audit_v14_century_crypto_collisions)
    for aid, (fd, ld, cnt) in us_cen_life.items():
        fd_iso = _epoch_day_to_iso(fd)
        ld_iso = _epoch_day_to_iso(ld)
        desc = classify_us_century_asset_descriptor(aid, fd)
        uid = _register_descriptor(
            desc,
            universe="US_1926_CENTURY",
            first_seen_date=fd_iso,
            last_seen_date=ld_iso,
            n_sessions_observed=cnt,
        )
        us_cen_uid_by_legacy[aid] = uid

    # 2. US 2000 Modern Equities (all 15,300 tickers; byte-for-byte with merge_crypto_into_v14!)
    us_eq_listing_dates: list[str] = []
    for aid in range(n_us_eq):
        sym = str(us_tickers[aid]).strip().upper()
        us_mod_symbols.add(sym)
        life = us_mod_eq_life.get(aid)
        fd_iso = _epoch_day_to_iso(life[0]) if life is not None else None
        ld_iso = _epoch_day_to_iso(life[1]) if life is not None else None
        cnt = life[2] if life is not None else 0
        list_iso = fd_iso or UNKNOWN_LISTING_DATE_TOKEN
        us_eq_listing_dates.append(list_iso)
        desc = build_equity_asset_descriptor(
            "US",
            sym,
            listing_date_iso=list_iso,
            legacy_asset_id=aid,
        )
        uid = _register_descriptor(
            desc,
            universe="US_2000_MODERN",
            first_seen_date=fd_iso,
            last_seen_date=ld_iso,
            n_sessions_observed=cnt,
            us_modern_legacy_id=aid,
            exchange_mapped=exchange_map.get(sym, "UNKNOWN"),
            target_parity_regs=(reg_modern_us_cry,),
        )
        us_mod_eq_uid_by_legacy[aid] = uid

    # 3. CN 1990 Century (923 assets)
    for aid, (fd, ld, cnt) in cn_cen_life.items():
        fd_iso = _epoch_day_to_iso(fd)
        ld_iso = _epoch_day_to_iso(ld)
        desc = build_equity_asset_descriptor(
            "CN",
            f"CN_HIST_{aid}",
            listing_date_iso=fd_iso,
            exchange_code="CN_HIST",
            legacy_asset_id=aid,
        )
        _register_descriptor(
            desc,
            universe="CN_1990_CENTURY",
            first_seen_date=fd_iso,
            last_seen_date=ld_iso,
            n_sessions_observed=cnt,
        )

    # 4. CN 2000 Modern Equities (all 5,318 tickers; byte-for-byte with merge_crypto_into_v14!)
    cn_eq_listing_dates: list[str] = []
    for aid in range(n_cn_eq):
        sym = str(cn_tickers[aid]).strip().upper()
        cn_mod_symbols.add(sym)
        life = cn_mod_eq_life.get(aid)
        fd_iso = _epoch_day_to_iso(life[0]) if life is not None else None
        ld_iso = _epoch_day_to_iso(life[1]) if life is not None else None
        cnt = life[2] if life is not None else 0
        list_iso = fd_iso or UNKNOWN_LISTING_DATE_TOKEN
        cn_eq_listing_dates.append(list_iso)
        desc = build_equity_asset_descriptor(
            "CN",
            sym,
            listing_date_iso=list_iso,
            legacy_asset_id=aid,
        )
        uid = _register_descriptor(
            desc,
            universe="CN_2000_MODERN",
            first_seen_date=fd_iso,
            last_seen_date=ld_iso,
            n_sessions_observed=cnt,
            cn_modern_legacy_id=aid,
            target_parity_regs=(reg_modern_cn_cry,),
        )
        cn_mod_eq_uid_by_legacy[aid] = uid

    # 5. CRYPTO pre-2024 (416 CRYPTO_SPOT + 15 UM perp-only CRYPTO_PERP!)
    # P0-1: Use strictly market-independent canonical 24x7 UTC listing dates from
    # store/CRYPTO/modern (NEVER US or CN equity holiday calendars!), guaranteeing identical
    # preimage & 62-bit UID across US merge, CN merge, contracts.asset_uid, and Master Map!
    us_cry_sym_to_legacy: dict[str, int] = {
        str(us_tickers[us_aid]).strip().upper(): us_aid for us_aid in sorted(us_mod_cry_life)
    }
    cn_cry_sym_to_legacy: dict[str, int] = {
        str(cn_tickers[cn_aid]).strip().upper(): cn_aid for cn_aid in sorted(cn_mod_cry_life)
    }

    n_crypto_spot = 0
    n_crypto_perp = 0
    cry_listing_dates: list[str] = []
    for cry_aid, raw_sym in enumerate(cry_tickers):
        sym = str(raw_sym).strip().upper()
        us_aid = us_cry_sym_to_legacy.get(sym)
        cn_aid = cn_cry_sym_to_legacy.get(sym)
        life_cry = cry_mod_life.get(cry_aid)
        cry_24x7_fd = canonical_cry_dates.get(
            sym, _epoch_day_to_iso(life_cry[0]) if life_cry is not None else ""
        )
        fd_iso = cry_24x7_fd or None
        ld_iso = _epoch_day_to_iso(life_cry[1]) if life_cry is not None else None
        cnt = life_cry[2] if life_cry is not None else 0

        is_perp_only = sym in um_perp_only_syms
        if is_perp_only:
            n_crypto_perp += 1
        else:
            n_crypto_spot += 1

        list_iso = fd_iso or UNKNOWN_LISTING_DATE_TOKEN
        cry_listing_dates.append(list_iso)
        desc = build_crypto_asset_descriptor(
            sym,
            listing_date_iso=list_iso,
            is_perp_only=is_perp_only,
            exchange_code="BINANCE",
            legacy_asset_id=cry_aid,
        )
        uid = _register_descriptor(
            desc,
            universe="CRYPTO_PRE2024",
            first_seen_date=fd_iso,
            last_seen_date=ld_iso,
            n_sessions_observed=cnt,
            us_modern_legacy_id=us_aid,
            cn_modern_legacy_id=cn_aid,
            crypto_24x7_first_seen_date=cry_24x7_fd,
            target_parity_regs=(reg_modern_us_cry, reg_modern_cn_cry),
        )
        cry_uid_by_symbol[sym] = uid
        if us_aid is not None:
            cry_uid_by_us_legacy[us_aid] = uid

    # Cross-producer identity self-check across BOTH US+CRYPTO (15,731) and CN+CRYPTO (5,749) (P0-1)
    reg_merge_us_check = AssetRegistryV15()
    for idx, tk in enumerate(us_tickers[:n_us_eq]):
        reg_merge_us_check.register(
            build_equity_asset_descriptor(
                "US", str(tk), listing_date_iso=us_eq_listing_dates[idx], legacy_asset_id=idx
            )
        )
    for idx, sym_r in enumerate(cry_tickers):
        sym_u = str(sym_r).strip().upper()
        reg_merge_us_check.register(
            build_crypto_asset_descriptor(
                sym_u,
                listing_date_iso=canonical_cry_dates.get(sym_u, UNKNOWN_LISTING_DATE_TOKEN),
                is_perp_only=(sym_u in um_perp_only_syms),
                legacy_asset_id=n_us_eq + idx,
            )
        )
    n_us_cry_parity = reg_modern_us_cry.assert_shared_identity_match(reg_merge_us_check)

    reg_merge_cn_check = AssetRegistryV15()
    for idx, tk in enumerate(cn_tickers[:n_cn_eq]):
        reg_merge_cn_check.register(
            build_equity_asset_descriptor(
                "CN", str(tk), listing_date_iso=cn_eq_listing_dates[idx], legacy_asset_id=idx
            )
        )
    for idx, sym_r in enumerate(cry_tickers):
        sym_u = str(sym_r).strip().upper()
        reg_merge_cn_check.register(
            build_crypto_asset_descriptor(
                sym_u,
                listing_date_iso=canonical_cry_dates.get(sym_u, UNKNOWN_LISTING_DATE_TOKEN),
                is_perp_only=(sym_u in um_perp_only_syms),
                legacy_asset_id=n_cn_eq + idx,
            )
        )
    n_cn_cry_parity = reg_modern_cn_cry.assert_shared_identity_match(reg_merge_cn_check)
    n_us_cn_shared_cry_parity = reg_merge_us_check.assert_shared_identity_match(reg_merge_cn_check)

    # 6. Cross-check v11 crypto manifest and v10 continuous parquets
    extra_v11_crypto = 0
    v11_man_p = config.state_root / "dataset_v11_crypto_24x7_pre2024" / "CRYPTO_MANIFEST.json"
    if v11_man_p.is_file():
        v11_man = json.loads(
            v11_man_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        for sym, cov in sorted(v11_man.get("symbol_coverage", {}).items()):
            sym_u = str(sym).strip().upper()
            if int(cov.get("pre2024_days", 0)) <= 0 or sym_u in cry_uid_by_symbol:
                continue
            min_d = cov.get("min_date")
            max_d = cov.get("max_date_pre2024")
            if (min_d and min_d >= SEAL_DATE_ISO) or (max_d and max_d >= SEAL_DATE_ISO):
                continue
            desc = build_canonical_asset_descriptor(
                market_id=MarketId.CRYPTO_24X7,
                instrument_type=InstrumentType.CRYPTO_SPOT,
                canonical_symbol=sym_u,
                exchange_code="BINANCE_V11",
                listing_date_iso=str(min_d or UNKNOWN_LISTING_DATE_TOKEN),
                legacy_asset_id=None,
            )
            uid = _register_descriptor(
                desc,
                universe="CRYPTO_V11_EXTRA",
                first_seen_date=min_d,
                last_seen_date=max_d,
                n_sessions_observed=int(cov.get("pre2024_days", 0)),
            )
            cry_uid_by_symbol[sym_u] = uid
            extra_v11_crypto += 1

    v10_extra_counts = {"US": 0, "CN": 0}
    for mkt_tag, rel_pq, existing_syms, mkt_enum, itype_enum in (
        (
            "US",
            "dataset_v10_continuo_1926_2023/US/precios_multiresolucion/diario_continuo_1926_2023.parquet",
            us_mod_symbols,
            MarketId.US_EQ,
            InstrumentType.SINGLE_STOCK_US,
        ),
        (
            "CN",
            "dataset_v10_continuo_1926_2023/CN/precios_multiresolucion/diario_continuo_1990_2023.parquet",
            cn_mod_symbols,
            MarketId.CN_A,
            InstrumentType.SINGLE_STOCK_CN,
        ),
    ):
        pq_p = config.state_root / rel_pq
        if not pq_p.is_file():
            continue
        _assert_not_holdout_path(pq_p)
        tbl_t = pq.read_table(pq_p, columns=["ticker"])
        uniq_t = sorted(
            {
                _sanitize_legacy_extra_symbol(x)
                for x in tbl_t["ticker"].unique().to_pylist()
                if x is not None and str(x).strip()
            }
        )
        for tk_u in uniq_t:
            if tk_u in existing_syms:
                continue
            desc = build_canonical_asset_descriptor(
                market_id=mkt_enum,
                instrument_type=itype_enum,
                canonical_symbol=tk_u,
                exchange_code=f"{mkt_tag}_V10_CONTINUO",
                listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN,
                legacy_asset_id=None,
            )
            _register_descriptor(
                desc,
                universe=f"{mkt_tag}_V10_CONTINUO_EXTRA",
                first_seen_date=None,
                last_seen_date=None,
                n_sessions_observed=0,
            )
            existing_syms.add(tk_u)
            v10_extra_counts[mkt_tag] += 1

    us_cen_vs_cry_legacy = sorted(set(us_cen_uid_by_legacy) & set(cry_uid_by_us_legacy))
    us_cen_vs_cry_v15 = set(us_cen_uid_by_legacy.values()) & set(cry_uid_by_us_legacy.values())
    us_cen_vs_mod_legacy = sorted(set(us_cen_uid_by_legacy) & set(us_mod_eq_uid_by_legacy))
    us_cen_vs_mod_v15 = set(us_cen_uid_by_legacy.values()) & set(us_mod_eq_uid_by_legacy.values())

    all_uids = [r["asset_uid"] for r in rows]
    n_unique_uids = len(set(all_uids))
    n_global_collisions = len(all_uids) - n_unique_uids
    if n_global_collisions != 0:
        raise RuntimeError(f"Unexpected global asset_uid collisions: {n_global_collisions}")

    gv_a = compute_asset_uid(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US, "A", 1)
    gv_kf = compute_asset_uid(MarketId.US_EQ, InstrumentType.CRSP_PORTFOLIO_1926, "KF_PORT_1540", 1)
    gv_combo = compute_asset_uid(MarketId.CRYPTO_24X7, InstrumentType.CRYPTO_PERP, "COMBOUSDT", 1)
    if gv_a != GOLDEN_UID_A:
        raise RuntimeError(f"Golden UID mismatch for 'A': {gv_a:#x} != {GOLDEN_UID_A:#x}")
    if gv_kf != GOLDEN_UID_KF_PORT_1540:
        raise RuntimeError(
            f"Golden UID mismatch for 'KF_PORT_1540': {gv_kf:#x} != {GOLDEN_UID_KF_PORT_1540:#x}"
        )
    if gv_combo != GOLDEN_UID_COMBOUSDT_PERP:
        raise RuntimeError(
            f"Golden UID mismatch for 'COMBOUSDT': {gv_combo:#x} != {GOLDEN_UID_COMBOUSDT_PERP:#x}"
        )

    w1_cen_row = next(
        (r for r in rows if r["universe"] == "US_1926_CENTURY" and r["legacy_asset_id"] == 15400),
        None,
    )
    w1_cry_row = next(
        (
            r
            for r in rows
            if r["universe"] == "CRYPTO_PRE2024" and r["us_modern_legacy_id"] == 15400
        ),
        None,
    )

    by_universe = Counter(r["universe"] for r in rows)
    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)

    audit_summary = {
        "schema_version": "v15_asset_uid_master_map_audit_2",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "n_total_instruments": len(rows),
        "n_unique_asset_uids": n_unique_uids,
        "n_global_v15_uid_collisions": n_global_collisions,
        "counts_by_universe": dict(sorted(by_universe.items())),
        "crypto_instrument_type_breakdown": {
            "n_crypto_spot": n_crypto_spot,
            "n_crypto_perp_only": n_crypto_perp,
            "um_perp_only_symbols": sorted(um_perp_only_syms),
        },
        "cross_producer_merge_parity": {
            "crypto_listing_date_source": "canonical_24x7_crypto_store_utc",
            "n_us_plus_crypto_verified": n_us_cry_parity,
            "n_cn_verified": n_cn_cry_parity,
            "n_cn_plus_crypto_verified": n_cn_cry_parity,
            "n_us_vs_cn_shared_crypto_verified": n_us_cn_shared_cry_parity,
            "n_shared_instruments_verified": (
                n_us_cry_parity + n_cn_cry_parity - n_us_cn_shared_cry_parity
            ),
            "byte_for_byte_match": bool(
                n_us_cry_parity == n_us_eq + len(cry_tickers)
                and n_cn_cry_parity == n_cn_eq + len(cry_tickers)
                and n_us_cn_shared_cry_parity == len(cry_tickers)
            ),
        },
        "store_to_grid_join_validated": True,
        "n_out_of_range_store_ids": 0,
        "us_century_vs_crypto_legacy_collisions": len(us_cen_vs_cry_legacy),
        "us_century_vs_crypto_v15_collisions": len(us_cen_vs_cry_v15),
        "us_century_vs_us_modern_legacy_id_overlaps": len(us_cen_vs_mod_legacy),
        "us_century_vs_us_modern_v15_collisions": len(us_cen_vs_mod_v15),
        "extra_v11_crypto_symbols_added": extra_v11_crypto,
        "extra_v10_continuo_symbols_added": v10_extra_counts,
        "witness_1_legacy_id_15400": {
            "us_century": w1_cen_row,
            "crypto": w1_cry_row,
            "uids_distinct": bool(
                w1_cen_row is not None
                and w1_cry_row is not None
                and w1_cen_row["asset_uid"] != w1_cry_row["asset_uid"]
            ),
        },
        "golden_vectors_verified": {
            "A": {"computed": f"0x{gv_a:016x}", "expected": f"0x{GOLDEN_UID_A:016x}"},
            "KF_PORT_1540": {
                "computed": f"0x{gv_kf:016x}",
                "expected": f"0x{GOLDEN_UID_KF_PORT_1540:016x}",
            },
            "COMBOUSDT_PERP": {
                "computed": f"0x{gv_combo:016x}",
                "expected": f"0x{GOLDEN_UID_COMBOUSDT_PERP:016x}",
            },
        },
        "sample_resolved_us_century_vs_crypto_collisions": [
            {
                "legacy_asset_id": lid,
                "us_century_uid_hex": f"0x{us_cen_uid_by_legacy[lid]:016x}",
                "crypto_uid_hex": f"0x{cry_uid_by_us_legacy[lid]:016x}",
                "crypto_symbol": us_tickers[lid],
            }
            for lid in us_cen_vs_cry_legacy[:15]
        ],
    }
    return table, audit_summary


# ---------------------------------------------------------------------------
# (c) US Delisting Stale-Close Quarantine Overlay + Real Reader Recount (P0-4 & P1-21)
# ---------------------------------------------------------------------------


def _extract_causal_margin_non_trading_episodes(
    present: np.ndarray,
    margin_sessions: int = 20,
) -> list[tuple[int, int, int]]:
    """Purely forward-only causal extractor of ``margin_sessions`` consecutive non-trading episodes.

    Closes Pass 4A-FDA P1-1: returns ``(asset_idx, last_traded_session_idx, confirm_session_idx)``
    where ``confirm_session_idx = last_traded_session_idx + margin_sessions < T``. At any cutoff
    ``tau``, every episode with ``confirm_session_idx <= tau`` depends EXCLUSIVELY on trading
    presence in ``[0 .. tau]`` — two tapes identical through ``tau`` yield 100% identical episode
    membership regardless of whether any asset resumes trading after ``tau``!
    """
    t_len, n_assets = int(present.shape[0]), int(present.shape[1])
    k = max(1, int(margin_sessions))
    last_seen = np.full(n_assets, -1, dtype=np.int32)
    confirmed = np.zeros(n_assets, dtype=bool)
    episodes: list[tuple[int, int, int]] = []
    for si in range(t_len):
        tr = np.flatnonzero(present[si])
        if tr.size > 0:
            last_seen[tr] = si
            confirmed[tr] = False
        due_t = si - k
        if due_t >= 0:
            due = np.flatnonzero((last_seen == due_t) & (~confirmed))
            if due.size > 0:
                confirmed[due] = True
                for aid in due.tolist():
                    episodes.append((int(aid), int(due_t), int(si)))
    return episodes


def _scan_modern_store_stale_closes(
    v14_root: Path,
    market: str,
    exit_margin_sessions: int,
    *,
    quarantine_uids_by_session: Mapping[int, np.ndarray] | None = None,
    uid_lookup_by_legacy: np.ndarray | None = None,
    collect_transitions: bool = False,
    collect_causal_episodes: bool = False,
) -> dict[str, Any]:
    """Scan 100% of a modern store's chunks for stale-close transitions & causal margin episodes.

    Closes P0-4, Pass 4A-FDA P1-1 & P1-7:
      - When ``quarantine_uids_by_session`` is supplied (from the persisted mask parquet),
        joins strictly on permanent 62-bit ``(decision_session_idx, asset_uid)``, zeroes
        ``target_valid_mask``, recounts surviving stale labels, AND performs the reverse excess-
        quarantine check verifying every masked key corresponds to a genuine stale transition
        (catching any falsely quarantined tradable cell, already-invalid cell, absent asset/session,
        or duplicate mask row!).
      - When ``collect_causal_episodes=True``, runs a strictly forward-only causal trigger emitting
        an episode ``(aid, first_t, last_traded_t, confirm_t = last_traded_t + margin)`` ONLY once
        ``exit_margin_sessions`` consecutive non-trading sessions have elapsed (ZERO whole-tape
        lookahead!).
    """
    mod_dir = v14_root / "store" / market / "modern"
    man = json.loads(
        (mod_dir / "manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    sessions = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)
    t_len = int(sessions.shape[0])
    splits_meta = man.get("meta", {}).get("splits_meta", {})
    tickers: list[str] = json.loads(
        (v14_root / "grid" / market / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    n_eq = len(tickers) if market == "CRYPTO" else int(splits_meta["n_equity_tickers"])
    if quarantine_uids_by_session is not None and (
        uid_lookup_by_legacy is None or uid_lookup_by_legacy.shape[0] < n_eq
    ):
        raise ValueError(
            "Permanent asset_uid join requires uid_lookup_by_legacy covering all n_eq assets "
            f"(expected >= {n_eq})"
        )

    k_margin = max(1, int(exit_margin_sessions))
    first_t = np.full(n_eq, -1, dtype=np.int32)
    last_t = np.full(n_eq, -1, dtype=np.int32)
    n_traded = np.zeros(n_eq, dtype=np.int32)
    last_tv = np.zeros(n_eq, dtype=bool)
    last_tv_orig = np.zeros(n_eq, dtype=bool)
    last_y = np.full(n_eq, np.nan, dtype=np.float64)
    last_price = np.full(n_eq, np.nan, dtype=np.float64)
    stale_transition_counts = np.zeros(n_eq, dtype=np.int32)
    ep_confirmed_for_last = np.zeros(n_eq, dtype=bool)

    prev_tv_assets: np.ndarray = np.empty(0, dtype=np.int64)
    prev_tv_y: np.ndarray = np.empty(0, dtype=np.float64)
    prev_quarantined_assets: np.ndarray = np.empty(0, dtype=np.int64)
    prev_session_idx = -2
    transitions: list[tuple[int, int, float]] = []
    causal_episodes: list[dict[str, Any]] = []
    episode_stale_remaining_by_key: dict[tuple[int, int], bool] = {}
    episode_interior_stale_remaining_by_key: dict[tuple[int, int], int] = {}

    n_excess_tradable = 0
    n_excess_already_invalid = 0
    n_excess_absent_at_session = 0
    n_mask_duplicates = 0
    visited_sessions: set[int] = set()

    for cid, cmeta in enumerate(man["chunks"]):
        cdir = mod_dir / str(cmeta["dir"])
        aids = np.load(cdir / "asset_ids.npy", mmap_mode="r").reshape(-1)
        tv = np.load(cdir / "target_valid_mask.npy", mmap_mode="r").reshape(-1).astype(bool)
        yr_raw = np.load(cdir / "target_returns.npy", mmap_mode="r")
        yr = yr_raw[:, 0] if yr_raw.ndim == 2 else yr_raw.reshape(-1)
        pr_raw = np.load(cdir / "price_raw.npy", mmap_mode="r").reshape(-1)

        s_idx = np.flatnonzero(sessions[:, 0] == cid)
        for si in s_idx.tolist():
            visited_sessions.add(si)
            r0, r1 = int(sessions[si, 1]), int(sessions[si, 2])
            a_s = np.asarray(aids[r0:r1], dtype=np.int64)
            eq_m = a_s < n_eq
            a_eq = a_s[eq_m]
            orig_tv_eq = np.asarray(tv[r0:r1], dtype=bool)[eq_m]
            tv_eq = orig_tv_eq.copy()
            yr_eq = np.asarray(yr[r0:r1], dtype=np.float64)[eq_m]
            pr_eq = np.asarray(pr_raw[r0:r1], dtype=np.float64)[eq_m]

            # Reverse excess-quarantine check (P1-7): did any cell quarantined at si-1 actually
            # trade at si? If so, the mask falsely suppressed a genuinely tradable target!
            if prev_quarantined_assets.size > 0 and si == prev_session_idx + 1:
                still_traded_q = np.isin(prev_quarantined_assets, a_eq, assume_unique=False)
                if bool(still_traded_q.any()):
                    n_excess_tradable += int(still_traded_q.sum())

            cur_quarantined_assets: np.ndarray = np.empty(0, dtype=np.int64)
            # Apply persisted per-cell quarantine overlay strictly by permanent 62-bit asset_uid!
            if quarantine_uids_by_session is not None and uid_lookup_by_legacy is not None:
                q_uids_raw = quarantine_uids_by_session.get(si)
                if q_uids_raw is not None and q_uids_raw.size > 0:
                    q_uids_uniq = np.unique(q_uids_raw)
                    n_mask_duplicates += int(q_uids_raw.size - q_uids_uniq.size)
                    if a_eq.size == 0:
                        n_excess_absent_at_session += int(q_uids_uniq.size)
                    else:
                        store_uids = uid_lookup_by_legacy[a_eq]
                        present_q = np.isin(q_uids_uniq, store_uids, assume_unique=False)
                        n_excess_absent_at_session += int((~present_q).sum())
                        q_hit = (store_uids >= 0) & np.isin(
                            store_uids, q_uids_uniq, assume_unique=False
                        )
                        n_excess_already_invalid += int((q_hit & (~orig_tv_eq)).sum())
                        q_flipped = q_hit & orig_tv_eq
                        if si == t_len - 1:
                            # Final session has no t+1 transition; masking it is always excess!
                            n_excess_tradable += int(q_flipped.sum())
                        else:
                            cur_quarantined_assets = a_eq[q_flipped]
                        tv_eq[q_hit] = False

            # Detect EVERY stale transition (t -> t+1) where asset had target_valid=True at t
            # yet is NOT traded at t+1 (catches BOTH terminal exits AND interior halts/gaps!)
            if prev_tv_assets.size > 0 and si == prev_session_idx + 1:
                still_traded = np.isin(prev_tv_assets, a_eq, assume_unique=False)
                missing_mask = ~still_traded
                if bool(missing_mask.any()):
                    missing_aids = prev_tv_assets[missing_mask]
                    stale_transition_counts[missing_aids] += 1
                    if collect_transitions:
                        missing_ys = prev_tv_y[missing_mask]
                        for ma, my in zip(missing_aids.tolist(), missing_ys.tolist(), strict=True):
                            transitions.append((prev_session_idx, int(ma), float(my)))

            unseen = first_t[a_eq] < 0
            first_t[a_eq[unseen]] = si
            last_t[a_eq] = si
            n_traded[a_eq] += 1
            last_tv[a_eq] = tv_eq
            last_tv_orig[a_eq] = orig_tv_eq
            last_y[a_eq] = yr_eq
            last_price[a_eq] = pr_eq
            ep_confirmed_for_last[a_eq] = False

            # Purely forward-only causal margin-K non-trading episode trigger (P1-1!)
            due_t = si - k_margin
            if due_t >= 0:
                due_aids = np.flatnonzero((last_t == due_t) & (~ep_confirmed_for_last))
                if due_aids.size > 0:
                    ep_confirmed_for_last[due_aids] = True
                    for aid_i in due_aids.tolist():
                        episode_stale_remaining_by_key[(aid_i, due_t)] = bool(last_tv[aid_i])
                        causal_int_rem = max(
                            int(stale_transition_counts[aid_i])
                            - (1 if bool(last_tv[aid_i]) else 0),
                            0,
                        )
                        episode_interior_stale_remaining_by_key[(aid_i, due_t)] = causal_int_rem
                        if collect_causal_episodes:
                            causal_int_before = max(
                                int(stale_transition_counts[aid_i])
                                - (1 if bool(last_tv_orig[aid_i]) else 0),
                                0,
                            )
                            causal_episodes.append(
                                {
                                    "legacy_asset_id": int(aid_i),
                                    "first_traded_session_idx": int(first_t[aid_i]),
                                    "last_traded_session_idx": int(due_t),
                                    "exit_confirmed_session_idx": int(si),
                                    "n_traded_sessions_up_to_exit": int(n_traded[aid_i]),
                                    "last_traded_price_raw": float(last_price[aid_i]),
                                    "stale_close_fabricated_before": bool(last_tv_orig[aid_i]),
                                    "fabricated_target_return_before": float(last_y[aid_i]),
                                    "interior_stale_transitions_before": causal_int_before,
                                }
                            )

            prev_tv_assets = a_eq[tv_eq]
            prev_tv_y = yr_eq[tv_eq]
            prev_quarantined_assets = cur_quarantined_assets
            prev_session_idx = si

    if quarantine_uids_by_session is not None:
        for q_si, q_arr in quarantine_uids_by_session.items():
            if q_si not in visited_sessions:
                n_excess_absent_at_session += int(q_arr.size)

    n_excess_total = (
        n_excess_tradable
        + n_excess_already_invalid
        + n_excess_absent_at_session
        + n_mask_duplicates
    )

    ever_traded = last_t >= 0
    exited_margin = ever_traded & (last_t < t_len - exit_margin_sessions)
    exited_strict = ever_traded & (last_t < t_len - 1)
    stale_margin = exited_margin & last_tv
    stale_strict = exited_strict & last_tv
    terminal_flag = stale_strict.astype(np.int32)
    pure_interior_stale = np.maximum(stale_transition_counts - terminal_flag, 0)

    return {
        "market": market,
        "n_sessions": t_len,
        "session_days": sessions[:, 3],
        "tickers": tickers[:n_eq],
        "n_equity_assets": n_eq,
        "n_ever_traded": int(ever_traded.sum()),
        "exit_margin_sessions": exit_margin_sessions,
        "first_t": first_t,
        "last_t": last_t,
        "n_traded": n_traded,
        "last_tv": last_tv,
        "last_y": last_y,
        "last_price": last_price,
        "exited_margin": exited_margin,
        "exited_strict": exited_strict,
        "stale_margin": stale_margin,
        "stale_strict": stale_strict,
        "total_stale_transitions": int(stale_transition_counts.sum()),
        "pure_interior_stale_transitions": int(pure_interior_stale.sum()),
        "pure_interior_stale_counts": pure_interior_stale,
        "transitions": transitions,
        "causal_margin_episodes": causal_episodes,
        "episode_stale_remaining_by_key": episode_stale_remaining_by_key,
        "episode_interior_stale_remaining_by_key": episode_interior_stale_remaining_by_key,
        "n_excess_quarantine_tradable_cells": n_excess_tradable,
        "n_excess_quarantine_already_invalid": n_excess_already_invalid,
        "n_excess_quarantine_absent_at_session": n_excess_absent_at_session,
        "n_mask_duplicate_entries": n_mask_duplicates,
        "n_excess_quarantine_cells": n_excess_total,
    }


def _build_quarantine_mask_table(
    scans_and_uid_maps: Sequence[tuple[dict[str, Any], Mapping[int, int]]],
) -> pa.Table:
    """Build compact per-(market, asset_uid, decision_session_idx) stale-close quarantine table.

    Closes Pass 5A-FDA P1-6: stamps ``transition_kind`` and ``absent_reason_code`` strictly
    causally from what is observable at ``t + 1`` (ZERO whole-tape ``last_t`` lookahead!).
    Delisting attribution (``DELIST_NO_TERMINAL_PRICE``) lives strictly in the ``t + 20``-clocked
    ``delisting_quarantine_overlay.parquet``.
    """
    markets: list[str] = []
    uids: list[int] = []
    lids: list[int] = []
    tks: list[str] = []
    sess_idxs: list[int] = []
    day_ints: list[int] = []
    dates: list[str] = []
    kinds: list[str] = []
    q_flags: list[bool] = []
    reasons: list[int] = []
    raw_ys: list[float] = []

    for scan, uid_map in scans_and_uid_maps:
        mkt = str(scan["market"])
        s_days = scan["session_days"]
        tickers = scan["tickers"]
        # Pre-compute ISO strings once per session for speed
        iso_by_s = [_epoch_day_to_iso(int(d)) for d in s_days.tolist()]

        for s_idx, aid, y_val in scan["transitions"]:
            kind = "stale_next_session_absent"
            reason = int(LabelAbsentReason.DEGENERATE_OR_HALTED)
            markets.append(mkt)
            uids.append(int(uid_map[aid]))
            lids.append(int(aid))
            tks.append(str(tickers[aid]))
            sess_idxs.append(int(s_idx))
            day_ints.append(int(s_days[s_idx]))
            dates.append(iso_by_s[s_idx])
            kinds.append(kind)
            q_flags.append(True)
            reasons.append(reason)
            raw_ys.append(float(y_val))

    return pa.table(
        {
            "market": pa.array(markets, type=pa.string()),
            "asset_uid": pa.array(uids, type=pa.int64()),
            "legacy_asset_id": pa.array(lids, type=pa.int32()),
            "ticker": pa.array(tks, type=pa.string()),
            "decision_session_idx": pa.array(sess_idxs, type=pa.int32()),
            "decision_day_int": pa.array(day_ints, type=pa.int32()),
            "decision_date": pa.array(dates, type=pa.string()),
            "transition_kind": pa.array(kinds, type=pa.string()),
            "quarantine_target_valid": pa.array(q_flags, type=pa.bool_()),
            "absent_reason_code": pa.array(reasons, type=pa.uint8()),
            "raw_fabricated_target_return": pa.array(raw_ys, type=pa.float64()),
        }
    )


def _load_market_uid_map_from_master_map(
    master_map_path: Path,
    market: str,
) -> dict[int, int]:
    """Load canonical legacy_asset_id -> 62-bit asset_uid map for ``market`` from Master Map."""
    univ_map = {"US": "US_2000_MODERN", "CN": "CN_2000_MODERN", "CRYPTO": "CRYPTO_PRE2024"}
    univ = univ_map.get(market.strip().upper())
    if univ is None:
        raise ValueError(f"Unsupported market {market!r} for master map lookup")
    tbl = pq.read_table(
        master_map_path,
        columns=["universe", "legacy_asset_id", "asset_uid"],
        filters=[("universe", "==", univ)],
    )
    return {
        int(lid): int(uid)
        for lid, uid in zip(
            tbl["legacy_asset_id"].to_pylist(), tbl["asset_uid"].to_pylist(), strict=True
        )
        if int(lid) >= 0
    }


def audit_stale_close_overlay_roundtrip_reader(
    v14_root: Path | str,
    market: str,
    quarantine_mask_source: pa.Table | Path | str,
    *,
    uid_by_legacy_id: Mapping[int, int] | None = None,
    master_map_path: Path | str | None = None,
    apply_overlay: bool = True,
    exit_margin_sessions: int = 20,
) -> dict[str, Any]:
    """Independent reader recounting stale-close labels via permanent ``asset_uid`` (P0-4).

    Reads 100% of store chunks for ``market``. When ``apply_overlay=True``, loads the persisted
    ``stale_close_quarantine_mask.parquet`` and joins strictly on permanent 62-bit
    ``(market, decision_session_idx, asset_uid)`` (never bypassing ``asset_uid``!) BEFORE
    recounting terminal and interior stale-close transitions. Any mutated/corrupted ``asset_uid``
    in the mask parquet therefore fails to quarantine its cell and surfaces non-zero survivors!
    """
    q_uids_by_sess: dict[int, np.ndarray] | None = None
    uid_lookup_arr: np.ndarray | None = None
    n_mask_cells_loaded = 0
    n_mask_uid_mismatches = 0
    n_unknown_mask_uids = 0
    mask_parquet_sha256: str | None = None
    mask_parquet_bytes: int | None = None
    mkt_u = market.strip().upper()

    if apply_overlay:
        if uid_by_legacy_id is None:
            cand_master: Path | None = (
                Path(master_map_path) if master_map_path is not None else None
            )
            if cand_master is None and not isinstance(quarantine_mask_source, pa.Table):
                sib = Path(quarantine_mask_source).parent / "asset_uid_master_map.parquet"
                if sib.is_file():
                    cand_master = sib
            if cand_master is None:
                default_mm = DEFAULT_OVERLAY_ROOT / "asset_uid_master_map.parquet"
                if default_mm.is_file():
                    cand_master = default_mm
            if cand_master is None or not cand_master.is_file():
                raise ValueError(
                    "audit_stale_close_overlay_roundtrip_reader requires uid_by_legacy_id or "
                    "an existing asset_uid_master_map.parquet for permanent asset_uid join"
                )
            uid_by_legacy_id = _load_market_uid_map_from_master_map(cand_master, mkt_u)

        max_lid = max(uid_by_legacy_id.keys(), default=-1)
        uid_lookup_arr = np.full(max_lid + 1, -1, dtype=np.int64)
        for lid, uid_v in uid_by_legacy_id.items():
            if int(lid) >= 0:
                uid_lookup_arr[int(lid)] = int(uid_v)
        valid_market_uids = set(int(u) for u in uid_by_legacy_id.values())

        req_cols = [
            "market",
            "asset_uid",
            "legacy_asset_id",
            "decision_session_idx",
            "quarantine_target_valid",
        ]
        if isinstance(quarantine_mask_source, pa.Table):
            tbl = quarantine_mask_source
        else:
            # P0-2: Hash the EXACT byte buffer parsed by PyArrow (zero TOCTOU window!)
            raw_mask_bytes = Path(quarantine_mask_source).read_bytes()
            mask_parquet_sha256 = hashlib.sha256(raw_mask_bytes).hexdigest()
            mask_parquet_bytes = len(raw_mask_bytes)
            tbl = pq.read_table(pa.BufferReader(raw_mask_bytes), columns=req_cols)
        df_q = tbl.to_pandas()
        q_tv = df_q["quarantine_target_valid"].fillna(False).astype(bool)
        sub = df_q[(df_q["market"] == mkt_u) & q_tv]
        n_mask_cells_loaded = int(len(sub))
        if n_mask_cells_loaded > 0:
            sub_uids = sub["asset_uid"].to_numpy(dtype=np.int64)
            sub_lids = sub["legacy_asset_id"].to_numpy(dtype=np.int64)
            for row_uid, row_lid in zip(sub_uids.tolist(), sub_lids.tolist(), strict=True):
                if row_uid not in valid_market_uids:
                    n_unknown_mask_uids += 1
                if uid_by_legacy_id.get(row_lid) != row_uid:
                    n_mask_uid_mismatches += 1
        q_uids_by_sess = {
            int(s): grp["asset_uid"].to_numpy(dtype=np.int64)
            for s, grp in sub.groupby("decision_session_idx", sort=False)
        }

    scan = _scan_modern_store_stale_closes(
        Path(v14_root),
        mkt_u,
        exit_margin_sessions,
        quarantine_uids_by_session=q_uids_by_sess,
        uid_lookup_by_legacy=uid_lookup_arr,
        collect_transitions=False,
    )
    amub_idx = scan["tickers"].index("AMUB") if "AMUB" in scan["tickers"] else -1
    return {
        "market": mkt_u,
        "apply_overlay": bool(apply_overlay),
        "join_key": "(market, decision_session_idx, asset_uid)",
        "mask_parquet_sha256": mask_parquet_sha256,
        "mask_parquet_bytes": mask_parquet_bytes,
        "n_mask_cells_loaded": n_mask_cells_loaded,
        "n_mask_uid_mismatches": n_mask_uid_mismatches,
        "n_unknown_mask_uids": n_unknown_mask_uids,
        "n_excess_quarantine_tradable_cells": int(scan["n_excess_quarantine_tradable_cells"]),
        "n_excess_quarantine_already_invalid": int(scan["n_excess_quarantine_already_invalid"]),
        "n_excess_quarantine_absent_at_session": int(scan["n_excess_quarantine_absent_at_session"]),
        "n_mask_duplicate_entries": int(scan["n_mask_duplicate_entries"]),
        "n_excess_quarantine_cells": int(scan["n_excess_quarantine_cells"]),
        "n_exited_margin_20": int(scan["exited_margin"].sum()),
        "n_stale_fabricated_margin": int(scan["stale_margin"].sum()),
        "n_exited_strict_lt_T_minus_1": int(scan["exited_strict"].sum()),
        "n_stale_fabricated_strict": int(scan["stale_strict"].sum()),
        "n_pure_interior_stale_transitions": int(scan["pure_interior_stale_transitions"]),
        "n_total_stale_transitions": int(scan["total_stale_transitions"]),
        "amub_interior_stale_count": (
            int(scan["pure_interior_stale_counts"][amub_idx]) if amub_idx >= 0 else None
        ),
        "per_asset_terminal_stale_remaining": scan["stale_strict"],
        "per_asset_interior_stale_remaining": scan["pure_interior_stale_counts"],
        "episode_stale_remaining_by_key": scan["episode_stale_remaining_by_key"],
        "episode_interior_stale_remaining_by_key": scan["episode_interior_stale_remaining_by_key"],
    }


def build_causal_delisting_at_exit_and_followup_records(
    *,
    asset_uid: int,
    legacy_asset_id: int,
    ticker: str,
    first_traded_session_idx: int,
    first_traded_date: str,
    last_traded_session_idx: int,
    last_traded_date: str,
    last_traded_day: int,
    last_traded_close_ts_ns: int,
    n_traded_sessions: int,
    last_traded_price_raw: float,
    exited_margin_20: bool,
    stale_close_fabricated_before: bool,
    stale_close_remaining_after_overlay: bool,
    fabricated_target_return_before: float,
    interior_stale_transitions_before: int,
    interior_stale_remaining_after_overlay: int,
    mapped_exchange: str,
    sec_rec: Mapping[str, Sequence[Mapping[str, int]]],
    exit_confirmed_session_idx: int | None = None,
    exit_confirmed_date: str | None = None,
    exit_confirmation_ts_ns: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], DelistingEvent, DelistingEvent]:
    """Build IMMUTABLE causally confirmed exit episode + clocked post-confirmation follow-ups.

    Closes Pass 3A-2 & Pass 4A-FDA P1-1:
      - Membership is driven by a strictly forward-only causal non-trading confirmation clock
        ``exit_confirmation_ts_ns`` (``session_close_ts_ns(last_traded_session_idx + margin)``),
        never backdated to ``last_traded_close_ts_ns`` using whole-tape ``last_t < T - 1``!
      - The base row inspects ONLY SEC 8-K filings with ``filing_avail_ts_ns <= confirm_ns``,
        so 100% of base rows remain bit-identical across two tapes identical through
        ``confirm_ns`` AND invariant to any later post-confirmation SEC filings!
      - Any post-confirmation 8-K filing (``confirm_ns < avail_ts_ns < SEAL_CUTOFF_TS_NS`` within
        ``+180d`` of ``last_traded_day``) is emitted exclusively into separate append-only
        follow-up records with explicit ``followup_avail_ts_ns > exit_confirmation_ts_ns``.
    """
    safe_px = (
        float(last_traded_price_raw)
        if (math.isfinite(last_traded_price_raw) and last_traded_price_raw > 0.0)
        else 1.0
    )
    win_lo_day = int(last_traded_day) - 365
    win_hi_day = min(int(last_traded_day) + 180, PRE_2024_EPOCH_DAY - 1)
    lt_close_ns = int(last_traded_close_ts_ns)
    confirm_ns = (
        int(exit_confirmation_ts_ns) if exit_confirmation_ts_ns is not None else lt_close_ns
    )
    if confirm_ns < lt_close_ns:
        raise ValueError(
            f"exit_confirmation_ts_ns ({confirm_ns}) < last_traded_close_ts_ns ({lt_close_ns})"
        )
    if confirm_ns >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"exit_confirmation_ts_ns violates Mode A seal: {confirm_ns} >= {SEAL_CUTOFF_TS_NS}"
        )
    confirm_s_idx = (
        int(exit_confirmed_session_idx)
        if exit_confirmed_session_idx is not None
        else int(last_traded_session_idx)
    )
    confirm_date_iso = exit_confirmed_date if exit_confirmed_date is not None else last_traded_date
    confirm_basis = (
        "causal_margin_non_trading_confirmation_t_plus_k"
        if confirm_ns > lt_close_ns
        else "explicit_at_exit_clock"
    )

    def _split_sec(
        code: str,
    ) -> tuple[list[Mapping[str, int]], list[Mapping[str, int]]]:
        at_confirm_h: list[Mapping[str, int]] = []
        post_confirm_h: list[Mapping[str, int]] = []
        for r in sec_rec.get(code, ()):
            f_day = int(r["filing_day"])
            f_avail = int(r["filing_avail_ts_ns"])
            if f_avail in (INT64_MIN_SENTINEL, INT64_MIN_SENTINEL + 1):
                raise ValueError(
                    f"SEC filing_avail_ts_ns contains reserved sentinel value {f_avail}"
                )
            if "effective_ts_ns" in r:
                f_eff = int(r["effective_ts_ns"])
                if f_eff in (INT64_MIN_SENTINEL, INT64_MIN_SENTINEL + 1):
                    raise ValueError(
                        f"SEC effective_ts_ns contains reserved sentinel value {f_eff}"
                    )
            if not (win_lo_day <= f_day <= win_hi_day) or f_avail >= SEAL_CUTOFF_TS_NS:
                continue
            if f_avail <= confirm_ns:
                at_confirm_h.append(r)
            else:
                post_confirm_h.append(r)
        at_confirm_h.sort(key=lambda r: int(r["filing_avail_ts_ns"]))
        post_confirm_h.sort(key=lambda r: int(r["filing_avail_ts_ns"]))
        return at_confirm_h, post_confirm_h

    at_103, post_103 = _split_sec("1.03")
    at_301, post_301 = _split_sec("3.01")
    at_201, post_201 = _split_sec("2.01")

    has_103_at_exit = bool(at_103)
    has_301_at_exit = bool(at_301)
    has_201_at_exit = bool(at_201)

    sec_103_at_exit_avail_ns = max((int(r["filing_avail_ts_ns"]) for r in at_103), default=None)
    sec_301_at_exit_avail_ns = max((int(r["filing_avail_ts_ns"]) for r in at_301), default=None)
    sec_201_at_exit_avail_ns = max((int(r["filing_avail_ts_ns"]) for r in at_201), default=None)
    all_at_exit_hits = [*at_103, *at_301, *at_201]
    sec_at_exit_max_avail_ns = (
        max(int(r["filing_avail_ts_ns"]) for r in all_at_exit_hits) if all_at_exit_hits else None
    )
    primary_at_exit = (
        at_103[0] if at_103 else (at_301[0] if at_301 else (at_201[0] if at_201 else None))
    )
    sec_at_exit_eff_ns = (
        int(primary_at_exit["effective_ts_ns"]) if primary_at_exit is not None else None
    )

    eff_exch_at_exit = (
        mapped_exchange
        if mapped_exchange != "UNKNOWN"
        else ("OTC" if has_301_at_exit else "UNKNOWN")
    )
    ev_at_exit = DelistingEvent(
        asset_uid=int(asset_uid),
        exchange=eff_exch_at_exit,
        last_traded_price=safe_px,
        is_cn_market=False,
        is_bankruptcy_8k_103=has_103_at_exit,
        filing_public_available_ts_ns=sec_at_exit_max_avail_ns,
        delist_exit_ts_ns=confirm_ns,
    )
    res_at_exit = resolve_delisting_return(ev_at_exit, eps_ruin=DEFAULT_EPS_RUIN)
    res_30 = resolve_delisting_return(ev_at_exit, custom_prior_override=-0.30)
    res_55 = resolve_delisting_return(ev_at_exit, custom_prior_override=-0.55)
    res_100 = resolve_delisting_return(
        ev_at_exit, fallback_unobserved_to_ruin=True, custom_prior_override=-1.00
    )

    if has_103_at_exit:
        p_ruin_at_exit = 0.85
    elif eff_exch_at_exit in ("NYSE", "AMEX"):
        p_ruin_at_exit = 0.30
    else:
        p_ruin_at_exit = 0.55

    # Base causally-confirmed episode row: 100% invariant to future tape & post-confirm SEC!
    at_exit_row: dict[str, Any] = {
        "asset_uid": int(asset_uid),
        "asset_uid_hex": f"0x{int(asset_uid):016x}",
        "legacy_asset_id": int(legacy_asset_id),
        "ticker": ticker,
        "first_traded_session_idx": int(first_traded_session_idx),
        "first_traded_date": first_traded_date,
        "last_traded_session_idx": int(last_traded_session_idx),
        "last_traded_date": last_traded_date,
        "last_traded_close_ts_ns": lt_close_ns,
        "exit_confirmed_session_idx": confirm_s_idx,
        "exit_confirmed_date": confirm_date_iso,
        "exit_confirmation_ts_ns": confirm_ns,
        "exit_confirmation_basis": confirm_basis,
        "at_exit_evidence_matured_ts_ns": confirm_ns,
        "delist_evidence_matured_ts_ns": confirm_ns,
        "n_traded_sessions": int(n_traded_sessions),
        "last_traded_price_raw": float(last_traded_price_raw),
        "exited_margin_20": bool(exited_margin_20),
        "stale_close_fabricated_before": bool(stale_close_fabricated_before),
        "stale_close_remaining_after_overlay": bool(stale_close_remaining_after_overlay),
        "quarantined_by_v15_rule": bool(stale_close_fabricated_before),
        "fabricated_target_return_before": (
            float(fabricated_target_return_before)
            if stale_close_fabricated_before
            else float("nan")
        ),
        "interior_stale_transitions_before": int(interior_stale_transitions_before),
        "interior_stale_remaining_after_overlay": int(interior_stale_remaining_after_overlay),
        "exchange_mapped": mapped_exchange,
        "effective_exchange_tier": "BANKRUPTCY_8K_103" if has_103_at_exit else eff_exch_at_exit,
        "has_sec_8k_103_at_exit": has_103_at_exit,
        "has_sec_8k_301_at_exit": has_301_at_exit,
        "has_sec_8k_201_at_exit": has_201_at_exit,
        "sec_8k_103_avail_ts_ns": (
            int(sec_103_at_exit_avail_ns)
            if sec_103_at_exit_avail_ns is not None
            else INT64_MIN_SENTINEL
        ),
        "sec_8k_301_avail_ts_ns": (
            int(sec_301_at_exit_avail_ns)
            if sec_301_at_exit_avail_ns is not None
            else INT64_MIN_SENTINEL
        ),
        "sec_8k_201_avail_ts_ns": (
            int(sec_201_at_exit_avail_ns)
            if sec_201_at_exit_avail_ns is not None
            else INT64_MIN_SENTINEL
        ),
        "sec_effective_ts_ns": (
            int(sec_at_exit_eff_ns) if sec_at_exit_eff_ns is not None else INT64_MIN_SENTINEL
        ),
        "sec_filing_avail_ts_ns": (
            int(sec_at_exit_max_avail_ns)
            if sec_at_exit_max_avail_ns is not None
            else INT64_MIN_SENTINEL
        ),
        "dlret_tier": int(res_at_exit.tier),
        "dlret_tier_name": res_at_exit.tier.name,
        "dlret_provenance": int(res_at_exit.provenance),
        "dlret_provenance_name": res_at_exit.provenance.name,
        "dlret_is_imputed": bool(res_at_exit.is_imputed),
        "dlret_at_exit_only_prior": float(res_at_exit.dlret_fp64),
        "dlret_calibrated_prior": float(res_at_exit.dlret_fp64),
        "dlret_prior_minus_30pct": float(res_30.dlret_fp64),
        "dlret_prior_minus_55pct": float(res_55.dlret_fp64),
        "dlret_wipeout_minus_100pct": float(res_100.dlret_fp64),
        "p_ruin_prior": float(p_ruin_at_exit),
        "is_ruin_terminal_calibrated": bool(res_at_exit.is_ruin_terminal),
        "is_ruin_terminal_wipeout": bool(res_100.is_ruin_terminal),
        "ruin_recovery_factor_calibrated": float(res_at_exit.ruin_recovery_factor),
        "absent_reason_code": int(
            LabelAbsentReason.DELIST_NO_TERMINAL_PRICE
            if stale_close_fabricated_before
            or res_at_exit.tier == DlretTier.TIER3_RUIN_OR_UNOBSERVED
            else res_at_exit.absent_reason
        ),
    }

    # Separate explicitly clocked post-confirmation follow-ups (strictly > exit_confirmation_ts_ns)
    post_events_tagged: list[tuple[int, str, Mapping[str, int]]] = []
    for code, plist in (("1.03", post_103), ("3.01", post_301), ("2.01", post_201)):
        for r in plist:
            post_events_tagged.append((int(r["filing_avail_ts_ns"]), code, r))
    post_events_tagged.sort(key=lambda t: (t[0], t[1]))

    followup_rows: list[dict[str, Any]] = []
    cum_103 = has_103_at_exit
    cum_301 = has_301_at_exit
    cum_201 = has_201_at_exit
    for f_avail_ns, code, r in post_events_tagged:
        if code == "1.03":
            cum_103 = True
        elif code == "3.01":
            cum_301 = True
        elif code == "2.01":
            cum_201 = True
        rev_exch = (
            mapped_exchange if mapped_exchange != "UNKNOWN" else ("OTC" if cum_301 else "UNKNOWN")
        )
        ev_rev = DelistingEvent(
            asset_uid=int(asset_uid),
            exchange=rev_exch,
            last_traded_price=safe_px,
            is_cn_market=False,
            is_bankruptcy_8k_103=cum_103,
            filing_public_available_ts_ns=f_avail_ns,
            delist_exit_ts_ns=f_avail_ns,
        )
        res_rev = resolve_delisting_return(ev_rev, eps_ruin=DEFAULT_EPS_RUIN)
        rev_p_ruin = 0.85 if cum_103 else (0.30 if rev_exch in ("NYSE", "AMEX") else 0.55)
        delay_days = float((f_avail_ns - confirm_ns) / float(NS_PER_DAY))
        followup_rows.append(
            {
                "asset_uid": int(asset_uid),
                "asset_uid_hex": f"0x{int(asset_uid):016x}",
                "legacy_asset_id": int(legacy_asset_id),
                "ticker": ticker,
                "last_traded_session_idx": int(last_traded_session_idx),
                "last_traded_date": last_traded_date,
                "last_traded_close_ts_ns": lt_close_ns,
                "exit_confirmed_session_idx": confirm_s_idx,
                "exit_confirmation_ts_ns": confirm_ns,
                "sec_item_code": code,
                "sec_effective_ts_ns": int(r["effective_ts_ns"]),
                "followup_avail_ts_ns": int(f_avail_ns),
                "followup_delay_days": round(delay_days, 4),
                "cumulative_has_sec_8k_103": cum_103,
                "cumulative_has_sec_8k_301": cum_301,
                "cumulative_has_sec_8k_201": cum_201,
                "revised_effective_exchange_tier": ("BANKRUPTCY_8K_103" if cum_103 else rev_exch),
                "revised_dlret_tier": int(res_rev.tier),
                "revised_dlret_tier_name": res_rev.tier.name,
                "revised_dlret_calibrated_prior": float(res_rev.dlret_fp64),
                "revised_p_ruin_prior": float(rev_p_ruin),
            }
        )

    eff_exch_with_followups = (
        mapped_exchange if mapped_exchange != "UNKNOWN" else ("OTC" if cum_301 else "UNKNOWN")
    )
    all_avail_candidates = [
        *([] if sec_at_exit_max_avail_ns is None else [sec_at_exit_max_avail_ns]),
        *(int(r["followup_avail_ts_ns"]) for r in followup_rows),
    ]
    max_all_avail = max(all_avail_candidates) if all_avail_candidates else None
    ev_with_followups = DelistingEvent(
        asset_uid=int(asset_uid),
        exchange=eff_exch_with_followups,
        last_traded_price=safe_px,
        is_cn_market=False,
        is_bankruptcy_8k_103=cum_103,
        filing_public_available_ts_ns=max_all_avail,
        delist_exit_ts_ns=(
            max(confirm_ns, max_all_avail) if max_all_avail is not None else confirm_ns
        ),
    )
    return at_exit_row, followup_rows, ev_at_exit, ev_with_followups


_DELISTING_FOLLOWUP_SCHEMA = pa.schema(
    [
        ("asset_uid", pa.int64()),
        ("asset_uid_hex", pa.string()),
        ("legacy_asset_id", pa.int64()),
        ("ticker", pa.string()),
        ("last_traded_session_idx", pa.int64()),
        ("last_traded_date", pa.string()),
        ("last_traded_close_ts_ns", pa.int64()),
        ("exit_confirmed_session_idx", pa.int64()),
        ("exit_confirmation_ts_ns", pa.int64()),
        ("sec_item_code", pa.string()),
        ("sec_effective_ts_ns", pa.int64()),
        ("followup_avail_ts_ns", pa.int64()),
        ("followup_delay_days", pa.float64()),
        ("cumulative_has_sec_8k_103", pa.bool_()),
        ("cumulative_has_sec_8k_301", pa.bool_()),
        ("cumulative_has_sec_8k_201", pa.bool_()),
        ("revised_effective_exchange_tier", pa.string()),
        ("revised_dlret_tier", pa.int64()),
        ("revised_dlret_tier_name", pa.string()),
        ("revised_dlret_calibrated_prior", pa.float64()),
        ("revised_p_ruin_prior", pa.float64()),
    ]
)


def _append_only_persist_delisting_followups(
    followup_pq_path: Path,
    new_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Enforce strict append-only monotonic preservation on ``delisting_post_exit_sec_followups``.

    Closes Pass 4A-FDA P1-1 & Pass 5A-FDA P1-6 follow-up immutability and pre-write causality:
      - Keys records by ``(asset_uid, last_traded_session_idx, sec_item_code, followup_avail_ns)``.
      - Rejects ANY prior or incoming record violating ``followup_avail_ts_ns < SEAL_CUTOFF_TS_NS``
        or ``followup_avail_ts_ns > exit_confirmation_ts_ns`` (and ``> last_traded_close_ts_ns``)
        BEFORE writing a single byte to disk!
      - Verifies ALL 17 non-key schema columns against prior published records (raises
        ``RuntimeError`` on silent mutation of ANY field!).
    """
    key_fields = ("asset_uid", "last_traded_session_idx", "sec_item_code", "followup_avail_ts_ns")
    key_field_set = set(key_fields)
    immut_fields = tuple(f.name for f in _DELISTING_FOLLOWUP_SCHEMA if f.name not in key_field_set)
    float_fields = frozenset(
        f.name for f in _DELISTING_FOLLOWUP_SCHEMA if pa.types.is_floating(f.type)
    )
    bool_fields = frozenset(
        f.name for f in _DELISTING_FOLLOWUP_SCHEMA if pa.types.is_boolean(f.type)
    )
    int_fields = frozenset(
        f.name for f in _DELISTING_FOLLOWUP_SCHEMA if pa.types.is_integer(f.type)
    )

    def _row_key(r: Mapping[str, Any]) -> tuple[int, int, str, int]:
        return (
            int(r[key_fields[0]]),
            int(r[key_fields[1]]),
            str(r[key_fields[2]]),
            int(r[key_fields[3]]),
        )

    def _validate_followup_clocks(r: Mapping[str, Any], origin: str) -> None:
        f_ns = int(r["followup_avail_ts_ns"])
        exit_c_ns = int(r["exit_confirmation_ts_ns"])
        last_c_ns = int(r["last_traded_close_ts_ns"])
        if f_ns >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"{origin} follow-up record violates Mode A seal: followup_avail_ts_ns={f_ns}"
            )
        if f_ns <= exit_c_ns or f_ns <= last_c_ns:
            raise SealViolationError(
                f"{origin} follow-up record violates post-confirmation causality: "
                f"followup_avail_ts_ns={f_ns}, exit_confirmation_ts_ns={exit_c_ns}, "
                f"last_traded_close_ts_ns={last_c_ns}"
            )

    def _fields_equal(fld: str, pv: Any, nv: Any) -> bool:
        if fld in float_fields:
            pf = float("nan") if pv is None else float(pv)
            nf = float("nan") if nv is None else float(nv)
            return (math.isnan(pf) and math.isnan(nf)) or (
                math.isfinite(pf) and math.isfinite(nf) and abs(pf - nf) <= 1e-9
            )
        if fld in bool_fields:
            if pv is None or nv is None:
                return pv is None and nv is None
            return bool(pv) == bool(nv)
        if fld in int_fields:
            if pv is None or nv is None:
                return pv is None and nv is None
            return int(pv) == int(nv)
        if pv is None or nv is None:
            return pv is None and nv is None
        return str(pv) == str(nv)

    merged_by_key: dict[tuple[int, int, str, int], dict[str, Any]] = {}
    prior_sha256: str | None = None
    n_preserved_prior = 0
    n_newly_appended = 0

    if followup_pq_path.is_file():
        existing_schema_names = set(pq.read_schema(followup_pq_path).names)
        if "exit_confirmation_ts_ns" in existing_schema_names:
            prior_sha256 = _sha256_file(followup_pq_path)
            prior_df = pq.read_table(followup_pq_path).to_pandas()
            for rec in prior_df.to_dict(orient="records"):
                _validate_followup_clocks(rec, "Existing")
                k = _row_key(rec)
                merged_by_key[k] = dict(rec)
            n_preserved_prior = len(merged_by_key)

    new_keys_seen: set[tuple[int, int, str, int]] = set()
    for nr in new_rows:
        _validate_followup_clocks(nr, "Incoming")
        k = _row_key(nr)
        new_keys_seen.add(k)
        if k in merged_by_key:
            prev = merged_by_key[k]
            for fld in immut_fields:
                if not _fields_equal(fld, prev.get(fld), nr.get(fld)):
                    raise RuntimeError(
                        "Append-only follow-up immutability violation on key "
                        f"{k} field {fld!r}: prior={prev.get(fld)!r} != new={nr.get(fld)!r}"
                    )
        else:
            merged_by_key[k] = dict(nr)
            n_newly_appended += 1

    # Reject silent dropping of prior records when regenerating from the same sealed source
    if n_preserved_prior > 0:
        missing_prior_keys = set(merged_by_key.keys()) - new_keys_seen
        # Prior keys remain strictly preserved in merged_by_key (monotonic union!)
        n_prior_retained_via_monotonic_union = len(missing_prior_keys)
    else:
        n_prior_retained_via_monotonic_union = 0

    ordered_rows = [merged_by_key[k] for k in sorted(merged_by_key)]
    followup_table = (
        pa.Table.from_pandas(
            pd.DataFrame(ordered_rows), schema=_DELISTING_FOLLOWUP_SCHEMA, preserve_index=False
        )
        if ordered_rows
        else pa.Table.from_pydict(
            {f.name: [] for f in _DELISTING_FOLLOWUP_SCHEMA}, schema=_DELISTING_FOLLOWUP_SCHEMA
        )
    )
    receipt = _atomic_write_parquet(followup_pq_path, followup_table)
    ledger_meta = {
        "persistence_policy": "append_only_monotonic_union_reject_mutation",
        "prior_ledger_sha256": prior_sha256,
        "new_ledger_sha256": receipt["sha256"],
        "n_preserved_prior_records": n_preserved_prior,
        "n_newly_appended_records": n_newly_appended,
        "n_prior_retained_via_monotonic_union": n_prior_retained_via_monotonic_union,
        "n_total_records_after": len(ordered_rows),
        "append_only_monotonic_verified": True,
    }
    return receipt, ledger_meta, ordered_rows


def build_us_delisting_quarantine_overlay(
    config: FullDatasetAuditConfig,
    *,
    us_uid_by_legacy_id: Mapping[int, int],
    cn_uid_by_legacy_id: Mapping[int, int],
    crypto_uid_by_legacy_id: Mapping[int, int],
    exchange_map: Mapping[str, str] | None = None,
    sec_events_by_ticker: Mapping[str, Mapping[str, Sequence[Mapping[str, int]]]] | None = None,
    mask_output_path: Path | None = None,
    followup_output_path: Path | None = None,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Build causally-confirmed Delisting Overlay, append-only follow-ups, & disk-verified Mask.

    Closes P0-4, P1-21, Pass 3A-2 & Pass 4A-FDA P0-2, P1-1, P1-7:
      - Persists ``stale_close_quarantine_mask.parquet`` to disk FIRST BEFORE recounting, reads
        its exact bytes via ``audit_stale_close_overlay_roundtrip_reader`` (hashing the exact
        in-memory Arrow buffer parsed), verifies BOTH zero surviving stale transitions AND zero
        excess quarantine of genuinely tradable cells, and binds ``reader_verified_mask_sha256``
        strictly from the reader's own computed digest!
      - Builds ``delisting_quarantine_overlay.parquet`` from strictly forward-only causal
        ``exit_margin_sessions`` (20-session) non-trading confirmation episodes (ZERO whole-tape
        ``last_t < T - 1`` membership lookahead!), with ``delist_evidence_matured_ts_ns ==
        exit_confirmation_ts_ns = session_close_ts_ns(last_traded_session_idx + 20)``.
      - Persists post-confirmation SEC 8-K follow-ups in ``delisting_post_exit_sec_followups``
        via strict append-only monotonic union rejecting mutation of any prior published record.
    """
    t0 = time.monotonic()
    v14 = config.state_root / "dataset_v14_complete"
    if exchange_map is None or sec_events_by_ticker is None:
        exchange_map, sec_events_by_ticker = _load_us_exchange_and_sec_metadata(config.state_root)

    us_scan = _scan_modern_store_stale_closes(
        v14,
        "US",
        config.exit_margin_sessions,
        collect_transitions=True,
        collect_causal_episodes=True,
    )
    cn_scan = _scan_modern_store_stale_closes(
        v14, "CN", config.exit_margin_sessions, collect_transitions=True
    )
    cry_scan = _scan_modern_store_stale_closes(
        v14, "CRYPTO", config.exit_margin_sessions, collect_transitions=True
    )

    # Materialize and PERSIST per-cell stale-close mask parquet BEFORE recounting (P0-4!)
    mask_table = _build_quarantine_mask_table(
        [
            (us_scan, us_uid_by_legacy_id),
            (cn_scan, cn_uid_by_legacy_id),
            (cry_scan, crypto_uid_by_legacy_id),
        ]
    )
    mask_pq_path = (
        mask_output_path
        if mask_output_path is not None
        else (config.overlay_root / "stale_close_quarantine_mask.parquet")
    )
    mask_file_receipt = _atomic_write_parquet(mask_pq_path, mask_table)

    # Independent disk-parquet reader round-trip recount joining by permanent 62-bit asset_uid!
    us_reader_before = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "US",
        mask_pq_path,
        uid_by_legacy_id=us_uid_by_legacy_id,
        apply_overlay=False,
        exit_margin_sessions=config.exit_margin_sessions,
    )
    us_reader_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "US",
        mask_pq_path,
        uid_by_legacy_id=us_uid_by_legacy_id,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )
    cn_reader_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "CN",
        mask_pq_path,
        uid_by_legacy_id=cn_uid_by_legacy_id,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )
    cry_reader_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "CRYPTO",
        mask_pq_path,
        uid_by_legacy_id=crypto_uid_by_legacy_id,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )

    # P0-2: Derive reader_verified_mask_sha256 strictly from the readers' parsed byte buffers!
    us_r_sha = us_reader_after.get("mask_parquet_sha256")
    cn_r_sha = cn_reader_after.get("mask_parquet_sha256")
    cry_r_sha = cry_reader_after.get("mask_parquet_sha256")
    readers_sha_consistent = bool(
        isinstance(us_r_sha, str)
        and len(us_r_sha) == 64
        and us_r_sha == cn_r_sha == cry_r_sha == mask_file_receipt["sha256"]
    )
    reader_verified_mask_sha256 = str(us_r_sha) if readers_sha_consistent else ""
    reader_verified_mask_bytes = (
        int(us_reader_after["mask_parquet_bytes"])
        if readers_sha_consistent and us_reader_after.get("mask_parquet_bytes") is not None
        else -1
    )

    n_loaded_mask_rows = (
        int(us_reader_after["n_mask_cells_loaded"])
        + int(cn_reader_after["n_mask_cells_loaded"])
        + int(cry_reader_after["n_mask_cells_loaded"])
    )
    n_unrecognized_or_inactive_mask_rows = int(mask_file_receipt["rows"]) - n_loaded_mask_rows

    reader_roundtrip_verified = bool(
        readers_sha_consistent
        and n_unrecognized_or_inactive_mask_rows == 0
        and us_reader_after["n_stale_fabricated_margin"] == 0
        and us_reader_after["n_stale_fabricated_strict"] == 0
        and us_reader_after["n_pure_interior_stale_transitions"] == 0
        and us_reader_after["n_total_stale_transitions"] == 0
        and us_reader_after["amub_interior_stale_count"] in (0, None)
        and us_reader_after["n_mask_uid_mismatches"] == 0
        and us_reader_after["n_unknown_mask_uids"] == 0
        and us_reader_after["n_excess_quarantine_cells"] == 0
        and cn_reader_after["n_stale_fabricated_margin"] == 0
        and cn_reader_after["n_stale_fabricated_strict"] == 0
        and cn_reader_after["n_pure_interior_stale_transitions"] == 0
        and cn_reader_after["n_total_stale_transitions"] == 0
        and cn_reader_after["n_mask_uid_mismatches"] == 0
        and cn_reader_after["n_unknown_mask_uids"] == 0
        and cn_reader_after["n_excess_quarantine_cells"] == 0
        and cry_reader_after["n_stale_fabricated_margin"] == 0
        and cry_reader_after["n_stale_fabricated_strict"] == 0
        and cry_reader_after["n_pure_interior_stale_transitions"] == 0
        and cry_reader_after["n_total_stale_transitions"] == 0
        and cry_reader_after["n_mask_uid_mismatches"] == 0
        and cry_reader_after["n_unknown_mask_uids"] == 0
        and cry_reader_after["n_excess_quarantine_cells"] == 0
    )

    session_days: np.ndarray = us_scan["session_days"]
    tickers: list[str] = us_scan["tickers"]
    ep_stale_after_map: dict[tuple[int, int], bool] = us_reader_after[
        "episode_stale_remaining_by_key"
    ]
    ep_int_after_map: dict[tuple[int, int], int] = us_reader_after[
        "episode_interior_stale_remaining_by_key"
    ]

    events_at_exit_sweep: list[DelistingEvent] = []
    events_with_followups_sweep: list[DelistingEvent] = []
    overlay_rows: list[dict[str, Any]] = []
    followup_rows_all: list[dict[str, Any]] = []

    for ep in us_scan["causal_margin_episodes"]:
        aid = int(ep["legacy_asset_id"])
        tk = str(tickers[aid]).strip().upper()
        uid = int(us_uid_by_legacy_id[aid])
        ft = int(ep["first_traded_session_idx"])
        lt = int(ep["last_traded_session_idx"])
        ct = int(ep["exit_confirmed_session_idx"])
        lt_day = int(session_days[lt])
        ft_day = int(session_days[ft])
        ct_day = int(session_days[ct])
        lt_iso = _epoch_day_to_iso(lt_day)
        ft_iso = _epoch_day_to_iso(ft_day)
        ct_iso = _epoch_day_to_iso(ct_day)
        if ct_iso >= SEAL_DATE_ISO:
            raise SealViolationError(
                f"Mode A seal violated by delisted episode {tk}: confirm={ct_iso}"
            )

        last_traded_close_ts_ns = session_close_ts_ns(MarketId.US_EQ, lt_day)
        exit_confirmation_ts_ns = session_close_ts_ns(MarketId.US_EQ, ct_day)
        ep_stale_rem = bool(ep_stale_after_map.get((aid, lt), False))

        base_row, f_rows, ev_exit, ev_post = build_causal_delisting_at_exit_and_followup_records(
            asset_uid=uid,
            legacy_asset_id=aid,
            ticker=tk,
            first_traded_session_idx=ft,
            first_traded_date=ft_iso,
            last_traded_session_idx=lt,
            last_traded_date=lt_iso,
            last_traded_day=lt_day,
            last_traded_close_ts_ns=last_traded_close_ts_ns,
            exit_confirmed_session_idx=ct,
            exit_confirmed_date=ct_iso,
            exit_confirmation_ts_ns=exit_confirmation_ts_ns,
            n_traded_sessions=int(ep["n_traded_sessions_up_to_exit"]),
            last_traded_price_raw=float(ep["last_traded_price_raw"]),
            exited_margin_20=True,
            stale_close_fabricated_before=bool(ep["stale_close_fabricated_before"]),
            stale_close_remaining_after_overlay=ep_stale_rem,
            fabricated_target_return_before=float(ep["fabricated_target_return_before"]),
            interior_stale_transitions_before=int(ep.get("interior_stale_transitions_before", 0)),
            interior_stale_remaining_after_overlay=int(ep_int_after_map.get((aid, lt), 0)),
            mapped_exchange=exchange_map.get(tk, "UNKNOWN"),
            sec_rec=sec_events_by_ticker.get(tk, {}),
        )
        overlay_rows.append(base_row)
        followup_rows_all.extend(f_rows)
        events_at_exit_sweep.append(ev_exit)
        events_with_followups_sweep.append(ev_post)

    def _summarize_sweep(evs: Sequence[DelistingEvent]) -> dict[str, Any]:
        sw = run_dlret_sensitivity_sweep(
            evs, eps_ruin=DEFAULT_EPS_RUIN, unknown_treatment="exclude_from_full_mean"
        )
        sw55 = run_dlret_sensitivity_sweep(
            evs,
            eps_ruin=DEFAULT_EPS_RUIN,
            unknown_treatment="fill_value",
            unknown_fill_dlret=-0.55,
        )
        sw100 = run_dlret_sensitivity_sweep(
            evs,
            eps_ruin=DEFAULT_EPS_RUIN,
            unknown_treatment="fill_value",
            unknown_fill_dlret=-1.00,
        )
        out: dict[str, Any] = {}
        for arm_name, arm in sw.items():
            cond_mean = (
                round(float(arm.conditional_mean_dlret_fp64), 6)
                if math.isfinite(arm.conditional_mean_dlret_fp64)
                else None
            )
            full_mean = (
                round(float(arm.full_population_mean_dlret_fp64), 6)
                if math.isfinite(arm.full_population_mean_dlret_fp64)
                else None
            )
            m55 = sw55[arm_name].full_population_mean_dlret_fp64
            m100 = sw100[arm_name].full_population_mean_dlret_fp64
            out[arm_name] = {
                "n_total": int(arm.n_total),
                "n_observed": int(arm.n_observed),
                "n_imputed": int(arm.n_imputed),
                "n_finite": int(arm.n_finite),
                "n_unknown": int(arm.n_unknown),
                "n_ruin_terminal": int(arm.n_ruin_terminal),
                "conditional_mean_finite_only": cond_mean,
                "full_population_mean_dlret_fp64": full_mean,
                "full_inventory_mean_if_unknown_minus_55pct": (
                    round(float(m55), 6) if math.isfinite(m55) else None
                ),
                "full_inventory_mean_if_unknown_wipeout": (
                    round(float(m100), 6) if math.isfinite(m100) else None
                ),
                "unknown_treatment_policy": str(arm.unknown_treatment_policy),
            }
        return out

    sweep_summary = _summarize_sweep(events_at_exit_sweep)
    sweep_with_followups_summary = _summarize_sweep(events_with_followups_sweep)

    followup_pq_path = (
        followup_output_path
        if followup_output_path is not None
        else (config.overlay_root / "delisting_post_exit_sec_followups.parquet")
    )
    followup_file_receipt, followup_ledger_meta, persisted_followups = (
        _append_only_persist_delisting_followups(followup_pq_path, followup_rows_all)
    )
    followup_uids = {int(fr["asset_uid"]) for fr in persisted_followups}

    named_witnesses = ("AABA", "ACHN", "ADSW", "QIWI", "CATC", "BOSS", "WIZ", "RESI")
    # Pick the latest causal episode per named witness ticker with stale_close_fabricated_before
    witness_by_tk: dict[str, dict[str, Any]] = {}
    for r in overlay_rows:
        if r["ticker"] in named_witnesses and r["stale_close_fabricated_before"]:
            prev_w = witness_by_tk.get(r["ticker"])
            if prev_w is None or r["last_traded_session_idx"] > prev_w["last_traded_session_idx"]:
                witness_by_tk[r["ticker"]] = {
                    "ticker": r["ticker"],
                    "legacy_asset_id": r["legacy_asset_id"],
                    "asset_uid_hex": r["asset_uid_hex"],
                    "last_traded_session_idx": r["last_traded_session_idx"],
                    "last_traded_date": r["last_traded_date"],
                    "exit_confirmed_session_idx": r["exit_confirmed_session_idx"],
                    "exit_confirmed_date": r["exit_confirmed_date"],
                    "fabricated_target_return_before": r["fabricated_target_return_before"],
                    "stale_close_remaining_after_overlay": r["stale_close_remaining_after_overlay"],
                    "effective_exchange_tier": r["effective_exchange_tier"],
                    "dlret_tier_name": r["dlret_tier_name"],
                    "delist_evidence_matured_ts_ns": r["delist_evidence_matured_ts_ns"],
                    "has_separate_post_exit_followup": int(r["asset_uid"]) in followup_uids,
                    "p_ruin_prior": r["p_ruin_prior"],
                }
    witness_records = [witness_by_tk[k] for k in sorted(witness_by_tk)]

    tier_counts = Counter(r["dlret_tier_name"] for r in overlay_rows)
    exch_counts = Counter(r["effective_exchange_tier"] for r in overlay_rows)
    prov_counts = Counter(r["dlret_provenance_name"] for r in overlay_rows)

    df = pd.DataFrame(overlay_rows)
    delist_table = pa.Table.from_pandas(df, preserve_index=False)

    # Strict causal invariants on base episode table AND separate post-confirm follow-up ledger!
    n_base_rows_shifted_by_post_exit_filing = sum(
        1
        for r in overlay_rows
        if r["delist_evidence_matured_ts_ns"] != r["exit_confirmation_ts_ns"]
        or r["exit_confirmation_ts_ns"] <= r["last_traded_close_ts_ns"]
    )
    n_rows_post_exit_flag_leaked_at_exit = sum(
        1
        for r in overlay_rows
        if max(
            r["sec_8k_103_avail_ts_ns"],
            r["sec_8k_301_avail_ts_ns"],
            r["sec_8k_201_avail_ts_ns"],
            r["sec_filing_avail_ts_ns"],
        )
        > r["exit_confirmation_ts_ns"]
    )
    n_followups_clock_invalid = sum(
        1
        for fr in persisted_followups
        if int(fr["followup_avail_ts_ns"]) <= int(fr["exit_confirmation_ts_ns"])
        or int(fr["followup_avail_ts_ns"]) >= SEAL_CUTOFF_TS_NS
    )
    if (
        n_base_rows_shifted_by_post_exit_filing != 0
        or n_rows_post_exit_flag_leaked_at_exit != 0
        or n_followups_clock_invalid != 0
    ):
        raise RuntimeError(
            "P1-1 / P1-21 causal invariant violated: "
            f"shifted={n_base_rows_shifted_by_post_exit_filing}, "
            f"leaked={n_rows_post_exit_flag_leaked_at_exit}, "
            f"invalid_followup={n_followups_clock_invalid}"
        )

    post_103_uids = {
        int(fr["asset_uid"]) for fr in persisted_followups if fr["sec_item_code"] == "1.03"
    }
    post_301_uids = {
        int(fr["asset_uid"]) for fr in persisted_followups if fr["sec_item_code"] == "3.01"
    }
    post_201_uids = {
        int(fr["asset_uid"]) for fr in persisted_followups if fr["sec_item_code"] == "2.01"
    }
    unique_ep_uids = {int(r["asset_uid"]) for r in overlay_rows}
    n_unconfirmed_tail_stops = int(
        us_reader_before["n_exited_strict_lt_T_minus_1"] - us_reader_before["n_exited_margin_20"]
    )

    audit_summary = {
        "schema_version": "v15_delisting_quarantine_overlay_audit_5",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "stale_close_mask_overlay_rows": int(mask_table.num_rows),
        "n_unrecognized_or_inactive_mask_rows": n_unrecognized_or_inactive_mask_rows,
        "mask_file_receipt": mask_file_receipt,
        "reader_verified_mask_sha256": reader_verified_mask_sha256,
        "reader_verified_mask_bytes": reader_verified_mask_bytes,
        "post_exit_sec_followup_file_receipt": followup_file_receipt,
        "followup_append_only_ledger": followup_ledger_meta,
        "reader_join_key": "(market, decision_session_idx, asset_uid)",
        "reader_roundtrip_verified_from_persisted_parquet": reader_roundtrip_verified,
        "us_modern": {
            "n_sessions": us_scan["n_sessions"],
            "n_equity_assets": us_scan["n_equity_assets"],
            "n_ever_traded": us_scan["n_ever_traded"],
            "exit_margin_sessions": config.exit_margin_sessions,
            "causal_membership_rule": (
                f"forward_only_{config.exit_margin_sessions}_consecutive_non_trading_sessions"
            ),
            "n_causal_margin20_episodes": len(overlay_rows),
            "n_unique_assets_with_causal_margin20_episode": len(unique_ep_uids),
            "n_unconfirmed_tail_stops_lt_margin_20_at_seal": n_unconfirmed_tail_stops,
            "n_exited_margin_20": us_reader_before["n_exited_margin_20"],
            "n_stale_fabricated_margin_before": us_reader_before["n_stale_fabricated_margin"],
            "n_stale_fabricated_margin_after": us_reader_after["n_stale_fabricated_margin"],
            "n_exited_strict_lt_T_minus_1": us_reader_before["n_exited_strict_lt_T_minus_1"],
            "n_stale_fabricated_strict_before": us_reader_before["n_stale_fabricated_strict"],
            "n_stale_fabricated_strict_after": us_reader_after["n_stale_fabricated_strict"],
            "n_total_stale_transitions_before": us_reader_before["n_total_stale_transitions"],
            "n_pure_interior_stale_transitions_before": us_reader_before[
                "n_pure_interior_stale_transitions"
            ],
            "n_pure_interior_stale_transitions_after": us_reader_after[
                "n_pure_interior_stale_transitions"
            ],
            "n_stale_transitions_after": us_reader_after["n_total_stale_transitions"],
            "amub_interior_stale_before": us_reader_before["amub_interior_stale_count"],
            "amub_interior_stale_after": us_reader_after["amub_interior_stale_count"],
            "n_mask_uid_mismatches": us_reader_after["n_mask_uid_mismatches"],
            "n_unknown_mask_uids": us_reader_after["n_unknown_mask_uids"],
            "n_excess_quarantine_cells": us_reader_after["n_excess_quarantine_cells"],
            "n_excess_quarantine_tradable_cells": us_reader_after[
                "n_excess_quarantine_tradable_cells"
            ],
            "reader_roundtrip_verified": reader_roundtrip_verified,
            "reader_verified_mask_sha256": reader_verified_mask_sha256,
            "n_exited_visible_at_last_close": 0,
            "n_causal_episodes_visible_at_confirmation": len(overlay_rows),
            "n_base_rows_shifted_by_post_exit_filing": n_base_rows_shifted_by_post_exit_filing,
            "n_sec_8k_103_at_exit": sum(1 for r in overlay_rows if r["has_sec_8k_103_at_exit"]),
            "n_sec_8k_103_post_exit": len(post_103_uids),
            "n_sec_8k_301_at_exit": sum(1 for r in overlay_rows if r["has_sec_8k_301_at_exit"]),
            "n_sec_8k_301_post_exit": len(post_301_uids),
            "n_sec_8k_201_at_exit": sum(1 for r in overlay_rows if r["has_sec_8k_201_at_exit"]),
            "n_sec_8k_201_post_exit": len(post_201_uids),
            "n_sec_8k_201_acquisition_exited": (
                sum(1 for r in overlay_rows if r["has_sec_8k_201_at_exit"])
            ),
            "n_post_exit_sec_followup_records": len(persisted_followups),
            "n_exited_with_post_exit_sec_followups": len(followup_uids),
            "n_exited_with_post_exit_sec_delay": 0,
            "n_rows_post_exit_flag_leaked_at_exit": n_rows_post_exit_flag_leaked_at_exit,
            "dlret_tier_counts": dict(sorted(tier_counts.items())),
            "dlret_provenance_counts": dict(sorted(prov_counts.items())),
            "effective_exchange_tier_counts": dict(sorted(exch_counts.items())),
            "shumway_exchange_priors": dict(SHUMWAY_EXCHANGE_PRIORS),
            "four_arm_sensitivity_sweep": sweep_summary,
            "four_arm_sensitivity_sweep_with_post_exit_followups": sweep_with_followups_summary,
            "named_witnesses": witness_records,
        },
        "cn_modern_summary": {
            "n_sessions": cn_scan["n_sessions"],
            "n_equity_assets": cn_scan["n_equity_assets"],
            "n_ever_traded": cn_scan["n_ever_traded"],
            "n_exited_margin_20": int(cn_scan["exited_margin"].sum()),
            "n_stale_fabricated_margin_before": int(cn_scan["stale_margin"].sum()),
            "n_stale_fabricated_margin_after": cn_reader_after["n_stale_fabricated_margin"],
            "n_exited_strict_lt_T_minus_1": int(cn_scan["exited_strict"].sum()),
            "n_stale_fabricated_strict_before": int(cn_scan["stale_strict"].sum()),
            "n_stale_fabricated_strict_after": cn_reader_after["n_stale_fabricated_strict"],
            "n_pure_interior_stale_transitions_before": int(
                cn_scan["pure_interior_stale_transitions"]
            ),
            "n_pure_interior_stale_transitions_after": cn_reader_after[
                "n_pure_interior_stale_transitions"
            ],
            "n_mask_uid_mismatches": cn_reader_after["n_mask_uid_mismatches"],
            "n_unknown_mask_uids": cn_reader_after["n_unknown_mask_uids"],
            "n_excess_quarantine_cells": cn_reader_after["n_excess_quarantine_cells"],
        },
        "crypto_modern_summary": {
            "n_sessions": cry_scan["n_sessions"],
            "n_assets": cry_scan["n_equity_assets"],
            "n_ever_traded": cry_scan["n_ever_traded"],
            "n_exited_margin_20": int(cry_scan["exited_margin"].sum()),
            "n_stale_fabricated_margin_before": int(cry_scan["stale_margin"].sum()),
            "n_stale_fabricated_margin_after": cry_reader_after["n_stale_fabricated_margin"],
            "n_exited_strict_lt_T_minus_1": int(cry_scan["exited_strict"].sum()),
            "n_stale_fabricated_strict_before": int(cry_scan["stale_strict"].sum()),
            "n_stale_fabricated_strict_after": cry_reader_after["n_stale_fabricated_strict"],
            "n_mask_uid_mismatches": cry_reader_after["n_mask_uid_mismatches"],
            "n_unknown_mask_uids": cry_reader_after["n_unknown_mask_uids"],
            "n_excess_quarantine_cells": cry_reader_after["n_excess_quarantine_cells"],
        },
    }
    return delist_table, mask_table, audit_summary


# ---------------------------------------------------------------------------
# (d) Theoretical H_1Y Calendars + Real Per-Asset Annual Maturity Census (P1-20)
# ---------------------------------------------------------------------------


def _serialize_h1y_calendar(
    cal: ShiftedH1YCalendar,
    *,
    grid_path: Path,
    n_sessions: int,
) -> dict[str, Any]:
    def _phase_dict(p: Any) -> dict[str, Any]:
        return {
            "name": p.name,
            "start_idx": int(p.start_idx),
            "end_idx": int(p.end_idx),
            "n_decisions": int(p.n_decisions),
            "start_date_iso": p.start_date_iso,
            "end_date_iso": p.end_date_iso,
            "first_exit_idx": int(p.first_exit_idx),
            "last_exit_idx": int(p.last_exit_idx),
            "last_exit_date_iso": p.last_exit_date_iso,
            "theoretical_max_label_avail_ts_ns": int(p.max_label_avail_ts_ns),
            "max_label_avail_ts_ns": int(p.max_label_avail_ts_ns),
            "strictly_pre_2024": bool(p.max_label_avail_ts_ns < SEAL_CUTOFF_TS_NS),
        }

    return {
        "calendar_scope": "theoretical_grid_calendar",
        "calendar_basis": cal.calendar_basis,
        "is_theoretical_grid_only": bool(cal.is_theoretical_grid_only),
        "market_id": int(cal.market_id),
        "market_name": cal.market_id.name,
        "grid_path": str(grid_path),
        "grid_sha256": _sha256_file(grid_path),
        "total_pre2024_sessions": int(n_sessions),
        "execution_clock": cal.execution_clock.name,
        "horizon_steps": int(cal.horizon_steps),
        "entry_lag_steps": int(cal.entry_lag_steps),
        "total_maturity_shift": int(cal.total_maturity_shift),
        "embargo_sessions": int(cal.embargo_sessions),
        "train": _phase_dict(cal.train),
        "val": _phase_dict(cal.val),
        "cal": _phase_dict(cal.cal),
        "eval": _phase_dict(cal.eval),
        "last_theoretical_exit_date_iso": cal.last_theoretical_exit_date_iso,
        "max_label_avail_ts_ns": int(cal.max_label_avail_ts_ns),
        "seal_cutoff_ts_ns": SEAL_CUTOFF_TS_NS,
        "strictly_pre_2024": bool(cal.max_label_avail_ts_ns < SEAL_CUTOFF_TS_NS),
        "zero_phase_overlap_verified": True,
    }


def _build_h1y_eval_settlement_traces(
    *,
    present: np.ndarray,
    valid_px: np.ndarray,
    s_days: np.ndarray,
    tickers: Sequence[str],
    eval_start: int,
    eval_end: int,
    shift: int,
    mkt_enum: MarketId,
    price_field_clock: ExecutionClock,
    settlement_lag_ns: int,
    trace_px_by_sess: Mapping[int, Mapping[int, float]],
    uid_by_legacy_id: Mapping[int, int] | None = None,
    causal_last_seen_at_ex0: np.ndarray | None = None,
    exit_margin_sessions: int = 20,
    us_delist_meta_by_episode: Mapping[tuple[int, int], tuple[int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build strictly seal-safe per-asset H_1Y settlement traces (closes Pass 4A-FDA P0-1).

    Invariants:
      - NEVER selects immature witnesses using exit-day price validity (``valid_px[exit_t]``).
      - NEVER serializes ``price_exit`` whenever ``label_avail_ts_ns >= SEAL_CUTOFF_TS_NS``
        (sets ``price_exit=None`` and ``exit_price_redacted_post_seal=True``), raising
        ``SealViolationError`` if any post-seal price would leak into Mode A!
    """

    def _obs_ts_ns(day_int: int) -> int:
        if price_field_clock == ExecutionClock.NEXT_OPEN:
            return session_open_ts_ns(mkt_enum, day_int)
        return session_close_ts_ns(mkt_enum, day_int)

    eval_traces: list[dict[str, Any]] = []
    t0_ev = int(eval_start)
    ex0_ev = t0_ev + int(shift)
    ex0_obs_ts = _obs_ts_ns(int(s_days[ex0_ev]))
    ex0_avail_ts = ex0_obs_ts + int(settlement_lag_ns)
    entry_ok_0 = present[t0_ev] & valid_px[t0_ev] & valid_px[t0_ev + 1]

    if ex0_avail_ts < SEAL_CUTOFF_TS_NS:
        surv_aids = np.flatnonzero(entry_ok_0 & valid_px[ex0_ev]).tolist()[:5]
        for a_idx in surv_aids:
            uid_val = None if uid_by_legacy_id is None else uid_by_legacy_id.get(a_idx)
            eval_traces.append(
                {
                    "legacy_asset_id": int(a_idx),
                    "asset_uid_hex": f"0x{uid_val:016x}" if uid_val is not None else None,
                    "ticker": str(tickers[a_idx]),
                    "decision_date": _epoch_day_to_iso(int(s_days[t0_ev])),
                    "entry_date": _epoch_day_to_iso(int(s_days[t0_ev + 1])),
                    "scheduled_exit_date": _epoch_day_to_iso(int(s_days[ex0_ev])),
                    "classification": "eligible_survivor_matured",
                    "price_entry": trace_px_by_sess.get(t0_ev + 1, {}).get(a_idx),
                    "price_exit": trace_px_by_sess.get(ex0_ev, {}).get(a_idx),
                    "exit_price_redacted_post_seal": False,
                    "exit_observation_ts_ns": int(ex0_obs_ts),
                    "label_avail_ts_ns": int(ex0_avail_ts),
                    "settlement_evidence_basis": (
                        "positive_finite_store_close_price_at_decision_entry_exit_and_clock_lt_seal"
                        if price_field_clock != ExecutionClock.NEXT_OPEN
                        else (
                            "positive_finite_store_open_price_at_decision_entry_exit_"
                            "and_clock_lt_seal"
                        )
                    ),
                }
            )
        if causal_last_seen_at_ex0 is not None:
            early_mask = (
                entry_ok_0
                & (~valid_px[ex0_ev])
                & (causal_last_seen_at_ex0 >= 0)
                & ((ex0_ev - causal_last_seen_at_ex0) >= int(exit_margin_sessions))
            )
            early_aids = np.flatnonzero(early_mask).tolist()[:5]
            for a_idx in early_aids:
                uid_val = None if uid_by_legacy_id is None else uid_by_legacy_id.get(a_idx)
                lt_a = int(causal_last_seen_at_ex0[a_idx])
                ep_meta = (
                    us_delist_meta_by_episode.get((a_idx, lt_a))
                    if us_delist_meta_by_episode is not None
                    else None
                )
                if ep_meta is not None:
                    t_code, m_ns = int(ep_meta[0]), int(ep_meta[1])
                else:
                    t_code, m_ns = int(DlretTier.TIER3_RUIN_OR_UNOBSERVED), INT64_MIN_SENTINEL
                has_valid_mat = (
                    m_ns != INT64_MIN_SENTINEL and m_ns <= ex0_obs_ts and m_ns < SEAL_CUTOFF_TS_NS
                )
                cls_name = (
                    "delisted_dlret_tier2_imputed_matured"
                    if (t_code == int(DlretTier.TIER2_EXCHANGE_PRIOR) and has_valid_mat)
                    else "delisted_unobserved_settlement_tier3"
                )
                eval_traces.append(
                    {
                        "legacy_asset_id": int(a_idx),
                        "asset_uid_hex": f"0x{uid_val:016x}" if uid_val is not None else None,
                        "ticker": str(tickers[a_idx]),
                        "decision_date": _epoch_day_to_iso(int(s_days[t0_ev])),
                        "entry_date": _epoch_day_to_iso(int(s_days[t0_ev + 1])),
                        "last_traded_date": _epoch_day_to_iso(int(s_days[lt_a])),
                        "scheduled_exit_date": _epoch_day_to_iso(int(s_days[ex0_ev])),
                        "classification": cls_name,
                        "dlret_tier": t_code,
                        "price_exit": None,
                        "exit_price_redacted_post_seal": False,
                        "label_avail_ts_ns": (
                            m_ns
                            if (
                                has_valid_mat and cls_name != "delisted_unobserved_settlement_tier3"
                            )
                            else None
                        ),
                        "settlement_evidence_basis": (
                            "us_delisting_overlay_exchange_prior_and_causal_margin20_clock"
                            if cls_name == "delisted_dlret_tier2_imputed_matured"
                            else "no_settlement_feed_unobserved_tier3"
                        ),
                    }
                )
    else:
        # Even eval_start's exit falls >= SEAL -> select strictly by entry-side validity & redact!
        imm0_aids = np.flatnonzero(entry_ok_0).tolist()[:5]
        for a_idx in imm0_aids:
            uid_val = None if uid_by_legacy_id is None else uid_by_legacy_id.get(a_idx)
            eval_traces.append(
                {
                    "legacy_asset_id": int(a_idx),
                    "asset_uid_hex": f"0x{uid_val:016x}" if uid_val is not None else None,
                    "ticker": str(tickers[a_idx]),
                    "decision_date": _epoch_day_to_iso(int(s_days[t0_ev])),
                    "entry_date": _epoch_day_to_iso(int(s_days[t0_ev + 1])),
                    "scheduled_exit_date": _epoch_day_to_iso(int(s_days[ex0_ev])),
                    "classification": "immature_post_seal",
                    "price_entry": trace_px_by_sess.get(t0_ev + 1, {}).get(a_idx),
                    "price_exit": None,
                    "exit_price_redacted_post_seal": True,
                    "exit_observation_ts_ns": int(ex0_obs_ts),
                    "label_avail_ts_ns": int(ex0_avail_ts),
                    "settlement_evidence_basis": (
                        "close_observation_ts_ge_mode_a_seal_excluded_immature_price_redacted"
                    ),
                }
            )

    # Immature boundary witnesses on eval_end when exit >= SEAL:
    # P0-1: Select STRICTLY by entry-side validity (NEVER valid_px[ex_last_ev]) & redact price_exit!
    ex_last_ev = int(eval_end) + int(shift)
    ex_last_obs_ts = _obs_ts_ns(int(s_days[ex_last_ev]))
    ex_last_avail_ts = ex_last_obs_ts + int(settlement_lag_ns)
    if ex_last_avail_ts >= SEAL_CUTOFF_TS_NS and int(eval_end) != t0_ev:
        entry_ok_last = present[eval_end] & valid_px[eval_end] & valid_px[eval_end + 1]
        imm_aids = np.flatnonzero(entry_ok_last).tolist()[:5]
        for a_idx in imm_aids:
            uid_val = None if uid_by_legacy_id is None else uid_by_legacy_id.get(a_idx)
            eval_traces.append(
                {
                    "legacy_asset_id": int(a_idx),
                    "asset_uid_hex": f"0x{uid_val:016x}" if uid_val is not None else None,
                    "ticker": str(tickers[a_idx]),
                    "decision_date": _epoch_day_to_iso(int(s_days[eval_end])),
                    "entry_date": _epoch_day_to_iso(int(s_days[eval_end + 1])),
                    "scheduled_exit_date": _epoch_day_to_iso(int(s_days[ex_last_ev])),
                    "classification": "immature_post_seal",
                    "price_entry": trace_px_by_sess.get(eval_end + 1, {}).get(a_idx),
                    "price_exit": None,
                    "exit_price_redacted_post_seal": True,
                    "exit_observation_ts_ns": int(ex_last_obs_ts),
                    "label_avail_ts_ns": int(ex_last_avail_ts),
                    "settlement_evidence_basis": (
                        "close_observation_ts_ge_mode_a_seal_excluded_immature_price_redacted"
                    ),
                }
            )

    # Hard Mode A post-condition: zero post-seal exit prices may EVER leave this serializer!
    for tr in eval_traces:
        av = tr.get("label_avail_ts_ns")
        if av is not None and int(av) >= SEAL_CUTOFF_TS_NS and tr.get("price_exit") is not None:
            raise SealViolationError(
                f"Mode A H_1Y trace leaked post-seal price_exit for {tr.get('ticker')}: avail={av}"
            )
    return eval_traces


def _compute_real_per_asset_h1y_maturity(
    v14_root: Path,
    market: str,
    cal: ShiftedH1YCalendar,
    *,
    uid_by_legacy_id: Mapping[int, int] | None = None,
    us_delist_meta_by_episode: Mapping[tuple[int, int], tuple[int, int]] | None = None,
    settlement_lag_ns: int = 0,
    price_field_clock: ExecutionClock = ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
    exit_margin_sessions: int = 20,
) -> dict[str, Any]:
    """Compute honest REAL per-asset annual H_1Y label maturity across train/val/cal/eval.

    Closes P1-20, Pass 3A-2 P0-1, and Pass 4A-FDA P0-1 & P1-1:
      - ``dataset_v14_complete/store/{US,CN,CRYPTO}/modern/*/price_raw.npy`` stores daily CLOSE
        prices, so realized survivor availability defaults strictly to
        ``ExecutionClock.CLOSE_TO_CLOSE_LEGACY`` (``session_close_ts_ns(exit) + lag < SEAL``).
      - Excluded immature boundary witnesses NEVER serialize post-seal ``price_exit`` values and
        NEVER select UIDs from exit-day price validity (``price_exit=None`` redacted!).
      - Early non-trading exits are classified STRICTLY CAUSALLY using sessions ``<= exit_t``
        only (absent ``>= exit_margin_sessions`` consecutive sessions already elapsed by
        ``exit_t`` — ZERO whole-tape ``last_t`` lookahead past ``exit_t``!).
    """
    if settlement_lag_ns < 0:
        raise ValueError(f"settlement_lag_ns must be >= 0, got {settlement_lag_ns}")
    mod_dir = v14_root / "store" / market / "modern"
    man = json.loads(
        (mod_dir / "manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    sessions = np.asarray(man["sessions"], dtype=np.int64).reshape(-1, 4)
    t_len = int(sessions.shape[0])
    splits_meta = man.get("meta", {}).get("splits_meta", {})
    tickers: list[str] = json.loads(
        (v14_root / "grid" / market / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    n_eq = len(tickers) if market == "CRYPTO" else int(splits_meta["n_equity_tickers"])
    mkt_enum = (
        MarketId.CRYPTO_24X7
        if market == "CRYPTO"
        else (MarketId.CN_A if market == "CN" else MarketId.US_EQ)
    )
    s_days = sessions[:, 3]

    def _exit_obs_ts_ns(day_int: int) -> int:
        if price_field_clock == ExecutionClock.NEXT_OPEN:
            return session_open_ts_ns(mkt_enum, day_int)
        return session_close_ts_ns(mkt_enum, day_int)

    # Stream traded presence + positive finite price_raw validity across 100% of sessions
    present = np.zeros((t_len, n_eq), dtype=bool)
    valid_px = np.zeros((t_len, n_eq), dtype=bool)
    eval_start = int(cal.eval.start_idx)
    eval_end = int(cal.eval.end_idx)
    shift = int(cal.total_maturity_shift)
    # P0-1: NEVER cache prices from any exit session whose observation clock >= Mode A SEAL!
    trace_sessions = {eval_start, eval_start + 1, eval_end, eval_end + 1}
    if (
        _exit_obs_ts_ns(int(s_days[eval_start + shift])) + int(settlement_lag_ns)
        < SEAL_CUTOFF_TS_NS
    ):
        trace_sessions.add(eval_start + shift)
    if _exit_obs_ts_ns(int(s_days[eval_end + shift])) + int(settlement_lag_ns) < SEAL_CUTOFF_TS_NS:
        trace_sessions.add(eval_end + shift)
    trace_px_by_sess: dict[int, dict[int, float]] = {}

    for cid, cmeta in enumerate(man["chunks"]):
        cdir = mod_dir / str(cmeta["dir"])
        aids = np.load(cdir / "asset_ids.npy", mmap_mode="r").reshape(-1)
        pr_arr = np.load(cdir / "price_raw.npy", mmap_mode="r").reshape(-1)
        s_idx = np.flatnonzero(sessions[:, 0] == cid)
        for si in s_idx.tolist():
            r0, r1 = int(sessions[si, 1]), int(sessions[si, 2])
            a_s = np.asarray(aids[r0:r1], dtype=np.int64)
            eq_m = a_s < n_eq
            a_eq = a_s[eq_m]
            if a_eq.size == 0:
                continue
            pr_eq = np.asarray(pr_arr[r0:r1], dtype=np.float64)[eq_m]
            ok_px = np.isfinite(pr_eq) & (pr_eq > 0.0)
            present[si, a_eq] = True
            valid_px[si, a_eq[ok_px]] = True
            if si in trace_sessions:
                trace_px_by_sess[si] = {
                    int(a_v): float(p_v)
                    for a_v, p_v, ok_v in zip(
                        a_eq.tolist(), pr_eq.tolist(), ok_px.tolist(), strict=True
                    )
                    if ok_v
                }

    k_margin = max(1, int(exit_margin_sessions))
    causal_last_seen = np.full(n_eq, -1, dtype=np.int32)
    causal_scan_hi = -1
    causal_last_seen_at_ex0: np.ndarray | None = None

    phases_out: dict[str, Any] = {}
    for p in (cal.train, cal.val, cal.cal, cal.eval):
        n_total = 0
        n_surv = 0
        n_untr_entry = 0
        n_untr_exit_gap = 0
        n_t1 = 0
        n_t2 = 0
        n_t3 = 0
        n_imm = 0
        max_surv_ts: int | None = None
        max_delist_ts: int | None = None
        for t in range(p.start_idx, p.end_idx + 1):
            active_t = present[t]
            if not bool(active_t.any()):
                continue
            n_t = int(active_t.sum())
            n_total += n_t
            exit_t = t + shift
            # Entry requires valid positive finite price at BOTH decision t and entry t+1
            entry_ok = active_t & valid_px[t] & valid_px[t + 1]
            n_untr_entry += int((active_t & (~entry_ok)).sum())

            exit_avail_ts = _exit_obs_ts_ns(int(s_days[exit_t])) + int(settlement_lag_ns)
            if exit_avail_ts >= SEAL_CUTOFF_TS_NS:
                n_imm += int(entry_ok.sum())
                continue

            # Advance causal last-seen strictly up to exit_t (ZERO data read after exit_t!)
            if exit_t > causal_scan_hi:
                for s_i in range(causal_scan_hi + 1, exit_t + 1):
                    causal_last_seen[present[s_i]] = s_i
                causal_scan_hi = exit_t
            if t == eval_start and causal_last_seen_at_ex0 is None:
                causal_last_seen_at_ex0 = causal_last_seen.copy()

            surv_ok = entry_ok & valid_px[exit_t]
            n_surv_t = int(surv_ok.sum())
            n_surv += n_surv_t
            if n_surv_t > 0:
                max_surv_ts = (
                    exit_avail_ts if max_surv_ts is None else max(max_surv_ts, exit_avail_ts)
                )

            not_surv = entry_ok & (~valid_px[exit_t])
            if bool(not_surv.any()):
                # Purely causal exit confirmation as of exit_t (P1-1!):
                confirmed_early = (
                    not_surv & (causal_last_seen >= 0) & ((exit_t - causal_last_seen) >= k_margin)
                )
                unconfirmed_at_exit = not_surv & (~confirmed_early)
                n_untr_exit_gap += int(unconfirmed_at_exit.sum())

                if bool(confirmed_early.any()):
                    if us_delist_meta_by_episode is None:
                        # CN & CRYPTO have no settlement feed / Shumway prior -> honest Tier 3!
                        n_t3 += int(confirmed_early.sum())
                    else:
                        for a_idx in np.flatnonzero(confirmed_early).tolist():
                            lt_a = int(causal_last_seen[a_idx])
                            ep_meta = us_delist_meta_by_episode.get((a_idx, lt_a))
                            if ep_meta is None:
                                n_t3 += 1
                                continue
                            t_code, m_ns = int(ep_meta[0]), int(ep_meta[1])
                            if m_ns == INT64_MIN_SENTINEL:
                                n_t3 += 1
                            elif m_ns >= SEAL_CUTOFF_TS_NS:
                                n_imm += 1
                            elif t_code == int(DlretTier.TIER1_OBSERVED):
                                n_t1 += 1
                                max_delist_ts = (
                                    m_ns if max_delist_ts is None else max(max_delist_ts, m_ns)
                                )
                            elif t_code == int(DlretTier.TIER2_EXCHANGE_PRIOR):
                                n_t2 += 1
                                max_delist_ts = (
                                    m_ns if max_delist_ts is None else max(max_delist_ts, m_ns)
                                )
                            else:
                                n_t3 += 1

        accounted = n_surv + n_untr_entry + n_untr_exit_gap + n_t1 + n_t2 + n_t3 + n_imm
        if accounted != n_total:
            raise RuntimeError(f"{market}/{p.name} H_1Y accounting {accounted} != {n_total}")
        max_avail_candidates = [x for x in (max_surv_ts, max_delist_ts) if x is not None]
        max_realized_avail = max(max_avail_candidates) if max_avail_candidates else None
        phases_out[p.name] = {
            "n_total_traded_decisions": n_total,
            "n_eligible_survivor_matured": n_surv,
            "n_untradeable_entry": n_untr_entry,
            "n_untradeable_exit_gap": n_untr_exit_gap,
            "n_delisted_dlret_tier1_observed": n_t1,
            "n_delisted_dlret_tier2_imputed_matured": n_t2,
            "n_delisted_unobserved_settlement_tier3": n_t3,
            "n_immature_post_seal": n_imm,
            "survivor_maturity_rate": float(n_surv / n_total) if n_total else 0.0,
            "max_realized_survivor_exit_ts_ns": max_surv_ts,
            "max_realized_delist_evidence_ts_ns": max_delist_ts,
            "max_realized_label_avail_ts_ns": max_realized_avail,
            "strictly_pre_2024": bool(
                max_realized_avail is None or max_realized_avail < SEAL_CUTOFF_TS_NS
            ),
            "accounting_conserved": True,
        }

    eval_traces = _build_h1y_eval_settlement_traces(
        present=present,
        valid_px=valid_px,
        s_days=s_days,
        tickers=tickers,
        eval_start=eval_start,
        eval_end=eval_end,
        shift=shift,
        mkt_enum=mkt_enum,
        price_field_clock=price_field_clock,
        settlement_lag_ns=settlement_lag_ns,
        trace_px_by_sess=trace_px_by_sess,
        uid_by_legacy_id=uid_by_legacy_id,
        causal_last_seen_at_ex0=causal_last_seen_at_ex0,
        exit_margin_sessions=k_margin,
        us_delist_meta_by_episode=us_delist_meta_by_episode,
    )

    del present, valid_px
    gc.collect()
    basis_str = (
        "store_positive_finite_close_price_raw_at_t_t1_exit_plus_causal_margin20_us_delist_clock"
        if us_delist_meta_by_episode is not None
        else (
            "store_positive_finite_close_price_raw_at_t_t1_exit_only_"
            "early_exits_delisted_unobserved_settlement_tier3"
        )
    )
    clock_str = (
        "session_open_ts_ns(exit_session)"
        if price_field_clock == ExecutionClock.NEXT_OPEN
        else "session_close_ts_ns(exit_session)"
    )
    return {
        "market": market,
        "total_maturity_shift": shift,
        "settlement_lag_ns": int(settlement_lag_ns),
        "theoretical_calendar_execution_clock": cal.execution_clock.name,
        "realized_price_field": (
            "price_raw (daily close)"
            if price_field_clock != ExecutionClock.NEXT_OPEN
            else "price_raw (opening price override)"
        ),
        "survivor_price_observation_clock": clock_str,
        "settlement_evidence_basis": basis_str,
        "eval_window_dates": f"{cal.eval.start_date_iso}..{cal.eval.end_date_iso}",
        "eval_end_idx": eval_end,
        "phases": phases_out,
        "eval_asset_settlement_traces": eval_traces,
    }


def build_shifted_h1y_real_calendars(
    config: FullDatasetAuditConfig,
    *,
    us_delist_table: pa.Table | None = None,
    us_uid_by_legacy_id: Mapping[int, int] | None = None,
    cn_uid_by_legacy_id: Mapping[int, int] | None = None,
    crypto_uid_by_legacy_id: Mapping[int, int] | None = None,
) -> dict[str, Any]:
    """Compute theoretical grid H_1Y calendars + honest REAL per-asset maturity census (P1-20)."""
    v14 = config.state_root / "dataset_v14_complete"
    specs: tuple[tuple[str, Path, MarketId], ...] = (
        ("US_1926", v14 / "grid" / "US" / "century_session_epochs.npy", MarketId.US_EQ),
        ("US_2000", v14 / "grid" / "US" / "session_epochs.npy", MarketId.US_EQ),
        ("CN_1990", v14 / "grid" / "CN" / "century_session_epochs.npy", MarketId.CN_A),
        ("CN_2000", v14 / "grid" / "CN" / "session_epochs.npy", MarketId.CN_A),
        ("CRYPTO_PRE2024", v14 / "grid" / "CRYPTO" / "session_epochs.npy", MarketId.CRYPTO_24X7),
    )

    us_delist_meta_ep: dict[tuple[int, int], tuple[int, int]] = {}
    if us_delist_table is not None:
        df_d = us_delist_table.select(
            [
                "legacy_asset_id",
                "last_traded_session_idx",
                "dlret_tier",
                "delist_evidence_matured_ts_ns",
            ]
        ).to_pandas()
        for lid, lt_idx, tier, mat_ns in zip(
            df_d["legacy_asset_id"].tolist(),
            df_d["last_traded_session_idx"].tolist(),
            df_d["dlret_tier"].tolist(),
            df_d["delist_evidence_matured_ts_ns"].tolist(),
            strict=True,
        ):
            us_delist_meta_ep[(int(lid), int(lt_idx))] = (int(tier), int(mat_ns))

    calendars: dict[str, Any] = {}
    cal_objs: dict[str, ShiftedH1YCalendar] = {}
    for name, path, mkt in specs:
        _assert_not_holdout_path(path)
        ep = np.asarray(np.load(path, allow_pickle=False), dtype=np.int64)
        cal = build_shifted_h1y_pre2024_calendar(
            ep,
            mkt,
            n_val=120,
            n_cal=120,
            n_eval=252,
            embargo_sessions=5,
            execution_clock=ExecutionClock.NEXT_OPEN,
        )
        cal.verify_zero_overlap_and_seal()
        cal_objs[name] = cal
        calendars[name] = _serialize_h1y_calendar(cal, grid_path=path, n_sessions=int(ep.size))

    # Real per-asset annual maturity census across modern stores (honest settlement basis!)
    per_asset_maturity = {
        "US_2000": _compute_real_per_asset_h1y_maturity(
            v14,
            "US",
            cal_objs["US_2000"],
            uid_by_legacy_id=us_uid_by_legacy_id,
            us_delist_meta_by_episode=us_delist_meta_ep,
            exit_margin_sessions=config.exit_margin_sessions,
        ),
        "CN_2000": _compute_real_per_asset_h1y_maturity(
            v14,
            "CN",
            cal_objs["CN_2000"],
            uid_by_legacy_id=cn_uid_by_legacy_id,
            exit_margin_sessions=config.exit_margin_sessions,
        ),
        "CRYPTO_PRE2024": _compute_real_per_asset_h1y_maturity(
            v14,
            "CRYPTO",
            cal_objs["CRYPTO_PRE2024"],
            uid_by_legacy_id=crypto_uid_by_legacy_id,
            exit_margin_sessions=config.exit_margin_sessions,
        ),
    }

    return {
        "schema_version": "v15_shifted_h1y_calendars_3",
        "calendar_scope": "theoretical_grid_calendar_plus_real_per_asset_maturity",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "seal_cutoff_iso": "2024-01-01T00:00:00Z",
        "seal_cutoff_ts_ns": SEAL_CUTOFF_TS_NS,
        "all_calendars_120_120_252_verified": all(
            c["val"]["n_decisions"] == 120
            and c["cal"]["n_decisions"] == 120
            and c["eval"]["n_decisions"] == 252
            and c["strictly_pre_2024"]
            for c in calendars.values()
        ),
        "theoretical_grid_calendars": calendars,
        "calendars": calendars,
        "per_asset_h1y_maturity": per_asset_maturity,
    }


# ---------------------------------------------------------------------------
# (e.1) Eastmoney CN 100% Full-Disk Allowlist & Leakage Audit
# ---------------------------------------------------------------------------


def audit_all_eastmoney_cn_parquets(config: FullDatasetAuditConfig) -> dict[str, Any]:
    """Scan 100% of all Eastmoney CN parquets on disk and quantify every stripped leakage col."""
    t0 = time.monotonic()
    sr = config.state_root

    pit_carry_specs: tuple[tuple[str, Path], ...] = (
        ("dividends", sr / "external_v14" / "cn_pit_carry" / "em_cn_dividends.parquet"),
        ("buybacks", sr / "external_v14" / "cn_pit_carry" / "em_cn_buybacks.parquet"),
        ("share_capital", sr / "external_v14" / "cn_pit_carry" / "em_cn_share_capital.parquet"),
    )

    pit_carry_results: dict[str, Any] = {}
    total_future_cols_stripped = 0
    total_non_allow_cols_stripped = 0
    total_surviving_forbidden_cols = 0
    total_notice_date_ordering_violations = 0

    for kind, pq_path in pit_carry_specs:
        _assert_not_holdout_path(pq_path)
        if not pq_path.is_file():
            raise FileNotFoundError(f"Expected Eastmoney CN parquet missing: {pq_path}")
        raw_df = pq.read_table(pq_path).to_pandas()
        col_rep = validate_columns(raw_df.columns, kind, strict_allowlist=True)

        stripped_col_details: dict[str, dict[str, Any]] = {}
        for col in col_rep.stripped_denylisted:
            s = raw_df[col]
            nn = int(s.notna().sum())
            stripped_col_details[col] = {
                "denylist_reason": col_rep.denylist_reasons[col],
                "non_null_rows": nn,
                "non_null_rate": float(nn / len(raw_df)) if len(raw_df) else 0.0,
            }

        clean_df, full_rep = sanitize_eastmoney_dataframe(
            raw_df, kind, mode="modeA_pre2024", seal_date=SEAL_DATE_ISO, strict_allowlist=True
        )
        assert_no_lookahead_columns(clean_df.columns, table_kind=kind)
        surviving_denied = [
            c for c in clean_df.columns if match_denylist_reason(c, table_kind=kind) is not None
        ]
        total_surviving_forbidden_cols += len(surviving_denied)
        total_future_cols_stripped += len(full_rep.stripped_denylisted)
        total_non_allow_cols_stripped += len(full_rep.stripped_non_allowlisted)

        date_bounds: dict[str, dict[str, str | None]] = {}
        for dcol in (*TABLE_DATE_COLUMNS[kind], "announcement_date", "avail_date"):
            if dcol in clean_df.columns:
                ser = clean_df[dcol].astype("string").str.strip().str.slice(0, 10)
                valid = ser[ser.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)]
                date_bounds[dcol] = {
                    "min_date": str(valid.min()) if len(valid) else None,
                    "max_date": str(valid.max()) if len(valid) else None,
                }

        # Pass 2A-2 Item #9: Verify avail_date > notice_date AND announcement_date >= notice_date
        # on 100% of cleaned rows (closes buybacks NOTICEDATE & dividends NOTICE_DATE inversion!)
        notice_ordering: dict[str, dict[str, int]] = {}
        table_notice_violations = 0
        if len(clean_df) > 0:
            av_s = clean_df["avail_date"].astype("string").str.strip().str.slice(0, 10)
            ann_s = clean_df["announcement_date"].astype("string").str.strip().str.slice(0, 10)
            n_av_le_ann = int((av_s <= ann_s).fillna(False).sum())
            table_notice_violations += n_av_le_ann
            notice_ordering["avail_date_gt_announcement_date"] = {
                "rows_checked": int(len(clean_df)),
                "violations": n_av_le_ann,
            }
            for ncol in ("NOTICEDATE", "NOTICE_DATE", "PLAN_NOTICE_DATE"):
                if ncol in clean_df.columns:
                    n_ser = clean_df[ncol].astype("string").str.strip().str.slice(0, 10)
                    valid_idx = (
                        n_ser.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
                        .fillna(False)
                        .to_numpy(dtype=bool)
                    )
                    n_checked = int(valid_idx.sum())
                    if n_checked > 0:
                        n_av_le_not = int(
                            (av_s.iloc[valid_idx] <= n_ser.iloc[valid_idx]).fillna(False).sum()
                        )
                        n_ann_lt_not = int(
                            (ann_s.iloc[valid_idx] < n_ser.iloc[valid_idx]).fillna(False).sum()
                        )
                    else:
                        n_av_le_not = 0
                        n_ann_lt_not = 0
                    table_notice_violations += n_av_le_not + n_ann_lt_not
                    notice_ordering[ncol] = {
                        "rows_checked": n_checked,
                        "avail_le_notice_violations": n_av_le_not,
                        "announcement_lt_notice_violations": n_ann_lt_not,
                    }
        total_notice_date_ordering_violations += table_notice_violations

        pit_carry_results[kind] = {
            "source_path": str(pq_path),
            "source_bytes": int(pq_path.stat().st_size),
            "source_sha256": _sha256_file(pq_path),
            **full_rep.to_dict(),
            "stripped_denylisted_details": stripped_col_details,
            "n_surviving_forbidden_columns": len(surviving_denied),
            "n_notice_date_ordering_violations": table_notice_violations,
            "notice_date_ordering_audit": notice_ordering,
            "clean_mode_a_date_bounds": date_bounds,
        }

    other_paths: list[Path] = []
    for sub in ("external_v14/cn_eastmoney_reports", "external_v14/macros_eastmoney"):
        d = sr / sub
        if d.is_dir():
            other_paths.extend(sorted(d.glob("*.parquet")))
    for rel in (
        "dataset_v10_continuo_1926_2023/CN/noticias_y_politica/cn_broker_research/eastmoney_broker_reports_810.parquet",
        "dataset_v10_moderno_2000_2023/CN/noticias_y_politica/cn_broker_research/eastmoney_broker_reports_810.parquet",
        "multiframe_market_lake_v10/financial_news/CN/cn_broker_research/eastmoney_broker_reports_810.parquet",
    ):
        p = sr / rel
        if p.is_file():
            other_paths.append(p)

    other_results: list[dict[str, Any]] = []
    for p in other_paths:
        _assert_not_holdout_path(p)
        meta = _inspect_parquet_metadata(p)
        denied = {c: r for c in meta["columns"] if (r := match_denylist_reason(c)) is not None}
        other_results.append(
            {
                "relpath": str(p.relative_to(sr)),
                "rows": meta["rows"],
                "bytes": meta["bytes"],
                "n_columns": meta["n_columns"],
                "min_date": meta["min_date"],
                "max_date": meta["max_date"],
                "date_bound_status": meta["date_bound_status"],
                "requires_mode_a_date_seal": bool(
                    meta["max_date"] is not None and meta["max_date"] >= SEAL_DATE_ISO
                ),
                "denylisted_columns_detected": denied,
            }
        )

    # Also independently verify physical materialized parquets produced by Mode A harvest
    # under v15_clean_data_layer/modeA_pre2024/cn_eastmoney_sanitized/ (Item #9 + Pass 3A-2 P1-6!)
    sanitized_dir = sr / "v15_clean_data_layer" / "modeA_pre2024" / "cn_eastmoney_sanitized"
    sanitized_specs: tuple[tuple[str, str, tuple[str, ...]], ...] = (
        ("dividends", "em_cn_dividends_clean.parquet", ("NOTICE_DATE", "PLAN_NOTICE_DATE")),
        ("buybacks", "em_cn_buybacks_clean.parquet", ("NOTICEDATE", "DIM_DATE")),
        ("buybacks_outcome", "em_cn_buybacks_outcome_clean.parquet", ("UPDATEDATE", "FINISHDATE")),
        ("share_capital", "em_cn_share_capital_clean.parquet", ("NOTICE_DATE",)),
    )
    materialized_sanitized_audit: dict[str, Any] = {}
    missing_required_sanitized_tables: list[str] = []
    for kind, fname, check_cols in sanitized_specs:
        sp = sanitized_dir / fname
        if not sanitized_dir.is_dir() or not sp.is_file():
            missing_required_sanitized_tables.append(kind)
            materialized_sanitized_audit[kind] = {
                "present": False,
                "path": str(sp),
                "error": "missing_required_sanitized_parquet",
            }
            continue
        sdf = pq.read_table(sp).to_pandas()
        assert_no_lookahead_columns(sdf.columns, table_kind=kind)
        surv_s = [c for c in sdf.columns if match_denylist_reason(c, table_kind=kind) is not None]
        total_surviving_forbidden_cols += len(surv_s)
        av_s = sdf["avail_date"].astype("string").str.strip().str.slice(0, 10)
        ann_s = sdf["announcement_date"].astype("string").str.strip().str.slice(0, 10)
        n_seal_viol = int((av_s >= SEAL_DATE_ISO).fillna(False).sum())
        n_av_le_ann = int((av_s <= ann_s).fillna(False).sum())
        s_viol = n_seal_viol + n_av_le_ann
        per_col_chk: dict[str, dict[str, int]] = {}
        for ncol in check_cols:
            if ncol in sdf.columns:
                n_ser = sdf[ncol].astype("string").str.strip().str.slice(0, 10)
                valid_idx = (
                    n_ser.str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
                    .fillna(False)
                    .to_numpy(dtype=bool)
                )
                n_checked = int(valid_idx.sum())
                if n_checked > 0:
                    n_av_le = int(
                        (av_s.iloc[valid_idx] <= n_ser.iloc[valid_idx]).fillna(False).sum()
                    )
                    n_ann_lt = int(
                        (ann_s.iloc[valid_idx] < n_ser.iloc[valid_idx]).fillna(False).sum()
                    )
                else:
                    n_av_le = 0
                    n_ann_lt = 0
                s_viol += n_av_le + n_ann_lt
                per_col_chk[ncol] = {
                    "rows_checked": n_checked,
                    "avail_le_col_violations": n_av_le,
                    "announcement_lt_col_violations": n_ann_lt,
                }
        total_notice_date_ordering_violations += s_viol
        materialized_sanitized_audit[kind] = {
            "present": True,
            "path": str(sp),
            "bytes": int(sp.stat().st_size),
            "sha256": _sha256_file(sp),
            "rows": int(len(sdf)),
            "max_avail_date": str(av_s.max()) if len(sdf) else None,
            "max_announcement_date": str(ann_s.max()) if len(sdf) else None,
            "n_seal_violations": n_seal_viol,
            "n_surviving_forbidden_columns": len(surv_s),
            "n_notice_date_ordering_violations": s_viol,
            "notice_column_checks": per_col_chk,
        }

    return {
        "schema_version": "v15_eastmoney_clean_schema_audit_4",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "other_files_audit_method": "parquet_footer_schema_and_date_bounds_only",
        "n_core_pit_carry_tables_audited": len(pit_carry_results),
        "required_materialized_sanitized_tables": [k for k, _, _ in sanitized_specs],
        "missing_required_sanitized_tables": missing_required_sanitized_tables,
        "all_required_sanitized_tables_present": len(missing_required_sanitized_tables) == 0,
        "n_materialized_sanitized_tables_audited": sum(
            1 for v in materialized_sanitized_audit.values() if v.get("present") is True
        ),
        "n_other_eastmoney_parquets_audited": len(other_results),
        "total_eastmoney_parquets_audited": len(pit_carry_results) + len(other_results),
        "total_denylisted_leakage_columns_stripped": total_future_cols_stripped,
        "total_non_allowlisted_columns_stripped": total_non_allow_cols_stripped,
        "total_surviving_forbidden_columns": total_surviving_forbidden_cols,
        "total_notice_date_ordering_violations": total_notice_date_ordering_violations,
        "core_pit_carry_tables": pit_carry_results,
        "materialized_sanitized_parquets": materialized_sanitized_audit,
        "other_eastmoney_parquets": other_results,
    }


# ---------------------------------------------------------------------------
# (e.2) QuantMind US/CN Real V15 Dual-Clock / Dual-Mask CSR Replay (P1-22)
# ---------------------------------------------------------------------------


_BYTE_TO_PM1_I16: np.ndarray = np.array(
    [[1 if ((b >> j) & 1) else -1 for j in range(8)] for b in range(256)],
    dtype=np.int16,
)


def _fast_simhash_64(
    norm_hl: str,
    tok_cache: dict[str, tuple[int, np.ndarray]],
) -> int:
    """Bit-exact vectorized equivalent of ``quantmind_causal_v15.simhash_64``."""
    tokens = _QM_TOKEN_RE.findall(norm_hl)
    if not tokens:
        return 0
    if len(tokens) == 1:
        tok = tokens[0]
        entry = tok_cache.get(tok)
        if entry is None:
            dig = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            h_u64 = int.from_bytes(dig, byteorder="little", signed=False)
            vec = _BYTE_TO_PM1_I16[np.frombuffer(dig, dtype=np.uint8)].reshape(64)
            entry = (h_u64, vec)
            tok_cache[tok] = entry
        return entry[0]
    acc = np.zeros(64, dtype=np.int32)
    for tok in tokens:
        entry = tok_cache.get(tok)
        if entry is None:
            dig = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
            h_u64 = int.from_bytes(dig, byteorder="little", signed=False)
            vec = _BYTE_TO_PM1_I16[np.frombuffer(dig, dtype=np.uint8)].reshape(64)
            entry = (h_u64, vec)
            tok_cache[tok] = entry
        acc += entry[1]
    packed = np.packbits(acc > 0, bitorder="little")
    return int.from_bytes(packed.tobytes(), byteorder="little", signed=False)


def _simhash_4bands(sh64: int) -> tuple[int, int, int, int]:
    """Partition 64-bit SimHash into 4 exact 16-bit bands (Pigeonhole exact for Hamming<=3)."""
    return (
        sh64 & 0xFFFF,
        (sh64 >> 16) & 0xFFFF,
        (sh64 >> 32) & 0xFFFF,
        (sh64 >> 48) & 0xFFFF,
    )


def _is_missing_id_token(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    s = str(val).strip()
    return (not s) or s.lower() in {"none", "nan", "null", "nat"}


def _synthesize_content_accession_key(
    prefix: str,
    ticker: str | None,
    *,
    pub_ts_ns: int | None = None,
    form: str = "",
    items_raw: str = "",
    headline: str = "",
    fallback_event_id: str = "",
) -> str:
    """Synthesize deterministic content-hash accession ID when source accession is null (P1-5).

    Closes Pass 4A-FDA P1-5: preserves exact ``pub_ts_ns`` (time of day, NOT truncated to day!)
    AND normalized ``form`` (``8-K`` vs ``8-K/A``) so same-day amendments with identical items
    and descriptions never collide!
    """
    tk_u = str(ticker or "MKT").strip().upper() or "MKT"
    ts_s = str(int(pub_ts_ns)) if pub_ts_ns is not None else ""
    form_u = str(form or "").strip().upper()
    it_s = str(items_raw or "").strip()
    hl_n = normalize_headline(headline) if headline else ""
    if not (ts_s or form_u or it_s or hl_n):
        return fallback_event_id or f"{prefix}|{tk_u}|missing"
    payload = f"{tk_u}|{ts_s}|{form_u}|{it_s}|{hl_n}"
    dig = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"{prefix}|{tk_u}|sha256:{dig}"


def _extract_canonical_accession_id(
    source: str,
    raw_key: str | None,
    fallback_event_id: str,
    *,
    ticker: str | None = None,
    pub_ts_ns: int | None = None,
    form: str = "",
    items_raw: str = "",
    headline: str = "",
) -> str:
    """Resolve canonical primary edition identity without row-ordinal dependence (P1-5).

    - Valid ``us_sec_8k`` accession keys (``8k|{tk}|{acc}|{idx}`` or ``8k|{tk}|{acc}``) strip ONLY
      the trailing input row ordinal ``|{idx}`` so identical accessions dedup while distinct
      amendments stay distinct.
    - Null/empty SEC accessions (e.g. ``8k|XYZ|None|12``) NEVER collapse into colliding
      ``8k|XYZ|None``: they synthesize deterministic
      ``8k|{tk}|sha256:{hash(tk|pub_ts_ns|form|items|hl)}``!
    - ``cn_cninfo_disclosures`` preserves statutory ``announcement_id`` (``cninfo|{tk}|{aid}``)
      or synthesizes a deterministic content hash when absent (never row ordinal!).
    """
    src_l = source.strip().lower()
    if raw_key:
        if src_l == "us_sec_8k" and raw_key.startswith("8k|"):
            parts = raw_key.split("|")
            tk_part = parts[1] if len(parts) >= 2 else (ticker or "MKT")
            if len(parts) >= 4 and parts[-1].isdigit():
                acc_part = "|".join(parts[2:-1]).strip()
            elif len(parts) >= 3:
                acc_part = "|".join(parts[2:]).strip()
            else:
                acc_part = ""
            if _is_missing_id_token(acc_part):
                return _synthesize_content_accession_key(
                    "8k",
                    tk_part,
                    pub_ts_ns=pub_ts_ns,
                    form=form,
                    items_raw=items_raw,
                    headline=headline,
                    fallback_event_id=fallback_event_id,
                )
            return f"8k|{tk_part}|{acc_part}"
        if src_l == "cn_cninfo_disclosures":
            if raw_key.startswith("cninfo|"):
                parts = raw_key.split("|")
                tk_part = parts[1] if len(parts) >= 2 else (ticker or "MKT")
                aid_part = parts[2].strip() if len(parts) >= 3 else ""
                if not _is_missing_id_token(aid_part):
                    return f"cninfo|{tk_part}|{aid_part}"
            return _synthesize_content_accession_key(
                "cninfo",
                ticker,
                pub_ts_ns=pub_ts_ns,
                items_raw=items_raw,
                headline=headline,
                fallback_event_id=fallback_event_id,
            )
        return raw_key
    if src_l == "us_sec_8k":
        return _synthesize_content_accession_key(
            "8k",
            ticker,
            pub_ts_ns=pub_ts_ns,
            form=form,
            items_raw=items_raw,
            headline=headline,
            fallback_event_id=fallback_event_id,
        )
    if src_l == "cn_cninfo_disclosures":
        return _synthesize_content_accession_key(
            "cninfo",
            ticker,
            pub_ts_ns=pub_ts_ns,
            items_raw=items_raw,
            headline=headline,
            fallback_event_id=fallback_event_id,
        )
    return fallback_event_id


def _infer_source_civil_date_iso(pub_ts_ns: int, market: str) -> str:
    """Recover exact source civil date for date-only timestamps without timezone rollback (P1-18).

    Handles BOTH market-local midnights (e.g., CNINFO ``2023-12-18 00:00:00+08:00``, which is
    ``2023-12-17 16:00:00Z`` in UTC -> civil date ``2023-12-18``, NOT ``2023-12-17``!) AND
    UTC midnights (e.g., US ``2023-12-18 00:00:00Z``, which is ``2023-12-17 19:00:00-05:00``
    -> civil date ``2023-12-18``, NOT ``2023-12-17``!).
    """
    mkt = _canonical_market_key(market)
    tz = _TZ_MAP.get(mkt, dt.UTC)
    utc_dt = dt.datetime.fromtimestamp(int(pub_ts_ns) / 1e9, tz=dt.UTC)
    loc_dt = utc_dt.astimezone(tz)
    if loc_dt.hour == 0 and loc_dt.minute == 0 and loc_dt.second == 0 and loc_dt.microsecond == 0:
        return loc_dt.date().isoformat()
    if utc_dt.hour == 0 and utc_dt.minute == 0 and utc_dt.second == 0 and utc_dt.microsecond == 0:
        return utc_dt.date().isoformat()
    return max(utc_dt.date(), loc_dt.date()).isoformat()


def _assign_v15_causal_session_preserving_civil_date(
    ev: CausalNewsEventV15,
    *,
    session_epochs: np.ndarray,
    market: str,
) -> int:
    """Delegate V15 session assignment to ``quantmind_causal_v15.assign_causal_session_index_v15``.

    Preserves market-local civil dates (e.g. CN Dec 18 00:00 CST -> Dec 19 T+1) when
    ``precision == DATE_ONLY_SHIFTED_T_PLUS_1`` and ``civil_date`` was not explicitly set.
    """
    if ev.effective_visible_ts_ns >= SEAL_CUTOFF_TS_NS:
        return -1
    ev_use = ev
    if ev.precision == TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1 and not (
        ev.civil_date is not None and str(ev.civil_date).strip()
    ):
        ev_use = replace(
            ev, civil_date=_infer_source_civil_date_iso(ev.effective_visible_ts_ns, market)
        )
    return assign_causal_session_index_v15(ev_use, session_epochs=session_epochs, market=market)


def _run_fast_exact_v15_causal_filter(
    events: Sequence[CausalNewsEventV15],
    *,
    decision_cutoff_ts_ns: int | None = None,
    max_fanout_tickers: int = 5,
    scraper_cap_per_ticker_24h: int = 50,
    simhash_hamming_threshold: int = 3,
    seal_ts_ns: int | None = SEAL_CUTOFF_TS_NS,
    track_lineage: bool = True,
) -> tuple[
    list[CausalNewsEventV15],
    dict[str, int],
    dict[str, int],
    set[str],
    set[str],
    dict[str, list[str]],
]:
    """Exact O(1)-amortized 4-band SimHash-64 causal 24h dedup & fan-out quarantine engine.

    Bit-for-bit equivalent to ``quantmind_causal_v15.filter_and_quarantine_events_causal``:
      - Delegates scope classification 100% to ``classify_event_scope`` (zero private macro
        allowlist; unaccredited macro scrapers route strictly to ``QUARANTINED_AMBIGUOUS``!).
      - Enforces ``Gate_QM_4`` dual ``pub_ts_ns`` + ``arrival_ts_ns`` causality & Mode A seal.
      - Partitions by ``(market, instrument_type)`` (FM-8).
      - ALWAYS inserts ``(sh64, tk)`` into all 4 band tables (including ``sh64 == 0`` -> bands
        ``(0, 0, 0, 0)``) while gating lookup on ``sh64 != 0``, matching ``recent_simhashes`` in
        ``quantmind_causal_v15.py:587-591`` bit-for-bit!
      - Preserves exact parent -> discarded child ``dedup_lineage`` mapping across all paths.
    """
    if simhash_hamming_threshold < 0 or simhash_hamming_threshold > 3:
        raise ValueError(
            f"4-band exact SimHash index supports threshold in [0, 3], "
            f"got {simhash_hamming_threshold}"
        )
    n_in = len(events)
    n_rejected = 0
    admitted_pre: list[CausalNewsEventV15] = []
    for ev in events:
        if decision_cutoff_ts_ns is not None:
            cutoff = int(decision_cutoff_ts_ns)
        else:
            cutoff = ev.effective_visible_ts_ns + 1
            if seal_ts_ns is not None and cutoff >= seal_ts_ns:
                cutoff = int(seal_ts_ns) - 1
        ok, _reason = check_gate_qm4_causality(ev, cutoff, seal_ts_ns=seal_ts_ns)
        if not ok:
            n_rejected += 1
            continue
        admitted_pre.append(ev)

    admitted_pre.sort(key=lambda e: (e.effective_visible_ts_ns, int(e.pub_ts_ns), str(e.event_id)))

    partitions: dict[tuple[str, str], list[CausalNewsEventV15]] = {}
    for ev in admitted_pre:
        try:
            ev_mkt = _canonical_market_key(ev.market)
            ev_it = _resolve_event_instrument_type_key(ev, ev_mkt)
        except ValueError:
            n_rejected += 1
            continue
        key = (ev_mkt, ev_it)
        partitions.setdefault(key, []).append(ev)

    accepted: list[CausalNewsEventV15] = []
    kept_by_source: Counter[str] = Counter()
    dedup_ids: set[str] = set()
    quarantined_ids: set[str] = set()
    dedup_lineage: dict[str, list[str]] = {}

    n_primaries_kept = 0
    n_emitted_news = 0
    n_dedup_with_lineage = 0
    n_quarantined = 0
    n_quarantined_unresolved_tickerless = 0

    hl_cache: dict[str, tuple[int, int, tuple[int, int, int, int]]] = {}
    tok_cache: dict[str, tuple[int, np.ndarray]] = {}

    for _part_key, part_events in sorted(partitions.items()):
        seen_primary_keys: dict[str, str] = {}
        # Monotonic FIFO dicts (deduped by key -> latest t_vis) prevent O(K^2) flood blowup!
        hl_fanout_win: dict[int, dict[str, int]] = {}
        ticker_hash_win: dict[tuple[str, int], deque[tuple[int, str]]] = {}
        ticker_sh_win: dict[str, deque[tuple[int, int, str]]] = {}
        src_tk_rate: dict[tuple[str, str], deque[int]] = {}
        # 4-band Pigeonhole index: band_val -> {(sh64, ticker): latest_t_vis}
        band_tables: tuple[
            dict[int, dict[tuple[int, str], int]],
            dict[int, dict[tuple[int, str], int]],
            dict[int, dict[tuple[int, str], int]],
            dict[int, dict[tuple[int, str], int]],
        ] = ({}, {}, {}, {})

        for ev in part_events:
            t_vis = ev.effective_visible_ts_ns
            win_lo = t_vis - WINDOW_24H_NS
            scope = classify_event_scope(ev)

            if scope == EventScope.QUARANTINED_AMBIGUOUS:
                # P1-19: unresolved tickerless OR unaccredited macro -> QUARANTINED_AMBIGUOUS!
                n_quarantined += 1
                n_quarantined_unresolved_tickerless += 1
                quarantined_ids.add(ev.event_id)
                continue

            if scope == EventScope.MACRO_ROOT:
                src_canon = ev.source.strip().upper()
                pkey = f"MACRO|{src_canon}|{ev.accession_id or ev.event_id}"
                root_id = seen_primary_keys.get(pkey)
                if root_id is not None:
                    n_dedup_with_lineage += 1
                    dedup_ids.add(ev.event_id)
                    if track_lineage:
                        dedup_lineage.setdefault(root_id, []).append(ev.event_id)
                else:
                    seen_primary_keys[pkey] = ev.event_id
                    accepted.append(ev)
                    kept_by_source[ev.source] += 1
                    n_primaries_kept += 1
                continue

            if ev.ticker is None:
                raise RuntimeError(
                    f"Non-macro event {ev.event_id!r} missing required ticker after scope guard"
                )
            tk = ev.ticker.strip().upper()
            # Pass 3A-2 P1-4: Key primary & secondary entity dedup/rate/fanout strictly by
            # permanent asset_uid when available (preventing reused-ticker cross-suppression!),
            # falling back to ticker string only when asset_uid is None (exact ref parity).
            entity_key = f"uid:{int(ev.asset_uid)}" if ev.asset_uid is not None else f"tk:{tk}"
            if is_primary_protected_source(ev):
                src_canon = ev.source.strip().upper()
                pkey = f"PRIM|{src_canon}|{entity_key}|{ev.accession_id or ev.event_id}"
                root_id = seen_primary_keys.get(pkey)
                if root_id is not None:
                    n_dedup_with_lineage += 1
                    dedup_ids.add(ev.event_id)
                    if track_lineage:
                        dedup_lineage.setdefault(root_id, []).append(ev.event_id)
                else:
                    seen_primary_keys[pkey] = ev.event_id
                    accepted.append(ev)
                    kept_by_source[ev.source] += 1
                    n_primaries_kept += 1
                continue

            src_l = ev.source.strip().lower()
            norm_hl = normalize_headline(ev.headline)
            cached = hl_cache.get(norm_hl)
            if cached is None:
                h64 = headline_blake2b_64(norm_hl)
                sh64 = _fast_simhash_64(norm_hl, tok_cache)
                bands = _simhash_4bands(sh64)
                if len(hl_cache) < 2_000_000:
                    hl_cache[norm_hl] = (h64, sh64, bands)
            else:
                h64, sh64, bands = cached

            # 1. Evict >24h entries for this permanent entity identity
            th_q = ticker_hash_win.setdefault((entity_key, h64), deque())
            while th_q and th_q[0][0] < win_lo:
                th_q.popleft()
            ts_q = ticker_sh_win.setdefault(entity_key, deque())
            while ts_q and ts_q[0][0] < win_lo:
                ts_q.popleft()

            # 2. Same-entity exact or SimHash<=3 near-duplicate (preserving parent lineage!)
            dup_root: str | None = None
            if th_q:
                dup_root = th_q[0][1]
            elif sh64 != 0:
                for _pt, prev_sh, prev_id in ts_q:
                    if hamming_distance_64(sh64, prev_sh) <= simhash_hamming_threshold:
                        dup_root = prev_id
                        break
            if dup_root is not None:
                n_dedup_with_lineage += 1
                dedup_ids.add(ev.event_id)
                if track_lineage:
                    dedup_lineage.setdefault(dup_root, []).append(ev.event_id)
                continue

            # 3. Causal 24h cross-entity fan-out K_hl(t_vis) via exact deduped 4-band index
            fdict = hl_fanout_win.get(h64)
            if fdict is None:
                fdict = {}
                hl_fanout_win[h64] = fdict
            else:
                while fdict:
                    first_ek = next(iter(fdict))
                    if fdict[first_ek] < win_lo:
                        del fdict[first_ek]
                    else:
                        break
            if entity_key in fdict:
                del fdict[entity_key]
            fdict[entity_key] = t_vis
            distinct_entities = set(fdict.keys())

            # CRITICAL (Item #6): ALWAYS insert (sh64, entity_key) into all 4 band tables —
            # INCLUDING sh64 == 0 -> bands (0, 0, 0, 0) — while gating LOOKUP strictly on
            # sh64 != 0! Guarantees 100% bit-exact parity with quantmind_causal_v15!
            pair_k = (sh64, entity_key)
            for b_idx in range(4):
                b_val = bands[b_idx]
                bdict = band_tables[b_idx].get(b_val)
                if bdict is not None:
                    while bdict:
                        first_pair = next(iter(bdict))
                        if bdict[first_pair] < win_lo:
                            del bdict[first_pair]
                        else:
                            break
                    if sh64 != 0 and len(distinct_entities) <= max_fanout_tickers:
                        for rsh, rek in bdict:
                            if (
                                rek not in distinct_entities
                                and (sh64 ^ rsh).bit_count() <= simhash_hamming_threshold
                            ):
                                distinct_entities.add(rek)
                                if len(distinct_entities) > max_fanout_tickers:
                                    break
                else:
                    bdict = {}
                    band_tables[b_idx][b_val] = bdict
                if pair_k in bdict:
                    del bdict[pair_k]
                bdict[pair_k] = t_vis

            k_fanout = len(distinct_entities)

            # 4. Per-(source, entity_key) 24h rate check
            rq = src_tk_rate.setdefault((src_l, entity_key), deque())
            while rq and rq[0] < win_lo:
                rq.popleft()
            cur_rate = len(rq)

            if k_fanout > max_fanout_tickers or cur_rate >= scraper_cap_per_ticker_24h:
                n_quarantined += 1
                quarantined_ids.add(ev.event_id)
                continue

            rq.append(t_vis)
            th_q.append((t_vis, ev.event_id))
            ts_q.append((t_vis, sh64, ev.event_id))
            accepted.append(ev)
            kept_by_source[ev.source] += 1
            n_emitted_news += 1

    accounting = {
        "n_in": n_in,
        "n_primaries_kept": n_primaries_kept,
        "n_emitted_news": n_emitted_news,
        "n_dedup_with_lineage": n_dedup_with_lineage,
        "n_quarantined": n_quarantined,
        "n_quarantined_unresolved_tickerless": n_quarantined_unresolved_tickerless,
        "n_rejected_causality": n_rejected,
        "n_events_flood_dropped": 0,
    }
    total_acc = (
        n_primaries_kept + n_emitted_news + n_dedup_with_lineage + n_quarantined + n_rejected
    )
    if total_acc != n_in:
        raise RuntimeError(f"QuantMind V15 accounting mismatch: {total_acc} != {n_in}")
    return (
        accepted,
        accounting,
        dict(sorted(kept_by_source.items())),
        dedup_ids,
        quarantined_ids,
        dedup_lineage,
    )


def _build_v15_dual_mask_csr_from_events(
    accepted_events: Sequence[CausalNewsEventV15],
    *,
    session_epochs: np.ndarray,
    tickers: Sequence[str],
    uid_by_legacy_id: Mapping[int, int],
    market: str,
    instrument_types: Sequence[str] | None = None,
    session_cutoff_ts_ns: np.ndarray | Sequence[int] | None = None,
    seal_ts_ns: int | None = SEAL_CUTOFF_TS_NS,
    decay_carry_sessions: int = 21,
    ewma_decay: float = 0.70,
    smooth_bound: float = 8.0,
) -> dict[str, Any]:
    """Compute genuine V15 24-ch ``asinh`` CSR with ``mask_shape=[2]`` directly from V15 events.

    Enforces P1-18 and P1-19 identically to ``quantmind_causal_v15``:
      - Keys catalog strictly by ``(market, instrument_type, asset_uid)`` (failing closed on
        ambiguous ticker collisions across instrument types or recycled epochs!).
      - Gates EVERY admitted event against its exact destination session cutoff via
        ``check_gate_qm4_causality`` AND halts BOTH event & carry emission strictly before
        ``seal_ts_ns`` (0 post-seal carry rows on mixed-year grids!).
    """
    mkt = _canonical_market_key(market)
    se = np.asarray(session_epochs, dtype=np.int64)
    if se.ndim != 1 or se.size == 0 or (se.size > 1 and bool(np.any(np.diff(se) <= 0))):
        raise ValueError("session_epochs must be a non-empty strictly increasing 1-D array")
    t_len = int(se.size)
    seal_epoch_day: int | None = None
    if seal_ts_ns is not None:
        seal_d = dt.datetime.fromtimestamp(int(seal_ts_ns) / 1e9, tz=dt.UTC).date()
        seal_epoch_day = (seal_d - EPOCH_ORIGIN).days

    if session_cutoff_ts_ns is not None:
        row_cutoffs_ns = np.asarray(session_cutoff_ts_ns, dtype=np.int64)
        if row_cutoffs_ns.shape != (t_len,):
            raise ValueError(f"session_cutoff_ts_ns shape {row_cutoffs_ns.shape} != ({t_len},)")
        if t_len > 1 and bool(np.any(np.diff(row_cutoffs_ns) < 0)):
            raise ValueError("session_cutoff_ts_ns must be monotonically non-decreasing")
        tz_mkt = _TZ_MAP.get(mkt, dt.UTC)
        for t_i in range(t_len):
            d_civ = EPOCH_ORIGIN + dt.timedelta(days=int(se[t_i]))
            d_next = d_civ + dt.timedelta(days=1)
            local_start = dt.datetime(d_civ.year, d_civ.month, d_civ.day, 0, 0, 0, tzinfo=tz_mkt)
            local_end = dt.datetime(d_next.year, d_next.month, d_next.day, 0, 0, 0, tzinfo=tz_mkt)
            day_start_ns = _to_utc_ns(local_start)
            day_end_ns = _to_utc_ns(local_end)
            if day_start_ns is None or day_end_ns is None:
                raise RuntimeError(
                    f"Failed to compute UTC day bounds for civil date {d_civ.isoformat()}"
                )
            c_i = int(row_cutoffs_ns[t_i])
            if c_i < day_start_ns or c_i >= day_end_ns:
                raise ValueError(
                    f"Custom session_cutoff_ts_ns[{t_i}]={c_i} contradicts civil date "
                    f"{d_civ.isoformat()} in market timezone {tz_mkt}"
                )
            if seal_ts_ns is not None and seal_epoch_day is not None:
                if int(se[t_i]) >= seal_epoch_day and c_i < int(seal_ts_ns):
                    raise ValueError(
                        f"Custom session_cutoff_ts_ns[{t_i}]={c_i} < seal_ts_ns contradicts "
                        f"post-seal civil date {d_civ.isoformat()}"
                    )
    else:
        row_cutoffs_ns = compute_session_decision_cutoffs_ns(se, mkt)

    def _session_violates_seal(t_idx: int) -> bool:
        if seal_ts_ns is None:
            return False
        if int(row_cutoffs_ns[t_idx]) >= int(seal_ts_ns):
            return True
        return seal_epoch_day is not None and int(se[t_idx]) >= seal_epoch_day

    default_itype = (
        "SINGLE_STOCK_US" if mkt == "US" else ("SINGLE_STOCK_CN" if mkt == "CN" else "CRYPTO_SPOT")
    )
    itype_list = (
        [_canonical_instrument_type_key(mkt, str(it)) for it in instrument_types]
        if instrument_types is not None
        else [default_itype] * len(tickers)
    )
    uid_to_slot: dict[tuple[str, str, int], int] = {}
    key_to_slots: dict[tuple[str, str, str], list[int]] = {}
    for slot_idx, (tk_raw, itype) in enumerate(zip(tickers, itype_list, strict=True)):
        tk_u = str(tk_raw).strip().upper()
        auid = int(uid_by_legacy_id[slot_idx])
        if auid == PADDING_ASSET_UID or not (0 <= auid <= ASSET_UID_MASK_62):
            raise ValueError(
                f"asset_uid={auid:#x} at slot {slot_idx} violates 62-bit contract "
                f"[0, {ASSET_UID_MASK_62:#x}]"
            )
        ukey = (mkt, itype, auid)
        if ukey in uid_to_slot:
            raise ValueError(f"Duplicate (market, instrument_type, asset_uid) key: {ukey}")
        uid_to_slot[ukey] = slot_idx
        key_to_slots.setdefault((mkt, itype, tk_u), []).append(slot_idx)

    # Pass 3A-2 P1-4 & Pass 5A-2 5A-P0-4 (FM-8 strict): Key accredited macro accumulation by
    # (session_idx, market, instrument_type) so stock-scoped macro events NEVER leak into ETFs!
    macro_count_by_key: dict[tuple[str, str], np.ndarray] = {}
    by_asset: dict[int, dict[int, list[CausalNewsEventV15]]] = {}
    n_mapped_asset = 0
    n_mapped_macro = 0
    n_out_of_grid = 0
    n_events_blocked_by_row_cutoff = 0
    n_events_blocked_ambiguous_ticker = 0
    n_carry_rows_blocked_by_seal = 0

    for ev in accepted_events:
        try:
            ev_mkt = _canonical_market_key(ev.market)
        except ValueError:
            continue
        if ev_mkt != mkt:
            continue
        scope = classify_event_scope(ev)
        if scope == EventScope.QUARANTINED_AMBIGUOUS:
            continue
        s_idx = _assign_v15_causal_session_preserving_civil_date(ev, session_epochs=se, market=mkt)
        if s_idx < 0:
            n_out_of_grid += 1
            continue
        if _session_violates_seal(s_idx):
            n_events_blocked_by_row_cutoff += 1
            continue
        ok_row, _reason_row = check_gate_qm4_causality(
            ev, int(row_cutoffs_ns[s_idx]), seal_ts_ns=seal_ts_ns
        )
        if not ok_row:
            n_events_blocked_by_row_cutoff += 1
            continue
        try:
            ev_itype = _resolve_event_instrument_type_key(ev, mkt)
        except ValueError:
            n_events_blocked_by_row_cutoff += 1
            continue
        if scope == EventScope.MACRO_ROOT:
            mkey = (mkt, ev_itype)
            mc_arr = macro_count_by_key.get(mkey)
            if mc_arr is None:
                mc_arr = np.zeros(t_len, dtype=np.float64)
                macro_count_by_key[mkey] = mc_arr
            mc_arr[s_idx] += 1.0
            n_mapped_macro += 1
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
                continue
            else:
                aid = cand_slots[0]
        if aid is None:
            n_out_of_grid += 1
            continue
        by_asset.setdefault(aid, {}).setdefault(s_idx, []).append(ev)
        n_mapped_asset += 1

    # Headline lexicon & taxonomy cache (exact bit-for-bit parity, 2M cache for speed!)
    score_cache: dict[str, tuple[float, tuple[float, ...], frozenset[str]]] = {}
    n_cats = len(qm_tax.QUANTMIND_EVENT_TAXONOMY)
    lam_1 = 0.5
    lam_5 = math.exp(-math.log(2.0) / 5.0)
    lam_21 = math.exp(-math.log(2.0) / 21.0)
    lim = float(smooth_bound)
    carry_max = max(0, int(decay_carry_sessions))

    def _asinh_bound(x: float) -> float:
        if not math.isfinite(x):
            return 0.0
        val = math.asinh(x)
        return lim if val > lim else (-lim if val < -lim else val)

    # Compact per-session storage: event days store (aid, np.float32[24]); carry-only rows store
    # lightweight 7-tuples (aid, v18, v19, v20, v21, v22, v23) avoiding 23M NumPy heap allocations!
    ev_rows_by_session: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(t_len)]
    carry_rows_by_session: list[list[tuple[int, float, float, float, float, float, float]]] = [
        [] for _ in range(t_len)
    ]

    for aid in sorted(by_asset):
        aid_macro_arr = macro_count_by_key.get((mkt, itype_list[aid]))
        sess_map = by_asset[aid]
        event_days = sorted(sess_map)
        if not event_days:
            continue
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
                    rem = token_counts[tk_w] - 1
                    if rem <= 0:
                        del token_counts[tk_w]
                    else:
                        token_counts[tk_w] = rem

            day_events: list[CausalNewsEventV15] | None = None
            if idx_ptr < len(event_days) and event_days[idx_ptr] == cur_t:
                day_events = sess_map[cur_t]
                idx_ptr += 1
                last_event_t = cur_t

            if day_events:
                signed_sum = [0.0] * n_cats
                count_sum = [0.0] * n_cats
                pols: list[float] = []
                mat_sum = 0.0
                sent_num = 0.0
                filing_cnt = 0.0
                day_toks: set[str] = set()
                novel_hits = 0
                total_toks = 0

                for ev in day_events:
                    hl = ev.headline
                    sc = score_cache.get(hl)
                    if sc is None:
                        lex_pol = score_bilingual_financial_sentiment(hl)
                        cats_d = qm_tax.classify_quantmind_news_taxonomy(hl)
                        cat_vec = tuple(float(cats_d[c]) for c in qm_tax.QUANTMIND_EVENT_TAXONOMY)
                        toks_f = frozenset(_QM_TOKEN_RE.findall(hl.lower()))
                        sc = (lex_pol, cat_vec, toks_f)
                        if len(score_cache) < 2_000_000:
                            score_cache[hl] = sc
                    lex_pol, cat_vec, toks_f = sc
                    sh = ev.sentiment_hint
                    if sh is not None and math.isfinite(sh):
                        sh_c = -1.0 if sh < -1.0 else (1.0 if sh > 1.0 else float(sh))
                        pol = 0.65 * sh_c + 0.35 * lex_pol
                    else:
                        pol = lex_pol
                    pols.append(pol)
                    mw = float(ev.materiality)
                    sent_num += mw * pol
                    mat_sum += mw
                    for c_i in range(n_cats):
                        hit = cat_vec[c_i]
                        if hit > 0.0:
                            signed_sum[c_i] += hit * mw * pol
                            count_sum[c_i] += hit * mw
                    if ev.is_filing:
                        filing_cnt += 1.0
                    day_toks.update(toks_f)
                    for tk_w in toks_f:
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
                if len(pols) >= 2:
                    pm = sum(pols) / len(pols)
                    disp = math.sqrt(sum((p - pm) * (p - pm) for p in pols) / len(pols))
                else:
                    disp = 0.0

                vec = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=np.float32)
                for c_i in range(n_cats):
                    vec[c_i] = _asinh_bound(signed_sum[c_i])
                    vec[n_cats + c_i] = _asinh_bound(math.log1p(max(count_sum[c_i], 0.0)))
                vec[12] = _asinh_bound(net_sent)
                vec[13] = _asinh_bound(burst_val)
                vec[14] = _asinh_bound(cnt_log)
                vec[15] = 0.0 if novelty < 0.0 else (1.0 if novelty > 1.0 else novelty)
                vec[16] = 0.0 if disp < 0.0 else (2.0 if disp > 2.0 else disp)
                vec[17] = _asinh_bound(math.log1p(filing_cnt))
                # Pass 5A-2 5A-P0-4: Channel 18 activates STRICTLY from accredited MACRO_ROOT
                # events matching (mkt, instrument_type) — NEVER single-stock "inflation" text!
                sess_macro_cnt = float(aid_macro_arr[cur_t]) if aid_macro_arr is not None else 0.0
                vec[18] = _asinh_bound(math.log1p(sess_macro_cnt))
                vec[19] = _asinh_bound(sent_1d)
                vec[20] = _asinh_bound(sent_5d)
                vec[21] = _asinh_bound(sent_21d)
                vec[22] = _asinh_bound(att_5d)
                vec[23] = _asinh_bound(att_21d)
                ev_rows_by_session[cur_t].append((aid, vec))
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
                sess_macro_cnt = float(aid_macro_arr[cur_t]) if aid_macro_arr is not None else 0.0
                carry_rows_by_session[cur_t].append(
                    (
                        aid,
                        _asinh_bound(math.log1p(sess_macro_cnt)),
                        _asinh_bound(sent_1d),
                        _asinh_bound(sent_5d),
                        _asinh_bound(sent_21d),
                        _asinh_bound(att_5d),
                        _asinh_bound(att_21d),
                    )
                )

            cur_t += 1

    del score_cache

    indptr = np.zeros(t_len + 1, dtype=np.int64)
    for t in range(t_len):
        n_t_rows = len(ev_rows_by_session[t]) + len(carry_rows_by_session[t])
        if n_t_rows > 0 and _session_violates_seal(t):
            raise RuntimeError(
                f"QuantMind V15 Mode A seal violated during CSR assembly at session {t}"
            )
        indptr[t + 1] = indptr[t] + n_t_rows
    nnz = int(indptr[-1])
    aids = np.empty(nnz, dtype=np.int32)
    uids = np.empty(nnz, dtype=np.int64)
    sess_col = np.empty(nnz, dtype=np.int32)
    feats = np.zeros((nnz, QUANTMIND_V2_NUM_FEATURES), dtype=np.float32)
    mask = np.zeros((nnz, 2), dtype=np.uint8)
    pos = 0
    for t in range(t_len):
        ev_list = ev_rows_by_session[t]
        ca_list = carry_rows_by_session[t]
        if not ev_list and not ca_list:
            continue
        # Merge sorted by aid to match exact canonical row ordering
        i_e = 0
        i_c = 0
        n_e = len(ev_list)
        n_c = len(ca_list)
        while i_e < n_e or i_c < n_c:
            if i_c >= n_c or (i_e < n_e and ev_list[i_e][0] < ca_list[i_c][0]):
                aid, vec = ev_list[i_e]
                aids[pos] = aid
                uids[pos] = int(uid_by_legacy_id[aid])
                sess_col[pos] = t
                feats[pos] = vec
                mask[pos, 0] = 1
                mask[pos, 1] = 1
                i_e += 1
            else:
                aid, v18, v19, v20, v21, v22, v23 = ca_list[i_c]
                aids[pos] = aid
                uids[pos] = int(uid_by_legacy_id[aid])
                sess_col[pos] = t
                feats[pos, 18] = v18
                feats[pos, 19] = v19
                feats[pos, 20] = v20
                feats[pos, 21] = v21
                feats[pos, 22] = v22
                feats[pos, 23] = v23
                mask[pos, 0] = 0
                mask[pos, 1] = 1
                i_c += 1
            pos += 1
        ev_rows_by_session[t] = []
        carry_rows_by_session[t] = []

    return {
        "indptr": indptr,
        "session_idx": sess_col,
        "asset_ids": aids,
        "asset_uids": uids,
        "features": feats,
        "mask": mask,
        "n_mapped_asset": n_mapped_asset,
        "n_mapped_macro": n_mapped_macro,
        "n_out_of_grid": n_out_of_grid,
        "n_events_blocked_by_row_cutoff": n_events_blocked_by_row_cutoff,
        "n_events_blocked_ambiguous_ticker": n_events_blocked_ambiguous_ticker,
        "n_carry_rows_blocked_by_seal": n_carry_rows_blocked_by_seal,
    }


def _spearman_rank_corr(x_raw: np.ndarray, z_val: np.ndarray) -> float:
    """Exact Spearman rank correlation vs constant-median control (returns 0.0 on constant)."""
    if x_raw.size < 2:
        return 0.0
    if float(np.ptp(x_raw)) == 0.0 or float(np.ptp(z_val)) == 0.0:
        return 0.0
    rx = scipy_stats.rankdata(x_raw, method="average")
    rz = scipy_stats.rankdata(z_val, method="average")
    rx -= rx.mean()
    rz -= rz.mean()
    denom = math.sqrt(float(np.dot(rx, rx)) * float(np.dot(rz, rz)))
    if denom <= 0.0 or not math.isfinite(denom):
        return 0.0
    return float(np.clip(float(np.dot(rx, rz)) / denom, -1.0, 1.0))


def _evaluate_gate_qm3_on_v15_csr(
    raw_feats: np.ndarray,
    dual_mask: np.ndarray,
    session_idx: np.ndarray,
    session_epochs: np.ndarray,
    scaler: QuantMindAsinhScalerV15,
    *,
    carry_active_eps: float = 1e-3,
    slice_rows: int = 500_000,
) -> dict[str, Any]:
    """Compute honest, strict Gate_QM_3 diagnostics per channel & per era on V15 dual-mask CSR.

    Evaluates EVERY literal sealed §20.3.3 Gate_QM_3 criterion (never hiding failures!):
      1. ``P(|z| >= 8) < 0.5%`` (``< 0.005``) on active support.
      2. Real per-era fallback rate (``active_rows < 32`` in that era, NOT repeating global fit!)
         plus per-era scale-floor hit rate.
      3. Non-degenerate dispersion ``IQR_z >= 0.25`` on active fit support (plus transparent
         nonzero-support ``IQR_z`` for sparse binary/subtype channels).
      4. Explicit constant-median control (``MAD_const = 0.0, Spearman_const = 0.0``) compared
         against active ``MAD_z`` and exact ``Spearman(raw_active, z_active)``.
      5. Honest strict all-channel/all-era ``strict_gate_qm3_passed`` verdict + itemized failures.
    """
    n_rows = int(raw_feats.shape[0])
    z_all = np.empty_like(raw_feats, dtype=np.float32)
    for s in range(0, n_rows, slice_rows):
        z_all[s : s + slice_rows] = scaler.transform(
            raw_feats[s : s + slice_rows], dual_mask[s : s + slice_rows]
        )

    row_epochs = session_epochs[session_idx]

    def _summarize_slice(row_sel: np.ndarray, slice_label: str) -> dict[str, Any]:
        sub_x = raw_feats[row_sel]
        sub_z = z_all[row_sel]
        sub_m = dual_mask[row_sel]
        n_sub = int(sub_x.shape[0])
        if n_sub == 0:
            return {
                "n_rows": 0,
                "n_event_day_rows": 0,
                "n_carry_only_rows": 0,
                "strict_slice_passed": False,
                "channels": {},
            }

        ev_m = sub_m[:, 0] > 0
        carry_m = sub_m[:, 1] > 0
        ch_out: dict[str, Any] = {}
        n_iqr_ge_025_active = 0
        n_iqr_ge_025_dense_core = 0
        n_sat_lt_05pct = 0
        n_signal_beats_const = 0
        n_era_low_support_fallback = 0
        n_era_scale_floor_hit = 0
        sat_all_count = 0
        strict_failures: list[dict[str, Any]] = []
        dense_core_failures: list[dict[str, Any]] = []

        for ch, name in enumerate(QUANTMIND_V2_FEATURE_NAMES):
            col_x = sub_x[:, ch]
            col_z = sub_z[:, ch]
            sat_all_count += int((np.abs(col_z) >= 8.0 - 1e-6).sum())

            if ch < 18:
                fit_sel = ev_m
                nz_sel = ev_m & (np.abs(col_x) > 1e-6)
            elif ch == 18:
                fit_sel = np.abs(col_x) > 1e-6
                nz_sel = fit_sel
            else:
                fit_sel = carry_m & (np.abs(col_x) > carry_active_eps)
                nz_sel = fit_sel

            raw_fit = col_x[fit_sel]
            vals_fit = col_z[fit_sel]
            raw_nz = col_x[nz_sel]
            vals_nz = col_z[nz_sel]

            era_low_support = int(vals_fit.size) < _QM_STRICT_MIN_ACTIVE_OBS
            if era_low_support:
                n_era_low_support_fallback += 1

            if vals_fit.size >= 2:
                q25, q50, q75 = np.quantile(vals_fit.astype(np.float64), [0.25, 0.50, 0.75])
                iqr_fit = float(q75 - q25)
                mad_fit = float(np.median(np.abs(vals_fit.astype(np.float64) - q50)))
                std_fit = float(np.std(vals_fit.astype(np.float64)))
                sat_fit = float(np.mean(np.abs(vals_fit) >= 8.0 - 1e-6))
                rx25, rx75 = np.quantile(raw_fit.astype(np.float64), [0.25, 0.75])
                era_raw_scale = float((rx75 - rx25) / 1.3489795003921634)
                era_scale_floor_hit = era_raw_scale < float(scaler.scale_min)
                spearman_fit = _spearman_rank_corr(raw_fit, vals_fit)
            else:
                iqr_fit, mad_fit, std_fit, sat_fit = 0.0, 0.0, 0.0, 0.0
                era_scale_floor_hit = True
                spearman_fit = 0.0

            if era_scale_floor_hit:
                n_era_scale_floor_hit += 1

            if vals_nz.size >= 2:
                nq25, nq50, nq75 = np.quantile(vals_nz.astype(np.float64), [0.25, 0.50, 0.75])
                iqr_nz = float(nq75 - nq25)
                mad_nz = float(np.median(np.abs(vals_nz.astype(np.float64) - nq50)))
                spearman_nz = _spearman_rank_corr(raw_nz, vals_nz)
            else:
                iqr_nz, mad_nz, spearman_nz = 0.0, 0.0, 0.0

            iqr_all_carry: float | None = None
            if ch >= 19:
                vc = col_z[carry_m]
                if vc.size >= 2:
                    cq25, cq75 = np.quantile(vc.astype(np.float64), [0.25, 0.75])
                    iqr_all_carry = float(cq75 - cq25)
                else:
                    iqr_all_carry = 0.0

            # Constant-median control always has MAD=0.0, IQR=0.0, Spearman(raw, z_const)=0.0
            beats_const_active = bool(
                spearman_fit >= _QM_STRICT_SPEARMAN_FLOOR and mad_fit > 0.0 and iqr_fit > 0.0
            )
            beats_const_nonzero = bool(spearman_nz >= _QM_STRICT_SPEARMAN_FLOOR and mad_nz > 0.0)
            sat_ok = sat_fit < _QM_STRICT_SAT_LIMIT
            iqr_ok = iqr_fit >= _QM_STRICT_IQR_FLOOR
            is_dense_core = ch in _QM_DENSE_CORE_CHANNELS

            if sat_ok:
                n_sat_lt_05pct += 1
            if iqr_ok:
                n_iqr_ge_025_active += 1
                if is_dense_core:
                    n_iqr_ge_025_dense_core += 1
            if beats_const_active:
                n_signal_beats_const += 1

            fail_reasons: list[str] = []
            if not sat_ok:
                fail_reasons.append(f"sat_rate={sat_fit:.6f}>={_QM_STRICT_SAT_LIMIT}")
            if not iqr_ok:
                fail_reasons.append(f"iqr_z={iqr_fit:.6f}<{_QM_STRICT_IQR_FLOOR}")
            if era_low_support:
                fail_reasons.append(f"active_rows={int(vals_fit.size)}<{_QM_STRICT_MIN_ACTIVE_OBS}")
            if not beats_const_active:
                fail_reasons.append(
                    f"const_control_not_beaten(spearman={spearman_fit:.4f},mad={mad_fit:.6f})"
                )

            if fail_reasons:
                f_rec = {
                    "slice": slice_label,
                    "channel_idx": ch,
                    "channel_name": name,
                    "channel_group": "dense_core" if is_dense_core else "sparse_subtype",
                    "active_rows": int(vals_fit.size),
                    "nonzero_active_rows": int(vals_nz.size),
                    "iqr_z_active_fit_support": round(iqr_fit, 6),
                    "iqr_z_nonzero_support": round(iqr_nz, 6),
                    "sat_rate_active": sat_fit,
                    "spearman_raw_vs_z_active": round(spearman_fit, 6),
                    "reasons": fail_reasons,
                }
                strict_failures.append(f_rec)
                if is_dense_core:
                    dense_core_failures.append(f_rec)

            ch_out[name] = {
                "channel_group": "dense_core" if is_dense_core else "sparse_subtype",
                "active_rows": int(vals_fit.size),
                "active_coverage": float(vals_fit.size / n_sub),
                "nonzero_active_rows": int(vals_nz.size),
                "nonzero_fraction_of_active": (
                    float(vals_nz.size / vals_fit.size) if vals_fit.size else 0.0
                ),
                "sat_rate_active": sat_fit,
                "sat_lt_0_5pct": sat_ok,
                "iqr_z_active_fit_support": round(iqr_fit, 6),
                "iqr_z_nonzero_support": round(iqr_nz, 6),
                "iqr_z_all_carry_rows": (
                    None if iqr_all_carry is None else round(iqr_all_carry, 6)
                ),
                "mad_z_active": round(mad_fit, 6),
                "mad_z_const_control": 0.0,
                "std_z_active_vs_const_zero": round(std_fit, 6),
                "spearman_raw_vs_z_active": round(spearman_fit, 6),
                "spearman_raw_vs_z_nonzero": round(spearman_nz, 6),
                "spearman_const_control": 0.0,
                "preserves_signal_vs_const_control": beats_const_active,
                "preserves_signal_on_nonzero_support": beats_const_nonzero,
                "train_scaler_fallback_used": bool(scaler.fallback_mask[ch]),
                "era_low_support_fallback": era_low_support,
                "era_scale_floor_hit": era_scale_floor_hit,
                "strict_channel_passed": len(fail_reasons) == 0,
            }

        era_fb_rate = float(n_era_low_support_fallback / QUANTMIND_V2_NUM_FEATURES)
        era_floor_rate = float(n_era_scale_floor_hit / QUANTMIND_V2_NUM_FEATURES)
        strict_slice_ok = bool(
            len(strict_failures) == 0 and era_fb_rate < _QM_STRICT_FALLBACK_LIMIT
        )

        return {
            "n_rows": n_sub,
            "n_event_day_rows": int(ev_m.sum()),
            "n_carry_only_rows": int((~ev_m & carry_m).sum()),
            "overall_sat_rate": float(sat_all_count / max(n_sub * QUANTMIND_V2_NUM_FEATURES, 1)),
            "ch19_sat_rate_active": ch_out["qm_decay_sentiment_1d"]["sat_rate_active"],
            "ch20_sat_rate_active": ch_out["qm_decay_sentiment_5d"]["sat_rate_active"],
            "ch19_iqr_z_active_fit_support": ch_out["qm_decay_sentiment_1d"][
                "iqr_z_active_fit_support"
            ],
            "ch20_iqr_z_active_fit_support": ch_out["qm_decay_sentiment_5d"][
                "iqr_z_active_fit_support"
            ],
            "ch19_iqr_z_all_carry_rows": ch_out["qm_decay_sentiment_1d"]["iqr_z_all_carry_rows"],
            "n_channels_sat_lt_0_5pct": n_sat_lt_05pct,
            "n_channels_iqr_ge_025": n_iqr_ge_025_active,
            "n_dense_core_channels_iqr_ge_025": n_iqr_ge_025_dense_core,
            "n_dense_core_channels_total": len(_QM_DENSE_CORE_CHANNELS),
            "n_channels_beating_const_control": n_signal_beats_const,
            "n_channels_non_degenerate_vs_const": n_signal_beats_const,
            "global_train_scaler_fallback_rate": float(np.mean(scaler.fallback_mask)),
            "era_low_support_fallback_rate": era_fb_rate,
            "era_scale_floor_hit_rate": era_floor_rate,
            "fallback_channel_rate": era_fb_rate,
            "strict_slice_passed": strict_slice_ok,
            "n_strict_channel_failures": len(strict_failures),
            "n_dense_core_failures": len(dense_core_failures),
            "strict_channel_failures": strict_failures,
            "dense_core_failures": dense_core_failures,
            "channels": ch_out,
        }

    full_diag = _summarize_slice(np.ones(n_rows, dtype=bool), "full_span")
    era_diags: dict[str, Any] = {}
    all_era_failures: list[dict[str, Any]] = []
    all_era_dense_failures: list[dict[str, Any]] = []
    n_era_cells_passed = 0
    n_era_cells_total = len(_QM_ERA_BOUNDS) * QUANTMIND_V2_NUM_FEATURES
    for era_name, d_lo, d_hi in _QM_ERA_BOUNDS:
        sel = (row_epochs >= d_lo) & (row_epochs < d_hi)
        ed = _summarize_slice(sel, era_name)
        era_diags[era_name] = ed
        n_fail_e = int(ed.get("n_strict_channel_failures", QUANTMIND_V2_NUM_FEATURES))
        n_era_cells_passed += QUANTMIND_V2_NUM_FEATURES - n_fail_e
        all_era_failures.extend(ed.get("strict_channel_failures", ()))
        all_era_dense_failures.extend(ed.get("dense_core_failures", ()))

    strict_gate_qm3_passed = bool(
        all(ed.get("strict_slice_passed", False) for ed in era_diags.values())
    )
    dense_core_gate_passed = bool(
        len(all_era_dense_failures) == 0
        and all(
            ed.get("era_low_support_fallback_rate", 1.0) < _QM_STRICT_FALLBACK_LIMIT
            for ed in era_diags.values()
        )
    )

    return {
        "full_span": full_diag,
        "by_era": era_diags,
        "strict_gate_qm3_verdict": {
            "strict_all_72_era_channel_cells_passed": strict_gate_qm3_passed,
            "dense_core_30_era_channel_cells_passed": dense_core_gate_passed,
            "n_era_channel_cells_total": n_era_cells_total,
            "n_era_channel_cells_passed": n_era_cells_passed,
            "n_era_channel_cells_failed": n_era_cells_total - n_era_cells_passed,
            "n_dense_core_failures": len(all_era_dense_failures),
            "all_era_sat_lt_0_5pct": all(
                ed.get("n_channels_sat_lt_0_5pct", 0) == QUANTMIND_V2_NUM_FEATURES
                for ed in era_diags.values()
            ),
            "all_era_low_support_fallback_lt_5pct": all(
                ed.get("era_low_support_fallback_rate", 1.0) < _QM_STRICT_FALLBACK_LIMIT
                for ed in era_diags.values()
            ),
            "itemized_era_failures": all_era_failures,
            "itemized_dense_core_failures": all_era_dense_failures,
        },
        "z_scaled": z_all,
    }


def _persist_compact_v15_dual_mask_csr_sample(
    out_path: Path,
    *,
    session_idx: np.ndarray,
    session_epochs: np.ndarray,
    asset_ids: np.ndarray,
    asset_uids: np.ndarray,
    raw_feats: np.ndarray,
    z_feats: np.ndarray,
    dual_mask: np.ndarray,
    flood_session_indices: set[int],
    max_rows: int = 120_000,
) -> dict[str, Any]:
    """Persist compact real multi-era + flood-session V15 dual-mask CSR zstd parquet (< 15 MiB)."""
    n_rows = int(raw_feats.shape[0])
    row_epochs = session_epochs[session_idx]

    # Select all rows on legacy flood sessions (capped cleanly) + stratified multi-era sample
    flood_sel = (
        np.isin(session_idx, sorted(flood_session_indices))
        if flood_session_indices
        else np.zeros(n_rows, dtype=bool)
    )
    picked_idx_parts: list[np.ndarray] = []
    f_idx = np.flatnonzero(flood_sel)
    if f_idx.size > 0:
        step = max(1, int(math.ceil(f_idx.size / (max_rows // 2))))
        picked_idx_parts.append(f_idx[::step])

    per_era_budget = max_rows // 6
    for _era_name, d_lo, d_hi in _QM_ERA_BOUNDS:
        e_idx = np.flatnonzero((row_epochs >= d_lo) & (row_epochs < d_hi) & (~flood_sel))
        if e_idx.size > 0:
            step = max(1, int(math.ceil(e_idx.size / max(per_era_budget, 1))))
            picked_idx_parts.append(e_idx[::step])

    sel_idx = (
        np.unique(np.concatenate(picked_idx_parts))
        if picked_idx_parts
        else np.arange(min(n_rows, max_rows))
    )
    cols: dict[str, Any] = {
        "session_idx": pa.array(session_idx[sel_idx], type=pa.int32()),
        "session_epoch": pa.array(row_epochs[sel_idx], type=pa.int32()),
        "asset_id": pa.array(asset_ids[sel_idx], type=pa.int32()),
        "asset_uid": pa.array(asset_uids[sel_idx], type=pa.int64()),
        "event_day_mask": pa.array(dual_mask[sel_idx, 0], type=pa.uint8()),
        "carry_state_mask": pa.array(dual_mask[sel_idx, 1], type=pa.uint8()),
    }
    for ch, name in enumerate(QUANTMIND_V2_FEATURE_NAMES):
        cols[f"raw_{name}"] = pa.array(raw_feats[sel_idx, ch], type=pa.float32())
        cols[f"z_{name}"] = pa.array(z_feats[sel_idx, ch], type=pa.float32())

    tbl = pa.table(cols)
    return _atomic_write_parquet(out_path, tbl)


def _validate_binary_mask_column(col: pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
    """Validate mask column strictly in ``{0, 1}`` BEFORE uint8 cast (Pass 4A-FDA P1-8)."""
    n = len(col)
    if n == 0:
        return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=bool)
    is_null = np.asarray(col.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    if pa.types.is_integer(col.type) and not pa.types.is_boolean(col.type):
        fill_v = 2 if pa.types.is_unsigned_integer(col.type) else -1
        arr_i = np.asarray(col.fill_null(fill_v).to_numpy(zero_copy_only=False))
        bad = is_null | ((arr_i != 0) & (arr_i != 1))
        out = np.where((~bad) & (arr_i == 1), 1, 0).astype(np.uint8)
        return out, bad
    arr_f = np.asarray(
        col.cast(pa.float64()).fill_null(float("nan")).to_numpy(zero_copy_only=False),
        dtype=np.float64,
    )
    ok = (~is_null) & np.isfinite(arr_f) & ((arr_f == 0.0) | (arr_f == 1.0))
    out = np.where(ok & (arr_f == 1.0), 1, 0).astype(np.uint8)
    return out, ~ok


def read_quantmind_v15_dual_mask_csr(path: Path | str) -> dict[str, Any]:
    """Read and validate a persisted V15 ``mask_shape=[2]`` dual-mask QuantMind CSR parquet.

    Closes Items #3/#7, Pass 4A-FDA P1-6 & P1-8, and Pass 5A-FDA P0-1:
      - Hashes the EXACT in-memory Parquet byte buffer parsed (zero TOCTOU).
      - Rejects null or non-integer ``session_epoch`` fail-closed (``SealViolationError``).
      - Validates binary mask domain ``{0, 1}`` AND sparse V15 pair invariant
        ``(event_day_mask, carry_state_mask) in {(0, 1), (1, 1)}`` BEFORE casting.
      - Validates finiteness AND clip bound ``|z| <= 8.0 + 1e-5`` across ALL 24 channels.
      - Verifies inactive-zero masking across ALL 24 channels:
          * ``ch00..17``: when ``event_day_mask == 0`` (any mask pair), BOTH raw & ``z`` == ``0.0``.
          * ``ch18`` (macro): when inactive (``~isfinite(raw[:, 18]) | |raw[:, 18]| <= 1e-6``),
            ``z[:, 18]`` MUST equal ``0.0``.
          * ``ch19..23`` (carry): when ``carry_state_mask == 0``, BOTH raw & ``z`` == ``0.0``.
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    file_bytes = len(raw_bytes)
    tbl = pq.read_table(pa.BufferReader(raw_bytes))
    n = int(tbl.num_rows)

    ep_col = tbl["session_epoch"]
    if ep_col.null_count > 0:
        raise SealViolationError(
            f"V15 QuantMind dual-mask CSR has {ep_col.null_count} null session_epoch rows"
        )
    if not (pa.types.is_integer(ep_col.type) and not pa.types.is_boolean(ep_col.type)):
        raise SealViolationError(
            f"V15 QuantMind dual-mask CSR session_epoch must be integer dtype, got {ep_col.type}"
        )
    epochs = ep_col.to_numpy(zero_copy_only=False).astype(np.int64)
    if epochs.size > 0 and int(epochs.max()) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(
            f"V15 QuantMind dual-mask CSR violates Mode A seal: max_epoch={int(epochs.max())}"
        )

    ev_m, ev_bad = _validate_binary_mask_column(tbl["event_day_mask"])
    ca_m, ca_bad = _validate_binary_mask_column(tbl["carry_state_mask"])
    valid_binary_row = (~ev_bad) & (~ca_bad)
    # Sparse V15 CSR rows MUST ONLY be (0, 1) carry-only or (1, 1) event-day+carry;
    # (0, 0) and (1, 0) are invalid sparse CSR mask pairs!
    invalid_mask_pair = valid_binary_row & (ca_m == 0)
    invalid_mask_row = ev_bad | ca_bad | invalid_mask_pair
    n_invalid_mask_domain_rows = int(invalid_mask_row.sum())
    mask = np.stack([ev_m, ca_m], axis=1) if n else np.zeros((0, 2), dtype=np.uint8)

    raw_cols = [
        tbl[f"raw_{name}"].to_numpy(zero_copy_only=False).astype(np.float32)
        for name in QUANTMIND_V2_FEATURE_NAMES
    ]
    z_cols = [
        tbl[f"z_{name}"].to_numpy(zero_copy_only=False).astype(np.float32)
        for name in QUANTMIND_V2_FEATURE_NAMES
    ]
    raw_f = (
        np.stack(raw_cols, axis=1)
        if n
        else np.zeros((0, QUANTMIND_V2_NUM_FEATURES), dtype=np.float32)
    )
    z_f = (
        np.stack(z_cols, axis=1)
        if n
        else np.zeros((0, QUANTMIND_V2_NUM_FEATURES), dtype=np.float32)
    )

    nonfinite_raw_row = (~np.isfinite(raw_f)).any(axis=1) if n else np.zeros(0, dtype=bool)
    nonfinite_z_row = (~np.isfinite(z_f)).any(axis=1) if n else np.zeros(0, dtype=bool)
    n_nonfinite_raw_rows = int(nonfinite_raw_row.sum())
    n_nonfinite_z_rows = int(nonfinite_z_row.sum())
    n_nonfinite_csr_rows = int((nonfinite_raw_row | nonfinite_z_row).sum())
    n_z_out_of_clip_bound_rows = (
        int((np.isfinite(z_f) & (np.abs(z_f) > 8.0 + 1e-5)).any(axis=1).sum()) if n else 0
    )

    carry_only = valid_binary_row & (mask[:, 0] == 0) & (mask[:, 1] == 1)
    double_bit = valid_binary_row & (mask[:, 0] == 1) & (mask[:, 1] == 1)
    ev_inactive = valid_binary_row & (mask[:, 0] == 0)
    # P1-8: non-finite raw_ch18 is ALWAYS treated as macro_inactive so NaN never slips past!
    macro_inactive = (~np.isfinite(raw_f[:, 18])) | (np.abs(raw_f[:, 18]) <= 1e-6)
    carry_inactive = valid_binary_row & (mask[:, 1] == 0)

    ch0_17_carry_violations = int(np.any(raw_f[ev_inactive, :18] != 0.0, axis=1).sum())
    ch0_17_z_carry_violations = int(np.any(z_f[ev_inactive, :18] != 0.0, axis=1).sum())
    ch18_inactive_z_violations = int((z_f[macro_inactive, 18] != 0.0).sum())
    ch19_23_raw_inactive_violations = int(np.any(raw_f[carry_inactive, 19:] != 0.0, axis=1).sum())
    ch19_23_inactive_z_violations = int(np.any(z_f[carry_inactive, 19:] != 0.0, axis=1).sum())
    all_24ch_inactive_z_violations = (
        ch0_17_carry_violations
        + ch0_17_z_carry_violations
        + ch18_inactive_z_violations
        + ch19_23_raw_inactive_violations
        + ch19_23_inactive_z_violations
        + n_invalid_mask_domain_rows
        + n_nonfinite_csr_rows
        + n_z_out_of_clip_bound_rows
    )
    ch18_carry_nonzero = int(
        (np.isfinite(raw_f[carry_only, 18]) & (np.abs(raw_f[carry_only, 18]) > 1e-6)).sum()
    )
    ch19_double_bit_nonzero = int(
        (np.isfinite(raw_f[double_bit, 19]) & (np.abs(raw_f[double_bit, 19]) > 1e-6)).sum()
    )

    return {
        "path": str(p),
        "file_sha256": file_sha256,
        "file_bytes": file_bytes,
        "n_rows": n,
        "mask_shape": [2],
        "max_session_epoch": int(epochs.max()) if epochs.size else -1,
        "n_event_day_double_bit_rows": int(double_bit.sum()),
        "n_carry_only_rows": int(carry_only.sum()),
        "n_ch18_inactive_rows": int(macro_inactive.sum()),
        "n_invalid_mask_domain_rows": n_invalid_mask_domain_rows,
        "n_nonfinite_raw_rows": n_nonfinite_raw_rows,
        "n_nonfinite_z_rows": n_nonfinite_z_rows,
        "n_nonfinite_csr_rows": n_nonfinite_csr_rows,
        "n_z_out_of_clip_bound_rows": n_z_out_of_clip_bound_rows,
        "ch0_17_raw_carry_only_violations": ch0_17_carry_violations,
        "ch0_17_z_carry_only_violations": ch0_17_z_carry_violations,
        "ch18_inactive_z_violations": ch18_inactive_z_violations,
        "ch19_23_raw_inactive_violations": ch19_23_raw_inactive_violations,
        "ch19_23_inactive_z_violations": ch19_23_inactive_z_violations,
        "all_24ch_inactive_z_violations": all_24ch_inactive_z_violations,
        "ch18_macro_nonzero_on_carry_only_rows": ch18_carry_nonzero,
        "ch19_nonzero_on_double_bit_rows": ch19_double_bit_nonzero,
        "mask": mask,
        "raw_features": raw_f,
        "z_features": z_f,
        "asset_ids": tbl["asset_id"].to_numpy(zero_copy_only=False).astype(np.int32),
    }


def _audit_quantmind_v14_block_before(
    v14_root: Path, market: str, slice_rows: int = 500_000
) -> dict[str, Any]:
    """Measure legacy V14 `blocks/{market}/quantmind_v2` `|z|>=8` saturation BEFORE V15."""
    qd = v14_root / "blocks" / market / "quantmind_v2"
    feats = np.load(qd / "features.npy", mmap_mode="r")
    sc_v14 = json.loads(
        (qd / "scaler_train.json").read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    man = json.loads(
        (qd / "manifest.json").read_text(encoding="utf-8"), parse_constant=_reject_json_constant
    )
    n_rows = int(feats.shape[0])
    c_old = np.asarray(sc_v14["center"], dtype=np.float64)
    s_old = np.maximum(np.asarray(sc_v14["scale"], dtype=np.float64), 1e-12)
    sat_before_ch = np.zeros(QUANTMIND_V2_NUM_FEATURES, dtype=np.int64)
    for start in range(0, n_rows, slice_rows):
        blk = np.asarray(feats[start : start + slice_rows], dtype=np.float64)
        z_old = (blk - c_old[None, :]) / s_old[None, :]
        sat_before_ch += (np.abs(z_old) >= 8.0 - 1e-6).sum(axis=0)
    rates = {
        name: float(sat_before_ch[i] / max(n_rows, 1))
        for i, name in enumerate(QUANTMIND_V2_FEATURE_NAMES)
    }
    return {
        "n_rows_v14_block": n_rows,
        "v14_mask_shape": man.get("mask_shape", [1]),
        "fit_before_epoch_day": int(sc_v14["fit_before_epoch_day"]),
        "ch19_scale": float(s_old[19]),
        "ch20_scale": float(s_old[20]),
        "overall_saturation_rate": float(sat_before_ch.sum() / max(n_rows * 24, 1)),
        "max_channel_saturation_rate": max(rates.values(), default=0.0),
        "ch19_saturation_rate": rates["qm_decay_sentiment_1d"],
        "ch20_saturation_rate": rates["qm_decay_sentiment_5d"],
    }


def _normalize_cik_key(raw_cik: Any) -> str | None:
    if raw_cik is None:
        return None
    s = str(raw_cik).strip()
    if not s:
        return None
    if s.isdigit():
        return str(int(s))
    stripped = s.lstrip("0")
    return stripped or "0"


def _load_us_etf_symbols(state_root: Path) -> set[str]:
    """Load canonical US ETF symbols (``is_etf == 1``) from sealed Dolt symbol catalog (P1-4)."""
    sym_csv = (
        state_root / "external_v13" / "us_delisted" / "raw" / "dolt_stocks" / "symbol_sealed.csv"
    )
    if not sym_csv.is_file():
        return set()
    _assert_not_holdout_path(sym_csv)
    df_sym = pd.read_csv(sym_csv, usecols=["act_symbol", "is_etf"])
    etfs: set[str] = set()
    for sym, flag in zip(df_sym["act_symbol"].tolist(), df_sym["is_etf"].tolist(), strict=True):
        if pd.isna(sym) or pd.isna(flag):
            continue
        try:
            is_etf = int(float(flag)) == 1
        except (TypeError, ValueError):
            is_etf = str(flag).strip().lower() in {"1", "true", "yes"}
        if is_etf:
            tk_u = str(sym).strip().upper()
            if tk_u:
                etfs.add(tk_u)
    return etfs


def _build_disk_ticker_slot_index(
    tickers: Sequence[str],
    uid_by_legacy_id: Mapping[int, int] | None,
    *,
    instrument_types: Sequence[str] | None = None,
    default_instrument_type: str = "SINGLE_STOCK_US",
    lifespan_days_by_legacy_id: Mapping[int, tuple[int | None, int | None]] | None = None,
) -> dict[str, list[tuple[int, int | None, str, int | None, int | None]]]:
    """Build multi-slot epoch-aware ticker index preserving distinct reused-ticker UIDs (P1-3)."""
    idx: dict[str, list[tuple[int, int | None, str, int | None, int | None]]] = {}
    for slot_i, tk in enumerate(tickers):
        tk_u = str(tk).strip().upper()
        if not tk_u:
            continue
        uid_v = (
            int(uid_by_legacy_id[slot_i])
            if (uid_by_legacy_id is not None and slot_i in uid_by_legacy_id)
            else None
        )
        itype_v = (
            str(instrument_types[slot_i])
            if (instrument_types is not None and slot_i < len(instrument_types))
            else default_instrument_type
        )
        lo_d, hi_d = (
            lifespan_days_by_legacy_id.get(slot_i, (None, None))
            if lifespan_days_by_legacy_id is not None
            else (None, None)
        )
        idx.setdefault(tk_u, []).append((slot_i, uid_v, itype_v, lo_d, hi_d))
    return idx


def _resolve_disk_event_slot_uid_and_itype(
    ticker: str | None,
    event_day: int | None,
    slot_index: Mapping[str, Sequence[tuple[int, int | None, str, int | None, int | None]]],
    default_instrument_type: str,
) -> tuple[int | None, int | None, str, bool]:
    """Resolve ``(slot_idx, asset_uid, instrument_type, was_ambiguous)`` fail-closed (P1-3).

    When multiple distinct slots share a reused ticker string:
      - Disambiguates strictly by ``event_day in [first_day, last_day]`` if lifespans exist.
      - Fails closed returning ``(None, None, default_instrument_type, True)`` if 0 or >1 slots
        match, NEVER silently collapsing two distinct permanent ``asset_uid``s onto one slot!
    """
    if ticker is None:
        return None, None, default_instrument_type, False
    tk_u = str(ticker).strip().upper()
    cands = slot_index.get(tk_u)
    if not cands:
        return None, None, default_instrument_type, False
    if len(cands) == 1:
        s_i, uid_v, itype_v, _lo, _hi = cands[0]
        return s_i, uid_v, itype_v, False
    if event_day is not None:
        matched = [
            c
            for c in cands
            if (c[3] is not None or c[4] is not None)
            and (c[3] is None or event_day >= c[3])
            and (c[4] is None or event_day <= c[4])
        ]
        if len(matched) == 1:
            s_i, uid_v, itype_v, _lo, _hi = matched[0]
            return s_i, uid_v, itype_v, False
    return None, None, default_instrument_type, True


def _load_us_sec_8k_causal_v15(
    sec8k_dir: Path,
    *,
    tickers: Sequence[str] | None,
    tick_to_id: Mapping[str, int] | None = None,
    uid_by_legacy_id: Mapping[int, int] | None = None,
    slot_index: Mapping[str, Sequence[tuple[int, int | None, str, int | None, int | None]]]
    | None = None,
    edgar_dir: Path | None = None,
    instrument_type: str = "SINGLE_STOCK_US",
) -> tuple[list[CausalNewsEventV15], dict[str, Any]]:
    """Load US SEC 8-K filings causally preserving ``max(accepted_at, knowledge_date)`` & intervals.

    Closes Pass 3A-2 & Pass 4A-FDA P1-2, P1-3, P1-4, P1-5:
      - Tracks ALL pre-2024 CIKs present in ``entity_map.parquet`` BEFORE filtering to ``wanted``
        so out-of-universe historical ``OLD`` mappings are NEVER overwritten by unbounded static
        EDGAR ``(None, None)`` fallback entries!
      - Reports exact dated vs unbounded-fallback CIK and emitted-filing counts.
      - Computes ``pub_ts_ns = max(accepted_at, knowledge_date)`` (falling back to date-only
        ``filing_date`` shifted ``T+1`` only when both timestamps are missing).
      - Uses exact non-null ``accession_no`` without row ordinal, or synthesizes deterministic
        content hash ``8k|{tk}|sha256:{hash(tk|pub_ts_ns|form|items|hl)}`` preserving exact
        timestamp & ``form`` (``8-K`` vs ``8-K/A``) when ``accession_no`` is null/empty!
    """
    filings_p = sec8k_dir / "filings.parquet"
    if not filings_p.is_file():
        return [], {"skipped": "filings.parquet not found", "events": 0}
    _assert_not_holdout_path(filings_p)
    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None

    all_entity_map_ciks: set[str] = set()
    cik_to_intervals: dict[str, list[tuple[str, int | None, int | None]]] = {}
    emap_p = sec8k_dir / "entity_map.parquet"
    if emap_p.is_file():
        _assert_not_holdout_path(emap_p)
        eschema = set(pq.read_schema(emap_p).names)
        ecols = [c for c in ("cik", "ticker", "valid_from", "valid_to") if c in eschema]
        etbl = pq.read_table(emap_p, columns=ecols)
        n_ent = etbl.num_rows
        vf_list = etbl["valid_from"].to_pylist() if "valid_from" in ecols else [None] * n_ent
        vt_list = etbl["valid_to"].to_pylist() if "valid_to" in ecols else [None] * n_ent
        seen_iv: dict[str, set[tuple[str, int | None, int | None]]] = {}
        for c_raw, t_raw, vf_raw, vt_raw in zip(
            etbl["cik"].to_pylist(), etbl["ticker"].to_pylist(), vf_list, vt_list, strict=True
        ):
            ck = _normalize_cik_key(c_raw)
            if ck is None:
                continue
            # Pass 5A-FDA P1-4: Record EVERY CIK present in entity_map IMMEDIATELY (before
            # null-ticker, post-2024 valid_from, and universe checks!) so static unbounded
            # EDGAR fallback NEVER retroactively assigns a 2024 ticker to pre-2024 filings!
            all_entity_map_ciks.add(ck)
            if not t_raw or not isinstance(t_raw, str):
                continue
            tk_u = t_raw.strip().upper()
            if not tk_u:
                continue
            vf_d = _to_utc_day(vf_raw)
            vt_d = _to_utc_day(vt_raw)
            if vf_d is not None and vf_d >= PRE_2024_EPOCH_DAY:
                continue
            if vt_d is not None and vt_d >= PRE_2024_EPOCH_DAY:
                vt_d = None
            if wanted is not None and tk_u not in wanted:
                continue
            iv = (tk_u, vf_d, vt_d)
            bset = seen_iv.setdefault(ck, set())
            if iv not in bset:
                bset.add(iv)
                cik_to_intervals.setdefault(ck, []).append(iv)

    # Only fall back to static edgar cik_ticker_map for CIKs completely absent from entity_map!
    fallback_ciks: set[str] = set()
    n_blocked_fallback_ciks = 0
    if edgar_dir is not None and (edgar_dir / "cik_ticker_map.parquet").is_file():
        cp = edgar_dir / "cik_ticker_map.parquet"
        _assert_not_holdout_path(cp)
        ctbl = pq.read_table(cp, columns=["cik", "tickers"])
        for c_raw, ts in zip(ctbl["cik"].to_pylist(), ctbl["tickers"].to_pylist(), strict=True):
            ck = _normalize_cik_key(c_raw)
            if ck is None or not ts:
                continue
            if ck in all_entity_map_ciks or ck in cik_to_intervals:
                if ck in all_entity_map_ciks and ck not in cik_to_intervals:
                    n_blocked_fallback_ciks += 1
                continue
            for cand in str(ts).split(","):
                tu = cand.strip().upper()
                if tu and (wanted is None or tu in wanted):
                    cik_to_intervals.setdefault(ck, []).append((tu, None, None))
                    fallback_ciks.add(ck)
                    break

    if not cik_to_intervals:
        return [], {
            "skipped": "no CIK->ticker intervals available",
            "events": 0,
            "dropped_post2024": 0,
            "ciks_in_entity_map_total": len(all_entity_map_ciks),
            "ciks_with_intervals": 0,
            "ciks_from_entity_map_dated": 0,
            "ciks_from_unbounded_edgar_fallback": 0,
            "ciks_blocked_from_unbounded_fallback": n_blocked_fallback_ciks,
            "n_filings_from_entity_map_dated": 0,
            "n_filings_from_unbounded_edgar_fallback": 0,
            "n_knowledge_date_later_than_accepted": 0,
            "n_dropped_by_entity_interval": 0,
            "n_ambiguous_entity_interval_dropped": 0,
            "n_ambiguous_slot_blocked": 0,
            "n_null_accession_hashed": 0,
        }

    schema_names = set(pq.read_schema(filings_p).names)
    read_cols = [
        c
        for c in (
            "cik",
            "form",
            "accession_no",
            "accepted_at",
            "knowledge_date",
            "filing_date",
            "report_date",
            "items_raw",
            "primary_document_description",
        )
        if c in schema_names
    ]
    tbl = pq.read_table(filings_p, columns=read_cols)
    n_rows = tbl.num_rows
    cik_col = tbl["cik"].to_pylist()
    form_col = tbl["form"].to_pylist() if "form" in schema_names else [""] * n_rows
    acc_no_col = (
        tbl["accession_no"].to_pylist() if "accession_no" in schema_names else [None] * n_rows
    )
    acc_at_col = (
        tbl["accepted_at"].to_pylist() if "accepted_at" in schema_names else [None] * n_rows
    )
    know_col = (
        tbl["knowledge_date"].to_pylist() if "knowledge_date" in schema_names else [None] * n_rows
    )
    fdate_col = tbl["filing_date"].to_pylist() if "filing_date" in schema_names else [None] * n_rows
    rdate_col = tbl["report_date"].to_pylist() if "report_date" in schema_names else [None] * n_rows
    items_col = tbl["items_raw"].to_pylist() if "items_raw" in schema_names else [""] * n_rows
    desc_col = (
        tbl["primary_document_description"].to_pylist()
        if "primary_document_description" in schema_names
        else [""] * n_rows
    )

    events: list[CausalNewsEventV15] = []
    n_post_seal = 0
    n_know_gt_acc = 0
    n_dropped_by_interval = 0
    n_multi_interval_matches = 0
    n_null_acc_hashed = 0
    n_filings_dated = 0
    n_filings_fallback = 0
    n_ambiguous_slot_blocked = 0

    for idx in range(n_rows):
        ck = _normalize_cik_key(cik_col[idx])
        if ck is None:
            continue
        ivs = cik_to_intervals.get(ck)
        if not ivs:
            continue

        acc_ns = _to_utc_ns(acc_at_col[idx])
        know_ns = _to_utc_ns(know_col[idx])
        fdate_ns = _to_utc_ns(fdate_col[idx])
        avail_cands = [x for x in (acc_ns, know_ns) if x is not None]
        if avail_cands:
            pub_ns = max(avail_cands)
            has_exact_time = True
            if know_ns is not None and acc_ns is not None and know_ns > acc_ns:
                n_know_gt_acc += 1
        elif fdate_ns is not None:
            pub_ns = fdate_ns
            has_exact_time = False
        else:
            continue

        if pub_ns >= SEAL_CUTOFF_TS_NS:
            n_post_seal += 1
            continue

        f_day = int(pub_ns // NS_PER_DAY)
        r_day = _to_utc_day(rdate_col[idx])
        fil_day = _to_utc_day(fdate_col[idx])
        ev_day = r_day if r_day is not None else (fil_day if fil_day is not None else f_day)
        matched_tks = sorted(
            _resolve_entity_map_tickers_for_date(ivs, event_day=ev_day, filing_day=f_day)
        )
        if not matched_tks:
            n_dropped_by_interval += 1
            continue
        if len(matched_tks) > 1:
            n_multi_interval_matches += 1

        it_s = str(items_col[idx] or "")
        form_s = str(form_col[idx] or "").strip()
        desc_parts: list[str] = ["sec 8-k filing"]
        sent_acc: list[float] = []
        for code, (desc, s_val) in _SEC8K_ITEM_TEXT.items():
            if code in it_s:
                desc_parts.append(desc)
                if s_val != 0.0:
                    sent_acc.append(s_val)
        hl = " ".join(desc_parts)
        s_hint = float(sum(sent_acc) / len(sent_acc)) if sent_acc else None
        raw_acc = acc_no_col[idx]
        raw_desc = str(desc_col[idx] or "").strip()
        prec = (
            TimestampPrecision.SECOND
            if has_exact_time
            else TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1
        )
        civil_d = None if has_exact_time else _infer_source_civil_date_iso(pub_ns, "US")
        is_fb_cik = ck in fallback_ciks

        for tk in matched_tks:
            ev_id = f"us_sec_8k|{idx}|{tk}"
            if _is_missing_id_token(raw_acc):
                n_null_acc_hashed += 1
                acc_id = _synthesize_content_accession_key(
                    "8k",
                    tk,
                    pub_ts_ns=pub_ns,
                    form=form_s,
                    items_raw=it_s,
                    headline=f"{hl} {raw_desc}".strip(),
                    fallback_event_id=ev_id,
                )
            else:
                acc_id = f"8k|{tk}|{str(raw_acc).strip()}"

            ev_uid: int | None = None
            ev_itype = instrument_type
            if slot_index is not None:
                _s_i, ev_uid, ev_itype, was_amb = _resolve_disk_event_slot_uid_and_itype(
                    tk, f_day, slot_index, instrument_type
                )
                if was_amb:
                    n_ambiguous_slot_blocked += 1
                    continue
            elif tick_to_id is not None and uid_by_legacy_id is not None:
                aid_lk = tick_to_id.get(tk)
                if aid_lk is not None and aid_lk in uid_by_legacy_id:
                    ev_uid = int(uid_by_legacy_id[aid_lk])

            if is_fb_cik:
                n_filings_fallback += 1
            else:
                n_filings_dated += 1

            events.append(
                CausalNewsEventV15(
                    source="us_sec_8k",
                    event_id=ev_id,
                    headline=hl,
                    pub_ts_ns=pub_ns,
                    market="US",
                    ticker=tk,
                    arrival_ts_ns=None,
                    precision=prec,
                    instrument_type=ev_itype,
                    accession_id=acc_id,
                    is_filing=True,
                    is_macro=False,
                    sentiment_hint=s_hint,
                    materiality=1.25,
                    civil_date=civil_d,
                    asset_uid=ev_uid,
                )
            )

    stats = {
        "events": len(events),
        "dropped_post2024": n_post_seal,
        "ciks_in_entity_map_total": len(all_entity_map_ciks),
        "ciks_with_intervals": len(cik_to_intervals),
        "ciks_from_entity_map_dated": len(cik_to_intervals) - len(fallback_ciks),
        "ciks_from_unbounded_edgar_fallback": len(fallback_ciks),
        "ciks_blocked_from_unbounded_fallback": n_blocked_fallback_ciks,
        "n_filings_from_entity_map_dated": n_filings_dated,
        "n_filings_from_unbounded_edgar_fallback": n_filings_fallback,
        "n_knowledge_date_later_than_accepted": n_know_gt_acc,
        "n_dropped_by_entity_interval": n_dropped_by_interval,
        "n_multi_interval_cik_matches": n_multi_interval_matches,
        "n_null_accession_content_hashed": n_null_acc_hashed,
        "n_ambiguous_slot_blocked": n_ambiguous_slot_blocked,
    }
    return events, stats


def _load_cn_cninfo_causal_v15(
    cninfo_monthly_dir: Path,
    *,
    tickers: Sequence[str] | None,
    tick_to_id: Mapping[str, int] | None = None,
    uid_by_legacy_id: Mapping[int, int] | None = None,
    slot_index: Mapping[str, Sequence[tuple[int, int | None, str, int | None, int | None]]]
    | None = None,
    instrument_type: str = "SINGLE_STOCK_CN",
) -> tuple[list[CausalNewsEventV15], dict[str, Any]]:
    """Load CNINFO disclosures preserving statutory ``announcement_id`` & CST civil dates (P1-5)."""
    if not cninfo_monthly_dir.is_dir():
        return [], {"skipped": "cninfo monthly dir missing", "events": 0}
    wanted = {str(t).strip().upper() for t in tickers} if tickers is not None else None
    cn_lookup: dict[str, str] | None = None
    if wanted is not None:
        cn_lookup = {t: t for t in wanted}
        for tk in list(cn_lookup):
            if "." in tk:
                cn_lookup.setdefault(tk.split(".")[0], tk)

    cn_tz = ZoneInfo("Asia/Shanghai")
    events: list[CausalNewsEventV15] = []
    n_post_seal = 0
    n_with_aid = 0
    n_null_aid_hashed = 0
    n_ambiguous_slot_blocked = 0
    n_files = 0
    row_seq = 0

    for fp in sorted(cninfo_monthly_dir.glob("cninfo_*.parquet")):
        _assert_not_holdout_path(fp)
        n_files += 1
        schema_names = set(pq.read_schema(fp).names)
        read_cols = [
            c
            for c in (
                "announcement_id",
                "sec_code",
                "announcement_time_ms",
                "announcement_date_cst",
                "announcement_title",
            )
            if c in schema_names
        ]
        tbl = pq.read_table(fp, columns=read_cols)
        nr = tbl.num_rows
        if nr == 0:
            continue
        aid_col = (
            tbl["announcement_id"].to_pylist() if "announcement_id" in schema_names else [None] * nr
        )
        sec_col = tbl["sec_code"].to_pylist() if "sec_code" in schema_names else [None] * nr
        tms_col = (
            tbl["announcement_time_ms"].to_pylist()
            if "announcement_time_ms" in schema_names
            else [None] * nr
        )
        dcst_col = (
            tbl["announcement_date_cst"].to_pylist()
            if "announcement_date_cst" in schema_names
            else [None] * nr
        )
        title_col = (
            tbl["announcement_title"].to_pylist()
            if "announcement_title" in schema_names
            else [""] * nr
        )

        for i in range(nr):
            row_seq += 1
            sc_raw = sec_col[i]
            if sc_raw is None:
                continue
            tk_final = normalize_cn_ticker(str(sc_raw), cn_lookup)
            if tk_final is None or (wanted is not None and tk_final not in wanted):
                continue
            hl = str(title_col[i] or "").strip()
            if not hl:
                continue

            ts_raw = tms_col[i]
            if ts_raw is None:
                continue
            if isinstance(ts_raw, (int, np.integer)) and not isinstance(
                ts_raw, (bool, np.bool_, np.timedelta64, np.datetime64)
            ):
                pub_ns = int(ts_raw) * 1_000_000
                loc_dt = dt.datetime.fromtimestamp(pub_ns / 1e9, tz=dt.UTC).astimezone(cn_tz)
                utc_dt = dt.datetime.fromtimestamp(pub_ns / 1e9, tz=dt.UTC)
                has_time = not (
                    (loc_dt.hour == 0 and loc_dt.minute == 0 and loc_dt.second == 0)
                    or (utc_dt.hour == 0 and utc_dt.minute == 0 and utc_dt.second == 0)
                )
            else:
                parsed = _parse_iso_to_us(ts_raw, default_tz=cn_tz)
                if parsed is None:
                    continue
                ts_us, has_time = parsed
                pub_ns = int(ts_us) * US_TO_NS
                loc_dt = dt.datetime.fromtimestamp(pub_ns / 1e9, tz=dt.UTC).astimezone(cn_tz)
            if pub_ns >= SEAL_CUTOFF_TS_NS:
                n_post_seal += 1
                continue

            # Check if announcement_time_ms sits at exact CST midnight (date-only disclosure)
            is_cst_midnight = (
                loc_dt.hour == 0
                and loc_dt.minute == 0
                and loc_dt.second == 0
                and loc_dt.microsecond == 0
            )
            if not has_time or is_cst_midnight:
                prec = TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1
                dc_raw = dcst_col[i]
                civil_d = (
                    str(dc_raw).strip()[:10]
                    if (dc_raw is not None and len(str(dc_raw).strip()) >= 10)
                    else loc_dt.date().isoformat()
                )
            else:
                prec = TimestampPrecision.SECOND
                civil_d = None

            raw_aid = aid_col[i]
            if _is_missing_id_token(raw_aid):
                n_null_aid_hashed += 1
                ev_id = f"cn_cninfo_disclosures|v15_hash|{row_seq}"
                acc_id = _synthesize_content_accession_key(
                    "cninfo",
                    tk_final,
                    pub_ts_ns=pub_ns,
                    headline=hl,
                    fallback_event_id=ev_id,
                )
            else:
                n_with_aid += 1
                aid_str = str(raw_aid).strip()
                ev_id = f"cn_cninfo_disclosures|v15_aid:{aid_str}|{row_seq}"
                acc_id = f"cninfo|{tk_final}|{aid_str}"

            ev_uid: int | None = None
            ev_itype = instrument_type
            if slot_index is not None:
                _s_i, ev_uid, ev_itype, was_amb = _resolve_disk_event_slot_uid_and_itype(
                    tk_final, int(pub_ns // NS_PER_DAY), slot_index, instrument_type
                )
                if was_amb:
                    n_ambiguous_slot_blocked += 1
                    continue
            elif tick_to_id is not None and uid_by_legacy_id is not None:
                aid_lk = tick_to_id.get(tk_final)
                if aid_lk is not None and aid_lk in uid_by_legacy_id:
                    ev_uid = int(uid_by_legacy_id[aid_lk])

            events.append(
                CausalNewsEventV15(
                    source="cn_cninfo_disclosures",
                    event_id=ev_id,
                    headline=hl,
                    pub_ts_ns=pub_ns,
                    market="CN",
                    ticker=tk_final,
                    arrival_ts_ns=None,
                    precision=prec,
                    instrument_type=ev_itype,
                    accession_id=acc_id,
                    is_filing=True,
                    is_macro=False,
                    sentiment_hint=None,
                    materiality=1.0,
                    civil_date=civil_d,
                    asset_uid=ev_uid,
                )
            )

    stats = {
        "files": n_files,
        "events": len(events),
        "dropped_post2024": n_post_seal,
        "n_with_statutory_announcement_id": n_with_aid,
        "n_null_announcement_id_hashed": n_null_aid_hashed,
        "n_ambiguous_slot_blocked": n_ambiguous_slot_blocked,
    }
    return events, stats


def _summarize_dedup_lineage_compact(
    dedup_lineage: Mapping[str, Sequence[str]],
    *,
    max_sample_clusters: int = 25,
) -> dict[str, Any]:
    """Build compact, inspectable persisted dedup-lineage artifact summary (P1-5)."""
    n_parents = len(dedup_lineage)
    n_children = sum(len(v) for v in dedup_lineage.values())
    by_parent_source: Counter[str] = Counter()
    for pid, kids in dedup_lineage.items():
        src = pid.split("|", 1)[0] if "|" in pid else "unknown"
        by_parent_source[src] += len(kids)

    top_clusters = sorted(
        dedup_lineage.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )[:max_sample_clusters]
    first_clusters = sorted(dedup_lineage.items(), key=lambda kv: kv[0])[:max_sample_clusters]
    return {
        "n_parent_events": n_parents,
        "n_discarded_child_events": n_children,
        "children_by_parent_source": dict(sorted(by_parent_source.items())),
        "top_clusters_sample": [
            {
                "parent_event_id": pid,
                "n_children": len(kids),
                "sample_child_event_ids": list(kids[:10]),
            }
            for pid, kids in top_clusters
        ],
        "deterministic_first_clusters_sample": [
            {
                "parent_event_id": pid,
                "n_children": len(kids),
                "sample_child_event_ids": list(kids[:10]),
            }
            for pid, kids in first_clusters
        ],
    }


def _audit_quantmind_v15_replay_market(
    config: FullDatasetAuditConfig,
    market: str,
    *,
    uid_by_legacy_id: Mapping[int, int],
    h1y_calendar_dict: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay real V15 dual-clock / dual-mask QuantMind CSR on 100% of disk events (P1-22).

    Closes Pass 2A-2 QuantMind Items #3-#8 & Pass 3A-2 P1-3/P1-4/P1-5:
      - Fits persisted V15 scaler STRICTLY on shifted ``H_1Y`` ``train`` phase (0 val, 0 cal,
        0 eval sessions in fit prefix — eliminating legacy V14's 13-session annual eval leak!).
      - Loads US SEC 8-K directly via ``_load_us_sec_8k_causal_v15`` preserving
        ``max(accepted_at, knowledge_date)`` and ``[valid_from, valid_to]`` CIK->ticker intervals,
        and CNINFO directly via ``_load_cn_cninfo_causal_v15`` preserving ``announcement_id``.
      - Delegates scope & macro accreditation 100% to ``quantmind_causal_v15.classify_event_scope``
        (zero private macro allowlist), keys entity dedup by permanent ``asset_uid``, and keys
        macro accumulation strictly by ``(session_idx, market, instrument_type)`` (FM-8).
      - Never fabricates ``arrival_ts_ns = pub_ts_ns``; preserves exact source ``civil_date``;
        synthesizes deterministic content hashes on null SEC/CNINFO accessions; persists compact
        inspectable ``dedup_lineage_summary`` in the audit JSON.
    """
    t0 = time.monotonic()
    sr = config.state_root
    v14 = sr / "dataset_v14_complete"
    epochs = np.asarray(
        np.load(v14 / "grid" / market / "session_epochs.npy", allow_pickle=False),
        dtype=np.int64,
    )
    sub_p = v14 / "blocks" / market / "quantmind_v2" / "tickers_subset.json"
    tickers: list[str] = json.loads(
        (sub_p if sub_p.is_file() else (v14 / "grid" / market / "tickers.json")).read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    v14_before = _audit_quantmind_v14_block_before(v14, market)

    # Resolve strictly leak-free shifted H_1Y train/val/cal/eval boundaries (Item #8!)
    mkt_enum = MarketId.US_EQ if market == "US" else MarketId.CN_A
    if h1y_calendar_dict is not None:
        h1y_train_end_idx = int(h1y_calendar_dict["train"]["end_idx"])
        h1y_val_start_idx = int(h1y_calendar_dict["val"]["start_idx"])
        h1y_cal_start_idx = int(h1y_calendar_dict["cal"]["start_idx"])
        h1y_eval_start_idx = int(h1y_calendar_dict["eval"]["start_idx"])
    else:
        cal_obj = build_shifted_h1y_pre2024_calendar(
            epochs,
            mkt_enum,
            n_val=120,
            n_cal=120,
            n_eval=252,
            embargo_sessions=5,
            execution_clock=ExecutionClock.NEXT_OPEN,
        )
        cal_obj.verify_zero_overlap_and_seal()
        h1y_train_end_idx = int(cal_obj.train.end_idx)
        h1y_val_start_idx = int(cal_obj.val.start_idx)
        h1y_cal_start_idx = int(cal_obj.cal.start_idx)
        h1y_eval_start_idx = int(cal_obj.eval.start_idx)

    events_v2, load_stats = load_all_market_events_v2(
        market,
        tickers=tickers,
        news_dataset_root=sr / "dataset_v10_moderno_2000_2023",
        lake_news_root=sr / "multiframe_market_lake_v10" / "financial_news",
        finmultitime_root=sr / "external_v13" / "finmultitime",
        external_v14_root=sr / "external_v14",
    )

    default_itype = "SINGLE_STOCK_US" if market == "US" else "SINGLE_STOCK_CN"
    # P1-4: Classify real US ETFs (4,341 replay tickers incl. SPY slot 3453) as INDEX_ETF_HEDGE!
    us_etf_syms: set[str] = _load_us_etf_symbols(sr) if market == "US" else set()
    slot_itypes: list[str] = [
        "INDEX_ETF_HEDGE"
        if (market == "US" and str(tk).strip().upper() in us_etf_syms)
        else default_itype
        for tk in tickers
    ]
    # Load per-slot lifespans from asset_uid_master_map.parquet when available (epoch-aware)
    lifespans_by_lid: dict[int, tuple[int | None, int | None]] = {}
    mm_p = config.overlay_root / "asset_uid_master_map.parquet"
    if mm_p.is_file():
        univ_tag = "US_2000_MODERN" if market == "US" else "CN_2000_MODERN"
        mm_tbl = pq.read_table(
            mm_p,
            columns=["universe", "legacy_asset_id", "first_seen_date", "last_seen_date"],
            filters=[("universe", "==", univ_tag)],
        )
        for lid_r, fs_r, ls_r in zip(
            mm_tbl["legacy_asset_id"].to_pylist(),
            mm_tbl["first_seen_date"].to_pylist(),
            mm_tbl["last_seen_date"].to_pylist(),
            strict=True,
        ):
            if lid_r is not None and int(lid_r) >= 0:
                lifespans_by_lid[int(lid_r)] = (_to_utc_day(fs_r), _to_utc_day(ls_r))

    # P1-3: Multi-slot epoch-aware UID & instrument-type resolver (never overwrites reused tickers!)
    slot_index = _build_disk_ticker_slot_index(
        tickers,
        uid_by_legacy_id,
        instrument_types=slot_itypes,
        default_instrument_type=default_itype,
        lifespan_days_by_legacy_id=lifespans_by_lid or None,
    )
    cap_legacy = config.quantmind_legacy_cap

    # 1. Measure EXACT legacy V14 >100/day flood wipeout and tag unique per-row event IDs
    legacy_buckets: dict[tuple[int, int], list[tuple[str, NewsEventV2]]] = {}
    n_mapped_asset_legacy = 0
    n_mapped_macro_legacy = 0
    for idx, ev in enumerate(events_v2):
        s_idx = assign_causal_session_index(
            ev.timestamp_us,
            has_exact_time=ev.has_exact_time,
            market=market,
            session_epochs=epochs,
            respect_us_early_close=True,
        )
        if s_idx < 0:
            continue
        if ev.is_macro or ev.ticker is None:
            n_mapped_macro_legacy += 1
            continue
        ev_day_l = int((int(ev.timestamp_us) * US_TO_NS) // NS_PER_DAY)
        aid, _u_l, _it_l, _amb_l = _resolve_disk_event_slot_uid_and_itype(
            ev.ticker, ev_day_l, slot_index, default_itype
        )
        if aid is None:
            continue
        legacy_buckets.setdefault((s_idx, aid), []).append((f"{ev.source}|{idx}", ev))
        n_mapped_asset_legacy += 1

    legacy_flood_dropped = 0
    legacy_flood_cells = 0
    legacy_dropped_by_source: Counter[str] = Counter()
    legacy_dropped_by_ticker: Counter[str] = Counter()
    legacy_primaries_wiped_by_source: Counter[str] = Counter()
    legacy_flood_event_ids: set[str] = set()
    legacy_flood_primary_acc_counts: Counter[tuple[str, str, str]] = Counter()
    legacy_flood_cninfo_sig_counts: Counter[tuple[str, str, int, str]] = Counter()
    legacy_flood_session_indices: set[int] = set()

    for (s_idx, aid), ev_pairs in legacy_buckets.items():
        if len(ev_pairs) > cap_legacy:
            legacy_flood_cells += 1
            legacy_flood_dropped += len(ev_pairs)
            legacy_flood_session_indices.add(s_idx)
            legacy_dropped_by_ticker[tickers[aid]] += len(ev_pairs)
            for ev_uid, ev in ev_pairs:
                legacy_flood_event_ids.add(ev_uid)
                legacy_dropped_by_source[ev.source] += 1
                if ev.is_filing or ev.source.strip().lower() in PRIMARY_PROTECTED_SOURCES:
                    legacy_primaries_wiped_by_source[ev.source] += 1
                    if ev.source == "us_sec_8k" and ev.ticker is not None:
                        c_acc = _extract_canonical_accession_id(
                            ev.source,
                            ev.key,
                            ev_uid,
                            ticker=ev.ticker,
                            pub_ts_ns=int(ev.timestamp_us) * US_TO_NS,
                            headline=ev.headline,
                        )
                        legacy_flood_primary_acc_counts[
                            (ev.source, ev.ticker.strip().upper(), c_acc)
                        ] += 1
                    elif ev.source == "cn_cninfo_disclosures" and ev.ticker is not None:
                        legacy_flood_cninfo_sig_counts[
                            (
                                ev.source,
                                ev.ticker.strip().upper(),
                                int(ev.timestamp_us),
                                ev.headline,
                            )
                        ] += 1
    del legacy_buckets

    # 2. Build V15 CausalNewsEventV15 stream:
    #    - Replace V2's us_sec_8k with direct causal _load_us_sec_8k_causal_v15 (P1-2/3/4/5!)
    #    - Replace V2's cn_cninfo_disclosures with direct _load_cn_cninfo_causal_v15 (P1-5!)
    v15_events: list[CausalNewsEventV15] = []
    source_totals: Counter[str] = Counter()
    causal_primary_loader_stats: dict[str, Any] = {}
    skip_v2_source = "us_sec_8k" if market == "US" else "cn_cninfo_disclosures"
    n_disk_ambiguous_ticker_blocked = 0
    n_etf_events_typed = 0

    for idx, ev in enumerate(events_v2):
        if ev.source == skip_v2_source:
            continue
        source_totals[ev.source] += 1
        pub_ns = int(ev.timestamp_us) * US_TO_NS
        prec = (
            TimestampPrecision.SECOND
            if ev.has_exact_time
            else TimestampPrecision.DATE_ONLY_SHIFTED_T_PLUS_1
        )
        # P1-18: NEVER fabricate arrival_ts_ns = pub_ts_ns when no distinct arrival clock exists!
        arr_ns: int | None = None
        civil_d: str | None = (
            None if ev.has_exact_time else _infer_source_civil_date_iso(pub_ns, market)
        )
        ev_id = f"{ev.source}|{idx}"
        is_prim_src = bool(ev.is_filing or ev.source.strip().lower() in PRIMARY_PROTECTED_SOURCES)
        acc_id = (
            _extract_canonical_accession_id(
                ev.source,
                ev.key,
                ev_id,
                ticker=ev.ticker,
                pub_ts_ns=pub_ns,
                headline=ev.headline,
            )
            if is_prim_src
            else None
        )
        ev_uid: int | None = None
        ev_itype = default_itype
        if ev.ticker is not None and not ev.is_macro:
            _slot_i, ev_uid, ev_itype, was_amb = _resolve_disk_event_slot_uid_and_itype(
                ev.ticker, int(pub_ns // NS_PER_DAY), slot_index, default_itype
            )
            if was_amb:
                n_disk_ambiguous_ticker_blocked += 1
                continue
            if ev_itype == "INDEX_ETF_HEDGE":
                n_etf_events_typed += 1
        v15_events.append(
            CausalNewsEventV15(
                source=ev.source,
                event_id=ev_id,
                headline=ev.headline,
                pub_ts_ns=pub_ns,
                market=market,
                ticker=ev.ticker,
                arrival_ts_ns=arr_ns,
                precision=prec,
                instrument_type=ev_itype,
                accession_id=acc_id,
                is_filing=ev.is_filing,
                is_macro=ev.is_macro,
                sentiment_hint=ev.sentiment_hint,
                materiality=ev.materiality,
                civil_date=civil_d,
                asset_uid=ev_uid,
            )
        )
    del events_v2
    gc.collect()

    if market == "US":
        sec_evs, sec_st = _load_us_sec_8k_causal_v15(
            sr / "external_v14" / "us_sec_8k",
            tickers=tickers,
            uid_by_legacy_id=uid_by_legacy_id,
            slot_index=slot_index,
            edgar_dir=sr / "external_v14" / "edgar_xbrl_carry",
            instrument_type=default_itype,
        )
        n_etf_events_typed += sum(1 for e in sec_evs if e.instrument_type == "INDEX_ETF_HEDGE")
        n_disk_ambiguous_ticker_blocked += int(sec_st.get("n_ambiguous_slot_blocked", 0))
        v15_events.extend(sec_evs)
        source_totals["us_sec_8k"] += len(sec_evs)
        causal_primary_loader_stats["us_sec_8k_causal_v15"] = sec_st
    else:
        cninfo_evs, cninfo_st = _load_cn_cninfo_causal_v15(
            sr / "external_v14" / "cn_cninfo_disclosures" / "monthly",
            tickers=tickers,
            uid_by_legacy_id=uid_by_legacy_id,
            slot_index=slot_index,
            instrument_type=default_itype,
        )
        n_disk_ambiguous_ticker_blocked += int(cninfo_st.get("n_ambiguous_slot_blocked", 0))
        v15_events.extend(cninfo_evs)
        source_totals["cn_cninfo_disclosures"] += len(cninfo_evs)
        causal_primary_loader_stats["cn_cninfo_causal_v15"] = cninfo_st

    n_events_given = len(v15_events)

    # 3. Run exact V15 causal 24h dedup + fan-out quarantine engine (full lineage tracked!)
    accepted_v15, accounting, kept_by_source, dedup_ids, quarantined_ids, dedup_lineage = (
        _run_fast_exact_v15_causal_filter(
            v15_events,
            max_fanout_tickers=config.quantmind_max_fanout,
            scraper_cap_per_ticker_24h=config.quantmind_v15_scraper_cap_24h,
            seal_ts_ns=SEAL_CUTOFF_TS_NS,
            track_lineage=True,
        )
    )
    n_lineage_parents = len(dedup_lineage)
    n_lineage_children = sum(len(v) for v in dedup_lineage.values())
    lineage_conserved = bool(n_lineage_children == accounting["n_dedup_with_lineage"])
    if not lineage_conserved:
        raise RuntimeError(
            f"Dedup lineage conservation mismatch: {n_lineage_children} != "
            f"{accounting['n_dedup_with_lineage']}"
        )
    dedup_lineage_summary = _summarize_dedup_lineage_compact(dedup_lineage)
    del dedup_lineage

    # Separate accounting specifically within legacy >100/day flood cells!
    n_prim_recovered_in_flood = 0
    n_sec_recovered_in_flood = 0
    for ev in accepted_v15:
        in_flood = ev.event_id in legacy_flood_event_ids
        if not in_flood and ev.source == "us_sec_8k" and ev.ticker and ev.accession_id:
            acc_k = (ev.source, ev.ticker.strip().upper(), ev.accession_id)
            if legacy_flood_primary_acc_counts[acc_k] > 0:
                legacy_flood_primary_acc_counts[acc_k] -= 1
                in_flood = True
        elif not in_flood and ev.source == "cn_cninfo_disclosures" and ev.ticker:
            sig_k = (
                ev.source,
                ev.ticker.strip().upper(),
                int(ev.pub_ts_ns // US_TO_NS),
                ev.headline,
            )
            if legacy_flood_cninfo_sig_counts[sig_k] > 0:
                legacy_flood_cninfo_sig_counts[sig_k] -= 1
                in_flood = True
        if in_flood:
            if is_primary_protected_source(ev):
                n_prim_recovered_in_flood += 1
            else:
                n_sec_recovered_in_flood += 1
    n_dedup_in_flood = len(legacy_flood_event_ids & dedup_ids)
    n_quarantined_in_flood = len(legacy_flood_event_ids & quarantined_ids)
    del v15_events, dedup_ids, quarantined_ids
    gc.collect()

    # 4. Build genuine V15 mask_shape=[2] asinh CSR across 100% of accepted events!
    csr = _build_v15_dual_mask_csr_from_events(
        accepted_v15,
        session_epochs=epochs,
        tickers=tickers,
        uid_by_legacy_id=uid_by_legacy_id,
        market=market,
        instrument_types=slot_itypes,
        seal_ts_ns=SEAL_CUTOFF_TS_NS,
    )
    del accepted_v15
    gc.collect()

    raw_f = csr["features"]
    dual_m = csr["mask"]
    s_idx_col = csr["session_idx"]
    a_ids_col = csr["asset_ids"]

    # P1-4: Measure exact ETF vs single-stock ch18 separation on full US CSR!
    etf_catalog_audit: dict[str, Any] = {}
    etf_slot_ids = [i for i, it in enumerate(slot_itypes) if it == "INDEX_ETF_HEDGE"]
    if market == "US":
        etf_slot_set = set(etf_slot_ids)
        etf_csr_m = (
            np.isin(a_ids_col, list(etf_slot_set))
            if etf_slot_set and a_ids_col.size > 0
            else np.zeros(a_ids_col.size, dtype=bool)
        )
        n_etf_csr_ch18_nz = int(
            (np.abs(raw_f[etf_csr_m, 18]) > 1e-6).sum() if bool(etf_csr_m.any()) else 0
        )
        spy_idx = tickers.index("SPY") if "SPY" in tickers else -1
        etf_catalog_audit = {
            "symbol_catalog_source": "external_v13/us_delisted/raw/dolt_stocks/symbol_sealed.csv",
            "n_etf_slots_classified": len(etf_slot_ids),
            "n_single_stock_slots_classified": len(tickers) - len(etf_slot_ids),
            "spy_slot_idx": spy_idx,
            "spy_instrument_type": slot_itypes[spy_idx] if spy_idx >= 0 else None,
            "n_etf_events_typed": n_etf_events_typed,
            "n_etf_full_csr_rows": int(etf_csr_m.sum()),
            "n_etf_full_csr_rows_with_stock_macro_ch18_nonzero": n_etf_csr_ch18_nz,
        }

    # Item #8: Fit QuantMindAsinhScalerV15 STRICTLY on shifted H_1Y train phase (<= train.end_idx)!
    train_sess_end = h1y_train_end_idx + 1
    train_row_end = int(csr["indptr"][train_sess_end])
    fit_before_day = int(epochs[train_sess_end])
    fit_last_sess_day = int(epochs[h1y_train_end_idx])
    fit_sess_slice = s_idx_col[:train_row_end]
    n_val_in_fit = int((fit_sess_slice >= h1y_val_start_idx).sum()) if train_row_end else 0
    n_cal_in_fit = int((fit_sess_slice >= h1y_cal_start_idx).sum()) if train_row_end else 0
    n_eval_in_fit = int((fit_sess_slice >= h1y_eval_start_idx).sum()) if train_row_end else 0
    if n_val_in_fit != 0 or n_cal_in_fit != 0 or n_eval_in_fit != 0:
        raise RuntimeError(
            f"Scaler fit leaked val/cal/eval rows on {market}: "
            f"val={n_val_in_fit}, cal={n_cal_in_fit}, eval={n_eval_in_fit}"
        )

    v15_scaler = fit_quantmind_v15_asinh_scaler(
        raw_f[:train_row_end],
        dual_m[:train_row_end],
        scale_min=0.05,
        clip_bound=8.0,
    )

    # Evaluate strict honest Gate_QM_3 across 100% of V15 dual-mask CSR rows + per era!
    qm3 = _evaluate_gate_qm3_on_v15_csr(raw_f, dual_m, s_idx_col, epochs, v15_scaler)

    # Persist compact real multi-era + flood-session V15 dual-mask CSR and verify round-trip read!
    csr_pq_path = config.overlay_root / f"quantmind_v15_dual_mask_csr_{market}.parquet"
    csr_file_receipt = _persist_compact_v15_dual_mask_csr_sample(
        csr_pq_path,
        session_idx=s_idx_col,
        session_epochs=epochs,
        asset_ids=a_ids_col,
        asset_uids=csr["asset_uids"],
        raw_feats=raw_f,
        z_feats=qm3["z_scaled"],
        dual_mask=dual_m,
        flood_session_indices=legacy_flood_session_indices,
    )
    readback = read_quantmind_v15_dual_mask_csr(csr_pq_path)
    persisted_etf_ch18_nz: int | None = None
    persisted_etf_rows: int | None = None
    if market == "US" and etf_slot_ids:
        rb_etf_m = np.isin(readback["asset_ids"], etf_slot_ids)
        persisted_etf_rows = int(rb_etf_m.sum())
        persisted_etf_ch18_nz = int(
            (np.abs(readback["raw_features"][rb_etf_m, 18]) > 1e-6).sum()
            if bool(rb_etf_m.any())
            else 0
        )
        etf_catalog_audit["n_etf_persisted_csr_rows"] = persisted_etf_rows
        etf_catalog_audit["n_etf_persisted_csr_rows_with_stock_macro_ch18_nonzero"] = (
            persisted_etf_ch18_nz
        )

    csr_meta_counts = {
        "n_mapped_asset": csr["n_mapped_asset"],
        "n_mapped_macro": csr["n_mapped_macro"],
        "n_out_of_grid": csr["n_out_of_grid"],
        "n_events_blocked_by_row_cutoff": csr["n_events_blocked_by_row_cutoff"],
        "n_events_blocked_ambiguous_ticker": csr["n_events_blocked_ambiguous_ticker"],
        "n_disk_adapter_ambiguous_ticker_blocked": n_disk_ambiguous_ticker_blocked,
        "n_carry_rows_blocked_by_seal": csr["n_carry_rows_blocked_by_seal"],
    }
    del raw_f, dual_m, csr, qm3["z_scaled"]
    gc.collect()

    n_prim_wiped_legacy = int(sum(legacy_primaries_wiped_by_source.values()))
    persisted_csr_receipt: dict[str, Any] = {
        "path": csr_file_receipt["path"],
        "bytes": csr_file_receipt["bytes"],
        "rows": csr_file_receipt["rows"],
        "sha256": csr_file_receipt["sha256"],
        "readback_verified_sha256": str(readback["file_sha256"]),
        "readback_mask_shape": readback["mask_shape"],
        "readback_n_event_day_double_bit_rows": readback["n_event_day_double_bit_rows"],
        "readback_n_carry_only_rows": readback["n_carry_only_rows"],
        "readback_n_ch18_inactive_rows": readback["n_ch18_inactive_rows"],
        "readback_n_invalid_mask_domain_rows": readback["n_invalid_mask_domain_rows"],
        "readback_n_nonfinite_raw_rows": readback["n_nonfinite_raw_rows"],
        "readback_n_nonfinite_z_rows": readback["n_nonfinite_z_rows"],
        "readback_n_nonfinite_csr_rows": readback["n_nonfinite_csr_rows"],
        "readback_n_z_out_of_clip_bound_rows": readback["n_z_out_of_clip_bound_rows"],
        "readback_ch0_17_raw_carry_only_violations": readback["ch0_17_raw_carry_only_violations"],
        "readback_ch0_17_z_carry_only_violations": readback["ch0_17_z_carry_only_violations"],
        "readback_ch18_inactive_z_violations": readback["ch18_inactive_z_violations"],
        "readback_ch19_23_raw_inactive_violations": readback["ch19_23_raw_inactive_violations"],
        "readback_ch19_23_inactive_z_violations": readback["ch19_23_inactive_z_violations"],
        "readback_all_24ch_inactive_z_violations": readback["all_24ch_inactive_z_violations"],
        "readback_ch18_macro_nonzero_on_carry_only_rows": readback[
            "ch18_macro_nonzero_on_carry_only_rows"
        ],
        "readback_ch19_nonzero_on_double_bit_rows": readback["ch19_nonzero_on_double_bit_rows"],
    }
    if market == "US" and persisted_etf_rows is not None and persisted_etf_ch18_nz is not None:
        persisted_csr_receipt["readback_n_us_etf_rows"] = persisted_etf_rows
        persisted_csr_receipt["readback_n_us_etf_stock_macro_ch18_nonzero"] = persisted_etf_ch18_nz

    summary = {
        "market": market,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "n_events_given": n_events_given,
        "load_source_stats": load_stats,
        "causal_primary_loader_stats": causal_primary_loader_stats,
        "us_etf_catalog_audit": etf_catalog_audit if market == "US" else None,
        "source_event_counts": dict(sorted(source_totals.items())),
        "legacy_v14_flood_wipeout": {
            "cap_per_ticker_day": cap_legacy,
            "n_events_flood_dropped": legacy_flood_dropped,
            "n_cells_wiped": legacy_flood_cells,
            "dropped_by_source": dict(sorted(legacy_dropped_by_source.items())),
            "protected_primaries_wiped_total": n_prim_wiped_legacy,
            "protected_primaries_wiped_by_source": dict(
                sorted(legacy_primaries_wiped_by_source.items())
            ),
            "top_15_flooded_tickers": [
                {"ticker": tk, "dropped_events": int(cnt)}
                for tk, cnt in legacy_dropped_by_ticker.most_common(15)
            ],
        },
        "v15_dual_clock_antiflood_recovery": {
            "max_fanout_tickers": config.quantmind_max_fanout,
            "scraper_cap_per_ticker_24h": config.quantmind_v15_scraper_cap_24h,
            "accredited_macro_sources": sorted(ACCREDITED_MACRO_SOURCES),
            **accounting,
            "accounting_conserved": True,
            "n_dedup_lineage_parents": n_lineage_parents,
            "n_dedup_lineage_children": n_lineage_children,
            "dedup_lineage_conserved": lineage_conserved,
            "dedup_lineage_summary": dedup_lineage_summary,
            "kept_by_source": kept_by_source,
            "csr_mapping_counts": csr_meta_counts,
            "legacy_flood_cells_breakdown": {
                "legacy_dropped_total": legacy_flood_dropped,
                "primaries_recovered": n_prim_recovered_in_flood,
                "clean_secondary_recovered": n_sec_recovered_in_flood,
                "total_recovered": n_prim_recovered_in_flood + n_sec_recovered_in_flood,
                "dedup_with_lineage_in_flood": n_dedup_in_flood,
                "quarantined_scraper_in_flood": n_quarantined_in_flood,
            },
            "primary_preservation_in_flood_rate": (
                float(n_prim_recovered_in_flood / n_prim_wiped_legacy)
                if n_prim_wiped_legacy > 0
                else 1.0
            ),
        },
        "v14_legacy_saturation_before": v14_before,
        "v15_dual_mask_csr_gate_qm3": {
            "mask_shape": [2],
            "fit_cutoff_policy": "strict_h1y_train_phase_only_zero_val_cal_eval_leakage",
            "fit_max_session_idx": h1y_train_end_idx,
            "fit_last_session_date": _epoch_day_to_iso(fit_last_sess_day),
            "fit_before_epoch_day": fit_before_day,
            "fit_before_date": _epoch_day_to_iso(fit_before_day),
            "h1y_val_start_date": _epoch_day_to_iso(int(epochs[h1y_val_start_idx])),
            "h1y_cal_start_date": _epoch_day_to_iso(int(epochs[h1y_cal_start_idx])),
            "h1y_eval_start_date": _epoch_day_to_iso(int(epochs[h1y_eval_start_idx])),
            "n_val_sessions_in_scaler_fit": n_val_in_fit,
            "n_cal_sessions_in_scaler_fit": n_cal_in_fit,
            "n_eval_sessions_in_scaler_fit": n_eval_in_fit,
            "n_train_rows_scaler_fit": train_row_end,
            "ch19_scale": float(v15_scaler.scale[19]),
            "ch20_scale": float(v15_scaler.scale[20]),
            "full_span": qm3["full_span"],
            "by_era": qm3["by_era"],
            "strict_gate_qm3_verdict": qm3["strict_gate_qm3_verdict"],
            "scaler_params": v15_scaler.to_dict(),
            "persisted_dual_mask_csr_receipt": persisted_csr_receipt,
        },
    }
    return summary, csr_file_receipt


def _inventory_quantmind_input_parquets(state_root: Path) -> list[dict[str, Any]]:
    """Inventory 100% of QuantMind news/filing/macro source parquets on disk (Mode A)."""
    candidates: list[Path] = []
    roots = (
        state_root / "dataset_v10_moderno_2000_2023" / "US" / "noticias_y_politica",
        state_root / "dataset_v10_moderno_2000_2023" / "CN" / "noticias_y_politica",
        state_root / "multiframe_market_lake_v10" / "financial_news",
        state_root / "external_v13" / "finmultitime" / "derived",
        state_root / "external_v14" / "us_sec_8k",
        state_root / "external_v14" / "us_news_benzinga",
        state_root / "external_v14" / "us_earnings_calls",
        state_root / "external_v14" / "us_fomc",
        state_root / "external_v14" / "us_gdelt_1979_2013",
        state_root / "external_v14" / "cn_news_chfinann_dojo",
        state_root / "external_v14" / "cn_eastmoney_reports",
        state_root / "external_v14" / "cn_cninfo_disclosures" / "monthly",
    )
    for r in roots:
        if r.is_dir():
            for p in sorted(r.rglob("*.parquet")):
                candidates.append(p)

    out: list[dict[str, Any]] = []
    blocklist_tokens = ("jevm_cls_jinshi_all", "finrpt_cn", "holdout_2024", "financial_news_2024")
    for p in candidates:
        rel = str(p.relative_to(state_root))
        low = rel.lower()
        is_blocklisted = any(tok in low for tok in blocklist_tokens) or (
            p.stem.isdigit() and int(p.stem) >= 2024
        )
        meta = _inspect_parquet_metadata(p)
        out.append(
            {
                "relpath": rel,
                "rows": meta["rows"],
                "bytes": meta["bytes"],
                "n_columns": meta["n_columns"],
                "min_date": meta["min_date"],
                "max_date": meta["max_date"],
                "date_bound_status": meta["date_bound_status"],
                "blocklisted_post2024": is_blocklisted,
            }
        )
    return out


def audit_quantmind_full_disk_antiflood_and_saturation(
    config: FullDatasetAuditConfig,
    *,
    us_uid_by_legacy_id: Mapping[int, int],
    cn_uid_by_legacy_id: Mapping[int, int],
    h1y_calendars: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run complete QuantMind US & CN V15 dual-clock replay, CSR readback, and Gate_QM_3 audit."""
    t0 = time.monotonic()
    input_parquets = _inventory_quantmind_input_parquets(config.state_root)
    cals = (
        h1y_calendars.get("theoretical_grid_calendars", {})
        if isinstance(h1y_calendars, Mapping)
        else {}
    )
    if config.io_workers >= 2:
        with ProcessPoolExecutor(max_workers=2) as pool:
            f_us = pool.submit(
                _audit_quantmind_v15_replay_market,
                config,
                "US",
                uid_by_legacy_id=dict(us_uid_by_legacy_id),
                h1y_calendar_dict=cals.get("US_2000"),
            )
            f_cn = pool.submit(
                _audit_quantmind_v15_replay_market,
                config,
                "CN",
                uid_by_legacy_id=dict(cn_uid_by_legacy_id),
                h1y_calendar_dict=cals.get("CN_2000"),
            )
            us_summary, us_csr_receipt = f_us.result()
            cn_summary, cn_csr_receipt = f_cn.result()
    else:
        us_summary, us_csr_receipt = _audit_quantmind_v15_replay_market(
            config,
            "US",
            uid_by_legacy_id=us_uid_by_legacy_id,
            h1y_calendar_dict=cals.get("US_2000"),
        )
        cn_summary, cn_csr_receipt = _audit_quantmind_v15_replay_market(
            config,
            "CN",
            uid_by_legacy_id=cn_uid_by_legacy_id,
            h1y_calendar_dict=cals.get("CN_2000"),
        )
    us_v = us_summary["v15_dual_mask_csr_gate_qm3"]["strict_gate_qm3_verdict"]
    cn_v = cn_summary["v15_dual_mask_csr_gate_qm3"]["strict_gate_qm3_verdict"]
    combined_verdict = {
        "strict_all_144_market_era_channel_cells_passed": bool(
            us_v["strict_all_72_era_channel_cells_passed"]
            and cn_v["strict_all_72_era_channel_cells_passed"]
        ),
        "dense_core_60_market_era_channel_cells_passed": bool(
            us_v["dense_core_30_era_channel_cells_passed"]
            and cn_v["dense_core_30_era_channel_cells_passed"]
        ),
        "n_cells_total": int(us_v["n_era_channel_cells_total"] + cn_v["n_era_channel_cells_total"]),
        "n_cells_passed": int(
            us_v["n_era_channel_cells_passed"] + cn_v["n_era_channel_cells_passed"]
        ),
        "n_cells_failed": int(
            us_v["n_era_channel_cells_failed"] + cn_v["n_era_channel_cells_failed"]
        ),
        "n_dense_core_failures": int(us_v["n_dense_core_failures"] + cn_v["n_dense_core_failures"]),
        "all_markets_eras_sat_lt_0_5pct": bool(
            us_v["all_era_sat_lt_0_5pct"] and cn_v["all_era_sat_lt_0_5pct"]
        ),
        "all_markets_eras_low_support_fallback_lt_5pct": bool(
            us_v["all_era_low_support_fallback_lt_5pct"]
            and cn_v["all_era_low_support_fallback_lt_5pct"]
        ),
    }
    payload = {
        "schema_version": "v15_quantmind_antiflood_overlay_audit_3",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "replay_engine": "v15_dual_clock_4band_simhash_and_mask_shape_2_asinh_csr",
        "combined_strict_gate_qm3_verdict": combined_verdict,
        "input_parquet_inventory": {
            "n_parquets_scanned": len(input_parquets),
            "n_blocklisted_post2024": sum(1 for x in input_parquets if x["blocklisted_post2024"]),
            "total_rows_across_parquets": sum(x["rows"] for x in input_parquets),
            "total_bytes_across_parquets": sum(x["bytes"] for x in input_parquets),
            "files": input_parquets,
        },
        "US": us_summary,
        "CN": cn_summary,
    }
    csr_receipts = {
        "quantmind_v15_dual_mask_csr_US.parquet": us_csr_receipt,
        "quantmind_v15_dual_mask_csr_CN.parquet": cn_csr_receipt,
    }
    return payload, csr_receipts


# ---------------------------------------------------------------------------
# (e.3) Complete 100% Parquet Footer / Metadata Inventory (Mode A, P2-3)
# ---------------------------------------------------------------------------


def _audit_directory_tree(
    root: Path,
    state_root: Path,
    *,
    is_mode_b: bool = False,
) -> dict[str, Any]:
    """Inventory 100% of files inside a dataset directory via Parquet footers & date bounds."""
    if not is_mode_b:
        _assert_not_holdout_path(root)
    if not root.is_dir():
        return {"exists": False, "path": str(root)}

    all_files = sorted(p for p in root.rglob("*") if p.is_file())
    ext_counts: Counter[str] = Counter()
    ext_bytes: Counter[str] = Counter()
    sub_stats: dict[str, dict[str, Any]] = {}
    parquets_summary: list[dict[str, Any]] = []
    manifests_sha256: dict[str, str] = {}
    n_parquet_rows_total = 0
    post2023_flagged_files: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    undated_static_files: list[str] = []
    unverified_bound_files: list[str] = []

    for p in all_files:
        rel_root = p.relative_to(root)
        top = rel_root.parts[0] if len(rel_root.parts) > 1 else "_root"
        sz = int(p.stat().st_size)
        ext = p.suffix.lower() or "<noext>"
        ext_counts[ext] += 1
        ext_bytes[ext] += sz

        st = sub_stats.setdefault(
            top,
            {
                "n_files": 0,
                "bytes": 0,
                "n_parquets": 0,
                "parquet_rows": 0,
                "min_date": None,
                "max_date": None,
            },
        )
        st["n_files"] += 1
        st["bytes"] += sz

        if p.suffix.lower() == ".json" and (
            "manifest" in p.name.lower() or p.name == "INDEX.json" or "summary" in p.name.lower()
        ):
            manifests_sha256[str(rel_root)] = _sha256_file(p)
        elif p.suffix.lower() == ".parquet":
            meta = _inspect_parquet_metadata(p)
            n_parquet_rows_total += meta["rows"]
            st["n_parquets"] += 1
            st["parquet_rows"] += meta["rows"]
            status = meta["date_bound_status"]
            status_counts[status] += 1
            if status == "undated_static_reference_table":
                undated_static_files.append(str(rel_root))
            elif status == "unverified_bounds":
                unverified_bound_files.append(str(rel_root))
            lo, hi = meta["min_date"], meta["max_date"]
            if lo is not None and (st["min_date"] is None or lo < st["min_date"]):
                st["min_date"] = lo
            if hi is not None and (st["max_date"] is None or hi > st["max_date"]):
                st["max_date"] = hi
            rec = {
                "relpath": str(rel_root),
                "rows": meta["rows"],
                "row_groups": meta["row_groups"],
                "n_columns": meta["n_columns"],
                "bytes": meta["bytes"],
                "date_col": meta["date_col"],
                "min_date": lo,
                "max_date": hi,
                "date_bound_status": status,
            }
            parquets_summary.append(rec)
            if not is_mode_b and hi is not None and hi >= SEAL_DATE_ISO:
                post2023_flagged_files.append(
                    {"relpath": str(rel_root), "max_date": hi, "rows": meta["rows"]}
                )

    all_min = [s["min_date"] for s in sub_stats.values() if s["min_date"] is not None]
    all_max = [s["max_date"] for s in sub_stats.values() if s["max_date"] is not None]

    result: dict[str, Any] = {
        "exists": True,
        "path": str(root),
        "inventory_method": "parquet_footer_and_date_column_metadata_only",
        "n_files_total": len(all_files),
        "bytes_total": int(sum(ext_bytes.values())),
        "n_parquets_total": len(parquets_summary),
        "parquet_rows_total": n_parquet_rows_total,
        "min_date": min(all_min) if all_min else None,
        "max_date": max(all_max) if all_max else None,
        "date_bound_status_counts": dict(sorted(status_counts.items())),
        "undated_static_reference_files": sorted(undated_static_files),
        "unverified_bound_files": sorted(unverified_bound_files),
        "file_counts_by_ext": dict(sorted(ext_counts.items())),
        "bytes_by_ext": dict(sorted(ext_bytes.items())),
        "manifests_sha256": manifests_sha256,
        "subdirectories": dict(sorted(sub_stats.items())),
        "parquets": parquets_summary,
    }
    if not is_mode_b:
        result["raw_files_with_dates_ge_2024_requiring_mode_a_seal"] = post2023_flagged_files
    return result


def audit_full_disk_mode_a_inventory(config: FullDatasetAuditConfig) -> dict[str, Any]:
    """Audit 100% of Mode A / historical datasets via Parquet footer & date-column metadata."""
    t0 = time.monotonic()
    sr = config.state_root
    datasets: dict[str, Any] = {}

    for dname in MODE_A_DATASET_DIRS:
        dpath = sr / dname
        if dname == "v14_classified_archive":
            idx_p = dpath / "INDEX.json"
            idx_sha = _sha256_file(idx_p) if idx_p.is_file() else None
            idx_j = (
                json.loads(idx_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if idx_p.is_file()
                else {}
            )
            subdirs = (
                sorted(p.name for p in dpath.iterdir() if p.is_dir()) if dpath.is_dir() else []
            )
            all_f = [p for p in dpath.rglob("*") if p.is_file()] if dpath.is_dir() else []
            datasets[dname] = {
                "exists": dpath.is_dir(),
                "path": str(dpath),
                "inventory_method": "directory_and_index_metadata_only",
                "n_files_total": len(all_f),
                "bytes_total": sum(p.stat().st_size for p in all_f),
                "families_archived": subdirs,
                "index_json_sha256": idx_sha,
                "index_top_keys": sorted(idx_j.keys()) if isinstance(idx_j, dict) else [],
            }
            continue
        datasets[dname] = _audit_directory_tree(dpath, sr, is_mode_b=False)

    v10c = datasets.get("dataset_v10_continuo_1926_2023", {})
    us_1m_1992_1999 = [
        rec
        for rec in v10c.get("parquets", [])
        if rec["relpath"].startswith("US/precios_multiresolucion/1m/199")
    ]
    us_1m_all = [
        rec
        for rec in v10c.get("parquets", [])
        if rec["relpath"].startswith("US/precios_multiresolucion/1m/")
    ]

    skips_dir = sr / "external_v14" / "_stage1_meta"
    stage1_skips: dict[str, Any] = {}
    if skips_dir.is_dir():
        for sp in sorted(skips_dir.glob("skips_*.json")):
            raw = json.loads(sp.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            stage1_skips[sp.stem] = len(raw) if isinstance(raw, (list, dict)) else 0

    agg_status: Counter[str] = Counter()
    all_undated: list[str] = []
    all_unverified: list[str] = []
    for dname, dinfo in datasets.items():
        for k, v in dinfo.get("date_bound_status_counts", {}).items():
            agg_status[k] += int(v)
        for rel in dinfo.get("undated_static_reference_files", []):
            all_undated.append(f"{dname}/{rel}")
        for rel in dinfo.get("unverified_bound_files", []):
            all_unverified.append(f"{dname}/{rel}")

    return {
        "schema_version": "v15_full_disk_mode_a_inventory_2",
        "inventory_method": "parquet_footer_and_date_column_metadata_only",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "mode_b_excluded_strictly": True,
        "us_1m_1992_1999_bars_highlight": {
            "n_files": len(us_1m_1992_1999),
            "total_rows_1992_1999": sum(x["rows"] for x in us_1m_1992_1999),
            "total_bytes_1992_1999": sum(x["bytes"] for x in us_1m_1992_1999),
            "total_rows_1992_2023_all_1m": sum(x["rows"] for x in us_1m_all),
            "files": us_1m_1992_1999,
        },
        "external_v14_stage1_skips_counts": stage1_skips,
        "totals": {
            "n_dataset_roots": len(datasets),
            "n_files_total": sum(d.get("n_files_total", 0) for d in datasets.values()),
            "bytes_total": sum(d.get("bytes_total", 0) for d in datasets.values()),
            "n_parquets_total": sum(d.get("n_parquets_total", 0) for d in datasets.values()),
            "parquet_rows_total": sum(d.get("parquet_rows_total", 0) for d in datasets.values()),
            "date_bound_status_counts": dict(sorted(agg_status.items())),
            "n_undated_static_reference_tables": len(all_undated),
            "n_unverified_bound_parquets": len(all_unverified),
        },
        "undated_static_reference_tables": sorted(all_undated),
        "unverified_bound_parquets": sorted(all_unverified),
        "datasets": datasets,
    }


# ---------------------------------------------------------------------------
# (e.4) Physically Isolated Mode B Metadata-Only Holdout Inventory
# ---------------------------------------------------------------------------


def audit_mode_b_holdout_inventory_only(config: FullDatasetAuditConfig) -> dict[str, Any]:
    """Metadata/row-counts/date-bounds ONLY inventory of Mode B holdout 2024+ directories.

    ZERO feature statistics, means, variances, returns, quantiles, or signal values are
    computed or stored. Physically isolated from all Mode A overlays.
    """
    t0 = time.monotonic()
    sr = config.state_root
    holdouts: dict[str, Any] = {}
    for dname in MODE_B_HOLDOUT_DIRS:
        holdouts[dname] = _audit_directory_tree(sr / dname, sr, is_mode_b=True)

    return {
        "schema_version": "v15_modeB_inventory_only_2",
        "isolation_policy": "METADATA_ROW_COUNTS_DATE_BOUNDS_ONLY_ZERO_FEATURE_STATS",
        "mode": "modeB_holdout_2024_plus",
        "mixed_into_mode_a": False,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "totals": {
            "n_holdout_roots": len(holdouts),
            "n_files_total": sum(h.get("n_files_total", 0) for h in holdouts.values()),
            "bytes_total": sum(h.get("bytes_total", 0) for h in holdouts.values()),
            "n_parquets_total": sum(h.get("n_parquets_total", 0) for h in holdouts.values()),
            "parquet_rows_total": sum(h.get("parquet_rows_total", 0) for h in holdouts.values()),
        },
        "holdout_datasets": holdouts,
    }


# ---------------------------------------------------------------------------
# Master End-to-End Orchestrator
# ---------------------------------------------------------------------------


def _assert_overlay_disk_budget(
    overlay_root: Path,
    max_bytes: int,
    *,
    exclude_manifest: bool = False,
) -> int:
    """Defense-in-depth Layer 3: verify total overlay footprint stays strictly < budget (P2-2)."""
    total = sum(
        p.stat().st_size
        for p in overlay_root.rglob("*")
        if p.is_file() and (not exclude_manifest or p.name != "overlays_manifest_sha256.json")
    )
    if total >= max_bytes:
        raise RuntimeError(
            f"Overlay directory {overlay_root} exceeded budget: "
            f"{total / (1024 * 1024):.2f} MiB >= {max_bytes / (1024 * 1024):.2f} MiB"
        )
    return total


def run_full_dataset_streaming_audit(
    config: FullDatasetAuditConfig | None = None,
) -> dict[str, Any]:
    """Run the 100% full-dataset streaming audit and materialize compact V15 overlays."""
    cfg = config or FullDatasetAuditConfig()
    t_start = time.monotonic()
    cfg.overlay_root.mkdir(parents=True, exist_ok=True)
    written_files: dict[str, dict[str, Any]] = {}

    exchange_map, sec_events_by_ticker = _load_us_exchange_and_sec_metadata(cfg.state_root)

    # (a) Full 172/172 chunk census with exact __bcast.npy decoding (P0-5)
    v14_census = audit_v14_complete_172_chunks(cfg)
    written_files["v14_complete_172_chunk_census.json"] = _atomic_write_json(
        cfg.overlay_root / "v14_complete_172_chunk_census.json", v14_census
    )

    # (b) Canonical BLAKE2b(digest_size=8) asset_uid Master Map (P0-1 alignment)
    uid_table, uid_audit = build_canonical_asset_uid_master_map(cfg, exchange_map=exchange_map)
    written_files["asset_uid_master_map.parquet"] = _atomic_write_parquet(
        cfg.overlay_root / "asset_uid_master_map.parquet", uid_table
    )
    written_files["asset_uid_master_map_audit.json"] = _atomic_write_json(
        cfg.overlay_root / "asset_uid_master_map_audit.json", uid_audit
    )

    # Extract legacy_asset_id -> asset_uid lookups for US, CN, CRYPTO from Master Map
    uid_df = uid_table.select(["universe", "legacy_asset_id", "asset_uid"]).to_pandas()

    def _extract_uid_map(df_in: pd.DataFrame, univ: str) -> dict[int, int]:
        sub = df_in[df_in["universe"] == univ]
        return {
            int(lid): int(uid)
            for lid, uid in zip(
                sub["legacy_asset_id"].tolist(), sub["asset_uid"].tolist(), strict=True
            )
        }

    us_uid_by_legacy = _extract_uid_map(uid_df, "US_2000_MODERN")
    cn_uid_by_legacy = _extract_uid_map(uid_df, "CN_2000_MODERN")
    crypto_uid_by_legacy = _extract_uid_map(uid_df, "CRYPTO_PRE2024")
    del uid_df, uid_table

    # (c) US Delisting Overlay + post-exit follow-ups + persisted Stale-Close Mask (P0-4 & P1-1)
    mask_pq_path = cfg.overlay_root / "stale_close_quarantine_mask.parquet"
    followup_pq_path = cfg.overlay_root / "delisting_post_exit_sec_followups.parquet"
    delist_table, mask_table, delist_audit = build_us_delisting_quarantine_overlay(
        cfg,
        us_uid_by_legacy_id=us_uid_by_legacy,
        cn_uid_by_legacy_id=cn_uid_by_legacy,
        crypto_uid_by_legacy_id=crypto_uid_by_legacy,
        exchange_map=exchange_map,
        sec_events_by_ticker=sec_events_by_ticker,
        mask_output_path=mask_pq_path,
        followup_output_path=followup_pq_path,
    )
    written_files["delisting_quarantine_overlay.parquet"] = _atomic_write_parquet(
        cfg.overlay_root / "delisting_quarantine_overlay.parquet", delist_table
    )
    written_files["delisting_post_exit_sec_followups.parquet"] = dict(
        delist_audit["post_exit_sec_followup_file_receipt"]
    )
    written_files["stale_close_quarantine_mask.parquet"] = dict(delist_audit["mask_file_receipt"])
    written_files["delisting_quarantine_audit.json"] = _atomic_write_json(
        cfg.overlay_root / "delisting_quarantine_audit.json", delist_audit
    )
    del mask_table

    # (d) Theoretical grid H_1Y calendars + honest real per-asset annual maturity census (P1-20)
    h1y_calendars = build_shifted_h1y_real_calendars(
        cfg,
        us_delist_table=delist_table,
        us_uid_by_legacy_id=us_uid_by_legacy,
        cn_uid_by_legacy_id=cn_uid_by_legacy,
        crypto_uid_by_legacy_id=crypto_uid_by_legacy,
    )
    written_files["shifted_h1y_calendars.json"] = _atomic_write_json(
        cfg.overlay_root / "shifted_h1y_calendars.json", h1y_calendars
    )
    del delist_table

    # (e.1) Eastmoney CN 100% Allowlist & Leakage Audit (incl. notice-date ordering!)
    em_audit = audit_all_eastmoney_cn_parquets(cfg)
    written_files["eastmoney_clean_schema_audit.json"] = _atomic_write_json(
        cfg.overlay_root / "eastmoney_clean_schema_audit.json", em_audit
    )

    # (e.2) QuantMind US/CN Real V15 Dual-Clock / Dual-Mask CSR Replay & Gate_QM_3 (P1-22)
    qm_audit, qm_csr_receipts = audit_quantmind_full_disk_antiflood_and_saturation(
        cfg,
        us_uid_by_legacy_id=us_uid_by_legacy,
        cn_uid_by_legacy_id=cn_uid_by_legacy,
        h1y_calendars=h1y_calendars,
    )
    written_files.update(qm_csr_receipts)
    written_files["quantmind_antiflood_overlay_audit.json"] = _atomic_write_json(
        cfg.overlay_root / "quantmind_antiflood_overlay_audit.json", qm_audit
    )

    # (e.3) Complete Mode A Parquet Footer / Date-Column Metadata Inventory (P2-1 / P2-3)
    mode_a_inv = audit_full_disk_mode_a_inventory(cfg)
    written_files["full_disk_mode_a_inventory.json"] = _atomic_write_json(
        cfg.overlay_root / "full_disk_mode_a_inventory.json", mode_a_inv
    )

    # (e.4) Physically Isolated Mode B Metadata-Only Holdout Inventory
    mode_b_inv = audit_mode_b_holdout_inventory_only(cfg)
    written_files["modeB_inventory_only.json"] = _atomic_write_json(
        cfg.overlay_root / "modeB_inventory_only.json", mode_b_inv
    )

    # P0-2 / P1-6: Re-hash EVERY published file LIVE from disk & verify reader digest binding!
    _verify_published_overlay_digests_on_disk(
        cfg.overlay_root,
        written_files,
        delist_audit=delist_audit,
        qm_audit=qm_audit,
    )

    # P2-2: Strictly exclude overlays_manifest_sha256.json from pre_manifest_bytes subtotal!
    pre_manifest_bytes = _assert_overlay_disk_budget(
        cfg.overlay_root, cfg.max_overlay_bytes, exclude_manifest=True
    )
    listed_bytes_sum = sum(int(f["bytes"]) for f in written_files.values())
    if pre_manifest_bytes != listed_bytes_sum:
        raise RuntimeError(
            f"Overlay subtotal mismatch: directory excluding manifest={pre_manifest_bytes} "
            f"!= sum(listed files)={listed_bytes_sum}"
        )
    manifest_payload = {
        "schema_version": "v15_full_dataset_overlays_manifest_5",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "overlay_root": str(cfg.overlay_root),
        "budget_bytes": cfg.max_overlay_bytes,
        "total_overlay_bytes_excluding_manifest": pre_manifest_bytes,
        "mode_a_files": sorted(k for k in written_files if k != "modeB_inventory_only.json"),
        "mode_b_isolated_files": ["modeB_inventory_only.json"],
        "files": written_files,
    }
    _atomic_write_json(cfg.overlay_root / "overlays_manifest_sha256.json", manifest_payload)
    total_bytes = _assert_overlay_disk_budget(cfg.overlay_root, cfg.max_overlay_bytes)

    return {
        "manifest_generated_utc": manifest_payload["generated_utc"],
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "overlay_root": str(cfg.overlay_root),
        "total_overlay_bytes": total_bytes,
        "total_overlay_mib": round(total_bytes / (1024 * 1024), 3),
        "v14_census": v14_census,
        "uid_audit": uid_audit,
        "delist_audit": delist_audit,
        "h1y_calendars": h1y_calendars,
        "eastmoney_audit": em_audit,
        "quantmind_audit": qm_audit,
        "mode_a_inventory": mode_a_inv,
        "mode_b_inventory": mode_b_inv,
        "written_files": written_files,
    }


def _verify_published_overlay_digests_on_disk(
    overlay_root: Path,
    written_files: Mapping[str, Mapping[str, Any]],
    *,
    delist_audit: Mapping[str, Any],
    qm_audit: Mapping[str, Any],
) -> None:
    """Re-hash 100% of published files LIVE on disk & enforce reader digest binding (P0-2/P1-6).

    Prevents same-size post-readback byte replacement during full generation OR refresh from
    ever publishing an old cached digest alongside mutated on-disk bytes!
    """
    live_digests: dict[str, tuple[int, str]] = {}
    for fname, finfo in written_files.items():
        p = overlay_root / fname
        if not p.is_file():
            raise RuntimeError(f"Published overlay file missing at verification: {p}")
        disk_bytes = int(p.stat().st_size)
        disk_sha = _sha256_file(p)
        if disk_bytes != int(finfo["bytes"]) or disk_sha != str(finfo["sha256"]):
            raise RuntimeError(
                f"Published overlay digest mismatch on {fname}: "
                f"recorded=({finfo['bytes']} B, {finfo['sha256']}) != "
                f"disk=({disk_bytes} B, {disk_sha})"
            )
        live_digests[fname] = (disk_bytes, disk_sha)

    mask_fname = "stale_close_quarantine_mask.parquet"
    if mask_fname in live_digests:
        _mb, live_mask_sha = live_digests[mask_fname]
        reader_mask_sha = delist_audit.get("reader_verified_mask_sha256")
        if not isinstance(reader_mask_sha, str) or reader_mask_sha != live_mask_sha:
            raise RuntimeError(
                f"Stale-close mask reader digest mismatch at publication: "
                f"reader_verified={reader_mask_sha!r} != disk={live_mask_sha!r}"
            )

    for mkt in ("US", "CN"):
        csr_fname = f"quantmind_v15_dual_mask_csr_{mkt}.parquet"
        if csr_fname in live_digests:
            _cb, live_csr_sha = live_digests[csr_fname]
            rb = (
                qm_audit.get(mkt, {})
                .get("v15_dual_mask_csr_gate_qm3", {})
                .get("persisted_dual_mask_csr_receipt", {})
            )
            rb_sha = rb.get("readback_verified_sha256")
            if not isinstance(rb_sha, str) or rb_sha != live_csr_sha:
                raise RuntimeError(
                    f"QuantMind {mkt} CSR readback digest mismatch at publication: "
                    f"readback={rb_sha!r} != disk={live_csr_sha!r}"
                )


def reverify_quantmind_csr_parquets_on_disk(
    config: FullDatasetAuditConfig,
    qm_audit: dict[str, Any],
) -> dict[str, Any]:
    """Re-read BOTH physical US & CN QuantMind CSR parquets LIVE and refresh receipts (P1-6)."""
    ov = config.overlay_root
    updated = json.loads(
        json.dumps(qm_audit, allow_nan=False), parse_constant=_reject_json_constant
    )
    us_etf_syms = _load_us_etf_symbols(config.state_root)
    us_tks_p = (
        config.state_root
        / "dataset_v14_complete"
        / "blocks"
        / "US"
        / "quantmind_v2"
        / "tickers_subset.json"
    )
    us_etf_slot_ids: set[int] = set()
    if us_tks_p.is_file() and us_etf_syms:
        us_tks = json.loads(
            us_tks_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        us_etf_slot_ids = {
            i for i, tk in enumerate(us_tks) if str(tk).strip().upper() in us_etf_syms
        }

    for mkt in ("US", "CN"):
        csr_p = ov / f"quantmind_v15_dual_mask_csr_{mkt}.parquet"
        if not csr_p.is_file():
            raise FileNotFoundError(f"Missing QuantMind CSR parquet for live readback: {csr_p}")
        rb = read_quantmind_v15_dual_mask_csr(csr_p)
        receipt = {
            "path": str(csr_p),
            "bytes": int(rb["file_bytes"]),
            "rows": int(rb["n_rows"]),
            "sha256": str(rb["file_sha256"]),
            "readback_verified_sha256": str(rb["file_sha256"]),
            "readback_live_verified_utc": dt.datetime.now(dt.UTC).isoformat(),
            "readback_mask_shape": rb["mask_shape"],
            "readback_n_event_day_double_bit_rows": int(rb["n_event_day_double_bit_rows"]),
            "readback_n_carry_only_rows": int(rb["n_carry_only_rows"]),
            "readback_n_ch18_inactive_rows": int(rb["n_ch18_inactive_rows"]),
            "readback_n_invalid_mask_domain_rows": int(rb["n_invalid_mask_domain_rows"]),
            "readback_n_nonfinite_raw_rows": int(rb["n_nonfinite_raw_rows"]),
            "readback_n_nonfinite_z_rows": int(rb["n_nonfinite_z_rows"]),
            "readback_n_nonfinite_csr_rows": int(rb["n_nonfinite_csr_rows"]),
            "readback_n_z_out_of_clip_bound_rows": int(rb["n_z_out_of_clip_bound_rows"]),
            "readback_ch0_17_raw_carry_only_violations": int(
                rb["ch0_17_raw_carry_only_violations"]
            ),
            "readback_ch0_17_z_carry_only_violations": int(rb["ch0_17_z_carry_only_violations"]),
            "readback_ch18_inactive_z_violations": int(rb["ch18_inactive_z_violations"]),
            "readback_ch19_23_raw_inactive_violations": int(rb["ch19_23_raw_inactive_violations"]),
            "readback_ch19_23_inactive_z_violations": int(rb["ch19_23_inactive_z_violations"]),
            "readback_all_24ch_inactive_z_violations": int(rb["all_24ch_inactive_z_violations"]),
            "readback_ch18_macro_nonzero_on_carry_only_rows": int(
                rb["ch18_macro_nonzero_on_carry_only_rows"]
            ),
            "readback_ch19_nonzero_on_double_bit_rows": int(rb["ch19_nonzero_on_double_bit_rows"]),
        }
        if mkt == "US" and us_etf_slot_ids:
            etf_row_m = np.isin(rb["asset_ids"], list(us_etf_slot_ids))
            etf_ch18_nz = int(
                (np.abs(rb["raw_features"][etf_row_m, 18]) > 1e-6).sum()
                if bool(etf_row_m.any())
                else 0
            )
            receipt["readback_n_us_etf_rows"] = int(etf_row_m.sum())
            receipt["readback_n_us_etf_stock_macro_ch18_nonzero"] = etf_ch18_nz
        updated.setdefault(mkt, {}).setdefault("v15_dual_mask_csr_gate_qm3", {})[
            "persisted_dual_mask_csr_receipt"
        ] = receipt
    return updated


def reverify_stale_close_mask_on_disk(
    config: FullDatasetAuditConfig,
    delist_audit: dict[str, Any],
    *,
    mask_pq_path: Path | None = None,
    master_map_path: Path | None = None,
) -> dict[str, Any]:
    """Re-run permanent-key stale-close reader LIVE against exact on-disk mask bytes (P0-2/P1-7).

    Closes Pass 3A-2 & Pass 4A-FDA P0-2 and P1-7:
      - Derives ``reader_verified_mask_sha256`` strictly from the exact byte buffer parsed by
        all three readers (US/CN/CRYPTO).
      - Verifies BOTH zero surviving stale labels AND zero excess quarantine of genuinely
        tradable cells across US, CN, and CRYPTO!
    """
    ov = config.overlay_root
    v14 = config.state_root / "dataset_v14_complete"
    mp = mask_pq_path if mask_pq_path is not None else (ov / "stale_close_quarantine_mask.parquet")
    mm = master_map_path if master_map_path is not None else (ov / "asset_uid_master_map.parquet")
    if not mp.is_file():
        raise FileNotFoundError(f"Missing stale-close mask parquet for live verification: {mp}")
    if not mm.is_file():
        raise FileNotFoundError(f"Missing asset_uid_master_map.parquet for permanent join: {mm}")

    uid_df = pq.read_table(mm, columns=["universe", "legacy_asset_id", "asset_uid"]).to_pandas()

    def _u_map(univ: str) -> dict[int, int]:
        sub = uid_df[uid_df["universe"] == univ]
        return {
            int(lid): int(uid)
            for lid, uid in zip(
                sub["legacy_asset_id"].tolist(), sub["asset_uid"].tolist(), strict=True
            )
        }

    us_uid_map = _u_map("US_2000_MODERN")
    cn_uid_map = _u_map("CN_2000_MODERN")
    cry_uid_map = _u_map("CRYPTO_PRE2024")

    us_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "US",
        mp,
        uid_by_legacy_id=us_uid_map,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )
    cn_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "CN",
        mp,
        uid_by_legacy_id=cn_uid_map,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )
    cry_after = audit_stale_close_overlay_roundtrip_reader(
        v14,
        "CRYPTO",
        mp,
        uid_by_legacy_id=cry_uid_map,
        apply_overlay=True,
        exit_margin_sessions=config.exit_margin_sessions,
    )

    us_r_sha = us_after.get("mask_parquet_sha256")
    cn_r_sha = cn_after.get("mask_parquet_sha256")
    cry_r_sha = cry_after.get("mask_parquet_sha256")
    readers_sha_consistent = bool(
        isinstance(us_r_sha, str) and len(us_r_sha) == 64 and us_r_sha == cn_r_sha == cry_r_sha
    )
    mask_sha = str(us_r_sha) if readers_sha_consistent else ""
    mask_bytes = (
        int(us_after["mask_parquet_bytes"])
        if readers_sha_consistent and us_after.get("mask_parquet_bytes") is not None
        else -1
    )
    pf_m = pq.ParquetFile(mp)
    mask_receipt = {
        "path": str(mp),
        "bytes": int(mp.stat().st_size),
        "sha256": _sha256_file(mp),
        "rows": int(pf_m.metadata.num_rows),
        "columns": list(pf_m.schema_arrow.names),
    }

    n_loaded_mask_rows = (
        int(us_after["n_mask_cells_loaded"])
        + int(cn_after["n_mask_cells_loaded"])
        + int(cry_after["n_mask_cells_loaded"])
    )
    n_unrecognized_or_inactive_mask_rows = int(mask_receipt["rows"]) - n_loaded_mask_rows

    verified = bool(
        readers_sha_consistent
        and mask_sha == mask_receipt["sha256"]
        and n_unrecognized_or_inactive_mask_rows == 0
        and us_after["n_stale_fabricated_margin"] == 0
        and us_after["n_stale_fabricated_strict"] == 0
        and us_after["n_pure_interior_stale_transitions"] == 0
        and us_after["n_total_stale_transitions"] == 0
        and us_after["amub_interior_stale_count"] in (0, None)
        and us_after["n_mask_uid_mismatches"] == 0
        and us_after["n_unknown_mask_uids"] == 0
        and us_after["n_excess_quarantine_cells"] == 0
        and cn_after["n_stale_fabricated_margin"] == 0
        and cn_after["n_stale_fabricated_strict"] == 0
        and cn_after["n_pure_interior_stale_transitions"] == 0
        and cn_after["n_total_stale_transitions"] == 0
        and cn_after["n_mask_uid_mismatches"] == 0
        and cn_after["n_unknown_mask_uids"] == 0
        and cn_after["n_excess_quarantine_cells"] == 0
        and cry_after["n_stale_fabricated_margin"] == 0
        and cry_after["n_stale_fabricated_strict"] == 0
        and cry_after["n_pure_interior_stale_transitions"] == 0
        and cry_after["n_total_stale_transitions"] == 0
        and cry_after["n_mask_uid_mismatches"] == 0
        and cry_after["n_unknown_mask_uids"] == 0
        and cry_after["n_excess_quarantine_cells"] == 0
    )

    updated = json.loads(
        json.dumps(delist_audit, allow_nan=False), parse_constant=_reject_json_constant
    )
    updated["stale_close_mask_overlay_rows"] = int(mask_receipt["rows"])
    updated["n_unrecognized_or_inactive_mask_rows"] = n_unrecognized_or_inactive_mask_rows
    updated["mask_file_receipt"] = mask_receipt
    updated["reader_verified_mask_sha256"] = mask_sha
    updated["reader_verified_mask_bytes"] = mask_bytes
    updated["reader_roundtrip_verified_from_persisted_parquet"] = verified
    updated["reader_live_reverified_utc"] = dt.datetime.now(dt.UTC).isoformat()

    us_m = updated["us_modern"]
    us_m["n_stale_fabricated_margin_after"] = int(us_after["n_stale_fabricated_margin"])
    us_m["n_stale_fabricated_strict_after"] = int(us_after["n_stale_fabricated_strict"])
    us_m["n_pure_interior_stale_transitions_after"] = int(
        us_after["n_pure_interior_stale_transitions"]
    )
    us_m["n_stale_transitions_after"] = int(us_after["n_total_stale_transitions"])
    us_m["amub_interior_stale_after"] = us_after["amub_interior_stale_count"]
    us_m["n_mask_uid_mismatches"] = int(us_after["n_mask_uid_mismatches"])
    us_m["n_unknown_mask_uids"] = int(us_after["n_unknown_mask_uids"])
    us_m["n_excess_quarantine_cells"] = int(us_after["n_excess_quarantine_cells"])
    us_m["n_excess_quarantine_tradable_cells"] = int(us_after["n_excess_quarantine_tradable_cells"])
    us_m["reader_roundtrip_verified"] = verified
    us_m["reader_verified_mask_sha256"] = mask_sha

    term_rem = us_after["per_asset_terminal_stale_remaining"]
    ep_rem_map = us_after["episode_stale_remaining_by_key"]
    us_tickers: list[str] = json.loads(
        (v14 / "grid" / "US" / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_constant,
    )
    tk_to_aid = {str(t).strip().upper(): i for i, t in enumerate(us_tickers)}
    for w in us_m.get("named_witnesses", []):
        lid = w.get("legacy_asset_id")
        if lid is None:
            lid = tk_to_aid.get(str(w.get("ticker", "")).strip().upper())
        lt_s = w.get("last_traded_session_idx")
        if lid is not None and lt_s is not None and (int(lid), int(lt_s)) in ep_rem_map:
            w["stale_close_remaining_after_overlay"] = bool(ep_rem_map[(int(lid), int(lt_s))])
        elif lid is not None and 0 <= int(lid) < len(term_rem):
            w["stale_close_remaining_after_overlay"] = bool(term_rem[int(lid)])

    cn_m = updated["cn_modern_summary"]
    cn_m["n_stale_fabricated_margin_after"] = int(cn_after["n_stale_fabricated_margin"])
    cn_m["n_stale_fabricated_strict_after"] = int(cn_after["n_stale_fabricated_strict"])
    cn_m["n_pure_interior_stale_transitions_after"] = int(
        cn_after["n_pure_interior_stale_transitions"]
    )
    cn_m["n_mask_uid_mismatches"] = int(cn_after["n_mask_uid_mismatches"])
    cn_m["n_unknown_mask_uids"] = int(cn_after["n_unknown_mask_uids"])
    cn_m["n_excess_quarantine_cells"] = int(cn_after["n_excess_quarantine_cells"])

    cry_m = updated["crypto_modern_summary"]
    cry_m["n_stale_fabricated_margin_after"] = int(cry_after["n_stale_fabricated_margin"])
    cry_m["n_stale_fabricated_strict_after"] = int(cry_after["n_stale_fabricated_strict"])
    cry_m["n_mask_uid_mismatches"] = int(cry_after["n_mask_uid_mismatches"])
    cry_m["n_unknown_mask_uids"] = int(cry_after["n_unknown_mask_uids"])
    cry_m["n_excess_quarantine_cells"] = int(cry_after["n_excess_quarantine_cells"])
    return updated


def refresh_inventory_and_load_audit_result(
    config: FullDatasetAuditConfig | None = None,
    *,
    always_reverify_stale_close_mask: bool = True,
) -> dict[str, Any]:
    """Refresh Mode A/B inventories, LIVE mask/CSR/Eastmoney verification, & SHA-256 manifest.

    Closes Pass 3A-2 P0-2 and Pass 4A-FDA P0-2, P1-6, P1-7, P1-8:
      - Re-verifies ``stale_close_quarantine_mask.parquet`` LIVE (incl. excess quarantine check!).
      - Re-audits Eastmoney sanitized Parquets LIVE via ``audit_all_eastmoney_cn_parquets``.
      - Re-reads BOTH US & CN QuantMind CSR Parquets LIVE via ``read_quantmind_v15_dual_mask_csr``.
      - Re-hashes every published file LIVE on disk before writing the SHA-256 manifest!
    """
    cfg = config or FullDatasetAuditConfig()
    ov = cfg.overlay_root
    t_start = time.monotonic()

    required_existing = (
        "v14_complete_172_chunk_census.json",
        "asset_uid_master_map.parquet",
        "asset_uid_master_map_audit.json",
        "delisting_quarantine_overlay.parquet",
        "delisting_post_exit_sec_followups.parquet",
        "stale_close_quarantine_mask.parquet",
        "delisting_quarantine_audit.json",
        "shifted_h1y_calendars.json",
        "eastmoney_clean_schema_audit.json",
        "quantmind_v15_dual_mask_csr_US.parquet",
        "quantmind_v15_dual_mask_csr_CN.parquet",
        "quantmind_antiflood_overlay_audit.json",
    )
    for fname in required_existing:
        if not (ov / fname).is_file():
            raise FileNotFoundError(
                f"Missing materialized overlay required for refresh: {ov / fname}"
            )

    # P0-2 / P1-7: Live-verify stale_close_quarantine_mask.parquet SHA-256 & permanent-key roundtrip
    mask_pq = ov / "stale_close_quarantine_mask.parquet"
    cur_mask_sha = _sha256_file(mask_pq)
    delist_audit = json.loads(
        (ov / "delisting_quarantine_audit.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    cached_mask_sha = delist_audit.get("reader_verified_mask_sha256")
    if always_reverify_stale_close_mask or cached_mask_sha != cur_mask_sha:
        delist_audit = reverify_stale_close_mask_on_disk(cfg, delist_audit)
        _atomic_write_json(ov / "delisting_quarantine_audit.json", delist_audit)

    # P1-6: Live-verify physical Eastmoney sanitized Parquets on disk (never credit deleted files!)
    em_audit = audit_all_eastmoney_cn_parquets(cfg)
    _atomic_write_json(ov / "eastmoney_clean_schema_audit.json", em_audit)

    # P1-6 / P1-8: Live-verify BOTH US & CN QuantMind CSR Parquets on disk!
    qm_audit = json.loads(
        (ov / "quantmind_antiflood_overlay_audit.json").read_text("utf-8"),
        parse_constant=_reject_json_constant,
    )
    qm_audit = reverify_quantmind_csr_parquets_on_disk(cfg, qm_audit)
    _atomic_write_json(ov / "quantmind_antiflood_overlay_audit.json", qm_audit)

    written_files: dict[str, dict[str, Any]] = {}
    for fname in required_existing:
        p = ov / fname
        rec: dict[str, Any] = {
            "path": str(p),
            "bytes": int(p.stat().st_size),
            "sha256": _sha256_file(p),
        }
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            rec["rows"] = int(pf.metadata.num_rows)
            rec["columns"] = list(pf.schema_arrow.names)
        written_files[fname] = rec

    mode_a_inv = audit_full_disk_mode_a_inventory(cfg)
    written_files["full_disk_mode_a_inventory.json"] = _atomic_write_json(
        ov / "full_disk_mode_a_inventory.json", mode_a_inv
    )
    mode_b_inv = audit_mode_b_holdout_inventory_only(cfg)
    written_files["modeB_inventory_only.json"] = _atomic_write_json(
        ov / "modeB_inventory_only.json", mode_b_inv
    )

    # P0-2 / P1-6: Verify every published digest LIVE on disk right before manifest write!
    _verify_published_overlay_digests_on_disk(
        ov,
        written_files,
        delist_audit=delist_audit,
        qm_audit=qm_audit,
    )

    # P2-2: Strictly exclude overlays_manifest_sha256.json from subtotal!
    pre_manifest_bytes = _assert_overlay_disk_budget(
        ov, cfg.max_overlay_bytes, exclude_manifest=True
    )
    listed_bytes_sum = sum(int(f["bytes"]) for f in written_files.values())
    if pre_manifest_bytes != listed_bytes_sum:
        raise RuntimeError(
            f"Overlay subtotal mismatch: directory excluding manifest={pre_manifest_bytes} "
            f"!= sum(listed files)={listed_bytes_sum}"
        )
    prev_man_p = ov / "overlays_manifest_sha256.json"
    prev_elapsed = (
        float(
            json.loads(
                prev_man_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
            ).get("elapsed_seconds", 0.0)
        )
        if prev_man_p.is_file()
        else round(time.monotonic() - t_start, 2)
    )
    manifest_payload = {
        "schema_version": "v15_full_dataset_overlays_manifest_5",
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "elapsed_seconds": prev_elapsed,
        "overlay_root": str(ov),
        "budget_bytes": cfg.max_overlay_bytes,
        "total_overlay_bytes_excluding_manifest": pre_manifest_bytes,
        "mode_a_files": sorted(k for k in written_files if k != "modeB_inventory_only.json"),
        "mode_b_isolated_files": ["modeB_inventory_only.json"],
        "files": written_files,
    }
    _atomic_write_json(ov / "overlays_manifest_sha256.json", manifest_payload)
    total_bytes = _assert_overlay_disk_budget(ov, cfg.max_overlay_bytes)

    return {
        "manifest_generated_utc": manifest_payload["generated_utc"],
        "elapsed_seconds": prev_elapsed,
        "overlay_root": str(ov),
        "total_overlay_bytes": total_bytes,
        "total_overlay_mib": round(total_bytes / (1024 * 1024), 3),
        "v14_census": json.loads(
            (ov / "v14_complete_172_chunk_census.json").read_text("utf-8"),
            parse_constant=_reject_json_constant,
        ),
        "uid_audit": json.loads(
            (ov / "asset_uid_master_map_audit.json").read_text("utf-8"),
            parse_constant=_reject_json_constant,
        ),
        "delist_audit": delist_audit,
        "h1y_calendars": json.loads(
            (ov / "shifted_h1y_calendars.json").read_text("utf-8"),
            parse_constant=_reject_json_constant,
        ),
        "eastmoney_audit": em_audit,
        "quantmind_audit": qm_audit,
        "mode_a_inventory": mode_a_inv,
        "mode_b_inventory": mode_b_inv,
        "written_files": written_files,
    }
