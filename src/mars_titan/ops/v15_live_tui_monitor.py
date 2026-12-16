#!/usr/bin/env python3
"""MARS-TITAN V15 — Zero-Overhead Out-of-Process Live TUI & Local Trackio Monitor.

Strictly additive monitoring companion (`#1394` Tier-1 pack):
  - Runs 100% out-of-process tailing `V15HyperProfiler` `.jsonl` / summary `.json`,
    `g4_runs/` epoch telemetry streams, and local Mode-A Blackwell campaign JSONs
    (`0.0%` GPU training-loop overhead, `0` top-level `torch` imports, `0` direct `orjson`).
  - Displays core financial & plasticity health signals:
    `MSE`, `CRPS`, `FP`, `RankIC`, `OOS R2`, `r_eff_pr`, `dormant%`, `grad_snr`,
    `VRAM (MiB)`, `SM%`, Top-K profiler bottleneck spans, and structured anomaly ledger.
  - Bridges parsed telemetry locally into `trackio` SQLite storage (`server_url=None`,
    zero cloud/network traffic) and exposes SQL querying over local SQLite/DuckDB.
  - Provides both a live reactive `Textual` TUI (`V15LiveMonitorApp`) and a deterministic
    headless `--once` (`Rich` table or RFC-8259 `--json`) snapshot CLI for CI/tests.

STRICT HYGIENE:
  - Fail-closed rejection of Mode-B / EVAL / Reserve / banned-source paths (`MonitorSealError`).
  - Zero bare `assert` statements; explicit typed exceptions everywhere.
  - Uses Python stdlib `json` exclusively (mitigates transitive `orjson` advisories).
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
import time
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, NoReturn

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from textual.app import App, ComposeResult
from textual.containers import Vertical
from textual.widgets import DataTable, Footer, Header, Static


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


# ---------------------------------------------------------------------------
# Governance Seals & Exceptions
# ---------------------------------------------------------------------------

MODE_A_MAX_EPOCH_DAY: int = 18627
RESERVE_START_EPOCH_DAY: int = 13149
RESERVE_END_EPOCH_DAY: int = 14609

BANNED_MONITOR_PATH_TOKENS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "scaler_train",
    "eval_",
    "_eval",
    "eval.",
    "/eval/",
    "preds_eval",
    "eval_holdout",
    "holdout",
    "reserve",
    "omni_",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "finra_cnms",
    "regsho",
    "quantmind",
    "rescued",
)
BANNED_MONITOR_PATH_SEGMENTS: frozenset[str] = frozenset(
    {"..", "eval", "reserve", "holdout", "mode_b", "modeb", "omni"}
)
SKIPPED_JSON_SECTION_TOKENS: tuple[str, ...] = (
    "mode_b",
    "modeb",
    "eval",
    "_eval",
    "holdout",
    "reserve",
    "omni",
)
SEALED_RECORD_LABEL_KEYS: tuple[str, ...] = (
    "split",
    "mode",
    "partition",
    "dataset_split",
    "regime_split",
    "stage_split",
)
SEALED_RECORD_DAY_KEYS: tuple[str, ...] = (
    "day_int",
    "epoch_day",
    "cur_day",
    "decision_day",
    "origin_day",
    "mat_day",
    "max_eval_day",
    "max_epoch_day",
)
SEALED_RECORD_LABEL_TOKENS: tuple[str, ...] = (
    "eval",
    "mode_b",
    "modeb",
    "holdout",
    "reserve",
    "omni",
)
TRACKED_METRIC_KEYS: tuple[str, ...] = (
    "mse",
    "crps",
    "fp",
    "rank_ic",
    "oos_r2",
    "r_eff_pr",
    "dormant_pct",
    "grad_snr",
    "vram_mib",
    "sm_util_pct",
)
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "mse": ("mse", "val_mse", "dev_mse", "oos_mse", "loss_mse"),
    "crps": ("crps", "crps_pl", "dev_crps", "oos_crps", "crps_mean"),
    "fp": ("fp", "false_positive_rate", "fp_rate", "fp_cal", "cal_fp"),
    "rank_ic": ("rank_ic", "dev_rank_ic", "oos_rank_ic", "ic", "dev_top256_ic_1d"),
    "oos_r2": ("oos_r2", "r2", "dev_r2", "val_r2", "r2_oos"),
    "r_eff_pr": ("r_eff_pr", "effective_rank_pr", "rank_pr", "rankme"),
    "dormant_pct": ("dormant_pct", "dormant_neuron_pct", "dormant_ratio_pct"),
    "grad_snr": ("grad_snr", "gradient_snr", "snr_grad"),
    "vram_mib": ("vram_mib", "peak_vram_res_mib", "vram_reserved_mib", "peak_vram_alloc_mib"),
    "sm_util_pct": ("sm_util_pct", "gpu_util_pct", "sm_pct", "gpu_sm_util"),
}


class MonitorError(RuntimeError):
    """Base error for V15 live monitor operations."""


class MonitorSealError(MonitorError):
    """Raised fail-closed when a watched path violates Mode-A / Reserve / Mode-B seals."""


def _canonicalize_monitor_path(raw_path: str | Path) -> str:
    """Apply fixed-point NFKC + URL percent-decoding to defeat obfuscated path bypasses."""
    cur = str(raw_path)
    for _ in range(8):
        nxt = urllib.parse.unquote(unicodedata.normalize("NFKC", cur))
        if nxt == cur:
            break
        cur = nxt
    return cur.replace("\\", "/").lower()


def _find_monitor_path_violation(raw_path: str | Path) -> str | None:
    """Return the first violated seal token/segment for `raw_path`, or `None` if clean."""
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        return "\\x00"
    canon = _canonicalize_monitor_path(raw_str)
    if "\x00" in canon:
        return "\\x00"
    segments = [seg for seg in canon.split("/") if seg]
    for seg in segments:
        if seg in BANNED_MONITOR_PATH_SEGMENTS:
            return f"segment:{seg}"
    for tok in BANNED_MONITOR_PATH_TOKENS:
        if tok in canon:
            return tok
    return None


def validate_monitor_source_path(path: str | Path) -> Path:
    """Reject any sealed Mode-B, EVAL, Reserve, traversal, or banned-source path before reading."""
    violation = _find_monitor_path_violation(path)
    if violation is not None:
        raise MonitorSealError(
            f"MONITOR_SEAL_VIOLATION: refusing to read path matching banned rule "
            f"{violation!r}: {path}"
        )
    return Path(path)


def _is_sealed_epoch_day(val: Any) -> bool:
    """Return True if `val` is a numeric day outside Mode-A discovery (`<= 18627` \\ Reserve)."""
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, int):
        d = val
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        d = int(val)
    else:
        return False
    return bool(d > MODE_A_MAX_EPOCH_DAY or (RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY))


def _is_sealed_record(rec: Mapping[str, Any]) -> bool:
    """Return True if a telemetry record declares sealed split/mode/day metadata."""
    nested_metrics = rec.get("metrics")
    nested_meta = rec.get("meta")
    scopes: list[Mapping[str, Any]] = [rec]
    if isinstance(nested_metrics, Mapping):
        scopes.append(nested_metrics)
    if isinstance(nested_meta, Mapping):
        scopes.append(nested_meta)

    for scope in scopes:
        for lkey in SEALED_RECORD_LABEL_KEYS:
            lval = scope.get(lkey)
            if isinstance(lval, str):
                norm = unicodedata.normalize("NFKC", lval).strip().lower()
                if any(tok in norm for tok in SEALED_RECORD_LABEL_TOKENS):
                    return True
        for dkey in SEALED_RECORD_DAY_KEYS:
            if dkey in scope and _is_sealed_epoch_day(scope[dkey]):
                return True
        for id_key in ("run_id", "run", "name"):
            id_val = scope.get(id_key)
            if isinstance(id_val, str) and _find_monitor_path_violation(id_val) is not None:
                return True
    return False


def _finite_float_or_none(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int | float):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _extract_metric_bundle(mapping: Mapping[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {k: None for k in TRACKED_METRIC_KEYS}
    nested_metrics = mapping.get("metrics")
    sources: list[Mapping[str, Any]] = [mapping]
    if isinstance(nested_metrics, Mapping):
        sources.append(nested_metrics)
    for canonical, aliases in _METRIC_ALIASES.items():
        for src in sources:
            for alias in aliases:
                if alias in src:
                    val = _finite_float_or_none(src[alias])
                    if val is not None:
                        out[canonical] = val
                        break
            if out[canonical] is not None:
                break
    # Convert 0..1 dormant_ratio if dormant_pct absent
    if out["dormant_pct"] is None:
        for src in sources:
            raw_ratio = _finite_float_or_none(src.get("dormant_ratio"))
            if raw_ratio is not None:
                out["dormant_pct"] = raw_ratio * 100.0 if raw_ratio <= 1.0 else raw_ratio
                break
    return out


# ---------------------------------------------------------------------------
# Structured Telemetry Models & Incremental Tailer
# ---------------------------------------------------------------------------


@dataclass
class RunTelemetryRow:
    """Normalized per-run / per-family telemetry row."""

    run_id: str
    family: str
    source_file: str
    step: int | None = None
    epoch: int | None = None
    mse: float | None = None
    crps: float | None = None
    fp: float | None = None
    rank_ic: float | None = None
    oos_r2: float | None = None
    r_eff_pr: float | None = None
    dormant_pct: float | None = None
    grad_snr: float | None = None
    vram_mib: float | None = None
    sm_util_pct: float | None = None
    updated_ts_ns: int = field(default_factory=time.time_ns)


@dataclass
class SpanBottleneckRow:
    """Normalized `V15HyperProfiler` span timing row."""

    span: str
    source_file: str
    calls: int
    total_wall_ms: float
    mean_wall_ms: float
    p95_wall_ms: float
    pct_total_wall: float
    peak_vram_res_mib: float
    peak_rss_mib: float


@dataclass
class AnomalyRow:
    """Normalized anomaly ledger row from `V15HyperProfiler` or campaign logs."""

    code: str
    severity: str
    detail: str
    source_file: str
    step: int | None = None
    span: str | None = None
    ts_ns: int = 0


@dataclass
class MonitorSnapshot:
    """Complete deterministic snapshot of all watched telemetry sources."""

    schema: str
    generated_utc_epoch_s: float
    watched_paths: list[str]
    files_scanned: int
    records_ingested: int
    malformed_lines_skipped: int
    runs: list[RunTelemetryRow]
    top_spans: list[SpanBottleneckRow]
    anomalies: list[AnomalyRow]
    sealed_files_skipped: int = 0
    sealed_records_rejected: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "generated_utc_epoch_s": round(self.generated_utc_epoch_s, 3),
            "watched_paths": list(self.watched_paths),
            "files_scanned": self.files_scanned,
            "records_ingested": self.records_ingested,
            "malformed_lines_skipped": self.malformed_lines_skipped,
            "sealed_files_skipped": self.sealed_files_skipped,
            "sealed_records_rejected": self.sealed_records_rejected,
            "runs": [asdict(r) for r in self.runs],
            "top_spans": [asdict(s) for s in self.top_spans],
            "anomalies": [asdict(a) for a in self.anomalies],
        }


class TelemetryLogTailer:
    """Incremental out-of-process tailer for `.jsonl` and `.json` MARS-TITAN artifacts."""

    def __init__(
        self,
        watch_paths: Sequence[str | Path],
        *,
        max_anomalies: int = 200,
        max_spans: int = 12,
    ) -> None:
        if not watch_paths:
            raise ValueError("watch_paths must contain at least one path")
        self._watch_paths: list[Path] = [validate_monitor_source_path(p) for p in watch_paths]
        self._max_anomalies = max(1, int(max_anomalies))
        self._max_spans = max(1, int(max_spans))
        self._jsonl_offsets: dict[Path, int] = {}
        self._json_mtimes: dict[Path, int] = {}
        self._runs: dict[str, RunTelemetryRow] = {}
        self._spans: dict[tuple[str, str], SpanBottleneckRow] = {}
        self._anomalies: list[AnomalyRow] = []
        self._records_ingested: int = 0
        self._malformed_lines_skipped: int = 0
        self._sealed_files_skipped: int = 0
        self._sealed_records_rejected: int = 0
        self._seen_sealed_files: set[Path] = set()

    def _discover_files(self) -> list[Path]:
        discovered: list[Path] = []
        seen: set[Path] = set()
        for root in self._watch_paths:
            if not root.exists():
                continue
            candidates: list[Path]
            if root.is_file():
                candidates = [root]
            else:
                candidates = sorted(
                    p
                    for p in root.rglob("*")
                    if p.is_file() and p.suffix.lower() in {".jsonl", ".json"}
                )
            for cand in candidates:
                if _find_monitor_path_violation(cand) is not None:
                    if cand not in self._seen_sealed_files:
                        self._seen_sealed_files.add(cand)
                        self._sealed_files_skipped += 1
                    continue
                if cand not in seen:
                    seen.add(cand)
                    discovered.append(cand)
        return discovered

    def _upsert_run(
        self,
        run_id: str,
        family: str,
        source_file: str,
        metrics: Mapping[str, float | None],
        *,
        step: int | None = None,
        epoch: int | None = None,
    ) -> None:
        row = self._runs.get(run_id)
        if row is None:
            row = RunTelemetryRow(run_id=run_id, family=family, source_file=source_file)
            self._runs[run_id] = row
        if family and family != "UNKNOWN":
            row.family = family
        if step is not None:
            row.step = int(step)
        if epoch is not None:
            row.epoch = int(epoch)
        for key in TRACKED_METRIC_KEYS:
            val = metrics.get(key)
            if val is not None:
                setattr(row, key, float(val))
        row.source_file = source_file
        row.updated_ts_ns = time.time_ns()

    def _ingest_record(self, rec: Mapping[str, Any], source_file: str) -> None:
        if _is_sealed_record(rec):
            self._sealed_records_rejected += 1
            return
        self._records_ingested += 1
        event = str(rec.get("event", "")).lower()
        if event == "anomaly":
            anom = AnomalyRow(
                code=str(rec.get("code", "UNKNOWN_ANOMALY")),
                severity=str(rec.get("severity", "WARNING")),
                detail=str(rec.get("detail", "")),
                source_file=source_file,
                step=int(rec["step"]) if isinstance(rec.get("step"), int) else None,
                span=str(rec["span"]) if rec.get("span") is not None else None,
                ts_ns=int(rec["ts_ns"]) if isinstance(rec.get("ts_ns"), int) else 0,
            )
            self._anomalies.append(anom)
            if len(self._anomalies) > self._max_anomalies:
                self._anomalies = self._anomalies[-self._max_anomalies :]

        metrics = _extract_metric_bundle(rec)
        if any(v is not None for v in metrics.values()):
            family = str(rec.get("family", rec.get("backbone", "UNKNOWN")))
            run_id = str(rec.get("run_id", rec.get("run", f"{Path(source_file).stem}:{family}")))
            step_val = rec.get("step")
            epoch_val = rec.get("epoch")
            step = (
                int(step_val)
                if isinstance(step_val, int) and not isinstance(step_val, bool)
                else None
            )
            epoch = (
                int(epoch_val)
                if isinstance(epoch_val, int) and not isinstance(epoch_val, bool)
                else None
            )
            self._upsert_run(run_id, family, source_file, metrics, step=step, epoch=epoch)

    def _ingest_jsonl(self, path: Path) -> None:
        size = path.stat().st_size
        offset = self._jsonl_offsets.get(path, 0)
        if size < offset:
            offset = 0  # File truncated/rotated
        if size == offset:
            return
        with path.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read()
            new_offset = fh.tell()
        # Process only complete newline-terminated lines to avoid partial-write torn reads
        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return
        complete = chunk[: last_nl + 1]
        self._jsonl_offsets[path] = min(offset + len(complete), new_offset)
        for raw_line in complete.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped.decode("utf-8"), parse_constant=_reject_json_nonfinite)
            except (UnicodeDecodeError, ValueError):
                self._malformed_lines_skipped += 1
                continue
            if isinstance(parsed, Mapping):
                self._ingest_record(parsed, path.name)

    def _ingest_json_document(self, path: Path) -> None:
        mtime_ns = path.stat().st_mtime_ns
        if self._json_mtimes.get(path) == mtime_ns:
            return
        self._json_mtimes[path] = mtime_ns
        try:
            doc = json.loads(
                path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
            )
        except (OSError, UnicodeDecodeError, ValueError):
            self._malformed_lines_skipped += 1
            return
        if not isinstance(doc, Mapping):
            return
        if _is_sealed_record(doc):
            self._sealed_records_rejected += 1
            return

        # 1) V15HyperProfiler summary JSON
        if doc.get("schema") == "mars_titan_v15_hyper_profiler_summary_v1" or isinstance(
            doc.get("spans"), Mapping
        ):
            spans_map = doc.get("spans")
            if isinstance(spans_map, Mapping):
                for sname, st in spans_map.items():
                    if not isinstance(st, Mapping):
                        continue
                    row = SpanBottleneckRow(
                        span=str(sname),
                        source_file=path.name,
                        calls=int(st.get("count", 0)),
                        total_wall_ms=float(st.get("total_wall_ms", 0.0)),
                        mean_wall_ms=float(st.get("mean_wall_ms", 0.0)),
                        p95_wall_ms=float(st.get("p95_wall_ms", 0.0)),
                        pct_total_wall=float(st.get("pct_total_wall", 0.0)),
                        peak_vram_res_mib=float(st.get("peak_vram_res_mib", 0.0)),
                        peak_rss_mib=float(st.get("peak_rss_mib", 0.0)),
                    )
                    self._spans[(path.name, row.span)] = row
            raw_anoms = doc.get("anomalies")
            if isinstance(raw_anoms, list):
                for item in raw_anoms:
                    if isinstance(item, Mapping):
                        self._ingest_record(item, path.name)
            return

        # 2) Flat single-run JSON record
        top_metrics = _extract_metric_bundle(doc)
        if any(v is not None for v in top_metrics.values()):
            self._ingest_record(doc, path.name)

        # 3) Nested Mode-A campaign dict (e.g., incumbents_dev / families_dev / epochs)
        for sec_key, sec_val in doc.items():
            low_key = unicodedata.normalize("NFKC", str(sec_key)).lower()
            if any(bad in low_key for bad in SKIPPED_JSON_SECTION_TOKENS):
                self._sealed_records_rejected += 1
                continue
            if isinstance(sec_val, Mapping):
                for sub_name, sub_val in sec_val.items():
                    if not isinstance(sub_val, Mapping):
                        continue
                    low_sub = unicodedata.normalize("NFKC", str(sub_name)).lower()
                    if any(bad in low_sub for bad in SKIPPED_JSON_SECTION_TOKENS) or (
                        _is_sealed_record(sub_val)
                    ):
                        self._sealed_records_rejected += 1
                        continue
                    sub_metrics = _extract_metric_bundle(sub_val)
                    if any(v is not None for v in sub_metrics.values()):
                        fam = str(sub_val.get("family", sub_name))
                        rid = f"{path.stem}:{sec_key}:{sub_name}"
                        self._upsert_run(rid, fam, path.name, sub_metrics)
                        self._records_ingested += 1
            elif isinstance(sec_val, list):
                for idx, item in enumerate(sec_val):
                    if not isinstance(item, Mapping):
                        continue
                    if _is_sealed_record(item):
                        self._sealed_records_rejected += 1
                        continue
                    item_metrics = _extract_metric_bundle(item)
                    if any(v is not None for v in item_metrics.values()):
                        fam = str(item.get("family", item.get("name", f"item_{idx}")))
                        rid = str(item.get("run_id", f"{path.stem}:{sec_key}:{fam}"))
                        ep = item.get("epoch")
                        st_v = item.get("step")
                        self._upsert_run(
                            rid,
                            fam,
                            path.name,
                            item_metrics,
                            step=int(st_v)
                            if isinstance(st_v, int) and not isinstance(st_v, bool)
                            else None,
                            epoch=int(ep)
                            if isinstance(ep, int) and not isinstance(ep, bool)
                            else None,
                        )
                        self._records_ingested += 1

    def poll(self) -> MonitorSnapshot:
        """Scan watched files incrementally and return a deterministic snapshot."""
        files = self._discover_files()
        for fpath in files:
            if fpath.suffix.lower() == ".jsonl":
                self._ingest_jsonl(fpath)
            else:
                self._ingest_json_document(fpath)

        runs_sorted = sorted(self._runs.values(), key=lambda r: (r.family, r.run_id))
        spans_sorted = sorted(self._spans.values(), key=lambda s: s.total_wall_ms, reverse=True)[
            : self._max_spans
        ]
        return MonitorSnapshot(
            schema="mars_titan_v15_live_monitor_snapshot_v1",
            generated_utc_epoch_s=time.time(),
            watched_paths=[str(p) for p in self._watch_paths],
            files_scanned=len(files),
            records_ingested=self._records_ingested,
            malformed_lines_skipped=self._malformed_lines_skipped,
            runs=runs_sorted,
            top_spans=spans_sorted,
            anomalies=list(self._anomalies),
            sealed_files_skipped=self._sealed_files_skipped,
            sealed_records_rejected=self._sealed_records_rejected,
        )


# ---------------------------------------------------------------------------
# Local-Only Trackio SQLite Bridge (0 Cloud Traffic) + DuckDB/SQLite Querying
# ---------------------------------------------------------------------------


@contextmanager
def _scoped_trackio_dir(trackio_dir: Path | None):
    """Redirect `trackio.sqlite_storage.TRACKIO_DIR` cleanly for local isolation."""
    import trackio.sqlite_storage as ts_mod

    if trackio_dir is None:
        yield ts_mod
        return
    target = Path(trackio_dir)
    target.mkdir(parents=True, exist_ok=True)
    prev_dir = ts_mod.TRACKIO_DIR
    ts_mod.TRACKIO_DIR = target
    try:
        yield ts_mod
    finally:
        ts_mod.TRACKIO_DIR = prev_dir


class TrackioLocalBridge:
    """Zero-cloud local SQLite bridge syncing `MonitorSnapshot` rows into `trackio`."""

    def __init__(
        self,
        project: str = "mars_titan_v15_local",
        *,
        trackio_dir: str | Path | None = None,
    ) -> None:
        if not project or not project.strip():
            raise ValueError("project name must be non-empty")
        self.project = project.strip()
        self.trackio_dir = Path(trackio_dir) if trackio_dir is not None else None
        self._last_logged_step: dict[str, int] = {}

    def sync_snapshot(self, snapshot: MonitorSnapshot) -> dict[str, Any]:
        """Persist finite numeric metrics per run into local `trackio` SQLite storage."""
        logged_rows = 0
        with _scoped_trackio_dir(self.trackio_dir) as ts_mod:
            storage = ts_mod.SQLiteStorage
            db_path = storage.init_db(self.project)
            for row in snapshot.runs:
                payload: dict[str, float] = {}
                for key in TRACKED_METRIC_KEYS:
                    val = getattr(row, key)
                    if val is not None and math.isfinite(float(val)):
                        payload[key] = float(val)
                if not payload:
                    continue
                next_step = (
                    int(row.step)
                    if row.step is not None
                    else (
                        int(row.epoch)
                        if row.epoch is not None
                        else self._last_logged_step.get(row.run_id, -1) + 1
                    )
                )
                storage.log(project=self.project, run=row.run_id, metrics=payload, step=next_step)
                self._last_logged_step[row.run_id] = next_step
                logged_rows += 1
        return {
            "project": self.project,
            "db_path": str(db_path),
            "rows_logged": logged_rows,
        }

    def read_logs(self, run: str | None = None) -> list[dict[str, Any]]:
        """Read logged local metrics back directly from `trackio` SQLite storage."""
        with _scoped_trackio_dir(self.trackio_dir) as ts_mod:
            return list(ts_mod.SQLiteStorage.get_logs(self.project, run=run))

    def summarize_with_duckdb(self) -> dict[str, Any]:
        """Query the local `trackio` SQLite database via DuckDB (zero-copy SQL forensics)."""
        with _scoped_trackio_dir(self.trackio_dir) as ts_mod:
            db_path = ts_mod.SQLiteStorage.get_project_db_path(self.project)
        if not db_path.exists():
            return {"db_path": str(db_path), "tables": [], "total_metric_rows": 0}

        import duckdb

        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            tables = [
                str(r[0])
                for r in cur.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
            metrics_rows: list[tuple[str, int, str]] = []
            if "metrics" in tables:
                metrics_rows = cur.execute(
                    "SELECT run_name, step, metrics FROM metrics ORDER BY id"
                ).fetchall()
        finally:
            conn.close()

        # Analytical aggregation through DuckDB in-memory relation (100% offline, 0 extensions)
        dcon = duckdb.connect(database=":memory:")
        try:
            dcon.execute(
                "CREATE TABLE run_metrics (run_name VARCHAR, step BIGINT, metric_json VARCHAR)"
            )
            if metrics_rows:
                dcon.executemany(
                    "INSERT INTO run_metrics VALUES (?, ?, ?)",
                    [(str(rn), int(st), str(mj)) for rn, st, mj in metrics_rows],
                )
            summary_rows = dcon.execute(
                "SELECT run_name, COUNT(*) AS n_rows, MAX(step) AS max_step "
                "FROM run_metrics GROUP BY run_name ORDER BY run_name"
            ).fetchall()
        finally:
            dcon.close()

        return {
            "db_path": str(db_path),
            "tables": tables,
            "total_metric_rows": len(metrics_rows),
            "runs_summary": [
                {"run_name": str(r[0]), "n_rows": int(r[1]), "max_step": int(r[2])}
                for r in summary_rows
            ],
        }


# ---------------------------------------------------------------------------
# Rich Headless Snapshot Renderer & Live Textual TUI
# ---------------------------------------------------------------------------


def _fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, spec)


def render_rich_snapshot(snapshot: MonitorSnapshot, *, width: int = 140) -> str:
    """Render deterministic Rich tables for headless `--once` CLI & CI verification."""
    console = Console(record=True, width=max(80, int(width)), force_terminal=False)
    header_text = (
        f"MARS-TITAN V15 Live Monitor | files={snapshot.files_scanned} | "
        f"records={snapshot.records_ingested} | runs={len(snapshot.runs)} | "
        f"anomalies={len(snapshot.anomalies)} | "
        f"malformed_skipped={snapshot.malformed_lines_skipped}"
    )
    console.print(Panel(header_text, title="V15 Zero-Overhead Telemetry (0.0% GPU Loop Cost)"))

    run_tbl = Table(title="Campaign / Family Metrics & Plasticity Health")
    for col in (
        "Run",
        "Fam",
        "Ep/St",
        "MSE",
        "CRPS",
        "FP",
        "RankIC",
        "OOS R2",
        "r_eff_pr",
        "Dorm%",
        "GradSNR",
        "VRAM MiB",
        "SM%",
    ):
        run_tbl.add_column(col, overflow="fold")
    for r in snapshot.runs:
        ep_st = f"{r.epoch if r.epoch is not None else '-'}/{r.step if r.step is not None else '-'}"
        run_tbl.add_row(
            r.run_id,
            r.family,
            ep_st,
            _fmt(r.mse, ".5f"),
            _fmt(r.crps, ".5f"),
            _fmt(r.fp, ".4f"),
            _fmt(r.rank_ic, "+.4f"),
            _fmt(r.oos_r2, "+.4f"),
            _fmt(r.r_eff_pr, ".2f"),
            _fmt(r.dormant_pct, ".2f"),
            _fmt(r.grad_snr, ".3f"),
            _fmt(r.vram_mib, ".1f"),
            _fmt(r.sm_util_pct, ".1f"),
        )
    console.print(run_tbl)

    if snapshot.top_spans:
        span_tbl = Table(title="Top-K V15HyperProfiler Spans")
        for col in ("Span", "Calls", "Total ms", "Mean ms", "P95 ms", "Share%", "VRAM MiB", "RSS"):
            span_tbl.add_column(col, overflow="fold")
        for s in snapshot.top_spans:
            span_tbl.add_row(
                s.span,
                str(s.calls),
                _fmt(s.total_wall_ms, ".3f"),
                _fmt(s.mean_wall_ms, ".3f"),
                _fmt(s.p95_wall_ms, ".3f"),
                _fmt(s.pct_total_wall, ".2f"),
                _fmt(s.peak_vram_res_mib, ".1f"),
                _fmt(s.peak_rss_mib, ".1f"),
            )
        console.print(span_tbl)

    if snapshot.anomalies:
        anom_tbl = Table(title="Anomaly Watchdog Ledger")
        for col in ("Severity", "Code", "Step", "Span", "Detail"):
            anom_tbl.add_column(col, overflow="fold")
        for a in snapshot.anomalies[-10:]:
            anom_tbl.add_row(
                a.severity,
                a.code,
                str(a.step) if a.step is not None else "-",
                a.span or "-",
                a.detail,
            )
        console.print(anom_tbl)

    return console.export_text()


class V15LiveMonitorApp(App[None]):
    """Reactive async `Textual` TUI tailing MARS-TITAN V15 logs out-of-process."""

    TITLE = "MARS-TITAN V15 — Zero-Overhead Live Telemetry & Plasticity Monitor"
    BINDINGS: ClassVar[list[tuple[str, str, str]]] = [
        ("q", "quit", "Quit"),
        ("r", "refresh_now", "Refresh"),
        ("s", "sync_trackio", "Sync Trackio"),
    ]

    def __init__(
        self,
        tailer: TelemetryLogTailer,
        *,
        refresh_interval_s: float = 2.0,
        trackio_bridge: TrackioLocalBridge | None = None,
    ) -> None:
        super().__init__()
        self._tailer = tailer
        self._refresh_interval_s = max(0.2, float(refresh_interval_s))
        self._trackio_bridge = trackio_bridge
        self.last_snapshot: MonitorSnapshot | None = None
        self.last_sync_receipt: dict[str, Any] | None = None

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with Vertical():
            yield Static("Initializing V15 telemetry tailer...", id="status-banner")
            yield DataTable(id="runs-table")
            yield DataTable(id="spans-table")
            yield Static("Anomalies: 0", id="anomalies-box")
        yield Footer()

    def on_mount(self) -> None:
        runs_tbl = self.query_one("#runs-table", DataTable)
        runs_tbl.add_columns(
            "Run",
            "Fam",
            "Ep/St",
            "MSE",
            "CRPS",
            "FP",
            "RankIC",
            "OOS R2",
            "r_eff_pr",
            "Dorm%",
            "GradSNR",
            "VRAM MiB",
            "SM%",
        )
        spans_tbl = self.query_one("#spans-table", DataTable)
        spans_tbl.add_columns("Span", "Calls", "Total ms", "P95 ms", "Share%", "VRAM MiB", "RSS")
        self.action_refresh_now()
        self.set_interval(self._refresh_interval_s, self.action_refresh_now)

    def action_refresh_now(self) -> None:
        snap = self._tailer.poll()
        self.last_snapshot = snap
        banner = self.query_one("#status-banner", Static)
        banner.update(
            f"Files={snap.files_scanned} | Records={snap.records_ingested} | "
            f"Runs={len(snap.runs)} | Spans={len(snap.top_spans)} | "
            f"Anomalies={len(snap.anomalies)}"
        )
        runs_tbl = self.query_one("#runs-table", DataTable)
        runs_tbl.clear()
        for r in snap.runs:
            ep_st = (
                f"{r.epoch if r.epoch is not None else '-'}/{r.step if r.step is not None else '-'}"
            )
            runs_tbl.add_row(
                r.run_id,
                r.family,
                ep_st,
                _fmt(r.mse, ".5f"),
                _fmt(r.crps, ".5f"),
                _fmt(r.fp, ".4f"),
                _fmt(r.rank_ic, "+.4f"),
                _fmt(r.oos_r2, "+.4f"),
                _fmt(r.r_eff_pr, ".2f"),
                _fmt(r.dormant_pct, ".2f"),
                _fmt(r.grad_snr, ".3f"),
                _fmt(r.vram_mib, ".1f"),
                _fmt(r.sm_util_pct, ".1f"),
            )

        spans_tbl = self.query_one("#spans-table", DataTable)
        spans_tbl.clear()
        for s in snap.top_spans:
            spans_tbl.add_row(
                s.span,
                str(s.calls),
                _fmt(s.total_wall_ms, ".3f"),
                _fmt(s.p95_wall_ms, ".3f"),
                _fmt(s.pct_total_wall, ".2f"),
                _fmt(s.peak_vram_res_mib, ".1f"),
                _fmt(s.peak_rss_mib, ".1f"),
            )

        anom_box = self.query_one("#anomalies-box", Static)
        if not snap.anomalies:
            anom_box.update("Anomalies: 0 (All watchdogs nominal)")
        else:
            tail = [f"[{a.severity}] {a.code}: {a.detail}" for a in snap.anomalies[-5:]]
            anom_box.update("Recent Anomalies:\n" + "\n".join(tail))

    def action_sync_trackio(self) -> None:
        if self._trackio_bridge is None or self.last_snapshot is None:
            return
        self.last_sync_receipt = self._trackio_bridge.sync_snapshot(self.last_snapshot)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MARS-TITAN V15 zero-overhead out-of-process TUI & local trackio monitor."
    )
    parser.add_argument(
        "--watch",
        nargs="+",
        required=True,
        help="One or more `.jsonl`, `.json`, or directory paths to monitor.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Capture one headless snapshot and exit cleanly (for CI / scripts).",
    )
    parser.add_argument(
        "--json",
        dest="emit_json",
        action="store_true",
        help="Emit strict RFC-8259 JSON snapshot (implies --once).",
    )
    parser.add_argument(
        "--refresh",
        type=float,
        default=2.0,
        help="Live TUI polling interval in seconds (default: 2.0).",
    )
    parser.add_argument(
        "--trackio-project",
        type=str,
        default=None,
        help="Optional local trackio project name to sync metrics into SQLite.",
    )
    parser.add_argument(
        "--trackio-dir",
        type=str,
        default=None,
        help="Optional local directory for trackio SQLite DB isolation.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tailer = TelemetryLogTailer(args.watch)
    bridge = (
        TrackioLocalBridge(args.trackio_project, trackio_dir=args.trackio_dir)
        if args.trackio_project
        else None
    )

    if args.once or args.emit_json:
        snap = tailer.poll()
        sync_receipt = bridge.sync_snapshot(snap) if bridge is not None else None
        if args.emit_json:
            payload = snap.to_dict()
            if sync_receipt is not None:
                payload["trackio_sync"] = sync_receipt
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
        else:
            sys.stdout.write(render_rich_snapshot(snap))
            if sync_receipt is not None:
                sys.stdout.write(
                    f"\nTrackio SQLite synced: project={sync_receipt['project']} "
                    f"rows={sync_receipt['rows_logged']} db={sync_receipt['db_path']}\n"
                )
        return 0

    app = V15LiveMonitorApp(tailer, refresh_interval_s=args.refresh, trackio_bridge=bridge)
    app.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
