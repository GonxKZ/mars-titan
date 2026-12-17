"""3-Mode Extreme Per-Function Profiler, Hidden-Sync Detector & Numerical/Invariant Watchdog.

Designed for dual-stage NVIDIA Blackwell strict-IEEE-754 FP32 workflows (local RTX 5050 sm_120
and Google Colab/Cloud G4 1x/2x RTX PRO 6000 sm_120, plus CPU CI verification):

Modes:
  - ``"off"``: literal zero overhead and ``0.000e+00 / 0-ULP`` parity (no hooks, no CUDA events,
    no RNG advancement, no memory allocations, no JSONL writes; ``decorate(fn) is fn``).
  - ``"lightweight"``: async phase/function NVTX ranges + deferred non-blocking ``torch.cuda.Event``
    kernel timing (strictly skipped while ``torch.cuda.is_current_stream_capturing()`` is True so
    ``CUDAGraph`` capture is never disrupted) and wall-clock latency without hidden host syncs.
  - ``"extreme"``: full per-function & per-submodule instrumentation across all 9 subsystems
    (``data_fe``, ``ssl``, ``sft``, ``model_f1_f5``, ``calibration``, ``rl``, ``cpp20_sim``,
    ``checkpoint``, ``reporting``), capturing:
      1. Call count, wall-clock & deferred CUDA ``p50/p95/p99/max/total`` ms, instantaneous CPU
         RSS delta, CUDA ``allocated/reserved/peak`` deltas, tensor bytes read/written & write
         amplification ratios.
      2. Dynamic runtime hidden GPU-CPU sync detection (``.item()``, ``.tolist()``, ``.cpu()``,
         ``.numpy()``, ``torch.cuda.synchronize()``, boolean-mask tensor indexing ``x[bool_mask]``)
         plus static AST hot-path sync scanning.
      3. Strict IEEE-754 FP32 precision & invariant watchdog: catches sub-FP32 (``bf16/fp16/fp8``)
         inputs/outputs/weights/grads, active ``autocast``, ``allow_tf32=True``, non-``"highest"``
         matmul precision, exact first-culprit ``NaN``/``±Inf`` origination, dead-zero & exploding
         gradients, unexpected silent broadcast shape explosions, and Mode-B temporal breaches
         (``epoch_day >= 19723`` / ``ts_ns >= 2024-01-01T00:00:00Z``).
      4. NVTX ranges compatible with ``nsys``/``ncu`` + RFC-8259 JSONL stream + top-offenders
         inconsistency report.
"""

from __future__ import annotations

import ast
import contextlib
import datetime
import functools
import inspect
import json
import math
import os
import resource
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, TypeVar

import numpy as np
import torch
from torch import Tensor, nn

ProfilerMode = Literal["off", "lightweight", "extreme"]
SubsystemName = Literal[
    "data_fe",
    "ssl",
    "sft",
    "model_f1_f5",
    "calibration",
    "rl",
    "cpp20_sim",
    "checkpoint",
    "reporting",
]

CANONICAL_SUBSYSTEMS: tuple[SubsystemName, ...] = (
    "data_fe",
    "ssl",
    "sft",
    "model_f1_f5",
    "calibration",
    "rl",
    "cpp20_sim",
    "checkpoint",
    "reporting",
)

# Canonical Mode-B temporal seal: 2024-01-01T00:00:00Z (strictly forbidden in Mode A).
MODE_B_EPOCH_DAY_START: int = 19723
MODE_B_TIMESTAMP_S_START: int = 1_704_067_200
MODE_B_TIMESTAMP_MS_START: int = 1_704_067_200_000
MODE_B_TIMESTAMP_US_START: int = 1_704_067_200_000_000
MODE_B_TIMESTAMP_NS_START: int = 1_704_067_200_000_000_000
MODE_B_ISO_DATE_START: str = "2024-01-01"
MODE_B_COMPACT_DATE_START: int = 20240101

_SUB_FP32_FLOAT_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for dt in (
        getattr(torch, "float16", None),
        getattr(torch, "bfloat16", None),
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e4m3fnuz", None),
        getattr(torch, "float8_e5m2fnuz", None),
    )
    if dt is not None
)

_F = TypeVar("_F", bound=Callable[..., Any])


class ModeBSealViolationError(RuntimeError):
    """Raised when Mode-B data (>= 2024-01-01Z / epoch_day >= 19723) is detected."""


class PrecisionViolationError(RuntimeError):
    """Raised when strict IEEE-754 FP32 policy is violated and fail-fast is enabled."""


# ---------------------------------------------------------------------------
# Internal Helpers: Zero-Sync System Probes & Safe RFC-8259 Serialization
# ---------------------------------------------------------------------------


def _current_rss_bytes() -> int:
    """Return instantaneous RSS bytes via /proc/self/statm with ru_maxrss fallback."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="ascii").split()
            if len(parts) >= 2:
                return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            pass
    # Fallback: ru_maxrss (KiB on Linux, bytes on macOS)
    ru = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru * 1024 if sys.platform.startswith("linux") else ru


def _is_cuda_stream_capturing() -> bool:
    """Safely check whether the active CUDA stream is currently capturing a CUDAGraph."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _nvtx_push(label: str) -> bool:
    """Push an NVTX range if CUDA NVTX is available; never fails on CPU-only runs."""
    if not torch.cuda.is_available():
        return False
    try:
        torch.cuda.nvtx.range_push(label)
        return True
    except Exception:
        return False


def _nvtx_pop(pushed: bool) -> None:
    if not pushed:
        return
    try:
        torch.cuda.nvtx.range_pop()
    except Exception:
        pass


def _sanitize_json_value(val: Any) -> Any:
    """Guarantee strict RFC-8259 JSON (no bare NaN/Infinity tokens)."""
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "+Inf" if val > 0.0 else "-Inf"
        return val
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, (np.floating, np.integer)):
        return _sanitize_json_value(val.item())
    return val


def _percentiles_ms(samples_ms: Sequence[float]) -> dict[str, float]:
    if not samples_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0, "total_ms": 0.0}
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "p50_ms": float(np.percentile(arr, 50.0)),
        "p95_ms": float(np.percentile(arr, 95.0)),
        "p99_ms": float(np.percentile(arr, 99.0)),
        "max_ms": float(np.max(arr)),
        "total_ms": float(np.sum(arr)),
    }


def _iter_named_tensors(
    obj: Any,
    prefix: str,
    *,
    max_depth: int = 4,
    max_items: int = 64,
) -> list[tuple[str, Tensor]]:
    """Extract `(slot_name, Tensor)` pairs from nested args/kwargs/dicts without copying."""
    found: list[tuple[str, Tensor]] = []

    def _walk(cur: Any, path: str, depth: int) -> None:
        if len(found) >= max_items or depth > max_depth or cur is None:
            return
        if isinstance(cur, Tensor):
            found.append((path, cur))
            return
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if len(found) >= max_items:
                    break
                _walk(v, f"{path}[{k!r}]", depth + 1)
            return
        if isinstance(cur, (tuple, list)):
            for idx, v in enumerate(cur):
                if len(found) >= max_items:
                    break
                _walk(v, f"{path}[{idx}]", depth + 1)

    _walk(obj, prefix, 0)
    return found


def _tensor_nbytes(t: Tensor) -> int:
    return int(t.numel() * t.element_size())


def _is_temporal_key(key: str) -> bool:
    low = key.lower()
    if low in (
        "day",
        "days",
        "date",
        "dates",
        "timestamp",
        "timestamps",
        "ts",
        "unix_ts",
        "unix_sec",
        "unix_s",
        "unix_ms",
        "unix_us",
        "unix_ns",
        "dt",
    ):
        return True
    return any(
        tok in low
        for tok in (
            "epoch_day",
            "decision_day",
            "maturity_day",
            "session_day",
            "trade_day",
            "asof_day",
            "ts_ns",
            "ts_us",
            "ts_ms",
            "ts_s",
            "ts_sec",
            "unix_sec",
            "unix_ms",
            "unix_us",
            "unix_ns",
            "unix_ts",
            "timestamp",
            "decision_ts",
            "matured_at_ts",
            "as_of_ts",
            "iso_date",
            "trade_date",
            "session_date",
            "cutoff_date",
            "compact_date",
            "asof_date",
            "as_of",
            "asof",
            "datetime",
        )
    )


def _check_datetime64_value(key: str, val: Any) -> tuple[bool, str]:
    """Check numpy `datetime64` scalar or ndarray against Mode-B seal (2024-01-01T00:00:00Z)."""
    if isinstance(val, np.datetime64):
        if np.isnat(val):
            return False, ""
        ns_v = int(np.datetime64(val, "ns").astype(np.int64))
        if ns_v >= MODE_B_TIMESTAMP_NS_START:
            return True, f"{key}={val!s} (ns={ns_v}) >= {MODE_B_TIMESTAMP_NS_START}"
        return False, ""
    if isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.datetime64) and val.size > 0:
        valid = val[~np.isnat(val)]
        if valid.size == 0:
            return False, ""
        ns_arr = valid.astype("datetime64[ns]").astype(np.int64)
        max_ns = int(np.max(ns_arr))
        if max_ns >= MODE_B_TIMESTAMP_NS_START:
            return True, f"{key}_max_ns={max_ns} >= {MODE_B_TIMESTAMP_NS_START}"
        return False, ""
    return False, ""


def _check_int_temporal_max(key: str, low: str, max_i: int) -> tuple[bool, str]:
    """Exact int temporal check (avoids float64 256-ns rounding cliff at Mode-A/B boundary)."""
    is_day = "day" in low
    is_date = "date" in low
    is_ts = any(
        tok in low
        for tok in ("timestamp", "ts_ns", "ts_us", "ts_ms", "ts_s", "ts_sec", "unix", "_ts")
    ) or low in ("ts", "timestamp", "timestamps")

    if is_date and 19_000_101 <= max_i <= 21_991_231:
        if max_i >= MODE_B_COMPACT_DATE_START:
            return True, f"{key}_max={max_i} >= {MODE_B_COMPACT_DATE_START}"
        return False, ""

    if is_ts:
        if "ns" in low and "sec" not in low:
            if max_i >= MODE_B_TIMESTAMP_NS_START:
                return True, f"{key}_max={max_i} >= {MODE_B_TIMESTAMP_NS_START}"
            return False, ""
        if "us" in low:
            if max_i >= MODE_B_TIMESTAMP_US_START:
                return True, f"{key}_max={max_i} >= {MODE_B_TIMESTAMP_US_START}"
            return False, ""
        if "ms" in low:
            if max_i >= MODE_B_TIMESTAMP_MS_START:
                return True, f"{key}_max={max_i} >= {MODE_B_TIMESTAMP_MS_START}"
            return False, ""
        if "sec" in low or low.endswith("_s") or low.endswith("ts_s"):
            if max_i >= MODE_B_TIMESTAMP_S_START:
                return True, f"{key}_max={max_i} >= {MODE_B_TIMESTAMP_S_START}"
            return False, ""
        # Generic integer timestamp key: infer unit cleanly by exact integer magnitude band
        if max_i >= 10**17:
            if max_i >= MODE_B_TIMESTAMP_NS_START:
                return True, f"{key}_max_ns={max_i} >= {MODE_B_TIMESTAMP_NS_START}"
        elif max_i >= 10**14:
            if max_i >= MODE_B_TIMESTAMP_US_START:
                return True, f"{key}_max_us={max_i} >= {MODE_B_TIMESTAMP_US_START}"
        elif max_i >= 10**11:
            if max_i >= MODE_B_TIMESTAMP_MS_START:
                return True, f"{key}_max_ms={max_i} >= {MODE_B_TIMESTAMP_MS_START}"
        elif max_i >= 10**8:
            if max_i >= MODE_B_TIMESTAMP_S_START:
                return True, f"{key}_max_s={max_i} >= {MODE_B_TIMESTAMP_S_START}"
        return False, ""

    if is_day and max_i >= MODE_B_EPOCH_DAY_START:
        return True, f"{key}_max={max_i} >= {MODE_B_EPOCH_DAY_START}"
    return False, ""


def _check_numeric_temporal_max(key: str, low: str, max_v: float) -> tuple[bool, str]:
    """Check numeric max value against epoch_day, compact YYYYMMDD, or Unix s/ms/us/ns Mode B."""
    if not math.isfinite(max_v):
        return False, ""
    is_day = "day" in low
    is_date = "date" in low
    is_ts = any(
        tok in low
        for tok in ("timestamp", "ts_ns", "ts_us", "ts_ms", "ts_s", "ts_sec", "unix", "_ts")
    ) or low in ("ts", "timestamp", "timestamps")

    if is_date and 19_000_101.0 <= max_v <= 21_991_231.0:
        if max_v >= float(MODE_B_COMPACT_DATE_START):
            return True, f"{key}_max={int(max_v)} >= {MODE_B_COMPACT_DATE_START}"
        return False, ""

    if is_ts:
        if "ns" in low and "sec" not in low:
            if max_v >= float(MODE_B_TIMESTAMP_NS_START):
                return True, f"{key}_max={int(max_v)} >= {MODE_B_TIMESTAMP_NS_START}"
            return False, ""
        if "us" in low:
            if max_v >= float(MODE_B_TIMESTAMP_US_START):
                return True, f"{key}_max={int(max_v)} >= {MODE_B_TIMESTAMP_US_START}"
            return False, ""
        if "ms" in low:
            if max_v >= float(MODE_B_TIMESTAMP_MS_START):
                return True, f"{key}_max={int(max_v)} >= {MODE_B_TIMESTAMP_MS_START}"
            return False, ""
        if "sec" in low or low.endswith("_s") or low.endswith("ts_s"):
            if max_v >= float(MODE_B_TIMESTAMP_S_START):
                return True, f"{key}_max={max_v:.0f} >= {MODE_B_TIMESTAMP_S_START}"
            return False, ""
        # Generic timestamp key: infer unit cleanly by magnitude band (years ~1973..2286)
        if max_v >= 1e17:
            if max_v >= float(MODE_B_TIMESTAMP_NS_START):
                return True, f"{key}_max_ns={int(max_v)} >= {MODE_B_TIMESTAMP_NS_START}"
        elif max_v >= 1e14:
            if max_v >= float(MODE_B_TIMESTAMP_US_START):
                return True, f"{key}_max_us={int(max_v)} >= {MODE_B_TIMESTAMP_US_START}"
        elif max_v >= 1e11:
            if max_v >= float(MODE_B_TIMESTAMP_MS_START):
                return True, f"{key}_max_ms={int(max_v)} >= {MODE_B_TIMESTAMP_MS_START}"
        elif max_v >= 1e8:
            if max_v >= float(MODE_B_TIMESTAMP_S_START):
                return True, f"{key}_max_s={max_v:.0f} >= {MODE_B_TIMESTAMP_S_START}"
        return False, ""

    if is_day and max_v >= float(MODE_B_EPOCH_DAY_START):
        return True, f"{key}_max={max_v:g} >= {MODE_B_EPOCH_DAY_START}"
    return False, ""


def _check_temporal_scalar_or_array(
    key: str,
    val: Any,
    *,
    _depth: int = 0,
    _max_depth: int = 4,
    _max_seq_items: int = 2048,
) -> tuple[bool, str]:
    """Return `(is_breach, detail)` if a temporal value reaches Mode B (>= 2024-01-01Z)."""
    low = key.lower()
    # Check explicit datetime / datetime64 objects first
    if isinstance(val, (np.datetime64,)) or (
        isinstance(val, np.ndarray) and np.issubdtype(val.dtype, np.datetime64)
    ):
        return _check_datetime64_value(key, val)
    if isinstance(val, datetime.datetime):
        dt_utc = (
            val.replace(tzinfo=datetime.UTC) if val.tzinfo is None else val.astimezone(datetime.UTC)
        )
        if dt_utc >= datetime.datetime(2024, 1, 1, tzinfo=datetime.UTC):
            return True, f"{key}={dt_utc.isoformat()} >= 2024-01-01T00:00:00Z"
        return False, ""
    if isinstance(val, datetime.date):
        if val >= datetime.date(2024, 1, 1):
            return True, f"{key}={val.isoformat()} >= 2024-01-01"
        return False, ""
    if isinstance(val, str):
        s = val.strip()
        if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-":
            if s[:10] >= MODE_B_ISO_DATE_START:
                return True, f"{key}={val!r} >= {MODE_B_ISO_DATE_START!r}"
            return False, ""
        if len(s) >= 10 and s[4:5] == "/" and s[7:8] == "/":
            if s[:10].replace("/", "-") >= MODE_B_ISO_DATE_START:
                return True, f"{key}={val!r} >= {MODE_B_ISO_DATE_START!r}"
            return False, ""
        if len(s) >= 8 and s[:8].isdigit():
            d8 = int(s[:8])
            if 19_000_101 <= d8 <= 21_991_231 and d8 >= MODE_B_COMPACT_DATE_START:
                return True, f"{key}={val!r} >= {MODE_B_COMPACT_DATE_START}"
        return False, ""

    # Recursively inspect lists/tuples/sets of temporal values (epoch_days, iso_dates)
    if isinstance(val, (list, tuple, set, frozenset)) and _depth < _max_depth:
        for idx, elem in enumerate(val):
            if idx >= _max_seq_items:
                break
            breach, detail = _check_temporal_scalar_or_array(
                f"{key}[{idx}]", elem, _depth=_depth + 1, _max_depth=_max_depth
            )
            if breach:
                return True, detail
        return False, ""

    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return _check_int_temporal_max(key, low, int(val))

    max_v: float | None = None
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if math.isfinite(fv):
            max_v = fv
    elif isinstance(val, np.ndarray) and val.size > 0:
        if np.issubdtype(val.dtype, np.integer):
            return _check_int_temporal_max(key, low, int(np.max(val)))
        if np.issubdtype(val.dtype, np.floating):
            fin = np.isfinite(val)
            if bool(np.any(fin)):
                max_v = float(np.max(np.where(fin, val, -np.inf)))
        elif val.dtype.kind in ("U", "S", "O") and _depth < _max_depth:
            for idx, elem in enumerate(val.flat):
                if idx >= _max_seq_items:
                    break
                breach, detail = _check_temporal_scalar_or_array(
                    f"{key}[{idx}]", elem, _depth=_depth + 1, _max_depth=_max_depth
                )
                if breach:
                    return True, detail
            return False, ""
    elif isinstance(val, Tensor) and val.dtype != torch.bool and val.numel() > 0:
        if val.device.type == "cpu":
            if val.is_floating_point():
                v_safe = torch.where(
                    torch.isfinite(val),
                    val.detach().to(dtype=torch.float64),
                    torch.full_like(val.detach(), float("-inf"), dtype=torch.float64),
                )
                fv = float(torch.max(v_safe).item())
                if math.isfinite(fv):
                    max_v = fv
            else:
                return _check_int_temporal_max(key, low, int(torch.max(val.detach()).item()))

    if max_v is None:
        return False, ""
    return _check_numeric_temporal_max(key, low, max_v)


# ---------------------------------------------------------------------------
# Data Structures & Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExtremeProfilerConfig:
    """Configuration for `ExtremeFunctionProfiler` across `off`, `lightweight`, and `extreme`."""

    mode: ProfilerMode = "off"
    jsonl_path: Path | None = None
    enable_nvtx: bool = True
    enable_cuda_events: bool = True
    detect_hidden_syncs: bool = True
    flag_cpu_sync_ops_as_cuda_risk: bool = False
    check_strict_fp32: bool = True
    check_nan_inf: bool = True
    check_gradients: bool = True
    check_mode_b_seal: bool = True
    fail_fast_on_mode_b: bool = True
    fail_fast_on_precision: bool = False
    grad_norm_explode_threshold: float = 1e4
    max_samples_per_fn: int = 100_000
    max_records_in_memory: int = 10_000
    allowed_sync_subsystems: tuple[SubsystemName, ...] = ("checkpoint", "reporting")


@dataclass
class SyncEventRecord:
    """Single detected hidden host-device sync event inside a profiled function."""

    function_name: str
    subsystem: SubsystemName
    sync_op: str
    caller_file: str
    caller_line: int
    tensor_device: str
    during_cuda_capture: bool
    timestamp_s: float


@dataclass
class AnomalyRecord:
    """Single numerical, precision, gradient, shape, or Mode-B invariant violation."""

    kind: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM"]
    function_name: str
    subsystem: SubsystemName
    slot: str
    detail: str
    originated_here: bool = True
    timestamp_s: float = 0.0


@dataclass
class FunctionMetrics:
    """Aggregated per-function timing, memory, amplification, sync, and anomaly statistics."""

    function_name: str
    subsystem: SubsystemName
    call_count: int = 0
    graph_captured_calls: int = 0
    wall_samples_ms: list[float] = field(default_factory=list)
    cuda_samples_ms: list[float] = field(default_factory=list)
    rss_delta_total_bytes: int = 0
    rss_delta_max_bytes: int = 0
    cuda_alloc_delta_total_bytes: int = 0
    cuda_alloc_delta_max_bytes: int = 0
    cuda_reserved_delta_max_bytes: int = 0
    cuda_peak_alloc_bytes: int = 0
    input_bytes_total: int = 0
    output_bytes_total: int = 0
    sync_count: int = 0
    anomaly_count: int = 0

    def to_summary_dict(self) -> dict[str, Any]:
        wall = _percentiles_ms(self.wall_samples_ms)
        cuda = _percentiles_ms(self.cuda_samples_ms)
        write_amp = (
            float(self.output_bytes_total) / float(max(self.input_bytes_total, 1))
            if self.input_bytes_total > 0
            else 0.0
        )
        alloc_amp = (
            float(max(self.cuda_alloc_delta_total_bytes, 0))
            / float(max(self.output_bytes_total, 1))
            if self.output_bytes_total > 0
            else 0.0
        )
        return {
            "function_name": self.function_name,
            "subsystem": self.subsystem,
            "call_count": self.call_count,
            "graph_captured_calls": self.graph_captured_calls,
            "wall_p50_ms": wall["p50_ms"],
            "wall_p95_ms": wall["p95_ms"],
            "wall_p99_ms": wall["p99_ms"],
            "wall_max_ms": wall["max_ms"],
            "wall_total_ms": wall["total_ms"],
            "cuda_p50_ms": cuda["p50_ms"],
            "cuda_p95_ms": cuda["p95_ms"],
            "cuda_p99_ms": cuda["p99_ms"],
            "cuda_max_ms": cuda["max_ms"],
            "cuda_total_ms": cuda["total_ms"],
            "rss_delta_total_bytes": self.rss_delta_total_bytes,
            "rss_delta_max_bytes": self.rss_delta_max_bytes,
            "cuda_alloc_delta_total_bytes": self.cuda_alloc_delta_total_bytes,
            "cuda_alloc_delta_max_bytes": self.cuda_alloc_delta_max_bytes,
            "cuda_reserved_delta_max_bytes": self.cuda_reserved_delta_max_bytes,
            "cuda_peak_alloc_bytes": self.cuda_peak_alloc_bytes,
            "input_bytes_total": self.input_bytes_total,
            "output_bytes_total": self.output_bytes_total,
            "io_write_amplification": write_amp,
            "cuda_alloc_amplification": alloc_amp,
            "sync_count": self.sync_count,
            "anomaly_count": self.anomaly_count,
        }


# ---------------------------------------------------------------------------
# Dynamic Hidden GPU-CPU Sync Detector
# ---------------------------------------------------------------------------


def _find_external_caller() -> tuple[str, int]:
    """Return `(filename, lineno)` of the first stack frame outside this profiler module."""
    this_file = str(Path(__file__).resolve())
    frame = inspect.currentframe()
    try:
        while frame is not None:
            fname = str(Path(frame.f_code.co_filename).resolve())
            if fname != this_file:
                return frame.f_code.co_filename, int(frame.f_lineno)
            frame = frame.f_back
    finally:
        del frame
    return "<unknown>", 0


_SYNC_GUARD_LOCK = threading.Lock()
_ACTIVE_SYNC_GUARDS: list[HiddenSyncGuard] = []
_ORIG_SYNC_HOOKS: dict[str, Any] = {}


def _has_bool_tensor_index(idx: Any) -> bool:
    if isinstance(idx, Tensor):
        return idx.dtype == torch.bool
    if isinstance(idx, tuple):
        return any(isinstance(el, Tensor) and el.dtype == torch.bool for el in idx)
    return False


def _is_cpu_to_target(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> bool:
    target = kwargs.get("device")
    if target is None and args:
        a0 = args[0]
        if isinstance(a0, (str, torch.device)):
            target = a0
        elif isinstance(a0, Tensor):
            target = a0.device
    if target is None:
        return False
    if isinstance(target, torch.device):
        return target.type == "cpu"
    if isinstance(target, str):
        return target.split(":", 1)[0].strip().lower() == "cpu"
    return False


def _notify_sync_guards_tensor(op_name: str, tensor: Tensor) -> None:
    guards = tuple(_ACTIVE_SYNC_GUARDS)
    if not guards:
        return
    dev_str = str(tensor.device)
    for g in guards:
        prof = g._profiler
        if not prof._in_internal() and g._should_flag_tensor(tensor):
            with prof._internal_scope():
                prof._record_sync_event(op_name, dev_str)


def _notify_sync_guards_cuda(op_name: str) -> None:
    guards = tuple(_ACTIVE_SYNC_GUARDS)
    if not guards:
        return
    for g in guards:
        prof = g._profiler
        if not prof._in_internal():
            with prof._internal_scope():
                prof._record_sync_event(op_name, "cuda")


def _install_global_sync_hooks_locked() -> None:
    """Install a single shared dispatcher layer for all active `HiddenSyncGuard` instances."""
    orig_cuda_sync = torch.cuda.synchronize
    orig_item = Tensor.item
    orig_tolist = Tensor.tolist
    orig_cpu = Tensor.cpu
    orig_numpy = Tensor.numpy
    orig_nonzero = Tensor.nonzero
    orig_getitem = Tensor.__getitem__
    orig_setitem = Tensor.__setitem__
    orig_bool = Tensor.__bool__
    orig_float = Tensor.__float__
    orig_int = Tensor.__int__
    orig_to = Tensor.to
    orig_masked_select = Tensor.masked_select
    orig_unique = Tensor.unique
    orig_torch_nonzero = torch.nonzero
    orig_torch_unique = torch.unique
    orig_torch_where = torch.where
    orig_torch_masked_select = torch.masked_select

    _ORIG_SYNC_HOOKS.clear()
    _ORIG_SYNC_HOOKS.update(
        {
            "cuda_sync": orig_cuda_sync,
            "item": orig_item,
            "tolist": orig_tolist,
            "cpu": orig_cpu,
            "numpy": orig_numpy,
            "nonzero": orig_nonzero,
            "getitem": orig_getitem,
            "setitem": orig_setitem,
            "bool": orig_bool,
            "float": orig_float,
            "int": orig_int,
            "to": orig_to,
            "masked_select": orig_masked_select,
            "unique": orig_unique,
            "torch_nonzero": orig_torch_nonzero,
            "torch_unique": orig_torch_unique,
            "torch_where": orig_torch_where,
            "torch_masked_select": orig_torch_masked_select,
        }
    )

    @functools.wraps(orig_cuda_sync)
    def _w_cuda_sync(*args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_cuda("torch.cuda.synchronize")
        return orig_cuda_sync(*args, **kwargs)

    def _w_item(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.item", self_t)
        return orig_item(self_t, *args, **kwargs)

    def _w_tolist(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.tolist", self_t)
        return orig_tolist(self_t, *args, **kwargs)

    def _w_cpu(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.cpu", self_t)
        return orig_cpu(self_t, *args, **kwargs)

    def _w_numpy(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.numpy", self_t)
        return orig_numpy(self_t, *args, **kwargs)

    def _w_nonzero(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.nonzero", self_t)
        return orig_nonzero(self_t, *args, **kwargs)

    def _w_getitem(self_t: Tensor, idx: Any) -> Any:
        if _has_bool_tensor_index(idx):
            _notify_sync_guards_tensor("Tensor.__getitem__[bool_mask]", self_t)
        return orig_getitem(self_t, idx)

    def _w_setitem(self_t: Tensor, idx: Any, val: Any) -> Any:
        if _has_bool_tensor_index(idx):
            _notify_sync_guards_tensor("Tensor.__setitem__[bool_mask]", self_t)
        return orig_setitem(self_t, idx, val)

    def _w_bool(self_t: Tensor) -> bool:
        _notify_sync_guards_tensor("Tensor.__bool__", self_t)
        return bool(orig_bool(self_t))

    def _w_float(self_t: Tensor) -> float:
        _notify_sync_guards_tensor("Tensor.__float__", self_t)
        return float(orig_float(self_t))

    def _w_int(self_t: Tensor) -> int:
        _notify_sync_guards_tensor("Tensor.__int__", self_t)
        return int(orig_int(self_t))

    def _w_to(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        if _is_cpu_to_target(args, kwargs):
            _notify_sync_guards_tensor("Tensor.to('cpu')", self_t)
        return orig_to(self_t, *args, **kwargs)

    def _w_masked_select(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.masked_select", self_t)
        return orig_masked_select(self_t, *args, **kwargs)

    def _w_unique(self_t: Tensor, *args: Any, **kwargs: Any) -> Any:
        _notify_sync_guards_tensor("Tensor.unique", self_t)
        return orig_unique(self_t, *args, **kwargs)

    def _w_torch_nonzero(*args: Any, **kwargs: Any) -> Any:
        t0 = args[0] if args else kwargs.get("input")
        if isinstance(t0, Tensor):
            _notify_sync_guards_tensor("torch.nonzero", t0)
        return orig_torch_nonzero(*args, **kwargs)

    def _w_torch_unique(*args: Any, **kwargs: Any) -> Any:
        t0 = args[0] if args else kwargs.get("input")
        if isinstance(t0, Tensor):
            _notify_sync_guards_tensor("torch.unique", t0)
        return orig_torch_unique(*args, **kwargs)

    def _w_torch_where(*args: Any, **kwargs: Any) -> Any:
        # Only 1-arg `torch.where(condition)` triggers nonzero/host sync (3-arg is branchless!)
        is_one_arg = (
            len(args) == 1
            and "input" not in kwargs
            and "other" not in kwargs
            and "x" not in kwargs
            and "y" not in kwargs
        ) or (len(args) == 0 and "condition" in kwargs and len(kwargs) == 1)
        if is_one_arg:
            cond = args[0] if args else kwargs["condition"]
            if isinstance(cond, Tensor):
                _notify_sync_guards_tensor("torch.where(mask)", cond)
        return orig_torch_where(*args, **kwargs)

    def _w_torch_masked_select(*args: Any, **kwargs: Any) -> Any:
        t0 = args[0] if args else kwargs.get("input")
        if isinstance(t0, Tensor):
            _notify_sync_guards_tensor("torch.masked_select", t0)
        return orig_torch_masked_select(*args, **kwargs)

    torch.cuda.synchronize = _w_cuda_sync  # type: ignore[assignment]
    Tensor.item = _w_item  # type: ignore[method-assign]
    Tensor.tolist = _w_tolist  # type: ignore[method-assign]
    Tensor.cpu = _w_cpu  # type: ignore[method-assign]
    Tensor.numpy = _w_numpy  # type: ignore[method-assign]
    Tensor.nonzero = _w_nonzero  # type: ignore[method-assign]
    Tensor.__getitem__ = _w_getitem  # type: ignore[method-assign]
    Tensor.__setitem__ = _w_setitem  # type: ignore[method-assign]
    Tensor.__bool__ = _w_bool  # type: ignore[method-assign]
    Tensor.__float__ = _w_float  # type: ignore[method-assign]
    Tensor.__int__ = _w_int  # type: ignore[method-assign]
    Tensor.to = _w_to  # type: ignore[method-assign]
    Tensor.masked_select = _w_masked_select  # type: ignore[method-assign]
    Tensor.unique = _w_unique  # type: ignore[method-assign]
    torch.nonzero = _w_torch_nonzero  # type: ignore[assignment]
    torch.unique = _w_torch_unique  # type: ignore[assignment]
    torch.where = _w_torch_where  # type: ignore[assignment]
    torch.masked_select = _w_torch_masked_select  # type: ignore[assignment]


def _uninstall_global_sync_hooks_locked() -> None:
    """Restore all original PyTorch methods once active guard refcount hits 0."""
    if not _ORIG_SYNC_HOOKS:
        return
    torch.cuda.synchronize = _ORIG_SYNC_HOOKS["cuda_sync"]  # type: ignore[assignment]
    Tensor.item = _ORIG_SYNC_HOOKS["item"]  # type: ignore[method-assign]
    Tensor.tolist = _ORIG_SYNC_HOOKS["tolist"]  # type: ignore[method-assign]
    Tensor.cpu = _ORIG_SYNC_HOOKS["cpu"]  # type: ignore[method-assign]
    Tensor.numpy = _ORIG_SYNC_HOOKS["numpy"]  # type: ignore[method-assign]
    Tensor.nonzero = _ORIG_SYNC_HOOKS["nonzero"]  # type: ignore[method-assign]
    Tensor.__getitem__ = _ORIG_SYNC_HOOKS["getitem"]  # type: ignore[method-assign]
    Tensor.__setitem__ = _ORIG_SYNC_HOOKS["setitem"]  # type: ignore[method-assign]
    Tensor.__bool__ = _ORIG_SYNC_HOOKS["bool"]  # type: ignore[method-assign]
    Tensor.__float__ = _ORIG_SYNC_HOOKS["float"]  # type: ignore[method-assign]
    Tensor.__int__ = _ORIG_SYNC_HOOKS["int"]  # type: ignore[method-assign]
    Tensor.to = _ORIG_SYNC_HOOKS["to"]  # type: ignore[method-assign]
    Tensor.masked_select = _ORIG_SYNC_HOOKS["masked_select"]  # type: ignore[method-assign]
    Tensor.unique = _ORIG_SYNC_HOOKS["unique"]  # type: ignore[method-assign]
    torch.nonzero = _ORIG_SYNC_HOOKS["torch_nonzero"]  # type: ignore[assignment]
    torch.unique = _ORIG_SYNC_HOOKS["torch_unique"]  # type: ignore[assignment]
    torch.where = _ORIG_SYNC_HOOKS["torch_where"]  # type: ignore[assignment]
    torch.masked_select = _ORIG_SYNC_HOOKS["torch_masked_select"]  # type: ignore[assignment]
    _ORIG_SYNC_HOOKS.clear()


class HiddenSyncGuard:
    """Thread-safe, refcounted context manager intercepting GPU-CPU sync ops in hot paths.

    Uses a single global dispatcher stack under `_SYNC_GUARD_LOCK`, guaranteeing safe
    nested AND out-of-order entry/exit without leaving monkeypatched PyTorch methods behind.
    """

    def __init__(self, profiler: ExtremeFunctionProfiler) -> None:
        self._profiler = profiler
        self._active = False

    def _should_flag_tensor(self, t: Tensor) -> bool:
        if t.device.type == "cuda":
            return True
        return bool(self._profiler.config.flag_cpu_sync_ops_as_cuda_risk)

    def __enter__(self) -> HiddenSyncGuard:
        if self._profiler.config.mode != "extreme" or not self._profiler.config.detect_hidden_syncs:
            return self
        with _SYNC_GUARD_LOCK:
            if self._active:
                return self
            if not _ACTIVE_SYNC_GUARDS:
                _install_global_sync_hooks_locked()
            _ACTIVE_SYNC_GUARDS.append(self)
            self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        with _SYNC_GUARD_LOCK:
            if not self._active:
                return
            self._active = False
            try:
                _ACTIVE_SYNC_GUARDS.remove(self)
            except ValueError:
                pass
            if not _ACTIVE_SYNC_GUARDS:
                _uninstall_global_sync_hooks_locked()


# ---------------------------------------------------------------------------
# Static AST Hidden-Sync Scanner (Zero-Runtime CI / Pre-Flight Gate)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticSyncFinding:
    """Static AST finding for a potential GPU-CPU host sync inside a Python file."""

    file: str
    line: int
    function: str
    op: str
    snippet: str


_SYNC_ATTR_NAMES: frozenset[str] = frozenset(
    {"item", "tolist", "cpu", "numpy", "nonzero", "masked_select", "unique"}
)
_TORCH_SYNC_FUNCS: frozenset[str] = frozenset({"nonzero", "unique", "masked_select"})
_TENSOR_SCALAR_REDUCTIONS: frozenset[str] = frozenset(
    {"any", "all", "sum", "mean", "max", "min", "norm"}
)
_HOST_METADATA_ATTRS: frozenset[str] = frozenset(
    {
        "numel",
        "shape",
        "ndim",
        "dim",
        "size",
        "element_size",
        "stride",
        "dtype",
        "device",
        "is_cuda",
        "is_cpu",
        "is_floating_point",
        "is_contiguous",
        "requires_grad",
    }
)


def _ast_is_cpu_arg(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.split(":", 1)[0].strip().lower() == "cpu"
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
        if expr.func.attr == "device" and expr.args:
            return _ast_is_cpu_arg(expr.args[0])
    return False


def scan_file_for_hidden_syncs(path: Path) -> list[StaticSyncFinding]:
    """Scan a Python file via AST for all hidden GPU-CPU sync & dynamic-shape ops."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path))
    findings: list[StaticSyncFinding] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.fn_stack: list[str] = ["<module>"]
            self.tensor_scopes: list[set[str]] = [set()]
            self.bool_tensor_scopes: list[set[str]] = [set()]

        def _is_tensor_expr(self, expr: ast.expr) -> bool:
            if isinstance(expr, ast.Name):
                return any(expr.id in s for s in self.tensor_scopes)
            if isinstance(expr, ast.Attribute) and expr.attr in _HOST_METADATA_ATTRS:
                return False
            if isinstance(expr, ast.Subscript):
                # e.g. `x.shape[0]` is pure Python int metadata (NOT a tensor element sync!)
                if (
                    isinstance(expr.value, ast.Attribute)
                    and expr.value.attr in _HOST_METADATA_ATTRS
                ):
                    return False
                return self._is_tensor_expr(expr.value)
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
                if expr.func.attr in _HOST_METADATA_ATTRS:
                    return False
                val_txt = ast.unparse(expr.func.value)
                if val_txt == "torch" or expr.func.attr in _TENSOR_SCALAR_REDUCTIONS:
                    return True
            if isinstance(expr, ast.Compare):
                return self._is_tensor_expr(expr.left) or any(
                    self._is_tensor_expr(c) for c in expr.comparators
                )
            return False

        def _is_bool_tensor_expr(self, expr: ast.expr) -> bool:
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Invert):
                return True
            if isinstance(expr, ast.Compare):
                return True
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.BitAnd, ast.BitOr)):
                return True
            if isinstance(expr, ast.Name):
                if any(expr.id in s for s in self.bool_tensor_scopes):
                    return True
                low = expr.id.lower()
                if "mask" in low or "bool" in low:
                    return True
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute):
                if expr.func.attr in ("isnan", "isinf", "isfinite"):
                    return True
                for kw in expr.keywords:
                    if kw.arg == "dtype" and "bool" in ast.unparse(kw.value):
                        return True
            return False

        def _enter_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            self.fn_stack.append(node.name)
            t_vars: set[str] = set()
            b_vars: set[str] = set()
            for arg in (
                list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            ):
                if arg.annotation is not None and "Tensor" in ast.unparse(arg.annotation):
                    t_vars.add(arg.arg)
                    if "mask" in arg.arg.lower() or "bool" in arg.arg.lower():
                        b_vars.add(arg.arg)
            self.tensor_scopes.append(t_vars)
            self.bool_tensor_scopes.append(b_vars)

        def _exit_fn(self) -> None:
            self.fn_stack.pop()
            self.tensor_scopes.pop()
            self.bool_tensor_scopes.pop()

        def _visit_fn_body_and_defaults(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            # Skip type annotations (`arg.annotation`, `node.returns`) so PEP-604 unions
            # like `tuple[Any, int | None]` never trigger `subscript[bool_mask]` false positives!
            for dec in node.decorator_list:
                self.visit(dec)
            for default in node.args.defaults:
                if default is not None:
                    self.visit(default)
            for kw_def in node.args.kw_defaults:
                if kw_def is not None:
                    self.visit(kw_def)
            for stmt in node.body:
                self.visit(stmt)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._enter_fn(node)
            self._visit_fn_body_and_defaults(node)
            self._exit_fn()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._enter_fn(node)
            self._visit_fn_body_and_defaults(node)
            self._exit_fn()

        def visit_Assign(self, node: ast.Assign) -> None:
            if self._is_tensor_expr(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        self.tensor_scopes[-1].add(tgt.id)
                        if self._is_bool_tensor_expr(node.value):
                            self.bool_tensor_scopes[-1].add(tgt.id)
            self.generic_visit(node)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            if isinstance(node.target, ast.Name):
                if "Tensor" in ast.unparse(node.annotation):
                    self.tensor_scopes[-1].add(node.target.id)
                if node.value is not None and self._is_bool_tensor_expr(node.value):
                    self.bool_tensor_scopes[-1].add(node.target.id)
            # Visit target & value ONLY (skip `node.annotation` PEP-604 union subscripts!)
            self.visit(node.target)
            if node.value is not None:
                self.visit(node.value)

        def _record(self, node: ast.AST, op: str) -> None:
            findings.append(
                StaticSyncFinding(
                    file=str(path),
                    line=int(getattr(node, "lineno", 0)),
                    function=self.fn_stack[-1],
                    op=op,
                    snippet=ast.unparse(node)[:120],
                )
            )

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                val_txt = ast.unparse(node.func.value)
                if val_txt == "torch" and attr in _TORCH_SYNC_FUNCS:
                    self._record(node, f"torch.{attr}()")
                elif val_txt == "torch" and attr == "where":
                    is_one_arg = (len(node.args) == 1 and not node.keywords) or (
                        len(node.args) == 0
                        and len(node.keywords) == 1
                        and node.keywords[0].arg == "condition"
                    )
                    if is_one_arg:
                        self._record(node, "torch.where(mask)")
                elif attr in _SYNC_ATTR_NAMES:
                    self._record(node, f".{attr}()")
                elif attr == "to":
                    has_cpu = (bool(node.args) and _ast_is_cpu_arg(node.args[0])) or any(
                        kw.arg == "device" and _ast_is_cpu_arg(kw.value) for kw in node.keywords
                    )
                    if has_cpu:
                        self._record(node, ".to('cpu')")
                elif attr == "synchronize" and "cuda" in val_txt:
                    self._record(node, "torch.cuda.synchronize()")
            elif isinstance(node.func, ast.Name) and node.func.id in ("bool", "float", "int"):
                if len(node.args) == 1 and self._is_tensor_expr(node.args[0]):
                    self._record(node, f"{node.func.id}(tensor)")
            # Skip runtime type expression arg in `cast(TypeExpr, expr)` / `typing.cast(...)`
            is_typing_cast = (isinstance(node.func, ast.Name) and node.func.id == "cast") or (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "cast"
                and ast.unparse(node.func.value) in ("typing", "t")
            )
            if is_typing_cast and len(node.args) >= 2:
                for arg_node in node.args[1:]:
                    self.visit(arg_node)
                for kw_node in node.keywords:
                    self.visit(kw_node.value)
                return
            self.generic_visit(node)

        def visit_TypeAlias(self, node: ast.AST) -> None:
            # Python 3.12 `type MyAlias = dict[str, int | None]`: type-only expression
            return

        @staticmethod
        def _is_typing_container_expr(expr: ast.AST) -> bool:
            typing_names = {
                "dict",
                "list",
                "tuple",
                "set",
                "frozenset",
                "type",
                "Dict",
                "List",
                "Tuple",
                "Set",
                "FrozenSet",
                "Type",
                "Sequence",
                "MutableSequence",
                "Mapping",
                "MutableMapping",
                "Callable",
                "Iterable",
                "Iterator",
                "AsyncIterable",
                "AsyncIterator",
                "Generator",
                "AsyncGenerator",
                "Coroutine",
                "Awaitable",
                "Union",
                "Optional",
                "Literal",
                "Annotated",
                "ClassVar",
                "Final",
                "Generic",
                "Protocol",
                "AbstractSet",
                "Collection",
                "Container",
                "ContextManager",
                "AsyncContextManager",
                "DefaultDict",
                "OrderedDict",
                "Counter",
                "Deque",
                "ChainMap",
                "Required",
                "NotRequired",
                "NDArray",
            }
            if isinstance(expr, ast.Name):
                return expr.id in typing_names
            if isinstance(expr, ast.Attribute):
                return expr.attr in typing_names
            return False

        @staticmethod
        def _contains_none_union(expr: ast.AST) -> bool:
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
                if (isinstance(expr.left, ast.Constant) and expr.left.value is None) or (
                    isinstance(expr.right, ast.Constant) and expr.right.value is None
                ):
                    return True
                return _Visitor._contains_none_union(expr.left) or _Visitor._contains_none_union(
                    expr.right
                )
            return False

        def visit_Subscript(self, node: ast.Subscript) -> None:
            # Skip runtime PEP-604 / generic type expressions like `dict[str, int | None]`
            if self._is_typing_container_expr(node.value):
                return
            sl = node.slice
            if isinstance(sl, ast.Tuple):
                is_bool_idx = any(
                    (not self._contains_none_union(el)) and self._is_bool_tensor_expr(el)
                    for el in sl.elts
                )
            else:
                is_bool_idx = (not self._contains_none_union(sl)) and self._is_bool_tensor_expr(sl)
            if is_bool_idx:
                if isinstance(node.ctx, ast.Store):
                    op_lbl = "subscript_assign[bool_mask]"
                elif isinstance(sl, ast.UnaryOp) and isinstance(sl.op, ast.Invert):
                    op_lbl = "subscript[~mask]"
                else:
                    op_lbl = "subscript[bool_mask]"
                self._record(node, op_lbl)
            self.generic_visit(node)

    _Visitor().visit(tree)
    return findings


def scan_paths_for_hidden_syncs(paths: Sequence[Path]) -> list[StaticSyncFinding]:
    """Scan a list of Python files or directories for hidden host-device sync patterns."""
    out: list[StaticSyncFinding] = []
    for p in paths:
        if p.is_dir():
            for py in sorted(p.rglob("*.py")):
                out.extend(scan_file_for_hidden_syncs(py))
        elif p.is_file() and p.suffix == ".py":
            out.extend(scan_file_for_hidden_syncs(p))
    return out


# ---------------------------------------------------------------------------
# Core 3-Mode Extreme Function Profiler & Inconsistency Watchdog
# ---------------------------------------------------------------------------


class ExtremeFunctionProfiler:
    """3-mode (`off` / `lightweight` / `extreme`) per-function profiler & invariant watchdog."""

    def __init__(self, config: ExtremeProfilerConfig | None = None) -> None:
        self.config: ExtremeProfilerConfig = config or ExtremeProfilerConfig(mode="off")
        self._lock = threading.RLock()
        self._local = threading.local()
        self._metrics: dict[tuple[SubsystemName, str], FunctionMetrics] = {}
        self._pending_cuda_events: list[tuple[tuple[SubsystemName, str], Any, Any]] = []
        self._sync_events: list[SyncEventRecord] = []
        self._anomalies: list[AnomalyRecord] = []
        self._first_nan_culprit: AnomalyRecord | None = None
        self._first_inf_culprit: AnomalyRecord | None = None
        self._jsonl_fp: Any = None
        self._sync_guard: HiddenSyncGuard | None = None
        self._grad_hook_registry: dict[
            int, tuple[weakref.ref[Tensor], set[tuple[str, str, str]]]
        ] = {}

        if self.config.mode != "off" and self.config.jsonl_path is not None:
            self.config.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            self._jsonl_fp = self.config.jsonl_path.open("w", encoding="utf-8")

    # -- Internal reentrancy & call-stack helpers (thread-local, zero global contention) --

    def _in_internal(self) -> bool:
        return int(getattr(self._local, "internal_depth", 0)) > 0

    @contextlib.contextmanager
    def _internal_scope(self) -> Iterator[None]:
        cur = int(getattr(self._local, "internal_depth", 0))
        self._local.internal_depth = cur + 1
        try:
            yield
        finally:
            self._local.internal_depth = cur

    def _call_stack(self) -> list[tuple[SubsystemName, str]]:
        st = getattr(self._local, "call_stack", None)
        if st is None:
            st = []
            self._local.call_stack = st
        return st

    def _origin_stack(self) -> list[dict[str, bool]]:
        st = getattr(self._local, "origin_stack", None)
        if st is None:
            st = []
            self._local.origin_stack = st
        return st

    def _register_dedup_grad_hook(
        self, tensor: Tensor, *, subsystem: SubsystemName, fn_name: str, slot: str
    ) -> None:
        tid = id(tensor)
        key = (subsystem, fn_name, slot)
        with self._lock:
            entry = self._grad_hook_registry.get(tid)
            if entry is not None and entry[0]() is tensor:
                if key in entry[1]:
                    return
                entry[1].add(key)
            else:
                seen: set[tuple[str, str, str]] = {key}

                def _evict(dead_ref: weakref.ref[Tensor], _tid: int = tid) -> None:
                    with self._lock:
                        cur = self._grad_hook_registry.get(_tid)
                        if cur is not None and cur[0] is dead_ref:
                            self._grad_hook_registry.pop(_tid, None)

                self._grad_hook_registry[tid] = (weakref.ref(tensor, _evict), seen)
        tensor.register_hook(
            lambda g, _sub=subsystem, _fn=fn_name, _s=slot: self.check_gradient_tensor(
                g, subsystem=_sub, fn_name=_fn, slot=_s
            )
        )

    def _get_or_create_metrics(self, subsystem: SubsystemName, fn_name: str) -> FunctionMetrics:
        key = (subsystem, fn_name)
        m = self._metrics.get(key)
        if m is None:
            m = FunctionMetrics(function_name=fn_name, subsystem=subsystem)
            self._metrics[key] = m
        return m

    def _emit_jsonl(self, record: dict[str, Any]) -> None:
        if self._jsonl_fp is None:
            return
        line = json.dumps(_sanitize_json_value(record), allow_nan=False, separators=(",", ":"))
        with self._lock:
            self._jsonl_fp.write(line + "\n")

    def _record_anomaly(self, rec: AnomalyRecord) -> None:
        with self._lock:
            m = self._get_or_create_metrics(rec.subsystem, rec.function_name)
            m.anomaly_count += 1
            if len(self._anomalies) < self.config.max_records_in_memory:
                self._anomalies.append(rec)
            if (
                rec.kind == "nan_detected"
                and self._first_nan_culprit is None
                and rec.originated_here
            ):
                self._first_nan_culprit = rec
            if (
                rec.kind == "inf_detected"
                and self._first_inf_culprit is None
                and rec.originated_here
            ):
                self._first_inf_culprit = rec
        self._emit_jsonl({"record_type": "anomaly", **asdict(rec)})

    def _record_sync_event(self, sync_op: str, tensor_device: str) -> None:
        stack = self._call_stack()
        if not stack:
            return
        subsystem, fn_name = stack[-1]
        if subsystem in self.config.allowed_sync_subsystems:
            return
        c_file, c_line = _find_external_caller()
        capturing = _is_cuda_stream_capturing()
        ev = SyncEventRecord(
            function_name=fn_name,
            subsystem=subsystem,
            sync_op=sync_op,
            caller_file=c_file,
            caller_line=c_line,
            tensor_device=tensor_device,
            during_cuda_capture=capturing,
            timestamp_s=time.time(),
        )
        with self._lock:
            m = self._get_or_create_metrics(subsystem, fn_name)
            m.sync_count += 1
            if len(self._sync_events) < self.config.max_records_in_memory:
                self._sync_events.append(ev)
        self._emit_jsonl({"record_type": "sync", **asdict(ev)})

    # -- Lifecycle context manager --

    def __enter__(self) -> ExtremeFunctionProfiler:
        if self.config.mode == "extreme" and self.config.detect_hidden_syncs:
            self._sync_guard = HiddenSyncGuard(self)
            self._sync_guard.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Disable runtime sync guard, resolve deferred CUDA events, and close JSONL stream."""
        if self._sync_guard is not None:
            self._sync_guard.__exit__(None, None, None)
            self._sync_guard = None
        self.flush_cuda_events()
        if self._jsonl_fp is not None:
            with self._lock:
                self._jsonl_fp.flush()
                self._jsonl_fp.close()
                self._jsonl_fp = None

    def flush_cuda_events(self) -> None:
        """Resolve deferred non-blocking CUDA Event pairs offline (NEVER called during capture)."""
        if not self._pending_cuda_events or not torch.cuda.is_available():
            return
        if _is_cuda_stream_capturing():
            return
        with self._internal_scope():
            torch.cuda.synchronize()
            with self._lock:
                pending = list(self._pending_cuda_events)
                self._pending_cuda_events.clear()
            for (subsystem, fn_name), ev_start, ev_end in pending:
                try:
                    ms = float(ev_start.elapsed_time(ev_end))
                except Exception:
                    continue
                with self._lock:
                    m = self._get_or_create_metrics(subsystem, fn_name)
                    if len(m.cuda_samples_ms) < self.config.max_samples_per_fn:
                        m.cuda_samples_ms.append(ms)

    # -- Watchdog Checks (executed inside _internal_scope so zero self-sync false positives) --

    def _check_global_precision_state(self, subsystem: SubsystemName, fn_name: str) -> None:
        if not self.config.check_strict_fp32:
            return
        now = time.time()
        if torch.is_autocast_enabled("cuda"):
            rec = AnomalyRecord(
                kind="autocast_enabled",
                severity="CRITICAL",
                function_name=fn_name,
                subsystem=subsystem,
                slot="global.cuda_autocast",
                detail="CUDA autocast is active under strict IEEE-754 FP32 policy",
                timestamp_s=now,
            )
            self._record_anomaly(rec)
            if self.config.fail_fast_on_precision:
                raise PrecisionViolationError(rec.detail)
        if torch.is_autocast_enabled("cpu"):
            rec = AnomalyRecord(
                kind="autocast_enabled",
                severity="CRITICAL",
                function_name=fn_name,
                subsystem=subsystem,
                slot="global.cpu_autocast",
                detail="CPU autocast is active under strict IEEE-754 FP32 policy",
                timestamp_s=now,
            )
            self._record_anomaly(rec)
            if self.config.fail_fast_on_precision:
                raise PrecisionViolationError(rec.detail)
        if torch.cuda.is_available():
            if bool(torch.backends.cuda.matmul.allow_tf32) or bool(torch.backends.cudnn.allow_tf32):
                rec = AnomalyRecord(
                    kind="tf32_enabled",
                    severity="CRITICAL",
                    function_name=fn_name,
                    subsystem=subsystem,
                    slot="global.allow_tf32",
                    detail="allow_tf32=True detected under strict IEEE-754 FP32 policy",
                    timestamp_s=now,
                )
                self._record_anomaly(rec)
                if self.config.fail_fast_on_precision:
                    raise PrecisionViolationError(rec.detail)
            if torch.get_float32_matmul_precision() != "highest":
                rec = AnomalyRecord(
                    kind="matmul_precision_degraded",
                    severity="CRITICAL",
                    function_name=fn_name,
                    subsystem=subsystem,
                    slot="global.float32_matmul_precision",
                    detail=f"float32_matmul_precision={torch.get_float32_matmul_precision()!r}",
                    timestamp_s=now,
                )
                self._record_anomaly(rec)
                if self.config.fail_fast_on_precision:
                    raise PrecisionViolationError(rec.detail)

    def _inspect_tensors(
        self,
        named_tensors: Sequence[tuple[str, Tensor]],
        subsystem: SubsystemName,
        fn_name: str,
        *,
        capturing: bool,
        inputs_had_nan: bool = False,
        inputs_had_inf: bool = False,
        child_had_nan: bool = False,
        child_had_inf: bool = False,
        is_output: bool = False,
    ) -> tuple[int, bool, bool]:
        """Inspect tensors for bytes, strict FP32 dtype, and NaN/Inf origination."""
        total_bytes = 0
        any_nan = False
        any_inf = False
        now = time.time()

        for slot, t in named_tensors:
            total_bytes += _tensor_nbytes(t)
            if self.config.check_strict_fp32 and t.dtype in _SUB_FP32_FLOAT_DTYPES:
                rec = AnomalyRecord(
                    kind="sub_fp32_dtype",
                    severity="CRITICAL",
                    function_name=fn_name,
                    subsystem=subsystem,
                    slot=slot,
                    detail=f"Forbidden sub-FP32 dtype {t.dtype} (shape={tuple(t.shape)})",
                    timestamp_s=now,
                )
                self._record_anomaly(rec)
                if self.config.fail_fast_on_precision:
                    raise PrecisionViolationError(f"{fn_name} {slot}: {rec.detail}")

            # Never run host-read finite checks during active CUDAGraph capture!
            if (
                self.config.check_nan_inf
                and not capturing
                and t.is_floating_point()
                and t.numel() > 0
            ):
                t_det = t.detach()
                has_nan = bool(torch.isnan(t_det).any().item())
                has_inf = bool(torch.isinf(t_det).any().item())
                if has_nan:
                    any_nan = True
                    orig_here = (not inputs_had_nan and not child_had_nan) if is_output else False
                    self._record_anomaly(
                        AnomalyRecord(
                            kind="nan_detected",
                            severity="CRITICAL",
                            function_name=fn_name,
                            subsystem=subsystem,
                            slot=slot,
                            detail=f"NaN in {slot} (dtype={t.dtype}, shape={tuple(t.shape)})",
                            originated_here=orig_here,
                            timestamp_s=now,
                        )
                    )
                if has_inf:
                    any_inf = True
                    orig_here = (not inputs_had_inf and not child_had_inf) if is_output else False
                    self._record_anomaly(
                        AnomalyRecord(
                            kind="inf_detected",
                            severity="CRITICAL",
                            function_name=fn_name,
                            subsystem=subsystem,
                            slot=slot,
                            detail=f"Inf in {slot} (dtype={t.dtype}, shape={tuple(t.shape)})",
                            originated_here=orig_here,
                            timestamp_s=now,
                        )
                    )
        return total_bytes, any_nan, any_inf

    def _inspect_mode_b_seal(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        subsystem: SubsystemName,
        fn_name: str,
        *,
        sig: inspect.Signature | None = None,
    ) -> None:
        if not self.config.check_mode_b_seal:
            return
        candidates: list[tuple[str, str, Any]] = []  # (slot_path, key_hint, value)

        def _collect(obj: Any, slot: str, key_hint: str, depth: int) -> None:
            if obj is None or depth > 4:
                return
            # Always inspect explicit datetime / np.datetime64 regardless of key name (0 FP!)
            if isinstance(obj, (datetime.date, datetime.datetime, np.datetime64)) or (
                isinstance(obj, np.ndarray) and np.issubdtype(obj.dtype, np.datetime64)
            ):
                candidates.append((slot, key_hint or slot, obj))
                return
            if key_hint and _is_temporal_key(key_hint):
                candidates.append((slot, key_hint, obj))
                if not isinstance(obj, Mapping):
                    return
            if isinstance(obj, Mapping):
                for idx_m, (mk, mv) in enumerate(obj.items()):
                    if idx_m >= 256:
                        break
                    mks = str(mk)
                    _collect(mv, f"{slot}[{mks!r}]", mks, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for idx_s, elem in enumerate(obj):
                    if idx_s >= 64:
                        break
                    _collect(elem, f"{slot}[{idx_s}]", "", depth + 1)

        bound_used = False
        if sig is not None:
            try:
                bound = sig.bind_partial(*args, **kwargs)
                bound_used = True
                for pname, pval in bound.arguments.items():
                    _collect(pval, f"arg[{pname!r}]", pname, 0)
            except TypeError:
                bound_used = False

        if not bound_used:
            for k, v in kwargs.items():
                ks = str(k)
                _collect(v, f"kwarg[{ks!r}]", ks, 0)
            for idx, a in enumerate(args):
                _collect(a, f"arg[{idx}]", "", 0)

        for slot, key_hint, val in candidates:
            breach, detail = _check_temporal_scalar_or_array(key_hint, val)
            if breach:
                rec = AnomalyRecord(
                    kind="mode_b_temporal_breach",
                    severity="CRITICAL",
                    function_name=fn_name,
                    subsystem=subsystem,
                    slot=slot,
                    detail=f"Mode-B seal breach: {detail}",
                    originated_here=True,
                    timestamp_s=time.time(),
                )
                self._record_anomaly(rec)
                if self.config.fail_fast_on_mode_b:
                    raise ModeBSealViolationError(f"{fn_name} ({subsystem}): {rec.detail}")

    def check_gradient_tensor(
        self,
        grad: Tensor | None,
        *,
        subsystem: SubsystemName,
        fn_name: str,
        slot: str,
    ) -> None:
        """Inspect a backward gradient tensor for sub-FP32, NaN/Inf, dead-zero, or explosion."""
        if self.config.mode != "extreme" or not self.config.check_gradients or grad is None:
            return
        if _is_cuda_stream_capturing():
            return
        with self._internal_scope():
            now = time.time()
            if self.config.check_strict_fp32 and grad.dtype in _SUB_FP32_FLOAT_DTYPES:
                rec = AnomalyRecord(
                    kind="sub_fp32_grad_dtype",
                    severity="CRITICAL",
                    function_name=fn_name,
                    subsystem=subsystem,
                    slot=slot,
                    detail=f"Forbidden sub-FP32 gradient dtype {grad.dtype}",
                    timestamp_s=now,
                )
                self._record_anomaly(rec)
                if self.config.fail_fast_on_precision:
                    raise PrecisionViolationError(f"{fn_name} {slot}: {rec.detail}")
            if not grad.is_floating_point() or grad.numel() == 0:
                return
            g = grad.detach()
            if bool(torch.isnan(g).any().item()):
                self._record_anomaly(
                    AnomalyRecord(
                        kind="nan_detected",
                        severity="CRITICAL",
                        function_name=fn_name,
                        subsystem=subsystem,
                        slot=slot,
                        detail=f"NaN gradient in {slot} (shape={tuple(g.shape)})",
                        originated_here=True,
                        timestamp_s=now,
                    )
                )
                return
            if bool(torch.isinf(g).any().item()):
                self._record_anomaly(
                    AnomalyRecord(
                        kind="inf_detected",
                        severity="CRITICAL",
                        function_name=fn_name,
                        subsystem=subsystem,
                        slot=slot,
                        detail=f"Inf gradient in {slot} (shape={tuple(g.shape)})",
                        originated_here=True,
                        timestamp_s=now,
                    )
                )
                return
            g_norm = float(torch.linalg.vector_norm(g.to(dtype=torch.float64)).item())
            if g_norm == 0.0:
                self._record_anomaly(
                    AnomalyRecord(
                        kind="dead_zero_grad",
                        severity="HIGH",
                        function_name=fn_name,
                        subsystem=subsystem,
                        slot=slot,
                        detail=f"Dead-zero gradient norm=0.0 on {slot} (shape={tuple(g.shape)})",
                        timestamp_s=now,
                    )
                )
            elif g_norm > float(self.config.grad_norm_explode_threshold):
                self._record_anomaly(
                    AnomalyRecord(
                        kind="exploding_grad",
                        severity="HIGH",
                        function_name=fn_name,
                        subsystem=subsystem,
                        slot=slot,
                        detail=(
                            f"Exploding gradient norm={g_norm:.3e} > "
                            f"{self.config.grad_norm_explode_threshold:.3e} on {slot}"
                        ),
                        timestamp_s=now,
                    )
                )

    # -- Public Span & Decorator APIs --

    def span(
        self,
        name: str,
        *,
        subsystem: SubsystemName = "model_f1_f5",
        metadata: Mapping[str, Any] | None = None,
    ) -> contextlib.AbstractContextManager[None]:
        """Profile a named code block. Literal zero-cost `nullcontext()` in `off` mode."""
        if self.config.mode == "off":
            return contextlib.nullcontext()
        return self._active_span(name, subsystem=subsystem, metadata=metadata)

    @contextlib.contextmanager
    def _active_span(
        self,
        name: str,
        *,
        subsystem: SubsystemName,
        metadata: Mapping[str, Any] | None,
    ) -> Iterator[None]:
        mode = self.config.mode
        capturing = _is_cuda_stream_capturing()
        rss_before = 0
        alloc_before = 0
        res_before = 0
        if mode == "extreme":
            with self._internal_scope():
                self._check_global_precision_state(subsystem, name)
                if metadata is not None:
                    self._inspect_mode_b_seal((), metadata, subsystem, name)
                rss_before = _current_rss_bytes()
                if torch.cuda.is_available() and not capturing:
                    alloc_before = int(torch.cuda.memory_allocated())
                    res_before = int(torch.cuda.memory_reserved())

        ev_start: Any = None
        ev_end: Any = None
        if self.config.enable_cuda_events and torch.cuda.is_available() and not capturing:
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            ev_start.record()

        stack = self._call_stack()
        stack.append((subsystem, name))
        nvtx_pushed = False
        t0 = time.perf_counter_ns()
        try:
            if self.config.enable_nvtx:
                nvtx_pushed = _nvtx_push(f"{subsystem}::{name}")
            yield
        finally:
            t1 = time.perf_counter_ns()
            stack.pop()
            capturing_end = capturing or _is_cuda_stream_capturing()
            if ev_end is not None and not capturing_end:
                ev_end.record()
                with self._lock:
                    self._pending_cuda_events.append(((subsystem, name), ev_start, ev_end))
            _nvtx_pop(nvtx_pushed)
            wall_ms = (t1 - t0) * 1e-6

            rss_delta = 0
            alloc_delta = 0
            res_delta = 0
            peak_alloc = 0
            if mode == "extreme":
                with self._internal_scope():
                    rss_delta = _current_rss_bytes() - rss_before
                    if torch.cuda.is_available() and not capturing_end:
                        alloc_delta = int(torch.cuda.memory_allocated()) - alloc_before
                        res_delta = int(torch.cuda.memory_reserved()) - res_before
                        peak_alloc = int(torch.cuda.max_memory_allocated())

            with self._lock:
                m = self._get_or_create_metrics(subsystem, name)
                m.call_count += 1
                if capturing:
                    m.graph_captured_calls += 1
                if len(m.wall_samples_ms) < self.config.max_samples_per_fn:
                    m.wall_samples_ms.append(wall_ms)
                m.rss_delta_total_bytes += rss_delta
                m.rss_delta_max_bytes = max(m.rss_delta_max_bytes, rss_delta)
                m.cuda_alloc_delta_total_bytes += alloc_delta
                m.cuda_alloc_delta_max_bytes = max(m.cuda_alloc_delta_max_bytes, alloc_delta)
                m.cuda_reserved_delta_max_bytes = max(m.cuda_reserved_delta_max_bytes, res_delta)
                m.cuda_peak_alloc_bytes = max(m.cuda_peak_alloc_bytes, peak_alloc)

            self._emit_jsonl(
                {
                    "record_type": "call",
                    "subsystem": subsystem,
                    "function_name": name,
                    "wall_ms": wall_ms,
                    "rss_delta_bytes": rss_delta,
                    "cuda_alloc_delta_bytes": alloc_delta,
                    "graph_captured": capturing,
                }
            )

    def decorate(
        self,
        fn: _F,
        *,
        subsystem: SubsystemName = "model_f1_f5",
        name: str | None = None,
        expected_output_shape: Callable[..., tuple[int, ...] | None] | None = None,
    ) -> _F:
        """Wrap `fn` for per-function profiling. Returns `fn` untouched (`0-ULP`) in `off` mode."""
        if self.config.mode == "off":
            return fn
        fn_name = name or f"{fn.__module__}.{fn.__qualname__}"
        profiler = self
        try:
            cached_sig: inspect.Signature | None = inspect.signature(fn)
        except (ValueError, TypeError):
            cached_sig = None

        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if profiler.config.mode == "off":
                return fn(*args, **kwargs)
            if profiler.config.mode == "lightweight":
                with profiler._active_span(fn_name, subsystem=subsystem, metadata=None):
                    return fn(*args, **kwargs)

            capturing = _is_cuda_stream_capturing()
            in_bytes = 0
            in_nan = False
            in_inf = False
            in_1d_n: int | None = None
            with profiler._internal_scope():
                profiler._inspect_mode_b_seal(args, kwargs, subsystem, fn_name, sig=cached_sig)
                in_tensors = _iter_named_tensors(args, "arg") + _iter_named_tensors(kwargs, "kwarg")
                in_bytes, in_nan, in_inf = profiler._inspect_tensors(
                    in_tensors, subsystem, fn_name, capturing=capturing, is_output=False
                )
                if in_tensors and all(t.ndim == 1 for _, t in in_tensors):
                    n0 = int(in_tensors[0][1].shape[0])
                    if n0 >= 8 and all(int(t.shape[0]) == n0 for _, t in in_tensors):
                        in_1d_n = n0

            orig_stack = profiler._origin_stack()
            frame_flags = {"child_nan": False, "child_inf": False}
            orig_stack.append(frame_flags)
            out_nan = False
            out_inf = False
            try:
                with profiler._active_span(fn_name, subsystem=subsystem, metadata=None):
                    out = fn(*args, **kwargs)
            finally:
                orig_stack.pop()
                if orig_stack:
                    if frame_flags["child_nan"]:
                        orig_stack[-1]["child_nan"] = True
                    if frame_flags["child_inf"]:
                        orig_stack[-1]["child_inf"] = True

            capturing_post = capturing or _is_cuda_stream_capturing()
            with profiler._internal_scope():
                out_tensors = _iter_named_tensors(out, "output")
                out_bytes, out_nan, out_inf = profiler._inspect_tensors(
                    out_tensors,
                    subsystem,
                    fn_name,
                    capturing=capturing_post,
                    inputs_had_nan=in_nan,
                    inputs_had_inf=in_inf,
                    child_had_nan=frame_flags["child_nan"],
                    child_had_inf=frame_flags["child_inf"],
                    is_output=True,
                )
                if orig_stack:
                    if out_nan:
                        orig_stack[-1]["child_nan"] = True
                    if out_inf:
                        orig_stack[-1]["child_inf"] = True
                if expected_output_shape is not None and out_tensors:
                    exp_sh = expected_output_shape(*args, **kwargs)
                    got_sh = tuple(out_tensors[0][1].shape)
                    if exp_sh is not None and got_sh != exp_sh:
                        profiler._record_anomaly(
                            AnomalyRecord(
                                kind="shape_mismatch",
                                severity="HIGH",
                                function_name=fn_name,
                                subsystem=subsystem,
                                slot=out_tensors[0][0],
                                detail=f"Expected output shape {exp_sh}, got {got_sh}",
                                timestamp_s=time.time(),
                            )
                        )
                elif in_1d_n is not None:
                    for slot, ot in out_tensors:
                        if ot.ndim == 2 and tuple(ot.shape) == (in_1d_n, in_1d_n):
                            profiler._record_anomaly(
                                AnomalyRecord(
                                    kind="silent_broadcast_suspected",
                                    severity="HIGH",
                                    function_name=fn_name,
                                    subsystem=subsystem,
                                    slot=slot,
                                    detail=f"1D[{in_1d_n}] inputs expanded to 2D{tuple(ot.shape)}",
                                    timestamp_s=time.time(),
                                )
                            )
                if profiler.config.check_gradients and not capturing_post:
                    for slot, ot in out_tensors:
                        if ot.requires_grad and ot.is_floating_point():
                            profiler._register_dedup_grad_hook(
                                ot, subsystem=subsystem, fn_name=fn_name, slot=f"grad({slot})"
                            )

                with profiler._lock:
                    m = profiler._get_or_create_metrics(subsystem, fn_name)
                    m.input_bytes_total += in_bytes
                    m.output_bytes_total += out_bytes
            return out

        return _wrapped  # type: ignore[return-value]

    # -- Reporting & Blackwell nsys/ncu Recipe Generation --

    def build_report(self, *, top_k: int = 15) -> dict[str, Any]:
        """Build complete RFC-8259-safe summary report with top offenders & anomalies."""
        self.flush_cuda_events()
        with self._lock:
            fn_dicts = [m.to_summary_dict() for m in self._metrics.values()]
            anomalies = [asdict(a) for a in self._anomalies]
            syncs = [asdict(s) for s in self._sync_events]
            first_nan = asdict(self._first_nan_culprit) if self._first_nan_culprit else None
            first_inf = asdict(self._first_inf_culprit) if self._first_inf_culprit else None

        by_sub: dict[str, dict[str, Any]] = {}
        for sub in CANONICAL_SUBSYSTEMS:
            rows = [r for r in fn_dicts if r["subsystem"] == sub]
            by_sub[sub] = {
                "function_count": len(rows),
                "call_count": sum(r["call_count"] for r in rows),
                "wall_total_ms": float(sum(r["wall_total_ms"] for r in rows)),
                "cuda_total_ms": float(sum(r["cuda_total_ms"] for r in rows)),
                "sync_count": sum(r["sync_count"] for r in rows),
                "anomaly_count": sum(r["anomaly_count"] for r in rows),
            }

        top_latency = sorted(fn_dicts, key=lambda r: r["wall_total_ms"], reverse=True)[:top_k]
        top_memory = sorted(
            fn_dicts,
            key=lambda r: max(r["cuda_alloc_delta_max_bytes"], r["rss_delta_max_bytes"]),
            reverse=True,
        )[:top_k]
        top_syncs = [
            r
            for r in sorted(fn_dicts, key=lambda r: r["sync_count"], reverse=True)
            if r["sync_count"] > 0
        ][:top_k]

        nvtx_targets = [f"{r['subsystem']}::{r['function_name']}" for r in top_latency[:3]]
        hw = {
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "compute_capability": (
                list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
            ),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "allow_tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        }

        report = {
            "schema_version": 1,
            "profiler_mode": self.config.mode,
            "hardware_context": hw,
            "totals": {
                "profiled_functions": len(fn_dicts),
                "total_calls": sum(r["call_count"] for r in fn_dicts),
                "total_wall_ms": float(sum(r["wall_total_ms"] for r in fn_dicts)),
                "total_cuda_ms": float(sum(r["cuda_total_ms"] for r in fn_dicts)),
                "total_sync_events": len(syncs),
                "total_anomalies": len(anomalies),
            },
            "subsystem_breakdown": by_sub,
            "function_stats": sorted(fn_dicts, key=lambda r: (r["subsystem"], r["function_name"])),
            "top_latency_offenders": top_latency,
            "top_memory_offenders": top_memory,
            "top_sync_offenders": top_syncs,
            "first_nan_culprit": first_nan,
            "first_inf_culprit": first_inf,
            "precision_violations": [
                a
                for a in anomalies
                if a["kind"]
                in {
                    "sub_fp32_dtype",
                    "sub_fp32_grad_dtype",
                    "autocast_enabled",
                    "tf32_enabled",
                    "matmul_precision_degraded",
                }
            ],
            "mode_b_violations": [a for a in anomalies if a["kind"] == "mode_b_temporal_breach"],
            "dead_zero_grad_offenders": [a for a in anomalies if a["kind"] == "dead_zero_grad"],
            "exploding_grad_offenders": [a for a in anomalies if a["kind"] == "exploding_grad"],
            "sync_events": syncs,
            "anomalies": anomalies,
            "nsys_ncu_commands": build_nsys_ncu_commands(nvtx_targets=nvtx_targets),
        }
        return _sanitize_json_value(report)

    def write_summary_json(self, path: Path, *, top_k: int = 15) -> dict[str, Any]:
        """Write RFC-8259 summary JSON report atomically and return the report dict."""
        report = self.build_report(top_k=top_k)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
        self._emit_jsonl({"record_type": "summary", "totals": report["totals"]})
        return report


# ---------------------------------------------------------------------------
# Global Active Profiler + Decorator + nn.Module Hook Attachment
# ---------------------------------------------------------------------------

_ACTIVE_PROFILER: ExtremeFunctionProfiler | None = None


def get_active_profiler() -> ExtremeFunctionProfiler | None:
    """Return the currently installed process-wide profiler (or `None` when disabled)."""
    return _ACTIVE_PROFILER


def set_active_profiler(profiler: ExtremeFunctionProfiler | None) -> ExtremeFunctionProfiler | None:
    """Install a process-wide profiler and return the previous instance."""
    global _ACTIVE_PROFILER
    prev = _ACTIVE_PROFILER
    _ACTIVE_PROFILER = profiler
    return prev


def profile_function(
    *,
    subsystem: SubsystemName = "model_f1_f5",
    name: str | None = None,
    profiler: ExtremeFunctionProfiler | None = None,
) -> Callable[[_F], _F]:
    """Decorator profiling a function via explicit `profiler` or active global profiler.

    When `profiler` is `None` and no active profiler is set (or its mode is `"off"`), executes
    with zero tensor inspection, zero hooks, and `0-ULP` parity.
    """

    def _decorator(fn: _F) -> _F:
        if profiler is not None:
            return profiler.decorate(fn, subsystem=subsystem, name=name)
        fn_name = name or f"{fn.__module__}.{fn.__qualname__}"

        @functools.wraps(fn)
        def _dynamic(*args: Any, **kwargs: Any) -> Any:
            active = _ACTIVE_PROFILER
            if active is None or active.config.mode == "off":
                return fn(*args, **kwargs)
            return active.decorate(fn, subsystem=subsystem, name=fn_name)(*args, **kwargs)

        return _dynamic  # type: ignore[return-value]

    return _decorator


class _ForwardWrapHandle:
    """Removable handle restoring an instrumented `nn.Module.forward` wrapper cleanly."""

    def __init__(
        self,
        mod: nn.Module,
        wrapped: Callable[..., Any],
        had_instance_override: bool,
        prev_override: Any,
    ) -> None:
        self._mod = mod
        self._wrapped = wrapped
        self._had_instance_override = had_instance_override
        self._prev_override = prev_override
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        if self._mod.__dict__.get("forward") is self._wrapped:
            if self._had_instance_override:
                self._mod.__dict__["forward"] = self._prev_override
            else:
                self._mod.__dict__.pop("forward", None)


def attach_module_function_profilers(
    model: nn.Module,
    profiler: ExtremeFunctionProfiler,
    *,
    subsystem: SubsystemName = "model_f1_f5",
    prefix: str = "",
    leaf_only: bool = False,
) -> list[Any]:
    """Attach exception-safe forward + parameter-grad profilers to `model` submodules.

    Uses a `try/finally` wrapper around `mod.forward` so exceptions NEVER leak `_call_stack`
    or NVTX frames, while also inspecting dict/kwarg inputs for Mode-B seal breaches.
    In `"off"` mode, attaches ZERO hooks and returns `[]` (`0-ULP` / zero overhead).
    """
    if profiler.config.mode == "off":
        return []

    handles: list[Any] = []
    mode = profiler.config.mode

    for mod_name, mod in model.named_modules():
        if leaf_only and any(True for _ in mod.children()):
            continue
        full_name = f"{prefix}{mod_name or mod.__class__.__name__}"

        had_override = "forward" in mod.__dict__
        prev_override = mod.__dict__.get("forward")
        orig_forward = mod.forward
        try:
            mod_sig: inspect.Signature | None = inspect.signature(orig_forward)
        except (ValueError, TypeError):
            mod_sig = None

        def _make_wrapped(
            label: str,
            m_ref: nn.Module,
            base_fwd: Callable[..., Any],
            sig_ref: inspect.Signature | None,
        ) -> Callable[..., Any]:
            @functools.wraps(base_fwd)
            def _profiled_forward(*args: Any, **kwargs: Any) -> Any:
                capturing = _is_cuda_stream_capturing()
                in_bytes = 0
                in_nan = False
                in_inf = False
                rss_b = 0
                alloc_b = 0
                res_b = 0
                if mode == "extreme":
                    with profiler._internal_scope():
                        profiler._check_global_precision_state(subsystem, label)
                        profiler._inspect_mode_b_seal(args, kwargs, subsystem, label, sig=sig_ref)
                        in_t = _iter_named_tensors(args, "input") + _iter_named_tensors(
                            kwargs, "kwarg"
                        )
                        w_t = [
                            (f"param[{pn}]", p) for pn, p in m_ref.named_parameters(recurse=False)
                        ]
                        in_bytes, in_nan, in_inf = profiler._inspect_tensors(
                            in_t, subsystem, label, capturing=capturing, is_output=False
                        )
                        profiler._inspect_tensors(
                            w_t, subsystem, label, capturing=capturing, is_output=False
                        )
                        rss_b = _current_rss_bytes()
                        if torch.cuda.is_available() and not capturing:
                            alloc_b = int(torch.cuda.memory_allocated())
                            res_b = int(torch.cuda.memory_reserved())

                ev_s: Any = None
                if (
                    profiler.config.enable_cuda_events
                    and torch.cuda.is_available()
                    and not capturing
                ):
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_s.record()

                call_stack = profiler._call_stack()
                orig_stack = profiler._origin_stack()
                frame_flags = {"child_nan": False, "child_inf": False}
                call_stack.append((subsystem, label))
                orig_stack.append(frame_flags)
                nvtx_pushed = False
                t0 = time.perf_counter_ns()
                output: Any = None
                succeeded = False
                try:
                    if profiler.config.enable_nvtx:
                        nvtx_pushed = _nvtx_push(f"{subsystem}::{label}")
                    output = base_fwd(*args, **kwargs)
                    succeeded = True
                    return output
                finally:
                    t1 = time.perf_counter_ns()
                    call_stack.pop()
                    orig_stack.pop()
                    capturing_end = capturing or _is_cuda_stream_capturing()
                    if ev_s is not None and not capturing_end:
                        ev_e = torch.cuda.Event(enable_timing=True)
                        ev_e.record()
                        with profiler._lock:
                            profiler._pending_cuda_events.append(((subsystem, label), ev_s, ev_e))
                    _nvtx_pop(nvtx_pushed)
                    wall_ms = (t1 - t0) * 1e-6

                    out_bytes = 0
                    out_nan = False
                    out_inf = False
                    rss_d = 0
                    alloc_d = 0
                    res_d = 0
                    peak_a = 0
                    if mode == "extreme":
                        with profiler._internal_scope():
                            if succeeded:
                                out_t = _iter_named_tensors(output, "output")
                                out_bytes, out_nan, out_inf = profiler._inspect_tensors(
                                    out_t,
                                    subsystem,
                                    label,
                                    capturing=capturing_end,
                                    inputs_had_nan=in_nan,
                                    inputs_had_inf=in_inf,
                                    child_had_nan=frame_flags["child_nan"],
                                    child_had_inf=frame_flags["child_inf"],
                                    is_output=True,
                                )
                            rss_d = _current_rss_bytes() - rss_b
                            if torch.cuda.is_available() and not capturing_end:
                                alloc_d = int(torch.cuda.memory_allocated()) - alloc_b
                                res_d = int(torch.cuda.memory_reserved()) - res_b
                                peak_a = int(torch.cuda.max_memory_allocated())

                    if orig_stack:
                        if out_nan or frame_flags["child_nan"]:
                            orig_stack[-1]["child_nan"] = True
                        if out_inf or frame_flags["child_inf"]:
                            orig_stack[-1]["child_inf"] = True

                    with profiler._lock:
                        m = profiler._get_or_create_metrics(subsystem, label)
                        m.call_count += 1
                        if capturing_end:
                            m.graph_captured_calls += 1
                        if len(m.wall_samples_ms) < profiler.config.max_samples_per_fn:
                            m.wall_samples_ms.append(wall_ms)
                        m.input_bytes_total += in_bytes
                        m.output_bytes_total += out_bytes
                        m.rss_delta_total_bytes += rss_d
                        m.rss_delta_max_bytes = max(m.rss_delta_max_bytes, rss_d)
                        m.cuda_alloc_delta_total_bytes += alloc_d
                        m.cuda_alloc_delta_max_bytes = max(m.cuda_alloc_delta_max_bytes, alloc_d)
                        m.cuda_reserved_delta_max_bytes = max(
                            m.cuda_reserved_delta_max_bytes, res_d
                        )
                        m.cuda_peak_alloc_bytes = max(m.cuda_peak_alloc_bytes, peak_a)

            return _profiled_forward

        wrapped_fwd = _make_wrapped(full_name, mod, orig_forward, mod_sig)
        mod.__dict__["forward"] = wrapped_fwd
        handles.append(_ForwardWrapHandle(mod, wrapped_fwd, had_override, prev_override))

        if mode == "extreme" and profiler.config.check_gradients:
            for p_name, param in mod.named_parameters(recurse=False):
                if param.requires_grad:
                    p_slot = f"{full_name}.{p_name}"

                    def _make_p_hook(lbl: str, slot_name: str) -> Callable[[Tensor], None]:
                        def _ph(g: Tensor) -> None:
                            profiler.check_gradient_tensor(
                                g, subsystem=subsystem, fn_name=lbl, slot=slot_name
                            )

                        return _ph

                    handles.append(param.register_hook(_make_p_hook(full_name, p_slot)))

    return handles


def build_nsys_ncu_commands(
    *,
    nvtx_targets: Sequence[str] = (),
    command: str = (
        "python scripts/profile_extreme_blackwell.py --mode extreme --synthetic-e2e-bench"
    ),
) -> dict[str, str]:
    """Generate ready-to-run nsys & ncu commands for RTX 5050 & RTX PRO 6000."""
    nvtx_expr = nvtx_targets[0] if nvtx_targets else "model_f1_f5::"
    return {
        "nsys_rtx5050_or_pro6000": (
            "nsys profile --trace=cuda,nvtx,osrt --cuda-memory-usage=true "
            f"--sample=none -o mars_titan_extreme_trace {command}"
        ),
        "ncu_top_offender_kernel": (
            f'ncu --nvtx --nvtx-include "{nvtx_expr}" --set roofline '
            f"--target-processes all -o mars_titan_top_kernel {command}"
        ),
    }
