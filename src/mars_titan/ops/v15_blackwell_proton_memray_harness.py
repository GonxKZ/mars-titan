#!/usr/bin/env python3
"""MARS-TITAN V15 — Blackwell (`sm_120`) Proton, TritonParse, CUDA Snapshot & Memray Harness.

Strictly additive on-demand diagnostic harness (`#1394` Tier-1 pack, `0.0%` production hot-loop
overhead when unused; 100% CPU-safe graceful fallback when `CUDA_VISIBLE_DEVICES=""`):
  1. Runtime & Blackwell `sm_120` capability probe + strict IEEE-754 binary32 subnormal canary.
  2. `memray` byte-level native C/C++ + Python allocation profiler + `FileReader` summary parser
     (ideal for WSL2 `9.71 GiB` RAM audits & C++20 `0-femto` native memory leak detection).
  3. `triton.profiler` (`proton`) intra-kernel scope/warp profiling wrapper (`<1.5x` overhead,
     fills WSL2 `ncu` PMU virtualization gap).
  4. `tritonparse` structured IR/PTX/SASS trace wrapper (`init` + guaranteed `clear_logging_config`
     cleanup so global Triton compiler hooks never leak across runs).
  5. PyTorch `torch.cuda.memory._record_memory_history` / `_snapshot` CUDA allocator forensics
     wrapper with clean CPU RSS fallback when no GPU is visible.
  6. Zero-code-change `py-spy` flamegraph/speedscope command builder (supports `~/.local/bin`).

STRICT HYGIENE:
  - ZERO top-level `torch` or `triton` imports (lazy-imported only when invoked).
  - ZERO bare `assert` statements; explicit typed exceptions everywhere.
  - Uses Python stdlib `json` exclusively (`0` direct `orjson` calls).
  - NEVER imports GPL-isolated `nvitop` (checked strictly as an external CLI binary only).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import struct
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import resource as _resource
except ImportError:  # pragma: no cover - Windows native fallback
    _resource = None

_FP32_SUBNORMAL_POS_IN_U32: int = 0x000116C2  # IEEE-754 binary32(1e-40)
_FP32_SUBNORMAL_POS_OUT_U32: int = 0x00022D84  # binary32(1e-40) * 2.0


class HarnessError(RuntimeError):
    """Base error for Blackwell/CPU profiling harness operations."""


def _current_rss_mib() -> float:
    """Return host RSS in MiB (zero external deps on Linux/WSL2)."""
    if _resource is not None:
        usage = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB; macOS reports bytes
        if sys.platform == "darwin":
            return float(usage) / float(1024 * 1024)
        return float(usage) / 1024.0
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / float(1024 * 1024)
    except (ImportError, OSError, RuntimeError):
        return 0.0


def _find_cli_binary(name: str) -> str | None:
    """Locate an isolated external CLI binary on PATH or `~/.local/bin`."""
    direct = shutil.which(name)
    if direct is not None:
        return direct
    local_cand = Path.home() / ".local" / "bin" / name
    if local_cand.exists() and os.access(local_cand, os.X_OK):
        return str(local_cand)
    return None


def _check_cpu_fp32_subnormal_canary() -> dict[str, Any]:
    """Verify IEEE-754 binary32 subnormal preservation (`1e-40 * 2.0` not flushed to 0)."""
    arr_in = np.array([_FP32_SUBNORMAL_POS_IN_U32], dtype=np.uint32).view(np.float32)
    arr_out = (arr_in * np.float32(2.0)).astype(np.float32, copy=False)
    out_u32 = int(arr_out.view(np.uint32)[0])
    out_f = float(arr_out[0])
    ok = bool(math.isfinite(out_f) and out_u32 == _FP32_SUBNORMAL_POS_OUT_U32)
    return {
        "preserved": ok,
        "output_hex": f"0x{out_u32:08x}",
        "expected_hex": f"0x{_FP32_SUBNORMAL_POS_OUT_U32:08x}",
    }


def _safe_cuda_status() -> dict[str, Any]:
    """Probe PyTorch CUDA visibility safely without crashing on CPU-only environments."""
    if importlib.util.find_spec("torch") is None:
        return {
            "torch_installed": False,
            "cuda_available": False,
            "device_name": None,
            "compute_capability": None,
            "is_blackwell_sm120": False,
        }
    import torch

    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok:
        return {
            "torch_installed": True,
            "torch_version": str(torch.__version__),
            "cuda_version": getattr(torch.version, "cuda", None),
            "cuda_available": False,
            "device_name": None,
            "compute_capability": None,
            "is_blackwell_sm120": False,
        }
    cap = torch.cuda.get_device_capability(0)
    dev_name = str(torch.cuda.get_device_name(0))
    return {
        "torch_installed": True,
        "torch_version": str(torch.__version__),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": True,
        "device_name": dev_name,
        "compute_capability": f"sm_{cap[0]}{cap[1]}",
        "is_blackwell_sm120": bool(cap[0] == 12 and cap[1] == 0),
    }


def probe_profiling_capabilities() -> dict[str, Any]:
    """Return a complete JSON-safe capability matrix for the local or `mars-g4-1` node."""
    cuda_info = _safe_cuda_status()
    has_proton = importlib.util.find_spec("triton.profiler") is not None
    has_tritonparse = importlib.util.find_spec("tritonparse.structured_logging") is not None
    has_memray = importlib.util.find_spec("memray") is not None and sys.platform.startswith("linux")
    return {
        "schema": "mars_titan_v15_profiling_capabilities_v1",
        "platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "cuda_visible_devices_env": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "execution_mode": (
            f"cuda_{cuda_info['compute_capability']}"
            if cuda_info.get("cuda_available")
            else "cpu_fallback"
        ),
        "cuda": cuda_info,
        "strict_fp32_subnormal_canary": _check_cpu_fp32_subnormal_canary(),
        "python_profilers": {
            "triton_proton": has_proton,
            "tritonparse": has_tritonparse,
            "memray_linux": has_memray,
            "torch_memory_snapshot": bool(cuda_info.get("torch_installed")),
        },
        "isolated_cli_binaries": {
            "py_spy": _find_cli_binary("py-spy"),
            "nvitop_cli_isolated": _find_cli_binary("nvitop"),
            "ty": _find_cli_binary("ty"),
            "pip_audit": _find_cli_binary("pip-audit"),
            "nsys": _find_cli_binary("nsys"),
            "ncu": _find_cli_binary("ncu"),
            "compute_sanitizer": _find_cli_binary("compute-sanitizer"),
        },
    }


# ---------------------------------------------------------------------------
# 1. `memray` Byte-Level Native C/C++ + Python Allocation Profiler Wrapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemrayProfileSummary:
    """Structured byte-level memory capture summary."""

    mode: str
    wall_ms: float
    total_allocations: int
    total_bytes_allocated: int
    peak_memory_bytes: int
    peak_memory_mib: float
    host_rss_after_mib: float
    bin_path: str | None
    top_allocators: list[dict[str, Any]]
    skipped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_with_memray[T](
    fn: Callable[..., T],
    *args: Any,
    out_dir: str | Path | None = None,
    capture_name: str = "v15_memray_capture",
    native_traces: bool = True,
    top_k: int = 8,
    keep_bin: bool = False,
    **kwargs: Any,
) -> tuple[T, MemrayProfileSummary]:
    """Execute `fn` under `memray.Tracker` on Linux/WSL2 and parse byte-exact allocation totals."""
    if not sys.platform.startswith("linux") or importlib.util.find_spec("memray") is None:
        t0 = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        wall_ms = float(time.perf_counter_ns() - t0) / 1e6
        return result, MemrayProfileSummary(
            mode="cpu_rss_fallback",
            wall_ms=round(wall_ms, 4),
            total_allocations=0,
            total_bytes_allocated=0,
            peak_memory_bytes=0,
            peak_memory_mib=0.0,
            host_rss_after_mib=round(_current_rss_mib(), 2),
            bin_path=None,
            top_allocators=[],
            skipped_reason="memray_unavailable_or_non_linux",
        )

    import memray

    base_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="v15_mem_"))
    base_dir.mkdir(parents=True, exist_ok=True)
    bin_file = base_dir / f"{capture_name}_{time.time_ns()}.bin"

    t0 = time.perf_counter_ns()
    with memray.Tracker(bin_file, native_traces=bool(native_traces), follow_fork=False):
        result = fn(*args, **kwargs)
    wall_ms = float(time.perf_counter_ns() - t0) / 1e6

    total_allocs = 0
    total_bytes = 0
    peak_bytes = 0
    top_rows: list[dict[str, Any]] = []
    with memray.FileReader(bin_file) as reader:
        meta = reader.metadata
        peak_bytes = int(getattr(meta, "peak_memory", 0))
        agg_by_site: dict[tuple[str, str], list[int]] = {}
        for rec in reader.get_allocation_records():
            sz = int(getattr(rec, "size", 0))
            if sz <= 0:
                continue
            try:
                stack = rec.stack_trace(max_stacks=1) if hasattr(rec, "stack_trace") else []
            except NotImplementedError:
                # Memray emits deallocation events without stack traces; count allocations only.
                continue
            cnt = int(getattr(rec, "n_allocations", 1))
            total_allocs += cnt
            total_bytes += sz
            if stack:
                fn_name, fname, _lineno = stack[0]
                key = (str(fn_name), Path(str(fname)).name)
            else:
                key = ("<native_or_unknown>", "<unknown>")
            bucket = agg_by_site.get(key)
            if bucket is None:
                agg_by_site[key] = [sz, cnt]
            else:
                bucket[0] += sz
                bucket[1] += cnt

        ranked = sorted(agg_by_site.items(), key=lambda kv: kv[1][0], reverse=True)[
            : max(1, int(top_k))
        ]
        for (fn_name, fname), (sz_sum, cnt_sum) in ranked:
            top_rows.append(
                {
                    "function": fn_name,
                    "file": fname,
                    "bytes": int(sz_sum),
                    "allocations": int(cnt_sum),
                }
            )

    kept_path: str | None = str(bin_file)
    if not keep_bin:
        try:
            bin_file.unlink(missing_ok=True)
            kept_path = None
        except OSError:
            pass

    return result, MemrayProfileSummary(
        mode="memray_linux_native" if native_traces else "memray_linux_python",
        wall_ms=round(wall_ms, 4),
        total_allocations=total_allocs,
        total_bytes_allocated=total_bytes,
        peak_memory_bytes=peak_bytes,
        peak_memory_mib=round(float(peak_bytes) / float(1024 * 1024), 4),
        host_rss_after_mib=round(_current_rss_mib(), 2),
        bin_path=kept_path,
        top_allocators=top_rows,
        skipped_reason=None,
    )


# ---------------------------------------------------------------------------
# 2. Triton `proton` Intra-Kernel Profiler Wrapper (CPU-Safe Graceful Fallback)
# ---------------------------------------------------------------------------


def profile_with_proton[T](
    fn: Callable[..., T],
    *args: Any,
    profile_name: str = "v15_proton_kernel",
    scope_name: str = "mars_titan_kernel_scope",
    out_dir: str | Path | None = None,
    metrics: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> tuple[T, dict[str, Any]]:
    """Run `fn` inside `triton.profiler` (`proton`) when CUDA is active; CPU-safe fallback."""
    cuda_info = _safe_cuda_status()
    has_proton = importlib.util.find_spec("triton.profiler") is not None

    if not cuda_info.get("cuda_available") or not has_proton:
        t0 = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        wall_ms = float(time.perf_counter_ns() - t0) / 1e6
        reason = "cuda_unavailable" if not cuda_info.get("cuda_available") else "proton_unavailable"
        return result, {
            "mode": "cpu_fallback",
            "proton_available": has_proton,
            "cuda_available": bool(cuda_info.get("cuda_available")),
            "scope_name": scope_name,
            "wall_ms": round(wall_ms, 4),
            "host_rss_mib": round(_current_rss_mib(), 2),
            "hatchet_path": None,
            "skipped_reason": reason,
        }

    import torch
    import triton.profiler as proton

    target_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="v15_pr_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    prof_base = str(target_dir / profile_name)

    session = proton.start(name=prof_base, context="shadow", data="tree")
    t0 = time.perf_counter_ns()
    try:
        with proton.scope(scope_name, metrics=dict(metrics) if metrics else None):
            result = fn(*args, **kwargs)
        torch.cuda.synchronize()
    finally:
        proton.finalize(session)
    wall_ms = float(time.perf_counter_ns() - t0) / 1e6

    hatchet_candidates = sorted(target_dir.glob(f"{profile_name}*.hatchet"))
    return result, {
        "mode": f"proton_cuda_{cuda_info['compute_capability']}",
        "proton_available": True,
        "cuda_available": True,
        "scope_name": scope_name,
        "wall_ms": round(wall_ms, 4),
        "host_rss_mib": round(_current_rss_mib(), 2),
        "hatchet_path": str(hatchet_candidates[-1]) if hatchet_candidates else None,
        "skipped_reason": None,
    }


# ---------------------------------------------------------------------------
# 3. `tritonparse` Structured IR/PTX/SASS Trace Wrapper
# ---------------------------------------------------------------------------


def profile_with_tritonparse[T](
    fn: Callable[..., T],
    *args: Any,
    trace_dir: str | Path | None = None,
    enable_trace_launch: bool = True,
    enable_sass_dump: bool = False,
    **kwargs: Any,
) -> tuple[T, dict[str, Any]]:
    """Capture `tritonparse` structured IR/PTX/SASS traces with guaranteed hook cleanup."""
    cuda_info = _safe_cuda_status()
    has_tp = importlib.util.find_spec("tritonparse.structured_logging") is not None

    if not cuda_info.get("cuda_available") or not has_tp:
        t0 = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        wall_ms = float(time.perf_counter_ns() - t0) / 1e6
        reason = (
            "cuda_unavailable" if not cuda_info.get("cuda_available") else "tritonparse_unavailable"
        )
        return result, {
            "mode": "cpu_fallback",
            "tritonparse_available": has_tp,
            "cuda_available": bool(cuda_info.get("cuda_available")),
            "wall_ms": round(wall_ms, 4),
            "trace_dir": None,
            "trace_files": [],
            "skipped_reason": reason,
        }

    import torch
    import tritonparse.structured_logging as tp_sl

    out_path = (
        Path(trace_dir) if trace_dir is not None else Path(tempfile.mkdtemp(prefix="v15_tparse_"))
    )
    out_path.mkdir(parents=True, exist_ok=True)
    tp_sl.init(
        trace_folder=str(out_path),
        enable_trace_launch=bool(enable_trace_launch),
        enable_sass_dump=bool(enable_sass_dump),
    )
    t0 = time.perf_counter_ns()
    try:
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
    finally:
        tp_sl.clear_logging_config()
    wall_ms = float(time.perf_counter_ns() - t0) / 1e6

    trace_files = sorted(str(p) for p in out_path.rglob("*") if p.is_file())
    return result, {
        "mode": f"tritonparse_cuda_{cuda_info['compute_capability']}",
        "tritonparse_available": True,
        "cuda_available": True,
        "wall_ms": round(wall_ms, 4),
        "trace_dir": str(out_path),
        "trace_files": trace_files,
        "skipped_reason": None,
    }


# ---------------------------------------------------------------------------
# 4. PyTorch CUDA Memory Snapshot Wrapper (CPU-Safe Graceful Fallback)
# ---------------------------------------------------------------------------


def capture_cuda_memory_snapshot[T](
    fn: Callable[..., T],
    *args: Any,
    max_entries: int = 100_000,
    dump_pickle_path: str | Path | None = None,
    **kwargs: Any,
) -> tuple[T, dict[str, Any]]:
    """Capture PyTorch CUDA allocator history & snapshot when CUDA is active; CPU-safe fallback."""
    cuda_info = _safe_cuda_status()
    if not cuda_info.get("cuda_available"):
        t0 = time.perf_counter_ns()
        result = fn(*args, **kwargs)
        wall_ms = float(time.perf_counter_ns() - t0) / 1e6
        return result, {
            "mode": "cpu_fallback",
            "cuda_available": False,
            "wall_ms": round(wall_ms, 4),
            "host_rss_mib": round(_current_rss_mib(), 2),
            "allocated_mib": 0.0,
            "reserved_mib": 0.0,
            "segment_count": 0,
            "snapshot_pickle_path": None,
            "skipped_reason": "cuda_unavailable",
        }

    import pickle

    import torch

    torch.cuda.memory._record_memory_history(max_entries=max(1000, int(max_entries)))
    t0 = time.perf_counter_ns()
    try:
        result = fn(*args, **kwargs)
        torch.cuda.synchronize()
        snap = torch.cuda.memory._snapshot()
        alloc_mib = float(torch.cuda.memory_allocated()) / float(1024 * 1024)
        res_mib = float(torch.cuda.memory_reserved()) / float(1024 * 1024)
    finally:
        torch.cuda.memory._record_memory_history(enabled=None)
    wall_ms = float(time.perf_counter_ns() - t0) / 1e6

    saved_path: str | None = None
    if dump_pickle_path is not None:
        dp = Path(dump_pickle_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        with dp.open("wb") as fh:
            pickle.dump(snap, fh)
        saved_path = str(dp)

    segments = snap.get("segments", []) if isinstance(snap, Mapping) else []
    return result, {
        "mode": f"cuda_memory_snapshot_{cuda_info['compute_capability']}",
        "cuda_available": True,
        "wall_ms": round(wall_ms, 4),
        "host_rss_mib": round(_current_rss_mib(), 2),
        "allocated_mib": round(alloc_mib, 3),
        "reserved_mib": round(res_mib, 3),
        "segment_count": len(segments),
        "snapshot_pickle_path": saved_path,
        "skipped_reason": None,
    }


# ---------------------------------------------------------------------------
# 5. External Zero-Overhead `py-spy` Invocation Builder
# ---------------------------------------------------------------------------


def build_pyspy_record_command(
    *,
    output_path: str | Path,
    target_cmd: Sequence[str] | None = None,
    pid: int | None = None,
    rate_hz: int = 100,
    output_format: str = "speedscope",
    native: bool = True,
) -> list[str]:
    """Construct a safe external `py-spy record` command (attaches to PID or wraps script)."""
    if (target_cmd is None) == (pid is None):
        raise ValueError("Specify exactly one of `target_cmd` or `pid`")
    if output_format not in ("flamegraph", "raw", "speedscope", "chrometrace"):
        raise ValueError(f"Unsupported py-spy format: {output_format!r}")
    if int(rate_hz) < 1 or int(rate_hz) > 1000:
        raise ValueError(f"rate_hz must be in [1, 1000], got {rate_hz}")

    pyspy_bin = _find_cli_binary("py-spy") or "py-spy"
    cmd = [
        pyspy_bin,
        "record",
        "--rate",
        str(int(rate_hz)),
        "--format",
        output_format,
        "--output",
        str(output_path),
    ]
    if native:
        cmd.append("--native")
    if pid is not None:
        if int(pid) <= 0:
            raise ValueError(f"pid must be positive, got {pid}")
        cmd.extend(["--pid", str(int(pid))])
    else:
        assert_cmd = [str(part) for part in (target_cmd or ())]
        if not assert_cmd:
            raise ValueError("target_cmd must be non-empty")
        cmd.append("--")
        cmd.extend(assert_cmd)
    return cmd


# ---------------------------------------------------------------------------
# 6. Unified Facade (`BlackwellDiagnosticHarness`) & CLI
# ---------------------------------------------------------------------------


class BlackwellDiagnosticHarness:
    """Reusable on-demand facade combining Memray, Proton, TritonParse & CUDA Snapshot."""

    def __init__(self, out_dir: str | Path | None = None) -> None:
        self._out_dir: Path | None = Path(out_dir) if out_dir is not None else None

    @property
    def out_dir(self) -> Path | None:
        return self._out_dir

    def _ensure_out_dir(self) -> Path:
        if self._out_dir is None:
            self._out_dir = Path(tempfile.mkdtemp(prefix="v15_diag_"))
        self._out_dir.mkdir(parents=True, exist_ok=True)
        return self._out_dir

    def run_diagnostic_bundle[T](
        self,
        fn: Callable[..., T],
        *args: Any,
        label: str = "v15_workload",
        run_memray: bool = True,
        run_proton: bool = True,
        run_tritonparse: bool = False,
        run_cuda_snapshot: bool = True,
        **kwargs: Any,
    ) -> tuple[T, dict[str, Any]]:
        """Run selected diagnostic layers around `fn` safely on GPU or CPU fallback."""
        bundle: dict[str, Any] = {
            "schema": "mars_titan_v15_blackwell_diagnostic_bundle_v1",
            "label": str(label),
            "capabilities": probe_profiling_capabilities(),
            "memray": None,
            "proton": None,
            "tritonparse": None,
            "cuda_memory_snapshot": None,
        }
        result: Any = None
        cuda_avail = bool(bundle["capabilities"]["cuda"].get("cuda_available"))
        if run_memray:
            target_dir = self._ensure_out_dir() if sys.platform.startswith("linux") else None
            result, mem_sum = profile_with_memray(
                fn, *args, out_dir=target_dir, capture_name=label, **kwargs
            )
            bundle["memray"] = mem_sum.to_dict()
        if run_proton:
            target_dir = self._ensure_out_dir() if cuda_avail else None
            result, proton_sum = profile_with_proton(
                fn,
                *args,
                profile_name=label,
                scope_name=label,
                out_dir=target_dir,
                **kwargs,
            )
            bundle["proton"] = proton_sum
        if run_tritonparse:
            trace_dir = (self._ensure_out_dir() / f"{label}_tritonparse") if cuda_avail else None
            result, tp_sum = profile_with_tritonparse(fn, *args, trace_dir=trace_dir, **kwargs)
            bundle["tritonparse"] = tp_sum
        if run_cuda_snapshot:
            result, snap_sum = capture_cuda_memory_snapshot(fn, *args, **kwargs)
            bundle["cuda_memory_snapshot"] = snap_sum
        if not any((run_memray, run_proton, run_tritonparse, run_cuda_snapshot)):
            result = fn(*args, **kwargs)
        return result, bundle


def _default_fp32_smoke_workload() -> float:
    """Tiny deterministic IEEE-754 FP32 smoke kernel for CLI `--probe` verification."""
    arr = np.linspace(-1.0, 1.0, 16_384, dtype=np.float32)
    val = float(np.sum(arr * arr, dtype=np.float64))
    # Verify exact binary32 packing roundtrip
    packed = struct.unpack("!f", struct.pack("!f", val))[0]
    return float(packed)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="MARS-TITAN V15 Blackwell proton / tritonparse / memray diagnostic harness."
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Print capability matrix and run a tiny CPU-safe memray/proton/snapshot smoke check.",
    )
    args = parser.parse_args(argv)
    if args.probe:
        with tempfile.TemporaryDirectory(prefix="v15_diag_probe_") as td:
            harness = BlackwellDiagnosticHarness(out_dir=td)
            _, bundle = harness.run_diagnostic_bundle(
                _default_fp32_smoke_workload,
                label="v15_cli_probe",
                run_memray=True,
                run_proton=True,
                run_tritonparse=True,
                run_cuda_snapshot=True,
            )
        sys.stdout.write(json.dumps(bundle, indent=2, sort_keys=True, allow_nan=False) + "\n")
        return 0
    caps = probe_profiling_capabilities()
    sys.stdout.write(json.dumps(caps, indent=2, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
