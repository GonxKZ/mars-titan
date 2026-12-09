"""Telemetry of the V13 campaign: rotating jsonl.gz parts, hook-driven step recorder, host sampler.

The step recorder needs no change in a trainer. It listens to every optimizer through the global
PyTorch optimizer hooks, wraps torch.nn.utils.clip_grad_norm_ to see pre-clip norms and clip
events, and attaches forward hooks to loss modules of the classes it is given. Between two sampled
steps it only updates device-side accumulators; each sampled step costs exactly one device-to-host
transfer.
"""

from __future__ import annotations

import contextlib
import functools
import gzip
import importlib
import json
import math
import os
import re
import subprocess
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from mars_titan.training.campaign_v13.queue import write_json_atomic

_PART_RE = re.compile(r"^(?P<stream>.+)-(?P<seq>\d{6})\.jsonl\.gz$")
_ACTIVE_STEP_TELEMETRY: ContextVar[StepTelemetry | None] = ContextVar(
    "_ACTIVE_STEP_TELEMETRY", default=None
)


def active_step_telemetry() -> StepTelemetry | None:
    """Return the currently installed `StepTelemetry` in this execution context (~50 ns)."""
    return _ACTIVE_STEP_TELEMETRY.get()


def _json_safe(value: Any) -> Any:
    """Strict JSON: non-finite floats become null, paths become strings."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


class RotatingJsonlGz:
    """Append-only records in numbered <stream>-NNNNNN.jsonl.gz parts.

    A part is written to a temporary name and renamed when it closes, so a reader never sees a
    truncated gzip file. A crash loses at most the records of the open part (bounded by
    max_records and max_seconds). A new writer continues after the highest existing number.
    """

    def __init__(
        self,
        directory: Path,
        stream: str,
        *,
        max_records: int = 2000,
        max_seconds: float = 60.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.directory = Path(directory)
        self.stream = str(stream)
        self.max_records = max(1, int(max_records))
        self.max_seconds = float(max_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._buffer: list[str] = []
        self._opened_at: float | None = None
        self._closed = False
        self.records_written = 0
        self.directory.mkdir(parents=True, exist_ok=True)
        self._seq = self._next_sequence()

    def _next_sequence(self) -> int:
        highest = -1
        for path in self.directory.iterdir():
            match = _PART_RE.match(path.name)
            if match and match.group("stream") == self.stream:
                highest = max(highest, int(match.group("seq")))
        return highest + 1

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(_json_safe(dict(record)), sort_keys=True, default=str)
        with self._lock:
            if self._closed:
                return
            now = float(self._clock())
            if self._opened_at is None:
                self._opened_at = now
            self._buffer.append(line)
            self.records_written += 1
            full = len(self._buffer) >= self.max_records
            if full or (now - self._opened_at) >= self.max_seconds:
                self._rotate_locked()

    def _rotate_locked(self) -> Path | None:
        if not self._buffer:
            return None
        final = self.directory / f"{self.stream}-{self._seq:06d}.jsonl.gz"
        tmp = self.directory / f".{final.name}.{os.getpid()}.tmp"
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(self._buffer) + "\n")
        os.replace(tmp, final)
        self._buffer = []
        self._opened_at = None
        self._seq += 1
        return final

    def flush(self) -> Path | None:
        """Close the open part now (atomic rename) and start a new one."""
        with self._lock:
            return self._rotate_locked()

    def close(self) -> None:
        with self._lock:
            self._rotate_locked()
            self._closed = True


def read_stream(directory: Path, stream: str) -> list[dict[str, Any]]:
    """All records of a stream in order (helper for tests and later study)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    parts = []
    for path in directory.iterdir():
        match = _PART_RE.match(path.name)
        if match and match.group("stream") == stream:
            parts.append((int(match.group("seq")), path))
    records: list[dict[str, Any]] = []
    for _, path in sorted(parts):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            records.extend(json.loads(line) for line in fh if line.strip())
    return records


def stream_names(directory: Path) -> list[str]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found = {m.group("stream") for p in directory.iterdir() if (m := _PART_RE.match(p.name))}
    return sorted(found)


@dataclass
class _OptState:
    ref: Any
    index: int
    name: str
    tracked: bool
    elements: int
    steps: int = 0
    last_sample_step: int = 0
    last_sample_time: float = 0.0
    last_forwards: int = 0
    pending: dict[str, Any] | None = None
    block_names: list[str] | None = None
    block_of: dict[int, int] = field(default_factory=dict)
    sample: list[tuple[Any, int, int]] | None = None
    coverage: float = 0.0


def _resolve_class(spec: Any) -> type | None:
    if isinstance(spec, type):
        return spec
    try:
        module_name, _, class_name = str(spec).partition(":")
        return getattr(importlib.import_module(module_name), class_name)
    except Exception:  # noqa: BLE001 - an optional loss class that is not importable is skipped
        return None


def _batched_l2_norms(
    tensors: list[torch.Tensor],
    device: torch.device,
) -> list[torch.Tensor]:
    """Compute per-tensor FP32 L2 norms using fused `torch._foreach_norm` when homogeneous."""
    if not tensors:
        return []
    f32 = [t if t.dtype == torch.float32 else t.float() for t in tensors]
    dev0 = f32[0].device
    if len(f32) >= 2 and all(t.device == dev0 and not t.is_sparse for t in f32):
        norms = list(torch._foreach_norm(f32))
        return [n if n.device == device else n.to(device) for n in norms]
    return [torch.linalg.vector_norm(t).to(device) for t in f32]


class PhaseProfiler:
    """Zero-extra-sync phase timer (data_load / h2d / fwd / bwd / opt) sampled every N steps.

    Records CUDA events ONLY on sampled steps (0 overhead on unsampled steps), accumulates all
    multi-microbatch / ASAM / BPTT event pairs per phase, and reads `elapsed_time()` strictly
    AFTER StepTelemetry's single `packed.tolist()` sync so ZERO additional host synchronization
    is ever introduced.
    """

    _MAX_PAIRS_PER_PHASE = 64

    def __init__(self, *, clock: Callable[[], float] = time.perf_counter) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._data_load_sum_ms = 0.0
        self._data_load_count = 0
        self._active_cuda = False
        self._cuda_events: dict[str, list[tuple[Any, Any]]] = {}
        self._cpu_ms: dict[str, float] = {}
        self._cpu_starts: dict[tuple[str, int], float] = {}
        self._pending_start_ev: dict[tuple[str, int], tuple[Any, Any]] = {}

    def record_data_load(self, ms: float) -> None:
        val = float(ms)
        if math.isfinite(val) and val >= 0.0:
            with self._lock:
                self._data_load_sum_ms += val
                self._data_load_count += 1

    def begin_phase(
        self,
        name: str,
        *,
        use_cuda_event: bool,
        stream: Any | None = None,
    ) -> None:
        tid = threading.get_ident()
        if use_cuda_event and torch.cuda.is_available():
            ev = torch.cuda.Event(enable_timing=True)
            if stream is not None:
                ev.record(stream)
            else:
                ev.record()
            with self._lock:
                self._pending_start_ev[(name, tid)] = (ev, stream)
                self._active_cuda = True
        else:
            now = float(self._clock())
            with self._lock:
                self._cpu_starts[(name, tid)] = now

    def end_phase(
        self,
        name: str,
        *,
        use_cuda_event: bool,
        stream: Any | None = None,
    ) -> None:
        tid = threading.get_ident()
        key = (name, tid)
        if use_cuda_event:
            with self._lock:
                pending = self._pending_start_ev.pop(key, None)
            if pending is not None:
                ev0, st0 = pending
                ev1 = torch.cuda.Event(enable_timing=True)
                target_stream = stream if stream is not None else st0
                if target_stream is not None:
                    ev1.record(target_stream)
                else:
                    ev1.record()
                with self._lock:
                    bucket = self._cuda_events.setdefault(name, [])
                    if len(bucket) < self._MAX_PAIRS_PER_PHASE:
                        bucket.append((ev0, ev1))
                return
        with self._lock:
            t0 = self._cpu_starts.pop(key, None)
        if t0 is not None:
            dt_ms = max(0.0, (float(self._clock()) - t0) * 1000.0)
            with self._lock:
                self._cpu_ms[name] = self._cpu_ms.get(name, 0.0) + dt_ms

    def reset_pending(self) -> None:
        """Drop unharvested per-step phase events (e.g. on phase transition pretrain -> train)."""
        with self._lock:
            self._cuda_events.clear()
            self._cpu_ms.clear()
            self._cpu_starts.clear()
            self._pending_start_ev.clear()
            self._active_cuda = False

    def harvest(self, *, window_elapsed_s: float, window_steps: int) -> dict[str, Any]:
        """Collect timings (called strictly AFTER StepTelemetry's single stream sync)."""
        with self._lock:
            data_load_ms = (
                self._data_load_sum_ms / float(self._data_load_count)
                if self._data_load_count > 0
                else None
            )
            self._data_load_sum_ms = 0.0
            self._data_load_count = 0
            cuda_events = {k: list(v) for k, v in self._cuda_events.items()}
            cpu_ms = dict(self._cpu_ms)
            self._cuda_events.clear()
            self._cpu_ms.clear()
            self._cpu_starts.clear()
            self._pending_start_ev.clear()
            self._active_cuda = False

        phases: dict[str, float | None] = {
            "data_load_ms": round(data_load_ms, 3) if data_load_ms is not None else None,
            "h2d_ms": None,
            "fwd_ms": None,
            "bwd_ms": None,
            "opt_ms": None,
        }
        for key in ("h2d", "fwd", "bwd", "opt"):
            ms_val: float | None = None
            pairs = cuda_events.get(key)
            if pairs:
                total_ms = 0.0
                completed = 0
                for ev0, ev1 in pairs:
                    with contextlib.suppress(RuntimeError):
                        if ev1.query():
                            total_ms += max(0.0, float(ev0.elapsed_time(ev1)))
                            completed += 1
                if completed > 0:
                    ms_val = total_ms
            elif key in cpu_ms:
                ms_val = max(0.0, float(cpu_ms[key]))
            if ms_val is not None:
                phases[f"{key}_ms"] = round(ms_val, 3)

        compute_parts = [
            float(phases[k]) for k in ("fwd_ms", "bwd_ms", "opt_ms") if phases[k] is not None
        ]
        step_wall_ms = (
            (window_elapsed_s * 1000.0 / float(max(window_steps, 1)))
            if window_elapsed_s > 0.0
            else 0.0
        )
        if compute_parts and step_wall_ms > 0.0:
            phases["gpu_compute_pct"] = round(
                min(100.0, 100.0 * sum(compute_parts) / step_wall_ms), 2
            )
        else:
            phases["gpu_compute_pct"] = None
        return phases


class StepTelemetry:
    """Per-step training telemetry driven only by optimizer and module hooks."""

    def __init__(
        self,
        writer: RotatingJsonlGz,
        *,
        every_n_steps: int = 50,
        context: Mapping[str, Any] | None = None,
        loss_classes: Sequence[Any] = (),
        min_tracked_elements: int = 256,
        max_blocks: int = 48,
        update_sample_elements: int = 8_000_000,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.writer = writer
        self.every_n_steps = max(1, int(every_n_steps))
        self.min_tracked_elements = int(min_tracked_elements)
        self.max_blocks = max(1, int(max_blocks))
        self.update_sample_elements = max(1, int(update_sample_elements))
        self._clock = clock
        self._context: dict[str, Any] = dict(context or {})
        self._loss_class_specs = tuple(loss_classes)
        self.global_step = 0
        self._last_opt_steps = 0
        self._installed = False
        self._handles: list[Any] = []
        self._model_handles: list[Any] = []
        self._extra_fwd_handles: dict[int, list[Any]] = {}
        self._patched_inits: list[tuple[type, bool, Any]] = []
        self._orig_clip: Any = None
        self._clip_wrapper_fn: Any = None
        self._orig_autograd_backward: Any = None
        self._bwd_wrapper_fn: Any = None
        self._ctx_token: Token[StepTelemetry | None] | None = None
        self._opt_states: dict[int, _OptState] = {}
        self._param_block: dict[int, str] = {}
        self._forwards = {"train": 0, "eval": 0}
        self._clip_acc: dict[str, torch.Tensor] | None = None
        self._clip_calls = 0
        self._loss_acc: dict[str, list[torch.Tensor]] = {}
        self._loss_nonfinite: torch.Tensor | None = None
        self._steps_by_phase: dict[str, dict[str, int]] = {}
        self._samples_written = 0
        self._optimizers: list[dict[str, Any]] = []
        self._totals = dict(clip_calls=0, clip_events=0)
        self._nonfinite_total = dict(grad_tensors=0, weight_tensors=0, preclip_norms=0, loss=0)
        self.model_info: dict[str, Any] = {}
        self.profiler = PhaseProfiler(clock=clock)

    def record_data_load(self, ms: float) -> None:
        """Record CPU data-loading wait time in milliseconds (zero GPU sync)."""
        self.profiler.record_data_load(ms)

    def _is_step_sampled(self, step_num: int) -> bool:
        return step_num == 1 or step_num % self.every_n_steps == 0

    def _next_step_is_sampled(self) -> bool:
        return self._is_step_sampled(self._last_opt_steps + 1)

    def mark_h2d_start(self, *, stream: Any | None = None) -> None:
        if self._installed and self._next_step_is_sampled():
            self.profiler.begin_phase(
                "h2d", use_cuda_event=torch.cuda.is_available(), stream=stream
            )

    def mark_h2d_end(self, *, stream: Any | None = None) -> None:
        if self._installed:
            self.profiler.end_phase("h2d", use_cuda_event=torch.cuda.is_available(), stream=stream)

    def mark_bwd_start(self, *, stream: Any | None = None) -> None:
        if self._installed and self._next_step_is_sampled():
            self.profiler.begin_phase(
                "bwd", use_cuda_event=torch.cuda.is_available(), stream=stream
            )

    def mark_bwd_end(self, *, stream: Any | None = None) -> None:
        if self._installed:
            self.profiler.end_phase("bwd", use_cuda_event=torch.cuda.is_available(), stream=stream)

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> StepTelemetry:
        self.install()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.remove()

    def install(self) -> None:
        if self._installed:
            return
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )

        self._handles = [
            register_optimizer_step_pre_hook(self._pre_step),
            register_optimizer_step_post_hook(self._post_step),
        ]
        self._orig_clip = torch.nn.utils.clip_grad_norm_
        original = self._orig_clip

        @functools.wraps(original)
        def clip_wrapper(parameters: Any, max_norm: Any, *args: Any, **kwargs: Any) -> Any:
            total = original(parameters, max_norm, *args, **kwargs)
            self._on_clip(total, max_norm)
            return total

        self._clip_wrapper_fn = clip_wrapper
        torch.nn.utils.clip_grad_norm_ = clip_wrapper

        self._orig_autograd_backward = torch.autograd.backward
        orig_bwd = self._orig_autograd_backward

        @functools.wraps(orig_bwd)
        def backward_wrapper(*args: Any, **kwargs: Any) -> Any:
            if self._installed and self._next_step_is_sampled():
                use_cuda = torch.cuda.is_available()
                self.profiler.begin_phase("bwd", use_cuda_event=use_cuda)
                try:
                    return orig_bwd(*args, **kwargs)
                finally:
                    self.profiler.end_phase("bwd", use_cuda_event=use_cuda)
            return orig_bwd(*args, **kwargs)

        self._bwd_wrapper_fn = backward_wrapper
        torch.autograd.backward = backward_wrapper

        for spec in self._loss_class_specs:
            cls = _resolve_class(spec)
            if cls is not None:
                self._patch_loss_class(cls)
        self._ctx_token = _ACTIVE_STEP_TELEMETRY.set(self)
        self._installed = True

    def remove(self) -> None:
        if not self._installed:
            return
        self._installed = False
        if self._ctx_token is not None:
            try:
                _ACTIVE_STEP_TELEMETRY.reset(self._ctx_token)
            except ValueError:
                if _ACTIVE_STEP_TELEMETRY.get() is self:
                    _ACTIVE_STEP_TELEMETRY.set(None)
            self._ctx_token = None
        extra_handles = [h for hs in self._extra_fwd_handles.values() for h in hs]
        for handle in self._handles + self._model_handles + extra_handles:
            handle.remove()
        self._handles, self._model_handles = [], []
        self._extra_fwd_handles.clear()
        if torch.nn.utils.clip_grad_norm_ is self._clip_wrapper_fn:
            torch.nn.utils.clip_grad_norm_ = self._orig_clip
        if torch.autograd.backward is self._bwd_wrapper_fn:
            torch.autograd.backward = self._orig_autograd_backward
        for cls, had_own, original in reversed(self._patched_inits):
            if had_own:
                cls.__init__ = original  # type: ignore[method-assign]
            else:
                with contextlib.suppress(AttributeError):
                    del cls.__init__
        self._patched_inits = []
        for state in self._opt_states.values():
            state.pending = None

    def set_context(self, **fields: Any) -> None:
        """Fields copied into every record (job_id, phase, epoch, candidate...)."""
        prev_phase = self._context.get("phase")
        self._context.update(fields)
        if "phase" in fields and fields["phase"] != prev_phase:
            self._last_opt_steps = 0
            self.profiler.reset_pending()

    def attach_extra_fwd_module(self, module: nn.Module) -> None:
        """Attach lightweight sampled `fwd` profiling hooks to an auxiliary module (e.g. JEPA)."""
        key = id(module)
        self.detach_extra_fwd_module(module)

        def before_fwd(mod: nn.Module, _args: Any) -> None:
            if mod.training and self._installed and self._next_step_is_sampled():
                self.profiler.begin_phase("fwd", use_cuda_event=torch.cuda.is_available())

        def after_fwd(mod: nn.Module, _args: Any, _out: Any) -> None:
            if mod.training and self._installed:
                self.profiler.end_phase("fwd", use_cuda_event=torch.cuda.is_available())

        self._extra_fwd_handles[key] = [
            module.register_forward_pre_hook(before_fwd),
            module.register_forward_hook(after_fwd),
        ]

    def detach_extra_fwd_module(self, module: nn.Module) -> None:
        """Remove `fwd` profiling hooks previously registered via `attach_extra_fwd_module`."""
        handles = self._extra_fwd_handles.pop(id(module), ())
        for handle in handles:
            handle.remove()

    @contextlib.contextmanager
    def extra_fwd_module(self, module: nn.Module) -> Iterator[None]:
        """Context-managed `attach_extra_fwd_module` / `detach_extra_fwd_module`."""
        self.attach_extra_fwd_module(module)
        try:
            yield
        finally:
            self.detach_extra_fwd_module(module)

    # ------------------------------------------------------------------ module hooks
    def attach_model(self, model: nn.Module, **info: Any) -> None:
        """Name the gradient blocks after the model modules and count its forward passes."""
        for handle in self._model_handles:
            handle.remove()
        self._model_handles = []
        named = list(model.named_parameters())
        self._param_block = self._name_blocks(model, named)
        for state in self._opt_states.values():
            state.block_names = None
            state.sample = None
        total = sum(p.numel() for _, p in named)
        trainable = sum(p.numel() for _, p in named if p.requires_grad)
        self.model_info = dict(
            model_class=type(model).__name__,
            params_total=int(total),
            params_trainable=int(trainable),
            **info,
        )

        def count_forward(module: nn.Module, _args: Any) -> None:
            self._forwards["train" if module.training else "eval"] += 1
            if module.training and self._installed and self._next_step_is_sampled():
                self.profiler.begin_phase("fwd", use_cuda_event=torch.cuda.is_available())

        def after_forward(module: nn.Module, _args: Any, _out: Any) -> None:
            if module.training and self._installed:
                self.profiler.end_phase("fwd", use_cuda_event=torch.cuda.is_available())

        self._model_handles.append(model.register_forward_pre_hook(count_forward))
        self._model_handles.append(model.register_forward_hook(after_forward))

    def _name_blocks(self, model: nn.Module, named: list[tuple[str, Any]]) -> dict[int, str]:
        # Skip wrapper levels that hold a single parameterised child and no parameter of their own.
        prefix: list[str] = []
        node = model
        for _ in range(3):
            own = any(True for _ in node.parameters(recurse=False))
            kids = [(n, m) for n, m in node.named_children() if any(True for _ in m.parameters())]
            if own or len(kids) != 1 or isinstance(node, nn.ModuleList | nn.ModuleDict):
                break
            prefix.append(kids[0][0])
            node = kids[0][1]

        def block(name: str) -> str:
            parts = name.split(".")[:-1]
            if not parts:
                return "<root>"
            taken: list[str] = []
            mod: Any = model
            for part in parts:
                mod = getattr(mod, "_modules", {}).get(part)
                taken.append(part)
                if mod is None:
                    break
                if len(taken) <= len(prefix) and taken == prefix[: len(taken)]:
                    continue
                if isinstance(mod, nn.ModuleList | nn.ModuleDict):
                    continue
                break
            return ".".join(taken)

        mapping = {id(p): block(n) for n, p in named}
        sizes: dict[str, int] = {}
        for _, p in named:
            sizes[mapping[id(p)]] = sizes.get(mapping[id(p)], 0) + p.numel()
        if len(sizes) > self.max_blocks:
            keep = set(sorted(sizes, key=lambda b: -sizes[b])[: self.max_blocks - 1])
            mapping = {k: (v if v in keep else "other") for k, v in mapping.items()}
        return mapping

    def _patch_loss_class(self, cls: type) -> None:
        had_own = "__init__" in cls.__dict__
        original = cls.__init__
        recorder = self
        label = cls.__name__

        @functools.wraps(original)
        def patched(module: Any, *args: Any, **kwargs: Any) -> None:
            original(module, *args, **kwargs)
            if recorder._installed and isinstance(module, nn.Module):
                handle = module.register_forward_hook(
                    lambda _m, _a, out: recorder._observe_module_loss(label, out)
                )
                recorder._model_handles.append(handle)

        patched._campaign_v13_patched = True  # type: ignore[attr-defined]
        cls.__init__ = patched  # type: ignore[method-assign]
        self._patched_inits.append((cls, had_own, original))

    def _observe_module_loss(self, label: str, output: Any) -> None:
        if not self._installed:
            return
        if isinstance(output, Mapping):
            for key, value in output.items():
                if isinstance(value, torch.Tensor) and value.ndim == 0:
                    self._accumulate(f"{label}/{key}", value)
        elif isinstance(output, torch.Tensor):
            self._accumulate_tensor(label, output)

    # ------------------------------------------------------------------ loss accumulators
    def observe_loss(
        self, total: torch.Tensor | None, components: Mapping[str, Any] | None = None
    ) -> None:
        """Explicit loss observation for trainers that expose it (device-side, no host sync)."""
        if not self._installed:
            return
        if isinstance(total, torch.Tensor):
            self._accumulate_tensor("total", total)
        for key, value in (components or {}).items():
            if isinstance(value, torch.Tensor):
                self._accumulate_tensor(str(key), value)

    def _accumulate_tensor(self, name: str, value: torch.Tensor) -> None:
        if value.ndim == 0:
            self._accumulate(name, value)
        elif value.ndim == 1 and 0 < int(value.shape[0]) <= 32:
            for i, item in enumerate(value.unbind(0)):
                self._accumulate(f"{name}/{i}", item)

    def _accumulate(self, name: str, value: torch.Tensor) -> None:
        with torch.no_grad():
            v = value.detach().to(dtype=torch.float64)
            finite = torch.isfinite(v)
            entry = self._loss_acc.get(name)
            if entry is None:
                zero = torch.zeros((), dtype=torch.float64, device=v.device)
                entry = [zero.clone(), zero.clone()]
                self._loss_acc[name] = entry
            dev = entry[0].device
            entry[0].add_(torch.where(finite, v, torch.zeros_like(v)).to(dev))
            entry[1].add_(finite.to(device=dev, dtype=torch.float64))
            if name == "total" or name.endswith("/total"):
                if self._loss_nonfinite is None:
                    self._loss_nonfinite = torch.zeros((), dtype=torch.float64, device=dev)
                self._loss_nonfinite.add_((~finite).to(device=dev, dtype=torch.float64))

    # ------------------------------------------------------------------ clipping
    def _on_clip(self, total: Any, max_norm: Any) -> None:
        if not self._installed or not isinstance(total, torch.Tensor) or total.ndim != 0:
            return
        with torch.no_grad():
            t = total.detach().to(dtype=torch.float64)
            if self._clip_acc is None:
                zero = torch.zeros((), dtype=torch.float64, device=t.device)
                self._clip_acc = {k: zero.clone() for k in ("events", "sum", "max", "bad", "ok")}
            acc = self._clip_acc
            t = t.to(acc["sum"].device)
            finite = torch.isfinite(t)
            safe = torch.where(finite, t, torch.zeros_like(t))
            acc["events"].add_((safe > float(max_norm)).to(dtype=torch.float64))
            acc["sum"].add_(safe)
            acc["max"].copy_(torch.maximum(acc["max"], safe))
            acc["bad"].add_((~finite).to(dtype=torch.float64))
            acc["ok"].add_(finite.to(dtype=torch.float64))
        self._clip_calls += 1

    # ------------------------------------------------------------------ optimizer hooks
    def _state_for(self, optimizer: Any) -> _OptState:
        state = self._opt_states.get(id(optimizer))
        if state is not None and state.ref() is optimizer:
            return state
        elements = sum(int(p.numel()) for g in optimizer.param_groups for p in g["params"])
        state = _OptState(
            ref=weakref.ref(optimizer),
            index=len(self._opt_states),
            name=type(optimizer).__name__,
            tracked=elements >= self.min_tracked_elements,
            elements=elements,
            last_sample_time=float(self._clock()),
            last_forwards=self._forwards["train"],
        )
        self._opt_states[id(optimizer)] = state
        return state

    def _ensure_blocks(self, optimizer: Any, state: _OptState) -> None:
        if state.block_names is not None:
            return
        names: list[str] = []
        index: dict[str, int] = {}
        block_of: dict[int, int] = {}
        per_block: dict[int, list[Any]] = {}
        for gi, group in enumerate(optimizer.param_groups):
            role = group.get("mup_role")
            fallback = f"group{gi}:{role}" if isinstance(role, str) and role else f"group{gi}"
            for p in group["params"]:
                name = self._param_block.get(id(p), fallback)
                if name not in index:
                    index[name] = len(names)
                    names.append(name)
                block_of[id(p)] = index[name]
                per_block.setdefault(index[name], []).append(p)
        state.block_names = names
        state.block_of = block_of
        # Bounded sample of weights for the update/weight ratio (largest tensors of each block).
        budget = max(1, self.update_sample_elements // max(1, len(names)))
        sample: list[tuple[Any, int, int]] = []
        taken_total = 0
        for b, params in per_block.items():
            left = budget
            for p in sorted(params, key=lambda q: -int(q.numel())):
                if left <= 0:
                    break
                take = min(int(p.numel()), left)
                if take > 0:
                    sample.append((p, take, b))
                    left -= take
                    taken_total += take
        state.sample = sample
        state.coverage = float(taken_total) / float(max(1, state.elements))

    def _pre_step(self, optimizer: Any, _args: Any, _kwargs: Any) -> None:
        state = self._state_for(optimizer)
        if not state.tracked:
            return None
        state.steps += 1
        self.global_step += 1
        self._last_opt_steps = state.steps
        phase = str(self._context.get("phase", "unknown"))
        by_opt = self._steps_by_phase.setdefault(phase, {})
        by_opt[state.name] = by_opt.get(state.name, 0) + 1
        if state.steps == 1:
            self._describe_optimizer(optimizer, state, phase)
        if not self._is_step_sampled(state.steps):
            return None
        self._ensure_blocks(optimizer, state)
        assert state.block_names is not None and state.sample is not None
        grad_tensors: list[torch.Tensor] = []
        weight_tensors: list[torch.Tensor] = []
        blocks: list[int] = []
        device: torch.device | None = None
        with torch.no_grad():
            for group in optimizer.param_groups:
                for p in group["params"]:
                    grad = p.grad
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        grad = grad.coalesce().values()
                    if device is None:
                        device = p.device
                    grad_tensors.append(grad.detach())
                    weight_tensors.append(p.detach())
                    blocks.append(state.block_of[id(p)])
            dev_eff = device or torch.device("cpu")
            grad_norms = _batched_l2_norms(grad_tensors, dev_eff)
            weight_norms = _batched_l2_norms(weight_tensors, dev_eff)
            olds = [p.detach().reshape(-1)[:take].float().clone() for p, take, _ in state.sample]
        lrs = [float(g["lr"]) for g in optimizer.param_groups if "lr" in g]
        wds = [float(g["weight_decay"]) for g in optimizer.param_groups if "weight_decay" in g]
        self.profiler.begin_phase("opt", use_cuda_event=(dev_eff.type == "cuda"))
        state.pending = dict(
            grad_norms=grad_norms,
            weight_norms=weight_norms,
            blocks=blocks,
            olds=olds,
            device=device,
            lrs=lrs,
            wds=wds,
        )
        return None

    def _post_step(self, optimizer: Any, _args: Any, _kwargs: Any) -> None:
        state = self._opt_states.get(id(optimizer))
        if state is None or state.pending is None or state.ref() is not optimizer:
            return None
        pending, state.pending = state.pending, None
        assert state.block_names is not None and state.sample is not None
        n_blocks = len(state.block_names)
        device = pending["device"] or torch.device("cpu")
        self.profiler.end_phase("opt", use_cuda_event=(device.type == "cuda"))
        f64 = torch.float64
        with torch.no_grad():
            zeros_b = torch.zeros(n_blocks, dtype=f64, device=device)
            if pending["grad_norms"]:
                idx = torch.tensor(pending["blocks"], dtype=torch.long, device=device)
                g = torch.stack(pending["grad_norms"]).to(dtype=f64)
                w = torch.stack(pending["weight_norms"]).to(dtype=f64)
                g_blocks = zeros_b.index_add(0, idx, g.square())
                w_blocks = zeros_b.index_add(0, idx, w.square())
                bad_g = (~torch.isfinite(g)).sum().to(dtype=f64).reshape(1)
                bad_w = (~torch.isfinite(w)).sum().to(dtype=f64).reshape(1)
            else:
                g_blocks, w_blocks = zeros_b, zeros_b
                bad_g = torch.zeros(1, dtype=f64, device=device)
                bad_w = torch.zeros(1, dtype=f64, device=device)
            if state.sample:
                s_idx = torch.tensor(
                    [b for _, _, b in state.sample], dtype=torch.long, device=device
                )
                diff_tensors = [
                    p.detach().reshape(-1)[:take].float() - old
                    for (p, take, _), old in zip(state.sample, pending["olds"], strict=True)
                ]
                deltas = torch.stack(_batched_l2_norms(diff_tensors, device)).to(dtype=f64)
                bases = torch.stack(_batched_l2_norms(pending["olds"], device)).to(dtype=f64)
                d_blocks = zeros_b.index_add(0, s_idx, deltas.square())
                o_blocks = zeros_b.index_add(0, s_idx, bases.square())
            else:
                d_blocks, o_blocks = zeros_b, zeros_b
            clip = self._clip_acc
            if clip is not None:
                clip_vec = torch.stack([clip[k] for k in ("events", "sum", "max", "bad", "ok")])
                clip_vec = clip_vec.to(device)
            else:
                clip_vec = torch.zeros(5, dtype=f64, device=device)
            loss_names = list(self._loss_acc)
            loss_parts = [self._loss_acc[n][i].to(device) for n in loss_names for i in (0, 1)]
            loss_vec = (
                torch.stack(loss_parts) if loss_parts else torch.zeros(0, dtype=f64, device=device)
            )
            bad_loss = (
                self._loss_nonfinite.to(device).reshape(1)
                if self._loss_nonfinite is not None
                else torch.zeros(1, dtype=f64, device=device)
            )
            packed = torch.cat(
                [g_blocks, w_blocks, d_blocks, o_blocks, bad_g, bad_w, clip_vec, bad_loss, loss_vec]
            )
            values = packed.tolist()  # the single device-to-host transfer of this sample
            if clip is not None:
                for tensor in clip.values():
                    tensor.zero_()
            for entry in self._loss_acc.values():
                entry[0].zero_()
                entry[1].zero_()
            if self._loss_nonfinite is not None:
                self._loss_nonfinite.zero_()
        self._emit(state, pending, values, n_blocks, loss_names)
        return None

    def _emit(
        self,
        state: _OptState,
        pending: dict[str, Any],
        values: list[float],
        n_blocks: int,
        loss_names: list[str],
    ) -> None:
        names = state.block_names or []
        cut = [values[i * n_blocks : (i + 1) * n_blocks] for i in range(4)]
        g_sq, w_sq, d_sq, o_sq = cut
        rest = values[4 * n_blocks :]
        bad_g, bad_w = int(rest[0]), int(rest[1])
        clip_events, clip_sum, clip_max, clip_bad, clip_ok = rest[2:7]
        bad_loss = int(rest[7])
        loss_flat = rest[8:]

        def root(x: float) -> float:
            return math.sqrt(x) if x == x and x >= 0.0 else float("nan")

        def ratio(num: float, den: float) -> float:
            return root(num) / root(den) if den == den and den > 0.0 else float("nan")

        now = float(self._clock())
        window_steps = state.steps - state.last_sample_step
        elapsed = now - state.last_sample_time
        forwards = self._forwards["train"]
        losses: dict[str, float] = {}
        for i, name in enumerate(loss_names):
            total, count = loss_flat[2 * i], loss_flat[2 * i + 1]
            if count > 0:
                losses[name] = total / count
        clip_calls = self._clip_calls
        self._clip_calls = 0
        record: dict[str, Any] = dict(self._context)
        record.update(
            kind="step",
            ts=time.time(),
            optimizer=state.name,
            optimizer_index=state.index,
            step=state.steps,
            global_step=self.global_step,
            window_steps=window_steps,
            lr=dict(min=min(pending["lrs"]), max=max(pending["lrs"])) if pending["lrs"] else None,
            weight_decay=(
                dict(min=min(pending["wds"]), max=max(pending["wds"])) if pending["wds"] else None
            ),
            grad_norm=root(sum(g_sq)),
            weight_norm=root(sum(w_sq)),
            update_ratio=ratio(sum(d_sq), sum(o_sq)),
            update_ratio_coverage=state.coverage,
            grad_norm_blocks={n: root(v) for n, v in zip(names, g_sq, strict=True)},
            weight_norm_blocks={n: root(v) for n, v in zip(names, w_sq, strict=True)},
            update_ratio_blocks={n: ratio(d, o) for n, d, o in zip(names, d_sq, o_sq, strict=True)},
            clip_calls=clip_calls,
            clip_events=int(clip_events),
            preclip_norm_mean=(clip_sum / clip_ok) if clip_ok > 0 else None,
            preclip_norm_max=clip_max if clip_ok > 0 else None,
            nonfinite=dict(
                grad_tensors=bad_g, weight_tensors=bad_w, preclip_norms=int(clip_bad), loss=bad_loss
            ),
            loss=losses,
            steps_per_s=(window_steps / elapsed) if elapsed > 0 else None,
            forwards_per_s=((forwards - state.last_forwards) / elapsed) if elapsed > 0 else None,
            train_forwards=forwards,
            eval_forwards=self._forwards["eval"],
            phase_profile=self.profiler.harvest(
                window_elapsed_s=elapsed, window_steps=window_steps
            ),
        )
        if torch.cuda.is_available():
            mb = 1024.0**2
            record.update(
                vram_alloc_mb=torch.cuda.memory_allocated() / mb,
                vram_reserved_mb=torch.cuda.memory_reserved() / mb,
                vram_peak_alloc_mb=torch.cuda.max_memory_allocated() / mb,
                vram_peak_reserved_mb=torch.cuda.max_memory_reserved() / mb,
            )
        self.writer.write(record)
        self._samples_written += 1
        self._totals["clip_calls"] += clip_calls
        self._totals["clip_events"] += int(clip_events)
        for key, value in record["nonfinite"].items():
            self._nonfinite_total[key] += int(value)
        state.last_sample_step = state.steps
        state.last_sample_time = now
        state.last_forwards = forwards

    # ------------------------------------------------------------------ summary
    def steps_in_phase(self, phase: str) -> int:
        return int(sum(self._steps_by_phase.get(phase, {}).values()))

    def forward_count(self, mode: str = "train") -> int:
        """Forward passes of the attached model so far ("train" or "eval")."""
        return int(self._forwards.get(mode, 0))

    def summary_phase(self) -> str:
        """Phase the records are currently tagged with."""
        return str(self._context.get("phase", "unknown"))

    def _describe_optimizer(self, optimizer: Any, state: _OptState, phase: str) -> None:
        """Effective learning rate and weight decay of every parameter group, at its first step."""
        if len(self._optimizers) >= 64:
            return
        groups = []
        for index, group in enumerate(optimizer.param_groups):
            params = group.get("params", [])
            entry: dict[str, Any] = dict(
                index=index,
                lr=float(group["lr"]) if "lr" in group else None,
                weight_decay=float(group["weight_decay"]) if "weight_decay" in group else None,
                tensors=len(params),
                elements=int(sum(int(p.numel()) for p in params)),
            )
            for key, value in group.items():
                if key in ("params", "lr", "weight_decay"):
                    continue
                if isinstance(value, bool | int | float | str):
                    entry[str(key)] = value
            groups.append(entry)
        self._optimizers.append(
            dict(
                optimizer=state.name,
                optimizer_index=state.index,
                phase=phase,
                candidate=self._context.get("candidate"),
                elements=state.elements,
                groups=groups,
            )
        )

    def optimizer_groups(self, phase: str = "train") -> list[dict[str, Any]]:
        """Parameter groups (with their effective LR) of the optimizers seen in a phase."""
        return [dict(entry) for entry in self._optimizers if entry["phase"] == phase]

    def summary(self) -> dict[str, Any]:
        return dict(
            optimizer_steps={k: dict(v) for k, v in self._steps_by_phase.items()},
            optimizers=[dict(entry) for entry in self._optimizers],
            global_step=self.global_step,
            samples_written=self._samples_written,
            every_n_steps=self.every_n_steps,
            forwards=dict(self._forwards),
            clip_calls_sampled=self._totals["clip_calls"],
            clip_events_sampled=self._totals["clip_events"],
            nonfinite_total=dict(self._nonfinite_total),
            model=dict(self.model_info),
        )


def read_meminfo() -> dict[str, float]:
    out = dict(host_ram_avail_gib=0.0, host_ram_total_gib=0.0, host_swap_used_gib=0.0)
    try:
        fields: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                fields[parts[0].rstrip(":")] = int(parts[1])
        gib = 1024.0**2
        out["host_ram_avail_gib"] = fields.get("MemAvailable", 0) / gib
        out["host_ram_total_gib"] = fields.get("MemTotal", 0) / gib
        out["host_swap_used_gib"] = (fields.get("SwapTotal", 0) - fields.get("SwapFree", 0)) / gib
    except (OSError, ValueError):
        pass
    return out


def query_nvidia_smi(timeout_s: float = 5.0) -> dict[str, Any]:
    """Utilisation, temperature, power and memory of GPU 0 (empty when unavailable)."""
    query = "name,utilization.gpu,temperature.gpu,power.draw,memory.used,memory.total"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return {}
    if not out:
        return {}
    parts = [p.strip() for p in out.splitlines()[0].split(",")]

    def num(i: int) -> float | None:
        try:
            return float(parts[i])
        except (IndexError, ValueError):
            return None

    return dict(
        gpu_name=parts[0] if parts else "unknown",
        gpu_util_pct=num(1),
        gpu_temp_c=num(2),
        gpu_power_w=num(3),
        gpu_mem_used_mib=num(4),
        gpu_mem_total_mib=num(5),
    )


def torch_vram_mb() -> dict[str, float]:
    if not torch.cuda.is_available():
        return dict(
            vram_alloc_mb=0.0,
            vram_reserved_mb=0.0,
            vram_peak_alloc_mb=0.0,
            vram_peak_reserved_mb=0.0,
        )
    mb = 1024.0**2
    return dict(
        vram_alloc_mb=torch.cuda.memory_allocated() / mb,
        vram_reserved_mb=torch.cuda.memory_reserved() / mb,
        vram_peak_alloc_mb=torch.cuda.max_memory_allocated() / mb,
        vram_peak_reserved_mb=torch.cuda.max_memory_reserved() / mb,
    )


class HostSampler:
    """Background sampler of GPU and host state; also writes the worker heartbeat file."""

    def __init__(
        self,
        writer: RotatingJsonlGz,
        *,
        interval_s: float = 20.0,
        heartbeat_path: Path | None = None,
        context_fn: Callable[[], Mapping[str, Any]] | None = None,
        query_gpu: bool = True,
        on_tick: Callable[[], None] | None = None,
    ) -> None:
        self.writer = writer
        self.interval_s = max(0.01, float(interval_s))
        self.heartbeat_path = Path(heartbeat_path) if heartbeat_path is not None else None
        self._context_fn = context_fn
        self._query_gpu = bool(query_gpu)
        self._on_tick = on_tick
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peaks = dict(vram_peak_alloc_mb=0.0, vram_peak_reserved_mb=0.0, gpu_mem_used_mib=0.0)
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="campaign-v13-host", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(10.0, 2 * self.interval_s))
            self._thread = None

    def peaks(self) -> dict[str, float]:
        self.note_peaks()
        with self._lock:
            return dict(self._peaks)

    def reset_peaks(self) -> None:
        with self._lock:
            for key in self._peaks:
                self._peaks[key] = 0.0

    def note_peaks(self, sample: Mapping[str, Any] | None = None) -> None:
        """Fold the current allocator peaks in (trainers may reset torch's own counters)."""
        sample = sample if sample is not None else torch_vram_mb()
        with self._lock:
            for key in self._peaks:
                value = sample.get(key)
                if isinstance(value, int | float) and value > self._peaks[key]:
                    self._peaks[key] = float(value)

    def sample(self) -> dict[str, Any]:
        record: dict[str, Any] = dict(kind="host", ts=time.time(), pid=os.getpid())
        if self._context_fn is not None:
            with contextlib.suppress(Exception):
                record.update(dict(self._context_fn()))
        record.update(torch_vram_mb())
        record.update(read_meminfo())
        try:
            load = os.getloadavg()
            record.update(load_1m=load[0], load_5m=load[1])
        except OSError:
            record.update(load_1m=None, load_5m=None)
        try:
            pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
            record["process_rss_gib"] = pages * os.sysconf("SC_PAGE_SIZE") / 1024.0**3
        except (OSError, ValueError, IndexError):
            record["process_rss_gib"] = None
        if self._query_gpu:
            record.update(query_nvidia_smi())
        self.note_peaks(record)
        return record

    def _loop(self) -> None:
        while True:
            try:
                record = self.sample()
                self.writer.write(record)
                if self.heartbeat_path is not None:
                    write_json_atomic(self.heartbeat_path, record)
                if self._on_tick is not None:
                    self._on_tick()
            except Exception:  # noqa: BLE001 - telemetry must never stop a training job
                pass
            if self._stop.wait(self.interval_s):
                return
