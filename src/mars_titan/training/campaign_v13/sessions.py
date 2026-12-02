"""Session access plan for trainers that were written against in-memory lists.

The V13 loader returns lazy sequences that rebuild each session from memory-mapped files. The
reused trainers only need len(), integer indexing, slicing and iteration, so they accept those
sequences as they are. What a lazy sequence lacks is read-ahead: every access is synchronous
disk work in the training loop. This module adds it without copying the dataset:

* PrefetchSessions: the same sequence with a background reader that stays a few sessions ahead.
* plan_sessions(): measures rows x bytes and decides, per split, whether to keep it lazy with
  read-ahead, hold it in host memory (small validation, calibration and evaluation splits) or
  let the trainer preload it on the GPU (only when it fits the worker budget with margin).
* AblatedSessions / ablate_blocks(): the same sessions with the physics columns of a feature
  block set to zero, for the "without block X" jobs. The stored data is never written.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

SPLITS: tuple[str, ...] = ("train", "val", "cal", "eval")
DISCRETE_GPU_TARGETS: frozenset[str] = frozenset({"sm_120", "sm_90"})
PHYSICS_KEY = "physics_v4"
_READ_LOCK = threading.RLock()  # reentrant: nested PrefetchSessions + worst_case_session reads
_END = object()


class PrefetchSessions(Sequence):  # type: ignore[type-arg]
    """Lazy session sequence with a bounded read-ahead thread per iteration."""

    def __init__(
        self,
        base: Sequence[Any],
        *,
        depth: int = 4,
        on_load_ms: Callable[[float], None] | None = None,
    ) -> None:
        self._base = base
        self._depth = max(1, int(depth))
        self._on_load_ms = on_load_ms

    @property
    def base(self) -> Sequence[Any]:
        return self._base

    def set_load_callback(self, callback: Callable[[float], None] | None) -> None:
        self._on_load_ms = callback

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, item: int | slice) -> Any:
        if isinstance(item, slice):
            with _READ_LOCK:
                if hasattr(self._base, "__getitem__"):
                    value = self._base[item]
                else:
                    from mars_titan.data.session_store_v13 import SessionSequence, SessionStore

                    if isinstance(self._base, SessionStore):
                        value = SessionSequence.from_store(self._base)[item]
                    elif callable(getattr(self._base, "get", None)):
                        value = [self._base.get(i) for i in range(*item.indices(len(self._base)))]
                    else:
                        raise TypeError(f"Unsupported base sequence: {type(self._base).__name__}")
            return PrefetchSessions(value, depth=self._depth, on_load_ms=self._on_load_ms)
        idx = int(item)
        total = len(self._base)
        if idx < 0:
            idx += total
        if not 0 <= idx < total:
            raise IndexError(f"session index {item} out of range [0, {total})")
        with _READ_LOCK:
            if hasattr(self._base, "__getitem__"):
                return self._base[idx]
            if callable(getattr(self._base, "get", None)):
                return self._base.get(idx)
            raise TypeError(f"Unsupported base sequence: {type(self._base).__name__}")

    def __add__(self, other: Any) -> PrefetchSessions:
        if not isinstance(other, PrefetchSessions):
            return NotImplemented
        return PrefetchSessions(
            self._base + other._base,
            depth=self._depth,
            on_load_ms=self._on_load_ms or other._on_load_ms,
        )

    def day_ints(self) -> Any:
        attr = getattr(self._base, "day_ints", None)
        if attr is not None:
            return attr() if callable(attr) else attr
        import numpy as np

        from mars_titan.models.mmarrs.pareto_v12_sota import extract_pre2024_session_day

        return np.asarray(
            [
                extract_pre2024_session_day(self._base[i], context="PrefetchSessions")
                for i in range(len(self._base))
            ],
            dtype=np.int64,
        )

    def n_rows(self) -> int:
        return int(self._base.n_rows())  # type: ignore[attr-defined]

    def rows_per_session(self) -> list[int] | None:
        return sequence_rows_per_session(self._base)

    def __iter__(self) -> Iterator[Any]:
        total = len(self._base)
        buffer: queue.Queue[Any] = queue.Queue(maxsize=self._depth)
        stop = threading.Event()
        on_load = self._on_load_ms

        def reader() -> None:
            try:
                for i in range(total):
                    if stop.is_set():
                        return
                    # Cancellation-aware lock acquisition prevents starting a new read after close
                    acquired = False
                    while not stop.is_set():
                        if _READ_LOCK.acquire(timeout=0.05):
                            acquired = True
                            break
                    if not acquired or stop.is_set():
                        if acquired:
                            _READ_LOCK.release()
                        return
                    try:
                        if hasattr(self._base, "__getitem__"):
                            item = self._base[i]
                        elif callable(getattr(self._base, "get", None)):
                            item = self._base.get(i)
                        else:
                            raise TypeError(
                                f"Unsupported base sequence: {type(self._base).__name__}"
                            )
                    finally:
                        _READ_LOCK.release()
                    while not stop.is_set():
                        try:
                            buffer.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                while not stop.is_set():
                    try:
                        buffer.put(_END, timeout=0.2)
                        break
                    except queue.Full:
                        continue
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
                while not stop.is_set():
                    try:
                        buffer.put(exc, timeout=0.2)
                        break
                    except queue.Full:
                        continue

        thread = threading.Thread(target=reader, name="campaign-v13-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                t0 = time.perf_counter() if on_load is not None else 0.0
                item = buffer.get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                if on_load is not None:
                    on_load((time.perf_counter() - t0) * 1000.0)
                yield item
        finally:
            stop.set()
            # Drain queued slots non-blockingly so a reader blocked on `put` exits immediately
            while True:
                try:
                    buffer.get_nowait()
                except queue.Empty:
                    break
            thread.join(timeout=5.0)
            if thread.is_alive():
                import warnings

                warnings.warn(
                    "PrefetchSessions reader thread did not exit within 5.0s after close "
                    "(underlying storage read still blocked).",
                    RuntimeWarning,
                    stacklevel=2,
                )


def sequence_rows_per_session(sessions: Sequence[Any]) -> list[int] | None:
    """Return exact per-session row counts without loading tensors when lazy metadata is present."""
    if sessions is None or len(sessions) == 0:
        return []
    if isinstance(sessions, PrefetchSessions | AblatedSessions):
        return sequence_rows_per_session(sessions.base)
    # Unknown custom transforms may filter/expand rows -> fall back to inspecting actual sessions
    transforms = getattr(sessions, "_transforms", ())
    if transforms and not all(
        bool(getattr(fn, "_preserves_row_count", False)) for fn in transforms
    ):
        return None
    rps_attr = getattr(sessions, "rows_per_session", None)
    if rps_attr is not None:
        res = rps_attr() if callable(rps_attr) else rps_attr
        if res is not None:
            return [int(v) for v in res]
    # Legacy single-store wrapper holding `_store._sessions` + `_indices`
    store = getattr(sessions, "_store", None)
    indices = getattr(sessions, "_indices", None)
    store_sessions = getattr(store, "_sessions", None)
    if store_sessions is not None and indices is not None:
        try:
            return [
                int(store_sessions[int(i)][2]) - int(store_sessions[int(i)][1]) for i in indices
            ]
        except (IndexError, TypeError, ValueError):
            pass
    # SessionSequence `_parts`: list of `(SessionStore, indices)` pairs OR chained sub-sequences
    parts = getattr(sessions, "_parts", None)
    if isinstance(parts, list | tuple):
        out: list[int] = []
        for part in parts:
            if isinstance(part, tuple) and len(part) == 2:
                part_store, part_ix = part
                part_rps = getattr(part_store, "rows_per_session", None)
                if part_rps is not None:
                    arr = part_rps() if callable(part_rps) else part_rps
                    if arr is not None:
                        out.extend(int(v) for v in arr[part_ix])
                        continue
                part_sess = getattr(part_store, "_sessions", None)
                if part_sess is not None:
                    try:
                        out.extend(
                            int(part_sess[int(i)][2]) - int(part_sess[int(i)][1]) for i in part_ix
                        )
                        continue
                    except (IndexError, TypeError, ValueError):
                        return None
                return None
            sub = sequence_rows_per_session(part)
            if sub is None:
                return None
            out.extend(sub)
        return out
    return None


def worst_case_session(splits: Mapping[str, Any]) -> dict[str, Any]:
    """Return the session with maximum cross-sectional rows across all splits for OOM probing."""
    best_split: str | None = None
    best_idx = -1
    best_rows = -1
    for name in SPLITS:
        seq = splits.get(name)
        if seq is None or len(seq) == 0:
            continue
        counts = sequence_rows_per_session(seq)
        if counts is not None and len(counts) == len(seq):
            local_idx = max(range(len(counts)), key=lambda i: counts[i])
            local_rows = int(counts[local_idx])
        else:
            # In-memory sequences or unknown transforms: inspect actual row counts (exact max!)
            # Scope `_READ_LOCK` per individual session read so concurrent prefetchers don't starve.
            local_idx = -1
            local_rows = -1
            for i in range(len(seq)):
                with _READ_LOCK:
                    sess_i = seq[i]
                _, r = session_bytes(sess_i)
                if r > local_rows:
                    local_rows = r
                    local_idx = i
        if local_rows > best_rows:
            best_rows = local_rows
            best_split = name
            best_idx = local_idx
    if best_split is not None and best_idx >= 0:
        with _READ_LOCK:
            return splits[best_split][best_idx]
    return splits["eval"][-1]


def session_bytes(session: Mapping[str, Any]) -> tuple[int, int]:
    """(bytes, rows) of one session: every tensor it carries and its number of assets."""
    total = 0
    rows = 0
    for value in session.values():
        numel = getattr(value, "numel", None)
        size = getattr(value, "element_size", None)
        if callable(numel) and callable(size):
            total += int(numel()) * int(size())
    ids = session.get("asset_ids")
    if ids is not None and hasattr(ids, "shape"):
        rows = int(ids.shape[0])
    elif "target_returns" in session:
        rows = int(session["target_returns"].shape[0])
    return total, rows


def estimate_split_bytes(sessions: Sequence[Any]) -> dict[str, Any]:
    """Estimated size of a split from its first and last sessions and its row count."""
    n = len(sessions)
    if n == 0:
        return dict(sessions=0, rows=0, bytes=0)
    b0, r0 = session_bytes(sessions[0])
    b1, r1 = session_bytes(sessions[-1])
    counter = getattr(sessions, "n_rows", None)
    if callable(counter) and (r0 + r1) > 0:
        rows = int(counter())
        est = int((b0 + b1) / float(r0 + r1) * rows)
    else:
        rows = int((r0 + r1) / 2.0 * n)
        est = int((b0 + b1) / 2.0 * n)
    return dict(sessions=n, rows=rows, bytes=est)


def plan_sessions(
    splits: Mapping[str, Any],
    *,
    device_type: str,
    hardware_target: str,
    vram_budget_gb: float | None,
    host_list_max_gb: float = 8.0,
    gpu_preload_max_fraction: float = 0.2,
    prefetch_depth: int = 4,
    allow_gpu_preload: bool = True,
    workers: int = 1,
    on_load_ms: Callable[[float], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (splits for the trainer, plan) after measuring each split.

    Lists are passed through untouched. A lazy split becomes a host list when cumulative
    non-train host RAM stays within `host_list_max_gb / workers` (preventing multi-worker
    host RAM blowup on V14), otherwise a read-ahead view. GPU preload of every split is
    proposed only on discrete-memory GPUs (`sm_120`, `sm_90`) when the whole data fits
    within `gpu_preload_max_fraction` of the worker VRAM budget; unified memory (`sm_121`)
    never preloads.
    """
    out = dict(splits)
    plan: dict[str, Any] = {}
    gib = 1024.0**3
    n_workers = max(1, int(workers))
    per_worker_host_gib = float(host_list_max_gb) / float(n_workers)
    per_worker_host_bytes = per_worker_host_gib * gib
    cumulative_host_bytes = 0
    total_bytes = 0
    for name in SPLITS:
        sessions = splits.get(name)
        if sessions is None:
            continue
        measured = estimate_split_bytes(sessions)
        total_bytes += int(measured["bytes"])
        entry = dict(measured, gib=round(measured["bytes"] / gib, 3))
        if isinstance(sessions, list | tuple):
            entry["mode"] = "list_as_given"
        elif (
            name != "train" and (cumulative_host_bytes + measured["bytes"]) <= per_worker_host_bytes
        ):
            with _READ_LOCK:
                out[name] = [sessions[i] for i in range(len(sessions))]
            cumulative_host_bytes += int(measured["bytes"])
            entry["mode"] = "host_list"
        else:
            out[name] = PrefetchSessions(sessions, depth=prefetch_depth, on_load_ms=on_load_ms)
            entry["mode"] = "lazy_prefetch"
        plan[name] = entry
    budget_bytes = (vram_budget_gb or 0.0) * gib
    preload = bool(
        allow_gpu_preload
        and device_type == "cuda"
        and hardware_target in DISCRETE_GPU_TARGETS
        and budget_bytes > 0.0
        and total_bytes <= gpu_preload_max_fraction * budget_bytes
    )
    plan["total_gib"] = round(total_bytes / gib, 3)
    plan["vram_budget_gib"] = vram_budget_gb
    plan["workers"] = n_workers
    plan["host_list_budget_per_worker_gib"] = round(per_worker_host_gib, 3)
    plan["host_list_used_gib"] = round(cumulative_host_bytes / gib, 3)
    plan["gpu_preload"] = preload
    plan["gpu_preload_rule"] = (
        f"sm_120/sm_90 only and data <= {gpu_preload_max_fraction:.0%} of the worker VRAM budget"
    )
    return out, plan


def block_columns(layout: Mapping[str, Any], blocks: Sequence[str]) -> list[dict[str, Any]]:
    """Column range of physics_v4 that each block occupies: its features, then its mask."""
    columns: list[dict[str, Any]] = []
    for name in blocks:
        entry = layout.get(name)
        if entry is None:
            raise KeyError(
                f"block {name!r} is not in the loaded data; blocks present: {sorted(layout)}"
            )
        if entry.get("physics_offset") is None:
            raise ValueError(
                f"block {name!r} is joined as separate keys, not as columns of {PHYSICS_KEY}: "
                "it cannot be ablated by zeroing columns"
            )
        start = int(entry["physics_offset"])
        features = int(entry["physics_feature_width"])
        mask = int(entry["physics_mask_width"])
        columns.append(
            dict(
                block=str(name),
                start=start,
                stop=start + features + mask,
                feature_width=features,
                mask_width=mask,
                sha256=entry.get("sha256"),
            )
        )
    return columns


class AblatedSessions(Sequence):  # type: ignore[type-arg]
    """Lazy view of a session sequence with some columns of physics_v4 set to zero.

    Every session it returns is a shallow copy whose physics tensor is a fresh one; the
    sessions of the underlying sequence (memory-mapped store or list) are never written.
    """

    def __init__(
        self, base: Sequence[Any], ranges: Sequence[tuple[int, int]], *, key: str = PHYSICS_KEY
    ) -> None:
        self._base = base
        self._ranges = tuple((int(start), int(stop)) for start, stop in ranges)
        self._key = key

    @property
    def base(self) -> Sequence[Any]:
        return self._base

    @property
    def ranges(self) -> tuple[tuple[int, int], ...]:
        return self._ranges

    def rows_per_session(self) -> list[int] | None:
        return sequence_rows_per_session(self._base)

    def __getattr__(self, name: str) -> Any:
        if name in ("day_ints", "n_rows"):
            return getattr(self._base, name)
        raise AttributeError(name)

    def _ablate(self, session: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(session)
        physics = session[self._key]
        width = int(physics.shape[-1])
        fresh = physics.clone() if hasattr(physics, "clone") else physics.copy()
        for start, stop in self._ranges:
            if start < 0 or stop > width:
                raise ValueError(
                    f"columns {start}:{stop} of an ablated block lie outside {self._key}, which "
                    f"has {width} columns"
                )
            fresh[..., start:stop] = 0
        out[self._key] = fresh
        return out

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, item: int | slice) -> Any:
        value = self._base[item]
        if isinstance(item, slice):
            return AblatedSessions(value, self._ranges, key=self._key)
        return self._ablate(value)

    def __iter__(self) -> Iterator[Any]:
        for session in self._base:
            yield self._ablate(session)

    def __add__(self, other: Any) -> AblatedSessions:
        same = isinstance(other, AblatedSessions) and other._ranges == self._ranges
        if not same or other._key != self._key:
            return NotImplemented
        return AblatedSessions(self._base + other._base, self._ranges, key=self._key)


def ablate_blocks(
    splits: Mapping[str, Any], blocks: Sequence[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Splits in which the named blocks are absent from every session, and the record of it.

    A block sits in physics_v4 as [normalised features | mask]. Setting both to zero in every
    training, validation, calibration and evaluation session tells the model that the block is
    missing, without changing the width of its input or the data on disk.
    """
    names = list(dict.fromkeys(str(block) for block in blocks))
    if not names:
        raise ValueError("a block ablation needs at least one block name")
    layout = dict(splits.get("block_layout") or {})
    columns = block_columns(layout, names)
    ranges = [(column["start"], column["stop"]) for column in columns]
    out = dict(splits)
    for name in SPLITS:
        if name in out:
            out[name] = AblatedSessions(out[name], ranges)
    record = dict(
        blocks=names,
        columns=columns,
        zeroed_columns=sum(stop - start for start, stop in ranges),
        physics_key=PHYSICS_KEY,
        value=0.0,
        kept_blocks=[name for name in layout if name not in names],
    )
    out["ablation"] = record
    return out, record
