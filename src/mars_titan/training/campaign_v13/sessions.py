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
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

SPLITS: tuple[str, ...] = ("train", "val", "cal", "eval")
PHYSICS_KEY = "physics_v4"
_READ_LOCK = threading.Lock()  # the session store keeps a small cache that is not thread safe
_END = object()


class PrefetchSessions(Sequence):  # type: ignore[type-arg]
    """Lazy session sequence with a bounded read-ahead thread per iteration."""

    def __init__(self, base: Sequence[Any], *, depth: int = 4) -> None:
        self._base = base
        self._depth = max(1, int(depth))

    @property
    def base(self) -> Sequence[Any]:
        return self._base

    def __len__(self) -> int:
        return len(self._base)

    def __getitem__(self, item: int | slice) -> Any:
        with _READ_LOCK:
            value = self._base[item]
        if isinstance(item, slice):
            return PrefetchSessions(value, depth=self._depth)
        return value

    def __add__(self, other: Any) -> PrefetchSessions:
        if not isinstance(other, PrefetchSessions):
            return NotImplemented
        return PrefetchSessions(self._base + other._base, depth=self._depth)

    def day_ints(self) -> Any:
        return self._base.day_ints()  # type: ignore[attr-defined]

    def n_rows(self) -> int:
        return int(self._base.n_rows())  # type: ignore[attr-defined]

    def __iter__(self) -> Iterator[Any]:
        total = len(self._base)
        buffer: queue.Queue[Any] = queue.Queue(maxsize=self._depth)
        stop = threading.Event()

        def reader() -> None:
            try:
                for i in range(total):
                    if stop.is_set():
                        return
                    with _READ_LOCK:
                        item = self._base[i]
                    while not stop.is_set():
                        try:
                            buffer.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                buffer.put(_END)
            except BaseException as exc:  # noqa: BLE001 - re-raised in the consumer
                buffer.put(exc)

        thread = threading.Thread(target=reader, name="campaign-v13-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                item = buffer.get()
                if item is _END:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join(timeout=5.0)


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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return (splits for the trainer, plan) after measuring each split.

    Lists are passed through untouched. A lazy split becomes a host list when it is small
    (validation, calibration, evaluation), otherwise a read-ahead view. GPU preload of every
    split is proposed only on discrete-memory hardware when the whole data needs at most
    gpu_preload_max_fraction of the worker VRAM budget; unified memory (sm_121) never preloads.
    """
    out = dict(splits)
    plan: dict[str, Any] = {}
    gib = 1024.0**3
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
        elif name != "train" and measured["bytes"] <= host_list_max_gb * gib:
            with _READ_LOCK:
                out[name] = [sessions[i] for i in range(len(sessions))]
            entry["mode"] = "host_list"
        else:
            out[name] = PrefetchSessions(sessions, depth=prefetch_depth)
            entry["mode"] = "lazy_prefetch"
        plan[name] = entry
    budget_bytes = (vram_budget_gb or 0.0) * gib
    preload = bool(
        allow_gpu_preload
        and device_type == "cuda"
        and hardware_target == "sm_120"
        and budget_bytes > 0.0
        and total_bytes <= gpu_preload_max_fraction * budget_bytes
    )
    plan["total_gib"] = round(total_bytes / gib, 3)
    plan["vram_budget_gib"] = vram_budget_gb
    plan["gpu_preload"] = preload
    plan["gpu_preload_rule"] = (
        f"sm_120 only and data <= {gpu_preload_max_fraction:.0%} of the worker VRAM budget"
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

    def __getattr__(self, name: str) -> Any:
        if name in ("day_ints", "n_rows"):  # extras of the lazy store sequences, when present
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
