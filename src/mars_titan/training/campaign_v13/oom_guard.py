"""GPU out-of-memory guard: free, retry with gradient checkpointing, then one size down.

The guard never hides other errors and never lets an out-of-memory error leave a job half
handled: every failed attempt is recorded and the caller receives the trail with the result.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any


class OOMExhaustedError(RuntimeError):
    """Every size of the ladder ran out of GPU memory."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        super().__init__(f"out of GPU memory at every size after {len(events)} attempts")
        self.events = events


@dataclass
class GuardOutcome:
    result: Any
    size: Any
    size_index: int
    grad_ckpt: bool
    events: list[dict[str, Any]] = field(default_factory=list)


def is_oom_error(exc: BaseException) -> bool:
    """torch.cuda.OutOfMemoryError, or the RuntimeError spelling some CUDA paths still raise."""
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def free_gpu_memory() -> None:
    """Drop Python garbage and return cached allocator blocks to the device."""
    gc.collect()
    try:
        import torch
    except ImportError:  # pragma: no cover
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        with_ipc = getattr(torch.cuda, "ipc_collect", None)
        if with_ipc is not None:
            with_ipc()


def run_with_oom_guard(
    run_fn: Callable[[Any, bool], Any],
    *,
    sizes: Sequence[Any],
    start_index: int = 0,
    grad_ckpt_initial: bool = False,
    allow_grad_ckpt_retry: bool = True,
    probe_fn: Callable[[Any, bool], Any] | None = None,
    cleanup: Callable[[], None] = free_gpu_memory,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> GuardOutcome:
    """Run run_fn(size, grad_ckpt) over sizes ordered from the preferred one to the smallest.

    probe_fn(size, grad_ckpt), when given, runs first as a cheap trial step. On out of memory
    in either stage: free memory, retry the same size with gradient checkpointing, then move one
    size down (keeping checkpointing on). Raises OOMExhaustedError when no size is left.
    """
    if not sizes:
        raise ValueError("the OOM guard needs at least one size")
    events: list[dict[str, Any]] = []
    index = max(0, min(int(start_index), len(sizes) - 1))
    grad_ckpt = bool(grad_ckpt_initial)
    while True:
        size = sizes[index]
        stage = "probe"
        error: str | None = None
        try:
            if probe_fn is not None:
                probe_fn(size, grad_ckpt)
            stage = "run"
            result = run_fn(size, grad_ckpt)
        except BaseException as exc:  # noqa: BLE001 - re-raised unless it is an OOM
            if not is_oom_error(exc):
                raise
            error = str(exc)[:400]
        else:
            return GuardOutcome(result, size, index, grad_ckpt, events)
        # The exception (and the frames that held GPU tensors) is gone here: now free memory.
        cleanup()
        if not grad_ckpt and allow_grad_ckpt_retry:
            action, nxt = "retry_with_grad_ckpt", (index, True)
        elif index + 1 < len(sizes):
            action, nxt = "step_down", (index + 1, grad_ckpt or allow_grad_ckpt_retry)
        else:
            action, nxt = "give_up", (index, grad_ckpt)
        event = dict(
            event="oom",
            stage=stage,
            size=str(size),
            grad_ckpt=grad_ckpt,
            action=action,
            error=error,
        )
        events.append(event)
        if on_event is not None:
            on_event(event)
        if action == "give_up":
            raise OOMExhaustedError(events)
        index, grad_ckpt = nxt
