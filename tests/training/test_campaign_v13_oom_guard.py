"""GPU out-of-memory guard of the V13 campaign (simulated errors, CPU only)."""

from __future__ import annotations

import pytest
import torch

from mars_titan.training.campaign_v13.oom_guard import (
    OOMExhaustedError,
    is_oom_error,
    run_with_oom_guard,
)


def _oom() -> BaseException:
    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")


def test_oom_is_recognised_in_both_spellings() -> None:
    assert is_oom_error(_oom())
    assert is_oom_error(RuntimeError("CUDA error: out of memory"))
    assert not is_oom_error(RuntimeError("shape mismatch"))
    assert not is_oom_error(ValueError("out of memory"))


def test_first_retry_enables_gradient_checkpointing_at_the_same_size() -> None:
    calls: list[tuple[int, bool]] = []
    freed: list[int] = []

    def run(size: int, grad_ckpt: bool) -> str:
        calls.append((size, grad_ckpt))
        if not grad_ckpt:
            raise _oom()
        return f"ok-{size}"

    out = run_with_oom_guard(run, sizes=[512, 384, 256], cleanup=lambda: freed.append(1))
    assert out.result == "ok-512"
    assert (out.size, out.grad_ckpt, out.size_index) == (512, True, 0)
    assert calls == [(512, False), (512, True)]
    assert len(freed) == 1
    assert [e["action"] for e in out.events] == ["retry_with_grad_ckpt"]
    assert out.events[0]["stage"] == "run" and out.events[0]["size"] == "512"


def test_then_it_steps_one_size_down_and_records_every_event() -> None:
    def run(size: int, grad_ckpt: bool) -> str:
        if size > 256:
            raise _oom()
        return "small"

    out = run_with_oom_guard(run, sizes=[512, 384, 256], cleanup=lambda: None)
    assert out.result == "small"
    assert (out.size, out.grad_ckpt) == (256, True)
    assert [(e["size"], e["grad_ckpt"], e["action"]) for e in out.events] == [
        ("512", False, "retry_with_grad_ckpt"),
        ("512", True, "step_down"),
        ("384", True, "step_down"),
    ]


def test_probe_failures_are_handled_before_the_real_run() -> None:
    ran: list[int] = []

    def probe(size: int, grad_ckpt: bool) -> None:
        if size == 512:
            raise _oom()

    def run(size: int, grad_ckpt: bool) -> int:
        ran.append(size)
        return size

    out = run_with_oom_guard(run, sizes=[512, 384], probe_fn=probe, cleanup=lambda: None)
    assert out.result == 384 and ran == [384]
    assert [e["stage"] for e in out.events] == ["probe", "probe"]


def test_exhausting_the_ladder_raises_a_dedicated_error_with_the_trail() -> None:
    def run(size: int, grad_ckpt: bool) -> None:
        raise _oom()

    with pytest.raises(OOMExhaustedError) as info:
        run_with_oom_guard(run, sizes=[64], cleanup=lambda: None)
    assert [e["action"] for e in info.value.events] == ["retry_with_grad_ckpt", "give_up"]


def test_other_errors_are_not_swallowed() -> None:
    def run(size: int, grad_ckpt: bool) -> None:
        raise ValueError("bad config")

    with pytest.raises(ValueError, match="bad config"):
        run_with_oom_guard(run, sizes=[64], cleanup=lambda: None)


def test_grad_ckpt_retry_can_be_skipped_when_already_on() -> None:
    calls: list[tuple[int, bool]] = []

    def run(size: int, grad_ckpt: bool) -> int:
        calls.append((size, grad_ckpt))
        if size == 2:
            raise _oom()
        return size

    out = run_with_oom_guard(run, sizes=[2, 1], grad_ckpt_initial=True, cleanup=lambda: None)
    assert out.result == 1 and calls == [(2, True), (1, True)]
