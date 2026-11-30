"""Unit tests for V14 PhaseProfiler fixes, autograd bwd_ms, h2d_ms ContextVar, and JEPA hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from torch import nn

from mars_titan.models.mmarrs.hardware_blackwell import AsyncSessionPrefetcher
from mars_titan.training.campaign_v13.telemetry import (
    PhaseProfiler,
    RotatingJsonlGz,
    StepTelemetry,
    active_step_telemetry,
    read_stream,
)


class _TinyModel(nn.Module):
    def __init__(self, d_in: int = 8, d_h: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_h), nn.SiLU(), nn.Linear(d_h, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _FakeCudaEvent:
    """Deterministic fake CUDA Event to test multi-microbatch accumulation on CPU-only runs."""

    def __init__(self, ts_ms: float, *, ready: bool = True) -> None:
        self._ts_ms = float(ts_ms)
        self._ready = bool(ready)

    def query(self) -> bool:
        return self._ready

    def elapsed_time(self, end: _FakeCudaEvent) -> float:
        return end._ts_ms - self._ts_ms


def test_active_step_telemetry_contextvar_isolation_and_restore(tmp_path: Path) -> None:
    assert active_step_telemetry() is None
    orig_bwd = torch.autograd.backward
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=100)
    tel = StepTelemetry(writer, every_n_steps=2, min_tracked_elements=1)

    with pytest.raises(RuntimeError, match="boom"):
        with tel:
            assert active_step_telemetry() is tel
            assert torch.autograd.backward is not orig_bwd
            raise RuntimeError("boom")

    assert active_step_telemetry() is None
    assert torch.autograd.backward is orig_bwd
    writer.close()


def test_phase_profiler_records_all_five_phases_with_autograd_bwd_and_h2d(tmp_path: Path) -> None:
    torch.manual_seed(0)
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=100)
    tel = StepTelemetry(writer, every_n_steps=4, min_tracked_elements=1)
    tel.set_context(phase="train")

    model = _TinyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    batches = [{"x": torch.randn(16, 8), "y": torch.randn(16, 1)} for _ in range(8)]

    with tel:
        tel.attach_model(model)
        for batch in AsyncSessionPrefetcher(batches, torch.device("cpu"), use_pinned=False):
            tel.record_data_load(1.25)
            opt.zero_grad(set_to_none=True)
            pred = model(batch["x"])
            loss = (pred - batch["y"]).square().mean()
            loss.backward()
            opt.step()
    writer.close()

    records = read_stream(tmp_path, "steps")
    assert [r["step"] for r in records] == [1, 4, 8]
    for rec in records:
        pp = rec["phase_profile"]
        for key in ("data_load_ms", "h2d_ms", "fwd_ms", "bwd_ms", "opt_ms"):
            assert pp[key] is not None, f"missing {key} on step {rec['step']}: {pp}"
            assert pp[key] >= 0.0
        assert pp["data_load_ms"] == pytest.approx(1.25, abs=1e-3)
        assert pp["gpu_compute_pct"] is not None


def test_phase_profiler_post_jepa_phase_transition_has_zero_modulo_desync(tmp_path: Path) -> None:
    """Non-divisible JEPA step count (e.g. 7 % 5 != 0) must not desync supervised train steps."""
    torch.manual_seed(7)
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=200)
    tel = StepTelemetry(writer, every_n_steps=5, min_tracked_elements=1)

    jepa = _TinyModel()
    model = _TinyModel()
    opt_jepa = torch.optim.AdamW(jepa.parameters(), lr=1e-3)
    opt_main = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(12, 8)
    y = torch.randn(12, 1)

    with tel:
        tel.attach_model(model)
        # Phase 1: JEPA pretrain (7 steps -> 7 % 5 == 2, mirroring 5544 % 50 == 44)
        tel.set_context(phase="pretrain")
        with tel.extra_fwd_module(jepa):
            for _ in range(7):
                tel.mark_h2d_start()
                tel.mark_h2d_end()
                opt_jepa.zero_grad(set_to_none=True)
                loss = (jepa(x) - y).square().mean()
                loss.backward()
                opt_jepa.step()

        # Phase 2: Supervised train (10 steps -> must sample steps 1, 5, 10 with ALL phases!)
        tel.set_context(phase="train")
        for _ in range(10):
            tel.mark_h2d_start()
            tel.mark_h2d_end()
            opt_main.zero_grad(set_to_none=True)
            loss = (model(x) - y).square().mean()
            loss.backward()
            opt_main.step()
    writer.close()

    records = read_stream(tmp_path, "steps")
    pre = [r for r in records if r["phase"] == "pretrain"]
    trn = [r for r in records if r["phase"] == "train"]
    assert [r["step"] for r in pre] == [1, 5]
    assert [r["step"] for r in trn] == [1, 5, 10]

    for rec in pre + trn:
        pp = rec["phase_profile"]
        for key in ("h2d_ms", "fwd_ms", "bwd_ms", "opt_ms"):
            assert pp[key] is not None, (
                f"phase={rec['phase']} step={rec['step']} missed {key}: {pp}"
            )


def test_phase_profiler_accumulates_multi_microbatch_events_without_overwrite() -> None:
    """ASAM (2x), BPTT (2x), and pool_sessions (4-8x) must sum, never overwrite."""
    now = [0.0]
    prof = PhaseProfiler(clock=lambda: now[0])

    # 3 microbatches on CPU path (10 ms + 25 ms + 15 ms = 50 ms)
    for dt_s in (0.010, 0.025, 0.015):
        prof.begin_phase("fwd", use_cuda_event=False)
        now[0] += dt_s
        prof.end_phase("fwd", use_cuda_event=False)

    # 2 microbatches on bwd (8 ms + 12 ms = 20 ms)
    for dt_s in (0.008, 0.012):
        prof.begin_phase("bwd", use_cuda_event=False)
        now[0] += dt_s
        prof.end_phase("bwd", use_cuda_event=False)

    out_cpu = prof.harvest(window_elapsed_s=0.100, window_steps=1)
    assert out_cpu["fwd_ms"] == pytest.approx(50.0, abs=1e-3)
    assert out_cpu["bwd_ms"] == pytest.approx(20.0, abs=1e-3)
    assert out_cpu["gpu_compute_pct"] == pytest.approx(70.0, abs=1e-2)

    # Multi-pair CUDA event accumulation path (verifies list[tuple[Event, Event]] summing)
    fake_pairs: list[tuple[Any, Any]] = [
        (_FakeCudaEvent(0.0), _FakeCudaEvent(4.5)),
        (_FakeCudaEvent(10.0), _FakeCudaEvent(17.25)),
        (_FakeCudaEvent(20.0), _FakeCudaEvent(22.0, ready=False)),  # unfinished ignored, no sync
    ]
    prof._cuda_events["fwd"] = fake_pairs
    out_cuda = prof.harvest(window_elapsed_s=0.050, window_steps=1)
    assert out_cuda["fwd_ms"] == pytest.approx(11.75, abs=1e-3)
