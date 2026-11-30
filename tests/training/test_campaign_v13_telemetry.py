"""Step, loss and host telemetry of the V13 campaign (CPU only, tiny models)."""

from __future__ import annotations

import gzip
import json
import math
import time
from pathlib import Path

import pytest
import torch
from torch import nn

from mars_titan.training.campaign_v13.telemetry import (
    HostSampler,
    RotatingJsonlGz,
    StepTelemetry,
    read_stream,
)


class TinyLoss(nn.Module):
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        mse = (pred - target).square().mean()
        l1 = (pred - target).abs().mean()
        return {"total": mse + 0.1 * l1, "mse": mse, "l1": l1, "weights": pred.detach()}


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(8, 16), nn.SiLU())
        self.layers = nn.ModuleList([nn.Linear(16, 16) for _ in range(2)])
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        for layer in self.layers:
            h = torch.tanh(layer(h))
        return self.head(h)


def _train(steps: int, telemetry: StepTelemetry, *, lr: float = 0.05, poison_at: int = -1) -> None:
    torch.manual_seed(0)
    net = TinyNet()
    telemetry.attach_model(net)
    crit = TinyLoss()
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    x = torch.randn(32, 8)
    y = torch.randn(32, 1)
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        out = crit(net(x), y)
        out["total"].backward()
        if step == poison_at:
            net.head.weight.grad.fill_(float("nan"))
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.05)
        opt.step()


def test_rotation_is_atomic_and_never_leaves_partial_files(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=3, max_seconds=3600.0)
    for i in range(7):
        writer.write({"i": i})
    parts = sorted(p.name for p in tmp_path.iterdir())
    assert parts == ["steps-000000.jsonl.gz", "steps-000001.jsonl.gz"]  # 7th record is buffered
    writer.close()
    parts = sorted(p.name for p in tmp_path.iterdir())
    assert parts == ["steps-000000.jsonl.gz", "steps-000001.jsonl.gz", "steps-000002.jsonl.gz"]
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    with gzip.open(tmp_path / "steps-000000.jsonl.gz", "rt", encoding="utf-8") as fh:
        assert [json.loads(line)["i"] for line in fh] == [0, 1, 2]
    assert [r["i"] for r in read_stream(tmp_path, "steps")] == list(range(7))


def test_a_restart_continues_the_sequence_and_time_also_rotates(tmp_path: Path) -> None:
    clock = [100.0]
    first = RotatingJsonlGz(
        tmp_path, "host", max_records=100, max_seconds=60.0, clock=lambda: clock[0]
    )
    first.write({"a": 1})
    clock[0] += 61.0
    first.write({"a": 2})  # the time limit closes the part
    first.close()
    second = RotatingJsonlGz(tmp_path, "host", max_records=100, max_seconds=60.0)
    second.write({"a": 3})
    second.close()
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["host-000000.jsonl.gz", "host-000001.jsonl.gz"]
    assert [r["a"] for r in read_stream(tmp_path, "host")] == [1, 2, 3]
    assert read_stream(tmp_path, "missing") == []


def test_step_records_carry_gradient_weight_update_and_clip_statistics(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=5, context={"job_id": "j1"})
    telemetry.set_context(phase="train")
    with telemetry:
        _train(20, telemetry)
    writer.close()
    records = read_stream(tmp_path, "steps")
    assert [r["step"] for r in records] == [1, 5, 10, 15, 20]
    rec = records[-1]
    assert rec["job_id"] == "j1" and rec["phase"] == "train" and rec["optimizer"] == "SGD"
    assert rec["lr"] == {"min": 0.05, "max": 0.05}
    assert rec["grad_norm"] > 0.0 and rec["weight_norm"] > 0.0
    assert set(rec["grad_norm_blocks"]) == {"encoder", "layers.0", "layers.1", "head"}
    assert math.isclose(
        rec["grad_norm"] ** 2, sum(v**2 for v in rec["grad_norm_blocks"].values()), rel_tol=1e-4
    )
    assert math.isclose(
        rec["weight_norm"] ** 2, sum(v**2 for v in rec["weight_norm_blocks"].values()), rel_tol=1e-4
    )
    # SGD after clipping to 0.05: ||dW|| = lr * ||g|| <= 0.05 * 0.05
    assert 0.0 < rec["update_ratio"] <= 0.05 * 0.05 / rec["weight_norm"] * 1.01
    assert set(rec["update_ratio_blocks"]) == set(rec["grad_norm_blocks"])
    assert rec["update_ratio_coverage"] == pytest.approx(1.0)
    assert rec["window_steps"] == 5
    assert rec["clip_calls"] == 5 and 0 <= rec["clip_events"] <= 5
    assert rec["preclip_norm_max"] >= rec["preclip_norm_mean"] > 0.0
    assert rec["steps_per_s"] > 0.0 and rec["train_forwards"] == 20
    assert rec["nonfinite"] == {
        "grad_tensors": 0,
        "weight_tensors": 0,
        "preclip_norms": 0,
        "loss": 0,
    }
    summary = telemetry.summary()
    assert summary["optimizer_steps"] == {"train": {"SGD": 20}}
    assert summary["samples_written"] == 5


def test_no_host_synchronisation_happens_between_sampled_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=10)
    syncs: list[int] = []
    real_tolist = torch.Tensor.tolist
    real_item = torch.Tensor.item

    def counting_tolist(self: torch.Tensor):
        syncs.append(telemetry.global_step)
        return real_tolist(self)

    def counting_item(self: torch.Tensor):
        syncs.append(telemetry.global_step)
        return real_item(self)

    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    with telemetry:
        _train(30, telemetry)
    writer.close()
    assert sorted(set(syncs)) == [1, 10, 20, 30]  # only on sampled steps
    assert len(syncs) == 4  # and exactly one transfer on each


def test_loss_modules_are_hooked_by_class_and_report_components(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=4, loss_classes=(TinyLoss,))
    with telemetry:
        _train(8, telemetry)
    writer.close()
    assert not hasattr(TinyLoss.__init__, "_campaign_v13_patched")
    rec = read_stream(tmp_path, "steps")[-1]
    assert set(rec["loss"]) == {"TinyLoss/total", "TinyLoss/mse", "TinyLoss/l1"}
    assert rec["loss"]["TinyLoss/total"] == pytest.approx(
        rec["loss"]["TinyLoss/mse"] + 0.1 * rec["loss"]["TinyLoss/l1"], rel=1e-4
    )


def test_explicit_loss_observations_and_nonfinite_counters(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=4)
    with telemetry:
        torch.manual_seed(0)
        net = TinyNet()
        telemetry.attach_model(net)
        opt = torch.optim.SGD(net.parameters(), lr=0.01)
        x = torch.randn(16, 8)
        for step in range(4):
            opt.zero_grad(set_to_none=True)
            loss = net(x).square().mean()
            total = loss * float("nan") if step == 2 else loss
            telemetry.observe_loss(total, {"tasks": torch.stack([loss, 2 * loss]), "gib": loss})
            loss.backward()
            if step == 3:
                net.head.weight.grad.fill_(float("inf"))
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=False)
            opt.step()
    writer.close()
    rec = read_stream(tmp_path, "steps")[-1]
    assert rec["step"] == 4
    assert rec["nonfinite"]["loss"] == 1
    assert rec["nonfinite"]["grad_tensors"] >= 1 and rec["nonfinite"]["preclip_norms"] == 1
    assert set(rec["loss"]) == {"total", "tasks/0", "tasks/1", "gib"}
    assert rec["loss"]["tasks/1"] == pytest.approx(2 * rec["loss"]["tasks/0"], rel=1e-5)
    assert telemetry.summary()["nonfinite_total"]["loss"] == 1


def test_hooks_are_removed_and_tiny_auxiliary_optimizers_are_ignored(tmp_path: Path) -> None:
    original_clip = torch.nn.utils.clip_grad_norm_
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=1, min_tracked_elements=64)
    with telemetry:
        assert torch.nn.utils.clip_grad_norm_ is not original_clip
        scalar = torch.zeros(6, requires_grad=True)
        aux = torch.optim.Adam([scalar], lr=0.1)
        scalar.sum().backward()
        aux.step()
        _train(2, telemetry)
    assert torch.nn.utils.clip_grad_norm_ is original_clip
    writer.close()
    records = read_stream(tmp_path, "steps")
    assert {r["optimizer"] for r in records} == {"SGD"}
    before = len(records)
    _train(3, telemetry)  # after removal nothing is recorded
    assert len(read_stream(tmp_path, "steps")) == before


def test_blocks_fall_back_to_parameter_groups_without_a_model(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path, "steps", max_records=1000)
    telemetry = StepTelemetry(writer, every_n_steps=1, min_tracked_elements=1)
    net = TinyNet()
    groups = [
        {"params": list(net.encoder.parameters()), "mup_role": "input"},
        {"params": list(net.layers.parameters()) + list(net.head.parameters())},
    ]
    opt = torch.optim.SGD(groups, lr=0.01)
    with telemetry:
        net(torch.randn(4, 8)).sum().backward()
        opt.step()
    writer.close()
    rec = read_stream(tmp_path, "steps")[0]
    assert set(rec["grad_norm_blocks"]) == {"group0:input", "group1"}


def test_host_sampler_writes_records_and_a_heartbeat(tmp_path: Path) -> None:
    writer = RotatingJsonlGz(tmp_path / "telemetry", "host", max_records=1000)
    heartbeat = tmp_path / "workers" / "worker-0.json"
    sampler = HostSampler(
        writer,
        interval_s=0.05,
        heartbeat_path=heartbeat,
        context_fn=lambda: {"job_id": "j1", "phase": "train"},
        query_gpu=False,
    )
    sampler.start()
    time.sleep(0.3)
    sampler.stop()
    writer.close()
    records = read_stream(tmp_path / "telemetry", "host")
    assert len(records) >= 2
    rec = records[-1]
    assert rec["kind"] == "host" and rec["job_id"] == "j1"
    assert rec["host_ram_avail_gib"] > 0.0 and rec["process_rss_gib"] > 0.0
    assert {"vram_alloc_mb", "vram_peak_alloc_mb", "vram_peak_reserved_mb", "load_1m"} <= set(rec)
    beat = json.loads(heartbeat.read_text(encoding="utf-8"))
    assert beat["phase"] == "train" and beat["pid"] > 0
    assert sampler.peaks()["vram_peak_alloc_mb"] >= 0.0
