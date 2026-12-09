"""Offline unit tests for Stage-1 Century Pre-Training Engine v10."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from mars_titan.models.mmarrs.century_pretraining_v10 import run_century_stage1_pretraining


class _TinyDummyBackbone(nn.Module):
    def __init__(self, phys_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(phys_dim, 16)
        self.head = nn.Linear(16, 6)

    def forward(
        self, batch: dict[str, torch.Tensor], state: object = None
    ) -> dict[str, torch.Tensor]:
        assert bool(batch["modality_mask"][:, 0].all())
        assert not bool(batch["modality_mask"][:, 1].any())  # fundamentals honestly False
        assert not bool(batch["modality_mask"][:, 3].any())  # news honestly False
        assert "high_snr_context" in batch and "context" in batch
        h = torch.tanh(self.proj(batch["physics_v4"]))
        return {"alpha": self.head(h), "state": {"last_h": h}}


def test_century_pretraining_updates_weights_and_rejects_post2000_leak(tmp_path: Path) -> None:
    pt_ok = tmp_path / "century_ok.pt"
    sessions = [
        {"date": f"1929-10-{10 + i:02d}", "x": torch.randn(24, 19), "y": torch.randn(24) * 0.02}
        for i in range(10)
    ]
    torch.save({"market": "US", "cut_date": "2000-01-01", "sessions": sessions}, pt_ok)

    model = _TinyDummyBackbone(phys_dim=32)
    w_before = model.proj.weight.detach().clone()
    stats = run_century_stage1_pretraining(
        model,
        century_pt_path=pt_ok,
        market="US",
        dims={"physics_dim": 32},
        dev=torch.device("cpu"),
        forward_fn=lambda m, b, st: m(b, st),
        epochs=1,
        grad_accum_steps=4,
    )
    assert stats["century_steps"] == 10
    assert stats["century_opt_updates"] == 3  # 4 + 4 + 2 remainder flushed
    assert stats["century_max_date"] < "2000-01-01"
    assert float((model.proj.weight.detach() - w_before).abs().max()) > 0.0

    # Fail-closed leakage guard: a single 2000-01-03 session MUST raise ValueError!
    pt_leak = tmp_path / "century_leak.pt"
    sessions_leak = sessions + [
        {"date": "2000-01-03", "x": torch.randn(24, 19), "y": torch.randn(24)}
    ]
    torch.save({"market": "US", "cut_date": "2000-01-01", "sessions": sessions_leak}, pt_leak)
    with pytest.raises(ValueError, match="Century era leak"):
        run_century_stage1_pretraining(
            model,
            century_pt_path=pt_leak,
            market="US",
            dims={"physics_dim": 32},
            dev=torch.device("cpu"),
            forward_fn=lambda m, b, st: m(b, st),
        )

    # FM-8 market isolation guard: passing US century file for CN MUST raise ValueError!
    with pytest.raises(ValueError, match="FM-8 market mismatch"):
        run_century_stage1_pretraining(
            model,
            century_pt_path=pt_ok,
            market="CN",
            dims={"physics_dim": 32},
            dev=torch.device("cpu"),
            forward_fn=lambda m, b, st: m(b, st),
        )
