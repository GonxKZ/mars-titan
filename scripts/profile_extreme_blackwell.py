"""CLI runner for 3-mode Extreme Per-Function Profiler & Static Sync Auditor.

Supports:
  1. Static AST hidden-sync auditing across arbitrary Python files/directories.
  2. End-to-end synthetic multi-subsystem profiling (`data_fe` -> `ssl` -> `sft` ->
     `model_f1_f5` -> `calibration` -> `rl` -> `cpp20_sim` -> `checkpoint` -> `reporting`)
     on CPU (`CUDA_VISIBLE_DEVICES=""`) or NVIDIA Blackwell (`RTX 5050` / `RTX PRO 6000` `sm_120`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from mars_titan.profiling.extreme_function_profiler import (
    ExtremeFunctionProfiler,
    ExtremeProfilerConfig,
    ProfilerMode,
    attach_module_function_profilers,
    scan_paths_for_hidden_syncs,
)


class _SyntheticMiniBackbone(nn.Module):
    """Tiny FP32 multi-block module exercising forward/backward submodule profiling."""

    def __init__(self, d_in: int = 16, d_hid: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(d_in, d_hid), nn.SiLU(), nn.Linear(d_hid, d_hid))
        self.alpha_head = nn.Linear(d_hid, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.alpha_head(h).squeeze(-1)


def _run_synthetic_e2e_pipeline(
    profiler: ExtremeFunctionProfiler,
    *,
    device: torch.device,
    steps: int = 4,
    n_assets: int = 32,
) -> dict[str, Any]:
    """Run a clean strict-FP32 synthetic multi-subsystem workload across all 9 subsystems."""
    torch.manual_seed(314159)
    model = _SyntheticMiniBackbone(d_in=16, d_hid=32).to(device=device, dtype=torch.float32)
    lr = 1e-3
    handles = attach_module_function_profilers(
        model, profiler, subsystem="model_f1_f5", prefix="backbone."
    )

    def _fe_step(raw_x: torch.Tensor, *, epoch_day: int) -> torch.Tensor:
        _ = epoch_day
        mu = raw_x.mean(dim=0, keepdim=True)
        sd = raw_x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        return (raw_x - mu) / sd

    def _loss_step(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((pred - y) ** 2).mean()

    fe_step = profiler.decorate(_fe_step, subsystem="data_fe", name="data_fe.csz")
    sft_loss = profiler.decorate(_loss_step, subsystem="sft", name="sft.cardinal_mse")

    try:
        for step_idx in range(steps):
            day = 17000 + step_idx  # Strictly Mode A (< 19723)
            raw = torch.randn((n_assets, 16), device=device, dtype=torch.float32)
            y = torch.randn((n_assets,), device=device, dtype=torch.float32) * 0.02

            x = fe_step(raw, epoch_day=day)

            with profiler.span("ssl.forward_vol_liq", subsystem="ssl"):
                _ = (x[:, :2] ** 2).mean()

            model.zero_grad(set_to_none=True)
            pred = model(x)
            loss = sft_loss(pred, y)
            with profiler.span("sft.backward_and_step", subsystem="sft"):
                loss.backward()
                with torch.no_grad():
                    for p in model.parameters():
                        if p.grad is not None:
                            p.add_(p.grad, alpha=-lr)

            with profiler.span("calibration.gls_scale", subsystem="calibration"):
                _ = (pred.detach() * y).sum() / (pred.detach().square().sum() + 1e-8)

            with profiler.span("rl.proximal_band", subsystem="rl"):
                w = torch.softmax(pred.detach(), dim=0)
                _ = w.abs().sum()

            w_np = np.full((n_assets,), 1.0 / float(n_assets), dtype=np.float64)
            r_np = np.full((n_assets,), 0.001, dtype=np.float64)
            with profiler.span("cpp20_sim.step_bar", subsystem="cpp20_sim"):
                _ = float(np.dot(w_np, r_np))

            with profiler.span("checkpoint.snapshot_state", subsystem="checkpoint"):
                _ = {k: v.shape for k, v in model.state_dict().items()}
    finally:
        for h in handles:
            h.remove()

    with profiler.span("reporting.build_summary", subsystem="reporting"):
        return profiler.build_report()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Extreme Per-Function Profiler & Inconsistency Watchdog"
    )
    p.add_argument("--mode", choices=("off", "lightweight", "extreme"), default="extreme")
    p.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    p.add_argument("--output-dir", type=Path, default=Path("/tmp/mars_titan_extreme_profile"))
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--synthetic-e2e-bench", action="store_true")
    p.add_argument("--static-sync-scan", type=Path, nargs="*", default=[])
    p.add_argument("--flag-cpu-sync-ops", action="store_true")
    p.add_argument("--fail-on-inconsistency", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    mode: ProfilerMode = args.mode
    if args.device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")

    summary_path = args.output_dir / "extreme_profile_summary.json"
    jsonl_path = args.output_dir / "extreme_profile_events.jsonl" if mode != "off" else None
    cfg = ExtremeProfilerConfig(
        mode=mode,
        jsonl_path=jsonl_path,
        flag_cpu_sync_ops_as_cuda_risk=bool(args.flag_cpu_sync_ops),
    )

    static_findings = []
    if args.static_sync_scan:
        static_findings = [
            {
                "file": f.file,
                "line": f.line,
                "function": f.function,
                "op": f.op,
                "snippet": f.snippet,
            }
            for f in scan_paths_for_hidden_syncs(args.static_sync_scan)
        ]

    with ExtremeFunctionProfiler(cfg) as profiler:
        if args.synthetic_e2e_bench:
            _run_synthetic_e2e_pipeline(profiler, device=dev, steps=max(1, int(args.steps)))
        report = profiler.write_summary_json(summary_path)

    if static_findings:
        report["static_sync_findings"] = static_findings
        summary_path.write_text(
            json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "mode": report["profiler_mode"],
                "summary_json": str(summary_path),
                "jsonl_path": str(jsonl_path) if jsonl_path else None,
                "totals": report["totals"],
                "static_sync_findings_count": len(static_findings),
            },
            allow_nan=False,
        )
    )

    if args.fail_on_inconsistency and (
        report["totals"]["total_anomalies"] > 0
        or report["totals"]["total_sync_events"] > 0
        or len(static_findings) > 0
    ):
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
