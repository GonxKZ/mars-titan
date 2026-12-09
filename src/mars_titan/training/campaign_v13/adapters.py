"""Trainer adapters: turn a claimed job into a trained model, its artefacts and a receipt.

Heavy trainer modules are imported only inside the adapter that needs them, so the plumbing
(queue, budget, telemetry, dry run) works on a machine without the training stack loaded.
"""

from __future__ import annotations

import importlib
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mars_titan.training.campaign_v13.jobs import (
    KIND_CALLABLE,
    KIND_COMMAND,
    KIND_FAMILY,
    KIND_SYNTHETIC,
    KIND_V12_5,
    KIND_V12_5_LADDER,
    KIND_V12_6,
    KIND_V12_7,
)
from mars_titan.training.campaign_v13.oom_guard import free_gpu_memory, run_with_oom_guard
from mars_titan.training.campaign_v13.receipts import file_record
from mars_titan.training.campaign_v13.worker import JobOutcome, market_rows

if TYPE_CHECKING:
    from mars_titan.training.campaign_v13.worker import JobContext


def run_job(ctx: JobContext) -> JobOutcome:
    """Dispatch a claimed job to its trainer adapter (every job is synthetic in a dry run)."""
    kind = ctx.job.kind
    if ctx.cfg.dry_run or kind == KIND_SYNTHETIC:
        return run_synthetic_job(ctx)
    if kind == KIND_FAMILY:
        from mars_titan.training.campaign_v13.family import run_family_job

        return run_family_job(ctx)
    if kind in (KIND_V12_5, KIND_V12_5_LADDER, KIND_V12_6, KIND_V12_7):
        from mars_titan.training.campaign_v13 import v12

        return {
            KIND_V12_5: v12.run_v12_5_job,
            KIND_V12_5_LADDER: v12.run_v12_5_ladder_job,
            KIND_V12_6: v12.run_v12_6_job,
            KIND_V12_7: v12.run_v12_7_job,
        }[kind](ctx)
    if kind == KIND_CALLABLE:
        return run_callable_job(ctx)
    if kind == KIND_COMMAND:
        return run_command_job(ctx)
    raise ValueError(f"no adapter for job kind {kind!r}")


def resolve_entry(entry: str) -> Callable[..., Any]:
    """Import "package.module:function"."""
    module_name, _, attr = str(entry).partition(":")
    if not module_name or not attr:
        raise ValueError(f"entry must look like 'package.module:function', got {entry!r}")
    return getattr(importlib.import_module(module_name), attr)


def run_callable_job(ctx: JobContext) -> JobOutcome:
    """Run a trainer named in the queue file: entry(ctx, **kwargs) -> JobOutcome or receipt dict.

    This is how a node file assigns rivals or any other trainer without touching the launcher.
    The callable gets the same context as the built-in adapters (budget, telemetry, paths).
    """
    params = ctx.job.params
    fn = resolve_entry(str(params.get("entry", "")))
    result = fn(ctx, **dict(params.get("kwargs") or {}))
    if isinstance(result, JobOutcome):
        return result
    if isinstance(result, dict):
        return JobOutcome("done", receipt=dict(result), stop_reason=result.get("stop_reason"))
    raise TypeError(f"{params.get('entry')} must return a JobOutcome or a dict")


def run_command_job(ctx: JobContext) -> JobOutcome:
    """Run an external trainer as a subprocess (how a queue file assigns rivals to a node).

    params.argv is the command; these placeholders are filled in: {python} {market} {arm}
    {dataset_arm} {data_root} {out_dir} {seed} {max_hours} {device} {hardware} {job_id}.
    Exit code 0 is a finished job, a code in params.paused_exit_codes (default [3]) is a paused
    job that the same command resumes, anything else is a failure. The command gets the time
    left in the relay (and in the job cap) as {max_hours} and a SIGTERM shortly before the limit.
    """
    import subprocess
    import sys

    from mars_titan.training.campaign_v13.receipts import REPO_ROOT
    from mars_titan.training.campaign_v13.worker import JobPaused

    job, params = ctx.job, ctx.job.params
    template = [str(part) for part in params.get("argv") or []]
    if not template:
        raise ValueError(f"job {job.job_id}: a command job needs params.argv")
    reason = ctx.stop_reason(next_unit_s=float(params.get("min_seconds", 300.0)))
    if reason is not None and reason != "job_soft_cap":
        raise JobPaused(reason)
    left_s = max(60.0, ctx.budget.remaining_s() - ctx.budget.stop_margin_s)
    if ctx.budget.max_job_hours is not None:
        cap_left = float(ctx.budget.max_job_hours) * 3600.0 - ctx.job_elapsed_s()
        left_s = max(60.0, min(left_s, cap_left))
    out_dir = ctx.paths.node_dir / "external" / job.job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    values = dict(
        python=sys.executable,
        market=job.market,
        arm=job.arm,
        dataset_arm=str(ctx.knob("arm_datasets").get(job.arm, job.arm)),
        data_root=str(ctx.cfg.data_root),
        out_dir=str(out_dir),
        seed=str(job.seed),
        max_hours=f"{left_s / 3600.0:.3f}",
        device="cuda" if ctx.device.type == "cuda" else "cpu",
        hardware=ctx.cfg.hardware,
        job_id=job.job_id,
    )
    argv = [part.format(**values) for part in template]
    ctx.paths.logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = ctx.paths.logs_dir / f"{job.job_id}.log"
    paused_codes = {int(code) for code in params.get("paused_exit_codes", [3])}
    env = dict(os.environ)
    extra = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]
    current = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(extra + [p for p in current if p not in extra])
    ctx.event("command_start", argv=argv, log=str(log_path), max_hours=values["max_hours"])
    with ctx.phase("train"), open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            argv, stdout=log, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT), env=env
        )
        deadline = time.monotonic() + left_s + float(params.get("grace_seconds", 600.0))
        asked = False
        try:
            while proc.poll() is None:
                time.sleep(float(params.get("poll_seconds", 5.0)))
                due = time.monotonic() >= deadline
                if not asked and (due or ctx.budget.stop_reason() is not None):
                    proc.terminate()  # the trainer saves its state and exits as paused
                    asked = True
                    deadline = time.monotonic() + float(params.get("grace_seconds", 600.0))
                elif asked and due:
                    proc.kill()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30.0)
    code = int(proc.returncode)
    receipt: dict[str, Any] = dict(
        trainer="external command",
        argv=argv,
        exit_code=code,
        log=str(log_path),
        external_out_dir=str(out_dir),
        data_fingerprint=dict(source="external_command", market=job.market, arm=job.arm),
    )
    if code == 0:
        return JobOutcome("done", receipt=receipt, stop_reason="command_exit_0")
    if code in paused_codes or (asked and code < 0):
        why = ctx.budget.stop_reason() or "command_paused"
        return JobOutcome("paused", receipt=receipt, state=dict(exit_code=code), stop_reason=why)
    raise RuntimeError(f"command exited with code {code}; see {log_path}")


def run_synthetic_job(ctx: JobContext) -> JobOutcome:
    """A tiny real training loop with the full job lifecycle (dry runs and plumbing tests).

    It takes real optimizer steps on a small random regression, saves a checkpoint per epoch,
    resumes from it, honours budget pauses and simulated out-of-memory errors, and writes
    prediction files, so every part of the launcher is exercised without data or a GPU.
    """
    import numpy as np
    import torch
    from torch import nn

    job, params = ctx.job, ctx.job.params
    epochs = int(params.get("epochs", 3))
    steps_per_epoch = int(params.get("steps_per_epoch", 4))
    sessions = int(params.get("sessions", 8))
    sim_epoch_s = float(params.get("sim_epoch_s", 0.0))
    sizes = [int(s) for s in params.get("sizes", [32, 16])]
    oom_above = params.get("oom_above")
    fail = params.get("fail")
    ckpt_dir = ctx.paths.checkpoints_dir / job.job_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last_checkpoint.pt"
    best_path = ckpt_dir / "best_model.pt"
    advance = getattr(ctx.clock, "advance", None)

    def train(size: int, grad_ckpt: bool) -> dict[str, Any]:
        if fail == "oom" or (oom_above is not None and size > int(oom_above)):
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (synthetic)")
        if fail == "error":
            raise RuntimeError("synthetic failure requested by the job parameters")
        torch.manual_seed(job.seed)
        model = nn.Sequential(nn.Linear(8, size), nn.Tanh(), nn.Linear(size, 1))
        opt = torch.optim.SGD(model.parameters(), lr=0.05)
        start, best_val, best_epoch = 0, -math.inf, 0
        if last_path.is_file():
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
            if int(saved["size"]) == size:
                model.load_state_dict(saved["model"])
                opt.load_state_dict(saved["optimizer"])
                start = int(saved["epoch"])
                best_val, best_epoch = float(saved["best_val"]), int(saved["best_epoch"])
        ctx.steps.attach_model(model)
        with ctx.phase("pretrain"):
            pass  # the synthetic job has no self-supervised stage
        reason: str | None = None
        epoch = start
        epoch_s = sim_epoch_s or ctx.epoch_prior()
        gen = torch.Generator().manual_seed(job.seed + 17)
        with ctx.phase("train"):
            for epoch_next in range(start + 1, epochs + 1):
                reason = ctx.stop_reason(next_unit_s=epoch_s)
                if reason is not None:
                    break
                t0 = float(ctx.clock())
                loss = torch.zeros(())
                for _ in range(steps_per_epoch):
                    x = torch.randn(sessions, 8, generator=gen)
                    y = x[:, :1] * 0.5 - x[:, 1:2] * 0.25
                    opt.zero_grad(set_to_none=True)
                    loss = (model(x) - y).square().mean()
                    ctx.steps.observe_loss(loss, {"mse": loss})
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                if advance is not None and sim_epoch_s > 0.0:
                    advance(sim_epoch_s)
                epoch = epoch_next
                val_score = 0.02 * (1.0 - 0.5**epoch)
                if val_score > best_val:
                    best_val, best_epoch = val_score, epoch
                    torch.save(model.state_dict(), best_path)
                tmp = last_path.with_suffix(".pt.tmp")
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=opt.state_dict(),
                        epoch=epoch,
                        size=size,
                        best_val=best_val,
                        best_epoch=best_epoch,
                    ),
                    tmp,
                )
                os.replace(tmp, last_path)
                measured = float(ctx.clock()) - t0
                epoch_s = sim_epoch_s or measured
                ctx.note_epoch_seconds(epoch_s)
                ctx.epoch_record(
                    epoch=epoch,
                    val_score=val_score,
                    train_loss=float(loss.detach()),
                    epoch_seconds=epoch_s,
                    candidate=str(size),
                )
        total = sum(p.numel() for p in model.parameters())
        return dict(
            size=size,
            grad_ckpt=grad_ckpt,
            start=start,
            epoch=epoch,
            reason=reason,
            best_val=best_val,
            best_epoch=best_epoch,
            params=total,
        )

    # Same preflight as a real job: every custom kernel is exercised on this device.
    on_gpu = ctx.device.type == "cuda"
    full_n = market_rows(ctx.cfg.data_root, job.market)  # a full cross-section, as real jobs
    ctx.kernels.gate(
        n=int(params.get("gate_n", full_n if on_gpu else 256)),
        d=int(params.get("gate_d", 512 if on_gpu else 64)),
        bench_iters=int(ctx.knob("kernel_bench_iters")),
    )
    guard = run_with_oom_guard(train, sizes=sizes, cleanup=free_gpu_memory, on_event=ctx.oom_event)
    out = guard.result
    common: dict[str, Any] = dict(
        size=str(out["size"]),
        gradient_checkpointing=bool(guard.grad_ckpt),
        epochs_run=int(out["epoch"]),
        resumed_from_epoch=int(out["start"]),
        best_val_epoch=int(out["best_epoch"]),
        best_val_score=out["best_val"] if math.isfinite(out["best_val"]) else None,
        params_millions=dict(
            total=out["params"] / 1e6, trainable=out["params"] / 1e6, active=out["params"] / 1e6
        ),
        train_sessions_seen=(int(out["epoch"]) - int(out["start"])) * steps_per_epoch * sessions,
        data_fingerprint=dict(source="synthetic", sha256=None, market=job.market, arm=job.arm),
    )
    reason = out["reason"]
    if reason is not None and reason != "job_soft_cap":
        state = dict(epochs_run=int(out["epoch"]))
        if last_path.is_file():
            state["checkpoint"] = str(last_path)
        receipt = dict(common, checkpoint=file_record(last_path))
        return JobOutcome("paused", receipt=receipt, state=state, stop_reason=reason)

    with ctx.phase("posttrain"):
        npz_dir = ctx.paths.npz_dir / job.market
        npz_dir.mkdir(parents=True, exist_ok=True)
        pre = npz_dir / f"{job.job_id}.npz"
        post = npz_dir / f"{job.job_id}__posttrain_aligned.npz"
        rng = np.random.default_rng(job.seed)
        pred = rng.normal(size=16).astype(np.float32)
        np.savez(pre, ev_pred=pred, ev_y=pred * 0.5)
        np.savez(post, ev_pred=pred * 0.9, ev_y=pred * 0.5)
    score = float(out["best_val"]) if math.isfinite(out["best_val"]) else 0.0
    receipt = dict(
        common,
        stop_reason_trainer="synthetic_epochs_completed" if reason is None else reason,
        converged=reason is None,
        checkpoint=file_record(best_path if best_path.is_file() else last_path),
        npz=dict(pre=file_record(pre), post=file_record(post)),
        metrics_pre=dict(oos_rank_ic=round(score, 6)),
        metrics_post=dict(oos_rank_ic=round(score * 0.9, 6)),
        synthetic_generated_at=time.time(),
    )
    state = dict(epochs_run=int(out["epoch"]), checkpoint=str(Path(receipt["checkpoint"]["path"])))
    stop = "synthetic_epochs_completed" if reason is None else reason
    return JobOutcome("done", receipt=receipt, state=state, stop_reason=stop)
