"""Single launcher of the V13 campaign, the same for the DGX GB10 and the Colab RTX PRO 6000.

  python scripts/run_family_campaign_v13_fp32.py --node f3 --hardware rtx_pro_6000 \\
      --data-root <dir> --out-root <dir> --campaign-id <id> --relay-hours 22.5

The launcher plans the node queue, starts W worker processes that claim jobs atomically, writes
status.json every minute, keeps the CCU ledger and makes sure no worker outlives it. Relaunching
with the same arguments skips finished jobs and resumes interrupted ones from their checkpoint.

Before the workers start it measures the custom kernels once, alone on the GPU, and keeps the
table in <node>/kernels/decision.json; every worker and every later relay applies that table as
it is (--remeasure-kernels measures it again). --ablate-blocks CHAMPION adds, for each feature
block, a job that trains the champion with the columns of that block set to zero.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import inspect
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from mars_titan.training.campaign_v13.budget import CcuLedger, RelayBudget
from mars_titan.training.campaign_v13.jobs import (
    ABLATION_TIER,
    ALL_ARMS,
    ALL_MARKETS,
    ARM_CONTINUOUS,
    ARMS,
    DEFAULT_EXTRA_SEEDS,
    DEFAULT_SEED,
    KIND_FAMILY,
    KIND_SYNTHETIC,
    KIND_V12_5,
    KIND_V12_5_LADDER,
    KIND_V12_6,
    KIND_V12_7,
    NODES,
    TIER_NAMES,
    V12_5_SIZE_CONFIGS,
    JobSpec,
    block_ablation_queue,
    build_node_queue,
    filter_only,
    find_model_entry,
    lr_policy_ab_queue,
    merge_node_queues,
    parse_extra_nodes,
    queue_file_models,
)
from mars_titan.training.campaign_v13.kernel_gate import (
    decision_summary,
    format_decision,
    format_table,
)
from mars_titan.training.campaign_v13.queue import (
    FINAL_STATUSES,
    JobQueue,
    read_json,
    write_json_atomic,
)
from mars_titan.training.campaign_v13.receipts import REPO_ROOT, read_jsonl
from mars_titan.training.campaign_v13.worker import (
    DEFAULT_KNOBS,
    HARDWARE_CHOICES,
    SEALED_NAME,
    STORE_KINDS,
    CampaignPaths,
    WorkerConfig,
    ensure_kernel_decision,
    market_shape_stats,
    missing_store_parts,
    run_worker,
    verified_blocks,
)

DEFAULT_CCU_RATE: dict[str, float] = {
    "rtx_pro_6000": 13.08,
    "dgx_gb10": 0.0,
    "h100_80gb": 18.05,
}
DEFAULT_WORKERS: dict[str, int] = {"rtx_pro_6000": 2, "dgx_gb10": 1, "h100_80gb": 2}
WORKER_FLAG = "--worker-config"
KERNEL_FLAG = "--kernel-decision-request"
# Widths the size calibrator can recommend (full_dataset_autosize_hpo_fp32.DEFAULT_WIDTH_LADDER;
# the preflight checks that both stay equal). The kernel table is measured for each of them.
CALIBRATOR_WIDTHS: tuple[int, ...] = (256, 384, 512, 640, 768, 1024, 1280, 1536)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_family_campaign_v13_fp32.py",
        description="V13 family campaign launcher (strict FP32) for DGX GB10 and Colab G4 nodes.",
    )
    p.add_argument("--node", required=True, choices=NODES)
    p.add_argument("--hardware", required=True, choices=HARDWARE_CHOICES)
    p.add_argument("--data-root", required=True, help="folder that holds store/{US,CN}/...")
    p.add_argument("--out-root", required=True)
    p.add_argument("--campaign-id", required=True)
    p.add_argument("--relay-hours", required=True, type=float, help="session limit in hours")
    p.add_argument("--workers", type=int, default=None, help="processes per GPU (DGX default 1)")
    p.add_argument("--ccu-rate", type=float, default=None, help="CCU per hour of this GPU")
    p.add_argument("--ccu-budget", type=float, default=None, help="stop before spending this")
    p.add_argument("--dry-run", action="store_true", help="plan, preflight, synthetic jobs")
    p.add_argument("--only", default=None, help="job id substring or glob")
    p.add_argument("--skip", default=None, help="job ids to leave out: substrings or globs, a,b")
    p.add_argument(
        "--ladder-sizes",
        default=None,
        help="rungs of the V12.5 size ladder to train, e.g. S_17M,M_135M,L_1_1B,XL_4B",
    )
    p.add_argument("--max-job-hours", type=float, default=None, help="soft cap per job")
    p.add_argument("--queue-file", default=None, help="JSON queue (required for --node dgx)")
    p.add_argument(
        "--extra-nodes",
        default=None,
        help="other nodes hosted on this GPU, e.g. f2,f4: one queue, tiers kept, nodes alternate",
    )
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--extra-seeds", default=",".join(str(s) for s in DEFAULT_EXTRA_SEEDS))
    p.add_argument("--stop-margin-min", type=float, default=10.0)
    p.add_argument("--status-interval", type=float, default=60.0, help="seconds")
    p.add_argument("--gpu-mem-fraction", type=float, default=None, help="per worker process")
    p.add_argument("--telemetry-every", type=int, default=50, help="optimizer steps per sample")
    p.add_argument("--host-interval", type=float, default=20.0, help="seconds")
    p.add_argument("--retry-failed", action="store_true", help="reopen failed jobs")
    p.add_argument("--max-respawns", type=int, default=3, help="per worker slot")
    p.add_argument("--dry-run-jobs", type=int, default=8, help="synthetic jobs to execute")
    p.add_argument("--allow-cpu", action="store_true", help="run real jobs without a GPU")
    p.add_argument("--blocks", default=None, help="feature blocks: verificados|ninguno|a,b,c")
    p.add_argument(
        "--allow-kernel-fallback",
        action="store_true",
        help="continue when a custom kernel that should be active falls back to PyTorch",
    )
    p.add_argument(
        "--lr-policy",
        choices=("spec", "dgx10h"),
        default=None,
        help="spec (default): muP once; dgx10h: reproduce the earlier double scaling",
    )
    p.add_argument(
        "--lr-ab",
        default=None,
        metavar="CHAMPION",
        help="replace the queue by a controlled A/B of the two LR policies on this champion",
    )
    p.add_argument("--lr-ab-epochs", type=int, default=3, help="equal stretch of both arms")
    p.add_argument("--lr-ab-width", type=int, default=None, help="width of both arms")
    p.add_argument("--lr-ab-market", choices=ALL_MARKETS, default="CN")
    p.add_argument("--no-ladder", action="store_true", help="train only the recommended size")
    p.add_argument("--ladder-candidates", type=int, default=None)
    p.add_argument("--ladder-stretch-epochs", type=int, default=None)
    p.add_argument("--ladder-max-stretch-hours", type=float, default=None)
    p.add_argument("--max-width", type=int, default=None)
    p.add_argument("--min-epochs", type=int, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--max-epochs-safety", type=int, default=None)
    p.add_argument("--jepa-max-epochs", type=int, default=None)
    p.add_argument("--allow-short-history", action="store_true")
    p.add_argument(
        "--arm-dataset",
        action="append",
        default=[],
        metavar="ARM=NAME",
        help=f"loader name of an arm ({'|'.join(ALL_ARMS)})",
    )
    p.add_argument("--kernel-policy", choices=("measured", "always"), default=None)
    p.add_argument(
        "--remeasure-kernels",
        action="store_true",
        help="measure the kernel table again instead of reusing <node>/kernels/decision.json",
    )
    p.add_argument(
        "--ablate-blocks",
        action="append",
        default=[],
        metavar="CHAMPION",
        help="add one job per feature block: CHAMPION trained with that block zeroed",
    )
    p.add_argument("--ablate-list", default=None, help="blocks to ablate (default: --blocks)")
    p.add_argument("--ablate-market", choices=ALL_MARKETS, default="CN")
    p.add_argument("--ablate-arm", choices=ALL_ARMS, default=ARMS[0])
    p.add_argument("--ablate-tier", type=int, default=ABLATION_TIER, help="priority tier (0-4)")
    p.add_argument(
        "--ablate-only", action="store_true", help="queue only the baseline and its ablations"
    )
    p.add_argument(
        "--knob",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="set any knob of worker.DEFAULT_KNOBS, e.g. --knob gpu_preload_max_fraction=0",
    )
    return p.parse_args(argv)


def resolve_workers(ns: argparse.Namespace) -> int:
    if ns.workers is not None:
        return max(1, int(ns.workers))
    return DEFAULT_WORKERS[ns.hardware]


def build_knobs(ns: argparse.Namespace, stored: dict[str, Any] | None) -> dict[str, Any]:
    """Stored campaign knobs first (stable across relays), explicit flags on top."""
    knobs: dict[str, Any] = dict(stored or {})
    explicit = dict(
        lr_policy=ns.lr_policy,
        ladder_candidates=ns.ladder_candidates,
        ladder_stretch_epochs=ns.ladder_stretch_epochs,
        ladder_max_stretch_hours=ns.ladder_max_stretch_hours,
        max_width=ns.max_width,
        min_epochs=ns.min_epochs,
        patience=ns.patience,
        max_epochs_safety=ns.max_epochs_safety,
        jepa_max_epochs=ns.jepa_max_epochs,
        blocks=ns.blocks,
    )
    knobs.update({k: v for k, v in explicit.items() if v is not None})
    if ns.no_ladder:
        knobs["ladder"] = False
    if ns.allow_short_history:
        knobs["allow_short_history"] = True
    if ns.allow_kernel_fallback:
        knobs["allow_kernel_fallback"] = True
    if ns.arm_dataset:
        arms = dict(knobs.get("arm_datasets") or DEFAULT_KNOBS["arm_datasets"])
        for item in ns.arm_dataset:
            arm, _, name = str(item).partition("=")
            if arm not in ALL_ARMS or not name:
                raise ValueError(
                    f"--arm-dataset expects ARM=NAME with ARM in {ALL_ARMS}, got {item!r}"
                )
            arms[arm] = name
        knobs["arm_datasets"] = arms
    if ns.kernel_policy:
        knobs["kernel_policy"] = ns.kernel_policy
    for item in ns.knob:
        name, _, raw = str(item).partition("=")
        if name not in DEFAULT_KNOBS:
            raise ValueError(f"--knob {name!r} is not a campaign knob: {sorted(DEFAULT_KNOBS)}")
        try:
            knobs[name] = json.loads(raw)
        except json.JSONDecodeError:
            knobs[name] = raw
    return knobs


def _config_from_args(
    ns: argparse.Namespace, *, session_id: str, session_start: float, knobs: dict[str, Any]
) -> WorkerConfig:
    rate = DEFAULT_CCU_RATE[ns.hardware] if ns.ccu_rate is None else float(ns.ccu_rate)
    return WorkerConfig(
        node=ns.node,
        hardware=ns.hardware,
        data_root=str(ns.data_root),
        out_root=str(ns.out_root),
        campaign_id=str(ns.campaign_id),
        session_id=session_id,
        session_start=session_start,
        relay_hours=float(ns.relay_hours),
        workers=resolve_workers(ns),
        max_job_hours=ns.max_job_hours,
        ccu_rate=rate,
        ccu_budget=ns.ccu_budget,
        stop_margin_s=float(ns.stop_margin_min) * 60.0,
        only=ns.only,
        dry_run=bool(ns.dry_run),
        gpu_mem_fraction=ns.gpu_mem_fraction,
        telemetry_every=int(ns.telemetry_every),
        host_interval_s=float(ns.host_interval),
        knobs=knobs,
    )


def plan_jobs(ns: argparse.Namespace) -> list[JobSpec]:
    if ns.lr_ab:
        return lr_policy_ab_queue(
            ns.node,
            str(ns.lr_ab),
            market=str(ns.lr_ab_market),
            seed=int(ns.seed),
            epochs=int(ns.lr_ab_epochs),
            hidden_dim=ns.lr_ab_width,
        )
    if ns.ablate_only and not ns.ablate_blocks:
        raise ValueError("--ablate-only needs at least one --ablate-blocks CHAMPION")
    extra = tuple(int(s) for s in str(ns.extra_seeds).split(",") if s.strip())
    queue_file = Path(ns.queue_file) if ns.queue_file else None
    jobs: list[JobSpec] = []
    if not ns.ablate_only:
        jobs = build_node_queue(
            ns.node, seed=int(ns.seed), extra_seeds=extra, queue_file=queue_file
        )
        hosted = parse_extra_nodes(getattr(ns, "extra_nodes", None), ns.node)
        if hosted:
            jobs = merge_node_queues(
                [jobs, *(build_node_queue(n, seed=int(ns.seed), extra_seeds=extra) for n in hosted)]
            )
    if ns.ablate_blocks:
        jobs = _with_block_ablations(ns, jobs, queue_file)
    jobs = limit_ladder_sizes(jobs, getattr(ns, "ladder_sizes", None))
    return drop_skipped(jobs, getattr(ns, "skip", None))


def limit_ladder_sizes(jobs: list[JobSpec], sizes: str | None) -> list[JobSpec]:
    """Keep only the listed rungs of the V12.5 size ladder (--ladder-sizes), in ladder order.

    Measured on the 96 GB RTX PRO 6000 (2026-11-30): 17 M to 4 B fit, 7.27 B does not at strict
    FP32, so a campaign can leave that rung out instead of probing it again.
    """
    wanted = [part.strip() for part in str(sizes or "").split(",") if part.strip()]
    if not wanted:
        return jobs
    unknown = [name for name in wanted if name not in V12_5_SIZE_CONFIGS]
    if unknown or len(set(wanted)) != len(wanted):
        raise ValueError(
            f"--ladder-sizes: unknown or repeated size(s) {unknown or wanted}; "
            f"valid: {list(V12_5_SIZE_CONFIGS)}"
        )
    limited: list[JobSpec] = []
    for job in jobs:
        if job.kind == KIND_V12_5_LADDER:
            kept = [name for name in job.params.get("sizes", []) if name in wanted]
            if not kept:
                raise ValueError(f"--ladder-sizes leaves no size for {job.job_id!r}")
            job = replace(job, params={**job.params, "sizes": kept})
        limited.append(job)
    return limited


def drop_skipped(jobs: list[JobSpec], skip: str | None) -> list[JobSpec]:
    """Leave out the jobs that match --skip (comma separated substrings or globs).

    Used when another session owns those jobs (the size ladder on its own GPU). A job that
    waits for a skipped one would wait for ever, so that is refused.
    """
    patterns = [part.strip() for part in str(skip or "").split(",") if part.strip()]
    if not patterns:
        return jobs
    gone = {job.job_id for pattern in patterns for job in filter_only(jobs, pattern)}
    kept = [job for job in jobs if job.job_id not in gone]
    for job in kept:
        for link in ("after", "size_from"):
            if job.params.get(link) in gone:
                raise ValueError(f"--skip removes {job.params[link]!r}, needed by {job.job_id!r}")
    return kept


def ablation_block_names(ns: argparse.Namespace) -> list[str]:
    """Blocks that --ablate-blocks removes one by one: --ablate-list, else those of --blocks."""
    if ns.ablate_list:
        names = [part.strip() for part in str(ns.ablate_list).split(",") if part.strip()]
    else:
        mode = str(ns.blocks or DEFAULT_KNOBS["blocks"]).strip()
        if mode.lower() in ("ninguno", "none", "off", ""):
            names = []
        elif mode.lower() in ("verificados", "verified", "all", "todos"):
            found = verified_blocks(Path(ns.data_root), str(ns.ablate_market))
            names = [str(block["block"]) for block in found]
        else:
            names = [part.strip() for part in mode.split(",") if part.strip()]
    if not names:
        raise ValueError(
            "no feature block to ablate: name them with --ablate-list a,b or load them with "
            "--blocks a,b (no verified block was found for --blocks verificados)"
        )
    return names


def _with_block_ablations(
    ns: argparse.Namespace, jobs: list[JobSpec], queue_file: Path | None
) -> list[JobSpec]:
    """Add, for every --ablate-blocks champion, its baseline (if missing) and its ablations."""
    models = queue_file_models(queue_file) if queue_file is not None else []
    names = ablation_block_names(ns)
    planned = list(jobs)
    known = {job.job_id for job in planned}
    for champion in ns.ablate_blocks:
        added = block_ablation_queue(
            ns.node,
            str(champion),
            names,
            market=str(ns.ablate_market),
            arm=str(ns.ablate_arm),
            seed=int(ns.seed),
            tier=int(ns.ablate_tier),
            entry=find_model_entry(str(champion), models),
        )
        for job in added:
            if job.job_id not in known:  # the baseline may already be a job of this node
                known.add(job.job_id)
                planned.append(job)
    planned.sort(key=lambda job: job.tier)  # stable: the order inside each tier is kept
    return [JobSpec(**{**job.to_dict(), "order": order}) for order, job in enumerate(planned)]


# ---------------------------------------------------------------------- kernel table
def job_widths(job: JobSpec, knobs: Mapping[str, Any]) -> set[int]:
    """Model widths a job can hand to the kernel gate."""
    params = job.params
    if job.kind == KIND_FAMILY:
        explicit = params.get("candidate_widths") or (
            [params["hidden_dim"]] if params.get("hidden_dim") else None
        )
        widths = {int(w) for w in (explicit or CALIBRATOR_WIDTHS)}
        widths |= {int(w) for w in knobs.get("fallback_widths") or ()}
        cap = knobs.get("max_width")
        if cap:
            widths = {w for w in widths if w <= int(cap)} or {int(cap)}
        return widths
    if job.kind in (KIND_V12_5, KIND_V12_5_LADDER):
        configs = {**V12_5_SIZE_CONFIGS, **dict(params.get("size_configs") or {})}
        names = params.get("sizes") or [params.get("size", "S_17M")]
        return {int(configs[str(name)]["d_model"]) for name in names if str(name) in configs}
    if job.kind == KIND_V12_6:
        return {int((params.get("cfg") or {}).get("d_model", 256))}
    if job.kind == KIND_V12_7:
        return {384}
    return {int(params.get("gate_d", 512))}


def planned_kernel_shapes(
    jobs: Sequence[JobSpec], knobs: Mapping[str, Any], data_root: str, *, dry_run: bool = False
) -> list[tuple[int, int]]:
    """(N, D) pairs gated by planned jobs, dynamically spanning real `(N_med, N_p95, N_max)`."""
    widths: dict[str, set[int]] = {}
    has_continuous: dict[str, bool] = {}
    for job in jobs:
        found = widths.setdefault(job.market, set())
        found |= job_widths(job, knobs)
        if getattr(job, "arm", None) == ARM_CONTINUOUS:
            has_continuous[job.market] = True
        if dry_run:
            found.add(512)  # the synthetic stand-in of a dry run gates at D = 512
    out: list[tuple[int, int]] = []
    for market in sorted(widths):
        stats = market_shape_stats(
            data_root, market, include_century=bool(has_continuous.get(market, False))
        )
        n_max = int(stats["n_max"])
        if int(stats["n_sessions"]) >= 20:
            rep_ns: list[int] = []
            for cand in (int(stats["n_median"]), int(stats["n_p95"]), n_max):
                if cand <= 0:
                    continue
                if not rep_ns or all(
                    abs(cand - prev) / float(max(prev, 1)) >= 0.25 for prev in rep_ns
                ):
                    rep_ns.append(cand)
            if n_max not in rep_ns:
                rep_ns.append(n_max)
        else:
            rep_ns = [n_max]
        for n_val in rep_ns:
            for width in sorted(widths[market]):
                out.append((n_val, width))
    return out


def _cuda_available() -> bool:
    import torch

    return bool(torch.cuda.is_available())


def _kernel_decision_step(
    ns: argparse.Namespace, cfg: WorkerConfig, paths: CampaignPaths, jobs: Sequence[JobSpec]
) -> tuple[bool, str | None]:
    """Measure or reuse the kernel table of the campaign before any worker touches the GPU.

    The measurement runs in a process of its own, so the launcher keeps no GPU memory and a
    crash of a kernel cannot take it down. Returns (ok, path of the table); without a GPU
    there is nothing to decide and the answer is (True, None).
    """
    if not _cuda_available():
        return True, None
    knobs = {**DEFAULT_KNOBS, **cfg.knobs}
    shapes = planned_kernel_shapes(jobs, knobs, cfg.data_root, dry_run=cfg.dry_run)
    if not shapes:
        return True, None  # no job selected for this launch: nothing to gate
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    request = paths.kernels_dir / "decision_request.json"
    write_json_atomic(
        request,
        dict(
            config=cfg.to_dict(),
            shapes=[list(shape) for shape in shapes],
            remeasure=bool(ns.remeasure_kernels),
            parent_pid=os.getpid(),
        ),
    )
    log_path = paths.logs_dir / "kernel-decision.log"
    cmd = [
        sys.executable,
        "-m",
        "mars_titan.training.campaign_v13.launcher",
        KERNEL_FLAG,
        str(request),
    ]
    print(
        f"[V13][KERNELS] kernel table for {len(shapes)} shapes: measuring before the workers "
        f"start, or reusing the stored one (log: {log_path})",
        flush=True,
    )
    code: int | None = None
    with open(log_path, "a", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_worker_env())
        try:
            code = proc.wait(timeout=float(knobs["kernel_decision_timeout_min"]) * 60.0)
        except subprocess.TimeoutExpired:
            code = None
        finally:
            _terminate({0: proc}, grace_s=10.0)
    decision_path = paths.kernels_dir / "decision.json"
    decision = read_json(decision_path, default=None)
    if code == 0 and isinstance(decision, dict) and decision.get("rows"):
        print(
            f"[V13][KERNELS] table {decision_path} (measured {decision.get('measured_utc')}, "
            f"updated {decision.get('updated_utc')})\n"
            + format_decision(decision, policy=str(knobs["kernel_policy"])),
            flush=True,
        )
        return True, str(decision_path)
    why = "timed out" if code is None else f"exited with {code}"
    print(f"[V13][ERROR] the kernel measurement {why}: see {log_path}", file=sys.stderr)
    return False, None


def _kernel_decision_entry(argv: Sequence[str]) -> int:
    """Body of the measuring process: write <node>/kernels/decision.json and leave the GPU."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(KERNEL_FLAG, dest="request", required=True)
    ns = p.parse_args(argv)
    raw = json.loads(Path(ns.request).read_text(encoding="utf-8"))
    cfg = WorkerConfig.from_dict(raw["config"])
    parent = raw.get("parent_pid")
    if parent is not None:

        def leave_with_the_launcher() -> None:
            while os.getppid() == int(parent):
                time.sleep(2.0)
            os._exit(4)  # the launcher is gone: do not stay on the GPU

        threading.Thread(target=leave_with_the_launcher, daemon=True).start()
    shapes = [(int(n), int(d)) for n, d in raw["shapes"]]
    decision = ensure_kernel_decision(cfg, shapes, remeasure=bool(raw.get("remeasure")))
    if decision is None:
        print("[V13][KERNELS] no CUDA device in the measuring process: nothing decided", flush=True)
        return 3
    return 0


# ---------------------------------------------------------------------- preflight
def _check(name: str, fn: Any) -> dict[str, Any]:
    try:
        detail = fn()
        return dict(name=name, ok=True, detail=detail)
    except Exception as exc:  # noqa: BLE001 - a preflight check reports, it never raises
        return dict(name=name, ok=False, detail=f"{type(exc).__name__}: {exc}"[:500])


def _need_params(fn: Any, names: Sequence[str]) -> str:
    params = inspect.signature(fn).parameters
    missing = [n for n in names if n not in params]
    if missing:
        raise TypeError(f"{getattr(fn, '__name__', fn)} lacks parameters {missing}")
    return f"parameters present: {', '.join(names)}"


def preflight_checks(cfg: WorkerConfig) -> list[dict[str, Any]]:
    """Check that every reused piece can be called the way the adapters call it."""
    for folder in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))

    def trial() -> str:
        import train_and_certify_5families_fp32 as s6

        for name in (
            "build_super_champion_model",
            "_run_causal_jepa_pretraining",
            "AdaptiveLearningConvergenceController",
            "_assert_pre2024_and_fm8",
        ):
            if not hasattr(s6, name):
                raise AttributeError(f"train_and_certify_5families_fp32 has no {name}")
        return _need_params(
            s6.run_super_champion_trial,
            (
                "champion_id",
                "regime",
                "splits",
                "bw_profile",
                "hidden_dim",
                "stop_mode",
                "artifact_dir",
                "enable_jepa_pretrain",
                "record_id_prefix",
                "gradient_checkpointing",
                "cuda_memory_fraction",
                "npz_dir",
            ),
        )

    def posttrain() -> str:
        import run_dgx_10h_full_dataset_large_models_fp32 as d10

        _need_params(d10._audit_full_metrics, ("npz_path", "market"))
        _need_params(d10.auto_size_model_and_hparams, ("candidate_dims", "max_probe_vram_gb"))
        return _need_params(
            d10._run_aligned_posttraining_from_parent_npz,
            ("parent_npz", "out_npz", "market", "regime", "champion_id", "record_id"),
        )

    def v12_5() -> str:
        import run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32 as v125

        return _need_params(v125._train_one_v12_5, ("cfg", "splits", "out_dir", "seed", "hooks"))

    def v12_6() -> str:
        import run_v12_6_dualpath_gpu_cn_us_crypto_fp32 as v126

        return _need_params(v126._train_one_dualpath, ("splits", "cfg", "seed", "hooks"))

    def v12_7() -> str:
        import run_v12_7_dfl_sharpe_symplectic_gpu_fp32 as v127

        params = inspect.signature(v127._train_dfl_model).parameters
        _need_params(v127._train_dfl_model, ("arch", "market", "dataset_arm", "out_dir", "device"))
        extras = [n for n in ("splits", "hooks", "seed", "max_epochs") if n in params]
        return f"accepts: {', '.join(extras) or 'none of splits/hooks'}"

    def calibrator() -> str:
        import full_dataset_autosize_hpo_fp32 as az

        ladder = tuple(int(width) for width in az.DEFAULT_WIDTH_LADDER)
        if ladder != CALIBRATOR_WIDTHS:
            raise ValueError(
                f"the calibrator ladder {ladder} differs from the widths the kernel table is "
                f"measured for {CALIBRATOR_WIDTHS}"
            )
        return _need_params(
            az.calibrate_unbiased_full_dataset_scaling,
            ("market", "dataset_version", "champion_id", "hardware_target", "usable_vram_gb"),
        )

    def store() -> str:
        from mars_titan.data import dataset_v13

        _need_params(dataset_v13.load_v13_splits, ("market", "dataset_arm", "data_root"))
        arms = dict(cfg.knob("arm_datasets"))
        valid_arm_names = tuple(dict.fromkeys((*dataset_v13.DATASET_ARMS, "v14_crypto_24x7")))
        unknown = [v for v in arms.values() if v not in valid_arm_names]
        if unknown:
            raise ValueError(f"arm names {unknown} are not in DATASET_ARMS={valid_arm_names}")
        found = []
        for market in ("CN", "US"):
            for part in ("modern", "century"):
                manifest = Path(cfg.data_root) / "store" / market / part / "manifest.json"
                found.append(f"{market}/{part}={'yes' if manifest.is_file() else 'MISSING'}")
        crypto_manifest = Path(cfg.data_root) / "store" / "CRYPTO" / "modern" / "manifest.json"
        if crypto_manifest.is_file():
            found.append("CRYPTO/modern=yes")
        return "store manifests: " + ", ".join(found)

    def blocks() -> str:
        from mars_titan.data import dataset_v13

        if not hasattr(dataset_v13, "build_block_transforms"):
            raise AttributeError("dataset_v13.build_block_transforms is not available yet")
        return "build_block_transforms present"

    def kernels() -> Any:
        from mars_titan.training.campaign_v13.kernel_gate import environment_report

        return environment_report(cfg.hardware)

    return [
        _check("run_super_champion_trial", trial),
        _check("posttraining_helpers", posttrain),
        _check("train_one_v12_5", v12_5),
        _check("train_one_dualpath_v12_6", v12_6),
        _check("train_dfl_model_v12_7", v12_7),
        _check("size_calibrator", calibrator),
        _check("session_store_v13", store),
        _check("block_transforms", blocks),
        _check("custom_kernels", kernels),
    ]


# ---------------------------------------------------------------------- status
def _job_rows(jobs: Sequence[JobSpec], queue: JobQueue | None) -> list[dict[str, Any]]:
    rows = []
    for job in jobs:
        state = queue.state(job.job_id) if queue is not None else {}
        rows.append(
            dict(
                job_id=job.job_id,
                tier=job.tier,
                tier_name=TIER_NAMES[job.tier]
                if 0 <= job.tier < len(TIER_NAMES)
                else str(job.tier),
                kind=job.kind,
                model_id=job.model_id,
                market=job.market,
                arm=job.arm,
                seed=job.seed,
                exclusive=job.exclusive,
                status=state.get("status", "pending"),
                attempts=state.get("attempts", 0),
                epochs_run=state.get("epochs_run"),
                stop_reason=state.get("stop_reason"),
                elapsed_s=state.get("elapsed_s"),
            )
        )
    return rows


def write_status(
    paths: CampaignPaths,
    cfg: WorkerConfig,
    *,
    queue: JobQueue,
    budget: RelayBudget,
    state: str,
    workers: Sequence[dict[str, Any]] = (),
    preflight: Sequence[dict[str, Any]] | None = None,
    started_utc: str | None = None,
) -> dict[str, Any]:
    jobs = filter_only(queue.jobs(), cfg.only)
    rows = _job_rows(jobs, queue)
    counts: dict[str, int] = {}
    by_tier: dict[str, dict[str, int]] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        tier = by_tier.setdefault(row["tier_name"], {})
        tier[row["status"]] = tier.get(row["status"], 0) + 1
    receipts = read_jsonl(paths.receipts_path)
    last = [
        {k: r.get(k) for k in ("job_id", "status", "stop_reason", "epochs_run", "wall_s", "worker")}
        for r in receipts[-5:]
    ]
    status = dict(
        campaign_id=cfg.campaign_id,
        node=cfg.node,
        hardware=cfg.hardware,
        session_id=cfg.session_id,
        dry_run=bool(cfg.dry_run),
        state=state,
        started_utc=started_utc,
        updated_utc=_utc_now(),
        workers_requested=cfg.workers,
        workers=list(workers),
        queue=dict(
            total=len(rows), counts=counts, by_tier=by_tier, active=sorted(queue.active_claims())
        ),
        budget=budget.snapshot(),
        receipts_total=len(receipts),
        last_receipts=last,
        kernel_tables=_kernel_tables(paths),
        kernel_decision=_kernel_decision_view(paths, str(cfg.knob("kernel_policy"))),
        knobs={**DEFAULT_KNOBS, **cfg.knobs},
        only=cfg.only,
        plan=rows,
    )
    if preflight is not None:
        status["preflight"] = list(preflight)
    write_json_atomic(paths.status_path, status)
    return status


def _kernel_tables(paths: CampaignPaths) -> list[dict[str, Any]]:
    """Latest custom-kernel table of every worker (active, parity, speed-up, reason)."""
    tables = []
    if paths.kernels_dir.is_dir():
        for path in sorted(paths.kernels_dir.glob("w*.json")):
            table = read_json(path, default=None)
            if isinstance(table, dict) and "table" in table:
                tables.append(table)
    return tables


def _kernel_decision_view(paths: CampaignPaths, policy: str) -> dict[str, Any] | None:
    """Short view of the kernel table of the campaign (the file itself holds every number)."""
    path = paths.kernels_dir / "decision.json"
    decision = read_json(path, default=None)
    if not isinstance(decision, dict) or not decision.get("rows"):
        return None
    rows = decision["rows"]
    return dict(
        path=str(path),
        measured_utc=decision.get("measured_utc"),
        updated_utc=decision.get("updated_utc"),
        key=decision.get("key"),
        replaced=decision.get("replaced"),
        shapes=[[row["n"], row["d"]] for row in rows],
        gpu_exclusive=[row.get("exclusive") for row in rows],
        measurements=len(decision.get("measurements") or []),
        summary=decision_summary(decision, policy=policy),
    )


def _print_plan(rows: Sequence[dict[str, Any]], *, limit: int = 400) -> None:
    print(f"[V13] plan: {len(rows)} jobs", flush=True)
    for row in rows[:limit]:
        print(
            f"  [{row['tier']}:{row['tier_name']:<20}] {row['status']:<11} {row['job_id']}"
            f"{'  (exclusive GPU)' if row['exclusive'] else ''}",
            flush=True,
        )


# ---------------------------------------------------------------------- dry run
def _dry_run(ns: argparse.Namespace, jobs: list[JobSpec]) -> int:
    knobs = build_knobs(ns, None)
    cfg = _config_from_args(
        ns, session_id=f"dry-{os.getpid()}", session_start=time.time(), knobs=knobs
    )
    cfg.max_jobs = max(0, int(ns.dry_run_jobs)) or None
    cfg.host_interval_s = min(cfg.host_interval_s, 2.0)
    cfg.query_gpu = False
    paths = CampaignPaths.from_config(cfg)
    if paths.node_dir.name == "dry_run" and paths.node_dir.exists():
        shutil.rmtree(paths.node_dir)  # a dry run always starts clean and never touches real state
    queue = JobQueue(paths.queue_dir, session_id=cfg.session_id)
    queue.sync(jobs)
    budget = RelayBudget(
        session_start=cfg.session_start,
        relay_hours=cfg.relay_hours,
        max_job_hours=cfg.max_job_hours,
        ccu_rate=cfg.ccu_rate,
        ccu_budget=cfg.ccu_budget,
        stop_margin_s=min(cfg.stop_margin_s, max(0.0, cfg.relay_hours * 3600.0 / 2.0)),
    )
    started = _utc_now()
    kernels_ok, cfg.kernel_decision = _kernel_decision_step(
        ns, cfg, paths, filter_only(jobs, cfg.only)
    )
    summary = run_worker(cfg, budget=budget)
    checks = preflight_checks(cfg)
    status = write_status(
        paths,
        cfg,
        queue=queue,
        budget=budget,
        state="dry_run_complete",
        workers=[dict(index=0, inline=True, summary=summary)],
        preflight=checks,
        started_utc=started,
    )
    _print_plan(status["plan"])
    for check in checks:
        mark = "OK  " if check["ok"] else "FAIL"
        print(f"[V13][preflight] {mark} {check['name']}: {check['detail']}")
    for table in status["kernel_tables"]:
        print(
            f"[V13][kernels] worker={table['worker']} shape={table['shape']} ok={table['ok']} "
            f"blocking={table['blocking']}\n{format_table(table['table'])}",
            flush=True,
        )
    print(
        f"[V13][dry-run] synthetic jobs run: {summary.get('done', 0)} done, "
        f"{summary.get('failed', 0)} failed; outputs under {paths.node_dir}",
        flush=True,
    )
    return 0 if summary.get("failed", 0) == 0 and kernels_ok else 1


# ---------------------------------------------------------------------- real launch
def _worker_env() -> dict[str, str]:
    env = dict(os.environ)
    extra = [str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")]
    current = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(extra + [p for p in current if p not in extra])
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def _spawn(index: int, config_path: Path, paths: CampaignPaths) -> tuple[subprocess.Popen, Any]:
    paths.logs_dir.mkdir(parents=True, exist_ok=True)
    log = open(paths.logs_dir / f"worker-{index}.log", "a", encoding="utf-8")  # noqa: SIM115
    cmd = [
        sys.executable,
        "-m",
        "mars_titan.training.campaign_v13.launcher",
        WORKER_FLAG,
        str(config_path),
        "--worker-index",
        str(index),
    ]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=_worker_env())
    return proc, log


def _open_jobs(queue: JobQueue, only: str | None) -> int:
    jobs = filter_only(queue.jobs(), only)
    return sum(1 for job in jobs if queue.state(job.job_id)["status"] not in FINAL_STATUSES)


def _terminate(procs: dict[int, subprocess.Popen], *, grace_s: float = 30.0) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
    deadline = time.time() + grace_s
    for proc in procs.values():
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=max(0.1, deadline - time.time()))
    for proc in procs.values():
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10.0)


def _launch(ns: argparse.Namespace, jobs: list[JobSpec]) -> int:
    session_start = time.time()
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    session_id = f"{stamp}-{os.getpid()}"
    probe = _config_from_args(ns, session_id=session_id, session_start=session_start, knobs={})
    paths = CampaignPaths.from_config(probe)
    paths.node_dir.mkdir(parents=True, exist_ok=True)
    stored = read_json(paths.config_path, default=None)
    knobs = build_knobs(ns, stored.get("knobs") if isinstance(stored, dict) else None)
    write_json_atomic(
        paths.config_path, dict(knobs=knobs, updated_utc=_utc_now(), session_id=session_id)
    )
    cfg = _config_from_args(ns, session_id=session_id, session_start=session_start, knobs=knobs)
    cfg.parent_pid = os.getpid()
    ledger = CcuLedger(paths.ledger_path)
    cfg.ccu_prior = ledger.prior_ccu(session_id)

    queue = JobQueue(paths.queue_dir, session_id=session_id)
    queue.sync(jobs)
    recovered = queue.recover_stale()
    reopened = queue.reopen(("failed",)) if ns.retry_failed else []
    if paths.stop_file.exists():
        paths.stop_file.unlink()  # a new launch is an explicit request to run again
    budget = RelayBudget(
        session_start=session_start,
        relay_hours=cfg.relay_hours,
        max_job_hours=cfg.max_job_hours,
        ccu_rate=cfg.ccu_rate,
        ccu_budget=cfg.ccu_budget,
        ccu_prior=cfg.ccu_prior,
        stop_margin_s=cfg.stop_margin_s,
        stop_file=paths.stop_file,
    )
    started = _utc_now()
    print(
        f"[V13][START] campaign={cfg.campaign_id} node={cfg.node} hardware={cfg.hardware} "
        f"session={session_id} workers={cfg.workers} relay_hours={cfg.relay_hours} "
        f"jobs={len(jobs)} recovered={len(recovered)} reopened={len(reopened)} "
        f"ccu_rate={cfg.ccu_rate} ccu_prior={cfg.ccu_prior:.2f} out={paths.node_dir}",
        flush=True,
    )
    kernels_ok, cfg.kernel_decision = _kernel_decision_step(
        ns, cfg, paths, filter_only(jobs, cfg.only)
    )
    if not kernels_ok:
        if not cfg.knob("allow_kernel_fallback"):
            print(
                "[V13][ERROR] no worker was started: the campaign has no kernel table. Fix the "
                "measurement or pass --allow-kernel-fallback",
                file=sys.stderr,
            )
            return 2
        print(
            "[V13][WARN] --allow-kernel-fallback: every worker gates the kernels by itself",
            flush=True,
        )
    paths.sessions_dir.mkdir(parents=True, exist_ok=True)
    config_path = paths.sessions_dir / f"{session_id}.json"
    write_json_atomic(config_path, cfg.to_dict())

    procs: dict[int, subprocess.Popen] = {}
    logs: dict[int, Any] = {}
    respawns = {i: 0 for i in range(cfg.workers)}
    exit_codes: dict[int, int | None] = {i: None for i in range(cfg.workers)}
    signals = {"count": 0}

    def on_signal(_signum: int, _frame: Any) -> None:
        signals["count"] += 1
        with contextlib.suppress(OSError):
            paths.stop_file.write_text(f"signal at {_utc_now()}\n", encoding="utf-8")
        if signals["count"] >= 2:
            _terminate(procs, grace_s=10.0)

    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}

    def workers_view() -> list[dict[str, Any]]:
        view = []
        for i in range(cfg.workers):
            proc = procs.get(i)
            beat = read_json(paths.workers_dir / f"worker-{i}.json", default=None)
            view.append(
                dict(
                    index=i,
                    pid=proc.pid if proc is not None else None,
                    alive=bool(proc is not None and proc.poll() is None),
                    exit_code=proc.poll() if proc is not None else None,
                    respawns=respawns[i],
                    heartbeat=beat,
                )
            )
        return view

    def publish(state: str) -> dict[str, Any]:
        ledger.record(session_id, hours=budget.elapsed_h(), rate=cfg.ccu_rate)
        return write_status(
            paths,
            cfg,
            queue=queue,
            budget=budget,
            state=state,
            workers=workers_view(),
            started_utc=started,
        )

    crashed = False
    try:
        for i in range(cfg.workers):
            procs[i], logs[i] = _spawn(i, config_path, paths)
        publish("running")
        last_status = time.time()
        hard_stop = budget.deadline + max(600.0, cfg.stop_margin_s)
        while True:
            alive = 0
            for i, proc in list(procs.items()):
                code = proc.poll()
                if code is None:
                    alive += 1
                    continue
                if exit_codes[i] is None and code != 0:
                    queue.recover_stale()  # free the claim of the dead worker
                    can_retry = (
                        respawns[i] < int(ns.max_respawns)
                        and budget.stop_reason() is None
                        and _open_jobs(queue, cfg.only) > 0
                    )
                    if can_retry:
                        respawns[i] += 1
                        print(f"[V13][RESPAWN] worker {i} exited with {code}", flush=True)
                        procs[i], logs[i] = _spawn(i, config_path, paths)
                        alive += 1
                        continue
                    crashed = True
                exit_codes[i] = code
            now = time.time()
            if alive == 0:
                break
            if now - last_status >= float(ns.status_interval):
                publish("running")
                last_status = now
            if now >= hard_stop:
                print("[V13][HARD-STOP] workers still alive after the deadline", flush=True)
                _terminate(procs)
                break
            time.sleep(min(1.0, max(0.05, float(ns.status_interval) / 4.0)))
    finally:
        _terminate(procs, grace_s=30.0)
        queue.recover_stale()
        for log in logs.values():
            with contextlib.suppress(OSError):
                log.close()
        for sig, old in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, old)
        if signals["count"] and paths.stop_file.exists():
            with contextlib.suppress(OSError):
                paths.stop_file.unlink()

    counts: dict[str, int] = {}
    for row in _job_rows(filter_only(queue.jobs(), cfg.only), queue):
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    state = final_state(
        open_jobs=_open_jobs(queue, cfg.only),
        crashed=bool(crashed),
        stopping=budget.stop_reason() is not None or bool(signals["count"]),
        counts=counts,
    )
    status = publish(state)
    print(
        f"[V13][END] state={state} counts={status['queue']['counts']} "
        f"elapsed_h={budget.elapsed_h():.3f} ccu_total={budget.ccu_total():.2f} "
        f"status={paths.status_path}",
        flush=True,
    )
    return 1 if state in ("workers_failed", "all_jobs_failed") else 0


def final_state(*, open_jobs: int, crashed: bool, stopping: bool, counts: Mapping[str, int]) -> str:
    """State written when the launcher ends; the Colab bootstrap maps it for the watcher.

    A queue with no open job is complete, unless nothing at all was trained and jobs failed:
    that is a broken node (wrong hardware profile, unreadable data), never a finished one.
    """
    if open_jobs == 0:
        if counts.get("failed", 0) and not counts.get("done", 0):
            return "all_jobs_failed"
        return "campaign_complete"
    if crashed:
        return "workers_failed"
    return "relay_complete" if stopping else "stopped_with_open_jobs"


def _worker_entry(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument(WORKER_FLAG, dest="worker_config", required=True)
    p.add_argument("--worker-index", type=int, required=True)
    ns = p.parse_args(argv)
    raw = json.loads(Path(ns.worker_config).read_text(encoding="utf-8"))
    cfg = WorkerConfig.from_dict(raw)
    cfg.worker_index = int(ns.worker_index)
    summary = run_worker(cfg)
    print(f"[V13][WORKER {cfg.worker_index}] {json.dumps(summary, default=str)}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if WORKER_FLAG in args:
        return _worker_entry(args)
    if KERNEL_FLAG in args:
        return _kernel_decision_entry(args)
    ns = parse_args(args)
    for label, raw in (("--data-root", ns.data_root), ("--out-root", ns.out_root)):
        if SEALED_NAME in str(raw):
            print(
                f"[V13][ERROR] {label} names {SEALED_NAME}: sealed data is refused", file=sys.stderr
            )
            return 2
    try:
        build_knobs(ns, None)
        jobs = plan_jobs(ns)
    except (ValueError, OSError) as exc:
        print(f"[V13][ERROR] cannot build the queue: {exc}", file=sys.stderr)
        return 2
    if not jobs:
        print(
            f"[V13][ERROR] the queue of node {ns.node!r} is empty: pass --queue-file "
            "(the dgx node is configured only by file)",
            file=sys.stderr,
        )
        return 2
    if ns.dry_run:
        return _dry_run(ns, jobs)
    selected = filter_only(jobs, ns.only)
    with_store = [job for job in selected if job.kind in STORE_KINDS]
    lacking = sorted(
        {part for job in with_store for part in missing_store_parts(ns.data_root, job)}
    )
    if with_store and all(missing_store_parts(ns.data_root, job) for job in with_store):
        print(
            f"[V13][ERROR] no planned job has its session store under {ns.data_root}: "
            f"missing {lacking} (expected store/<MARKET>/<modern|century>/manifest.json)",
            file=sys.stderr,
        )
        return 2
    if lacking:
        print(f"[V13][WARN] jobs on {lacking} wait for their session store (deferred)", flush=True)
    needs_gpu = any(job.kind != KIND_SYNTHETIC for job in selected)
    if needs_gpu and not ns.allow_cpu:
        import torch

        if not torch.cuda.is_available():
            print(
                f"[V13][ERROR] --hardware {ns.hardware} but no CUDA device is visible; "
                "refusing to train on CPU (pass --allow-cpu to override)",
                file=sys.stderr,
            )
            return 2
    return _launch(ns, jobs)


if __name__ == "__main__":
    raise SystemExit(main())
