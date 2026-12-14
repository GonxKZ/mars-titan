#!/usr/bin/env python3
"""Minimal `torchrun` rank worker for multi-GPU Blackwell (`g4-standard-96` / `a4-highgpu`).

Supports two explicit multi-GPU execution modes:
- `shard_workers` (default): partitions `(market, family, seed)` jobs strictly disjointly across
  ranks (`jobs[rank::world_size]`) into isolated `out_dir/rank{rank}/` subdirectories for ~2x
  throughput with literal 0-ULP single-GPU parity.
- `ddp`: assigns EVERY `(market, family, seed)` job to ALL ranks (`rank=0..world_size-1`) in
  lockstep over a shared `out_dir/ddp_jobs/<job_key>` directory so both RTX PRO 6000 GPUs on
  `g4-standard-96` collaborate on the same job (never leaving rank1 idle), validates that the
  target trainer accepts `--distributed-mode`, `--sharding`, `--micro-batch`, `--grad-accum`,
  and (when enabled) `--profiler-mode`, and fails closed if any requested flag is unsupported.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

MARKET_TO_REGIMES: dict[str, str] = {
    "US": "US_2013,US_2015",
    "CN": "CN_2013",
    "CRYPTO": "CRYPTO_2017,CRYPTO_2020",
}
FAMILY_TO_CANONICAL_CHAMPION: dict[str, str] = {
    "F1": "F1_super_champ",
    "F2": "F2_super_champ",
    "F3": "F3_super_champ",
    "F4": "F4_super_champ",
    "F5": "F5_super_champ",
    "OMNI_5FAM": "MARS_TITAN_OMNI_5FAM_APEX",
}
VALID_TRAINER_HW_TARGETS: frozenset[str] = frozenset(
    {"auto", "sm_120_rtx5050", "sm_120", "sm_100", "sm_121"}
)


def _ensure_repo_src_on_path() -> None:
    src = str(REPO_ROOT / "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def resolve_market_regimes(market: str) -> str:
    """Map canonical market selector (`US` or `CN`) to trainer `--regimes` list."""
    key = market.strip().upper()
    if key not in MARKET_TO_REGIMES:
        raise ValueError(
            f"Unsupported market {market!r}; expected one of {sorted(MARKET_TO_REGIMES)}"
        )
    return MARKET_TO_REGIMES[key]


def resolve_canonical_champion(family: str) -> str:
    """Map shorthand family token (`F1..F5`, `OMNI_5FAM`) to canonical trainer champion ID."""
    tok = family.strip()
    if not tok:
        raise ValueError("Empty family/champion token")
    return FAMILY_TO_CANONICAL_CHAMPION.get(tok.upper(), tok)


def partition_jobs(
    markets: list[str],
    families: list[str],
    seeds: list[int],
    *,
    rank: int,
    world_size: int,
    distributed_mode: str = "shard_workers",
) -> list[dict[str, Any]]:
    """Assign `(market, family, seed)` jobs disjointly (`shard_workers`) or to all ranks (`ddp`)."""
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
    if distributed_mode not in ("shard_workers", "ddp"):
        raise ValueError(
            f"Unsupported distributed_mode={distributed_mode!r}; expected 'shard_workers' or 'ddp'"
        )
    all_jobs = [
        {
            "market": mkt,
            "regimes": resolve_market_regimes(mkt),
            "family": fam,
            "champion_id": resolve_canonical_champion(fam),
            "seed": int(sd),
        }
        for mkt in markets
        for fam in families
        for sd in seeds
    ]
    if distributed_mode == "ddp":
        return list(all_jobs)
    return all_jobs[rank::world_size]


def build_rank_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MARS-TITAN V15 Blackwell torchrun rank worker")
    p.add_argument("--dataset", choices=("ds1", "ds2", "dual"), required=True)
    p.add_argument("--markets", default="US,CN")
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--seeds", default="42")
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument(
        "--trainer-script",
        default="",
        help="Optional target trainer Python script (default: train_and_certify_5families_fp32.py)",
    )
    p.add_argument("--v15-full-stack", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-ssl-jepa", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-posttrain-sft-rl", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--posttrain-mode",
        choices=("off", "sft", "rl", "sft_rl"),
        default="sft_rl",
    )
    p.add_argument("--enable-10tf-fusion", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-obsessive-quant", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--enable-etblom", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--optimizer-mode",
        choices=("legacy", "muon_fp32_cwd"),
        default="muon_fp32_cwd",
    )
    p.add_argument(
        "--loss-balancer-mode",
        choices=("static", "famo"),
        default="famo",
    )
    p.add_argument(
        "--profiler-mode",
        choices=("off", "lightweight", "extreme"),
        default="off",
    )
    p.add_argument(
        "--distributed-mode",
        choices=("shard_workers", "ddp"),
        default="shard_workers",
    )
    p.add_argument(
        "--sharding",
        choices=("auto", "ddp", "zero2", "fsdp"),
        default="auto",
    )
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-cpu-dry-run", action="store_true")
    return p


def _normalize_family_key(family: str) -> str:
    up = family.strip().upper()
    if up in ("OMNI_5FAM", "MARS_TITAN_OMNI_5FAM_APEX") or up.startswith("OMNI_5FAM"):
        return "OMNI_5FAM"
    for fid in ("F1", "F2", "F3", "F4", "F5"):
        if up == fid or up.startswith(f"{fid}_"):
            return fid
    return "F1"


def main(argv: list[str] | None = None) -> int:
    args = build_rank_parser().parse_args(argv)
    if args.allow_cpu_dry_run and not args.dry_run:
        raise SystemExit("[FATAL] --allow-cpu-dry-run is permitted ONLY alongside --dry-run.")
    micro_batch_val = 2 if args.micro_batch is None else int(args.micro_batch)
    grad_accum_val = 4 if args.grad_accum is None else int(args.grad_accum)
    if micro_batch_val < 1 or grad_accum_val < 1:
        raise SystemExit("[FATAL] --micro-batch and --grad-accum must be >= 1.")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    _ensure_repo_src_on_path()
    from mars_titan.v15.contracts.mode_a_allowlist import assert_mode_a_path_tokens_safe

    # Fail-closed Mode A (< 2024-01-01Z) path guard before heavy torch imports
    assert_mode_a_path_tokens_safe(args.data_root)
    assert_mode_a_path_tokens_safe(args.out_dir)

    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
    from mars_titan.ops.blackwell_dual_stage_scale import (
        V15FullStackCapabilities,
        build_deterministic_fp32_ddp_env,
        build_resume_manifest,
        build_zero_loss_trainer_flags,
        inspect_job_resume_state,
        validate_trainer_flags_supported,
    )
    from mars_titan.ops.blackwell_fp32_profile import assert_blackwell_hardware_only

    knobs = enforce_strict_ieee_fp32_knobs(
        enforce_deterministic=True, fill_uninitialized_memory=False
    )
    if not all(v == "ieee" for v in knobs.values() if v is not None):
        raise RuntimeError(f"Strict IEEE-754 FP32 knob failure on rank {rank}: {knobs}")

    allow_cpu = bool(args.dry_run and args.allow_cpu_dry_run)
    hw_target, hw_info = assert_blackwell_hardware_only(
        device_index=local_rank,
        allow_cpu=allow_cpu,
        device_name="cpu" if allow_cpu else None,
        compute_capability=(0, 0) if allow_cpu else None,
        vram_gb=0.0 if allow_cpu else None,
    )

    markets = [m.strip().upper() for m in args.markets.split(",") if m.strip()]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    assigned = partition_jobs(
        markets,
        families,
        seeds,
        rank=rank,
        world_size=world_size,
        distributed_mode=str(args.distributed_mode),
    )

    rank_out = Path(args.out_dir) / f"rank{rank}"
    rank_out.mkdir(parents=True, exist_ok=True)
    trainer = (
        Path(args.trainer_script).resolve()
        if str(args.trainer_script).strip()
        else (REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py")
    )
    assert_mode_a_path_tokens_safe(trainer)
    device_str = "cpu" if allow_cpu else f"cuda:{local_rank}"
    hw_flag = hw_target if hw_target in VALID_TRAINER_HW_TARGETS else "auto"

    resolved_sharding = (
        "ddp"
        if (args.distributed_mode == "ddp" and args.sharding == "auto")
        else str(args.sharding)
    )
    extra_runtime_flags: list[str] = []
    required_trainer_flags: list[str] = []
    if args.distributed_mode == "ddp":
        extra_runtime_flags.extend(
            [
                "--distributed-mode",
                "ddp",
                "--sharding",
                resolved_sharding,
                "--micro-batch",
                str(micro_batch_val),
                "--grad-accum",
                str(grad_accum_val),
            ]
        )
        required_trainer_flags.extend(
            ["--distributed-mode", "--sharding", "--micro-batch", "--grad-accum"]
        )
    else:
        if args.sharding != "auto":
            extra_runtime_flags.extend(["--sharding", resolved_sharding])
            required_trainer_flags.append("--sharding")
        if args.micro_batch is not None:
            extra_runtime_flags.extend(["--micro-batch", str(micro_batch_val)])
            required_trainer_flags.append("--micro-batch")
        if args.grad_accum is not None:
            extra_runtime_flags.extend(["--grad-accum", str(grad_accum_val)])
            required_trainer_flags.append("--grad-accum")

    if args.profiler_mode != "off":
        extra_runtime_flags.extend(["--profiler-mode", str(args.profiler_mode)])
        required_trainer_flags.append("--profiler-mode")

    # Fail closed if the target trainer script lacks ANY requested scaling/profiler flag.
    validated_runtime_flags = validate_trainer_flags_supported(trainer, required_trainer_flags)

    caps = V15FullStackCapabilities(
        families=tuple(families),
        datasets=("ds1", "ds2") if args.dataset == "dual" else (str(args.dataset),),
        markets=tuple(markets),
        enable_v15_native=bool(args.v15_full_stack),
        enable_denoise_v2=bool(args.v15_full_stack),
        enable_wave3_arch=bool(args.v15_full_stack),
        enable_frontier_all=bool(args.v15_full_stack),
        enable_trace_observability=bool(args.v15_full_stack),
        enable_ssl_jepa=bool(args.v15_full_stack and args.enable_ssl_jepa),
        enable_posttrain_sft_rl=bool(args.v15_full_stack and args.enable_posttrain_sft_rl),
        posttrain_mode=args.posttrain_mode if args.v15_full_stack else "off",
        enable_10tf_fusion=bool(args.v15_full_stack and args.enable_10tf_fusion),
        enable_obsessive_quant_toolkit=bool(args.v15_full_stack and args.enable_obsessive_quant),
        enable_etblom_f3_f5=bool(args.v15_full_stack and args.enable_etblom),
        optimizer_mode=args.optimizer_mode if args.v15_full_stack else "legacy",
        loss_balancer_mode=args.loss_balancer_mode if args.v15_full_stack else "static",
        profiler_mode=args.profiler_mode,
    )
    ddp_env = build_deterministic_fp32_ddp_env(
        world_size=world_size,
        profiler_mode=args.profiler_mode,
    )
    if args.distributed_mode == "ddp":
        ddp_env.update(
            {
                "RANK": str(rank),
                "LOCAL_RANK": str(local_rank),
                "WORLD_SIZE": str(world_size),
                "MASTER_ADDR": os.environ.get("MASTER_ADDR", "127.0.0.1"),
                "MASTER_PORT": os.environ.get("MASTER_PORT", "29500"),
                "MARS_TITAN_DISTRIBUTED_MODE": "ddp",
                "MARS_TITAN_SHARDING_MODE": resolved_sharding,
            }
        )
        eff_batch = world_size * micro_batch_val * grad_accum_val
    else:
        eff_batch = micro_batch_val * grad_accum_val

    commands: list[list[str]] = []
    completed_jobs: list[str] = []
    pending_jobs: list[str] = []
    job_base_dir = (Path(args.out_dir) / "ddp_jobs") if args.distributed_mode == "ddp" else rank_out
    for job in assigned:
        job_key = f"{job['market']}_{job['champion_id']}_s{job['seed']}"
        job_dir = job_base_dir / job_key
        resume_state = inspect_job_resume_state(job_dir)
        if resume_state.corrupted_checkpoints:
            raise RuntimeError(
                f"CORRUPTED_CHECKPOINT_ON_RESUME({job_key}): {resume_state.corrupted_checkpoints}"
            )
        if args.resume and resume_state.certified_complete:
            completed_jobs.append(job_key)
            continue
        pending_jobs.append(job_key)

        cmd = [
            sys.executable,
            str(trainer),
            "--regimes",
            str(job["regimes"]),
            "--champions",
            str(job["champion_id"]),
            "--seeds",
            str(job["seed"]),
            "--precision",
            "fp32_strict",
            "--hardware-target",
            hw_flag,
            "--epochs",
            str(args.epochs),
            "--device",
            device_str,
            "--v15-dataset-world",
            str(args.dataset),
            "--materialization-root",
            str(args.data_root),
            "--artifact-dir",
            str(job_dir / "artifacts"),
            "--out-gz",
            str(job_dir / "results.json.gz"),
            "--npz-dir",
            str(job_dir / "npz"),
            "--cert-dir",
            str(job_dir / "cert"),
        ]
        if args.v15_full_stack:
            fam_key = _normalize_family_key(str(job["family"]))
            cmd.extend(build_zero_loss_trainer_flags(fam_key, caps))
        if extra_runtime_flags:
            cmd.extend(extra_runtime_flags)
        commands.append(cmd)

    plan = {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device_str,
        "hardware_target": hw_target,
        "trainer_hardware_target": hw_flag,
        "trainer_script": str(trainer),
        "device_name": hw_info.get("device_name", ""),
        "distributed_mode": str(args.distributed_mode),
        "sharding": resolved_sharding,
        "micro_batch": micro_batch_val,
        "grad_accum": grad_accum_val,
        "effective_batch": eff_batch,
        "forwarded_runtime_flags": extra_runtime_flags,
        "validated_runtime_flags": list(validated_runtime_flags),
        "ddp_env": ddp_env,
        "v15_full_stack": bool(args.v15_full_stack),
        "profiler_mode": str(args.profiler_mode),
        "resume_requested": bool(args.resume),
        "completed_jobs": completed_jobs,
        "pending_jobs": pending_jobs,
        "dry_run": bool(args.dry_run),
        "assigned_jobs": assigned,
        "commands": commands,
    }
    _atomic_write_json(rank_out / "rank_plan.json", plan)
    build_resume_manifest(
        rank_out,
        tier_id=str(hw_target),
        git_sha=os.environ.get("MARS_TITAN_GIT_SHA", "HEAD"),
        completed_jobs=completed_jobs,
        pending_jobs=pending_jobs,
    )

    if args.dry_run:
        print(f"[rank {rank}/{world_size}] dry-run plan -> {rank_out / 'rank_plan.json'}")
        return 0

    child_env = {**os.environ, **ddp_env}
    for job_key, cmd in zip(pending_jobs, commands, strict=True):
        subprocess.run(cmd, env=child_env, check=True)
        completed_jobs.append(job_key)
        build_resume_manifest(
            rank_out,
            tier_id=str(hw_target),
            git_sha=os.environ.get("MARS_TITAN_GIT_SHA", "HEAD"),
            completed_jobs=completed_jobs,
            pending_jobs=[j for j in pending_jobs if j not in completed_jobs],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
