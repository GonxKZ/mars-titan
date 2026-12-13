#!/usr/bin/env python3
"""Minimal `torchrun` rank shard worker for multi-GPU Blackwell (`g4-standard-96` / `a4-highgpu`).

Partitions `(market, family, seed)` jobs strictly disjointly across ranks (`jobs[rank::world_size]`)
into isolated `out_dir/rank{rank}/` subdirectories so 2× RTX PRO 6000 (`g4-standard-96`) achieves
~2× linear throughput with literal `0-ULP` parity against single-GPU execution and zero NCCL
floating-point reduction drift.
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
    markets: list[str], families: list[str], seeds: list[int], *, rank: int, world_size: int
) -> list[dict[str, Any]]:
    """Deterministically assign disjoint `(market, family, seed)` jobs to `rank`."""
    if world_size < 1 or rank < 0 or rank >= world_size:
        raise ValueError(f"Invalid rank={rank} for world_size={world_size}")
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
    return all_jobs[rank::world_size]


def build_rank_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MARS-TITAN V15 Blackwell torchrun rank shard worker")
    p.add_argument("--dataset", choices=("ds1", "ds2"), required=True)
    p.add_argument("--markets", default="US,CN")
    p.add_argument("--families", default="F1,F2,F3,F4,F5")
    p.add_argument("--seeds", default="42")
    p.add_argument("--epochs", type=int, default=55)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-cpu-dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_rank_parser().parse_args(argv)
    if args.allow_cpu_dry_run and not args.dry_run:
        raise SystemExit("[FATAL] --allow-cpu-dry-run is permitted ONLY alongside --dry-run.")

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    _ensure_repo_src_on_path()
    from mars_titan.ops.blackwell_async_concurrency import enforce_strict_ieee_fp32_knobs
    from mars_titan.ops.blackwell_fp32_profile import assert_blackwell_hardware_only
    from mars_titan.v15.contracts.mode_a_allowlist import assert_mode_a_path_tokens_safe

    # Fail-closed Mode A (< 2024-01-01Z) path guard even on direct invocation
    assert_mode_a_path_tokens_safe(args.data_root)
    assert_mode_a_path_tokens_safe(args.out_dir)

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
    assigned = partition_jobs(markets, families, seeds, rank=rank, world_size=world_size)

    rank_out = Path(args.out_dir) / f"rank{rank}"
    rank_out.mkdir(parents=True, exist_ok=True)
    trainer = REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py"
    device_str = "cpu" if allow_cpu else f"cuda:{local_rank}"
    hw_flag = hw_target if hw_target in VALID_TRAINER_HW_TARGETS else "auto"

    commands: list[list[str]] = []
    for job in assigned:
        job_dir = rank_out / f"{job['market']}_{job['champion_id']}_s{job['seed']}"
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
        commands.append(cmd)

    plan = {
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "device": device_str,
        "hardware_target": hw_target,
        "trainer_hardware_target": hw_flag,
        "device_name": hw_info.get("device_name", ""),
        "resume_requested": bool(args.resume),
        "dry_run": bool(args.dry_run),
        "assigned_jobs": assigned,
        "commands": commands,
    }
    _atomic_write_json(rank_out / "rank_plan.json", plan)

    if args.dry_run:
        print(f"[rank {rank}/{world_size}] dry-run plan -> {rank_out / 'rank_plan.json'}")
        return 0

    for cmd in commands:
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
