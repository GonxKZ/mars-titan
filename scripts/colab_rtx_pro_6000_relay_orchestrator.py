#!/usr/bin/env python3
"""22.5-Hour Crash-Resilient Google Colab G4 (RTX PRO 6000 sm_120) Relay & Persistence Orchestrator.

Wraps `scripts/launch_colab_rtx_pro_6000_mps.sh` with full Colab Pro+ / AI Ultra operational
hardening so multi-day strict-FP32 campaigns run at near-100% GPU saturation with ZERO lost
checkpoints, ZERO Drive FUSE random-I/O stalls, and ZERO wasted CCUs:

  1. Pre-flight GPU / CUDA / Triton / SSD (`>= 40 GiB` free) check + `machine_fingerprint.json`
     + strict `FP32` env assertions (`NVIDIA_TF32_OVERRIDE=0`, `allow_tf32=0`, `autocast=0`)
     + `< 2024` (`epoch_day < 19723`) immutable holdout seal verification.
  2. Fast Local SSD Staging (`0` random I/O over Drive FUSE): copies compressed pre-2024 US
     (`2000-2023`) & CN (`2006-2023`) bundles from Google Drive -> local `/content/work` SSD,
     safely unpacks (path-traversal guarded), and cleans finished unpacked intermediate shards
     to keep `free_gib >= 40`.
  3. Triton & Native `.so` Cache Persistence keyed by `(git_commit, sm_target)` + crash-safe
     Optuna `JournalStorage` atomic restore & mirroring to Drive.
  4. Background Periodic Atomic Sync Daemon (`every N min`, `.tmp -> os.replace`) persisting
     100% of machine outputs (checkpoints/weights, `.npz`, `.jsonl.gz`, 14-gate certification,
     PhD observability reports, logs, Optuna journal, cache) + SHA-256 `export_manifest.json`
     verification (+ optional `--gcs-bucket` / `--rclone-remote`).
  5. 22.5-hour Graceful Watchdog + `SIGTERM`/`SIGINT` barrier -> child process-group `SIGTERM`
     -> final verified SHA-256 atomic sync -> `relay_resume_state.json` -> opt-in
     `--auto-unassign` (`google.colab.runtime.unassign()` ONLY after verified final sync!).
  6. 100% testable CPU-only `--dry-run` and `--smoke-local` modes without a Colab runtime.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAUNCHER = REPO_ROOT / "scripts" / "launch_colab_rtx_pro_6000_mps.sh"
DEFAULT_RTX_CONFIG = REPO_ROOT / "configs" / "hardware" / "rtx_pro_6000_96gb_fp32_strict.json"
DEFAULT_GB10_CONFIG = REPO_ROOT / "configs" / "hardware" / "dgx_gb10_128gb_fp32_strict.json"

PRE_2024_EPOCH_DAY_LIMIT = 19723  # 2024-01-01 (strictly < 19723)
DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/MARS_TITAN_RTX_PRO_6000"
DEFAULT_WORK_ROOT = "/content/work"

# Suffixes/files explicitly mirrored back to Drive (plus any file inside run_output_dir)
_EXCLUDE_SYNC_SUFFIXES = (".tmp", ".part", ".lock")
_EXCLUDE_DIR_NAMES = ("__pycache__", "mps_runtime")
# Control metadata written atomically after payload hashing (excluded to avoid circular SHA drift)
_CONTROL_METADATA_FILES = frozenset({"export_manifest.json", "relay_resume_state.json"})


# ---------------------------------------------------------------------------
# 1. Atomic I/O, Hashing & Seal Verification Helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


def sha256_file(path: Path, *, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(dest: Path, payload: Mapping[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    atomic_write_bytes(dest, raw)


def atomic_copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        with src.open("rb") as rfh, tmp.open("wb") as wfh:
            shutil.copyfileobj(rfh, wfh, length=1 << 20)
            wfh.flush()
            os.fsync(wfh.fileno())
        st = src.stat()
        os.utime(tmp, (st.st_atime, st.st_mtime))
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def load_json_or_gz(path: Path) -> Any:
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        return json.loads(gzip.decompress(raw).decode("utf-8"))
    return json.loads(raw.decode("utf-8"))


def assert_pre_2024_seal(
    obj: Any,
    *,
    day_limit: int = PRE_2024_EPOCH_DAY_LIMIT,
    path: str = "root",
) -> None:
    """Recursively verify NO metadata field violates the `< 2024` (`epoch_day < 19723`) seal."""
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key_s = str(k)
            if (
                key_s in ("max_epoch_day", "last_epoch_day", "eval_max_epoch_day")
                and v is not None
                and int(v) >= day_limit
            ):
                raise ValueError(
                    f"Pre-2024 holdout seal violation at {path}.{key_s}={v} >= {day_limit}"
                )
            if (
                key_s in ("max_date", "end_date", "last_date")
                and isinstance(v, str)
                and len(v) >= 4
                and v[:4].isdigit()
                and int(v[:4]) >= 2024
            ):
                raise ValueError(
                    f"Pre-2024 holdout seal violation at {path}.{key_s}={v!r} (>= 2024)"
                )
            assert_pre_2024_seal(v, day_limit=day_limit, path=f"{path}.{key_s}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_pre_2024_seal(item, day_limit=day_limit, path=f"{path}[{idx}]")


def load_hardware_config(hardware: str, config_path: Path | None = None) -> dict[str, Any]:
    """Load and validate hardware profile JSON (`sm_120` RTX PRO 6000 or `sm_121` DGX GB10)."""
    if config_path is not None:
        cfg_p = config_path
    elif hardware == "dgx_gb10":
        cfg_p = DEFAULT_GB10_CONFIG
    else:
        cfg_p = DEFAULT_RTX_CONFIG
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Hardware config JSON not found: {cfg_p}")
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Hardware config must be a JSON object: {cfg_p}")

    # Enforce strict FP32 and sm_121 allocator safety invariants at config load time
    prec = cfg.get("precision", {})
    if prec.get("mode") != "fp32_strict" or prec.get("allow_tf32") is not False:
        raise ValueError(f"Hardware config {cfg_p} violates strict FP32 default!")
    if prec.get("autocast") is not False:
        raise ValueError(f"Hardware config {cfg_p} must disable autocast!")

    alloc = cfg.get("allocator", {})
    alloc_conf = str(alloc.get("pytorch_cuda_alloc_conf", ""))
    target = str(cfg.get("target", ""))
    if target == "sm_121" and (
        "expandable_segments" in alloc_conf or not alloc.get("expandable_segments_forbidden", False)
    ):
        raise ValueError(
            f"Hardware config {cfg_p} violates GB10 sm_121 invariant: "
            "expandable_segments is FORBIDDEN on unified memory!"
        )
    uni = cfg.get("universe_and_seals", {})
    if int(uni.get("pre_2024_epoch_day_limit", 0)) != PRE_2024_EPOCH_DAY_LIMIT:
        raise ValueError(f"Hardware config {cfg_p} must enforce epoch_day < 19723!")
    if int(uni.get("max_asset_table", 0)) < 32768:
        raise ValueError(f"Hardware config {cfg_p} max_asset_table must be >= 32768!")
    cfg["_config_path"] = str(cfg_p)
    cfg["_config_sha256"] = sha256_file(cfg_p)
    return cfg


def build_strict_fp32_env(
    hw_cfg: Mapping[str, Any],
    *,
    base_env: Mapping[str, str] | None = None,
    triton_cache_dir: Path | None = None,
    inductor_cache_dir: Path | None = None,
    optuna_journal_path: Path | None = None,
) -> dict[str, str]:
    """Build and verify a strict-FP32, hardware-safe subprocess environment."""
    env = dict(os.environ if base_env is None else base_env)
    defaults = hw_cfg.get("env_defaults", {})
    for k, v in defaults.items():
        env[str(k)] = str(v)

    # Hard-enforce strict FP32 defaults (never silently downgraded)
    env["NVIDIA_TF32_OVERRIDE"] = "0"
    env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"] = "0"
    env["MARS_TITAN_PRECISION"] = "fp32_strict"
    env["MARS_TITAN_AUTOCAST"] = "0"
    env["MARS_TITAN_ALLOW_TF32"] = "0"
    env["MARS_TITAN_PRE_2024_DAY_LIMIT"] = str(PRE_2024_EPOCH_DAY_LIMIT)
    env["CUDA_MODULE_LOADING"] = "LAZY"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    target = str(hw_cfg.get("target", "sm_120"))
    alloc_conf = str(hw_cfg.get("allocator", {}).get("pytorch_cuda_alloc_conf", ""))
    if target == "sm_121" and "expandable_segments" in alloc_conf:
        raise RuntimeError("FATAL: expandable_segments is forbidden on sm_121 (DGX GB10)!")
    if alloc_conf:
        env["PYTORCH_CUDA_ALLOC_CONF"] = alloc_conf

    src_str = str(REPO_ROOT / "src")
    cur_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}:{cur_pp}" if cur_pp else src_str

    if triton_cache_dir is not None:
        env["TRITON_CACHE_DIR"] = str(triton_cache_dir)
    if inductor_cache_dir is not None:
        env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir)
    if optuna_journal_path is not None:
        env["MARS_TITAN_OPTUNA_JOURNAL"] = str(optuna_journal_path)
    return env


def verify_strict_fp32_env(env: Mapping[str, str], *, target: str) -> None:
    """Assert strict FP32 and allocator invariants on an execution environment."""
    required = {
        "NVIDIA_TF32_OVERRIDE": "0",
        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE": "0",
        "MARS_TITAN_PRECISION": "fp32_strict",
        "MARS_TITAN_AUTOCAST": "0",
        "MARS_TITAN_ALLOW_TF32": "0",
        "MARS_TITAN_PRE_2024_DAY_LIMIT": str(PRE_2024_EPOCH_DAY_LIMIT),
    }
    for k, expected in required.items():
        got = env.get(k)
        if got != expected:
            raise RuntimeError(f"Strict-FP32 env violation: {k}={got!r} != {expected!r}")
    if target == "sm_121" and "expandable_segments" in env.get("PYTORCH_CUDA_ALLOC_CONF", ""):
        raise RuntimeError("sm_121 allocator violation: expandable_segments detected!")


# ---------------------------------------------------------------------------
# 2. Pre-Flight Probe & Machine Fingerprint
# ---------------------------------------------------------------------------


def detect_git_state(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    def _git(*args: str) -> str:
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return res.stdout.strip() if res.returncode == 0 else "unknown"
        except Exception:
            return "unknown"

    return {
        "commit": _git("rev-parse", "HEAD"),
        "commit_short": _git("rev-parse", "--short=12", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
    }


def get_free_gib(path: Path) -> float:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return float(usage.free) / float(1024**3)


def check_ssd_headroom(path: Path, *, min_free_gib: float) -> float:
    free_gib = get_free_gib(path)
    if free_gib < float(min_free_gib):
        raise RuntimeError(
            f"Insufficient local SSD space at {path}: {free_gib:.2f} GiB free < "
            f"{min_free_gib:.2f} GiB required! Clean unpacked intermediate shards first."
        )
    return free_gib


def probe_gpu_and_runtime(
    *,
    expected_target: str,
    require_gpu: bool,
) -> dict[str, Any]:
    """Probe Python/PyTorch/Triton/CUDA & verify target SM capability when GPU is required."""
    info: dict[str, Any] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpu_count": os.cpu_count() or 1,
        "torch_version": "unavailable",
        "cuda_version": "unavailable",
        "triton_version": "unavailable",
        "cuda_available": False,
        "gpu_name": "none",
        "compute_capability": None,
        "detected_target": "cpu",
        "total_vram_gb": 0.0,
    }
    try:
        import torch

        info["torch_version"] = str(torch.__version__)
        info["cuda_version"] = str(getattr(torch.version, "cuda", None) or "none")
        if torch.cuda.is_available():
            info["cuda_available"] = True
            maj, mn = torch.cuda.get_device_capability(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = str(props.name)
            info["compute_capability"] = [int(maj), int(mn)]
            info["detected_target"] = f"sm_{maj}{mn}"
            info["total_vram_gb"] = round(float(props.total_memory) / float(1024**3), 2)
            # Enforce strict FP32 runtime flags in this process too
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
    except Exception as exc:
        info["torch_probe_error"] = repr(exc)

    try:
        import triton

        info["triton_version"] = str(getattr(triton, "__version__", "unknown"))
    except Exception:
        info["triton_version"] = "unavailable"

    if require_gpu:
        if not info["cuda_available"]:
            raise RuntimeError(
                f"GPU required for target {expected_target}, but torch.cuda.is_available() is False"
            )
        if expected_target in ("sm_120", "sm_121") and info["detected_target"] != expected_target:
            raise RuntimeError(
                f"GPU mismatch: expected {expected_target}, detected {info['detected_target']} "
                f"({info['gpu_name']})"
            )
    return info


def build_machine_fingerprint(
    *,
    campaign_id: str,
    relay_index: int,
    hw_cfg: Mapping[str, Any],
    runtime_info: Mapping[str, Any],
    git_state: Mapping[str, str],
    work_root: Path,
    drive_root: Path,
    free_ssd_gib: float,
    env: Mapping[str, str],
) -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "generated_utc": utc_now_iso(),
        "campaign_id": campaign_id,
        "relay_index": int(relay_index),
        "git": dict(git_state),
        "hardware_profile": {
            "profile_id": hw_cfg.get("profile_id"),
            "target": hw_cfg.get("target"),
            "config_path": hw_cfg.get("_config_path"),
            "config_sha256": hw_cfg.get("_config_sha256"),
            "max_asset_table": hw_cfg.get("universe_and_seals", {}).get("max_asset_table"),
            "pre_2024_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        },
        "runtime": dict(runtime_info),
        "storage": {
            "work_root": str(work_root),
            "drive_root": str(drive_root),
            "work_free_ssd_gib": round(float(free_ssd_gib), 2),
        },
        "pinned_env": {
            k: env.get(k, "")
            for k in (
                "NVIDIA_TF32_OVERRIDE",
                "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE",
                "MARS_TITAN_PRECISION",
                "MARS_TITAN_AUTOCAST",
                "MARS_TITAN_ALLOW_TF32",
                "MARS_TITAN_PRE_2024_DAY_LIMIT",
                "PYTORCH_CUDA_ALLOC_CONF",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "CUDA_MODULE_LOADING",
                "TORCH_CUDA_ARCH_LIST",
                "TRITON_CACHE_DIR",
                "TORCHINDUCTOR_CACHE_DIR",
                "MARS_TITAN_OPTUNA_JOURNAL",
            )
        },
    }


# ---------------------------------------------------------------------------
# 3. Fast Local SSD Staging (0 Drive FUSE Random I/O) & Safe Extraction
# ---------------------------------------------------------------------------


def _assert_safe_extract_member(dest_dir: Path, member_name: str) -> Path:
    dest_resolved = dest_dir.resolve()
    target_path = (dest_resolved / member_name).resolve()
    if target_path != dest_resolved and dest_resolved not in target_path.parents:
        raise ValueError(f"Unsafe archive path traversal detected: {member_name!r}")
    return target_path


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> list[str]:
    """Extract `.tar.gz`/`.tgz`/`.tar`/`.zip` strictly inside `dest_dir` (blocks zip-slip)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    name_l = archive_path.name.lower()
    if name_l.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                _assert_safe_extract_member(dest_dir, info.filename)
                extracted.append(info.filename)
            zf.extractall(dest_dir)
    elif name_l.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise ValueError(f"Symlink/hardlink forbidden in staged archive: {member.name}")
                _assert_safe_extract_member(dest_dir, member.name)
                extracted.append(member.name)
            tf.extractall(dest_dir, filter="data")
    else:
        raise ValueError(f"Unsupported bundle archive format: {archive_path}")
    return extracted


def stage_pre2024_bundles_to_ssd(
    *,
    drive_bundles_dir: Path,
    work_staging_dir: Path,
    work_materialization_dir: Path,
    markets: Sequence[str],
    min_free_gib: float,
) -> dict[str, Any]:
    """Copy compressed pre-2024 market bundles Drive -> local SSD & unpack locally.

    Avoids ALL random Parquet/Arrow reads over Google Drive FUSE while verifying
    `< 2024` (`epoch_day < 19723`) seal metadata and enforcing `>= min_free_gib` headroom.
    """
    summary: dict[str, Any] = {"staged_markets": {}, "skipped_markets": []}
    work_staging_dir.mkdir(parents=True, exist_ok=True)
    work_materialization_dir.mkdir(parents=True, exist_ok=True)

    if not drive_bundles_dir.is_dir():
        summary["skipped_markets"] = list(markets)
        summary["note"] = f"Bundles dir not present ({drive_bundles_dir}); using existing root."
        return summary

    for mkt in markets:
        check_ssd_headroom(work_materialization_dir, min_free_gib=min_free_gib)
        candidates = [
            drive_bundles_dir / f"{mkt}_pre2024.tar.gz",
            drive_bundles_dir / f"{mkt}_pre2024.tgz",
            drive_bundles_dir / f"{mkt}_pre2024.zip",
            drive_bundles_dir / f"{mkt.lower()}_pre2024.tar.gz",
            drive_bundles_dir / f"{mkt.lower()}_pre2024.zip",
        ]
        bundle_src = next((c for c in candidates if c.is_file()), None)
        if bundle_src is None:
            summary["skipped_markets"].append(mkt)
            continue

        # 1) Copy compressed archive sequentially Drive -> local SSD (fast streaming read)
        local_arc = work_staging_dir / bundle_src.name
        src_sha = sha256_file(bundle_src)
        if not local_arc.is_file() or sha256_file(local_arc) != src_sha:
            atomic_copy_file(bundle_src, local_arc)

        # 2) Unpack strictly into isolated FM-8 market subdir on local SSD
        mkt_dest = work_materialization_dir / mkt
        if mkt_dest.exists():
            shutil.rmtree(mkt_dest)
        members = safe_extract_archive(local_arc, mkt_dest)

        # 3) Verify any seal/metadata JSON inside unpacked bundle enforces < 2024!
        for meta_p in sorted(mkt_dest.rglob("*.json")):
            try:
                assert_pre_2024_seal(load_json_or_gz(meta_p), path=f"{mkt}:{meta_p.name}")
            except json.JSONDecodeError:
                continue

        # 4) Delete compressed copy on SSD immediately after verified unpack to save space
        local_arc.unlink(missing_ok=True)
        summary["staged_markets"][mkt] = {
            "source_bundle": str(bundle_src),
            "source_sha256": src_sha,
            "unpacked_dir": str(mkt_dest),
            "files_extracted": len(members),
            "free_ssd_gib_after": round(get_free_gib(work_materialization_dir), 2),
        }
    return summary


def cleanup_finished_shards(
    shard_dirs: Sequence[Path],
    *,
    work_root: Path,
    min_free_gib: float,
) -> dict[str, Any]:
    """Delete unpacked intermediate shards after phase completion and verify SSD headroom."""
    removed: list[str] = []
    for sd in shard_dirs:
        if sd.is_dir():
            shutil.rmtree(sd)
            removed.append(str(sd))
        elif sd.is_file():
            sd.unlink()
            removed.append(str(sd))
    free_gib = check_ssd_headroom(work_root, min_free_gib=min_free_gib)
    return {"removed": removed, "free_ssd_gib": round(free_gib, 2)}


# ---------------------------------------------------------------------------
# 4. Triton / Native `.so` Cache & Optuna JournalStorage Persistence
# ---------------------------------------------------------------------------


def cache_key_for_commit_arch(git_commit: str, sm_target: str) -> str:
    short = (git_commit or "unknown").strip()[:12] or "unknown"
    safe_short = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in short)
    safe_sm = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in sm_target)
    return f"{safe_short}-{safe_sm}"


def sync_directory_atomic(
    src_dir: Path,
    dest_dir: Path,
    *,
    compute_sha256: bool = True,
) -> dict[str, Any]:
    """Incrementally mirror `src_dir` -> `dest_dir` via atomic `.tmp -> os.replace`.

    Skips files whose `(size, int_mtime_ns)` already match destination unless missing.
    Returns manifest entries `{relpath: {size_bytes, sha256, mtime_utc}}` when `compute_sha256`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    skipped = 0
    total_bytes = 0
    entries: dict[str, dict[str, Any]] = {}

    if not src_dir.is_dir():
        return {"copied": 0, "skipped": 0, "total_bytes": 0, "entries": entries}

    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d not in _EXCLUDE_DIR_NAMES)
        root_p = Path(root)
        for fname in sorted(files):
            if (
                fname.startswith(".")
                or fname.endswith(_EXCLUDE_SYNC_SUFFIXES)
                or fname in _CONTROL_METADATA_FILES
            ):
                continue
            src_f = root_p / fname
            if not src_f.is_file() or src_f.is_symlink():
                continue
            rel = src_f.relative_to(src_dir).as_posix()
            dst_f = dest_dir / rel
            src_st = src_f.stat()
            need_copy = True
            if dst_f.is_file():
                dst_st = dst_f.stat()
                if (
                    dst_st.st_size == src_st.st_size
                    and abs(dst_st.st_mtime - src_st.st_mtime) < 1e-3
                ):
                    need_copy = False
            if need_copy:
                atomic_copy_file(src_f, dst_f)
                copied += 1
            else:
                skipped += 1
            total_bytes += int(src_st.st_size)
            if compute_sha256:
                entries[rel] = {
                    "size_bytes": int(src_st.st_size),
                    "sha256": sha256_file(src_f),
                    "mtime_utc": datetime.datetime.fromtimestamp(
                        src_st.st_mtime, tz=datetime.UTC
                    ).isoformat(),
                }
    return {
        "copied": copied,
        "skipped": skipped,
        "total_bytes": total_bytes,
        "entries": entries,
    }


def verify_synced_manifest(
    dest_dir: Path,
    entries: Mapping[str, Mapping[str, Any]],
) -> tuple[bool, list[str]]:
    """Verify 100% of synced files on Drive match expected SHA-256 checksums."""
    mismatches: list[str] = []
    for rel, meta in entries.items():
        dst_f = dest_dir / rel
        if not dst_f.is_file():
            mismatches.append(f"MISSING:{rel}")
            continue
        got_sha = sha256_file(dst_f)
        exp_sha = str(meta.get("sha256", ""))
        if got_sha != exp_sha:
            mismatches.append(f"SHA_MISMATCH:{rel}:got={got_sha[:12]}:exp={exp_sha[:12]}")
    return (len(mismatches) == 0), mismatches


def restore_persistent_caches(
    *,
    drive_cache_dir: Path,
    local_cache_dir: Path,
    drive_optuna_journal: Path,
    local_optuna_journal: Path,
) -> dict[str, Any]:
    """Restore `(commit, sm)` Triton/native `.so` caches + Optuna `JournalStorage` to local SSD."""
    local_cache_dir.mkdir(parents=True, exist_ok=True)
    local_optuna_journal.parent.mkdir(parents=True, exist_ok=True)
    cache_res = sync_directory_atomic(drive_cache_dir, local_cache_dir, compute_sha256=True)
    optuna_restored = False
    optuna_sha = ""
    if drive_optuna_journal.is_file():
        atomic_copy_file(drive_optuna_journal, local_optuna_journal)
        optuna_restored = True
        optuna_sha = sha256_file(local_optuna_journal)
    return {
        "cache_files_restored": int(cache_res["copied"]),
        "cache_entries": len(cache_res["entries"]),
        "optuna_journal_restored": optuna_restored,
        "optuna_journal_sha256": optuna_sha,
    }


def mirror_optuna_journal(local_journal: Path, drive_journal: Path) -> dict[str, Any]:
    """Atomically mirror local SSD Optuna `JournalStorage` log back to Drive."""
    if not local_journal.is_file():
        return {"mirrored": False, "sha256": "", "size_bytes": 0}
    atomic_copy_file(local_journal, drive_journal)
    return {
        "mirrored": True,
        "sha256": sha256_file(drive_journal),
        "size_bytes": int(drive_journal.stat().st_size),
    }


def run_optional_remote_mirror(
    *,
    local_run_dir: Path,
    gcs_bucket: str,
    rclone_remote: str,
    campaign_id: str,
    dry_run: bool,
) -> dict[str, Any]:
    """Optional secondary off-site mirror (`--gcs-bucket` and/or `--rclone-remote`)."""
    res: dict[str, Any] = {}
    if gcs_bucket.strip():
        target = f"{gcs_bucket.rstrip('/')}/{campaign_id}"
        cmd = ["gcloud", "storage", "rsync", "--recursive", str(local_run_dir), target]
        if dry_run:
            res["gcs"] = {"dry_run": True, "cmd": cmd}
        else:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            res["gcs"] = {"rc": p.returncode, "target": target, "stderr": p.stderr[-400:]}
    if rclone_remote.strip():
        target = f"{rclone_remote.rstrip('/')}/{campaign_id}"
        cmd = ["rclone", "copy", str(local_run_dir), target, "--transfers=4"]
        if dry_run:
            res["rclone"] = {"dry_run": True, "cmd": cmd}
        else:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            res["rclone"] = {"rc": p.returncode, "target": target, "stderr": p.stderr[-400:]}
    return res


# ---------------------------------------------------------------------------
# 5. Periodic Background Atomic Sync Daemon
# ---------------------------------------------------------------------------


class PeriodicAtomicSyncDaemon:
    """Thread-safe periodic atomic Drive sync daemon with verified SHA-256 final barrier."""

    def __init__(
        self,
        *,
        local_run_dir: Path,
        drive_run_dir: Path,
        local_cache_dir: Path,
        drive_cache_dir: Path,
        local_optuna_journal: Path,
        drive_optuna_journal: Path,
        interval_seconds: float,
        campaign_id: str,
        gcs_bucket: str = "",
        rclone_remote: str = "",
        dry_run: bool = False,
    ) -> None:
        self.local_run_dir = local_run_dir
        self.drive_run_dir = drive_run_dir
        self.local_cache_dir = local_cache_dir
        self.drive_cache_dir = drive_cache_dir
        self.local_optuna_journal = local_optuna_journal
        self.drive_optuna_journal = drive_optuna_journal
        self.interval_seconds = max(0.05, float(interval_seconds))
        self.campaign_id = campaign_id
        self.gcs_bucket = gcs_bucket
        self.rclone_remote = rclone_remote
        self.dry_run = dry_run

        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.sync_count: int = 0
        self.last_sync_report: dict[str, Any] = {}

    def sync_once(self, *, verify_sha256: bool = False, tag: str = "periodic") -> dict[str, Any]:
        """Run one atomic sync cycle across run outputs, caches, and Optuna journal."""
        with self._sync_lock:
            t0 = time.monotonic()
            run_sync = sync_directory_atomic(
                self.local_run_dir,
                self.drive_run_dir,
                compute_sha256=verify_sha256,
            )
            cache_sync = sync_directory_atomic(
                self.local_cache_dir,
                self.drive_cache_dir,
                compute_sha256=False,
            )
            optuna_sync = mirror_optuna_journal(
                self.local_optuna_journal,
                self.drive_optuna_journal,
            )
            verified_ok = True
            mismatches: list[str] = []
            manifest_path = self.drive_run_dir / "export_manifest.json"
            manifest_sha = ""
            if verify_sha256:
                verified_ok, mismatches = verify_synced_manifest(
                    self.drive_run_dir, run_sync["entries"]
                )
                manifest_payload = {
                    "schema_version": "1.0.0",
                    "generated_utc": utc_now_iso(),
                    "campaign_id": self.campaign_id,
                    "sync_tag": tag,
                    "file_count": len(run_sync["entries"]),
                    "total_bytes": int(run_sync["total_bytes"]),
                    "verified_ok": verified_ok,
                    "mismatches": mismatches,
                    "optuna_journal": optuna_sync,
                    "files": run_sync["entries"],
                }
                atomic_write_json(manifest_path, manifest_payload)
                # Mirror export_manifest locally too for inspection
                atomic_write_json(self.local_run_dir / "export_manifest.json", manifest_payload)
                manifest_sha = sha256_file(manifest_path)

            remote_res = (
                run_optional_remote_mirror(
                    local_run_dir=self.local_run_dir,
                    gcs_bucket=self.gcs_bucket,
                    rclone_remote=self.rclone_remote,
                    campaign_id=self.campaign_id,
                    dry_run=self.dry_run,
                )
                if verify_sha256
                else {}
            )

            self.sync_count += 1
            report = {
                "tag": tag,
                "sync_index": self.sync_count,
                "timestamp_utc": utc_now_iso(),
                "elapsed_sec": round(time.monotonic() - t0, 3),
                "run_copied": int(run_sync["copied"]),
                "run_skipped": int(run_sync["skipped"]),
                "run_total_bytes": int(run_sync["total_bytes"]),
                "cache_copied": int(cache_sync["copied"]),
                "optuna_mirrored": bool(optuna_sync["mirrored"]),
                "verified_ok": bool(verified_ok),
                "mismatches": mismatches,
                "export_manifest_path": str(manifest_path) if verify_sha256 else "",
                "export_manifest_sha256": manifest_sha,
                "remote_mirrors": remote_res,
            }
            self.last_sync_report = report
            return report

    def _loop(self) -> None:
        while not self._stop_event.wait(self.interval_seconds):
            try:
                self.sync_once(verify_sha256=False, tag="periodic")
            except Exception as exc:
                self.last_sync_report = {
                    "tag": "periodic_error",
                    "timestamp_utc": utc_now_iso(),
                    "error": repr(exc),
                    "verified_ok": False,
                }

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="colab-atomic-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None


# ---------------------------------------------------------------------------
# 6. Auto-Unassign Guard & 22.5h Crash-Resilient Relay Orchestrator
# ---------------------------------------------------------------------------


def maybe_auto_unassign(
    *,
    auto_unassign: bool,
    final_sync_verified: bool,
    unassign_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Call `google.colab.runtime.unassign()` ONLY when opt-in AND final sync is SHA-256 OK."""
    if not auto_unassign:
        return {"attempted": False, "unassigned": False, "reason": "disabled"}
    if not final_sync_verified:
        return {
            "attempted": False,
            "unassigned": False,
            "reason": "refused_unverified_final_sync",
        }
    if unassign_fn is not None:
        unassign_fn()
        return {"attempted": True, "unassigned": True, "reason": "custom_callback_ok"}
    try:
        from google.colab import runtime as colab_runtime

        colab_runtime.unassign()
        return {"attempted": True, "unassigned": True, "reason": "colab_runtime_unassigned"}
    except Exception as exc:
        return {
            "attempted": True,
            "unassigned": False,
            "reason": f"colab_runtime_unavailable:{type(exc).__name__}",
        }


VALID_SUITES: tuple[str, ...] = ("champions", "full_tfm_ablation", "baselines_only", "rl_only")
VALID_MODES: tuple[str, ...] = ("cli", "notebook", "tmux", "nohup")
VALID_STOP_MODES: tuple[str, ...] = ("adaptive_learning", "fixed")


@dataclass
class RelayConfig:
    campaign_id: str
    hardware: str
    market: str
    families: str
    stage: str
    seeds: str
    epochs: int
    mps_workers: int
    rl_updates: int
    cert_boot: int
    ccu_budget: int
    include_3mem: bool
    drive_root: Path
    work_root: Path
    manifest_path: Path
    launcher_path: Path
    hardware_config_path: Path | None
    relay_hours: float
    grace_seconds: float
    sync_interval_minutes: float
    min_free_ssd_gib: float
    auto_unassign: bool
    gcs_bucket: str
    rclone_remote: str
    dry_run: bool
    require_gpu: bool
    python_bin: str
    suite: str = "champions"
    mode: str = "cli"
    stop_mode: str = "adaptive_learning"
    min_epochs: int = 4
    max_epochs: int = 60
    patience: int = 4
    warmdown_epochs: int = 3
    enable_jepa_pretrain: bool = False
    enable_negative_aware: bool = True
    enable_autosize: bool = False
    worker_cmd_override: tuple[str, ...] = ()


def build_launcher_command(
    cfg: RelayConfig,
    *,
    local_materialization_dir: Path,
    local_run_dir: Path,
    stage_override: str | None = None,
    include_3mem_override: bool | None = None,
    manifest_override: Path | None = None,
    enable_negative_aware_override: bool | None = None,
) -> list[str]:
    if cfg.worker_cmd_override:
        return list(cfg.worker_cmd_override)
    eff_stage = stage_override if stage_override is not None else cfg.stage
    eff_3mem = cfg.include_3mem if include_3mem_override is None else bool(include_3mem_override)
    eff_manifest = cfg.manifest_path if manifest_override is None else manifest_override
    cmd = [
        "bash",
        str(cfg.launcher_path),
        "--hardware",
        cfg.hardware,
        "--market",
        cfg.market,
        "--families",
        cfg.families,
        "--manifest",
        str(eff_manifest),
        "--precision",
        "fp32_strict",
        "--mps-workers",
        str(cfg.mps_workers),
        "--stage",
        eff_stage,
        "--seeds",
        cfg.seeds,
        "--epochs",
        str(cfg.epochs),
        "--stop-mode",
        cfg.stop_mode,
        "--min-epochs",
        str(cfg.min_epochs),
        "--max-epochs",
        str(cfg.max_epochs),
        "--patience",
        str(cfg.patience),
        "--warmdown-epochs",
        str(cfg.warmdown_epochs),
        "--rl-updates",
        str(cfg.rl_updates),
        "--cert-boot",
        str(cfg.cert_boot),
        "--ccu-budget",
        str(cfg.ccu_budget),
        "--python-bin",
        cfg.python_bin,
        "--materialization-root",
        str(local_materialization_dir),
        "--output-root",
        str(local_run_dir),
    ]
    if cfg.enable_jepa_pretrain:
        cmd.append("--enable-jepa-pretrain")
    if cfg.enable_autosize:
        cmd.append("--enable-autosize")
    eff_neg_aware = (
        cfg.enable_negative_aware
        if enable_negative_aware_override is None
        else bool(enable_negative_aware_override)
    )
    if eff_neg_aware:
        cmd.append("--enable-negative-aware")
    else:
        cmd.append("--no-enable-negative-aware")
    if eff_3mem:
        cmd.append("--include-3mem")
    if cfg.dry_run:
        cmd.append("--dry-run")
    return cmd


_ALL_TFM_CHAMPION_IDS: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F2_holonic_multiscale",
    "F3_super_champ",
    "F4_super_champ",
    "F4_arsenal32",
    "F5_super_champ",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
    "3MEM_M5_baseline",
    "3MEM_M7_crown",
    "3MEM_M8_super_crown",
)


def write_suite_ablation_manifest(
    dest_path: Path,
    *,
    innovations_on: bool,
) -> Path:
    """Write a pre-2024-sealed manifest that genuinely toggles innovations ON vs OFF in launcher.

    - `innovations_on=False` (`baselines_off`): forces `--mm-arm MM0_base_set_fusion` and
      `wave6a=[]` across ALL 5 families + 3MEM for BOTH US and CN.
    - `innovations_on=True` (`champions_on`): enables verified `#497` per-market multimodal
      arms (`MM1`/`MM2`/`MM3`) and Wave-6A architectural/loss innovations.
    """
    if not innovations_on:
        fam_base = {
            cid: {"mm_arm": "MM0_base_set_fusion", "wave6a": []} for cid in _ALL_TFM_CHAMPION_IDS
        }
        payload: dict[str, Any] = {
            "schema_version": "1.0.0",
            "mode": "baselines_off",
            "max_epoch_day": PRE_2024_EPOCH_DAY_LIMIT - 1,
            "US": {"families": fam_base},
            "CN": {"families": fam_base},
        }
    else:
        us_fams = {
            "F1_super_champ": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_student_t_surprise", "W6_tail_mono_loss"],
            },
            "F2_super_champ": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
            },
            "F2_holonic_multiscale": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F3_super_champ": {
                "mm_arm": "MM2_crossmodal_interact",
                "wave6a": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
            },
            "F4_super_champ": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
            },
            "F4_arsenal32": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F5_super_champ": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F5_apex_holonic": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F5_apex_arsenal32": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "3MEM_M5_baseline": {"mm_arm": "MM2_crossmodal_interact", "wave6a": []},
            "3MEM_M7_crown": {"mm_arm": "MM2_crossmodal_interact", "wave6a": []},
            "3MEM_M8_super_crown": {"mm_arm": "MM3_full_cm_align_drop", "wave6a": []},
        }
        cn_fams = {
            cid: {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": list(spec["wave6a"]),
            }
            for cid, spec in us_fams.items()
        }
        payload = {
            "schema_version": "1.0.0",
            "mode": "champions_on",
            "max_epoch_day": PRE_2024_EPOCH_DAY_LIMIT - 1,
            "US": {"families": us_fams},
            "CN": {"families": cn_fams},
        }
    atomic_write_json(dest_path, payload)
    return dest_path


def build_suite_phases(
    cfg: RelayConfig,
    *,
    local_materialization_dir: Path,
    local_run_dir: Path,
) -> list[tuple[str, dict[str, str], list[str]]]:
    """Resolve `--suite` into ordered isolated execution phases `(name, env_extra, cmd)`."""
    if cfg.suite not in VALID_SUITES:
        raise ValueError(f"Invalid suite {cfg.suite!r}; expected one of {VALID_SUITES}")
    if cfg.worker_cmd_override:
        return [
            (
                cfg.suite,
                {
                    "MARS_TITAN_SUITE": cfg.suite,
                    "MARS_TITAN_INNOVATIONS_MODE": (
                        "off" if cfg.suite == "baselines_only" else "on"
                    ),
                },
                list(cfg.worker_cmd_override),
            )
        ]

    manifest_dir = local_run_dir / "suite_manifests"
    if cfg.suite == "champions":
        return [
            (
                "champions_on",
                {"MARS_TITAN_SUITE": "champions", "MARS_TITAN_INNOVATIONS_MODE": "on"},
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=local_run_dir,
                ),
            )
        ]
    if cfg.suite == "baselines_only":
        base_manifest = write_suite_ablation_manifest(
            manifest_dir / "baselines_off_manifest.json", innovations_on=False
        )
        return [
            (
                "baselines_off",
                {"MARS_TITAN_SUITE": "baselines_only", "MARS_TITAN_INNOVATIONS_MODE": "off"},
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=local_run_dir / "baselines_off",
                    manifest_override=base_manifest,
                    enable_negative_aware_override=False,
                ),
            )
        ]
    if cfg.suite == "rl_only":
        return [
            (
                "rl_wave6b",
                {"MARS_TITAN_SUITE": "rl_only", "MARS_TITAN_INNOVATIONS_MODE": "on"},
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=local_run_dir,
                    stage_override="wave6b_rl",
                ),
            ),
            (
                "rl_certify",
                {"MARS_TITAN_SUITE": "rl_only", "MARS_TITAN_INNOVATIONS_MODE": "on"},
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=local_run_dir,
                    stage_override="certify",
                ),
            ),
        ]
    # full_tfm_ablation: ALL 5 families + 3MEM, BOTH innovations ON & innovations OFF baselines
    champ_manifest = (
        cfg.manifest_path
        if cfg.manifest_path.is_file()
        else write_suite_ablation_manifest(
            manifest_dir / "champions_on_manifest.json", innovations_on=True
        )
    )
    base_manifest = write_suite_ablation_manifest(
        manifest_dir / "baselines_off_manifest.json", innovations_on=False
    )
    return [
        (
            "champions_on",
            {"MARS_TITAN_SUITE": "full_tfm_ablation", "MARS_TITAN_INNOVATIONS_MODE": "on"},
            build_launcher_command(
                cfg,
                local_materialization_dir=local_materialization_dir,
                local_run_dir=local_run_dir / "champions_on",
                include_3mem_override=True,
                manifest_override=champ_manifest,
            ),
        ),
        (
            "baselines_off",
            {"MARS_TITAN_SUITE": "full_tfm_ablation", "MARS_TITAN_INNOVATIONS_MODE": "off"},
            build_launcher_command(
                cfg,
                local_materialization_dir=local_materialization_dir,
                local_run_dir=local_run_dir / "baselines_off",
                include_3mem_override=True,
                manifest_override=base_manifest,
                enable_negative_aware_override=False,
            ),
        ),
    ]


def build_headless_detach_plan(
    raw_argv: Sequence[str],
    *,
    mode: str,
    campaign_id: str,
    work_root: Path,
    python_bin: str,
) -> dict[str, Any]:
    """Build a detached `tmux` or `nohup` shell command for headless Colab CLI / MCP sessions."""
    filtered: list[str] = []
    skip_next = False
    for tok in raw_argv:
        if skip_next:
            skip_next = False
            continue
        if tok == "--mode":
            skip_next = True
            continue
        if tok.startswith("--mode="):
            continue
        filtered.append(tok)
    inner_cmd = [python_bin, str(Path(__file__).resolve()), "--mode", "cli", *filtered]
    log_path = work_root / "runs" / campaign_id / "orchestrator_headless.log"
    sess_name = f"mt_{''.join(c if c.isalnum() or c == '_' else '_' for c in campaign_id)[:28]}"
    use_tmux = mode == "tmux" and shutil.which("tmux") is not None
    quoted_inner = " ".join(shlex.quote(arg) for arg in inner_cmd)
    if use_tmux:
        shell_line = f"{quoted_inner} 2>&1 | tee -a {shlex.quote(str(log_path))}"
        detach_cmd = ["tmux", "new-session", "-d", "-s", sess_name, "bash", "-lc", shell_line]
        attach_hint = f"tmux attach -t {sess_name}"
    else:
        detach_cmd = inner_cmd
        attach_hint = f"tail -f {log_path}"
    return {
        "requested_mode": mode,
        "effective_backend": "tmux" if use_tmux else "nohup",
        "session_name": sess_name,
        "log_path": str(log_path),
        "detach_cmd": detach_cmd,
        "inner_cmd": inner_cmd,
        "attach_hint": attach_hint,
        "tail_hint": f"tail -f {log_path}",
    }


def _terminate_process_group(proc: subprocess.Popen[Any], grace_seconds: float) -> int:
    """Send graceful SIGTERM to process group, wait for barrier flush, escalate if hung."""
    if proc.poll() is not None:
        return int(proc.returncode)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return int(proc.poll() or 0)
    except Exception:
        proc.terminate()

    deadline = time.monotonic() + max(0.2, float(grace_seconds))
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            return int(rc)
        time.sleep(0.05)

    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        proc.kill()
    return int(proc.wait(timeout=5.0))


def run_relay_session(
    cfg: RelayConfig,
    *,
    unassign_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute one complete 22.5h crash-resilient relay session with verified persistence."""
    t_start = time.monotonic()
    hw_cfg = load_hardware_config(cfg.hardware, cfg.hardware_config_path)
    sm_target = str(hw_cfg["target"])
    git_state = detect_git_state(REPO_ROOT)

    # 1. Directory layout (local fast SSD vs persistent Drive)
    local_run_dir = cfg.work_root / "runs" / cfg.campaign_id
    local_staging_dir = cfg.work_root / "staging"
    local_mat_dir = cfg.work_root / "materialization"
    c_key = cache_key_for_commit_arch(git_state["commit"], sm_target)
    local_cache_dir = cfg.work_root / "cache" / c_key
    local_triton_dir = local_cache_dir / "triton"
    local_inductor_dir = local_cache_dir / "inductor"
    local_optuna_journal = cfg.work_root / "optuna" / f"{cfg.campaign_id}_journal.log"

    drive_run_dir = cfg.drive_root / "runs" / cfg.campaign_id
    drive_bundles_dir = cfg.drive_root / "bundles"
    drive_cache_dir = cfg.drive_root / "cache" / c_key
    drive_optuna_journal = cfg.drive_root / "optuna" / f"{cfg.campaign_id}_journal.log"
    drive_resume_path = drive_run_dir / "relay_resume_state.json"

    for d in (
        local_run_dir,
        local_staging_dir,
        local_mat_dir,
        local_triton_dir,
        local_inductor_dir,
        local_optuna_journal.parent,
        drive_run_dir,
        drive_cache_dir,
        drive_optuna_journal.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Determine relay index & already-completed phases from prior Drive state
    relay_index = 1
    completed_phases: list[str] = []
    if drive_resume_path.is_file():
        try:
            prev_state = json.loads(drive_resume_path.read_text(encoding="utf-8"))
            relay_index = int(prev_state.get("next_relay_index", 1))
            if prev_state.get("suite") == cfg.suite and isinstance(
                prev_state.get("completed_phases"), list
            ):
                completed_phases = [str(x) for x in prev_state["completed_phases"]]
        except Exception:
            relay_index = 1
            completed_phases = []

    # 2. Pre-flight SSD, GPU, Strict-FP32 env, and <2024 manifest seal assertions
    free_ssd_gib = check_ssd_headroom(cfg.work_root, min_free_gib=cfg.min_free_ssd_gib)
    runtime_info = probe_gpu_and_runtime(
        expected_target=sm_target,
        require_gpu=cfg.require_gpu and not cfg.dry_run,
    )
    if cfg.manifest_path.is_file():
        assert_pre_2024_seal(load_json_or_gz(cfg.manifest_path), path="manifest")

    sub_env = build_strict_fp32_env(
        hw_cfg,
        triton_cache_dir=local_triton_dir,
        inductor_cache_dir=local_inductor_dir,
        optuna_journal_path=local_optuna_journal,
    )
    verify_strict_fp32_env(sub_env, target=sm_target)

    # 3. Restore prior outputs FIRST (so current relay fingerprint is NEVER overwritten!),
    # plus persistent caches & Optuna journal
    prior_restore = sync_directory_atomic(drive_run_dir, local_run_dir, compute_sha256=False)
    cache_restore = restore_persistent_caches(
        drive_cache_dir=drive_cache_dir,
        local_cache_dir=local_cache_dir,
        drive_optuna_journal=drive_optuna_journal,
        local_optuna_journal=local_optuna_journal,
    )

    # Emit current relay's machine fingerprint JSON (current + per-relay historical archive)
    fingerprint = build_machine_fingerprint(
        campaign_id=cfg.campaign_id,
        relay_index=relay_index,
        hw_cfg=hw_cfg,
        runtime_info=runtime_info,
        git_state=git_state,
        work_root=cfg.work_root,
        drive_root=cfg.drive_root,
        free_ssd_gib=free_ssd_gib,
        env=sub_env,
    )
    atomic_write_json(local_run_dir / "machine_fingerprint.json", fingerprint)
    atomic_write_json(
        local_run_dir / f"machine_fingerprint_relay_{relay_index:03d}.json", fingerprint
    )

    # 4. Stage pre-2024 compressed market bundles Drive -> fast local SSD (FM-8 separated)
    markets = ["US", "CN"] if cfg.market == "ALL" else [cfg.market]
    staging_report = stage_pre2024_bundles_to_ssd(
        drive_bundles_dir=drive_bundles_dir,
        work_staging_dir=local_staging_dir,
        work_materialization_dir=local_mat_dir,
        markets=markets,
        min_free_gib=cfg.min_free_ssd_gib,
    )

    suite_phases = build_suite_phases(
        cfg,
        local_materialization_dir=local_mat_dir,
        local_run_dir=local_run_dir,
    )

    # 5. Start background periodic atomic sync daemon
    sync_daemon = PeriodicAtomicSyncDaemon(
        local_run_dir=local_run_dir,
        drive_run_dir=drive_run_dir,
        local_cache_dir=local_cache_dir,
        drive_cache_dir=drive_cache_dir,
        local_optuna_journal=local_optuna_journal,
        drive_optuna_journal=drive_optuna_journal,
        interval_seconds=cfg.sync_interval_minutes * 60.0,
        campaign_id=cfg.campaign_id,
        gcs_bucket=cfg.gcs_bucket,
        rclone_remote=cfg.rclone_remote,
        dry_run=cfg.dry_run,
    )

    status = "completed"
    child_rc = 0
    interrupted_sig: list[int] = []
    final_sync_report: dict[str, Any] = {"verified_ok": False}

    def _on_signal(signum: int, _frame: Any) -> None:
        interrupted_sig.append(signum)

    old_sigterm = None
    old_sigint = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    if in_main_thread:
        old_sigterm = signal.signal(signal.SIGTERM, _on_signal)
        old_sigint = signal.signal(signal.SIGINT, _on_signal)

    try:
        if cfg.dry_run:
            dry_logs: list[str] = []
            for p_name, p_env_extra, p_cmd in suite_phases:
                phase_env = dict(sub_env)
                phase_env.update(p_env_extra)
                proc = subprocess.run(
                    p_cmd,
                    env=phase_env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                child_rc = int(proc.returncode)
                dry_logs.append(
                    f"=== PHASE {p_name} (rc={child_rc}) ===\n"
                    + proc.stdout
                    + ("\n--- STDERR ---\n" + proc.stderr if proc.stderr else "")
                )
                if child_rc != 0:
                    status = "dry_run_failed"
                    break
            else:
                status = "dry_run_ok"
            (local_run_dir / "dry_run_launcher.log").write_text(
                "\n".join(dry_logs), encoding="utf-8"
            )
        else:
            sync_daemon.start()
            relay_budget_sec = max(0.2, float(cfg.relay_hours) * 3600.0)
            for p_name, p_env_extra, p_cmd in suite_phases:
                if p_name in completed_phases:
                    continue
                phase_env = dict(sub_env)
                phase_env.update(p_env_extra)
                worker_log_path = local_run_dir / f"relay_{relay_index:03d}_{p_name}.log"
                with worker_log_path.open("wb") as log_fh:
                    proc = subprocess.Popen(
                        p_cmd,
                        env=phase_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    phase_done = False
                    while True:
                        rc_now = proc.poll()
                        if rc_now is not None:
                            child_rc = int(rc_now)
                            if child_rc == 0:
                                completed_phases.append(p_name)
                                phase_done = True
                            else:
                                status = "failed"
                            break
                        if interrupted_sig:
                            child_rc = _terminate_process_group(proc, cfg.grace_seconds)
                            status = "interrupted"
                            break
                        if (time.monotonic() - t_start) >= relay_budget_sec:
                            child_rc = _terminate_process_group(proc, cfg.grace_seconds)
                            status = "relay_timeout"
                            break
                        time.sleep(0.05)
                if not phase_done:
                    break
    finally:
        sync_daemon.stop()
        if in_main_thread and old_sigterm is not None and old_sigint is not None:
            signal.signal(signal.SIGTERM, old_sigterm)
            signal.signal(signal.SIGINT, old_sigint)

        # Final verified SHA-256 atomic sync BEFORE writing resume state & unassigning
        final_sync_report = sync_daemon.sync_once(verify_sha256=True, tag="final")

        resume_state: dict[str, Any] = {
            "schema_version": "1.0.0",
            "updated_utc": utc_now_iso(),
            "campaign_id": cfg.campaign_id,
            "hardware": cfg.hardware,
            "target": sm_target,
            "suite": cfg.suite,
            "mode": cfg.mode,
            "stop_mode": cfg.stop_mode,
            "min_epochs": int(cfg.min_epochs),
            "max_epochs": int(cfg.max_epochs),
            "patience": int(cfg.patience),
            "warmdown_epochs": int(cfg.warmdown_epochs),
            "enable_jepa_pretrain": bool(cfg.enable_jepa_pretrain),
            "relay_index": relay_index,
            "next_relay_index": relay_index + 1,
            "status": status,
            "child_returncode": child_rc,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "cache_key": c_key,
            "planned_phases": [p[0] for p in suite_phases],
            "completed_phases": completed_phases,
            "prior_restore_copied": int(prior_restore["copied"]),
            "cache_restore": cache_restore,
            "staging_report": staging_report,
            "periodic_sync_count": int(sync_daemon.sync_count),
            "final_sync_verified": bool(final_sync_report.get("verified_ok", False)),
            "export_manifest_sha256": str(final_sync_report.get("export_manifest_sha256", "")),
            "final_sync_mismatches": list(final_sync_report.get("mismatches", [])),
            "launcher_commands": {p[0]: p[2] for p in suite_phases},
        }
        atomic_write_json(local_run_dir / "relay_resume_state.json", resume_state)
        atomic_write_json(drive_resume_path, resume_state)

    unassign_res = maybe_auto_unassign(
        auto_unassign=cfg.auto_unassign and not cfg.dry_run,
        final_sync_verified=bool(final_sync_report.get("verified_ok", False)),
        unassign_fn=unassign_fn,
    )
    resume_state["auto_unassign"] = unassign_res
    atomic_write_json(local_run_dir / "relay_resume_state.json", resume_state)
    atomic_write_json(drive_resume_path, resume_state)
    return resume_state


# ---------------------------------------------------------------------------
# 7. Self-Contained CPU-Only `--smoke-local` End-to-End Test Harness
# ---------------------------------------------------------------------------


def run_smoke_local(python_bin: str = sys.executable) -> dict[str, Any]:
    """Run full end-to-end staging + cache + periodic sync + SHA-256 verification locally."""
    with tempfile.TemporaryDirectory(prefix="mars_titan_colab_smoke_") as tmp_s:
        tmp = Path(tmp_s)
        drive_root = tmp / "drive_mirror"
        work_root = tmp / "ssd_work"
        bundles_dir = drive_root / "bundles"
        bundles_dir.mkdir(parents=True, exist_ok=True)

        # Create synthetic pre-2024 US & CN compressed bundles with valid seal metadata
        for mkt, max_day in (("US", 19721), ("CN", 19720)):
            src_m = tmp / f"raw_{mkt}"
            src_m.mkdir(parents=True, exist_ok=True)
            (src_m / "seal_meta.json").write_text(
                json.dumps({"market": mkt, "max_epoch_day": max_day, "max_date": "2023-12-29"}),
                encoding="utf-8",
            )
            (src_m / "shard_00.bin").write_bytes(f"pre2024-{mkt}-payload".encode())
            arc_p = bundles_dir / f"{mkt}_pre2024.tar.gz"
            with tarfile.open(arc_p, "w:gz") as tf:
                tf.add(src_m / "seal_meta.json", arcname="seal_meta.json")
                tf.add(src_m / "shard_00.bin", arcname="shard_00.bin")

        # Seed existing Optuna journal & native cache on Drive
        cid = "smoke_local_rtx_pro_6000"
        drive_optuna = drive_root / "optuna" / f"{cid}_journal.log"
        drive_optuna.parent.mkdir(parents=True, exist_ok=True)
        drive_optuna.write_text('{"op_code": 0, "study": "smoke"}\n', encoding="utf-8")

        # Stub worker simulating checkpoints, .npz, .jsonl.gz, certification JSON, & Optuna append
        out_run_dir = work_root / "runs" / cid
        stub_code = (
            "import gzip, json, os, time\n"
            "from pathlib import Path\n"
            "out = Path(os.environ['SMOKE_OUT_DIR'])\n"
            "(out / 'US' / 'preds_npz').mkdir(parents=True, exist_ok=True)\n"
            "(out / 'US' / 'certification').mkdir(parents=True, exist_ok=True)\n"
            "(out / 'US' / 'model_f5.pt').write_bytes(b'FP32_WEIGHTS_SMOKE')\n"
            "(out / 'US' / 'preds_npz' / 's6_US_F5.npz').write_bytes(b'NPZ_SMOKE_PAYLOAD')\n"
            "with gzip.open(out / 'US' / 'trace.jsonl.gz', 'wt') as gz:\n"
            "    gz.write(json.dumps({'rank_ic': 0.083, 'max_epoch_day': 19721}) + '\\n')\n"
            "(out / 'US' / 'certification' / 'cert_14gate.json').write_text("
            "json.dumps({'passed': 14, 'max_epoch_day': 19721}), encoding='utf-8')\n"
            "j = Path(os.environ['MARS_TITAN_OPTUNA_JOURNAL'])\n"
            "with j.open('a', encoding='utf-8') as fh:\n"
            "    fh.write(json.dumps({'op_code': 1, 'trial': 1}) + '\\n')\n"
            "tc = Path(os.environ['TRITON_CACHE_DIR'])\n"
            "(tc / 'k4_sm120.cubin').write_bytes(b'CUBIN_SM120_SMOKE')\n"
            "time.sleep(0.15)\n"
            "print('SMOKE_WORKER_DONE', flush=True)\n"
        )
        os.environ["SMOKE_OUT_DIR"] = str(out_run_dir)
        try:
            unassigned_flag: list[bool] = []
            cfg = RelayConfig(
                campaign_id=cid,
                hardware="rtx_pro_6000",
                market="ALL",
                families="all",
                stage="all",
                seeds="42",
                epochs=1,
                mps_workers=5,
                rl_updates=16,
                cert_boot=100,
                ccu_budget=2000,
                include_3mem=False,
                drive_root=drive_root,
                work_root=work_root,
                manifest_path=REPO_ROOT / "docs/research/rtx_pro_6000_champions_manifest.json.gz",
                launcher_path=DEFAULT_LAUNCHER,
                hardware_config_path=DEFAULT_RTX_CONFIG,
                relay_hours=1.0,
                grace_seconds=5.0,
                sync_interval_minutes=0.001,
                min_free_ssd_gib=0.01,
                auto_unassign=True,
                gcs_bucket="",
                rclone_remote="",
                dry_run=False,
                require_gpu=False,
                python_bin=python_bin,
                worker_cmd_override=(python_bin, "-c", stub_code),
            )
            res = run_relay_session(cfg, unassign_fn=lambda: unassigned_flag.append(True))
        finally:
            os.environ.pop("SMOKE_OUT_DIR", None)

        # Clean unpacked shards and confirm headroom
        clean_res = cleanup_finished_shards(
            [work_root / "materialization" / "US", work_root / "materialization" / "CN"],
            work_root=work_root,
            min_free_gib=0.01,
        )
        res["shard_cleanup"] = clean_res
        res["smoke_unassigned_callback"] = len(unassigned_flag) == 1
        if (
            res["status"] != "completed"
            or not res["final_sync_verified"]
            or not res["smoke_unassigned_callback"]
        ):
            raise RuntimeError(f"Smoke-local validation failed: {res}")
        return res


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="MARS-TITAN 22.5h Crash-Resilient Colab G4 (RTX PRO 6000) Relay Orchestrator"
    )
    p.add_argument("--campaign-id", default="mars_titan_rtx_pro_6000_fp32")
    p.add_argument("--mode", choices=VALID_MODES, default="cli")
    p.add_argument("--suite", choices=VALID_SUITES, default="champions")
    p.add_argument("--hardware", choices=("rtx_pro_6000", "dgx_gb10"), default="rtx_pro_6000")
    p.add_argument("--hardware-config", type=Path, default=None)
    p.add_argument("--market", choices=("US", "CN", "ALL"), default="ALL")
    p.add_argument("--families", default="all")
    p.add_argument(
        "--stage",
        choices=("enrich_d3", "full_dataset_autosize", "train_5fam", "wave6b_rl", "certify", "all"),
        default="all",
    )
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--epochs", type=int, default=0)
    p.add_argument(
        "--stop-mode",
        choices=VALID_STOP_MODES,
        default="adaptive_learning",
        help="Pillar-4 adaptive learning-driven stopping (default) or legacy fixed epochs",
    )
    p.add_argument("--min-epochs", type=int, default=4)
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--warmdown-epochs", type=int, default=3)
    p.add_argument("--enable-jepa-pretrain", action="store_true")
    p.add_argument(
        "--enable-autosize",
        action="store_true",
        help="Run uncapped full-dataset muP autosize + micro-HPO ahead of train_5fam",
    )
    p.add_argument(
        "--enable-negative-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Dual-Polarity Negative-Aware paradigm (auto-OFF in baselines_off)",
    )
    p.add_argument("--mps-workers", type=int, default=5)
    p.add_argument("--rl-updates", type=int, default=400)
    p.add_argument("--cert-boot", type=int, default=2000)
    p.add_argument("--ccu-budget", type=int, default=2000)
    p.add_argument("--include-3mem", action="store_true")
    p.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    p.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    p.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "docs/research/rtx_pro_6000_champions_manifest.json.gz",
    )
    p.add_argument("--launcher", type=Path, default=DEFAULT_LAUNCHER)
    p.add_argument("--relay-hours", type=float, default=22.5)
    p.add_argument("--grace-seconds", type=float, default=300.0)
    p.add_argument("--sync-interval-minutes", type=float, default=5.0)
    p.add_argument("--min-free-ssd-gib", type=float, default=40.0)
    p.add_argument("--auto-unassign", action="store_true")
    p.add_argument("--gcs-bucket", default="")
    p.add_argument("--rclone-remote", default="")
    p.add_argument("--python-bin", default=sys.executable)
    p.add_argument("--no-require-gpu", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--smoke-local", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)
    if args.smoke_local:
        res = run_smoke_local(python_bin=args.python_bin)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.mode in ("tmux", "nohup"):
        plan = build_headless_detach_plan(
            raw_argv,
            mode=str(args.mode),
            campaign_id=str(args.campaign_id),
            work_root=args.work_root,
            python_bin=str(args.python_bin),
        )
        if args.dry_run:
            print(json.dumps({"dry_run_detach": plan}, indent=2, sort_keys=True))
            return 0
        log_p = Path(plan["log_path"])
        log_p.parent.mkdir(parents=True, exist_ok=True)
        if plan["effective_backend"] == "tmux":
            subprocess.run(plan["detach_cmd"], check=True)
            print(json.dumps({"detached": True, **plan}, indent=2, sort_keys=True))
            return 0
        with log_p.open("ab") as fh:
            proc = subprocess.Popen(
                plan["detach_cmd"],
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(json.dumps({"detached": True, "pid": proc.pid, **plan}, indent=2, sort_keys=True))
        return 0

    cfg = RelayConfig(
        campaign_id=str(args.campaign_id),
        hardware=str(args.hardware),
        market=str(args.market),
        families=str(args.families),
        stage=str(args.stage),
        seeds=str(args.seeds),
        epochs=int(args.epochs),
        mps_workers=int(args.mps_workers),
        rl_updates=int(args.rl_updates),
        cert_boot=int(args.cert_boot),
        ccu_budget=int(args.ccu_budget),
        include_3mem=bool(args.include_3mem),
        drive_root=args.drive_root,
        work_root=args.work_root,
        manifest_path=args.manifest,
        launcher_path=args.launcher,
        hardware_config_path=args.hardware_config,
        relay_hours=float(args.relay_hours),
        grace_seconds=float(args.grace_seconds),
        sync_interval_minutes=float(args.sync_interval_minutes),
        min_free_ssd_gib=float(args.min_free_ssd_gib),
        auto_unassign=bool(args.auto_unassign),
        gcs_bucket=str(args.gcs_bucket),
        rclone_remote=str(args.rclone_remote),
        dry_run=bool(args.dry_run),
        require_gpu=not bool(args.no_require_gpu),
        python_bin=str(args.python_bin),
        suite=str(args.suite),
        mode=str(args.mode),
        stop_mode=str(args.stop_mode),
        min_epochs=int(args.min_epochs),
        max_epochs=int(args.max_epochs),
        patience=int(args.patience),
        warmdown_epochs=int(args.warmdown_epochs),
        enable_jepa_pretrain=bool(args.enable_jepa_pretrain),
        enable_negative_aware=bool(args.enable_negative_aware),
        enable_autosize=bool(args.enable_autosize),
    )
    res = run_relay_session(cfg)
    print(json.dumps(asdict(cfg) | {"relay_result": res}, indent=2, sort_keys=True, default=str))
    return 0 if res.get("status") in ("completed", "dry_run_ok", "relay_timeout") else 1


if __name__ == "__main__":
    raise SystemExit(main())
