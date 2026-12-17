#!/usr/bin/env python3
"""22.5-Hour Crash-Resilient Dual-Node Google Colab G4 (RTX PRO 6000 sm_120) Relay Orchestrator.

Wraps `scripts/launch_colab_rtx_pro_6000_mps.sh` with full Colab Pro+ / AI Ultra operational
hardening AND zero-collision simultaneous 2-notebook execution (`--node node_a_us` +
`--node node_b_cn`) so multi-day strict-FP32 campaigns run at near-100% GPU saturation with ZERO
write races, ZERO lost checkpoints, ZERO Drive FUSE random-I/O stalls, and ZERO wasted CCUs:

  1. Zero-Collision Dual-Node Isolation (`--node {node_a_us,node_b_cn,single}`):
     - `node_a_us`: owns FULL US (`2000-2023`, `<2024` sealed) -> writes strictly to
       `<drive_root>/node_a_us/` & `<work_root>/node_a_us/` (own Triton/Inductor cache,
       Optuna `JournalStorage`, checkpoints, `locked_full_dataset_manifest_US.json`,
       `export_manifest.json`, and GCS/rclone prefix `node_a_us/<campaign_id>`).
     - `node_b_cn`: owns FULL CN (`2006-2023`, `<2024` sealed, T+1 + 10 bps stamp duty +
       CSI 300) -> writes strictly to `<drive_root>/node_b_cn/` & `<work_root>/node_b_cn/`
       with ZERO overlapping writable paths vs Node A even on shared Drive or GCS!
     - `single`: backward-compatible single-node layout (`US`, `CN`, or `ALL`).
  2. True Uncapped Learning-Driven Convergence (`--stop-mode adaptive_learning`,
     `--max-epochs-safety 500`): NEVER cuts off a family while `val_composite` improves;
     trains until genuine statistical convergence + WSD warmdown + SWA + best-checkpoint restore,
     automatically resuming across 22.5h relays after ephemeral SSD recycles.
  3. Full Wave-6 / Wave-7 Parity: forwards `--node-id`, `--suite`, `--max-epochs-safety`,
     `--enable-noise-purity`, `--enable-jepa-pretrain`, `--enable-negative-aware`,
     `--enable-wave7-noise-rejection`, `--enable-wave6b-rl`, `--enable-wave6c-post`,
     `--enable-autosize`, `--gross-floor`, and matched baseline `--innovations-off`.
  4. Verified `--merge-nodes` Final PhD Leaderboard Builder: verifies 100% SHA-256 integrity
     of BOTH `node_a_us` and `node_b_cn` `export_manifest.json` files + `<2024` seal + strict
     FM-8 market isolation (NEVER mixes US/CN training weights) and builds unified JSON +
     Markdown leaderboards.
  5. 100% testable CPU-only `--dry-run`, `--smoke-local`, `--estimate-budget`, and
     `--merge-nodes` modes without a Colab runtime.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import gzip
import hashlib
import json
import math
import os
import platform
import re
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
DEFAULT_MAX_EPOCHS_SAFETY = 500
DEFAULT_GROSS_FLOOR = 0.65
DEFAULT_TARGET_VRAM_UTIL = 0.85
DEFAULT_PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True,garbage_collection_threshold:0.6"
SM120_TOTAL_VRAM_GB = 96.0
SM120_MIN_HEADROOM_GB = 12.0
SM120_MAX_PACKED_VRAM_GB = SM120_TOTAL_VRAM_GB - SM120_MIN_HEADROOM_GB  # 84.0 GB safety floor
SM121_TOTAL_UNIFIED_RAM_GB = 121.0
SM121_MAX_PACKED_VRAM_GB = 54.0  # <= 45% of 121 GiB DGX GB10 unified RAM (never evicts OS to swap)
SM121_MIN_HEADROOM_GB = SM121_TOTAL_UNIFIED_RAM_GB - SM121_MAX_PACKED_VRAM_GB  # 67.0 GB OS reserve
ZERO_COPY_STREAMING_VRAM_GB = 0.02  # 8.33 MiB US / 1.66 MiB CN double-buffered
FULL_HISTORY_PRELOAD_GB_BY_VERSION: dict[str, dict[str, float]] = {
    "v8": {"US": 16.0, "CN": 3.8},
    "v9": {"US": 19.5, "CN": 4.5},
    "v10": {"US": 23.0, "CN": 5.3},
    "v10_continuo": {"US": 27.6, "CN": 6.8},
}
FULL_HISTORY_PRELOAD_GB: dict[str, float] = dict(FULL_HISTORY_PRELOAD_GB_BY_VERSION["v9"])
PHYS_DIM_BY_VERSION: dict[str, dict[str, int]] = {
    "v8": {"US": 169, "CN": 169},
    "v9": {"US": 215, "CN": 224},
    "v10": {"US": 253, "CN": 262},
    "v10_continuo": {"US": 253, "CN": 262},
}
ZERO_COPY_DOUBLE_BUF_MIB_BY_VERSION: dict[str, dict[str, float]] = {
    "v8": {"US": 6.88, "CN": 1.32},
    "v9": {"US": 8.33, "CN": 1.66},
    "v10": {"US": 9.80, "CN": 1.94},
    "v10_continuo": {"US": 9.80, "CN": 1.94},
}
SESSIONS_MODERN_PRE2024: dict[str, int] = {"US": 6037, "CN": 4372, "CRYPTO": 2190}
SESSIONS_CENTURY_PRE2000: dict[str, int] = {"US": 19611, "CN": 3234, "CRYPTO": 0}
DEFAULT_MAX_PRE2000_ASSETS = 4213
DEFAULT_MAX_PRE2000_SESSIONS = 1200
VALID_MASTER_DATASET_VERSIONS: tuple[str, ...] = ("v8", "v9", "v10", "v10_continuo")
VALID_DUAL_ERA_MODES: tuple[str, ...] = (
    "single",
    "moderno_2000_2023",
    "continuo_1926_2023",
    "both",
)
LAZY_MEMMAP_HOST_RAM_BASE_GB = 1.8
# Real measured Wave-7I SelectiveCkpt activation reduction (-45.3% => 0.547x activations;
# weights + grads + AdamW states stay 1.0x undiscounted!).
SELECTIVE_CKPT_ACT_FACTOR = 0.547

VALID_NODES: tuple[str, ...] = (
    "single",
    "node_a_us",
    "node_b_cn",
    "node_f1_titans",
    "node_f2_holographic",
    "node_f3_mmarrs",
    "node_f4_cognitive",
    "node_f5_apex_3mem",
)
NODE_MARKET_CONTRACT: dict[str, str | None] = {
    "single": None,
    "node_a_us": "US",
    "node_b_cn": "CN",
    "node_f1_titans": None,
    "node_f2_holographic": None,
    "node_f3_mmarrs": None,
    "node_f4_cognitive": None,
    "node_f5_apex_3mem": None,
}
VALID_SUITES: tuple[str, ...] = ("champions", "full_tfm_ablation", "baselines_only", "rl_only")
VALID_MODES: tuple[str, ...] = ("cli", "notebook", "tmux", "nohup")
VALID_STOP_MODES: tuple[str, ...] = ("adaptive_learning", "fixed")

# Locked Phase-2 CLI contract with `launch_colab_rtx_pro_6000_mps.sh` (#586+#589+Wave-7F/7H/8E/11)
WAVE7_LOCKED_LAUNCHER_FLAGS: frozenset[str] = frozenset(
    {
        "--node-id",
        "--suite",
        "--max-epochs-safety",
        "--enable-noise-purity",
        "--no-enable-noise-purity",
        "--enable-wave7-noise-rejection",
        "--no-enable-wave7-noise-rejection",
        "--enable-interloop",
        "--no-enable-interloop",
        "--enable-consciousness",
        "--no-enable-consciousness",
        "--enable-riemannian-gauge",
        "--no-enable-riemannian-gauge",
        "--enable-apex-synthesis",
        "--no-enable-apex-synthesis",
        "--enable-completedp",
        "--no-enable-completedp",
        "--enable-10tf-fusion",
        "--no-enable-10tf-fusion",
        "--enable-obsessive-quant-toolkit",
        "--no-enable-obsessive-quant-toolkit",
        "--enable-wave6b-rl",
        "--no-enable-wave6b-rl",
        "--enable-wave6c-post",
        "--no-enable-wave6c-post",
        "--master-v8-dir",
        "--master-dataset-version",
        "--max-pre2000-assets",
        "--max-pre2000-sessions",
        "--dual-era-mode",
        "--gross-floor",
        "--innovations-off",
        "--gpu-preload-sessions",
        "--target-vram-util",
    }
)


def introspect_launcher_flags(launcher_path: Path) -> set[str]:
    """Parse `--flag` CLI options (incl. `|` aliases) in `launch_colab_rtx_pro_6000_mps.sh`."""
    if not launcher_path.is_file():
        return set()
    txt = launcher_path.read_text(encoding="utf-8")
    flags: set[str] = set()
    for pat_group in re.findall(
        r"^\s*(--[a-z0-9-]+(?:\|--[a-z0-9-]+)*)\)", txt, flags=re.MULTILINE
    ):
        for tok in pat_group.split("|"):
            t = tok.strip()
            if t.startswith("--"):
                flags.add(t)
    return flags


def check_launcher_cli_parity(
    launcher_path: Path = DEFAULT_LAUNCHER,
    stage6_path: Path | None = None,
) -> dict[str, Any]:
    """Audit CLI flag parity between orchestrator locked Wave-7/8 contract, launcher, & Stage-6."""
    supported = introspect_launcher_flags(launcher_path)
    missing_launcher = sorted(WAVE7_LOCKED_LAUNCHER_FLAGS - supported)
    s6_p = (
        stage6_path
        if stage6_path is not None
        else (REPO_ROOT / "scripts" / "train_and_certify_5families_fp32.py")
    )
    s6_required = (
        "--stop-mode",
        "--max-epochs-safety",
        "--node-id",
        "--gross-floor",
        "--enable-wave7-noise-rejection",
        "--enable-interloop",
        "--enable-consciousness",
        "--enable-riemannian-gauge",
        "--enable-apex-synthesis",
        "--enable-completedp",
        "--enable-10tf-fusion",
        "--enable-obsessive-quant-toolkit",
        "--master-v8-dir",
        "--enable-jepa-pretrain",
        "--enable-negative-aware",
        "--enable-wave6b-rl",
        "--enable-wave6c-post",
        "--innovations-off",
        "--gpu-preload-sessions",
        "--artifact-dir",
    )
    s6_txt = s6_p.read_text(encoding="utf-8") if s6_p.is_file() else ""
    missing_s6 = [f for f in s6_required if f not in s6_txt]
    return {
        "launcher_path": str(launcher_path),
        "launcher_supported_count": len(supported),
        "wave7_contract_flags": sorted(WAVE7_LOCKED_LAUNCHER_FLAGS),
        "missing_in_launcher": missing_launcher,
        "launcher_full_wave7_parity": len(missing_launcher) == 0,
        "missing_in_stage6": missing_s6,
        "stage6_full_wave7_parity": len(missing_s6) == 0,
    }


# Suffixes/files explicitly mirrored back to Drive (plus any file inside run_output_dir)
_EXCLUDE_SYNC_SUFFIXES = (".tmp", ".part", ".lock")
_EXCLUDE_DIR_NAMES = ("__pycache__", "mps_runtime")
# Control metadata written atomically after payload hashing (excluded to avoid circular SHA drift)
_CONTROL_METADATA_FILES = frozenset({"export_manifest.json", "relay_resume_state.json"})

_FORBIDDEN_NOTEBOOK_SECRETS: tuple[str, ...] = (
    "sk-",
    "AIza",
    "ghp_",
    "github_pat_",
    "BEGIN PRIVATE KEY",
    "AWS_SECRET_ACCESS_KEY=",
    "HF_TOKEN=hf_",
)
_FORBIDDEN_NOTEBOOK_PATHS: tuple[str, ...] = (
    "/home/",
    "/home/gpic/",
    "/home/gonzalo/",
    "scratch/phase2_lab",
    "scratch/carbon_swarm",
    "/scratch/",
)
_FORBIDDEN_NOTEBOOK_CODE: tuple[str, ...] = (
    "class MMARRS",
    "class MarsTitan",
)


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


# ---------------------------------------------------------------------------
# 1B. Zero-Collision Dual-Node Layout & FM-8 Market Isolation Contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NodeIsolationLayout:
    """Complete isolated writable & read-only path layout for one Colab node."""

    node: str
    effective_market: str
    campaign_id: str
    cache_key: str
    drive_node_root: Path
    drive_run_dir: Path
    drive_bundles_dir: Path
    drive_cache_dir: Path
    drive_optuna_journal: Path
    drive_resume_path: Path
    drive_export_manifest: Path
    drive_node_export_manifest: Path
    drive_locked_manifest: Path | None
    local_node_root: Path
    local_run_dir: Path
    local_staging_dir: Path
    local_mat_dir: Path
    local_cache_dir: Path
    local_triton_dir: Path
    local_inductor_dir: Path
    local_optuna_journal: Path
    remote_subpath: str
    drive_master_v8_dir: Path
    drive_master_v9_dir: Path
    drive_master_v10_modern_dir: Path
    drive_master_v10_continuo_dir: Path
    drive_master_v8_cache_dir: Path

    def writable_paths(self) -> tuple[Path, ...]:
        paths: list[Path] = [
            self.drive_node_root,
            self.drive_run_dir,
            self.drive_cache_dir,
            self.drive_optuna_journal,
            self.drive_resume_path,
            self.drive_export_manifest,
            self.drive_node_export_manifest,
            self.drive_master_v8_dir,
            self.drive_master_v9_dir,
            self.drive_master_v10_modern_dir,
            self.drive_master_v10_continuo_dir,
            self.drive_master_v8_cache_dir,
            self.local_node_root,
            self.local_run_dir,
            self.local_staging_dir,
            self.local_mat_dir,
            self.local_cache_dir,
            self.local_triton_dir,
            self.local_inductor_dir,
            self.local_optuna_journal,
        ]
        if self.drive_locked_manifest is not None:
            paths.append(self.drive_locked_manifest)
        return tuple(paths)


def resolve_effective_market(node: str, market: str) -> str:
    """Enforce FM-8 node-market binding (`node_a_us` -> US only, `node_b_cn` -> CN only)."""
    if node not in VALID_NODES:
        raise ValueError(f"Invalid --node {node!r}; expected one of {VALID_NODES}")
    mkt_u = str(market).strip().upper()
    if mkt_u not in ("US", "CN", "CRYPTO", "ALL"):
        raise ValueError(f"Invalid --market {market!r}; expected US, CN, CRYPTO, or ALL")
    bound = NODE_MARKET_CONTRACT[node]
    if bound is None:
        return mkt_u
    if mkt_u == "ALL" or mkt_u == bound:
        return bound
    raise ValueError(
        f"FM-8 node-market violation: --node {node} owns market {bound} exclusively "
        f"(cannot run market={mkt_u!r})!"
    )


def resolve_node_isolation_layout(
    *,
    drive_root: Path,
    work_root: Path,
    campaign_id: str,
    node: str,
    cache_key: str,
    market: str,
) -> NodeIsolationLayout:
    """Resolve zero-collision Drive, local SSD, cache, Optuna, and remote paths for a node."""
    eff_mkt = resolve_effective_market(node, market)
    if node == "single":
        drive_node_root = drive_root
        local_node_root = work_root
        optuna_fname = f"{campaign_id}_journal.log"
        remote_subpath = campaign_id
    else:
        drive_node_root = drive_root / node
        local_node_root = work_root / node
        optuna_fname = f"{campaign_id}_{node}_journal.log"
        remote_subpath = f"{node}/{campaign_id}"

    drive_run_dir = drive_node_root / "runs" / campaign_id
    drive_cache_dir = drive_node_root / "cache" / cache_key
    drive_optuna_journal = drive_node_root / "optuna" / optuna_fname
    drive_resume_path = drive_run_dir / "relay_resume_state.json"
    drive_export_manifest = drive_run_dir / "export_manifest.json"
    drive_node_export_manifest = (
        drive_node_root / "export_manifest.json" if node != "single" else drive_export_manifest
    )
    drive_locked_manifest = (
        drive_node_root / f"locked_full_dataset_manifest_{eff_mkt}.json"
        if eff_mkt in ("US", "CN")
        else None
    )

    # Read-only bundles lookup: prefer node-local bundles if present, else shared read-only bundles/
    node_bundles = drive_node_root / "bundles"
    drive_bundles_dir = node_bundles if node_bundles.is_dir() else (drive_root / "bundles")

    local_run_dir = local_node_root / "runs" / campaign_id
    local_staging_dir = local_node_root / "staging"
    local_mat_dir = local_node_root / "materialization"
    local_cache_dir = local_node_root / "cache" / cache_key
    local_triton_dir = local_cache_dir / "triton"
    local_inductor_dir = local_cache_dir / "inductor"
    local_optuna_journal = local_node_root / "optuna" / optuna_fname

    return NodeIsolationLayout(
        node=node,
        effective_market=eff_mkt,
        campaign_id=campaign_id,
        cache_key=cache_key,
        drive_node_root=drive_node_root,
        drive_run_dir=drive_run_dir,
        drive_bundles_dir=drive_bundles_dir,
        drive_cache_dir=drive_cache_dir,
        drive_optuna_journal=drive_optuna_journal,
        drive_resume_path=drive_resume_path,
        drive_export_manifest=drive_export_manifest,
        drive_node_export_manifest=drive_node_export_manifest,
        drive_locked_manifest=drive_locked_manifest,
        local_node_root=local_node_root,
        local_run_dir=local_run_dir,
        local_staging_dir=local_staging_dir,
        local_mat_dir=local_mat_dir,
        local_cache_dir=local_cache_dir,
        local_triton_dir=local_triton_dir,
        local_inductor_dir=local_inductor_dir,
        local_optuna_journal=local_optuna_journal,
        remote_subpath=remote_subpath,
        drive_master_v8_dir=drive_node_root / "master_v8",
        drive_master_v9_dir=drive_node_root / "master_v9",
        drive_master_v10_modern_dir=drive_node_root / "dataset_v10_moderno_2000_2023",
        drive_master_v10_continuo_dir=drive_node_root / "dataset_v10_continuo_1926_2023",
        drive_master_v8_cache_dir=drive_node_root / "master_v8_cache",
    )


def _paths_overlap(p1: Path, p2: Path) -> bool:
    r1 = p1.resolve(strict=False)
    r2 = p2.resolve(strict=False)
    return r1 == r2 or r1 in r2.parents or r2 in r1.parents


def assert_dual_node_zero_collision(
    layout_a: NodeIsolationLayout,
    layout_b: NodeIsolationLayout,
) -> dict[str, Any]:
    """Programmatically prove ZERO overlapping writable paths or markets between Node A & B."""
    if layout_a.node != "node_a_us" or layout_a.effective_market != "US":
        raise ValueError(
            f"Node A must be node_a_us/US, got {layout_a.node}/{layout_a.effective_market}"
        )
    if layout_b.node != "node_b_cn" or layout_b.effective_market != "CN":
        raise ValueError(
            f"Node B must be node_b_cn/CN, got {layout_b.node}/{layout_b.effective_market}"
        )
    collisions: list[str] = []
    for pa in layout_a.writable_paths():
        for pb in layout_b.writable_paths():
            if _paths_overlap(pa, pb):
                collisions.append(f"{pa} <-> {pb}")
    if layout_a.remote_subpath.rstrip("/") == layout_b.remote_subpath.rstrip("/"):
        collisions.append(f"remote:{layout_a.remote_subpath}")
    if collisions:
        raise RuntimeError(f"Dual-node write collision detected: {collisions}")
    return {
        "zero_collision_verified": True,
        "node_a_root": str(layout_a.drive_node_root),
        "node_b_root": str(layout_b.drive_node_root),
        "node_a_paths_checked": len(layout_a.writable_paths()),
        "node_b_paths_checked": len(layout_b.writable_paths()),
        "remote_a": layout_a.remote_subpath,
        "remote_b": layout_b.remote_subpath,
    }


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

    # Enforce strict FP32 and pre-2024 seal invariants at config load time
    prec = cfg.get("precision", {})
    if prec.get("mode") != "fp32_strict" or prec.get("allow_tf32") is not False:
        raise ValueError(f"Hardware config {cfg_p} violates strict FP32 default!")
    if prec.get("autocast") is not False:
        raise ValueError(f"Hardware config {cfg_p} must disable autocast!")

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
    node_id: str = "single",
) -> dict[str, str]:
    """Build and verify a strict-FP32, zero-fragmentation VMM subprocess environment."""
    src_env = os.environ if base_env is None else base_env
    env = dict(src_env)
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
    env["MARS_TITAN_NODE_ID"] = str(node_id)
    env["CUDA_MODULE_LOADING"] = "LAZY"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    # Wave-9G: Zero-fragmentation CUDA VMM allocator default across BOTH sm_120 and sm_121
    # (native expandable_segments + gc_threshold=0.6 eliminates 106 GiB variable-N_t cache bloat!).
    caller_alloc = str(src_env.get("PYTORCH_CUDA_ALLOC_CONF", "")).strip()
    if caller_alloc and "expandable_segments:true" in caller_alloc.lower():
        env["PYTORCH_CUDA_ALLOC_CONF"] = caller_alloc
    else:
        env["PYTORCH_CUDA_ALLOC_CONF"] = DEFAULT_PYTORCH_CUDA_ALLOC_CONF

    src_str = str(REPO_ROOT / "src")
    cur_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_str}:{cur_pp}" if cur_pp else src_str

    if triton_cache_dir is not None:
        env["TRITON_CACHE_DIR"] = str(triton_cache_dir)
    if inductor_cache_dir is not None:
        env["TORCHINDUCTOR_CACHE_DIR"] = str(inductor_cache_dir)
    if optuna_journal_path is not None:
        env["MARS_TITAN_OPTUNA_JOURNAL"] = str(optuna_journal_path)
    # Defense-in-depth: strip inherited multimodal & century dataset env pointers so ambient
    # shell vars NEVER leak into baselines_off or --innovations-off phases!
    env.pop("MARS_TITAN_EXTERNAL_MULTIMODAL_DIR", None)
    env.pop("MARS_TITAN_MASTER_V8_DIR", None)
    env.pop("MARS_TITAN_MASTER_DATASET_VERSION", None)
    env.pop("MARS_TITAN_DUAL_ERA_MODE", None)
    env.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)
    env.pop("MARS_TITAN_MAX_PRE2000_SESSIONS", None)
    return env


def verify_strict_fp32_env(env: Mapping[str, str], *, target: str) -> None:
    """Assert strict FP32 and Wave-9G zero-fragmentation allocator invariants on an env."""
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
    alloc_val = str(env.get("PYTORCH_CUDA_ALLOC_CONF", "")).lower()
    if target in ("sm_120", "sm_121") and "expandable_segments:true" not in alloc_val:
        raise RuntimeError(
            f"{target} allocator violation: expandable_segments:True is required in "
            f"PYTORCH_CUDA_ALLOC_CONF to prevent variable-N fragmentation (got {alloc_val!r})!"
        )


# ---------------------------------------------------------------------------
# 2. Pre-Flight Probe, CCU/Wall-Time Estimator & Machine Fingerprint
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
    min_vram_gb: float = 0.0,
) -> dict[str, Any]:
    """Probe Python/PyTorch/Triton/CUDA & verify target SM capability + VRAM when GPU required."""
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
        "allow_tf32_matmul": False,
        "allow_tf32_cudnn": False,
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
            info["allow_tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
            info["allow_tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)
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
        if min_vram_gb > 0.0 and float(info["total_vram_gb"]) < float(min_vram_gb):
            raise RuntimeError(
                f"Insufficient GPU VRAM: detected {info['total_vram_gb']} GB < "
                f"{min_vram_gb:.1f} GB required for {expected_target}"
            )
    return info


def compute_sm120_vram_packing_plan(
    *,
    hardware: str = "rtx_pro_6000",
    market: str = "US",
    hidden_dim: int = 512,
    requested_mps_workers: int = 5,
    target_vram_util: float = DEFAULT_TARGET_VRAM_UTIL,
    gpu_preload_sessions: bool = True,
    n_assets_override: int | None = None,
    backbone_layers: int = 4,
    gradient_checkpointing: bool | None = None,
    dataset_version: str = "v9",
    phys_dim_override: int | None = None,
    use_lazy_memmap_host: bool = True,
) -> dict[str, Any]:
    """Zero-OOM VRAM + Host-RAM packing guard for 96 GB `sm_120` & 121 GiB unified `sm_121`.

    Explicitly budgets:
      (a) Per-worker strict-FP32 `O(D^2)` + `O(phys_dim * D)` weights + AdamW states +
          `O(N_full * D * L)` + `O(N_full * phys_dim)` activations (discounting ONLY activations
          by real measured Wave-7I `0.547x` when `gradient_checkpointing=True`, NEVER weights or
          when checkpointing is OFF!);
      (b) Per-worker `--gpu-preload-sessions` resident VRAM multiplied by `W` (`W * preload_gb`!),
          defaulting to Master v9 (`19.5 GB` US / `4.5 GB` CN vs `16.0 / 3.8 GB` v8) and
          `0.02 GB` (`8.33 MiB` US / `1.66 MiB` CN double-buffered) under `ZeroCopySessionStore`;
      (c) Explicit per-worker and aggregate Host-RAM budget (`est_total_host_ram_gb`) separating
          `LazyMemmapSessionSequence` (~`1.8 GB`/worker + CPU state dict) vs eager preload
          (~`20 GB`/worker US v9);
      (d) Unified-memory `dgx_gb10` (`sm_121`) anti-freeze guard: strictly `W = 1`,
          `gpu_preload_sessions = False`, `max_allowed_vram_gb <= 54.0 GB` (reserving `>= 67 GiB`
          for Linux desktop/OS), and auto `gradient_checkpointing = True` for `US D >= 256`!
    """
    if (
        isinstance(target_vram_util, bool)
        or not math.isfinite(float(target_vram_util))
        or not (0.30 <= float(target_vram_util) <= 0.90)
    ):
        raise ValueError(
            f"target_vram_util must be finite in [0.30, 0.90], got {target_vram_util!r}"
        )
    ver = str(dataset_version).strip().lower()
    if ver not in FULL_HISTORY_PRELOAD_GB_BY_VERSION:
        raise ValueError(
            f"dataset_version must be one of {VALID_MASTER_DATASET_VERSIONS}, "
            f"got {dataset_version!r}"
        )

    is_gb10 = str(hardware).strip().lower() == "dgx_gb10"
    if is_gb10:
        total_vram_gb = SM121_TOTAL_UNIFIED_RAM_GB
        min_headroom_gb = SM121_MIN_HEADROOM_GB
        # Hard 54.0 GB unified-memory cap (<= 45% of 121 GiB) so CUDA can NEVER evict OS to swap
        max_allowed_gb = min(SM121_MAX_PACKED_VRAM_GB, total_vram_gb * float(target_vram_util))
        max_workers_cap = 1
    else:
        total_vram_gb = SM120_TOTAL_VRAM_GB
        min_headroom_gb = SM120_MIN_HEADROOM_GB
        # 12 GB safety floor on 96 GB RTX PRO 6000 -> strictly <= 84.0 GB
        max_allowed_gb = min(SM120_MAX_PACKED_VRAM_GB, total_vram_gb * float(target_vram_util))
        max_workers_cap = 8

    mkt_u = market.strip().upper()
    is_cn = mkt_u == "CN"
    is_crypto = mkt_u == "CRYPTO"
    is_small_mkt = is_cn or is_crypto
    mkt_key = "CN" if is_small_mkt else "US"
    default_assets = 250 if is_crypto else (810 if is_cn else 4213)
    n_assets = int(n_assets_override) if n_assets_override is not None else default_assets
    d_val = max(128, int(hidden_dim))
    n_layers = max(1, int(backbone_layers))
    phys_dim = (
        max(1, int(phys_dim_override))
        if phys_dim_override is not None
        else PHYS_DIM_BY_VERSION[ver][mkt_key]
    )
    req_w_orig = max(1, int(requested_mps_workers))
    req_w = max(1, min(max_workers_cap, req_w_orig))

    # (a) Strict-FP32 per-worker O(D^2)+O(phys_dim*D) weights+AdamW + O(N*D*L)+O(N*phys_dim) acts
    input_proj_params = 12.0 * float(phys_dim) * float(d_val)
    params_count = 48.0 * float(n_layers) * float(d_val * d_val) + input_proj_params + 8.0e6
    weights_and_opt_gb = (4.0 * 4.0 * params_count) / float(1024**3)  # param+grad+m+v in FP32
    model_cpu_sd_gb = (4.0 * params_count) / float(1024**3)
    input_act_gb = (float(n_assets) * float(phys_dim) * 16.0 * 4.0) / float(1024**3)
    act_no_ckpt_gb = (float(n_assets) * float(d_val) * float(n_layers) * 240.0 * 4.0) / float(
        1024**3
    ) + input_act_gb
    cuda_ctx_gb = 2.0

    def _worker_vram(use_grad_ckpt: bool) -> float:
        # Discount ONLY activations when gradient_checkpointing=True (Wave-7I 0.547x);
        # NEVER discount weights or AdamW states!
        act_gb = act_no_ckpt_gb * (SELECTIVE_CKPT_ACT_FACTOR if use_grad_ckpt else 1.0)
        return (cuda_ctx_gb + weights_and_opt_gb + act_gb) * 1.25

    # (b) Per-process full pre-2024 enriched dataset GPU-resident preload footprint (v9 vs v8)
    # Each of the W forked MPS worker OS processes allocates its own preload copy => W * preload!
    base_preload_gb = 2.2 if is_crypto else FULL_HISTORY_PRELOAD_GB_BY_VERSION[ver][mkt_key]
    full_preload_gb = (
        base_preload_gb if is_small_mkt else (base_preload_gb * max(1.0, float(n_assets) / 4213.0))
    )
    raw_preload_per_worker_gb = (
        full_preload_gb if gpu_preload_sessions else ZERO_COPY_STREAMING_VRAM_GB
    )
    raw_worker_gb = _worker_vram(use_grad_ckpt=False)
    raw_requested_gb = req_w_orig * (raw_preload_per_worker_gb + raw_worker_gb)

    # 3-step zero-OOM auto-fallback (#598 + #661 P0-2 + Wave-9G GB10 unified-memory guard):
    # (ii) Checkpointing policy: if explicitly specified, respect caller (NEVER silently apply
    #      discount when gradient_checkpointing=False!); if auto (None), enable for D >= 768,
    #      sm_121 US D >= 256, or whenever W * raw_worker_gb alone exceeds max_allowed_gb.
    if gradient_checkpointing is not None:
        eff_grad_ckpt = bool(gradient_checkpointing)
    else:
        eff_grad_ckpt = (
            (d_val >= 768)
            or ((req_w * raw_worker_gb) > max_allowed_gb)
            or (is_gb10 and (not is_cn) and d_val >= 256)
        )
    eff_worker_gb = _worker_vram(use_grad_ckpt=eff_grad_ckpt)

    # (i) Auto-disable --gpu-preload-sessions -> ZeroCopySessionStore (`0.02 GB`) whenever on
    #     sm_121 unified memory OR W * (preload_vram_gb + worker_vram_gb) > max_allowed_gb!
    eff_preload = bool(gpu_preload_sessions)
    preload_disabled_by_guard = False
    if eff_preload and (is_gb10 or (req_w * (full_preload_gb + eff_worker_gb)) > max_allowed_gb):
        eff_preload = False
        preload_disabled_by_guard = True
    eff_preload_per_worker_gb = full_preload_gb if eff_preload else ZERO_COPY_STREAMING_VRAM_GB

    # (iii) Step down MPS concurrency W until W * (preload_per_worker + worker) <= max_allowed_gb
    per_worker_total_gb = eff_worker_gb + eff_preload_per_worker_gb
    max_safe_workers = max(1, min(max_workers_cap, int(max_allowed_gb // per_worker_total_gb)))
    if not is_cn and not is_gb10 and d_val >= 1536:
        max_safe_workers = min(max_safe_workers, 2 if n_assets <= 4500 else 1)
    elif not is_cn and not is_gb10 and d_val >= 1280:
        max_safe_workers = min(max_safe_workers, 3)
    recommended_workers = max(1, min(req_w, max_safe_workers))
    total_preload_gb = recommended_workers * eff_preload_per_worker_gb
    packed_vram_gb = recommended_workers * per_worker_total_gb
    headroom_gb = total_vram_gb - packed_vram_gb

    # (c) Explicit per-worker & aggregate Host-RAM budget (LazyMemmap ~1.8 GB/w vs Eager ~20 GB/w)
    lazy_per_worker_host_gb = LAZY_MEMMAP_HOST_RAM_BASE_GB + model_cpu_sd_gb
    eager_per_worker_host_gb = LAZY_MEMMAP_HOST_RAM_BASE_GB + full_preload_gb + model_cpu_sd_gb
    host_is_lazy = bool(use_lazy_memmap_host) and (not eff_preload)
    per_worker_host_ram_gb = lazy_per_worker_host_gb if host_is_lazy else eager_per_worker_host_gb
    total_host_ram_gb = recommended_workers * per_worker_host_ram_gb

    return {
        "hardware": hardware,
        "market": mkt_u,
        "dataset_version": ver,
        "phys_dim": int(phys_dim),
        "hidden_dim": d_val,
        "n_assets_full": n_assets,
        "backbone_layers": n_layers,
        "total_vram_gb": total_vram_gb,
        "target_vram_util": round(float(target_vram_util), 4),
        "max_allowed_vram_gb": round(max_allowed_gb, 2),
        "min_headroom_gb": min_headroom_gb,
        "requested_gpu_preload_sessions": bool(gpu_preload_sessions),
        "gpu_preload_sessions": eff_preload,
        "preload_disabled_by_guard": preload_disabled_by_guard,
        "session_streaming_backend": (
            "gpu_resident_preload" if eff_preload else "ZeroCopySessionStore"
        ),
        "zero_copy_double_buf_mib": ZERO_COPY_DOUBLE_BUF_MIB_BY_VERSION[ver][mkt_key],
        "gradient_checkpointing": eff_grad_ckpt,
        "selective_ckpt_act_factor": SELECTIVE_CKPT_ACT_FACTOR,
        "eager_preload_per_worker_gb": round(full_preload_gb, 2),
        "per_worker_preload_vram_gb": round(eff_preload_per_worker_gb, 2),
        "preload_vram_gb": round(total_preload_gb, 2),
        "weights_and_opt_vram_gb": round(weights_and_opt_gb, 2),
        "activations_no_ckpt_vram_gb": round(act_no_ckpt_gb, 2),
        "activations_vram_gb": round(
            act_no_ckpt_gb * (SELECTIVE_CKPT_ACT_FACTOR if eff_grad_ckpt else 1.0), 2
        ),
        "per_worker_vram_gb": round(eff_worker_gb, 2),
        "per_worker_total_vram_gb": round(per_worker_total_gb, 2),
        "raw_unadjusted_vram_gb": round(raw_requested_gb, 2),
        "requested_mps_workers": int(requested_mps_workers),
        "max_safe_mps_workers": int(max_safe_workers),
        "recommended_mps_workers": int(recommended_workers),
        "est_packed_vram_gb": round(packed_vram_gb, 2),
        "est_headroom_gb": round(headroom_gb, 2),
        "host_ram_backend": "LazyMemmapSessionSequence" if host_is_lazy else "eager_host_preload",
        "est_per_worker_host_ram_gb": round(per_worker_host_ram_gb, 2),
        "est_total_host_ram_gb": round(total_host_ram_gb, 2),
        "est_total_host_ram_lazy_gb": round(recommended_workers * lazy_per_worker_host_gb, 2),
        "est_total_host_ram_eager_gb": round(recommended_workers * eager_per_worker_host_gb, 2),
        "max_pre2000_assets_cap": (DEFAULT_MAX_PRE2000_ASSETS if ver == "v10_continuo" else None),
        "within_headroom_guard": (packed_vram_gb <= max_allowed_gb + 1e-6)
        and (headroom_gb >= min_headroom_gb - 1e-6),
    }


def audit_node_artifact_completeness(run_dir: Path, *, market: str) -> dict[str, Any]:
    """Audit archived checkpoints, configs, telemetry logs, canonical `.npz`, and benchmarks."""
    counts = {
        "best_model_pt": 0,
        "swa_model_pt": 0,
        "last_checkpoint_pt": 0,
        "other_pt": 0,
        "config_json": 0,
        "epoch_telemetry_jsonl_gz": 0,
        "canonical_npz": 0,
        "certification_json": 0,
        "brutal_benchmark_json": 0,
        "locked_dataset_manifest": 0,
    }
    if run_dir.is_dir():
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file():
                continue
            n = p.name
            if n == "best_model.pt":
                counts["best_model_pt"] += 1
            elif n == "swa_model.pt":
                counts["swa_model_pt"] += 1
            elif n == "last_checkpoint.pt":
                counts["last_checkpoint_pt"] += 1
            elif n.endswith(".pt"):
                counts["other_pt"] += 1
            elif n == "config.json":
                counts["config_json"] += 1
            elif n == "epoch_telemetry.jsonl.gz" or n.endswith("_telemetry.jsonl.gz"):
                counts["epoch_telemetry_jsonl_gz"] += 1
            elif n.endswith(".npz"):
                counts["canonical_npz"] += 1
            elif n.startswith("stage6_certification_") and n.endswith(".json"):
                counts["certification_json"] += 1
            elif n == f"brutal_benchmark_{market}.json":
                counts["brutal_benchmark_json"] += 1
            elif n == f"locked_full_dataset_manifest_{market}.json":
                counts["locked_dataset_manifest"] += 1
    has_checkpoints = (
        counts["best_model_pt"]
        + counts["swa_model_pt"]
        + counts["last_checkpoint_pt"]
        + counts["other_pt"]
    ) > 0
    has_canonical_npz = counts["canonical_npz"] > 0
    has_certification_json = counts["certification_json"] > 0
    has_brutal_benchmark = counts["brutal_benchmark_json"] > 0
    # C02 fail-closed fix: explicitly compute `"complete"` so 0-prediction / empty run dirs
    # NEVER emit `artifact_complete_ok=True`!
    complete = bool(has_checkpoints and has_canonical_npz and has_certification_json)
    return {
        "market": market,
        "counts": counts,
        "has_checkpoints": has_checkpoints,
        "has_canonical_npz": has_canonical_npz,
        "has_certification_json": has_certification_json,
        "has_brutal_benchmark": has_brutal_benchmark,
        "complete": complete,
    }


def estimate_node_campaign_budget(
    *,
    node: str,
    market: str,
    hardware: str = "rtx_pro_6000",
    suite: str = "full_tfm_ablation",
    families: str = "all",
    stage: str = "all",
    seeds: str = "42,43,44",
    mps_workers: int = 5,
    stop_mode: str = "adaptive_learning",
    min_epochs: int = 4,
    max_epochs_safety: int = DEFAULT_MAX_EPOCHS_SAFETY,
    warmdown_epochs: int = 3,
    include_3mem: bool = True,
    enable_autosize: bool = True,
    enable_jepa_pretrain: bool = False,
    enable_interloop: bool = True,
    enable_consciousness: bool = True,
    enable_riemannian_gauge: bool = True,
    enable_apex_synthesis: bool = True,
    enable_completedp: bool = True,
    enable_10tf_fusion: bool = False,
    enable_obsessive_quant_toolkit: bool = False,
    innovations_off: bool = False,
    relay_hours: float = 22.5,
    ccu_budget: float = 2000.0,
    hidden_dim_nominal: int = 512,
    gpu_preload_sessions: bool = False,
    target_vram_util: float = DEFAULT_TARGET_VRAM_UTIL,
    dataset_version: str = "v9",
    dual_era_mode: str = "single",
    max_pre2000_sessions: int = DEFAULT_MAX_PRE2000_SESSIONS,
    max_pre2000_assets: int = DEFAULT_MAX_PRE2000_ASSETS,
) -> dict[str, Any]:
    """Analytical per-node strict-FP32 wall-time, relay count, VRAM, Host-RAM, and CCU estimator."""
    eff_mkt = resolve_effective_market(node, market)
    ver = str(dataset_version).strip().lower()
    if ver not in VALID_MASTER_DATASET_VERSIONS:
        raise ValueError(
            f"Invalid dataset_version {dataset_version!r}; expected {VALID_MASTER_DATASET_VERSIONS}"
        )
    era_mode = str(dual_era_mode).strip().lower()
    if era_mode not in VALID_DUAL_ERA_MODES:
        raise ValueError(
            f"Invalid dual_era_mode {dual_era_mode!r}; expected {VALID_DUAL_ERA_MODES}"
        )
    markets = ["US", "CN"] if eff_mkt == "ALL" else [eff_mkt]
    hw_target = "sm_121" if hardware == "dgx_gb10" else "sm_120"
    ccu_rate = 13.08 if hw_target == "sm_120" else 0.0
    usable_vram_gb = SM120_MAX_PACKED_VRAM_GB if hw_target == "sm_120" else SM121_MAX_PACKED_VRAM_GB
    base_ms_sess = 42.0 if hw_target == "sm_120" else 135.0
    assets_per_mkt = {"US": 4213, "CN": 810, "CRYPTO": 250}

    # Resolve era schedule (supports single era, moderno_2000_2023, continuo_1926_2023, or both!)
    if era_mode == "both":
        era_specs: list[tuple[str, str]] = [
            ("moderno_2000_2023", "v10"),
            ("continuo_1926_2023", "v10_continuo"),
        ]
        vram_ver = "v10_continuo"
    elif era_mode == "continuo_1926_2023":
        era_specs = [("continuo_1926_2023", "v10_continuo")]
        vram_ver = "v10_continuo"
    elif era_mode == "moderno_2000_2023":
        era_specs = [("moderno_2000_2023", "v10")]
        vram_ver = "v10"
    else:
        era_label = "continuo_1926_2023" if ver == "v10_continuo" else "moderno_2000_2023"
        era_specs = [(era_label, ver)]
        vram_ver = ver

    def _sessions_for_mkt_ver(mkt: str, dver: str) -> int:
        base_s = SESSIONS_MODERN_PRE2024[mkt]
        if dver != "v10_continuo":
            return base_s
        cent_s = SESSIONS_CENTURY_PRE2000[mkt]
        cap_pre = int(max_pre2000_sessions)
        eff_pre = cent_s if cap_pre <= 0 else min(cent_s, cap_pre)
        return base_s + eff_pre

    # Compute exact VRAM + Host-RAM packing plan (NEVER hides OOM via silent min-clamping!)
    primary_vram_mkt = "US" if "US" in markets else markets[0]
    vram_plan = compute_sm120_vram_packing_plan(
        hardware=hardware,
        market=primary_vram_mkt,
        hidden_dim=hidden_dim_nominal,
        requested_mps_workers=mps_workers,
        target_vram_util=target_vram_util,
        gpu_preload_sessions=gpu_preload_sessions,
        dataset_version=vram_ver,
    )
    eff_mps_workers = int(vram_plan["recommended_mps_workers"])

    n_seeds = max(1, len([s for s in str(seeds).split(",") if s.strip()]))
    raw_fams = [f.strip() for f in str(families).split(",") if f.strip()]
    is_all_fams = any(f.lower() == "all" for f in raw_fams)
    base_fam_count = 5 if is_all_fams else max(1, len(raw_fams))
    n_3mem = 3 if (include_3mem or (suite == "full_tfm_ablation" and is_all_fams)) else 0
    # 7 Frontier Variations: F2_holonic_multiscale, F2_holonic_apex, F4_arsenal32,
    # F5_apex_holonic, F5_apex_arsenal32, F5_apex_noise_disentangled, F5_apex_ultimate_sota
    n_frontier = 7 if (is_all_fams and suite == "full_tfm_ablation" and not innovations_off) else 0
    # 5 Wave-7F Interloop Variants across ALL 5 Families: F1_interloop..F5_apex_interloop
    eff_interloop = bool(enable_interloop and not innovations_off)
    n_interloop = 5 if (is_all_fams and suite == "full_tfm_ablation" and eff_interloop) else 0
    # 5 Wave-8B Consciousness Variants across ALL 5 Families: F1_conscious..F5_apex_conscious
    eff_consciousness = bool(enable_consciousness and not innovations_off)
    n_conscious = 5 if (is_all_fams and suite == "full_tfm_ablation" and eff_consciousness) else 0
    # 5 Wave-8D Riemannian Gauge Variants across ALL 5 Families: F1_gauge..F5_apex_gauge
    eff_gauge = bool(enable_riemannian_gauge and not innovations_off)
    n_gauge = 5 if (is_all_fams and suite == "full_tfm_ablation" and eff_gauge) else 0
    # 6 Wave-11 SSPG-RS Apex Synthesis Variants + 1 OMNI 5-Family Flagship (#37)
    eff_apex_synthesis = bool(enable_apex_synthesis and not innovations_off)
    eff_completedp = bool(enable_completedp and not innovations_off)
    eff_10tf_fusion = bool(enable_10tf_fusion and not innovations_off)
    eff_obs_quant = bool(enable_obsessive_quant_toolkit and not innovations_off)
    n_apex_synthesis = (
        6 if (is_all_fams and suite == "full_tfm_ablation" and eff_apex_synthesis) else 0
    )
    n_omni = 1 if (is_all_fams and suite == "full_tfm_ablation" and not innovations_off) else 0
    n_champs_on = (
        base_fam_count
        + n_3mem
        + n_frontier
        + n_interloop
        + n_conscious
        + n_gauge
        + n_apex_synthesis
        + n_omni
    )
    n_champs_off = base_fam_count + n_3mem

    # Expected adaptive epochs until genuine val_composite convergence + WSD warmdown (NOT 500!)
    if stop_mode == "adaptive_learning":
        est_adaptive_epochs = min(
            max(1, int(max_epochs_safety)),
            max(14, int(min_epochs) + int(warmdown_epochs) + 10),
        )
    else:
        est_adaptive_epochs = max(1, min(12, int(max_epochs_safety)))

    phases: list[tuple[str, int, str]] = []
    if suite == "full_tfm_ablation" and not innovations_off:
        for _el, _ev in era_specs:
            phases.append((f"champions_on:{_el}", n_champs_on, _ev))
        phases.append(("baselines_off", n_champs_off, "v8"))
    elif suite == "baselines_only" or innovations_off:
        phases = [("baselines_off", n_champs_off, "v8")]
    elif suite == "rl_only":
        for _el, _ev in era_specs:
            phases.append(("rl_wave6b", 1, _ev))
            phases.append(("rl_certify", 1, _ev))
    else:
        for _el, _ev in era_specs:
            phases.append((f"champions_on:{_el}", n_champs_on, _ev))

    d_scale = (max(128, int(hidden_dim_nominal)) / 256.0) ** 1.35
    total_wall_h = 0.0
    peak_serial_vram_gb = 2.5
    per_market: dict[str, dict[str, Any]] = {}

    for mkt in markets:
        n_sess_primary = _sessions_for_mkt_ver(mkt, vram_ver)
        n_ass = assets_per_mkt[mkt]
        n_scale = max(0.35, n_ass / 4213.0)
        mkt_h = 0.0
        for p_name, n_models, p_ver in phases:
            n_sess = _sessions_for_mkt_ver(mkt, p_ver)
            if p_name == "rl_wave6b":
                mkt_h += 0.35
                peak_serial_vram_gb = max(peak_serial_vram_gb, 3.0)
                continue
            if p_name == "rl_certify":
                mkt_h += 0.25
                peak_serial_vram_gb = max(peak_serial_vram_gb, 3.0)
                continue
            if stage in ("enrich_d3", "all"):
                mkt_h += 0.20 if mkt == "US" else 0.12
            if stage == "full_dataset_autosize" or (stage == "all" and enable_autosize):
                mkt_h += 1.80 if mkt == "US" else 0.90
                peak_serial_vram_gb = max(peak_serial_vram_gb, 18.0)
            if stage in ("train_5fam", "all"):
                ms_s = base_ms_sess * d_scale * n_scale * 1.15
                jepa_mult = 1.18 if (enable_jepa_pretrain and p_name != "baselines_off") else 1.0
                serial_h = (
                    n_models * n_sess * est_adaptive_epochs * n_seeds * ms_s * jepa_mult / 1000.0
                ) / 3600.0
                eff_par = min(max(1, eff_mps_workers), max(1, n_models))
                eff_speedup = 1.0 + 0.82 * (eff_par - 1.0)
                mkt_h += serial_h / eff_speedup
            if stage in ("wave6b_rl", "all"):
                mkt_h += 0.35
            if stage in ("certify", "all"):
                mkt_h += 0.25
        per_market[mkt] = {
            "sessions_pre2024": n_sess_primary,
            "sessions_modern_pre2024": SESSIONS_MODERN_PRE2024[mkt],
            "sessions_century_pre2000_available": SESSIONS_CENTURY_PRE2000[mkt],
            "assets_uncapped": n_ass,
            "max_pre2000_assets": int(max_pre2000_assets),
            "est_wall_hours": round(mkt_h, 2),
            "est_ccu": round(mkt_h * ccu_rate, 1),
            "settlement_rules": (
                "T+1 + 10bps_stamp_duty + CSI300"
                if mkt == "CN"
                else (
                    "24/7_T+0_CRYPTO + 0bps_stamp + BTC_ETH_BASKET"
                    if mkt == "CRYPTO"
                    else "T+0_US + 0bps_stamp + SP500"
                )
            ),
        }
        total_wall_h += mkt_h

    # Separate serial Stage-1.5 VRAM from packed Stage-2 VRAM (NO silent clamping!)
    stage2_packed_gb = (
        float(vram_plan["est_packed_vram_gb"]) if stage in ("train_5fam", "all") else 0.0
    )
    packed_vram_gb = max(peak_serial_vram_gb, stage2_packed_gb)
    requested_unadjusted_vram_gb = (
        float(vram_plan["raw_unadjusted_vram_gb"])
        if stage in ("train_5fam", "all")
        else round(peak_serial_vram_gb, 2)
    )
    est_ccu = total_wall_h * ccu_rate
    est_relays = max(1, math.ceil(total_wall_h / max(0.5, float(relay_hours))))

    return {
        "node": node,
        "effective_market": eff_mkt,
        "hardware": hardware,
        "target": hw_target,
        "suite": suite,
        "dataset_version": vram_ver,
        "dual_era_mode": era_mode,
        "eras_planned": [el for el, _ in era_specs],
        "max_pre2000_assets": int(max_pre2000_assets),
        "max_pre2000_sessions": int(max_pre2000_sessions),
        "innovations_off": bool(innovations_off),
        "enable_interloop": eff_interloop,
        "enable_consciousness": eff_consciousness,
        "enable_riemannian_gauge": eff_gauge,
        "enable_apex_synthesis": eff_apex_synthesis,
        "enable_completedp": eff_completedp,
        "enable_10tf_fusion": eff_10tf_fusion,
        "enable_obsessive_quant_toolkit": eff_obs_quant,
        "stop_mode": stop_mode,
        "max_epochs_safety": int(max_epochs_safety),
        "expected_adaptive_epochs": int(est_adaptive_epochs),
        "mps_workers": int(mps_workers),
        "recommended_mps_workers": eff_mps_workers,
        "models_champions_on": int(n_champs_on),
        "models_frontier_variants": int(n_frontier),
        "models_interloop_variants": int(n_interloop),
        "models_conscious_variants": int(n_conscious),
        "models_gauge_variants": int(n_gauge),
        "models_apex_synthesis_variants": int(n_apex_synthesis),
        "models_omni_variants": int(n_omni),
        "models_baselines_off": int(n_champs_off),
        "seeds_count": int(n_seeds),
        "est_wall_hours": round(total_wall_h, 2),
        "relay_hours": float(relay_hours),
        "est_relays_needed": int(est_relays),
        "ccu_per_hour": ccu_rate,
        "est_ccu": round(est_ccu, 1),
        "ccu_budget": float(ccu_budget),
        "within_ccu_budget": (hw_target != "sm_120") or (est_ccu <= float(ccu_budget)),
        "est_peak_serial_vram_gb": round(peak_serial_vram_gb, 2),
        "est_peak_worker_vram_gb": float(vram_plan["per_worker_vram_gb"]),
        "est_packed_vram_gb": round(packed_vram_gb, 2),
        "est_requested_unadjusted_vram_gb": requested_unadjusted_vram_gb,
        "est_total_host_ram_gb": float(vram_plan["est_total_host_ram_gb"]),
        "usable_vram_gb": usable_vram_gb,
        "within_headroom_guard": bool(vram_plan["within_headroom_guard"])
        and (packed_vram_gb <= float(vram_plan["max_allowed_vram_gb"]) + 1e-6),
        "vram_packing_plan": vram_plan,
        "per_market": per_market,
    }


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
    node: str = "single",
    effective_market: str = "ALL",
    budget_estimate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    fp: dict[str, Any] = {
        "schema_version": "2.0.0",
        "generated_utc": utc_now_iso(),
        "campaign_id": campaign_id,
        "node": node,
        "effective_market": effective_market,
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
                "MARS_TITAN_NODE_ID",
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
    if budget_estimate is not None:
        fp["budget_estimate"] = dict(budget_estimate)
    return fp


def validate_notebook_file(
    nb_path: Path,
    *,
    expected_node: str | None = None,
    expected_market: str | None = None,
    require_all_29_matrix_tokens: bool = True,
) -> dict[str, Any]:
    """Validate nbformat 4, 0 outputs, 0 secrets, 0 hardcoded user/scratch paths, & invariants."""
    raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(raw)
    if nb.get("nbformat") != 4:
        raise ValueError(f"{nb_path.name}: expected nbformat == 4, got {nb.get('nbformat')!r}")
    cells = nb.get("cells", [])
    if not isinstance(cells, list) or len(cells) < 6:
        raise ValueError(f"{nb_path.name}: expected >= 6 cells, got {len(cells)}")

    code_cells = 0
    full_src_parts: list[str] = []
    for idx, cell in enumerate(cells):
        ctype = cell.get("cell_type")
        cell_src = "".join(cell.get("source", []))
        if ctype == "code":
            code_cells += 1
            if cell.get("outputs", []) != []:
                raise ValueError(f"{nb_path.name}: code cell #{idx} has non-empty outputs!")
            if cell.get("execution_count") is not None:
                raise ValueError(f"{nb_path.name}: code cell #{idx} has non-null execution_count!")
            try:
                ast.parse(cell_src, filename=f"{nb_path.name}:cell_{idx}")
            except SyntaxError as exc:
                raise ValueError(f"{nb_path.name}: AST syntax error in cell #{idx}: {exc}") from exc
        full_src_parts.append(cell_src)
    full_src = "\n".join(full_src_parts)

    for tok in _FORBIDDEN_NOTEBOOK_SECRETS:
        if tok in full_src:
            raise ValueError(f"{nb_path.name}: forbidden secret marker {tok!r} detected!")
    for tok in _FORBIDDEN_NOTEBOOK_PATHS:
        if tok in full_src:
            raise ValueError(f"{nb_path.name}: forbidden hardcoded local/scratch path {tok!r}!")
    for tok in _FORBIDDEN_NOTEBOOK_CODE:
        if tok in full_src:
            raise ValueError(f"{nb_path.name}: duplicated scientific model definition {tok!r}!")

    required_tokens: list[str] = [
        "colab_rtx_pro_6000_relay_orchestrator.py",
        "rtx_pro_6000_96gb_fp32_strict.json",
        "full_tfm_ablation",
        "adaptive_learning",
        "--max-epochs-safety",
        "--enable-noise-purity",
        "--enable-jepa-pretrain",
        "--enable-negative-aware",
        "--enable-wave7-noise-rejection",
        "--enable-interloop",
        "--enable-consciousness",
        "--enable-riemannian-gauge",
        "--enable-apex-synthesis",
        "--enable-completedp",
        "ENABLE_COMPLETEDP",
        "ENABLE_10TF_FUSION",
        "ENABLE_OBSESSIVE_QUANT_TOOLKIT",
        "--enable-10tf-fusion",
        "--enable-obsessive-quant-toolkit",
        "--enable-wave6b-rl",
        "--enable-wave6c-post",
        "--enable-autosize",
        "--gross-floor",
        "--innovations-off",
        "--gpu-preload-sessions",
        "--target-vram-util",
        "--run-brutal-benchmark",
        "--master-v8-dir",
        "--master-dataset-version",
        "--dual-era-mode",
        "--max-pre2000-assets",
        "DATASET_VERSION",
        "DUAL_ERA_MODE",
        "v10_continuo",
        "master_multimodal_v10_sota_v1",
        "dataset_v10_moderno_2000_2023",
        "dataset_v10_continuo_1926_2023",
        "MARS_TITAN_MAX_PRE2000_ASSETS",
        "4213",
        "2048",
        "MASTER_V8_DIR",
        "AUTO_BUILD_MASTER_V8",
        "build_master_multimodal_dataset_v8.py",
        "epoch_telemetry.jsonl.gz",
        "brutal_benchmark_",
        "--node",
        "runtime.unassign()",
        "19723",
        "PYTORCH_CUDA_ALLOC_CONF",
        DEFAULT_PYTORCH_CUDA_ALLOC_CONF,
    ]
    if require_all_29_matrix_tokens:
        required_tokens.extend(
            [
                "F2_holonic_apex",
                "F5_apex_ultimate_sota",
                "F5_apex_interloop",
                "F5_apex_conscious",
                "F5_apex_gauge",
                "F5_apex_synthesis",
                "3MEM_M8_apex_synthesis",
                "MARS_TITAN_OMNI_5FAM_APEX",
            ]
        )
    missing = [tok for tok in required_tokens if tok not in full_src]
    if missing:
        raise ValueError(f"{nb_path.name}: missing required tokens: {missing}")

    if expected_node is not None and f'"{expected_node}"' not in full_src:
        raise ValueError(f"{nb_path.name}: expected pinned node {expected_node!r} not found")
    if expected_market is not None and f'"{expected_market}"' not in full_src:
        raise ValueError(f"{nb_path.name}: expected pinned market {expected_market!r} not found")

    return {
        "notebook": str(nb_path),
        "nbformat": nb["nbformat"],
        "nbformat_minor": nb.get("nbformat_minor"),
        "total_cells": len(cells),
        "code_cells": code_cells,
        "outputs_clean": True,
        "secrets_clean": True,
        "paths_clean": True,
        "ast_clean": True,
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


def mirror_locked_dataset_manifest(
    local_run_dir: Path,
    drive_locked_manifest: Path | None,
    *,
    effective_market: str,
) -> dict[str, Any]:
    """Mirror ONLY `champions_on` locked dataset manifest (never `baselines_off`)."""
    if drive_locked_manifest is None or effective_market not in ("US", "CN"):
        return {"mirrored": False, "source": "", "dest": ""}
    fname = f"locked_full_dataset_manifest_{effective_market}.json"
    all_candidates = sorted(local_run_dir.rglob(fname))
    if not all_candidates:
        return {"mirrored": False, "source": "", "dest": str(drive_locked_manifest)}

    excluded_tokens = frozenset({"baselines_off", "innovations_off", "baselines_only"})
    champions_on_cands: list[tuple[Path, Any]] = []
    other_valid_cands: list[tuple[Path, Any]] = []
    skipped_baselines_off = 0

    for cand in all_candidates:
        rel_parts = {part.lower() for part in cand.relative_to(local_run_dir).parts}
        if rel_parts & excluded_tokens:
            skipped_baselines_off += 1
            continue
        payload = load_json_or_gz(cand)
        if isinstance(payload, Mapping):
            mode_s = str(payload.get("mode", "")).strip().lower()
            innov_mode = str(payload.get("innovations_mode", "")).strip().lower()
            if (
                bool(payload.get("innovations_off", False))
                or mode_s in excluded_tokens
                or innov_mode == "off"
            ):
                skipped_baselines_off += 1
                continue
        if "champions_on" in rel_parts:
            champions_on_cands.append((cand, payload))
        else:
            other_valid_cands.append((cand, payload))

    eligible = champions_on_cands if champions_on_cands else other_valid_cands
    if not eligible:
        return {
            "mirrored": False,
            "source": "",
            "dest": str(drive_locked_manifest),
            "skipped_baselines_off": skipped_baselines_off,
        }
    src, src_payload = max(eligible, key=lambda item: item[0].stat().st_mtime)
    assert_pre_2024_seal(src_payload, path=f"locked_manifest:{effective_market}")
    atomic_copy_file(src, drive_locked_manifest)
    return {
        "mirrored": True,
        "source": str(src),
        "dest": str(drive_locked_manifest),
        "sha256": sha256_file(drive_locked_manifest),
        "skipped_baselines_off": skipped_baselines_off,
    }


def run_optional_remote_mirror(
    *,
    local_run_dir: Path,
    gcs_bucket: str,
    rclone_remote: str,
    campaign_id: str,
    dry_run: bool,
    remote_subpath: str | None = None,
) -> dict[str, Any]:
    """Optional secondary off-site mirror (`--gcs-bucket` and/or `--rclone-remote`)."""
    sub = remote_subpath if remote_subpath else campaign_id
    res: dict[str, Any] = {}
    if gcs_bucket.strip():
        target = f"{gcs_bucket.rstrip('/')}/{sub}"
        cmd = ["gcloud", "storage", "rsync", "--recursive", str(local_run_dir), target]
        if dry_run:
            res["gcs"] = {"dry_run": True, "cmd": cmd, "target": target}
        else:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False)
            res["gcs"] = {"rc": p.returncode, "target": target, "stderr": p.stderr[-400:]}
    if rclone_remote.strip():
        target = f"{rclone_remote.rstrip('/')}/{sub}"
        cmd = ["rclone", "copy", str(local_run_dir), target, "--transfers=4"]
        if dry_run:
            res["rclone"] = {"dry_run": True, "cmd": cmd, "target": target}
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
        node: str = "single",
        effective_market: str = "ALL",
        remote_subpath: str | None = None,
        drive_node_export_manifest: Path | None = None,
        drive_locked_manifest: Path | None = None,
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
        self.node = node
        self.effective_market = effective_market
        self.remote_subpath = remote_subpath or campaign_id
        self.drive_node_export_manifest = drive_node_export_manifest
        self.drive_locked_manifest = drive_locked_manifest
        self.gcs_bucket = gcs_bucket
        self.rclone_remote = rclone_remote
        self.dry_run = dry_run

        self._stop_event = threading.Event()
        self._sync_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.sync_count: int = 0
        self.last_sync_report: dict[str, Any] = {}

    def sync_once(
        self,
        *,
        verify_sha256: bool = False,
        tag: str = "periodic",
        require_artifact_complete: bool = False,
    ) -> dict[str, Any]:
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
            locked_sync = mirror_locked_dataset_manifest(
                self.local_run_dir,
                self.drive_locked_manifest,
                effective_market=self.effective_market,
            )
            verified_ok = True
            art_complete = True
            mismatches: list[str] = []
            manifest_path = self.drive_run_dir / "export_manifest.json"
            manifest_sha = ""
            if verify_sha256:
                verified_ok, mismatches = verify_synced_manifest(
                    self.drive_run_dir, run_sync["entries"]
                )
                art_audit = (
                    audit_node_artifact_completeness(
                        self.local_run_dir, market=self.effective_market
                    )
                    if self.effective_market in ("US", "CN")
                    else {}
                )
                art_complete = (
                    bool(art_audit.get("complete", False))
                    if self.effective_market in ("US", "CN")
                    else True
                )
                sha_verified_ok = bool(verified_ok)
                verified_ok = (
                    bool(sha_verified_ok and art_complete)
                    if require_artifact_complete
                    else sha_verified_ok
                )
                manifest_payload = {
                    "schema_version": "2.1.0",
                    "generated_utc": utc_now_iso(),
                    "campaign_id": self.campaign_id,
                    "node": self.node,
                    "market": self.effective_market,
                    "pre_2024_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
                    "sync_tag": tag,
                    "file_count": len(run_sync["entries"]),
                    "total_bytes": int(run_sync["total_bytes"]),
                    "sha256_verified_ok": sha_verified_ok,
                    "artifact_complete_ok": art_complete,
                    "verified_ok": verified_ok,
                    "mismatches": mismatches,
                    "optuna_journal": optuna_sync,
                    "locked_dataset_manifest": locked_sync,
                    "artifact_completeness": art_audit,
                    "files": run_sync["entries"],
                }
                atomic_write_json(manifest_path, manifest_payload)
                # Mirror export_manifest locally too for inspection
                atomic_write_json(self.local_run_dir / "export_manifest.json", manifest_payload)
                if (
                    self.drive_node_export_manifest is not None
                    and self.drive_node_export_manifest != manifest_path
                ):
                    node_ptr = dict(manifest_payload)
                    node_ptr["run_dir"] = str(self.drive_run_dir)
                    atomic_write_json(self.drive_node_export_manifest, node_ptr)
                manifest_sha = sha256_file(manifest_path)

            remote_res = (
                run_optional_remote_mirror(
                    local_run_dir=self.local_run_dir,
                    gcs_bucket=self.gcs_bucket,
                    rclone_remote=self.rclone_remote,
                    campaign_id=self.campaign_id,
                    remote_subpath=self.remote_subpath,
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
                "locked_manifest_mirrored": bool(locked_sync["mirrored"]),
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
# 6. Auto-Unassign Guard & 22.5h Crash-Resilient Dual-Node Relay Orchestrator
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
    node: str = "single"
    suite: str = "champions"
    mode: str = "cli"
    stop_mode: str = "adaptive_learning"
    min_epochs: int = 4
    max_epochs: int = DEFAULT_MAX_EPOCHS_SAFETY
    max_epochs_safety: int | None = None
    patience: int = 4
    warmdown_epochs: int = 3
    enable_noise_purity: bool = True
    enable_jepa_pretrain: bool = False
    enable_negative_aware: bool = True
    enable_wave7_noise_rejection: bool = True
    enable_interloop: bool = True
    enable_consciousness: bool = True
    enable_riemannian_gauge: bool = True
    enable_apex_synthesis: bool = True
    enable_completedp: bool = True
    enable_10tf_fusion: bool = False
    enable_obsessive_quant_toolkit: bool = False
    enable_wave6b_rl: bool = True
    enable_wave6c_post: bool = True
    enable_autosize: bool = False
    gross_floor: float = DEFAULT_GROSS_FLOOR
    innovations_off: bool = False
    allow_over_budget: bool = False
    gpu_preload_sessions: bool = False
    target_vram_util: float = DEFAULT_TARGET_VRAM_UTIL
    run_brutal_benchmark: bool = True
    external_multimodal_dir: Path | None = None
    master_v8_dir: Path | None = None
    auto_build_master_v8: bool = False
    master_dataset_version: str = "v8"
    dual_era_mode: str = "single"
    master_v10_modern_dir: Path | None = None
    master_v10_continuo_dir: Path | None = None
    max_pre2000_assets: int = DEFAULT_MAX_PRE2000_ASSETS
    max_pre2000_sessions: int = DEFAULT_MAX_PRE2000_SESSIONS
    v9_pit_cache_dir: Path | None = None
    v10_lake_dir: Path | None = None
    v10_century_dir: Path | None = None
    worker_cmd_override: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.master_dataset_version not in VALID_MASTER_DATASET_VERSIONS:
            raise ValueError(
                f"Invalid master_dataset_version {self.master_dataset_version!r}; "
                f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
            )
        if self.dual_era_mode not in VALID_DUAL_ERA_MODES:
            raise ValueError(
                f"Invalid dual_era_mode {self.dual_era_mode!r}; "
                f"expected one of {VALID_DUAL_ERA_MODES}"
            )
        if isinstance(self.max_pre2000_assets, bool) or int(self.max_pre2000_assets) < 64:
            raise ValueError(
                f"max_pre2000_assets must be an int >= 64 (recommended 4213), "
                f"got {self.max_pre2000_assets!r}"
            )
        if isinstance(self.max_pre2000_sessions, bool) or int(self.max_pre2000_sessions) < 0:
            raise ValueError(
                f"max_pre2000_sessions must be an int >= 0, got {self.max_pre2000_sessions!r}"
            )
        if self.node not in VALID_NODES:
            raise ValueError(f"Invalid node {self.node!r}; expected one of {VALID_NODES}")
        if (
            isinstance(self.gross_floor, bool)
            or not math.isfinite(float(self.gross_floor))
            or not (0.65 <= float(self.gross_floor) <= 1.0)
        ):
            raise ValueError(
                f"HARD anti-cash-hiding violation: gross_floor={self.gross_floor!r} "
                "must be finite and satisfy 0.65 <= gross_floor <= 1.0!"
            )
        if (
            isinstance(self.target_vram_util, bool)
            or not math.isfinite(float(self.target_vram_util))
            or not (0.30 <= float(self.target_vram_util) <= 0.90)
        ):
            raise ValueError(
                f"target_vram_util={self.target_vram_util!r} must be finite in [0.30, 0.90]"
            )
        # Keep max_epochs and max_epochs_safety synchronized (default safety ceiling = 500)
        if self.max_epochs_safety is None:
            self.max_epochs_safety = int(self.max_epochs)
        else:
            self.max_epochs_safety = int(self.max_epochs_safety)
            self.max_epochs = int(self.max_epochs_safety)


def build_launcher_command(
    cfg: RelayConfig,
    *,
    local_materialization_dir: Path,
    local_run_dir: Path,
    effective_market: str | None = None,
    stage_override: str | None = None,
    suite_override: str | None = None,
    include_3mem_override: bool | None = None,
    manifest_override: Path | None = None,
    enable_negative_aware_override: bool | None = None,
    innovations_off_override: bool | None = None,
    master_v8_dir_override: Path | None = None,
    master_dataset_version_override: str | None = None,
    dual_era_mode_override: str | None = None,
    strict_contract: bool = False,
) -> list[str]:
    if cfg.worker_cmd_override:
        return list(cfg.worker_cmd_override)
    eff_mkt = (
        effective_market
        if effective_market is not None
        else resolve_effective_market(cfg.node, cfg.market)
    )
    eff_stage = stage_override if stage_override is not None else cfg.stage
    eff_suite = suite_override if suite_override is not None else cfg.suite
    eff_3mem = cfg.include_3mem if include_3mem_override is None else bool(include_3mem_override)
    eff_manifest = cfg.manifest_path if manifest_override is None else manifest_override
    eff_innov_off = (
        cfg.innovations_off if innovations_off_override is None else bool(innovations_off_override)
    )
    eff_ceiling = int(
        cfg.max_epochs_safety if cfg.max_epochs_safety is not None else cfg.max_epochs
    )
    supported_flags = None if strict_contract else introspect_launcher_flags(cfg.launcher_path)

    def _supports(flag: str) -> bool:
        if strict_contract or not supported_flags:
            return True
        if flag not in WAVE7_LOCKED_LAUNCHER_FLAGS:
            return True
        return flag in supported_flags

    cmd = [
        "bash",
        str(cfg.launcher_path),
        "--hardware",
        cfg.hardware,
    ]
    if _supports("--node-id"):
        cmd.extend(["--node-id", cfg.node])
    if _supports("--suite"):
        cmd.extend(["--suite", eff_suite])
    cmd.extend(
        [
            "--market",
            eff_mkt,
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
            str(eff_ceiling),
        ]
    )
    if _supports("--max-epochs-safety"):
        cmd.extend(["--max-epochs-safety", str(eff_ceiling)])
    cmd.extend(
        [
            "--patience",
            str(cfg.patience),
            "--warmdown-epochs",
            str(cfg.warmdown_epochs),
        ]
    )
    if _supports("--gross-floor"):
        cmd.extend(["--gross-floor", f"{float(cfg.gross_floor):.4f}".rstrip("0").rstrip(".")])
    if _supports("--target-vram-util"):
        cmd.extend(
            ["--target-vram-util", f"{float(cfg.target_vram_util):.4f}".rstrip("0").rstrip(".")]
        )
    cmd.extend(
        [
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
    )
    if cfg.enable_autosize:
        cmd.append("--enable-autosize")

    if eff_innov_off:
        for flag in (
            "--innovations-off",
            "--no-enable-noise-purity",
            "--no-enable-negative-aware",
            "--no-enable-wave7-noise-rejection",
            "--no-enable-interloop",
            "--no-enable-consciousness",
            "--no-enable-riemannian-gauge",
            "--no-enable-apex-synthesis",
            "--no-enable-completedp",
            "--no-enable-10tf-fusion",
            "--no-enable-obsessive-quant-toolkit",
            "--no-enable-wave6b-rl",
            "--no-enable-wave6c-post",
        ):
            if _supports(flag):
                cmd.append(flag)
    else:
        if cfg.enable_jepa_pretrain:
            cmd.append("--enable-jepa-pretrain")
        np_flag = "--enable-noise-purity" if cfg.enable_noise_purity else "--no-enable-noise-purity"
        if _supports(np_flag):
            cmd.append(np_flag)
        eff_neg_aware = (
            cfg.enable_negative_aware
            if enable_negative_aware_override is None
            else bool(enable_negative_aware_override)
        )
        cmd.append("--enable-negative-aware" if eff_neg_aware else "--no-enable-negative-aware")
        w7_flag = (
            "--enable-wave7-noise-rejection"
            if cfg.enable_wave7_noise_rejection
            else "--no-enable-wave7-noise-rejection"
        )
        if _supports(w7_flag):
            cmd.append(w7_flag)
        il_flag = "--enable-interloop" if cfg.enable_interloop else "--no-enable-interloop"
        if _supports(il_flag):
            cmd.append(il_flag)
        con_flag = (
            "--enable-consciousness" if cfg.enable_consciousness else "--no-enable-consciousness"
        )
        if _supports(con_flag):
            cmd.append(con_flag)
        gau_flag = (
            "--enable-riemannian-gauge"
            if cfg.enable_riemannian_gauge
            else "--no-enable-riemannian-gauge"
        )
        if _supports(gau_flag):
            cmd.append(gau_flag)
        apex_flag = (
            "--enable-apex-synthesis" if cfg.enable_apex_synthesis else "--no-enable-apex-synthesis"
        )
        if _supports(apex_flag):
            cmd.append(apex_flag)
        cdp_flag = "--enable-completedp" if cfg.enable_completedp else "--no-enable-completedp"
        if _supports(cdp_flag):
            cmd.append(cdp_flag)
        tf10_flag = "--enable-10tf-fusion" if cfg.enable_10tf_fusion else "--no-enable-10tf-fusion"
        if _supports(tf10_flag):
            cmd.append(tf10_flag)
        obs_flag = (
            "--enable-obsessive-quant-toolkit"
            if cfg.enable_obsessive_quant_toolkit
            else "--no-enable-obsessive-quant-toolkit"
        )
        if _supports(obs_flag):
            cmd.append(obs_flag)
        w6b_flag = "--enable-wave6b-rl" if cfg.enable_wave6b_rl else "--no-enable-wave6b-rl"
        if _supports(w6b_flag):
            cmd.append(w6b_flag)
        w6c_flag = "--enable-wave6c-post" if cfg.enable_wave6c_post else "--no-enable-wave6c-post"
        if _supports(w6c_flag):
            cmd.append(w6c_flag)

    if eff_3mem:
        cmd.append("--include-3mem")
    if (
        cfg.external_multimodal_dir is not None
        and not eff_innov_off
        and supported_flags is not None
        and "--external-multimodal-dir" in supported_flags
    ):
        cmd.extend(["--external-multimodal-dir", str(cfg.external_multimodal_dir)])
    eff_master_v8 = (
        master_v8_dir_override if master_v8_dir_override is not None else cfg.master_v8_dir
    )
    eff_master_ver = (
        str(master_dataset_version_override)
        if master_dataset_version_override is not None
        else str(cfg.master_dataset_version)
    )
    eff_era_mode = (
        str(dual_era_mode_override)
        if dual_era_mode_override is not None
        else str(cfg.dual_era_mode)
    )
    if not eff_innov_off and _supports("--master-dataset-version"):
        cmd.extend(["--master-dataset-version", eff_master_ver])
    if eff_master_v8 is not None and not eff_innov_off and _supports("--master-v8-dir"):
        cmd.extend(["--master-v8-dir", str(eff_master_v8)])
    if not eff_innov_off and eff_era_mode != "single" and _supports("--dual-era-mode"):
        cmd.extend(["--dual-era-mode", eff_era_mode])
    if not eff_innov_off and eff_master_ver == "v10_continuo":
        if _supports("--max-pre2000-assets"):
            cmd.extend(["--max-pre2000-assets", str(int(cfg.max_pre2000_assets))])
        if _supports("--max-pre2000-sessions"):
            cmd.extend(["--max-pre2000-sessions", str(int(cfg.max_pre2000_sessions))])
    if cfg.gpu_preload_sessions and _supports("--gpu-preload-sessions"):
        cmd.append("--gpu-preload-sessions")
    if cfg.allow_over_budget:
        cmd.append("--allow-over-budget")
    if cfg.dry_run:
        cmd.append("--dry-run")
    return cmd


_ALL_TFM_CHAMPION_IDS: tuple[str, ...] = (
    "F1_super_champ",
    "F2_super_champ",
    "F2_holonic_multiscale",
    "F2_holonic_apex",
    "F3_super_champ",
    "F4_super_champ",
    "F4_arsenal32",
    "F5_super_champ",
    "F5_apex_holonic",
    "F5_apex_arsenal32",
    "F5_apex_noise_disentangled",
    "F5_apex_ultimate_sota",
    "F1_interloop",
    "F2_interloop",
    "F3_interloop",
    "F4_interloop",
    "F5_apex_interloop",
    "F1_conscious",
    "F2_conscious",
    "F3_conscious",
    "F4_conscious",
    "F5_apex_conscious",
    "F1_gauge",
    "F2_gauge",
    "F3_gauge",
    "F4_gauge",
    "F5_apex_gauge",
    "F1_apex_synthesis",
    "F2_apex_synthesis",
    "F3_apex_synthesis",
    "F4_apex_synthesis",
    "F5_apex_synthesis",
    "3MEM_M5_baseline",
    "3MEM_M7_crown",
    "3MEM_M8_super_crown",
    "3MEM_M8_apex_synthesis",
    "MARS_TITAN_OMNI_5FAM_APEX",
)


def write_suite_ablation_manifest(
    dest_path: Path,
    *,
    innovations_on: bool,
) -> Path:
    """Write a pre-2024-sealed manifest toggling innovations ON vs OFF across ALL 29 models.

    - `innovations_on=False` (`baselines_off`): forces `--mm-arm MM0_base_set_fusion` and
      `wave6a=[]` across ALL 29 families/variants for BOTH US and CN.
    - `innovations_on=True` (`champions_on`): enables verified `#497` per-market multimodal
      arms (`MM1`/`MM2`/`MM3`) and Wave-6A/7F/8B/8D innovations across ALL 29 models.
    """
    if not innovations_on:
        fam_base = {
            cid: {"mm_arm": "MM0_base_set_fusion", "wave6a": []} for cid in _ALL_TFM_CHAMPION_IDS
        }
        payload: dict[str, Any] = {
            "schema_version": "1.2.0",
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
            "F2_holonic_apex": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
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
            "F5_apex_noise_disentangled": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F5_apex_ultimate_sota": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F1_interloop": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_student_t_surprise", "W6_tail_mono_loss"],
            },
            "F2_interloop": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
            },
            "F3_interloop": {
                "mm_arm": "MM2_crossmodal_interact",
                "wave6a": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
            },
            "F4_interloop": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
            },
            "F5_apex_interloop": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F1_conscious": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_student_t_surprise", "W6_tail_mono_loss"],
            },
            "F2_conscious": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
            },
            "F3_conscious": {
                "mm_arm": "MM2_crossmodal_interact",
                "wave6a": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
            },
            "F4_conscious": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
            },
            "F5_apex_conscious": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F1_gauge": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_student_t_surprise", "W6_tail_mono_loss"],
            },
            "F2_gauge": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
            },
            "F3_gauge": {
                "mm_arm": "MM2_crossmodal_interact",
                "wave6a": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
            },
            "F4_gauge": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
            },
            "F5_apex_gauge": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "F1_apex_synthesis": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_student_t_surprise", "W6_tail_mono_loss"],
            },
            "F2_apex_synthesis": {
                "mm_arm": "MM0_base_set_fusion",
                "wave6a": ["W6_f2_phase_demod", "W6_tail_mono_loss"],
            },
            "F3_apex_synthesis": {
                "mm_arm": "MM2_crossmodal_interact",
                "wave6a": ["W6_f3_ortho_simplex", "W6_tail_mono_loss"],
            },
            "F4_apex_synthesis": {
                "mm_arm": "MM1_staleness_evidential",
                "wave6a": ["W6_f4_precision_consensus", "W6_tail_mono_loss"],
            },
            "F5_apex_synthesis": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
            "3MEM_M5_baseline": {"mm_arm": "MM2_crossmodal_interact", "wave6a": []},
            "3MEM_M7_crown": {"mm_arm": "MM2_crossmodal_interact", "wave6a": []},
            "3MEM_M8_super_crown": {"mm_arm": "MM3_full_cm_align_drop", "wave6a": []},
            "3MEM_M8_apex_synthesis": {"mm_arm": "MM3_full_cm_align_drop", "wave6a": []},
            "MARS_TITAN_OMNI_5FAM_APEX": {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": ["W6_tail_mono_loss"],
            },
        }
        cn_fams = {
            cid: {
                "mm_arm": "MM3_full_cm_align_drop",
                "wave6a": list(spec["wave6a"]),
            }
            for cid, spec in us_fams.items()
        }
        payload = {
            "schema_version": "1.2.0",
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
    effective_market: str | None = None,
    master_v8_dir_override: Path | None = None,
    master_v10_modern_dir_override: Path | None = None,
    master_v10_continuo_dir_override: Path | None = None,
    strict_contract: bool = False,
) -> list[tuple[str, dict[str, str], list[str]]]:
    """Resolve `--suite` & `--dual-era-mode` into ordered isolated `(name, env_extra, cmd)`."""
    if cfg.suite not in VALID_SUITES:
        raise ValueError(f"Invalid suite {cfg.suite!r}; expected one of {VALID_SUITES}")
    eff_mkt = (
        effective_market
        if effective_market is not None
        else resolve_effective_market(cfg.node, cfg.market)
    )
    if cfg.worker_cmd_override:
        return [
            (
                cfg.suite,
                {
                    "MARS_TITAN_SUITE": cfg.suite,
                    "MARS_TITAN_NODE_ID": cfg.node,
                    "MARS_TITAN_INNOVATIONS_MODE": (
                        "off" if (cfg.suite == "baselines_only" or cfg.innovations_off) else "on"
                    ),
                },
                list(cfg.worker_cmd_override),
            )
        ]

    manifest_dir = local_run_dir / "suite_manifests"
    w6c_env_on = "1" if cfg.enable_wave6c_post else "0"
    eff_3mem_full = (
        cfg.include_3mem if (cfg.node.startswith("node_f") and not cfg.include_3mem) else True
    )

    if cfg.suite == "baselines_only" or cfg.innovations_off:
        base_manifest = write_suite_ablation_manifest(
            manifest_dir / "baselines_off_manifest.json", innovations_on=False
        )
        return [
            (
                "baselines_off",
                {
                    "MARS_TITAN_SUITE": "baselines_only",
                    "MARS_TITAN_NODE_ID": cfg.node,
                    "MARS_TITAN_INNOVATIONS_MODE": "off",
                    "MARS_TITAN_ENABLE_WAVE6C_POST": "0",
                },
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=local_run_dir / "baselines_off",
                    effective_market=eff_mkt,
                    suite_override="baselines_only",
                    include_3mem_override=(
                        eff_3mem_full if cfg.suite == "full_tfm_ablation" else cfg.include_3mem
                    ),
                    manifest_override=base_manifest,
                    enable_negative_aware_override=False,
                    innovations_off_override=True,
                    strict_contract=strict_contract,
                ),
            )
        ]

    eff_v10_mod_dir = (
        master_v10_modern_dir_override
        if master_v10_modern_dir_override is not None
        else (
            cfg.master_v10_modern_dir
            if cfg.master_v10_modern_dir is not None
            else master_v8_dir_override
        )
    )
    eff_v10_cont_dir = (
        master_v10_continuo_dir_override
        if master_v10_continuo_dir_override is not None
        else (
            cfg.master_v10_continuo_dir
            if cfg.master_v10_continuo_dir is not None
            else master_v8_dir_override
        )
    )

    # Resolve era runs: single (default backward-compatible) vs moderno / continuo / both!
    if cfg.dual_era_mode == "both":
        era_runs: list[tuple[str, str, Path | None, str]] = [
            ("era_moderno_2000_2023", "v10", eff_v10_mod_dir, "moderno_2000_2023"),
            ("era_continuo_1926_2023", "v10_continuo", eff_v10_cont_dir, "continuo_1926_2023"),
        ]
    elif cfg.dual_era_mode == "moderno_2000_2023":
        era_runs = [("", "v10", eff_v10_mod_dir, "moderno_2000_2023")]
    elif cfg.dual_era_mode == "continuo_1926_2023":
        era_runs = [("", "v10_continuo", eff_v10_cont_dir, "continuo_1926_2023")]
    else:
        era_runs = [("", cfg.master_dataset_version, master_v8_dir_override, "single")]

    def _era_env(
        base_env: dict[str, str], dver: str, era_tag: str, mdir: Path | None
    ) -> dict[str, str]:
        e = dict(base_env)
        e["MARS_TITAN_MASTER_DATASET_VERSION"] = dver
        if era_tag != "single":
            e["MARS_TITAN_DUAL_ERA_MODE"] = era_tag
        if mdir is not None:
            e["MARS_TITAN_MASTER_V8_DIR"] = str(mdir)
        if dver == "v10_continuo":
            e["MARS_TITAN_MAX_PRE2000_ASSETS"] = str(int(cfg.max_pre2000_assets))
            if int(cfg.max_pre2000_sessions) > 0:
                e["MARS_TITAN_MAX_PRE2000_SESSIONS"] = str(int(cfg.max_pre2000_sessions))
        return e

    if cfg.suite == "champions":
        out_phases: list[tuple[str, dict[str, str], list[str]]] = []
        for prefix, dver, mdir, era_tag in era_runs:
            p_name = f"{prefix}__champions_on" if prefix else "champions_on"
            p_dir = (local_run_dir / prefix) if prefix else local_run_dir
            out_phases.append(
                (
                    p_name,
                    _era_env(
                        {
                            "MARS_TITAN_SUITE": "champions",
                            "MARS_TITAN_NODE_ID": cfg.node,
                            "MARS_TITAN_INNOVATIONS_MODE": "on",
                            "MARS_TITAN_ENABLE_WAVE6C_POST": w6c_env_on,
                        },
                        dver,
                        era_tag,
                        mdir,
                    ),
                    build_launcher_command(
                        cfg,
                        local_materialization_dir=local_materialization_dir,
                        local_run_dir=p_dir,
                        effective_market=eff_mkt,
                        suite_override="champions",
                        innovations_off_override=False,
                        master_v8_dir_override=mdir,
                        master_dataset_version_override=dver,
                        dual_era_mode_override=era_tag,
                        strict_contract=strict_contract,
                    ),
                )
            )
        return out_phases

    if cfg.suite == "rl_only":
        rl_phases: list[tuple[str, dict[str, str], list[str]]] = []
        for prefix, dver, mdir, era_tag in era_runs:
            p_dir = (local_run_dir / prefix) if prefix else local_run_dir
            for st_key, st_arg in (("rl_wave6b", "wave6b_rl"), ("rl_certify", "certify")):
                p_name = f"{prefix}__{st_key}" if prefix else st_key
                rl_phases.append(
                    (
                        p_name,
                        _era_env(
                            {
                                "MARS_TITAN_SUITE": "rl_only",
                                "MARS_TITAN_NODE_ID": cfg.node,
                                "MARS_TITAN_INNOVATIONS_MODE": "on",
                                "MARS_TITAN_ENABLE_WAVE6C_POST": w6c_env_on,
                            },
                            dver,
                            era_tag,
                            mdir,
                        ),
                        build_launcher_command(
                            cfg,
                            local_materialization_dir=local_materialization_dir,
                            local_run_dir=p_dir,
                            effective_market=eff_mkt,
                            suite_override="rl_only",
                            stage_override=st_arg,
                            innovations_off_override=False,
                            master_v8_dir_override=mdir,
                            master_dataset_version_override=dver,
                            dual_era_mode_override=era_tag,
                            strict_contract=strict_contract,
                        ),
                    )
                )
        return rl_phases

    # full_tfm_ablation: ALL 29 families/variants (ON, single or dual-era) + paired baselines (OFF)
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
    ab_phases: list[tuple[str, dict[str, str], list[str]]] = []
    for prefix, dver, mdir, era_tag in era_runs:
        p_name = f"{prefix}__champions_on" if prefix else "champions_on"
        p_dir = (
            (local_run_dir / prefix / "champions_on")
            if prefix
            else (local_run_dir / "champions_on")
        )
        ab_phases.append(
            (
                p_name,
                _era_env(
                    {
                        "MARS_TITAN_SUITE": "full_tfm_ablation",
                        "MARS_TITAN_NODE_ID": cfg.node,
                        "MARS_TITAN_INNOVATIONS_MODE": "on",
                        "MARS_TITAN_ENABLE_WAVE6C_POST": w6c_env_on,
                    },
                    dver,
                    era_tag,
                    mdir,
                ),
                build_launcher_command(
                    cfg,
                    local_materialization_dir=local_materialization_dir,
                    local_run_dir=p_dir,
                    effective_market=eff_mkt,
                    suite_override="full_tfm_ablation",
                    include_3mem_override=eff_3mem_full,
                    manifest_override=champ_manifest,
                    innovations_off_override=False,
                    master_v8_dir_override=mdir,
                    master_dataset_version_override=dver,
                    dual_era_mode_override=era_tag,
                    strict_contract=strict_contract,
                ),
            )
        )
    ab_phases.append(
        (
            "baselines_off",
            {
                "MARS_TITAN_SUITE": "full_tfm_ablation",
                "MARS_TITAN_NODE_ID": cfg.node,
                "MARS_TITAN_INNOVATIONS_MODE": "off",
                "MARS_TITAN_ENABLE_WAVE6C_POST": "0",
            },
            build_launcher_command(
                cfg,
                local_materialization_dir=local_materialization_dir,
                local_run_dir=local_run_dir / "baselines_off",
                effective_market=eff_mkt,
                suite_override="baselines_only",
                include_3mem_override=eff_3mem_full,
                manifest_override=base_manifest,
                enable_negative_aware_override=False,
                innovations_off_override=True,
                strict_contract=strict_contract,
            ),
        )
    )
    return ab_phases


def build_headless_detach_plan(
    raw_argv: Sequence[str],
    *,
    mode: str,
    campaign_id: str,
    work_root: Path,
    python_bin: str,
    node: str = "single",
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
    if node == "single":
        log_path = work_root / "runs" / campaign_id / "orchestrator_headless.log"
        sess_raw = campaign_id
    else:
        log_path = work_root / node / "runs" / campaign_id / "orchestrator_headless.log"
        sess_raw = f"{node}_{campaign_id}"
    sess_name = f"mt_{''.join(c if c.isalnum() or c == '_' else '_' for c in sess_raw)[:28]}"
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
        "node": node,
        "session_name": sess_name,
        "log_path": str(log_path),
        "detach_cmd": detach_cmd,
        "inner_cmd": inner_cmd,
        "attach_hint": attach_hint,
        "tail_hint": f"tail -f {log_path}",
    }


def verify_external_multimodal_dir(
    external_dir: Path,
    *,
    markets: Sequence[str],
) -> dict[str, Any]:
    """Fail-closed verifier for `<2024` seal & FM-8 manifests inside `--external-multimodal-dir`."""
    if not markets:
        raise ValueError("verify_external_multimodal_dir requires at least one market")
    checked: dict[str, Any] = {}
    for mkt in markets:
        mkt_u = str(mkt).strip().upper()
        if mkt_u not in ("US", "CN"):
            raise ValueError(f"FM-8 invalid market {mkt!r}; expected US or CN")
        other = "CN" if mkt_u == "US" else "US"
        found: Path | None = None
        for cand in (
            external_dir / mkt_u / f"external_multimodal_manifest_{mkt_u}.json",
            external_dir / f"external_multimodal_manifest_{mkt_u}.json",
        ):
            if cand.is_file():
                found = cand
                break
        if found is None:
            for foreign_cand in (
                external_dir / f"external_multimodal_manifest_{other}.json",
                external_dir / other / f"external_multimodal_manifest_{other}.json",
            ):
                if foreign_cand.is_file():
                    raise ValueError(
                        f"FM-8 external multimodal mismatch in {external_dir}: "
                        f"found {other} manifest ({foreign_cand.name}) while requesting {mkt_u}"
                    )
            raise FileNotFoundError(
                f"External multimodal manifest missing for {mkt_u} under {external_dir}"
            )
        data = load_json_or_gz(found)
        if not isinstance(data, Mapping):
            raise ValueError(f"Malformed external multimodal manifest: {found}")
        m_mkt = str(data.get("market", "")).strip().upper()
        if m_mkt != mkt_u:
            raise ValueError(
                f"FM-8 external multimodal mismatch in {found}: market={m_mkt!r} != {mkt_u!r}"
            )
        raw_max_day = data.get("max_epoch_day")
        if (
            raw_max_day is None
            or isinstance(raw_max_day, bool)
            or int(raw_max_day) >= PRE_2024_EPOCH_DAY_LIMIT
        ):
            raise ValueError(
                f"Pre-2024 holdout seal violation in {found}: max_epoch_day={raw_max_day!r} "
                f"(must be present and < {PRE_2024_EPOCH_DAY_LIMIT})"
            )
        assert_pre_2024_seal(data, path=f"external_multimodal:{mkt_u}")
        if data.get("gates_passed") is not True:
            raise RuntimeError(f"External multimodal bundle failed prefit gates: {found}")
        checked[mkt_u] = {
            "manifest": str(found),
            "dataset_sha256": str(data.get("dataset_sha256", "")),
            "max_epoch_day": int(raw_max_day),
        }
    return checked


MASTER_DATASET_SCHEMA_BY_VERSION: dict[str, str] = {
    "v8": "master_multimodal_v8_sota_v1",
    "v9": "master_multimodal_v9_sota_v1",
    "v10": "master_multimodal_v10_sota_v1",
    "v10_continuo": "master_multimodal_v10_sota_v1",
}


def _find_master_manifest_for_market(root_dir: Path, mkt_u: str) -> Path | None:
    """Locate `master_v8_manifest_{MKT}.json` in v8/v9 & v10 `matriz_entrenamiento` layouts."""
    for cand in (
        root_dir / mkt_u / f"master_v8_manifest_{mkt_u}.json",
        root_dir / mkt_u / "matriz_entrenamiento" / f"master_v8_manifest_{mkt_u}.json",
        root_dir / "matriz_entrenamiento" / f"master_v8_manifest_{mkt_u}.json",
        root_dir / f"master_v8_manifest_{mkt_u}.json",
    ):
        if cand.is_file():
            return cand
    return None


def verify_master_v8_dir(
    master_v8_dir: Path,
    *,
    markets: Sequence[str],
    expected_schema_version: str | None = None,
    expected_dataset_version: str | None = None,
    require_continuous_extension: bool | None = None,
) -> dict[str, Any]:
    """Fail-closed verifier for `<2024` seal, FM-8, schema & era inside `--master-v8-dir`.

    Supports v8 (`master_multimodal_v8_sota_v1`), v9 (`master_multimodal_v9_sota_v1`), and
    Master v10.1 (`master_multimodal_v10_sota_v1` in BOTH `dataset_v10_moderno_2000_2023`
    and `dataset_v10_continuo_1926_2023`, including `{MKT}/matriz_entrenamiento/` layouts).
    """
    if not markets:
        raise ValueError("verify_master_v8_dir requires at least one market")
    eff_expected_schema = expected_schema_version
    eff_req_cont = require_continuous_extension
    if expected_dataset_version is not None:
        dv = str(expected_dataset_version).strip().lower()
        if dv not in MASTER_DATASET_SCHEMA_BY_VERSION:
            raise ValueError(
                f"Invalid expected_dataset_version {expected_dataset_version!r}; "
                f"expected one of {VALID_MASTER_DATASET_VERSIONS}"
            )
        if eff_expected_schema is None:
            eff_expected_schema = MASTER_DATASET_SCHEMA_BY_VERSION[dv]
        if eff_req_cont is None:
            if dv == "v10_continuo":
                eff_req_cont = True
            elif dv == "v10":
                eff_req_cont = False

    checked: dict[str, Any] = {}
    req_keys = (
        "charts_v8",
        "fundamentals_v8",
        "news_v8",
        "macro_v8_regime",
        "modality_observed_masks",
        "fundamental_staleness_days",
        "universe_index",
    )
    for mkt in markets:
        mkt_u = str(mkt).strip().upper()
        if mkt_u not in ("US", "CN"):
            raise ValueError(f"FM-8 invalid market {mkt!r}; expected US or CN")
        other = "CN" if mkt_u == "US" else "US"
        found = _find_master_manifest_for_market(master_v8_dir, mkt_u)
        if found is None:
            foreign = _find_master_manifest_for_market(master_v8_dir, other)
            if foreign is not None:
                raise ValueError(
                    f"FM-8 master v8 mismatch in {master_v8_dir}: "
                    f"found {other} manifest ({foreign.name}) while requesting {mkt_u}"
                )
            raise FileNotFoundError(f"Master v8 manifest missing for {mkt_u} under {master_v8_dir}")
        data = load_json_or_gz(found)
        if not isinstance(data, Mapping):
            raise ValueError(f"Malformed master v8 manifest: {found}")
        m_mkt = str(data.get("market", "")).strip().upper()
        if m_mkt != mkt_u:
            raise ValueError(f"FM-8 master v8 mismatch in {found}: market={m_mkt!r} != {mkt_u!r}")
        raw_max_day = data.get("max_epoch_day")
        if (
            raw_max_day is None
            or isinstance(raw_max_day, bool)
            or int(raw_max_day) >= PRE_2024_EPOCH_DAY_LIMIT
        ):
            raise ValueError(
                f"Pre-2024 holdout seal violation in {found}: max_epoch_day={raw_max_day!r} "
                f"(must be present and < {PRE_2024_EPOCH_DAY_LIMIT})"
            )
        assert_pre_2024_seal(data, path=f"master_v8:{mkt_u}")
        if data.get("gates_passed") is not True:
            raise RuntimeError(f"Master v8 bundle failed prefit gates: {found}")
        actual_sv = str(data.get("schema_version") or "master_multimodal_v8_sota_v1").strip()
        if eff_expected_schema is not None and actual_sv != eff_expected_schema:
            raise ValueError(
                f"Master dataset schema_version mismatch in {found}: "
                f"got {actual_sv!r}, expected {eff_expected_schema!r}"
            )

        cont_rel = str(data.get("continuous_century_extension") or "").strip()
        era_mode = str(data.get("dataset_era_mode") or "").strip()
        has_cont_ext = bool(cont_rel)
        base = found.parent
        if eff_req_cont is True and not has_cont_ext:
            raise ValueError(
                f"Master v10_continuo era mismatch in {found}: missing "
                f"continuous_century_extension (got dataset_era_mode={era_mode!r}); "
                f"refusing to substitute Dataset 1 Modern for Dataset 2 Continuous 1926-2023!"
            )
        if eff_req_cont is False and has_cont_ext:
            raise ValueError(
                f"Master v10 modern era mismatch in {found}: unexpected "
                f"continuous_century_extension={cont_rel!r} (dataset_era_mode={era_mode!r}); "
                f"refusing to mix Dataset 2 Continuous into Dataset 1 Modern 2000-2023!"
            )

        files_map = data.get("files")
        idx_rel = files_map.get("universe_index") if isinstance(files_map, Mapping) else None
        idx_path = (base / str(idx_rel)) if idx_rel else (base / f"universe_index_{mkt_u}.npz")
        if idx_path.is_file():
            import numpy as _np

            with _np.load(idx_path, allow_pickle=False) as iz:
                if "session_epochs" not in iz:
                    raise ValueError(f"Master universe_index missing session_epochs: {idx_path}")
                raw_ep = _np.asarray(iz["session_epochs"])
                if (
                    raw_ep.ndim != 1
                    or len(raw_ep) <= 0
                    or raw_ep.dtype == _np.bool_
                    or not _np.issubdtype(raw_ep.dtype, _np.integer)
                ):
                    raise ValueError(
                        f"Master universe_index invalid session_epochs in {idx_path}: "
                        f"shape={raw_ep.shape}, dtype={raw_ep.dtype}"
                    )
                max_idx_ep = int(_np.max(raw_ep))
                if max_idx_ep >= PRE_2024_EPOCH_DAY_LIMIT:
                    raise ValueError(
                        f"Pre-2024 holdout seal violation in {idx_path}: "
                        f"max(session_epochs)={max_idx_ep} >= {PRE_2024_EPOCH_DAY_LIMIT}"
                    )
        if isinstance(files_map, Mapping):
            present_flags = [
                bool(files_map.get(k) and (base / str(files_map[k])).is_file()) for k in req_keys
            ]
            if all(present_flags):
                if has_cont_ext and not (base / cont_rel).is_file():
                    raise FileNotFoundError(
                        f"Master v10_continuo missing continuous_century_extension file: "
                        f"{base / cont_rel}"
                    )
                src_p = str(REPO_ROOT / "src")
                if src_p not in sys.path:
                    sys.path.insert(0, src_p)
                from mars_titan.data.multimodal_gap_filler_v8_sota import (
                    load_master_multimodal_v8_bundle,
                )

                load_master_multimodal_v8_bundle(base, market=mkt_u)
            elif any(present_flags):
                missing = [k for k, ok in zip(req_keys, present_flags, strict=True) if not ok]
                raise FileNotFoundError(
                    f"Master v8 bundle incomplete in {base}; missing files for keys={missing}"
                )

        d9_reg_dim = int(data.get("daily_v9_regime_n_features", 0) or 0)
        d9_ass_dim = int(data.get("daily_v9_asset_n_features", 0) or 0)
        base_v8_dim = int(data.get("total_v8_features", 80))
        tot_master_dim = int(
            data.get(
                "total_master_v10_features",
                data.get("total_master_v9_features", base_v8_dim + d9_reg_dim + d9_ass_dim),
            )
        )
        checked[mkt_u] = {
            "manifest": str(found),
            "schema_version": actual_sv,
            "dataset_sha256": str(data.get("dataset_sha256", "")),
            "max_epoch_day": int(raw_max_day),
            "total_v8_features": base_v8_dim,
            "daily_v9_regime_n_features": d9_reg_dim,
            "daily_v9_asset_n_features": d9_ass_dim,
            "total_master_features": tot_master_dim,
            "has_continuous_century_extension": has_cont_ext,
            "continuous_century_extension": cont_rel or None,
            "dataset_era_mode": era_mode or None,
        }
    return checked


def build_master_v10_command_for_node(
    *,
    python_bin: str,
    node: str,
    markets: Sequence[str],
    v10_dir: Path,
    century_dir: Path,
    lake_dir: Path,
    out_modern_dir: Path,
    out_continuous_dir: Path,
    package_dual_complete: bool = True,
    master_v9_dir: Path | None = None,
    prepared_root: Path | None = None,
) -> list[str]:
    """Build FM-8-isolated per-node CLI for Master v10.1 (moderno + continuo)."""
    norm_mkts = [str(m).strip().upper() for m in markets]
    if node == "node_a_us" and norm_mkts != ["US"]:
        raise ValueError(f"FM-8 node_a_us Master v10 auto-build is US-only, got {norm_mkts}")
    if node == "node_b_cn" and norm_mkts != ["CN"]:
        raise ValueError(f"FM-8 node_b_cn Master v10 auto-build is CN-only, got {norm_mkts}")
    if package_dual_complete:
        builder = REPO_ROOT / "scripts" / "build_two_complete_datasets_v10.py"
        return [
            python_bin,
            str(builder),
            "--v10-dir",
            str(v10_dir),
            "--century-dir",
            str(century_dir),
            "--lake-dir",
            str(lake_dir),
            "--out-modern-dir",
            str(out_modern_dir),
            "--out-continuous-dir",
            str(out_continuous_dir),
            "--markets",
            ",".join(norm_mkts),
        ]
    builder = REPO_ROOT / "scripts" / "build_master_multimodal_dataset_v10.py"
    return [
        python_bin,
        str(builder),
        "--master-v9-dir",
        str(master_v9_dir if master_v9_dir is not None else v10_dir.parent / "master_v9"),
        "--lake-v10-dir",
        str(lake_dir),
        "--prepared-root",
        str(prepared_root if prepared_root is not None else v10_dir.parent / "materialization"),
        "--out-v10-dir",
        str(v10_dir),
        "--out-century-dir",
        str(century_dir),
        "--markets",
        ",".join(norm_mkts),
    ]


def build_master_v9_command_for_node(
    *,
    python_bin: str,
    node: str,
    markets: Sequence[str],
    output_dir: Path,
    cache_dir: Path,
    v9_pit_cache_dir: Path | None = None,
    v8_baseline_dir: Path | None = None,
    d3_dir: Path | None = None,
    materialization_root: Path | None = None,
    external_multimodal_dir: Path | None = None,
    offline: bool = False,
) -> list[str]:
    """Build strictly per-node zero-collision `build_master_multimodal_dataset_v9.py` CLI."""
    norm_mkts = [str(m).strip().upper() for m in markets]
    if node == "node_a_us" and norm_mkts != ["US"]:
        raise ValueError(f"FM-8 node_a_us Master v9 auto-build is US-only, got {norm_mkts}")
    if node == "node_b_cn" and norm_mkts != ["CN"]:
        raise ValueError(f"FM-8 node_b_cn Master v9 auto-build is CN-only, got {norm_mkts}")
    builder = REPO_ROOT / "scripts" / "build_master_multimodal_dataset_v9.py"
    cmd: list[str] = [
        python_bin,
        str(builder),
        "--markets",
        *norm_mkts,
        "--output-dir",
        str(output_dir),
        "--cache-dir",
        str(cache_dir),
        "--strict-fail-on-2024",
    ]
    if v9_pit_cache_dir is not None:
        cmd.extend(["--v9-pit-cache-dir", str(v9_pit_cache_dir)])
    if v8_baseline_dir is not None:
        cmd.extend(["--v8-baseline-dir", str(v8_baseline_dir)])
    if d3_dir is not None:
        cmd.extend(["--d3-dir", str(d3_dir)])
    if materialization_root is not None:
        if (materialization_root / "prepared-v3.1").is_dir():
            cmd.extend(["--materialization-root", str(materialization_root)])
        elif (
            len(norm_mkts) == 1 and (materialization_root / norm_mkts[0] / "prepared-v3.1").is_dir()
        ):
            cmd.extend(["--materialization-root", str(materialization_root / norm_mkts[0])])
    if external_multimodal_dir is not None:
        cmd.extend(["--external-dir", str(external_multimodal_dir)])
        sec_cache = external_multimodal_dir / "_raw_cache"
        if sec_cache.is_dir():
            cmd.extend(["--secondary-cache-dir", str(sec_cache)])
    if offline:
        cmd.append("--offline")
    return cmd


def build_master_v8_command_for_node(
    *,
    python_bin: str,
    node: str,
    markets: Sequence[str],
    output_dir: Path,
    cache_dir: Path,
    materialization_root: Path | None = None,
    external_multimodal_dir: Path | None = None,
    offline: bool = False,
) -> list[str]:
    """Build strictly per-node zero-collision `build_master_multimodal_dataset_v8.py` CLI."""
    norm_mkts = [str(m).strip().upper() for m in markets]
    if node == "node_a_us" and norm_mkts != ["US"]:
        raise ValueError(f"FM-8 node_a_us Master v8 auto-build is US-only, got {norm_mkts}")
    if node == "node_b_cn" and norm_mkts != ["CN"]:
        raise ValueError(f"FM-8 node_b_cn Master v8 auto-build is CN-only, got {norm_mkts}")
    builder = REPO_ROOT / "scripts" / "build_master_multimodal_dataset_v8.py"
    cmd: list[str] = [
        python_bin,
        str(builder),
        "--markets",
        *norm_mkts,
        "--output-dir",
        str(output_dir),
        "--cache-dir",
        str(cache_dir),
        "--strict-fail-on-2024",
    ]
    if norm_mkts == ["CN"]:
        cmd.append("--skip-sec-edgar")
    if materialization_root is not None:
        if (materialization_root / "prepared-v3.1").is_dir():
            cmd.extend(["--materialization-root", str(materialization_root)])
        elif (
            len(norm_mkts) == 1 and (materialization_root / norm_mkts[0] / "prepared-v3.1").is_dir()
        ):
            cmd.extend(["--materialization-root", str(materialization_root / norm_mkts[0])])
    if external_multimodal_dir is not None:
        sec_cache = external_multimodal_dir / "_raw_cache"
        if sec_cache.is_dir():
            cmd.extend(["--secondary-cache-dir", str(sec_cache)])
    if offline:
        cmd.append("--offline")
    return cmd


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
    c_key = cache_key_for_commit_arch(git_state["commit"], sm_target)

    # 1. Zero-collision node-isolated layout (local fast SSD vs persistent Drive)
    layout = resolve_node_isolation_layout(
        drive_root=cfg.drive_root,
        work_root=cfg.work_root,
        campaign_id=cfg.campaign_id,
        node=cfg.node,
        cache_key=c_key,
        market=cfg.market,
    )
    eff_mkt = layout.effective_market
    eff_ceiling = int(
        cfg.max_epochs_safety if cfg.max_epochs_safety is not None else cfg.max_epochs
    )

    for d in (
        layout.local_run_dir,
        layout.local_staging_dir,
        layout.local_mat_dir,
        layout.local_triton_dir,
        layout.local_inductor_dir,
        layout.local_optuna_journal.parent,
        layout.drive_run_dir,
        layout.drive_cache_dir,
        layout.drive_optuna_journal.parent,
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Determine relay index & already-completed phases from prior Drive state
    relay_index = 1
    completed_phases: list[str] = []
    if layout.drive_resume_path.is_file():
        try:
            prev_state = json.loads(layout.drive_resume_path.read_text(encoding="utf-8"))
            relay_index = int(prev_state.get("next_relay_index", 1))
            if prev_state.get("suite") == cfg.suite and isinstance(
                prev_state.get("completed_phases"), list
            ):
                completed_phases = [str(x) for x in prev_state["completed_phases"]]
        except Exception:
            relay_index = 1
            completed_phases = []

    # 2. Pre-flight SSD, GPU, Strict-FP32 env, budget estimate, and <2024 manifest seal assertions
    free_ssd_gib = check_ssd_headroom(cfg.work_root, min_free_gib=cfg.min_free_ssd_gib)
    min_vram = 88.0 if sm_target == "sm_120" else 0.0
    runtime_info = probe_gpu_and_runtime(
        expected_target=sm_target,
        require_gpu=cfg.require_gpu and not cfg.dry_run,
        min_vram_gb=min_vram,
    )
    if cfg.manifest_path.is_file():
        assert_pre_2024_seal(load_json_or_gz(cfg.manifest_path), path="manifest")

    budget_est = estimate_node_campaign_budget(
        node=cfg.node,
        market=eff_mkt,
        hardware=cfg.hardware,
        suite=cfg.suite,
        families=cfg.families,
        stage=cfg.stage,
        seeds=cfg.seeds,
        mps_workers=cfg.mps_workers,
        stop_mode=cfg.stop_mode,
        min_epochs=cfg.min_epochs,
        max_epochs_safety=eff_ceiling,
        warmdown_epochs=cfg.warmdown_epochs,
        include_3mem=cfg.include_3mem,
        enable_autosize=cfg.enable_autosize,
        enable_jepa_pretrain=cfg.enable_jepa_pretrain,
        enable_interloop=cfg.enable_interloop,
        enable_consciousness=cfg.enable_consciousness,
        enable_riemannian_gauge=cfg.enable_riemannian_gauge,
        enable_apex_synthesis=cfg.enable_apex_synthesis,
        enable_completedp=cfg.enable_completedp,
        enable_10tf_fusion=cfg.enable_10tf_fusion,
        enable_obsessive_quant_toolkit=cfg.enable_obsessive_quant_toolkit,
        innovations_off=cfg.innovations_off,
        relay_hours=cfg.relay_hours,
        ccu_budget=float(cfg.ccu_budget),
        gpu_preload_sessions=cfg.gpu_preload_sessions,
        target_vram_util=cfg.target_vram_util,
        dataset_version=cfg.master_dataset_version,
        dual_era_mode=cfg.dual_era_mode,
        max_pre2000_sessions=cfg.max_pre2000_sessions,
        max_pre2000_assets=cfg.max_pre2000_assets,
    )

    sub_env = build_strict_fp32_env(
        hw_cfg,
        triton_cache_dir=layout.local_triton_dir,
        inductor_cache_dir=layout.local_inductor_dir,
        optuna_journal_path=layout.local_optuna_journal,
        node_id=cfg.node,
    )
    markets = ["US", "CN"] if eff_mkt == "ALL" else [eff_mkt]
    if cfg.external_multimodal_dir is not None and not cfg.innovations_off:
        verify_external_multimodal_dir(cfg.external_multimodal_dir, markets=markets)
        sub_env["MARS_TITAN_EXTERNAL_MULTIMODAL_DIR"] = str(cfg.external_multimodal_dir)

    # Pre-flight fail-closed checks for Master v8 / v9 / v10 / v10_continuo & Dual-Era roots
    eff_master_v8_dir: Path | None = None
    eff_master_v10_modern_dir: Path | None = cfg.master_v10_modern_dir
    eff_master_v10_continuo_dir: Path | None = cfg.master_v10_continuo_dir
    master_v8_verified: dict[str, Any] = {}
    master_v10_modern_verified: dict[str, Any] = {}
    master_v10_continuo_verified: dict[str, Any] = {}
    master_v8_auto_build_report: dict[str, Any] = {"enabled": False}
    if not cfg.innovations_off and not cfg.auto_build_master_v8:
        if cfg.dual_era_mode == "both":
            if eff_master_v10_modern_dir is not None:
                master_v10_modern_verified = verify_master_v8_dir(
                    eff_master_v10_modern_dir,
                    markets=markets,
                    expected_dataset_version="v10",
                )
            if eff_master_v10_continuo_dir is not None:
                master_v10_continuo_verified = verify_master_v8_dir(
                    eff_master_v10_continuo_dir,
                    markets=markets,
                    expected_dataset_version="v10_continuo",
                )
            if cfg.master_v8_dir is not None and not master_v10_modern_verified:
                master_v8_verified = verify_master_v8_dir(
                    cfg.master_v8_dir,
                    markets=markets,
                    expected_dataset_version=cfg.master_dataset_version,
                )
                eff_master_v8_dir = cfg.master_v8_dir
        elif cfg.dual_era_mode == "moderno_2000_2023":
            target_mod = eff_master_v10_modern_dir or cfg.master_v8_dir
            if target_mod is not None:
                master_v10_modern_verified = verify_master_v8_dir(
                    target_mod,
                    markets=markets,
                    expected_dataset_version="v10",
                )
                master_v8_verified = master_v10_modern_verified
                eff_master_v8_dir = target_mod
                eff_master_v10_modern_dir = target_mod
                sub_env["MARS_TITAN_MASTER_V8_DIR"] = str(target_mod)
        elif cfg.dual_era_mode == "continuo_1926_2023":
            target_cont = eff_master_v10_continuo_dir or cfg.master_v8_dir
            if target_cont is not None:
                master_v10_continuo_verified = verify_master_v8_dir(
                    target_cont,
                    markets=markets,
                    expected_dataset_version="v10_continuo",
                )
                master_v8_verified = master_v10_continuo_verified
                eff_master_v8_dir = target_cont
                eff_master_v10_continuo_dir = target_cont
                sub_env["MARS_TITAN_MASTER_V8_DIR"] = str(target_cont)
                sub_env["MARS_TITAN_MAX_PRE2000_ASSETS"] = str(int(cfg.max_pre2000_assets))
        elif cfg.master_v8_dir is not None:
            exp_dv = (
                cfg.master_dataset_version
                if cfg.master_dataset_version in ("v9", "v10", "v10_continuo")
                else None
            )
            master_v8_verified = verify_master_v8_dir(
                cfg.master_v8_dir,
                markets=markets,
                expected_dataset_version=exp_dv,
            )
            eff_master_v8_dir = cfg.master_v8_dir
            sub_env["MARS_TITAN_MASTER_V8_DIR"] = str(eff_master_v8_dir)
            if cfg.master_dataset_version == "v10_continuo":
                sub_env["MARS_TITAN_MAX_PRE2000_ASSETS"] = str(int(cfg.max_pre2000_assets))
    verify_strict_fp32_env(sub_env, target=sm_target)

    # 3. Restore prior outputs FIRST (so current relay fingerprint is NEVER overwritten!),
    # plus persistent caches & Optuna journal
    prior_restore = sync_directory_atomic(
        layout.drive_run_dir, layout.local_run_dir, compute_sha256=False
    )
    cache_restore = restore_persistent_caches(
        drive_cache_dir=layout.drive_cache_dir,
        local_cache_dir=layout.local_cache_dir,
        drive_optuna_journal=layout.drive_optuna_journal,
        local_optuna_journal=layout.local_optuna_journal,
    )

    # Emit current relay's machine fingerprint JSON (current + per-relay historical archive)
    fingerprint = build_machine_fingerprint(
        campaign_id=cfg.campaign_id,
        relay_index=relay_index,
        hw_cfg=hw_cfg,
        runtime_info=runtime_info,
        git_state=git_state,
        work_root=layout.local_node_root,
        drive_root=layout.drive_node_root,
        free_ssd_gib=free_ssd_gib,
        env=sub_env,
        node=cfg.node,
        effective_market=eff_mkt,
        budget_estimate=budget_est,
    )
    atomic_write_json(layout.local_run_dir / "machine_fingerprint.json", fingerprint)
    atomic_write_json(
        layout.local_run_dir / f"machine_fingerprint_relay_{relay_index:03d}.json", fingerprint
    )

    # 4. Stage pre-2024 compressed market bundles Drive -> fast local SSD (FM-8 separated)
    staging_report = stage_pre2024_bundles_to_ssd(
        drive_bundles_dir=layout.drive_bundles_dir,
        work_staging_dir=layout.local_staging_dir,
        work_materialization_dir=layout.local_mat_dir,
        markets=markets,
        min_free_gib=cfg.min_free_ssd_gib,
    )

    # 4b. Optional Wave-8A/9D/10 Master v8/v9/v10/v10_continuo per-node auto-build AFTER SSD staging
    if not cfg.innovations_off and cfg.auto_build_master_v8:
        expected_schema = MASTER_DATASET_SCHEMA_BY_VERSION[cfg.master_dataset_version]
        if cfg.master_dataset_version == "v10_continuo":
            default_master_dir = layout.drive_master_v10_continuo_dir
        elif cfg.master_dataset_version == "v10":
            default_master_dir = layout.drive_master_v10_modern_dir
        elif cfg.master_dataset_version == "v9":
            default_master_dir = layout.drive_master_v9_dir
        else:
            default_master_dir = layout.drive_master_v8_dir
        target_v8_dir = cfg.master_v8_dir if cfg.master_v8_dir is not None else default_master_dir
        missing_v8: list[str] = []
        for m in markets:
            found_man = _find_master_manifest_for_market(target_v8_dir, m)
            if found_man is None:
                missing_v8.append(m)
                continue
            existing_data = load_json_or_gz(found_man)
            if not isinstance(existing_data, Mapping):
                raise ValueError(f"Malformed master manifest: {found_man}")
            actual_sv = str(
                existing_data.get("schema_version") or "master_multimodal_v8_sota_v1"
            ).strip()
            if actual_sv != expected_schema:
                raise ValueError(
                    f"Master dataset schema_version mismatch in {found_man}: "
                    f"got {actual_sv!r}, expected {expected_schema!r} for "
                    f"master_dataset_version={cfg.master_dataset_version!r} "
                    f"(refusing to reuse or clobber incompatible dataset directory!)"
                )
            has_cont = bool(str(existing_data.get("continuous_century_extension") or "").strip())
            if cfg.master_dataset_version == "v10_continuo" and not has_cont:
                raise ValueError(
                    f"Master v10_continuo era mismatch in {found_man}: missing "
                    f"continuous_century_extension (refusing to reuse modern-only directory!)"
                )
            if cfg.master_dataset_version == "v10" and has_cont:
                raise ValueError(
                    f"Master v10 modern era mismatch in {found_man}: found "
                    f"continuous_century_extension (refusing to reuse continuous directory!)"
                )
        if missing_v8:
            if cfg.master_dataset_version in ("v10", "v10_continuo"):
                v8_cmd = build_master_v10_command_for_node(
                    python_bin=cfg.python_bin,
                    node=cfg.node,
                    markets=missing_v8,
                    v10_dir=layout.drive_node_root / "master_v10_core",
                    century_dir=(
                        cfg.v10_century_dir
                        if cfg.v10_century_dir is not None
                        else (layout.drive_node_root / "century_pre2000")
                    ),
                    lake_dir=(
                        cfg.v10_lake_dir
                        if cfg.v10_lake_dir is not None
                        else (layout.drive_node_root / "lake_v10")
                    ),
                    out_modern_dir=(
                        cfg.master_v10_modern_dir
                        if cfg.master_v10_modern_dir is not None
                        else layout.drive_master_v10_modern_dir
                    ),
                    out_continuous_dir=(
                        cfg.master_v10_continuo_dir
                        if cfg.master_v10_continuo_dir is not None
                        else layout.drive_master_v10_continuo_dir
                    ),
                    package_dual_complete=True,
                )
            elif cfg.master_dataset_version == "v9":
                v8_cmd = build_master_v9_command_for_node(
                    python_bin=cfg.python_bin,
                    node=cfg.node,
                    markets=missing_v8,
                    output_dir=target_v8_dir,
                    cache_dir=layout.drive_master_v8_cache_dir,
                    v9_pit_cache_dir=cfg.v9_pit_cache_dir,
                    materialization_root=layout.local_mat_dir,
                    external_multimodal_dir=cfg.external_multimodal_dir,
                )
            else:
                v8_cmd = build_master_v8_command_for_node(
                    python_bin=cfg.python_bin,
                    node=cfg.node,
                    markets=missing_v8,
                    output_dir=target_v8_dir,
                    cache_dir=layout.drive_master_v8_cache_dir,
                    materialization_root=layout.local_mat_dir,
                    external_multimodal_dir=cfg.external_multimodal_dir,
                )
            master_v8_auto_build_report = {
                "enabled": True,
                "dataset_version": cfg.master_dataset_version,
                "expected_schema_version": expected_schema,
                "markets_planned": missing_v8,
                "output_dir": str(target_v8_dir),
                "cache_dir": str(layout.drive_master_v8_cache_dir),
                "cmd": v8_cmd,
                "dry_run": bool(cfg.dry_run),
            }
            if not cfg.dry_run:
                target_v8_dir.mkdir(parents=True, exist_ok=True)
                layout.drive_master_v8_cache_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(v8_cmd, env=sub_env, check=True)
                master_v8_verified = verify_master_v8_dir(
                    target_v8_dir,
                    markets=markets,
                    expected_dataset_version=cfg.master_dataset_version,
                )
        else:
            master_v8_auto_build_report = {
                "enabled": True,
                "dataset_version": cfg.master_dataset_version,
                "expected_schema_version": expected_schema,
                "reused_existing": True,
                "output_dir": str(target_v8_dir),
            }
            master_v8_verified = verify_master_v8_dir(
                target_v8_dir,
                markets=markets,
                expected_dataset_version=cfg.master_dataset_version,
            )
        eff_master_v8_dir = target_v8_dir
        sub_env["MARS_TITAN_MASTER_V8_DIR"] = str(eff_master_v8_dir)
        if cfg.master_dataset_version == "v10_continuo":
            sub_env["MARS_TITAN_MAX_PRE2000_ASSETS"] = str(int(cfg.max_pre2000_assets))
        if cfg.master_dataset_version == "v10":
            eff_master_v10_modern_dir = eff_master_v10_modern_dir or target_v8_dir
        elif cfg.master_dataset_version == "v10_continuo":
            eff_master_v10_continuo_dir = eff_master_v10_continuo_dir or target_v8_dir

    suite_phases = build_suite_phases(
        cfg,
        local_materialization_dir=layout.local_mat_dir,
        local_run_dir=layout.local_run_dir,
        effective_market=eff_mkt,
        master_v8_dir_override=eff_master_v8_dir,
        master_v10_modern_dir_override=eff_master_v10_modern_dir,
        master_v10_continuo_dir_override=eff_master_v10_continuo_dir,
    )

    # 5. Start background periodic atomic sync daemon
    sync_daemon = PeriodicAtomicSyncDaemon(
        local_run_dir=layout.local_run_dir,
        drive_run_dir=layout.drive_run_dir,
        local_cache_dir=layout.local_cache_dir,
        drive_cache_dir=layout.drive_cache_dir,
        local_optuna_journal=layout.local_optuna_journal,
        drive_optuna_journal=layout.drive_optuna_journal,
        interval_seconds=cfg.sync_interval_minutes * 60.0,
        campaign_id=cfg.campaign_id,
        node=cfg.node,
        effective_market=eff_mkt,
        remote_subpath=layout.remote_subpath,
        drive_node_export_manifest=layout.drive_node_export_manifest,
        drive_locked_manifest=layout.drive_locked_manifest,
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
                if (
                    p_name == "baselines_off"
                    or phase_env.get("MARS_TITAN_INNOVATIONS_MODE", "").strip().lower() == "off"
                ):
                    phase_env.pop("MARS_TITAN_EXTERNAL_MULTIMODAL_DIR", None)
                    phase_env.pop("MARS_TITAN_MASTER_V8_DIR", None)
                    phase_env.pop("MARS_TITAN_MASTER_DATASET_VERSION", None)
                    phase_env.pop("MARS_TITAN_DUAL_ERA_MODE", None)
                    phase_env.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)
                    phase_env.pop("MARS_TITAN_MAX_PRE2000_SESSIONS", None)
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
            (layout.local_run_dir / "dry_run_launcher.log").write_text(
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
                if (
                    p_name == "baselines_off"
                    or phase_env.get("MARS_TITAN_INNOVATIONS_MODE", "").strip().lower() == "off"
                ):
                    phase_env.pop("MARS_TITAN_EXTERNAL_MULTIMODAL_DIR", None)
                    phase_env.pop("MARS_TITAN_MASTER_V8_DIR", None)
                    phase_env.pop("MARS_TITAN_MASTER_DATASET_VERSION", None)
                    phase_env.pop("MARS_TITAN_DUAL_ERA_MODE", None)
                    phase_env.pop("MARS_TITAN_MAX_PRE2000_ASSETS", None)
                    phase_env.pop("MARS_TITAN_MAX_PRE2000_SESSIONS", None)
                worker_log_path = layout.local_run_dir / f"relay_{relay_index:03d}_{p_name}.log"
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
            # Automatic Wave-7E Brutal Zero-Cheating Benchmark after clean phase completion
            if status == "completed" and cfg.run_brutal_benchmark and not cfg.worker_cmd_override:
                src_p = str(REPO_ROOT / "src")
                if src_p not in sys.path:
                    sys.path.insert(0, src_p)
                from mars_titan.evaluation.rtx_pro_6000_brutal_benchmark import (
                    evaluate_directory_brutal_benchmark,
                )

                for bm_mkt in markets:
                    evaluate_directory_brutal_benchmark(
                        run_dir=layout.local_run_dir,
                        market=bm_mkt,
                        gross_floor=float(cfg.gross_floor),
                    )
    finally:
        sync_daemon.stop()
        if in_main_thread and old_sigterm is not None and old_sigint is not None:
            signal.signal(signal.SIGTERM, old_sigterm)
            signal.signal(signal.SIGINT, old_sigint)

        # Final verified SHA-256 atomic sync BEFORE writing resume state & unassigning;
        # enforce C02 artifact completeness on completed non-dry-run campaigns!
        require_complete_final = (not bool(cfg.dry_run)) and (status == "completed")
        final_sync_report = sync_daemon.sync_once(
            verify_sha256=True,
            tag="final",
            require_artifact_complete=require_complete_final,
        )

        resume_state: dict[str, Any] = {
            "schema_version": "2.0.0",
            "updated_utc": utc_now_iso(),
            "campaign_id": cfg.campaign_id,
            "node": cfg.node,
            "effective_market": eff_mkt,
            "hardware": cfg.hardware,
            "target": sm_target,
            "suite": cfg.suite,
            "mode": cfg.mode,
            "stop_mode": cfg.stop_mode,
            "min_epochs": int(cfg.min_epochs),
            "max_epochs": eff_ceiling,
            "max_epochs_safety": eff_ceiling,
            "patience": int(cfg.patience),
            "warmdown_epochs": int(cfg.warmdown_epochs),
            "enable_noise_purity": bool(cfg.enable_noise_purity and not cfg.innovations_off),
            "enable_jepa_pretrain": bool(cfg.enable_jepa_pretrain and not cfg.innovations_off),
            "enable_negative_aware": bool(cfg.enable_negative_aware and not cfg.innovations_off),
            "enable_wave7_noise_rejection": bool(
                cfg.enable_wave7_noise_rejection and not cfg.innovations_off
            ),
            "enable_interloop": bool(cfg.enable_interloop and not cfg.innovations_off),
            "enable_consciousness": bool(cfg.enable_consciousness and not cfg.innovations_off),
            "enable_riemannian_gauge": bool(
                cfg.enable_riemannian_gauge and not cfg.innovations_off
            ),
            "enable_apex_synthesis": bool(cfg.enable_apex_synthesis and not cfg.innovations_off),
            "enable_completedp": bool(cfg.enable_completedp and not cfg.innovations_off),
            "enable_10tf_fusion": bool(cfg.enable_10tf_fusion and not cfg.innovations_off),
            "enable_obsessive_quant_toolkit": bool(
                cfg.enable_obsessive_quant_toolkit and not cfg.innovations_off
            ),
            "enable_wave6b_rl": bool(cfg.enable_wave6b_rl and not cfg.innovations_off),
            "enable_wave6c_post": bool(cfg.enable_wave6c_post and not cfg.innovations_off),
            "enable_autosize": bool(cfg.enable_autosize),
            "master_v8_dir": (
                str(eff_master_v8_dir)
                if (eff_master_v8_dir is not None and not cfg.innovations_off)
                else None
            ),
            "master_dataset_version": str(cfg.master_dataset_version),
            "dual_era_mode": str(cfg.dual_era_mode),
            "max_pre2000_assets": int(cfg.max_pre2000_assets),
            "max_pre2000_sessions": int(cfg.max_pre2000_sessions),
            "master_v10_modern_dir": (
                str(eff_master_v10_modern_dir)
                if (eff_master_v10_modern_dir is not None and not cfg.innovations_off)
                else None
            ),
            "master_v10_continuo_dir": (
                str(eff_master_v10_continuo_dir)
                if (eff_master_v10_continuo_dir is not None and not cfg.innovations_off)
                else None
            ),
            "master_v8_verified": master_v8_verified,
            "master_v10_modern_verified": master_v10_modern_verified,
            "master_v10_continuo_verified": master_v10_continuo_verified,
            "auto_build_master_v8": bool(cfg.auto_build_master_v8 and not cfg.innovations_off),
            "master_v8_auto_build": master_v8_auto_build_report,
            "gross_floor": float(cfg.gross_floor),
            "innovations_off": bool(cfg.innovations_off),
            "relay_index": relay_index,
            "next_relay_index": relay_index + 1,
            "status": status,
            "child_returncode": child_rc,
            "elapsed_sec": round(time.monotonic() - t_start, 3),
            "cache_key": c_key,
            "drive_node_root": str(layout.drive_node_root),
            "drive_run_dir": str(layout.drive_run_dir),
            "local_run_dir": str(layout.local_run_dir),
            "planned_phases": [p[0] for p in suite_phases],
            "completed_phases": completed_phases,
            "prior_restore_copied": int(prior_restore["copied"]),
            "cache_restore": cache_restore,
            "staging_report": staging_report,
            "budget_estimate": budget_est,
            "periodic_sync_count": int(sync_daemon.sync_count),
            "final_sync_verified": bool(final_sync_report.get("verified_ok", False)),
            "export_manifest_sha256": str(final_sync_report.get("export_manifest_sha256", "")),
            "final_sync_mismatches": list(final_sync_report.get("mismatches", [])),
            "launcher_commands": {p[0]: p[2] for p in suite_phases},
        }
        atomic_write_json(layout.local_run_dir / "relay_resume_state.json", resume_state)
        atomic_write_json(layout.drive_resume_path, resume_state)

    unassign_res = maybe_auto_unassign(
        auto_unassign=cfg.auto_unassign and not cfg.dry_run,
        final_sync_verified=bool(final_sync_report.get("verified_ok", False)),
        unassign_fn=unassign_fn,
    )
    resume_state["auto_unassign"] = unassign_res
    atomic_write_json(layout.local_run_dir / "relay_resume_state.json", resume_state)
    atomic_write_json(layout.drive_resume_path, resume_state)
    return resume_state


# ---------------------------------------------------------------------------
# 6B. `--merge-nodes`: SHA-256 Verified FM-8 Unified Final PhD Leaderboard
# ---------------------------------------------------------------------------


def _verify_node_export_for_merge(
    *,
    run_dir: Path,
    expected_node: str,
    expected_market: str,
) -> dict[str, Any]:
    """Verify 100% SHA-256, pre-2024 seal, & FM-8 isolation of a completed node export."""
    manifest_path = run_dir / "export_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing export_manifest.json for {expected_node} at {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
        raise ValueError(f"Malformed export_manifest.json at {manifest_path}")
    if manifest.get("verified_ok") is not True:
        raise RuntimeError(
            f"Refusing to merge unverified export for {expected_node}: "
            f"verified_ok={manifest.get('verified_ok')!r}, mismatches={manifest.get('mismatches')}"
        )
    assert_pre_2024_seal(manifest, path=f"merge:{expected_node}:export_manifest")

    man_node = manifest.get("node")
    if man_node is not None and str(man_node) != expected_node:
        raise ValueError(
            f"FM-8 node mismatch in {manifest_path}: got node={man_node!r}, "
            f"expected {expected_node!r}"
        )
    man_mkt = manifest.get("market")
    if man_mkt is not None and str(man_mkt).upper() != expected_market:
        raise ValueError(
            f"FM-8 market mismatch in {manifest_path}: got market={man_mkt!r}, "
            f"expected {expected_market!r}"
        )

    forbidden_mkt = "CN" if expected_market == "US" else "US"
    run_dir_res = run_dir.resolve()
    weight_files: list[str] = []
    for rel in sorted(manifest["files"].keys()):
        rel_p = Path(rel)
        parts = rel_p.parts
        # S02 fix: fail closed BEFORE touching/hashing any file outside run_dir or via symlink.
        if rel_p.is_absolute() or ".." in parts:
            raise ValueError(
                f"S02 path-confinement violation in {expected_node}: invalid relative path {rel!r}"
            )
        cand = run_dir / rel_p
        if cand.is_symlink():
            raise ValueError(
                f"S02 symlink violation in {expected_node}: symlink forbidden in manifest ({rel!r})"
            )
        if not cand.resolve().is_relative_to(run_dir_res):
            raise ValueError(
                f"S02 confinement violation in {expected_node}: {rel!r} escapes {run_dir_res}"
            )
        if forbidden_mkt in parts:
            raise ValueError(
                f"FM-8 isolation violation in {expected_node}: found foreign market path {rel!r}"
            )
        if rel.endswith((".pt", ".pth", ".ckpt", ".safetensors")):
            weight_files.append(rel)

    ok_sha, mismatches = verify_synced_manifest(run_dir, manifest["files"])
    if not ok_sha:
        raise RuntimeError(
            f"SHA-256 verification FAILED for {expected_node} ({run_dir}): {mismatches}"
        )

    return {
        "node": expected_node,
        "market": expected_market,
        "run_dir": str(run_dir),
        "export_manifest_path": str(manifest_path),
        "export_manifest_sha256": sha256_file(manifest_path),
        "file_count": len(manifest["files"]),
        "total_bytes": int(manifest.get("total_bytes", 0)),
        "isolated_weight_files_count": len(weight_files),
        "files": manifest["files"],
    }


def _collect_node_leaderboard_rows(
    *,
    run_dir: Path,
    expected_market: str,
    files_map: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract audited metric rows & locked dataset_sha256 from one FM-8 isolated node."""
    rows_by_key: dict[tuple[str, str, str, bool], dict[str, Any]] = {}
    locked_meta: dict[str, Any] = {}

    for rel in sorted(files_map.keys()):
        fpath = run_dir / rel
        if not fpath.is_file():
            continue
        name = fpath.name
        rel_parts = Path(rel).parts
        base_phase = "baselines_off" if "baselines_off" in rel_parts else "champions_on"
        if "era_continuo_1926_2023" in rel_parts:
            phase = f"era_continuo_1926_2023/{base_phase}"
        elif "era_moderno_2000_2023" in rel_parts:
            phase = f"era_moderno_2000_2023/{base_phase}"
        else:
            phase = base_phase

        if name == f"locked_full_dataset_manifest_{expected_market}.json":
            data = load_json_or_gz(fpath)
            assert_pre_2024_seal(data, path=f"{expected_market}:{rel}")
            locked_meta = {
                "path": rel,
                "dataset_sha256": data.get("dataset_sha256", ""),
                "max_epoch_day": data.get("max_epoch_day"),
            }
            continue

        if name.endswith(".jsonl.gz"):
            if name == "epoch_telemetry.jsonl.gz" or name.endswith("_telemetry.jsonl.gz"):
                continue
            with gzip.open(fpath, "rt", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    assert_pre_2024_seal(rec, path=f"{expected_market}:{rel}")
                    rec_mkt = str(rec.get("market", expected_market)).upper()
                    if rec_mkt != expected_market:
                        raise ValueError(
                            f"FM-8 violation inside {rel}: record market={rec_mkt!r} "
                            f"!= {expected_market!r}"
                        )
                    cid = str(rec.get("champion_id", rec.get("model", "unknown")))
                    regime = str(rec.get("regime", f"{expected_market}_FULL"))
                    innov_off = bool(rec.get("innovations_off", phase == "baselines_off"))
                    key = (regime, cid, phase, innov_off)
                    bucket = rows_by_key.setdefault(
                        key,
                        {
                            "market": expected_market,
                            "regime": regime,
                            "champion_id": cid,
                            "phase": phase,
                            "innovations_off": innov_off,
                            "seeds": [],
                            "rank_ic_vals": [],
                            "sr_1x_vals": [],
                            "sr_2x_vals": [],
                            "max_dd_1x_vals": [],
                            "max_dd_2x_vals": [],
                            "turnover_vals": [],
                            "gross_vals": [],
                            "epochs_run_vals": [],
                            "interloop_depth_vals": [],
                            "interloop_lcka_vals": [],
                            "stop_reasons": [],
                            "gates_passed": None,
                        },
                    )
                    if rec.get("seed") is not None:
                        bucket["seeds"].append(int(rec["seed"]))
                    for src_keys, dst_k in (
                        (("oos_rank_ic", "rank_ic"), "rank_ic_vals"),
                        (("oos_sr_1x", "oos_net_sharpe_1x", "sr_1x"), "sr_1x_vals"),
                        (("oos_sr_2x", "oos_net_sharpe_2x", "sr_2x"), "sr_2x_vals"),
                        (("oos_max_dd_1x",), "max_dd_1x_vals"),
                        (("oos_max_dd_2x",), "max_dd_2x_vals"),
                        (("oos_turnover",), "turnover_vals"),
                        (("oos_mean_gross_exposure", "mean_gross_exposure"), "gross_vals"),
                        (("epochs_run",), "epochs_run_vals"),
                        (
                            ("oos_interloop_mean_depth", "interloop_mean_depth"),
                            "interloop_depth_vals",
                        ),
                        (("oos_interloop_lcka", "interloop_lcka"), "interloop_lcka_vals"),
                    ):
                        for sk in src_keys:
                            v = rec.get(sk)
                            if v is not None and math.isfinite(float(v)):
                                bucket[dst_k].append(float(v))
                                break
                    if rec.get("stop_reason"):
                        bucket["stop_reasons"].append(str(rec["stop_reason"]))
            continue

        if name.startswith("stage6_certification_") and name.endswith(".json"):
            cert = load_json_or_gz(fpath)
            assert_pre_2024_seal(cert, path=f"{expected_market}:{rel}")
            cert_mkt = str(cert.get("market", expected_market)).upper()
            if cert_mkt != expected_market:
                raise ValueError(
                    f"FM-8 violation in certification {rel}: market={cert_mkt!r} "
                    f"!= {expected_market!r}"
                )
            regime = str(cert.get("regime", f"{expected_market}_FULL"))
            innov_off = phase == "baselines_off"
            for cid, mrep in (cert.get("models") or {}).items():
                if not isinstance(mrep, Mapping):
                    continue
                key = (regime, str(cid), phase, innov_off)
                bucket = rows_by_key.setdefault(
                    key,
                    {
                        "market": expected_market,
                        "regime": regime,
                        "champion_id": str(cid),
                        "phase": phase,
                        "innovations_off": innov_off,
                        "seeds": [],
                        "rank_ic_vals": [],
                        "sr_1x_vals": [],
                        "sr_2x_vals": [],
                        "max_dd_1x_vals": [],
                        "max_dd_2x_vals": [],
                        "turnover_vals": [],
                        "gross_vals": [],
                        "epochs_run_vals": [],
                        "interloop_depth_vals": [],
                        "interloop_lcka_vals": [],
                        "stop_reasons": [],
                        "gates_passed": None,
                    },
                )
                sc = mrep.get("scorecard") or {}
                if isinstance(sc, Mapping) and sc.get("passed") is not None:
                    bucket["gates_passed"] = int(sc["passed"])
                elif mrep.get("gates_passed") is not None:
                    bucket["gates_passed"] = int(mrep["gates_passed"])

    def _mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 6) if xs else None

    rows: list[dict[str, Any]] = []
    for b in rows_by_key.values():
        rows.append(
            {
                "market": b["market"],
                "regime": b["regime"],
                "champion_id": b["champion_id"],
                "phase": b["phase"],
                "innovations_off": b["innovations_off"],
                "n_seeds": len(set(b["seeds"])) if b["seeds"] else len(b["rank_ic_vals"]),
                "mean_oos_rank_ic": _mean(b["rank_ic_vals"]),
                "mean_oos_sr_1x": _mean(b["sr_1x_vals"]),
                "mean_oos_sr_2x": _mean(b["sr_2x_vals"]),
                "mean_oos_max_dd_1x": _mean(b["max_dd_1x_vals"]),
                "mean_oos_max_dd_2x": _mean(b["max_dd_2x_vals"]),
                "mean_oos_turnover": _mean(b["turnover_vals"]),
                "mean_gross_exposure": _mean(b["gross_vals"]),
                "mean_epochs_run": _mean(b["epochs_run_vals"]),
                "mean_interloop_depth": _mean(b["interloop_depth_vals"]),
                "mean_interloop_lcka": _mean(b["interloop_lcka_vals"]),
                "stop_reasons": sorted(set(b["stop_reasons"])),
                "gates_passed": b["gates_passed"],
            }
        )
    rows.sort(
        key=lambda r: (
            r["innovations_off"],
            -(r["mean_oos_sr_2x"] if r["mean_oos_sr_2x"] is not None else -1e9),
            -(r["mean_oos_rank_ic"] if r["mean_oos_rank_ic"] is not None else -1e9),
            r["champion_id"],
        )
    )
    return rows, locked_meta


def _compute_paired_ablation_deltas(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    on_map = {
        (r["market"], r["regime"], r["champion_id"]): r for r in rows if not r["innovations_off"]
    }
    off_map = {
        (r["market"], r["regime"], r["champion_id"]): r for r in rows if r["innovations_off"]
    }
    deltas: list[dict[str, Any]] = []
    for key in sorted(set(on_map) & set(off_map)):
        r_on = on_map[key]
        r_off = off_map[key]

        def _diff(
            metric: str,
            row_on: Mapping[str, Any] = r_on,
            row_off: Mapping[str, Any] = r_off,
        ) -> float | None:
            v1, v0 = row_on.get(metric), row_off.get(metric)
            if v1 is None or v0 is None:
                return None
            return round(float(v1) - float(v0), 6)

        deltas.append(
            {
                "market": key[0],
                "regime": key[1],
                "champion_id": key[2],
                "delta_rank_ic": _diff("mean_oos_rank_ic"),
                "delta_sr_1x": _diff("mean_oos_sr_1x"),
                "delta_sr_2x": _diff("mean_oos_sr_2x"),
                "delta_max_dd_2x": _diff("mean_oos_max_dd_2x"),
            }
        )
    return deltas


def _render_unified_leaderboard_md(payload: Mapping[str, Any]) -> str:
    lines: list[str] = [
        f"# MARS-TITAN Unified Final PhD Leaderboard — `{payload['campaign_id']}`",
        "",
        f"- **Generated UTC:** `{payload['generated_utc']}`",
        f"- **Pre-2024 Holdout Seal:** `epoch_day < {PRE_2024_EPOCH_DAY_LIMIT}` (Verified)",
        "- **FM-8 Market Isolation:** `TRUE` — US (`node_a_us`) and CN (`node_b_cn`) training "
        "weights are **NEVER** pooled, averaged, or copied across markets.",
        f"- **Node A (US) Export SHA-256:** `{payload['node_a_us']['export_manifest_sha256']}` "
        f"(`{payload['node_a_us']['file_count']}` verified files)",
        f"- **Node B (CN) Export SHA-256:** `{payload['node_b_cn']['export_manifest_sha256']}` "
        f"(`{payload['node_b_cn']['file_count']}` verified files)",
        "",
    ]

    def _fmt(v: Any) -> str:
        if v is None:
            return "-"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    for title, rows in (
        ("## Node A — US Full History (2000-2023, <2024 Sealed)", payload["us_leaderboard"]),
        (
            "## Node B — CN Full History (2006-2023, T+1 + 10bps Stamp Duty + CSI 300)",
            payload["cn_leaderboard"],
        ),
    ):
        lines.append(title)
        lines.append("")
        lines.append(
            "| Regime | Champion | Phase | Seeds | RankIC | SR1x | SR2x | MaxDD2x | "
            "Gross | LoopDepth | LoopCKA | Epochs | Gates |"
        )
        lines.append(
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |"
        )
        if not rows:
            lines.append(
                "| - | (no evaluated records yet) | - | 0 | - | - | - | - | - | - | - | - | - |"
            )
        else:
            for r in rows:
                lines.append(
                    f"| {r['regime']} | `{r['champion_id']}` | {r['phase']} | {r['n_seeds']} | "
                    f"{_fmt(r['mean_oos_rank_ic'])} | {_fmt(r['mean_oos_sr_1x'])} | "
                    f"{_fmt(r['mean_oos_sr_2x'])} | {_fmt(r['mean_oos_max_dd_2x'])} | "
                    f"{_fmt(r['mean_gross_exposure'])} | {_fmt(r.get('mean_interloop_depth'))} | "
                    f"{_fmt(r.get('mean_interloop_lcka'))} | {_fmt(r['mean_epochs_run'])} | "
                    f"{_fmt(r['gates_passed'])} |"
                )
        lines.append("")

    deltas = payload.get("paired_innovations_on_vs_off_deltas", [])
    if deltas:
        lines.append("## Paired Innovations ON vs OFF Deltas (Zero Mixing Across Markets)")
        lines.append("")
        lines.append("| Market | Regime | Champion | dRankIC | dSR1x | dSR2x | dMaxDD2x |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | ---: | ---: |")
        for d in deltas:
            lines.append(
                f"| {d['market']} | {d['regime']} | `{d['champion_id']}` | "
                f"{_fmt(d['delta_rank_ic'])} | {_fmt(d['delta_sr_1x'])} | "
                f"{_fmt(d['delta_sr_2x'])} | {_fmt(d['delta_max_dd_2x'])} |"
            )
        lines.append("")

    bm_summary = payload.get("brutal_benchmark_summary", {})
    if bm_summary:
        lines.append("## Wave-7E Brutal Zero-Cheating Benchmark Scorecard (20 Gates)")
        lines.append("")
        lines.append(
            "| Market | Model | Gates | Stress | SR2x | $100M SR2x | Gross | "
            "NoiseAcc | TrapPrec | LoopDepth | LoopCKA | Crisis Slices | Failed Gates |"
        )
        lines.append(
            "| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            ":---: | :--- |"
        )
        for mkt_k in ("US", "CN"):
            bm = bm_summary.get(mkt_k)
            if not isinstance(bm, Mapping):
                continue
            for mid, mrep in (bm.get("models") or {}).items():
                sc = mrep.get("scorecard", {})
                mm = mrep.get("metrics", {})
                cs = mrep.get("crisis_slices", {})
                sr100 = (mrep.get("aum_capacity_curve") or {}).get("$100M", {}).get("sr_2x")
                failed = ", ".join(sc.get("failed_gates", [])) or "NONE"
                lines.append(
                    f"| {mkt_k} | `{mid}` | {sc.get('passed', 0)}/{sc.get('total', 20)} | "
                    f"{'PASS' if sc.get('stress_all_passed') else 'FAIL'} | "
                    f"{_fmt(mm.get('sr_2x'))} | {_fmt(sr100)} | "
                    f"{_fmt(mm.get('mean_gross_exposure'))} | "
                    f"{_fmt(mm.get('noise_zone_rejection_acc'))} | "
                    f"{_fmt(mm.get('trap_precision'))} | "
                    f"{_fmt(mm.get('interloop_mean_depth'))} | "
                    f"{_fmt(mm.get('interloop_lcka'))} | "
                    f"{cs.get('covered_count', 0)}/{cs.get('total_slices', 7)} | {failed} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def _load_brutal_benchmark_from_node(
    run_dir: Path, *, expected_market: str, files_map: Mapping[str, Any]
) -> dict[str, Any] | None:
    target_name = f"brutal_benchmark_{expected_market}.json"
    for rel in sorted(files_map.keys()):
        if Path(rel).name == target_name:
            p = run_dir / rel
            if p.is_file():
                data = load_json_or_gz(p)
                assert_pre_2024_seal(data, path=f"brutal_benchmark:{expected_market}")
                got_mkt = str(data.get("market", expected_market)).upper()
                if got_mkt != expected_market:
                    raise ValueError(
                        f"FM-8 violation in {rel}: market={got_mkt!r} != {expected_market!r}"
                    )
                return data
    return None


def merge_dual_node_exports(
    *,
    drive_root: Path,
    campaign_id: str,
    output_dir: Path | None = None,
    node_a_dir: Path | None = None,
    node_b_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 of Node A (US) & Node B (CN) and build unified FM-8 PhD leaderboard.

    Strictly report-level aggregation: NEVER mixes, copies, or averages US and CN model weights.
    """
    dir_a = (
        node_a_dir if node_a_dir is not None else (drive_root / "node_a_us" / "runs" / campaign_id)
    )
    dir_b = (
        node_b_dir if node_b_dir is not None else (drive_root / "node_b_cn" / "runs" / campaign_id)
    )
    if _paths_overlap(dir_a, dir_b):
        raise ValueError(f"FM-8 violation: node_a_dir ({dir_a}) overlaps node_b_dir ({dir_b})")

    ver_a = _verify_node_export_for_merge(
        run_dir=dir_a, expected_node="node_a_us", expected_market="US"
    )
    ver_b = _verify_node_export_for_merge(
        run_dir=dir_b, expected_node="node_b_cn", expected_market="CN"
    )

    us_rows, us_locked = _collect_node_leaderboard_rows(
        run_dir=dir_a, expected_market="US", files_map=ver_a["files"]
    )
    cn_rows, cn_locked = _collect_node_leaderboard_rows(
        run_dir=dir_b, expected_market="CN", files_map=ver_b["files"]
    )
    us_brutal = _load_brutal_benchmark_from_node(
        dir_a, expected_market="US", files_map=ver_a["files"]
    )
    cn_brutal = _load_brutal_benchmark_from_node(
        dir_b, expected_market="CN", files_map=ver_b["files"]
    )
    us_art_audit = audit_node_artifact_completeness(dir_a, market="US")
    cn_art_audit = audit_node_artifact_completeness(dir_b, market="CN")
    paired_deltas = _compute_paired_ablation_deltas([*us_rows, *cn_rows])

    out_dir = output_dir if output_dir is not None else (drive_root / "merged" / campaign_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    brutal_summary: dict[str, Any] = {}
    if us_brutal is not None:
        brutal_summary["US"] = us_brutal
    if cn_brutal is not None:
        brutal_summary["CN"] = cn_brutal

    payload: dict[str, Any] = {
        "schema_version": "2.1.0",
        "generated_utc": utc_now_iso(),
        "campaign_id": campaign_id,
        "pre_2024_sealed": True,
        "pre_2024_epoch_day_limit": PRE_2024_EPOCH_DAY_LIMIT,
        "fm8_weights_isolated": True,
        "weights_mixed_count": 0,
        "node_a_us": {
            "node": "node_a_us",
            "market": "US",
            "run_dir": ver_a["run_dir"],
            "export_manifest_sha256": ver_a["export_manifest_sha256"],
            "file_count": ver_a["file_count"],
            "total_bytes": ver_a["total_bytes"],
            "isolated_weight_files_count": ver_a["isolated_weight_files_count"],
            "locked_dataset_manifest": us_locked,
            "artifact_completeness": us_art_audit,
            "sha256_verified": True,
        },
        "node_b_cn": {
            "node": "node_b_cn",
            "market": "CN",
            "run_dir": ver_b["run_dir"],
            "export_manifest_sha256": ver_b["export_manifest_sha256"],
            "file_count": ver_b["file_count"],
            "total_bytes": ver_b["total_bytes"],
            "isolated_weight_files_count": ver_b["isolated_weight_files_count"],
            "locked_dataset_manifest": cn_locked,
            "artifact_completeness": cn_art_audit,
            "sha256_verified": True,
        },
        "us_leaderboard": us_rows,
        "cn_leaderboard": cn_rows,
        "paired_innovations_on_vs_off_deltas": paired_deltas,
        "brutal_benchmark_summary": brutal_summary,
        "summary": {
            "us_entries": len(us_rows),
            "cn_entries": len(cn_rows),
            "paired_ablation_entries": len(paired_deltas),
            "us_brutal_models": len((us_brutal or {}).get("models", {})),
            "cn_brutal_models": len((cn_brutal or {}).get("models", {})),
            "us_top_champion": us_rows[0]["champion_id"] if us_rows else None,
            "cn_top_champion": cn_rows[0]["champion_id"] if cn_rows else None,
        },
    }

    json_path = out_dir / "unified_phd_leaderboard.json"
    md_path = out_dir / "unified_phd_leaderboard.md"
    ver_path = out_dir / "merge_verification_manifest.json"

    atomic_write_json(json_path, payload)
    atomic_write_bytes(md_path, _render_unified_leaderboard_md(payload).encode("utf-8"))

    merge_manifest = {
        "schema_version": "2.0.0",
        "generated_utc": utc_now_iso(),
        "campaign_id": campaign_id,
        "fm8_weights_isolated": True,
        "node_a_us_export_manifest_sha256": ver_a["export_manifest_sha256"],
        "node_b_cn_export_manifest_sha256": ver_b["export_manifest_sha256"],
        "outputs": {
            "unified_phd_leaderboard.json": sha256_file(json_path),
            "unified_phd_leaderboard.md": sha256_file(md_path),
        },
    }
    atomic_write_json(ver_path, merge_manifest)
    payload["output_paths"] = {
        "leaderboard_json": str(json_path),
        "leaderboard_md": str(md_path),
        "merge_verification_manifest": str(ver_path),
    }
    return payload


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
        description=(
            "MARS-TITAN 22.5h Crash-Resilient Dual-Node Colab G4 (RTX PRO 6000) Relay Orchestrator"
        )
    )
    p.add_argument("--campaign-id", default="mars_titan_rtx_pro_6000_fp32")
    p.add_argument(
        "--node",
        choices=VALID_NODES,
        default="single",
        help="Execution node isolation: node_a_us (US only), node_b_cn (CN only), or single",
    )
    p.add_argument("--mode", choices=VALID_MODES, default="cli")
    p.add_argument("--suite", choices=VALID_SUITES, default="champions")
    p.add_argument("--hardware", choices=("rtx_pro_6000", "dgx_gb10"), default="rtx_pro_6000")
    p.add_argument("--hardware-config", type=Path, default=None)
    p.add_argument("--market", choices=("US", "CN", "CRYPTO", "ALL"), default="ALL")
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
    p.add_argument(
        "--max-epochs-safety",
        type=int,
        default=None,
        help="High uncapped safety ceiling for adaptive_learning (default: 500)",
    )
    p.add_argument(
        "--max-epochs",
        type=int,
        default=None,
        help="Legacy alias for --max-epochs-safety (default: 500)",
    )
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--warmdown-epochs", type=int, default=3)
    p.add_argument(
        "--enable-noise-purity",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-7 data/noise purity pipeline (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--enable-jepa-pretrain",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable strictly unlabeled dynamic JEPA pretraining",
    )
    p.add_argument(
        "--enable-autosize",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run uncapped full-dataset muP autosize + micro-HPO ahead of train_5fam",
    )
    p.add_argument(
        "--enable-negative-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Dual-Polarity Negative-Aware paradigm (auto-OFF in baselines_off)",
    )
    p.add_argument(
        "--enable-wave7-noise-rejection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-7 noise-disentanglement & rejection paradigm (auto-OFF in baselines)",
    )
    p.add_argument(
        "--enable-interloop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-7F Intermediate-Layer Loop variants (F1..F5_interloop, OFF in baselines)",
    )
    p.add_argument(
        "--enable-consciousness",
        "--enable-conscious",
        dest="enable_consciousness",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-8B Consciousness variants (F1..F5_apex_conscious, OFF in baselines)",
    )
    p.add_argument(
        "--enable-riemannian-gauge",
        "--enable-gauge",
        dest="enable_riemannian_gauge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-8D Riemannian Gauge variants (F1..F5_apex_gauge, OFF in baselines)",
    )
    p.add_argument(
        "--enable-apex-synthesis",
        dest="enable_apex_synthesis",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-11 SSPG-RS *_apex_synthesis variants across F1..F5 + 3MEM_M8",
    )
    p.add_argument(
        "--enable-completedp",
        dest="enable_completedp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-11 Complete(d)P width/depth/duration scaling (auto-OFF in baselines)",
    )
    p.add_argument(
        "--enable-10tf-fusion",
        dest="enable_10tf_fusion",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-11 10-Timeframe Causal Multi-Resolution Fusion (default: OFF)",
    )
    p.add_argument(
        "--enable-obsessive-quant-toolkit",
        dest="enable_obsessive_quant_toolkit",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in Wave-11 40-channel Obsessive Quant Financial Toolkit (default: OFF)",
    )
    p.add_argument(
        "--enable-wave6b-rl",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-6B Epistemic Conformal RL Meta-Router + OGP (auto-OFF in baselines)",
    )
    p.add_argument(
        "--enable-wave6c-post",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable Wave-6C cal-only post-training calibration + shaper (auto-OFF in baselines)",
    )
    p.add_argument(
        "--gross-floor",
        type=float,
        default=DEFAULT_GROSS_FLOOR,
        help="Anti-cash-hiding gross exposure floor (default: 0.65)",
    )
    p.add_argument(
        "--innovations-off",
        action="store_true",
        default=False,
        help="Matched baseline toggle disabling ALL Wave-6/Wave-7/Wave-8 innovations & Master v8",
    )
    p.add_argument("--mps-workers", type=int, default=5)
    p.add_argument(
        "--gpu-preload-sessions",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep full-history session tensors GPU-resident on 96 GB RTX PRO 6000 (0 H2D stalls)",
    )
    p.add_argument(
        "--target-vram-util",
        type=float,
        default=DEFAULT_TARGET_VRAM_UTIL,
        help="Dynamic MPS VRAM packing target on 96 GB sm_120 (default: 0.85 -> 78-86 GB)",
    )
    p.add_argument(
        "--run-brutal-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run Wave-7E 20-gate Brutal Zero-Cheating Benchmark automatically after training",
    )
    p.add_argument("--rl-updates", type=int, default=400)
    p.add_argument("--cert-boot", type=int, default=2000)
    p.add_argument("--ccu-budget", type=int, default=2000)
    p.add_argument("--allow-over-budget", action="store_true")
    p.add_argument("--include-3mem", action="store_true")
    p.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    p.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    p.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "docs/research/rtx_pro_6000_champions_manifest.json.gz",
    )
    p.add_argument(
        "--external-multimodal-dir",
        type=Path,
        default=None,
        help="Optional Wave-7J external PIT multimodal root (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--master-v8-dir",
        type=Path,
        default=None,
        help="Optional Master v8/v9/v10 dataset root (auto-OFF under --innovations-off)",
    )
    p.add_argument(
        "--auto-build-master-v8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Auto-build per-node Master v8/v9/v10 dataset via canonical builder",
    )
    p.add_argument(
        "--master-dataset-version",
        choices=VALID_MASTER_DATASET_VERSIONS,
        default="v8",
        help=(
            "Master dataset version: v8, v9, v10 (Modern 2000-2023), or "
            "v10_continuo (Continuous 1926-2023 sin corte en 2000)"
        ),
    )
    p.add_argument(
        "--dual-era-mode",
        choices=VALID_DUAL_ERA_MODES,
        default="single",
        help=(
            "Dual-era campaign orchestration: single (default), moderno_2000_2023, "
            "continuo_1926_2023, or both (runs Dataset 1 Modern AND Dataset 2 Continuous)"
        ),
    )
    p.add_argument(
        "--master-v10-modern-dir",
        type=Path,
        default=None,
        help="Optional Dataset 1 Modern root (dataset_v10_moderno_2000_2023) for dual-era mode",
    )
    p.add_argument(
        "--master-v10-continuo-dir",
        type=Path,
        default=None,
        help="Optional Dataset 2 Continuous root (dataset_v10_continuo_1926_2023) for dual-era",
    )
    p.add_argument(
        "--max-pre2000-assets",
        type=int,
        default=DEFAULT_MAX_PRE2000_ASSETS,
        help="Deterministic VRAM-safe asset cap for pre-2000 century sessions (default: 4213)",
    )
    p.add_argument(
        "--max-pre2000-sessions",
        type=int,
        default=DEFAULT_MAX_PRE2000_SESSIONS,
        help="Pre-2000/pre-2006 session cap for v10_continuo (0 = uncapped full 1926-1999 US)",
    )
    p.add_argument(
        "--v9-pit-cache-dir",
        type=Path,
        default=None,
        help="Optional Wave-9 equitable PIT + Daily cache root for Master v9 auto-build",
    )
    p.add_argument(
        "--v10-lake-dir",
        type=Path,
        default=None,
        help="Optional Wave-10 multi-timeframe/news/policy lake root for Master v10 auto-build",
    )
    p.add_argument(
        "--v10-century-dir",
        type=Path,
        default=None,
        help="Optional Wave-10 century_pre2000 root for Master v10_continuo auto-build",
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
    p.add_argument(
        "--estimate-budget",
        action="store_true",
        help="Print exact per-node CCU, wall-time, relay count & VRAM estimate and exit 0",
    )
    p.add_argument(
        "--merge-nodes",
        action="store_true",
        help="Verify SHA-256 of node_a_us & node_b_cn and build unified FM-8 PhD leaderboard",
    )
    p.add_argument("--merge-output-dir", type=Path, default=None)
    p.add_argument("--node-a-dir", type=Path, default=None)
    p.add_argument("--node-b-dir", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = parse_args(raw_argv)

    eff_ceiling = (
        int(args.max_epochs_safety)
        if args.max_epochs_safety is not None
        else (int(args.max_epochs) if args.max_epochs is not None else DEFAULT_MAX_EPOCHS_SAFETY)
    )

    if args.smoke_local:
        res = run_smoke_local(python_bin=args.python_bin)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.estimate_budget:
        est = estimate_node_campaign_budget(
            node=str(args.node),
            market=str(args.market),
            hardware=str(args.hardware),
            suite=str(args.suite),
            families=str(args.families),
            stage=str(args.stage),
            seeds=str(args.seeds),
            mps_workers=int(args.mps_workers),
            stop_mode=str(args.stop_mode),
            min_epochs=int(args.min_epochs),
            max_epochs_safety=eff_ceiling,
            warmdown_epochs=int(args.warmdown_epochs),
            include_3mem=bool(args.include_3mem),
            enable_autosize=bool(args.enable_autosize),
            enable_jepa_pretrain=bool(args.enable_jepa_pretrain),
            enable_interloop=bool(args.enable_interloop),
            enable_consciousness=bool(args.enable_consciousness),
            enable_riemannian_gauge=bool(args.enable_riemannian_gauge),
            enable_apex_synthesis=bool(args.enable_apex_synthesis),
            enable_completedp=bool(args.enable_completedp),
            enable_10tf_fusion=bool(args.enable_10tf_fusion),
            enable_obsessive_quant_toolkit=bool(args.enable_obsessive_quant_toolkit),
            innovations_off=bool(args.innovations_off),
            relay_hours=float(args.relay_hours),
            ccu_budget=float(args.ccu_budget),
            gpu_preload_sessions=bool(args.gpu_preload_sessions),
            target_vram_util=float(args.target_vram_util),
            dataset_version=str(args.master_dataset_version),
            dual_era_mode=str(args.dual_era_mode),
            max_pre2000_sessions=int(args.max_pre2000_sessions),
            max_pre2000_assets=int(args.max_pre2000_assets),
        )
        print(json.dumps(est, indent=2, sort_keys=True))
        return 0

    if args.merge_nodes:
        merged = merge_dual_node_exports(
            drive_root=args.drive_root,
            campaign_id=str(args.campaign_id),
            output_dir=args.merge_output_dir,
            node_a_dir=args.node_a_dir,
            node_b_dir=args.node_b_dir,
        )
        print(json.dumps(merged, indent=2, sort_keys=True))
        return 0

    if args.mode in ("tmux", "nohup"):
        plan = build_headless_detach_plan(
            raw_argv,
            mode=str(args.mode),
            campaign_id=str(args.campaign_id),
            work_root=args.work_root,
            python_bin=str(args.python_bin),
            node=str(args.node),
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

    eff_market = resolve_effective_market(str(args.node), str(args.market))
    cfg = RelayConfig(
        campaign_id=str(args.campaign_id),
        hardware=str(args.hardware),
        market=eff_market,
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
        node=str(args.node),
        suite=str(args.suite),
        mode=str(args.mode),
        stop_mode=str(args.stop_mode),
        min_epochs=int(args.min_epochs),
        max_epochs=eff_ceiling,
        max_epochs_safety=eff_ceiling,
        patience=int(args.patience),
        warmdown_epochs=int(args.warmdown_epochs),
        enable_noise_purity=bool(args.enable_noise_purity),
        enable_jepa_pretrain=bool(args.enable_jepa_pretrain),
        enable_negative_aware=bool(args.enable_negative_aware),
        enable_wave7_noise_rejection=bool(args.enable_wave7_noise_rejection),
        enable_interloop=bool(args.enable_interloop),
        enable_consciousness=bool(args.enable_consciousness),
        enable_riemannian_gauge=bool(args.enable_riemannian_gauge),
        enable_apex_synthesis=bool(args.enable_apex_synthesis),
        enable_completedp=bool(args.enable_completedp),
        enable_10tf_fusion=bool(args.enable_10tf_fusion),
        enable_obsessive_quant_toolkit=bool(args.enable_obsessive_quant_toolkit),
        enable_wave6b_rl=bool(args.enable_wave6b_rl),
        enable_wave6c_post=bool(args.enable_wave6c_post),
        enable_autosize=bool(args.enable_autosize),
        gross_floor=float(args.gross_floor),
        innovations_off=bool(args.innovations_off),
        allow_over_budget=bool(args.allow_over_budget),
        gpu_preload_sessions=bool(args.gpu_preload_sessions),
        target_vram_util=float(args.target_vram_util),
        run_brutal_benchmark=bool(args.run_brutal_benchmark),
        external_multimodal_dir=args.external_multimodal_dir,
        master_v8_dir=args.master_v8_dir,
        auto_build_master_v8=bool(args.auto_build_master_v8),
        master_dataset_version=str(args.master_dataset_version),
        dual_era_mode=str(args.dual_era_mode),
        master_v10_modern_dir=args.master_v10_modern_dir,
        master_v10_continuo_dir=args.master_v10_continuo_dir,
        max_pre2000_assets=int(args.max_pre2000_assets),
        max_pre2000_sessions=int(args.max_pre2000_sessions),
        v9_pit_cache_dir=args.v9_pit_cache_dir,
        v10_lake_dir=args.v10_lake_dir,
        v10_century_dir=args.v10_century_dir,
    )
    res = run_relay_session(cfg)
    print(json.dumps(asdict(cfg) | {"relay_result": res}, indent=2, sort_keys=True, default=str))
    return 0 if res.get("status") in ("completed", "dry_run_ok", "relay_timeout") else 1


if __name__ == "__main__":
    raise SystemExit(main())
