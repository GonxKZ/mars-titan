#!/usr/bin/env python3
"""Automated Classified Google Drive Model & Telemetry Archiver for MARS-TITAN V14.

Discovers completed training runs from:
  - Local DGX campaign (`campaign_v14_dgx/<campaign_id>/dgx/`)
  - Local external SOTA rivals (`rivals_v14/runs/`)
  - Colab fleet runs (`f1..f5`), either locally mirrored or selectively pulled from
    Google Drive (`gdrive2:mars-titan-v14/runs/<campaign_id>/<node>/`)

Classifies every completed job cleanly into a unified, idempotent hierarchy:
    <root>/<FAMILY>/<MODEL_ID>/<MARKET>__<ARM>/seed_<SEED>/
with `V12_5_SCALE_LADDER/<size>/` preserved under `V12_5_family/`.

Inside each leaf directory, stages (hardlinking local same-FS files without duplicating
multi-GB checkpoints) and SHA-256-verifies:
  - Final trained model checkpoint(s) (`*.pt` / `*.pkl` / model `*.json`, plus `scaler.pt`)
  - `config.json` (trainer config merged with hyperparameters & autosize metadata)
  - PRE-posttraining NPZ (`*.npz` without `__posttrain_aligned`)
  - POST-posttraining NPZ (`*__posttrain_aligned.npz`)
  - `receipt.json` (structured PRE vs POST metrics & deltas, `val_score`, `wall_s`,
    `hardware`, `source`, `ccu`, fingerprints, and artifact inventory)
  - `telemetry/` (`steps-*.jsonl.gz`, `host-*.jsonl.gz`, `epochs-*.jsonl.gz`,
    `epoch_telemetry.jsonl.gz`, `telemetry.jsonl`)
  - `kernel_decision_<sm>.json`
  - `train.log` (relevant per-job log slice)
  - `SHA256SUMS.txt` (GNU sha256sum manifest covering every leaf file)

Emits root catalogs `INDEX.json` and `INDEX.md`, enforces a root free-space floor
(`< 25 GiB` refuses to stage) and `--max-local-gib` budget, optionally invokes the
44-metric auditor (`--run-44metrics`), and incrementally mirrors to Google Drive via
`rclone copy` (NEVER deletes prior archived models).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_STAGING_DIR = Path("/home/gpic/.local/state/mars-titan/v14_classified_archive")
DEFAULT_DGX_CAMPAIGN_ROOT = Path("/home/gpic/.local/state/mars-titan/campaign_v14_dgx")
DEFAULT_RIVALS_ROOT = Path("/home/gpic/.local/state/mars-titan/rivals_v14/runs")
DEFAULT_DRIVE_REMOTE = "gdrive2:mars-titan-v14"
DEFAULT_DRIVE_DEST_SUBDIR = "final_classified_models"
DEFAULT_COLAB_RUNS_SUBDIR = "runs"
DEFAULT_COLAB_NODES: tuple[str, ...] = ("f1", "f2", "f3", "f4", "f5")
DEFAULT_MIN_FREE_GIB = 25.0
DEFAULT_MAX_LOCAL_GIB = 50.0

CANONICAL_FAMILIES: tuple[str, ...] = (
    "F1_family",
    "F2_family",
    "F3_family",
    "F4_family",
    "F5_family",
    "3MEM_family",
    "OMNI_5FAM_APEX",
    "V12_5_family",
    "V12_6_family",
    "V12_7_family",
    "RIVALS_SOTA",
)

HEADLINE_METRICS: tuple[str, ...] = (
    "oos_rank_ic",
    "oos_icir",
    "oos_f1_pos",
    "oos_mcc",
    "oos_ece",
    "oos_crps",
    "oos_sr_1x",
    "oos_sr_2x",
    "oos_max_dd_1x",
    "oos_turnover",
    "oos_q_crossings",
)

_ANCHOR_DIRS: tuple[str, ...] = (
    "checkpoints",
    "npz",
    "logs",
    "kernels",
    "telemetry",
    "records",
    "external",
    "queue",
)

_FORBIDDEN_CREDENTIAL_NAMES: frozenset[str] = frozenset(
    {
        "rclone.conf",
        "v13_rclone.conf",
        ".env",
        ".netrc",
        ".pgpass",
        "credentials.json",
        "token.json",
        "tokens.json",
        "oauth.json",
        "client_secret.json",
        "secrets.json",
        "id_rsa",
        "id_ed25519",
    }
)

_FORBIDDEN_CREDENTIAL_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx", ".kdbx")

_FORBIDDEN_CREDENTIAL_SUBSTRINGS: tuple[str, ...] = (
    "rclone.conf",
    "secret",
    "password",
    "passwd",
    "oauth",
    "apikey",
    "api_key",
    "credential",
    "access_token",
    "refresh_token",
    "auth_token",
    "bearer_token",
)

_SCALE_LADDER_SIZES: tuple[str, ...] = (
    "S_17M",
    "M_135M",
    "L_1_1B",
    "XL_4B",
    "XXL_7_27B",
)

_MODEL_ARTIFACT_SUFFIXES: tuple[str, ...] = (
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
    ".safetensors",
    ".cbm",
    ".ubj",
    ".model",
    ".json",
)

_EXCLUDED_MODEL_FILENAMES: frozenset[str] = frozenset(
    {
        "config.json",
        "receipt.json",
        "decision.json",
        "decision_request.json",
        "status.json",
        "campaign_config.json",
        "ccu_ledger.json",
        "jobs.json",
        "index.json",
    }
)

_RESUME_ONLY_FILENAMES: frozenset[str] = frozenset(
    {
        "last_checkpoint.pt",
        "last.pt",
        "pretrain_done.pt",
    }
)

_NO_BLOCK_RE = re.compile(r"__NO_([A-Za-z0-9_.-]+)$")
_LR_POLICY_RE = re.compile(r"__LR_([A-Za-z0-9_.-]+)$")
_LADDER_SIZE_RE = re.compile(r"^V12_5_SCALE_LADDER(?:__|/|_)(.+)$", re.IGNORECASE)
_SM_TAG_RE = re.compile(r"decision_(sm_[A-Za-z0-9_]+)\.json$", re.IGNORECASE)
_WORKER_NUM_RE = re.compile(r"^w(\d+)$", re.IGNORECASE)
_TELEMETRY_SHARD_RE = re.compile(r"^(steps|host|epochs|events)-(w\d+)-(\d+)\.jsonl\.gz$")


class DiskSpaceGuardError(RuntimeError):
    """Raised when disk free space is below the required floor or local cap is exceeded."""


class IntegrityError(RuntimeError):
    """Raised when a staged artifact fails SHA-256, confinement, or seal verification."""


def default_rclone_bin() -> str:
    """Resolve `rclone` from PATH with systemd fallback to `~/.local/bin/rclone`."""
    found = shutil.which("rclone")
    if found:
        return found
    local_bin = Path("/home/gpic/.local/bin/rclone")
    if local_bin.is_file():
        return str(local_bin)
    return "rclone"


def _assert_no_holdout_2024(value: str | Path) -> None:
    text = str(value)
    if "holdout_2024" in text.lower():
        raise IntegrityError(f"SEAL VIOLATION: holdout_2024 path rejected: {text}")


def _is_forbidden_credential_path(value: str | Path) -> bool:
    p = Path(str(value))
    for part in p.parts:
        low = part.lower()
        if low in _FORBIDDEN_CREDENTIAL_NAMES or low.startswith(".env."):
            return True
    name_low = p.name.lower()
    if name_low.endswith(_FORBIDDEN_CREDENTIAL_SUFFIXES):
        return True
    return any(tok in name_low for tok in _FORBIDDEN_CREDENTIAL_SUBSTRINGS)


def _assert_not_credential_path(value: str | Path) -> None:
    if _is_forbidden_credential_path(value):
        raise IntegrityError(f"SECURITY VIOLATION: credential path rejected: {value}")


def _is_safe_single_name(name: str | None) -> bool:
    text = str(name or "")
    if not text or text in (".", ".."):
        return False
    return not any(ch in text for ch in ("/", "\\", "\x00", "\n", "\r"))


def _has_unsafe_path_tokens(raw_text: str) -> bool:
    if any(ch in raw_text for ch in ("\x00", "\n", "\r")):
        return True
    return ".." in Path(raw_text).parts


def _confine_path(
    candidate: Path,
    root: Path,
    *,
    allow_dir: bool = False,
    check_exists: bool = True,
) -> Path | None:
    """Confine `candidate` strictly within `root` with zero traversal, symlink, or seal escapes."""
    raw_str = str(candidate)
    _assert_no_holdout_2024(raw_str)
    _assert_not_credential_path(raw_str)
    if _has_unsafe_path_tokens(raw_str):
        return None

    root_res = root.resolve()
    if not candidate.is_absolute():
        rel = candidate
    else:
        rel_cand: Path | None = None
        for base in (root, root_res):
            try:
                rel_cand = candidate.relative_to(base)
                break
            except ValueError:
                continue
        if rel_cand is None:
            return None
        rel = rel_cand

    cur = root_res
    for part in rel.parts:
        if part in ("", ".", ".."):
            return None
        cur = cur / part
        if cur.is_symlink():
            return None

    resolved = cur.resolve()
    _assert_no_holdout_2024(resolved)
    _assert_not_credential_path(resolved)
    if not resolved.is_relative_to(root_res):
        return None
    if check_exists:
        if allow_dir:
            return resolved if resolved.is_dir() else None
        return resolved if resolved.is_file() else None
    return resolved


# ---------------------------------------------------------------------------
# Pure classification & normalization helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Classification:
    """Canonical archive coordinates of one trained model run."""

    family: str
    model_id: str
    model_subpath: str
    variation: str
    base_model_id: str
    ablated_block: str | None
    market: str
    arm: str
    universe: str
    seed: int
    size: str | None = None

    @property
    def relative_leaf(self) -> Path:
        return Path(self.family) / Path(self.model_subpath) / self.universe / f"seed_{self.seed}"


def sanitize_segment(text: str, *, fallback: str = "unknown") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text).strip()).strip("._")
    return cleaned or fallback


def canonicalize_arm(raw_arm: str | None) -> str:
    """Map exact known dataset arm aliases (e.g. `v13_moderno_2000`) to canonical arm names."""
    low = str(raw_arm or "").strip().lower()
    if not low:
        return "moderno"
    exact_map = {
        "crypto_24x7": "crypto_24x7",
        "v14_crypto_24x7": "crypto_24x7",
        "window_2020_2023": "window_2020_2023",
        "v14_window_2020_2023": "window_2020_2023",
        "continuo": "continuo",
        "v13_continuo_1926": "continuo",
        "v10_continuo_1926": "continuo",
        "continuo_1926": "continuo",
        "continuo_1926_2023": "continuo",
        "moderno": "moderno",
        "v13_moderno_2000": "moderno",
        "v10_modern_2000": "moderno",
        "moderno_2000": "moderno",
        "moderno_2000_2023": "moderno",
        "modern": "moderno",
    }
    if low in exact_map:
        return exact_map[low]
    toks = [t for t in low.split("__") if t]
    hits: set[str] = set()
    if "crypto" in low:
        hits.add("crypto_24x7")
    if any(t in {"window_2020_2023", "v14_window_2020_2023"} for t in toks):
        hits.add("window_2020_2023")
    if "continu" in low or "1926" in low:
        hits.add("continuo")
    if "modern" in low or "2000" in low:
        hits.add("moderno")
    if len(hits) == 1:
        return next(iter(hits))
    return sanitize_segment(low)


def canonicalize_market(raw_market: str | None) -> str:
    up = str(raw_market or "").strip().upper()
    if up in ("CN", "US", "CRYPTO"):
        return up
    return sanitize_segment(up or "UNKNOWN").upper()


def canonicalize_rival_model_id(
    *,
    model_id: str | None = None,
    cli_name: str | None = None,
    rival_name: str | None = None,
    tag: str | None = None,
) -> str:
    """Produce one stable `RIVAL_*` identifier shared by DGX command jobs and rivals_v14 runs."""
    raw = str(model_id or "").strip()
    if raw:
        if raw.upper().startswith("RIVAL_"):
            base = f"RIVAL_{raw.split('_', 1)[1]}"
        else:
            base = f"RIVAL_{raw}"
    elif cli_name:
        base = f"RIVAL_{str(cli_name).strip()}"
    elif rival_name:
        base = f"RIVAL_{str(rival_name).strip()}"
    else:
        base = "RIVAL_unknown"
    tag_clean = str(tag or "").strip()
    if tag_clean and not base.endswith(f"__{tag_clean}"):
        base = f"{base}__{sanitize_segment(tag_clean)}"
    return sanitize_segment(base)


def classify_model(
    model_id: str,
    *,
    market: str,
    arm: str,
    seed: int,
    kind: str | None = None,
    size: str | None = None,
    source_kind: str | None = None,
) -> Classification:
    """Classify a model into one of the 11 canonical families and leaf coordinates."""
    raw_id = str(model_id or "").strip()
    kind_low = str(kind or "").strip().lower()
    src_low = str(source_kind or "").strip().lower()
    up = raw_id.upper()

    is_rival = up.startswith("RIVAL") or src_low == "rivals"
    if is_rival:
        norm_id = canonicalize_rival_model_id(model_id=raw_id)
        family = "RIVALS_SOTA"
    elif "OMNI" in up:
        norm_id = sanitize_segment(raw_id)
        family = "OMNI_5FAM_APEX"
    elif up.startswith("V12_5") or kind_low in ("v12_5", "v12_5_ladder"):
        norm_id = sanitize_segment(raw_id)
        family = "V12_5_family"
    elif up.startswith("V12_6") or kind_low == "v12_6":
        norm_id = sanitize_segment(raw_id)
        family = "V12_6_family"
    elif up.startswith("V12_7") or kind_low == "v12_7":
        norm_id = sanitize_segment(raw_id)
        family = "V12_7_family"
    elif up.startswith("3MEM_") or up == "3MEM":
        norm_id = sanitize_segment(raw_id)
        family = "3MEM_family"
    elif up.startswith("F1_") or up == "F1":
        norm_id = sanitize_segment(raw_id)
        family = "F1_family"
    elif up.startswith("F2_") or up == "F2":
        norm_id = sanitize_segment(raw_id)
        family = "F2_family"
    elif up.startswith("F3_") or up == "F3":
        norm_id = sanitize_segment(raw_id)
        family = "F3_family"
    elif up.startswith("F4_") or up == "F4":
        norm_id = sanitize_segment(raw_id)
        family = "F4_family"
    elif up.startswith("F5_") or up == "F5":
        norm_id = sanitize_segment(raw_id)
        family = "F5_family"
    else:
        norm_id = sanitize_segment(raw_id)
        family = "OTHER_family"

    # Extract ablation / LR policy metadata if present
    ablated_block: str | None = None
    base_model_id = norm_id
    variation = norm_id

    m_no = _NO_BLOCK_RE.search(norm_id)
    m_lr = _LR_POLICY_RE.search(norm_id)
    if m_no:
        ablated_block = m_no.group(1)
        base_model_id = norm_id[: m_no.start()]
        variation = f"ablation:NO_{ablated_block}"
    elif m_lr:
        base_model_id = norm_id[: m_lr.start()]
        variation = f"lr_policy:{m_lr.group(1)}"

    # Preserve V12_5_SCALE_LADDER/<size>/ cleanly inside V12_5_family/
    resolved_size = str(size).strip() if size else None
    model_subpath = norm_id
    is_ladder = kind_low == "v12_5_ladder" or up.startswith("V12_5_SCALE_LADDER")
    if is_ladder:
        m_lad = _LADDER_SIZE_RE.match(raw_id)
        if m_lad and not resolved_size:
            resolved_size = sanitize_segment(m_lad.group(1))
        rung = sanitize_segment(resolved_size) if resolved_size else "unknown_size"
        norm_id = "V12_5_SCALE_LADDER"
        base_model_id = "V12_5_SCALE_LADDER"
        model_subpath = f"V12_5_SCALE_LADDER/{rung}"
        resolved_size = rung
        variation = f"scale_ladder:{rung}"
    elif not m_no and not m_lr and family != "OMNI_5FAM_APEX":
        # Derive clean human-readable variation suffix
        for prefix in ("F1_", "F2_", "F3_", "F4_", "F5_", "3MEM_", "V12_5_", "V12_6_", "V12_7_"):
            if norm_id.upper().startswith(prefix):
                variation = norm_id[len(prefix) :] or norm_id
                break
        if family == "RIVALS_SOTA" and norm_id.upper().startswith("RIVAL_"):
            variation = norm_id[len("RIVAL_") :]

    mkt = canonicalize_market(market)
    canon_arm = canonicalize_arm(arm)
    universe = f"{mkt}__{canon_arm}"
    return Classification(
        family=family,
        model_id=norm_id,
        model_subpath=model_subpath,
        variation=variation,
        base_model_id=base_model_id,
        ablated_block=ablated_block,
        market=mkt,
        arm=canon_arm,
        universe=universe,
        seed=int(seed),
        size=resolved_size,
    )


# ---------------------------------------------------------------------------
# Hashing, disk guard, and safe staging primitives
# ---------------------------------------------------------------------------


class HashCache:
    """In-memory `(dev, ino, size, mtime_ns) -> sha256` cache to avoid re-hashing big files."""

    def __init__(self) -> None:
        self._cache: dict[tuple[int, int, int, int], str] = {}

    def sha256(self, path: Path) -> str:
        st = path.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        with open(path, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        self._cache[key] = digest
        return digest


def sha256_file(path: Path, cache: HashCache | None = None) -> str:
    if cache is not None:
        return cache.sha256(path)
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def nearest_existing_path(path: Path) -> Path:
    cur = path.resolve() if path.exists() else path
    while not cur.exists() and cur != cur.parent:
        cur = cur.parent
    return cur if cur.exists() else Path("/")


def check_disk_guard(
    *,
    staging_dir: Path,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    max_local_gib: float | None = DEFAULT_MAX_LOCAL_GIB,
    additional_new_bytes: int = 0,
    extra_dirs: Sequence[Path] = (),
    root_path: Path = Path("/"),
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Verify `/` and `staging_dir` meet the free-space floor and `--max-local-gib` cap.

    Hardlinked files (`st_nlink > 1`) sharing an inode with a local DGX/rivals source
    consume 0 additional bytes beyond their source, so `--max-local-gib` only counts
    unique newly materialized bytes (`st_nlink == 1`, deduplicated by `(st_dev, st_ino)`).
    """
    gib = float(1024**3)
    checked: list[tuple[str, Path]] = [("root", root_path)]
    target_existing = nearest_existing_path(staging_dir)
    if target_existing != root_path:
        checked.append(("staging", target_existing))

    free_report: dict[str, float] = {}
    for label, p in checked:
        usage = disk_usage_fn(p)
        free_gib = float(usage.free) / gib
        free_report[label] = round(free_gib, 3)
        projected_free = (float(usage.free) - max(0, int(additional_new_bytes))) / gib
        if free_gib < float(min_free_gib):
            raise DiskSpaceGuardError(
                f"Disk guard refused staging: {label} ({p}) has {free_gib:.2f} GiB free "
                f"< required floor {float(min_free_gib):.2f} GiB"
            )
        if additional_new_bytes > 0 and projected_free < float(min_free_gib):
            raise DiskSpaceGuardError(
                f"Disk guard refused staging: adding {additional_new_bytes / gib:.2f} GiB "
                f"would reduce {label} ({p}) free space to {projected_free:.2f} GiB "
                f"< required floor {float(min_free_gib):.2f} GiB"
            )

    unique_new_bytes = _measure_non_hardlinked_bytes([staging_dir, *extra_dirs])
    projected_local_gib = (unique_new_bytes + max(0, int(additional_new_bytes))) / gib
    if max_local_gib is not None and max_local_gib > 0 and projected_local_gib > max_local_gib:
        raise DiskSpaceGuardError(
            f"Disk guard refused staging: projected non-hardlinked local usage "
            f"{projected_local_gib:.3f} GiB exceeds --max-local-gib={max_local_gib:.2f} GiB"
        )

    return {
        "ok": True,
        "free_gib": free_report,
        "min_free_gib": float(min_free_gib),
        "unique_local_gib": round(unique_new_bytes / gib, 4),
        "projected_local_gib": round(projected_local_gib, 4),
        "max_local_gib": float(max_local_gib) if max_local_gib is not None else None,
    }


def _measure_non_hardlinked_bytes(dirs: Sequence[Path]) -> int:
    seen_inodes: set[tuple[int, int]] = set()
    total = 0
    for root in dirs:
        if not root.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                fp = Path(dirpath) / fname
                try:
                    st = fp.lstat()
                except OSError:
                    continue
                if not fp.is_file() or fp.is_symlink():
                    continue
                key = (st.st_dev, st.st_ino)
                if key in seen_inodes:
                    continue
                seen_inodes.add(key)
                if st.st_nlink == 1:
                    total += int(st.st_size)
    return total


def stage_file_incremental(
    src: Path,
    dst: Path,
    *,
    allow_hardlink: bool = True,
    hash_cache: HashCache | None = None,
) -> tuple[str, bool, str]:
    """Hardlink (preferred) or copy `src` to `dst` idempotently.

    Fails closed on symlinks, `holdout_2024` paths, or credential files.
    Returns `(link_mode, changed, sha256)`.
    """
    _assert_no_holdout_2024(src)
    _assert_no_holdout_2024(dst)
    _assert_not_credential_path(src)
    _assert_not_credential_path(dst)
    if src.is_symlink():
        raise IntegrityError(f"SECURITY VIOLATION: symlink source refused: {src}")
    if dst.is_symlink():
        raise IntegrityError(f"SECURITY VIOLATION: symlink destination refused: {dst}")

    src_digest = sha256_file(src, hash_cache)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and not dst.is_symlink():
        try:
            if os.path.samefile(src, dst):
                if allow_hardlink:
                    return "hardlink", False, src_digest
                # Caller explicitly forbids hardlinking (e.g. shared telemetry): replace with copy.
            elif (
                dst.stat().st_size == src.stat().st_size
                and sha256_file(dst, hash_cache) == src_digest
            ):
                return "copy", False, src_digest
        except OSError:
            pass

    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    if tmp.exists():
        tmp.unlink()
    link_mode = "copy"
    try:
        if allow_hardlink:
            try:
                os.link(src, tmp)
                link_mode = "hardlink"
            except OSError:
                shutil.copy2(src, tmp)
                link_mode = "copy"
        else:
            shutil.copy2(src, tmp)
            link_mode = "copy"
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    return link_mode, True, src_digest


def write_text_atomic_if_changed(dst: Path, text: str) -> tuple[bool, str]:
    """Write UTF-8 text atomically only when content differs; return `(changed, sha256)`."""
    data = text.encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        try:
            existing = dst.read_bytes()
            if existing == data:
                return False, digest
        except OSError:
            pass
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    return True, digest


def format_sha256sums(entries: Mapping[str, str]) -> str:
    """Format GNU `sha256sum` manifest sorted by relative POSIX path."""
    lines = [f"{entries[rel]}  {rel}" for rel in sorted(entries)]
    return ("\n".join(lines) + "\n") if lines else ""


def verify_leaf_sha256sums(
    leaf_dir: Path, *, hash_cache: HashCache | None = None
) -> dict[str, Any]:
    """Verify every file recorded in `<leaf_dir>/SHA256SUMS.txt`."""
    manifest_path = leaf_dir / "SHA256SUMS.txt"
    if not manifest_path.is_file():
        return {
            "ok": False,
            "leaf": str(leaf_dir),
            "files_checked": 0,
            "errors": ["missing SHA256SUMS.txt"],
            "manifest_sha256": None,
        }
    errors: list[str] = []
    listed: dict[str, str] = {}
    for line_no, raw_line in enumerate(
        manifest_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        parts = raw_line.split("  ", 1)
        if len(parts) != 2 or len(parts[0].strip()) != 64:
            errors.append(f"SHA256SUMS.txt:{line_no}: malformed line")
            continue
        expected, rel = parts[0].strip().lower(), parts[1].strip()
        if Path(rel).is_absolute() or _has_unsafe_path_tokens(rel):
            errors.append(f"SHA256SUMS.txt:{line_no}: unsafe relative path: {rel}")
            continue
        if "holdout_2024" in rel.lower() or _is_forbidden_credential_path(rel):
            errors.append(f"SHA256SUMS.txt:{line_no}: forbidden path: {rel}")
            continue
        listed[rel] = expected
        try:
            fp = _confine_path(leaf_dir / rel, leaf_dir)
        except IntegrityError as exc:
            errors.append(f"SHA256SUMS.txt:{line_no}: {exc}")
            continue
        if fp is None:
            errors.append(f"missing or escaped file: {rel}")
            continue
        actual = sha256_file(fp, hash_cache)
        if actual != expected:
            errors.append(f"sha256 mismatch for {rel}: expected {expected}, got {actual}")

    # Detect symlinks and unexpected unmanifested files inside leaf
    for dirpath, dirnames, filenames in os.walk(leaf_dir, followlinks=False):
        for dname in list(dirnames):
            dp = Path(dirpath, dname)
            if dp.is_symlink():
                errors.append(
                    f"forbidden symlink dir in leaf: {dp.relative_to(leaf_dir).as_posix()}"
                )
                dirnames.remove(dname)
        for fname in filenames:
            if fname == "SHA256SUMS.txt" or ".tmp." in fname:
                continue
            fp_walk = Path(dirpath, fname)
            rel = fp_walk.relative_to(leaf_dir).as_posix()
            if fp_walk.is_symlink():
                errors.append(f"forbidden symlink in leaf: {rel}")
                continue
            if rel not in listed:
                errors.append(f"unlisted file in leaf: {rel}")

    return {
        "ok": len(errors) == 0 and len(listed) > 0,
        "leaf": str(leaf_dir),
        "files_checked": len(listed),
        "errors": errors,
        "manifest_sha256": sha256_file(manifest_path, hash_cache),
    }


# ---------------------------------------------------------------------------
# Path resolution, telemetry indexing, and log slicing
# ---------------------------------------------------------------------------


def resolve_artifact_path(
    recorded_path: str | Path | None,
    node_dir: Path,
    *,
    market: str | None = None,
    job_id: str | None = None,
    allow_dir: bool = False,
) -> Path | None:
    """Resolve an artifact path confined strictly inside `node_dir` (DGX or Colab rebase)."""
    if not recorded_path:
        return None
    raw_str = str(recorded_path)
    _assert_no_holdout_2024(raw_str)
    _assert_not_credential_path(raw_str)
    if _has_unsafe_path_tokens(raw_str):
        return None
    raw = Path(raw_str)

    # 1. Accept direct path ONLY when strictly confined inside `node_dir` (never arbitrary host!)
    confined = _confine_path(raw, node_dir, allow_dir=allow_dir)
    if confined is not None:
        return confined

    # 2. Rebase Colab/in-VM paths onto `node_dir` via canonical campaign anchor dirs
    parts = raw.parts
    for anchor in _ANCHOR_DIRS:
        indices = [i for i, part in enumerate(parts) if part == anchor]
        for idx in reversed(indices):
            rel_parts = parts[idx:]
            if any(p in ("", ".", "..") for p in rel_parts):
                continue
            candidate = _confine_path(node_dir.joinpath(*rel_parts), node_dir, allow_dir=allow_dir)
            if candidate is not None:
                return candidate

    # 3. Fallback: safe basename lookup under standard subdirectories of `node_dir`
    name = raw.name
    if not _is_safe_single_name(name):
        return None
    candidates: list[Path] = []
    if name.endswith(".npz"):
        if market and _is_safe_single_name(market):
            candidates.append(node_dir / "npz" / market.upper() / name)
        candidates.append(node_dir / "npz" / name)
    elif name.endswith((".pt", ".pth", ".pkl", ".json", ".jsonl", ".jsonl.gz")):
        candidates.append(node_dir / "checkpoints" / name)
        if _is_safe_single_name(job_id):
            candidates.append(node_dir / "checkpoints" / str(job_id) / name)
        if name.endswith(".json"):
            candidates.append(node_dir / "records" / name)
        if name.endswith((".jsonl", ".jsonl.gz")):
            candidates.append(node_dir / "telemetry" / name)
    elif name.endswith(".log"):
        candidates.append(node_dir / "logs" / name)
    for cand in candidates:
        resolved = _confine_path(cand, node_dir, allow_dir=allow_dir)
        if resolved is not None:
            return resolved
    return None


@dataclass(frozen=True)
class TelemetryShardMeta:
    path: Path
    stream: str  # steps, host, epochs, events
    worker: str
    seq: int
    ts_min: float | None
    ts_max: float | None
    job_ids: frozenset[str]


class TelemetryIndex:
    """Per-node index of rotating `telemetry/*.jsonl.gz` shards (scanned once per node)."""

    def __init__(self, node_dir: Path) -> None:
        self.node_dir = node_dir
        self.shards: list[TelemetryShardMeta] = []
        self._build()

    def _build(self) -> None:
        tdir = _confine_path(self.node_dir / "telemetry", self.node_dir, allow_dir=True)
        if tdir is None:
            return
        for fp in sorted(tdir.glob("*.jsonl.gz")):
            confined = _confine_path(fp, self.node_dir)
            if confined is None:
                continue
            m = _TELEMETRY_SHARD_RE.match(confined.name)
            if not m:
                continue
            stream, worker, seq_str = m.group(1), m.group(2), m.group(3)
            ts_min, ts_max, job_ids = _inspect_jsonl_gz(confined)
            self.shards.append(
                TelemetryShardMeta(
                    path=confined,
                    stream=stream,
                    worker=worker,
                    seq=int(seq_str),
                    ts_min=ts_min,
                    ts_max=ts_max,
                    job_ids=frozenset(job_ids),
                )
            )

    def match_job(
        self,
        *,
        job_id: str,
        worker: str | None,
        started_epoch: float | None,
        ended_epoch: float | None,
        pad_s: float = 5.0,
    ) -> list[Path]:
        matched: list[Path] = []
        for shard in self.shards:
            if worker and shard.worker != worker:
                continue
            if job_id and job_id in shard.job_ids:
                matched.append(shard.path)
                continue
            if (
                started_epoch is not None
                and ended_epoch is not None
                and shard.ts_min is not None
                and shard.ts_max is not None
                and shard.ts_max >= started_epoch - pad_s
                and shard.ts_min <= ended_epoch + pad_s
            ):
                matched.append(shard.path)
        return matched


def _inspect_jsonl_gz(path: Path) -> tuple[float | None, float | None, set[str]]:
    ts_min: float | None = None
    ts_max: float | None = None
    job_ids: set[str] = set()
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as gz:
            first_line = ""
            last_line = ""
            for raw in gz:
                s = raw.strip()
                if not s:
                    continue
                if not first_line:
                    first_line = s
                last_line = s
                # Sample job_id quickly without full parse of every line when huge
                if '"job_id"' in s:
                    try:
                        rec = json.loads(s)
                        jid = rec.get("job_id")
                        if jid:
                            job_ids.add(str(jid))
                    except json.JSONDecodeError:
                        pass
            for sample in (first_line, last_line):
                if not sample:
                    continue
                try:
                    rec = json.loads(sample)
                except json.JSONDecodeError:
                    continue
                ts = rec.get("ts")
                if isinstance(ts, int | float) and math.isfinite(float(ts)):
                    tval = float(ts)
                    ts_min = tval if ts_min is None else min(ts_min, tval)
                    ts_max = tval if ts_max is None else max(ts_max, tval)
                jid = rec.get("job_id")
                if jid:
                    job_ids.add(str(jid))
    except OSError:
        pass
    return ts_min, ts_max, job_ids


def find_kernel_decision(
    node_dir: Path, receipt: Mapping[str, Any]
) -> tuple[Path | None, str | None]:
    """Find the node's `decision_<sm>.json` (or `decision.json`) -> `(path, target_name)`."""
    kdir = node_dir / "kernels"
    if not kdir.is_dir():
        return None, None

    # Check if receipt specifies an arch_tag or detected_profile
    kernels_meta = receipt.get("kernels") or {}
    env_meta = kernels_meta.get("environment") or {}
    arch_hint = str(kernels_meta.get("arch_tag") or "").strip()
    if not arch_hint:
        profile = str(env_meta.get("detected_profile") or env_meta.get("expected_profile") or "")
        m_prof = re.search(r"SM(\d+)", profile, re.IGNORECASE)
        if m_prof:
            arch_hint = f"sm_{m_prof.group(1)}"

    if _is_safe_single_name(arch_hint):
        cand = _confine_path(kdir / f"decision_{arch_hint}.json", node_dir)
        if cand is not None:
            return cand, f"kernel_decision_{arch_hint}.json"

    sm_files = sorted(kdir.glob("decision_sm_*.json"))
    for chosen in reversed(sm_files):
        confined = _confine_path(chosen, node_dir)
        if confined is None:
            continue
        m = _SM_TAG_RE.search(confined.name)
        tag = m.group(1) if m else "unknown"
        return confined, f"kernel_decision_{tag}.json"

    fallback = _confine_path(kdir / "decision.json", node_dir)
    if fallback is not None:
        tag = "unknown"
        try:
            payload = json.loads(fallback.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("arch_tag"):
                tag = sanitize_segment(str(payload["arch_tag"]))
        except (OSError, json.JSONDecodeError):
            pass
        return fallback, f"kernel_decision_{tag}.json"
    return None, None


def extract_train_log_slice(
    *,
    node_dir: Path | None,
    receipt: Mapping[str, Any],
    job_id: str,
    record_id: str | None,
    model_id: str,
    market: str,
    seed: int,
    worker: str | None,
    dedicated_log: Path | None = None,
) -> tuple[str, str | None]:
    """Extract the relevant log slice for one job and return `(log_text, source_log_path)`."""
    # 1. Dedicated per-job log (e.g., command jobs / rivals)
    if dedicated_log is not None:
        _assert_no_holdout_2024(dedicated_log)
        _assert_not_credential_path(dedicated_log)
        if not dedicated_log.is_symlink() and dedicated_log.is_file():
            return dedicated_log.read_text(encoding="utf-8", errors="replace"), str(dedicated_log)

    if node_dir is not None:
        recorded_log = resolve_artifact_path(receipt.get("log"), node_dir, job_id=job_id)
        if recorded_log is not None and recorded_log.is_file():
            return recorded_log.read_text(encoding="utf-8", errors="replace"), str(recorded_log)
        if _is_safe_single_name(job_id):
            direct_job_log = _confine_path(node_dir / "logs" / f"{job_id}.log", node_dir)
            if direct_job_log is not None:
                return (
                    direct_job_log.read_text(encoding="utf-8", errors="replace"),
                    str(direct_job_log),
                )

        # 2. Worker log slice (`logs/worker-<N>.log`)
        worker_log: Path | None = None
        if worker:
            m = _WORKER_NUM_RE.match(worker.strip())
            if m:
                cand = _confine_path(node_dir / "logs" / f"worker-{m.group(1)}.log", node_dir)
                if cand is not None:
                    worker_log = cand
        if worker_log is None:
            cand0 = _confine_path(node_dir / "logs" / "worker-0.log", node_dir)
            if cand0 is not None:
                worker_log = cand0

        if worker_log is not None:
            lines = worker_log.read_text(encoding="utf-8", errors="replace").splitlines()
            sliced = _slice_worker_log_lines(
                lines,
                job_id=job_id,
                record_id=record_id,
                model_id=model_id,
                market=market,
                seed=seed,
            )
            if sliced:
                return "\n".join(sliced) + "\n", str(worker_log)

    # 3. Synthesize concise fallback summary log when no raw log exists
    header = [
        f"# Synthesized train.log for {job_id}",
        f"model_id={model_id} market={market} seed={seed} status={receipt.get('status')}",
        f"wall_s={receipt.get('wall_s') or receipt.get('elapsed_total_s')} "
        f"val_score={receipt.get('best_val_score') or receipt.get('best_val_ic')}",
    ]
    return "\n".join(header) + "\n", None


def _slice_worker_log_lines(
    lines: Sequence[str],
    *,
    job_id: str,
    record_id: str | None,
    model_id: str,
    market: str,
    seed: int,
) -> list[str]:
    """Select lines belonging to a specific job from a shared worker log."""
    exact_tokens = [tok for tok in (record_id, job_id) if tok]
    matched_indices: list[int] = []

    if exact_tokens:
        for i, line in enumerate(lines):
            if any(tok in line for tok in exact_tokens):
                matched_indices.append(i)

    # Fallback for [S6] family log lines: `[S6][CN_2013][F1_apex_synthesis][s42]...`
    if not matched_indices and model_id:
        model_tok = f"[{model_id}]"
        seed_tok = f"[s{seed}]"
        mkt_prefix = f"[{market.upper()}"
        for i, line in enumerate(lines):
            if model_tok in line and seed_tok in line and mkt_prefix in line:
                matched_indices.append(i)

    if not matched_indices:
        return []

    selected: set[int] = set(matched_indices)
    # Include immediately preceding `[V13][KERNELS]` banner block (up to 25 lines)
    first_idx = matched_indices[0]
    for back in range(first_idx - 1, max(-1, first_idx - 26), -1):
        if lines[back].startswith("[V13][KERNELS]"):
            # Ensure no other job START/DONE lies between banner and first_idx
            between = lines[back + 1 : first_idx]
            if not any("[START]" in ln or "[DONE]" in ln or "[S6]" in ln for ln in between):
                for k in range(back, first_idx):
                    selected.add(k)
            break

    return [lines[i] for i in sorted(selected)]


# ---------------------------------------------------------------------------
# Metrics, CCU, and config extraction
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, int | float)
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def compute_metrics_delta(
    metrics_pre: Mapping[str, Any] | None,
    metrics_post: Mapping[str, Any] | None,
) -> dict[str, float]:
    """Compute `post - pre` delta for every shared finite numeric metric."""
    if not metrics_pre or not metrics_post:
        return {}
    delta: dict[str, float] = {}
    for key in sorted(set(metrics_pre) & set(metrics_post)):
        pre_v = metrics_pre[key]
        post_v = metrics_post[key]
        if _is_finite_number(pre_v) and _is_finite_number(post_v):
            delta[key] = round(float(post_v) - float(pre_v), 8)
    return delta


def extract_ccu_info(
    receipt: Mapping[str, Any],
    *,
    ccu_ledger: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Extract structured CCU telemetry from receipt `budget` or node `ccu_ledger.json`."""
    budget = receipt.get("budget")
    wall_s = receipt.get("wall_s") or receipt.get("elapsed_total_s")
    if isinstance(budget, Mapping):
        rate = budget.get("ccu_rate")
        job_ccu_est: float | None = None
        if _is_finite_number(rate) and _is_finite_number(wall_s):
            job_ccu_est = round(float(wall_s) / 3600.0 * float(rate), 6)
        return {
            "job_ccu_est": job_ccu_est,
            "ccu_rate": budget.get("ccu_rate"),
            "ccu_session": budget.get("ccu_session"),
            "ccu_prior": budget.get("ccu_prior"),
            "ccu_total": budget.get("ccu_total"),
            "ccu_budget": budget.get("ccu_budget"),
            "ccu_remaining": budget.get("ccu_remaining"),
        }

    session_id = str(receipt.get("session_id") or "")
    sessions = (ccu_ledger or {}).get("sessions") if isinstance(ccu_ledger, Mapping) else None
    if session_id and isinstance(sessions, Mapping) and session_id in sessions:
        entry = sessions[session_id]
        rate = entry.get("rate")
        job_ccu_est = (
            round(float(wall_s) / 3600.0 * float(rate), 6)
            if _is_finite_number(rate) and _is_finite_number(wall_s)
            else None
        )
        return {
            "job_ccu_est": job_ccu_est,
            "ccu_rate": rate,
            "ccu_session": entry.get("ccu"),
            "ccu_prior": None,
            "ccu_total": entry.get("ccu"),
            "ccu_budget": None,
            "ccu_remaining": None,
        }
    return None


def build_config_payload(
    *,
    existing_config_path: Path | None,
    receipt: Mapping[str, Any],
    classification: Classification,
    candidate_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge existing `config.json` (if any) with receipt hyperparameters & autosize metadata."""
    base: dict[str, Any] = {}
    if existing_config_path is not None and existing_config_path.is_file():
        try:
            loaded = json.loads(existing_config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                base = dict(loaded)
        except (OSError, json.JSONDecodeError):
            pass

    model_cfg = (
        (candidate_summary or {}).get("config")
        or receipt.get("model_config")
        or receipt.get("hyperparameters")
        or {}
    )
    job_meta = receipt.get("job") or {}
    autosize_meta: dict[str, Any] = {
        "family": classification.family,
        "model_id": classification.model_id,
        "model_subpath": classification.model_subpath,
        "variation": classification.variation,
        "market": classification.market,
        "arm": classification.arm,
        "seed": classification.seed,
        "size": classification.size or receipt.get("size"),
        "chosen_width": receipt.get("chosen_width") or (candidate_summary or {}).get("width"),
        "gradient_checkpointing": (
            (candidate_summary or {}).get("grad_ckpt")
            if candidate_summary is not None and "grad_ckpt" in candidate_summary
            else receipt.get("gradient_checkpointing")
        ),
        "params_millions": (
            (candidate_summary or {}).get("params_millions") or receipt.get("params_millions")
        ),
        "sizing": receipt.get("sizing"),
        "ladder": receipt.get("ladder"),
        "job_params": job_meta.get("params") if isinstance(job_meta, Mapping) else None,
        "fp32_strict": receipt.get("fp32_strict"),
        "posttrain_alignment": receipt.get("posttrain_alignment"),
        "lr_policy": receipt.get("lr_policy"),
        "base_lr_override": receipt.get("base_lr_override"),
        "weight_decay_override": receipt.get("weight_decay_override"),
        "ablated_blocks": receipt.get("ablated_blocks") or [],
    }
    if model_cfg and "model_config" not in base:
        base["model_config"] = model_cfg
    base["autosize_metadata"] = autosize_meta
    return base


# ---------------------------------------------------------------------------
# Discovered job model (unified across Campaign DGX/Colab & Rivals)
# ---------------------------------------------------------------------------


@dataclass
class DiscoveredJob:
    classification: Classification
    job_id: str
    record_id: str
    source: str  # "dgx" or "colab_<node>"
    node: str
    worker: str | None
    campaign_id: str
    hardware: str | None
    trainer: str | None
    status: str
    stop_reason: str | None
    converged: bool | None
    val_score: float | None
    best_val_epoch: int | None
    epochs_run: int | None
    pretrain_epochs_run: int | None
    wall_s: float | None
    elapsed_total_s: float | None
    started_epoch: float | None
    ended_epoch: float | None
    params_millions: dict[str, Any] | None
    ccu: dict[str, Any] | None
    metrics_pre: dict[str, Any]
    metrics_post: dict[str, Any]
    posttrain_alignment: dict[str, Any] | None
    data_fingerprint: dict[str, Any] | None
    code_fingerprint: dict[str, Any] | None
    fp32_strict: dict[str, Any] | None
    jepa: dict[str, Any] | None = None
    telemetry: dict[str, Any] | None = None
    is_ladder_winner: bool = True
    # Resolved source paths on disk
    node_dir: Path | None = None
    checkpoint_paths: list[Path] = field(default_factory=list)
    expected_hashes: dict[Path, str] = field(default_factory=dict)
    existing_config_path: Path | None = None
    pre_npz_path: Path | None = None
    post_npz_path: Path | None = None
    telemetry_paths: list[Path] = field(default_factory=list)
    kernel_decision_path: Path | None = None
    kernel_decision_name: str | None = None
    dedicated_log_path: Path | None = None
    raw_receipt: dict[str, Any] = field(default_factory=dict)
    candidate_summary: dict[str, Any] | None = None

    @property
    def leaf_key(self) -> str:
        return self.classification.relative_leaf.as_posix()


def discover_campaign_node_dirs(
    roots: Sequence[Path], *, exclude_dir: Path | None = None
) -> list[Path]:
    """Find all campaign node directories containing `receipts.jsonl` (max depth 3)."""
    excluded = exclude_dir.resolve() if exclude_dir is not None else None
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        _assert_no_holdout_2024(root)
        if not root.is_dir():
            continue
        root_res = root.resolve()
        for dirpath, dirnames, filenames in os.walk(root_res, followlinks=False):
            cur = Path(dirpath)
            if excluded is not None and (cur == excluded or excluded in cur.parents):
                dirnames[:] = []
                continue
            rel_depth = len(cur.relative_to(root_res).parts)
            if "receipts.jsonl" in filenames:
                rp = cur / "receipts.jsonl"
                if rp.is_symlink():
                    dirnames[:] = []
                    continue
                _assert_no_holdout_2024(rp)
                if cur not in seen:
                    seen.add(cur)
                    found.append(cur)
                dirnames[:] = []  # don't descend into checkpoints/telemetry/etc.
                continue
            if rel_depth >= 3:
                dirnames[:] = []
                continue
            # Prune non-campaign heavy subtrees & symlinks early
            dirnames[:] = sorted(
                d
                for d in dirnames
                if d
                not in (
                    "checkpoints",
                    "npz",
                    "telemetry",
                    "logs",
                    "kernels",
                    "queue",
                    "records",
                    "_logs",
                )
                and not (cur / d).is_symlink()
            )
    return sorted(found)


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _collect_extra_checkpoints(
    ckpt_dir: Path,
    *,
    already: Sequence[Path],
    include_resume: bool,
    root: Path | None = None,
) -> list[Path]:
    """Discover model artifact files confined inside a job/rival checkpoint directory."""
    confine_root = root if root is not None else ckpt_dir
    if _confine_path(ckpt_dir, confine_root, allow_dir=True) is None:
        return []
    seen = {p.resolve() for p in already}
    extras: list[Path] = []
    for fp in sorted(ckpt_dir.iterdir()):
        low = fp.name.lower()
        if low in _EXCLUDED_MODEL_FILENAMES or ".tmp" in low:
            continue
        if not include_resume and low in _RESUME_ONLY_FILENAMES:
            continue
        if not fp.name.endswith(_MODEL_ARTIFACT_SUFFIXES):
            continue
        confined = _confine_path(fp, confine_root)
        if confined is None:
            continue
        if confined not in seen:
            seen.add(confined)
            extras.append(confined)
    return extras


def discover_campaign_jobs(
    node_dirs: Sequence[Path],
    *,
    include_dry_run: bool = False,
    include_resume_checkpoints: bool = False,
    colab_pull_dir: Path | None = None,
) -> list[DiscoveredJob]:
    """Parse completed jobs from all campaign node `receipts.jsonl` files."""
    pull_res = colab_pull_dir.resolve() if colab_pull_dir is not None else None
    discovered: list[DiscoveredJob] = []

    for node_dir in node_dirs:
        receipts_path = node_dir / "receipts.jsonl"
        if not receipts_path.is_file():
            continue
        ccu_ledger = _read_json_optional(node_dir / "ccu_ledger.json")
        telemetry_index = TelemetryIndex(node_dir)

        # Keep latest status == "done" receipt per job_id
        latest_by_job: dict[str, tuple[tuple[float, int, int], dict[str, Any]]] = {}
        for line_idx, raw_line in enumerate(
            receipts_path.read_text(encoding="utf-8", errors="replace").splitlines()
        ):
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("status") != "done":
                continue
            if rec.get("dry_run") and not include_dry_run:
                continue
            jid = str(rec.get("job_id") or "")
            if not jid:
                continue
            order_key = (
                float(rec.get("ended_epoch") or 0.0),
                int(rec.get("attempt") or 0),
                line_idx,
            )
            prev = latest_by_job.get(jid)
            if prev is None or order_key >= prev[0]:
                latest_by_job[jid] = (order_key, rec)

        for _, rec in sorted(latest_by_job.values(), key=lambda item: item[1].get("job_id", "")):
            discovered.extend(
                _build_jobs_from_campaign_receipt(
                    rec,
                    node_dir=node_dir,
                    ccu_ledger=ccu_ledger,
                    telemetry_index=telemetry_index,
                    include_resume_checkpoints=include_resume_checkpoints,
                    colab_pull_res=pull_res,
                )
            )
    return discovered


def _source_label(
    node: str, hardware: str | None, node_dir: Path, colab_pull_res: Path | None
) -> str:
    node_low = node.strip().lower()
    if colab_pull_res is not None:
        try:
            node_dir.resolve().relative_to(colab_pull_res)
            return f"colab_{node_low}" if node_low else "colab"
        except ValueError:
            pass
    if node_low in DEFAULT_COLAB_NODES:
        return f"colab_{node_low}"
    if node_low == "dgx" or (hardware and "dgx" in hardware.lower()):
        return "dgx"
    return f"colab_{node_low}" if node_low else "dgx"


def _build_jobs_from_campaign_receipt(
    rec: dict[str, Any],
    *,
    node_dir: Path,
    ccu_ledger: Mapping[str, Any] | None,
    telemetry_index: TelemetryIndex,
    include_resume_checkpoints: bool,
    colab_pull_res: Path | None,
) -> list[DiscoveredJob]:
    job_meta = rec.get("job") if isinstance(rec.get("job"), Mapping) else {}
    job_id = str(rec.get("job_id") or job_meta.get("job_id") or "")
    model_id = str(rec.get("model_id") or job_meta.get("model_id") or "")
    market = str(rec.get("market") or job_meta.get("market") or "")
    arm = str(rec.get("arm") or job_meta.get("arm") or "")
    seed = int(rec.get("seed") if rec.get("seed") is not None else job_meta.get("seed", 42))
    kind = str(job_meta.get("kind") or "")
    node = str(rec.get("node") or job_meta.get("node") or node_dir.name)
    worker = str(rec.get("worker") or "") or None
    hardware = str(rec.get("hardware") or "") or None
    campaign_id = str(rec.get("campaign_id") or node_dir.parent.name)
    source = _source_label(node, hardware, node_dir, colab_pull_res)

    winner_size = str(rec.get("size") or "") or None
    is_ladder = kind == "v12_5_ladder" or model_id.upper().startswith("V12_5_SCALE_LADDER")

    jobs_out: list[DiscoveredJob] = []
    # 1. Primary / winning model entry
    jobs_out.append(
        _make_single_campaign_job(
            rec,
            node_dir=node_dir,
            ccu_ledger=ccu_ledger,
            telemetry_index=telemetry_index,
            include_resume_checkpoints=include_resume_checkpoints,
            job_id=job_id,
            model_id=model_id,
            market=market,
            arm=arm,
            seed=seed,
            kind=kind,
            node=node,
            worker=worker,
            hardware=hardware,
            campaign_id=campaign_id,
            source=source,
            size_override=winner_size,
            candidate_summary=None,
            is_ladder_winner=True,
        )
    )

    # 2. Additional trained rungs of a V12_5_SCALE_LADDER job
    candidates = rec.get("candidates")
    if is_ladder and isinstance(candidates, Mapping):
        for cand_size, cand_data in sorted(candidates.items()):
            if not isinstance(cand_data, Mapping):
                continue
            if winner_size and str(cand_size) == winner_size:
                continue
            cand_npz = resolve_artifact_path(
                cand_data.get("npz_path"), node_dir, market=market, job_id=job_id
            )
            if cand_npz is None and cand_data.get("status") != "finished":
                continue
            jobs_out.append(
                _make_single_campaign_job(
                    rec,
                    node_dir=node_dir,
                    ccu_ledger=ccu_ledger,
                    telemetry_index=telemetry_index,
                    include_resume_checkpoints=include_resume_checkpoints,
                    job_id=job_id,
                    model_id=model_id,
                    market=market,
                    arm=arm,
                    seed=seed,
                    kind=kind,
                    node=node,
                    worker=worker,
                    hardware=hardware,
                    campaign_id=campaign_id,
                    source=source,
                    size_override=str(cand_size),
                    candidate_summary=dict(cand_data),
                    is_ladder_winner=False,
                )
            )
    return jobs_out


def _make_single_campaign_job(
    rec: dict[str, Any],
    *,
    node_dir: Path,
    ccu_ledger: Mapping[str, Any] | None,
    telemetry_index: TelemetryIndex,
    include_resume_checkpoints: bool,
    job_id: str,
    model_id: str,
    market: str,
    arm: str,
    seed: int,
    kind: str,
    node: str,
    worker: str | None,
    hardware: str | None,
    campaign_id: str,
    source: str,
    size_override: str | None,
    candidate_summary: dict[str, Any] | None,
    is_ladder_winner: bool,
) -> DiscoveredJob:
    cls = classify_model(
        model_id,
        market=market,
        arm=arm,
        seed=seed,
        kind=kind,
        size=size_override,
    )
    record_id = str((candidate_summary or {}).get("record_id") or rec.get("record_id") or job_id)
    expected_hashes: dict[Path, str] = {}

    # Resolve PRE and POST NPZs
    pre_npz: Path | None = None
    post_npz: Path | None = None
    if candidate_summary is not None:
        pre_npz = resolve_artifact_path(
            candidate_summary.get("npz_path"), node_dir, market=cls.market, job_id=job_id
        )
        post_npz = resolve_artifact_path(
            candidate_summary.get("post_npz_path"), node_dir, market=cls.market, job_id=job_id
        )
        if pre_npz is not None and post_npz is None:
            sibling = _confine_path(
                pre_npz.with_name(f"{pre_npz.stem}__posttrain_aligned.npz"), node_dir
            )
            if sibling is not None:
                post_npz = sibling
    else:
        npz_rec = rec.get("npz") if isinstance(rec.get("npz"), Mapping) else {}
        pre_rec = npz_rec.get("pre") if isinstance(npz_rec.get("pre"), Mapping) else {}
        post_rec = npz_rec.get("post") if isinstance(npz_rec.get("post"), Mapping) else {}
        pre_npz = resolve_artifact_path(
            pre_rec.get("path"), node_dir, market=cls.market, job_id=job_id
        )
        post_npz = resolve_artifact_path(
            post_rec.get("path"), node_dir, market=cls.market, job_id=job_id
        )
        if pre_npz is None and _is_safe_single_name(record_id):
            cand = _confine_path(node_dir / "npz" / cls.market / f"{record_id}.npz", node_dir)
            if cand is not None:
                pre_npz = cand
        if post_npz is None and pre_npz is not None:
            sibling = _confine_path(
                pre_npz.with_name(f"{pre_npz.stem}__posttrain_aligned.npz"), node_dir
            )
            if sibling is not None:
                post_npz = sibling
        if pre_npz is not None and pre_rec.get("sha256"):
            expected_hashes[pre_npz] = str(pre_rec["sha256"])
        if post_npz is not None and post_rec.get("sha256"):
            expected_hashes[post_npz] = str(post_rec["sha256"])

    # Resolve final model checkpoint(s) & optional on-disk config.json + epoch telemetry
    ckpt_paths: list[Path] = []
    existing_cfg: Path | None = None
    extra_telemetry: list[Path] = []

    if candidate_summary is not None:
        best_cand = resolve_artifact_path(
            candidate_summary.get("best_checkpoint"), node_dir, job_id=job_id
        )
        if best_cand is None and _is_safe_single_name(record_id):
            cand = _confine_path(node_dir / "checkpoints" / f"{record_id}.best.pt", node_dir)
            if cand is not None:
                best_cand = cand
        if best_cand is not None:
            ckpt_paths.append(best_cand)
        if include_resume_checkpoints:
            last_cand = resolve_artifact_path(
                candidate_summary.get("last_checkpoint"), node_dir, job_id=job_id
            )
            if last_cand is not None and last_cand not in ckpt_paths:
                ckpt_paths.append(last_cand)
    else:
        ckpt_rec = rec.get("checkpoint") if isinstance(rec.get("checkpoint"), Mapping) else {}
        best_ckpt = resolve_artifact_path(ckpt_rec.get("path"), node_dir, job_id=job_id)
        if best_ckpt is not None:
            ckpt_paths.append(best_ckpt)
            if ckpt_rec.get("sha256"):
                expected_hashes[best_ckpt] = str(ckpt_rec["sha256"])
            # Family checkpoints live inside `<job_id>/<record_id>/` alongside config,
            # epoch_telemetry.jsonl.gz, and the sibling best_model.pt / swa_model.pt pair.
            run_dir = best_ckpt.parent
            if best_ckpt.name in ("swa_model.pt", "best_model.pt"):
                sibling_name = (
                    "best_model.pt" if best_ckpt.name == "swa_model.pt" else "swa_model.pt"
                )
                sibling_ckpt = _confine_path(run_dir / sibling_name, node_dir)
                if sibling_ckpt is not None and sibling_ckpt not in ckpt_paths:
                    ckpt_paths.append(sibling_ckpt)
            cfg_cand = _confine_path(run_dir / "config.json", node_dir)
            if cfg_cand is not None:
                existing_cfg = cfg_cand
            ep_cand = _confine_path(run_dir / "epoch_telemetry.jsonl.gz", node_dir)
            if ep_cand is not None:
                extra_telemetry.append(ep_cand)

        if include_resume_checkpoints:
            last_rec = (
                rec.get("last_checkpoint")
                if isinstance(rec.get("last_checkpoint"), Mapping)
                else {}
            )
            last_ckpt = resolve_artifact_path(last_rec.get("path"), node_dir, job_id=job_id)
            if last_ckpt is not None and last_ckpt not in ckpt_paths:
                ckpt_paths.append(last_ckpt)

        # Fallback search for config.json / epoch telemetry via trainer_epoch_telemetry or record_id
        ep_tel = resolve_artifact_path(rec.get("trainer_epoch_telemetry"), node_dir, job_id=job_id)
        if ep_tel is not None and ep_tel not in extra_telemetry:
            extra_telemetry.append(ep_tel)
            if existing_cfg is None:
                cfg_ep = _confine_path(ep_tel.parent / "config.json", node_dir)
                if cfg_ep is not None:
                    existing_cfg = cfg_ep

        if _is_safe_single_name(job_id):
            job_ckpt_dir = _confine_path(
                node_dir / "checkpoints" / job_id, node_dir, allow_dir=True
            )
            if job_ckpt_dir is not None:
                if existing_cfg is None and _is_safe_single_name(record_id):
                    cfg_rec = _confine_path(job_ckpt_dir / record_id / "config.json", node_dir)
                    if cfg_rec is not None:
                        existing_cfg = cfg_rec
                if not ckpt_paths:
                    search_dirs = (
                        [job_ckpt_dir / record_id, job_ckpt_dir]
                        if _is_safe_single_name(record_id)
                        else [job_ckpt_dir]
                    )
                    for sdir in search_dirs:
                        found = _collect_extra_checkpoints(
                            sdir,
                            already=ckpt_paths,
                            include_resume=include_resume_checkpoints,
                            root=node_dir,
                        )
                        ckpt_paths.extend(found)
                        if ckpt_paths:
                            break

        # V12.7 per-record JSON config fallback (`records/{rid}.json`) and uncompressed
        # per-record telemetry (`telemetry/{rid}.jsonl`).
        if _is_safe_single_name(record_id):
            v127_rec = _confine_path(node_dir / "records" / f"{record_id}.json", node_dir)
            if v127_rec is not None and existing_cfg is None:
                existing_cfg = v127_rec
            v127_tel = _confine_path(node_dir / "telemetry" / f"{record_id}.jsonl", node_dir)
            if v127_tel is not None and v127_tel not in extra_telemetry:
                extra_telemetry.append(v127_tel)

    # Resolve telemetry shards for this job/worker/time window
    started_epoch = (
        float(rec["started_epoch"]) if _is_finite_number(rec.get("started_epoch")) else None
    )
    ended_epoch = float(rec["ended_epoch"]) if _is_finite_number(rec.get("ended_epoch")) else None
    shard_paths = telemetry_index.match_job(
        job_id=job_id,
        worker=worker,
        started_epoch=started_epoch,
        ended_epoch=ended_epoch,
    )
    all_telemetry = list(dict.fromkeys([*extra_telemetry, *shard_paths]))

    kernel_path, kernel_name = find_kernel_decision(node_dir, rec)
    dedicated_log = resolve_artifact_path(rec.get("log"), node_dir, job_id=job_id)

    metrics_pre: dict[str, Any] = dict(
        (candidate_summary.get("metrics_pre") or {})
        if candidate_summary is not None
        else (rec.get("metrics_pre") or {})
    )
    metrics_post: dict[str, Any] = dict(
        (candidate_summary.get("metrics_post") or {})
        if candidate_summary is not None
        else (rec.get("metrics_post") or {})
    )
    if not metrics_pre and _is_finite_number(rec.get("oos_rank_ic")):
        metrics_pre["oos_rank_ic"] = float(rec["oos_rank_ic"])

    val_raw = (
        (candidate_summary or {}).get("val_score")
        if candidate_summary is not None
        else rec.get("best_val_score")
    )
    val_score = float(val_raw) if _is_finite_number(val_raw) else None
    best_ep = (
        (candidate_summary or {}).get("best_val_epoch")
        if candidate_summary is not None
        else rec.get("best_val_epoch")
    )
    epochs_run = (
        (candidate_summary or {}).get("epochs_run")
        if candidate_summary is not None
        else rec.get("epochs_run")
    )
    pre_ep = (
        (candidate_summary or {}).get("pretrain_epochs_run")
        if candidate_summary is not None
        else rec.get("pretrain_epochs_run")
    )

    return DiscoveredJob(
        classification=cls,
        job_id=job_id,
        record_id=record_id,
        source=source,
        node=node,
        worker=worker,
        campaign_id=campaign_id,
        hardware=hardware,
        trainer=str(rec.get("trainer") or "") or None,
        status=str(rec.get("status") or "done"),
        stop_reason=str(rec.get("stop_reason") or "") or None,
        converged=bool(rec["converged"]) if "converged" in rec else None,
        val_score=val_score,
        best_val_epoch=int(best_ep) if best_ep is not None else None,
        epochs_run=int(epochs_run) if epochs_run is not None else None,
        pretrain_epochs_run=int(pre_ep) if pre_ep is not None else None,
        wall_s=float(rec["wall_s"]) if _is_finite_number(rec.get("wall_s")) else None,
        elapsed_total_s=(
            float(rec["elapsed_total_s"]) if _is_finite_number(rec.get("elapsed_total_s")) else None
        ),
        started_epoch=started_epoch,
        ended_epoch=ended_epoch,
        params_millions=(
            (candidate_summary or {}).get("params_millions") or rec.get("params_millions")
        ),
        ccu=extract_ccu_info(rec, ccu_ledger=ccu_ledger),
        metrics_pre=metrics_pre,
        metrics_post=metrics_post,
        posttrain_alignment=(
            rec.get("posttrain_alignment")
            if isinstance(rec.get("posttrain_alignment"), dict)
            else None
        ),
        data_fingerprint=(
            rec.get("data_fingerprint") if isinstance(rec.get("data_fingerprint"), dict) else None
        ),
        code_fingerprint=(
            rec.get("code_fingerprint") if isinstance(rec.get("code_fingerprint"), dict) else None
        ),
        fp32_strict=rec.get("fp32_strict") if isinstance(rec.get("fp32_strict"), dict) else None,
        jepa=(
            dict(candidate_summary["jepa"])
            if candidate_summary is not None and isinstance(candidate_summary.get("jepa"), dict)
            else (dict(rec["jepa"]) if isinstance(rec.get("jepa"), dict) else None)
        ),
        telemetry=dict(rec["telemetry"]) if isinstance(rec.get("telemetry"), dict) else None,
        is_ladder_winner=is_ladder_winner,
        node_dir=node_dir,
        checkpoint_paths=ckpt_paths,
        expected_hashes=expected_hashes,
        existing_config_path=existing_cfg,
        pre_npz_path=pre_npz,
        post_npz_path=post_npz,
        telemetry_paths=all_telemetry,
        kernel_decision_path=kernel_path,
        kernel_decision_name=kernel_name,
        dedicated_log_path=dedicated_log,
        raw_receipt=rec,
        candidate_summary=candidate_summary,
    )


def discover_rivals_jobs(
    rivals_roots: Sequence[Path],
    *,
    include_resume_checkpoints: bool = False,
) -> list[DiscoveredJob]:
    """Discover completed external SOTA rival runs from `rivals_v14/runs/`."""
    discovered: list[DiscoveredJob] = []
    seen_receipts: set[Path] = set()

    for root in rivals_roots:
        _assert_no_holdout_2024(root)
        if not root.is_dir():
            continue
        for receipt_path in sorted(root.rglob("receipt.json")):
            confined_rec = _confine_path(receipt_path, root)
            if confined_rec is None:
                continue
            if confined_rec in seen_receipts:
                continue
            seen_receipts.add(confined_rec)
            rec = _read_json_optional(confined_rec)
            if not rec or rec.get("status") != "done":
                continue

            run_dir = receipt_path.parent
            market = str(rec.get("market") or "")
            dataset_arm = str(rec.get("dataset_arm") or "")
            seed = int(rec.get("seed", 42))
            cli_name = str(rec.get("cli_name") or "").strip()
            rival_name = str(rec.get("rival") or run_dir.name.split("__", 1)[0]).strip()
            tag = str(rec.get("tag") or "").strip()
            model_id = canonicalize_rival_model_id(
                cli_name=cli_name or None,
                rival_name=rival_name,
                tag=tag or None,
            )
            cls = classify_model(
                model_id,
                market=market,
                arm=dataset_arm,
                seed=seed,
                source_kind="rivals",
            )
            job_id = f"dgx__{cls.model_id}__{cls.market}__{cls.arm}__s{cls.seed}"

            # Resolve NPZ (pre + optional posttrain_aligned sibling)
            expected_hashes: dict[Path, str] = {}
            npz_rec = rec.get("npz") if isinstance(rec.get("npz"), Mapping) else {}
            pre_npz = _resolve_rival_path(npz_rec.get("path"), root=root, market=cls.market)
            if pre_npz is not None and npz_rec.get("sha256"):
                expected_hashes[pre_npz] = str(npz_rec["sha256"])
            post_npz: Path | None = None
            if pre_npz is not None:
                sibling = _confine_path(
                    pre_npz.with_name(f"{pre_npz.stem}__posttrain_aligned.npz"), root
                )
                if sibling is not None:
                    post_npz = sibling

            # Resolve checkpoints (best.pt, ridge_fit.pt, *.pkl, model *.json, scaler.pt)
            ckpts: list[Path] = []
            ckpt_dir = run_dir / "checkpoints"
            if _confine_path(ckpt_dir, root, allow_dir=True) is not None:
                ckpts.extend(
                    _collect_extra_checkpoints(
                        ckpt_dir,
                        already=ckpts,
                        include_resume=include_resume_checkpoints,
                        root=root,
                    )
                )
                # If only `last.pt` exists and no best checkpoint exists, keep `last.pt`
                if not ckpts:
                    last_c = _confine_path(ckpt_dir / "last.pt", root)
                    if last_c is not None:
                        ckpts.append(last_c)
            scaler_c = _confine_path(run_dir / "scaler.pt", root)
            if scaler_c is not None:
                ckpts.append(scaler_c)
            # Also collect top-level model artifacts (*.pkl, *.pt, model *.json) in run_dir
            ckpts.extend(
                _collect_extra_checkpoints(
                    run_dir,
                    already=ckpts,
                    include_resume=include_resume_checkpoints,
                    root=root,
                )
            )

            tel_paths: list[Path] = []
            tel_c = _confine_path(run_dir / "telemetry.jsonl", root)
            if tel_c is not None:
                tel_paths.append(tel_c)
            elif rec.get("telemetry"):
                t = _resolve_rival_path(rec.get("telemetry"), root=root, market=cls.market)
                if t is not None:
                    tel_paths.append(t)

            cfg_path = _confine_path(run_dir / "config.json", root)

            # Normalize rival eval/cal/val metrics into `metrics_pre`
            eval_m = rec.get("eval") if isinstance(rec.get("eval"), Mapping) else {}
            cal_m = rec.get("cal") if isinstance(rec.get("cal"), Mapping) else {}
            val_m = rec.get("val") if isinstance(rec.get("val"), Mapping) else {}
            metrics_pre: dict[str, Any] = {}
            if _is_finite_number(eval_m.get("ic")):
                metrics_pre["oos_rank_ic"] = float(eval_m["ic"])
            if _is_finite_number(eval_m.get("icir")):
                metrics_pre["oos_icir"] = float(eval_m["icir"])
            if _is_finite_number(eval_m.get("ic_std")):
                metrics_pre["oos_ic_std"] = float(eval_m["ic_std"])
            if eval_m.get("nonfinite_predictions") is not None:
                metrics_pre["ev_raw_nan_count"] = int(eval_m["nonfinite_predictions"])
            if _is_finite_number(cal_m.get("ic")):
                metrics_pre["cal_rank_ic"] = float(cal_m["ic"])
            if _is_finite_number(val_m.get("ic")):
                metrics_pre["val_rank_ic"] = float(val_m["ic"])

            val_score_raw = rec.get("best_val_ic")
            if not _is_finite_number(val_score_raw):
                val_score_raw = val_m.get("ic")
            val_score = float(val_score_raw) if _is_finite_number(val_score_raw) else None
            n_params = rec.get("n_parameters")
            params_m = (
                {"total": float(n_params) / 1e6, "trainable": float(n_params) / 1e6}
                if _is_finite_number(n_params)
                else None
            )
            elapsed = (
                float(rec["elapsed_total_s"])
                if _is_finite_number(rec.get("elapsed_total_s"))
                else None
            )

            discovered.append(
                DiscoveredJob(
                    classification=cls,
                    job_id=job_id,
                    record_id=pre_npz.stem if pre_npz is not None else f"{cls.model_id}__s{seed}",
                    source="dgx",
                    node="dgx",
                    worker=None,
                    campaign_id="rivals_v14",
                    hardware=str(rec.get("device") or "dgx"),
                    trainer=f"rivals_v13:{rival_name}",
                    status="done",
                    stop_reason=str(rec.get("stop_reason") or "") or None,
                    converged=True,
                    val_score=val_score,
                    best_val_epoch=int(rec["best_epoch"])
                    if rec.get("best_epoch") is not None
                    else None,
                    epochs_run=int(rec["epochs"]) if rec.get("epochs") is not None else None,
                    pretrain_epochs_run=0,
                    wall_s=elapsed,
                    elapsed_total_s=elapsed,
                    started_epoch=None,
                    ended_epoch=None,
                    params_millions=params_m,
                    ccu=None,
                    metrics_pre=metrics_pre,
                    metrics_post=dict(rec.get("metrics_post") or {}),
                    posttrain_alignment=None,
                    data_fingerprint=rec.get("data") if isinstance(rec.get("data"), dict) else None,
                    code_fingerprint=(
                        {"files": rec.get("code_sha256")}
                        if isinstance(rec.get("code_sha256"), dict)
                        else None
                    ),
                    fp32_strict=(
                        rec.get("fp32_strict") if isinstance(rec.get("fp32_strict"), dict) else None
                    ),
                    is_ladder_winner=True,
                    node_dir=None,
                    checkpoint_paths=ckpts,
                    expected_hashes=expected_hashes,
                    existing_config_path=cfg_path,
                    pre_npz_path=pre_npz,
                    post_npz_path=post_npz,
                    telemetry_paths=tel_paths,
                    kernel_decision_path=None,
                    kernel_decision_name=None,
                    dedicated_log_path=None,
                    raw_receipt=rec,
                )
            )
    return discovered


def _resolve_rival_path(raw_path: Any, *, root: Path, market: str) -> Path | None:
    if not raw_path:
        return None
    raw_str = str(raw_path)
    _assert_no_holdout_2024(raw_str)
    _assert_not_credential_path(raw_str)
    if _has_unsafe_path_tokens(raw_str):
        return None
    p = Path(raw_str)
    confined = _confine_path(p, root)
    if confined is not None:
        return confined
    if _is_safe_single_name(p.name) and p.name.endswith(".npz") and _is_safe_single_name(market):
        return _confine_path(root / "npz" / market.upper() / p.name, root)
    return None


def merge_discovered_jobs(
    campaign_jobs: Sequence[DiscoveredJob],
    rival_jobs: Sequence[DiscoveredJob],
) -> list[DiscoveredJob]:
    """Deduplicate and merge jobs landing on the same classified leaf.

    Specifically merges DGX `command` receipts for `RIVAL_*` with the richer artifact bundle
    discovered under `rivals_v14/runs/` (preserving campaign log, kernel decision, hardware,
    and wall time alongside rival checkpoints, config, telemetry, and NPZ).
    """
    by_leaf: dict[str, DiscoveredJob] = {}
    for job in campaign_jobs:
        prev = by_leaf.get(job.leaf_key)
        if prev is None:
            by_leaf[job.leaf_key] = job
        else:
            # Prefer newer ended_epoch or richer artifact set
            if (job.ended_epoch or 0.0) >= (prev.ended_epoch or 0.0):
                by_leaf[job.leaf_key] = job

    for rjob in rival_jobs:
        existing = by_leaf.get(rjob.leaf_key)
        if existing is None:
            by_leaf[rjob.leaf_key] = rjob
            continue
        # Merge rival_jobs artifacts + metrics with campaign command receipt metadata
        merged = dataclasses.replace(
            rjob,
            job_id=existing.job_id or rjob.job_id,
            campaign_id=existing.campaign_id or rjob.campaign_id,
            hardware=existing.hardware or rjob.hardware,
            worker=existing.worker or rjob.worker,
            wall_s=rjob.wall_s if rjob.wall_s is not None else existing.wall_s,
            elapsed_total_s=(
                rjob.elapsed_total_s
                if rjob.elapsed_total_s is not None
                else existing.elapsed_total_s
            ),
            started_epoch=existing.started_epoch,
            ended_epoch=existing.ended_epoch,
            ccu=existing.ccu or rjob.ccu,
            node_dir=existing.node_dir,
            checkpoint_paths=list(
                dict.fromkeys([*rjob.checkpoint_paths, *existing.checkpoint_paths])
            ),
            expected_hashes={**existing.expected_hashes, **rjob.expected_hashes},
            existing_config_path=rjob.existing_config_path or existing.existing_config_path,
            pre_npz_path=rjob.pre_npz_path or existing.pre_npz_path,
            post_npz_path=rjob.post_npz_path or existing.post_npz_path,
            telemetry_paths=list(dict.fromkeys([*rjob.telemetry_paths, *existing.telemetry_paths])),
            kernel_decision_path=existing.kernel_decision_path or rjob.kernel_decision_path,
            kernel_decision_name=existing.kernel_decision_name or rjob.kernel_decision_name,
            dedicated_log_path=existing.dedicated_log_path or rjob.dedicated_log_path,
            metrics_pre={**existing.metrics_pre, **rjob.metrics_pre},
            metrics_post={**existing.metrics_post, **rjob.metrics_post},
        )
        by_leaf[rjob.leaf_key] = merged

    return [by_leaf[k] for k in sorted(by_leaf)]


# ---------------------------------------------------------------------------
# Staging one leaf directory
# ---------------------------------------------------------------------------


def _same_device(src: Path, dst_parent: Path) -> bool:
    try:
        return src.stat().st_dev == nearest_existing_path(dst_parent).stat().st_dev
    except OSError:
        return False


def estimate_additional_bytes(job: DiscoveredJob, staging_dir: Path) -> int:
    """Estimate bytes newly allocated on disk (0 for same-FS hardlinks; telemetry always copied)."""
    leaf_dir = staging_dir / job.classification.relative_leaf
    total = 64 * 1024  # receipt.json + config.json + train.log + SHA256SUMS.txt overhead
    hardlinkable: list[Path] = [
        *job.checkpoint_paths,
        *([job.pre_npz_path] if job.pre_npz_path is not None else []),
        *([job.post_npz_path] if job.post_npz_path is not None else []),
        *([job.kernel_decision_path] if job.kernel_decision_path is not None else []),
    ]
    for src in hardlinkable:
        if not src.is_file():
            continue
        if _same_device(src, leaf_dir):
            continue  # immutable artifact hardlinks add 0 data bytes on same FS
        total += src.stat().st_size
    for tel in job.telemetry_paths:
        if tel.is_file():
            total += (
                tel.stat().st_size
            )  # telemetry shards are always copied for SHA-256 immutability
    return total


def stage_job(
    job: DiscoveredJob,
    *,
    staging_dir: Path,
    dry_run: bool,
    hash_cache: HashCache,
    allow_hash_mismatch: bool = False,
) -> dict[str, Any]:
    """Stage (or simulate in dry-run) one classified job leaf and return its index entry."""
    cls = job.classification
    leaf_dir = staging_dir / cls.relative_leaf
    _assert_no_holdout_2024(leaf_dir)
    metrics_delta = compute_metrics_delta(job.metrics_pre, job.metrics_post)

    # Plan all files to stage inside `leaf_dir`: list of (rel_posix, src_path, expected_sha256)
    planned_copies: list[tuple[str, Path, str | None]] = []
    used_names: set[str] = set()

    def _register_file(rel: str, src: Path) -> None:
        _assert_no_holdout_2024(src)
        _assert_no_holdout_2024(rel)
        _assert_not_credential_path(src)
        _assert_not_credential_path(rel)
        if src.is_symlink():
            raise IntegrityError(f"SECURITY VIOLATION: symlink artifact refused: {src}")
        if not src.is_file():
            return
        if rel in used_names:
            return
        used_names.add(rel)
        planned_copies.append((rel, src, job.expected_hashes.get(src)))

    for ckpt in job.checkpoint_paths:
        _register_file(ckpt.name, ckpt)
    if job.pre_npz_path is not None:
        _register_file(job.pre_npz_path.name, job.pre_npz_path)
    if job.post_npz_path is not None:
        _register_file(job.post_npz_path.name, job.post_npz_path)
    if job.kernel_decision_path is not None and job.kernel_decision_name:
        _register_file(job.kernel_decision_name, job.kernel_decision_path)
    for tel in job.telemetry_paths:
        _register_file(f"telemetry/{tel.name}", tel)

    config_payload = build_config_payload(
        existing_config_path=job.existing_config_path,
        receipt=job.raw_receipt,
        classification=cls,
        candidate_summary=job.candidate_summary,
    )
    train_log_text, train_log_src = extract_train_log_slice(
        node_dir=job.node_dir,
        receipt=job.raw_receipt,
        job_id=job.job_id,
        record_id=job.record_id,
        model_id=cls.model_id,
        market=cls.market,
        seed=cls.seed,
        worker=job.worker,
        dedicated_log=job.dedicated_log_path,
    )

    artifacts_meta: dict[str, dict[str, Any]] = {}
    sha256_entries: dict[str, str] = {}
    changed_count = 0
    hash_mismatches: list[str] = []

    if dry_run:
        for rel, src, expected in planned_copies:
            digest = sha256_file(src, hash_cache)
            match = (digest == expected) if expected else None
            if match is False:
                hash_mismatches.append(f"{rel}: expected {expected}, got {digest}")
            allow_link = not rel.startswith("telemetry/")
            link_mode = "hardlink" if (allow_link and _same_device(src, leaf_dir)) else "copy"
            artifacts_meta[rel] = {
                "bytes": src.stat().st_size,
                "sha256": digest,
                "link_mode": link_mode,
                "source_path": str(src),
                "receipt_sha256_match": match,
            }
            sha256_entries[rel] = digest
        config_text = json.dumps(config_payload, indent=2, sort_keys=True, default=str) + "\n"
        cfg_sha = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
        log_sha = hashlib.sha256(train_log_text.encode("utf-8")).hexdigest()
        artifacts_meta["config.json"] = {
            "bytes": len(config_text.encode("utf-8")),
            "sha256": cfg_sha,
            "link_mode": "generated",
            "source_path": str(job.existing_config_path) if job.existing_config_path else None,
            "receipt_sha256_match": None,
        }
        artifacts_meta["train.log"] = {
            "bytes": len(train_log_text.encode("utf-8")),
            "sha256": log_sha,
            "link_mode": "generated",
            "source_path": train_log_src,
            "receipt_sha256_match": None,
        }
        sha256_entries["config.json"] = cfg_sha
        sha256_entries["train.log"] = log_sha
        receipt_payload = _build_leaf_receipt(
            job=job,
            metrics_delta=metrics_delta,
            artifacts_meta=artifacts_meta,
            hash_mismatches=hash_mismatches,
        )
        receipt_text = json.dumps(receipt_payload, indent=2, sort_keys=True, default=str) + "\n"
        sha256_entries["receipt.json"] = hashlib.sha256(receipt_text.encode("utf-8")).hexdigest()
        sha256_verified = len(hash_mismatches) == 0
        manifest_sha256 = None
    else:
        leaf_dir.mkdir(parents=True, exist_ok=True)
        for rel, src, expected in planned_copies:
            dst = leaf_dir / rel
            # Never hardlink shared rotating telemetry shards (a later job on the same worker
            # could append to the active shard inode and invalidate a sealed leaf's SHA256SUMS).
            allow_link = not rel.startswith("telemetry/")
            link_mode, changed, digest = stage_file_incremental(
                src, dst, allow_hardlink=allow_link, hash_cache=hash_cache
            )
            if changed:
                changed_count += 1
            match = (digest == expected) if expected else None
            if match is False:
                hash_mismatches.append(f"{rel}: expected {expected}, got {digest}")
            artifacts_meta[rel] = {
                "bytes": dst.stat().st_size,
                "sha256": digest,
                "link_mode": link_mode,
                "source_path": str(src),
                "receipt_sha256_match": match,
            }
            sha256_entries[rel] = digest

        if hash_mismatches and not allow_hash_mismatch:
            raise IntegrityError(
                f"SHA-256 mismatch against receipt for {job.job_id}: " + "; ".join(hash_mismatches)
            )

        # Write config.json
        config_text = json.dumps(config_payload, indent=2, sort_keys=True, default=str) + "\n"
        cfg_changed, cfg_sha = write_text_atomic_if_changed(leaf_dir / "config.json", config_text)
        if cfg_changed:
            changed_count += 1
        artifacts_meta["config.json"] = {
            "bytes": len(config_text.encode("utf-8")),
            "sha256": cfg_sha,
            "link_mode": "generated",
            "source_path": str(job.existing_config_path) if job.existing_config_path else None,
            "receipt_sha256_match": None,
        }
        sha256_entries["config.json"] = cfg_sha

        # Write train.log
        log_changed, log_sha = write_text_atomic_if_changed(leaf_dir / "train.log", train_log_text)
        if log_changed:
            changed_count += 1
        artifacts_meta["train.log"] = {
            "bytes": len(train_log_text.encode("utf-8")),
            "sha256": log_sha,
            "link_mode": "generated",
            "source_path": train_log_src,
            "receipt_sha256_match": None,
        }
        sha256_entries["train.log"] = log_sha

        # Write structured receipt.json
        receipt_payload = _build_leaf_receipt(
            job=job,
            metrics_delta=metrics_delta,
            artifacts_meta=artifacts_meta,
            hash_mismatches=hash_mismatches,
        )
        receipt_text = json.dumps(receipt_payload, indent=2, sort_keys=True, default=str) + "\n"
        rec_changed, rec_sha = write_text_atomic_if_changed(leaf_dir / "receipt.json", receipt_text)
        if rec_changed:
            changed_count += 1
        sha256_entries["receipt.json"] = rec_sha

        # Write SHA256SUMS.txt covering EVERY file inside leaf_dir
        manifest_text = format_sha256sums(sha256_entries)
        man_changed, manifest_sha256 = write_text_atomic_if_changed(
            leaf_dir / "SHA256SUMS.txt", manifest_text
        )
        if man_changed:
            changed_count += 1
        verify_res = verify_leaf_sha256sums(leaf_dir, hash_cache=hash_cache)
        sha256_verified = bool(verify_res["ok"]) and len(hash_mismatches) == 0
        if not verify_res["ok"]:
            raise IntegrityError(
                f"Leaf verification failed for {leaf_dir}: " + "; ".join(verify_res["errors"])
            )

    if dry_run and hash_mismatches and not allow_hash_mismatch:
        raise IntegrityError(
            f"SHA-256 mismatch against receipt for {job.job_id}: " + "; ".join(hash_mismatches)
        )

    checkpoint_files = [p.name for p in job.checkpoint_paths if p.is_file()]
    checkpoint_bytes = sum(p.stat().st_size for p in job.checkpoint_paths if p.is_file())
    return {
        "leaf_rel": cls.relative_leaf.as_posix(),
        "family": cls.family,
        "model_id": cls.model_id,
        "model_subpath": cls.model_subpath,
        "variation": cls.variation,
        "base_model_id": cls.base_model_id,
        "ablated_block": cls.ablated_block,
        "market": cls.market,
        "arm": cls.arm,
        "universe": cls.universe,
        "seed": cls.seed,
        "size": cls.size,
        "is_ladder_winner": job.is_ladder_winner,
        "job_id": job.job_id,
        "record_id": job.record_id,
        "source": job.source,
        "node": job.node,
        "campaign_id": job.campaign_id,
        "hardware": job.hardware,
        "val_score": job.val_score,
        "best_val_epoch": job.best_val_epoch,
        "epochs_run": job.epochs_run,
        "wall_s": job.wall_s,
        "ccu": job.ccu,
        "metrics_pre": job.metrics_pre,
        "metrics_post": job.metrics_post,
        "metrics_delta": metrics_delta,
        "checkpoint_present": len(checkpoint_files) > 0,
        "checkpoint_files": checkpoint_files,
        "checkpoint_bytes": checkpoint_bytes,
        "config_present": True,
        "pre_npz_present": job.pre_npz_path is not None and job.pre_npz_path.is_file(),
        "pre_npz_file": job.pre_npz_path.name if job.pre_npz_path is not None else None,
        "post_npz_present": job.post_npz_path is not None and job.post_npz_path.is_file(),
        "post_npz_file": job.post_npz_path.name if job.post_npz_path is not None else None,
        "kernel_decision_file": job.kernel_decision_name if job.kernel_decision_path else None,
        "telemetry_files_count": len(job.telemetry_paths),
        "train_log_present": True,
        "files_archived": len(sha256_entries),
        "files_changed": changed_count,
        "sha256_verified": sha256_verified,
        "sha256sums_sha256": manifest_sha256,
        "hash_mismatches": hash_mismatches,
        "dry_run": dry_run,
    }


def _build_leaf_receipt(
    *,
    job: DiscoveredJob,
    metrics_delta: Mapping[str, float],
    artifacts_meta: Mapping[str, dict[str, Any]],
    hash_mismatches: Sequence[str],
) -> dict[str, Any]:
    cls = job.classification
    return {
        "schema_version": "v14_classified_receipt_v1",
        "job_id": job.job_id,
        "record_id": job.record_id,
        "family": cls.family,
        "model_id": cls.model_id,
        "model_subpath": cls.model_subpath,
        "variation": cls.variation,
        "base_model_id": cls.base_model_id,
        "ablated_block": cls.ablated_block,
        "market": cls.market,
        "arm": cls.arm,
        "universe": cls.universe,
        "seed": cls.seed,
        "size": cls.size,
        "is_ladder_winner": job.is_ladder_winner,
        "source": job.source,
        "node": job.node,
        "worker": job.worker,
        "campaign_id": job.campaign_id,
        "hardware": job.hardware,
        "trainer": job.trainer,
        "status": job.status,
        "stop_reason": job.stop_reason,
        "converged": job.converged,
        "val_score": job.val_score,
        "best_val_epoch": job.best_val_epoch,
        "epochs_run": job.epochs_run,
        "pretrain_epochs_run": job.pretrain_epochs_run,
        "jepa": job.jepa,
        "telemetry": job.telemetry,
        "wall_s": job.wall_s,
        "elapsed_total_s": job.elapsed_total_s,
        "started_epoch": job.started_epoch,
        "ended_epoch": job.ended_epoch,
        "params_millions": job.params_millions,
        "ccu": job.ccu,
        "metrics_pre": job.metrics_pre,
        "metrics_post": job.metrics_post,
        "metrics_delta": dict(metrics_delta),
        "posttrain_alignment": job.posttrain_alignment,
        "fp32_strict": job.fp32_strict,
        "data_fingerprint": job.data_fingerprint,
        "code_fingerprint": job.code_fingerprint,
        "artifacts": dict(artifacts_meta),
        "hash_mismatches": list(hash_mismatches),
    }


# ---------------------------------------------------------------------------
# Preserving previously staged leaves + Master Catalogs (`INDEX.json` + `INDEX.md`)
# ---------------------------------------------------------------------------


def scan_existing_staged_leaves(
    staging_dir: Path,
    *,
    hash_cache: HashCache | None = None,
    verify_hashes: bool = False,
) -> dict[str, dict[str, Any]]:
    """Read already-archived leaves inside `staging_dir` so incremental runs never drop history."""
    if not staging_dir.is_dir():
        return {}
    entries: dict[str, dict[str, Any]] = {}
    for receipt_path in sorted(staging_dir.rglob("receipt.json")):
        confined_rec = _confine_path(receipt_path, staging_dir)
        if confined_rec is None:
            continue
        leaf_dir = confined_rec.parent
        rel = leaf_dir.relative_to(staging_dir.resolve()).as_posix()
        # Only inspect classified leaves (must start with a family directory, never audit_44metrics)
        top = leaf_dir.relative_to(staging_dir.resolve()).parts[0]
        if top.startswith((".", "_")) or top == "audit_44metrics":
            continue
        rec = _read_json_optional(confined_rec)
        if not rec or rec.get("schema_version") != "v14_classified_receipt_v1":
            continue
        artifacts = rec.get("artifacts") if isinstance(rec.get("artifacts"), Mapping) else {}
        ckpt_files = sorted(
            name
            for name in artifacts
            if "/" not in name
            and name.endswith(_MODEL_ARTIFACT_SUFFIXES)
            and name.lower() not in _EXCLUDED_MODEL_FILENAMES
            and not name.startswith("kernel_decision_")
        )
        ckpt_bytes = sum(int((artifacts.get(n) or {}).get("bytes") or 0) for n in ckpt_files)
        pre_files = [
            n for n in artifacts if n.endswith(".npz") and not n.endswith("__posttrain_aligned.npz")
        ]
        post_files = [n for n in artifacts if n.endswith("__posttrain_aligned.npz")]
        k_files = [n for n in artifacts if n.startswith("kernel_decision_")]
        tel_files = [n for n in artifacts if n.startswith("telemetry/")]

        manifest_path = leaf_dir / "SHA256SUMS.txt"
        if verify_hashes:
            vres = verify_leaf_sha256sums(leaf_dir, hash_cache=hash_cache)
            sha_ok = bool(vres["ok"])
            man_sha = vres["manifest_sha256"]
            n_files = int(vres["files_checked"])
        else:
            sha_ok = manifest_path.is_file() and not rec.get("hash_mismatches")
            man_sha = sha256_file(manifest_path, hash_cache) if manifest_path.is_file() else None
            n_files = len(artifacts) + 1  # + receipt.json

        entries[rel] = {
            "leaf_rel": rel,
            "family": rec.get("family"),
            "model_id": rec.get("model_id"),
            "model_subpath": rec.get("model_subpath"),
            "variation": rec.get("variation"),
            "base_model_id": rec.get("base_model_id"),
            "ablated_block": rec.get("ablated_block"),
            "market": rec.get("market"),
            "arm": rec.get("arm"),
            "universe": rec.get("universe"),
            "seed": rec.get("seed"),
            "size": rec.get("size"),
            "is_ladder_winner": rec.get("is_ladder_winner", True),
            "job_id": rec.get("job_id"),
            "record_id": rec.get("record_id"),
            "source": rec.get("source"),
            "node": rec.get("node"),
            "campaign_id": rec.get("campaign_id"),
            "hardware": rec.get("hardware"),
            "val_score": rec.get("val_score"),
            "best_val_epoch": rec.get("best_val_epoch"),
            "epochs_run": rec.get("epochs_run"),
            "wall_s": rec.get("wall_s"),
            "ccu": rec.get("ccu"),
            "metrics_pre": rec.get("metrics_pre") or {},
            "metrics_post": rec.get("metrics_post") or {},
            "metrics_delta": rec.get("metrics_delta") or {},
            "checkpoint_present": len(ckpt_files) > 0,
            "checkpoint_files": ckpt_files,
            "checkpoint_bytes": ckpt_bytes,
            "config_present": (leaf_dir / "config.json").is_file(),
            "pre_npz_present": len(pre_files) > 0,
            "pre_npz_file": pre_files[0] if pre_files else None,
            "post_npz_present": len(post_files) > 0,
            "post_npz_file": post_files[0] if post_files else None,
            "kernel_decision_file": k_files[0] if k_files else None,
            "telemetry_files_count": len(tel_files),
            "train_log_present": (leaf_dir / "train.log").is_file(),
            "files_archived": n_files,
            "files_changed": 0,
            "sha256_verified": sha_ok,
            "sha256sums_sha256": man_sha,
            "hash_mismatches": rec.get("hash_mismatches") or [],
            "dry_run": False,
        }
    return entries


def build_master_index(
    entries: Sequence[dict[str, Any]],
    *,
    staging_dir: Path,
    drive_remote: str,
    drive_dest_subdir: str,
    generated_utc: str | None = None,
) -> dict[str, Any]:
    """Build the canonical `INDEX.json` catalog structure."""
    # Strip transient per-run counters so idempotent reruns keep identical catalog content.
    clean_entries = [
        {k: v for k, v in e.items() if k not in ("files_changed", "dry_run")} for e in entries
    ]
    sorted_entries = sorted(
        clean_entries,
        key=lambda e: (
            CANONICAL_FAMILIES.index(e["family"])
            if e.get("family") in CANONICAL_FAMILIES
            else len(CANONICAL_FAMILIES),
            str(e.get("family") or ""),
            str(e.get("model_subpath") or ""),
            str(e.get("universe") or ""),
            int(e.get("seed") or 0),
        ),
    )

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_universe: dict[str, int] = defaultdict(int)
    by_source: dict[str, int] = defaultdict(int)
    for e in sorted_entries:
        by_family[str(e.get("family") or "OTHER_family")].append(e)
        by_universe[str(e.get("universe") or "UNKNOWN")] += 1
        by_source[str(e.get("source") or "unknown")] += 1

    family_summary: dict[str, dict[str, Any]] = {}
    for fam in [
        *CANONICAL_FAMILIES,
        *(k for k in sorted(by_family) if k not in CANONICAL_FAMILIES),
    ]:
        fam_items = by_family.get(fam, [])
        if not fam_items and fam not in CANONICAL_FAMILIES:
            continue
        family_summary[fam] = {
            "count": len(fam_items),
            "models": sorted({str(x.get("model_subpath") or "") for x in fam_items}),
            "universes": sorted({str(x.get("universe") or "") for x in fam_items}),
            "checkpoints_present": sum(1 for x in fam_items if x.get("checkpoint_present")),
            "pre_npz_present": sum(1 for x in fam_items if x.get("pre_npz_present")),
            "post_npz_present": sum(1 for x in fam_items if x.get("post_npz_present")),
            "sha256_verified": sum(1 for x in fam_items if x.get("sha256_verified")),
        }

    # Deterministic content fingerprint excluding timestamp so idempotent reruns keep same content
    summary = {
        "total_models": len(sorted_entries),
        "families_populated": sum(1 for f in family_summary.values() if f["count"] > 0),
        "checkpoints_present": sum(1 for e in sorted_entries if e.get("checkpoint_present")),
        "pre_npz_present": sum(1 for e in sorted_entries if e.get("pre_npz_present")),
        "post_npz_present": sum(1 for e in sorted_entries if e.get("post_npz_present")),
        "sha256_verified_all": (
            all(bool(e.get("sha256_verified")) for e in sorted_entries) if sorted_entries else True
        ),
        "by_universe": dict(sorted(by_universe.items())),
        "by_source": dict(sorted(by_source.items())),
    }

    return {
        "schema_version": "v14_classified_index_v1",
        "staging_dir": str(staging_dir),
        "drive_target": f"{drive_remote.rstrip('/')}/{drive_dest_subdir.strip('/')}",
        "generated_utc": generated_utc,
        "summary": summary,
        "families": family_summary,
        "entries": sorted_entries,
    }


def _fmt_num(val: Any, fmt: str = ".4f") -> str:
    if _is_finite_number(val):
        return format(float(val), fmt)
    return "-"


def _fmt_delta(pre: Any, post: Any, fmt: str = "+.4f") -> str:
    if _is_finite_number(pre) and _is_finite_number(post):
        return format(float(post) - float(pre), fmt)
    return "-"


def render_index_markdown(index_payload: Mapping[str, Any]) -> str:
    """Render readable `INDEX.md` summarizing families, models, variations, and metrics."""
    summary = index_payload.get("summary") or {}
    families = index_payload.get("families") or {}
    entries = index_payload.get("entries") or []

    lines: list[str] = [
        "# MARS-TITAN V14 Classified Model & Telemetry Archive (`INDEX.md`)",
        "",
        f"- **Drive Target:** `{index_payload.get('drive_target')}`",
        f"- **Local Staging:** `{index_payload.get('staging_dir')}`",
        f"- **Total Classified Runs:** `{summary.get('total_models', 0)}` "
        f"(Checkpoints: `{summary.get('checkpoints_present', 0)}`, "
        f"PRE NPZ: `{summary.get('pre_npz_present', 0)}`, "
        f"POST NPZ: `{summary.get('post_npz_present', 0)}`, "
        f"SHA-256 All Verified: `{summary.get('sha256_verified_all')}`)",
    ]
    by_uni = summary.get("by_universe") or {}
    if by_uni:
        uni_str = ", ".join(f"`{k}`={v}" for k, v in sorted(by_uni.items()))
        lines.append(f"- **By Universe:** {uni_str}")
    by_src = summary.get("by_source") or {}
    if by_src:
        src_str = ", ".join(f"`{k}`={v}" for k, v in sorted(by_src.items()))
        lines.append(f"- **By Source:** {src_str}")

    lines.extend(
        [
            "",
            "## Family Rollup",
            "",
            "| Family | Runs | Checkpoints | PRE NPZ | POST NPZ | SHA-256 Verified | Models |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for fam, info in families.items():
        models_txt = ", ".join(info.get("models") or []) or "-"
        lines.append(
            f"| `{fam}` | {info['count']} | {info['checkpoints_present']} | "
            f"{info['pre_npz_present']} | {info['post_npz_present']} | "
            f"{info['sha256_verified']} | {models_txt} |"
        )

    lines.extend(
        [
            "",
            "## Classified Runs (PRE vs POST Metrics & Integrity)",
            "",
            "| Family | Model / Variation | Universe | Seed | Source | Val Score | "
            "IC (PRE -> POST, Δ) | F1 (PRE -> POST) | MCC (PRE -> POST) | "
            "ECE (PRE -> POST) | SR1x (PRE -> POST) | Ckpt | PRE/POST NPZ | SHA256 | Leaf |",
            "|---|---|---|---:|---|---:|---|---|---|---|---|:-:|:-:|:-:|---|",
        ]
    )
    for e in entries:
        pre = e.get("metrics_pre") or {}
        post = e.get("metrics_post") or {}
        ic_cell = (
            f"{_fmt_num(pre.get('oos_rank_ic'), '.5f')} -> "
            f"{_fmt_num(post.get('oos_rank_ic'), '.5f')} "
            f"({_fmt_delta(pre.get('oos_rank_ic'), post.get('oos_rank_ic'), '+.5f')})"
        )
        f1_cell = f"{_fmt_num(pre.get('oos_f1_pos'))} -> {_fmt_num(post.get('oos_f1_pos'))}"
        mcc_cell = f"{_fmt_num(pre.get('oos_mcc'))} -> {_fmt_num(post.get('oos_mcc'))}"
        ece_cell = (
            f"{_fmt_num(pre.get('oos_ece'), '.5f')} -> {_fmt_num(post.get('oos_ece'), '.5f')}"
        )
        sr1_cell = (
            f"{_fmt_num(pre.get('oos_sr_1x'), '.2f')} -> {_fmt_num(post.get('oos_sr_1x'), '.2f')}"
        )
        ckpt_flag = "YES" if e.get("checkpoint_present") else "NO"
        pre_flag = "Y" if e.get("pre_npz_present") else "N"
        post_flag = "Y" if e.get("post_npz_present") else "N"
        npz_flag = f"{pre_flag}/{post_flag}"
        sha_flag = "OK" if e.get("sha256_verified") else "FAIL"
        lines.append(
            f"| `{e.get('family')}` | `{e.get('model_subpath')}` ({e.get('variation')}) | "
            f"`{e.get('universe')}` | {e.get('seed')} | `{e.get('source')}` | "
            f"{_fmt_num(e.get('val_score'), '.5f')} | {ic_cell} | {f1_cell} | {mcc_cell} | "
            f"{ece_cell} | {sr1_cell} | {ckpt_flag} | {npz_flag} | {sha_flag} | "
            f"`{e.get('leaf_rel')}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Google Drive (`rclone`) Pull & Incremental Copy + Optional 44-Metric Hook
# ---------------------------------------------------------------------------


def _run_cmd(
    argv: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        env=dict(env) if env is not None else None,
        check=check,
    )


def pull_colab_runs(
    *,
    drive_remote: str,
    runs_subdir: str,
    colab_pull_dir: Path,
    nodes: Sequence[str],
    campaign_id: str | None,
    rclone_bin: str,
    dry_run: bool,
    staging_dir: Path,
    min_free_gib: float,
    max_local_gib: float | None,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Selectively pull completed Colab (`f1..f5`) metadata + artifacts via `rclone copy`.

    Pulls tiny metadata (`receipts.jsonl`, `ccu_ledger.json`, `kernels/decision*.json`,
    `logs/worker-*.log`, `telemetry/*.jsonl.gz`) first, inspects `receipts.jsonl` for
    `status == "done"` jobs, and then downloads ONLY the final checkpoints, configs, and
    PRE/POST NPZs of completed jobs (skipping large optimizer resume states).
    """
    runs_remote = f"{drive_remote.rstrip('/')}/{runs_subdir.strip('/')}"
    planned_cmds: list[list[str]] = []
    pulled_campaigns: list[str] = []

    if campaign_id:
        campaigns = [campaign_id]
    else:
        ls_cmd = [rclone_bin, "lsf", "--dirs-only", runs_remote]
        planned_cmds.append(ls_cmd)
        if dry_run:
            return {
                "pulled": False,
                "dry_run": True,
                "runs_remote": runs_remote,
                "planned_commands": planned_cmds,
            }
        proc = _run_cmd(ls_cmd, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"rclone lsf failed on {runs_remote}: {proc.stderr.strip()}")
        campaigns = [ln.strip().rstrip("/") for ln in proc.stdout.splitlines() if ln.strip()]

    for cid in campaigns:
        if not _is_safe_single_name(cid):
            raise IntegrityError(f"SECURITY VIOLATION: unsafe campaign id: {cid!r}")
        _assert_no_holdout_2024(cid)
        for node in nodes:
            if not _is_safe_single_name(node):
                raise IntegrityError(f"SECURITY VIOLATION: unsafe node name: {node!r}")
            _assert_no_holdout_2024(node)
            remote_node = f"{runs_remote}/{cid}/{node}"
            local_node = colab_pull_dir / cid / node
            meta_cmd = [
                rclone_bin,
                "copy",
                remote_node,
                str(local_node),
                "--include",
                "/receipts.jsonl",
                "--include",
                "/ccu_ledger.json",
                "--include",
                "/campaign_config.json",
                "--include",
                "/kernels/decision*.json",
                "--include",
                "/logs/worker-*.log",
                "--include",
                "/logs/*__*.log",
                "--include",
                "/records/*.json",
                "--include",
                "/telemetry/*.jsonl",
                "--include",
                "/telemetry/*.jsonl.gz",
                "--transfers",
                "4",
                "--checkers",
                "8",
                "--retries",
                "5",
                "--low-level-retries",
                "20",
                "--stats",
                "0",
            ]
            planned_cmds.append(meta_cmd)
            if dry_run:
                continue

            check_disk_guard(
                staging_dir=staging_dir,
                min_free_gib=min_free_gib,
                max_local_gib=max_local_gib,
                extra_dirs=[colab_pull_dir],
                disk_usage_fn=disk_usage_fn,
            )
            local_node.mkdir(parents=True, exist_ok=True)
            proc = _run_cmd(meta_cmd, check=False)
            if proc.returncode != 0:
                continue  # node folder may not exist yet on Drive
            receipts_path = local_node / "receipts.jsonl"
            if not receipts_path.is_file():
                continue
            pulled_campaigns.append(f"{cid}/{node}")

            # Build exact file list for completed jobs' checkpoints, configs, and PRE/POST NPZs
            rel_files = _collect_remote_files_for_completed_receipts(receipts_path)
            if not rel_files:
                continue
            check_disk_guard(
                staging_dir=staging_dir,
                min_free_gib=min_free_gib,
                max_local_gib=max_local_gib,
                extra_dirs=[colab_pull_dir],
                disk_usage_fn=disk_usage_fn,
            )
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", suffix=".txt", delete=False
            ) as tf:
                tf.write("\n".join(sorted(rel_files)) + "\n")
                files_from = Path(tf.name)
            try:
                art_cmd = [
                    rclone_bin,
                    "copy",
                    remote_node,
                    str(local_node),
                    "--files-from-raw",
                    str(files_from),
                    "--transfers",
                    "4",
                    "--checkers",
                    "8",
                    "--retries",
                    "5",
                    "--low-level-retries",
                    "20",
                    "--stats",
                    "0",
                ]
                planned_cmds.append(art_cmd)
                _run_cmd(art_cmd, check=True)
            finally:
                if files_from.exists():
                    files_from.unlink()

    return {
        "pulled": not dry_run,
        "dry_run": dry_run,
        "runs_remote": runs_remote,
        "campaigns_nodes": pulled_campaigns,
        "planned_commands": planned_cmds,
    }


def _extract_node_relative_path(raw_path: Any) -> str | None:
    if not raw_path:
        return None
    raw_str = str(raw_path)
    _assert_no_holdout_2024(raw_str)
    _assert_not_credential_path(raw_str)
    if _has_unsafe_path_tokens(raw_str):
        return None
    parts = Path(raw_str).parts
    for anchor in _ANCHOR_DIRS:
        indices = [i for i, part in enumerate(parts) if part == anchor]
        if indices:
            rel_parts = parts[indices[-1] :]
            if any(p in ("", ".", "..") for p in rel_parts):
                return None
            rel = Path(*rel_parts).as_posix()
            _assert_no_holdout_2024(rel)
            _assert_not_credential_path(rel)
            if rel.startswith("/") or "\n" in rel or "\r" in rel or "\x00" in rel:
                return None
            return rel
    return None


def _collect_remote_files_for_completed_receipts(receipts_path: Path) -> set[str]:
    needed: set[str] = set()
    for raw_line in receipts_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or rec.get("status") != "done" or rec.get("dry_run"):
            continue
        ckpt = (
            (rec.get("checkpoint") or {}).get("path")
            if isinstance(rec.get("checkpoint"), Mapping)
            else None
        )
        ckpt_rel = _extract_node_relative_path(ckpt)
        if ckpt_rel:
            needed.add(ckpt_rel)
            # Family checkpoints live beside config.json, epoch_telemetry.jsonl.gz,
            # and the sibling best_model.pt / swa_model.pt pair.
            parent_rel = Path(ckpt_rel).parent
            if len(parent_rel.parts) >= 3:
                needed.add((parent_rel / "config.json").as_posix())
                needed.add((parent_rel / "epoch_telemetry.jsonl.gz").as_posix())
                if Path(ckpt_rel).name in ("swa_model.pt", "best_model.pt"):
                    needed.add((parent_rel / "best_model.pt").as_posix())
                    needed.add((parent_rel / "swa_model.pt").as_posix())
        npz = rec.get("npz") if isinstance(rec.get("npz"), Mapping) else {}
        for split in ("pre", "post"):
            p = (npz.get(split) or {}).get("path") if isinstance(npz.get(split), Mapping) else None
            rel = _extract_node_relative_path(p)
            if rel:
                needed.add(rel)
        ep_tel = _extract_node_relative_path(rec.get("trainer_epoch_telemetry"))
        if ep_tel:
            needed.add(ep_tel)
        # V12.7 per-record JSON & uncompressed telemetry JSONL
        rid = str(rec.get("record_id") or "").strip()
        if rid and _is_safe_single_name(rid):
            _assert_no_holdout_2024(rid)
            _assert_not_credential_path(rid)
            job_kind = str(((rec.get("job") or {}).get("kind")) or "").lower()
            if job_kind == "v12_7" or rid.lower().startswith("v12_7"):
                needed.add(f"records/{rid}.json")
                needed.add(f"telemetry/{rid}.jsonl")
        # Include any trained ladder candidate NPZs/checkpoints
        for cand in (rec.get("candidates") or {}).values():
            if not isinstance(cand, Mapping):
                continue
            for key in ("npz_path", "post_npz_path", "best_checkpoint"):
                rel = _extract_node_relative_path(cand.get(key))
                if rel:
                    needed.add(rel)
                    if key == "npz_path" and rel.endswith(".npz"):
                        p_rel = Path(rel)
                        needed.add(
                            p_rel.with_name(f"{p_rel.stem}__posttrain_aligned.npz").as_posix()
                        )
            cand_rid = str(cand.get("record_id") or "").strip()
            if cand_rid and _is_safe_single_name(cand_rid):
                _assert_no_holdout_2024(cand_rid)
                _assert_not_credential_path(cand_rid)
                needed.add(f"checkpoints/{cand_rid}.best.pt")
    for rel in needed:
        _assert_no_holdout_2024(rel)
        _assert_not_credential_path(rel)
        if _has_unsafe_path_tokens(rel) or rel.startswith("/"):
            raise IntegrityError(f"SECURITY VIOLATION: unsafe --files-from-raw entry: {rel!r}")
    return needed


def sync_archive_to_drive(
    *,
    staging_dir: Path,
    drive_remote: str,
    drive_dest_subdir: str,
    rclone_bin: str,
    dry_run: bool,
) -> dict[str, Any]:
    """Mirror `staging_dir` incrementally to Google Drive via `rclone copy` (NEVER deletes!)."""
    _assert_no_holdout_2024(staging_dir)
    _assert_no_holdout_2024(drive_remote)
    _assert_no_holdout_2024(drive_dest_subdir)
    target = f"{drive_remote.rstrip('/')}/{drive_dest_subdir.strip('/')}"
    # Strictly `rclone copy` + `--skip-links` (never `sync`, `--delete-*`, or `--copy-links`).
    copy_cmd = [
        rclone_bin,
        "copy",
        str(staging_dir),
        target,
        "--exclude",
        "*.tmp.*",
        "--exclude",
        "*.tmp",
        "--exclude",
        "_colab_pull/**",
        "--skip-links",
        "--transfers",
        "4",
        "--checkers",
        "8",
        "--retries",
        "5",
        "--low-level-retries",
        "20",
        "--drive-chunk-size",
        "64M",
        "--stats",
        "0",
    ]
    if dry_run:
        return {"synced": False, "dry_run": True, "target": target, "command": copy_cmd}
    proc = _run_cmd(copy_cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"rclone copy to {target} failed: {proc.stderr.strip()}")
    return {
        "synced": True,
        "dry_run": False,
        "target": target,
        "command": copy_cmd,
    }


def run_44metrics_hook(
    *,
    staging_dir: Path,
    entries: Sequence[Mapping[str, Any]],
    workers: int,
    strict_all_models: bool,
    run_all_robustness: bool,
    dry_run: bool,
) -> dict[str, Any]:
    """Invoke `run_master_38metrics_9robustness_v13_fp32.py` against the classified archive."""
    auditor = REPO_ROOT / "scripts" / "run_master_38metrics_9robustness_v13_fp32.py"
    out_dir = staging_dir / "audit_44metrics"
    valid_audit_arms = ("moderno", "continuo", "window_2020_2023")
    present_pairs = sorted(
        {
            (str(e["market"]).upper(), str(e["arm"]).lower())
            for e in entries
            if e.get("market") and str(e.get("arm", "")).lower() in valid_audit_arms
        }
    )
    if not present_pairs:
        markets_all = sorted({str(e["market"]).upper() for e in entries if e.get("market")}) or [
            "CN",
            "US",
        ]
        invocations: list[tuple[list[str], list[str], Path]] = [
            (markets_all, ["moderno", "continuo"], out_dir)
        ]
    else:
        all_markets = sorted({m for m, _a in present_pairs})
        all_arms = sorted({a for _m, a in present_pairs})
        if len(present_pairs) == len(all_markets) * len(all_arms):
            invocations = [(all_markets, all_arms, out_dir)]
        else:
            # Sparse market/arm subsets: invoke strictly per present arm (NEVER Cartesian!).
            invocations = [
                (
                    sorted({m for m, a in present_pairs if a == arm_k}),
                    [arm_k],
                    out_dir / arm_k,
                )
                for arm_k in all_arms
            ]

    cmds: list[list[str]] = []
    for inv_markets, inv_arms, inv_out in invocations:
        c = [
            sys.executable,
            str(auditor),
            "--campaign-root",
            str(staging_dir),
            "--out-dir",
            str(inv_out),
            "--markets",
            ",".join(inv_markets),
            "--arms",
            ",".join(inv_arms),
            "--workers",
            str(max(1, int(workers))),
        ]
        if strict_all_models:
            c.append("--strict-all-models")
        if run_all_robustness:
            c.append("--run-all-robustness")
        cmds.append(c)

    if dry_run:
        return {
            "ran": False,
            "dry_run": True,
            "out_dir": str(out_dir),
            "command": cmds[0],
            "commands": cmds,
            "pairs": present_pairs,
        }

    # Build a clean transient market-keyed view of archived RIVAL__*.npz so `_detect_market`
    # always sees `/<MARKET>/RIVAL__*.npz` without renaming archived files.
    with tempfile.TemporaryDirectory(prefix="v14_rivals_view_") as tmp_rivals:
        rivals_view = Path(tmp_rivals)
        has_rivals = False
        rivals_dir = staging_dir / "RIVALS_SOTA"
        if rivals_dir.is_dir():
            for e in entries:
                if e.get("family") != "RIVALS_SOTA" or not e.get("pre_npz_file"):
                    continue
                src = staging_dir / str(e["leaf_rel"]) / str(e["pre_npz_file"])
                if not src.is_file():
                    continue
                dst = rivals_view / str(e["market"]).upper() / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    os.symlink(src, dst)
                has_rivals = True
        env = dict(os.environ)
        env.setdefault("CUDA_VISIBLE_DEVICES", "")
        for base_cmd in cmds:
            full_cmd = list(base_cmd)
            if has_rivals:
                full_cmd.extend(["--rivals-root", str(rivals_view)])
            else:
                full_cmd.extend(["--rivals-root", ""])
            proc = _run_cmd(full_cmd, env=env, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"44-metrics auditor failed (rc={proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()[-1000:]}"
                )
    return {
        "ran": True,
        "dry_run": False,
        "out_dir": str(out_dir),
        "command": cmds[0],
        "commands": cmds,
        "pairs": present_pairs,
    }


# ---------------------------------------------------------------------------
# End-to-end orchestration & CLI
# ---------------------------------------------------------------------------


def run_archiver(
    *,
    staging_dir: Path,
    campaign_roots: Sequence[Path],
    rivals_roots: Sequence[Path],
    colab_pull_dir: Path,
    drive_remote: str = DEFAULT_DRIVE_REMOTE,
    drive_dest_subdir: str = DEFAULT_DRIVE_DEST_SUBDIR,
    colab_runs_subdir: str = DEFAULT_COLAB_RUNS_SUBDIR,
    colab_campaign_id: str | None = None,
    colab_nodes: Sequence[str] = DEFAULT_COLAB_NODES,
    dry_run: bool = False,
    local_only: bool = False,
    do_pull_colab: bool = False,
    do_sync_drive: bool = False,
    do_run_44metrics: bool = False,
    strict_44metrics: bool = False,
    robustness_44metrics: bool = False,
    metrics_workers: int = 4,
    do_verify: bool = False,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    max_local_gib: float | None = DEFAULT_MAX_LOCAL_GIB,
    include_dry_run: bool = False,
    include_resume_checkpoints: bool = False,
    allow_hash_mismatch: bool = False,
    rclone_bin: str | None = None,
    disk_usage_fn: Callable[[Path], Any] = shutil.disk_usage,
) -> dict[str, Any]:
    """Execute one full incremental classify -> stage -> verify -> catalog -> sync cycle."""
    if local_only and (do_pull_colab or do_sync_drive):
        raise ValueError("--local-only cannot be combined with --pull-colab-runs or --sync-drive")

    resolved_rclone = str(rclone_bin) if rclone_bin else default_rclone_bin()

    # Fail closed on any holdout_2024 reference in roots, staging, or remotes
    for check_val in (
        staging_dir,
        colab_pull_dir,
        drive_remote,
        drive_dest_subdir,
        colab_runs_subdir,
        *campaign_roots,
        *rivals_roots,
    ):
        _assert_no_holdout_2024(check_val)
    if colab_campaign_id:
        _assert_no_holdout_2024(colab_campaign_id)

    t0 = time.monotonic()
    hash_cache = HashCache()

    # Check disk guard before any write or pull
    disk_report = check_disk_guard(
        staging_dir=staging_dir,
        min_free_gib=min_free_gib,
        max_local_gib=max_local_gib,
        extra_dirs=[colab_pull_dir] if do_pull_colab else (),
        disk_usage_fn=disk_usage_fn,
    )

    pull_report: dict[str, Any] | None = None
    all_campaign_roots = list(campaign_roots)
    if do_pull_colab and not local_only:
        pull_report = pull_colab_runs(
            drive_remote=drive_remote,
            runs_subdir=colab_runs_subdir,
            colab_pull_dir=colab_pull_dir,
            nodes=colab_nodes,
            campaign_id=colab_campaign_id,
            rclone_bin=resolved_rclone,
            dry_run=dry_run,
            staging_dir=staging_dir,
            min_free_gib=min_free_gib,
            max_local_gib=max_local_gib,
            disk_usage_fn=disk_usage_fn,
        )
        if colab_pull_dir not in all_campaign_roots:
            all_campaign_roots.append(colab_pull_dir)

    node_dirs = discover_campaign_node_dirs(all_campaign_roots, exclude_dir=staging_dir)
    campaign_jobs = discover_campaign_jobs(
        node_dirs,
        include_dry_run=include_dry_run,
        include_resume_checkpoints=include_resume_checkpoints,
        colab_pull_dir=colab_pull_dir,
    )
    rival_jobs = discover_rivals_jobs(
        rivals_roots,
        include_resume_checkpoints=include_resume_checkpoints,
    )
    jobs = merge_discovered_jobs(campaign_jobs, rival_jobs)

    # Pre-check disk guard with projected additional non-hardlinked bytes
    projected_add = sum(estimate_additional_bytes(j, staging_dir) for j in jobs)
    disk_report = check_disk_guard(
        staging_dir=staging_dir,
        min_free_gib=min_free_gib,
        max_local_gib=max_local_gib,
        additional_new_bytes=0 if dry_run else projected_add,
        extra_dirs=[colab_pull_dir] if do_pull_colab else (),
        disk_usage_fn=disk_usage_fn,
    )

    staged_now: dict[str, dict[str, Any]] = {}
    for job in jobs:
        if not dry_run:
            add_bytes = estimate_additional_bytes(job, staging_dir)
            check_disk_guard(
                staging_dir=staging_dir,
                min_free_gib=min_free_gib,
                max_local_gib=max_local_gib,
                additional_new_bytes=add_bytes,
                extra_dirs=[colab_pull_dir] if do_pull_colab else (),
                disk_usage_fn=disk_usage_fn,
            )
        entry = stage_job(
            job,
            staging_dir=staging_dir,
            dry_run=dry_run,
            hash_cache=hash_cache,
            allow_hash_mismatch=allow_hash_mismatch,
        )
        staged_now[entry["leaf_rel"]] = entry

    # Preserve previously archived leaves from earlier runs in INDEX.json / INDEX.md
    existing_entries = scan_existing_staged_leaves(
        staging_dir, hash_cache=hash_cache, verify_hashes=do_verify
    )
    merged_entries = {**existing_entries, **staged_now}

    # Keep generated_utc stable if index content didn't change (idempotent catalog writes!)
    existing_index = _read_json_optional(staging_dir / "INDEX.json")
    prev_ts = existing_index.get("generated_utc") if existing_index else None
    candidate_index = build_master_index(
        list(merged_entries.values()),
        staging_dir=staging_dir,
        drive_remote=drive_remote,
        drive_dest_subdir=drive_dest_subdir,
        generated_utc=prev_ts,
    )
    if existing_index is not None and existing_index == candidate_index:
        index_payload = candidate_index
    else:
        index_payload = build_master_index(
            list(merged_entries.values()),
            staging_dir=staging_dir,
            drive_remote=drive_remote,
            drive_dest_subdir=drive_dest_subdir,
            generated_utc=datetime.now(UTC).isoformat(),
        )
    index_md = render_index_markdown(index_payload)

    catalog_changed = False
    if not dry_run:
        staging_dir.mkdir(parents=True, exist_ok=True)
        idx_json_changed, _ = write_text_atomic_if_changed(
            staging_dir / "INDEX.json",
            json.dumps(index_payload, indent=2, sort_keys=True, default=str) + "\n",
        )
        idx_md_changed, _ = write_text_atomic_if_changed(staging_dir / "INDEX.md", index_md)
        catalog_changed = idx_json_changed or idx_md_changed

    verify_failures: list[dict[str, Any]] = []
    if do_verify and not dry_run:
        for rel in sorted(merged_entries):
            vres = verify_leaf_sha256sums(staging_dir / rel, hash_cache=hash_cache)
            if not vres["ok"]:
                verify_failures.append(vres)
        if verify_failures:
            raise IntegrityError(
                f"SHA-256 verification failed for {len(verify_failures)} leaf(s): "
                f"{verify_failures[0]['leaf']}: {verify_failures[0]['errors']}"
            )

    metrics44_report: dict[str, Any] | None = None
    if do_run_44metrics:
        metrics44_report = run_44metrics_hook(
            staging_dir=staging_dir,
            entries=list(merged_entries.values()),
            workers=metrics_workers,
            strict_all_models=strict_44metrics,
            run_all_robustness=robustness_44metrics,
            dry_run=dry_run,
        )

    sync_report: dict[str, Any] | None = None
    if do_sync_drive and not local_only:
        sync_report = sync_archive_to_drive(
            staging_dir=staging_dir,
            drive_remote=drive_remote,
            drive_dest_subdir=drive_dest_subdir,
            rclone_bin=resolved_rclone,
            dry_run=dry_run,
        )

    return {
        "ok": True,
        "dry_run": dry_run,
        "local_only": local_only,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "staging_dir": str(staging_dir),
        "node_dirs_scanned": [str(p) for p in node_dirs],
        "jobs_discovered": len(jobs),
        "files_changed_total": sum(int(e.get("files_changed") or 0) for e in staged_now.values()),
        "total_catalog_entries": len(merged_entries),
        "catalog_changed": catalog_changed,
        "disk_guard": disk_report,
        "pull_colab": pull_report,
        "metrics44": metrics44_report,
        "sync_drive": sync_report,
        "index": index_payload,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Automated Classified Google Drive Model & Telemetry Archiver for MARS-TITAN V14 "
            "(DGX + Rivals + Colab f1..f5)."
        )
    )
    p.add_argument(
        "--staging-dir",
        default=str(DEFAULT_STAGING_DIR),
        help=f"Local classified archive root (default: {DEFAULT_STAGING_DIR})",
    )
    p.add_argument(
        "--dgx-campaign-root",
        default=str(DEFAULT_DGX_CAMPAIGN_ROOT),
        help=f"Local DGX campaign root (default: {DEFAULT_DGX_CAMPAIGN_ROOT})",
    )
    p.add_argument(
        "--rivals-root",
        default=str(DEFAULT_RIVALS_ROOT),
        help=f"Local rivals_v14 runs root (default: {DEFAULT_RIVALS_ROOT})",
    )
    p.add_argument(
        "--campaign-root",
        action="append",
        default=[],
        help="Additional repeatable campaign root directory (e.g., local Colab mirrors)",
    )
    p.add_argument(
        "--no-default-sources",
        action="store_true",
        help="Ignore default DGX/rivals roots; use only explicit --campaign-root / --rivals-root",
    )
    p.add_argument(
        "--colab-pull-dir",
        default=None,
        help="Local cache for pulled Colab runs (default: sibling `.<staging>_colab_pull`)",
    )
    p.add_argument(
        "--drive-remote",
        default=DEFAULT_DRIVE_REMOTE,
        help=f"rclone Drive root remote (default: {DEFAULT_DRIVE_REMOTE})",
    )
    p.add_argument(
        "--drive-dest-subdir",
        default=DEFAULT_DRIVE_DEST_SUBDIR,
        help=f"Classified destination subdir on Drive (default: {DEFAULT_DRIVE_DEST_SUBDIR})",
    )
    p.add_argument(
        "--colab-runs-subdir",
        default=DEFAULT_COLAB_RUNS_SUBDIR,
        help=f"Remote Colab runs subdir on Drive (default: {DEFAULT_COLAB_RUNS_SUBDIR})",
    )
    p.add_argument(
        "--colab-campaign-id",
        default=None,
        help="Optional Colab campaign ID under runs/ (default: auto-discover all campaigns)",
    )
    p.add_argument(
        "--colab-nodes",
        default=",".join(DEFAULT_COLAB_NODES),
        help="Comma-separated Colab node names (default: f1,f2,f3,f4,f5)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect, classify, and verify sources without writing to staging or Drive",
    )
    p.add_argument(
        "--local-only",
        action="store_true",
        help="Stage locally only; never invoke rclone to pull or push Google Drive",
    )
    p.add_argument(
        "--pull-colab-runs",
        action="store_true",
        help="Selectively pull completed Colab f1..f5 runs from Drive before classifying",
    )
    p.add_argument(
        "--sync-drive",
        action="store_true",
        help="Mirror classified archive to Drive via `rclone copy` (never deletes prior files)",
    )
    p.add_argument(
        "--max-local-gib",
        type=float,
        default=DEFAULT_MAX_LOCAL_GIB,
        help=f"Max non-hardlinked local staging GiB allowed (default: {DEFAULT_MAX_LOCAL_GIB})",
    )
    p.add_argument(
        "--min-free-gib",
        type=float,
        default=DEFAULT_MIN_FREE_GIB,
        help=(
            f"Refuse to stage if `/` or staging FS free GiB < floor "
            f"(default: {DEFAULT_MIN_FREE_GIB})"
        ),
    )
    p.add_argument(
        "--run-44metrics",
        action="store_true",
        help="Invoke scripts/run_master_38metrics_9robustness_v13_fp32.py on the archived NPZs",
    )
    p.add_argument(
        "--strict-44metrics",
        action="store_true",
        help="Pass --strict-all-models to the 44-metrics auditor hook",
    )
    p.add_argument(
        "--robustness-44metrics",
        action="store_true",
        help="Pass --run-all-robustness to the 44-metrics auditor hook",
    )
    p.add_argument(
        "--44metrics-workers",
        dest="metrics_workers",
        type=int,
        default=4,
        help="CPU workers for --run-44metrics (default: 4)",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Verify SHA256SUMS.txt across every staged leaf after archiving",
    )
    p.add_argument(
        "--include-dry-run",
        action="store_true",
        help="Include receipts marked `dry_run: true` (default: skipped)",
    )
    p.add_argument(
        "--include-resume-checkpoints",
        action="store_true",
        help="Also archive large optimizer resume blobs (`last_checkpoint.pt`, `pretrain_done.pt`)",
    )
    p.add_argument(
        "--allow-hash-mismatch",
        action="store_true",
        help="Record SHA-256 receipt mismatches instead of failing closed",
    )
    p.add_argument(
        "--rclone-bin",
        default=None,
        help="Path to rclone executable (default: PATH lookup with ~/.local/bin/rclone fallback)",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit full structured run report JSON to stdout",
    )
    return p


def _print_human_summary(report: Mapping[str, Any]) -> None:
    idx = report["index"]
    summary = idx["summary"]
    mode = "DRY-RUN" if report["dry_run"] else "STAGED"
    print(
        f"[v14-archiver][{mode}] discovered={report['jobs_discovered']} "
        f"catalog_total={summary['total_models']} "
        f"ckpts={summary['checkpoints_present']} "
        f"pre_npz={summary['pre_npz_present']} post_npz={summary['post_npz_present']} "
        f"sha256_ok={summary['sha256_verified_all']} "
        f"free_gib={report['disk_guard']['free_gib']} "
        f"elapsed={report['elapsed_s']:.2f}s"
    )
    for e in idx["entries"]:
        pre = e.get("metrics_pre") or {}
        post = e.get("metrics_post") or {}
        ic_pre = _fmt_num(pre.get("oos_rank_ic"), ".5f")
        ic_post = _fmt_num(post.get("oos_rank_ic"), ".5f")
        print(
            f"  - {e['leaf_rel']} | src={e['source']} hw={e['hardware']} "
            f"val={_fmt_num(e.get('val_score'), '.5f')} "
            f"IC={ic_pre}->{ic_post} "
            f"ckpt={e['checkpoint_files']} pre={e['pre_npz_file']} post={e['post_npz_file']} "
            f"tel={e['telemetry_files_count']} kdec={e['kernel_decision_file']} "
            f"sha_ok={e['sha256_verified']}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)

    staging_dir = Path(ns.staging_dir)
    colab_pull_dir = (
        Path(ns.colab_pull_dir)
        if ns.colab_pull_dir
        else staging_dir.parent / f".{staging_dir.name}_colab_pull"
    )
    campaign_roots: list[Path] = [Path(p) for p in ns.campaign_root]
    rivals_roots: list[Path] = []
    if not ns.no_default_sources:
        if ns.dgx_campaign_root:
            campaign_roots.insert(0, Path(ns.dgx_campaign_root))
        if ns.rivals_root:
            rivals_roots.append(Path(ns.rivals_root))
    elif ns.rivals_root and ns.rivals_root != str(DEFAULT_RIVALS_ROOT):
        rivals_roots.append(Path(ns.rivals_root))

    nodes = tuple(n.strip() for n in str(ns.colab_nodes).split(",") if n.strip())
    try:
        report = run_archiver(
            staging_dir=staging_dir,
            campaign_roots=campaign_roots,
            rivals_roots=rivals_roots,
            colab_pull_dir=colab_pull_dir,
            drive_remote=ns.drive_remote,
            drive_dest_subdir=ns.drive_dest_subdir,
            colab_runs_subdir=ns.colab_runs_subdir,
            colab_campaign_id=ns.colab_campaign_id,
            colab_nodes=nodes,
            dry_run=bool(ns.dry_run),
            local_only=bool(ns.local_only),
            do_pull_colab=bool(ns.pull_colab_runs),
            do_sync_drive=bool(ns.sync_drive),
            do_run_44metrics=bool(ns.run_44metrics),
            strict_44metrics=bool(ns.strict_44metrics),
            robustness_44metrics=bool(ns.robustness_44metrics),
            metrics_workers=int(ns.metrics_workers),
            do_verify=bool(ns.verify),
            min_free_gib=float(ns.min_free_gib),
            max_local_gib=float(ns.max_local_gib) if ns.max_local_gib is not None else None,
            include_dry_run=bool(ns.include_dry_run),
            include_resume_checkpoints=bool(ns.include_resume_checkpoints),
            allow_hash_mismatch=bool(ns.allow_hash_mismatch),
            rclone_bin=str(ns.rclone_bin) if ns.rclone_bin else None,
        )
    except (DiskSpaceGuardError, IntegrityError, ValueError, RuntimeError) as exc:
        print(f"[v14-archiver][ERROR] {exc}", file=sys.stderr)
        return 2

    if ns.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        _print_human_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
