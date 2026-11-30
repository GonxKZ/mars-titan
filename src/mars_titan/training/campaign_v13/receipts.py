"""Receipts and fingerprints of the V13 campaign.

A receipt is one JSON line per job attempt. It names the job, the data and the code it ran on,
what it really did (epochs, optimizer steps, time per phase, memory) and the artefacts it left
(checkpoint and prediction files with their SHA-256).
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from mars_titan.training.campaign_v13.jobs import PRE_2024_DAY_LIMIT
from mars_titan.training.campaign_v13.telemetry import _json_safe

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[4]
CODE_FILES: tuple[str, ...] = (
    "scripts/run_family_campaign_v13_fp32.py",
    "scripts/train_and_certify_5families_fp32.py",
    "scripts/run_dgx_10h_full_dataset_large_models_fp32.py",
    "scripts/full_dataset_autosize_hpo_fp32.py",
    "scripts/run_v12_5_mcjepa_moe_loop_scaling_gpu_fp32.py",
    "scripts/run_v12_6_dualpath_gpu_cn_us_crypto_fp32.py",
    "scripts/run_v12_7_dfl_sharpe_symplectic_gpu_fp32.py",
    "src/mars_titan/models/mmarrs/scalable_moe_loop_mcjepa_v12.py",
    "src/mars_titan/models/mmarrs/dl_lifecycle_masterpiece_sota.py",
)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "cal", "eval")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path | str | None) -> dict[str, Any] | None:
    """Path, size and SHA-256 of an artefact (None when it does not exist)."""
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256_file(path))


@functools.lru_cache(maxsize=4)
def code_fingerprint(repo_root: str | None = None) -> dict[str, Any]:
    """Git revision (when there is one) plus the SHA-256 of the files that define a run."""
    root = Path(repo_root) if repo_root else REPO_ROOT
    files: dict[str, str] = {}
    package = root / "src" / "mars_titan" / "training" / "campaign_v13"
    names = list(CODE_FILES) + sorted(
        str(p.relative_to(root)) for p in package.glob("*.py") if p.is_file()
    )
    for rel in names:
        path = root / rel
        if path.is_file():
            files[rel] = sha256_file(path)
    combined = hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    git_sha, dirty = None, None
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if head.returncode == 0:
            git_sha = head.stdout.strip()
            status = subprocess.run(
                ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return dict(sha256=combined, git_sha=git_sha, git_dirty=dirty, files=files)


def _day_of(session: Mapping[str, Any]) -> int:
    day = session.get("day_int")
    if day is None:
        raise RuntimeError("SEAL CHECK FAILED: a session has no day_int")
    if hasattr(day, "reshape"):
        return int(day.reshape(-1)[0])
    return int(day)


def _days_of(sessions: Any) -> list[int]:
    """Day of every session; lazy stores answer from their index without rebuilding sessions."""
    reader = getattr(sessions, "day_ints", None)
    if callable(reader):
        return [int(day) for day in reader()]
    return [_day_of(s) for s in sessions]


def verify_splits(splits: Mapping[str, Any], *, market: str) -> dict[str, Any]:
    """Fail closed unless every session is before 2024-01-01 and floating data is float32."""
    if str(splits.get("market", market)).upper() != str(market).upper():
        raise RuntimeError(f"market mismatch: splits={splits.get('market')!r} job={market!r}")
    summary: dict[str, Any] = {}
    max_day = -1
    for name in SPLIT_NAMES:
        sessions: Sequence[Mapping[str, Any]] = splits.get(name)
        if sessions is None:
            sessions = []
        days = _days_of(sessions)
        for day in days:
            if day >= PRE_2024_DAY_LIMIT:
                raise RuntimeError(
                    f"SEAL VIOLATION in {name}: day_int={day} >= {PRE_2024_DAY_LIMIT} (2024-01-01)"
                )
        for session in (sessions[0], sessions[-1]) if len(sessions) else ():
            for key, value in session.items():
                dtype = getattr(value, "dtype", None)
                is_float = getattr(value, "is_floating_point", None)
                if callable(is_float) and is_float() and str(dtype) != "torch.float32":
                    raise RuntimeError(f"FP32 VIOLATION in {name}[{key!r}]: dtype={dtype}")
        summary[name] = dict(
            sessions=len(sessions),
            first_day=min(days) if days else None,
            last_day=max(days) if days else None,
        )
        max_day = max([max_day, *days])
    summary["max_day"] = max_day
    summary["strictly_pre_2024"] = bool(max_day < PRE_2024_DAY_LIMIT)
    return summary


def data_fingerprint(
    splits: Mapping[str, Any], *, market: str, arm: str, dataset: str, verified: Mapping[str, Any]
) -> dict[str, Any]:
    """Identity of the data a job trained on (loader hash when present, else its structure)."""
    meta = {
        key: value
        for key, value in splits.items()
        if key not in SPLIT_NAMES and isinstance(value, str | int | float | bool)
    }
    structure = dict(market=market, arm=arm, dataset=dataset, splits=dict(verified), meta=meta)
    structural = hashlib.sha256(
        json.dumps(structure, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    declared = splits.get("dataset_sha256")
    return dict(
        sha256=str(declared) if declared else structural,
        source="loader_dataset_sha256" if declared else "structural",
        structural_sha256=structural,
        market=market,
        arm=arm,
        dataset=dataset,
        enrichment_mode=splits.get("enrichment_mode"),
        dims=dict(splits.get("dims") or {}),
        splits=dict(verified),
        blocks=splits.get("campaign_blocks"),
        base_dataset_sha256=splits.get("base_dataset_sha256"),
        purge_sessions=splits.get("purge_sessions"),
        block_columns={
            str(name): {
                key: entry.get(key)
                for key in ("physics_offset", "physics_feature_width", "physics_mask_width", "keys")
            }
            for name, entry in dict(splits.get("block_layout") or {}).items()
        },
    )


def ablation_fingerprint(base: Mapping[str, Any], ablation: Mapping[str, Any]) -> dict[str, Any]:
    """Data fingerprint of a job that trains with some feature blocks zeroed.

    The identity changes with the blocks removed (so no receipt of an ablated job can be taken
    for one on the full data) and keeps the hash of the data it was derived from.
    """
    out = dict(base)
    spec = dict(
        base=base.get("sha256"),
        blocks=list(ablation.get("blocks") or []),
        columns=[[c["start"], c["stop"]] for c in ablation.get("columns") or []],
        value=ablation.get("value", 0.0),
    )
    out.update(
        sha256=hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest(),
        source=f"{base.get('source')}+ablation",
        unablated_sha256=base.get("sha256"),
        ablation=dict(ablation),
    )
    return out


def append_jsonl_locked(path: Path, record: Mapping[str, Any]) -> None:
    """Append one JSON line; an advisory lock keeps concurrent workers from interleaving."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_json_safe(dict(record)), sort_keys=True, default=str) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.write(line)
        fh.flush()
        if fcntl is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out
