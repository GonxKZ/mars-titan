#!/usr/bin/env python3
"""Pack the v13 launch dataset into a few compressed bundles (tar + zstd) for Google Drive.

Why bundles: Drive throttles API requests per OAuth client project, and the shared rclone
client is throttled for everyone at peak hours. File by file, the dataset needs thousands of
requests for every upload and for every Colab session start; a few large bundles need a few
dozen, and the float32 arrays compress about 2.4x, so every session start downloads less.

Bundles are only a transport. MANIFEST.sha256 (one SHA-256 per data file) stays the source
of truth: "verify" hashes every byte that comes out of every bundle against it, and the Colab
bootstrap hashes every extracted file again.

    pack    --data-root ROOT --manifest MANIFEST.sha256 --out-dir OUT
    verify  --manifest MANIFEST.sha256 --out-dir OUT

OUT/BUNDLES.json is the index; OUT/bundles/<group>.<nnn>.tar.zst are the bundles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "v13_data_bundles/1"
HOLDOUT_TOKEN = "holdout_2024"
INDEX_NAME = "BUNDLES.json"
BUNDLE_DIR = "bundles"
BUNDLE_SUFFIX = ".tar.zst"
_IO_CHUNK = 4 << 20
TAR_CREATE_FLAGS = (
    "--no-recursion",
    "--format=gnu",
    "--owner=0",
    "--group=0",
    "--numeric-owner",
    "--mtime=@0",
    "--mode=0644",
)


@dataclass(frozen=True)
class Shard:
    name: str
    group: str
    files: tuple[str, ...]
    raw_bytes: int


@dataclass
class PackedShard:
    shard: Shard
    bytes: int
    sha256: str
    reused: bool = False
    seconds: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as fh:
        while True:
            block = fh.read(_IO_CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    """Read a 'sha256sum' style manifest into {relative path: digest}."""
    expected: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw:
            continue
        digest, sep, rel = raw.partition("  ")
        unsafe = rel.startswith("/") or ".." in rel.split("/") or HOLDOUT_TOKEN in rel
        if not sep or len(digest) != 64 or not rel or unsafe:
            raise ValueError(f"invalid or unsafe manifest line: {raw[:120]!r}")
        if rel in expected:
            raise ValueError(f"path listed twice in the manifest: {rel}")
        expected[rel] = digest
    if not expected:
        raise ValueError(f"empty manifest: {path}")
    return expected


def group_of(rel: str) -> str:
    """The unit a session can ask for: store/<MKT>/<part>, blocks/<MKT>/<block>, or the top dir."""
    parts = rel.split("/")
    if parts[0] in ("store", "blocks") and len(parts) >= 4:
        return "/".join(parts[:3])
    return parts[0] if len(parts) > 1 else "_root"


def _plan_group(group: str, rels: list[str], sizes: dict[str, int], target: int) -> list[Shard]:
    shards: list[Shard] = []
    current: list[str] = []
    current_bytes = 0
    for rel in [*sorted(rels), None]:
        size = sizes[rel] if rel is not None else 0
        full = current_bytes >= target or (current and current_bytes + size > target)
        if current and (rel is None or full):
            name = f"{group.replace('/', '__')}.{len(shards):03d}{BUNDLE_SUFFIX}"
            shards.append(Shard(name, group, tuple(current), current_bytes))
            current, current_bytes = [], 0
        if rel is not None:
            current.append(rel)
            current_bytes += size
    return shards


def plan_shards(sizes: dict[str, int], target_bytes: int) -> list[Shard]:
    """Deterministic plan: files sorted inside their group, packed up to target_bytes.

    A file larger than the target gets a bundle of its own.
    """
    if target_bytes <= 0:
        raise ValueError("target_bytes must be positive")
    by_group: dict[str, list[str]] = {}
    for rel in sizes:
        by_group.setdefault(group_of(rel), []).append(rel)
    shards: list[Shard] = []
    for group in sorted(by_group):
        shards.extend(_plan_group(group, by_group[group], sizes, target_bytes))
    return shards


def shard_fingerprint(shard: Shard, manifest: dict[str, str], level: int) -> str:
    digest = hashlib.sha256()
    digest.update(f"{SCHEMA}\0{shard.name}\0{level}\0{' '.join(TAR_CREATE_FLAGS)}\n".encode())
    for rel in shard.files:
        digest.update(f"{rel}\0{manifest[rel]}\n".encode())
    return digest.hexdigest()


def pack_shard(
    root: Path,
    shard: Shard,
    out_dir: Path,
    manifest: dict[str, str],
    *,
    level: int = 1,
    threads: int = 4,
) -> PackedShard:
    """tar | zstd one shard, hashing the compressed stream while it is written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final = out_dir / shard.name
    sidecar = out_dir / (shard.name + ".json")
    fingerprint = shard_fingerprint(shard, manifest, level)
    if final.is_file() and sidecar.is_file():
        try:
            known = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        if known.get("fingerprint") == fingerprint and known.get("bytes") == final.stat().st_size:
            return PackedShard(shard, int(known["bytes"]), str(known["sha256"]), reused=True)
    started = time.monotonic()
    tmp = out_dir / (shard.name + f".tmp.{os.getpid()}")
    with tempfile.NamedTemporaryFile("wb", dir=out_dir, prefix=".names.", delete=False) as names:
        names.write(b"".join(rel.encode() + b"\0" for rel in shard.files))
        names_path = Path(names.name)
    digest = hashlib.sha256()
    written = 0
    tar_cmd = [
        "tar",
        "--create",
        "--file=-",
        f"--directory={root}",
        *TAR_CREATE_FLAGS,  # positional for GNU tar: they must precede --files-from
        "--null",
        f"--files-from={names_path}",
    ]
    zstd_cmd = ["zstd", f"-{level}", f"-T{max(1, threads)}", "-q", "-c"]
    try:
        tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
        zstd = subprocess.Popen(zstd_cmd, stdin=tar.stdout, stdout=subprocess.PIPE)
        assert tar.stdout is not None and zstd.stdout is not None
        tar.stdout.close()  # zstd owns the read end: tar gets SIGPIPE if zstd dies
        with tmp.open("wb") as fh:
            while True:
                block = zstd.stdout.read(_IO_CHUNK)
                if not block:
                    break
                digest.update(block)
                fh.write(block)
                written += len(block)
            fh.flush()
            os.fsync(fh.fileno())
        zstd_rc, tar_rc = zstd.wait(), tar.wait()
        if tar_rc != 0 or zstd_rc != 0:
            raise RuntimeError(f"{shard.name}: tar exit {tar_rc}, zstd exit {zstd_rc}")
        os.replace(tmp, final)
    finally:
        names_path.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    packed = PackedShard(
        shard, written, digest.hexdigest(), seconds=round(time.monotonic() - started, 2)
    )
    sidecar_tmp = out_dir / (sidecar.name + f".tmp.{os.getpid()}")
    sidecar_tmp.write_text(
        json.dumps({"fingerprint": fingerprint, "bytes": written, "sha256": packed.sha256}),
        encoding="utf-8",
    )
    os.replace(sidecar_tmp, sidecar)
    return packed


def build_index(
    packed: list[PackedShard], manifest_path: Path, manifest: dict[str, str], level: int
) -> dict[str, Any]:
    listed = [rel for item in packed for rel in item.shard.files]
    if sorted(listed) != sorted(manifest):
        raise RuntimeError("the bundles do not cover the manifest exactly once")
    zstd_version = subprocess.run(
        ["zstd", "--version"], capture_output=True, text=True, check=False
    ).stdout.strip()
    return {
        "schema": SCHEMA,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "compression": "zstd",
        "zstd_level": level,
        "zstd_version": zstd_version,
        "tar_flags": list(TAR_CREATE_FLAGS),
        "bundle_dir": BUNDLE_DIR,
        "manifest_sha256": sha256_file(manifest_path),
        "n_files": len(listed),
        "total_bytes": sum(item.bytes for item in packed),
        "total_raw_bytes": sum(item.shard.raw_bytes for item in packed),
        "shards": [
            {
                "name": item.shard.name,
                "group": item.shard.group,
                "bytes": item.bytes,
                "raw_bytes": item.shard.raw_bytes,
                "sha256": item.sha256,
                "n_files": len(item.shard.files),
                "files": list(item.shard.files),
            }
            for item in packed
        ],
    }


def pack(
    data_root: Path,
    manifest_path: Path,
    out_dir: Path,
    *,
    target_bytes: int = 2 << 30,
    level: int = 1,
    jobs: int = 4,
    threads: int = 4,
    log: Any = None,
) -> dict[str, Any]:
    for tool in ("tar", "zstd"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"'{tool}' is not installed")
    manifest = read_manifest(manifest_path)
    sizes: dict[str, int] = {}
    for rel in manifest:
        path = data_root / rel
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"manifest file is missing or not a regular file: {rel}")
        sizes[rel] = path.stat().st_size
    shards = plan_shards(sizes, target_bytes)
    bundle_dir = out_dir / BUNDLE_DIR
    bundle_dir.mkdir(parents=True, exist_ok=True)

    def one(shard: Shard) -> PackedShard:
        item = pack_shard(data_root, shard, bundle_dir, manifest, level=level, threads=threads)
        if log is not None:
            ratio = shard.raw_bytes / max(1, item.bytes)
            state = "reused" if item.reused else f"{item.seconds:.0f}s"
            log(
                f"{shard.name}: {len(shard.files)} files {shard.raw_bytes / 2**30:.2f} GiB "
                f"-> {item.bytes / 2**30:.2f} GiB (x{ratio:.2f}, {state})"
            )
        return item

    # Largest first, so the long shards do not all end up at the tail of the queue.
    order = sorted(shards, key=lambda s: -s.raw_bytes)
    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        done = {item.shard.name: item for item in pool.map(one, order)}
    packed = [done[shard.name] for shard in shards]
    wanted = {shard.name for shard in shards}
    for stale in sorted(bundle_dir.iterdir()):
        base = stale.name[: -len(".json")] if stale.name.endswith(".json") else stale.name
        if base.endswith(BUNDLE_SUFFIX) and base not in wanted:
            stale.unlink()  # a bundle of an older plan must never be uploaded with this index
    index = build_index(packed, manifest_path, manifest, level)
    index_tmp = out_dir / (INDEX_NAME + f".tmp.{os.getpid()}")
    index_tmp.write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
    os.replace(index_tmp, out_dir / INDEX_NAME)
    return index


def verify_shard(path: Path, entry: dict[str, Any], manifest: dict[str, str]) -> list[str]:
    """Hash the bundle, then every byte of every member, against the index and the manifest."""
    problems: list[str] = []
    if not path.is_file():
        return [f"{entry['name']}: bundle file is missing"]
    if path.stat().st_size != entry["bytes"]:
        problems.append(f"{entry['name']}: size differs from the index")
    if sha256_file(path) != entry["sha256"]:
        return [*problems, f"{entry['name']}: SHA-256 differs from the index"]
    proc = subprocess.Popen(["zstd", "-dc", "-q", str(path)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    seen: list[str] = []
    raw = 0
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1 << 20) as archive:
            for member in archive:
                seen.append(member.name)
                if not member.isreg():
                    problems.append(f"{entry['name']}: member is not a regular file: {member.name}")
                    continue
                source = archive.extractfile(member)
                digest = hashlib.sha256()
                assert source is not None
                while True:
                    block = source.read(_IO_CHUNK)
                    if not block:
                        break
                    digest.update(block)
                    raw += len(block)
                if manifest.get(member.name) != digest.hexdigest():
                    problems.append(
                        f"{entry['name']}: content differs from the manifest: {member.name}"
                    )
    except (tarfile.TarError, OSError) as exc:
        problems.append(f"{entry['name']}: unreadable archive: {exc}")
    finally:
        proc.stdout.close()
        if proc.wait() != 0:
            problems.append(f"{entry['name']}: zstd reported an error")
    if seen != list(entry["files"]):
        problems.append(f"{entry['name']}: members differ from the index")
    if raw != entry["raw_bytes"]:
        problems.append(f"{entry['name']}: raw size differs from the index")
    return problems


def verify(manifest_path: Path, out_dir: Path, *, jobs: int = 4, log: Any = None) -> list[str]:
    manifest = read_manifest(manifest_path)
    index = json.loads((out_dir / INDEX_NAME).read_text(encoding="utf-8"))
    problems: list[str] = []
    if index.get("schema") != SCHEMA:
        problems.append(f"unknown index schema: {index.get('schema')!r}")
    if index.get("manifest_sha256") != sha256_file(manifest_path):
        problems.append("the index was built for a different manifest")
    listed = [rel for entry in index.get("shards", []) for rel in entry["files"]]
    if sorted(listed) != sorted(manifest):
        problems.append("the bundles do not cover the manifest exactly once")
    names = [entry["name"] for entry in index.get("shards", [])]
    if len(set(names)) != len(names):
        problems.append("duplicate bundle names in the index")
    bundle_dir = out_dir / str(index.get("bundle_dir", BUNDLE_DIR))

    def one(entry: dict[str, Any]) -> list[str]:
        found = verify_shard(bundle_dir / entry["name"], entry, manifest)
        if log is not None:
            log(f"{entry['name']}: {'OK' if not found else 'PROBLEMS ' + str(len(found))}")
        return found

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for found in pool.map(one, index.get("shards", [])):
            problems.extend(found)
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--target-gib", type=float, default=2.0)
    p.add_argument("--zstd-level", type=int, default=1)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p = sub.add_parser("verify")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args(argv)

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    if args.command == "pack":
        index = pack(
            args.data_root,
            args.manifest,
            args.out_dir,
            target_bytes=int(args.target_gib * 2**30),
            level=args.zstd_level,
            jobs=args.jobs,
            threads=args.threads,
            log=log,
        )
        log(
            f"packed {index['n_files']} files into {len(index['shards'])} bundles: "
            f"{index['total_raw_bytes'] / 2**30:.2f} GiB -> {index['total_bytes'] / 2**30:.2f} GiB"
        )
        return 0
    problems = verify(args.manifest, args.out_dir, jobs=args.jobs, log=log)
    for line in problems[:50]:
        print("  " + line)
    log(f"verify: {len(problems)} problems")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
