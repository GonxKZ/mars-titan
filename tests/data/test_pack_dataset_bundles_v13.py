"""Bundles are a transport only: they must reproduce the manifest byte for byte."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "pack_dataset_bundles_v13.py"

pytestmark = pytest.mark.skipif(
    shutil.which("zstd") is None or shutil.which("tar") is None, reason="needs tar and zstd"
)


@pytest.fixture(scope="module")
def mod() -> Any:
    spec = importlib.util.spec_from_file_location("pack_dataset_bundles_v13", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _dataset(root: Path) -> Path:
    files = {
        "grid/CN/session_epochs.npy": b"grid" * 10,
        "blocks/CN/quant40/features.npy": bytes(range(256)) * 40,
        "blocks/CN/quant40/mask.npy": b"\x01" * 3000,
        "blocks/US/quant40/features.npy": b"us-features" * 500,
        "store/CN/modern/manifest.json": b"{}",
        "store/CN/modern/chunk_00000/prices.npy": b"prices" * 700,
        "store/CN/modern/chunk_00000/day_int.npy": b"days" * 50,
        "store/CN/modern/chunk_00001/prices.npy": b"more-prices" * 900,
        "store/CN/century/chunk_00000/prices.npy": b"old" * 100,
    }
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    manifest = root.parent / "MANIFEST.sha256"
    manifest.write_text(
        "".join(
            f"{hashlib.sha256(content).hexdigest()}  {rel}\n"
            for rel, content in sorted(files.items())
        )
    )
    return manifest


def test_plan_is_deterministic_grouped_and_covers_every_file_once(mod: Any) -> None:
    sizes = {
        "grid/CN/a.npy": 10,
        "blocks/CN/quant40/features.npy": 5000,
        "blocks/CN/quant40/mask.npy": 100,
        "blocks/US/quant40/features.npy": 300,
        "store/CN/modern/manifest.json": 2,
        "store/CN/modern/chunk_00000/a.npy": 600,
        "store/CN/modern/chunk_00000/b.npy": 600,
        "store/CN/modern/chunk_00001/a.npy": 600,
        "top.json": 1,
    }
    plan = mod.plan_shards(sizes, 1000)
    assert plan == mod.plan_shards(dict(reversed(list(sizes.items()))), 1000)
    listed = [rel for shard in plan for rel in shard.files]
    assert sorted(listed) == sorted(sizes) and len(set(listed)) == len(listed)
    assert {shard.group for shard in plan} == {
        "_root",
        "grid",
        "blocks/CN/quant40",
        "blocks/US/quant40",
        "store/CN/modern",
    }
    for shard in plan:
        assert {mod.group_of(rel) for rel in shard.files} == {shard.group}
        assert shard.raw_bytes == sum(sizes[rel] for rel in shard.files)
        assert shard.name.endswith(".tar.zst") and "/" not in shard.name
    big = [s for s in plan if "blocks/CN/quant40/features.npy" in s.files]
    assert len(big) == 1 and big[0].files == ("blocks/CN/quant40/features.npy",)  # own shard
    modern = [s for s in plan if s.group == "store/CN/modern"]
    assert [(s.name, s.files) for s in modern] == [
        ("store__CN__modern.000.tar.zst", ("store/CN/modern/chunk_00000/a.npy",)),
        ("store__CN__modern.001.tar.zst", ("store/CN/modern/chunk_00000/b.npy",)),
        (
            "store__CN__modern.002.tar.zst",
            ("store/CN/modern/chunk_00001/a.npy", "store/CN/modern/manifest.json"),
        ),
    ]
    with pytest.raises(ValueError, match="positive"):
        mod.plan_shards(sizes, 0)


def test_pack_then_verify_round_trip_is_byte_exact(mod: Any, tmp_path: Path) -> None:
    root = tmp_path / "dataset_v13_launch"
    manifest = _dataset(root)
    out = tmp_path / "out"
    index = mod.pack(root, manifest, out, target_bytes=4000, jobs=2, threads=1)
    assert index["schema"] == "v13_data_bundles/1"
    assert index["n_files"] == 9 and len(index["shards"]) >= 5
    assert index["manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    on_disk = sorted(p.name for p in (out / "bundles").glob("*.tar.zst"))
    assert on_disk == sorted(entry["name"] for entry in index["shards"])
    for entry in index["shards"]:
        blob = (out / "bundles" / entry["name"]).read_bytes()
        assert len(blob) == entry["bytes"]
        assert hashlib.sha256(blob).hexdigest() == entry["sha256"]
    assert json.loads((out / "BUNDLES.json").read_text()) == index
    assert mod.verify(manifest, out, jobs=2) == []
    # A second run reuses every bundle and gives the same index (apart from the timestamp).
    logs: list[str] = []
    again = mod.pack(root, manifest, out, target_bytes=4000, jobs=2, threads=1, log=logs.append)
    assert all("reused" in line for line in logs) and len(logs) == len(index["shards"])
    assert {k: v for k, v in again.items() if k != "created_utc"} == {
        k: v for k, v in index.items() if k != "created_utc"
    }


def test_verify_catches_a_flipped_byte_a_changed_source_and_a_foreign_manifest(
    mod: Any, tmp_path: Path
) -> None:
    root = tmp_path / "dataset_v13_launch"
    manifest = _dataset(root)
    out = tmp_path / "out"
    index = mod.pack(root, manifest, out, target_bytes=4000, jobs=1, threads=1)
    victim = out / "bundles" / index["shards"][0]["name"]
    blob = bytearray(victim.read_bytes())
    blob[len(blob) // 2] ^= 0xFF
    victim.write_bytes(bytes(blob))
    problems = mod.verify(manifest, out, jobs=1)
    assert any("SHA-256 differs from the index" in line for line in problems)
    # A data file that changed after the manifest was written is caught by the member hashes.
    out2 = tmp_path / "out2"
    (root / "blocks/CN/quant40/mask.npy").write_bytes(b"\x00" * 3000)
    mod.pack(root, manifest, out2, target_bytes=4000, jobs=1, threads=1)
    problems = mod.verify(manifest, out2, jobs=1)
    assert any(
        "content differs from the manifest: blocks/CN/quant40/mask.npy" in line for line in problems
    )
    other = tmp_path / "OTHER.sha256"
    other.write_text(manifest.read_text().replace("grid/CN/session_epochs.npy", "grid/CN/x.npy"))
    problems = mod.verify(other, out2, jobs=1)
    assert any("different manifest" in line for line in problems)
    assert any("exactly once" in line for line in problems)


def test_pack_refuses_unsafe_manifests_and_missing_files(mod: Any, tmp_path: Path) -> None:
    root = tmp_path / "dataset_v13_launch"
    manifest = _dataset(root)
    good = manifest.read_text()
    for bad in (
        "0" * 64 + "  ../escape.npy\n",
        "0" * 64 + "  /abs.npy\n",
        "0" * 64 + "  store/holdout_2024/x.npy\n",
        "short  a.npy\n",
    ):
        manifest.write_text(good + bad)
        with pytest.raises(ValueError):
            mod.pack(root, manifest, tmp_path / "o", target_bytes=4000)
    manifest.write_text(good + good.splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="twice"):
        mod.pack(root, manifest, tmp_path / "o", target_bytes=4000)
    manifest.write_text(good + "0" * 64 + "  store/CN/modern/chunk_00009/none.npy\n")
    with pytest.raises(FileNotFoundError):
        mod.pack(root, manifest, tmp_path / "o", target_bytes=4000)


def test_a_stale_bundle_of_an_older_plan_is_removed(mod: Any, tmp_path: Path) -> None:
    root = tmp_path / "dataset_v13_launch"
    manifest = _dataset(root)
    out = tmp_path / "out"
    first = mod.pack(root, manifest, out, target_bytes=2000, jobs=1, threads=1)
    second = mod.pack(root, manifest, out, target_bytes=10**9, jobs=1, threads=1)
    assert len(second["shards"]) < len(first["shards"])
    on_disk = sorted(p.name for p in (out / "bundles").iterdir())
    wanted = sorted(
        name for entry in second["shards"] for name in (entry["name"], entry["name"] + ".json")
    )
    assert on_disk == wanted
    assert mod.verify(manifest, out, jobs=1) == []
