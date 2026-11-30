"""Descarga FinMultiTime (texto, tablas y series; sin imágenes) con manifiesto SHA-256.

Fuente primaria: https://huggingface.co/datasets/Wenyan0110/
Multimodal-Dataset-Image_Text_Table_TimeSeries-for-Financial-Time-Series-Forecasting
(artículo arXiv:2506.05019, licencia MIT según la ficha del repositorio).

El script fija la revisión del repositorio, pide a la API pública el tamaño y el SHA-256 que
publica HuggingFace para cada fichero y verifica cada descarga contra ellos. No necesita cuenta.

Los ficheros crudos contienen 2024-2025: este script solo los descarga, no los abre. Todo
derivado debe filtrar < 2024-01-01 al leer (véase audit_external_v13_finmultitime.py).

Uso:
    python scripts/fetch_external_v13_finmultitime.py [--root DIR] [--include-images] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fetch_external_v13_common import (  # noqa: E402
    DEFAULT_EXTERNAL_ROOT,
    download_resumable,
    free_bytes,
    git_blob_sha1,
    http_get_bytes,
    sha256sums_text,
    utc_now_iso,
    write_json_atomic,
    write_text_atomic,
)

REPO_ID = (
    "Wenyan0110/Multimodal-Dataset-Image_Text_Table_TimeSeries"
    "-for-Financial-Time-Series-Forecasting"
)
REVISION = "72d4e97b9acb92651949b8efb22c55676ff633ff"
LICENSE = "MIT (campo license de la ficha del repositorio)"
PAPER = "https://arxiv.org/abs/2506.05019"
DEFAULT_DIRECTORIES = ("text", "table", "time_series")
IMAGE_ARCHIVES = ("image/HS300_image.zip",)
FREE_MARGIN_BYTES = 30 * 1024**3


def tree_url(directory: str) -> str:
    quoted = urllib.parse.quote(directory, safe="/")
    suffix = f"/{quoted}" if directory else ""
    return f"https://huggingface.co/api/datasets/{REPO_ID}/tree/{REVISION}{suffix}?limit=1000"


def resolve_url(path: str) -> str:
    quoted = urllib.parse.quote(path, safe="/")
    return f"https://huggingface.co/datasets/{REPO_ID}/resolve/{REVISION}/{quoted}"


def list_directory(directory: str) -> list[dict[str, Any]]:
    payload = json.loads(http_get_bytes(tree_url(directory)))
    if not isinstance(payload, list):
        raise RuntimeError(f"respuesta inesperada al listar {directory!r}: {payload!r}")
    return payload


def plan_files(include_images: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Devuelve (ficheros a descargar, ficheros conocidos que se dejan fuera)."""
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for entry in list_directory(""):
        if entry["type"] == "file":
            selected.append(entry)
    for directory in DEFAULT_DIRECTORIES:
        selected.extend(entry for entry in list_directory(directory) if entry["type"] == "file")
    for entry in list_directory("image"):
        if entry["type"] != "file":
            skipped.append({"path": entry["path"], "reason": "carpeta de imágenes PNG sueltas"})
        elif include_images or not entry["path"].endswith(".zip"):
            selected.append(entry)
        else:
            skipped.append(
                {"path": entry["path"], "size": entry["size"], "reason": "imágenes no pedidas"}
            )
    return selected, skipped


def fetch_one(entry: dict[str, Any], raw_root: Path) -> dict[str, Any]:
    path = entry["path"]
    destination = raw_root / path
    lfs = entry.get("lfs")
    expected_sha256 = lfs["oid"] if lfs else None
    result = download_resumable(
        resolve_url(path),
        destination,
        expected_size=int(entry["size"]),
        expected_sha256=expected_sha256,
    )
    record = {
        "path": path,
        "bytes": result["bytes"],
        "sha256": result["sha256"],
        "status": result["status"],
        "url": resolve_url(path),
    }
    if lfs:
        record["upstream_sha256"] = expected_sha256
        record["verified_against"] = "huggingface_lfs_sha256"
    else:
        blob = git_blob_sha1(destination.read_bytes())
        if blob != entry["oid"]:
            raise OSError(f"el contenido de {path} no coincide con el objeto git publicado")
        record["upstream_git_blob_sha1"] = entry["oid"]
        record["verified_against"] = "git_blob_sha1"
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_EXTERNAL_ROOT / "finmultitime")
    parser.add_argument("--include-images", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)

    raw_root = arguments.root / "raw"
    selected, skipped = plan_files(arguments.include_images)
    planned = sum(int(entry["size"]) for entry in selected)
    print(f"ficheros a descargar: {len(selected)}; bytes: {planned}", flush=True)
    for entry in selected:
        print(f"  {entry['size']:>12d}  {entry['path']}", flush=True)
    if arguments.dry_run:
        return 0
    available = free_bytes(raw_root)
    if available < planned + FREE_MARGIN_BYTES:
        print(f"espacio insuficiente: {available} bytes libres", file=sys.stderr)
        return 2

    records = []
    for entry in selected:
        record = fetch_one(entry, raw_root)
        print(f"{record['status']:>16s}  {record['sha256']}  {record['path']}", flush=True)
        records.append(record)
    manifest = {
        "source": "FinMultiTime",
        "repository": f"https://huggingface.co/datasets/{REPO_ID}",
        "revision": REVISION,
        "license": LICENSE,
        "paper": PAPER,
        "fetched_utc": utc_now_iso(),
        "seal_note": "crudos con 2024-2025: no abrir sin filtrar < 2024-01-01 al leer",
        "files": records,
        "not_downloaded": skipped,
        "total_bytes": sum(record["bytes"] for record in records),
    }
    write_json_atomic(raw_root / "MANIFEST.json", manifest)
    write_text_atomic(
        raw_root / "SHA256SUMS",
        sha256sums_text((record["sha256"], record["path"]) for record in records),
    )
    print(f"manifiesto: {raw_root / 'MANIFEST.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
