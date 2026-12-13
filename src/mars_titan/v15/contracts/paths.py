"""Portable state-root & sealed-corpus path resolution (zero hardcoded usernames, zero fabrication)."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "resolve_sealed_dataset_root",
    "resolve_state_root",
    "resolve_sublayer_root",
]

_REPO_ROOT = Path(__file__).resolve().parents[4]


def resolve_state_root() -> Path:
    """Resolve MARS-TITAN state root via env var or current user's XDG state directory."""
    env = os.environ.get("MARS_TITAN_STATE_DIR", "").strip()
    if env:
        return Path(env)
    return Path.home() / ".local" / "state" / "mars-titan"


def resolve_sealed_dataset_root() -> Path:
    """Resolve `dataset_v15_purified_sealed` via env, repo `data/` symlink, or user state dir."""
    env = os.environ.get("MARS_TITAN_SEALED_ROOT", "").strip()
    if env:
        return Path(env)
    repo_link = _REPO_ROOT / "data" / "dataset_v15_purified_sealed"
    if repo_link.exists():
        return repo_link.resolve()
    return resolve_state_root() / "dataset_v15_purified_sealed"


def resolve_sublayer_root(sublayer: str) -> Path:
    """Resolve a corpus sublayer (e.g. `v15_clean_data_layer`, `v15_high_density_sources`).

    Prefers `<sealed_root>/<sublayer>` when present on disk, else `<state_root>/<sublayer>`.
    NEVER creates directories or fabricates uncloned DGX stores.
    """
    sealed_cand = resolve_sealed_dataset_root() / sublayer
    if sealed_cand.exists():
        return sealed_cand
    return resolve_state_root() / sublayer
