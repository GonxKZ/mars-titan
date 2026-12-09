"""Loading of third-party official code kept outside the repo, pinned by commit and file hash.

Only model files that were read beforehand are imported, each one under a private module name;
nothing of those repositories is installed or executed as a script.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

_LOADED: dict[str, ModuleType] = {}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_pinned_files(root: Path, pinned: Mapping[str, str]) -> None:
    """Fail closed unless every official file is byte-identical to the version that was read."""
    for rel, want in pinned.items():
        path = Path(root) / rel
        if not path.is_file():
            raise FileNotFoundError(
                f"official file not found: {path} (clone the repository with --depth 1 first)"
            )
        got = sha256_of(path)
        if got != want:
            raise RuntimeError(f"{path} changed: sha256 {got} differs from the pinned {want}")


def load_file_as_module(
    private_name: str,
    path: Path,
    *,
    aliases: Mapping[str, ModuleType] | None = None,
    search_locations: list[str] | None = None,
) -> ModuleType:
    """Execute one file as a module named `private_name`.

    `aliases` are module names the file imports (for example a sibling file) that must resolve
    to modules already loaded here; they are visible only while the file executes.
    """
    cached = _LOADED.get(private_name)
    if cached is not None:
        if Path(str(getattr(cached, "__file__", ""))).resolve() != Path(path).resolve():
            raise RuntimeError(f"{private_name} is already loaded from {cached.__file__}")
        return cached
    spec = importlib.util.spec_from_file_location(
        private_name, str(path), submodule_search_locations=search_locations
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    saved = {name: sys.modules.get(name) for name in (aliases or {})}
    sys.modules[private_name] = module
    sys.modules.update(aliases or {})
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(private_name, None)
        raise
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    _LOADED[private_name] = module
    return module
