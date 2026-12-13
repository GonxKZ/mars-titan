"""Manifest-backed fail-closed Mode A allowlist + symlink/token defense-in-depth (DATA-01).

Primary gate: only files explicitly authorized with ``data_mode == "MODE_A_PRE2024"`` in verified
Mode A manifests (or an explicit pre-2024 allowlist) may be opened under Mode A. Any unlisted,
renamed, mixed-directory, raw-harvest, or Mode B object is rejected BEFORE opening.

Defense-in-depth: both raw and symlink-resolved paths are also checked against
``SEALED_MODE_B_PATH_TOKENS`` (never banning the word ``"sealed"`` so legitimate Mode A files
under ``dataset_v15_purified_sealed/`` remain authorized).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from mars_titan.v15.contracts.paths import resolve_sealed_dataset_root
from mars_titan.v15.contracts.types import SealViolationError

__all__ = [
    "DEFAULT_MODE_A_MANIFEST_RELPATHS",
    "MIXED_OR_UNSPLIT_DIR_RELPATHS",
    "SEALED_MODE_B_PATH_TOKENS",
    "ModeAAllowlist",
    "assert_mode_a_path_tokens_safe",
]

SEALED_MODE_B_PATH_TOKENS: tuple[str, ...] = (
    "holdout_2024",
    "modeb",
    "mode_b",
    "2024plus",
    "2024_plus",
    "raw_harvest",
)

# Directories that contain mixed Mode A/Mode B files or unsplit raw harvests and MUST NEVER be
# opened as directory roots (only individual allowlisted Mode A files inside `repairs` are valid).
MIXED_OR_UNSPLIT_DIR_RELPATHS: frozenset[str] = frozenset(
    {
        "wave2_overlays/repairs",
        "wave2_overlays/raw_harvest",
        "holdout_2024_purified",
        "v15_clean_data_layer/modeB_2024plus",
        "encyclopedia_overlays/modeB_2024plus",
        "v15_high_density_sources/modeB_2024plus",
        "wave2_overlays/modeB_2024plus",
    }
)

DEFAULT_MODE_A_MANIFEST_RELPATHS: tuple[str, ...] = (
    "manifests/manifest_modeA_pre2024_sha256.json",
    "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json",
    "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json",
    "wave2_overlays/manifests/V15_DATASET_1_CENTURY_1926_HOY_wave2_manifest_sha256.json",
    "wave2_overlays/manifests/V15_DATASET_2_MODERN_2000_HOY_wave2_manifest_sha256.json",
)


def _reject_nonfinite_json_constant(token: str) -> None:
    raise SealViolationError(
        f"Non-finite JSON constant {token!r} forbidden in Mode A manifest"
    )


def _norm_rel(rel: str, *, strict_validate: bool = False) -> str:
    s = str(rel).replace("\\", "/")
    if strict_validate:
        if not s or s.startswith("/") or (len(s) >= 2 and s[1] == ":"):
            raise SealViolationError(f"Unsafe absolute/empty rel_path: {rel!r}")
        parts = [p for p in s.split("/") if p != ""]
        if any(p == ".." for p in parts):
            raise SealViolationError(f"Path traversal ('..') forbidden in rel_path: {rel!r}")
    while s.startswith("./"):
        s = s[2:]
    return s.rstrip("/")


def _path_candidates(path: Path | str) -> tuple[str, ...]:
    p = Path(path)
    raw = str(p)
    try:
        resolved = str(p.resolve(strict=False))
    except OSError:
        resolved = raw
    return (raw,) if resolved == raw else (raw, resolved)


def assert_mode_a_path_tokens_safe(path: Path | str) -> Path:
    """Defense-in-depth: fail closed if raw or symlink-resolved path hits any Mode B token."""
    p = Path(path)
    for cand in _path_candidates(p):
        low = cand.lower().replace("\\", "/")
        for tok in SEALED_MODE_B_PATH_TOKENS:
            if tok in low:
                raise SealViolationError(
                    f"MODE_B_PATH_VIOLATION: refusing sealed/unsplit path "
                    f"(token {tok!r} in {cand!r}): {p}"
                )
    return p


@dataclass(frozen=True)
class ModeAAllowlist:
    """Fail-closed Mode A file allowlist anchored to a sealed corpus root."""

    sealed_root: Path
    allowed_relpaths: frozenset[str]
    sha256_by_relpath: dict[str, str]
    quarantined_relpaths: frozenset[str] = frozenset()
    low_coverage_relpaths: frozenset[str] = frozenset()
    exclude_low_coverage_by_default: bool = False

    @classmethod
    def from_manifests(
        cls,
        sealed_root: Path | str | None = None,
        manifest_relpaths: Iterable[str] = DEFAULT_MODE_A_MANIFEST_RELPATHS,
        *,
        exclude_low_coverage: bool = False,
    ) -> ModeAAllowlist:
        """Build allowlist strictly from ``MODE_A_PRE2024`` manifest entries (zero Mode B reads)."""
        root = Path(sealed_root) if sealed_root is not None else resolve_sealed_dataset_root()
        root_res = root.resolve(strict=False)
        allowed: set[str] = set()
        sha_map: dict[str, str] = {}
        quarantined: set[str] = set()
        low_coverage: set[str] = set()
        loaded_any = False

        for m_rel in manifest_relpaths:
            m_path = root_res / m_rel
            if not m_path.is_file():
                continue
            loaded_any = True
            try:
                doc = json.loads(
                    m_path.read_text(encoding="utf-8"),
                    parse_constant=_reject_nonfinite_json_constant,
                )
            except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
                raise SealViolationError(
                    f"Malformed JSON or unreadable Mode A manifest {m_rel}: {exc}"
                ) from exc
            if not isinstance(doc, dict):
                raise SealViolationError(
                    f"Expected JSON object in Mode A manifest {m_rel}, got {type(doc).__name__}"
                )
            doc_mode = str(doc.get("data_mode", "")).strip().upper()
            entries = doc.get("entries")
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                entry_mode = str(entry.get("data_mode", doc_mode)).strip().upper()
                if entry_mode != "MODE_A_PRE2024":
                    continue
                rel = _norm_rel(str(entry.get("rel_path", "")), strict_validate=True)
                if not rel:
                    raise SealViolationError(f"Empty rel_path in Mode A manifest {m_rel}: {rel!r}")
                # Defense-in-depth: even a tampered manifest cannot admit Mode B tokens
                low_rel = rel.lower()
                if any(tok in low_rel for tok in SEALED_MODE_B_PATH_TOKENS):
                    raise SealViolationError(
                        f"Tampered Mode A manifest {m_rel} lists sealed path: {rel!r}"
                    )
                allowed.add(rel)
                sha_v = entry.get("sha256")
                if isinstance(sha_v, str) and len(sha_v) == 64:
                    prev_sha = sha_map.get(rel)
                    if prev_sha is not None and prev_sha != sha_v:
                        raise SealViolationError(
                            f"Manifest SHA-256 conflict for {rel!r}: {prev_sha} != {sha_v}"
                        )
                    sha_map[rel] = sha_v
                tags = entry.get("tags") or ()
                if any("QUARANTINE" in str(t).upper() for t in tags):
                    quarantined.add(rel)
                if any("LOW_COVERAGE" in str(t).upper() for t in tags):
                    low_coverage.add(rel)

        if not loaded_any or not allowed:
            raise SealViolationError(
                f"ModeAAllowlist failed closed: no valid Mode A manifests found under {root_res}"
            )
        return cls(
            sealed_root=root_res,
            allowed_relpaths=frozenset(allowed),
            sha256_by_relpath=sha_map,
            quarantined_relpaths=frozenset(quarantined),
            low_coverage_relpaths=frozenset(low_coverage),
            exclude_low_coverage_by_default=bool(exclude_low_coverage),
        )

    @classmethod
    def from_explicit_relpaths(
        cls,
        sealed_root: Path | str,
        relpaths: Iterable[str],
        *,
        sha256_by_relpath: dict[str, str] | None = None,
        quarantined_relpaths: Iterable[str] = (),
        low_coverage_relpaths: Iterable[str] = (),
        exclude_low_coverage: bool = False,
    ) -> ModeAAllowlist:
        """Construct an explicit Mode A allowlist (e.g., for isolated unit/property tests)."""
        root_res = Path(sealed_root).resolve(strict=False)
        cleaned: set[str] = set()
        for raw_rel in relpaths:
            rel = _norm_rel(str(raw_rel), strict_validate=True)
            low_rel = rel.lower()
            if not rel or any(t in low_rel for t in SEALED_MODE_B_PATH_TOKENS):
                raise SealViolationError(f"Cannot allowlist forbidden/unsafe path: {raw_rel!r}")
            cleaned.add(rel)
        return cls(
            sealed_root=root_res,
            allowed_relpaths=frozenset(cleaned),
            sha256_by_relpath=dict(sha256_by_relpath or {}),
            quarantined_relpaths=frozenset(_norm_rel(r) for r in quarantined_relpaths),
            low_coverage_relpaths=frozenset(_norm_rel(r) for r in low_coverage_relpaths),
            exclude_low_coverage_by_default=bool(exclude_low_coverage),
        )

    def effective_allowed_relpaths(
        self,
        *,
        allow_quarantined: bool = False,
        exclude_low_coverage: bool | None = None,
    ) -> frozenset[str]:
        """Return authorized Mode A relative paths after quarantine & low-coverage filters."""
        out = self.allowed_relpaths
        if not allow_quarantined:
            out = out - self.quarantined_relpaths
        eff_excl_lc = (
            self.exclude_low_coverage_by_default
            if exclude_low_coverage is None
            else bool(exclude_low_coverage)
        )
        if eff_excl_lc:
            out = out - self.low_coverage_relpaths
        return out

    def assert_authorized(
        self,
        path: Path | str,
        *,
        allow_quarantined: bool = False,
        exclude_low_coverage: bool | None = None,
        verify_sha256: bool = False,
    ) -> Path:
        """Fail closed unless ``path`` is an allowlisted Mode A file under ``sealed_root``."""
        assert_mode_a_path_tokens_safe(path)
        p_raw = Path(path)
        p_res = p_raw.resolve(strict=False)
        try:
            rel_posix = _norm_rel(p_res.relative_to(self.sealed_root).as_posix())
        except ValueError as exc:
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: path {p_res} escapes authorized root "
                f"{self.sealed_root}"
            ) from exc

        # Reject mixed/unsplit directories before opening
        if rel_posix in MIXED_OR_UNSPLIT_DIR_RELPATHS or any(
            rel_posix.startswith(f"{d}/")
            for d in MIXED_OR_UNSPLIT_DIR_RELPATHS
            if d != "wave2_overlays/repairs"
        ):
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: refusing mixed/unsplit directory {rel_posix!r}"
            )

        if p_res.is_dir():
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: directory-level access refused ({rel_posix!r}); "
                "authorize individual allowlisted Mode A files only"
            )

        if rel_posix not in self.allowed_relpaths:
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: unlisted/unauthorized file {rel_posix!r} "
                f"(not in verified MODE_A_PRE2024 allowlist of {len(self.allowed_relpaths)} files)"
            )

        if (not allow_quarantined) and (rel_posix in self.quarantined_relpaths):
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: quarantined Mode A artifact refused: {rel_posix!r}"
            )

        eff_excl_lc = (
            self.exclude_low_coverage_by_default
            if exclude_low_coverage is None
            else bool(exclude_low_coverage)
        )
        if eff_excl_lc and (rel_posix in self.low_coverage_relpaths):
            raise SealViolationError(
                f"MODE_A_ALLOWLIST_VIOLATION: low-coverage Mode A artifact refused: {rel_posix!r}"
            )

        if verify_sha256:
            expected = self.sha256_by_relpath.get(rel_posix)
            if not expected:
                raise SealViolationError(
                    f"MODE_A_ALLOWLIST_VIOLATION: missing SHA-256 digest for {rel_posix!r}"
                )
            if not p_res.is_file():
                raise SealViolationError(f"MODE_A_ALLOWLIST_VIOLATION: missing file {p_res}")
            h = hashlib.sha256()
            with p_res.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            actual = h.hexdigest()
            if actual != expected:
                raise SealViolationError(
                    f"MODE_A_SHA256_MISMATCH for {rel_posix!r}: expected {expected}, got {actual}"
                )

        return p_res
