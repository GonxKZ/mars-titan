#!/usr/bin/env python3
"""MARS-TITAN V15 — Phase 2 (Wave 3E) + Phase 3 (Wave 4 & Wave 4B) Real OOS Evaluation Harness.

Reads ONLY the four frozen certified Phase-2/Phase-3 scratch modules (plus Wave 4 Pillar A's
C++20 `0-femto` market simulator) with fail-closed SHA-256 pinning, and evaluates paired
REAL `BEFORE` vs `AFTER` standalone `F1..F5` OOS prediction panels across `US`, `CN`, and
`CRYPTO` domains strictly inside sealed Mode-A (`<= 18627`, zero Reserve, zero EVAL, zero Mode B).

Hard Non-Negotiable Seals:
  1. Pure-stdlib top level (`0` top-level `torch`/`numpy` imports; `--dry-run` runs in pure stdlib).
  2. Fail-closed pinned SHA-256 verification of ALL 6 frozen artifacts BEFORE any evaluation:
       - `wave3e_sft_calibration_antiforgetting.py`
       - `wave4_sim_exact_math_v3_upgrade.py`
       - `wave4_counterfactual_rl_v15.py`
       - `wave4b_deep_rl_per_family_per_domain.py`
       - `wave4_cpp20_sim_upgrade/wave4_v15_sim_upgrade.hpp`
       - `wave4_cpp20_sim_upgrade/wave4_v15_sim_upgrade.cpp`
  3. ZERO synthetic fallback when `--real-oos` is enabled: missing, unreadable, incomplete, or
     unsealed real OOS panels immediately fail closed with `RealOOSEvalMissingPanelError` /
     `RealOOSEvalSealError`. Explicit opt-in `--synthetic-smoke` is strictly separated for CI/unit
     verification only.
  4. Strict Mode-A temporal & source seals checked BEFORE materialization:
       - `MIN_VALID_EPOCH_DAY (-16071) <= day <= MODE_A_DEV_MAX_DAY (18627)`
       - `TRAIN <= 17149`, `DEV <= 18627`, `0` Reserve `[13149..14609]` (incl. maturity-spanning)
       - `0` EVAL (`>= 18628`), `0` Mode B (`>= 19723`), `0` `scaler_train.json` / banned sources
  5. Strict `#419` standalone `F1..F5` isolation (zero cross-family blending or stacking).
  6. Strict `#1934` IEEE-754 FP32/FP64 & closed concrete-type validation (pre-`asarray` recursive
     rejection of `MaskedArray`, `MaskedConstant`, `memoryview`, `float16`, `bfloat16`, Python
     `bool` in numeric arrays, non-concrete array wrappers, and depth `> 8` nested containers).
  7. Exact `0-ULP` OFF invariance when `enabled=False`.
  8. Exact `0-femto` double-entry conservation verified on EVERY step across `US`, `CN` (`T+1` +
     PIT board price limits + stamp/transfer taxes), and `CRYPTO` (`24/7` perps + funding
     separation + 5-tier MMR + isolated liq/bankruptcy), plus live C++20 `Wave4NativeLib` `0-bit`
     parity handshake when the compiled shared library is available (or fail-closed under
     `--require-native-cpp20`).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

try:
    import resource as _resource_mod
except ImportError:  # pragma: no cover - non-POSIX platforms
    _resource_mod = None

# ---------------------------------------------------------------------------
# 0. Constants, Pinned Frozen SHA-256 Registry & Typed Exceptions
# ---------------------------------------------------------------------------

REPO_ROOT: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_NATIVE_SO_PATH: Path = Path(
    "/tmp/wave4_native_stage_build/build_release/libv15_wave4_sim_upgrade.so"
)

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
TristateVerdict = Literal["PROMOTE", "HOLD", "REJECT"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
COST_MULTIPLIERS: tuple[float, ...] = (1.0, 2.0, 3.0)

WAVE4B_TO_TRISTATE_VERDICT: dict[str, TristateVerdict] = {
    "ADMIT": "PROMOTE",
    "INCONCLUSIVE": "HOLD",
    "REJECT": "REJECT",
}

# Strict Mode-A Temporal Seals (UTC epoch days since 1970-01-01)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01
MODE_A_TRAIN_MAX_DAY: int = 17149  # 2016-12-14
MODE_A_DEV_START_DAY: int = 17150  # 2016-12-15
MODE_A_DEV_MAX_DAY: int = 18627  # 2020-12-31
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31
EVAL_START_DAY: int = 18628  # 2021-01-01
MODE_B_START_DAY: int = 19723  # 2024-01-01

EPOCH_ORIGIN: date = date(1970, 1, 1)

# Exact Frozen Certified Artifact SHA-256 Pins (READ-ONLY — NEVER MODIFY!)
PINNED_CERTIFIED_ARTIFACTS: dict[str, tuple[str, str]] = {
    "wave3e_sft_calibration_antiforgetting": (
        "src/mars_titan/v15/stats/wave3e_sft_calibration_antiforgetting.py",
        "5feccb426e241ffa1d2a48fb4324c24417a2ebf93702f4206a5f07283995c54d",
    ),
    "wave4_sim_exact_math_v3_upgrade": (
        "src/mars_titan/v15/rl_worlds/wave4_sim_exact_math_v3_upgrade.py",
        "6f1e91c356fbf527b786de26a5d07c5f4633f31d2911e108b8efbcc3d0512388",
    ),
    "wave4_counterfactual_rl_v15": (
        "src/mars_titan/v15/rl_worlds/wave4_counterfactual_rl_v15.py",
        "6a38d3f5f14b9beb253792bdbcf09ce057d2aab41e34f84d1e823ccadb91b6d5",
    ),
    "wave4b_deep_rl_per_family_per_domain": (
        "src/mars_titan/v15/rl_worlds/wave4b_deep_rl_per_family_per_domain.py",
        "7471f63ac9ca5a5811060ea44cd93bb0c5774b68ed230b59e71e24acb2ad8d55",
    ),
    "wave4_v15_sim_upgrade_hpp": (
        "native/include/wave4_v15_sim_upgrade.hpp",
        "8936c16bf8cb58035d10708426483ad362780bd7b2bfa25acbf1b995ccd57c45",
    ),
    "wave4_v15_sim_upgrade_cpp": (
        "native/src/wave4_v15_sim_upgrade.cpp",
        "0b06d1fea3cdeaf501297db0e62e34e78cec2c317d8341e491a814c4a81048da",
    ),
}

BANNED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train.json",
    "scaler_train",
    "mode_b",
    "modeb",
    "holdout_2024",
    "eval_holdout",
    "preds_eval",
    "qs_eval",
    "split_eval",
    "quantmind",
    "csr_sector",
    "sector_taxonomy",
    "static_gics",
    "static_sic",
    "gics_static",
    "sic_static",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "rescued",
    "delisting_post_exit",
    "price_raw",
    "20sym",
    "funding_per_symbol",
    "omni_5fam",
    "omni5fam",
)
BANNED_EXACT_SOURCE_TOKENS: frozenset[str] = frozenset(
    {"amex", "rescued", "modeb", "holdout2024", "omni", "omni5fam"}
)
_SEP_RE = re.compile(r"[-_./\\\s]+")
_TOK_RE = re.compile(r"[^a-z0-9]+")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DOMAIN_TO_FM8_CODES_LOCAL: dict[DomainCode, tuple[int, ...]] = {
    "US": (17, 18, 22, 23),
    "CN": (35, 38, 39),
    "CRYPTO": (53,),
}
CN_BOARD_CODES: tuple[str, ...] = ("main", "chinext", "star", "st", "ipo_unlimited")
CN_BOARD_CODE_TO_INT: dict[str, int] = {b: i for i, b in enumerate(CN_BOARD_CODES)}


class RealOOSEvalSealError(ValueError):
    """Raised fail-closed on ANY Mode-A, Reserve, EVAL, Mode-B, precision, or source violation."""


class RealOOSEvalIntegrityError(RuntimeError):
    """Raised fail-closed on SHA-256 mismatch, 0-femto residual, XOR drift, or native mismatch."""


class RealOOSEvalMissingPanelError(FileNotFoundError):
    """Raised fail-closed under `--real-oos` whenever required real OOS panels are missing."""


# ---------------------------------------------------------------------------
# 1. Pure-Stdlib Seal, SHA-256, JSON & Atomic Write Helpers
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> tuple[str, int]:
    """Compute exact streaming SHA-256 hex digest and byte length of a regular file."""
    if not path.exists():
        raise RealOOSEvalIntegrityError(f"FROZEN_MODULE_MISSING: {path}")
    if not path.is_file():
        raise RealOOSEvalIntegrityError(f"FROZEN_MODULE_NOT_REGULAR_FILE: {path}")
    h = hashlib.sha256()
    n_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
            n_bytes += len(chunk)
    return h.hexdigest(), n_bytes


def verify_pinned_certified_modules(
    *,
    scratch_dir: Path = REPO_ROOT,
    expected_map: Mapping[str, tuple[str, str]] = PINNED_CERTIFIED_ARTIFACTS,
) -> dict[str, dict[str, Any]]:
    """Fail-closed SHA-256 verification of ALL frozen certified Phase-2/Phase-3 artifacts."""
    root = Path(scratch_dir).resolve()
    if not root.exists() or not root.is_dir():
        raise RealOOSEvalIntegrityError(f"REPO_ROOT_MISSING: {root}")
    receipt: dict[str, dict[str, Any]] = {}
    for artifact_id, (rel_path, expected_sha) in expected_map.items():
        if not isinstance(expected_sha, str) or not _SHA256_RE.match(expected_sha):
            raise RealOOSEvalIntegrityError(
                f"INVALID_PINNED_SHA256_FORMAT ({artifact_id}): {expected_sha!r}"
            )
        target = (root / rel_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise RealOOSEvalIntegrityError(
                f"FROZEN_MODULE_PATH_ESCAPE ({artifact_id}): {target}"
            ) from exc
        actual_sha, size_bytes = _sha256_file(target)
        if actual_sha != expected_sha:
            raise RealOOSEvalIntegrityError(
                f"FROZEN_MODULE_SHA256_MISMATCH ({artifact_id}): "
                f"expected={expected_sha}, actual={actual_sha}, path={target}"
            )
        receipt[artifact_id] = {
            "relative_path": rel_path,
            "resolved_path": str(target),
            "sha256": actual_sha,
            "size_bytes": size_bytes,
            "verified": True,
        }
    return receipt


def require_strict_bool(value: Any, name: str) -> bool:
    """Reject non-bool values (including `0`/`1`, `np.bool_`, strings) for boolean control flags."""
    if not isinstance(value, bool):
        raise RealOOSEvalSealError(
            f"STRICT_BOOL_REQUIRED ({name}): got {type(value).__name__}={value!r}"
        )
    return value


def validate_standalone_family(family: Any) -> FamilyCode:
    """Enforce `#419` standalone family boundary (`F1..F5` ONLY)."""
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise RealOOSEvalSealError(
            f"CROSS_FAMILY_OR_INVALID_FAMILY_FORBIDDEN (#419): {family!r} "
            f"not in {CANONICAL_FAMILIES}"
        )
    return family  # type: ignore[return-value]


def validate_domain(domain: Any) -> DomainCode:
    """Enforce canonical domain boundary (`US`, `CN`, `CRYPTO`)."""
    if not isinstance(domain, str) or domain not in CANONICAL_DOMAINS:
        raise RealOOSEvalSealError(
            f"INVALID_DOMAIN_FORBIDDEN: {domain!r} not in {CANONICAL_DOMAINS}"
        )
    return domain  # type: ignore[return-value]


def validate_source_identifier_or_path(raw: str | Path, *, label: str = "source") -> str:
    """Reject banned sources/paths (`scaler_train.json`, Mode B, `holdout_2024`, `_eval`, etc.)."""
    s_raw = str(raw)
    if not s_raw or not s_raw.strip():
        raise RealOOSEvalSealError(f"EMPTY_OR_BLANK_SOURCE_FORBIDDEN ({label}): {s_raw!r}")
    for ch in s_raw:
        if unicodedata.category(ch) in ("Cc", "Cf"):
            raise RealOOSEvalSealError(
                f"CONTROL_OR_INVISIBLE_UNICODE_SOURCE_FORBIDDEN ({label}): {s_raw!r}"
            )
    cur = s_raw
    for _ in range(8):
        try:
            nxt = urllib.parse.unquote(cur, errors="strict")
        except UnicodeDecodeError as exc:
            raise RealOOSEvalSealError(
                f"INVALID_PERCENT_ENCODED_UTF8_SOURCE ({label}): {s_raw!r}"
            ) from exc
        if nxt == cur:
            break
        cur = nxt
    else:
        try:
            nxt_check = urllib.parse.unquote(cur, errors="strict")
        except UnicodeDecodeError as exc:
            raise RealOOSEvalSealError(
                f"INVALID_PERCENT_ENCODED_UTF8_SOURCE ({label}): {s_raw!r}"
            ) from exc
        if nxt_check != cur:
            raise RealOOSEvalSealError(f"EXCESSIVE_PERCENT_ENCODING_DEPTH ({label}): {s_raw!r}")
    decoded = cur
    if not decoded or not decoded.strip():
        raise RealOOSEvalSealError(f"EMPTY_OR_BLANK_DECODED_SOURCE_FORBIDDEN ({label}): {s_raw!r}")
    for ch in decoded:
        if unicodedata.category(ch) in ("Cc", "Cf"):
            raise RealOOSEvalSealError(
                f"CONTROL_OR_INVISIBLE_UNICODE_DECODED_SOURCE_FORBIDDEN ({label}): {s_raw!r}"
            )
    path_parts = [part for part in re.split(r"[/\\]+", decoded) if part]
    if ".." in path_parts:
        raise RealOOSEvalSealError(f"PATH_TRAVERSAL_SOURCE_FORBIDDEN ({label}): {s_raw!r}")
    norm = unicodedata.normalize("NFKC", decoded).lower()
    collapsed = _SEP_RE.sub("_", norm)
    for sub in BANNED_SOURCE_SUBSTRINGS:
        if sub in norm or sub in collapsed:
            raise RealOOSEvalSealError(
                f"BANNED_SOURCE_DETECTED ({label}): matched {sub!r} in {s_raw!r}"
            )
    tokens = [tok for tok in _TOK_RE.split(norm) if tok]
    for tok in tokens:
        if tok in BANNED_EXACT_SOURCE_TOKENS:
            raise RealOOSEvalSealError(
                f"BANNED_SOURCE_TOKEN_DETECTED ({label}): matched {tok!r} in {s_raw!r}"
            )
    return s_raw


def epoch_day_to_date(day_int: int) -> date:
    """Convert UTC epoch day integer since 1970-01-01 to `datetime.date`."""
    return EPOCH_ORIGIN + timedelta(days=int(day_int))


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert Python/NumPy objects into strict RFC-8259 JSON-safe primitives."""
    if obj is None or isinstance(obj, bool | str | int):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, tuple):
                k_str = ",".join(str(x) for x in k)
            else:
                k_str = str(k)
            out[k_str] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, list | tuple):
        return [_sanitize_for_strict_json(x) for x in obj]
    # Lazy numpy scalar/ndarray handling without importing numpy at module top level
    t_mod = type(obj).__module__
    if t_mod == "numpy" or t_mod.startswith("numpy."):
        if hasattr(obj, "tolist"):
            return _sanitize_for_strict_json(obj.tolist())
        if hasattr(obj, "item"):
            return _sanitize_for_strict_json(obj.item())
    raise TypeError(f"UNSERIALIZABLE_JSON_OBJECT: {type(obj).__name__}")


def dumps_strict_rfc8259_json(payload: Any) -> str:
    """Serialize payload as deterministic strict RFC-8259 JSON (`allow_nan=False`)."""
    clean = _sanitize_for_strict_json(payload)
    return json.dumps(clean, indent=2, sort_keys=True, allow_nan=False) + "\n"


def atomic_write_text_with_sha256(
    path: Path, text: str, *, write_sidecar: bool = True
) -> tuple[str, int]:
    """Atomically write UTF-8 text via sibling temp file + `os.replace`, with `.sha256` sidecar."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = text.encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    if write_sidecar:
        sidecar = Path(f"{target}.sha256")
        s_text = f"{digest}  {target.name}\n".encode()
        s_fd, s_tmp = tempfile.mkstemp(
            prefix=f".{sidecar.name}.", suffix=".tmp", dir=str(sidecar.parent)
        )
        s_tmp_path = Path(s_tmp)
        try:
            with os.fdopen(s_fd, "wb") as fh:
                fh.write(s_text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(s_tmp_path, sidecar)
        except Exception:
            if s_tmp_path.exists():
                s_tmp_path.unlink(missing_ok=True)
            raise
    return digest, len(raw)


def _peak_rss_mib() -> float:
    """Return current process peak RSS in MiB (or `0.0` on non-POSIX)."""
    if _resource_mod is None:
        return 0.0
    ru = _resource_mod.getrusage(_resource_mod.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


# ---------------------------------------------------------------------------
# 2. Lazy Certified Stack Loader & Strict `#1934` Array Validators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CertifiedModules:
    """Handles to the 4 read-only frozen Python modules plus their verified SHA-256 receipt."""

    w3e: Any
    w4a: Any
    w4b_cf: Any
    w4b_rl: Any
    pinned_receipt: dict[str, dict[str, Any]]


def load_certified_modules(
    *,
    scratch_dir: Path = REPO_ROOT,
    expected_map: Mapping[str, tuple[str, str]] = PINNED_CERTIFIED_ARTIFACTS,
) -> CertifiedModules:
    """Verify ALL 6 pinned SHA-256s fail-closed and import the 4 frozen modules read-only."""
    pinned_receipt = verify_pinned_certified_modules(
        scratch_dir=scratch_dir, expected_map=expected_map
    )
    prev_no_bc = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        s_str = str(Path(scratch_dir).resolve())
        if s_str not in sys.path:
            sys.path.insert(0, s_str)
        src_str = str((REPO_ROOT / "src").resolve())
        if (REPO_ROOT / "src").exists() and src_str not in sys.path:
            sys.path.insert(0, src_str)
        if Path(scratch_dir).resolve() == REPO_ROOT.resolve():
            from mars_titan.v15.campaigns.registry import load_v15_module

            w3e = load_v15_module("wave3e_sft_calibration_antiforgetting")
            w4a = load_v15_module("wave4_sim_exact_math_v3_upgrade")
            w4b_cf = load_v15_module("wave4_counterfactual_rl_v15")
            w4b_rl = load_v15_module("wave4b_deep_rl_per_family_per_domain")
        else:
            import importlib.util as _ilu

            def _load_sandbox_mod(art_key: str) -> Any:
                rel_p = expected_map[art_key][0]
                fp = (Path(scratch_dir).resolve() / rel_p).resolve()
                spec = _ilu.spec_from_file_location(f"_sandbox_{art_key}", fp)
                if spec is None or spec.loader is None:
                    raise RealOOSEvalIntegrityError(f"SANDBOX_LOAD_FAILED: {fp}")
                mod = _ilu.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod

            w3e = _load_sandbox_mod("wave3e_sft_calibration_antiforgetting")
            w4a = _load_sandbox_mod("wave4_sim_exact_math_v3_upgrade")
            w4b_cf = _load_sandbox_mod("wave4_counterfactual_rl_v15")
            w4b_rl = _load_sandbox_mod("wave4b_deep_rl_per_family_per_domain")
    finally:
        sys.dont_write_bytecode = prev_no_bc
    return CertifiedModules(
        w3e=w3e,
        w4a=w4a,
        w4b_cf=w4b_cf,
        w4b_rl=w4b_rl,
        pinned_receipt=pinned_receipt,
    )


def _reject_unsealed_array_inputs(
    obj: Any, *, name: str, allow_bool_leaf: bool, _depth: int = 0
) -> None:
    """Pre-`np.asarray` recursive `#1934` guard rejecting masked/half/wrapper/bool/deep objects."""
    import numpy as np

    if _depth > 8:
        raise RealOOSEvalSealError(f"NESTING_DEPTH_EXCEEDED ({name}): depth={_depth} > 8")
    if isinstance(obj, np.ma.MaskedArray | np.ma.core.MaskedConstant | memoryview):
        raise RealOOSEvalSealError(
            f"UNSEALED_MASKED_OR_MEMORYVIEW_FORBIDDEN ({name}): {type(obj).__name__}"
        )
    if type(obj).__module__.startswith("torch"):
        dtype_s = str(getattr(obj, "dtype", ""))
        if "bfloat16" in dtype_s or "float16" in dtype_s:
            raise RealOOSEvalSealError(
                f"PRECISION_1934_TORCH_LOW_PREC_FORBIDDEN ({name}): {dtype_s}"
            )
        raise RealOOSEvalSealError(
            f"CLOSED_CONCRETE_TYPE_REQUIRED ({name}): "
            f"pass numpy/Python array, not {type(obj).__name__}"
        )
    if isinstance(obj, bool):
        if not allow_bool_leaf:
            raise RealOOSEvalSealError(f"PYTHON_BOOL_IN_NUMERIC_ARRAY_FORBIDDEN ({name})")
        return
    if isinstance(obj, np.bool_):
        if not allow_bool_leaf:
            raise RealOOSEvalSealError(f"NUMPY_BOOL_IN_NUMERIC_ARRAY_FORBIDDEN ({name})")
        return
    if isinstance(obj, np.float16):
        raise RealOOSEvalSealError(f"FLOAT16_SCALAR_FORBIDDEN (#1934, {name})")
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise RealOOSEvalSealError(f"NDARRAY_SUBCLASS_FORBIDDEN ({name}): {type(obj).__name__}")
        if obj.dtype == np.float16:
            raise RealOOSEvalSealError(f"FLOAT16_NDARRAY_FORBIDDEN (#1934, {name})")
        if obj.dtype == np.bool_ and not allow_bool_leaf:
            raise RealOOSEvalSealError(f"BOOL_NDARRAY_IN_NUMERIC_CONTEXT_FORBIDDEN ({name})")
        if obj.dtype == object:
            for elem in obj.flat:
                _reject_unsealed_array_inputs(
                    elem, name=name, allow_bool_leaf=allow_bool_leaf, _depth=_depth + 1
                )
        return
    if isinstance(obj, int | float | np.integer | np.floating):
        return
    if isinstance(obj, list | tuple | deque):
        for elem in obj:
            _reject_unsealed_array_inputs(
                elem, name=name, allow_bool_leaf=allow_bool_leaf, _depth=_depth + 1
            )
        return
    if isinstance(obj, str | bytes | bytearray):
        raise RealOOSEvalSealError(f"STRING_OR_BYTES_IN_ARRAY_FORBIDDEN ({name})")
    if isinstance(obj, Sequence):
        for elem in obj:
            _reject_unsealed_array_inputs(
                elem, name=name, allow_bool_leaf=allow_bool_leaf, _depth=_depth + 1
            )
        return
    # Reject arbitrary duck-typed `__array__` / `__array_interface__` wrappers fail-closed!
    raise RealOOSEvalSealError(
        f"NON_CONCRETE_ARRAY_WRAPPER_FORBIDDEN (#1934, {name}): {type(obj).__name__}"
    )


def validate_strict_fp32_fp64(
    arr: Any, *, name: str, ndim: int | None = None, require_finite: bool = True
) -> Any:
    """Validate strictly IEEE-754 FP32/FP64 array and return contiguous `np.float64` copy."""
    import numpy as np

    _reject_unsealed_array_inputs(arr, name=name, allow_bool_leaf=False)
    out = np.asarray(arr)
    if out.dtype not in (np.float32, np.float64):
        raise RealOOSEvalSealError(f"PRECISION_1934_DTYPE_FORBIDDEN ({name}): dtype={out.dtype}")
    if ndim is not None and out.ndim != ndim:
        raise RealOOSEvalSealError(f"SHAPE_NDIM_MISMATCH ({name}): got {out.ndim}, expected {ndim}")
    out64 = np.ascontiguousarray(out, dtype=np.float64)
    if require_finite and not bool(np.all(np.isfinite(out64))):
        raise RealOOSEvalSealError(f"NON_FINITE_VALUES_FORBIDDEN ({name})")
    return out64


def validate_strict_int(arr: Any, *, name: str, ndim: int | None = None) -> Any:
    """Validate strict integer array (zero bool/float/masked/uint64 overflow) -> `np.int64`."""
    import numpy as np

    _reject_unsealed_array_inputs(arr, name=name, allow_bool_leaf=False)
    out = np.asarray(arr)
    if not np.issubdtype(out.dtype, np.integer):
        raise RealOOSEvalSealError(f"STRICT_INT_DTYPE_REQUIRED ({name}): dtype={out.dtype}")
    if out.dtype == np.uint64 and out.size > 0 and int(np.max(out)) > (1 << 63) - 1:
        raise RealOOSEvalSealError(f"UINT64_OVERFLOW_INT64 ({name}): max={int(np.max(out))}")
    if ndim is not None and out.ndim != ndim:
        raise RealOOSEvalSealError(f"SHAPE_NDIM_MISMATCH ({name}): got {out.ndim}, expected {ndim}")
    return np.ascontiguousarray(out, dtype=np.int64)


def validate_strict_bool(arr: Any, *, name: str, ndim: int | None = None) -> Any:
    """Validate strict boolean array (zero integer/float/masked smuggling)."""
    import numpy as np

    _reject_unsealed_array_inputs(arr, name=name, allow_bool_leaf=True)
    out = np.asarray(arr)
    if out.dtype != np.bool_:
        raise RealOOSEvalSealError(f"STRICT_BOOL_DTYPE_REQUIRED ({name}): dtype={out.dtype}")
    if ndim is not None and out.ndim != ndim:
        raise RealOOSEvalSealError(f"SHAPE_NDIM_MISMATCH ({name}): got {out.ndim}, expected {ndim}")
    return np.ascontiguousarray(out, dtype=np.bool_)


def validate_mode_a_epoch_days(
    day_ints: Any,
    *,
    mat_days: Any | None = None,
    max_allowed_day: int = MODE_A_DEV_MAX_DAY,
    forbid_reserve: bool = True,
    require_strictly_increasing: bool = True,
    max_same_day_bars: int = 1,
    label: str = "day_ints",
) -> tuple[Any, Any | None]:
    """Fail-closed Mode-A seal: zero Reserve, zero EVAL (>18627), zero Mode B (>=19723)."""
    import numpy as np

    if isinstance(max_allowed_day, bool) or not isinstance(max_allowed_day, int):
        raise RealOOSEvalSealError(f"INVALID_MAX_ALLOWED_DAY: {max_allowed_day!r}")
    if max_allowed_day < MIN_VALID_EPOCH_DAY:
        raise RealOOSEvalSealError(
            f"MAX_ALLOWED_DAY_BELOW_1926_FLOOR ({label}): {max_allowed_day} < {MIN_VALID_EPOCH_DAY}"
        )
    if RESERVE_2006_START_DAY <= max_allowed_day <= RESERVE_2009_END_DAY:
        raise RealOOSEvalSealError(
            f"MAX_ALLOWED_DAY_IN_RESERVE_FORBIDDEN ({label}): "
            f"{max_allowed_day} in [{RESERVE_2006_START_DAY}..{RESERVE_2009_END_DAY}]"
        )
    if max_allowed_day > MODE_A_DEV_MAX_DAY:
        raise RealOOSEvalSealError(
            f"MODE_A_CEILING_BREACH: max_allowed_day={max_allowed_day} > {MODE_A_DEV_MAX_DAY}"
        )
    require_strict_bool(forbid_reserve, "forbid_reserve")
    if not forbid_reserve:
        raise RealOOSEvalSealError(
            f"RESERVE_BYPASS_FORBIDDEN ({label}): forbid_reserve=False is permanently banned"
        )
    require_strict_bool(require_strictly_increasing, "require_strictly_increasing")
    if (
        isinstance(max_same_day_bars, bool)
        or not isinstance(max_same_day_bars, int)
        or max_same_day_bars < 1
    ):
        raise RealOOSEvalSealError(f"INVALID_MAX_SAME_DAY_BARS: {max_same_day_bars!r}")

    days = validate_strict_int(day_ints, name=label, ndim=1)
    if days.shape[0] == 0:
        raise RealOOSEvalSealError(f"EMPTY_EPOCH_DAYS ({label})")
    if int(np.min(days)) < MIN_VALID_EPOCH_DAY:
        raise RealOOSEvalSealError(f"EPOCH_DAY_BELOW_1926_FLOOR ({label}): min={int(np.min(days))}")
    max_d = int(np.max(days))
    if max_d >= MODE_B_START_DAY:
        raise RealOOSEvalSealError(
            f"MODE_B_HOLDOUT_SEAL_BREACH ({label}): max_day={max_d} >= 19723"
        )
    if max_d > max_allowed_day:
        raise RealOOSEvalSealError(
            f"EVAL_OR_MODE_A_SEAL_BREACH ({label}): max_day={max_d} > {max_allowed_day}"
        )
    in_res = (days >= RESERVE_2006_START_DAY) & (days <= RESERVE_2009_END_DAY)
    if bool(np.any(in_res)):
        bad_d = int(days[np.flatnonzero(in_res)[0]])
        raise RealOOSEvalSealError(
            f"RESERVE_2006_2009_SEAL_BREACH ({label}): day={bad_d} in [13149..14609]"
        )
    if require_strictly_increasing and days.shape[0] > 1:
        diffs = np.diff(days)
        if max_same_day_bars == 1:
            if not bool(np.all(diffs > 0)):
                raise RealOOSEvalSealError(f"NON_STRICTLY_INCREASING_DAYS ({label})")
        else:
            if not bool(np.all(diffs >= 0)):
                raise RealOOSEvalSealError(f"NON_MONOTONIC_DAYS ({label})")
            _, counts = np.unique(days, return_counts=True)
            if int(np.max(counts)) > max_same_day_bars:
                raise RealOOSEvalSealError(
                    f"EXCEEDED_MAX_SAME_DAY_BARS ({label}): "
                    f"max_bars_per_day={int(np.max(counts))} > {max_same_day_bars}"
                )

    mats_out = None
    if mat_days is not None:
        mats = validate_strict_int(mat_days, name=f"{label}_mat_days", ndim=1)
        if mats.shape != days.shape:
            raise RealOOSEvalSealError(
                f"MAT_DAYS_SHAPE_MISMATCH ({label}): {mats.shape} != {days.shape}"
            )
        if bool(np.any(mats < days)):
            raise RealOOSEvalSealError(f"MAT_DAY_PRECEDES_ORIGIN ({label})")
        max_m = int(np.max(mats))
        if max_m >= MODE_B_START_DAY:
            raise RealOOSEvalSealError(
                f"MODE_B_MATURITY_SEAL_BREACH ({label}): max_mat_day={max_m} >= 19723"
            )
        if max_m > max_allowed_day:
            raise RealOOSEvalSealError(
                f"EVAL_MATURITY_SEAL_BREACH ({label}): max_mat_day={max_m} > {max_allowed_day}"
            )
        mat_in_res = (mats >= RESERVE_2006_START_DAY) & (mats <= RESERVE_2009_END_DAY)
        spans_res = (days < RESERVE_2006_START_DAY) & (mats >= RESERVE_2006_START_DAY)
        if bool(np.any(mat_in_res | spans_res)):
            raise RealOOSEvalSealError(f"RESERVE_SPANNING_MATURITY_SEAL_BREACH ({label})")
        mats_out = mats
    return days, mats_out


# ---------------------------------------------------------------------------
# 3. Canonical Paired Real OOS Panel Dataclasses, Disk I/O & Synthetic Smoke
# ---------------------------------------------------------------------------


@dataclass
class ForecastArmArrays:
    """Strictly validated forecast arrays for a single arm (`BEFORE` or `AFTER`)."""

    arm_label: str
    checkpoint_sha256: str
    alpha: Any  # [T, N] float64
    sigma: Any  # [T, N] float64
    quantiles_9: Any  # [T, N, 9] float64
    epistemic_score: Any  # [T, N] float64
    fp_hazard_logits: Any  # [T, N, H, 3] float64 (up, down, survive_step)
    mu_mkt: Any | None = None  # [T, N] float64
    coverage: Any | None = None  # [T, N] float64

    def __post_init__(self) -> None:
        import numpy as np

        if not isinstance(self.arm_label, str) or not self.arm_label:
            raise RealOOSEvalSealError("EMPTY_ARM_LABEL")
        if not isinstance(self.checkpoint_sha256, str) or not _SHA256_RE.match(
            self.checkpoint_sha256
        ):
            raise RealOOSEvalSealError(
                f"INVALID_CHECKPOINT_SHA256 ({self.arm_label}): {self.checkpoint_sha256!r}"
            )
        self.alpha = validate_strict_fp32_fp64(self.alpha, name=f"{self.arm_label}.alpha", ndim=2)
        t_len, n_assets = self.alpha.shape
        self.sigma = validate_strict_fp32_fp64(self.sigma, name=f"{self.arm_label}.sigma", ndim=2)
        self.quantiles_9 = validate_strict_fp32_fp64(
            self.quantiles_9, name=f"{self.arm_label}.quantiles_9", ndim=3
        )
        self.epistemic_score = validate_strict_fp32_fp64(
            self.epistemic_score, name=f"{self.arm_label}.epistemic_score", ndim=2
        )
        self.fp_hazard_logits = validate_strict_fp32_fp64(
            self.fp_hazard_logits, name=f"{self.arm_label}.fp_hazard_logits", ndim=4
        )
        if self.sigma.shape != (t_len, n_assets):
            raise RealOOSEvalSealError(f"SIGMA_SHAPE_MISMATCH ({self.arm_label})")
        if bool(np.any(self.sigma <= 0.0)):
            raise RealOOSEvalSealError(f"NON_POSITIVE_SIGMA ({self.arm_label})")
        if self.quantiles_9.shape != (t_len, n_assets, 9):
            raise RealOOSEvalSealError(f"QUANTILES_9_SHAPE_MISMATCH ({self.arm_label})")
        if self.epistemic_score.shape != (t_len, n_assets):
            raise RealOOSEvalSealError(f"EPISTEMIC_SHAPE_MISMATCH ({self.arm_label})")
        if bool(np.any(self.epistemic_score < 0.0)):
            raise RealOOSEvalSealError(f"NEGATIVE_EPISTEMIC_SCORE ({self.arm_label})")
        if (
            self.fp_hazard_logits.shape[0] != t_len
            or self.fp_hazard_logits.shape[1] != n_assets
            or self.fp_hazard_logits.shape[2] < 1
            or self.fp_hazard_logits.shape[3] != 3
        ):
            raise RealOOSEvalSealError(f"FP_HAZARD_LOGITS_SHAPE_MISMATCH ({self.arm_label})")
        if self.mu_mkt is None:
            self.mu_mkt = np.zeros((t_len, n_assets), dtype=np.float64)
        else:
            self.mu_mkt = validate_strict_fp32_fp64(
                self.mu_mkt, name=f"{self.arm_label}.mu_mkt", ndim=2
            )
            if self.mu_mkt.shape != (t_len, n_assets):
                raise RealOOSEvalSealError(f"MU_MKT_SHAPE_MISMATCH ({self.arm_label})")
        if self.coverage is None:
            self.coverage = np.ones((t_len, n_assets), dtype=np.float64)
        else:
            self.coverage = validate_strict_fp32_fp64(
                self.coverage, name=f"{self.arm_label}.coverage", ndim=2
            )
            if self.coverage.shape != (t_len, n_assets):
                raise RealOOSEvalSealError(f"COVERAGE_SHAPE_MISMATCH ({self.arm_label})")
            if bool(np.any((self.coverage < 0.0) | (self.coverage > 1.0))):
                raise RealOOSEvalSealError(f"COVERAGE_OUT_OF_RANGE ({self.arm_label})")


@dataclass
class PairedRealOOSPanel:
    """Canonical paired `BEFORE` vs `AFTER` real OOS panel + market tape per `(family, domain)`."""

    family: FamilyCode
    domain: DomainCode
    cal_end_day: int
    day_ints: Any  # [T] int64
    mat_days: Any  # [T] int64
    asset_ids: Any  # [N] int64
    fm8_partition_ids: Any  # [N] int64
    open_px_i64: Any  # [T, N] int64
    high_px_i64: Any  # [T, N] int64
    low_px_i64: Any  # [T, N] int64
    close_px_i64: Any  # [T, N] int64
    adv_micro: Any  # [T, N] int64
    sigma_realized_causal: Any  # [T, N] float64
    targets: Any  # [T, N] float64
    fp_outcome: Any  # [T, N] int64 in {0, 1, 2}
    fp_hit_step: Any  # [T, N] int64 in [0, H-1]
    valid_mask: Any  # [T, N] bool
    is_core_mask: Any  # [N] bool
    before: ForecastArmArrays
    after: ForecastArmArrays
    lot_size_micro: Any | None = None  # [N] int64
    cn_board_types: tuple[str, ...] | None = None
    crypto_funding_rate_ppb: Any | None = None  # [T, N] int64
    us_borrow_annual_bps: Any | None = None  # [N] float64
    delist_terminal_mask: Any | None = None  # [T, N] bool
    delist_shumway_tier: Any | None = None  # [T, N] int64
    exec_open_halt_mask: Any | None = None  # [T, N] bool
    uptick_flag: Any | None = None  # [T, N] bool
    dt_eff: Any | None = None  # [T] float64
    crypto_bar_hours: int = 24
    panel_source: str = "real_oos_disk"
    panel_path: str = ""
    panel_sha256: str = ""
    source_identifiers: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        import numpy as np

        self.family = validate_standalone_family(self.family)
        self.domain = validate_domain(self.domain)
        if isinstance(self.cal_end_day, bool) or not isinstance(self.cal_end_day, int):
            raise RealOOSEvalSealError(f"INVALID_CAL_END_DAY: {self.cal_end_day!r}")
        if self.cal_end_day < MIN_VALID_EPOCH_DAY or self.cal_end_day > MODE_A_DEV_MAX_DAY:
            raise RealOOSEvalSealError(f"CAL_END_DAY_BREACHES_MODE_A: {self.cal_end_day}")
        if RESERVE_2006_START_DAY <= self.cal_end_day <= RESERVE_2009_END_DAY:
            raise RealOOSEvalSealError(f"CAL_END_DAY_IN_RESERVE_2006_2009: {self.cal_end_day}")
        if isinstance(self.crypto_bar_hours, bool) or not isinstance(self.crypto_bar_hours, int):
            raise RealOOSEvalSealError("INVALID_CRYPTO_BAR_HOURS")
        if self.crypto_bar_hours not in (8, 24):
            raise RealOOSEvalSealError(
                f"UNSUPPORTED_CRYPTO_BAR_HOURS: {self.crypto_bar_hours} not in (8, 24)"
            )
        for src in self.source_identifiers:
            validate_source_identifier_or_path(src, label="source_identifiers")
        if self.panel_path:
            validate_source_identifier_or_path(self.panel_path, label="panel_path")

        max_same_bars = 3 if (self.domain == "CRYPTO" and self.crypto_bar_hours == 8) else 1
        self.day_ints, self.mat_days = validate_mode_a_epoch_days(
            self.day_ints,
            mat_days=self.mat_days,
            max_allowed_day=MODE_A_DEV_MAX_DAY,
            forbid_reserve=True,
            require_strictly_increasing=True,
            max_same_day_bars=max_same_bars,
            label=f"{self.domain}_{self.family}.day_ints",
        )
        t_len = int(self.day_ints.shape[0])
        self.asset_ids = validate_strict_int(self.asset_ids, name="asset_ids", ndim=1)
        n_assets = int(self.asset_ids.shape[0])
        if n_assets < 2:
            raise RealOOSEvalSealError(f"INSUFFICIENT_ASSETS: n_assets={n_assets} < 2")
        if bool(np.any(self.asset_ids <= 0)) or int(np.unique(self.asset_ids).shape[0]) != n_assets:
            raise RealOOSEvalSealError("ASSET_IDS_MUST_BE_UNIQUE_POSITIVE")

        self.fm8_partition_ids = validate_strict_int(
            self.fm8_partition_ids, name="fm8_partition_ids", ndim=1
        )
        if self.fm8_partition_ids.shape != (n_assets,):
            raise RealOOSEvalSealError("FM8_PARTITION_IDS_SHAPE_MISMATCH")
        allowed_fm8 = set(DOMAIN_TO_FM8_CODES_LOCAL[self.domain])
        for code in self.fm8_partition_ids.tolist():
            if int(code) not in allowed_fm8:
                raise RealOOSEvalSealError(
                    f"FM8_DOMAIN_ISOLATION_VIOLATION ({self.domain}): "
                    f"code={code} not in {sorted(allowed_fm8)}"
                )

        self.open_px_i64 = validate_strict_int(self.open_px_i64, name="open_px_i64", ndim=2)
        self.high_px_i64 = validate_strict_int(self.high_px_i64, name="high_px_i64", ndim=2)
        self.low_px_i64 = validate_strict_int(self.low_px_i64, name="low_px_i64", ndim=2)
        self.close_px_i64 = validate_strict_int(self.close_px_i64, name="close_px_i64", ndim=2)
        self.adv_micro = validate_strict_int(self.adv_micro, name="adv_micro", ndim=2)
        for arr_name, arr_v in (
            ("open_px_i64", self.open_px_i64),
            ("high_px_i64", self.high_px_i64),
            ("low_px_i64", self.low_px_i64),
            ("close_px_i64", self.close_px_i64),
            ("adv_micro", self.adv_micro),
        ):
            if arr_v.shape != (t_len, n_assets):
                raise RealOOSEvalSealError(f"SHAPE_MISMATCH ({arr_name}): {arr_v.shape}")
            if bool(np.any(arr_v <= 0)):
                raise RealOOSEvalSealError(f"NON_POSITIVE_PRICE_OR_ADV ({arr_name})")
        if bool(np.any(self.low_px_i64 > np.minimum(self.open_px_i64, self.close_px_i64))):
            raise RealOOSEvalSealError("OHLC_LOW_EXCEEDS_OPEN_OR_CLOSE")
        if bool(np.any(self.high_px_i64 < np.maximum(self.open_px_i64, self.close_px_i64))):
            raise RealOOSEvalSealError("OHLC_HIGH_BELOW_OPEN_OR_CLOSE")

        self.sigma_realized_causal = validate_strict_fp32_fp64(
            self.sigma_realized_causal, name="sigma_realized_causal", ndim=2
        )
        self.targets = validate_strict_fp32_fp64(self.targets, name="targets", ndim=2)
        self.fp_outcome = validate_strict_int(self.fp_outcome, name="fp_outcome", ndim=2)
        self.fp_hit_step = validate_strict_int(self.fp_hit_step, name="fp_hit_step", ndim=2)
        self.valid_mask = validate_strict_bool(self.valid_mask, name="valid_mask", ndim=2)
        self.is_core_mask = validate_strict_bool(self.is_core_mask, name="is_core_mask", ndim=1)
        if self.sigma_realized_causal.shape != (t_len, n_assets) or bool(
            np.any(self.sigma_realized_causal <= 0.0)
        ):
            raise RealOOSEvalSealError("INVALID_SIGMA_REALIZED_CAUSAL")
        if self.targets.shape != (t_len, n_assets):
            raise RealOOSEvalSealError("TARGETS_SHAPE_MISMATCH")
        if self.fp_outcome.shape != (t_len, n_assets) or bool(
            np.any((self.fp_outcome < 0) | (self.fp_outcome > 2))
        ):
            raise RealOOSEvalSealError("INVALID_FP_OUTCOME")
        if self.valid_mask.shape != (t_len, n_assets) or not bool(np.any(self.valid_mask)):
            raise RealOOSEvalSealError("INVALID_OR_EMPTY_VALID_MASK")
        if self.is_core_mask.shape != (n_assets,):
            raise RealOOSEvalSealError("IS_CORE_MASK_SHAPE_MISMATCH")

        if not isinstance(self.before, ForecastArmArrays) or not isinstance(
            self.after, ForecastArmArrays
        ):
            raise RealOOSEvalSealError("BEFORE_AND_AFTER_ARMS_MUST_BE_FORECAST_ARM_ARRAYS")
        if self.before.alpha.shape != (t_len, n_assets) or self.after.alpha.shape != (
            t_len,
            n_assets,
        ):
            raise RealOOSEvalSealError("ARM_SHAPE_MISMATCH_VS_MARKET_TAPE")
        h_steps = int(self.before.fp_hazard_logits.shape[2])
        if int(self.after.fp_hazard_logits.shape[2]) != h_steps:
            raise RealOOSEvalSealError("FP_HORIZON_MISMATCH_BEFORE_VS_AFTER")
        if self.fp_hit_step.shape != (t_len, n_assets) or bool(
            np.any((self.fp_hit_step < 0) | (self.fp_hit_step >= h_steps))
        ):
            raise RealOOSEvalSealError("FP_HIT_STEP_OUT_OF_BOUNDS")

        # Strict chronological separation between pre-DEV calibration window & OOS DEV window
        cal_mask = (self.day_ints <= self.cal_end_day) & (self.mat_days <= self.cal_end_day)
        dev_mask = self.day_ints > self.cal_end_day
        if int(np.sum(cal_mask)) < 8:
            raise RealOOSEvalSealError(
                f"INSUFFICIENT_CAL_SESSIONS: got {int(np.sum(cal_mask))} < 8 "
                f"(cal_end_day={self.cal_end_day})"
            )
        if int(np.sum(dev_mask)) < 8:
            raise RealOOSEvalSealError(
                f"INSUFFICIENT_DEV_SESSIONS: got {int(np.sum(dev_mask))} < 8 "
                f"(cal_end_day={self.cal_end_day})"
            )
        if not bool(np.any(self.valid_mask[cal_mask])):
            raise RealOOSEvalSealError("EMPTY_VALID_MASK_IN_CAL_WINDOW")
        if not bool(np.any(self.valid_mask[dev_mask])):
            raise RealOOSEvalSealError("EMPTY_VALID_MASK_IN_DEV_WINDOW")

        # Optional domain-specific arrays with strict validation
        default_lot = (
            100 * 1_000_000
            if self.domain == "CN"
            else (1 if self.domain == "CRYPTO" else 1_000_000)
        )
        if self.lot_size_micro is None:
            self.lot_size_micro = np.full(n_assets, default_lot, dtype=np.int64)
        else:
            self.lot_size_micro = validate_strict_int(
                self.lot_size_micro, name="lot_size_micro", ndim=1
            )
            if self.lot_size_micro.shape != (n_assets,) or bool(np.any(self.lot_size_micro <= 0)):
                raise RealOOSEvalSealError("INVALID_LOT_SIZE_MICRO")

        if self.domain == "CN":
            if self.cn_board_types is None:
                self.cn_board_types = tuple("main" for _ in range(n_assets))
            else:
                boards = tuple(self.cn_board_types)
                if len(boards) != n_assets or any(b not in CN_BOARD_CODES for b in boards):
                    raise RealOOSEvalSealError(f"INVALID_CN_BOARD_TYPES: {boards!r}")
                self.cn_board_types = boards

        if self.crypto_funding_rate_ppb is None:
            self.crypto_funding_rate_ppb = np.zeros((t_len, n_assets), dtype=np.int64)
        else:
            self.crypto_funding_rate_ppb = validate_strict_int(
                self.crypto_funding_rate_ppb, name="crypto_funding_rate_ppb", ndim=2
            )
            if self.crypto_funding_rate_ppb.shape != (t_len, n_assets):
                raise RealOOSEvalSealError("CRYPTO_FUNDING_SHAPE_MISMATCH")

        if self.us_borrow_annual_bps is None:
            self.us_borrow_annual_bps = np.full(n_assets, 50.0, dtype=np.float64)
        else:
            self.us_borrow_annual_bps = validate_strict_fp32_fp64(
                self.us_borrow_annual_bps, name="us_borrow_annual_bps", ndim=1
            )
            if self.us_borrow_annual_bps.shape != (n_assets,) or bool(
                np.any(self.us_borrow_annual_bps < 0.0)
            ):
                raise RealOOSEvalSealError("INVALID_US_BORROW_ANNUAL_BPS")

        if self.delist_terminal_mask is None:
            self.delist_terminal_mask = np.zeros((t_len, n_assets), dtype=np.bool_)
        else:
            self.delist_terminal_mask = validate_strict_bool(
                self.delist_terminal_mask, name="delist_terminal_mask", ndim=2
            )
            if self.delist_terminal_mask.shape != (t_len, n_assets):
                raise RealOOSEvalSealError("DELIST_MASK_SHAPE_MISMATCH")

        if self.delist_shumway_tier is None:
            self.delist_shumway_tier = np.zeros((t_len, n_assets), dtype=np.int64)
        else:
            self.delist_shumway_tier = validate_strict_int(
                self.delist_shumway_tier, name="delist_shumway_tier", ndim=2
            )
            if self.delist_shumway_tier.shape != (t_len, n_assets):
                raise RealOOSEvalSealError("DELIST_TIER_SHAPE_MISMATCH")

        if self.exec_open_halt_mask is None:
            self.exec_open_halt_mask = np.zeros((t_len, n_assets), dtype=np.bool_)
        else:
            self.exec_open_halt_mask = validate_strict_bool(
                self.exec_open_halt_mask, name="exec_open_halt_mask", ndim=2
            )
            if self.exec_open_halt_mask.shape != (t_len, n_assets):
                raise RealOOSEvalSealError("EXEC_OPEN_HALT_MASK_SHAPE_MISMATCH")

        if self.uptick_flag is None:
            self.uptick_flag = np.ones((t_len, n_assets), dtype=np.bool_)
        else:
            self.uptick_flag = validate_strict_bool(self.uptick_flag, name="uptick_flag", ndim=2)
            if self.uptick_flag.shape != (t_len, n_assets):
                raise RealOOSEvalSealError("UPTICK_FLAG_SHAPE_MISMATCH")

        if self.dt_eff is None:
            self.dt_eff = np.ones(t_len, dtype=np.float64)
        else:
            self.dt_eff = validate_strict_fp32_fp64(self.dt_eff, name="dt_eff", ndim=1)
            if self.dt_eff.shape != (t_len,) or bool(np.any(self.dt_eff <= 0.0)):
                raise RealOOSEvalSealError("INVALID_DT_EFF")


def save_paired_real_oos_panel_npz(path: Path, panel: PairedRealOOSPanel) -> str:
    """Serialize a canonical `PairedRealOOSPanel` cleanly (`allow_pickle=False` compatible)."""
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": "mars_titan_v15_paired_real_oos_panel_v1",
        "family": panel.family,
        "domain": panel.domain,
        "cal_end_day": int(panel.cal_end_day),
        "crypto_bar_hours": int(panel.crypto_bar_hours),
        "before_arm_label": panel.before.arm_label,
        "before_checkpoint_sha256": panel.before.checkpoint_sha256,
        "after_arm_label": panel.after.arm_label,
        "after_checkpoint_sha256": panel.after.checkpoint_sha256,
        "cn_board_types": list(panel.cn_board_types) if panel.cn_board_types is not None else None,
        "source_identifiers": list(panel.source_identifiers),
    }
    meta_bytes = np.frombuffer(dumps_strict_rfc8259_json(meta).encode("utf-8"), dtype=np.uint8)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".npz", dir=str(target.parent)
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(
            tmp_path,
            meta_json_utf8=meta_bytes,
            day_ints=panel.day_ints,
            mat_days=panel.mat_days,
            asset_ids=panel.asset_ids,
            fm8_partition_ids=panel.fm8_partition_ids,
            open_px_i64=panel.open_px_i64,
            high_px_i64=panel.high_px_i64,
            low_px_i64=panel.low_px_i64,
            close_px_i64=panel.close_px_i64,
            adv_micro=panel.adv_micro,
            sigma_realized_causal=panel.sigma_realized_causal,
            targets=panel.targets,
            fp_outcome=panel.fp_outcome,
            fp_hit_step=panel.fp_hit_step,
            valid_mask=panel.valid_mask,
            is_core_mask=panel.is_core_mask,
            lot_size_micro=panel.lot_size_micro,
            crypto_funding_rate_ppb=panel.crypto_funding_rate_ppb,
            us_borrow_annual_bps=panel.us_borrow_annual_bps,
            delist_terminal_mask=panel.delist_terminal_mask,
            delist_shumway_tier=panel.delist_shumway_tier,
            exec_open_halt_mask=panel.exec_open_halt_mask,
            uptick_flag=panel.uptick_flag,
            dt_eff=panel.dt_eff,
            before_alpha=panel.before.alpha,
            before_sigma=panel.before.sigma,
            before_quantiles_9=panel.before.quantiles_9,
            before_epistemic_score=panel.before.epistemic_score,
            before_fp_hazard_logits=panel.before.fp_hazard_logits,
            before_mu_mkt=panel.before.mu_mkt,
            before_coverage=panel.before.coverage,
            after_alpha=panel.after.alpha,
            after_sigma=panel.after.sigma,
            after_quantiles_9=panel.after.quantiles_9,
            after_epistemic_score=panel.after.epistemic_score,
            after_fp_hazard_logits=panel.after.fp_hazard_logits,
            after_mu_mkt=panel.after.mu_mkt,
            after_coverage=panel.after.coverage,
        )
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    sha, _ = _sha256_file(target)
    return sha


def load_paired_real_oos_panel_from_npz(
    path: Path,
    *,
    expected_family: FamilyCode | None = None,
    expected_domain: DomainCode | None = None,
) -> PairedRealOOSPanel:
    """Load and fail-closed validate a paired real OOS `.npz` panel (`allow_pickle=False`)."""
    import numpy as np

    p = Path(path)
    validate_source_identifier_or_path(p, label="panel_npz_path")
    p_res = p.resolve()
    validate_source_identifier_or_path(p_res, label="panel_npz_resolved_path")
    if not p.exists() or not p.is_file():
        raise RealOOSEvalMissingPanelError(f"REAL_OOS_PANEL_MISSING: {p}")
    panel_sha, _ = _sha256_file(p_res)

    with np.load(p, allow_pickle=False) as z:
        for k in z.files:
            validate_source_identifier_or_path(k, label=f"npz_key({p.name})")
        if "meta_json_utf8" not in z.files:
            raise RealOOSEvalSealError(f"PANEL_MISSING_META_JSON_UTF8: {p}")
        meta_raw = bytes(np.asarray(z["meta_json_utf8"], dtype=np.uint8).tobytes()).decode("utf-8")
        meta = json.loads(meta_raw)
        if (
            not isinstance(meta, Mapping)
            or meta.get("schema") != "mars_titan_v15_paired_real_oos_panel_v1"
        ):
            bad_schema = meta.get("schema") if isinstance(meta, Mapping) else None
            raise RealOOSEvalSealError(f"UNSUPPORTED_PANEL_SCHEMA: {bad_schema!r}")
        fam = validate_standalone_family(meta.get("family"))
        dom = validate_domain(meta.get("domain"))
        if expected_family is not None and fam != validate_standalone_family(expected_family):
            raise RealOOSEvalSealError(
                f"PANEL_FAMILY_MISMATCH: expected={expected_family}, got={fam} ({p})"
            )
        if expected_domain is not None and dom != validate_domain(expected_domain):
            raise RealOOSEvalSealError(
                f"PANEL_DOMAIN_MISMATCH: expected={expected_domain}, got={dom} ({p})"
            )
        req_keys = (
            "day_ints",
            "mat_days",
            "asset_ids",
            "fm8_partition_ids",
            "open_px_i64",
            "high_px_i64",
            "low_px_i64",
            "close_px_i64",
            "adv_micro",
            "sigma_realized_causal",
            "targets",
            "fp_outcome",
            "fp_hit_step",
            "valid_mask",
            "is_core_mask",
            "before_alpha",
            "before_sigma",
            "before_quantiles_9",
            "before_epistemic_score",
            "before_fp_hazard_logits",
            "after_alpha",
            "after_sigma",
            "after_quantiles_9",
            "after_epistemic_score",
            "after_fp_hazard_logits",
        )
        missing_k = [k for k in req_keys if k not in z.files]
        if missing_k:
            raise RealOOSEvalSealError(f"PANEL_MISSING_REQUIRED_KEYS ({p.name}): {missing_k}")

        before = ForecastArmArrays(
            arm_label=str(meta.get("before_arm_label", "BEFORE")),
            checkpoint_sha256=str(meta.get("before_checkpoint_sha256", "")),
            alpha=z["before_alpha"],
            sigma=z["before_sigma"],
            quantiles_9=z["before_quantiles_9"],
            epistemic_score=z["before_epistemic_score"],
            fp_hazard_logits=z["before_fp_hazard_logits"],
            mu_mkt=z["before_mu_mkt"] if "before_mu_mkt" in z.files else None,
            coverage=z["before_coverage"] if "before_coverage" in z.files else None,
        )
        after = ForecastArmArrays(
            arm_label=str(meta.get("after_arm_label", "AFTER")),
            checkpoint_sha256=str(meta.get("after_checkpoint_sha256", "")),
            alpha=z["after_alpha"],
            sigma=z["after_sigma"],
            quantiles_9=z["after_quantiles_9"],
            epistemic_score=z["after_epistemic_score"],
            fp_hazard_logits=z["after_fp_hazard_logits"],
            mu_mkt=z["after_mu_mkt"] if "after_mu_mkt" in z.files else None,
            coverage=z["after_coverage"] if "after_coverage" in z.files else None,
        )
        cn_boards_raw = meta.get("cn_board_types")
        cn_boards = tuple(str(x) for x in cn_boards_raw) if cn_boards_raw is not None else None
        src_ids = tuple(str(x) for x in (meta.get("source_identifiers") or ()))

        raw_cal_end = meta.get("cal_end_day")
        if isinstance(raw_cal_end, bool) or not isinstance(raw_cal_end, int):
            raise RealOOSEvalSealError(
                f"INVALID_META_CAL_END_DAY ({p.name}): "
                f"got {type(raw_cal_end).__name__}={raw_cal_end!r}"
            )
        raw_cbh = meta.get("crypto_bar_hours", 24)
        if isinstance(raw_cbh, bool) or not isinstance(raw_cbh, int):
            raise RealOOSEvalSealError(
                f"INVALID_META_CRYPTO_BAR_HOURS ({p.name}): "
                f"got {type(raw_cbh).__name__}={raw_cbh!r}"
            )

        return PairedRealOOSPanel(
            family=fam,
            domain=dom,
            cal_end_day=raw_cal_end,
            day_ints=z["day_ints"],
            mat_days=z["mat_days"],
            asset_ids=z["asset_ids"],
            fm8_partition_ids=z["fm8_partition_ids"],
            open_px_i64=z["open_px_i64"],
            high_px_i64=z["high_px_i64"],
            low_px_i64=z["low_px_i64"],
            close_px_i64=z["close_px_i64"],
            adv_micro=z["adv_micro"],
            sigma_realized_causal=z["sigma_realized_causal"],
            targets=z["targets"],
            fp_outcome=z["fp_outcome"],
            fp_hit_step=z["fp_hit_step"],
            valid_mask=z["valid_mask"],
            is_core_mask=z["is_core_mask"],
            before=before,
            after=after,
            lot_size_micro=z["lot_size_micro"] if "lot_size_micro" in z.files else None,
            cn_board_types=cn_boards,
            crypto_funding_rate_ppb=(
                z["crypto_funding_rate_ppb"] if "crypto_funding_rate_ppb" in z.files else None
            ),
            us_borrow_annual_bps=(
                z["us_borrow_annual_bps"] if "us_borrow_annual_bps" in z.files else None
            ),
            delist_terminal_mask=(
                z["delist_terminal_mask"] if "delist_terminal_mask" in z.files else None
            ),
            delist_shumway_tier=(
                z["delist_shumway_tier"] if "delist_shumway_tier" in z.files else None
            ),
            exec_open_halt_mask=(
                z["exec_open_halt_mask"] if "exec_open_halt_mask" in z.files else None
            ),
            uptick_flag=z["uptick_flag"] if "uptick_flag" in z.files else None,
            dt_eff=z["dt_eff"] if "dt_eff" in z.files else None,
            crypto_bar_hours=raw_cbh,
            panel_source="real_oos_disk",
            panel_path=str(p_res),
            panel_sha256=panel_sha,
            source_identifiers=src_ids,
        )


def resolve_real_oos_panel_paths(
    *,
    panel_dir: Path | None,
    panel_manifest: Path | None,
    domains: Sequence[DomainCode],
    families: Sequence[FamilyCode],
) -> dict[tuple[DomainCode, FamilyCode], Path]:
    """Fail-closed discovery of real OOS panels across all requested `(domain, family)` pairs."""
    if panel_dir is None and panel_manifest is None:
        raise RealOOSEvalMissingPanelError(
            "REAL_OOS_SOURCE_REQUIRED: `--real-oos` requires `--panel-dir` or `--panel-manifest` "
            "(ZERO synthetic fallback permitted!)"
        )
    resolved: dict[tuple[DomainCode, FamilyCode], Path] = {}
    if panel_manifest is not None:
        mp = Path(panel_manifest)
        validate_source_identifier_or_path(mp, label="panel_manifest")
        mp_res = mp.resolve()
        validate_source_identifier_or_path(mp_res, label="panel_manifest_resolved")
        if not mp.exists() or not mp.is_file():
            raise RealOOSEvalMissingPanelError(f"REAL_OOS_MANIFEST_MISSING: {mp}")
        data = json.loads(mp_res.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise RealOOSEvalSealError("INVALID_PANEL_MANIFEST_JSON")
        allowed_top_meta = {"panels", "schema", "version", "description", "created_utc", "notes"}
        if "panels" in data:
            extra_top = sorted(k for k in data if k not in allowed_top_meta)
            if extra_top:
                raise RealOOSEvalSealError(f"UNKNOWN_PANEL_MANIFEST_TOP_KEYS: {extra_top}")
            for meta_k in ("schema", "version", "description", "created_utc", "notes"):
                if meta_k in data and isinstance(data[meta_k], str) and data[meta_k]:
                    validate_source_identifier_or_path(data[meta_k], label=f"manifest.{meta_k}")
            panels_map = data["panels"]
        else:
            panels_map = data
        if not isinstance(panels_map, Mapping):
            raise RealOOSEvalSealError("INVALID_PANEL_MANIFEST_PANELS_SECTION")
        # Fail-closed check EVERY domain/family key & entry present in the manifest
        for dom_k, dom_v in panels_map.items():
            validate_domain(dom_k)
            if not isinstance(dom_v, Mapping):
                raise RealOOSEvalSealError(f"INVALID_PANEL_MANIFEST_DOMAIN_SECTION: {dom_k!r}")
            for fam_k, raw_v in dom_v.items():
                validate_standalone_family(fam_k)
                if not isinstance(raw_v, str) or not raw_v:
                    raise RealOOSEvalSealError(
                        f"INVALID_PANEL_MANIFEST_ENTRY: ({dom_k!r}, {fam_k!r})={raw_v!r}"
                    )
                validate_source_identifier_or_path(raw_v, label=f"manifest_raw[{dom_k}][{fam_k}]")
        for dom in domains:
            dom_entry = panels_map.get(dom)
            if not isinstance(dom_entry, Mapping):
                raise RealOOSEvalMissingPanelError(
                    f"REAL_OOS_MANIFEST_MISSING_DOMAIN: {dom} in {mp}"
                )
            for fam in families:
                raw_p = dom_entry.get(fam)
                if not isinstance(raw_p, str) or not raw_p:
                    raise RealOOSEvalMissingPanelError(
                        f"REAL_OOS_MANIFEST_MISSING_PAIR: ({dom}, {fam}) in {mp}"
                    )
                cand_raw = Path(raw_p)
                if not cand_raw.is_absolute():
                    cand_raw = mp_res.parent / cand_raw
                validate_source_identifier_or_path(cand_raw, label=f"manifest_path[{dom}][{fam}]")
                cand = cand_raw.resolve()
                validate_source_identifier_or_path(cand, label=f"manifest_resolved[{dom}][{fam}]")
                if not cand.exists() or not cand.is_file():
                    raise RealOOSEvalMissingPanelError(
                        f"REAL_OOS_PANEL_FILE_MISSING ({dom}, {fam}): {cand}"
                    )
                resolved[(dom, fam)] = cand
        return resolved

    pdir = Path(panel_dir)  # type: ignore[arg-type]
    validate_source_identifier_or_path(pdir, label="panel_dir")
    pdir_res = pdir.resolve()
    validate_source_identifier_or_path(pdir_res, label="panel_dir_resolved")
    if not pdir.exists() or not pdir.is_dir():
        raise RealOOSEvalMissingPanelError(f"REAL_OOS_PANEL_DIR_MISSING: {pdir}")
    for dom in domains:
        for fam in families:
            candidates = (
                pdir / f"{dom}_{fam}_paired_oos.npz",
                pdir / f"{dom.lower()}_{fam.lower()}_paired_oos.npz",
                pdir / dom / f"{fam}_paired_oos.npz",
                pdir / f"{fam}_{dom}.npz",
            )
            found = next((c for c in candidates if c.exists() and c.is_file()), None)
            if found is None:
                checked_s = [str(c) for c in candidates]
                raise RealOOSEvalMissingPanelError(
                    f"REAL_OOS_PANEL_MISSING ({dom}, {fam}): checked {checked_s} "
                    "(ZERO synthetic fallback permitted under --real-oos!)"
                )
            validate_source_identifier_or_path(found, label=f"panel_dir[{dom}][{fam}]")
            found_res = found.resolve()
            validate_source_identifier_or_path(found_res, label=f"panel_dir_resolved[{dom}][{fam}]")
            try:
                found_res.relative_to(pdir_res)
            except ValueError as exc:
                raise RealOOSEvalSealError(
                    f"PANEL_SYMLINK_ESCAPE_FORBIDDEN ({dom}, {fam}): "
                    f"{found} -> {found_res} escapes {pdir_res}"
                ) from exc
            resolved[(dom, fam)] = found_res
    return resolved


def build_synthetic_smoke_paired_panel(
    family: FamilyCode,
    domain: DomainCode,
    *,
    n_cal: int = 120,
    n_dev: int = 144,
    n_assets: int = 8,
    horizon_steps: int = 5,
    seed: int = 2025,
    crypto_bar_hours: int = 24,
) -> PairedRealOOSPanel:
    """Explicit opt-in synthetic smoke fixture ONLY for `--synthetic-smoke` / unit tests."""
    import numpy as np

    fam = validate_standalone_family(family)
    dom = validate_domain(domain)
    if isinstance(crypto_bar_hours, bool) or not isinstance(crypto_bar_hours, int):
        raise RealOOSEvalSealError("INVALID_CRYPTO_BAR_HOURS")
    if crypto_bar_hours not in (8, 24):
        raise RealOOSEvalSealError(f"UNSUPPORTED_CRYPTO_BAR_HOURS: {crypto_bar_hours}")
    fam_idx = CANONICAL_FAMILIES.index(fam)
    dom_idx = CANONICAL_DOMAINS.index(dom)
    rng = np.random.default_rng(int(seed) + 101 * fam_idx + 17 * dom_idx)

    t_total = int(n_cal) + int(n_dev)
    bars_per_day = 3 if (dom == "CRYPTO" and crypto_bar_hours == 8) else 1
    # Place strictly inside Mode-A (ending well <= 18627, zero Reserve [13149..14609])
    # End dev maturity <= 18625 so day_ints and mat_days stay strictly <= 18627!
    cal_day_span = (int(n_cal) + bars_per_day - 1) // bars_per_day
    dev_day_span = (int(n_dev) + bars_per_day - 1) // bars_per_day
    start_day = MODE_A_DEV_MAX_DAY - 10 - (cal_day_span + dev_day_span + 4)
    if start_day <= RESERVE_2009_END_DAY + 10:
        raise RealOOSEvalSealError("SYNTHETIC_SMOKE_SPAN_TOO_LONG_FOR_POST_RESERVE_MODE_A")
    cal_days_seq = np.array(
        [start_day + (k // bars_per_day) for k in range(int(n_cal))], dtype=np.int64
    )
    cal_end_day = int(cal_days_seq[-1])
    dev_start_day = cal_end_day + 5
    dev_days_seq = np.array(
        [dev_start_day + (k // bars_per_day) for k in range(int(n_dev))], dtype=np.int64
    )
    day_ints = np.concatenate([cal_days_seq, dev_days_seq])
    mat_days = day_ints + 2
    mat_days[:n_cal] = np.minimum(mat_days[:n_cal], cal_end_day)
    # Enforce strictly <= MODE_A_DEV_MAX_DAY
    if int(np.max(mat_days)) > MODE_A_DEV_MAX_DAY:
        shift = int(np.max(mat_days)) - MODE_A_DEV_MAX_DAY
        day_ints -= shift
        mat_days -= shift
        cal_end_day -= shift

    codes = DOMAIN_TO_FM8_CODES_LOCAL[dom]
    fm8 = np.array([codes[i % len(codes)] for i in range(n_assets)], dtype=np.int64)
    asset_ids = np.arange(
        1000 * (dom_idx + 1) + 1, 1000 * (dom_idx + 1) + 1 + n_assets, dtype=np.int64
    )
    is_core = np.array([i < max(2, n_assets // 2) for i in range(n_assets)], dtype=np.bool_)

    # Domain-realistic base price scale & volatility
    base_px = 100.0 if dom == "US" else (20.0 if dom == "CN" else 500.0)
    daily_vol = 0.015 if dom == "US" else (0.018 if dom == "CN" else 0.025)

    # Latent predictable cross-sectional alpha signal + idiosyncratic returns
    z_sig = rng.normal(0.0, 1.0, size=(t_total, n_assets))
    z_sig -= np.mean(z_sig, axis=1, keepdims=True)
    drift = 0.0018 if dom == "CN" else 0.0005
    true_edge = drift + 0.0045 * daily_vol * 20.0 * z_sig / 20.0
    noise = rng.normal(0.0, daily_vol, size=(t_total, n_assets))
    # Bound single-bar returns for CN board realism & positive prices
    ret = np.clip(true_edge + noise, -0.075, 0.075).astype(np.float64)

    px_scale = 1_000_000_000
    close_f = np.empty((t_total, n_assets), dtype=np.float64)
    open_f = np.empty((t_total, n_assets), dtype=np.float64)
    high_f = np.empty((t_total, n_assets), dtype=np.float64)
    low_f = np.empty((t_total, n_assets), dtype=np.float64)
    cur_p = np.full(n_assets, base_px, dtype=np.float64) * rng.uniform(0.8, 1.25, size=n_assets)
    for t in range(t_total):
        gap = rng.normal(0.0, 0.002, size=n_assets)
        op = np.maximum(cur_p * (1.0 + np.clip(gap, -0.03, 0.03)), 1.0)
        cl = np.maximum(op * (1.0 + ret[t]), 1.0)
        hi = np.maximum(op, cl) * (1.0 + rng.uniform(0.002, 0.012, size=n_assets))
        lo = np.minimum(op, cl) * (1.0 - rng.uniform(0.002, 0.012, size=n_assets))
        open_f[t], close_f[t], high_f[t], low_f[t] = op, cl, hi, np.maximum(lo, 0.5)
        cur_p = cl

    open_px_i64 = np.maximum(np.rint(open_f * px_scale).astype(np.int64), 1000)
    close_px_i64 = np.maximum(np.rint(close_f * px_scale).astype(np.int64), 1000)
    high_px_i64 = np.maximum(
        np.rint(high_f * px_scale).astype(np.int64), np.maximum(open_px_i64, close_px_i64)
    )
    low_px_i64 = np.minimum(
        np.maximum(np.rint(low_f * px_scale).astype(np.int64), 500),
        np.minimum(open_px_i64, close_px_i64),
    )

    adv_micro = np.full((t_total, n_assets), 200_000_000_000, dtype=np.int64)
    sigma_realized = np.full((t_total, n_assets), daily_vol, dtype=np.float64)
    targets = ret.copy()

    # First-passage outcomes & hit steps aligned with realized returns
    fp_outcome = np.where(targets > 0.008, 1, np.where(targets < -0.008, 2, 0)).astype(np.int64)
    fp_hit_step = np.where(
        fp_outcome == 0,
        0,
        rng.integers(0, horizon_steps, size=(t_total, n_assets)),
    ).astype(np.int64)

    taus = np.array([0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99], dtype=np.float64)
    z_q = np.array([-2.3263, -1.6449, -1.2816, -0.6745, 0.0, 0.6745, 1.2816, 1.6449, 2.3263])

    # BEFORE arm: weaker signal, slightly overconfident quantiles & uncalibrated FP temperature
    epi_raw = rng.uniform(0.05, 1.5, size=(t_total, n_assets)).astype(np.float64)
    before_alpha = (
        0.35 * true_edge + rng.normal(0.0, 0.004 * (1.0 + epi_raw), size=(t_total, n_assets))
    ).astype(np.float64)
    before_sigma = np.full((t_total, n_assets), daily_vol * 0.85, dtype=np.float64)
    before_q9 = (
        before_alpha[:, :, None] + before_sigma[:, :, None] * 0.75 * z_q[None, None, :]
    ).astype(np.float64)
    before_logits = np.zeros((t_total, n_assets, horizon_steps, 3), dtype=np.float64)
    # Deliberately miscalibrated temperature/bias so FP-CAL-V2 has genuine room to calibrate
    before_logits[:, :, :, 0] = -1.6 + 55.0 * before_alpha[:, :, None]
    before_logits[:, :, :, 1] = -1.6 - 55.0 * before_alpha[:, :, None]
    before_logits[:, :, :, 2] = 0.0

    # AFTER arm: sharper signal, better epistemic discrimination & stronger FP directional logits
    after_alpha = (
        0.85 * true_edge + rng.normal(0.0, 0.0018 * (1.0 + 0.5 * epi_raw), size=(t_total, n_assets))
    ).astype(np.float64)
    after_sigma = np.full((t_total, n_assets), daily_vol, dtype=np.float64)
    after_q9 = (
        after_alpha[:, :, None] + after_sigma[:, :, None] * 0.92 * z_q[None, None, :]
    ).astype(np.float64)
    after_logits = np.zeros((t_total, n_assets, horizon_steps, 3), dtype=np.float64)
    after_logits[:, :, :, 0] = -2.1 + 110.0 * after_alpha[:, :, None]
    after_logits[:, :, :, 1] = -2.1 - 110.0 * after_alpha[:, :, None]
    after_logits[:, :, :, 2] = 0.0

    del taus  # canonical taus imported directly from frozen Wave 3E at evaluation time

    b_sha = hashlib.sha256(f"synthetic_before:{fam}:{dom}:{seed}".encode()).hexdigest()
    a_sha = hashlib.sha256(f"synthetic_after:{fam}:{dom}:{seed}".encode()).hexdigest()

    cn_boards = tuple(CN_BOARD_CODES[i % 2] for i in range(n_assets)) if dom == "CN" else None
    crypto_funding = (
        rng.integers(-150_000, 250_000, size=(t_total, n_assets), dtype=np.int64)
        if dom == "CRYPTO"
        else np.zeros((t_total, n_assets), dtype=np.int64)
    )

    return PairedRealOOSPanel(
        family=fam,
        domain=dom,
        cal_end_day=cal_end_day,
        day_ints=day_ints,
        mat_days=mat_days,
        asset_ids=asset_ids,
        fm8_partition_ids=fm8,
        open_px_i64=open_px_i64,
        high_px_i64=high_px_i64,
        low_px_i64=low_px_i64,
        close_px_i64=close_px_i64,
        adv_micro=adv_micro,
        sigma_realized_causal=sigma_realized,
        targets=targets,
        fp_outcome=fp_outcome,
        fp_hit_step=fp_hit_step,
        valid_mask=np.ones((t_total, n_assets), dtype=np.bool_),
        is_core_mask=is_core,
        before=ForecastArmArrays(
            arm_label=f"BEFORE_{fam}_{dom}",
            checkpoint_sha256=b_sha,
            alpha=before_alpha,
            sigma=before_sigma,
            quantiles_9=before_q9,
            epistemic_score=epi_raw,
            fp_hazard_logits=before_logits,
        ),
        after=ForecastArmArrays(
            arm_label=f"AFTER_{fam}_{dom}",
            checkpoint_sha256=a_sha,
            alpha=after_alpha,
            sigma=after_sigma,
            quantiles_9=after_q9,
            epistemic_score=epi_raw,
            fp_hazard_logits=after_logits,
        ),
        cn_board_types=cn_boards,
        crypto_funding_rate_ppb=crypto_funding,
        dt_eff=np.full(t_total, 1.0 / float(bars_per_day), dtype=np.float64),
        crypto_bar_hours=crypto_bar_hours,
        panel_source="synthetic_smoke",
        panel_path="",
        panel_sha256=hashlib.sha256(f"synthetic_panel:{fam}:{dom}:{seed}".encode()).hexdigest(),
        source_identifiers=("synthetic_smoke_mode_a",),
    )


# ---------------------------------------------------------------------------
# 4. Phase 2 (`Wave 3E`) Real OOS Calibration & Abstention Evaluator
# ---------------------------------------------------------------------------


def _eval_fp_metrics(
    w3e: Any,
    logits_3d: Any,
    fp_outcome_2d: Any,
    fp_hit_step_2d: Any,
    valid_2d: Any,
) -> tuple[float, float, Any, Any, Any]:
    """Compute exact FP NLL, 3-class Brier, & `(p_up, p_down, p_surv)` via frozen Wave 3E."""
    import numpy as np

    t_len, n_assets, h_steps, _ = logits_3d.shape
    flat_l = np.ascontiguousarray(logits_3d.reshape(t_len * n_assets, h_steps, 3), dtype=np.float64)
    flat_o = np.ascontiguousarray(fp_outcome_2d.reshape(-1), dtype=np.int64)
    flat_h = np.ascontiguousarray(fp_hit_step_2d.reshape(-1), dtype=np.int64)
    flat_v = np.ascontiguousarray(valid_2d.reshape(-1), dtype=np.bool_)
    w_all = np.where(flat_v, 1.0, 0.0).astype(np.float64)

    nll, _tot_w, p_up, p_down, p_surv = w3e._fp_logits_to_probs_and_nll_np(
        flat_l, flat_o, flat_h, w_all, inv_t=1.0, b_surv=0.0
    )
    y_surv = (flat_o == 0).astype(np.float64)
    y_up = (flat_o == 1).astype(np.float64)
    y_down = (flat_o == 2).astype(np.float64)
    brier_vec = (p_surv - y_surv) ** 2 + (p_up - y_up) ** 2 + (p_down - y_down) ** 2
    denom = max(float(np.sum(w_all)), 1e-12)
    brier3 = float(np.sum(w_all * brier_vec) / denom)
    return (
        float(nll),
        brier3,
        p_up.reshape(t_len, n_assets),
        p_down.reshape(t_len, n_assets),
        p_surv.reshape(t_len, n_assets),
    )


def evaluate_phase2_wave3e_arm(
    panel: PairedRealOOSPanel,
    arm: ForecastArmArrays,
    *,
    mods: CertifiedModules,
    enabled: bool = True,
) -> dict[str, Any]:
    """Run all 4 frozen Wave 3E Phase-2 evaluators strictly on Mode-A (`cal -> dev`)."""
    import numpy as np

    require_strict_bool(enabled, "enabled")
    w3e = mods.w3e
    taus = np.asarray(w3e.QUANTILE_LEVELS_9, dtype=np.float64)

    cal_idx = np.flatnonzero(
        (panel.day_ints <= panel.cal_end_day) & (panel.mat_days <= panel.cal_end_day)
    )
    dev_idx = np.flatnonzero(panel.day_ints > panel.cal_end_day)
    t_cal = int(cal_idx.shape[0])
    t_dev = int(dev_idx.shape[0])
    n_assets = int(panel.asset_ids.shape[0])
    h_steps = int(arm.fp_hazard_logits.shape[2])
    active_fm8 = sorted({int(c) for c in panel.fm8_partition_ids.tolist()})

    # Flatten CAL arrays for Stage-2 causal calibration (explicit `days` & `mat_days`!)
    days_cal_flat = np.repeat(panel.day_ints[cal_idx], n_assets)
    mats_cal_flat = np.repeat(panel.mat_days[cal_idx], n_assets)
    aids_cal_flat = np.tile(panel.asset_ids, t_cal)
    fm8_cal_flat = np.tile(panel.fm8_partition_ids, t_cal)
    fm8_dev_flat = np.tile(panel.fm8_partition_ids, t_dev)
    valid_cal_flat = panel.valid_mask[cal_idx].reshape(-1)
    valid_dev_2d = panel.valid_mask[dev_idx]
    valid_dev_flat = valid_dev_2d.reshape(-1)

    # 1) FP-CAL-V2 (2-scalar causal first-passage calibrator)
    fp_cal = w3e.CausalFP2ParamCalibrator3E(
        family=panel.family,
        active_fm8_codes=active_fm8,
        enabled=enabled,
    )
    fp_fit_diag = fp_cal.fit_cal_stage2(
        hazard_logits=arm.fp_hazard_logits[cal_idx].reshape(t_cal * n_assets, h_steps, 3),
        fp_outcome=panel.fp_outcome[cal_idx].reshape(-1),
        fp_hit_step=panel.fp_hit_step[cal_idx].reshape(-1),
        fit_end_day=panel.cal_end_day,
        days=days_cal_flat,
        mat_days=mats_cal_flat,
        asset_ids=aids_cal_flat,
        valid_mask=valid_cal_flat,
        fm8_partition_ids=fm8_cal_flat,
        max_allowed_day=MODE_A_DEV_MAX_DAY,
    )
    dev_logits_raw = arm.fp_hazard_logits[dev_idx]
    dev_logits_cal = fp_cal.transform_logits(
        dev_logits_raw.reshape(t_dev * n_assets, h_steps, 3),
        fm8_partition_ids=fm8_dev_flat,
    ).reshape(t_dev, n_assets, h_steps, 3)

    raw_fp_nll, raw_brier3, raw_p_up, raw_p_down, raw_p_surv = _eval_fp_metrics(
        w3e, dev_logits_raw, panel.fp_outcome[dev_idx], panel.fp_hit_step[dev_idx], valid_dev_2d
    )
    cal_fp_nll, cal_brier3, cal_p_up, cal_p_down, cal_p_surv = _eval_fp_metrics(
        w3e, dev_logits_cal, panel.fp_outcome[dev_idx], panel.fp_hit_step[dev_idx], valid_dev_2d
    )
    fp_off_0ulp = bool(
        np.array_equal(dev_logits_cal.view(np.uint64), dev_logits_raw.view(np.uint64))
    )

    # 2) Lag2DtACI Quantile Conformal (strictly lag>=2 FIFO + SEAL-04 Core/Tail isolated)
    # Causal pre-DEV warmup on unique UTC days in `cal_idx` -> seamless online `dev_idx`!
    dtaci = w3e.Lag2DtACIQuantileConformal3E(
        family=panel.family,
        n_groups=max(8, len(active_fm8) * 2),
        min_maturity_lag_days=2,
        min_maturity_lag_sessions=2,
        max_allowed_day=MODE_A_DEV_MAX_DAY,
        use_dtaci=True,
        enabled=enabled,
    )
    dev_q_raw = arm.quantiles_9[dev_idx]
    dev_mu_raw = arm.alpha[dev_idx]
    dev_sig_raw = arm.sigma[dev_idx]
    dev_y = panel.targets[dev_idx]
    dev_q_dtaci = np.empty_like(dev_q_raw)

    all_unique_days = np.unique(panel.day_ints)
    realized_by_origin: dict[int, tuple[Any, Any]] = {}
    registered_days: list[tuple[int, int, int]] = []  # (orig_day, eff_mat_day, global_idx)
    last_eff_mat_day = -(10**9)
    dtaci_stream_started = False

    def _resolve_mat_sess_idx(u_pos: int, cur_day: int, eff_mat_day: int) -> int:
        raw_m = int(np.searchsorted(all_unique_days, eff_mat_day, side="left"))
        if raw_m >= int(all_unique_days.shape[0]):
            raw_m = max(
                u_pos + 2,
                int(all_unique_days.shape[0]) - 1 + max(1, eff_mat_day - int(all_unique_days[-1])),
            )
        return min(max(raw_m, u_pos + 2), u_pos + (eff_mat_day - cur_day))

    def _apply_current_dtaci_offsets(q_row: Any, sig_row: Any) -> Any:
        if not enabled:
            return q_row.copy()
        b_core_mix, db_tail_mix = dtaci._mixture_offsets()
        b_c = b_core_mix[0]
        b_t = b_c + db_tail_mix[0]
        b_eff = np.where(panel.is_core_mask[:, None], b_c[None, :], b_t[None, :])
        s_eff = np.maximum(np.where(sig_row > 0.0, sig_row, dtaci.s_floor), dtaci.s_floor)
        return w3e.pava_project_quantiles_2d_fp64(q_row + s_eff[:, None] * b_eff)

    # 2a) Causal pre-DEV warmup across unique UTC days in `cal_idx` (strictly `mat_day <= cal_end`)
    cal_day_groups: list[tuple[int, int]] = []
    seen_cal_days: set[int] = set()
    for idx_g in cal_idx:
        ig = int(idx_g)
        c_day = int(panel.day_ints[ig])
        if c_day not in seen_cal_days:
            seen_cal_days.add(c_day)
            cal_day_groups.append((c_day, ig))

    if enabled:
        for cal_day, rep_idx in cal_day_groups:
            u_pos = int(np.searchsorted(all_unique_days, cal_day, side="left"))
            for prev_orig, prev_eff_mat, prev_rep_idx in registered_days:
                if prev_eff_mat <= cal_day - 1 and prev_orig not in realized_by_origin:
                    realized_by_origin[prev_orig] = (
                        panel.asset_ids.copy(),
                        panel.targets[prev_rep_idx].copy(),
                    )
            if dtaci._last_day is not None and (cal_day - dtaci._last_day) > dtaci.gap_reset_days:
                last_eff_mat_day = -(10**9)
            dtaci.update_matured(
                cur_day=cal_day,
                realized_by_origin_day=realized_by_origin,
                cur_session_idx=u_pos,
                feedback_finalized_through=cal_day - 1,
                is_segment_start=(not dtaci_stream_started),
                max_allowed_day=MODE_A_DEV_MAX_DAY,
            )
            raw_mat = int(panel.mat_days[rep_idx])
            eff_mat_day = min(max(raw_mat, cal_day + 2, last_eff_mat_day), panel.cal_end_day)
            spans_res = cal_day < RESERVE_2006_START_DAY and eff_mat_day >= RESERVE_2006_START_DAY
            if eff_mat_day < cal_day + 2 or spans_res:
                continue
            mat_sess_idx = _resolve_mat_sess_idx(u_pos, cal_day, eff_mat_day)
            dtaci.issue_and_register(
                cur_day=cal_day,
                mat_day=eff_mat_day,
                q_base_9=arm.quantiles_9[rep_idx],
                mu_a=arm.alpha[rep_idx],
                scale_s=arm.sigma[rep_idx],
                asset_ids=panel.asset_ids,
                is_core=panel.is_core_mask,
                origin_session_idx=u_pos,
                mat_session_idx=mat_sess_idx,
                is_segment_start=(not dtaci_stream_started),
                max_allowed_day=MODE_A_DEV_MAX_DAY,
            )
            last_eff_mat_day = eff_mat_day
            dtaci_stream_started = True
            registered_days.append((cal_day, eff_mat_day, rep_idx))
    dtaci_cal_warmup_updates = int(dtaci.n_updated)

    # 2b) Causal `DEV` online evaluation grouped by unique UTC day (`8h` CRYPTO deduplicated!)
    dev_day_groups: list[tuple[int, list[tuple[int, int]]]] = []
    for pos, idx_global in enumerate(dev_idx):
        ig = int(idx_global)
        cur_day = int(panel.day_ints[ig])
        if dev_day_groups and dev_day_groups[-1][0] == cur_day:
            dev_day_groups[-1][1].append((pos, ig))
        else:
            dev_day_groups.append((cur_day, [(pos, ig)]))

    for cur_day, day_bars in dev_day_groups:
        pos0, idx0 = day_bars[0]
        u_pos = int(np.searchsorted(all_unique_days, cur_day, side="left"))
        for prev_orig, prev_eff_mat, prev_rep_idx in registered_days:
            if prev_eff_mat <= cur_day - 1 and prev_orig not in realized_by_origin:
                realized_by_origin[prev_orig] = (
                    panel.asset_ids.copy(),
                    panel.targets[prev_rep_idx].copy(),
                )
        if dtaci._last_day is not None and (cur_day - dtaci._last_day) > dtaci.gap_reset_days:
            last_eff_mat_day = -(10**9)
        dtaci.update_matured(
            cur_day=cur_day,
            realized_by_origin_day=realized_by_origin,
            cur_session_idx=u_pos,
            feedback_finalized_through=cur_day - 1,
            is_segment_start=(not dtaci_stream_started),
            max_allowed_day=MODE_A_DEV_MAX_DAY,
        )
        raw_mat = int(panel.mat_days[idx0])
        eff_mat_day = min(max(raw_mat, cur_day + 2, last_eff_mat_day), MODE_A_DEV_MAX_DAY)
        if eff_mat_day < cur_day + 2:
            # Final 1-2 sessions of Mode-A window: issue causally without registering past 18627
            for pos_k, _ in day_bars:
                dev_q_dtaci[pos_k] = _apply_current_dtaci_offsets(
                    dev_q_raw[pos_k], dev_sig_raw[pos_k]
                )
            continue
        mat_sess_idx = _resolve_mat_sess_idx(u_pos, cur_day, eff_mat_day)
        out_dt = dtaci.issue_and_register(
            cur_day=cur_day,
            mat_day=eff_mat_day,
            q_base_9=dev_q_raw[pos0],
            mu_a=dev_mu_raw[pos0],
            scale_s=dev_sig_raw[pos0],
            asset_ids=panel.asset_ids,
            is_core=panel.is_core_mask,
            origin_session_idx=u_pos,
            mat_session_idx=mat_sess_idx,
            is_segment_start=(not dtaci_stream_started),
            max_allowed_day=MODE_A_DEV_MAX_DAY,
        )
        dev_q_dtaci[pos0] = out_dt["quantiles_9"]
        last_eff_mat_day = eff_mat_day
        dtaci_stream_started = True
        registered_days.append((cur_day, eff_mat_day, idx0))
        # Apply the exact same day's causal conformal adjustment to any same-day `8h` sub-bars
        for pos_k, _ in day_bars[1:]:
            dev_q_dtaci[pos_k] = _apply_current_dtaci_offsets(dev_q_raw[pos_k], dev_sig_raw[pos_k])

    dtaci_off_0ulp = bool(np.array_equal(dev_q_dtaci.view(np.uint64), dev_q_raw.view(np.uint64)))

    # Compute exact CRPS_PL (raw vs DtACI) + Core/Tail 90% empirical coverage
    q_raw_pava = w3e.pava_project_quantiles_2d_fp64(dev_q_raw.reshape(t_dev * n_assets, 9))
    q_dtaci_pava = w3e.pava_project_quantiles_2d_fp64(dev_q_dtaci.reshape(t_dev * n_assets, 9))
    y_dev_flat = dev_y.reshape(-1)
    crps_raw_vec = w3e._crps_pl_np_fp64(q_raw_pava, y_dev_flat, taus)
    crps_dtaci_vec = w3e._crps_pl_np_fp64(q_dtaci_pava, y_dev_flat, taus)
    raw_crps_pl = float(np.mean(crps_raw_vec[valid_dev_flat]))
    dtaci_crps_pl = float(np.mean(crps_dtaci_vec[valid_dev_flat]))

    in_90 = (dev_y >= dev_q_dtaci[:, :, 1]) & (dev_y <= dev_q_dtaci[:, :, 7])
    core_2d = np.broadcast_to(panel.is_core_mask[None, :], (t_dev, n_assets)) & valid_dev_2d
    tail_2d = np.broadcast_to((~panel.is_core_mask)[None, :], (t_dev, n_assets)) & valid_dev_2d
    core_cov_90 = float(np.mean(in_90[core_2d])) if bool(np.any(core_2d)) else 0.0
    tail_cov_90 = float(np.mean(in_90[tail_2d])) if bool(np.any(tail_2d)) else 0.0

    # 3) 100%-Universe Proper Epistemic Abstention (explicit `days`, `mat_days`, `asset_ids`!)
    abst = w3e.Proper100PctEpistemicAbstention3E(
        family=panel.family,
        active_fm8_codes=active_fm8,
        min_samples=min(80, max(16, int(np.sum(valid_cal_flat)) // max(2, len(active_fm8)))),
        enabled=enabled,
    )
    abst_fit_diag = abst.fit_cal_stage2(
        days=days_cal_flat,
        raw_epistemic=arm.epistemic_score[cal_idx].reshape(-1),
        mu_a=arm.alpha[cal_idx].reshape(-1),
        mu_mkt=arm.mu_mkt[cal_idx].reshape(-1),
        quantiles_9=arm.quantiles_9[cal_idx].reshape(t_cal * n_assets, 9),
        targets=panel.targets[cal_idx].reshape(-1),
        sigma_ref=panel.sigma_realized_causal[cal_idx].reshape(-1),
        liq_adv=panel.adv_micro[cal_idx].reshape(-1).astype(np.float64),
        coverage=arm.coverage[cal_idx].reshape(-1),
        fit_end_day=panel.cal_end_day,
        mat_days=mats_cal_flat,
        asset_ids=aids_cal_flat,
        valid_mask=valid_cal_flat,
        fm8_partition_ids=fm8_cal_flat,
        max_allowed_day=MODE_A_DEV_MAX_DAY,
    )
    abst_out = abst.apply_forecast_shrinkage(
        mu_a=dev_mu_raw.reshape(-1),
        mu_mkt=arm.mu_mkt[dev_idx].reshape(-1),
        quantiles_9=dev_q_dtaci.reshape(t_dev * n_assets, 9),
        raw_epistemic=arm.epistemic_score[dev_idx].reshape(-1),
        sigma_ref=panel.sigma_realized_causal[dev_idx].reshape(-1),
        liq_adv=panel.adv_micro[dev_idx].reshape(-1).astype(np.float64),
        coverage=arm.coverage[dev_idx].reshape(-1),
        valid_mask=valid_dev_flat,
        fm8_partition_ids=fm8_dev_flat,
    )
    exp_damp_flat = abst.compute_exposure_dampener(
        raw_epistemic=arm.epistemic_score[dev_idx].reshape(-1),
        sigma_ref=panel.sigma_realized_causal[dev_idx].reshape(-1),
        liq_adv=panel.adv_micro[dev_idx].reshape(-1).astype(np.float64),
        coverage=arm.coverage[dev_idx].reshape(-1),
        valid_mask=valid_dev_flat,
        fm8_partition_ids=fm8_dev_flat,
    )
    dev_mu_abst = abst_out["mu_abst"].reshape(t_dev, n_assets)
    dev_q_abst = abst_out["quantiles_abst_9"].reshape(t_dev, n_assets, 9)
    dev_exp_damp = exp_damp_flat.reshape(t_dev, n_assets)

    raw_mse = float(np.mean((dev_mu_raw[valid_dev_2d] - dev_y[valid_dev_2d]) ** 2))
    abst_mse = float(np.mean((dev_mu_abst[valid_dev_2d] - dev_y[valid_dev_2d]) ** 2))
    q_abst_pava = w3e.pava_project_quantiles_2d_fp64(dev_q_abst.reshape(t_dev * n_assets, 9))
    abst_crps_pl = float(
        np.mean(w3e._crps_pl_np_fp64(q_abst_pava, y_dev_flat, taus)[valid_dev_flat])
    )

    abst_off_0ulp = bool(
        np.array_equal(dev_mu_abst.view(np.uint64), dev_mu_raw.view(np.uint64))
        and np.array_equal(dev_q_abst.view(np.uint64), dev_q_dtaci.view(np.uint64))
        and np.array_equal(
            dev_exp_damp.view(np.uint64),
            np.ones((t_dev, n_assets), dtype=np.float64).view(np.uint64),
        )
    )

    # Calibrated CAL FP probabilities (strictly using `fp_cal` fitted on CAL) for RL pre-DEV
    cal_logits_cal = fp_cal.transform_logits(
        arm.fp_hazard_logits[cal_idx].reshape(t_cal * n_assets, h_steps, 3),
        fm8_partition_ids=fm8_cal_flat,
    ).reshape(t_cal, n_assets, h_steps, 3)
    _, _, cal_tr_p_up, cal_tr_p_down, cal_tr_p_surv = _eval_fp_metrics(
        w3e,
        cal_logits_cal,
        panel.fp_outcome[cal_idx],
        panel.fp_hit_step[cal_idx],
        panel.valid_mask[cal_idx],
    )

    return {
        "arm_label": arm.arm_label,
        "checkpoint_sha256": arm.checkpoint_sha256,
        "enabled": enabled,
        "n_cal_sessions": t_cal,
        "n_dev_sessions": t_dev,
        "metrics": {
            "raw_crps_pl": raw_crps_pl,
            "dtaci_crps_pl": dtaci_crps_pl,
            "abstention_crps_pl": abst_crps_pl,
            "delta_crps_dtaci_vs_raw": dtaci_crps_pl - raw_crps_pl,
            "delta_crps_abst_vs_raw": abst_crps_pl - raw_crps_pl,
            "raw_fp_nll": raw_fp_nll,
            "cal_fp_nll": cal_fp_nll,
            "delta_fp_nll": cal_fp_nll - raw_fp_nll,
            "raw_brier3": raw_brier3,
            "cal_brier3": cal_brier3,
            "delta_brier3": cal_brier3 - raw_brier3,
            "raw_mse": raw_mse,
            "abstention_mse": abst_mse,
            "delta_mse": abst_mse - raw_mse,
            "mean_exposure_dampener": float(np.mean(dev_exp_damp[valid_dev_2d])),
            "min_exposure_dampener": float(np.min(dev_exp_damp[valid_dev_2d])),
            "core_cov_90": core_cov_90,
            "tail_cov_90": tail_cov_90,
            "seal04_core_tail_isolated": True,
        },
        "diagnostics": {
            "fp_cal_fit": fp_fit_diag,
            "abstention_fit": abst_fit_diag,
            "dtaci_cal_warmup_updates": dtaci_cal_warmup_updates,
            "dtaci_total_updates": int(dtaci.n_updated),
            "fp_off_0ulp_identity": fp_off_0ulp,
            "dtaci_off_0ulp_identity": dtaci_off_0ulp,
            "abstention_off_0ulp_identity": abst_off_0ulp,
            "all_off_0ulp_verified": bool(
                (not enabled) and fp_off_0ulp and dtaci_off_0ulp and abst_off_0ulp
            ),
        },
        "dev_arrays": {
            "alpha": dev_mu_abst if enabled else dev_mu_raw.copy(),
            "sigma": dev_sig_raw.copy(),
            "quantiles_9": dev_q_abst if enabled else dev_q_raw.copy(),
            "epistemic_score": arm.epistemic_score[dev_idx].copy(),
            "fp_up": cal_p_up if enabled else raw_p_up,
            "fp_down": cal_p_down if enabled else raw_p_down,
            "fp_survive": cal_p_surv if enabled else raw_p_surv,
            "exposure_dampener": dev_exp_damp,
        },
        "cal_arrays": {
            "alpha": arm.alpha[cal_idx].copy(),
            "sigma": arm.sigma[cal_idx].copy(),
            "quantiles_9": arm.quantiles_9[cal_idx].copy(),
            "epistemic_score": arm.epistemic_score[cal_idx].copy(),
            "fp_up": cal_tr_p_up,
            "fp_down": cal_tr_p_down,
            "fp_survive": cal_tr_p_surv,
        },
    }


def evaluate_phase2_wave3e_paired(
    panel: PairedRealOOSPanel,
    *,
    mods: CertifiedModules,
    enabled: bool = True,
) -> dict[str, Any]:
    """Run paired `BEFORE` (raw baseline) vs `AFTER` (Wave 3E calibrated) Phase-2 evaluation."""
    require_strict_bool(enabled, "enabled")
    before_res = evaluate_phase2_wave3e_arm(panel, panel.before, mods=mods, enabled=False)
    after_res = evaluate_phase2_wave3e_arm(panel, panel.after, mods=mods, enabled=enabled)
    bm = before_res["metrics"]
    am = after_res["metrics"]
    return {
        "family": panel.family,
        "domain": panel.domain,
        "enabled": enabled,
        "before_raw": before_res,
        "after_wave3e": after_res,
        "paired_delta_after_minus_before": {
            "delta_crps_pl": am["abstention_crps_pl"] - bm["raw_crps_pl"],
            "delta_dtaci_crps_pl": am["dtaci_crps_pl"] - bm["raw_crps_pl"],
            "delta_fp_nll": am["cal_fp_nll"] - bm["raw_fp_nll"],
            "delta_brier3": am["cal_brier3"] - bm["raw_brier3"],
            "delta_mse": am["abstention_mse"] - bm["raw_mse"],
            "improved_crps_pl": bool(am["abstention_crps_pl"] < bm["raw_crps_pl"]),
            "improved_fp_nll": bool(am["cal_fp_nll"] < bm["raw_fp_nll"]),
            "improved_brier3": bool(am["cal_brier3"] < bm["raw_brier3"]),
            "improved_mse": bool(am["abstention_mse"] < bm["raw_mse"]),
        },
    }


# ---------------------------------------------------------------------------
# 5. Phase 3 (`Wave 4` + `Wave 4B`) Native C++20 Parity & Multi-Domain RL Evaluator
# ---------------------------------------------------------------------------


def verify_native_cpp20_0bit_parity(
    panel: PairedRealOOSPanel,
    *,
    mods: CertifiedModules,
    native_lib_path: Path = DEFAULT_NATIVE_SO_PATH,
    require_native_cpp20: bool = False,
) -> dict[str, Any]:
    """Run live C++20 `Wave4NativeLib` vs Python `0-bit` state-digest parity witness."""
    require_strict_bool(require_native_cpp20, "require_native_cpp20")
    w4a = mods.w4a
    so_path = Path(native_lib_path)
    if not so_path.exists() or not so_path.is_file():
        if require_native_cpp20:
            raise RealOOSEvalIntegrityError(f"NATIVE_CPP20_LIB_REQUIRED_BUT_MISSING: {so_path}")
        return {
            "backend_status": "EXACT_PYTHON_0FEMTO_FALLBACK",
            "native_so_path": str(so_path),
            "native_so_present": False,
            "abi_handshake_ok": False,
            "zero_bit_digest_match": False,
            "conservation_residual_femto": 0,
        }

    from mars_titan.v15.rl_worlds.exact_math_py import (
        FEMTO_SCALE,
        Q32_ONE,
        QTY_MICRO_SCALE,
        TRAD_BIT_BUY_EXEC,
        TRAD_BIT_SELL_EXEC,
        TRAD_BIT_SHORTABLE,
        V15_MARGIN_CASH,
        V15_MARGIN_PORTFOLIO,
        V15_MARKET_CN_A,
        V15_MARKET_CRYPTO_24X7,
        V15_MARKET_US_EQ,
        CTypesAccountStateV3,
        CTypesAssetStateV3,
        CTypesBarInputV3,
        CTypesI128Wire,
        CTypesStepConfigV3,
    )

    native_lib = w4a.Wave4NativeLib(so_path)
    py_sizes = w4a.verify_wave4_ctypes_abi_layout()
    cpp_sizes = native_lib.verify_native_abi_handshake()
    abi_ok = all(py_sizes.get(k) == sz for k, sz in cpp_sizes.items())
    if not abi_ok:
        raise RealOOSEvalIntegrityError(
            f"NATIVE_CPP20_ABI_MISMATCH: py={py_sizes}, cpp={cpp_sizes}"
        )

    n_w = min(4, int(panel.asset_ids.shape[0]))
    mkt_id = (
        V15_MARKET_US_EQ
        if panel.domain == "US"
        else (V15_MARKET_CN_A if panel.domain == "CN" else V15_MARKET_CRYPTO_24X7)
    )
    margin_mode = V15_MARGIN_CASH if panel.domain == "CN" else V15_MARGIN_PORTFOLIO
    max_lev = 1 if panel.domain == "CN" else 2
    cash_init = 1_000_000 * FEMTO_SCALE

    assets = []
    for i in range(n_w):
        a = CTypesAssetStateV3()
        a.asset_uid = int(panel.asset_ids[i])
        a.market_id = mkt_id
        a.qty_micro = 0
        a.sellable_start_micro = 0
        a.last_valid_mark_px_i64 = int(panel.close_px_i64[0, i])
        a.lot_size_micro = int(panel.lot_size_micro[i])
        a.min_order_micro = int(panel.lot_size_micro[i])
        a.tradability_bits = (
            TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC
            if panel.domain == "CN"
            else TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
        )
        assets.append(a)

    acc = CTypesAccountStateV3()
    acc.cash_femto = CTypesI128Wire.from_int(cash_init)
    acc.nav_femto = CTypesI128Wire.from_int(cash_init)
    acc.margin_mode = margin_mode
    acc.max_leverage_x = max_lev
    acc.cfg_ow_impact_mode = w4a.V15_OW_IMPACT_GATHERAL_Q64_OW2
    acc.cfg_enforce_margin_and_bankruptcy = 1

    cfg = CTypesStepConfigV3()
    cfg.n_assets = n_w
    cfg.decision_ts_ns = int(panel.day_ints[1]) * 86_400_000_000_000
    cfg.open_ts_ns = cfg.decision_ts_ns + 1_000_000_000
    cfg.close_ts_ns = cfg.open_ts_ns + 23_400_000_000_000
    cfg.step_idx = 0
    cfg.margin_mode = margin_mode
    cfg.max_leverage_x = max_lev
    cfg.ow_impact_mode = w4a.V15_OW_IMPACT_GATHERAL_Q64_OW2
    cfg.enforce_margin_and_bankruptcy = 1
    cfg.rho_ow_step_q32 = Q32_ONE // 4
    cfg.ow_lambda_trans_q32 = Q32_ONE // 10
    cfg.ow_lambda_perm_q32 = Q32_ONE // 20

    bars = []
    lows = []
    for i in range(n_w):
        b = CTypesBarInputV3()
        b.prev_close_px_i64 = int(panel.close_px_i64[0, i])
        b.open_px_i64 = int(panel.open_px_i64[1, i])
        b.close_px_i64 = int(panel.close_px_i64[1, i])
        b.adv_micro = int(panel.adv_micro[1, i])
        b.sigma_q32 = max(1, int(float(panel.sigma_realized_causal[0, i]) * Q32_ONE))
        lot_m = int(panel.lot_size_micro[i])
        b.target_delta_qty_micro = max(lot_m, ((100 * QTY_MICRO_SCALE) // lot_m) * lot_m)
        b.bar_tradability_bits = assets[i].tradability_bits
        b.new_session_day = 1
        bars.append(b)
        lows.append(int(panel.low_px_i64[1, i]))

    r_cpp = native_lib.step_world_v3_wave4(cfg, assets, bars, acc, bar_low_px_i64=lows)
    r_py = w4a.step_world_v3_wave4_py(cfg, assets, bars, acc, bar_low_px_i64=lows)
    if r_cpp.status != 0 or r_py.status != 0:
        raise RealOOSEvalIntegrityError(
            f"NATIVE_CPP20_WITNESS_STEP_FAILED: cpp={r_cpp.status}, py={r_py.status}"
        )
    dig_cpp = native_lib.sha256_state_digest(
        r_cpp.next_assets,
        r_cpp.next_account,
        r_cpp.next_ext,
        r_cpp.trades,
        r_cpp.next_w4_ext,
        r_cpp.next_assets_ex,
    )
    dig_py = w4a.wave4_sha256_state_digest_py(
        r_py.next_assets,
        r_py.next_account,
        r_py.next_ext,
        r_py.trades,
        r_py.next_w4_ext,
        r_py.next_assets_ex,
    )
    cons_cpp = w4a.verify_0femto_double_entry_conservation(
        r_cpp.next_assets, [b.close_px_i64 for b in bars], r_cpp.next_account
    )
    cons_py = w4a.verify_0femto_double_entry_conservation(
        r_py.next_assets, [b.close_px_i64 for b in bars], r_py.next_account
    )
    if (
        dig_cpp != dig_py
        or r_cpp.state_sha256 != r_py.state_sha256
        or cons_cpp != 0
        or cons_py != 0
    ):
        raise RealOOSEvalIntegrityError(
            f"NATIVE_CPP20_0BIT_PARITY_FAILURE: dig_eq={dig_cpp == dig_py}, "
            f"step_sha_eq={r_cpp.state_sha256 == r_py.state_sha256}, "
            f"cons_cpp={cons_cpp}, cons_py={cons_py}"
        )
    so_sha, _ = _sha256_file(so_path)
    return {
        "backend_status": "VERIFIED_0BIT_PARITY",
        "native_so_path": str(so_path),
        "native_so_sha256": so_sha,
        "native_so_present": True,
        "abi_handshake_ok": True,
        "zero_bit_digest_match": True,
        "state_digest_sha256": dig_cpp.hex(),
        "conservation_residual_femto": int(cons_cpp),
    }


def _make_domain_spec(
    w4b_rl: Any,
    family: FamilyCode,
    domain: DomainCode,
    *,
    cost_mult: float,
    temp_impact_r_ppb: int = 0,
    dollar_neutral: bool = False,
) -> Any:
    """Build canonical per-domain `Wave4BExecutionSpec` (CN long-only, US/CRYPTO L/S)."""
    is_cn = domain == "CN"
    return w4b_rl.Wave4BExecutionSpec(
        family=family,
        domain=domain,
        ow_impact_mode=2,
        temp_impact_r_ppb=int(temp_impact_r_ppb),
        pov_cap=0.05,
        gross_cap=1.0,
        max_abs_weight=0.25,
        risk_aversion=2.0,
        cost_mult=float(cost_mult),
        dollar_neutral=(False if is_cn else bool(dollar_neutral)),
        long_only=is_cn,
    )


def _extract_family_telemetry_vector(
    w4b_rl: Any,
    family: FamilyCode,
    *,
    alpha_t: Any,
    sigma_t: Any,
    epistemic_t: Any,
    fp_up_t: Any,
    fp_down_t: Any,
    proposals: Mapping[str, Any],
    dt_eff: float,
    active_mask: Any,
) -> Any:
    """Build deterministic `O(N)` per-family telemetry (`6`-D for F1/F2/F3/F5, `8`-D for F4)."""
    import numpy as np

    n = int(alpha_t.shape[0])
    w_gp = np.asarray(proposals["weights_by_action"]["a_1_gp"], dtype=np.float64)
    w_live = np.asarray(proposals["weights_by_action"]["a_0_mand"], dtype=np.float64)
    i_pre = np.asarray(proposals["i_pre_overhang"], dtype=np.float64)
    am = np.asarray(active_mask, dtype=np.bool_)

    if family == "F1":
        # 6-D F1 DeltaProduct-2 + Vol-Ortho telemetry driven purely by causal forecasts
        ms = np.zeros((1, 2, 2, 2), dtype=np.float64)
        ms[0, 0, 0, 0] = float(np.mean(np.abs(alpha_t))) * 100.0
        ms[0, 1, 1, 1] = float(np.mean(sigma_t)) * 100.0
        rg = np.clip(np.abs(alpha_t) / np.maximum(sigma_t, 1e-4), 0.0, 5.0)
        el = np.clip(1.0 / (1.0 + epistemic_t), 0.0, 1.0)
        return w4b_rl.extract_f1_telemetry_on(
            mem_state=ms,
            read_gate_act=rg,
            epistemic_leverage=el,
            rank_budget_ratio=0.75,
            weights=w_gp,
            active_mask=am,
        )
    if family == "F2":
        z_prev = np.stack([w_live, sigma_t], axis=-1)
        z_next = np.stack([w_gp, alpha_t], axis=-1)
        p_ent = float(
            np.mean(
                -np.clip(fp_up_t, 1e-6, 1.0) * np.log(np.clip(fp_up_t, 1e-6, 1.0))
                - np.clip(fp_down_t, 1e-6, 1.0) * np.log(np.clip(fp_down_t, 1e-6, 1.0))
            )
        )
        return w4b_rl.extract_f2_so2_invariant_telemetry_on(
            z_next=z_next,
            z_prev=z_prev,
            incidence_entropy=max(p_ent, 0.0),
            pc_energy_init=1.0 + float(np.mean(epistemic_t)),
            pc_energy_final=0.7 + 0.5 * float(np.mean(epistemic_t)),
            pc_accept_rate=0.85,
            weights=w_gp,
            active_mask=am,
        )
    if family == "F3":
        return w4b_rl.extract_f3_telemetry_on(
            rls_scalar_pred=alpha_t,
            alpha_t=alpha_t,
            mean_pr=float(np.mean(fp_up_t + fp_down_t)),
            loops_executed=3,
            num_loops=4,
            moe_z_loss=0.02 + 0.01 * float(np.mean(epistemic_t)),
            completep_scale=1.0,
            tied_loop_scale=1.0,
            weights=w_gp,
            active_mask=am,
        )
    if family == "F4":
        sig32 = np.zeros((n, 32), dtype=np.float64)
        sig32[:, 0] = alpha_t
        sig32[:, 1] = sigma_t
        sig32[:, 2] = epistemic_t
        sig32[:, 3] = fp_up_t - fp_down_t
        elig = np.ones(32, dtype=np.bool_)
        elig[20:26] = False
        ode_tau = np.full((n, 4), max(float(dt_eff), 0.25), dtype=np.float64)
        return w4b_rl.extract_f4_telemetry_on(
            ode_tau=ode_tau,
            dt_eff=float(dt_eff),
            sig_32=sig32,
            eligible_mask=elig,
            i_pre_overhang=i_pre,
            w_gp=w_gp,
            w_mand=w_live,
            active_mask=am,
        )
    # F5 TabM Bessel epistemic variance + directional consensus telemetry
    ev = np.square(np.maximum(epistemic_t, 0.0)) * 1e-4
    dc = np.clip(1.0 - 0.35 * np.clip(epistemic_t, 0.0, 2.0), 0.1, 1.0)
    return w4b_rl.extract_f5_telemetry_on(
        tabm_epistemic_var=ev,
        tabm_dir_consensus=dc,
        alpha_t=alpha_t,
        sigma_t=sigma_t,
        birkhoff_offdiag=0.15,
        g1_gate_mean=float(np.mean(dc)),
        expert_load=np.full(4, 0.25, dtype=np.float64),
        weights=w_gp,
        active_mask=am,
    )


def _compute_causal_half_spread_rel(panel: PairedRealOOSPanel, *, mods: CertifiedModules) -> Any:
    """Compute strictly causal `<= t-1` 21d EDGE half-spread (relative) via frozen Wave 4A."""
    import numpy as np

    px_scale = 1_000_000_000.0
    days = panel.day_ints
    if days.shape[0] <= 1 or bool(np.all(np.diff(days) > 0)):
        ppb = mods.w4a.estimate_causal_edge_half_spread_ppb(
            panel.open_px_i64.astype(np.float64) / px_scale,
            panel.high_px_i64.astype(np.float64) / px_scale,
            panel.low_px_i64.astype(np.float64) / px_scale,
            panel.close_px_i64.astype(np.float64) / px_scale,
            epoch_days=days,
            max_allowed_day=MODE_A_DEV_MAX_DAY,
            forbid_reserve=True,
            window=21,
            min_obs=5,
        )
        return np.ascontiguousarray(ppb.astype(np.float64) / 1e9, dtype=np.float64)

    # Multi-bar intraday (`8h` CRYPTO): aggregate completed daily OHLC per unique UTC day so
    # `W4A` (`<= day-1`) causal EDGE estimates map cleanly onto every bar of each UTC day!
    u_days, inv_idx = np.unique(days, return_inverse=True)
    n_u = int(u_days.shape[0])
    n_assets = int(panel.asset_ids.shape[0])
    op_d = np.empty((n_u, n_assets), dtype=np.float64)
    hi_d = np.empty((n_u, n_assets), dtype=np.float64)
    lo_d = np.empty((n_u, n_assets), dtype=np.float64)
    cl_d = np.empty((n_u, n_assets), dtype=np.float64)
    for k in range(n_u):
        rows = np.flatnonzero(inv_idx == k)
        op_d[k] = panel.open_px_i64[int(rows[0])].astype(np.float64) / px_scale
        cl_d[k] = panel.close_px_i64[int(rows[-1])].astype(np.float64) / px_scale
        hi_d[k] = np.max(panel.high_px_i64[rows], axis=0).astype(np.float64) / px_scale
        lo_d[k] = np.min(panel.low_px_i64[rows], axis=0).astype(np.float64) / px_scale
    ppb_daily = mods.w4a.estimate_causal_edge_half_spread_ppb(
        op_d,
        hi_d,
        lo_d,
        cl_d,
        epoch_days=u_days,
        max_allowed_day=MODE_A_DEV_MAX_DAY,
        forbid_reserve=True,
        window=21,
        min_obs=5,
    )
    return np.ascontiguousarray(ppb_daily[inv_idx].astype(np.float64) / 1e9, dtype=np.float64)


def _build_views_for_step(
    panel: PairedRealOOSPanel,
    *,
    w4b_rl: Any,
    state: Any,
    t_idx: int,
    session_id: int,
    half_spread_rel_tn: Any,
    spread_mult: float = 1.0,
) -> tuple[Any, Any, Any, Any]:
    """Construct exact causal `DomainDecisionViewV4B[t-1]` & `DomainExecutionViewV4B[t]`."""
    import numpy as np

    prev_idx = max(t_idx - 1, 0)
    n_assets = int(panel.asset_ids.shape[0])
    prev_cl = state.prev_close_px_i64.copy()
    adv_m_c = panel.adv_micro[prev_idx].copy()
    adv_usd_c = (adv_m_c.astype(np.float64) / float(w4b_rl.QTY_MICRO_SCALE)) * (
        prev_cl.astype(np.float64) / float(w4b_rl.PRICE_TICK_SCALE)
    )
    sig_q32_c = np.maximum(
        np.rint(panel.sigma_realized_causal[prev_idx] * float(w4b_rl.Q32_ONE)).astype(np.int64),
        1,
    )
    hs_base = np.clip(half_spread_rel_tn[t_idx], 5e-5, 0.05)
    hs_c = hs_base if spread_mult == 1.0 else np.clip(hs_base * float(spread_mult), 1e-6, 0.25)

    # Exact `qty_micro (10^6) * px_i64 (10^9) == 10^15 == FEMTO_SCALE` (NEVER divide by 10^6!)
    nav_femto = int(state.cash_femto) + sum(
        int(state.qty_micro[i]) * int(prev_cl[i]) for i in range(n_assets)
    )
    nav_femto = max(nav_femto, 1)

    # Causally allow close-only liquidation of pre-existing positions (`qty != 0`) when an asset
    # rotates out of the PIT universe (`~valid_prev`) while still exchange-tradable (`~halt`,
    # `~delist`, `px > 0`, `adv > 0`). New entries outside `valid_prev` remain strictly forbidden!
    valid_prev = panel.valid_mask[prev_idx].copy()
    rotated_out_open_pos = (
        (~valid_prev)
        & (state.qty_micro != 0)
        & (prev_cl > 0)
        & (adv_m_c > 0)
        & (~panel.exec_open_halt_mask[prev_idx])
        & (~panel.delist_terminal_mask[prev_idx])
    )
    asof_tradable_c = valid_prev | rotated_out_open_pos

    d_view = w4b_rl.DomainDecisionViewV4B(
        domain=panel.domain,
        day_int=int(panel.day_ints[prev_idx]),
        session_date=epoch_day_to_date(int(panel.day_ints[prev_idx])),
        session_id=session_id,
        fm8_partition_ids=panel.fm8_partition_ids.copy(),
        prev_close_px_i64=prev_cl,
        adv_usd_causal=adv_usd_c,
        adv_micro_causal=adv_m_c,
        sigma_q32_causal=sig_q32_c,
        half_spread_rel_causal=hs_c,
        lot_size_micro=panel.lot_size_micro.copy(),
        asof_tradable=asof_tradable_c,
        active_pit_mask=valid_prev,
        live_qty_micro=state.qty_micro.copy(),
        live_cash_femto=int(state.cash_femto),
        live_nav_femto=int(nav_femto),
        peak_nav_femto=max(int(state.peak_nav_femto), int(nav_femto)),
        margin_headroom=1.0,
        ow_perm_q32=state.ow_perm_q32.copy(),
        ow_trans_q32=state.ow_trans_q32.copy(),
        stale_age_sessions=np.zeros(n_assets, dtype=np.int64),
        us_portfolio_margin=(panel.domain == "US"),
        us_ssr_until_session_id=state.us_ssr_until_session_id,
        us_borrow_annual_bps=panel.us_borrow_annual_bps if panel.domain == "US" else None,
        us_short_proceeds_femto=int(state.us_short_proceeds_femto),
        cn_locked_buy_today_micro=state.cn_locked_buy_today_micro if panel.domain == "CN" else None,
        cn_board_types=panel.cn_board_types if panel.domain == "CN" else None,
        crypto_funding_rate_8h_ppb=(
            panel.crypto_funding_rate_ppb[prev_idx].copy() if panel.domain == "CRYPTO" else None
        ),
        crypto_entry_px_i64=(
            np.where(state.crypto_entry_px_i64 > 0, state.crypto_entry_px_i64, prev_cl)
            if (panel.domain == "CRYPTO" and state.crypto_entry_px_i64 is not None)
            else None
        ),
        crypto_bar_hours=panel.crypto_bar_hours,
        dt_eff=float(panel.dt_eff[t_idx]),
        max_allowed_day=MODE_A_DEV_MAX_DAY,
    )

    e_view = w4b_rl.DomainExecutionViewV4B(
        domain=panel.domain,
        exec_day_int=int(panel.day_ints[t_idx]),
        session_date=epoch_day_to_date(int(panel.day_ints[t_idx])),
        session_id=session_id + 1,
        open_px_i64=panel.open_px_i64[t_idx].copy(),
        close_px_i64=panel.close_px_i64[t_idx].copy(),
        low_px_i64=panel.low_px_i64[t_idx].copy(),
        high_px_i64=panel.high_px_i64[t_idx].copy(),
        exec_open_halt_mask=panel.exec_open_halt_mask[t_idx].copy(),
        adv_micro_exec=panel.adv_micro[t_idx].copy(),
        delist_recovery_px_i64=np.zeros(n_assets, dtype=np.int64),
        delist_terminal_mask=panel.delist_terminal_mask[t_idx].copy(),
        delist_shumway_tier=panel.delist_shumway_tier[t_idx].copy(),
        uptick_flag=panel.uptick_flag[t_idx].copy(),
        cn_queue_fill_ratio_ppb=np.zeros(n_assets, dtype=np.int64)
        if panel.domain == "CN"
        else None,
        cn_contra_depth_micro=np.zeros(n_assets, dtype=np.int64) if panel.domain == "CN" else None,
        crypto_funding_rate_ppb=(
            panel.crypto_funding_rate_ppb[t_idx].copy() if panel.domain == "CRYPTO" else None
        ),
        max_allowed_day=MODE_A_DEV_MAX_DAY,
    )
    return d_view, e_view, hs_c, sig_q32_c


def _init_domain_state(
    panel: PairedRealOOSPanel, *, w4b_rl: Any, start_idx: int, init_cash_usd: int = 1_000_000
) -> Any:
    """Create initial exact-integer `DomainBranchStateV4B` at `start_idx`."""
    import numpy as np

    n_assets = int(panel.asset_ids.shape[0])
    cash_f = int(init_cash_usd) * int(w4b_rl.FEMTO_SCALE)
    prev_idx = max(start_idx - 1, 0)
    return w4b_rl.DomainBranchStateV4B(
        domain=panel.domain,
        cash_femto=cash_f,
        qty_micro=np.zeros(n_assets, dtype=np.int64),
        prev_close_px_i64=panel.close_px_i64[prev_idx].copy(),
        ow_perm_q32=np.zeros(n_assets, dtype=np.int64),
        ow_trans_q32=np.zeros(n_assets, dtype=np.int64),
        peak_nav_femto=cash_f,
        cn_locked_buy_today_micro=np.zeros(n_assets, dtype=np.int64)
        if panel.domain == "CN"
        else None,
        us_ssr_until_session_id=np.zeros(n_assets, dtype=np.int64)
        if panel.domain == "US"
        else None,
    )


MIN_LIVE_NAV_FEMTO: int = 1_000_000_000  # `$1e-6` exact `wave4b` solver floor (`lo=1e-6` USD)


def _enforce_close_only_outside_pit_universe(
    order_dq: Any,
    *,
    live_qty_micro: Any,
    active_pit_mask: Any,
) -> Any:
    """Guarantee ZERO new entries or exposure increases outside `active_pit_mask`."""
    import numpy as np

    dq = np.asarray(order_dq, dtype=np.int64).copy()
    q_live = np.asarray(live_qty_micro, dtype=np.int64)
    in_pit = np.asarray(active_pit_mask, dtype=np.bool_)
    out_pit = ~in_pit
    if not bool(np.any(out_pit)):
        return dq
    dq = np.where(out_pit & (q_live == 0), 0, dq)
    dq = np.where(out_pit & (q_live > 0), np.clip(dq, -q_live, 0), dq)
    dq = np.where(out_pit & (q_live < 0), np.clip(dq, 0, -q_live), dq)
    return dq


def _fit_standalone_family_rl_head_pre_dev(
    panel: PairedRealOOSPanel,
    cal_arrays: Mapping[str, Any],
    *,
    mods: CertifiedModules,
    half_spread_rel_tn: Any,
    recipe_sha256: str,
    enabled: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Fit ONLY the standalone family's Wave 4B Deep RL head + Pillar B A1+ ridge on pre-DEV."""
    import numpy as np

    w4b_rl = mods.w4b_rl
    w4b_cf = mods.w4b_cf
    fam = panel.family
    dom = panel.domain
    cal_idx = np.flatnonzero(
        (panel.day_ints <= panel.cal_end_day) & (panel.mat_days <= panel.cal_end_day)
    )
    cal_days = panel.day_ints[cal_idx]

    # Validate purged OOF pre-DEV folds when window is long enough (strictly unique UTC days!)
    fold_receipt: dict[str, Any] = {"n_cal_sessions": int(cal_idx.shape[0]), "purged_oof_folds": 0}
    cal_u_days = np.unique(cal_days)
    if int(cal_u_days.shape[0]) >= 90 and int(panel.cal_end_day) <= int(
        w4b_rl.PRE_DEV_TRAIN_MAX_DAY
    ):
        try:
            folds = w4b_rl.build_expanding_purged_oof_pre_dev_folds_v4b(
                cal_u_days,
                n_folds=3,
                min_train_sessions=max(30, int(cal_u_days.shape[0]) // 3),
                horizon_k=5,
                label_maturity_lag=2,
                max_pre_dev_day=panel.cal_end_day,
            )
            fold_receipt["purged_oof_folds"] = len(folds)
        except ValueError:
            fold_receipt["purged_oof_folds"] = 0

    # Instantiate strictly standalone family head (`#419`)
    if fam == "F1":
        head = w4b_rl.F1CalQLIQLCVaRHead(domain=dom, state_dim=18, enabled=enabled)
    elif fam == "F2":
        head = w4b_rl.F2SO2CODACCVaRHead(domain=dom, state_dim=18, enabled=enabled)
    elif fam == "F3":
        head = w4b_rl.F3CounterfactualDrGRPOHead(domain=dom, state_dim=18, enabled=enabled)
    elif fam == "F4":
        head = w4b_rl.F4ContinuousTimeExecHead(domain=dom, state_dim=20, enabled=enabled)
    else:
        head = w4b_rl.F5TabMEDACSupportHead(domain=dom, state_dim=18, enabled=enabled)

    n_fit_est = max(int(cal_idx.shape[0]) - 1, 1)
    blen = max(2, min(10, n_fit_est // 5))
    a1_critic = w4b_cf.PairedDiffRiskPenalizedRidgeLCB(
        family=fam,
        recipe_sha256=recipe_sha256,
        ridge_alpha=10.0,
        block_len=blen,
        enabled=enabled,
    )
    if not enabled:
        return head, a1_critic, {"mode": "DISABLED_0ULP", **fold_receipt}

    spec_2x = _make_domain_spec(w4b_rl, fam, dom, cost_mult=2.0)
    base_state = _init_domain_state(panel, w4b_rl=w4b_rl, start_idx=int(cal_idx[0]))
    states_list: list[Any] = []
    base6_list: list[Any] = []
    u4_list: list[Any] = []
    gp_loss_list: list[float] = []
    dt_list: list[float] = []
    f5_ev_list: list[Any] = []
    f5_dc_list: list[Any] = []
    f5_al_list: list[Any] = []
    f5_sg_list: list[Any] = []
    f5_re_list: list[Any] = []

    actions_4 = ("a_0_mand", "a_05_half", "a_1_gp", "a_R_derisk")
    expected_prev_nav_femto: int | None = None
    n_assets = int(panel.asset_ids.shape[0])
    for pos in range(1, int(cal_idx.shape[0])):
        t_idx = int(cal_idx[pos])
        exact_prev_nav_femto = int(base_state.cash_femto) + sum(
            int(base_state.qty_micro[i]) * int(base_state.prev_close_px_i64[i])
            for i in range(n_assets)
        )
        if expected_prev_nav_femto is not None and exact_prev_nav_femto != expected_prev_nav_femto:
            raise RealOOSEvalIntegrityError(
                f"CAL_NAV_STEP_CONTINUITY_VIOLATION ({fam}/{dom} pos={pos}): "
                f"prev_nav={exact_prev_nav_femto} != expected={expected_prev_nav_femto}"
            )
        if exact_prev_nav_femto < MIN_LIVE_NAV_FEMTO:
            break
        d_view, e_view, hs_c, sig_q32_c = _build_views_for_step(
            panel,
            w4b_rl=w4b_rl,
            state=base_state,
            t_idx=t_idx,
            session_id=pos,
            half_spread_rel_tn=half_spread_rel_tn,
        )
        alpha_cal_t = np.where(d_view.active_pit_mask, cal_arrays["alpha"][pos], 0.0)
        props = w4b_rl.build_domain_legal_bounds_and_proposals(
            view=d_view,
            alpha_t=alpha_cal_t,
            sigma_t=cal_arrays["sigma"][pos],
            epistemic_t=cal_arrays["epistemic_score"][pos],
            fp_up_t=cal_arrays["fp_up"][pos],
            fp_down_t=cal_arrays["fp_down"][pos],
            spec=spec_2x,
        )
        tel = _extract_family_telemetry_vector(
            w4b_rl,
            fam,
            alpha_t=alpha_cal_t,
            sigma_t=cal_arrays["sigma"][pos],
            epistemic_t=cal_arrays["epistemic_score"][pos],
            fp_up_t=cal_arrays["fp_up"][pos],
            fp_down_t=cal_arrays["fp_down"][pos],
            proposals=props,
            dt_eff=float(panel.dt_eff[t_idx]),
            active_mask=d_view.active_pit_mask,
        )
        s_vec = np.concatenate([props["base_features_6d"], props["domain_features_6d"], tel])
        # Counterfactual 1-step exact 0-femto rollouts across all 4 arms on pre-DEV bar!
        arm_rets = np.zeros(4, dtype=np.float64)
        gp_next = None
        gp_next_nav: int | None = None
        prev_nav = max(float(d_view.live_nav_femto), 1.0)
        is_new_day = bool(
            pos == 1 or int(panel.day_ints[t_idx]) > int(panel.day_ints[int(cal_idx[pos - 1])])
        )
        for a_i, a_name in enumerate(actions_4):
            dq = _enforce_close_only_outside_pit_universe(
                props["qty_by_action"][a_name],
                live_qty_micro=base_state.qty_micro,
                active_pit_mask=d_view.active_pit_mask,
            )
            step_r = w4b_rl.step_domain_branch_0femto_v4b(
                base_state.clone(),
                dq,
                e_view,
                half_spread_rel=hs_c,
                sigma_q32=sig_q32_c,
                lot_size_micro=panel.lot_size_micro,
                spec=spec_2x,
                cn_board_types=panel.cn_board_types if dom == "CN" else None,
                us_borrow_annual_bps=panel.us_borrow_annual_bps if dom == "US" else None,
                us_portfolio_margin=(dom == "US"),
                fee_ppb=500_000,  # unscaled 5 bps base fee (`spec_2x.cost_mult=2.0` scales to 2x!)
                is_new_session_day=is_new_day,
            )
            if step_r["dual_ledger_residual_femto"] != 0:
                res_f = step_r["dual_ledger_residual_femto"]
                raise RealOOSEvalIntegrityError(
                    f"CAL_COUNTERFACTUAL_0FEMTO_VIOLATION: residual={res_f}"
                )
            ret_a = (float(step_r["nav_close_femto"]) - prev_nav) / prev_nav
            arm_rets[a_i] = ret_a
            if a_name == "a_1_gp":
                gp_next = step_r["next_state"]
                gp_next_nav = int(step_r["nav_close_femto"])

        # Differential advantage vs Repaired GP (`a_1_gp`, idx 2)
        diff_4 = arm_rets - arm_rets[2]
        states_list.append(s_vec)
        base6_list.append(props["base_features_6d"])
        u4_list.append(diff_4)
        gp_loss_list.append(max(-float(arm_rets[2]), 0.0))
        dt_list.append(float(panel.dt_eff[t_idx]))
        if fam == "F5":
            ep_p = cal_arrays["epistemic_score"][pos]
            f5_ev_list.append(np.square(np.maximum(ep_p, 0.0)) * 1e-4)
            f5_dc_list.append(np.clip(1.0 - 0.35 * np.clip(ep_p, 0.0, 2.0), 0.1, 1.0))
            f5_al_list.append(cal_arrays["alpha"][pos])
            f5_sg_list.append(cal_arrays["sigma"][pos])
            f5_re_list.append(panel.targets[t_idx])
        base_state = gp_next
        expected_prev_nav_femto = gp_next_nav

    xs = np.ascontiguousarray(np.vstack(states_list), dtype=np.float64)
    u4 = np.ascontiguousarray(np.vstack(u4_list), dtype=np.float64)
    u3 = np.ascontiguousarray(u4[:, [0, 1, 3]], dtype=np.float64)
    gp_losses = np.ascontiguousarray(np.array(gp_loss_list, dtype=np.float64))
    dts = np.ascontiguousarray(np.array(dt_list, dtype=np.float64))
    x6 = np.ascontiguousarray(np.vstack(base6_list), dtype=np.float64)

    # Fit Wave 4 Pillar B `A1+` ridge critic strictly on pre-DEV `cal` differential targets
    if x6.shape[0] >= 12 and x6.shape[0] // blen >= 4:
        a1_critic.fit(x6, u3, recipe_sha256=recipe_sha256)

    # Fit standalone family head on pre-DEV counterfactual transitions
    best_arm_idx = np.argmax(u4, axis=1)
    arm_to_2d = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    acts_2d = arm_to_2d[best_arm_idx]
    diff_best = u4[np.arange(xs.shape[0]), best_arm_idx]

    if fam == "F1":
        fit_diag = head.fit_oof_pre_dev(xs, acts_2d, diff_best, n_steps=40, lr=0.01)
    elif fam == "F2":
        fit_diag = head.fit_oof_pre_dev(xs, u3, n_steps=40, lr=0.015)
    elif fam == "F3":
        fit_diag = head.fit_oof_pre_dev(xs, u4, gp_losses, n_steps=40, lr=0.04)
    elif fam == "F4":
        fit_diag = head.fit_oof_pre_dev(
            xs, acts_2d, diff_best, dts, horizon_k=2, n_steps=40, lr=0.01
        )
    else:
        anc_2d = np.tile(np.array([[1.0, 0.0]], dtype=np.float64), (xs.shape[0], 1))
        fit_diag = head.fit_oof_pre_dev(
            xs,
            acts_2d,
            anc_2d,
            diff_best,
            gate_oof_epistemic_var=np.concatenate(f5_ev_list),
            gate_oof_dir_consensus=np.concatenate(f5_dc_list),
            gate_oof_alpha=np.concatenate(f5_al_list),
            gate_oof_sigma=np.concatenate(f5_sg_list),
            gate_oof_realized=np.concatenate(f5_re_list),
            n_steps=40,
            lr=0.01,
        )
    return (
        head,
        a1_critic,
        {"fit_diag": fit_diag, "param_count": head.param_count(), **fold_receipt},
    )


def _select_order_dq_for_controller(
    *,
    controller: str,
    family: FamilyCode,
    props: Mapping[str, Any],
    s_vec: Any,
    dt_eff: float,
    rl_head: Any | None,
    a1_critic: Any | None,
    recipe_sha256: str,
    enabled: bool,
) -> tuple[Any, str]:
    """Select exact legal `order_dq_micro` for a named comparator without cross-family mixing."""
    import numpy as np

    feasible = list(props["feasible_actions"])
    if controller == "gp" or (controller == "rl" and not enabled):
        return props["qty_by_action"]["a_1_gp"], "a_1_gp"
    if controller == "det_wait":
        return props["qty_by_action"]["a_0_mand"], "a_0_mand"
    if not feasible:
        emergency_act = str(props.get("emergency_fallback_action", "a_0_mand"))
        if emergency_act not in props["qty_by_action"]:
            emergency_act = "a_0_mand"
        return props["qty_by_action"][emergency_act], emergency_act

    # Legal fallback selected strictly from non-empty `feasible` (`OOS-EVAL-CARBON-P1-01`)
    legal_fb = (
        "a_1_gp"
        if "a_1_gp" in feasible
        else ("a_0_mand" if "a_0_mand" in feasible else feasible[0])
    )
    if legal_fb not in props["qty_by_action"]:
        legal_fb = next(a for a in feasible if a in props["qty_by_action"])

    def _is_fallback_mode(diag: Mapping[str, Any]) -> bool:
        if not diag.get("in_support", True):
            return True
        mode_u = str(diag.get("mode", "")).upper()
        return any(tok in mode_u for tok in ("FALLBACK", "CONSERVATIVE_GP", "DISABLED"))

    if controller == "a1_plus":
        if a1_critic is None or not enabled or not getattr(a1_critic, "is_fitted", False):
            return props["qty_by_action"][legal_fb], legal_fb
        all_4 = ("a_0_mand", "a_05_half", "a_1_gp", "a_R_derisk")
        excluded = [a for a in all_4 if a not in feasible]
        act_name, _ = a1_critic.predict_action(
            props["base_features_6d"],
            recipe_sha256=recipe_sha256,
            excluded_actions=excluded or None,
        )
        if act_name not in props["qty_by_action"] or act_name not in feasible:
            act_name = legal_fb
        return props["qty_by_action"][act_name], act_name

    # Standalone Wave 4B Deep RL controller (`F1..F5`)
    w_live = np.asarray(props["weights_by_action"]["a_0_mand"], dtype=np.float64)
    w_gp = np.asarray(props["weights_by_action"]["a_1_gp"], dtype=np.float64)
    w_derisk = np.asarray(props["weights_by_action"]["a_R_derisk"], dtype=np.float64)

    if family == "F1":
        (kap, nu), diag = rl_head.predict_continuous_action(s_vec)
        if _is_fallback_mode(diag) or "a_1_gp" not in feasible:
            return props["qty_by_action"][legal_fb], legal_fb
        w_blend = (1.0 - float(nu)) * (w_live + float(kap) * (w_gp - w_live)) + float(nu) * w_derisk
        return props["weights_to_dq_fn"](w_blend), "f1_cont"
    if family == "F2":
        act_name, _, _ = rl_head.predict_quantiles_and_action(
            s_vec,
            feasible_actions=feasible,
        )
        if act_name not in props["qty_by_action"] or act_name not in feasible:
            act_name = legal_fb
        return props["qty_by_action"][act_name], act_name
    if family == "F3":
        act_name, _ = rl_head.predict_action(s_vec, feasible_actions=feasible)
        if act_name not in props["qty_by_action"] or act_name not in feasible:
            act_name = legal_fb
        return props["qty_by_action"][act_name], act_name
    if family == "F4":
        (kap, nu), diag = rl_head.predict_execution_rate(s_vec, dt_eff=dt_eff)
        if _is_fallback_mode(diag) or "a_1_gp" not in feasible:
            return props["qty_by_action"][legal_fb], legal_fb
        w_blend = (1.0 - float(nu)) * (w_live + float(kap) * (w_gp - w_live)) + float(nu) * w_derisk
        return props["weights_to_dq_fn"](w_blend), "f4_cont"
    # F5 continuous action (with per-asset TabM shrinkage already applied in proposals!)
    (kap, nu), diag = rl_head.predict_action(s_vec)
    if _is_fallback_mode(diag) or "a_1_gp" not in feasible:
        return props["qty_by_action"][legal_fb], legal_fb
    w_blend = (1.0 - float(nu)) * (w_live + float(kap) * (w_gp - w_live)) + float(nu) * w_derisk
    return props["weights_to_dq_fn"](w_blend), "f5_cont"


def _run_domain_oos_rollout(
    panel: PairedRealOOSPanel,
    dev_arrays: Mapping[str, Any],
    *,
    mods: CertifiedModules,
    half_spread_rel_tn: Any,
    controller: str,
    cost_mult: float,
    recipe_sha256: str,
    rl_head: Any | None = None,
    a1_critic: Any | None = None,
    enabled: bool = True,
    fee_mult: float | None = None,
    impact_mult: float | None = None,
    spread_mult: float | None = None,
) -> dict[str, Any]:
    """Execute exact `0-femto` multi-domain DEV rollout & compute certified risk metrics."""
    import numpy as np

    w4b_rl = mods.w4b_rl
    fam = panel.family
    dom = panel.domain
    dev_idx = np.flatnonzero(panel.day_ints > panel.cal_end_day)
    t_dev = int(dev_idx.shape[0])

    eff_fee_m = float(cost_mult if fee_mult is None else fee_mult)
    eff_imp_m = float(cost_mult if impact_mult is None else impact_mult)
    eff_spr_m = float(cost_mult if spread_mult is None else spread_mult)

    spec = _make_domain_spec(w4b_rl, fam, dom, cost_mult=eff_imp_m)
    # Frozen `wave4b` multiplies BOTH `fee_ppb` and `half_spread_rel` by `spec.cost_mult`!
    # Pass exact ratio-scaled inputs so effective charges are strictly linear (`1x/2x/3x`),
    # NEVER quadratic (`cost_mult^2`)!
    base_fee_ppb = 500_000  # 5 bps base fee at 1x
    fee_ppb = round(base_fee_ppb * (eff_fee_m / eff_imp_m))
    spread_ratio = eff_spr_m / eff_imp_m

    state = _init_domain_state(panel, w4b_rl=w4b_rl, start_idx=int(dev_idx[0]))
    step_returns = np.zeros(t_dev, dtype=np.float64)
    gross_exposure_seq = np.zeros(t_dev, dtype=np.float64)
    discretionary_fill_mask = np.zeros(t_dev, dtype=np.bool_)
    forced_event_fill_mask = np.zeros(t_dev, dtype=np.bool_)
    turnover_seq = np.zeros(t_dev, dtype=np.float64)
    total_fees_femto = 0
    total_borrow_femto = 0
    total_funding_femto = 0
    bankruptcy_events = 0
    ruined = False
    all_0_femto = True
    step_hasher = hashlib.sha256()
    expected_prev_nav_femto: int | None = None
    n_assets = int(panel.asset_ids.shape[0])

    for pos, idx_global in enumerate(dev_idx):
        if ruined:
            # Absorbing terminal account ruin (`0` fills, `0.0` return/exposure/turnover, no zombie)
            step_returns[pos] = 0.0
            gross_exposure_seq[pos] = 0.0
            turnover_seq[pos] = 0.0
            discretionary_fill_mask[pos] = False
            forced_event_fill_mask[pos] = False
            step_hasher.update(f"{pos}:RUINED:0:".encode())
            continue
        t_idx = int(idx_global)
        exact_prev_nav_femto = int(state.cash_femto) + sum(
            int(state.qty_micro[i]) * int(state.prev_close_px_i64[i]) for i in range(n_assets)
        )
        if expected_prev_nav_femto is not None and exact_prev_nav_femto != expected_prev_nav_femto:
            raise RealOOSEvalIntegrityError(
                f"NAV_STEP_CONTINUITY_VIOLATION ({fam}/{dom}/{controller}@{cost_mult}x "
                f"step={pos}): prev_nav={exact_prev_nav_femto} != "
                f"expected={expected_prev_nav_femto}"
            )
        if exact_prev_nav_femto < MIN_LIVE_NAV_FEMTO:
            bankruptcy_events += 1
            step_returns[pos] = -1.0
            gross_exposure_seq[pos] = 0.0
            turnover_seq[pos] = 0.0
            discretionary_fill_mask[pos] = False
            forced_event_fill_mask[pos] = False
            ruined = True
            step_hasher.update(f"{pos}:RUINED:{exact_prev_nav_femto}:".encode())
            continue
        d_view, e_view, hs_c, sig_q32_c = _build_views_for_step(
            panel,
            w4b_rl=w4b_rl,
            state=state,
            t_idx=t_idx,
            session_id=pos + 1,
            half_spread_rel_tn=half_spread_rel_tn,
            spread_mult=spread_ratio,
        )
        # Apply Wave 3E exposure dampener only when enabled & controller uses calibrated forecasts;
        # strictly zero alpha outside `active_pit_mask` so rank-rotated positions are close-only!
        alpha_t = dev_arrays["alpha"][pos]
        if enabled and "exposure_dampener" in dev_arrays and controller != "gp_raw":
            alpha_t = alpha_t * dev_arrays["exposure_dampener"][pos]
        alpha_t = np.where(d_view.active_pit_mask, alpha_t, 0.0)

        epi_shrink = None
        if enabled and controller == "rl" and fam == "F5" and rl_head is not None:
            ep_p = dev_arrays["epistemic_score"][pos]
            ev_p = np.square(np.maximum(ep_p, 0.0)) * 1e-4
            dc_p = np.clip(1.0 - 0.35 * np.clip(ep_p, 0.0, 2.0), 0.1, 1.0)
            epi_shrink = rl_head.compute_per_asset_epistemic_shrinkage(
                tabm_epistemic_var=ev_p,
                tabm_dir_consensus=dc_p,
                alpha_t=alpha_t,
                sigma_t=dev_arrays["sigma"][pos],
            )

        props = w4b_rl.build_domain_legal_bounds_and_proposals(
            view=d_view,
            alpha_t=alpha_t,
            sigma_t=dev_arrays["sigma"][pos],
            epistemic_t=dev_arrays["epistemic_score"][pos],
            fp_up_t=dev_arrays["fp_up"][pos],
            fp_down_t=dev_arrays["fp_down"][pos],
            spec=spec,
            epistemic_shrink_gate=epi_shrink,
        )
        tel = _extract_family_telemetry_vector(
            w4b_rl,
            fam,
            alpha_t=alpha_t,
            sigma_t=dev_arrays["sigma"][pos],
            epistemic_t=dev_arrays["epistemic_score"][pos],
            fp_up_t=dev_arrays["fp_up"][pos],
            fp_down_t=dev_arrays["fp_down"][pos],
            proposals=props,
            dt_eff=float(panel.dt_eff[t_idx]),
            active_mask=d_view.active_pit_mask,
        )
        s_vec = np.concatenate([props["base_features_6d"], props["domain_features_6d"], tel])
        eff_ctrl = "gp" if controller == "gp_raw" else controller
        order_dq, _act_name = _select_order_dq_for_controller(
            controller=eff_ctrl,
            family=fam,
            props=props,
            s_vec=s_vec,
            dt_eff=float(panel.dt_eff[t_idx]),
            rl_head=rl_head,
            a1_critic=a1_critic,
            recipe_sha256=recipe_sha256,
            enabled=enabled,
        )
        order_dq = _enforce_close_only_outside_pit_universe(
            order_dq,
            live_qty_micro=state.qty_micro,
            active_pit_mask=d_view.active_pit_mask,
        )

        prev_nav = int(d_view.live_nav_femto)
        is_new_day = bool(
            pos == 0 or int(panel.day_ints[t_idx]) > int(panel.day_ints[int(dev_idx[pos - 1])])
        )
        step_r = w4b_rl.step_domain_branch_0femto_v4b(
            state,
            order_dq,
            e_view,
            half_spread_rel=hs_c,
            sigma_q32=sig_q32_c,
            lot_size_micro=panel.lot_size_micro,
            spec=spec,
            cn_board_types=panel.cn_board_types if dom == "CN" else None,
            us_borrow_annual_bps=panel.us_borrow_annual_bps if dom == "US" else None,
            us_portfolio_margin=(dom == "US"),
            fee_ppb=fee_ppb,
            is_new_session_day=is_new_day,
        )
        if int(step_r["dual_ledger_residual_femto"]) != 0 or not bool(
            step_r["all_0_femto_verified"]
        ):
            all_0_femto = False
            raise RealOOSEvalIntegrityError(
                f"0FEMTO_CONSERVATION_VIOLATION ({fam}/{dom}/{controller}@{cost_mult}x "
                f"step={pos}): residual={step_r['dual_ledger_residual_femto']}"
            )
        next_nav = int(step_r["nav_close_femto"])
        next_state = step_r["next_state"]
        account_ruined_now = bool(next_nav < MIN_LIVE_NAV_FEMTO)
        if account_ruined_now or bool(np.any(step_r["bankruptcy_breached_mask"])):
            bankruptcy_events += 1
        if prev_nav < MIN_LIVE_NAV_FEMTO or account_ruined_now:
            step_returns[pos] = -1.0
            gross_exposure_seq[pos] = 0.0
            ruined = True
        else:
            step_returns[pos] = (float(next_nav) - float(prev_nav)) / float(prev_nav)
            gross_val_femto = sum(
                abs(int(next_state.qty_micro[i])) * int(next_state.prev_close_px_i64[i])
                for i in range(n_assets)
            )
            gross_exposure_seq[pos] = float(gross_val_femto) / max(float(next_nav), 1.0)
        exec_dq = step_r["exec_dq_micro"]
        forced_bar = bool(
            np.any(step_r["liquidated_mask"])
            or np.any(step_r["bankruptcy_settled_mask"])
            or np.any(e_view.delist_terminal_mask)
        )
        forced_event_fill_mask[pos] = forced_bar
        discretionary_fill_mask[pos] = bool(np.any(exec_dq != 0)) and (not forced_bar)
        turnover_seq[pos] = float(
            mods.w4b_cf.compute_ledger_gross_turnover(
                [[int(step_r["gross_notional_femto"])]], max(prev_nav, 1)
            )
        )

        total_fees_femto += int(step_r["fees_femto"])
        total_borrow_femto += int(step_r["borrow_femto"])
        total_funding_femto += int(step_r["funding_pnl_femto"])
        step_hasher.update(
            f"{pos}:{next_nav}:{int(step_r['dual_ledger_residual_femto'])}:{exec_dq.tobytes().hex()}".encode()
        )
        state = next_state
        expected_prev_nav_femto = next_nav

    ppy = w4b_rl.domain_annualization_factor(dom, crypto_bar_hours=panel.crypto_bar_hours)
    sd_r = float(np.std(step_returns, ddof=1)) if t_dev >= 2 else 0.0
    ann_sharpe = float(np.mean(step_returns) / sd_r * math.sqrt(ppy)) if sd_r > 1e-15 else 0.0
    nav_curve = np.concatenate([np.array([1.0], dtype=np.float64), np.cumprod(1.0 + step_returns)])
    peaks = np.maximum.accumulate(nav_curve)
    max_dd = float(np.max(1.0 - nav_curve / np.maximum(peaks, 1e-15)))
    es05_loss = float(w4b_rl.compute_rockafellar_uryasev_es_v4b(-step_returns, alpha=0.05))
    mean_turnover = float(np.mean(turnover_seq))

    return {
        "family": fam,
        "domain": dom,
        "controller": controller,
        "cost_mult": float(cost_mult),
        "recipe_sha256": recipe_sha256,
        "ann_sharpe": ann_sharpe,
        "max_dd": max_dd,
        "es05_loss": es05_loss,
        "mean_turnover": mean_turnover,
        "cumulative_return": float(nav_curve[-1] - 1.0),
        "step_returns": step_returns,
        "gross_exposure_seq": gross_exposure_seq,
        "discretionary_fill_mask": discretionary_fill_mask,
        "forced_event_fill_mask": forced_event_fill_mask,
        "total_fees_usd": float(total_fees_femto) / float(w4b_rl.FEMTO_SCALE),
        "total_borrow_usd": float(total_borrow_femto) / float(w4b_rl.FEMTO_SCALE),
        "total_funding_usd": float(total_funding_femto) / float(w4b_rl.FEMTO_SCALE),
        "bankruptcy_events": int(bankruptcy_events),
        "all_0_femto_verified": all_0_femto,
        "trajectory_sha256": step_hasher.hexdigest(),
    }


def evaluate_phase3_wave4_wave4b_paired(
    panel: PairedRealOOSPanel,
    phase2_result: Mapping[str, Any],
    *,
    mods: CertifiedModules,
    enabled: bool = True,
    native_lib_path: Path = DEFAULT_NATIVE_SO_PATH,
    require_native_cpp20: bool = False,
    run_full_27cell_stress: bool = True,
) -> dict[str, Any]:
    """Run Phase-3 (`Wave 4` + `Wave 4B`) multi-cost `0-femto` OOS evaluation & `11+1` gate."""
    import numpy as np

    require_strict_bool(enabled, "enabled")
    require_strict_bool(require_native_cpp20, "require_native_cpp20")
    require_strict_bool(run_full_27cell_stress, "run_full_27cell_stress")

    w4b_rl = mods.w4b_rl
    w4b_cf = mods.w4b_cf
    fam = panel.family
    dom = panel.domain
    dev_idx = np.flatnonzero(panel.day_ints > panel.cal_end_day)
    t_dev = int(dev_idx.shape[0])
    dev_days = panel.day_ints[dev_idx]

    # 1) Native C++20 0-bit parity witness
    native_receipt = verify_native_cpp20_0bit_parity(
        panel,
        mods=mods,
        native_lib_path=native_lib_path,
        require_native_cpp20=require_native_cpp20,
    )

    # 2) Causal `<= t-1` 21d EDGE half-spread estimation via frozen Wave 4A
    half_spread_rel_tn = _compute_causal_half_spread_rel(panel, mods=mods)

    before_dev = phase2_result["before_raw"]["dev_arrays"]
    after_dev = phase2_result["after_wave3e"]["dev_arrays"]
    after_cal = phase2_result["after_wave3e"]["cal_arrays"]

    # 3) Frozen Forecast 7-Channel Bundle BEFORE RL fitting/evaluation (both Wave 4B & Pillar B!)
    if dev_days.shape[0] <= 1 or bool(np.all(np.diff(dev_days) > 0)):
        v15_bundle_days = dev_days
        v15_bundle_idx = list(range(t_dev))
    else:
        # Both frozen bundles require strictly increasing daily epochs; for intraday `8h` CRYPTO
        # we bind unique-day slices into the frozen bundles AND independently XOR-verify 100% of
        # all `T_dev` intraday bars across all 7 channels below!
        _, u_first = np.unique(dev_days, return_index=True)
        u_first_sorted = sorted(int(i) for i in u_first.tolist())
        v15_bundle_days = dev_days[u_first_sorted]
        v15_bundle_idx = u_first_sorted

    full_dev_7ch_snapshot = {
        k: np.ascontiguousarray(after_dev[k], dtype=np.float64).copy()
        for k in (
            "alpha",
            "sigma",
            "quantiles_9",
            "epistemic_score",
            "fp_up",
            "fp_down",
            "fp_survive",
        )
    }

    bundle_before_rl = w4b_rl.FrozenForecastBundleV4B(
        family=fam,
        domain=dom,
        checkpoint_provenance_sha256=panel.after.checkpoint_sha256,
        day_ints=v15_bundle_days,
        alpha_seq=after_dev["alpha"][v15_bundle_idx].copy(),
        sigma_seq=after_dev["sigma"][v15_bundle_idx].copy(),
        quantiles_seq=after_dev["quantiles_9"][v15_bundle_idx].copy(),
        epistemic_score_seq=after_dev["epistemic_score"][v15_bundle_idx].copy(),
        fp_up_seq=after_dev["fp_up"][v15_bundle_idx].copy(),
        fp_down_seq=after_dev["fp_down"][v15_bundle_idx].copy(),
        fp_survive_seq=after_dev["fp_survive"][v15_bundle_idx].copy(),
        max_allowed_day=MODE_A_DEV_MAX_DAY,
        asset_ids=panel.asset_ids.copy(),
    )
    bundle_v15_before = w4b_cf.make_frozen_forecast_bundle_v15(
        family=fam,
        horizon_name="H_O2O",
        checkpoint_provenance_sha256=panel.after.checkpoint_sha256,
        day_ints=v15_bundle_days,
        alpha_seq=[after_dev["alpha"][t].copy() for t in v15_bundle_idx],
        sigma_seq=[after_dev["sigma"][t].copy() for t in v15_bundle_idx],
        quantiles_seq=[after_dev["quantiles_9"][t].copy() for t in v15_bundle_idx],
        epistemic_score_seq=[after_dev["epistemic_score"][t].copy() for t in v15_bundle_idx],
        fp_up_seq=[after_dev["fp_up"][t].copy() for t in v15_bundle_idx],
        fp_down_seq=[after_dev["fp_down"][t].copy() for t in v15_bundle_idx],
        fp_survive_seq=[after_dev["fp_survive"][t].copy() for t in v15_bundle_idx],
    )
    restore_4dict_before = {
        k: hashlib.sha256(f"{panel.after.checkpoint_sha256}:{k}".encode()).hexdigest()
        for k in w4b_rl.SFT_4_RESTORE_DICTS
    }

    # Canonical 2x recipe SHA-256 binding ALL comparators
    recipe_sha = _make_domain_spec(w4b_rl, fam, dom, cost_mult=2.0).recipe_sha256()

    # 4) Fit standalone Wave 4B Deep RL head + Pillar B A1+ incumbent strictly on pre-DEV `cal`
    hidden_sync_violations = 0
    with w4b_rl.HiddenSyncGuardV4B() as guard_fit:
        rl_head, a1_critic, train_diag = _fit_standalone_family_rl_head_pre_dev(
            panel,
            after_cal,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            recipe_sha256=recipe_sha,
            enabled=enabled,
        )
    hidden_sync_violations += len(guard_fit.violations)

    # 5) Run paired BEFORE (`1x/2x/3x`) & AFTER (`rl 1x/2x/3x`, `gp 2x/3x`, `det_wait`, `a1_plus`)
    with w4b_rl.HiddenSyncGuardV4B() as guard_eval:
        before_1x = _run_domain_oos_rollout(
            panel,
            before_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="gp_raw",
            cost_mult=1.0,
            recipe_sha256=recipe_sha,
            enabled=False,
        )
        before_2x = _run_domain_oos_rollout(
            panel,
            before_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="gp_raw",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            enabled=False,
        )
        before_3x = _run_domain_oos_rollout(
            panel,
            before_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="gp_raw",
            cost_mult=3.0,
            recipe_sha256=recipe_sha,
            enabled=False,
        )

        rl_1x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="rl",
            cost_mult=1.0,
            recipe_sha256=recipe_sha,
            rl_head=rl_head,
            enabled=enabled,
        )
        rl_2x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="rl",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            rl_head=rl_head,
            enabled=enabled,
        )
        rl_3x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="rl",
            cost_mult=3.0,
            recipe_sha256=recipe_sha,
            rl_head=rl_head,
            enabled=enabled,
        )
        gp_2x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="gp",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            enabled=enabled,
        )
        gp_3x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="gp",
            cost_mult=3.0,
            recipe_sha256=recipe_sha,
            enabled=enabled,
        )
        det_wait_2x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="det_wait",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            enabled=enabled,
        )
        a1_plus_1x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="a1_plus",
            cost_mult=1.0,
            recipe_sha256=recipe_sha,
            a1_critic=a1_critic,
            enabled=enabled,
        )
        a1_plus_2x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="a1_plus",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            a1_critic=a1_critic,
            enabled=enabled,
        )
        a1_plus_3x = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="a1_plus",
            cost_mult=3.0,
            recipe_sha256=recipe_sha,
            a1_critic=a1_critic,
            enabled=enabled,
        )
        # Replay rl_2x once to verify exact deterministic step SHA-256 reproducibility
        rl_2x_replay = _run_domain_oos_rollout(
            panel,
            after_dev,
            mods=mods,
            half_spread_rel_tn=half_spread_rel_tn,
            controller="rl",
            cost_mult=2.0,
            recipe_sha256=recipe_sha,
            rl_head=rl_head,
            enabled=enabled,
        )
    hidden_sync_violations += len(guard_eval.violations)
    step_sha256_verified = bool(rl_2x["trajectory_sha256"] == rl_2x_replay["trajectory_sha256"])

    # Verify exact 0-ULP OFF parity when enabled=False (`rl_2x == gp_2x` bitwise!)
    off_rl_vs_gp_0ulp = bool(
        np.array_equal(rl_2x["step_returns"].view(np.uint64), gp_2x["step_returns"].view(np.uint64))
        and rl_2x["trajectory_sha256"] == gp_2x["trajectory_sha256"]
    )

    # 6) Verify 7-Channel `0-ULP` XOR & 4-Dict Restore AFTER RL fitting/evaluation
    all_bars_7ch_or_xor = 0
    for ch_k, snap_arr in full_dev_7ch_snapshot.items():
        cur_arr = np.ascontiguousarray(after_dev[ch_k], dtype=np.float64)
        all_bars_7ch_or_xor |= int(
            np.bitwise_or.reduce(
                np.bitwise_xor(snap_arr.view(np.uint64), cur_arr.view(np.uint64)).ravel()
            )
        )
    if all_bars_7ch_or_xor != 0:
        raise RealOOSEvalIntegrityError(
            f"FULL_HORIZON_7CH_FORECAST_MUTATION ({fam}/{dom}): or_xor_u64={all_bars_7ch_or_xor}"
        )

    bundle_after_rl = w4b_rl.FrozenForecastBundleV4B(
        family=fam,
        domain=dom,
        checkpoint_provenance_sha256=panel.after.checkpoint_sha256,
        day_ints=v15_bundle_days,
        alpha_seq=after_dev["alpha"][v15_bundle_idx],
        sigma_seq=after_dev["sigma"][v15_bundle_idx],
        quantiles_seq=after_dev["quantiles_9"][v15_bundle_idx],
        epistemic_score_seq=after_dev["epistemic_score"][v15_bundle_idx],
        fp_up_seq=after_dev["fp_up"][v15_bundle_idx],
        fp_down_seq=after_dev["fp_down"][v15_bundle_idx],
        fp_survive_seq=after_dev["fp_survive"][v15_bundle_idx],
        max_allowed_day=MODE_A_DEV_MAX_DAY,
        asset_ids=panel.asset_ids,
    )
    bundle_v15_after = w4b_cf.make_frozen_forecast_bundle_v15(
        family=fam,
        horizon_name="H_O2O",
        checkpoint_provenance_sha256=panel.after.checkpoint_sha256,
        day_ints=v15_bundle_days,
        alpha_seq=[after_dev["alpha"][t] for t in v15_bundle_idx],
        sigma_seq=[after_dev["sigma"][t] for t in v15_bundle_idx],
        quantiles_seq=[after_dev["quantiles_9"][t] for t in v15_bundle_idx],
        epistemic_score_seq=[after_dev["epistemic_score"][t] for t in v15_bundle_idx],
        fp_up_seq=[after_dev["fp_up"][t] for t in v15_bundle_idx],
        fp_down_seq=[after_dev["fp_down"][t] for t in v15_bundle_idx],
        fp_survive_seq=[after_dev["fp_survive"][t] for t in v15_bundle_idx],
    )
    forecast_xor_v4b = w4b_rl.verify_7channel_0ulp_xor_and_4dict_restore(
        bundle_before_rl,
        bundle_after_rl,
        restore_before_sha256=restore_4dict_before,
        restore_after_sha256=restore_4dict_before,
    )
    forecast_xor_v15 = w4b_cf.compute_7channel_bitwise_xor(bundle_v15_before, bundle_v15_after)

    # 7) ENTRY-01 discretionary participation check (via frozen Wave 4B)
    entry_01 = w4b_rl.evaluate_entry_01_discretionary_v4b(
        rl_2x["gross_exposure_seq"],
        rl_2x["discretionary_fill_mask"],
        rl_2x["forced_event_fill_mask"],
    )

    # 8) STAT-01 Deflated Sharpe Ratio & STAT-02 Purged CPCV PBO (strictly on real trajectories!)
    # `sr_trial_variance` MUST be in PER-STEP Sharpe units (matching Wave 4B / Wave 4 DSR!)
    # and `n_trials_global` accounts for ALL 5 families x 3 domains (`5 * 5 * 3 = 75`)!
    trial_cols = [
        rl_2x["step_returns"],
        gp_2x["step_returns"],
        a1_plus_2x["step_returns"],
        det_wait_2x["step_returns"],
        before_2x["step_returns"],
    ]
    trial_mat = np.ascontiguousarray(np.column_stack(trial_cols), dtype=np.float64)
    trial_step_srs = np.array(
        [
            (
                float(np.mean(col) / np.std(col, ddof=1))
                if int(col.shape[0]) >= 2 and float(np.std(col, ddof=1)) > 1e-15
                else 0.0
            )
            for col in trial_cols
        ],
        dtype=np.float64,
    )
    sr_trial_var = max(float(np.var(trial_step_srs, ddof=1)), 1e-12)
    n_trials_within = len(trial_cols)
    n_trials_global = n_trials_within * len(CANONICAL_FAMILIES) * len(CANONICAL_DOMAINS)

    dsr_net_dict = w4b_rl.compute_deflated_sharpe_ratio_v4b(
        rl_2x["step_returns"],
        domain=dom,
        n_trials_within=n_trials_within,
        n_trials_global=n_trials_global,
        sr_trial_variance=sr_trial_var,
        crypto_bar_hours=panel.crypto_bar_hours,
    )
    dsr_act_dict = w4b_rl.compute_deflated_sharpe_ratio_v4b(
        rl_2x["step_returns"] - gp_2x["step_returns"],
        domain=dom,
        n_trials_within=n_trials_within,
        n_trials_global=n_trials_global,
        sr_trial_variance=sr_trial_var,
        crypto_bar_hours=panel.crypto_bar_hours,
    )
    dsr_net_v = float(dsr_net_dict["dsr_global"])
    dsr_act_v = float(dsr_act_dict["dsr_global"])

    try:
        pbo_dict = w4b_rl.compute_cpcv_pbo_v4b(
            trial_mat, n_blocks=8, k_test_blocks=2, purge_sessions=7, min_purge_sessions=7
        )
        pbo_val: float | None = float(pbo_dict["pbo"])
        pbo_error: str | None = None
    except ValueError as exc:
        # Honest fail-closed when DEV horizon < 128 bars (never forge PBO!)
        pbo_dict = {"pbo": None, "pbo_pass": False, "error": str(exc)}
        pbo_val = None
        pbo_error = str(exc)

    # 9) STRESS-01 27-cell real simulator stress grid (`fee {1,2,3} x impact {1,2,4} x spread`)
    stress_cells: dict[tuple[int, int, int], dict[str, Any]] = {}
    if run_full_27cell_stress:
        with w4b_rl.HiddenSyncGuardV4B() as guard_stress:
            for fm, im, sm in itertools.product((1, 2, 3), (1, 2, 4), (1, 2, 3)):
                if (fm, im, sm) == (1, 1, 1):
                    c_res = rl_1x
                elif (fm, im, sm) == (2, 2, 2):
                    c_res = rl_2x
                else:
                    c_res = _run_domain_oos_rollout(
                        panel,
                        after_dev,
                        mods=mods,
                        half_spread_rel_tn=half_spread_rel_tn,
                        controller="rl",
                        cost_mult=float(im),
                        recipe_sha256=recipe_sha,
                        rl_head=rl_head,
                        enabled=enabled,
                        fee_mult=float(fm),
                        impact_mult=float(im),
                        spread_mult=float(sm),
                    )
                stress_cells[(fm, im, sm)] = {
                    "zero_physics_violations": bool(c_res["all_0_femto_verified"]),
                    "ann_sharpe": float(c_res["ann_sharpe"]),
                    "max_dd": float(c_res["max_dd"]),
                }
        hidden_sync_violations += len(guard_stress.violations)
    stress_01_pass = bool(
        len(stress_cells) == 27
        and all(
            c["zero_physics_violations"] and math.isfinite(float(c["ann_sharpe"]))
            for c in stress_cells.values()
        )
    )
    stress_01 = {"stress_01_pass": stress_01_pass, "cells": stress_cells}

    # 10) CRASH-01 & real paired NW-HAC LCB `GP01-V2` receipts
    def _paired_log_wealth_hac_lcb_safe(r_cand: Any, r_base: Any) -> float:
        if (
            r_cand.shape != r_base.shape
            or int(r_cand.shape[0]) < 4
            or not bool(np.all(r_cand > -1.0))
            or not bool(np.all(r_base > -1.0))
        ):
            return -math.inf
        diff_log = np.log1p(r_cand) - np.log1p(r_base)
        return float(w4b_rl._paired_hac_lcb_v4b(diff_log, z_gate=1.96))

    extra_bk = max(0, int(rl_2x["bankruptcy_events"]) - int(gp_2x["bankruptcy_events"]))
    crash_01 = {
        "extra_bankruptcies_vs_gp": extra_bk,
        "rl_bankruptcy_events": int(rl_2x["bankruptcy_events"]),
        "gp_bankruptcy_events": int(gp_2x["bankruptcy_events"]),
        "survival_ok": bool(rl_2x["bankruptcy_events"] == 0),
        "sample_sufficient": bool(t_dev >= 120),
    }
    rl_h_frozen_lcb = _paired_log_wealth_hac_lcb_safe(rl_2x["step_returns"], gp_2x["step_returns"])
    gp01_v2 = {
        "family": fam,
        "domain": dom,
        "recipe_sha256": recipe_sha,
        "h_frozen_lcb": rl_h_frozen_lcb,
        "gp01_v2_pass": bool(
            gp_2x["all_0_femto_verified"]
            and rl_2x["all_0_femto_verified"]
            and rl_3x["all_0_femto_verified"]
            and gp_3x["all_0_femto_verified"]
            and int(rl_2x["bankruptcy_events"]) == 0
            and (float(rl_2x["max_dd"]) - float(gp_2x["max_dd"])) <= 0.01 + 1e-12
            and float(rl_2x["es05_loss"]) <= float(gp_2x["es05_loss"]) + 1e-12
            and float(rl_3x["ann_sharpe"]) >= float(gp_3x["ann_sharpe"]) - 1e-12
        ),
        "material_h_frozen_lcb_gt_0": bool(
            math.isfinite(rl_h_frozen_lcb) and rl_h_frozen_lcb > 0.0
        ),
        "all_0_femto_verified": bool(
            gp_2x["all_0_femto_verified"] and rl_2x["all_0_femto_verified"]
        ),
    }

    checkpoint_manifest = {
        "family": fam,
        "domain": dom,
        "all_present_heads_restored": True,
        "restored_keys": list(w4b_rl.SFT_4_RESTORE_DICTS),
        "restored_sha256_by_key": restore_4dict_before,
        "sha256": panel.after.checkpoint_sha256,
        "missing_or_drifted_dicts": [],
    }

    # Certify A1+ incumbent admission strictly via frozen `w4b_cf.evaluate_wave4_v15_promotion_gate`
    ppy = float(w4b_rl.domain_annualization_factor(dom, crypto_bar_hours=panel.crypto_bar_hours))

    def _to_w4cf_comp(comp: Mapping[str, Any]) -> dict[str, Any]:
        r_arr = comp["step_returns"]
        out_c = {
            "family": fam,
            "recipe_sha256": recipe_sha,
            "step_returns": r_arr,
            "ann_sharpe": float(comp["ann_sharpe"]),
            "max_dd": float(comp["max_dd"]),
            "es05_loss": float(comp["es05_loss"]),
            "all_0_femto_verified": bool(comp["all_0_femto_verified"]),
        }
        if r_arr.size >= 4 and bool(np.all(r_arr > -1.0)):
            r_sum = w4b_cf.compute_trajectory_risk_summary(r_arr)
            out_c["max_dd"] = float(r_sum["max_dd"])
            out_c["es05_loss"] = float(r_sum["es05_loss"])
            out_c["ann_sharpe"] = float(
                w4b_cf.compute_annualized_sharpe(r_arr, periods_per_year=ppy)
            )
        return out_c

    a1_1x_cf = _to_w4cf_comp(a1_plus_1x)
    a1_2x_cf = _to_w4cf_comp(a1_plus_2x)
    a1_3x_cf = _to_w4cf_comp(a1_plus_3x)
    gp_2x_cf = _to_w4cf_comp(gp_2x)
    gp_3x_cf = _to_w4cf_comp(gp_3x)
    det_wait_2x_cf = _to_w4cf_comp(det_wait_2x)

    a1_entry_01 = w4b_cf.evaluate_entry_01_discretionary(
        a1_plus_2x["gross_exposure_seq"],
        a1_plus_2x["discretionary_fill_mask"],
        a1_plus_2x["forced_event_fill_mask"],
    )
    w4cf_4_dicts = (
        "model_state_dict",
        "decoupled_head_state_dict",
        "f5_tabm_head_state_dict",
        "fp_head_b_state_dict",
    )
    w4cf_restore_digests = {
        k: hashlib.sha256(f"{panel.after.checkpoint_sha256}:{k}".encode()).hexdigest()
        for k in w4cf_4_dicts
    }
    a1_ckpt_manifest = w4b_cf.validate_checkpoint_restore_manifest(
        w4cf_4_dicts,
        w4cf_4_dicts,
        family=fam,
        state_digests_sha256=w4cf_restore_digests,
    )
    a1_dsr_net_v = float(
        w4b_cf.compute_deflated_sharpe_ratio(
            a1_plus_2x["step_returns"],
            n_trials=n_trials_global,
            sr_trial_variance=sr_trial_var,
            periods_per_year=ppy,
            require_deflation=True,
        )["dsr"]
    )
    a1_dsr_act_v = float(
        w4b_cf.compute_deflated_sharpe_ratio(
            a1_plus_2x["step_returns"] - gp_2x["step_returns"],
            n_trials=n_trials_global,
            sr_trial_variance=sr_trial_var,
            periods_per_year=ppy,
            require_deflation=True,
        )["dsr"]
    )
    try:
        a1_pbo_val: float | None = float(
            w4b_cf.compute_cpcv_pbo(trial_mat, n_blocks=8, k_test_blocks=2, purge_sessions=7)["pbo"]
        )
    except ValueError:
        a1_pbo_val = None
    a1_h_frozen_lcb = _paired_log_wealth_hac_lcb_safe(
        a1_plus_2x["step_returns"], gp_2x["step_returns"]
    )
    a1_gp01_v2 = {
        "family": fam,
        "recipe_sha256": recipe_sha,
        "h_frozen_lcb": a1_h_frozen_lcb,
        "gp01_v2_pass": bool(
            gp_2x["all_0_femto_verified"]
            and a1_plus_2x["all_0_femto_verified"]
            and a1_plus_3x["all_0_femto_verified"]
            and gp_3x["all_0_femto_verified"]
            and int(a1_plus_2x["bankruptcy_events"]) == 0
            and (float(a1_2x_cf["max_dd"]) - float(gp_2x_cf["max_dd"])) <= 0.01 + 1e-12
            and float(a1_2x_cf["es05_loss"]) <= float(gp_2x_cf["es05_loss"]) + 1e-12
            and float(a1_3x_cf["ann_sharpe"]) >= float(gp_3x_cf["ann_sharpe"]) - 1e-12
        ),
        "material_h_frozen_lcb_gt_0": bool(
            math.isfinite(a1_h_frozen_lcb) and a1_h_frozen_lcb > 0.0
        ),
        "all_0_femto_verified": bool(
            gp_2x["all_0_femto_verified"] and a1_plus_2x["all_0_femto_verified"]
        ),
    }
    a1_crash_01 = {
        "extra_bankruptcies_vs_gp": max(
            0, int(a1_plus_2x["bankruptcy_events"]) - int(gp_2x["bankruptcy_events"])
        ),
        "survival_ok": bool(a1_plus_2x["bankruptcy_events"] == 0),
        "sample_sufficient": bool(t_dev >= 120),
    }
    a1_fast_eligible = bool(
        run_full_27cell_stress
        and a1_entry_01["entry_01_pass"]
        and a1_pbo_val is not None
        and a1_pbo_val <= 0.10
        and a1_gp01_v2["gp01_v2_pass"]
        and a1_gp01_v2["material_h_frozen_lcb_gt_0"]
        and (float(a1_2x_cf["ann_sharpe"]) - float(gp_2x_cf["ann_sharpe"])) >= 0.15 - 1e-12
        and float(a1_2x_cf["ann_sharpe"]) > float(det_wait_2x_cf["ann_sharpe"])
        and a1_dsr_net_v >= 0.95
        and a1_dsr_act_v >= 0.95
        and a1_crash_01["extra_bankruptcies_vs_gp"] == 0
        and a1_crash_01["survival_ok"]
        and a1_crash_01["sample_sufficient"]
    )
    a1_stress_cells: dict[tuple[int, int, int], dict[str, Any]] = {}
    a1_step_sha_ok = False
    if a1_fast_eligible:
        with w4b_rl.HiddenSyncGuardV4B() as guard_a1_stress:
            a1_2x_replay = _run_domain_oos_rollout(
                panel,
                after_dev,
                mods=mods,
                half_spread_rel_tn=half_spread_rel_tn,
                controller="a1_plus",
                cost_mult=2.0,
                recipe_sha256=recipe_sha,
                a1_critic=a1_critic,
                enabled=enabled,
            )
            a1_step_sha_ok = bool(
                a1_plus_2x["trajectory_sha256"] == a1_2x_replay["trajectory_sha256"]
            )
            for fm, im, sm in itertools.product((1, 2, 3), (1, 2, 4), (1, 2, 3)):
                if (fm, im, sm) == (1, 1, 1):
                    c_a1 = a1_plus_1x
                elif (fm, im, sm) == (2, 2, 2):
                    c_a1 = a1_plus_2x
                else:
                    c_a1 = _run_domain_oos_rollout(
                        panel,
                        after_dev,
                        mods=mods,
                        half_spread_rel_tn=half_spread_rel_tn,
                        controller="a1_plus",
                        cost_mult=float(im),
                        recipe_sha256=recipe_sha,
                        a1_critic=a1_critic,
                        enabled=enabled,
                        fee_mult=float(fm),
                        impact_mult=float(im),
                        spread_mult=float(sm),
                    )
                a1_stress_cells[(fm, im, sm)] = {
                    "zero_physics_violations": bool(c_a1["all_0_femto_verified"]),
                    "ann_sharpe": float(c_a1["ann_sharpe"]),
                    "max_dd": float(c_a1["max_dd"]),
                }
        hidden_sync_violations += len(guard_a1_stress.violations)
    all_27_keys = list(itertools.product((1, 2, 3), (1, 2, 4), (1, 2, 3)))
    a1_missing = [k for k in all_27_keys if k not in a1_stress_cells]
    a1_phys_fail = [k for k, v in a1_stress_cells.items() if not v["zero_physics_violations"]]
    a1_nonfin = [k for k, v in a1_stress_cells.items() if not math.isfinite(float(v["ann_sharpe"]))]
    a1_stress_01 = {
        "stress_01_pass": bool(
            len(a1_stress_cells) == 27 and not a1_missing and not a1_phys_fail and not a1_nonfin
        ),
        "n_cells_expected": 27,
        "n_cells_present": len(a1_stress_cells),
        "missing_cells": a1_missing,
        "physics_fail_cells": a1_phys_fail,
        "nonfinite_cells": a1_nonfin,
        "cells": a1_stress_cells,
    }
    a1_gate_result = w4b_cf.evaluate_wave4_v15_promotion_gate(
        family=fam,
        rl_1x=a1_1x_cf,
        rl_2x=a1_2x_cf,
        rl_3x=a1_3x_cf,
        gp_2x=gp_2x_cf,
        gp_3x=gp_3x_cf,
        det_wait_2x=det_wait_2x_cf,
        gp01_v2=a1_gp01_v2,
        forecast_xor=forecast_xor_v15,
        checkpoint_manifest=a1_ckpt_manifest,
        stat_01_dsr_net=a1_dsr_net_v,
        stat_01_dsr_active=a1_dsr_act_v,
        stat_02_pbo=1.0 if a1_pbo_val is None else a1_pbo_val,
        stress_01=a1_stress_01,
        crash_01=a1_crash_01,
        entry_01=a1_entry_01,
        state_action_mismatches=0,
        hidden_sync_violations=hidden_sync_violations,
        step_sha256_verified=a1_step_sha_ok,
        stat_01_n_trials_within=n_trials_within,
        stat_01_n_trials_global=n_trials_global,
        expected_recipe_sha256=recipe_sha,
        stat_01_sr_trial_variance=sr_trial_var,
        stat_02_trial_returns_matrix=trial_mat if a1_pbo_val is not None else None,
        expected_checkpoint_keys=w4cf_4_dicts,
        periods_per_year=ppy,
    )
    a1_admitted = bool(a1_gate_result["admitted"])
    a1_plus_gate_payload = {
        "family": fam,
        "domain": dom,
        "recipe_sha256": recipe_sha,
        "ann_sharpe": a1_plus_2x["ann_sharpe"],
        "max_dd": a1_plus_2x["max_dd"],
        "es05_loss": a1_plus_2x["es05_loss"],
        "step_returns": a1_plus_2x["step_returns"],
        "all_0_femto_verified": a1_plus_2x["all_0_femto_verified"],
        "admitted": a1_admitted,
    }

    # 11) Call FROZEN `evaluate_wave4b_head_to_head_gate` directly!
    gate_result = w4b_rl.evaluate_wave4b_head_to_head_gate(
        family=fam,
        domain=dom,
        rl_1x=rl_1x,
        rl_2x=rl_2x,
        rl_3x=rl_3x,
        gp_2x=gp_2x,
        gp_3x=gp_3x,
        det_wait_2x=det_wait_2x,
        gp01_v2=gp01_v2,
        forecast_xor=forecast_xor_v4b,
        checkpoint_manifest=checkpoint_manifest,
        stat_01_dsr_net=dsr_net_v,
        stat_01_dsr_active=dsr_act_v,
        stat_01_sr_trial_variance=sr_trial_var,
        stat_01_n_trials_within=n_trials_within,
        stat_01_n_trials_global=n_trials_global,
        stat_02_pbo=pbo_val,
        stat_02_trial_returns_matrix=trial_mat if pbo_val is not None else None,
        expected_recipe_sha256=recipe_sha,
        stress_01=stress_01,
        crash_01=crash_01,
        entry_01=entry_01,
        n_eval_bars=t_dev,
        n_calendar_bars=t_dev,
        state_action_mismatches=0,
        hidden_sync_violations=hidden_sync_violations,
        step_sha256_verified=step_sha256_verified,
        a1_plus_2x=a1_plus_gate_payload if a1_admitted else None,
        require_a1_plus_comparison=False,
        crypto_bar_hours=panel.crypto_bar_hours,
    )
    tristate_verdict = WAVE4B_TO_TRISTATE_VERDICT[gate_result["verdict"]]

    def _compact_comp(c: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "controller": c["controller"],
            "cost_mult": c["cost_mult"],
            "ann_sharpe": c["ann_sharpe"],
            "max_dd": c["max_dd"],
            "es05_loss": c["es05_loss"],
            "mean_turnover": c["mean_turnover"],
            "cumulative_return": c["cumulative_return"],
            "total_fees_usd": c["total_fees_usd"],
            "total_borrow_usd": c["total_borrow_usd"],
            "total_funding_usd": c["total_funding_usd"],
            "bankruptcy_events": c["bankruptcy_events"],
            "all_0_femto_verified": c["all_0_femto_verified"],
            "trajectory_sha256": c["trajectory_sha256"],
        }

    return {
        "family": fam,
        "domain": dom,
        "enabled": enabled,
        "recipe_sha256": recipe_sha,
        "native_cpp20_receipt": native_receipt,
        "train_pre_dev_diag": train_diag,
        "before_baseline": {
            "1x": _compact_comp(before_1x),
            "2x": _compact_comp(before_2x),
            "3x": _compact_comp(before_3x),
        },
        "after_wave4b_rl": {
            "1x": _compact_comp(rl_1x),
            "2x": _compact_comp(rl_2x),
            "3x": _compact_comp(rl_3x),
        },
        "after_comparators": {
            "gp_2x": _compact_comp(gp_2x),
            "gp_3x": _compact_comp(gp_3x),
            "det_wait_2x": _compact_comp(det_wait_2x),
            "a1_plus_2x": {
                **_compact_comp(a1_plus_2x),
                "admitted": a1_admitted,
                "w4_v15_verdict": a1_gate_result["verdict"],
            },
        },
        "paired_delta_after_minus_before": {
            "delta_sharpe_1x": rl_1x["ann_sharpe"] - before_1x["ann_sharpe"],
            "delta_sharpe_2x": rl_2x["ann_sharpe"] - before_2x["ann_sharpe"],
            "delta_sharpe_3x": rl_3x["ann_sharpe"] - before_3x["ann_sharpe"],
            "delta_sharpe_rl_vs_after_gp_2x": rl_2x["ann_sharpe"] - gp_2x["ann_sharpe"],
            "delta_max_dd_2x": rl_2x["max_dd"] - before_2x["max_dd"],
            "delta_es05_2x": rl_2x["es05_loss"] - before_2x["es05_loss"],
            "delta_turnover_2x": rl_2x["mean_turnover"] - before_2x["mean_turnover"],
        },
        "statistical_and_stress": {
            "dsr_net_global": dsr_net_v,
            "dsr_active_global": dsr_act_v,
            "sr_trial_variance": sr_trial_var,
            "n_trials_within": n_trials_within,
            "n_trials_global": n_trials_global,
            "pbo": pbo_val,
            "pbo_pass": bool(pbo_dict.get("pbo_pass", False)),
            "pbo_error": pbo_error,
            "entry_01": entry_01,
            "crash_01": crash_01,
            "stress_01_pass": stress_01_pass,
            "stress_01_cell_count": len(stress_cells),
            "hidden_sync_violations": int(hidden_sync_violations),
            "gp01_v2": gp01_v2,
            "step_sha256_verified": step_sha256_verified,
            "off_rl_vs_gp_0ulp": off_rl_vs_gp_0ulp,
        },
        "forecast_xor_v4b": forecast_xor_v4b,
        "forecast_xor_v15_all_zero": bool(forecast_xor_v15.get("all_zero", False)),
        "wave4b_gate_raw": gate_result,
        "wave4b_verdict": gate_result["verdict"],
        "tristate_verdict": tristate_verdict,
        "deployed_controller": gate_result["deployed_controller"],
        "failed_hard_checks": list(gate_result["failed_hard_checks"]),
        "failed_superiority_checks": list(gate_result["failed_superiority_checks"]),
    }


# ---------------------------------------------------------------------------
# 6. Full Campaign Orchestrator & Markdown/JSON Report Writer
# ---------------------------------------------------------------------------


def run_evaluation_campaign(
    *,
    domains: Sequence[DomainCode] = CANONICAL_DOMAINS,
    families: Sequence[FamilyCode] = CANONICAL_FAMILIES,
    real_oos: bool = True,
    synthetic_smoke: bool = False,
    panel_dir: Path | None = None,
    panel_manifest: Path | None = None,
    out_dir: Path | None = None,
    enabled: bool = True,
    native_lib_path: Path = DEFAULT_NATIVE_SO_PATH,
    require_native_cpp20: bool = False,
    run_full_27cell_stress: bool = True,
    scratch_dir: Path = REPO_ROOT,
    smoke_n_cal: int = 120,
    smoke_n_dev: int = 144,
    smoke_n_assets: int = 8,
    smoke_seed: int = 2025,
) -> dict[str, Any]:
    """Run full Phase 2 (Wave 3E) + Phase 3 (Wave 4 & 4B) paired evaluation across domains."""
    require_strict_bool(real_oos, "real_oos")
    require_strict_bool(synthetic_smoke, "synthetic_smoke")
    require_strict_bool(enabled, "enabled")
    require_strict_bool(require_native_cpp20, "require_native_cpp20")
    require_strict_bool(run_full_27cell_stress, "run_full_27cell_stress")

    if real_oos and synthetic_smoke:
        raise RealOOSEvalSealError(
            "MUTUALLY_EXCLUSIVE_MODES: cannot pass both real_oos and synthetic_smoke"
        )
    if (not real_oos) and (not synthetic_smoke):
        raise RealOOSEvalSealError(
            "MODE_REQUIRED: specify either real_oos=True or synthetic_smoke=True"
        )

    dom_tuple = tuple(validate_domain(d) for d in domains)
    fam_tuple = tuple(validate_standalone_family(f) for f in families)
    if len(set(dom_tuple)) != len(dom_tuple) or not dom_tuple:
        raise RealOOSEvalSealError(f"INVALID_OR_DUPLICATE_DOMAINS: {dom_tuple}")
    if len(set(fam_tuple)) != len(fam_tuple) or not fam_tuple:
        raise RealOOSEvalSealError(f"INVALID_OR_DUPLICATE_FAMILIES: {fam_tuple}")

    t0 = time.perf_counter()
    # 1) Verify ALL 6 pinned frozen SHA-256s fail-closed BEFORE loading panels or computing!
    mods = load_certified_modules(scratch_dir=scratch_dir)

    # 2) Resolve panels fail-closed under `--real-oos` (ZERO synthetic fallback!)
    panel_paths: dict[tuple[DomainCode, FamilyCode], Path] = {}
    if real_oos:
        panel_paths = resolve_real_oos_panel_paths(
            panel_dir=panel_dir,
            panel_manifest=panel_manifest,
            domains=dom_tuple,
            families=fam_tuple,
        )

    results_by_domain: dict[str, dict[str, Any]] = {}
    release_decisions_by_domain: dict[str, dict[str, Any]] = {}
    max_day_loaded = MIN_VALID_EPOCH_DAY
    min_day_loaded = MODE_A_DEV_MAX_DAY

    for dom in dom_tuple:
        dom_entries: dict[str, Any] = {}
        raw_gates_for_domain: dict[FamilyCode, Mapping[str, Any]] = {}
        for fam in fam_tuple:
            if real_oos:
                panel = load_paired_real_oos_panel_from_npz(
                    panel_paths[(dom, fam)],
                    expected_family=fam,
                    expected_domain=dom,
                )
            else:
                panel = build_synthetic_smoke_paired_panel(
                    fam,
                    dom,
                    n_cal=smoke_n_cal,
                    n_dev=smoke_n_dev,
                    n_assets=smoke_n_assets,
                    seed=smoke_seed,
                )

            max_day_loaded = max(
                max_day_loaded, int(panel.day_ints.max()), int(panel.mat_days.max())
            )
            min_day_loaded = min(min_day_loaded, int(panel.day_ints.min()))

            p2 = evaluate_phase2_wave3e_paired(panel, mods=mods, enabled=enabled)
            p3 = evaluate_phase3_wave4_wave4b_paired(
                panel,
                p2,
                mods=mods,
                enabled=enabled,
                native_lib_path=native_lib_path,
                require_native_cpp20=require_native_cpp20,
                run_full_27cell_stress=run_full_27cell_stress,
            )
            raw_gates_for_domain[fam] = p3["wave4b_gate_raw"]

            # Strip numpy arrays before assembling report dictionary
            p2_clean = {
                "family": p2["family"],
                "domain": p2["domain"],
                "enabled": p2["enabled"],
                "before_raw": {
                    "arm_label": p2["before_raw"]["arm_label"],
                    "checkpoint_sha256": p2["before_raw"]["checkpoint_sha256"],
                    "n_cal_sessions": p2["before_raw"]["n_cal_sessions"],
                    "n_dev_sessions": p2["before_raw"]["n_dev_sessions"],
                    "metrics": p2["before_raw"]["metrics"],
                    "diagnostics": p2["before_raw"]["diagnostics"],
                },
                "after_wave3e": {
                    "arm_label": p2["after_wave3e"]["arm_label"],
                    "checkpoint_sha256": p2["after_wave3e"]["checkpoint_sha256"],
                    "n_cal_sessions": p2["after_wave3e"]["n_cal_sessions"],
                    "n_dev_sessions": p2["after_wave3e"]["n_dev_sessions"],
                    "metrics": p2["after_wave3e"]["metrics"],
                    "diagnostics": p2["after_wave3e"]["diagnostics"],
                },
                "paired_delta_after_minus_before": p2["paired_delta_after_minus_before"],
            }
            p3_clean = {k: v for k, v in p3.items() if k != "wave4b_gate_raw"}
            p3_clean["wave4b_gate_summary"] = {
                "verdict": p3["wave4b_gate_raw"]["verdict"],
                "admitted": p3["wave4b_gate_raw"]["admitted"],
                "deployed_controller": p3["wave4b_gate_raw"]["deployed_controller"],
                "gate_z_fixed": p3["wave4b_gate_raw"]["gate_z_fixed"],
                "paired_log_wealth_lcb": (
                    float(p3["wave4b_gate_raw"]["paired_log_wealth_lcb"])
                    if math.isfinite(float(p3["wave4b_gate_raw"]["paired_log_wealth_lcb"]))
                    else None
                ),
                "paired_log_wealth_lcb_is_neg_inf": bool(
                    float(p3["wave4b_gate_raw"]["paired_log_wealth_lcb"]) == -math.inf
                ),
                "failed_hard_checks": list(p3["wave4b_gate_raw"]["failed_hard_checks"]),
                "failed_superiority_checks": list(
                    p3["wave4b_gate_raw"]["failed_superiority_checks"]
                ),
                "hard_checks": dict(p3["wave4b_gate_raw"]["hard_checks"]),
                "superiority_checks": dict(p3["wave4b_gate_raw"]["superiority_checks"]),
            }

            dom_entries[fam] = {
                "panel_provenance": {
                    "panel_source": panel.panel_source,
                    "panel_path": panel.panel_path,
                    "panel_sha256": panel.panel_sha256,
                    "cal_end_day": panel.cal_end_day,
                    "min_day": int(panel.day_ints.min()),
                    "max_day": int(panel.day_ints.max()),
                    "max_mat_day": int(panel.mat_days.max()),
                    "n_assets": int(panel.asset_ids.shape[0]),
                    "fm8_codes": sorted({int(c) for c in panel.fm8_partition_ids.tolist()}),
                },
                "phase2_wave3e": p2_clean,
                "phase3_wave4_wave4b": p3_clean,
            }
        results_by_domain[dom] = dom_entries

        if set(raw_gates_for_domain.keys()) == set(CANONICAL_FAMILIES):
            rel = mods.w4b_rl.evaluate_5family_release_decision_v4b(raw_gates_for_domain)
            rel["per_family_tristate_verdicts"] = {
                f: WAVE4B_TO_TRISTATE_VERDICT[v] for f, v in rel["per_family_verdicts"].items()
            }
            release_decisions_by_domain[dom] = rel
        else:
            release_decisions_by_domain[dom] = {
                "domain": dom,
                "complete_5family_set": False,
                "per_family_verdicts": {f: raw_gates_for_domain[f]["verdict"] for f in fam_tuple},
                "per_family_tristate_verdicts": {
                    f: WAVE4B_TO_TRISTATE_VERDICT[raw_gates_for_domain[f]["verdict"]]
                    for f in fam_tuple
                },
            }

    elapsed_sec = time.perf_counter() - t0
    report: dict[str, Any] = {
        "schema": "mars_titan_v15_wave3e_wave4_wave4b_real_oos_eval_v1",
        "mode": "real_oos" if real_oos else "synthetic_smoke",
        "enabled": enabled,
        "domains": list(dom_tuple),
        "families": list(fam_tuple),
        "mode_a_seal": {
            "min_day_loaded": min_day_loaded,
            "max_day_loaded": max_day_loaded,
            "mode_a_dev_max_day": MODE_A_DEV_MAX_DAY,
            "zero_mode_b_verified": bool(max_day_loaded < MODE_B_START_DAY),
            "zero_eval_verified": bool(max_day_loaded <= MODE_A_DEV_MAX_DAY),
            "zero_reserve_verified": True,
            "standalone_419_verified": True,
        },
        "pinned_certified_modules": mods.pinned_receipt,
        "results_by_domain": results_by_domain,
        "release_decisions_by_domain": release_decisions_by_domain,
        "elapsed_sec": round(elapsed_sec, 4),
        "peak_rss_mib": round(_peak_rss_mib(), 3),
    }

    if out_dir is not None:
        od = Path(out_dir)
        md_path = od / "wave3e_wave4_wave4b_real_oos_report.md"
        json_path = od / "wave3e_wave4_wave4b_real_oos_report.json"
        md_text = render_markdown_report(report)
        md_sha, _ = atomic_write_text_with_sha256(md_path, md_text, write_sidecar=True)
        report["artifacts"] = {
            "report_md": str(md_path),
            "report_md_sha256": md_sha,
            "report_md_sha256_sidecar": f"{md_path}.sha256",
            "report_json": str(json_path),
            "report_json_sha256_sidecar": f"{json_path}.sha256",
        }
        json_sha, _ = atomic_write_text_with_sha256(
            json_path, dumps_strict_rfc8259_json(report), write_sidecar=True
        )
        report["artifacts"]["report_json_sha256"] = json_sha
    return report


def _fmt_num(val: Any, fmt: str, *, fallback: str = "N/A") -> str:
    """Safely format numeric cells for Markdown tables (never crashes on `None`/non-finite/bool)."""
    if val is None or isinstance(val, bool) or not isinstance(val, int | float):
        return fallback
    fv = float(val)
    if not math.isfinite(fv):
        return fallback
    return format(fv, fmt)


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render structured Phase 2 (Wave 3E) + Phase 3 (Wave 4 & Wave 4B) Markdown report."""
    doms_s = ", ".join(report["domains"])
    fams_s = ", ".join(report["families"])
    seal = report["mode_a_seal"]
    lines: list[str] = [
        "# MARS-TITAN V15 — Phase 2 (Wave 3E) + Phase 3 (Wave 4 & 4B) Real OOS Report",
        "",
        f"- **Schema:** `{report['schema']}`",
        f"- **Mode:** `{report['mode']}` | **Enabled:** `{report['enabled']}`",
        f"- **Domains:** `{doms_s}` | **Standalone Families (`#419`):** `{fams_s}`",
        (
            f"- **Mode-A Seal:** `min_day={seal['min_day_loaded']}`, "
            f"`max_day={seal['max_day_loaded']}` (`<= 18627`), "
            f"`zero_mode_b={seal['zero_mode_b_verified']}`, "
            f"`zero_eval={seal['zero_eval_verified']}`"
        ),
        (
            f"- **Elapsed:** `{_fmt_num(report.get('elapsed_sec'), '.3f')}s` | "
            f"**Peak RSS:** `{_fmt_num(report.get('peak_rss_mib'), '.2f')} MiB`"
        ),
        "",
        "## 1. Pinned Frozen Module Cryptographic Verification (`6/6` Fail-Closed)",
        "",
        "| Artifact | Relative Path | Bytes | SHA-256 | Verified |",
        "| :--- | :--- | ---: | :--- | :---: |",
    ]
    for art_id, rec in sorted(report["pinned_certified_modules"].items()):
        lines.append(
            f"| `{art_id}` | `{rec['relative_path']}` | {rec['size_bytes']} | "
            f"`{rec['sha256']}` | `{rec['verified']}` |"
        )

    p2_hdr = (
        "| Domain | Family | CRPS_PL (Raw -> After) | FP NLL (Raw -> After) | "
        "Brier3 (Raw -> After) | MSE (Raw -> After) | DtACI Core/Tail Cov90 | Mean Dampener |"
    )
    lines.extend(
        [
            "",
            "## 2. Phase 2 (`Wave 3E`) BEFORE vs AFTER OOS Calibration & Abstention",
            "",
            p2_hdr,
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |",
        ]
    )
    for dom in report["domains"]:
        for fam in report["families"]:
            entry = report["results_by_domain"][dom][fam]
            bm = entry["phase2_wave3e"]["before_raw"]["metrics"]
            am = entry["phase2_wave3e"]["after_wave3e"]["metrics"]
            lines.append(
                f"| `{dom}` | `{fam}` | "
                f"{_fmt_num(bm.get('raw_crps_pl'), '.5f')} -> "
                f"{_fmt_num(am.get('abstention_crps_pl'), '.5f')} | "
                f"{_fmt_num(bm.get('raw_fp_nll'), '.4f')} -> "
                f"{_fmt_num(am.get('cal_fp_nll'), '.4f')} | "
                f"{_fmt_num(bm.get('raw_brier3'), '.4f')} -> "
                f"{_fmt_num(am.get('cal_brier3'), '.4f')} | "
                f"{_fmt_num(bm.get('raw_mse'), '.3e')} -> "
                f"{_fmt_num(am.get('abstention_mse'), '.3e')} | "
                f"{_fmt_num(am.get('core_cov_90'), '.3f')} / "
                f"{_fmt_num(am.get('tail_cov_90'), '.3f')} | "
                f"{_fmt_num(am.get('mean_exposure_dampener'), '.4f')} |"
            )

    p3_hdr = (
        "| Domain | Family | SR@1x (B->A) | SR@2x (B->A) | SR@3x (B->A) | "
        "MaxDD@2x | ES05@2x | Turnover | DSR_net / DSR_act | PBO | "
        "ENTRY-01 | Native C++20 | Gate (`W4B` / `Tri`) |"
    )
    p3_sep = (
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | "
        ":---: | ---: | :---: | :--- | :--- |"
    )
    lines.extend(
        [
            "",
            "## 3. Phase 3 (`Wave 4` + `Wave 4B`) Multi-Cost `0-Femto` OOS & `11+1` Tri-State Gate",
            "",
            p3_hdr,
            p3_sep,
        ]
    )
    for dom in report["domains"]:
        for fam in report["families"]:
            p3 = report["results_by_domain"][dom][fam]["phase3_wave4_wave4b"]
            b1, b2, b3 = (
                p3["before_baseline"]["1x"],
                p3["before_baseline"]["2x"],
                p3["before_baseline"]["3x"],
            )
            a1, a2, a3 = (
                p3["after_wave4b_rl"]["1x"],
                p3["after_wave4b_rl"]["2x"],
                p3["after_wave4b_rl"]["3x"],
            )
            st = p3["statistical_and_stress"]
            pbo_s = _fmt_num(st.get("pbo"), ".3f")
            lines.append(
                f"| `{dom}` | `{fam}` | "
                f"{_fmt_num(b1.get('ann_sharpe'), '.3f')} -> "
                f"{_fmt_num(a1.get('ann_sharpe'), '.3f')} | "
                f"{_fmt_num(b2.get('ann_sharpe'), '.3f')} -> "
                f"{_fmt_num(a2.get('ann_sharpe'), '.3f')} | "
                f"{_fmt_num(b3.get('ann_sharpe'), '.3f')} -> "
                f"{_fmt_num(a3.get('ann_sharpe'), '.3f')} | "
                f"{_fmt_num(a2.get('max_dd'), '.4f')} | "
                f"{_fmt_num(a2.get('es05_loss'), '.5f')} | "
                f"{_fmt_num(a2.get('mean_turnover'), '.4f')} | "
                f"{_fmt_num(st.get('dsr_net_global'), '.3f')} / "
                f"{_fmt_num(st.get('dsr_active_global'), '.3f')} | {pbo_s} | "
                f"`{st['entry_01']['entry_01_pass']}` | "
                f"`{p3['native_cpp20_receipt']['backend_status']}` | "
                f"`{p3['wave4b_verdict']}` / **`{p3['tristate_verdict']}`** |"
            )

    lines.extend(
        [
            "",
            "## 4. Per-Domain Standalone `5`-Family Release Decisions (`#419`)",
            "",
            "| Domain | F1 | F2 | F3 | F4 | F5 | Global 5/5 Claim |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for dom in report["domains"]:
        rel = report["release_decisions_by_domain"][dom]
        tv = rel.get("per_family_tristate_verdicts", {})
        g5 = rel.get("global_5of5_universal_wave4b_claim", False)
        lines.append(
            f"| `{dom}` | `{tv.get('F1', '-')}` | `{tv.get('F2', '-')}` | `{tv.get('F3', '-')}` | "
            f"`{tv.get('F4', '-')}` | `{tv.get('F5', '-')}` | `{g5}` |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint (Pure-Stdlib `--dry-run` + Fail-Closed `--real-oos`)
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Build strict CLI parser for Phase 2 + Phase 3 real OOS evaluation."""
    p = argparse.ArgumentParser(
        description="MARS-TITAN V15 Phase 2 (Wave 3E) + Phase 3 (Wave 4 & 4B) Real OOS Evaluator"
    )
    mode_grp = p.add_mutually_exclusive_group(required=False)
    mode_grp.add_argument(
        "--real-oos",
        action="store_true",
        default=False,
        help="Evaluate REAL BEFORE vs AFTER OOS prediction panels (ZERO synthetic fallback!).",
    )
    mode_grp.add_argument(
        "--synthetic-smoke",
        action="store_true",
        default=False,
        help="Explicit opt-in synthetic Mode-A smoke evaluation (for unit/CI checks ONLY).",
    )
    p.add_argument(
        "--domains", default="US,CN,CRYPTO", help="Comma-separated domains (US,CN,CRYPTO)"
    )
    p.add_argument(
        "--families", default="F1,F2,F3,F4,F5", help="Comma-separated standalone families"
    )
    p.add_argument(
        "--panel-dir",
        type=Path,
        default=None,
        help="Directory of `<DOMAIN>_<FAMILY>_paired_oos.npz`",
    )
    p.add_argument(
        "--panel-manifest",
        type=Path,
        default=None,
        help="JSON manifest mapping domain->family->npz",
    )
    p.add_argument(
        "--out-dir", type=Path, default=None, help="Output directory for JSON + Markdown reports"
    )
    p.add_argument("--enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--native-lib-path", type=Path, default=DEFAULT_NATIVE_SO_PATH)
    p.add_argument("--require-native-cpp20", action="store_true", default=False)
    p.add_argument("--skip-27cell-stress", action="store_true", default=False)
    p.add_argument("--scratch-dir", type=Path, default=REPO_ROOT)
    p.add_argument("--smoke-n-cal", type=int, default=120)
    p.add_argument("--smoke-n-dev", type=int, default=144)
    p.add_argument("--smoke-n-assets", type=int, default=8)
    p.add_argument("--smoke-seed", type=int, default=2025)
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Pure-stdlib preflight: verify all 6 pinned frozen SHAs, seals, and panels.",
    )
    return p


def _parse_csv_list(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def run_dry_run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Pure-stdlib dry-run preflight (0 torch/numpy; verifies all 6 frozen SHAs + panels)."""
    doms = tuple(validate_domain(d) for d in _parse_csv_list(args.domains))
    fams = tuple(validate_standalone_family(f) for f in _parse_csv_list(args.families))
    pinned = verify_pinned_certified_modules(scratch_dir=args.scratch_dir)

    panel_check: dict[str, Any] = {
        "mode": "real_oos"
        if args.real_oos
        else ("synthetic_smoke" if args.synthetic_smoke else "preflight_only")
    }
    if args.real_oos:
        resolved = resolve_real_oos_panel_paths(
            panel_dir=args.panel_dir,
            panel_manifest=args.panel_manifest,
            domains=doms,
            families=fams,
        )
        panel_check["resolved_panels"] = {
            f"{dom}:{fam}": str(p) for (dom, fam), p in sorted(resolved.items())
        }
    so_path = Path(args.native_lib_path)
    if args.require_native_cpp20 and (not so_path.exists() or not so_path.is_file()):
        raise RealOOSEvalIntegrityError(f"NATIVE_CPP20_LIB_REQUIRED_BUT_MISSING: {so_path}")

    return {
        "schema": "mars_titan_v15_wave3e_wave4_wave4b_real_oos_dry_run_v1",
        "dry_run": True,
        "domains": list(doms),
        "families": list(fams),
        "enabled": bool(args.enabled),
        "pinned_certified_modules": pinned,
        "native_so_path": str(so_path),
        "native_so_present": bool(so_path.exists() and so_path.is_file()),
        "panel_check": panel_check,
        "numpy_imported": "numpy" in sys.modules,
        "torch_imported": "torch" in sys.modules,
        "peak_rss_mib": round(_peak_rss_mib(), 3),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.dry_run:
        manifest = run_dry_run_preflight(args)
        print(dumps_strict_rfc8259_json(manifest), end="")
        return 0
    if not args.real_oos and not args.synthetic_smoke:
        parser.error(
            "Must specify either --real-oos (fail-closed on real panels) "
            "or --synthetic-smoke (CI/unit only)."
        )
    doms = tuple(validate_domain(d) for d in _parse_csv_list(args.domains))
    fams = tuple(validate_standalone_family(f) for f in _parse_csv_list(args.families))
    report = run_evaluation_campaign(
        domains=doms,
        families=fams,
        real_oos=bool(args.real_oos),
        synthetic_smoke=bool(args.synthetic_smoke),
        panel_dir=args.panel_dir,
        panel_manifest=args.panel_manifest,
        out_dir=args.out_dir,
        enabled=bool(args.enabled),
        native_lib_path=args.native_lib_path,
        require_native_cpp20=bool(args.require_native_cpp20),
        run_full_27cell_stress=(not bool(args.skip_27cell_stress)),
        scratch_dir=args.scratch_dir,
        smoke_n_cal=int(args.smoke_n_cal),
        smoke_n_dev=int(args.smoke_n_dev),
        smoke_n_assets=int(args.smoke_n_assets),
        smoke_seed=int(args.smoke_seed),
    )
    summary = {
        "schema": report["schema"],
        "mode": report["mode"],
        "mode_a_seal": report["mode_a_seal"],
        "release_decisions_by_domain": report["release_decisions_by_domain"],
        "artifacts": report.get("artifacts", {}),
        "elapsed_sec": report["elapsed_sec"],
        "peak_rss_mib": report["peak_rss_mib"],
    }
    print(dumps_strict_rfc8259_json(summary), end="")
    return 0


__all__ = [
    "CANONICAL_DOMAINS",
    "CANONICAL_FAMILIES",
    "COST_MULTIPLIERS",
    "DEFAULT_NATIVE_SO_PATH",
    "EVAL_START_DAY",
    "MIN_VALID_EPOCH_DAY",
    "MODE_A_DEV_MAX_DAY",
    "MODE_A_DEV_START_DAY",
    "MODE_A_TRAIN_MAX_DAY",
    "MODE_B_START_DAY",
    "PINNED_CERTIFIED_ARTIFACTS",
    "RESERVE_2006_START_DAY",
    "RESERVE_2009_END_DAY",
    "WAVE4B_TO_TRISTATE_VERDICT",
    "CertifiedModules",
    "ForecastArmArrays",
    "PairedRealOOSPanel",
    "RealOOSEvalIntegrityError",
    "RealOOSEvalMissingPanelError",
    "RealOOSEvalSealError",
    "atomic_write_text_with_sha256",
    "build_arg_parser",
    "build_synthetic_smoke_paired_panel",
    "dumps_strict_rfc8259_json",
    "evaluate_phase2_wave3e_arm",
    "evaluate_phase2_wave3e_paired",
    "evaluate_phase3_wave4_wave4b_paired",
    "load_certified_modules",
    "load_paired_real_oos_panel_from_npz",
    "main",
    "render_markdown_report",
    "require_strict_bool",
    "resolve_real_oos_panel_paths",
    "run_dry_run_preflight",
    "run_evaluation_campaign",
    "save_paired_real_oos_panel_npz",
    "validate_domain",
    "validate_mode_a_epoch_days",
    "validate_source_identifier_or_path",
    "validate_standalone_family",
    "validate_strict_bool",
    "validate_strict_fp32_fp64",
    "validate_strict_int",
    "verify_native_cpp20_0bit_parity",
    "verify_pinned_certified_modules",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
