#!/usr/bin/env python3
"""MARS-TITAN V15 — `.v15b` 64B-Aligned SHA-256 `mmap` Cache & `V15HyperProfiler`.

Realizes Pilar B (`#789`/`#791`/`#804`) with strict `NO SOBREINGENIES` discipline:
  1. `.v15b` Binary Slab Cache (`V15BSlabWriter` / `write_v15b_slab` / `V15BMmapSlab`):
     - Fixed 64-byte little-endian binary prelude (`magic = b"V15B"`, `format_version = 1`,
       seal flags, TOC offset/size, payload offset, exact total file length, 16B TOC SHA-256).
     - Canonical UTF-8 JSON TOC with cryptographic provenance tuple (`dataset_sha256`,
       `sanitizer_version`, `market`, `era`, `max_epoch_day <= 18627`, `reserve_excluded=True`,
       `dtype_strict_fp32=True`) and per-array 64B-aligned descriptors (`gpu_neural`,
       `cpu_eval_tape`, `meta`) + full-payload SHA-256 integrity digest.
     - Fail-closed Mode-A (`<= 18627`), Reserve (`13149..14609`), Mode-B (`>= 19723`),
       banned-source (`scaler_train`, `intraday_10tf_v2`, etc.), dtype (`0` FP16/BF16/FP8),
       truncation, trailing-garbage, and 1-bit tamper rejection BEFORE data materialization.
     - Zero-copy read-only `mmap` (`np.frombuffer`, `ctypes.data % 64 == 0`, `0-ULP` `view(uint8)`
       equality) + atomic temp-file + `fsync` + `os.replace` persistence.
     - Clean `DS1_DS2_Sanitizer_V15` adapter (`build_v15b_from_sanitizer_bundle`) +
       1-in-flight `PinnedDoubleBufferPrefetcher` (dense & Active-CSR, CPU + CUDA).
  2. `V15HyperProfiler` (Obsessive Per-Function Bare-Metal & Mathematical Watchdogs):
     - Literal `0-ULP` & zero-overhead no-op singleton when `enabled=False`.
     - Hierarchical `span()` context manager & `@profile_phase` decorator recording
       `perf_counter_ns`, deferred CUDA events (0 mid-step syncs), peak VRAM alloc/reserved,
       host RSS, PCIe H2D/D2H bandwidth, and `CUDAGraph` recapture alerts.
     - Strict mathematical watchdogs: first-offender NaN/Inf stack pinpointing, global &
       per-layer gradient L2 norm, `||ΔW|| / ||W||` update-ratio guard, FP64 participation-ratio
       & Shannon effective rank (`r_eff_pr`), loss trajectory spike/non-finite watchdog,
       IEEE-754 subnormal / FTZ canary (`1e-40 * 2.0 == 2e-40 != 0.0`), and strict FP32 knob audit.
     - Structured `.jsonl` event/anomaly log + RFC-8259 `.json` summary + Top-K bottleneck table.

STRICT RUNTIME HYGIENE:
  - ZERO top-level `torch` imports (lazy-imported strictly inside Tensor/CUDA paths).
  - ZERO bare `assert` statements (explicit fail-closed typed exceptions everywhere).
  - Strict IEEE-754 FP32/FP64 only (`0` TF32/BF16/FP16/FP8).
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import mmap
import os
import re
import resource
import stat
import struct
import sys
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, NoReturn

import numpy as np


def _reject_json_nonfinite(token: str) -> NoReturn:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows native fallback
    _fcntl = None

# ---------------------------------------------------------------------------
# Immutable Governance Seals, Constants & Typed Fail-Closed Exceptions
# ---------------------------------------------------------------------------

V15B_MAGIC: bytes = b"V15B"
V15B_FORMAT_VERSION: int = 1
V15B_ALIGNMENT_BYTES: int = 64
V15B_HEADER_STRUCT = struct.Struct("<4sIIIQQQQ16s")  # Exact 64 bytes!
V15B_HEADER_BYTES: int = V15B_HEADER_STRUCT.size  # 64
V15B_STREAM_CHUNK_BYTES: int = 4 * 1024 * 1024  # 4 MiB streaming SHA-256 chunks

# Header bit flags
V15B_FLAG_CSR_PACKED: int = 1 << 0
V15B_FLAG_DISCOVERY_SEALED_18627: int = 1 << 1
V15B_FLAG_RESERVE_EXCLUDED: int = 1 << 2
V15B_FLAG_STRICT_FP32_VERIFIED: int = 1 << 3
V15B_FLAG_CONTINUOUS_EXPANDING: int = 1 << 4

# Mode-A temporal seals (UTC epoch days)
MIN_MODE_A_EPOCH_DAY: int = -16071  # 1926-01-01 inclusive
MODE_A_DISCOVERY_MAX_DAY: int = 18627  # 2020-12-31 inclusive
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 inclusive
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 inclusive
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 strictly sealed

PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
ALLOWED_PROTOCOL_MODES: frozenset[str] = frozenset(
    {PROTOCOL_MODE_RESERVE_SEALED, PROTOCOL_MODE_CONTINUOUS_EXPANDING}
)

# US Mode-A universe cap (fixes 4*N = 60,000 Titans LRU blowup at N=15,000!)
US_MODE_A_UNIVERSE_ASSETS: int = 15300

# Strict allowed little-endian numpy dtypes (ZERO fp16/bf16/fp8/object/strings!)
ALLOWED_V15B_DTYPES: frozenset[str] = frozenset(
    {
        "float32",
        "float64",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
        "bool",
    }
)
FORBIDDEN_LOW_PRECISION_TOKENS: tuple[str, ...] = (
    "float16",
    "bfloat16",
    "float8",
    "f16",
    "bf16",
    "e4m3",
    "e5m2",
)
ALLOWED_SLABS: frozenset[str] = frozenset({"gpu_neural", "cpu_eval_tape", "meta"})
ALLOWED_LAYOUTS: frozenset[str] = frozenset({"dense", "active_csr"})

BANNED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train",
    "intraday_10tf_v2",
    "intraday_traj_v2",
    "rescued_fp32",
    "sector_taxonomy",
    "company_tickers",
    "fund_compact",
    "quantmind",
    "mode_b",
    "modeb",
    "20sym",
    "funding_per_symbol",
)
BANNED_EXACT_TOKENS: frozenset[str] = frozenset({"amex", "gics", "sic"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
TERMINAL_EVENT_KEYS: tuple[str, str, str] = (
    "terminal_event_session_idx",
    "terminal_event_asset_id",
    "terminal_event_return",
)
_FP32_SUBNORMAL_POS_IN_U32: int = 0x000116C2  # IEEE-754 binary32(1e-40)
_FP32_SUBNORMAL_NEG_IN_U32: int = 0x800116C2  # IEEE-754 binary32(-1e-40)
_FP32_SUBNORMAL_POS_OUT_U32: int = 0x00022D84  # binary32(1e-40) * 2.0
_FP32_SUBNORMAL_NEG_OUT_U32: int = 0x80022D84  # binary32(-1e-40) * 2.0
_DEFAULT_IMMUTABLE_ORIGIN_KEYS: frozenset[str] = frozenset(
    {"uid", "asset_uid", "asset_ids", "col_idx"}
)


class V15BError(RuntimeError):
    """Base error for `.v15b` binary slab operations."""


class V15BSealError(V15BError):
    """Raised fail-closed on Mode-B, EVAL, Reserve, banned-source, or precision seal breach."""


class V15BIntegrityError(V15BError):
    """Raised fail-closed on SHA-256 tamper, truncation, trailing bytes, or corrupt TOC."""


class V15BFormatError(V15BError):
    """Raised fail-closed on invalid magic, version, alignment, dtype, or schema violation."""


class V15MathAnomalyError(RuntimeError):
    """Raised when `V15HyperProfiler` detects a critical numerical/FTZ/NaN anomaly."""


def align_up(n_bytes: int, alignment: int = V15B_ALIGNMENT_BYTES) -> int:
    """Round `n_bytes` up to the next multiple of `alignment` (`>= 0`)."""
    if n_bytes < 0:
        raise ValueError(f"n_bytes must be >= 0; got {n_bytes}")
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two; got {alignment}")
    return (n_bytes + alignment - 1) & ~(alignment - 1)


def compute_clamped_titans_table_cap(
    breadth: int,
    unique_asset_count: int,
    *,
    universe_cap: int = US_MODE_A_UNIVERSE_ASSETS,
) -> int:
    """Clamped Titans/Mem3 LRU table cap (`min(max(4*N, U_seen), U_market_total)` -> `0-ULP`!)."""
    b = max(1, int(breadth))
    u_seen = max(0, int(unique_asset_count))
    u_cap = max(1, int(universe_cap))
    return min(max(4 * b, u_seen), u_cap)


def assert_bitwise_equal_arrays(a: np.ndarray, b: np.ndarray, *, label: str = "array") -> None:
    """Exact `0-ULP` (`view(uint8)` XOR == 0) check distinguishing `+0.0/-0.0` & NaN payloads."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise V15BIntegrityError(
            f"BITWISE_META_MISMATCH[{label}]: shape {a.shape} vs {b.shape}, "
            f"dtype {a.dtype} vs {b.dtype}"
        )
    if a.size == 0:
        return
    au = np.ascontiguousarray(a).reshape(-1).view(np.uint8)
    bu = np.ascontiguousarray(b).reshape(-1).view(np.uint8)
    diff = int(np.bitwise_xor(au, bu).max())
    if diff != 0:
        raise V15BIntegrityError(f"BITWISE_XOR_NONZERO[{label}]: max_byte_xor={diff}")


# ---------------------------------------------------------------------------
# Pre-Materialization Temporal, Source & Strict-FP32 Seal Validators
# ---------------------------------------------------------------------------


def _validate_protocol_mode(protocol_mode: Any, *, label: str = "protocol_mode") -> str:
    """Fail-closed validation of explicit `.v15b` protocol mode."""
    if type(protocol_mode) is not str or protocol_mode not in ALLOWED_PROTOCOL_MODES:
        raise V15BSealError(
            f"INVALID_PROTOCOL_MODE[{label}]: expected one of "
            f"{sorted(ALLOWED_PROTOCOL_MODES)}, got {protocol_mode!r}"
        )
    return protocol_mode


def _validate_day_seal_scalar(
    day_val: Any,
    *,
    label: str,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    """Validate a single epoch-day scalar against pre-1926, Mode-B, EVAL & Reserve seals."""
    pm = _validate_protocol_mode(protocol_mode, label=f"{label}.protocol_mode")
    if isinstance(day_val, bool) or not isinstance(day_val, (int, np.integer)):
        raise TypeError(f"{label} must be an integer epoch day; got {type(day_val).__name__}")
    d = int(day_val)
    if d < MIN_MODE_A_EPOCH_DAY:
        raise V15BSealError(f"PRE_1926_SEAL_BREACH: {label}={d} < {MIN_MODE_A_EPOCH_DAY}")
    if d >= MODE_B_EPOCH_DAY:
        raise V15BSealError(f"MODE_B_SEAL_BREACH: {label}={d} >= {MODE_B_EPOCH_DAY}")
    if d > MODE_A_DISCOVERY_MAX_DAY:
        raise V15BSealError(f"DISCOVERY_SEAL_BREACH: {label}={d} > {MODE_A_DISCOVERY_MAX_DAY}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and RESERVE_2006_START_DAY <= d <= RESERVE_2009_END_DAY:
        raise V15BSealError(
            f"RESERVE_2006_2009_BREACH: {label}={d} in "
            f"[{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
        )
    return d


def validate_source_names_fail_closed(source_names: Sequence[str]) -> tuple[str, ...]:
    """Reject empty, whitespace, scalar-str, or banned provenance sources before any I/O."""
    if isinstance(source_names, (str, bytes)):
        raise TypeError("source_names must be a sequence of strings, not a scalar str/bytes")
    raw_items = list(source_names)
    if not raw_items:
        raise V15BSealError("SOURCE_PROVENANCE_MISSING: source_names must be non-empty")
    cleaned_list: list[str] = []
    for s in raw_items:
        if type(s) is not str:
            raise TypeError(f"source_names entries must be str; got {type(s).__name__}")
        st = s.strip()
        if not st:
            raise V15BSealError(
                "EMPTY_SOURCE_IDENTIFIER: source_names must not contain empty/whitespace entries"
            )
        cleaned_list.append(st)
    cleaned = tuple(cleaned_list)
    for raw in cleaned:
        low = raw.lower()
        norm = _TOKEN_SPLIT_RE.sub("_", low).strip("_")
        for sub in BANNED_SOURCE_SUBSTRINGS:
            if sub in low or sub in norm:
                raise V15BSealError(f"BANNED_SOURCE_REJECTED: {raw!r} matched {sub!r}")
        tokens = set(t for t in _TOKEN_SPLIT_RE.split(low) if t)
        bad_tok = tokens & BANNED_EXACT_TOKENS
        if bad_tok:
            raise V15BSealError(f"BANNED_SOURCE_TOKEN_REJECTED: {raw!r} matched {sorted(bad_tok)}")
    return cleaned


def _narrow_integer_to_int64(
    raw: np.ndarray,
    *,
    label: str,
    overflow_exc: type[Exception] = V15BSealError,
) -> np.ndarray:
    """Narrow any integer ndarray (native or non-native endian) to `int64` without unsigned wrap."""
    if raw.dtype.kind not in ("i", "u"):
        raise V15BFormatError(
            f"EPOCH_DAYS_MUST_BE_INTEGER[{label}]: expected signed/unsigned integer array; "
            f"got dtype={raw.dtype}"
        )
    if raw.dtype.kind == "u" and raw.size > 0 and int(raw.max()) > (1 << 63) - 1:
        raise overflow_exc(
            f"EPOCH_UINT_OVERFLOW[{label}]: unsigned value {int(raw.max())} "
            "exceeds signed int64 max (2^63 - 1)"
        )
    return raw.astype(np.int64, copy=False)


def validate_epoch_days_sealed(
    epoch_days: Sequence[int] | np.ndarray,
    *,
    max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
    require_strictly_increasing: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> tuple[int, int]:
    """Validate Mode-A `[-16071..18627]` + optional Reserve `[13149..14609]` exclusion seal."""
    pm = _validate_protocol_mode(protocol_mode)
    cap = _validate_day_seal_scalar(max_allowed_day, label="max_allowed_day", protocol_mode=pm)
    raw_days = np.asarray(epoch_days)
    if raw_days.dtype.kind not in ("i", "u"):
        raise V15BFormatError(
            f"EPOCH_DAYS_MUST_BE_INTEGER: expected signed/unsigned integer array; "
            f"got dtype={raw_days.dtype}"
        )
    if raw_days.size == 0:
        raise V15BSealError("EMPTY_EPOCH_DAYS: cannot build .v15b slab with 0 sessions")
    days = _narrow_integer_to_int64(raw_days, label="epoch_days").reshape(-1)
    if require_strictly_increasing and days.size > 1:
        if bool(np.any(np.diff(days) <= 0)):
            raise V15BSealError("NON_MONOTONIC_EPOCH_DAYS: day_int must be strictly increasing")
    max_d = int(days.max())
    min_d = int(days.min())
    if min_d < MIN_MODE_A_EPOCH_DAY:
        raise V15BSealError(
            f"PRE_1926_SEAL_BREACH: observed day_int={min_d} < {MIN_MODE_A_EPOCH_DAY}"
        )
    if max_d >= MODE_B_EPOCH_DAY:
        raise V15BSealError(f"MODE_B_SEAL_BREACH: observed day_int={max_d} >= {MODE_B_EPOCH_DAY}")
    if max_d > cap:
        raise V15BSealError(f"DISCOVERY_SEAL_BREACH: observed day_int={max_d} > {cap}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED:
        in_res = (days >= RESERVE_2006_START_DAY) & (days <= RESERVE_2009_END_DAY)
        if bool(np.any(in_res)):
            bad_d = int(days[in_res][0])
            raise V15BSealError(
                f"RESERVE_2006_2009_BREACH: observed sealed reserve day_int={bad_d} "
                f"in [{RESERVE_2006_START_DAY}, {RESERVE_2009_END_DAY}]"
            )
    return min_d, max_d


def _validate_and_normalize_dtype(arr: np.ndarray, *, name: str) -> tuple[np.dtype, str]:
    """Enforce strict IEEE-754 FP32/FP64 & integer/bool little-endian dtypes only."""
    dt_name = str(arr.dtype.name).lower()
    for tok in FORBIDDEN_LOW_PRECISION_TOKENS:
        if tok in dt_name:
            raise V15BSealError(f"LOW_PRECISION_DTYPE_FORBIDDEN[{name}]: {arr.dtype}")
    if dt_name not in ALLOWED_V15B_DTYPES:
        raise V15BFormatError(f"UNSUPPORTED_V15B_DTYPE[{name}]: {arr.dtype}")
    # Normalize to canonical little-endian byte order for cross-platform bit-identity
    le_dtype = np.dtype(arr.dtype).newbyteorder("<") if arr.dtype.itemsize > 1 else arr.dtype
    return le_dtype, dt_name


# ---------------------------------------------------------------------------
# `.v15b` Provenance, TOC & Atomic Zero-Copy `mmap` Implementation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V15BProvenance:
    """Immutable provenance & invalidation tuple persisted in `.v15b` header TOC."""

    dataset_sha256: str
    sanitizer_version: str
    market: str
    era: str
    max_epoch_day: int
    reserve_excluded: bool = True
    dtype_strict_fp32: bool = True
    breadth: int = 0
    history_mode: str = "recent_1008"
    actual_train_end_day: int = 17149
    storage_layout: Literal["dense", "active_csr"] = "dense"
    code_sha256: str = ""
    config_sha256: str = ""
    source_names: tuple[str, ...] = ("dataset_v14_complete/panels/US",)
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        pm = _validate_protocol_mode(self.protocol_mode, label="provenance.protocol_mode")
        for digest_name in ("dataset_sha256", "code_sha256", "config_sha256"):
            digest_val = getattr(self, digest_name)
            if type(digest_val) is not str or not _HEX64_RE.fullmatch(digest_val):
                raise V15BFormatError(
                    f"INVALID_SHA256[{digest_name}]: expected 64 lowercase hex characters"
                )
        if type(self.sanitizer_version) is not str or not self.sanitizer_version.strip():
            raise V15BFormatError("sanitizer_version must be a non-empty str")
        if type(self.market) is not str or not self.market.strip():
            raise V15BFormatError("market must be a non-empty str")
        if type(self.era) is not str or not self.era.strip():
            raise V15BFormatError("era must be a non-empty str")
        if pm == PROTOCOL_MODE_RESERVE_SEALED:
            if self.reserve_excluded is not True:
                raise V15BSealError("RESERVE_EXCLUSION_REQUIRED: reserve_excluded must be True")
        else:
            if self.reserve_excluded is not False:
                raise V15BSealError(
                    "CONTINUOUS_EXPANDING_RESERVE_FLAG_CONFLICT: "
                    "protocol_mode='continuous_expanding' requires reserve_excluded=False"
                )
        if self.dtype_strict_fp32 is not True:
            raise V15BSealError("STRICT_FP32_REQUIRED: dtype_strict_fp32 must be True")
        max_day = _validate_day_seal_scalar(
            self.max_epoch_day, label="provenance max_epoch_day", protocol_mode=pm
        )
        train_end = _validate_day_seal_scalar(
            self.actual_train_end_day,
            label="provenance actual_train_end_day",
            protocol_mode=pm,
        )
        if train_end > max_day:
            raise V15BSealError(
                f"TRAIN_END_GT_MAX_DAY: actual_train_end_day={train_end} > max_epoch_day={max_day}"
            )
        if self.storage_layout not in ALLOWED_LAYOUTS:
            raise V15BFormatError(f"Unsupported storage_layout: {self.storage_layout!r}")
        validate_source_names_fail_closed(self.source_names)

    def cache_key_sha256(self) -> str:
        """Cryptographic invalidation key changing on any 1-bit provenance/code/config change."""
        self.validate()
        payload = asdict(self)
        # Preserve 100% bit-exact cache_key_sha256 compatibility for legacy Reserve-sealed slabs!
        if self.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
            payload.pop("protocol_mode", None)
        canonical = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class V15BArraySpec:
    """Single 64-byte-aligned tensor entry in `.v15b` Table of Contents."""

    name: str
    slab: Literal["gpu_neural", "cpu_eval_tape", "meta"]
    dtype: str
    shape: tuple[int, ...]
    byte_offset: int
    nbytes: int
    sha256: str


@dataclass(frozen=True)
class V15BWriteReceipt:
    """Deterministic persistence receipt returned after atomic `.v15b` creation."""

    path: str
    cache_key_sha256: str
    payload_sha256: str
    toc_sha256: str
    total_file_bytes: int
    payload_offset: int
    n_arrays: int
    gpu_neural_bytes: int
    cpu_eval_tape_bytes: int
    meta_bytes: int
    max_epoch_day_verified: int
    alignment_bytes: int
    write_seconds: float


def _acquire_lock(lock_path: Path) -> Any:
    """Acquire exclusive POSIX file lock when available."""
    if _fcntl is None:  # pragma: no cover
        return None
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
    return fh


def _release_lock(fh: Any) -> None:
    if fh is None:
        return
    try:
        if _fcntl is not None:
            _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)
    finally:
        fh.close()


def _fsync_dir(dir_path: Path) -> None:
    """Best-effort directory fsync for atomic rename durability on POSIX filesystems."""
    try:
        dfd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except OSError:
        pass


def _validate_active_csr_contract(
    day_int: np.ndarray,
    row_ptr: np.ndarray,
    gpu_shapes: Sequence[tuple[str, tuple[int, ...]]],
    *,
    col_idx: np.ndarray | None = None,
    max_col_idx_exclusive: int = 65536,
) -> None:
    """Fail-closed Active-CSR invariant check (`len(row_ptr) == T+1`, `row_ptr[-1] == nnz`)."""
    if row_ptr.ndim != 1 or row_ptr.dtype.kind not in ("i", "u"):
        raise V15BFormatError(
            f"CSR_INVALID_ROW_PTR: expected 1D integer array; got shape={row_ptr.shape}, "
            f"dtype={row_ptr.dtype}"
        )
    expected_len = int(day_int.size) + 1
    if int(row_ptr.size) != expected_len:
        raise V15BFormatError(
            f"CSR_ROW_PTR_LEN_MISMATCH: len(row_ptr)={row_ptr.size} != T+1 ({expected_len})"
        )
    rp_i64 = _narrow_integer_to_int64(row_ptr, label="row_ptr", overflow_exc=V15BFormatError)
    if int(rp_i64[0]) != 0 or bool(np.any(np.diff(rp_i64) < 0)):
        raise V15BFormatError("CSR_ROW_PTR_NON_MONOTONIC: row_ptr must start at 0 & be >=0 diff")
    nnz = int(rp_i64[-1])
    for name, shp in gpu_shapes:
        if not shp or int(shp[0]) != nnz:
            raise V15BFormatError(
                f"CSR_NNZ_MISMATCH[{name}]: shape={shp}, expected leading dim nnz={nnz}"
            )
    if col_idx is not None:
        if col_idx.ndim != 1 or col_idx.dtype.kind not in ("i", "u"):
            raise V15BFormatError(
                f"CSR_INVALID_COL_IDX: expected 1D integer array; got shape={col_idx.shape}, "
                f"dtype={col_idx.dtype}"
            )
        if int(col_idx.size) != nnz:
            raise V15BFormatError(
                f"CSR_COL_IDX_LEN_MISMATCH: len(col_idx)={col_idx.size} != nnz={nnz}"
            )
        if nnz > 0:
            if col_idx.dtype == np.uint64:
                col_arr = _narrow_integer_to_int64(
                    col_idx, label="col_idx", overflow_exc=V15BFormatError
                )
            else:
                col_arr = col_idx
            c_min = int(col_arr.min())
            c_max = int(col_arr.max())
            if c_min < 0 or c_max >= int(max_col_idx_exclusive):
                raise V15BFormatError(
                    f"CSR_COL_IDX_OUT_OF_RANGE: [{c_min}, {c_max}] outside "
                    f"[0, {int(max_col_idx_exclusive)})"
                )
            if nnz > 1:
                non_inc = col_arr[1:] <= col_arr[:-1]
                if bool(np.any(non_inc)):
                    b_pos = rp_i64[1:-1]
                    valid_b = b_pos[(b_pos > 0) & (b_pos < nnz)]
                    if valid_b.size > 0:
                        non_inc[valid_b - 1] = False
                    if bool(np.any(non_inc)):
                        bad_idx = int(np.argmax(non_inc))
                        t_i = int(np.searchsorted(rp_i64, bad_idx + 1, side="right") - 1)
                        raise V15BFormatError(
                            f"CSR_COL_IDX_NON_STRICT_OR_DUP[session={t_i}]: "
                            "col_idx must be strictly increasing within each session"
                        )


def _validate_terminal_events_side_table(
    cpu_arrays: Mapping[str, np.ndarray],
    n_sessions: int,
) -> None:
    """Validate optional Active-CSR `terminal_events` side-table in `cpu_eval_tape` (`#831`)."""
    present = [k for k in TERMINAL_EVENT_KEYS if k in cpu_arrays]
    if not present:
        return
    if len(present) != len(TERMINAL_EVENT_KEYS):
        missing = [k for k in TERMINAL_EVENT_KEYS if k not in cpu_arrays]
        raise V15BFormatError(f"TERMINAL_EVENTS_INCOMPLETE: missing keys {missing}")
    s_idx = cpu_arrays[TERMINAL_EVENT_KEYS[0]]
    a_ids = cpu_arrays[TERMINAL_EVENT_KEYS[1]]
    t_ret = cpu_arrays[TERMINAL_EVENT_KEYS[2]]
    if s_idx.ndim != 1 or a_ids.ndim != 1 or t_ret.ndim != 1:
        raise V15BFormatError("TERMINAL_EVENTS_NOT_1D: all terminal_event_* arrays must be 1D")
    if not (s_idx.size == a_ids.size == t_ret.size):
        raise V15BFormatError(
            f"TERMINAL_EVENTS_LEN_MISMATCH: {(s_idx.size, a_ids.size, t_ret.size)}"
        )
    if s_idx.dtype.kind not in ("i", "u") or a_ids.dtype.kind not in ("i", "u"):
        raise V15BFormatError("TERMINAL_EVENTS_NON_INTEGER_INDEX")
    if t_ret.dtype.kind != "f":
        raise V15BFormatError(f"TERMINAL_EVENTS_RETURN_NOT_FLOAT: got dtype={t_ret.dtype}")
    if s_idx.size > 0:
        s_i64 = _narrow_integer_to_int64(
            s_idx, label="terminal_event_session_idx", overflow_exc=V15BFormatError
        )
        a_i64 = _narrow_integer_to_int64(
            a_ids, label="terminal_event_asset_id", overflow_exc=V15BFormatError
        )
        if int(s_i64.min()) < 0 or int(s_i64.max()) >= int(n_sessions):
            raise V15BFormatError(
                f"TERMINAL_EVENTS_SESSION_OOB: [{int(s_i64.min())}, {int(s_i64.max())}] "
                f"vs [0, {n_sessions})"
            )
        if int(a_i64.min()) < 0:
            raise V15BFormatError(f"TERMINAL_EVENTS_NEGATIVE_ASSET_ID: {int(a_i64.min())}")
        if not bool(np.all(np.isfinite(t_ret))):
            raise V15BFormatError("TERMINAL_EVENTS_NON_FINITE_RETURN")


def write_v15b_slab(
    out_path: str | Path,
    *,
    provenance: V15BProvenance,
    epoch_days: Sequence[int] | np.ndarray,
    gpu_neural: Mapping[str, np.ndarray],
    cpu_eval_tape: Mapping[str, np.ndarray] | None = None,
    meta_arrays: Mapping[str, np.ndarray] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> V15BWriteReceipt:
    """Atomically write a 64B-aligned, SHA-256-sealed `.v15b` binary slab.

    All temporal, provenance, banned-source, and strict-FP32/FP64 dtype seals execute
    STRICTLY BEFORE creating or touching any file on disk.
    """
    t0 = time.perf_counter()
    provenance.validate()
    # T6D-H-P0-01: Snapshot `epoch_days` ONCE into a private int64 copy before validation
    # and reuse that exact snapshot for day_int reconciliation & serialization (kills TOCTOU!).
    days_arr = (
        _narrow_integer_to_int64(np.asarray(epoch_days), label="epoch_days").reshape(-1).copy()
    )
    _, obs_max_day = validate_epoch_days_sealed(
        days_arr,
        max_allowed_day=int(provenance.max_epoch_day),
        protocol_mode=provenance.protocol_mode,
    )
    if obs_max_day > int(provenance.max_epoch_day):
        raise V15BSealError(
            f"OBSERVED_MAX_DAY_EXCEEDS_PROVENANCE: {obs_max_day} > {provenance.max_epoch_day}"
        )
    if int(provenance.actual_train_end_day) > obs_max_day:
        raise V15BSealError(
            f"CONFLICTING_TRAIN_END: actual_train_end_day={provenance.actual_train_end_day} > "
            f"observed_max={obs_max_day}"
        )

    # Assemble & pre-validate all entries (zero file writes if ANY check fails!)
    ordered_inputs: list[tuple[str, str, np.ndarray, np.dtype, str]] = []
    seen_names: set[str] = set()

    def _collect(slab_name: str, mapping: Mapping[str, Any] | None) -> None:
        if not mapping:
            return
        for raw_k in sorted(mapping.keys()):
            k = str(raw_k).strip()
            if not k:
                raise V15BFormatError(f"Empty array key in slab {slab_name!r}")
            if k in seen_names:
                raise V15BFormatError(f"DUPLICATE_ARRAY_NAME: {k!r} appears in multiple slabs")
            seen_names.add(k)
            val = mapping[raw_k]
            if not isinstance(val, np.ndarray):
                raise TypeError(
                    f"Array {k!r} in slab {slab_name!r} must be np.ndarray; got {type(val)}"
                )
            le_dt, dt_str = _validate_and_normalize_dtype(val, name=k)
            if slab_name == "gpu_neural" and provenance.dtype_strict_fp32 and dt_str == "float64":
                raise V15BSealError(
                    f"FLOAT64_FORBIDDEN_IN_GPU_NEURAL_SLAB[{k}]: strict FP32 GPU neural slab "
                    "forbids float64 (route FP64 evaluation arrays to cpu_eval_tape or meta)"
                )
            if slab_name != "cpu_eval_tape" and k in TERMINAL_EVENT_KEYS:
                raise V15BFormatError(
                    f"TERMINAL_EVENTS_WRONG_SLAB[{k}]: terminal_event_* must live in cpu_eval_tape"
                )
            ordered_inputs.append((slab_name, k, val, le_dt, dt_str))

    _collect("gpu_neural", gpu_neural)
    _collect("cpu_eval_tape", cpu_eval_tape)
    meta_map = dict(meta_arrays or {})
    if "day_int" in seen_names:
        raise V15BSealError(
            "RESERVED_KEY_COLLISION: 'day_int' must not appear inside gpu_neural or cpu_eval_tape"
        )
    if "day_int" in meta_map:
        raw_caller_days = np.asarray(meta_map["day_int"])
        caller_days = _narrow_integer_to_int64(
            raw_caller_days, label="meta_arrays['day_int']"
        ).reshape(-1)
        if not np.array_equal(caller_days, days_arr):
            raise V15BSealError(
                "DAY_INT_MISMATCH: meta_arrays['day_int'] does not match validated epoch_days"
            )
    meta_map["day_int"] = days_arr
    _collect("meta", meta_map)

    if not any(s == "gpu_neural" for s, _, _, _, _ in ordered_inputs):
        raise V15BFormatError("gpu_neural slab must contain >= 1 array")

    gpu_by_name = {k: arr for s, k, arr, _, _ in ordered_inputs if s == "gpu_neural"}
    cpu_by_name = {k: arr for s, k, arr, _, _ in ordered_inputs if s == "cpu_eval_tape"}
    if provenance.storage_layout == "active_csr":
        if "row_ptr" not in meta_map:
            raise V15BFormatError("CSR_MISSING_ROW_PTR: active_csr requires meta['row_ptr']")
        if "col_idx" in meta_map or "col_idx" in cpu_by_name:
            raise V15BFormatError(
                "CSR_COL_IDX_WRONG_SLAB: Active-CSR 'col_idx' must reside in gpu_neural"
            )
        _validate_active_csr_contract(
            days_arr,
            np.asarray(meta_map["row_ptr"]),
            [(k, arr.shape) for k, arr in gpu_by_name.items()],
            col_idx=gpu_by_name.get("col_idx"),
            max_col_idx_exclusive=max(65536, int(provenance.breadth)),
        )
    else:
        for k, arr in gpu_by_name.items():
            if arr.ndim < 1 or int(arr.shape[0]) != int(days_arr.size):
                raise V15BFormatError(
                    f"DENSE_SESSION_LEN_MISMATCH[{k}]: shape={arr.shape}, "
                    f"expected leading dim T={days_arr.size}"
                )
    _validate_terminal_events_side_table(cpu_by_name, int(days_arr.size))

    # Pass 1 (in-memory contiguous view & per-array SHA-256 + exact relative offsets)
    rel_offset = 0
    prelim_entries: list[tuple[str, str, str, tuple[int, ...], int, int, str, np.ndarray]] = []
    slab_byte_totals = {"gpu_neural": 0, "cpu_eval_tape": 0, "meta": 0}
    for slab_name, name, arr, le_dt, dt_str in ordered_inputs:
        contig = np.ascontiguousarray(arr, dtype=le_dt)
        arr_nbytes = int(contig.nbytes)
        arr_sha = hashlib.sha256(contig.reshape(-1).view(np.uint8)).hexdigest()
        aligned_rel = align_up(rel_offset, V15B_ALIGNMENT_BYTES)
        prelim_entries.append(
            (
                slab_name,
                name,
                dt_str,
                tuple(int(d) for d in contig.shape),
                aligned_rel,
                arr_nbytes,
                arr_sha,
                contig,
            )
        )
        slab_byte_totals[slab_name] += arr_nbytes
        rel_offset = aligned_rel + arr_nbytes
    total_payload_bytes = align_up(rel_offset, V15B_ALIGNMENT_BYTES)

    # Compute full payload SHA-256 (exact byte stream including 0x00 alignment pads!)
    payload_hasher = hashlib.sha256()
    cur_rel = 0
    for _, _, _, _, arr_rel, arr_nbytes, _, contig in prelim_entries:
        if arr_rel > cur_rel:
            payload_hasher.update(b"\x00" * (arr_rel - cur_rel))
            cur_rel = arr_rel
        if arr_nbytes > 0:
            payload_hasher.update(contig.reshape(-1).view(np.uint8))
            cur_rel += arr_nbytes
    if total_payload_bytes > cur_rel:
        payload_hasher.update(b"\x00" * (total_payload_bytes - cur_rel))
    payload_sha256 = payload_hasher.hexdigest()

    cache_key = provenance.cache_key_sha256()
    extra_meta = dict(metadata or {})
    # Validate strict JSON serializability (no NaN/Inf!)
    json.dumps(extra_meta, allow_nan=False)

    # Fixed-point solve for `payload_offset` because TOC stores absolute `byte_offset`s!
    payload_offset = align_up(V15B_HEADER_BYTES + 2048, V15B_ALIGNMENT_BYTES)
    toc_bytes = b""
    for _ in range(6):
        array_dicts = [
            {
                "name": name,
                "slab": slab_name,
                "dtype": dt_str,
                "shape": list(shape),
                "byte_offset": payload_offset + arr_rel,
                "nbytes": arr_nbytes,
                "sha256": arr_sha,
            }
            for slab_name, name, dt_str, shape, arr_rel, arr_nbytes, arr_sha, _ in prelim_entries
        ]
        toc_obj = {
            "schema": "mars_titan_v15b_binary_slab_v1",
            "format_version": V15B_FORMAT_VERSION,
            "alignment_bytes": V15B_ALIGNMENT_BYTES,
            "cache_key_sha256": cache_key,
            "payload_sha256": payload_sha256,
            "provenance": asdict(provenance),
            "seals": {
                "max_epoch_day_verified": obs_max_day,
                "discovery_max_day_limit": MODE_A_DISCOVERY_MAX_DAY,
                "protocol_mode": provenance.protocol_mode,
                "reserve_2006_2009_excluded": (
                    provenance.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
                ),
                "mode_b_excluded": True,
                "dtype_strict_fp32_fp64_only": True,
            },
            "arrays": array_dicts,
            "metadata": extra_meta,
        }
        toc_bytes = json.dumps(
            toc_obj, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        needed_offset = align_up(V15B_HEADER_BYTES + len(toc_bytes), V15B_ALIGNMENT_BYTES)
        if needed_offset == payload_offset:
            break
        payload_offset = needed_offset
    else:  # pragma: no cover
        raise V15BFormatError("Failed to converge 64B-aligned payload_offset for TOC")

    toc_sha256 = hashlib.sha256(toc_bytes).hexdigest()
    toc_sha_prefix = bytes.fromhex(toc_sha256[:32])
    total_file_bytes = payload_offset + total_payload_bytes

    flags = V15B_FLAG_DISCOVERY_SEALED_18627 | V15B_FLAG_STRICT_FP32_VERIFIED
    if provenance.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
        flags |= V15B_FLAG_RESERVE_EXCLUDED
    else:
        flags |= V15B_FLAG_CONTINUOUS_EXPANDING
    if provenance.storage_layout == "active_csr":
        flags |= V15B_FLAG_CSR_PACKED

    header_bytes = V15B_HEADER_STRUCT.pack(
        V15B_MAGIC,
        V15B_FORMAT_VERSION,
        flags,
        0,
        V15B_HEADER_BYTES,
        len(toc_bytes),
        payload_offset,
        total_file_bytes,
        toc_sha_prefix,
    )

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_fh = _acquire_lock(target.with_suffix(target.suffix + ".lock"))
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(header_bytes)
            fh.write(toc_bytes)
            pad_toc = payload_offset - (V15B_HEADER_BYTES + len(toc_bytes))
            if pad_toc > 0:
                fh.write(b"\x00" * pad_toc)
            cur_pos = payload_offset
            for _, _, _, _, arr_rel, arr_nbytes, _, contig in prelim_entries:
                abs_off = payload_offset + arr_rel
                if abs_off % V15B_ALIGNMENT_BYTES != 0:
                    raise V15BFormatError(f"Alignment invariant broken: offset={abs_off}")
                if abs_off > cur_pos:
                    fh.write(b"\x00" * (abs_off - cur_pos))
                    cur_pos = abs_off
                if arr_nbytes > 0:
                    fh.write(memoryview(contig).cast("B"))
                    cur_pos += arr_nbytes
            if total_file_bytes > cur_pos:
                fh.write(b"\x00" * (total_file_bytes - cur_pos))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        _fsync_dir(target.parent)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    finally:
        _release_lock(lock_fh)

    return V15BWriteReceipt(
        path=str(target),
        cache_key_sha256=cache_key,
        payload_sha256=payload_sha256,
        toc_sha256=toc_sha256,
        total_file_bytes=total_file_bytes,
        payload_offset=payload_offset,
        n_arrays=len(prelim_entries),
        gpu_neural_bytes=slab_byte_totals["gpu_neural"],
        cpu_eval_tape_bytes=slab_byte_totals["cpu_eval_tape"],
        meta_bytes=slab_byte_totals["meta"],
        max_epoch_day_verified=obs_max_day,
        alignment_bytes=V15B_ALIGNMENT_BYTES,
        write_seconds=round(time.perf_counter() - t0, 6),
    )


class V15BMmapSlab:
    """Fail-closed, zero-copy, read-only 64B-aligned `.v15b` `mmap` slab reader."""

    def __init__(
        self,
        path: str | Path,
        *,
        verify_payload_sha256: bool = True,
        expected_cache_key: str | None = None,
        max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
        protocol_mode: str | None = None,
    ) -> None:
        self.path = Path(path)
        self._closed: bool = False
        self._mm: mmap.mmap | None = None
        self._views: dict[str, np.ndarray] = {}
        self.specs: dict[str, V15BArraySpec] = {}
        self.toc: dict[str, Any] = {}
        self.provenance: V15BProvenance
        self.payload_offset: int = 0
        self.total_file_bytes: int = 0
        self.flags: int = 0
        self.open_verify_seconds: float = 0.0

        t0 = time.perf_counter()
        expected_pm = (
            _validate_protocol_mode(protocol_mode, label="protocol_mode")
            if protocol_mode is not None
            else None
        )
        # Fail-closed temporal seal validation BEFORE touching the filesystem!
        validated_max_day = _validate_day_seal_scalar(
            max_allowed_day,
            label="max_allowed_day",
            protocol_mode=expected_pm or PROTOCOL_MODE_RESERVE_SEALED,
        )

        # Open once, `fstat` the exact file descriptor (0 path-stat TOCTOU!), bind `mmap` to
        # the exact `fstat` byte size, then close the Python FileIO fd immediately!
        with self.path.open("rb") as fh:
            st = os.fstat(fh.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise FileNotFoundError(f".v15b slab is not a regular file: {self.path}")
            st_size = int(st.st_size)
            if st_size < V15B_HEADER_BYTES:
                raise V15BIntegrityError(
                    f"TRUNCATED_V15B_HEADER: file size {st_size} < {V15B_HEADER_BYTES}"
                )
            self._mm = mmap.mmap(fh.fileno(), st_size, access=mmap.ACCESS_READ)

        try:
            self._validate_and_bind(
                st_size=st_size,
                verify_payload_sha256=verify_payload_sha256,
                expected_cache_key=expected_cache_key,
                max_allowed_day=validated_max_day,
                expected_protocol_mode=expected_pm,
            )
        except Exception:
            self.close()
            raise
        self.open_verify_seconds = round(time.perf_counter() - t0, 6)

    def _validate_and_bind(
        self,
        *,
        st_size: int,
        verify_payload_sha256: bool,
        expected_cache_key: str | None,
        max_allowed_day: int,
        expected_protocol_mode: str | None = None,
    ) -> None:
        if self._mm is None:  # pragma: no cover
            raise V15BIntegrityError("mmap closed")
        mm = self._mm
        (
            magic,
            fmt_ver,
            flags,
            reserved_u32,
            toc_offset,
            toc_nbytes,
            payload_offset,
            total_file_bytes,
            toc_sha_prefix,
        ) = V15B_HEADER_STRUCT.unpack_from(mm, 0)

        if magic != V15B_MAGIC:
            raise V15BFormatError(f"INVALID_V15B_MAGIC: got {magic!r}, expected {V15B_MAGIC!r}")
        if fmt_ver != V15B_FORMAT_VERSION:
            raise V15BFormatError(f"UNSUPPORTED_V15B_VERSION: {fmt_ver}")
        if reserved_u32 != 0:
            raise V15BFormatError(f"NONZERO_RESERVED_HEADER_FIELD: {reserved_u32}")
        base_req_flags = V15B_FLAG_DISCOVERY_SEALED_18627 | V15B_FLAG_STRICT_FP32_VERIFIED
        if (flags & base_req_flags) != base_req_flags:
            raise V15BSealError(f"MISSING_REQUIRED_SEAL_FLAGS: flags=0x{flags:x}")
        has_reserve_excl_flag = bool(flags & V15B_FLAG_RESERVE_EXCLUDED)
        has_cont_exp_flag = bool(flags & V15B_FLAG_CONTINUOUS_EXPANDING)
        if not has_reserve_excl_flag and not has_cont_exp_flag:
            raise V15BSealError(f"MISSING_REQUIRED_SEAL_FLAGS: flags=0x{flags:x}")
        if has_reserve_excl_flag and has_cont_exp_flag:
            raise V15BIntegrityError(f"CONFLICTING_PROTOCOL_HEADER_FLAGS: flags=0x{flags:x}")
        allowed_flags = (
            base_req_flags
            | V15B_FLAG_RESERVE_EXCLUDED
            | V15B_FLAG_CONTINUOUS_EXPANDING
            | V15B_FLAG_CSR_PACKED
        )
        if (flags & ~allowed_flags) != 0:
            raise V15BIntegrityError(f"UNKNOWN_HEADER_FLAGS: flags=0x{flags:x}")
        if total_file_bytes != st_size:
            raise V15BIntegrityError(
                f"FILE_SIZE_MISMATCH: header total_file_bytes={total_file_bytes} != disk={st_size}"
            )
        if toc_offset != V15B_HEADER_BYTES:
            raise V15BFormatError(f"INVALID_TOC_OFFSET: {toc_offset}")
        if toc_nbytes == 0 or toc_offset + toc_nbytes > total_file_bytes:
            raise V15BIntegrityError(f"TRUNCATED_TOC: toc_nbytes={toc_nbytes}, size={st_size}")
        expected_payload_off = align_up(toc_offset + toc_nbytes, V15B_ALIGNMENT_BYTES)
        if payload_offset != expected_payload_off or payload_offset > total_file_bytes:
            raise V15BFormatError(
                f"INVALID_PAYLOAD_OFFSET: {payload_offset} != {expected_payload_off}"
            )

        toc_raw = bytes(mm[toc_offset : toc_offset + toc_nbytes])
        obs_toc_sha = hashlib.sha256(toc_raw).digest()
        if obs_toc_sha[:16] != toc_sha_prefix:
            raise V15BIntegrityError("TOC_SHA256_MISMATCH: header/TOC tampered or corrupted")
        toc_pad_len = payload_offset - (toc_offset + toc_nbytes)
        if toc_pad_len > 0:
            toc_pad = bytes(mm[toc_offset + toc_nbytes : payload_offset])
            if toc_pad != (b"\x00" * toc_pad_len):
                raise V15BIntegrityError("TOC_ALIGNMENT_PADDING_TAMPERED: non-zero pad bytes")
        try:
            toc = json.loads(toc_raw.decode("utf-8"), parse_constant=_reject_json_nonfinite)
        except Exception as exc:
            raise V15BIntegrityError(f"CORRUPT_TOC_JSON: {exc}") from exc

        if toc.get("schema") != "mars_titan_v15b_binary_slab_v1":
            raise V15BFormatError(f"UNEXPECTED_TOC_SCHEMA: {toc.get('schema')!r}")
        if int(toc.get("alignment_bytes", 0)) != V15B_ALIGNMENT_BYTES:
            raise V15BFormatError(f"UNEXPECTED_ALIGNMENT: {toc.get('alignment_bytes')}")

        prov_raw = toc.get("provenance")
        if not isinstance(prov_raw, dict):
            raise V15BFormatError("TOC missing provenance dict")
        prov_kw = dict(prov_raw)
        if isinstance(prov_kw.get("source_names"), list):
            prov_kw["source_names"] = tuple(prov_kw["source_names"])
        prov = V15BProvenance(**prov_kw)
        prov.validate()
        expected_cont = prov.protocol_mode == PROTOCOL_MODE_CONTINUOUS_EXPANDING
        if has_cont_exp_flag != expected_cont or has_reserve_excl_flag == expected_cont:
            raise V15BIntegrityError(
                f"HEADER_PROTOCOL_FLAG_MISMATCH: flags=0x{flags:x}, "
                f"protocol_mode={prov.protocol_mode!r}"
            )
        if expected_protocol_mode is not None and prov.protocol_mode != expected_protocol_mode:
            raise V15BSealError(
                f"PROTOCOL_MODE_MISMATCH: expected={expected_protocol_mode!r}, "
                f"slab={prov.protocol_mode!r}"
            )
        header_is_csr = bool(flags & V15B_FLAG_CSR_PACKED)
        if header_is_csr != (prov.storage_layout == "active_csr"):
            raise V15BIntegrityError(
                f"HEADER_CSR_FLAG_LAYOUT_MISMATCH: header_csr={header_is_csr}, "
                f"toc_layout={prov.storage_layout!r}"
            )
        if int(prov.max_epoch_day) > int(max_allowed_day):
            raise V15BSealError(f"PROVENANCE_DAY_BREACH: {prov.max_epoch_day} > {max_allowed_day}")
        recomputed_key = prov.cache_key_sha256()
        if toc.get("cache_key_sha256") != recomputed_key:
            raise V15BIntegrityError("CACHE_KEY_SHA256_MISMATCH inside TOC")
        if expected_cache_key is not None and recomputed_key != expected_cache_key:
            raise V15BIntegrityError(
                f"CACHE_KEY_MISMATCH: file={recomputed_key} != expected={expected_cache_key}"
            )

        # Verify full payload SHA-256 in streaming chunks (catches any 1-bit flip or pad tamper!)
        expected_payload_sha = str(toc.get("payload_sha256", ""))
        if not _HEX64_RE.fullmatch(expected_payload_sha):
            raise V15BIntegrityError("TOC missing valid 64-hex payload_sha256")
        if verify_payload_sha256:
            hasher = hashlib.sha256()
            pos = payload_offset
            while pos < total_file_bytes:
                end = min(total_file_bytes, pos + V15B_STREAM_CHUNK_BYTES)
                hasher.update(memoryview(mm)[pos:end])
                pos = end
            obs_payload_sha = hasher.hexdigest()
            if obs_payload_sha != expected_payload_sha:
                raise V15BIntegrityError(
                    f"PAYLOAD_SHA256_MISMATCH: expected={expected_payload_sha}, "
                    f"observed={obs_payload_sha}"
                )

        # Bind zero-copy read-only aligned views and validate bounds/non-overlap
        seals_raw = toc.get("seals")
        if not isinstance(seals_raw, dict):
            raise V15BSealError("TOC missing seals receipt")
        expected_res_excl = prov.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
        if (
            seals_raw.get("reserve_2006_2009_excluded") is not expected_res_excl
            or seals_raw.get("mode_b_excluded") is not True
            or seals_raw.get("dtype_strict_fp32_fp64_only") is not True
        ):
            raise V15BSealError(f"TOC_SEAL_FLAGS_INVALID: {seals_raw}")
        if "protocol_mode" in seals_raw:
            if seals_raw.get("protocol_mode") != prov.protocol_mode:
                raise V15BSealError(f"TOC_SEAL_PROTOCOL_MODE_MISMATCH: {seals_raw}")
        elif not expected_res_excl:
            raise V15BSealError(
                "TOC_SEAL_PROTOCOL_MODE_MISSING: continuous_expanding requires seals.protocol_mode"
            )
        arrays_raw = toc.get("arrays")
        if not isinstance(arrays_raw, list) or not arrays_raw:
            raise V15BFormatError("TOC missing non-empty arrays list")
        prev_end = payload_offset
        for item in arrays_raw:
            name = str(item["name"])
            if name in self.specs:
                raise V15BFormatError(f"DUPLICATE_ARRAY_NAME_IN_TOC: {name!r}")
            slab = str(item["slab"])
            dt_str = str(item["dtype"])
            shape = tuple(int(d) for d in item["shape"])
            if any(d < 0 for d in shape):
                raise V15BFormatError(f"NEGATIVE_DIM_IN_SHAPE[{name}]: {shape}")
            off = int(item["byte_offset"])
            nb = int(item["nbytes"])
            sha = str(item["sha256"])
            if not _HEX64_RE.fullmatch(sha):
                raise V15BIntegrityError(f"INVALID_ARRAY_SHA256_FORMAT[{name}]: {sha!r}")
            if slab not in ALLOWED_SLABS:
                raise V15BFormatError(f"Invalid slab {slab!r} for array {name!r}")
            if dt_str not in ALLOWED_V15B_DTYPES:
                raise V15BSealError(f"Disallowed dtype {dt_str!r} in TOC for array {name!r}")
            if slab == "gpu_neural" and prov.dtype_strict_fp32 and dt_str == "float64":
                raise V15BSealError(f"FLOAT64_FORBIDDEN_IN_GPU_NEURAL_SLAB[{name}]")
            if slab != "cpu_eval_tape" and name in TERMINAL_EVENT_KEYS:
                raise V15BFormatError(
                    f"TERMINAL_EVENTS_WRONG_SLAB[{name}]: terminal_event_* must be in cpu_eval_tape"
                )
            if off % V15B_ALIGNMENT_BYTES != 0:
                raise V15BFormatError(f"UNALIGNED_ARRAY[{name}]: byte_offset={off}")
            if off < prev_end or off + nb > total_file_bytes:
                raise V15BIntegrityError(
                    f"ARRAY_BOUNDS_OVERLAP_OR_OOB[{name}]: [{off}, {off + nb}) vs "
                    f"prev_end={prev_end}, total={total_file_bytes}"
                )
            le_dt = np.dtype(dt_str)
            if le_dt.itemsize > 1:
                le_dt = le_dt.newbyteorder("<")
            expected_nb = int(math.prod(shape) * le_dt.itemsize) if shape else le_dt.itemsize
            if nb != expected_nb:
                raise V15BIntegrityError(
                    f"ARRAY_NBYTES_MISMATCH[{name}]: toc={nb} != shape*itemsize={expected_nb}"
                )
            count = int(math.prod(shape)) if shape else 1
            arr_view = np.frombuffer(mm, dtype=le_dt, count=count, offset=off).reshape(shape)
            arr_view.setflags(write=False)
            if nb > 0 and (int(arr_view.ctypes.data) % V15B_ALIGNMENT_BYTES != 0):
                raise V15BFormatError(
                    f"RUNTIME_PTR_UNALIGNED[{name}]: ptr=0x{arr_view.ctypes.data:x}"
                )
            self.specs[name] = V15BArraySpec(
                name=name,
                slab=slab,  # type: ignore[arg-type]
                dtype=dt_str,
                shape=shape,
                byte_offset=off,
                nbytes=nb,
                sha256=sha,
            )
            self._views[name] = arr_view
            prev_end = off + nb

        # Re-validate persisted day_int array (incl. SHA-256 even on warm open!)
        if "day_int" not in self._views or self.specs["day_int"].slab != "meta":
            raise V15BSealError("MISSING_DAY_INT_ARRAY: .v15b slab must include meta['day_int']")
        self.verify_array_sha256("day_int")
        _, obs_max_day = validate_epoch_days_sealed(
            self._views["day_int"],
            max_allowed_day=min(max_allowed_day, int(prov.max_epoch_day)),
            protocol_mode=prov.protocol_mode,
        )
        if int(prov.actual_train_end_day) > obs_max_day:
            raise V15BSealError(
                f"CONFLICTING_TRAIN_END: actual_train_end_day={prov.actual_train_end_day} > "
                f"observed_max={obs_max_day}"
            )
        n_days = int(self._views["day_int"].size)
        if prov.storage_layout == "active_csr":
            if "row_ptr" not in self._views or self.specs["row_ptr"].slab != "meta":
                raise V15BFormatError("CSR_MISSING_ROW_PTR: active_csr requires meta['row_ptr']")
            self.verify_array_sha256("row_ptr")
            if "col_idx" in self.specs and self.specs["col_idx"].slab != "gpu_neural":
                raise V15BFormatError(
                    "CSR_COL_IDX_WRONG_SLAB: Active-CSR 'col_idx' must reside in gpu_neural"
                )
            _validate_active_csr_contract(
                self._views["day_int"],
                self._views["row_ptr"],
                [
                    (k, self.specs[k].shape)
                    for k, sp in self.specs.items()
                    if sp.slab == "gpu_neural"
                ],
                col_idx=self._views.get("col_idx"),
                max_col_idx_exclusive=max(65536, int(prov.breadth)),
            )
        else:
            for k, sp in self.specs.items():
                if sp.slab == "gpu_neural":
                    if not sp.shape or int(sp.shape[0]) != n_days:
                        raise V15BFormatError(
                            f"DENSE_SESSION_LEN_MISMATCH[{k}]: shape={sp.shape}, "
                            f"expected leading dim T={n_days}"
                        )
        cpu_views = {
            k: self._views[k] for k, sp in self.specs.items() if sp.slab == "cpu_eval_tape"
        }
        _validate_terminal_events_side_table(cpu_views, n_days)
        # Authenticate critical identity & terminal-event arrays even on warm open!
        if not verify_payload_sha256:
            for crit_k in (*sorted(_DEFAULT_IMMUTABLE_ORIGIN_KEYS), *TERMINAL_EVENT_KEYS):
                if crit_k in self._views:
                    self.verify_array_sha256(crit_k)

        self.toc = toc
        self.provenance = prov
        self.payload_offset = payload_offset
        self.total_file_bytes = total_file_bytes
        self.flags = flags

    @classmethod
    def open(
        cls,
        path: str | Path,
        *,
        verify_payload_sha256: bool = True,
        expected_cache_key: str | None = None,
        max_allowed_day: int = MODE_A_DISCOVERY_MAX_DAY,
        protocol_mode: str | None = None,
    ) -> V15BMmapSlab:
        return cls(
            path,
            verify_payload_sha256=verify_payload_sha256,
            expected_cache_key=expected_cache_key,
            max_allowed_day=max_allowed_day,
            protocol_mode=protocol_mode,
        )

    def keys(self, *, slab: str | None = None) -> tuple[str, ...]:
        if slab is None:
            return tuple(self.specs.keys())
        if slab not in ALLOWED_SLABS:
            raise ValueError(f"Unknown slab filter: {slab!r}")
        return tuple(k for k, sp in self.specs.items() if sp.slab == slab)

    def array(self, name: str) -> np.ndarray:
        """Return zero-copy read-only 64B-aligned `np.ndarray` view."""
        if self._closed or self._mm is None:
            raise V15BError("Cannot access closed V15BMmapSlab")
        return self._views[name]

    def terminal_events_for_session(self, session_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(asset_ids, terminal_returns)` from optional Slab-B `terminal_events` table.

        Preserves `-0.90`/`-1.0` delisting terminal losses in Active-CSR even after an asset
        exits `active_mask` (`#831 §3.3`). Returns empty arrays when no events occur.
        """
        if self._closed or self._mm is None:
            raise V15BError("Cannot access closed V15BMmapSlab")
        if TERMINAL_EVENT_KEYS[0] not in self._views:
            return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)
        s_idx = self._views[TERMINAL_EVENT_KEYS[0]]
        mask = s_idx == int(session_idx)
        return (
            self._views[TERMINAL_EVENT_KEYS[1]][mask],
            self._views[TERMINAL_EVENT_KEYS[2]][mask],
        )

    def verify_array_sha256(self, name: str) -> bool:
        """On-demand cryptographic verification of a single array view."""
        spec = self.specs[name]
        arr = self.array(name)
        obs = hashlib.sha256(arr.reshape(-1).view(np.uint8)).hexdigest()
        if obs != spec.sha256:
            raise V15BIntegrityError(
                f"ARRAY_SHA256_MISMATCH[{name}]: expected={spec.sha256}, observed={obs}"
            )
        return True

    def close(self) -> None:
        self._closed = True
        self._views.clear()
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except BufferError:
                # Caller still holds read-only zero-copy NumPy view(s); CPython releases the
                # read-only mmap via `munmap` automatically as soon as those views are freed.
                pass

    def __enter__(self) -> V15BMmapSlab:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def build_v15b_from_sanitizer_bundle(
    sanitizer_bundle: Mapping[str, Any],
    out_path: str | Path,
    *,
    market: str,
    era: str,
    dataset_sha256: str,
    sanitizer_version: str = "DS1_DS2_Sanitizer_V15_v1",
    breadth: int = 0,
    history_mode: str = "recent_1008",
    actual_train_end_day: int = 17149,
    source_names: Sequence[str] = ("dataset_v14_complete/panels/US",),
    code_sha256: str = "",
    config_sha256: str = "",
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> V15BWriteReceipt:
    """Clean ingestion hook accepting `DS1_DS2_Sanitizer_V15` output (`#803`) -> `.v15b`.

    Accepts either:
      - Pre-partitioned dict `{"epoch_days", "gpu_neural", "cpu_eval_tape", "meta", ...}`, OR
      - Flat `{"epoch_days", "arrays", ...}` (auto-routed by CPU-only key prefix `sim_real_`,
        `close_px`, `open_px`, `prev_close_px`, `ssl_next_`, `target_returns`, `target_valid_h`).
    """
    # Pre-materialization seal, receipt & digest checks BEFORE touching `epoch_days`!
    if not isinstance(sanitizer_bundle, Mapping):
        raise V15BFormatError("INVALID_SANITIZER_BUNDLE: expected a Mapping")
    pm = _validate_protocol_mode(protocol_mode)
    validated_sources = validate_source_names_fail_closed(source_names)
    validated_train_end = _validate_day_seal_scalar(
        actual_train_end_day, label="actual_train_end_day", protocol_mode=pm
    )
    expected_digests = {
        "dataset_sha256": dataset_sha256,
        "code_sha256": code_sha256,
        "config_sha256": config_sha256,
    }
    for d_name, d_val in expected_digests.items():
        if type(d_val) is not str or not _HEX64_RE.fullmatch(d_val):
            raise V15BFormatError(f"INVALID_SHA256[{d_name}]: expected 64 lowercase hex characters")

    raw_receipt = sanitizer_bundle.get("sanitizer_receipt")
    if raw_receipt is None:
        receipt_map: dict[str, Any] = {}
    elif isinstance(raw_receipt, Mapping):
        receipt_map = copy.deepcopy(dict(raw_receipt))
    else:
        raise V15BFormatError(
            f"INVALID_RECEIPT: sanitizer_receipt must be Mapping or None; got {type(raw_receipt)}"
        )

    expected_res_excl = pm == PROTOCOL_MODE_RESERVE_SEALED
    resolved_reserve_excluded = expected_res_excl
    resolved_dtype_strict_fp32 = True
    merged_sources: list[str] = list(validated_sources)
    declared_max_epoch_days: list[tuple[str, int]] = []
    for src_label, src in (
        ("sanitizer_bundle", sanitizer_bundle),
        ("sanitizer_receipt", receipt_map),
    ):
        if "protocol_mode" in src and src["protocol_mode"] != pm:
            raise V15BSealError(
                f"CONFLICTING_PROTOCOL_MODE in {src_label}: {src['protocol_mode']!r} != {pm!r}"
            )
        for flag_key in ("reserve_excluded", "dtype_strict_fp32"):
            if flag_key in src:
                flag_val = src[flag_key]
                exp_val = expected_res_excl if flag_key == "reserve_excluded" else True
                if flag_val is not exp_val:
                    raise V15BSealError(
                        f"INVALID_FLAG:{flag_key} in {src_label}: "
                        f"expected strict {exp_val!r}, got {flag_val!r}"
                    )
                if flag_key == "reserve_excluded":
                    resolved_reserve_excluded = flag_val
                else:
                    resolved_dtype_strict_fp32 = flag_val
        for extra_seal in (
            "reserve_2006_2009_excluded",
            "mode_b_excluded",
            "dtype_strict_fp32_fp64_only",
        ):
            exp_seal = expected_res_excl if extra_seal == "reserve_2006_2009_excluded" else True
            if extra_seal in src and src[extra_seal] is not exp_seal:
                raise V15BSealError(
                    f"INVALID_FLAG:{extra_seal} in {src_label}: "
                    f"expected strict {exp_seal!r}, got {src[extra_seal]!r}"
                )
        for d_key, exp_val in expected_digests.items():
            if d_key in src:
                sup_val = src[d_key]
                if type(sup_val) is not str or not _HEX64_RE.fullmatch(sup_val):
                    raise V15BFormatError(
                        f"INVALID_SHA256[{src_label}.{d_key}]: expected 64 lowercase hex characters"
                    )
                if sup_val != exp_val:
                    raise V15BSealError(
                        f"CONFLICTING_DIGEST[{src_label}.{d_key}]: "
                        f"supplied={sup_val} != argument={exp_val}"
                    )
        for seq_key in ("source_names", "sources", "input_sources", "source_paths"):
            if seq_key in src:
                rec_srcs = validate_source_names_fail_closed(src[seq_key])
                for s_item in rec_srcs:
                    if s_item not in merged_sources:
                        merged_sources.append(s_item)
        for scalar_key in ("source_name", "source_path", "source"):
            if scalar_key in src:
                raw_sc = src[scalar_key]
                if type(raw_sc) is not str:
                    raise TypeError(
                        f"{src_label}.{scalar_key} must be str; got {type(raw_sc).__name__}"
                    )
                rec_sc = validate_source_names_fail_closed((raw_sc,))
                for s_item in rec_sc:
                    if s_item not in merged_sources:
                        merged_sources.append(s_item)
        # T6D-H-P0-02: Reconcile declared causal dates against caller cutoff & observed max!
        for day_key in ("max_epoch_day", "actual_train_end_day"):
            if day_key in src:
                dec_day = _validate_day_seal_scalar(
                    src[day_key], label=f"{src_label}.{day_key}", protocol_mode=pm
                )
                if day_key == "actual_train_end_day":
                    if dec_day != validated_train_end:
                        raise V15BSealError(
                            f"CONFLICTING_TRAIN_END[{src_label}]: "
                            f"declared={dec_day} != argument={validated_train_end}"
                        )
                else:
                    declared_max_epoch_days.append((src_label, dec_day))
    if len({d for _, d in declared_max_epoch_days}) > 1:
        raise V15BSealError(
            f"CONFLICTING_MAX_DAY: bundle vs receipt disagree {declared_max_epoch_days!r}"
        )
    validated_sources = tuple(merged_sources)

    if "epoch_days" in sanitizer_bundle:
        days_raw = sanitizer_bundle["epoch_days"]
    elif "day_int" in sanitizer_bundle:
        days_raw = sanitizer_bundle["day_int"]
    else:
        raise V15BFormatError("sanitizer_bundle missing 'epoch_days'/'day_int'")

    # T6D-H-P0-01: Snapshot `epoch_days` once before validation & reuse for provenance + write!
    days_snap = (
        _narrow_integer_to_int64(np.asarray(days_raw), label="epoch_days").reshape(-1).copy()
    )
    _, obs_max = validate_epoch_days_sealed(
        days_snap, max_allowed_day=MODE_A_DISCOVERY_MAX_DAY, protocol_mode=pm
    )
    for src_label, dec_max in declared_max_epoch_days:
        if dec_max != obs_max:
            raise V15BSealError(
                f"CONFLICTING_MAX_DAY[{src_label}]: declared={dec_max} != observed={obs_max}"
            )
    if validated_train_end > obs_max:
        raise V15BSealError(
            f"CONFLICTING_TRAIN_END: actual_train_end_day={validated_train_end} > "
            f"observed_max={obs_max}"
        )
    cpu_only_exact = {
        "close_px",
        "open_px",
        "prev_close_px",
        "target_returns",
        "target_valid_mask",
        "target_valid_h",
        *TERMINAL_EVENT_KEYS,
    }
    cpu_only_prefixes = ("sim_real_", "ssl_next_", "terminal_event_", "terminal_events_")

    if "gpu_neural" in sanitizer_bundle:
        gpu_map = dict(sanitizer_bundle["gpu_neural"])
        cpu_map = dict(sanitizer_bundle.get("cpu_eval_tape") or {})
        meta_map = dict(sanitizer_bundle.get("meta") or {})
    elif "arrays" in sanitizer_bundle and isinstance(sanitizer_bundle["arrays"], Mapping):
        gpu_map = {}
        cpu_map = {}
        meta_map = {}
        for k, v in sanitizer_bundle["arrays"].items():
            ks = str(k)
            if ks in ("day_int", "split_id", "is_segment_start", "row_ptr"):
                meta_map[ks] = v
            elif (
                ks in cpu_only_exact
                or any(ks.startswith(p) for p in cpu_only_prefixes)
                or ks.endswith("_fp64")
                or (isinstance(v, np.ndarray) and v.dtype == np.float64)
            ):
                cpu_map[ks] = v
            else:
                gpu_map[ks] = v
    else:
        raise V15BFormatError("sanitizer_bundle must provide 'gpu_neural' or 'arrays' mapping")

    layout: Literal["dense", "active_csr"] = (
        "active_csr"
        if (sanitizer_bundle.get("storage_layout") == "active_csr" or "row_ptr" in meta_map)
        else "dense"
    )
    san_meta = dict(receipt_map)
    san_meta["sanitizer_version"] = str(sanitizer_version)
    if "titans_table_cap" not in san_meta and breadth > 0:
        u_seen = int(sanitizer_bundle.get("unique_asset_count", 4 * int(breadth)))
        san_meta["titans_table_cap"] = compute_clamped_titans_table_cap(breadth, u_seen)

    prov = V15BProvenance(
        dataset_sha256=str(dataset_sha256),
        sanitizer_version=str(sanitizer_version),
        market=str(market),
        era=str(era),
        max_epoch_day=obs_max,
        reserve_excluded=resolved_reserve_excluded,
        dtype_strict_fp32=resolved_dtype_strict_fp32,
        breadth=int(breadth),
        history_mode=str(history_mode),
        actual_train_end_day=validated_train_end,
        storage_layout=layout,
        code_sha256=str(code_sha256),
        config_sha256=str(config_sha256),
        source_names=validated_sources,
        protocol_mode=pm,
    )
    return write_v15b_slab(
        out_path,
        provenance=prov,
        epoch_days=days_snap,
        gpu_neural=gpu_map,
        cpu_eval_tape=cpu_map,
        meta_arrays=meta_map,
        metadata=san_meta,
    )


# ---------------------------------------------------------------------------
# Pinned-Memory Async 1-In-Flight Double-Buffer Prefetcher (CPU & CUDA)
# ---------------------------------------------------------------------------


def snapshot_immutable_origin(
    batch: Mapping[str, Any],
    keys: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Clone minimal origin fields into independent owned storage (`T6A-P0-04` lag-2 safety).

    Prevents lag-2 `MaturedOriginQueue` entries from ever aliasing 2-slot staging buffers
    when `PinnedDoubleBufferPrefetcher.iter_sessions()` recycles slot `(pos + 2) & 1`.
    """
    sel = tuple(batch.keys()) if keys is None else tuple(keys)
    out: dict[str, Any] = {}
    for k in sel:
        v = batch[k]
        if isinstance(v, np.ndarray):
            c = np.array(v, copy=True)
            c.setflags(write=False)
            out[k] = c
        elif hasattr(v, "detach") and hasattr(v, "clone"):
            out[k] = v.detach().clone()
        else:
            out[k] = v
    return out


class PinnedDoubleBufferPrefetcher:
    """Zero-alloc 2-slot async H2D prefetcher reading strictly `gpu_neural` keys from `.v15b`.

    - Never touches `cpu_eval_tape` keys (eliminates 85 B/asset dead VRAM waste!).
    - Pre-allocates fixed 2-slot pinned host & device buffers for BOTH dense `[T, N, ...]`
      and Active-CSR (`max_row_len`) layouts — ZERO per-session `torch.empty` allocations!
    - Lightweight origin-ID keys (`uid`, `asset_uid`, `asset_ids`, `col_idx`, plus any custom
      `origin_keys`) are cloned on yield so lag-2 `MaturedOrigin` consumers NEVER alias slot
      reuses (`T6A-P0-04`). For arbitrary payload fields, call `snapshot_immutable_origin()`.
    """

    def __init__(
        self,
        slab: V15BMmapSlab,
        *,
        device: str = "cpu",
        keys: Sequence[str] | None = None,
        profiler: V15HyperProfiler | None = None,
        as_torch: bool = True,
        origin_keys: Sequence[str] | None = None,
    ) -> None:
        self.slab = slab
        self.keys: tuple[str, ...] = (
            tuple(keys) if keys is not None else slab.keys(slab="gpu_neural")
        )
        if not self.keys:
            raise V15BFormatError("PinnedDoubleBufferPrefetcher requires >= 1 gpu_neural key")
        for k in self.keys:
            sp = slab.specs.get(k)
            if sp is None:
                raise KeyError(f"Key {k!r} not in .v15b slab")
            if sp.slab != "gpu_neural":
                raise V15BSealError(
                    f"CPU_ONLY_KEY_UPLOAD_FORBIDDEN: key {k!r} belongs to slab={sp.slab!r}"
                )
        self.profiler = profiler
        self.as_torch = bool(as_torch)
        if isinstance(origin_keys, (str, bytes)):
            raise TypeError("origin_keys must be a sequence of key names, not str/bytes")
        extra_origin = frozenset(origin_keys or ())
        available_keys = frozenset(self.keys)
        unknown_origin = extra_origin - available_keys
        if unknown_origin:
            raise KeyError(f"Unknown origin_keys not in prefetcher keys: {sorted(unknown_origin)}")
        self._origin_keys: frozenset[str] = (
            _DEFAULT_IMMUTABLE_ORIGIN_KEYS & available_keys
        ) | extra_origin
        self.is_csr = slab.provenance.storage_layout == "active_csr"
        self.row_ptr: np.ndarray | None = slab.array("row_ptr") if self.is_csr else None
        if self.is_csr:
            if self.row_ptr is None or self.row_ptr.ndim != 1 or self.row_ptr.size < 2:
                raise V15BFormatError("Active-CSR slab requires 1D row_ptr of length T + 1")
            if int(self.row_ptr[0]) != 0 or bool(np.any(np.diff(self.row_ptr) < 0)):
                raise V15BFormatError("Active-CSR row_ptr must start at 0 and be non-decreasing")
            nnz_total = int(self.row_ptr[-1])
            for k in self.keys:
                if int(slab.array(k).shape[0]) != nnz_total:
                    raise V15BFormatError(
                        f"Active-CSR NNZ mismatch for {k!r}: "
                        f"{slab.array(k).shape[0]} != {nnz_total}"
                    )
            self.n_sessions = int(self.row_ptr.size - 1)
            self._max_row_len = int(np.max(np.diff(self.row_ptr)))
        else:
            n_days = int(slab.array("day_int").size)
            first_arr = slab.array(self.keys[0])
            self.n_sessions = n_days
            for k in self.keys:
                arr_k = slab.array(k)
                if arr_k.ndim < 1 or int(arr_k.shape[0]) != n_days:
                    raise V15BFormatError(
                        f"DENSE_SESSION_LEN_MISMATCH[{k}]: shape={arr_k.shape}, "
                        f"expected leading dim T={n_days}"
                    )
            self._max_row_len = int(first_arr.shape[1]) if first_arr.ndim >= 2 else 1

        self.device_str = str(device)
        self._torch: Any = None
        self._device: Any = None
        self._is_cuda = False
        self._copy_stream: Any = None
        self._copy_done_events: list[Any] = []
        self._compute_done_events: list[Any] = []
        self._extra_consumer_events: list[list[Any]] = [[], []]
        self._slot_copy_pending: list[bool] = [False, False]
        self._slot_compute_recorded: list[bool] = [False, False]
        self._host_slots: list[dict[str, Any]] = [{}, {}]
        self._dev_slots: list[dict[str, Any]] = [{}, {}]
        self.total_h2d_bytes: int = 0

        if self.as_torch:
            import torch

            self._torch = torch
            self._device = torch.device(self.device_str)
            self._is_cuda = bool(self._device.type == "cuda" and torch.cuda.is_available())
            if self._is_cuda:
                self._copy_stream = torch.cuda.Stream(device=self._device)
                self._copy_done_events = [torch.cuda.Event(), torch.cuda.Event()]
                self._compute_done_events = [torch.cuda.Event(), torch.cuda.Event()]

            # Pre-allocate fixed 2-slot host & device staging buffers for BOTH dense & Active-CSR
            # (ZERO dynamic `torch.empty` allocations in Active-CSR hot loop!).
            max_csr_rows = max(1, int(self._max_row_len))
            for slot_i in (0, 1):
                for k in self.keys:
                    arr = slab.array(k)
                    slice_shape = (
                        (max_csr_rows, *arr.shape[1:]) if self.is_csr else tuple(arr.shape[1:])
                    )
                    t_dt = torch.from_numpy(np.empty((0,), dtype=arr.dtype)).dtype
                    h_buf = torch.empty(slice_shape, dtype=t_dt, pin_memory=self._is_cuda)
                    self._host_slots[slot_i][k] = h_buf
                    if self._is_cuda:
                        self._dev_slots[slot_i][k] = torch.empty(
                            slice_shape, dtype=t_dt, device=self._device
                        )

    def register_consumer_stream_done(self, slot_i: int, stream: Any) -> None:
        """Record an additional multi-lane CUDA consumer completion event for `slot_i`."""
        if not self._is_cuda or self._torch is None:
            return
        ev = self._torch.cuda.Event()
        ev.record(stream)
        self._extra_consumer_events[int(slot_i) & 1].append(ev)

    def _slice_session_np(self, k: str, session_idx: int) -> np.ndarray:
        arr = self.slab.array(k)
        if self.is_csr and self.row_ptr is not None:
            lo = int(self.row_ptr[session_idx])
            hi = int(self.row_ptr[session_idx + 1])
            return arr[lo:hi]
        return arr[session_idx]

    def _stage_slot(self, slot_i: int, session_idx: int) -> dict[str, Any]:
        bytes_this_step = 0
        t_start = time.perf_counter_ns()
        if not self.as_torch:
            out_np = {k: self._slice_session_np(k, session_idx) for k in self.keys}
            bytes_this_step = sum(int(v.nbytes) for v in out_np.values())
            self.total_h2d_bytes += bytes_this_step
            return out_np

        torch = self._torch
        out_slot: dict[str, Any] = {}
        if self._is_cuda and self._copy_stream is not None:
            # Non-blocking query first; synchronize ONLY if DMA from 2 steps ago is still in flight.
            if self._slot_copy_pending[slot_i]:
                ev_copy = self._copy_done_events[slot_i]
                if not ev_copy.query():
                    ev_copy.synchronize()
                self._slot_copy_pending[slot_i] = False
            # Device-side waits for ALL consumer streams touching `dev_slots[slot_i]` (0 CPU stall).
            if self._slot_compute_recorded[slot_i]:
                self._copy_stream.wait_event(self._compute_done_events[slot_i])
                self._slot_compute_recorded[slot_i] = False
            if self._extra_consumer_events[slot_i]:
                for ev_lane in self._extra_consumer_events[slot_i]:
                    self._copy_stream.wait_event(ev_lane)
                self._extra_consumer_events[slot_i].clear()
            with torch.cuda.stream(self._copy_stream):
                for k in self.keys:
                    src_np = self._slice_session_np(k, session_idx)
                    bytes_this_step += int(src_np.nbytes)
                    h_buf = self._host_slots[slot_i][k]
                    d_buf = self._dev_slots[slot_i][k]
                    if not self.is_csr:
                        h_buf.numpy()[...] = src_np
                        d_buf.copy_(h_buf, non_blocking=True)
                        out_slot[k] = d_buf
                    else:
                        n_rows = int(src_np.shape[0])
                        if n_rows > 0:
                            h_view = h_buf[:n_rows]
                            d_view = d_buf[:n_rows]
                            h_view.numpy()[...] = src_np
                            d_view.copy_(h_view, non_blocking=True)
                            out_slot[k] = d_view
                        else:
                            out_slot[k] = d_buf[:0]
                self._copy_done_events[slot_i].record(self._copy_stream)
                self._slot_copy_pending[slot_i] = True
        else:
            for k in self.keys:
                src_np = self._slice_session_np(k, session_idx)
                bytes_this_step += int(src_np.nbytes)
                h_buf = self._host_slots[slot_i][k]
                if not self.is_csr:
                    h_buf.numpy()[...] = src_np
                    out_slot[k] = h_buf
                else:
                    n_rows = int(src_np.shape[0])
                    if n_rows > 0:
                        h_view = h_buf[:n_rows]
                        h_view.numpy()[...] = src_np
                        out_slot[k] = h_view
                    else:
                        out_slot[k] = h_buf[:0]

        self.total_h2d_bytes += bytes_this_step
        if self.profiler is not None and self.profiler.enabled:
            dt_ns = max(1, time.perf_counter_ns() - t_start)
            self.profiler.record_transfer("h2d", bytes_this_step, dt_ns)
        return out_slot

    def iter_sessions(
        self, indices: Sequence[int] | None = None
    ) -> Iterator[tuple[int, dict[str, Any]]]:
        """Yield `(session_idx, batch_dict)` with 1-in-flight async prefetch overlap."""
        idx_list = list(range(self.n_sessions)) if indices is None else [int(i) for i in indices]
        if not idx_list:
            return
        for idx in idx_list:
            if idx < 0 or idx >= self.n_sessions:
                raise IndexError(f"session index {idx} out of range [0, {self.n_sessions})")

        # Prime slot 0
        staged: list[dict[str, Any] | None] = [None, None]
        staged[0] = self._stage_slot(0, idx_list[0])
        for pos, cur_idx in enumerate(idx_list):
            cur_slot = pos & 1
            nxt_slot = (pos + 1) & 1
            # Wait on current slot copy BEFORE reading/cloning origin keys!
            batch = staged[cur_slot]
            if batch is None:  # pragma: no cover
                raise RuntimeError("Prefetcher slot unexpectedly empty")
            if self._is_cuda and self._copy_done_events:
                cur_stream = self._torch.cuda.current_stream(self._device)
                cur_stream.wait_event(self._copy_done_events[cur_slot])
            # Clone lightweight origin-ID keys so lag-2 `MaturedOrigin` NEVER aliases slot reuse!
            if self._origin_keys and self.as_torch:
                yield_batch = dict(batch)
                for ok in self._origin_keys:
                    yield_batch[ok] = batch[ok].detach().clone()
            else:
                yield_batch = batch
            # Overlap next session H2D copy BEFORE compute consumes current slot!
            if pos + 1 < len(idx_list):
                staged[nxt_slot] = self._stage_slot(nxt_slot, idx_list[pos + 1])
            try:
                yield cur_idx, yield_batch
            finally:
                if self._is_cuda and self._compute_done_events:
                    self._compute_done_events[cur_slot].record(
                        self._torch.cuda.current_stream(self._device)
                    )
                    self._slot_compute_recorded[cur_slot] = True


# ---------------------------------------------------------------------------
# `V15HyperProfiler`: Obsessive Bare-Metal & Mathematical Watchdog Profiler
# ---------------------------------------------------------------------------


class _NoopSpanContext:
    """Zero-allocation singleton context manager for literal `0-ULP` OFF profiling."""

    __slots__ = ()

    def __enter__(self) -> _NoopSpanContext:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


_NOOP_SPAN = _NoopSpanContext()


@dataclass
class _SpanAccumulator:
    name: str
    count: int = 0
    total_wall_ns: int = 0
    max_wall_ms: float = 0.0
    wall_samples_ms: list[float] = field(default_factory=list)
    total_gpu_ms: float = 0.0
    gpu_count: int = 0
    peak_vram_alloc_mib: float = 0.0
    peak_vram_res_mib: float = 0.0
    peak_rss_mib: float = 0.0


@dataclass(frozen=True)
class ProfilerThresholds:
    """Configurable fail-closed watchdog bounds for mathematical & hardware anomalies."""

    grad_max_norm: float = 1e4
    grad_min_norm: float = 0.0
    max_update_to_weight_ratio: float = 0.25
    min_update_to_weight_ratio: float = 0.0
    min_effective_rank_pr: float = 1.5
    loss_spike_mult: float = 5.0
    max_cudagraph_recaptures: int = 0
    max_vram_reserved_mib: float = 5400.0
    max_samples_per_span: int = 4096
    max_pending_cuda_events: int = 4096


def _current_rss_mib() -> float:
    """Fast low-overhead host RSS query in MiB (`/proc/self/statm` -> `getrusage` fallback)."""
    statm = Path("/proc/self/statm")
    if statm.is_file():
        try:
            parts = statm.read_text(encoding="ascii").split()
            if len(parts) >= 2:
                return float(int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / float(1024 * 1024)
        except OSError:
            pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _to_numpy_fp64_readonly(obj: Any) -> np.ndarray:
    """Convert NumPy array or PyTorch Tensor safely to FP64 NumPy without mutating autograd."""
    if isinstance(obj, np.ndarray):
        return obj.astype(np.float64, copy=False)
    if hasattr(obj, "detach") and hasattr(obj, "cpu"):
        if bool(getattr(obj, "is_cuda", False)):
            tm = sys.modules.get("torch")
            if (
                tm is not None
                and hasattr(tm, "cuda")
                and tm.cuda.is_available()
                and tm.cuda.is_current_stream_capturing()
            ):
                raise V15BError(
                    "CUDA_GRAPH_CAPTURE_HOST_SYNC_FORBIDDEN: diagnostic watchdogs must not "
                    "invoke `.cpu().numpy()` during active CUDAGraph capture"
                )
        return obj.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(obj, dtype=np.float64)


def _fp32_bits_u32(val: float) -> int:
    """Return exact IEEE-754 binary32 uint32 bit pattern for a Python/NumPy float."""
    arr = np.array([val], dtype=np.float32)
    return int(arr.view(np.uint32)[0])


def _probe_backend_tf32_state(be: Any) -> tuple[bool | None, bool]:
    """Return `(tf32_enabled, observable)` distinguishing missing controls from disabled TF32.

    Reads PyTorch 2.14 `fp32_precision` exclusively when present, falling back to legacy
    `allow_tf32` only when `fp32_precision` is absent. Returns `(None, False)` if the backend
    object is missing or exposes neither valid control attribute.
    """
    if be is None:
        return None, False
    if hasattr(be, "fp32_precision"):
        prec = getattr(be, "fp32_precision", None)
        if type(prec) is not str or not prec.strip():
            return None, False
        return prec.strip().lower() != "ieee", True
    if hasattr(be, "allow_tf32"):
        val = getattr(be, "allow_tf32", None)
        if type(val) is not bool:
            return None, False
        return val, True
    return None, False


def _backend_tf32_enabled(be: Any) -> bool:
    """Fail-closed TF32 predicate (`True` when TF32 is active OR precision control unobservable)."""
    enabled, observable = _probe_backend_tf32_state(be)
    if not observable:
        return True
    return bool(enabled)


def _inspect_torch_tf32_state(tm: Any) -> dict[str, Any]:
    """Inspect all required CUDA matmul & cuDNN (incl. conv/rnn) precision controls fail-closed."""
    backends = getattr(tm, "backends", None)
    cuda_be = getattr(backends, "cuda", None) if backends is not None else None
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(backends, "cudnn", None) if backends is not None else None
    cudnn_conv_be = getattr(cudnn_be, "conv", None) if cudnn_be is not None else None
    cudnn_rnn_be = getattr(cudnn_be, "rnn", None) if cudnn_be is not None else None

    missing_backends = bool(cuda_be is None or matmul_be is None or cudnn_be is None)
    mm_tf32, mm_obs = _probe_backend_tf32_state(matmul_be)
    cudnn_tf32, cudnn_obs = _probe_backend_tf32_state(cudnn_be)
    cudnn_uses_modern = cudnn_be is not None and hasattr(cudnn_be, "fp32_precision")
    if cudnn_uses_modern:
        conv_tf32, conv_obs = _probe_backend_tf32_state(cudnn_conv_be)
        rnn_tf32, rnn_obs = _probe_backend_tf32_state(cudnn_rnn_be)
    else:
        if cudnn_conv_be is not None:
            conv_tf32, conv_obs = _probe_backend_tf32_state(cudnn_conv_be)
        else:
            conv_tf32, conv_obs = False, True
        if cudnn_rnn_be is not None:
            rnn_tf32, rnn_obs = _probe_backend_tf32_state(cudnn_rnn_be)
        else:
            rnn_tf32, rnn_obs = False, True

    missing_precision_controls = bool(
        missing_backends or not mm_obs or not cudnn_obs or not conv_obs or not rnn_obs
    )
    allow_tf32_mm = bool(mm_tf32) if mm_obs else True
    allow_tf32_cudnn = bool(
        (cudnn_tf32 if cudnn_obs else True)
        or (conv_tf32 if conv_obs else True)
        or (rnn_tf32 if rnn_obs else True)
    )
    return {
        "cuda_be": cuda_be,
        "matmul_be": matmul_be,
        "cudnn_be": cudnn_be,
        "missing_backends": missing_backends,
        "missing_precision_controls": missing_precision_controls,
        "allow_tf32_matmul": allow_tf32_mm,
        "allow_tf32_cudnn": allow_tf32_cudnn,
    }


def _probe_autocast_enabled(tm: Any) -> bool:
    """Detect active autocast across PyTorch 2.14 & synthetic mocks without DeprecationWarnings."""
    ac_fn = getattr(tm, "is_autocast_enabled", None)
    if callable(ac_fn):
        called_with_dev = False
        for dev_type in ("cuda", "cpu"):
            try:
                if bool(ac_fn(dev_type)):
                    return True
                called_with_dev = True
            except TypeError:
                break
        if not called_with_dev:
            if bool(ac_fn()):
                return True
        else:
            try:
                if bool(ac_fn()):
                    return True
            except TypeError:
                pass
    else:
        cpu_ac_fn = getattr(tm, "is_autocast_cpu_enabled", None)
        if callable(cpu_ac_fn) and bool(cpu_ac_fn()):
            return True
    cuda_mod = getattr(tm, "cuda", None)
    cuda_ac_fn = getattr(cuda_mod, "is_autocast_enabled", None) if cuda_mod is not None else None
    if callable(cuda_ac_fn) and bool(cuda_ac_fn()):
        return True
    return False


def _safe_fp64_l2_norm(flat_fin: np.ndarray) -> float:
    """Overflow/underflow-safe FP64 L2 norm for arbitrary finite magnitudes (`1e-250..1e+250`)."""
    if flat_fin.size == 0:
        return 0.0
    scale = float(np.max(np.abs(flat_fin)))
    if scale == 0.0:
        return 0.0
    scaled_norm = float(np.linalg.norm(flat_fin / scale))
    val = scale * scaled_norm
    return val if math.isfinite(val) else float(np.finfo(np.float64).max)


class _ActiveSpan:
    __slots__ = (
        "_prof",
        "_full_name",
        "_cuda_sync",
        "_t0_ns",
        "_start_ev",
        "_end_ev",
        "_record_cuda",
    )

    def __init__(self, prof: V15HyperProfiler, full_name: str, *, cuda_sync: bool = False) -> None:
        self._prof = prof
        self._full_name = full_name
        self._cuda_sync = cuda_sync
        self._t0_ns = 0
        self._start_ev: Any = None
        self._end_ev: Any = None
        self._record_cuda = False

    def __enter__(self) -> _ActiveSpan:
        self._prof._span_stack.append(self._full_name)
        if self._prof._cuda_ready and self._prof.enable_cuda_events:
            torch = self._prof._torch
            if not torch.cuda.is_current_stream_capturing():
                self._record_cuda = True
                self._start_ev = torch.cuda.Event(enable_timing=True)
                self._end_ev = torch.cuda.Event(enable_timing=True)
                self._start_ev.record()
        self._t0_ns = time.perf_counter_ns()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        wall_ns = max(0, time.perf_counter_ns() - self._t0_ns)
        try:
            if self._record_cuda and self._end_ev is not None:
                self._end_ev.record()
                if self._cuda_sync:
                    self._end_ev.synchronize()
                    gpu_ms = float(self._start_ev.elapsed_time(self._end_ev))
                    self._prof._commit_span(self._full_name, wall_ns, gpu_ms=gpu_ms)
                else:
                    if (
                        len(self._prof._pending_cuda_events)
                        >= self._prof.thresholds.max_pending_cuda_events
                    ):
                        self._prof.flush_cuda_events(blocking=False)
                    if (
                        len(self._prof._pending_cuda_events)
                        < self._prof.thresholds.max_pending_cuda_events
                    ):
                        self._prof._pending_cuda_events.append(
                            (self._full_name, self._start_ev, self._end_ev)
                        )
                    self._prof._commit_span(self._full_name, wall_ns, gpu_ms=None)
            else:
                self._prof._commit_span(self._full_name, wall_ns, gpu_ms=None)
        finally:
            if self._prof._span_stack:
                self._prof._span_stack.pop()


# Thermal / hardware-slowdown NVML clock throttle bitmask (excludes benign GpuIdle=0x1)
_NVML_THERMAL_OR_HW_THROTTLE_MASK: int = 0x00000000000001E8


def _finite_float_or_none(val: Any, *, digits: int | None = None) -> float | None:
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return round(fv, digits) if digits is not None else fv


class NVMLTelemetrySampler:
    """Direct C-API `pynvml` hardware telemetry sampler (~0.35 ms, `0` subprocesses, lazy import).

    Strictly preserves `TORCH_LOADED=False` and `PYNVML_LOADED=False` on module import:
    `pynvml` is lazily imported ONLY inside `_ensure_init()` when `enabled=True`. Fails
    gracefully on CPU-only / headless / non-NVML hosts without ever raising or spawning
    `nvidia-smi` subprocesses.
    """

    def __init__(
        self,
        *,
        device_index: int = 0,
        enabled: bool = True,
        nvml_module: Any | None = None,
    ) -> None:
        if isinstance(device_index, bool) or not isinstance(device_index, int) or device_index < 0:
            raise ValueError(f"device_index must be a non-negative int; got {device_index!r}")
        self.device_index: int = int(device_index)
        self.enabled: bool = bool(enabled)
        self._injected_nvml: Any | None = nvml_module
        self._nvml: Any | None = None
        self._handle: Any | None = None
        self._init_attempted: bool = False
        self._available: bool = False
        self._owns_init: bool = False
        self._unavailable_reason: str | None = None

    @property
    def available(self) -> bool:
        return bool(self._available)

    @property
    def unavailable_reason(self) -> str | None:
        return self._unavailable_reason

    def _ensure_init(self) -> bool:
        if not self.enabled:
            return False
        if self._init_attempted:
            return self._available
        self._init_attempted = True
        try:
            nvml = self._injected_nvml
            if nvml is None:
                import pynvml as nvml  # noqa: PLC0415 - strict lazy C-API import
            nvml.nvmlInit()
            self._nvml = nvml
            self._owns_init = True
            handle = nvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._handle = handle
            self._available = True
            self._unavailable_reason = None
        except Exception as exc:
            self._unavailable_reason = f"{type(exc).__name__}: {exc}"
            if self._owns_init and self._nvml is not None:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
            self._owns_init = False
            self._nvml = None
            self._handle = None
            self._available = False
        return self._available

    def sample(self) -> dict[str, Any]:
        """Poll GPU SM/MEM utilization, power, temp, throttle mask & VRAM via direct NVML C-API."""
        if not self.enabled:
            return {
                "enabled": False,
                "available": False,
                "backend": "disabled",
                "device_index": self.device_index,
                "sm_util_pct": None,
                "mem_bw_util_pct": None,
                "power_w": None,
                "temp_c": None,
                "throttle_reasons_mask": None,
                "throttle_reasons_hex": None,
                "vram_used_mib": None,
                "vram_total_mib": None,
                "ecc_supported": False,
                "ecc_sbe_count": None,
                "ecc_dbe_count": None,
                "poll_latency_us": 0.0,
            }
        if not self._ensure_init() or self._nvml is None or self._handle is None:
            return {
                "enabled": True,
                "available": False,
                "backend": "unavailable",
                "device_index": self.device_index,
                "sm_util_pct": None,
                "mem_bw_util_pct": None,
                "power_w": None,
                "temp_c": None,
                "throttle_reasons_mask": None,
                "throttle_reasons_hex": None,
                "vram_used_mib": None,
                "vram_total_mib": None,
                "ecc_supported": False,
                "ecc_sbe_count": None,
                "ecc_dbe_count": None,
                "poll_latency_us": 0.0,
                "reason": self._unavailable_reason,
            }

        nvml = self._nvml
        handle = self._handle
        t0_ns = time.perf_counter_ns()

        sm_util_pct: float | None = None
        mem_bw_util_pct: float | None = None
        try:
            util = nvml.nvmlDeviceGetUtilizationRates(handle)
            sm_util_pct = _finite_float_or_none(getattr(util, "gpu", None), digits=2)
            mem_bw_util_pct = _finite_float_or_none(getattr(util, "memory", None), digits=2)
        except Exception:
            pass

        vram_used_mib: float | None = None
        vram_total_mib: float | None = None
        try:
            mem = nvml.nvmlDeviceGetMemoryInfo(handle)
            mib = float(1024 * 1024)
            vram_used_mib = _finite_float_or_none(float(mem.used) / mib, digits=2)
            vram_total_mib = _finite_float_or_none(float(mem.total) / mib, digits=2)
        except Exception:
            pass

        power_w: float | None = None
        try:
            power_mw = nvml.nvmlDeviceGetPowerUsage(handle)
            power_w = _finite_float_or_none(float(power_mw) / 1000.0, digits=2)
        except Exception:
            pass

        temp_c: float | None = None
        try:
            sensor = int(getattr(nvml, "NVML_TEMPERATURE_GPU", 0))
            temp_c = _finite_float_or_none(nvml.nvmlDeviceGetTemperature(handle, sensor), digits=2)
        except Exception:
            pass

        throttle_mask: int | None = None
        throttle_hex: str | None = None
        for fn_name in (
            "nvmlDeviceGetCurrentClocksThrottleReasons",
            "nvmlDeviceGetCurrentClocksEventReasons",
        ):
            fn = getattr(nvml, fn_name, None)
            if callable(fn):
                try:
                    raw_mask = int(fn(handle))
                    if raw_mask >= 0:
                        throttle_mask = raw_mask
                        throttle_hex = f"0x{raw_mask:016x}"
                        break
                except Exception:
                    continue

        ecc_supported: bool = False
        ecc_sbe_count: int | None = None
        ecc_dbe_count: int | None = None
        get_ecc_mode = getattr(nvml, "nvmlDeviceGetEccMode", None)
        get_ecc_tot = getattr(nvml, "nvmlDeviceGetTotalEccErrors", None)
        if callable(get_ecc_mode) and callable(get_ecc_tot):
            try:
                cur_ecc, _pend_ecc = get_ecc_mode(handle)
                feat_en = int(getattr(nvml, "NVML_FEATURE_ENABLED", 1))
                if int(cur_ecc) == feat_en:
                    sbe_t = int(getattr(nvml, "NVML_MEMORY_ERROR_TYPE_CORRECTED", 0))
                    dbe_t = int(getattr(nvml, "NVML_MEMORY_ERROR_TYPE_UNCORRECTED", 1))
                    c_cands = (
                        int(getattr(nvml, "NVML_AGGREGATE_ECC", 1)),
                        int(getattr(nvml, "NVML_VOLATILE_ECC", 0)),
                    )
                    for c_type in c_cands:
                        try:
                            sbe_v = int(get_ecc_tot(handle, sbe_t, c_type))
                            dbe_v = int(get_ecc_tot(handle, dbe_t, c_type))
                            if sbe_v >= 0 and dbe_v >= 0:
                                ecc_supported = True
                                ecc_sbe_count = sbe_v
                                ecc_dbe_count = dbe_v
                                break
                        except Exception:
                            continue
            except Exception:
                # Non-ECC GPUs (e.g. GeForce RTX 5050) report NotSupported -> keep None, NEVER 0!
                ecc_supported = False
                ecc_sbe_count = None
                ecc_dbe_count = None

        poll_us = max(0.0, float(time.perf_counter_ns() - t0_ns) / 1000.0)
        return {
            "enabled": True,
            "available": True,
            "backend": "pynvml_capi",
            "device_index": self.device_index,
            "sm_util_pct": sm_util_pct,
            "mem_bw_util_pct": mem_bw_util_pct,
            "power_w": power_w,
            "temp_c": temp_c,
            "throttle_reasons_mask": throttle_mask,
            "throttle_reasons_hex": throttle_hex,
            "vram_used_mib": vram_used_mib,
            "vram_total_mib": vram_total_mib,
            "ecc_supported": ecc_supported,
            "ecc_sbe_count": ecc_sbe_count,
            "ecc_dbe_count": ecc_dbe_count,
            "poll_latency_us": round(poll_us, 2),
        }

    def close(self) -> None:
        if self._owns_init and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
        self._owns_init = False
        self._available = False
        self._handle = None
        self._nvml = None

    def __enter__(self) -> NVMLTelemetrySampler:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class V15HyperProfiler:
    """Hierarchical bare-metal + mathematical watchdog profiler (`0-ULP` when OFF)."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        jsonl_path: str | Path | None = None,
        enable_cuda_events: bool = True,
        fail_fast_anomalies: bool = False,
        thresholds: ProfilerThresholds | None = None,
        sample_rss_every: int = 16,
        enable_nvml: bool = False,
        nvml_device_index: int = 0,
        sample_nvml_every: int = 16,
        nvml_module: Any | None = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self.enable_cuda_events = bool(enable_cuda_events)
        self.fail_fast_anomalies = bool(fail_fast_anomalies)
        self.thresholds = thresholds or ProfilerThresholds()
        self.sample_rss_every = max(1, int(sample_rss_every))
        self.enable_nvml = bool(enable_nvml)
        self.nvml_device_index = int(nvml_device_index)
        self.sample_nvml_every = max(1, int(sample_nvml_every))

        self._span_stack: list[str] = []
        self._spans: dict[str, _SpanAccumulator] = {}
        self._pending_cuda_events: list[tuple[str, Any, Any]] = []
        self._anomalies: list[dict[str, Any]] = []
        self._transfers: dict[str, list[int]] = {"h2d": [0, 0], "d2h": [0, 0]}  # [bytes, ns]
        self._loss_ema: dict[str, float] = {}
        self._cudagraph_recaptures: dict[str, int] = {}
        self._cudagraph_replays: dict[str, int] = {}
        self._event_fh: Any = None
        self._torch: Any = None
        self._cuda_ready: bool = False

        self._nvml_sampler: NVMLTelemetrySampler | None = None
        self._nvml_samples_count: int = 0
        self._nvml_sm_count: int = 0
        self._nvml_sm_sum: float = 0.0
        self._nvml_sm_max: float = 0.0
        self._nvml_mem_bw_count: int = 0
        self._nvml_mem_bw_sum: float = 0.0
        self._nvml_mem_bw_max: float = 0.0
        self._nvml_power_count: int = 0
        self._nvml_power_sum: float = 0.0
        self._nvml_power_max: float = 0.0
        self._nvml_temp_max: float | None = None
        self._nvml_vram_used_max: float | None = None
        self._nvml_poll_us_sum: float = 0.0
        self._nvml_poll_us_max: float = 0.0
        self._nvml_throttle_events: int = 0
        self._nvml_last_sample: dict[str, Any] | None = None

        if self.enabled:
            if self.jsonl_path is not None:
                self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                self._event_fh = self.jsonl_path.open("a", encoding="utf-8")
            # Detect CUDA strictly without importing torch if not already loaded!
            if "torch" in sys.modules:
                torch_mod = sys.modules["torch"]
                self._torch = torch_mod
                self._cuda_ready = bool(
                    hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available()
                )
            if self.enable_nvml:
                self._nvml_sampler = NVMLTelemetrySampler(
                    device_index=self.nvml_device_index,
                    enabled=True,
                    nvml_module=nvml_module,
                )

    def bind_torch(self, torch_mod: Any | None = None) -> None:
        """Explicitly enable CUDA event/VRAM hooks when caller already uses PyTorch."""
        if not self.enabled:
            return
        if torch_mod is None:
            import torch as torch_mod
        self._torch = torch_mod
        self._cuda_ready = bool(hasattr(torch_mod, "cuda") and torch_mod.cuda.is_available())

    def span(self, name: str, *, cuda_sync: bool = False) -> Any:
        """Hierarchical span context manager (returns `_NOOP_SPAN` when `enabled=False`)."""
        if not self.enabled:
            return _NOOP_SPAN
        full_name = f"{self._span_stack[-1]}/{name}" if self._span_stack else str(name)
        return _ActiveSpan(self, full_name, cuda_sync=cuda_sync)

    def _emit_jsonl(self, record: Mapping[str, Any]) -> None:
        if self._event_fh is None:
            return
        self._event_fh.write(
            json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        )

    def _record_anomaly(
        self,
        code: str,
        *,
        severity: Literal["WARNING", "CRITICAL"],
        detail: str,
        step: int | None = None,
        metrics: Mapping[str, Any] | None = None,
        include_stack: bool = False,
    ) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "event": "anomaly",
            "ts_ns": time.time_ns(),
            "code": str(code),
            "severity": severity,
            "step": step,
            "span": self._span_stack[-1] if self._span_stack else None,
            "detail": str(detail),
            "metrics": dict(metrics or {}),
        }
        if include_stack:
            rec["stack_tail"] = "".join(traceback.format_stack(limit=6)[:-1]).strip()
        self._anomalies.append(rec)
        self._emit_jsonl(rec)
        if self.fail_fast_anomalies and severity == "CRITICAL":
            raise V15MathAnomalyError(f"[{code}] {detail}")
        return rec

    def _commit_span(self, full_name: str, wall_ns: int, *, gpu_ms: float | None) -> None:
        acc = self._spans.get(full_name)
        if acc is None:
            acc = _SpanAccumulator(name=full_name)
            self._spans[full_name] = acc
        acc.count += 1
        acc.total_wall_ns += int(wall_ns)
        wall_ms = float(wall_ns) / 1e6
        if wall_ms > acc.max_wall_ms:
            acc.max_wall_ms = wall_ms
        if len(acc.wall_samples_ms) < self.thresholds.max_samples_per_span:
            acc.wall_samples_ms.append(wall_ms)
        if gpu_ms is not None and math.isfinite(gpu_ms):
            acc.total_gpu_ms += float(gpu_ms)
            acc.gpu_count += 1
        if acc.count == 1 or (acc.count % self.sample_rss_every == 0):
            rss = _current_rss_mib()
            if rss > acc.peak_rss_mib:
                acc.peak_rss_mib = rss
            if self._cuda_ready and self._torch is not None:
                mib = float(1024 * 1024)
                v_all = float(self._torch.cuda.memory_allocated()) / mib
                v_res = float(self._torch.cuda.memory_reserved()) / mib
                acc.peak_vram_alloc_mib = max(acc.peak_vram_alloc_mib, v_all)
                acc.peak_vram_res_mib = max(acc.peak_vram_res_mib, v_res)
                if v_res > self.thresholds.max_vram_reserved_mib:
                    self._record_anomaly(
                        "VRAM_CEILING_BREACH",
                        severity="CRITICAL",
                        detail=(
                            f"Reserved VRAM {v_res:.2f} MiB > "
                            f"{self.thresholds.max_vram_reserved_mib:.2f} MiB"
                        ),
                        metrics={"vram_reserved_mib": round(v_res, 2)},
                    )
        if (
            self.enable_nvml
            and self._nvml_sampler is not None
            and (acc.count == 1 or acc.count % self.sample_nvml_every == 0)
        ):
            is_capturing = bool(
                self._cuda_ready
                and self._torch is not None
                and callable(getattr(self._torch.cuda, "is_current_stream_capturing", None))
                and self._torch.cuda.is_current_stream_capturing()
            )
            if not is_capturing:
                self.sample_hardware_telemetry(emit_jsonl=True)

    def sample_hardware_telemetry(
        self, *, step: int | None = None, emit_jsonl: bool = True
    ) -> dict[str, Any]:
        """Sample GPU telemetry directly via `pynvml` C-API (~0.35 ms, `0` subprocesses)."""
        if not self.enabled or not self.enable_nvml or self._nvml_sampler is None:
            return {"enabled": False, "available": False}
        snap = self._nvml_sampler.sample()
        self._nvml_last_sample = dict(snap)
        if snap.get("available"):
            self._nvml_samples_count += 1
            sm_u = snap.get("sm_util_pct")
            if isinstance(sm_u, (int, float)) and math.isfinite(sm_u):
                self._nvml_sm_count += 1
                self._nvml_sm_sum += float(sm_u)
                self._nvml_sm_max = max(self._nvml_sm_max, float(sm_u))
            mem_u = snap.get("mem_bw_util_pct")
            if isinstance(mem_u, (int, float)) and math.isfinite(mem_u):
                self._nvml_mem_bw_count += 1
                self._nvml_mem_bw_sum += float(mem_u)
                self._nvml_mem_bw_max = max(self._nvml_mem_bw_max, float(mem_u))
            pw = snap.get("power_w")
            if isinstance(pw, (int, float)) and math.isfinite(pw):
                self._nvml_power_count += 1
                self._nvml_power_sum += float(pw)
                self._nvml_power_max = max(self._nvml_power_max, float(pw))
            tc = snap.get("temp_c")
            if isinstance(tc, (int, float)) and math.isfinite(tc):
                self._nvml_temp_max = (
                    float(tc)
                    if self._nvml_temp_max is None
                    else max(self._nvml_temp_max, float(tc))
                )
            vu = snap.get("vram_used_mib")
            if isinstance(vu, (int, float)) and math.isfinite(vu):
                self._nvml_vram_used_max = (
                    float(vu)
                    if self._nvml_vram_used_max is None
                    else max(self._nvml_vram_used_max, float(vu))
                )
            pu = snap.get("poll_latency_us")
            if isinstance(pu, (int, float)) and math.isfinite(pu):
                self._nvml_poll_us_sum += float(pu)
                self._nvml_poll_us_max = max(self._nvml_poll_us_max, float(pu))
            tmask = snap.get("throttle_reasons_mask")
            if isinstance(tmask, int) and (tmask & _NVML_THERMAL_OR_HW_THROTTLE_MASK) != 0:
                self._nvml_throttle_events += 1
                self._record_anomaly(
                    "GPU_CLOCK_THROTTLE",
                    severity="WARNING",
                    step=step,
                    detail=(
                        f"NVML reported thermal/power/HW clock throttle: "
                        f"{snap.get('throttle_reasons_hex')}"
                    ),
                    metrics={
                        "throttle_reasons_hex": snap.get("throttle_reasons_hex"),
                        "temp_c": snap.get("temp_c"),
                        "power_w": snap.get("power_w"),
                    },
                )
        if emit_jsonl:
            rec: dict[str, Any] = {
                "event": "nvml_telemetry",
                "ts_ns": time.time_ns(),
                "step": step,
                "span": self._span_stack[-1] if self._span_stack else None,
                "available": bool(snap.get("available")),
                "backend": snap.get("backend"),
                "device_index": snap.get("device_index"),
                "sm_util_pct": snap.get("sm_util_pct"),
                "mem_bw_util_pct": snap.get("mem_bw_util_pct"),
                "power_w": snap.get("power_w"),
                "temp_c": snap.get("temp_c"),
                "throttle_reasons_hex": snap.get("throttle_reasons_hex"),
                "vram_used_mib": snap.get("vram_used_mib"),
                "vram_total_mib": snap.get("vram_total_mib"),
                "poll_latency_us": snap.get("poll_latency_us"),
            }
            self._emit_jsonl(rec)
        return snap

    def flush_cuda_events(self, *, blocking: bool = True) -> int:
        """Resolve deferred CUDA events (`blocking=False` drains completed events with 0 syncs)."""
        if not self.enabled or not self._pending_cuda_events:
            return 0
        if not blocking:
            still_pending: list[tuple[str, Any, Any]] = []
            resolved = 0
            for full_name, s_ev, e_ev in self._pending_cuda_events:
                if e_ev.query():
                    gpu_ms = float(s_ev.elapsed_time(e_ev))
                    acc = self._spans.get(full_name)
                    if acc is not None and math.isfinite(gpu_ms):
                        acc.total_gpu_ms += gpu_ms
                        acc.gpu_count += 1
                    resolved += 1
                else:
                    still_pending.append((full_name, s_ev, e_ev))
            self._pending_cuda_events = still_pending
            return resolved
        if self._cuda_ready and self._torch is not None:
            self._torch.cuda.synchronize()
        resolved = 0
        for full_name, s_ev, e_ev in self._pending_cuda_events:
            gpu_ms = float(s_ev.elapsed_time(e_ev))
            acc = self._spans.get(full_name)
            if acc is not None and math.isfinite(gpu_ms):
                acc.total_gpu_ms += gpu_ms
                acc.gpu_count += 1
            resolved += 1
        self._pending_cuda_events.clear()
        return resolved

    def record_transfer(
        self, direction: Literal["h2d", "d2h"], nbytes: int, elapsed_ns: int
    ) -> None:
        if not self.enabled:
            return
        if direction not in ("h2d", "d2h"):
            raise ValueError(f"direction must be 'h2d' or 'd2h'; got {direction!r}")
        self._transfers[direction][0] += max(0, int(nbytes))
        self._transfers[direction][1] += max(1, int(elapsed_ns))

    def record_cudagraph_stats(
        self, runner_name: str, *, replays: int, recaptures: int, step: int | None = None
    ) -> None:
        """Track `CUDAGraph` replay/recapture counters and alert on unexpected recaptures."""
        if not self.enabled:
            return
        self._cudagraph_replays[runner_name] = int(replays)
        self._cudagraph_recaptures[runner_name] = int(recaptures)
        if int(recaptures) > int(self.thresholds.max_cudagraph_recaptures):
            self._record_anomaly(
                "CUDAGRAPH_RECAPTURE_BREACH",
                severity="CRITICAL",
                step=step,
                detail=(
                    f"CUDAGraph runner '{runner_name}' recaptured {recaptures} times "
                    f"(limit={self.thresholds.max_cudagraph_recaptures})"
                ),
                metrics={
                    "runner": runner_name,
                    "replays": int(replays),
                    "recaptures": int(recaptures),
                },
            )

    # --- Mathematical Health Watchdogs ---

    def audit_strict_ieee_fp32_runtime(
        self,
        *,
        torch_mod: Any | None = None,
        subnormal_probe_fn: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        """Verify exact binary32 subnormal canary (`0x00022d84`/`0x80022d84`) & FP32 knobs."""
        if not self.enabled:
            return {"enabled": False, "pass": True}
        # 1) Runtime CPU binary32 subnormal / FTZ canary (exact uint32 bit-pattern check!)
        if subnormal_probe_fn is not None:
            sub_val = float(subnormal_probe_fn())
            sub_bits_pos = _fp32_bits_u32(sub_val) if math.isfinite(sub_val) else 0
            cpu_ftz_ok = bool(
                math.isfinite(sub_val) and sub_bits_pos == _FP32_SUBNORMAL_POS_OUT_U32
            )
        else:
            in_pair = np.array(
                [_FP32_SUBNORMAL_POS_IN_U32, _FP32_SUBNORMAL_NEG_IN_U32], dtype=np.uint32
            ).view(np.float32)
            out_pair = (in_pair * np.float32(2.0)).astype(np.float32, copy=False)
            out_bits = out_pair.view(np.uint32)
            sub_val = float(out_pair[0])
            cpu_ftz_ok = bool(
                int(out_bits[0]) == _FP32_SUBNORMAL_POS_OUT_U32
                and int(out_bits[1]) == _FP32_SUBNORMAL_NEG_OUT_U32
            )
        receipt: dict[str, Any] = {
            "cpu_subnormal_canary_val": sub_val if math.isfinite(sub_val) else None,
            "cpu_subnormal_preserved": cpu_ftz_ok,
            "torch_checked": False,
            "audit_scope": "cpu_only_diagnostic",
            "gpu_precision_certified": False,
            "pass": cpu_ftz_ok,
        }
        if not cpu_ftz_ok:
            self._record_anomaly(
                "FTZ_SUBNORMAL_FLUSH_CPU",
                severity="CRITICAL",
                detail=(
                    f"CPU FP32 subnormal canary bit-pattern mismatch: val={sub_val!r} "
                    f"(expected 0x{_FP32_SUBNORMAL_POS_OUT_U32:08x})"
                ),
                include_stack=True,
            )

        tm = torch_mod if torch_mod is not None else (self._torch or sys.modules.get("torch"))
        if tm is not None:
            receipt["torch_checked"] = True
            tf32_info = _inspect_torch_tf32_state(tm)
            cudnn_be = tf32_info["cudnn_be"]
            missing_backends = bool(tf32_info["missing_backends"])
            missing_precision_controls = bool(tf32_info["missing_precision_controls"])
            allow_tf32_mm = bool(tf32_info["allow_tf32_matmul"])
            allow_tf32_cudnn = bool(tf32_info["allow_tf32_cudnn"])
            mm_prec_fn = getattr(tm, "get_float32_matmul_precision", None)
            mm_prec = str(mm_prec_fn()) if callable(mm_prec_fn) else "missing"
            det_alg_fn = getattr(tm, "are_deterministic_algorithms_enabled", None)
            det_alg = bool(det_alg_fn()) if callable(det_alg_fn) else False
            det_warn_fn = getattr(tm, "is_deterministic_algorithms_warn_only_enabled", None)
            det_warn_missing = not callable(det_warn_fn)
            det_warn_only = bool(det_warn_fn()) if callable(det_warn_fn) else False
            has_ac_query = (
                callable(getattr(tm, "is_autocast_enabled", None))
                or callable(getattr(tm, "is_autocast_cpu_enabled", None))
                or callable(getattr(getattr(tm, "cuda", None), "is_autocast_enabled", None))
            )
            autocast_active = _probe_autocast_enabled(tm)
            cudnn_bench = bool(getattr(cudnn_be, "benchmark", False)) if cudnn_be else False
            cudnn_det_raw = getattr(cudnn_be, "deterministic", None) if cudnn_be else None
            cudnn_det_missing = cudnn_be is not None and cudnn_det_raw is None
            cudnn_det_disabled = cudnn_det_raw is False
            if det_warn_missing or (not has_ac_query) or cudnn_det_missing:
                missing_precision_controls = True

            in_pos = float(
                np.array([_FP32_SUBNORMAL_POS_IN_U32], dtype=np.uint32).view(np.float32)[0]
            )
            in_neg = float(
                np.array([_FP32_SUBNORMAL_NEG_IN_U32], dtype=np.uint32).view(np.float32)[0]
            )
            t_kw: dict[str, Any] = {"dtype": tm.float32}
            cuda_mod = getattr(tm, "cuda", None)
            cuda_avail = bool(
                cuda_mod is not None
                and callable(getattr(cuda_mod, "is_available", None))
                and cuda_mod.is_available()
            )
            if cuda_avail:
                if (
                    callable(getattr(cuda_mod, "is_current_stream_capturing", None))
                    and cuda_mod.is_current_stream_capturing()
                ):
                    raise V15BError(
                        "RUNTIME_AUDIT_DURING_CAPTURE: cannot run device canary during capture"
                    )
                t_kw["device"] = "cuda"
            t_pos_val = float((tm.tensor([in_pos], **t_kw) * 2.0).item())
            t_neg_val = float((tm.tensor([in_neg], **t_kw) * 2.0).item())
            t_sub_ok = bool(
                math.isfinite(t_pos_val)
                and math.isfinite(t_neg_val)
                and _fp32_bits_u32(t_pos_val) == _FP32_SUBNORMAL_POS_OUT_U32
                and _fp32_bits_u32(t_neg_val) == _FP32_SUBNORMAL_NEG_OUT_U32
            )
            receipt.update(
                {
                    "audit_scope": "cuda" if cuda_avail else "cpu_torch",
                    "missing_required_backends": missing_backends,
                    "missing_precision_controls": missing_precision_controls,
                    "allow_tf32_matmul": allow_tf32_mm,
                    "allow_tf32_cudnn": allow_tf32_cudnn,
                    "cudnn_benchmark": cudnn_bench,
                    "float32_matmul_precision": mm_prec,
                    "deterministic_algorithms": det_alg,
                    "deterministic_algorithms_warn_only": det_warn_only,
                    "autocast_enabled": autocast_active,
                    "torch_subnormal_preserved": t_sub_ok,
                }
            )
            if (
                missing_backends
                or missing_precision_controls
                or allow_tf32_mm
                or allow_tf32_cudnn
                or mm_prec != "highest"
                or not det_alg
                or det_warn_only
                or autocast_active
                or cudnn_bench
                or cudnn_det_disabled
            ):
                receipt["pass"] = False
                self._record_anomaly(
                    "STRICT_FP32_KNOB_BREACH",
                    severity="CRITICAL",
                    detail=(
                        f"Strict FP32/determinism breach: missing_backends={missing_backends}, "
                        f"missing_precision_controls={missing_precision_controls}, "
                        f"allow_tf32_mm={allow_tf32_mm}, allow_tf32_cudnn={allow_tf32_cudnn}, "
                        f"prec={mm_prec!r}, det_alg={det_alg}, det_warn_only={det_warn_only}, "
                        f"autocast={autocast_active}, cudnn_benchmark={cudnn_bench}"
                    ),
                    metrics=receipt,
                )
            if not t_sub_ok:
                receipt["pass"] = False
                self._record_anomaly(
                    "FTZ_SUBNORMAL_FLUSH_TORCH",
                    severity="CRITICAL",
                    detail=(
                        f"PyTorch FP32 subnormal canary mismatch: pos={t_pos_val!r}, "
                        f"neg={t_neg_val!r}"
                    ),
                    include_stack=True,
                )
            receipt["gpu_precision_certified"] = bool(receipt["pass"] and cuda_avail)
        return receipt

    def check_tensor_health(
        self, name: str, tensor_or_array: Any, *, step: int | None = None
    ) -> dict[str, Any]:
        """Pinpoint first-offender NaN/Inf with exact index, dtype, range & stack trace."""
        if not self.enabled:
            return {"enabled": False, "ok": True}
        arr = _to_numpy_fp64_readonly(tensor_or_array)
        flat = arr.reshape(-1)
        nan_mask = np.isnan(flat)
        inf_mask = np.isinf(flat)
        n_nan = int(np.sum(nan_mask))
        n_inf = int(np.sum(inf_mask))
        fin = flat[~(nan_mask | inf_mask)]
        if fin.size:
            scale = float(np.max(np.abs(fin)))
            if scale == 0.0:
                l2 = 0.0
                rms = 0.0
            else:
                scaled = fin / scale
                l2 = scale * float(np.linalg.norm(scaled))
                rms = scale * math.sqrt(float(np.mean(scaled * scaled)))
                if not math.isfinite(l2):
                    l2 = float(np.finfo(np.float64).max)
                if not math.isfinite(rms):
                    rms = float(np.finfo(np.float64).max)
        else:
            l2 = 0.0
            rms = 0.0
        out: dict[str, Any] = {
            "name": name,
            "shape": list(arr.shape),
            "n_nan": n_nan,
            "n_inf": n_inf,
            "l2_norm": round(l2, 8),
            "rms": round(rms, 8),
            "min": round(float(np.min(fin)), 8) if fin.size else None,
            "max": round(float(np.max(fin)), 8) if fin.size else None,
            "ok": (n_nan == 0 and n_inf == 0),
        }
        if n_nan > 0 or n_inf > 0:
            first_bad = int(np.argmax(nan_mask | inf_mask))
            out["first_bad_flat_index"] = first_bad
            self._record_anomaly(
                "NON_FINITE_TENSOR",
                severity="CRITICAL",
                step=step,
                detail=(
                    f"First-offender non-finite tensor '{name}' (shape={list(arr.shape)}): "
                    f"n_nan={n_nan}, n_inf={n_inf}, first_flat_idx={first_bad}"
                ),
                metrics=out,
                include_stack=True,
            )
        return out

    def check_grad_and_update_health(
        self,
        named_grads: Mapping[str, Any],
        *,
        named_weights: Mapping[str, Any] | None = None,
        named_prev_weights: Mapping[str, Any] | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        """Compute exact FP64 global & per-layer grad L2 norms and `||ΔW|| / ||W||` ratios."""
        if not self.enabled:
            return {"enabled": False, "ok": True}
        per_layer_grad: dict[str, float] = {}
        per_layer_ratio: dict[str, float] = {}
        layer_norms: list[float] = []
        ok = True
        for lname, g_obj in named_grads.items():
            if g_obj is None:
                continue
            g = _to_numpy_fp64_readonly(g_obj).reshape(-1)
            if not bool(np.all(np.isfinite(g))):
                ok = False
                self.check_tensor_health(f"grad.{lname}", g, step=step)
                continue
            gn = _safe_fp64_l2_norm(g)
            per_layer_grad[lname] = round(gn, 8)
            layer_norms.append(gn)
        global_norm = float(math.hypot(*layer_norms)) if layer_norms else 0.0
        if not math.isfinite(global_norm):
            global_norm = float(np.finfo(np.float64).max)
        if global_norm > self.thresholds.grad_max_norm:
            ok = False
            self._record_anomaly(
                "GRAD_EXPLOSION",
                severity="CRITICAL",
                step=step,
                detail=(
                    f"Global grad L2 norm {global_norm:.4e} > "
                    f"max {self.thresholds.grad_max_norm:.4e}"
                ),
                metrics={"global_grad_norm": global_norm},
            )
        elif self.thresholds.grad_min_norm > 0.0 and global_norm < self.thresholds.grad_min_norm:
            self._record_anomaly(
                "GRAD_VANISHING",
                severity="WARNING",
                step=step,
                detail=(
                    f"Global grad L2 norm {global_norm:.4e} < "
                    f"min {self.thresholds.grad_min_norm:.4e}"
                ),
                metrics={"global_grad_norm": global_norm},
            )

        if named_weights is not None and named_prev_weights is not None:
            for lname, w_cur_obj in named_weights.items():
                if lname not in named_prev_weights:
                    continue
                w_cur = _to_numpy_fp64_readonly(w_cur_obj).reshape(-1)
                w_prv = _to_numpy_fp64_readonly(named_prev_weights[lname]).reshape(-1)
                if w_cur.shape != w_prv.shape:
                    raise ValueError(f"Weight shape mismatch for {lname!r}")
                cur_fin = bool(np.all(np.isfinite(w_cur)))
                prv_fin = bool(np.all(np.isfinite(w_prv)))
                if not (cur_fin and prv_fin):
                    ok = False
                    if not cur_fin:
                        self.check_tensor_health(f"weight.{lname}", w_cur, step=step)
                    if not prv_fin:
                        self.check_tensor_health(f"prev_weight.{lname}", w_prv, step=step)
                    continue
                with np.errstate(over="ignore", invalid="ignore"):
                    diff = w_cur - w_prv
                if not bool(np.all(np.isfinite(diff))):
                    dw_norm = float(np.finfo(np.float64).max)
                else:
                    dw_norm = _safe_fp64_l2_norm(diff)
                rms_unit = math.sqrt(float(max(1, w_prv.size)))
                raw_w_norm = _safe_fp64_l2_norm(w_prv)
                if raw_w_norm <= 1e-6 * rms_unit:
                    ratio = dw_norm / rms_unit
                else:
                    ratio = dw_norm / raw_w_norm
                if not math.isfinite(ratio):
                    ratio = float(np.finfo(np.float64).max)
                per_layer_ratio[lname] = round(ratio, 8)
                if ratio > self.thresholds.max_update_to_weight_ratio:
                    ok = False
                    self._record_anomaly(
                        "UPDATE_WEIGHT_RATIO_SPIKE",
                        severity="CRITICAL",
                        step=step,
                        detail=(
                            f"Layer '{lname}' ||ΔW||/||W|| = {ratio:.4e} > "
                            f"{self.thresholds.max_update_to_weight_ratio:.4e}"
                        ),
                        metrics={"layer": lname, "update_ratio": ratio, "dw_norm": dw_norm},
                    )
                elif (
                    self.thresholds.min_update_to_weight_ratio > 0.0
                    and ratio < self.thresholds.min_update_to_weight_ratio
                ):
                    self._record_anomaly(
                        "LAYER_FROZEN_RATIO",
                        severity="WARNING",
                        step=step,
                        detail=(
                            f"Layer '{lname}' ||ΔW||/||W|| = {ratio:.4e} < "
                            f"{self.thresholds.min_update_to_weight_ratio:.4e}"
                        ),
                        metrics={"layer": lname, "update_ratio": ratio},
                    )

        return {
            "global_grad_norm": round(global_norm, 8),
            "per_layer_grad_norm": per_layer_grad,
            "per_layer_update_ratio": per_layer_ratio,
            "ok": ok,
        }

    def check_representation_rank(
        self, name: str, hidden_nd: Any, *, step: int | None = None
    ) -> dict[str, Any]:
        """Exact FP64 participation-ratio `r_eff_pr` & Shannon effective rank via centered SVD."""
        if not self.enabled:
            return {"enabled": False, "ok": True}
        h = _to_numpy_fp64_readonly(hidden_nd)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 2:
            raise ValueError(f"hidden_nd must be 2D with shape >= (2, 2); got {h.shape}")
        if not bool(np.all(np.isfinite(h))):
            self.check_tensor_health(f"repr.{name}", h, step=step)
            return {"name": name, "r_eff_pr": 0.0, "r_eff_shannon": 0.0, "ok": False}
        hc = h - np.mean(h, axis=0, keepdims=True)
        scale = float(np.max(np.abs(hc)))
        if scale <= 0.0 or not math.isfinite(scale):
            r_eff_pr = 0.0
            r_eff_sh = 0.0
        else:
            sv = np.linalg.svd(hc / scale, full_matrices=False, compute_uv=False)
            lam = sv * sv
            lam_sum = float(np.sum(lam))
            if lam_sum <= 1e-30:
                r_eff_pr = 0.0
                r_eff_sh = 0.0
            else:
                lam_sq_sum = float(np.sum(lam * lam))
                r_eff_pr = (lam_sum * lam_sum) / max(lam_sq_sum, 1e-300)
                p = lam / lam_sum
                p_pos = p[p > 1e-300]
                r_eff_sh = float(math.exp(-float(np.sum(p_pos * np.log(p_pos)))))
        ok = r_eff_pr >= self.thresholds.min_effective_rank_pr
        if not ok:
            self._record_anomaly(
                "REPRESENTATION_RANK_COLLAPSE",
                severity="CRITICAL",
                step=step,
                detail=(
                    f"Representation '{name}' collapsed: r_eff_pr={r_eff_pr:.4f} < "
                    f"min={self.thresholds.min_effective_rank_pr:.4f}"
                ),
                metrics={
                    "name": name,
                    "r_eff_pr": round(r_eff_pr, 6),
                    "r_eff_shannon": round(r_eff_sh, 6),
                },
            )
        return {
            "name": name,
            "r_eff_pr": round(r_eff_pr, 6),
            "r_eff_shannon": round(r_eff_sh, 6),
            "ok": ok,
        }

    def check_loss_trajectory(
        self, name: str, loss_val: float, *, step: int | None = None
    ) -> dict[str, Any]:
        """Verify loss finiteness and flag sudden loss spikes relative to EMA baseline."""
        if not self.enabled:
            return {"enabled": False, "ok": True}
        v = float(loss_val)
        if not math.isfinite(v):
            self._record_anomaly(
                "NON_FINITE_LOSS",
                severity="CRITICAL",
                step=step,
                detail=f"Loss '{name}' became non-finite: {v}",
                metrics={"loss_name": name},
                include_stack=True,
            )
            return {"name": name, "finite": False, "ok": False}
        prev_ema = self._loss_ema.get(name)
        ok = True
        if prev_ema is not None:
            abs_scale = max(abs(prev_ema), 1e-6)
            spike_threshold = prev_ema + (self.thresholds.loss_spike_mult - 1.0) * abs_scale
            if v > spike_threshold:
                ok = False
                self._record_anomaly(
                    "LOSS_SPIKE",
                    severity="WARNING",
                    step=step,
                    detail=(
                        f"Loss '{name}' spiked to {v:.6f} "
                        f"(> threshold {spike_threshold:.6f}, EMA={prev_ema:.6f})"
                    ),
                    metrics={
                        "loss_name": name,
                        "value": v,
                        "ema": round(prev_ema, 8),
                        "threshold": round(spike_threshold, 8),
                    },
                )
            else:
                self._loss_ema[name] = 0.9 * prev_ema + 0.1 * v
        else:
            self._loss_ema[name] = v
        return {
            "name": name,
            "value": v,
            "ema": round(self._loss_ema[name], 8),
            "finite": True,
            "ok": ok,
        }

    # --- Exporters & Top-K Bottleneck Reporting ---

    @property
    def anomalies(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._anomalies)

    def build_summary(self) -> dict[str, Any]:
        """Produce strict RFC-8259 profiler summary with percentiles, BW & anomaly ledger."""
        if not self.enabled:
            return {"enabled": False, "spans": {}, "anomalies_count": 0}
        self.flush_cuda_events()
        total_top_ns = sum(acc.total_wall_ns for k, acc in self._spans.items() if "/" not in k)
        if total_top_ns <= 0:
            total_top_ns = max(1, sum(acc.total_wall_ns for acc in self._spans.values()))

        spans_out: dict[str, Any] = {}
        for k, acc in sorted(self._spans.items(), key=lambda kv: kv[1].total_wall_ns, reverse=True):
            s_arr = np.asarray(acc.wall_samples_ms, dtype=np.float64)
            tot_ms = float(acc.total_wall_ns) / 1e6
            spans_out[k] = {
                "count": acc.count,
                "total_wall_ms": round(tot_ms, 4),
                "mean_wall_ms": round(tot_ms / max(1, acc.count), 4),
                "p50_wall_ms": round(float(np.percentile(s_arr, 50)), 4) if s_arr.size else 0.0,
                "p95_wall_ms": round(float(np.percentile(s_arr, 95)), 4) if s_arr.size else 0.0,
                "p99_wall_ms": round(float(np.percentile(s_arr, 99)), 4) if s_arr.size else 0.0,
                "max_wall_ms": round(acc.max_wall_ms, 4),
                "pct_total_wall": round(100.0 * float(acc.total_wall_ns) / float(total_top_ns), 2),
                "total_gpu_ms": round(acc.total_gpu_ms, 4) if acc.gpu_count else None,
                "peak_vram_alloc_mib": round(acc.peak_vram_alloc_mib, 2),
                "peak_vram_res_mib": round(acc.peak_vram_res_mib, 2),
                "peak_rss_mib": round(acc.peak_rss_mib, 2),
            }

        pcie_out: dict[str, Any] = {}
        for d in ("h2d", "d2h"):
            tb, tns = self._transfers[d]
            gbps = (float(tb) / float(tns)) if tns > 0 else 0.0  # bytes/ns == GB/s!
            pcie_out[d] = {
                "total_bytes": int(tb),
                "total_mib": round(float(tb) / float(1024 * 1024), 4),
                "effective_gbps": round(gbps, 4),
            }

        anom_by_code: dict[str, int] = {}
        for a in self._anomalies:
            c = str(a["code"])
            anom_by_code[c] = anom_by_code.get(c, 0) + 1

        summary_out: dict[str, Any] = {
            "schema": "mars_titan_v15_hyper_profiler_summary_v1",
            "enabled": True,
            "spans": spans_out,
            "pcie_transfers": pcie_out,
            "cudagraph_replays": dict(self._cudagraph_replays),
            "cudagraph_recaptures": dict(self._cudagraph_recaptures),
            "anomalies_count": len(self._anomalies),
            "anomalies_by_code": anom_by_code,
            "anomalies": list(self._anomalies),
        }
        if self.enable_nvml:
            last = self._nvml_last_sample
            avail = bool(
                (self._nvml_sampler is not None and self._nvml_sampler.available)
                or (last is not None and last.get("available"))
            )
            summary_out["hardware_telemetry"] = {
                "enabled": True,
                "available": avail,
                "backend": (last.get("backend") if last is not None else "pynvml_capi"),
                "device_index": self.nvml_device_index,
                "samples_count": self._nvml_samples_count,
                "mean_sm_util_pct": (
                    round(self._nvml_sm_sum / float(self._nvml_sm_count), 2)
                    if self._nvml_sm_count > 0
                    else None
                ),
                "max_sm_util_pct": (
                    round(self._nvml_sm_max, 2) if self._nvml_sm_count > 0 else None
                ),
                "mean_mem_bw_util_pct": (
                    round(self._nvml_mem_bw_sum / float(self._nvml_mem_bw_count), 2)
                    if self._nvml_mem_bw_count > 0
                    else None
                ),
                "max_mem_bw_util_pct": (
                    round(self._nvml_mem_bw_max, 2) if self._nvml_mem_bw_count > 0 else None
                ),
                "mean_power_w": (
                    round(self._nvml_power_sum / float(self._nvml_power_count), 2)
                    if self._nvml_power_count > 0
                    else None
                ),
                "max_power_w": (
                    round(self._nvml_power_max, 2) if self._nvml_power_count > 0 else None
                ),
                "max_temp_c": (
                    round(self._nvml_temp_max, 2) if self._nvml_temp_max is not None else None
                ),
                "max_vram_used_mib": (
                    round(self._nvml_vram_used_max, 2)
                    if self._nvml_vram_used_max is not None
                    else None
                ),
                "mean_poll_latency_us": (
                    round(self._nvml_poll_us_sum / float(self._nvml_samples_count), 2)
                    if self._nvml_samples_count > 0
                    else None
                ),
                "max_poll_latency_us": (
                    round(self._nvml_poll_us_max, 2) if self._nvml_samples_count > 0 else None
                ),
                "throttle_events_count": self._nvml_throttle_events,
                "last_throttle_reasons_hex": (
                    last.get("throttle_reasons_hex") if last is not None else None
                ),
                "last_sample": dict(last) if last is not None else None,
            }
        return summary_out

    def export_summary_json(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        summary = self.build_summary()
        p.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return p

    def render_top_k_bottlenecks(self, k: int = 10) -> str:
        """Render concise Markdown Top-K bottleneck table sorted by total wall time."""
        summary = self.build_summary()
        rows = list(summary.get("spans", {}).items())[: max(1, int(k))]
        lines = [
            "| Rank | Span | Calls | Total (ms) | Mean (ms) | P95 (ms) | Share (%) | RSS (MiB) |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for idx, (sname, st) in enumerate(rows, start=1):
            lines.append(
                f"| {idx} | `{sname}` | {st['count']} | {st['total_wall_ms']:.3f} | "
                f"{st['mean_wall_ms']:.3f} | {st['p95_wall_ms']:.3f} | "
                f"{st['pct_total_wall']:.2f}% | {st['peak_rss_mib']:.1f} |"
            )
        return "\n".join(lines)

    def close(self) -> None:
        if self._nvml_sampler is not None:
            self._nvml_sampler.close()
        if self._event_fh is not None:
            self._event_fh.flush()
            self._event_fh.close()
            self._event_fh = None

    def __enter__(self) -> V15HyperProfiler:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def enforce_strict_ieee_fp32_runtime(
    torch_mod: Any | None = None,
    *,
    deterministic_algorithms: bool = True,
) -> dict[str, Any]:
    """Pin unified 9-knob Priority-Zero strict IEEE-754 FP32 runtime (`PyTorch 2.14`-safe).

    Uses PyTorch 2.14's `fp32_precision = "ieee"` API exclusively when available (setting
    `cudnn`, `cudnn.conv`, `cudnn.rnn`, and `cuda.matmul` uniformly so PyTorch 2.14 never
    raises C++ mixed-flag `RuntimeError`), falling back cleanly to `allow_tf32=False` on
    older PyTorch versions. Skips global backend mutation during active `CUDAGraph` capture.
    """
    tm = torch_mod
    if tm is None:
        tm = sys.modules.get("torch")
        if tm is None:
            try:
                import torch as tm
            except ImportError:
                os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
                return {
                    "torch_configured": False,
                    "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                }

    if (
        hasattr(tm, "cuda")
        and callable(getattr(tm.cuda, "is_available", None))
        and tm.cuda.is_available()
        and callable(getattr(tm.cuda, "is_current_stream_capturing", None))
        and tm.cuda.is_current_stream_capturing()
    ):
        return {
            "torch_configured": False,
            "skipped_during_cuda_graph_capture": True,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        }
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    cuda_be = getattr(getattr(tm, "backends", None), "cuda", None)
    matmul_be = getattr(cuda_be, "matmul", None) if cuda_be is not None else None
    cudnn_be = getattr(getattr(tm, "backends", None), "cudnn", None)
    cudnn_conv_be = getattr(cudnn_be, "conv", None) if cudnn_be is not None else None
    cudnn_rnn_be = getattr(cudnn_be, "rnn", None) if cudnn_be is not None else None

    if hasattr(tm, "set_float32_matmul_precision"):
        tm.set_float32_matmul_precision("highest")
    if matmul_be is not None:
        if hasattr(matmul_be, "fp32_precision"):
            matmul_be.fp32_precision = "ieee"
        elif hasattr(matmul_be, "allow_tf32"):
            matmul_be.allow_tf32 = False
    if cudnn_be is not None:
        if hasattr(cudnn_be, "fp32_precision"):
            cudnn_be.fp32_precision = "ieee"
            if cudnn_conv_be is not None and hasattr(cudnn_conv_be, "fp32_precision"):
                cudnn_conv_be.fp32_precision = "ieee"
            if cudnn_rnn_be is not None and hasattr(cudnn_rnn_be, "fp32_precision"):
                cudnn_rnn_be.fp32_precision = "ieee"
        elif hasattr(cudnn_be, "allow_tf32"):
            cudnn_be.allow_tf32 = False
        if hasattr(cudnn_be, "deterministic"):
            cudnn_be.deterministic = True
        if hasattr(cudnn_be, "benchmark"):
            cudnn_be.benchmark = False
    if deterministic_algorithms and hasattr(tm, "use_deterministic_algorithms"):
        try:
            tm.use_deterministic_algorithms(True, warn_only=False)
        except TypeError:
            tm.use_deterministic_algorithms(True)

    tf32_post = _inspect_torch_tf32_state(tm)
    return {
        "torch_configured": True,
        "allow_tf32_matmul": bool(tf32_post["allow_tf32_matmul"]),
        "allow_tf32_cudnn": bool(tf32_post["allow_tf32_cudnn"]),
        "cudnn_deterministic": bool(getattr(cudnn_be, "deterministic", False))
        if cudnn_be
        else False,
        "cudnn_benchmark": bool(getattr(cudnn_be, "benchmark", False)) if cudnn_be else False,
        "float32_matmul_precision": str(tm.get_float32_matmul_precision()),
        "deterministic_algorithms": bool(tm.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def profile_phase(
    name: str,
    *,
    profiler_getter: Callable[..., V15HyperProfiler | None] | None = None,
    profiler: V15HyperProfiler | None = None,
    cuda_sync: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator wrapping a function in `prof.span(name)` (`0-ULP` pass-through when OFF)."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            p = profiler_getter(*args, **kwargs) if profiler_getter is not None else profiler
            if p is None or not p.enabled:
                return fn(*args, **kwargs)
            with p.span(name, cuda_sync=cuda_sync):
                return fn(*args, **kwargs)

        return _wrapped

    return _decorator
