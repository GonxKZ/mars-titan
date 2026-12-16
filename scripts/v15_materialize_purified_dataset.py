#!/usr/bin/env python3
"""Non-destructive, strictly causal, reversible, SHA-256-sealed V15 dataset purifier.

Materializes ``/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/`` strictly
without touching ANY original source directory:
  - ``dataset_v14_complete/`` (READ-ONLY; actively consumed by live V14 training)
  - ``v15_clean_data_layer/`` (READ-ONLY)
  - ``v15_high_density_sources/`` (READ-ONLY)

Design invariants:
  1. **Strict ``0.000e+00`` causality:** Every repair and taxonomy flag at bar ``t`` depends
     EXCLUSIVELY on bar ``t`` and past bars ``< t`` (NEVER ``t + 1 .. T``).
  2. **Anti-fabrication open/close clamp:** Corrupt single prints far outside ``[L_t, H_t]``
     (e.g. ``VIX 2004-11-08 O=2.58``, ``EMX 2012-02-24 O=100,001``, ``PETQ O=0.0001``) are
     clamped INTO ``[L_t, H_t]`` rather than stretching ``L_t``/``H_t`` into fake crash/spike
     wicks. Minor auction/rounding breaches (``<= 5%`` or causally closer to ``C_{t-1}``) use
     minimal envelope extension.
  3. **Idempotency:** ``repair(repair(x)) == repair(x)`` bit-exact.
  4. **Bit-exact reversibility:** Stores exact IEEE-754 ``uint32`` / ``uint64`` bit patterns
     in ``ledger/cell_repair_ledger.parquet`` so ``apply_inverse_ledger_*`` restores the exact
     original source bytes (verified by 64-char SHA-256 equality!).
  5. **Mode A / Mode B holdout firewall:** Mode A (``< 2024-01-01T00:00:00Z``) and Mode B
     (``>= 2024-01-01T00:00:00Z``) are sealed in separate trees & manifests; zero thresholds
     are tuned on Mode B return distributions.
  6. **Low-RAM polite execution & hard disk budget (``<= 12 GB``):** Streams ``.npy`` panels
     in ``ROW_CHUNK = 256`` slices (small anonymous chunk working set; Linux ``ru_maxrss``
     also accounts for kernel-evictable read-only ``mmap`` page cache), writes atomic
     ``.tmp -> os.replace`` copies ONLY for repaired/derived files, symlinks all 100%-clean
     files, and NEVER clones the 87 GB ``store/{US,CN}`` or ``blocks/{US,CN}`` directories.
  7. **Pure IEEE FP32/FP64 (``#1934``):** Zero BF16/FP16/FP8/TF32/autocast anywhere.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import io
import json
import math
import os
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import IntFlag
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Allow running directly as a standalone script without requiring PYTHONPATH=src
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from mars_titan.v15.contracts.paths import (  # noqa: E402
    resolve_sealed_dataset_root,
    resolve_state_root,
)
from mars_titan.v15.contracts.types import (  # noqa: E402
    INT64_MIN,
    SEAL_CUTOFF_TS_NS,
    DataMode,
)
from mars_titan.v15.tier_b.all_sources_signal_purifier import (  # noqa: E402
    AVAIL_FRESH,
    CANONICAL_SPLIT_RATIOS,
    validate_pit_timestamps_ns,
)

SCHEMA_VERSION = "v15.purified_sealed.1.0"
DEFAULT_BASE_DIR = resolve_state_root()
DEFAULT_V14_DIR = DEFAULT_BASE_DIR / "dataset_v14_complete"
DEFAULT_CLEAN_DIR = DEFAULT_BASE_DIR / "v15_clean_data_layer"
DEFAULT_HD_DIR = DEFAULT_BASE_DIR / "v15_high_density_sources"
DEFAULT_OUTPUT_DIR = resolve_sealed_dataset_root()

HARD_DISK_BUDGET_BYTES = 12 * 1024 * 1024 * 1024  # 12 GiB hard ceiling
MIN_FREE_DISK_BYTES = 135 * 1024 * 1024 * 1024  # keep >= 135 GiB free on /
NS_PER_DAY = 86_400_000_000_000
MAX_SAFE_EPOCH_DAY = ((1 << 63) - 1) // NS_PER_DAY  # 106,751 (prevents int64 wraparound)
EPOCH_1970 = date(1970, 1, 1)
MODE_A_MAX_EPOCH_DAY = (date(2024, 1, 1) - EPOCH_1970).days - 1  # 2023-12-31

# Canonical FINRA RegSHO T+1 XNYS open UTC timestamps (09:30 ET = 14:30 UTC in EST winter)
FINRA_SAMPLE_TPLUS1_MAP: Mapping[str, tuple[str, int]] = {
    "2023-12-27": ("2023-12-28", 1_703_773_800_000_000_000),
    "2023-12-28": ("2023-12-29", 1_703_860_200_000_000_000),
    "2023-12-29": ("2024-01-02", 1_704_205_800_000_000_000),  # Mode B (>= 2024-01-01Z)
}

# Manifest semantic tags (AUDIT-F4, AUDIT-F5, AUDIT-F6 / CARBON-XSEAM-P1-4)
LOW_COVERAGE_MODE_A_FILES: frozenset[str] = frozenset(
    {
        "BAMLC0A0CM.parquet",
        "BAMLH0A0HYM2.parquet",
        "fred_BAMLH0A3HYC.parquet",
    }
)
NON_STRICT_PIT_QUARANTINE_FILES: frozenset[str] = frozenset(
    {
        "fred_NFCI.parquet",
        "fred_ANFCI.parquet",
    }
)

# Extended canonical split ratios reusing CANONICAL_SPLIT_RATIOS + common reverse-split factors
_EXTENDED_SPLIT_RATIOS = np.asarray(
    sorted(
        {
            *CANONICAL_SPLIT_RATIOS,
            1.0 / 25.0,
            1.0 / 40.0,
            1.0 / 50.0,
            1.0 / 100.0,
            25.0,
            40.0,
            50.0,
            100.0,
        }
    ),
    dtype=np.float64,
)

# Bitmask width = uint16 (16 orthogonal diagnostic & repair bits)
CELL_LEDGER_SCHEMA = pa.schema(
    [
        ("source_file", pa.large_string()),
        ("entity_id", pa.large_string()),
        ("col_idx", pa.int32()),
        ("row_idx", pa.int32()),
        ("ts_ns", pa.int64()),
        ("field", pa.large_string()),
        ("value_dtype", pa.large_string()),
        ("orig_value", pa.float64()),
        ("repaired_value", pa.float64()),
        ("orig_bits_u64", pa.uint64()),
        ("repaired_bits_u64", pa.uint64()),
        ("orig_str", pa.large_string()),
        ("repaired_str", pa.large_string()),
        ("flag_code", pa.uint16()),
        ("flag_names", pa.large_string()),
    ]
)

CLIFF_REVIEW_SCHEMA = pa.schema(
    [
        ("ticker", pa.large_string()),
        ("col_idx", pa.int32()),
        ("row_idx", pa.int32()),
        ("obs_date", pa.large_string()),
        ("ts_ns", pa.int64()),
        ("close_prev", pa.float64()),
        ("open_repaired", pa.float64()),
        ("high_repaired", pa.float64()),
        ("low_repaired", pa.float64()),
        ("close_repaired", pa.float64()),
        ("simple_ret", pa.float64()),
        ("log_ret", pa.float64()),
        ("vol_adj", pa.float64()),
        ("vol_ratio_causal", pa.float64()),
        ("dvol_ratio_causal", pa.float64()),
        ("flag_code", pa.uint16()),
        ("classification", pa.large_string()),
    ]
)

MOODYS_SPREAD_SCHEMA = pa.schema(
    [
        ("series_id", pa.large_string()),
        ("obs_date", pa.large_string()),
        ("avail_date", pa.large_string()),
        ("obs_ts_ns", pa.int64()),
        ("avail_ts_ns", pa.int64()),
        ("dbaa_pct", pa.float64()),
        ("daaa_pct", pa.float64()),
        ("value", pa.float64()),
        ("value_fp32", pa.float32()),
        ("timestamp_precision", pa.large_string()),
        ("vintage_provenance", pa.large_string()),
        ("is_strict_pit_eligible", pa.bool_()),
        ("presence_i8", pa.int8()),
    ]
)


class OHLCVRepairFlag(IntFlag):
    """Compact 16-bit per-cell quality & repair bitmask (stored as ``uint16``)."""

    FLAG_NONE = 0
    FLAG_PARTIAL_NAN_REPAIRED = 1 << 0
    FLAG_ZERO_LOW_REPAIRED = 1 << 1
    FLAG_ZERO_OPEN_REPAIRED = 1 << 2
    FLAG_HL_SWAPPED = 1 << 3
    FLAG_DECIMAL_SHIFT_QUARANTINED = 1 << 4
    FLAG_CORRUPT_OPEN_CLAMP = 1 << 5
    FLAG_CORRUPT_CLOSE_CLAMP = 1 << 6
    FLAG_ENVELOPE_LOW_EXTEND = 1 << 7
    FLAG_ENVELOPE_HIGH_EXTEND = 1 << 8
    FLAG_BAD_TICK_LOW_VOL = 1 << 9
    FLAG_UNADJUSTED_SPLIT_CANDIDATE = 1 << 10
    FLAG_GENUINE_SHOCK = 1 << 11
    FLAG_BANKRUPTCY_DELIST_PRESERVED = 1 << 12
    FLAG_PENNY_TAIL = 1 << 13
    FLAG_BOTH_OC_OUTSIDE_RANGE = 1 << 14
    FLAG_UNPHYSICAL_QUOTE_QUARANTINED = 1 << 15


def format_flag_names(code: int) -> str:
    """Return deterministic pipe-joined flag names for a ``uint16`` code."""
    iv = int(code)
    if iv == 0:
        return "FLAG_NONE"
    names = [m.name for m in OHLCVRepairFlag if m.value != 0 and (iv & m.value) and m.name]
    return "|".join(names)


@dataclass(frozen=True, slots=True)
class CausalRepairConfig:
    """Fixed, Mode-A-grounded, strictly-causal structural repair parameters."""

    corrupt_print_rel_thresh: float = 0.05  # >5% outside [L, H] triggers causal anchor check
    extreme_stub_rel_thresh: float = 0.25  # >25% single-print breach clamped even if C_prev near
    unphysical_stub_rel_thresh: float = 10.0  # >10x single-print breach (e.g. $200k stub quote)
    hl_decimal_shift_ratio: float = 5.0  # L/H >= 5x on H < L -> decimal shift (e.g. EPR-C 9.91x)
    cliff_abs_ret_thresh: float = 0.50  # |r_t| > 50% logged in causal cliff review ledger
    split_ret_thresh: float = 0.30  # matches certified CausalOHLCVConfig (3:2 split reachable)
    split_ratio_tol: float = 0.05  # ±5% relative tolerance to canonical split ratio
    split_intraday_body_max: float = 0.15  # split gaps happen overnight, not big intraday bodies
    vol_shock_ratio: float = 3.0  # >=3x trailing causal median volume -> genuine shock
    dvol_shock_ratio: float = 5.0  # >=5x trailing causal median dollar volume -> genuine shock
    bankruptcy_price_max: float = 1.0  # C_t <= $1 after >50% drop -> preserve distress/ruin bar
    bankruptcy_prev_max: float = 5.0  # or C_{t-1} <= $5 with >50% drop
    bankruptcy_vol_ratio: float = 2.0  # >=2x causal volume distress drop
    penny_tail_price: float = 0.10  # sub-dime microstructure penny tail annotation
    unphysical_jump_factor: float = 100.0  # >100x or <0.01x low-vol single-day jump
    vol_window: int = 21  # strictly causal [t-21 : t-1] rolling window
    vol_min_obs: int = 3  # minimum positive past observations for median volume
    row_chunk: int = 256  # low-RAM panel streaming chunk size

    def __post_init__(self) -> None:
        for fn in (
            "corrupt_print_rel_thresh",
            "extreme_stub_rel_thresh",
            "unphysical_stub_rel_thresh",
            "cliff_abs_ret_thresh",
            "split_ret_thresh",
            "split_ratio_tol",
            "split_intraday_body_max",
            "vol_shock_ratio",
            "dvol_shock_ratio",
            "bankruptcy_price_max",
            "bankruptcy_prev_max",
            "bankruptcy_vol_ratio",
            "penny_tail_price",
            "hl_decimal_shift_ratio",
            "unphysical_jump_factor",
        ):
            val = getattr(self, fn)
            if type(val) is bool or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{fn} must be a finite float, got {val!r}")
            if float(val) <= 0.0:
                raise ValueError(f"{fn} must be > 0, got {val!r}")
        if self.extreme_stub_rel_thresh < self.corrupt_print_rel_thresh:
            raise ValueError("extreme_stub_rel_thresh must be >= corrupt_print_rel_thresh")
        if self.unphysical_stub_rel_thresh <= 1.0:
            raise ValueError("unphysical_stub_rel_thresh must be > 1.0")
        if self.split_ret_thresh > self.cliff_abs_ret_thresh:
            raise ValueError("split_ret_thresh must be <= cliff_abs_ret_thresh")
        if self.hl_decimal_shift_ratio <= 1.0:
            raise ValueError("hl_decimal_shift_ratio must be finite and > 1.0")
        if self.unphysical_jump_factor <= 1.0:
            raise ValueError("unphysical_jump_factor must be finite and > 1.0")
        if type(self.vol_window) is not int or self.vol_window < 2:
            raise ValueError("vol_window must be int >= 2")
        if type(self.vol_min_obs) is not int or not (1 <= self.vol_min_obs <= self.vol_window):
            raise ValueError("vol_min_obs must be int in [1, vol_window]")
        if type(self.row_chunk) is not int or self.row_chunk < 1:
            raise ValueError("row_chunk must be int >= 1")


DEFAULT_REPAIR_CONFIG = CausalRepairConfig()


# ---------------------------------------------------------------------------
# Low-level safety, hashing, and bit-pattern utilities
# ---------------------------------------------------------------------------


def assert_safe_output_path(target: Path, forbidden_roots: Sequence[Path]) -> None:
    """Fail closed if ``target`` equals or lies inside ANY read-only source directory."""
    resolved = target.expanduser().resolve(strict=False)
    for root in forbidden_roots:
        r_res = root.expanduser().resolve(strict=False)
        if resolved == r_res or r_res in resolved.parents:
            raise PermissionError(
                f"SAFETY VIOLATION: refusing write inside read-only source root {r_res} "
                f"(target={resolved})"
            )


def sha256_file(path: Path, buf_size: int = 4 * 1024 * 1024) -> str:
    """Stream-hash a file (follows symlinks to verify target bytes) with tiny RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(dst: Path, data: bytes, forbidden_roots: Sequence[Path]) -> None:
    """Write ``data`` atomically via sibling ``.tmp`` + ``fsync`` + ``os.replace``."""
    assert_safe_output_path(dst, forbidden_roots)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o444)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_parquet(
    dst: Path,
    table: pa.Table,
    forbidden_roots: Sequence[Path],
    *,
    compression: str = "zstd",
) -> None:
    """Atomically write an Arrow ``Table`` to Parquet (``.tmp`` -> ``os.replace``)."""
    assert_safe_output_path(dst, forbidden_roots)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path, compression=compression)
        with open(tmp_path, "rb") as fh:
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o444)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_symlink(dst: Path, src_target: Path, forbidden_roots: Sequence[Path]) -> None:
    """Atomically create or replace symlink ``dst -> src_target.resolve()`` (idempotent).

    Validates ``dst.parent`` (following symlinks so symlinked parent-directory escapes into
    read-only source roots fail closed) WITHOUT resolving an already-existing final symlink at
    ``dst``, because ``os.replace(tmp_link, dst)`` atomically swaps the directory entry in
    ``dst.parent`` and never writes through ``dst``.
    """
    if dst.name in ("", ".", ".."):
        raise ValueError(f"Unsafe symlink destination name: {dst!r}")
    parent_res = dst.expanduser().parent.resolve(strict=False)
    assert_safe_output_path(parent_res, forbidden_roots)
    entry_path = parent_res / dst.name
    for root in forbidden_roots:
        r_res = root.expanduser().resolve(strict=False)
        if entry_path == r_res or r_res in entry_path.parents:
            raise PermissionError(
                f"SAFETY VIOLATION: refusing symlink over read-only source root {r_res} "
                f"(target={entry_path})"
            )
    if not src_target.exists():
        raise FileNotFoundError(f"Symlink source does not exist: {src_target}")
    if dst.is_dir() and not dst.is_symlink():
        raise RuntimeError(f"Refusing to replace standalone directory with symlink: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    resolved_src = src_target.resolve(strict=True)
    tmp_link = dst.parent / f".{dst.name}.{os.getpid()}.symlink.tmp"
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    try:
        os.symlink(resolved_src, tmp_link)
        os.replace(tmp_link, dst)
    except BaseException:
        tmp_link.unlink(missing_ok=True)
        raise


def _strict_arrow_int64_ns(table: pa.Table, col: str, *, context: str) -> np.ndarray:
    """Extract a strict non-null Arrow ``int64`` nanosecond column without float64 coercion."""
    if col not in table.schema.names:
        raise ValueError(f"{context}: missing required int64 timestamp column {col!r}")
    fld = table.schema.field(col)
    if not pa.types.is_int64(fld.type):
        raise TypeError(f"{context}.{col} must be Arrow int64, got {fld.type}")
    chunked = table[col]
    if chunked.null_count != 0:
        raise ValueError(
            f"{context}.{col} contains {chunked.null_count} null timestamp(s); "
            "refusing float64/0-ns coercion"
        )
    arr = chunked.to_numpy(zero_copy_only=False)
    if arr.dtype != np.dtype(np.int64):
        raise TypeError(f"{context}.{col} materialized unexpected dtype {arr.dtype}")
    return np.array(arr, dtype=np.int64, copy=True)


def _strict_epoch_days_to_ns(epochs: np.ndarray, *, context: str) -> np.ndarray:
    """Convert 1-D signed-integer epoch-day array to ``int64`` UTC ns without wraparound."""
    if type(epochs) not in (np.ndarray, np.memmap):
        raise TypeError(f"{context} must be a plain numpy.ndarray, got {type(epochs).__name__}")
    if epochs.ndim != 1:
        raise ValueError(f"{context} must be 1D, got shape {epochs.shape}")
    if epochs.dtype.kind != "i":
        raise TypeError(f"{context} must have signed integer dtype (kind=='i'), got {epochs.dtype}")
    e64 = np.asarray(epochs, dtype=np.int64)
    if e64.size > 0:
        lo_d = int(np.min(e64))
        hi_d = int(np.max(e64))
        if lo_d < -MAX_SAFE_EPOCH_DAY or hi_d > MAX_SAFE_EPOCH_DAY:
            raise ValueError(
                f"{context} epoch day [{lo_d}, {hi_d}] overflows int64 nanoseconds "
                f"(allowed [-{MAX_SAFE_EPOCH_DAY}, {MAX_SAFE_EPOCH_DAY}])"
            )
    return e64 * np.int64(NS_PER_DAY)


def _f32_bits(val: np.float32) -> int:
    return int(np.asarray(val, dtype=np.float32).view(np.uint32).item())


def _f64_bits(val: float) -> int:
    return int(np.asarray(val, dtype=np.float64).view(np.uint64).item())


def _u32_to_f32(bits: int) -> np.float32:
    return np.asarray(np.uint32(bits), dtype=np.uint32).view(np.float32).item()


def _u64_to_f64(bits: int) -> float:
    return float(np.asarray(np.uint64(bits), dtype=np.uint64).view(np.float64).item())


def _log_dist(a: float, b: float) -> float:
    return abs(math.log(a) - math.log(b))


def _rel_above(val: float, bound: float) -> float:
    """Overflow-free ``(val - bound) / bound`` for finite ``val > bound > 0``."""
    log_ratio = math.log(val) - math.log(bound)
    if log_ratio > 600.0:
        return math.expm1(600.0)
    if log_ratio < 1.0:
        return (val - bound) / bound
    return math.expm1(log_ratio)


def _matches_split_ratio(ratio: float, tol: float) -> bool:
    if not (math.isfinite(ratio) and ratio > 0.0):
        return False
    rel = np.abs(ratio - _EXTENDED_SPLIT_RATIOS) / _EXTENDED_SPLIT_RATIOS
    return bool(np.any(rel <= tol))


def _reject_json_nonfinite(tok: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {tok!r}")


def epoch_day_to_iso(day_int: int) -> str:
    if not (
        type(day_int) is int
        or (isinstance(day_int, np.signedinteger) and day_int.dtype.kind == "i")
    ):
        raise TypeError(f"day_int must be a signed integer, got {type(day_int).__name__}")
    iv = int(day_int)
    min_ord_day = date.min.toordinal() - EPOCH_1970.toordinal()
    max_ord_day = date.max.toordinal() - EPOCH_1970.toordinal()
    if iv < min_ord_day or iv > max_ord_day:
        iv_repr = f"<int bit_length={iv.bit_length()}>" if iv.bit_length() > 128 else str(iv)
        raise ValueError(f"day_int {iv_repr} out of ISO date range [{min_ord_day}, {max_ord_day}]")
    return (EPOCH_1970 + timedelta(days=iv)).isoformat()


def epoch_day_to_ns(day_int: int) -> int:
    if not (
        type(day_int) is int
        or (isinstance(day_int, np.signedinteger) and day_int.dtype.kind == "i")
    ):
        raise TypeError(f"day_int must be a signed integer, got {type(day_int).__name__}")
    iv = int(day_int)
    if iv < -MAX_SAFE_EPOCH_DAY or iv > MAX_SAFE_EPOCH_DAY:
        iv_repr = f"<int bit_length={iv.bit_length()}>" if iv.bit_length() > 128 else str(iv)
        raise ValueError(
            f"day_int {iv_repr} overflows int64 nanoseconds "
            f"(allowed [-{MAX_SAFE_EPOCH_DAY}, {MAX_SAFE_EPOCH_DAY}])"
        )
    return iv * NS_PER_DAY


# ---------------------------------------------------------------------------
# Strictly-causal, anti-fabrication, idempotent single-bar OHLC repair
# ---------------------------------------------------------------------------


def repair_ohlc_bar_causal(
    o_raw: float,
    h_raw: float,
    l_raw: float,
    c_raw: float,
    c_prev: float | None,
    *,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
    is_traded: bool = True,
) -> tuple[float, float, float, float, int]:
    """Repair ONE OHLC bar strictly causally using ONLY ``(O_t, H_t, L_t, C_t)`` and ``C_{t-1}``.

    Guarantees:
      - Literal ``0.000e+00`` lookahead (no access to ``t + 1 .. T``).
      - Exact output invariant: either all four fields are ``NaN`` (absent bar), OR
        ``0 < L' <= min(O', C') <= max(O', C') <= H'`` with all four finite.
      - Anti-fabrication: isolated corrupt open/close prints far outside ``[L_t, H_t]``
        (e.g. ``VIX 2004-11-08 O=2.58``, ``EMX O=100,001``, ``PETQ O=0.0001``) are clamped
        into ``[L_t, H_t]`` without stretching ``L_t`` / ``H_t``.
      - Idempotency: invoking a second time on ``(O', H', L', C', c_prev)`` returns the exact
        same 4 floats with ``flags == FLAG_NONE``.
    """
    o = float(o_raw)
    h = float(h_raw)
    lo = float(l_raw)
    c = float(c_raw)
    fo, fh, fl, fc = math.isfinite(o), math.isfinite(h), math.isfinite(lo), math.isfinite(c)

    if not (fo or fh or fl or fc):
        if math.isnan(o) and math.isnan(h) and math.isnan(lo) and math.isnan(c):
            return (o, h, lo, c, int(OHLCVRepairFlag.FLAG_NONE))
        return (
            math.nan,
            math.nan,
            math.nan,
            math.nan,
            int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED),
        )

    has_prev = c_prev is not None and math.isfinite(c_prev) and c_prev > 0.0
    cp = float(c_prev) if has_prev else math.nan
    flags = 0

    # Fast-path: already 100% finite, strictly positive, and properly enveloped -> exact no-op!
    if (
        fo
        and fh
        and fl
        and fc
        and o > 0.0
        and h > 0.0
        and lo > 0.0
        and c > 0.0
        and lo <= h
        and lo <= o <= h
        and lo <= c <= h
    ):
        return (o, h, lo, c, int(OHLCVRepairFlag.FLAG_NONE))

    # Step 1: Non-finite (NaN or ±Inf) single/partial fields
    if not (fo and fh and fl and fc):
        # Convert ±Inf to NaN conceptually
        o = o if fo else math.nan
        h = h if fh else math.nan
        lo = lo if fl else math.nan
        c = c if fc else math.nan
        pos_vals = [v for v in (o, h, lo, c) if math.isfinite(v) and v > 0.0]
        if not pos_vals or (not is_traded and not (fc and c > 0.0)):
            # Untraded orphan bar missing a valid positive close (e.g. H-only) -> ERA_ABSENT NaN
            flags |= int(OHLCVRepairFlag.FLAG_PARTIAL_NAN_REPAIRED)
            return (math.nan, math.nan, math.nan, math.nan, flags)
        flags |= int(OHLCVRepairFlag.FLAG_PARTIAL_NAN_REPAIRED)
        if not (fc and c > 0.0):
            if fc and c <= 0.0:
                flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            # Active bar missing C: anchor strictly causally within available positive quotes
            p_lo, p_hi = min(pos_vals), max(pos_vals)
            c = min(max(cp, p_lo), p_hi) if has_prev else (o if (fo and o > 0.0) else p_lo)
            fc = True
        if not (fh and h > 0.0):
            if fh and h <= 0.0:
                flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)
            h = max(v for v in (o, lo, c) if math.isfinite(v) and v > 0.0)
            fh = True
        if not (fl and lo > 0.0):
            if fl and lo <= 0.0:
                flags |= int(OHLCVRepairFlag.FLAG_ZERO_LOW_REPAIRED)
            lo = min(v for v in (o, h, c) if math.isfinite(v) and v > 0.0)
            fl = True
        if not (fo and o > 0.0):
            if fo and o <= 0.0:
                flags |= int(OHLCVRepairFlag.FLAG_ZERO_OPEN_REPAIRED)
            bnd_lo, bnd_hi = min(lo, h), max(lo, h)
            o = min(max(cp, bnd_lo), bnd_hi) if has_prev else c
            fo = True

    # Step 2: Zero / negative price glitch repair (never erase real bankruptcy positive C_t!)
    if o <= 0.0 or h <= 0.0 or lo <= 0.0 or c <= 0.0:
        pos_vals = [v for v in (o, h, lo, c) if v > 0.0]
        if not pos_vals:
            flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            return (math.nan, math.nan, math.nan, math.nan, flags)
        if c <= 0.0:
            flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            c = min(max(cp, min(pos_vals)), max(pos_vals)) if has_prev else min(pos_vals)
        if h <= 0.0:
            flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)
            h = max(v for v in (o, lo, c) if v > 0.0)
        if lo <= 0.0:
            flags |= int(OHLCVRepairFlag.FLAG_ZERO_LOW_REPAIRED)
            lo = min(v for v in (o, h, c) if v > 0.0)
        if o <= 0.0:
            flags |= int(OHLCVRepairFlag.FLAG_ZERO_OPEN_REPAIRED)
            bnd_lo, bnd_hi = min(lo, h), max(lo, h)
            o = min(max(cp, bnd_lo), bnd_hi) if has_prev else c

    # Step 3: Inverted intraday range H_t < L_t (distinguish decimal shift vs simple swap!)
    if h < lo:
        log_shift_thresh = math.log(config.hl_decimal_shift_ratio)
        if _log_dist(lo, h) >= log_shift_thresh:
            # Order-of-magnitude decimal shift (e.g. EPR-C 2012-12-28: L=18.905, H=C=1.9081)
            flags |= int(
                OHLCVRepairFlag.FLAG_DECIMAL_SHIFT_QUARANTINED
                | OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED
            )
            anchor = cp if has_prev else o
            if _log_dist(lo, anchor) <= _log_dist(h, anchor):
                # lo is the sane level; h (and possibly c/o) suffered downward decimal shift
                o_sane = _log_dist(o, lo) < log_shift_thresh
                h = max(lo, o) if o_sane else lo
                if not o_sane:
                    o = min(max(anchor, lo), h) if has_prev else lo
                    flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if c < lo and (lo - c) / lo > config.corrupt_print_rel_thresh:
                    c = min(max(cp, lo), h) if has_prev else lo
                    flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
            else:
                # h is the sane level; lo suffered upward decimal shift
                o_sane = _log_dist(o, h) < log_shift_thresh
                lo = min(h, o) if o_sane else h
                if not o_sane:
                    o = min(max(anchor, lo), h) if has_prev else h
                    flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if c > h and _rel_above(c, h) > config.corrupt_print_rel_thresh:
                    c = min(max(cp, lo), h) if has_prev else h
                    flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
        else:
            # Genuine swapped H/L (e.g. AMCA 2020-09-25: H=28.492, L=29.218)
            lo, h = h, lo
            flags |= int(OHLCVRepairFlag.FLAG_HL_SWAPPED)

    # Step 4: Anti-fabrication open/close vs intraday [L_t, H_t] check
    o_out = (o < lo) or (o > h)
    c_out = (c < lo) or (c > h)
    if o_out and c_out:
        flags |= int(OHLCVRepairFlag.FLAG_BOTH_OC_OUTSIDE_RANGE)

    # 4a. Single corrupt open print (C_t is inside [L_t, H_t])
    if o_out and not c_out:
        if o < lo:
            rel = (lo - o) / lo
            near_prev_is_range = (not has_prev) or (_log_dist(lo, cp) < _log_dist(o, cp))
            if rel > config.extreme_stub_rel_thresh or (
                rel > config.corrupt_print_rel_thresh and near_prev_is_range
            ):
                o = lo
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if rel > 1.0 - (1.0 / config.unphysical_stub_rel_thresh):
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            else:
                lo = o
                flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_LOW_EXTEND)
        else:
            rel = _rel_above(o, h)
            near_prev_is_range = (not has_prev) or (_log_dist(h, cp) < _log_dist(o, cp))
            if rel > config.extreme_stub_rel_thresh or (
                rel > config.corrupt_print_rel_thresh and near_prev_is_range
            ):
                o = h
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if rel > config.unphysical_stub_rel_thresh:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            else:
                h = o
                flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)

    # 4b. Single corrupt close print (O_t is inside [L_t, H_t])
    elif c_out and not o_out:
        if c < lo:
            rel = (lo - c) / lo
            near_prev_is_range = (not has_prev) or (_log_dist(lo, cp) < _log_dist(c, cp))
            if rel > config.extreme_stub_rel_thresh or (
                rel > config.corrupt_print_rel_thresh and near_prev_is_range
            ):
                c = lo
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
                if rel > 1.0 - (1.0 / config.unphysical_stub_rel_thresh):
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            else:
                lo = c
                flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_LOW_EXTEND)
        else:
            rel = _rel_above(c, h)
            near_prev_is_range = (not has_prev) or (_log_dist(h, cp) < _log_dist(c, cp))
            if rel > config.extreme_stub_rel_thresh or (
                rel > config.corrupt_print_rel_thresh and near_prev_is_range
            ):
                c = h
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
                if rel > config.unphysical_stub_rel_thresh:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            else:
                h = c
                flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)

    # 4c. Both O_t and C_t outside [L_t, H_t]
    elif o_out and c_out:
        # Handle extreme individual stub quotes first; otherwise minimal envelope extension
        down_unphys = 1.0 - (1.0 / config.unphysical_stub_rel_thresh)
        if o < lo:
            rel_o = (lo - o) / lo
            if rel_o > config.extreme_stub_rel_thresh and (
                (not has_prev) or (_log_dist(lo, cp) < _log_dist(o, cp))
            ):
                o = lo
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if rel_o > down_unphys:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
        elif o > h:
            rel_o = _rel_above(o, h)
            if rel_o > config.extreme_stub_rel_thresh and (
                (not has_prev) or (_log_dist(h, cp) < _log_dist(o, cp))
            ):
                o = h
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP)
                if rel_o > config.unphysical_stub_rel_thresh:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
        if c < lo:
            rel_c = (lo - c) / lo
            if rel_c > config.extreme_stub_rel_thresh and (
                (not has_prev) or (_log_dist(lo, cp) < _log_dist(c, cp))
            ):
                c = lo
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
                if rel_c > down_unphys:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
        elif c > h:
            rel_c = _rel_above(c, h)
            if rel_c > config.extreme_stub_rel_thresh and (
                (not has_prev) or (_log_dist(h, cp) < _log_dist(c, cp))
            ):
                c = h
                flags |= int(OHLCVRepairFlag.FLAG_CORRUPT_CLOSE_CLAMP)
                if rel_c > config.unphysical_stub_rel_thresh:
                    flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
        new_lo = min(lo, o, c)
        new_hi = max(h, o, c)
        if new_lo < lo:
            lo = new_lo
            flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_LOW_EXTEND)
        if new_hi > h:
            h = new_hi
            flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)

    # Final defensive envelope guarantee (catches any residual edge case)
    if lo > min(o, c):
        lo = min(o, c)
        flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_LOW_EXTEND)
    if h < max(o, c):
        h = max(o, c)
        flags |= int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND)

    return (o, h, lo, c, flags)


def classify_causal_cliff(
    o_t: float,
    c_t: float,
    c_prev: float,
    vol_ratio: float | None,
    dvol_ratio: float | None,
    *,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[int, str]:
    """Non-destructive strictly-causal classification of a price return vs ``c_prev``."""
    if not (math.isfinite(c_t) and math.isfinite(c_prev) and c_t > 0.0 and c_prev > 0.0):
        return (0, "NONE")
    ratio = c_t / c_prev
    simple_ret = ratio - 1.0
    abs_ret = abs(simple_ret)
    flags = 0

    has_vr = vol_ratio is not None and math.isfinite(vol_ratio)
    has_dvr = dvol_ratio is not None and math.isfinite(dvol_ratio)
    hi_vol = has_vr and float(vol_ratio) >= config.vol_shock_ratio
    # Guard dollar-volume shock against mechanical C_t * V_t inflation when share volume drops
    hi_dvol = (
        has_dvr
        and float(dvol_ratio) >= config.dvol_shock_ratio
        and (not has_vr or float(vol_ratio) >= 1.0)
    )
    body_rel = abs(c_t - o_t) / c_t if (math.isfinite(o_t) and c_t > 0.0) else 1.0

    # Canonical split sentinel (reachable for 3:2 split |2/3 - 1| = 0.333 > 0.30)
    is_split = (
        abs_ret > config.split_ret_thresh
        and _matches_split_ratio(ratio, config.split_ratio_tol)
        and body_rel <= config.split_intraday_body_max
        and not hi_dvol
    )
    if is_split:
        flags |= int(OHLCVRepairFlag.FLAG_UNADJUSTED_SPLIT_CANDIDATE)

    if abs_ret <= config.cliff_abs_ret_thresh:
        return (flags, "UNADJUSTED_SPLIT_CANDIDATE" if is_split else "NONE")

    if c_t < config.penny_tail_price or c_prev < config.penny_tail_price:
        flags |= int(OHLCVRepairFlag.FLAG_PENNY_TAIL)

    if simple_ret < -config.cliff_abs_ret_thresh and (
        c_t <= config.bankruptcy_price_max
        and (
            c_prev <= config.bankruptcy_prev_max
            or (has_vr and float(vol_ratio) >= config.bankruptcy_vol_ratio)
        )
    ):
        flags |= int(OHLCVRepairFlag.FLAG_BANKRUPTCY_DELIST_PRESERVED)

    if hi_vol or hi_dvol:
        flags |= int(OHLCVRepairFlag.FLAG_GENUINE_SHOCK)
    elif not is_split:
        flags |= int(OHLCVRepairFlag.FLAG_BAD_TICK_LOW_VOL)

    # Provably unphysical >100x / <0.01x low-vol single-day jump from >= $1 price (underflow-safe)
    log_jump = abs(math.log(c_t) - math.log(c_prev))
    if log_jump >= math.log(config.unphysical_jump_factor) and not hi_vol and c_prev >= 1.0:
        flags |= int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)

    if flags & int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED):
        label = "UNPHYSICAL_QUOTE_QUARANTINED"
    elif is_split:
        label = "UNADJUSTED_SPLIT_CANDIDATE"
    elif flags & int(OHLCVRepairFlag.FLAG_BANKRUPTCY_DELIST_PRESERVED):
        label = "BANKRUPTCY_DELIST_PRESERVED"
    elif flags & int(OHLCVRepairFlag.FLAG_GENUINE_SHOCK):
        label = "GENUINE_SHOCK"
    elif flags & int(OHLCVRepairFlag.FLAG_PENNY_TAIL):
        label = "PENNY_TAIL"
    else:
        label = "BAD_TICK_LOW_VOL"
    return (flags, label)


# ---------------------------------------------------------------------------
# In-memory causal panel repair + bit-exact inverse ledger (for testing & reuse)
# ---------------------------------------------------------------------------


def _empty_ledger_buf() -> dict[str, list[Any]]:
    return {fld.name: [] for fld in CELL_LEDGER_SCHEMA}


def _append_ledger_f32(
    buf: dict[str, list[Any]],
    *,
    source_file: str,
    entity_id: str,
    col_idx: int,
    row_idx: int,
    ts_ns: int,
    field: str,
    orig_f32: np.float32,
    rep_f32: np.float32,
    flag_code: int,
) -> None:
    ob = _f32_bits(orig_f32)
    rb = _f32_bits(rep_f32)
    if ob == rb:
        return
    buf["source_file"].append(source_file)
    buf["entity_id"].append(entity_id)
    buf["col_idx"].append(int(col_idx))
    buf["row_idx"].append(int(row_idx))
    buf["ts_ns"].append(int(ts_ns))
    buf["field"].append(field)
    buf["value_dtype"].append("float32")
    buf["orig_value"].append(float(orig_f32))
    buf["repaired_value"].append(float(rep_f32))
    buf["orig_bits_u64"].append(ob)
    buf["repaired_bits_u64"].append(rb)
    buf["orig_str"].append(None)
    buf["repaired_str"].append(None)
    buf["flag_code"].append(int(flag_code))
    buf["flag_names"].append(format_flag_names(flag_code))


def _append_ledger_f64(
    buf: dict[str, list[Any]],
    *,
    source_file: str,
    entity_id: str,
    col_idx: int,
    row_idx: int,
    ts_ns: int,
    field: str,
    orig_f64: float,
    rep_f64: float,
    flag_code: int,
) -> None:
    ob = _f64_bits(orig_f64)
    rb = _f64_bits(rep_f64)
    if ob == rb:
        return
    buf["source_file"].append(source_file)
    buf["entity_id"].append(entity_id)
    buf["col_idx"].append(int(col_idx))
    buf["row_idx"].append(int(row_idx))
    buf["ts_ns"].append(int(ts_ns))
    buf["field"].append(field)
    buf["value_dtype"].append("float64")
    buf["orig_value"].append(float(orig_f64))
    buf["repaired_value"].append(float(rep_f64))
    buf["orig_bits_u64"].append(ob)
    buf["repaired_bits_u64"].append(rb)
    buf["orig_str"].append(None)
    buf["repaired_str"].append(None)
    buf["flag_code"].append(int(flag_code))
    buf["flag_names"].append(format_flag_names(flag_code))


def _append_ledger_str(
    buf: dict[str, list[Any]],
    *,
    source_file: str,
    entity_id: str,
    row_idx: int,
    ts_ns: int,
    field: str,
    value_dtype: str,
    orig_str: str | None,
    rep_str: str | None,
    flag_code: int,
) -> None:
    buf["source_file"].append(source_file)
    buf["entity_id"].append(entity_id)
    buf["col_idx"].append(-1)
    buf["row_idx"].append(int(row_idx))
    buf["ts_ns"].append(int(ts_ns))
    buf["field"].append(field)
    buf["value_dtype"].append(value_dtype)
    buf["orig_value"].append(None)
    buf["repaired_value"].append(None)
    buf["orig_bits_u64"].append(0)
    buf["repaired_bits_u64"].append(0)
    buf["orig_str"].append(orig_str)
    buf["repaired_str"].append(rep_str)
    buf["flag_code"].append(int(flag_code))
    buf["flag_names"].append(format_flag_names(flag_code))


def ledger_buf_to_table(buf: dict[str, list[Any]]) -> pa.Table:
    arrays = [pa.array(buf[fld.name], type=fld.type) for fld in CELL_LEDGER_SCHEMA]
    return pa.Table.from_arrays(arrays, schema=CELL_LEDGER_SCHEMA)


def _cast_f32_preserve_envelope(
    o: float, h: float, lo: float, c: float
) -> tuple[np.float32, np.float32, np.float32, np.float32]:
    """Cast repaired bar to pure IEEE ``float32`` without introducing rounding inversions."""
    if not (math.isfinite(o) and math.isfinite(h) and math.isfinite(lo) and math.isfinite(c)):
        nan32 = np.float32(np.nan)
        return (nan32, nan32, nan32, nan32)
    fmax = float(np.finfo(np.float32).max)
    fmin = float(np.finfo(np.float32).smallest_normal)
    o32 = np.float32(min(max(o, fmin), fmax))
    h32 = np.float32(min(max(h, fmin), fmax))
    l32 = np.float32(min(max(lo, fmin), fmax))
    c32 = np.float32(min(max(c, fmin), fmax))
    l32 = np.float32(min(float(l32), float(o32), float(c32), float(h32)))
    h32 = np.float32(max(float(h32), float(o32), float(c32), float(l32)))
    return (o32, h32, l32, c32)


def repair_ohlc_panel_causal(
    open_f32: np.ndarray,
    high_f32: np.ndarray,
    low_f32: np.ndarray,
    close_f32: np.ndarray,
    *,
    vol_f32: np.ndarray | None = None,
    traded_mask: np.ndarray | None = None,
    timestamps_ns: np.ndarray | None = None,
    tickers: Sequence[str] | None = None,
    source_file: str = "panels/US",
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    pa.Table,
    dict[str, int],
]:
    """In-memory strictly-causal OHLC ``float32`` panel repair returning bit-exact ledger."""
    for nm, arr in (
        ("open_f32", open_f32),
        ("high_f32", high_f32),
        ("low_f32", low_f32),
        ("close_f32", close_f32),
    ):
        if arr.dtype != np.float32:
            raise TypeError(f"{nm} must be pure IEEE float32 (#1934), got {arr.dtype}")
        if arr.ndim != 2:
            raise ValueError(f"{nm} must be 2D [T, N], got shape {arr.shape}")
    shape = open_f32.shape
    if not (high_f32.shape == shape and low_f32.shape == shape and close_f32.shape == shape):
        raise ValueError("OHLC arrays must share identical 2D shape")
    n_t, n_a = shape
    if vol_f32 is not None:
        if vol_f32.dtype != np.float32 or vol_f32.shape != shape:
            raise ValueError(f"vol_f32 must be float32 shape {shape}")
    if traded_mask is not None:
        if traded_mask.dtype != np.bool_ or traded_mask.shape != shape:
            raise ValueError(f"traded_mask must be bool shape {shape}")
    if timestamps_ns is not None:
        if timestamps_ns.dtype != np.int64 or timestamps_ns.shape != (n_t,):
            raise ValueError(f"timestamps_ns must be int64 shape ({n_t},)")
    tks = [f"A{j}" for j in range(n_a)] if tickers is None else list(tickers)
    if len(tks) != n_a:
        raise ValueError(f"tickers length {len(tks)} != {n_a}")

    ro = open_f32.copy()
    rh = high_f32.copy()
    rl = low_f32.copy()
    rc = close_f32.copy()
    flags = np.zeros(shape, dtype=np.uint16)
    lbuf = _empty_ledger_buf()
    stats = {"bars_repaired": 0, "cells_modified": 0, "cliffs_gt_50pct": 0}

    prev_c = np.full(n_a, np.nan, dtype=np.float64)
    prev_tr = np.zeros(n_a, dtype=bool)
    w_sz = config.vol_window
    vol_ring = np.full((w_sz, n_a), np.nan, dtype=np.float64)
    dvol_ring = np.full((w_sz, n_a), np.nan, dtype=np.float64)
    ring_pos = np.zeros(n_a, dtype=np.int32)

    for t in range(n_t):
        ts_t = int(timestamps_ns[t]) if timestamps_ns is not None else t * NS_PER_DAY
        o_r = ro[t]
        h_r = rh[t]
        l_r = rl[t]
        c_r = rc[t]
        tm_r = traded_mask[t] if traded_mask is not None else np.ones(n_a, dtype=bool)
        fo, fh, fl, fc = np.isfinite(o_r), np.isfinite(h_r), np.isfinite(l_r), np.isfinite(c_r)
        inf_any = np.isinf(o_r) | np.isinf(h_r) | np.isinf(l_r) | np.isinf(c_r)
        fin_any = fo | fh | fl | fc
        fin_all = fo & fh & fl & fc
        ok_fast = (
            fin_all
            & (o_r > 0.0)
            & (h_r > 0.0)
            & (l_r > 0.0)
            & (c_r > 0.0)
            & (l_r <= h_r)
            & (l_r <= o_r)
            & (o_r <= h_r)
            & (l_r <= c_r)
            & (c_r <= h_r)
        )
        need_fix = (fin_any | inf_any) & (~ok_fast)
        for j in np.flatnonzero(need_fix).tolist():
            cp = float(prev_c[j]) if math.isfinite(prev_c[j]) else None
            no, nh, nl, nc, flg = repair_ohlc_bar_causal(
                float(o_r[j]),
                float(h_r[j]),
                float(l_r[j]),
                float(c_r[j]),
                cp,
                config=config,
                is_traded=bool(tm_r[j]),
            )
            o32, h32, l32, c32 = _cast_f32_preserve_envelope(no, nh, nl, nc)
            orig_tuple = (o_r[j], h_r[j], l_r[j], c_r[j])
            rep_tuple = (o32, h32, l32, c32)
            changed = False
            for fname, ov, rv in zip(
                ("open_adj", "high_adj", "low_adj", "close_adj"),
                orig_tuple,
                rep_tuple,
                strict=True,
            ):
                if _f32_bits(ov) != _f32_bits(rv):
                    _append_ledger_f32(
                        lbuf,
                        source_file=source_file,
                        entity_id=tks[j],
                        col_idx=j,
                        row_idx=t,
                        ts_ns=ts_t,
                        field=fname,
                        orig_f32=ov,
                        rep_f32=rv,
                        flag_code=flg,
                    )
                    stats["cells_modified"] += 1
                    changed = True
            if changed:
                ro[t, j] = o32
                rh[t, j] = h32
                rl[t, j] = l32
                rc[t, j] = c32
                stats["bars_repaired"] += 1
            flags[t, j] |= np.uint16(flg)

        # Non-destructive strictly-causal cliff classification on consecutive traded positive closes
        c_now = rc[t].astype(np.float64)
        o_now = ro[t].astype(np.float64)
        pos_now = np.isfinite(c_now) & (c_now > 0.0)
        both_c = tm_r & prev_tr & pos_now & np.isfinite(prev_c) & (prev_c > 0.0)
        if np.any(both_c):
            bidx = np.flatnonzero(both_c)
            rr = (c_now[bidx] / prev_c[bidx]) - 1.0
            prefilter = min(config.split_ret_thresh, config.cliff_abs_ret_thresh)
            cand = bidx[np.abs(rr) > prefilter]
            for j in cand.tolist():
                vr_c: float | None = None
                dvr_c: float | None = None
                if vol_f32 is not None:
                    vt = float(vol_f32[t, j])
                    if math.isfinite(vt) and vt > 0.0:
                        vw = vol_ring[:, j]
                        vw = vw[np.isfinite(vw)]
                        if vw.size >= config.vol_min_obs:
                            mv = float(np.median(vw))
                            if mv > 0.0:
                                vr_c = vt / mv
                        dw = dvol_ring[:, j]
                        dw = dw[np.isfinite(dw)]
                        if dw.size >= config.vol_min_obs:
                            md = float(np.median(dw))
                            if md > 0.0:
                                dvr_c = (float(c_now[j]) * vt) / md
                cflg, _ = classify_causal_cliff(
                    float(o_now[j]),
                    float(c_now[j]),
                    float(prev_c[j]),
                    vr_c,
                    dvr_c,
                    config=config,
                )
                if cflg:
                    flags[t, j] |= np.uint16(cflg)
                if abs((float(c_now[j]) / float(prev_c[j])) - 1.0) > config.cliff_abs_ret_thresh:
                    stats["cliffs_gt_50pct"] += 1

        # Advance strictly causal state for t + 1
        upd_c = pos_now
        prev_c[upd_c] = c_now[upd_c]
        prev_tr = tm_r & pos_now
        if vol_f32 is not None:
            v_now = vol_f32[t].astype(np.float64)
            v_ok = tm_r & pos_now & np.isfinite(v_now) & (v_now > 0.0)
            if np.any(v_ok):
                vi = np.flatnonzero(v_ok)
                rp = ring_pos[vi] % w_sz
                vol_ring[rp, vi] = v_now[vi]
                dvol_ring[rp, vi] = c_now[vi] * v_now[vi]
                ring_pos[vi] += 1

    return (ro, rh, rl, rc, flags, ledger_buf_to_table(lbuf), stats)


def apply_inverse_ledger_fp32(
    arrays_by_field: Mapping[str, np.ndarray],
    ledger: pa.Table,
    *,
    source_file: str,
) -> dict[str, np.ndarray]:
    """Restore original IEEE ``float32`` arrays bit-for-bit using ``orig_bits_u64``."""
    restored = {k: v.copy() for k, v in arrays_by_field.items()}
    sf_col = ledger["source_file"].to_pylist()
    fld_col = ledger["field"].to_pylist()
    row_col = ledger["row_idx"].to_numpy(zero_copy_only=False)
    col_col = ledger["col_idx"].to_numpy(zero_copy_only=False)
    ob_col = ledger["orig_bits_u64"].to_numpy(zero_copy_only=False)
    views = {k: arr.view(np.uint32) for k, arr in restored.items()}
    for i in range(ledger.num_rows):
        if sf_col[i] != source_file:
            continue
        fn = fld_col[i]
        if fn in views:
            views[fn][int(row_col[i]), int(col_col[i])] = np.uint32(ob_col[i])
    return restored


def apply_inverse_ledger_fp64_1d(
    arrays_by_field: Mapping[str, np.ndarray],
    ledger: pa.Table,
    *,
    source_file: str,
) -> dict[str, np.ndarray]:
    """Restore original 1D IEEE ``float64`` arrays bit-for-bit using ``orig_bits_u64``."""
    restored = {k: v.copy() for k, v in arrays_by_field.items()}
    sf_col = ledger["source_file"].to_pylist()
    fld_col = ledger["field"].to_pylist()
    row_col = ledger["row_idx"].to_numpy(zero_copy_only=False)
    ob_col = ledger["orig_bits_u64"].to_numpy(zero_copy_only=False)
    views = {k: arr.view(np.uint64) for k, arr in restored.items()}
    for i in range(ledger.num_rows):
        if sf_col[i] != source_file:
            continue
        fn = fld_col[i]
        if fn in views:
            views[fn][int(row_col[i])] = np.uint64(ob_col[i])
    return restored


# ---------------------------------------------------------------------------
# Streaming low-RAM (< 450 MB RSS) panel materializer (for full 92.37M-cell US panel)
# ---------------------------------------------------------------------------


def materialize_us_panel_streaming(
    src_us_dir: Path,
    dst_us_dir: Path,
    forbidden_roots: Sequence[Path],
    *,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Stream-repair ``panels/US`` OHLC arrays atomically in bounded ``ROW_CHUNK`` slices."""
    assert_safe_output_path(dst_us_dir, forbidden_roots)
    dst_us_dir.mkdir(parents=True, exist_ok=True)
    with open(src_us_dir / "tickers.json", encoding="utf-8") as fh:
        tickers: list[str] = json.load(fh, parse_constant=_reject_json_nonfinite)
    epochs = np.load(src_us_dir / "session_epochs.npy")
    ts_ns = _strict_epoch_days_to_ns(epochs, context="panels/US/session_epochs")
    validate_pit_timestamps_ns(
        ts_ns, name="panels/US/session_epochs", data_mode=DataMode.MODE_A_PRE2024
    )

    Om = np.load(src_us_dir / "open_adj.npy", mmap_mode="r")
    Hm = np.load(src_us_dir / "high_adj.npy", mmap_mode="r")
    Lm = np.load(src_us_dir / "low_adj.npy", mmap_mode="r")
    Cm = np.load(src_us_dir / "close_adj.npy", mmap_mode="r")
    VAm = np.load(src_us_dir / "vol_adj.npy", mmap_mode="r")
    TMm = np.load(src_us_dir / "traded_mask.npy", mmap_mode="r")
    n_t, n_a = Om.shape
    if (n_t, n_a) != (int(epochs.shape[0]), len(tickers)):
        raise ValueError(
            f"Panel shape mismatch: {(n_t, n_a)} vs ({int(epochs.shape[0])}, {len(tickers)})"
        )

    pid = os.getpid()
    tmp_paths = {
        "open_adj": dst_us_dir / f".open_adj.npy.{pid}.tmp",
        "high_adj": dst_us_dir / f".high_adj.npy.{pid}.tmp",
        "low_adj": dst_us_dir / f".low_adj.npy.{pid}.tmp",
        "close_adj": dst_us_dir / f".close_adj.npy.{pid}.tmp",
        "flags": dst_us_dir / f".quality_flags_u16.npy.{pid}.tmp",
    }
    for tp in tmp_paths.values():
        tp.unlink(missing_ok=True)

    lbuf = _empty_ledger_buf()
    cbuf: dict[str, list[Any]] = {fld.name: [] for fld in CLIFF_REVIEW_SCHEMA}
    flag_hist: dict[str, int] = {m.name: 0 for m in OHLCVRepairFlag if m.value != 0 and m.name}
    stats: dict[str, Any] = {
        "shape": [n_t, n_a],
        "bars_repaired_traded": 0,
        "bars_repaired_untraded": 0,
        "cells_modified": 0,
        "cliffs_gt_50pct": 0,
        "cliff_classes": {},
    }
    src_rel = "dataset_v14_complete/panels/US"

    try:
        out_o = np.lib.format.open_memmap(
            tmp_paths["open_adj"], mode="w+", dtype=np.float32, shape=(n_t, n_a)
        )
        out_h = np.lib.format.open_memmap(
            tmp_paths["high_adj"], mode="w+", dtype=np.float32, shape=(n_t, n_a)
        )
        out_l = np.lib.format.open_memmap(
            tmp_paths["low_adj"], mode="w+", dtype=np.float32, shape=(n_t, n_a)
        )
        out_c = np.lib.format.open_memmap(
            tmp_paths["close_adj"], mode="w+", dtype=np.float32, shape=(n_t, n_a)
        )
        out_f = np.lib.format.open_memmap(
            tmp_paths["flags"], mode="w+", dtype=np.uint16, shape=(n_t, n_a)
        )

        prev_c = np.full(n_a, np.nan, dtype=np.float64)
        prev_tr = np.zeros(n_a, dtype=bool)
        w_sz = config.vol_window
        vol_ring = np.full((w_sz, n_a), np.nan, dtype=np.float64)
        dvol_ring = np.full((w_sz, n_a), np.nan, dtype=np.float64)
        ring_pos = np.zeros(n_a, dtype=np.int32)

        for r0 in range(0, n_t, config.row_chunk):
            r1 = min(n_t, r0 + config.row_chunk)
            oc = np.array(Om[r0:r1], dtype=np.float32, copy=True)
            hc = np.array(Hm[r0:r1], dtype=np.float32, copy=True)
            lc = np.array(Lm[r0:r1], dtype=np.float32, copy=True)
            cc = np.array(Cm[r0:r1], dtype=np.float32, copy=True)
            vc = np.asarray(VAm[r0:r1], dtype=np.float32)
            tmc = np.asarray(TMm[r0:r1], dtype=np.bool_)
            fc_chunk = np.zeros((r1 - r0, n_a), dtype=np.uint16)

            for lr in range(r1 - r0):
                t = r0 + lr
                ts_t = int(ts_ns[t])
                o_r = oc[lr]
                h_r = hc[lr]
                l_r = lc[lr]
                c_r = cc[lr]
                tm_r = tmc[lr]

                fo = np.isfinite(o_r)
                fh = np.isfinite(h_r)
                fl = np.isfinite(l_r)
                fc = np.isfinite(c_r)
                inf_any = np.isinf(o_r) | np.isinf(h_r) | np.isinf(l_r) | np.isinf(c_r)
                fin_any = fo | fh | fl | fc
                fin_all = fo & fh & fl & fc
                ok_fast = (
                    fin_all
                    & (o_r > 0.0)
                    & (h_r > 0.0)
                    & (l_r > 0.0)
                    & (c_r > 0.0)
                    & (l_r <= h_r)
                    & (l_r <= o_r)
                    & (o_r <= h_r)
                    & (l_r <= c_r)
                    & (c_r <= h_r)
                )
                need_fix = (fin_any | inf_any) & (~ok_fast)
                if np.any(need_fix):
                    for j in np.flatnonzero(need_fix).tolist():
                        cp = float(prev_c[j]) if math.isfinite(prev_c[j]) else None
                        no, nh, nl, nc, flg = repair_ohlc_bar_causal(
                            float(o_r[j]),
                            float(h_r[j]),
                            float(l_r[j]),
                            float(c_r[j]),
                            cp,
                            config=config,
                            is_traded=bool(tm_r[j]),
                        )
                        o32, h32, l32, c32 = _cast_f32_preserve_envelope(no, nh, nl, nc)
                        changed = False
                        for fname, ov, rv in (
                            ("open_adj", o_r[j], o32),
                            ("high_adj", h_r[j], h32),
                            ("low_adj", l_r[j], l32),
                            ("close_adj", c_r[j], c32),
                        ):
                            if _f32_bits(ov) != _f32_bits(rv):
                                _append_ledger_f32(
                                    lbuf,
                                    source_file=src_rel,
                                    entity_id=tickers[j],
                                    col_idx=j,
                                    row_idx=t,
                                    ts_ns=ts_t,
                                    field=fname,
                                    orig_f32=ov,
                                    rep_f32=rv,
                                    flag_code=flg,
                                )
                                stats["cells_modified"] += 1
                                changed = True
                        if changed:
                            o_r[j] = o32
                            h_r[j] = h32
                            l_r[j] = l32
                            c_r[j] = c32
                            if tm_r[j]:
                                stats["bars_repaired_traded"] += 1
                            else:
                                stats["bars_repaired_untraded"] += 1
                        fc_chunk[lr, j] |= np.uint16(flg)

                c_now = c_r.astype(np.float64)
                o_now = o_r.astype(np.float64)
                pos_now = np.isfinite(c_now) & (c_now > 0.0)
                both_c = tm_r & prev_tr & pos_now & np.isfinite(prev_c) & (prev_c > 0.0)
                if np.any(both_c):
                    bidx = np.flatnonzero(both_c)
                    rr = (c_now[bidx] / prev_c[bidx]) - 1.0
                    prefilter = min(config.split_ret_thresh, config.cliff_abs_ret_thresh)
                    cand = bidx[np.abs(rr) > prefilter]
                    if cand.size:
                        obs_iso = epoch_day_to_iso(int(epochs[t]))
                        for j in cand.tolist():
                            vt = float(vc[lr, j])
                            vr_c: float | None = None
                            dvr_c: float | None = None
                            if math.isfinite(vt) and vt > 0.0:
                                vw = vol_ring[:, j]
                                vw = vw[np.isfinite(vw)]
                                if vw.size >= config.vol_min_obs:
                                    mv = float(np.median(vw))
                                    if mv > 0.0:
                                        vr_c = vt / mv
                                dw = dvol_ring[:, j]
                                dw = dw[np.isfinite(dw)]
                                if dw.size >= config.vol_min_obs:
                                    md = float(np.median(dw))
                                    if md > 0.0:
                                        dvr_c = (float(c_now[j]) * vt) / md
                            cflg, cls_lbl = classify_causal_cliff(
                                float(o_now[j]),
                                float(c_now[j]),
                                float(prev_c[j]),
                                vr_c,
                                dvr_c,
                                config=config,
                            )
                            if cflg:
                                fc_chunk[lr, j] |= np.uint16(cflg)
                            s_ret = (float(c_now[j]) / float(prev_c[j])) - 1.0
                            if abs(s_ret) > config.cliff_abs_ret_thresh:
                                stats["cliffs_gt_50pct"] += 1
                                stats["cliff_classes"][cls_lbl] = (
                                    stats["cliff_classes"].get(cls_lbl, 0) + 1
                                )
                                cbuf["ticker"].append(tickers[j])
                                cbuf["col_idx"].append(j)
                                cbuf["row_idx"].append(t)
                                cbuf["obs_date"].append(obs_iso)
                                cbuf["ts_ns"].append(ts_t)
                                cbuf["close_prev"].append(float(prev_c[j]))
                                cbuf["open_repaired"].append(float(o_r[j]))
                                cbuf["high_repaired"].append(float(h_r[j]))
                                cbuf["low_repaired"].append(float(l_r[j]))
                                cbuf["close_repaired"].append(float(c_r[j]))
                                cbuf["simple_ret"].append(s_ret)
                                cbuf["log_ret"].append(
                                    math.log(float(c_now[j])) - math.log(float(prev_c[j]))
                                )
                                cbuf["vol_adj"].append(vt)
                                cbuf["vol_ratio_causal"].append(
                                    float("nan") if vr_c is None else vr_c
                                )
                                cbuf["dvol_ratio_causal"].append(
                                    float("nan") if dvr_c is None else dvr_c
                                )
                                cbuf["flag_code"].append(int(fc_chunk[lr, j]))
                                cbuf["classification"].append(cls_lbl)

                # Advance strictly causal state
                prev_c[pos_now] = c_now[pos_now]
                prev_tr = tm_r & pos_now
                v_now = vc[lr].astype(np.float64)
                v_ok = tm_r & pos_now & np.isfinite(v_now) & (v_now > 0.0)
                if np.any(v_ok):
                    vi = np.flatnonzero(v_ok)
                    rp = ring_pos[vi] % w_sz
                    vol_ring[rp, vi] = v_now[vi]
                    dvol_ring[rp, vi] = c_now[vi] * v_now[vi]
                    ring_pos[vi] += 1

            out_o[r0:r1] = oc
            out_h[r0:r1] = hc
            out_l[r0:r1] = lc
            out_c[r0:r1] = cc
            out_f[r0:r1] = fc_chunk

            nz_f = fc_chunk[fc_chunk != 0]
            if nz_f.size:
                for m in OHLCVRepairFlag:
                    if m.value != 0 and m.name:
                        flag_hist[m.name] += int(np.sum((nz_f & np.uint16(m.value)) != 0))

        for mm in (out_o, out_h, out_l, out_c, out_f):
            mm.flush()
        del out_o, out_h, out_l, out_c, out_f

        dst_map = {
            "open_adj": dst_us_dir / "open_adj.npy",
            "high_adj": dst_us_dir / "high_adj.npy",
            "low_adj": dst_us_dir / "low_adj.npy",
            "close_adj": dst_us_dir / "close_adj.npy",
            "flags": dst_us_dir / "quality_flags_u16.npy",
        }
        for key, tp in tmp_paths.items():
            with open(tp, "rb") as fh:
                os.fsync(fh.fileno())
            os.chmod(tp, 0o444)
            os.replace(tp, dst_map[key])
    except BaseException:
        for tp in tmp_paths.values():
            tp.unlink(missing_ok=True)
        raise

    # Symlink all 16 clean sibling files inside panels/US
    repaired_names = {"open_adj.npy", "high_adj.npy", "low_adj.npy", "close_adj.npy"}
    for f in sorted(src_us_dir.iterdir()):
        if f.name not in repaired_names:
            atomic_symlink(dst_us_dir / f.name, f, forbidden_roots)

    stats["flag_counts"] = flag_hist
    cliff_table = pa.Table.from_arrays(
        [pa.array(cbuf[fld.name], type=fld.type) for fld in CLIFF_REVIEW_SCHEMA],
        schema=CLIFF_REVIEW_SCHEMA,
    )
    return (ledger_buf_to_table(lbuf), cliff_table, stats)


# ---------------------------------------------------------------------------
# D2 VIX.parquet repair (anti-fabrication clamp on corrupt opening prints!)
# ---------------------------------------------------------------------------


def repair_vix_table(
    table: pa.Table,
    *,
    source_file: str = "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet",
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[pa.Table, np.ndarray, pa.Table, dict[str, int]]:
    """Repair CBOE ``VIX.parquet`` OHLC inversions strictly causally without fabricating wicks."""
    for col_name in ("open", "high", "low", "close"):
        fld = table.schema.field(col_name)
        if not pa.types.is_floating(fld.type):
            raise TypeError(f"VIX.{col_name} must be floating-point Arrow type, got {fld.type}")
        if table[col_name].null_count != 0:
            raise ValueError(
                f"VIX.{col_name} contains {table[col_name].null_count} Arrow null(s); "
                "use IEEE NaN for absent bars to preserve exact reversibility"
            )
    o = table["open"].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    h = table["high"].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    lo = table["low"].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    c = table["close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    ts = _strict_arrow_int64_ns(table, "obs_ts_ns", context="VIX")
    has_val_col = "value" in table.schema.names and pa.types.is_floating(
        table.schema.field("value").type
    )
    val_arr: np.ndarray | None = None
    if has_val_col:
        if table["value"].null_count != 0:
            raise ValueError(
                f"VIX.value contains {table['value'].null_count} Arrow null(s); "
                "refusing null-to-NaN collapse"
            )
        val_arr = table["value"].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
    n = len(o)
    flags = np.zeros(n, dtype=np.uint16)
    lbuf = _empty_ledger_buf()
    counts = {
        "rows": n,
        "bars_repaired": 0,
        "cells_modified": 0,
        "corrupt_open_clamped": 0,
        "envelope_low_extended": 0,
        "envelope_high_extended": 0,
    }
    prev_c: float | None = None
    for i in range(n):
        orig_o, orig_h, orig_l, orig_c = float(o[i]), float(h[i]), float(lo[i]), float(c[i])
        no, nh, nl, nc, flg = repair_ohlc_bar_causal(
            orig_o, orig_h, orig_l, orig_c, prev_c, config=config
        )
        changed = False
        for fname, ov, rv in (
            ("open", orig_o, no),
            ("high", orig_h, nh),
            ("low", orig_l, nl),
            ("close", orig_c, nc),
        ):
            if _f64_bits(ov) != _f64_bits(rv):
                _append_ledger_f64(
                    lbuf,
                    source_file=source_file,
                    entity_id="VIX",
                    col_idx=0,
                    row_idx=i,
                    ts_ns=int(ts[i]),
                    field=fname,
                    orig_f64=ov,
                    rep_f64=rv,
                    flag_code=flg,
                )
                counts["cells_modified"] += 1
                changed = True
        if (
            val_arr is not None
            and _f64_bits(orig_c) != _f64_bits(nc)
            and _f64_bits(float(val_arr[i])) == _f64_bits(orig_c)
        ):
            orig_v = float(val_arr[i])
            _append_ledger_f64(
                lbuf,
                source_file=source_file,
                entity_id="VIX",
                col_idx=0,
                row_idx=i,
                ts_ns=int(ts[i]),
                field="value",
                orig_f64=orig_v,
                rep_f64=nc,
                flag_code=flg,
            )
            val_arr[i] = nc
            counts["cells_modified"] += 1
        if changed:
            o[i], h[i], lo[i], c[i] = no, nh, nl, nc
            counts["bars_repaired"] += 1
            if flg & int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP):
                counts["corrupt_open_clamped"] += 1
            if flg & int(OHLCVRepairFlag.FLAG_ENVELOPE_LOW_EXTEND):
                counts["envelope_low_extended"] += 1
            if flg & int(OHLCVRepairFlag.FLAG_ENVELOPE_HIGH_EXTEND):
                counts["envelope_high_extended"] += 1
        flags[i] = np.uint16(flg)
        if math.isfinite(c[i]) and c[i] > 0.0:
            prev_c = float(c[i])

    cols = []
    for fld in table.schema:
        if fld.name == "open":
            cols.append(pa.array(o, type=fld.type))
        elif fld.name == "high":
            cols.append(pa.array(h, type=fld.type))
        elif fld.name == "low":
            cols.append(pa.array(lo, type=fld.type))
        elif fld.name == "close":
            cols.append(pa.array(c, type=fld.type))
        elif fld.name == "value" and val_arr is not None:
            cols.append(pa.array(val_arr, type=fld.type))
        else:
            cols.append(table[fld.name])
    repaired_table = pa.Table.from_arrays(cols, schema=table.schema)
    return (repaired_table, flags, ledger_buf_to_table(lbuf), counts)


def apply_inverse_vix_ledger(
    repaired_table: pa.Table,
    ledger: pa.Table,
    *,
    source_file: str = "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet",
) -> pa.Table:
    """Restore original ``VIX.parquet`` OHLC (and synced ``value``) columns bit-for-bit."""
    fkeys = ["open", "high", "low", "close"]
    if "value" in repaired_table.schema.names and pa.types.is_floating(
        repaired_table.schema.field("value").type
    ):
        fkeys.append("value")
    arrs = {
        k: repaired_table[k].to_numpy(zero_copy_only=False).astype(np.float64, copy=True)
        for k in fkeys
    }
    rest = apply_inverse_ledger_fp64_1d(arrs, ledger, source_file=source_file)
    cols = [
        pa.array(rest[fld.name], type=fld.type) if fld.name in rest else repaired_table[fld.name]
        for fld in repaired_table.schema
    ]
    return pa.Table.from_arrays(cols, schema=repaired_table.schema)


# ---------------------------------------------------------------------------
# D2 legacy finra_cnms_shortvol_sample.parquet repair & Mode A/B PIT split
# ---------------------------------------------------------------------------


def repair_finra_sample_table(
    table: pa.Table,
    *,
    source_file: str = (
        "v15_clean_data_layer/modeA_pre2024/equity_finra_regsho/finra_cnms_shortvol_sample.parquet"
    ),
) -> tuple[pa.Table, pa.Table, pa.Table, dict[str, int]]:
    """Repair literal ``"NA"`` null symbols & shift ``T+1`` XNYS open clock (splitting Mode B)."""
    if table["obs_date"].null_count != 0:
        raise ValueError(f"FINRA.obs_date contains {table['obs_date'].null_count} null(s)")
    if table["avail_date"].null_count != 0:
        raise ValueError(f"FINRA.avail_date contains {table['avail_date'].null_count} null(s)")
    obs_dates = table["obs_date"].to_pylist()
    avail_dates = table["avail_date"].to_pylist()
    obs_ts = _strict_arrow_int64_ns(table, "obs_ts_ns", context="FINRA")
    avail_ts = _strict_arrow_int64_ns(table, "avail_ts_ns", context="FINRA")
    syms = table["symbol"].to_pylist()

    new_syms: list[str] = []
    new_ad: list[str] = []
    new_ats = np.empty_like(avail_ts)
    lbuf = _empty_ledger_buf()
    null_fixed = 0
    clock_shifted = 0
    date_rule_orig: dict[str, tuple[str, int]] = {}
    # Rows whose original (avail_date, avail_ts_ns) differs from date_rule_orig[od]
    avail_overrides_orig: list[tuple[int, int, str, int, str, int]] = []
    # Also remember earlier mapped rows that matched target before a later row created a rule
    mapped_rows_by_date: dict[str, list[tuple[int, int, str, int]]] = {}

    null_rows_orig: list[tuple[int, int]] = []
    for i in range(table.num_rows):
        od = str(obs_dates[i])
        s = syms[i]
        if s is None:
            new_syms.append("NA")
            null_fixed += 1
            null_rows_orig.append((i, int(obs_ts[i])))
        else:
            new_syms.append(str(s))

        if od in FINRA_SAMPLE_TPLUS1_MAP:
            tgt_date, tgt_ns = FINRA_SAMPLE_TPLUS1_MAP[od]
            orig_d, orig_ns = str(avail_dates[i]), int(avail_ts[i])
            if orig_d != tgt_date or orig_ns != tgt_ns:
                clock_shifted += 1
                if od not in date_rule_orig:
                    date_rule_orig[od] = (orig_d, orig_ns)
                    _append_ledger_str(
                        lbuf,
                        source_file=source_file,
                        entity_id=f"obs_date={od}",
                        row_idx=-1,
                        ts_ns=int(obs_ts[i]),
                        field="avail_date_and_ts_ns_rule",
                        value_dtype="date_clock_rule",
                        orig_str=f"{orig_d}|{orig_ns}",
                        rep_str=f"{tgt_date}|{tgt_ns}",
                        flag_code=0,
                    )
                    # Backfill overrides for any earlier row on od that already matched target
                    for pi, pts, pod, pons in mapped_rows_by_date.get(od, ()):
                        if (pod, pons) != (orig_d, orig_ns):
                            avail_overrides_orig.append((pi, pts, pod, pons, tgt_date, tgt_ns))
                elif (orig_d, orig_ns) != date_rule_orig[od]:
                    avail_overrides_orig.append(
                        (i, int(obs_ts[i]), orig_d, orig_ns, tgt_date, tgt_ns)
                    )
            else:
                if od in date_rule_orig and (orig_d, orig_ns) != date_rule_orig[od]:
                    avail_overrides_orig.append(
                        (i, int(obs_ts[i]), orig_d, orig_ns, tgt_date, tgt_ns)
                    )
                else:
                    mapped_rows_by_date.setdefault(od, []).append(
                        (i, int(obs_ts[i]), orig_d, orig_ns)
                    )
            new_ad.append(tgt_date)
            new_ats[i] = tgt_ns
        else:
            new_ad.append(str(avail_dates[i]))
            new_ats[i] = int(avail_ts[i])

    # Map original row indices into concat([tbl_a, tbl_b]) order for exact inverse
    is_a_arr = new_ats < SEAL_CUTOFF_TS_NS
    order_arr = np.concatenate([np.flatnonzero(is_a_arr), np.flatnonzero(~is_a_arr)])
    comb_pos = np.empty(table.num_rows, dtype=np.int64)
    if table.num_rows > 0:
        comb_pos[order_arr] = np.arange(table.num_rows, dtype=np.int64)
    for orig_i, orig_ts in null_rows_orig:
        _append_ledger_str(
            lbuf,
            source_file=source_file,
            entity_id=f"row_{orig_i}",
            row_idx=int(comb_pos[orig_i]),
            ts_ns=orig_ts,
            field="symbol",
            value_dtype="large_string",
            orig_str=None,
            rep_str="NA",
            flag_code=int(OHLCVRepairFlag.FLAG_PARTIAL_NAN_REPAIRED),
        )
    for orig_i, orig_ts, orig_d, orig_ns, tgt_date, tgt_ns in avail_overrides_orig:
        _append_ledger_str(
            lbuf,
            source_file=source_file,
            entity_id=f"row_{orig_i}",
            row_idx=int(comb_pos[orig_i]),
            ts_ns=orig_ts,
            field="avail_date_and_ts_ns_row",
            value_dtype="date_clock_row_override",
            orig_str=f"{orig_d}|{orig_ns}",
            rep_str=f"{tgt_date}|{tgt_ns}",
            flag_code=0,
        )
    if table.num_rows > 0 and not np.array_equal(order_arr, np.arange(table.num_rows)):
        _append_ledger_str(
            lbuf,
            source_file=source_file,
            entity_id="row_order_permutation",
            row_idx=-1,
            ts_ns=0,
            field="row_order_permutation",
            value_dtype="int64_csv",
            orig_str=",".join(str(int(x)) for x in order_arr),
            rep_str="modeA_then_modeB",
            flag_code=0,
        )

    cols = []
    for fld in table.schema:
        if fld.name == "symbol":
            cols.append(pa.array(new_syms, type=fld.type))
        elif fld.name == "avail_date":
            cols.append(pa.array(new_ad, type=fld.type))
        elif fld.name == "avail_ts_ns":
            cols.append(pa.array(new_ats, type=fld.type))
        else:
            cols.append(table[fld.name])
    full_rep = pa.Table.from_arrays(cols, schema=table.schema)

    mode_a_mask = pa.array(is_a_arr, type=pa.bool_())
    mode_b_mask = pa.array(~is_a_arr, type=pa.bool_())
    tbl_a = full_rep.filter(mode_a_mask)
    tbl_b = full_rep.filter(mode_b_mask)
    stats = {
        "orig_rows": table.num_rows,
        "mode_a_rows": tbl_a.num_rows,
        "mode_b_rows": tbl_b.num_rows,
        "null_na_symbols_repaired": null_fixed,
        "rows_avail_clock_shifted_tplus1": clock_shifted,
    }
    return (tbl_a, tbl_b, ledger_buf_to_table(lbuf), stats)


def apply_inverse_finra_ledger(
    tbl_a: pa.Table,
    tbl_b: pa.Table,
    ledger: pa.Table,
    *,
    source_file: str = (
        "v15_clean_data_layer/modeA_pre2024/equity_finra_regsho/finra_cnms_shortvol_sample.parquet"
    ),
) -> pa.Table:
    """Reconstruct exact original FINRA legacy sample table from Mode A + B + ledger."""
    combined = pa.concat_tables([tbl_a, tbl_b])
    syms: list[str | None] = combined["symbol"].to_pylist()
    obs_dates = combined["obs_date"].to_pylist()
    avail_dates = combined["avail_date"].to_pylist()
    avail_ts = _strict_arrow_int64_ns(combined, "avail_ts_ns", context="FINRA.inverse")

    date_rule_inv: dict[str, tuple[str, int]] = {}
    row_avail_override: dict[int, tuple[str, int]] = {}
    row_perm: np.ndarray | None = None
    sf_col = ledger["source_file"].to_pylist()
    fld_col = ledger["field"].to_pylist()
    ent_col = ledger["entity_id"].to_pylist()
    row_col = ledger["row_idx"].to_numpy(zero_copy_only=False)
    ostr_col = ledger["orig_str"].to_pylist()
    for i in range(ledger.num_rows):
        if sf_col[i] != source_file:
            continue
        if fld_col[i] == "symbol":
            syms[int(row_col[i])] = ostr_col[i]
        elif fld_col[i] == "avail_date_and_ts_ns_rule":
            od = str(ent_col[i]).removeprefix("obs_date=")
            orig_d, orig_ns = str(ostr_col[i]).split("|")
            date_rule_inv[od] = (orig_d, int(orig_ns))
        elif fld_col[i] == "avail_date_and_ts_ns_row":
            orig_d, orig_ns = str(ostr_col[i]).split("|")
            row_avail_override[int(row_col[i])] = (orig_d, int(orig_ns))
        elif fld_col[i] == "row_order_permutation" and ostr_col[i]:
            row_perm = np.asarray([int(x) for x in str(ostr_col[i]).split(",")], dtype=np.int64)

    for i, od in enumerate(obs_dates):
        if od in date_rule_inv:
            avail_dates[i], avail_ts[i] = date_rule_inv[od]
    for ridx, (orig_d, orig_ns) in row_avail_override.items():
        avail_dates[ridx], avail_ts[ridx] = orig_d, orig_ns

    cols = []
    for fld in combined.schema:
        if fld.name == "symbol":
            cols.append(pa.array(syms, type=fld.type))
        elif fld.name == "avail_date":
            cols.append(pa.array(avail_dates, type=fld.type))
        elif fld.name == "avail_ts_ns":
            cols.append(pa.array(avail_ts, type=fld.type))
        else:
            cols.append(combined[fld.name])
    restored = pa.Table.from_arrays(cols, schema=combined.schema)
    if row_perm is not None:
        if row_perm.size != restored.num_rows:
            raise ValueError("row_order_permutation length mismatch during inverse FINRA replay")
        restored = restored.take(pa.array(np.argsort(row_perm), type=pa.int64()))
    return restored


# ---------------------------------------------------------------------------
# CARBON-XSEAM-P1-4: Strictly-causal Moody's BAA - AAA credit spread overlay
# ---------------------------------------------------------------------------


def build_moodys_baa_aaa_spread_table(
    dbaa_table: pa.Table | None,
    daaa_table: pa.Table | None,
    *,
    data_mode: DataMode,
) -> pa.Table:
    """Compute exact ``DBAA - DAAA`` credit spread in IEEE FP64 (+ FP32 mirror) with causal PIT.

    Enforces ``avail_ts_ns = max(avail_DBAA, avail_DAAA)`` so neither leg can leak ahead of its
    actual publication date, rejects ``NaN``/``±Inf``, and validates strict Mode A
    (``< 2024-01-01Z``) vs Mode B (``>= 2024-01-01Z``) seal isolation!
    """
    if (
        dbaa_table is None
        or daaa_table is None
        or dbaa_table.num_rows == 0
        or daaa_table.num_rows == 0
    ):
        return pa.Table.from_arrays(
            [pa.array([], type=fld.type) for fld in MOODYS_SPREAD_SCHEMA],
            schema=MOODYS_SPREAD_SCHEMA,
        )

    aaa_map: dict[str, tuple[int, str, int, float]] = {}
    a_od = daaa_table["obs_date"].to_pylist()
    a_ots = _strict_arrow_int64_ns(daaa_table, "obs_ts_ns", context="DAAA")
    a_ad = daaa_table["avail_date"].to_pylist()
    a_ats = _strict_arrow_int64_ns(daaa_table, "avail_ts_ns", context="DAAA")
    a_val = daaa_table["value"].to_numpy(zero_copy_only=False).astype(np.float64)
    a_valid = daaa_table["value"].is_valid().to_numpy(zero_copy_only=False)
    for i in range(daaa_table.num_rows):
        if a_valid[i] and math.isfinite(float(a_val[i])):
            od_s = str(a_od[i])
            if od_s in aaa_map:
                raise ValueError(f"Duplicate DAAA obs_date {od_s!r}")
            aaa_map[od_s] = (int(a_ots[i]), str(a_ad[i]), int(a_ats[i]), float(a_val[i]))

    rows: list[tuple[str, str, int, int, float, float, float]] = []
    seen_b: set[str] = set()
    b_od = dbaa_table["obs_date"].to_pylist()
    b_ots = _strict_arrow_int64_ns(dbaa_table, "obs_ts_ns", context="DBAA")
    b_ad = dbaa_table["avail_date"].to_pylist()
    b_ats = _strict_arrow_int64_ns(dbaa_table, "avail_ts_ns", context="DBAA")
    b_val = dbaa_table["value"].to_numpy(zero_copy_only=False).astype(np.float64)
    b_valid = dbaa_table["value"].is_valid().to_numpy(zero_copy_only=False)

    for i in range(dbaa_table.num_rows):
        if not (b_valid[i] and math.isfinite(float(b_val[i]))):
            continue
        od_s = str(b_od[i])
        if od_s in seen_b:
            raise ValueError(f"Duplicate DBAA obs_date {od_s!r}")
        seen_b.add(od_s)
        aaa = aaa_map.get(od_s)
        if aaa is None:
            continue
        a_ots_i, a_ad_i, a_ats_i, a_v_i = aaa
        b_ots_i, b_ad_i, b_ats_i, b_v_i = (
            int(b_ots[i]),
            str(b_ad[i]),
            int(b_ats[i]),
            float(b_val[i]),
        )
        obs_t = max(b_ots_i, a_ots_i)
        avail_t = max(b_ats_i, a_ats_i)
        avail_d = b_ad_i if b_ats_i >= a_ats_i else a_ad_i
        if avail_t < obs_t:
            raise ValueError(f"PIT violation on {od_s}: avail_ts_ns {avail_t} < obs_ts_ns {obs_t}")
        # Strict firewall partition
        if data_mode == DataMode.MODE_A_PRE2024 and avail_t >= SEAL_CUTOFF_TS_NS:
            continue
        if data_mode == DataMode.MODE_B_LIVE_T0 and avail_t < SEAL_CUTOFF_TS_NS:
            continue
        spread = b_v_i - a_v_i
        rows.append((od_s, avail_d, obs_t, avail_t, b_v_i, a_v_i, spread))

    rows.sort(key=lambda r: r[2])
    n = len(rows)
    obs_arr = np.asarray([r[2] for r in rows], dtype=np.int64)
    avail_arr = np.asarray([r[3] for r in rows], dtype=np.int64)
    if n > 0:
        validate_pit_timestamps_ns(
            obs_arr,
            name="moodys_baa_aaa.obs_ts_ns",
            data_mode=data_mode,
            require_monotonic=True,
            allow_pre_1926=False,
        )
        validate_pit_timestamps_ns(
            avail_arr,
            name="moodys_baa_aaa.avail_ts_ns",
            data_mode=data_mode,
            require_monotonic=True,
            allow_pre_1926=False,
        )
        if data_mode == DataMode.MODE_B_LIVE_T0 and bool(np.any(avail_arr < SEAL_CUTOFF_TS_NS)):
            raise ValueError("Mode B moodys_baa_aaa_spread_pct contains pre-2024 avail_ts_ns")

    val_f64 = np.asarray([r[6] for r in rows], dtype=np.float64)
    val_f32 = val_f64.astype(np.float32)
    return pa.Table.from_arrays(
        [
            pa.array(["MOODYS_BAA_AAA_SPREAD_PCT"] * n, type=pa.large_string()),
            pa.array([r[0] for r in rows], type=pa.large_string()),
            pa.array([r[1] for r in rows], type=pa.large_string()),
            pa.array(obs_arr, type=pa.int64()),
            pa.array(avail_arr, type=pa.int64()),
            pa.array([r[4] for r in rows], type=pa.float64()),
            pa.array([r[5] for r in rows], type=pa.float64()),
            pa.array(val_f64, type=pa.float64()),
            pa.array(val_f32, type=pa.float32()),
            pa.array(["DATE_ONLY_SHIFTED_T_PLUS_1"] * n, type=pa.large_string()),
            pa.array(["DERIVED_EXACT_FP64_DBAA_MINUS_DAAA_PIT"] * n, type=pa.large_string()),
            pa.array([True] * n, type=pa.bool_()),
            pa.array([AVAIL_FRESH] * n, type=pa.int8()),
        ],
        schema=MOODYS_SPREAD_SCHEMA,
    )


# ---------------------------------------------------------------------------
# Large-store read-only schema audit (NEVER clones 87 GB store/blocks!)
# ---------------------------------------------------------------------------


def audit_large_stores_readonly(v14_dir: Path) -> dict[str, Any]:
    """Inspect ``store/{US,CN}`` and ``blocks/{US,CN}`` strictly read-only without cloning."""
    summary: dict[str, Any] = {
        "cloned": False,
        "policy": "READ_ONLY_AUDIT_ONLY_STREAM_SANITIZE_ON_READ",
        "streaming_sanitizer_binding": (
            "mars_titan.v15.tier_b.all_sources_signal_purifier.CausalOHLCVSanitizer"
        ),
        "directories": {},
    }
    for sub in ("store/US", "store/CN", "blocks/US", "blocks/CN"):
        root = v14_dir / sub
        if not root.exists():
            continue
        n_files = 0
        total_bytes = 0
        n_chunks = 0
        sample_schema: dict[str, Any] = {}
        for dp, dns, fns in os.walk(root):
            dns.sort()
            if Path(dp).name.startswith("chunk_"):
                n_chunks += 1
            for fn in sorted(fns):
                p = Path(dp) / fn
                n_files += 1
                sz = p.stat().st_size
                total_bytes += sz
                if fn.endswith(".npy") and fn not in sample_schema and "modern" in dp:
                    a = np.load(p, mmap_mode="r")
                    sample_schema[fn] = {"shape": list(a.shape), "dtype": str(a.dtype)}
        summary["directories"][sub] = {
            "n_files": n_files,
            "n_chunks": n_chunks,
            "total_bytes": total_bytes,
            "total_gib": round(total_bytes / (1024**3), 3),
            "sample_modern_schema": sample_schema,
        }

    # Spot-check witness propagation of EPR-C 2012-12-28 (col=7284, price_raw=1.9081)
    sm = v14_dir / "store/US/modern"
    witnesses: dict[str, Any] = {}
    if sm.exists():
        checks = {
            "WMLP_2010-08-05": ((date(2010, 8, 5) - EPOCH_1970).days, 14947),
            "EMX_2012-02-24": ((date(2012, 2, 24) - EPOCH_1970).days, 7223),
            "EPR-C_2012-12-28": ((date(2012, 12, 28) - EPOCH_1970).days, 7284),
        }
        for cd in sorted(sm.glob("chunk_*")):
            di = np.load(cd / "day_int.npy")
            lo_d, hi_d = int(di[0]), int(di[-1])
            for lbl, (td, aid) in checks.items():
                if lo_d <= td <= hi_d:
                    aids = np.load(cd / "asset_ids.npy", mmap_mode="r").ravel()
                    hits = np.flatnonzero(aids == aid)
                    if hits.size:
                        pr = np.load(cd / "price_raw.npy", mmap_mode="r").ravel()[hits]
                        px = np.load(cd / "prices.npy", mmap_mode="r")[hits]
                        witnesses[lbl] = {
                            "chunk": cd.name,
                            "asset_id": aid,
                            "n_rows_in_chunk": int(hits.size),
                            "price_raw_min": float(np.min(pr)),
                            "price_raw_max": float(np.max(pr)),
                            "prices_nan": int(np.sum(np.isnan(px))),
                            "prices_inf": int(np.sum(np.isinf(px))),
                            "prices_max_abs": float(np.max(np.abs(px))),
                        }
    summary["witness_propagation"] = witnesses
    return summary


# ---------------------------------------------------------------------------
# Post-materialization independent verification & SHA-256 manifest checker
# ---------------------------------------------------------------------------


def verify_panel_post_invariants(panel_dir: Path, row_chunk: int = 256) -> dict[str, Any]:
    """Full chunked re-scan verifying zero OHLC/NaN/Inf/nonpos/neg-vol violations."""
    Om = np.load(panel_dir / "open_adj.npy", mmap_mode="r")
    Hm = np.load(panel_dir / "high_adj.npy", mmap_mode="r")
    Lm = np.load(panel_dir / "low_adj.npy", mmap_mode="r")
    Cm = np.load(panel_dir / "close_adj.npy", mmap_mode="r")
    VAm = np.load(panel_dir / "vol_adj.npy", mmap_mode="r")
    TMm = np.load(panel_dir / "traded_mask.npy", mmap_mode="r")
    n_t = Om.shape[0]
    res = {
        "h_lt_l": 0,
        "l_gt_min_oc": 0,
        "h_lt_max_oc": 0,
        "nonpos_price": 0,
        "neg_vol": 0,
        "ieee_inf": 0,
        "traded_nan_ohlc": 0,
        "partial_nan_ohlc": 0,
        "fin_all_cells": 0,
        "traded_cells": 0,
    }
    for r0 in range(0, n_t, row_chunk):
        r1 = min(n_t, r0 + row_chunk)
        o = np.asarray(Om[r0:r1], dtype=np.float64)
        h = np.asarray(Hm[r0:r1], dtype=np.float64)
        lo = np.asarray(Lm[r0:r1], dtype=np.float64)
        c = np.asarray(Cm[r0:r1], dtype=np.float64)
        v = np.asarray(VAm[r0:r1], dtype=np.float64)
        tm = np.asarray(TMm[r0:r1], dtype=np.bool_)
        res["ieee_inf"] += int(
            np.sum(np.isinf(o) | np.isinf(h) | np.isinf(lo) | np.isinf(c) | np.isinf(v))
        )
        fo, fh, fl, fc = np.isfinite(o), np.isfinite(h), np.isfinite(lo), np.isfinite(c)
        fin_all = fo & fh & fl & fc
        fin_any = fo | fh | fl | fc
        res["fin_all_cells"] += int(np.sum(fin_all))
        res["traded_cells"] += int(np.sum(tm))
        res["traded_nan_ohlc"] += int(np.sum(tm & (~fin_all)))
        res["partial_nan_ohlc"] += int(np.sum(fin_any & (~fin_all)))
        res["h_lt_l"] += int(np.sum(fin_all & (h < lo)))
        res["l_gt_min_oc"] += int(np.sum(fin_all & (lo > np.minimum(o, c))))
        res["h_lt_max_oc"] += int(np.sum(fin_all & (h < np.maximum(o, c))))
        res["nonpos_price"] += int(
            np.sum(fin_all & ((o <= 0.0) | (h <= 0.0) | (lo <= 0.0) | (c <= 0.0)))
        )
        res["neg_vol"] += int(np.sum(np.isfinite(v) & (v < 0.0)))
    return res


def verify_us_panel_reversibility_sha256(
    src_us_dir: Path,
    dst_us_dir: Path,
    ledger: pa.Table,
    *,
    source_file: str = "dataset_v14_complete/panels/US",
    row_chunk: int = 256,
) -> dict[str, bool]:
    """Prove bit-exact reversibility by streaming inverse ledger and matching source SHA-256!"""
    # Group edits by field -> row -> list of (col_idx, orig_bits_u32)
    by_field: dict[str, dict[int, list[tuple[int, int]]]] = {
        fn: {} for fn in ("open_adj", "high_adj", "low_adj", "close_adj")
    }
    sf_col = ledger["source_file"].to_pylist()
    fld_col = ledger["field"].to_pylist()
    row_col = ledger["row_idx"].to_numpy(zero_copy_only=False)
    col_col = ledger["col_idx"].to_numpy(zero_copy_only=False)
    ob_col = ledger["orig_bits_u64"].to_numpy(zero_copy_only=False)
    for i in range(ledger.num_rows):
        if sf_col[i] != source_file:
            continue
        fn = fld_col[i]
        if fn in by_field:
            by_field[fn].setdefault(int(row_col[i]), []).append((int(col_col[i]), int(ob_col[i])))

    matches: dict[str, bool] = {}
    for fn in ("open_adj", "high_adj", "low_adj", "close_adj"):
        src_mm = np.load(src_us_dir / f"{fn}.npy", mmap_mode="r")
        rep_mm = np.load(dst_us_dir / f"{fn}.npy", mmap_mode="r")
        if not (src_mm.shape == rep_mm.shape and src_mm.dtype == rep_mm.dtype == np.float32):
            raise ValueError(
                f"Shape/dtype mismatch for {fn}.npy: src={src_mm.shape}/{src_mm.dtype} "
                f"rep={rep_mm.shape}/{rep_mm.dtype}"
            )
        edits = by_field[fn]
        h_src = hashlib.sha256()
        h_inv = hashlib.sha256()
        for r0 in range(0, src_mm.shape[0], row_chunk):
            r1 = min(src_mm.shape[0], r0 + row_chunk)
            sb = np.asarray(src_mm[r0:r1], dtype=np.float32).view(np.uint32)
            rb = np.array(rep_mm[r0:r1], dtype=np.float32, copy=True).view(np.uint32)
            for t in range(r0, r1):
                row_edits = edits.get(t)
                if row_edits:
                    lr = t - r0
                    for j, ob in row_edits:
                        rb[lr, j] = np.uint32(ob)
            h_src.update(sb.tobytes())
            h_inv.update(rb.tobytes())
        matches[f"{fn}.npy"] = h_src.hexdigest() == h_inv.hexdigest()
    return matches


def verify_sealed_manifest(
    sealed_root: Path,
    manifest_path: Path,
    *,
    expected_mode: DataMode,
) -> dict[str, Any]:
    """Verify every SHA-256 and strict ``int64`` PIT boundary in a sealed manifest.

    Checks ALL ``.parquet`` entries (including ``symlink_clean`` and ``sidecar``) using exact
    Arrow ``int64`` arrays via ``drop_null()`` (zero ``float64`` ``±128 ns`` truncation!),
    rejecting non-``int64`` types (e.g. ``bool``, ``uint64``, ``duration``) and all-null /
    all-``INT64_MIN`` non-empty timestamp columns.
    """
    data = json.loads(
        manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
    )
    entries: list[dict[str, Any]] = data["entries"]
    checked = 0
    parquets_checked = 0
    mismatches: list[str] = []
    missing: list[str] = []
    mode_leaks: list[str] = []
    mode_leak_details: list[str] = []
    for ent in entries:
        rel = ent["rel_path"]
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"Unsafe manifest rel_path: {rel!r}")
        p = sealed_root / rel_p
        if not p.exists():
            missing.append(rel)
            continue
        actual_sha = sha256_file(p)
        if actual_sha != ent["sha256"]:
            mismatches.append(f"{rel}: expected {ent['sha256'][:12]} != got {actual_sha[:12]}")
        checked += 1
        # Verify Mode A / Mode B seal boundary across ALL Parquet entries (incl. symlink_clean!)
        if p.suffix == ".parquet":
            pf = pq.ParquetFile(p)
            parquets_checked += 1
            if pf.metadata.num_rows == 0:
                continue
            names = pf.schema_arrow.names
            has_avail = "avail_ts_ns" in names
            has_obs = "obs_ts_ns" in names
            cols_to_check: list[tuple[str, bool]] = []
            if expected_mode == DataMode.MODE_A_PRE2024:
                if has_avail:
                    cols_to_check.append(("avail_ts_ns", True))
                if has_obs:
                    cols_to_check.append(("obs_ts_ns", True))
            else:
                if has_avail:
                    cols_to_check.append(("avail_ts_ns", True))
                if has_obs:
                    # Mode B rows observed late-2023 (e.g. 2023-12-29) released 2024-01-02 are valid
                    # when avail_ts_ns >= cutoff; still enforce strict int64 & non-all-null obs_ts.
                    cols_to_check.append(("obs_ts_ns", not has_avail))

            file_failed = False
            for tc, enforce_cutoff in cols_to_check:
                fld = pf.schema_arrow.field(tc)
                if not pa.types.is_int64(fld.type):
                    mode_leak_details.append(f"{rel}:{tc}:non_int64({fld.type})")
                    file_failed = True
                    continue
                col = pq.read_table(p, columns=[tc])[tc]
                nn_col = col.drop_null()
                if len(nn_col) == 0:
                    mode_leak_details.append(f"{rel}:{tc}:all_null")
                    file_failed = True
                    continue
                tv = nn_col.to_numpy(zero_copy_only=False)
                if tv.dtype != np.dtype(np.int64):
                    mode_leak_details.append(f"{rel}:{tc}:unexpected_dtype({tv.dtype})")
                    file_failed = True
                    continue
                tv = tv[tv != INT64_MIN]
                if tv.size == 0:
                    mode_leak_details.append(f"{rel}:{tc}:all_int64_min")
                    file_failed = True
                    continue
                if enforce_cutoff:
                    if expected_mode == DataMode.MODE_A_PRE2024 and bool(
                        np.any(tv >= SEAL_CUTOFF_TS_NS)
                    ):
                        mode_leak_details.append(f"{rel}:{tc}:mode_a_max={int(tv.max())}>=cutoff")
                        file_failed = True
                    elif expected_mode == DataMode.MODE_B_LIVE_T0 and bool(
                        np.any(tv < SEAL_CUTOFF_TS_NS)
                    ):
                        mode_leak_details.append(f"{rel}:{tc}:mode_b_min={int(tv.min())}<cutoff")
                        file_failed = True
            if file_failed:
                mode_leaks.append(rel)
    return {
        "manifest": str(manifest_path),
        "expected_mode": expected_mode.name,
        "entries_total": len(entries),
        "entries_checked": checked,
        "parquets_checked": parquets_checked,
        "missing": missing,
        "mismatches": mismatches,
        "mode_leaks": mode_leaks,
        "mode_leak_details": mode_leak_details,
        "ok": (not missing and not mismatches and not mode_leaks and checked == len(entries)),
    }


def compute_real_disk_bytes(root: Path) -> int:
    """Count physical bytes owned inside ``root`` (excluding symlink targets outside ``root``)."""
    total = 0
    for dp, _dns, fns in os.walk(root, followlinks=False):
        for fn in fns:
            p = Path(dp) / fn
            st = p.lstat()
            if stat.S_ISREG(st.st_mode):
                total += st.st_size
    return total


# ---------------------------------------------------------------------------
# End-to-end orchestration
# ---------------------------------------------------------------------------


def _record_manifest_entry(
    sealed_root: Path,
    dst: Path,
    *,
    kind: str,
    tags: list[str],
    source_path: Path | None = None,
    source_sha256: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    real_p = dst.resolve(strict=True)
    return {
        "rel_path": str(dst.relative_to(sealed_root)),
        "kind": kind,  # "repaired" | "derived" | "symlink_clean" | "sidecar"
        "is_symlink": dst.is_symlink(),
        "size_bytes": real_p.stat().st_size,
        "sha256": sha256_file(dst),
        "source_path": str(source_path.resolve(strict=True)) if source_path is not None else None,
        "source_sha256": source_sha256,
        "tags": sorted(set(tags)),
        "notes": notes,
    }


def _tags_for_parquet(name: str, *, is_b9: bool = False) -> list[str]:
    tags: list[str] = []
    if name in LOW_COVERAGE_MODE_A_FILES:
        tags.append("LOW_COVERAGE_MODE_A")
    if name in NON_STRICT_PIT_QUARANTINE_FILES:
        tags.append("NON_STRICT_PIT_QUARANTINE")
    if is_b9 and name == "finra_cnms_symbol_daily.parquet":
        tags.append("PRIMARY_CANONICAL_FINRA")
    if (not is_b9) and name == "finra_cnms_shortvol_sample.parquet":
        tags.append("LEGACY_SAMPLE_USE_B9_PRIMARY")
    return tags


def materialize_all(
    *,
    v14_dir: Path = DEFAULT_V14_DIR,
    clean_dir: Path = DEFAULT_CLEAN_DIR,
    hd_dir: Path = DEFAULT_HD_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> dict[str, Any]:
    """Execute complete non-destructive purification, verification, and SHA-256 sealing."""
    t_start = time.perf_counter()
    forbidden = (v14_dir, clean_dir, hd_dir)
    assert_safe_output_path(output_dir, forbidden)

    # Pre-flight free disk space check
    output_dir.mkdir(parents=True, exist_ok=True)
    free_before = shutil.disk_usage(output_dir).free
    if free_before < MIN_FREE_DISK_BYTES + 2 * 1024**3:
        raise OSError(
            f"Insufficient free space on {output_dir}: {free_before / 1024**3:.2f} GiB free"
        )

    # 1. Record BEFORE source SHA-256 for every file to be repaired or derived from
    src_us = v14_dir / "panels" / "US"
    src_vix = clean_dir / "modeA_pre2024/macro_cboe/VIX.parquet"
    src_finra = clean_dir / "modeA_pre2024/equity_finra_regsho/finra_cnms_shortvol_sample.parquet"
    src_dbaa = clean_dir / "modeA_pre2024/macro_fred/DBAA.parquet"
    src_daaa = clean_dir / "modeA_pre2024/macro_fred/DAAA.parquet"
    watched_sources = [
        src_us / "open_adj.npy",
        src_us / "high_adj.npy",
        src_us / "low_adj.npy",
        src_us / "close_adj.npy",
        src_us / "vol_adj.npy",
        src_us / "traded_mask.npy",
        src_us / "price_raw.npy",
        src_vix,
        src_finra,
        src_dbaa,
        src_daaa,
    ]
    print("[1/7] Recording BEFORE source SHA-256 checksums...", flush=True)
    src_sha_before = {str(p.resolve(strict=True)): sha256_file(p) for p in watched_sources}

    entries_mode_a: list[dict[str, Any]] = []
    entries_mode_b: list[dict[str, Any]] = []
    all_ledgers: list[pa.Table] = []

    # 2. Repair dataset_v14_complete/panels/US (streaming < 450 MB RSS, atomic .tmp -> os.replace)
    print("[2/7] Streaming causal repair of panels/US (6,037 x 15,300)...", flush=True)
    t_us = time.perf_counter()
    dst_us = output_dir / "dataset_v14_complete/panels/US"
    us_ledger, us_cliffs, us_stats = materialize_us_panel_streaming(
        src_us, dst_us, forbidden, config=config
    )
    all_ledgers.append(us_ledger)
    print(
        f"  panels/US repaired in {time.perf_counter() - t_us:.1f}s: "
        f"traded_bars={us_stats['bars_repaired_traded']:,} "
        f"untraded_bars={us_stats['bars_repaired_untraded']:,} "
        f"cells={us_stats['cells_modified']:,} cliffs>50%={us_stats['cliffs_gt_50pct']:,}",
        flush=True,
    )
    for fn in sorted(dst_us.iterdir()):
        if fn.name in {"open_adj.npy", "high_adj.npy", "low_adj.npy", "close_adj.npy"}:
            sp = src_us / fn.name
            entries_mode_a.append(
                _record_manifest_entry(
                    output_dir,
                    fn,
                    kind="repaired",
                    tags=["MODE_A_SEALED", "V14_PANEL_US"],
                    source_path=sp,
                    source_sha256=src_sha_before[str(sp.resolve(strict=True))],
                    notes="Strictly-causal anti-fabrication OHLC repair (reversible via ledger)",
                )
            )
        elif fn.name == "quality_flags_u16.npy":
            entries_mode_a.append(
                _record_manifest_entry(
                    output_dir,
                    fn,
                    kind="sidecar",
                    tags=["MODE_A_SEALED", "QUALITY_BITMASK_U16"],
                    notes="Aligned uint16 OHLCVRepairFlag bitmask [6037, 15300]",
                )
            )
        else:
            sp = src_us / fn.name
            entries_mode_a.append(
                _record_manifest_entry(
                    output_dir,
                    fn,
                    kind="symlink_clean",
                    tags=["MODE_A_SEALED", "V14_PANEL_US", "CLEAN_UNMODIFIED"],
                    source_path=sp,
                )
            )

    # Symlink 100%-clean compact V14 trees (CN panel, century, grid, CRYPTO store/blocks)
    for rel_sub, tag in (
        ("panels/CN", "V14_PANEL_CN"),
        ("century", "V14_CENTURY"),
        ("grid", "V14_GRID"),
        ("store/CRYPTO", "V14_STORE_CRYPTO"),
        ("blocks/CRYPTO", "V14_BLOCKS_CRYPTO"),
    ):
        src_sub = v14_dir / rel_sub
        if not src_sub.exists():
            continue
        dst_sub = output_dir / "dataset_v14_complete" / rel_sub
        atomic_symlink(dst_sub, src_sub, forbidden)
        for dp, dns, fns in os.walk(src_sub):
            dns.sort()
            for fn in sorted(fns):
                sp = Path(dp) / fn
                rp = dst_sub / sp.relative_to(src_sub)
                entries_mode_a.append(
                    _record_manifest_entry(
                        output_dir,
                        rp,
                        kind="symlink_clean",
                        tags=["MODE_A_SEALED", tag, "CLEAN_UNMODIFIED"],
                        source_path=sp,
                    )
                )

    # 3. Repair D2 clean layer: VIX, FINRA legacy sample, and Moody's credit spread overlay
    print(
        "[3/7] Repairing D2 VIX, FINRA legacy sample & building Moody's BAA-AAA spread...",
        flush=True,
    )
    vix_raw = pq.read_table(src_vix)
    vix_rep, vix_flags, vix_ledger, vix_stats = repair_vix_table(vix_raw, config=config)
    all_ledgers.append(vix_ledger)
    dst_vix = output_dir / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet"
    atomic_write_parquet(dst_vix, vix_rep, forbidden)
    dst_vix_flags = (
        output_dir / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX_quality_flags_u16.npy"
    )
    fb = io.BytesIO()
    np.save(fb, vix_flags)
    atomic_write_bytes(dst_vix_flags, fb.getvalue(), forbidden)

    finra_raw = pq.read_table(src_finra)
    finra_a, finra_b, finra_ledger, finra_stats = repair_finra_sample_table(finra_raw)
    all_ledgers.append(finra_ledger)
    finra_rel = Path("equity_finra_regsho/finra_cnms_shortvol_sample.parquet")
    dst_finra_a = output_dir / "v15_clean_data_layer/modeA_pre2024" / finra_rel
    dst_finra_b = output_dir / "v15_clean_data_layer/modeB_2024plus" / finra_rel
    atomic_write_parquet(dst_finra_a, finra_a, forbidden)
    atomic_write_parquet(dst_finra_b, finra_b, forbidden)

    # Moody's BAA - AAA credit spread overlay (CARBON-XSEAM-P1-4)
    dbaa_t = pq.read_table(src_dbaa)
    daaa_t = pq.read_table(src_daaa)
    moodys_a = build_moodys_baa_aaa_spread_table(dbaa_t, daaa_t, data_mode=DataMode.MODE_A_PRE2024)
    # No daily Mode B DBAA/DAAA exists on disk -> honest 0-row schema-identical placeholder!
    moodys_b = build_moodys_baa_aaa_spread_table(None, None, data_mode=DataMode.MODE_B_LIVE_T0)
    dst_moodys_a = (
        output_dir
        / "v15_clean_data_layer/modeA_pre2024/macro_fred/moodys_baa_aaa_spread_pct.parquet"
    )
    dst_moodys_b = (
        output_dir
        / "v15_clean_data_layer/modeB_2024plus/macro_fred/moodys_baa_aaa_spread_pct.parquet"
    )
    atomic_write_parquet(dst_moodys_a, moodys_a, forbidden)
    atomic_write_parquet(dst_moodys_b, moodys_b, forbidden)

    # Walk D2 modeA_pre2024 parquets & symlink all clean ones
    d2_root = (clean_dir / "modeA_pre2024").resolve(strict=True)
    for dp, dns, fns in os.walk(d2_root):
        dns.sort()
        for fn in sorted(fns):
            sp = Path(dp) / fn
            if sp.suffix != ".parquet":
                continue
            rel = sp.relative_to(d2_root)
            dst_p = output_dir / "v15_clean_data_layer/modeA_pre2024" / rel
            tags = ["MODE_A_SEALED", "D2_CLEAN_LAYER", *_tags_for_parquet(fn, is_b9=False)]
            if fn == "VIX.parquet":
                entries_mode_a.append(
                    _record_manifest_entry(
                        output_dir,
                        dst_vix,
                        kind="repaired",
                        tags=tags,
                        source_path=sp,
                        source_sha256=src_sha_before[str(src_vix.resolve(strict=True))],
                        notes="47->0 open-only OHLC inversions repaired (causal anti-fabrication)",
                    )
                )
            elif fn == "finra_cnms_shortvol_sample.parquet":
                entries_mode_a.append(
                    _record_manifest_entry(
                        output_dir,
                        dst_finra_a,
                        kind="repaired",
                        tags=tags,
                        source_path=sp,
                        source_sha256=src_sha_before[str(src_finra.resolve(strict=True))],
                        notes=(
                            "Mode A slice (2023-12-27..28, 19,707 rows); literal 'NA' restored, "
                            "T+1 XNYS open clock; 2023-12-29 shifted to Mode B. Use B9 as primary."
                        ),
                    )
                )
            else:
                atomic_symlink(dst_p, sp, forbidden)
                entries_mode_a.append(
                    _record_manifest_entry(
                        output_dir,
                        dst_p,
                        kind="symlink_clean",
                        tags=[*tags, "CLEAN_UNMODIFIED"],
                        source_path=sp,
                    )
                )

    entries_mode_a.append(
        _record_manifest_entry(
            output_dir,
            dst_vix_flags,
            kind="sidecar",
            tags=["MODE_A_SEALED", "D2_CLEAN_LAYER", "QUALITY_BITMASK_U16"],
            notes="Aligned uint16 OHLCVRepairFlag bitmask for VIX.parquet [8574]",
        )
    )
    entries_mode_a.append(
        _record_manifest_entry(
            output_dir,
            dst_moodys_a,
            kind="derived",
            tags=["MODE_A_SEALED", "D2_CLEAN_LAYER", "CARBON_XSEAM_P1_4_CREDIT_SPREAD"],
            notes=(
                f"Exact FP64 DBAA-DAAA spread ({moodys_a.num_rows} rows, 1986-01-02..2023-12-28), "
                "avail_ts_ns=max(avail_DBAA,avail_DAAA); zero synthetic ICE BofA OAS backfill."
            ),
        )
    )
    entries_mode_b.append(
        _record_manifest_entry(
            output_dir,
            dst_finra_b,
            kind="repaired",
            tags=["MODE_B_HOLDOUT_SEALED", "D2_CLEAN_LAYER", "LEGACY_SAMPLE_USE_B9_PRIMARY"],
            source_path=src_finra,
            source_sha256=src_sha_before[str(src_finra.resolve(strict=True))],
            notes="Shifted 2023-12-29 rows (9,900 rows) -> avail 2024-01-02T14:30Z; 'NA' restored.",
        )
    )
    entries_mode_b.append(
        _record_manifest_entry(
            output_dir,
            dst_moodys_b,
            kind="derived",
            tags=[
                "MODE_B_HOLDOUT_SEALED",
                "D2_CLEAN_LAYER",
                "CARBON_XSEAM_P1_4_CREDIT_SPREAD",
                "AWAITING_MODE_B_DBAA_DAAA_HARVEST",
            ],
            notes="0-row schema-identical placeholder; no daily Mode B DBAA/DAAA exists on disk.",
        )
    )

    # D3 overlays (all clean -> symlink)
    d3_root = clean_dir / "full_dataset_overlays"
    for sp in sorted(d3_root.iterdir()):
        if sp.is_file():
            dst_p = output_dir / "v15_clean_data_layer/full_dataset_overlays" / sp.name
            atomic_symlink(dst_p, sp, forbidden)
            target_list = entries_mode_b if "modeb" in sp.name.lower() else entries_mode_a
            mtag = "MODE_B_HOLDOUT_SEALED" if target_list is entries_mode_b else "MODE_A_SEALED"
            target_list.append(
                _record_manifest_entry(
                    output_dir,
                    dst_p,
                    kind="symlink_clean",
                    tags=[mtag, "D3_OVERLAY", "CLEAN_UNMODIFIED"],
                    source_path=sp,
                )
            )

    # D9 intraday 1m rescued (separate Mode A & Mode B -> symlinks)
    for sub, target_list, mtag in (
        ("modeA_pre2024", entries_mode_a, "MODE_A_SEALED"),
        ("modeB_live_t0", entries_mode_b, "MODE_B_HOLDOUT_SEALED"),
    ):
        rdir = clean_dir / "intraday_1m_rescued" / sub
        if not rdir.exists():
            continue
        for sp in sorted(rdir.glob("*.parquet")):
            dst_p = output_dir / "v15_clean_data_layer/intraday_1m_rescued" / sub / sp.name
            atomic_symlink(dst_p, sp, forbidden)
            target_list.append(
                _record_manifest_entry(
                    output_dir,
                    dst_p,
                    kind="symlink_clean",
                    tags=[mtag, "D9_INTRADAY_1M_RESCUED", "CLEAN_UNMODIFIED"],
                    source_path=sp,
                )
            )

    # 4. B9 high-density sources (34 Mode A + 33 Mode B -> symlinks with explicit semantic tags!)
    print(
        "[4/7] Symlinking & tagging 67 clean B9 high-density Parquets (Mode A & B)...", flush=True
    )
    for sub, target_list, mtag in (
        ("modeA_pre2024", entries_mode_a, "MODE_A_SEALED"),
        ("modeB_2024plus", entries_mode_b, "MODE_B_HOLDOUT_SEALED"),
    ):
        rdir = (hd_dir / sub).resolve(strict=True)
        for dp, dns, fns in os.walk(rdir):
            dns.sort()
            for fn in sorted(fns):
                sp = Path(dp) / fn
                if sp.suffix != ".parquet":
                    continue
                rel = sp.relative_to(rdir)
                dst_p = output_dir / "v15_high_density_sources" / sub / rel
                atomic_symlink(dst_p, sp, forbidden)
                tags = [
                    mtag,
                    "B9_HIGH_DENSITY",
                    "CLEAN_UNMODIFIED",
                    *_tags_for_parquet(fn, is_b9=True),
                ]
                target_list.append(
                    _record_manifest_entry(
                        output_dir,
                        dst_p,
                        kind="symlink_clean",
                        tags=tags,
                        source_path=sp,
                    )
                )

    # 5. Write unified reversible cell ledger & cliff forensic review table
    print("[5/7] Writing unified reversible Parquet ledger & cliff review table...", flush=True)
    unified_ledger = pa.concat_tables(all_ledgers)
    dst_ledger = output_dir / "ledger/cell_repair_ledger.parquet"
    dst_cliffs = output_dir / "ledger/us_top_cliffs_forensic_review.parquet"
    atomic_write_parquet(dst_ledger, unified_ledger, forbidden)
    atomic_write_parquet(dst_cliffs, us_cliffs, forbidden)
    entries_mode_a.append(
        _record_manifest_entry(
            output_dir,
            dst_ledger,
            kind="sidecar",
            tags=["REVERSIBLE_CELL_LEDGER", "AUDIT_PROVENANCE"],
            notes=(
                f"{unified_ledger.num_rows} bit-exact cell repair entries (US panel + VIX + FINRA)"
            ),
        )
    )
    entries_mode_a.append(
        _record_manifest_entry(
            output_dir,
            dst_cliffs,
            kind="sidecar",
            tags=["MODE_A_SEALED", "FORENSIC_CLIFF_REVIEW"],
            notes=f"{us_cliffs.num_rows} non-destructive US |r|>50% cliff annotations",
        )
    )

    # Large store read-only audit (NOT cloned!)
    large_audit = audit_large_stores_readonly(v14_dir)
    dst_large = output_dir / "manifests/large_stores_readonly_audit.json"
    atomic_write_bytes(
        dst_large, json.dumps(large_audit, indent=2, allow_nan=False).encode("utf-8"), forbidden
    )

    # 6. Post-materialization re-scan + bit-exact reversibility + source read-only SHA-256 proof!
    print("[6/7] Running post-repair invariant re-scan & bit-exact inverse proof...", flush=True)
    us_post = verify_panel_post_invariants(dst_us, row_chunk=config.row_chunk)
    for inv_k in (
        "h_lt_l",
        "l_gt_min_oc",
        "h_lt_max_oc",
        "nonpos_price",
        "neg_vol",
        "ieee_inf",
        "traded_nan_ohlc",
        "partial_nan_ohlc",
    ):
        if us_post[inv_k] != 0:
            raise RuntimeError(f"Post-repair US panel invariant {inv_k} != 0: {us_post}")

    rev_us = verify_us_panel_reversibility_sha256(
        src_us, dst_us, unified_ledger, row_chunk=config.row_chunk
    )
    if not all(rev_us.values()):
        raise RuntimeError(f"US reversibility failed: {rev_us}")

    # Verify VIX post-invariants + bit-exact reversibility
    vix_disk = pq.read_table(dst_vix)
    vo, vh, vl, vc = (
        vix_disk[k].to_numpy(zero_copy_only=False).astype(np.float64)
        for k in ("open", "high", "low", "close")
    )
    if int(np.sum((vh < vl) | (vl > np.minimum(vo, vc)) | (vh < np.maximum(vo, vc)))) != 0:
        raise RuntimeError("Post-repair VIX OHLC inversion detected")
    if int(np.sum((vo <= 0) | (vh <= 0) | (vl <= 0) | (vc <= 0))) != 0:
        raise RuntimeError("Post-repair VIX non-positive price detected")
    vix_inv = apply_inverse_vix_ledger(vix_disk, unified_ledger)
    vix_rev_ok = all(
        np.array_equal(
            vix_raw[k].to_numpy(zero_copy_only=False).view(np.uint64),
            vix_inv[k].to_numpy(zero_copy_only=False).view(np.uint64),
        )
        for k in ("open", "high", "low", "close")
    )
    if not vix_rev_ok:
        raise RuntimeError("VIX bit-exact reversibility failed")

    # Verify FINRA post-invariants + exact reversibility
    fa_disk = pq.read_table(dst_finra_a)
    fb_disk = pq.read_table(dst_finra_b)
    if fa_disk["symbol"].null_count != 0 or fb_disk["symbol"].null_count != 0:
        raise RuntimeError("Post-repair FINRA null symbol detected")
    if not bool(np.all(fa_disk["avail_ts_ns"].to_numpy() < SEAL_CUTOFF_TS_NS)):
        raise RuntimeError("Mode A FINRA avail_ts_ns >= SEAL_CUTOFF_TS_NS")
    if not bool(np.all(fb_disk["avail_ts_ns"].to_numpy() >= SEAL_CUTOFF_TS_NS)):
        raise RuntimeError("Mode B FINRA avail_ts_ns < SEAL_CUTOFF_TS_NS")
    finra_inv = apply_inverse_finra_ledger(fa_disk, fb_disk, unified_ledger)
    finra_rev_ok = finra_inv.equals(finra_raw)
    if not finra_rev_ok:
        raise RuntimeError("FINRA exact reversibility failed")

    # Re-verify ALL original watched sources bit-for-bit untouched!
    src_sha_after = {str(p.resolve(strict=True)): sha256_file(p) for p in watched_sources}
    src_proof = {
        "all_sources_untouched": src_sha_before == src_sha_after,
        "count_verified": len(watched_sources),
        "files": [
            {
                "path": k,
                "sha256_before": src_sha_before[k],
                "sha256_after": src_sha_after[k],
                "match": src_sha_before[k] == src_sha_after[k],
            }
            for k in sorted(src_sha_before)
        ],
    }
    if not src_proof["all_sources_untouched"]:
        raise RuntimeError("CRITICAL: source file changed during run!")

    # 7. Write sealed Mode A & Mode B SHA-256 manifests + disk budget guard
    print("[7/7] Writing sealed Mode A & Mode B SHA-256 manifests...", flush=True)
    created_utc = datetime.now(UTC).isoformat()
    man_a_path = output_dir / "manifests/manifest_modeA_pre2024_sha256.json"
    man_b_path = output_dir / "manifests/manifest_modeB_2024plus_sha256.json"
    src_proof_path = output_dir / "manifests/manifest_source_readonly_proof_sha256.json"

    atomic_write_bytes(
        man_a_path,
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "data_mode": "MODE_A_PRE2024",
                "seal_cutoff_ts_ns": SEAL_CUTOFF_TS_NS,
                "created_utc": created_utc,
                "n_entries": len(entries_mode_a),
                "entries": sorted(entries_mode_a, key=lambda e: e["rel_path"]),
            },
            indent=2,
            allow_nan=False,
        ).encode("utf-8"),
        forbidden,
    )
    atomic_write_bytes(
        man_b_path,
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "data_mode": "MODE_B_2024PLUS",
                "seal_cutoff_ts_ns": SEAL_CUTOFF_TS_NS,
                "holdout_policy": "STRUCTURAL_ONLY_ZERO_RETURN_TUNING",
                "created_utc": created_utc,
                "n_entries": len(entries_mode_b),
                "entries": sorted(entries_mode_b, key=lambda e: e["rel_path"]),
            },
            indent=2,
            allow_nan=False,
        ).encode("utf-8"),
        forbidden,
    )
    atomic_write_bytes(
        src_proof_path, json.dumps(src_proof, indent=2, allow_nan=False).encode("utf-8"), forbidden
    )

    physical_bytes = compute_real_disk_bytes(output_dir)
    free_after = shutil.disk_usage(output_dir).free
    if physical_bytes > HARD_DISK_BUDGET_BYTES:
        raise RuntimeError(f"Disk budget exceeded: {physical_bytes / 1024**3:.3f} GiB > 12.0 GiB")
    if free_after < MIN_FREE_DISK_BYTES:
        raise RuntimeError(f"Free disk fell below 135 GiB floor: {free_after / 1024**3:.2f} GiB")

    # Full manifest self-verification check on newly written manifests
    ver_a = verify_sealed_manifest(output_dir, man_a_path, expected_mode=DataMode.MODE_A_PRE2024)
    ver_b = verify_sealed_manifest(output_dir, man_b_path, expected_mode=DataMode.MODE_B_LIVE_T0)
    if not ver_a["ok"]:
        raise RuntimeError(f"Mode A manifest verify failed: {ver_a}")
    if not ver_b["ok"]:
        raise RuntimeError(f"Mode B manifest verify failed: {ver_b}")

    summary = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": created_utc,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "output_dir": str(output_dir),
        "physical_bytes": physical_bytes,
        "physical_gib": round(physical_bytes / (1024**3), 4),
        "disk_budget_gib": 12.0,
        "disk_free_before_gib": round(free_before / (1024**3), 2),
        "disk_free_after_gib": round(free_after / (1024**3), 2),
        "config": {k: getattr(config, k) for k in CausalRepairConfig.__dataclass_fields__},
        "us_panel_repair": us_stats,
        "us_panel_post_invariants": us_post,
        "us_panel_reversibility_sha256_match": rev_us,
        "vix_repair": vix_stats,
        "vix_reversibility_bit_exact": vix_rev_ok,
        "finra_sample_repair": finra_stats,
        "finra_reversibility_exact": finra_rev_ok,
        "moodys_baa_aaa_overlay": {
            "mode_a_rows": moodys_a.num_rows,
            "mode_a_first_date": str(moodys_a["obs_date"][0].as_py())
            if moodys_a.num_rows
            else None,
            "mode_a_last_date": str(moodys_a["obs_date"][-1].as_py())
            if moodys_a.num_rows
            else None,
            "mode_a_min_spread_pct": float(np.min(moodys_a["value"].to_numpy()))
            if moodys_a.num_rows
            else None,
            "mode_a_max_spread_pct": float(np.max(moodys_a["value"].to_numpy()))
            if moodys_a.num_rows
            else None,
            "mode_b_rows": moodys_b.num_rows,
            "mode_b_status": "AWAITING_MODE_B_DBAA_DAAA_HARVEST",
        },
        "ledger_total_rows": unified_ledger.num_rows,
        "ledger_bytes": dst_ledger.stat().st_size,
        "cliffs_total_rows": us_cliffs.num_rows,
        "manifests": {
            "mode_a_path": str(man_a_path),
            "mode_a_sha256": sha256_file(man_a_path),
            "mode_a_entries": ver_a["entries_checked"],
            "mode_b_path": str(man_b_path),
            "mode_b_sha256": sha256_file(man_b_path),
            "mode_b_entries": ver_b["entries_checked"],
            "source_proof_path": str(src_proof_path),
            "source_proof_sha256": sha256_file(src_proof_path),
            "all_sources_untouched": src_proof["all_sources_untouched"],
        },
    }
    readme_path = output_dir / "README_SEAL.json"
    atomic_write_bytes(
        readme_path, json.dumps(summary, indent=2, allow_nan=False).encode("utf-8"), forbidden
    )
    print(
        f"SEALED OK in {summary['elapsed_s']}s | size={summary['physical_gib']:.3f} GiB "
        f"| free={summary['disk_free_after_gib']:.2f} GiB "
        f"| modeA={ver_a['entries_checked']} modeB={ver_b['entries_checked']} "
        f"| ledger={unified_ledger.num_rows:,} rows | sources_untouched=True",
        flush=True,
    )
    return summary


def _stream_copy_readonly(src: Path, dst: Path, buf_size: int = 4 * 1024 * 1024) -> int:
    """Stream-copy ``src`` to ``dst`` with ``fsync`` + ``0o444`` read-only mode."""
    total = 0
    with open(src, "rb") as rfh, open(dst, "wb") as wfh:
        while True:
            buf = rfh.read(buf_size)
            if not buf:
                break
            wfh.write(buf)
            total += len(buf)
        wfh.flush()
        os.fsync(wfh.fileno())
    os.chmod(dst, 0o444)
    return total


def _plan_dir_symlink_leaves(
    resolved_dir: Path,
    *,
    mode: str,
    root_dev: int,
) -> tuple[list[tuple[Path, Path, int]], int]:
    """Read-only bounded traversal with cycle guard, containment, ``S_ISREG`` & ``EXDEV`` check."""
    leaves: list[tuple[Path, Path, int]] = []
    total_bytes = 0
    root_st = resolved_dir.stat()
    visited_dirs: set[tuple[int, int]] = {(root_st.st_dev, root_st.st_ino)}
    stack: list[tuple[Path, Path]] = [(resolved_dir, Path("."))]

    while stack:
        cur_dir, rel_dir = stack.pop()
        entries = sorted(os.scandir(cur_dir), key=lambda e: e.name)
        subdirs: list[tuple[Path, Path]] = []
        for entry in entries:
            ep = Path(entry.path)
            if entry.is_symlink():
                sp = ep.resolve(strict=True)
                if sp != resolved_dir and resolved_dir not in sp.parents:
                    raise PermissionError(
                        f"Nested symlink escapes linked directory {resolved_dir}: {ep} -> {sp}"
                    )
            else:
                sp = ep
            st = sp.stat()
            if stat.S_ISDIR(st.st_mode):
                key = (st.st_dev, st.st_ino)
                if key in visited_dirs:
                    raise RuntimeError(f"Symlink cycle detected under {resolved_dir}: {ep} -> {sp}")
                visited_dirs.add(key)
                subdirs.append((sp, rel_dir / entry.name))
            elif stat.S_ISREG(st.st_mode):
                if mode == "hardlink" and st.st_dev != root_dev:
                    raise OSError(
                        errno.EXDEV,
                        f"Cross-device hardlink refused ({st.st_dev} != {root_dev})",
                        str(sp),
                    )
                leaves.append((sp, rel_dir / entry.name, int(st.st_size)))
                total_bytes += int(st.st_size)
            else:
                raise ValueError(
                    f"Non-regular file refused during standalone dereference: {ep} "
                    f"(mode={oct(st.st_mode)})"
                )
        for sd in reversed(subdirs):
            stack.append(sd)
    return (leaves, total_bytes)


def _unique_hardlink_tmp(src_file: Path, parent: Path, base_name: str, pid: int) -> Path:
    """Create a fresh hardlink temp entry inside ``parent`` without clobbering existing files."""
    for attempt in range(64):
        cand = parent / f".{base_name}.{pid}.{time.monotonic_ns()}.{attempt}.standalone.tmp"
        try:
            os.link(src_file, cand)
            return cand
        except FileExistsError:
            continue
    raise RuntimeError(f"Could not allocate unique hardlink staging path for {base_name!r}")


def _remove_tree_readonly(path: Path) -> None:
    """Remove a staging/rolled-back directory tree even when containing ``0o444`` files."""

    def _onexc(_func: Any, fpath: str, _exc: BaseException) -> None:
        p = Path(fpath)
        if p.parent.exists():
            os.chmod(p.parent, 0o700)
        if p.is_dir() and not p.is_symlink():
            os.chmod(p, 0o700)
            os.rmdir(p)
        else:
            # Never chmod regular files here: in hardlink mode they share source inodes!
            p.unlink(missing_ok=True)

    shutil.rmtree(path, onexc=_onexc)


def dereference_symlinks_standalone(
    sealed_root: Path,
    *,
    mode: str = "hardlink",
    forbidden_roots: Sequence[Path] = (),
    min_free_bytes: int | None = None,
    max_total_bytes: int | None = None,
) -> dict[str, Any]:
    """Convert all directory & file symlinks under ``sealed_root`` into standalone entries.

    Runs a full **read-only pre-flight scan** BEFORE mutating any path:
      - Enforces ``(st_dev, st_ino)`` cycle detection and nested-symlink containment.
      - Enforces ``stat.S_ISREG`` (refuses FIFOs, sockets, device nodes).
      - Enforces same-device ``st_dev`` for ``mode="hardlink"`` (raising ``EXDEV`` upfront).
      - Enforces ``min_free_bytes`` and ``max_total_bytes`` for ``mode="copy"`` upfront.
      - Rolls back any already-replaced symlinks on mid-flight error.
    """
    if mode not in ("hardlink", "copy"):
        raise ValueError(f"standalone mode must be 'hardlink' or 'copy', got {mode!r}")
    assert_safe_output_path(sealed_root, forbidden_roots)
    if not sealed_root.is_dir():
        raise FileNotFoundError(f"Sealed root does not exist: {sealed_root}")

    root_dev = sealed_root.stat().st_dev
    pid = os.getpid()

    # Pre-flight discovery (skip any stale *.standalone.tmp names!)
    dir_plan: list[tuple[Path, str, list[tuple[Path, Path, int]], int]] = []
    file_plan: list[tuple[Path, str, Path, int]] = []
    planned_bytes = 0

    for dp, dns, fns in os.walk(sealed_root, followlinks=False):
        dns.sort()
        keep: list[str] = []
        for dn in dns:
            if dn.endswith(".standalone.tmp"):
                continue
            p = Path(dp) / dn
            if p.is_symlink():
                assert_safe_output_path(p.parent, forbidden_roots)
                raw_target = os.readlink(p)
                resolved_dir = p.resolve(strict=True)
                if not resolved_dir.is_dir():
                    raise ValueError(f"Expected directory symlink target at {p} -> {resolved_dir}")
                leaves, sub_bytes = _plan_dir_symlink_leaves(
                    resolved_dir, mode=mode, root_dev=root_dev
                )
                dir_plan.append((p, raw_target, leaves, sub_bytes))
                planned_bytes += sub_bytes
            else:
                keep.append(dn)
        dns[:] = keep
        for fn in sorted(fns):
            if fn.endswith(".standalone.tmp"):
                continue
            p = Path(dp) / fn
            if p.is_symlink():
                assert_safe_output_path(p.parent, forbidden_roots)
                raw_target = os.readlink(p)
                resolved_file = p.resolve(strict=True)
                st = resolved_file.stat()
                if not stat.S_ISREG(st.st_mode):
                    raise ValueError(
                        f"Non-regular symlink target refused at {p} -> {resolved_file} "
                        f"(mode={oct(st.st_mode)})"
                    )
                if mode == "hardlink" and st.st_dev != root_dev:
                    raise OSError(
                        errno.EXDEV,
                        f"Cross-device hardlink refused ({st.st_dev} != {root_dev})",
                        str(resolved_file),
                    )
                sz = int(st.st_size)
                file_plan.append((p, raw_target, resolved_file, sz))
                planned_bytes += sz

    if mode == "copy" and planned_bytes > 0:
        if min_free_bytes is not None:
            free_before = shutil.disk_usage(sealed_root).free
            if free_before - planned_bytes < min_free_bytes:
                raise RuntimeError(
                    f"Insufficient free disk for --standalone copy: "
                    f"free={free_before / 1024**3:.2f} GiB - "
                    f"needed={planned_bytes / 1024**3:.2f} GiB < "
                    f"floor={min_free_bytes / 1024**3:.2f} GiB"
                )
        if max_total_bytes is not None:
            existing_bytes = compute_real_disk_bytes(sealed_root)
            if existing_bytes + planned_bytes > max_total_bytes:
                raise RuntimeError(
                    f"Disk budget exceeded for --standalone copy: "
                    f"total={(existing_bytes + planned_bytes) / 1024**3:.2f} GiB > "
                    f"limit={max_total_bytes / 1024**3:.2f} GiB"
                )

    replaced_dirs: list[tuple[Path, str]] = []
    replaced_files: list[tuple[Path, str]] = []
    files_materialized = 0
    bytes_dereferenced = 0

    try:
        # Phase 1: Replace directory symlinks using collision-free tempfile.mkdtemp staging
        for link_dir, raw_target, leaves, sub_bytes in dir_plan:
            stage_dir = Path(
                tempfile.mkdtemp(
                    prefix=f".{link_dir.name}.",
                    suffix=".standalone.tmp",
                    dir=link_dir.parent,
                )
            )
            try:
                for src_leaf, rel_leaf, _sz in leaves:
                    out_leaf = stage_dir / rel_leaf
                    out_leaf.parent.mkdir(parents=True, exist_ok=True)
                    if mode == "hardlink":
                        os.link(src_leaf, out_leaf)
                    else:
                        _stream_copy_readonly(src_leaf, out_leaf)
                link_dir.unlink()
                try:
                    os.rename(stage_dir, link_dir)
                except BaseException:
                    os.symlink(raw_target, link_dir)
                    raise
            except BaseException:
                if stage_dir.exists() and not stage_dir.is_symlink():
                    _remove_tree_readonly(stage_dir)
                raise
            replaced_dirs.append((link_dir, raw_target))
            files_materialized += len(leaves)
            bytes_dereferenced += sub_bytes

        # Phase 2: Replace file symlinks atomically via os.replace
        for link_file, raw_target, resolved_file, sz in file_plan:
            tmp_p: Path | None = None
            try:
                if mode == "hardlink":
                    tmp_p = _unique_hardlink_tmp(
                        resolved_file, link_file.parent, link_file.name, pid
                    )
                else:
                    fd, tmp_name = tempfile.mkstemp(
                        prefix=f".{link_file.name}.",
                        suffix=".standalone.tmp",
                        dir=link_file.parent,
                    )
                    os.close(fd)
                    tmp_p = Path(tmp_name)
                    _stream_copy_readonly(resolved_file, tmp_p)
                os.replace(tmp_p, link_file)
                tmp_p = None
            finally:
                if tmp_p is not None and (tmp_p.exists() or tmp_p.is_symlink()):
                    tmp_p.unlink(missing_ok=True)
            replaced_files.append((link_file, raw_target))
            files_materialized += 1
            bytes_dereferenced += sz
    except BaseException as orig_exc:
        # Roll back already-replaced entries so mid-flight failure never leaves half-converted tree
        for rf, raw_target in reversed(replaced_files):
            if rf.exists() and not rf.is_symlink():
                rb_tmp: Path | None = None
                for attempt in range(64):
                    cand = (
                        rf.parent
                        / f".{rf.name}.{pid}.{time.monotonic_ns()}.{attempt}.rb.standalone.tmp"
                    )
                    try:
                        os.symlink(raw_target, cand)
                        rb_tmp = cand
                        break
                    except FileExistsError:
                        continue
                if rb_tmp is None:
                    raise RuntimeError(
                        f"Could not allocate unique rollback symlink for {rf}"
                    ) from orig_exc
                try:
                    os.replace(rb_tmp, rf)
                except BaseException:
                    rb_tmp.unlink(missing_ok=True)
                    raise
        for rd, raw_target in reversed(replaced_dirs):
            if rd.is_dir() and not rd.is_symlink():
                _remove_tree_readonly(rd)
                os.symlink(raw_target, rd)
        raise

    # Phase 3: Verify ZERO non-tmp symlinks remain anywhere inside sealed_root
    remaining = 0
    for dp, dns, fns in os.walk(sealed_root, followlinks=False):
        dns[:] = [d for d in dns if not d.endswith(".standalone.tmp")]
        for name in (*dns, *fns):
            if name.endswith(".standalone.tmp"):
                continue
            if (Path(dp) / name).is_symlink():
                remaining += 1
    if remaining != 0:
        raise RuntimeError(f"Standalone dereference left {remaining} symlinks under {sealed_root}")

    return {
        "mode": mode,
        "sealed_root": str(sealed_root),
        "dir_symlinks_replaced": len(replaced_dirs),
        "file_symlinks_replaced": len(replaced_files),
        "files_materialized": files_materialized,
        "bytes_dereferenced": bytes_dereferenced,
        "gib_dereferenced": round(bytes_dereferenced / (1024**3), 4),
        "extra_disk_bytes": 0 if mode == "hardlink" else bytes_dereferenced,
        "remaining_symlinks": remaining,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Non-destructive, strictly causal, reversible V15 dataset purifier."
    )
    parser.add_argument("--v14-dir", type=Path, default=DEFAULT_V14_DIR)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--hd-dir", type=Path, default=DEFAULT_HD_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--row-chunk", type=int, default=256)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing sealed manifests without writing any files.",
    )
    parser.add_argument(
        "--standalone",
        choices=("hardlink", "copy"),
        default=None,
        help=(
            "Dereference all external symlinks inside --output-dir into standalone entries "
            "('hardlink' = 0 extra bytes on same FS; 'copy' = independent 0o444 copies), "
            "then re-verify Mode A & Mode B SHA-256 manifests. Materializes first if missing."
        ),
    )
    args = parser.parse_args(argv)
    if args.verify_only and args.standalone is not None:
        raise ValueError("--verify-only and --standalone are mutually exclusive")

    man_a = args.output_dir / "manifests/manifest_modeA_pre2024_sha256.json"
    man_b = args.output_dir / "manifests/manifest_modeB_2024plus_sha256.json"

    if args.verify_only:
        va = verify_sealed_manifest(args.output_dir, man_a, expected_mode=DataMode.MODE_A_PRE2024)
        vb = verify_sealed_manifest(args.output_dir, man_b, expected_mode=DataMode.MODE_B_LIVE_T0)
        print(json.dumps({"mode_a": va, "mode_b": vb}, indent=2, allow_nan=False))
        return 0 if (va["ok"] and vb["ok"]) else 1

    if args.standalone is not None:
        forbidden = (args.v14_dir, args.clean_dir, args.hd_dir)
        if not (man_a.is_file() and man_b.is_file()):
            cfg = CausalRepairConfig(row_chunk=args.row_chunk)
            materialize_all(
                v14_dir=args.v14_dir,
                clean_dir=args.clean_dir,
                hd_dir=args.hd_dir,
                output_dir=args.output_dir,
                config=cfg,
            )
        st_res = dereference_symlinks_standalone(
            args.output_dir,
            mode=args.standalone,
            forbidden_roots=forbidden,
            min_free_bytes=MIN_FREE_DISK_BYTES,
            max_total_bytes=HARD_DISK_BUDGET_BYTES,
        )
        va = verify_sealed_manifest(args.output_dir, man_a, expected_mode=DataMode.MODE_A_PRE2024)
        vb = verify_sealed_manifest(args.output_dir, man_b, expected_mode=DataMode.MODE_B_LIVE_T0)
        if not (va["ok"] and vb["ok"]):
            raise RuntimeError(f"Post-standalone manifest verify failed: A={va} B={vb}")
        free_after = shutil.disk_usage(args.output_dir).free
        if free_after < MIN_FREE_DISK_BYTES:
            raise RuntimeError(
                f"Free disk fell below 135 GiB floor after --standalone: "
                f"{free_after / 1024**3:.2f} GiB"
            )
        st_res["mode_a_verified_entries"] = va["entries_checked"]
        st_res["mode_b_verified_entries"] = vb["entries_checked"]
        st_res["disk_free_after_gib"] = round(free_after / (1024**3), 2)
        print(json.dumps(st_res, indent=2, allow_nan=False))
        return 0

    cfg = CausalRepairConfig(row_chunk=args.row_chunk)
    materialize_all(
        v14_dir=args.v14_dir,
        clean_dir=args.clean_dir,
        hd_dir=args.hd_dir,
        output_dir=args.output_dir,
        config=cfg,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
