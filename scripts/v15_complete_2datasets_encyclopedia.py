#!/usr/bin/env python3
"""V15 Autonomous 2-Dataset Encyclopedic Purifier, Multi-Modal Feature Bible & Manifest Sealer.

Extends ``/home/gpic/.local/state/mars-titan/dataset_v15_purified_sealed/`` strictly **additively**
(ZERO edits to any raw source directory and ZERO edits to any previously sealed Mode A/B file so
``scripts/v15_materialize_purified_dataset.py --verify-only`` remains ``ok: true``!).

Produces:
  1. **Part 1 — Closing the 3 missing unique layers (``0`` symlinks, atomic POSIX hardlinks):**
     - ``century_purified/{US,CN}/`` (``20.64M`` US 1926–1999 + ``0.82M`` CN 1992–1999 rows)
     - ``holdout_2024_purified/{continuo,moderno,crypto}/`` (2024 Mode B holdout corpus;
       inode-deduplicated hardlinks, structural-only causal invariant audit & repair, quarantining
       the empty-string ``finrpt_cn.parquet`` text extraction artifact)
     - ``intraday_1m_extra/{modeA_pre2024,modeB_live_t0}/per_asset_session_rescued/`` (5 rescued
       per-asset 1m Parquets, ``135,259`` rows)
     - ``ledger/encyclopedia_repair_ledger.parquet`` (reversible IEEE-754 bit-exact sidecar using
       ``CELL_LEDGER_SCHEMA``)
     - ``encyclopedia_overlays/external_modalities_inventory_readonly.json`` (read-only metadata
       catalog of ``external_v14/`` & ``external_v13/`` — zero cloning)
     - Live public FRED Mode B (``avail_ts_ns >= 2024-01-01T00:00:00Z`` ONLY!) CSV harvest into
       ``encyclopedia_overlays/modeB_2024plus/fred_harvest/`` (incl. live Moody's
       ``moodys_baa_aaa_spread_pct_modeB.parquet``) with strict ``T+1`` XNYS publication clocks.
  2. **Part 2 — Strictly-causal (``0.000e+00`` lookahead), pure IEEE ``FP64`` multi-modal derived
     feature overlays with tri-state ``EraTag`` (``FRESH=+1 / STALE_PIT=0 / ERA_ABSENT=-1``),
     partitioned cleanly into ``modeA_pre2024/`` & ``modeB_2024plus/``:**
     - ``macro_curve_credit_cycle_encyclopedia.parquet`` (``1871 -> 2026``)
     - ``fm8_market_breadth_physics_encyclopedia_{US,CN,CRYPTO}.parquet`` (strict FM-8 isolation,
       breadth/thrusts, ``CARBON-XSEAM-P2-1`` dispersion, liquidity/range microstructure,
       9 causal ``t-1 -> t`` cross-sectional factor premia + vol/Sharpe/crowding, AND #2512
       Hidden Market Physics: Kritzman-Li 2011 ``K<=16`` eigenvalue absorption ratio/entropy,
       BVC signed dollar-volume imbalance, Lo-MacKinlay lead-lag cross-autocorrelation &
       diffusion spread, downside/upside co-jump ratios)
     - ``finra_shortflow_market_encyclopedia.parquet`` (``2018 -> 2026``, streamed over ``20.24M``
       canonical B9 FINRA rows, strict ``T+1`` XNYS open)
     - Mandatory **Mode-A-ONLY** anti-noise & redundancy gate (``%FRESH/%STALE_PIT/%ERA_ABSENT``,
       ``VR(5)``, pairwise ``|corr| > 0.999`` deterministic drop applied identically to Mode A & B).
  3. **Part 3 — Top-level unified autonomous SHA-256 manifests:**
     - ``manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json``
     - ``manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json``

Pure IEEE ``FP32`` / ``FP64`` only (``#1934``). Polite CPU-only execution.
"""

from __future__ import annotations

import argparse
import calendar
import csv
import datetime as dt
import errno
import gzip
import hashlib
import io
import json
import math
import os
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
_SCRIPTS_ROOT = _REPO_ROOT / "scripts"
for _p in (str(_SRC_ROOT), str(_SCRIPTS_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from v15_materialize_purified_dataset import (  # noqa: E402
    CELL_LEDGER_SCHEMA,
    DEFAULT_BASE_DIR,
    DEFAULT_CLEAN_DIR,
    DEFAULT_HD_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_REPAIR_CONFIG,
    DEFAULT_V14_DIR,
    LOW_COVERAGE_MODE_A_FILES,
    MODE_A_MAX_EPOCH_DAY,
    MOODYS_SPREAD_SCHEMA,
    NON_STRICT_PIT_QUARANTINE_FILES,
    NS_PER_DAY,
    CausalRepairConfig,
    OHLCVRepairFlag,
    _f32_bits,
    _f64_bits,
    _u32_to_f32,
    _u64_to_f64,
    assert_safe_output_path,
    atomic_write_bytes,
    atomic_write_parquet,
    epoch_day_to_iso,
    epoch_day_to_ns,
    format_flag_names,
    repair_ohlc_bar_causal,
    sha256_file,
    verify_sealed_manifest,
)

from mars_titan.v15.contracts.types import (  # noqa: E402
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    MarketId,
)
from mars_titan.v15.tier_b.high_density_public_sources import (  # noqa: E402
    next_us_trading_session,
    us_session_open_ns,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import encode_fm8_partition_id  # noqa: E402

ENCYCLOPEDIA_SCHEMA_VERSION = "v15.2datasets_encyclopedia.1.0"
MAX_ADDED_PHYSICAL_BYTES = 15 * 1024 * 1024 * 1024  # 15 GiB hard ceiling
MIN_FREE_DISK_BYTES = 135 * 1024 * 1024 * 1024

PRESENCE_FRESH = np.int8(int(EraTag.FRESH))  # +1
PRESENCE_STALE_PIT = np.int8(int(EraTag.STALE_PIT))  # 0
PRESENCE_ERA_ABSENT = np.int8(int(EraTag.ERA_ABSENT))  # -1

EPOCH_1970 = dt.date(1970, 1, 1)
NY_TZ = ZoneInfo("America/New_York")
SH_TZ = ZoneInfo("Asia/Shanghai")

# Fixed structural domain bounds (NEVER tuned on Mode B returns!)
RET_MOMENT_CLIP_LO = -0.99
RET_MOMENT_CLIP_HI = 5.0
COLLINEARITY_PRUNE_THRESH = 0.999
COLLINEARITY_MIN_OBS = 30
VR5_SMOOTH_FLAG_THRESH = 2.0
FRED_HTTP_TIMEOUT_S = 10
FRED_MAX_FILESIZE_BYTES = 33_554_432
INT64_MIN = int(np.iinfo(np.int64).min)
OVERLAY_ERA_TAG_SUFFIX = "__era_i8"
Y2K_WARMUP_MAX_SESSIONS = 520

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[T ]\d{2}:\d{2}|$)")
_FRED_SERIES_ID_RE = re.compile(r"^[A-Z0-9_]+$")


def per_feature_era_col(feature_name: str) -> str:
    """Return canonical per-feature tri-state EraTag column name ``<feat>__era_i8``."""
    return f"{feature_name}{OVERLAY_ERA_TAG_SUFFIX}"


_PK_INV_4LN2 = 1.0 / (4.0 * math.log(2.0))
_GK_COEFF = 2.0 * math.log(2.0) - 1.0
_CS_DENOM = 3.0 - 2.0 * math.sqrt(2.0)

ALLOWED_NEW_TOP_DIRS: frozenset[str] = frozenset(
    {
        "century_purified",
        "holdout_2024_purified",
        "intraday_1m_extra",
        "encyclopedia_overlays",
    }
)
ALLOWED_NEW_EXACT_FILES: frozenset[str] = frozenset(
    {
        "ledger/encyclopedia_repair_ledger.parquet",
        "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json",
        "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json",
    }
)

EXTRA_1M_REL_PATHS: tuple[tuple[str, str], ...] = (
    (
        "modeA_pre2024/per_asset_session_rescued/cn_2006_2023_rescued_fp32.parquet",
        "MODE_A_PRE2024",
    ),
    (
        "modeA_pre2024/per_asset_session_rescued/crypto_pre2024_rescued_fp32.parquet",
        "MODE_A_PRE2024",
    ),
    (
        "modeA_pre2024/per_asset_session_rescued/us_2000_2023_rescued_fp32.parquet",
        "MODE_A_PRE2024",
    ),
    (
        "modeB_live_t0/per_asset_session_rescued/cn_2024_plus_rescued_fp32.parquet",
        "MODE_B_LIVE_T0",
    ),
    (
        "modeB_live_t0/per_asset_session_rescued/crypto_2024_plus_rescued_fp32.parquet",
        "MODE_B_LIVE_T0",
    ),
)

# Public FRED series to harvest strictly for Mode B (avail_ts_ns >= 2024-01-01T00:00:00Z).
# Cadence: "daily_t1" -> next XNYS open; "monthly_30d" -> next XNYS open after month_end + 30d.
FRED_MODE_B_SERIES: tuple[tuple[str, str, str], ...] = (
    ("DBAA", "daily_t1", "Moody's Baa Corporate Bond Yield (%)"),
    ("DAAA", "daily_t1", "Moody's Aaa Corporate Bond Yield (%)"),
    ("DGS10", "daily_t1", "10-Year Treasury Constant Maturity (%)"),
    ("DGS2", "daily_t1", "2-Year Treasury Constant Maturity (%)"),
    ("DGS3MO", "daily_t1", "3-Month Treasury Constant Maturity (%)"),
    ("DGS30", "daily_t1", "30-Year Treasury Constant Maturity (%)"),
    ("DGS20", "daily_t1", "20-Year Treasury Constant Maturity (%)"),
    ("DGS5", "daily_t1", "5-Year Treasury Constant Maturity (%)"),
    ("DGS1", "daily_t1", "1-Year Treasury Constant Maturity (%)"),
    ("DFII10", "daily_t1", "10-Year TIPS Real Yield (%)"),
    ("DHHNGSP", "daily_t1", "Henry Hub Natural Gas Spot ($/MMBtu)"),
    ("DTWEXBGS", "daily_t1", "Nominal Broad U.S. Dollar Index"),
    ("VIXCLS", "daily_t1", "CBOE Volatility Index VIX Close"),
    ("UNRATE", "monthly_30d", "U.S. Unemployment Rate (%)"),
    ("INDPRO", "monthly_30d", "Industrial Production Index"),
    ("CPIAUCSL", "monthly_30d", "CPI All Urban Consumers"),
    ("PAYEMS", "monthly_30d", "Total Nonfarm Payrolls (Thousands)"),
    ("PCEPILFE", "monthly_30d", "Core PCE Price Index"),
    ("RSAFS", "monthly_30d", "Advance Retail & Food Services Sales"),
    ("RSXFS", "monthly_30d", "Advance Retail Sales ex Food Services"),
    ("GOLDAMGBD228NLBM", "daily_t1", "LBMA Gold AM Fix (discontinued probe)"),
)

FRED_MODE_B_SCHEMA = pa.schema(
    [
        ("series_id", pa.large_string()),
        ("obs_date", pa.large_string()),
        ("avail_date", pa.large_string()),
        ("obs_ts_ns", pa.int64()),
        ("avail_ts_ns", pa.int64()),
        ("retrieved_at_ts_ns", pa.int64()),
        ("value", pa.float64()),
        ("timestamp_precision", pa.large_string()),
        ("vintage_provenance", pa.large_string()),
        ("is_strict_pit_eligible", pa.bool_()),
        ("raw_csv_sha256", pa.large_string()),
    ]
)

QUARANTINE_EMPTY_TEXT_FILES: frozenset[str] = frozenset({"finrpt_cn.parquet"})

FACTOR_NAMES: tuple[str, ...] = (
    "mom_12_1",
    "rev_1m",
    "rev_5d",
    "low_vol_63d",
    "illiq_amihud",
    "high_52w",
    "overnight_vs_intraday",
    "volume_shock",
    "tail_skew",
)


# ---------------------------------------------------------------------------
# Strict path-safety, atomic hardlink, and timestamp utilities
# ---------------------------------------------------------------------------


def build_forbidden_source_roots(base_dir: Path) -> tuple[Path, ...]:
    """Return every raw source directory that MUST remain 100% read-only."""
    names = (
        "dataset_v14_complete",
        "dataset_v11_holdout_2024_continuo",
        "dataset_v11_holdout_2024_moderno",
        "dataset_v11_holdout_2024_crypto",
        "v15_clean_data_layer",
        "v15_high_density_sources",
        "external_v13",
        "external_v14",
        "multiframe_market_lake_v10",
    )
    return tuple(base_dir / n for n in names)


def assert_allowed_sealed_write(
    target: Path,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
) -> None:
    """Fail closed if ``target`` touches any raw source OR any pre-existing sealed file."""
    assert_safe_output_path(target, forbidden_roots)
    t_res = target.expanduser().resolve(strict=False)
    s_res = sealed_root.expanduser().resolve(strict=False)
    try:
        rel = t_res.relative_to(s_res)
    except ValueError as exc:
        raise PermissionError(
            f"SAFETY VIOLATION: write target {t_res} escapes sealed root {s_res}"
        ) from exc
    rel_posix = rel.as_posix()
    if rel_posix in ALLOWED_NEW_EXACT_FILES:
        return
    if rel.parts and rel.parts[0] in ALLOWED_NEW_TOP_DIRS:
        return
    raise PermissionError(
        f"SAFETY VIOLATION: refusing write to protected pre-existing sealed path {rel_posix!r}"
    )


def safe_write_bytes(
    dst: Path,
    data: bytes,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
) -> None:
    """Guarded atomic byte write (0o444) strictly inside allowed additive sealed paths."""
    assert_allowed_sealed_write(dst, sealed_root, forbidden_roots)
    atomic_write_bytes(dst, data, forbidden_roots)


def safe_write_parquet(
    dst: Path,
    table: pa.Table,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
    *,
    compression: str = "zstd",
) -> None:
    """Guarded atomic Parquet write (0o444) strictly inside allowed additive sealed paths."""
    assert_allowed_sealed_write(dst, sealed_root, forbidden_roots)
    atomic_write_parquet(dst, table, forbidden_roots, compression=compression)


def atomic_hardlink(
    dst: Path,
    src: Path,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
) -> bool:
    """Atomically create POSIX hardlink ``dst -> src`` without touching ``src`` inode mode.

    Returns ``True`` if a new link was placed, ``False`` if ``dst`` already points to the
    exact same ``(st_dev, st_ino)``. Fails closed on symlinks, non-regular files, or ``EXDEV``.
    """
    assert_allowed_sealed_write(dst, sealed_root, forbidden_roots)
    if src.is_symlink():
        raise ValueError(f"Refusing to hardlink symlink source: {src}")
    src_st = src.lstat()
    if not stat.S_ISREG(src_st.st_mode):
        raise ValueError(
            f"Refusing to hardlink non-regular file: {src} (mode={oct(src_st.st_mode)})"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    parent_st = dst.parent.stat()
    if src_st.st_dev != parent_st.st_dev:
        raise OSError(
            errno.EXDEV,
            f"Cross-device hardlink refused ({src_st.st_dev} != {parent_st.st_dev})",
            str(src),
        )
    if dst.exists() and not dst.is_symlink():
        dst_st = dst.lstat()
        if dst_st.st_dev == src_st.st_dev and dst_st.st_ino == src_st.st_ino:
            return False
    pid = os.getpid()
    tmp_path: Path | None = None
    for attempt in range(64):
        cand = dst.parent / f".{dst.name}.{pid}.{time.monotonic_ns()}.{attempt}.hlink.tmp"
        try:
            os.link(src, cand)
            tmp_path = cand
            break
        except FileExistsError:
            continue
    if tmp_path is None:
        raise RuntimeError(f"Could not allocate unique hardlink tmp path for {dst}")
    try:
        os.replace(tmp_path, dst)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return True


def list_symlinks(root: Path) -> list[str]:
    """Return sorted relative paths of any symlinks (file or dir) under ``root``."""
    found: list[str] = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        for name in sorted(dns) + sorted(fns):
            p = Path(dp) / name
            if p.is_symlink():
                found.append(str(p.relative_to(root)))
    return sorted(found)


def iso_date_to_epoch_day(iso_str: str) -> int:
    """Parse exact ``YYYY-MM-DD`` strictly into signed epoch day integer."""
    if not isinstance(iso_str, str) or _ISO_DATE_RE.fullmatch(iso_str) is None:
        raise ValueError(f"Expected ISO date YYYY-MM-DD, got {iso_str!r}")
    d = dt.date.fromisoformat(iso_str)
    return (d - EPOCH_1970).days


def iso_date_to_utc_midnight_ns(iso_str: str) -> int:
    """Convert ``YYYY-MM-DD`` to overflow-safe signed int64 UTC midnight nanoseconds."""
    return epoch_day_to_ns(iso_date_to_epoch_day(iso_str))


def us_session_open_avail_ts_ns(session_date_iso: str) -> int:
    """Exact US XNYS ``09:30 America/New_York`` open timestamp in UTC int64 nanoseconds.

    DST-aware and exact for pre-1970 negative epoch dates. Aligning both Mode A CBOE
    ``VIX.parquet`` (``16:00 ET`` on ``T``) and Mode B FRED ``VIXCLS_modeB.parquet``
    (``09:30 ET`` on ``T+1``) against ``09:30 ET`` yields a uniform ``T-1`` VIX close
    across the ``2023-12-29 -> 2024-01-02`` seam (consistent with CBOE's 16:15 ET close).
    """
    day_i = iso_date_to_epoch_day(session_date_iso)
    d = dt.date.fromisoformat(session_date_iso)
    base_ns = epoch_day_to_ns(day_i)
    local_dt = dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=NY_TZ)
    utc_off = local_dt.utcoffset()
    off_s = int(utc_off.total_seconds()) if utc_off is not None else -18000
    return base_ns + (9 * 3600 + 30 * 60 - off_s) * 1_000_000_000


def session_close_avail_ts_ns(market: str, session_date_iso: str) -> int:
    """Exact end-of-session availability timestamp in UTC int64 nanoseconds.

    - ``US``: ``16:00 America/New_York`` (DST-aware; matches ``D2/derived_indices``;
      handles pre-1970 negative epoch dates cleanly via exact integer arithmetic!).
    - ``CN``: ``15:00 Asia/Shanghai`` (``07:00 UTC`` fixed for post-1991 CN equities).
    - ``CRYPTO``: ``23:59:59 UTC`` on ``session_date``.
    """
    day_i = iso_date_to_epoch_day(session_date_iso)
    d = dt.date.fromisoformat(session_date_iso)
    base_ns = epoch_day_to_ns(day_i)
    if market == "US":
        local_dt = dt.datetime(d.year, d.month, d.day, 16, 0, 0, tzinfo=NY_TZ)
        utc_off = local_dt.utcoffset()
        off_s = int(utc_off.total_seconds()) if utc_off is not None else -18000
        return base_ns + (16 * 3600 - off_s) * 1_000_000_000
    if market == "CN":
        local_dt = dt.datetime(d.year, d.month, d.day, 15, 0, 0, tzinfo=SH_TZ)
        utc_off = local_dt.utcoffset()
        off_s = int(utc_off.total_seconds()) if utc_off is not None else 28800
        return base_ns + (15 * 3600 - off_s) * 1_000_000_000
    if market == "CRYPTO":
        return base_ns + (23 * 3600 + 59 * 60 + 59) * 1_000_000_000
    raise ValueError(f"Unsupported market for session close clock: {market!r}")


def compute_fred_series_avail_clock(obs_date: dt.date, cadence: str) -> tuple[dt.date, int]:
    """Compute strict publication availability ``(avail_date, avail_ts_ns)`` for FRED CSVs.

    - ``daily_t1``: strictly next XNYS open (``T+1``).
    - ``monthly_30d``: strictly next XNYS open after ``month_end(obs_date) + 30d`` (exact match
      with ``D2/macro_fred/{UNRATE,INDPRO,CPIAUCSL,PAYEMS,PCEPILFE,RSAFS,RSXFS}.parquet`` so
      ``2023-10-01 -> 2023-12-01`` [Mode A] and ``2023-11-01 -> 2024-01-02`` [Mode B]!).
    """
    if cadence == "daily_t1":
        av_d = next_us_trading_session(obs_date)
        return av_d, int(us_session_open_ns(av_d))
    if cadence == "monthly_30d":
        last_dom = calendar.monthrange(obs_date.year, obs_date.month)[1]
        anchor = dt.date(obs_date.year, obs_date.month, last_dom) + dt.timedelta(days=30)
        av_d = next_us_trading_session(anchor)
        return av_d, int(us_session_open_ns(av_d))
    raise ValueError(f"Unsupported FRED cadence: {cadence!r}")


def empty_ledger_table() -> pa.Table:
    """Return a 0-row Arrow Table matching ``CELL_LEDGER_SCHEMA``."""
    return pa.table({f.name: pa.array([], type=f.type) for f in CELL_LEDGER_SCHEMA})


def rows_to_ledger_table(rows: list[dict[str, Any]]) -> pa.Table:
    """Convert cell-repair record dicts into a strict ``CELL_LEDGER_SCHEMA`` Arrow Table."""
    if not rows:
        return empty_ledger_table()
    cols: dict[str, pa.Array] = {}
    for f in CELL_LEDGER_SCHEMA:
        cols[f.name] = pa.array([r[f.name] for r in rows], type=f.type)
    return pa.table(cols, schema=CELL_LEDGER_SCHEMA)


def compute_inode_disk_stats(
    root: Path,
    *,
    source_inodes: set[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute exact logical, standalone unique-inode, and newly-allocated bytes under ``root``."""
    seen: dict[tuple[int, int], int] = {}
    logical_bytes = 0
    n_files = 0
    n_symlinks = 0
    for dp, dns, fns in os.walk(root, followlinks=False):
        for dn in dns:
            if (Path(dp) / dn).is_symlink():
                n_symlinks += 1
        for fn in fns:
            p = Path(dp) / fn
            if p.is_symlink():
                n_symlinks += 1
                continue
            st = p.lstat()
            if stat.S_ISREG(st.st_mode):
                n_files += 1
                logical_bytes += int(st.st_size)
                seen.setdefault((int(st.st_dev), int(st.st_ino)), int(st.st_size))
    unique_bytes = sum(seen.values())
    if source_inodes is None:
        new_bytes = unique_bytes
    else:
        new_bytes = sum(sz for key, sz in seen.items() if key not in source_inodes)
    return {
        "n_regular_files": n_files,
        "n_unique_inodes": len(seen),
        "n_symlinks": n_symlinks,
        "logical_bytes": logical_bytes,
        "logical_gib": round(logical_bytes / (1024**3), 4),
        "standalone_unique_bytes": unique_bytes,
        "standalone_unique_gib": round(unique_bytes / (1024**3), 4),
        "newly_allocated_bytes": new_bytes,
        "newly_allocated_gib": round(new_bytes / (1024**3), 4),
    }


def collect_dir_inodes(dirs: Sequence[Path]) -> set[tuple[int, int]]:
    """Collect ``(st_dev, st_ino)`` keys of all regular files across ``dirs``."""
    out: set[tuple[int, int]] = set()
    for d in dirs:
        if not d.exists():
            continue
        for dp, _dns, fns in os.walk(d, followlinks=False):
            for fn in fns:
                p = Path(dp) / fn
                if p.is_symlink():
                    continue
                st = p.lstat()
                if stat.S_ISREG(st.st_mode):
                    out.add((int(st.st_dev), int(st.st_ino)))
    return out


# ---------------------------------------------------------------------------
# Part 1 — Forensic Audit, Strictly-Causal Repair & Hardlinking
# ---------------------------------------------------------------------------


def repair_ohlcv_parquet_table_causal(
    table: pa.Table,
    *,
    source_label: str,
    ohlc_cols: tuple[str, str, str, str] = ("open", "high", "low", "close"),
    vol_col: str | None = "volume",
    sym_col: str | None = None,
    ts_col: str | None = None,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Strictly-causal, bit-exact reversible structural OHLCV repair for an Arrow ``Table``.

    Reuses certified ``repair_ohlc_bar_causal`` with FIXED structural invariants ONLY
    (safe for both Mode A and Mode B holdout — zero threshold tuning on returns!).
    Repairs:
      - ``H < L``, ``L > min(O, C)``, ``H < max(O, C)``, corrupt open/close prints (clamped!)
      - ``price <= 0`` quote glitches (while preserving valid positive distress/bankruptcy closes)
      - ``partial-NaN`` and ``±Inf`` in OHLC
      - ``vol < 0`` (clamped to ``0.0``) or ``vol = ±Inf`` (set to ``NaN``)
    Records EVERY modified cell with exact IEEE-754 ``uint64`` (or ``uint32`` for float32) bits
    in ``CELL_LEDGER_SCHEMA`` so ``apply_inverse_parquet_ledger`` restores bit-exact bytes!
    """
    n = table.num_rows
    names = table.schema.names
    for c in ohlc_cols:
        if c not in names:
            raise ValueError(f"{source_label}: missing OHLC column {c!r}")
    if vol_col is not None and vol_col not in names:
        vol_col = None

    o_arr = table[ohlc_cols[0]].to_numpy(zero_copy_only=False)
    h_arr = table[ohlc_cols[1]].to_numpy(zero_copy_only=False)
    l_arr = table[ohlc_cols[2]].to_numpy(zero_copy_only=False)
    c_arr = table[ohlc_cols[3]].to_numpy(zero_copy_only=False)

    orig_dtypes = {
        ohlc_cols[0]: o_arr.dtype,
        ohlc_cols[1]: h_arr.dtype,
        ohlc_cols[2]: l_arr.dtype,
        ohlc_cols[3]: c_arr.dtype,
    }
    o_f = np.array(o_arr, dtype=np.float64, copy=True)
    h_f = np.array(h_arr, dtype=np.float64, copy=True)
    l_f = np.array(l_arr, dtype=np.float64, copy=True)
    c_f = np.array(c_arr, dtype=np.float64, copy=True)
    v_f = (
        np.array(table[vol_col].to_numpy(zero_copy_only=False), dtype=np.float64, copy=True)
        if vol_col is not None
        else None
    )

    # Vectorized BEFORE anomaly counts
    fo, fh, fl, fc = np.isfinite(o_f), np.isfinite(h_f), np.isfinite(l_f), np.isfinite(c_f)
    n_fin = fo.astype(np.int8) + fh.astype(np.int8) + fl.astype(np.int8) + fc.astype(np.int8)
    all_fin = n_fin == 4
    inf_ohlc = np.isinf(o_f) | np.isinf(h_f) | np.isinf(l_f) | np.isinf(c_f)
    partial_nan_m = (n_fin > 0) & (n_fin < 4)
    nonpos_m = all_fin & ((o_f <= 0.0) | (h_f <= 0.0) | (l_f <= 0.0) | (c_f <= 0.0))
    h_lt_l_m = all_fin & (h_f < l_f)
    l_gt_min_m = all_fin & (l_f > np.minimum(o_f, c_f))
    h_lt_max_m = all_fin & (h_f < np.maximum(o_f, c_f))
    bad_ohlc_m = inf_ohlc | partial_nan_m | nonpos_m | h_lt_l_m | l_gt_min_m | h_lt_max_m

    neg_vol_m = (np.isfinite(v_f) & (v_f < 0.0)) if v_f is not None else np.zeros(n, dtype=bool)
    inf_vol_m = np.isinf(v_f) if v_f is not None else np.zeros(n, dtype=bool)

    before_stats = {
        "rows": n,
        "h_lt_l": int(np.sum(h_lt_l_m)),
        "l_gt_min_oc": int(np.sum(l_gt_min_m)),
        "h_lt_max_oc": int(np.sum(h_lt_max_m)),
        "nonpos_price": int(np.sum(nonpos_m)),
        "partial_nan_ohlc": int(np.sum(partial_nan_m)),
        "inf_ohlc": int(np.sum(inf_ohlc)),
        "neg_vol": int(np.sum(neg_vol_m)),
        "inf_vol": int(np.sum(inf_vol_m)),
    }

    if not bool(np.any(bad_ohlc_m | neg_vol_m | inf_vol_m)):
        return (
            table,
            empty_ledger_table(),
            {
                "before": before_stats,
                "after": {k: (n if k == "rows" else 0) for k in before_stats},
                "bars_repaired": 0,
                "cells_modified": 0,
            },
        )

    syms = (
        table[sym_col].to_pylist()
        if (sym_col is not None and sym_col in names)
        else ["_SINGLE"] * n
    )
    ts_vals: list[int]
    if ts_col is not None and ts_col in names:
        fld_t = table.schema.field(ts_col).type
        if pa.types.is_int64(fld_t):
            ts_vals = [int(x) for x in table[ts_col].to_numpy(zero_copy_only=False)]
        elif pa.types.is_string(fld_t) or pa.types.is_large_string(fld_t):
            ts_vals = []
            for x in table[ts_col].to_pylist():
                if x is None:
                    ts_vals.append(0)
                else:
                    m_iso = _ISO_DATE_PREFIX_RE.match(str(x))
                    ts_vals.append(iso_date_to_utc_midnight_ns(m_iso.group(1)) if m_iso else 0)
        else:
            ts_vals = [0] * n
    else:
        ts_vals = [0] * n

    # Track strictly-causal previous valid repaired close per symbol in chronological order!
    order = (
        sorted(range(n), key=lambda i: ("" if syms[i] is None else str(syms[i]), ts_vals[i], i))
        if sym_col is not None
        else list(range(n))
    )
    prev_close: dict[str, float] = {}
    ledger_rows: list[dict[str, Any]] = []
    bars_repaired = 0

    o_out = np.array(o_arr, copy=True)
    h_out = np.array(h_arr, copy=True)
    l_out = np.array(l_arr, copy=True)
    c_out = np.array(c_arr, copy=True)
    out_arrays = [o_out, h_out, l_out, c_out]
    v_null_mask: np.ndarray | None = None
    v_is_int_arrow = False
    v_out: np.ndarray | None = None
    if vol_col is not None:
        v_fld_t = table.schema.field(vol_col).type
        v_is_int_arrow = bool(pa.types.is_integer(v_fld_t))
        if table[vol_col].null_count > 0:
            v_null_mask = np.array(
                table[vol_col].is_null().to_numpy(zero_copy_only=False), dtype=bool, copy=True
            )
        if v_is_int_arrow and v_null_mask is not None:
            v_filled = pc.fill_null(table[vol_col], pa.scalar(0, type=v_fld_t))
            v_out = np.array(v_filled.to_numpy(zero_copy_only=False), copy=True)
        else:
            v_out = np.array(table[vol_col].to_numpy(zero_copy_only=False), copy=True)

    for idx in order:
        sk = "" if syms[idx] is None else str(syms[idx])
        cp = prev_close.get(sk)
        if bad_ohlc_m[idx]:
            traded = True if v_f is None else bool(math.isfinite(v_f[idx]) and v_f[idx] > 0.0)
            no, nh, nl, nc, flags = repair_ohlc_bar_causal(
                o_f[idx], h_f[idx], l_f[idx], c_f[idx], cp, config=config, is_traded=traded
            )
            new_vals = (no, nh, nl, nc)
            raw_vals = (o_f[idx], h_f[idx], l_f[idx], c_f[idx])
            row_changed = False
            for ci, (cname, rv, nv) in enumerate(zip(ohlc_cols, raw_vals, new_vals, strict=True)):
                dtp = orig_dtypes[cname]
                if dtp == np.dtype(np.float32):
                    o_b = _f32_bits(np.float32(out_arrays[ci][idx]))
                    nv_cast = np.float32(nv)
                    n_b = _f32_bits(nv_cast)
                    vtype = "float32"
                else:
                    o_b = _f64_bits(float(rv))
                    nv_cast = np.float64(nv)
                    n_b = _f64_bits(float(nv_cast))
                    vtype = "float64"
                if o_b != n_b:
                    row_changed = True
                    out_arrays[ci][idx] = nv_cast
                    ledger_rows.append(
                        {
                            "source_file": source_label,
                            "entity_id": sk,
                            "col_idx": int(ci),
                            "row_idx": int(idx),
                            "ts_ns": int(ts_vals[idx]),
                            "field": cname,
                            "value_dtype": vtype,
                            "orig_value": float(rv),
                            "repaired_value": float(nv_cast),
                            "orig_bits_u64": int(o_b),
                            "repaired_bits_u64": int(n_b),
                            "orig_str": None,
                            "repaired_str": None,
                            "flag_code": int(flags),
                            "flag_names": format_flag_names(flags),
                        }
                    )
            if row_changed:
                bars_repaired += 1
            if math.isfinite(nc) and nc > 0.0:
                prev_close[sk] = float(nc)
        else:
            if math.isfinite(c_f[idx]) and c_f[idx] > 0.0:
                prev_close[sk] = float(c_f[idx])

        if v_out is not None and (neg_vol_m[idx] or inf_vol_m[idx]):
            if vol_col is None or v_f is None:
                raise RuntimeError(f"{source_label}: volume buffer missing during repair")
            nv_v = 0.0 if neg_vol_m[idx] else math.nan
            vdt = v_out.dtype
            if vdt == np.dtype(np.float32):
                o_b = _f32_bits(np.float32(v_out[idx]))
                nv_cast_v = np.float32(nv_v)
                n_b = _f32_bits(nv_cast_v)
                vtype = "float32"
            elif vdt.kind == "i":
                o_b = int(np.int64(v_out[idx]).view(np.uint64))
                nv_cast_v = vdt.type(0)
                n_b = int(np.int64(0).view(np.uint64))
                vtype = str(vdt)
            else:
                o_b = _f64_bits(float(v_f[idx]))
                nv_cast_v = np.float64(nv_v)
                n_b = _f64_bits(float(nv_cast_v))
                vtype = "float64"
            v_out[idx] = nv_cast_v
            flag_v = int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
            ledger_rows.append(
                {
                    "source_file": source_label,
                    "entity_id": sk,
                    "col_idx": 4,
                    "row_idx": int(idx),
                    "ts_ns": int(ts_vals[idx]),
                    "field": vol_col,
                    "value_dtype": vtype,
                    "orig_value": float(v_f[idx]),
                    "repaired_value": float(nv_cast_v),
                    "orig_bits_u64": int(o_b),
                    "repaired_bits_u64": int(n_b),
                    "orig_str": None,
                    "repaired_str": None,
                    "flag_code": flag_v,
                    "flag_names": format_flag_names(flag_v),
                }
            )

    new_cols: dict[str, pa.Array] = {}
    for fld in table.schema:
        nm = fld.name
        if nm in ohlc_cols:
            ci = ohlc_cols.index(nm)
            new_cols[nm] = pa.array(out_arrays[ci], type=fld.type)
        elif vol_col is not None and nm == vol_col and v_out is not None:
            if v_null_mask is not None:
                new_cols[nm] = pa.array(v_out, mask=v_null_mask, type=fld.type)
            else:
                new_cols[nm] = pa.array(v_out, type=fld.type)
        else:
            new_cols[nm] = table[nm].combine_chunks()
    rep_table = pa.table(new_cols, schema=table.schema)

    # Re-verify post-repair invariants
    ro = rep_table[ohlc_cols[0]].to_numpy(zero_copy_only=False).astype(np.float64)
    rh = rep_table[ohlc_cols[1]].to_numpy(zero_copy_only=False).astype(np.float64)
    rl = rep_table[ohlc_cols[2]].to_numpy(zero_copy_only=False).astype(np.float64)
    rc = rep_table[ohlc_cols[3]].to_numpy(zero_copy_only=False).astype(np.float64)
    rnf = (
        np.isfinite(ro).astype(np.int8)
        + np.isfinite(rh).astype(np.int8)
        + np.isfinite(rl).astype(np.int8)
        + np.isfinite(rc).astype(np.int8)
    )
    raf = rnf == 4
    rv_arr = (
        rep_table[vol_col].to_numpy(zero_copy_only=False).astype(np.float64)
        if vol_col is not None
        else None
    )
    after_stats = {
        "rows": n,
        "h_lt_l": int(np.sum(raf & (rh < rl))),
        "l_gt_min_oc": int(np.sum(raf & (rl > np.minimum(ro, rc)))),
        "h_lt_max_oc": int(np.sum(raf & (rh < np.maximum(ro, rc)))),
        "nonpos_price": int(np.sum(raf & ((ro <= 0.0) | (rh <= 0.0) | (rl <= 0.0) | (rc <= 0.0)))),
        "partial_nan_ohlc": int(np.sum((rnf > 0) & (rnf < 4))),
        "inf_ohlc": int(np.sum(np.isinf(ro) | np.isinf(rh) | np.isinf(rl) | np.isinf(rc))),
        "neg_vol": int(np.sum(np.isfinite(rv_arr) & (rv_arr < 0.0))) if rv_arr is not None else 0,
        "inf_vol": int(np.sum(np.isinf(rv_arr))) if rv_arr is not None else 0,
    }
    for k, v in after_stats.items():
        if k != "rows" and v != 0:
            raise RuntimeError(f"Post-repair invariant {k}={v} != 0 on {source_label}")

    return (
        rep_table,
        rows_to_ledger_table(ledger_rows),
        {
            "before": before_stats,
            "after": after_stats,
            "bars_repaired": bars_repaired,
            "cells_modified": len(ledger_rows),
        },
    )


def apply_inverse_parquet_ledger(
    repaired_table: pa.Table,
    ledger: pa.Table,
    *,
    source_label: str,
) -> pa.Table:
    """Restore bit-exact original Arrow ``Table`` columns using ``CELL_LEDGER_SCHEMA`` bits."""
    if ledger.num_rows == 0:
        return repaired_table
    mask = pc.equal(ledger["source_file"], pa.scalar(source_label, type=pa.large_string()))
    sub = ledger.filter(mask)
    if sub.num_rows == 0:
        return repaired_table
    col_bufs: dict[str, np.ndarray] = {}
    null_masks: dict[str, np.ndarray] = {}
    fields = sub["field"].to_pylist()
    ridxs = sub["row_idx"].to_numpy(zero_copy_only=False)
    dtypes = sub["value_dtype"].to_pylist()
    obits = sub["orig_bits_u64"].to_numpy(zero_copy_only=False)
    for fld, ridx, vdt, ob in zip(fields, ridxs, dtypes, obits, strict=True):
        if fld not in col_bufs:
            col = repaired_table[fld]
            ft = repaired_table.schema.field(fld).type
            if col.null_count > 0:
                null_masks[fld] = np.array(
                    col.is_null().to_numpy(zero_copy_only=False), dtype=bool, copy=True
                )
            if pa.types.is_integer(ft) and fld in null_masks:
                col_filled = pc.fill_null(col, pa.scalar(0, type=ft))
                col_bufs[fld] = np.array(col_filled.to_numpy(zero_copy_only=False), copy=True)
            else:
                col_bufs[fld] = np.array(col.to_numpy(zero_copy_only=False), copy=True)
        ri = int(ridx)
        if vdt == "float32":
            col_bufs[fld][ri] = _u32_to_f32(int(ob))
        elif vdt == "float64":
            col_bufs[fld][ri] = _u64_to_f64(int(ob))
        elif vdt.startswith("int"):
            col_bufs[fld][ri] = col_bufs[fld].dtype.type(np.uint64(int(ob)).view(np.int64).item())
        elif vdt.startswith("uint"):
            col_bufs[fld][ri] = col_bufs[fld].dtype.type(int(ob))
        else:
            raise ValueError(f"Unsupported ledger value_dtype {vdt!r} for {source_label}.{fld}")
        if fld in null_masks:
            null_masks[fld][ri] = False
    out_cols: dict[str, pa.Array] = {}
    for f in repaired_table.schema:
        if f.name in col_bufs:
            if f.name in null_masks:
                out_cols[f.name] = pa.array(col_bufs[f.name], mask=null_masks[f.name], type=f.type)
            else:
                out_cols[f.name] = pa.array(col_bufs[f.name], type=f.type)
        else:
            out_cols[f.name] = repaired_table[f.name].combine_chunks()
    return pa.table(out_cols, schema=repaired_table.schema)


def audit_and_purify_century_store(
    src_dir: Path,
    dst_dir: Path,
    *,
    market: str,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
) -> tuple[dict[str, Any], pa.Table]:
    """Full-scan audit, causal repair (if needed), and atomic hardlink of a century store."""
    man_path = src_dir / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    chunks = man["chunks"]
    sessions = man["sessions"]

    prev_day: int | None = None
    non_mono_days = 0
    dup_days = 0
    dup_day_aid = 0
    mode_b_days = 0
    neg_aid = 0
    rv_le0 = 0
    price_raw_le0 = 0
    vol_raw_lt0 = 0
    hm_invalid = 0
    nan_total = 0
    inf_total = 0
    row_sum = 0
    sess_sum = 0
    hardlinked_files = 0
    repaired_files = 0
    ledger_rows: list[dict[str, Any]] = []

    sess_by_chunk: dict[int, list[tuple[int, int, int]]] = {}
    for s_ci, s0, s1, sday in sessions:
        sess_by_chunk.setdefault(int(s_ci), []).append((int(s0), int(s1), int(sday)))

    # Hardlink manifest.json untouched
    atomic_hardlink(dst_dir / "manifest.json", man_path, sealed_root, forbidden_roots)
    hardlinked_files += 1

    for ci, cinfo in enumerate(chunks):
        c_name = str(cinfo["dir"])
        s_cd = src_dir / c_name
        d_cd = dst_dir / c_name

        days = np.load(s_cd / "day_int.npy", mmap_mode="r")
        aids = np.load(s_cd / "asset_ids.npy", mmap_mode="r").reshape(-1)
        row_sum += int(aids.shape[0])
        sess_sum += int(days.shape[0])
        neg_aid += int(np.sum(aids < 0))
        if days.size > 0:
            if int(np.max(days)) > MODE_A_MAX_EPOCH_DAY:
                mode_b_days += int(np.sum(days > MODE_A_MAX_EPOCH_DAY))
            diffs = np.diff(days)
            non_mono_days += int(np.sum(diffs < 0))
            dup_days += int(np.sum(diffs == 0))
            if prev_day is not None:
                if int(days[0]) < prev_day:
                    non_mono_days += 1
                elif int(days[0]) == prev_day:
                    dup_days += 1
            prev_day = int(days[-1])
        # Verify exact (day_int, asset_id) uniqueness per session
        aids_mem = np.asarray(aids)
        for s0, s1, _sday in sess_by_chunk.get(ci, ()):
            seg = aids_mem[s0:s1]
            if seg.size > 1 and np.unique(seg).size != seg.size:
                dup_day_aid += int(seg.size - np.unique(seg).size)

        for fp in sorted(s_cd.iterdir()):
            if not fp.is_file():
                continue
            if fp.suffix != ".npy":
                atomic_hardlink(d_cd / fp.name, fp, sealed_root, forbidden_roots)
                hardlinked_files += 1
                continue
            arr = np.load(fp, mmap_mode="r")
            needs_repair = False
            if arr.size > 0 and arr.dtype.kind == "f":
                nn = int(np.sum(np.isnan(arr)))
                ni = int(np.sum(np.isinf(arr)))
                nan_total += nn
                inf_total += ni
                if ni > 0:
                    needs_repair = True
                if fp.name == "realized_vol.npy":
                    c_rv = int(np.sum(np.isfinite(arr) & (arr <= 0.0)))
                    rv_le0 += c_rv
                    if c_rv > 0:
                        needs_repair = True
                elif fp.name == "price_raw.npy":
                    c_pr = int(np.sum(np.isfinite(arr) & (arr <= 0.0)))
                    price_raw_le0 += c_pr
                    if c_pr > 0:
                        needs_repair = True
                elif fp.name == "vol_raw.npy":
                    c_vr = int(np.sum(np.isfinite(arr) & (arr < 0.0)))
                    vol_raw_lt0 += c_vr
                    if c_vr > 0:
                        needs_repair = True
                elif fp.name == "horizon_mask.npy":
                    hm_invalid += int(np.sum(~np.isin(arr, [0.0, 1.0])))

            if not needs_repair:
                atomic_hardlink(d_cd / fp.name, fp, sealed_root, forbidden_roots)
                hardlinked_files += 1
            else:
                # Strictly causal cell repair (±Inf -> NaN, vol_raw < 0 -> 0, rv/price <= 0 -> NaN)
                buf = np.array(arr, copy=True)
                bad_pos = np.argwhere(
                    np.isinf(buf)
                    | (
                        (fp.name in ("realized_vol.npy", "price_raw.npy"))
                        & np.isfinite(buf)
                        & (buf <= 0.0)
                    )
                    | ((fp.name == "vol_raw.npy") & np.isfinite(buf) & (buf < 0.0))
                )
                src_lbl = f"century_purified/{market}/{c_name}/{fp.name}"
                for coord in bad_pos:
                    tcoord = tuple(int(x) for x in coord)
                    ov = float(buf[tcoord])
                    nv = (
                        0.0
                        if (fp.name == "vol_raw.npy" and math.isfinite(ov) and ov < 0.0)
                        else math.nan
                    )
                    if buf.dtype == np.dtype(np.float32):
                        ob = _f32_bits(np.float32(buf[tcoord]))
                        nvc = np.float32(nv)
                        nb = _f32_bits(nvc)
                        vdt = "float32"
                    else:
                        ob = _f64_bits(ov)
                        nvc = np.float64(nv)
                        nb = _f64_bits(float(nvc))
                        vdt = "float64"
                    buf[tcoord] = nvc
                    flg = int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED)
                    ledger_rows.append(
                        {
                            "source_file": src_lbl,
                            "entity_id": market,
                            "col_idx": int(tcoord[1]) if len(tcoord) > 1 else 0,
                            "row_idx": int(tcoord[0]),
                            "ts_ns": 0,
                            "field": fp.name,
                            "value_dtype": vdt,
                            "orig_value": ov,
                            "repaired_value": float(nvc),
                            "orig_bits_u64": int(ob),
                            "repaired_bits_u64": int(nb),
                            "orig_str": None,
                            "repaired_str": None,
                            "flag_code": flg,
                            "flag_names": format_flag_names(flg),
                        }
                    )
                bio = io.BytesIO()
                np.save(bio, buf)
                safe_write_bytes(d_cd / fp.name, bio.getvalue(), sealed_root, forbidden_roots)
                repaired_files += 1

    if (
        mode_b_days != 0
        or non_mono_days != 0
        or dup_days != 0
        or dup_day_aid != 0
        or neg_aid != 0
        or hm_invalid != 0
    ):
        raise RuntimeError(
            f"Century {market} structural invariant failure: mode_b_days={mode_b_days} "
            f"non_mono={non_mono_days} dup_days={dup_days} dup_day_aid={dup_day_aid} "
            f"neg_aid={neg_aid} hm_invalid={hm_invalid}"
        )

    summary = {
        "market": market,
        "schema": man.get("schema"),
        "n_chunks": len(chunks),
        "n_sessions": sess_sum,
        "n_rows": row_sum,
        "first_day": int(man["first_day"]),
        "last_day": int(man["last_day"]),
        "min_date": epoch_day_to_iso(int(man["first_day"])),
        "max_date": epoch_day_to_iso(int(man["last_day"])),
        "before": {
            "non_mono_days": non_mono_days,
            "dup_days": dup_days,
            "dup_day_asset_pairs": dup_day_aid,
            "mode_b_days": mode_b_days,
            "neg_asset_ids": neg_aid,
            "nan_cells": nan_total,
            "inf_cells": inf_total,
            "realized_vol_le0": rv_le0,
            "price_raw_le0": price_raw_le0,
            "vol_raw_lt0": vol_raw_lt0,
            "horizon_mask_invalid": hm_invalid,
        },
        "after": {
            "non_mono_days": 0,
            "dup_days": 0,
            "dup_day_asset_pairs": 0,
            "mode_b_days": 0,
            "neg_asset_ids": neg_aid,
            "inf_cells": 0,
            "realized_vol_le0": 0,
            "price_raw_le0": 0,
            "vol_raw_lt0": 0,
        },
        "hardlinked_files": hardlinked_files,
        "repaired_files": repaired_files,
        "cells_repaired": len(ledger_rows),
    }
    return summary, rows_to_ledger_table(ledger_rows)


def _stream_audit_large_ohlcv_parquet(path: Path) -> dict[str, Any]:
    """Low-RAM streamed structural audit for multi-million-row OHLCV Parquets (e.g. CN 1m 47.2M)."""
    pf = pq.ParquetFile(path)
    cols = pf.schema_arrow.names
    has_ohlc = all(c in cols for c in ("open", "high", "low", "close"))
    vol_col = "volume" if "volume" in cols else None
    t_col = (
        "timestamp_utc"
        if "timestamp_utc" in cols
        else ("bar_start_utc" if "bar_start_utc" in cols else None)
    )
    fcols = [f.name for f in pf.schema_arrow if pa.types.is_floating(f.type)]
    read_cols = list(
        dict.fromkeys(
            [
                *fcols,
                *(["ticker"] if "ticker" in cols else []),
                *(["session_date"] if "session_date" in cols else []),
                *([t_col] if t_col else []),
            ]
        )
    )
    h_lt_l = l_gt_min = h_lt_max = nonpos = partial_nan = inf_cnt = nan_cnt = neg_vol = 0
    null_sym = empty_sym = dups = non_mono = pre2024 = 0
    min_sd: str | None = None
    max_sd: str | None = None
    prev_tk: str | None = None
    prev_ts: int | None = None
    seen_tks: set[str] = set()
    tk_revisits = 0

    for batch in pf.iter_batches(batch_size=1_000_000, columns=read_cols):
        for fc in fcols:
            a = batch[fc].to_numpy(zero_copy_only=False)
            nan_cnt += int(np.sum(np.isnan(a)))
            inf_cnt += int(np.sum(np.isinf(a)))
        if has_ohlc:
            o = batch["open"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            h = batch["high"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            lo = batch["low"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            c = batch["close"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            nf = (
                np.isfinite(o).astype(np.int8)
                + np.isfinite(h).astype(np.int8)
                + np.isfinite(lo).astype(np.int8)
                + np.isfinite(c).astype(np.int8)
            )
            partial_nan += int(np.sum((nf > 0) & (nf < 4)))
            af = nf == 4
            if np.any(af):
                of, hf, lf, cf = o[af], h[af], lo[af], c[af]
                nonpos += int(np.sum((of <= 0.0) | (hf <= 0.0) | (lf <= 0.0) | (cf <= 0.0)))
                h_lt_l += int(np.sum(hf < lf))
                l_gt_min += int(np.sum(lf > np.minimum(of, cf)))
                h_lt_max += int(np.sum(hf < np.maximum(of, cf)))
        if vol_col:
            v = batch[vol_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            neg_vol += int(np.sum(np.isfinite(v) & (v < 0.0)))
        if "session_date" in read_cols:
            sd = batch["session_date"].cast(pa.large_string())
            mn = pc.min(sd).as_py()
            mx = pc.max(sd).as_py()
            if mn is not None:
                min_sd = mn if min_sd is None else min(min_sd, mn)
            if mx is not None:
                max_sd = mx if max_sd is None else max(max_sd, mx)
            pr = pc.sum(pc.less(sd, pa.scalar("2024", type=pa.large_string()))).as_py()
            if pr:
                pre2024 += int(pr)
        if "ticker" in read_cols:
            tka = batch["ticker"]
            null_sym += int(tka.null_count)
            em = pc.sum(
                pc.equal(tka.cast(pa.large_string()), pa.scalar("", type=pa.large_string()))
            ).as_py()
            if em:
                empty_sym += int(em)
            if t_col:
                tks = tka.to_numpy(zero_copy_only=False)
                ts = batch[t_col].cast(pa.int64()).to_numpy(zero_copy_only=False)
                if len(tks) > 0:
                    same = tks[1:] == tks[:-1]
                    dt_v = ts[1:] - ts[:-1]
                    dups += int(np.sum(same & (dt_v == 0)))
                    non_mono += int(np.sum(same & (dt_v < 0)))
                    if prev_tk is not None and prev_ts is not None:
                        if tks[0] == prev_tk:
                            if ts[0] == prev_ts:
                                dups += 1
                            elif ts[0] < prev_ts:
                                non_mono += 1
                        else:
                            if tks[0] in seen_tks:
                                tk_revisits += 1
                            seen_tks.add(prev_tk)
                    for ci in np.flatnonzero(~same):
                        seen_tks.add(str(tks[ci]))
                        if str(tks[ci + 1]) in seen_tks:
                            tk_revisits += 1
                    prev_tk = str(tks[-1])
                    prev_ts = int(ts[-1])
    if prev_tk is not None:
        seen_tks.add(prev_tk)
    return {
        "rows": int(pf.metadata.num_rows),
        "bytes": int(path.stat().st_size),
        "min_date": min_sd,
        "max_date": max_sd,
        "h_lt_l": h_lt_l,
        "l_gt_min_oc": l_gt_min,
        "h_lt_max_oc": h_lt_max,
        "nonpos_price": nonpos,
        "partial_nan_ohlc": partial_nan,
        "nan_float_cells": nan_cnt,
        "inf_float_cells": inf_cnt,
        "neg_vol": neg_vol,
        "null_sym": null_sym,
        "empty_sym": empty_sym,
        "dup_sym_ts": dups,
        "non_mono_sym_ts": non_mono,
        "ticker_revisits": tk_revisits,
        "pre_2024_effective_rows": pre2024,
        "repaired": False,
        "cells_repaired": 0,
    }


def _extract_parquet_date_span(
    table: pa.Table,
) -> tuple[str | None, str | None, str | None, int, int]:
    """Return ``(primary_col, min_str, max_str, pre_2024_primary_rows, pre_2024_pub_utc_rows)``."""
    cols = table.schema.names
    # Availability / effective date takes precedence for Mode B firewall check
    primary = next(
        (
            c
            for c in (
                "effective_session_date",
                "avail_date",
                "as_of_date",
                "bar_end_date",
                "session_date",
                "date",
                "month",
                "last_date",
                "year",
            )
            if c in cols
        ),
        None,
    )
    mn_s = mx_s = None
    pre_primary = 0
    if primary is not None and table.num_rows > 0:
        arr = table[primary].cast(pa.large_string())
        mn_v = pc.min(arr).as_py()
        mx_v = pc.max(arr).as_py()
        mn_s = str(mn_v)[:10] if mn_v is not None else None
        mx_s = str(mx_v)[:10] if mx_v is not None else None
        cnt = pc.sum(pc.less(arr, pa.scalar("2024", type=pa.large_string()))).as_py()
        pre_primary = int(cnt) if cnt else 0
    pre_pub_utc = 0
    if "timestamp_utc" in cols and table.num_rows > 0:
        ts_arr = table["timestamp_utc"]
        ts_t = ts_arr.type
        if pa.types.is_timestamp(ts_t):
            unit = ts_t.unit
            scale = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
            cutoff_u = (SEAL_CUTOFF_TS_NS // 10**9) * scale
            c_utc = pc.sum(
                pc.less(ts_arr.cast(pa.int64()), pa.scalar(cutoff_u, type=pa.int64()))
            ).as_py()
            pre_pub_utc = int(c_utc) if c_utc else 0
    return primary, mn_s, mx_s, pre_primary, pre_pub_utc


def audit_and_purify_holdout_2024(
    base_dir: Path,
    dst_root: Path,
    *,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> tuple[dict[str, Any], pa.Table]:
    """Forensic audit + strictly structural repair + inode-dedup hardlink of all 3 holdout dirs."""
    targets = (
        ("continuo", base_dir / "dataset_v11_holdout_2024_continuo"),
        ("moderno", base_dir / "dataset_v11_holdout_2024_moderno"),
        ("crypto", base_dir / "dataset_v11_holdout_2024_crypto"),
    )
    audited_by_inode: dict[tuple[int, int], tuple[dict[str, Any], Path]] = {}
    ledgers: list[pa.Table] = []
    per_dir: dict[str, Any] = {}
    all_unique_records: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    total_repaired_cells = 0

    for label, sroot in targets:
        droot = dst_root / label
        files = sorted(p for p in sroot.rglob("*") if p.is_file() or p.is_symlink())
        dir_min: str | None = None
        dir_max: str | None = None
        dir_rows = 0
        dir_files = 0
        dir_repaired = 0
        dir_shared_ino = 0
        for sp in files:
            if sp.is_symlink():
                raise ValueError(f"Unexpected symlink inside raw holdout source: {sp}")
            rel = sp.relative_to(sroot).as_posix()
            dp = droot / rel
            st = sp.lstat()
            ikey = (int(st.st_dev), int(st.st_ino))
            dir_files += 1

            if ikey in audited_by_inode:
                rec_prev, canon_dst = audited_by_inode[ikey]
                atomic_hardlink(dp, canon_dst, sealed_root, forbidden_roots)
                dir_shared_ino += 1
                dir_rows += int(rec_prev.get("rows", 0))
                if rec_prev.get("min_date"):
                    dir_min = (
                        rec_prev["min_date"]
                        if dir_min is None
                        else min(dir_min, rec_prev["min_date"])
                    )
                if rec_prev.get("max_date"):
                    dir_max = (
                        rec_prev["max_date"]
                        if dir_max is None
                        else max(dir_max, rec_prev["max_date"])
                    )
                continue

            if sp.suffix != ".parquet":
                atomic_hardlink(dp, sp, sealed_root, forbidden_roots)
                rec = {
                    "rel_path": f"{label}/{rel}",
                    "kind": "metadata_or_log",
                    "bytes": int(st.st_size),
                    "rows": 0,
                }
                audited_by_inode[ikey] = (rec, dp)
                continue

            pf = pq.ParquetFile(sp)
            if pf.metadata.num_rows > 2_000_000:
                rec = _stream_audit_large_ohlcv_parquet(sp)
                rec["rel_path"] = f"{label}/{rel}"
                if any(
                    rec[k] != 0
                    for k in (
                        "h_lt_l",
                        "l_gt_min_oc",
                        "h_lt_max_oc",
                        "nonpos_price",
                        "partial_nan_ohlc",
                        "inf_float_cells",
                        "neg_vol",
                        "dup_sym_ts",
                        "non_mono_sym_ts",
                        "pre_2024_effective_rows",
                    )
                ):
                    raise RuntimeError(f"Large holdout parquet has unexpected anomaly: {rec}")
                atomic_hardlink(dp, sp, sealed_root, forbidden_roots)
                audited_by_inode[ikey] = (rec, dp)
                all_unique_records.append(rec)
            else:
                tbl = pq.read_table(sp)
                cols = tbl.schema.names
                primary_dc, mn_d, mx_d, pre_eff, pre_utc = _extract_parquet_date_span(tbl)
                if pre_eff != 0:
                    raise RuntimeError(
                        f"Mode B leak in holdout {label}/{rel}: {primary_dc}<2024 ({pre_eff} rows)"
                    )
                sym_c = next((c for c in ("ticker", "symbol", "stock") if c in cols), None)
                null_sym = int(tbl[sym_c].null_count) if sym_c else 0
                empty_sym = 0
                na_lit_sym = 0
                if sym_c and (
                    pa.types.is_string(tbl.schema.field(sym_c).type)
                    or pa.types.is_large_string(tbl.schema.field(sym_c).type)
                ):
                    sa = tbl[sym_c].cast(pa.large_string())
                    c_em = pc.sum(pc.equal(sa, pa.scalar("", type=pa.large_string()))).as_py()
                    empty_sym = int(c_em) if c_em else 0
                    c_na = pc.sum(
                        pc.is_in(
                            sa,
                            value_set=pa.array(
                                ["NA", "NULL", "N/A", "NaN", "nan", "None"], type=pa.large_string()
                            ),
                        )
                    ).as_py()
                    na_lit_sym = int(c_na) if c_na else 0

                # Check duplicate keys on OHLCV tables
                dup_key = 0
                non_mono = 0
                has_ohlc = all(c in cols for c in ("open", "high", "low", "close"))
                has_rth = all(
                    c in cols
                    for c in ("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close")
                )
                ts_c = (
                    "bar_start_ts_ms"
                    if "bar_start_ts_ms" in cols
                    else (
                        "bar_idx"
                        if "bar_idx" in cols
                        else ("session_date" if "session_date" in cols else None)
                    )
                )
                if sym_c and (has_ohlc or has_rth) and ts_c:
                    kcols = (
                        [sym_c, "session_date", "bar_idx"]
                        if ts_c == "bar_idx" and "session_date" in cols
                        else [sym_c, ts_c]
                    )
                    kdf = tbl.select(kcols).to_pandas()
                    dup_key = int(kdf.duplicated().sum())
                    for _, grp in kdf.groupby(sym_c, sort=False):
                        sub_cols = kcols[1:]
                        if len(sub_cols) == 1:
                            if not grp[sub_cols[0]].is_monotonic_increasing:
                                non_mono += 1
                        else:
                            if not grp[sub_cols].equals(grp[sub_cols].sort_values(sub_cols)):
                                non_mono += 1

                # Repair OHLCV if needed (structural only, fixed config!)
                cur_tbl = tbl
                file_cells_rep = 0
                ohlc_before = {
                    "h_lt_l": 0,
                    "l_gt_min_oc": 0,
                    "h_lt_max_oc": 0,
                    "nonpos_price": 0,
                    "partial_nan_ohlc": 0,
                    "inf_ohlc": 0,
                    "neg_vol": 0,
                }
                ohlc_after = {k: 0 for k in ohlc_before}
                if has_ohlc:
                    cur_tbl, led1, st1 = repair_ohlcv_parquet_table_causal(
                        cur_tbl,
                        source_label=f"holdout_2024_purified/{label}/{rel}",
                        ohlc_cols=("open", "high", "low", "close"),
                        vol_col="volume" if "volume" in cols else None,
                        sym_col=sym_c,
                        ts_col=ts_c,
                        config=config,
                    )
                    for k in ohlc_before:
                        ohlc_before[k] += int(st1["before"][k])
                        ohlc_after[k] += int(st1["after"][k])
                    if led1.num_rows > 0:
                        ledgers.append(led1)
                        file_cells_rep += led1.num_rows
                if has_rth:
                    cur_tbl, led2, st2 = repair_ohlcv_parquet_table_causal(
                        cur_tbl,
                        source_label=f"holdout_2024_purified/{label}/{rel}#raw_rth",
                        ohlc_cols=("raw_rth_open", "raw_rth_high", "raw_rth_low", "raw_rth_close"),
                        vol_col="raw_rth_volume" if "raw_rth_volume" in cols else None,
                        sym_col=sym_c,
                        ts_col=ts_c,
                        config=config,
                    )
                    for k in ohlc_before:
                        ohlc_before[k] += int(st2["before"][k])
                        ohlc_after[k] += int(st2["after"][k])
                    if led2.num_rows > 0:
                        ledgers.append(led2)
                        file_cells_rep += led2.num_rows

                # Also check IEEE ±Inf across non-OHLC float columns
                inf_other = 0
                for fld in cur_tbl.schema:
                    if pa.types.is_floating(fld.type):
                        inf_other += int(
                            np.sum(np.isinf(cur_tbl[fld.name].to_numpy(zero_copy_only=False)))
                        )
                if inf_other != 0:
                    raise RuntimeError(f"Unexpected ±Inf ({inf_other}) in holdout {label}/{rel}")

                if file_cells_rep > 0:
                    safe_write_parquet(dp, cur_tbl, sealed_root, forbidden_roots)
                    dir_repaired += 1
                    total_repaired_cells += file_cells_rep
                else:
                    atomic_hardlink(dp, sp, sealed_root, forbidden_roots)

                q_tag = None
                if (
                    sp.name in QUARANTINE_EMPTY_TEXT_FILES
                    and empty_sym == tbl.num_rows
                    and tbl.num_rows > 0
                ):
                    q_tag = "QUARANTINE_EMPTY_TEXT_ARTIFACT"
                    quarantined.append(
                        {
                            "rel_path": f"{label}/{rel}",
                            "rows": int(tbl.num_rows),
                            "tag": q_tag,
                            "reason": (
                                "100% of rows have empty stock=='', title=='', text=='', "
                                "lexicon_sentiment==0.0"
                            ),
                        }
                    )
                rec = {
                    "rel_path": f"{label}/{rel}",
                    "rows": int(tbl.num_rows),
                    "bytes": int(st.st_size),
                    "primary_date_col": primary_dc,
                    "min_date": mn_d,
                    "max_date": mx_d,
                    "pre_2024_effective_rows": pre_eff,
                    "pre_2024_pub_utc_rolled_to_2024_session": pre_utc,
                    **ohlc_before,
                    "after_counts": {
                        **ohlc_after,
                        "inf_float_cells": inf_other,
                        "null_sym": null_sym,
                        "dup_sym_ts": dup_key,
                        "non_mono_sym_ts": non_mono,
                        "pre_2024_effective_rows": pre_eff,
                    },
                    "inf_float_cells": inf_other,
                    "null_sym": null_sym,
                    "empty_sym": empty_sym,
                    "na_lit_sym": na_lit_sym,
                    "dup_sym_ts": dup_key,
                    "non_mono_sym_ts": non_mono,
                    "repaired": file_cells_rep > 0,
                    "cells_repaired": file_cells_rep,
                    "quarantine_tag": q_tag,
                }
                audited_by_inode[ikey] = (rec, dp)
                all_unique_records.append(rec)

            dir_rows += int(rec["rows"])
            if rec.get("min_date"):
                dir_min = rec["min_date"] if dir_min is None else min(dir_min, rec["min_date"])
            if rec.get("max_date"):
                dir_max = rec["max_date"] if dir_max is None else max(dir_max, rec["max_date"])

        per_dir[label] = {
            "source_dir": str(sroot),
            "n_files": dir_files,
            "n_shared_hardlink_inodes_from_earlier_dir": dir_shared_ino,
            "total_parquet_rows": dir_rows,
            "min_date": dir_min,
            "max_date": dir_max,
            "repaired_files": dir_repaired,
        }

    pub_utc_roll_notes = [
        {
            "rel_path": r["rel_path"],
            "pre_2024_pub_utc_rows": r["pre_2024_pub_utc_rolled_to_2024_session"],
            "min_effective_date": r["min_date"],
        }
        for r in all_unique_records
        if r.get("pre_2024_pub_utc_rolled_to_2024_session", 0) > 0
    ]
    agg_before = {
        k: sum(int(r.get(k, 0)) for r in all_unique_records)
        for k in (
            "h_lt_l",
            "l_gt_min_oc",
            "h_lt_max_oc",
            "nonpos_price",
            "partial_nan_ohlc",
            "inf_float_cells",
            "neg_vol",
            "null_sym",
            "dup_sym_ts",
            "non_mono_sym_ts",
            "pre_2024_effective_rows",
        )
    }
    agg_after = {
        k: sum(int(r.get("after_counts", {}).get(k, r.get(k, 0))) for r in all_unique_records)
        for k in agg_before
    }
    ledger_tbl = pa.concat_tables(ledgers) if ledgers else empty_ledger_table()
    audit = {
        "n_unique_parquets_audited": len(all_unique_records),
        "total_unique_parquet_rows": sum(int(r["rows"]) for r in all_unique_records),
        "per_directory": per_dir,
        "aggregate_before": agg_before,
        "aggregate_after": agg_after,
        "total_cells_repaired": total_repaired_cells,
        "quarantined_files": quarantined,
        "pub_utc_2023_rolled_to_2024_effective_session": pub_utc_roll_notes,
        "files": all_unique_records,
    }
    return audit, ledger_tbl


def audit_and_hardlink_extra_1m(
    clean_dir: Path,
    dst_root: Path,
    *,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
) -> dict[str, Any]:
    """Audit and atomically hardlink the 5 unlinked rescued per-asset 1m Parquets."""
    src_root = clean_dir / "intraday_1m_rescued"
    records: list[dict[str, Any]] = []
    for rel, mode_name in EXTRA_1M_REL_PATHS:
        sp = src_root / rel
        if not sp.is_file():
            raise FileNotFoundError(f"Missing extra rescued 1m parquet: {sp}")
        t = pq.read_table(sp)
        av = t["avail_ts_ns"].to_numpy(zero_copy_only=False)
        is_a = mode_name == "MODE_A_PRE2024"
        leak = int(np.sum(av >= SEAL_CUTOFF_TS_NS)) if is_a else int(np.sum(av < SEAL_CUTOFF_TS_NS))
        if leak != 0:
            raise RuntimeError(f"Mode firewall leak ({leak}) in extra 1m parquet {rel}")
        infs = sum(
            int(np.sum(np.isinf(t[f.name].to_numpy(zero_copy_only=False))))
            for f in t.schema
            if pa.types.is_floating(f.type)
        )
        so = t["sess_open"].to_numpy(zero_copy_only=False).astype(np.float64)
        sh = t["sess_high"].to_numpy(zero_copy_only=False).astype(np.float64)
        sl = t["sess_low"].to_numpy(zero_copy_only=False).astype(np.float64)
        fin = np.isfinite(so) & np.isfinite(sh) & np.isfinite(sl)
        ohl_inv = int(np.sum((sh[fin] < sl[fin]) | (sl[fin] > so[fin]) | (sh[fin] < so[fin])))
        le0 = int(np.sum((so[fin] <= 0.0) | (sh[fin] <= 0.0) | (sl[fin] <= 0.0)))
        null_tk = int(t["ticker"].null_count)
        pk_dups = int(t.select(["asset_uid", "session_epoch_day"]).to_pandas().duplicated().sum())
        if infs or ohl_inv or le0 or null_tk or pk_dups:
            raise RuntimeError(
                f"Anomaly in extra 1m parquet {rel}: inf={infs} ohl_inv={ohl_inv} "
                f"le0={le0} null_tk={null_tk} pk_dups={pk_dups}"
            )
        ep = t["session_epoch_day"].to_numpy(zero_copy_only=False)
        dp = dst_root / rel
        atomic_hardlink(dp, sp, sealed_root, forbidden_roots)
        records.append(
            {
                "rel_path": f"intraday_1m_extra/{rel}",
                "data_mode": mode_name,
                "rows": int(t.num_rows),
                "bytes": int(sp.stat().st_size),
                "min_date": epoch_day_to_iso(int(ep.min())),
                "max_date": epoch_day_to_iso(int(ep.max())),
                "min_avail_ts_ns": int(av.min()),
                "max_avail_ts_ns": int(av.max()),
                "anomalies": 0,
            }
        )
    return {
        "n_files": len(records),
        "total_rows": sum(r["rows"] for r in records),
        "total_bytes": sum(r["bytes"] for r in records),
        "files": records,
    }


def build_external_modalities_inventory_readonly(base_dir: Path) -> dict[str, Any]:
    """Read-only metadata catalog of ``external_v14/`` & ``external_v13/`` (zero cloning)."""
    modality_map = {
        "binance_derivs": "crypto_derivatives",
        "cn_cninfo_disclosures": "cn_corporate_filings_text",
        "cn_eastmoney_reports": "cn_broker_research_text",
        "cn_news_chfinann_dojo": "cn_financial_news_text",
        "cn_pit_carry": "cn_pit_fundamentals",
        "edgar_xbrl_carry": "us_sec_edgar_xbrl_fundamentals",
        "factors_aqr": "academic_factors_aqr",
        "factors_jkp": "academic_factors_jkp",
        "factors_kf": "academic_factors_ken_french",
        "factors_oap": "academic_factors_open_asset_pricing",
        "macros_alfred_pit": "us_macro_alfred_vintages",
        "macros_cboe": "us_volatility_cboe",
        "macros_cn": "cn_macro_series",
        "macros_eastmoney": "cn_corporate_actions_eastmoney",
        "macros_fred": "us_macro_fred_63",
        "macros_philfed_rtdsm": "us_macro_philfed_realtime_vintages",
        "us_earnings_calls": "us_earnings_call_transcripts_text",
        "us_fomc": "us_fomc_speeches_minutes_text",
        "us_gdelt_1979_2013": "global_gdelt_news_1979_2013",
        "us_news_benzinga": "us_news_benzinga_text",
        "us_sec_8k": "us_sec_8k_filings_text",
        "baostock": "cn_equities_daily_raw_baostock",
        "binance_vision": "crypto_spot_raw_binance_vision",
        "finmultitime": "multitimeframe_ohlcv_news_finmultitime",
        "us_delisted": "us_delisted_equities_survivorship_free",
    }
    inv: dict[str, Any] = {
        "policy": "READ_ONLY_METADATA_INDEX_ZERO_CLONING",
        "created_utc": dt.datetime.now(dt.UTC).isoformat(),
        "roots": {},
    }
    for root_name in ("external_v14", "external_v13"):
        rp = base_dir / root_name
        if not rp.exists():
            inv["roots"][root_name] = {"exists": False}
            continue
        subs: list[dict[str, Any]] = []
        root_bytes = 0
        root_files = 0
        for child in sorted(rp.iterdir()):
            if not child.is_dir():
                st = child.lstat()
                if stat.S_ISREG(st.st_mode):
                    root_bytes += int(st.st_size)
                    root_files += 1
                continue
            nf = 0
            npq = 0
            nb = 0
            for dp, _dns, fns in os.walk(child, followlinks=False):
                for fn in fns:
                    fp = Path(dp) / fn
                    st = fp.lstat()
                    if stat.S_ISREG(st.st_mode):
                        nf += 1
                        nb += int(st.st_size)
                        if fn.endswith(".parquet"):
                            npq += 1
            root_bytes += nb
            root_files += nf
            subs.append(
                {
                    "subdir": child.name,
                    "modality": modality_map.get(child.name, "metadata_or_logs"),
                    "n_files": nf,
                    "n_parquets": npq,
                    "bytes": nb,
                    "mib": round(nb / (1024**2), 2),
                }
            )
        inv["roots"][root_name] = {
            "exists": True,
            "path": str(rp),
            "total_files": root_files,
            "total_bytes": root_bytes,
            "total_gib": round(root_bytes / (1024**3), 3),
            "subdirectories": subs,
        }
    return inv


# ---------------------------------------------------------------------------
# Live Public FRED Mode B (>= 2024-01-01T00:00:00Z ONLY!) CSV Harvest
# ---------------------------------------------------------------------------


def parse_fred_csv_mode_b(
    csv_bytes: bytes,
    *,
    series_id: str,
    cadence: str,
    retrieved_at_ts_ns: int,
) -> pa.Table:
    """Parse raw public FRED CSV bytes and filter STRICTLY to ``avail_ts_ns >= SEAL_CUTOFF_TS_NS``.

    Zero Mode A rows (``< 2024-01-01T00:00:00Z``) are ever emitted!
    """
    raw_sha = hashlib.sha256(csv_bytes).hexdigest()
    text = csv_bytes.decode("utf-8", errors="strict")
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None or len(header) < 2:
        raise ValueError(f"Malformed FRED CSV header for {series_id}: {header!r}")

    obs_dates: list[str] = []
    avail_dates: list[str] = []
    obs_ns_list: list[int] = []
    avail_ns_list: list[int] = []
    vals: list[float] = []

    seen_obs: set[str] = set()
    for row in reader:
        if len(row) < 2:
            continue
        ds = row[0].strip()
        vs = row[1].strip()
        if not ds or not vs or vs == ".":
            continue
        val = float(vs)
        if not math.isfinite(val):
            continue
        od = dt.date.fromisoformat(ds)
        od_iso = od.isoformat()
        if od_iso in seen_obs:
            continue
        av_d, av_ns = compute_fred_series_avail_clock(od, cadence)
        if av_ns < SEAL_CUTOFF_TS_NS:
            continue
        seen_obs.add(od_iso)
        obs_dates.append(od_iso)
        avail_dates.append(av_d.isoformat())
        obs_ns_list.append(epoch_day_to_ns((od - EPOCH_1970).days))
        avail_ns_list.append(int(av_ns))
        vals.append(val)

    # Sort deterministically by (obs_ts_ns, avail_ts_ns)
    order = sorted(range(len(obs_dates)), key=lambda i: (obs_ns_list[i], avail_ns_list[i]))
    n = len(order)
    prec = (
        "DATE_ONLY_SHIFTED_T_PLUS_1_XNYS"
        if cadence == "daily_t1"
        else "MONTHLY_CONSERVATIVE_ME_PLUS_30D_XNYS"
    )
    prov = (
        "LIVE_PUBLIC_FRED_CSV_MODE_B_STRICT_PIT"
        if cadence == "daily_t1"
        else "LIVE_PUBLIC_FRED_CSV_MODE_B_REVISED_LEVEL_CONSERVATIVE_LAG"
    )
    return pa.table(
        {
            "series_id": pa.array([series_id] * n, type=pa.large_string()),
            "obs_date": pa.array([obs_dates[i] for i in order], type=pa.large_string()),
            "avail_date": pa.array([avail_dates[i] for i in order], type=pa.large_string()),
            "obs_ts_ns": pa.array([obs_ns_list[i] for i in order], type=pa.int64()),
            "avail_ts_ns": pa.array([avail_ns_list[i] for i in order], type=pa.int64()),
            "retrieved_at_ts_ns": pa.array([int(retrieved_at_ts_ns)] * n, type=pa.int64()),
            "value": pa.array([vals[i] for i in order], type=pa.float64()),
            "timestamp_precision": pa.array([prec] * n, type=pa.large_string()),
            "vintage_provenance": pa.array([prov] * n, type=pa.large_string()),
            "is_strict_pit_eligible": pa.array([cadence == "daily_t1"] * n, type=pa.bool_()),
            "raw_csv_sha256": pa.array([raw_sha] * n, type=pa.large_string()),
        },
        schema=FRED_MODE_B_SCHEMA,
    )


def derive_moodys_spread_mode_b(dbaa_tbl: pa.Table, daaa_tbl: pa.Table) -> pa.Table:
    """Derive exact FP64 Moody's ``DBAA - DAAA`` Mode B spread matching ``MOODYS_SPREAD_SCHEMA``."""
    daaa_map: dict[str, tuple[int, str, float]] = {}
    for od, ad, ans, v in zip(
        daaa_tbl["obs_date"].to_pylist(),
        daaa_tbl["avail_date"].to_pylist(),
        daaa_tbl["avail_ts_ns"].to_numpy(zero_copy_only=False),
        daaa_tbl["value"].to_numpy(zero_copy_only=False),
        strict=True,
    ):
        daaa_map[str(od)] = (int(ans), str(ad), float(v))

    obs_d, av_d, obs_ns, av_ns, baa_v, aaa_v, spr_v = [], [], [], [], [], [], []
    for od, ad, ons, ans, bv in zip(
        dbaa_tbl["obs_date"].to_pylist(),
        dbaa_tbl["avail_date"].to_pylist(),
        dbaa_tbl["obs_ts_ns"].to_numpy(zero_copy_only=False),
        dbaa_tbl["avail_ts_ns"].to_numpy(zero_copy_only=False),
        dbaa_tbl["value"].to_numpy(zero_copy_only=False),
        strict=True,
    ):
        ods = str(od)
        hit = daaa_map.get(ods)
        if hit is None:
            continue
        a_ans, a_ad, av = hit
        if int(ans) >= a_ans:
            m_ans, m_ad = int(ans), str(ad)
        else:
            m_ans, m_ad = a_ans, a_ad
        if m_ans < SEAL_CUTOFF_TS_NS:
            continue
        obs_d.append(ods)
        av_d.append(m_ad)
        obs_ns.append(int(ons))
        av_ns.append(m_ans)
        baa_v.append(float(bv))
        aaa_v.append(av)
        spr_v.append(float(bv) - av)

    n = len(obs_d)
    spr_f64 = np.asarray(spr_v, dtype=np.float64)
    return pa.table(
        {
            "series_id": pa.array(["MOODYS_BAA_AAA_SPREAD_PCT"] * n, type=pa.large_string()),
            "obs_date": pa.array(obs_d, type=pa.large_string()),
            "avail_date": pa.array(av_d, type=pa.large_string()),
            "obs_ts_ns": pa.array(obs_ns, type=pa.int64()),
            "avail_ts_ns": pa.array(av_ns, type=pa.int64()),
            "dbaa_pct": pa.array(baa_v, type=pa.float64()),
            "daaa_pct": pa.array(aaa_v, type=pa.float64()),
            "value": pa.array(spr_f64, type=pa.float64()),
            "value_fp32": pa.array(spr_f64.astype(np.float32), type=pa.float32()),
            "timestamp_precision": pa.array(
                ["DATE_ONLY_SHIFTED_T_PLUS_1_XNYS"] * n, type=pa.large_string()
            ),
            "vintage_provenance": pa.array(
                ["DERIVED_EXACT_FP64_DBAA_MINUS_DAAA_PIT_MODE_B_LIVE"] * n, type=pa.large_string()
            ),
            "is_strict_pit_eligible": pa.array([True] * n, type=pa.bool_()),
            "presence_i8": pa.array([int(PRESENCE_FRESH)] * n, type=pa.int8()),
        },
        schema=MOODYS_SPREAD_SCHEMA,
    )


def build_fred_curl_argv(
    curl_bin: str,
    series_id: str,
    *,
    timeout_s: int = FRED_HTTP_TIMEOUT_S,
    max_filesize_bytes: int = FRED_MAX_FILESIZE_BYTES,
) -> list[str]:
    """Construct hardened HTTPS-only ``curl`` argv list (no shell, no redirects)."""
    if not isinstance(series_id, str) or _FRED_SERIES_ID_RE.fullmatch(series_id) is None:
        raise ValueError(f"Invalid FRED series_id: {series_id!r}")
    t_s = _require_strict_int(timeout_s, "timeout_s", min_value=1)
    max_b = _require_strict_int(max_filesize_bytes, "max_filesize_bytes", min_value=1)
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd=2023-10-01"
    return [
        curl_bin,
        "-sS",
        "--proto",
        "=https",
        "--tlsv1.2",
        "--max-filesize",
        str(max_b),
        "--max-time",
        str(t_s),
        "-w",
        "\n__HTTP_CODE__:%{http_code}",
        "--",
        url,
    ]


def harvest_fred_mode_b(
    dst_dir: Path,
    *,
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
    skip_network: bool = False,
    timeout_s: int = FRED_HTTP_TIMEOUT_S,
) -> dict[str, Any]:
    """Fetch genuine Mode B (``avail_ts_ns >= 2024-01-01Z``) FRED CSVs via HTTP/2 ``curl``.

    Fails gracefully per series if offline/blocked — ZERO fabricated rows, ZERO Mode A writes!
    When ``skip_network=True`` and an existing ``fred_harvest_audit.json`` + Moody's Parquet
    are already sealed locally, preserves them unmodified without clobbering HTTP receipts.
    """
    timeout_s = _require_strict_int(timeout_s, "timeout_s", min_value=1)
    existing_audit_p = dst_dir / "fred_harvest_audit.json"
    existing_moodys_p = dst_dir / "moodys_baa_aaa_spread_pct_modeB.parquet"
    if skip_network and existing_audit_p.is_file() and existing_moodys_p.is_file():
        return json.loads(
            existing_audit_p.read_text(encoding="utf-8"),
            parse_constant=_reject_json_nonfinite,
        )

    retrieved_ns = time.time_ns()
    results: list[dict[str, Any]] = []
    tables: dict[str, pa.Table] = {}
    curl_bin = shutil.which("curl")

    for sid, cadence, desc in FRED_MODE_B_SERIES:
        dst_p = dst_dir / f"{sid}_modeB.parquet"
        if skip_network:
            if dst_p.is_file():
                tbl = pq.read_table(dst_p)
                tables[sid] = tbl
                results.append(
                    {
                        "series_id": sid,
                        "cadence": cadence,
                        "status": "REUSED_EXISTING_OFFLINE",
                        "rows": int(tbl.num_rows),
                        "min_obs_date": str(tbl["obs_date"][0].as_py()) if tbl.num_rows else None,
                        "max_obs_date": str(tbl["obs_date"][-1].as_py()) if tbl.num_rows else None,
                    }
                )
            else:
                results.append(
                    {"series_id": sid, "cadence": cadence, "status": "SKIPPED_OFFLINE", "rows": 0}
                )
            continue

        if curl_bin is None:
            results.append(
                {"series_id": sid, "cadence": cadence, "status": "NO_CURL_BINARY", "rows": 0}
            )
            continue

        # Request starting 2023-10-01 so monthly 2023-11-01 (avail 2024-01-02) & daily 2023-12-29
        # (avail 2024-01-02) are captured cleanly; parse_fred_csv_mode_b drops ALL avail < cutoff!
        argv = build_fred_curl_argv(curl_bin, sid, timeout_s=timeout_s)
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                check=False,
                timeout=int(timeout_s) + 3,
            )
            elapsed = round(time.monotonic() - t0, 2)
            raw_out = proc.stdout
            marker = b"\n__HTTP_CODE__:"
            idx = raw_out.rfind(marker)
            if proc.returncode != 0 or idx < 0:
                results.append(
                    {
                        "series_id": sid,
                        "cadence": cadence,
                        "status": f"NETWORK_ERROR_RC_{proc.returncode}",
                        "elapsed_s": elapsed,
                        "error": proc.stderr.decode("utf-8", errors="replace").strip()[:160],
                        "rows": 0,
                    }
                )
                continue
            code = raw_out[idx + len(marker) :].decode("ascii", errors="replace").strip()
            body = raw_out[:idx]
            if code != "200":
                results.append(
                    {
                        "series_id": sid,
                        "cadence": cadence,
                        "status": f"HTTP_{code}",
                        "elapsed_s": elapsed,
                        "rows": 0,
                    }
                )
                continue
            tbl = parse_fred_csv_mode_b(
                body, series_id=sid, cadence=cadence, retrieved_at_ts_ns=retrieved_ns
            )
            if tbl.num_rows > 0:
                min_av = int(pc.min(tbl["avail_ts_ns"]).as_py())
                if min_av < SEAL_CUTOFF_TS_NS:
                    raise RuntimeError(f"Mode B leak in harvested {sid}: min_avail={min_av}")
                safe_write_parquet(dst_p, tbl, sealed_root, forbidden_roots)
                tables[sid] = tbl
                results.append(
                    {
                        "series_id": sid,
                        "description": desc,
                        "cadence": cadence,
                        "status": "HTTP_200_HARVESTED",
                        "elapsed_s": elapsed,
                        "rows": int(tbl.num_rows),
                        "min_obs_date": str(tbl["obs_date"][0].as_py()),
                        "max_obs_date": str(tbl["obs_date"][-1].as_py()),
                        "min_avail_date": str(tbl["avail_date"][0].as_py()),
                        "max_avail_date": str(tbl["avail_date"][-1].as_py()),
                        "raw_csv_sha256": str(tbl["raw_csv_sha256"][0].as_py()),
                        "rel_path": str(dst_p.relative_to(sealed_root)),
                    }
                )
            else:
                results.append(
                    {
                        "series_id": sid,
                        "cadence": cadence,
                        "status": "HTTP_200_ZERO_MODE_B_ROWS",
                        "elapsed_s": elapsed,
                        "rows": 0,
                    }
                )
        except Exception as exc:
            results.append(
                {
                    "series_id": sid,
                    "cadence": cadence,
                    "status": f"EXCEPTION_{type(exc).__name__}",
                    "error": str(exc)[:160],
                    "rows": 0,
                }
            )

    moodys_info: dict[str, Any] = {"status": "UNAVAILABLE_MISSING_DBAA_OR_DAAA", "rows": 0}
    if "DBAA" in tables and "DAAA" in tables:
        mb = derive_moodys_spread_mode_b(tables["DBAA"], tables["DAAA"])
        dst_mb = dst_dir / "moodys_baa_aaa_spread_pct_modeB.parquet"
        safe_write_parquet(dst_mb, mb, sealed_root, forbidden_roots)
        vals = mb["value"].to_numpy(zero_copy_only=False)
        moodys_info = {
            "status": "POPULATED_LIVE_MODE_B",
            "rel_path": str(dst_mb.relative_to(sealed_root)),
            "rows": int(mb.num_rows),
            "min_obs_date": str(mb["obs_date"][0].as_py()) if mb.num_rows else None,
            "max_obs_date": str(mb["obs_date"][-1].as_py()) if mb.num_rows else None,
            "min_avail_date": str(mb["avail_date"][0].as_py()) if mb.num_rows else None,
            "max_avail_date": str(mb["avail_date"][-1].as_py()) if mb.num_rows else None,
            "min_spread_pct": float(np.min(vals)) if mb.num_rows else None,
            "max_spread_pct": float(np.max(vals)) if mb.num_rows else None,
            "note": (
                "Original 0-row v15_clean_data_layer/modeB_2024plus/macro_fred/"
                "moodys_baa_aaa_spread_pct.parquet preserved untouched so "
                "v15_materialize_purified_dataset.py --verify-only remains ok: true."
            ),
        }

    audit = {
        "retrieved_utc": dt.datetime.now(dt.UTC).isoformat(),
        "retrieved_at_ts_ns": int(retrieved_ns),
        "skip_network": bool(skip_network),
        "mode_b_cutoff_ts_ns": int(SEAL_CUTOFF_TS_NS),
        "series_harvested_ok": sum(1 for r in results if r["rows"] > 0),
        "series_total_probed": len(results),
        "moodys_baa_aaa_modeB": moodys_info,
        "series": results,
    }
    safe_write_bytes(
        dst_dir / "fred_harvest_audit.json",
        json.dumps(audit, indent=2, allow_nan=False).encode("utf-8"),
        sealed_root,
        forbidden_roots,
    )
    return audit


# ---------------------------------------------------------------------------
# Pure FP64 Strictly-Causal Rolling / Time-Series Primitives (0.000e+00 lookahead!)
# ---------------------------------------------------------------------------


_STRICT_NP_SINT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.longlong)
_STRICT_NP_FLOAT_TYPES = (np.float32, np.float64)
_PLAIN_ARRAY_TYPES = (np.ndarray, np.memmap)


def _reject_json_nonfinite(tok: str) -> Any:
    """Reject non-RFC-8259 JSON constants (NaN, Infinity, -Infinity) fail-closed."""
    raise ValueError(f"Non-RFC-8259 JSON constant rejected: {tok!r}")


def _safe_int_repr(iv: int) -> str:
    """Format an integer safely without triggering ``sys.int_max_str_digits`` DoS."""
    return f"<int bit_length={iv.bit_length()}>" if iv.bit_length() > 128 else str(iv)


def _fast_pow2_scale(arr: np.ndarray, exp: int) -> np.ndarray:
    """Exact 0-ULP radix-2 scaling using SIMD multiply for normal powers of two."""
    if exp == 0:
        return arr
    if -1022 <= exp <= 1023:
        return arr * math.ldexp(1.0, exp)
    return np.ldexp(arr, exp)


def _dyadic_center_scale_1d(fv: np.ndarray) -> tuple[float, int, int, float, np.ndarray]:
    """Anchor-shift & radix-2 prescale a non-empty finite 1-D FP64 array.

    Returns ``(anchor_pre, pre_shift, e_d, u_mean, u_centered)`` where ``fv`` equals
    ``ldexp(anchor_pre + ldexp(u_mean + u_centered, e_d), -pre_shift)`` with zero
    intermediate overflow or underflow across ``[2**-1074, 2**1023]``.
    """
    vmin = float(fv.min())
    vmax = float(fv.max())
    if vmin == vmax:
        return vmin, 0, 0, 0.0, np.zeros(fv.size, dtype=np.float64)
    max_abs = max(abs(vmin), abs(vmax))
    _, e_abs = math.frexp(max_abs)
    pre_shift = -1 if e_abs >= 1022 else 0
    fvs = _fast_pow2_scale(fv, pre_shift) if pre_shift else fv
    # C2-P1-5: Anchor on median (never fvs[0]) so isolated spikes at index 0 cannot quantize bulk!
    anchor = float(np.median(fvs))
    d0 = fvs - anchor
    dmin = float(d0.min())
    dmax = max(abs(dmin), abs(float(d0.max())))
    if dmax == 0.0:
        return anchor, pre_shift, 0, 0.0, np.zeros(fv.size, dtype=np.float64)
    _, e_d = math.frexp(dmax)
    u = _fast_pow2_scale(d0, -e_d)
    if fv.size <= 64:
        u_mean = math.fsum(u.tolist()) / float(fv.size)
        uc = u - u_mean
    else:
        m0 = float(u.mean())
        uc = u - m0
        corr = float(uc.mean())
        if corr != 0.0:
            uc -= corr
            u_mean = m0 + corr
        else:
            u_mean = m0
    return anchor, pre_shift, e_d, u_mean, uc


def _safe_mean_std_1d(fv: np.ndarray, *, ddof: int = 1) -> tuple[float, float]:
    """Scale-invariant anchor-shifted dyadic FP64 mean and std (overflow/underflow-proof)."""
    n = int(fv.size)
    if n == 0:
        return math.nan, math.nan
    anchor, pre_shift, e_d, u_mean, uc = _dyadic_center_scale_1d(fv)
    mu_pre = anchor + math.ldexp(u_mean, e_d)
    try:
        mu = math.ldexp(mu_pre, -pre_shift) if pre_shift else mu_pre
    except OverflowError:
        mu = math.copysign(math.inf, mu_pre)
    if n <= ddof:
        return mu, math.nan
    ss = math.fsum((uc * uc).tolist()) if n <= 64 else float(np.dot(uc, uc))
    if ss <= 0.0:
        return mu, 0.0
    sd_u = math.sqrt(ss / float(n - ddof))
    try:
        sd = math.ldexp(sd_u, e_d - pre_shift)
    except OverflowError:
        sd = math.inf
    return mu, sd


def _safe_zscore_1d(xt: float, fv: np.ndarray, *, ddof: int = 1) -> float:
    """Scale-invariant ``(xt - mean(fv)) / std(fv)`` evaluated in radix-2 prescaled frame."""
    n = int(fv.size)
    if n <= ddof:
        return math.nan
    anchor, pre_shift, e_d, u_mean, uc = _dyadic_center_scale_1d(fv)
    ss = math.fsum((uc * uc).tolist()) if n <= 64 else float(np.dot(uc, uc))
    if ss <= 0.0:
        return math.nan
    sd_u = math.sqrt(ss / float(n - ddof))
    if sd_u <= 0.0:
        return math.nan
    xt_pre = math.ldexp(xt, pre_shift) if pre_shift else xt
    dx_t = xt_pre - anchor
    if not math.isfinite(dx_t):
        dx_t_h = 0.5 * xt_pre - 0.5 * anchor
        num_u = math.ldexp(dx_t_h, 1 - e_d) - u_mean
    else:
        num_u = math.ldexp(dx_t, -e_d) - u_mean
    return num_u / sd_u


def _safe_pearson_1d(xv: np.ndarray, yv: np.ndarray) -> float:
    """Scale-invariant anchor-shifted dyadic FP64 Pearson correlation in ``[-1, 1]``."""
    if xv.size < 2 or yv.size != xv.size:
        return math.nan
    _, _, _, _, ux = _dyadic_center_scale_1d(xv)
    _, _, _, _, uy = _dyadic_center_scale_1d(yv)
    nx2 = math.fsum((ux * ux).tolist()) if ux.size <= 64 else float(np.dot(ux, ux))
    ny2 = math.fsum((uy * uy).tolist()) if uy.size <= 64 else float(np.dot(uy, uy))
    if nx2 <= 0.0 or ny2 <= 0.0:
        return math.nan
    # Multiply sqrt(nx2) * sqrt(ny2) separately — NEVER sqrt(nx2 * ny2)!
    denom = math.sqrt(nx2) * math.sqrt(ny2)
    if denom <= 0.0 or not math.isfinite(denom):
        return math.nan
    cov = math.fsum((ux * uy).tolist()) if ux.size <= 64 else float(np.dot(ux, uy))
    r = cov / denom
    if not math.isfinite(r):
        return math.nan
    return max(-1.0, min(1.0, r))


def _is_strict_signed_int_scalar(val: Any) -> bool:
    """Return True iff ``val`` is an exact Python ``int`` or exact NumPy signed integer scalar."""
    tv = type(val)
    return tv is int or (tv in _STRICT_NP_SINT_TYPES and val.dtype.kind == "i")


def _require_strict_int(
    val: Any,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate a strict signed integer scalar (rejects bool, np.bool_, float, IntFlag/IntEnum)."""
    if not _is_strict_signed_int_scalar(val):
        raise TypeError(f"{name} must be a strict signed integer, got {type(val).__name__}")
    iv = int(val)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {_safe_int_repr(iv)}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {_safe_int_repr(iv)}")
    return iv


def _require_strict_signed_int_1d(arr: Any, name: str) -> np.ndarray:
    """Validate a strict 1D signed-integer timestamp container (no subclasses/bool/UserList)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name}: np.ma.MaskedArray is forbidden for timestamp arrays")
    ta = type(arr)
    if ta in _PLAIN_ARRAY_TYPES:
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected 1D array, got shape {arr.shape}")
        if arr.dtype.kind != "i":
            raise TypeError(
                f"{name}: expected strict signed integer dtype (kind=='i'), got {arr.dtype!r}"
            )
        return arr.astype(np.int64, copy=False)
    if ta in (list, tuple):
        out_list: list[int] = []
        lo_i64 = -(1 << 63)
        hi_i64 = (1 << 63) - 1
        for elem in arr:
            if not _is_strict_signed_int_scalar(elem):
                raise TypeError(
                    f"{name}: expected elements of strict signed int, got {type(elem).__name__}"
                )
            iv = int(elem)
            if iv < lo_i64 or iv > hi_i64:
                raise OverflowError(f"{name}: integer element out of int64 range")
            out_list.append(iv)
        return np.array(out_list, dtype=np.int64)
    raise TypeError(
        f"{name}: expected plain np.ndarray/np.memmap/list/tuple of strict signed int, "
        f"got {ta.__name__}"
    )


def _require_strict_numeric_1d(arr: Any, name: str) -> np.ndarray:
    """Validate a strict 1D real float or signed-int container (no bool/timedelta/complex/sub)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name}: np.ma.MaskedArray is forbidden")
    ta = type(arr)
    if ta in _PLAIN_ARRAY_TYPES:
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected 1D array, got shape {arr.shape}")
        if arr.dtype.kind not in ("f", "i"):
            raise TypeError(f"{name}: expected strict float or signed int dtype, got {arr.dtype!r}")
        if arr.dtype.kind == "f" and arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"{name}: expected IEEE float32/float64 dtype (reduced/extended precision "
                f"forbidden), got {arr.dtype!r}"
            )
        return arr.astype(np.float64, copy=False)
    if ta in (list, tuple):
        out_vals: list[float] = []
        for elem in arr:
            te = type(elem)
            if te is float or te in _STRICT_NP_FLOAT_TYPES or _is_strict_signed_int_scalar(elem):
                try:
                    out_vals.append(float(elem))
                except OverflowError as exc:
                    raise ValueError(f"{name}: integer element overflows IEEE float64") from exc
            else:
                raise TypeError(f"{name}: expected float or signed int elements, got {te.__name__}")
        return np.array(out_vals, dtype=np.float64)
    raise TypeError(
        f"{name}: expected plain np.ndarray/np.memmap/list/tuple of float or signed int, "
        f"got {ta.__name__}"
    )


def reindex_monthly_series_calendar(
    obs_dates: Sequence[str],
    avail_ts_ns: np.ndarray,
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Reindex monthly observations onto a dense contiguous ``(year, month)`` calendar grid.

    Missing calendar months (such as the real ``2025-10-01`` FRED absence in ``CPIAUCSL`` and
    ``UNRATE``) become explicit ``NaN`` slots with ``has_obs = False`` so array-offset lags
    (``1, 3, 6, 12``) and ``compute_sahm_rule_monthly`` remain exact calendar-month lags.
    Duplicate ``(year, month)`` entries tie-break deterministically by ``(ym, avail_ts_ns, i)``
    so the newest ``avail_ts_ns`` wins (last input index on identical ``avail_ts_ns``).
    Returns ``(ym_idx, dense_avail_ts_ns, dense_values_f64, has_obs_bool)``.
    """
    av = _require_strict_signed_int_1d(avail_ts_ns, "avail_ts_ns")
    vv = _require_strict_numeric_1d(values, "values")
    if vv.ndim != 1 or len(obs_dates) != av.shape[0] or vv.shape[0] != av.shape[0]:
        raise ValueError(
            f"Monthly series length mismatch: obs_dates={len(obs_dates)} "
            f"avail={av.shape[0]} values={vv.shape[0]}"
        )
    if av.shape[0] == 0:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )
    ym_list: list[int] = []
    av_list: list[int] = []
    vv_list: list[float] = []
    for ds, a_i, v_i in zip(obs_dates, av, vv, strict=True):
        if not math.isfinite(float(v_i)):
            continue
        s = str(ds)
        if len(s) == 7 and s[4] == "-":
            s = f"{s}-01"
        _ = iso_date_to_epoch_day(s)
        yr = int(s[:4])
        mo = int(s[5:7])
        ym_list.append(yr * 12 + (mo - 1))
        av_list.append(int(a_i))
        vv_list.append(float(v_i))
    if not ym_list:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
            np.empty(0, dtype=bool),
        )
    ym_arr = np.asarray(ym_list, dtype=np.int32)
    av_arr = np.asarray(av_list, dtype=np.int64)
    vv_arr = np.asarray(vv_list, dtype=np.float64)
    order = np.lexsort((np.arange(ym_arr.size, dtype=np.int64), av_arr, ym_arr))
    ym_arr, av_arr, vv_arr = ym_arr[order], av_arr[order], vv_arr[order]
    ym_min = int(ym_arr[0])
    ym_max = int(ym_arr[-1])
    span = ym_max - ym_min + 1
    dense_ym = np.arange(ym_min, ym_max + 1, dtype=np.int32)
    dense_av = np.full(span, INT64_MIN, dtype=np.int64)
    dense_v = np.full(span, np.nan, dtype=np.float64)
    has_obs = np.zeros(span, dtype=bool)
    for y_k, a_k, v_k in zip(ym_arr, av_arr, vv_arr, strict=True):
        pos = int(y_k) - ym_min
        dense_av[pos] = int(a_k)
        dense_v[pos] = float(v_k)
        has_obs[pos] = True
    return dense_ym, dense_av, dense_v, has_obs


def _missing_months_from_dense(dense_ym: np.ndarray, has_obs: np.ndarray) -> list[str]:
    """Return sorted ``YYYY-MM`` labels for absent interior calendar months."""
    miss = np.flatnonzero(~has_obs)
    out: list[str] = []
    for idx in miss:
        ym = int(dense_ym[int(idx)])
        out.append(f"{ym // 12:04d}-{(ym % 12) + 1:02d}")
    return out


def causal_asof_align(
    grid_ts_ns: np.ndarray,
    src_avail_ts_ns: np.ndarray,
    src_values: np.ndarray,
    *,
    preserve_nan_obs: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Backward as-of align ``(src_avail_ts_ns, src_values)`` onto sorted ``grid_ts_ns``.

    Returns ``(aligned_vals_f64, presence_i8, active_avail_ts_ns)`` where:
      - ``ERA_ABSENT (-1)``: no finite publication with ``avail_ts_ns <= grid_ts_ns[t]``, OR
        (when ``preserve_nan_obs=True``) the latest actual publication has a ``NaN`` derived lag.
      - ``FRESH (+1)``: new finite publication arrived in ``(grid_ts_ns[t-1], grid_ts_ns[t]]``
      - ``STALE_PIT (0)``: carried forward strictly from an earlier finite publication
    Rejects ``uint64``, ``bool``, ``timedelta64``, ``float*``, ``MaskedArray``, and non-monotonic
    ``grid_ts_ns``. Exact ``0.000e+00`` suffix-mutation causality!
    """
    grid = _require_strict_signed_int_1d(grid_ts_ns, "grid_ts_ns")
    src_a = _require_strict_signed_int_1d(src_avail_ts_ns, "src_avail_ts_ns")
    src_v = _require_strict_numeric_1d(src_values, "src_values")
    if src_v.ndim != 1 or src_v.shape[0] != src_a.shape[0]:
        raise ValueError(
            f"src_values shape {src_v.shape} does not match src_avail_ts_ns shape {src_a.shape}"
        )
    m = grid.shape[0]
    if m > 1 and bool(np.any(grid[1:] < grid[:-1])):
        raise ValueError("grid_ts_ns must be monotonic non-decreasing")

    vals = np.full(m, np.nan, dtype=np.float64)
    pres = np.full(m, PRESENCE_ERA_ABSENT, dtype=np.int8)
    av_out = np.full(m, INT64_MIN, dtype=np.int64)
    if m == 0 or src_a.size == 0:
        return vals, pres, av_out

    if preserve_nan_obs:
        sa = src_a.copy()
        sv = np.where(np.isfinite(src_v), src_v, np.nan)
    else:
        fin = np.isfinite(src_v)
        if not bool(np.any(fin)):
            return vals, pres, av_out
        sa = src_a[fin].copy()
        sv = src_v[fin].copy()

    order = np.argsort(sa, kind="mergesort")
    sa = sa[order]
    sv = sv[order]
    # Keep last observation on identical avail_ts_ns (deterministic mergesort)
    if sa.size > 1:
        keep = np.empty(sa.size, dtype=bool)
        keep[:-1] = sa[:-1] != sa[1:]
        keep[-1] = True
        sa = sa[keep]
        sv = sv[keep]

    idx = np.searchsorted(sa, grid, side="right") - 1
    has_idx = idx >= 0
    if not bool(np.any(has_idx)):
        return vals, pres, av_out
    matched_v = np.full(m, np.nan, dtype=np.float64)
    matched_v[has_idx] = sv[idx[has_idx]]
    valid = has_idx & np.isfinite(matched_v)
    vals[valid] = matched_v[valid]
    av_out[valid] = sa[idx[valid]]
    pres[valid] = PRESENCE_STALE_PIT
    # Mark FRESH on first grid row where each distinct finite publication becomes visible
    v_pos = np.flatnonzero(valid)
    if v_pos.size > 0:
        first_p = v_pos[0]
        pres[first_p] = PRESENCE_FRESH
        if v_pos.size > 1:
            changed = idx[v_pos[1:]] != idx[v_pos[:-1]]
            pres[v_pos[1:][changed]] = PRESENCE_FRESH
    return vals, pres, av_out


def combine_presence(*pres_arrays: np.ndarray) -> np.ndarray:
    """Combine tri-state EraTag arrays: any -1 -> -1; else any +1 -> +1; else 0."""
    out = np.asarray(pres_arrays[0], dtype=np.int8).copy()
    for p in pres_arrays[1:]:
        pa_i = np.asarray(p, dtype=np.int8)
        absent = (out == PRESENCE_ERA_ABSENT) | (pa_i == PRESENCE_ERA_ABSENT)
        fresh = (~absent) & ((out == PRESENCE_FRESH) | (pa_i == PRESENCE_FRESH))
        out = np.where(
            absent, PRESENCE_ERA_ABSENT, np.where(fresh, PRESENCE_FRESH, PRESENCE_STALE_PIT)
        )
    return out.astype(np.int8, copy=False)


def causal_rolling_zscore_past(
    x: np.ndarray,
    window: int,
    *,
    min_obs: int = 20,
    eps: float = 1e-12,
) -> np.ndarray:
    """Strictly-past causal z-score ``(x[t] - mean(x[t-W:t])) / std(x[t-W:t])`` (two-pass FP64).

    Uses ``x[max(0, t-W) : t]`` (strictly excluding ``x[t]`` via ``shift(1)`` discipline!).
    """
    win_i = _require_strict_int(window, "window", min_value=2)
    min_i = _require_strict_int(min_obs, "min_obs", min_value=2)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    for t in range(min_i, n):
        xt = xf[t]
        if not math.isfinite(xt):
            continue
        sl = xf[max(0, t - win_i) : t]
        fv = sl[np.isfinite(sl)]
        if fv.size < min_i:
            continue
        zv = _safe_zscore_1d(float(xt), fv, ddof=1)
        if math.isfinite(zv):
            out[t] = zv
    return out


def causal_rolling_percentile_past(
    x: np.ndarray,
    window: int,
    *,
    min_obs: int = 60,
) -> np.ndarray:
    """Strictly-past empirical percentile rank ``mean(past <= x[t])`` over ``[t-W : t]``."""
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    for t in range(min_obs, n):
        xt = xf[t]
        if not math.isfinite(xt):
            continue
        sl = xf[max(0, t - window) : t]
        fv = sl[np.isfinite(sl)]
        if fv.size < min_obs:
            continue
        out[t] = float(np.sum(fv <= xt)) / float(fv.size)
    return out


def causal_rolling_std(
    x: np.ndarray,
    window: int,
    *,
    min_obs: int | None = None,
    ddof: int = 1,
) -> np.ndarray:
    """Two-pass exact FP64 trailing std over ``[max(0, t-W+1) : t+1]`` (zero cancellation)."""
    n = x.shape[0]
    mo = max(ddof + 1, window // 2) if min_obs is None else max(ddof + 1, min_obs)
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    for t in range(mo - 1, n):
        if not math.isfinite(xf[t]):
            continue
        sl = xf[max(0, t - window + 1) : t + 1]
        fv = sl[np.isfinite(sl)]
        if fv.size < mo:
            continue
        _, sd = _safe_mean_std_1d(fv, ddof=ddof)
        out[t] = sd
    return out


def causal_rolling_mean(
    x: np.ndarray,
    window: int,
    *,
    min_obs: int | None = None,
) -> np.ndarray:
    """Exact trailing mean over ``[max(0, t-W+1) : t+1]``."""
    n = x.shape[0]
    mo = max(1, window // 2) if min_obs is None else max(1, min_obs)
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    for t in range(mo - 1, n):
        if not math.isfinite(xf[t]):
            continue
        sl = xf[max(0, t - window + 1) : t + 1]
        fv = sl[np.isfinite(sl)]
        if fv.size < mo:
            continue
        mu, _ = _safe_mean_std_1d(fv, ddof=0)
        out[t] = mu
    return out


def causal_rolling_sum(x: np.ndarray, window: int, *, min_obs: int | None = None) -> np.ndarray:
    """Exact trailing sum over ``[max(0, t-W+1) : t+1]``."""
    n = x.shape[0]
    mo = window if min_obs is None else max(1, min_obs)
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    for t in range(mo - 1, n):
        if not math.isfinite(xf[t]):
            continue
        sl = xf[max(0, t - window + 1) : t + 1]
        fv = sl[np.isfinite(sl)]
        if fv.size < mo:
            continue
        out[t] = float(np.sum(fv))
    return out


def causal_ema(x: np.ndarray, span: int, *, init_state: float = math.nan) -> np.ndarray:
    """Strictly-causal exponential moving average skipping leading NaNs (carries across gaps)."""
    alpha = 2.0 / (float(span) + 1.0)
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    xf = np.asarray(x, dtype=np.float64)
    state = float(init_state)
    for t in range(n):
        xt = xf[t]
        if math.isfinite(xt):
            state = xt if not math.isfinite(state) else (alpha * xt + (1.0 - alpha) * state)
            out[t] = state
    return out


def causal_diff(x: np.ndarray, lag: int) -> np.ndarray:
    """Strictly-causal ``x[t] - x[t - lag]`` (sanitizes non-finite inputs/overflow to ``NaN``)."""
    lag_i = _require_strict_int(lag, "lag", min_value=1)
    xf = np.asarray(x, dtype=np.float64)
    n = xf.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if lag_i < n:
        a = xf[lag_i:]
        b = xf[:-lag_i]
        ok = np.isfinite(a) & np.isfinite(b)
        res = np.full(n - lag_i, np.nan, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            diff_v = a[ok] - b[ok]
        res[ok] = np.where(np.isfinite(diff_v), diff_v, np.nan)
        out[lag_i:] = res
    return out


def causal_log_ret(x: np.ndarray, lag: int) -> np.ndarray:
    """Strictly-causal ``log(x[t] / x[t - lag])`` when both strictly positive & finite."""
    lag_i = _require_strict_int(lag, "lag", min_value=1)
    xf = np.asarray(x, dtype=np.float64)
    n = xf.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    if lag_i < n:
        a = xf[lag_i:]
        b = xf[:-lag_i]
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0.0) & (b > 0.0)
        res = np.full(n - lag_i, np.nan, dtype=np.float64)
        res[ok] = np.log(a[ok]) - np.log(b[ok])
        out[lag_i:] = res
    return out


def causal_consecutive_true(cond: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Strictly-causal count of consecutive True observations (``NaN`` where not valid)."""
    n = cond.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    run = 0
    for t in range(n):
        if not valid[t]:
            run = 0
            continue
        if cond[t]:
            run += 1
        else:
            run = 0
        out[t] = float(run)
    return out


def causal_rolling_corr(
    x: np.ndarray,
    y: np.ndarray,
    window: int,
    *,
    min_obs: int = 10,
    eps: float = 1e-12,
) -> np.ndarray:
    """Strictly-causal two-pass FP64 Pearson correlation over ``[max(0, t-W+1) : t+1]``."""
    n = x.shape[0]
    out = np.full(n, np.nan, dtype=np.float64)
    for t in range(min_obs - 1, n):
        sx = x[max(0, t - window + 1) : t + 1]
        sy = y[max(0, t - window + 1) : t + 1]
        ok = np.isfinite(sx) & np.isfinite(sy)
        if int(np.sum(ok)) < min_obs:
            continue
        r = _safe_pearson_1d(sx[ok], sy[ok])
        if math.isfinite(r):
            out[t] = r
    return out


def compute_variance_ratio(x: np.ndarray, k: int = 5) -> float:
    """Compute Lo-MacKinlay variance ratio ``Var(x_t - x_{t-k}) / (k * Var(x_t - x_{t-1}))``.

    Rejects reduced/extended floats (``float16``/``longdouble``), ``MaskedArray``, subclasses,
    and non-1D inputs (CN-P2-09). Requires ALL ``k`` constituent 1-step returns inside
    ``[t, t + k]`` to be finite (CN-P1-04) so interior ``NaN`` gaps are NEVER straddled!
    Dyadically prescaled for exact positive homogeneity across ``[1e-300, 1e308]``.
    """
    arr = _require_strict_numeric_1d(x, "x")
    k_i = _require_strict_int(k, "k", min_value=1)
    if arr.size < max(30, 3 * k_i):
        return math.nan
    fin_mask = np.isfinite(arr)
    if int(np.count_nonzero(fin_mask)) < max(30, 3 * k_i):
        return math.nan
    max_abs = float(np.max(np.abs(arr[fin_mask])))
    if max_abs == 0.0:
        return math.nan
    _, e_abs = math.frexp(max_abs)
    arr_s = np.ldexp(arr, -1) if e_abs >= 1022 else arr
    # Cumulative non-finite count ensures [t .. t + k] has zero interior NaN/±Inf straddling!
    csum_bad = np.empty(arr.size + 1, dtype=np.int64)
    csum_bad[0] = 0
    np.cumsum(~fin_mask, dtype=np.int64, out=csum_bad[1:])
    valid_1 = fin_mask[1:] & fin_mask[:-1]
    valid_k = (csum_bad[k_i + 1 :] - csum_bad[: -k_i - 1]) == 0
    d1_raw = arr_s[1:] - arr_s[:-1]
    dk_raw = arr_s[k_i:] - arr_s[:-k_i]
    d1 = d1_raw[valid_1 & np.isfinite(d1_raw)]
    dk = dk_raw[valid_k & np.isfinite(dk_raw)]
    if d1.size < max(2, min(29, 3 * k_i - 1)) or dk.size < 2:
        return math.nan
    _, pre1, e1, _, u1 = _dyadic_center_scale_1d(d1)
    _, prek, ek, _, uk = _dyadic_center_scale_1d(dk)
    ss1 = math.fsum((u1 * u1).tolist()) if u1.size <= 64 else float(np.dot(u1, u1))
    if ss1 <= 0.0:
        return math.nan
    ssk = math.fsum((uk * uk).tolist()) if uk.size <= 64 else float(np.dot(uk, uk))
    if ssk <= 0.0:
        return 0.0
    v1_u = ss1 / float(d1.size - 1)
    vk_u = ssk / float(dk.size - 1)
    ratio_u = vk_u / (float(k_i) * v1_u)
    exp_diff = 2 * ((ek - prek) - (e1 - pre1))
    try:
        return math.ldexp(ratio_u, exp_diff)
    except OverflowError:
        return math.nan


def compute_sahm_rule_monthly(unrate_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact Sahm (2019) recession indicator on a sorted monthly UNRATE series.

    - ``sahm_3m_indicator[m] = sma3[m] - min(sma3[m-12 : m])`` (strictly prior 12 months!).
    - ``unrate_minus_min12m[m] = unrate[m] - min(unrate[m-12 : m])``.
    - ``sahm_flag[m] = 1.0 if sahm_3m_indicator[m] >= 0.50 else 0.0``.
    """
    n = unrate_vals.shape[0]
    u = np.asarray(unrate_vals, dtype=np.float64)
    sma3 = np.full(n, np.nan, dtype=np.float64)
    for m in range(2, n):
        w = u[m - 2 : m + 1]
        if bool(np.all(np.isfinite(w))):
            sma3[m] = float(np.mean(w))
    sahm = np.full(n, np.nan, dtype=np.float64)
    raw_gap = np.full(n, np.nan, dtype=np.float64)
    flag = np.full(n, np.nan, dtype=np.float64)
    for m in range(12, n):
        if math.isfinite(u[m]):
            pw = u[m - 12 : m]
            pf = pw[np.isfinite(pw)]
            if pf.size == 12:
                raw_gap[m] = u[m] - float(np.min(pf))
        if math.isfinite(sma3[m]):
            ps = sma3[m - 12 : m]
            psf = ps[np.isfinite(ps)]
            if psf.size == 12:
                val = sma3[m] - float(np.min(psf))
                sahm[m] = val
                flag[m] = 1.0 if val >= 0.50 else 0.0
    return sahm, raw_gap, flag


def compute_eigen_absorption_metrics(
    bucket_returns_window: np.ndarray,
    *,
    min_obs: int = 25,
    min_buckets: int = 4,
    top_k: int = 3,
) -> tuple[float, float, float, float]:
    """Kritzman et al. (2011) systemic eigenvalue absorption ratio & spectrum entropy on ``[W, K]``.

    Returns ``(ar_k1, ar_top_k, eff_rank_norm, spec_entropy_norm)`` in exact FP64.
    Handles NaNs, zero-variance/flat-peg buckets, and small ``K`` safely without exceptions.
    """
    if bucket_returns_window.ndim != 2 or bucket_returns_window.shape[0] < min_obs:
        return (math.nan, math.nan, math.nan, math.nan)
    w = np.asarray(bucket_returns_window, dtype=np.float64)
    # Keep columns with >= min_obs finite values and strictly positive scale-free variance
    good_cols: list[int] = []
    for k in range(w.shape[1]):
        col = w[:, k]
        fv = col[np.isfinite(col)]
        if fv.size < min_obs:
            continue
        col_abs = float(np.max(np.abs(fv)))
        if not (math.isfinite(col_abs) and col_abs > 0.0):
            continue
        fv_s = fv / col_abs
        mu_s = float(np.mean(fv_s))
        dx_s = fv_s - mu_s
        var_s = float(np.dot(dx_s, dx_s)) / float(fv_s.size - 1)
        if math.isfinite(var_s) and var_s > 1e-20:
            good_cols.append(k)
    if len(good_cols) < min_buckets:
        return (math.nan, math.nan, math.nan, math.nan)
    sub = w[:, good_cols]
    row_ok = np.all(np.isfinite(sub), axis=1)
    if int(np.sum(row_ok)) < min_obs:
        return (math.nan, math.nan, math.nan, math.nan)
    mat = sub[row_ok]
    global_abs = float(np.max(np.abs(mat)))
    if not (math.isfinite(global_abs) and global_abs > 0.0):
        return (math.nan, math.nan, math.nan, math.nan)
    mat_norm = mat / global_abs
    mat_c = mat_norm - np.mean(mat_norm, axis=0, keepdims=True)
    scale = float(np.max(np.abs(mat_c)))
    if not (math.isfinite(scale) and scale > 0.0):
        return (math.nan, math.nan, math.nan, math.nan)
    mat_s = mat_c / scale
    cov = (mat_s.T @ mat_s) / float(mat_s.shape[0] - 1)
    cov = 0.5 * (cov + cov.T)
    if not bool(np.all(np.isfinite(cov))):
        return (math.nan, math.nan, math.nan, math.nan)
    eig = np.linalg.eigvalsh(cov)
    eig = np.maximum(eig, 0.0)[::-1]
    tot = float(np.sum(eig))
    if not (math.isfinite(tot) and tot > 1e-24):
        return (math.nan, math.nan, math.nan, math.nan)
    keff = eig.size
    q = eig / tot
    ar1 = float(q[0])
    k_use = min(top_k, keff)
    ark = float(np.sum(q[:k_use]))
    denom_q2 = float(np.dot(q, q))
    eff_rank = (1.0 / denom_q2) if denom_q2 > 1e-24 else math.nan
    eff_rank_norm = eff_rank / float(keff) if math.isfinite(eff_rank) else math.nan
    qp = q[q > 1e-30]
    ent = -float(np.sum(qp * np.log(qp))) / math.log(float(keff)) if keff > 1 else 0.0
    ent = max(0.0, min(1.0, ent))
    return (ar1, ark, eff_rank_norm, ent)


def compute_bvc_bar_imbalance(
    o: np.ndarray,
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    dvol: np.ndarray,
    vol: np.ndarray,
    med_vol_past: np.ndarray | None = None,
) -> dict[str, float]:
    """Easley–López de Prado–O'Hara bulk-volume classification (BVC) cross-sectional bar metrics.

    ``clv_i = (2*C - H - L) / (H - L)`` in ``[-1, +1]`` (``0.0`` on flat pegs ``H == L``!).
    Scale-invariant and strictly safe on singleton, flat-peg, and zero-volume inputs.
    """
    _ = o  # retained for explicit OHLCV signature symmetry
    ok = (
        np.isfinite(h)
        & np.isfinite(lo)
        & np.isfinite(c)
        & np.isfinite(dvol)
        & (h > 0.0)
        & (lo > 0.0)
        & (h >= lo)
        & (dvol > 0.0)
    )
    if not bool(np.any(ok)):
        return {
            "bvc_dvol_imb_agg": math.nan,
            "bvc_imb_median": math.nan,
            "bvc_imb_dispersion": math.nan,
            "bvc_extreme_sell_frac": math.nan,
            "bvc_extreme_buy_frac": math.nan,
        }
    hv, lv, cv, dv = h[ok], lo[ok], c[ok], dvol[ok]
    px_max = float(np.max(hv))
    _, e_px = math.frexp(px_max) if px_max > 0.0 else (0.0, 0)
    if e_px >= 1022:
        hv_s = np.ldexp(hv, -1)
        lv_s = np.ldexp(lv, -1)
        cv_s = np.ldexp(cv, -1)
    else:
        hv_s, lv_s, cv_s = hv, lv, cv
    rng = hv_s - lv_s
    clv = np.zeros_like(cv_s, dtype=np.float64)
    pos_r = rng > (1e-15 * np.maximum(hv_s, lv_s))
    clv[pos_r] = np.clip(
        ((cv_s[pos_r] - lv_s[pos_r]) - (hv_s[pos_r] - cv_s[pos_r])) / rng[pos_r], -1.0, 1.0
    )
    dv_max = float(np.max(dv))
    if dv_max > 0.0:
        _, e_dv = math.frexp(dv_max)
        dv_u = np.ldexp(dv, -e_dv)
        tot_dv = math.fsum(dv_u.tolist()) if dv_u.size <= 4096 else float(np.sum(dv_u))
        num_dv = math.fsum((dv_u * clv).tolist()) if dv_u.size <= 4096 else float(np.dot(dv_u, clv))
        agg = (num_dv / tot_dv) if tot_dv > 0.0 else math.nan
    else:
        agg = math.nan
    med = float(np.median(clv))
    if clv.size >= 2:
        q75, q25 = np.percentile(clv, [75.0, 25.0])
        disp = float(q75 - q25)
    else:
        disp = 0.0
    buy_frac = 0.5 * (clv + 1.0)
    ext_sell = math.nan
    ext_buy = math.nan
    if med_vol_past is not None:
        mv = med_vol_past[ok]
        vv = vol[ok]
        hm = np.isfinite(mv) & (mv > 0.0) & np.isfinite(vv) & pos_r
        nhm = int(np.sum(hm))
        if nhm >= 1:
            hi_v = vv[hm] >= 1.5 * mv[hm]
            bf = buy_frac[hm]
            ext_sell = float(np.sum(hi_v & (bf <= 0.15))) / float(nhm)
            ext_buy = float(np.sum(hi_v & (bf >= 0.85))) / float(nhm)
    return {
        "bvc_dvol_imb_agg": agg,
        "bvc_imb_median": med,
        "bvc_imb_dispersion": disp,
        "bvc_extreme_sell_frac": ext_sell,
        "bvc_extreme_buy_frac": ext_buy,
    }


def forward_chain_holdout_ohlc_causal(
    raw_rth_o: np.ndarray,
    raw_rth_h: np.ndarray,
    raw_rth_l: np.ndarray,
    raw_rth_c: np.ndarray,
    adj_factor: np.ndarray,
    prev_close_adj: float,
    prev_close_raw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward-chain Mode B backward-adjusted OHLC onto Mode A ``close_adj`` scale (0 lookahead).

    Because backward ``adj_factor[t]`` embeds a terminal scaling constant (future splits/dividends),
    dividing by ``adj_factor[0]`` cancels EVERY future dividend/split factor prior to its actual
    ex-date ``t``, while preserving exact total-return jumps ``adj_factor[t] / adj_factor[t-1]``
    strictly on each ex-date ``t``!
    """
    af = np.asarray(adj_factor, dtype=np.float64)
    if af.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty
    if not (
        math.isfinite(prev_close_adj)
        and math.isfinite(prev_close_raw)
        and prev_close_adj > 0.0
        and prev_close_raw > 0.0
        and math.isfinite(af[0])
        and af[0] > 0.0
    ):
        raise ValueError("Invalid non-positive anchor or adj_factor[0] for causal forward-chaining")
    base_scale = prev_close_adj / prev_close_raw
    # Direct anchor ratio af[i] / af[0] cancels any constant terminal rescaling of adj_factor
    # without O(T) multiplicative rounding drift, carrying cur_step across NaN/non-positive gaps!
    step = np.ones(af.size, dtype=np.float64)
    af0 = float(af[0])
    cur_step = 1.0
    for i in range(1, af.size):
        afi = float(af[i])
        if math.isfinite(afi) and afi > 0.0:
            cur_step = afi / af0
        step[i] = cur_step
    mult = base_scale * step
    return (
        np.asarray(raw_rth_o, dtype=np.float64) * mult,
        np.asarray(raw_rth_h, dtype=np.float64) * mult,
        np.asarray(raw_rth_l, dtype=np.float64) * mult,
        np.asarray(raw_rth_c, dtype=np.float64) * mult,
    )


def compute_long_short_quintile_factor(
    signal_lag: np.ndarray,
    ret_today: np.ndarray,
    *,
    min_assets: int = 10,
) -> tuple[float, float]:
    """Equal-weighted ``Q5 - Q1`` (top 20% minus bottom 20%) causal factor return & crowding spread.

    Uses deterministic index tie-breaking (``mergesort``) on strictly lagged ``signal_lag``
    (known at ``t-1``) evaluated on ``ret_today`` (realized on ``t``).
    """
    ok = np.isfinite(signal_lag) & np.isfinite(ret_today)
    n = int(np.sum(ok))
    if n < min_assets:
        return (math.nan, math.nan)
    sv = signal_lag[ok]
    rv = ret_today[ok]
    q_n = max(1, n // 5)
    order = np.argsort(sv, kind="mergesort")
    lo_idx = order[:q_n]
    hi_idx = order[-q_n:]
    ls_ret = float(np.mean(rv[hi_idx]) - np.mean(rv[lo_idx]))
    # Crowding / signal dispersion normalized by IQR (exact scale-invariant!)
    sv_max = float(np.max(np.abs(sv)))
    _, e_sv = math.frexp(sv_max) if sv_max > 0.0 else (0.0, 0)
    sv_s = np.ldexp(sv, -1) if e_sv >= 1022 else sv
    q75, q25 = np.percentile(sv_s, [75.0, 25.0])
    iqr = float(q75 - q25)
    mu_hi, _ = _safe_mean_std_1d(sv_s[hi_idx], ddof=0)
    mu_lo, _ = _safe_mean_std_1d(sv_s[lo_idx], ddof=0)
    spread = mu_hi - mu_lo
    iqr_scale = max(abs(float(q75)), abs(float(q25)))
    crowd = (spread / iqr) if (iqr > 0.0 and iqr > 1e-15 * iqr_scale) else math.nan
    return (ls_ret, crowd)


def compute_cross_sectional_var_entropy(r: np.ndarray) -> tuple[float, float]:
    """Normalized Shannon entropy & participation-ratio effective rank of ``r_i^2`` shares."""
    fv = np.asarray(r, dtype=np.float64)
    fv = fv[np.isfinite(fv)]
    n = fv.size
    if n < 2:
        return (math.nan, math.nan)
    rmax = float(np.max(np.abs(fv)))
    if rmax == 0.0:
        return (math.nan, math.nan)
    _, er = math.frexp(rmax)
    u = np.ldexp(fv, -er)
    v = u * u
    tot = math.fsum(v.tolist()) if n <= 4096 else float(np.sum(v))
    if tot <= 0.0:
        return (math.nan, math.nan)
    p = v / tot
    pp = p[p > 0.0]
    ent_num = (
        math.fsum((pp * np.log(pp)).tolist()) if pp.size <= 4096 else float(np.sum(pp * np.log(pp)))
    )
    ent = -ent_num / math.log(float(n))
    p2 = math.fsum((p * p).tolist()) if n <= 4096 else float(np.dot(p, p))
    eff_ratio = (1.0 / p2) / float(n) if p2 > 0.0 else math.nan
    return (max(0.0, min(1.0, ent)), eff_ratio)


# ---------------------------------------------------------------------------
# Anti-Noise & Redundancy Gate (STRICTLY MODE A < 2024-01-01T00:00:00Z ONLY!)
# ---------------------------------------------------------------------------


def _validate_gate_avail_ts_ns(table: pa.Table, *, table_name: str, is_mode_a: bool) -> None:
    """Enforce strict non-null Arrow int64 ``avail_ts_ns`` and Mode A/B firewall bounds."""
    if "avail_ts_ns" not in table.schema.names or table.num_rows == 0:
        return
    col = table["avail_ts_ns"]
    fld = table.schema.field("avail_ts_ns")
    mode_lbl = "Mode A" if is_mode_a else "Mode B"
    if not pa.types.is_int64(fld.type):
        raise RuntimeError(
            f"{mode_lbl} gate avail_ts_ns must be int64 in {table_name}, got {fld.type}"
        )
    if col.null_count != 0:
        raise RuntimeError(
            f"{mode_lbl} gate avail_ts_ns contains {col.null_count} null values in {table_name}"
        )
    arr = col.to_numpy(zero_copy_only=False)
    if is_mode_a:
        mx_a = int(arr.max())
        if mx_a >= SEAL_CUTOFF_TS_NS:
            raise RuntimeError(f"Mode A gate received Mode B timestamp {mx_a} in {table_name}")
    else:
        mn_b = int(arr.min())
        if mn_b < SEAL_CUTOFF_TS_NS:
            raise RuntimeError(f"Mode B gate received Mode A timestamp {mn_b} in {table_name}")


def audit_overlay_active_nonfinite(
    table: pa.Table,
    *,
    feature_cols: Sequence[str] | None = None,
    presence_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Audit ``(presence_i8 >= 0) & ~isfinite(x)`` across every mapped overlay feature column.

    Reads canonical ``v15_feature_presence_map_json`` / ``v15_feature_cols_json`` Arrow schema
    metadata automatically when explicit ``feature_cols`` / ``presence_map`` are omitted.
    """
    meta = table.schema.metadata or {}
    f_cols: list[str]
    p_map: dict[str, str]
    if presence_map is not None:
        p_map = dict(presence_map)
    elif b"v15_feature_presence_map_json" in meta:
        p_map = json.loads(
            meta[b"v15_feature_presence_map_json"].decode("utf-8"),
            parse_constant=_reject_json_nonfinite,
        )
    else:
        raise ValueError(
            "Overlay table missing v15_feature_presence_map_json metadata and no presence_map given"
        )
    if feature_cols is not None:
        f_cols = list(feature_cols)
    elif b"v15_feature_cols_json" in meta:
        f_cols = json.loads(
            meta[b"v15_feature_cols_json"].decode("utf-8"),
            parse_constant=_reject_json_nonfinite,
        )
    else:
        f_cols = list(p_map.keys())

    bad_cols: list[dict[str, Any]] = []
    total_bad = 0
    for fc in f_cols:
        pc_name = p_map.get(fc)
        if pc_name is None or pc_name not in table.schema.names:
            raise ValueError(f"Missing mapped presence column {pc_name!r} for feature {fc!r}")
        p_fld = table.schema.field(pc_name)
        if not pa.types.is_int8(p_fld.type):
            raise TypeError(f"Presence column {pc_name!r} must be int8, got {p_fld.type}")
        if table[pc_name].null_count != 0 or table[fc].null_count != 0:
            raise ValueError(f"Unexpected Arrow nulls in feature {fc!r} or presence {pc_name!r}")
        xv = table[fc].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        pv = table[pc_name].to_numpy(zero_copy_only=False)
        illegal = int(np.sum((pv < -1) | (pv > 1)))
        if illegal != 0:
            raise ValueError(f"Illegal EraTag outside {{-1,0,+1}} in {pc_name!r}: count={illegal}")
        n_bad = int(np.sum((pv >= 0) & (~np.isfinite(xv))))
        if n_bad != 0:
            total_bad += n_bad
            bad_cols.append({"feature": fc, "presence_col": pc_name, "active_nonfinite": n_bad})
    return {
        "n_rows": int(table.num_rows),
        "n_features_checked": len(f_cols),
        "total_active_nonfinite": total_bad,
        "bad_columns": bad_cols,
    }


def load_overlay_feature_matrix_with_era_tags(
    table: pa.Table,
    feature_cols: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load ``(x_f64, era_i8, cols)`` guaranteed to satisfy ``(era_i8 >= 0) => isfinite(x)``."""
    meta = table.schema.metadata or {}
    if b"v15_feature_presence_map_json" not in meta:
        raise ValueError("Overlay table missing v15_feature_presence_map_json Arrow metadata")
    p_map: dict[str, str] = json.loads(
        meta[b"v15_feature_presence_map_json"].decode("utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    if feature_cols is None:
        cols = (
            json.loads(
                meta[b"v15_feature_cols_json"].decode("utf-8"),
                parse_constant=_reject_json_nonfinite,
            )
            if b"v15_feature_cols_json" in meta
            else list(p_map.keys())
        )
    else:
        cols = list(feature_cols)
    # Single-pass extraction + inline active-nonfinite / EraTag validation (avoids 2x Arrow->NumPy)
    schema = table.schema
    col_set = set(schema.names)
    n = table.num_rows
    d = len(cols)
    x = np.empty((n, d), dtype=np.float64, order="F")
    e = np.empty((n, d), dtype=np.int8, order="F")
    bad_cols: list[dict[str, Any]] = []
    pv_cache: dict[str, np.ndarray] = {}
    for j, fc in enumerate(cols):
        pc_name = p_map.get(fc)
        if pc_name is None or pc_name not in col_set:
            raise ValueError(f"Missing mapped presence column {pc_name!r} for feature {fc!r}")
        p_fld = schema.field(pc_name)
        if not pa.types.is_int8(p_fld.type):
            raise TypeError(f"Presence column {pc_name!r} must be int8, got {p_fld.type}")
        f_col = table[fc]
        p_col = table[pc_name]
        if p_col.null_count != 0 or f_col.null_count != 0:
            raise ValueError(f"Unexpected Arrow nulls in feature {fc!r} or presence {pc_name!r}")
        pv = pv_cache.get(pc_name)
        if pv is None:
            pv = p_col.to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            if n > 0 and (int(pv.min()) < -1 or int(pv.max()) > 1):
                illegal = int(np.count_nonzero((pv < -1) | (pv > 1)))
                raise ValueError(
                    f"Illegal EraTag outside {{-1,0,+1}} in {pc_name!r}: count={illegal}"
                )
            pv_cache[pc_name] = pv
        xv = f_col.to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        n_bad = int(np.count_nonzero((pv >= 0) & (~np.isfinite(xv))))
        if n_bad != 0:
            bad_cols.append({"feature": fc, "presence_col": pc_name, "active_nonfinite": n_bad})
            continue
        x[:, j] = xv
        e[:, j] = pv
    if bad_cols:
        raise ValueError(f"Active non-finite cells detected in overlay matrix: {bad_cols[:5]}")
    return x, e, cols


def _attach_per_feature_era_tags(
    table: pa.Table,
    feature_cols: Sequence[str],
    group_presence_map: Mapping[str, str],
) -> tuple[pa.Table, dict[str, str]]:
    """Append exact per-feature ``<feat>__era_i8`` columns gated by ``np.isfinite(feat)``."""
    names = list(table.schema.names)
    arrays: list[Any] = list(table.columns)
    gp_cache: dict[str, np.ndarray] = {}
    exact_map: dict[str, str] = {}
    absent_i8 = np.int8(PRESENCE_ERA_ABSENT)
    for fc in feature_cols:
        grp_p = group_presence_map[fc]
        gp = gp_cache.get(grp_p)
        if gp is None:
            gp = table[grp_p].to_numpy(zero_copy_only=False).astype(np.int8, copy=False)
            gp_cache[grp_p] = gp
        xv = table[fc].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        fin = np.isfinite(xv)
        if bool(fin.all()):
            era = gp
        else:
            era = np.where(fin, gp, absent_i8)
        ec = per_feature_era_col(fc)
        names.append(ec)
        arrays.append(pa.array(era, type=pa.int8()))
        exact_map[fc] = ec
    out = pa.table(arrays, names=names)
    if table.schema.metadata:
        out = out.replace_schema_metadata(table.schema.metadata)
    return out, exact_map


def run_mode_a_anti_noise_gate(
    table_mode_a: pa.Table,
    table_mode_b: pa.Table,
    *,
    feature_cols: Sequence[str],
    presence_map: Mapping[str, str],
    table_name: str,
    corr_thresh: float = COLLINEARITY_PRUNE_THRESH,
    min_obs: int = COLLINEARITY_MIN_OBS,
    vr5_thresh: float = VR5_SMOOTH_FLAG_THRESH,
    preserve_mode_b_only: frozenset[str] = frozenset(),
    require_zero_active_nonfinite: bool = False,
    group_presence_map: Mapping[str, str] | None = None,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Audit & prune features STRICTLY on Mode A (``< 2024-01-01Z``); apply same drop list to B.

    NEVER inspects Mode B values when selecting or computing diagnostics!
    Uses anchor-shifted radix-2 dyadic prescaling + BLAS DGEMM pairwise correlation with
    exact pairwise cancellation fallback so zero-variance and collinearity checks are
    100% scale-invariant across ``[1e-300, 1e308]``.
    """
    _validate_gate_avail_ts_ns(table_mode_a, table_name=table_name, is_mode_a=True)
    _validate_gate_avail_ts_ns(table_mode_b, table_name=table_name, is_mode_a=False)

    n_a = table_mode_a.num_rows
    mat_a: dict[str, np.ndarray] = {}
    fin_a: dict[str, np.ndarray | None] = {}
    nf_a: dict[str, int] = {}
    stats_a: dict[str, tuple[float, float, float, float]] = {}
    dropped: list[dict[str, Any]] = []
    candidate_cols: list[str] = []
    cand_z: list[np.ndarray | None] = []
    cand_is_full: list[bool] = []

    for col in feature_cols:
        arr = table_mode_a[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        fin = np.isfinite(arr)
        nf = int(np.count_nonzero(fin))
        if nf < n_a:
            n_inf = int(np.count_nonzero(np.isinf(arr)))
            if n_inf != 0:
                raise RuntimeError(
                    f"Anti-noise gate FAIL: {table_name}.{col} has {n_inf} ±Inf in Mode A"
                )
            fin_a[col] = fin
        else:
            fin_a[col] = None
        mat_a[col] = arr
        nf_a[col] = nf
        if col in preserve_mode_b_only and nf == 0:
            candidate_cols.append(col)
            cand_z.append(None)
            cand_is_full.append(False)
            stats_a[col] = (math.nan, math.nan, math.nan, math.nan)
            continue
        if nf == 0:
            dropped.append(
                {
                    "dropped_col": col,
                    "kept_col": None,
                    "abs_corr": None,
                    "reason": "ALL_ABSENT_IN_MODE_A",
                }
            )
            continue
        fv = arr if nf == n_a else arr[fin]
        vmin = float(fv.min())
        vmax = float(fv.max())
        if nf >= min_obs and vmin == vmax:
            dropped.append(
                {
                    "dropped_col": col,
                    "kept_col": None,
                    "abs_corr": None,
                    "reason": "ZERO_VARIANCE_CONSTANT_MODE_A",
                }
            )
            continue
        anchor, pre_shift, e_d, u_mean, uc = _dyadic_center_scale_1d(fv)
        mu_pre = anchor + math.ldexp(u_mean, e_d)
        try:
            mu_v = math.ldexp(mu_pre, -pre_shift) if pre_shift else mu_pre
        except OverflowError:
            mu_v = math.copysign(math.inf, mu_pre)
        ss = float(np.dot(uc, uc)) if nf >= 2 else 0.0
        if nf >= 2:
            sd_u = math.sqrt(ss / float(nf - 1)) if ss > 0.0 else 0.0
            try:
                sd_v = math.ldexp(sd_u, e_d - pre_shift) if sd_u > 0.0 else 0.0
            except OverflowError:
                sd_v = math.inf
        else:
            sd_u = 0.0
            sd_v = math.nan
        stats_a[col] = (mu_v, sd_v, vmin, vmax)
        z_col: np.ndarray | None = None
        if nf >= min_obs:
            # Scale-invariant relative zero-variance check: keeps 1e-20 * sin(t), drops constants!
            if ss <= 0.0:
                dropped.append(
                    {
                        "dropped_col": col,
                        "kept_col": None,
                        "abs_corr": None,
                        "reason": "ZERO_VARIANCE_CONSTANT_MODE_A",
                    }
                )
                continue
            if abs(anchor) > 0.0 and math.ldexp(sd_u, e_d) <= 1e-15 * abs(anchor):
                if vmin == vmax or (vmax - vmin) <= 4.0 * math.ulp(max(abs(vmin), abs(vmax))):
                    dropped.append(
                        {
                            "dropped_col": col,
                            "kept_col": None,
                            "abs_corr": None,
                            "reason": "ZERO_VARIANCE_CONSTANT_MODE_A",
                        }
                    )
                    continue
            z_fin = uc * (1.0 / math.sqrt(ss))
            if nf == n_a:
                z_col = z_fin
            else:
                z_col = np.zeros(n_a, dtype=np.float64)
                z_col[fin] = z_fin
        candidate_cols.append(col)
        cand_z.append(z_col)
        cand_is_full.append(nf == n_a and z_col is not None)

    # Vectorized BLAS DGEMM pairwise |corr| matrix with exact pairwise cancellation fallback
    # followed by O(C^2) vectorized greedy pruning (strictly keeps earlier canonical column!).
    n_cand = len(candidate_cols)
    valid_pos = [i for i in range(n_cand) if cand_z[i] is not None]
    n_val = len(valid_pos)
    pos_to_v = [-1] * n_cand
    for vi, ci in enumerate(valid_pos):
        pos_to_v[ci] = vi

    r_mat: np.ndarray | None = None
    cnt_mat: np.ndarray | None = None
    if n_val >= 2 and n_a > 0:
        z_mat = np.empty((n_a, n_val), dtype=np.float64, order="F")
        partial_v: list[int] = []
        full_v: list[int] = []
        for vi, ci in enumerate(valid_pos):
            zc = cand_z[ci]
            if zc is None:
                raise RuntimeError("cand_z unexpectedly None for valid candidate index")
            z_mat[:, vi] = zc
            if cand_is_full[ci]:
                full_v.append(vi)
            else:
                partial_v.append(vi)
        gram = z_mat.T @ z_mat
        r_mat = np.minimum(1.0, np.abs(gram))
        cnt_mat = np.full((n_val, n_val), n_a, dtype=np.int64)
        if partial_v:
            p_arr = np.asarray(partial_v, dtype=np.intp)
            n_p = len(partial_v)
            m_p = np.empty((n_a, n_p), dtype=np.float64, order="F")
            z_p = z_mat[:, p_arr]
            nf_p = np.empty(n_p, dtype=np.float64)
            for pi, vi in enumerate(partial_v):
                col_p = candidate_cols[valid_pos[vi]]
                fm = fin_a[col_p]
                if fm is None:
                    raise RuntimeError("Partial candidate mask unexpectedly None")
                m_p[:, pi] = fm
                nf_p[pi] = float(nf_a[col_p])
            if full_v:
                f_arr = np.asarray(full_v, dtype=np.intp)
                z_f = z_mat[:, f_arr]
                sy = m_p.T @ z_f
                sy2 = m_p.T @ (z_f * z_f)
                vy = sy2 - (sy * sy) / nf_p[:, None]
                # C2-P1-5: Also detect overlap-energy loss (e.g. [+1e16, -1e16, *sig] masked out
                # on non-overlapping rows leaves sy2 << nf_p / n_a even when sy ~= 0)!
                exp_energy_pf = nf_p[:, None] / float(n_a)
                cancel_pf = (sy2 <= 1e-12) | (sy2 < 1e-2 * exp_energy_pf) | (vy <= 1e-6 * sy2)
                safe_vy = np.where(cancel_pf, 1.0, vy)
                g_pf = gram[np.ix_(p_arr, f_arr)]
                r_pf = np.minimum(1.0, np.abs(g_pf) / np.sqrt(safe_vy))
                too_few_pf = nf_p[:, None] < float(min_obs)
                r_pf = np.where(too_few_pf, -1.0, r_pf)
                near_thresh_pf = (~too_few_pf) & (np.abs(r_pf - corr_thresh) <= 1e-4)
                fb_pf = (cancel_pf & (~too_few_pf)) | near_thresh_pf
                if bool(np.any(fb_pf)):
                    bad_pi, bad_fi = np.nonzero(fb_pf)
                    for bpi, bfi in zip(bad_pi.tolist(), bad_fi.tolist(), strict=True):
                        c_p = candidate_cols[valid_pos[partial_v[bpi]]]
                        c_f = candidate_cols[valid_pos[full_v[bfi]]]
                        fm = fin_a[c_p]
                        r_ex = _safe_pearson_1d(mat_a[c_p][fm], mat_a[c_f][fm])  # type: ignore[index]
                        r_pf[bpi, bfi] = abs(r_ex) if math.isfinite(r_ex) else -1.0
                r_mat[np.ix_(p_arr, f_arr)] = r_pf
                r_mat[np.ix_(f_arr, p_arr)] = r_pf.T
                cnt_pf = np.broadcast_to(nf_p.astype(np.int64)[:, None], r_pf.shape)
                cnt_mat[np.ix_(p_arr, f_arr)] = cnt_pf
                cnt_mat[np.ix_(f_arr, p_arr)] = cnt_pf.T
            cnt_pp_f = m_p.T @ m_p
            cnt_pp = np.rint(cnt_pp_f).astype(np.int64)
            sx_pp = z_p.T @ m_p
            sx2_pp = (z_p * z_p).T @ m_p
            ok_cnt = cnt_pp >= min_obs
            inv_cnt = np.where(ok_cnt, 1.0 / np.maximum(cnt_pp_f, 1.0), 0.0)
            vx_pp = sx2_pp - sx_pp * sx_pp * inv_cnt
            vy_pp = vx_pp.T
            exp_energy_pp = cnt_pp_f / np.maximum(nf_p[:, None], 1.0)
            cancel_pp = (
                (sx2_pp <= 1e-12)
                | (sx2_pp.T <= 1e-12)
                | (sx2_pp < 1e-2 * exp_energy_pp)
                | (sx2_pp.T < 1e-2 * exp_energy_pp.T)
                | (vx_pp <= 1e-6 * sx2_pp)
                | (vy_pp <= 1e-6 * sx2_pp.T)
            )
            safe_vx = np.where(cancel_pp | (~ok_cnt), 1.0, vx_pp)
            safe_vy = np.where(cancel_pp | (~ok_cnt), 1.0, vy_pp)
            g_pp = gram[np.ix_(p_arr, p_arr)]
            cov_pp = g_pp - sx_pp * sx_pp.T * inv_cnt
            r_pp = np.minimum(1.0, np.abs(cov_pp) / (np.sqrt(safe_vx) * np.sqrt(safe_vy)))
            r_pp = np.where(ok_cnt, r_pp, -1.0)
            near_thresh_pp = ok_cnt & (np.abs(r_pp - corr_thresh) <= 1e-4)
            need_fb = np.triu((cancel_pp & ok_cnt) | near_thresh_pp, k=1)
            if bool(np.any(need_fb)):
                bi_list, bj_list = np.nonzero(need_fb)
                for bpi, bpj in zip(bi_list.tolist(), bj_list.tolist(), strict=True):
                    c_i = candidate_cols[valid_pos[partial_v[bpi]]]
                    c_j = candidate_cols[valid_pos[partial_v[bpj]]]
                    ok_m = fin_a[c_i] & fin_a[c_j]  # type: ignore[operator]
                    r_ex = _safe_pearson_1d(mat_a[c_i][ok_m], mat_a[c_j][ok_m])
                    rv = abs(r_ex) if math.isfinite(r_ex) else -1.0
                    r_pp[bpi, bpj] = rv
                    r_pp[bpj, bpi] = rv
            r_mat[np.ix_(p_arr, p_arr)] = r_pp
            cnt_mat[np.ix_(p_arr, p_arr)] = cnt_pp

    kept_cols: list[str] = []
    kept_v_list: list[int] = []
    kept_v_names: list[str] = []
    max_corr_kept: dict[str, float] = {}
    for ci, col in enumerate(candidate_cols):
        vi = pos_to_v[ci]
        is_dup = False
        best_r = 0.0
        if vi >= 0 and r_mat is not None and cnt_mat is not None and kept_v_list:
            row_r = r_mat[vi, kept_v_list]
            hit_mask = row_r > corr_thresh
            if bool(hit_mask.any()):
                first_hit = int(np.argmax(hit_mask))
                kc = kept_v_names[first_hit]
                vj = kept_v_list[first_hit]
                dropped.append(
                    {
                        "dropped_col": col,
                        "kept_col": kc,
                        "abs_corr": round(float(row_r[first_hit]), 6),
                        "joint_obs": int(cnt_mat[vi, vj]),
                        "reason": f"COLLINEAR_ABS_CORR_GT_{corr_thresh}",
                    }
                )
                is_dup = True
            else:
                rmax_i = float(row_r.max())
                best_r = rmax_i if rmax_i > 0.0 else 0.0
                for kp, rv in enumerate(row_r.tolist()):
                    if rv > 0.0:
                        kn = kept_v_names[kp]
                        if rv > max_corr_kept[kn]:
                            max_corr_kept[kn] = rv
        if not is_dup:
            kept_cols.append(col)
            max_corr_kept[col] = best_r
            if vi >= 0:
                kept_v_list.append(vi)
                kept_v_names.append(col)

    # Compute detailed Mode A diagnostics for kept columns (reuses cached pass-1 stats!)
    diagnostics: list[dict[str, Any]] = []
    vr5_flagged: list[str] = []
    pa_cache: dict[str, np.ndarray] = {}
    pa_full_counts: dict[str, tuple[int, int]] = {}
    schema_names_a = set(table_mode_a.schema.names)
    for col in kept_cols:
        arr = mat_a[col]
        fin_opt = fin_a[col]
        nf = nf_a[col]
        p_col = presence_map.get(col)
        if p_col is not None and p_col in schema_names_a and n_a > 0:
            if fin_opt is None:
                fc_pair = pa_full_counts.get(p_col)
                if fc_pair is None:
                    pa_arr = pa_cache.get(p_col)
                    if pa_arr is None:
                        pa_arr = table_mode_a[p_col].to_numpy(zero_copy_only=False)
                        pa_cache[p_col] = pa_arr
                    fc_pair = (
                        int(np.count_nonzero(pa_arr == int(PRESENCE_FRESH))),
                        int(np.count_nonzero(pa_arr == int(PRESENCE_STALE_PIT))),
                    )
                    pa_full_counts[p_col] = fc_pair
                eff_fresh, eff_stale = fc_pair
            else:
                pa_arr = pa_cache.get(p_col)
                if pa_arr is None:
                    pa_arr = table_mode_a[p_col].to_numpy(zero_copy_only=False)
                    pa_cache[p_col] = pa_arr
                eff_fresh = int(np.count_nonzero(fin_opt & (pa_arr == int(PRESENCE_FRESH))))
                eff_stale = int(np.count_nonzero(fin_opt & (pa_arr == int(PRESENCE_STALE_PIT))))
            eff_absent = n_a - eff_fresh - eff_stale
        else:
            eff_fresh = nf
            eff_stale = 0
            eff_absent = n_a - nf
        vr5 = compute_variance_ratio(arr, k=5)
        vflag = bool(math.isfinite(vr5) and vr5 > vr5_thresh)
        if vflag:
            vr5_flagged.append(col)
        mu_v, sd_v, min_v, max_v = stats_a[col]
        diagnostics.append(
            {
                "feature": col,
                "n_mode_a_rows": n_a,
                "n_finite": nf,
                "pct_fresh": round(100.0 * eff_fresh / n_a, 2) if n_a else 0.0,
                "pct_stale_pit": round(100.0 * eff_stale / n_a, 2) if n_a else 0.0,
                "pct_era_absent": round(100.0 * eff_absent / n_a, 2) if n_a else 0.0,
                "n_inf": 0,
                "mean": round(mu_v, 6) if (nf and math.isfinite(mu_v)) else None,
                "std": round(sd_v, 6) if (nf >= 2 and math.isfinite(sd_v)) else None,
                "min": round(min_v, 6) if (nf and math.isfinite(min_v)) else None,
                "max": round(max_v, 6) if (nf and math.isfinite(max_v)) else None,
                "vr5": round(vr5, 4) if math.isfinite(vr5) else None,
                "vr5_smooth_flag": vflag,
                "max_abs_corr_with_kept": round(max_corr_kept.get(col, 0.0), 5),
            }
        )

    drop_set = {d["dropped_col"] for d in dropped}
    drop_era_set = {per_feature_era_col(c) for c in drop_set}
    keep_schema_cols = [
        c for c in table_mode_a.schema.names if c not in drop_set and c not in drop_era_set
    ]
    out_a = table_mode_a.select(keep_schema_cols)
    out_b = table_mode_b.select(keep_schema_cols)

    # Also verify 0 ±Inf in Mode B without touching any threshold or selection!
    for col in kept_cols:
        ab = out_b[col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        n_ib = int(np.sum(np.isinf(ab)))
        if n_ib != 0:
            raise RuntimeError(f"Mode B invariant FAIL: {table_name}.{col} has {n_ib} ±Inf")

    kept_pmap = {c: presence_map[c] for c in kept_cols if c in presence_map}
    kept_gmap = (
        {c: group_presence_map[c] for c in kept_cols if c in group_presence_map}
        if group_presence_map is not None
        else kept_pmap
    )
    if require_zero_active_nonfinite:
        for lbl, tbl in (("Mode A", out_a), ("Mode B", out_b)):
            chk = audit_overlay_active_nonfinite(
                tbl, feature_cols=kept_cols, presence_map=kept_pmap
            )
            if chk["total_active_nonfinite"] != 0:
                raise RuntimeError(
                    f"{table_name} ({lbl}) has {chk['total_active_nonfinite']} active non-finite "
                    f"cells where presence_i8 >= 0: {chk['bad_columns'][:5]}"
                )
        extra_meta = {
            b"v15_schema_version": ENCYCLOPEDIA_SCHEMA_VERSION.encode("utf-8"),
            b"v15_feature_cols_json": json.dumps(kept_cols, allow_nan=False).encode("utf-8"),
            b"v15_feature_presence_map_json": json.dumps(kept_pmap, allow_nan=False).encode(
                "utf-8"
            ),
            b"v15_feature_group_presence_map_json": json.dumps(kept_gmap, allow_nan=False).encode(
                "utf-8"
            ),
        }
        base_ma = dict(out_a.schema.metadata or {})
        base_ma.update(extra_meta)
        out_a = out_a.replace_schema_metadata(base_ma)
        base_mb = dict(out_b.schema.metadata or {})
        base_mb.update(extra_meta)
        out_b = out_b.replace_schema_metadata(base_mb)

    report = {
        "table": table_name,
        "gate_scope": "MODE_A_PRE2024_ONLY",
        "mode_a_rows": n_a,
        "mode_b_rows": int(table_mode_b.num_rows),
        "candidate_features": len(feature_cols),
        "kept_features": len(kept_cols),
        "dropped_features": len(dropped),
        "vr5_flagged_count": len(vr5_flagged),
        "vr5_flagged_features": vr5_flagged,
        "active_nonfinite_enforced": bool(require_zero_active_nonfinite),
        "feature_presence_map": kept_pmap,
        "dropped": dropped,
        "kept_diagnostics": diagnostics,
    }
    return out_a, out_b, report


# ---------------------------------------------------------------------------
# Part 2.1 — Macro Curve, Credit & Business-Cycle Encyclopedia (1871 -> HOY)
# ---------------------------------------------------------------------------


def _load_ts_series_parquet(
    path: Path,
    *,
    val_col: str = "value",
    avail_col: str = "avail_ts_ns",
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    t = pq.read_table(path, columns=[avail_col, val_col])
    if t.num_rows == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    av = t[avail_col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    vv = t[val_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    fin = np.isfinite(vv)
    return av[fin].copy(), vv[fin].copy()


def _load_ext_v14_daily_fred_mode_a(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load read-only Mode A daily FRED series from ``external_v14/macros_fred`` with T+1 clock."""
    if not path.is_file():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    t = pq.read_table(path, columns=["date", "value"])
    av_l: list[int] = []
    vv_l: list[float] = []
    for ds, v in zip(t["date"].to_pylist(), t["value"].to_pylist(), strict=True):
        if ds is None or v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        od = dt.date.fromisoformat(str(ds)[:10])
        _ad, ans = compute_fred_series_avail_clock(od, "daily_t1")
        if ans >= SEAL_CUTOFF_TS_NS:
            continue
        av_l.append(int(ans))
        vv_l.append(fv)
    return np.asarray(av_l, dtype=np.int64), np.asarray(vv_l, dtype=np.float64)


def _load_monthly_series_parquet(
    path: Path,
    *,
    val_col: str = "value",
    avail_col: str = "avail_ts_ns",
    obs_date_col: str = "obs_date",
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load ``(obs_dates, avail_ts_ns, values)`` for calendar-exact monthly reindexing."""
    if not path.is_file():
        return [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    t = pq.read_table(path, columns=[obs_date_col, avail_col, val_col])
    if t.num_rows == 0:
        return [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    ods = [str(x)[:10] for x in t[obs_date_col].to_pylist()]
    av = t[avail_col].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    vv = t[val_col].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    fin = np.isfinite(vv)
    keep_idx = np.flatnonzero(fin)
    return [ods[int(i)] for i in keep_idx], av[keep_idx].copy(), vv[keep_idx].copy()


def _concat_monthly_series(
    *triples: tuple[list[str], np.ndarray, np.ndarray],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Concatenate monthly ``(obs_dates, avail_ts_ns, values)`` keeping last on exact tie."""
    od_all: list[str] = []
    av_l: list[np.ndarray] = []
    vv_l: list[np.ndarray] = []
    for ods, av, vv in triples:
        if av.size > 0:
            od_all.extend(ods)
            av_l.append(av)
            vv_l.append(vv)
    if not av_l:
        return [], np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    a_cat = np.concatenate(av_l)
    v_cat = np.concatenate(vv_l)
    order = sorted(range(len(od_all)), key=lambda i: (od_all[i][:7], int(a_cat[i]), i))
    dedup: list[int] = []
    for pos, idx in enumerate(order):
        if pos + 1 < len(order) and od_all[idx][:7] == od_all[order[pos + 1]][:7]:
            continue
        dedup.append(idx)
    return (
        [od_all[i] for i in dedup],
        np.asarray([int(a_cat[i]) for i in dedup], dtype=np.int64),
        np.asarray([float(v_cat[i]) for i in dedup], dtype=np.float64),
    )


def _any_active_presence(*pairs: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Combine optional components ``(finite_mask, pres_i8)``: none active -> -1; any +1 -> +1."""
    n = pairs[0][0].shape[0]
    any_act = np.zeros(n, dtype=bool)
    any_fresh = np.zeros(n, dtype=bool)
    for mask, p_arr in pairs:
        pa_i = np.asarray(p_arr, dtype=np.int8)
        act = np.asarray(mask, dtype=bool) & (pa_i != PRESENCE_ERA_ABSENT)
        any_act |= act
        any_fresh |= act & (pa_i == PRESENCE_FRESH)
    return np.where(
        ~any_act, PRESENCE_ERA_ABSENT, np.where(any_fresh, PRESENCE_FRESH, PRESENCE_STALE_PIT)
    ).astype(np.int8)


def _concat_series(
    *pairs: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    avs = [a for a, v in pairs if a.size > 0]
    vvs = [v for a, v in pairs if a.size > 0]
    if not avs:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    a_all = np.concatenate(avs)
    v_all = np.concatenate(vvs)
    order = np.argsort(a_all, kind="mergesort")
    a_all, v_all = a_all[order], v_all[order]
    keep = np.empty(a_all.size, dtype=bool)
    keep[:-1] = a_all[:-1] != a_all[1:]
    keep[-1] = True
    return a_all[keep], v_all[keep]


def compute_macro_encyclopedia_features_from_aligned(
    grid_ts_ns: np.ndarray,
    aligned: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    monthly_precomputed: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, str], np.ndarray, np.ndarray]:
    """Pure FP64 strictly-causal macro feature computation from backward-asof aligned inputs.

    Returns ``(features, presence_cols, feat_to_pres_col, max_avail_ns, oldest_avail_ns)``.
    Designed as a pure standalone function for direct Hypothesis suffix-mutation proofs!
    """
    m = grid_ts_ns.shape[0]

    def _nan_vec() -> np.ndarray:
        return np.full(m, np.nan, dtype=np.float64)

    def _abs_vec() -> np.ndarray:
        return np.full(m, PRESENCE_ERA_ABSENT, dtype=np.int8)

    def _get(k: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k in aligned:
            return aligned[k]
        return _nan_vec(), _abs_vec(), np.full(m, np.iinfo(np.int64).min, dtype=np.int64)

    def _get_m(k: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k in monthly_precomputed:
            return monthly_precomputed[k]
        return _nan_vec(), _abs_vec(), np.full(m, np.iinfo(np.int64).min, dtype=np.int64)

    # Track exact max & min active avail_ts_ns per row
    i64_min = np.iinfo(np.int64).min
    i64_max = np.iinfo(np.int64).max
    max_av = np.full(m, i64_min, dtype=np.int64)
    min_av = np.full(m, i64_max, dtype=np.int64)
    for src_map in (aligned, monthly_precomputed):
        for _k, (_v, p, av) in src_map.items():
            act = p != PRESENCE_ERA_ABSENT
            max_av = np.where(act & (av > max_av), av, max_av)
            min_av = np.where(act & (av < min_av), av, min_av)
    min_av = np.where(min_av == i64_max, i64_min, min_av)

    dgs10, p_dgs10, _ = _get("DGS10")
    dgs2, p_dgs2, _ = _get("DGS2")
    dgs3m, p_dgs3m, _ = _get("DGS3MO")
    dgs5, p_dgs5, _ = _get("DGS5")
    dgs1, p_dgs1, _ = _get("DGS1")
    dgs20, p_dgs20, _ = _get("DGS20")
    dgs30, p_dgs30, _ = _get("DGS30")
    dfii10, p_dfii10, _ = _get("DFII10")
    t10yie, p_t10yie, _ = _get("T10YIE")
    t5yifr, p_t5yifr, _ = _get("T5YIFR")
    dff, p_dff, _ = _get("DFF")
    sofr, p_sofr, _ = _get("SOFR")
    dbaa, p_dbaa, _ = _get("DBAA")
    daaa, p_daaa, _ = _get("DAAA")
    vix, p_vix, _ = _get("VIX")
    wti, p_wti, _ = _get("DCOILWTICO")
    brent, p_brent, _ = _get("DCOILBRENTEU")
    ng, p_ng, _ = _get("DHHNGSP")
    dtwex, p_dtwex, _ = _get("DTWEXBGS")
    usdcny, p_cny, _ = _get("DEXCHUS")
    usdjpy, p_jpy, _ = _get("DEXJPUS")
    eurusd, p_eur, _ = _get("DEXUSEU")
    epu, p_epu, _ = _get("USEPUINDXD")
    ted, p_ted, _ = _get("TEDRATE")
    stlfsi4, p_stl, _ = _get("STLFSI4")
    walcl, p_walcl, _ = _get("WALCL")
    wtregen, p_tga, _ = _get("WTREGEN")
    rrp, p_rrp, _ = _get("RRPONTSYD")
    netliq, p_nl, _ = _get("FED_NET_LIQ")

    feats: dict[str, np.ndarray] = {}
    pcols: dict[str, np.ndarray] = {}
    f2p: dict[str, str] = {}

    def _add(name: str, vals: np.ndarray, p_name: str, p_arr: np.ndarray | None = None) -> None:
        feats[name] = np.asarray(vals, dtype=np.float64)
        if p_arr is not None:
            pcols[p_name] = np.asarray(p_arr, dtype=np.int8)
        f2p[name] = p_name

    # Group presence columns (every multi-leg spread maps to ALL exact input legs!)
    pcols["pres_rates_10_2"] = combine_presence(p_dgs10, p_dgs2)
    pcols["pres_rates_10_3m"] = combine_presence(p_dgs10, p_dgs3m)
    pcols["pres_rates_5_2"] = combine_presence(p_dgs5, p_dgs2)
    pcols["pres_rates_20_5"] = combine_presence(p_dgs20, p_dgs5)
    pcols["pres_rates_20_2"] = combine_presence(p_dgs20, p_dgs2)
    pcols["pres_rates_10_1"] = combine_presence(p_dgs10, p_dgs1)
    pcols["pres_rates_2_3m"] = combine_presence(p_dgs2, p_dgs3m)
    pcols["pres_rates_30_5"] = combine_presence(p_dgs30, p_dgs5)
    pcols["pres_rates_30_2"] = combine_presence(p_dgs30, p_dgs2)
    pcols["pres_rates_30_10"] = combine_presence(p_dgs30, p_dgs10)
    pcols["pres_ns_level"] = combine_presence(p_dgs3m, p_dgs2, p_dgs5, p_dgs10)
    pcols["pres_ns_curv"] = combine_presence(p_dgs5, p_dgs2, p_dgs10)
    pcols["pres_ns_belly"] = combine_presence(p_dgs5, p_dgs1, p_dgs10)
    pcols["pres_dgs10"] = p_dgs10
    pcols["pres_dgs2"] = p_dgs2
    pcols["pres_credit_moodys"] = combine_presence(p_dbaa, p_daaa)
    pcols["pres_moodys_baa_10y"] = combine_presence(p_dbaa, p_dgs10)
    pcols["pres_moodys_aaa_10y"] = combine_presence(p_daaa, p_dgs10)
    pcols["pres_vix"] = p_vix
    pcols["pres_dff"] = p_dff
    pcols["pres_sofr_dff"] = combine_presence(p_sofr, p_dff)
    pcols["pres_dfii10"] = p_dfii10
    pcols["pres_t10yie"] = p_t10yie
    pcols["pres_t5yifr"] = p_t5yifr
    pcols["pres_tips_slope"] = combine_presence(p_t5yifr, p_t10yie)
    pcols["pres_fed_liq"] = combine_presence(p_walcl, p_tga, p_rrp)
    pcols["pres_energy"] = p_wti
    pcols["pres_brent"] = combine_presence(p_wti, p_brent)
    pcols["pres_natgas"] = p_ng
    pcols["pres_wti_natgas"] = combine_presence(p_wti, p_ng)
    pcols["pres_jpy"] = p_jpy

    # 1. Yield curve & term structure
    yc_10_2 = dgs10 - dgs2
    yc_10_3m = dgs10 - dgs3m
    yc_5_2 = dgs5 - dgs2
    yc_20_5 = dgs20 - dgs5
    yc_20_2 = dgs20 - dgs2
    yc_10_1 = dgs10 - dgs1
    yc_2_3m = dgs2 - dgs3m
    yc_30_5 = dgs30 - dgs5
    yc_30_2 = dgs30 - dgs2
    yc_30_10 = dgs30 - dgs10
    ns_level = 0.25 * (dgs3m + dgs2 + dgs5 + dgs10)
    ns_curv = 2.0 * dgs5 - dgs2 - dgs10
    ns_belly = 2.0 * dgs5 - dgs1 - dgs10

    _add("yc_10y_2y", yc_10_2, "pres_rates_10_2")
    _add("yc_10y_3m", yc_10_3m, "pres_rates_10_3m")
    _add("yc_5y_2y", yc_5_2, "pres_rates_5_2")
    _add("yc_20y_5y", yc_20_5, "pres_rates_20_5")
    _add("yc_20y_2y", yc_20_2, "pres_rates_20_2")
    _add("yc_10y_1y", yc_10_1, "pres_rates_10_1")
    _add("yc_2y_3m", yc_2_3m, "pres_rates_2_3m")
    _add("yc_30y_5y", yc_30_5, "pres_rates_30_5")
    _add("yc_30y_2y", yc_30_2, "pres_rates_30_2")
    _add("yc_30y_10y", yc_30_10, "pres_rates_30_10")
    _add("ns_level_proxy", ns_level, "pres_ns_level")
    _add("ns_curvature_proxy", ns_curv, "pres_ns_curv")
    _add("ns_belly_5y_1y_10y", ns_belly, "pres_ns_belly")

    v10_2 = np.isfinite(yc_10_2)
    v10_3m = np.isfinite(yc_10_3m)
    _add(
        "inv_flag_10y_2y",
        np.where(v10_2, (yc_10_2 < 0.0).astype(np.float64), np.nan),
        "pres_rates_10_2",
    )
    _add(
        "inv_flag_10y_3m",
        np.where(v10_3m, (yc_10_3m < 0.0).astype(np.float64), np.nan),
        "pres_rates_10_3m",
    )
    _add("inv_consec_days_10y_2y", causal_consecutive_true(yc_10_2 < 0.0, v10_2), "pres_rates_10_2")
    _add(
        "inv_consec_days_10y_3m",
        causal_consecutive_true(yc_10_3m < 0.0, v10_3m),
        "pres_rates_10_3m",
    )
    _add("inv_depth_10y_2y", np.where(v10_2, np.maximum(0.0, -yc_10_2), np.nan), "pres_rates_10_2")
    _add(
        "inv_depth_10y_3m", np.where(v10_3m, np.maximum(0.0, -yc_10_3m), np.nan), "pres_rates_10_3m"
    )

    # Rate velocities
    _add("dgs10_vel_21d", causal_diff(dgs10, 21), "pres_dgs10")
    _add("dgs10_vel_63d", causal_diff(dgs10, 63), "pres_dgs10")
    _add("dgs10_vel_252d", causal_diff(dgs10, 252), "pres_dgs10")
    _add("dgs2_vel_21d", causal_diff(dgs2, 21), "pres_dgs2")
    _add("dgs2_vel_63d", causal_diff(dgs2, 63), "pres_dgs2")
    _add("dgs2_vel_252d", causal_diff(dgs2, 252), "pres_dgs2")
    _add("yc_10y_2y_vel_21d", causal_diff(yc_10_2, 21), "pres_rates_10_2")
    _add("yc_10y_2y_vel_63d", causal_diff(yc_10_2, 63), "pres_rates_10_2")
    _add("yc_10y_3m_vel_63d", causal_diff(yc_10_3m, 63), "pres_rates_10_3m")

    # Realized rate volatility (annualized bps)
    dd10 = causal_diff(dgs10, 1) * 100.0
    dd2 = causal_diff(dgs2, 1) * 100.0
    s252 = math.sqrt(252.0)
    rvol10_21 = causal_rolling_std(dd10, 21, min_obs=10) * s252
    rvol10_63 = causal_rolling_std(dd10, 63, min_obs=30) * s252
    rvol2_21 = causal_rolling_std(dd2, 21, min_obs=10) * s252
    rvol2_63 = causal_rolling_std(dd2, 63, min_obs=30) * s252
    _add("dgs10_rvol_21d_bps", rvol10_21, "pres_dgs10")
    _add("dgs10_rvol_63d_bps", rvol10_63, "pres_dgs10")
    _add("dgs2_rvol_21d_bps", rvol2_21, "pres_dgs2")
    _add("dgs2_rvol_63d_bps", rvol2_63, "pres_dgs2")
    rv_ratio = np.where(
        np.isfinite(rvol2_21) & np.isfinite(rvol10_21) & (rvol10_21 > 1e-6),
        rvol2_21 / np.maximum(rvol10_21, 1e-6),
        np.nan,
    )
    _add("rate_vol_slope_2s10s", rv_ratio, "pres_rates_10_2")

    # Trailing causal z-scores & 5y/10y empirical percentiles (strictly past!)
    _add("dgs10_z252", causal_rolling_zscore_past(dgs10, 252, min_obs=60), "pres_dgs10")
    _add("dgs10_pct_5y", causal_rolling_percentile_past(dgs10, 1260, min_obs=120), "pres_dgs10")
    _add("dgs10_pct_10y", causal_rolling_percentile_past(dgs10, 2520, min_obs=252), "pres_dgs10")
    _add("yc_10y_2y_z252", causal_rolling_zscore_past(yc_10_2, 252, min_obs=60), "pres_rates_10_2")
    _add(
        "yc_10y_2y_pct_5y",
        causal_rolling_percentile_past(yc_10_2, 1260, min_obs=120),
        "pres_rates_10_2",
    )
    _add(
        "yc_10y_2y_pct_10y",
        causal_rolling_percentile_past(yc_10_2, 2520, min_obs=252),
        "pres_rates_10_2",
    )
    _add(
        "yc_10y_3m_z252", causal_rolling_zscore_past(yc_10_3m, 252, min_obs=60), "pres_rates_10_3m"
    )
    _add(
        "yc_10y_3m_pct_5y",
        causal_rolling_percentile_past(yc_10_3m, 1260, min_obs=120),
        "pres_rates_10_3m",
    )
    _add("ns_curv_z252", causal_rolling_zscore_past(ns_curv, 252, min_obs=60), "pres_ns_curv")

    # 2. Century valuation (Shiller 1871+), inflation, real yields & business cycle
    cpi_yoy, p_cpi, _ = _get_m("cpi_yoy_pct")
    pcols["pres_shiller"] = _get_m("shiller_div_yield_pct")[1]
    pcols["pres_cpi"] = p_cpi
    pcols["pres_core_pce"] = _get_m("core_pce_yoy_pct")[1]
    pcols["pres_unrate"] = _get_m("unrate_yoy_diff")[1]
    pcols["pres_indpro"] = _get_m("indpro_g1m")[1]
    pcols["pres_payems"] = _get_m("payems_g1m")[1]
    pcols["pres_rsxfs"] = _get_m("rsxfs_g3m")[1]
    pcols["pres_rsafs"] = _get_m("rsafs_g12m")[1]
    pcols["pres_gold"] = _get_m("gold_log_ret_3m")[1]
    pcols["pres_copper"] = _get_m("copper_log_ret_6m")[1]

    monthly_group_specs: tuple[tuple[str, str], ...] = (
        ("shiller_earnings_yield_cape", "pres_shiller"),
        ("excess_cape_yield_pct", "pres_shiller"),
        ("shiller_div_yield_pct", "pres_shiller"),
        ("div_yield_minus_gs10_pct", "pres_shiller"),
        ("shiller_payout_ratio", "pres_shiller"),
        ("shiller_cpi_yoy_pct", "pres_shiller"),
        ("shiller_real_gs10_pct", "pres_shiller"),
        ("shiller_cape_pct_10y", "pres_shiller"),
        ("cpi_yoy_pct", "pres_cpi"),
        ("cpi_3m_ann_pct", "pres_cpi"),
        ("cpi_accel_yoy", "pres_cpi"),
        ("core_pce_yoy_pct", "pres_core_pce"),
        ("sahm_rule_3m_indicator", "pres_unrate"),
        ("unrate_minus_min12m", "pres_unrate"),
        ("sahm_recession_flag", "pres_unrate"),
        ("unrate_yoy_diff", "pres_unrate"),
        ("indpro_g1m", "pres_indpro"),
        ("indpro_g3m", "pres_indpro"),
        ("indpro_g6m", "pres_indpro"),
        ("indpro_g12m", "pres_indpro"),
        ("indpro_accel_3m", "pres_indpro"),
        ("payems_g1m", "pres_payems"),
        ("payems_g3m", "pres_payems"),
        ("payems_g12m", "pres_payems"),
        ("rsxfs_g3m", "pres_rsxfs"),
        ("rsxfs_g12m", "pres_rsxfs"),
        ("rsafs_g12m", "pres_rsafs"),
        ("gold_log_ret_3m", "pres_gold"),
        ("gold_log_ret_12m", "pres_gold"),
        ("copper_log_ret_6m", "pres_copper"),
        ("copper_log_ret_12m", "pres_copper"),
    )
    for m_name, p_key in monthly_group_specs:
        mv, _mp, _ = _get_m(m_name)
        _add(m_name, mv, p_key)

    pcols["pres_real_dff"] = combine_presence(p_dff, p_cpi)
    pcols["pres_real_dgs10"] = combine_presence(p_dgs10, p_cpi)
    pcols["pres_real_wedge"] = combine_presence(p_dfii10, p_dgs10, p_cpi)
    real_dff = dff - cpi_yoy
    real_dgs10 = dgs10 - cpi_yoy
    _add("real_dff_pct", real_dff, "pres_real_dff")
    _add("real_dgs10_cpi_pct", real_dgs10, "pres_real_dgs10")
    _add("dfii10_real_yield_pct", dfii10, "pres_dfii10")
    _add("t10yie_breakeven_pct", t10yie, "pres_t10yie")
    _add("t5yifr_fwd_infl_pct", t5yifr, "pres_t5yifr")
    _add("infl_exp_slope_5y5y_minus_10y", t5yifr - t10yie, "pres_tips_slope")
    _add("real_yield_wedge_tips_vs_cpi", dfii10 - real_dgs10, "pres_real_wedge")

    # Monetary policy cycle
    dff_d1 = causal_diff(dff, 1)
    dff_c63 = causal_diff(dff, 63)
    dff_c126 = causal_diff(dff, 126)
    dff_c252 = causal_diff(dff, 252)
    _add("dff_level_pct", dff, "pres_dff")
    _add("dff_chg_63d", dff_c63, "pres_dff")
    _add("dff_chg_252d", dff_c252, "pres_dff")
    _add(
        "dff_flat_run_days",
        causal_consecutive_true(np.abs(dff_d1) < 0.05, np.isfinite(dff_d1)),
        "pres_dff",
    )
    mon_reg = np.where(
        np.isfinite(dff_c126),
        np.where(dff_c126 >= 0.25, 1.0, np.where(dff_c126 <= -0.25, -1.0, 0.0)),
        np.nan,
    )
    _add("monetary_policy_regime", mon_reg, "pres_dff")
    _add("sofr_minus_dff_bps", (sofr - dff) * 100.0, "pres_sofr_dff")
    _add("fed_net_liq_chg_20d_pct", causal_log_ret(netliq, 20) * 100.0, "pres_fed_liq")
    _add("fed_net_liq_z252", causal_rolling_zscore_past(netliq, 252, min_obs=60), "pres_fed_liq")
    # All three balance-sheet series (walcl_usd, wtregen_usd, rrp_usd) are already in USD.
    rrp_ratio = np.where(
        np.isfinite(rrp) & np.isfinite(walcl) & (walcl > 0.0),
        rrp / np.maximum(walcl, 1e-9),
        np.nan,
    )
    tga_ratio = np.where(
        np.isfinite(wtregen) & np.isfinite(walcl) & (walcl > 0.0),
        wtregen / np.maximum(walcl, 1e-9),
        np.nan,
    )
    _add("rrp_to_walcl_ratio", rrp_ratio, "pres_fed_liq")
    _add("tga_to_walcl_ratio", tga_ratio, "pres_fed_liq")

    # 3. Credit & strictly-causal Financial Stress Index (replaces quarantined Kalman NFCI/ANFCI!)
    baa_aaa = dbaa - daaa
    baa_div_aaa = np.where(
        np.isfinite(dbaa) & np.isfinite(daaa) & (daaa > 0.0),
        dbaa / np.maximum(daaa, 1e-9),
        np.nan,
    )
    _add("moodys_baa_aaa_pct", baa_aaa, "pres_credit_moodys")
    _add("moodys_baa_aaa_diff_5d", causal_diff(baa_aaa, 5), "pres_credit_moodys")
    _add("moodys_baa_aaa_diff_21d", causal_diff(baa_aaa, 21), "pres_credit_moodys")
    _add("moodys_baa_aaa_diff_63d", causal_diff(baa_aaa, 63), "pres_credit_moodys")
    _add("moodys_baa_aaa_diff_252d", causal_diff(baa_aaa, 252), "pres_credit_moodys")
    _add("moodys_baa_daaa_ratio", baa_div_aaa, "pres_credit_moodys")
    _add("moodys_baa_10y_pct", dbaa - dgs10, "pres_moodys_baa_10y")
    _add("moodys_aaa_10y_pct", daaa - dgs10, "pres_moodys_aaa_10y")
    _add(
        "moodys_spread_rvol_21d",
        causal_rolling_std(causal_diff(baa_aaa, 1), 21, min_obs=10) * s252,
        "pres_credit_moodys",
    )
    z_credit = causal_rolling_zscore_past(baa_aaa, 252, min_obs=60)
    _add("moodys_spread_z252", z_credit, "pres_credit_moodys")
    _add(
        "moodys_spread_pct_5y",
        causal_rolling_percentile_past(baa_aaa, 1260, min_obs=120),
        "pres_credit_moodys",
    )
    _add(
        "moodys_spread_pct_10y",
        causal_rolling_percentile_past(baa_aaa, 2520, min_obs=252),
        "pres_credit_moodys",
    )

    # FX vol basket (needed for FSI_causal too!)
    r_cny_1 = causal_log_ret(usdcny, 1)
    r_jpy_1 = causal_log_ret(usdjpy, 1)
    r_eur_1 = causal_log_ret(eurusd, 1)
    r_dtw_1 = causal_log_ret(dtwex, 1)
    rv_cny_21 = causal_rolling_std(r_cny_1, 21, min_obs=10) * s252
    rv_jpy_21 = causal_rolling_std(r_jpy_1, 21, min_obs=10) * s252
    rv_eur_21 = causal_rolling_std(r_eur_1, 21, min_obs=10) * s252
    rv_dtw_21 = causal_rolling_std(r_dtw_1, 21, min_obs=10) * s252
    fx_stack = np.vstack([rv_jpy_21, rv_cny_21, rv_eur_21])
    fx_cnt = np.sum(np.isfinite(fx_stack), axis=0)
    fx_sum = np.nansum(fx_stack, axis=0)
    fx_rv_basket = np.where(fx_cnt >= 1, fx_sum / np.maximum(fx_cnt, 1), np.nan)
    pcols["pres_fx_basket"] = _any_active_presence(
        (np.isfinite(rv_jpy_21), p_jpy),
        (np.isfinite(rv_cny_21), p_cny),
        (np.isfinite(rv_eur_21), p_eur),
    )
    z_fx = causal_rolling_zscore_past(fx_rv_basket, 252, min_obs=60)

    log_vix = np.where(np.isfinite(vix) & (vix > 0.0), np.log(np.maximum(vix, 1e-12)), np.nan)
    z_vix = causal_rolling_zscore_past(log_vix, 252, min_obs=60)
    # Curve inversion stress: prefer -(10Y-3M), fallback -(10Y-2Y) before 1981
    curve_inv_raw = np.where(np.isfinite(yc_10_3m), -yc_10_3m, -yc_10_2)
    z_curve = causal_rolling_zscore_past(curve_inv_raw, 252, min_obs=60)
    log_rvol10 = np.where(
        np.isfinite(rvol10_21) & (rvol10_21 > 0.0),
        np.log(np.maximum(rvol10_21, 1e-9)),
        np.nan,
    )
    z_rvol = causal_rolling_zscore_past(log_rvol10, 252, min_obs=60)

    fsi_comp = np.vstack([z_credit, z_vix, z_curve, z_fx, z_rvol])
    fsi_n = np.sum(np.isfinite(fsi_comp), axis=0)
    fsi_sum = np.nansum(fsi_comp, axis=0)
    fsi_causal = np.where(fsi_n >= 2, fsi_sum / np.maximum(fsi_n, 1), np.nan)
    p_curve_leg = np.where(
        np.isfinite(yc_10_3m), pcols["pres_rates_10_3m"], pcols["pres_rates_10_2"]
    ).astype(np.int8)
    p_fsi_raw = _any_active_presence(
        (np.isfinite(z_credit), pcols["pres_credit_moodys"]),
        (np.isfinite(z_vix), p_vix),
        (np.isfinite(z_curve), p_curve_leg),
        (np.isfinite(z_fx), pcols["pres_fx_basket"]),
        (np.isfinite(z_rvol), p_dgs10),
    )
    p_fsi = np.where(np.isfinite(fsi_causal), p_fsi_raw, PRESENCE_ERA_ABSENT).astype(np.int8)
    _add("fsi_causal", fsi_causal, "pres_fsi_causal", p_fsi)
    _add(
        "fsi_causal_n_components",
        np.where(fsi_n >= 2, fsi_n.astype(np.float64), np.nan),
        "pres_fsi_causal",
    )
    _add("fsi_causal_diff_5d", causal_diff(fsi_causal, 5), "pres_fsi_causal")
    _add("fsi_causal_diff_21d", causal_diff(fsi_causal, 21), "pres_fsi_causal")
    _add(
        "fsi_causal_pct_5y",
        causal_rolling_percentile_past(fsi_causal, 1260, min_obs=120),
        "pres_fsi_causal",
    )

    _add("vix_level", vix, "pres_vix")
    _add("vix_log_ret_1d", causal_log_ret(vix, 1), "pres_vix")
    _add(
        "vix_rvol_21d",
        causal_rolling_std(causal_log_ret(vix, 1), 21, min_obs=10) * s252,
        "pres_vix",
    )
    _add("vix_z252", z_vix, "pres_vix")
    _add("vix_pct_5y", causal_rolling_percentile_past(vix, 1260, min_obs=120), "pres_vix")
    log_epu = np.where(np.isfinite(epu) & (epu > 0.0), np.log(np.maximum(epu, 1e-12)), np.nan)
    _add("epu_log_ma21_causal", causal_rolling_mean(log_epu, 21, min_obs=7), "pres_epu", p_epu)
    _add("epu_z252", causal_rolling_zscore_past(log_epu, 252, min_obs=60), "pres_epu")
    ted_z = causal_rolling_zscore_past(ted, 252, min_obs=60)
    p_ted_eff = np.where(np.isfinite(ted_z), p_ted, PRESENCE_ERA_ABSENT).astype(np.int8)
    _add("ted_spread_z252", ted_z, "pres_ted", p_ted_eff)
    _add("stlfsi4_level", stlfsi4, "pres_stlfsi4", p_stl)

    # 4. Cross-asset commodities, precious ratios & FX
    _add("wti_log_ret_21d", causal_log_ret(wti, 21), "pres_energy")
    _add("wti_log_ret_63d", causal_log_ret(wti, 63), "pres_energy")
    _add("wti_log_ret_252d", causal_log_ret(wti, 252), "pres_energy")
    _add(
        "wti_rvol_21d",
        causal_rolling_std(causal_log_ret(wti, 1), 21, min_obs=10) * s252,
        "pres_energy",
    )
    wb_spr = np.where(
        np.isfinite(wti) & np.isfinite(brent) & (brent > 0.0),
        (wti - brent) / np.maximum(brent, 1e-9),
        np.nan,
    )
    _add("wti_brent_spread_ratio", wb_spr, "pres_brent")
    _add("natgas_log_ret_21d", causal_log_ret(ng, 21), "pres_natgas")
    _add(
        "natgas_rvol_21d",
        causal_rolling_std(causal_log_ret(ng, 1), 21, min_obs=10) * s252,
        "pres_natgas",
    )
    wti_ng = np.where(
        np.isfinite(wti) & np.isfinite(ng) & (wti > 0.0) & (ng > 0.0),
        np.log(np.maximum(wti, 1e-9)) - np.log(np.maximum(ng, 1e-9)),
        np.nan,
    )
    _add("log_wti_to_natgas_ratio", wti_ng, "pres_wti_natgas")

    gold_lvl, p_gold_l, _ = _get_m("gold_level_usd")
    cop_lvl, p_cop_l, _ = _get_m("copper_level_usd")
    pcols["pres_wti_gold"] = combine_presence(p_wti, p_gold_l)
    pcols["pres_cop_gold"] = combine_presence(p_cop_l, p_gold_l)
    _add(
        "log_wti_to_gold_ratio",
        np.where(
            np.isfinite(wti) & np.isfinite(gold_lvl) & (wti > 0.0) & (gold_lvl > 0.0),
            np.log(np.maximum(wti, 1e-9)) - np.log(np.maximum(gold_lvl, 1e-9)),
            np.nan,
        ),
        "pres_wti_gold",
    )
    _add(
        "log_copper_to_gold_ratio",
        np.where(
            np.isfinite(cop_lvl) & np.isfinite(gold_lvl) & (cop_lvl > 0.0) & (gold_lvl > 0.0),
            np.log(np.maximum(cop_lvl, 1e-9)) - np.log(np.maximum(gold_lvl, 1e-9)),
            np.nan,
        ),
        "pres_cop_gold",
    )

    _add("usdcny_ret_21d", causal_log_ret(usdcny, 21), "pres_cny", p_cny)
    _add("usdcny_ret_63d", causal_log_ret(usdcny, 63), "pres_cny")
    _add("usdcny_rvol_21d", rv_cny_21, "pres_cny")
    _add("usdjpy_ret_21d", causal_log_ret(usdjpy, 21), "pres_jpy")
    _add("usdjpy_ret_63d", causal_log_ret(usdjpy, 63), "pres_jpy")
    _add("usdjpy_rvol_21d", rv_jpy_21, "pres_jpy")
    _add("eurusd_ret_21d", causal_log_ret(eurusd, 21), "pres_eur", p_eur)
    _add("eurusd_ret_63d", causal_log_ret(eurusd, 63), "pres_eur")
    _add("eurusd_rvol_21d", rv_eur_21, "pres_eur")
    _add("dtwex_ret_21d", causal_log_ret(dtwex, 21), "pres_dtwex", p_dtwex)
    _add("dtwex_ret_63d", causal_log_ret(dtwex, 63), "pres_dtwex")
    _add("dtwex_rvol_21d", rv_dtw_21, "pres_dtwex")
    _add("fx_basket_rvol_21d", fx_rv_basket, "pres_fx_basket")
    _add("fx_basket_stress_z252", z_fx, "pres_fx_basket")

    # Gate single-feature group presence columns by feature finiteness (lossless exactness)
    grp_members: dict[str, list[str]] = {}
    for fn, pn in f2p.items():
        grp_members.setdefault(pn, []).append(fn)
    for pn, members in grp_members.items():
        if len(members) == 1:
            pcols[pn] = np.where(
                np.isfinite(feats[members[0]]), pcols[pn], PRESENCE_ERA_ABSENT
            ).astype(np.int8)

    return feats, pcols, f2p, max_av, min_av


def build_macro_curve_credit_cycle_encyclopedia(
    sealed_root: Path,
    base_dir: Path,
    fred_b_dir: Path,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Build Mode A (``1871..2023-12-29``) & Mode B (``2024-01-02..HOY``) macro encyclopedia."""
    d2_a = sealed_root / "v15_clean_data_layer/modeA_pre2024"
    b9_a = sealed_root / "v15_high_density_sources/modeA_pre2024/pack1_fred"
    b9_b = sealed_root / "v15_high_density_sources/modeB_2024plus/pack1_fred"
    ext_fred = base_dir / "external_v14/macros_fred"

    def _d2_plus_b(sid: str) -> tuple[np.ndarray, np.ndarray]:
        return _concat_series(
            _load_ts_series_parquet(d2_a / "macro_fred" / f"{sid}.parquet"),
            _load_ts_series_parquet(fred_b_dir / f"{sid}_modeB.parquet"),
        )

    def _b9_pair(fname: str, val_col: str = "value") -> tuple[np.ndarray, np.ndarray]:
        return _concat_series(
            _load_ts_series_parquet(b9_a / fname, val_col=val_col),
            _load_ts_series_parquet(b9_b / fname, val_col=val_col),
        )

    daily_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "DGS10": _d2_plus_b("DGS10"),
        "DGS2": _d2_plus_b("DGS2"),
        "DGS3MO": _d2_plus_b("DGS3MO"),
        "DGS5": _d2_plus_b("DGS5"),
        "DGS1": _concat_series(
            _load_ext_v14_daily_fred_mode_a(ext_fred / "DGS1.parquet"),
            _load_ts_series_parquet(fred_b_dir / "DGS1_modeB.parquet"),
        ),
        "DGS20": _concat_series(
            _load_ext_v14_daily_fred_mode_a(ext_fred / "DGS20.parquet"),
            _load_ts_series_parquet(fred_b_dir / "DGS20_modeB.parquet"),
        ),
        "DGS30": _load_ts_series_parquet(fred_b_dir / "DGS30_modeB.parquet"),
        "DFII10": _d2_plus_b("DFII10"),
        "DBAA": _d2_plus_b("DBAA"),
        "DAAA": _d2_plus_b("DAAA"),
        "DHHNGSP": _d2_plus_b("DHHNGSP"),
        "DTWEXBGS": _d2_plus_b("DTWEXBGS"),
        # Repaired D2 VIX.parquet close in Mode A + live harvested VIXCLS in Mode B!
        "VIX": _concat_series(
            _load_ts_series_parquet(d2_a / "macro_cboe/VIX.parquet", val_col="close"),
            _load_ts_series_parquet(fred_b_dir / "VIXCLS_modeB.parquet"),
        ),
        "T10YIE": _b9_pair("fred_T10YIE.parquet"),
        "T5YIFR": _b9_pair("fred_T5YIFR.parquet"),
        "DFF": _b9_pair("fred_DFF.parquet"),
        "SOFR": _b9_pair("fred_SOFR.parquet"),
        "DCOILWTICO": _b9_pair("fred_DCOILWTICO.parquet"),
        "DCOILBRENTEU": _b9_pair("fred_DCOILBRENTEU.parquet"),
        "DEXCHUS": _b9_pair("fred_DEXCHUS.parquet"),
        "DEXJPUS": _b9_pair("fred_DEXJPUS.parquet"),
        "DEXUSEU": _b9_pair("fred_DEXUSEU.parquet"),
        "USEPUINDXD": _b9_pair("fred_USEPUINDXD.parquet"),
        "TEDRATE": _load_ts_series_parquet(b9_a / "fred_TEDRATE.parquet"),
        "STLFSI4": _b9_pair("fred_STLFSI4.parquet"),
        "WALCL": _b9_pair("fed_net_liquidity.parquet", val_col="walcl_usd"),
        "WTREGEN": _b9_pair("fed_net_liquidity.parquet", val_col="wtregen_usd"),
        "RRPONTSYD": _b9_pair("fed_net_liquidity.parquet", val_col="rrp_usd"),
        "FED_NET_LIQ": _b9_pair("fed_net_liquidity.parquet", val_col="fed_net_liquidity_usd"),
    }

    # Monthly series reindexed onto DENSE CONTIGUOUS (year, month) calendar grids BEFORE
    # any 1m/3m/6m/12m lag or Sahm indicator so missing months (e.g. 2025-10-01 in FRED
    # CPIAUCSL & UNRATE) never distort lag horizons!
    monthly_gaps: dict[str, list[str]] = {}

    def _d2_plus_b_monthly(
        sid: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ods, avs, vvs = _concat_monthly_series(
            _load_monthly_series_parquet(d2_a / "macro_fred" / f"{sid}.parquet"),
            _load_monthly_series_parquet(fred_b_dir / f"{sid}_modeB.parquet"),
        )
        dym, dav, dv, hobs = reindex_monthly_series_calendar(ods, avs, vvs)
        gaps = _missing_months_from_dense(dym, hobs)
        if gaps:
            monthly_gaps[sid] = gaps
        return dav, dv, hobs

    def _obs_pair(
        dense_av: np.ndarray, derived_dense: np.ndarray, has_obs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        return dense_av[has_obs].copy(), derived_dense[has_obs].copy()

    sh_t = pq.read_table(d2_a / "macro_shiller/shiller_ie_data_pit4m.parquet")
    sh_ods = [str(x)[:10] for x in sh_t["obs_date"].to_pylist()]
    sh_av_raw = sh_t["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
    sh_ym, sh_dav, sh_p, sh_hobs = reindex_monthly_series_calendar(
        sh_ods, sh_av_raw, sh_t["sp_price"].to_numpy(zero_copy_only=False).astype(np.float64)
    )
    sh_gaps = _missing_months_from_dense(sh_ym, sh_hobs)
    if sh_gaps:
        monthly_gaps["SHILLER"] = sh_gaps
    sh_ym_min = int(sh_ym[0])
    sh_span = int(sh_ym.shape[0])

    def _sh_dense(col: str) -> np.ndarray:
        arr = np.full(sh_span, np.nan, dtype=np.float64)
        vals = sh_t[col].to_numpy(zero_copy_only=False).astype(np.float64)
        for ds, vv in zip(sh_ods, vals, strict=True):
            if math.isfinite(float(vv)):
                pos = int(ds[:4]) * 12 + (int(ds[5:7]) - 1) - sh_ym_min
                if 0 <= pos < sh_span:
                    arr[pos] = float(vv)
        return arr

    sh_d = _sh_dense("dividend")
    sh_e = _sh_dense("earnings")
    sh_cpi = _sh_dense("cpi")
    sh_gs10 = _sh_dense("gs10")
    sh_cape = _sh_dense("cape")
    sh_av = sh_dav[sh_hobs].copy()

    sh_ey = np.where(
        np.isfinite(sh_cape) & (sh_cape > 0.0), 100.0 / np.maximum(sh_cape, 1e-9), np.nan
    )
    sh_ecy = sh_ey - sh_gs10
    sh_dy = np.where(
        np.isfinite(sh_d) & np.isfinite(sh_p) & (sh_p > 0.0),
        100.0 * sh_d / np.maximum(sh_p, 1e-9),
        np.nan,
    )
    sh_dy_spr = sh_dy - sh_gs10
    sh_payout = np.where(
        np.isfinite(sh_d) & np.isfinite(sh_e) & (sh_e > 1e-6),
        np.clip(sh_d / np.maximum(sh_e, 1e-6), 0.0, 5.0),
        np.nan,
    )
    sh_cpi_yoy = causal_log_ret(sh_cpi, 12) * 100.0
    sh_real_gs10 = sh_gs10 - sh_cpi_yoy
    sh_cape_p10y = causal_rolling_percentile_past(sh_cape, 120, min_obs=36)

    cpi_dav, cpi_dv, cpi_hobs = _d2_plus_b_monthly("CPIAUCSL")
    cpi_yoy = (np.exp(causal_log_ret(cpi_dv, 12)) - 1.0) * 100.0
    cpi_3m_ann = (np.exp(causal_log_ret(cpi_dv, 3) * 4.0) - 1.0) * 100.0
    cpi_acc = causal_diff(cpi_yoy, 3)

    pce_dav, pce_dv, pce_hobs = _d2_plus_b_monthly("PCEPILFE")
    pce_yoy = (np.exp(causal_log_ret(pce_dv, 12)) - 1.0) * 100.0

    un_dav, un_dv, un_hobs = _d2_plus_b_monthly("UNRATE")
    sahm_3m, un_min12, sahm_flg = compute_sahm_rule_monthly(un_dv)
    un_yoy = causal_diff(un_dv, 12)

    ip_dav, ip_dv, ip_hobs = _d2_plus_b_monthly("INDPRO")
    ip_av = ip_dav[ip_hobs].copy()
    ip_g1 = causal_log_ret(ip_dv, 1) * 100.0
    ip_g3 = causal_log_ret(ip_dv, 3) * 100.0
    ip_g6 = causal_log_ret(ip_dv, 6) * 100.0
    ip_g12 = causal_log_ret(ip_dv, 12) * 100.0
    ip_acc = causal_diff(ip_g3, 3)

    pe_dav, pe_dv, pe_hobs = _d2_plus_b_monthly("PAYEMS")
    rx_dav, rx_dv, rx_hobs = _d2_plus_b_monthly("RSXFS")
    ra_dav, ra_dv, ra_hobs = _d2_plus_b_monthly("RSAFS")

    g_ods, g_avs, g_vvs = _load_monthly_series_parquet(d2_a / "macro_wb/wb_gold_monthly.parquet")
    g_ym, g_dav, g_dv, g_hobs = reindex_monthly_series_calendar(g_ods, g_avs, g_vvs)
    g_gaps = _missing_months_from_dense(g_ym, g_hobs)
    if g_gaps:
        monthly_gaps["WB_GOLD"] = g_gaps

    cp_ods, cp_avs, cp_vvs = _concat_monthly_series(
        _load_monthly_series_parquet(b9_a / "fred_PCOPPUSDM.parquet"),
        _load_monthly_series_parquet(b9_b / "fred_PCOPPUSDM.parquet"),
    )
    cp_ym, cp_dav, cp_dv, cp_hobs = reindex_monthly_series_calendar(cp_ods, cp_avs, cp_vvs)
    cp_gaps = _missing_months_from_dense(cp_ym, cp_hobs)
    if cp_gaps:
        monthly_gaps["PCOPPUSDM"] = cp_gaps

    monthly_raw: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "shiller_earnings_yield_cape": _obs_pair(sh_dav, sh_ey, sh_hobs),
        "excess_cape_yield_pct": _obs_pair(sh_dav, sh_ecy, sh_hobs),
        "shiller_div_yield_pct": _obs_pair(sh_dav, sh_dy, sh_hobs),
        "div_yield_minus_gs10_pct": _obs_pair(sh_dav, sh_dy_spr, sh_hobs),
        "shiller_payout_ratio": _obs_pair(sh_dav, sh_payout, sh_hobs),
        "shiller_cpi_yoy_pct": _obs_pair(sh_dav, sh_cpi_yoy, sh_hobs),
        "shiller_real_gs10_pct": _obs_pair(sh_dav, sh_real_gs10, sh_hobs),
        "shiller_cape_pct_10y": _obs_pair(sh_dav, sh_cape_p10y, sh_hobs),
        "cpi_yoy_pct": _obs_pair(cpi_dav, cpi_yoy, cpi_hobs),
        "cpi_3m_ann_pct": _obs_pair(cpi_dav, cpi_3m_ann, cpi_hobs),
        "cpi_accel_yoy": _obs_pair(cpi_dav, cpi_acc, cpi_hobs),
        "core_pce_yoy_pct": _obs_pair(pce_dav, pce_yoy, pce_hobs),
        "sahm_rule_3m_indicator": _obs_pair(un_dav, sahm_3m, un_hobs),
        "unrate_minus_min12m": _obs_pair(un_dav, un_min12, un_hobs),
        "sahm_recession_flag": _obs_pair(un_dav, sahm_flg, un_hobs),
        "unrate_yoy_diff": _obs_pair(un_dav, un_yoy, un_hobs),
        "indpro_g1m": _obs_pair(ip_dav, ip_g1, ip_hobs),
        "indpro_g3m": _obs_pair(ip_dav, ip_g3, ip_hobs),
        "indpro_g6m": _obs_pair(ip_dav, ip_g6, ip_hobs),
        "indpro_g12m": _obs_pair(ip_dav, ip_g12, ip_hobs),
        "indpro_accel_3m": _obs_pair(ip_dav, ip_acc, ip_hobs),
        "payems_g1m": _obs_pair(pe_dav, causal_log_ret(pe_dv, 1) * 100.0, pe_hobs),
        "payems_g3m": _obs_pair(pe_dav, causal_log_ret(pe_dv, 3) * 100.0, pe_hobs),
        "payems_g12m": _obs_pair(pe_dav, causal_log_ret(pe_dv, 12) * 100.0, pe_hobs),
        "rsxfs_g3m": _obs_pair(rx_dav, causal_log_ret(rx_dv, 3) * 100.0, rx_hobs),
        "rsxfs_g12m": _obs_pair(rx_dav, causal_log_ret(rx_dv, 12) * 100.0, rx_hobs),
        "rsafs_g12m": _obs_pair(ra_dav, causal_log_ret(ra_dv, 12) * 100.0, ra_hobs),
        "gold_level_usd": _obs_pair(g_dav, g_dv, g_hobs),
        "gold_log_ret_3m": _obs_pair(g_dav, causal_log_ret(g_dv, 3) * 100.0, g_hobs),
        "gold_log_ret_12m": _obs_pair(g_dav, causal_log_ret(g_dv, 12) * 100.0, g_hobs),
        "copper_level_usd": _obs_pair(cp_dav, cp_dv, cp_hobs),
        "copper_log_ret_6m": _obs_pair(cp_dav, causal_log_ret(cp_dv, 6) * 100.0, cp_hobs),
        "copper_log_ret_12m": _obs_pair(cp_dav, causal_log_ret(cp_dv, 12) * 100.0, cp_hobs),
    }

    # Build canonical 1871 -> HOY decision timestamp grid (unique sorted calendar days -> XNYS open)
    kf_a = pq.read_table(
        sealed_root
        / "v15_high_density_sources"
        / "modeA_pre2024/pack3_ken_french/ken_french_daily_factors.parquet",
        columns=["avail_ts_ns"],
    )["avail_ts_ns"].to_numpy(zero_copy_only=False)
    grid_parts = [
        sh_av[sh_av < int(kf_a.min())],
        ip_av[ip_av < int(kf_a.min())],
        kf_a.astype(np.int64),
        daily_raw["DGS10"][0],
        daily_raw["DFF"][0],
        daily_raw["DBAA"][0],
        daily_raw["T10YIE"][0],
    ]
    # Deduplicate to one canonical decision point per UTC calendar date (taking max ts on same day)
    all_ts = np.unique(np.concatenate([g for g in grid_parts if g.size > 0]))
    day_key = np.floor_divide(all_ts, np.int64(NS_PER_DAY))
    keep_last = np.empty(all_ts.size, dtype=bool)
    keep_last[:-1] = day_key[:-1] != day_key[1:]
    keep_last[-1] = True
    grid_ts_ns = all_ts[keep_last]
    grid_days = day_key[keep_last]

    aligned_d = {k: causal_asof_align(grid_ts_ns, av, vv) for k, (av, vv) in daily_raw.items()}
    # preserve_nan_obs=True ensures an observed release whose exact calendar base month (e.g.
    # 2025-10-01) is absent emits honest NaN + ERA_ABSENT (-1) rather than stale carry!
    aligned_m = {
        k: causal_asof_align(grid_ts_ns, av, vv, preserve_nan_obs=True)
        for k, (av, vv) in monthly_raw.items()
    }

    feats, pcols, f2p, max_av, min_av = compute_macro_encyclopedia_features_from_aligned(
        grid_ts_ns, aligned_d, monthly_precomputed=aligned_m
    )

    # Filter out any pre-inception rows where max_av == INT64_MIN, and guarantee Mode B rows
    # have max_av >= SEAL_CUTOFF_TS_NS (never advance a stale 2023 avail timestamp into Mode B!).
    i64_min = np.iinfo(np.int64).min
    valid_row = max_av > i64_min
    is_mode_a = valid_row & (grid_ts_ns < SEAL_CUTOFF_TS_NS) & (max_av < SEAL_CUTOFF_TS_NS)
    is_mode_b = valid_row & (grid_ts_ns >= SEAL_CUTOFF_TS_NS) & (max_av >= SEAL_CUTOFF_TS_NS)

    decision_dates = [epoch_day_to_iso(int(d)) for d in grid_days]
    avail_dates = [
        epoch_day_to_iso(int(int(x) // NS_PER_DAY)) if x > i64_min else "" for x in max_av
    ]
    era_labels = [
        "PRE_1926_SHILLER"
        if ds < "1926-01-01"
        else (
            "CENTURY_1926_1999"
            if ds < "2000-01-01"
            else ("MODERN_2000_2023" if ds < "2024-01-01" else "HOLDOUT_2024_PLUS")
        )
        for ds in decision_dates
    ]

    feat_list = list(feats.keys())
    exact_pmap: dict[str, str] = {}

    def _slice_tbl(mask: np.ndarray) -> pa.Table:
        idx = np.flatnonzero(mask)
        cols_dict: dict[str, pa.Array] = {
            "decision_date": pa.array([decision_dates[i] for i in idx], type=pa.large_string()),
            "avail_date": pa.array([avail_dates[i] for i in idx], type=pa.large_string()),
            "decision_ts_ns": pa.array(grid_ts_ns[idx], type=pa.int64()),
            "avail_ts_ns": pa.array(max_av[idx], type=pa.int64()),
            "oldest_active_avail_ts_ns": pa.array(min_av[idx], type=pa.int64()),
            "era_regime": pa.array([era_labels[i] for i in idx], type=pa.large_string()),
        }
        for pn in sorted(pcols):
            cols_dict[pn] = pa.array(pcols[pn][idx], type=pa.int8())
        for fn in feat_list:
            fv_s = feats[fn][idx]
            cols_dict[fn] = pa.array(fv_s, type=pa.float64())
            # Use native per-series monthly aligned presence when available so missing base lag
            # on one derived feature (e.g. cpi_3m_ann_pct on 2026-03-03) stays independent!
            base_p = aligned_m[fn][1][idx] if fn in aligned_m else pcols[f2p[fn]][idx]
            ec = per_feature_era_col(fn)
            exact_pmap[fn] = ec
            era_s = np.where(np.isfinite(fv_s), base_p, PRESENCE_ERA_ABSENT).astype(np.int8)
            cols_dict[ec] = pa.array(era_s, type=pa.int8())
        return pa.table(cols_dict)

    raw_a = _slice_tbl(is_mode_a)
    raw_b = _slice_tbl(is_mode_b)

    # Preserve DGS30 Mode B spreads honestly even though DGS30 is 100% ERA_ABSENT in Mode A
    mode_b_only_preserve = frozenset({"yc_30y_5y", "yc_30y_2y", "yc_30y_10y"})
    tbl_a, tbl_b, gate = run_mode_a_anti_noise_gate(
        raw_a,
        raw_b,
        feature_cols=feat_list,
        presence_map=exact_pmap,
        group_presence_map=f2p,
        table_name="macro_curve_credit_cycle_encyclopedia",
        preserve_mode_b_only=mode_b_only_preserve,
        require_zero_active_nonfinite=True,
    )
    gate["monthly_calendar_gaps_detected"] = monthly_gaps

    # Compute explicit FSI_causal vs quarantined NFCI VR(5) comparison on Mode A!
    fsi_a = tbl_a["fsi_causal"].to_numpy(zero_copy_only=False)
    fsi_daily_vr5 = compute_variance_ratio(fsi_a, k=5)
    fsi_weekly_vr5 = compute_variance_ratio(fsi_a[np.isfinite(fsi_a)][::5], k=5)
    nfci_p = b9_a / "fred_NFCI.parquet"
    nfci_vr5 = (
        compute_variance_ratio(pq.read_table(nfci_p, columns=["value"])["value"].to_numpy(), k=5)
        if nfci_p.is_file()
        else math.nan
    )
    gate["fsi_causal_vs_nfci_vr5_modeA"] = {
        "fsi_causal_daily_vr5": round(fsi_daily_vr5, 4) if math.isfinite(fsi_daily_vr5) else None,
        "fsi_causal_weekly_5d_vr5": round(fsi_weekly_vr5, 4)
        if math.isfinite(fsi_weekly_vr5)
        else None,
        "quarantined_nfci_weekly_vr5": round(nfci_vr5, 4) if math.isfinite(nfci_vr5) else None,
    }
    return tbl_a, tbl_b, gate


# ---------------------------------------------------------------------------
# Part 2.2 — FM-8 Per-Market Breadth, Microstructure, Factors & #2512 Physics
# ---------------------------------------------------------------------------


def _two_pass_col_std_skew(ring: np.ndarray, min_obs: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact two-pass FP64 column-wise ``(std, fisher_skew)`` over ``[W, K]`` with NaN support."""
    fin = np.isfinite(ring)
    cnt = np.sum(fin, axis=0)
    k = ring.shape[1]
    std_out = np.full(k, np.nan, dtype=np.float64)
    skew_out = np.full(k, np.nan, dtype=np.float64)
    ok = cnt >= min_obs
    if not bool(np.any(ok)):
        return std_out, skew_out
    sub = np.where(fin[:, ok], ring[:, ok], 0.0)
    c_ok = cnt[ok].astype(np.float64)
    mu = np.sum(sub, axis=0) / c_ok
    dx = np.where(fin[:, ok], ring[:, ok] - mu[None, :], 0.0)
    m2 = np.sum(dx * dx, axis=0)
    var_s = m2 / (c_ok - 1.0)
    sd = np.sqrt(np.maximum(var_s, 0.0))
    std_out[ok] = sd
    pos_sd = sd > 1e-12
    if bool(np.any(pos_sd)):
        m2_pop = m2[pos_sd] / c_ok[pos_sd]
        m3_pop = np.sum((dx[:, pos_sd]) ** 3, axis=0) / c_ok[pos_sd]
        sk = m3_pop / np.power(np.maximum(m2_pop, 1e-30), 1.5)
        ok_idx = np.flatnonzero(ok)[pos_sd]
        skew_out[ok_idx] = sk
    return std_out, skew_out


def _nan_row_median(mat: np.ndarray, min_obs: int = 3) -> np.ndarray:
    """Fast column-wise nanmedian over ``[W, K]`` requiring ``>= min_obs`` finite entries."""
    fin = np.isfinite(mat)
    cnt = np.sum(fin, axis=0)
    out = np.full(mat.shape[1], np.nan, dtype=np.float64)
    ok = cnt >= min_obs
    if not bool(np.any(ok)):
        return out
    sub = mat[:, ok]
    # Fast path for columns with zero NaNs
    full = cnt[ok] == mat.shape[0]
    ok_idx = np.flatnonzero(ok)
    if bool(np.any(full)):
        out[ok_idx[full]] = np.median(sub[:, full], axis=0)
    part = ~full
    if bool(np.any(part)):
        # Sort with +inf for NaN and pick exact middle elements
        ps = np.where(np.isfinite(sub[:, part]), sub[:, part], np.inf)
        ps.sort(axis=0)
        pcnt = cnt[ok][part]
        cols_r = np.arange(ps.shape[1])
        hi = pcnt // 2
        lo = (pcnt - 1) // 2
        out[ok_idx[part]] = 0.5 * (ps[lo, cols_r] + ps[hi, cols_r])
    return out


def compute_panel_breadth_physics_core(
    *,
    session_dates: Sequence[str],
    open_m: np.ndarray | None = None,
    high_m: np.ndarray | None = None,
    low_m: np.ndarray | None = None,
    close_m: np.ndarray,
    vol_m: np.ndarray | None = None,
    dvol_m: np.ndarray | None = None,
    traded_m: np.ndarray | None = None,
    quarantine_m: np.ndarray | None = None,
    ann_days: int,
    vix_aligned: np.ndarray | None = None,
    market: str,
    warmup_sessions: int = 0,
    ema_seed: Mapping[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """Strictly-causal FP64 breadth, dispersion, microstructure, 9 factors & #2512 physics engine.

    Streams over ``t = 0 .. T-1`` using fixed-size ring buffers (``max_lookback = 253``).
    Guarantees literal ``0.000e+00`` suffix-mutation causality AND handles degenerate inputs
    (``N=1`` singleton markets, flat pegs ``O==H==L==C``, zero volume, all-NaN bars, partial-NaN).
    """
    t_len, n_assets = close_m.shape
    w_sess = _require_strict_int(warmup_sessions, "warmup_sessions")
    if w_sess < 0 or w_sess > t_len:
        raise ValueError(
            f"warmup_sessions must satisfy 0 <= warmup_sessions <= T ({t_len}), got {w_sess}"
        )
    has_ohlc = open_m is not None and high_m is not None and low_m is not None
    has_vol = vol_m is not None and dvol_m is not None
    s_ann = math.sqrt(float(ann_days))

    # Output buffers
    def _z() -> np.ndarray:
        return np.full(t_len, np.nan, dtype=np.float64)

    out: dict[str, np.ndarray] = {
        "n_active_assets": np.zeros(t_len, dtype=np.int32),
        "n_valid_ret_assets": np.zeros(t_len, dtype=np.int32),
        "ohlc_presence_i8": np.full(t_len, PRESENCE_ERA_ABSENT, dtype=np.int8),
        "volume_presence_i8": np.full(t_len, PRESENCE_ERA_ABSENT, dtype=np.int8),
        "factor_presence_i8": np.full(t_len, PRESENCE_ERA_ABSENT, dtype=np.int8),
        # Breadth & thrusts
        "ad_diff": _z(),
        "ad_ratio": _z(),
        "ad_line": _z(),
        "ad_line_norm": _z(),
        "mcclellan_osc": _z(),
        "mcclellan_summation": _z(),
        "zweig_breadth_thrust": _z(),
        "zweig_thrust_signal": _z(),
        "pct_above_sma5": _z(),
        "pct_above_sma20": _z(),
        "pct_above_sma50": _z(),
        "pct_above_sma100": _z(),
        "pct_above_sma200": _z(),
        "pct_new_high_20d": _z(),
        "pct_new_low_20d": _z(),
        "nh_nl_net_20d": _z(),
        "pct_new_high_63d": _z(),
        "pct_new_low_63d": _z(),
        "nh_nl_net_63d": _z(),
        "pct_new_high_252d": _z(),
        "pct_new_low_252d": _z(),
        "nh_nl_net_252d": _z(),
        "high_low_logic_index_252d": _z(),
        "up_down_vol_log_ratio": _z(),
        "trin_arms_index": _z(),
        "trin_log_ma10": _z(),
        # Cross-sectional distribution & CARBON-XSEAM-P2-1
        "cs_ret_mean": _z(),
        "cs_ret_median": _z(),
        "cs_ret_std": _z(),
        "cs_ret_mad": _z(),
        "cs_ret_iqr": _z(),
        "carbon_log_dispersion": _z(),
        "cs_ret_skew": _z(),
        "cs_ret_kurt_excess": _z(),
        "cs_spread_p90_p10": _z(),
        "cs_spread_p95_p05": _z(),
        "cs_spread_p99_p01": _z(),
        "pollet_wilson_avg_corr_21d": _z(),
        "pollet_wilson_avg_corr_63d": _z(),
        "cs_turbulence_z21": _z(),
        "tail_comove_neg_2sigma": _z(),
        "tail_comove_pos_2sigma": _z(),
        "tail_comove_asym_2sigma": _z(),
        "crash_breadth_neg5pct": _z(),
        "crash_breadth_neg10pct": _z(),
        "surge_breadth_pos5pct": _z(),
        "surge_breadth_pos10pct": _z(),
        # Liquidity, concentration & range-based microstructure
        "amihud_median": _z(),
        "amihud_p90_p50_ratio": _z(),
        "amihud_log_z252": _z(),
        "dvol_hhi": _z(),
        "dvol_effective_n": _z(),
        "dvol_effective_n_ratio": _z(),
        "dvol_top10_share": _z(),
        "dvol_top50_share": _z(),
        "agg_turnover_surge_21d": _z(),
        "vol_pk_med_ann": _z(),
        "vol_gk_med_ann": _z(),
        "vol_rs_med_ann": _z(),
        "vol_yz_21d_med_ann": _z(),
        "vol_gk_term_slope_5_63": _z(),
        "bv_jump_share_21d": _z(),
        "cs_spread_hl_median": _z(),
        "ar_spread_hl_median": _z(),
        "overnight_var_share_21d": _z(),
        "clv_mean": _z(),
        "wick_upper_mean": _z(),
        "wick_lower_mean": _z(),
        "wick_asym_mean": _z(),
        # #2512 Hidden Market Physics Map
        "cs_var_share_entropy_norm": _z(),
        "cs_var_eff_rank_ratio": _z(),
        "absorption_ratio_k1_63d": _z(),
        "absorption_ratio_k3_63d": _z(),
        "absorption_cov_eff_rank_norm_63d": _z(),
        "absorption_cov_entropy_63d": _z(),
        "absorption_ratio_delta_21_63": _z(),
        "bvc_dvol_imb_agg": _z(),
        "bvc_imb_median": _z(),
        "bvc_imb_dispersion": _z(),
        "bvc_dvol_flow_cum_5d": _z(),
        "bvc_dvol_flow_cum_21d": _z(),
        "bvc_extreme_sell_frac": _z(),
        "bvc_extreme_buy_frac": _z(),
        "tick_rule_dvol_imb": _z(),
        "lead_lag_xautocorr_21d": _z(),
        "lead_lag_xautocorr_63d": _z(),
        "lead_lag_asym_63d": _z(),
        "lead_lag_diffusion_spread": _z(),
        "lead_lag_diffusion_spread_5d": _z(),
        "downside_cojump_ratio": _z(),
        "upside_cojump_ratio": _z(),
    }
    if market == "US":
        out["vix_vrp_daily"] = _z()

    for fn in FACTOR_NAMES:
        out[f"fac_{fn}_ret"] = _z()
        out[f"fac_{fn}_vol_21d"] = _z()
        out[f"fac_{fn}_vol_63d"] = _z()
        out[f"fac_{fn}_sharpe_21d"] = _z()
        out[f"fac_{fn}_sharpe_63d"] = _z()
        out[f"fac_{fn}_crowd_spread"] = _z()

    if t_len == 0 or n_assets == 0:
        return out

    # Fixed-size strictly causal ring buffers (compact memory!)
    c_ring = np.full((253, n_assets), np.nan, dtype=np.float64)
    r_ring = np.full((64, n_assets), np.nan, dtype=np.float64)
    vol_ring = np.full((22, n_assets), np.nan, dtype=np.float64) if has_vol else None
    dvol_ring = np.full((22, n_assets), np.nan, dtype=np.float64) if has_vol else None
    ami_ring = np.full((21, n_assets), np.nan, dtype=np.float64) if has_vol else None
    ov_id_ring = np.full((21, n_assets), np.nan, dtype=np.float64) if has_ohlc else None
    ro_ring = np.full((21, n_assets), np.nan, dtype=np.float64) if has_ohlc else None
    rc_ring = np.full((21, n_assets), np.nan, dtype=np.float64) if has_ohlc else None
    rs_var_ring = np.full((21, n_assets), np.nan, dtype=np.float64) if has_ohlc else None

    prev_h = np.full(n_assets, np.nan, dtype=np.float64)
    prev_l = np.full(n_assets, np.nan, dtype=np.float64)
    prev_c = np.full(n_assets, np.nan, dtype=np.float64)

    # Auxiliary 1D causal arrays
    rana_arr = _z()
    adv_frac_arr = _z()
    hl_min_252 = _z()
    sum_dvol_arr = _z()
    mean_var_21_arr = _z()
    mean_var_63_arr = _z()
    ov_mkt_arr = _z()
    id_mkt_arr = _z()
    r_leader = _z()
    r_follower = _z()
    bucket_rets = np.full((t_len, 16), np.nan, dtype=np.float64)
    ar_k3_21_arr = _z()
    ar_k3_63_arr = _z()

    # Exact Yang-Zhang k for n=21
    yz_k = 0.34 / (1.34 + 22.0 / 20.0)
    c_cum_ad = 0.0
    c_cum_ad_norm = 0.0

    for t in range(t_len):
        c_t = np.asarray(close_m[t], dtype=np.float64)
        c_pos = np.isfinite(c_t) & (c_t > 0.0)
        if traded_m is not None:
            tr_t = np.asarray(traded_m[t], dtype=bool)
        else:
            tr_t = c_pos
        if quarantine_m is not None:
            q_t = np.asarray(quarantine_m[t], dtype=bool)
        else:
            q_t = np.zeros(n_assets, dtype=bool)

        act_mask = c_pos & tr_t & (~q_t)
        act_idx = np.flatnonzero(act_mask)
        n_act = int(act_idx.size)
        out["n_active_assets"][t] = n_act

        o_t = np.asarray(open_m[t], dtype=np.float64) if has_ohlc and open_m is not None else None
        h_t = np.asarray(high_m[t], dtype=np.float64) if has_ohlc and high_m is not None else None
        l_t = np.asarray(low_m[t], dtype=np.float64) if has_ohlc and low_m is not None else None
        v_t = np.asarray(vol_m[t], dtype=np.float64) if has_vol and vol_m is not None else None
        dv_t = np.asarray(dvol_m[t], dtype=np.float64) if has_vol and dvol_m is not None else None

        # Compute today's simple return strictly against prev_c (c[t-1])!
        r_raw_full = np.full(n_assets, np.nan, dtype=np.float64)
        if t > 0 and n_act > 0:
            ca = c_t[act_idx]
            pc_a = prev_c[act_idx]
            ok_r = np.isfinite(pc_a) & (pc_a > 0.0)
            if bool(np.any(ok_r)):
                r_raw_full[act_idx[ok_r]] = ca[ok_r] / pc_a[ok_r] - 1.0

        # Clipped return ONLY for un-corrupted moments / factor legs (fixed structural bound!)
        r_clip_full = np.clip(r_raw_full, RET_MOMENT_CLIP_LO, RET_MOMENT_CLIP_HI)
        vr_idx = np.flatnonzero(np.isfinite(r_raw_full))
        n_vr = int(vr_idx.size)
        out["n_valid_ret_assets"][t] = n_vr

        # Trailing lagged (strictly < t!) per-asset stats on active/valid-return slice
        sd21_lag = np.full(n_vr, np.nan, dtype=np.float64)
        sd63_lag = np.full(n_vr, np.nan, dtype=np.float64)
        sk63_lag = np.full(n_vr, np.nan, dtype=np.float64)
        med_vol_lag_full: np.ndarray | None = None
        mean_dvol_lag_vr = np.full(n_vr, np.nan, dtype=np.float64)

        if t >= 1 and n_vr > 0:
            w21 = min(t, 21)
            idx21 = np.arange(t - w21, t) % 64
            if w21 >= 5:
                sd21_lag, _ = _two_pass_col_std_skew(r_ring[idx21][:, vr_idx], min_obs=5)
            w63 = min(t, 63)
            if w63 >= 15:
                idx63 = np.arange(t - w63, t) % 64
                sd63_lag, sk63_lag = _two_pass_col_std_skew(r_ring[idx63][:, vr_idx], min_obs=15)

        if has_vol and vol_ring is not None and dvol_ring is not None and t >= 3 and n_act > 0:
            wv = min(t, 21)
            iv = np.arange(t - wv, t) % 22
            mv_act = _nan_row_median(vol_ring[iv][:, act_idx], min_obs=3)
            med_vol_lag_full = np.full(n_assets, np.nan, dtype=np.float64)
            med_vol_lag_full[act_idx] = mv_act
            if n_vr > 0:
                dv_sl = dvol_ring[iv][:, vr_idx]
                f_dv = np.isfinite(dv_sl) & (dv_sl > 0.0)
                c_dv = np.sum(f_dv, axis=0)
                s_dv = np.sum(np.where(f_dv, dv_sl, 0.0), axis=0)
                ok_d = c_dv >= 3
                mean_dvol_lag_vr[ok_d] = s_dv[ok_d] / c_dv[ok_d]

        # ---- Breadth & cross-sectional distribution ----
        if n_vr >= 1:
            rv_raw = r_raw_full[vr_idx]
            rv_c = r_clip_full[vr_idx]
            n_adv = int(np.sum(rv_raw > 0.0))
            n_dec = int(np.sum(rv_raw < 0.0))
            ad_sum = n_adv + n_dec
            ad_d = float(n_adv - n_dec)
            out["ad_diff"][t] = ad_d
            c_cum_ad += ad_d
            out["ad_line"][t] = c_cum_ad
            if ad_sum > 0:
                adr = float(n_adv) / float(ad_sum)
                out["ad_ratio"][t] = adr
                adv_frac_arr[t] = adr
                ad_n = ad_d / float(ad_sum)
                c_cum_ad_norm += ad_n
                out["ad_line_norm"][t] = c_cum_ad_norm
                rana_arr[t] = 1000.0 * ad_n
            else:
                out["ad_ratio"][t] = 0.5
                adv_frac_arr[t] = 0.5
                out["ad_line_norm"][t] = c_cum_ad_norm
                rana_arr[t] = 0.0

            mu_r = float(np.mean(rv_c))
            med_r = float(np.median(rv_raw))
            mad_r = float(np.median(np.abs(rv_raw - med_r)))
            out["cs_ret_mean"][t] = mu_r
            out["cs_ret_median"][t] = med_r
            out["cs_ret_mad"][t] = mad_r
            if n_vr >= 2:
                dx = rv_c - mu_r
                var_r = float(np.dot(dx, dx)) / float(n_vr - 1)
                sd_r = math.sqrt(max(0.0, var_r))
                out["cs_ret_std"][t] = sd_r
                p01, p05, p10, p25, p75, p90, p95, p99 = np.percentile(
                    rv_raw, [1.0, 5.0, 10.0, 25.0, 75.0, 90.0, 95.0, 99.0]
                )
                out["cs_ret_iqr"][t] = float(p75 - p25)
                out["cs_spread_p90_p10"][t] = float(p90 - p10)
                out["cs_spread_p95_p05"][t] = float(p95 - p05)
                out["cs_spread_p99_p01"][t] = float(p99 - p01)
                m2_p = float(np.dot(dx, dx)) / float(n_vr)
                if m2_p > 1e-24 and n_vr >= 3:
                    m3_p = float(np.mean(dx**3))
                    out["cs_ret_skew"][t] = m3_p / (m2_p**1.5)
                    if n_vr >= 4:
                        m4_p = float(np.mean(dx**4))
                        out["cs_ret_kurt_excess"][t] = m4_p / (m2_p * m2_p) - 3.0
                ent, eff_r = compute_cross_sectional_var_entropy(rv_c)
                out["cs_var_share_entropy_norm"][t] = ent
                out["cs_var_eff_rank_ratio"][t] = eff_r

            out["crash_breadth_neg5pct"][t] = float(np.sum(rv_raw <= -0.05)) / float(n_vr)
            out["crash_breadth_neg10pct"][t] = float(np.sum(rv_raw <= -0.10)) / float(n_vr)
            out["surge_breadth_pos5pct"][t] = float(np.sum(rv_raw >= 0.05)) / float(n_vr)
            out["surge_breadth_pos10pct"][t] = float(np.sum(rv_raw >= 0.10)) / float(n_vr)

            # Strictly-past 21d vol-normalized tail co-movement, turbulence & #2512 co-jumps
            ok_sd = np.isfinite(sd21_lag) & (sd21_lag > 1e-8)
            n_ok_sd = int(np.sum(ok_sd))
            if n_ok_sd >= 1:
                z_r = np.clip(rv_c[ok_sd] / sd21_lag[ok_sd], -25.0, 25.0)
                out["cs_turbulence_z21"][t] = float(np.mean(z_r * z_r))
                neg2 = float(np.sum(z_r <= -2.0)) / float(n_ok_sd)
                pos2 = float(np.sum(z_r >= 2.0)) / float(n_ok_sd)
                out["tail_comove_neg_2sigma"][t] = neg2
                out["tail_comove_pos_2sigma"][t] = pos2
                out["tail_comove_asym_2sigma"][t] = pos2 - neg2
                if med_vol_lag_full is not None and v_t is not None:
                    mv_vr = med_vol_lag_full[vr_idx[ok_sd]]
                    vv_vr = v_t[vr_idx[ok_sd]]
                    ok_cj = np.isfinite(mv_vr) & (mv_vr > 0.0) & np.isfinite(vv_vr)
                    n_cj = int(np.sum(ok_cj))
                    if n_cj >= 1:
                        vol_2x = vv_vr[ok_cj] >= 2.0 * mv_vr[ok_cj]
                        zr_cj = z_r[ok_cj]
                        out["downside_cojump_ratio"][t] = float(
                            np.sum((zr_cj <= -2.0) & vol_2x)
                        ) / float(n_cj)
                        out["upside_cojump_ratio"][t] = float(
                            np.sum((zr_cj >= 2.0) & vol_2x)
                        ) / float(n_cj)

            # #2512 Deterministic causal K <= 16 (4 dvol x 4 vol) buckets for Kritzman-Li AR!
            ok_bv = (
                np.isfinite(sd21_lag)
                & (sd21_lag > 0.0)
                & np.isfinite(mean_dvol_lag_vr)
                & (mean_dvol_lag_vr > 0.0)
            )
            if int(np.sum(ok_bv)) >= 32:
                idx_bv = np.flatnonzero(ok_bv)
                dv_b = mean_dvol_lag_vr[idx_bv]
                sd_b = sd21_lag[idx_bv]
                dq = np.searchsorted(np.percentile(dv_b, [25.0, 50.0, 75.0]), dv_b, side="right")
                sq = np.searchsorted(np.percentile(sd_b, [25.0, 50.0, 75.0]), sd_b, side="right")
                bid = np.minimum(dq, 3) * 4 + np.minimum(sq, 3)
                rb = rv_c[idx_bv]
                for bk in range(16):
                    mb = bid == bk
                    if bool(np.any(mb)):
                        bucket_rets[t, bk] = float(np.mean(rb[mb]))
            elif int(np.sum(np.isfinite(sd21_lag) & (sd21_lag > 0.0))) >= 8:
                # Smaller cross-section (e.g. US 2024 20 tickers or CRYPTO): 4 vol quartile buckets
                idx_bv = np.flatnonzero(np.isfinite(sd21_lag) & (sd21_lag > 0.0))
                sd_b = sd21_lag[idx_bv]
                sq = np.minimum(
                    np.searchsorted(np.percentile(sd_b, [25.0, 50.0, 75.0]), sd_b, side="right"), 3
                )
                rb = rv_c[idx_bv]
                for bk in range(4):
                    mb = sq == bk
                    if bool(np.any(mb)):
                        bucket_rets[t, bk] = float(np.mean(rb[mb]))

            # Compute Kritzman-Li eigenvalue absorption (63d primary + 21d for delta!)
            if t >= 25:
                ar1_63, ar3_63, er_63, ent_63 = compute_eigen_absorption_metrics(
                    bucket_rets[max(0, t - 62) : t + 1], min_obs=25, min_buckets=4, top_k=3
                )
                out["absorption_ratio_k1_63d"][t] = ar1_63
                out["absorption_ratio_k3_63d"][t] = ar3_63
                out["absorption_cov_eff_rank_norm_63d"][t] = er_63
                out["absorption_cov_entropy_63d"][t] = ent_63
                ar_k3_63_arr[t] = ar3_63
                _, ar3_21, _, _ = compute_eigen_absorption_metrics(
                    bucket_rets[max(0, t - 20) : t + 1], min_obs=12, min_buckets=4, top_k=3
                )
                ar_k3_21_arr[t] = ar3_21

            # #2512 Leader (top dvol decile at t-1) vs Follower (bottom 50% at t-1) returns
            ok_ll = np.isfinite(mean_dvol_lag_vr) & (mean_dvol_lag_vr > 0.0)
            n_ll = int(np.sum(ok_ll))
            if n_ll >= 10:
                ll_dv = mean_dvol_lag_vr[ok_ll]
                ll_r = rv_c[ok_ll]
                ord_ll = np.argsort(ll_dv, kind="mergesort")
                top_n = max(1, n_ll // 10)
                bot_n = max(1, n_ll // 2)
                r_leader[t] = float(np.mean(ll_r[ord_ll[-top_n:]]))
                r_follower[t] = float(np.mean(ll_r[ord_ll[:bot_n]]))

            # ---- 9 Causal Cross-Sectional Factor Premia (t-1 signal -> t return!) ----
            if n_vr >= 10:
                has_any_fac = False
                # 1. MOM_12_1: C[t-22] / C[t-253] - 1
                if t >= 253:
                    c_22 = c_ring[(t - 22) % 253, vr_idx]
                    c_253 = c_ring[(t - 253) % 253, vr_idx]
                    sig = np.where(
                        np.isfinite(c_22) & np.isfinite(c_253) & (c_22 > 0.0) & (c_253 > 0.0),
                        c_22 / np.maximum(c_253, 1e-12) - 1.0,
                        np.nan,
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_mom_12_1_ret"][t], out["fac_mom_12_1_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 2. REV_1M: -(C[t-1] / C[t-22] - 1)
                if t >= 22:
                    c_1 = c_ring[(t - 1) % 253, vr_idx]
                    c_22 = c_ring[(t - 22) % 253, vr_idx]
                    sig = np.where(
                        np.isfinite(c_1) & np.isfinite(c_22) & (c_1 > 0.0) & (c_22 > 0.0),
                        -(c_1 / np.maximum(c_22, 1e-12) - 1.0),
                        np.nan,
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_rev_1m_ret"][t], out["fac_rev_1m_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 3. REV_5D: -(C[t-1] / C[t-6] - 1)
                if t >= 6:
                    c_1 = c_ring[(t - 1) % 253, vr_idx]
                    c_6 = c_ring[(t - 6) % 253, vr_idx]
                    sig = np.where(
                        np.isfinite(c_1) & np.isfinite(c_6) & (c_1 > 0.0) & (c_6 > 0.0),
                        -(c_1 / np.maximum(c_6, 1e-12) - 1.0),
                        np.nan,
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_rev_5d_ret"][t], out["fac_rev_5d_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 4. LOW_VOL_63D: -std(r[t-63:t])
                if t >= 15:
                    fr, fc = compute_long_short_quintile_factor(-sd63_lag, rv_c)
                    out["fac_low_vol_63d_ret"][t], out["fac_low_vol_63d_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 5. ILLIQ_AMIHUD: mean_21d(|r|/dvol) up to t-1
                if has_vol and ami_ring is not None and t >= 5:
                    wa = min(t, 21)
                    ia = np.arange(t - wa, t) % 21
                    asub = ami_ring[ia][:, vr_idx]
                    fa = np.isfinite(asub)
                    ca = np.sum(fa, axis=0)
                    sig = np.where(
                        ca >= 5, np.sum(np.where(fa, asub, 0.0), axis=0) / np.maximum(ca, 1), np.nan
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_illiq_amihud_ret"][t], out["fac_illiq_amihud_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 6. HIGH_52W (George-Hwang): C[t-1] / max(C[t-252:t])
                if t >= 63:
                    wh = min(t, 252)
                    ih = np.arange(t - wh, t) % 253
                    cs = c_ring[ih][:, vr_idx]
                    cnt_h = np.sum(np.isfinite(cs), axis=0)
                    cmax = np.max(np.where(np.isfinite(cs), cs, -np.inf), axis=0)
                    c_1 = c_ring[(t - 1) % 253, vr_idx]
                    sig = np.where(
                        (cnt_h >= min(63, wh)) & np.isfinite(c_1) & (cmax > 0.0),
                        c_1 / np.maximum(cmax, 1e-12),
                        np.nan,
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_high_52w_ret"][t], out["fac_high_52w_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 7. OVERNIGHT_VS_INTRADAY (Lou-Polk-Skouras): sum_21d(r_ov - r_id) up to t-1
                if has_ohlc and ov_id_ring is not None and t >= 5:
                    wo = min(t, 21)
                    io_i = np.arange(t - wo, t) % 21
                    osub = ov_id_ring[io_i][:, vr_idx]
                    fo_m = np.isfinite(osub)
                    co_m = np.sum(fo_m, axis=0)
                    sig = np.where(co_m >= 5, np.sum(np.where(fo_m, osub, 0.0), axis=0), np.nan)
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_overnight_vs_intraday_ret"][t] = fr
                    out["fac_overnight_vs_intraday_crowd_spread"][t] = fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 8. VOLUME_SHOCK: log(vol[t-1] / mean(vol[t-22:t-1]))
                if has_vol and vol_ring is not None and t >= 6:
                    wv_s = min(t - 1, 21)
                    iv_s = np.arange(t - 1 - wv_s, t - 1) % 22
                    vprev = vol_ring[(t - 1) % 22, vr_idx]
                    vbase = vol_ring[iv_s][:, vr_idx]
                    fvb = np.isfinite(vbase) & (vbase > 0.0)
                    cvb = np.sum(fvb, axis=0)
                    mvb = np.where(
                        cvb >= 4,
                        np.sum(np.where(fvb, vbase, 0.0), axis=0) / np.maximum(cvb, 1),
                        np.nan,
                    )
                    sig = np.where(
                        np.isfinite(vprev) & (vprev > 0.0) & np.isfinite(mvb) & (mvb > 0.0),
                        np.log(np.maximum(vprev, 1e-12) / np.maximum(mvb, 1e-12)),
                        np.nan,
                    )
                    fr, fc = compute_long_short_quintile_factor(sig, rv_c)
                    out["fac_volume_shock_ret"][t], out["fac_volume_shock_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                # 9. TAIL_SKEW: -skew(r[t-63:t])
                if t >= 15:
                    fr, fc = compute_long_short_quintile_factor(-sk63_lag, rv_c)
                    out["fac_tail_skew_ret"][t], out["fac_tail_skew_crowd_spread"][t] = fr, fc
                    has_any_fac = has_any_fac or math.isfinite(fr)
                if has_any_fac:
                    out["factor_presence_i8"][t] = PRESENCE_FRESH

        # ---- Update close ring at slot t % 253 for SMA & new-high/low checks (inclusive of t) ----
        c_slot = np.full(n_assets, np.nan, dtype=np.float64)
        c_slot[act_idx] = c_t[act_idx]
        c_ring[t % 253] = c_slot

        if n_act >= 1:
            ca = c_t[act_idx]
            for w_sma in (5, 20, 50, 100, 200):
                if t + 1 >= w_sma:
                    is_w = np.arange(t - w_sma + 1, t + 1) % 253
                    cs = c_ring[is_w][:, act_idx]
                    fc_m = np.isfinite(cs)
                    cnt_s = np.sum(fc_m, axis=0)
                    req = max(3, int(0.8 * w_sma))
                    ok_s = cnt_s >= req
                    if bool(np.any(ok_s)):
                        sma = (
                            np.sum(np.where(fc_m[:, ok_s], cs[:, ok_s], 0.0), axis=0) / cnt_s[ok_s]
                        )
                        out[f"pct_above_sma{w_sma}"][t] = float(np.mean(ca[ok_s] > sma))
            for w_hl in (20, 63, 252):
                if t + 1 >= w_hl:
                    ih_w = np.arange(t - w_hl + 1, t + 1) % 253
                    cs = c_ring[ih_w][:, act_idx]
                    fc_m = np.isfinite(cs)
                    cnt_s = np.sum(fc_m, axis=0)
                    req = max(10, int(0.8 * w_hl))
                    ok_s = cnt_s >= req
                    if bool(np.any(ok_s)):
                        sub_c = cs[:, ok_s]
                        c_hi = np.max(np.where(np.isfinite(sub_c), sub_c, -np.inf), axis=0)
                        c_lo = np.min(np.where(np.isfinite(sub_c), sub_c, np.inf), axis=0)
                        c_cur = ca[ok_s]
                        # Exclude flat pegs (c_hi == c_lo) from counting as both new high and low
                        non_flat = c_hi > c_lo
                        p_nh = float(np.sum(non_flat & (c_cur >= c_hi))) / float(c_cur.size)
                        p_nl = float(np.sum(non_flat & (c_cur <= c_lo))) / float(c_cur.size)
                        out[f"pct_new_high_{w_hl}d"][t] = p_nh
                        out[f"pct_new_low_{w_hl}d"][t] = p_nl
                        out[f"nh_nl_net_{w_hl}d"][t] = p_nh - p_nl
                        if w_hl == 252:
                            hl_min_252[t] = min(p_nh, p_nl)

        # ---- Volume, Liquidity, Concentration, Up/Down Vol, TRIN ----
        ami_slot = np.full(n_assets, np.nan, dtype=np.float64)
        if has_vol and v_t is not None and dv_t is not None and n_act >= 1:
            va = v_t[act_idx]
            dva = dv_t[act_idx]
            pos_dv = np.isfinite(dva) & (dva > 0.0)
            if bool(np.any(pos_dv)):
                out["volume_presence_i8"][t] = PRESENCE_FRESH
                dv_pos = dva[pos_dv]
                s_dv = float(np.sum(dv_pos))
                sum_dvol_arr[t] = s_dv
                sh = dv_pos / s_dv
                hhi = float(np.dot(sh, sh))
                out["dvol_hhi"][t] = hhi
                eff_n = 1.0 / hhi if hhi > 1e-24 else math.nan
                out["dvol_effective_n"][t] = eff_n
                out["dvol_effective_n_ratio"][t] = eff_n / float(dv_pos.size)
                dv_sorted = np.sort(dv_pos)[::-1]
                out["dvol_top10_share"][t] = float(
                    np.sum(dv_sorted[: min(10, dv_sorted.size)]) / s_dv
                )
                out["dvol_top50_share"][t] = float(
                    np.sum(dv_sorted[: min(50, dv_sorted.size)]) / s_dv
                )

            # Up/Down volume, TRIN, tick-rule imbalance, Amihud
            if n_vr >= 1:
                rv_raw = r_raw_full[vr_idx]
                vv = v_t[vr_idx]
                dvv = dv_t[vr_idx]
                ok_v = np.isfinite(vv) & (vv > 0.0)
                if bool(np.any(ok_v)):
                    r_ok = rv_raw[ok_v]
                    v_ok = vv[ok_v]
                    up_m = r_ok > 0.0
                    dn_m = r_ok < 0.0
                    up_v = float(np.sum(v_ok[up_m]))
                    dn_v = float(np.sum(v_ok[dn_m]))
                    if up_v > 0.0 and dn_v > 0.0:
                        out["up_down_vol_log_ratio"][t] = math.log(up_v / dn_v)
                        na_v = int(np.sum(up_m))
                        nd_v = int(np.sum(dn_m))
                        if na_v > 0 and nd_v > 0:
                            out["trin_arms_index"][t] = (float(na_v) / float(nd_v)) / (up_v / dn_v)
                ok_dv_r = np.isfinite(dvv) & (dvv > 0.0)
                if bool(np.any(ok_dv_r)):
                    r_ok = np.abs(r_clip_full[vr_idx[ok_dv_r]])
                    dv_ok = dvv[ok_dv_r]
                    ami = (r_ok / dv_ok) * 1e6
                    ami_slot[vr_idx[ok_dv_r]] = ami
                    p50 = float(np.median(ami))
                    out["amihud_median"][t] = p50
                    if ami.size >= 5 and p50 > 1e-18:
                        p90 = float(np.percentile(ami, 90.0))
                        out["amihud_p90_p50_ratio"][t] = p90 / p50
                    sgn = np.sign(rv_raw[ok_dv_r])
                    out["tick_rule_dvol_imb"][t] = float(np.dot(sgn, dv_ok) / float(np.sum(dv_ok)))

        # ---- Range-based Volatility, Microstructure & #2512 BVC ----
        ov_id_slot = np.full(n_assets, np.nan, dtype=np.float64)
        ro_slot = np.full(n_assets, np.nan, dtype=np.float64)
        rc_slot = np.full(n_assets, np.nan, dtype=np.float64)
        rs_slot = np.full(n_assets, np.nan, dtype=np.float64)
        if has_ohlc and o_t is not None and h_t is not None and l_t is not None and n_act >= 1:
            oa, ha, la, ca = o_t[act_idx], h_t[act_idx], l_t[act_idx], c_t[act_idx]
            ok_o = (
                np.isfinite(oa)
                & np.isfinite(ha)
                & np.isfinite(la)
                & (oa > 0.0)
                & (ha > 0.0)
                & (la > 0.0)
                & (ha >= la)
                & (la <= oa)
                & (oa <= ha)
                & (la <= ca)
                & (ca <= ha)
            )
            if bool(np.any(ok_o)):
                out["ohlc_presence_i8"][t] = PRESENCE_FRESH
                idx_o = act_idx[ok_o]
                oo, hh, ll, cc = oa[ok_o], ha[ok_o], la[ok_o], ca[ok_o]
                log_o = np.log(oo)
                log_h = np.log(hh)
                log_l = np.log(ll)
                log_c = np.log(cc)
                log_hl = log_h - log_l
                log_co = log_c - log_o
                log_hc = log_h - log_c
                log_ho = log_h - log_o
                log_lc = log_l - log_c
                log_lo = log_l - log_o

                pk_var = (log_hl * log_hl) * _PK_INV_4LN2
                gk_var = np.maximum(0.0, 0.5 * (log_hl * log_hl) - _GK_COEFF * (log_co * log_co))
                rs_var = np.maximum(0.0, log_hc * log_ho + log_lc * log_lo)
                out["vol_pk_med_ann"][t] = math.sqrt(float(np.median(pk_var))) * s_ann
                out["vol_gk_med_ann"][t] = math.sqrt(float(np.median(gk_var))) * s_ann
                out["vol_rs_med_ann"][t] = math.sqrt(float(np.median(rs_var))) * s_ann

                rc_slot[idx_o] = log_co
                rs_slot[idx_o] = rs_var
                if t > 0:
                    pc_o = prev_c[idx_o]
                    ok_pc = np.isfinite(pc_o) & (pc_o > 0.0)
                    if bool(np.any(ok_pc)):
                        r_ov = log_o[ok_pc] - np.log(pc_o[ok_pc])
                        r_id = log_co[ok_pc]
                        ro_slot[idx_o[ok_pc]] = r_ov
                        ov_id_slot[idx_o[ok_pc]] = np.clip(r_ov - r_id, -2.0, 2.0)
                        ov_mkt_arr[t] = float(np.mean(np.clip(r_ov, -1.0, 1.0)))
                        id_mkt_arr[t] = float(np.mean(np.clip(r_id, -1.0, 1.0)))

                    # Corwin-Schultz (2012) & Abdi-Ranaldo (2017) high-low spread proxies
                    ph_o = prev_h[idx_o]
                    pl_o = prev_l[idx_o]
                    ok_hl2 = (
                        ok_pc
                        & np.isfinite(ph_o)
                        & np.isfinite(pl_o)
                        & (ph_o > 0.0)
                        & (pl_o > 0.0)
                        & (ph_o >= pl_o)
                    )
                    if bool(np.any(ok_hl2)):
                        h1, l1 = ph_o[ok_hl2], pl_o[ok_hl2]
                        h2, l2 = hh[ok_hl2], ll[ok_hl2]
                        c1 = pc_o[ok_hl2]
                        lh1, ll1 = np.log(h1), np.log(l1)
                        lh2, ll2 = np.log(h2), np.log(l2)
                        h_2d = np.maximum(lh1, lh2)
                        l_2d = np.minimum(ll1, ll2)
                        beta = (lh1 - ll1) ** 2 + (lh2 - ll2) ** 2
                        gamma = (h_2d - l_2d) ** 2
                        alpha_cs = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / _CS_DENOM - np.sqrt(
                            gamma / _CS_DENOM
                        )
                        alpha_cs = np.maximum(0.0, alpha_cs)
                        # Exact overflow-free identity for 2*(exp(a)-1)/(1+exp(a))
                        cs_s = 2.0 * np.tanh(0.5 * alpha_cs)
                        out["cs_spread_hl_median"][t] = float(np.median(cs_s))

                        eta1 = 0.5 * (lh1 + ll1)
                        eta2 = 0.5 * (lh2 + ll2)
                        lc1 = np.log(c1)
                        ar_s = 2.0 * np.sqrt(np.maximum(0.0, (lc1 - eta1) * (lc1 - eta2)))
                        out["ar_spread_hl_median"][t] = float(np.median(ar_s))

                # CLV & wick asymmetry (over non-flat H > L bars; 0.0 if all flat pegs)
                rng = hh - ll
                nf_m = rng > 1e-18
                if bool(np.any(nf_m)):
                    hn, ln, on, cn, rn = hh[nf_m], ll[nf_m], oo[nf_m], cc[nf_m], rng[nf_m]
                    clv = np.clip(((cn - ln) - (hn - cn)) / rn, -1.0, 1.0)
                    up_w = (hn - np.maximum(on, cn)) / rn
                    lo_w = (np.minimum(on, cn) - ln) / rn
                    out["clv_mean"][t] = float(np.mean(clv))
                    out["wick_upper_mean"][t] = float(np.mean(up_w))
                    out["wick_lower_mean"][t] = float(np.mean(lo_w))
                    out["wick_asym_mean"][t] = float(np.mean(up_w - lo_w))
                else:
                    out["clv_mean"][t] = 0.0
                    out["wick_upper_mean"][t] = 0.0
                    out["wick_lower_mean"][t] = 0.0
                    out["wick_asym_mean"][t] = 0.0

                # #2512 BVC signed dollar-volume imbalance
                if has_vol and dv_t is not None and v_t is not None:
                    bvc_res = compute_bvc_bar_imbalance(
                        oo,
                        hh,
                        ll,
                        cc,
                        dv_t[idx_o],
                        v_t[idx_o],
                        med_vol_lag_full[idx_o] if med_vol_lag_full is not None else None,
                    )
                    for bk, bv in bvc_res.items():
                        out[bk][t] = bv

        # Write trailing rings for step t (strictly after step t lagged signals were read!)
        r_ring[t % 64] = r_clip_full
        # Pollet-Wilson (2010) mean_var_i over IDENTICAL inclusive [t-W+1..t] window as mkt_sd!
        if n_vr > 0:
            w21_inc = min(t + 1, 21)
            if w21_inc >= 10:
                idx21_i = np.arange(t - w21_inc + 1, t + 1) % 64
                sd21_inc, _ = _two_pass_col_std_skew(r_ring[idx21_i][:, vr_idx], min_obs=10)
                fv21_i = sd21_inc[np.isfinite(sd21_inc)]
                if fv21_i.size >= 1:
                    mean_var_21_arr[t] = float(np.mean(fv21_i * fv21_i))
            w63_inc = min(t + 1, 63)
            if w63_inc >= 25:
                idx63_i = np.arange(t - w63_inc + 1, t + 1) % 64
                sd63_inc, _ = _two_pass_col_std_skew(r_ring[idx63_i][:, vr_idx], min_obs=25)
                fv63_i = sd63_inc[np.isfinite(sd63_inc)]
                if fv63_i.size >= 1:
                    mean_var_63_arr[t] = float(np.mean(fv63_i * fv63_i))
        if has_vol and vol_ring is not None and dvol_ring is not None and ami_ring is not None:
            v_slot = np.full(n_assets, np.nan, dtype=np.float64)
            dv_slot = np.full(n_assets, np.nan, dtype=np.float64)
            if v_t is not None and dv_t is not None and n_act > 0:
                v_slot[act_idx] = np.where(
                    np.isfinite(v_t[act_idx]) & (v_t[act_idx] >= 0.0), v_t[act_idx], np.nan
                )
                dv_slot[act_idx] = np.where(
                    np.isfinite(dv_t[act_idx]) & (dv_t[act_idx] >= 0.0), dv_t[act_idx], np.nan
                )
            vol_ring[t % 22] = v_slot
            dvol_ring[t % 22] = dv_slot
            ami_ring[t % 21] = ami_slot
        if (
            has_ohlc
            and ov_id_ring is not None
            and ro_ring is not None
            and rc_ring is not None
            and rs_var_ring is not None
        ):
            ov_id_ring[t % 21] = ov_id_slot
            ro_ring[t % 21] = ro_slot
            rc_ring[t % 21] = rc_slot
            rs_var_ring[t % 21] = rs_slot
            if t >= 20 and n_act >= 1:
                ro_s = ro_ring[:, act_idx]
                rc_s = rc_ring[:, act_idx]
                rs_s = rs_var_ring[:, act_idx]
                sd_o, _ = _two_pass_col_std_skew(ro_s, min_obs=12)
                sd_c, _ = _two_pass_col_std_skew(rc_s, min_obs=12)
                frs = np.isfinite(rs_s)
                crs = np.sum(frs, axis=0)
                mrs = np.where(
                    crs >= 12, np.sum(np.where(frs, rs_s, 0.0), axis=0) / np.maximum(crs, 1), np.nan
                )
                ok_yz = np.isfinite(sd_o) & np.isfinite(sd_c) & np.isfinite(mrs)
                if bool(np.any(ok_yz)):
                    yz_v = np.maximum(
                        0.0,
                        sd_o[ok_yz] ** 2 + yz_k * (sd_c[ok_yz] ** 2) + (1.0 - yz_k) * mrs[ok_yz],
                    )
                    out["vol_yz_21d_med_ann"][t] = math.sqrt(float(np.median(yz_v))) * s_ann

        # Update prev close/high/low strictly for active bars (contiguous session return
        # c_t / c_{t-1} avoids multi-day stale return blending across halts).
        prev_c[:] = np.nan
        prev_c[act_idx] = c_t[act_idx]
        if has_ohlc and h_t is not None and l_t is not None:
            prev_h[:] = np.nan
            prev_l[:] = np.nan
            prev_h[act_idx] = h_t[act_idx]
            prev_l[act_idx] = l_t[act_idx]

    # ---- Strictly-causal 1D post-pass rolling time-series features ----
    ema19 = causal_ema(rana_arr, 19)
    ema39 = causal_ema(rana_arr, 39)
    zweig = causal_ema(adv_frac_arr, 10)
    if ema_seed is not None and w_sess < t_len:
        s_e19 = float(ema_seed.get("ema19", math.nan))
        s_e39 = float(ema_seed.get("ema39", math.nan))
        if math.isfinite(s_e19) and math.isfinite(s_e39):
            ema19[w_sess:] = causal_ema(rana_arr[w_sess:], 19, init_state=s_e19)
            ema39[w_sess:] = causal_ema(rana_arr[w_sess:], 39, init_state=s_e39)
        s_zw = float(ema_seed.get("zweig", math.nan))
        if math.isfinite(s_zw):
            zweig[w_sess:] = causal_ema(adv_frac_arr[w_sess:], 10, init_state=s_zw)
    mc_osc = ema19 - ema39
    out["mcclellan_osc"] = mc_osc
    mc_sum = _z()
    acc = 0.0
    for t in range(t_len):
        if ema_seed is not None and t == w_sess:
            s_ms = float(ema_seed.get("mcclellan_summation", math.nan))
            if math.isfinite(s_ms):
                acc = s_ms
        if math.isfinite(mc_osc[t]):
            acc += mc_osc[t]
            mc_sum[t] = acc
    out["mcclellan_summation"] = mc_sum
    if ema_seed is not None and w_sess < t_len:
        for cum_k in ("ad_line", "ad_line_norm"):
            s_ck = float(ema_seed.get(cum_k, math.nan))
            if math.isfinite(s_ck):
                prev_w = (
                    float(out[cum_k][w_sess - 1])
                    if w_sess > 0 and math.isfinite(out[cum_k][w_sess - 1])
                    else 0.0
                )
                delta_c = s_ck - prev_w
                seg_c = out[cum_k][w_sess:]
                out[cum_k][w_sess:] = np.where(np.isfinite(seg_c), seg_c + delta_c, np.nan)

    out["zweig_breadth_thrust"] = zweig
    zsig = np.where(np.isfinite(zweig), 0.0, np.nan)
    for t in range(10, t_len):
        if math.isfinite(zweig[t]) and zweig[t] >= 0.615:
            prev10 = zweig[t - 10 : t]
            fp = prev10[np.isfinite(prev10)]
            if fp.size > 0 and float(np.min(fp)) <= 0.40:
                zsig[t] = 1.0
    out["zweig_thrust_signal"] = zsig
    out["high_low_logic_index_252d"] = causal_ema(hl_min_252, 10)

    log_trin = np.where(
        np.isfinite(out["trin_arms_index"]) & (out["trin_arms_index"] > 0.0),
        np.log(np.maximum(out["trin_arms_index"], 1e-12)),
        np.nan,
    )
    out["trin_log_ma10"] = causal_rolling_mean(log_trin, 10, min_obs=5)

    # CARBON-XSEAM-P2-1 exact log_dispersion = log(MAD_t / median_baseline_252d(MAD[t-252:t]))
    mad_arr = out["cs_ret_mad"]
    for t in range(20, t_len):
        mt = mad_arr[t]
        if not (math.isfinite(mt) and mt > 1e-12):
            continue
        sl = mad_arr[max(0, t - 252) : t]
        fv = sl[np.isfinite(sl) & (sl > 1e-12)]
        if fv.size >= 20:
            base = float(np.median(fv))
            out["carbon_log_dispersion"][t] = math.log(mt / base)

    # Pollet-Wilson (2010) avg correlation proxy: var_mkt / mean_var_i clipped to [0, 1]
    mkt_r = out["cs_ret_mean"]
    mkt_sd21 = causal_rolling_std(mkt_r, 21, min_obs=10)
    mkt_sd63 = causal_rolling_std(mkt_r, 63, min_obs=25)
    out["pollet_wilson_avg_corr_21d"] = np.where(
        np.isfinite(mkt_sd21) & np.isfinite(mean_var_21_arr) & (mean_var_21_arr > 1e-18),
        np.clip((mkt_sd21 * mkt_sd21) / np.maximum(mean_var_21_arr, 1e-18), 0.0, 1.0),
        np.nan,
    )
    out["pollet_wilson_avg_corr_63d"] = np.where(
        np.isfinite(mkt_sd63) & np.isfinite(mean_var_63_arr) & (mean_var_63_arr > 1e-18),
        np.clip((mkt_sd63 * mkt_sd63) / np.maximum(mean_var_63_arr, 1e-18), 0.0, 1.0),
        np.nan,
    )

    # Amihud log z-score & aggregate turnover surge
    log_ami = np.where(
        np.isfinite(out["amihud_median"]) & (out["amihud_median"] > 0.0),
        np.log(np.maximum(out["amihud_median"], 1e-18)),
        np.nan,
    )
    out["amihud_log_z252"] = causal_rolling_zscore_past(log_ami, 252, min_obs=60)
    for t in range(5, t_len):
        st_v = sum_dvol_arr[t]
        if not (math.isfinite(st_v) and st_v > 0.0):
            continue
        sl = sum_dvol_arr[max(0, t - 21) : t]
        fv = sl[np.isfinite(sl) & (sl > 0.0)]
        if fv.size >= 5:
            out["agg_turnover_surge_21d"][t] = math.log(st_v / float(np.median(fv)))

    # Vol GK term slope 5d / 63d
    gk5 = causal_rolling_mean(out["vol_gk_med_ann"], 5, min_obs=3)
    gk63 = causal_rolling_mean(out["vol_gk_med_ann"], 63, min_obs=25)
    out["vol_gk_term_slope_5_63"] = np.where(
        np.isfinite(gk5) & np.isfinite(gk63) & (gk63 > 1e-12),
        gk5 / np.maximum(gk63, 1e-12),
        np.nan,
    )

    # Barndorff-Nielsen & Shephard (2004) bipower-variation jump share on EW market return
    for t in range(20, t_len):
        sl = mkt_r[t - 20 : t + 1]
        if bool(np.all(np.isfinite(sl))):
            rv = float(np.dot(sl, sl))
            if rv > 1e-20:
                bv = (
                    (math.pi / 2.0)
                    * (21.0 / 20.0)
                    * float(np.sum(np.abs(sl[1:]) * np.abs(sl[:-1])))
                )
                out["bv_jump_share_21d"][t] = max(0.0, rv - bv) / rv

    # Overnight vs intraday variance share (21d)
    ov_sd21 = causal_rolling_std(ov_mkt_arr, 21, min_obs=10)
    id_sd21 = causal_rolling_std(id_mkt_arr, 21, min_obs=10)
    tot_v21 = ov_sd21 * ov_sd21 + id_sd21 * id_sd21
    out["overnight_var_share_21d"] = np.where(
        np.isfinite(tot_v21) & (tot_v21 > 1e-20),
        (ov_sd21 * ov_sd21) / np.maximum(tot_v21, 1e-20),
        np.nan,
    )

    # #2512 Absorption ratio delta (standardized 21d vs strictly past 252d AR_k3)
    for t in range(60, t_len):
        cur = ar_k3_21_arr[t]
        if not math.isfinite(cur):
            continue
        sl = ar_k3_63_arr[max(0, t - 252) : t]
        fv = sl[np.isfinite(sl)]
        if fv.size >= 40:
            zv = _safe_zscore_1d(float(cur), fv, ddof=1)
            if math.isfinite(zv):
                out["absorption_ratio_delta_21_63"][t] = zv

    # #2512 BVC cumulative 5d / 21d signed dollar-volume flows
    out["bvc_dvol_flow_cum_5d"] = causal_rolling_sum(out["bvc_dvol_imb_agg"], 5, min_obs=3)
    out["bvc_dvol_flow_cum_21d"] = causal_rolling_sum(out["bvc_dvol_imb_agg"], 21, min_obs=10)

    # #2512 Lo-MacKinlay lead-lag cross-autocorrelation, asymmetry & diffusion spread
    r_l_lag1 = _z()
    r_f_lag1 = _z()
    if t_len > 1:
        r_l_lag1[1:] = r_leader[:-1]
        r_f_lag1[1:] = r_follower[:-1]
    out["lead_lag_xautocorr_21d"] = causal_rolling_corr(r_l_lag1, r_follower, 21, min_obs=10)
    xc_ls_63 = causal_rolling_corr(r_l_lag1, r_follower, 63, min_obs=25)
    xc_sl_63 = causal_rolling_corr(r_f_lag1, r_leader, 63, min_obs=25)
    out["lead_lag_xautocorr_63d"] = xc_ls_63
    out["lead_lag_asym_63d"] = xc_ls_63 - xc_sl_63
    diff_spr = r_l_lag1 - r_follower
    out["lead_lag_diffusion_spread"] = diff_spr
    out["lead_lag_diffusion_spread_5d"] = causal_rolling_sum(diff_spr, 5, min_obs=3)

    # US ONLY: VIX Variance Risk Premium (VIX^2/252 - RV_21d_daily_var) — strictly FM-8!
    if market == "US" and vix_aligned is not None:
        va = np.asarray(vix_aligned, dtype=np.float64)
        out["vix_vrp_daily"] = np.where(
            np.isfinite(va) & (va > 0.0) & np.isfinite(mkt_sd21),
            ((va / 100.0) ** 2) / 252.0 - (mkt_sd21 * mkt_sd21),
            np.nan,
        )

    # Rolling 21/63d realized vol & Sharpe for each of the 9 causal cross-sectional factors
    for fn in FACTOR_NAMES:
        fr = out[f"fac_{fn}_ret"]
        m21 = causal_rolling_mean(fr, 21, min_obs=10)
        s21 = causal_rolling_std(fr, 21, min_obs=10)
        m63 = causal_rolling_mean(fr, 63, min_obs=25)
        s63 = causal_rolling_std(fr, 63, min_obs=25)
        out[f"fac_{fn}_vol_21d"] = s21 * s_ann
        out[f"fac_{fn}_vol_63d"] = s63 * s_ann
        out[f"fac_{fn}_sharpe_21d"] = np.where(
            np.isfinite(m21) & np.isfinite(s21) & (s21 > 1e-12),
            (m21 / np.maximum(s21, 1e-12)) * s_ann,
            np.nan,
        )
        out[f"fac_{fn}_sharpe_63d"] = np.where(
            np.isfinite(m63) & np.isfinite(s63) & (s63 > 1e-12),
            (m63 / np.maximum(s63, 1e-12)) * s_ann,
            np.nan,
        )

    _ = session_dates
    if w_sess > 0:
        return {k: v[w_sess:].copy() for k, v in out.items()}
    return out


def _feature_presence_map_for_breadth(feature_cols: Sequence[str]) -> dict[str, str]:
    ohlc_keys = (
        "vol_pk",
        "vol_gk",
        "vol_rs",
        "vol_yz",
        "cs_spread_hl",
        "ar_spread_hl",
        "overnight_var",
        "clv_",
        "wick_",
        "bvc_",
    )
    vol_keys = (
        "amihud_",
        "dvol_",
        "agg_turnover",
        "up_down_vol",
        "trin_",
        "tick_rule_",
        "lead_lag_",
        "cojump_",
    )
    pmap: dict[str, str] = {}
    for c in feature_cols:
        if c.startswith("fac_"):
            pmap[c] = "factor_presence_i8"
        elif any(k in c for k in ohlc_keys):
            pmap[c] = "ohlc_presence_i8"
        elif any(k in c for k in vol_keys):
            pmap[c] = "volume_presence_i8"
        else:
            pmap[c] = "ret_presence_i8"
    return pmap


def _build_us_century_rows(
    sealed_root: Path,
    century_us_dir: Path,
    template_feature_cols: Sequence[str],
) -> dict[str, np.ndarray | list[Any]]:
    """Build strictly-causal 1926-07-01..1999-12-31 US century rows from D2 + century store."""
    ud = pq.read_table(
        sealed_root
        / "v15_clean_data_layer"
        / "modeA_pre2024/derived_indices/us_century_1926_1999_derived_indices.parquet"
    )
    n = ud.num_rows
    dates = [str(x) for x in ud["date"].to_pylist()]
    epochs = ud["session_epoch"].to_numpy(zero_copy_only=False).astype(np.int32)
    n_act = ud["n_active"].to_numpy(zero_copy_only=False).astype(np.int32)
    n_adv = ud["n_adv"].to_numpy(zero_copy_only=False).astype(np.float64)
    n_dec = ud["n_dec"].to_numpy(zero_copy_only=False).astype(np.float64)
    mkt_r = ud["mkt_ret_ew"].to_numpy(zero_copy_only=False).astype(np.float64)
    cs_std = ud["cs_dispersion"].to_numpy(zero_copy_only=False).astype(np.float64)
    cs_iqr = ud["cs_iqr"].to_numpy(zero_copy_only=False).astype(np.float64)
    cs_skew = ud["cs_skew"].to_numpy(zero_copy_only=False).astype(np.float64)
    rho21 = ud["rho_bar_21d"].to_numpy(zero_copy_only=False).astype(np.float64)
    rho63 = ud["rho_bar_63d"].to_numpy(zero_copy_only=False).astype(np.float64)

    epoch_to_idx = {int(e): i for i, e in enumerate(epochs)}
    kurt_arr = np.full(n, np.nan, dtype=np.float64)
    neg2_arr = np.full(n, np.nan, dtype=np.float64)
    pos2_arr = np.full(n, np.nan, dtype=np.float64)
    ent_arr = np.full(n, np.nan, dtype=np.float64)
    eff_arr = np.full(n, np.nan, dtype=np.float64)

    # Stream scale-invariant tail & entropy stats from store/US/century prices[:, 0] (ret_1d_z)
    man = json.loads(
        (century_us_dir / "manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    sess_by_chunk: dict[int, list[tuple[int, int, int]]] = {}
    for s_ci, s0, s1, sday in man["sessions"]:
        sess_by_chunk.setdefault(int(s_ci), []).append((int(s0), int(s1), int(sday)))
    for ci, slist in sorted(sess_by_chunk.items()):
        p_col0 = np.load(century_us_dir / man["chunks"][ci]["dir"] / "prices.npy", mmap_mode="r")[
            :, 0
        ]
        p_mem = np.asarray(p_col0, dtype=np.float64)
        for s0, s1, sday in slist:
            ri = epoch_to_idx.get(sday)
            if ri is None:
                continue
            seg = p_mem[s0:s1]
            m = seg.size
            if m >= 4:
                mu = float(np.mean(seg))
                dx = seg - mu
                m2 = float(np.dot(dx, dx)) / float(m)
                if m2 > 1e-18:
                    kurt_arr[ri] = float(np.mean(dx**4)) / (m2 * m2) - 3.0
                neg2_arr[ri] = float(np.sum(seg <= -2.0)) / float(m)
                pos2_arr[ri] = float(np.sum(seg >= 2.0)) / float(m)
                ent_arr[ri], eff_arr[ri] = compute_cross_sectional_var_entropy(dx)

    base_cn_keys = (
        "ad_diff",
        "ad_ratio",
        "ad_line",
        "ad_line_norm",
        "cs_ret_mean",
        "cs_ret_median",
        "cs_ret_mad",
        "cs_ret_std",
        "cs_ret_iqr",
        "cs_spread_p90_p10",
        "cs_spread_p95_p05",
        "cs_spread_p99_p01",
        "cs_ret_skew",
        "cs_ret_kurt_excess",
        "cs_var_share_entropy_norm",
        "cs_var_eff_rank_ratio",
        "crash_breadth_neg5pct",
        "crash_breadth_neg10pct",
        "surge_breadth_pos5pct",
        "surge_breadth_pos10pct",
        "cs_turbulence_z21",
        "tail_comove_neg_2sigma",
        "tail_comove_pos_2sigma",
        "tail_comove_asym_2sigma",
        "absorption_ratio_k1_63d",
        "absorption_ratio_k3_63d",
        "absorption_cov_eff_rank_norm_63d",
        "absorption_cov_entropy_63d",
        "carbon_log_dispersion",
        "bv_jump_share_21d",
        "absorption_ratio_delta_21_63",
        *(
            f"fac_{fn}_{sfx}"
            for fn in ("mom_12_1", "rev_1m", "rev_5d", "low_vol_63d")
            for sfx in ("ret", "crowd_spread")
        ),
    )
    out: dict[str, Any] = {
        c: np.full(n, np.nan, dtype=np.float64)
        for c in (*dict.fromkeys((*template_feature_cols, *base_cn_keys)),)
    }
    ad_sum = n_adv + n_dec
    ad_diff = n_adv - n_dec
    ad_ratio = np.where(ad_sum > 0.0, n_adv / np.maximum(ad_sum, 1.0), 0.5)
    ad_norm = np.where(ad_sum > 0.0, ad_diff / np.maximum(ad_sum, 1.0), 0.0)
    rana = 1000.0 * ad_norm
    e19_c = causal_ema(rana, 19)
    e39_c = causal_ema(rana, 39)
    mc_osc = e19_c - e39_c
    zweig = causal_ema(ad_ratio, 10)
    zsig = np.where(np.isfinite(zweig), 0.0, np.nan)
    for t in range(10, n):
        if math.isfinite(zweig[t]) and zweig[t] >= 0.615:
            p10 = zweig[t - 10 : t]
            fp = p10[np.isfinite(p10)]
            if fp.size > 0 and float(np.min(fp)) <= 0.40:
                zsig[t] = 1.0

    # Normal-scale-free dispersion baseline using cs_iqr in century era (MAD=0.5*IQR proxy? No —
    # compute exact log(cs_iqr / median_252d(cs_iqr)) directly; keep cs_ret_mad honestly NaN!)
    log_disp = np.full(n, np.nan, dtype=np.float64)
    for t in range(20, n):
        qt = cs_iqr[t]
        if math.isfinite(qt) and qt > 1e-12:
            sl = cs_iqr[max(0, t - 252) : t]
            fv = sl[np.isfinite(sl) & (sl > 1e-12)]
            if fv.size >= 20:
                log_disp[t] = math.log(qt / float(np.median(fv)))

    bv_j = np.full(n, np.nan, dtype=np.float64)
    for t in range(20, n):
        sl = mkt_r[t - 20 : t + 1]
        if bool(np.all(np.isfinite(sl))):
            rv = float(np.dot(sl, sl))
            if rv > 1e-20:
                bv = (
                    (math.pi / 2.0)
                    * (21.0 / 20.0)
                    * float(np.sum(np.abs(sl[1:]) * np.abs(sl[:-1])))
                )
                bv_j[t] = max(0.0, rv - bv) / rv

    out["ad_diff"] = ad_diff
    out["ad_ratio"] = ad_ratio
    out["ad_line"] = np.nancumsum(np.where(np.isfinite(ad_diff), ad_diff, 0.0))
    out["ad_line_norm"] = np.nancumsum(ad_norm)
    out["mcclellan_osc"] = mc_osc
    out["mcclellan_summation"] = np.nancumsum(np.where(np.isfinite(mc_osc), mc_osc, 0.0))
    out["zweig_breadth_thrust"] = zweig
    out["zweig_thrust_signal"] = zsig
    out["cs_ret_mean"] = mkt_r
    out["cs_ret_std"] = cs_std
    out["cs_ret_iqr"] = cs_iqr
    out["carbon_log_dispersion"] = log_disp
    out["cs_ret_skew"] = cs_skew
    out["cs_ret_kurt_excess"] = kurt_arr
    out["pollet_wilson_avg_corr_21d"] = np.clip(rho21, 0.0, 1.0)
    out["pollet_wilson_avg_corr_63d"] = np.clip(rho63, 0.0, 1.0)
    out["tail_comove_neg_2sigma"] = neg2_arr
    out["tail_comove_pos_2sigma"] = pos2_arr
    out["tail_comove_asym_2sigma"] = pos2_arr - neg2_arr
    out["bv_jump_share_21d"] = bv_j
    out["cs_var_share_entropy_norm"] = ent_arr
    out["cs_var_eff_rank_ratio"] = eff_arr

    # Meta columns
    out["session_date"] = dates
    out["session_epoch_day"] = epochs
    out["avail_ts_ns"] = np.asarray(
        [session_close_avail_ts_ns("US", d) for d in dates], dtype=np.int64
    )
    out["era_regime"] = ["CENTURY_1926_1999"] * n
    out["n_active_assets"] = n_act
    out["n_valid_ret_assets"] = n_act
    out["ret_presence_i8"] = np.where(
        np.isfinite(mkt_r), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
    ).astype(np.int8)
    out["ohlc_presence_i8"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    out["volume_presence_i8"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    out["factor_presence_i8"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    out["_ema_seed"] = {
        "ema19": float(e19_c[-1]) if n > 0 and math.isfinite(e19_c[-1]) else math.nan,
        "ema39": float(e39_c[-1]) if n > 0 and math.isfinite(e39_c[-1]) else math.nan,
        "zweig": float(zweig[-1]) if n > 0 and math.isfinite(zweig[-1]) else math.nan,
        "ad_line": float(out["ad_line"][-1])
        if n > 0 and math.isfinite(out["ad_line"][-1])
        else 0.0,
        "ad_line_norm": float(out["ad_line_norm"][-1])
        if n > 0 and math.isfinite(out["ad_line_norm"][-1])
        else 0.0,
        "mcclellan_summation": float(out["mcclellan_summation"][-1])
        if n > 0 and math.isfinite(out["mcclellan_summation"][-1])
        else 0.0,
    }
    return out


def _build_cn_century_rows(
    sealed_root: Path,
    template_feature_cols: Sequence[str],
) -> dict[str, Any]:
    """Build strictly-causal 1990-12-19..1999-12-29 CN century rows from pre-2000 CN panel."""
    p = sealed_root / "dataset_v14_complete/century/v13/century_pre2000_panel_CN.parquet"
    df = pq.read_table(
        p,
        columns=["date", "asset", "ret_1d", "mom_5d", "mom_21d", "mom_252d", "vol_21d", "vol_63d"],
    ).to_pandas()
    df = df.sort_values(["date", "asset"], kind="mergesort")
    dates = sorted(df["date"].astype(str).unique().tolist())
    n = len(dates)
    epochs = np.asarray([iso_date_to_epoch_day(d) for d in dates], dtype=np.int32)
    base_cn_keys = (
        "ad_diff",
        "ad_ratio",
        "ad_line",
        "ad_line_norm",
        "cs_ret_mean",
        "cs_ret_median",
        "cs_ret_mad",
        "cs_ret_std",
        "cs_ret_iqr",
        "cs_spread_p90_p10",
        "cs_spread_p95_p05",
        "cs_spread_p99_p01",
        "cs_ret_skew",
        "cs_ret_kurt_excess",
        "cs_var_share_entropy_norm",
        "cs_var_eff_rank_ratio",
        "crash_breadth_neg5pct",
        "crash_breadth_neg10pct",
        "surge_breadth_pos5pct",
        "surge_breadth_pos10pct",
        "cs_turbulence_z21",
        "tail_comove_neg_2sigma",
        "tail_comove_pos_2sigma",
        "tail_comove_asym_2sigma",
        "absorption_ratio_k1_63d",
        "absorption_ratio_k3_63d",
        "absorption_cov_eff_rank_norm_63d",
        "absorption_cov_entropy_63d",
        "carbon_log_dispersion",
        "bv_jump_share_21d",
        "absorption_ratio_delta_21_63",
        *(
            f"fac_{fn}_{sfx}"
            for fn in ("mom_12_1", "rev_1m", "rev_5d", "low_vol_63d")
            for sfx in ("ret", "crowd_spread")
        ),
    )
    out: dict[str, Any] = {
        c: np.full(n, np.nan, dtype=np.float64)
        for c in (*dict.fromkeys((*template_feature_cols, *base_cn_keys)),)
    }
    n_act = np.zeros(n, dtype=np.int32)
    n_vr = np.zeros(n, dtype=np.int32)
    fac_p = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    rana = np.full(n, np.nan, dtype=np.float64)
    adv_frac = np.full(n, np.nan, dtype=np.float64)
    bucket_rets = np.full((n, 4), np.nan, dtype=np.float64)
    ar_k3_21 = np.full(n, np.nan, dtype=np.float64)
    ar_k3_63 = np.full(n, np.nan, dtype=np.float64)
    mean_v21 = np.full(n, np.nan, dtype=np.float64)
    mean_v63 = np.full(n, np.nan, dtype=np.float64)

    # Strictly lag signals per asset by 1 trading session so signal[t-1] -> ret[t]!
    prev_sigs: dict[str, tuple[float, float, float, float, float]] = {}
    cum_ad = 0.0
    cum_ad_n = 0.0
    for ti, (d_str, grp) in enumerate(df.groupby("date", sort=True)):
        _ = d_str
        assets = grp["asset"].astype(str).to_numpy()
        rets = grp["ret_1d"].to_numpy(dtype=np.float64)
        m5 = grp["mom_5d"].to_numpy(dtype=np.float64)
        m21 = grp["mom_21d"].to_numpy(dtype=np.float64)
        m252 = grp["mom_252d"].to_numpy(dtype=np.float64)
        v21 = grp["vol_21d"].to_numpy(dtype=np.float64)
        v63 = grp["vol_63d"].to_numpy(dtype=np.float64)
        n_act[ti] = int(assets.size)
        ok = np.isfinite(rets)
        rv = rets[ok]
        n_vr[ti] = int(rv.size)
        if rv.size >= 1:
            rvc = np.clip(rv, RET_MOMENT_CLIP_LO, RET_MOMENT_CLIP_HI)
            na = int(np.sum(rv > 0.0))
            nd = int(np.sum(rv < 0.0))
            asum = na + nd
            out["ad_diff"][ti] = float(na - nd)
            cum_ad += float(na - nd)
            out["ad_line"][ti] = cum_ad
            if asum > 0:
                adr = float(na) / float(asum)
                out["ad_ratio"][ti] = adr
                adv_frac[ti] = adr
                an = float(na - nd) / float(asum)
                cum_ad_n += an
                out["ad_line_norm"][ti] = cum_ad_n
                rana[ti] = 1000.0 * an
            mu = float(np.mean(rvc))
            med = float(np.median(rv))
            out["cs_ret_mean"][ti] = mu
            out["cs_ret_median"][ti] = med
            out["cs_ret_mad"][ti] = float(np.median(np.abs(rv - med)))
            if rv.size >= 2:
                dx = rvc - mu
                out["cs_ret_std"][ti] = math.sqrt(float(np.dot(dx, dx)) / float(rv.size - 1))
                p01, p05, p10, p25, p75, p90, p95, p99 = np.percentile(
                    rv, [1, 5, 10, 25, 75, 90, 95, 99]
                )
                out["cs_ret_iqr"][ti] = float(p75 - p25)
                out["cs_spread_p90_p10"][ti] = float(p90 - p10)
                out["cs_spread_p95_p05"][ti] = float(p95 - p05)
                out["cs_spread_p99_p01"][ti] = float(p99 - p01)
                m2p = float(np.dot(dx, dx)) / float(rv.size)
                if m2p > 1e-24 and rv.size >= 3:
                    out["cs_ret_skew"][ti] = float(np.mean(dx**3)) / (m2p**1.5)
                    if rv.size >= 4:
                        out["cs_ret_kurt_excess"][ti] = float(np.mean(dx**4)) / (m2p * m2p) - 3.0
                out["cs_var_share_entropy_norm"][ti], out["cs_var_eff_rank_ratio"][ti] = (
                    compute_cross_sectional_var_entropy(rvc)
                )
            out["crash_breadth_neg5pct"][ti] = float(np.sum(rv <= -0.05)) / float(rv.size)
            out["crash_breadth_neg10pct"][ti] = float(np.sum(rv <= -0.10)) / float(rv.size)
            out["surge_breadth_pos5pct"][ti] = float(np.sum(rv >= 0.05)) / float(rv.size)
            out["surge_breadth_pos10pct"][ti] = float(np.sum(rv >= 0.10)) / float(rv.size)

            # Strictly lagged t-1 signals -> t returns!
            a_ok = assets[ok]
            lm5 = np.full(a_ok.size, np.nan, dtype=np.float64)
            lm21 = np.full(a_ok.size, np.nan, dtype=np.float64)
            lm252 = np.full(a_ok.size, np.nan, dtype=np.float64)
            lv21 = np.full(a_ok.size, np.nan, dtype=np.float64)
            lv63 = np.full(a_ok.size, np.nan, dtype=np.float64)
            for j, ak in enumerate(a_ok):
                ps = prev_sigs.get(ak)
                if ps is not None:
                    lm5[j], lm21[j], lm252[j], lv21[j], lv63[j] = ps
            fv21 = v21[ok]
            fv21 = fv21[np.isfinite(fv21) & (fv21 > 0.0)]
            if fv21.size:
                mean_v21[ti] = float(np.mean(fv21 * fv21))
            fv63 = v63[ok]
            fv63 = fv63[np.isfinite(fv63) & (fv63 > 0.0)]
            if fv63.size:
                mean_v63[ti] = float(np.mean(fv63 * fv63))
            ok_sd = np.isfinite(lv21) & (lv21 > 1e-8)
            if int(np.sum(ok_sd)) >= 1:
                zr = np.clip(rvc[ok_sd] / lv21[ok_sd], -25.0, 25.0)
                out["cs_turbulence_z21"][ti] = float(np.mean(zr * zr))
                n2 = float(np.sum(zr <= -2.0)) / float(zr.size)
                p2 = float(np.sum(zr >= 2.0)) / float(zr.size)
                out["tail_comove_neg_2sigma"][ti] = n2
                out["tail_comove_pos_2sigma"][ti] = p2
                out["tail_comove_asym_2sigma"][ti] = p2 - n2
            if int(np.sum(ok_sd)) >= 8:
                sb = lv21[ok_sd]
                rb = rvc[ok_sd]
                sq = np.minimum(
                    np.searchsorted(np.percentile(sb, [25, 50, 75]), sb, side="right"), 3
                )
                for bk in range(4):
                    mb = sq == bk
                    if bool(np.any(mb)):
                        bucket_rets[ti, bk] = float(np.mean(rb[mb]))
            if ti >= 25:
                a1, a3, er, en = compute_eigen_absorption_metrics(
                    bucket_rets[max(0, ti - 62) : ti + 1], min_obs=25, min_buckets=4, top_k=3
                )
                out["absorption_ratio_k1_63d"][ti] = a1
                out["absorption_ratio_k3_63d"][ti] = a3
                out["absorption_cov_eff_rank_norm_63d"][ti] = er
                out["absorption_cov_entropy_63d"][ti] = en
                ar_k3_63[ti] = a3
                _, ar_k3_21[ti], _, _ = compute_eigen_absorption_metrics(
                    bucket_rets[max(0, ti - 20) : ti + 1], min_obs=12, min_buckets=4, top_k=3
                )
            if a_ok.size >= 10:
                mom_12_1 = np.where(
                    np.isfinite(lm252) & np.isfinite(lm21) & (1.0 + lm21 > 1e-6),
                    (1.0 + lm252) / np.maximum(1.0 + lm21, 1e-6) - 1.0,
                    np.nan,
                )
                got = False
                for fname, sig in (
                    ("mom_12_1", mom_12_1),
                    ("rev_1m", -lm21),
                    ("rev_5d", -lm5),
                    ("low_vol_63d", -lv63),
                ):
                    fr, fc = compute_long_short_quintile_factor(sig, rvc)
                    out[f"fac_{fname}_ret"][ti] = fr
                    out[f"fac_{fname}_crowd_spread"][ti] = fc
                    got = got or math.isfinite(fr)
                if got:
                    fac_p[ti] = PRESENCE_FRESH
        prev_sigs = {
            assets[i]: (float(m5[i]), float(m21[i]), float(m252[i]), float(v21[i]), float(v63[i]))
            for i in range(assets.size)
        }

    e19_cn = causal_ema(rana, 19)
    e39_cn = causal_ema(rana, 39)
    mc_osc = e19_cn - e39_cn
    out["mcclellan_osc"] = mc_osc
    out["mcclellan_summation"] = np.nancumsum(np.where(np.isfinite(mc_osc), mc_osc, 0.0))
    zw = causal_ema(adv_frac, 10)
    out["zweig_breadth_thrust"] = zw
    zs = np.where(np.isfinite(zw), 0.0, np.nan)
    for t in range(10, n):
        if math.isfinite(zw[t]) and zw[t] >= 0.615:
            p10 = zw[t - 10 : t]
            fp = p10[np.isfinite(p10)]
            if fp.size > 0 and float(np.min(fp)) <= 0.40:
                zs[t] = 1.0
    out["zweig_thrust_signal"] = zs
    mad_a = out["cs_ret_mad"]
    for t in range(20, n):
        if math.isfinite(mad_a[t]) and mad_a[t] > 1e-12:
            sl = mad_a[max(0, t - 252) : t]
            fv = sl[np.isfinite(sl) & (sl > 1e-12)]
            if fv.size >= 20:
                out["carbon_log_dispersion"][t] = math.log(mad_a[t] / float(np.median(fv)))
    mr = out["cs_ret_mean"]
    ms21 = causal_rolling_std(mr, 21, min_obs=10)
    ms63 = causal_rolling_std(mr, 63, min_obs=25)
    out["pollet_wilson_avg_corr_21d"] = np.where(
        np.isfinite(ms21) & np.isfinite(mean_v21) & (mean_v21 > 1e-18),
        np.clip((ms21 * ms21) / np.maximum(mean_v21, 1e-18), 0.0, 1.0),
        np.nan,
    )
    out["pollet_wilson_avg_corr_63d"] = np.where(
        np.isfinite(ms63) & np.isfinite(mean_v63) & (mean_v63 > 1e-18),
        np.clip((ms63 * ms63) / np.maximum(mean_v63, 1e-18), 0.0, 1.0),
        np.nan,
    )
    for t in range(20, n):
        sl = mr[t - 20 : t + 1]
        if bool(np.all(np.isfinite(sl))):
            smax = float(np.max(np.abs(sl)))
            if smax > 0.0:
                _, e_sl = math.frexp(smax)
                sl_u = np.ldexp(sl, -e_sl)
                rv_s = math.fsum((sl_u * sl_u).tolist())
                if rv_s > 0.0:
                    bv = (
                        (math.pi / 2.0)
                        * (21.0 / 20.0)
                        * math.fsum((np.abs(sl_u[1:]) * np.abs(sl_u[:-1])).tolist())
                    )
                    out["bv_jump_share_21d"][t] = max(0.0, rv_s - bv) / rv_s
    for t in range(60, n):
        if math.isfinite(ar_k3_21[t]):
            sl = ar_k3_63[max(0, t - 252) : t]
            fv = sl[np.isfinite(sl)]
            if fv.size >= 40:
                zv = _safe_zscore_1d(float(ar_k3_21[t]), fv, ddof=1)
                if math.isfinite(zv):
                    out["absorption_ratio_delta_21_63"][t] = zv
    s252 = math.sqrt(252.0)
    for fn in ("mom_12_1", "rev_1m", "rev_5d", "low_vol_63d"):
        fr = out[f"fac_{fn}_ret"]
        m21_f = causal_rolling_mean(fr, 21, min_obs=10)
        s21_f = causal_rolling_std(fr, 21, min_obs=10)
        m63_f = causal_rolling_mean(fr, 63, min_obs=25)
        s63_f = causal_rolling_std(fr, 63, min_obs=25)
        out[f"fac_{fn}_vol_21d"] = s21_f * s252
        out[f"fac_{fn}_vol_63d"] = s63_f * s252
        out[f"fac_{fn}_sharpe_21d"] = np.where(
            np.isfinite(m21_f) & np.isfinite(s21_f) & (s21_f > 1e-12),
            (m21_f / np.maximum(s21_f, 1e-12)) * s252,
            np.nan,
        )
        out[f"fac_{fn}_sharpe_63d"] = np.where(
            np.isfinite(m63_f) & np.isfinite(s63_f) & (s63_f > 1e-12),
            (m63_f / np.maximum(s63_f, 1e-12)) * s252,
            np.nan,
        )

    out["session_date"] = dates
    out["session_epoch_day"] = epochs
    out["avail_ts_ns"] = np.asarray(
        [session_close_avail_ts_ns("CN", d) for d in dates], dtype=np.int64
    )
    out["era_regime"] = ["CENTURY_1990_1999"] * n
    out["n_active_assets"] = n_act
    out["n_valid_ret_assets"] = n_vr
    out["ret_presence_i8"] = np.where(np.isfinite(mr), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
        np.int8
    )
    out["ohlc_presence_i8"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    out["volume_presence_i8"] = np.full(n, PRESENCE_ERA_ABSENT, dtype=np.int8)
    out["factor_presence_i8"] = fac_p
    out["_ema_seed"] = {
        "ema19": float(e19_cn[-1]) if n > 0 and math.isfinite(e19_cn[-1]) else math.nan,
        "ema39": float(e39_cn[-1]) if n > 0 and math.isfinite(e39_cn[-1]) else math.nan,
        "zweig": float(zw[-1]) if n > 0 and math.isfinite(zw[-1]) else math.nan,
        "ad_line": float(out["ad_line"][-1])
        if n > 0 and math.isfinite(out["ad_line"][-1])
        else 0.0,
        "ad_line_norm": float(out["ad_line_norm"][-1])
        if n > 0 and math.isfinite(out["ad_line_norm"][-1])
        else 0.0,
        "mcclellan_summation": float(out["mcclellan_summation"][-1])
        if n > 0 and math.isfinite(out["mcclellan_summation"][-1])
        else 0.0,
    }
    return out


class _VStackMulti2D:
    """Zero-copy row-indexing adapter stacking arbitrary 2D arrays/memmaps vertically."""

    def __init__(self, blocks: Sequence[np.ndarray]) -> None:
        self.blocks = [b for b in blocks if b.shape[0] > 0]
        self.offsets: list[int] = []
        cur = 0
        for b in self.blocks:
            self.offsets.append(cur)
            cur += int(b.shape[0])
        ncols = int(blocks[0].shape[1]) if blocks else 0
        self.shape = (cur, ncols)

    def __getitem__(self, row: int) -> np.ndarray:
        for i in range(len(self.blocks) - 1, -1, -1):
            off = self.offsets[i]
            if row >= off:
                return self.blocks[i][row - off]
        return self.blocks[0][row]


def _parquet_max_iso_date(pq_path: Path, date_col: str = "date") -> str:
    """Return exact validated maximum ``YYYY-MM-DD`` date across all non-null Parquet rows.

    Streams ``date_col`` across batches (never trusts untrimmed row-group ASCII ``max`` or
    ``[:10]`` truncation): rejects ``binary``/unsupported dtypes, decodes referenced values of
    dictionary-encoded strings, rejects empty/whitespace-padded/malformed/impossible calendar
    dates, and normalizes timezone-aware Arrow timestamps to UTC before extracting the ISO date.
    """
    pf = pq.ParquetFile(pq_path)
    if pf.metadata.num_rows == 0:
        raise ValueError(f"Empty US Y2K warmup archive: {pq_path}")
    col_idx = pf.schema_arrow.get_field_index(date_col)
    if col_idx < 0:
        raise ValueError(f"Missing date column {date_col!r} in warmup archive: {pq_path}")
    ft = pf.schema_arrow.field(col_idx).type
    is_dict_str = pa.types.is_dictionary(ft) and (
        pa.types.is_string(ft.value_type) or pa.types.is_large_string(ft.value_type)
    )
    is_str = pa.types.is_string(ft) or pa.types.is_large_string(ft) or is_dict_str
    is_temporal = pa.types.is_date(ft) or pa.types.is_timestamp(ft)
    if not (is_str or is_temporal):
        raise ValueError(
            f"Unsupported date column dtype {ft!r} for {date_col!r} in warmup archive: {pq_path}"
        )

    empty_s = pa.scalar("", type=pa.large_string())
    seen_valid: set[str] = set()
    max_s: str | None = None
    for batch in pf.iter_batches(batch_size=1_000_000, columns=[date_col]):
        nn = batch[date_col].drop_null()
        if len(nn) == 0:
            continue
        if is_str:
            u_raw = pc.unique(nn)
            if is_dict_str:
                u_raw = u_raw.dictionary_decode()
            u = u_raw.cast(pa.large_string())
            if bool(pc.any(pc.equal(u, empty_s)).as_py()):
                raise ValueError(f"Empty date string in {date_col!r} of warmup archive: {pq_path}")
            if bool(pc.any(pc.not_equal(u, pc.utf8_trim_whitespace(u))).as_py()):
                raise ValueError(
                    f"Whitespace-padded date string in {date_col!r} of warmup archive: {pq_path}"
                )
            if bool(pc.any(pc.invert(pc.match_substring_regex(u, r"^\d{4}-\d{2}-\d{2}$"))).as_py()):
                raise ValueError(
                    f"Malformed ISO date string in {date_col!r} of warmup archive: {pq_path}"
                )
            for ds in u.to_pylist():
                if ds not in seen_valid:
                    _ = iso_date_to_epoch_day(ds)
                    seen_valid.add(ds)
                    if max_s is None or ds > max_s:
                        max_s = ds
        else:
            arr_t = nn.type
            if pa.types.is_timestamp(arr_t):
                ticks_per_day = {
                    "s": 86_400,
                    "ms": 86_400_000,
                    "us": 86_400_000_000,
                    "ns": 86_400_000_000_000,
                }[arr_t.unit]
                raw_max = pc.max(nn.cast(pa.int64())).as_py()
                if raw_max is not None:
                    epoch_day = int(raw_max) // ticks_per_day
                    ds = (dt.date(1970, 1, 1) + dt.timedelta(days=epoch_day)).isoformat()
                    _ = iso_date_to_epoch_day(ds)
                    if max_s is None or ds > max_s:
                        max_s = ds
            elif pa.types.is_date32(arr_t):
                raw_max = pc.max(nn.cast(pa.int32())).as_py()
                if raw_max is not None:
                    ds = (dt.date(1970, 1, 1) + dt.timedelta(days=int(raw_max))).isoformat()
                    _ = iso_date_to_epoch_day(ds)
                    if max_s is None or ds > max_s:
                        max_s = ds
            elif pa.types.is_date64(arr_t):
                raw_max = pc.max(nn.cast(pa.int64())).as_py()
                if raw_max is not None:
                    epoch_day = int(raw_max) // 86_400_000
                    ds = (dt.date(1970, 1, 1) + dt.timedelta(days=epoch_day)).isoformat()
                    _ = iso_date_to_epoch_day(ds)
                    if max_s is None or ds > max_s:
                        max_s = ds
            else:
                b_max = pc.max(nn).as_py()
                if b_max is not None:
                    ds = b_max.isoformat()
                    _ = iso_date_to_epoch_day(ds)
                    if max_s is None or ds > max_s:
                        max_s = ds
    if max_s is None:
        raise ValueError(f"All-null date column {date_col!r} in warmup archive: {pq_path}")
    return max_s


def _load_us_y2k_warmup_arrays(
    wiki_prices_parquet: Path,
    boris_stooq_parquet: Path | None,
    tk_to_col: Mapping[str, int],
    n_assets: int,
    *,
    panel_day0_open_adj: np.ndarray,
    panel_day0_close_adj: np.ndarray,
    panel_day0_vol_raw: np.ndarray,
    base_tickers_cutoff: int = 4213,
    panel_last_close_adj: np.ndarray | None = None,
    day0_date: str = "2000-01-03",
    max_sessions: int = Y2K_WARMUP_MAX_SESSIONS,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Load strictly pre-2024, survivorship-free US pre-2000 warmup bars for Y2K continuity.

    Replaces any post-2023 Yahoo harvest with frozen pre-2024 survivorship-free archives:
      1. Primary: ``wiki_prices.parquet`` (Quandl WIKI, frozen ``2018-03-27``).
      2. Secondary (missing tickers only): ``boris_stooq_2017.parquet`` (frozen ``2017-11-10``).

    Fails closed if either archive contains ANY row with ``date >= '2024-01-01'``, preventing
    post-2023 Mode-B split factor leakage into 1997–1999 warmup prices or share volumes.
    Only tickers active on ``day0_date`` in ``panels/US`` are populated (prevents recycled
    post-2000 ticker double-counting such as ``AABA`` vs ``YHOO``).
    """
    max_sess_i = _require_strict_int(max_sessions, "max_sessions", min_value=1)
    base_cut = _require_strict_int(base_tickers_cutoff, "base_tickers_cutoff", min_value=0)
    if not wiki_prices_parquet.is_file():
        raise FileNotFoundError(
            f"Missing read-only primary US Y2K warmup parquet: {wiki_prices_parquet}"
        )
    wiki_max_d = _parquet_max_iso_date(wiki_prices_parquet, "date")
    if wiki_max_d >= "2024-01-01":
        raise ValueError(
            f"US Y2K warmup archive must be strictly pre-2024 (< 2024-01-01), "
            f"got max_date={wiki_max_d!r} in {wiki_prices_parquet}"
        )
    boris_max_d: str | None = None
    if boris_stooq_parquet is not None:
        if not boris_stooq_parquet.is_file():
            raise FileNotFoundError(
                f"Missing read-only secondary US Y2K warmup parquet: {boris_stooq_parquet}"
            )
        boris_max_d = _parquet_max_iso_date(boris_stooq_parquet, "date")
        if boris_max_d >= "2024-01-01":
            raise ValueError(
                f"US Y2K warmup archive must be strictly pre-2024 (< 2024-01-01), "
                f"got max_date={boris_max_d!r} in {boris_stooq_parquet}"
            )

    oa0 = np.asarray(panel_day0_open_adj, dtype=np.float64)
    ca0 = np.asarray(panel_day0_close_adj, dtype=np.float64)
    vr0 = np.asarray(panel_day0_vol_raw, dtype=np.float64)
    if oa0.shape != (n_assets,) or ca0.shape != (n_assets,) or vr0.shape != (n_assets,):
        raise ValueError(
            f"Day-0 panel anchor shape mismatch for n_assets={n_assets}: "
            f"oa0={oa0.shape} ca0={ca0.shape} vr0={vr0.shape}"
        )
    active0 = np.isfinite(oa0) & (oa0 > 0.0) & np.isfinite(ca0) & (ca0 > 0.0)
    col_to_tk = {int(ci): str(tk) for tk, ci in tk_to_col.items()}

    w_df = pq.read_table(
        wiki_prices_parquet,
        filters=[("date", ">=", "1997-06-01"), ("date", "<=", day0_date)],
        columns=[
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
            "adj_volume",
        ],
    ).to_pandas()
    w_df["date_s"] = w_df["date"].astype(str).str.slice(0, 10)
    w_df = w_df[w_df["date_s"] <= day0_date]
    w_pre = w_df[w_df["date_s"] < "2000-01-01"]
    w0_df = w_df[w_df["date_s"] == day0_date].drop_duplicates("symbol")

    b_pre = None
    b0_df = None
    date_union: set[str] = set(w_pre["date_s"].unique().tolist())
    if boris_stooq_parquet is not None:
        b_df = pq.read_table(
            boris_stooq_parquet,
            filters=[("date", ">=", "1997-06-01"), ("date", "<=", day0_date)],
            columns=[
                "symbol",
                "date",
                "adj_open",
                "adj_high",
                "adj_low",
                "adj_close",
                "volume",
            ],
        ).to_pandas()
        b_df["date_s"] = b_df["date"].astype(str).str.slice(0, 10)
        b_df = b_df[b_df["date_s"] <= day0_date]
        b_pre = b_df[b_df["date_s"] < "2000-01-01"]
        b0_df = b_df[b_df["date_s"] == day0_date].drop_duplicates("symbol")
        date_union.update(b_pre["date_s"].unique().tolist())

    dates_w = sorted(d for d in date_union if d < "2000-01-01")[-max_sess_i:]
    d_set = set(dates_w)
    d_to_row = {d: i for i, d in enumerate(dates_w)}
    tw = len(dates_w)

    ow = np.full((tw, n_assets), np.nan, dtype=np.float32)
    hw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    lw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    cw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    vw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    dvw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    trw = np.zeros((tw, n_assets), dtype=bool)

    claimed_syms: set[str] = set()
    wiki_plan: dict[str, tuple[int, float, float | None, bool]] = {}
    boris_plan: dict[str, tuple[int, float, float | None, bool]] = {}
    vol_masked_details: list[dict[str, Any]] = []
    rename_skipped: list[str] = []

    def _plan_base_ticker(
        sym: str,
        ci: int,
        src_name: str,
        ao_arc: float,
        ac_arc: float,
        av_arc: float,
    ) -> tuple[bool, float, float | None]:
        """Reconcile frozen archive day-0 bar against Mode-A panels/US day-0 bar (zero Mode B)."""
        if not (math.isfinite(ao_arc) and math.isfinite(ac_arc) and ao_arc > 0.0 and ac_arc > 0.0):
            return False, math.nan, None
        rp = float(oa0[ci]) / ao_arc
        oc_rat = (float(ca0[ci]) / float(oa0[ci])) / (ac_arc / ao_arc)
        if not (math.isfinite(rp) and rp > 0.0 and math.isfinite(oc_rat)):
            return False, math.nan, None
        if abs(oc_rat - 1.0) > 0.25:
            rename_skipped.append(sym)
            return False, math.nan, None
        if math.isfinite(vr0[ci]) and vr0[ci] > 0.0 and math.isfinite(av_arc) and av_arc > 0.0:
            rv = float(vr0[ci]) / av_arc
            prod = rp * rv
            vol_ok = (0.95 <= rv <= 1.05) or (0.25 <= prod <= 2.5)
            if not vol_ok and abs(oc_rat - 1.0) > 0.05:
                rename_skipped.append(sym)
                return False, math.nan, None
            if vol_ok:
                v_scale = 1.0 if abs(rv - 1.0) <= 0.02 else rv
                return True, rp, v_scale
            vol_masked_details.append(
                {
                    "symbol": sym,
                    "source": src_name,
                    "p_scale": round(rp, 6),
                    "v_ratio_day0": round(rv, 6),
                    "p_scale_times_v_ratio": round(prod, 6),
                }
            )
            return True, rp, None
        return True, rp, None

    # Priority 1: wiki_prices.parquet (Quandl WIKI, frozen 2018-03-27)
    for sym_r, ao_r, ac_r, av_r in zip(
        w0_df["symbol"].astype(str).to_numpy(),
        w0_df["adj_open"].to_numpy(dtype=np.float64),
        w0_df["adj_close"].to_numpy(dtype=np.float64),
        w0_df["adj_volume"].to_numpy(dtype=np.float64),
        strict=True,
    ):
        ci = tk_to_col.get(sym_r)
        if ci is None or not bool(active0[ci]) or sym_r in claimed_syms:
            continue
        if ci >= base_cut:
            if math.isfinite(ac_r) and ac_r > 0.0 and abs(float(ca0[ci]) / ac_r - 1.0) <= 0.05:
                wiki_plan[sym_r] = (ci, 1.0, 1.0, True)
                claimed_syms.add(sym_r)
        else:
            keep, rp, vs = _plan_base_ticker(
                sym_r, ci, "wiki", float(ao_r), float(ac_r), float(av_r)
            )
            claimed_syms.add(sym_r)
            if keep:
                wiki_plan[sym_r] = (ci, rp, vs, False)

    # Priority 2: boris_stooq_2017.parquet (frozen 2017-11-10) for remaining active0 tickers only
    if b0_df is not None:
        for sym_r, ao_r, ac_r, bv_r in zip(
            b0_df["symbol"].astype(str).to_numpy(),
            b0_df["adj_open"].to_numpy(dtype=np.float64),
            b0_df["adj_close"].to_numpy(dtype=np.float64),
            b0_df["volume"].to_numpy(dtype=np.float64),
            strict=True,
        ):
            ci = tk_to_col.get(sym_r)
            if ci is None or not bool(active0[ci]) or sym_r in claimed_syms:
                continue
            if ci >= base_cut:
                if math.isfinite(ac_r) and ac_r > 0.0 and abs(float(ca0[ci]) / ac_r - 1.0) <= 0.05:
                    boris_plan[sym_r] = (ci, 1.0, 1.0, True)
                    claimed_syms.add(sym_r)
            else:
                keep, rp, vs = _plan_base_ticker(
                    sym_r, ci, "boris", float(ao_r), float(ac_r), float(bv_r)
                )
                claimed_syms.add(sym_r)
                if keep:
                    boris_plan[sym_r] = (ci, rp, vs, False)

    matched_rows = 0
    matched_by_src = {"wiki_base": 0, "wiki_added": 0, "boris_base": 0, "boris_added": 0}
    seen_last_src: dict[int, str] = {}
    last_ri = tw - 1

    if wiki_plan and tw > 0:
        wp = w_pre[w_pre["date_s"].isin(d_set) & w_pre["symbol"].astype(str).isin(wiki_plan)]
        s_col = wp["symbol"].astype(str).to_numpy()
        d_col = wp["date_s"].to_numpy()
        ao_a = wp["adj_open"].to_numpy(dtype=np.float64)
        ah_a = wp["adj_high"].to_numpy(dtype=np.float64)
        al_a = wp["adj_low"].to_numpy(dtype=np.float64)
        ac_a = wp["adj_close"].to_numpy(dtype=np.float64)
        av_a = wp["adj_volume"].to_numpy(dtype=np.float64)
        rc_a = wp["close"].to_numpy(dtype=np.float64)
        rv_a = wp["volume"].to_numpy(dtype=np.float64)
        for i in range(s_col.size):
            ci, rp, vs, is_added = wiki_plan[s_col[i]]
            ri = d_to_row[d_col[i]]
            oo, hh, ll, cc = ao_a[i] * rp, ah_a[i] * rp, al_a[i] * rp, ac_a[i] * rp
            if not (
                math.isfinite(oo)
                and math.isfinite(hh)
                and math.isfinite(ll)
                and math.isfinite(cc)
                and oo > 0.0
                and ll > 0.0
                and hh >= ll
                and ll <= oo <= hh
                and ll <= cc <= hh
            ):
                continue
            ow[ri, ci] = np.float32(oo)
            hw[ri, ci] = np.float32(hh)
            lw[ri, ci] = np.float32(ll)
            cw[ri, ci] = np.float32(cc)
            if is_added:
                vv = rv_a[i]
                rc = rc_a[i]
                if math.isfinite(vv) and vv >= 0.0 and math.isfinite(rc) and rc > 0.0:
                    vw[ri, ci] = np.float32(vv)
                    dvw[ri, ci] = np.float32(rc * vv)
                    trw[ri, ci] = vv > 0.0
            elif vs is not None:
                vv = av_a[i] * vs
                if math.isfinite(vv) and vv >= 0.0:
                    vw[ri, ci] = np.float32(vv)
                    dvw[ri, ci] = np.float32(cc * vv)
                    trw[ri, ci] = vv > 0.0
            if ri == last_ri:
                seen_last_src[ci] = "wiki_added" if is_added else "wiki_base"
            matched_rows += 1

    if boris_plan and b_pre is not None and tw > 0:
        bp = b_pre[b_pre["date_s"].isin(d_set) & b_pre["symbol"].astype(str).isin(boris_plan)]
        s_col = bp["symbol"].astype(str).to_numpy()
        d_col = bp["date_s"].to_numpy()
        ao_a = bp["adj_open"].to_numpy(dtype=np.float64)
        ah_a = bp["adj_high"].to_numpy(dtype=np.float64)
        al_a = bp["adj_low"].to_numpy(dtype=np.float64)
        ac_a = bp["adj_close"].to_numpy(dtype=np.float64)
        bv_a = bp["volume"].to_numpy(dtype=np.float64)
        for i in range(s_col.size):
            ci, rp, vs, is_added = boris_plan[s_col[i]]
            ri = d_to_row[d_col[i]]
            oo, hh, ll, cc = ao_a[i] * rp, ah_a[i] * rp, al_a[i] * rp, ac_a[i] * rp
            if not (
                math.isfinite(oo)
                and math.isfinite(hh)
                and math.isfinite(ll)
                and math.isfinite(cc)
                and oo > 0.0
                and ll > 0.0
                and hh >= ll
                and ll <= oo <= hh
                and ll <= cc <= hh
            ):
                continue
            ow[ri, ci] = np.float32(oo)
            hw[ri, ci] = np.float32(hh)
            lw[ri, ci] = np.float32(ll)
            cw[ri, ci] = np.float32(cc)
            if vs is not None:
                vv = bv_a[i] * vs
                if math.isfinite(vv) and vv >= 0.0:
                    vw[ri, ci] = np.float32(vv)
                    dvw[ri, ci] = np.float32(cc * vv)
                    trw[ri, ci] = vv > 0.0
            if ri == last_ri:
                seen_last_src[ci] = "boris_added" if is_added else "boris_base"
            matched_rows += 1

    for src_lbl in seen_last_src.values():
        matched_by_src[src_lbl] += 1

    ep_w = np.asarray([iso_date_to_epoch_day(d) for d in dates_w], dtype=np.int32)
    last_matched_mask = (
        (np.isfinite(cw[-1]) & (cw[-1] > 0.0)) if tw > 0 else np.zeros(n_assets, dtype=bool)
    )
    last_active = int(np.sum(last_matched_mask))

    def _src_meta(path_p: Path, role: str, max_d: str) -> dict[str, Any]:
        st_p = path_p.stat()
        mt_utc = dt.datetime.fromtimestamp(st_p.st_mtime, tz=dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return {
            "role": role,
            "path_readonly": str(path_p),
            "sha256": sha256_file(path_p),
            "size_bytes": int(st_p.st_size),
            "mtime_utc": mt_utc,
            "archive_max_date": max_d,
        }

    sources_meta = [_src_meta(wiki_prices_parquet, "primary_quandl_wiki", wiki_max_d)]
    if boris_stooq_parquet is not None and boris_max_d is not None:
        sources_meta.append(
            _src_meta(boris_stooq_parquet, "secondary_boris_stooq_2017", boris_max_d)
        )

    surv_stats: dict[str, Any] = {}
    if panel_last_close_adj is not None:
        c_end = np.asarray(panel_last_close_adj, dtype=np.float64)
        alive_end = active0 & np.isfinite(c_end) & (c_end > 0.0)
        delisted_end = active0 & ~alive_end
        miss_del = sorted(
            col_to_tk[int(ci)] for ci in np.flatnonzero(delisted_end & ~last_matched_mask)
        )
        surv_stats = {
            "total_alive_2023": int(np.sum(alive_end)),
            "matched_alive_2023": int(np.sum(alive_end & last_matched_mask)),
            "total_delisted_2000_2023": int(np.sum(delisted_end)),
            "matched_delisted_2000_2023": int(np.sum(delisted_end & last_matched_mask)),
            "missing_delisted_2000_2023": miss_del,
        }

    top5_dv: list[dict[str, Any]] = []
    agg_dv_last = 0.0
    max_share_last = 0.0
    pcln_dv: float | None = None
    bkng_in_warm = False
    if tw > 0:
        dv_last = dvw[-1].astype(np.float64)
        ok_dv = np.isfinite(dv_last) & (dv_last > 0.0)
        agg_dv_last = float(np.sum(dv_last[ok_dv])) if bool(np.any(ok_dv)) else 0.0
        if agg_dv_last > 0.0:
            top_idx = np.argsort(-np.where(ok_dv, dv_last, -1.0))[:5]
            for ci_t in top_idx:
                ci_i = int(ci_t)
                if not ok_dv[ci_i]:
                    continue
                sh = float(dv_last[ci_i]) / agg_dv_last
                top5_dv.append(
                    {
                        "symbol": col_to_tk.get(ci_i, f"col_{ci_i}"),
                        "source": seen_last_src.get(ci_i, "unknown"),
                        "dvol_usd": round(float(dv_last[ci_i]), 2),
                        "share_pct": round(100.0 * sh, 4),
                    }
                )
            if top5_dv:
                max_share_last = round(top5_dv[0]["share_pct"] / 100.0, 6)
        ci_pcln = tk_to_col.get("PCLN")
        if ci_pcln is not None and math.isfinite(float(dv_last[ci_pcln])):
            pcln_dv = round(float(dv_last[ci_pcln]), 2)
        ci_bkng = tk_to_col.get("BKNG")
        if ci_bkng is not None:
            bkng_in_warm = bool(np.any(np.isfinite(cw[:, ci_bkng])))

    vol_masked_details.sort(key=lambda d: d["symbol"])
    rename_skipped_sorted = sorted(set(rename_skipped))
    prov: dict[str, Any] = {
        "survivorship_audited": True,
        "strictly_pre_2024_archives": True,
        "source_priority": [s["role"] for s in sources_meta],
        "sources": sources_meta,
        "n_warmup_sessions": tw,
        "date_span": [dates_w[0], dates_w[-1]] if tw else [None, None],
        "strictly_pre_2000": bool(tw == 0 or dates_w[-1] < "2000-01-01"),
        "matched_rows": matched_rows,
        "day0_active_panel_tickers": int(np.sum(active0)),
        "last_1999_session_matched_tickers": last_active,
        "matched_last_1999_by_source": matched_by_src,
        **surv_stats,
        "volume_masked_mismatch_tickers": [d["symbol"] for d in vol_masked_details],
        "volume_masked_mismatch_details": vol_masked_details,
        "skipped_rename_collision_tickers": rename_skipped_sorted,
        "last_1999_agg_dvol_usd": round(agg_dv_last, 2),
        "max_single_ticker_dvol_share_1999": max_share_last,
        "top5_dvol_last_1999_session": top5_dv,
        "pcln_last_1999_dvol_usd": pcln_dv,
        "bkng_in_warmup": bkng_in_warm,
        "price_scale_note": (
            "Strictly pre-2024 survivorship-free archives "
            "(zero post-2023 Yahoo harvest files read). "
            "Added slice (ci >= base_tickers) uses exact 1.0x Quandl WIKI adj OHLC, raw share "
            "volume, and split-invariant raw close*volume matching panels/US verbatim "
            "(incl. BRK-A Quandl WIKI feed unit parity with panels/US 2000-01-03). "
            "Base slice (ci < base_tickers) reconciles 2018-03-27..2023-12-29 Mode-A corporate "
            "actions via day-0 panel open_adj and split-invariant vol_raw ratio (masking volume "
            "to NaN on feed-unit anomalies and skipping corporate rename collisions). "
            "All warmup rows strictly < 2000-01-01 are discarded before emitting Mode A rows."
        ),
    }
    return dates_w, ep_w, ow, hw, lw, cw, vw, dvw, trw, prov


def _load_cn_y2k_warmup_arrays(
    baostock_daily_k_dir: Path,
    tk_to_col: Mapping[str, int],
    n_assets: int,
    *,
    max_sessions: int = Y2K_WARMUP_MAX_SESSIONS,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Load strictly pre-2000 (``< 2000-01-01``) CN Baostock daily bars for Y2K continuity.

    Adjusts pre-2000 corporate actions strictly inside ``<= 1999-12-30`` using Baostock's
    ``preclose[s] / close[s_prev]`` anchored to ``1.0`` on each ticker's last 1999 bar
    (exact unadjusted RMB scale matching ``panels/CN`` day-0 ``close_adj == price_raw``).
    """
    files = sorted(
        p
        for yr in ("1997", "1998", "1999")
        if (baostock_daily_k_dir / yr).is_dir()
        for p in (baostock_daily_k_dir / yr).glob("*.csv.gz")
    )
    if not files:
        raise FileNotFoundError(f"Missing read-only CN Baostock warmup dir: {baostock_daily_k_dir}")
    files = files[-max_sessions:]
    dates_w = [p.name[:10] for p in files]
    if any(d >= "2000-01-01" for d in dates_w):
        raise RuntimeError(f"CN Y2K warmup file violates < 2000-01-01 bound: {dates_w[-1]}")
    tw = len(dates_w)
    ow = np.full((tw, n_assets), np.nan, dtype=np.float64)
    hw = np.full((tw, n_assets), np.nan, dtype=np.float64)
    lw = np.full((tw, n_assets), np.nan, dtype=np.float64)
    cw = np.full((tw, n_assets), np.nan, dtype=np.float64)
    pcw = np.full((tw, n_assets), np.nan, dtype=np.float64)
    vw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    dvw = np.full((tw, n_assets), np.nan, dtype=np.float32)
    trw = np.zeros((tw, n_assets), dtype=bool)

    matched_rows = 0
    for ri, fp in enumerate(files):
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                code = row.get("code", "")
                if "." not in code:
                    continue
                pfx, num = code.split(".", 1)
                sfx = "SS" if pfx == "sh" else ("SZ" if pfx == "sz" else pfx.upper())
                ci = tk_to_col.get(f"{num}.{sfx}")
                if ci is None:
                    continue
                cs = row.get("close", "")
                if not cs:
                    continue
                cc = float(cs)
                oo = float(row["open"]) if row.get("open") else math.nan
                hh = float(row["high"]) if row.get("high") else math.nan
                ll = float(row["low"]) if row.get("low") else math.nan
                pcc = float(row["preclose"]) if row.get("preclose") else math.nan
                if not (
                    math.isfinite(oo)
                    and math.isfinite(hh)
                    and math.isfinite(ll)
                    and math.isfinite(cc)
                    and oo > 0.0
                    and ll > 0.0
                    and hh >= ll
                    and ll <= oo <= hh
                    and ll <= cc <= hh
                ):
                    continue
                ow[ri, ci] = oo
                hw[ri, ci] = hh
                lw[ri, ci] = ll
                cw[ri, ci] = cc
                if math.isfinite(pcc) and pcc > 0.0:
                    pcw[ri, ci] = pcc
                vv = float(row["volume"]) if row.get("volume") else math.nan
                am = float(row["amount"]) if row.get("amount") else math.nan
                if math.isfinite(vv) and vv >= 0.0:
                    vw[ri, ci] = np.float32(vv)
                    dvw[ri, ci] = np.float32(am if (math.isfinite(am) and am >= 0.0) else cc * vv)
                    trw[ri, ci] = (row.get("tradestatus", "1") == "1") and (vv > 0.0)
                matched_rows += 1

    # Strictly pre-2000 split/dividend normalization anchored at factor=1.0 on last 1999 bar
    # (zero 2000+ info ever inspected!).
    split_events = 0
    for ci in range(n_assets):
        act = np.flatnonzero(np.isfinite(cw[:, ci]))
        if act.size < 2:
            continue
        factor = 1.0
        for pos in range(act.size - 2, -1, -1):
            r_cur = int(act[pos])
            r_nxt = int(act[pos + 1])
            p_nxt = pcw[r_nxt, ci]
            c_cur = cw[r_cur, ci]
            if math.isfinite(p_nxt) and p_nxt > 0.0 and c_cur > 0.0:
                rat = p_nxt / c_cur
                if 0.05 <= rat <= 2.0 and abs(rat - 1.0) > 1e-4:
                    factor *= rat
                    split_events += 1
            if factor != 1.0:
                ow[r_cur, ci] *= factor
                hw[r_cur, ci] *= factor
                lw[r_cur, ci] *= factor
                cw[r_cur, ci] *= factor

    ep_w = np.asarray([iso_date_to_epoch_day(d) for d in dates_w], dtype=np.int32)
    last_active = int(np.sum(np.isfinite(cw[-1]) & (cw[-1] > 0.0))) if tw > 0 else 0
    prov = {
        "source_dir_readonly": str(baostock_daily_k_dir),
        "n_daily_csv_gz_files": len(files),
        "n_warmup_sessions": tw,
        "date_span": [dates_w[0], dates_w[-1]] if tw else [None, None],
        "strictly_pre_2000": bool(tw == 0 or dates_w[-1] < "2000-01-01"),
        "matched_rows": matched_rows,
        "pre_2000_split_dividend_adjustments": split_events,
        "last_1999_session_matched_tickers": last_active,
        "price_scale_note": (
            "Raw Baostock adjustflag=3 RMB shares/amount backward-adjusted strictly inside "
            "<= 1999-12-30 via preclose[s+1]/close[s] anchored to 1.0 on last 1999 bar "
            "(matching panels/CN day-0 close_adj == price_raw == 1.0)."
        ),
    }
    return (
        dates_w,
        ep_w,
        ow.astype(np.float32),
        hw.astype(np.float32),
        lw.astype(np.float32),
        cw.astype(np.float32),
        vw,
        dvw,
        trw,
        prov,
    )


def _build_chained_equity_arrays(
    panel_dir: Path,
    holdout_1d_parquet: Path,
    *,
    use_quality_quarantine: bool,
) -> tuple[
    list[str],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    dict[str, Any],
]:
    """Load purified Mode A panel + causally forward-chained Mode B 2024 holdout 1d bars."""
    tks = json.loads(
        (panel_dir / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    tk_to_col = {str(t): i for i, t in enumerate(tks)}
    se_a = np.load(panel_dir / "session_epochs.npy").astype(np.int32)
    t_a = int(se_a.shape[0])
    n_a = len(tks)

    o_a = np.load(panel_dir / "open_adj.npy", mmap_mode="r")
    h_a = np.load(panel_dir / "high_adj.npy", mmap_mode="r")
    l_a = np.load(panel_dir / "low_adj.npy", mmap_mode="r")
    c_a = np.load(panel_dir / "close_adj.npy", mmap_mode="r")
    pr_a_last = np.asarray(
        np.load(panel_dir / "price_raw.npy", mmap_mode="r")[-1], dtype=np.float64
    )
    ca_a_last = np.asarray(c_a[-1], dtype=np.float64)
    v_a = np.load(panel_dir / "vol_raw.npy", mmap_mode="r")
    dv_a = np.load(panel_dir / "dollar_vol_raw.npy", mmap_mode="r")
    tr_a = np.load(panel_dir / "traded_mask.npy", mmap_mode="r")

    h_df = pq.read_table(
        holdout_1d_parquet,
        columns=[
            "ticker",
            "session_date",
            "raw_rth_open",
            "raw_rth_high",
            "raw_rth_low",
            "raw_rth_close",
            "raw_rth_volume",
            "adj_factor",
        ],
    ).to_pandas()
    dates_b = sorted(h_df["session_date"].astype(str).unique().tolist())
    t_b = len(dates_b)
    db_to_row = {d: i for i, d in enumerate(dates_b)}
    se_b = np.asarray([iso_date_to_epoch_day(d) for d in dates_b], dtype=np.int32)

    o_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    h_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    l_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    c_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    v_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    dv_b = np.full((t_b, n_a), np.nan, dtype=np.float32)
    tr_b = np.zeros((t_b, n_a), dtype=bool)

    seam_ratios: list[float] = []
    matched_tks = 0
    for tk, grp in h_df.sort_values(["ticker", "session_date"], kind="mergesort").groupby("ticker"):
        ci = tk_to_col.get(str(tk))
        if ci is None:
            continue
        matched_tks += 1
        ridx = np.asarray([db_to_row[str(d)] for d in grp["session_date"]], dtype=np.int64)
        ro = grp["raw_rth_open"].to_numpy(dtype=np.float64)
        rh = grp["raw_rth_high"].to_numpy(dtype=np.float64)
        rl = grp["raw_rth_low"].to_numpy(dtype=np.float64)
        rc = grp["raw_rth_close"].to_numpy(dtype=np.float64)
        rv = grp["raw_rth_volume"].to_numpy(dtype=np.float64)
        af = grp["adj_factor"].to_numpy(dtype=np.float64)
        p_ca, p_cr = float(ca_a_last[ci]), float(pr_a_last[ci])
        if (
            math.isfinite(p_ca)
            and math.isfinite(p_cr)
            and p_ca > 0.0
            and p_cr > 0.0
            and af[0] > 0.0
        ):
            co, ch, cl, cc = forward_chain_holdout_ohlc_causal(ro, rh, rl, rc, af, p_ca, p_cr)
            seam_ratios.append(float(cc[0] / p_ca))
        else:
            co, ch, cl, cc = ro, rh, rl, rc
        o_b[ridx, ci] = co.astype(np.float32)
        h_b[ridx, ci] = ch.astype(np.float32)
        l_b[ridx, ci] = cl.astype(np.float32)
        c_b[ridx, ci] = cc.astype(np.float32)
        v_b[ridx, ci] = rv.astype(np.float32)
        dv_b[ridx, ci] = (rc * rv).astype(np.float32)
        tr_b[ridx, ci] = np.isfinite(rv) & (rv > 0.0) & np.isfinite(cc) & (cc > 0.0)

    # Lightweight row-indexing adapter avoids copying 1.4 GiB of float32 panel arrays in RAM!
    class _VStack2D:
        def __init__(self, top: np.ndarray, bot: np.ndarray) -> None:
            self.top = top
            self.bot = bot
            self.t_top = top.shape[0]
            self.shape = (top.shape[0] + bot.shape[0], top.shape[1])

        def __getitem__(self, row: int) -> np.ndarray:
            return self.top[row] if row < self.t_top else self.bot[row - self.t_top]

    q_wrap: Any = None
    if use_quality_quarantine and (panel_dir / "quality_flags_u16.npy").is_file():
        qf_a = np.load(panel_dir / "quality_flags_u16.npy", mmap_mode="r")
        unphys_bit = np.uint16(int(OHLCVRepairFlag.FLAG_UNPHYSICAL_QUOTE_QUARANTINED))

        class _QWrap:
            def __init__(self, qf: np.ndarray, t_top: int, n_cols: int) -> None:
                self.qf = qf
                self.t_top = t_top
                self.zeros = np.zeros(n_cols, dtype=bool)

            def __getitem__(self, row: int) -> np.ndarray:
                if row < self.t_top:
                    # Only gate close-level unphysical cliffs (clamped stub opens are clean).
                    r = self.qf[row]
                    open_clamped = np.uint16(int(OHLCVRepairFlag.FLAG_CORRUPT_OPEN_CLAMP))
                    bad_tick = np.uint16(int(OHLCVRepairFlag.FLAG_BAD_TICK_LOW_VOL))
                    return (
                        ((r & unphys_bit) != 0) & ((r & bad_tick) != 0) & ((r & open_clamped) == 0)
                    )
                return self.zeros

        q_wrap = _QWrap(qf_a, t_a, n_a)

    dates_all = [epoch_day_to_iso(int(d)) for d in se_a] + dates_b
    epochs_all = np.concatenate([se_a, se_b])
    sr_arr = np.asarray(seam_ratios, dtype=np.float64)
    seam_info = {
        "mode_a_sessions": t_a,
        "mode_b_sessions": t_b,
        "mode_a_universe": n_a,
        "mode_b_matched_tickers": matched_tks,
        "chained_seam_ratio_p50": round(float(np.median(sr_arr)), 5) if sr_arr.size else None,
        "chained_seam_ratio_min": round(float(np.min(sr_arr)), 5) if sr_arr.size else None,
        "chained_seam_ratio_max": round(float(np.max(sr_arr)), 5) if sr_arr.size else None,
    }
    return (
        dates_all,
        epochs_all,
        _VStack2D(o_a, o_b),  # type: ignore[return-value]
        _VStack2D(h_a, h_b),  # type: ignore[return-value]
        _VStack2D(l_a, l_b),  # type: ignore[return-value]
        _VStack2D(c_a, c_b),  # type: ignore[return-value]
        _VStack2D(v_a, v_b),  # type: ignore[return-value]
        _VStack2D(dv_a, dv_b),  # type: ignore[return-value]
        _VStack2D(tr_a, tr_b),  # type: ignore[return-value]
        q_wrap,
        seam_info,
    )


def _assemble_fm8_tables(
    *,
    market: str,
    market_id: MarketId,
    instrument_type: InstrumentType,
    ann_days: int,
    dates: list[str],
    epochs: np.ndarray,
    avail_ts_ns: np.ndarray,
    era_regimes: list[str],
    meta_arrays: Mapping[str, np.ndarray],
    feature_arrays: Mapping[str, np.ndarray],
    feature_cols: Sequence[str],
    preserve_mode_b_only: frozenset[str] = frozenset(),
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    fm8_pid = int(encode_fm8_partition_id(market_id, instrument_type))
    is_a = avail_ts_ns < SEAL_CUTOFF_TS_NS
    is_b = avail_ts_ns >= SEAL_CUTOFF_TS_NS

    def _mk(mask: np.ndarray) -> pa.Table:
        idx = np.flatnonzero(mask)
        k = int(idx.size)
        cols: dict[str, pa.Array] = {
            "market": pa.array([market] * k, type=pa.large_string()),
            "market_id": pa.array([int(market_id)] * k, type=pa.int16()),
            "instrument_type": pa.array([instrument_type.name] * k, type=pa.large_string()),
            "fm8_partition_id": pa.array([fm8_pid] * k, type=pa.int16()),
            "era_regime": pa.array([era_regimes[i] for i in idx], type=pa.large_string()),
            "session_date": pa.array([dates[i] for i in idx], type=pa.large_string()),
            "avail_date": pa.array([dates[i] for i in idx], type=pa.large_string()),
            "session_epoch_day": pa.array(epochs[idx].astype(np.int32), type=pa.int32()),
            "avail_ts_ns": pa.array(avail_ts_ns[idx].astype(np.int64), type=pa.int64()),
            "annualization_days": pa.array([int(ann_days)] * k, type=pa.int16()),
            "n_active_assets": pa.array(
                meta_arrays["n_active_assets"][idx].astype(np.int32), type=pa.int32()
            ),
            "n_valid_ret_assets": pa.array(
                meta_arrays["n_valid_ret_assets"][idx].astype(np.int32), type=pa.int32()
            ),
            "ret_presence_i8": pa.array(
                meta_arrays["ret_presence_i8"][idx].astype(np.int8), type=pa.int8()
            ),
            "ohlc_presence_i8": pa.array(
                meta_arrays["ohlc_presence_i8"][idx].astype(np.int8), type=pa.int8()
            ),
            "volume_presence_i8": pa.array(
                meta_arrays["volume_presence_i8"][idx].astype(np.int8), type=pa.int8()
            ),
            "factor_presence_i8": pa.array(
                meta_arrays["factor_presence_i8"][idx].astype(np.int8), type=pa.int8()
            ),
        }
        for fc in feature_cols:
            cols[fc] = pa.array(feature_arrays[fc][idx].astype(np.float64), type=pa.float64())
        return pa.table(cols)

    raw_a = _mk(is_a)
    raw_b = _mk(is_b)
    gmap = _feature_presence_map_for_breadth(feature_cols)
    raw_a, exact_pmap = _attach_per_feature_era_tags(raw_a, feature_cols, gmap)
    raw_b, _ = _attach_per_feature_era_tags(raw_b, feature_cols, gmap)
    return run_mode_a_anti_noise_gate(
        raw_a,
        raw_b,
        feature_cols=feature_cols,
        presence_map=exact_pmap,
        group_presence_map=gmap,
        table_name=f"fm8_market_breadth_physics_encyclopedia_{market}",
        preserve_mode_b_only=preserve_mode_b_only,
        require_zero_active_nonfinite=True,
    )


def build_fm8_breadth_physics_us(
    sealed_root: Path,
    century_us_dir: Path,
    holdout_us_1d: Path,
    fred_b_dir: Path,
    *,
    base_dir: Path = DEFAULT_BASE_DIR,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Build FM-8 isolated US breadth/physics encyclopedia (``1926-07-01 -> 2024-12-31``)."""
    us_panel_dir = sealed_root / "dataset_v14_complete/panels/US"
    dates_m, ep_m, om, hm, lm, cm, vm, dvm, trm, qm, seam = _build_chained_equity_arrays(
        us_panel_dir,
        holdout_us_1d,
        use_quality_quarantine=True,
    )
    av_m = np.asarray([session_close_avail_ts_ns("US", d) for d in dates_m], dtype=np.int64)

    # Strictly causal pre-2000 Y2K warmup prefix (520 sessions < 2000-01-01) from frozen
    # pre-2024 survivorship-free archives (Quandl WIKI 2018-03-27 + Stooq 2017-11-10; ZERO Mode B!)
    us_tks = json.loads(
        (us_panel_dir / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    us_meta = json.loads(
        (us_panel_dir / "meta.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    us_base_cut = int(us_meta["base_tickers"])
    us_tk_map = {str(t): i for i, t in enumerate(us_tks)}
    us_derived_dir = base_dir / "external_v13/us_delisted/derived"
    wiki_pq = us_derived_dir / "wiki_prices.parquet"
    boris_pq = us_derived_dir / "boris_stooq_2017.parquet"
    us_mode_a_last_idx = int(seam["mode_a_sessions"]) - 1
    dates_w, _ep_w, ow, hw, lw, cw, vw, dvw, trw, y2k_prov = _load_us_y2k_warmup_arrays(
        wiki_pq,
        boris_pq,
        us_tk_map,
        len(us_tks),
        panel_day0_open_adj=np.asarray(om[0], dtype=np.float64),
        panel_day0_close_adj=np.asarray(cm[0], dtype=np.float64),
        panel_day0_vol_raw=np.asarray(vm[0], dtype=np.float64),
        base_tickers_cutoff=us_base_cut,
        panel_last_close_adj=np.asarray(cm[us_mode_a_last_idx], dtype=np.float64),
        day0_date=dates_m[0],
    )
    n_warm = len(dates_w)
    dates_full = dates_w + dates_m

    # Uniform T-1 VIX close across BOTH Mode A & Mode B via 09:30 ET XNYS open clock!
    # (Consistent with CBOE's 16:15 ET VIX close occurring after NYSE's 16:00 ET close.)
    vix_av, vix_v = _concat_series(
        _load_ts_series_parquet(
            sealed_root / "v15_clean_data_layer/modeA_pre2024/macro_cboe/VIX.parquet",
            val_col="close",
        ),
        _load_ts_series_parquet(fred_b_dir / "VIXCLS_modeB.parquet"),
    )
    vix_open_grid_full = np.asarray(
        [us_session_open_avail_ts_ns(d) for d in dates_full], dtype=np.int64
    )
    vix_al_full, _, _ = causal_asof_align(vix_open_grid_full, vix_av, vix_v)

    # Pre-build century rows first so we pass exact trailing 1999-12-31 breadth EMA seeds!
    qm_full: Any = None
    if qm is not None:

        class _QWarmWrap:
            def __init__(self, inner: Any, nw: int, ncols: int) -> None:
                self.inner = inner
                self.nw = nw
                self.zeros = np.zeros(ncols, dtype=bool)

            def __getitem__(self, row: int) -> np.ndarray:
                return self.zeros if row < self.nw else self.inner[row - self.nw]

        qm_full = _QWarmWrap(qm, n_warm, len(us_tks))

    # Compute century rows using full feature list order (seeded after reading template names)
    cent_probe = _build_us_century_rows(sealed_root, century_us_dir, ())
    ema_seed_us = cent_probe["_ema_seed"]

    mod = compute_panel_breadth_physics_core(
        session_dates=dates_full,
        open_m=_VStackMulti2D([ow, om]),  # type: ignore[arg-type]
        high_m=_VStackMulti2D([hw, hm]),  # type: ignore[arg-type]
        low_m=_VStackMulti2D([lw, lm]),  # type: ignore[arg-type]
        close_m=_VStackMulti2D([cw, cm]),  # type: ignore[arg-type]
        vol_m=_VStackMulti2D([vw, vm]),  # type: ignore[arg-type]
        dvol_m=_VStackMulti2D([dvw, dvm]),  # type: ignore[arg-type]
        traded_m=_VStackMulti2D([trw, trm]),  # type: ignore[arg-type]
        quarantine_m=qm_full,
        ann_days=252,
        vix_aligned=vix_al_full,
        market="US",
        warmup_sessions=n_warm,
        ema_seed=ema_seed_us,
    )
    meta_keys = {
        "n_active_assets",
        "n_valid_ret_assets",
        "ohlc_presence_i8",
        "volume_presence_i8",
        "factor_presence_i8",
    }
    feat_cols = [k for k in mod if k not in meta_keys]
    n_c = len(cent_probe["session_date"])
    cent = cent_probe
    for fc in feat_cols:
        if fc not in cent:
            cent[fc] = np.full(n_c, np.nan, dtype=np.float64)
    # Populate US-only VIX Variance Risk Premium across 1990..1999 using identical 09:30 ET clock!
    vix_open_c = np.asarray(
        [us_session_open_avail_ts_ns(d) for d in cent["session_date"]], dtype=np.int64
    )
    vix_al_c, _, _ = causal_asof_align(vix_open_c, vix_av, vix_v)
    cent_mkt_sd21 = causal_rolling_std(cent["cs_ret_mean"], 21, min_obs=10)
    cent["vix_vrp_daily"] = np.where(
        np.isfinite(vix_al_c) & (vix_al_c > 0.0) & np.isfinite(cent_mkt_sd21),
        ((vix_al_c / 100.0) ** 2) / 252.0 - (cent_mkt_sd21 * cent_mkt_sd21),
        np.nan,
    )

    # Record day-0 (2000-01-03) continuity diagnostics
    c_last_w = cw[-1].astype(np.float64)
    c_day0_m = np.asarray(cm[0], dtype=np.float64)
    ok_sr = np.isfinite(c_last_w) & (c_last_w > 0.0) & np.isfinite(c_day0_m) & (c_day0_m > 0.0)
    sr_y2k = c_day0_m[ok_sr] / c_last_w[ok_sr]
    y2k_prov["day0_date"] = dates_m[0]
    y2k_prov["day0_n_valid_ret_assets"] = int(mod["n_valid_ret_assets"][0])
    y2k_prov["day0_finite_feature_count"] = sum(
        1 for fc in feat_cols if math.isfinite(float(mod[fc][0]))
    )
    y2k_prov["day0_total_features"] = len(feat_cols)
    y2k_prov["day0_seam_ratio_min"] = round(float(np.min(sr_y2k)), 5) if sr_y2k.size else None
    y2k_prov["day0_seam_ratio_p50"] = round(float(np.median(sr_y2k)), 5) if sr_y2k.size else None
    y2k_prov["day0_seam_ratio_max"] = round(float(np.max(sr_y2k)), 5) if sr_y2k.size else None

    dates_all = list(cent["session_date"]) + dates_m
    ep_all = np.concatenate([cent["session_epoch_day"], ep_m])
    av_all = np.concatenate([cent["avail_ts_ns"], av_m])
    eras_all = list(cent["era_regime"]) + [
        "MODERN_2000_2023" if d < "2024-01-01" else "HOLDOUT_2024_PARTIAL_20TK" for d in dates_m
    ]
    mod_ret_p = np.where(
        np.isfinite(mod["cs_ret_mean"]), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
    ).astype(np.int8)
    meta_all = {
        "n_active_assets": np.concatenate([cent["n_active_assets"], mod["n_active_assets"]]),
        "n_valid_ret_assets": np.concatenate(
            [cent["n_valid_ret_assets"], mod["n_valid_ret_assets"]]
        ),
        "ret_presence_i8": np.concatenate([cent["ret_presence_i8"], mod_ret_p]),
        "ohlc_presence_i8": np.concatenate([cent["ohlc_presence_i8"], mod["ohlc_presence_i8"]]),
        "volume_presence_i8": np.concatenate(
            [cent["volume_presence_i8"], mod["volume_presence_i8"]]
        ),
        "factor_presence_i8": np.concatenate(
            [cent["factor_presence_i8"], mod["factor_presence_i8"]]
        ),
    }
    feat_all = {fc: np.concatenate([cent[fc], mod[fc]]) for fc in feat_cols}
    ta, tb, gate = _assemble_fm8_tables(
        market="US",
        market_id=MarketId.US_EQ,
        instrument_type=InstrumentType.SINGLE_STOCK_US,
        ann_days=252,
        dates=dates_all,
        epochs=ep_all,
        avail_ts_ns=av_all,
        era_regimes=eras_all,
        meta_arrays=meta_all,
        feature_arrays=feat_all,
        feature_cols=feat_cols,
    )
    gate["seam_forward_chain_2023_to_2024"] = seam
    gate["y2k_causal_warmup_provenance"] = y2k_prov
    gate["vix_vrp_clock_rule"] = "UNIFORM_T_MINUS_1_CLOSE_AT_0930_ET_OPEN"
    gate["century_sessions"] = len(cent["session_date"])
    return ta, tb, gate


def build_fm8_breadth_physics_cn(
    sealed_root: Path,
    holdout_cn_1d: Path,
    *,
    base_dir: Path = DEFAULT_BASE_DIR,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Build FM-8 isolated CN breadth/physics encyclopedia (``1990-12-19 -> 2024-12-31``)."""
    cn_panel_dir = sealed_root / "dataset_v14_complete/panels/CN"
    dates_m, ep_m, om, hm, lm, cm, vm, dvm, trm, qm, seam = _build_chained_equity_arrays(
        cn_panel_dir,
        holdout_cn_1d,
        use_quality_quarantine=False,
    )
    av_m = np.asarray([session_close_avail_ts_ns("CN", d) for d in dates_m], dtype=np.int64)

    # Strictly causal pre-2000 Y2K warmup prefix (520 Baostock sessions < 2000-01-01)
    cn_tks = json.loads(
        (cn_panel_dir / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    cn_tk_map = {str(t): i for i, t in enumerate(cn_tks)}
    bs_dir = base_dir / "external_v13/baostock/raw/daily_k"
    dates_w, _ep_w, ow, hw, lw, cw, vw, dvw, trw, y2k_prov = _load_cn_y2k_warmup_arrays(
        bs_dir, cn_tk_map, len(cn_tks)
    )
    n_warm = len(dates_w)
    dates_full = dates_w + dates_m

    cent_probe = _build_cn_century_rows(sealed_root, ())
    ema_seed_cn = cent_probe["_ema_seed"]

    mod = compute_panel_breadth_physics_core(
        session_dates=dates_full,
        open_m=_VStackMulti2D([ow, om]),  # type: ignore[arg-type]
        high_m=_VStackMulti2D([hw, hm]),  # type: ignore[arg-type]
        low_m=_VStackMulti2D([lw, lm]),  # type: ignore[arg-type]
        close_m=_VStackMulti2D([cw, cm]),  # type: ignore[arg-type]
        vol_m=_VStackMulti2D([vw, vm]),  # type: ignore[arg-type]
        dvol_m=_VStackMulti2D([dvw, dvm]),  # type: ignore[arg-type]
        traded_m=_VStackMulti2D([trw, trm]),  # type: ignore[arg-type]
        quarantine_m=qm,
        ann_days=252,
        vix_aligned=None,  # STRICT FM-8: ZERO US VIX inside CN partition!
        market="CN",
        warmup_sessions=n_warm,
        ema_seed=ema_seed_cn,
    )
    meta_keys = {
        "n_active_assets",
        "n_valid_ret_assets",
        "ohlc_presence_i8",
        "volume_presence_i8",
        "factor_presence_i8",
    }
    feat_cols = [k for k in mod if k not in meta_keys]
    n_c = len(cent_probe["session_date"])
    cent = cent_probe
    for fc in feat_cols:
        if fc not in cent:
            cent[fc] = np.full(n_c, np.nan, dtype=np.float64)

    c_last_w = cw[-1].astype(np.float64)
    c_day0_m = np.asarray(cm[0], dtype=np.float64)
    ok_sr = np.isfinite(c_last_w) & (c_last_w > 0.0) & np.isfinite(c_day0_m) & (c_day0_m > 0.0)
    sr_y2k = c_day0_m[ok_sr] / c_last_w[ok_sr]
    y2k_prov["day0_date"] = dates_m[0]
    y2k_prov["day0_n_valid_ret_assets"] = int(mod["n_valid_ret_assets"][0])
    y2k_prov["day0_finite_feature_count"] = sum(
        1 for fc in feat_cols if math.isfinite(float(mod[fc][0]))
    )
    y2k_prov["day0_total_features"] = len(feat_cols)
    y2k_prov["day0_seam_ratio_min"] = round(float(np.min(sr_y2k)), 5) if sr_y2k.size else None
    y2k_prov["day0_seam_ratio_p50"] = round(float(np.median(sr_y2k)), 5) if sr_y2k.size else None
    y2k_prov["day0_seam_ratio_max"] = round(float(np.max(sr_y2k)), 5) if sr_y2k.size else None

    dates_all = list(cent["session_date"]) + dates_m
    ep_all = np.concatenate([cent["session_epoch_day"], ep_m])
    av_all = np.concatenate([cent["avail_ts_ns"], av_m])
    eras_all = list(cent["era_regime"]) + [
        "MODERN_2000_2023" if d < "2024-01-01" else "HOLDOUT_2024_810TK" for d in dates_m
    ]
    mod_ret_p = np.where(
        np.isfinite(mod["cs_ret_mean"]), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
    ).astype(np.int8)
    meta_all = {
        "n_active_assets": np.concatenate([cent["n_active_assets"], mod["n_active_assets"]]),
        "n_valid_ret_assets": np.concatenate(
            [cent["n_valid_ret_assets"], mod["n_valid_ret_assets"]]
        ),
        "ret_presence_i8": np.concatenate([cent["ret_presence_i8"], mod_ret_p]),
        "ohlc_presence_i8": np.concatenate([cent["ohlc_presence_i8"], mod["ohlc_presence_i8"]]),
        "volume_presence_i8": np.concatenate(
            [cent["volume_presence_i8"], mod["volume_presence_i8"]]
        ),
        "factor_presence_i8": np.concatenate(
            [cent["factor_presence_i8"], mod["factor_presence_i8"]]
        ),
    }
    feat_all = {fc: np.concatenate([cent[fc], mod[fc]]) for fc in feat_cols}
    ta, tb, gate = _assemble_fm8_tables(
        market="CN",
        market_id=MarketId.CN_A,
        instrument_type=InstrumentType.SINGLE_STOCK_CN,
        ann_days=252,
        dates=dates_all,
        epochs=ep_all,
        avail_ts_ns=av_all,
        era_regimes=eras_all,
        meta_arrays=meta_all,
        feature_arrays=feat_all,
        feature_cols=feat_cols,
    )
    gate["seam_forward_chain_2023_to_2024"] = seam
    gate["y2k_causal_warmup_provenance"] = y2k_prov
    gate["century_sessions"] = len(cent["session_date"])
    return ta, tb, gate


def build_fm8_breadth_physics_crypto(
    sealed_root: Path,
    holdout_crypto_1d: Path,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Build FM-8 isolated CRYPTO breadth/physics encyclopedia (``2014-09-17 -> 2024-12-31``)."""
    sc_dir = sealed_root / "dataset_v14_complete/store/CRYPTO/modern"
    man = json.loads(
        (sc_dir / "manifest.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    tks_a = [str(x) for x in man["meta"]["splits_meta"]["tickers"]]
    h_df = pq.read_table(
        holdout_crypto_1d,
        columns=[
            "symbol",
            "session_date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
        ],
    ).to_pandas()
    extra_syms = sorted(set(h_df["symbol"].astype(str)) - set(tks_a))
    all_syms = tks_a + extra_syms
    sym_to_col = {s: i for i, s in enumerate(all_syms)}
    n_sym = len(all_syms)

    # Build Mode A dense panel (3,393 x 432 -> only 11.7 MiB in float64!)
    sessions = man["sessions"]
    t_a = len(sessions)
    ep_a = np.asarray([int(s[3]) for s in sessions], dtype=np.int32)
    dates_b = sorted(h_df["session_date"].astype(str).unique().tolist())
    ep_b = np.asarray([iso_date_to_epoch_day(d) for d in dates_b], dtype=np.int32)
    t_b = len(dates_b)
    t_tot = t_a + t_b

    o_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)
    h_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)
    l_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)
    c_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)
    v_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)
    dv_m = np.full((t_tot, n_sym), np.nan, dtype=np.float64)

    chunk_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for ti, (ci, s0, s1, _sday) in enumerate(sessions):
        ci_i = int(ci)
        if ci_i not in chunk_cache:
            cd = sc_dir / man["chunks"][ci_i]["dir"]
            chunk_cache[ci_i] = (
                np.load(cd / "asset_ids.npy").ravel(),
                np.load(cd / "price_raw.npy").ravel().astype(np.float64),
                np.load(cd / "vol_raw.npy").ravel().astype(np.float64),
                np.load(cd / "dollar_vol_raw.npy").ravel().astype(np.float64),
            )
        aids, prs, vrs, dvs = chunk_cache[ci_i]
        a_seg = aids[int(s0) : int(s1)]
        c_m[ti, a_seg] = prs[int(s0) : int(s1)]
        v_m[ti, a_seg] = vrs[int(s0) : int(s1)]
        dv_m[ti, a_seg] = dvs[int(s0) : int(s1)]
    chunk_cache.clear()

    db_to_row = {d: t_a + i for i, d in enumerate(dates_b)}
    for sym, grp in h_df.groupby("symbol"):
        ci = sym_to_col[str(sym)]
        ridx = np.asarray([db_to_row[str(d)] for d in grp["session_date"]], dtype=np.int64)
        o_m[ridx, ci] = grp["open"].to_numpy(dtype=np.float64)
        h_m[ridx, ci] = grp["high"].to_numpy(dtype=np.float64)
        l_m[ridx, ci] = grp["low"].to_numpy(dtype=np.float64)
        c_m[ridx, ci] = grp["close"].to_numpy(dtype=np.float64)
        v_m[ridx, ci] = grp["volume"].to_numpy(dtype=np.float64)
        dv_m[ridx, ci] = grp["quote_volume"].to_numpy(dtype=np.float64)

    dates_all = [epoch_day_to_iso(int(d)) for d in ep_a] + dates_b
    ep_all = np.concatenate([ep_a, ep_b])
    av_all = np.asarray([session_close_avail_ts_ns("CRYPTO", d) for d in dates_all], dtype=np.int64)
    eras_all = ["CRYPTO_2014_2023"] * t_a + ["CRYPTO_HOLDOUT_2024"] * t_b

    res = compute_panel_breadth_physics_core(
        session_dates=dates_all,
        open_m=o_m,
        high_m=h_m,
        low_m=l_m,
        close_m=c_m,
        vol_m=v_m,
        dvol_m=dv_m,
        traded_m=np.isfinite(c_m) & (c_m > 0.0),
        quarantine_m=None,
        ann_days=365,
        vix_aligned=None,  # STRICT FM-8: ZERO US VIX inside CRYPTO!
        market="CRYPTO",
    )
    meta_keys = {
        "n_active_assets",
        "n_valid_ret_assets",
        "ohlc_presence_i8",
        "volume_presence_i8",
        "factor_presence_i8",
    }
    feat_cols = [k for k in res if k not in meta_keys]
    ret_p = np.where(np.isfinite(res["cs_ret_mean"]), PRESENCE_FRESH, PRESENCE_ERA_ABSENT).astype(
        np.int8
    )
    meta_all = {
        "n_active_assets": res["n_active_assets"],
        "n_valid_ret_assets": res["n_valid_ret_assets"],
        "ret_presence_i8": ret_p,
        "ohlc_presence_i8": res["ohlc_presence_i8"],
        "volume_presence_i8": res["volume_presence_i8"],
        "factor_presence_i8": res["factor_presence_i8"],
    }
    # Keep OHLC-only columns honestly ERA_ABSENT in Mode A store/CRYPTO & FRESH in Mode B 2024.
    ohlc_mode_b_only = frozenset(
        c
        for c in feat_cols
        if any(
            k in c
            for k in (
                "vol_pk",
                "vol_gk",
                "vol_rs",
                "vol_yz",
                "cs_spread_hl",
                "ar_spread_hl",
                "overnight_var",
                "clv_",
                "wick_",
                "bvc_",
                "fac_overnight_vs_intraday",
            )
        )
    )
    ta, tb, gate = _assemble_fm8_tables(
        market="CRYPTO",
        market_id=MarketId.CRYPTO_24X7,
        instrument_type=InstrumentType.CRYPTO_SPOT,
        ann_days=365,
        dates=dates_all,
        epochs=ep_all,
        avail_ts_ns=av_all,
        era_regimes=eras_all,
        meta_arrays=meta_all,
        feature_arrays=res,
        feature_cols=feat_cols,
        preserve_mode_b_only=ohlc_mode_b_only,
    )
    gate["mode_a_symbols"] = len(tks_a)
    gate["mode_b_new_symbols"] = extra_syms
    return ta, tb, gate


# ---------------------------------------------------------------------------
# Part 2.3 — FINRA RegSHO Short-Flow Market Encyclopedia (2018 -> 2026)
# ---------------------------------------------------------------------------


def compute_finra_shortflow_daily_stats(
    short_vol: np.ndarray,
    exempt_vol: np.ndarray,
    total_vol: np.ndarray,
    prices: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute exact FP64 cross-sectional FINRA RegSHO short-flow statistics for one day."""
    sv = np.asarray(short_vol, dtype=np.float64)
    ev = np.asarray(exempt_vol, dtype=np.float64)
    tv = np.asarray(total_vol, dtype=np.float64)
    ok = (
        np.isfinite(sv) & np.isfinite(ev) & np.isfinite(tv) & (tv > 0.0) & (sv >= 0.0) & (ev >= 0.0)
    )
    if not bool(np.any(ok)):
        return {
            "n_tickers": 0.0,
            "sr_p10": math.nan,
            "sr_p25": math.nan,
            "sr_p50": math.nan,
            "sr_p75": math.nan,
            "sr_p90": math.nan,
            "sr_ew_mean": math.nan,
            "sr_vw_mean": math.nan,
            "sr_vw_minus_ew": math.nan,
            "sr_dvw_us_panel_mean": math.nan,
            "sr_std": math.nan,
            "sr_iqr": math.nan,
            "sr_skew": math.nan,
            "sr_p90_p10": math.nan,
            "pct_sr_gt_60": math.nan,
            "pct_sr_gt_70": math.nan,
            "pct_sr_gt_80": math.nan,
            "pct_sr_lt_20": math.nan,
            "exempt_ratio_vw": math.nan,
            "exempt_ratio_ew": math.nan,
            "pct_tickers_any_exempt": math.nan,
            "pct_tickers_exempt_gt_1pct": math.nan,
            "pct_tickers_exempt_gt_5pct": math.nan,
            "exempt_hhi": math.nan,
            "short_vol_hhi": math.nan,
            "total_vol_hhi": math.nan,
            "total_vol_sum": 0.0,
        }
    sv, ev, tv = sv[ok], ev[ok], tv[ok]
    sv_c = np.clip(sv, 0.0, tv)
    ev_c = np.clip(ev, 0.0, tv)
    sr = sv_c / tv
    er = ev_c / tv
    n = sr.size
    p10, p25, p50, p75, p90 = np.percentile(sr, [10.0, 25.0, 50.0, 75.0, 90.0])
    sum_sv = float(np.sum(sv_c))
    sum_ev = float(np.sum(ev_c))
    sum_tv = float(np.sum(tv))
    sr_ew = float(np.mean(sr))
    sr_vw = min(1.0, max(0.0, sum_sv / sum_tv)) if sum_tv > 0.0 else math.nan
    dx = sr - sr_ew
    sd = math.sqrt(float(np.dot(dx, dx)) / float(n - 1)) if n >= 2 else 0.0
    m2p = float(np.dot(dx, dx)) / float(n)
    sk = (float(np.mean(dx**3)) / (m2p**1.5)) if (n >= 3 and m2p > 1e-24) else math.nan

    dvw = math.nan
    if prices is not None:
        pr = np.asarray(prices, dtype=np.float64)[ok]
        ok_p = np.isfinite(pr) & (pr > 0.0)
        if bool(np.any(ok_p)):
            dtv = tv[ok_p] * pr[ok_p]
            dsv = sv_c[ok_p] * pr[ok_p]
            s_dtv = float(np.sum(dtv))
            if s_dtv > 0.0:
                dvw = min(1.0, max(0.0, float(np.sum(dsv)) / s_dtv))

    sv_hhi = float(np.sum((sv_c / sum_sv) ** 2)) if sum_sv > 0.0 else math.nan
    ev_hhi = float(np.sum((ev_c / sum_ev) ** 2)) if sum_ev > 0.0 else math.nan
    tv_hhi = float(np.sum((tv / sum_tv) ** 2)) if sum_tv > 0.0 else math.nan
    return {
        "n_tickers": float(n),
        "sr_p10": float(p10),
        "sr_p25": float(p25),
        "sr_p50": float(p50),
        "sr_p75": float(p75),
        "sr_p90": float(p90),
        "sr_ew_mean": sr_ew,
        "sr_vw_mean": sr_vw,
        "sr_vw_minus_ew": sr_vw - sr_ew,
        "sr_dvw_us_panel_mean": dvw,
        "sr_std": sd,
        "sr_iqr": float(p75 - p25),
        "sr_skew": sk,
        "sr_p90_p10": float(p90 - p10),
        "pct_sr_gt_60": float(np.sum(sr > 0.60)) / float(n),
        "pct_sr_gt_70": float(np.sum(sr > 0.70)) / float(n),
        "pct_sr_gt_80": float(np.sum(sr > 0.80)) / float(n),
        "pct_sr_lt_20": float(np.sum(sr < 0.20)) / float(n),
        "exempt_ratio_vw": min(1.0, max(0.0, sum_ev / sum_tv)) if sum_tv > 0.0 else math.nan,
        "exempt_ratio_ew": float(np.mean(er)),
        "pct_tickers_any_exempt": float(np.sum(ev > 0.0)) / float(n),
        "pct_tickers_exempt_gt_1pct": float(np.sum(er > 0.01)) / float(n),
        "pct_tickers_exempt_gt_5pct": float(np.sum(er > 0.05)) / float(n),
        "exempt_hhi": ev_hhi,
        "short_vol_hhi": sv_hhi,
        "total_vol_hhi": tv_hhi,
        "total_vol_sum": sum_tv,
    }


def add_finra_causal_dynamics(daily: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add strictly-causal 5d/21d velocity, 21d vol surge & 63d/252d z-scores to FINRA daily."""
    out = dict(daily)
    for k in ("sr_p50", "sr_vw_mean", "sr_ew_mean", "sr_iqr", "exempt_ratio_vw", "pct_sr_gt_60"):
        out[f"{k}_vel_5d"] = causal_diff(out[k], 5)
        out[f"{k}_vel_21d"] = causal_diff(out[k], 21)
    out["sr_vw_z63"] = causal_rolling_zscore_past(out["sr_vw_mean"], 63, min_obs=20)
    out["sr_vw_z252"] = causal_rolling_zscore_past(out["sr_vw_mean"], 252, min_obs=60)
    out["sr_p50_z63"] = causal_rolling_zscore_past(out["sr_p50"], 63, min_obs=20)
    log_ex = np.where(
        np.isfinite(out["exempt_ratio_vw"]) & (out["exempt_ratio_vw"] > 0.0),
        np.log(np.maximum(out["exempt_ratio_vw"], 1e-12)),
        np.nan,
    )
    out["exempt_log_z63"] = causal_rolling_zscore_past(log_ex, 63, min_obs=20)
    out["exempt_log_z252"] = causal_rolling_zscore_past(log_ex, 252, min_obs=60)
    out["pct_sr_gt_70_z63"] = causal_rolling_zscore_past(out["pct_sr_gt_70"], 63, min_obs=20)
    tv = out.pop("total_vol_sum")
    n = tv.shape[0]
    surge = np.full(n, np.nan, dtype=np.float64)
    for t in range(5, n):
        if math.isfinite(tv[t]) and tv[t] > 0.0:
            sl = tv[max(0, t - 21) : t]
            fv = sl[np.isfinite(sl) & (sl > 0.0)]
            if fv.size >= 5:
                surge[t] = math.log(tv[t] / float(np.median(fv)))
    out["log_total_vol_surge_21d"] = surge
    return out


def build_finra_shortflow_market_encyclopedia(
    sealed_root: Path,
) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Stream canonical B9 FINRA ``finra_cnms_symbol_daily.parquet`` (20.24M rows, T+1 open)."""
    p_a = (
        sealed_root
        / "v15_high_density_sources"
        / "modeA_pre2024/pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
    )
    p_b = (
        sealed_root
        / "v15_high_density_sources"
        / "modeB_2024plus/pack5_finra_regsho/finra_cnms_symbol_daily.parquet"
    )

    # Load US panel price_raw lookup for exact Mode A dollar-volume-weighted short ratio!
    us_panel = sealed_root / "dataset_v14_complete/panels/US"
    us_tks = json.loads(
        (us_panel / "tickers.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    tk_to_col = {str(t): i for i, t in enumerate(us_tks)}
    us_epochs = np.load(us_panel / "session_epochs.npy")
    date_to_row = {epoch_day_to_iso(int(e)): i for i, e in enumerate(us_epochs)}
    us_price_raw = np.load(us_panel / "price_raw.npy", mmap_mode="r")

    # Process Mode A then Mode B separately, deleting each Arrow table right after aggregation.
    # reading Mode A (~280 MiB int64) then Mode B (~180 MiB int64) cleanly!)
    day_meta: dict[str, tuple[str, int, int]] = {}
    day_records: dict[str, dict[str, float]] = {}

    for pq_path, is_mode_a in ((p_a, True), (p_b, False)):
        t = pq.read_table(
            pq_path,
            columns=[
                "symbol",
                "obs_date",
                "avail_date",
                "obs_ts_ns",
                "avail_ts_ns",
                "short_vol",
                "short_exempt_vol",
                "total_vol",
            ],
        )
        if t["symbol"].null_count != 0:
            raise RuntimeError(f"Unexpected null symbol in canonical B9 FINRA {pq_path}")
        av_arr = t["avail_ts_ns"].to_numpy(zero_copy_only=False)
        if is_mode_a and int(av_arr.max()) >= SEAL_CUTOFF_TS_NS:
            raise RuntimeError(f"FINRA Mode A leak: max avail_ts_ns={int(av_arr.max())}")
        if (not is_mode_a) and int(av_arr.min()) < SEAL_CUTOFF_TS_NS:
            raise RuntimeError(f"FINRA Mode B leak: min avail_ts_ns={int(av_arr.min())}")

        obs_arr = t["obs_date"].to_numpy(zero_copy_only=False)
        avd_arr = t["avail_date"].to_numpy(zero_copy_only=False)
        ons_arr = t["obs_ts_ns"].to_numpy(zero_copy_only=False)
        sv_arr = t["short_vol"].to_numpy(zero_copy_only=False)
        ev_arr = t["short_exempt_vol"].to_numpy(zero_copy_only=False)
        tv_arr = t["total_vol"].to_numpy(zero_copy_only=False)
        sym_arr = t["symbol"].to_numpy(zero_copy_only=False) if is_mode_a else None

        # Group indices by obs_date fast via pandas factorize / argsort on obs_ts_ns
        order = np.argsort(ons_arr, kind="mergesort")
        ons_s = ons_arr[order]
        splits = np.flatnonzero(ons_s[1:] != ons_s[:-1]) + 1
        starts = np.concatenate(([0], splits))
        ends = np.concatenate((splits, [ons_s.size]))

        for s0, s1 in zip(starts, ends, strict=True):
            idx = order[s0:s1]
            od_str = str(obs_arr[idx[0]])
            day_meta[od_str] = (str(avd_arr[idx[0]]), int(ons_arr[idx[0]]), int(av_arr[idx[0]]))
            prices_vec: np.ndarray | None = None
            if is_mode_a and sym_arr is not None:
                prow = date_to_row.get(od_str)
                if prow is not None:
                    pr_line = us_price_raw[prow]
                    syms_d = sym_arr[idx]
                    prices_vec = np.fromiter(
                        (
                            float(pr_line[tk_to_col[s]]) if s in tk_to_col else math.nan
                            for s in syms_d
                        ),
                        dtype=np.float64,
                        count=idx.size,
                    )
            day_records[od_str] = compute_finra_shortflow_daily_stats(
                sv_arr[idx], ev_arr[idx], tv_arr[idx], prices=prices_vec
            )
        del t, av_arr, obs_arr, avd_arr, ons_arr, sv_arr, ev_arr, tv_arr, sym_arr, order

    ordered_dates = sorted(day_meta.keys(), key=lambda d: (day_meta[d][2], d))
    n = len(ordered_dates)
    av_dates = [day_meta[d][0] for d in ordered_dates]
    obs_ns = np.asarray([day_meta[d][1] for d in ordered_dates], dtype=np.int64)
    av_ns = np.asarray([day_meta[d][2] for d in ordered_dates], dtype=np.int64)
    n_tks = np.asarray([int(day_records[d]["n_tickers"]) for d in ordered_dates], dtype=np.int32)

    base_keys = [k for k in day_records[ordered_dates[0]] if k != "n_tickers"]
    daily_cols = {
        k: np.asarray([day_records[d][k] for d in ordered_dates], dtype=np.float64)
        for k in base_keys
    }
    feat_cols_map = add_finra_causal_dynamics(daily_cols)
    feat_names = list(feat_cols_map.keys())
    pres_main = np.full(n, PRESENCE_FRESH, dtype=np.int8)
    pres_dvw = np.where(
        np.isfinite(feat_cols_map["sr_dvw_us_panel_mean"]), PRESENCE_FRESH, PRESENCE_ERA_ABSENT
    ).astype(np.int8)
    fm8_pid = int(encode_fm8_partition_id(MarketId.US_EQ, InstrumentType.SINGLE_STOCK_US))

    is_a = av_ns < SEAL_CUTOFF_TS_NS
    is_b = av_ns >= SEAL_CUTOFF_TS_NS

    def _mk(mask: np.ndarray) -> pa.Table:
        idx = np.flatnonzero(mask)
        k = int(idx.size)
        d: dict[str, pa.Array] = {
            "market": pa.array(["US"] * k, type=pa.large_string()),
            "market_id": pa.array([int(MarketId.US_EQ)] * k, type=pa.int16()),
            "fm8_partition_id": pa.array([fm8_pid] * k, type=pa.int16()),
            "obs_date": pa.array([ordered_dates[i] for i in idx], type=pa.large_string()),
            "avail_date": pa.array([av_dates[i] for i in idx], type=pa.large_string()),
            "obs_ts_ns": pa.array(obs_ns[idx], type=pa.int64()),
            "avail_ts_ns": pa.array(av_ns[idx], type=pa.int64()),
            "n_tickers": pa.array(n_tks[idx], type=pa.int32()),
            "presence_i8": pa.array(pres_main[idx], type=pa.int8()),
            "sr_dvw_presence_i8": pa.array(pres_dvw[idx], type=pa.int8()),
        }
        for fn in feat_names:
            d[fn] = pa.array(feat_cols_map[fn][idx], type=pa.float64())
        return pa.table(d)

    gmap = {
        fn: ("sr_dvw_presence_i8" if fn == "sr_dvw_us_panel_mean" else "presence_i8")
        for fn in feat_names
    }
    raw_a, exact_pmap = _attach_per_feature_era_tags(_mk(is_a), feat_names, gmap)
    raw_b, _ = _attach_per_feature_era_tags(_mk(is_b), feat_names, gmap)
    return run_mode_a_anti_noise_gate(
        raw_a,
        raw_b,
        feature_cols=feat_names,
        presence_map=exact_pmap,
        group_presence_map=gmap,
        table_name="finra_shortflow_market_encyclopedia",
        require_zero_active_nonfinite=True,
    )


# ---------------------------------------------------------------------------
# Part 3 — Seal & Verify Both Top-Level Unified Autonomous SHA-256 Manifests
# ---------------------------------------------------------------------------


def _build_entry(
    sealed_root: Path,
    path: Path,
    *,
    data_mode: str,
    layer: str,
    kind: str,
    tags: Sequence[str],
    sha_cache: dict[tuple[int, int], str],
    notes: str = "",
) -> dict[str, Any]:
    if path.is_symlink():
        raise RuntimeError(f"ZERO-SYMLINK VIOLATION: {path}")
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(f"Non-regular file inside sealed root: {path}")
    ikey = (int(st.st_dev), int(st.st_ino))
    digest = sha_cache.get(ikey)
    if digest is None:
        digest = sha256_file(path)
        sha_cache[ikey] = digest
    extra_tags = list(tags)
    if path.name in LOW_COVERAGE_MODE_A_FILES:
        extra_tags.append("LOW_COVERAGE_MODE_A")
    if path.name in NON_STRICT_PIT_QUARANTINE_FILES:
        extra_tags.append("NON_STRICT_PIT_QUARANTINE")
    if path.name in QUARANTINE_EMPTY_TEXT_FILES:
        extra_tags.append("QUARANTINE_EMPTY_TEXT_ARTIFACT")
    return {
        "rel_path": path.relative_to(sealed_root).as_posix(),
        "data_mode": data_mode,
        "layer": layer,
        "kind": kind,
        "is_symlink": False,
        "size_bytes": int(st.st_size),
        "inode": int(st.st_ino),
        "sha256": digest,
        "tags": sorted(set(extra_tags)),
        "notes": notes,
    }


def _is_century_only_entry(rel_path: str) -> bool:
    """Return True if a base sealed Mode A entry is exclusive to Dataset 1 (1926->HOY)."""
    if rel_path.startswith("dataset_v14_complete/century/"):
        return True
    if "us_century_1926_1999_" in rel_path or "cn_century_1990_1999_" in rel_path:
        return True
    return False


def verify_unified_manifest(
    sealed_root: Path,
    manifest_path: Path,
    *,
    check_mode_timestamps: bool = True,
) -> dict[str, Any]:
    """Independently verify every entry's existence, non-symlink, size, SHA-256 & Mode firewall."""
    data = json.loads(
        manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite
    )
    entries = data["entries"]
    if len(entries) != int(data["n_entries"]):
        raise ValueError(
            f"Manifest n_entries mismatch: header={data['n_entries']} actual={len(entries)}"
        )

    sealed_resolved = sealed_root.resolve()
    sha_by_inode: dict[tuple[int, int], str] = {}
    missing: list[str] = []
    symlinks: list[str] = []
    mismatches: list[str] = []
    unsafe_paths: list[str] = []
    mode_leaks: list[str] = []
    seen_rel: set[str] = set()
    dup_rel: list[str] = []
    checked = 0
    parquets_checked = 0

    for ent in entries:
        raw_rel = ent.get("rel_path")
        rel = raw_rel if isinstance(raw_rel, str) else str(raw_rel)
        norm_rel = posixpath.normpath(rel) if rel else ""
        if norm_rel in seen_rel:
            dup_rel.append(rel)
        seen_rel.add(norm_rel)
        rel_p = Path(rel)
        if (
            not isinstance(raw_rel, str)
            or not rel
            or "\x00" in rel
            or "\\" in rel
            or rel_p.is_absolute()
            or ".." in rel_p.parts
            or norm_rel in ("", ".")
            or rel != norm_rel
        ):
            unsafe_paths.append(rel)
            mismatches.append(f"{rel}:unsafe_rel_path")
            continue
        p = sealed_root / rel_p
        if p.is_symlink():
            symlinks.append(rel)
            continue
        # Reject any symlinked parent or path escaping outside sealed_root
        try:
            p_res = p.resolve(strict=False)
        except OSError:
            unsafe_paths.append(rel)
            mismatches.append(f"{rel}:unresolvable_path")
            continue
        if not p_res.is_relative_to(sealed_resolved):
            unsafe_paths.append(rel)
            mismatches.append(f"{rel}:path_escapes_sealed_root")
            continue
        if not p.is_file():
            missing.append(rel)
            continue
        st = p.lstat()
        if int(st.st_size) != int(ent["size_bytes"]):
            mismatches.append(f"{rel}:size({st.st_size}!={ent['size_bytes']})")
            continue
        ikey = (int(st.st_dev), int(st.st_ino))
        digest = sha_by_inode.get(ikey)
        if digest is None:
            digest = sha256_file(p)
            sha_by_inode[ikey] = digest
        if digest != str(ent["sha256"]):
            mismatches.append(f"{rel}:sha256")
            continue
        checked += 1

        if check_mode_timestamps and p.name in ("day_int.npy", "session_epochs.npy"):
            dm = str(ent["data_mode"])
            d_arr = np.load(p, mmap_mode="r")
            if d_arr.dtype.kind != "i":
                mode_leaks.append(f"{rel}:non_signed_int_dtype({d_arr.dtype})")
            elif d_arr.size > 0:
                if dm == "MODE_A_PRE2024" and int(np.max(d_arr)) > MODE_A_MAX_EPOCH_DAY:
                    mode_leaks.append(
                        f"{rel}:epoch_max={int(np.max(d_arr))}>{MODE_A_MAX_EPOCH_DAY}"
                    )
                elif dm == "MODE_B_LIVE_T0" and int(np.min(d_arr)) <= MODE_A_MAX_EPOCH_DAY:
                    mode_leaks.append(
                        f"{rel}:epoch_min={int(np.min(d_arr))}<={MODE_A_MAX_EPOCH_DAY}"
                    )

        if check_mode_timestamps and p.suffix == ".parquet":
            dm = str(ent["data_mode"])
            if dm not in ("MODE_A_PRE2024", "MODE_B_LIVE_T0"):
                continue
            # Skip sidecar ledger files (contain provenance across both/no date horizon)
            if ent.get("layer") == "ledger" or "REVERSIBLE_CELL_LEDGER" in ent.get("tags", ()):
                continue
            parquets_checked += 1
            pf = pq.ParquetFile(p)
            if pf.metadata.num_rows == 0:
                continue
            cols = pf.schema_arrow.names
            has_avail = "avail_ts_ns" in cols
            has_obs = "obs_ts_ns" in cols
            ts_checks: list[tuple[str, bool]] = []
            if dm == "MODE_A_PRE2024":
                if has_avail:
                    ts_checks.append(("avail_ts_ns", True))
                if has_obs:
                    ts_checks.append(("obs_ts_ns", True))
            else:
                if has_avail:
                    ts_checks.append(("avail_ts_ns", True))
                if has_obs:
                    # Late-2023 obs released 2024-01-02 are valid when avail_ts_ns >= cutoff;
                    # still enforce strict non-null Arrow int64 on obs_ts_ns!
                    ts_checks.append(("obs_ts_ns", not has_avail))

            if ts_checks:
                for tc, enforce_cutoff in ts_checks:
                    fld = pf.schema_arrow.field(tc)
                    if not pa.types.is_int64(fld.type):
                        mode_leaks.append(f"{rel}:{tc}:non_int64({fld.type})")
                        continue
                    mn_v: int | None = None
                    mx_v: int | None = None
                    null_total = 0
                    i64min_total = 0
                    bad_dtype = False
                    for b in pf.iter_batches(batch_size=1_000_000, columns=[tc]):
                        col_b = b[tc]
                        if col_b.null_count > 0:
                            null_total += int(col_b.null_count)
                        nn_b = col_b.drop_null()
                        if len(nn_b) == 0:
                            continue
                        # Never cast nullable int64 through float64 (avoids ±128 ns truncation!)
                        arr = nn_b.to_numpy(zero_copy_only=False)
                        if arr.dtype != np.dtype(np.int64):
                            mode_leaks.append(f"{rel}:{tc}:unexpected_dtype({arr.dtype})")
                            bad_dtype = True
                            break
                        is_min = arr == INT64_MIN
                        if bool(np.any(is_min)):
                            i64min_total += int(np.sum(is_min))
                        tv = arr[~is_min]
                        if tv.size == 0:
                            continue
                        bmn, bmx = int(tv.min()), int(tv.max())
                        mn_v = bmn if mn_v is None else min(mn_v, bmn)
                        mx_v = bmx if mx_v is None else max(mx_v, bmx)
                    if bad_dtype:
                        continue
                    if null_total > 0:
                        mode_leaks.append(f"{rel}:{tc}:null_values({null_total})")
                    if dm == "MODE_B_LIVE_T0" and enforce_cutoff and i64min_total > 0:
                        mode_leaks.append(f"{rel}:{tc}:int64_min_in_mode_b({i64min_total})")
                    if mn_v is None or mx_v is None:
                        mode_leaks.append(f"{rel}:{tc}:all_null_or_int64_min")
                        continue
                    if enforce_cutoff:
                        if dm == "MODE_A_PRE2024" and mx_v >= SEAL_CUTOFF_TS_NS:
                            mode_leaks.append(f"{rel}:{tc}_max={mx_v}>=cutoff")
                        elif dm == "MODE_B_LIVE_T0" and mn_v < SEAL_CUTOFF_TS_NS:
                            mode_leaks.append(f"{rel}:{tc}_min={mn_v}<cutoff")
            else:
                dc = next(
                    (
                        c
                        for c in (
                            "avail_date",
                            "effective_session_date",
                            "as_of_date",
                            "bar_end_date",
                            "session_date",
                            "date",
                            "month",
                            "last_date",
                            "year",
                        )
                        if c in cols
                    ),
                    None,
                )
                if dc is not None:
                    cut_s = pa.scalar("2024", type=pa.large_string())
                    empty_s = pa.scalar("", type=pa.large_string())
                    if dc == "year":
                        date_pat = r"^\d{4}$"
                    elif dc in ("date", "month"):
                        date_pat = r"^\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?$"
                    else:
                        date_pat = r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])$"
                    for b in pf.iter_batches(batch_size=1_000_000, columns=[dc]):
                        col_d = b[dc]
                        ft_d = col_d.type
                        if col_d.null_count > 0:
                            mode_leaks.append(f"{rel}:{dc}:null_values({col_d.null_count})")
                            break
                        if pa.types.is_string(ft_d) or pa.types.is_large_string(ft_d):
                            s = col_d.cast(pa.large_string())
                            n_emp = pc.sum(pc.equal(s, empty_s)).as_py()
                            if n_emp:
                                mode_leaks.append(f"{rel}:{dc}:empty_string({n_emp})")
                                break
                            n_ws = pc.sum(pc.not_equal(s, pc.utf8_trim_whitespace(s))).as_py()
                            if n_ws:
                                mode_leaks.append(f"{rel}:{dc}:whitespace_padded({n_ws})")
                                break
                            n_bad_fmt = pc.sum(
                                pc.invert(pc.match_substring_regex(s, date_pat))
                            ).as_py()
                            if n_bad_fmt:
                                mode_leaks.append(f"{rel}:{dc}:invalid_date_format({n_bad_fmt})")
                                break
                        elif pa.types.is_date(ft_d) or pa.types.is_timestamp(ft_d):
                            s = col_d.cast(pa.large_string())
                            n_bad_fmt = pc.sum(
                                pc.invert(pc.match_substring_regex(s, r"^\d{4}-\d{2}-\d{2}"))
                            ).as_py()
                            if n_bad_fmt:
                                mode_leaks.append(f"{rel}:{dc}:invalid_date_format({n_bad_fmt})")
                                break
                        elif dc == "year" and pa.types.is_integer(ft_d):
                            yi = col_d.cast(pa.int64())
                            if dm == "MODE_A_PRE2024":
                                post = pc.sum(
                                    pc.greater_equal(yi, pa.scalar(2024, type=pa.int64()))
                                ).as_py()
                                if post:
                                    mode_leaks.append(f"{rel}:{dc}>=2024({post})")
                                    break
                            else:
                                pre = pc.sum(pc.less(yi, pa.scalar(2024, type=pa.int64()))).as_py()
                                if pre:
                                    mode_leaks.append(f"{rel}:{dc}<2024({pre})")
                                    break
                            continue
                        else:
                            mode_leaks.append(f"{rel}:{dc}:unsupported_date_type({ft_d})")
                            break
                        if dm == "MODE_A_PRE2024":
                            post = pc.sum(pc.greater_equal(s, cut_s)).as_py()
                            if post:
                                mode_leaks.append(f"{rel}:{dc}>=2024({post})")
                                break
                        else:
                            pre = pc.sum(pc.less(s, cut_s)).as_py()
                            if pre:
                                mode_leaks.append(f"{rel}:{dc}<2024({pre})")
                                break

    tree_symlinks = list_symlinks(sealed_root)
    ok = (
        not missing
        and not symlinks
        and not mismatches
        and not unsafe_paths
        and not mode_leaks
        and not dup_rel
        and not tree_symlinks
        and checked == len(entries)
    )
    return {
        "dataset_id": data.get("dataset_id"),
        "manifest": str(manifest_path),
        "entries_total": len(entries),
        "entries_checked": checked,
        "unique_inodes_hashed": len(sha_by_inode),
        "parquets_checked": parquets_checked,
        "missing": missing,
        "symlinks": symlinks,
        "tree_symlinks": tree_symlinks,
        "unsafe_paths": unsafe_paths,
        "mismatches": mismatches,
        "mode_leaks": mode_leaks,
        "dup_rel": dup_rel,
        "ok": ok,
    }


def build_and_seal_unified_manifests(
    sealed_root: Path,
    forbidden_roots: Sequence[Path],
    *,
    century_audit: Mapping[str, Any],
    holdout_audit: Mapping[str, Any],
    extra_1m_audit: Mapping[str, Any],
    fred_audit: Mapping[str, Any],
    gate_summary: Mapping[str, Any],
    disk_stats: Mapping[str, Any],
) -> tuple[Path, Path, dict[str, Any], dict[str, Any]]:
    """Create & independently verify BOTH top-level unified autonomous SHA-256 manifests."""
    man_a_p = sealed_root / "manifests/manifest_modeA_pre2024_sha256.json"
    man_b_p = sealed_root / "manifests/manifest_modeB_2024plus_sha256.json"
    base_a = json.loads(man_a_p.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    base_b = json.loads(man_b_p.read_text(encoding="utf-8"), parse_constant=_reject_json_nonfinite)
    parent_shas = {
        "manifest_modeA_pre2024_sha256.json": sha256_file(man_a_p),
        "manifest_modeB_2024plus_sha256.json": sha256_file(man_b_p),
    }

    sha_cache: dict[tuple[int, int], str] = {}
    base_entries_ds1: list[dict[str, Any]] = []
    base_entries_ds2: list[dict[str, Any]] = []

    for ent in base_a["entries"]:
        rp = str(ent["rel_path"])
        fp = sealed_root / rp
        st = fp.lstat()
        # Seed sha_cache directly from fresh hash check? Always verify fresh once per inode!
        rec = _build_entry(
            sealed_root,
            fp,
            data_mode="MODE_A_PRE2024",
            layer="base_sealed_modeA",
            kind=str(ent.get("kind", "verified")),
            tags=list(ent.get("tags", ())),
            sha_cache=sha_cache,
            notes=str(ent.get("notes", "")),
        )
        if rec["sha256"] != str(ent["sha256"]):
            raise RuntimeError(f"Pre-existing Mode A file changed unexpectedly: {rp}")
        base_entries_ds1.append(rec)
        if not _is_century_only_entry(rp):
            base_entries_ds2.append(rec)
        _ = st

    for ent in base_b["entries"]:
        rp = str(ent["rel_path"])
        fp = sealed_root / rp
        rec = _build_entry(
            sealed_root,
            fp,
            data_mode="MODE_B_LIVE_T0",
            layer="base_sealed_modeB",
            kind=str(ent.get("kind", "verified")),
            tags=list(ent.get("tags", ())),
            sha_cache=sha_cache,
            notes=str(ent.get("notes", "")),
        )
        if rec["sha256"] != str(ent["sha256"]):
            raise RuntimeError(f"Pre-existing Mode B file changed unexpectedly: {rp}")
        base_entries_ds1.append(rec)
        base_entries_ds2.append(rec)

    # Century purified (Dataset 1 ONLY!)
    century_entries: list[dict[str, Any]] = []
    c_root = sealed_root / "century_purified"
    for fp in sorted(p for p in c_root.rglob("*") if p.is_file()):
        rel_c = fp.relative_to(c_root).as_posix()
        mkt_tag = (
            "CENTURY_US_1926_1999"
            if rel_c.startswith("US/")
            else ("CENTURY_CN_1992_1999" if rel_c.startswith("CN/") else "CENTURY_AUDIT")
        )
        century_entries.append(
            _build_entry(
                sealed_root,
                fp,
                data_mode="MODE_A_PRE2024",
                layer="century_purified",
                kind="hardlink_clean"
                if fp.name != "century_forensic_audit.json"
                else "audit_metadata",
                tags=["MODE_A_SEALED", "CENTURY_PURIFIED", mkt_tag],
                sha_cache=sha_cache,
            )
        )

    # Holdout 2024 purified (continuo -> DS1, moderno -> DS2, crypto + audit -> BOTH!)
    h_root = sealed_root / "holdout_2024_purified"
    h_ds1: list[dict[str, Any]] = []
    h_ds2: list[dict[str, Any]] = []
    for sub, target in (("continuo", "ds1"), ("moderno", "ds2"), ("crypto", "both")):
        sd = h_root / sub
        if not sd.exists():
            continue
        for fp in sorted(p for p in sd.rglob("*") if p.is_file()):
            rec = _build_entry(
                sealed_root,
                fp,
                data_mode="MODE_B_LIVE_T0",
                layer=f"holdout_2024_{sub}",
                kind="hardlink_clean",
                tags=["MODE_B_HOLDOUT_SEALED", "HOLDOUT_2024_PURIFIED", f"HOLDOUT_{sub.upper()}"],
                sha_cache=sha_cache,
            )
            if target in ("ds1", "both"):
                h_ds1.append(rec)
            if target in ("ds2", "both"):
                h_ds2.append(rec)
    h_audit_p = h_root / "holdout_2024_forensic_audit.json"
    if h_audit_p.is_file():
        ha_rec = _build_entry(
            sealed_root,
            h_audit_p,
            data_mode="METADATA",
            layer="holdout_2024_audit",
            kind="audit_metadata",
            tags=["AUDIT_PROVENANCE", "HOLDOUT_2024_PURIFIED"],
            sha_cache=sha_cache,
        )
        h_ds1.append(ha_rec)
        h_ds2.append(ha_rec)

    # Extra 5 rescued 1m Parquets (BOTH!)
    e1m_entries: list[dict[str, Any]] = []
    for rel, mode_name in EXTRA_1M_REL_PATHS:
        fp = sealed_root / "intraday_1m_extra" / rel
        e1m_entries.append(
            _build_entry(
                sealed_root,
                fp,
                data_mode=mode_name,
                layer="intraday_1m_extra",
                kind="hardlink_clean",
                tags=[
                    "MODE_A_SEALED" if mode_name == "MODE_A_PRE2024" else "MODE_B_HOLDOUT_SEALED",
                    "D9_INTRADAY_1M_RESCUED_PER_ASSET",
                ],
                sha_cache=sha_cache,
            )
        )

    # Encyclopedia overlays (BOTH! Explicit era_regime filter spec recorded for DS2 2000->HOY)
    ov_entries: list[dict[str, Any]] = []
    ov_root = sealed_root / "encyclopedia_overlays"
    for fp in sorted(p for p in ov_root.rglob("*") if p.is_file()):
        rel_o = fp.relative_to(ov_root).as_posix()
        if rel_o.startswith("modeA_pre2024/"):
            dm = "MODE_A_PRE2024"
            mtag = "MODE_A_SEALED"
        elif rel_o.startswith("modeB_2024plus/"):
            dm = "MODE_B_LIVE_T0"
            mtag = "MODE_B_HOLDOUT_SEALED"
        else:
            dm = "METADATA"
            mtag = "AUDIT_PROVENANCE"
        ov_entries.append(
            _build_entry(
                sealed_root,
                fp,
                data_mode=dm,
                layer="encyclopedia_overlays",
                kind="derived_overlay" if fp.suffix == ".parquet" else "audit_metadata",
                tags=[mtag, "ENCYCLOPEDIA_OVERLAY", "STRICT_CAUSAL_FP64"],
                sha_cache=sha_cache,
            )
        )

    # Reversible encyclopedia repair ledger (BOTH!)
    led_p = sealed_root / "ledger/encyclopedia_repair_ledger.parquet"
    led_rec = _build_entry(
        sealed_root,
        led_p,
        data_mode="METADATA",
        layer="ledger",
        kind="sidecar",
        tags=["REVERSIBLE_CELL_LEDGER", "AUDIT_PROVENANCE"],
        sha_cache=sha_cache,
    )

    created_utc = dt.datetime.now(dt.UTC).isoformat()

    ds1_entries = sorted(
        [*base_entries_ds1, *century_entries, *h_ds1, *e1m_entries, *ov_entries, led_rec],
        key=lambda e: e["rel_path"],
    )
    ds2_entries = sorted(
        [*base_entries_ds2, *h_ds2, *e1m_entries, *ov_entries, led_rec],
        key=lambda e: e["rel_path"],
    )

    def _mode_counts(elist: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "MODE_A_PRE2024": sum(1 for e in elist if e["data_mode"] == "MODE_A_PRE2024"),
            "MODE_B_LIVE_T0": sum(1 for e in elist if e["data_mode"] == "MODE_B_LIVE_T0"),
            "METADATA": sum(1 for e in elist if e["data_mode"] == "METADATA"),
        }

    def _uniq_bytes(elist: list[dict[str, Any]]) -> int:
        seen: dict[int, int] = {}
        for e in elist:
            seen.setdefault(int(e["inode"]), int(e["size_bytes"]))
        return sum(seen.values())

    ds1_doc = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "dataset_id": "V15_DATASET_1_CENTURY_1926_HOY",
        "description": (
            "Complete autonomous century-to-present purified corpus "
            "(1871 macro / 1926 equity -> 2026-12-04)"
        ),
        "created_utc": created_utc,
        "seal_cutoff_ts_ns": int(SEAL_CUTOFF_TS_NS),
        "fp_precision_contract": "PURE_IEEE_FP32_IO_FP64_INTERNAL_ACCUMULATION",
        "symlink_count": 0,
        "parent_manifests_sha256": parent_shas,
        "exact_date_spans": {
            "macro_encyclopedia_modeA": gate_summary["date_spans"]["macro_modeA"],
            "macro_encyclopedia_modeB": gate_summary["date_spans"]["macro_modeB"],
            "us_century_store": [century_audit["US"]["min_date"], century_audit["US"]["max_date"]],
            "cn_century_store": [century_audit["CN"]["min_date"], century_audit["CN"]["max_date"]],
            "us_breadth_encyclopedia": gate_summary["date_spans"]["breadth_US"],
            "cn_breadth_encyclopedia": gate_summary["date_spans"]["breadth_CN"],
            "crypto_breadth_encyclopedia": gate_summary["date_spans"]["breadth_CRYPTO"],
            "finra_shortflow_encyclopedia": gate_summary["date_spans"]["finra_shortflow"],
            "holdout_2024_continuo": [
                holdout_audit["per_directory"]["continuo"]["min_date"],
                holdout_audit["per_directory"]["continuo"]["max_date"],
            ],
            "holdout_2024_crypto": [
                holdout_audit["per_directory"]["crypto"]["min_date"],
                holdout_audit["per_directory"]["crypto"]["max_date"],
            ],
        },
        "quarantined_files": {
            "NON_STRICT_PIT_QUARANTINE": sorted(NON_STRICT_PIT_QUARANTINE_FILES),
            "LOW_COVERAGE_MODE_A": sorted(LOW_COVERAGE_MODE_A_FILES),
            "QUARANTINE_EMPTY_TEXT_ARTIFACT": sorted(QUARANTINE_EMPTY_TEXT_FILES),
        },
        "feature_counts_non_redundant": gate_summary["kept_counts"],
        "y2k_causal_warmup_provenance": gate_summary.get("y2k_causal_warmup_provenance", {}),
        "overlay_per_feature_era_tag_contract": {
            "suffix": OVERLAY_ERA_TAG_SUFFIX,
            "arrow_metadata_key": "v15_feature_presence_map_json",
            "active_nonfinite_invariant": "(era_i8 >= 0) => isfinite(value) [0 violations]",
        },
        "fred_mode_b_harvest_summary": {
            "series_harvested_ok": fred_audit["series_harvested_ok"],
            "moodys_baa_aaa_modeB_rows": fred_audit["moodys_baa_aaa_modeB"]["rows"],
        },
        "extra_1m_rescued_rows": extra_1m_audit["total_rows"],
        "n_entries": len(ds1_entries),
        "mode_entry_counts": _mode_counts(ds1_entries),
        "unique_inode_bytes": _uniq_bytes(ds1_entries),
        "unique_inode_gib": round(_uniq_bytes(ds1_entries) / (1024**3), 4),
        "sealed_root_disk_stats": disk_stats,
        "entries": ds1_entries,
    }

    ds2_doc = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "dataset_id": "V15_DATASET_2_MODERN_2000_HOY",
        "description": (
            "Complete autonomous modern-to-present purified corpus (2000-01-03 -> 2026-12-04); "
            "overlays retain pre-2000 causal warm-up rows with explicit era_regime filtering "
            "(filter session_date >= '2000-01-01' / decision_date >= '2000-01-01' "
            "for strict 2000+ slice)."
        ),
        "created_utc": created_utc,
        "seal_cutoff_ts_ns": int(SEAL_CUTOFF_TS_NS),
        "modern_filter_start_date": "2000-01-01",
        "fp_precision_contract": "PURE_IEEE_FP32_IO_FP64_INTERNAL_ACCUMULATION",
        "symlink_count": 0,
        "parent_manifests_sha256": parent_shas,
        "exact_date_spans": {
            "us_panel_modern": ["2000-01-03", "2023-12-29"],
            "cn_panel_modern": ["2000-01-04", "2023-12-29"],
            "crypto_store_modern": ["2014-09-17", "2023-12-31"],
            "holdout_2024_moderno": [
                holdout_audit["per_directory"]["moderno"]["min_date"],
                holdout_audit["per_directory"]["moderno"]["max_date"],
            ],
            "holdout_2024_crypto": [
                holdout_audit["per_directory"]["crypto"]["min_date"],
                holdout_audit["per_directory"]["crypto"]["max_date"],
            ],
            "macro_encyclopedia_modeB": gate_summary["date_spans"]["macro_modeB"],
            "finra_shortflow_encyclopedia": gate_summary["date_spans"]["finra_shortflow"],
        },
        "modern_2000plus_overlay_row_counts": gate_summary["modern_2000plus_rows"],
        "quarantined_files": ds1_doc["quarantined_files"],
        "feature_counts_non_redundant": gate_summary["kept_counts"],
        "y2k_causal_warmup_provenance": {
            "disclosure": (
                "Modern 2000+ US & CN breadth/physics overlay rows warm-start rolling ring buffers "
                "(<= 520 sessions strictly < 2000-01-01) from read-only pre-2000 sources with "
                "0.000e+00 future bleed; pre-2000 warmup bars are discarded before emitting 2000+."
            ),
            **gate_summary.get("y2k_causal_warmup_provenance", {}),
        },
        "overlay_per_feature_era_tag_contract": ds1_doc["overlay_per_feature_era_tag_contract"],
        "fred_mode_b_harvest_summary": ds1_doc["fred_mode_b_harvest_summary"],
        "extra_1m_rescued_rows": extra_1m_audit["total_rows"],
        "n_entries": len(ds2_entries),
        "mode_entry_counts": _mode_counts(ds2_entries),
        "unique_inode_bytes": _uniq_bytes(ds2_entries),
        "unique_inode_gib": round(_uniq_bytes(ds2_entries) / (1024**3), 4),
        "sealed_root_disk_stats": disk_stats,
        "entries": ds2_entries,
    }

    p_ds1 = sealed_root / "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
    p_ds2 = sealed_root / "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json"
    safe_write_bytes(
        p_ds1,
        json.dumps(ds1_doc, indent=2, allow_nan=False).encode("utf-8"),
        sealed_root,
        forbidden_roots,
    )
    safe_write_bytes(
        p_ds2,
        json.dumps(ds2_doc, indent=2, allow_nan=False).encode("utf-8"),
        sealed_root,
        forbidden_roots,
    )

    ver1 = verify_unified_manifest(sealed_root, p_ds1, check_mode_timestamps=True)
    ver2 = verify_unified_manifest(sealed_root, p_ds2, check_mode_timestamps=True)
    if not ver1["ok"]:
        raise RuntimeError(f"Dataset 1 unified manifest verification FAILED: {ver1}")
    if not ver2["ok"]:
        raise RuntimeError(f"Dataset 2 unified manifest verification FAILED: {ver2}")
    return p_ds1, p_ds2, ver1, ver2


# ---------------------------------------------------------------------------
# End-to-End Orchestration & CLI
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunPaths:
    base_dir: Path = DEFAULT_BASE_DIR
    v14_dir: Path = DEFAULT_V14_DIR
    clean_dir: Path = DEFAULT_CLEAN_DIR
    hd_dir: Path = DEFAULT_HD_DIR
    sealed_root: Path = DEFAULT_OUTPUT_DIR


DEFAULT_RUN_PATHS = RunPaths()


def run_complete_encyclopedia(
    paths: RunPaths = DEFAULT_RUN_PATHS,
    *,
    skip_fred_harvest: bool = False,
    config: CausalRepairConfig = DEFAULT_REPAIR_CONFIG,
) -> dict[str, Any]:
    """Execute Parts 1, 2 & 3 end-to-end strictly additively with full verification."""
    t0 = time.perf_counter()
    forbidden = build_forbidden_source_roots(paths.base_dir)
    sealed = paths.sealed_root
    if not sealed.is_dir():
        raise FileNotFoundError(f"Sealed dataset root does not exist: {sealed}")
    assert_safe_output_path(sealed, forbidden)

    free_before = shutil.disk_usage(sealed).free
    if free_before < MIN_FREE_DISK_BYTES:
        raise OSError(f"Insufficient free disk: {free_before / 1024**3:.2f} GiB < 135 GiB")

    # Record BEFORE SHA-256 of existing core sealed metadata & manifests
    protected_watch = [
        sealed / "README_SEAL.json",
        sealed / "manifests/manifest_modeA_pre2024_sha256.json",
        sealed / "manifests/manifest_modeB_2024plus_sha256.json",
        sealed / "manifests/manifest_source_readonly_proof_sha256.json",
        sealed / "manifests/large_stores_readonly_audit.json",
        sealed / "ledger/cell_repair_ledger.parquet",
    ]
    protected_before = {str(p): sha256_file(p) for p in protected_watch}

    # Collect existing inodes BEFORE run so we measure exact newly allocated bytes!
    raw_inodes = collect_dir_inodes(
        [
            paths.v14_dir / "store/US/century",
            paths.v14_dir / "store/CN/century",
            paths.base_dir / "dataset_v11_holdout_2024_continuo",
            paths.base_dir / "dataset_v11_holdout_2024_moderno",
            paths.base_dir / "dataset_v11_holdout_2024_crypto",
            paths.clean_dir / "intraday_1m_rescued",
            sealed,
        ]
    )
    disk_before = compute_inode_disk_stats(sealed)

    # Part 1a: Century US & CN stores
    print("[1/7] Auditing & hardlinking store/{US,CN}/century...", flush=True)
    t_s = time.perf_counter()
    c_us_dst = sealed / "century_purified/US"
    c_cn_dst = sealed / "century_purified/CN"
    c_us_audit, led_c_us = audit_and_purify_century_store(
        paths.v14_dir / "store/US/century",
        c_us_dst,
        market="US",
        sealed_root=sealed,
        forbidden_roots=forbidden,
    )
    c_cn_audit, led_c_cn = audit_and_purify_century_store(
        paths.v14_dir / "store/CN/century",
        c_cn_dst,
        market="CN",
        sealed_root=sealed,
        forbidden_roots=forbidden,
    )
    century_audit = {"US": c_us_audit, "CN": c_cn_audit}
    safe_write_bytes(
        sealed / "century_purified/century_forensic_audit.json",
        json.dumps(century_audit, indent=2, allow_nan=False).encode("utf-8"),
        sealed,
        forbidden,
    )
    print(
        f"  century done in {time.perf_counter() - t_s:.1f}s | US={c_us_audit['n_rows']:,} rows "
        f"({c_us_audit['hardlinked_files']} hardlinks) | CN={c_cn_audit['n_rows']:,} rows "
        f"({c_cn_audit['hardlinked_files']} hardlinks)",
        flush=True,
    )

    # Part 1b: Holdout 2024 {continuo, moderno, crypto}
    print(
        "[2/7] Auditing & hardlinking dataset_v11_holdout_2024_{continuo,moderno,crypto}...",
        flush=True,
    )
    t_s = time.perf_counter()
    holdout_audit, led_holdout = audit_and_purify_holdout_2024(
        paths.base_dir,
        sealed / "holdout_2024_purified",
        sealed_root=sealed,
        forbidden_roots=forbidden,
        config=config,
    )
    safe_write_bytes(
        sealed / "holdout_2024_purified/holdout_2024_forensic_audit.json",
        json.dumps(holdout_audit, indent=2, allow_nan=False).encode("utf-8"),
        sealed,
        forbidden,
    )
    print(
        f"  holdout done in {time.perf_counter() - t_s:.1f}s"
        f" | unique_pqs={holdout_audit['n_unique_parquets_audited']}"
        f" rows={holdout_audit['total_unique_parquet_rows']:,}"
        f" repaired_cells={holdout_audit['total_cells_repaired']}"
        f" quarantined={len(holdout_audit['quarantined_files'])}",
        flush=True,
    )

    # Part 1c: Extra 5 rescued 1m Parquets + external_v14/v13 metadata inventory + repair ledger
    print(
        "[3/7] Hardlinking 5 extra rescued 1m Parquets + indexing external_v13/v14...", flush=True
    )
    extra_1m_audit = audit_and_hardlink_extra_1m(
        paths.clean_dir,
        sealed / "intraday_1m_extra",
        sealed_root=sealed,
        forbidden_roots=forbidden,
    )
    ext_inv = build_external_modalities_inventory_readonly(paths.base_dir)
    safe_write_bytes(
        sealed / "encyclopedia_overlays/external_modalities_inventory_readonly.json",
        json.dumps(ext_inv, indent=2, allow_nan=False).encode("utf-8"),
        sealed,
        forbidden,
    )
    all_led = pa.concat_tables([led_c_us, led_c_cn, led_holdout])
    safe_write_parquet(
        sealed / "ledger/encyclopedia_repair_ledger.parquet",
        all_led,
        sealed,
        forbidden,
    )

    # Part 1d: Real public FRED Mode B CSV harvest
    print("[4/7] Harvesting public FRED Mode B (>= 2024-01-01Z ONLY) CSV series...", flush=True)
    t_s = time.perf_counter()
    fred_b_dir = sealed / "encyclopedia_overlays/modeB_2024plus/fred_harvest"
    fred_audit = harvest_fred_mode_b(
        fred_b_dir,
        sealed_root=sealed,
        forbidden_roots=forbidden,
        skip_network=skip_fred_harvest,
    )
    print(
        f"  FRED Mode B done in {time.perf_counter() - t_s:.1f}s"
        f" | ok={fred_audit['series_harvested_ok']}/{fred_audit['series_total_probed']}"
        f" | moodys_modeB_rows={fred_audit['moodys_baa_aaa_modeB']['rows']}",
        flush=True,
    )

    # Part 2: Encyclopedic strictly-causal FP64 derived feature overlays
    ov_a = sealed / "encyclopedia_overlays/modeA_pre2024"
    ov_b = sealed / "encyclopedia_overlays/modeB_2024plus"

    print(
        "[5/7] Building macro encyclopedia (1871->HOY) & FINRA shortflow (2018->HOY)...",
        flush=True,
    )
    t_s = time.perf_counter()
    mac_a, mac_b, gate_mac = build_macro_curve_credit_cycle_encyclopedia(
        sealed, paths.base_dir, fred_b_dir
    )
    safe_write_parquet(
        ov_a / "macro_curve_credit_cycle_encyclopedia.parquet", mac_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "macro_curve_credit_cycle_encyclopedia.parquet", mac_b, sealed, forbidden
    )

    fin_a, fin_b, gate_fin = build_finra_shortflow_market_encyclopedia(sealed)
    safe_write_parquet(
        ov_a / "finra_shortflow_market_encyclopedia.parquet", fin_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "finra_shortflow_market_encyclopedia.parquet", fin_b, sealed, forbidden
    )
    print(
        f"  macro ({mac_a.num_rows:,}+{mac_b.num_rows:,} rows,"
        f" {gate_mac['kept_features']} kept/{gate_mac['dropped_features']} dropped)"
        f" & FINRA ({fin_a.num_rows:,}+{fin_b.num_rows:,} rows,"
        f" {gate_fin['kept_features']} kept/{gate_fin['dropped_features']} dropped)"
        f" in {time.perf_counter() - t_s:.1f}s",
        flush=True,
    )

    print(
        "[6/7] Building FM-8 breadth/microstructure/factor/#2512-physics {US,CN,CRYPTO}...",
        flush=True,
    )
    t_s = time.perf_counter()
    us_a, us_b, gate_us = build_fm8_breadth_physics_us(
        sealed,
        c_us_dst,
        sealed / "holdout_2024_purified/continuo/US/precios_multiresolucion/1d/2024.parquet",
        fred_b_dir,
        base_dir=paths.base_dir,
    )
    safe_write_parquet(
        ov_a / "fm8_market_breadth_physics_encyclopedia_US.parquet", us_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "fm8_market_breadth_physics_encyclopedia_US.parquet", us_b, sealed, forbidden
    )
    print(
        f"  US done in {time.perf_counter() - t_s:.1f}s ({us_a.num_rows:,}+{us_b.num_rows:,} rows, "
        f"{gate_us['kept_features']} kept/{gate_us['dropped_features']} dropped)",
        flush=True,
    )

    t_s = time.perf_counter()
    cn_a, cn_b, gate_cn = build_fm8_breadth_physics_cn(
        sealed,
        sealed / "holdout_2024_purified/continuo/lake_2024_sealed/CN/1d/2024.parquet",
        base_dir=paths.base_dir,
    )
    safe_write_parquet(
        ov_a / "fm8_market_breadth_physics_encyclopedia_CN.parquet", cn_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "fm8_market_breadth_physics_encyclopedia_CN.parquet", cn_b, sealed, forbidden
    )
    print(
        f"  CN done in {time.perf_counter() - t_s:.1f}s ({cn_a.num_rows:,}+{cn_b.num_rows:,} rows, "
        f"{gate_cn['kept_features']} kept/{gate_cn['dropped_features']} dropped)",
        flush=True,
    )

    t_s = time.perf_counter()
    cr_a, cr_b, gate_cr = build_fm8_breadth_physics_crypto(
        sealed,
        sealed / "holdout_2024_purified/crypto/CRYPTO/precios_multiresolucion/1d/2024.parquet",
    )
    safe_write_parquet(
        ov_a / "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet", cr_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet", cr_b, sealed, forbidden
    )
    print(
        f"  CRYPTO done in {time.perf_counter() - t_s:.1f}s"
        f" ({cr_a.num_rows:,}+{cr_b.num_rows:,} rows,"
        f" {gate_cr['kept_features']} kept/{gate_cr['dropped_features']} dropped)",
        flush=True,
    )

    def _span(ta: pa.Table, tb: pa.Table, col: str) -> list[str | None]:
        mn = (
            str(ta[col][0].as_py())
            if ta.num_rows
            else (str(tb[col][0].as_py()) if tb.num_rows else None)
        )
        mx = (
            str(tb[col][-1].as_py())
            if tb.num_rows
            else (str(ta[col][-1].as_py()) if ta.num_rows else None)
        )
        return [mn, mx]

    def _cnt_ge_2000(tbl: pa.Table, col: str) -> int:
        if tbl.num_rows == 0:
            return 0
        c = pc.sum(
            pc.greater_equal(
                tbl[col].cast(pa.large_string()), pa.scalar("2000-01-01", type=pa.large_string())
            )
        ).as_py()
        return int(c) if c else 0

    kept_by_tbl = {
        "macro_curve_credit_cycle": gate_mac["kept_features"],
        "fm8_breadth_physics_US": gate_us["kept_features"],
        "fm8_breadth_physics_CN": gate_cn["kept_features"],
        "fm8_breadth_physics_CRYPTO": gate_cr["kept_features"],
        "finra_shortflow_market": gate_fin["kept_features"],
    }
    distinct_names = sorted(
        {
            *(d["feature"] for d in gate_mac["kept_diagnostics"]),
            *(d["feature"] for d in gate_us["kept_diagnostics"]),
            *(d["feature"] for d in gate_cn["kept_diagnostics"]),
            *(d["feature"] for d in gate_cr["kept_diagnostics"]),
            *(d["feature"] for d in gate_fin["kept_diagnostics"]),
        }
    )
    gate_summary = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "gate_scope": "MODE_A_PRE2024_ONLY",
        "collinearity_threshold": COLLINEARITY_PRUNE_THRESH,
        "vr5_smooth_threshold": VR5_SMOOTH_FLAG_THRESH,
        "kept_counts": {
            **kept_by_tbl,
            "total_table_feature_columns_added": sum(kept_by_tbl.values()),
            "total_distinct_feature_names_across_tables": len(distinct_names),
        },
        "dropped_counts": {
            "macro_curve_credit_cycle": gate_mac["dropped_features"],
            "fm8_breadth_physics_US": gate_us["dropped_features"],
            "fm8_breadth_physics_CN": gate_cn["dropped_features"],
            "fm8_breadth_physics_CRYPTO": gate_cr["dropped_features"],
            "finra_shortflow_market": gate_fin["dropped_features"],
            "total_dropped": (
                gate_mac["dropped_features"]
                + gate_us["dropped_features"]
                + gate_cn["dropped_features"]
                + gate_cr["dropped_features"]
                + gate_fin["dropped_features"]
            ),
        },
        "date_spans": {
            "macro_modeA": [
                str(mac_a["decision_date"][0].as_py()),
                str(mac_a["decision_date"][-1].as_py()),
            ],
            "macro_modeB": [
                str(mac_b["decision_date"][0].as_py()),
                str(mac_b["decision_date"][-1].as_py()),
            ]
            if mac_b.num_rows
            else [None, None],
            "breadth_US": _span(us_a, us_b, "session_date"),
            "breadth_CN": _span(cn_a, cn_b, "session_date"),
            "breadth_CRYPTO": _span(cr_a, cr_b, "session_date"),
            "finra_shortflow": _span(fin_a, fin_b, "obs_date"),
        },
        "modern_2000plus_rows": {
            "macro_modeA_2000_2023": _cnt_ge_2000(mac_a, "decision_date"),
            "macro_modeB_2024plus": int(mac_b.num_rows),
            "breadth_US_modeA_2000_2023": _cnt_ge_2000(us_a, "session_date"),
            "breadth_US_modeB_2024": int(us_b.num_rows),
            "breadth_CN_modeA_2000_2023": _cnt_ge_2000(cn_a, "session_date"),
            "breadth_CN_modeB_2024": int(cn_b.num_rows),
            "breadth_CRYPTO_modeA_2014_2023": int(cr_a.num_rows),
            "breadth_CRYPTO_modeB_2024": int(cr_b.num_rows),
            "finra_modeA_2018_2023": int(fin_a.num_rows),
            "finra_modeB_2024plus": int(fin_b.num_rows),
        },
        "y2k_causal_warmup_provenance": {
            "US": gate_us.get("y2k_causal_warmup_provenance"),
            "CN": gate_cn.get("y2k_causal_warmup_provenance"),
        },
        "tables": {
            "macro_curve_credit_cycle": gate_mac,
            "fm8_breadth_physics_US": gate_us,
            "fm8_breadth_physics_CN": gate_cn,
            "fm8_breadth_physics_CRYPTO": gate_cr,
            "finra_shortflow_market": gate_fin,
        },
    }
    safe_write_bytes(
        ov_a / "anti_noise_redundancy_gate_modeA.json",
        json.dumps(gate_summary, indent=2, allow_nan=False).encode("utf-8"),
        sealed,
        forbidden,
    )

    # Check disk budget & zero symlinks BEFORE sealing unified manifests
    disk_pre_man = compute_inode_disk_stats(sealed, source_inodes=raw_inodes)
    if disk_pre_man["n_symlinks"] != 0:
        raise RuntimeError(f"Zero-symlink violation: {list_symlinks(sealed)[:10]}")
    if disk_pre_man["newly_allocated_bytes"] > MAX_ADDED_PHYSICAL_BYTES:
        raise RuntimeError(
            f"Hard disk budget exceeded: {disk_pre_man['newly_allocated_gib']:.3f} GiB > 15.0 GiB"
        )

    # Part 3: Seal & verify BOTH unified manifests + original manifest regression check!
    print("[7/7] Sealing & verifying BOTH top-level unified SHA-256 manifests...", flush=True)
    t_s = time.perf_counter()
    p_ds1, p_ds2, ver1, ver2 = build_and_seal_unified_manifests(
        sealed,
        forbidden,
        century_audit=century_audit,
        holdout_audit=holdout_audit,
        extra_1m_audit=extra_1m_audit,
        fred_audit=fred_audit,
        gate_summary=gate_summary,
        disk_stats=disk_pre_man,
    )
    disk_after = compute_inode_disk_stats(sealed, source_inodes=raw_inodes)
    if disk_after["newly_allocated_bytes"] > MAX_ADDED_PHYSICAL_BYTES:
        raise RuntimeError(
            f"Hard disk budget exceeded: {disk_after['newly_allocated_gib']:.3f} GiB > 15.0 GiB"
        )

    # Verify all pre-existing sealed files remain bit-for-bit untouched!
    protected_after = {str(p): sha256_file(p) for p in protected_watch}
    if protected_before != protected_after:
        raise RuntimeError("CRITICAL: pre-existing sealed metadata file was mutated!")

    # Re-verify original Mode A (302) & Mode B (41) manifests via imported verifier!
    orig_ver_a = verify_sealed_manifest(
        sealed,
        sealed / "manifests/manifest_modeA_pre2024_sha256.json",
        expected_mode=DataMode.MODE_A_PRE2024,
    )
    orig_ver_b = verify_sealed_manifest(
        sealed,
        sealed / "manifests/manifest_modeB_2024plus_sha256.json",
        expected_mode=DataMode.MODE_B_LIVE_T0,
    )
    if not (orig_ver_a["ok"] and orig_ver_b["ok"]):
        raise RuntimeError(f"Original sealed manifest check FAILED: A={orig_ver_a} B={orig_ver_b}")

    free_after = shutil.disk_usage(sealed).free
    summary = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "manifest_seal_s": round(time.perf_counter() - t_s, 2),
        "disk_before": disk_before,
        "disk_after": disk_after,
        "free_before_gib": round(free_before / (1024**3), 2),
        "free_after_gib": round(free_after / (1024**3), 2),
        "symlinks_total": disk_after["n_symlinks"],
        "protected_files_untouched": True,
        "original_verify_only": {
            "mode_a_ok": orig_ver_a["ok"],
            "mode_a_entries": orig_ver_a["entries_checked"],
            "mode_b_ok": orig_ver_b["ok"],
            "mode_b_entries": orig_ver_b["entries_checked"],
        },
        "ds1_manifest": {
            "path": str(p_ds1),
            "sha256": sha256_file(p_ds1),
            "entries": ver1["entries_checked"],
            "parquets_checked": ver1["parquets_checked"],
            "ok": ver1["ok"],
        },
        "ds2_manifest": {
            "path": str(p_ds2),
            "sha256": sha256_file(p_ds2),
            "entries": ver2["entries_checked"],
            "parquets_checked": ver2["parquets_checked"],
            "ok": ver2["ok"],
        },
        "encyclopedia_ledger_rows": int(all_led.num_rows),
        "feature_counts": gate_summary["kept_counts"],
        "dropped_counts": gate_summary["dropped_counts"],
        "fsi_causal_vs_nfci_vr5_modeA": gate_mac["fsi_causal_vs_nfci_vr5_modeA"],
        "fred_harvest_ok": fred_audit["series_harvested_ok"],
        "moodys_modeB": fred_audit["moodys_baa_aaa_modeB"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


def rebuild_fm8_us_and_reseal_manifests(
    paths: RunPaths = DEFAULT_RUN_PATHS,
) -> dict[str, Any]:
    """Rebuild ONLY ``fm8_US`` overlay (Mode A & B) and re-seal ``DS1``/``DS2`` manifests.

    Leaves ``macro``, ``finra``, ``fm8_CN``, ``fm8_CRYPTO``, ``fred_harvest``,
    ``encyclopedia_repair_ledger.parquet``, and all pre-existing certified ``#2509`` files
    cryptographically bit-for-bit untouched.
    """
    t0 = time.perf_counter()
    forbidden = build_forbidden_source_roots(paths.base_dir)
    sealed = paths.sealed_root
    if not sealed.is_dir():
        raise FileNotFoundError(f"Sealed dataset root does not exist: {sealed}")
    assert_safe_output_path(sealed, forbidden)

    ov_a = sealed / "encyclopedia_overlays/modeA_pre2024"
    ov_b = sealed / "encyclopedia_overlays/modeB_2024plus"
    fred_b_dir = ov_b / "fred_harvest"
    protected_watch = [
        sealed / "README_SEAL.json",
        sealed / "manifests/manifest_modeA_pre2024_sha256.json",
        sealed / "manifests/manifest_modeB_2024plus_sha256.json",
        sealed / "manifests/manifest_source_readonly_proof_sha256.json",
        sealed / "manifests/large_stores_readonly_audit.json",
        sealed / "ledger/cell_repair_ledger.parquet",
        sealed / "ledger/encyclopedia_repair_ledger.parquet",
        sealed / "encyclopedia_overlays/external_modalities_inventory_readonly.json",
        sealed / "century_purified/century_forensic_audit.json",
        sealed / "holdout_2024_purified/holdout_2024_forensic_audit.json",
        fred_b_dir / "fred_harvest_audit.json",
        fred_b_dir / "moodys_baa_aaa_spread_pct_modeB.parquet",
        ov_a / "macro_curve_credit_cycle_encyclopedia.parquet",
        ov_b / "macro_curve_credit_cycle_encyclopedia.parquet",
        ov_a / "finra_shortflow_market_encyclopedia.parquet",
        ov_b / "finra_shortflow_market_encyclopedia.parquet",
        ov_a / "fm8_market_breadth_physics_encyclopedia_CN.parquet",
        ov_b / "fm8_market_breadth_physics_encyclopedia_CN.parquet",
        ov_a / "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
        ov_b / "fm8_market_breadth_physics_encyclopedia_CRYPTO.parquet",
    ]
    protected_before = {str(p): sha256_file(p) for p in protected_watch}

    century_audit = json.loads(
        (sealed / "century_purified/century_forensic_audit.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    holdout_audit = json.loads(
        (sealed / "holdout_2024_purified/holdout_2024_forensic_audit.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=_reject_json_nonfinite,
    )
    fred_audit = json.loads(
        (fred_b_dir / "fred_harvest_audit.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    prev_gate = json.loads(
        (ov_a / "anti_noise_redundancy_gate_modeA.json").read_text(encoding="utf-8"),
        parse_constant=_reject_json_nonfinite,
    )
    prev_ds1 = json.loads(
        (sealed / "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json").read_text(
            encoding="utf-8"
        ),
        parse_constant=_reject_json_nonfinite,
    )
    extra_1m_audit = {"total_rows": int(prev_ds1["extra_1m_rescued_rows"])}

    # Pre-Unit-D baseline inodes: raw hardlinked layers + certified #2509 sealed files
    unit_d_new_inodes = collect_dir_inodes([sealed / "encyclopedia_overlays"])
    for rel_new in (
        "ledger/encyclopedia_repair_ledger.parquet",
        "century_purified/century_forensic_audit.json",
        "holdout_2024_purified/holdout_2024_forensic_audit.json",
        "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json",
        "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json",
    ):
        fp_new = sealed / rel_new
        if fp_new.is_file():
            st_n = fp_new.lstat()
            unit_d_new_inodes.add((int(st_n.st_dev), int(st_n.st_ino)))
    raw_inodes = (
        collect_dir_inodes(
            [
                paths.v14_dir / "store/US/century",
                paths.v14_dir / "store/CN/century",
                paths.base_dir / "dataset_v11_holdout_2024_continuo",
                paths.base_dir / "dataset_v11_holdout_2024_moderno",
                paths.base_dir / "dataset_v11_holdout_2024_crypto",
                paths.clean_dir / "intraday_1m_rescued",
                sealed,
            ]
        )
        - unit_d_new_inodes
    )
    free_before = shutil.disk_usage(sealed).free

    print("[1/2] Rebuilding ONLY fm8_US breadth/microstructure/factor/#2512-physics...", flush=True)
    t_us = time.perf_counter()
    us_a, us_b, gate_us = build_fm8_breadth_physics_us(
        sealed,
        sealed / "century_purified/US",
        sealed / "holdout_2024_purified/continuo/US/precios_multiresolucion/1d/2024.parquet",
        fred_b_dir,
        base_dir=paths.base_dir,
    )
    safe_write_parquet(
        ov_a / "fm8_market_breadth_physics_encyclopedia_US.parquet", us_a, sealed, forbidden
    )
    safe_write_parquet(
        ov_b / "fm8_market_breadth_physics_encyclopedia_US.parquet", us_b, sealed, forbidden
    )
    print(
        f"  fm8_US rebuilt in {time.perf_counter() - t_us:.1f}s "
        f"({us_a.num_rows:,}+{us_b.num_rows:,} rows, "
        f"{gate_us['kept_features']} kept/{gate_us['dropped_features']} dropped)",
        flush=True,
    )

    tbls = dict(prev_gate["tables"])
    tbls["fm8_breadth_physics_US"] = gate_us
    kept_by_tbl = {k: int(v["kept_features"]) for k, v in tbls.items()}
    dropped_by_tbl = {k: int(v["dropped_features"]) for k, v in tbls.items()}
    distinct_names = sorted({d["feature"] for v in tbls.values() for d in v["kept_diagnostics"]})
    us_ge_2000 = int(
        pc.sum(
            pc.greater_equal(
                us_a["session_date"].cast(pa.large_string()),
                pa.scalar("2000-01-01", type=pa.large_string()),
            )
        ).as_py()
        or 0
    )
    date_spans = dict(prev_gate["date_spans"])
    date_spans["breadth_US"] = [
        str(us_a["session_date"][0].as_py()),
        str(us_b["session_date"][-1].as_py()),
    ]
    mod_rows = dict(prev_gate["modern_2000plus_rows"])
    mod_rows["breadth_US_modeA_2000_2023"] = us_ge_2000
    mod_rows["breadth_US_modeB_2024"] = int(us_b.num_rows)
    y2k_map = dict(prev_gate["y2k_causal_warmup_provenance"])
    y2k_map["US"] = gate_us.get("y2k_causal_warmup_provenance")

    gate_summary = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "gate_scope": "MODE_A_PRE2024_ONLY",
        "collinearity_threshold": COLLINEARITY_PRUNE_THRESH,
        "vr5_smooth_threshold": VR5_SMOOTH_FLAG_THRESH,
        "kept_counts": {
            **kept_by_tbl,
            "total_table_feature_columns_added": sum(kept_by_tbl.values()),
            "total_distinct_feature_names_across_tables": len(distinct_names),
        },
        "dropped_counts": {
            **dropped_by_tbl,
            "total_dropped": sum(dropped_by_tbl.values()),
        },
        "date_spans": date_spans,
        "modern_2000plus_rows": mod_rows,
        "y2k_causal_warmup_provenance": y2k_map,
        "tables": tbls,
    }
    safe_write_bytes(
        ov_a / "anti_noise_redundancy_gate_modeA.json",
        json.dumps(gate_summary, indent=2, allow_nan=False).encode("utf-8"),
        sealed,
        forbidden,
    )

    disk_pre_man = compute_inode_disk_stats(sealed, source_inodes=raw_inodes)
    if disk_pre_man["n_symlinks"] != 0:
        raise RuntimeError(f"Zero-symlink violation: {list_symlinks(sealed)[:10]}")
    if disk_pre_man["newly_allocated_bytes"] > MAX_ADDED_PHYSICAL_BYTES:
        raise RuntimeError(
            f"Hard disk budget exceeded: {disk_pre_man['newly_allocated_gib']:.3f} GiB > 15.0 GiB"
        )

    print("[2/2] Re-sealing & verifying BOTH top-level unified SHA-256 manifests...", flush=True)
    t_s = time.perf_counter()
    p_ds1, p_ds2, ver1, ver2 = build_and_seal_unified_manifests(
        sealed,
        forbidden,
        century_audit=century_audit,
        holdout_audit=holdout_audit,
        extra_1m_audit=extra_1m_audit,
        fred_audit=fred_audit,
        gate_summary=gate_summary,
        disk_stats=disk_pre_man,
    )
    protected_after = {str(p): sha256_file(p) for p in protected_watch}
    if protected_before != protected_after:
        diff_keys = [k for k in protected_before if protected_before[k] != protected_after[k]]
        raise RuntimeError(f"CRITICAL: protected untouched files mutated: {diff_keys}")

    orig_ver_a = verify_sealed_manifest(
        sealed,
        sealed / "manifests/manifest_modeA_pre2024_sha256.json",
        expected_mode=DataMode.MODE_A_PRE2024,
    )
    orig_ver_b = verify_sealed_manifest(
        sealed,
        sealed / "manifests/manifest_modeB_2024plus_sha256.json",
        expected_mode=DataMode.MODE_B_LIVE_T0,
    )
    if not (orig_ver_a["ok"] and orig_ver_b["ok"]):
        raise RuntimeError(f"Original sealed manifest check FAILED: A={orig_ver_a} B={orig_ver_b}")

    disk_after = compute_inode_disk_stats(sealed, source_inodes=raw_inodes)
    summary = {
        "schema_version": ENCYCLOPEDIA_SCHEMA_VERSION,
        "mode": "rebuild_fm8_us_only",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "manifest_seal_s": round(time.perf_counter() - t_s, 2),
        "free_before_gib": round(free_before / (1024**3), 2),
        "free_after_gib": round(shutil.disk_usage(sealed).free / (1024**3), 2),
        "disk_after": disk_after,
        "protected_files_verified_untouched": len(protected_watch),
        "original_verify_only": {
            "mode_a_ok": orig_ver_a["ok"],
            "mode_a_entries": orig_ver_a["entries_checked"],
            "mode_b_ok": orig_ver_b["ok"],
            "mode_b_entries": orig_ver_b["entries_checked"],
        },
        "ds1_manifest": {
            "path": str(p_ds1),
            "sha256": sha256_file(p_ds1),
            "entries": ver1["entries_checked"],
            "parquets_checked": ver1["parquets_checked"],
            "ok": ver1["ok"],
        },
        "ds2_manifest": {
            "path": str(p_ds2),
            "sha256": sha256_file(p_ds2),
            "entries": ver2["entries_checked"],
            "parquets_checked": ver2["parquets_checked"],
            "ok": ver2["ok"],
        },
        "us_y2k_warmup_provenance": y2k_map["US"],
        "feature_counts": gate_summary["kept_counts"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="V15 Autonomous 2-Dataset Encyclopedic Purification, Overlays & Manifest Sealer"
    )
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--sealed-root", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--skip-fred-harvest",
        action="store_true",
        help="Skip live public FRED Mode B network harvest (reuse existing offline if present).",
    )
    parser.add_argument(
        "--rebuild-fm8-us-only",
        action="store_true",
        help=(
            "Rebuild ONLY fm8_US overlay (A & B) and re-seal DS1/DS2 manifests "
            "(all other overlays untouched)."
        ),
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify BOTH unified top-level manifests + original Mode A/B manifests (read-only).",
    )
    args = parser.parse_args(argv)

    if args.verify_only:
        sroot = args.sealed_root
        v1 = verify_unified_manifest(
            sroot, sroot / "manifests/V15_DATASET_1_CENTURY_1926_HOY_manifest_sha256.json"
        )
        v2 = verify_unified_manifest(
            sroot, sroot / "manifests/V15_DATASET_2_MODERN_2000_HOY_manifest_sha256.json"
        )
        va = verify_sealed_manifest(
            sroot,
            sroot / "manifests/manifest_modeA_pre2024_sha256.json",
            expected_mode=DataMode.MODE_A_PRE2024,
        )
        vb = verify_sealed_manifest(
            sroot,
            sroot / "manifests/manifest_modeB_2024plus_sha256.json",
            expected_mode=DataMode.MODE_B_LIVE_T0,
        )
        out = {
            "ds1": v1,
            "ds2": v2,
            "orig_mode_a": va,
            "orig_mode_b": vb,
            "all_ok": bool(v1["ok"] and v2["ok"] and va["ok"] and vb["ok"]),
        }
        print(json.dumps(out, indent=2, allow_nan=False))
        return 0 if out["all_ok"] else 1

    paths = RunPaths(
        base_dir=args.base_dir,
        v14_dir=args.base_dir / "dataset_v14_complete",
        clean_dir=args.base_dir / "v15_clean_data_layer",
        hd_dir=args.base_dir / "v15_high_density_sources",
        sealed_root=args.sealed_root,
    )
    if args.rebuild_fm8_us_only:
        rebuild_fm8_us_and_reseal_manifests(paths)
        return 0
    run_complete_encyclopedia(paths, skip_fred_harvest=bool(args.skip_fred_harvest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
