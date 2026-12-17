"""V15 Tier A Full-Disk 1-Minute (`1m`) Intraday Rescue, FP64 Extractor & Pre-Training Bridge.

Rescues 100% of all ``1m`` intraday bar archives across the entire historical span without ever
duplicating raw files:

- ``1926–1991`` (US) & ``1990–2005`` (CN): honest ``[ERA_ABSENT] = -1`` / ``intraday_1m_avail = 0``
  structural bridge (ZERO synthetic or fabricated 1m bars before real intraday tape inception).
- ``1992–1999`` (US): ``626.4M`` previously unmaterialized 1-minute US bars (Mode A).
- ``2000–2023`` (US / CN / CRYPTO): ``3.18B+`` modern 1m bars (Mode A, strictly ``< 2024-01-01``).
- ``2024 -> HOY`` (CN / CRYPTO / live extensions): physically isolated Mode B (``modeB_live_t0/``).

Core engineering & mathematical guarantees:
1. **Strict Zero Afternoon Lookahead (``0.000e+00`` prefix invariance):** Every minute-level
   feature at minute ``m`` depends ONLY on bars ``0..m`` plus strictly lagged prior-session anchors
   (``prev_session_close`` and lagged 20-session same-minute TOD profile from ``[t-20, t-1]``).
2. **Native IEEE FP64 Neumaier & Welford Accumulation:** Compensated summation and online moments
   eliminate catastrophic cancellation across 390 / 241 / 1,440-minute sessions and preserve exact
   identities ``RS+ + RS- == RV_1m``, ``JV_1m = max(RV_1m - BV_1m, 0) >= 0``, and exact VWAP/TWAP.
   Storage precision boundary: market-session, checkpoint, and crypto-1m tables persist full IEEE
   FP64; per-asset session shards persist additive volatility identities (``rv_1m``, ``bv_1m``,
   ``jv_1m``, ``rs_pos``, ``rs_neg``, ``signed_jump``) in IEEE FP64 and auxiliary columns in FP32;
   daily lagged TOD profiles persist compact IEEE FP32 promoted to FP64 on read.
3. **Defense-in-Depth Bad-Tick & Exchange-Calendar Cleaning:** Causally detects and quarantines
   non-positive prices, OHLC violations, unsplit single-minute jumps ``|log_ret| > 0.50`` against
   last accepted close, duplicate/non-monotonic timestamps, sub-minute misaligned timestamps,
   malformed vendor bar-end timestamps, closed exchange holidays (``XNYS`` / ``XSHG``), US NYSE
   13:00 ET & 14:00 ET (``1992-11-27``, ``1992-12-24``) early-close late prints, and CN lunch-break
   violations (``11:31–13:00 CST`` strictly non-trading; ``09:30`` opening auction in slot 0).
4. **Hard Mode A / Mode B Physical & Temporal Isolation:** Mode A raises ``SealViolationError``
   fail-closed if ANY bar timestamp or availability timestamp is ``>= 2024-01-01T00:00:00Z``.
5. **Pre-Training Streaming Bridge (``V15Intraday1mPretrainFeeder``):** Compact columnar PyArrow /
   NumPy streaming iterator directly compatible with ``DatasetEraAdapter.ingest(...)`` and all 5
   V15 model families (``F1``–``F5``) across ``dataset_1926``, ``dataset_2000`` (Mode A), and
   ``MODE_B_LIVE_T0``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, IntFlag
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

try:
    import duckdb as _duckdb
except ImportError:  # pragma: no cover
    _duckdb = None

try:
    import exchange_calendars as _xcals
except ImportError:  # pragma: no cover
    _xcals = None

from mars_titan.v15.contracts.asset_uid import (
    UNKNOWN_LISTING_DATE_TOKEN,
    AssetDescriptor,
    AssetRegistryV15,
    build_canonical_asset_descriptor,
    build_crypto_asset_descriptor,
    build_equity_asset_descriptor,
    discover_binance_um_perp_only_symbols,
)
from mars_titan.v15.contracts.paths import (
    resolve_state_root,
    resolve_sublayer_root,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)

if TYPE_CHECKING:
    from mars_titan.v15.families.dataset_era_adapter import DatasetEra

# Canonical 8-stream modality layout matching DatasetEraAdapter (avoids eager torch import!)
_CANONICAL_N_STREAMS: int = 8
_INTRADAY_STREAM_IDX: int = 2
_MODERN_2000_START_TS_NS: int = 946_684_800_000_000_000  # 2000-01-01T00:00:00Z
_CRYPTO_2017_START_TS_NS: int = 1_483_228_800_000_000_000  # 2017-01-01T00:00:00Z
_INTRADAY_1992_START_TS_NS: int = 694_224_000_000_000_000  # 1992-01-01T00:00:00Z
_CN_INTRADAY_2006_START_TS_NS: int = 1_136_073_600_000_000_000  # 2006-01-01T00:00:00Z

# Strictly named mode aliases ONLY (NEVER numeric "0"/"1" so unrelated IntEnums like EraTag.FRESH
# are rejected fail-closed!).
_DATA_MODE_NAME_ALIASES: dict[str, DataMode] = {
    "mode_a_pre2024": DataMode.MODE_A_PRE2024,
    "modea_pre2024": DataMode.MODE_A_PRE2024,
    "mode_a": DataMode.MODE_A_PRE2024,
    "pre2024": DataMode.MODE_A_PRE2024,
    "research_historical": DataMode.MODE_A_PRE2024,
    "mode_b_live_t0": DataMode.MODE_B_LIVE_T0,
    "modeb_live_t0": DataMode.MODE_B_LIVE_T0,
    "mode_b": DataMode.MODE_B_LIVE_T0,
    "live_t0": DataMode.MODE_B_LIVE_T0,
    "live_production": DataMode.MODE_B_LIVE_T0,
}


def _allowed_adapter_data_mode_class() -> type | None:
    """Return the official ``families.dataset_era_adapter.DataMode`` class if importable."""
    try:
        from mars_titan.v15.families.dataset_era_adapter import DataMode as _AdapterDataMode

        return _AdapterDataMode
    except ImportError:
        return None


def _normalize_data_mode(value: Any) -> DataMode:
    """Fail-closed DataMode normalizer accepting ONLY official DataMode classes or canonical str.

    Rejects unrelated foreign Enum subclasses (even if they declare a member named ``MODE_B``)
    and rejects numeric/bool inputs (P1-8).
    """
    if isinstance(value, DataMode):
        return value
    if isinstance(value, Enum):
        adapter_cls = _allowed_adapter_data_mode_class()
        if adapter_cls is None or not isinstance(value, adapter_cls):
            raise ValueError(
                f"Unsupported foreign Enum {type(value).__module__}.{type(value).__qualname__}"
                f"({value!r}); pass contracts.types.DataMode, "
                "families.dataset_era_adapter.DataMode, or canonical str"
            )
        name_norm = str(value.name).strip().lower()
        if name_norm in _DATA_MODE_NAME_ALIASES:
            return _DATA_MODE_NAME_ALIASES[name_norm]
        if isinstance(value.value, str):
            val_norm = value.value.strip().lower()
            if val_norm in _DATA_MODE_NAME_ALIASES:
                return _DATA_MODE_NAME_ALIASES[val_norm]
        raise ValueError(f"Unsupported DataMode member {value!r}")
    if not isinstance(value, str):
        raise ValueError(
            f"Unsupported non-string data_mode {value!r}; pass DataMode or canonical string"
        )
    norm = value.strip().lower()
    if norm not in _DATA_MODE_NAME_ALIASES:
        raise ValueError(
            f"Unsupported data_mode {value!r}; expected MODE_A_PRE2024 or MODE_B_LIVE_T0"
        )
    return _DATA_MODE_NAME_ALIASES[norm]


def _normalize_dataset_era(value: Any) -> Any:
    """Normalize dataset_era to DatasetEra enum when families is importable, else canonical str."""
    try:
        from mars_titan.v15.families.dataset_era_adapter import parse_dataset_era

        return parse_dataset_era(value)
    except ImportError:
        s = str(value.value if hasattr(value, "value") else value).strip().lower()
        if s in ("dataset_1926", "1926"):
            return "dataset_1926"
        if s in ("dataset_2000", "2000"):
            return "dataset_2000"
        raise ValueError(f"Unsupported dataset_era {value!r}") from None


# ---------------------------------------------------------------------------
# Constants, Exchange Calendars & Disk Safety Thresholds
# ---------------------------------------------------------------------------

SEAL_DATE_ISO: str = "2024-01-01"
SEAL_EPOCH_DAY: int = 19_723  # 2024-01-01 days since 1970-01-01
DEV_END_DATE_ISO: str = "2020-12-31"
DEV_END_EPOCH_DAY: int = 18_627  # 2020-12-31 days since 1970-01-01 (Discovery DEV seal)
RESERVE_START_DATE_ISO: str = "2006-01-01"
RESERVE_END_DATE_ISO: str = "2009-12-31"
RESERVE_START_EPOCH_DAY: int = 13_149  # 2006-01-01 days since 1970-01-01
RESERVE_END_EPOCH_DAY: int = 14_609  # 2009-12-31 days since 1970-01-01
US_1M_START_DATE_ISO: str = "1992-01-02"
CN_1M_START_DATE_ISO: str = "2006-01-04"
CRYPTO_1M_START_DATE_ISO: str = "2017-01-01"

_EPOCH_DATE: dt.date = dt.date(1970, 1, 1)
_NS_PER_MIN: int = 60_000_000_000
_NS_PER_DAY: int = 86_400_000_000_000
_BAR_CLOSE_OFFSET_NS: int = 60_000_000_000  # exact bar completion = bar_start + 60s (no -1ns hack)

_HALF_PI: float = 0.5 * math.pi  # (E[|Z|])^-2 = pi/2 for Bipower Variation
_PK_INV_DENOM: float = 1.0 / (4.0 * math.log(2.0))
_GK_COEFF: float = 2.0 * math.log(2.0) - 1.0

DEFAULT_STATE_ROOT: Path = Path(os.environ.get("MARS_TITAN_STATE_ROOT", str(resolve_state_root())))
_DEFAULT_REPO_ROOT: Path = Path(__file__).resolve().parents[4]
DEFAULT_WORKSPACE_ROOT: Path = Path(
    os.environ.get("MARS_TITAN_WORKSPACE_ROOT", str(_DEFAULT_REPO_ROOT))
)
DEFAULT_RESCUE_OUT_ROOT: Path = (
    resolve_sublayer_root("v15_clean_data_layer") / "intraday_1m_rescued"
)

# Hard disk-protection invariants (live DGX campaign shares /)
HARD_MAX_WRITTEN_BYTES: int = 450 * 1024 * 1024  # strict < 450 MiB ceiling
SOFT_CAP_WRITTEN_BYTES: int = 410 * 1024 * 1024  # graceful cap margin
MIN_ROOT_FREE_BYTES: int = 14 * 1024 * 1024 * 1024  # abort/cap if / < 14 GiB

# Exact 52 NYSE/Nasdaq 13:00 ET half-days for 2000–2023 (cross-checked against XNYS & lake counts)
US_NYSE_HALF_DAYS_2000_2023: frozenset[str] = frozenset(
    {
        "2000-07-03", "2000-11-24", "2001-07-03", "2001-11-23", "2001-12-24", "2002-07-05",
        "2002-11-29", "2002-12-24", "2003-07-03", "2003-11-28", "2003-12-24", "2003-12-26",
        "2004-11-26", "2005-11-25", "2006-07-03", "2006-11-24", "2007-07-03", "2007-11-23",
        "2007-12-24", "2008-07-03", "2008-11-28", "2008-12-24", "2009-11-27", "2009-12-24",
        "2010-11-26", "2011-11-25", "2012-07-03", "2012-11-23", "2012-12-24", "2013-07-03",
        "2013-11-29", "2013-12-24", "2014-07-03", "2014-11-28", "2014-12-24", "2015-11-27",
        "2015-12-24", "2016-11-25", "2017-07-03", "2017-11-24", "2018-07-03", "2018-11-23",
        "2018-12-24", "2019-07-03", "2019-11-29", "2019-12-24", "2020-11-27", "2020-12-24",
        "2021-11-26", "2022-11-25", "2023-07-03", "2023-11-24",
    }
)  # fmt: skip

# 15 empirically verified NYSE 13:00 ET half-days in the 1992–1999 US 1m lake
US_NYSE_HALF_DAYS_1992_1999: frozenset[str] = frozenset(
    {
        "1993-11-26", "1994-11-25", "1995-07-03", "1995-11-24", "1996-07-05",
        "1996-11-29", "1996-12-24", "1997-07-03", "1997-11-28", "1997-12-24",
        "1997-12-26", "1998-11-27", "1998-12-24", "1999-11-26", "1999-12-31",
    }
)  # fmt: skip

# Mode B (2024–2026) NYSE 13:00 ET scheduled half-days
US_NYSE_HALF_DAYS_2024_2026: frozenset[str] = frozenset(
    {
        "2024-07-03", "2024-11-29", "2024-12-24",
        "2025-07-03", "2025-11-28", "2025-12-24",
        "2026-11-27", "2026-12-24",
    }
)  # fmt: skip

# Exact 2 NYSE 14:00 ET early closes in 1992 (verified directly against XNYS rules)
US_NYSE_EARLY_CLOSES_1400_ET: frozenset[str] = frozenset({"1992-11-27", "1992-12-24"})

US_NYSE_HALF_DAYS_ALL: frozenset[str] = (
    US_NYSE_HALF_DAYS_1992_1999 | US_NYSE_HALF_DAYS_2000_2023 | US_NYSE_HALF_DAYS_2024_2026
)
US_NYSE_EARLY_CLOSES_ALL: frozenset[str] = US_NYSE_HALF_DAYS_ALL | US_NYSE_EARLY_CLOSES_1400_ET

# Canonical intraday clock bounds (local exchange minutes from midnight)
US_OPEN_MIN: int = 570  # 09:30 ET (bar-start)
US_CLOSE_LAST_MIN: int = 959  # 15:59 ET bar closes at 16:00 ET
US_EARLY_1400_LAST_MIN: int = 839  # 13:59 ET bar closes at 14:00 ET (1992-11-27, 1992-12-24)
US_HALF_DAY_LAST_MIN: int = 779  # 12:59 ET bar closes at 13:00 ET
US_REGULAR_SLOTS: int = 390
US_EARLY_1400_SLOTS: int = 270
US_HALF_DAY_SLOTS: int = 210

# CN A-shares (SSE/SZSE, UTC+8, BAR_END stamps):
#   slot 0       = 09:30 CST (lm=570): opening call auction (explicitly separated from 09:31!)
#   slots 1..120 = 09:31..11:30 CST (lm=571..690): morning continuous trading (120 bars)
#   lm 691..779  = 11:31..12:59 CST: strictly forbidden lunch break (CN_LUNCH_BREAK_VIOLATION)
#   lm 780       = 13:00 CST: non-continuous lunch reopen boundary (OUTSIDE_EXCHANGE_SESSION)
#   slots 121..240 = 13:01..15:00 CST (lm=781..900): afternoon continuous trading (120 bars)
CN_AUCTION_MIN: int = 570  # 09:30 CST opening auction bar -> slot 0
CN_AM_START_MIN: int = 570  # 09:30 CST (auction)
CN_AM_CONT_START_MIN: int = 571  # 09:31 CST (first AM continuous bar -> slot 1)
CN_AM_END_MIN: int = 690  # 11:30 CST (bar-end -> slot 120)
CN_LUNCH_START_MIN: int = 691  # 11:31 CST (strictly forbidden lunch gap)
CN_LUNCH_END_MIN: int = 779  # 12:59 CST (strictly forbidden lunch gap)
CN_PM_START_MIN: int = 781  # 13:01 CST (first PM continuous bar -> slot 121; 13:00 excluded!)
CN_PM_END_MIN: int = 900  # 15:00 CST (bar-end -> slot 240)
CN_REGULAR_SLOTS: int = 241  # 1 auction slot (0) + 120 AM (1..120) + 120 PM (121..240)

CRYPTO_REGULAR_SLOTS: int = 1440  # 00:00..23:59 UTC

# Canonical causal checkpoints (RTH slot index upper bound, inclusive, strictly <= checkpoint!)
MARKET_CHECKPOINT_SLOTS: dict[str, tuple[tuple[str, int], ...]] = {
    "US": (
        ("open_5m", 4),
        ("open_15m", 14),
        ("open_30m", 29),
        ("m60", 59),
        ("m120", 119),
        ("m180", 179),
        ("half_close_210", 209),
        ("early_close_270", 269),
        ("m300", 299),
        ("close", 389),
    ),
    "CN": (
        ("open_5m", 5),  # 09:35 CST (auction + first 5 continuous minutes)
        ("open_15m", 15),  # 09:45 CST
        ("open_30m", 30),  # 10:00 CST
        ("m60", 60),  # 10:30 CST
        ("am_close_120", 120),  # 11:30 CST
        ("pm_m30_150", 150),  # 13:30 CST
        ("pm_m60_180", 180),  # 14:00 CST
        ("close", 240),  # 15:00 CST
    ),
    "CRYPTO": (
        ("m5", 4),
        ("m15", 14),
        ("m30", 29),
        ("h1", 59),
        ("h4", 239),
        ("h8", 479),
        ("h12", 719),
        ("h18", 1079),
        ("close_24h", 1439),
    ),
}

CAUSAL_1M_FEATURE_NAMES: tuple[str, ...] = (
    "r_1m",
    "vwap_prefix",
    "twap_prefix",
    "vol_ratio_causal",
    "cum_vol_ratio_causal",
    "rv_1m",
    "bv_1m",
    "jv_1m",
    "rs_pos",
    "rs_neg",
    "signed_jump",
    "rskew_1m",
    "rkurt_1m",
    "roll_spread_1m",
    "ofi_1m",
    "kyle_lambda_1m",
    "amihud_1m",
    "pk_1m",
    "gk_1m",
    "rs_1m",
    "open_5m_ret",
    "open_15m_ret",
    "open_30m_ret",
    "close_15m_ret",
    "close_30m_ret",
    "running_high_min_idx",
    "running_low_min_idx",
    "running_dd_from_high",
    "vwap_zscore",
    "gap_fill_ratio",
    "rv_5m",
    "rv_15m",
    "rv_30m",
    "rv_1h",
    "rv_4h",
    "rough_vol_h_1m",
)

PER_ASSET_SESSION_FEATURE_COLS: tuple[str, ...] = (
    "rv_1m",
    "bv_1m",
    "jv_1m",
    "rs_pos",
    "rs_neg",
    "signed_jump",
    "rskew_1m",
    "rkurt_1m",
    "roll_spread_1m",
    "ofi_1m",
    "kyle_lambda_1m",
    "amihud_1m",
    "pk_1m",
    "gk_1m",
    "rs_1m",
    "open_5m_ret",
    "open_15m_ret",
    "open_30m_ret",
    "close_15m_ret",
    "close_30m_ret",
    "running_high_min_idx",
    "running_low_min_idx",
    "max_dd_from_high",
    "vwap_zscore_close",
    "gap_fill_ratio",
    "rv_5m",
    "rv_15m",
    "rv_30m",
    "rv_1h",
    "rv_4h",
    "rough_vol_h_1m",
    "vwap_rel_close",
)

# ---------------------------------------------------------------------------
# Exceptions & Bitmask Flags
# ---------------------------------------------------------------------------


class DiskSafetyError(RuntimeError):
    """Raised when disk free space drops below 14 GiB or written bytes exceed 450 MiB."""


class BadTickFlag(IntFlag):
    """Bitmask flags emitted by the strictly causal 1-minute bar cleaner."""

    NONE = 0
    NON_POSITIVE_PRICE = 1 << 0
    OHLC_VIOLATION = 1 << 1
    EXTREME_UNSPLIT_JUMP = 1 << 2
    DUPLICATE_OR_NON_MONOTONIC_TS = 1 << 3
    ZERO_VOLUME_OR_HALT = 1 << 4
    OUTSIDE_EXCHANGE_SESSION = 1 << 5
    AFTER_HALF_DAY_CLOSE = 1 << 6
    CN_LUNCH_BREAK_VIOLATION = 1 << 7
    MODE_A_SEAL_VIOLATION = 1 << 8
    MISALIGNED_TIMESTAMP = 1 << 9
    MALFORMED_BAR_END_TS = 1 << 10


_HARD_QUARANTINE_MASK: int = int(
    BadTickFlag.NON_POSITIVE_PRICE
    | BadTickFlag.OHLC_VIOLATION
    | BadTickFlag.EXTREME_UNSPLIT_JUMP
    | BadTickFlag.DUPLICATE_OR_NON_MONOTONIC_TS
    | BadTickFlag.OUTSIDE_EXCHANGE_SESSION
    | BadTickFlag.AFTER_HALF_DAY_CLOSE
    | BadTickFlag.CN_LUNCH_BREAK_VIOLATION
    | BadTickFlag.MODE_A_SEAL_VIOLATION
    | BadTickFlag.MISALIGNED_TIMESTAMP
    | BadTickFlag.MALFORMED_BAR_END_TS
)


# ---------------------------------------------------------------------------
# Disk Safety & Atomic I/O Helpers
# ---------------------------------------------------------------------------


def check_disk_safety(
    out_root: Path,
    *,
    planned_extra_bytes: int = 0,
    min_free_bytes: int = MIN_ROOT_FREE_BYTES,
    max_written_bytes: int = HARD_MAX_WRITTEN_BYTES,
) -> dict[str, Any]:
    """Enforce both `/` free-space floor (>= 14 GiB) and rescued-layer budget (< 450 MiB)."""
    usage = shutil.disk_usage("/")
    free_b = int(usage.free)
    written_b = 0
    if out_root.exists():
        for p in out_root.rglob("*"):
            if p.is_file():
                try:
                    written_b += int(p.stat().st_size)
                except OSError:
                    pass
    projected_b = written_b + max(0, int(planned_extra_bytes))
    if free_b - max(0, int(planned_extra_bytes)) < min_free_bytes:
        raise DiskSafetyError(
            f"Disk free safety abort: / free={free_b / (1024**3):.2f} GiB, "
            f"min required={min_free_bytes / (1024**3):.2f} GiB"
        )
    if projected_b >= max_written_bytes:
        raise DiskSafetyError(
            f"Rescued layer size cap exceeded: projected={projected_b / (1024**2):.2f} MiB "
            f">= limit {max_written_bytes / (1024**2):.2f} MiB"
        )
    return {
        "root_free_bytes": free_b,
        "root_free_gib": round(free_b / (1024**3), 3),
        "written_bytes": written_b,
        "written_mib": round(written_b / (1024**2), 3),
        "budget_limit_mib": round(max_written_bytes / (1024**2), 3),
    }


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_bytes):
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant forbidden: {token!r}")


def _fsync_dir_best_effort(directory: Path) -> None:
    try:
        dir_fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def write_parquet_zstd_atomic(
    table: pa.Table | pd.DataFrame,
    dst: Path,
    *,
    out_root: Path | None = None,
    compression_level: int = 9,
    use_byte_stream_split: bool = True,
    min_free_bytes: int = MIN_ROOT_FREE_BYTES,
    max_written_bytes: int = HARD_MAX_WRITTEN_BYTES,
) -> tuple[str, int]:
    """Atomically write compact zstd-compressed Parquet with disk-safety checks."""
    if out_root is not None:
        check_disk_safety(
            out_root,
            min_free_bytes=min_free_bytes,
            max_written_bytes=max_written_bytes,
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    pa_tbl = (
        table if isinstance(table, pa.Table) else pa.Table.from_pandas(table, preserve_index=False)
    )
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        if use_byte_stream_split:
            float_cols = [f.name for f in pa_tbl.schema if pa.types.is_floating(f.type)]
            dict_cols = [f.name for f in pa_tbl.schema if not pa.types.is_floating(f.type)]
            bss_arg: Any = float_cols if float_cols else False
            dict_arg: Any = dict_cols if dict_cols else False
        else:
            bss_arg = False
            dict_arg = True
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            pq.write_table(
                pa_tbl,
                fh,
                compression="zstd",
                compression_level=compression_level,
                use_dictionary=dict_arg,
                use_byte_stream_split=bss_arg,
                data_page_size=256 * 1024,
            )
            fh.flush()
            os.fsync(fh.fileno())
        sz = int(tmp.stat().st_size)
        if out_root is not None:
            # Verify final committed size accurately (tmp is already inside out_root if dst is!)
            existing_sz = int(dst.stat().st_size) if dst.exists() else 0
            try:
                tmp_in_root = tmp.resolve().is_relative_to(out_root.resolve())
            except OSError:
                tmp_in_root = False
            free_b = int(shutil.disk_usage("/").free)
            if free_b < min_free_bytes:
                raise DiskSafetyError(
                    f"Disk free safety abort: / free={free_b / (1024**3):.2f} GiB, "
                    f"min required={min_free_bytes / (1024**3):.2f} GiB"
                )
            cur_written = 0
            if out_root.exists():
                for p in out_root.rglob("*"):
                    if p.is_file():
                        try:
                            cur_written += int(p.stat().st_size)
                        except OSError:
                            pass
            committed_b = (
                (cur_written - existing_sz) if tmp_in_root else (cur_written + sz - existing_sz)
            )
            if committed_b >= max_written_bytes:
                raise DiskSafetyError(
                    f"Rescued layer size cap exceeded: committed={committed_b / (1024**2):.2f} "
                    f"MiB >= limit {max_written_bytes / (1024**2):.2f} MiB"
                )
        digest = sha256_file(tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(dst.parent)
    return digest, sz


def write_json_atomic(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    data = (
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=str,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    digest = hashlib.sha256(data).hexdigest()
    try:
        fd = os.open(tmp, flags, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir_best_effort(path.parent)
    return digest


# ---------------------------------------------------------------------------
# 1. Exchange Calendars & Fast DST-Aware Lookup Tables
# ---------------------------------------------------------------------------


def iso_to_epoch_day(date_iso: str) -> int:
    return (dt.date.fromisoformat(str(date_iso)[:10]) - _EPOCH_DATE).days


def epoch_day_to_iso(epoch_day: int) -> str:
    return (_EPOCH_DATE + dt.timedelta(days=int(epoch_day))).isoformat()


def market_from_str(market: str | MarketId | int) -> str:
    if isinstance(market, MarketId):
        if market == MarketId.US:
            return "US"
        if market == MarketId.CN:
            return "CN"
        return "CRYPTO"
    if isinstance(market, int) and not isinstance(market, bool):
        return market_from_str(MarketId(market))
    s = str(market).strip().upper()
    if s in {"US", "US_EQ"}:
        return "US"
    if s in {"CN", "CN_A"}:
        return "CN"
    if s in {"CRYPTO", "CRYPTO_24X7"}:
        return "CRYPTO"
    raise ValueError(f"Unsupported market {market!r}; expected US, CN, or CRYPTO")


def market_to_id(market: str) -> MarketId:
    m = market_from_str(market)
    if m == "US":
        return MarketId.US
    if m == "CN":
        return MarketId.CN
    return MarketId.CRYPTO


def market_default_instrument(market: str) -> InstrumentType:
    m = market_from_str(market)
    if m == "US":
        return InstrumentType.SINGLE_STOCK_US
    if m == "CN":
        return InstrumentType.SINGLE_STOCK_CN
    return InstrumentType.CRYPTO_SPOT


_NY_TZ = ZoneInfo("America/New_York")
_SH_TZ = ZoneInfo("Asia/Shanghai")
_LUT_BASE_DAY: int = iso_to_epoch_day("1925-01-01")
_LUT_END_DAY: int = iso_to_epoch_day("2035-12-31")
_CN_POST_DST_EPOCH_DAY: int = iso_to_epoch_day("1992-01-01")
_LUT_LEN: int = _LUT_END_DAY - _LUT_BASE_DAY + 1

_NY_UTC_OFFSET_LUT: np.ndarray | None = None
_CN_UTC_OFFSET_LUT: np.ndarray | None = None
_US_HALF_DAY_EPOCH_SET: frozenset[int] = frozenset(
    iso_to_epoch_day(d) for d in US_NYSE_HALF_DAYS_ALL
)
_US_EARLY_1400_EPOCH_SET: frozenset[int] = frozenset(
    iso_to_epoch_day(d) for d in US_NYSE_EARLY_CLOSES_1400_ET
)
_US_HALF_DAY_LUT: np.ndarray | None = None
_US_OPEN_DAY_LUT: np.ndarray | None = None
_US_CLOSE_MIN_LUT: np.ndarray | None = None
_CN_OPEN_DAY_LUT: np.ndarray | None = None

# Exact 9 SSE launch trading days in December 1990 (before XSHG 1991 start in exchange_calendars)
_CN_1990_LAUNCH_DATES: tuple[str, ...] = (
    "1990-12-19",
    "1990-12-20",
    "1990-12-21",
    "1990-12-24",
    "1990-12-25",
    "1990-12-26",
    "1990-12-27",
    "1990-12-28",
    "1990-12-31",
)


def _ensure_calendar_luts() -> tuple[np.ndarray, np.ndarray]:
    """Initialize cached DST (NY & Shanghai), XNYS/XSHG open-day, and exact US early-close LUTs.

    Fails closed (``RuntimeError``) if ``exchange_calendars`` is unavailable (P1-2: never open
    weekday exchange holidays via a degraded weekday fallback!).
    """
    global _NY_UTC_OFFSET_LUT, _CN_UTC_OFFSET_LUT, _US_HALF_DAY_LUT, _US_OPEN_DAY_LUT
    global _US_CLOSE_MIN_LUT, _CN_OPEN_DAY_LUT
    if (
        _NY_UTC_OFFSET_LUT is None
        or _CN_UTC_OFFSET_LUT is None
        or _US_HALF_DAY_LUT is None
        or _US_OPEN_DAY_LUT is None
        or _CN_OPEN_DAY_LUT is None
    ):
        if _xcals is None:
            raise RuntimeError(
                "exchange_calendars is required for verified XNYS/XSHG exchange calendars; "
                "refusing degraded weekday fallback that treats weekday holidays as open (P1-2)"
            )
        offs = np.empty(_LUT_LEN, dtype=np.int32)
        cn_offs = np.empty(_LUT_LEN, dtype=np.int32)
        half = np.zeros(_LUT_LEN, dtype=np.bool_)
        us_open = np.zeros(_LUT_LEN, dtype=np.bool_)
        us_close = np.zeros(_LUT_LEN, dtype=np.int32)
        cn_open = np.zeros(_LUT_LEN, dtype=np.bool_)

        base = dt.date(1925, 1, 1)
        for i in range(_LUT_LEN):
            d = base + dt.timedelta(days=i)
            noon = dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=_NY_TZ)
            off = noon.utcoffset()
            offs[i] = int(off.total_seconds() // 60) if off is not None else -300
            if d.year >= 1992:
                # China permanently abolished DST after 1991-09-15 (fixed UTC+8 since 1992)
                cn_offs[i] = 480
            else:
                sh_noon = dt.datetime(d.year, d.month, d.day, 12, 0, tzinfo=_SH_TZ)
                sh_off = sh_noon.utcoffset()
                cn_offs[i] = int(sh_off.total_seconds() // 60) if sh_off is not None else 480
            ed = _LUT_BASE_DAY + i
            if ed in _US_HALF_DAY_EPOCH_SET or ed in _US_EARLY_1400_EPOCH_SET:
                half[i] = True

        xnys = _xcals.get_calendar("XNYS", start="1926-01-01", end="2030-12-31")
        for sess in xnys.sessions:
            ed = (sess.date() - _EPOCH_DATE).days
            pos = ed - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN:
                us_open[pos] = True
                us_close[pos] = 960  # default 16:00 ET
        for ec_sess in xnys.early_closes:
            ed = (ec_sess.date() - _EPOCH_DATE).days
            pos = ed - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN:
                c_et = xnys.session_close(ec_sess).tz_convert("America/New_York")
                c_min = int(c_et.hour) * 60 + int(c_et.minute)
                us_close[pos] = c_min
                if c_min < 960:
                    half[pos] = True

        xshg_probe = _xcals.get_calendar("XSHG")
        xshg_bmax = xshg_probe.bound_max()
        xshg_end = (
            min("2030-12-31", str(xshg_bmax.date())) if xshg_bmax is not None else "2030-12-31"
        )
        xshg = _xcals.get_calendar("XSHG", start="1991-01-01", end=xshg_end)
        for sess in xshg.sessions:
            ed = (sess.date() - _EPOCH_DATE).days
            pos = ed - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN:
                cn_open[pos] = True
        for d_iso in _CN_1990_LAUNCH_DATES:
            pos = iso_to_epoch_day(d_iso) - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN:
                cn_open[pos] = True

        # Ensure explicit known 1992-2026 early-close tables are always honored
        for ed in _US_HALF_DAY_EPOCH_SET:
            pos = ed - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN and us_open[pos]:
                us_close[pos] = 780
                half[pos] = True
        for ed in _US_EARLY_1400_EPOCH_SET:
            pos = ed - _LUT_BASE_DAY
            if 0 <= pos < _LUT_LEN and us_open[pos]:
                us_close[pos] = 840
                half[pos] = True

        _NY_UTC_OFFSET_LUT = offs
        _CN_UTC_OFFSET_LUT = cn_offs
        _US_HALF_DAY_LUT = half
        _US_OPEN_DAY_LUT = us_open
        _US_CLOSE_MIN_LUT = us_close
        _CN_OPEN_DAY_LUT = cn_open
    return _NY_UTC_OFFSET_LUT, _US_HALF_DAY_LUT


def get_utc_offset_minutes(market: str, epoch_days: np.ndarray) -> np.ndarray:
    """Return exact IANA DST-aware UTC offset in minutes for every epoch_day (NY & Shanghai)."""
    mkt = market_from_str(market)
    days = np.asarray(epoch_days, dtype=np.int64)
    if mkt == "CRYPTO":
        return np.zeros(days.shape, dtype=np.int32)
    if mkt == "CN":
        if days.size == 0 or int(days.min()) >= _CN_POST_DST_EPOCH_DAY:
            return np.full(days.shape, 480, dtype=np.int32)
        _ensure_calendar_luts()
        if _CN_UTC_OFFSET_LUT is None:
            raise RuntimeError("CN UTC offset calendar LUT failed to initialize")
        idx = days - _LUT_BASE_DAY
        if np.any((idx < 0) | (idx >= _LUT_LEN)):
            out = np.empty(days.shape, dtype=np.int32)
            for pos, d_val in np.ndenumerate(days):
                d_obj = _EPOCH_DATE + dt.timedelta(days=int(d_val))
                off = dt.datetime(
                    d_obj.year, d_obj.month, d_obj.day, 12, 0, tzinfo=_SH_TZ
                ).utcoffset()
                out[pos] = int(off.total_seconds() // 60) if off is not None else 480
            return out
        return _CN_UTC_OFFSET_LUT[idx]
    ny_lut, _ = _ensure_calendar_luts()
    idx = days - _LUT_BASE_DAY
    if np.any((idx < 0) | (idx >= _LUT_LEN)):
        out = np.empty(days.shape, dtype=np.int32)
        for pos, d_val in np.ndenumerate(days):
            d_obj = _EPOCH_DATE + dt.timedelta(days=int(d_val))
            off = dt.datetime(d_obj.year, d_obj.month, d_obj.day, 12, 0, tzinfo=_NY_TZ).utcoffset()
            out[pos] = int(off.total_seconds() // 60) if off is not None else -300
        return out
    return ny_lut[idx]


def is_exchange_open_day(market: str, epoch_days: np.ndarray) -> np.ndarray:
    """Return True iff the exchange (XNYS / XSHG / 24x7 Crypto) had a scheduled session."""
    mkt = market_from_str(market)
    days = np.asarray(epoch_days, dtype=np.int64)
    if mkt == "CRYPTO":
        return np.ones(days.shape, dtype=np.bool_)
    _ensure_calendar_luts()
    lut = _US_OPEN_DAY_LUT if mkt == "US" else _CN_OPEN_DAY_LUT
    if lut is None:
        raise RuntimeError(f"{mkt} open-day calendar LUT failed to initialize")
    idx = days - _LUT_BASE_DAY
    in_b = (idx >= 0) & (idx < _LUT_LEN)
    out = np.zeros(days.shape, dtype=np.bool_)
    out[in_b] = lut[idx[in_b]]
    return out


def get_exchange_open_days(market: str, start_epoch_day: int, end_epoch_day: int) -> list[int]:
    """Return sorted verified exchange open epoch-days in ``[start_epoch_day, end_epoch_day]``."""
    if end_epoch_day < start_epoch_day:
        return []
    span = np.arange(int(start_epoch_day), int(end_epoch_day) + 1, dtype=np.int64)
    open_mask = is_exchange_open_day(market, span)
    return [int(d) for d in span[open_mask]]


def us_session_close_local_min(epoch_days: np.ndarray) -> np.ndarray:
    """Return exact US NYSE close minute-of-day (960=16:00, 840=14:00, 780=13:00, 0=closed)."""
    days = np.asarray(epoch_days, dtype=np.int64)
    _ensure_calendar_luts()
    if _US_CLOSE_MIN_LUT is None:
        raise RuntimeError("US close-minute calendar LUT failed to initialize")
    idx = days - _LUT_BASE_DAY
    in_b = (idx >= 0) & (idx < _LUT_LEN)
    out = np.zeros(days.shape, dtype=np.int32)
    out[in_b] = _US_CLOSE_MIN_LUT[idx[in_b]]
    return out


def is_us_half_day_epoch(epoch_days: np.ndarray) -> np.ndarray:
    """Return True for US NYSE early-close sessions (13:00 ET half-days or 14:00 ET closes)."""
    days = np.asarray(epoch_days, dtype=np.int64)
    _, half_lut = _ensure_calendar_luts()
    idx = days - _LUT_BASE_DAY
    in_b = (idx >= 0) & (idx < _LUT_LEN)
    out = np.zeros(days.shape, dtype=np.bool_)
    out[in_b] = half_lut[idx[in_b]]
    return out


def session_open_ts_ns(market: str, session_epoch_day: int) -> int:
    """Exact UTC ns timestamp of regular session open for ``(market, session_epoch_day)``."""
    mkt = market_from_str(market)
    if mkt == "CRYPTO":
        return int(session_epoch_day) * _NS_PER_DAY
    off_min = int(get_utc_offset_minutes(mkt, np.array([session_epoch_day], dtype=np.int64))[0])
    open_loc_min = CN_AM_START_MIN if mkt == "CN" else US_OPEN_MIN  # 09:30 local
    utc_min = int(session_epoch_day) * 1440 + open_loc_min - off_min
    return utc_min * _NS_PER_MIN


def session_close_ts_ns(market: str, session_epoch_day: int) -> int:
    """Exact UTC ns timestamp of regular session close for ``(market, session_epoch_day)``."""
    mkt = market_from_str(market)
    if mkt == "CRYPTO":
        # Exact 00:00:00Z next-day completion (no artificial -1ns shift hack!)
        return (int(session_epoch_day) + 1) * _NS_PER_DAY
    off_min = int(get_utc_offset_minutes(mkt, np.array([session_epoch_day], dtype=np.int64))[0])
    if mkt == "CN":
        close_loc_min = CN_PM_END_MIN  # 15:00 CST = 07:00 UTC
    else:
        c_min = int(us_session_close_local_min(np.array([session_epoch_day], dtype=np.int64))[0])
        close_loc_min = c_min if c_min > 0 else 960
    utc_min = int(session_epoch_day) * 1440 + close_loc_min - off_min
    return utc_min * _NS_PER_MIN


def session_last_rth_slot(market: str, session_epoch_day: int) -> int:
    """Return scheduled final RTH slot index for ``(market, session_epoch_day)``."""
    mkt = market_from_str(market)
    if mkt == "CRYPTO":
        return CRYPTO_REGULAR_SLOTS - 1  # 1439
    if mkt == "CN":
        return CN_REGULAR_SLOTS - 1  # 240 (15:00 CST)
    c_min = int(us_session_close_local_min(np.array([session_epoch_day], dtype=np.int64))[0])
    close_loc_min = c_min if c_min > 0 else 960
    return max(0, close_loc_min - 1 - US_OPEN_MIN)  # 389 (16:00), 269 (14:00), 209 (13:00)


def local_minute_to_rth_slot(market: str, loc_min: np.ndarray) -> np.ndarray:
    """Map local exchange minute-of-day to dense 0-based RTH minute index (zero collisions!).

    - US: 09:30..15:59 ET -> slots ``0..389`` (half-day 13:00 -> ``0..209``, 14:00 -> ``0..269``).
    - CN: ``09:30`` opening auction -> slot ``0``; ``09:31..11:30`` -> slots ``1..120``;
      ``13:01..15:00`` -> slots ``121..240`` (241 distinct slots; ``11:31..13:00`` excluded).
    - CRYPTO: ``00:00..23:59`` UTC -> slots ``0..1439``.
    """
    mkt = market_from_str(market)
    lm = np.asarray(loc_min, dtype=np.int32)
    if mkt == "CRYPTO":
        return np.clip(lm, 0, CRYPTO_REGULAR_SLOTS - 1)
    if mkt == "US":
        return np.clip(lm - US_OPEN_MIN, 0, US_REGULAR_SLOTS - 1)
    am = lm <= CN_AM_END_MIN
    return np.where(
        am,
        np.clip(lm - CN_AUCTION_MIN, 0, 120),
        120 + np.clip(lm - 780, 1, 120),
    ).astype(np.int32)


def rth_slot_to_local_minute(market: str, slot: int) -> int:
    """Inverse bijection from canonical RTH slot to local exchange minute-of-day."""
    mkt = market_from_str(market)
    s = int(slot)
    if mkt == "CRYPTO":
        return s
    if mkt == "US":
        return US_OPEN_MIN + s
    if s <= 120:
        return CN_AUCTION_MIN + s  # 0 -> 570 (09:30), 1..120 -> 571..690 (09:31..11:30)
    return 780 + (s - 120)  # 121..240 -> 781..900 (13:01..15:00)


def trading_segment_id(market: str, rth_slot: np.ndarray) -> np.ndarray:
    """Shared trading-segment continuity ID per bar.

    - US / CRYPTO: single continuous segment ``1`` across the entire session.
    - CN: ``0`` = opening call auction (slot 0, 09:30), ``1`` = AM continuous (slots 1..120),
      ``2`` = PM continuous (slots 121..240). Returns, jump detection, tick-rule OFI, BV, Roll,
      and rough-vol lag pairs ALL obey ``same_session AND seg_id == prev_seg_id``.
    """
    mkt = market_from_str(market)
    sl = np.asarray(rth_slot, dtype=np.int32)
    if mkt != "CN":
        return np.ones(sl.shape, dtype=np.int8)
    return np.where(sl == 0, 0, np.where(sl <= 120, 1, 2)).astype(np.int8)


def validate_bar_end_ts_ns(
    market: str,
    ts_ns: np.ndarray,
    bar_end_ts_ns: np.ndarray | None,
) -> np.ndarray:
    """Validate vendor ``bar_end_ts_ns`` against the market's contractual completion convention.

    Accepts ONLY:
    - US / CRYPTO: exact exclusive ``ts_ns + 60s`` OR (CRYPTO only) Binance inclusive
      ``ts_ns + 59.999s`` (59,999,000,000 ns).
    - CN (``BAR_END``): exact ``ts_ns``.
    Rejects malformed vendor end timestamps (e.g., ``23:59:30Z`` on a ``23:59:00Z`` bar)!
    """
    ts = np.asarray(ts_ns, dtype=np.int64)
    if bar_end_ts_ns is None:
        return np.ones(ts.shape, dtype=np.bool_)
    bend = np.asarray(bar_end_ts_ns, dtype=np.int64)
    mkt = market_from_str(market)
    if mkt == "CN":
        return bend == ts
    delta = bend - ts
    if mkt == "CRYPTO":
        return (delta == _BAR_CLOSE_OFFSET_NS) | (delta == 59_999_000_000)
    return delta == _BAR_CLOSE_OFFSET_NS


def bar_avail_ts_ns(
    market: str, ts_ns: np.ndarray, *, bar_end_ts_ns: np.ndarray | None = None
) -> np.ndarray:
    """Compute exact contractual bar completion (availability) timestamp in UTC nanoseconds.

    NEVER trusts malformed vendor ``bar_end_ts_ns`` to shift completion earlier than the market's
    contractual stamp convention:
    - US & CRYPTO (``BAR_START``): contractual completion is ALWAYS exact ``ts_ns + 60s``.
    - CN (``BAR_END``): contractual completion is ALWAYS exact ``ts_ns``.
    """
    _ = bar_end_ts_ns  # validated separately by validate_bar_end_ts_ns; never overrides clock!
    ts = np.asarray(ts_ns, dtype=np.int64)
    mkt = market_from_str(market)
    if mkt == "CN":
        return ts.copy()
    return ts + _BAR_CLOSE_OFFSET_NS


def filter_mode_a_boundary_bars(
    market: str,
    ts_ns: np.ndarray,
    *,
    bar_end_ts_ns: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Consistent Mode A boundary filter shared by materializer, bulk rescue, and raw streaming.

    - Fails closed with ``SealViolationError`` if ANY bar starts at/after ``2024-01-01T00:00:00Z``
      or completes strictly AFTER ``2024-01-01T00:00:00Z``.
    - On CRYPTO ``2023-12-31`` ONLY, cleanly drops the single ``23:59:00Z`` boundary bar whose
      contractual ``+60s`` completion lands on exact ``2024-01-01T00:00:00Z == SEAL_CUTOFF_TS_NS``,
      preserving all 1,439 eligible minutes (``00:00..23:58``) uniformly across all 3 paths!
    """
    mkt = market_from_str(market)
    ts = np.asarray(ts_ns, dtype=np.int64).ravel()
    avail = bar_avail_ts_ns(mkt, ts, bar_end_ts_ns=bar_end_ts_ns)
    if ts.size == 0:
        return np.zeros(0, dtype=np.bool_), 0
    hard_bad = (ts >= SEAL_CUTOFF_TS_NS) | (avail > SEAL_CUTOFF_TS_NS)
    if mkt != "CRYPTO":
        hard_bad = hard_bad | (avail >= SEAL_CUTOFF_TS_NS)
    if bool(np.any(hard_bad)):
        raise SealViolationError(
            f"Mode A seal violated on {mkt}: max_ts={int(ts.max())}, max_avail={int(avail.max())}"
        )
    keep = avail < SEAL_CUTOFF_TS_NS
    n_excluded = int(ts.size - int(keep.sum()))
    return keep, n_excluded


# ---------------------------------------------------------------------------
# 1b. Canonical Asset-UID Resolution (AssetRegistryV15 & Master Map Parity)
# ---------------------------------------------------------------------------

DEFAULT_MASTER_UID_MAP_PATH: Path = (
    resolve_sublayer_root("v15_clean_data_layer")
    / "full_dataset_overlays"
    / "asset_uid_master_map.parquet"
)


def load_canonical_asset_uid_master_index(
    state_root: Path = DEFAULT_STATE_ROOT,
    *,
    mode_a_only: bool = True,
) -> dict[tuple[int, str], AssetDescriptor]:
    """Load read-only canonical ``asset_uid_master_map.parquet`` indexed by ``(market_id, symbol)``.

    Verifies every entry through ``build_canonical_asset_descriptor`` so rescued outputs join
    bit-for-bit against the shared Tier A ``AssetRegistryV15`` master map.
    """
    map_path = (
        Path(state_root)
        / "v15_clean_data_layer"
        / "full_dataset_overlays"
        / "asset_uid_master_map.parquet"
    )
    if not map_path.is_file():
        return {}
    cols = [
        "asset_uid",
        "market_id",
        "instrument_type",
        "exchange_code",
        "canonical_symbol",
        "listing_date_iso",
        "listing_epoch_id",
        "legacy_asset_id",
    ]
    tbl = pq.read_table(map_path, columns=cols)
    idx: dict[tuple[int, str], AssetDescriptor] = {}
    uids = tbl["asset_uid"].to_pylist()
    mkts = tbl["market_id"].to_pylist()
    insts = tbl["instrument_type"].to_pylist()
    exchs = tbl["exchange_code"].to_pylist()
    syms = tbl["canonical_symbol"].to_pylist()
    ldates = tbl["listing_date_iso"].to_pylist()
    epochs = tbl["listing_epoch_id"].to_pylist()
    lids = tbl["legacy_asset_id"].to_pylist()
    for uid_v, m_v, i_v, ex_v, s_v, ld_v, ep_v, lid_v in zip(
        uids, mkts, insts, exchs, syms, ldates, epochs, lids, strict=True
    ):
        ld_s = str(ld_v)
        if mode_a_only and ld_s != UNKNOWN_LISTING_DATE_TOKEN and ld_s >= SEAL_DATE_ISO:
            continue
        desc = build_canonical_asset_descriptor(
            market_id=int(m_v),
            instrument_type=int(i_v),
            canonical_symbol=str(s_v),
            exchange_code=str(ex_v),
            listing_date_iso=ld_s,
            listing_epoch_id=int(ep_v),
            legacy_asset_id=None if lid_v is None else int(lid_v),
        )
        if desc.asset_uid != int(uid_v):
            raise ValueError(
                f"Canonical master map UID mismatch for {desc.permanent_sec_key}: "
                f"map={int(uid_v)} != recomputed={desc.asset_uid}"
            )
        idx[(int(desc.market_id), desc.canonical_symbol)] = desc
    return idx


def load_canonical_asset_uid_master_epochs(
    state_root: Path = DEFAULT_STATE_ROOT,
    *,
    master_map_path: Path | None = None,
    mode_a_only: bool = False,
) -> dict[tuple[int, str], list[AssetDescriptor]]:
    """Load ALL canonical issuer epochs per ``(market_id, canonical_symbol)`` from master map.

    Preserves multiple issuer epochs for reused tickers sorted by
    ``(listing_date_iso, listing_epoch_id)`` (Pass 3C P1-2!).
    """
    mp = master_map_path or (
        Path(state_root)
        / "v15_clean_data_layer"
        / "full_dataset_overlays"
        / "asset_uid_master_map.parquet"
    )
    if not mp.is_file():
        return {}
    tbl = pq.read_table(mp)
    epochs_idx: dict[tuple[int, str], list[AssetDescriptor]] = {}
    uids = tbl["asset_uid"].to_pylist()
    mkts = tbl["market_id"].to_pylist()
    insts = tbl["instrument_type"].to_pylist()
    exchs = tbl["exchange_code"].to_pylist()
    syms = tbl["canonical_symbol"].to_pylist()
    ldates = tbl["listing_date_iso"].to_pylist()
    epochs = tbl["listing_epoch_id"].to_pylist()
    lids = tbl["legacy_asset_id"].to_pylist()
    for uid_v, m_v, i_v, ex_v, s_v, ld_v, ep_v, lid_v in zip(
        uids, mkts, insts, exchs, syms, ldates, epochs, lids, strict=True
    ):
        ld_s = str(ld_v)
        if mode_a_only and ld_s != UNKNOWN_LISTING_DATE_TOKEN and ld_s >= SEAL_DATE_ISO:
            continue
        desc = build_canonical_asset_descriptor(
            market_id=int(m_v),
            instrument_type=int(i_v),
            canonical_symbol=str(s_v),
            exchange_code=str(ex_v),
            listing_date_iso=ld_s,
            listing_epoch_id=int(ep_v),
            legacy_asset_id=None if lid_v is None else int(lid_v),
        )
        if desc.asset_uid != int(uid_v):
            raise ValueError(
                f"Canonical master map UID mismatch for {desc.permanent_sec_key}: "
                f"map={int(uid_v)} != recomputed={desc.asset_uid}"
            )
        epochs_idx.setdefault((int(desc.market_id), desc.canonical_symbol), []).append(desc)
    for lst in epochs_idx.values():
        lst.sort(key=lambda d: (d.listing_date_iso, int(d.listing_epoch_id)))
    return epochs_idx


def _select_epoch_descriptor(
    descs: Sequence[AssetDescriptor],
    *,
    listing_epoch_id: int | None = None,
    session_date_iso: str | None = None,
) -> AssetDescriptor:
    """Choose the exact issuer epoch descriptor for a reused ticker."""
    if len(descs) == 1:
        return descs[0]
    if listing_epoch_id is not None:
        for d in descs:
            if int(d.listing_epoch_id) == int(listing_epoch_id):
                return d
    if session_date_iso is not None:
        elig = [
            d
            for d in descs
            if d.listing_date_iso == UNKNOWN_LISTING_DATE_TOKEN
            or d.listing_date_iso <= session_date_iso
        ]
        if elig:
            return elig[-1]
        # Pass 5C P1-3: Pre-listing date < earliest known listing_date_iso -> NEVER leak a
        # future epoch (descs[-1]); fall back strictly to earliest known epoch descs[0]!
        return descs[0]
    return descs[-1]


def resolve_canonical_asset_descriptor(
    market: str | MarketId,
    symbol: str,
    *,
    master_index: Mapping[tuple[int, str], AssetDescriptor | Sequence[AssetDescriptor]]
    | None = None,
    perp_only_symbols: frozenset[str] = frozenset(),
    listing_date_iso: str = UNKNOWN_LISTING_DATE_TOKEN,
    listing_epoch_id: int = 1,
    session_date_iso: str | None = None,
    target_epoch_id: int | None = None,
) -> tuple[AssetDescriptor, bool]:
    """Mint or resolve a canonical ``AssetDescriptor`` via the locked contract factories.

    Supports both single-descriptor and multi-epoch ``master_index`` values (distinguishing
    reused tickers across issuer epochs via ``target_epoch_id`` / ``session_date_iso``!).
    """
    mkt_s = market_from_str(market)
    mkt_id = int(market_to_id(mkt_s))
    sym_norm = str(symbol).strip().upper()

    def _unpack_hit(raw_hit: AssetDescriptor | Sequence[AssetDescriptor]) -> AssetDescriptor:
        if isinstance(raw_hit, AssetDescriptor):
            return raw_hit
        return _select_epoch_descriptor(
            raw_hit,
            listing_epoch_id=target_epoch_id,
            session_date_iso=session_date_iso,
        )

    if master_index is not None:
        hit = master_index.get((mkt_id, sym_norm))
        if hit is not None:
            return _unpack_hit(hit), True
        if mkt_s == "CN" and sym_norm.endswith(".SH"):
            hit_ss = master_index.get((mkt_id, sym_norm[:-3] + ".SS"))
            if hit_ss is not None:
                return _unpack_hit(hit_ss), True
        elif mkt_s == "CN" and sym_norm.endswith(".SS"):
            hit_sh = master_index.get((mkt_id, sym_norm[:-3] + ".SH"))
            if hit_sh is not None:
                return _unpack_hit(hit_sh), True

    if mkt_s == "CRYPTO":
        desc = build_crypto_asset_descriptor(
            sym_norm,
            listing_date_iso=listing_date_iso,
            is_perp_only=(sym_norm in perp_only_symbols),
            exchange_code="BINANCE",
            listing_epoch_id=listing_epoch_id,
        )
    else:
        desc = build_equity_asset_descriptor(
            mkt_s,
            sym_norm,
            listing_date_iso=listing_date_iso,
            listing_epoch_id=listing_epoch_id,
        )
    return desc, False


# ---------------------------------------------------------------------------
# 2. Full-Disk Read-Only Discovery & Catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscoveredArchive:
    """Metadata for a single discovered intraday or sub-daily archive on disk."""

    path: str
    root_name: str
    market: str
    timeframe: str
    era_bucket: str
    data_mode: str  # "modeA_pre2024" | "modeB_live_t0" | "mixed_split_required"
    size_bytes: int
    num_rows: int
    num_row_groups: int
    inode_key: str
    is_hardlink_duplicate: bool
    canonical_source: str
    dedup_reason: str = ""
    year_hint: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "root_name": self.root_name,
            "market": self.market,
            "timeframe": self.timeframe,
            "era_bucket": self.era_bucket,
            "data_mode": self.data_mode,
            "size_bytes": self.size_bytes,
            "num_rows": self.num_rows,
            "num_row_groups": self.num_row_groups,
            "inode_key": self.inode_key,
            "is_hardlink_duplicate": self.is_hardlink_duplicate,
            "canonical_source": self.canonical_source,
            "dedup_reason": self.dedup_reason,
            "year_hint": self.year_hint,
        }


_SUBDAILY_TF_NAMES: frozenset[str] = frozenset({"1m", "5m", "15m", "30m", "60m", "1h", "4h"})
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        "target",
        "worktree_prod",
        "intraday_1m_rescued",
    }
)
_FALSE_POSITIVE_STEMS: frozenset[str] = frozenset({"cor1m", "dgs1mo", "all_months", "all_years"})


def _infer_market_tf_era(path: Path) -> tuple[str, str, str, str, int | None]:
    parts_l = [p.lower() for p in path.parts]
    stem = path.stem
    stem_l = stem.lower()

    # Market detection
    if any(p in {"crypto", "binance_vision", "binance_derivs"} or "crypto" in p for p in parts_l):
        market = "CRYPTO"
    elif any(p == "cn" or p.startswith("cn_") or "baostock" in p for p in parts_l):
        market = "CN"
    elif any(p == "us" or p.startswith("us_") for p in parts_l):
        market = "US"
    else:
        market = "UNKNOWN"

    # Timeframe detection
    tf = "unknown"
    parent_l = path.parent.name.lower()
    if parent_l in _SUBDAILY_TF_NAMES:
        tf = parent_l
    else:
        for cand in ("1m", "5m", "15m", "30m", "60m", "1h", "4h"):
            if f"_{cand}" in stem_l or stem_l.endswith(cand):
                tf = cand
                break

    year_hint: int | None = None
    if len(stem) == 4 and stem.isdigit():
        year_hint = int(stem)

    # Era bucket & Mode A / Mode B classification
    path_s = str(path).lower()
    if "holdout_2024" in path_s or "modeb_live_t0" in path_s:
        data_mode = "modeB_live_t0"
    elif year_hint is not None:
        data_mode = "modeB_live_t0" if year_hint >= 2024 else "modeA_pre2024"
    elif (
        "pre2024" in path_s
        or "1926_2023" in path_s
        or "2000_2023" in path_s
        or "1992_1999" in path_s
    ):
        data_mode = "modeA_pre2024"
    else:
        data_mode = "mixed_split_required"

    if market == "US":
        if year_hint is not None and 1992 <= year_hint <= 1999:
            era_bucket = "us_1992_1999"
        elif year_hint is not None and 2000 <= year_hint <= 2023:
            era_bucket = "us_2000_2023"
        elif year_hint is not None and year_hint >= 2024:
            era_bucket = "us_2024_plus"
        else:
            era_bucket = "us_other"
    elif market == "CN":
        if year_hint is not None and year_hint <= 2023:
            era_bucket = "cn_2006_2023"
        elif year_hint is not None and year_hint >= 2024:
            era_bucket = "cn_2024_plus"
        else:
            era_bucket = "cn_other"
    elif market == "CRYPTO":
        era_bucket = "crypto_2024_plus" if data_mode == "modeB_live_t0" else "crypto_pre2024"
    else:
        era_bucket = "other"

    return market, tf, era_bucket, data_mode, year_hint


def discover_intraday_archives(
    *,
    state_root: Path = DEFAULT_STATE_ROOT,
    workspace_root: Path = DEFAULT_WORKSPACE_ROOT,
    include_subdaily: bool = True,
) -> dict[str, Any]:
    """Read-only full-disk discovery & inode deduplication of all 1m and sub-daily archives.

    Checks canonical state directories in deterministic priority order so canonical lake paths
    (`multiframe_market_lake_v10`, `dataset_v11_crypto_24x7_pre2024`, `dataset_v11_holdout_2024_*`)
    claim the primary unique inode while hardlinked mirrors (`dataset_v10_*`) are recorded cleanly
    as deduplicated references.
    """
    priority_roots: list[tuple[str, Path]] = [
        ("multiframe_market_lake_v10", state_root / "multiframe_market_lake_v10"),
        ("dataset_v11_crypto_24x7_pre2024", state_root / "dataset_v11_crypto_24x7_pre2024"),
        ("dataset_v11_holdout_2024_crypto", state_root / "dataset_v11_holdout_2024_crypto"),
        ("dataset_v11_holdout_2024_continuo", state_root / "dataset_v11_holdout_2024_continuo"),
        ("dataset_v11_holdout_2024_moderno", state_root / "dataset_v11_holdout_2024_moderno"),
        ("dataset_v10_continuo_1926_2023", state_root / "dataset_v10_continuo_1926_2023"),
        ("dataset_v10_moderno_2000_2023", state_root / "dataset_v10_moderno_2000_2023"),
        ("dataset_v14_complete", state_root / "dataset_v14_complete"),
        ("dataset_v13_launch", state_root / "dataset_v13_launch"),
        ("external_v13", state_root / "external_v13"),
        ("external_v14", state_root / "external_v14"),
        ("v15_clean_data_layer", state_root / "v15_clean_data_layer"),
    ]
    if workspace_root.is_dir():
        for cand_data in sorted(workspace_root.glob("*/data")):
            if cand_data.is_dir() and "worktree_prod" not in str(cand_data):
                priority_roots.append((f"workspace:{cand_data.parent.name}/data", cand_data))

    seen_inodes: dict[tuple[int, int], str] = {}
    all_archives: list[DiscoveredArchive] = []
    ancillary_inventory: dict[str, Any] = {}
    discovery_errors: list[dict[str, str]] = []

    for root_name, root_dir in priority_roots:
        if not root_dir.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames[:] = [
                d for d in sorted(dirnames) if d not in _SKIP_DIR_NAMES and not d.startswith(".")
            ]
            pdir = Path(dirpath)
            # Record CN/_per_stock_cache without scanning 810 duplicate per-stock files as extra 1m
            if pdir.name == "_per_stock_cache":
                pq_files = [f for f in filenames if f.endswith(".parquet")]
                ancillary_inventory["cn_per_stock_cache"] = {
                    "path": str(pdir),
                    "n_files": len(pq_files),
                    "dedup_note": (
                        "Per-stock source cache duplicated identically into CN/1m/2006..2026"
                    ),
                }
                dirnames[:] = []
                continue
            # Record raw binance/baostock/finmultitime dirs without walking 20k raw zips
            if root_name == "external_v13" and pdir.name == "raw":
                rel_p = str(pdir.relative_to(root_dir))
                ancillary_inventory[f"external_v13/{rel_p}"] = {
                    "path": str(pdir),
                    "subdirs": list(dirnames),
                    "sample_files": sorted(filenames)[:8],
                }
                dirnames[:] = []
                continue

            parent_l = pdir.name.lower()
            for fname in sorted(filenames):
                if not fname.endswith(".parquet"):
                    continue
                fp = pdir / fname
                stem_l = fp.stem.lower()
                if stem_l in _FALSE_POSITIVE_STEMS:
                    continue
                is_1m = parent_l == "1m" or "_1m" in stem_l or stem_l.endswith("1m")
                is_sub = parent_l in _SUBDAILY_TF_NAMES or any(
                    f"_{tf}" in stem_l for tf in ("5m", "15m", "30m", "60m", "1h", "4h")
                )
                if not is_1m and not (include_subdaily and is_sub):
                    continue
                # Exclude macro/yield files that happen to contain "1m" in unrelated codes
                if any(
                    k in str(fp).lower() for k in ("macros_cboe", "macros_fred", "macros_alfred")
                ):
                    continue

                try:
                    st = os.stat(fp)
                    md = pq.read_metadata(fp)
                except Exception as exc:
                    discovery_errors.append(
                        {"path": str(fp), "root_name": root_name, "error": repr(exc)}
                    )
                    continue

                market, tf, era_bucket, data_mode, year_hint = _infer_market_tf_era(fp)
                if tf not in _SUBDAILY_TF_NAMES:
                    continue
                ino_key = (int(st.st_dev), int(st.st_ino))
                is_dup = ino_key in seen_inodes
                canon = seen_inodes[ino_key] if is_dup else str(fp)
                if not is_dup:
                    seen_inodes[ino_key] = str(fp)

                all_archives.append(
                    DiscoveredArchive(
                        path=str(fp),
                        root_name=root_name,
                        market=market,
                        timeframe=tf,
                        era_bucket=era_bucket,
                        data_mode=data_mode,
                        size_bytes=int(st.st_size),
                        num_rows=int(md.num_rows),
                        num_row_groups=int(md.num_row_groups),
                        inode_key=f"{st.st_dev}:{st.st_ino}",
                        is_hardlink_duplicate=is_dup,
                        canonical_source=canon,
                        dedup_reason="hardlink_same_inode" if is_dup else "",
                        year_hint=year_hint,
                    )
                )

    unique_1m = [a for a in all_archives if a.timeframe == "1m" and not a.is_hardlink_duplicate]
    unique_subdaily = [
        a for a in all_archives if a.timeframe != "1m" and not a.is_hardlink_duplicate
    ]
    by_era: dict[str, dict[str, int]] = {}
    for a in unique_1m:
        rec = by_era.setdefault(
            a.era_bucket,
            {"files": 0, "rows": 0, "size_bytes": 0, "mode": a.data_mode},
        )
        rec["files"] += 1
        rec["rows"] += a.num_rows
        rec["size_bytes"] += a.size_bytes

    by_subdaily_tf: dict[str, dict[str, int]] = {}
    for a in unique_subdaily:
        rec = by_subdaily_tf.setdefault(a.timeframe, {"files": 0, "rows": 0, "size_bytes": 0})
        rec["files"] += 1
        rec["rows"] += a.num_rows
        rec["size_bytes"] += a.size_bytes

    return {
        "state_root": str(state_root),
        "unique_1m_archives": [a.to_dict() for a in unique_1m],
        "unique_1m_count": len(unique_1m),
        "unique_1m_total_rows": sum(a.num_rows for a in unique_1m),
        "unique_1m_total_bytes": sum(a.size_bytes for a in unique_1m),
        "hardlink_duplicates_skipped": sum(1 for a in all_archives if a.is_hardlink_duplicate),
        "unique_1m_by_era": by_era,
        "unique_subdaily_summary": by_subdaily_tf,
        "ancillary_inventory": ancillary_inventory,
        "discovery_errors": discovery_errors,
        "discovery_error_count": len(discovery_errors),
    }


# ---------------------------------------------------------------------------
# 3. FP64 Neumaier & Anchored Welford Causal Primitives
# ---------------------------------------------------------------------------


def neumaier_cumsum_1d(values: np.ndarray) -> np.ndarray:
    """Strictly causal FP64 Neumaier (1974) compensated prefix sum.

    Element ``out[m]`` depends EXCLUSIVELY on ``values[0..m]`` (0.000e+00 future coupling).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.shape[0]
    out = np.empty(n, dtype=np.float64)
    total = 0.0
    comp = 0.0
    for i in range(n):
        x = float(arr[i])
        if not math.isfinite(x):
            x = 0.0
        t = total + x
        if abs(total) >= abs(x):
            comp += (total - t) + x
        else:
            comp += (x - t) + total
        total = t
        out[i] = total + comp
    return out


def welford_prefix_mean_std_1d(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal FP64 Welford online prefix mean and sample std (ddof=1, 0 when n<2)."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.shape[0]
    means = np.zeros(n, dtype=np.float64)
    stds = np.zeros(n, dtype=np.float64)
    count = 0
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        x = float(arr[i])
        if math.isfinite(x):
            count += 1
            delta = x - mean
            mean += delta / float(count)
            delta2 = x - mean
            m2 += delta * delta2
        means[i] = mean
        stds[i] = math.sqrt(max(m2 / float(count - 1), 0.0)) if count >= 2 else 0.0
    return means, stds


def build_lagged_tod_minute_profile(
    session_minute_volumes: np.ndarray,
    *,
    window: int = 20,
    min_obs: int = 3,
    eps: float = 1e-8,
    require_positive: bool = True,
) -> np.ndarray:
    """Compute strictly lagged 20-session same-minute TOD profile ``V_TOD[t, m]``.

    At session ``t``, uses ONLY sessions ``[max(0, t - window), t - 1]`` (NEVER session ``t`` or
    any future session ``> t``!). Computed in IEEE FP64.
    When ``require_positive=True`` (default, for volume profiles), averages strictly positive
    finite entries floored at ``eps``. When ``require_positive=False`` (e.g. realized variance
    profiles where flat bars have genuine ``rv == 0.0``), averages all finite non-negative entries
    without an artificial ``eps`` floor.
    """
    arr = np.asarray(session_minute_volumes, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D [T, M] or 3D [T, N, M], got shape={arr.shape}")
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    t_len = arr.shape[0]
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = (
        (np.isfinite(arr) & (arr > 0.0)) if require_positive else (np.isfinite(arr) & (arr >= 0.0))
    )
    clean = np.where(mask, arr, 0.0)
    valid = mask.astype(np.int64)
    for t in range(1, t_len):
        lo = max(0, t - window)
        cnt = valid[lo:t].sum(axis=0)
        tot = clean[lo:t].sum(axis=0, dtype=np.float64)
        ok = cnt >= min_obs
        mean_v = tot / np.maximum(cnt, 1)
        out[t] = np.where(ok, np.maximum(mean_v, eps) if require_positive else mean_v, np.nan)
    return out


# ---------------------------------------------------------------------------
# 4. Strictly Causal Bad-Tick, OHLC-Violation & Exchange-Calendar Cleaner
# ---------------------------------------------------------------------------


@dataclass
class Clean1mResult:
    """Output of strictly causal 1-minute bar cleaning for a single asset-session."""

    keep_mask: np.ndarray  # bool [N]: True for clean bars entering feature computation
    flags: np.ndarray  # uint16 [N]: BadTickFlag bitmask per raw bar
    rth_slot: np.ndarray  # int32 [N]: dense 0-based RTH minute slot
    avail_ts_ns: np.ndarray  # int64 [N]: exact contractual causal availability UTC ns
    is_half_day: bool
    counts: dict[str, int]
    is_open_day: bool = True
    is_auction_bar: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    segment_id: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int8))
    scheduled_close_min: int = 960


def clean_1m_bars(
    *,
    market: str,
    session_date: str,
    ts_ns: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    session_type: np.ndarray | None = None,
    bar_end_ts_ns: np.ndarray | None = None,
    corporate_action_mask: np.ndarray | None = None,
    jump_threshold: float = 0.50,
    ohlc_tol: float = 1e-12,
    enforce_mode_a_seal: bool = False,
    keep_zero_volume_bars: bool = True,
) -> Clean1mResult:
    """Strictly causal left-to-right bad-tick, OHLC-violation & exchange-calendar cleaner.

    Quarantining at bar ``m`` depends EXCLUSIVELY on bars ``0..m`` (zero future dependency!).
    Validates dated exchange open sessions (``XNYS`` / ``XSHG``), exact early-close times
    (``13:00`` & ``14:00 ET``), minute alignment (``ts_ns % 60s == 0``), contractual bar-end
    timestamps, CN ``09:30`` opening auction vs continuous AM/PM segments, and accepted-tick
    jump comparison with segment continuity reset across CN lunch break.
    """
    mkt = market_from_str(market)
    ts = np.asarray(ts_ns, dtype=np.int64).ravel()
    o = np.asarray(open_p, dtype=np.float64).ravel()
    h = np.asarray(high_p, dtype=np.float64).ravel()
    lo = np.asarray(low_p, dtype=np.float64).ravel()
    c = np.asarray(close_p, dtype=np.float64).ravel()
    v = np.asarray(volume, dtype=np.float64).ravel()
    n = ts.shape[0]
    if not (o.shape[0] == h.shape[0] == lo.shape[0] == c.shape[0] == v.shape[0] == n):
        raise ValueError("All OHLCV and timestamp arrays must have identical length")

    s_day = iso_to_epoch_day(session_date)
    day_arr = np.array([s_day], dtype=np.int64)
    is_open = bool(is_exchange_open_day(mkt, day_arr)[0])
    if mkt == "US":
        sched_close_min = int(us_session_close_local_min(day_arr)[0])
        is_half = bool(is_open and 0 < sched_close_min < 960)
        us_last_min = (sched_close_min - 1) if sched_close_min > 0 else US_CLOSE_LAST_MIN
    elif mkt == "CN":
        sched_close_min = CN_PM_END_MIN if is_open else 0
        is_half = False
        us_last_min = US_CLOSE_LAST_MIN
    else:
        sched_close_min = 1440
        is_half = False
        us_last_min = US_CLOSE_LAST_MIN

    # Contractual availability clock ALWAYS derived from market convention (never fooled by
    # malformed vendor bar_end_ts_ns!)
    avail = bar_avail_ts_ns(mkt, ts, bar_end_ts_ns=bar_end_ts_ns)
    flags = np.zeros(n, dtype=np.uint16)
    if n == 0:
        return Clean1mResult(
            keep_mask=np.zeros(0, dtype=np.bool_),
            flags=flags,
            rth_slot=np.zeros(0, dtype=np.int32),
            avail_ts_ns=avail,
            is_half_day=is_half,
            is_open_day=is_open,
            is_auction_bar=np.zeros(0, dtype=np.bool_),
            segment_id=np.zeros(0, dtype=np.int8),
            scheduled_close_min=sched_close_min,
            counts={
                "n_raw": 0,
                "n_clean": 0,
                "n_quarantined": 0,
                "n_nonpos": 0,
                "n_ohlc_bad": 0,
                "n_extreme_jump": 0,
                "n_dup_nonmono": 0,
                "n_zero_vol_halt": 0,
                "n_outside_session": 0,
                "n_after_half_day": 0,
                "n_cn_lunch_viol": 0,
                "n_seal_viol": 0,
                "n_misaligned": 0,
                "n_malformed_end": 0,
            },
        )

    # Layer 1: Mode A seal check (against contractual avail, BEFORE trusting vendor end!)
    if enforce_mode_a_seal:
        seal_bad = (
            (ts >= SEAL_CUTOFF_TS_NS) | (avail >= SEAL_CUTOFF_TS_NS) | (s_day >= SEAL_EPOCH_DAY)
        )
        if np.any(seal_bad):
            flags[seal_bad] |= np.uint16(BadTickFlag.MODE_A_SEAL_VIOLATION)
            raise SealViolationError(
                f"Mode A seal violated on {mkt} {session_date}: max_ts={int(ts.max())}, "
                f"max_avail={int(avail.max())} >= {SEAL_CUTOFF_TS_NS}"
            )

    # Layer 1b: Minute alignment & vendor bar_end_ts_ns contractual validation
    misaligned = (ts % _NS_PER_MIN) != 0
    flags[misaligned] |= np.uint16(BadTickFlag.MISALIGNED_TIMESTAMP)
    if bar_end_ts_ns is not None:
        valid_bend = validate_bar_end_ts_ns(mkt, ts, bar_end_ts_ns)
        flags[~valid_bend] |= np.uint16(BadTickFlag.MALFORMED_BAR_END_TS)

    # Layer 2: Exchange-calendar clock enforcement (dated open sessions + exact early closes)
    off_min = int(get_utc_offset_minutes(mkt, day_arr)[0])
    loc_total_min = (ts // _NS_PER_MIN) + off_min
    loc_day = loc_total_min // 1440
    loc_min = (loc_total_min - loc_day * 1440).astype(np.int32)
    day_mismatch = loc_day != s_day

    st_arr = (
        np.zeros(n, dtype=np.int8)
        if session_type is None
        else np.asarray(session_type, dtype=np.int8).ravel()
    )

    if not is_open:
        # Exchange closed on this date (e.g. Christmas Day, weekend, market holiday): reject all!
        flags[:] |= np.uint16(BadTickFlag.OUTSIDE_EXCHANGE_SESSION)
    elif mkt == "US":
        in_full_rth = (
            (~day_mismatch)
            & (st_arr == 0)
            & (loc_min >= US_OPEN_MIN)
            & (loc_min <= US_CLOSE_LAST_MIN)
        )
        after_half = in_full_rth & is_half & (loc_min > us_last_min)
        outside = ~in_full_rth
        flags[outside] |= np.uint16(BadTickFlag.OUTSIDE_EXCHANGE_SESSION)
        flags[after_half] |= np.uint16(BadTickFlag.AFTER_HALF_DAY_CLOSE)
    elif mkt == "CN":
        in_am = (
            (~day_mismatch)
            & (st_arr == 0)
            & (loc_min >= CN_AM_START_MIN)
            & (loc_min <= CN_AM_END_MIN)
        )
        in_pm = (
            (~day_mismatch)
            & (st_arr == 0)
            & (loc_min >= CN_PM_START_MIN)
            & (loc_min <= CN_PM_END_MIN)
        )
        in_lunch = (~day_mismatch) & (loc_min >= CN_LUNCH_START_MIN) & (loc_min <= CN_LUNCH_END_MIN)
        # Note: lm == 780 (13:00 CST) is excluded via outside so it NEVER collides with 13:01!
        outside = (~in_am) & (~in_pm) & (~in_lunch)
        flags[in_lunch] |= np.uint16(BadTickFlag.CN_LUNCH_BREAK_VIOLATION)
        flags[outside] |= np.uint16(BadTickFlag.OUTSIDE_EXCHANGE_SESSION)
    else:
        # CRYPTO 24/7 UTC: every minute 0..1439 of session_date is valid
        outside = day_mismatch | (loc_min < 0) | (loc_min >= 1440)
        flags[outside] |= np.uint16(BadTickFlag.OUTSIDE_EXCHANGE_SESSION)

    # Layer 3: Price positivity, finiteness, OHLC geometry, and zero-volume/halt flag
    nonpos = (
        (~np.isfinite(o))
        | (~np.isfinite(h))
        | (~np.isfinite(lo))
        | (~np.isfinite(c))
        | (o <= 0.0)
        | (h <= 0.0)
        | (lo <= 0.0)
        | (c <= 0.0)
    )
    ohlc_bad = (~nonpos) & (
        (lo > np.minimum(o, c) + ohlc_tol) | (h < np.maximum(o, c) - ohlc_tol) | (h < lo - ohlc_tol)
    )
    zvol = (~np.isfinite(v)) | (v <= 0.0)

    flags[nonpos] |= np.uint16(BadTickFlag.NON_POSITIVE_PRICE)
    flags[ohlc_bad] |= np.uint16(BadTickFlag.OHLC_VIOLATION)
    flags[zvol] |= np.uint16(BadTickFlag.ZERO_VOLUME_OR_HALT)

    rth_slot = local_minute_to_rth_slot(mkt, loc_min)
    seg_id = trading_segment_id(mkt, rth_slot)
    is_auction = (mkt == "CN") & (loc_min == CN_AUCTION_MIN) & (~day_mismatch)

    # Layer 4: Strictly causal left-to-right duplicate/non-monotonic timestamp & accepted-tick jump
    # check obeying shared trading-segment continuity (resets across CN lunch break!)
    ca_mask = (
        np.zeros(n, dtype=np.bool_)
        if corporate_action_mask is None
        else np.asarray(corporate_action_mask, dtype=np.bool_).ravel()
    )
    last_clean_ts: int | None = None
    last_clean_close: float | None = None
    last_clean_seg: int | None = None
    keep_mask = np.zeros(n, dtype=np.bool_)

    for i in range(n):
        f_i = int(flags[i])
        if (f_i & _HARD_QUARANTINE_MASK) != 0:
            continue
        ts_i = int(ts[i])
        if last_clean_ts is not None and ts_i <= last_clean_ts:
            flags[i] |= np.uint16(BadTickFlag.DUPLICATE_OR_NON_MONOTONIC_TS)
            continue
        c_i = float(c[i])
        o_i = float(o[i])
        s_seg = int(seg_id[i])
        if not bool(ca_mask[i]):
            if last_clean_close is not None and last_clean_seg == s_seg:
                lret = abs(math.log(c_i / last_clean_close))
            else:
                # Start of session or start of new continuous segment (e.g. CN PM after lunch):
                # validate within-bar move instead of bridging across lunch break!
                lret = abs(math.log(c_i / o_i))
            if lret > jump_threshold:
                flags[i] |= np.uint16(BadTickFlag.EXTREME_UNSPLIT_JUMP)
                continue
        if (not keep_zero_volume_bars) and ((f_i & int(BadTickFlag.ZERO_VOLUME_OR_HALT)) != 0):
            continue
        keep_mask[i] = True
        last_clean_ts = ts_i
        last_clean_close = c_i
        last_clean_seg = s_seg

    counts = {
        "n_raw": int(n),
        "n_clean": int(keep_mask.sum()),
        "n_quarantined": int(n - int(keep_mask.sum())),
        "n_nonpos": int(np.sum((flags & np.uint16(BadTickFlag.NON_POSITIVE_PRICE)) != 0)),
        "n_ohlc_bad": int(np.sum((flags & np.uint16(BadTickFlag.OHLC_VIOLATION)) != 0)),
        "n_extreme_jump": int(np.sum((flags & np.uint16(BadTickFlag.EXTREME_UNSPLIT_JUMP)) != 0)),
        "n_dup_nonmono": int(
            np.sum((flags & np.uint16(BadTickFlag.DUPLICATE_OR_NON_MONOTONIC_TS)) != 0)
        ),
        "n_zero_vol_halt": int(np.sum((flags & np.uint16(BadTickFlag.ZERO_VOLUME_OR_HALT)) != 0)),
        "n_outside_session": int(
            np.sum((flags & np.uint16(BadTickFlag.OUTSIDE_EXCHANGE_SESSION)) != 0)
        ),
        "n_after_half_day": int(np.sum((flags & np.uint16(BadTickFlag.AFTER_HALF_DAY_CLOSE)) != 0)),
        "n_cn_lunch_viol": int(
            np.sum((flags & np.uint16(BadTickFlag.CN_LUNCH_BREAK_VIOLATION)) != 0)
        ),
        "n_seal_viol": int(np.sum((flags & np.uint16(BadTickFlag.MODE_A_SEAL_VIOLATION)) != 0)),
        "n_misaligned": int(np.sum((flags & np.uint16(BadTickFlag.MISALIGNED_TIMESTAMP)) != 0)),
        "n_malformed_end": int(np.sum((flags & np.uint16(BadTickFlag.MALFORMED_BAR_END_TS)) != 0)),
    }
    return Clean1mResult(
        keep_mask=keep_mask,
        flags=flags,
        rth_slot=rth_slot,
        avail_ts_ns=avail,
        is_half_day=is_half,
        is_open_day=is_open,
        is_auction_bar=is_auction,
        segment_id=seg_id,
        scheduled_close_min=sched_close_min,
        counts=counts,
    )


# ---------------------------------------------------------------------------
# 5. Multi-Scale Causal Rollup (`1m -> 5m -> 15m -> 30m -> 1h -> 4h`)
# ---------------------------------------------------------------------------


def causal_multiscale_rollup(
    *,
    market: str,
    ts_ns: np.ndarray,
    rth_slot: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    scales_minutes: Sequence[int] = (5, 15, 30, 60, 240),
    bar_end_ts_ns: np.ndarray | None = None,
    session_date: str | None = None,
    include_provisional: bool = False,
    session_complete: bool | None = None,
    as_of_ts_ns: int | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Strictly causal rollup of cleaned 1m bars into 5m / 15m / 30m / 1h / 4h exchange buckets.

    Distinguishes **finalized** exchange-clock buckets (``is_finalized == True``) from incomplete
    trailing **provisional** prefixes (``is_finalized == False``):
    - By default (``include_provisional=False``), ONLY finalized buckets are emitted — appending
      future 1m bars NEVER mutates or deletes any previously finalized bucket!
    - When ``include_provisional=True``, an incomplete trailing bucket is emitted explicitly with
      ``is_finalized = False``.
    - For CN A-shares, slot ``0`` (``09:30`` opening call auction) is represented explicitly with
      ``bucket_id = -1`` and ``is_auction = True``; continuous slots ``1..240`` map via
      ``(slot - 1) // step``, preserving the lunch break cleanly across all scales.
    """
    mkt = market_from_str(market)
    ts = np.asarray(ts_ns, dtype=np.int64).ravel()
    slots = np.asarray(rth_slot, dtype=np.int32).ravel()
    o = np.asarray(open_p, dtype=np.float64).ravel()
    h = np.asarray(high_p, dtype=np.float64).ravel()
    lo = np.asarray(low_p, dtype=np.float64).ravel()
    c = np.asarray(close_p, dtype=np.float64).ravel()
    v = np.maximum(
        np.where(np.isfinite(volume), np.asarray(volume, dtype=np.float64).ravel(), 0.0), 0.0
    )
    avail = bar_avail_ts_ns(mkt, ts, bar_end_ts_ns=bar_end_ts_ns)
    n = ts.shape[0]

    label_map = {5: "5m", 15: "15m", 30: "30m", 60: "1h", 240: "4h"}
    out: dict[str, dict[str, np.ndarray]] = {}

    def _empty_scale() -> dict[str, np.ndarray]:
        return {
            "bucket_id": np.zeros(0, dtype=np.int32),
            "bar_start_ts_ns": np.zeros(0, dtype=np.int64),
            "avail_ts_ns": np.zeros(0, dtype=np.int64),
            "open": np.zeros(0, dtype=np.float64),
            "high": np.zeros(0, dtype=np.float64),
            "low": np.zeros(0, dtype=np.float64),
            "close": np.zeros(0, dtype=np.float64),
            "volume": np.zeros(0, dtype=np.float64),
            "vwap": np.zeros(0, dtype=np.float64),
            "n_1m_bars": np.zeros(0, dtype=np.int32),
            "is_finalized": np.zeros(0, dtype=np.bool_),
            "is_auction": np.zeros(0, dtype=np.bool_),
        }

    if n == 0:
        for sc in scales_minutes:
            out[label_map.get(int(sc), f"{int(sc)}m")] = _empty_scale()
        return out

    # Determine scheduled session last slot so end-of-session partial buckets (e.g. US final 30m
    # of 1h or 150m of 4h at 16:00 ET) finalize cleanly at the scheduled close!
    if session_date is not None:
        s_day = iso_to_epoch_day(session_date)
        sched_last_slot = session_last_rth_slot(mkt, s_day)
    else:
        sched_last_slot = (
            US_REGULAR_SLOTS - 1
            if mkt == "US"
            else (CN_REGULAR_SLOTS - 1 if mkt == "CN" else CRYPTO_REGULAR_SLOTS - 1)
        )
    # Pass 4C P0-1: NEVER infer session completion from max_obs_slot >= sched_last_slot!
    # Finalizing bucket 0 when a 15:59 bar arrives would retroactively backdate bucket 0 to
    # 09:35 ET. Finalize strictly on (last_sl_in_bkt >= bkt_end_slot) unless the caller explicitly
    # asserts session_complete=True or passes as_of_ts_ns >= bkt_end_avail_ns.
    sess_closed = bool(session_complete) if session_complete is not None else False

    tp = (h + lo + c) / 3.0
    dvol = tp * v

    for sc in scales_minutes:
        step = int(sc)
        lbl = label_map.get(step, f"{step}m")
        if mkt == "CN":
            buckets = np.where(slots == 0, -1, (slots - 1) // step).astype(np.int32)
        else:
            buckets = (slots // step).astype(np.int32)

        chg = np.empty(n, dtype=np.bool_)
        chg[0] = True
        chg[1:] = buckets[1:] != buckets[:-1]
        starts = np.flatnonzero(chg)
        ends = np.append(starts[1:], n)
        k = starts.shape[0]

        b_id = buckets[starts].astype(np.int32)
        b_start_ts = ts[starts]
        b_avail_ts = avail[ends - 1].copy()
        b_open = o[starts]
        b_close = c[ends - 1]
        b_high = np.maximum.reduceat(h, starts)
        b_low = np.minimum.reduceat(lo, starts)
        b_vol = np.empty(k, dtype=np.float64)
        b_vwap = np.empty(k, dtype=np.float64)
        b_fin = np.zeros(k, dtype=np.bool_)
        b_auc = (mkt == "CN") & (b_id == -1)

        for j in range(k):
            s_j, e_j = int(starts[j]), int(ends[j])
            vj = float(neumaier_cumsum_1d(v[s_j:e_j])[-1])
            dvj = float(neumaier_cumsum_1d(dvol[s_j:e_j])[-1])
            b_vol[j] = vj
            b_vwap[j] = dvj / vj if vj > 1e-12 else float(tp[e_j - 1])

            if bool(b_auc[j]):
                b_fin[j] = True
            else:
                bid_j = int(b_id[j])
                if mkt == "CN":
                    # Continuous CN slots 1..240: bucket b ends at slot min((b+1)*step, 240)
                    bkt_end_slot = min((bid_j + 1) * step, sched_last_slot)
                else:
                    bkt_end_slot = min((bid_j + 1) * step - 1, sched_last_slot)
                last_sl_in_bkt = int(slots[e_j - 1])
                loc_diff_min = rth_slot_to_local_minute(
                    mkt, bkt_end_slot
                ) - rth_slot_to_local_minute(mkt, last_sl_in_bkt)
                bkt_end_avail_ns = max(
                    int(b_avail_ts[j]),
                    int(avail[e_j - 1]) + max(0, int(loc_diff_min)) * _NS_PER_MIN,
                )
                # P0-6 (Pass 3C): NEVER backdate bucket finalization from a later bucket's arrival!
                # Finalize strictly by bucket's own closing slot, explicit session_complete, or
                # explicit deterministic as_of_ts_ns clock!
                if as_of_ts_ns is not None:
                    is_fin_j = bkt_end_avail_ns <= int(as_of_ts_ns)
                else:
                    is_fin_j = (last_sl_in_bkt >= bkt_end_slot) or sess_closed
                b_fin[j] = is_fin_j
                if is_fin_j and last_sl_in_bkt < bkt_end_slot:
                    b_avail_ts[j] = bkt_end_avail_ns

        keep_b = np.ones(k, dtype=np.bool_) if include_provisional else b_fin
        out[lbl] = {
            "bucket_id": b_id[keep_b],
            "bar_start_ts_ns": b_start_ts[keep_b],
            "avail_ts_ns": b_avail_ts[keep_b],
            "open": b_open[keep_b],
            "high": b_high[keep_b],
            "low": b_low[keep_b],
            "close": b_close[keep_b],
            "volume": b_vol[keep_b],
            "vwap": b_vwap[keep_b],
            "n_1m_bars": (ends - starts).astype(np.int32)[keep_b],
            "is_finalized": b_fin[keep_b],
            "is_auction": b_auc[keep_b],
        }
    return out


# ---------------------------------------------------------------------------
# 6. Strictly Causal Minute-by-Minute FP64 Feature Extractor
# ---------------------------------------------------------------------------


def _causal_rough_vol_h_from_abs_r(
    abs_r: np.ndarray,
    *,
    segment_id: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal intraday rough-vol increment roughness exponent ``H_rough[m]`` in (0, 1).

    Computes Gatheral-Jaisson-Rosenbaum (2018) variogram slope over lags ``q in {1, 2, 4, 8}``
    of log-volatility increments ``z[j] = log(|r[j]| + 1e-6)`` using ONLY ``0..m`` via FP64
    Neumaier prefix accumulation. When ``segment_id`` is provided, NEVER forms lag pairs across
    non-continuous trading segments (e.g. CN lunch break or opening auction -> continuous)!
    Emits ``0.5`` when ``m < 16`` or valid pairs are degenerate.
    """
    n = abs_r.shape[0]
    out = np.full(n, 0.5, dtype=np.float64)
    if n < 17:
        return out
    seg = (
        np.ones(n, dtype=np.int8)
        if segment_id is None
        else np.asarray(segment_id, dtype=np.int8).ravel()
    )
    z = np.log(np.maximum(abs_r, 0.0) + 1e-6)
    lags = (1, 2, 4, 8)
    log_lags = np.log(np.array(lags, dtype=np.float64))
    log_lag_mean = float(log_lags.mean())
    log_lag_var = float(np.sum((log_lags - log_lag_mean) ** 2))

    # Precompute strictly causal prefix sum & valid-pair count of (z[j] - z[j-q])^2 for each lag q
    pref_sq = np.zeros((len(lags), n), dtype=np.float64)
    pref_cnt = np.zeros((len(lags), n), dtype=np.int64)
    for li, q in enumerate(lags):
        diff_sq = np.zeros(n, dtype=np.float64)
        valid_q = np.zeros(n, dtype=np.int64)
        same_seg = seg[q:] == seg[:-q]
        diff_sq[q:] = np.where(same_seg, (z[q:] - z[:-q]) ** 2, 0.0)
        valid_q[q:] = same_seg.astype(np.int64)
        pref_sq[li] = neumaier_cumsum_1d(diff_sq)
        pref_cnt[li] = np.cumsum(valid_q, dtype=np.int64)

    for m in range(16, n):
        ys = np.empty(len(lags), dtype=np.float64)
        valid = True
        for li, _q in enumerate(lags):
            cnt = int(pref_cnt[li, m])
            if cnt < 2:
                valid = False
                break
            mq = pref_sq[li, m] / float(cnt)
            if mq <= 1e-24 or not math.isfinite(mq):
                valid = False
                break
            ys[li] = 0.5 * math.log(mq)  # E[(z_{t+q}-z_t)^2] ~ q^(2H) => 0.5*log(m_q) ~ H*log(q)
        if valid:
            ym = float(ys.mean())
            slope = float(np.sum((log_lags - log_lag_mean) * (ys - ym))) / log_lag_var
            if math.isfinite(slope):
                out[m] = min(max(slope, 0.01), 0.99)
    return out


@dataclass
class Causal1mSessionOutput:
    """Strictly causal FP64 minute-by-minute feature matrix & metadata for one asset-session."""

    features: np.ndarray  # float64 [M, len(CAUSAL_1M_FEATURE_NAMES)]
    feature_names: tuple[str, ...]
    avail_ts_ns: np.ndarray  # int64 [M]
    rth_slot: np.ndarray  # int32 [M]
    open_range_avail_flags: np.ndarray  # uint8 [M] bit0=5m, bit1=15m, bit2=30m
    close_window_avail_flags: np.ndarray  # uint8 [M] bit0=close15m, bit1=close30m
    close_window_avail_ts_ns: int  # -1 if partial/early-ending session!
    is_half_day: bool
    cleaner_counts: dict[str, int]
    session_summary: dict[str, float]
    is_partial_session: bool = False
    gap_fill_anchor_avail: bool = False
    last_clean_close: float | None = None
    is_auction_bar: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.bool_))
    tod_profile_scope: str = "none"


def extract_causal_1m_session_features(
    *,
    market: str,
    session_date: str,
    ts_ns: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    session_type: np.ndarray | None = None,
    bar_end_ts_ns: np.ndarray | None = None,
    quote_volume: np.ndarray | None = None,
    taker_buy_quote_volume: np.ndarray | None = None,
    prev_session_close: float | None = None,
    tod_vol_profile: np.ndarray | None = None,
    tod_profile_scope: str = "unknown",
    corporate_action_mask: np.ndarray | None = None,
    enforce_mode_a_seal: bool = False,
    jump_threshold: float = 0.50,
) -> Causal1mSessionOutput:
    """Extract all strictly causal minute-by-minute FP64 features for a single asset-session.

    Guarantees literal ``0.000e+00`` change at minutes ``0..m`` if ANY bar ``j > m`` is mutated!
    """
    mkt = market_from_str(market)
    cleaned = clean_1m_bars(
        market=mkt,
        session_date=session_date,
        ts_ns=ts_ns,
        open_p=open_p,
        high_p=high_p,
        low_p=low_p,
        close_p=close_p,
        volume=volume,
        session_type=session_type,
        bar_end_ts_ns=bar_end_ts_ns,
        corporate_action_mask=corporate_action_mask,
        jump_threshold=jump_threshold,
        enforce_mode_a_seal=enforce_mode_a_seal,
        keep_zero_volume_bars=True,
    )
    km = cleaned.keep_mask
    n_feat = len(CAUSAL_1M_FEATURE_NAMES)
    m_len = int(km.sum())
    has_gap_anchor = bool(
        prev_session_close is not None
        and math.isfinite(prev_session_close)
        and prev_session_close > 0.0
    )
    if m_len == 0:
        return Causal1mSessionOutput(
            features=np.zeros((0, n_feat), dtype=np.float64),
            feature_names=CAUSAL_1M_FEATURE_NAMES,
            avail_ts_ns=np.zeros(0, dtype=np.int64),
            rth_slot=np.zeros(0, dtype=np.int32),
            open_range_avail_flags=np.zeros(0, dtype=np.uint8),
            close_window_avail_flags=np.zeros(0, dtype=np.uint8),
            close_window_avail_ts_ns=-1,
            is_half_day=cleaned.is_half_day,
            cleaner_counts=cleaned.counts,
            session_summary={},
            is_partial_session=True,
            gap_fill_anchor_avail=has_gap_anchor,
            last_clean_close=None,
            is_auction_bar=np.zeros(0, dtype=np.bool_),
            tod_profile_scope="none" if tod_vol_profile is None else str(tod_profile_scope),
        )

    o = np.asarray(open_p, dtype=np.float64).ravel()[km]
    h = np.asarray(high_p, dtype=np.float64).ravel()[km]
    lo = np.asarray(low_p, dtype=np.float64).ravel()[km]
    c = np.asarray(close_p, dtype=np.float64).ravel()[km]
    v_raw = np.asarray(volume, dtype=np.float64).ravel()[km]
    v = np.where(np.isfinite(v_raw) & (v_raw > 0.0), v_raw, 0.0)
    slots = cleaned.rth_slot[km]
    avail = cleaned.avail_ts_ns[km]
    seg_c = cleaned.segment_id[km]
    auc_c = cleaned.is_auction_bar[km]
    ts_clean = np.asarray(ts_ns, dtype=np.int64).ravel()[km]

    tp = (h + lo + c) / 3.0
    with np.errstate(over="ignore"):
        tp_v_raw = tp * v
    tp_v_fin = np.where(np.isfinite(tp_v_raw), tp_v_raw, np.finfo(np.float64).max)
    if quote_volume is not None:
        qv_raw = np.asarray(quote_volume, dtype=np.float64).ravel()[km]
        has_qv = np.isfinite(qv_raw) & (qv_raw > 0.0)
        dvol = np.where(has_qv, qv_raw, tp_v_fin)
    else:
        has_qv = np.zeros(m_len, dtype=np.bool_)
        dvol = tp_v_fin

    # Strictly causal 1m log returns obeying shared trading-segment continuity (no CN lunch bridge!)
    r_1m = np.empty(m_len, dtype=np.float64)
    contiguous = np.zeros(m_len, dtype=np.bool_)
    r_1m[0] = math.log(c[0] / o[0])
    for i in range(1, m_len):
        if seg_c[i] == seg_c[i - 1]:
            r_1m[i] = math.log(c[i] / c[i - 1])
            contiguous[i] = True
        else:
            r_1m[i] = math.log(c[i] / o[i])
            contiguous[i] = False

    # Prefix VWAP & TWAP via FP64 Neumaier compensated accumulation (Pass 5C P0-1: ZERO
    # whole-session lookahead! Run exact unmodified neumaier_cumsum_1d on 0..k_first-1 where
    # k_first is the first bar with v > 1e150, and engage online rescaling strictly starting AT
    # k_first from the exact Neumaier state at k_first-1 -> literal 0.000e+00 prefix invariance!)
    huge_v_idx = np.flatnonzero(v > 1e150)
    k_first_huge = int(huge_v_idx[0]) if huge_v_idx.shape[0] > 0 else m_len
    if k_first_huge == m_len:
        cum_vol = neumaier_cumsum_1d(v)
        cum_dvol = neumaier_cumsum_1d(dvol)
        vwap_prefix = np.where(cum_vol > 1e-12, cum_dvol / np.maximum(cum_vol, 1e-12), tp)
    else:
        cum_vol = np.empty(m_len, dtype=np.float64)
        cum_dvol = np.empty(m_len, dtype=np.float64)
        vwap_prefix = np.empty(m_len, dtype=np.float64)
        if k_first_huge > 0:
            cv_pre = neumaier_cumsum_1d(v[:k_first_huge])
            cdv_pre = neumaier_cumsum_1d(dvol[:k_first_huge])
            cum_vol[:k_first_huge] = cv_pre
            cum_dvol[:k_first_huge] = cdv_pre
            vwap_prefix[:k_first_huge] = np.where(
                cv_pre > 1e-12, cdv_pre / np.maximum(cv_pre, 1e-12), tp[:k_first_huge]
            )
            cv_sc = float(cv_pre[-1])
            cdv_sc = float(cdv_pre[-1])
        else:
            cv_sc = 0.0
            cdv_sc = 0.0
        sc_run = 1.0
        f64_max = float(np.finfo(np.float64).max)
        for i in range(k_first_huge, m_len):
            vi = float(v[i])
            if vi > sc_run and vi > 1e150:
                ratio = sc_run / vi
                cv_sc *= ratio
                cdv_sc *= ratio
                sc_run = vi
            vi_s = vi / sc_run
            dvi_s = (
                (float(qv_raw[i]) / sc_run)
                if (quote_volume is not None and has_qv[i])
                else (float(tp[i]) * vi_s)
            )
            cv_sc += vi_s
            cdv_sc += dvi_s
            with np.errstate(over="ignore"):
                cv_raw = cv_sc * sc_run
                cdv_raw = cdv_sc * sc_run
            cum_vol[i] = cv_raw if (math.isfinite(cv_raw) and cv_raw <= f64_max) else f64_max
            cum_dvol[i] = cdv_raw if (math.isfinite(cdv_raw) and cdv_raw <= f64_max) else f64_max
            vwap_prefix[i] = (
                (cdv_sc / cv_sc) if (cv_sc > 0.0 and cum_vol[i] > 1e-12) else float(tp[i])
            )
    cum_tp = neumaier_cumsum_1d(tp)
    idx_1b = np.arange(1, m_len + 1, dtype=np.float64)
    twap_prefix = cum_tp / idx_1b

    # Causal prefix volume ratio vs strictly lagged 20-session same-minute profile
    vol_ratio_causal = np.zeros(m_len, dtype=np.float64)
    cum_vol_ratio_causal = np.ones(m_len, dtype=np.float64)
    if tod_vol_profile is not None:
        tod_arr = np.asarray(tod_vol_profile, dtype=np.float64).ravel()
        max_slot = tod_arr.shape[0] - 1
        tod_at_bar = np.array(
            [tod_arr[s] if 0 <= s <= max_slot else np.nan for s in slots], dtype=np.float64
        )
        has_tod = np.isfinite(tod_at_bar) & (tod_at_bar > 0.0)
        cum_tod = neumaier_cumsum_1d(np.where(has_tod, tod_at_bar, 0.0))
        prefix_mean_vol = cum_vol / idx_1b
        fallback_ratio = np.where(
            prefix_mean_vol > 1e-12, v / np.maximum(prefix_mean_vol, 1e-12), 0.0
        )
        vol_ratio_causal = np.where(has_tod, v / np.where(has_tod, tod_at_bar, 1.0), fallback_ratio)
        cum_vol_ratio_causal = np.where(cum_tod > 1e-12, cum_vol / np.maximum(cum_tod, 1e-12), 1.0)
    else:
        prefix_mean_vol = cum_vol / idx_1b
        vol_ratio_causal = np.where(
            prefix_mean_vol > 1e-12, v / np.maximum(prefix_mean_vol, 1e-12), 0.0
        )

    # Exact Volatility Decomposition: RS+, RS-, RV_1m (RS+ + RS- == RV_1m IDENTICALLY!), BV, JV
    r2 = r_1m * r_1m
    rs_pos = neumaier_cumsum_1d(np.where(r_1m > 0.0, r2, 0.0))
    rs_neg = neumaier_cumsum_1d(np.where(r_1m < 0.0, r2, 0.0))
    rv_1m = rs_pos + rs_neg  # guarantees exact identity RS+ + RS- == RV_1m to 0 ULP!
    signed_jump = rs_pos - rs_neg

    bv_terms = np.zeros(m_len, dtype=np.float64)
    if m_len > 1:
        bv_terms[1:] = np.where(contiguous[1:], np.abs(r_1m[1:]) * np.abs(r_1m[:-1]), 0.0)
    bv_1m = _HALF_PI * neumaier_cumsum_1d(bv_terms)
    jv_1m = np.maximum(rv_1m - bv_1m, 0.0)

    # Realized Skewness & Kurtosis (Amaya et al. 2015, strictly causal FP64 Neumaier)
    cum_r3 = neumaier_cumsum_1d(r2 * r_1m)
    cum_r4 = neumaier_cumsum_1d(r2 * r2)
    rskew_1m = np.where(
        (idx_1b >= 3.0) & (rv_1m > 1e-24),
        np.sqrt(idx_1b) * cum_r3 / np.maximum(rv_1m, 1e-24) ** 1.5,
        0.0,
    )
    rkurt_1m = np.where(
        (idx_1b >= 4.0) & (rv_1m > 1e-24),
        idx_1b * cum_r4 / np.maximum(rv_1m * rv_1m, 1e-48),
        0.0,
    )

    # Roll (1984) Effective Spread via strictly causal online FP64 covariance Cov(r_j, r_{j-1})
    roll_spread_1m = np.zeros(m_len, dtype=np.float64)
    cov_n = 0
    mx = 0.0
    my = 0.0
    c_xy = 0.0
    for i in range(1, m_len):
        if contiguous[i]:
            x = float(r_1m[i])
            y = float(r_1m[i - 1])
            cov_n += 1
            dx = x - mx
            mx += dx / float(cov_n)
            dy = y - my
            my += dy / float(cov_n)
            c_xy += dx * (y - my)
        if cov_n >= 2:
            cov_est = c_xy / float(cov_n - 1)
            roll_spread_1m[i] = 2.0 * math.sqrt(max(-cov_est, 0.0))

    # Order-Flow Imbalance (OFI_1m): exact taker flow when available & finite, else Lee-Ready tick
    # rule obeying shared segment continuity (resets cleanly at CN lunch break!). Missing / NaN
    # taker-buy fields fall back to the tick sign IDENTICALLY to the SQL & bulk engines (P1 new).
    tick_sign = np.zeros(m_len, dtype=np.float64)
    last_sign = 0.0
    for i in range(m_len):
        if not contiguous[i]:
            # Start of session or new trading segment (e.g. CN PM after lunch): DO NOT carry
            # sign or compare against pre-lunch close!
            last_sign = 0.0
            diff = c[i] - o[i]
        else:
            diff = c[i] - c[i - 1]
            if diff == 0.0:
                diff = c[i] - o[i]
        if diff > 0.0:
            last_sign = 1.0
        elif diff < 0.0:
            last_sign = -1.0
        tick_sign[i] = last_sign
    tbq_arr = (
        np.asarray(taker_buy_quote_volume, dtype=np.float64).ravel()[km]
        if taker_buy_quote_volume is not None
        else None
    )
    if k_first_huge == m_len:
        signed_dv = tick_sign * dvol
        if tbq_arr is not None:
            signed_dv = np.where(
                np.isfinite(tbq_arr) & (dvol > 0.0),
                2.0 * np.clip(np.where(np.isfinite(tbq_arr), tbq_arr, 0.0), 0.0, dvol) - dvol,
                signed_dv,
            )
        cum_signed_dv = neumaier_cumsum_1d(signed_dv)
        ofi_1m = np.where(
            cum_dvol > 1e-12,
            np.clip(cum_signed_dv / np.maximum(cum_dvol, 1e-12), -1.0, 1.0),
            0.0,
        )
    else:
        ofi_1m = np.zeros(m_len, dtype=np.float64)
        if k_first_huge > 0:
            sdv_pre = tick_sign[:k_first_huge] * dvol[:k_first_huge]
            if tbq_arr is not None:
                tbq_pre = tbq_arr[:k_first_huge]
                dv_pre = dvol[:k_first_huge]
                sdv_pre = np.where(
                    np.isfinite(tbq_pre) & (dv_pre > 0.0),
                    2.0 * np.clip(np.where(np.isfinite(tbq_pre), tbq_pre, 0.0), 0.0, dv_pre)
                    - dv_pre,
                    sdv_pre,
                )
            csdv_pre = neumaier_cumsum_1d(sdv_pre)
            cdv_pre_o = cum_dvol[:k_first_huge]
            ofi_1m[:k_first_huge] = np.where(
                cdv_pre_o > 1e-12,
                np.clip(csdv_pre / np.maximum(cdv_pre_o, 1e-12), -1.0, 1.0),
                0.0,
            )
            cdv_o = float(cdv_pre_o[-1])
            csdv_o = float(csdv_pre[-1])
        else:
            cdv_o = 0.0
            csdv_o = 0.0
        sc_ofi = 1.0
        for i in range(k_first_huge, m_len):
            vi = float(v[i])
            if vi > sc_ofi and vi > 1e150:
                ratio = sc_ofi / vi
                cdv_o *= ratio
                csdv_o *= ratio
                sc_ofi = vi
            vi_s = vi / sc_ofi
            dvi_s = (
                (float(qv_raw[i]) / sc_ofi)
                if (quote_volume is not None and has_qv[i])
                else (float(tp[i]) * vi_s)
            )
            if tbq_arr is not None and np.isfinite(tbq_arr[i]) and dvi_s > 0.0:
                tbq_s = min(max(float(tbq_arr[i]) / sc_ofi, 0.0), dvi_s)
                sdvi_s = 2.0 * tbq_s - dvi_s
            else:
                sdvi_s = float(tick_sign[i]) * dvi_s
            cdv_o += dvi_s
            csdv_o += sdvi_s
            if cum_dvol[i] > 1e-12 and cdv_o > 0.0:
                ofi_1m[i] = float(np.clip(csdv_o / cdv_o, -1.0, 1.0))

    # Kyle's Lambda (|r_1m| / sqrt(dollar_vol_1m)) & Amihud-1m (|r_1m| / dollar_vol_1m)
    has_dvol = dvol > 1e-12
    cum_active_v = neumaier_cumsum_1d(has_dvol.astype(np.float64))
    kyle_bar = np.where(has_dvol, np.abs(r_1m) / np.sqrt(np.where(has_dvol, dvol, 1.0)), 0.0)
    amihud_bar = np.where(has_dvol, np.abs(r_1m) / np.where(has_dvol, dvol, 1.0), 0.0)
    kyle_lambda_1m = np.where(
        cum_active_v > 0.0, neumaier_cumsum_1d(kyle_bar) / np.maximum(cum_active_v, 1.0), 0.0
    )
    amihud_1m = np.where(
        cum_active_v > 0.0, neumaier_cumsum_1d(amihud_bar) / np.maximum(cum_active_v, 1.0), 0.0
    )

    # Range-Based 1m Volatility Estimators (Parkinson, Garman-Klass, Rogers-Satchell)
    log_h = np.log(h)
    log_l = np.log(lo)
    log_o = np.log(o)
    log_c = np.log(c)
    log_hl = log_h - log_l
    log_co = log_c - log_o
    pk_1m = _PK_INV_DENOM * neumaier_cumsum_1d(log_hl * log_hl)
    gk_bar = np.maximum(0.5 * (log_hl * log_hl) - _GK_COEFF * (log_co * log_co), 0.0)
    gk_1m = neumaier_cumsum_1d(gk_bar)
    rs_bar = np.maximum((log_h - log_c) * (log_h - log_o) + (log_l - log_c) * (log_l - log_o), 0.0)
    rs_1m = neumaier_cumsum_1d(rs_bar)

    # Opening-Range (first 5m / 15m / 30m) & Close-Window (last 15m / 30m) — STRICTLY CAUSAL!
    # NEVER fabricate an opening-range return/flag if NO clean print occurred inside that window!
    s_day = iso_to_epoch_day(session_date)
    sess_last_slot = session_last_rth_slot(mkt, s_day)
    if mkt == "CN":
        o5_end, o15_end, o30_end = 5, 15, 30
    else:
        o5_end, o15_end, o30_end = 4, 14, 29

    close15_start_slot = max(0, sess_last_slot - 14)
    close30_start_slot = max(0, sess_last_slot - 29)

    open_5m_ret = np.zeros(m_len, dtype=np.float64)
    open_15m_ret = np.zeros(m_len, dtype=np.float64)
    open_30m_ret = np.zeros(m_len, dtype=np.float64)
    open_flags = np.zeros(m_len, dtype=np.uint8)

    close_15m_ret = np.zeros(m_len, dtype=np.float64)
    close_30m_ret = np.zeros(m_len, dtype=np.float64)
    close_flags = np.zeros(m_len, dtype=np.uint8)

    o0 = float(o[0])
    locked_o5: float | None = None
    locked_o15: float | None = None
    locked_o30: float | None = None
    c15_anchor: float | None = None
    c30_anchor: float | None = None
    last_c_before_c15 = o0
    last_c_before_c30 = o0

    for i in range(m_len):
        s_i = int(slots[i])
        c_i = float(c[i])
        ret_so_far = math.log(c_i / o0)
        if s_i <= o5_end:
            locked_o5 = ret_so_far
        if s_i >= o5_end and locked_o5 is not None:
            open_5m_ret[i] = locked_o5
            open_flags[i] |= 1

        if s_i <= o15_end:
            locked_o15 = ret_so_far
        if s_i >= o15_end and locked_o15 is not None:
            open_15m_ret[i] = locked_o15
            open_flags[i] |= 2

        if s_i <= o30_end:
            locked_o30 = ret_so_far
        if s_i >= o30_end and locked_o30 is not None:
            open_30m_ret[i] = locked_o30
            open_flags[i] |= 4

        # Close windows: strictly 0.0 before entering the window!
        if s_i < close30_start_slot:
            last_c_before_c30 = c_i
        else:
            if c30_anchor is None:
                c30_anchor = last_c_before_c30 if i > 0 else float(o[i])
            close_30m_ret[i] = math.log(c_i / c30_anchor)
            close_flags[i] |= 2

        if s_i < close15_start_slot:
            last_c_before_c15 = c_i
        else:
            if c15_anchor is None:
                c15_anchor = last_c_before_c15 if i > 0 else float(o[i])
            close_15m_ret[i] = math.log(c_i / c15_anchor)
            close_flags[i] |= 1

    # Intraday Path Geometry: running high/low minute index, drawdown, VWAP z-score, gap-fill
    running_high = np.empty(m_len, dtype=np.float64)
    running_low = np.empty(m_len, dtype=np.float64)
    running_high_min_idx = np.empty(m_len, dtype=np.float64)
    running_low_min_idx = np.empty(m_len, dtype=np.float64)
    cur_h = -1.0
    cur_l = math.inf
    cur_h_slot = int(slots[0])
    cur_l_slot = int(slots[0])
    for i in range(m_len):
        if h[i] > cur_h:
            cur_h = float(h[i])
            cur_h_slot = int(slots[i])
        if lo[i] < cur_l:
            cur_l = float(lo[i])
            cur_l_slot = int(slots[i])
        running_high[i] = cur_h
        running_low[i] = cur_l
        running_high_min_idx[i] = float(cur_h_slot)
        running_low_min_idx[i] = float(cur_l_slot)

    running_dd_from_high = np.minimum((c - running_high) / np.maximum(running_high, 1e-12), 0.0)

    _, welford_std_tp = welford_prefix_mean_std_1d(tp)
    vwap_zscore = np.where(
        welford_std_tp > 1e-12 * c,
        (c - vwap_prefix) / np.maximum(welford_std_tp, 1e-12 * c),
        0.0,
    )

    gap_fill_ratio = np.zeros(m_len, dtype=np.float64)
    if has_gap_anchor:
        if prev_session_close is None:
            raise RuntimeError("has_gap_anchor is True but prev_session_close is None")
        gap = o0 - float(prev_session_close)
        if abs(gap) > 1e-8 * float(prev_session_close):
            if gap > 0.0:
                gap_fill_ratio = np.clip((o0 - running_low) / gap, 0.0, 1.0)
            else:
                gap_fill_ratio = np.clip((running_high - o0) / (-gap), 0.0, 1.0)

    # Strictly causal multi-scale RV (5m, 15m, 30m, 1h, 4h) at EVERY minute m using ONLY 0..m!
    # For CN: slot 0 (09:30 auction) sits in bucket -1; continuous slots 1..240 -> (slot-1)//step.
    rv_scales: dict[int, np.ndarray] = {}
    for step in (5, 15, 30, 60, 240):
        rv_sc = np.zeros(m_len, dtype=np.float64)
        done_sum = 0.0
        done_comp = 0.0
        cur_bucket = (
            -1
            if (mkt == "CN" and int(slots[0]) == 0)
            else ((int(slots[0]) - 1) // step if mkt == "CN" else int(slots[0]) // step)
        )
        cur_sum = 0.0
        cur_comp = 0.0
        for i in range(m_len):
            s_i = int(slots[i])
            b_i = (
                -1
                if (mkt == "CN" and s_i == 0)
                else ((s_i - 1) // step if mkt == "CN" else s_i // step)
            )
            ri = float(r_1m[i])
            if b_i != cur_bucket:
                b_ret = cur_sum + cur_comp
                val = b_ret * b_ret
                t_s = done_sum + val
                if abs(done_sum) >= abs(val):
                    done_comp += (done_sum - t_s) + val
                else:
                    done_comp += (val - t_s) + done_sum
                done_sum = t_s
                cur_bucket = b_i
                cur_sum = ri
                cur_comp = 0.0
            else:
                t_c = cur_sum + ri
                if abs(cur_sum) >= abs(ri):
                    cur_comp += (cur_sum - t_c) + ri
                else:
                    cur_comp += (ri - t_c) + cur_sum
                cur_sum = t_c
            cur_ret = cur_sum + cur_comp
            rv_sc[i] = (done_sum + done_comp) + cur_ret * cur_ret
        rv_scales[step] = rv_sc

    # Causal rough-vol increment roughness exponent (segment-aware: never bridges CN lunch!)
    rough_vol_h_1m = _causal_rough_vol_h_from_abs_r(np.abs(r_1m), segment_id=seg_c)

    feats = np.column_stack(
        [
            r_1m,
            vwap_prefix,
            twap_prefix,
            vol_ratio_causal,
            cum_vol_ratio_causal,
            rv_1m,
            bv_1m,
            jv_1m,
            rs_pos,
            rs_neg,
            signed_jump,
            rskew_1m,
            rkurt_1m,
            roll_spread_1m,
            ofi_1m,
            kyle_lambda_1m,
            amihud_1m,
            pk_1m,
            gk_1m,
            rs_1m,
            open_5m_ret,
            open_15m_ret,
            open_30m_ret,
            close_15m_ret,
            close_30m_ret,
            running_high_min_idx,
            running_low_min_idx,
            running_dd_from_high,
            vwap_zscore,
            gap_fill_ratio,
            rv_scales[5],
            rv_scales[15],
            rv_scales[30],
            rv_scales[60],
            rv_scales[240],
            rough_vol_h_1m,
        ]
    )
    if feats.dtype != np.float64 or feats.shape != (m_len, n_feat):
        raise RuntimeError(
            f"Unexpected causal 1m features array: dtype={feats.dtype}, shape={feats.shape}, "
            f"expected float64 ({m_len}, {n_feat})"
        )

    # Final EOD session & close-window finalization clock (P0-1, Pass 2C):
    # An early end is only knowable at the scheduled exchange close, so the session-level
    # classification is ALWAYS stamped at max(sched_close, max_obs_avail) — except the a-priori
    # Mode A seal truncation (known before any data). Zero tolerance: COMPLETE iff the final clean
    # bar completes exactly at the scheduled close.
    last = m_len - 1
    sched_close_ns = session_close_ts_ns(mkt, s_day)
    max_obs_avail_ns = (
        int(cleaned.avail_ts_ns.max()) if cleaned.avail_ts_ns.size > 0 else int(avail[last])
    )
    is_seal_trunc = bool(enforce_mode_a_seal and sched_close_ns >= SEAL_CUTOFF_TS_NS)
    is_partial = bool(is_seal_trunc or (int(avail[last]) < sched_close_ns))
    if is_seal_trunc:
        # P0-5 (Pass 3C): Stamp seal-truncated daily aggregate unconditionally at the fixed,
        # pre-known Mode A cutoff finalization clock (SEAL_CUTOFF_TS_NS - 60s = 23:59:00Z),
        # so appending later eligible bars on 2023-12-31 NEVER moves the daily row's timestamp!
        seal_fin_ns = SEAL_CUTOFF_TS_NS - _BAR_CLOSE_OFFSET_NS
        final_avail_ns = max(seal_fin_ns, int(avail[last]), max_obs_avail_ns)
    else:
        final_avail_ns = max(sched_close_ns, max_obs_avail_ns)
    if is_partial:
        close_win_avail_ns = -1  # explicitly withheld on partial / early-ending tape!
        sum_c15 = 0.0
        sum_c30 = 0.0
    else:
        close_win_avail_ns = sched_close_ns
        sum_c15 = float(close_15m_ret[last])
        sum_c30 = float(close_30m_ret[last])

    summary = {
        "n_bars_clean": float(m_len),
        "rv_1m": float(rv_1m[last]),
        "bv_1m": float(bv_1m[last]),
        "jv_1m": float(jv_1m[last]),
        "rs_pos": float(rs_pos[last]),
        "rs_neg": float(rs_neg[last]),
        "signed_jump": float(signed_jump[last]),
        "rskew_1m": float(rskew_1m[last]),
        "rkurt_1m": float(rkurt_1m[last]),
        "roll_spread_1m": float(roll_spread_1m[last]),
        "ofi_1m": float(ofi_1m[last]),
        "kyle_lambda_1m": float(kyle_lambda_1m[last]),
        "amihud_1m": float(amihud_1m[last]),
        "pk_1m": float(pk_1m[last]),
        "gk_1m": float(gk_1m[last]),
        "rs_1m": float(rs_1m[last]),
        "open_5m_ret": float(open_5m_ret[last]),
        "open_15m_ret": float(open_15m_ret[last]),
        "open_30m_ret": float(open_30m_ret[last]),
        "close_15m_ret": sum_c15,
        "close_30m_ret": sum_c30,
        "running_high_min_idx": float(running_high_min_idx[last]),
        "running_low_min_idx": float(running_low_min_idx[last]),
        "max_dd_from_high": float(np.min(running_dd_from_high)),
        "vwap_zscore_close": float(vwap_zscore[last]),
        "gap_fill_ratio": float(gap_fill_ratio[last]),
        "gap_fill_anchor_avail": 1.0 if has_gap_anchor else 0.0,
        "rv_5m": float(rv_scales[5][last]),
        "rv_15m": float(rv_scales[15][last]),
        "rv_30m": float(rv_scales[30][last]),
        "rv_1h": float(rv_scales[60][last]),
        "rv_4h": float(rv_scales[240][last]),
        "rough_vol_h_1m": float(rough_vol_h_1m[last]),
        "vwap_rel_close": float((c[last] - vwap_prefix[last]) / max(vwap_prefix[last], 1e-12)),
        "tot_volume": float(cum_vol[last]),
        "tot_dollar_vol": float(cum_dvol[last]),
        "avail_ts_ns": float(final_avail_ns),
        "close_window_avail_ts_ns": float(close_win_avail_ns),
        "is_partial_session": 1.0 if is_partial else 0.0,
        "last_clean_close": float(c[last]),
        "ts_last_ns": float(ts_clean[last]),
    }

    return Causal1mSessionOutput(
        features=feats,
        feature_names=CAUSAL_1M_FEATURE_NAMES,
        avail_ts_ns=avail,
        rth_slot=slots,
        open_range_avail_flags=open_flags,
        close_window_avail_flags=close_flags,
        close_window_avail_ts_ns=int(close_win_avail_ns),
        is_half_day=cleaned.is_half_day,
        cleaner_counts=cleaned.counts,
        session_summary=summary,
        is_partial_session=is_partial,
        gap_fill_anchor_avail=has_gap_anchor,
        last_clean_close=float(c[last]),
        is_auction_bar=auc_c,
        tod_profile_scope="none" if tod_vol_profile is None else str(tod_profile_scope),
    )


def _is_lexicographically_orderable_date_stat(val: Any) -> bool:
    """Return True iff Parquet min/max statistic preserves chronological order (S1-P2-08).

    Native dates/datetimes/integers preserve order, as do ISO/numeric year-first strings
    (``YYYY...``). Month-name strings (e.g. ``"Apr 01, 2024"``) compare alphabetically in
    Parquet footers and MUST trigger a full column scan instead of trusting footer bounds.
    """
    if isinstance(val, (bytes, bytearray)):
        try:
            val = val.decode("utf-8")
        except UnicodeDecodeError:
            return False
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return False
        if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-" and s[:4].isdigit():
            try:
                dt.date.fromisoformat(s[:10])
            except ValueError:
                return False
            return True
        if len(s) == 8 and s.isdigit():
            try:
                dt.date.fromisoformat(f"{s[:4]}-{s[4:6]}-{s[6:8]}")
            except ValueError:
                return False
            return True
        if len(s) == 7 and s[4:5] == "-" and s[:4].isdigit() and s[5:7].isdigit():
            return 1 <= int(s[5:7]) <= 12
        if len(s) == 6 and s.isdigit():
            return 1 <= int(s[4:6]) <= 12
        return len(s) == 4 and s.isdigit() and 1800 <= int(s) <= 2100
    return isinstance(val, (dt.date, dt.datetime))


def _normalize_orderable_session_date_stat(val: Any) -> str | None:
    """Decode an orderable Parquet session_date min/max stat to ``YYYY-MM-DD`` or ``None``."""
    if not _is_lexicographically_orderable_date_stat(val):
        return None
    if isinstance(val, (bytes, bytearray)):
        val = val.decode("utf-8")
    if isinstance(val, dt.datetime):
        return val.date().isoformat()
    if isinstance(val, dt.date):
        return val.isoformat()
    s = str(val).strip()
    if len(s) >= 10 and s[4:5] == "-" and s[7:8] == "-":
        return s[:10]
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return None


def _parquet_session_date_bounds(path: Path) -> tuple[str | None, str | None]:
    """Return ``(min_session_date, max_session_date)`` from parquet row-group stats in O(RGs)."""
    try:
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        if "session_date" not in names or pf.metadata is None:
            return None, None
        di = names.index("session_date")
        mn_s: str | None = None
        mx_s: str | None = None
        for rg_i in range(pf.metadata.num_row_groups):
            st = pf.metadata.row_group(rg_i).column(di).statistics
            if st is None or not st.has_min_max:
                return None, None
            lo = _normalize_orderable_session_date_stat(st.min)
            hi = _normalize_orderable_session_date_stat(st.max)
            if lo is None or hi is None:
                return None, None
            if mn_s is None or lo < mn_s:
                mn_s = lo
            if mx_s is None or hi > mx_s:
                mx_s = hi
        return mn_s, mx_s
    except (OSError, pa.ArrowException, ValueError, TypeError, KeyError, UnicodeError):
        return None, None


def compute_single_asset_lagged_tod_profile(
    raw_parquet_path: Path | Sequence[Path],
    *,
    market: str,
    ticker: str,
    session_date: str,
    window: int = 20,
    min_obs: int = 3,
    enforce_mode_a_seal: bool = False,
    min_date_inclusive: str | None = None,
    forbid_reserve: bool = False,
) -> tuple[np.ndarray | None, float | None]:
    """Shared strictly causal single-asset lagged TOD & accepted prior-close resolver.

    Fixes Pass 3C P0-4, P1-6, P1-7:
    - Orders candidate archives strictly by deterministic canonical path (NEVER by unfiltered
      whole-file max date, so appending unrelated future rows NEVER changes tie-breaking!).
    - Enforces ``min_date_inclusive`` (e.g. ``2024-01-01`` in Mode B) so Mode B never leaks
      pre-2024 sibling files.
    - Scans candidate prior dates **backwards** (newest to oldest) until finding an accepted clean
      prior close AND collecting up to ``window`` clean TOD dates (so 20 all-rejected dates NEVER
      evict an older accepted close!).
    - Enforces strict ``avail_ts_ns < session_open_ts_ns`` for EVERY TOD slot (including Crypto
      slot 1439, excluding any ``d-1`` date with only a midnight-completing bar!).
    """
    mkt = market_from_str(market)
    s_day = iso_to_epoch_day(session_date)
    sess_open_ns = session_open_ts_ns(mkt, s_day)
    if isinstance(raw_parquet_path, (str, Path)):
        raw_paths = [Path(raw_parquet_path)]
    else:
        raw_paths = [Path(p) for p in raw_parquet_path]

    max_date_cutoff = min(session_date, SEAL_DATE_ISO) if enforce_mode_a_seal else session_date
    if min_date_inclusive is not None and max_date_cutoff <= min_date_inclusive:
        return None, None

    # Deduplicate & order strictly by deterministic canonical path (NEVER whole-file max date! P0-4)
    seen_real: set[str] = set()
    cand_paths: list[Path] = []
    for rp in raw_paths:
        if not rp.is_file():
            continue
        rkey = str(rp.resolve())
        if rkey in seen_real:
            continue
        seen_real.add(rkey)
        mn_d, mx_d = _parquet_session_date_bounds(rp)
        if mn_d is not None and mn_d >= max_date_cutoff:
            continue
        if min_date_inclusive is not None and mx_d is not None and mx_d < min_date_inclusive:
            continue
        if (
            forbid_reserve
            and mn_d is not None
            and mx_d is not None
            and mn_d >= RESERVE_START_DATE_ISO
            and mx_d <= RESERVE_END_DATE_ISO
        ):
            continue
        cand_paths.append(rp)

    if not cand_paths:
        return None, None
    cand_paths.sort(key=lambda p: str(p.resolve()))

    need_dates = window + (1 if mkt == "CRYPTO" else 0)
    per_date_frames: dict[str, list[pd.DataFrame]] = {}

    for rp in cand_paths:
        pf = pq.ParquetFile(rp)
        cols = set(pf.schema_arrow.names)
        t_col = "symbol" if "symbol" in cols else ("ticker" if "ticker" in cols else None)
        if t_col is None or "session_date" not in cols:
            continue
        read_cols = [
            c_n
            for c_n in (
                t_col,
                "session_date",
                "bar_start_ts_ms",
                "bar_end_ts_ms",
                "timestamp_utc",
                "session_type",
                "open",
                "high",
                "low",
                "close",
                "volume",
            )
            if c_n in cols
        ]
        flt: list[tuple[str, str, Any]] = [
            (t_col, "==", ticker),
            ("session_date", "<", max_date_cutoff),
        ]
        if min_date_inclusive is not None:
            flt.append(("session_date", ">=", min_date_inclusive))
        tbl = pq.read_table(rp, columns=read_cols, filters=flt)
        if tbl.num_rows == 0:
            continue
        df_p = tbl.to_pandas()
        df_p["_sd_norm"] = df_p["session_date"].astype(str).str[:10]
        m_dt = df_p["_sd_norm"] < max_date_cutoff
        if min_date_inclusive is not None:
            m_dt &= df_p["_sd_norm"] >= min_date_inclusive
        if forbid_reserve:
            m_dt &= ~(
                (df_p["_sd_norm"] >= RESERVE_START_DATE_ISO)
                & (df_p["_sd_norm"] <= RESERVE_END_DATE_ISO)
            )
        df_p = df_p.loc[m_dt]
        if df_p.empty:
            continue
        for d_iso, grp in df_p.groupby("_sd_norm", sort=False):
            per_date_frames.setdefault(str(d_iso), []).append(grp)

    if not per_date_frames:
        return None, None

    # Scan prior dates BACKWARDS (newest -> oldest) so all-rejected dates never evict an older
    # accepted prior close or shrink the clean TOD window (Pass 3C P1-6)!
    prior_dates_desc = sorted(per_date_frames.keys(), reverse=True)
    n_slots = (
        US_REGULAR_SLOTS
        if mkt == "US"
        else (CN_REGULAR_SLOTS if mkt == "CN" else CRYPTO_REGULAR_SLOTS)
    )
    vol_rows_desc: list[np.ndarray] = []
    last_accepted_close: float | None = None
    ts_ns_t = pa.timestamp("ns", tz="UTC")

    for d_prev in prior_dates_desc:
        if len(vol_rows_desc) >= need_dates and last_accepted_close is not None:
            break
        f_list = per_date_frames[d_prev]
        sub = f_list[0] if len(f_list) == 1 else pd.concat(f_list, ignore_index=True)
        if sub.empty:
            continue
        if "bar_start_ts_ms" in sub.columns:
            ts_p = sub["bar_start_ts_ms"].to_numpy(dtype=np.int64) * 1_000_000
            bend_p = (
                sub["bar_end_ts_ms"].to_numpy(dtype=np.int64) * 1_000_000
                if "bar_end_ts_ms" in sub.columns
                else None
            )
            st_p = None
        else:
            ts_p = (
                pa.Array.from_pandas(sub["timestamp_utc"])
                .cast(ts_ns_t)
                .to_numpy(zero_copy_only=False)
                .view("int64")
            )
            bend_p = None
            st_p = (
                sub["session_type"].to_numpy(dtype=np.int8)
                if "session_type" in sub.columns
                else None
            )

        order = np.argsort(ts_p, kind="mergesort")
        ts_p = ts_p[order]
        bend_p = bend_p[order] if bend_p is not None else None
        st_p = st_p[order] if st_p is not None else None
        o_p = sub["open"].to_numpy(dtype=np.float64)[order]
        h_p = sub["high"].to_numpy(dtype=np.float64)[order]
        l_p = sub["low"].to_numpy(dtype=np.float64)[order]
        c_p = sub["close"].to_numpy(dtype=np.float64)[order]
        v_p = sub["volume"].to_numpy(dtype=np.float64)[order]

        if enforce_mode_a_seal:
            keep_a, _ = filter_mode_a_boundary_bars(mkt, ts_p, bar_end_ts_ns=bend_p)
            if not np.any(keep_a):
                continue
            ts_p = ts_p[keep_a]
            bend_p = bend_p[keep_a] if bend_p is not None else None
            st_p = st_p[keep_a] if st_p is not None else None
            o_p, h_p, l_p, c_p, v_p = (
                o_p[keep_a],
                h_p[keep_a],
                l_p[keep_a],
                c_p[keep_a],
                v_p[keep_a],
            )

        cl = clean_1m_bars(
            market=mkt,
            session_date=d_prev,
            ts_ns=ts_p,
            open_p=o_p,
            high_p=h_p,
            low_p=l_p,
            close_p=c_p,
            volume=v_p,
            session_type=st_p,
            bar_end_ts_ns=bend_p,
            enforce_mode_a_seal=enforce_mode_a_seal,
        )
        km = cl.keep_mask
        if not np.any(km):
            continue
        # Accepted prior close anchor completes <= session_open_ns (available before bar 0 closes!)
        if last_accepted_close is None:
            ok_close = km & (cl.avail_ts_ns <= sess_open_ns)
            if np.any(ok_close):
                last_accepted_close = float(c_p[ok_close][-1])
        # Strict `< session_open_ns` for every TOD slot (excludes Crypto d-1 23:59 bar!)
        if len(vol_rows_desc) < need_dates:
            ok_tod = km & (cl.avail_ts_ns < sess_open_ns)
            if not np.any(ok_tod):
                continue
            vec = np.zeros(n_slots, dtype=np.float64)
            sl_ok = cl.rth_slot[ok_tod]
            v_ok = np.where(np.isfinite(v_p[ok_tod]) & (v_p[ok_tod] > 0.0), v_p[ok_tod], 0.0)
            in_b = (sl_ok >= 0) & (sl_ok < n_slots)
            np.add.at(vec, sl_ok[in_b], v_ok[in_b])
            if mkt == "CRYPTO" and iso_to_epoch_day(d_prev) == s_day - 1:
                vec[CRYPTO_REGULAR_SLOTS - 1] = np.nan
            vol_rows_desc.append(vec)

    if len(vol_rows_desc) < min_obs:
        return None, last_accepted_close
    vol_rows = list(reversed(vol_rows_desc))
    mat = np.vstack(vol_rows)
    if mkt == "CRYPTO" and mat.shape[0] > window:
        prof = np.full(n_slots, np.nan, dtype=np.float64)
        p_main = build_lagged_tod_minute_profile(
            np.vstack([mat[-window:, :-1], np.zeros((1, n_slots - 1), dtype=np.float64)]),
            window=window,
            min_obs=min_obs,
        )[-1]
        prof[:-1] = p_main
        s_last = mat[:-1, -1:] if np.isnan(mat[-1, -1]) else mat[-window:, -1:]
        p_last = build_lagged_tod_minute_profile(
            np.vstack([s_last[-window:], np.zeros((1, 1), dtype=np.float64)]),
            window=window,
            min_obs=min_obs,
        )[-1, 0]
        prof[-1] = p_last
        return prof, last_accepted_close
    padded = np.vstack([mat[-window:], np.zeros((1, n_slots), dtype=np.float64)])
    prof_all = build_lagged_tod_minute_profile(padded, window=window, min_obs=min_obs)
    return prof_all[-1], last_accepted_close


# ---------------------------------------------------------------------------
# 7. Gate A Positive-Control Afternoon-Volume Leak Detector (1m)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateA1mLeakReport:
    """Result of positive-control Gate A leak test on 1m causal extractor vs legacy EOD denom."""

    passed: bool
    cutoff_minute: int
    n_minutes: int
    causal_max_morning_abs_diff: float
    per_feature_max_diff: dict[str, float]
    legacy_full_day_vol_max_diff: float
    positive_control_detected_leak: bool
    truncation_max_morning_abs_diff: float = 0.0
    aux_fields_identical: bool = True
    crypto_mutation_max_abs_diff: float = 0.0


def compute_legacy_full_day_vol_ratio(volume: np.ndarray) -> np.ndarray:
    """Legacy leaky full-day volume denominator (used strictly as Gate A positive control!)."""
    v = np.maximum(np.asarray(volume, dtype=np.float64).ravel(), 0.0)
    tot = max(float(v.sum()), 1e-12)
    return (v / tot) * float(v.shape[0])


def run_gate_a_1m_positive_control(
    *,
    n_minutes: int = 390,
    cutoff_minute: int = 120,
    afternoon_vol_multiplier: float = 100.0,
    afternoon_price_multiplier: float = 1.40,
    seed: int = 17,
) -> GateA1mLeakReport:
    """Prove literal ``0.000e+00`` morning invariance across ALL per-minute fields (both under
    afternoon mutation AND under afternoon truncation) while legacy full-day volume denominator
    FAILS catastrophically on the exact same shock.
    """
    rng = np.random.default_rng(seed)
    session_date = "2023-06-15"  # Regular US EDT session (UTC-4, 09:30 ET = 13:30 UTC)
    start_dt = dt.datetime(2023, 6, 15, 13, 30, tzinfo=dt.UTC)
    start_ns = int(start_dt.timestamp()) * 1_000_000_000
    ts_ns = start_ns + np.arange(n_minutes, dtype=np.int64) * _NS_PER_MIN

    log_ret = rng.normal(0.0, 0.001, size=n_minutes)
    c = 100.0 * np.exp(np.cumsum(log_ret))
    o = np.concatenate(([100.0], c[:-1]))
    spread = rng.uniform(0.02, 0.15, size=n_minutes)
    h = np.maximum(o, c) + spread
    lo = np.maximum(np.minimum(o, c) - spread, 1e-3)
    v = rng.uniform(5_000.0, 25_000.0, size=n_minutes)
    tod_ref = np.full(n_minutes, 15_000.0, dtype=np.float64)

    mut_o, mut_h, mut_l, mut_c, mut_v = o.copy(), h.copy(), lo.copy(), c.copy(), v.copy()
    aft = slice(cutoff_minute + 1, n_minutes)
    mut_o[aft] *= afternoon_price_multiplier
    mut_h[aft] *= afternoon_price_multiplier
    mut_l[aft] *= afternoon_price_multiplier
    mut_c[aft] *= afternoon_price_multiplier
    mut_v[aft] *= afternoon_vol_multiplier

    base_out = extract_causal_1m_session_features(
        market="US",
        session_date=session_date,
        ts_ns=ts_ns,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v,
        prev_session_close=99.5,
        tod_vol_profile=tod_ref,
        enforce_mode_a_seal=True,
    )
    mut_out = extract_causal_1m_session_features(
        market="US",
        session_date=session_date,
        ts_ns=ts_ns,
        open_p=mut_o,
        high_p=mut_h,
        low_p=mut_l,
        close_p=mut_c,
        volume=mut_v,
        prev_session_close=99.5,
        tod_vol_profile=tod_ref,
        enforce_mode_a_seal=True,
    )
    morn = slice(0, cutoff_minute + 1)
    trunc_out = extract_causal_1m_session_features(
        market="US",
        session_date=session_date,
        ts_ns=ts_ns[morn],
        open_p=o[morn],
        high_p=h[morn],
        low_p=lo[morn],
        close_p=c[morn],
        volume=v[morn],
        prev_session_close=99.5,
        tod_vol_profile=tod_ref,
        enforce_mode_a_seal=True,
    )

    diff = np.abs(base_out.features[morn] - mut_out.features[morn])
    trunc_diff = np.abs(base_out.features[morn] - trunc_out.features)
    per_feat = {
        name: float(max(diff[:, idx].max(), trunc_diff[:, idx].max()))
        for idx, name in enumerate(CAUSAL_1M_FEATURE_NAMES)
    }
    max_causal_diff = float(diff.max())
    max_trunc_diff = float(trunc_diff.max())

    # Compare EVERY per-minute auxiliary output field across full, mutated, AND truncated tapes!
    aux_identical = (
        np.array_equal(base_out.avail_ts_ns[morn], mut_out.avail_ts_ns[morn])
        and np.array_equal(base_out.avail_ts_ns[morn], trunc_out.avail_ts_ns)
        and np.array_equal(base_out.rth_slot[morn], mut_out.rth_slot[morn])
        and np.array_equal(base_out.rth_slot[morn], trunc_out.rth_slot)
        and np.array_equal(
            base_out.open_range_avail_flags[morn], mut_out.open_range_avail_flags[morn]
        )
        and np.array_equal(base_out.open_range_avail_flags[morn], trunc_out.open_range_avail_flags)
        and np.array_equal(
            base_out.close_window_avail_flags[morn], mut_out.close_window_avail_flags[morn]
        )
        and np.array_equal(
            base_out.close_window_avail_flags[morn], trunc_out.close_window_avail_flags
        )
        and np.array_equal(base_out.is_auction_bar[morn], mut_out.is_auction_bar[morn])
        and np.array_equal(base_out.is_auction_bar[morn], trunc_out.is_auction_bar)
        and (base_out.gap_fill_anchor_avail == mut_out.gap_fill_anchor_avail)
        and (base_out.gap_fill_anchor_avail == trunc_out.gap_fill_anchor_avail)
        and (base_out.is_half_day == mut_out.is_half_day == trunc_out.is_half_day)
    )

    # Also verify Crypto 1m schema under BOTH afternoon mutation AND truncation (Pass 3C P1-1!)
    cr_t0 = int(dt.datetime(2023, 12, 15, 0, 0, tzinfo=dt.UTC).timestamp()) * 1_000_000_000
    cr_ts = cr_t0 + np.arange(n_minutes, dtype=np.int64) * _NS_PER_MIN
    cr_bend = cr_ts + 59_999_000_000
    cr_qv = c * v
    cr_tbq = 0.55 * cr_qv
    cr_qv_m = mut_c * mut_v
    cr_tbq_m = 0.55 * cr_qv_m
    cr_tod = np.full(CRYPTO_REGULAR_SLOTS, 15_000.0, dtype=np.float64)
    cr_base = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-15",
        ts_ns=cr_ts,
        open_p=o,
        high_p=h,
        low_p=lo,
        close_p=c,
        volume=v,
        bar_end_ts_ns=cr_bend,
        quote_volume=cr_qv,
        taker_buy_quote_volume=cr_tbq,
        prev_session_close=99.5,
        tod_vol_profile=cr_tod,
        enforce_mode_a_seal=True,
    )
    cr_mut = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-15",
        ts_ns=cr_ts,
        open_p=mut_o,
        high_p=mut_h,
        low_p=mut_l,
        close_p=mut_c,
        volume=mut_v,
        bar_end_ts_ns=cr_bend,
        quote_volume=cr_qv_m,
        taker_buy_quote_volume=cr_tbq_m,
        prev_session_close=99.5,
        tod_vol_profile=cr_tod,
        enforce_mode_a_seal=True,
    )
    cr_trunc = extract_causal_1m_session_features(
        market="CRYPTO",
        session_date="2023-12-15",
        ts_ns=cr_ts[morn],
        open_p=o[morn],
        high_p=h[morn],
        low_p=lo[morn],
        close_p=c[morn],
        volume=v[morn],
        bar_end_ts_ns=cr_bend[morn],
        quote_volume=cr_qv[morn],
        taker_buy_quote_volume=cr_tbq[morn],
        prev_session_close=99.5,
        tod_vol_profile=cr_tod,
        enforce_mode_a_seal=True,
    )
    cr_mut_diff = float(
        max(
            np.abs(cr_base.features[morn] - cr_mut.features[morn]).max(),
            np.abs(cr_base.features[morn] - cr_trunc.features).max(),
        )
    )
    aux_identical = (
        aux_identical
        and np.array_equal(cr_base.avail_ts_ns[morn], cr_mut.avail_ts_ns[morn])
        and np.array_equal(cr_base.avail_ts_ns[morn], cr_trunc.avail_ts_ns)
        and np.array_equal(cr_base.rth_slot[morn], cr_mut.rth_slot[morn])
        and np.array_equal(cr_base.rth_slot[morn], cr_trunc.rth_slot)
        and np.array_equal(
            cr_base.open_range_avail_flags[morn], cr_mut.open_range_avail_flags[morn]
        )
        and np.array_equal(cr_base.open_range_avail_flags[morn], cr_trunc.open_range_avail_flags)
        and np.array_equal(
            cr_base.close_window_avail_flags[morn], cr_mut.close_window_avail_flags[morn]
        )
        and np.array_equal(
            cr_base.close_window_avail_flags[morn], cr_trunc.close_window_avail_flags
        )
        and (cr_base.gap_fill_anchor_avail == cr_mut.gap_fill_anchor_avail)
        and (cr_base.gap_fill_anchor_avail == cr_trunc.gap_fill_anchor_avail)
    )

    # Positive control on legacy full-day denominator
    leg_base = compute_legacy_full_day_vol_ratio(v)
    leg_mut = compute_legacy_full_day_vol_ratio(mut_v)
    leg_diff = float(np.abs(leg_base[morn] - leg_mut[morn]).max())
    pos_ok = leg_diff > 0.50

    return GateA1mLeakReport(
        passed=(
            max_causal_diff == 0.0
            and max_trunc_diff == 0.0
            and cr_mut_diff == 0.0
            and aux_identical
            and pos_ok
        ),
        cutoff_minute=cutoff_minute,
        n_minutes=n_minutes,
        causal_max_morning_abs_diff=max_causal_diff,
        per_feature_max_diff=per_feat,
        legacy_full_day_vol_max_diff=leg_diff,
        positive_control_detected_leak=pos_ok,
        truncation_max_morning_abs_diff=max_trunc_diff,
        aux_fields_identical=aux_identical,
        crypto_mutation_max_abs_diff=cr_mut_diff,
    )


# ---------------------------------------------------------------------------
# 8. Honest Pre-1992 (US) / Pre-2006 (CN) [ERA_ABSENT]=-1 Bridge
# ---------------------------------------------------------------------------


def build_pre1992_era_absent_bridge(
    *,
    us_century_parquet: Path | None = None,
    cn_century_parquet: Path | None = None,
    cn_modern_manifest: Path | None = None,
) -> pd.DataFrame:
    """Emit explicit ``[ERA_ABSENT] = -1`` / ``intraday_1m_avail = 0`` records for pre-1m eras.

    Covers:
    - US ``1926-01-01 .. 1991-12-31`` (verified daily calendar from ``century_pre2000_panel_US``
      or ``XNYS`` exchange calendar when running standalone).
    - CN ``1990-12-19 .. 2005-12-31`` (verified union of ``century_pre2000_panel_CN`` for
      ``1990–1999`` AND ``dataset_v14_complete/store/CN/modern/manifest.json`` for ``2000–2005``
      — 1,442 real sessions — or ``XSHG`` exchange calendar + 1990 launch dates when standalone).

    NEVER fabricates, interpolates, or synthesizes any 1m bar before real intraday tape inception,
    and NEVER invents trading-session markers on exchange holidays!
    """
    rows: list[dict[str, Any]] = []

    def _extract_parquet_dates(pq_path: Path | None, cutoff_iso: str) -> set[str]:
        if pq_path is None or not pq_path.is_file():
            return set()
        pf = pq.ParquetFile(pq_path)
        cols = set(pf.schema_arrow.names)
        date_col = (
            "date" if "date" in cols else ("session_date" if "session_date" in cols else None)
        )
        if date_col is not None:
            tbl = pq.read_table(pq_path, columns=[date_col])
            uniq = pc.unique(tbl[date_col]).to_pylist()
            return {str(x)[:10] for x in uniq if x is not None and str(x)[:10] < cutoff_iso}
        if "session_epoch" in cols:
            tbl = pq.read_table(pq_path, columns=["session_epoch"])
            uniq = pc.unique(tbl["session_epoch"]).to_pylist()
            cut_day = iso_to_epoch_day(cutoff_iso)
            return {epoch_day_to_iso(int(e)) for e in uniq if e is not None and int(e) < cut_day}
        return set()

    def _extract_manifest_dates(man_path: Path | None, lo_iso: str, hi_excl_iso: str) -> set[str]:
        if man_path is None or not man_path.is_file():
            return set()
        raw = json.loads(man_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        sessions = raw.get("sessions", [])
        lo_d = iso_to_epoch_day(lo_iso)
        hi_d = iso_to_epoch_day(hi_excl_iso)
        return {
            epoch_day_to_iso(int(s[3]))
            for s in sessions
            if len(s) >= 4 and lo_d <= int(s[3]) < hi_d
        }

    # US 1926-01-01 .. 1991-12-31
    us_set = _extract_parquet_dates(us_century_parquet, "1992-01-01")
    if not us_set:
        us_set = {
            epoch_day_to_iso(d)
            for d in get_exchange_open_days(
                "US", iso_to_epoch_day("1926-01-01"), iso_to_epoch_day("1991-12-31")
            )
        }
    us_dates = sorted(us_set)

    # CN 1990-12-19 .. 2005-12-31: ALWAYS cover BOTH 1990-1999 AND 2000-2005!
    cn_pre2000 = _extract_parquet_dates(cn_century_parquet, "2000-01-01")
    if not cn_pre2000:
        cn_pre2000 = {
            epoch_day_to_iso(d)
            for d in get_exchange_open_days(
                "CN", iso_to_epoch_day("1990-12-19"), iso_to_epoch_day("1999-12-31")
            )
        }
    cn_2000_2005 = _extract_manifest_dates(cn_modern_manifest, "2000-01-01", "2006-01-01")
    if not cn_2000_2005:
        # Also check if cn_century_parquet itself had >= 2000 dates; else verified XSHG calendar!
        cn_2000_2005 = {
            d for d in _extract_parquet_dates(cn_century_parquet, "2006-01-01") if d >= "2000-01-01"
        }
    if not cn_2000_2005:
        cn_2000_2005 = {
            epoch_day_to_iso(d)
            for d in get_exchange_open_days(
                "CN", iso_to_epoch_day("2000-01-01"), iso_to_epoch_day("2005-12-31")
            )
        }
    cn_dates = sorted(cn_pre2000 | cn_2000_2005)

    for market, era_label, d_list in (
        ("US", "US_ERA_ABSENT_1926_1991", us_dates),
        ("CN", "CN_ERA_ABSENT_1990_2005", cn_dates),
    ):
        mkt_id = int(market_to_id(market))
        for d_iso in d_list:
            e_day = iso_to_epoch_day(d_iso)
            close_ns = session_close_ts_ns(market, e_day)
            rec: dict[str, Any] = {
                "market": market,
                "market_id": np.int8(mkt_id),
                "era_bucket": era_label,
                "session_date": d_iso,
                "session_epoch_day": np.int32(e_day),
                "avail_ts_ns": np.int64(close_ns),
                "close_window_avail_ts_ns": np.int64(-1),
                "close_window_avail_flag": np.int8(0),
                "is_partial_session": False,
                "session_status": "ERA_ABSENT",
                "era_tag": np.int8(ERA_ABSENT),
                "intraday_1m_avail": np.int8(0),
                "absent_reason": np.int16(int(LabelAbsentReason.ERA_ABSENT)),
                "is_half_day": False,
                "n_assets_active": np.int32(0),
                "n_bars_1m_raw": np.int64(0),
                "n_bars_1m_clean": np.int64(0),
                "n_bars_1m_quarantined": np.int64(0),
                "n_bad_nonpos": np.int64(0),
                "n_bad_ohlc": np.int64(0),
                "n_bad_extreme_jump": np.int64(0),
                "n_bad_dup_nonmono": np.int64(0),
                "n_bad_zero_vol_halt": np.int64(0),
                "n_bad_outside_session": np.int64(0),
                "n_bad_after_half_day": np.int64(0),
                "n_bad_cn_lunch_viol": np.int64(0),
                "n_bad_misaligned": np.int64(0),
                "n_bad_malformed_end": np.int64(0),
                "sched_close_ts_ns": np.int64(close_ns),
                "max_clean_avail_ts_ns": np.int64(-1),
                "max_raw_avail_ts_ns": np.int64(-1),
                "total_volume": 0.0,
                "total_dollar_vol": 0.0,
            }
            for col in PER_ASSET_SESSION_FEATURE_COLS:
                rec[f"mean_{col}"] = 0.0
                rec[f"median_{col}"] = 0.0
            rows.append(rec)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. High-Speed Vectorized Full-File 1m Streaming Rescue Engine (Zero-Sort FP64)
# ---------------------------------------------------------------------------


def _segmented_cummax_idx(
    values: np.ndarray, starts: np.ndarray, seg_ids: np.ndarray
) -> np.ndarray:
    """Return per-bar index of running argmax inside each segment (exact, zero offset shifting).

    Uses an exact grouped ``cummax`` (no ``value + 64 * segment`` offsets, so nearby distinct
    highs can never be erased by floating-point cancellation, P2-1).
    """
    n = values.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    run_max = (
        pd.Series(np.asarray(values, dtype=np.float64))
        .groupby(np.asarray(seg_ids), sort=False)
        .cummax()
        .to_numpy()
    )
    is_new = np.empty(n, dtype=np.bool_)
    is_new[0] = True
    if n > 1:
        is_new[1:] = run_max[1:] > run_max[:-1]
    is_new[np.asarray(starts, dtype=np.int64)] = True
    cand = np.where(is_new, np.arange(n, dtype=np.int64), -1)
    return np.maximum.accumulate(cand)


def _extract_group_batch_vectorized(
    *,
    market: str,
    ticker_ids: np.ndarray,
    ticker_dict: list[str],
    session_dates_day: np.ndarray,
    ts_ns: np.ndarray,
    bar_end_ns: np.ndarray | None,
    session_type: np.ndarray,
    o: np.ndarray,
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    qvol: np.ndarray | None,
    tbqvol: np.ndarray | None,
    prev_ticker_close_state: dict[str, tuple[int, float, int]],
    enforce_mode_a_seal: bool,
    jump_threshold: float = 0.50,
    ohlc_tol: float = 1e-12,
) -> tuple[dict[str, np.ndarray], dict[int, dict[str, Any]], dict[tuple[int, int], list[float]]]:
    """Process a contiguous batch of complete ``(ticker, session_date)`` sessions in FP64 NumPy.

    Enforces deterministic ``(ticker, session_date, ts_ns, raw_rn)`` ordering, dated exchange open
    sessions (XNYS / XSHG), exact early-close times (13:00 & 14:00 ET), minute alignment,
    contractual bar-end validation, CN 241-slot auction + lunch-reset continuity, and accepted-tick
    jump comparison matching ``clean_1m_bars`` bit-for-bit.
    """
    n = ts_ns.shape[0]
    if n == 0:
        return {}, {}, {}

    mkt = market_from_str(market)

    # Consistent Mode A boundary handling (P0-4 & P2-2): drop ONLY CRYPTO 2023-12-31 23:59
    # boundary bar completing at exact SEAL_CUTOFF_TS_NS; preserve exact per-day exclusion counts!
    n_boundary_excl = 0
    bnd_excl_by_day: dict[int, int] = {}
    if enforce_mode_a_seal:
        keep_a, n_boundary_excl = filter_mode_a_boundary_bars(mkt, ts_ns, bar_end_ts_ns=bar_end_ns)
        if np.any(session_dates_day >= SEAL_EPOCH_DAY):
            raise SealViolationError(
                f"Mode A seal violated during bulk rescue of {mkt}: "
                f"max_day={int(session_dates_day.max())}"
            )
        if n_boundary_excl > 0:
            excl_days, excl_cnts = np.unique(session_dates_day[~keep_a], return_counts=True)
            for d_ex, c_ex in zip(excl_days.tolist(), excl_cnts.tolist(), strict=True):
                bnd_excl_by_day[int(d_ex)] = int(c_ex)
        if not np.any(keep_a):
            # Boundary-only batch: preserve the exact per-day exclusion counter!
            zero_keys = (
                "n_raw",
                "n_clean",
                "n_nonpos",
                "n_ohlc",
                "n_jump",
                "n_dup",
                "n_zvol",
                "n_outside",
                "n_after_half",
                "n_cn_lunch",
                "n_misaligned",
                "n_malformed_end",
            )
            bnd_counts: dict[int, dict[str, Any]] = {}
            for d_b, cnt_b in bnd_excl_by_day.items():
                ent: dict[str, Any] = {k: 0 for k in zero_keys}
                ent["max_raw_avail_ns"] = -(2**62)
                ent["n_boundary_excl"] = int(cnt_b)
                bnd_counts[int(d_b)] = ent
            return {}, bnd_counts, {}
        if not np.all(keep_a):
            ticker_ids = ticker_ids[keep_a]
            session_dates_day = session_dates_day[keep_a]
            ts_ns = ts_ns[keep_a]
            bar_end_ns = bar_end_ns[keep_a] if bar_end_ns is not None else None
            session_type = session_type[keep_a]
            o, h, lo, c, v = o[keep_a], h[keep_a], lo[keep_a], c[keep_a], v[keep_a]
            qvol = qvol[keep_a] if qvol is not None else None
            tbqvol = tbqvol[keep_a] if tbqvol is not None else None
            n = ts_ns.shape[0]

    # Unconditional canonical lexicographic ordering by (ticker, session_date, ts_ns, raw_rn)
    # (Pass 3C P0-2): NEVER skip sort for non-canonical contiguity or rely on first-appearance
    # ticker_id order! Guarantees bit-identical morning FP64 reductions across any afternoon edit.
    if n > 1:
        tk_sorted_order = sorted(range(len(ticker_dict)), key=ticker_dict.__getitem__)
        tk_lex_rank = np.empty(len(ticker_dict), dtype=np.int64)
        for rank_i, tid_i in enumerate(tk_sorted_order):
            tk_lex_rank[tid_i] = rank_i
        tk_rank_arr = tk_lex_rank[ticker_ids]
        canon_ok = bool(
            np.all(
                (tk_rank_arr[1:] > tk_rank_arr[:-1])
                | (
                    (tk_rank_arr[1:] == tk_rank_arr[:-1])
                    & (
                        (session_dates_day[1:] > session_dates_day[:-1])
                        | (
                            (session_dates_day[1:] == session_dates_day[:-1])
                            & (ts_ns[1:] >= ts_ns[:-1])
                        )
                    )
                )
            )
        )
        if not canon_ok:
            raw_rn = np.arange(n, dtype=np.int64)
            order = np.lexsort((raw_rn, ts_ns, session_dates_day, tk_rank_arr))
            ticker_ids = ticker_ids[order]
            session_dates_day = session_dates_day[order]
            ts_ns = ts_ns[order]
            bar_end_ns = bar_end_ns[order] if bar_end_ns is not None else None
            session_type = session_type[order]
            o, h, lo, c, v = o[order], h[order], lo[order], c[order], v[order]
            qvol = qvol[order] if qvol is not None else None
            tbqvol = tbqvol[order] if tbqvol is not None else None
    sess_key_raw = (ticker_ids.astype(np.int64) << 20) | (
        session_dates_day.astype(np.int64) + 65536
    )

    # Always compute contractual completion clock (P0-4)
    avail_all = bar_avail_ts_ns(mkt, ts_ns, bar_end_ts_ns=bar_end_ns)
    bad_misaligned = (ts_ns % _NS_PER_MIN) != 0
    bad_malformed_end = ~validate_bar_end_ts_ns(mkt, ts_ns, bar_end_ns)

    # Clock & exchange-calendar masks (P1-2, P1-3)
    off_arr = get_utc_offset_minutes(mkt, session_dates_day)
    loc_tot = (ts_ns // _NS_PER_MIN) + off_arr.astype(np.int64)
    loc_day = loc_tot // 1440
    loc_min = (loc_tot - loc_day * 1440).astype(np.int32)
    day_mis = loc_day != session_dates_day
    is_open_arr = is_exchange_open_day(mkt, session_dates_day)

    if mkt == "US":
        close_min_arr = us_session_close_local_min(session_dates_day)
        is_half = is_open_arr & (close_min_arr > 0) & (close_min_arr < 960)
        last_min_arr = np.where(close_min_arr > 0, close_min_arr - 1, US_CLOSE_LAST_MIN)
        in_full = (
            is_open_arr
            & (~day_mis)
            & (session_type == 0)
            & (loc_min >= US_OPEN_MIN)
            & (loc_min <= US_CLOSE_LAST_MIN)
        )
        bad_after_half = in_full & is_half & (loc_min > last_min_arr)
        bad_outside = ~in_full
        bad_cn_lunch = np.zeros(n, dtype=np.bool_)
    elif mkt == "CN":
        in_am = (
            is_open_arr
            & (~day_mis)
            & (session_type == 0)
            & (loc_min >= CN_AM_START_MIN)
            & (loc_min <= CN_AM_END_MIN)
        )
        in_pm = (
            is_open_arr
            & (~day_mis)
            & (session_type == 0)
            & (loc_min >= CN_PM_START_MIN)
            & (loc_min <= CN_PM_END_MIN)
        )
        bad_cn_lunch = (
            is_open_arr
            & (~day_mis)
            & (loc_min >= CN_LUNCH_START_MIN)
            & (loc_min <= CN_LUNCH_END_MIN)
        )
        bad_outside = (~in_am) & (~in_pm) & (~bad_cn_lunch)
        bad_after_half = np.zeros(n, dtype=np.bool_)
    else:
        bad_outside = day_mis | (loc_min < 0) | (loc_min >= 1440)
        bad_after_half = np.zeros(n, dtype=np.bool_)
        bad_cn_lunch = np.zeros(n, dtype=np.bool_)

    bad_nonpos = (
        (~np.isfinite(o))
        | (~np.isfinite(h))
        | (~np.isfinite(lo))
        | (~np.isfinite(c))
        | (o <= 0.0)
        | (h <= 0.0)
        | (lo <= 0.0)
        | (c <= 0.0)
    )
    bad_ohlc = (~bad_nonpos) & (
        (lo > np.minimum(o, c) + ohlc_tol) | (h < np.maximum(o, c) - ohlc_tol) | (h < lo - ohlc_tol)
    )
    bad_zvol = (~np.isfinite(v)) | (v <= 0.0)

    cand_ok = (
        (~bad_outside)
        & (~bad_after_half)
        & (~bad_cn_lunch)
        & (~bad_nonpos)
        & (~bad_ohlc)
        & (~bad_misaligned)
        & (~bad_malformed_end)
    )

    bad_dup = np.zeros(n, dtype=np.bool_)
    bad_jump = np.zeros(n, dtype=np.bool_)

    sl_all = local_minute_to_rth_slot(mkt, loc_min)
    tseg_all = trading_segment_id(mkt, sl_all)

    cand_idx = np.flatnonzero(cand_ok)
    if cand_idx.shape[0] > 0:
        # Exact joint accepted-tick duplicate + jump semantics shared with the scalar cleaner and
        # the DuckDB engine (P1-1): sessions containing any raw duplicate timestamp or raw jump
        # are replayed through the SAME sequential routine `_sequential_accepted_jump_rejections`.
        m_c = cand_idx.shape[0]
        c_key = sess_key_raw[cand_idx]
        c_ts = ts_ns[cand_idx]
        c_seg = tseg_all[cand_idx]
        c_c = c[cand_idx]
        c_o = o[cand_idx]
        same_s = np.zeros(m_c, dtype=np.bool_)
        if m_c > 1:
            same_s[1:] = c_key[1:] == c_key[:-1]
        raw_dup = np.zeros(m_c, dtype=np.bool_)
        same_seg = np.zeros(m_c, dtype=np.bool_)
        if m_c > 1:
            raw_dup[1:] = same_s[1:] & (c_ts[1:] <= c_ts[:-1])
            same_seg[1:] = same_s[1:] & (c_seg[1:] == c_seg[:-1])
        raw_lret = np.abs(np.log(c_c / c_o))
        if m_c > 1:
            cc_ret = np.abs(np.log(c_c[1:] / c_c[:-1]))
            raw_lret[1:] = np.where(same_seg[1:], cc_ret, raw_lret[1:])
        flag_rel = raw_dup | (raw_lret > jump_threshold)
        if bool(np.any(flag_rel)):
            aff_pos = np.flatnonzero(np.isin(c_key, np.unique(c_key[flag_rel])))
            dup_pos_list: list[int] = []
            rej_pos, _ = _sequential_accepted_jump_rejections(
                c_key[aff_pos],
                session_dates_day[cand_idx[aff_pos]],
                aff_pos,
                c_seg[aff_pos],
                c_o[aff_pos],
                c_c[aff_pos],
                jump_threshold,
                ts_ns=c_ts[aff_pos],
                dup_rns_out=dup_pos_list,
            )
            if rej_pos:
                rej_arr = np.asarray(rej_pos, dtype=np.int64)
                dup_arr = np.asarray(dup_pos_list, dtype=np.int64)
                jmp_arr = np.setdiff1d(rej_arr, dup_arr, assume_unique=True)
                bad_dup[cand_idx[dup_arr]] = True
                bad_jump[cand_idx[jmp_arr]] = True

    clean_mask = cand_ok & (~bad_dup) & (~bad_jump)

    # Zero-sort O(N) C-speed per-day quarantine counts & max_raw_avail_ns (P0-1)!
    day_bad_counts: dict[int, dict[str, Any]] = {}
    d_min_b = int(session_dates_day.min())
    d_max_b = int(session_dates_day.max())
    d_span = d_max_b - d_min_b + 1
    if 0 < d_span <= 4096:
        inv_days = (session_dates_day - d_min_b).astype(np.int32)
        uniq_days = np.arange(d_min_b, d_max_b + 1, dtype=np.int32)
        n_ud = d_span
    else:
        uniq_days, inv_days = np.unique(session_dates_day, return_inverse=True)
        n_ud = uniq_days.shape[0]
    bc_raw = np.bincount(inv_days, minlength=n_ud)
    nz_days = np.flatnonzero(bc_raw)
    bc_clean = np.bincount(inv_days, weights=clean_mask.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_nonpos = np.bincount(inv_days, weights=bad_nonpos.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_ohlc = np.bincount(inv_days, weights=bad_ohlc.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_jump = np.bincount(inv_days, weights=bad_jump.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_dup = np.bincount(inv_days, weights=bad_dup.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_zvol = np.bincount(inv_days, weights=bad_zvol.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_out = np.bincount(inv_days, weights=bad_outside.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_half = np.bincount(inv_days, weights=bad_after_half.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_lunch = np.bincount(inv_days, weights=bad_cn_lunch.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_mis = np.bincount(inv_days, weights=bad_misaligned.astype(np.int64), minlength=n_ud).astype(
        np.int64
    )
    bc_bend = np.bincount(
        inv_days, weights=bad_malformed_end.astype(np.int64), minlength=n_ud
    ).astype(np.int64)
    bc_max_avail = np.full(n_ud, -(2**62), dtype=np.int64)
    np.maximum.at(bc_max_avail, inv_days, avail_all)

    for d_pos in nz_days:
        dp = int(d_pos)
        d_val = int(uniq_days[dp])
        day_bad_counts[d_val] = {
            "n_raw": int(bc_raw[dp]),
            "n_clean": int(bc_clean[dp]),
            "n_nonpos": int(bc_nonpos[dp]),
            "n_ohlc": int(bc_ohlc[dp]),
            "n_jump": int(bc_jump[dp]),
            "n_dup": int(bc_dup[dp]),
            "n_zvol": int(bc_zvol[dp]),
            "n_outside": int(bc_out[dp]),
            "n_after_half": int(bc_half[dp]),
            "n_cn_lunch": int(bc_lunch[dp]),
            "n_misaligned": int(bc_mis[dp]),
            "n_malformed_end": int(bc_bend[dp]),
            "max_raw_avail_ns": int(bc_max_avail[dp]),
            "n_boundary_excl": int(bnd_excl_by_day.get(d_val, 0)),
        }
    # Attribute boundary exclusions for dates that had zero surviving bars to their EXACT date!
    for d_ex, cnt_ex in bnd_excl_by_day.items():
        if d_ex not in day_bad_counts:
            day_bad_counts[d_ex] = {
                "n_raw": 0,
                "n_clean": 0,
                "n_nonpos": 0,
                "n_ohlc": 0,
                "n_jump": 0,
                "n_dup": 0,
                "n_zvol": 0,
                "n_outside": 0,
                "n_after_half": 0,
                "n_cn_lunch": 0,
                "n_misaligned": 0,
                "n_malformed_end": 0,
                "max_raw_avail_ns": -(2**62),
                "n_boundary_excl": int(cnt_ex),
            }

    # Filter down to clean bars for FP64 feature extraction
    idx_c = np.flatnonzero(clean_mask)
    m_all = idx_c.shape[0]
    if m_all == 0:
        return {}, day_bad_counts, {}

    key_c = sess_key_raw[idx_c]
    tk_id_c = ticker_ids[idx_c]
    dy_c = session_dates_day[idx_c]
    av_c = avail_all[idx_c]
    sl_c = sl_all[idx_c]
    tseg_c = tseg_all[idx_c]
    o_c = o[idx_c]
    h_c = h[idx_c]
    lo_c = lo[idx_c]
    c_c = c[idx_c]
    v_c = np.where(np.isfinite(v[idx_c]) & (v[idx_c] > 0.0), v[idx_c], 0.0)
    tp_c = (h_c + lo_c + c_c) / 3.0
    with np.errstate(over="ignore"):
        tp_v_raw = tp_c * v_c
    tp_v_fin = np.where(np.isfinite(tp_v_raw), tp_v_raw, np.finfo(np.float64).max)
    if qvol is not None:
        qv_c = qvol[idx_c]
        has_qv = np.isfinite(qv_c) & (qv_c > 0.0)
        dv_c = np.where(has_qv, qv_c, tp_v_fin)
    else:
        has_qv = np.zeros(m_all, dtype=np.bool_)
        dv_c = tp_v_fin

    # Clean session boundaries in pure C int64 comparison
    is_new_c = np.empty(m_all, dtype=np.bool_)
    is_new_c[0] = True
    if m_all > 1:
        is_new_c[1:] = key_c[1:] != key_c[:-1]
    starts = np.flatnonzero(is_new_c)
    ends = np.append(starts[1:], m_all)
    counts = (ends - starts).astype(np.int32)
    n_sess = starts.shape[0]
    seg_ids = np.repeat(np.arange(n_sess, dtype=np.int32), counts)

    # Pass 4C P2-3: Scale-invariant v_safe / dv_safe per session so extreme volume (e.g. 1e308)
    # NEVER overflows tp * v or sum(v) into +inf / NaN in ofi_1m, vwap_zscore_close, vwap_rel_close!
    sess_max_v = np.maximum.reduceat(v_c, starts)
    sess_v_scale = np.where(sess_max_v > 1e150, sess_max_v, 1.0)
    bar_v_scale = np.repeat(sess_v_scale, counts)
    v_safe = v_c / bar_v_scale
    if qvol is not None:
        qv_c = qvol[idx_c]
        dv_safe = np.where(has_qv, qv_c / bar_v_scale, tp_c * v_safe)
    else:
        dv_safe = tp_c * v_safe

    # Single-pass log prices & shared segment continuity (P1-3)
    log_o = np.log(o_c)
    log_h = np.log(h_c)
    log_l = np.log(lo_c)
    log_c = np.log(c_c)

    contig = np.zeros(m_all, dtype=np.bool_)
    if m_all > 1:
        contig[1:] = (~is_new_c[1:]) & (tseg_c[1:] == tseg_c[:-1])
    is_seg_start = ~contig

    r_1m = np.empty(m_all, dtype=np.float64)
    r_1m[0] = log_c[0] - log_o[0]
    if m_all > 1:
        r_1m[1:] = np.where(contig[1:], log_c[1:] - log_c[:-1], log_c[1:] - log_o[1:])

    r2 = r_1m * r_1m
    abs_r = np.abs(r_1m)

    rs_pos_s = np.add.reduceat(np.where(r_1m > 0.0, r2, 0.0), starts)
    rs_neg_s = np.add.reduceat(np.where(r_1m < 0.0, r2, 0.0), starts)
    rv_1m_s = rs_pos_s + rs_neg_s
    signed_jump_s = rs_pos_s - rs_neg_s

    bv_term = np.zeros(m_all, dtype=np.float64)
    if m_all > 1:
        bv_term[1:] = np.where(contig[1:], abs_r[1:] * abs_r[:-1], 0.0)
    bv_1m_s = _HALF_PI * np.add.reduceat(bv_term, starts)
    jv_1m_s = np.maximum(rv_1m_s - bv_1m_s, 0.0)

    m3_s = np.add.reduceat(r2 * r_1m, starts)
    m4_s = np.add.reduceat(r2 * r2, starts)
    cnt_f = counts.astype(np.float64)
    rskew_s = np.where(
        (cnt_f >= 3.0) & (rv_1m_s > 1e-24),
        np.sqrt(cnt_f) * m3_s / np.maximum(rv_1m_s, 1e-24) ** 1.5,
        0.0,
    )
    rkurt_s = np.where(
        (cnt_f >= 4.0) & (rv_1m_s > 1e-24),
        cnt_f * m4_s / np.maximum(rv_1m_s * rv_1m_s, 1e-48),
        0.0,
    )

    prev_r = np.zeros(m_all, dtype=np.float64)
    if m_all > 1:
        prev_r[1:] = np.where(contig[1:], r_1m[:-1], 0.0)
    rx = np.where(contig, r_1m, 0.0)
    ry = np.where(contig, prev_r, 0.0)
    c_cnt = np.add.reduceat(contig.astype(np.float64), starts)
    sum_x = np.add.reduceat(rx, starts)
    sum_y = np.add.reduceat(ry, starts)
    sum_xy = np.add.reduceat(rx * ry, starts)
    cov1 = np.where(
        c_cnt >= 2.0,
        (sum_xy - (sum_x * sum_y) / np.maximum(c_cnt, 1.0)) / np.maximum(c_cnt - 1.0, 1.0),
        0.0,
    )
    roll_s = 2.0 * np.sqrt(np.maximum(-cov1, 0.0))

    # Unified Lee-Ready tick-rule OFI obeying segment reset (P1-3, P1-5, P2-3 overflow-safe);
    # NaN / missing taker-buy quote volume falls back to the carried tick sign identically across
    # SQL, NumPy & scalar engines.
    with np.errstate(over="ignore"):
        tot_vol_s = np.minimum(np.add.reduceat(v_c, starts), np.finfo(np.float64).max)
        tot_dvol_s = np.minimum(np.add.reduceat(dv_c, starts), np.finfo(np.float64).max)
    tot_vol_safe = np.add.reduceat(v_safe, starts)
    tot_dvol_safe = np.add.reduceat(dv_safe, starts)
    diff_c = np.empty(m_all, dtype=np.float64)
    diff_c[0] = c_c[0] - o_c[0]
    if m_all > 1:
        dc = np.where(contig[1:], c_c[1:] - c_c[:-1], c_c[1:] - o_c[1:])
        diff_c[1:] = np.where(dc != 0.0, dc, c_c[1:] - o_c[1:])
    raw_sgn = np.sign(diff_c)
    bar_idx_all = np.arange(m_all, dtype=np.int64)
    carry_src = np.maximum.accumulate(np.where((raw_sgn != 0.0) | is_seg_start, bar_idx_all, 0))
    sgn_c = raw_sgn[carry_src]
    sdv_c = sgn_c * dv_c
    sdv_safe = sgn_c * dv_safe
    if tbqvol is not None:
        tbq_c = tbqvol[idx_c]
        tbq_ok = np.isfinite(tbq_c) & (dv_c > 0.0)
        sdv_c = np.where(
            tbq_ok, 2.0 * np.clip(np.where(tbq_ok, tbq_c, 0.0), 0.0, dv_c) - dv_c, sdv_c
        )
        tbq_safe = np.where(tbq_ok, tbq_c / bar_v_scale, 0.0)
        sdv_safe = np.where(tbq_ok, 2.0 * np.clip(tbq_safe, 0.0, dv_safe) - dv_safe, sdv_safe)
    ofi_s = np.where(
        tot_dvol_s > 1e-12,
        np.clip(np.add.reduceat(sdv_safe, starts) / np.maximum(tot_dvol_safe, 1e-300), -1.0, 1.0),
        0.0,
    )

    has_dv = dv_c > 1e-12
    act_dv_s = np.maximum(np.add.reduceat(has_dv.astype(np.float64), starts), 1.0)
    kyle_s = (
        np.add.reduceat(np.where(has_dv, abs_r / np.sqrt(np.where(has_dv, dv_c, 1.0)), 0.0), starts)
        / act_dv_s
    )
    amihud_s = (
        np.add.reduceat(np.where(has_dv, abs_r / np.where(has_dv, dv_c, 1.0), 0.0), starts)
        / act_dv_s
    )

    log_hl = log_h - log_l
    log_co = log_c - log_o
    pk_s = _PK_INV_DENOM * np.add.reduceat(log_hl * log_hl, starts)
    gk_s = np.add.reduceat(
        np.maximum(0.5 * (log_hl * log_hl) - _GK_COEFF * (log_co * log_co), 0.0), starts
    )
    rs_s = np.add.reduceat(
        np.maximum((log_h - log_c) * (log_h - log_o) + (log_l - log_c) * (log_l - log_o), 0.0),
        starts,
    )

    vwap_s = np.where(
        tot_vol_s > 1e-12, tot_dvol_safe / np.maximum(tot_vol_safe, 1e-300), tp_c[ends - 1]
    )
    twap_s = np.add.reduceat(tp_c, starts) / cnt_f
    tp_centered = tp_c - np.repeat(twap_s, counts)
    tp_var_s = np.where(
        cnt_f >= 2.0,
        np.add.reduceat(tp_centered * tp_centered, starts) / np.maximum(cnt_f - 1.0, 1.0),
        0.0,
    )
    tp_std_s = np.sqrt(np.maximum(tp_var_s, 0.0))
    c_last = c_c[ends - 1]
    vwap_z_s = np.where(
        tp_std_s > 1e-12 * c_last, (c_last - vwap_s) / np.maximum(tp_std_s, 1e-12 * c_last), 0.0
    )
    vwap_rel_s = (c_last - vwap_s) / np.maximum(vwap_s, 1e-12)

    run_h_idx = _segmented_cummax_idx(h_c, starts, seg_ids)
    # P2-1 (Pass 3C): exact price-space negation (no log() rounding ties on adjacent lows!)
    run_l_idx = _segmented_cummax_idx(-lo_c, starts, seg_ids)
    run_h_px = h_c[run_h_idx]
    dd_bar = np.minimum((c_c - run_h_px) / np.maximum(run_h_px, 1e-12), 0.0)
    max_dd_s = np.minimum.reduceat(dd_bar, starts)
    high_min_idx_s = sl_c[run_h_idx[ends - 1]].astype(np.float64)
    low_min_idx_s = sl_c[run_l_idx[ends - 1]].astype(np.float64)
    sess_high_s = h_c[run_h_idx[ends - 1]]
    sess_low_s = lo_c[run_l_idx[ends - 1]]

    sess_tk_ids = tk_id_c[starts]
    sess_tk = np.array([ticker_dict[int(tid)] for tid in sess_tk_ids], dtype=object)
    sess_dy = dy_c[starts]
    sess_o0 = o_c[starts]
    sess_log_o0 = log_o[starts]
    sess_avail = av_c[ends - 1]
    sess_max_sl = np.maximum.reduceat(sl_c, starts).astype(np.int32)

    if mkt == "US":
        c_min_s = us_session_close_local_min(sess_dy)
        sess_half = (c_min_s > 0) & (c_min_s < 960)
        sess_last_sl = np.where(
            c_min_s > 0, c_min_s - 1 - US_OPEN_MIN, US_REGULAR_SLOTS - 1
        ).astype(np.int32)
    elif mkt == "CN":
        sess_half = np.zeros(n_sess, dtype=np.bool_)
        sess_last_sl = np.full(n_sess, CN_REGULAR_SLOTS - 1, dtype=np.int32)
    else:
        sess_half = np.zeros(n_sess, dtype=np.bool_)
        sess_last_sl = np.full(n_sess, CRYPTO_REGULAR_SLOTS - 1, dtype=np.int32)

    bar_pos = np.arange(m_all, dtype=np.int64)
    o5_lim, o15_lim, o30_lim = (5, 15, 30) if mkt == "CN" else (4, 14, 29)
    open_5m_s = np.zeros(n_sess, dtype=np.float64)
    open_15m_s = np.zeros(n_sess, dtype=np.float64)
    open_30m_s = np.zeros(n_sess, dtype=np.float64)
    for k_slot, target in ((o5_lim, open_5m_s), (o15_lim, open_15m_s), (o30_lim, open_30m_s)):
        last_in_win = np.maximum.reduceat(np.where(sl_c <= k_slot, bar_pos, -1), starts)
        # Reconcile sparse opening return across scalar, NumPy & DuckDB (P1-4):
        # only finalized once the opening window slot k_slot has been reached (matches open_flags!)
        has_w = (last_in_win >= 0) & (sess_max_sl >= k_slot)
        target[has_w] = log_c[last_in_win[has_w]] - sess_log_o0[has_w]

    last_sl_per_bar = np.repeat(sess_last_sl, counts)
    c15_start_per_bar = np.maximum(0, last_sl_per_bar - 14)
    c30_start_per_bar = np.maximum(0, last_sl_per_bar - 29)
    close_15m_s = np.zeros(n_sess, dtype=np.float64)
    close_30m_s = np.zeros(n_sess, dtype=np.float64)
    for start_bar_lim, target in (
        (c15_start_per_bar, close_15m_s),
        (c30_start_per_bar, close_30m_s),
    ):
        in_cw = sl_c >= start_bar_lim
        has_cw = np.maximum.reduceat(in_cw.astype(np.int8), starts) > 0
        pre_idx = np.maximum.reduceat(np.where(~in_cw, bar_pos, -1), starts)
        first_in_idx = np.minimum.reduceat(np.where(in_cw, bar_pos, m_all), starts)
        has_pre = has_cw & (pre_idx >= 0)
        no_pre = has_cw & (pre_idx < 0) & (first_in_idx < m_all)
        target[has_pre] = log_c[ends[has_pre] - 1] - log_c[pre_idx[has_pre]]
        target[no_pre] = log_c[ends[no_pre] - 1] - log_o[first_in_idx[no_pre]]

    # Causal Gap-Fill Ratio (accepted prior-session close with explicit anchor flag!)
    prev_cl_s = np.full(n_sess, np.nan, dtype=np.float64)
    if n_sess > 1:
        same_tk_s = sess_tk_ids[1:] == sess_tk_ids[:-1]
        prev_cl_s[1:] = np.where(same_tk_s, c_last[:-1], np.nan)
    tk_chg = np.empty(n_sess, dtype=np.bool_)
    tk_chg[0] = True
    if n_sess > 1:
        tk_chg[1:] = sess_tk_ids[1:] != sess_tk_ids[:-1]
    tk_first_idx = np.flatnonzero(tk_chg)
    tk_last_idx = np.append(tk_first_idx[1:] - 1, n_sess - 1)
    for fi, li in zip(tk_first_idx, tk_last_idx, strict=False):
        tk_name = ticker_dict[int(sess_tk_ids[fi])]
        pc_prev = prev_ticker_close_state.get(tk_name)
        if pc_prev is not None:
            prev_day_p, prev_c_p, prev_av_p = pc_prev
            if prev_day_p < int(sess_dy[fi]) and prev_av_p <= session_open_ts_ns(
                mkt, int(sess_dy[fi])
            ):
                prev_cl_s[fi] = prev_c_p
        prev_ticker_close_state[tk_name] = (
            int(sess_dy[li]),
            float(c_last[li]),
            int(sess_avail[li]),
        )

    has_prev_cl = np.isfinite(prev_cl_s) & (prev_cl_s > 0.0)
    gap_arr = np.where(has_prev_cl, sess_o0 - np.where(has_prev_cl, prev_cl_s, 1.0), 0.0)
    big_gap = has_prev_cl & (np.abs(gap_arr) > 1e-8 * np.where(has_prev_cl, prev_cl_s, 1.0))
    gap_up = big_gap & (gap_arr > 0.0)
    gap_dn = big_gap & (gap_arr < 0.0)
    gap_fill_s = np.zeros(n_sess, dtype=np.float64)
    gap_fill_s[gap_up] = np.clip((sess_o0[gap_up] - sess_low_s[gap_up]) / gap_arr[gap_up], 0.0, 1.0)
    gap_fill_s[gap_dn] = np.clip(
        (sess_high_s[gap_dn] - sess_o0[gap_dn]) / (-gap_arr[gap_dn]), 0.0, 1.0
    )

    # Multi-scale RV (5m, 15m, 30m, 1h, 4h): CN auction slot 0 -> bucket -1, 1..240 -> (sl-1)//step
    rv_multi: dict[int, np.ndarray] = {}
    for step in (5, 15, 30, 60, 240):
        bkt = np.where(sl_c == 0, -1, (sl_c - 1) // step) if mkt == "CN" else (sl_c // step)
        b_chg = np.empty(m_all, dtype=np.bool_)
        b_chg[0] = True
        if m_all > 1:
            b_chg[1:] = is_new_c[1:] | (bkt[1:] != bkt[:-1])
        b_starts = np.flatnonzero(b_chg)
        b_seg = seg_ids[b_starts]
        b_ret = np.add.reduceat(r_1m, b_starts)
        rv_multi[step] = np.bincount(b_seg, weights=b_ret * b_ret, minlength=n_sess)

    # Rough-vol increment roughness per session (segment-aware: never bridges CN lunch!)
    z_lv = np.log(abs_r + 1e-6)
    lags = (1, 2, 4, 8)
    log_lags = np.log(np.array(lags, dtype=np.float64))
    ll_mean = float(log_lags.mean())
    ll_var = float(np.sum((log_lags - ll_mean) ** 2))
    mq_mat = np.zeros((len(lags), n_sess), dtype=np.float64)
    for li, q in enumerate(lags):
        if m_all > q:
            same_q = (seg_ids[q:] == seg_ids[:-q]) & (tseg_c[q:] == tseg_c[:-q])
            d2 = np.where(same_q, (z_lv[q:] - z_lv[:-q]) ** 2, 0.0)
            s_d2 = np.bincount(seg_ids[q:], weights=d2, minlength=n_sess)
            s_cnt = np.bincount(seg_ids[q:], weights=same_q.astype(np.float64), minlength=n_sess)
            mq_mat[li] = np.where(s_cnt >= 2.0, s_d2 / np.maximum(s_cnt, 1.0), 0.0)
    ok_rough = (counts >= 17) & np.all(mq_mat > 1e-24, axis=0)
    rough_s = np.full(n_sess, 0.5, dtype=np.float64)
    if np.any(ok_rough):
        ys = 0.5 * np.log(mq_mat[:, ok_rough])
        ym = ys.mean(axis=0, keepdims=True)
        slope = np.sum((log_lags[:, None] - ll_mean) * (ys - ym), axis=0) / ll_var
        rough_s[ok_rough] = np.clip(np.where(np.isfinite(slope), slope, 0.5), 0.01, 0.99)

    # Zero-sort O(N) TOD slot aggregation via dense (local_day * n_slots + slot) bincount!
    day_slot_tod: dict[tuple[int, int], list[float]] = {}
    n_slots_mkt = (
        US_REGULAR_SLOTS
        if mkt == "US"
        else (CN_REGULAR_SLOTS if mkt == "CN" else CRYPTO_REGULAR_SLOTS)
    )
    inv_days_c = inv_days[idx_c]
    flat_ds = inv_days_c.astype(np.int64) * n_slots_mkt + sl_c.astype(np.int64)
    n_flat = n_ud * n_slots_mkt
    k_cnt = np.bincount(flat_ds, minlength=n_flat)
    nz_flat = np.flatnonzero(k_cnt)
    if nz_flat.shape[0] > 0:
        k_vol = np.bincount(flat_ds, weights=v_c, minlength=n_flat)
        k_dvol = np.bincount(flat_ds, weights=dv_c, minlength=n_flat)
        k_rv = np.bincount(flat_ds, weights=r2, minlength=n_flat)
        k_sdv = np.bincount(flat_ds, weights=sdv_c, minlength=n_flat)
        for fi in nz_flat:
            f_int = int(fi)
            d_pos_f = f_int // n_slots_mkt
            s_k = f_int - d_pos_f * n_slots_mkt
            day_slot_tod[(int(uniq_days[d_pos_f]), s_k)] = [
                float(k_vol[f_int]),
                float(k_dvol[f_int]),
                float(k_rv[f_int]),
                float(k_sdv[f_int]),
                float(k_cnt[f_int]),
            ]

    sess_cols: dict[str, np.ndarray] = {
        "ticker_id": sess_tk_ids.astype(np.int32),
        "ticker": sess_tk,
        "session_epoch_day": sess_dy.astype(np.int32),
        "avail_ts_ns": sess_avail.astype(np.int64),
        "max_clean_slot": sess_max_sl.astype(np.int16),
        "is_half_day": sess_half,
        "n_bars_clean": counts.astype(np.uint16),
        "tot_volume": tot_vol_s,
        "tot_dollar_vol": tot_dvol_s,
        "sess_open": sess_o0,
        "sess_high": sess_high_s,
        "sess_low": sess_low_s,
        "sess_close": c_last,
        "gap_fill_anchor_avail": has_prev_cl,
        "rv_1m": rv_1m_s,
        "bv_1m": bv_1m_s,
        "jv_1m": jv_1m_s,
        "rs_pos": rs_pos_s,
        "rs_neg": rs_neg_s,
        "signed_jump": signed_jump_s,
        "rskew_1m": rskew_s,
        "rkurt_1m": rkurt_s,
        "roll_spread_1m": roll_s,
        "ofi_1m": ofi_s,
        "kyle_lambda_1m": kyle_s,
        "amihud_1m": amihud_s,
        "pk_1m": pk_s,
        "gk_1m": gk_s,
        "rs_1m": rs_s,
        "open_5m_ret": open_5m_s,
        "open_15m_ret": open_15m_s,
        "open_30m_ret": open_30m_s,
        "close_15m_ret": close_15m_s,
        "close_30m_ret": close_30m_s,
        "running_high_min_idx": high_min_idx_s,
        "running_low_min_idx": low_min_idx_s,
        "max_dd_from_high": max_dd_s,
        "vwap_zscore_close": vwap_z_s,
        "gap_fill_ratio": gap_fill_s,
        "rv_5m": rv_multi[5],
        "rv_15m": rv_multi[15],
        "rv_30m": rv_multi[30],
        "rv_1h": rv_multi[60],
        "rv_4h": rv_multi[240],
        "rough_vol_h_1m": rough_s,
        "vwap_rel_close": vwap_rel_s,
    }
    return sess_cols, day_bad_counts, day_slot_tod


def _build_parquet_pruning_predicates(
    pf: pq.ParquetFile,
    *,
    is_crypto_schema: bool,
    target_rows: int = 12_000_000,
) -> list[str]:
    """Build exact disjoint SQL WHERE predicates enabling native Parquet row-group pruning.

    Guarantees 100% row coverage with ZERO dropped rows, ZERO duplicated rows, and ZERO split
    ``(ticker, session_date)`` sessions while capping per-chunk peak RAM under ~1.5 GiB even on
    176M+ row yearly US 1m archives.
    """
    md = pf.metadata
    if md is None or md.num_rows <= target_rows or md.num_row_groups <= 1:
        return ["TRUE"]

    names = pf.schema_arrow.names
    tk_col = "symbol" if is_crypto_schema else "ticker"

    def _to_str(val: Any) -> str | None:
        if val is None:
            return None
        if isinstance(val, bytes):
            return val.decode("utf-8", errors="strict")
        return str(val)

    def _sql_lit(s: str) -> str:
        return "'" + s.replace("'", "''") + "'"

    def _try_axis(
        col_name: str,
        rg_indices: list[int],
    ) -> list[tuple[str, list[int]]] | None:
        if col_name not in names or len(rg_indices) <= 1:
            return None
        ci = names.index(col_name)
        mins: list[str] = []
        rg_rows: list[int] = []
        for idx_rg in rg_indices:
            rg = md.row_group(idx_rg)
            st = rg.column(ci).statistics
            if st is None or not st.has_min_max:
                return None
            mn = _to_str(st.min)
            if mn is None:
                return None
            mins.append(mn)
            rg_rows.append(int(rg.num_rows))
        if not all(mins[i] <= mins[i + 1] for i in range(len(mins) - 1)):
            return None
        cuts: list[str] = []
        cut_starts: list[int] = [0]
        acc = 0
        last_cut = ""
        for i, (mn, nr) in enumerate(zip(mins, rg_rows, strict=False)):
            if i > 0 and acc >= target_rows and mn > last_cut and mn > mins[0]:
                cuts.append(mn)
                cut_starts.append(i)
                last_cut = mn
                acc = nr
            else:
                acc += nr
        if not cuts:
            return None
        cut_starts.append(len(rg_indices))
        out: list[tuple[str, list[int]]] = [
            (f"{col_name} < {_sql_lit(cuts[0])}", rg_indices[cut_starts[0] : cut_starts[1]])
        ]
        for k, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=False), start=1):
            out.append(
                (
                    f"{col_name} >= {_sql_lit(lo)} AND {col_name} < {_sql_lit(hi)}",
                    rg_indices[cut_starts[k] : cut_starts[k + 1]],
                )
            )
        out.append(
            (f"{col_name} >= {_sql_lit(cuts[-1])}", rg_indices[cut_starts[-2] : cut_starts[-1]])
        )
        return out

    all_rgs = list(range(md.num_row_groups))
    # Prefer ticker axis (US 1992-99, US 2000, CN 2006-26), else 2-level (session_date, ticker)
    tk_slices = _try_axis(tk_col, all_rgs)
    if tk_slices is not None:
        return [p for p, _ in tk_slices]

    date_slices = _try_axis("session_date", all_rgs)
    if date_slices is not None:
        final_preds: list[str] = []
        for d_pred, d_rgs in date_slices:
            d_rows = sum(int(md.row_group(r).num_rows) for r in d_rgs)
            if d_rows > target_rows:
                sub_tk = _try_axis(tk_col, d_rgs)
                if sub_tk is not None:
                    for t_pred, _ in sub_tk:
                        final_preds.append(f"({d_pred}) AND ({t_pred})")
                    continue
            final_preds.append(d_pred)
        return final_preds
    return ["TRUE"]


def _sequential_accepted_jump_rejections(
    tickers: np.ndarray,
    epoch_days: np.ndarray,
    raw_rns: np.ndarray,
    seg_ids: np.ndarray,
    opens: np.ndarray,
    closes: np.ndarray,
    jump_threshold: float,
    ts_ns: np.ndarray | None = None,
    dup_by_day_out: dict[int, int] | None = None,
    dup_rns_out: list[int] | None = None,
) -> tuple[list[int], dict[int, int]]:
    """Exact sequential accepted-tick duplicate + jump filter matching ``clean_1m_bars``.

    Executed ONLY on the tiny subset of ``(ticker, epoch_day)`` sessions containing at least one
    candidate raw jump ``> jump_threshold`` or one duplicate/non-monotonic timestamp. Rows must
    arrive sorted by ``(ticker, epoch_day, ts_ns, raw_rn)``. Semantics are identical to the scalar
    cleaner: a bar is rejected as duplicate iff ``ts <= last ACCEPTED ts`` (so a valid correction
    printed at the same minute as a rejected spike survives: ``(09:30,100), (09:31,200),
    (09:31,101) -> keeps 100 & 101``), else rejected as jump iff ``|ln(c / last ACCEPTED c)|``
    (or ``|ln(c / o)|`` at session/segment start) exceeds ``jump_threshold``. Guarantees exact
    parity on spike-revert (``100, 200, 101``), sustained spikes (``100, 200, 200``), and CN
    lunch-break segment resets. Returns ``(rejected_rns, jump_rejections_by_day)``; duplicate
    rejections per day are accumulated into ``dup_by_day_out`` when supplied.
    """
    rejected_rns: list[int] = []
    rejected_by_day: dict[int, int] = {}
    n = raw_rns.shape[0]
    prev_tk: Any = None
    prev_ed: int | None = None
    last_c: float | None = None
    last_seg: int | None = None
    last_ts: int | None = None

    for i in range(n):
        tk_i = tickers[i]
        ed_i = int(epoch_days[i])
        seg_i = int(seg_ids[i])
        if tk_i != prev_tk or ed_i != prev_ed:
            prev_tk = tk_i
            prev_ed = ed_i
            last_c = None
            last_seg = None
            last_ts = None
        if ts_ns is not None:
            ts_i = int(ts_ns[i])
            if last_ts is not None and ts_i <= last_ts:
                rejected_rns.append(int(raw_rns[i]))
                if dup_by_day_out is not None:
                    dup_by_day_out[ed_i] = dup_by_day_out.get(ed_i, 0) + 1
                if dup_rns_out is not None:
                    dup_rns_out.append(int(raw_rns[i]))
                continue
        else:
            ts_i = 0
        c_i = float(closes[i])
        o_i = float(opens[i])
        if last_c is not None and last_seg == seg_i:
            lr = abs(math.log(c_i / last_c))
        else:
            lr = abs(math.log(c_i / o_i))
        if lr > jump_threshold:
            rejected_rns.append(int(raw_rns[i]))
            rejected_by_day[ed_i] = rejected_by_day.get(ed_i, 0) + 1
        else:
            last_c = c_i
            last_seg = seg_i
            last_ts = ts_i
    return rejected_rns, rejected_by_day


def _finalize_sessions_and_market_days(
    *,
    mkt: str,
    era_bucket: str,
    path: Path,
    enforce_mode_a_seal: bool,
    sess_dict: dict[str, np.ndarray],
    day_bad_total: dict[int, dict[str, int]],
    day_slot_total: dict[tuple[int, int], list[float]],
    keep_tickers: frozenset[str] | None,
    prior_close_by_ticker: Mapping[str, tuple[int, float, int]] | None = None,
    engine_used: str = "duckdb",
) -> dict[str, Any]:
    """Shared P0-1 / P1-6 / P1-9 session finalizer across DuckDB and NumPy rescue backends."""
    n_sess = int(sess_dict["ticker"].shape[0]) if sess_dict else 0
    asset_stats: dict[str, list[Any]] = {}
    market_day_rows: list[dict[str, Any]] = []
    kept_merged: dict[str, np.ndarray] = {}
    last_accepted_close_by_ticker: dict[str, tuple[int, float, int]] = {}
    first_in_file_boundary: list[dict[str, Any]] = []
    day_gap_fill_state: dict[int, dict[str, Any]] = {}

    if n_sess > 0:
        tk_arr = sess_dict["ticker"]
        dy_arr = sess_dict["session_epoch_day"]
        nb_arr = sess_dict["n_bars_clean"]
        av_arr = sess_dict["avail_ts_ns"]
        hf_arr = sess_dict["is_half_day"]
        tv_arr = sess_dict["tot_volume"]
        tdv_arr = sess_dict["tot_dollar_vol"]
        s_open = sess_dict["sess_open"]
        s_high = sess_dict["sess_high"]
        s_low = sess_dict["sess_low"]
        s_close = sess_dict["sess_close"]

        # Recompute gap-fill with optional cross-file prior_close_by_ticker + anchor flag (P1-6)
        tk_chg = np.empty(n_sess, dtype=np.bool_)
        tk_chg[0] = True
        if n_sess > 1:
            tk_chg[1:] = tk_arr[1:] != tk_arr[:-1]
        t_st = np.flatnonzero(tk_chg)
        t_en = np.append(t_st[1:], n_sess)

        prev_c = np.full(n_sess, np.nan, dtype=np.float64)
        if n_sess > 1:
            same_tk = tk_arr[1:] == tk_arr[:-1]
            prev_c[1:] = np.where(same_tk, s_close[:-1], np.nan)

        is_first_in_file = np.zeros(n_sess, dtype=np.bool_)
        is_first_in_file[t_st] = True
        for s_i, e_i in zip(t_st, t_en, strict=False):
            tk_s = str(tk_arr[s_i])
            first_day = int(dy_arr[s_i])
            last_day = int(dy_arr[e_i - 1])
            if prior_close_by_ticker is not None:
                pc_rec = prior_close_by_ticker.get(tk_s)
                if pc_rec is not None:
                    p_day, p_cl, p_av = pc_rec
                    if p_day < first_day and p_av <= session_open_ts_ns(mkt, first_day):
                        prev_c[s_i] = float(p_cl)
            first_in_file_boundary.append(
                {
                    "ticker": tk_s,
                    "session_epoch_day": first_day,
                    "sess_open": float(s_open[s_i]),
                    "sess_high": float(s_high[s_i]),
                    "sess_low": float(s_low[s_i]),
                    "session_open_ts_ns": int(session_open_ts_ns(mkt, first_day)),
                }
            )
            last_accepted_close_by_ticker[tk_s] = (
                last_day,
                float(s_close[e_i - 1]),
                int(av_arr[e_i - 1]),
            )
            asset_stats[tk_s] = [
                first_day,
                last_day,
                int(nb_arr[s_i:e_i].sum(dtype=np.int64)),
                int(e_i - s_i),
                float(tdv_arr[s_i:e_i].sum(dtype=np.float64)),
            ]

        has_anchor = np.isfinite(prev_c) & (prev_c > 0.0)
        gap = np.where(has_anchor, s_open - np.where(has_anchor, prev_c, 1.0), 0.0)
        big = has_anchor & (np.abs(gap) > 1e-8 * np.where(has_anchor, prev_c, 1.0))
        up = big & (gap > 0.0)
        dn = big & (gap < 0.0)
        gap_fill = np.zeros(n_sess, dtype=np.float64)
        gap_fill[up] = np.clip((s_open[up] - s_low[up]) / gap[up], 0.0, 1.0)
        gap_fill[dn] = np.clip((s_high[dn] - s_open[dn]) / (-gap[dn]), 0.0, 1.0)
        sess_dict["gap_fill_ratio"] = gap_fill
        sess_dict["gap_fill_anchor_avail"] = has_anchor

        # O(S log S) sorted single-pass market-day finalization (P0-1: exchange-close & partial!)
        day_order = np.argsort(dy_arr, kind="mergesort")
        s_days_sorted = dy_arr[day_order]
        d_chg = np.empty(n_sess, dtype=np.bool_)
        d_chg[0] = True
        if n_sess > 1:
            d_chg[1:] = s_days_sorted[1:] != s_days_sorted[:-1]
        d_starts = np.flatnonzero(d_chg)
        d_ends = np.append(d_starts[1:], n_sess)

        avail_ord = av_arr[day_order]
        half_ord = hf_arr[day_order]
        vol_ord = tv_arr[day_order]
        dvol_ord = tdv_arr[day_order]
        tk_ord = tk_arr[day_order]
        first_ord = is_first_in_file[day_order]
        mkt_id = int(market_to_id(mkt))

        # Per-session finalized clocks & partial-session withholding for kept shards too!
        day_is_partial_map: dict[int, bool] = {}
        day_final_avail_map: dict[int, int] = {}
        day_close_win_avail_map: dict[int, int] = {}
        day_max_clean_avail_map: dict[int, int] = {}

        # First pass: classify each trading day COMPLETE vs PARTIAL_EARLY_END / SEAL_CUTOFF.
        # P0-1 & P0-5 (Pass 3C):
        # - Non-seal rows stamp at max(sched_close, max_raw_avail) with zero tolerance.
        # - Seal-truncated rows (e.g. Crypto 2023-12-31) stamp unconditionally at the fixed,
        #   pre-known Mode A cutoff clock (SEAL - 60s = 23:59:00Z) so appending later eligible
        #   bars NEVER moves the daily row's timestamp!
        for ds_i, de_i in zip(d_starts, d_ends, strict=False):
            d_int = int(s_days_sorted[ds_i])
            bc = day_bad_total.get(d_int, {})
            sched_close_ns = session_close_ts_ns(mkt, d_int)
            max_clean_avail_d = int(avail_ord[ds_i:de_i].max())
            max_raw_avail_d = int(bc.get("max_raw_avail_ns", max_clean_avail_d))
            is_seal_trunc = bool(enforce_mode_a_seal and sched_close_ns >= SEAL_CUTOFF_TS_NS)
            is_partial_d = bool(is_seal_trunc or (max_clean_avail_d < sched_close_ns))
            day_is_partial_map[d_int] = is_partial_d
            if is_seal_trunc:
                seal_fin_ns = SEAL_CUTOFF_TS_NS - _BAR_CLOSE_OFFSET_NS
                day_final_avail_map[d_int] = max(seal_fin_ns, max_clean_avail_d, max_raw_avail_d)
            else:
                day_final_avail_map[d_int] = max(sched_close_ns, max_raw_avail_d)
            day_close_win_avail_map[d_int] = -1 if is_partial_d else sched_close_ns
            day_max_clean_avail_map[d_int] = max_clean_avail_d

        # Pass 4C P1-4: Compute per-asset partial-session flag, close-window clock, AND
        # avail_ts_ns STRICTLY PER ASSET from that asset's own last clean availability (NEVER
        # couple Ticker A's per-asset avail_ts_ns to Ticker B's rejected after-hours prints!).
        sess_is_partial = np.empty(n_sess, dtype=np.bool_)
        sess_final_avail = np.empty(n_sess, dtype=np.int64)
        sess_cw_avail = np.empty(n_sess, dtype=np.int64)
        seal_fin_ns_const = SEAL_CUTOFF_TS_NS - _BAR_CLOSE_OFFSET_NS
        for i_s in range(n_sess):
            d_i = int(dy_arr[i_s])
            sc_i = session_close_ts_ns(mkt, d_i)
            av_i = int(av_arr[i_s])
            is_seal_i = bool(enforce_mode_a_seal and sc_i >= SEAL_CUTOFF_TS_NS)
            is_part_i = bool(is_seal_i or (av_i < sc_i))
            sess_is_partial[i_s] = is_part_i
            sess_final_avail[i_s] = max(seal_fin_ns_const, av_i) if is_seal_i else max(sc_i, av_i)
            sess_cw_avail[i_s] = -1 if is_part_i else sc_i
        sess_dict["avail_ts_ns"] = sess_final_avail
        sess_dict["close_window_avail_ts_ns"] = sess_cw_avail
        sess_dict["is_partial_session"] = sess_is_partial
        if bool(np.any(sess_is_partial)):
            sess_dict["close_15m_ret"] = np.where(sess_is_partial, 0.0, sess_dict["close_15m_ret"])
            sess_dict["close_30m_ret"] = np.where(sess_is_partial, 0.0, sess_dict["close_30m_ret"])

        feat_ords = {col: sess_dict[col][day_order] for col in PER_ASSET_SESSION_FEATURE_COLS}

        for ds_i, de_i in zip(d_starts, d_ends, strict=False):
            d_int = int(s_days_sorted[ds_i])
            bc = day_bad_total.get(d_int, {})
            n_raw_d = int(bc.get("n_raw", 0))
            n_clean_d = int(bc.get("n_clean", 0))
            is_partial_d = day_is_partial_map[d_int]
            avail_d = day_final_avail_map[d_int]
            close_win_avail_d = day_close_win_avail_map[d_int]
            sched_close_ns = session_close_ts_ns(mkt, d_int)
            if is_partial_d:
                is_seal_d = bool(enforce_mode_a_seal and sched_close_ns >= SEAL_CUTOFF_TS_NS)
                sess_status = "PARTIAL_MODE_A_SEAL_CUTOFF" if is_seal_d else "PARTIAL_EARLY_END"
                era_tag_d = int(EraTag.STALE_PIT)
                abs_rsn_d = int(LabelAbsentReason.INCOMPLETE_STUB_BAR)
                cw_flag_d = 0
            else:
                is_seal_d = False
                sess_status = "COMPLETE"
                era_tag_d = int(EraTag.FRESH)
                abs_rsn_d = int(LabelAbsentReason.OK)
                cw_flag_d = 1

            rec: dict[str, Any] = {
                "market": mkt,
                "market_id": np.int8(mkt_id),
                "era_bucket": era_bucket,
                "session_date": epoch_day_to_iso(d_int),
                "session_epoch_day": np.int32(d_int),
                "avail_ts_ns": np.int64(avail_d),
                "close_window_avail_ts_ns": np.int64(close_win_avail_d),
                "close_window_avail_flag": np.int8(cw_flag_d),
                "is_partial_session": bool(is_partial_d),
                "session_status": sess_status,
                "era_tag": np.int8(era_tag_d),
                "intraday_1m_avail": np.int8(1),
                "absent_reason": np.int16(abs_rsn_d),
                "is_half_day": bool(half_ord[ds_i]),
                "n_assets_active": np.int32(int(de_i - ds_i)),
                "n_bars_1m_raw": np.int64(n_raw_d),
                "n_bars_1m_clean": np.int64(n_clean_d),
                "n_bars_1m_quarantined": np.int64(max(0, n_raw_d - n_clean_d)),
                "n_bad_nonpos": np.int64(bc.get("n_nonpos", 0)),
                "n_bad_ohlc": np.int64(bc.get("n_ohlc", 0)),
                "n_bad_extreme_jump": np.int64(bc.get("n_jump", 0)),
                "n_bad_dup_nonmono": np.int64(bc.get("n_dup", 0)),
                "n_bad_zero_vol_halt": np.int64(bc.get("n_zvol", 0)),
                "n_bad_outside_session": np.int64(bc.get("n_outside", 0)),
                "n_bad_after_half_day": np.int64(bc.get("n_after_half", 0)),
                "n_bad_cn_lunch_viol": np.int64(bc.get("n_cn_lunch", 0)),
                "n_bad_misaligned": np.int64(bc.get("n_misaligned", 0)),
                "n_bad_malformed_end": np.int64(bc.get("n_malformed_end", 0)),
                # On PARTIAL_MODE_A_SEAL_CUTOFF (e.g. Crypto 2023-12-31 whose unsealed close is
                # 2024-01-01T00:00:00Z == SEAL_CUTOFF_TS_NS), withhold sched_close_ts_ns as -1 so
                # NO active timestamp in Mode A ever equals or exceeds SEAL_CUTOFF_TS_NS!
                "sched_close_ts_ns": np.int64(-1 if is_seal_d else sched_close_ns),
                "max_clean_avail_ts_ns": np.int64(day_max_clean_avail_map[d_int]),
                "max_raw_avail_ts_ns": np.int64(bc.get("max_raw_avail_ns", avail_d)),
                "total_volume": float(
                    np.minimum(
                        vol_ord[ds_i:de_i].sum(dtype=np.float64),
                        np.finfo(np.float64).max,
                    )
                ),
                "total_dollar_vol": float(
                    np.minimum(
                        dvol_ord[ds_i:de_i].sum(dtype=np.float64),
                        np.finfo(np.float64).max,
                    )
                ),
            }
            for col in PER_ASSET_SESSION_FEATURE_COLS:
                if is_partial_d and col in ("close_15m_ret", "close_30m_ret"):
                    rec[f"mean_{col}"] = 0.0
                    rec[f"median_{col}"] = 0.0
                    continue
                vals = feat_ords[col][ds_i:de_i]
                fin = vals[np.isfinite(vals)]
                if fin.shape[0] > 0:
                    rec[f"mean_{col}"] = float(fin.mean(dtype=np.float64))
                    rec[f"median_{col}"] = float(np.median(fin))
                else:
                    rec[f"mean_{col}"] = 0.0
                    rec[f"median_{col}"] = 0.0
            market_day_rows.append(rec)

            # Save compact cross-year gap-fill state ONLY for days with first-in-file tickers
            f_slice = first_ord[ds_i:de_i]
            if bool(np.any(f_slice)):
                gf_slice = feat_ords["gap_fill_ratio"][ds_i:de_i].copy()
                f_pos = np.flatnonzero(f_slice)
                day_gap_fill_state[d_int] = {
                    "gap_fills": gf_slice,
                    "first_positions": {str(tk_ord[ds_i + int(p)]): int(p) for p in f_pos},
                }

        if keep_tickers is None:
            kept_merged = sess_dict
        elif len(keep_tickers) > 0:
            k_mask = np.isin(tk_arr, list(keep_tickers))
            if np.any(k_mask):
                kept_merged = {k: arr[k_mask] for k, arr in sess_dict.items()}

    n_selected = len(kept_merged.get("ticker", ()))
    file_stats = {
        "path": str(path),
        "market": mkt,
        "era_bucket": era_bucket,
        "engine_used": str(engine_used),
        "n_bars_raw": sum(v["n_raw"] for v in day_bad_total.values()),
        "n_bars_clean": sum(v["n_clean"] for v in day_bad_total.values()),
        "n_bars_mode_a_boundary_excluded": sum(
            v.get("n_boundary_excl", 0) for v in day_bad_total.values()
        ),
        "n_bad_nonpos": sum(v["n_nonpos"] for v in day_bad_total.values()),
        "n_bad_ohlc": sum(v["n_ohlc"] for v in day_bad_total.values()),
        "n_bad_extreme_jump": sum(v["n_jump"] for v in day_bad_total.values()),
        "n_bad_dup_nonmono": sum(v["n_dup"] for v in day_bad_total.values()),
        "n_bad_zero_vol_halt": sum(v["n_zvol"] for v in day_bad_total.values()),
        "n_bad_outside_session": sum(v["n_outside"] for v in day_bad_total.values()),
        "n_bad_after_half_day": sum(v["n_after_half"] for v in day_bad_total.values()),
        "n_bad_cn_lunch_viol": sum(v["n_cn_lunch"] for v in day_bad_total.values()),
        "n_bad_misaligned": sum(v.get("n_misaligned", 0) for v in day_bad_total.values()),
        "n_bad_malformed_end": sum(v.get("n_malformed_end", 0) for v in day_bad_total.values()),
        "n_asset_sessions_total": int(n_sess),
        "n_asset_sessions_selected_in_memory": int(n_selected),
        "n_asset_sessions_committed_on_disk": 0,  # populated strictly after disk commit!
        "n_unique_tickers": len(asset_stats),
        "n_trading_days": len(market_day_rows),
        "n_partial_days": sum(1 for r in market_day_rows if r["is_partial_session"]),
    }
    return {
        "file_stats": file_stats,
        "market_day_rows": market_day_rows,
        "day_slot_tod": day_slot_total,
        "asset_stats": asset_stats,
        "kept_asset_sessions": kept_merged,
        "last_accepted_close_by_ticker": last_accepted_close_by_ticker,
        "first_in_file_boundary": first_in_file_boundary,
        "day_gap_fill_state": day_gap_fill_state,
        "raw_day_max_avail": {
            int(d_k): int(v_k.get("max_raw_avail_ns", -(2**62)))
            for d_k, v_k in day_bad_total.items()
        },
    }


def _rescue_single_1m_parquet_duckdb(
    path: Path,
    *,
    market: str,
    era_bucket: str,
    enforce_mode_a_seal: bool,
    keep_tickers: frozenset[str] | None = None,
    prior_close_by_ticker: Mapping[str, tuple[int, float, int]] | None = None,
    jump_threshold: float = 0.50,
    threads: int = 1,
    chunk_target_rows: int = 5_000_000,
) -> dict[str, Any]:
    """High-speed chunked-pruning DuckDB C++ FP64 1m rescue backend.

    Enforces:
    - Deterministic ``(ticker, epoch_day, ts_ns, raw_rn)`` ordering on ANY disordered/shuffled file.
    - Dated exchange open sessions (``XNYS`` / ``XSHG``) and exact early closes (13:00 & 14:00 ET).
    - Exact minute alignment (``ts_ns % 60s == 0``) & contractual bar-end validation.
    - Exact 2-tier accepted-tick jump rule (matches ``clean_1m_bars`` on ``100,200,101`` &
      ``100,200,200``) + CN 241-slot auction/lunch continuity across returns, jumps, OFI, BV, Roll,
      and rough-vol lag pairs.
    - Unified Lee-Ready ``sdv`` shared identically by checkpoint OFI & session OFI.
    - Exact zero-cancellation lexicographic ``struct_pack(sid, h)`` streaming running-high drawdown.
    """
    if _duckdb is None:  # pragma: no cover
        raise RuntimeError("duckdb is not installed")
    raw_path_s = str(path)
    if "\x00" in raw_path_s:
        raise ValueError("Parquet path must not contain NUL bytes")

    mkt = market_from_str(market)
    pf = pq.ParquetFile(path)
    schema_names = set(pf.schema_arrow.names)
    is_crypto_schema = "symbol" in schema_names and "bar_start_ts_ms" in schema_names
    predicates = _build_parquet_pruning_predicates(
        pf, is_crypto_schema=is_crypto_schema, target_rows=chunk_target_rows
    )

    con = _duckdb.connect(":memory:")
    con.execute(f"SET threads TO {max(1, int(threads))};")
    con.execute("SET preserve_insertion_order = true;")
    con.execute("SET enable_progress_bar = false;")
    con.execute("SET memory_limit = '4.5GB';")
    con.execute("SET temp_directory = '';")  # Never spill temp files onto root /!

    fp_sql = raw_path_s.replace("'", "''")

    # Determine exact year bounds in file for compact exchange-calendar SQL predicates (P2-5:
    # fall back to full scan whenever ANY row group lacks session_date min/max statistics!)
    yr_lo, yr_hi = 1990, 2027
    md = pf.metadata
    d_vals: list[str] = []
    all_rgs_have_stats = (
        md is not None and md.num_row_groups > 0 and "session_date" in pf.schema_arrow.names
    )
    if all_rgs_have_stats and md is not None:
        di = pf.schema_arrow.names.index("session_date")
        for rg_i in range(md.num_row_groups):
            st = md.row_group(rg_i).column(di).statistics
            if st is None or not st.has_min_max or st.min is None or st.max is None:
                all_rgs_have_stats = False
                d_vals.clear()
                break
            for v_s in (st.min, st.max):
                s_v = v_s.decode("utf-8") if isinstance(v_s, bytes) else str(v_s)
                d_vals.append(s_v[:4])
    if (not all_rgs_have_stats or not d_vals) and md is not None and md.num_rows > 0:
        mn_d, mx_d = con.execute(
            f"SELECT min(CAST(session_date AS VARCHAR)), max(CAST(session_date AS VARCHAR)) "
            f"FROM read_parquet('{fp_sql}')"
        ).fetchone()
        if mn_d is not None and mx_d is not None:
            d_vals = [str(mn_d)[:4], str(mx_d)[:4]]
    if d_vals:
        yr_lo = max(1926, int(min(d_vals)))
        yr_hi = min(2030, int(max(d_vals)))

    if mkt == "US":
        ny_lut, _ = _ensure_calendar_luts()
        dst_clauses: list[str] = []
        for yr in range(yr_lo, yr_hi + 1):
            d0 = iso_to_epoch_day(f"{yr}-01-01")
            d1 = iso_to_epoch_day(f"{yr}-12-31")
            offs_yr = ny_lut[d0 - _LUT_BASE_DAY : d1 - _LUT_BASE_DAY + 1]
            edt_idx = np.flatnonzero(offs_yr == -240)
            if edt_idx.shape[0] > 0:
                s_iso = epoch_day_to_iso(d0 + int(edt_idx[0]))
                e_iso = epoch_day_to_iso(d0 + int(edt_idx[-1]) + 1)
                dst_clauses.append(f"(session_date >= '{s_iso}' AND session_date < '{e_iso}')")
        us_off_sql = (
            f"CASE WHEN {' OR '.join(dst_clauses)} THEN -240 ELSE -300 END"
            if dst_clauses
            else "-300"
        )
        open_days = get_exchange_open_days(
            "US", iso_to_epoch_day(f"{yr_lo}-01-01"), iso_to_epoch_day(f"{yr_hi}-12-31")
        )
        open_arr = np.array(open_days, dtype=np.int64)
        close_mins = (
            us_session_close_local_min(open_arr) if open_days else np.zeros(0, dtype=np.int32)
        )
        half_1300 = [
            epoch_day_to_iso(int(d))
            for d, cm in zip(open_days, close_mins, strict=True)
            if int(cm) == 780
        ]
        early_1400 = [
            epoch_day_to_iso(int(d))
            for d, cm in zip(open_days, close_mins, strict=True)
            if int(cm) == 840
        ]
        us_open_sql = (
            "CAST(session_date AS VARCHAR) IN ("
            + ", ".join(f"'{epoch_day_to_iso(d)}'" for d in open_days)
            + ")"
            if open_days
            else "false"
        )
        in_1300_sql = (
            "CAST(session_date AS VARCHAR) IN (" + ", ".join(f"'{d}'" for d in half_1300) + ")"
            if half_1300
            else "false"
        )
        in_1400_sql = (
            "CAST(session_date AS VARCHAR) IN (" + ", ".join(f"'{d}'" for d in early_1400) + ")"
            if early_1400
            else "false"
        )
        us_is_half_sql = f"(({in_1300_sql}) OR ({in_1400_sql}))"
        us_last_min_sql = (
            f"CASE WHEN ({in_1300_sql}) THEN {US_HALF_DAY_LAST_MIN} "
            f"WHEN ({in_1400_sql}) THEN {US_EARLY_1400_LAST_MIN} "
            f"ELSE {US_CLOSE_LAST_MIN} END::INT32"
        )
        cn_open_sql = "true"
        o5_end, o15_end, o30_end = 4, 14, 29
    elif mkt == "CN":
        us_off_sql = "480"
        us_open_sql = "true"
        us_is_half_sql = "false"
        us_last_min_sql = f"{US_CLOSE_LAST_MIN}::INT32"
        cn_open_days = get_exchange_open_days(
            "CN", iso_to_epoch_day(f"{yr_lo}-01-01"), iso_to_epoch_day(f"{yr_hi}-12-31")
        )
        cn_open_sql = (
            "CAST(session_date AS VARCHAR) IN ("
            + ", ".join(f"'{epoch_day_to_iso(d)}'" for d in cn_open_days)
            + ")"
            if cn_open_days
            else "false"
        )
        o5_end, o15_end, o30_end = 5, 15, 30
    else:
        us_off_sql = "0"
        us_open_sql = "true"
        us_is_half_sql = "false"
        us_last_min_sql = f"{US_CLOSE_LAST_MIN}::INT32"
        cn_open_sql = "true"
        o5_end, o15_end, o30_end = 4, 14, 29

    def _sql_fdiv(expr: str, d: int) -> str:
        """Exact mathematical floor division for signed BIGINT (pre-1970 safe, Pass 4C P2-2)."""
        return (
            f"(CASE WHEN ({expr}) >= 0 THEN ({expr}) // {d} "
            f"ELSE -(((-({expr})) + {d} - 1) // {d}) END)"
        )

    def _sql_fmod(expr: str, d: int) -> str:
        """Exact non-negative modulo in [0, d-1] for signed BIGINT (pre-1970 safe, P2-2)."""
        return f"(((({expr}) % {d}) + {d}) % {d})"

    def _build_raw_and_flag_sql(pred: str) -> tuple[str, str]:
        if mkt == "US":
            us_loc_m = f"({_sql_fdiv('epoch_ms(timestamp_utc)', 60000)} + ({us_off_sql}))"
            raw_sql = f"""
            SELECT
                row_number() OVER () AS raw_rn,
                ticker,
                datediff('day', DATE '1970-01-01', CAST(session_date AS DATE))::INT32 AS epoch_day,
                ({us_open_sql}) AS is_open_day,
                ({us_is_half_sql}) AS is_half,
                ({us_last_min_sql}) AS last_min,
                epoch_ns(timestamp_utc) AS ts_ns,
                epoch_ns(timestamp_utc) + {_BAR_CLOSE_OFFSET_NS} AS avail_ns,
                {_sql_fdiv(us_loc_m, 1440)}::INT32 AS ld,
                {_sql_fmod(us_loc_m, 1440)}::INT32 AS lm,
                session_type::INT8 AS st,
                open::DOUBLE AS o, high::DOUBLE AS h,
                low::DOUBLE AS l, close::DOUBLE AS cl,
                CASE WHEN isfinite(volume) AND volume > 0 THEN volume::DOUBLE ELSE 0.0 END AS v,
                (volume <= 0 OR NOT isfinite(volume)) AS b_zv,
                false AS b_bend,
                NULL::DOUBLE AS qvol_raw, NULL::DOUBLE AS tbq_raw
            FROM read_parquet('{fp_sql}')
            WHERE {pred}
            """
            flag_exprs = f"""
                (NOT is_open_day OR ld != epoch_day OR st != 0
                 OR lm < {US_OPEN_MIN} OR lm > {US_CLOSE_LAST_MIN}) AS b_out,
                (is_open_day AND ld = epoch_day AND st = 0 AND lm >= {US_OPEN_MIN}
                 AND lm <= {US_CLOSE_LAST_MIN} AND lm > last_min) AS b_half,
                false AS b_ln,
                least(greatest(lm - {US_OPEN_MIN}, 0), {US_REGULAR_SLOTS - 1})::INT16 AS sl,
                (last_min - {US_OPEN_MIN})::INT16 AS last_sl,
                1::INT8 AS seg_id,
                false AS is_boundary_excl
            """
        elif mkt == "CN":
            # Pass 3C P1-5: honor exact historical Asia/Shanghai DST (UTC+9 in 1986-1991 summers!)
            cn_off_sql = "480"
            if yr_lo < 1992:
                d_lo_cn = iso_to_epoch_day(f"{yr_lo}-01-01")
                d_hi_cn = iso_to_epoch_day(f"{min(yr_hi, 1991)}-12-31")
                span_cn = np.arange(d_lo_cn, d_hi_cn + 1, dtype=np.int64)
                offs_cn = get_utc_offset_minutes("CN", span_cn)
                dst_days_cn = [
                    int(d_v) for d_v, o_v in zip(span_cn, offs_cn, strict=True) if int(o_v) != 480
                ]
                if dst_days_cn:
                    in_dst_sql = ",".join(str(d_v) for d_v in dst_days_cn)
                    cn_off_sql = (
                        f"(CASE WHEN datediff('day', DATE '1970-01-01', CAST(session_date AS DATE))"
                        f"::INT32 IN ({in_dst_sql}) THEN 540 ELSE 480 END)"
                    )
            cn_loc_m = f"({_sql_fdiv('epoch_ms(timestamp_utc)', 60000)} + {cn_off_sql})"
            raw_sql = f"""
            SELECT
                row_number() OVER () AS raw_rn,
                ticker,
                datediff('day', DATE '1970-01-01', CAST(session_date AS DATE))::INT32 AS epoch_day,
                ({cn_open_sql}) AS is_open_day,
                false AS is_half,
                {CN_PM_END_MIN}::INT32 AS last_min,
                epoch_ns(timestamp_utc) AS ts_ns,
                epoch_ns(timestamp_utc) AS avail_ns,
                {_sql_fdiv(cn_loc_m, 1440)}::INT32 AS ld,
                {_sql_fmod(cn_loc_m, 1440)}::INT32 AS lm,
                session_type::INT8 AS st,
                open::DOUBLE AS o, high::DOUBLE AS h,
                low::DOUBLE AS l, close::DOUBLE AS cl,
                CASE WHEN isfinite(volume) AND volume > 0 THEN volume::DOUBLE ELSE 0.0 END AS v,
                (volume <= 0 OR NOT isfinite(volume)) AS b_zv,
                false AS b_bend,
                NULL::DOUBLE AS qvol_raw, NULL::DOUBLE AS tbq_raw
            FROM read_parquet('{fp_sql}')
            WHERE {pred}
            """
            flag_exprs = f"""
                (NOT is_open_day OR ld != epoch_day OR st != 0
                 OR (NOT (lm BETWEEN {CN_AM_START_MIN} AND {CN_AM_END_MIN})
                     AND NOT (lm BETWEEN {CN_PM_START_MIN} AND {CN_PM_END_MIN})
                     AND NOT (lm BETWEEN {CN_LUNCH_START_MIN} AND {CN_LUNCH_END_MIN}))) AS b_out,
                false AS b_half,
                (is_open_day AND ld = epoch_day
                 AND lm BETWEEN {CN_LUNCH_START_MIN} AND {CN_LUNCH_END_MIN}) AS b_ln,
                CASE WHEN lm <= {CN_AM_END_MIN}
                     THEN least(greatest(lm - {CN_AUCTION_MIN}, 0), 120)
                     ELSE 120 + least(greatest(lm - 780, 1), 120) END::INT16 AS sl,
                {CN_REGULAR_SLOTS - 1}::INT16 AS last_sl,
                CASE WHEN lm = {CN_AUCTION_MIN} THEN 0
                     WHEN lm <= {CN_AM_END_MIN} THEN 1
                     ELSE 2 END::INT8 AS seg_id,
                false AS is_boundary_excl
            """
        else:
            if is_crypto_schema:
                qvol_expr = (
                    "quote_volume::DOUBLE" if "quote_volume" in schema_names else "NULL::DOUBLE"
                )
                tbq_expr = (
                    "taker_buy_quote_volume::DOUBLE"
                    if "taker_buy_quote_volume" in schema_names
                    else "NULL::DOUBLE"
                )
                bend_check_expr = (
                    "NOT ((bar_end_ts_ms::BIGINT - bar_start_ts_ms::BIGINT) IN (59999, 60000))"
                    if "bar_end_ts_ms" in schema_names
                    else "false"
                )
                cr_m1 = _sql_fdiv("bar_start_ts_ms::BIGINT", 60000)
                raw_sql = f"""
                SELECT
                    row_number() OVER () AS raw_rn,
                    symbol AS ticker,
                    datediff('day', DATE '1970-01-01', CAST(session_date AS DATE))::INT32
                        AS epoch_day,
                    true AS is_open_day,
                    false AS is_half,
                    1439::INT32 AS last_min,
                    bar_start_ts_ms::BIGINT * 1000000 AS ts_ns,
                    bar_start_ts_ms::BIGINT * 1000000 + {_BAR_CLOSE_OFFSET_NS} AS avail_ns,
                    {_sql_fdiv(cr_m1, 1440)}::INT32 AS ld,
                    {_sql_fmod(cr_m1, 1440)}::INT32 AS lm,
                    0::INT8 AS st,
                    open::DOUBLE AS o, high::DOUBLE AS h, low::DOUBLE AS l, close::DOUBLE AS cl,
                    CASE WHEN isfinite(volume) AND volume > 0
                         THEN volume::DOUBLE ELSE 0.0 END AS v,
                    (volume <= 0 OR NOT isfinite(volume)) AS b_zv,
                    ({bend_check_expr}) AS b_bend,
                    {qvol_expr} AS qvol_raw, {tbq_expr} AS tbq_raw
                FROM read_parquet('{fp_sql}')
                WHERE {pred}
                """
            else:
                cr_m2 = _sql_fdiv("epoch_ms(timestamp_utc)", 60000)
                raw_sql = f"""
                SELECT
                    row_number() OVER () AS raw_rn,
                    ticker,
                    datediff('day', DATE '1970-01-01', CAST(session_date AS DATE))::INT32
                        AS epoch_day,
                    true AS is_open_day,
                    false AS is_half,
                    1439::INT32 AS last_min,
                    epoch_ns(timestamp_utc) AS ts_ns,
                    epoch_ns(timestamp_utc) + {_BAR_CLOSE_OFFSET_NS} AS avail_ns,
                    {_sql_fdiv(cr_m2, 1440)}::INT32 AS ld,
                    {_sql_fmod(cr_m2, 1440)}::INT32 AS lm,
                    0::INT8 AS st,
                    open::DOUBLE AS o, high::DOUBLE AS h, low::DOUBLE AS l, close::DOUBLE AS cl,
                    CASE WHEN isfinite(volume) AND volume > 0
                         THEN volume::DOUBLE ELSE 0.0 END AS v,
                    (volume <= 0 OR NOT isfinite(volume)) AS b_zv,
                    false AS b_bend,
                    NULL::DOUBLE AS qvol_raw, NULL::DOUBLE AS tbq_raw
                FROM read_parquet('{fp_sql}')
                WHERE {pred}
                """
            bnd_expr = (
                f"(ts_ns < {SEAL_CUTOFF_TS_NS} AND avail_ns = {SEAL_CUTOFF_TS_NS})"
                if enforce_mode_a_seal
                else "false"
            )
            flag_exprs = f"""
                (ld != epoch_day OR lm < 0 OR lm >= 1440) AS b_out,
                false AS b_half,
                false AS b_ln,
                least(greatest(lm, 0), {CRYPTO_REGULAR_SLOTS - 1})::INT16 AS sl,
                {CRYPTO_REGULAR_SLOTS - 1}::INT16 AS last_sl,
                1::INT8 AS seg_id,
                {bnd_expr} AS is_boundary_excl
            """
        return raw_sql, flag_exprs

    day_bad_total: dict[int, dict[str, int]] = {}
    day_slot_exact: dict[tuple[int, int], list[Any]] = {}
    day_slot_total: dict[tuple[int, int], list[float]] = {}
    chunk_q2_tables: list[pa.Table] = []

    def _acc_exact_scaled(acc: list[int], val_int: int, val_sh: int) -> None:
        if val_int == 0:
            return
        cur_i, cur_s = acc[0], acc[1]
        if cur_i == 0:
            acc[0] = val_int
            acc[1] = val_sh
        elif cur_s == val_sh:
            acc[0] = cur_i + val_int
        elif val_sh > cur_s:
            acc[0] = (cur_i << (val_sh - cur_s)) + val_int
            acc[1] = val_sh
        else:
            acc[0] = cur_i + (val_int << (cur_s - val_sh))

    def _exact_scaled_to_fp64(acc: list[int]) -> float:
        vi, sh = acc[0], acc[1]
        if vi == 0:
            return 0.0
        f64_max = float(np.finfo(np.float64).max)
        try:
            val = float(Fraction(vi, 1 << sh)) if sh >= 0 else float(Fraction(vi << (-sh), 1))
        except OverflowError:
            return float(math.copysign(f64_max, vi))
        return val if math.isfinite(val) else float(math.copysign(f64_max, vi))

    for pred in predicates:
        # Stage 0: Single read_parquet scan per chunk + strict canonical ascending check (P0-2)
        raw_sql, flag_exprs = _build_raw_and_flag_sql(pred)
        con.execute(f"CREATE OR REPLACE TEMP TABLE _raw_c AS ({raw_sql})")
        n_rows_c, is_canon_sorted = con.execute(
            """
            WITH w_o AS (
                SELECT ticker AS tk, epoch_day AS ed, ts_ns,
                       lag(ticker) OVER () AS p_tk,
                       lag(epoch_day) OVER () AS p_ed,
                       lag(ts_ns) OVER () AS p_ts
                FROM _raw_c
            )
            SELECT
                count(*)::BIGINT,
                coalesce(
                    bool_and(
                        p_tk IS NULL
                        OR tk > p_tk
                        OR (tk = p_tk AND (ed > p_ed OR (ed = p_ed AND ts_ns >= p_ts)))
                    ),
                    true
                )
            FROM w_o
            """
        ).fetchone()
        if int(n_rows_c) == 0:
            con.execute("DROP TABLE _raw_c;")
            continue
        if not bool(is_canon_sorted):
            con.execute(
                """
                CREATE OR REPLACE TEMP TABLE _raw_s AS
                SELECT * FROM _raw_c ORDER BY ticker, epoch_day, ts_ns, raw_rn
                """
            )
            con.execute("DROP TABLE _raw_c;")
            con.execute("ALTER TABLE _raw_s RENAME TO _raw_c;")

        cte_sql = f"""
        fl AS (
            SELECT
                raw_rn, ticker, epoch_day, is_half, ts_ns, avail_ns, o, h, l, cl, v,
                qvol_raw, tbq_raw, b_zv, b_bend,
                (ts_ns % {_NS_PER_MIN} != 0) AS b_mis,
                (o <= 0 OR h <= 0 OR l <= 0 OR cl <= 0 OR NOT isfinite(o)
                 OR NOT isfinite(h) OR NOT isfinite(l) OR NOT isfinite(cl)) AS b_np,
                (l > least(o, cl) + 1e-12 OR h < greatest(o, cl) - 1e-12
                 OR h < l - 1e-12) AS b_oh,
                {flag_exprs}
            FROM _raw_c
        ),
        cand_all AS (
            SELECT
                raw_rn, ticker, epoch_day, is_half, ts_ns, avail_ns, o, h, l, cl, v,
                qvol_raw, tbq_raw, sl, last_sl, seg_id,
                coalesce(
                    ticker = lag(ticker) OVER ()
                    AND epoch_day = lag(epoch_day) OVER ()
                    AND ts_ns <= lag(ts_ns) OVER (),
                    false
                ) AS b_dup
            FROM fl
            WHERE NOT is_boundary_excl
              AND NOT b_np AND NOT b_oh AND NOT b_ln AND NOT b_out
              AND NOT b_half AND NOT b_mis AND NOT b_bend
        )
        """

        # Stage 1: Fail-closed Mode A seal check & streaming base + dup counts per epoch_day
        q_bad = con.execute(
            f"""
            WITH {cte_sql},
            base_day AS (
                SELECT
                    epoch_day,
                    max(ts_ns)::BIGINT AS max_ts_ns,
                    max(avail_ns)::BIGINT AS max_all_avail_ns,
                    coalesce(max(avail_ns) FILTER (WHERE NOT is_boundary_excl), 0)::BIGINT
                        AS max_raw_avail_ns,
                    sum((NOT is_boundary_excl)::INT)::BIGINT AS n_raw,
                    sum(is_boundary_excl::INT)::BIGINT AS n_boundary_excl,
                    sum((NOT is_boundary_excl AND b_np)::INT)::BIGINT AS n_nonpos,
                    sum((NOT is_boundary_excl AND b_oh)::INT)::BIGINT AS n_ohlc,
                    sum((NOT is_boundary_excl AND b_zv)::INT)::BIGINT AS n_zvol,
                    sum((NOT is_boundary_excl AND b_out)::INT)::BIGINT AS n_outside,
                    sum((NOT is_boundary_excl AND b_half)::INT)::BIGINT AS n_after_half,
                    sum((NOT is_boundary_excl AND b_ln)::INT)::BIGINT AS n_cn_lunch,
                    sum((NOT is_boundary_excl AND b_mis)::INT)::BIGINT AS n_misaligned,
                    sum((NOT is_boundary_excl AND b_bend)::INT)::BIGINT AS n_malformed_end
                FROM fl
                GROUP BY epoch_day
            ),
            dup_day AS (
                SELECT
                    epoch_day,
                    count(*)::BIGINT AS n_cand_all
                FROM cand_all
                GROUP BY epoch_day
            )
            SELECT
                b.epoch_day,
                b.max_ts_ns,
                b.max_all_avail_ns,
                b.max_raw_avail_ns,
                b.n_raw,
                b.n_boundary_excl,
                coalesce(d.n_cand_all, 0)::BIGINT AS n_clean,
                b.n_nonpos,
                b.n_ohlc,
                0::BIGINT AS n_jump,
                0::BIGINT AS n_dup,
                b.n_zvol,
                b.n_outside,
                b.n_after_half,
                b.n_cn_lunch,
                b.n_misaligned,
                b.n_malformed_end
            FROM base_day b
            LEFT JOIN dup_day d ON b.epoch_day = d.epoch_day
            """
        ).to_arrow_table()

        if enforce_mode_a_seal and q_bad.num_rows > 0:
            max_ed = int(pc.max(q_bad["epoch_day"]).as_py())
            max_ts = int(pc.max(q_bad["max_ts_ns"]).as_py())
            max_av = int(pc.max(q_bad["max_all_avail_ns"]).as_py())
            if (
                max_ed >= SEAL_EPOCH_DAY
                or max_ts >= SEAL_CUTOFF_TS_NS
                or max_av > SEAL_CUTOFF_TS_NS
                or (mkt != "CRYPTO" and max_av >= SEAL_CUTOFF_TS_NS)
            ):
                con.close()
                raise SealViolationError(
                    f"Mode A seal violated in {path.name}: max_day={max_ed}, max_avail={max_av}"
                )

        if q_bad.num_rows > 0:
            qb_ed = q_bad["epoch_day"].to_numpy(zero_copy_only=False)
            qb_mav = q_bad["max_raw_avail_ns"].to_numpy(zero_copy_only=False)
            count_keys = (
                "n_raw",
                "n_boundary_excl",
                "n_clean",
                "n_nonpos",
                "n_ohlc",
                "n_jump",
                "n_dup",
                "n_zvol",
                "n_outside",
                "n_after_half",
                "n_cn_lunch",
                "n_misaligned",
                "n_malformed_end",
            )
            qb_cols = {k: q_bad[k].to_numpy(zero_copy_only=False) for k in count_keys}
            for i in range(q_bad.num_rows):
                d_k = int(qb_ed[i])
                mav_i = int(qb_mav[i])
                cur = day_bad_total.get(d_k)
                if cur is None:
                    entry = {k: int(qb_cols[k][i]) for k in count_keys}
                    entry["max_raw_avail_ns"] = mav_i
                    day_bad_total[d_k] = entry
                else:
                    for k in count_keys:
                        cur[k] += int(qb_cols[k][i])
                    if mav_i > cur["max_raw_avail_ns"]:
                        cur["max_raw_avail_ns"] = mav_i

        # Stage 2a: Materialize ALL candidates & run exact joint accepted-tick dup+jump rule (P1-1)
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE cand_nd_t AS
            WITH {cte_sql},
            nd_w AS (
                SELECT raw_rn, ticker, epoch_day, is_half, avail_ns, sl, last_sl, seg_id,
                       o, h, l, cl, v, qvol_raw, tbq_raw, b_dup,
                       lag(ticker) OVER () AS p_tk,
                       lag(epoch_day) OVER () AS p_ed,
                       lag(seg_id) OVER () AS p_seg,
                       lag(cl) OVER () AS p_cl
                FROM cand_all
            )
            SELECT
                raw_rn, ticker, epoch_day, is_half, avail_ns, sl, last_sl, seg_id,
                o, h, l, cl, v, qvol_raw, tbq_raw, b_dup AS raw_dup,
                CASE
                    WHEN coalesce(ticker = p_tk AND epoch_day = p_ed AND seg_id = p_seg, false)
                        THEN abs(ln(cl / p_cl)) > {jump_threshold}
                    ELSE abs(ln(cl / o)) > {jump_threshold}
                END AS raw_jmp
            FROM nd_w
            """
        )
        con.execute("DROP TABLE _raw_c;")

        n_raw_jmp = int(
            con.execute("SELECT count(*) FROM cand_nd_t WHERE raw_jmp OR raw_dup").fetchone()[0]
        )
        has_jmp_rej = False
        if n_raw_jmp > 0:
            jmp_tbl = con.execute(
                """
                WITH aff AS (
                    SELECT DISTINCT ticker, epoch_day FROM cand_nd_t WHERE raw_jmp OR raw_dup
                )
                SELECT c.ticker, c.epoch_day, c.raw_rn, c.seg_id, c.o, c.cl, c.avail_ns
                FROM cand_nd_t c
                INNER JOIN aff a ON c.ticker = a.ticker AND c.epoch_day = a.epoch_day
                ORDER BY c.ticker, c.epoch_day, c.avail_ns, c.raw_rn
                """
            ).to_arrow_table()
            dup_by_day: dict[int, int] = {}
            rej_rns, rej_by_day = _sequential_accepted_jump_rejections(
                jmp_tbl["ticker"].to_numpy(zero_copy_only=False),
                jmp_tbl["epoch_day"].to_numpy(zero_copy_only=False),
                jmp_tbl["raw_rn"].to_numpy(zero_copy_only=False),
                jmp_tbl["seg_id"].to_numpy(zero_copy_only=False),
                jmp_tbl["o"].to_numpy(zero_copy_only=False),
                jmp_tbl["cl"].to_numpy(zero_copy_only=False),
                jump_threshold,
                ts_ns=jmp_tbl["avail_ns"].to_numpy(zero_copy_only=False),
                dup_by_day_out=dup_by_day,
            )
            if rej_rns:
                has_jmp_rej = True
                rej_arrow = pa.table({"raw_rn": pa.array(rej_rns, type=pa.int64())})
                con.register("_jmp_rej_view", rej_arrow)
                for d_k, n_j in rej_by_day.items():
                    if d_k in day_bad_total:
                        day_bad_total[d_k]["n_jump"] += int(n_j)
                        day_bad_total[d_k]["n_clean"] -= int(n_j)
                for d_k, n_d in dup_by_day.items():
                    if d_k in day_bad_total:
                        day_bad_total[d_k]["n_dup"] += int(n_d)
                        day_bad_total[d_k]["n_clean"] -= int(n_d)

        jmp_filter_sql = (
            "WHERE raw_rn NOT IN (SELECT raw_rn FROM _jmp_rej_view)" if has_jmp_rej else ""
        )

        # Stage 2b: Materialize clean r1_t with unified Lee-Ready sdv & overflow-safe scaling (P2-3)
        # Preserve exact streaming (sid, ts_ns) physical order: NEVER apply PARTITION BY before
        # unpartitioned OVER() windows (tick_sgn/prev_r1m); only join per-sid v_sc when v > 1e150.
        has_huge_v = bool(
            con.execute("SELECT coalesce(max(v) > 1e150, false) FROM cand_nd_t").fetchone()[0]
        )
        if has_huge_v:
            r1_final_sql = """
            v_big AS (
                SELECT sid, max(v) AS v_max FROM step2 GROUP BY sid HAVING max(v) > 1e150
            )
            SELECT
                s.sid, s.ticker, s.epoch_day, s.avail_ns, s.sl, s.last_sl, s.seg_id, s.is_half,
                s.o, s.h, s.l, s.cl, s.v,
                (s.v / coalesce(vb.v_max, 1.0)) AS v_safe,
                s.tp, s.dv,
                CASE WHEN s.qvol_raw IS NOT NULL AND isfinite(s.qvol_raw) AND s.qvol_raw > 0
                     THEN s.qvol_raw / coalesce(vb.v_max, 1.0)
                     ELSE s.tp * (s.v / coalesce(vb.v_max, 1.0)) END AS dv_safe,
                s.lo_p, s.lh_p, s.ll_p, s.lc_p, s.contig, s.r1m, s.prev_r1m,
                CASE
                    WHEN s.tbq_raw IS NOT NULL AND isfinite(s.tbq_raw) AND s.dv > 0
                        THEN 2.0 * least(greatest(s.tbq_raw, 0.0), s.dv) - s.dv
                    ELSE s.tick_sgn * s.dv
                END AS sdv,
                CASE
                    WHEN s.tbq_raw IS NOT NULL AND isfinite(s.tbq_raw) AND s.dv > 0
                        THEN 2.0 * least(
                            greatest(s.tbq_raw / coalesce(vb.v_max, 1.0), 0.0),
                            CASE WHEN s.qvol_raw IS NOT NULL AND isfinite(s.qvol_raw)
                                      AND s.qvol_raw > 0
                                 THEN s.qvol_raw / coalesce(vb.v_max, 1.0)
                                 ELSE s.tp * (s.v / coalesce(vb.v_max, 1.0)) END
                        ) - (
                            CASE WHEN s.qvol_raw IS NOT NULL AND isfinite(s.qvol_raw)
                                      AND s.qvol_raw > 0
                                 THEN s.qvol_raw / coalesce(vb.v_max, 1.0)
                                 ELSE s.tp * (s.v / coalesce(vb.v_max, 1.0)) END
                        )
                    ELSE s.tick_sgn * (
                        CASE WHEN s.qvol_raw IS NOT NULL AND isfinite(s.qvol_raw)
                                  AND s.qvol_raw > 0
                             THEN s.qvol_raw / coalesce(vb.v_max, 1.0)
                             ELSE s.tp * (s.v / coalesce(vb.v_max, 1.0)) END
                    )
                END AS sdv_safe
            FROM step2 s
            LEFT JOIN v_big vb ON s.sid = vb.sid
            ORDER BY s.rn_c
            """
        else:
            r1_final_sql = """
            SELECT
                sid, ticker, epoch_day, avail_ns, sl, last_sl, seg_id, is_half,
                o, h, l, cl, v, v AS v_safe, tp, dv, dv AS dv_safe,
                lo_p, lh_p, ll_p, lc_p, contig, r1m, prev_r1m,
                CASE
                    WHEN tbq_raw IS NOT NULL AND isfinite(tbq_raw) AND dv > 0
                        THEN 2.0 * least(greatest(tbq_raw, 0.0), dv) - dv
                    ELSE tick_sgn * dv
                END AS sdv,
                CASE
                    WHEN tbq_raw IS NOT NULL AND isfinite(tbq_raw) AND dv > 0
                        THEN 2.0 * least(greatest(tbq_raw, 0.0), dv) - dv
                    ELSE tick_sgn * dv
                END AS sdv_safe
            FROM step2
            """
        con.execute(
            f"""
            CREATE OR REPLACE TEMP TABLE r1_t AS
            WITH clean AS (
                SELECT
                    ticker, epoch_day, avail_ns, sl, last_sl, seg_id, is_half, o, h, l, cl, v,
                    (h + l + cl) / 3.0 AS tp,
                    CASE WHEN qvol_raw IS NOT NULL AND isfinite(qvol_raw) AND qvol_raw > 0
                         THEN qvol_raw
                         WHEN isfinite(((h + l + cl) / 3.0) * v)
                         THEN ((h + l + cl) / 3.0) * v
                         ELSE 1.7976931348623157e308 END AS dv,
                    qvol_raw, tbq_raw,
                    ln(o) AS lo_p, ln(h) AS lh_p, ln(l) AS ll_p, ln(cl) AS lc_p,
                    lag(ticker) OVER () AS c_ptk,
                    lag(epoch_day) OVER () AS c_ped,
                    lag(seg_id) OVER () AS c_pseg,
                    lag(cl) OVER () AS c_pcl
                FROM cand_nd_t
                {jmp_filter_sql}
            ),
            step1 AS (
                SELECT
                    row_number() OVER ()::BIGINT AS rn_c,
                    ticker, epoch_day, avail_ns, sl, last_sl, seg_id, is_half,
                    o, h, l, cl, v, tp, dv, qvol_raw, tbq_raw, lo_p, lh_p, ll_p, lc_p,
                    sum(CASE WHEN coalesce(ticker != c_ptk OR epoch_day != c_ped, true)
                             THEN 1 ELSE 0 END)
                        OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)::INT32 AS sid,
                    coalesce(ticker = c_ptk AND epoch_day = c_ped AND seg_id = c_pseg, false)
                        AS contig,
                    CASE WHEN coalesce(ticker = c_ptk AND epoch_day = c_ped AND seg_id = c_pseg,
                                       false)
                         THEN lc_p - ln(c_pcl) ELSE lc_p - lo_p END AS r1m,
                    CASE WHEN coalesce(ticker = c_ptk AND epoch_day = c_ped AND seg_id = c_pseg,
                                       false)
                              AND cl != c_pcl
                              THEN sign(cl - c_pcl)::DOUBLE
                         WHEN cl != o THEN sign(cl - o)::DOUBLE
                         ELSE 0.0::DOUBLE END AS sgn_step
                FROM clean
            ),
            step2 AS (
                SELECT
                    step1.*,
                    CASE WHEN contig THEN lag(r1m) OVER () ELSE NULL END AS prev_r1m,
                    coalesce(
                        last_value(
                            CASE WHEN sgn_step != 0.0 THEN sgn_step
                                 WHEN NOT contig THEN 0.0
                                 ELSE NULL END IGNORE NULLS
                        ) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),
                        0.0
                    ) AS tick_sgn
                FROM step1
            ){"," if has_huge_v else ""}
            {r1_final_sql}
            """
        )
        con.execute("DROP TABLE cand_nd_t;")
        if has_jmp_rej:
            con.unregister("_jmp_rej_view")

        # Stage 2c: Exact 0-ULP Kulisch 48-bit exponent-binned HUGEINT superaccumulator
        # (Pass 5C P0-3: ZERO rounding inside ANY chunk -> exact math.fsum match across ANY
        # multi-chunk split, ANY ticker order, ANY dynamic range 2^-1074..1e308, & sdv cancel!)
        q_tod_cnt = con.execute(
            "SELECT epoch_day, sl, count(*)::BIGINT AS n_clean FROM r1_t GROUP BY epoch_day, sl"
        ).to_arrow_table()
        if q_tod_cnt.num_rows > 0:
            qc_ed = q_tod_cnt["epoch_day"].to_numpy(zero_copy_only=False)
            qc_sl = q_tod_cnt["sl"].to_numpy(zero_copy_only=False)
            qc_nc = q_tod_cnt["n_clean"].to_numpy(zero_copy_only=False)
            for i in range(q_tod_cnt.num_rows):
                n_cl = int(qc_nc[i])
                if n_cl <= 0:
                    continue
                key_ds = (int(qc_ed[i]), int(qc_sl[i]))
                cur_e = day_slot_exact.get(key_ds)
                if cur_e is None:
                    cur_e = [[0, 0], [0, 0], [0, 0], [0, 0], 0]
                    day_slot_exact[key_ds] = cur_e
                cur_e[4] += n_cl

        e_bin_sql = _sql_fdiv("floor(log2(abs(x)))::INT", 48)
        q_tod_k = con.execute(
            f"""
            WITH raw_vals AS (
                SELECT epoch_day, sl, 0::TINYINT AS cid, v AS x
                FROM r1_t WHERE isfinite(v) AND v != 0.0
                UNION ALL
                SELECT epoch_day, sl, 1::TINYINT AS cid, dv AS x
                FROM r1_t WHERE isfinite(dv) AND dv != 0.0
                UNION ALL
                SELECT epoch_day, sl, 2::TINYINT AS cid, (r1m * r1m) AS x
                FROM r1_t WHERE isfinite(r1m) AND r1m != 0.0
                UNION ALL
                SELECT epoch_day, sl, 3::TINYINT AS cid, sdv AS x
                FROM r1_t WHERE isfinite(sdv) AND sdv != 0.0
            ),
            binned AS (
                SELECT
                    epoch_day, sl, cid, x,
                    CASE WHEN floor(log2(abs(x)))::INT < -1008 THEN 1074
                         WHEN floor(log2(abs(x)))::INT < -960 THEN 1061
                         ELSE 53 - 48 * ({e_bin_sql}) END::INT AS sh
                FROM raw_vals
            )
            SELECT
                epoch_day, sl, cid, sh,
                sum(CASE WHEN sh > 1023
                         THEN CAST((x * pow(2.0, 512.0)) * pow(2.0, sh - 512) AS HUGEINT)
                         ELSE CAST(x * pow(2.0, sh) AS HUGEINT) END)::VARCHAR AS h_sum
            FROM binned
            GROUP BY epoch_day, sl, cid, sh
            """
        ).to_arrow_table()
        if q_tod_k.num_rows > 0:
            qk_ed = q_tod_k["epoch_day"].to_numpy(zero_copy_only=False)
            qk_sl = q_tod_k["sl"].to_numpy(zero_copy_only=False)
            qk_cid = q_tod_k["cid"].to_numpy(zero_copy_only=False)
            qk_sh = q_tod_k["sh"].to_numpy(zero_copy_only=False)
            qk_hs = q_tod_k["h_sum"].to_pylist()
            for i in range(q_tod_k.num_rows):
                key_ds = (int(qk_ed[i]), int(qk_sl[i]))
                cur_e = day_slot_exact.get(key_ds)
                if cur_e is None:
                    cur_e = [[0, 0], [0, 0], [0, 0], [0, 0], 0]
                    day_slot_exact[key_ds] = cur_e
                _acc_exact_scaled(cur_e[int(qk_cid[i])], int(qk_hs[i]), int(qk_sh[i]))

        # Stage 3a: Pure single-pass GROUP BY sid session features (P1-3, P2-3, Pass 5C P2-2!)
        q_sess = con.execute(
            f"""
            SELECT
                sid,
                any_value(ticker) AS ticker,
                any_value(epoch_day)::INT32 AS session_epoch_day,
                count(*)::UINT16 AS n_bars_clean,
                max(avail_ns)::BIGINT AS avail_ts_ns,
                max(sl)::INT16 AS max_clean_slot,
                any_value(is_half) AS is_half_day,
                least(sum(v), 1.7976931348623157e308) AS tot_volume,
                least(sum(dv), 1.7976931348623157e308) AS tot_dollar_vol,
                sum(CASE WHEN r1m > 0 THEN r1m * r1m ELSE 0.0 END) AS rs_pos,
                sum(CASE WHEN r1m < 0 THEN r1m * r1m ELSE 0.0 END) AS rs_neg,
                {_HALF_PI} * coalesce(
                    sum(CASE WHEN contig THEN abs(r1m) * abs(prev_r1m) ELSE 0.0 END), 0.0
                ) AS bv_1m,
                sum(r1m * r1m * r1m) AS m3_r,
                sum(r1m * r1m * r1m * r1m) AS m4_r,
                coalesce(
                    2.0 * sqrt(greatest(-covar_samp(r1m, prev_r1m) FILTER (WHERE contig), 0.0)),
                    0.0
                ) AS roll_spread_1m,
                CASE WHEN sum(dv) > 1e-12
                     THEN coalesce(sum(sdv_safe) / nullif(sum(dv_safe), 0.0), 0.0)
                     ELSE 0.0 END AS ofi_1m,
                coalesce(avg(abs(r1m) / sqrt(dv)) FILTER (WHERE dv > 1e-12), 0.0)
                    AS kyle_lambda_1m,
                coalesce(avg(abs(r1m) / dv) FILTER (WHERE dv > 1e-12), 0.0) AS amihud_1m,
                sum((lh_p - ll_p) * (lh_p - ll_p)) * {_PK_INV_DENOM} AS pk_1m,
                sum(greatest(
                    0.5 * (lh_p - ll_p) * (lh_p - ll_p)
                    - {_GK_COEFF} * (lc_p - lo_p) * (lc_p - lo_p), 0.0
                )) AS gk_1m,
                sum(greatest(
                    (lh_p - lc_p) * (lh_p - lo_p) + (ll_p - lc_p) * (ll_p - lo_p), 0.0
                )) AS rs_1m,
                CASE WHEN max(sl) >= {o5_end} AND count(*) FILTER (WHERE sl <= {o5_end}) > 0
                     THEN last(lc_p) FILTER (WHERE sl <= {o5_end})
                          - first(lo_p) FILTER (WHERE sl <= {o5_end})
                     ELSE 0.0 END AS open_5m_ret,
                CASE WHEN max(sl) >= {o15_end} AND count(*) FILTER (WHERE sl <= {o15_end}) > 0
                     THEN last(lc_p) FILTER (WHERE sl <= {o15_end})
                          - first(lo_p) FILTER (WHERE sl <= {o15_end})
                     ELSE 0.0 END AS open_15m_ret,
                CASE WHEN max(sl) >= {o30_end} AND count(*) FILTER (WHERE sl <= {o30_end}) > 0
                     THEN last(lc_p) FILTER (WHERE sl <= {o30_end})
                          - first(lo_p) FILTER (WHERE sl <= {o30_end})
                     ELSE 0.0 END AS open_30m_ret,
                CASE WHEN count(*) FILTER (WHERE sl >= last_sl - 14) > 0
                     THEN coalesce(
                         last(lc_p) - coalesce(
                             last(lc_p) FILTER (WHERE sl < last_sl - 14),
                             first(lo_p) FILTER (WHERE sl >= last_sl - 14)
                         ), 0.0)
                     ELSE 0.0 END AS close_15m_ret,
                CASE WHEN count(*) FILTER (WHERE sl >= last_sl - 29) > 0
                     THEN coalesce(
                         last(lc_p) - coalesce(
                             last(lc_p) FILTER (WHERE sl < last_sl - 29),
                             first(lo_p) FILTER (WHERE sl >= last_sl - 29)
                         ), 0.0)
                     ELSE 0.0 END AS close_30m_ret,
                arg_max(sl, h)::DOUBLE AS running_high_min_idx,
                arg_min(sl, l)::DOUBLE AS running_low_min_idx,
                first(o) AS sess_open,
                max(h) AS sess_high,
                min(l) AS sess_low,
                last(cl) AS sess_close,
                CASE WHEN sum(v) > 1e-12
                     THEN coalesce(sum(dv_safe) / nullif(sum(v_safe), 0.0), last(tp))
                     ELSE last(tp) END AS vwap,
                coalesce(stddev_samp(tp), 0.0) AS tp_std
            FROM r1_t
            GROUP BY sid
            ORDER BY sid
            """
        ).to_arrow_table()

        if q_sess.num_rows > 0:
            # Stage 3b: Slim 3-col segment-aware rough-vol variogram (Pass 4C P1-3: count >= 2!)
            q_rough = con.execute(
                """
                WITH z AS (SELECT sid, seg_id, ln(abs(r1m) + 1e-6) AS z_lv FROM r1_t),
                zl AS (
                    SELECT sid, seg_id, z_lv,
                           lag(z_lv, 1) OVER () AS z1, lag(sid, 1) OVER () AS sid1,
                           lag(seg_id, 1) OVER () AS sg1,
                           lag(z_lv, 2) OVER () AS z2, lag(sid, 2) OVER () AS sid2,
                           lag(seg_id, 2) OVER () AS sg2,
                           lag(z_lv, 4) OVER () AS z4, lag(sid, 4) OVER () AS sid4,
                           lag(seg_id, 4) OVER () AS sg4,
                           lag(z_lv, 8) OVER () AS z8, lag(sid, 8) OVER () AS sid8,
                           lag(seg_id, 8) OVER () AS sg8
                    FROM z
                )
                SELECT
                    sid,
                    CASE WHEN count(*) FILTER (WHERE sid = sid1 AND seg_id = sg1) >= 2
                         THEN avg((z_lv - z1) * (z_lv - z1))
                             FILTER (WHERE sid = sid1 AND seg_id = sg1)
                         ELSE 0.0 END AS mq1,
                    CASE WHEN count(*) FILTER (WHERE sid = sid2 AND seg_id = sg2) >= 2
                         THEN avg((z_lv - z2) * (z_lv - z2))
                             FILTER (WHERE sid = sid2 AND seg_id = sg2)
                         ELSE 0.0 END AS mq2,
                    CASE WHEN count(*) FILTER (WHERE sid = sid4 AND seg_id = sg4) >= 2
                         THEN avg((z_lv - z4) * (z_lv - z4))
                             FILTER (WHERE sid = sid4 AND seg_id = sg4)
                         ELSE 0.0 END AS mq4,
                    CASE WHEN count(*) FILTER (WHERE sid = sid8 AND seg_id = sg8) >= 2
                         THEN avg((z_lv - z8) * (z_lv - z8))
                             FILTER (WHERE sid = sid8 AND seg_id = sg8)
                         ELSE 0.0 END AS mq8
                FROM zl
                GROUP BY sid
                ORDER BY sid
                """
            ).to_arrow_table()

            # Stage 3c: Slim hierarchical 5m->15m->30m->1h->4h RV rollup (CN auction isolated!)
            if mkt == "CN":
                b5_sql = """
                b5 AS (
                    SELECT sid, (sl = 0) AS is_auc,
                           CASE WHEN sl = 0 THEN 0 ELSE (sl - 1) // 5 END::INT16 AS b5,
                           sum(r1m) AS r5
                    FROM r1_t GROUP BY sid, (sl = 0), CASE WHEN sl = 0 THEN 0 ELSE (sl - 1) // 5 END
                ),
                b15 AS (
                    SELECT sid, is_auc, (b5 // 3)::INT16 AS b15, sum(r5) AS r15, sum(r5 * r5) AS rv5
                    FROM b5 GROUP BY sid, is_auc, b5 // 3
                ),
                b30 AS (
                    SELECT sid, is_auc, (b15 // 2)::INT16 AS b30, sum(r15) AS r30,
                           sum(r15 * r15) AS rv15, sum(rv5) AS rv5
                    FROM b15 GROUP BY sid, is_auc, b15 // 2
                ),
                b60 AS (
                    SELECT sid, is_auc, (b30 // 2)::INT16 AS b60, sum(r30) AS r60,
                           sum(r30 * r30) AS rv30, sum(rv15) AS rv15, sum(rv5) AS rv5
                    FROM b30 GROUP BY sid, is_auc, b30 // 2
                ),
                b240 AS (
                    SELECT sid, is_auc, (b60 // 4)::INT16 AS b240, sum(r60) AS r240,
                           sum(r60 * r60) AS rv60, sum(rv30) AS rv30,
                           sum(rv15) AS rv15, sum(rv5) AS rv5
                    FROM b60 GROUP BY sid, is_auc, b60 // 4
                )
                """
            else:
                b5_sql = """
                b5 AS (
                    SELECT sid, (sl // 5)::INT16 AS b5, sum(r1m) AS r5
                    FROM r1_t GROUP BY sid, sl // 5
                ),
                b15 AS (
                    SELECT sid, (b5 // 3)::INT16 AS b15, sum(r5) AS r15, sum(r5 * r5) AS rv5
                    FROM b5 GROUP BY sid, b5 // 3
                ),
                b30 AS (
                    SELECT sid, (b15 // 2)::INT16 AS b30, sum(r15) AS r30,
                           sum(r15 * r15) AS rv15, sum(rv5) AS rv5
                    FROM b15 GROUP BY sid, b15 // 2
                ),
                b60 AS (
                    SELECT sid, (b30 // 2)::INT16 AS b60, sum(r30) AS r60,
                           sum(r30 * r30) AS rv30, sum(rv15) AS rv15, sum(rv5) AS rv5
                    FROM b30 GROUP BY sid, b30 // 2
                ),
                b240 AS (
                    SELECT sid, (b60 // 4)::INT16 AS b240, sum(r60) AS r240,
                           sum(r60 * r60) AS rv60, sum(rv30) AS rv30,
                           sum(rv15) AS rv15, sum(rv5) AS rv5
                    FROM b60 GROUP BY sid, b60 // 4
                )
                """
            q_rv = con.execute(
                f"""
                WITH {b5_sql}
                SELECT sid,
                       sum(rv5) AS rv_5m,
                       sum(rv15) AS rv_15m,
                       sum(rv30) AS rv_30m,
                       sum(rv60) AS rv_1h,
                       sum(r240 * r240) AS rv_4h
                FROM b240
                GROUP BY sid
                ORDER BY sid
                """
            ).to_arrow_table()

            # Stage 3d: Exact 0-ULP C-speed segmented running-high drawdown (zero struct_pack!)
            q_dd = con.execute("SELECT sid, h, cl FROM r1_t").to_arrow_table()
            sid_dd = q_dd["sid"].to_numpy(zero_copy_only=False)
            h_dd = q_dd["h"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            cl_dd = q_dd["cl"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
            run_h_dd = pd.Series(h_dd).groupby(sid_dd, sort=False).cummax().to_numpy()
            dd_vec = np.minimum((cl_dd - run_h_dd) / np.maximum(run_h_dd, 1e-12), 0.0)
            chg_dd = np.empty(sid_dd.shape[0], dtype=np.bool_)
            chg_dd[0] = True
            chg_dd[1:] = sid_dd[1:] != sid_dd[:-1]
            starts_dd = np.flatnonzero(chg_dd)
            max_dd_arr = np.minimum.reduceat(dd_vec, starts_dd)
            if not np.array_equal(sid_dd[starts_dd], q_sess["sid"].to_numpy(zero_copy_only=False)):
                raise RuntimeError("Internal sid ordering mismatch between r1_t and q_sess")

            q2_chunk = q_sess.drop(["sid"])
            q2_chunk = q2_chunk.append_column(
                "max_dd_from_high", pa.array(max_dd_arr, type=pa.float64())
            )
            for col_r in ("mq1", "mq2", "mq4", "mq8"):
                q2_chunk = q2_chunk.append_column(col_r, q_rough[col_r])
            for col_v in ("rv_5m", "rv_15m", "rv_30m", "rv_1h", "rv_4h"):
                q2_chunk = q2_chunk.append_column(col_v, q_rv[col_v])
            chunk_q2_tables.append(q2_chunk)

        con.execute("DROP TABLE r1_t;")

    con.close()

    # Finalize exact multi-chunk HUGEINT TOD sums to nearest-even FP64 (Pass 4C P0-4: 0 ULP!)
    for key_ds, ex_rec in day_slot_exact.items():
        day_slot_total[key_ds] = [
            _exact_scaled_to_fp64(ex_rec[0]),
            _exact_scaled_to_fp64(ex_rec[1]),
            _exact_scaled_to_fp64(ex_rec[2]),
            _exact_scaled_to_fp64(ex_rec[3]),
            float(ex_rec[4]),
        ]

    if chunk_q2_tables:
        q2_tbl = (
            chunk_q2_tables[0] if len(chunk_q2_tables) == 1 else pa.concat_tables(chunk_q2_tables)
        )
        q2_tbl = q2_tbl.sort_by([("ticker", "ascending"), ("session_epoch_day", "ascending")])
    else:
        q2_tbl = pa.table({})

    sess_dict: dict[str, np.ndarray] = {}
    if q2_tbl.num_rows > 0:
        n_sess = q2_tbl.num_rows
        tk_arr = q2_tbl["ticker"].to_numpy(zero_copy_only=False)
        dy_arr = q2_tbl["session_epoch_day"].to_numpy(zero_copy_only=False).astype(np.int32)
        nb_arr = q2_tbl["n_bars_clean"].to_numpy(zero_copy_only=False).astype(np.uint16)
        av_arr = q2_tbl["avail_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64)
        msl_arr = q2_tbl["max_clean_slot"].to_numpy(zero_copy_only=False).astype(np.int16)
        hf_arr = q2_tbl["is_half_day"].to_numpy(zero_copy_only=False).astype(np.bool_)
        tv_arr = q2_tbl["tot_volume"].to_numpy(zero_copy_only=False).astype(np.float64)
        tdv_arr = q2_tbl["tot_dollar_vol"].to_numpy(zero_copy_only=False).astype(np.float64)

        rs_pos = q2_tbl["rs_pos"].to_numpy(zero_copy_only=False).astype(np.float64)
        rs_neg = q2_tbl["rs_neg"].to_numpy(zero_copy_only=False).astype(np.float64)
        rv_1m = rs_pos + rs_neg  # exact identity RS+ + RS- == RV_1m!
        signed_jump = rs_pos - rs_neg
        bv_1m = q2_tbl["bv_1m"].to_numpy(zero_copy_only=False).astype(np.float64)
        jv_1m = np.maximum(rv_1m - bv_1m, 0.0)
        m3_r = q2_tbl["m3_r"].to_numpy(zero_copy_only=False).astype(np.float64)
        m4_r = q2_tbl["m4_r"].to_numpy(zero_copy_only=False).astype(np.float64)
        cnt_f = nb_arr.astype(np.float64)
        rskew_1m = np.where(
            (cnt_f >= 3.0) & (rv_1m > 1e-24),
            np.sqrt(cnt_f) * m3_r / np.maximum(rv_1m, 1e-24) ** 1.5,
            0.0,
        )
        rkurt_1m = np.where(
            (cnt_f >= 4.0) & (rv_1m > 1e-24),
            cnt_f * m4_r / np.maximum(rv_1m * rv_1m, 1e-48),
            0.0,
        )

        mq1 = q2_tbl["mq1"].to_numpy(zero_copy_only=False).astype(np.float64)
        mq2 = q2_tbl["mq2"].to_numpy(zero_copy_only=False).astype(np.float64)
        mq4 = q2_tbl["mq4"].to_numpy(zero_copy_only=False).astype(np.float64)
        mq8 = q2_tbl["mq8"].to_numpy(zero_copy_only=False).astype(np.float64)
        mq_mat = np.vstack([mq1, mq2, mq4, mq8])
        ok_rough = (nb_arr >= 17) & np.all(np.isfinite(mq_mat) & (mq_mat > 1e-24), axis=0)
        rough_1m = np.full(n_sess, 0.5, dtype=np.float64)
        if np.any(ok_rough):
            log_lags = np.log(np.array([1.0, 2.0, 4.0, 8.0], dtype=np.float64))
            ll_m = float(log_lags.mean())
            ll_v = float(np.sum((log_lags - ll_m) ** 2))
            ys = 0.5 * np.log(mq_mat[:, ok_rough])
            ym = ys.mean(axis=0, keepdims=True)
            slope = np.sum((log_lags[:, None] - ll_m) * (ys - ym), axis=0) / ll_v
            rough_1m[ok_rough] = np.clip(np.where(np.isfinite(slope), slope, 0.5), 0.01, 0.99)

        s_open = q2_tbl["sess_open"].to_numpy(zero_copy_only=False).astype(np.float64)
        s_high = q2_tbl["sess_high"].to_numpy(zero_copy_only=False).astype(np.float64)
        s_low = q2_tbl["sess_low"].to_numpy(zero_copy_only=False).astype(np.float64)
        s_close = q2_tbl["sess_close"].to_numpy(zero_copy_only=False).astype(np.float64)
        vwap_s = q2_tbl["vwap"].to_numpy(zero_copy_only=False).astype(np.float64)
        tp_std = q2_tbl["tp_std"].to_numpy(zero_copy_only=False).astype(np.float64)
        vwap_z = np.where(
            tp_std > 1e-12 * s_close, (s_close - vwap_s) / np.maximum(tp_std, 1e-12 * s_close), 0.0
        )
        vwap_rel = (s_close - vwap_s) / np.maximum(vwap_s, 1e-12)

        sess_dict = {
            "ticker": tk_arr,
            "session_epoch_day": dy_arr,
            "avail_ts_ns": av_arr,
            "max_clean_slot": msl_arr,
            "is_half_day": hf_arr,
            "n_bars_clean": nb_arr,
            "tot_volume": tv_arr,
            "tot_dollar_vol": tdv_arr,
            "sess_open": s_open,
            "sess_high": s_high,
            "sess_low": s_low,
            "sess_close": s_close,
            "rv_1m": rv_1m,
            "bv_1m": bv_1m,
            "jv_1m": jv_1m,
            "rs_pos": rs_pos,
            "rs_neg": rs_neg,
            "signed_jump": signed_jump,
            "rskew_1m": rskew_1m,
            "rkurt_1m": rkurt_1m,
            "roll_spread_1m": q2_tbl["roll_spread_1m"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "ofi_1m": np.clip(
                q2_tbl["ofi_1m"].to_numpy(zero_copy_only=False).astype(np.float64), -1.0, 1.0
            ),
            "kyle_lambda_1m": q2_tbl["kyle_lambda_1m"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "amihud_1m": q2_tbl["amihud_1m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "pk_1m": q2_tbl["pk_1m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "gk_1m": q2_tbl["gk_1m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rs_1m": q2_tbl["rs_1m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "open_5m_ret": q2_tbl["open_5m_ret"].to_numpy(zero_copy_only=False).astype(np.float64),
            "open_15m_ret": q2_tbl["open_15m_ret"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "open_30m_ret": q2_tbl["open_30m_ret"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "close_15m_ret": q2_tbl["close_15m_ret"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "close_30m_ret": q2_tbl["close_30m_ret"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "running_high_min_idx": q2_tbl["running_high_min_idx"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "running_low_min_idx": q2_tbl["running_low_min_idx"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "max_dd_from_high": q2_tbl["max_dd_from_high"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64),
            "vwap_zscore_close": vwap_z,
            "gap_fill_ratio": np.zeros(n_sess, dtype=np.float64),
            "rv_5m": q2_tbl["rv_5m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rv_15m": q2_tbl["rv_15m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rv_30m": q2_tbl["rv_30m"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rv_1h": q2_tbl["rv_1h"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rv_4h": q2_tbl["rv_4h"].to_numpy(zero_copy_only=False).astype(np.float64),
            "rough_vol_h_1m": rough_1m,
            "vwap_rel_close": vwap_rel,
        }

    return _finalize_sessions_and_market_days(
        mkt=mkt,
        era_bucket=era_bucket,
        path=path,
        enforce_mode_a_seal=enforce_mode_a_seal,
        sess_dict=sess_dict,
        day_bad_total=day_bad_total,
        day_slot_total=day_slot_total,
        keep_tickers=keep_tickers,
        prior_close_by_ticker=prior_close_by_ticker,
        engine_used="duckdb",
    )


def rescue_single_1m_parquet_file(
    path: Path,
    *,
    market: str,
    era_bucket: str,
    enforce_mode_a_seal: bool,
    keep_tickers: frozenset[str] | None = None,
    prior_close_by_ticker: Mapping[str, tuple[int, float, int]] | None = None,
    jump_threshold: float = 0.50,
    engine: str = "duckdb",
    duckdb_threads: int = 1,
) -> dict[str, Any]:
    """Stream ONE full yearly/source 1m parquet file in native FP64.

    Defaults to ``engine="duckdb"`` (L1-cache-resident vectorized C++ FP64 engine, ~10-20x faster
    on shared-DRAM DGX hosts). Fails closed if ``engine="duckdb"`` is requested without DuckDB
    installed (P0-3: never silently falls back!). ``engine="numpy"`` groups bars into disjoint
    chronological ``session_date`` batches across ALL row groups so no ``(ticker, session_date)``
    session is EVER split across row-group boundaries regardless of row-group order!
    """
    if engine not in ("duckdb", "numpy", "auto"):
        raise ValueError(f"Unsupported engine={engine!r}; expected 'duckdb', 'numpy', or 'auto'")
    if engine == "duckdb":
        if _duckdb is None:
            raise RuntimeError(
                "engine='duckdb' was explicitly requested but duckdb is not installed; "
                "refusing silent fallback to engine='numpy' (P0-3)"
            )
        return _rescue_single_1m_parquet_duckdb(
            path,
            market=market,
            era_bucket=era_bucket,
            enforce_mode_a_seal=enforce_mode_a_seal,
            keep_tickers=keep_tickers,
            prior_close_by_ticker=prior_close_by_ticker,
            jump_threshold=jump_threshold,
            threads=duckdb_threads,
        )
    if engine == "auto" and _duckdb is not None:
        return _rescue_single_1m_parquet_duckdb(
            path,
            market=market,
            era_bucket=era_bucket,
            enforce_mode_a_seal=enforce_mode_a_seal,
            keep_tickers=keep_tickers,
            prior_close_by_ticker=prior_close_by_ticker,
            jump_threshold=jump_threshold,
            threads=duckdb_threads,
        )
    mkt = market_from_str(market)
    pf = pq.ParquetFile(path)
    schema_names = set(pf.schema_arrow.names)
    is_crypto_schema = "symbol" in schema_names and "bar_start_ts_ms" in schema_names
    ts_ns_t = pa.timestamp("ns", tz="UTC")

    if is_crypto_schema:
        read_cols = [
            c_name
            for c_name in (
                "symbol",
                "session_date",
                "bar_start_ts_ms",
                "bar_end_ts_ms",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_volume",
                "taker_buy_quote_volume",
            )
            if c_name in schema_names
        ]
    else:
        read_cols = [
            "ticker",
            "timestamp_utc",
            "session_date",
            "session_type",
            "open",
            "high",
            "low",
            "close",
            "volume",
        ]

    prev_ticker_close: dict[str, tuple[int, float, int]] = (
        dict(prior_close_by_ticker) if prior_close_by_ticker is not None else {}
    )
    day_bad_total: dict[int, dict[str, int]] = {}
    day_slot_total: dict[tuple[int, int], list[float]] = {}
    all_sess_chunks: list[dict[str, np.ndarray]] = []

    date_cache: dict[str, int] = {}
    ticker_to_id: dict[str, int] = {}
    ticker_dict: list[str] = []

    def _encode_tickers(tk_col: pa.ChunkedArray | pa.Array) -> np.ndarray:
        enc = pc.dictionary_encode(tk_col).combine_chunks()
        vals = enc.dictionary.to_pylist()
        lut = np.empty(len(vals), dtype=np.int32)
        for idx_v, s_val in enumerate(vals):
            s_str = str(s_val)
            gid = ticker_to_id.get(s_str)
            if gid is None:
                gid = len(ticker_dict)
                ticker_to_id[s_str] = gid
                ticker_dict.append(s_str)
            lut[idx_v] = gid
        return lut[enc.indices.to_numpy(zero_copy_only=False)]

    def _dates_to_days(sd_arr: pa.ChunkedArray | pa.Array) -> np.ndarray:
        d_enc = pc.dictionary_encode(sd_arr).combine_chunks()
        d_vals = d_enc.dictionary.to_pylist()
        lut = np.empty(len(d_vals), dtype=np.int32)
        for idx_v, s_val in enumerate(d_vals):
            s_str = str(s_val)
            ed = date_cache.get(s_str)
            if ed is None:
                ed = iso_to_epoch_day(s_str)
                date_cache[s_str] = ed
            lut[idx_v] = ed
        return lut[d_enc.indices.to_numpy(zero_copy_only=False)]

    # Build strictly disjoint chronological session_date batches across ALL row groups so NO
    # (ticker, session_date) session can EVER be split across row-group boundaries (P0-3)!
    total_rows_meta = int(pf.metadata.num_rows) if pf.metadata is not None else 0
    batch_filters: list[list[tuple[str, str, Any]] | None] = []
    if total_rows_meta <= 5_000_000:
        batch_filters.append(None)
    else:
        sd_tbl = pq.read_table(path, columns=["session_date"])
        vc = pc.value_counts(sd_tbl["session_date"]).to_pylist()
        day_counts = sorted(
            (str(item["values"]), int(item["counts"])) for item in vc if item["values"] is not None
        )
        cur_batch: list[str] = []
        cur_rows = 0
        for d_val, cnt_v in day_counts:
            if cur_batch and cur_rows + cnt_v > 5_000_000:
                batch_filters.append([("session_date", "in", cur_batch)])
                cur_batch = []
                cur_rows = 0
            cur_batch.append(d_val)
            cur_rows += cnt_v
        if cur_batch:
            batch_filters.append([("session_date", "in", cur_batch)])

    for flt in batch_filters:
        tb = (
            pq.read_table(path, columns=read_cols, use_threads=False)
            if flt is None
            else pq.read_table(path, columns=read_cols, filters=flt, use_threads=False)
        )
        n = tb.num_rows
        if n == 0:
            continue

        if is_crypto_schema:
            tk_id_arr = _encode_tickers(tb["symbol"])
            dy_arr = _dates_to_days(tb["session_date"])
            ts_arr = (
                tb["bar_start_ts_ms"]
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.int64)
                * 1_000_000
            )
            bend_arr = (
                tb["bar_end_ts_ms"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.int64)
                * 1_000_000
                if "bar_end_ts_ms" in tb.column_names
                else None
            )
            st_arr = np.zeros(n, dtype=np.int8)
            qv_arr = (
                tb["quote_volume"]
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.float64, copy=False)
                if "quote_volume" in tb.column_names
                else None
            )
            tbq_arr = (
                tb["taker_buy_quote_volume"]
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.float64, copy=False)
                if "taker_buy_quote_volume" in tb.column_names
                else None
            )
        else:
            tk_id_arr = _encode_tickers(tb["ticker"])
            dy_arr = _dates_to_days(tb["session_date"])
            ts_arr = (
                tb["timestamp_utc"]
                .cast(ts_ns_t)
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .view("int64")
            )
            bend_arr = None
            st_arr = (
                tb["session_type"]
                .combine_chunks()
                .to_numpy(zero_copy_only=False)
                .astype(np.int8, copy=False)
            )
            qv_arr = None
            tbq_arr = None

        o_arr = (
            tb["open"]
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)
        )
        h_arr = (
            tb["high"]
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)
        )
        lo_arr = (
            tb["low"].combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
        )
        c_arr = (
            tb["close"]
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)
        )
        v_arr = (
            tb["volume"]
            .combine_chunks()
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)
        )

        sess_c, bad_c, tod_c = _extract_group_batch_vectorized(
            market=mkt,
            ticker_ids=tk_id_arr,
            ticker_dict=ticker_dict,
            session_dates_day=dy_arr,
            ts_ns=ts_arr,
            bar_end_ns=bend_arr,
            session_type=st_arr,
            o=o_arr,
            h=h_arr,
            lo=lo_arr,
            c=c_arr,
            v=v_arr,
            qvol=qv_arr,
            tbqvol=tbq_arr,
            prev_ticker_close_state=prev_ticker_close,
            enforce_mode_a_seal=enforce_mode_a_seal,
            jump_threshold=jump_threshold,
        )

        for d_k, bc in bad_c.items():
            cur = day_bad_total.get(d_k)
            if cur is None:
                day_bad_total[d_k] = dict(bc)
            else:
                for k_name, v_cnt in bc.items():
                    if k_name == "max_raw_avail_ns":
                        cur[k_name] = max(cur.get(k_name, -(2**62)), int(v_cnt))
                    else:
                        cur[k_name] = cur.get(k_name, 0) + int(v_cnt)

        for k_ds, vals in tod_c.items():
            cur_v = day_slot_total.get(k_ds)
            if cur_v is None:
                day_slot_total[k_ds] = vals
            else:
                for j in range(5):
                    cur_v[j] += vals[j]

        if sess_c:
            all_sess_chunks.append(sess_c)

    sess_dict_merged: dict[str, np.ndarray] = {}
    if all_sess_chunks:
        raw_merged = {
            k: np.concatenate([ch[k] for ch in all_sess_chunks]) for k in all_sess_chunks[0]
        }
        # Ensure deterministic (ticker, session_epoch_day) order across batches
        tk_str = raw_merged["ticker"].astype(str)
        order = np.lexsort((raw_merged["session_epoch_day"], tk_str))
        sess_dict_merged = {k: arr[order] for k, arr in raw_merged.items()}

    return _finalize_sessions_and_market_days(
        mkt=mkt,
        era_bucket=era_bucket,
        path=path,
        enforce_mode_a_seal=enforce_mode_a_seal,
        sess_dict=sess_dict_merged,
        day_bad_total=day_bad_total,
        day_slot_total=day_slot_total,
        keep_tickers=keep_tickers,
        prior_close_by_ticker=prior_close_by_ticker,
        engine_used="numpy",
    )


def build_causal_checkpoints_and_tod_tables(
    market: str,
    day_slot_tod: Mapping[tuple[int, int], Sequence[float]],
    *,
    tod_window_sessions: int = 20,
    min_obs: int = 3,
    enforce_mode_a_seal: bool = False,
    session_calendar_days: Sequence[int] | None = None,
    tape_end_ts_ns: int | None = None,
    capture_watermark_ts_ns: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build strictly causal market intraday checkpoints & stable daily lagged-20d TOD profiles.

    - ``checkpoints_df``:
      * Supports an explicit external non-data-derived ``capture_watermark_ts_ns`` (and legacy
        ``tape_end_ts_ns``) so live Mode B captures never emit post-capture phantom checkpoints.
      * Emits strictly causal per-checkpoint ``last_obs_slot`` and ``is_stale_checkpoint``
        (``last_obs_slot < checkpoint_slot``), computed solely from slots ``0..checkpoint_slot``,
        so any partial session or stalled feed is flagged without afternoon lookahead (P1-1).
      * When ``session_calendar_days is None``, a checkpoint ``(d, c)`` is emitted ONLY if at
        least one clean bar with ``bar_avail_ts_ns <= cp_ts_ns`` has already arrived by checkpoint
        ``c`` (``pref_cnt[eff_slot] > 0``), so an afternoon-only print NEVER creates a morning row!
    - ``tod_df``:
      * Unifies ``lagged_20d_mean_rv_bar`` with ``require_positive=False`` (all finite ``rv >= 0``)
        identically across all markets, Crypto midnight-only overrides, and post-close emission
        (Pass 4C P0-2).
      * In non-calendar mode (``session_calendar_days is None``), emits EVERY as-of TOD profile
        indexed at ``effective_from_epoch_day = next_open_day(market, days[ti])`` purely as a
        function of ``days[0..ti]`` (skipping midnight-only Crypto days), guaranteeing 100%
        bit-for-bit append invariance across arbitrary outage/gap days (Pass 4C P0-3!).
      * Stores BOTH explicit scopes: ``lagged_20d_mean_vol`` (market-total) AND
        ``lagged_20d_per_asset_vol`` (per-active-asset mean), stamped with exact
        ``profile_avail_ts_ns < session_open_ts_ns(market, effective_from_epoch_day)``.
    """
    mkt = market_from_str(market)
    if not day_slot_tod and not session_calendar_days:
        return pd.DataFrame(), pd.DataFrame()

    n_slots = (
        US_REGULAR_SLOTS
        if mkt == "US"
        else (CN_REGULAR_SLOTS if mkt == "CN" else CRYPTO_REGULAR_SLOTS)
    )
    use_calendar_mode = session_calendar_days is not None
    if session_calendar_days is not None:
        days = sorted({int(d) for d in session_calendar_days})
    else:
        days = sorted({int(d) for d, _ in day_slot_tod})
    if not days:
        return pd.DataFrame(), pd.DataFrame()

    if enforce_mode_a_seal and any(d >= SEAL_EPOCH_DAY for d in days):
        raise SealViolationError(
            f"Mode A seal violated in checkpoint builder for {mkt}: max_day={max(days)}"
        )

    eff_cutoff_candidates = [
        int(x) for x in (tape_end_ts_ns, capture_watermark_ts_ns) if x is not None
    ]
    eff_cutoff_ns: int | None = min(eff_cutoff_candidates) if eff_cutoff_candidates else None

    t_len = len(days)
    day_to_idx = {d: i for i, d in enumerate(days)}
    vol_mat = np.zeros((t_len, n_slots), dtype=np.float64)
    dvol_mat = np.zeros((t_len, n_slots), dtype=np.float64)
    rv_mat = np.zeros((t_len, n_slots), dtype=np.float64)
    sdv_mat = np.zeros((t_len, n_slots), dtype=np.float64)
    cnt_mat = np.zeros((t_len, n_slots), dtype=np.float64)

    for (d_k, s_k), vals in day_slot_tod.items():
        ti_opt = day_to_idx.get(int(d_k))
        if ti_opt is not None and 0 <= int(s_k) < n_slots:
            vol_mat[ti_opt, int(s_k)] = float(vals[0])
            dvol_mat[ti_opt, int(s_k)] = float(vals[1])
            rv_mat[ti_opt, int(s_k)] = float(vals[2])
            sdv_mat[ti_opt, int(s_k)] = float(vals[3])
            cnt_mat[ti_opt, int(s_k)] = float(vals[4])

    # Per-active-asset mean volume & per-bar RV matrices [T, n_slots]
    per_asset_vol_mat = np.where(cnt_mat > 0.0, vol_mat / np.maximum(cnt_mat, 1.0), np.nan)
    per_bar_rv_mat = np.where(cnt_mat > 0.0, rv_mat / np.maximum(cnt_mat, 1.0), np.nan)

    # Strictly lagged 20-session same-minute TOD profiles [T, n_slots] (depends ONLY on < t!).
    # Pass 4C P0-2: Unify require_positive=False for per_bar_rv_mat everywhere!
    tod_vol = build_lagged_tod_minute_profile(
        vol_mat, window=tod_window_sessions, min_obs=min_obs, require_positive=True
    )
    tod_per_asset = build_lagged_tod_minute_profile(
        per_asset_vol_mat, window=tod_window_sessions, min_obs=min_obs, require_positive=True
    )
    tod_rv = build_lagged_tod_minute_profile(
        per_bar_rv_mat, window=tod_window_sessions, min_obs=min_obs, require_positive=False
    )
    crypto_has_pre_mid = (
        np.any(cnt_mat[:, :-1] > 0.0, axis=1) if mkt == "CRYPTO" else np.ones(t_len, dtype=np.bool_)
    )

    def _agg_window_rows(
        mat_src: np.ndarray,
        row_ids: list[int],
        *,
        require_positive: bool,
        col_slice: slice | int,
        eps: float = 1e-8,
    ) -> np.ndarray | float:
        """Exact parity with build_lagged_tod_minute_profile (Pass 5C P0-2: eps=1e-8 + sum)."""
        if not row_ids:
            if isinstance(col_slice, int):
                return np.nan
            return np.full(n_slots - 1, np.nan, dtype=np.float64)
        sub = mat_src[row_ids, col_slice]
        mask = (
            (np.isfinite(sub) & (sub > 0.0))
            if require_positive
            else (np.isfinite(sub) & (sub >= 0.0))
        )
        if isinstance(col_slice, int):
            cnt_i = int(np.sum(mask))
            if cnt_i < min_obs:
                return np.nan
            mean_i = float(np.sum(np.where(mask, sub, 0.0), dtype=np.float64) / float(cnt_i))
            return max(mean_i, eps) if require_positive else mean_i
        cnt = np.sum(mask, axis=0)
        s_v = np.sum(np.where(mask, sub, 0.0), axis=0, dtype=np.float64)
        mean_v = s_v / np.maximum(cnt, 1)
        floored = np.maximum(mean_v, eps) if require_positive else mean_v
        return np.where(cnt >= min_obs, floored, np.nan)

    crypto_avail_prev_idx: list[int | None] = [None] * t_len
    if mkt == "CRYPTO" and t_len > 1:
        last_sl = CRYPTO_REGULAR_SLOTS - 1
        for ti in range(1, t_len):
            d_cur = days[ti]
            # Eligible prior days for slots 0..1438: all j < ti except midnight-only d-1
            elig_main = [
                j for j in range(ti) if (days[j] < d_cur - 1) or bool(crypto_has_pre_mid[j])
            ]
            win_main = elig_main[-tod_window_sessions:]
            # Eligible prior days for slot 1439: strictly days[j] < d_cur - 1 (completion < open(d))
            elig_last = [j for j in range(ti) if days[j] < d_cur - 1]
            win_last = elig_last[-tod_window_sessions:]
            crypto_avail_prev_idx[ti] = (
                win_main[-1] if win_main else (win_last[-1] if win_last else None)
            )
            if len(elig_main) < ti:
                tod_vol[ti, :-1] = _agg_window_rows(
                    vol_mat, win_main, require_positive=True, col_slice=slice(0, last_sl)
                )
                tod_per_asset[ti, :-1] = _agg_window_rows(
                    per_asset_vol_mat, win_main, require_positive=True, col_slice=slice(0, last_sl)
                )
                tod_rv[ti, :-1] = _agg_window_rows(
                    per_bar_rv_mat, win_main, require_positive=False, col_slice=slice(0, last_sl)
                )
            if days[ti - 1] == d_cur - 1:
                tod_vol[ti, last_sl] = _agg_window_rows(
                    vol_mat, win_last, require_positive=True, col_slice=last_sl
                )
                tod_per_asset[ti, last_sl] = _agg_window_rows(
                    per_asset_vol_mat, win_last, require_positive=True, col_slice=last_sl
                )
                tod_rv[ti, last_sl] = _agg_window_rows(
                    per_bar_rv_mat, win_last, require_positive=False, col_slice=last_sl
                )

    # 1. Causal intraday checkpoints table (100% FP64 + strictly causal staleness flags, P1-1!)
    cp_rows: list[dict[str, Any]] = []
    checkpoints = MARKET_CHECKPOINT_SLOTS[mkt]
    mkt_id = int(market_to_id(mkt))
    days_arr = np.array(days, dtype=np.int64)
    off_mins = get_utc_offset_minutes(mkt, days_arr)
    if mkt == "US":
        close_mins_us = us_session_close_local_min(days_arr)
        half_flags = (close_mins_us > 0) & (close_mins_us < 960)
    else:
        close_mins_us = np.zeros(t_len, dtype=np.int32)
        half_flags = np.zeros(t_len, dtype=np.bool_)

    slot_arange = np.arange(n_slots, dtype=np.int32)
    for ti, d_int in enumerate(days):
        d_iso = epoch_day_to_iso(d_int)
        is_half = bool(half_flags[ti])
        max_valid_slot = session_last_rth_slot(mkt, d_int)
        pref_vol = neumaier_cumsum_1d(vol_mat[ti])
        pref_dvol = neumaier_cumsum_1d(dvol_mat[ti])
        pref_rv = neumaier_cumsum_1d(rv_mat[ti])
        pref_sdv = neumaier_cumsum_1d(sdv_mat[ti])
        pref_cnt = neumaier_cumsum_1d(cnt_mat[ti])
        # Strictly causal prefix last-observed slot (depends ONLY on slots 0..s!)
        pref_last_obs = np.maximum.accumulate(np.where(cnt_mat[ti] > 0.0, slot_arange, -1))
        tod_v_t = tod_vol[ti]
        pref_tod_vol = neumaier_cumsum_1d(np.where(np.isfinite(tod_v_t), tod_v_t, 0.0))

        for cp_name, cp_slot in checkpoints:
            eff_slot = min(cp_slot, max_valid_slot)
            if mkt == "US" and is_half and cp_slot > max_valid_slot and cp_name != "close":
                continue
            # Avoid emitting duplicate early_close_270 / half_close_210 when identical to close
            if mkt == "US" and cp_name == "early_close_270" and max_valid_slot != 269:
                continue
            # Compute exact contractual UTC ns of checkpoint completion
            loc_min = rth_slot_to_local_minute(mkt, eff_slot)
            if mkt == "US":
                cp_ts_ns = (
                    d_int * 1440 + loc_min - int(off_mins[ti])
                ) * _NS_PER_MIN + _BAR_CLOSE_OFFSET_NS
            elif mkt == "CN":
                cp_ts_ns = (d_int * 1440 + loc_min - int(off_mins[ti])) * _NS_PER_MIN
            else:
                cp_ts_ns = d_int * _NS_PER_DAY + eff_slot * _NS_PER_MIN + _BAR_CLOSE_OFFSET_NS

            if eff_cutoff_ns is not None and cp_ts_ns > eff_cutoff_ns:
                continue

            if enforce_mode_a_seal and cp_ts_ns >= SEAL_CUTOFF_TS_NS:
                if (
                    mkt == "CRYPTO"
                    and d_int == SEAL_EPOCH_DAY - 1
                    and eff_slot == CRYPTO_REGULAR_SLOTS - 1
                ):
                    continue
                raise SealViolationError(
                    f"Mode A checkpoint seal violation: {mkt} {d_iso} {cp_name}"
                )

            cnt_p = float(pref_cnt[eff_slot])
            # In standalone (non-calendar) mode, NEVER emit a morning checkpoint when zero bars
            # have arrived by that checkpoint (prevents afternoon print creating morning row!)
            if (not use_calendar_mode) and cnt_p <= 0.0:
                continue

            last_obs_sl = int(pref_last_obs[eff_slot])
            is_stale_cp = bool(last_obs_sl < eff_slot)
            v_p = float(pref_vol[eff_slot])
            dv_p = float(pref_dvol[eff_slot])
            rv_p = float(pref_rv[eff_slot])
            sdv_p = float(pref_sdv[eff_slot])
            tod_p = float(pref_tod_vol[eff_slot])
            cp_rows.append(
                {
                    "market": mkt,
                    "market_id": np.int8(mkt_id),
                    "session_date": d_iso,
                    "session_epoch_day": np.int32(d_int),
                    "checkpoint_name": cp_name,
                    "checkpoint_slot": np.int16(eff_slot),
                    "checkpoint_avail_ts_ns": np.int64(cp_ts_ns),
                    "is_half_day": is_half,
                    "last_obs_slot": np.int16(last_obs_sl),
                    "is_stale_checkpoint": is_stale_cp,
                    "prefix_bar_obs": np.int64(int(round(cnt_p))),
                    "prefix_volume": v_p,
                    "prefix_dollar_vol": dv_p,
                    "prefix_vol_ratio_lagged_20d": (v_p / tod_p) if tod_p > 1e-12 else 1.0,
                    "prefix_mean_rv_1m": (rv_p / cnt_p) if cnt_p > 0.0 else 0.0,
                    "prefix_ofi_1m": (min(max(sdv_p / dv_p, -1.0), 1.0) if dv_p > 1e-12 else 0.0),
                }
            )

    # 2. Vectorized Stable Daily As-Of Lagged TOD Profile Table (Pass 4C P0-2 & P0-3!)
    # Round-to-nearest-even to 13 IEEE FP32 mantissa bits (drop 10 noise bits -> max rel err <=
    # 6.1e-5, exact for integers <= 16,384, bit-identical on append, ~2x better zstd+BSS ratio!)
    def _rne_fp32(arr: np.ndarray, drop_bits: int = 10) -> np.ndarray:
        u = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        mask = np.uint32(0xFFFFFFFF ^ ((1 << drop_bits) - 1))
        half = np.uint32(1 << (drop_bits - 1))
        fin = (u & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
        lsb = (u >> np.uint32(drop_bits)) & np.uint32(1)
        return np.where(fin, (u + (half - np.uint32(1)) + lsb) & mask, u).view(np.float32)

    if use_calendar_mode:
        prev_close_per_ti = np.empty(t_len, dtype=np.int64)
        if t_len > 0:
            prev_close_per_ti[0] = 0
        for ti in range(1, t_len):
            if mkt == "CRYPTO":
                j_ref = crypto_avail_prev_idx[ti]
                if j_ref is None:
                    prev_close_per_ti[ti] = 0
                elif days[j_ref] == days[ti] - 1:
                    prev_close_per_ti[ti] = (
                        days[j_ref] * _NS_PER_DAY + (CRYPTO_REGULAR_SLOTS - 1) * _NS_PER_MIN
                    )
                else:
                    prev_close_per_ti[ti] = session_close_ts_ns(mkt, days[j_ref])
            else:
                prev_close_per_ti[ti] = session_close_ts_ns(mkt, days[ti - 1])
        valid_mask = np.isfinite(tod_vol) & (tod_vol > 0.0)
        if t_len > 0:
            valid_mask[0, :] = False
            # Pass 5C P1-4: Enforce capture_watermark_ts_ns / tape_end_ts_ns on calendar tod_df!
            if eff_cutoff_ns is not None:
                valid_mask &= (prev_close_per_ti <= eff_cutoff_ns)[:, np.newaxis]
        ti_idx, sl_idx = np.nonzero(valid_mask)
        if ti_idx.shape[0] == 0:
            return pd.DataFrame(cp_rows), pd.DataFrame()
        avail_vec = prev_close_per_ti[ti_idx]
        if enforce_mode_a_seal and bool(np.any(avail_vec >= SEAL_CUTOFF_TS_NS)):
            raise SealViolationError(
                f"Mode A TOD seal violation on {mkt}: max_avail={int(avail_vec.max())}"
            )
        day_tot_vol = np.sum(np.where(valid_mask, tod_vol, 0.0), axis=1, dtype=np.float64)
        date_strs = [epoch_day_to_iso(d) for d in days]
        v_vals = tod_vol[ti_idx, sl_idx]
        pa_raw = tod_per_asset[ti_idx, sl_idx]
        pa_vals = np.where(np.isfinite(pa_raw) & (pa_raw > 0.0), pa_raw, v_vals)
        r_raw = tod_rv[ti_idx, sl_idx]
        r_vals = np.where(np.isfinite(r_raw) & (r_raw >= 0.0), r_raw, 0.0)
        sh_vals = v_vals / np.maximum(day_tot_vol[ti_idx], 1e-12)
        eff_days = days_arr[ti_idx].astype(np.int32)
        eff_date_list = [date_strs[int(i)] for i in ti_idx]
    else:
        # Pass 4C P0-3: Non-calendar mode emits EVERY post-close as-of TOD row at
        # effective_from_epoch_day = next_open_day(mkt, days[ti]) purely as a function of
        # days[0..ti]! Zero gap-day retroactive deletion; 100% bit-identical on append!
        post_vol = build_lagged_tod_minute_profile(
            np.vstack([vol_mat, np.zeros((1, n_slots), dtype=np.float64)]),
            window=tod_window_sessions,
            min_obs=min_obs,
            require_positive=True,
        )[1:]
        post_pa = build_lagged_tod_minute_profile(
            np.vstack([per_asset_vol_mat, np.full((1, n_slots), np.nan)]),
            window=tod_window_sessions,
            min_obs=min_obs,
            require_positive=True,
        )[1:]
        post_rv = build_lagged_tod_minute_profile(
            np.vstack([per_bar_rv_mat, np.full((1, n_slots), np.nan)]),
            window=tod_window_sessions,
            min_obs=min_obs,
            require_positive=False,
        )[1:]

        # Precompute next_open_day(mkt, days[ti]) in O(T log C)
        open_span = np.array(get_exchange_open_days(mkt, days[0], days[-1] + 35), dtype=np.int64)
        next_pos = np.searchsorted(open_span, days_arr, side="right")
        next_open_days = np.where(
            next_pos < open_span.shape[0],
            open_span[np.minimum(next_pos, max(0, open_span.shape[0] - 1))],
            -1,
        )

        row_eligible = np.ones(t_len, dtype=np.bool_)
        avail_per_ti = np.zeros(t_len, dtype=np.int64)
        last_sl = CRYPTO_REGULAR_SLOTS - 1
        for ti in range(t_len):
            eff_d_i = int(next_open_days[ti])
            if eff_d_i < 0 or (enforce_mode_a_seal and eff_d_i >= SEAL_EPOCH_DAY):
                row_eligible[ti] = False
                continue
            if mkt == "CRYPTO":
                # Midnight-only day (zero pre-midnight bars) has ZERO bars observable < open(d+1)
                # -> NEVER emit a row for it (prevents midnight-only d-1 leaking into <= d_target!)
                if not bool(crypto_has_pre_mid[ti]):
                    row_eligible[ti] = False
                    continue
                d_cur_i = days[ti]
                # Slots 0..1438: all j <= ti (d_cur_i has pre-mid bars -> done by 23:59Z)
                # Exclude any earlier consecutive-to-eff_d midnight-only day (done above).
                # Slot 1439: strictly days[j] < eff_d_i - 1 (j < ti when eff_d_i==d_cur_i+1).
                elig_last_i = [j for j in range(ti + 1) if days[j] < eff_d_i - 1]
                win_last_i = elig_last_i[-tod_window_sessions:]
                post_vol[ti, last_sl] = _agg_window_rows(
                    vol_mat, win_last_i, require_positive=True, col_slice=last_sl
                )
                post_pa[ti, last_sl] = _agg_window_rows(
                    per_asset_vol_mat, win_last_i, require_positive=True, col_slice=last_sl
                )
                post_rv[ti, last_sl] = _agg_window_rows(
                    per_bar_rv_mat, win_last_i, require_positive=False, col_slice=last_sl
                )
                av_i = (
                    d_cur_i * _NS_PER_DAY + last_sl * _NS_PER_MIN
                    if d_cur_i == eff_d_i - 1
                    else session_close_ts_ns(mkt, d_cur_i)
                )
            else:
                av_i = session_close_ts_ns(mkt, days[ti])

            if av_i <= 0 or (enforce_mode_a_seal and av_i >= SEAL_CUTOFF_TS_NS):
                row_eligible[ti] = False
                continue
            if eff_cutoff_ns is not None and av_i > eff_cutoff_ns:
                row_eligible[ti] = False
                continue
            avail_per_ti[ti] = av_i

        valid_mask = np.isfinite(post_vol) & (post_vol > 0.0) & row_eligible[:, np.newaxis]
        ti_idx, sl_idx = np.nonzero(valid_mask)
        if ti_idx.shape[0] == 0:
            return pd.DataFrame(cp_rows), pd.DataFrame()
        avail_vec = avail_per_ti[ti_idx]
        day_tot_vol = np.sum(np.where(valid_mask, post_vol, 0.0), axis=1, dtype=np.float64)
        eff_date_map = [
            epoch_day_to_iso(int(d_e)) if int(d_e) >= 0 else "" for d_e in next_open_days
        ]
        v_vals = post_vol[ti_idx, sl_idx]
        pa_raw = post_pa[ti_idx, sl_idx]
        pa_vals = np.where(np.isfinite(pa_raw) & (pa_raw > 0.0), pa_raw, v_vals)
        r_raw = post_rv[ti_idx, sl_idx]
        r_vals = np.where(np.isfinite(r_raw) & (r_raw >= 0.0), r_raw, 0.0)
        sh_vals = v_vals / np.maximum(day_tot_vol[ti_idx], 1e-12)
        eff_days = next_open_days[ti_idx].astype(np.int32)
        eff_date_list = [eff_date_map[int(i)] for i in ti_idx]

    # Row-major (effective_from_epoch_day, rth_slot) gives RLE compression on day/ts & fast lookups
    n_tot_rows = int(eff_days.shape[0])
    tod_df = pd.DataFrame(
        {
            "market": pd.Categorical([mkt] * n_tot_rows),
            "market_id": np.full(n_tot_rows, mkt_id, dtype=np.int8),
            "effective_from_date": eff_date_list,
            "effective_from_epoch_day": eff_days,
            "profile_avail_ts_ns": avail_vec.astype(np.int64),
            "rth_slot": sl_idx.astype(np.int16),
            "lagged_20d_mean_vol": _rne_fp32(v_vals),
            "lagged_20d_per_asset_vol": _rne_fp32(pa_vals),
            "lagged_20d_vol_share": _rne_fp32(sh_vals),
            "lagged_20d_mean_rv_bar": _rne_fp32(r_vals),
        }
    )
    tod_df["market"] = tod_df["market"].astype(str)
    return pd.DataFrame(cp_rows), tod_df


# ---------------------------------------------------------------------------
# 10. Pre-Training Ready Streaming Bridge (V15Intraday1mPretrainFeeder, F1-F5)
# ---------------------------------------------------------------------------


def _build_canonical_presence_and_reason_np(
    *,
    decision_ts_ns: np.ndarray,
    market_id: np.ndarray,
    instrument_type: np.ndarray,
    intraday_era_tag: np.ndarray,
    intraday_absent_reason: np.ndarray,
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical 8-stream ``(presence_flags, absent_reason)`` for ``DatasetEraAdapter``."""
    shape = decision_ts_ns.shape
    m = _CANONICAL_N_STREAMS
    pres = np.full((*shape, m), int(EraTag.FRESH), dtype=np.int8)
    rsn = np.full((*shape, m), int(LabelAbsentReason.OK), dtype=np.int16)

    is_us = market_id == int(MarketId.US)
    is_cn = market_id == int(MarketId.CN)
    is_crypto = market_id == int(MarketId.CRYPTO)
    is_kf = instrument_type == int(InstrumentType.CRSP_PORTFOLIO_1926)

    # Stream 1: century_regime is US-only
    non_us = ~is_us
    pres[..., 1] = np.where(non_us, int(EraTag.ERA_ABSENT), pres[..., 1])
    rsn[..., 1] = np.where(non_us, int(LabelAbsentReason.ERA_ABSENT), rsn[..., 1])

    # Stream 2: intraday_1m — enforce structural era bounds + exact row tag (including STALE_PIT!)
    struct_absent = (
        (is_us & (decision_ts_ns < _INTRADAY_1992_START_TS_NS))
        | is_kf
        | (is_cn & (decision_ts_ns < _CN_INTRADAY_2006_START_TS_NS))
        | (is_crypto & (decision_ts_ns < _CRYPTO_2017_START_TS_NS))
    )
    pres[..., _INTRADAY_STREAM_IDX] = np.where(
        struct_absent, int(EraTag.ERA_ABSENT), intraday_era_tag
    )
    rsn[..., _INTRADAY_STREAM_IDX] = np.where(
        struct_absent, int(LabelAbsentReason.ERA_ABSENT), intraday_absent_reason
    )

    # Streams 4, 5, 6: fundamentals_pit, news_events, options_vol — strictly ERA_ABSENT pre-2000!
    pre2000_or_kf = (decision_ts_ns < _MODERN_2000_START_TS_NS) | is_kf
    for s_idx in (4, 5, 6):
        s_abs = pre2000_or_kf | (is_crypto & (s_idx in (4, 6)))
        pres[..., s_idx] = np.where(s_abs, int(EraTag.ERA_ABSENT), pres[..., s_idx])
        rsn[..., s_idx] = np.where(s_abs, int(LabelAbsentReason.ERA_ABSENT), rsn[..., s_idx])

    # Stream 7: crypto_derivs — CRYPTO >= 2017 only
    crypto_abs = (~is_crypto) | (decision_ts_ns < _CRYPTO_2017_START_TS_NS)
    pres[..., 7] = np.where(crypto_abs, int(EraTag.ERA_ABSENT), pres[..., 7])
    rsn[..., 7] = np.where(crypto_abs, int(LabelAbsentReason.ERA_ABSENT), rsn[..., 7])

    # Padding slots carry ERA_ABSENT across every stream
    pad = ~valid_mask
    if bool(np.any(pad)):
        pres[pad, :] = int(EraTag.ERA_ABSENT)
        rsn[pad, :] = int(LabelAbsentReason.ERA_ABSENT)

    return pres, rsn


@dataclass(frozen=True)
class Intraday1mPretrainBatch:
    """Compact columnar typed batch ready for ``DatasetEraAdapter.ingest`` and ``F1``–``F5``."""

    family_id: str
    dataset_era: DatasetEra
    data_mode: DataMode
    market: str
    features: np.ndarray  # float32/float64 [T, N, F], 100% finite AFTER cast to dtype!
    feature_names: tuple[str, ...]
    presence_flags: np.ndarray  # int8 [T, N, 8], stream 2 = intraday_1m (-1/0/+1)
    absent_reason: np.ndarray  # int16 [T, N, 8]
    asset_uid: np.ndarray  # int64 [T, N] (-1 for padding)
    market_id: np.ndarray  # int64 [T, N]
    instrument_type: np.ndarray  # int64 [T, N]
    fm8_partition_id: np.ndarray  # int64 [T, N] (-1 for padding)
    decision_ts_ns: np.ndarray  # int64 [T, N]
    public_avail_ts_ns: np.ndarray  # int64 [T, N]
    session_dates: tuple[str, ...]
    listing_epoch_id: np.ndarray | None = None  # int64 [T, N] (-1 for padding, P0-7!)
    metadata: dict[str, Any] = field(default_factory=dict)


class V15Intraday1mPretrainFeeder:
    """Compact columnar PyArrow/NumPy streaming feeder for ``DatasetEraAdapter`` & ``F1``–``F5``.

    Supports:
    - ``dataset_era = "dataset_1926"``: US 1926–2023 (honest ``[ERA_ABSENT]=-1`` for 1926–1991 +
      rescued real 1m for 1992–2023, legal ``INDEX_ETF_HEDGE`` market aggregate).
    - ``dataset_era = "dataset_2000"``: Modern US / CN / CRYPTO 2000–2023 (including honest CN
      ``2000–2005`` ``[ERA_ABSENT]=-1``!) with strict FM-8 ``(market_id, instrument_type)``
      isolation and legal ``CRYPTO_SPOT``/``CRYPTO_PERP`` identities.
    - ``data_mode = "MODE_A_PRE2024"`` (strictly sealed ``< 2024-01-01T00:00:00Z``) OR
      ``data_mode = "MODE_B_LIVE_T0"`` (isolated ``2024 -> HOY`` from ``modeB_live_t0/``).
    - Both materialized rescued session tables (``iter_market_session_batches``,
      ``iter_per_asset_session_batches`` yielding canonical 3D ``(T, N, F)`` panels with unique
      invariant columns!) AND on-the-fly minute-by-minute streaming from raw read-only 1m parquets
      (``stream_raw_1m_session_causal``) using same-asset lagged TOD profiles!
    """

    SUPPORTED_FAMILIES: frozenset[str] = frozenset({"F1", "F2", "F3", "F4", "F5"})

    def __init__(
        self,
        rescued_root: Path = DEFAULT_RESCUE_OUT_ROOT,
        *,
        dataset_era: DatasetEra | str = "dataset_2000",
        data_mode: DataMode | str = DataMode.MODE_A_PRE2024,
        family_id: str = "F1",
        market: str = "US",
        dtype: np.dtype[Any] | type = np.float64,
        allow_eval_2021_2023: bool = False,
        forbid_reserve: bool = True,
        max_allowed_day: int | None = None,
    ) -> None:
        self.rescued_root = Path(rescued_root)
        self.dataset_era = _normalize_dataset_era(dataset_era)
        self._era_str = str(
            self.dataset_era.value if hasattr(self.dataset_era, "value") else self.dataset_era
        )
        self.data_mode = _normalize_data_mode(data_mode)
        fid = str(family_id).strip().upper()
        if fid not in self.SUPPORTED_FAMILIES:
            raise ValueError(
                f"Unsupported family_id={family_id!r}; expected {sorted(self.SUPPORTED_FAMILIES)}"
            )
        self.family_id = fid
        self.market = market_from_str(market)
        if self._era_str == "dataset_1926" and self.market != "US":
            raise ValueError(f"dataset_1926 supports only US market, got {self.market!r}")
        dt_norm = np.dtype(dtype)
        if dt_norm not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"Strict IEEE FP32/FP64 policy (U01): got dtype={dt_norm}")
        if not isinstance(allow_eval_2021_2023, bool):
            raise TypeError(
                f"allow_eval_2021_2023 must be bool; got {type(allow_eval_2021_2023).__name__}"
            )
        if not isinstance(forbid_reserve, bool):
            raise TypeError(f"forbid_reserve must be bool; got {type(forbid_reserve).__name__}")
        if max_allowed_day is not None and (
            isinstance(max_allowed_day, bool) or not isinstance(max_allowed_day, (int, np.integer))
        ):
            raise TypeError(
                f"max_allowed_day must be int | None; got {type(max_allowed_day).__name__}"
            )

        self.allow_eval_2021_2023: bool = allow_eval_2021_2023
        self.forbid_reserve: bool = forbid_reserve
        if self.data_mode == DataMode.MODE_A_PRE2024:
            eff_cap = (SEAL_EPOCH_DAY - 1) if self.allow_eval_2021_2023 else DEV_END_EPOCH_DAY
            if max_allowed_day is not None:
                req_max = int(max_allowed_day)
                if req_max >= SEAL_EPOCH_DAY:
                    raise SealViolationError(
                        f"MODE_A_PRE2024 max_allowed_day={req_max} >= "
                        f"SEAL_EPOCH_DAY ({SEAL_EPOCH_DAY})"
                    )
                if not self.allow_eval_2021_2023 and req_max > DEV_END_EPOCH_DAY:
                    raise SealViolationError(
                        f"EVAL_2021_2023_FORBIDDEN: max_allowed_day={req_max} > "
                        f"DEV_END_EPOCH_DAY ({DEV_END_EPOCH_DAY}) with allow_eval_2021_2023=False"
                    )
                eff_cap = min(eff_cap, req_max)
            self.max_allowed_day: int | None = eff_cap
        else:
            self.max_allowed_day = None if max_allowed_day is None else int(max_allowed_day)

        self.dtype = dt_norm
        self.mode_dir = (
            self.rescued_root / "modeA_pre2024"
            if self.data_mode == DataMode.MODE_A_PRE2024
            else self.rescued_root / "modeB_live_t0"
        )
        self._tod_cache: dict[tuple[str, str], dict[str, tuple[int, np.ndarray]]] = {}

    def _assert_mode_a_day_allowed(self, session_epoch_day: int, label: str) -> None:
        """Fail closed on Mode-B, EVAL (>18627 by default), or Reserve (13149..14609) days."""
        if self.data_mode != DataMode.MODE_A_PRE2024:
            return
        ep = int(session_epoch_day)
        if ep >= SEAL_EPOCH_DAY:
            raise SealViolationError(
                f"MODE_A_PRE2024 seal violation in {label}: "
                f"session_epoch_day={ep} >= {SEAL_EPOCH_DAY}"
            )
        if self.max_allowed_day is not None and ep > self.max_allowed_day:
            raise SealViolationError(
                f"DISCOVERY_EVAL_SEAL_VIOLATION in {label}: "
                f"session_epoch_day={ep} ({epoch_day_to_iso(ep)}) > "
                f"max_allowed_day={self.max_allowed_day} "
                f"(allow_eval_2021_2023={self.allow_eval_2021_2023})"
            )
        if self.forbid_reserve and RESERVE_START_EPOCH_DAY <= ep <= RESERVE_END_EPOCH_DAY:
            raise SealViolationError(
                f"RESERVE_2006_2009_SEAL_VIOLATION in {label}: "
                f"session_epoch_day={ep} ({epoch_day_to_iso(ep)}) in sealed Reserve "
                f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
            )

    def _filter_mode_a_session_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enforce Discovery max_allowed_day (<=18627) & Reserve exclusion on Mode-A frames."""
        if self.data_mode != DataMode.MODE_A_PRE2024 or df.empty:
            return df
        ep = df["session_epoch_day"].to_numpy(dtype=np.int64)
        keep = np.ones(ep.shape[0], dtype=np.bool_)
        if self.max_allowed_day is not None:
            keep &= ep <= self.max_allowed_day
        if self.forbid_reserve:
            keep &= ~((ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY))
        if bool(np.all(keep)):
            return df
        return df.loc[keep].reset_index(drop=True)

    def _check_seal(self, ts_arr: np.ndarray, label: str) -> None:
        if ts_arr.size > 0 and bool(np.any(ts_arr < EARLIEST_VALID_TS_NS)):
            raise ValueError(
                f"Timestamp precedes 1926-01-01Z in {label}: "
                f"min={int(ts_arr.min())} < {EARLIEST_VALID_TS_NS}"
            )
        if self.data_mode == DataMode.MODE_A_PRE2024 and ts_arr.size > 0:
            if bool(np.any(ts_arr >= SEAL_CUTOFF_TS_NS)):
                raise SealViolationError(
                    f"MODE_A_PRE2024 seal violation in {label}: "
                    f"max={int(ts_arr.max())} >= {SEAL_CUTOFF_TS_NS}"
                )
        elif self.data_mode == DataMode.MODE_B_LIVE_T0 and ts_arr.size > 0:
            if bool(np.any(ts_arr < SEAL_CUTOFF_TS_NS)):
                raise SealViolationError(
                    f"MODE_B_LIVE_T0 isolation violation in {label}: "
                    f"min={int(ts_arr.min())} < {SEAL_CUTOFF_TS_NS}"
                )

    def _resolve_tod_parquet(self) -> Path | None:
        for name in (
            "causal_tod_20d_profiles_fp32.parquet",
            "causal_tod_20d_profiles_fp64.parquet",
        ):
            cand = self.mode_dir / name
            if cand.is_file():
                return cand
        return None

    def load_lagged_tod_profile(
        self,
        session_date: str,
        *,
        scope: str = "per_asset",
    ) -> np.ndarray | None:
        """Load the latest strictly causal daily as-of lagged 20-session TOD profile.

        Enforces BOTH ``effective_from_date <= session_date`` AND
        ``profile_avail_ts_ns < session_open_ts_ns(market, session_epoch_day)`` (P1-8 read gate!).
        ``scope`` selects ``"per_asset"`` (``lagged_20d_per_asset_vol``, aligned to single-asset
        volume) or ``"market_total"`` (``lagged_20d_mean_vol``, aligned to market checkpoints).
        """
        if scope not in ("per_asset", "market_total"):
            raise ValueError(
                f"Unsupported TOD scope {scope!r}; expected 'per_asset'|'market_total'"
            )
        s_day = iso_to_epoch_day(session_date)
        self._assert_mode_a_day_allowed(s_day, "load_lagged_tod_profile")
        tod_path = self._resolve_tod_parquet()
        if tod_path is None:
            return None
        sess_open_ns = session_open_ts_ns(self.market, s_day)
        cache_key = (self.market, scope)
        if cache_key not in self._tod_cache:
            pf = pq.ParquetFile(tod_path)
            cols = set(pf.schema_arrow.names)
            # Fail closed if required clock/date columns are missing (P1-8: NEVER fabricate!)
            req_tod_cols = ("market", "effective_from_date", "profile_avail_ts_ns", "rth_slot")
            miss_tod = [c for c in req_tod_cols if c not in cols]
            if miss_tod:
                raise KeyError(f"Missing required TOD clock columns in {tod_path.name}: {miss_tod}")
            val_col = (
                "lagged_20d_per_asset_vol"
                if (scope == "per_asset" and "lagged_20d_per_asset_vol" in cols)
                else "lagged_20d_mean_vol"
            )
            if val_col not in cols:
                raise KeyError(f"Missing TOD value column {val_col!r} in {tod_path.name}")
            read_c = [
                "market",
                "effective_from_date",
                "profile_avail_ts_ns",
                "rth_slot",
                val_col,
            ]
            tbl = pq.read_table(tod_path, columns=read_c, filters=[("market", "==", self.market)])
            n_slots = (
                US_REGULAR_SLOTS
                if self.market == "US"
                else (CN_REGULAR_SLOTS if self.market == "CN" else CRYPTO_REGULAR_SLOTS)
            )
            by_date: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            if tbl.num_rows > 0:
                df = tbl.to_pandas()
                if df["profile_avail_ts_ns"].isna().any():
                    raise ValueError(f"Null profile_avail_ts_ns found in {tod_path.name}")
                for eff_d, grp in df.groupby("effective_from_date", sort=False):
                    by_date[str(eff_d)] = (
                        grp["profile_avail_ts_ns"].to_numpy(dtype=np.int64),
                        grp["rth_slot"].to_numpy(dtype=np.int32),
                        grp[val_col].to_numpy(dtype=np.float64),
                    )
            self._tod_cache[cache_key] = by_date

        by_date = self._tod_cache[cache_key]
        n_slots = (
            US_REGULAR_SLOTS
            if self.market == "US"
            else (CN_REGULAR_SLOTS if self.market == "CN" else CRYPTO_REGULAR_SLOTS)
        )
        # Pass 3C P1-7: Enforce strict per-slot clock bounds (NEVER date max, so a mixed-clock
        # Mode B profile can NEVER admit a pre-seal sibling slot!).
        res_start_ns = RESERVE_START_EPOCH_DAY * _NS_PER_DAY
        res_end_excl_ns = (RESERVE_END_EPOCH_DAY + 1) * _NS_PER_DAY
        max_avail_excl_ns = (
            (self.max_allowed_day + 1) * _NS_PER_DAY
            if (self.data_mode == DataMode.MODE_A_PRE2024 and self.max_allowed_day is not None)
            else SEAL_CUTOFF_TS_NS
        )
        cand_dates = sorted((d for d in by_date if d <= session_date), reverse=True)
        for d in cand_dates:
            if self.data_mode == DataMode.MODE_A_PRE2024:
                d_day = iso_to_epoch_day(d)
                if self.max_allowed_day is not None and d_day > self.max_allowed_day:
                    continue
                if (
                    self.forbid_reserve
                    and RESERVE_START_EPOCH_DAY <= d_day <= RESERVE_END_EPOCH_DAY
                ):
                    continue
            av_arr, sl_arr, v_arr = by_date[d]
            ok_slot = (av_arr < sess_open_ns) & (sl_arr >= 0) & (sl_arr < n_slots)
            if self.data_mode == DataMode.MODE_A_PRE2024:
                ok_slot &= (av_arr < SEAL_CUTOFF_TS_NS) & (av_arr < max_avail_excl_ns)
                if self.forbid_reserve:
                    ok_slot &= ~((av_arr >= res_start_ns) & (av_arr < res_end_excl_ns))
            elif self.data_mode == DataMode.MODE_B_LIVE_T0:
                ok_slot &= av_arr >= SEAL_CUTOFF_TS_NS
            if bool(np.any(ok_slot)):
                vec = np.full(n_slots, np.nan, dtype=np.float64)
                vec[sl_arr[ok_slot]] = v_arr[ok_slot]
                return vec
        return None

    def iter_market_session_batches(
        self,
        *,
        batch_sessions: int = 256,
        include_era_absent: bool = True,
    ) -> Iterator[Intraday1mPretrainBatch]:
        """Yield columnar FP64/FP32 market-session batches compatible with DatasetEraAdapter."""
        pq_path = self.mode_dir / "market_session_1m_rescued_fp64.parquet"
        if not pq_path.is_file():
            raise FileNotFoundError(f"Rescued market-session parquet not found: {pq_path}")

        df = pq.read_table(pq_path).to_pandas()
        df = (
            df.loc[df["market"] == self.market]
            .sort_values("session_epoch_day")
            .reset_index(drop=True)
        )
        if self._era_str == "dataset_2000" and self.data_mode == DataMode.MODE_A_PRE2024:
            df = df.loc[df["session_date"] >= "2000-01-01"].reset_index(drop=True)
        df = self._filter_mode_a_session_df(df)
        if not include_era_absent:
            df = df.loc[df["intraday_1m_avail"] == 1].reset_index(drop=True)
        if df.empty:
            return

        # Require ALL 32 session features fail-closed (P1-11: never silently narrow!)
        req_feat_cols = tuple(f"mean_{c}" for c in PER_ASSET_SESSION_FEATURE_COLS)
        missing = [c for c in req_feat_cols if c not in df.columns]
        if missing:
            raise KeyError(
                f"Missing {len(missing)} required market-session columns in {pq_path.name}: "
                f"{missing[:8]}"
            )

        mkt_id_val = int(market_to_id(self.market))
        # Legal (market_id, instrument_type) matching LEGAL_MARKET_INSTRUMENT_PAIRS (P0-7)!
        inst_enum = (
            InstrumentType.CRYPTO_SPOT
            if self.market == "CRYPTO"
            else InstrumentType.INDEX_ETF_HEDGE
        )
        inst_val = int(inst_enum)
        exch_code = "BINANCE" if self.market == "CRYPTO" else f"{self.market}_MKT_AGG"
        mkt_desc = build_canonical_asset_descriptor(
            market_id=mkt_id_val,
            instrument_type=inst_val,
            canonical_symbol=f"V15_INTRADAY_1M_MKT_{self.market}",
            exchange_code=exch_code,
            listing_date_iso=UNKNOWN_LISTING_DATE_TOKEN,
            listing_epoch_id=1,
        )
        mkt_uid = mkt_desc.asset_uid

        for start in range(0, len(df), max(1, int(batch_sessions))):
            sub = df.iloc[start : start + batch_sessions]
            t_len = len(sub)
            x_raw = sub[list(req_feat_cols)].to_numpy(dtype=np.float64)
            with np.errstate(over="ignore"):
                x = np.array(x_raw, dtype=self.dtype, copy=True, order="C")
            # Validate finiteness AFTER casting to target dtype (catches FP32 overflow! P1-11)
            if not bool(np.all(np.isfinite(x))):
                n_bad = int(np.sum(~np.isfinite(x)))
                raise ValueError(
                    f"NON-FINITE FEATURE VIOLATION after cast to {self.dtype}: "
                    f"{n_bad} non-finite values in {pq_path.name}"
                )
            x_3d = x[:, np.newaxis, :]  # (T, N=1, F=32)

            avail_ns = np.array(sub["avail_ts_ns"].to_numpy(dtype=np.int64), copy=True)
            self._check_seal(avail_ns, "market_session_avail_ts_ns")
            dec_ns = avail_ns[:, np.newaxis]
            pub_ns = avail_ns[:, np.newaxis].copy()

            era_tags = sub["era_tag"].to_numpy(dtype=np.int8)[:, np.newaxis]
            abs_rsn = sub["absent_reason"].to_numpy(dtype=np.int16)[:, np.newaxis]
            uid_arr = np.full((t_len, 1), mkt_uid, dtype=np.int64)
            mkt_arr = np.full((t_len, 1), mkt_id_val, dtype=np.int64)
            inst_arr = np.full((t_len, 1), inst_val, dtype=np.int64)
            fm8_arr = mkt_arr * 16 + inst_arr
            valid_mask = np.ones((t_len, 1), dtype=np.bool_)

            pres, rsn = _build_canonical_presence_and_reason_np(
                decision_ts_ns=dec_ns,
                market_id=mkt_arr,
                instrument_type=inst_arr,
                intraday_era_tag=era_tags,
                intraday_absent_reason=abs_rsn,
                valid_mask=valid_mask,
            )

            yield Intraday1mPretrainBatch(
                family_id=self.family_id,
                dataset_era=self.dataset_era,
                data_mode=self.data_mode,
                market=self.market,
                features=x_3d,
                feature_names=req_feat_cols,
                presence_flags=pres,
                absent_reason=rsn,
                asset_uid=uid_arr,
                market_id=mkt_arr,
                instrument_type=inst_arr,
                fm8_partition_id=fm8_arr,
                decision_ts_ns=dec_ns,
                public_avail_ts_ns=pub_ns,
                session_dates=tuple(sub["session_date"].astype(str).tolist()),
                listing_epoch_id=np.full(
                    (t_len, 1), int(mkt_desc.listing_epoch_id), dtype=np.int64
                ),
                metadata={
                    "source": str(pq_path),
                    "granularity": "market_session",
                    "era_absent_rows": int((era_tags[:, 0] == ERA_ABSENT).sum()),
                    "fresh_1m_rows": int((era_tags[:, 0] == int(EraTag.FRESH)).sum()),
                    "partial_rows": int((era_tags[:, 0] == int(EraTag.STALE_PIT)).sum()),
                },
            )

    def iter_per_asset_session_batches(
        self,
        *,
        batch_sessions: int = 32,
        batch_rows: int | None = None,
    ) -> Iterator[Intraday1mPretrainBatch]:
        """Stream compact per-asset rescued parquet batches as canonical 3D ``(T, N, F)`` panels.

        Preserves distinct time (``T``) and unique invariant asset (``N``) axes so every column
        ``n`` carries ONE constant ``asset_uid`` across ``T`` (padded with ``PADDING_ASSET_UID=-1``
        on non-trading slots), passing ``DatasetEraAdapter(enforce_invariant_columns=True).ingest``!
        """
        _ = batch_rows  # kept for signature backwards compatibility
        asset_dir = self.mode_dir / "per_asset_session_rescued"
        if not asset_dir.is_dir():
            if (
                self.rescued_root.name == "intraday_1m_rescued"
                and len(self.rescued_root.parents) >= 2
                and self.rescued_root.parent.name == "v15_clean_data_layer"
            ):
                sealed_extra_dir = (
                    self.rescued_root.parents[1]
                    / "intraday_1m_extra"
                    / self.mode_dir.name
                    / "per_asset_session_rescued"
                )
                if sealed_extra_dir.is_dir():
                    asset_dir = sealed_extra_dir
        if not asset_dir.is_dir():
            return

        mkt_prefix = self.market.lower() + "_"
        files = sorted(p for p in asset_dir.glob("*.parquet") if p.name.startswith(mkt_prefix))
        if self._era_str == "dataset_2000" and self.data_mode == DataMode.MODE_A_PRE2024:
            files = [p for p in files if "1992_1999" not in p.name]

        mkt_id_val = int(market_to_id(self.market))
        default_inst_val = int(market_default_instrument(self.market))
        step_t = max(1, int(batch_sessions))

        for fp in files:
            pf = pq.ParquetFile(fp)
            avail_cols = set(pf.schema_arrow.names)
            missing = [c for c in PER_ASSET_SESSION_FEATURE_COLS if c not in avail_cols]
            if missing:
                raise KeyError(
                    f"Missing {len(missing)} required per-asset feature columns in {fp.name}: "
                    f"{missing[:8]}"
                )
            if "listing_epoch_id" not in avail_cols:
                raise KeyError(
                    f"Missing required listing_epoch_id column in per-asset shard {fp.name}; "
                    "refusing silent default epoch=1 (Pass 3C P1-3)"
                )
            read_cols = [
                "asset_uid",
                "listing_epoch_id",
                "session_epoch_day",
                "avail_ts_ns",
                *PER_ASSET_SESSION_FEATURE_COLS,
            ]
            for opt_c in ("instrument_type", "is_partial_session"):
                if opt_c in avail_cols:
                    read_cols.append(opt_c)

            df = pq.read_table(fp, columns=read_cols).to_pandas()
            if df.empty:
                continue
            df = df.sort_values(["session_epoch_day", "asset_uid"]).reset_index(drop=True)
            if self._era_str == "dataset_2000" and self.data_mode == DataMode.MODE_A_PRE2024:
                day_2000 = iso_to_epoch_day("2000-01-01")
                df = df.loc[df["session_epoch_day"] >= day_2000].reset_index(drop=True)
            df = self._filter_mode_a_session_df(df)
            if df.empty:
                continue

            uniq_days = np.sort(df["session_epoch_day"].unique().astype(np.int32))
            for d_start in range(0, uniq_days.shape[0], step_t):
                win_days = uniq_days[d_start : d_start + step_t]
                sub = df.loc[df["session_epoch_day"].isin(win_days)]
                if sub.empty:
                    continue

                avail_all = sub["avail_ts_ns"].to_numpy(dtype=np.int64)
                self._check_seal(avail_all, f"per_asset:{fp.name}")
                uids_sub = sub["asset_uid"].to_numpy(dtype=np.int64)
                if bool(np.any(uids_sub == PADDING_ASSET_UID)):
                    raise ValueError(f"Invalid PADDING_ASSET_UID (-1) found in {fp.name}")

                x_raw = sub[list(PER_ASSET_SESSION_FEATURE_COLS)].to_numpy(dtype=np.float64)
                with np.errstate(over="ignore"):
                    x_cast = np.array(x_raw, dtype=self.dtype, copy=True, order="C")
                if not bool(np.all(np.isfinite(x_cast))):
                    n_bad = int(np.sum(~np.isfinite(x_cast)))
                    raise ValueError(
                        f"NON-FINITE FEATURE VIOLATION after cast to {self.dtype}: "
                        f"{n_bad} non-finite values in {fp.name}"
                    )

                # Pack cleanly into 3D (T, N, F) with unique invariant columns (P0-7!)
                t_len = int(win_days.shape[0])
                uniq_uids = np.sort(np.unique(uids_sub))
                n_assets = int(uniq_uids.shape[0])
                n_feat = len(PER_ASSET_SESSION_FEATURE_COLS)

                day_pos = np.searchsorted(
                    win_days, sub["session_epoch_day"].to_numpy(dtype=np.int32)
                )
                uid_pos = np.searchsorted(uniq_uids, uids_sub)

                # Check duplicate (day, asset_uid) inside same panel window
                flat_pos = day_pos.astype(np.int64) * n_assets + uid_pos.astype(np.int64)
                if np.unique(flat_pos).shape[0] != flat_pos.shape[0]:
                    raise ValueError(
                        f"Duplicate (session_epoch_day, asset_uid) rows detected in {fp.name}"
                    )

                # Fill day-level default clock for padded cells (valid timestamp within mode bounds)
                day_max_avail = np.empty(t_len, dtype=np.int64)
                for ti_d in range(t_len):
                    d_mask = day_pos == ti_d
                    day_max_avail[ti_d] = int(avail_all[d_mask].max())

                x_3d = np.zeros((t_len, n_assets, n_feat), dtype=self.dtype)
                uid_2d = np.full((t_len, n_assets), PADDING_ASSET_UID, dtype=np.int64)
                mkt_2d = np.full((t_len, n_assets), mkt_id_val, dtype=np.int64)
                inst_2d = np.full((t_len, n_assets), default_inst_val, dtype=np.int64)
                epoch_2d = np.full((t_len, n_assets), PADDING_ASSET_UID, dtype=np.int64)
                dec_2d = np.repeat(day_max_avail[:, np.newaxis], n_assets, axis=1)
                pub_2d = dec_2d.copy()
                valid_2d = np.zeros((t_len, n_assets), dtype=np.bool_)
                intra_tag_2d = np.full((t_len, n_assets), int(EraTag.ERA_ABSENT), dtype=np.int8)
                intra_rsn_2d = np.full(
                    (t_len, n_assets), int(LabelAbsentReason.ERA_ABSENT), dtype=np.int16
                )

                x_3d[day_pos, uid_pos, :] = x_cast
                uid_2d[day_pos, uid_pos] = uids_sub
                dec_2d[day_pos, uid_pos] = avail_all
                pub_2d[day_pos, uid_pos] = avail_all
                valid_2d[day_pos, uid_pos] = True

                if "instrument_type" in sub.columns:
                    inst_2d[day_pos, uid_pos] = sub["instrument_type"].to_numpy(dtype=np.int64)
                epoch_2d[day_pos, uid_pos] = sub["listing_epoch_id"].to_numpy(dtype=np.int64)
                if "is_partial_session" in sub.columns:
                    is_p = sub["is_partial_session"].to_numpy(dtype=np.bool_)
                    intra_tag_2d[day_pos, uid_pos] = np.where(
                        is_p, int(EraTag.STALE_PIT), int(EraTag.FRESH)
                    ).astype(np.int8)
                    intra_rsn_2d[day_pos, uid_pos] = np.where(
                        is_p, int(LabelAbsentReason.INCOMPLETE_STUB_BAR), int(LabelAbsentReason.OK)
                    ).astype(np.int16)
                else:
                    intra_tag_2d[day_pos, uid_pos] = int(EraTag.FRESH)
                    intra_rsn_2d[day_pos, uid_pos] = int(LabelAbsentReason.OK)

                fm8_2d = np.where(valid_2d, mkt_2d * 16 + inst_2d, -1).astype(np.int64)
                pres_3d, rsn_3d = _build_canonical_presence_and_reason_np(
                    decision_ts_ns=dec_2d,
                    market_id=mkt_2d,
                    instrument_type=inst_2d,
                    intraday_era_tag=intra_tag_2d,
                    intraday_absent_reason=intra_rsn_2d,
                    valid_mask=valid_2d,
                )

                yield Intraday1mPretrainBatch(
                    family_id=self.family_id,
                    dataset_era=self.dataset_era,
                    data_mode=self.data_mode,
                    market=self.market,
                    features=x_3d,
                    feature_names=PER_ASSET_SESSION_FEATURE_COLS,
                    presence_flags=pres_3d,
                    absent_reason=rsn_3d,
                    asset_uid=uid_2d,
                    market_id=mkt_2d,
                    instrument_type=inst_2d,
                    fm8_partition_id=fm8_2d,
                    decision_ts_ns=dec_2d,
                    public_avail_ts_ns=pub_2d,
                    session_dates=tuple(epoch_day_to_iso(int(d)) for d in win_days),
                    listing_epoch_id=epoch_2d,
                    metadata={
                        "source": str(fp),
                        "granularity": "per_asset_session",
                        "n_active_rows": int(valid_2d.sum()),
                        "n_unique_assets": n_assets,
                        "n_sessions": t_len,
                    },
                )

    def _discover_prior_raw_archives(
        self,
        raw_parquet_path: Path,
        *,
        prior_archive_paths: Sequence[Path] | None = None,
    ) -> list[Path]:
        """Resolve all same-mode candidate archives for cross-file TOD & prior-close lookup.

        Pass 5C P1-1: Cryptographically validates ``archive_catalog_mode{A,B}.json`` against
        manifest SHA-256 receipts (when present), strictly checks ``mode`` / ``data_mode`` /
        symlink / root bounds, rejects post-2023 archives in Mode A, and NEVER swallows tamper
        or parse failures via bare ``except Exception: pass``!
        """
        raw_p = Path(raw_parquet_path)
        cands: list[Path] = [raw_p]
        expected_mode = (
            "modeA_pre2024" if self.data_mode == DataMode.MODE_A_PRE2024 else "modeB_live_t0"
        )
        if prior_archive_paths is not None:
            cands.extend(Path(p) for p in prior_archive_paths)
        else:
            # 1. Validate & load same-mode rescued archive catalog (fail closed on tamper!)
            cat_name = (
                "archive_catalog_modeA.json"
                if self.data_mode == DataMode.MODE_A_PRE2024
                else "archive_catalog_modeB.json"
            )
            cat_p = self.mode_dir / cat_name
            if cat_p.is_symlink():
                raise ValueError(f"Refusing symlink archive catalog: {cat_p}")
            if cat_p.is_file():
                # Verify SHA-256 against master manifest and/or mode sub-manifest if present
                rel_cat = f"{expected_mode}/{cat_name}"
                expected_shas: list[str] = []
                master_mp = self.rescued_root / "manifest_1m_sha256.json"
                if master_mp.is_symlink():
                    raise ValueError(f"Refusing symlink master manifest: {master_mp}")
                if master_mp.is_file():
                    m_data = json.loads(
                        master_mp.read_text(encoding="utf-8"),
                        parse_constant=_reject_json_constant,
                    )
                    if isinstance(m_data, dict):
                        all_h = m_data.get("all_artifact_hashes")
                        if isinstance(all_h, dict) and rel_cat in all_h:
                            expected_shas.append(str(all_h[rel_cat]["sha256"]))
                        mode_sec = m_data.get(expected_mode)
                        if isinstance(mode_sec, dict) and isinstance(
                            mode_sec.get("archive_catalog"), dict
                        ):
                            expected_shas.append(str(mode_sec["archive_catalog"]["sha256"]))
                sub_mp = self.mode_dir / "manifest_1m_sha256.json"
                if sub_mp.is_symlink():
                    raise ValueError(f"Refusing symlink sub-manifest: {sub_mp}")
                if sub_mp.is_file():
                    s_data = json.loads(
                        sub_mp.read_text(encoding="utf-8"),
                        parse_constant=_reject_json_constant,
                    )
                    if isinstance(s_data, dict) and isinstance(s_data.get("archive_catalog"), dict):
                        expected_shas.append(str(s_data["archive_catalog"]["sha256"]))
                if expected_shas:
                    actual_sha = sha256_file(cat_p)
                    for exp_sha in expected_shas:
                        if actual_sha != exp_sha:
                            raise ValueError(
                                f"Archive catalog SHA-256 integrity mismatch for {cat_p}: "
                                f"got {actual_sha}, expected {exp_sha}"
                            )

                cat_data = json.loads(
                    cat_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
                )
                if not isinstance(cat_data, dict):
                    raise ValueError(f"Malformed archive catalog (non-dict): {cat_p}")
                if str(cat_data.get("mode", "")) != expected_mode:
                    raise ValueError(
                        f"Archive catalog mode mismatch in {cat_p}: "
                        f"got {cat_data.get('mode')!r}, expected {expected_mode!r}"
                    )
                archives_list = cat_data.get("archives")
                if not isinstance(archives_list, list):
                    raise ValueError(f"Malformed archive catalog 'archives' list in {cat_p}")

                allowed_roots: list[Path] = [
                    DEFAULT_STATE_ROOT.resolve(),
                    DEFAULT_WORKSPACE_ROOT.resolve(),
                ]
                for anchor in (
                    self.rescued_root.resolve().parent,
                    raw_p.resolve().parent,
                    raw_p.resolve().parent.parent,
                ):
                    if anchor not in allowed_roots and anchor != Path("/"):
                        allowed_roots.append(anchor)

                for arc in archives_list:
                    if not isinstance(arc, dict):
                        raise ValueError(f"Malformed archive entry in {cat_p}: {arc!r}")
                    arc_mode = str(arc.get("data_mode", ""))
                    if arc_mode != expected_mode:
                        raise SealViolationError(
                            f"Cross-mode archive injection in {cat_p}: "
                            f"entry data_mode={arc_mode!r} != {expected_mode!r}"
                        )
                    raw_s = arc.get("path")
                    if not isinstance(raw_s, str) or not raw_s:
                        raise ValueError(f"Missing archive path in {cat_p}: {arc!r}")
                    ap = Path(raw_s)
                    if ".." in ap.parts:
                        raise ValueError(f"Path traversal rejected in {cat_p}: {raw_s!r}")
                    if ap.is_symlink():
                        raise ValueError(f"Symlink archive rejected in {cat_p}: {raw_s!r}")
                    if self.data_mode == DataMode.MODE_A_PRE2024:
                        yr_h = arc.get("year_hint")
                        era_b = str(arc.get("era_bucket", ""))
                        if (
                            era_b.endswith("2024_plus")
                            or (yr_h is not None and int(yr_h) >= 2024)
                            or re.search(r"(?:^|[/_-])202[4-9](?:\.parquet|$|[/_-])", ap.name)
                        ):
                            raise SealViolationError(
                                f"Post-2023 archive rejected in Mode A catalog {cat_p}: {raw_s!r}"
                            )
                    if str(arc.get("market", "")).upper() != self.market:
                        continue
                    ap_res = ap.resolve()
                    if not any(ap_res == r_ok or r_ok in ap_res.parents for r_ok in allowed_roots):
                        raise ValueError(f"Archive path outside allowed roots in {cat_p}: {ap_res}")
                    if ap.is_file():
                        cands.append(ap)

            # 2. Also include same-mode sibling parquets in the same directory (e.g. yearly
            # 2019/2020 or multi-part Crypto archives in unit tests!)
            parent_d = raw_p.parent
            if parent_d.is_dir():
                for sib in sorted(parent_d.glob("*.parquet")):
                    if sib.is_symlink():
                        continue
                    if self.data_mode == DataMode.MODE_A_PRE2024 and re.search(
                        r"(?:^|[/_-])202[4-9](?:\.parquet|$|[/_-])", sib.name
                    ):
                        continue
                    cands.append(sib)
        # Deduplicate preserving order
        seen: set[str] = set()
        out: list[Path] = []
        for p in cands:
            if not p.is_file():
                continue
            rk = str(p.resolve())
            if rk not in seen:
                seen.add(rk)
                out.append(p)
        return out

    def stream_raw_1m_session_causal(
        self,
        raw_parquet_path: Path,
        *,
        ticker: str,
        session_date: str,
        prev_session_close: float | None = None,
        tod_scope: str = "asset",
        prior_archive_paths: Sequence[Path] | None = None,
    ) -> Causal1mSessionOutput:
        """On-the-fly columnar read of one ``(ticker, session_date)`` from a raw 1m archive.

        Applies identical Mode A boundary filtering (``filter_mode_a_boundary_bars``) as bulk
        rescue and crypto materialization, resolves same-asset strictly lagged 20-session TOD
        profile and accepted prior-session close via ``compute_single_asset_lagged_tod_profile``
        (falling back to per-asset market TOD if ``< 3`` prior sessions exist in the file), and
        returns exact minute-by-minute FP64 causal features.
        """
        enforce_seal = self.data_mode == DataMode.MODE_A_PRE2024
        if enforce_seal and session_date >= SEAL_DATE_ISO:
            raise SealViolationError(
                f"MODE_A_PRE2024 forbids streaming session_date={session_date} >= {SEAL_DATE_ISO}"
            )
        if enforce_seal:
            self._assert_mode_a_day_allowed(
                iso_to_epoch_day(session_date), "stream_raw_1m_session_causal"
            )
        if self.data_mode == DataMode.MODE_B_LIVE_T0 and session_date < SEAL_DATE_ISO:
            raise SealViolationError(
                f"MODE_B_LIVE_T0 forbids streaming session_date={session_date} < {SEAL_DATE_ISO}"
            )
        pf = pq.ParquetFile(raw_parquet_path)
        cols = set(pf.schema_arrow.names)
        t_col = "symbol" if "symbol" in cols else "ticker"
        tbl = pq.read_table(
            raw_parquet_path,
            filters=[(t_col, "==", ticker), ("session_date", "==", session_date)],
        )
        if tbl.num_rows == 0:
            return extract_causal_1m_session_features(
                market=self.market,
                session_date=session_date,
                ts_ns=np.zeros(0, dtype=np.int64),
                open_p=np.zeros(0, dtype=np.float64),
                high_p=np.zeros(0, dtype=np.float64),
                low_p=np.zeros(0, dtype=np.float64),
                close_p=np.zeros(0, dtype=np.float64),
                volume=np.zeros(0, dtype=np.float64),
                enforce_mode_a_seal=enforce_seal,
            )
        ts_ns_t = pa.timestamp("ns", tz="UTC")
        if "bar_start_ts_ms" in cols:
            ts_ns = (
                tbl["bar_start_ts_ms"].to_numpy(zero_copy_only=False).astype(np.int64) * 1_000_000
            )
            bend = (
                tbl["bar_end_ts_ms"].to_numpy(zero_copy_only=False).astype(np.int64) * 1_000_000
                if "bar_end_ts_ms" in cols
                else None
            )
            st = None
        else:
            ts_ns = tbl["timestamp_utc"].cast(ts_ns_t).to_numpy(zero_copy_only=False).view("int64")
            bend = None
            st = (
                tbl["session_type"].to_numpy(zero_copy_only=False)
                if "session_type" in cols
                else None
            )

        order = np.argsort(ts_ns, kind="mergesort")
        ts_ns = ts_ns[order]
        bend = bend[order] if bend is not None else None
        st = st[order] if st is not None else None
        o = tbl["open"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
        h = tbl["high"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
        lo = tbl["low"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
        c = tbl["close"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
        v = tbl["volume"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
        qv = (
            tbl["quote_volume"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
            if "quote_volume" in cols
            else None
        )
        tbq = (
            tbl["taker_buy_quote_volume"].to_numpy(zero_copy_only=False).astype(np.float64)[order]
            if "taker_buy_quote_volume" in cols
            else None
        )

        # Apply identical Mode A boundary filter (P0-4: 1,439 eligible minutes on Dec 31 Crypto!)
        if enforce_seal:
            keep_a, _ = filter_mode_a_boundary_bars(self.market, ts_ns, bar_end_ts_ns=bend)
            if not np.any(keep_a):
                return extract_causal_1m_session_features(
                    market=self.market,
                    session_date=session_date,
                    ts_ns=np.zeros(0, dtype=np.int64),
                    open_p=np.zeros(0, dtype=np.float64),
                    high_p=np.zeros(0, dtype=np.float64),
                    low_p=np.zeros(0, dtype=np.float64),
                    close_p=np.zeros(0, dtype=np.float64),
                    volume=np.zeros(0, dtype=np.float64),
                    enforce_mode_a_seal=enforce_seal,
                )
            if not np.all(keep_a):
                ts_ns = ts_ns[keep_a]
                bend = bend[keep_a] if bend is not None else None
                st = st[keep_a] if st is not None else None
                o, h, lo, c, v = o[keep_a], h[keep_a], lo[keep_a], c[keep_a], v[keep_a]
                qv = qv[keep_a] if qv is not None else None
                tbq = tbq[keep_a] if tbq is not None else None

        # Resolve same-asset lagged TOD & accepted prior-session close across ALL prior archives
        # (fixes cross-archive Crypto TOD P0-5 and cross-year prior-close gap-fill P1-6!)
        tod_prof: np.ndarray | None = None
        resolved_scope = "none"
        eff_prev_close = prev_session_close
        if tod_scope == "asset" or eff_prev_close is None:
            cand_archives = self._discover_prior_raw_archives(
                raw_parquet_path, prior_archive_paths=prior_archive_paths
            )
            min_date_inc = SEAL_DATE_ISO if self.data_mode == DataMode.MODE_B_LIVE_T0 else None
            asset_tod, auto_prev_close = compute_single_asset_lagged_tod_profile(
                cand_archives,
                market=self.market,
                ticker=ticker,
                session_date=session_date,
                enforce_mode_a_seal=enforce_seal,
                min_date_inclusive=min_date_inc,
                forbid_reserve=(enforce_seal and self.forbid_reserve),
            )
            if eff_prev_close is None and auto_prev_close is not None:
                eff_prev_close = auto_prev_close
            if tod_scope == "asset" and asset_tod is not None:
                tod_prof = asset_tod
                resolved_scope = "same_asset"
        if tod_prof is None:
            fallback_scope = "market_total" if tod_scope == "market_total" else "per_asset"
            tod_prof = self.load_lagged_tod_profile(session_date, scope=fallback_scope)
            if tod_prof is not None:
                resolved_scope = fallback_scope

        return extract_causal_1m_session_features(
            market=self.market,
            session_date=session_date,
            ts_ns=ts_ns,
            open_p=o,
            high_p=h,
            low_p=lo,
            close_p=c,
            volume=v,
            session_type=st,
            bar_end_ts_ns=bend,
            quote_volume=qv,
            taker_buy_quote_volume=tbq,
            prev_session_close=eff_prev_close,
            tod_vol_profile=tod_prof,
            tod_profile_scope=resolved_scope,
            enforce_mode_a_seal=enforce_seal,
        )


_REQUIRED_CLOCK_COLS_BY_ARTIFACT: dict[str, tuple[str, ...]] = {
    "market_session_1m_rescued_fp64.parquet": (
        "session_date",
        "session_epoch_day",
        "avail_ts_ns",
        "close_window_avail_ts_ns",
        "sched_close_ts_ns",
        "max_clean_avail_ts_ns",
        "max_raw_avail_ts_ns",
    ),
    "market_intraday_checkpoints_fp64.parquet": (
        "session_date",
        "session_epoch_day",
        "checkpoint_avail_ts_ns",
    ),
    "causal_tod_20d_profiles_fp32.parquet": (
        "effective_from_date",
        "effective_from_epoch_day",
        "profile_avail_ts_ns",
    ),
    "causal_tod_20d_profiles_fp64.parquet": (
        "effective_from_date",
        "effective_from_epoch_day",
        "profile_avail_ts_ns",
    ),
    "crypto_1m_causal_prefix_fp64.parquet": (
        "session_date",
        "avail_ts_ns",
    ),
    "asset_uid_registry_modeA.parquet": (
        "first_date",
        "last_date",
        "first_epoch_day",
        "last_epoch_day",
        "listing_date_iso",
    ),
    "asset_uid_registry_modeB.parquet": (
        "first_date",
        "last_date",
        "first_epoch_day",
        "last_epoch_day",
        "listing_date_iso",
    ),
}


def _audit_rescued_partition_bounds(
    part_dir: Path,
    *,
    is_mode_a: bool,
    require_complete_artifact_set: bool = True,
) -> dict[str, Any]:
    """Fail-closed Mode A / Mode B temporal & schema auditor (P1-8, New P0)."""
    violations: list[dict[str, Any]] = []
    manifest_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    checked = 0

    if not part_dir.is_dir():
        violations.append({"file": str(part_dir), "reason": "partition_dir_missing"})
    else:
        for fp in sorted(part_dir.rglob("*.parquet")):
            rel = str(fp.relative_to(part_dir))
            sz = int(fp.stat().st_size)
            sha = sha256_file(fp)
            md = pq.read_metadata(fp)
            cols = list(pq.read_schema(fp).names)
            col_set = set(cols)
            total_bytes += sz
            checked += 1

            # Fail closed if required schema clock columns are missing for any known artifact!
            req_clocks = _REQUIRED_CLOCK_COLS_BY_ARTIFACT.get(fp.name)
            if req_clocks is None and rel.startswith("per_asset_session_rescued/"):
                req_clocks = ("session_epoch_day", "avail_ts_ns", "close_window_avail_ts_ns")
            if req_clocks is not None:
                missing_clocks = [c for c in req_clocks if c not in col_set]
                if missing_clocks:
                    violations.append(
                        {
                            "file": rel,
                            "missing_required_clock_cols": missing_clocks,
                            "reason": "missing_required_clock_columns",
                        }
                    )
            # Per-minute Crypto parquet must NEVER carry retrospective session-level status!
            if (
                fp.name == "crypto_1m_causal_prefix_fp64.parquet"
                and "is_partial_session" in col_set
            ):
                violations.append(
                    {
                        "file": rel,
                        "col": "is_partial_session",
                        "reason": "retrospective_session_flag_in_minute_table",
                    }
                )

            ts_cols = [c for c in cols if c.endswith("_ts_ns") or c in ("avail_ts_ns", "ts_ns")]
            day_cols = [c for c in cols if c.endswith("_epoch_day")]
            date_cols = [
                c
                for c in cols
                if c in ("session_date", "effective_from_date", "first_date", "last_date")
            ]
            has_listing = "listing_date_iso" in cols
            extra_cols = [
                c
                for c in (
                    "is_partial_session",
                    "era_tag",
                    "close_window_avail_flag",
                    "session_status",
                )
                if c in cols
            ]
            read_cols = sorted(
                set(
                    ts_cols
                    + day_cols
                    + date_cols
                    + extra_cols
                    + (["listing_date_iso"] if has_listing else [])
                )
            )
            if md.num_rows > 0 and req_clocks is None and not ts_cols:
                violations.append({"file": rel, "reason": "missing_nanosecond_clock_column"})
            if md.num_rows > 0 and not (ts_cols or day_cols or date_cols):
                violations.append({"file": rel, "reason": "missing_temporal_columns"})

            if read_cols and md.num_rows > 0:
                tbl = pq.read_table(fp, columns=read_cols)
                for tc in ts_cols:
                    arr = tbl[tc]
                    if arr.null_count > 0:
                        violations.append({"file": rel, "col": tc, "reason": "null_timestamp"})
                    vals = arr.to_numpy(zero_copy_only=False).astype(np.int64)
                    if tc == "close_window_avail_ts_ns":
                        # -1 sentinel allowed ONLY on partial or ERA_ABSENT rows!
                        is_sent = vals == -1
                        if bool(np.any(is_sent)):
                            allowed = np.zeros(vals.shape[0], dtype=np.bool_)
                            if "is_partial_session" in tbl.column_names:
                                allowed |= (
                                    tbl["is_partial_session"]
                                    .to_numpy(zero_copy_only=False)
                                    .astype(np.bool_)
                                )
                            if "era_tag" in tbl.column_names:
                                allowed |= tbl["era_tag"].to_numpy(zero_copy_only=False) == int(
                                    ERA_ABSENT
                                )
                            if bool(np.any(is_sent & (~allowed))):
                                violations.append(
                                    {
                                        "file": rel,
                                        "col": tc,
                                        "reason": "illegal_negative_close_window_ts",
                                    }
                                )
                        active_vals = vals[~is_sent]
                    elif tc == "sched_close_ts_ns":
                        # -1 sentinel allowed ONLY on PARTIAL_MODE_A_SEAL_CUTOFF rows!
                        is_sent = vals == -1
                        if bool(np.any(is_sent)):
                            allowed = np.zeros(vals.shape[0], dtype=np.bool_)
                            if "session_status" in tbl.column_names:
                                st_list = tbl["session_status"].to_pylist()
                                allowed |= np.array(
                                    [s == "PARTIAL_MODE_A_SEAL_CUTOFF" for s in st_list],
                                    dtype=np.bool_,
                                )
                            if bool(np.any(is_sent & (~allowed))):
                                violations.append(
                                    {
                                        "file": rel,
                                        "col": tc,
                                        "reason": "illegal_negative_sched_close_ts",
                                    }
                                )
                        active_vals = vals[~is_sent]
                    elif tc in ("max_clean_avail_ts_ns", "max_raw_avail_ts_ns"):
                        # -1 sentinel allowed ONLY on ERA_ABSENT rows (0 raw/clean bars)!
                        is_sent = vals == -1
                        if bool(np.any(is_sent)):
                            allowed = np.zeros(vals.shape[0], dtype=np.bool_)
                            if "era_tag" in tbl.column_names:
                                allowed |= tbl["era_tag"].to_numpy(zero_copy_only=False) == int(
                                    ERA_ABSENT
                                )
                            if bool(np.any(is_sent & (~allowed))):
                                violations.append(
                                    {
                                        "file": rel,
                                        "col": tc,
                                        "reason": "illegal_negative_obs_avail_ts",
                                    }
                                )
                        active_vals = vals[~is_sent]
                    else:
                        active_vals = vals
                    if active_vals.size > 0:
                        if is_mode_a:
                            mx = int(active_vals.max())
                            if mx >= SEAL_CUTOFF_TS_NS:
                                violations.append({"file": rel, "col": tc, "max": mx})
                        else:
                            mn = int(active_vals.min())
                            if mn < SEAL_CUTOFF_TS_NS:
                                violations.append({"file": rel, "col": tc, "min": mn})

                for dc in day_cols:
                    arr = tbl[dc]
                    if arr.null_count > 0:
                        violations.append({"file": rel, "col": dc, "reason": "null_epoch_day"})
                    vals_d = arr.to_numpy(zero_copy_only=False).astype(np.int64)
                    if vals_d.size > 0:
                        if is_mode_a:
                            mx = int(vals_d.max())
                            if mx >= SEAL_EPOCH_DAY:
                                violations.append({"file": rel, "col": dc, "max": mx})
                        else:
                            mn = int(vals_d.min())
                            if mn < SEAL_EPOCH_DAY:
                                violations.append({"file": rel, "col": dc, "min": mn})

                for sc in date_cols:
                    arr = tbl[sc]
                    if arr.null_count > 0:
                        violations.append({"file": rel, "col": sc, "reason": "null_date"})
                    if is_mode_a:
                        mx = pc.max(arr).as_py()
                        if mx is not None and str(mx)[:10] >= SEAL_DATE_ISO:
                            violations.append({"file": rel, "col": sc, "max": str(mx)})
                    else:
                        mn = pc.min(arr).as_py()
                        if mn is not None and str(mn)[:10] < SEAL_DATE_ISO:
                            violations.append({"file": rel, "col": sc, "min": str(mn)})

                if is_mode_a and has_listing:
                    ld_vals = [
                        str(x)
                        for x in tbl["listing_date_iso"].to_pylist()
                        if x is not None and str(x) != UNKNOWN_LISTING_DATE_TOKEN
                    ]
                    if ld_vals and max(ld_vals) >= SEAL_DATE_ISO:
                        violations.append(
                            {"file": rel, "col": "listing_date_iso", "max": max(ld_vals)}
                        )

            manifest_files[rel] = {
                "sha256": sha,
                "size_bytes": sz,
                "num_rows": int(md.num_rows),
                "columns": cols,
            }

    if checked == 0:
        violations.append({"file": str(part_dir), "reason": "empty_partition_zero_parquets"})

    if require_complete_artifact_set:
        reg_name = (
            "asset_uid_registry_modeA.parquet" if is_mode_a else "asset_uid_registry_modeB.parquet"
        )
        required = [
            "market_session_1m_rescued_fp64.parquet",
            "market_intraday_checkpoints_fp64.parquet",
            reg_name,
        ]
        for req in required:
            if req not in manifest_files:
                violations.append({"file": req, "reason": "missing_required_artifact"})
        if (
            "causal_tod_20d_profiles_fp32.parquet" not in manifest_files
            and "causal_tod_20d_profiles_fp64.parquet" not in manifest_files
        ):
            violations.append(
                {
                    "file": "causal_tod_20d_profiles_fp32.parquet",
                    "reason": "missing_required_artifact",
                }
            )

    return {
        "n_parquets_checked": checked,
        "passed": len(violations) == 0,
        "violations": violations,
        "total_parquet_bytes": total_bytes,
        "files": manifest_files,
    }


def audit_mode_a_rescued_seal(
    mode_a_dir: Path,
    *,
    require_complete_artifact_set: bool = True,
) -> dict[str, Any]:
    """Fail-closed Mode A seal verifier scanning EVERY parquet under ``modeA_pre2024/``."""
    res = _audit_rescued_partition_bounds(
        mode_a_dir,
        is_mode_a=True,
        require_complete_artifact_set=require_complete_artifact_set,
    )
    return {
        "n_parquets_checked": res["n_parquets_checked"],
        "seal_passed": res["passed"],
        "seal_violations": res["violations"],
        "total_parquet_bytes": res["total_parquet_bytes"],
        "files": res["files"],
    }


def audit_mode_b_rescued_isolation(
    mode_b_dir: Path,
    *,
    require_complete_artifact_set: bool = True,
) -> dict[str, Any]:
    """Fail-closed Mode B isolation verifier checking EVERY timestamp/day/date >= 2024-01-01."""
    res = _audit_rescued_partition_bounds(
        mode_b_dir,
        is_mode_a=False,
        require_complete_artifact_set=require_complete_artifact_set,
    )
    return {
        "n_parquets": res["n_parquets_checked"],
        "mode_b_isolation_passed": res["passed"],
        "pre2024_leaks": res["violations"],
        "total_parquet_bytes": res["total_parquet_bytes"],
        "files": res["files"],
    }


__all__ = [
    "CAUSAL_1M_FEATURE_NAMES",
    "CN_AM_CONT_START_MIN",
    "CN_AM_END_MIN",
    "CN_AM_START_MIN",
    "CN_AUCTION_MIN",
    "CN_LUNCH_END_MIN",
    "CN_LUNCH_START_MIN",
    "CN_PM_END_MIN",
    "CN_PM_START_MIN",
    "CN_REGULAR_SLOTS",
    "CRYPTO_REGULAR_SLOTS",
    "DEFAULT_MASTER_UID_MAP_PATH",
    "DEFAULT_RESCUE_OUT_ROOT",
    "DEFAULT_STATE_ROOT",
    "DEFAULT_WORKSPACE_ROOT",
    "DEV_END_DATE_ISO",
    "DEV_END_EPOCH_DAY",
    "HARD_MAX_WRITTEN_BYTES",
    "MARKET_CHECKPOINT_SLOTS",
    "MIN_ROOT_FREE_BYTES",
    "PER_ASSET_SESSION_FEATURE_COLS",
    "RESERVE_END_DATE_ISO",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_DATE_ISO",
    "RESERVE_START_EPOCH_DAY",
    "SEAL_DATE_ISO",
    "SEAL_EPOCH_DAY",
    "SOFT_CAP_WRITTEN_BYTES",
    "US_CLOSE_LAST_MIN",
    "US_EARLY_1400_LAST_MIN",
    "US_EARLY_1400_SLOTS",
    "US_HALF_DAY_LAST_MIN",
    "US_NYSE_EARLY_CLOSES_1400_ET",
    "US_NYSE_EARLY_CLOSES_ALL",
    "US_NYSE_HALF_DAYS_1992_1999",
    "US_NYSE_HALF_DAYS_2000_2023",
    "US_NYSE_HALF_DAYS_2024_2026",
    "US_NYSE_HALF_DAYS_ALL",
    "US_OPEN_MIN",
    "US_REGULAR_SLOTS",
    "AssetDescriptor",
    "AssetRegistryV15",
    "BadTickFlag",
    "Causal1mSessionOutput",
    "Clean1mResult",
    "DiscoveredArchive",
    "DiskSafetyError",
    "GateA1mLeakReport",
    "Intraday1mPretrainBatch",
    "V15Intraday1mPretrainFeeder",
    "audit_mode_a_rescued_seal",
    "audit_mode_b_rescued_isolation",
    "bar_avail_ts_ns",
    "build_causal_checkpoints_and_tod_tables",
    "build_lagged_tod_minute_profile",
    "build_pre1992_era_absent_bridge",
    "causal_multiscale_rollup",
    "check_disk_safety",
    "clean_1m_bars",
    "compute_legacy_full_day_vol_ratio",
    "compute_single_asset_lagged_tod_profile",
    "discover_binance_um_perp_only_symbols",
    "discover_intraday_archives",
    "epoch_day_to_iso",
    "extract_causal_1m_session_features",
    "filter_mode_a_boundary_bars",
    "get_exchange_open_days",
    "get_utc_offset_minutes",
    "is_exchange_open_day",
    "is_us_half_day_epoch",
    "iso_to_epoch_day",
    "load_canonical_asset_uid_master_epochs",
    "load_canonical_asset_uid_master_index",
    "local_minute_to_rth_slot",
    "market_default_instrument",
    "market_from_str",
    "market_to_id",
    "neumaier_cumsum_1d",
    "rescue_single_1m_parquet_file",
    "resolve_canonical_asset_descriptor",
    "rth_slot_to_local_minute",
    "run_gate_a_1m_positive_control",
    "session_close_ts_ns",
    "session_last_rth_slot",
    "session_open_ts_ns",
    "sha256_file",
    "trading_segment_id",
    "us_session_close_local_min",
    "validate_bar_end_ts_ns",
    "welford_prefix_mean_std_1d",
    "write_json_atomic",
    "write_parquet_zstd_atomic",
]
