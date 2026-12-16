"""Vectorized, strictly causal materializer of the 10-timeframe microstructure block (v13).

Contract (what ``MultiScale10TFFusionAdapter`` consumes through the training wrapper):

* batch key ``multires_10tf_features``: float32 ``[N, 10, 16]`` per session, timeframe order
  ``(1m, 5m, 15m, 30m, 1h, 4h, 1d, 1w, 1mo, 1y)``, 16 channels in ``FEATURES_PER_TF_10`` order;
* batch key ``multires_10tf_observed_mask``: ``[N, 10]``, 1 where the timeframe was observed;
* values are the raw clipped estimators of the reference builder; the adapter applies
  ``asinh`` itself, so no dataset-level normalization is stored;
* unobserved cells are exactly zero with mask 0 (no synthetic fill).

The block on disk is ``features.npy`` float32 ``[T, N, 10, 16]`` and ``mask.npy`` uint8
``[T, N, 10]``, both aligned to the market master index (sessions, tickers).

The estimators replicate ``multires_10tf_direct_fusion_v11`` operation by operation (same NumPy
reductions on per-length batches), so the output is bit-identical to the reference builder
when both receive the same bars. Bar selection is deliberately stricter than the reference
wherever the reference is ambiguous or lets future information through:

1. 1m bars: only lake-typed regular-hours bars (``session_type == 0``), ordered by timestamp;
   pre-market and post-market prints never enter.
2. Session clock: every bar is re-checked against the exchange-local clock derived from its UTC
   stamp (session date must equal the local date, minute inside regular hours). On the 13:00 ET
   early closes of the US market the lake still types 13:00-16:00 prints as regular hours;
   those sessions are truncated at the official close and every intraday timeframe (and the
   intraday inputs of the daily bar) is re-aggregated from the truncated 1m bars.
3. Weekly, monthly and yearly bars become usable on the first session whose date is on or after
   the last weekday of the period. The reference uses the last traded date of the ticker, which
   reveals halts, delistings and an unfinished current period before the period is over.
4. The daily VWAP of the lake is in raw tape units while daily OHLC is back-adjusted; the VWAP
   is rescaled by ``close / raw_rth_close`` so the channel does not encode the adjustment factor.

Nothing dated on or after 2024-01-01 is read: year files above 2023 are never opened, every
query filters on the session date and joins against a master index that is itself sealed.

A companion block (``intraday_traj``: float32 ``[T, N, S, 6]``, mask uint8 ``[T, N, S]``) holds the
sequential intra-session trajectory the same adapter accepts as ``traj_features`` /
``traj_mask``: one slot per regular-hours 30m sub-bar on the exchange clock (S = 13 US, 8 CN),
under the same bar selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from datetime import time as dtime
from multiprocessing import get_context
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

__all__ = [
    "BATCH_KEY_FEATURES",
    "BATCH_KEY_MASK",
    "BATCH_KEY_TRAJ",
    "BATCH_KEY_TRAJ_MASK",
    "EXPECTED_BARS_PER_TF",
    "FEATURES_PER_TF_10",
    "IDX_1D",
    "INTRADAY_TIMEFRAMES",
    "MACRO_TIMEFRAMES",
    "MATERIALIZATION_ORDER",
    "SCHEMA_VERSION",
    "SEAL_DATE",
    "SEAL_EPOCH_DAY",
    "TIMEFRAMES_10",
    "TRAJ_BLOCK_NAME",
    "TRAJ_CAUSAL_FEATURES_8",
    "TRAJ_FEATURES_6",
    "TRAJ_LEGACY_CAUSALITY_TAG",
    "TRAJ_SCHEMA_VERSION",
    "TRAJ_SLICES",
    "TRAJ_SUB_BAR_NAMES",
    "TRAJ_V15_BLOCK_NAME",
    "TRAJ_V15_CAUSALITY_TAG",
    "TRAJ_V15_SCHEMA_VERSION",
    "US_EARLY_CLOSE_DATES",
    "Block",
    "MasterIndex",
    "MaterializeConfig",
    "aggregate_intraday_groups",
    "apply_cross_scale",
    "assert_block_read_cutoff",
    "check_rollup_against_lake",
    "daily_features",
    "finalize_manifest",
    "finalize_trajectory_manifest",
    "load_master_index",
    "macro_bar_features",
    "materialize_block",
    "materialize_trajectory_block",
    "open_block",
    "period_available_epoch",
    "plan_chunks",
    "regular_bar_mask",
    "rollup_minute_bars",
    "session_epochs_sha256",
    "sha256_file",
    "tickers_sha256",
    "trajectory_slices",
    "verify_block_against_reference",
    "verify_trajectory_against_reference",
]

SCHEMA_VERSION = "intraday_10tf_block_v13_1"
BATCH_KEY_FEATURES = "multires_10tf_features"
BATCH_KEY_MASK = "multires_10tf_observed_mask"

# Companion block: the sequential intra-session trajectory of the same adapter.
TRAJ_SCHEMA_VERSION = "intraday_traj_block_v13_1"
TRAJ_BLOCK_NAME = "intraday_traj"
TRAJ_V15_SCHEMA_VERSION = "intraday_traj_causal_v15"
TRAJ_V15_BLOCK_NAME = "intraday_traj_causal_v15"
TRAJ_LEGACY_CAUSALITY_TAG = "EOD_ONLY_LEGACY"
TRAJ_V15_CAUSALITY_TAG = "CAUSAL_PREFIX_V15_8CH"
BATCH_KEY_TRAJ = "traj_features"
BATCH_KEY_TRAJ_MASK = "traj_mask"
TRAJ_SOURCE_TF = "30m"
TRAJ_FEATURES_6: tuple[str, ...] = (
    "slice_log_ret",
    "slice_hl_range",
    "slice_vwap_spread",
    "slice_log_vol_share",
    "slice_vpin_imbalance",
    "slice_jump_ratio",
)
TRAJ_CAUSAL_FEATURES_8: tuple[str, ...] = (
    "slice_log_ret",
    "slice_hl_range",
    "slice_vwap_spread",
    "slice_log_cum_vol_share",
    "slice_log_tod_vol_ratio",
    "slice_vpin_imbalance_causal",
    "slice_jump_ratio",
    "slice_cofi_05",
)
TRAJ_SLICES: dict[str, int] = {"US": 13, "CN": 8}
# Exchange-local clock of each 30m sub-bar (America/New_York, Asia/Shanghai).
TRAJ_SUB_BAR_NAMES: dict[str, tuple[str, ...]] = {
    "US": tuple(
        f"{(570 + 30 * k) // 60:02d}:{(570 + 30 * k) % 60:02d}-"
        f"{(600 + 30 * k) // 60:02d}:{(600 + 30 * k) % 60:02d}"
        for k in range(13)
    ),
    "CN": (
        "09:30-10:00",
        "10:00-10:30",
        "10:30-11:00",
        "11:00-11:30",
        "13:00-13:30",
        "13:30-14:00",
        "14:00-14:30",
        "14:30-15:00",
    ),
}

TIMEFRAMES_10: tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h", "4h", "1d", "1w", "1mo", "1y")
INTRADAY_TIMEFRAMES: tuple[str, ...] = ("1m", "5m", "15m", "30m", "1h", "4h")
MACRO_TIMEFRAMES: tuple[str, ...] = ("1w", "1mo", "1y")
TF_TO_IDX: dict[str, int] = {tf: i for i, tf in enumerate(TIMEFRAMES_10)}
IDX_1D: int = TF_TO_IDX["1d"]
# Most valuable first: the daily bar feeds the cross-scale channel of every other timeframe.
MATERIALIZATION_ORDER: tuple[str, ...] = (
    "1d",
    "1w",
    "1mo",
    "1y",
    "4h",
    "1h",
    "30m",
    "15m",
    "5m",
    "1m",
)

FEATURES_PER_TF_10: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "parkinson_vol",
    "garman_klass_vol",
    "rogers_satchell_yz_vol",
    "amihud_illiquidity",
    "corwin_schultz_roll_spread",
    "signed_jump_bipower_ratio",
    "bipower_continuous_vol",
    "vpin_orderflow_toxicity",
    "vwap_close_imbalance",
    "lo_mackinlay_vr_hurst",
    "downside_semivar_pressure",
    "trailing_drawdown_pressure",
    "bar_completeness_entropy",
    "cross_scale_coherence",
)
N_FEATURES: int = len(FEATURES_PER_TF_10)
IDX_VR_HURST: int = 11
IDX_COHERENCE: int = 15

EXPECTED_BARS_PER_TF: dict[str, float] = {
    "1m": 390.0,
    "5m": 78.0,
    "15m": 26.0,
    "30m": 13.0,
    "1h": 7.0,
    "4h": 2.0,
    "1d": 1.0,
    "1w": 5.0,
    "1mo": 21.0,
    "1y": 252.0,
}
ROLLUP_STEP_MINUTES: dict[str, int] = {"5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}

SEAL_DATE: str = "2024-01-01"
SEAL_EPOCH_DAY: int = 19723
_EPOCH = date(1970, 1, 1)
_TZ_NAME: dict[str, str] = {"US": "America/New_York", "CN": "Asia/Shanghai"}

# NYSE/Nasdaq 13:00 ET early closes, 2000-2023 (day after Thanksgiving, Christmas Eve, eve of
# Independence Day and 2003-12-26). Cross-checked against exchange_calendars XNYS and against
# the afternoon bar counts of the lake.
US_EARLY_CLOSE_DATES: frozenset[str] = frozenset(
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
_US_EARLY_CLOSE_EPOCHS = np.array(
    sorted((date.fromisoformat(d) - _EPOCH).days for d in US_EARLY_CLOSE_DATES), dtype=np.int64
)
_US_OPEN_MINUTE = 570  # 09:30 ET; US stamps carry the bar start
_US_LAST_MINUTE = 959  # 15:59 ET bar closes at 16:00
_US_EARLY_LAST_MINUTE = 779  # 12:59 ET bar closes at 13:00
_CN_AM = (570, 690)  # 09:30 auction print .. 11:30; CN stamps carry the bar end
_CN_PM = (780, 900)  # 13:00 .. 15:00

_GK_COEF: float = 2.0 * math.log(2.0) - 1.0
_PARKINSON_DENOM: float = 4.0 * math.log(2.0)
_CS_DENOM: float = 3.0 - 2.0 * math.sqrt(2.0)
_HALF_PI: float = 0.5 * math.pi
_BATCH_ELEMENTS: int = 262_144
# np.tanh is not bit-identical to libm tanh on every platform; the reference uses math.tanh.
_tanh_libm = np.frompyfunc(math.tanh, 1, 1)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(obj: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, dst)


def _iso(epoch_day: int) -> str:
    return (_EPOCH + timedelta(days=int(epoch_day))).isoformat()


def _epoch_day(iso: str) -> int:
    return (date.fromisoformat(iso[:10]) - _EPOCH).days


def _sql_str(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _f64(col: Any) -> np.ndarray:
    """DuckDB column to float64 with SQL NULL mapped to NaN."""
    if isinstance(col, np.ma.MaskedArray):
        return np.ma.filled(col.astype(np.float64), np.nan)
    return np.asarray(col, dtype=np.float64)


def _i64(col: Any) -> np.ndarray:
    if isinstance(col, np.ma.MaskedArray):
        if np.ma.is_masked(col):
            raise ValueError("unexpected NULL in an integer key column")
        col = col.data
    return np.asarray(col, dtype=np.int64)


def _i64_nullable(col: Any) -> tuple[np.ndarray, np.ndarray]:
    """DuckDB integer/epoch column to ``(int64, valid_mask)`` without aborting on SQL NULL."""
    if isinstance(col, np.ma.MaskedArray):
        mask = np.ma.getmaskarray(col)
        valid = ~np.asarray(mask, dtype=bool)
        data = np.ma.filled(col, 0).astype(np.int64, copy=False)
        return data, valid
    arr = np.asarray(col)
    if np.issubdtype(arr.dtype, np.floating):
        valid = np.isfinite(arr)
        data = np.where(valid, arr, 0.0).astype(np.int64)
        return data, valid
    return arr.astype(np.int64, copy=False), np.ones(arr.shape, dtype=bool)


# ---------------------------------------------------------------------------
# Master index, session clock and calendar rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MasterIndex:
    """Sessions (epoch days) and tickers every block is aligned to."""

    session_epochs: np.ndarray
    tickers: np.ndarray

    @property
    def session_dates(self) -> list[str]:
        return [_iso(d) for d in self.session_epochs]

    def year_slices(self) -> dict[int, tuple[int, int]]:
        years = self.session_epochs.astype("datetime64[D]").astype("datetime64[Y]").astype(int)
        years = years + 1970
        out: dict[int, tuple[int, int]] = {}
        for yr in np.unique(years):
            idx = np.flatnonzero(years == yr)
            out[int(yr)] = (int(idx[0]), int(idx[-1]) + 1)
        return out


def load_master_index(path: Path) -> MasterIndex:
    """Load and validate the (sessions, tickers) grid; fails on any session >= 2024-01-01.

    ``path`` is either a ``universe_index_{MKT}.npz`` or a panel directory holding the canonical
    ``session_epochs.npy`` and ``tickers.json``.
    """
    path = Path(path)
    dates = None
    if path.is_dir():
        epochs = np.asarray(
            np.load(path / "session_epochs.npy", allow_pickle=False), dtype=np.int64
        )
        tickers = np.array(
            [str(t) for t in json.loads((path / "tickers.json").read_text(encoding="utf-8"))]
        )
    else:
        with np.load(path, allow_pickle=False) as z:
            epochs = np.asarray(z["session_epochs"], dtype=np.int64)
            tickers = np.asarray(z["tickers"]).astype(str)
            if "session_dates" in z.files:
                dates = np.asarray(z["session_dates"]).astype(str)
    if epochs.ndim != 1 or epochs.size == 0 or tickers.ndim != 1 or tickers.size == 0:
        raise ValueError(f"empty or malformed master index: {path}")
    if int(epochs.max()) >= SEAL_EPOCH_DAY:
        raise ValueError(
            f"2024 SEAL VIOLATION: master index holds session {_iso(int(epochs.max()))} "
            f">= {SEAL_DATE} ({path})"
        )
    if np.any(np.diff(epochs) <= 0):
        raise ValueError(f"master sessions are not strictly increasing: {path}")
    if np.any((epochs + 3) % 7 > 4):
        raise ValueError(f"master index holds weekend sessions: {path}")
    if len(set(tickers.tolist())) != len(tickers):
        raise ValueError(f"master index holds duplicated tickers: {path}")
    if dates is not None and dates.tolist() != [_iso(d) for d in epochs]:
        raise ValueError(f"session_dates and session_epochs disagree: {path}")
    return MasterIndex(session_epochs=epochs, tickers=tickers)


def session_epochs_sha256(session_epochs: np.ndarray) -> str:
    """SHA-256 of the sessions as little-endian int64 bytes (rule of the v13 feature blocks)."""
    return hashlib.sha256(np.asarray(session_epochs).astype("<i8").tobytes()).hexdigest()


def tickers_sha256(tickers: Sequence[str]) -> str:
    """SHA-256 of ``json.dumps(list_of_tickers)``: the bytes of the canonical ``tickers.json``."""
    return hashlib.sha256(json.dumps([str(t) for t in tickers]).encode("utf-8")).hexdigest()


def _check_canonical_grid(cfg: MaterializeConfig, index: MasterIndex) -> dict[str, Any]:
    """Compare the block grid with the canonical panel grid; raises on any difference."""
    info: dict[str, Any] = dict(dir=None, checked=False, matches=None)
    if cfg.grid_dir is None:
        return info
    info["dir"] = str(cfg.grid_dir)
    epochs_file, tickers_file = cfg.grid_dir / "session_epochs.npy", cfg.grid_dir / "tickers.json"
    if not epochs_file.exists() or not tickers_file.exists():
        return info
    grid = load_master_index(cfg.grid_dir)
    same = np.array_equal(grid.session_epochs, index.session_epochs) and (
        grid.tickers.tolist() == index.tickers.tolist()
    )
    if not same:
        raise ValueError(
            f"canonical grid mismatch: {cfg.grid_dir} does not hold the same sessions and the "
            f"same ticker order as {cfg.index_path}"
        )
    info.update(
        checked=True,
        matches=True,
        session_epochs_file_sha256=sha256_file(epochs_file),
        tickers_file_sha256=sha256_file(tickers_file),
    )
    return info


def _utc_offset_minutes(market: str, epoch_days: np.ndarray) -> np.ndarray:
    """Exchange UTC offset (minutes) at local noon of each date; constant over a session."""
    tz = ZoneInfo(_TZ_NAME[market])
    uniq, inverse = np.unique(np.asarray(epoch_days, dtype=np.int64), return_inverse=True)
    offs = np.empty(len(uniq), dtype=np.int64)
    for i, d in enumerate(uniq):
        off = datetime.combine(_EPOCH + timedelta(days=int(d)), dtime(12), tz).utcoffset()
        if off is None:
            raise ValueError(f"no UTC offset for {market} on {_iso(int(d))}")
        offs[i] = int(off.total_seconds() // 60)
    return offs[inverse]


def _last_regular_minute(market: str, epoch_days: np.ndarray) -> np.ndarray:
    days = np.asarray(epoch_days, dtype=np.int64)
    if market == "CN":
        return np.full(days.shape, _CN_PM[1], dtype=np.int64)
    early = np.isin(days, _US_EARLY_CLOSE_EPOCHS)
    return np.where(early, _US_EARLY_LAST_MINUTE, _US_LAST_MINUTE).astype(np.int64)


def _classify_clock(
    market: str,
    epoch_minute_utc: np.ndarray,
    session_epoch_day: np.ndarray,
    utc_offset: np.ndarray,
    last_minute: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(minute_local, mismatch, outside_hours, after_close)`` for each stamp."""
    local = np.asarray(epoch_minute_utc, dtype=np.int64) + utc_offset
    day = local // 1440
    minute = local - day * 1440
    mismatch = day != session_epoch_day
    if market == "CN":
        in_hours = ((minute >= _CN_AM[0]) & (minute <= _CN_AM[1])) | (
            (minute >= _CN_PM[0]) & (minute <= _CN_PM[1])
        )
    elif market == "US":
        in_hours = (minute >= _US_OPEN_MINUTE) & (minute <= _US_LAST_MINUTE)
    else:
        raise ValueError(f"unsupported market: {market}")
    outside = ~mismatch & ~in_hours
    after_close = ~mismatch & in_hours & (minute > last_minute)
    return minute, mismatch, outside, after_close


def regular_bar_mask(
    market: str, epoch_minute_utc: np.ndarray, session_epoch_day: np.ndarray
) -> np.ndarray:
    """True where a bar stamped ``epoch_minute_utc`` belongs to the closed regular session.

    The stamp is converted to the exchange-local clock; the local date must equal the session
    date and the minute must lie inside regular hours (US: bar-start stamps 09:30..15:59 ET, or
    ..12:59 on early closes; CN: bar-end stamps 09:30..11:30 and 13:00..15:00 Shanghai).
    """
    mkt = market.strip().upper()
    days = np.asarray(session_epoch_day, dtype=np.int64)
    _, mismatch, outside, after = _classify_clock(
        mkt,
        epoch_minute_utc,
        days,
        _utc_offset_minutes(mkt, days),
        _last_regular_minute(mkt, days),
    )
    return ~(mismatch | outside | after)


def _rth_minute_index(market: str, minute_local: np.ndarray) -> np.ndarray:
    """Harvester ``rth_minute_idx`` of a regular-hours local minute."""
    if market == "US":
        return minute_local - _US_OPEN_MINUTE
    am = minute_local <= _CN_AM[1]
    return np.where(
        am,
        np.clip(minute_local - 571, 0, 119),
        120 + np.clip(minute_local - 781, 0, 119),
    )


def period_available_epoch(tf: str, last_epoch_day: np.ndarray) -> np.ndarray:
    """Epoch day from which a weekly/monthly/yearly bar may be used.

    It is the last Monday-Friday date of the ISO week, calendar month or calendar year that
    contains the bar. A session ``t`` may use the bar iff ``date(t) >= available``: a pure
    function of the session date, so no knowledge of later trading (or of its absence) leaks.
    """
    d = np.asarray(last_epoch_day, dtype=np.int64)
    wd = (d + 3) % 7  # 1970-01-01 was a Thursday; Monday == 0
    if np.any(wd > 4):
        raise ValueError(f"{tf} bar dated on a weekend")
    if tf == "1w":
        return d - wd + 4
    if tf not in ("1mo", "1y"):
        raise ValueError(f"not a calendar-period timeframe: {tf}")
    unit = "M" if tf == "1mo" else "Y"
    days = d.astype("datetime64[D]")
    end = (days.astype(f"datetime64[{unit}]") + np.timedelta64(1, unit)).astype(
        "datetime64[D]"
    ) - np.timedelta64(1, "D")
    end_i = end.astype(np.int64)
    return end_i - np.maximum((end_i + 3) % 7 - 4, 0)


# ---------------------------------------------------------------------------
# Numerical kernels (operation-for-operation replicas of the v11 reference builder)
# ---------------------------------------------------------------------------


def _safe_clip(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Reference ``_safe_clip``: non-finite -> 0, otherwise clip to ``[lo, hi]``."""
    arr = np.asarray(x, dtype=np.float64)
    return np.where(np.isfinite(arr), np.clip(arr, lo, hi), 0.0)


def _optional(x: np.ndarray | None, n: int) -> np.ndarray:
    """Optional reference argument as an array; NaN stands for ``None``."""
    if x is None:
        return np.full(n, np.nan)
    return np.asarray(x, dtype=np.float64)


def _microstructure_block(
    tf: str,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    rv: np.ndarray | None,
    *,
    n_bars: np.ndarray | float,
    bipower_var: np.ndarray | None = None,
    realized_var: np.ndarray | None = None,
    vwap: np.ndarray | None = None,
    cs_roll_spread: np.ndarray | None = None,
    vpin_val: np.ndarray | None = None,
    vr_hurst: np.ndarray | None = None,
    downside_sv: np.ndarray | None = None,
    trailing_dd: np.ndarray | None = None,
    sub_entropy: np.ndarray | None = None,
    yz_vol_override: np.ndarray | None = None,
) -> np.ndarray:
    """Row-wise ``_compute_microstructure_16``; returns float32 ``[G, 16]`` with channel 15 = 0."""
    eps = 1e-8
    open_p = np.asarray(open_p, dtype=np.float64)
    high_p = np.asarray(high_p, dtype=np.float64)
    low_p = np.asarray(low_p, dtype=np.float64)
    close_p = np.asarray(close_p, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    g = close_p.shape[0]
    with np.errstate(all="ignore"):
        o = np.maximum(np.where(np.isfinite(open_p) & (open_p > 0.0), open_p, close_p), eps)
        c = np.maximum(np.where(np.isfinite(close_p) & (close_p > 0.0), close_p, o), eps)
        h = np.where(np.isfinite(high_p) & (high_p > 0.0), high_p, np.maximum(o, c))
        h = np.maximum(np.maximum(h, o), c)
        lo = np.where(np.isfinite(low_p) & (low_p > 0.0), low_p, np.minimum(o, c))
        lo = np.maximum(np.minimum(np.minimum(lo, o), c), eps)
        v = np.maximum(np.where(np.isfinite(volume) & (volume > 0.0), volume, 0.0), 0.0)

        co_log = np.log(c / o)
        log_ret = _safe_clip(co_log, -5.0, 5.0)
        hl_log = np.log(h / lo)

        park_vol = _safe_clip(
            np.sqrt(np.maximum((hl_log * hl_log) / _PARKINSON_DENOM, 0.0)), 0.0, 5.0
        )
        gk_var = np.maximum(0.5 * hl_log * hl_log - _GK_COEF * co_log * co_log, 0.0)
        gk_vol = _safe_clip(np.sqrt(gk_var), 0.0, 5.0)
        rs_var = np.maximum(np.log(h / c) * np.log(h / o) + np.log(lo / c) * np.log(lo / o), 0.0)
        yz = _optional(yz_vol_override, g)
        rs_yz_vol = _safe_clip(np.where(np.isfinite(yz), yz, np.sqrt(rs_var)), 0.0, 5.0)
        rv_a = _optional(rv, g)
        rv_clean = _safe_clip(np.where(np.isfinite(rv_a) & (rv_a >= 0.0), rv_a, gk_vol), 0.0, 5.0)

        dollar_vol = np.maximum(c * v, 1.0)
        amihud = _safe_clip(np.log1p(np.abs(log_ret) * 1.0e6 / dollar_vol), 0.0, 12.0)

        cs = _optional(cs_roll_spread, g)
        spread_est = np.where(
            np.isfinite(cs), _safe_clip(cs, 0.0, 1.0), _safe_clip(hl_log * 0.25, 0.0, 1.0)
        )

        ret_sign = np.where(log_ret >= 0.0, 1.0, -1.0)
        rvar = _optional(realized_var, g)
        bvar = _optional(bipower_var, g)
        use_bns = np.isfinite(rvar) & np.isfinite(bvar) & (rvar > 1e-12)
        j_bns = _safe_clip((rvar - bvar) / (rvar + 1e-12), 0.0, 1.0)
        bv_bns = _safe_clip(np.sqrt(np.maximum(bvar, 0.0)), 0.0, 5.0)
        j_alt = _safe_clip(1.0 - np.abs(co_log) / np.maximum(hl_log, 1e-6), 0.0, 1.0)
        bv_alt = _safe_clip(rv_clean * np.sqrt(np.maximum(1.0 - j_alt, 0.0)), 0.0, 5.0)
        j_mag = np.where(use_bns, j_bns, j_alt)
        bv_vol = np.where(use_bns, bv_bns, bv_alt)
        signed_jump = ret_sign * j_mag

        span = np.maximum(h - lo, eps * c)
        clv = ((c - lo) - (h - c)) / span
        vp = _optional(vpin_val, g)
        vpin_clean = np.where(
            np.isfinite(vp), _safe_clip(vp, 0.0, 1.0), _safe_clip(np.abs(clv), 0.0, 1.0)
        )
        vw = _optional(vwap, g)
        use_vwap = np.isfinite(vw) & (vw > 0.0)
        vwap_imb = _safe_clip((c - vw) / span, -2.0, 2.0)
        need = np.flatnonzero(~use_vwap)
        if need.size:
            th = _tanh_libm(np.log1p(v[need]) * 0.1).astype(np.float64)
            vwap_imb[need] = _safe_clip(clv[need] * th, -2.0, 2.0)

        vr = _optional(vr_hurst, g)
        vr_clean = np.where(np.isfinite(vr), _safe_clip(vr, -1.0, 2.0), 0.0)
        dsv = _optional(downside_sv, g)
        dsv_clean = np.where(
            np.isfinite(dsv),
            _safe_clip(dsv, 0.0, 5.0),
            _safe_clip(np.maximum(-log_ret, 0.0), 0.0, 5.0),
        )
        dd = _optional(trailing_dd, g)
        dd_clean = np.where(
            np.isfinite(dd),
            _safe_clip(dd, 0.0, 1.0),
            _safe_clip((h - c) / np.maximum(h, eps), 0.0, 1.0),
        )

        nb_in = np.broadcast_to(np.asarray(n_bars, dtype=np.float64), (g,))
        nb = np.maximum(np.where(np.isfinite(nb_in) & (nb_in > 0.0), nb_in, 1.0), 1.0)
        comp = _safe_clip(
            np.log1p(nb) / max(math.log1p(EXPECTED_BARS_PER_TF.get(tf, 1.0)), 1e-6), 0.0, 1.0
        )
        ent = _optional(sub_entropy, g)
        comp_ent = np.where(np.isfinite(ent), _safe_clip(0.5 * comp + 0.5 * ent, 0.0, 1.0), comp)

    out = np.zeros((g, N_FEATURES), dtype=np.float64)
    for k, col in enumerate(
        (
            log_ret,
            rv_clean,
            park_vol,
            gk_vol,
            rs_yz_vol,
            amihud,
            spread_est,
            signed_jump,
            bv_vol,
            vpin_clean,
            vwap_imb,
            vr_clean,
            dsv_clean,
            dd_clean,
            comp_ent,
        )
    ):
        out[:, k] = col
    return out.astype(np.float32)


def _corwin_schultz_rows(highs: np.ndarray, lows: np.ndarray) -> np.ndarray:
    """Row-wise ``_corwin_schultz_spread_from_series`` for ``[G, n >= 2]`` arrays."""
    eps = 1e-8
    h = np.maximum(highs, eps)
    lo = np.maximum(np.minimum(lows, h), eps)
    ln_hl_sq = np.log(h / lo) ** 2
    beta = ln_hl_sq[:, :-1] + ln_hl_sq[:, 1:]
    h2 = np.maximum(h[:, :-1], h[:, 1:])
    l2 = np.minimum(lo[:, :-1], lo[:, 1:])
    gamma = np.log(h2 / np.maximum(l2, eps)) ** 2
    alpha = (np.sqrt(np.maximum(2.0 * beta, 0.0)) - np.sqrt(np.maximum(beta, 0.0))) / _CS_DENOM
    alpha = alpha - np.sqrt(np.maximum(gamma / _CS_DENOM, 0.0))
    alpha = np.clip(alpha, 0.0, 2.0)
    e_alpha = np.exp(alpha)
    spread = 2.0 * (e_alpha - 1.0) / (1.0 + e_alpha)
    return _safe_clip(spread.mean(axis=1), 0.0, 1.0)


def _roll_rows(log_rets: np.ndarray) -> np.ndarray:
    """Row-wise ``_roll_spread_from_returns`` for ``[G, m >= 3]`` returns."""
    a = log_rets[:, :-1]
    b = log_rets[:, 1:]
    r0 = a - a.mean(axis=1)[:, None]
    r1 = b - b.mean(axis=1)[:, None]
    cov1 = (r0 * r1).mean(axis=1)
    return _safe_clip(2.0 * np.sqrt(np.maximum(-cov1, 0.0)), 0.0, 1.0)


def _variance_ratio_rows(log_rets: np.ndarray) -> np.ndarray:
    """Row-wise ``_lo_mackinlay_vr_centered`` for ``[G, m >= 4]`` returns."""
    g, m = log_rets.shape
    q = min(4, max(2, m // 2))
    v1 = log_rets.var(axis=1)
    cs = np.concatenate((np.zeros((g, 1)), np.cumsum(log_rets, axis=1)), axis=1)
    rq = cs[:, q:] - cs[:, :-q]
    vq = rq.var(axis=1)
    vr = vq / (float(q) * v1 + 1e-12)
    return np.where(v1 <= 1e-12, 0.0, _safe_clip(vr - 1.0, -1.0, 2.0))


def _entropy_rows(log_rets: np.ndarray) -> np.ndarray:
    """Row-wise ``_shannon_return_entropy`` for ``[G, m >= 3]`` returns."""
    m = log_rets.shape[1]
    sd = log_rets.std(axis=1)
    live = sd > 1e-12
    z = log_rets / np.where(live, sd, 1.0)[:, None]
    c1 = (z < -1.5).sum(axis=1)
    c2 = (z < -0.4).sum(axis=1)
    c3 = (z < 0.4).sum(axis=1)
    c4 = (z < 1.5).sum(axis=1)
    counts = np.stack((c1, c2 - c1, c3 - c2, c4 - c3, m - c4), axis=1).astype(np.float64)
    probs = counts / max(float(m), 1.0)
    terms = np.where(probs > 0.0, probs * np.log(np.where(probs > 0.0, probs, 1.0)), 0.0)
    ent = -terms.sum(axis=1)
    return np.where(live, _safe_clip(ent / math.log(5.0), 0.0, 1.0), 0.0)


def _aggregate_batch(
    tf: str,
    o: np.ndarray,
    h: np.ndarray,
    lo: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
    w: np.ndarray | None,
) -> np.ndarray:
    """``_aggregate_intraday_session_bars`` for ``G`` sessions of exactly ``n`` valid bars each."""
    g, n = c.shape
    with np.errstate(all="ignore"):
        tot_vol = v.sum(axis=1)
        px = c if w is None else np.where(np.isfinite(w) & (w > 0.0), w, c)
        w_v = np.maximum(v, 1.0)
        sess_vwap = (px * w_v).sum(axis=1) / np.maximum(w_v.sum(axis=1), 1e-8)
        cm = np.maximum(c, 1e-8)
        om = np.maximum(o, 1e-8)
        bar_co = np.log(cm / om)
        if n >= 2:
            log_rets = np.log(cm[:, 1:] / cm[:, :-1])
            rv_var = (log_rets * log_rets).sum(axis=1)
            if n >= 3:
                bv_var = _HALF_PI * (np.abs(log_rets[:, 1:]) * np.abs(log_rets[:, :-1])).sum(axis=1)
            else:
                bv_var = rv_var
            rv = np.sqrt(np.maximum(rv_var, 0.0))
            dsv = np.sqrt((np.minimum(log_rets, 0.0) ** 2).mean(axis=1))
            cs_sp = _corwin_schultz_rows(h, lo)
            if n >= 4:
                roll_sp = _roll_rows(log_rets)
                spread = np.where(roll_sp > 0.0, 0.5 * (cs_sp + roll_sp), cs_sp)
                ent = _entropy_rows(log_rets)
            else:
                spread = cs_sp
                ent = np.full(g, 0.5)
            vr = _variance_ratio_rows(log_rets) if n >= 5 else np.zeros(g)
            gaps = np.log(om[:, 1:] / cm[:, :-1])
            h_s = np.maximum(h, np.maximum(o, c))
            l_s = np.maximum(np.minimum(lo, np.minimum(o, c)), 1e-8)
            rs_bars = np.maximum(
                np.log(h_s / cm) * np.log(h_s / om) + np.log(l_s / cm) * np.log(l_s / om), 0.0
            )
            k_yz = 0.34 / (1.34 + float(n + 1) / max(float(n - 1), 1.0))
            yz_var = (
                gaps.var(axis=1) + k_yz * bar_co.var(axis=1) + (1.0 - k_yz) * rs_bars.mean(axis=1)
            )
            yz_vol = np.sqrt(np.maximum(yz_var * float(n), 0.0))
        else:
            rv_var = bv_var = rv = spread = yz_vol = None
            dsv = np.maximum(-bar_co[:, 0], 0.0)
            vr = np.zeros(g)
            ent = np.full(g, 0.5)

        bar_span = np.maximum(h - lo, 1e-8 * c)
        bar_clv = np.clip(((c - lo) - (h - c)) / bar_span, -1.0, 1.0)
        vpin = (np.abs(bar_clv) * v).sum(axis=1) / np.maximum(tot_vol, 1e-8)
        run_peak = h.max(axis=1)
        trailing_dd = np.maximum((run_peak - c[:, -1]) / np.maximum(run_peak, 1e-8), 0.0)

    return _microstructure_block(
        tf,
        o[:, 0],
        run_peak,
        lo.min(axis=1),
        c[:, -1],
        tot_vol,
        rv,
        n_bars=float(n),
        bipower_var=bv_var,
        realized_var=rv_var,
        vwap=sess_vwap,
        cs_roll_spread=spread,
        vpin_val=vpin,
        vr_hurst=vr,
        downside_sv=dsv,
        trailing_dd=trailing_dd,
        sub_entropy=ent,
        yz_vol_override=yz_vol,
    )


def aggregate_intraday_groups(
    tf: str,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray | None = None,
) -> np.ndarray:
    """Session features for consecutive bar groups; returns float32 ``[G, 16]``.

    ``counts[g]`` bars of group ``g`` are stored consecutively and in chronological order. Every
    bar must be valid (finite, positive OHLC; finite, non-negative volume). Groups are batched by
    bar count so each batch is a dense ``[G_n, n]`` array reduced along its last axis, which
    reproduces the 1-D NumPy reductions of the reference bit for bit.
    """
    counts = np.asarray(counts, dtype=np.int64)
    n_groups = counts.shape[0]
    out = np.zeros((n_groups, N_FEATURES), dtype=np.float32)
    if n_groups == 0:
        return out
    if np.any(counts < 1):
        raise ValueError("every group needs at least one bar")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    cols = [np.ascontiguousarray(x, dtype=np.float64) for x in (open_p, high_p, low_p, close_p)]
    vol = np.ascontiguousarray(volume, dtype=np.float64)
    vw = None if vwap is None else np.ascontiguousarray(vwap, dtype=np.float64)
    if int(counts.sum()) != cols[3].shape[0]:
        raise ValueError("counts do not add up to the number of bars")
    for n in np.unique(counts):
        n_i = int(n)
        sel = np.flatnonzero(counts == n)
        step = max(1, _BATCH_ELEMENTS // n_i)
        offs = np.arange(n_i, dtype=np.int64)[None, :]
        for b0 in range(0, sel.shape[0], step):
            grp = sel[b0 : b0 + step]
            idx = starts[grp][:, None] + offs
            out[grp] = _aggregate_batch(
                tf,
                cols[0][idx],
                cols[1][idx],
                cols[2][idx],
                cols[3][idx],
                vol[idx],
                None if vw is None else vw[idx],
            )
    return out


def daily_features(
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    rv_5m: np.ndarray,
    vwap: np.ndarray,
) -> np.ndarray:
    """Daily-bar channels (reference ``1d`` branch); NaN in ``rv_5m``/``vwap`` means missing."""
    return _microstructure_block(
        "1d", open_p, high_p, low_p, close_p, volume, rv_5m, n_bars=1.0, vwap=vwap
    )


def macro_bar_features(
    tf: str,
    ticker_idx: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    realized_vol: np.ndarray,
    realized_var: np.ndarray | None,
    bipower_var: np.ndarray | None,
    n_trading_days: np.ndarray,
) -> np.ndarray:
    """Channels of every weekly/monthly/yearly bar given its own <= 3 previous bars.

    Rows must be sorted by ``(ticker_idx, period)``. Row ``j`` is what a session sees while bar
    ``j`` is the latest usable bar of its ticker (reference macro branch: Corwin-Schultz and
    drawdown over the last four closed bars).
    """
    tix = np.asarray(ticker_idx)
    high = np.asarray(high_p, dtype=np.float64)
    low = np.asarray(low_p, dtype=np.float64)
    close = np.asarray(close_p, dtype=np.float64)
    n_rows = close.shape[0]
    if n_rows == 0:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    rows = np.arange(n_rows, dtype=np.int64)
    first = np.ones(n_rows, dtype=bool)
    first[1:] = tix[1:] != tix[:-1]
    run_start = np.maximum.accumulate(np.where(first, rows, 0))
    n_hist = np.minimum(rows - run_start, 3) + 1
    cs = np.full(n_rows, np.nan)
    peak = np.empty(n_rows, dtype=np.float64)
    for nh in (1, 2, 3, 4):
        sel = np.flatnonzero(n_hist == nh)
        if sel.size == 0:
            continue
        idx = sel[:, None] + np.arange(1 - nh, 1, dtype=np.int64)[None, :]
        peak[sel] = high[idx].max(axis=1)
        if nh >= 2:
            cs[sel] = _corwin_schultz_rows(high[idx], low[idx])
    trailing_dd = np.maximum((peak - close) / np.maximum(peak, 1e-8), 0.0)
    return _microstructure_block(
        tf,
        open_p,
        high,
        low,
        close,
        volume,
        realized_vol,
        n_bars=n_trading_days,
        bipower_var=bipower_var,
        realized_var=realized_var,
        cs_roll_spread=cs,
        trailing_dd=trailing_dd,
    )


def apply_cross_scale(
    tf: str,
    feats: np.ndarray,
    r_1d: np.ndarray,
    v_1d: np.ndarray,
    obs_1d: np.ndarray,
) -> None:
    """Fill channel 15 (and the macro Hurst proxy in channel 11) in place.

    ``r_1d``/``v_1d`` are the stored float32 daily channels 0/1 of the same (session, ticker); rows
    whose daily bar is unobserved keep both channels untouched, as in the reference.
    """
    sel = np.flatnonzero(np.asarray(obs_1d, dtype=bool))
    if sel.size == 0:
        return
    r1 = np.asarray(r_1d)[sel].astype(np.float64)
    v1 = np.maximum(np.asarray(v_1d)[sel].astype(np.float64), 1e-4)
    r_tf = feats[sel, 0].astype(np.float64)
    v_tf = np.maximum(feats[sel, 1].astype(np.float64), 1e-4)
    dir_align = np.sign(r_tf) * np.sign(r1)
    vol_ratio = _safe_clip(np.log(v_tf / v1), -3.0, 3.0)
    feats[sel, IDX_COHERENCE] = (dir_align * np.exp(-0.25 * np.abs(vol_ratio))).astype(np.float32)
    if tf in MACRO_TIMEFRAMES:
        hurst = _safe_clip(
            np.log(np.maximum(np.abs(r_tf) + v_tf, 1e-4) / v1) / math.log(EXPECTED_BARS_PER_TF[tf])
            - 0.5,
            -0.5,
            0.5,
        )
        empty = np.abs(feats[sel, IDX_VR_HURST].astype(np.float64)) < 1e-9
        feats[sel[empty], IDX_VR_HURST] = hurst[empty].astype(np.float32)


def rollup_minute_bars(
    market: str,
    tf: str,
    ticker_idx: np.ndarray,
    session_idx: np.ndarray,
    minute_local: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
) -> dict[str, np.ndarray]:
    """Harvester roll-up of regular 1m bars sorted by (ticker, session, time) into ``tf`` bars."""
    step = ROLLUP_STEP_MINUTES[tf]
    rth_idx = _rth_minute_index(market, np.asarray(minute_local, dtype=np.int64))
    if market == "CN" and tf == "4h":
        bucket = np.zeros_like(rth_idx)
    else:
        bucket = rth_idx // step
    n = bucket.shape[0]
    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        keys = ("open", "high", "low", "close", "volume", "vwap")
        out = {k: empty.copy() for k in keys}
        out.update(
            ticker_idx=np.zeros(0, dtype=np.int64),
            session_idx=np.zeros(0, dtype=np.int64),
            bar_idx=np.zeros(0, dtype=np.int64),
            n_bars_1m=np.zeros(0, dtype=np.int64),
        )
        return out
    ti = np.asarray(ticker_idx, dtype=np.int64)
    si = np.asarray(session_idx, dtype=np.int64)
    new = np.ones(n, dtype=bool)
    new[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1]) | (bucket[1:] != bucket[:-1])
    starts = np.flatnonzero(new)
    ends = np.concatenate((starts[1:], [n]))
    high = np.maximum.reduceat(np.asarray(high_p, dtype=np.float64), starts)
    low = np.minimum.reduceat(np.asarray(low_p, dtype=np.float64), starts)
    close = np.asarray(close_p, dtype=np.float64)[ends - 1]
    vol_1m = np.asarray(volume, dtype=np.float64)
    typical = (
        np.asarray(high_p, dtype=np.float64) + np.asarray(low_p, dtype=np.float64)
        + np.asarray(close_p, dtype=np.float64)
    ) / 3.0  # fmt: skip
    vol = np.add.reduceat(vol_1m, starts)
    pv = np.add.reduceat(typical * vol_1m, starts)
    vwap = np.where(vol > 0.0, pv / np.where(vol > 0.0, vol, 1.0), (high + low + close) / 3.0)
    return dict(
        ticker_idx=ti[starts],
        session_idx=si[starts],
        bar_idx=bucket[starts],
        open=np.asarray(open_p, dtype=np.float64)[starts],
        high=high,
        low=low,
        close=close,
        volume=vol,
        vwap=vwap,
        n_bars_1m=ends - starts,
    )


# ---------------------------------------------------------------------------
# Configuration, block files and progress
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaterializeConfig:
    """Inputs, output directory and resource budget of one market block."""

    market: str
    # {MKT}/{1m,5m,15m,30m,1h,4h,1d}/YYYY.parquet and {MKT}/{1mo,1y}/all_*.parquet live below.
    lake_root: Path
    weekly_path: Path  # {MKT}/precios_multiresolucion/1w/all_weeks.parquet of dataset A
    index_path: Path  # universe_index_{MKT}.npz, or a directory with the canonical grid files
    out_dir: Path  # .../blocks/{MKT}/intraday_10tf
    threads: int = 6  # total thread budget, shared by all workers
    workers: int = 1  # worker processes for intraday chunks
    memory_limit_gb: float = 16.0
    target_chunk_rows: int = 6_000_000
    # Optional canonical panel grid (session_epochs.npy + tickers.json) the block must equal.
    grid_dir: Path | None = None
    # V15 causal prefix intraday volume normalization (fixes :2603 afternoon-volume leak).
    # Default False preserves legacy v13 EOD reference parity tests; set True for causal V15!
    causal_prefix: bool = False

    def __post_init__(self) -> None:
        mkt = self.market.strip().upper()
        if mkt not in _TZ_NAME:
            raise ValueError(f"unsupported market: {self.market!r}")
        object.__setattr__(self, "market", mkt)
        for name in ("lake_root", "weekly_path", "index_path", "out_dir"):
            object.__setattr__(self, name, Path(getattr(self, name)).expanduser())
        if self.grid_dir is not None:
            object.__setattr__(self, "grid_dir", Path(self.grid_dir).expanduser())
        if self.threads < 1 or self.workers < 1 or self.workers > self.threads:
            raise ValueError("need 1 <= workers <= threads")

    def lake_file(self, tf: str, year: int) -> Path:
        if int(year) >= int(SEAL_DATE[:4]):
            raise ValueError(f"2024 SEAL VIOLATION: refusing to address {tf}/{year}.parquet")
        return self.lake_root / self.market / tf / f"{int(year)}.parquet"

    def macro_file(self, tf: str) -> Path:
        if tf == "1w":
            return self.weekly_path
        name = "all_months.parquet" if tf == "1mo" else "all_years.parquet"
        return self.lake_root / self.market / tf / name

    def as_payload(self) -> dict[str, Any]:
        return dict(
            market=self.market,
            lake_root=str(self.lake_root),
            weekly_path=str(self.weekly_path),
            index_path=str(self.index_path),
            out_dir=str(self.out_dir),
            threads=self.threads,
            workers=self.workers,
            memory_limit_gb=self.memory_limit_gb,
            target_chunk_rows=self.target_chunk_rows,
            grid_dir=None if self.grid_dir is None else str(self.grid_dir),
            causal_prefix=self.causal_prefix,
        )


@dataclass(frozen=True)
class Block:
    """Read-only view of a materialized block."""

    features: np.ndarray
    mask: np.ndarray
    session_epochs: np.ndarray
    tickers: np.ndarray
    progress: dict[str, Any]
    presence_i8: np.ndarray | None = None
    absent_reason_u8: np.ndarray | None = None


def _is_eod_only_legacy_block(out: Path) -> bool:
    manifest_p = out / "manifest.json"
    meta: dict[str, Any] = {}
    if manifest_p.is_file():
        meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    elif (out / "progress.json").is_file():
        meta = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    schema = str(meta.get("schema") or meta.get("schema_version") or "")
    block_name = str(meta.get("block") or "")
    causality_mode = str(meta.get("causality_mode") or "")
    return bool(
        meta.get("eod_only_legacy", False)
        or causality_mode == TRAJ_LEGACY_CAUSALITY_TAG
        or (
            (schema == TRAJ_SCHEMA_VERSION or block_name == TRAJ_BLOCK_NAME)
            and causality_mode != TRAJ_V15_CAUSALITY_TAG
        )
    )


def _is_v15_causal_traj_block(out: Path) -> bool:
    manifest_p = out / "manifest.json"
    meta: dict[str, Any] = {}
    if manifest_p.is_file():
        meta = json.loads(manifest_p.read_text(encoding="utf-8"))
    elif (out / "progress.json").is_file():
        meta = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    schema = str(meta.get("schema") or meta.get("schema_version") or "")
    block_name = str(meta.get("block") or "")
    causality_mode = str(meta.get("causality_mode") or "")
    return bool(
        schema == TRAJ_V15_SCHEMA_VERSION
        or block_name == TRAJ_V15_BLOCK_NAME
        or causality_mode == TRAJ_V15_CAUSALITY_TAG
    )


_MIN_VALID_CLOCK_NS: int = int(np.datetime64("1900-01-01T00:00:00", "ns").astype(np.int64))
_MAX_VALID_CLOCK_NS: int = (1 << 63) - 1


def _validate_strict_i64_clock(name: str, val: Any, out: Path) -> int:
    """Validate that a supplied nanosecond clock is a signed int64 in [1900-01-01Z, INT64_MAX]."""
    if isinstance(val, (bool, np.bool_, float, np.floating, np.timedelta64, np.datetime64)):
        raise RuntimeError(
            f"Refusing read of block at {out}: non-integer clock {name}={val!r} "
            f"(type={type(val).__name__}) (P1-8)."
        )
    if isinstance(val, np.unsignedinteger):
        raise RuntimeError(
            f"Refusing read of block at {out}: sentinel or out-of-range clock "
            f"(unsigned dtype={val.dtype} forbidden): {name}={val!r} (P1-8)."
        )
    if not isinstance(val, (int, np.signedinteger)):
        raise RuntimeError(
            f"Refusing read of block at {out}: invalid clock type for {name}={val!r} "
            f"(type={type(val).__name__}) (P1-8)."
        )
    ival = int(val)
    if ival < _MIN_VALID_CLOCK_NS or ival > _MAX_VALID_CLOCK_NS:
        raise RuntimeError(
            f"Refusing read of block at {out}: sentinel or out-of-range clock "
            f"{name}={ival} (allowed [{_MIN_VALID_CLOCK_NS}, {_MAX_VALID_CLOCK_NS}]) (P1-8)."
        )
    return ival


def assert_block_read_cutoff(
    out_dir: Path,
    *,
    decision_cutoff_ts_ns: int | None = None,
    session_close_ts_ns: int | None = None,
    v15_strict: bool = False,
    allow_eod_only_legacy: bool = False,
) -> None:
    """Enforce §12.5 read-time clock gate: fail closed on ``EOD_ONLY_LEGACY`` & sentinel clocks.

    Rejects reads whenever:
    - EITHER supplied clock is unsigned/non-integer OR out of signed int64 range
      ``[1900-01-01T00:00:00Z, INT64_MAX]`` (including ``INT64_MIN`` & ``UINT64_MAX``, P1-8), OR
    - ``v15_strict=True`` and ``not allow_eod_only_legacy`` on a legacy block, OR
    - ``v15_strict=True`` and ``allow_eod_only_legacy=True`` with EITHER clock omitted (P1-8), OR
    - only one of ``decision_cutoff_ts_ns`` / ``session_close_ts_ns`` is passed on a legacy block,
    - OR ``decision_cutoff_ts_ns < session_close_ts_ns`` (intraday read before session close).
    """
    out = Path(out_dir)
    dec_ns = (
        _validate_strict_i64_clock("decision_cutoff_ts_ns", decision_cutoff_ts_ns, out)
        if decision_cutoff_ts_ns is not None
        else None
    )
    cls_ns = (
        _validate_strict_i64_clock("session_close_ts_ns", session_close_ts_ns, out)
        if session_close_ts_ns is not None
        else None
    )
    if not _is_eod_only_legacy_block(out):
        return
    if v15_strict and not allow_eod_only_legacy:
        raise RuntimeError(
            f"Refusing V15 read of {TRAJ_LEGACY_CAUSALITY_TAG} block at {out}: "
            f"strict V15 mode forbids legacy trajectory blocks (materialize "
            f"{TRAJ_V15_BLOCK_NAME} with causal_prefix=True, or pass "
            f"allow_eod_only_legacy=True with post-close clocks)."
        )
    if v15_strict and (dec_ns is None or cls_ns is None):
        raise RuntimeError(
            f"Refusing V15 read of {TRAJ_LEGACY_CAUSALITY_TAG} block at {out}: "
            "allow_eod_only_legacy=True STILL requires BOTH decision_cutoff_ts_ns and "
            "session_close_ts_ns to prove a post-close read (P1-8)."
        )
    if (dec_ns is None) != (cls_ns is None):
        raise RuntimeError(
            f"Refusing read of {TRAJ_LEGACY_CAUSALITY_TAG} block at {out}: "
            f"incomplete clock pair (decision_cutoff_ts_ns={decision_cutoff_ts_ns}, "
            f"session_close_ts_ns={session_close_ts_ns})."
        )
    if dec_ns is not None and cls_ns is not None and dec_ns < cls_ns:
        raise RuntimeError(
            f"Refusing intraday read of {TRAJ_LEGACY_CAUSALITY_TAG} block at {out}: "
            f"decision_cutoff_ts_ns={dec_ns} < "
            f"session_close_ts_ns={cls_ns}. Materialize "
            f"{TRAJ_V15_BLOCK_NAME} (causal_prefix=True) for intraday decisions!"
        )


def open_block(
    out_dir: Path,
    *,
    decision_cutoff_ts_ns: int | None = None,
    session_close_ts_ns: int | None = None,
    v15_strict: bool = False,
    allow_eod_only_legacy: bool = False,
) -> Block:
    out = Path(out_dir)
    if v15_strict or decision_cutoff_ts_ns is not None or session_close_ts_ns is not None:
        assert_block_read_cutoff(
            out,
            decision_cutoff_ts_ns=decision_cutoff_ts_ns,
            session_close_ts_ns=session_close_ts_ns,
            v15_strict=v15_strict,
            allow_eod_only_legacy=allow_eod_only_legacy,
        )
    with np.load(out / "axes.npz", allow_pickle=False) as z:
        epochs = np.asarray(z["session_epochs"], dtype=np.int64)
        tickers = np.asarray(z["tickers"]).astype(str)
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    features = np.load(out / "features.npy", mmap_mode="r")
    mask = np.load(out / "mask.npy", mmap_mode="r")
    pres_p = out / "presence_i8.npy"
    reas_p = out / "absent_reason_u8.npy"
    is_v15_traj = _is_v15_causal_traj_block(out)
    if v15_strict and is_v15_traj:
        # P1-8: V15 causal trajectory blocks MUST fail closed if either status sidecar is missing!
        if not pres_p.is_file():
            raise FileNotFoundError(
                f"V15 causal trajectory block at {out} is missing required sidecar "
                "'presence_i8.npy'"
            )
        if not reas_p.is_file():
            raise FileNotFoundError(
                f"V15 causal trajectory block at {out} is missing required sidecar "
                "'absent_reason_u8.npy'"
            )
    pres_arr = np.load(pres_p, mmap_mode="r") if pres_p.is_file() else None
    reas_arr = np.load(reas_p, mmap_mode="r") if reas_p.is_file() else None
    if v15_strict and is_v15_traj:
        assert pres_arr is not None and reas_arr is not None
        if pres_arr.shape != features.shape or pres_arr.dtype != np.int8:
            raise ValueError(
                f"{pres_p} has shape/dtype {pres_arr.shape}/{pres_arr.dtype}, "
                f"expected {features.shape}/int8"
            )
        if reas_arr.shape != features.shape or reas_arr.dtype != np.uint8:
            raise ValueError(
                f"{reas_p} has shape/dtype {reas_arr.shape}/{reas_arr.dtype}, "
                f"expected {features.shape}/uint8"
            )
        # 2A-P1-1 (P0): Fail closed if ANY completed trajectory unit lacks v2 TOD ring causality,
        # OR if ANY non-v2 year (e.g. transitioned to missing_input/empty_input/pending) still
        # contains non-zero observed bytes in mask.npy or features.npy!
        units_map = progress.get("units", {})
        if isinstance(units_map, dict):
            stale_units = [
                ukey
                for ukey, uval in sorted(units_map.items())
                if isinstance(uval, dict)
                and uval.get("status") == "done"
                and (
                    int(uval.get("tod_ring_causality_v", 0)) < TRAJ_V15_TOD_CAUSALITY_V
                    or (
                        int(uval.get("stats", {}).get("observed_slices", 0))
                        if isinstance(uval.get("stats"), dict)
                        else 0
                    )
                    <= 0
                )
            ]
            if stale_units:
                raise RuntimeError(
                    f"Refusing strict V15 read of block at {out}: completed units {stale_units} "
                    f"have tod_ring_causality_v < {TRAJ_V15_TOD_CAUSALITY_V} or "
                    "observed_slices <= 0 (2A-P1-1 / 3A-P1-1); "
                    "rebuild stale years cleanly before reading."
                )
            # Check year slices of all non-v2 units for residual stale bytes
            epoch0 = date(1970, 1, 1)
            yr_of_ep = np.array(
                [(epoch0 + timedelta(days=int(d))).year for d in epochs], dtype=np.int64
            )
            for yr_val in sorted({int(y) for y in yr_of_ep.tolist()}):
                uval = units_map.get(f"traj/{yr_val}", {})
                # 3A-P1-1: Strict opener ALSO requires observed_slices > 0 on v2 "done" units!
                obs_slices_u = (
                    int(uval.get("stats", {}).get("observed_slices", 0))
                    if isinstance(uval, dict) and isinstance(uval.get("stats"), dict)
                    else 0
                )
                is_v2_done = (
                    isinstance(uval, dict)
                    and uval.get("status") == "done"
                    and int(uval.get("tod_ring_causality_v", 0)) >= TRAJ_V15_TOD_CAUSALITY_V
                    and obs_slices_u > 0
                )
                if not is_v2_done:
                    idx_yr = np.flatnonzero(yr_of_ep == yr_val)
                    if idx_yr.size > 0:
                        t0_y, t1_y = int(idx_yr[0]), int(idx_yr[-1]) + 1
                        # 2A-P1-1: Inspect features, mask, AND presence_i8/absent_reason_u8
                        # sidecars so residual FRESH/OK cells on a missing_input/non-v2 year fail!
                        has_stale_feat_mask = bool(np.any(mask[t0_y:t1_y] != 0)) or bool(
                            np.any(features[t0_y:t1_y] != 0.0)
                        )
                        has_stale_sidecar = (
                            pres_arr is not None and bool(np.any(pres_arr[t0_y:t1_y] != 0))
                        ) or (reas_arr is not None and bool(np.any(reas_arr[t0_y:t1_y] != 8)))
                        if has_stale_feat_mask or has_stale_sidecar:
                            raise RuntimeError(
                                f"Refusing strict V15 read of block at {out}: non-v2 year "
                                f"traj/{yr_val} (status={uval.get('status')!r}, "
                                f"observed_slices={obs_slices_u}) contains stale non-zero "
                                "feature/mask or non-(STALE_PIT=0, DATA_MISSING=8) sidecar bytes "
                                "(2A-P1-1 / 3A-P1-1)!"
                            )
    return Block(
        features=features,
        mask=mask,
        session_epochs=epochs,
        tickers=tickers,
        progress=progress,
        presence_i8=pres_arr,
        absent_reason_u8=reas_arr,
    )


def open_block_v15(
    out_dir: Path,
    *,
    decision_cutoff_ts_ns: int | None = None,
    session_close_ts_ns: int | None = None,
    allow_eod_only_legacy: bool = False,
) -> Block:
    """Strict V15 block opener: fails closed on ``EOD_ONLY_LEGACY`` & missing V15 sidecars."""
    return open_block(
        out_dir,
        decision_cutoff_ts_ns=decision_cutoff_ts_ns,
        session_close_ts_ns=session_close_ts_ns,
        v15_strict=True,
        allow_eod_only_legacy=allow_eod_only_legacy,
    )


def _ensure_block(
    cfg: MaterializeConfig,
    index: MasterIndex,
    specs: Sequence[tuple[str, Any, tuple[int, ...]]] | None = None,
    schema: str = SCHEMA_VERSION,
) -> None:
    """Create the block files, or check that existing ones belong to this master index."""
    _check_canonical_grid(cfg, index)
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    n_t, n_n = len(index.session_epochs), len(index.tickers)
    progress_path = out / "progress.json"
    has_completed_units = False
    if progress_path.exists():
        prog_existing = json.loads(progress_path.read_text(encoding="utf-8"))
        if prog_existing.get("schema") != schema or prog_existing.get("market") != cfg.market:
            raise ValueError(f"{progress_path} belongs to another schema or market")
        has_completed_units = any(
            isinstance(u, dict) and u.get("status") == "done"
            for u in prog_existing.get("units", {}).values()
        )
    axes = out / "axes.npz"
    if axes.exists():
        with np.load(axes, allow_pickle=False) as z:
            same = np.array_equal(z["session_epochs"], index.session_epochs) and (
                np.asarray(z["tickers"]).astype(str).tolist() == index.tickers.tolist()
            )
        if not same:
            raise ValueError(f"{out} was materialized against a different master index")
    else:
        if has_completed_units:
            # P1-8: Fail closed on resume if axes.npz is missing while completed units exist!
            raise RuntimeError(
                f"Refusing to resume block at {out}: progress.json already marks completed "
                "units as done, but 'axes.npz' is missing on disk "
                "(recreating axes.npz could silently relabel completed feature arrays; P1-8)."
            )
        np.savez(axes, session_epochs=index.session_epochs, tickers=index.tickers)
    if specs is None:
        specs = (
            ("features.npy", np.float32, (n_t, n_n, len(TIMEFRAMES_10), N_FEATURES)),
            ("mask.npy", np.uint8, (n_t, n_n, len(TIMEFRAMES_10))),
        )
    for name, dtype, shape in specs:
        path = out / name
        if path.exists():
            arr = np.load(path, mmap_mode="r")
            if arr.shape != shape or arr.dtype != dtype:
                raise ValueError(f"{path} has shape {arr.shape}/{arr.dtype}, expected {shape}")
            del arr
        else:
            if has_completed_units:
                # P1-8: Fail closed on resume if a required array is missing while units are done!
                raise RuntimeError(
                    f"Refusing to resume block at {out}: progress.json already marks completed "
                    f"units as done, but required array {name!r} is missing on disk "
                    "(recreating a zero-filled array would silently corrupt completed years)."
                )
            arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
            # 8A-P1-1: Newly allocated absent_reason_u8.npy MUST start as DATA_MISSING (8),
            # NOT OK (0), so partial-year --years V15 builds pass open_block_v15 cleanly!
            if name == "absent_reason_u8.npy":
                arr[:] = np.uint8(8)
            arr.flush()
            del arr
    if not progress_path.exists():
        _atomic_write_json(dict(schema=schema, market=cfg.market, units={}), progress_path)


def _load_progress(cfg: MaterializeConfig, schema: str = SCHEMA_VERSION) -> dict[str, Any]:
    progress = json.loads((cfg.out_dir / "progress.json").read_text(encoding="utf-8"))
    if progress.get("schema") != schema or progress.get("market") != cfg.market:
        raise ValueError(f"{cfg.out_dir}/progress.json belongs to another schema or market")
    return progress


def _new_stats() -> dict[str, int]:
    return dict(
        chunks=0,
        rows_read=0,
        bars_used=0,
        observed_cells=0,
        bars_dropped_session_mismatch=0,
        bars_dropped_outside_regular_hours=0,
        bars_dropped_after_early_close=0,
        groups_dropped_invalid_values=0,
        groups_dropped_non_monotonic=0,
        rows_dropped_invalid_or_duplicated=0,
        missing_input_file=0,
    )


def _merge_stats(into: dict[str, int], other: dict[str, int]) -> None:
    for k, v in other.items():
        into[k] = into.get(k, 0) + int(v)


# ---------------------------------------------------------------------------
# DuckDB access (one connection and one master-index copy per process)
# ---------------------------------------------------------------------------

_STATE: dict[str, Any] = {}
_IN_WORKER: bool = False  # set in pool workers


def _state(cfg: MaterializeConfig) -> dict[str, Any]:
    if cfg.workers == 1:  # everything runs in this process
        duck_threads, share = cfg.threads, 1.0
    elif _IN_WORKER:
        duck_threads, share = max(1, (cfg.threads - 1) // cfg.workers), float(cfg.workers)
    else:  # parent of a worker pool: daily and calendar-period units run beside the workers
        duck_threads, share = max(1, cfg.threads - cfg.workers), float(cfg.workers)
    key = (str(cfg.index_path), cfg.market, duck_threads, str(cfg.out_dir))
    if _STATE.get("key") == key:
        return _STATE
    old = _STATE.get("con")
    if old is not None:
        old.close()
    index = load_master_index(cfg.index_path)
    tmp_dir = cfg.out_dir / ".duckdb_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={duck_threads}")
    con.execute(f"SET memory_limit='{max(0.25, 0.3 * cfg.memory_limit_gb / share):.2f}GB'")
    con.execute(f"SET temp_directory={_sql_str(tmp_dir.as_posix())}")
    con.execute("SET enable_progress_bar=false")
    n_t, n_n = len(index.session_epochs), len(index.tickers)
    tick_arrow = pa.table(  # noqa: F841 (scanned by DuckDB through the local name)
        dict(
            ticker=pa.array(index.tickers.tolist(), pa.string()), ti=np.arange(n_n, dtype=np.int32)
        )
    )
    sess_arrow = pa.table(  # noqa: F841
        dict(
            session_date=pa.array(index.session_dates, pa.string()),
            si=np.arange(n_t, dtype=np.int32),
        )
    )
    con.execute("CREATE TEMP TABLE tick_tbl AS SELECT * FROM tick_arrow")
    con.execute("CREATE TEMP TABLE sess_tbl AS SELECT * FROM sess_arrow")
    _STATE.clear()
    _STATE.update(
        key=key,
        con=con,
        index=index,
        utc_offset=_utc_offset_minutes(cfg.market, index.session_epochs),
        last_minute=_last_regular_minute(cfg.market, index.session_epochs),
        macro={},
    )
    return _STATE


def _close_state() -> None:
    con = _STATE.get("con")
    if con is not None:
        con.close()
    _STATE.clear()


_MINUTE_SQL = """
SELECT t.ti AS ti, s.si AS si, epoch_ms(b.timestamp_utc) AS ts_ms,
       b.open AS o, b.high AS h, b.low AS l, b.close AS c, b.volume AS v
FROM read_parquet({path}) b
JOIN tick_tbl t ON b.ticker = t.ticker
JOIN sess_tbl s ON b.session_date = s.session_date
WHERE b.session_type = 0 AND b.session_date < {seal}{where}
ORDER BY ti, si, ts_ms
"""

_TF_SQL = """
SELECT t.ti AS ti, s.si AS si, CAST(b.bar_idx AS BIGINT) AS bar_idx,
       epoch_ms(b.bar_start_utc) AS t0_ms, epoch_ms(b.bar_end_utc) AS t1_ms,
       b.open AS o, b.high AS h, b.low AS l, b.close AS c, b.volume AS v, b.vwap AS vw
FROM read_parquet({path}) b
JOIN tick_tbl t ON b.ticker = t.ticker
JOIN sess_tbl s ON b.session_date = s.session_date
WHERE b.session_date < {seal}{where}
ORDER BY ti, si, bar_idx
"""


def _assert_parquet_bar_idx_is_integer(path: Path) -> None:
    """Fail closed if physical Parquet ``bar_idx`` column is bool/float/string (3A-P1-3)."""
    schema = pq.read_schema(path)
    if "bar_idx" not in schema.names:
        raise ValueError(f"{path} is missing required integer column 'bar_idx' (3A-P1-3)")
    btype = schema.field("bar_idx").type
    if not pa.types.is_integer(btype):
        raise ValueError(
            f"{path} has non-integer physical Parquet type {btype} for 'bar_idx' "
            "(boolean/float/string slot indices are forbidden; 3A-P1-3)"
        )


def _count_clock(
    stats: dict[str, int], mismatch: np.ndarray, outside: np.ndarray, after: np.ndarray
) -> None:
    stats["bars_dropped_session_mismatch"] += int(mismatch.sum())
    stats["bars_dropped_outside_regular_hours"] += int(outside.sum())
    stats["bars_dropped_after_early_close"] += int(after.sum())


def _load_regular_minutes(
    state: dict[str, Any],
    market: str,
    path: Path,
    where: str,
    stats: dict[str, int],
    *,
    drop_null_clock: bool = False,
) -> dict[str, np.ndarray]:
    """Lake-typed regular 1m bars that also pass the exchange-clock check, sorted by time."""
    sql = _MINUTE_SQL.format(path=_sql_str(path.as_posix()), seal=_sql_str(SEAL_DATE), where=where)
    raw = state["con"].execute(sql).fetchnumpy()
    ti, si = _i64(raw["ti"]), _i64(raw["si"])
    stats["rows_read"] += int(ti.shape[0])
    if drop_null_clock:
        ts_ms, ok_ts = _i64_nullable(raw["ts_ms"])
        null_bad = ~ok_ts
        if np.any(null_bad):
            stats["rows_dropped_invalid_or_duplicated"] += int(null_bad.sum())
    else:
        ts_ms = _i64(raw["ts_ms"])
        ok_ts = np.ones(ti.shape[0], dtype=bool)
    epochs = state["index"].session_epochs
    minute, mismatch, outside, after = _classify_clock(
        market, ts_ms // 60_000, epochs[si], state["utc_offset"][si], state["last_minute"][si]
    )
    mismatch = mismatch & ok_ts
    outside = outside & ok_ts
    after = after & ok_ts
    _count_clock(stats, mismatch, outside, after)
    keep = ok_ts & ~(mismatch | outside | after)
    return dict(
        ti=ti[keep],
        si=si[keep],
        key=ts_ms[keep],
        minute=minute[keep],
        o=_f64(raw["o"])[keep],
        h=_f64(raw["h"])[keep],
        l=_f64(raw["l"])[keep],
        c=_f64(raw["c"])[keep],
        v=_f64(raw["v"])[keep],
    )


def _load_lake_bars(
    state: dict[str, Any],
    market: str,
    path: Path,
    where: str,
    stats: dict[str, int],
    *,
    validate_slot_clock: bool = False,
    tf_step_minutes: int | None = None,
) -> dict[str, np.ndarray]:
    """Lake 5m..4h bars whose first and last 1m stamps pass the exchange-clock check.

    When ``validate_slot_clock=True`` with ``tf_step_minutes`` (V15 causal 30m trajectory
    mode, 2A-P0-1), decodes clocks & ``bar_idx`` null-safely per row (so a single afternoon
    null ``bar_end_utc`` NEVER aborts valid morning rows!), and enforces that BOTH
    ``bar_start_utc`` and ``bar_end_utc`` belong to the claimed physical exchange slot
    ``bar_idx`` and satisfy ``bar_end_utc >= bar_start_utc``.
    """
    # 3A-P1-3: Validate physical Parquet schema of bar_idx BEFORE DuckDB BIGINT cast!
    if validate_slot_clock:
        _assert_parquet_bar_idx_is_integer(path)
    sql = _TF_SQL.format(path=_sql_str(path.as_posix()), seal=_sql_str(SEAL_DATE), where=where)
    raw = state["con"].execute(sql).fetchnumpy()
    ti, si = _i64(raw["ti"]), _i64(raw["si"])
    stats["rows_read"] += int(ti.shape[0])
    epochs, off, last = state["index"].session_epochs, state["utc_offset"], state["last_minute"]
    if validate_slot_clock:
        t0_ms, ok_t0 = _i64_nullable(raw["t0_ms"])
        t1_ms, ok_t1 = _i64_nullable(raw["t1_ms"])
        bar_idx, ok_bi = _i64_nullable(raw["bar_idx"])
        ok_keys = ok_t0 & ok_t1 & ok_bi
        if np.any(~ok_keys):
            stats["rows_dropped_invalid_or_duplicated"] += int((~ok_keys).sum())
    else:
        t0_ms, t1_ms = _i64(raw["t0_ms"]), _i64(raw["t1_ms"])
        bar_idx = _i64(raw["bar_idx"])
        ok_keys = np.ones(ti.shape[0], dtype=bool)
    m0, mis0, out0, aft0 = _classify_clock(market, t0_ms // 60_000, epochs[si], off[si], last[si])
    m1, mis1, out1, aft1 = _classify_clock(market, t1_ms // 60_000, epochs[si], off[si], last[si])
    mismatch = ok_keys & (mis0 | mis1)
    outside = ok_keys & ~mismatch & (out0 | out1)
    after = ok_keys & ~mismatch & ~outside & (aft0 | aft1)
    _count_clock(stats, mismatch, outside, after)
    keep = ok_keys & ~(mismatch | outside | after)
    if validate_slot_clock and tf_step_minutes is not None and int(tf_step_minutes) > 0:
        step = int(tf_step_minutes)
        slot0 = _rth_minute_index(market, m0) // step
        slot1 = _rth_minute_index(market, m1) // step
        slot_bad = keep & ((t1_ms < t0_ms) | (slot0 != bar_idx) | (slot1 != bar_idx))
        if np.any(slot_bad):
            stats["rows_dropped_invalid_or_duplicated"] += int(slot_bad.sum())
            keep = keep & ~slot_bad
    return dict(
        ti=ti[keep],
        si=si[keep],
        key=bar_idx[keep],
        o=_f64(raw["o"])[keep],
        h=_f64(raw["h"])[keep],
        l=_f64(raw["l"])[keep],
        c=_f64(raw["c"])[keep],
        v=_f64(raw["v"])[keep],
        vw=_f64(raw["vw"])[keep],
    )


def _valid_ohlcv(bars: dict[str, np.ndarray]) -> np.ndarray:
    ok = np.isfinite(bars["v"]) & (bars["v"] >= 0.0)
    for k in ("o", "h", "l", "c"):
        ok &= np.isfinite(bars[k]) & (bars[k] > 0.0)
    return ok


def _group_sessions(
    bars: dict[str, np.ndarray], stats: dict[str, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split sorted bars into (ticker, session) groups, dropping ambiguous or invalid groups.

    Returns ``(counts, ticker_idx, session_idx, keep_rows)``. A group with any invalid OHLCV value
    or with repeated ordering keys is removed as a whole and stays masked.
    """
    ti, si, key = bars["ti"], bars["si"], bars["key"]
    n = ti.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, np.zeros(0, dtype=bool)
    new = np.ones(n, dtype=bool)
    new[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1])
    gid = np.cumsum(new) - 1
    n_groups = int(gid[-1]) + 1
    bad_value = np.zeros(n_groups, dtype=bool)
    bad_value[gid[~_valid_ohlcv(bars)]] = True
    repeated = np.zeros(n, dtype=bool)
    repeated[1:] = ~new[1:] & (key[1:] <= key[:-1])
    bad_order = np.zeros(n_groups, dtype=bool)
    bad_order[gid[repeated]] = True
    stats["groups_dropped_invalid_values"] += int(bad_value.sum())
    stats["groups_dropped_non_monotonic"] += int((bad_order & ~bad_value).sum())
    good = ~(bad_value | bad_order)
    keep = good[gid]
    counts = np.bincount(gid, minlength=n_groups)[good]
    first = np.flatnonzero(new)[good]
    return counts, ti[first], si[first], keep


def _group_sessions_causal_prefix(
    bars: dict[str, np.ndarray],
    n_slices: int,
    stats: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal per-bar session grouping for ``causal_prefix=True`` (2A-P0-1).

    Validates OHLCV, ``high >= low``, ``0 <= slot < n_slices``, and key uniqueness/order
    STRICTLY BAR-BY-BAR so a corrupt, out-of-range, or duplicate afternoon bar quarantines
    ONLY that bar and leaves every earlier morning bar ``0..s-1`` 100% untouched!
    """
    ti, si, key = bars["ti"], bars["si"], bars["key"]
    n = ti.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, np.zeros(0, dtype=bool)
    bar_ok = _valid_ohlcv(bars) & (bars["h"] >= bars["l"]) & (key >= 0) & (key < int(n_slices))
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (ti[1:] == ti[:-1]) & (si[1:] == si[:-1])
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = same_prev[1:]
    dup_key = (same_prev & (key == np.roll(key, 1))) | (same_next & (key == np.roll(key, -1)))
    out_of_order = np.zeros(n, dtype=bool)
    if n > 1 and np.any(same_prev & (key < np.roll(key, 1))):
        run_max = -1
        for idx in range(n):
            if not same_prev[idx]:
                run_max = int(key[idx])
            elif int(key[idx]) < run_max:
                out_of_order[idx] = True
            else:
                run_max = int(key[idx])
    keep = bar_ok & ~dup_key & ~out_of_order
    stats["rows_dropped_invalid_or_duplicated"] += int((~keep).sum())
    ti_k = ti[keep]
    si_k = si[keep]
    if ti_k.shape[0] == 0:
        z = np.zeros(0, dtype=np.int64)
        return z, z, z, keep
    new_k = np.ones(ti_k.shape[0], dtype=bool)
    new_k[1:] = (ti_k[1:] != ti_k[:-1]) | (si_k[1:] != si_k[:-1])
    gid_k = np.cumsum(new_k) - 1
    counts = np.bincount(gid_k)
    first = np.flatnonzero(new_k)
    return counts, ti_k[first], si_k[first], keep


Cells = tuple[np.ndarray, np.ndarray, np.ndarray]  # (session_idx, ticker_idx, features [G, 16])


class _YearSlab:
    """All timeframes of one year in memory; written to the block with one sequential pass.

    A (session, ticker) record interleaves the ten timeframes on disk, so writing timeframes one
    at a time would rewrite every page of the year once per timeframe.
    """

    def __init__(self, cfg: MaterializeConfig, t0: int, t1: int, load: bool) -> None:
        self.cfg, self.t0, self.t1 = cfg, int(t0), int(t1)
        fm = np.load(cfg.out_dir / "features.npy", mmap_mode="r")
        mm = np.load(cfg.out_dir / "mask.npy", mmap_mode="r")
        if load:
            self.feats = np.array(fm[t0:t1])
            self.mask = np.array(mm[t0:t1])
        else:
            self.feats = np.zeros((t1 - t0, *fm.shape[1:]), dtype=fm.dtype)
            self.mask = np.zeros((t1 - t0, *mm.shape[1:]), dtype=mm.dtype)
        del fm, mm

    def clear(self, tf: str) -> None:
        self.feats[:, :, TF_TO_IDX[tf], :] = 0.0
        self.mask[:, :, TF_TO_IDX[tf]] = 0

    def place(self, tf: str, cells: Cells, stats: dict[str, int]) -> None:
        """Fill the cross-scale channels from the daily bar of the slab and store the cells."""
        si, ti, feats = cells
        if si.shape[0] == 0:
            return
        rows = si - self.t0
        if tf == "1d":
            r_1d, v_1d = feats[:, 0].copy(), feats[:, 1].copy()
            obs_1d = np.ones(rows.shape[0], dtype=bool)
        else:
            r_1d = self.feats[rows, ti, IDX_1D, 0]
            v_1d = self.feats[rows, ti, IDX_1D, 1]
            obs_1d = self.mask[rows, ti, IDX_1D] > 0
        apply_cross_scale(tf, feats, r_1d, v_1d, obs_1d)
        self.feats[rows, ti, TF_TO_IDX[tf], :] = feats
        self.mask[rows, ti, TF_TO_IDX[tf]] = 1
        stats["observed_cells"] += int(si.shape[0])

    def write(self) -> None:
        fm = np.load(self.cfg.out_dir / "features.npy", mmap_mode="r+")
        mm = np.load(self.cfg.out_dir / "mask.npy", mmap_mode="r+")
        fm[self.t0 : self.t1] = self.feats
        mm[self.t0 : self.t1] = self.mask
        fm.flush()
        mm.flush()
        del fm, mm


def _aggregate_cells(tf: str, bars: dict[str, np.ndarray], stats: dict[str, int]) -> Cells | None:
    counts, g_ti, g_si, keep = _group_sessions(bars, stats)
    if counts.shape[0] == 0:
        return None
    vw = bars.get("vw")
    feats = aggregate_intraday_groups(
        tf,
        counts,
        bars["o"][keep],
        bars["h"][keep],
        bars["l"][keep],
        bars["c"][keep],
        bars["v"][keep],
        None if vw is None else vw[keep],
    )
    stats["bars_used"] += int(counts.sum())
    return g_si, g_ti, feats


def _rolled_bars(market: str, tf: str, minutes: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    r = rollup_minute_bars(
        market,
        tf,
        minutes["ti"],
        minutes["si"],
        minutes["minute"],
        minutes["o"],
        minutes["h"],
        minutes["l"],
        minutes["c"],
        minutes["v"],
    )
    return dict(
        ti=r["ticker_idx"],
        si=r["session_idx"],
        key=r["bar_idx"],
        o=r["open"],
        h=r["high"],
        l=r["low"],
        c=r["close"],
        v=r["volume"],
        vw=r["vwap"],
    )


def _clean_minutes(minutes: dict[str, np.ndarray], stats: dict[str, int]) -> dict[str, np.ndarray]:
    """Drop whole (ticker, session) groups with invalid or repeated 1m bars before a roll-up."""
    _, _, _, keep = _group_sessions(minutes, stats)
    return {k: x[keep] for k, x in minutes.items()}


def _clean_minutes_causal_prefix(
    minutes: dict[str, np.ndarray], stats: dict[str, int]
) -> dict[str, np.ndarray]:
    """Strictly causal per-minute validation for ``causal_prefix=True`` roll-ups (2A-P0-1).

    Quarantines ONLY individual corrupt (invalid OHLCV or ``h < l``), duplicate-timestamp,
    or out-of-order 1m bars so a bad 12:30 minute on a US early-close session NEVER drops
    earlier valid 09:30..12:29 morning bars!
    """
    ti, si, key = minutes["ti"], minutes["si"], minutes["key"]
    minute_local = minutes["minute"]
    n = ti.shape[0]
    if n == 0:
        return minutes
    bar_ok = _valid_ohlcv(minutes) & (minutes["h"] >= minutes["l"])
    same_prev = np.zeros(n, dtype=bool)
    same_prev[1:] = (ti[1:] == ti[:-1]) & (si[1:] == si[:-1])
    same_next = np.zeros(n, dtype=bool)
    same_next[:-1] = same_prev[1:]
    dup_key = (
        same_prev & ((key == np.roll(key, 1)) | (minute_local == np.roll(minute_local, 1)))
    ) | (same_next & ((key == np.roll(key, -1)) | (minute_local == np.roll(minute_local, -1))))
    out_of_order = np.zeros(n, dtype=bool)
    if n > 1 and np.any(same_prev & (key < np.roll(key, 1))):
        run_max = -1
        for idx in range(n):
            if not same_prev[idx]:
                run_max = int(key[idx])
            elif int(key[idx]) < run_max:
                out_of_order[idx] = True
            else:
                run_max = int(key[idx])
    keep = bar_ok & ~dup_key & ~out_of_order
    stats["rows_dropped_invalid_or_duplicated"] += int((~keep).sum())
    return {k: x[keep] for k, x in minutes.items()}


def _intraday_chunk_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: features of one chunk of one (timeframe, year) unit.

    Returns the statistics and the cells; the parent fills the cross-scale channels and writes.
    """
    cfg = MaterializeConfig(**payload["cfg"])
    tf, year, source, where = (
        payload["tf"],
        int(payload["year"]),
        payload["source"],
        payload["where"],
    )
    state = _state(cfg)
    stats = _new_stats()
    stats["chunks"] = 1
    if source == "lake_1m":
        bars = _load_regular_minutes(state, cfg.market, cfg.lake_file("1m", year), where, stats)
    elif source == "lake_tf":
        bars = _load_lake_bars(state, cfg.market, cfg.lake_file(tf, year), where, stats)
    elif source == "rollup":
        minutes = _load_regular_minutes(
            state,
            cfg.market,
            cfg.lake_file("1m", year),
            where,
            stats,
            drop_null_clock=cfg.causal_prefix,
        )
        bars = _rolled_bars(cfg.market, tf, _clean_minutes(minutes, stats))
    else:
        raise ValueError(f"unknown chunk source: {source}")
    return dict(tf=tf, stats=stats, cells=_aggregate_cells(tf, bars, stats))


# ---------------------------------------------------------------------------
# Chunk planning from parquet row-group statistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkPlan:
    """SQL predicate (on alias ``b``, with leading `` AND ``) selecting whole sessions."""

    where: str
    est_rows: int


def _ticker_splits(
    edges_all: Sequence[str], rows: int, target_rows: int
) -> list[tuple[str | None, str | None]]:
    """Half-open ticker ranges of about ``target_rows`` rows, cut at the given candidate edges."""
    n_chunks = max(1, math.ceil(rows / target_rows))
    if n_chunks <= 1 or not edges_all:
        return [(None, None)]
    take = np.unique(np.linspace(0, len(edges_all), n_chunks + 1).astype(int)[1:-1])
    edges = sorted({edges_all[i] for i in take if 0 <= i < len(edges_all)})
    bounds: list[str | None] = [None, *edges, None]
    return list(zip(bounds[:-1], bounds[1:], strict=True))


def plan_chunks(path: Path, target_rows: int) -> list[ChunkPlan]:
    """Split a lake file into predicates of roughly ``target_rows`` rows each.

    Row groups are first clustered by overlapping session-date ranges (one cluster per month in
    month-clustered files, a single cluster in ticker-sorted files). Small consecutive clusters
    share a date-range chunk; a large cluster is split on the ticker minima of its own row
    groups. Both predicates prune row groups through their min/max statistics, and every
    (ticker, session) group falls in exactly one chunk.
    """
    md = pq.ParquetFile(path).metadata
    names = [md.schema.column(i).name for i in range(md.num_columns)]
    total = int(md.num_rows)
    whole = [ChunkPlan(where="", est_rows=total)]
    if total <= target_rows or "ticker" not in names or "session_date" not in names:
        return whole
    i_t, i_d = names.index("ticker"), names.index("session_date")
    groups: list[tuple[str, str, str, str, int]] = []  # file order
    for r in range(md.num_row_groups):
        rg = md.row_group(r)
        st_t, st_d = rg.column(i_t).statistics, rg.column(i_d).statistics
        if st_t is None or st_d is None or not st_t.has_min_max or not st_d.has_min_max:
            return whole
        groups.append((str(st_d.min), str(st_d.max), str(st_t.min), str(st_t.max), rg.num_rows))

    clusters: list[dict[str, Any]] = []
    for i in sorted(range(len(groups)), key=lambda j: (groups[j][0], groups[j][1], j)):
        d_min, d_max, _, _, rows = groups[i]
        if clusters and d_min <= clusters[-1]["d_max"]:
            last = clusters[-1]
            last["d_max"] = max(last["d_max"], d_max)
            last["rows"] += rows
            last["members"].append(i)
        else:
            clusters.append(dict(d_min=d_min, d_max=d_max, rows=rows, members=[i]))

    def date_where(lo: str, hi: str) -> str:
        return f" AND b.session_date >= {_sql_str(lo)} AND b.session_date <= {_sql_str(hi)}"

    plans: list[ChunkPlan] = []
    pack: dict[str, Any] | None = None

    def flush_pack() -> None:
        nonlocal pack
        if pack is not None:
            plans.append(ChunkPlan(date_where(pack["d_min"], pack["d_max"]), int(pack["rows"])))
            pack = None

    for cluster in clusters:
        if cluster["rows"] <= 1.25 * target_rows:
            if pack is not None and pack["rows"] + cluster["rows"] <= 1.25 * target_rows:
                pack["d_max"] = cluster["d_max"]
                pack["rows"] += cluster["rows"]
            else:
                flush_pack()
                pack = dict(d_min=cluster["d_min"], d_max=cluster["d_max"], rows=cluster["rows"])
            continue
        flush_pack()
        members = sorted(cluster["members"])
        mins = [groups[i][2] for i in members]
        if all(a <= b for a, b in zip(mins, mins[1:], strict=False)):
            edges_all = sorted(set(mins))[1:]  # ticker-sorted run: cut at row-group minima
        else:
            edges_all = sorted(set(mins) | {groups[i][3] for i in members})[1:-1]
        splits = _ticker_splits(edges_all, int(cluster["rows"]), target_rows)
        base = "" if len(clusters) == 1 else date_where(cluster["d_min"], cluster["d_max"])
        for lo_b, hi_b in splits:
            where = base
            if lo_b is not None:
                where += f" AND b.ticker >= {_sql_str(lo_b)}"
            if hi_b is not None:
                where += f" AND b.ticker < {_sql_str(hi_b)}"
            plans.append(ChunkPlan(where=where, est_rows=int(cluster["rows"]) // len(splits)))
    flush_pack()
    return plans


def _early_close_dates(market: str, year: int) -> list[str]:
    if market != "US":
        return []
    return sorted(d for d in US_EARLY_CLOSE_DATES if d.startswith(f"{int(year)}-"))


def _date_list_sql(dates: Sequence[str]) -> str:
    return "(" + ", ".join(_sql_str(d) for d in dates) + ")"


def _intraday_tasks(cfg: MaterializeConfig, tf: str, year: int) -> list[dict[str, Any]]:
    """Chunk tasks of one intraday (timeframe, year) unit; empty when the lake file is absent."""
    early = _early_close_dates(cfg.market, year)
    base = dict(cfg=cfg.as_payload(), tf=tf, year=int(year))
    minute_path = cfg.lake_file("1m", year)
    tasks: list[dict[str, Any]] = []
    if tf == "1m":
        if minute_path.exists():
            for plan in plan_chunks(minute_path, cfg.target_chunk_rows):
                tasks.append(dict(base, source="lake_1m", where=plan.where))
        return tasks
    path = cfg.lake_file(tf, year)
    if path.exists():
        skip = f" AND b.session_date NOT IN {_date_list_sql(early)}" if early else ""
        for plan in plan_chunks(path, cfg.target_chunk_rows):
            tasks.append(dict(base, source="lake_tf", where=plan.where + skip))
    if early and minute_path.exists():
        only = f" AND b.session_date IN {_date_list_sql(early)}"
        tasks.append(dict(base, source="rollup", where=only))
    return tasks


# ---------------------------------------------------------------------------
# Daily and weekly/monthly/yearly units
# ---------------------------------------------------------------------------


def _daily_overrides_from_minutes(
    market: str, minutes: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Per (ticker, session): raw close, raw VWAP and 5m realized vol of regular 1m bars.

    Same definitions as the harvester daily micro columns, restricted to the bars it is given
    (used for early-close sessions, where the lake columns include post-close prints).
    """
    ti, si = minutes["ti"], minutes["si"]
    n = ti.shape[0]
    if n == 0:
        z = np.zeros(0, dtype=np.int64)
        e = np.zeros(0, dtype=np.float64)
        return dict(ti=z, si=z, raw_close=e, raw_vwap=e, rv_5m=e)
    new = np.ones(n, dtype=bool)
    new[1:] = (ti[1:] != ti[:-1]) | (si[1:] != si[:-1])
    starts = np.flatnonzero(new)
    ends = np.concatenate((starts[1:], [n]))
    high = np.maximum.reduceat(minutes["h"], starts)
    low = np.minimum.reduceat(minutes["l"], starts)
    close = minutes["c"][ends - 1]
    vol = np.add.reduceat(minutes["v"], starts)
    typical = (minutes["h"] + minutes["l"] + minutes["c"]) / 3.0
    pv = np.add.reduceat(typical * minutes["v"], starts)
    raw_vwap = np.where(vol > 0.0, pv / np.where(vol > 0.0, vol, 1.0), (high + low + close) / 3.0)

    five = _rolled_bars(market, "5m", minutes)
    m = five["ti"].shape[0]
    new5 = np.ones(m, dtype=bool)
    new5[1:] = (five["ti"][1:] != five["ti"][:-1]) | (five["si"][1:] != five["si"][:-1])
    starts5 = np.flatnonzero(new5)
    log_c = np.log(five["c"])
    r2 = np.zeros(m, dtype=np.float64)
    r2[1:] = np.where(new5[1:], 0.0, (log_c[1:] - log_c[:-1]) ** 2)
    n_ret = np.diff(np.concatenate((starts5, [m]))) - 1
    rv = np.where(n_ret >= 1, np.sqrt(np.maximum(np.add.reduceat(r2, starts5), 0.0)), np.nan)
    return dict(ti=ti[starts], si=si[starts], raw_close=close, raw_vwap=raw_vwap, rv_5m=rv)


def _adjusted_vwap(close: np.ndarray, raw_vwap: np.ndarray, raw_close: np.ndarray) -> np.ndarray:
    """Session VWAP in the (back-adjusted) units of the daily bar; NaN when not derivable."""
    ok = np.isfinite(raw_vwap) & (raw_vwap > 0.0) & np.isfinite(raw_close) & (raw_close > 0.0)
    with np.errstate(all="ignore"):
        return np.where(ok, raw_vwap * (close / np.where(ok, raw_close, 1.0)), np.nan)


def _daily_unit(cfg: MaterializeConfig, year: int) -> tuple[dict[str, int], Cells | None]:
    state = _state(cfg)
    stats = _new_stats()
    path = cfg.lake_file("1d", year)
    if not path.exists():
        stats["missing_input_file"] = 1
        return stats, None
    cols = set(pq.read_schema(path).names)

    def col(name: str) -> str:
        return f"b.{name}" if name in cols else "CAST(NULL AS DOUBLE)"

    ext = ""
    if "is_post_2023_extension" in cols:
        ext = " AND NOT COALESCE(b.is_post_2023_extension, FALSE)"
    sql = f"""
        SELECT t.ti AS ti, s.si AS si, b.open AS o, b.high AS h, b.low AS l, b.close AS c,
               b.volume AS v, {col("rv_5m")} AS rv, {col("raw_rth_vwap")} AS rvwap,
               {col("raw_rth_close")} AS rclose
        FROM read_parquet({_sql_str(path.as_posix())}) b
        JOIN tick_tbl t ON b.ticker = t.ticker
        JOIN sess_tbl s ON b.session_date = s.session_date
        WHERE b.session_date < {_sql_str(SEAL_DATE)}{ext}
        ORDER BY ti, si
    """
    raw = state["con"].execute(sql).fetchnumpy()
    ti, si = _i64(raw["ti"]), _i64(raw["si"])
    vals = {k: _f64(raw[k]) for k in ("o", "h", "l", "c", "v", "rv", "rvwap", "rclose")}
    stats["rows_read"] = int(ti.shape[0])
    n_t = len(state["index"].session_epochs)
    cell = ti * n_t + si
    dup = np.zeros(cell.shape[0], dtype=bool)
    if cell.shape[0] > 1:
        same = cell[1:] == cell[:-1]
        dup[1:] |= same
        dup[:-1] |= same
    keep = ~dup & np.isfinite(vals["c"]) & (vals["c"] > 0.0)
    stats["rows_dropped_invalid_or_duplicated"] = int((~keep).sum())
    ti, si, cell = ti[keep], si[keep], cell[keep]
    vals = {k: x[keep] for k, x in vals.items()}

    early = _early_close_dates(cfg.market, year)
    if early:
        epochs = state["index"].session_epochs
        on_early = np.isin(epochs[si], np.array([_epoch_day(d) for d in early], dtype=np.int64))
        for k in ("rv", "rvwap", "rclose"):
            vals[k][on_early] = np.nan
        minute_path = cfg.lake_file("1m", year)
        if minute_path.exists() and on_early.any():
            where = f" AND b.session_date IN {_date_list_sql(early)}"
            minutes = _load_regular_minutes(state, cfg.market, minute_path, where, stats)
            ovr = _daily_overrides_from_minutes(cfg.market, _clean_minutes(minutes, stats))
            pos = np.searchsorted(cell, ovr["ti"] * n_t + ovr["si"])
            pos_c = np.minimum(pos, max(cell.shape[0] - 1, 0))
            hit = (pos < cell.shape[0]) & (cell[pos_c] == ovr["ti"] * n_t + ovr["si"])
            vals["rv"][pos_c[hit]] = ovr["rv_5m"][hit]
            vals["rvwap"][pos_c[hit]] = ovr["raw_vwap"][hit]
            vals["rclose"][pos_c[hit]] = ovr["raw_close"][hit]

    vwap = _adjusted_vwap(vals["c"], vals["rvwap"], vals["rclose"])
    feats = daily_features(vals["o"], vals["h"], vals["l"], vals["c"], vals["v"], vals["rv"], vwap)
    stats["bars_used"] = int(ti.shape[0])
    stats["chunks"] = 1
    return stats, (si, ti, feats)


def _macro_table(cfg: MaterializeConfig, tf: str) -> dict[str, Any]:
    """All sealed bars of a calendar-period timeframe with their per-bar channels (cached)."""
    state = _state(cfg)
    if tf in state["macro"]:
        return state["macro"][tf]
    path = cfg.macro_file(tf)
    table: dict[str, Any] = dict(missing=not path.exists(), dropped=0)
    if table["missing"]:
        state["macro"][tf] = table
        return table
    cols = set(pq.read_schema(path).names)

    def day(name: str) -> str:
        iso = f"SUBSTR(CAST(b.{name} AS VARCHAR), 1, 10)"
        return f"datediff('day', DATE '1970-01-01', CAST({iso} AS DATE))"

    def col(name: str) -> str:
        return f"CAST(b.{name} AS DOUBLE)" if name in cols else "CAST(NULL AS DOUBLE)"

    ext = ""
    if "is_post_2023_extension" in cols:
        ext = " AND NOT COALESCE(b.is_post_2023_extension, FALSE)"
    seal = _sql_str(SEAL_DATE)
    sql = f"""
        SELECT t.ti AS ti, {day("last_date")} AS last_day, {day("first_date")} AS first_day,
               b.open AS o, b.high AS h, b.low AS l, b.close AS c, b.volume AS v,
               {col("n_trading_days")} AS ntd, {col("realized_vol_daily")} AS rv,
               {col("realized_var_daily")} AS rvar, {col("bipower_var_daily")} AS bvar
        FROM read_parquet({_sql_str(path.as_posix())}) b
        JOIN tick_tbl t ON b.ticker = t.ticker
        WHERE SUBSTR(CAST(b.last_date AS VARCHAR), 1, 10) < {seal}
          AND SUBSTR(CAST(b.first_date AS VARCHAR), 1, 10) < {seal}{ext}
        ORDER BY ti, last_day
    """
    raw = state["con"].execute(sql).fetchnumpy()
    ti, last_day, first_day = _i64(raw["ti"]), _i64(raw["last_day"]), _i64(raw["first_day"])
    vals = {k: _f64(raw[k]) for k in ("o", "h", "l", "c", "v", "ntd", "rv", "rvar", "bvar")}
    if last_day.size and int(last_day.max()) >= SEAL_EPOCH_DAY:
        raise ValueError(f"2024 SEAL VIOLATION in {path}")
    ok = np.ones(ti.shape[0], dtype=bool)
    for k in ("o", "h", "l", "c"):
        ok &= np.isfinite(vals[k]) & (vals[k] > 0.0)
    table["dropped"] = int((~ok).sum())
    ti, last_day, first_day = ti[ok], last_day[ok], first_day[ok]
    vals = {k: x[ok] for k, x in vals.items()}
    avail = period_available_epoch(tf, last_day)
    if np.any(period_available_epoch(tf, first_day) != avail):
        raise ValueError(f"{path}: a {tf} bar spans more than one calendar period")
    if np.any((ti[1:] == ti[:-1]) & (avail[1:] <= avail[:-1])):
        raise ValueError(f"{path}: repeated {tf} period for a ticker")
    has_var = "realized_var_daily" in cols and "bipower_var_daily" in cols
    feats = macro_bar_features(
        tf,
        ti,
        vals["o"],
        vals["h"],
        vals["l"],
        vals["c"],
        vals["v"],
        vals["rv"],
        vals["rvar"] if has_var else None,
        vals["bvar"] if has_var else None,
        vals["ntd"],
    )
    n_n = len(state["index"].tickers)
    table.update(
        avail=avail,
        feats=feats,
        run_lo=np.searchsorted(ti, np.arange(n_n), side="left"),
        run_hi=np.searchsorted(ti, np.arange(n_n), side="right"),
        n_bars=int(ti.shape[0]),
    )
    state["macro"][tf] = table
    return table


def _macro_unit(cfg: MaterializeConfig, tf: str, year: int) -> tuple[dict[str, int], Cells | None]:
    state = _state(cfg)
    stats = _new_stats()
    table = _macro_table(cfg, tf)
    if table["missing"]:
        stats["missing_input_file"] = 1
        return stats, None
    stats["rows_dropped_invalid_or_duplicated"] = int(table["dropped"])
    stats["rows_read"] = int(table["n_bars"])
    stats["chunks"] = 1
    t0, t1 = state["index"].year_slices()[int(year)]
    epochs = state["index"].session_epochs[t0:t1]
    avail, run_lo, run_hi = table["avail"], table["run_lo"], table["run_hi"]
    si_parts: list[np.ndarray] = []
    ti_parts: list[np.ndarray] = []
    row_parts: list[np.ndarray] = []
    for k in np.flatnonzero(run_hi > run_lo):
        a, b = int(run_lo[k]), int(run_hi[k])
        pos = np.searchsorted(avail[a:b], epochs, side="right") - 1
        ok = np.flatnonzero(pos >= 0)
        if ok.size:
            si_parts.append(ok + t0)
            ti_parts.append(np.full(ok.size, k, dtype=np.int64))
            row_parts.append(a + pos[ok])
    if not si_parts:
        return stats, None
    rows = np.concatenate(row_parts)
    stats["bars_used"] = int(np.unique(rows).size)
    feats = table["feats"][rows].copy()
    return stats, (np.concatenate(si_parts), np.concatenate(ti_parts), feats)


# ---------------------------------------------------------------------------
# Orchestration (resumable per (timeframe, year) unit)
# ---------------------------------------------------------------------------


def _worker_init() -> None:
    global _IN_WORKER
    _IN_WORKER = True
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def _now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def materialize_block(
    cfg: MaterializeConfig,
    timeframes: Iterable[str] | None = None,
    years: Iterable[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Materialize (or resume) the block; returns the progress record.

    Work proceeds year by year. Within a year every requested timeframe is computed in memory
    (daily bar first, since it feeds the cross-scale channel of the others) and the year is
    written once. Progress is kept per (timeframe, year) unit: finished units are skipped,
    interrupted ones are recomputed, and whatever is not materialized yet stays masked, so the
    block is usable at any time.
    """
    say = log or (lambda _msg: None)
    index = load_master_index(cfg.index_path)
    _ensure_block(cfg, index)
    progress = _load_progress(cfg)
    slices = index.year_slices()
    wanted_tfs = set(MATERIALIZATION_ORDER if timeframes is None else timeframes)
    unknown = wanted_tfs - set(TIMEFRAMES_10)
    if unknown:
        raise ValueError(f"unknown timeframes: {sorted(unknown)}")
    year_list = sorted(slices) if years is None else sorted(int(y) for y in years)
    year_list = [y for y in year_list if y in slices]
    n_n = len(index.tickers)
    units = progress["units"]
    progress_path = cfg.out_dir / "progress.json"

    def is_done(tf: str, yr: int) -> bool:
        return units.get(f"{tf}/{yr}", {}).get("status") == "done"

    plan = [tf for tf in MATERIALIZATION_ORDER if tf in wanted_tfs]
    if any(tf != "1d" for tf in plan) and "1d" not in plan:
        plan = ["1d", *plan]  # cross-scale channels need the daily bar of the same year
    pool: ProcessPoolExecutor | None = None
    if cfg.workers > 1 and any(tf in INTRADAY_TIMEFRAMES for tf in plan):
        pool = ProcessPoolExecutor(
            max_workers=cfg.workers, mp_context=get_context("spawn"), initializer=_worker_init
        )
    try:
        for yr in year_list:
            todo = [tf for tf in plan if not is_done(tf, yr)]
            if not todo:
                continue
            t_start = time.monotonic()
            t0, t1 = slices[yr]
            slab = _YearSlab(cfg, t0, t1, load=any(is_done(tf, yr) for tf in TIMEFRAMES_10))
            stats = {tf: _new_stats() for tf in todo}
            for tf in TIMEFRAMES_10:
                if not is_done(tf, yr):  # never keep cells of an interrupted earlier write
                    slab.clear(tf)
            for tf in todo:
                units[f"{tf}/{yr}"] = dict(status="running", started_at=_now_iso())
            _atomic_write_json(progress, progress_path)

            tasks = [
                task
                for tf in todo
                if tf in INTRADAY_TIMEFRAMES
                for task in _intraday_tasks(cfg, tf, yr)
            ]
            futures = [pool.submit(_intraday_chunk_task, task) for task in tasks] if pool else []
            for tf in todo:  # plan order: the daily bar is placed before anything reads it
                if tf == "1d":
                    unit_stats, cells = _daily_unit(cfg, yr)
                elif tf in MACRO_TIMEFRAMES:
                    unit_stats, cells = _macro_unit(cfg, tf, yr)
                else:
                    stats[tf]["missing_input_file"] = int(not any(t["tf"] == tf for t in tasks))
                    continue
                _merge_stats(stats[tf], unit_stats)
                if cells is not None:
                    slab.place(tf, cells, stats[tf])
            results = (
                (fut.result() for fut in as_completed(futures))
                if pool
                else (_intraday_chunk_task(task) for task in tasks)
            )
            for res in results:
                _merge_stats(stats[res["tf"]], res["stats"])
                if res["cells"] is not None:
                    slab.place(res["tf"], res["cells"], stats[res["tf"]])
            slab.write()
            del slab

            seconds = round(time.monotonic() - t_start, 3)
            finished = _now_iso()
            for tf in todo:
                unit = dict(stats[tf])
                unit["sessions"] = t1 - t0
                coverage = unit["observed_cells"] / float((t1 - t0) * n_n)
                units[f"{tf}/{yr}"] = dict(
                    status="done",
                    finished_at=finished,
                    year_batch_seconds=seconds,
                    coverage=round(coverage, 6),
                    stats=unit,
                )
            _atomic_write_json(progress, progress_path)
            rows = sum(stats[tf]["rows_read"] for tf in todo)
            cov = " ".join(f"{tf}={units[f'{tf}/{yr}']['coverage']:.3f}" for tf in todo)
            say(f"[{cfg.market}] {yr} done in {seconds:.1f}s rows={rows} coverage: {cov}")
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        _close_state()
        shutil.rmtree(cfg.out_dir / ".duckdb_tmp", ignore_errors=True)
    return progress


# ---------------------------------------------------------------------------
# Verification against the v11 reference builder
# ---------------------------------------------------------------------------


def _available_iso(tf: str, last_date: str) -> str:
    """Plain-``datetime`` twin of ``period_available_epoch`` (kept independent on purpose)."""
    d = date.fromisoformat(last_date[:10])
    if tf == "1w":
        return (d + timedelta(days=4 - d.weekday())).isoformat()
    if tf == "1mo":
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        end = nxt - timedelta(days=1)
    else:
        end = date(d.year, 12, 31)
    while end.weekday() > 4:
        end -= timedelta(days=1)
    return end.isoformat()


def _positive(x: Any) -> bool:
    return x is not None and math.isfinite(float(x)) and float(x) > 0.0


def _regular_local_minute(market: str, ts_ms: int, iso: str) -> int | None:
    """Local minute of a UTC stamp if it lies in the closed regular session of ``iso``."""
    local = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).astimezone(ZoneInfo(_TZ_NAME[market]))
    if local.date().isoformat() != iso:
        return None
    minute = local.hour * 60 + local.minute
    if market == "US":
        close = 780 if iso in US_EARLY_CLOSE_DATES else 960
        return minute if 570 <= minute < close else None
    return minute if (570 <= minute <= 690 or 780 <= minute <= 900) else None


def _reference_records(
    market: str,
    ticker: str,
    iso: str,
    rows: dict[str, list[dict[str, Any]]],
    macro_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Causally selected raw bars of one (ticker, session), as records for the reference builder.

    Written with scalar Python and ``zoneinfo`` so it does not share the vectorized selection
    code; only the early-close re-aggregation reuses the module roll-up.
    """
    out: dict[str, list[dict[str, Any]]] = {}
    early = market == "US" and iso in US_EARLY_CLOSE_DATES
    minutes: list[tuple[int, dict[str, Any]]] = []
    for r in rows.get("1m", []):
        if int(r["session_type"]) != 0:
            continue
        local_minute = _regular_local_minute(market, int(r["ts_ms"]), iso)
        if local_minute is not None:
            minutes.append((local_minute, r))
    minutes.sort(key=lambda x: int(x[1]["ts_ms"]))
    if minutes:
        out["1m"] = [
            dict(ticker=ticker, session_date=iso, bar_idx=i, open=r["open"], high=r["high"],
                 low=r["low"], close=r["close"], volume=r["volume"])
            for i, (_, r) in enumerate(minutes)
        ]  # fmt: skip
    minute_arrays: dict[str, np.ndarray] | None = None
    if early and minutes:
        z = np.zeros(len(minutes), dtype=np.int64)
        minute_arrays = dict(
            ti=z,
            si=z,
            minute=np.array([m for m, _ in minutes], dtype=np.int64),
            **{
                k: np.array([float(r[name]) for _, r in minutes], dtype=np.float64)
                for k, name in (
                    ("o", "open"),
                    ("h", "high"),
                    ("l", "low"),
                    ("c", "close"),
                    ("v", "volume"),
                )
            },
        )
    for tf in ("5m", "15m", "30m", "1h", "4h"):
        recs: list[dict[str, Any]] = []
        if early:
            if minute_arrays is not None:
                rb = _rolled_bars(market, tf, minute_arrays)
                recs = [
                    dict(ticker=ticker, session_date=iso, bar_idx=int(rb["key"][i]),
                         open=float(rb["o"][i]), high=float(rb["h"][i]), low=float(rb["l"][i]),
                         close=float(rb["c"][i]), volume=float(rb["v"][i]), vwap=float(rb["vw"][i]))
                    for i in range(rb["key"].shape[0])
                ]  # fmt: skip
        else:
            for r in rows.get(tf, []):
                if (
                    _regular_local_minute(market, int(r["t0_ms"]), iso) is None
                    or _regular_local_minute(market, int(r["t1_ms"]), iso) is None
                ):
                    continue
                recs.append(
                    dict(ticker=ticker, session_date=iso, bar_idx=int(r["bar_idx"]), open=r["open"],
                         high=r["high"], low=r["low"], close=r["close"], volume=r["volume"],
                         vwap=r["vwap"])
                )  # fmt: skip
        if recs:
            out[tf] = recs

    daily = [r for r in rows.get("1d", []) if not r.get("is_post_2023_extension")]
    if len(daily) == 1:
        rec = dict(daily[0])
        raw_vwap, raw_close, rv = (
            rec.get("raw_rth_vwap"),
            rec.get("raw_rth_close"),
            rec.get("rv_5m"),
        )
        if early:
            raw_vwap = raw_close = rv = None
            if minute_arrays is not None:
                ovr = _daily_overrides_from_minutes(market, minute_arrays)
                raw_vwap, raw_close = float(ovr["raw_vwap"][0]), float(ovr["raw_close"][0])
                rv = float(ovr["rv_5m"][0])
        adj = None
        if _positive(raw_vwap) and _positive(raw_close) and _positive(rec.get("close")):
            adj = float(raw_vwap) * (float(rec["close"]) / float(raw_close))
        rec.update(ticker=ticker, session_date=iso, raw_rth_vwap=adj, rv_5m=rv)
        out["1d"] = [rec]

    for tf in MACRO_TIMEFRAMES:
        usable = []
        for r in macro_rows.get(tf, []):
            last, first = str(r["last_date"])[:10], str(r["first_date"])[:10]
            if last >= SEAL_DATE or first >= SEAL_DATE or r.get("is_post_2023_extension"):
                continue
            if not all(_positive(r.get(k)) for k in ("open", "high", "low", "close")):
                continue
            if _available_iso(tf, last) <= iso:
                usable.append(r)
        usable.sort(key=lambda r: str(r["last_date"])[:10])
        if usable:
            out[tf] = [dict(r, ticker=ticker) for r in usable[-4:]]
    return out


def _fetch_reference_rows(
    con: duckdb.DuckDBPyConnection,
    cfg: MaterializeConfig,
    year: int,
    tickers: Sequence[str],
    dates: Sequence[str],
    timeframes: Sequence[str] = (*INTRADAY_TIMEFRAMES, "1d"),
) -> dict[str, dict[tuple[str, str], list[dict[str, Any]]]]:
    """Raw lake rows of the requested tickers and session dates, keyed by (ticker, date)."""
    tick_sql = "(" + ", ".join(_sql_str(t) for t in tickers) + ")"
    where = f"ticker IN {tick_sql} AND session_date IN {_date_list_sql(dates)}"
    selects = {
        "1m": "ticker, session_date, session_type, epoch_ms(timestamp_utc) AS ts_ms, open, high, "
        "low, close, volume",
        "1d": "*",
    }
    tf_select = (
        "ticker, session_date, bar_idx, epoch_ms(bar_start_utc) AS t0_ms, "
        "epoch_ms(bar_end_utc) AS t1_ms, open, high, low, close, volume, vwap"
    )
    out: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    for tf in timeframes:
        path = cfg.lake_file(tf, year)
        keyed: dict[tuple[str, str], list[dict[str, Any]]] = {}
        if path.exists():
            order = {"1m": "ts_ms", "1d": "session_date"}.get(tf, "bar_idx")
            sql = (
                f"SELECT {selects.get(tf, tf_select)} "
                f"FROM read_parquet({_sql_str(path.as_posix())}) "
                f"WHERE {where} ORDER BY ticker, session_date, {order}"
            )
            for r in con.execute(sql).to_arrow_table().to_pylist():
                keyed.setdefault((str(r["ticker"]), str(r["session_date"])[:10]), []).append(r)
        out[tf] = keyed
    return out


def _sample_pairs(
    mask: np.ndarray, slices: dict[int, tuple[int, int]], n_pairs: int, seed: int
) -> list[tuple[int, int]]:
    """Random (session, ticker) pairs stratified by year.

    About three quarters of each year's quota come from cells with intraday bars, the rest from
    cells with any observed timeframe, plus one arbitrary cell (observed or not).
    """
    rng = np.random.default_rng(seed)
    per_year = max(1, math.ceil(n_pairs / max(len(slices), 1)))
    chosen: list[tuple[int, int]] = []
    for yr in sorted(slices):
        t0, t1 = slices[yr]
        m = np.asarray(mask[t0:t1])
        n_cells, n_n = m.shape[0] * m.shape[1], m.shape[1]
        quota = min(per_year, n_cells)
        intraday = np.flatnonzero(m[..., : len(INTRADAY_TIMEFRAMES)].any(axis=-1).ravel())
        any_obs = np.flatnonzero(m.any(axis=-1).ravel())
        picks: dict[int, None] = {}
        if quota > 1:
            picks[int(rng.integers(0, n_cells))] = None
        for pool, share in ((intraday, max(1, (quota * 3) // 4)), (any_obs, quota), (None, quota)):
            cand = rng.permutation(n_cells if pool is None else pool)
            limit = min(quota, len(picks) + share)
            for p in cand:
                if len(picks) >= limit:
                    break
                picks[int(p)] = None
        chosen.extend((t0 + p // n_n, p % n_n) for p in picks)
    return chosen


def verify_block_against_reference(
    cfg: MaterializeConfig,
    *,
    n_pairs: int = 200,
    seed: int = 0,
    pairs: str | Sequence[tuple[int, int]] | None = None,
    return_records: bool = False,
) -> dict[str, Any]:
    """Compare stored cells with ``Causal10TimeframeTensorBuilder`` fed the same causal bars.

    ``pairs`` is ``"all"``, an explicit list of ``(session_idx, ticker_idx)``, or ``None`` for a
    random sample of ``n_pairs`` stratified by year. Only finished (timeframe, year) units are
    compared.
    """
    from mars_titan.data import multires_10tf_direct_fusion_v11 as ref  # imports torch

    index = load_master_index(cfg.index_path)
    block = open_block(cfg.out_dir)
    done = {k for k, u in block.progress["units"].items() if u.get("status") == "done"}
    slices = index.year_slices()
    n_t, n_n = len(index.session_epochs), len(index.tickers)
    if isinstance(pairs, str):
        if pairs != "all":
            raise ValueError("pairs must be 'all', a list of pairs or None")
        chosen = [(t, k) for t in range(n_t) for k in range(n_n)]
    elif pairs is not None:
        chosen = [(int(t), int(k)) for t, k in pairs]
    else:
        chosen = _sample_pairs(block.mask, slices, n_pairs, seed)
    dates = index.session_dates
    year_of = {t: yr for yr, (t0, t1) in slices.items() for t in range(t0, t1)}
    by_year: dict[int, list[tuple[int, int]]] = {}
    for t, k in chosen:
        by_year.setdefault(year_of[t], []).append((t, k))

    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={cfg.threads}")
    con.execute(f"SET memory_limit='{max(0.5, 0.4 * cfg.memory_limit_gb):.2f}GB'")
    builder = ref.Causal10TimeframeTensorBuilder(strict_pre_2024=True, market=cfg.market)
    report: dict[str, Any] = dict(
        market=cfg.market,
        n_pairs=0,
        n_values=0,
        n_exact=0,
        n_observed_tf_cells=0,
        mask_mismatches=0,
        max_abs_err=0.0,
        max_rel_err=0.0,
        years=sorted(by_year),
        by_timeframe={
            tf: dict(cells=0, observed=0, max_abs_err=0.0, max_rel_err=0.0) for tf in TIMEFRAMES_10
        },
        worst=[],
        tolerance=dict(abs=1e-6, rel=1e-5),
    )
    records: list[dict[str, Any]] = []
    try:
        all_tickers = sorted({str(index.tickers[k]) for _, k in chosen})
        macro_by_ticker: dict[str, dict[str, list[dict[str, Any]]]] = {t: {} for t in all_tickers}
        tick_sql = "(" + ", ".join(_sql_str(t) for t in all_tickers) + ")"
        for tf in MACRO_TIMEFRAMES:
            path = cfg.macro_file(tf)
            if not path.exists() or not all_tickers:
                continue
            src = f"read_parquet({_sql_str(path.as_posix())})"
            sql = f"SELECT * FROM {src} WHERE ticker IN {tick_sql}"
            for r in con.execute(sql).to_arrow_table().to_pylist():
                macro_by_ticker[str(r["ticker"])].setdefault(tf, []).append(r)
        for yr in sorted(by_year):
            plist = by_year[yr]
            tickers = sorted({str(index.tickers[k]) for _, k in plist})
            days = sorted({dates[t] for t, _ in plist})
            rows = _fetch_reference_rows(con, cfg, yr, tickers, days)
            for t, k in plist:
                ticker, iso = str(index.tickers[k]), dates[t]
                pair_rows = {tf: keyed.get((ticker, iso), []) for tf, keyed in rows.items()}
                bars = _reference_records(
                    cfg.market, ticker, iso, pair_rows, macro_by_ticker[ticker]
                )
                f_ref, m_ref, _ = builder.build_session_tensor_from_records(
                    tickers=[ticker], session_date=iso, bars_by_tf=bars
                )
                if return_records:
                    records.append(dict(t=t, k=k, ticker=ticker, session_date=iso, bars_by_tf=bars))
                report["n_pairs"] += 1
                got_f = np.asarray(block.features[t, k], dtype=np.float64)
                got_m = np.asarray(block.mask[t, k])
                for tf_idx, tf in enumerate(TIMEFRAMES_10):
                    if f"{tf}/{yr}" not in done:
                        continue
                    want = f_ref[0, tf_idx].astype(np.float64)
                    have = got_f[tf_idx]
                    per_tf = report["by_timeframe"][tf]
                    per_tf["cells"] += 1
                    observed = bool(m_ref[0, tf_idx] > 0.5)
                    per_tf["observed"] += int(observed)
                    report["n_observed_tf_cells"] += int(observed)
                    if int(got_m[tf_idx] > 0) != int(observed):
                        report["mask_mismatches"] += 1
                    abs_err = np.abs(have - want)
                    scale = np.maximum(np.abs(have), np.abs(want))
                    rel_err = np.where(
                        scale > 0.0, abs_err / np.where(scale > 0.0, scale, 1.0), 0.0
                    )
                    report["n_values"] += int(want.size)
                    report["n_exact"] += int(np.sum(have == want))
                    a_max, r_max = float(abs_err.max()), float(rel_err.max())
                    per_tf["max_abs_err"] = max(per_tf["max_abs_err"], a_max)
                    per_tf["max_rel_err"] = max(per_tf["max_rel_err"], r_max)
                    if a_max > report["max_abs_err"] or int(got_m[tf_idx] > 0) != int(observed):
                        ch = int(np.argmax(abs_err))
                        report["worst"].append(
                            dict(ticker=ticker, session_date=iso, timeframe=tf,
                                 channel=FEATURES_PER_TF_10[ch], block=float(have[ch]),
                                 reference=float(want[ch]), block_mask=int(got_m[tf_idx]),
                                 reference_mask=int(observed))
                        )  # fmt: skip
                        report["worst"] = report["worst"][-8:]
                    report["max_abs_err"] = max(report["max_abs_err"], a_max)
                    report["max_rel_err"] = max(report["max_rel_err"], r_max)
    finally:
        con.close()
    report["passed"] = bool(
        report["mask_mismatches"] == 0
        and (report["max_abs_err"] <= 1e-6)
        and (report["max_rel_err"] <= 1e-5)
    )
    if return_records:
        report["records"] = records
    return report


def check_rollup_against_lake(
    cfg: MaterializeConfig, year: int, max_tickers: int = 8
) -> dict[str, Any]:
    """Re-aggregate regular 1m bars of a few tickers and compare with the lake 5m..4h bars.

    Early-close sessions are excluded (there the lake bars contain post-close prints).
    """
    state = _state(cfg)
    try:
        tickers = sorted(state["index"].tickers.tolist())[:max_tickers]
        where = " AND b.ticker IN (" + ", ".join(_sql_str(t) for t in tickers) + ")"
        early = _early_close_dates(cfg.market, year)
        if early:
            where += f" AND b.session_date NOT IN {_date_list_sql(early)}"
        stats = _new_stats()
        minutes = _load_regular_minutes(state, cfg.market, cfg.lake_file("1m", year), where, stats)
        minutes = _clean_minutes(minutes, stats)
        rep: dict[str, Any] = dict(
            bars_compared=0, ohlcv_mismatches=0, max_vwap_rel_err=0.0, by_tf={}
        )
        for tf in ROLLUP_STEP_MINUTES:
            mine = _rolled_bars(cfg.market, tf, minutes)
            lake = _load_lake_bars(state, cfg.market, cfg.lake_file(tf, year), where, stats)
            same_shape = mine["ti"].shape == lake["ti"].shape
            bad = 0
            vw_err = 0.0
            if same_shape:
                for k in ("ti", "si", "key", "o", "h", "l", "c", "v"):
                    bad += int(np.sum(mine[k] != lake[k]))
                if mine["vw"].size:
                    vw_err = float(np.max(np.abs(mine["vw"] - lake["vw"]) / np.abs(lake["vw"])))
            else:
                bad = abs(int(mine["ti"].shape[0]) - int(lake["ti"].shape[0])) or 1
            rep["by_tf"][tf] = dict(bars=int(lake["ti"].shape[0]), mismatches=bad, vwap_rel=vw_err)
            rep["bars_compared"] += int(lake["ti"].shape[0])
            rep["ohlcv_mismatches"] += bad
            rep["max_vwap_rel_err"] = max(rep["max_vwap_rel_err"], vw_err)
        return rep
    finally:
        _close_state()
        shutil.rmtree(cfg.out_dir / ".duckdb_tmp", ignore_errors=True)


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

_CAUSAL_POLICY: tuple[str, ...] = (
    "Every feature of session t uses only bars closed by the regular close of t.",
    "1m: only lake session_type == 0 bars, ordered by timestamp; no pre/post-market prints.",
    "Each bar is re-checked on the exchange-local clock derived from its UTC stamp: the local "
    "date must equal session_date and the minute must be inside regular hours (US 09:30-16:00 "
    "ET with bar-start stamps; CN 09:30-11:30 and 13:00-15:00 Shanghai with bar-end stamps).",
    "US 13:00 ET early closes: bars from 13:00 on are dropped and 5m..4h bars plus the daily "
    "rv_5m/VWAP inputs are re-aggregated from the truncated 1m bars (harvester formulas).",
    "1w/1mo/1y: a bar is usable from the first session dated on or after the last weekday of "
    "its ISO week / month / year (reference: last traded date of the ticker). The latest usable "
    "bar and up to three earlier bars of the ticker feed the reference macro formulas.",
    "1d VWAP input is raw_rth_vwap * close / raw_rth_close (adjusted units); the reference reads "
    "the raw-unit VWAP against back-adjusted OHLC.",
    "Groups with invalid OHLCV values or repeated bar keys are left masked, never repaired.",
)

_KNOWN_CAVEATS: tuple[str, ...] = (
    "1d/1w/1mo/1y bars are the back-adjusted audited daily series of the lake. Channel 5 "
    "(amihud_illiquidity) of those four timeframes uses adjusted close * adjusted volume, as "
    "the reference does, so it carries the dividend back-adjustment factor of later years; "
    "intraday timeframes use raw tape prices and are free of it.",
    "A weekly/monthly/yearly bar that ends in a holiday becomes usable one session later than "
    "a calendar-aware rule would allow (the rule never looks at later sessions).",
    "bar_completeness_entropy uses the reference expected bar counts (US session lengths) for "
    "both markets, so CN completeness saturates below 1.",
)


def _scan_block(
    block: Block,
    names: Sequence[str] = TIMEFRAMES_10,
    key: str = "observed_cells_by_timeframe",
) -> dict[str, Any]:
    """Chunked integrity pass: finite values, 0/1 mask, zero-filled masked cells."""
    n_t = int(block.features.shape[0])
    step = max(1, (256 << 20) // max(int(block.features[0].nbytes), 1))
    observed = np.zeros(len(names), dtype=np.int64)
    non_finite = bad_mask = masked_nonzero = 0
    for lo in range(0, n_t, step):
        feats = np.asarray(block.features[lo : lo + step])
        mask = np.asarray(block.mask[lo : lo + step])
        non_finite += int(feats.size - np.count_nonzero(np.isfinite(feats)))
        bad_mask += int(np.count_nonzero(mask > 1))
        masked_nonzero += int(np.count_nonzero(feats[mask == 0]))
        observed += mask.reshape(-1, mask.shape[-1]).sum(axis=0, dtype=np.int64)
    return dict(
        non_finite_values=non_finite,
        mask_values_not_0_or_1=bad_mask,
        nonzero_values_in_masked_cells=masked_nonzero,
        **{key: {name: int(observed[i]) for i, name in enumerate(names)}},
    )


def finalize_manifest(
    cfg: MaterializeConfig, verification: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check, hash and describe the block; writes ``manifest.json`` next to the arrays.

    Fails closed when the block is not aligned to the grid, holds a non-finite value, a mask
    value other than 0/1, a non-zero value in a masked cell, or a number of observed cells that
    differs from the progress record.
    """
    index = load_master_index(cfg.index_path)
    block = open_block(cfg.out_dir)
    if not np.array_equal(block.session_epochs, index.session_epochs) or (
        block.tickers.tolist() != index.tickers.tolist()
    ):
        raise ValueError(f"{cfg.out_dir} is not aligned to {cfg.index_path}")
    grid_check = _check_canonical_grid(cfg, index)
    units = block.progress["units"]
    slices = index.year_slices()
    coverage: dict[str, dict[str, float | None]] = {}
    totals: dict[str, float] = {}
    n_n = len(index.tickers)
    for tf in TIMEFRAMES_10:
        coverage[tf] = {}
        cells = 0
        for yr in sorted(slices):
            unit = units.get(f"{tf}/{yr}", {})
            done = unit.get("status") == "done"
            coverage[tf][str(yr)] = unit.get("coverage") if done else None
            cells += int(unit.get("stats", {}).get("observed_cells", 0)) if done else 0
        totals[tf] = round(cells / float(len(index.session_epochs) * n_n), 6)
    complete = all(
        units.get(f"{tf}/{yr}", {}).get("status") == "done" for tf in TIMEFRAMES_10 for yr in slices
    )
    integrity = _scan_block(block)
    recorded = {
        tf: sum(
            int(units[f"{tf}/{yr}"]["stats"]["observed_cells"])
            for yr in slices
            if units.get(f"{tf}/{yr}", {}).get("status") == "done"
        )
        for tf in TIMEFRAMES_10
    }
    integrity["observed_cells_match_progress"] = (
        recorded == integrity["observed_cells_by_timeframe"]
    )
    if (
        integrity["non_finite_values"]
        or integrity["mask_values_not_0_or_1"]
        or integrity["nonzero_values_in_masked_cells"]
        or not integrity["observed_cells_match_progress"]
    ):
        raise ValueError(f"block integrity check failed for {cfg.out_dir}: {integrity}")
    files = {}
    for name in ("features.npy", "mask.npy", "axes.npz"):
        path = cfg.out_dir / name
        files[name] = dict(bytes=int(path.stat().st_size), sha256=sha256_file(path))
    dropped: dict[str, int] = {}
    for unit in units.values():
        for k, v in unit.get("stats", {}).items():
            if k.startswith(("bars_dropped", "groups_dropped", "rows_dropped", "missing_input")):
                dropped[k] = dropped.get(k, 0) + int(v)
    epochs = index.session_epochs
    now = _now_iso()
    manifest: dict[str, Any] = dict(
        schema=SCHEMA_VERSION,
        schema_version=SCHEMA_VERSION,
        block="intraday_10tf",
        market=cfg.market,
        created_at=now,
        generated_utc=now,
        complete=bool(complete),
        shape=[int(x) for x in block.features.shape],
        dtype=str(block.features.dtype),
        dtype_features=str(block.features.dtype),
        mask_shape=[int(x) for x in block.mask.shape],
        mask_dtype=str(block.mask.dtype),
        dtype_mask=str(block.mask.dtype),
        # Grid identity: the reader compares these with the canonical panel grid.
        n_sessions=int(len(epochs)),
        n_tickers=int(n_n),
        n_assets=int(n_n),
        min_session_epoch_day=int(epochs[0]),
        max_session_epoch_day=int(epochs[-1]),
        min_session_date=_iso(int(epochs[0])),
        max_session_date=_iso(int(epochs[-1])),
        pre2024_epoch_day_limit=SEAL_EPOCH_DAY,
        session_epochs=[int(d) for d in epochs],
        session_epochs_sha256=session_epochs_sha256(epochs),
        tickers=index.tickers.tolist(),
        tickers_sha256=tickers_sha256(index.tickers.tolist()),
        tickers_sha256_definition="sha256(json.dumps(tickers).encode('utf-8')), i.e. the bytes of "
        "panels/{MKT}/tickers.json",
        session_epochs_sha256_definition="sha256(session_epochs.astype('<i8').tobytes())",
        canonical_grid=grid_check,
        master_index=dict(
            path=str(cfg.index_path),
            sha256=None if cfg.index_path.is_dir() else sha256_file(cfg.index_path),
        ),
        axes=dict(
            order=["session", "ticker", "timeframe", "feature"],
            file="axes.npz",
            n_sessions=int(len(epochs)),
            n_tickers=int(n_n),
            first_session=_iso(int(epochs[0])),
            last_session=_iso(int(epochs[-1])),
            master_index=str(cfg.index_path),
        ),
        batch_keys=dict(features=BATCH_KEY_FEATURES, observed_mask=BATCH_KEY_MASK),
        timeframes=list(TIMEFRAMES_10),
        feature_names=list(FEATURES_PER_TF_10),
        normalization="none stored: raw clipped estimators; the adapter applies asinh itself",
        mask_semantics="1 = timeframe observed for (session, ticker); 0 = all 16 channels are 0",
        seal=dict(
            seal_date=SEAL_DATE,
            max_session_epoch_day=int(index.session_epochs.max()),
            max_session_date=_iso(int(index.session_epochs.max())),
            year_files_opened_max=int(max(slices)),
        ),
        causal_policy=list(_CAUSAL_POLICY),
        known_caveats=list(_KNOWN_CAVEATS),
        integrity=integrity,
        coverage_by_timeframe=totals,
        coverage_by_timeframe_year=coverage,
        dropped_inputs=dropped,
        units=units,
        files=files,
        inputs=dict(
            lake_root=str(cfg.lake_root),
            weekly_path=str(cfg.weekly_path),
            index_path=str(cfg.index_path),
        ),
        verification=verification,
        versions=dict(numpy=np.__version__, duckdb=duckdb.__version__, pyarrow=pa.__version__),
    )
    if cfg.causal_prefix and block.presence_i8 is not None and block.absent_reason_u8 is not None:
        manifest["presence_shape"] = [int(x) for x in block.presence_i8.shape]
        manifest["presence_dtype"] = str(block.presence_i8.dtype)
        manifest["absent_reason_shape"] = [int(x) for x in block.absent_reason_u8.shape]
        manifest["absent_reason_dtype"] = str(block.absent_reason_u8.dtype)
    _atomic_write_json(manifest, cfg.out_dir / "manifest.json")
    return manifest


# ---------------------------------------------------------------------------
# Intra-session trajectory block (companion of the 10-timeframe block)
# ---------------------------------------------------------------------------

_TRAJ_POLICY: tuple[str, ...] = (
    "Sub-bar s of session t is the regular-hours 30m bar with lake bar_idx == s (fixed exchange "
    "clock, see sub_bar_names); a sub-bar without prints is 0 with mask 0.",
    "Only 1m bars of the regular session that are closed at the regular close enter (same "
    "selection and exchange-clock check as the intraday_10tf block).",
    "US: sub-bar k covers [09:30 + 30k, 10:00 + 30k) ET from 1m bars stamped at their start; the "
    "last one (12, 15:30-16:00) ends with the 15:59 bar, which closes at 16:00:00. Prints "
    "stamped 16:00 or later (closing auction included) never enter.",
    "US 13:00 ET early closes: the session is cut at 13:00, sub-bars are re-aggregated from the "
    "truncated 1m bars, the last sub-bar is 6 (12:30-13:00) and sub-bars 7..12 stay masked.",
    "CN: 1m stamps carry the bar end; sub-bars are 09:30-10:00 (opening auction print "
    "included), ..., 14:30-15:00; the last one ends with the bar stamped 15:00 (closing auction "
    "included).",
    "The six channels are the per-slice formulas of the reference builder applied to one 30m "
    "bar; the session volume used for the volume share is the sum over its closed regular bars.",
    "Deviation from the reference: when a session has fewer than S bars the reference spreads "
    "them by rank (slot = rank * S // m); here every bar keeps its clock slot. With all S bars "
    "both layouts are identical.",
)


def trajectory_slices(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
    *,
    causal_prefix: bool = False,
    tod_vol_ref: np.ndarray | None = None,
    use_v15_8ch: bool = False,
    slots: np.ndarray | None = None,
) -> np.ndarray:
    """Trajectory channels of every bar of consecutive session groups.

    When ``causal_prefix=True`` and ``use_v15_8ch=True`` (sealed §12.5 V15 block),
    delegates to ``build_causal_intraday_traj_v15_8ch_array`` returning ``float32 [B, 8]``
    (separating Denominator A cumulative prefix share using physical ``slot + 1`` when
    ``slots`` is passed, and Denominator B trailing median TOD!).
    When ``causal_prefix=True`` and ``use_v15_8ch=False``, delegates to 6-channel
    ``build_causal_intraday_traj_v3`` returning ``float32 [B, 6]``.
    When ``causal_prefix=False`` (legacy ``EOD_ONLY_LEGACY`` mode), reproduces the v11
    reference bit-for-bit for backwards-compatibility tests.
    """
    if causal_prefix:
        if use_v15_8ch:
            from mars_titan.v15.data_pipeline.causal_intraday_prefix import (
                build_causal_intraday_traj_v15_8ch_array,
            )

            return build_causal_intraday_traj_v15_8ch_array(
                n_slices,
                counts,
                open_p,
                high_p,
                low_p,
                close_p,
                volume,
                vwap,
                slots=slots,
                tod_vol_median_ref=tod_vol_ref,
            )
        from mars_titan.v15.data_pipeline.causal_intraday_prefix import (
            build_causal_intraday_traj_v3,
        )

        return build_causal_intraday_traj_v3(
            n_slices,
            counts,
            open_p,
            high_p,
            low_p,
            close_p,
            volume,
            vwap,
            slots=slots,
            tod_vol_ref=tod_vol_ref,
        )

    counts = np.asarray(counts, dtype=np.int64)
    out = np.zeros((int(counts.sum()), len(TRAJ_FEATURES_6)), dtype=np.float32)
    if counts.shape[0] == 0:
        return out
    if np.any(counts < 1) or np.any(counts > n_slices):
        raise ValueError("every session needs between 1 and n_slices bars")
    o_in = np.asarray(open_p, dtype=np.float64)
    c_in = np.asarray(close_p, dtype=np.float64)
    if out.shape[0] != c_in.shape[0]:
        raise ValueError("counts do not add up to the number of bars")
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    gid = np.repeat(np.arange(counts.shape[0]), counts)
    vol = np.maximum(np.asarray(volume, dtype=np.float64), 0.0)
    tot = np.zeros(counts.shape[0], dtype=np.float64)
    for j in range(int(counts.max())):  # left-to-right sum, as Python's sum() in the reference
        has = counts > j
        tot[has] = tot[has] + vol[starts[has] + j]
    tot_vol = np.maximum(tot, 1e-8)[gid]
    with np.errstate(all="ignore"):
        o = np.maximum(o_in, 1e-8)
        c = np.maximum(c_in, 1e-8)
        h = np.maximum(np.maximum(np.asarray(high_p, dtype=np.float64), o), c)
        lo = np.maximum(np.minimum(np.minimum(np.asarray(low_p, dtype=np.float64), o), c), 1e-8)
        span = np.maximum(h - lo, 1e-8 * c)
        vw = np.asarray(vwap, dtype=np.float64)
        px = np.where(np.isfinite(vw) & (vw > 0.0), vw, c_in)
        weight = np.maximum(vol, 1.0)
        s_vwap = (px * weight) / np.maximum(weight, 1e-8)
        sl_ret = _safe_clip(np.log(c / o), -3.0, 3.0)
        sl_hl = _safe_clip(np.log(h / lo), 0.0, 3.0)
        share = vol / tot_vol
        out[:, 0] = sl_ret
        out[:, 1] = sl_hl
        out[:, 2] = _safe_clip((c - s_vwap) / span, -2.0, 2.0)
        out[:, 3] = _safe_clip(np.log1p(share * float(n_slices)), 0.0, 4.0)
        out[:, 4] = _safe_clip((((c - lo) - (h - c)) / span) * share, -1.0, 1.0)
        out[:, 5] = _safe_clip(1.0 - np.abs(sl_ret) / np.maximum(sl_hl, 1e-6), 0.0, 1.0)
    return out


def trajectory_slices_causal(
    n_slices: int,
    counts: np.ndarray,
    open_p: np.ndarray,
    high_p: np.ndarray,
    low_p: np.ndarray,
    close_p: np.ndarray,
    volume: np.ndarray,
    vwap: np.ndarray,
    *,
    tod_vol_ref: np.ndarray | None = None,
    slots: np.ndarray | None = None,
) -> np.ndarray:
    """Strictly causal prefix intraday trajectory slices (``causal_prefix=True``)."""
    return trajectory_slices(
        n_slices,
        counts,
        open_p,
        high_p,
        low_p,
        close_p,
        volume,
        vwap,
        causal_prefix=True,
        tod_vol_ref=tod_vol_ref,
        slots=slots,
    )


def _trajectory_chunk_task(payload: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: trajectory cells of one chunk of 30m bars of one year."""
    cfg = MaterializeConfig(**payload["cfg"])
    year, source, where = int(payload["year"]), payload["source"], payload["where"]
    state = _state(cfg)
    stats = _new_stats()
    stats["chunks"] = 1
    if source == "lake_tf":
        path = cfg.lake_file(TRAJ_SOURCE_TF, year)
        bars = _load_lake_bars(
            state,
            cfg.market,
            path,
            where,
            stats,
            validate_slot_clock=cfg.causal_prefix,
            tf_step_minutes=ROLLUP_STEP_MINUTES[TRAJ_SOURCE_TF] if cfg.causal_prefix else None,
        )
    elif source == "rollup":
        minutes = _load_regular_minutes(
            state,
            cfg.market,
            cfg.lake_file("1m", year),
            where,
            stats,
            drop_null_clock=cfg.causal_prefix,
        )
        cleaned = (
            _clean_minutes_causal_prefix(minutes, stats)
            if cfg.causal_prefix
            else _clean_minutes(minutes, stats)
        )
        bars = _rolled_bars(cfg.market, TRAJ_SOURCE_TF, cleaned)
    else:
        raise ValueError(f"unknown chunk source: {source}")
    n_slices = TRAJ_SLICES[cfg.market]
    if cfg.causal_prefix:
        # 2A-P0-1: Per-bar causal grouping (afternoon corruption NEVER drops morning bars!)
        counts, g_ti, g_si, keep = _group_sessions_causal_prefix(bars, n_slices, stats)
        if counts.shape[0] == 0:
            return dict(stats=stats, cells=None)
        from mars_titan.v15.data_pipeline.causal_intraday_prefix import (
            build_causal_intraday_traj_v15_8ch,
        )

        slot = bars["key"][keep]
        # 3A-P1-3: pass physical exchange `slots` so Denominator A uses `slot + 1` (spec §12.5 L603)
        res8 = build_causal_intraday_traj_v15_8ch(
            n_slices,
            counts,
            bars["o"][keep],
            bars["h"][keep],
            bars["l"][keep],
            bars["c"][keep],
            bars["v"][keep],
            bars["vw"][keep],
            slots=slot,
        )
        stats["bars_used"] += int(slot.shape[0])
        stats["observed_cells"] += int(counts.shape[0])
        cells = (
            np.repeat(g_si, counts),
            np.repeat(g_ti, counts),
            slot,
            res8.features,
            np.asarray(bars["v"][keep], dtype=np.float64),
            res8.presence_i8,
            res8.absent_reason_u8,
        )
        return dict(stats=stats, cells=cells)

    counts, g_ti, g_si, keep = _group_sessions(bars, stats)
    if counts.shape[0] == 0:
        return dict(stats=stats, cells=None)
    slot = bars["key"][keep]
    gid = np.repeat(np.arange(counts.shape[0]), counts)
    bad = np.zeros(counts.shape[0], dtype=bool)
    bad[gid[(slot < 0) | (slot >= n_slices)]] = True  # never repaired: the session stays masked
    stats["groups_dropped_invalid_values"] += int(bad.sum())
    rows = ~bad[gid]
    good = ~bad
    feats = trajectory_slices(
        n_slices,
        counts[good],
        bars["o"][keep][rows],
        bars["h"][keep][rows],
        bars["l"][keep][rows],
        bars["c"][keep][rows],
        bars["v"][keep][rows],
        bars["vw"][keep][rows],
        causal_prefix=False,
        use_v15_8ch=False,
    )
    stats["bars_used"] += int(rows.sum())
    stats["observed_cells"] += int(good.sum())
    cells = (
        np.repeat(g_si[good], counts[good]),
        np.repeat(g_ti[good], counts[good]),
        slot[rows],
        feats,
        None,
        None,
        None,
    )
    return dict(stats=stats, cells=cells)


def _trajectory_schema_and_features(cfg: MaterializeConfig) -> tuple[str, str, tuple[str, ...]]:
    if cfg.causal_prefix:
        return TRAJ_V15_SCHEMA_VERSION, TRAJ_V15_BLOCK_NAME, TRAJ_CAUSAL_FEATURES_8
    return TRAJ_SCHEMA_VERSION, TRAJ_BLOCK_NAME, TRAJ_FEATURES_6


def _trajectory_specs(cfg: MaterializeConfig, index: MasterIndex) -> tuple[Any, ...]:
    n_t, n_n, n_s = len(index.session_epochs), len(index.tickers), TRAJ_SLICES[cfg.market]
    _, _, feat_names = _trajectory_schema_and_features(cfg)
    specs: list[tuple[str, Any, tuple[int, ...]]] = [
        ("features.npy", np.float32, (n_t, n_n, n_s, len(feat_names))),
        ("mask.npy", np.uint8, (n_t, n_n, n_s)),
    ]
    if cfg.causal_prefix:
        specs.append(("presence_i8.npy", np.int8, (n_t, n_n, n_s, len(feat_names))))
        specs.append(("absent_reason_u8.npy", np.uint8, (n_t, n_n, n_s, len(feat_names))))
    return tuple(specs)


TRAJ_V15_TOD_CAUSALITY_V: int = 2


def _save_tod_ring_state(
    out_dir: Path,
    tod_vol_ring: np.ndarray,
    tod_pos: int,
    last_completed_year: int,
    ring_last_session_day: int,
) -> None:
    tmp = out_dir / ".tod_ring_state.tmp.npz"
    dst = out_dir / ".tod_ring_state.npz"
    np.savez(
        tmp,
        tod_vol_ring=np.asarray(tod_vol_ring, dtype=np.float64),
        tod_pos=np.asarray([int(tod_pos)], dtype=np.int64),
        last_completed_year=np.asarray([int(last_completed_year)], dtype=np.int64),
        ring_last_session_day=np.asarray([int(ring_last_session_day)], dtype=np.int64),
        tod_ring_causality_v=np.asarray([int(TRAJ_V15_TOD_CAUSALITY_V)], dtype=np.int64),
    )
    os.replace(tmp, dst)


def _warm_start_tod_ring_from_prior_years(
    cfg: MaterializeConfig,
    slices: dict[int, tuple[int, int]],
    prior_years: list[int],
    n_n: int,
    n_s: int,
    tod_window: int,
) -> tuple[np.ndarray, int]:
    """Deterministically reconstruct trailing ``tod_window`` volume ring from prior years."""
    ring = np.full((tod_window, n_n, n_s), np.nan, dtype=np.float64)
    total_sessions = sum(slices[y][1] - slices[y][0] for y in prior_years)
    if total_sessions == 0:
        return ring, 0
    # Only need to scan enough trailing years to cover the last `tod_window` sessions!
    tail_years: list[int] = []
    acc = 0
    for y in reversed(prior_years):
        tail_years.append(y)
        acc += slices[y][1] - slices[y][0]
        if acc >= tod_window:
            break
    tail_years.reverse()
    pos_start = total_sessions - acc
    pos = pos_start
    for yr in tail_years:
        t0, t1 = slices[yr]
        vol_yr = np.full((t1 - t0, n_n, n_s), np.nan, dtype=np.float64)
        mask_yr = np.zeros((t1 - t0, n_n, n_s), dtype=np.uint8)
        for task in _intraday_tasks(cfg, TRAJ_SOURCE_TF, yr):
            res = _trajectory_chunk_task(task)
            if res["cells"] is not None:
                si, ti, slot, _c, vols, _p, _r = res["cells"]
                mask_yr[si - t0, ti, slot] = 1
                if vols is not None:
                    vol_yr[si - t0, ti, slot] = vols
        for dt_i in range(t1 - t0):
            obs_t = mask_yr[dt_i] > 0
            # 4A-P1-3 (spec §12.5 L604): preserve observed zero volume (0.0) in TOD ring!
            v_push = np.where(
                obs_t & np.isfinite(vol_yr[dt_i]) & (vol_yr[dt_i] >= 0.0),
                vol_yr[dt_i],
                np.nan,
            )
            ring[pos % tod_window] = v_push
            pos += 1
    return ring, total_sessions


def materialize_trajectory_block(
    cfg: MaterializeConfig,
    years: Iterable[int] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Materialize (or resume) the trajectory block in ``cfg.out_dir``; returns the progress.

    When ``cfg.causal_prefix=True``, materializes the versioned §12.5 **8-channel** causal
    block ``intraday_traj_causal_v15`` (``[T, N, S, 8]``, including strictly lagged
    trailing-20d MEDIAN TOD volume ratio in channel 4, per-channel ``presence_i8.npy`` &
    ``absent_reason_u8.npy``, and persistent ``.tod_ring_state.npz`` across resumes!).
    When ``cfg.causal_prefix=False``, materializes legacy ``EOD_ONLY_LEGACY`` ``[T, N, S, 6]``.
    """
    say = log or (lambda _msg: None)
    index = load_master_index(cfg.index_path)
    traj_schema, _, traj_feat_names = _trajectory_schema_and_features(cfg)
    n_f = len(traj_feat_names)
    _ensure_block(cfg, index, _trajectory_specs(cfg, index), traj_schema)
    progress = _load_progress(cfg, traj_schema)
    slices = index.year_slices()
    all_index_years = sorted(slices)
    year_list = all_index_years if years is None else sorted(int(y) for y in years)
    year_list = [y for y in year_list if y in slices]
    n_n, n_s = len(index.tickers), TRAJ_SLICES[cfg.market]
    units = progress["units"]
    progress_path = cfg.out_dir / "progress.json"
    # Strictly lagged trailing-20d volume ring buffer for causal TOD median (channel 4)
    tod_window = 20
    tod_vol_ring = np.full((tod_window, n_n, n_s), np.nan, dtype=np.float64)
    tod_pos = 0
    tod_last_year: int | None = None
    ring_last_session_day: int | None = None
    tod_state_path = cfg.out_dir / ".tod_ring_state.npz"
    if cfg.causal_prefix and tod_state_path.is_file():
        with np.load(tod_state_path, allow_pickle=False) as z:
            r_loaded = np.asarray(z["tod_vol_ring"], dtype=np.float64)
            ring_v = int(z["tod_ring_causality_v"][0]) if "tod_ring_causality_v" in z.files else 0
            # 2A-P1-1 (P0): ONLY reuse persisted ring state when BOTH the ring file AND the
            # corresponding completed unit in progress.json carry tod_ring_causality_v >= 2!
            if (
                r_loaded.shape == (tod_window, n_n, n_s)
                and ring_v >= TRAJ_V15_TOD_CAUSALITY_V
                and "last_completed_year" in z.files
                and "ring_last_session_day" in z.files
            ):
                cand_yr = int(z["last_completed_year"][0])
                cand_unit = units.get(f"traj/{cand_yr}", {})
                cand_obs = (
                    int(cand_unit.get("stats", {}).get("observed_slices", 0))
                    if isinstance(cand_unit, dict) and isinstance(cand_unit.get("stats"), dict)
                    else 0
                )
                if (
                    isinstance(cand_unit, dict)
                    and cand_unit.get("status") == "done"
                    and int(cand_unit.get("tod_ring_causality_v", 0)) >= TRAJ_V15_TOD_CAUSALITY_V
                    and cand_obs > 0
                ):
                    tod_vol_ring = r_loaded
                    tod_pos = int(z["tod_pos"][0])
                    tod_last_year = cand_yr
                    ring_last_session_day = int(z["ring_last_session_day"][0])

    if cfg.causal_prefix:
        from mars_titan.v15.contracts.types import EraTag, LabelAbsentReason

        tag_fresh = int(EraTag.FRESH)
        tag_stale = int(EraTag.STALE_PIT)
        reas_ok = int(LabelAbsentReason.OK)
        reas_missing = int(LabelAbsentReason.DATA_MISSING)
        reas_zero_scale = int(LabelAbsentReason.ZERO_SCALE_DEGENERATE)
    else:
        tag_fresh = 1
        tag_stale = 0
        reas_ok = 0
        reas_missing = 8
        reas_zero_scale = 9

    pool: ProcessPoolExecutor | None = None
    if cfg.workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=cfg.workers, mp_context=get_context("spawn"), initializer=_worker_init
        )
    try:
        for yr in year_list:
            key = f"traj/{yr}"
            unit_existing = units.get(key, {})
            unit_done = unit_existing.get("status") == "done"
            if cfg.causal_prefix:
                # 2A-P1-1 (P0) & 3A-P1-1: Pre-fix completed causal units lacking
                # tod_ring_causality_v >= 2 OR recording 0 observed slices MUST be rebuilt cleanly!
                obs_existing = int(unit_existing.get("stats", {}).get("observed_slices", 0))
                unit_done = (
                    unit_done
                    and int(unit_existing.get("tod_ring_causality_v", 0))
                    >= TRAJ_V15_TOD_CAUSALITY_V
                    and obs_existing > 0
                )
            if unit_done:
                continue
            t0, t1 = slices[yr]
            # 2A-P1-1 (P0): Strictly enforce ring causality for ALL resume/backfill orders!
            # If backfilling the first index year (expected_prev is None), ALWAYS reset to an
            # empty ring so a saved future-year ring can NEVER contaminate earlier features!
            if cfg.causal_prefix:
                year_first_day = int(index.session_epochs[t0])
                prior_years = [y for y in all_index_years if y < yr]
                expected_prev = prior_years[-1] if prior_years else None
                if expected_prev is None:
                    tod_vol_ring = np.full((tod_window, n_n, n_s), np.nan, dtype=np.float64)
                    tod_pos = 0
                    tod_last_year = None
                    ring_last_session_day = None
                elif (
                    tod_last_year != expected_prev
                    or ring_last_session_day is None
                    or ring_last_session_day >= year_first_day
                ):
                    tod_vol_ring, tod_pos = _warm_start_tod_ring_from_prior_years(
                        cfg, slices, prior_years, n_n, n_s, tod_window
                    )
                    tod_last_year = expected_prev
                    ring_last_session_day = int(index.session_epochs[slices[expected_prev][1] - 1])
            t_start = time.monotonic()
            units[key] = dict(status="running", started_at=_now_iso())
            _atomic_write_json(progress, progress_path)
            feats = np.zeros((t1 - t0, n_n, n_s, n_f), dtype=np.float32)
            mask = np.zeros((t1 - t0, n_n, n_s), dtype=np.uint8)
            vol_yr = (
                np.full((t1 - t0, n_n, n_s), np.nan, dtype=np.float64)
                if cfg.causal_prefix
                else None
            )
            pres_yr = (
                np.full((t1 - t0, n_n, n_s, n_f), tag_stale, dtype=np.int8)
                if cfg.causal_prefix
                else None
            )
            reas_yr = (
                np.full((t1 - t0, n_n, n_s, n_f), reas_missing, dtype=np.uint8)
                if cfg.causal_prefix
                else None
            )
            stats = _new_stats()
            tasks = _intraday_tasks(cfg, TRAJ_SOURCE_TF, yr)
            stats["missing_input_file"] = int(not tasks)
            if cfg.causal_prefix and not tasks:
                # 2A-P1-1 & 3A-P1-1: Clear any stale pre-v2 bytes on disk BEFORE marking
                # missing_input so stale feature/mask slices can NEVER remain readable!
                fm = np.load(cfg.out_dir / "features.npy", mmap_mode="r+")
                mm = np.load(cfg.out_dir / "mask.npy", mmap_mode="r+")
                fm[t0:t1] = feats
                mm[t0:t1] = mask
                fm.flush()
                mm.flush()
                del fm, mm
                if pres_yr is not None and reas_yr is not None:
                    pm = np.load(cfg.out_dir / "presence_i8.npy", mmap_mode="r+")
                    rm = np.load(cfg.out_dir / "absent_reason_u8.npy", mmap_mode="r+")
                    pm[t0:t1] = pres_yr
                    rm[t0:t1] = reas_yr
                    pm.flush()
                    rm.flush()
                    del pm, rm
                stats["sessions"] = t1 - t0
                stats["observed_slices"] = 0
                units[key] = dict(
                    status="missing_input",
                    finished_at=_now_iso(),
                    year_batch_seconds=round(time.monotonic() - t_start, 3),
                    coverage=0.0,
                    observed_by_sub_bar=[0] * n_s,
                    stats=stats,
                )
                _atomic_write_json(progress, progress_path)
                say(f"[{cfg.market}] traj {yr} missing source lake files (status=missing_input)")
                del feats, mask, pres_yr, reas_yr
                continue
            results = (
                (
                    fut.result()
                    for fut in as_completed([pool.submit(_trajectory_chunk_task, t) for t in tasks])
                )
                if pool
                else (_trajectory_chunk_task(task) for task in tasks)
            )
            for res in results:
                _merge_stats(stats, res["stats"])
                if res["cells"] is not None:
                    si, ti, slot, cells, vols, c_pres, c_reas = res["cells"]
                    feats[si - t0, ti, slot, :] = cells
                    mask[si - t0, ti, slot] = 1
                    if vol_yr is not None and vols is not None:
                        vol_yr[si - t0, ti, slot] = vols
                    if pres_yr is not None and c_pres is not None:
                        pres_yr[si - t0, ti, slot, :] = c_pres
                    if reas_yr is not None and c_reas is not None:
                        reas_yr[si - t0, ti, slot, :] = c_reas
            per_slot = mask.reshape(-1, n_s).sum(axis=0, dtype=np.int64)
            n_obs_slices = int(per_slot.sum())
            if cfg.causal_prefix and n_obs_slices == 0:
                # 3A-P1-1: An existing 0-row (or all-dropped) parquet MUST NOT be marked "done"
                # nor overwrite/advance persisted TOD ring state!
                fm = np.load(cfg.out_dir / "features.npy", mmap_mode="r+")
                mm = np.load(cfg.out_dir / "mask.npy", mmap_mode="r+")
                fm[t0:t1] = feats
                mm[t0:t1] = mask
                fm.flush()
                mm.flush()
                del fm, mm
                if pres_yr is not None and reas_yr is not None:
                    pm = np.load(cfg.out_dir / "presence_i8.npy", mmap_mode="r+")
                    rm = np.load(cfg.out_dir / "absent_reason_u8.npy", mmap_mode="r+")
                    pm[t0:t1] = pres_yr
                    rm[t0:t1] = reas_yr
                    pm.flush()
                    rm.flush()
                    del pm, rm
                stats["sessions"] = t1 - t0
                stats["observed_slices"] = 0
                units[key] = dict(
                    status="empty_input",
                    finished_at=_now_iso(),
                    year_batch_seconds=round(time.monotonic() - t_start, 3),
                    coverage=0.0,
                    observed_by_sub_bar=[0] * n_s,
                    stats=stats,
                )
                _atomic_write_json(progress, progress_path)
                say(
                    f"[{cfg.market}] traj {yr} yielded 0 observed slices "
                    "(status=empty_input; not marking done)"
                )
                del feats, mask, pres_yr, reas_yr
                continue
            if cfg.causal_prefix and vol_yr is not None:
                # Populate channel 4 (slice_log_tod_vol_ratio) strictly from prior sessions < t!
                for dt_i in range(t1 - t0):
                    obs_t = mask[dt_i] > 0
                    if np.any(obs_t):
                        if tod_pos >= 3:
                            hist = tod_vol_ring[: min(tod_pos, tod_window)]
                            # 4A-P1-3 (spec §12.5 L604): count ALL finite non-negative observed
                            # volumes (including 0.0!); zero median -> ZERO_SCALE_DEGENERATE!
                            cnt = np.sum(np.isfinite(hist) & (hist >= 0.0), axis=0)
                            elig_tod = obs_t & (cnt >= 3)
                            if np.any(elig_tod):
                                med = np.full(cnt.shape, np.nan, dtype=np.float64)
                                med[elig_tod] = np.nanmedian(hist[:, elig_tod], axis=0)
                                ok_tod = elig_tod & np.isfinite(med) & (med > 0.0)
                                zero_tod = elig_tod & np.isfinite(med) & (med <= 0.0)
                                if np.any(ok_tod):
                                    ratio = vol_yr[dt_i][ok_tod] / med[ok_tod]
                                    feats[dt_i, :, :, 4][ok_tod] = np.clip(
                                        np.log1p(np.maximum(ratio, 0.0)), 0.0, 4.0
                                    ).astype(np.float32)
                                    if pres_yr is not None:
                                        pres_yr[dt_i, :, :, 4][ok_tod] = tag_fresh
                                    if reas_yr is not None:
                                        reas_yr[dt_i, :, :, 4][ok_tod] = reas_ok
                                if np.any(zero_tod):
                                    feats[dt_i, :, :, 4][zero_tod] = 0.0
                                    if pres_yr is not None:
                                        pres_yr[dt_i, :, :, 4][zero_tod] = tag_stale
                                    if reas_yr is not None:
                                        reas_yr[dt_i, :, :, 4][zero_tod] = reas_zero_scale
                    # Push session dt_i volumes AFTER computing channel 4 (strictly lagged!)
                    # Preserve observed 0.0 volume in ring (4A-P1-3)!
                    v_push = np.where(
                        obs_t & np.isfinite(vol_yr[dt_i]) & (vol_yr[dt_i] >= 0.0),
                        vol_yr[dt_i],
                        np.nan,
                    )
                    tod_vol_ring[tod_pos % tod_window] = v_push
                    tod_pos += 1
            fm = np.load(cfg.out_dir / "features.npy", mmap_mode="r+")
            mm = np.load(cfg.out_dir / "mask.npy", mmap_mode="r+")
            fm[t0:t1] = feats
            mm[t0:t1] = mask
            fm.flush()
            mm.flush()
            del fm, mm
            if cfg.causal_prefix and pres_yr is not None and reas_yr is not None:
                pm = np.load(cfg.out_dir / "presence_i8.npy", mmap_mode="r+")
                rm = np.load(cfg.out_dir / "absent_reason_u8.npy", mmap_mode="r+")
                pm[t0:t1] = pres_yr
                rm[t0:t1] = reas_yr
                pm.flush()
                rm.flush()
                del pm, rm
                # Persist TOD ring state atomically BEFORE marking year done (2A-P1-1)!
                yr_last_day = int(index.session_epochs[t1 - 1])
                _save_tod_ring_state(cfg.out_dir, tod_vol_ring, tod_pos, yr, yr_last_day)
                tod_last_year = yr
                ring_last_session_day = yr_last_day
            stats["sessions"] = t1 - t0
            stats["observed_slices"] = n_obs_slices
            coverage = stats["observed_cells"] / float((t1 - t0) * n_n)
            unit_rec: dict[str, Any] = dict(
                status="done",
                finished_at=_now_iso(),
                year_batch_seconds=round(time.monotonic() - t_start, 3),
                coverage=round(coverage, 6),
                observed_by_sub_bar=[int(x) for x in per_slot],
                stats=stats,
            )
            if cfg.causal_prefix:
                unit_rec["tod_ring_causality_v"] = TRAJ_V15_TOD_CAUSALITY_V
            units[key] = unit_rec
            _atomic_write_json(progress, progress_path)
            say(
                f"[{cfg.market}] traj {yr} done in {units[key]['year_batch_seconds']:.1f}s "
                f"rows={stats['rows_read']} sessions_with_bars={stats['observed_cells']} "
                f"cov={coverage:.3f}"
            )
            del feats, mask, pres_yr, reas_yr
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        _close_state()
        shutil.rmtree(cfg.out_dir / ".duckdb_tmp", ignore_errors=True)
    return progress


def _fetch_causal_30m_bars_for_pairs(
    con: duckdb.DuckDBPyConnection,
    cfg: MaterializeConfig,
    index: MasterIndex,
    utc_off: np.ndarray,
    last_min: np.ndarray,
    year: int,
    tickers: Sequence[str],
    days: Sequence[str],
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    """Independently load per-bar causally cleaned 30m bars for selected (ticker, date) pairs."""
    if not tickers or not days:
        return {}
    n_slices = TRAJ_SLICES[cfg.market]
    step = ROLLUP_STEP_MINUTES[TRAJ_SOURCE_TF]
    date_to_si = {d: i for i, d in enumerate(index.session_dates)}
    tk_to_ti = {str(tk): i for i, tk in enumerate(index.tickers)}
    t_sql = "(" + ", ".join(_sql_str(t) for t in sorted(set(tickers))) + ")"
    early_set = set(_early_close_dates(cfg.market, year))
    normal_days = sorted(d for d in set(days) if d not in early_set)
    early_days = sorted(d for d in set(days) if d in early_set)

    out: dict[tuple[str, str], dict[str, np.ndarray]] = {}

    def _store_cleaned(bars: dict[str, np.ndarray]) -> None:
        stats_tmp = _new_stats()
        counts, g_ti, g_si, keep = _group_sessions_causal_prefix(bars, n_slices, stats_tmp)
        if counts.shape[0] == 0:
            return
        offs = np.concatenate(([0], np.cumsum(counts)))
        k_sl = bars["key"][keep]
        o_sl = bars["o"][keep]
        h_sl = bars["h"][keep]
        l_sl = bars["l"][keep]
        c_sl = bars["c"][keep]
        v_sl = bars["v"][keep]
        vw_sl = bars["vw"][keep]
        for g_i in range(counts.shape[0]):
            s0, s1 = int(offs[g_i]), int(offs[g_i + 1])
            tk_s = str(index.tickers[int(g_ti[g_i])])
            d_s = index.session_dates[int(g_si[g_i])]
            out[(tk_s, d_s)] = dict(
                slot=k_sl[s0:s1],
                o=o_sl[s0:s1],
                h=h_sl[s0:s1],
                l=l_sl[s0:s1],
                c=c_sl[s0:s1],
                v=v_sl[s0:s1],
                vw=vw_sl[s0:s1],
            )

    p30 = cfg.lake_file(TRAJ_SOURCE_TF, year)
    if normal_days and p30.exists():
        # 3A-P1-3: Validate physical Parquet schema of bar_idx BEFORE DuckDB BIGINT cast!
        _assert_parquet_bar_idx_is_integer(p30)
        d_sql = _date_list_sql(normal_days)
        sql = (
            "SELECT b.ticker AS tk, CAST(b.session_date AS VARCHAR) AS sd, "
            "CAST(b.bar_idx AS BIGINT) AS bar_idx, "
            "epoch_ms(b.bar_start_utc) AS t0_ms, epoch_ms(b.bar_end_utc) AS t1_ms, "
            "b.open AS o, b.high AS h, b.low AS l, b.close AS c, b.volume AS v, b.vwap AS vw "
            f"FROM read_parquet({_sql_str(p30.as_posix())}) b "
            f"WHERE b.session_date < {_sql_str(SEAL_DATE)} "
            f"AND b.ticker IN {t_sql} AND b.session_date IN {d_sql} "
            "ORDER BY b.ticker, b.session_date, bar_idx"
        )
        raw = con.execute(sql).fetchnumpy()
        n = len(raw["tk"])
        if n > 0:
            ti = np.array([tk_to_ti[str(x)] for x in raw["tk"]], dtype=np.int64)
            si = np.array([date_to_si[str(x)[:10]] for x in raw["sd"]], dtype=np.int64)
            t0_ms, ok_t0 = _i64_nullable(raw["t0_ms"])
            t1_ms, ok_t1 = _i64_nullable(raw["t1_ms"])
            bar_idx, ok_bi = _i64_nullable(raw["bar_idx"])
            ok_keys = ok_t0 & ok_t1 & ok_bi
            ep = index.session_epochs[si]
            m0, mis0, out0, aft0 = _classify_clock(
                cfg.market, t0_ms // 60_000, ep, utc_off[si], last_min[si]
            )
            m1, mis1, out1, aft1 = _classify_clock(
                cfg.market, t1_ms // 60_000, ep, utc_off[si], last_min[si]
            )
            keep = ok_keys & ~(mis0 | mis1 | out0 | out1 | aft0 | aft1)
            s0 = _rth_minute_index(cfg.market, m0) // step
            s1 = _rth_minute_index(cfg.market, m1) // step
            keep &= (t1_ms >= t0_ms) & (s0 == bar_idx) & (s1 == bar_idx)
            # Re-sort by (ti, si, bar_idx) to match canonical chunk ordering
            idx_k = np.flatnonzero(keep)
            if idx_k.size > 0:
                ord_k = np.lexsort((bar_idx[idx_k], si[idx_k], ti[idx_k]))
                sel = idx_k[ord_k]
                _store_cleaned(
                    dict(
                        ti=ti[sel],
                        si=si[sel],
                        key=bar_idx[sel],
                        o=_f64(raw["o"])[sel],
                        h=_f64(raw["h"])[sel],
                        l=_f64(raw["l"])[sel],
                        c=_f64(raw["c"])[sel],
                        v=_f64(raw["v"])[sel],
                        vw=_f64(raw["vw"])[sel],
                    )
                )

    p1m = cfg.lake_file("1m", year)
    if early_days and p1m.exists():
        d_sql = _date_list_sql(early_days)
        sql = (
            "SELECT b.ticker AS tk, CAST(b.session_date AS VARCHAR) AS sd, "
            "epoch_ms(b.timestamp_utc) AS ts_ms, "
            "b.open AS o, b.high AS h, b.low AS l, b.close AS c, b.volume AS v "
            f"FROM read_parquet({_sql_str(p1m.as_posix())}) b "
            f"WHERE b.session_type = 0 AND b.session_date < {_sql_str(SEAL_DATE)} "
            f"AND b.ticker IN {t_sql} AND b.session_date IN {d_sql} "
            "ORDER BY b.ticker, b.session_date, ts_ms"
        )
        raw = con.execute(sql).fetchnumpy()
        n = len(raw["tk"])
        if n > 0:
            ti = np.array([tk_to_ti[str(x)] for x in raw["tk"]], dtype=np.int64)
            si = np.array([date_to_si[str(x)[:10]] for x in raw["sd"]], dtype=np.int64)
            ts_ms, ok_ts = _i64_nullable(raw["ts_ms"])
            ep = index.session_epochs[si]
            minute, mis, out_h, aft = _classify_clock(
                cfg.market, ts_ms // 60_000, ep, utc_off[si], last_min[si]
            )
            keep = ok_ts & ~(mis | out_h | aft)
            idx_k = np.flatnonzero(keep)
            if idx_k.size > 0:
                ord_k = np.lexsort((ts_ms[idx_k], si[idx_k], ti[idx_k]))
                sel = idx_k[ord_k]
                mins = dict(
                    ti=ti[sel],
                    si=si[sel],
                    key=ts_ms[sel],
                    minute=minute[sel],
                    o=_f64(raw["o"])[sel],
                    h=_f64(raw["h"])[sel],
                    l=_f64(raw["l"])[sel],
                    c=_f64(raw["c"])[sel],
                    v=_f64(raw["v"])[sel],
                )
                bars = _rolled_bars(
                    cfg.market, TRAJ_SOURCE_TF, _clean_minutes_causal_prefix(mins, _new_stats())
                )
                _store_cleaned(bars)
    return out


def _verify_causal_v15_trajectory_block(
    cfg: MaterializeConfig,
    index: MasterIndex,
    block: Block,
    chosen: list[tuple[int, int]],
    slices: dict[int, tuple[int, int]],
    done: set[str],
) -> dict[str, Any]:
    """Independent 8-channel V15 verifier for ``causal_prefix=True`` trajectory blocks (3A-P1-1)."""
    from mars_titan.v15.contracts.types import EraTag, LabelAbsentReason
    from mars_titan.v15.data_pipeline.causal_intraday_prefix import (
        build_causal_intraday_traj_v15_8ch,
    )

    n_s = TRAJ_SLICES[cfg.market]
    n_f = len(TRAJ_CAUSAL_FEATURES_8)
    tod_window = 20
    dates = index.session_dates
    year_of = {t: yr for yr, (t0, t1) in slices.items() for t in range(t0, t1)}
    tag_stale = int(EraTag.STALE_PIT)
    reas_missing = int(LabelAbsentReason.DATA_MISSING)

    valid_pairs = [(t, k) for t, k in chosen if f"traj/{year_of[t]}" in done]
    needed_by_year: dict[int, tuple[set[str], set[str]]] = {}
    for t, k in valid_pairs:
        tk = str(index.tickers[k])
        for t_req in range(max(0, t - tod_window), t + 1):
            yr_req = year_of[t_req]
            tks_set, ds_set = needed_by_year.setdefault(yr_req, (set(), set()))
            tks_set.add(tk)
            ds_set.add(dates[t_req])

    report: dict[str, Any] = dict(
        market=cfg.market,
        schema=TRAJ_V15_SCHEMA_VERSION,
        n_pairs=0,
        n_pairs_with_bars=0,
        n_full_sessions=0,
        n_slices_compared=0,
        n_values=0,
        n_exact=0,
        slot_mismatches=0,
        nonzero_masked_pairs=0,
        full_session_layout_mismatches=0,
        status_mismatches=0,
        non_finite_mismatches=0,
        max_abs_err=0.0,
        years=sorted({year_of[t] for t, _ in valid_pairs}),
        worst=[],
    )

    utc_off = _utc_offset_minutes(cfg.market, index.session_epochs)
    last_min = _last_regular_minute(cfg.market, index.session_epochs)
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={cfg.threads}")
    con.execute(f"SET memory_limit='{max(0.5, 0.4 * cfg.memory_limit_gb):.2f}GB'")
    bars_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    try:
        for yr_req in sorted(needed_by_year):
            tks_set, ds_set = needed_by_year[yr_req]
            bars_cache.update(
                _fetch_causal_30m_bars_for_pairs(
                    con, cfg, index, utc_off, last_min, yr_req, sorted(tks_set), sorted(ds_set)
                )
            )
    finally:
        con.close()

    assert block.presence_i8 is not None and block.absent_reason_u8 is not None
    for t, k in valid_pairs:
        ticker, iso = str(index.tickers[k]), dates[t]
        b = bars_cache.get((ticker, iso))
        want = np.zeros((n_s, n_f), dtype=np.float32)
        want_mask = np.zeros(n_s, dtype=bool)
        want_pres = np.full((n_s, n_f), tag_stale, dtype=np.int8)
        want_reas = np.full((n_s, n_f), reas_missing, dtype=np.uint8)
        want_slots: list[int] = []
        if b is not None and b["slot"].shape[0] > 0:
            slots_t = b["slot"]
            want_slots = [int(s) for s in slots_t.tolist()]
            tod_ref = np.full(slots_t.shape[0], np.nan, dtype=np.float64)
            if t >= 3:
                for idx_s, s_val in enumerate(want_slots):
                    hist_vols: list[float] = []
                    for t_prev in range(max(0, t - tod_window), t):
                        bp = bars_cache.get((ticker, dates[t_prev]))
                        if bp is None:
                            continue
                        pos = np.flatnonzero(bp["slot"] == s_val)
                        if pos.size == 1:
                            vp = float(bp["v"][int(pos[0])])
                            if math.isfinite(vp) and vp >= 0.0:
                                hist_vols.append(vp)
                    if len(hist_vols) >= 3:
                        tod_ref[idx_s] = float(np.median(hist_vols))
            res8 = build_causal_intraday_traj_v15_8ch(
                n_s,
                np.array([slots_t.shape[0]], dtype=np.int64),
                b["o"],
                b["h"],
                b["l"],
                b["c"],
                b["v"],
                b["vw"],
                slots=slots_t,
                tod_vol_median_ref=tod_ref,
            )
            want[slots_t] = res8.features
            want_mask[slots_t] = True
            want_pres[slots_t] = res8.presence_i8
            want_reas[slots_t] = res8.absent_reason_u8

        have = np.asarray(block.features[t, k])
        have_mask = np.asarray(block.mask[t, k]) > 0
        have_pres = np.asarray(block.presence_i8[t, k])
        have_reas = np.asarray(block.absent_reason_u8[t, k])
        report["n_pairs"] += 1
        report["n_pairs_with_bars"] += int(bool(want_slots))
        got_slots = np.flatnonzero(have_mask).tolist()
        problem = None
        if got_slots != want_slots:
            report["slot_mismatches"] += 1
            problem = f"slots {got_slots} != {want_slots}"
        if np.any(have[~have_mask] != 0.0):
            report["nonzero_masked_pairs"] += 1
            problem = "non-zero value in a masked slot"
        if not (np.array_equal(have_pres, want_pres) and np.array_equal(have_reas, want_reas)):
            report["status_mismatches"] += 1
            problem = "presence_i8/absent_reason_u8 mismatch"
        if len(want_slots) == n_s:
            report["n_full_sessions"] += 1
            if not (
                np.allclose(have, want, atol=1e-6, rtol=0.0)
                and np.array_equal(have_mask, want_mask)
            ):
                report["full_session_layout_mismatches"] += 1
                problem = "full session differs from causal V15 reference"
        if len(got_slots) == len(want_slots) and len(got_slots) > 0:
            a = have[have_mask].astype(np.float64)
            ref_a = want[want_mask].astype(np.float64)
            report["n_slices_compared"] += int(a.shape[0])
            report["n_values"] += int(a.size)
            report["n_exact"] += int(np.sum(a == ref_a))
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(ref_a))):
                report["non_finite_mismatches"] += 1
                report["max_abs_err"] = float("inf")
                problem = "non-finite value in observed trajectory slice"
            else:
                err = float(np.abs(a - ref_a).max(initial=0.0))
                if not np.isfinite(err) or err > 1e-6:
                    problem = f"max abs err {err:.3e}"
                report["max_abs_err"] = max(report["max_abs_err"], err)
        if problem is not None:
            report["worst"].append(dict(ticker=ticker, session_date=iso, problem=problem))
            report["worst"] = report["worst"][-8:]

    report["passed"] = bool(
        report["n_values"] > 0
        and report["slot_mismatches"] == 0
        and report["nonzero_masked_pairs"] == 0
        and report["full_session_layout_mismatches"] == 0
        and report["status_mismatches"] == 0
        and report["non_finite_mismatches"] == 0
        and np.isfinite(report["max_abs_err"])
        and report["max_abs_err"] <= 1e-6
    )
    return report


def verify_trajectory_against_reference(
    cfg: MaterializeConfig,
    *,
    n_pairs: int = 200,
    seed: int = 0,
    pairs: str | Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Compare stored trajectories with the reference builder fed the same causal 30m bars.

    When ``cfg.causal_prefix=True`` (or the stored block uses ``TRAJ_V15_SCHEMA_VERSION``),
    routes to the independent 8-channel §12.5 V15 verifier (checking all 8 channels,
    physical ``slot + 1`` scaling, strictly lagged trailing-20d TOD median, ``presence_i8``,
    and ``absent_reason_u8``; 3A-P1-1). Otherwise compares legacy 6-channel blocks against
    the V11 reference builder.
    """
    index = load_master_index(cfg.index_path)
    is_v15_causal = bool(cfg.causal_prefix or _is_v15_causal_traj_block(cfg.out_dir))
    block = open_block_v15(cfg.out_dir) if is_v15_causal else open_block(cfg.out_dir)
    done = {k for k, u in block.progress["units"].items() if u.get("status") == "done"}
    slices = index.year_slices()
    n_t, n_n, n_s = len(index.session_epochs), len(index.tickers), TRAJ_SLICES[cfg.market]
    if isinstance(pairs, str):
        if pairs != "all":
            raise ValueError("pairs must be 'all', a list of pairs or None")
        chosen = [(t, k) for t in range(n_t) for k in range(n_n)]
    elif pairs is not None:
        chosen = [(int(t), int(k)) for t, k in pairs]
    else:
        chosen = _sample_pairs(block.mask, slices, n_pairs, seed)
    if is_v15_causal:
        return _verify_causal_v15_trajectory_block(cfg, index, block, chosen, slices, done)

    from mars_titan.data import multires_10tf_direct_fusion_v11 as ref  # imports torch

    dates = index.session_dates
    year_of = {t: yr for yr, (t0, t1) in slices.items() for t in range(t0, t1)}
    by_year: dict[int, list[tuple[int, int]]] = {}
    for t, k in chosen:
        if f"traj/{year_of[t]}" in done:
            by_year.setdefault(year_of[t], []).append((t, k))
    report: dict[str, Any] = dict(
        market=cfg.market,
        n_pairs=0,
        n_pairs_with_bars=0,
        n_full_sessions=0,
        n_slices_compared=0,
        n_values=0,
        n_exact=0,
        slot_mismatches=0,
        nonzero_masked_pairs=0,
        full_session_layout_mismatches=0,
        max_abs_err=0.0,
        years=sorted(by_year),
        worst=[],
    )
    con = duckdb.connect(database=":memory:")
    con.execute(f"SET threads={cfg.threads}")
    con.execute(f"SET memory_limit='{max(0.5, 0.4 * cfg.memory_limit_gb):.2f}GB'")
    builder = ref.Causal10TimeframeTensorBuilder(strict_pre_2024=True, market=cfg.market)
    try:
        for yr in sorted(by_year):
            plist = by_year[yr]
            tickers = sorted({str(index.tickers[k]) for _, k in plist})
            days = sorted({dates[t] for t, _ in plist})
            early = cfg.market == "US" and any(d in US_EARLY_CLOSE_DATES for d in days)
            tfs = (TRAJ_SOURCE_TF, "1m") if early else (TRAJ_SOURCE_TF,)
            rows = _fetch_reference_rows(con, cfg, yr, tickers, days, timeframes=tfs)
            for t, k in plist:
                ticker, iso = str(index.tickers[k]), dates[t]
                pair_rows = {tf: keyed.get((ticker, iso), []) for tf, keyed in rows.items()}
                recs = _reference_records(cfg.market, ticker, iso, pair_rows, {})
                bars = sorted(recs.get(TRAJ_SOURCE_TF, []), key=lambda r: int(r["bar_idx"]))
                _, _, meta = builder.build_session_tensor_from_records(
                    tickers=[ticker], session_date=iso, bars_by_tf={TRAJ_SOURCE_TF: bars}
                )
                want, want_mask = meta["traj_features"][0], meta["traj_mask"][0] > 0.5
                have = np.asarray(block.features[t, k])
                have_mask = np.asarray(block.mask[t, k]) > 0
                report["n_pairs"] += 1
                report["n_pairs_with_bars"] += int(bool(bars))
                want_slots = [int(r["bar_idx"]) for r in bars]
                got_slots = np.flatnonzero(have_mask).tolist()
                problem = None
                if got_slots != want_slots:
                    report["slot_mismatches"] += 1
                    problem = f"slots {got_slots} != {want_slots}"
                if np.any(have[~have_mask] != 0.0):
                    report["nonzero_masked_pairs"] += 1
                    problem = "non-zero value in a masked slot"
                if len(bars) == n_s:
                    report["n_full_sessions"] += 1
                    if not (
                        np.allclose(have, want, atol=1e-6, rtol=0.0)
                        and np.array_equal(have_mask, want_mask)
                    ):
                        report["full_session_layout_mismatches"] += 1
                        problem = "full session differs from the reference layout"
                if len(got_slots) == int(want_mask.sum()):
                    a = have[have_mask].astype(np.float64)
                    b = want[want_mask].astype(np.float64)
                    report["n_slices_compared"] += int(a.shape[0])
                    report["n_values"] += int(a.size)
                    report["n_exact"] += int(np.sum(a == b))
                    err = float(np.abs(a - b).max(initial=0.0))
                    if err > report["max_abs_err"]:
                        problem = f"max abs err {err:.3e}"
                    report["max_abs_err"] = max(report["max_abs_err"], err)
                if problem is not None:
                    report["worst"].append(dict(ticker=ticker, session_date=iso, problem=problem))
                    report["worst"] = report["worst"][-8:]
    finally:
        con.close()
    report["passed"] = bool(
        report["slot_mismatches"] == 0
        and report["nonzero_masked_pairs"] == 0
        and report["full_session_layout_mismatches"] == 0
        and report["max_abs_err"] <= 1e-6
    )
    return report


def finalize_trajectory_manifest(
    cfg: MaterializeConfig, verification: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Check, hash and describe the trajectory block; writes its ``manifest.json``.

    Same grid keys and fail-closed integrity rules as the 10-timeframe block manifest.
    """
    index = load_master_index(cfg.index_path)
    block = open_block_v15(cfg.out_dir) if cfg.causal_prefix else open_block(cfg.out_dir)
    if not np.array_equal(block.session_epochs, index.session_epochs) or (
        block.tickers.tolist() != index.tickers.tolist()
    ):
        raise ValueError(f"{cfg.out_dir} is not aligned to {cfg.index_path}")
    grid_check = _check_canonical_grid(cfg, index)
    units = block.progress["units"]
    slices = index.year_slices()
    names = TRAJ_SUB_BAR_NAMES[cfg.market]
    n_n = len(index.tickers)
    if cfg.causal_prefix:
        done = {
            yr: (
                units.get(f"traj/{yr}", {}).get("status") == "done"
                and int(units.get(f"traj/{yr}", {}).get("tod_ring_causality_v", 0))
                >= TRAJ_V15_TOD_CAUSALITY_V
                and int(units.get(f"traj/{yr}", {}).get("stats", {}).get("observed_slices", 0)) > 0
            )
            for yr in slices
        }
    else:
        done = {yr: units.get(f"traj/{yr}", {}).get("status") == "done" for yr in slices}
    integrity = _scan_block(block, names, "observed_slices_by_sub_bar")
    recorded = {
        name: sum(int(units[f"traj/{yr}"]["observed_by_sub_bar"][i]) for yr in slices if done[yr])
        for i, name in enumerate(names)
    }
    integrity["observed_slices_match_progress"] = (
        recorded == integrity["observed_slices_by_sub_bar"]
    )
    if (
        integrity["non_finite_values"]
        or integrity["mask_values_not_0_or_1"]
        or integrity["nonzero_values_in_masked_cells"]
        or not integrity["observed_slices_match_progress"]
    ):
        raise ValueError(f"block integrity check failed for {cfg.out_dir}: {integrity}")
    files = {}
    file_names = ["features.npy", "mask.npy", "axes.npz"]
    if cfg.causal_prefix:
        file_names.extend(["presence_i8.npy", "absent_reason_u8.npy"])
    for name in file_names:
        path = cfg.out_dir / name
        files[name] = dict(bytes=int(path.stat().st_size), sha256=sha256_file(path))
    dropped: dict[str, int] = {}
    for unit in units.values():
        for k, v in unit.get("stats", {}).items():
            if k.startswith(("bars_dropped", "groups_dropped", "rows_dropped", "missing_input")):
                dropped[k] = dropped.get(k, 0) + int(v)
    epochs = index.session_epochs
    pairs_total = sum(
        int(units[f"traj/{yr}"]["stats"]["observed_cells"]) for yr in slices if done[yr]
    )
    now = _now_iso()
    n_cells = float(len(epochs) * n_n)
    traj_schema, traj_block_name, traj_feat_names = _trajectory_schema_and_features(cfg)
    causality_mode = TRAJ_V15_CAUSALITY_TAG if cfg.causal_prefix else TRAJ_LEGACY_CAUSALITY_TAG
    total_obs_slices = int(sum(integrity["observed_slices_by_sub_bar"].values()))
    if cfg.causal_prefix:
        # 3A-P1-1: V15 causal manifest is complete ONLY if all years are v2 done with >0 slices,
        # total_obs_slices > 0, AND explicit verification was run and passed (verification=None
        # NEVER certifies complete=True!).
        verif_ok = bool(
            verification is not None
            and verification.get("passed", False) is True
            and int(verification.get("n_values", 0)) > 0
        )
        is_complete = bool(all(done.values()) and verif_ok and total_obs_slices > 0)
    else:
        is_complete = bool(all(done.values()))
    manifest: dict[str, Any] = dict(
        schema=traj_schema,
        schema_version=traj_schema,
        block=traj_block_name,
        causality_mode=causality_mode,
        eod_only_legacy=not cfg.causal_prefix,
        market=cfg.market,
        created_at=now,
        generated_utc=now,
        complete=is_complete,
        shape=[int(x) for x in block.features.shape],
        dtype=str(block.features.dtype),
        dtype_features=str(block.features.dtype),
        mask_shape=[int(x) for x in block.mask.shape],
        mask_dtype=str(block.mask.dtype),
        dtype_mask=str(block.mask.dtype),
        n_sessions=int(len(epochs)),
        n_tickers=int(n_n),
        n_assets=int(n_n),
        min_session_epoch_day=int(epochs[0]),
        max_session_epoch_day=int(epochs[-1]),
        min_session_date=_iso(int(epochs[0])),
        max_session_date=_iso(int(epochs[-1])),
        pre2024_epoch_day_limit=SEAL_EPOCH_DAY,
        session_epochs=[int(d) for d in epochs],
        session_epochs_sha256=session_epochs_sha256(epochs),
        tickers=index.tickers.tolist(),
        tickers_sha256=tickers_sha256(index.tickers.tolist()),
        tickers_sha256_definition="sha256(json.dumps(tickers).encode('utf-8')), i.e. the bytes of "
        "panels/{MKT}/tickers.json",
        session_epochs_sha256_definition="sha256(session_epochs.astype('<i8').tobytes())",
        canonical_grid=grid_check,
        master_index=dict(
            path=str(cfg.index_path),
            sha256=None if cfg.index_path.is_dir() else sha256_file(cfg.index_path),
        ),
        axes=dict(order=["session", "ticker", "sub_bar", "feature"], file="axes.npz"),
        batch_keys=dict(features=BATCH_KEY_TRAJ, mask=BATCH_KEY_TRAJ_MASK),
        feature_names=list(traj_feat_names),
        sub_bar_names=list(names),
        sub_bar_timezone=_TZ_NAME[cfg.market],
        n_sub_bars=len(names),
        source_timeframe=TRAJ_SOURCE_TF,
        last_sub_bar_rule=(
            "US: sub-bar 12 (15:30-16:00 ET) ends with the 1m bar stamped 15:59, closed at "
            "16:00:00; on 13:00 early closes the last sub-bar is 6 (12:30-13:00) and 7..12 are "
            "masked. CN: sub-bar 7 (14:30-15:00) ends with the 1m bar stamped 15:00."
        ),
        normalization="none stored: raw clipped per-slice estimators; the adapter applies asinh",
        mask_semantics=(
            f"1 = the 30m sub-bar has regular-hours prints; "
            f"0 = all {len(traj_feat_names)} channels are 0"
        ),
        seal=dict(
            seal_date=SEAL_DATE,
            max_session_epoch_day=int(epochs.max()),
            max_session_date=_iso(int(epochs.max())),
            year_files_opened_max=int(max(slices)),
        ),
        causal_policy=list(_TRAJ_POLICY),
        integrity=integrity,
        coverage_sessions_with_bars=round(pairs_total / n_cells, 6),
        coverage_by_year={
            str(yr): (units[f"traj/{yr}"]["coverage"] if done[yr] else None)
            for yr in sorted(slices)
        },
        coverage_by_sub_bar={
            name: round(integrity["observed_slices_by_sub_bar"][name] / n_cells, 6)
            for name in names
        },
        dropped_inputs=dropped,
        units=units,
        files=files,
        inputs=dict(
            lake_root=str(cfg.lake_root),
            index_path=str(cfg.index_path),
            source=f"{{MKT}}/{TRAJ_SOURCE_TF}/YYYY.parquet (1m on US early closes)",
        ),
        verification=verification,
        versions=dict(numpy=np.__version__, duckdb=duckdb.__version__, pyarrow=pa.__version__),
    )
    if cfg.causal_prefix and block.presence_i8 is not None and block.absent_reason_u8 is not None:
        manifest["presence_shape"] = [int(x) for x in block.presence_i8.shape]
        manifest["presence_dtype"] = str(block.presence_i8.dtype)
        manifest["absent_reason_shape"] = [int(x) for x in block.absent_reason_u8.shape]
        manifest["absent_reason_dtype"] = str(block.absent_reason_u8.dtype)
    _atomic_write_json(manifest, cfg.out_dir / "manifest.json")
    return manifest
