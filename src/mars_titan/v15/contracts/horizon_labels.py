"""V15 10-Slot TradingView + 12-Horizon Superset, Penta-Temporal Maturity, 19Q & H_1Y Calendars.

Implements §12.3, §12.4, §16.2, and §17.4 B plus the additive 12-horizon superset:
  - Canonical 10-slot unified TradingView horizon curve (preserved 100% intact):
      0=H_5M, 1=H_15M, 2=H_1H, 3=H_4H, 4=H_1D, 5=H_O2O, 6=H_7D, 7=H_1M, 8=H_3M, 9=H_1Y
  - Additive 12-horizon superset (`CANONICAL_12_HORIZONS` / `CANONICAL_12_HORIZON_CODES`):
      H_1M (1m, wire 10=H_1MIN), H_5M, H_15M, H_30M (30m, wire 11=H_30M),
      H_1H, H_4H, H_1D, H_O2O, H_1W (H_7D), H_1MTH (1mo), H_3MTH (3mo), H_1Y
  - Penta-temporal maturity contract (`decision_ts_ns`, `entry_ts_ns`, `exit_ts_ns`,
    `settle_ts_ns`, `label_avail_ts_ns`), `[ERA_ABSENT] = -1` pre-1992 intraday honesty,
    ruin vs near-ruin separation (`G == 0` vs `0 < G <= eps_ruin`), strict ban on `y1 * sqrt(h)`.
  - Log-space telescoping strictly on survivor branch (`G > eps_ruin`) + exact
    19-quantile Jensen quadrature (`sum(weights) == 1.0`, `13.50 bps <= 15 bps` on
    the spec lognormal benchmark vs `816.4 bps` naive `expm1(mu)`!).
  - Shifted `H_1Y` pre-2024 calendar builder producing exact `120 / 120 / 252`
    matured `val / cal / eval` sessions across US, CN, and CRYPTO with 5-session
    embargo, 0 phase overlap, and every `label_avail_ts_ns < 2024-01-01T00:00:00Z`
    (Astra Tier A Witness #5).
"""

from __future__ import annotations

import datetime as dt
import functools
import hashlib
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np

from mars_titan.v15.contracts.corporate_actions import DEFAULT_EPS_RUIN, DlretProvenance
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    INT64_MAX,
    INTRADAY_ERA_START_TS_NS,
    PRE_2024_EPOCH_DAY,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    ExecutionClock,
    HorizonId,
    LabelAbsentReason,
    MarketId,
    ReturnKind,
    SealViolationError,
    _fmt_safe_int,
    assert_finite_fp64,
    assert_utc_ns_int64,
    is_strict_int,
)

__all__ = [
    "AMBIGUOUS_HORIZON_STRINGS",
    "CANONICAL_10_HORIZONS",
    "CANONICAL_12_HORIZON_CODES",
    "CANONICAL_12_HORIZONS",
    "CANONICAL_19Q_TAUS",
    "CANONICAL_19Q_WEIGHTS",
    "HORIZON_10_CODE_TO_ID",
    "HORIZON_12_CODE_TO_ID",
    "HORIZON_12_DEFINITIONS",
    "HORIZON_12_TO_10_INDICES",
    "HORIZON_DEFINITIONS",
    "HORIZON_ID_TO_SLOT12",
    "HORIZON_SLOT12_TO_ID",
    "INT64_MIN_SENTINEL",
    "NS_PER_DAY",
    "NS_PER_MINUTE",
    "UNAMBIGUOUS_HORIZON_CODE_TO_ID",
    "ForbiddenHorizonScalingError",
    "HorizonDefinition",
    "HorizonLabelSpec",
    "HorizonSlot12",
    "PerAssetH1YMaturitySummary",
    "PhaseWindow",
    "ShiftedH1YCalendar",
    "assert_no_sqrt_h_scaling",
    "build_intraday_horizon_label_spec",
    "build_shifted_h1y_pre2024_calendar",
    "epoch_day_to_utc_ns",
    "evaluate_per_asset_h1y_maturity",
    "expected_simple_from_19q_log",
    "infer_horizon_maturity_mask_v15",
    "is_cn_a_share_holiday_date",
    "is_intraday_horizon",
    "is_us_nyse_early_close_date",
    "is_us_nyse_holiday_date",
    "normalize_horizon_code_12",
    "resolve_horizon_id",
    "resolve_intraday_active_window_ns",
    "resolve_weekly_h7d_exit_session_idx",
    "session_close_ts_ns",
    "session_open_ts_ns",
    "telescoping_log_returns",
]

INT64_MIN_SENTINEL: int = -(1 << 63)
NS_PER_MINUTE: int = 60 * 1_000_000_000
NS_PER_DAY: int = 86_400 * 1_000_000_000
_EPOCH_ORIGIN = dt.date(1970, 1, 1)

CANONICAL_10_HORIZONS: tuple[HorizonId, ...] = (
    HorizonId.H_5M,
    HorizonId.H_15M,
    HorizonId.H_1H,
    HorizonId.H_4H,
    HorizonId.H_1D,
    HorizonId.H_O2O,
    HorizonId.H_7D,
    HorizonId.H_1M,
    HorizonId.H_3M,
    HorizonId.H_1Y,
)


class HorizonSlot12(IntEnum):
    """Canonical 12-horizon superset slots adding `H_1M` (1m) and `H_30M` (30m).

    Uses `H_1MTH`/`H_3MTH` for 1-month/3-month to disambiguate from 1-minute `H_1M`.
    Exact slot alignment with `mars_titan.v15.families.unified_horizon_head.HorizonSlot12`.
    """

    H_1M = 0
    H_5M = 1
    H_15M = 2
    H_30M = 3
    H_1H = 4
    H_4H = 5
    H_1D = 6
    H_O2O = 7
    H_1W = 8
    H_7D = 8
    H_1MTH = 9
    H_3MTH = 10
    H_1Y = 11


CANONICAL_12_HORIZONS: tuple[HorizonId, ...] = (
    HorizonId.H_1MIN,
    HorizonId.H_5M,
    HorizonId.H_15M,
    HorizonId.H_30M,
    HorizonId.H_1H,
    HorizonId.H_4H,
    HorizonId.H_1D,
    HorizonId.H_O2O,
    HorizonId.H_1W,
    HorizonId.H_1MTH,
    HorizonId.H_3MTH,
    HorizonId.H_1Y,
)

CANONICAL_12_HORIZON_CODES: tuple[str, ...] = (
    "H_1M",
    "H_5M",
    "H_15M",
    "H_30M",
    "H_1H",
    "H_4H",
    "H_1D",
    "H_O2O",
    "H_1W",
    "H_1MTH",
    "H_3MTH",
    "H_1Y",
)

# Indices inside CANONICAL_12_HORIZONS projecting 1-to-1 onto CANONICAL_10_HORIZONS
HORIZON_12_TO_10_INDICES: tuple[int, ...] = (1, 2, 4, 5, 6, 7, 8, 9, 10, 11)

HORIZON_SLOT12_TO_ID: Mapping[HorizonSlot12, HorizonId] = {
    HorizonSlot12.H_1M: HorizonId.H_1MIN,
    HorizonSlot12.H_5M: HorizonId.H_5M,
    HorizonSlot12.H_15M: HorizonId.H_15M,
    HorizonSlot12.H_30M: HorizonId.H_30M,
    HorizonSlot12.H_1H: HorizonId.H_1H,
    HorizonSlot12.H_4H: HorizonId.H_4H,
    HorizonSlot12.H_1D: HorizonId.H_1D,
    HorizonSlot12.H_O2O: HorizonId.H_O2O,
    HorizonSlot12.H_1W: HorizonId.H_1W,
    HorizonSlot12.H_1MTH: HorizonId.H_1MTH,
    HorizonSlot12.H_3MTH: HorizonId.H_3MTH,
    HorizonSlot12.H_1Y: HorizonId.H_1Y,
}

HORIZON_ID_TO_SLOT12: Mapping[HorizonId, HorizonSlot12] = {
    hid: slot12 for slot12, hid in HORIZON_SLOT12_TO_ID.items()
}

AMBIGUOUS_HORIZON_STRINGS: frozenset[str] = frozenset({"H_1M", "H_3M"})

UNAMBIGUOUS_HORIZON_CODE_TO_ID: Mapping[str, HorizonId] = {
    "H_1MIN": HorizonId.H_1MIN,
    "H_5M": HorizonId.H_5M,
    "H_15M": HorizonId.H_15M,
    "H_30M": HorizonId.H_30M,
    "H_1H": HorizonId.H_1H,
    "H_4H": HorizonId.H_4H,
    "H_1D": HorizonId.H_1D,
    "H_O2O": HorizonId.H_O2O,
    "H_1W": HorizonId.H_1W,
    "H_7D": HorizonId.H_7D,
    "H_1MTH": HorizonId.H_1MTH,
    "H_3MTH": HorizonId.H_3MTH,
    "H_1Y": HorizonId.H_1Y,
}

HORIZON_12_CODE_TO_ID: Mapping[str, HorizonId] = {
    **UNAMBIGUOUS_HORIZON_CODE_TO_ID,
    "H_1M": HorizonId.H_1MIN,
}

HORIZON_10_CODE_TO_ID: Mapping[str, HorizonId] = {
    "H_5M": HorizonId.H_5M,
    "H_15M": HorizonId.H_15M,
    "H_1H": HorizonId.H_1H,
    "H_4H": HorizonId.H_4H,
    "H_1D": HorizonId.H_1D,
    "H_O2O": HorizonId.H_O2O,
    "H_7D": HorizonId.H_7D,
    "H_1W": HorizonId.H_1W,
    "H_1M": HorizonId.H_1M,
    "H_1MTH": HorizonId.H_1MTH,
    "H_3M": HorizonId.H_3M,
    "H_3MTH": HorizonId.H_3MTH,
    "H_1Y": HorizonId.H_1Y,
}

# Canonical 19-quantile grid (§17.4 B L1171)
CANONICAL_19Q_TAUS: tuple[float, ...] = (
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.975,
    0.99,
)


def _compute_19q_weights(taus: tuple[float, ...]) -> tuple[float, ...]:
    n = len(taus)
    w: list[float] = []
    for j in range(n):
        if j == 0:
            w.append(0.5 * (taus[0] + taus[1]))
        elif j == n - 1:
            w.append(1.0 - 0.5 * (taus[-2] + taus[-1]))
        else:
            w.append(0.5 * (taus[j + 1] - taus[j - 1]))
    return tuple(w)


CANONICAL_19Q_WEIGHTS: tuple[float, ...] = _compute_19q_weights(CANONICAL_19Q_TAUS)
if abs(math.fsum(CANONICAL_19Q_WEIGHTS) - 1.0) > 1e-15:
    raise RuntimeError("CANONICAL_19Q_WEIGHTS failed unit-sum invariant")


class ForbiddenHorizonScalingError(ValueError):
    """Raised when synthetic `y1 * sqrt(h)` multi-horizon fabrication is detected."""


@dataclass(frozen=True, slots=True)
class HorizonDefinition:
    """Immutable metadata for each horizon in the 10-slot spec and 12-horizon superset."""

    horizon_id: HorizonId
    slot_index: int  # Wire code / 10-slot index (0..9) or additive superset wire code (10..11)
    code: str
    is_intraday: bool
    forbids_c2c_legacy: bool
    equity_sessions: int  # 0 for sub-session intraday or civil-day-rolled H_7D
    crypto_days: int  # 0 for sub-day intraday
    active_minutes: int | None
    default_clock: ExecutionClock
    slot_index_12: int = -1  # Chronological 12-horizon superset index (0..11)
    code_12: str = ""  # Unambiguous 12-horizon code ("H_1M"=1m, "H_1MTH"=1mo)
    min_era_year: int = 1926  # 1992 for intraday horizons (pre-1992 => [ERA_ABSENT]=-1)
    civil_days: int | None = None  # 7 for H_7D (exact 7-civil-day roll to next session!)


HORIZON_DEFINITIONS: Mapping[HorizonId, HorizonDefinition] = {
    HorizonId.H_1MIN: HorizonDefinition(
        HorizonId.H_1MIN,
        10,
        "H_1MIN",
        True,
        True,
        0,
        0,
        1,
        ExecutionClock.NEXT_BAR_ASK_BID,
        slot_index_12=0,
        code_12="H_1M",
        min_era_year=1992,
    ),
    HorizonId.H_5M: HorizonDefinition(
        HorizonId.H_5M,
        0,
        "H_5M",
        True,
        True,
        0,
        0,
        5,
        ExecutionClock.NEXT_BAR_ASK_BID,
        slot_index_12=1,
        code_12="H_5M",
        min_era_year=1992,
    ),
    HorizonId.H_15M: HorizonDefinition(
        HorizonId.H_15M,
        1,
        "H_15M",
        True,
        True,
        0,
        0,
        15,
        ExecutionClock.NEXT_15M_VWAP,
        slot_index_12=2,
        code_12="H_15M",
        min_era_year=1992,
    ),
    HorizonId.H_30M: HorizonDefinition(
        HorizonId.H_30M,
        11,
        "H_30M",
        True,
        True,
        0,
        0,
        30,
        ExecutionClock.NEXT_BAR_ASK_BID,
        slot_index_12=3,
        code_12="H_30M",
        min_era_year=1992,
    ),
    HorizonId.H_1H: HorizonDefinition(
        HorizonId.H_1H,
        2,
        "H_1H",
        True,
        True,
        0,
        0,
        60,
        ExecutionClock.NEXT_BAR_ASK_BID,
        slot_index_12=4,
        code_12="H_1H",
        min_era_year=1992,
    ),
    HorizonId.H_4H: HorizonDefinition(
        HorizonId.H_4H,
        3,
        "H_4H",
        True,
        True,
        0,
        0,
        240,
        ExecutionClock.NEXT_BAR_ASK_BID,
        slot_index_12=5,
        code_12="H_4H",
        min_era_year=1992,
    ),
    HorizonId.H_1D: HorizonDefinition(
        HorizonId.H_1D,
        4,
        "H_1D",
        False,
        False,
        1,
        1,
        None,
        ExecutionClock.CLOSE_TO_CLOSE_LEGACY,
        slot_index_12=6,
        code_12="H_1D",
        min_era_year=1926,
    ),
    HorizonId.H_O2O: HorizonDefinition(
        HorizonId.H_O2O,
        5,
        "H_O2O",
        False,
        True,
        1,
        1,
        None,
        ExecutionClock.NEXT_OPEN,
        slot_index_12=7,
        code_12="H_O2O",
        min_era_year=1992,
    ),
    HorizonId.H_7D: HorizonDefinition(
        HorizonId.H_7D,
        6,
        "H_7D",
        False,
        False,
        0,
        7,
        None,
        ExecutionClock.NEXT_OPEN,
        slot_index_12=8,
        code_12="H_1W",
        min_era_year=1926,
        civil_days=7,
    ),
    HorizonId.H_1M: HorizonDefinition(
        HorizonId.H_1M,
        7,
        "H_1M",
        False,
        False,
        21,
        30,
        None,
        ExecutionClock.NEXT_OPEN,
        slot_index_12=9,
        code_12="H_1MTH",
        min_era_year=1926,
    ),
    HorizonId.H_3M: HorizonDefinition(
        HorizonId.H_3M,
        8,
        "H_3M",
        False,
        False,
        63,
        90,
        None,
        ExecutionClock.NEXT_OPEN,
        slot_index_12=10,
        code_12="H_3MTH",
        min_era_year=1926,
    ),
    HorizonId.H_1Y: HorizonDefinition(
        HorizonId.H_1Y,
        9,
        "H_1Y",
        False,
        False,
        252,
        365,
        None,
        ExecutionClock.NEXT_OPEN,
        slot_index_12=11,
        code_12="H_1Y",
        min_era_year=1926,
    ),
}

HORIZON_12_DEFINITIONS: Mapping[str, HorizonDefinition] = {
    code: HORIZON_DEFINITIONS[HORIZON_12_CODE_TO_ID[code]] for code in CANONICAL_12_HORIZON_CODES
}

if tuple(CANONICAL_12_HORIZONS[i] for i in HORIZON_12_TO_10_INDICES) != CANONICAL_10_HORIZONS:
    raise RuntimeError("HORIZON_12_TO_10_INDICES mapping diverged from CANONICAL_10_HORIZONS")


def resolve_horizon_id(
    horizon: HorizonId | HorizonSlot12 | str,
    *,
    vocabulary: Literal["strict", "10_slot", "12_slot"] | None = None,
    superset_12: bool | None = None,
) -> HorizonId:
    """Resolve a `HorizonId`, `HorizonSlot12`, or code string to wire `HorizonId` (fail-closed).

    - `HorizonId` and `HorizonSlot12` are always unambiguous.
    - For string codes:
      - Default (`vocabulary=None, superset_12=None` -> `"strict"`): accepts ALL unambiguous
        codes (`H_1MIN`, `H_5M`, `H_15M`, `H_30M`, `H_1H`, `H_4H`, `H_1D`, `H_O2O`, `H_1W`,
        `H_7D`, `H_1MTH`, `H_3MTH`, `H_1Y`) and REJECTS ambiguous strings `"H_1M"` / `"H_3M"`
        unless caller explicitly declares `vocabulary="12_slot"` (or `superset_12=True`) vs
        `vocabulary="10_slot"` (or `superset_12=False`).
    """
    if isinstance(horizon, HorizonId):
        return horizon
    if isinstance(horizon, HorizonSlot12):
        return HORIZON_SLOT12_TO_ID[horizon]
    if isinstance(horizon, str):
        eff_vocab: str
        if vocabulary is not None and superset_12 is not None:
            expected_v = "12_slot" if superset_12 else "10_slot"
            if vocabulary != expected_v:
                raise ValueError(
                    f"conflicting vocabulary={vocabulary!r} and superset_12={superset_12!r}"
                )
            eff_vocab = vocabulary
        elif vocabulary is not None:
            eff_vocab = vocabulary
        elif superset_12 is not None:
            eff_vocab = "12_slot" if superset_12 else "10_slot"
        else:
            eff_vocab = "strict"

        key = horizon.strip().upper()
        if key in ("O20", "H_O20"):
            raise ValueError(
                f"FORBIDDEN HORIZON TYPO {horizon!r}: canonical open-to-open horizon is "
                "strictly 'H_O2O' (letter O, never digit 0)"
            )
        if eff_vocab == "strict":
            if key in AMBIGUOUS_HORIZON_STRINGS:
                raise ValueError(
                    f"ambiguous horizon string {horizon!r}: specify explicit "
                    "vocabulary='12_slot' (H_1M=1-minute) or vocabulary='10_slot' "
                    "(H_1M=1-month, H_3M=3-month), or use unambiguous 'H_1MIN'/'H_1MTH'/'H_3MTH'"
                )
            if key not in UNAMBIGUOUS_HORIZON_CODE_TO_ID:
                raise ValueError(f"unknown horizon code {horizon!r} in strict vocabulary")
            return UNAMBIGUOUS_HORIZON_CODE_TO_ID[key]
        if eff_vocab == "12_slot":
            if key not in HORIZON_12_CODE_TO_ID:
                raise ValueError(f"unknown horizon code {horizon!r} in 12_slot vocabulary")
            return HORIZON_12_CODE_TO_ID[key]
        if eff_vocab == "10_slot":
            if key not in HORIZON_10_CODE_TO_ID:
                raise ValueError(f"unknown horizon code {horizon!r} in 10_slot vocabulary")
            return HORIZON_10_CODE_TO_ID[key]
        raise ValueError(f"unsupported vocabulary={eff_vocab!r}")
    raise TypeError(f"unsupported horizon type: {type(horizon).__name__}")


def normalize_horizon_code_12(
    horizon: HorizonId | HorizonSlot12 | str,
    *,
    vocabulary: Literal["strict", "10_slot", "12_slot"] | None = None,
) -> str:
    """Normalize any horizon identifier/alias to canonical 12-horizon code (`H_1M`..`H_1Y`)."""
    hid = resolve_horizon_id(horizon, vocabulary=vocabulary)
    return HORIZON_DEFINITIONS[hid].code_12


def is_intraday_horizon(
    horizon: HorizonId | HorizonSlot12 | str,
    *,
    vocabulary: Literal["strict", "10_slot", "12_slot"] | None = None,
) -> bool:
    """Return True iff `horizon` (after alias normalization) is an intraday horizon (1m..4h)."""
    hid = resolve_horizon_id(horizon, vocabulary=vocabulary)
    return HORIZON_DEFINITIONS[hid].is_intraday


def resolve_weekly_h7d_exit_session_idx(
    session_epochs: Sequence[int] | np.ndarray,
    entry_idx: int,
    *,
    civil_days: int = 7,
) -> int | None:
    """Resolve `H_7D` (`H_1W`) exit session by exact 7 civil calendar days (§12.3/P1-1).

    Maps `entry_day + 7` civil days forward (`searchsorted(..., side='left')`) to the exact
    civil-day match or the first subsequent open trading session if `entry_day + 7` falls on
    a weekend or exchange holiday. Returns `None` if no session `>= entry_day + 7` exists yet.
    """
    ep = _as_strict_int64_array(session_epochs, "session_epochs").reshape(-1)
    if ep.size > 1 and bool(np.any(ep[1:] <= ep[:-1])):
        raise ValueError("session_epochs must be strictly increasing")
    if entry_idx < 0 or entry_idx >= ep.size:
        raise IndexError(f"entry_idx={entry_idx} out of bounds for {ep.size} sessions")
    if civil_days <= 0:
        raise ValueError(f"civil_days must be > 0, got {civil_days}")
    target_day = int(ep[entry_idx]) + int(civil_days)
    pos = int(np.searchsorted(ep, target_day, side="left"))
    if pos >= ep.size:
        return None
    return pos


# ---------------------------------------------------------------------------
# Exchange Session Calendars & Intraday Active-Minute Resolution (P0-11)
# ---------------------------------------------------------------------------


def _gregorian_easter_sunday(year: int) -> dt.date:
    """Exact Meeus/Jones/Butcher Gregorian Easter Sunday date."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _nth_weekday_of_month(year: int, month: int, weekday: int, nth: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (nth - 1))


def _last_weekday_of_month(year: int, month: int, weekday: int) -> dt.date:
    next_m = dt.date(year + 1, 1, 1) if month == 12 else dt.date(year, month + 1, 1)
    last = next_m - dt.timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - dt.timedelta(days=offset)


def _observed_fixed_holiday(d: dt.date) -> dt.date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + dt.timedelta(days=1)
    return d


_EXCAL_START_DATE = dt.date(1992, 1, 1)
_EXCAL_END_DATE = dt.date(2026, 12, 31)

# Historical NYSE unscheduled closures & early closes (fallback if exchange_calendars absent)
_US_NYSE_ADHOC_CLOSURES: frozenset[dt.date] = frozenset(
    {
        dt.date(1994, 4, 27),  # Nixon mourning
        dt.date(2001, 9, 11),  # 9/11
        dt.date(2001, 9, 12),
        dt.date(2001, 9, 13),
        dt.date(2001, 9, 14),
        dt.date(2004, 6, 11),  # Reagan mourning
        dt.date(2007, 1, 2),  # Ford mourning
        dt.date(2012, 10, 29),  # Hurricane Sandy
        dt.date(2012, 10, 30),
        dt.date(2018, 12, 5),  # George H.W. Bush mourning
    }
)
_US_NYSE_SPECIAL_EARLY_CLOSES: frozenset[dt.date] = frozenset(
    {
        dt.date(2002, 7, 5),
        dt.date(2003, 12, 26),
    }
)


@functools.lru_cache(maxsize=2)
def _load_exchange_calendar(name: str) -> Any:
    """Lazy-load cached authoritative `exchange_calendars` schedule (`XNYS` or `XSHG`).

    P0-11 fail-closed: NEVER falls back silently to an incomplete partial holiday list
    (e.g. a 5-date CN list that would wrongly admit Golden Week `2023-10-04`!).
    """
    try:
        import exchange_calendars as xcals  # type: ignore[import-untyped]

        return xcals.get_calendar(name, start="1992-01-01", end="2026-12-31")
    except Exception as exc:
        raise RuntimeError(
            f"authoritative exchange_calendars schedule {name!r} failed to load "
            f"(refusing incomplete holiday fallback): {exc}"
        ) from exc


@functools.lru_cache(maxsize=2)
def _exchange_session_dates(name: str) -> frozenset[dt.date]:
    cal = _load_exchange_calendar(name)
    return frozenset(ts.date() for ts in cal.sessions)


@functools.lru_cache(maxsize=1)
def _xnys_early_close_hm_map() -> dict[dt.date, tuple[int, int]]:
    """Return `{date: (close_hr_et, close_min_et)}` for XNYS sessions closing before 16:00 ET."""
    cal = _load_exchange_calendar("XNYS")
    out: dict[dt.date, tuple[int, int]] = {}
    closes_et = cal.closes.dt.tz_convert("America/New_York")
    for sess_ts, cl_ts in zip(cal.sessions, closes_et, strict=True):
        if cl_ts.hour < 16:
            out[sess_ts.date()] = (int(cl_ts.hour), int(cl_ts.minute))
    return out


def is_us_nyse_holiday_date(d: dt.date) -> bool:
    """Return True if weekday civil date `d` is a full-day NYSE market closure (P0-11).

    Uses authoritative `exchange_calendars` XNYS (1992–2026, fail-closed on loader failure,
    including ad-hoc closures like 2018-12-05 Bush mourning and preserving open 2021-12-31).
    """
    if d.weekday() >= 5:
        return False
    if _EXCAL_START_DATE <= d <= _EXCAL_END_DATE:
        sessions = _exchange_session_dates("XNYS")
        return d not in sessions
    if d in _US_NYSE_ADHOC_CLOSURES:
        return True
    y = d.year
    holidays: set[dt.date] = {
        _nth_weekday_of_month(y, 2, 0, 3),  # Presidents' Day
        _gregorian_easter_sunday(y) - dt.timedelta(days=2),  # Good Friday
        _last_weekday_of_month(y, 5, 0),  # Memorial Day
        _observed_fixed_holiday(dt.date(y, 7, 4)),  # Independence Day
        _nth_weekday_of_month(y, 9, 0, 1),  # Labor Day
        _nth_weekday_of_month(y, 11, 3, 4),  # Thanksgiving
        _observed_fixed_holiday(dt.date(y, 12, 25)),  # Christmas
    }
    # NYSE Rule 7.2: Saturday NYD is NOT observed on prior Friday Dec 31 (e.g. 2021-12-31 open!)
    nyd = dt.date(y, 1, 1)
    if nyd.weekday() == 6:
        holidays.add(dt.date(y, 1, 2))
    elif nyd.weekday() < 5:
        holidays.add(nyd)
    if y >= 1998:
        holidays.add(_nth_weekday_of_month(y, 1, 0, 3))  # MLK Day
    if y >= 2022:
        holidays.add(_observed_fixed_holiday(dt.date(y, 6, 19)))  # Juneteenth
    return d in holidays


def is_us_nyse_early_close_date(d: dt.date) -> bool:
    """Return True if civil date `d` is an NYSE early-close half-day (e.g. 13:00 ET, 210m)."""
    if d.weekday() >= 5 or is_us_nyse_holiday_date(d):
        return False
    if _EXCAL_START_DATE <= d <= _EXCAL_END_DATE:
        ec_map = _xnys_early_close_hm_map()
        return d in ec_map
    if d in _US_NYSE_SPECIAL_EARLY_CLOSES:
        return True
    y = d.year
    black_friday = _nth_weekday_of_month(y, 11, 3, 4) + dt.timedelta(days=1)
    if d == black_friday:
        return True
    if d == dt.date(y, 7, 3) and dt.date(y, 7, 4).weekday() in (1, 2, 3, 4):
        return True
    if d == dt.date(y, 12, 24) and d.weekday() in (0, 1, 2, 3):
        return True
    return False


def is_cn_a_share_holiday_date(d: dt.date) -> bool:
    """Return True if weekday civil date `d` is a CN A-share (SSE/SZSE) holiday closure (P0-11).

    Uses authoritative `exchange_calendars` XSHG (1992–2026, covering full Golden Week e.g.
    2023-10-02 & 2023-10-04, Spring Festival, Qingming, Labor Day, Dragon Boat, Mid-Autumn).
    Fails closed (raises RuntimeError/ValueError) rather than falling back to an incomplete list!
    """
    if d.weekday() >= 5:
        return False
    if _EXCAL_START_DATE <= d <= _EXCAL_END_DATE:
        sessions = _exchange_session_dates("XSHG")
        return d not in sessions
    raise ValueError(
        f"CN_A date {d.isoformat()} is outside authoritative XSHG schedule "
        f"[{_EXCAL_START_DATE.isoformat()}, {_EXCAL_END_DATE.isoformat()}] "
        "(refusing incomplete CN holiday fallback!)"
    )


def _utc_ns_from_local(local_dt: dt.datetime) -> int:
    utc_dt = local_dt.astimezone(dt.UTC)
    delta = utc_dt - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + utc_dt.microsecond * 1_000


def _local_dt_from_utc_ns(ts_ns: int, tz: ZoneInfo) -> dt.datetime:
    sec, rem_ns = divmod(int(ts_ns), 1_000_000_000)
    utc_dt = dt.datetime(1970, 1, 1, tzinfo=dt.UTC) + dt.timedelta(
        seconds=sec, microseconds=rem_ns // 1_000
    )
    return utc_dt.astimezone(tz)


def resolve_intraday_active_window_ns(
    market_id: MarketId,
    entry_ts_ns: int,
    active_minutes: int,
    *,
    early_close_dates_iso: frozenset[str] | None = None,
    holiday_dates_iso: frozenset[str] | None = None,
) -> int:
    """Resolve exact intraday `exit_ts_ns` against open exchange session & active minutes (P0-11).

    - `CRYPTO_24X7`: continuous 24/7 UTC; requires `active_minutes` full minutes (`H_4H` = 4h).
    - `US_EQ`: Mon–Fri non-holiday NYSE RTH (`09:30–16:00 ET`, `09:30–13:00 ET` on early-close
      days, backed by `exchange_calendars` XNYS); entry & exit MUST stay inside the same RTH
      session (rejects weekends, holidays like 2018-12-05, early-close truncations like
      2003-12-26 / Black Friday, and US 150-min stub windows for `H_4H`!).
    - `CN_A`: Mon–Fri non-holiday SSE/SZSE RTH (`09:30–11:30 CST` + `13:00–15:00 CST`, `240`
      active minutes total, backed by `exchange_calendars` XSHG excluding National Day etc.);
      skips the `11:30–13:00 CST` lunch break and rejects lunch/off-hours entries or windows
      exceeding `15:00 CST`.
    """
    if active_minutes <= 0:
        raise ValueError(f"active_minutes must be > 0, got {active_minutes}")
    ent = assert_utc_ns_int64(entry_ts_ns, "entry_ts_ns")
    dur_ns = int(active_minutes) * NS_PER_MINUTE
    mkt = MarketId(int(market_id))

    if mkt == MarketId.CRYPTO_24X7:
        return ent + dur_ns

    if mkt == MarketId.US_EQ:
        loc = _local_dt_from_utc_ns(ent, _TZ_NY)
        d = loc.date()
        d_iso = d.isoformat()
        if d.weekday() >= 5:
            raise ValueError(f"US_EQ exchange closed on weekend {d_iso} ({loc.isoformat()})")
        if is_us_nyse_holiday_date(d) or (
            holiday_dates_iso is not None and d_iso in holiday_dates_iso
        ):
            raise ValueError(f"US_EQ exchange closed on holiday {d_iso}")
        close_hr, close_mn = 16, 0
        if early_close_dates_iso is not None and d_iso in early_close_dates_iso:
            close_hr, close_mn = 13, 0
        elif _EXCAL_START_DATE <= d <= _EXCAL_END_DATE:
            ec_map = _xnys_early_close_hm_map()
            if ec_map is not None and d in ec_map:
                close_hr, close_mn = ec_map[d]
            elif ec_map is None and is_us_nyse_early_close_date(d):
                close_hr, close_mn = 13, 0
        elif is_us_nyse_early_close_date(d):
            close_hr, close_mn = 13, 0
        open_ns = _utc_ns_from_local(dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=_TZ_NY))
        close_ns = _utc_ns_from_local(
            dt.datetime(d.year, d.month, d.day, close_hr, close_mn, 0, tzinfo=_TZ_NY)
        )
        if not (open_ns <= ent < close_ns):
            raise ValueError(
                f"US_EQ entry {loc.isoformat()} outside active RTH "
                f"[09:30, {close_hr:02d}:{close_mn:02d}) ET"
            )
        exit_ns = ent + dur_ns
        if exit_ns > close_ns:
            rem_min = (close_ns - ent) / float(NS_PER_MINUTE)
            raise ValueError(
                f"US_EQ intraday window requires {active_minutes} active min, only "
                f"{rem_min:.1f} min remain before {close_hr:02d}:{close_mn:02d} ET close on {d_iso}"
            )
        return exit_ns

    # CN_A (SSE/SZSE): 09:30-11:30 & 13:00-15:00 Asia/Shanghai
    loc = _local_dt_from_utc_ns(ent, _TZ_SHANGHAI)
    d = loc.date()
    d_iso = d.isoformat()
    if d.weekday() >= 5:
        raise ValueError(f"CN_A exchange closed on weekend {d_iso} ({loc.isoformat()})")
    if is_cn_a_share_holiday_date(d) or (
        holiday_dates_iso is not None and d_iso in holiday_dates_iso
    ):
        raise ValueError(f"CN_A exchange closed on holiday {d_iso}")
    m_open = _utc_ns_from_local(dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=_TZ_SHANGHAI))
    m_close = _utc_ns_from_local(
        dt.datetime(d.year, d.month, d.day, 11, 30, 0, tzinfo=_TZ_SHANGHAI)
    )
    a_open = _utc_ns_from_local(dt.datetime(d.year, d.month, d.day, 13, 0, 0, tzinfo=_TZ_SHANGHAI))
    a_close = _utc_ns_from_local(dt.datetime(d.year, d.month, d.day, 15, 0, 0, tzinfo=_TZ_SHANGHAI))

    if m_open <= ent < m_close:
        rem_morn = m_close - ent
        if dur_ns <= rem_morn:
            return ent + dur_ns
        rem_after = dur_ns - rem_morn
        exit_ns = a_open + rem_after
        if exit_ns > a_close:
            avail_min = ((m_close - ent) + (a_close - a_open)) / float(NS_PER_MINUTE)
            raise ValueError(
                f"CN_A intraday window requires {active_minutes} active min, only "
                f"{avail_min:.1f} active min remain on {d_iso}"
            )
        return exit_ns
    if a_open <= ent < a_close:
        exit_ns = ent + dur_ns
        if exit_ns > a_close:
            avail_min = (a_close - ent) / float(NS_PER_MINUTE)
            raise ValueError(
                f"CN_A afternoon window requires {active_minutes} active min, only "
                f"{avail_min:.1f} active min remain before 15:00 CST on {d_iso}"
            )
        return exit_ns
    raise ValueError(
        f"CN_A entry {loc.isoformat()} falls in lunch break or outside RTH "
        "[09:30-11:30, 13:00-15:00) CST"
    )


# ---------------------------------------------------------------------------
# Penta-Temporal HorizonLabelSpec (§12.4 L573-595)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HorizonLabelSpec:
    """Canonical penta-temporal multi-horizon label contract (10 TradingView slots).

    Penta-temporal timestamps (all signed int64 UTC nanoseconds):
      1. `decision_ts_ns`: timestamp at which the prediction/decision is made
      2. `entry_ts_ns` (`label_start_ts_ns`): execution entry timestamp (>= decision)
      3. `exit_ts_ns` (`label_end_ts_ns`): execution exit timestamp (> entry)
      4. `settle_ts_ns`: settlement / corporate-action / exchange clearing timestamp (>= exit)
      5. `label_avail_ts_ns` (`matured_at_ts_ns`): effective label maturity (>= settle)
    """

    asset_uid: int
    market_id: MarketId
    horizon_id: HorizonId
    return_kind: ReturnKind
    execution_clock: ExecutionClock
    decision_ts_ns: int
    entry_ts_ns: int
    exit_ts_ns: int
    settle_ts_ns: int
    label_avail_ts_ns: int
    as_of_cutoff_ts_ns: int
    is_matured: bool
    value_fp64: float
    is_ruin_terminal: bool = False
    ruin_recovery_factor: float = 0.0
    dlret_provenance: DlretProvenance = DlretProvenance.NONE
    absent_reason: LabelAbsentReason = LabelAbsentReason.OK
    era_tag: EraTag = EraTag.FRESH
    beta_used_for_hedge: float | None = None
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    eps_ruin: float = DEFAULT_EPS_RUIN
    observed_active_minutes: int | None = None
    has_executable_quote: bool | None = None

    def __post_init__(self) -> None:
        if isinstance(self.asset_uid, bool) or not isinstance(self.asset_uid, int):
            raise TypeError("asset_uid must be int")
        if self.asset_uid < 0 or self.asset_uid > 0x3FFFFFFFFFFFFFFF:
            raise ValueError(f"asset_uid={self.asset_uid} out of [0, 2^62-1]")
        if not isinstance(self.market_id, MarketId):
            raise TypeError("market_id must be MarketId")
        if not isinstance(self.horizon_id, HorizonId):
            raise TypeError("horizon_id must be HorizonId")
        if not isinstance(self.return_kind, ReturnKind):
            raise TypeError("return_kind must be ReturnKind")
        if not isinstance(self.execution_clock, ExecutionClock):
            raise TypeError("execution_clock must be ExecutionClock")
        if not isinstance(self.absent_reason, LabelAbsentReason):
            raise TypeError("absent_reason must be LabelAbsentReason")
        if not isinstance(self.era_tag, EraTag):
            raise TypeError("era_tag must be EraTag")
        if not isinstance(self.data_mode, DataMode):
            raise TypeError("data_mode must be DataMode")
        if not isinstance(self.dlret_provenance, DlretProvenance):
            raise TypeError("dlret_provenance must be DlretProvenance")

        # Validate penta-temporal ordering (Mode A cutoff checked on decision & as_of;
        # label_avail >= SEAL_CUTOFF_TS_NS is allowed ONLY if marked IMMATURE/not matured!)
        dec = assert_utc_ns_int64(self.decision_ts_ns, "decision_ts_ns", data_mode=self.data_mode)
        ent = assert_utc_ns_int64(self.entry_ts_ns, "entry_ts_ns")
        ext = assert_utc_ns_int64(self.exit_ts_ns, "exit_ts_ns")
        stl = assert_utc_ns_int64(self.settle_ts_ns, "settle_ts_ns")
        avl = assert_utc_ns_int64(self.label_avail_ts_ns, "label_avail_ts_ns")
        asof = assert_utc_ns_int64(
            self.as_of_cutoff_ts_ns, "as_of_cutoff_ts_ns", data_mode=self.data_mode
        )

        if not (dec <= ent < ext <= stl <= avl):
            raise ValueError(
                f"penta-temporal ordering violated: decision={dec}, entry={ent}, "
                f"exit={ext}, settle={stl}, label_avail={avl}"
            )

        # Intraday & H_O2O forbid CLOSE_TO_CLOSE_LEGACY (§12.4 invariant #5)
        hdef = HORIZON_DEFINITIONS[self.horizon_id]
        if hdef.forbids_c2c_legacy and self.execution_clock == ExecutionClock.CLOSE_TO_CLOSE_LEGACY:
            raise ValueError(f"{self.horizon_id.name} forbids ExecutionClock.CLOSE_TO_CLOSE_LEGACY")

        # Intraday horizons (1m, 5m, 15m, 30m, 1h, 4h) do not exist pre-1992:
        # fail-closed unless explicitly tagged [ERA_ABSENT] = -1!
        if hdef.is_intraday and dec < INTRADAY_ERA_START_TS_NS:
            if self.era_tag != EraTag.ERA_ABSENT:
                raise ValueError(
                    f"intraday horizon {hdef.code_12} before 1992-01-01Z MUST carry "
                    f"era_tag=EraTag.ERA_ABSENT (-1), got {self.era_tag.name}"
                )
            if self.absent_reason != LabelAbsentReason.ERA_ABSENT:
                raise ValueError(
                    f"intraday horizon {hdef.code_12} before 1992-01-01Z MUST carry "
                    f"absent_reason=LabelAbsentReason.ERA_ABSENT, got {self.absent_reason.name}"
                )

        # Matured executable intraday labels MUST span an open exchange session with
        # exact active minutes AND carry explicit observed tape + executable quote
        # attestation (P0-11: rejects weekends, holidays, CN lunch, US 150m stubs, and
        # unattested direct HorizonLabelSpec(..., is_matured=True) construction!).
        if self.is_matured and hdef.is_intraday and hdef.active_minutes is not None:
            expected_exit = resolve_intraday_active_window_ns(
                self.market_id, ent, hdef.active_minutes
            )
            if ext != expected_exit:
                raise ValueError(
                    f"matured intraday {hdef.code_12} exit_ts_ns={ext} != expected active-session "
                    f"exit {expected_exit} for entry={ent} on {self.market_id.name}"
                )
            if (
                self.has_executable_quote is not True
                or self.observed_active_minutes is None
                or isinstance(
                    self.observed_active_minutes,
                    (bool, np.bool_, np.timedelta64, np.datetime64),
                )
                or not isinstance(self.observed_active_minutes, (int, np.integer))
                or int(self.observed_active_minutes) < hdef.active_minutes
            ):
                raise ValueError(
                    f"matured intraday {hdef.code_12} requires explicit observed tape & quote "
                    f"attestation (has_executable_quote=True and observed_active_minutes >= "
                    f"{hdef.active_minutes}; got quote={self.has_executable_quote!r}, "
                    f"observed_active_minutes={self.observed_active_minutes!r})"
                )

        # Mode A seal enforcement on matured labels
        mode_a_sealed_ok = self.data_mode != DataMode.MODE_A_PRE2024 or avl < SEAL_CUTOFF_TS_NS
        if self.is_matured and not mode_a_sealed_ok:
            raise SealViolationError(
                f"Mode A seal violation: label marked is_matured=True with "
                f"label_avail_ts_ns={avl} >= SEAL_CUTOFF_TS_NS ({SEAL_CUTOFF_TS_NS})"
            )

        expected_matured = (
            avl <= asof
            and self.absent_reason == LabelAbsentReason.OK
            and self.era_tag != EraTag.ERA_ABSENT
            and mode_a_sealed_ok
        )
        if self.is_matured != expected_matured:
            raise ValueError(
                f"is_matured={self.is_matured} inconsistent with maturity contract "
                f"(expected {expected_matured}; avail={avl}, as_of={asof}, "
                f"absent_reason={self.absent_reason.name}, era_tag={self.era_tag.name})"
            )

        # Non-matured labels MUST carry NaN (NEVER 0.0!)
        if not self.is_matured:
            if not math.isnan(self.value_fp64):
                raise ValueError(
                    f"immature/absent label MUST have value_fp64=NaN, got {self.value_fp64!r}"
                )
        else:
            val = assert_finite_fp64(self.value_fp64, "value_fp64")
            if self.is_ruin_terminal:
                if self.return_kind == ReturnKind.LOG_INCREMENT:
                    raise ValueError(
                        "LOG_INCREMENT is forbidden on ruin terminal rows (use survivor branch!)"
                    )
                rec = assert_finite_fp64(self.ruin_recovery_factor, "ruin_recovery_factor")
                if not (0.0 <= rec <= self.eps_ruin):
                    raise ValueError(f"ruin_recovery_factor={rec} must lie in [0, {self.eps_ruin}]")
                expected_simple = -1.0 if rec == 0.0 else (rec - 1.0)
                if self.return_kind == ReturnKind.RAW_SIMPLE and abs(val - expected_simple) > 1e-12:
                    raise ValueError(
                        f"ruin simple return {val} != expected {expected_simple} "
                        f"for recovery factor G={rec}"
                    )

        if self.beta_used_for_hedge is not None:
            assert_finite_fp64(self.beta_used_for_hedge, "beta_used_for_hedge")

    @property
    def label_start_ts_ns(self) -> int:
        return self.entry_ts_ns

    @property
    def label_end_ts_ns(self) -> int:
        return self.exit_ts_ns

    @property
    def matured_at_ts_ns(self) -> int:
        return self.label_avail_ts_ns

    @property
    def dedup_key(self) -> tuple[int, int, int, ExecutionClock, ReturnKind]:
        """Exact dedup key (§16.2): CN H_4H open->close and H_1D close->close stay distinct."""
        return (
            self.asset_uid,
            self.entry_ts_ns,
            self.exit_ts_ns,
            self.execution_clock,
            self.return_kind,
        )


def build_intraday_horizon_label_spec(
    *,
    asset_uid: int,
    market_id: MarketId,
    horizon: HorizonId | HorizonSlot12 | str,
    decision_ts_ns: int,
    as_of_cutoff_ts_ns: int,
    value_fp64: float,
    return_kind: ReturnKind = ReturnKind.LOG_INCREMENT,
    execution_clock: ExecutionClock | None = None,
    entry_lag_ns: int = 0,
    settle_lag_ns: int = 0,
    avail_lag_ns: int = 0,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
    vocabulary: Literal["strict", "10_slot", "12_slot"] | None = None,
    observed_active_minutes: int | None = None,
    has_executable_quote: bool | None = None,
    early_close_dates_iso: frozenset[str] | None = None,
    holiday_dates_iso: frozenset[str] | None = None,
    on_incomplete_window: Literal["raise", "mark_absent"] = "raise",
) -> HorizonLabelSpec:
    """Build a penta-temporal intraday `HorizonLabelSpec` (`1m, 5m, 15m, 30m, 1h, 4h`).

    Guarantees (P0-11 + P1-1):
      - Requires unambiguous horizon or explicit `vocabulary` (e.g. `vocabulary="12_slot"`
        for `"H_1M"`).
      - Pre-1992 (`decision_ts_ns < 1992-01-01T00:00:00Z`) emits honest
        `era_tag=EraTag.ERA_ABSENT (-1)`, `absent_reason=LabelAbsentReason.ERA_ABSENT`,
        `is_matured=False`, and `value_fp64=NaN`.
      - Post-1992 validates open exchange sessions (US NYSE RTH + holidays + early closes,
        CN morning/lunch/afternoon active minutes, Crypto 24/7 complete hours), executable
        quote availability, and observed active minutes (`>= active_minutes`). Fails closed
        with `ValueError` (or `NOT_A_TRADING_SESSION` / `NO_INTRADAY_TAPE` when
        `on_incomplete_window="mark_absent"`).
      - Immature or Mode A post-2024 maturity emits `absent_reason=LabelAbsentReason.IMMATURE`,
        `is_matured=False`, and `value_fp64=NaN`.
    """
    hid = resolve_horizon_id(horizon, vocabulary=vocabulary)
    hdef = HORIZON_DEFINITIONS[hid]
    if not hdef.is_intraday or hdef.active_minutes is None:
        raise ValueError(
            f"build_intraday_horizon_label_spec requires an intraday horizon, got {hdef.code_12}"
        )
    if entry_lag_ns < 0 or settle_lag_ns < 0 or avail_lag_ns < 0:
        raise ValueError("entry_lag_ns, settle_lag_ns, and avail_lag_ns must be >= 0")

    dec = assert_utc_ns_int64(decision_ts_ns, "decision_ts_ns", data_mode=data_mode)
    asof = assert_utc_ns_int64(as_of_cutoff_ts_ns, "as_of_cutoff_ts_ns", data_mode=data_mode)
    entry_ts = dec + int(entry_lag_ns)
    clock = hdef.default_clock if execution_clock is None else execution_clock
    if hdef.forbids_c2c_legacy and clock == ExecutionClock.CLOSE_TO_CLOSE_LEGACY:
        raise ValueError(f"{hid.name} forbids ExecutionClock.CLOSE_TO_CLOSE_LEGACY")

    if dec < INTRADAY_ERA_START_TS_NS:
        exit_ts = entry_ts + hdef.active_minutes * NS_PER_MINUTE
        settle_ts = exit_ts + int(settle_lag_ns)
        avail_ts = settle_ts + int(avail_lag_ns)
        return HorizonLabelSpec(
            asset_uid=asset_uid,
            market_id=market_id,
            horizon_id=hid,
            return_kind=return_kind,
            execution_clock=clock,
            decision_ts_ns=dec,
            entry_ts_ns=entry_ts,
            exit_ts_ns=exit_ts,
            settle_ts_ns=settle_ts,
            label_avail_ts_ns=avail_ts,
            as_of_cutoff_ts_ns=asof,
            is_matured=False,
            value_fp64=float("nan"),
            absent_reason=LabelAbsentReason.ERA_ABSENT,
            era_tag=EraTag.ERA_ABSENT,
            data_mode=data_mode,
        )

    # Validate exchange session & active minutes (P0-11)
    try:
        exit_ts = resolve_intraday_active_window_ns(
            market_id,
            entry_ts,
            hdef.active_minutes,
            early_close_dates_iso=early_close_dates_iso,
            holiday_dates_iso=holiday_dates_iso,
        )
    except ValueError:
        if on_incomplete_window == "mark_absent":
            nom_exit = entry_ts + hdef.active_minutes * NS_PER_MINUTE
            settle_ts = nom_exit + int(settle_lag_ns)
            avail_ts = settle_ts + int(avail_lag_ns)
            return HorizonLabelSpec(
                asset_uid=asset_uid,
                market_id=market_id,
                horizon_id=hid,
                return_kind=return_kind,
                execution_clock=clock,
                decision_ts_ns=dec,
                entry_ts_ns=entry_ts,
                exit_ts_ns=nom_exit,
                settle_ts_ns=settle_ts,
                label_avail_ts_ns=avail_ts,
                as_of_cutoff_ts_ns=asof,
                is_matured=False,
                value_fp64=float("nan"),
                absent_reason=LabelAbsentReason.NOT_A_TRADING_SESSION,
                era_tag=EraTag.FRESH,
                data_mode=data_mode,
            )
        raise

    settle_ts = exit_ts + int(settle_lag_ns)
    avail_ts = settle_ts + int(avail_lag_ns)

    # Validate observed tape coverage & executable quote presence (P0-11 fail-closed:
    # NEVER default to matured when observed_active_minutes or has_executable_quote is omitted!)
    insufficient_tape = (
        (has_executable_quote is not True)
        or (observed_active_minutes is None)
        or isinstance(observed_active_minutes, (bool, np.bool_, np.timedelta64, np.datetime64))
        or not isinstance(observed_active_minutes, (int, np.integer))
        or (int(observed_active_minutes) < hdef.active_minutes)
    )
    if insufficient_tape:
        if on_incomplete_window == "mark_absent":
            return HorizonLabelSpec(
                asset_uid=asset_uid,
                market_id=market_id,
                horizon_id=hid,
                return_kind=return_kind,
                execution_clock=clock,
                decision_ts_ns=dec,
                entry_ts_ns=entry_ts,
                exit_ts_ns=exit_ts,
                settle_ts_ns=settle_ts,
                label_avail_ts_ns=avail_ts,
                as_of_cutoff_ts_ns=asof,
                is_matured=False,
                value_fp64=float("nan"),
                absent_reason=LabelAbsentReason.NO_INTRADAY_TAPE,
                era_tag=EraTag.FRESH,
                data_mode=data_mode,
            )
        raise ValueError(
            f"intraday {hdef.code_12} failed observed tape/quote gate "
            f"(has_executable_quote={has_executable_quote}, "
            f"observed_active_minutes={observed_active_minutes}, required={hdef.active_minutes})"
        )

    sealed_ok = data_mode != DataMode.MODE_A_PRE2024 or avail_ts < SEAL_CUTOFF_TS_NS
    if avail_ts > asof or not sealed_ok:
        return HorizonLabelSpec(
            asset_uid=asset_uid,
            market_id=market_id,
            horizon_id=hid,
            return_kind=return_kind,
            execution_clock=clock,
            decision_ts_ns=dec,
            entry_ts_ns=entry_ts,
            exit_ts_ns=exit_ts,
            settle_ts_ns=settle_ts,
            label_avail_ts_ns=avail_ts,
            as_of_cutoff_ts_ns=asof,
            is_matured=False,
            value_fp64=float("nan"),
            absent_reason=LabelAbsentReason.IMMATURE,
            era_tag=EraTag.FRESH,
            data_mode=data_mode,
        )

    return HorizonLabelSpec(
        asset_uid=asset_uid,
        market_id=market_id,
        horizon_id=hid,
        return_kind=return_kind,
        execution_clock=clock,
        decision_ts_ns=dec,
        entry_ts_ns=entry_ts,
        exit_ts_ns=exit_ts,
        settle_ts_ns=settle_ts,
        label_avail_ts_ns=avail_ts,
        as_of_cutoff_ts_ns=asof,
        is_matured=True,
        value_fp64=value_fp64,
        absent_reason=LabelAbsentReason.OK,
        era_tag=EraTag.FRESH,
        data_mode=data_mode,
        observed_active_minutes=int(observed_active_minutes),
        has_executable_quote=True,
    )


# ---------------------------------------------------------------------------
# Log-Space Telescoping, 19Q Jensen Quadrature & Anti-sqrt(h) Guard (§17.4 B)
# ---------------------------------------------------------------------------


_LOG_DBL_MAX: float = math.log(sys.float_info.max)


def telescoping_log_returns(
    segment_wealth_factors: Sequence[float],
    *,
    eps_ruin: float = DEFAULT_EPS_RUIN,
) -> tuple[float, float, bool, float]:
    """Exact log-space telescoping restricted strictly to the survivor branch G > eps_ruin.

    Parameters
    ----------
    segment_wealth_factors : Sequence[float]
        Contiguous non-overlapping gross wealth factors `G_s = k_s*(P_s + d_s)/P_{s-1} >= 0`.

    Returns
    -------
    (log_return_survivor, simple_return, is_ruin_terminal, ruin_recovery_factor)
      - If total wealth `G_total > eps_ruin`: returns `(sum(log(G_s)), G_total - 1.0, False, 0.0)`
        where `exp(log_return_survivor) == G_total` to FP64 machine precision.
      - If `G_total == 0.0` (exact bankruptcy): returns `(NaN, -1.0, True, 0.0)`.
      - If `0 < G_total <= eps_ruin` (near-ruin residual recovery): returns
        `(NaN, G_total - 1.0, True, G_total)` — NEVER collapses `0 < G <= eps_ruin` to `-1.0`!
    """
    if isinstance(segment_wealth_factors, np.ma.MaskedArray):
        raise TypeError("segment_wealth_factors must not be a numpy.ma.MaskedArray")
    eps_r = assert_finite_fp64(eps_ruin, "eps_ruin")
    if eps_r < 0.0:
        raise ValueError(f"eps_ruin must be >= 0, got {eps_r}")
    if len(segment_wealth_factors) == 0:
        raise ValueError("segment_wealth_factors must be non-empty")

    log_terms: list[float] = []
    exact_zero = False
    _ln2 = math.log(2.0)
    for idx, g_raw in enumerate(segment_wealth_factors):
        if isinstance(g_raw, (bool, np.bool_, np.timedelta64, np.datetime64)):
            raise TypeError(
                f"segment_wealth_factors[{idx}] must be finite real, got {type(g_raw).__name__}"
            )
        g_val = float(g_raw) if isinstance(g_raw, (np.floating, np.integer)) else g_raw
        g = assert_finite_fp64(g_val, f"segment_wealth_factors[{idx}]")
        if g < 0.0:
            raise ValueError(f"wealth factor G[{idx}]={g} cannot be negative")
        if g == 0.0:
            exact_zero = True
            break
        mant, exp2 = math.frexp(g)
        log_terms.append(math.log(mant))
        if exp2 != 0:
            log_terms.append(exp2 * _ln2)

    if exact_zero:
        return (float("nan"), -1.0, True, 0.0)

    log_total = math.fsum(log_terms)
    if not math.isfinite(log_total) or log_total > _LOG_DBL_MAX:
        raise ValueError(
            f"compounded log_total={log_total!r} exceeds IEEE binary64 exp domain "
            f"(max {_LOG_DBL_MAX:.6f})"
        )
    try:
        g_total = math.exp(log_total)
    except OverflowError:
        raise ValueError(
            f"compounded log_total={log_total!r} exceeds IEEE binary64 exp domain"
        ) from None
    if g_total <= eps_r:
        return (float("nan"), g_total - 1.0, True, g_total)
    try:
        simple_ret = math.expm1(log_total)
    except OverflowError:
        raise ValueError(
            f"compounded log_total={log_total!r} exceeds IEEE binary64 expm1 domain"
        ) from None
    return (log_total, simple_ret, False, 0.0)


def expected_simple_from_19q_log(
    quantiles_19_log: Sequence[float] | np.ndarray,
    *,
    return_kind: ReturnKind = ReturnKind.LOG_INCREMENT,
    p_ruin: float = 0.0,
    ruin_recovery_mean: float = 0.0,
    eps_ruin: float = DEFAULT_EPS_RUIN,
) -> float:
    """Exact FP64 19-quantile Jensen quadrature + explicit ruin/near-ruin mixture (§17.4 B).

    E[R_simp] = (1 - p_ruin) * sum_{j=1}^{19} w_j * expm1(q_log(tau_j))
                + p_ruin * (ruin_recovery_mean - 1.0)

    Raises TypeError if `return_kind != ReturnKind.LOG_INCREMENT` (§12.4 invariant #6).
    """
    if isinstance(quantiles_19_log, np.ma.MaskedArray):
        raise TypeError("quantiles_19_log must not be a numpy.ma.MaskedArray")
    if return_kind != ReturnKind.LOG_INCREMENT:
        raise TypeError(
            f"expected_simple_from_19q_log requires ReturnKind.LOG_INCREMENT, "
            f"got {return_kind!r} (applying expm1 to simple/residual returns is an error!)"
        )
    pr = assert_finite_fp64(p_ruin, "p_ruin")
    if not (0.0 <= pr <= 1.0):
        raise ValueError(f"p_ruin must lie in [0, 1], got {pr}")
    g_rec = assert_finite_fp64(ruin_recovery_mean, "ruin_recovery_mean")
    if not (0.0 <= g_rec <= eps_ruin):
        raise ValueError(f"ruin_recovery_mean={g_rec} must lie in [0, {eps_ruin}]")

    qs: list[float] = []
    for i, x in enumerate(quantiles_19_log):
        if isinstance(x, (bool, np.bool_, np.timedelta64, np.datetime64)):
            raise TypeError(f"quantiles_19_log[{i}] must be finite real, got {type(x).__name__}")
        try:
            xf = float(x)
        except OverflowError:
            raise ValueError(
                f"quantiles_19_log[{i}] overflows IEEE binary64: {_fmt_safe_int(x)}"
            ) from None
        qs.append(assert_finite_fp64(xf, f"quantiles_19_log[{i}]"))
    if len(qs) != 19:
        raise ValueError(f"expected exactly 19 log-quantiles, got {len(qs)}")
    for j in range(18):
        if qs[j] > qs[j + 1]:
            raise ValueError(
                f"quantiles_19_log must be non-decreasing (flat atoms allowed), "
                f"got q[{j}]={qs[j]} > q[{j + 1}]={qs[j + 1]}"
            )

    surv_terms: list[float] = []
    for j, (w, q) in enumerate(zip(CANONICAL_19Q_WEIGHTS, qs, strict=True)):
        if q > _LOG_DBL_MAX:
            raise ValueError(
                f"quantiles_19_log[{j}]={q} exceeds IEEE binary64 expm1 domain "
                f"(max {_LOG_DBL_MAX:.6f})"
            )
        try:
            term = w * math.expm1(q)
        except OverflowError:
            raise ValueError(
                f"quantiles_19_log[{j}]={q} exceeds IEEE binary64 expm1 domain"
            ) from None
        if not math.isfinite(term):
            raise ValueError(f"quantiles_19_log[{j}]={q} produced non-finite quadrature term")
        surv_terms.append(term)
    try:
        e_surv = math.fsum(surv_terms)
    except OverflowError:
        raise ValueError(
            "expected_simple_from_19q_log quadrature sum exceeds IEEE binary64 domain"
        ) from None
    out = (1.0 - pr) * e_surv + pr * (g_rec - 1.0)
    if not math.isfinite(out):
        raise ValueError(f"expected_simple_from_19q_log produced non-finite result {out!r}")
    return out


def assert_no_sqrt_h_scaling(
    y_1d: np.ndarray,
    y_h: np.ndarray,
    horizon_steps: int,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-7,
    min_nonzero_samples: int = 8,
) -> None:
    """Fail-closed detector banning legacy `y_h = y_1d * sqrt(h)` synthetic label fabrication."""
    if horizon_steps <= 1:
        return
    a = np.asarray(y_1d, dtype=np.float64).reshape(-1)
    b = np.asarray(y_h, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        raise ValueError(f"y_1d shape {a.shape} != y_h shape {b.shape}")
    fin = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 1e-9)
    if int(fin.sum()) < int(min_nonzero_samples):
        return
    scaled = a[fin] * math.sqrt(float(horizon_steps))
    if bool(np.allclose(b[fin], scaled, rtol=rtol, atol=atol)):
        raise ForbiddenHorizonScalingError(
            f"detected forbidden synthetic y_h == y_1d * sqrt({horizon_steps}) scaling "
            f"across {int(fin.sum())} samples!"
        )


def _as_strict_int64_array(arr: Any, name: str) -> np.ndarray:
    """Validate STRICT signed integer dtype (`kind == 'i'`) BEFORE casting to `np.int64` (P1-20).

    Rejects ALL unsigned dtypes (`uint8/16/32/64`), mixed Python sequences containing unsigned
    scalars (`[np.uint8(10), np.int64(17)]`), `bool`/`np.bool_`, `timedelta64`/`datetime64`,
    and floating-point arrays so unsigned values can NEVER coerce or wrap to signed int64.
    """
    if not isinstance(arr, np.ndarray) and isinstance(arr, (list, tuple)):

        def _validate_seq(seq: Any, prefix: str) -> None:
            for idx, v in enumerate(seq):
                if isinstance(v, (list, tuple)):
                    _validate_seq(v, f"{prefix}[{idx}]")
                elif isinstance(v, np.ndarray):
                    _as_strict_int64_array(v, f"{prefix}[{idx}]")
                elif isinstance(
                    v, (bool, np.bool_, np.unsignedinteger, np.timedelta64, np.datetime64)
                ) or not isinstance(v, (int, np.integer)):
                    raise TypeError(
                        f"{prefix}[{idx}] must be signed integer, got {type(v).__name__}"
                    )
                else:
                    iv = int(v)
                    if iv < INT64_MIN_SENTINEL or iv > INT64_MAX:
                        raise ValueError(
                            f"{prefix}[{idx}]={_fmt_safe_int(iv)} out of signed int64 range"
                        )

        _validate_seq(arr, name)
    if isinstance(arr, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a numpy.ma.MaskedArray")
    raw = np.asarray(arr)
    if raw.dtype.kind == "i":
        return raw.astype(np.int64, copy=False)
    if raw.dtype == object:
        flat = raw.reshape(-1).tolist()
        for idx, v in enumerate(flat):
            if isinstance(
                v, (bool, np.bool_, np.unsignedinteger, np.timedelta64, np.datetime64)
            ) or not isinstance(v, (int, np.integer)):
                raise TypeError(f"{name}[{idx}] must be signed integer, got {type(v).__name__}")
            iv = int(v)
            if iv < INT64_MIN_SENTINEL or iv > INT64_MAX:
                raise ValueError(f"{name}[{idx}]={_fmt_safe_int(iv)} out of signed int64 range")
        return np.array(flat, dtype=np.int64).reshape(raw.shape)
    raise TypeError(
        f"{name} requires strict signed integer dtype (kind=='i'), got dtype={raw.dtype} "
        "(refusing unsigned/non-integer coercion)"
    )


def _as_strict_reason_code_array(values: Any, name: str) -> np.ndarray:
    """Validate `LabelAbsentReason` (<u1) array accepting `uint8` and signed ints (9A-P1-1)."""
    if isinstance(values, np.ndarray):
        raw = values
    else:
        raw = np.asarray(values)
    if raw.dtype == np.uint8:
        return raw.astype(np.int64, copy=False)
    if raw.dtype.kind == "i":
        out = np.asarray(raw, dtype=np.int64)
        if out.size > 0 and (int(out.min()) < 0 or int(out.max()) > 255):
            raise ValueError(f"{name} codes must lie in [0, 255], got [{out.min()}, {out.max()}]")
        return out
    raise TypeError(
        f"{name} requires uint8 (<u1) or signed integer reason codes, got dtype={raw.dtype} "
        "(9A-P1-1)"
    )


def infer_horizon_maturity_mask_v15(
    matured_at_ts_ns: np.ndarray,
    absent_reason: np.ndarray,
    is_ruin_terminal: np.ndarray,
    fold_cutoff_ts_ns: int,
    *,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(M_valid, M_log)` 3D cell maturity masks BEFORE losses/NaN (§17.4 B #3).

    - `M_valid = (absent_reason == OK) & (matured_at_ts_ns != INT64_MIN)`
      `& (matured_at_ts_ns >= EARLIEST_VALID_TS_NS) & (matured_at_ts_ns < effective_cutoff)`
    - `M_log   = M_valid & (~is_ruin_terminal)`
    """
    cutoff = assert_utc_ns_int64(fold_cutoff_ts_ns, "fold_cutoff_ts_ns", data_mode=data_mode)
    if data_mode == DataMode.MODE_A_PRE2024:
        cutoff = min(cutoff, SEAL_CUTOFF_TS_NS)
    mat = _as_strict_int64_array(matured_at_ts_ns, "matured_at_ts_ns")
    abs_r = _as_strict_reason_code_array(absent_reason, "absent_reason")
    ruin = np.asarray(is_ruin_terminal, dtype=bool)
    if not (mat.shape == abs_r.shape == ruin.shape):
        raise ValueError("matured_at_ts_ns, absent_reason, and is_ruin_terminal shapes must match")
    m_valid = (
        (abs_r == int(LabelAbsentReason.OK))
        & (mat != INT64_MIN_SENTINEL)
        & (mat >= EARLIEST_VALID_TS_NS)
        & (mat < cutoff)
    )
    m_log = m_valid & (~ruin)
    return m_valid, m_log


# ---------------------------------------------------------------------------
# Shifted H_1Y Pre-2024 Calendar Builder (Witness #5, §16.2 L1038-1044)
# ---------------------------------------------------------------------------


def epoch_day_to_utc_ns(day_int: int) -> int:
    """Convert days since 1970-01-01 to 00:00:00Z signed int64 UTC nanoseconds."""
    if not is_strict_int(day_int):
        raise TypeError(f"day_int must be strict integer, got {type(day_int).__name__}")
    di = int(day_int)
    ns = di * NS_PER_DAY
    if ns < INT64_MIN_SENTINEL or ns > INT64_MAX:
        raise ValueError(f"day_int={_fmt_safe_int(di)} overflows signed int64 UTC nanoseconds")
    return ns


_TZ_NY = ZoneInfo("America/New_York")
_TZ_SHANGHAI = ZoneInfo("Asia/Shanghai")


def session_open_ts_ns(market_id: MarketId, day_int: int) -> int:
    """Canonical UTC nanosecond timestamp for a market session's opening auction (exact TZ/DST)."""
    if not is_strict_int(day_int):
        raise TypeError(f"day_int must be strict integer, got {type(day_int).__name__}")
    di = int(day_int)
    if market_id == MarketId.CRYPTO_24X7:
        return epoch_day_to_utc_ns(di)  # 00:00:00 UTC
    d = _EPOCH_ORIGIN + dt.timedelta(days=di)
    if market_id == MarketId.CN_A:
        local_dt = dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=_TZ_SHANGHAI)
    else:
        local_dt = dt.datetime(d.year, d.month, d.day, 9, 30, 0, tzinfo=_TZ_NY)
    utc_dt = local_dt.astimezone(dt.UTC)
    delta = utc_dt - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


def session_close_ts_ns(market_id: MarketId, day_int: int) -> int:
    """Canonical UTC nanosecond timestamp for a market session's close availability (exact TZ/DST).

    For `CRYPTO_24X7` (P0-6), the daily bar `[day_int 00:00Z, (day_int+1) 00:00Z)` completes and
    becomes observable at exact `(day_int + 1) * NS_PER_DAY` (`00:00:00Z` next day, NEVER 1ns
    early!). Thus `2023-12-31` open (`2023-12-31T00:00:00Z`) is `< 2024-01-01T00:00:00Z` while
    `2023-12-31` completed close (`2024-01-01T00:00:00Z`) is excluded from Mode A!
    """
    if not is_strict_int(day_int):
        raise TypeError(f"day_int must be strict integer, got {type(day_int).__name__}")
    if market_id == MarketId.CRYPTO_24X7:
        return epoch_day_to_utc_ns(int(day_int) + 1)
    d = _EPOCH_ORIGIN + dt.timedelta(days=int(day_int))
    if market_id == MarketId.CN_A:
        local_dt = dt.datetime(d.year, d.month, d.day, 15, 0, 0, tzinfo=_TZ_SHANGHAI)
    else:
        close_hr = 13 if is_us_nyse_early_close_date(d) else 16
        local_dt = dt.datetime(d.year, d.month, d.day, close_hr, 0, 0, tzinfo=_TZ_NY)
    utc_dt = local_dt.astimezone(dt.UTC)
    delta = utc_dt - dt.datetime(1970, 1, 1, tzinfo=dt.UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000


@dataclass(frozen=True, slots=True)
class PhaseWindow:
    """Exact decision, entry, exit, and theoretical maturity bounds for one grid phase."""

    name: str
    start_idx: int
    end_idx: int  # inclusive
    n_decisions: int
    start_date_iso: str
    end_date_iso: str
    first_exit_idx: int
    last_exit_idx: int
    last_exit_date_iso: str
    max_label_avail_ts_ns: int


@dataclass(frozen=True, slots=True)
class ShiftedH1YCalendar:
    """Theoretical pre-2024 shifted H_1Y grid split (120/120/252 val/cal/eval grid decisions).

    NOTE (P1-20): This receipt reflects theoretical session-grid bounds only (`calendar_basis =
    "THEORETICAL_GRID_ONLY"`). Real per-asset maturity (accounting for untradeable entries,
    early delistings, and DLRET filing availability) MUST be audited separately via
    `evaluate_per_asset_h1y_maturity(...)`.
    """

    market_id: MarketId
    execution_clock: ExecutionClock
    horizon_steps: int
    entry_lag_steps: int
    total_maturity_shift: int
    embargo_sessions: int
    train: PhaseWindow
    val: PhaseWindow
    cal: PhaseWindow
    eval: PhaseWindow
    last_theoretical_exit_date_iso: str
    max_label_avail_ts_ns: int
    calendar_basis: str = "THEORETICAL_GRID_ONLY"
    is_theoretical_grid_only: bool = True
    session_epochs_sha256: str = ""

    @property
    def theoretical_max_label_avail_ts_ns(self) -> int:
        return self.max_label_avail_ts_ns

    def verify_zero_overlap_and_seal(self) -> None:
        """Fail-closed verification of non-empty phases, embargoes, 0 overlap, and < 2024-01-01Z."""
        if isinstance(self.embargo_sessions, bool) or self.embargo_sessions < 0:
            raise ValueError(
                f"embargo_sessions must be non-bool int >= 0, got {self.embargo_sessions!r}"
            )
        phases = (self.train, self.val, self.cal, self.eval)
        for p in phases:
            # 11A-P1-3: Reject inverted or empty PhaseWindow (e.g. n_val <= 0 -> start > end)
            if (
                p.start_idx < 0
                or p.start_idx > p.end_idx
                or p.n_decisions < 1
                or (p.end_idx - p.start_idx + 1) != p.n_decisions
                or p.first_exit_idx > p.last_exit_idx
            ):
                raise ValueError(
                    f"invalid phase window {p.name}: start_idx={p.start_idx}, "
                    f"end_idx={p.end_idx}, n_decisions={p.n_decisions}, "
                    f"first_exit_idx={p.first_exit_idx}, last_exit_idx={p.last_exit_idx} "
                    "(11A-P1-3)"
                )
            if p.max_label_avail_ts_ns >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"phase {p.name} leaks past 2024-01-01Z: "
                    f"max_label_avail_ts_ns={p.max_label_avail_ts_ns}"
                )
        for prev_p, next_p in zip(phases[:-1], phases[1:], strict=True):
            gap = next_p.start_idx - prev_p.last_exit_idx - 1
            if gap < self.embargo_sessions:
                raise ValueError(
                    f"embargo violation between {prev_p.name} "
                    f"(last_exit={prev_p.last_exit_idx}) and {next_p.name} "
                    f"(start={next_p.start_idx}): gap={gap} < {self.embargo_sessions}"
                )


@dataclass(frozen=True, slots=True)
class PerAssetH1YMaturitySummary:
    """Realized per-asset annual label maturity partition for one calendar phase (P1-20)."""

    phase_name: str
    n_decision_asset_cells: int
    n_untradeable_entry: int
    n_eligible_survivor_matured: int
    n_dlret_resolved_matured: int
    n_immature: int
    n_delisted_unresolved: int
    max_realized_label_avail_ts_ns: int | None


def evaluate_per_asset_h1y_maturity(
    calendar: ShiftedH1YCalendar,
    session_epochs: Sequence[int] | np.ndarray,
    traded_mask: np.ndarray,
    *,
    dlret_exit_idx: np.ndarray | None = None,
    dlret_avail_ts_ns: np.ndarray | None = None,
    dlret_valid_mask: np.ndarray | None = None,
    survivor_avail_ts_ns: np.ndarray | None = None,
    settlement_lag_ns: int = 0,
    allow_theoretical_survivor_clock: bool = False,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> dict[str, PerAssetH1YMaturitySummary]:
    """Partition every `(decision, asset)` cell per phase into real realized maturity counts.

    Parameters
    ----------
    calendar : ShiftedH1YCalendar
        Theoretical grid calendar from `build_shifted_h1y_pre2024_calendar`.
    session_epochs : (T,) int64
        Market session epoch days.
    traded_mask : (T, N) bool
        Observed tradability mask per session and asset (BOTH entry & exit tradability checked!).
    dlret_exit_idx : (N,) int64, optional
        Delisting exit session index (`-1` if never delisted/missing) per asset. Must satisfy
        `ent_idx <= dlret_exit_idx <= ex_idx` and `dlret_exit_idx >= last_tr` to resolve a
        delisting within the `[ent_idx, ex_idx]` horizon window (P1-20).
    dlret_avail_ts_ns : (N,) int64, optional
        Availability timestamp of evidenced terminal DLRET per asset (`INT64_MIN_SENTINEL` when
        missing; negative Unix timestamps before 1970-01-01 ARE fully supported!).
    dlret_valid_mask : (N,) bool, optional
        Explicit boolean indicator that `dlret_avail_ts_ns` is observed/valid. If omitted,
        validity requires `dlret_avail_ts_ns != INT64_MIN_SENTINEL` and `>= EARLIEST_VALID_TS_NS`.
    survivor_avail_ts_ns : (T,) or (T, N) int64
        Actual availability clock per exit session (or per `(exit_session, asset)`). Required
        unless `allow_theoretical_survivor_clock=True` (P1-20: NEVER silently defaults to
        `scheduled_clock + 0`). Must satisfy `!= INT64_MIN_SENTINEL`, `>= EARLIEST_VALID_TS_NS`,
        `>= scheduled_exit_ts`, and `< cutoff_ns` for a survivor cell to count as matured.
    settlement_lag_ns : int, optional
        Non-negative settlement/availability lag added to scheduled exit ONLY when
        `allow_theoretical_survivor_clock=True` and `survivor_avail_ts_ns is None`.
    allow_theoretical_survivor_clock : bool, default False
        Explicit opt-in for calendar-only synthetic dry runs when `survivor_avail_ts_ns` is None.
    """
    # 9A-P0-1: Require strict DataMode enum AND strict bool opt-in (reject "0" / "false"!)
    if not isinstance(data_mode, DataMode):
        raise TypeError(
            f"data_mode must be DataMode enum, got {type(data_mode).__name__} ({data_mode!r}) "
            "(9A-P0-1)"
        )
    if not isinstance(allow_theoretical_survivor_clock, bool):
        raise TypeError(
            "allow_theoretical_survivor_clock must be bool, got "
            f"{type(allow_theoretical_survivor_clock).__name__} "
            f"({allow_theoretical_survivor_clock!r}) (9A-P0-1)"
        )
    ep = _as_strict_int64_array(session_epochs, "session_epochs").reshape(-1)
    if ep.size == 0 or (ep.size > 1 and bool(np.any(ep[1:] <= ep[:-1]))):
        raise ValueError("session_epochs must be non-empty and strictly increasing (7A-P1-1)")
    if (
        calendar.market_id == MarketId.CRYPTO_24X7
        and ep.size > 1
        and bool(np.any(ep[1:] != ep[:-1] + 1))
    ):
        raise ValueError(
            "CRYPTO_24X7 session_epochs must be contiguous daily civil days (diff == 1) "
            "in evaluate_per_asset_h1y_maturity (7A-P1-1)"
        )
    # 7A-P1-1: Fail closed unless calendar carries a valid 64-char session_epochs_sha256 binding!
    if (
        not isinstance(calendar.session_epochs_sha256, str)
        or len(calendar.session_epochs_sha256) != 64
    ):
        raise ValueError(
            "evaluate_per_asset_h1y_maturity requires calendar.session_epochs_sha256 "
            "(64-char SHA-256 digest binding the full interior session grid, 7A-P1-1)"
        )
    ep_sha = hashlib.sha256(np.ascontiguousarray(ep, dtype=np.int64).tobytes()).hexdigest()
    if ep_sha != calendar.session_epochs_sha256:
        raise ValueError(
            "session_epochs do not match calendar.session_epochs_sha256 "
            f"({ep_sha[:12]} != {calendar.session_epochs_sha256[:12]}) (7A-P1-1)"
        )
    for ph in (calendar.train, calendar.val, calendar.cal, calendar.eval):
        if (
            ph.start_idx < 0
            or ph.end_idx < ph.start_idx
            or ph.last_exit_idx < ph.end_idx
            or ph.last_exit_idx >= ep.size
        ):
            raise ValueError(
                f"calendar phase {ph.name!r} indices [{ph.start_idx}..{ph.end_idx} -> "
                f"{ph.last_exit_idx}] out of bounds for T={ep.size} (7A-P1-1)"
            )
        got_start = (_EPOCH_ORIGIN + dt.timedelta(days=int(ep[ph.start_idx]))).isoformat()
        got_exit = (_EPOCH_ORIGIN + dt.timedelta(days=int(ep[ph.last_exit_idx]))).isoformat()
        if got_start != ph.start_date_iso or got_exit != ph.last_exit_date_iso:
            raise ValueError(
                f"calendar phase {ph.name!r} date mismatch vs session_epochs: "
                f"start={got_start} (expected {ph.start_date_iso}), "
                f"last_exit={got_exit} (expected {ph.last_exit_date_iso}) (7A-P1-1)"
            )
    tr = np.asarray(traded_mask, dtype=bool)
    if tr.ndim != 2 or tr.shape[0] != ep.size:
        raise ValueError(f"traded_mask shape {tr.shape} incompatible with T={ep.size}")
    if settlement_lag_ns < 0:
        raise ValueError(f"settlement_lag_ns must be >= 0, got {settlement_lag_ns}")
    if survivor_avail_ts_ns is None and not allow_theoretical_survivor_clock:
        raise ValueError(
            "evaluate_per_asset_h1y_maturity requires explicit survivor_avail_ts_ns "
            "(P1-20 fail-closed: will not silently default survivors to scheduled_clock + 0; "
            "pass allow_theoretical_survivor_clock=True only for synthetic calendar dry runs)"
        )
    t_len, n_a = tr.shape
    dl_idx = (
        np.full(n_a, -1, dtype=np.int64)
        if dlret_exit_idx is None
        else _as_strict_int64_array(dlret_exit_idx, "dlret_exit_idx").reshape(n_a)
    )
    dl_avail = (
        np.full(n_a, INT64_MIN_SENTINEL, dtype=np.int64)
        if dlret_avail_ts_ns is None
        else _as_strict_int64_array(dlret_avail_ts_ns, "dlret_avail_ts_ns").reshape(n_a)
    )
    dl_valid = (
        None if dlret_valid_mask is None else np.asarray(dlret_valid_mask, dtype=bool).reshape(n_a)
    )
    surv_avail_arr: np.ndarray | None = None
    if survivor_avail_ts_ns is not None:
        sa = _as_strict_int64_array(survivor_avail_ts_ns, "survivor_avail_ts_ns")
        if sa.shape not in ((t_len,), (t_len, n_a)):
            raise ValueError(
                f"survivor_avail_ts_ns shape {sa.shape} must be {(t_len,)} or {(t_len, n_a)}"
            )
        surv_avail_arr = sa
    cutoff_ns = SEAL_CUTOFF_TS_NS if data_mode == DataMode.MODE_A_PRE2024 else (1 << 62)

    def _exit_ts(idx: int) -> int:
        day_i = int(ep[idx])
        if calendar.execution_clock == ExecutionClock.NEXT_OPEN:
            return session_open_ts_ns(calendar.market_id, day_i)
        return session_close_ts_ns(calendar.market_id, day_i)

    # Precompute last traded index per asset
    has_any = tr.any(axis=0)
    rev_last = np.argmax(tr[::-1, :], axis=0)
    last_tr = np.where(has_any, (t_len - 1) - rev_last, -1)

    results: dict[str, PerAssetH1YMaturitySummary] = {}
    for phase in (calendar.train, calendar.val, calendar.cal, calendar.eval):
        n_cells = phase.n_decisions * n_a
        n_untr = 0
        n_surv = 0
        n_dl_ok = 0
        n_imm = 0
        n_unres = 0
        max_avail: int | None = None

        for t in range(phase.start_idx, phase.end_idx + 1):
            ent_idx = t + calendar.entry_lag_steps
            ex_idx = t + calendar.total_maturity_shift
            if ent_idx >= t_len:
                n_untr += n_a
                continue
            ent_tr = tr[ent_idx]
            n_untr += int((~ent_tr).sum())
            active_assets = np.flatnonzero(ent_tr)
            if active_assets.size == 0:
                continue

            if ex_idx < t_len:
                ex_ts = _exit_ts(ex_idx)
                ex_tr = tr[ex_idx, active_assets]
                # Survivors traded at BOTH entry and scheduled exit, checked against real clock
                surv_assets = active_assets[ex_tr]
                if surv_assets.size > 0:
                    if surv_avail_arr is not None:
                        sa_sub = (
                            np.full(surv_assets.size, int(surv_avail_arr[ex_idx]), dtype=np.int64)
                            if surv_avail_arr.ndim == 1
                            else surv_avail_arr[ex_idx, surv_assets]
                        )
                        valid_sa = (
                            (sa_sub != INT64_MIN_SENTINEL)
                            & (sa_sub >= EARLIEST_VALID_TS_NS)
                            & (sa_sub >= ex_ts)
                        )
                        mat_s = valid_sa & (sa_sub < cutoff_ns)
                        n_surv += int(mat_s.sum())
                        n_imm += int((~mat_s).sum())
                        if bool(mat_s.any()):
                            m_s = int(np.max(sa_sub[mat_s]))
                            max_avail = m_s if max_avail is None else max(max_avail, m_s)
                    else:
                        real_ex_avail = ex_ts + int(settlement_lag_ns)
                        if real_ex_avail < cutoff_ns:
                            n_surv += int(surv_assets.size)
                            max_avail = (
                                real_ex_avail
                                if max_avail is None
                                else max(max_avail, real_ex_avail)
                            )
                        else:
                            n_imm += int(surv_assets.size)
                # Non-traded at scheduled exit: either exited early (delisted) or interior halt
                non_surv = active_assets[~ex_tr]
            else:
                non_surv = active_assets

            if non_surv.size > 0:
                # Exited permanently before scheduled exit?
                lt_sub = last_tr[non_surv]
                exited_early = (lt_sub >= ent_idx) & (lt_sub < min(ex_idx, t_len))
                # Interior non-traded / beyond grid
                not_exited = non_surv[~exited_early]
                n_imm += int(not_exited.size)

                early_assets = non_surv[exited_early]
                if early_assets.size > 0:
                    da = dl_avail[early_assets]
                    di = dl_idx[early_assets]
                    lt_e = last_tr[early_assets]
                    # P1-20: Require delisting exit strictly within the scheduled horizon window
                    # (`ent_idx <= di <= ex_idx`, `di >= lt_e`, `di < t_len`), valid timestamp
                    # (supports negative pre-1970 timestamps, rejects `INT64_MIN_SENTINEL`,
                    # `< EARLIEST_VALID_TS_NS`, and `(di=-1, da=0)`!), AND `da >= delist_exit_ts`!
                    idx_ok = (di >= ent_idx) & (di < t_len) & (di >= lt_e) & (di <= ex_idx)
                    ts_valid_num = (da != INT64_MIN_SENTINEL) & (da >= EARLIEST_VALID_TS_NS)
                    ts_present = (
                        (dl_valid[early_assets] & ts_valid_num)
                        if dl_valid is not None
                        else ts_valid_num
                    )
                    has_ev = np.zeros(early_assets.size, dtype=bool)
                    cand_pos = np.flatnonzero(idx_ok & ts_present)
                    for pos in cand_pos.tolist():
                        delist_ev_ts = _exit_ts(int(di[pos]))
                        if int(da[pos]) >= delist_ev_ts:
                            has_ev[pos] = True
                    matured_dl = has_ev & (da < cutoff_ns)
                    immature_dl = has_ev & (da >= cutoff_ns)
                    unres_dl = ~has_ev
                    n_dl_ok += int(matured_dl.sum())
                    n_imm += int(immature_dl.sum())
                    n_unres += int(unres_dl.sum())
                    if bool(matured_dl.any()):
                        m_dl = int(np.max(da[matured_dl]))
                        max_avail = m_dl if max_avail is None else max(max_avail, m_dl)

        results[phase.name] = PerAssetH1YMaturitySummary(
            phase_name=phase.name,
            n_decision_asset_cells=n_cells,
            n_untradeable_entry=n_untr,
            n_eligible_survivor_matured=n_surv,
            n_dlret_resolved_matured=n_dl_ok,
            n_immature=n_imm,
            n_delisted_unresolved=n_unres,
            max_realized_label_avail_ts_ns=max_avail,
        )
    return results


def build_shifted_h1y_pre2024_calendar(
    session_epochs: Sequence[int] | np.ndarray,
    market_id: MarketId,
    *,
    n_val: int = 120,
    n_cal: int = 120,
    n_eval: int = 252,
    embargo_sessions: int = 5,
    execution_clock: ExecutionClock = ExecutionClock.NEXT_OPEN,
) -> ShiftedH1YCalendar:
    """Build shifted pre-2024 `H_1Y` matured `120 / 120 / 252` calendar (§16.2 L1038-1044).

    Guarantees:
      - All session epochs strictly `< PRE_2024_EPOCH_DAY` (19723, i.e., `< 2024-01-01`).
      - Exact `H_1Y` span: `252` trading sessions for `US_EQ` / `CN_A`; `365` calendar days
        for `CRYPTO_24X7`, plus `+1` session entry lag for `NEXT_OPEN` (`shift = 253` / `366`).
      - Exact `embargo_sessions` (default `5`) full sessions between the last exit of every
        phase and the first decision of the next phase (`0` label overlap across phases!).
      - Every `label_avail_ts_ns` strictly `< SEAL_CUTOFF_TS_NS` (`2024-01-01T00:00:00Z`).
      - For `CRYPTO_24X7` `NEXT_OPEN`, exit at `2023-12-31 00:00Z` is `< 2024-01-01T00:00Z`.
    """
    if not isinstance(execution_clock, ExecutionClock):
        raise TypeError(
            f"execution_clock must be ExecutionClock enum, got "
            f"{type(execution_clock).__name__} ({execution_clock!r}) (10A-P1-3)"
        )
    # 11A-P1-3: Require strict MarketId enum and strict non-bool positive phase sizes / embargo!
    if not isinstance(market_id, MarketId):
        raise TypeError(
            f"market_id must be MarketId enum, got "
            f"{type(market_id).__name__} ({market_id!r}) (11A-P1-3)"
        )
    for pname, pval, pmin in (
        ("n_val", n_val, 1),
        ("n_cal", n_cal, 1),
        ("n_eval", n_eval, 1),
        ("embargo_sessions", embargo_sessions, 0),
    ):
        if isinstance(pval, bool) or not isinstance(pval, int):
            raise TypeError(
                f"{pname} must be non-bool int, got {type(pval).__name__} ({pval!r}) (11A-P1-3)"
            )
        if pval < pmin:
            raise ValueError(f"{pname} must be >= {pmin}, got {pval} (11A-P1-3)")
    ep = _as_strict_int64_array(session_epochs, "session_epochs").reshape(-1)
    if ep.size == 0:
        raise ValueError("session_epochs must be non-empty")
    if ep.size > 1 and bool(np.any(ep[1:] <= ep[:-1])):
        raise ValueError("session_epochs must be strictly increasing")
    if int(ep[-1]) >= PRE_2024_EPOCH_DAY:
        raise SealViolationError(
            f"session_epochs contains day_int={int(ep[-1])} >= "
            f"PRE_2024_EPOCH_DAY ({PRE_2024_EPOCH_DAY})"
        )

    mkt = market_id
    # 7A-P1-1: 24/7 crypto annual calendar uses exact +365 civil-day horizon; reject non-contiguous
    # civil-day grids where a missing day would silently turn +365 array rows into 366+ civil days!
    if mkt == MarketId.CRYPTO_24X7 and ep.size > 1 and bool(np.any(ep[1:] != ep[:-1] + 1)):
        raise ValueError(
            "CRYPTO_24X7 session_epochs must be contiguous daily civil days (diff == 1) "
            "for exact 365-civil-day H_1Y shift (7A-P1-1)"
        )
    h_steps = 365 if mkt == MarketId.CRYPTO_24X7 else 252
    entry_lag = 1 if execution_clock == ExecutionClock.NEXT_OPEN else 0
    shift = h_steps + entry_lag

    # In Mode A, ensure `last_exit_idx` has exit/avail strictly < 2024-01-01Z.
    # For NEXT_OPEN, exit happens at session_open_ts_ns(market, ep[exit_idx]), which for
    # CRYPTO 2023-12-31 is 2023-12-31T00:00:00Z < 2024-01-01T00:00:00Z.
    # For CLOSE_TO_CLOSE_LEGACY on CRYPTO 2023-12-31, session_close_ts_ns is
    # 2024-01-01T00:00:00Z (>= SEAL_CUTOFF_TS_NS), so max_exit_idx backs off to 2023-12-30
    # whose close is 2023-12-31T00:00:00Z < SEAL_CUTOFF_TS_NS (8A-P2-1).
    def _exit_ts_ns(exit_idx: int) -> int:
        day_i = int(ep[exit_idx])
        if execution_clock == ExecutionClock.NEXT_OPEN:
            return session_open_ts_ns(mkt, day_i)
        return session_close_ts_ns(mkt, day_i)

    t_len = int(ep.size)
    max_exit_idx = t_len - 1
    while max_exit_idx >= 0 and _exit_ts_ns(max_exit_idx) >= SEAL_CUTOFF_TS_NS:
        max_exit_idx -= 1

    ev_end = max_exit_idx - shift
    ev_start = ev_end - int(n_eval) + 1
    cal_end = ev_start - int(embargo_sessions) - 1 - shift
    cal_start = cal_end - int(n_cal) + 1
    val_end = cal_start - int(embargo_sessions) - 1 - shift
    val_start = val_end - int(n_val) + 1
    tr_end = val_start - int(embargo_sessions) - 1 - shift

    if tr_end < 0:
        raise ValueError(
            f"insufficient pre-2024 sessions ({t_len}) for shifted H_1Y {n_val}/{n_cal}/{n_eval} "
            f"calendar with shift={shift}, embargo={embargo_sessions} (tr_end={tr_end})"
        )

    def _iso(idx: int) -> str:
        return (_EPOCH_ORIGIN + dt.timedelta(days=int(ep[idx]))).isoformat()

    def _mk_phase(name: str, s_i: int, e_i: int) -> PhaseWindow:
        first_ex = s_i + shift
        last_ex = e_i + shift
        return PhaseWindow(
            name=name,
            start_idx=s_i,
            end_idx=e_i,
            n_decisions=e_i - s_i + 1,
            start_date_iso=_iso(s_i),
            end_date_iso=_iso(e_i),
            first_exit_idx=first_ex,
            last_exit_idx=last_ex,
            last_exit_date_iso=_iso(last_ex),
            max_label_avail_ts_ns=_exit_ts_ns(last_ex),
        )

    p_train = _mk_phase("train", 0, tr_end)
    p_val = _mk_phase("val", val_start, val_end)
    p_cal = _mk_phase("cal", cal_start, cal_end)
    p_eval = _mk_phase("eval", ev_start, ev_end)

    cal = ShiftedH1YCalendar(
        market_id=mkt,
        execution_clock=execution_clock,
        horizon_steps=h_steps,
        entry_lag_steps=entry_lag,
        total_maturity_shift=shift,
        embargo_sessions=int(embargo_sessions),
        train=p_train,
        val=p_val,
        cal=p_cal,
        eval=p_eval,
        last_theoretical_exit_date_iso=p_eval.last_exit_date_iso,
        max_label_avail_ts_ns=p_eval.max_label_avail_ts_ns,
        session_epochs_sha256=hashlib.sha256(
            np.ascontiguousarray(ep, dtype=np.int64).tobytes()
        ).hexdigest(),
    )
    cal.verify_zero_overlap_and_seal()
    return cal
