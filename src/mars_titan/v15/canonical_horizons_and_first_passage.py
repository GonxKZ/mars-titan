"""Canonical Horizon Registry (O20 != O2O) & Joint Direction/Magnitude/First-Passage Time.

Implements the §02-§03 scientific pillar for MARS-TITAN V15:
  1. `CANONICAL_HORIZON_REGISTRY` (closes `P0-4` and §02 `O20 != O2O` permanently):
     - Single canonical registry for all 18 authentic project horizons:
       `1m, 5m, 15m, 30m, 1h, 4h, 1d, O2O, 2d, 5d, 7d, 10d, O20, 21d, 42d, 63d, 126d, 1y`.
     - Explicit immutable metadata (`units`, `span`, `crypto_span`, `calendar`,
       `origin_clock`, `execution_clock`, `maturity_rule`, `label_availability_rule`,
       `return_convention`, `min_era_year_{us,cn,crypto}`, `wire_horizon_id`).
     - Fail-closed aliasing strictly rejecting `O20 <-> O2O` conflation (`H_O20`
       banned, `O20` forbidden on wire 12-slot `HorizonId.H_O2O`, alias tables
       validated fail-closed) and minute-vs-month string ambiguity (`H_1M`, `1M`,
       `H_3M`, `3M`).
     - Cryptographic SHA-256 horizon-grid hashing (`horizon_grid_schema_sha256`,
       `assert_horizon_grids_match`) eliminating silent label/loss/config drift.
  2. `FirstPassageDistribution` & `FirstPassageHazardHead` (§03):
     - Discrete-time competing-risks hazard factorization over steps `j = 1..J`:
       `(u_j, d_j, s_j) = softmax(z_j)`, `u_j + d_j + s_j == 1`,
       `S_0 = 1`, `S_j = S_{j-1} * s_j`, `P(up_j) = S_{j-1} * u_j`,
       `P(down_j) = S_{j-1} * d_j`, terminal survival `S_J`.
     - Strict IEEE-754 FP32 I/O + FP64 internal math (zero BF16/FP16/FP8),
       `torch.autocast(..., enabled=False)` around linear projections,
       `CUDAGraph`-safe zero host syncs, and double-`where` `0*NaN` backward safety.
     - Explicit barrier-touch vs terminal-exceedance labeling with exact OHLC
       double-touch `AMBIGUOUS_BOTH_TOUCHED` handling:
       * Censored marginal negative log-likelihood `-log(P(up_j) + P(down_j))`
         (NEVER picking the favorable intra-bar order!).
       * Exact sharp partial-identification `[lower, upper]` advantage, Brier,
         and log-loss bounds across all resolutions of `AMBIGUOUS_BOTH_TOUCHED` bars.
     - Exact multi-class Brier score and strict proper-scoring decomposition
       `E[Brier(q, Y)] - E[Brier(p, Y)] == sum_k (q_k - p_k)^2`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mars_titan.v15.contracts.types import (
    SEAL_CUTOFF_TS_NS,
    DataMode,
    HorizonId,
    SealViolationError,
)

__all__ = [
    "AMBIGUOUS_MINUTE_MONTH_STRINGS",
    "CANONICAL_HORIZON_CODES",
    "CANONICAL_HORIZON_REGISTRY",
    "FORBIDDEN_O20_O2O_CONFLATION_TOKENS",
    "HORIZON_GRID_10_TRADINGVIEW",
    "HORIZON_GRID_12_CANONICAL",
    "HORIZON_GRID_DAILY_6_LEGACY_CONFIG",
    "HORIZON_GRID_DAILY_6_LEGACY_TRAINER",
    "HORIZON_GRID_DAILY_6_O2O_CANONICAL",
    "CanonicalHorizonSpec",
    "FirstPassageDistribution",
    "FirstPassageHazardHead",
    "FirstPassageOutcome",
    "HorizonAmbiguityError",
    "HorizonConflationError",
    "HorizonGridMismatchError",
    "HorizonRegistryError",
    "OHLCFirstPassageLabels",
    "PartialIdBounds",
    "TerminalExceedanceOutcome",
    "assert_horizon_grids_match",
    "assert_not_o20_o2o_conflated",
    "check_mode_a_horizon_maturity",
    "empirical_murphy_brier_decomposition",
    "expected_multiclass_brier",
    "first_passage_censored_nll",
    "horizon_grid_schema_sha256",
    "label_ohlc_first_passage",
    "label_terminal_exceedance",
    "multiclass_brier_decomposition",
    "multiclass_brier_score",
    "partial_id_advantage_bounds",
    "partial_id_brier_bounds",
    "partial_id_coupled_brier_advantage_bounds",
    "resolve_canonical_horizon",
    "validate_alias_mapping",
]

# ---------------------------------------------------------------------------
# Exceptions (Fail-Closed Registry & Contract Errors)
# ---------------------------------------------------------------------------


class HorizonRegistryError(ValueError):
    """Base fail-closed exception for canonical horizon registry errors."""


class HorizonConflationError(HorizonRegistryError):
    """Raised on forbidden horizon conflation, especially O20 <-> O2O or 1m <-> 1mo."""


class HorizonAmbiguityError(HorizonRegistryError):
    """Raised on ambiguous bare strings such as 'H_1M', '1M', 'H_3M', or '3M'."""


class HorizonGridMismatchError(HorizonRegistryError):
    """Raised when two horizon grids (e.g. label vs loss vs config) diverge."""


# ---------------------------------------------------------------------------
# §02 — Canonical Horizon Registry (P0-4 + O20 != O2O Permanent Closure)
# ---------------------------------------------------------------------------

# Tokens that silently conflate 20-session O20 with 1-session wire code H_O2O.
FORBIDDEN_O20_O2O_CONFLATION_TOKENS: frozenset[str] = frozenset({"H_O20", "h_o20"})

# Bare case/vocabulary-ambiguous strings (1-minute vs 1-month; 3-minute vs 3-month).
AMBIGUOUS_MINUTE_MONTH_STRINGS: frozenset[str] = frozenset(
    {"H_1M", "h_1m", "1M", "H_3M", "h_3m", "3M"}
)


@dataclass(frozen=True, slots=True)
class CanonicalHorizonSpec:
    """Immutable canonical contract for a single MARS-TITAN prediction horizon."""

    code: str
    units: Literal["minutes", "sessions", "civil_days"]
    span: int
    crypto_span: int
    calendar: str
    origin_clock: str
    execution_clock: str
    maturity_rule: str
    label_availability_rule: str
    return_convention: str
    is_intraday: bool
    forbids_c2c_legacy: bool
    is_telescoping_c2c: bool
    min_era_year_us: int
    min_era_year_cn: int
    min_era_year_crypto: int
    wire_horizon_id: HorizonId | None
    slot_12: int | None
    aliases: tuple[str, ...]
    forbidden_aliases: tuple[str, ...]
    notes: str = ""

    def schema_dict(self) -> dict[str, Any]:
        """Return deterministic JSON-serializable metadata dictionary."""
        return {
            "code": self.code,
            "units": self.units,
            "span": self.span,
            "crypto_span": self.crypto_span,
            "calendar": self.calendar,
            "origin_clock": self.origin_clock,
            "execution_clock": self.execution_clock,
            "maturity_rule": self.maturity_rule,
            "label_availability_rule": self.label_availability_rule,
            "return_convention": self.return_convention,
            "is_intraday": self.is_intraday,
            "forbids_c2c_legacy": self.forbids_c2c_legacy,
            "is_telescoping_c2c": self.is_telescoping_c2c,
            "min_era_year_us": self.min_era_year_us,
            "min_era_year_cn": self.min_era_year_cn,
            "min_era_year_crypto": self.min_era_year_crypto,
            "wire_horizon_id": None if self.wire_horizon_id is None else int(self.wire_horizon_id),
            "slot_12": self.slot_12,
            "aliases": list(self.aliases),
            "forbidden_aliases": list(self.forbidden_aliases),
        }

    def schema_sha256(self) -> str:
        """Return SHA-256 digest of this canonical horizon specification."""
        payload = json.dumps(self.schema_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(payload).hexdigest()


_CANONICAL_HORIZON_SPECS: tuple[CanonicalHorizonSpec, ...] = (
    CanonicalHorizonSpec(
        code="1m",
        units="minutes",
        span=1,
        crypto_span=1,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_BAR_ASK_BID",
        maturity_rule="entry_ts_ns + 1 active minute within same RTH session (24x7 UTC crypto)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_1MIN,
        slot_12=0,
        aliases=("1m", "H_1MIN", "h_1min", "1min"),
        forbidden_aliases=("H_1M", "h_1m", "1M", "1mo", "H_1MTH", "21d"),
        notes="1-minute intraday active bar; never conflated with 1-month (21d/H_1MTH).",
    ),
    CanonicalHorizonSpec(
        code="5m",
        units="minutes",
        span=5,
        crypto_span=5,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_BAR_ASK_BID",
        maturity_rule="entry_ts_ns + 5 active minutes within same RTH session (24x7 UTC crypto)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_5M,
        slot_12=1,
        aliases=("5m", "H_5M", "h_5m", "5min"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="15m",
        units="minutes",
        span=15,
        crypto_span=15,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_15M_VWAP",
        maturity_rule="entry_ts_ns + 15 active minutes within same RTH session (24x7 UTC crypto)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_15M,
        slot_12=2,
        aliases=("15m", "H_15M", "h_15m", "15min"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="30m",
        units="minutes",
        span=30,
        crypto_span=30,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_BAR_ASK_BID",
        maturity_rule="entry_ts_ns + 30 active minutes within same RTH session (24x7 UTC crypto)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_30M,
        slot_12=3,
        aliases=("30m", "H_30M", "h_30m", "30min"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="1h",
        units="minutes",
        span=60,
        crypto_span=60,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_BAR_ASK_BID",
        maturity_rule="entry_ts_ns + 60 active minutes within same RTH session (respects CN lunch)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_1H,
        slot_12=4,
        aliases=("1h", "H_1H", "h_1h", "60m"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="4h",
        units="minutes",
        span=240,
        crypto_span=240,
        calendar="exchange_rth_active_minutes",
        origin_clock="intraday_bar_close_t",
        execution_clock="NEXT_BAR_ASK_BID",
        maturity_rule="entry_ts_ns + 240 active minutes within same RTH session (24x7 UTC crypto)",
        label_availability_rule="exit_bar_close_ts_ns (strictly < SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="intraday_active_bar_return",
        is_intraday=True,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=2006,
        min_era_year_crypto=2017,
        wire_horizon_id=HorizonId.H_4H,
        slot_12=5,
        aliases=("4h", "H_4H", "h_4h", "240m"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="1d",
        units="sessions",
        span=1,
        crypto_span=1,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="CLOSE_TO_CLOSE_LEGACY",
        maturity_rule=(
            "close_tr[t + 1] / close_tr[t] - 1 "
            "(1 trading session; Crypto 2023-12-31 backed off to 2023-12-30)"
        ),
        label_availability_rule="session_close_ts_ns[t + 1] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="close_to_close_1_session",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_1D,
        slot_12=6,
        aliases=("1d", "H_1D", "h_1d"),
        forbidden_aliases=("O2O", "H_O2O", "O20"),
    ),
    CanonicalHorizonSpec(
        code="O2O",
        units="sessions",
        span=1,
        crypto_span=1,
        calendar="exchange_sessions_open_to_open",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule="open_tr[t + 2] / open_tr[t + 1] - 1 (1-session executable Open-to-Open)",
        label_availability_rule=(
            "open_settle_ts_ns[t + 2]; earliest EOD daily consumer is "
            "close_ts_ns[t + 2] (< SEAL_CUTOFF_TS_NS in Mode A)"
        ),
        return_convention="open_to_open_1_session",
        is_intraday=False,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_O2O,
        slot_12=7,
        aliases=("O2O", "o2o", "H_O2O", "h_o2o", "open_to_open_1d"),
        forbidden_aliases=("O20", "o20", "H_O20", "h_o20"),
        notes=(
            "Canonical 1-session executable Open-to-Open "
            "(letter O, NEVER digit 0; strictly != O20)."
        ),
    ),
    CanonicalHorizonSpec(
        code="2d",
        units="sessions",
        span=2,
        crypto_span=2,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "open_tr[t + 3] / open_tr[t + 1] - 1 "
            "(or close_tr[t + 2] / close_tr[t] - 1 under legacy C2C)"
        ),
        label_availability_rule="exit_settle_ts_ns[t + 2..3] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("2d", "H_2D", "h_2d"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="5d",
        units="sessions",
        span=5,
        crypto_span=5,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "open_tr[t + 6] / open_tr[t + 1] - 1 "
            "(5 trading sessions; distinct from 7d civil-day roll)"
        ),
        label_availability_rule="exit_settle_ts_ns[t + 5..6] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("5d", "H_5D", "h_5d"),
        forbidden_aliases=("7d", "H_7D", "H_1W"),
    ),
    CanonicalHorizonSpec(
        code="7d",
        units="civil_days",
        span=7,
        crypto_span=7,
        calendar="civil_days_roll_next_session",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "first open trading session >= entry_epoch_day + 7 civil calendar days "
            "(searchsorted side='left')"
        ),
        label_availability_rule="exit_session_settle_ts_ns (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="civil_week_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_7D,
        slot_12=8,
        aliases=("7d", "H_7D", "h_7d", "H_1W", "h_1w", "1w"),
        forbidden_aliases=("5d", "H_5D"),
    ),
    CanonicalHorizonSpec(
        code="10d",
        units="sessions",
        span=10,
        crypto_span=10,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "open_tr[t + 11] / open_tr[t + 1] - 1 (10 trading sessions / ~2 trading weeks)"
        ),
        label_availability_rule="exit_settle_ts_ns[t + 10..11] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("10d", "H_10D", "h_10d"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="O20",
        units="sessions",
        span=20,
        crypto_span=20,
        calendar="exchange_sessions_open_to_open",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "open_tr[t + 21] / open_tr[t + 1] - 1 "
            "(20-session Open-to-Open; strictly != 1-session O2O and != 21d)"
        ),
        label_availability_rule=(
            "open_settle_ts_ns[t + 21]; earliest EOD daily consumer is "
            "close_ts_ns[t + 21] (< SEAL_CUTOFF_TS_NS in Mode A)"
        ),
        return_convention="open_to_open_20_sessions",
        is_intraday=False,
        forbids_c2c_legacy=True,
        is_telescoping_c2c=False,
        min_era_year_us=1992,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("O20", "o20", "open_to_open_20d", "20d_o2o"),
        forbidden_aliases=("O2O", "o2o", "H_O2O", "h_o2o", "H_O20", "h_o20"),
        notes=(
            "20-session executable Open-to-Open; NEVER aliased to 1-session O2O/H_O2O; "
            "wire typo 'H_O20' is forbidden fail-closed."
        ),
    ),
    CanonicalHorizonSpec(
        code="21d",
        units="sessions",
        span=21,
        crypto_span=30,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule="21 equity trading sessions / 30 crypto UTC days (canonical 1-month H_1MTH)",
        label_availability_rule="exit_settle_ts_ns[t + 21..22] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_1MTH,
        slot_12=9,
        aliases=("21d", "H_21D", "h_21d", "H_1MTH", "h_1mth", "1mo", "1mth"),
        forbidden_aliases=("1m", "H_1M", "h_1m", "1M", "H_1MIN", "O20"),
    ),
    CanonicalHorizonSpec(
        code="42d",
        units="sessions",
        span=42,
        crypto_span=60,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule="42 equity trading sessions / 60 crypto UTC days (~2 trading months)",
        label_availability_rule="exit_settle_ts_ns[t + 42..43] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("42d", "H_42D", "h_42d", "2mo"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="63d",
        units="sessions",
        span=63,
        crypto_span=90,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "63 equity trading sessions / 90 crypto UTC days (canonical 1-quarter H_3MTH)"
        ),
        label_availability_rule="exit_settle_ts_ns[t + 63..64] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_3MTH,
        slot_12=10,
        aliases=("63d", "H_63D", "h_63d", "H_3MTH", "h_3mth", "3mo", "3mth"),
        forbidden_aliases=("3m", "H_3M", "h_3m", "3M"),
    ),
    CanonicalHorizonSpec(
        code="126d",
        units="sessions",
        span=126,
        crypto_span=180,
        calendar="exchange_sessions_or_crypto_utc_days",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule="126 equity trading sessions / 180 crypto UTC days (~6 trading months)",
        label_availability_rule="exit_settle_ts_ns[t + 126..127] (< SEAL_CUTOFF_TS_NS in Mode A)",
        return_convention="multi_session_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=None,
        slot_12=None,
        aliases=("126d", "H_126D", "h_126d", "6mo"),
        forbidden_aliases=(),
    ),
    CanonicalHorizonSpec(
        code="1y",
        units="sessions",
        span=252,
        crypto_span=365,
        calendar="shifted_pre2024_annual_calendar",
        origin_clock="session_close_t",
        execution_clock="NEXT_OPEN",
        maturity_rule=(
            "252 equity trading sessions / 365 crypto UTC days "
            "(shifted pre-2024 120/120/252 val/cal/eval + 5-sess embargo)"
        ),
        label_availability_rule=(
            "exit_settle_ts_ns[t + 252..253] (< SEAL_CUTOFF_TS_NS in Mode A; 2023 origins immature)"
        ),
        return_convention="annual_return",
        is_intraday=False,
        forbids_c2c_legacy=False,
        is_telescoping_c2c=True,
        min_era_year_us=1926,
        min_era_year_cn=1992,
        min_era_year_crypto=2014,
        wire_horizon_id=HorizonId.H_1Y,
        slot_12=11,
        aliases=("1y", "H_1Y", "h_1y", "252d"),
        forbidden_aliases=(),
    ),
)

CANONICAL_HORIZON_CODES: tuple[str, ...] = tuple(spec.code for spec in _CANONICAL_HORIZON_SPECS)
CANONICAL_HORIZON_REGISTRY: Mapping[str, CanonicalHorizonSpec] = MappingProxyType(
    {spec.code: spec for spec in _CANONICAL_HORIZON_SPECS}
)

# Named canonical horizon grids (closing P0-4 grid drift across config/trainer/campaign)
HORIZON_GRID_12_CANONICAL: tuple[str, ...] = (
    "1m",
    "5m",
    "15m",
    "30m",
    "1h",
    "4h",
    "1d",
    "O2O",
    "7d",
    "21d",
    "63d",
    "1y",
)
HORIZON_GRID_10_TRADINGVIEW: tuple[str, ...] = (
    "5m",
    "15m",
    "1h",
    "4h",
    "1d",
    "O2O",
    "7d",
    "21d",
    "63d",
    "1y",
)
HORIZON_GRID_DAILY_6_O2O_CANONICAL: tuple[str, ...] = ("O2O", "5d", "10d", "21d", "63d", "126d")
HORIZON_GRID_DAILY_6_LEGACY_CONFIG: tuple[str, ...] = ("1d", "2d", "5d", "10d", "21d", "63d")
HORIZON_GRID_DAILY_6_LEGACY_TRAINER: tuple[str, ...] = ("1d", "5d", "10d", "21d", "42d", "63d")


def _build_unambiguous_alias_index() -> Mapping[str, CanonicalHorizonSpec]:
    index: dict[str, CanonicalHorizonSpec] = {}
    for spec in _CANONICAL_HORIZON_SPECS:
        for alias in spec.aliases:
            if alias in FORBIDDEN_O20_O2O_CONFLATION_TOKENS:
                raise RuntimeError(f"forbidden conflation token {alias!r} in {spec.code}")
            if alias in AMBIGUOUS_MINUTE_MONTH_STRINGS:
                raise RuntimeError(f"ambiguous minute/month alias {alias!r} in {spec.code}")
            if alias in index and index[alias].code != spec.code:
                raise RuntimeError(
                    f"duplicate alias {alias!r} maps to both {index[alias].code} and {spec.code}"
                )
            index[alias] = spec
    return MappingProxyType(index)


_ALIAS_TO_SPEC: Mapping[str, CanonicalHorizonSpec] = _build_unambiguous_alias_index()
_WIRE_ID_TO_SPEC: Mapping[HorizonId, CanonicalHorizonSpec] = MappingProxyType(
    {
        spec.wire_horizon_id: spec
        for spec in _CANONICAL_HORIZON_SPECS
        if spec.wire_horizon_id is not None
    }
)


def assert_not_o20_o2o_conflated(
    left: str | CanonicalHorizonSpec, right: str | CanonicalHorizonSpec
) -> None:
    """Fail closed if two horizon references attempt to equate `O20` and `O2O`."""
    l_code = (left.code if isinstance(left, CanonicalHorizonSpec) else left.strip()).upper()
    r_code = (right.code if isinstance(right, CanonicalHorizonSpec) else right.strip()).upper()
    o20_set = {"O20", "H_O20", "OPEN_TO_OPEN_20D", "20D_O2O"}
    o2o_set = {"O2O", "H_O2O", "OPEN_TO_OPEN_1D"}
    if (l_code in o20_set and r_code in o2o_set) or (l_code in o2o_set and r_code in o20_set):
        raise HorizonConflationError(
            f"FORBIDDEN O20 <-> O2O CONFLATION ({left!r} vs {right!r}): "
            "O20 (20-session open-to-open) != O2O (1-session open-to-open H_O2O)"
        )


def resolve_canonical_horizon(
    horizon: str | HorizonId | CanonicalHorizonSpec,
    *,
    require_wire_12_slot: bool = False,
) -> CanonicalHorizonSpec:
    """Resolve a horizon code, alias, or `HorizonId` to `CanonicalHorizonSpec` (fail-closed).

    Rejects:
      - `H_O20` / `h_o20` (wire-code typo conflating `O20` with `H_O2O`) with
        `HorizonConflationError`.
      - `O20` when `require_wire_12_slot=True` (since `O20` is NOT wire `HorizonId.H_O2O`)
        with `HorizonConflationError`.
      - Bare ambiguous `H_1M`, `1M`, `H_3M`, `3M` with `HorizonAmbiguityError`.
      - Unknown codes with `HorizonRegistryError`.
    """
    if isinstance(horizon, CanonicalHorizonSpec):
        spec = CANONICAL_HORIZON_REGISTRY.get(horizon.code)
        if spec is None or spec != horizon:
            raise HorizonRegistryError(f"unregistered CanonicalHorizonSpec: {horizon.code!r}")
        if require_wire_12_slot and spec.wire_horizon_id is None:
            raise HorizonConflationError(
                f"horizon {spec.code!r} has no 12-slot wire HorizonId "
                "(refusing silent conflation with another wire horizon)"
            )
        return spec

    if isinstance(horizon, HorizonId):
        if horizon not in _WIRE_ID_TO_SPEC:
            raise HorizonRegistryError(f"unmapped HorizonId: {horizon!r}")
        return _WIRE_ID_TO_SPEC[horizon]

    if not isinstance(horizon, str):
        raise TypeError(f"unsupported horizon type: {type(horizon).__name__}")

    raw = horizon.strip()
    if not raw:
        raise HorizonRegistryError("empty horizon identifier")

    if raw in FORBIDDEN_O20_O2O_CONFLATION_TOKENS:
        raise HorizonConflationError(
            f"FORBIDDEN HORIZON CODE {horizon!r}: 'H_O20' conflates wire code 'H_O2O' "
            "(1-session open-to-open) with 'O20' (20-session open-to-open); "
            "specify 'O2O'/'H_O2O' or 'O20' explicitly"
        )

    if raw in AMBIGUOUS_MINUTE_MONTH_STRINGS:
        raise HorizonAmbiguityError(
            f"ambiguous horizon code {horizon!r}: specify unambiguous '1m'/'H_1MIN' "
            "(1-minute) vs '21d'/'H_1MTH'/'1mo' (1-month) or '63d'/'H_3MTH'/'3mo' (3-month)"
        )

    # Exact case-sensitive lookup first (preserves '1m' vs '1M' distinction!)
    spec = _ALIAS_TO_SPEC.get(raw)
    if spec is None:
        # Safe case-insensitive fallback ONLY when token is not case-ambiguous
        raw_upper = raw.upper()
        if raw_upper in {"H_O20"}:
            raise HorizonConflationError(f"FORBIDDEN HORIZON CODE {horizon!r}")
        if raw_upper in {"H_1M", "1M", "H_3M", "3M"}:
            raise HorizonAmbiguityError(f"ambiguous horizon code {horizon!r}")
        spec = _ALIAS_TO_SPEC.get(raw.lower()) or _ALIAS_TO_SPEC.get(raw_upper)

    if spec is None:
        raise HorizonRegistryError(f"unknown canonical horizon identifier: {horizon!r}")

    if require_wire_12_slot and spec.wire_horizon_id is None:
        raise HorizonConflationError(
            f"horizon {horizon!r} resolves to non-wire canonical horizon {spec.code!r} "
            f"(span={spec.span} {spec.units}), which is strictly NOT a 12-slot wire HorizonId"
        )
    return spec


def validate_alias_mapping(alias_map: Mapping[str, str]) -> dict[str, CanonicalHorizonSpec]:
    """Validate an alias table fail-closed against O20 <-> O2O and cross-horizon conflation."""
    forbidden_upper = {t.upper() for t in FORBIDDEN_O20_O2O_CONFLATION_TOKENS}
    resolved: dict[str, CanonicalHorizonSpec] = {}
    for alias, target in alias_map.items():
        if not isinstance(alias, str) or not isinstance(target, str):
            raise TypeError("alias_map keys and values must be strings")
        alias_clean = alias.strip()
        if not alias_clean:
            raise HorizonRegistryError("empty alias key in alias_map")
        assert_not_o20_o2o_conflated(alias_clean, target)
        target_spec = resolve_canonical_horizon(target)
        alias_upper = alias_clean.upper()
        target_forbidden_upper = {f.upper() for f in target_spec.forbidden_aliases}
        is_exact_own_alias = alias_clean in target_spec.aliases
        if not is_exact_own_alias and (
            alias_clean in target_spec.forbidden_aliases or alias_upper in target_forbidden_upper
        ):
            raise HorizonConflationError(
                f"forbidden alias {alias!r} -> {target_spec.code!r} "
                f"(explicitly banned for {target_spec.code!r})"
            )
        if alias_clean in FORBIDDEN_O20_O2O_CONFLATION_TOKENS or alias_upper in forbidden_upper:
            raise HorizonConflationError(f"forbidden conflation alias key {alias!r}")
        if alias_clean in AMBIGUOUS_MINUTE_MONTH_STRINGS or alias_upper in {"H_1M", "H_3M"}:
            raise HorizonAmbiguityError(f"ambiguous minute/month alias key {alias!r}")
        # Reject cross-aliasing if alias already resolves to another canonical horizon (any case)
        # or triggers a conflation/ambiguity error under resolve_canonical_horizon.
        try:
            existing_spec: CanonicalHorizonSpec | None = resolve_canonical_horizon(alias_clean)
        except (HorizonConflationError, HorizonAmbiguityError):
            raise
        except HorizonRegistryError:
            existing_spec = None
        if existing_spec is not None and existing_spec.code != target_spec.code:
            raise HorizonConflationError(
                f"alias {alias!r} resolves to canonical horizon "
                f"{existing_spec.code!r}, cannot remap to {target_spec.code!r}"
            )
        resolved[alias_clean] = target_spec
    return resolved


def horizon_grid_schema_sha256(
    horizons: Sequence[str | HorizonId | CanonicalHorizonSpec],
    *,
    require_wire_12_slot: bool = False,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over an ordered horizon grid (closes P0-4)."""
    if len(horizons) == 0:
        raise HorizonRegistryError("horizon grid must be non-empty")
    specs = [
        resolve_canonical_horizon(h, require_wire_12_slot=require_wire_12_slot) for h in horizons
    ]
    codes = [s.code for s in specs]
    if len(set(codes)) != len(codes):
        raise HorizonRegistryError(f"duplicate horizons in grid: {codes}")
    payload = json.dumps(
        {
            "schema_version": "v15.canonical_horizon_grid.1",
            "horizons": [s.schema_dict() for s in specs],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def assert_horizon_grids_match(
    left_name: str,
    left_grid: Sequence[str | HorizonId | CanonicalHorizonSpec],
    right_name: str,
    right_grid: Sequence[str | HorizonId | CanonicalHorizonSpec],
) -> str:
    """Fail closed with `HorizonGridMismatchError` if two horizon grids differ."""
    left_hash = horizon_grid_schema_sha256(left_grid)
    right_hash = horizon_grid_schema_sha256(right_grid)
    if left_hash != right_hash:
        left_codes = [resolve_canonical_horizon(h).code for h in left_grid]
        right_codes = [resolve_canonical_horizon(h).code for h in right_grid]
        raise HorizonGridMismatchError(
            f"horizon grid mismatch between {left_name}={left_codes} (sha256={left_hash[:12]}) "
            f"and {right_name}={right_codes} (sha256={right_hash[:12]})"
        )
    return left_hash


def _require_strict_int_ts(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be an integer nanosecond timestamp, got {type(value).__name__}: {value!r}"
        )
    return int(value)


def check_mode_a_horizon_maturity(
    horizon: str | HorizonId | CanonicalHorizonSpec,
    *,
    decision_ts_ns: int,
    exit_ts_ns: int,
    label_avail_ts_ns: int,
    data_mode: DataMode = DataMode.MODE_A_PRE2024,
) -> CanonicalHorizonSpec:
    """Verify causal timestamp ordering and strict Mode A (`< 2024-01-01T00:00:00Z`) seal."""
    if not isinstance(data_mode, DataMode):
        raise TypeError(
            f"data_mode must be a DataMode enum, got {type(data_mode).__name__}: {data_mode!r}"
        )
    dec_ns = _require_strict_int_ts(decision_ts_ns, "decision_ts_ns")
    ext_ns = _require_strict_int_ts(exit_ts_ns, "exit_ts_ns")
    avl_ns = _require_strict_int_ts(label_avail_ts_ns, "label_avail_ts_ns")
    spec = resolve_canonical_horizon(horizon)
    if ext_ns <= dec_ns:
        raise HorizonRegistryError(
            f"non-causal maturity for {spec.code}: exit_ts_ns={ext_ns} <= decision_ts_ns={dec_ns}"
        )
    if avl_ns < ext_ns:
        raise HorizonRegistryError(
            f"non-causal availability for {spec.code}: "
            f"label_avail_ts_ns={avl_ns} < exit_ts_ns={ext_ns}"
        )
    if data_mode == DataMode.MODE_A_PRE2024:
        max_ts = max(dec_ns, ext_ns, avl_ns)
        if max_ts >= SEAL_CUTOFF_TS_NS:
            raise SealViolationError(
                f"Mode A seal violation for horizon {spec.code}: max_ts={max_ts} >= "
                f"SEAL_CUTOFF_TS_NS={SEAL_CUTOFF_TS_NS}"
            )
    return spec


# ---------------------------------------------------------------------------
# §03 — Joint Direction / Magnitude / First-Passage Time (Strict FP32/FP64)
# ---------------------------------------------------------------------------

_ALLOWED_FLOAT_DTYPES = (torch.float32, torch.float64)


class FirstPassageOutcome(IntEnum):
    """Exact discrete competing-risks first-passage outcome codes."""

    SURVIVE = 0
    UP_HIT = 1
    DOWN_HIT = 2
    AMBIGUOUS_BOTH_TOUCHED = 3


class TerminalExceedanceOutcome(IntEnum):
    """Terminal-close exceedance outcome codes (distinct from barrier-touch first-passage!)."""

    INSIDE = 0
    TERMINAL_UP = 1
    TERMINAL_DOWN = 2


def _check_allowed_float_tensor(t: torch.Tensor, name: str) -> None:
    if t.dtype not in _ALLOWED_FLOAT_DTYPES:
        raise TypeError(
            f"{name} must be strict IEEE-754 float32 or float64 (zero BF16/FP16/FP8), got {t.dtype}"
        )


def _expand_valid_mask(
    valid_mask: torch.Tensor, target_ndim: int, ref_shape: torch.Size
) -> torch.Tensor:
    if valid_mask.dtype != torch.bool:
        raise TypeError(f"valid_mask must have dtype torch.bool, got {valid_mask.dtype}")
    if valid_mask.shape != ref_shape[: valid_mask.ndim]:
        raise ValueError(
            f"valid_mask shape {tuple(valid_mask.shape)} does not match prefix of "
            f"{tuple(ref_shape)}"
        )
    view_shape = valid_mask.shape + (1,) * (target_ndim - valid_mask.ndim)
    return valid_mask.view(view_shape)


@dataclass(frozen=True)
class FirstPassageDistribution:
    """Exact FP64 discrete-time competing-risks first-passage distribution.

    For step index `j = 0 .. J-1` (representing discrete barrier checks `1 .. J`):
      - `u[..., j] + d[..., j] + s[..., j] == 1`
      - `S_0 = 1`, `S_j = S_{j-1} * s_j`
      - `p_up[..., j]   = S_{j-1} * u_j`
      - `p_down[..., j] = S_{j-1} * d_j`
      - `p_hit[..., j]  = p_up[..., j] + p_down[..., j]`
      - `survive_terminal = S_J`
      - Exact mass conservation: `sum_j (p_up_j + p_down_j) + S_J == 1` (`< 1e-15` in FP64).
    """

    logits_64: torch.Tensor  # [..., J, 3] float64
    log_u: torch.Tensor  # [..., J] float64
    log_d: torch.Tensor  # [..., J] float64
    log_s: torch.Tensor  # [..., J] float64
    u: torch.Tensor  # [..., J] float64 conditional up hazard
    d: torch.Tensor  # [..., J] float64 conditional down hazard
    s: torch.Tensor  # [..., J] float64 conditional survival hazard
    log_survival_before: torch.Tensor  # [..., J] float64 log S_{j-1}
    log_survival_after: torch.Tensor  # [..., J] float64 log S_j
    survival_before: torch.Tensor  # [..., J] float64 S_{j-1}
    survival_after: torch.Tensor  # [..., J] float64 S_j
    log_p_up: torch.Tensor  # [..., J] float64 log P(up_j)
    log_p_down: torch.Tensor  # [..., J] float64 log P(down_j)
    log_p_hit: torch.Tensor  # [..., J] float64 log (P(up_j) + P(down_j))
    p_up: torch.Tensor  # [..., J] float64 P(up_j)
    p_down: torch.Tensor  # [..., J] float64 P(down_j)
    p_hit: torch.Tensor  # [..., J] float64 P(up_j) + P(down_j)
    survive_terminal: torch.Tensor  # [...] float64 S_J
    log_survive_terminal: torch.Tensor  # [...] float64 log S_J
    cum_p_up: torch.Tensor  # [..., J] float64 monotone cumulative P(up <= j)
    cum_p_down: torch.Tensor  # [..., J] float64 monotone cumulative P(down <= j)
    cum_p_hit: torch.Tensor  # [..., J] float64 monotone cumulative P(hit <= j)

    @property
    def num_steps(self) -> int:
        return int(self.u.shape[-1])

    @property
    def batch_shape(self) -> torch.Size:
        return self.survive_terminal.shape

    @property
    def probs_3way(self) -> torch.Tensor:
        """Terminal 3-class probabilities `[..., 3]` ordered `(SURVIVE, UP_FIRST, DOWN_FIRST)`."""
        return torch.stack(
            (self.survive_terminal, self.cum_p_up[..., -1], self.cum_p_down[..., -1]),
            dim=-1,
        )

    @property
    def probs_joint_2j1(self) -> torch.Tensor:
        """Full `(2J + 1)`-class joint direction-and-time simplex `[..., 2J + 1]`.

        Class layout:
          - `0`: `SURVIVE` (`S_J`)
          - `1 .. J`: `UP_HIT` at step `0 .. J-1` (`P(up_j)`)
          - `J + 1 .. 2J`: `DOWN_HIT` at step `0 .. J-1` (`P(down_j)`)
        """
        return torch.cat(
            (self.survive_terminal.unsqueeze(-1), self.p_up, self.p_down),
            dim=-1,
        )

    @property
    def expected_truncated_hit_time(self) -> torch.Tensor:
        """Exact truncated expected passage time `E[min(tau, J+1)] = 1 + sum_{j=1}^J S_j`."""
        return 1.0 + self.survival_after.sum(dim=-1)

    @property
    def total_mass(self) -> torch.Tensor:
        """Total probability mass `sum_j (P(up_j) + P(down_j)) + S_J` (exact 1.0 in FP64)."""
        return self.p_up.sum(dim=-1) + self.p_down.sum(dim=-1) + self.survive_terminal

    def expected_signed_barrier_move(
        self,
        barrier_up: float | torch.Tensor,
        barrier_down: float | torch.Tensor,
    ) -> torch.Tensor:
        """Expected signed barrier move `b_up * F_up(J) - b_down * F_down(J)` in FP64."""
        b_u = torch.as_tensor(barrier_up, dtype=torch.float64, device=self.p_up.device)
        b_d = torch.as_tensor(barrier_down, dtype=torch.float64, device=self.p_up.device)
        return b_u * self.cum_p_up[..., -1] - b_d * self.cum_p_down[..., -1]

    def to_fp32_outputs(self) -> dict[str, torch.Tensor]:
        """Return pure IEEE-754 FP32 public views for downstream FP32 modules."""
        return {
            "u": self.u.to(torch.float32),
            "d": self.d.to(torch.float32),
            "s": self.s.to(torch.float32),
            "p_up": self.p_up.to(torch.float32),
            "p_down": self.p_down.to(torch.float32),
            "p_hit": self.p_hit.to(torch.float32),
            "survive_terminal": self.survive_terminal.to(torch.float32),
            "cum_p_up": self.cum_p_up.to(torch.float32),
            "cum_p_down": self.cum_p_down.to(torch.float32),
            "cum_p_hit": self.cum_p_hit.to(torch.float32),
            "probs_3way": self.probs_3way.to(torch.float32),
            "probs_joint_2j1": self.probs_joint_2j1.to(torch.float32),
        }

    @classmethod
    def from_logits(
        cls,
        logits: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> FirstPassageDistribution:
        """Construct an exact FP64 `FirstPassageDistribution` from logits `[..., J, 3]`.

        `CUDAGraph`-safe (zero host syncs) and `0*NaN`-immune when `valid_mask` is provided
        (double-`where` sanitizes masked non-finite logits BEFORE `log_softmax` / `exp`).
        """
        _check_allowed_float_tensor(logits, "logits")
        if logits.ndim < 2 or logits.shape[-1] != 3 or logits.shape[-2] < 1:
            raise ValueError(f"logits must have shape [..., J>=1, 3], got {tuple(logits.shape)}")

        logits_64 = logits.to(torch.float64)
        if valid_mask is not None:
            mask_exp = _expand_valid_mask(valid_mask, logits_64.ndim, logits_64.shape)
            logits_64 = torch.where(mask_exp, logits_64, torch.zeros_like(logits_64))

        log_haz = F.log_softmax(logits_64, dim=-1)
        haz = torch.exp(log_haz)
        log_u, log_d, log_s = log_haz.unbind(dim=-1)
        u, d, s = haz.unbind(dim=-1)

        log_surv_after = torch.cumsum(log_s, dim=-1)
        zeros = torch.zeros_like(log_s[..., :1])
        log_surv_before = torch.cat((zeros, log_surv_after[..., :-1]), dim=-1)

        surv_before = torch.exp(log_surv_before)
        surv_after = torch.exp(log_surv_after)

        log_p_up = log_surv_before + log_u
        log_p_down = log_surv_before + log_d
        log_p_hit = log_surv_before + torch.logaddexp(log_u, log_d)

        # Product in linear FP64 preserves exact telescoping S_{j-1}(u_j + d_j) = S_{j-1} - S_j.
        p_up = surv_before * u
        p_down = surv_before * d
        p_hit = p_up + p_down

        survive_terminal = surv_after[..., -1]
        log_survive_terminal = log_surv_after[..., -1]

        cum_p_up = torch.cumsum(p_up, dim=-1)
        cum_p_down = torch.cumsum(p_down, dim=-1)
        cum_p_hit = torch.cumsum(p_hit, dim=-1)

        return cls(
            logits_64=logits_64,
            log_u=log_u,
            log_d=log_d,
            log_s=log_s,
            u=u,
            d=d,
            s=s,
            log_survival_before=log_surv_before,
            log_survival_after=log_surv_after,
            survival_before=surv_before,
            survival_after=surv_after,
            log_p_up=log_p_up,
            log_p_down=log_p_down,
            log_p_hit=log_p_hit,
            p_up=p_up,
            p_down=p_down,
            p_hit=p_hit,
            survive_terminal=survive_terminal,
            log_survive_terminal=log_survive_terminal,
            cum_p_up=cum_p_up,
            cum_p_down=cum_p_down,
            cum_p_hit=cum_p_hit,
        )


class FirstPassageHazardHead(nn.Module):
    """Joint Direction / Magnitude / First-Passage Time Hazard Head (§03).

    Predicts per-step competing-risks hazard logits `(z_up, z_down, z_surv)` for
    `J` discrete barrier-monitoring steps (and optionally `M >= 1` barrier levels).
    Enforces strict IEEE-754 FP32 parameters/projections (`autocast` disabled) +
    FP64 exact hazard/survival math, zero host syncs (`CUDAGraph`-safe), and
    double-`where` `0*NaN` backward safety on masked rows.
    """

    def __init__(
        self,
        in_dim: int,
        num_steps: int,
        *,
        num_barriers: int = 1,
        hidden_dim: int = 0,
        init_survive_bias: float = 0.0,
    ) -> None:
        super().__init__()
        if in_dim < 1:
            raise ValueError(f"in_dim must be >= 1, got {in_dim}")
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}")
        if num_barriers < 1:
            raise ValueError(f"num_barriers must be >= 1, got {num_barriers}")
        if hidden_dim < 0:
            raise ValueError(f"hidden_dim must be >= 0, got {hidden_dim}")

        self.in_dim = int(in_dim)
        self.num_steps = int(num_steps)
        self.num_barriers = int(num_barriers)
        self.hidden_dim = int(hidden_dim)
        out_dim = self.num_barriers * self.num_steps * 3

        if self.hidden_dim > 0:
            self.norm: nn.Module = nn.LayerNorm(self.in_dim)
            self.fc1: nn.Linear | None = nn.Linear(self.in_dim, self.hidden_dim)
            self.proj = nn.Linear(self.hidden_dim, out_dim)
        else:
            self.norm = nn.Identity()
            self.fc1 = None
            self.proj = nn.Linear(self.in_dim, out_dim)

        with torch.no_grad():
            if init_survive_bias != 0.0:
                bias_view = self.proj.bias.view(self.num_barriers, self.num_steps, 3)
                bias_view[..., 2].fill_(float(init_survive_bias))

    def forward_logits(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute raw hazard logits in the head's strict IEEE-754 dtype (FP32 by default)."""
        _check_allowed_float_tensor(x, "x")
        _check_allowed_float_tensor(self.proj.weight, "self.proj.weight")
        if self.fc1 is not None:
            _check_allowed_float_tensor(self.fc1.weight, "self.fc1.weight")
        if isinstance(self.norm, nn.LayerNorm) and self.norm.weight is not None:
            _check_allowed_float_tensor(self.norm.weight, "self.norm.weight")
        if x.ndim < 1 or x.shape[-1] != self.in_dim:
            raise ValueError(f"x must have shape [..., {self.in_dim}], got {tuple(x.shape)}")

        param_dtype = self.proj.weight.dtype
        if x.dtype != param_dtype:
            x_in = x.to(param_dtype)
        else:
            x_in = x

        # Double-where input sanitization BEFORE norm/Linear eliminates 0*NaN gradient poison.
        if valid_mask is not None:
            mask_x = _expand_valid_mask(valid_mask, x_in.ndim, x_in.shape)
            x_in = torch.where(mask_x, x_in, torch.zeros_like(x_in))

        with torch.autocast(device_type=x_in.device.type, enabled=False):
            h = self.norm(x_in)
            if self.fc1 is not None:
                h = F.silu(self.fc1(h))
            raw = self.proj(h)

        lead = x_in.shape[:-1]
        if self.num_barriers == 1:
            logits = raw.view(*lead, self.num_steps, 3)
        else:
            logits = raw.view(*lead, self.num_barriers, self.num_steps, 3)

        if valid_mask is not None:
            mask_out = _expand_valid_mask(valid_mask, logits.ndim, logits.shape)
            logits = torch.where(mask_out, logits, torch.zeros_like(logits))
        return logits

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> FirstPassageDistribution:
        """Predict exact FP64 `FirstPassageDistribution` from FP32 input features `x`."""
        logits = self.forward_logits(x, valid_mask=valid_mask)
        return FirstPassageDistribution.from_logits(logits, valid_mask=valid_mask)


# ---------------------------------------------------------------------------
# Censored Marginal Log-Likelihood & Multi-Class Brier Score (§03)
# ---------------------------------------------------------------------------


def first_passage_censored_nll(
    dist: FirstPassageDistribution,
    outcome: torch.Tensor,
    hit_step: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Exact censored marginal negative log-likelihood in FP64 (`CUDAGraph`-safe, `0*NaN`-immune).

    Handles all four `FirstPassageOutcome` states without guessing OHLC double-touch order:
      - `SURVIVE (0)`                -> `-log S_J`
      - `UP_HIT (1)` at step `k`     -> `-log P(up_k)`
      - `DOWN_HIT (2)` at step `k`   -> `-log P(down_k)`
      - `AMBIGUOUS_BOTH_TOUCHED (3)` -> `-log (P(up_k) + P(down_k))`
    """
    if outcome.shape != dist.batch_shape:
        raise ValueError(
            f"outcome shape {tuple(outcome.shape)} != dist.batch_shape {tuple(dist.batch_shape)}"
        )
    if hit_step.shape != dist.batch_shape:
        raise ValueError(
            f"hit_step shape {tuple(hit_step.shape)} != dist.batch_shape {tuple(dist.batch_shape)}"
        )
    if outcome.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"outcome must be integer tensor, got {outcome.dtype}")
    if hit_step.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"hit_step must be integer tensor, got {hit_step.dtype}")

    j_steps = dist.num_steps
    hs_i64 = hit_step.to(torch.int64)
    idx = hs_i64.clamp(0, j_steps - 1).unsqueeze(-1)
    log_p_up_k = torch.gather(dist.log_p_up, dim=-1, index=idx).squeeze(-1)
    log_p_down_k = torch.gather(dist.log_p_down, dim=-1, index=idx).squeeze(-1)
    log_p_hit_k = torch.gather(dist.log_p_hit, dim=-1, index=idx).squeeze(-1)

    out_i64 = outcome.to(torch.int64)
    is_surv = out_i64 == int(FirstPassageOutcome.SURVIVE)
    is_up = out_i64 == int(FirstPassageOutcome.UP_HIT)
    is_down = out_i64 == int(FirstPassageOutcome.DOWN_HIT)
    is_amb = out_i64 == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)

    log_lik = torch.zeros_like(dist.log_survive_terminal)
    log_lik = torch.where(is_surv, dist.log_survive_terminal, log_lik)
    log_lik = torch.where(is_up, log_p_up_k, log_lik)
    log_lik = torch.where(is_down, log_p_down_k, log_lik)
    log_lik = torch.where(is_amb, log_p_hit_k, log_lik)

    nll = -log_lik

    valid_step = is_surv | ((hs_i64 >= 0) & (hs_i64 < j_steps))
    valid_outcome = (is_surv | is_up | is_down | is_amb) & valid_step
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool or valid_mask.shape != dist.batch_shape:
            raise ValueError(
                f"valid_mask must be bool tensor of shape {tuple(dist.batch_shape)}, "
                f"got dtype={valid_mask.dtype} shape={tuple(valid_mask.shape)}"
            )
        eff_mask = valid_mask & valid_outcome
    else:
        eff_mask = valid_outcome

    nll_masked = torch.where(eff_mask, nll, torch.zeros_like(nll))

    if reduction == "none":
        return nll_masked
    if reduction == "sum":
        return nll_masked.sum()
    if reduction == "mean":
        denom = eff_mask.to(torch.float64).sum().clamp_min(1.0)
        return nll_masked.sum() / denom
    raise ValueError(f"unsupported reduction={reduction!r}")


def multiclass_brier_score(
    probs: torch.Tensor,
    target_class: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Exact multi-class Brier score `sum_k (q_k - 1{Y == k})^2` in FP64 (`0*NaN`-immune)."""
    _check_allowed_float_tensor(probs, "probs")
    if probs.ndim < 1 or probs.shape[-1] < 2:
        raise ValueError(f"probs must have shape [..., K>=2], got {tuple(probs.shape)}")
    lead = probs.shape[:-1]
    if target_class.shape != lead:
        raise ValueError(
            f"target_class shape {tuple(target_class.shape)} != probs leading shape {tuple(lead)}"
        )
    if target_class.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(f"target_class must be integer tensor, got {target_class.dtype}")

    k_classes = int(probs.shape[-1])
    q64 = probs.to(torch.float64)
    if valid_mask is not None:
        if valid_mask.dtype != torch.bool or valid_mask.shape != lead:
            raise ValueError(
                f"valid_mask must be bool tensor of shape {tuple(lead)}, "
                f"got dtype={valid_mask.dtype} shape={tuple(valid_mask.shape)}"
            )
        q64 = torch.where(valid_mask.unsqueeze(-1), q64, torch.zeros_like(q64))

    t_i64 = target_class.to(torch.int64)
    in_range = (t_i64 >= 0) & (t_i64 < k_classes)
    safe_t = t_i64.clamp(0, k_classes - 1)
    y_oh = torch.zeros_like(q64)
    y_oh.scatter_(-1, safe_t.unsqueeze(-1), 1.0)

    diff = q64 - y_oh
    brier = (diff * diff).sum(dim=-1)

    eff_mask = in_range if valid_mask is None else (valid_mask & in_range)
    brier_masked = torch.where(eff_mask, brier, torch.zeros_like(brier))

    if reduction == "none":
        return brier_masked
    if reduction == "sum":
        return brier_masked.sum()
    if reduction == "mean":
        denom = eff_mask.to(torch.float64).sum().clamp_min(1.0)
        return brier_masked.sum() / denom
    raise ValueError(f"unsupported reduction={reduction!r}")


def expected_multiclass_brier(
    forecast_probs: torch.Tensor,
    true_probs: torch.Tensor,
) -> torch.Tensor:
    """Exact analytical `E_{Y ~ p}[Brier(q, Y)]` in FP64 over all `K` classes.

    Explicitly evaluates `sum_y p_y * sum_k (q_k - 1{y == k})^2` without assuming
    the simplified identity, so `multiclass_brier_decomposition` can verify the
    theorem `E[Brier(q, Y)] - E[Brier(p, Y)] == sum_k (q_k - p_k)^2` independently.
    """
    _check_allowed_float_tensor(forecast_probs, "forecast_probs")
    _check_allowed_float_tensor(true_probs, "true_probs")
    if forecast_probs.shape != true_probs.shape or forecast_probs.ndim < 1:
        raise ValueError(
            f"forecast_probs {tuple(forecast_probs.shape)} and true_probs "
            f"{tuple(true_probs.shape)} must have identical shape [..., K]"
        )
    q = forecast_probs.to(torch.float64)
    p = true_probs.to(torch.float64)
    k_classes = int(q.shape[-1])
    eye = torch.eye(k_classes, dtype=torch.float64, device=q.device)
    # diff[..., y, k] = q[..., k] - eye[y, k]
    diff = q.unsqueeze(-2) - eye
    brier_per_y = (diff * diff).sum(dim=-1)  # [..., K]
    return (p * brier_per_y).sum(dim=-1)


def multiclass_brier_decomposition(
    forecast_probs: torch.Tensor,
    true_probs: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Verify exact proper-scoring identity `E[Brier(q, Y)] - E[Brier(p, Y)] = ||q - p||_2^2`."""
    q = forecast_probs.to(torch.float64)
    p = true_probs.to(torch.float64)
    e_brier_q = expected_multiclass_brier(q, p)
    e_brier_p = expected_multiclass_brier(p, p)
    excess_risk = e_brier_q - e_brier_p
    sq_l2 = ((q - p) * (q - p)).sum(dim=-1)
    residual = (excess_risk - sq_l2).abs()
    return {
        "expected_brier_q": e_brier_q,
        "expected_brier_p": e_brier_p,
        "excess_risk": excess_risk,
        "squared_l2_divergence": sq_l2,
        "abs_residual": residual,
    }


def empirical_murphy_brier_decomposition(
    probs: np.ndarray,
    target_class: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Empirical multi-class calibration summary (Brier, per-class ECE, max-prob ECE).

    Evaluates exact multi-class Brier score plus marginal per-class binned ECE
    and confidence-vs-accuracy top-label ECE on unambiguous samples.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 1:
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins!r}")
    n_bins = int(n_bins)
    q = np.asarray(probs, dtype=np.float64)
    y_raw = np.asarray(target_class)
    if not np.issubdtype(y_raw.dtype, np.integer):
        raise TypeError(f"target_class must have integer dtype, got {y_raw.dtype}")
    y = y_raw.astype(np.int64, copy=False)
    if q.ndim != 2 or y.ndim != 1 or q.shape[0] != y.shape[0]:
        raise ValueError(f"expected probs [N, K] and target_class [N], got {q.shape} and {y.shape}")
    n_samples, k_classes = q.shape
    if n_samples == 0 or k_classes < 2:
        raise ValueError("empirical_murphy_brier_decomposition requires N >= 1 and K >= 2")
    if not np.all(np.isfinite(q)):
        raise ValueError("probs must contain only finite values")
    if np.any(y < 0) or np.any(y >= k_classes):
        raise ValueError(f"target_class values must lie in [0, {k_classes - 1}]")

    y_oh = np.eye(k_classes, dtype=np.float64)[y]
    brier = float(np.mean(np.sum((q - y_oh) ** 2, axis=1)))

    # Per-class reliability-resolution-uncertainty (Murphy 1973) & binned ECE
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    class_eces: list[float] = []
    rel_sum = 0.0
    res_sum = 0.0
    unc_sum = 0.0
    for c in range(k_classes):
        pc = q[:, c]
        yc = y_oh[:, c]
        base_rate = float(np.mean(yc))
        unc_sum += base_rate * (1.0 - base_rate)
        ece_c = 0.0
        for b in range(n_bins):
            lo, hi = edges[b], edges[b + 1]
            in_bin = (pc >= lo) & (pc <= hi if b == n_bins - 1 else pc < hi)
            cnt = int(np.sum(in_bin))
            if cnt == 0:
                continue
            w = cnt / n_samples
            p_bar = float(np.mean(pc[in_bin]))
            y_bar = float(np.mean(yc[in_bin]))
            ece_c += w * abs(p_bar - y_bar)
            rel_sum += w * (p_bar - y_bar) ** 2
            res_sum += w * (y_bar - base_rate) ** 2
        class_eces.append(ece_c)

    # Top-label confidence ECE
    conf = np.max(q, axis=1)
    pred = np.argmax(q, axis=1)
    acc = (pred == y).astype(np.float64)
    top_ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            top_ece += (cnt / n_samples) * abs(
                float(np.mean(conf[in_bin])) - float(np.mean(acc[in_bin]))
            )

    return {
        "brier": brier,
        "mean_class_ece": float(np.mean(class_eces)),
        "top_label_ece": float(top_ece),
        "murphy_reliability": float(rel_sum),
        "murphy_resolution": float(res_sum),
        "murphy_uncertainty": float(unc_sum),
        "murphy_binned_brier_approx": float(rel_sum - res_sum + unc_sum),
    }


# ---------------------------------------------------------------------------
# Causal OHLC First-Passage vs Terminal-Exceedance Labelers & Partial-ID Bounds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OHLCFirstPassageLabels:
    """Strictly causal OHLC first-passage labels over `J` forward bars."""

    outcome: np.ndarray  # [N] int64 in FirstPassageOutcome (0..3)
    hit_step: np.ndarray  # [N] int64 in [0, J-1] (set to J-1 when SURVIVE)
    terminal_log_return: np.ndarray  # [N] float64 log(close_J / ref_price)
    terminal_outcome: np.ndarray  # [N] int64 in TerminalExceedanceOutcome (0..2)
    n_survive: int
    n_up_hit: int
    n_down_hit: int
    n_ambiguous_both_touched: int

    def fraction_summary(self) -> dict[str, float]:
        n = max(1, int(self.outcome.size))
        return {
            "n_total": float(self.outcome.size),
            "pct_up_hit": 100.0 * self.n_up_hit / n,
            "pct_down_hit": 100.0 * self.n_down_hit / n,
            "pct_survive": 100.0 * self.n_survive / n,
            "pct_ambiguous_both_touched": 100.0 * self.n_ambiguous_both_touched / n,
        }


def label_ohlc_first_passage(
    ref_price: np.ndarray,
    future_high: np.ndarray,
    future_low: np.ndarray,
    future_close: np.ndarray,
    *,
    barrier_up_log: float | np.ndarray,
    barrier_down_log: float | np.ndarray,
    is_log_price: bool = False,
) -> OHLCFirstPassageLabels:
    """Label discrete OHLC first-passage events without EVER guessing double-touch order.

    Inputs:
      - `ref_price`: `[N]` reference price at decision/entry bar (positive price or log-price).
      - `future_high`, `future_low`, `future_close`: `[N, J]` forward bar highs/lows/closes.
      - `barrier_up_log`, `barrier_down_log`: strictly positive log-return barrier magnitudes
        (scalar or `[N]`). Upper barrier is `ref * exp(+b_up)` (or `ref + b_up` if `is_log_price`);
        lower barrier is `ref * exp(-b_down)` (or `ref - b_down` if `is_log_price`).

    Guarantees:
      - Earliest step `j` where `high_j >= upper` and/or `low_j <= lower` determines `hit_step`.
      - If BOTH `high_j >= upper` AND `low_j <= lower` on that earliest step `j`, outcome is
        strictly `FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED` (NEVER picking favorable order!).
      - Computes `terminal_outcome` separately so callers never confuse barrier-touch with
        terminal exceedance.
    """
    ref = np.asarray(ref_price, dtype=np.float64)
    hi = np.asarray(future_high, dtype=np.float64)
    lo = np.asarray(future_low, dtype=np.float64)
    cl = np.asarray(future_close, dtype=np.float64)

    if ref.ndim != 1 or hi.ndim != 2 or hi.shape != lo.shape or hi.shape != cl.shape:
        raise ValueError(
            f"expected ref [N] and future H/L/C [N, J], got ref={ref.shape}, H={hi.shape}, "
            f"L={lo.shape}, C={cl.shape}"
        )
    n_samples, j_steps = hi.shape
    if ref.shape[0] != n_samples or j_steps < 1:
        raise ValueError(f"incompatible shapes ref={ref.shape}, future={hi.shape}")

    if not (
        np.all(np.isfinite(ref))
        and np.all(np.isfinite(hi))
        and np.all(np.isfinite(lo))
        and np.all(np.isfinite(cl))
    ):
        raise ValueError("non-finite values in OHLC inputs")
    if np.any(hi < lo):
        raise ValueError("inverted OHLC bar detected: future_high < future_low")

    b_up = np.broadcast_to(np.asarray(barrier_up_log, dtype=np.float64), (n_samples,))
    b_dn = np.broadcast_to(np.asarray(barrier_down_log, dtype=np.float64), (n_samples,))
    if (
        np.any(~np.isfinite(b_up))
        or np.any(~np.isfinite(b_dn))
        or np.any(b_up <= 0.0)
        or np.any(b_dn <= 0.0)
    ):
        raise ValueError("barrier_up_log and barrier_down_log must be strictly positive finite")

    if is_log_price:
        rel_hi = hi - ref[:, None]
        rel_lo = lo - ref[:, None]
        rel_cl_end = cl[:, -1] - ref
    else:
        if np.any(ref <= 0.0) or np.any(hi <= 0.0) or np.any(lo <= 0.0) or np.any(cl <= 0.0):
            raise ValueError("prices must be strictly positive when is_log_price=False")
        log_ref = np.log(ref)[:, None]
        rel_hi = np.log(hi) - log_ref
        rel_lo = np.log(lo) - log_ref
        rel_cl_end = np.log(cl[:, -1]) - log_ref[:, 0]

    touch_up = rel_hi >= b_up[:, None]
    touch_dn = rel_lo <= -b_dn[:, None]
    touch_any = touch_up | touch_dn

    any_hit = np.any(touch_any, axis=1)
    first_idx = np.argmax(touch_any, axis=1).astype(np.int64)
    hit_step = np.where(any_hit, first_idx, j_steps - 1).astype(np.int64)

    rows = np.arange(n_samples, dtype=np.int64)
    up_at_first = touch_up[rows, first_idx]
    dn_at_first = touch_dn[rows, first_idx]

    outcome = np.full(n_samples, int(FirstPassageOutcome.SURVIVE), dtype=np.int64)
    outcome = np.where(
        any_hit & up_at_first & (~dn_at_first), int(FirstPassageOutcome.UP_HIT), outcome
    )
    outcome = np.where(
        any_hit & dn_at_first & (~up_at_first), int(FirstPassageOutcome.DOWN_HIT), outcome
    )
    outcome = np.where(
        any_hit & up_at_first & dn_at_first,
        int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED),
        outcome,
    )

    term_out = label_terminal_exceedance(
        rel_cl_end,
        barrier_up_log=b_up,
        barrier_down_log=b_dn,
    )

    return OHLCFirstPassageLabels(
        outcome=outcome,
        hit_step=hit_step,
        terminal_log_return=rel_cl_end,
        terminal_outcome=term_out,
        n_survive=int(np.sum(outcome == int(FirstPassageOutcome.SURVIVE))),
        n_up_hit=int(np.sum(outcome == int(FirstPassageOutcome.UP_HIT))),
        n_down_hit=int(np.sum(outcome == int(FirstPassageOutcome.DOWN_HIT))),
        n_ambiguous_both_touched=int(
            np.sum(outcome == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED))
        ),
    )


def label_terminal_exceedance(
    terminal_log_return: np.ndarray,
    *,
    barrier_up_log: float | np.ndarray,
    barrier_down_log: float | np.ndarray,
) -> np.ndarray:
    """Classify terminal close exceedance relative to `(+barrier_up_log, -barrier_down_log)`."""
    ret = np.asarray(terminal_log_return, dtype=np.float64)
    b_up = np.broadcast_to(np.asarray(barrier_up_log, dtype=np.float64), ret.shape)
    b_dn = np.broadcast_to(np.asarray(barrier_down_log, dtype=np.float64), ret.shape)
    if not (np.all(np.isfinite(ret)) and np.all(np.isfinite(b_up)) and np.all(np.isfinite(b_dn))):
        raise ValueError("terminal_log_return and barriers must be finite")
    if np.any(b_up <= 0.0) or np.any(b_dn <= 0.0):
        raise ValueError("barrier_up_log and barrier_down_log must be strictly positive")
    out = np.full(ret.shape, int(TerminalExceedanceOutcome.INSIDE), dtype=np.int64)
    out = np.where(ret >= b_up, int(TerminalExceedanceOutcome.TERMINAL_UP), out)
    out = np.where(ret <= -b_dn, int(TerminalExceedanceOutcome.TERMINAL_DOWN), out)
    return out


@dataclass(frozen=True)
class PartialIdBounds:
    """Sharp partial-identification interval `[lower, upper]` under OHLC double-touch ambiguity."""

    lower: float
    upper: float
    width: float
    n_total: int
    n_ambiguous: int
    ambiguous_fraction: float

    def contains(self, value: float, *, tol: float = 1e-12) -> bool:
        return (self.lower - tol) <= float(value) <= (self.upper + tol)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "lower": float(self.lower),
            "upper": float(self.upper),
            "width": float(self.width),
            "n_total": int(self.n_total),
            "n_ambiguous": int(self.n_ambiguous),
            "ambiguous_fraction": float(self.ambiguous_fraction),
        }


def _make_partial_id_bounds(
    lo_vec: np.ndarray,
    hi_vec: np.ndarray,
    is_amb: np.ndarray,
) -> PartialIdBounds:
    n = int(lo_vec.size)
    if n == 0:
        raise ValueError("partial-ID bounds require at least one observation")
    if not (np.all(np.isfinite(lo_vec)) and np.all(np.isfinite(hi_vec))):
        raise ValueError("partial-ID bounds received non-finite values")
    lower = float(np.mean(lo_vec))
    upper = float(np.mean(hi_vec))
    n_amb = int(np.sum(is_amb))
    return PartialIdBounds(
        lower=lower,
        upper=upper,
        width=float(upper - lower),
        n_total=n,
        n_ambiguous=n_amb,
        ambiguous_fraction=float(n_amb / n),
    )


def partial_id_advantage_bounds(
    action_model: np.ndarray,
    outcome: np.ndarray,
    *,
    barrier_up_payoff: float | np.ndarray,
    barrier_down_payoff: float | np.ndarray,
    survive_return: np.ndarray | None = None,
    action_baseline: np.ndarray | None = None,
    cost_per_abs_action: float = 0.0,
) -> PartialIdBounds:
    """Exact sharp Manski partial-identification `[lower, upper]` payoff / advantage bounds.

    For each observation `i`:
      - Under `UP_HIT`:   payoff(a) = +a * r_up - c * |a|
      - Under `DOWN_HIT`: payoff(a) = -a * r_dn - c * |a|
      - Under `SURVIVE`:  payoff(a) =  a * r_surv_i - c * |a|
      - Under `AMBIGUOUS_BOTH_TOUCHED`: the latent order is either `UP_HIT` or `DOWN_HIT`.

    When `action_baseline` is provided, computes the **coupled row-wise** advantage
    `Delta_i(y*) = payoff(a_model_i, y*) - payoff(a_base_i, y*)` BEFORE taking
    `min` / `max` over `y* in {UP_HIT, DOWN_HIT}`, yielding the exact sharp partial-ID
    interval across all `2^{N_ambig}` intra-bar resolutions!
    """
    a_m = np.asarray(action_model, dtype=np.float64)
    out = np.asarray(outcome, dtype=np.int64)
    if a_m.ndim != 1 or out.shape != a_m.shape:
        raise ValueError(f"expected 1D arrays of equal length, got {a_m.shape} and {out.shape}")
    n = a_m.size
    a_b = (
        np.zeros(n, dtype=np.float64)
        if action_baseline is None
        else np.asarray(action_baseline, dtype=np.float64)
    )
    if a_b.shape != a_m.shape:
        raise ValueError(f"action_baseline shape {a_b.shape} != {a_m.shape}")

    r_up = np.broadcast_to(np.asarray(barrier_up_payoff, dtype=np.float64), (n,))
    r_dn = np.broadcast_to(np.asarray(barrier_down_payoff, dtype=np.float64), (n,))
    r_surv = (
        np.zeros(n, dtype=np.float64)
        if survive_return is None
        else np.broadcast_to(np.asarray(survive_return, dtype=np.float64), (n,))
    )
    c = float(cost_per_abs_action)
    if not (
        np.all(np.isfinite(a_m))
        and np.all(np.isfinite(a_b))
        and np.all(np.isfinite(r_up))
        and np.all(np.isfinite(r_dn))
        and np.all(np.isfinite(r_surv))
        and math.isfinite(c)
    ):
        raise ValueError("partial_id_advantage_bounds requires finite numeric inputs")

    cost_diff = c * (np.abs(a_m) - np.abs(a_b))
    da = a_m - a_b

    val_up = da * r_up - cost_diff
    val_dn = -da * r_dn - cost_diff
    val_surv = da * r_surv - cost_diff

    is_surv = out == int(FirstPassageOutcome.SURVIVE)
    is_up = out == int(FirstPassageOutcome.UP_HIT)
    is_dn = out == int(FirstPassageOutcome.DOWN_HIT)
    is_amb = out == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)
    if not np.all(is_surv | is_up | is_dn | is_amb):
        raise ValueError("outcome contains invalid FirstPassageOutcome codes")

    lo_vec = np.where(
        is_amb,
        np.minimum(val_up, val_dn),
        np.where(is_up, val_up, np.where(is_dn, val_dn, val_surv)),
    )
    hi_vec = np.where(
        is_amb,
        np.maximum(val_up, val_dn),
        np.where(is_up, val_up, np.where(is_dn, val_dn, val_surv)),
    )
    return _make_partial_id_bounds(lo_vec, hi_vec, is_amb)


def _rowwise_brier_for_class(probs: np.ndarray, class_idx: np.ndarray) -> np.ndarray:
    n, k = probs.shape
    rows = np.arange(n, dtype=np.int64)
    sum_sq = np.sum(probs * probs, axis=1)
    # sum_m (q_m - 1{m == y})^2 = sum_m q_m^2 - 2 q_y + 1
    return sum_sq - 2.0 * probs[rows, class_idx] + 1.0


def partial_id_brier_bounds(
    probs: np.ndarray,
    outcome: np.ndarray,
    *,
    hit_step: np.ndarray | None = None,
    mode: Literal["3way", "joint_2j1"] = "3way",
) -> PartialIdBounds:
    """Exact sharp partial-identification `[lower, upper]` bounds for multi-class Brier score.

    Supports both:
      - `mode="3way"`: `probs` shape `[N, 3]` ordered `(SURVIVE, UP_FIRST, DOWN_FIRST)`
      - `mode="joint_2j1"`: `probs` shape `[N, 2J + 1]` ordered
        `(SURVIVE, up_0..up_{J-1}, down_0..down_{J-1})` (requires `hit_step`).
    """
    q = np.asarray(probs, dtype=np.float64)
    out = np.asarray(outcome, dtype=np.int64)
    if q.ndim != 2 or out.ndim != 1 or q.shape[0] != out.shape[0]:
        raise ValueError(f"expected probs [N, K] and outcome [N], got {q.shape} and {out.shape}")
    if not np.all(np.isfinite(q)):
        raise ValueError("probs must contain only finite values")
    n, k_classes = q.shape

    is_surv = out == int(FirstPassageOutcome.SURVIVE)
    is_up = out == int(FirstPassageOutcome.UP_HIT)
    is_dn = out == int(FirstPassageOutcome.DOWN_HIT)
    is_amb = out == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)
    if not np.all(is_surv | is_up | is_dn | is_amb):
        raise ValueError("outcome contains invalid FirstPassageOutcome codes")

    if mode == "3way":
        if k_classes != 3:
            raise ValueError(f"mode='3way' requires K=3, got {k_classes}")
        cls_surv = np.zeros(n, dtype=np.int64)
        cls_up = np.ones(n, dtype=np.int64)
        cls_dn = np.full(n, 2, dtype=np.int64)
    elif mode == "joint_2j1":
        if hit_step is None or (k_classes - 1) % 2 != 0 or k_classes < 3:
            raise ValueError("mode='joint_2j1' requires hit_step and K = 2J + 1 >= 3")
        j_steps = (k_classes - 1) // 2
        hs = np.asarray(hit_step, dtype=np.int64)
        if hs.shape != (n,):
            raise ValueError(f"hit_step shape {hs.shape} != ({n},)")
        hit_rows = ~is_surv
        if np.any((hs[hit_rows] < 0) | (hs[hit_rows] >= j_steps)):
            raise ValueError(f"hit_step on hit rows must lie in [0, {j_steps - 1}]")
        cls_surv = np.zeros(n, dtype=np.int64)
        cls_up = 1 + np.clip(hs, 0, j_steps - 1)
        cls_dn = 1 + j_steps + np.clip(hs, 0, j_steps - 1)
    else:
        raise ValueError(f"unsupported mode={mode!r}")

    b_surv = _rowwise_brier_for_class(q, cls_surv)
    b_up = _rowwise_brier_for_class(q, cls_up)
    b_dn = _rowwise_brier_for_class(q, cls_dn)

    lo_vec = np.where(
        is_amb,
        np.minimum(b_up, b_dn),
        np.where(is_up, b_up, np.where(is_dn, b_dn, b_surv)),
    )
    hi_vec = np.where(
        is_amb,
        np.maximum(b_up, b_dn),
        np.where(is_up, b_up, np.where(is_dn, b_dn, b_surv)),
    )
    return _make_partial_id_bounds(lo_vec, hi_vec, is_amb)


def partial_id_coupled_brier_advantage_bounds(
    probs_model: np.ndarray,
    probs_baseline: np.ndarray,
    outcome: np.ndarray,
    *,
    hit_step: np.ndarray | None = None,
    mode: Literal["3way", "joint_2j1"] = "3way",
) -> PartialIdBounds:
    """Exact sharp partial-ID bounds on `Brier(baseline) - Brier(model)` (> 0 favors model).

    Couples baseline and model on the exact same latent resolution `y* in {UP_HIT, DOWN_HIT}`
    for every `AMBIGUOUS_BOTH_TOUCHED` bar!
    """
    qm = np.asarray(probs_model, dtype=np.float64)
    qb = np.asarray(probs_baseline, dtype=np.float64)
    out = np.asarray(outcome, dtype=np.int64)
    if qm.shape != qb.shape or qm.ndim != 2 or out.shape != (qm.shape[0],):
        raise ValueError(
            f"shape mismatch: model={qm.shape}, baseline={qb.shape}, outcome={out.shape}"
        )
    if not (np.all(np.isfinite(qm)) and np.all(np.isfinite(qb))):
        raise ValueError("probs_model and probs_baseline must contain only finite values")
    n, k_classes = qm.shape

    is_surv = out == int(FirstPassageOutcome.SURVIVE)
    is_up = out == int(FirstPassageOutcome.UP_HIT)
    is_dn = out == int(FirstPassageOutcome.DOWN_HIT)
    is_amb = out == int(FirstPassageOutcome.AMBIGUOUS_BOTH_TOUCHED)
    if not np.all(is_surv | is_up | is_dn | is_amb):
        raise ValueError("outcome contains invalid FirstPassageOutcome codes")

    if mode == "3way":
        if k_classes != 3:
            raise ValueError(f"mode='3way' requires K=3, got {k_classes}")
        cls_surv = np.zeros(n, dtype=np.int64)
        cls_up = np.ones(n, dtype=np.int64)
        cls_dn = np.full(n, 2, dtype=np.int64)
    elif mode == "joint_2j1":
        if hit_step is None or (k_classes - 1) % 2 != 0 or k_classes < 3:
            raise ValueError("mode='joint_2j1' requires hit_step and K = 2J + 1 >= 3")
        j_steps = (k_classes - 1) // 2
        hs = np.asarray(hit_step, dtype=np.int64)
        if hs.shape != (n,):
            raise ValueError(f"hit_step shape {hs.shape} != ({n},)")
        hit_rows = ~is_surv
        if np.any((hs[hit_rows] < 0) | (hs[hit_rows] >= j_steps)):
            raise ValueError(f"hit_step on hit rows must lie in [0, {j_steps - 1}]")
        cls_surv = np.zeros(n, dtype=np.int64)
        cls_up = 1 + np.clip(hs, 0, j_steps - 1)
        cls_dn = 1 + j_steps + np.clip(hs, 0, j_steps - 1)
    else:
        raise ValueError(f"unsupported mode={mode!r}")

    d_surv = _rowwise_brier_for_class(qb, cls_surv) - _rowwise_brier_for_class(qm, cls_surv)
    d_up = _rowwise_brier_for_class(qb, cls_up) - _rowwise_brier_for_class(qm, cls_up)
    d_dn = _rowwise_brier_for_class(qb, cls_dn) - _rowwise_brier_for_class(qm, cls_dn)

    lo_vec = np.where(
        is_amb,
        np.minimum(d_up, d_dn),
        np.where(is_up, d_up, np.where(is_dn, d_dn, d_surv)),
    )
    hi_vec = np.where(
        is_amb,
        np.maximum(d_up, d_dn),
        np.where(is_up, d_up, np.where(is_dn, d_dn, d_surv)),
    )
    return _make_partial_id_bounds(lo_vec, hi_vec, is_amb)
