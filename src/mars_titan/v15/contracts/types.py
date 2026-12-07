"""V15 Tier A Canonical Types, Binary Enums, PIT Vintage, and 13-Attribute TypedScalarField.

Single source of truth for the unified little-endian (`<`) V15 binary contract
(§12.2, §12.3, §12.7) shared across Python, Rust, C++20, and CUDA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Any

import numpy as np

__all__ = [
    "AMBIGUOUS_BARE_TOOL_IDS",
    "CASH_FEMTO_SCALE",
    "EARLIEST_PRE_1926_TS_NS",
    "EARLIEST_VALID_TS_NS",
    "ERA_ABSENT",
    "INT64_MAX",
    "INT64_MIN",
    "INTRADAY_ERA_START_TS_NS",
    "PADDING_ASSET_UID",
    "PADDING_TS_NS",
    "PRE_2024_EPOCH_DAY",
    "PRICE_SCALE",
    "QTY_SCALE",
    "RATE_SCALE",
    "SEAL_CUTOFF_TS_NS",
    "TYPED_SCALAR_ATTRIBUTE_NAMES",
    "TYPED_SCALAR_SCHEMA_VERSION",
    "AmbiguousToolIdError",
    "BarStampConvention",
    "CapKind",
    "DataMode",
    "DataVintage",
    "EraTag",
    "ExecutionClock",
    "ExecutionMode",
    "FxMode",
    "HorizonId",
    "InstrumentType",
    "LabelAbsentReason",
    "LiquidityOrigin",
    "MarketId",
    "ModalityPresenceState",
    "PermissibilityVerdict",
    "RawReturnCurrency",
    "ReturnKind",
    "ScalarUnit",
    "SealViolationError",
    "SemanticMismatchError",
    "TimestampPrecision",
    "ToolProvenance",
    "ToolRegistryV15",
    "TradabilityBit",
    "TypedScalarField",
    "TypedScalarRegistry",
    "TypedScalarSlotSpec",
    "assert_finite_fp64",
    "assert_tradability_bits",
    "assert_utc_ns_int64",
    "is_strict_int",
]

# ---------------------------------------------------------------------------
# Canonical Binary & Temporal Constants (§12.2, §12.3)
# ---------------------------------------------------------------------------

INT64_MIN: int = -(1 << 63)
PADDING_TS_NS: int = INT64_MIN + 1  # Explicit padding clock distinct from INT64_MIN (NaT)
INT64_MAX: int = (1 << 63) - 1

# 1850-01-01T00:00:00Z in signed int64 UTC nanoseconds (historical macro PIT floor)
EARLIEST_PRE_1926_TS_NS: int = -3_786_825_600_000_000_000
# 1926-01-01T00:00:00Z in signed int64 UTC nanoseconds
EARLIEST_VALID_TS_NS: int = -1_388_534_400_000_000_000
# 1992-01-01T00:00:00Z in signed int64 UTC nanoseconds (first intraday era; pre-1992 => ERA_ABSENT)
INTRADAY_ERA_START_TS_NS: int = 694_224_000_000_000_000
# 2024-01-01T00:00:00Z in signed int64 UTC nanoseconds (Mode A hard seal cutoff)
SEAL_CUTOFF_TS_NS: int = 1_704_067_200_000_000_000
# Days since 1970-01-01 for 2024-01-01
PRE_2024_EPOCH_DAY: int = 19_723

# Fixed-point ledger scales (§12.2)
PRICE_SCALE: int = 1_000_000_000  # 1e-9 currency units
QTY_SCALE: int = 1_000_000  # 1e-6 shares/contracts
RATE_SCALE: int = 1_000_000_000  # 1e-9 (1e-5 bps)
CASH_FEMTO_SCALE: int = 1_000_000_000_000_000  # 1e-15 currency units (i128 authoritative ledger)

# Exclusively reserved for SoA padding (NEVER macro root or quarantine!)
PADDING_ASSET_UID: int = -1
# Canonical structural era-absence sentinel
ERA_ABSENT: int = -1

TYPED_SCALAR_SCHEMA_VERSION: str = "v15.typed_scalar.1"

TYPED_SCALAR_ATTRIBUTE_NAMES: tuple[str, ...] = (
    "asset_uid",
    "market_id",
    "horizon_id",
    "scalar_unit",
    "return_kind",
    "execution_clock",
    "quantile_level_ppm",
    "decision_ts_ns",
    "vintage_and_arrival_ts_ns",
    "label_window_ns",
    "expires_at_ts_ns",
    "tool_provenance",
    "presence_and_absence_state",
)

# Bare tool IDs with documented collisions in §12.7 #1 (must always use qualified IDs)
AMBIGUOUS_BARE_TOOL_IDS: frozenset[str] = frozenset({"T11", "T12", "T13", "T14"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SealViolationError(ValueError):
    """Raised when Mode A (pre-2024) encounters data or maturity >= 2024-01-01T00:00:00Z."""


class SemanticMismatchError(ValueError):
    """Raised when a TypedScalarField fails fail-closed 13-attribute slot validation."""


class AmbiguousToolIdError(ValueError):
    """Raised when a bare collided tool code ('T11'..'T14') is used without qualification."""


# ---------------------------------------------------------------------------
# Closed Wire Enums (§12.2, §12.3, §12.7 L654)
# ---------------------------------------------------------------------------


class MarketId(IntEnum):
    """Closed market identifier (<u1). Strict FM-8 isolation boundary."""

    US_EQ = 1
    CN_A = 2
    CRYPTO_24X7 = 3

    # Canonical aliases matching short market tags
    US = 1
    CN = 2
    CRYPTO = 3


class InstrumentType(IntEnum):
    """Closed instrument type (<u1) separating equity, 1926 KF portfolios, crypto, hedges."""

    SINGLE_STOCK_US = 1
    CRSP_PORTFOLIO_1926 = 2
    SINGLE_STOCK_CN = 3
    CRYPTO_SPOT = 4
    CRYPTO_PERP = 5
    INDEX_ETF_HEDGE = 6
    INDEX_FUTURE_HEDGE = 7


class EraTag(IntEnum):
    """Tri-state modality presence / era availability state (<i1)."""

    ERA_ABSENT = -1
    STALE_PIT = 0
    FRESH = 1


ModalityPresenceState = EraTag


class DataMode(IntEnum):
    """Strict Mode A (sealed < 2024-01-01) vs Mode B (live 1926 -> T-0) switch (<u1)."""

    MODE_A_PRE2024 = 0
    MODE_B_LIVE_T0 = 1

    # Spec aliases (§12.3, §12.7)
    RESEARCH_HISTORICAL = 0
    LIVE_PRODUCTION = 1


ExecutionMode = DataMode


class HorizonId(IntEnum):
    """Canonical 10-slot TradingView horizon curve (<u1 0..9) + additive 1m/30m codes (10..11).

    Wire codes 0..9 match the sealed MT15 v1 10-slot TradingView spec verbatim:
      0=H_5M, 1=H_15M, 2=H_1H, 3=H_4H, 4=H_1D, 5=H_O2O, 6=H_7D (alias H_1W),
      7=H_1M (1-month, alias H_1MTH), 8=H_3M (3-month, alias H_3MTH), 9=H_1Y.
    Additive wire codes 10..11 support the 12-horizon superset without altering 0..9:
      10=H_1MIN (1-minute; distinct from 1-month H_1M=7), 11=H_30M (30-minute).
    """

    H_5M = 0
    H_15M = 1
    H_1H = 2
    H_4H = 3
    H_1D = 4
    H_O2O = 5
    H_7D = 6
    H_1W = 6
    H_1M = 7
    H_1MTH = 7
    H_3M = 8
    H_3MTH = 8
    H_1Y = 9
    # Additive 12-horizon superset wire codes (preserve 0..9 wire compatibility!)
    H_1MIN = 10
    H_30M = 11


class ReturnKind(IntEnum):
    """Closed return convention (<u1)."""

    RAW_SIMPLE = 0
    BETA_HEDGED_SIMPLE = 1
    STYLE_RESIDUAL_SIMPLE = 2
    LOG_INCREMENT = 3
    NA_NON_RETURN = 4


class ExecutionClock(IntEnum):
    """Closed execution timing convention (<u1)."""

    NEXT_OPEN = 0
    NEXT_15M_VWAP = 1
    NEXT_BAR_ASK_BID = 2
    CLOSE_TO_CLOSE_LEGACY = 3
    INSTANT_SNAPSHOT = 4


class ScalarUnit(IntEnum):
    """Closed physical/economic unit for TypedScalarField (<u1)."""

    DIMENSIONLESS_RETURN = 0
    LOG_RETURN = 1
    PRICE_BASE_CCY = 2
    PRICE_LOCAL_CCY = 3
    NOTIONAL_BASE_CCY = 4
    SHARES_OR_CONTRACTS = 5
    ANNUALIZED_RATE = 6
    BPS = 7
    PROBABILITY = 8
    VOLATILITY_DAILY = 9
    COUNT_OR_INDEX = 10
    Z_SCORE = 11


class FxMode(IntEnum):
    """FX valuation convention (<u1)."""

    FX_HEDGED_FROZEN = 0
    UNHEDGED_SEPARATE_EXIT_FX = 1


class RawReturnCurrency(IntEnum):
    """Currency basis of raw expected return (<u1)."""

    LOCAL_PRIMARY_CCY = 0
    BASE_PORTFOLIO_CCY = 1


class CapKind(IntEnum):
    """Position capacity kind (<u1). UNBOUNDED_ZERO_IMPACT encodes cap_f64 = 0.0 on wire."""

    FINITE = 0
    UNBOUNDED_ZERO_IMPACT = 1


class PermissibilityVerdict(IntEnum):
    """Inventory-aware execution permissibility verdict (<u1)."""

    ALLOW_EXECUTE = 0
    HOLD_EXISTING = 1
    CANCEL_PENDING = 2
    REDUCE_RISK = 3
    LIQUIDATE_WHEN_TRADABLE = 4
    ABSTAIN_NO_EDGE = 5
    ABSTAIN_DATA_STALE_OR_MISSING = 6
    ABSTAIN_TICKET_EXPIRED = 7
    ABSTAIN_MARKET_BLOCKED = 8
    REJECT_INVARIANT_VIOLATION = 9


class TimestampPrecision(IntEnum):
    """Precision of observed timestamp; distinguishes true midnight from date-only."""

    EXACT_NS = 0
    SECOND = 1
    MINUTE = 2
    DATE_ONLY_SHIFTED_T_PLUS_1 = 3


class BarStampConvention(IntEnum):
    """Bar timestamping convention by market."""

    BAR_START = 0  # US / Crypto: 09:30 5m bar observable at 09:35 + feed_latency
    BAR_END = 1  # CN A-shares


class LiquidityOrigin(IntEnum):
    """Provenance of liquidity / dollar-volume field."""

    REAL_DOLLAR_VOL = 0
    AMIHUD_PROXY = 1
    CRSP_PORTFOLIO_1926 = 2
    ABSENT = 3


class LabelAbsentReason(IntEnum):
    """Closed reason code (<u1) separating structural absence, immaturity, missing data, etc."""

    OK = 0
    IMMATURE = 1
    QUARANTINED_CORP_ACTION_JUMP = 2
    DELIST_NO_TERMINAL_PRICE = 3
    NO_NEXT_OPEN = 4
    NO_INTRADAY_TAPE = 5
    ERA_ABSENT = 6
    NOT_A_TRADING_SESSION = 7
    DATA_MISSING = 8
    ZERO_SCALE_DEGENERATE = 9
    INCOMPLETE_STUB_BAR = 10
    UNMATERIALIZED_ON_DISK = 11
    PROVIDER_UNCOVERED = 12
    DEGENERATE_OR_HALTED = 13


class TradabilityBit(IntFlag):
    """Unified uint16 tradability bitmask (§12.2 L553, shared across §§12-18).

    Bits 12..15 are strictly reserved and MUST remain 0.
    """

    NONE = 0
    TRADED = 1 << 0
    BUY_EXEC = 1 << 1
    SELL_EXEC = 1 << 2
    SHORTABLE = 1 << 3
    CN_T1_LOCK = 1 << 4
    HALTED = 1 << 5
    LIMIT_UP = 1 << 6
    LIMIT_DOWN = 1 << 7
    DELIST_TERMINAL = 1 << 8
    PARTIAL_BAR = 1 << 9
    SSR_ACTIVE = 1 << 10
    RECALL_PENDING = 1 << 11


_TRADABILITY_RESERVED_MASK: int = 0xF000


# ---------------------------------------------------------------------------
# Fail-Closed Primitive Validators
# ---------------------------------------------------------------------------


def is_strict_int(x: Any) -> bool:
    """Return True iff ``x`` is an exact Python/NumPy integer (no bool/timedelta64/datetime64)."""
    return isinstance(x, (int, np.integer)) and not isinstance(
        x, (bool, np.bool_, np.timedelta64, np.datetime64)
    )


def _fmt_safe_int(x: Any) -> str:
    """Format values safely without triggering Python's ``int_max_str_digits`` limit."""
    if isinstance(x, (bool, np.bool_)):
        return repr(x)
    if isinstance(x, int):
        if x.bit_length() > 128:
            return f"<int bit_length={x.bit_length()}>"
        return str(x)
    return repr(x)


def assert_utc_ns_int64(
    ts_ns: Any,
    name: str = "ts_ns",
    *,
    data_mode: DataMode | None = None,
    allow_pre_1926: bool = False,
) -> int:
    """Validate that a UTC nanosecond timestamp is an exact signed int64 (no bool/float).

    Preserves ``0 ns`` (``1970-01-01T00:00:00Z``) as a valid UTC timestamp and reserves
    ``INT64_MIN`` (NaT) and ``PADDING_TS_NS`` (``INT64_MIN + 1``) as forbidden sentinels.
    When strict-bool ``allow_pre_1926=True``, accepts historical PIT timestamps down to
    ``EARLIEST_PRE_1926_TS_NS`` (``1850-01-01T00:00:00Z``).
    """
    if type(allow_pre_1926) is not bool:
        raise TypeError(f"allow_pre_1926 must be strict bool, got {type(allow_pre_1926).__name__}")
    if isinstance(ts_ns, bool) or not isinstance(ts_ns, int):
        raise TypeError(f"{name} must be exact int (signed int64 ns), got {type(ts_ns).__name__}")
    if ts_ns < INT64_MIN or ts_ns > INT64_MAX:
        raise ValueError(f"{name}={_fmt_safe_int(ts_ns)} overflows signed int64 range")
    if ts_ns == INT64_MIN or ts_ns == PADDING_TS_NS:
        raise ValueError(
            f"{name}={ts_ns} is a forbidden INT64_MIN/PADDING_TS_NS timestamp sentinel"
        )
    if allow_pre_1926:
        if ts_ns < EARLIEST_PRE_1926_TS_NS:
            raise ValueError(
                f"{name}={ts_ns} precedes EARLIEST_PRE_1926_TS_NS ({EARLIEST_PRE_1926_TS_NS})"
            )
    elif ts_ns < EARLIEST_VALID_TS_NS:
        raise ValueError(f"{name}={ts_ns} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
    if data_mode is not None and not isinstance(data_mode, DataMode):
        raise TypeError(
            f"data_mode must be DataMode | None, got {type(data_mode).__name__} "
            f"({_fmt_safe_int(data_mode)})"
        )
    if data_mode == DataMode.MODE_A_PRE2024 and ts_ns >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"{name}={ts_ns} violates Mode A pre-2024 seal (< {SEAL_CUTOFF_TS_NS})"
        )
    return int(ts_ns)


def assert_finite_fp64(value: Any, name: str = "value") -> float:
    """Validate that a numeric scalar is a finite IEEE binary64 float (rejects bool/NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be finite float/int, got {type(value).__name__}")
    try:
        val = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {_fmt_safe_int(value)}") from None
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return 0.0 if val == 0.0 else val


def assert_tradability_bits(bits: int) -> int:
    """Validate unified uint16 tradability bitmask with reserved bits 12..15 == 0."""
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError(f"tradability_bits must be int, got {type(bits).__name__}")
    if bits < 0 or bits > 0xFFFF:
        bits_s = f"{bits:#x}" if bits.bit_length() <= 128 else _fmt_safe_int(bits)
        raise ValueError(f"tradability_bits={bits_s} out of uint16 range")
    if bits & _TRADABILITY_RESERVED_MASK:
        raise ValueError(f"tradability_bits={bits:#06x} sets reserved bits 12..15 (must be 0)")
    return int(bits)


# ---------------------------------------------------------------------------
# Tool Provenance & ToolRegistryV15 (Closing T11..T14 Collisions, §12.7 #1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ToolProvenance:
    """Immutable provenance of a tool/signal producer (attribute #12 of TypedScalarField)."""

    tool_impl_id: str
    tool_version: str
    code_sha256_prefix: str

    def __post_init__(self) -> None:
        if not isinstance(self.tool_impl_id, str):
            raise TypeError(f"tool_impl_id must be str, got {type(self.tool_impl_id).__name__}")
        tid = self.tool_impl_id.strip()
        if not tid:
            raise ValueError("tool_impl_id must be non-empty")
        if tid.upper() in AMBIGUOUS_BARE_TOOL_IDS:
            raise AmbiguousToolIdError(
                f"bare tool_impl_id {tid!r} is ambiguous (T11..T14 collision); "
                "use qualified ID (e.g. 'carbon_T11_woodbury_eigen_v1' or "
                "'arsenal32_T11_turnover_sr2x_v1')"
            )
        if not isinstance(self.tool_version, str):
            raise TypeError(f"tool_version must be str, got {type(self.tool_version).__name__}")
        ver = self.tool_version.strip()
        if not ver:
            raise ValueError("tool_version must be non-empty")
        if not isinstance(self.code_sha256_prefix, str):
            raise TypeError(
                f"code_sha256_prefix must be str, got {type(self.code_sha256_prefix).__name__}"
            )
        sha = self.code_sha256_prefix.strip().lower()
        if len(sha) < 8 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError(
                "code_sha256_prefix must be >= 8 lowercase hex chars, "
                f"got {self.code_sha256_prefix!r}"
            )


class ToolRegistryV15:
    """Canonical registry closing the 4 T11..T14 tool ID collisions (§12.7 #1)."""

    CANONICAL_DISAMBIGUATED_IDS: tuple[str, ...] = (
        "carbon_T11_woodbury_eigen_v1",
        "arsenal32_T11_turnover_sr2x_v1",
        "carbon_T12_hurst_sig_v1",
        "arsenal32_T12_corwin_schultz_v1",
        "carbon_T13_lead_lag_svd_v1",
        "arsenal32_T13_dyn_beta_resid_v1",
        "carbon_T14_huber_kalman_v1",
        "arsenal32_T14_cluster_leader_v1",
    )

    def __init__(self) -> None:
        self._entries: dict[str, ToolProvenance] = {}

    def register(self, provenance: ToolProvenance) -> None:
        if not isinstance(provenance, ToolProvenance):
            raise TypeError(f"provenance must be ToolProvenance, got {type(provenance).__name__}")
        tid = provenance.tool_impl_id.strip()
        if not tid:
            raise ValueError("tool_impl_id must be non-empty")
        if tid.upper() in AMBIGUOUS_BARE_TOOL_IDS:
            raise AmbiguousToolIdError(f"cannot register bare collided tool id {tid!r}")
        existing = self._entries.get(tid)
        if existing is not None and existing != provenance:
            raise ValueError(f"conflicting registration for tool_impl_id={tid!r}")
        self._entries[tid] = provenance

    def resolve(self, tool_impl_id: str) -> ToolProvenance:
        if not isinstance(tool_impl_id, str):
            raise TypeError(f"tool_impl_id must be str, got {type(tool_impl_id).__name__}")
        tid = tool_impl_id.strip()
        if not tid:
            raise ValueError("tool_impl_id must be non-empty")
        if tid.upper() in AMBIGUOUS_BARE_TOOL_IDS:
            raise AmbiguousToolIdError(
                f"bare tool_impl_id {tid!r} is forbidden; disambiguate explicitly"
            )
        if tid not in self._entries:
            raise KeyError(f"unregistered tool_impl_id={tid!r}")
        return self._entries[tid]


# ---------------------------------------------------------------------------
# DataVintage (Quad/Penta-Temporal PIT Record, §12.3 #3 & §17.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DataVintage:
    """Strict PIT vintage separating economic period, publication, arrival, and retrieval."""

    period_end_ts_ns: int
    public_available_ts_ns: int
    historical_arrival_ts_ns: int | None
    retrieved_at_ts_ns: int
    decision_cutoff_ts_ns: int
    ts_precision: TimestampPrecision
    data_mode: DataMode
    revision_seq: int
    edition_sha256: str
    source_ledger_sha256: str
    effective_ts_ns: int | None = None
    allow_pre_1926: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_pre_1926) is not bool:
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(self.allow_pre_1926).__name__}"
            )
        if not isinstance(self.data_mode, DataMode):
            raise TypeError(
                f"data_mode must be DataMode enum, got {type(self.data_mode).__name__} "
                f"({_fmt_safe_int(self.data_mode)})"
            )
        if not isinstance(self.ts_precision, TimestampPrecision):
            raise TypeError(
                f"ts_precision must be TimestampPrecision enum, got "
                f"{type(self.ts_precision).__name__} ({_fmt_safe_int(self.ts_precision)})"
            )
        # In Mode A, period_end, public_available, historical_arrival, and decision_cutoff
        # MUST all be strictly < SEAL_CUTOFF_TS_NS, whereas retrieved_at_ts_ns records the
        # true physical download timestamp (never backdated!). Historical PIT vintage clocks
        # may precede 1926-01-01Z (>= 1850-01-01Z) ONLY when allow_pre_1926=True;
        # decision_cutoff_ts_ns and retrieved_at_ts_ns always stay >= 1926-01-01Z.
        pe = assert_utc_ns_int64(
            self.period_end_ts_ns,
            "period_end_ts_ns",
            data_mode=self.data_mode,
            allow_pre_1926=self.allow_pre_1926,
        )
        pa = assert_utc_ns_int64(
            self.public_available_ts_ns,
            "public_available_ts_ns",
            data_mode=self.data_mode,
            allow_pre_1926=self.allow_pre_1926,
        )
        dc = assert_utc_ns_int64(
            self.decision_cutoff_ts_ns, "decision_cutoff_ts_ns", data_mode=self.data_mode
        )
        assert_utc_ns_int64(self.retrieved_at_ts_ns, "retrieved_at_ts_ns", data_mode=None)
        if self.effective_ts_ns is not None:
            assert_utc_ns_int64(
                self.effective_ts_ns,
                "effective_ts_ns",
                data_mode=self.data_mode,
                allow_pre_1926=self.allow_pre_1926,
            )
        if pe > pa:
            raise ValueError(f"period_end_ts_ns ({pe}) must be <= public_available_ts_ns ({pa})")
        if pa > dc:
            raise ValueError(
                f"public_available_ts_ns ({pa}) must be <= decision_cutoff_ts_ns ({dc})"
            )
        if self.historical_arrival_ts_ns is not None:
            ha = assert_utc_ns_int64(
                self.historical_arrival_ts_ns,
                "historical_arrival_ts_ns",
                data_mode=self.data_mode,
                allow_pre_1926=self.allow_pre_1926,
            )
            if ha < pa:
                raise ValueError(
                    f"historical_arrival_ts_ns ({ha}) must be >= public_available_ts_ns ({pa})"
                )
            if ha > dc:
                raise ValueError(
                    f"historical_arrival_ts_ns ({ha}) must be <= decision_cutoff_ts_ns ({dc})"
                )
        if (
            isinstance(self.revision_seq, bool)
            or not isinstance(self.revision_seq, int)
            or self.revision_seq < 0
        ):
            raise ValueError(
                f"revision_seq must be non-negative int, got {_fmt_safe_int(self.revision_seq)}"
            )
        for h_name, h_val in (
            ("edition_sha256", self.edition_sha256),
            ("source_ledger_sha256", self.source_ledger_sha256),
        ):
            if not isinstance(h_val, str):
                raise ValueError(
                    f"{h_name} must be 64-char hex SHA-256 str, got {type(h_val).__name__}"
                )
            s = h_val.strip().lower()
            if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
                raise ValueError(f"{h_name} must be 64-char hex SHA-256, got {h_val!r}")


# ---------------------------------------------------------------------------
# Unified 13-Attribute TypedScalarField & Registry (§12.7 #3 L650-651)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TypedScalarSlotSpec:
    """Expected semantic slot contract for fail-closed TypedScalarField matching."""

    market_id: MarketId
    horizon_id: HorizonId
    scalar_unit: ScalarUnit
    return_kind: ReturnKind
    execution_clock: ExecutionClock
    quantile_level_ppm: int
    require_fresh_or_stale: bool = False
    allowed_tool_ids: frozenset[str] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class TypedScalarField:
    """Unified 13-attribute canonical typed scalar (§12.7 #3, schema v15.typed_scalar.1).

    The 13 canonical attributes are:
      (1)  asset_uid (<i8, 62-bit non-negative or -1 exclusively for padding)
      (2)  market_id (<u1)
      (3)  horizon_id (<u1, 10 TradingView slots)
      (4)  scalar_unit (<u1)
      (5)  return_kind (<u1)
      (6)  execution_clock (<u1)
      (7)  quantile_level_ppm (<i4, -1 if point estimate, else 1..999_999)
      (8)  decision_ts_ns (<i8)
      (9)  vintage_and_arrival_ts_ns: (public_available_ts_ns, historical_arrival_ts_ns_opt)
      (10) label_window_ns: (label_start_ts_ns, label_end_ts_ns, expected_matured_at_ts_ns)
      (11) expires_at_ts_ns (<i8)
      (12) tool_provenance: ToolProvenance(tool_impl_id, tool_version, code_sha256_prefix)
      (13) presence_and_absence_state: (EraTag, LabelAbsentReason)
    """

    # 13 canonical attributes
    asset_uid: int
    market_id: MarketId
    horizon_id: HorizonId
    scalar_unit: ScalarUnit
    return_kind: ReturnKind
    execution_clock: ExecutionClock
    quantile_level_ppm: int
    decision_ts_ns: int
    vintage_and_arrival_ts_ns: tuple[int, int | None]
    label_window_ns: tuple[int, int, int]
    expires_at_ts_ns: int
    tool_provenance: ToolProvenance
    presence_and_absence_state: tuple[EraTag, LabelAbsentReason]

    # Associated scalar value & execution mode
    value_fp64: float = 0.0
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    schema_version: str = TYPED_SCALAR_SCHEMA_VERSION
    allow_pre_1926: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_pre_1926) is not bool:
            raise TypeError(
                f"allow_pre_1926 must be strict bool, got {type(self.allow_pre_1926).__name__}"
            )
        if self.schema_version != TYPED_SCALAR_SCHEMA_VERSION:
            raise SemanticMismatchError(
                f"unsupported schema_version={self.schema_version!r}; "
                f"expected {TYPED_SCALAR_SCHEMA_VERSION!r}"
            )
        # (1) asset_uid
        if isinstance(self.asset_uid, bool) or not isinstance(self.asset_uid, int):
            raise TypeError("asset_uid must be int")
        if self.asset_uid != PADDING_ASSET_UID and not (0 <= self.asset_uid <= 0x3FFFFFFFFFFFFFFF):
            raise ValueError(
                f"asset_uid={_fmt_safe_int(self.asset_uid)} out of [0, 2^62-1] (or -1 padding)"
            )

        # (2)-(6) closed enums
        if not isinstance(self.market_id, MarketId):
            raise TypeError(f"market_id must be MarketId, got {type(self.market_id).__name__}")
        if not isinstance(self.horizon_id, HorizonId):
            raise TypeError(f"horizon_id must be HorizonId, got {type(self.horizon_id).__name__}")
        if not isinstance(self.scalar_unit, ScalarUnit):
            raise TypeError(
                f"scalar_unit must be ScalarUnit, got {type(self.scalar_unit).__name__}"
            )
        if not isinstance(self.return_kind, ReturnKind):
            raise TypeError(
                f"return_kind must be ReturnKind, got {type(self.return_kind).__name__}"
            )
        if not isinstance(self.execution_clock, ExecutionClock):
            raise TypeError(
                f"execution_clock must be ExecutionClock, got {type(self.execution_clock).__name__}"
            )
        if not isinstance(self.data_mode, DataMode):
            raise TypeError(f"data_mode must be DataMode, got {type(self.data_mode).__name__}")

        # (7) quantile_level_ppm
        if isinstance(self.quantile_level_ppm, bool) or not isinstance(
            self.quantile_level_ppm, int
        ):
            raise TypeError("quantile_level_ppm must be int")
        if self.quantile_level_ppm != -1 and not (1 <= self.quantile_level_ppm <= 999_999):
            raise ValueError(
                f"quantile_level_ppm must be -1 (point) or in [1, 999999], "
                f"got {_fmt_safe_int(self.quantile_level_ppm)}"
            )

        # (8) decision_ts_ns
        dec = assert_utc_ns_int64(self.decision_ts_ns, "decision_ts_ns", data_mode=self.data_mode)

        # (9) vintage_and_arrival_ts_ns
        if (
            not isinstance(self.vintage_and_arrival_ts_ns, tuple)
            or len(self.vintage_and_arrival_ts_ns) != 2
        ):
            raise TypeError("vintage_and_arrival_ts_ns must be (public_avail_ns, arrival_opt_ns)")
        pub_ns, arr_ns = self.vintage_and_arrival_ts_ns
        pub_ns = assert_utc_ns_int64(
            pub_ns,
            "public_available_ts_ns",
            data_mode=self.data_mode,
            allow_pre_1926=self.allow_pre_1926,
        )
        if pub_ns > dec:
            raise SemanticMismatchError(
                f"PIT violation: public_available_ts_ns ({pub_ns}) > decision_ts_ns ({dec})"
            )
        if arr_ns is not None:
            arr_ns = assert_utc_ns_int64(
                arr_ns,
                "historical_arrival_ts_ns",
                data_mode=self.data_mode,
                allow_pre_1926=self.allow_pre_1926,
            )
            if arr_ns < pub_ns:
                raise SemanticMismatchError(
                    f"arrival_ts_ns ({arr_ns}) < public_available_ts_ns ({pub_ns})"
                )
            if arr_ns > dec:
                raise SemanticMismatchError(
                    f"PIT violation: historical_arrival_ts_ns ({arr_ns}) > decision_ts_ns ({dec})"
                )

        # (10) label_window_ns
        if not isinstance(self.label_window_ns, tuple) or len(self.label_window_ns) != 3:
            raise TypeError(
                "label_window_ns must be "
                "(label_start_ts_ns, label_end_ts_ns, expected_matured_at_ts_ns)"
            )
        l_start, l_end, l_mat = (
            assert_utc_ns_int64(
                self.label_window_ns[0], "label_start_ts_ns", data_mode=self.data_mode
            ),
            assert_utc_ns_int64(
                self.label_window_ns[1], "label_end_ts_ns", data_mode=self.data_mode
            ),
            assert_utc_ns_int64(
                self.label_window_ns[2], "expected_matured_at_ts_ns", data_mode=self.data_mode
            ),
        )
        if not (dec <= l_start < l_end <= l_mat):
            raise SemanticMismatchError(
                f"invalid label_window_ns ordering: decision={dec}, start={l_start}, "
                f"end={l_end}, expected_matured={l_mat}"
            )

        # (11) expires_at_ts_ns
        exp = assert_utc_ns_int64(self.expires_at_ts_ns, "expires_at_ts_ns")
        if exp < dec:
            raise SemanticMismatchError(f"expires_at_ts_ns ({exp}) < decision_ts_ns ({dec})")

        # (12) tool_provenance
        if not isinstance(self.tool_provenance, ToolProvenance):
            raise TypeError(
                f"tool_provenance must be ToolProvenance, got {type(self.tool_provenance).__name__}"
            )

        # (13) presence_and_absence_state
        if (
            not isinstance(self.presence_and_absence_state, tuple)
            or len(self.presence_and_absence_state) != 2
        ):
            raise TypeError("presence_and_absence_state must be (EraTag, LabelAbsentReason)")
        presence, reason = self.presence_and_absence_state
        if not isinstance(presence, EraTag) or not isinstance(reason, LabelAbsentReason):
            raise TypeError("presence_and_absence_state must contain (EraTag, LabelAbsentReason)")
        if self.asset_uid == PADDING_ASSET_UID and presence != EraTag.ERA_ABSENT:
            raise SemanticMismatchError(
                "asset_uid == -1 (padding) requires presence == EraTag.ERA_ABSENT"
            )
        if presence == EraTag.ERA_ABSENT and reason == LabelAbsentReason.OK:
            raise SemanticMismatchError(
                "presence == ERA_ABSENT cannot pair with absent_reason == OK"
            )

        # Value finiteness: active fields MUST reject NaN / ±Inf!
        if isinstance(self.value_fp64, bool) or not isinstance(self.value_fp64, (int, float)):
            raise TypeError(f"value_fp64 must be float, got {type(self.value_fp64).__name__}")
        try:
            val = float(self.value_fp64)
        except OverflowError:
            raise SemanticMismatchError(
                f"TypedScalarField rejects overflowing value_fp64={_fmt_safe_int(self.value_fp64)}"
            ) from None
        if reason == LabelAbsentReason.OK and presence != EraTag.ERA_ABSENT:
            if not math.isfinite(val):
                raise SemanticMismatchError(
                    f"active TypedScalarField rejects non-finite value_fp64={val!r}"
                )
        elif math.isinf(val):
            raise SemanticMismatchError(f"TypedScalarField rejects ±Inf value_fp64={val!r}")

    @property
    def is_active(self) -> bool:
        presence, reason = self.presence_and_absence_state
        return presence != EraTag.ERA_ABSENT and reason == LabelAbsentReason.OK

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TypedScalarField):
            return NotImplemented
        if (
            self.attribute_tuple() != other.attribute_tuple()
            or self.data_mode != other.data_mode
            or self.schema_version != other.schema_version
        ):
            return False
        a = float(self.value_fp64)
        b = float(other.value_fp64)
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b

    def __hash__(self) -> int:
        val_key: float | str = (
            "NAN" if math.isnan(float(self.value_fp64)) else float(self.value_fp64)
        )
        return hash((self.attribute_tuple(), val_key, self.data_mode, self.schema_version))

    def attribute_tuple(self) -> tuple[Any, ...]:
        """Return all 13 canonical attributes in specification order."""
        return (
            self.asset_uid,
            self.market_id,
            self.horizon_id,
            self.scalar_unit,
            self.return_kind,
            self.execution_clock,
            self.quantile_level_ppm,
            self.decision_ts_ns,
            self.vintage_and_arrival_ts_ns,
            self.label_window_ns,
            self.expires_at_ts_ns,
            self.tool_provenance,
            self.presence_and_absence_state,
        )

    def assert_matches_slot(
        self,
        expected: TypedScalarSlotSpec,
        *,
        expected_asset_uid: int | None = None,
        now_ts_ns: int | None = None,
    ) -> None:
        """Fail-closed 13-attribute semantic slot verification (§12.7 #3)."""
        if expected_asset_uid is not None:
            if not is_strict_int(expected_asset_uid):
                raise TypeError(
                    "expected_asset_uid must be strict int, "
                    f"got {type(expected_asset_uid).__name__}"
                )
            if self.asset_uid != int(expected_asset_uid):
                raise SemanticMismatchError(
                    f"asset_uid mismatch: got {self.asset_uid}, "
                    f"expected {_fmt_safe_int(expected_asset_uid)}"
                )
        if self.market_id != expected.market_id:
            raise SemanticMismatchError(
                f"market_id mismatch: got {self.market_id.name}, expected {expected.market_id.name}"
            )
        if self.horizon_id != expected.horizon_id:
            raise SemanticMismatchError(
                f"horizon_id mismatch: got {self.horizon_id.name}, "
                f"expected {expected.horizon_id.name}"
            )
        if self.scalar_unit != expected.scalar_unit:
            raise SemanticMismatchError(
                f"scalar_unit mismatch: got {self.scalar_unit.name}, "
                f"expected {expected.scalar_unit.name}"
            )
        if self.return_kind != expected.return_kind:
            raise SemanticMismatchError(
                f"return_kind mismatch: got {self.return_kind.name}, "
                f"expected {expected.return_kind.name}"
            )
        if self.execution_clock != expected.execution_clock:
            raise SemanticMismatchError(
                f"execution_clock mismatch: got {self.execution_clock.name}, "
                f"expected {expected.execution_clock.name}"
            )
        if not is_strict_int(expected.quantile_level_ppm):
            raise TypeError(
                "expected.quantile_level_ppm must be strict int, "
                f"got {type(expected.quantile_level_ppm).__name__}"
            )
        if self.quantile_level_ppm != int(expected.quantile_level_ppm):
            raise SemanticMismatchError(
                f"quantile_level_ppm mismatch: got {self.quantile_level_ppm}, "
                f"expected {_fmt_safe_int(expected.quantile_level_ppm)}"
            )
        if expected.allowed_tool_ids is not None and (
            self.tool_provenance.tool_impl_id not in expected.allowed_tool_ids
        ):
            raise SemanticMismatchError(
                f"tool_impl_id {self.tool_provenance.tool_impl_id!r} not in allowed set"
            )
        if expected.require_fresh_or_stale and not self.is_active:
            raise SemanticMismatchError(
                f"slot requires active scalar, got state={self.presence_and_absence_state}"
            )
        if now_ts_ns is not None:
            now_i = assert_utc_ns_int64(now_ts_ns, "now_ts_ns")
            if now_i > self.expires_at_ts_ns:
                raise SemanticMismatchError(
                    f"scalar expired: now_ts_ns ({now_i}) > "
                    f"expires_at_ts_ns ({self.expires_at_ts_ns})"
                )


class TypedScalarRegistry:
    """Registry of named semantic slots enforcing fail-closed TypedScalarField contracts."""

    def __init__(self) -> None:
        self._slots: dict[str, TypedScalarSlotSpec] = {}

    def register_slot(self, slot_name: str, spec: TypedScalarSlotSpec) -> None:
        if not isinstance(slot_name, str):
            raise TypeError(f"slot_name must be str, got {type(slot_name).__name__}")
        key = slot_name.strip()
        if not key:
            raise ValueError("slot_name must be non-empty")
        existing = self._slots.get(key)
        if existing is not None and existing != spec:
            raise ValueError(f"conflicting slot spec for {key!r}")
        self._slots[key] = spec

    def get_slot(self, slot_name: str) -> TypedScalarSlotSpec:
        if not isinstance(slot_name, str):
            raise TypeError(f"slot_name must be str, got {type(slot_name).__name__}")
        key = slot_name.strip()
        return self._slots[key]

    def validate(
        self,
        slot_name: str,
        field: TypedScalarField,
        *,
        expected_asset_uid: int | None = None,
        now_ts_ns: int | None = None,
    ) -> None:
        spec = self.get_slot(slot_name)
        field.assert_matches_slot(spec, expected_asset_uid=expected_asset_uid, now_ts_ns=now_ts_ns)

    def list_slots(self) -> tuple[str, ...]:
        return tuple(sorted(self._slots))
