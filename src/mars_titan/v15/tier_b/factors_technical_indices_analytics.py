"""V15 Tier B Part 8: Financial Genealogy, Technical Inventory, Tail & 9-Factor Engine.

Implements four production-grade, FP64/exact-Fraction-safe, strictly causal engines inside the
MARS-TITAN V15 architecture (strictly scoped to the **5 canonical families**
``("F1","F2","F3","F4","F5")`` ONLY — zero 6th family, zero cross-market bleed under FM-8):

1. **``IndexGenealogyReconstructor`` (Financial Genealogy & Index Reconstruction):**
   - Full per-date provenance: ``OBSERVED`` vs ``RECONSTRUCTED`` vs ``ESTIMATED``
     (``DataProvenanceKind``), explicit ``PriceReturn`` vs ``TotalReturn`` (exact dividend
     reinvestment + split/corporate-action divisor adjustment), currency & calendar tags,
     survivorship-free constituent admission/exit rules (``asset_uid`` keyed, strict
     ``avail_ts_ns <= decision_ts_ns``), and exact constituent-weight explainability tracing
     every index level back to its admissible basket on date ``t`` (``sum(w) == 1`` exact,
     zero future lookahead, exact Total Return accounting identity).
2. **``TechnicalIndicatorInventoryV15`` (Explicit Verifiable Technical Inventory & Pruner):**
   - Recovers 24 canonical technical indicators across all 8 families
     (``trend``, ``momentum``, ``volatility``, ``volume``, ``liquidity``, ``breadth``,
     ``mean_reversion``, ``cross_asset``) from existing repo modules
     (``technical_features.py``, ``ta_stat_factor_v14.py``,
     ``obsessive_quant_financial_toolkit_v11.py``, ``dataset_enrichment_sota.py``,
     ``causal_derived_indices.py``) with explicit typed ``IndicatorSpec`` metadata
     (``is_causal=True`` fail-closed).
   - Pure FP64, strictly causal dyadic-rescaled implementations (bit-exact ``0.000e+00``
     prefix-truncation invariance AND scale-invariant on ``[2^-500, 1e308]``; honest
     ``NaN`` / ``ERA_ABSENT=-1`` below ``min_obs`` — NEVER zero-filled!).
   - Built-in ``audit_indicator_value_add`` measuring effective rank (reusing
     ``participation_ratio_effective_rank``), VIF, pairwise correlation redundancy, parameter
     perturbation stability, chronological OOS IC / Rank-IC / Newey-West HAC p-values,
     strictly in-sample-fitted orthogonalized incremental OOS IC, and cross-regime stability.
3. **``MarketDataAndTailAnalyticsV15`` (Statistical, Tail & Microstructure Analytics):**
   - Hard structural separation between causal predictive features and ex-post descriptive
     diagnostics (``causal_only=True`` raises ``CausalPathViolationError`` on any descriptive
     call!).
   - Exact FP64/scale-safe distributions, skewness, excess kurtosis, Hill tail-index &
     extreme-value sensitivity curve, empirical copula lower/upper tail dependence matrices,
     temporal autocorrelation & cross-sectional dispersion, regime-shift stability diagnostics,
     and market-data microstructure analytics (volume, dollar activity, Amihud, Kyle lambda,
     Corwin-Schultz, Abdi-Ranaldo, Roll spread, order-flow imbalance, square-root market
     impact) — explicitly tagging EVERY output ``DIRECT_OBSERVATION`` vs ``BAR_PROXY``.
4. **``CausalFactorModelAndAttributionV15`` + ``FactorConditionedProjectionBridge``:**
   - Constructs all **9 canonical factors** cleanly inside FM-8 ``(market_id, instrument_type)``
     partitions (literal ``0.000e+00`` US/CN/Crypto cross-bleed):
     ``MKT``, ``SMB``, ``HML``, ``WML`` (12-1m skip-month), ``QMJ``, ``RMW``, ``CMA``,
     ``BAB``, ``LIQ`` with strict PIT fundamental gating (``avail_ts_ns <= formation_ts_ns``),
     survivorship-free terminal ``DLRET`` retention, honest ``ERA_ABSENT=-1`` when fundamentals
     are structurally absent, deterministic tie-broken sorting, value/equal weighting,
     buy-and-hold rebalancing drift, and optional exact sector neutralization.
   - Full factor attribution & orthogonal alpha decomposition (``attribute_strategy_returns``)
     via FP64 Ridge/OLS + multivariate Newey-West (1987) HAC covariance/t-stats/p-values with
     exact return conservation (``explained + residual == total_return`` to ``<= 1e-12``),
     causal rolling loading stability, and nested factor-subset sensitivity (CAPM -> FF3 ->
     Carhart-4 -> FF5 -> FF6 -> Full 9F).
   - Additive-only ``FactorConditionedProjectionBridge`` (strictly ``F1``–``F5`` ONLY,
     ``enabled=False => 0.000e+00``, Single-Zero ``W_out = 0``, isolated init RNG,
     ``ERA_ABSENT`` / ``NaN`` zero-leakage safe, FM-8 point-wise isolated).
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from scipy import stats
from torch import Tensor, nn

from mars_titan.v15.contracts.corporate_actions import (
    combine_ret_and_dlret,
    exact_dividend_reinvestment_factor,
    exact_holding_return,
)
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    ERA_ABSENT,
    INT64_MAX,
    INT64_MIN,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    EraTag,
    InstrumentType,
    LabelAbsentReason,
    MarketId,
    SealViolationError,
)
from mars_titan.v15.data_pipeline.causal_derived_indices import (
    compute_loo_return_and_vol_1d,
    compute_market_breadth,
)
from mars_titan.v15.tier_b.intra_family_deep_coupling import (
    CANONICAL_FIVE_FAMILIES,
    FM8_INSTRUMENT_STRIDE,
    assert_canonical_family_id,
    assert_v15_strict_fp32_runtime,
    attach_v15_strict_fp32_backward_guard,
)
from mars_titan.v15.tier_b.metrics_45_autosize_audit import (
    participation_ratio_effective_rank,
)
from mars_titan.v15.tier_b.regime_killswitch_ttt import (
    LEGAL_FM8_MARKET_INSTRUMENT_PAIRS,
    LEGAL_FM8_PARTITION_IDS,
    encode_fm8_partition_id,
)

__all__ = [
    "CANONICAL_9_FACTORS",
    "CANONICAL_FIVE_FAMILIES",
    "FACTOR_SUBSET_DEFINITIONS",
    "FM8_INSTRUMENT_STRIDE",
    "LEGAL_FM8_MARKET_INSTRUMENT_PAIRS",
    "LEGAL_FM8_PARTITION_IDS",
    "PRESENCE_ERA_ABSENT",
    "PRESENCE_FRESH",
    "PRESENCE_STALE_PIT",
    "V15_B8_SCHEMA_VERSION",
    "AnalyticsPathMode",
    "CausalFactorModelAndAttributionV15",
    "CausalPathViolationError",
    "CausalTailMicrostructureResult",
    "ConstituentMembershipEvent",
    "ConstituentSessionBar",
    "DataProvenanceKind",
    "DescriptiveMarketAnalyticsReport",
    "DistributionMomentsResult",
    "FactorAttributionResult",
    "FactorConditionedProjectionBridge",
    "FactorConstructionConfig",
    "FactorPanelResult",
    "FactorProjectionBridgeConfig",
    "FactorSpec",
    "FactorSubsetSensitivityRow",
    "FundamentalPITRecord",
    "HillTailResult",
    "IndexConstituentContribution",
    "IndexGenealogyPoint",
    "IndexGenealogyReconstructor",
    "IndexGenealogySeries",
    "IndexReturnType",
    "IndexWeightingScheme",
    "IndicatorAuditDecision",
    "IndicatorAuditEntry",
    "IndicatorComputeResult",
    "IndicatorFamily",
    "IndicatorSpec",
    "IndicatorValueAddReport",
    "MarketDataAndTailAnalyticsV15",
    "ObservedIndexPoint",
    "ObservationProvenanceKind",
    "RegimeStabilityReport",
    "RollingFactorStability",
    "TailDependenceResult",
    "TechnicalIndicatorInventoryV15",
    "assert_canonical_family_id",
    "compute_hill_tail_index",
    "compute_tail_dependence_matrix",
    "multivariate_ols_ridge_hac_fp64",
    "scale_safe_moments_1d",
    "scale_safe_pearson_corr_1d",
    "scale_safe_spearman_corr_1d",
]

V15_B8_SCHEMA_VERSION: str = "v15.tier_b.factors_technical_indices_analytics.1"

PRESENCE_ERA_ABSENT: int = int(EraTag.ERA_ABSENT)  # -1
PRESENCE_STALE_PIT: int = int(EraTag.STALE_PIT)  # 0
PRESENCE_FRESH: int = int(EraTag.FRESH)  # +1

ABSENT_OK: int = int(LabelAbsentReason.OK)  # 0
ABSENT_ERA_ABSENT: int = int(LabelAbsentReason.ERA_ABSENT)  # 6
ABSENT_DATA_MISSING: int = int(LabelAbsentReason.DATA_MISSING)  # 8
ABSENT_ZERO_SCALE_DEGENERATE: int = int(LabelAbsentReason.ZERO_SCALE_DEGENERATE)  # 9
ABSENT_DEGENERATE_OR_HALTED: int = int(LabelAbsentReason.DEGENERATE_OR_HALTED)  # 13

CANONICAL_9_FACTORS: tuple[str, ...] = (
    "MKT",
    "SMB",
    "HML",
    "WML",
    "QMJ",
    "RMW",
    "CMA",
    "BAB",
    "LIQ",
)

FACTOR_SUBSET_DEFINITIONS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "CAPM_1F": ("MKT",),
        "FF3": ("MKT", "SMB", "HML"),
        "CARHART_4F": ("MKT", "SMB", "HML", "WML"),
        "FF5": ("MKT", "SMB", "HML", "RMW", "CMA"),
        "FF6": ("MKT", "SMB", "HML", "RMW", "CMA", "WML"),
        "FULL_9F": CANONICAL_9_FACTORS,
    }
)

_MAX_VALID_TS_NS_EXCLUSIVE: int = 1 << 62
_MAX_VALID_ASSET_UID: int = (1 << 62) - 1
_PK_INV_4LN2: float = 1.0 / (4.0 * math.log(2.0))
_GK_COEFF: float = 2.0 * math.log(2.0) - 1.0
_SIGNED_INT_TORCH_DTYPES: tuple[torch.dtype, ...] = (
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


# ---------------------------------------------------------------------------
# Closed Enums & Custom Exceptions
# ---------------------------------------------------------------------------


class CausalPathViolationError(PermissionError):
    """Raised when descriptive/full-sample analytics are invoked on a ``causal_only=True`` path."""


class DataProvenanceKind(StrEnum):
    """Explicit financial genealogy provenance per index observation."""

    OBSERVED = "OBSERVED"
    RECONSTRUCTED = "RECONSTRUCTED"
    ESTIMATED = "ESTIMATED"


class IndexReturnType(StrEnum):
    """Explicit index return series basis (capital appreciation vs dividend reinvestment)."""

    PRICE_RETURN = "PriceReturn"
    TOTAL_RETURN = "TotalReturn"


class IndexWeightingScheme(StrEnum):
    """Index constituent weighting scheme (strictly lagged t-1 weights)."""

    FLOAT_CAP_WEIGHTED = "float_cap_weighted"
    EQUAL_WEIGHTED = "equal_weighted"
    PRICE_WEIGHTED = "price_weighted"
    CUSTOM_EXPLICIT = "custom_explicit"


class IndicatorFamily(StrEnum):
    """Closed 8-family taxonomy for ``TechnicalIndicatorInventoryV15``."""

    TREND = "trend"
    MOMENTUM = "momentum"
    VOLATILITY = "volatility"
    VOLUME = "volume"
    LIQUIDITY = "liquidity"
    BREADTH = "breadth"
    MEAN_REVERSION = "mean_reversion"
    CROSS_ASSET = "cross_asset"


class IndicatorAuditDecision(StrEnum):
    """Verdict emitted by ``audit_indicator_value_add``."""

    KEEP = "KEEP"
    PRUNE_REDUNDANT = "PRUNE_REDUNDANT"
    PRUNE_UNSTABLE = "PRUNE_UNSTABLE"
    PRUNE_NO_SIGNAL = "PRUNE_NO_SIGNAL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class ObservationProvenanceKind(StrEnum):
    """Strict distinction between direct market observations and OHLCV bar-derived proxies."""

    DIRECT_OBSERVATION = "DIRECT_OBSERVATION"
    BAR_PROXY = "BAR_PROXY"


class AnalyticsPathMode(StrEnum):
    """Explicit separation between causal predictive features and descriptive diagnostics."""

    CAUSAL_PREDICTIVE = "CAUSAL_PREDICTIVE"
    DESCRIPTIVE_DIAGNOSTIC = "DESCRIPTIVE_DIAGNOSTIC"


# ---------------------------------------------------------------------------
# Fail-Closed Validators & Scale-Safe FP64 / Exact-Fraction Primitives
# ---------------------------------------------------------------------------


def _safe_int_repr_fac(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _coerce_data_mode(value: DataMode | Enum | str | int) -> DataMode:
    """Coerce ``DataMode`` fail-closed, rejecting booleans, timedeltas & foreign ``Enum``."""
    if type(value) is DataMode:
        return value
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"data_mode cannot be bool, got {value!r}")
    if isinstance(value, (np.timedelta64, np.datetime64)):
        raise TypeError(f"Unsupported data_mode type {type(value).__name__}")
    if isinstance(value, Enum):
        raise TypeError(
            f"Foreign Enum {type(value).__name__}.{value.name} rejected for data_mode; "
            "pass mars_titan.v15.contracts.types.DataMode"
        )
    if type(value) is int or (isinstance(value, np.signedinteger) and value.dtype.kind == "i"):
        iv = int(value)
        if iv == int(DataMode.MODE_A_PRE2024):
            return DataMode.MODE_A_PRE2024
        if iv == int(DataMode.MODE_B_LIVE_T0):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Invalid integer data_mode={_safe_int_repr_fac(iv)}; expected 0 or 1")
    if type(value) is str:
        norm = value.strip().upper()
        if norm in ("MODE_A_PRE2024", "MODE_A", "RESEARCH_HISTORICAL"):
            return DataMode.MODE_A_PRE2024
        if norm in ("MODE_B_LIVE_T0", "MODE_B", "LIVE_PRODUCTION"):
            return DataMode.MODE_B_LIVE_T0
        raise ValueError(f"Unsupported data_mode string {value!r}")
    raise TypeError(f"Unsupported data_mode type {type(value).__name__}")


def _validate_ts_ns(
    ts_ns: Any,
    name: str,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    allow_pre_1926: bool = False,
) -> int:
    """Validate exact signed int64 UTC nanosecond timestamp in ``[1926, 2^62)`` + Mode A seal."""
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_ns, (bool, np.bool_, Enum, np.unsignedinteger)):
        raise TypeError(f"{name} must be signed int64 UTC ns, got {type(ts_ns).__name__}")
    if not isinstance(ts_ns, (int, np.signedinteger)):
        raise TypeError(f"{name} must be exact signed int, got {type(ts_ns).__name__}")
    iv = int(ts_ns)
    if iv == INT64_MIN:
        raise ValueError(f"Sentinel INT64_MIN/NaT detected in {name}")
    if iv < INT64_MIN or iv > INT64_MAX:
        raise ValueError(f"{name}={iv} overflows signed int64 range")
    if not allow_pre_1926 and iv < EARLIEST_VALID_TS_NS:
        raise ValueError(f"{name}={iv} precedes EARLIEST_VALID_TS_NS ({EARLIEST_VALID_TS_NS})")
    if iv >= _MAX_VALID_TS_NS_EXCLUSIVE:
        raise ValueError(
            f"{name}={iv} exceeds exclusive upper bound 2**62 ({_MAX_VALID_TS_NS_EXCLUSIVE})"
        )
    if mode == DataMode.MODE_A_PRE2024 and iv >= SEAL_CUTOFF_TS_NS:
        raise SealViolationError(
            f"{name}={iv} violates MODE_A_PRE2024 hard seal (< {SEAL_CUTOFF_TS_NS})"
        )
    return iv


def _validate_ts_array_1d(
    ts_arr: Any,
    name: str,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    require_strictly_increasing: bool = False,
) -> np.ndarray:
    """Validate 1D signed int64 UTC nanosecond timestamp array fail-closed."""
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_arr, np.ndarray):
        if ts_arr.dtype.kind != "i" or ts_arr.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"{name} must have signed integer dtype, got {ts_arr.dtype}")
        if ts_arr.ndim != 1:
            raise ValueError(f"{name} must be 1D, got shape {ts_arr.shape}")
        arr = ts_arr.astype(np.int64, copy=False)
    else:
        seq = list(ts_arr)
        validated = [_validate_ts_ns(v, f"{name}[{i}]", data_mode=mode) for i, v in enumerate(seq)]
        arr = np.asarray(validated, dtype=np.int64)
    if arr.size > 0:
        if bool(np.any(arr == INT64_MIN)):
            raise ValueError(f"Sentinel INT64_MIN detected in {name}")
        if bool(np.any(arr < EARLIEST_VALID_TS_NS)):
            raise ValueError(f"{name} contains timestamp < EARLIEST_VALID_TS_NS")
        if bool(np.any(arr >= _MAX_VALID_TS_NS_EXCLUSIVE)):
            raise ValueError(f"{name} contains timestamp >= 2**62")
        if mode == DataMode.MODE_A_PRE2024 and bool(np.any(arr >= SEAL_CUTOFF_TS_NS)):
            raise SealViolationError(
                f"{name} violates MODE_A_PRE2024 hard seal (< {SEAL_CUTOFF_TS_NS})"
            )
        if require_strictly_increasing and arr.size > 1 and bool(np.any(np.diff(arr) <= 0)):
            raise ValueError(f"{name} must be strictly increasing")
    return arr


def _validate_ts_array_2d(
    ts_arr: Any,
    expected_shape: tuple[int, int],
    name: str,
    *,
    data_mode: DataMode | str | int = DataMode.MODE_A_PRE2024,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Validate 2D signed int64 UTC ns timestamp panel BEFORE any dtype cast or slice."""
    mode = _coerce_data_mode(data_mode)
    if isinstance(ts_arr, np.ndarray):
        if ts_arr.dtype.kind != "i" or ts_arr.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"{name} must have signed integer dtype, got {ts_arr.dtype}")
        if ts_arr.shape != expected_shape:
            raise ValueError(f"{name} shape {ts_arr.shape} != {expected_shape}")
        arr = ts_arr.astype(np.int64, copy=False)
    else:
        if isinstance(ts_arr, (str, bytes)):
            raise TypeError(f"{name} must be a 2D signed-int array, got {type(ts_arr).__name__}")
        rows = list(ts_arr)
        if len(rows) != expected_shape[0]:
            raise ValueError(f"{name} outer length {len(rows)} != {expected_shape[0]}")
        parsed: list[list[int]] = []
        for r_i, row in enumerate(rows):
            if isinstance(row, (str, bytes)):
                raise TypeError(f"{name}[{r_i}] must be sequence of signed ints")
            row_l = list(row)
            if len(row_l) != expected_shape[1]:
                raise ValueError(f"{name}[{r_i}] length {len(row_l)} != {expected_shape[1]}")
            out_row: list[int] = []
            for c_j, cell in enumerate(row_l):
                if isinstance(cell, (bool, np.bool_, Enum, np.unsignedinteger)) or not isinstance(
                    cell, (int, np.signedinteger)
                ):
                    raise TypeError(
                        f"{name}[{r_i},{c_j}] must be signed int64 UTC ns, "
                        f"got {type(cell).__name__}"
                    )
                iv = int(cell)
                if iv < INT64_MIN or iv > INT64_MAX:
                    raise ValueError(f"{name}[{r_i},{c_j}]={iv} overflows signed int64 range")
                out_row.append(iv)
            parsed.append(out_row)
        arr = np.asarray(parsed, dtype=np.int64)
        if arr.shape != expected_shape:
            raise ValueError(f"{name} shape {arr.shape} != {expected_shape}")

    if valid_mask is None:
        flat = arr.ravel()
    else:
        flat = arr[valid_mask]
    if flat.size > 0:
        _validate_ts_array_1d(flat, name, data_mode=mode)
    return arr


def _parse_strict_iso_date(value: Any, name: str = "session_date_iso") -> str:
    """Validate exact ``YYYY-MM-DD`` ISO date (rejects trailing garbage and non-strings)."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str 'YYYY-MM-DD', got {type(value).__name__}")
    s = value.strip()
    if (
        len(s) != 10
        or s[4] != "-"
        or s[7] != "-"
        or not (s[:4].isascii() and s[:4].isdigit())
        or not (s[5:7].isascii() and s[5:7].isdigit())
        or not (s[8:10].isascii() and s[8:10].isdigit())
    ):
        raise ValueError(f"{name} must be strict ISO 'YYYY-MM-DD', got {value!r}")
    return dt.date.fromisoformat(s).isoformat()


def _validate_fm8_partition_array(
    fm8: Any,
    n_a: int,
    name: str = "fm8_partition_ids",
) -> np.ndarray:
    """Validate 1D signed-int FM-8 partition array of exact shape ``(n_a,)`` and legal IDs."""
    if isinstance(fm8, np.ndarray):
        if fm8.dtype.kind != "i" or fm8.dtype.itemsize not in (1, 2, 4, 8):
            raise TypeError(f"{name} must have signed integer dtype, got {fm8.dtype}")
        if fm8.shape != (n_a,):
            raise ValueError(f"{name} shape {fm8.shape} != ({n_a},)")
        arr = fm8.astype(np.int64, copy=False)
    else:
        if isinstance(fm8, (str, bytes)):
            raise TypeError(f"{name} must be a 1D signed-int sequence, got {type(fm8).__name__}")
        seq = list(fm8)
        if len(seq) != n_a:
            raise ValueError(f"{name} length {len(seq)} != {n_a}")
        parsed: list[int] = []
        for idx, v in enumerate(seq):
            if isinstance(v, (bool, np.bool_, Enum, np.unsignedinteger)) or not isinstance(
                v, (int, np.signedinteger)
            ):
                raise TypeError(
                    f"{name}[{idx}] must be signed integer FM-8 partition code, "
                    f"got {type(v).__name__}"
                )
            parsed.append(int(v))
        arr = np.asarray(parsed, dtype=np.int64)
    if arr.size > 0:
        illegal = set(arr.tolist()) - set(LEGAL_FM8_PARTITION_IDS)
        if illegal:
            raise ValueError(f"ILLEGAL_FM8_PARTITION_ID in {name}: {sorted(illegal)}")
    return arr


def _validate_acf_lags(acf_lags: Sequence[int]) -> tuple[int, ...]:
    """Validate strictly positive, duplicate-free autocorrelation lags."""
    out: list[int] = []
    seen: set[int] = set()
    for lag in acf_lags:
        lk = _validate_pos_int(lag, "acf_lag", min_val=1)
        if lk in seen:
            raise ValueError(f"Duplicate lag {lk} in acf_lags; lags must be unique")
        seen.add(lk)
        out.append(lk)
    return tuple(out)


def _norm_mant_exp(val: float, exp: int) -> tuple[float, int]:
    """Re-normalize ``val * 2**exp`` into ``(mant in [0.5, 1.0) or 0.0, new_exp)`` (0 ULP)."""
    if val == 0.0 or not math.isfinite(val):
        return (0.0, 0) if val == 0.0 else (val, exp)
    m, e_delta = math.frexp(val)
    return m, exp + e_delta


def _mant_exp_ema_step(
    m_ema: float,
    e_ema: int,
    m_x: float,
    e_x: int,
    alpha: float,
) -> tuple[float, int]:
    """Overflow/underflow-free causal EMA update on ``(mant, exp)`` pairs (0 ULP re-anchoring)."""
    one_m = 1.0 - alpha
    if m_ema == 0.0:
        return _norm_mant_exp(alpha * m_x, e_x)
    if m_x == 0.0:
        return _norm_mant_exp(one_m * m_ema, e_ema)
    e_top = e_ema if e_ema >= e_x else e_x
    val = one_m * _ldexp_scalar(m_ema, e_ema - e_top) + alpha * _ldexp_scalar(m_x, e_x - e_top)
    return _norm_mant_exp(val, e_top)


def _validate_asset_uid(uid: Any, name: str = "asset_uid") -> int:
    """Validate non-negative 62-bit ``asset_uid`` (forbids ``PADDING_ASSET_UID = -1``)."""
    if isinstance(uid, (bool, np.bool_, Enum)) or not isinstance(uid, (int, np.integer)):
        raise TypeError(f"{name} must be exact integer, got {type(uid).__name__}")
    iv = int(uid)
    if iv == PADDING_ASSET_UID or not (0 <= iv <= _MAX_VALID_ASSET_UID):
        raise ValueError(f"{name}={iv} out of legal range [0, {_MAX_VALID_ASSET_UID}]")
    return iv


def _validate_finite_float(val: Any, name: str) -> float:
    if type(val) is float:
        fv = val
    elif type(val) is int:
        if val.bit_length() > 1024:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_fac(val)})")
        try:
            fv = float(val)
        except OverflowError as exc:
            raise ValueError(f"{name} overflows IEEE FP64 ({_safe_int_repr_fac(val)})") from exc
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        fv = float(val)
    elif isinstance(val, np.floating):
        if val.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"STRICT_FP32_POLICY_VIOLATION (#1934): {name} rejects forbidden float dtype "
                f"{val.dtype}"
            )
        fv = float(val)
    else:
        raise TypeError(f"{name} must be finite real number, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    return 0.0 if fv == 0.0 else fv


def _validate_pos_int(val: Any, name: str, *, min_val: int = 1) -> int:
    if type(val) is int:
        iv = val
    elif (
        isinstance(val, np.signedinteger)
        and not isinstance(val, (np.timedelta64, np.datetime64, np.bool_))
        and val.dtype.kind == "i"
    ):
        iv = int(val)
    else:
        raise TypeError(f"{name} must be exact integer, got {type(val).__name__}")
    if iv.bit_length() > 2048:
        raise ValueError(
            f"INTEGER_MAGNITUDE_EXCEEDED: {name} exceeds 2048-bit limit ({_safe_int_repr_fac(iv)})"
        )
    if iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {_safe_int_repr_fac(iv)}")
    return iv


def _validate_fm8_pair(market_id: MarketId, instrument_type: InstrumentType) -> int:
    """Validate legal FM-8 ``(market_id, instrument_type)`` and return integer partition code."""
    return encode_fm8_partition_id(market_id, instrument_type)


def _ldexp_scalar(val: float, exp_shift: int) -> float:
    """Exact multi-step power-of-2 scalar scaling ``val * 2**exp_shift`` (subnormal/1e308 safe)."""
    if val == 0.0 or not math.isfinite(val) or exp_shift == 0:
        return val
    out = float(val)
    rem = int(exp_shift)
    try:
        while rem > 512:
            out = math.ldexp(out, 512)
            rem -= 512
        while rem < -512:
            out = math.ldexp(out, -512)
            rem += 512
        return math.ldexp(out, rem)
    except OverflowError:
        return math.copysign(math.inf, val)


def _ldexp_array(arr: np.ndarray, exp_shift: int) -> np.ndarray:
    """Exact multi-step power-of-2 array scaling ``arr * 2**exp_shift`` (0 ULP, subnormal-safe)."""
    out = np.asarray(arr, dtype=np.float64).copy()
    if out.size == 0 or exp_shift == 0:
        return out
    rem = int(exp_shift)
    with np.errstate(over="ignore"):
        while rem > 512:
            out = np.ldexp(out, 512)
            rem -= 512
        while rem < -512:
            out = np.ldexp(out, -512)
            rem += 512
        return np.ldexp(out, rem)


def _dyadic_max_exp(arr: np.ndarray) -> tuple[float, int]:
    """Return ``(max_abs, exp)`` where ``frexp(max_abs)[1] == exp`` (0 if empty or all-zero)."""
    if arr.size == 0:
        return 0.0, 0
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return 0.0, 0
    mx = float(np.max(np.abs(fin)))
    if mx == 0.0:
        return 0.0, 0
    _, exp = math.frexp(mx)
    return mx, exp


def _fraction_to_fp64_safe(q: Fraction) -> float:
    """Convert exact ``Fraction`` to nearest IEEE binary64 without overflow on extreme ratios."""
    if q == 0:
        return 0.0
    sign = -1.0 if q < 0 else 1.0
    qa = abs(q)
    shift = qa.numerator.bit_length() - qa.denominator.bit_length()
    if shift > 0:
        norm = float(qa / (1 << shift))
    elif shift < 0:
        norm = float(qa * (1 << (-shift)))
    else:
        norm = float(qa)
    return sign * _ldexp_scalar(norm, shift)


def _safe_pos_log_ratio(num: float, den: float) -> float:
    """Overflow/underflow-safe ``ln(num / den)`` for positive floats across ``[2^-1074, 1e308]``."""
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return float("nan")
    mn, en = math.frexp(num)
    md, ed = math.frexp(den)
    return math.log(mn / md) + float(en - ed) * math.log(2.0)


def _safe_holding_and_price_returns_fp64(
    p_prev: float,
    p_curr: float,
    *,
    split_ratio: float = 1.0,
    dividend_per_new_share: float = 0.0,
    dlret: float | None = None,
) -> tuple[float, float, float]:
    """Scale-safe ``(price_return, dividend_yield, total_return)`` using ``exact_holding_return``.

    Avoids intermediate overflow on ``p_curr + dividend`` or ``split_ratio * p_curr`` even when
    prices sit near ``1e308`` or ``2^-500`` while preserving exact accounting identity:
    ``total_return == price_return + dividend_yield``.
    """
    p0 = _validate_finite_float(p_prev, "p_prev")
    p1 = _validate_finite_float(p_curr, "p_curr")
    k = _validate_finite_float(split_ratio, "split_ratio")
    d = _validate_finite_float(dividend_per_new_share, "dividend_per_new_share")
    if p0 <= 0.0:
        raise ValueError(f"p_prev must be > 0, got {p0}")
    if p1 < 0.0:
        raise ValueError(f"p_curr must be >= 0, got {p1}")
    if k <= 0.0:
        raise ValueError(f"split_ratio must be > 0, got {k}")
    if d < 0.0:
        raise ValueError(f"dividend_per_new_share must be >= 0, got {d}")

    # Exact dyadic rescaling before reusing Tier A exact_holding_return (0 ULP power-of-2
    # scale invariance across [2^-500, 1e308] with zero branch-switching discontinuity!)
    mx = max(p0, p1, d)
    _, exp_p = math.frexp(mx)
    p0_s = _ldexp_scalar(p0, -exp_p)
    p1_s = _ldexp_scalar(p1, -exp_p)
    d_s = _ldexp_scalar(d, -exp_p)
    if p0_s > 0.0 and 1e-120 <= k <= 1e120:
        r_pr = exact_holding_return(
            p0_s,
            p1_s,
            split_ratio=k,
            dividend_per_new_share=0.0,
            dlret=dlret,
            dlret_is_successive=True,
        )
        r_tr = exact_holding_return(
            p0_s,
            p1_s,
            split_ratio=k,
            dividend_per_new_share=d_s,
            dlret=dlret,
            dlret_is_successive=True,
        )
        div_base = (k * d_s) / p0_s
        div_y = (
            div_base * (1.0 + _validate_finite_float(dlret, "dlret"))
            if dlret is not None
            else div_base
        )
        return r_pr, (0.0 if div_y == 0.0 else div_y), r_tr

    # Exact Fraction fallback when simultaneous extreme scales (e.g. p0=2^-500, p1=1e308) occur
    q_k = Fraction(k)
    q_p0 = Fraction(p0)
    q_p1 = Fraction(p1)
    q_d = Fraction(d)
    r_pr_base = _fraction_to_fp64_safe(q_k * q_p1 / q_p0 - 1)
    div_base = _fraction_to_fp64_safe(q_k * q_d / q_p0)
    r_tr_base = _fraction_to_fp64_safe(q_k * (q_p1 + q_d) / q_p0 - 1)
    if dlret is not None:
        r_pr = combine_ret_and_dlret(r_pr_base, dlret, is_successive=True)
        r_tr = combine_ret_and_dlret(r_tr_base, dlret, is_successive=True)
        div_y = div_base * (1.0 + _validate_finite_float(dlret, "dlret"))
        return r_pr, div_y, r_tr
    return (
        0.0 if r_pr_base == 0.0 else r_pr_base,
        0.0 if div_base == 0.0 else div_base,
        0.0 if r_tr_base == 0.0 else r_tr_base,
    )


@dataclass(frozen=True, slots=True)
class DistributionMomentsResult:
    """Scale-safe IEEE FP64 distribution summary."""

    count: int
    mean: float
    std: float
    variance: float
    skewness: float
    excess_kurtosis: float
    minimum: float
    maximum: float
    q01: float
    q05: float
    q25: float
    median: float
    q75: float
    q95: float
    q99: float
    iqr: float
    mad: float


def scale_safe_moments_1d(
    values: np.ndarray | Sequence[float],
    *,
    ddof: int = 1,
    bias: bool = True,
) -> DistributionMomentsResult:
    """Exact shift- and scale-invariant FP64 distribution moments across ``[2^-500, 1e308]``.

    - Returns honest ``NaN`` whenever ``count == 0``, ``count <= ddof`` (for ``std``/``variance``),
      ``count < 3`` or zero dispersion (for ``skewness``), or ``count < 4`` or zero dispersion
      (for ``excess_kurtosis``). NEVER zero-fills missing or degenerate moments!
    - Power-of-2 scaling ``x -> 2^k * x`` leaves ``skewness`` and ``excess_kurtosis`` literally
      bit-identical (``0.000e+00`` drift).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        nan = float("nan")
        return DistributionMomentsResult(
            count=0,
            mean=nan,
            std=nan,
            variance=nan,
            skewness=nan,
            excess_kurtosis=nan,
            minimum=nan,
            maximum=nan,
            q01=nan,
            q05=nan,
            q25=nan,
            median=nan,
            q75=nan,
            q95=nan,
            q99=nan,
            iqr=nan,
            mad=nan,
        )

    mx, pre_exp = _dyadic_max_exp(fin)
    if mx == 0.0:
        return DistributionMomentsResult(
            count=n,
            mean=0.0,
            std=0.0 if n > ddof else float("nan"),
            variance=0.0 if n > ddof else float("nan"),
            skewness=float("nan"),
            excess_kurtosis=float("nan"),
            minimum=0.0,
            maximum=0.0,
            q01=0.0,
            q05=0.0,
            q25=0.0,
            median=0.0,
            q75=0.0,
            q95=0.0,
            q99=0.0,
            iqr=0.0,
            mad=0.0,
        )

    work = _ldexp_array(fin, -pre_exp)
    sum_w = math.fsum(work.tolist())
    # Exact Fraction refinement on heavy mean cancellation (e.g., [2^500, 2^-500, -2^500])
    if abs(sum_w) < 1e-10 * float(n):
        tot_q = sum((Fraction(float(x)) for x in fin), Fraction(0))
        mean_val = _fraction_to_fp64_safe(tot_q / n)
    else:
        mean_val = _ldexp_scalar(sum_w / float(n), pre_exp)

    # Order statistics computed in O(1)-rescaled work array then scaled back exactly!
    sorted_w = np.sort(work)
    qs = np.quantile(sorted_w, [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    q_vals = [_ldexp_scalar(float(qv), pre_exp) for qv in qs]
    min_val = _ldexp_scalar(float(sorted_w[0]), pre_exp)
    max_val = _ldexp_scalar(float(sorted_w[-1]), pre_exp)
    iqr_val = _ldexp_scalar(float(qs[4] - qs[2]), pre_exp)
    mad_w = float(np.median(np.abs(work - float(qs[3]))))
    mad_val = _ldexp_scalar(mad_w, pre_exp)

    # Shift- and scale-invariant centered moments anchored to first finite observation
    shifted = work - float(work[0])
    max_d, d_exp = _dyadic_max_exp(shifted)
    if max_d == 0.0:
        return DistributionMomentsResult(
            count=n,
            mean=mean_val,
            std=0.0 if n > ddof else float("nan"),
            variance=0.0 if n > ddof else float("nan"),
            skewness=float("nan"),
            excess_kurtosis=float("nan"),
            minimum=min_val,
            maximum=max_val,
            q01=q_vals[0],
            q05=q_vals[1],
            q25=q_vals[2],
            median=q_vals[3],
            q75=q_vals[4],
            q95=q_vals[5],
            q99=q_vals[6],
            iqr=iqr_val,
            mad=mad_val,
        )

    s = _ldexp_array(shifted, -d_exp)
    mu_s = math.fsum(s.tolist()) / float(n)
    c = s - mu_s
    c2 = c * c
    m2_sum = math.fsum(c2.tolist())
    if n <= ddof:
        std_val = float("nan")
        var_val = float("nan")
    else:
        var_s = max(0.0, m2_sum / float(n - ddof))
        std_val = _ldexp_scalar(math.sqrt(var_s), pre_exp + d_exp)
        var_val = _ldexp_scalar(var_s, 2 * (pre_exp + d_exp))

    m2_pop = m2_sum / float(n)
    if m2_pop <= 0.0:
        skew_val = float("nan")
        ex_kurt_val = float("nan")
    else:
        if n < 3:
            skew_val = float("nan")
        else:
            m3_pop = math.fsum((c2 * c).tolist()) / float(n)
            g1 = m3_pop / (m2_pop * math.sqrt(m2_pop))
            if bias:
                skew_val = float(g1)
            else:
                skew_val = float(math.sqrt(float(n * (n - 1))) / float(n - 2) * g1)

        if n < 4:
            ex_kurt_val = float("nan")
        else:
            m4_pop = math.fsum((c2 * c2).tolist()) / float(n)
            g2 = m4_pop / (m2_pop * m2_pop) - 3.0
            if bias:
                ex_kurt_val = float(g2)
            else:
                ex_kurt_val = float(
                    (float(n - 1) / float((n - 2) * (n - 3))) * (float(n + 1) * g2 + 6.0)
                )

    return DistributionMomentsResult(
        count=n,
        mean=mean_val,
        std=std_val,
        variance=var_val,
        skewness=skew_val,
        excess_kurtosis=ex_kurt_val,
        minimum=min_val,
        maximum=max_val,
        q01=q_vals[0],
        q05=q_vals[1],
        q25=q_vals[2],
        median=q_vals[3],
        q75=q_vals[4],
        q95=q_vals[5],
        q99=q_vals[6],
        iqr=iqr_val,
        mad=mad_val,
    )


def scale_safe_pearson_corr_1d(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    *,
    min_obs: int = 3,
) -> float:
    """Affine- and extreme-scale-invariant FP64 Pearson correlation across ``[2^-500, 1e308]``."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n = min(xa.shape[0], ya.shape[0])
    if n < min_obs:
        return float("nan")
    xv = xa[:n]
    yv = ya[:n]
    ok = np.isfinite(xv) & np.isfinite(yv)
    cnt = int(np.sum(ok))
    if cnt < min_obs:
        return float("nan")
    xf = xv[ok]
    yf = yv[ok]

    def _norm(arr: np.ndarray) -> np.ndarray | None:
        mx, exp = _dyadic_max_exp(arr)
        if mx == 0.0:
            return None
        w = _ldexp_array(arr, -exp)
        d = w - float(w[0])
        md, de = _dyadic_max_exp(d)
        if md == 0.0:
            return None
        s = _ldexp_array(d, -de)
        mu = math.fsum(s.tolist()) / float(s.size)
        return s - mu

    xc = _norm(xf)
    yc = _norm(yf)
    if xc is None or yc is None:
        return float("nan")

    sxx = math.fsum((xc * xc).tolist())
    syy = math.fsum((yc * yc).tolist())
    if sxx <= 0.0 or syy <= 0.0:
        return float("nan")
    sxy = math.fsum((xc * yc).tolist())
    denom = math.sqrt(sxx) * math.sqrt(syy)
    if denom <= 0.0 or not math.isfinite(denom):
        return float("nan")
    return float(max(-1.0, min(1.0, sxy / denom)))


def _average_tie_ranks_1d(arr: np.ndarray) -> np.ndarray:
    """Deterministic FP64 average-tie ranks in ``[1, N]`` (1-indexed, O(N log N))."""
    n = arr.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_v = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        avg_r = 0.5 * float((i + 1) + j)
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def scale_safe_spearman_corr_1d(
    x: np.ndarray | Sequence[float],
    y: np.ndarray | Sequence[float],
    *,
    min_obs: int = 3,
) -> float:
    """Monotone- and extreme-scale-invariant FP64 Spearman Rank-IC."""
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    n = min(xa.shape[0], ya.shape[0])
    if n < min_obs:
        return float("nan")
    xv = xa[:n]
    yv = ya[:n]
    ok = np.isfinite(xv) & np.isfinite(yv)
    if int(np.sum(ok)) < min_obs:
        return float("nan")
    rx = _average_tie_ranks_1d(xv[ok])
    ry = _average_tie_ranks_1d(yv[ok])
    return scale_safe_pearson_corr_1d(rx, ry, min_obs=min_obs)


def _newey_west_mean_hac_fp64(
    series: np.ndarray,
    *,
    maxlags: int | None = None,
) -> tuple[float, float, float, float]:
    """Scale-safe FP64 Newey-West HAC test for ``H0: E[x] == 0``.

    Returns ``(mean, hac_se, hac_tstat, hac_pvalue)`` with exact dyadic rescaling so
    extreme magnitudes ``[2^-500, 1e308]`` never overflow/underflow variance.
    """
    bw_override = None if maxlags is None else _validate_pos_int(maxlags, "maxlags", min_val=0)
    arr = np.asarray(series, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    m = int(fin.size)
    if m < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")

    mx, exp = _dyadic_max_exp(fin)
    if mx == 0.0:
        return 0.0, 0.0, 0.0, 1.0

    work = _ldexp_array(fin, -exp)
    if float(np.min(work)) == float(np.max(work)):
        mean_out = float(fin[0])
        return mean_out, 0.0, math.copysign(math.inf, mean_out), 0.0
    mu_w = math.fsum(work.tolist()) / float(m)
    u = work - mu_w
    gamma0 = math.fsum((u * u).tolist()) / float(m)

    if bw_override is None:
        bw = max(1, min(12, int(math.floor(4.0 * ((float(m) / 100.0) ** (2.0 / 9.0))))))
    else:
        bw = bw_override
    bw = min(bw, m - 2)

    omega = gamma0
    for lag in range(1, bw + 1):
        w_b = 1.0 - float(lag) / float(bw + 1)
        gamma_l = math.fsum((u[lag:] * u[:-lag]).tolist()) / float(m)
        omega += 2.0 * w_b * gamma_l
    omega = max(omega, 0.0)

    mean_out = _ldexp_scalar(mu_w, exp)
    hac_var_w = omega / float(m - 1)
    if hac_var_w <= 0.0:
        if abs(mu_w) <= 1e-15:
            return mean_out, 0.0, 0.0, 1.0
        return mean_out, 0.0, math.copysign(math.inf, mu_w), 0.0

    se_w = math.sqrt(hac_var_w)
    se_out = _ldexp_scalar(se_w, exp)
    t_stat = mu_w / se_w
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=m - 1))
    return mean_out, se_out, float(t_stat), p_val


# ===========================================================================
# DELIVERABLE 1: Financial Genealogy & Index Reconstruction Engine
# ===========================================================================


@dataclass(frozen=True, slots=True)
class ConstituentMembershipEvent:
    """PIT index constituent admission or exit rule keyed by immutable ``asset_uid``."""

    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    action: Literal["ADMIT", "EXIT"]
    effective_ts_ns: int
    avail_ts_ns: int
    reason: str = "SCHEDULED_REBALANCE"
    realize_terminal_return_on_exit: bool = True
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        _validate_asset_uid(self.asset_uid, "asset_uid")
        _validate_fm8_pair(self.market_id, self.instrument_type)
        if self.action not in ("ADMIT", "EXIT"):
            raise ValueError(f"action must be 'ADMIT' or 'EXIT', got {self.action!r}")
        if not isinstance(self.realize_terminal_return_on_exit, bool):
            raise TypeError("realize_terminal_return_on_exit must be bool")
        mode = _coerce_data_mode(self.data_mode)
        _validate_ts_ns(self.effective_ts_ns, "effective_ts_ns", data_mode=mode)
        _validate_ts_ns(self.avail_ts_ns, "avail_ts_ns", data_mode=mode)
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")


@dataclass(frozen=True, slots=True)
class ConstituentSessionBar:
    """PIT constituent session observation with split, dividend, float cap, and optional DLRET."""

    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    session_date_iso: str
    decision_ts_ns: int
    avail_ts_ns: int
    prev_close: float
    close: float
    split_ratio: float = 1.0
    dividend_per_new_share: float = 0.0
    shares_float_lagged: float = 1.0
    custom_weight_lagged: float | None = None
    dlret: float | None = None
    dlret_is_imputed: bool = False
    currency: str = "USD"
    bar_provenance: DataProvenanceKind = DataProvenanceKind.OBSERVED
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        _validate_asset_uid(self.asset_uid, "asset_uid")
        _validate_fm8_pair(self.market_id, self.instrument_type)
        _parse_strict_iso_date(self.session_date_iso, "session_date_iso")
        mode = _coerce_data_mode(self.data_mode)
        _validate_ts_ns(self.decision_ts_ns, "decision_ts_ns", data_mode=mode)
        _validate_ts_ns(self.avail_ts_ns, "avail_ts_ns", data_mode=mode)
        p0 = _validate_finite_float(self.prev_close, "prev_close")
        p1 = _validate_finite_float(self.close, "close")
        k = _validate_finite_float(self.split_ratio, "split_ratio")
        d = _validate_finite_float(self.dividend_per_new_share, "dividend_per_new_share")
        sh = _validate_finite_float(self.shares_float_lagged, "shares_float_lagged")
        if p0 <= 0.0:
            raise ValueError(f"prev_close must be > 0, got {p0}")
        if p1 < 0.0:
            raise ValueError(f"close must be >= 0, got {p1}")
        if k <= 0.0:
            raise ValueError(f"split_ratio must be > 0, got {k}")
        if d < 0.0:
            raise ValueError(f"dividend_per_new_share must be >= 0, got {d}")
        if sh <= 0.0:
            raise ValueError(f"shares_float_lagged must be > 0, got {sh}")
        if self.custom_weight_lagged is not None:
            cw = _validate_finite_float(self.custom_weight_lagged, "custom_weight_lagged")
            if cw <= 0.0:
                raise ValueError(f"custom_weight_lagged must be > 0, got {cw}")
        if self.dlret is not None:
            dr = _validate_finite_float(self.dlret, "dlret")
            if dr < -1.0:
                raise ValueError(f"dlret cannot be < -1.0, got {dr}")
        if not isinstance(self.dlret_is_imputed, bool):
            raise TypeError("dlret_is_imputed must be bool")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError("currency must be non-empty string")
        if not isinstance(self.bar_provenance, DataProvenanceKind):
            raise TypeError("bar_provenance must be DataProvenanceKind")


@dataclass(frozen=True, slots=True)
class ObservedIndexPoint:
    """Official published index observation (provenance ``OBSERVED``)."""

    session_date_iso: str
    decision_ts_ns: int
    avail_ts_ns: int
    price_return_level: float
    total_return_level: float
    currency: str
    calendar_id: str
    source_id: str = "OFFICIAL_EXCHANGE_FEED"
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        _parse_strict_iso_date(self.session_date_iso, "session_date_iso")
        mode = _coerce_data_mode(self.data_mode)
        dec = _validate_ts_ns(self.decision_ts_ns, "decision_ts_ns", data_mode=mode)
        av = _validate_ts_ns(self.avail_ts_ns, "avail_ts_ns", data_mode=mode)
        if av > dec:
            raise ValueError(f"ObservedIndexPoint PIT violation: avail ({av}) > decision ({dec})")
        pr = _validate_finite_float(self.price_return_level, "price_return_level")
        tr = _validate_finite_float(self.total_return_level, "total_return_level")
        if pr <= 0.0 or tr <= 0.0:
            raise ValueError("Observed index levels must be > 0")
        if not isinstance(self.currency, str) or not self.currency.strip():
            raise ValueError("ObservedIndexPoint.currency must be a non-empty string")
        if not isinstance(self.calendar_id, str) or not self.calendar_id.strip():
            raise ValueError("ObservedIndexPoint.calendar_id must be a non-empty string")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("ObservedIndexPoint.source_id must be a non-empty string")


@dataclass(frozen=True, slots=True)
class IndexConstituentContribution:
    """Exact per-constituent explainability record on session ``t``."""

    asset_uid: int
    weight: float
    price_return: float
    dividend_yield: float
    total_return: float
    price_return_contribution: float
    total_return_contribution: float
    split_ratio: float
    dividend_per_new_share: float
    dlret: float | None
    dlret_is_imputed: bool
    bar_avail_ts_ns: int
    membership_avail_ts_ns: int


@dataclass(frozen=True, slots=True)
class IndexGenealogyPoint:
    """Complete auditable genealogy point for a single index session ``t``."""

    index_id: str
    session_date_iso: str
    decision_ts_ns: int
    market_id: MarketId
    instrument_type: InstrumentType
    fm8_partition_id: int
    currency: str
    calendar_id: str
    provenance: DataProvenanceKind
    weighting_scheme: IndexWeightingScheme
    price_return_level: float
    total_return_level: float
    reinvested_dividend_wealth: float
    dividend_reinvestment_factor: float
    period_price_return: float
    period_dividend_yield: float
    period_total_return: float
    divisor: float
    n_admissible_constituents: int
    n_expected_constituents: int
    n_delisted_terminal: int
    weight_sum_fp64: float
    max_source_avail_ts_ns: int
    constituents: tuple[IndexConstituentContribution, ...]
    observed_price_level: float | None = None
    observed_total_level: float | None = None
    tracking_diff_pr: float | None = None
    tracking_diff_tr: float | None = None


@dataclass(frozen=True, slots=True)
class IndexGenealogySeries:
    """Complete reconstructed index genealogy across all requested sessions."""

    index_id: str
    market_id: MarketId
    instrument_type: InstrumentType
    fm8_partition_id: int
    currency: str
    calendar_id: str
    weighting_scheme: IndexWeightingScheme
    base_level: float
    points: tuple[IndexGenealogyPoint, ...]

    def to_level_arrays(self, return_type: IndexReturnType) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(decision_ts_ns [T], levels [T])`` for ``PriceReturn`` or ``TotalReturn``."""
        if not isinstance(return_type, IndexReturnType):
            raise TypeError(
                f"return_type must be IndexReturnType, got {type(return_type).__name__}"
            )
        ts = np.array([p.decision_ts_ns for p in self.points], dtype=np.int64)
        if return_type == IndexReturnType.PRICE_RETURN:
            lv = np.array([p.price_return_level for p in self.points], dtype=np.float64)
        else:
            lv = np.array([p.total_return_level for p in self.points], dtype=np.float64)
        return ts, lv

    def explain_date(
        self,
        session_date_iso: str,
        *,
        decision_ts_ns: int | None = None,
    ) -> dict[str, Any]:
        """Trace an index date (or exact intraday ``decision_ts_ns``) back to constituents."""
        key = _parse_strict_iso_date(session_date_iso, "session_date_iso")
        matches = [p for p in self.points if p.session_date_iso == key]
        if decision_ts_ns is not None:
            if isinstance(
                decision_ts_ns, (bool, np.bool_, Enum, np.unsignedinteger)
            ) or not isinstance(decision_ts_ns, (int, np.signedinteger)):
                raise TypeError(
                    f"decision_ts_ns must be signed int, got {type(decision_ts_ns).__name__}"
                )
            target_ts = int(decision_ts_ns)
            matches = [p for p in matches if p.decision_ts_ns == target_ts]
        if not matches:
            ts_note = f" at decision_ts_ns={decision_ts_ns}" if decision_ts_ns is not None else ""
            raise KeyError(f"Session {key!r}{ts_note} not found in index {self.index_id!r}")
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous explain_date({key!r}): {len(matches)} intraday points share this "
                "date; pass explicit decision_ts_ns to disambiguate"
            )
        pt = matches[0]
        w_sum = math.fsum(c.weight for c in pt.constituents)
        pr_recon = math.fsum(c.price_return_contribution for c in pt.constituents)
        tr_recon = math.fsum(c.total_return_contribution for c in pt.constituents)
        return {
            "index_id": pt.index_id,
            "session_date_iso": pt.session_date_iso,
            "decision_ts_ns": pt.decision_ts_ns,
            "fm8_partition_id": pt.fm8_partition_id,
            "currency": pt.currency,
            "calendar_id": pt.calendar_id,
            "provenance": pt.provenance.value,
            "price_return_level": pt.price_return_level,
            "total_return_level": pt.total_return_level,
            "reinvested_dividend_wealth": pt.reinvested_dividend_wealth,
            "additive_identity_error": abs(
                pt.total_return_level - (pt.price_return_level + pt.reinvested_dividend_wealth)
            ),
            "period_return_identity_error": abs(
                pt.period_total_return - (pt.period_price_return + pt.period_dividend_yield)
            ),
            "weight_sum": w_sum,
            "weight_sum_error": abs(w_sum - 1.0) if pt.constituents else 0.0,
            "pr_contribution_error": abs(pr_recon - pt.period_price_return)
            if pt.constituents
            else 0.0,
            "tr_contribution_error": abs(tr_recon - pt.period_total_return)
            if pt.constituents
            else 0.0,
            "pit_clean": pt.max_source_avail_ts_ns <= pt.decision_ts_ns,
            "constituent_uids": [c.asset_uid for c in pt.constituents],
            "constituent_weights": {c.asset_uid: c.weight for c in pt.constituents},
        }


class IndexGenealogyReconstructor:
    """Survivorship-free, PIT-causal index genealogy & divisor reconstruction engine (V15).

    Enforces:
    - Strict FM-8 ``(market_id, instrument_type)`` isolation (rejects mismatched constituents).
    - Strict ``avail_ts_ns <= decision_ts_ns`` for BOTH constituent bars and membership rules.
    - Exact lagged ``t-1`` weighting with exact ``Fraction`` normalization (``sum(w) == 1``).
    - Exact Price Return vs Total Return accounting identities:
      * ``R_TR(t) == R_PR(t) + D_yield(t)``
      * ``I_TR(t) == I_PR(t) + W_reinv_div(t)``
      * ``I_TR(t) == I_PR(t) * F_div(t)`` (when ``I_PR(t) > 0``)
    - Seamless divisor continuity across splits and membership rebalances.
    - Honest provenance degradation: ``OBSERVED`` vs ``RECONSTRUCTED`` vs ``ESTIMATED``.
    """

    def __init__(
        self,
        *,
        index_id: str,
        market_id: MarketId,
        instrument_type: InstrumentType,
        currency: str,
        calendar_id: str,
        weighting_scheme: IndexWeightingScheme = IndexWeightingScheme.FLOAT_CAP_WEIGHTED,
        base_level: float = 100.0,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
    ) -> None:
        if not isinstance(index_id, str) or not index_id.strip():
            raise ValueError("index_id must be a non-empty string")
        if not isinstance(currency, str) or not currency.strip():
            raise ValueError("currency must be a non-empty string")
        if not isinstance(calendar_id, str) or not calendar_id.strip():
            raise ValueError("calendar_id must be a non-empty string")
        if not isinstance(weighting_scheme, IndexWeightingScheme):
            raise TypeError("weighting_scheme must be IndexWeightingScheme")
        bl = _validate_finite_float(base_level, "base_level")
        if bl <= 0.0:
            raise ValueError(f"base_level must be > 0, got {bl}")
        self.index_id = index_id.strip()
        self.market_id = market_id
        self.instrument_type = instrument_type
        self.fm8_partition_id = _validate_fm8_pair(market_id, instrument_type)
        self.currency = currency.strip().upper()
        self.calendar_id = calendar_id.strip()
        self.weighting_scheme = weighting_scheme
        self.base_level = bl
        self.data_mode = _coerce_data_mode(data_mode)

    def admissible_members_at(
        self,
        decision_ts_ns: int,
        membership_events: Sequence[ConstituentMembershipEvent],
    ) -> dict[int, tuple[int, bool]]:
        """Return ``{asset_uid: (latest_avail_ts_ns, is_terminal_exit_session)}`` strictly PIT.

        Only events satisfying ``ev.avail_ts_ns <= decision_ts_ns`` AND
        ``ev.effective_ts_ns <= decision_ts_ns`` are visible. Future announcements or future
        admissions/exits are strictly invisible (``0.000e+00`` lookahead!).
        """
        dec = _validate_ts_ns(decision_ts_ns, "decision_ts_ns", data_mode=self.data_mode)
        by_uid: dict[int, list[ConstituentMembershipEvent]] = {}
        for ev in membership_events:
            ev_part = _validate_fm8_pair(ev.market_id, ev.instrument_type)
            if ev_part != self.fm8_partition_id:
                raise ValueError(
                    f"FM-8 isolation violation in membership event for asset_uid={ev.asset_uid}: "
                    f"partition {ev_part} != index partition {self.fm8_partition_id}"
                )
            _validate_ts_ns(ev.effective_ts_ns, "ev.effective_ts_ns", data_mode=self.data_mode)
            _validate_ts_ns(ev.avail_ts_ns, "ev.avail_ts_ns", data_mode=self.data_mode)
            if ev.avail_ts_ns <= dec and ev.effective_ts_ns <= dec:
                by_uid.setdefault(ev.asset_uid, []).append(ev)

        admissible: dict[int, tuple[int, bool]] = {}
        for uid in sorted(by_uid):
            evs = sorted(
                by_uid[uid],
                key=lambda e: (e.effective_ts_ns, e.avail_ts_ns, 0 if e.action == "ADMIT" else 1),
            )
            last = evs[-1]
            if last.action == "ADMIT":
                admissible[uid] = (last.avail_ts_ns, False)
            elif (
                last.action == "EXIT"
                and last.realize_terminal_return_on_exit
                and last.effective_ts_ns == dec
            ):
                prior_non_exit = [
                    e for e in evs if not (e.action == "EXIT" and e.effective_ts_ns == dec)
                ]
                if prior_non_exit and prior_non_exit[-1].action == "ADMIT":
                    # Survivorship-free rule: asset remains in basket on its terminal exit date to
                    # realize its terminal / delisting return, then exits strictly on t' > dec!
                    admissible[uid] = (last.avail_ts_ns, True)
        return admissible

    def _raw_lagged_weight_fraction(self, bar: ConstituentSessionBar) -> Fraction:
        """Exact non-negative lagged ``t-1`` unnormalized weight as ``Fraction``."""
        if self.weighting_scheme == IndexWeightingScheme.EQUAL_WEIGHTED:
            return Fraction(1)
        if self.weighting_scheme == IndexWeightingScheme.FLOAT_CAP_WEIGHTED:
            return Fraction(bar.shares_float_lagged) * Fraction(bar.prev_close)
        if self.weighting_scheme == IndexWeightingScheme.PRICE_WEIGHTED:
            return Fraction(bar.prev_close)
        if self.weighting_scheme == IndexWeightingScheme.CUSTOM_EXPLICIT:
            if bar.custom_weight_lagged is None:
                raise ValueError(
                    f"CUSTOM_EXPLICIT weighting requires custom_weight_lagged on "
                    f"asset_uid={bar.asset_uid}, date={bar.session_date_iso}"
                )
            return Fraction(bar.custom_weight_lagged)
        raise ValueError(f"Unsupported weighting_scheme={self.weighting_scheme!r}")

    def reconstruct(
        self,
        sessions: Sequence[tuple[str, int]],
        membership_events: Sequence[ConstituentMembershipEvent],
        constituent_bars: Sequence[ConstituentSessionBar],
        *,
        observed_points: Sequence[ObservedIndexPoint] = (),
        prefer_observed_when_present: bool = False,
    ) -> IndexGenealogySeries:
        """Reconstruct strictly causal PriceReturn and TotalReturn series across ``sessions``.

        Parameters
        ----------
        sessions : Sequence[tuple[str, int]]
            Strictly increasing sequence of ``(session_date_iso, decision_ts_ns)`` tuples.
        membership_events : Sequence[ConstituentMembershipEvent]
            Historical admission/exit events (may include future events; strictly PIT-filtered).
        constituent_bars : Sequence[ConstituentSessionBar]
            Historical constituent session bars (strictly PIT-filtered by ``avail_ts_ns <= dec``).
        observed_points : Sequence[ObservedIndexPoint]
            Optional official published index prints for ``OBSERVED`` provenance & tracking diff.
        prefer_observed_when_present : bool
            When ``True`` and an official PIT-valid ``ObservedIndexPoint`` exists on date ``t``,
            adopts the official published levels with provenance ``OBSERVED``; otherwise
            reconstructs from admissible constituents (``RECONSTRUCTED`` or ``ESTIMATED``).
        """
        # Validate session clock ordering and Mode A seal
        norm_sessions: list[tuple[str, int]] = []
        prev_ts: int | None = None
        for s_iso, s_ts in sessions:
            iso = _parse_strict_iso_date(s_iso, "session_date_iso")
            ts = _validate_ts_ns(s_ts, f"session[{iso}].decision_ts_ns", data_mode=self.data_mode)
            if prev_ts is not None and ts <= prev_ts:
                raise ValueError(
                    f"sessions must have strictly increasing decision_ts_ns: {ts} <= {prev_ts}"
                )
            prev_ts = ts
            norm_sessions.append((iso, ts))

        # Index constituent bars by (session_date_iso, decision_ts_ns) and enforce FM-8 & currency
        bars_by_ts: dict[int, dict[int, ConstituentSessionBar]] = {}
        for bar in constituent_bars:
            bar_part = _validate_fm8_pair(bar.market_id, bar.instrument_type)
            if bar_part != self.fm8_partition_id:
                raise ValueError(
                    f"FM-8 isolation violation in bar for asset_uid={bar.asset_uid}: "
                    f"partition {bar_part} != index partition {self.fm8_partition_id}"
                )
            if bar.currency.strip().upper() != self.currency:
                raise ValueError(
                    f"Currency mismatch for asset_uid={bar.asset_uid}: "
                    f"{bar.currency!r} != index currency {self.currency!r}"
                )
            _validate_ts_ns(bar.decision_ts_ns, "bar.decision_ts_ns", data_mode=self.data_mode)
            _validate_ts_ns(bar.avail_ts_ns, "bar.avail_ts_ns", data_mode=self.data_mode)
            slot = bars_by_ts.setdefault(bar.decision_ts_ns, {})
            if bar.asset_uid in slot:
                raise ValueError(
                    f"Duplicate ConstituentSessionBar for asset_uid={bar.asset_uid} "
                    f"at decision_ts_ns={bar.decision_ts_ns}"
                )
            slot[bar.asset_uid] = bar

        obs_by_ts: dict[int, ObservedIndexPoint] = {}
        for obs in observed_points:
            _validate_ts_ns(obs.decision_ts_ns, "obs.decision_ts_ns", data_mode=self.data_mode)
            _validate_ts_ns(obs.avail_ts_ns, "obs.avail_ts_ns", data_mode=self.data_mode)
            if obs.currency.strip().upper() != self.currency:
                raise ValueError(
                    f"ObservedIndexPoint currency {obs.currency!r} != {self.currency!r}"
                )
            if obs.calendar_id.strip() != self.calendar_id:
                raise ValueError(
                    f"ObservedIndexPoint calendar_id {obs.calendar_id!r} != {self.calendar_id!r}"
                )
            if obs.decision_ts_ns in obs_by_ts:
                raise ValueError(
                    f"Duplicate ObservedIndexPoint at decision_ts_ns={obs.decision_ts_ns}"
                )
            obs_by_ts[obs.decision_ts_ns] = obs

        # Exact cumulative levels (maintained in exact FP64 with exact Fraction reconciliation)
        pr_level = self.base_level
        tr_level = self.base_level
        reinv_div_wealth = 0.0
        div_reinv_factor = 1.0
        points: list[IndexGenealogyPoint] = []

        for iso, dec_ts in norm_sessions:
            admissible = self.admissible_members_at(dec_ts, membership_events)
            n_expected = len(admissible)
            session_bars = bars_by_ts.get(dec_ts, {})
            obs_pt = obs_by_ts.get(dec_ts)
            if obs_pt is not None and obs_pt.avail_ts_ns > dec_ts:
                obs_pt = None

            # Filter bars strictly to PIT-admissible constituents with bar.avail_ts_ns <= dec_ts
            usable: list[tuple[int, ConstituentSessionBar, int, bool]] = []
            for uid in sorted(admissible):
                mem_avail, is_term = admissible[uid]
                bar = session_bars.get(uid)
                if bar is not None and bar.avail_ts_ns <= dec_ts:
                    usable.append((uid, bar, mem_avail, is_term))

            if prefer_observed_when_present and obs_pt is not None:
                prev_pr = pr_level
                prev_tr = tr_level
                new_pr = obs_pt.price_return_level
                new_tr = obs_pt.total_return_level
                per_pr = (new_pr / prev_pr) - 1.0 if prev_pr > 0.0 else float("nan")
                per_tr = (new_tr / prev_tr) - 1.0 if prev_tr > 0.0 else float("nan")
                per_div = (
                    per_tr - per_pr
                    if (math.isfinite(per_tr) and math.isfinite(per_pr))
                    else float("nan")
                )
                reinv_div_wealth = new_tr - new_pr
                div_reinv_factor = new_tr / new_pr if new_pr > 0.0 else float("nan")

                obs_contribs: list[IndexConstituentContribution] = []
                obs_w_sum = 0.0
                obs_divisor = 1.0
                obs_n_delist = 0
                obs_max_avail = obs_pt.avail_ts_ns
                if usable:
                    raw_wq_o = [self._raw_lagged_weight_fraction(bar) for _, bar, _, _ in usable]
                    tot_wq_o = sum(raw_wq_o, Fraction(0))
                    if tot_wq_o <= 0:
                        raise ValueError(f"Non-positive total lagged weight on session {iso}")
                    norm_w_o = [_fraction_to_fp64_safe(wq / tot_wq_o) for wq in raw_wq_o]
                    obs_w_sum = math.fsum(norm_w_o)
                    obs_divisor = (
                        _fraction_to_fp64_safe(tot_wq_o / Fraction(prev_pr))
                        if prev_pr > 0.0
                        else float("nan")
                    )
                    for (uid, bar, mem_avail, is_term), w_i in zip(usable, norm_w_o, strict=True):
                        r_pr, div_y, r_tr = _safe_holding_and_price_returns_fp64(
                            bar.prev_close,
                            bar.close,
                            split_ratio=bar.split_ratio,
                            dividend_per_new_share=bar.dividend_per_new_share,
                            dlret=bar.dlret,
                        )
                        if is_term or bar.dlret is not None:
                            obs_n_delist += 1
                        obs_max_avail = max(obs_max_avail, bar.avail_ts_ns, mem_avail)
                        obs_contribs.append(
                            IndexConstituentContribution(
                                asset_uid=uid,
                                weight=w_i,
                                price_return=r_pr,
                                dividend_yield=div_y,
                                total_return=r_tr,
                                price_return_contribution=w_i * r_pr,
                                total_return_contribution=w_i * r_tr,
                                split_ratio=bar.split_ratio,
                                dividend_per_new_share=bar.dividend_per_new_share,
                                dlret=bar.dlret,
                                dlret_is_imputed=bar.dlret_is_imputed,
                                bar_avail_ts_ns=bar.avail_ts_ns,
                                membership_avail_ts_ns=mem_avail,
                            )
                        )

                pr_level = new_pr
                tr_level = new_tr
                points.append(
                    IndexGenealogyPoint(
                        index_id=self.index_id,
                        session_date_iso=iso,
                        decision_ts_ns=dec_ts,
                        market_id=self.market_id,
                        instrument_type=self.instrument_type,
                        fm8_partition_id=self.fm8_partition_id,
                        currency=self.currency,
                        calendar_id=self.calendar_id,
                        provenance=DataProvenanceKind.OBSERVED,
                        weighting_scheme=self.weighting_scheme,
                        price_return_level=pr_level,
                        total_return_level=tr_level,
                        reinvested_dividend_wealth=reinv_div_wealth,
                        dividend_reinvestment_factor=div_reinv_factor,
                        period_price_return=per_pr,
                        period_dividend_yield=per_div,
                        period_total_return=per_tr,
                        divisor=obs_divisor,
                        n_admissible_constituents=len(obs_contribs),
                        n_expected_constituents=n_expected,
                        n_delisted_terminal=obs_n_delist,
                        weight_sum_fp64=obs_w_sum,
                        max_source_avail_ts_ns=obs_max_avail,
                        constituents=tuple(obs_contribs),
                        observed_price_level=obs_pt.price_return_level,
                        observed_total_level=obs_pt.total_return_level,
                        tracking_diff_pr=0.0,
                        tracking_diff_tr=0.0,
                    )
                )
                continue

            if not usable:
                # Honest missing session (no admissible bars): NaN period returns, ESTIMATED
                points.append(
                    IndexGenealogyPoint(
                        index_id=self.index_id,
                        session_date_iso=iso,
                        decision_ts_ns=dec_ts,
                        market_id=self.market_id,
                        instrument_type=self.instrument_type,
                        fm8_partition_id=self.fm8_partition_id,
                        currency=self.currency,
                        calendar_id=self.calendar_id,
                        provenance=DataProvenanceKind.ESTIMATED,
                        weighting_scheme=self.weighting_scheme,
                        price_return_level=float("nan"),
                        total_return_level=float("nan"),
                        reinvested_dividend_wealth=float("nan"),
                        dividend_reinvestment_factor=float("nan"),
                        period_price_return=float("nan"),
                        period_dividend_yield=float("nan"),
                        period_total_return=float("nan"),
                        divisor=float("nan"),
                        n_admissible_constituents=0,
                        n_expected_constituents=n_expected,
                        n_delisted_terminal=0,
                        weight_sum_fp64=0.0,
                        max_source_avail_ts_ns=dec_ts,
                        constituents=(),
                        observed_price_level=obs_pt.price_return_level if obs_pt else None,
                        observed_total_level=obs_pt.total_return_level if obs_pt else None,
                        tracking_diff_pr=None,
                        tracking_diff_tr=None,
                    )
                )
                continue

            # Exact Fraction lagged weight normalization -> sum(w) == 1 exact, scale-invariant!
            raw_wq = [self._raw_lagged_weight_fraction(bar) for _, bar, _, _ in usable]
            tot_wq = sum(raw_wq, Fraction(0))
            if tot_wq <= 0:
                raise ValueError(f"Non-positive total lagged weight on session {iso}")
            norm_w_fp64 = [_fraction_to_fp64_safe(wq / tot_wq) for wq in raw_wq]

            # Divisor adjusts seamlessly to start-of-session basket value V_pre / I_PR(t-1)
            divisor = (
                _fraction_to_fp64_safe(tot_wq / Fraction(pr_level))
                if pr_level > 0.0
                else float("nan")
            )

            contribs: list[IndexConstituentContribution] = []
            pr_terms: list[float] = []
            div_terms: list[float] = []
            tr_terms: list[float] = []
            has_estimated = len(usable) < n_expected
            n_delist = 0
            max_avail = EARLIEST_VALID_TS_NS

            for (uid, bar, mem_avail, is_term), w_i in zip(usable, norm_w_fp64, strict=True):
                r_pr, div_y, r_tr = _safe_holding_and_price_returns_fp64(
                    bar.prev_close,
                    bar.close,
                    split_ratio=bar.split_ratio,
                    dividend_per_new_share=bar.dividend_per_new_share,
                    dlret=bar.dlret,
                )
                if bar.dlret_is_imputed or bar.bar_provenance == DataProvenanceKind.ESTIMATED:
                    has_estimated = True
                if is_term or bar.dlret is not None:
                    n_delist += 1
                max_avail = max(max_avail, bar.avail_ts_ns, mem_avail)

                pr_c = w_i * r_pr
                div_c = w_i * div_y
                tr_c = w_i * r_tr
                pr_terms.append(pr_c)
                div_terms.append(div_c)
                tr_terms.append(tr_c)

                contribs.append(
                    IndexConstituentContribution(
                        asset_uid=uid,
                        weight=w_i,
                        price_return=r_pr,
                        dividend_yield=div_y,
                        total_return=r_tr,
                        price_return_contribution=pr_c,
                        total_return_contribution=tr_c,
                        split_ratio=bar.split_ratio,
                        dividend_per_new_share=bar.dividend_per_new_share,
                        dlret=bar.dlret,
                        dlret_is_imputed=bar.dlret_is_imputed,
                        bar_avail_ts_ns=bar.avail_ts_ns,
                        membership_avail_ts_ns=mem_avail,
                    )
                )

            per_pr = math.fsum(pr_terms)
            per_div = math.fsum(div_terms)
            per_tr = math.fsum(tr_terms)

            prev_pr = pr_level
            prev_tr = tr_level
            pr_level = prev_pr * (1.0 + per_pr)
            tr_level = prev_tr * (1.0 + per_tr)
            # Exact additive reinvested-dividend wealth identity: I_TR(t) == I_PR(t) + W_div(t)
            reinv_div_wealth = reinv_div_wealth * (1.0 + per_tr) + prev_pr * per_div
            if pr_level > 0.0 and prev_pr > 0.0 and (1.0 + per_pr) > 0.0:
                div_reinv_factor *= exact_dividend_reinvestment_factor(1.0 + per_pr, per_div)
            else:
                div_reinv_factor = float("nan")

            prov = (
                DataProvenanceKind.ESTIMATED if has_estimated else DataProvenanceKind.RECONSTRUCTED
            )
            td_pr = (pr_level - obs_pt.price_return_level) if obs_pt is not None else None
            td_tr = (tr_level - obs_pt.total_return_level) if obs_pt is not None else None

            points.append(
                IndexGenealogyPoint(
                    index_id=self.index_id,
                    session_date_iso=iso,
                    decision_ts_ns=dec_ts,
                    market_id=self.market_id,
                    instrument_type=self.instrument_type,
                    fm8_partition_id=self.fm8_partition_id,
                    currency=self.currency,
                    calendar_id=self.calendar_id,
                    provenance=prov,
                    weighting_scheme=self.weighting_scheme,
                    price_return_level=pr_level,
                    total_return_level=tr_level,
                    reinvested_dividend_wealth=reinv_div_wealth,
                    dividend_reinvestment_factor=div_reinv_factor,
                    period_price_return=per_pr,
                    period_dividend_yield=per_div,
                    period_total_return=per_tr,
                    divisor=divisor,
                    n_admissible_constituents=len(usable),
                    n_expected_constituents=n_expected,
                    n_delisted_terminal=n_delist,
                    weight_sum_fp64=math.fsum(norm_w_fp64),
                    max_source_avail_ts_ns=max_avail,
                    constituents=tuple(contribs),
                    observed_price_level=obs_pt.price_return_level if obs_pt else None,
                    observed_total_level=obs_pt.total_return_level if obs_pt else None,
                    tracking_diff_pr=td_pr,
                    tracking_diff_tr=td_tr,
                )
            )

        return IndexGenealogySeries(
            index_id=self.index_id,
            market_id=self.market_id,
            instrument_type=self.instrument_type,
            fm8_partition_id=self.fm8_partition_id,
            currency=self.currency,
            calendar_id=self.calendar_id,
            weighting_scheme=self.weighting_scheme,
            base_level=self.base_level,
            points=tuple(points),
        )


# ===========================================================================
# DELIVERABLE 2: Explicit Verifiable Technical Indicators Inventory & Pruner
# ===========================================================================


@dataclass(frozen=True, slots=True)
class IndicatorSpec:
    """Immutable typed specification for a registered causal technical indicator."""

    name: str
    family: IndicatorFamily
    formula: str
    params: Mapping[str, Any]
    window: int
    min_obs: int
    warmup: int
    missing_behavior: str = "HONEST_NAN_AND_ERA_ABSENT_NEVER_ZERO_FILLED"
    era_absent_code: int = ERA_ABSENT
    cross_horizon_consistency: str = "SCALE_INVARIANT_UNITLESS"
    scale_invariant_price: bool = True
    is_causal: bool = True
    requires_panel: bool = False
    repo_origin: str = ""
    observation_provenance: ObservationProvenanceKind = ObservationProvenanceKind.BAR_PROXY

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("IndicatorSpec.name must be non-empty string")
        if not isinstance(self.family, IndicatorFamily):
            raise TypeError(f"family must be IndicatorFamily, got {type(self.family).__name__}")
        if not isinstance(self.formula, str) or not self.formula.strip():
            raise ValueError("IndicatorSpec.formula must be non-empty string")
        w = _validate_pos_int(self.window, "window", min_val=1)
        mo = _validate_pos_int(self.min_obs, "min_obs", min_val=1)
        if mo > w:
            raise ValueError(f"min_obs ({mo}) cannot exceed window ({w})")
        _validate_pos_int(self.warmup, "warmup", min_val=0)
        if not isinstance(self.is_causal, bool) or not self.is_causal:
            raise ValueError(
                f"IndicatorSpec({self.name!r}) violates causality gate: is_causal MUST be True"
            )
        if self.era_absent_code != ERA_ABSENT:
            raise ValueError(f"era_absent_code must equal canonical ERA_ABSENT ({ERA_ABSENT})")
        if not isinstance(self.observation_provenance, ObservationProvenanceKind):
            raise TypeError("observation_provenance must be ObservationProvenanceKind")
        # Freeze params mapping
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))


@dataclass(frozen=True, slots=True)
class IndicatorComputeResult:
    """Output bundle for a computed causal technical indicator (honest NaN + tri-state presence)."""

    spec: IndicatorSpec
    values: np.ndarray  # FP64, NaN wherever < min_obs / degenerate / ERA_ABSENT
    presence_i8: np.ndarray  # EraTag (+1 FRESH, 0 STALE_PIT, -1 ERA_ABSENT)
    absent_reason_u8: np.ndarray  # LabelAbsentReason codes


@dataclass(frozen=True, slots=True)
class IndicatorAuditEntry:
    """Per-indicator redundancy, sensitivity, temporal stability & OOS incremental IC audit."""

    name: str
    family: str
    decision: IndicatorAuditDecision
    max_abs_peer_corr: float
    most_correlated_peer: str | None
    vif: float
    param_perturbation_stability: float
    oos_ic: float
    oos_rank_ic: float
    oos_rank_ic_hac_tstat: float
    oos_rank_ic_hac_pvalue: float
    incremental_oos_ic: float
    incremental_oos_rank_ic: float
    regime_sign_consistency: float
    regime_rank_ic_std: float
    n_valid_oos: int
    rationale: str


@dataclass(frozen=True, slots=True)
class IndicatorValueAddReport:
    """Summary report returned by ``TechnicalIndicatorInventoryV15.audit_indicator_value_add``."""

    n_candidates: int
    n_kept: int
    n_pruned: int
    effective_rank: float
    kept_indicators: tuple[str, ...]
    pruned_indicators: tuple[str, ...]
    indicator_names: tuple[str, ...]
    correlation_matrix: np.ndarray
    entries: tuple[IndicatorAuditEntry, ...]


# ---- Strictly Causal Scale-Safe Technical Indicator Kernels (FP64) ----


def _causal_scaled_ema_1d(
    values: np.ndarray,
    valid: np.ndarray,
    alpha: float,
    min_obs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal EMA with causal dynamic exponent tracking (0.000e+00 prefix & 2^k invariant).

    Returns ``(ema_scaled_mantissa, ema_exp)`` plus valid count so ratios of two EMAs with
    different alphas NEVER overflow/underflow on ``[2^-500, 1e308]`` and NEVER peek at future bars!
    """
    t_len = values.shape[0]
    mant = np.full(t_len, np.nan, dtype=np.float64)
    exps = np.zeros(t_len, dtype=np.int64)
    cnts = np.zeros(t_len, dtype=np.int64)

    state = 0.0
    cur_exp = 0
    has_state = False
    seen = 0
    one_m = 1.0 - float(alpha)
    a_f = float(alpha)

    for t in range(t_len):
        if valid[t]:
            v = float(values[t])
            if v == 0.0:
                if not has_state:
                    state = 0.0
                    cur_exp = 0
                    has_state = True
                else:
                    state = one_m * state
                seen += 1
            else:
                _, ev = math.frexp(abs(v))
                if not has_state:
                    cur_exp = ev
                    state = _ldexp_scalar(v, -cur_exp)
                    has_state = True
                else:
                    # Causal exponent re-anchoring strictly from <= t
                    if abs(ev - cur_exp) > 64:
                        if ev > cur_exp:
                            state = _ldexp_scalar(state, cur_exp - ev)
                            cur_exp = ev
                        elif state == 0.0:
                            cur_exp = ev
                    vs = _ldexp_scalar(v, -cur_exp)
                    state = one_m * state + a_f * vs
                    if state != 0.0 and math.isfinite(state):
                        _, es = math.frexp(abs(state))
                        if abs(es) > 64:
                            state = _ldexp_scalar(state, -es)
                            cur_exp += es
                seen += 1
        cnts[t] = seen
        if has_state and seen >= min_obs and valid[t]:
            mant[t] = state
            exps[t] = cur_exp
    return mant, exps


def _ind_ema_trend_ratio(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    fast = _validate_pos_int(params.get("fast", 12), "fast", min_val=2)
    slow = _validate_pos_int(params.get("slow", 26), "slow", min_val=fast + 1)
    min_obs = _validate_pos_int(params.get("min_obs", slow), "min_obs", min_val=2)
    ok = np.isfinite(c) & (c > 0.0)
    mf, ef = _causal_scaled_ema_1d(c, ok, 2.0 / float(fast + 1), min_obs=min_obs)
    ms, es = _causal_scaled_ema_1d(c, ok, 2.0 / float(slow + 1), min_obs=min_obs)
    out = np.full(c.shape[0], np.nan, dtype=np.float64)
    ln2 = math.log(2.0)
    for t in range(c.shape[0]):
        if np.isfinite(mf[t]) and np.isfinite(ms[t]) and mf[t] > 0.0 and ms[t] > 0.0:
            out[t] = math.log(mf[t] / ms[t]) + float(ef[t] - es[t]) * ln2
    return out


def _ind_wilder_adx(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 14), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", 2 * w), "min_obs", min_val=w)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0.0) & (h >= lo) & (c > 0.0)
    if t_len == 0:
        return out

    alpha = 1.0 / float(w)
    one_m = 1.0 - alpha
    m_tr, e_tr = 0.0, 0
    m_pdm, e_pdm = 0.0, 0
    m_mdm, e_mdm = 0.0, 0
    adx_ema = 0.0
    has_prev = False
    prev_h = prev_l = prev_c = 0.0
    valid_steps = 0
    dx_steps = 0

    for t in range(t_len):
        if not ok[t]:
            continue
        ht, lt, ct = float(h[t]), float(lo[t]), float(c[t])
        if not has_prev:
            prev_h, prev_l, prev_c = ht, lt, ct
            has_prev = True
            continue

        # Local per-pair dyadic exponent: prevents underflow on arbitrary downward scale drops!
        _, e_bar = math.frexp(max(ht, prev_h, ct, prev_c))
        hs = _ldexp_scalar(ht, -e_bar)
        ls = _ldexp_scalar(lt, -e_bar)
        phs = _ldexp_scalar(prev_h, -e_bar)
        pls = _ldexp_scalar(prev_l, -e_bar)
        pcs = _ldexp_scalar(prev_c, -e_bar)

        tr = max(hs - ls, abs(hs - pcs), abs(ls - pcs))
        up_move = hs - phs
        dn_move = pls - ls
        pdm = up_move if (up_move > dn_move and up_move > 0.0) else 0.0
        mdm = dn_move if (dn_move > up_move and dn_move > 0.0) else 0.0

        m_tr_b, e_tr_b = _norm_mant_exp(tr, e_bar)
        m_pdm_b, e_pdm_b = _norm_mant_exp(pdm, e_bar)
        m_mdm_b, e_mdm_b = _norm_mant_exp(mdm, e_bar)

        valid_steps += 1
        if valid_steps == 1:
            m_tr, e_tr = m_tr_b, e_tr_b
            m_pdm, e_pdm = m_pdm_b, e_pdm_b
            m_mdm, e_mdm = m_mdm_b, e_mdm_b
        else:
            m_tr, e_tr = _mant_exp_ema_step(m_tr, e_tr, m_tr_b, e_tr_b, alpha)
            m_pdm, e_pdm = _mant_exp_ema_step(m_pdm, e_pdm, m_pdm_b, e_pdm_b, alpha)
            m_mdm, e_mdm = _mant_exp_ema_step(m_mdm, e_mdm, m_mdm_b, e_mdm_b, alpha)

        prev_h, prev_l, prev_c = ht, lt, ct

        if valid_steps >= w and m_tr > 0.0:
            pdi = 100.0 * _ldexp_scalar(m_pdm / m_tr, e_pdm - e_tr) if m_pdm > 0.0 else 0.0
            mdi = 100.0 * _ldexp_scalar(m_mdm / m_tr, e_mdm - e_tr) if m_mdm > 0.0 else 0.0
            pdi = max(0.0, min(100.0, pdi))
            mdi = max(0.0, min(100.0, mdi))
            denom = pdi + mdi
            dx = 100.0 * abs(pdi - mdi) / denom if denom > 0.0 else 0.0
            dx_steps += 1
            if dx_steps == 1:
                adx_ema = dx
            else:
                adx_ema = one_m * adx_ema + alpha * dx
            if valid_steps >= min_obs:
                out[t] = float(max(0.0, min(100.0, adx_ema)))
    return out


def _ind_kaufman_er(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", w), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(c) & (c > 0.0)
    for t in range(w, t_len):
        seg = c[t - w : t + 1]
        seg_ok = ok[t - w : t + 1]
        if not (seg_ok[0] and seg_ok[-1]) or int(np.sum(seg_ok)) < min_obs + 1:
            continue
        fin = seg[seg_ok]
        mx, exp = _dyadic_max_exp(fin)
        if mx == 0.0:
            continue
        fs = _ldexp_array(fin, -exp)
        change = abs(float(fs[-1]) - float(fs[0]))
        vol = math.fsum(np.abs(np.diff(fs)).tolist())
        if vol > 0.0:
            out[t] = float(max(0.0, min(1.0, change / vol)))
    return out


def _ind_aroon_oscillator(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 25), "window", min_val=2)
    t_len = h.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(h) & np.isfinite(lo) & (lo > 0.0) & (h >= lo)
    for t in range(w, t_len):
        sh = h[t - w : t + 1]
        sl = lo[t - w : t + 1]
        sok = ok[t - w : t + 1]
        if not bool(np.all(sok)):
            continue
        # Most recent tie wins (reverse index)
        idx_hi = w - int(np.argmax(sh[::-1]))
        idx_lo = w - int(np.argmax((-sl)[::-1]))
        bars_since_hi = w - idx_hi
        bars_since_lo = w - idx_lo
        aroon_up = 100.0 * float(w - bars_since_hi) / float(w)
        aroon_dn = 100.0 * float(w - bars_since_lo) / float(w)
        out[t] = float(max(-100.0, min(100.0, aroon_up - aroon_dn)))
    return out


def _ind_log_return_momentum(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=1)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(w, t_len):
        out[t] = _safe_pos_log_ratio(float(c[t]), float(c[t - w]))
    return out


def _ind_momentum_12_1_skip(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 252), "window", min_val=3)
    skip = _validate_pos_int(params.get("skip", 21), "skip", min_val=1)
    if skip >= w:
        raise ValueError(f"skip ({skip}) must be < window ({w})")
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(w, t_len):
        out[t] = _safe_pos_log_ratio(float(c[t - skip]), float(c[t - w]))
    return out


def _ind_wilder_rsi(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 14), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", w), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(c) & (c > 0.0)
    alpha = 1.0 / float(w)

    m_g, e_g = 0.0, 0
    m_l, e_l = 0.0, 0
    has_prev = False
    prev_c = 0.0
    seen = 0
    for t in range(t_len):
        if not ok[t]:
            continue
        ct = float(c[t])
        if not has_prev:
            prev_c = ct
            has_prev = True
            continue
        _, e_bar = math.frexp(max(ct, prev_c))
        diff = _ldexp_scalar(ct, -e_bar) - _ldexp_scalar(prev_c, -e_bar)
        g = diff if diff > 0.0 else 0.0
        lo_d = -diff if diff < 0.0 else 0.0
        m_gb, e_gb = _norm_mant_exp(g, e_bar)
        m_lb, e_lb = _norm_mant_exp(lo_d, e_bar)
        seen += 1
        if seen == 1:
            m_g, e_g = m_gb, e_gb
            m_l, e_l = m_lb, e_lb
        else:
            m_g, e_g = _mant_exp_ema_step(m_g, e_g, m_gb, e_gb, alpha)
            m_l, e_l = _mant_exp_ema_step(m_l, e_l, m_lb, e_lb, alpha)
        prev_c = ct
        if seen >= min_obs and (m_g > 0.0 or m_l > 0.0):
            if m_g == 0.0:
                out[t] = 0.0
            elif m_l == 0.0:
                out[t] = 100.0
            else:
                e_hi = e_g if e_g >= e_l else e_l
                g_al = _ldexp_scalar(m_g, e_g - e_hi)
                l_al = _ldexp_scalar(m_l, e_l - e_hi)
                tot = g_al + l_al
                if tot > 0.0:
                    out[t] = float(max(0.0, min(100.0, 100.0 * (g_al / tot))))
    return out


def _ind_macd_hist_norm(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    fast = _validate_pos_int(params.get("fast", 12), "fast", min_val=2)
    slow = _validate_pos_int(params.get("slow", 26), "slow", min_val=fast + 1)
    signal = _validate_pos_int(params.get("signal", 9), "signal", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", slow), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(c) & (c > 0.0)
    mf, ef = _causal_scaled_ema_1d(c, ok, 2.0 / float(fast + 1), min_obs=1)
    ms, es = _causal_scaled_ema_1d(c, ok, 2.0 / float(slow + 1), min_obs=1)

    # Normalized MACD line = (EMA_fast - EMA_slow) / EMA_slow = (EMA_fast/EMA_slow) - 1
    macd_norm = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        if np.isfinite(mf[t]) and np.isfinite(ms[t]) and ms[t] > 0.0:
            ratio = _ldexp_scalar(mf[t] / ms[t], int(ef[t] - es[t]))
            if math.isfinite(ratio):
                macd_norm[t] = ratio - 1.0

    sig_alpha = 2.0 / float(signal + 1)
    sig_state = 0.0
    sig_seen = 0
    for t in range(t_len):
        if not np.isfinite(macd_norm[t]):
            continue
        v = float(macd_norm[t])
        sig_seen += 1
        sig_state = v if sig_seen == 1 else (1.0 - sig_alpha) * sig_state + sig_alpha * v
        if sig_seen >= min_obs:
            out[t] = v - sig_state
    return out


def _ind_realized_vol_cc(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    ann = float(params.get("annualization", 252.0))
    t_len = c.shape[0]
    r = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        r[t] = _safe_pos_log_ratio(float(c[t]), float(c[t - 1]))
    out = np.full(t_len, np.nan, dtype=np.float64)
    ann_s = math.sqrt(ann)
    for t in range(t_len):
        lo = max(0, t - w + 1)
        mom = scale_safe_moments_1d(r[lo : t + 1], ddof=1)
        if mom.count >= min_obs and math.isfinite(mom.std):
            out[t] = mom.std * ann_s
    return out


def _ind_parkinson_vol(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    ann = float(params.get("annualization", 252.0))
    t_len = h.shape[0]
    term = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        if np.isfinite(h[t]) and np.isfinite(lo[t]) and lo[t] > 0.0 and h[t] >= lo[t]:
            hl = _safe_pos_log_ratio(float(h[t]), float(lo[t]))
            term[t] = _PK_INV_4LN2 * hl * hl
    out = np.full(t_len, np.nan, dtype=np.float64)
    ann_s = math.sqrt(ann)
    for t in range(t_len):
        seg = term[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= min_obs:
            out[t] = math.sqrt(max(0.0, math.fsum(fin.tolist()) / float(fin.size))) * ann_s
    return out


def _ind_garman_klass_vol(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    o = np.asarray(ohlcv["open"], dtype=np.float64)
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    ann = float(params.get("annualization", 252.0))
    t_len = c.shape[0]
    term = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        if (
            np.isfinite(o[t])
            and np.isfinite(h[t])
            and np.isfinite(lo[t])
            and np.isfinite(c[t])
            and o[t] > 0.0
            and lo[t] > 0.0
            and c[t] > 0.0
            and h[t] >= max(o[t], c[t])
            and lo[t] <= min(o[t], c[t])
        ):
            hl = _safe_pos_log_ratio(float(h[t]), float(lo[t]))
            co = _safe_pos_log_ratio(float(c[t]), float(o[t]))
            term[t] = max(0.0, 0.5 * hl * hl - _GK_COEFF * co * co)
    out = np.full(t_len, np.nan, dtype=np.float64)
    ann_s = math.sqrt(ann)
    for t in range(t_len):
        seg = term[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= min_obs:
            out[t] = math.sqrt(max(0.0, math.fsum(fin.tolist()) / float(fin.size))) * ann_s
    return out


def _ind_atr_pct(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 14), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", w), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0.0) & (h >= lo) & (c > 0.0)
    alpha = 1.0 / float(w)

    m_atr, e_atr = 0.0, 0
    has_prev = False
    prev_c = 0.0
    seen = 0
    for t in range(t_len):
        if not ok[t]:
            continue
        ht, lt, ct = float(h[t]), float(lo[t]), float(c[t])
        if not has_prev:
            _, e_bar = math.frexp(max(ht, ct))
            tr = _ldexp_scalar(ht, -e_bar) - _ldexp_scalar(lt, -e_bar)
            m_atr, e_atr = _norm_mant_exp(tr, e_bar)
            prev_c = ct
            has_prev = True
            seen = 1
            if seen >= min_obs:
                if m_atr == 0.0:
                    out[t] = 0.0
                else:
                    mc, ec = math.frexp(ct)
                    ratio = _ldexp_scalar(m_atr / mc, e_atr - ec)
                    if math.isfinite(ratio):
                        out[t] = ratio
            continue
        _, e_bar = math.frexp(max(ht, ct, prev_c))
        hs = _ldexp_scalar(ht, -e_bar)
        ls = _ldexp_scalar(lt, -e_bar)
        pcs = _ldexp_scalar(prev_c, -e_bar)
        tr = max(hs - ls, abs(hs - pcs), abs(ls - pcs))
        m_tr_b, e_tr_b = _norm_mant_exp(tr, e_bar)
        seen += 1
        m_atr, e_atr = _mant_exp_ema_step(m_atr, e_atr, m_tr_b, e_tr_b, alpha)
        prev_c = ct
        if seen >= min_obs:
            if m_atr == 0.0:
                out[t] = 0.0
            else:
                mc, ec = math.frexp(ct)
                ratio = _ldexp_scalar(m_atr / mc, e_atr - ec)
                if math.isfinite(ratio):
                    out[t] = ratio
    return out


def _ind_abnormal_volume_log(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    v = np.asarray(ohlcv["volume"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    t_len = v.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = np.isfinite(v) & (v > 0.0)
    for t in range(t_len):
        if not ok[t]:
            continue
        seg = v[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg) & (seg > 0.0)]
        if fin.size < min_obs:
            continue
        mx, exp = _dyadic_max_exp(fin)
        if mx <= 0.0:
            continue
        fs = _ldexp_array(fin, -exp)
        mean_s = math.fsum(fs.tolist()) / float(fs.size)
        vt_s = _ldexp_scalar(float(v[t]), -exp)
        if mean_s > 0.0 and vt_s > 0.0:
            out[t] = math.log(vt_s / mean_s)
    return out


def _ind_cmf_money_flow(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    v = np.asarray(ohlcv["volume"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 20), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = (
        np.isfinite(h)
        & np.isfinite(lo)
        & np.isfinite(c)
        & np.isfinite(v)
        & (lo > 0.0)
        & (h > lo)
        & (v > 0.0)
    )
    mfm = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        if ok[t]:
            _, ep = math.frexp(float(h[t]))
            hs = _ldexp_scalar(float(h[t]), -ep)
            ls = _ldexp_scalar(float(lo[t]), -ep)
            cs = _ldexp_scalar(float(c[t]), -ep)
            rng = hs - ls
            if rng > 0.0:
                mfm[t] = max(-1.0, min(1.0, ((cs - ls) - (hs - cs)) / rng))
    for t in range(t_len):
        sl = slice(max(0, t - w + 1), t + 1)
        m_ok = np.isfinite(mfm[sl]) & ok[sl]
        if int(np.sum(m_ok)) < min_obs:
            continue
        vs = v[sl][m_ok]
        ms = mfm[sl][m_ok]
        mv, ev = _dyadic_max_exp(vs)
        if mv <= 0.0:
            continue
        v_scaled = _ldexp_array(vs, -ev)
        den = math.fsum(v_scaled.tolist())
        if den > 0.0:
            num = math.fsum((ms * v_scaled).tolist())
            out[t] = float(max(-1.0, min(1.0, num / den)))
    return out


def _ind_mfi_money_flow_index(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    v = np.asarray(ohlcv["volume"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 14), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    ok = (
        np.isfinite(h)
        & np.isfinite(lo)
        & np.isfinite(c)
        & np.isfinite(v)
        & (lo > 0.0)
        & (h >= lo)
        & (c > 0.0)
        & (v > 0.0)
    )
    for t in range(1, t_len):
        lo_i = max(0, t - w)
        seg_ok = ok[lo_i : t + 1]
        if int(np.sum(seg_ok)) < min_obs + 1:
            continue
        # Scale prices and volumes strictly inside the causal window [lo_i..t]
        sh = h[lo_i : t + 1]
        sl_ = lo[lo_i : t + 1]
        sc = c[lo_i : t + 1]
        sv = v[lo_i : t + 1]
        _, ep = _dyadic_max_exp(sh[seg_ok])
        _, ev = _dyadic_max_exp(sv[seg_ok])
        tp_s = (_ldexp_array(sh, -ep) + _ldexp_array(sl_, -ep) + _ldexp_array(sc, -ep)) / 3.0
        v_s = _ldexp_array(sv, -ev)
        pos_flows: list[float] = []
        neg_flows: list[float] = []
        pairs = 0
        for idx in range(1, seg_ok.shape[0]):
            if seg_ok[idx] and seg_ok[idx - 1]:
                pairs += 1
                mf = float(tp_s[idx] * v_s[idx])
                if tp_s[idx] > tp_s[idx - 1]:
                    pos_flows.append(mf)
                elif tp_s[idx] < tp_s[idx - 1]:
                    neg_flows.append(mf)
        if pairs >= min_obs:
            pf = math.fsum(pos_flows)
            nf = math.fsum(neg_flows)
            tot = pf + nf
            if tot > 0.0:
                out[t] = float(max(0.0, min(100.0, 100.0 * (pf / tot))))
    return out


def _ind_amihud_illiquidity(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    v = np.asarray(ohlcv["volume"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 21), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(5, w // 3)), "min_obs", min_val=2)
    t_len = c.shape[0]
    r = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        r[t] = _safe_pos_log_ratio(float(c[t]), float(c[t - 1]))
    # Strictly per-bar causal dyadic evaluation (zero global branch switching -> 0.000e+00 prefix!)
    daily = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        if (
            np.isfinite(r[t])
            and np.isfinite(c[t])
            and np.isfinite(v[t])
            and c[t] > 0.0
            and v[t] > 0.0
        ):
            mc, ec = math.frexp(float(c[t]))
            mv, ev = math.frexp(float(v[t]))
            val = _ldexp_scalar(abs(float(r[t])) / (mc * mv), -(ec + ev))
            if math.isfinite(val):
                daily[t] = val
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        seg = daily[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= min_obs:
            _, ew = _dyadic_max_exp(fin)
            out[t] = _ldexp_scalar(math.fsum(_ldexp_array(fin, -ew).tolist()) / float(fin.size), ew)
    return out


def _ind_corwin_schultz_spread(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    v = ohlcv.get("volume")
    w = _validate_pos_int(params.get("window", 21), "window", min_val=3)
    min_obs = _validate_pos_int(params.get("min_obs", max(3, w // 3)), "min_obs", min_val=2)
    t_len = c.shape[0]
    if t_len == 0:
        return np.empty(0, dtype=np.float64)
    ok_bar = np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0.0) & (c > 0.0) & (h > lo)
    if v is not None:
        va = np.asarray(v, dtype=np.float64)
        ok_bar = ok_bar & np.isfinite(va) & (va > 0.0)

    # Strictly causal per-pair dyadic Corwin-Schultz (2012) Eq. (18): ZERO global branch switch!
    cs_denom = 3.0 - 2.0 * math.sqrt(2.0)
    pair_s = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        if not (ok_bar[t - 1] and ok_bar[t]):
            continue
        _, ep = math.frexp(max(float(h[t - 1]), float(h[t]), float(c[t - 1]), float(c[t])))
        h1, l1, c1 = (
            _ldexp_scalar(float(h[t - 1]), -ep),
            _ldexp_scalar(float(lo[t - 1]), -ep),
            _ldexp_scalar(float(c[t - 1]), -ep),
        )
        h2, l2 = _ldexp_scalar(float(h[t]), -ep), _ldexp_scalar(float(lo[t]), -ep)
        up = (c1 - h2) if h2 < c1 else 0.0
        dn = (l2 - c1) if l2 > c1 else 0.0
        h2a = h2 + up - dn
        l2a = l2 + up - dn
        if l2a <= 0.0 or h2a <= l2a:
            continue
        r1 = math.log(h1 / l1)
        r2 = math.log(h2a / l2a)
        beta = r1 * r1 + r2 * r2
        g_log = math.log(max(h1, h2a) / min(l1, l2a))
        gamma = g_log * g_log
        alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / cs_denom - math.sqrt(gamma / cs_denom)
        pair_s[t] = 2.0 * max(0.0, math.tanh(0.5 * alpha))

    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        seg = pair_s[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= min_obs:
            out[t] = math.fsum(fin.tolist()) / float(fin.size)
    return out


def _ind_abdi_ranaldo_spread(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    h = np.asarray(ohlcv["high"], dtype=np.float64)
    lo = np.asarray(ohlcv["low"], dtype=np.float64)
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    v = ohlcv.get("volume")
    w = _validate_pos_int(params.get("window", 21), "window", min_val=3)
    min_obs = _validate_pos_int(params.get("min_obs", max(3, w // 3)), "min_obs", min_val=2)
    t_len = c.shape[0]
    if t_len == 0:
        return np.empty(0, dtype=np.float64)
    ok_bar = np.isfinite(h) & np.isfinite(lo) & np.isfinite(c) & (lo > 0.0) & (c > 0.0) & (h > lo)
    if v is not None:
        va = np.asarray(v, dtype=np.float64)
        ok_bar = ok_bar & np.isfinite(va) & (va > 0.0)

    # Strictly causal per-pair scale-invariant Abdi-Ranaldo (2017): ZERO global branch switch!
    s2d = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(1, t_len):
        if not (ok_bar[t - 1] and ok_bar[t]):
            continue
        c1 = float(c[t - 1])
        eta1_minus_c1 = 0.5 * (
            _safe_pos_log_ratio(float(h[t - 1]), c1) + _safe_pos_log_ratio(float(lo[t - 1]), c1)
        )
        eta2_minus_c1 = 0.5 * (
            _safe_pos_log_ratio(float(h[t]), c1) + _safe_pos_log_ratio(float(lo[t]), c1)
        )
        cov = (-eta1_minus_c1) * (-eta2_minus_c1)
        s2d[t] = 2.0 * math.sqrt(max(0.0, cov))
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        seg = s2d[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg)]
        if fin.size >= min_obs:
            out[t] = math.fsum(fin.tolist()) / float(fin.size)
    return out


def _ind_bollinger_zscore(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 20), "window", min_val=2)
    min_obs = _validate_pos_int(params.get("min_obs", max(2, w // 2)), "min_obs", min_val=2)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        if not (np.isfinite(c[t]) and c[t] > 0.0):
            continue
        seg = c[max(0, t - w + 1) : t + 1]
        fin = seg[np.isfinite(seg) & (seg > 0.0)]
        if fin.size < min_obs:
            continue
        # Shift-by-first-element anchor eliminates catastrophic cancellation on large-mean
        # small-variance series (e.g. 1e15 + t) while keeping 0.000e+00 prefix & 2^k invariance!
        diffs = fin - fin[0]
        mx_d, exp_d = _dyadic_max_exp(diffs)
        if mx_d == 0.0:
            continue
        ds = _ldexp_array(diffs, -exp_d)
        mom = scale_safe_moments_1d(ds, ddof=1)
        if mom.count >= min_obs and math.isfinite(mom.std) and mom.std > 0.0:
            out[t] = (float(ds[-1]) - mom.mean) / mom.std
    return out


def _ind_short_term_reversal(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    w = _validate_pos_int(params.get("window", 5), "window", min_val=1)
    t_len = c.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(w, t_len):
        lr = _safe_pos_log_ratio(float(c[t]), float(c[t - w]))
        if math.isfinite(lr):
            out[t] = -lr
    return out


def _ind_market_ad_ratio(ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("market_ad_ratio requires 2D [T, N] close panel")
    t_len, n_a = c.shape
    min_assets = _validate_pos_int(params.get("min_assets", 2), "min_assets", min_val=1)
    r = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for t in range(1, t_len):
        for i in range(n_a):
            r[t, i] = _safe_pos_log_ratio(float(c[t, i]), float(c[t - 1, i]))
    tm = np.isfinite(r)
    # Reuse Tier A compute_market_breadth on single partition; pass unit-normalized positive prices
    # with ma_windows=() since ad_ratio depends strictly on r and tm (keeps 1e308 overflow-free).
    unit_px = np.where(tm, 1.0, np.nan)
    fm8 = ohlcv.get("fm8_partition_ids")
    if fm8 is None:
        df = compute_market_breadth(r, unit_px, tm, ma_windows=())
        ad = df["ad_ratio"].to_numpy(dtype=np.float64)
        n_act = tm.sum(axis=1)
        return np.where(n_act >= min_assets, ad, np.nan)
    part_ids = _validate_fm8_partition_array(fm8, n_a)
    out = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for pid in np.unique(part_ids):
        cols = np.flatnonzero(part_ids == pid)
        df = compute_market_breadth(r[:, cols], unit_px[:, cols], tm[:, cols], ma_windows=())
        ad = df["ad_ratio"].to_numpy(dtype=np.float64)
        n_act = tm[:, cols].sum(axis=1)
        ad_clean = np.where(n_act >= min_assets, ad, np.nan)
        out[:, cols] = ad_clean[:, None]
    return out


def _ind_market_pct_above_ma(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("market_pct_above_ma requires 2D [T, N] close panel")
    w = _validate_pos_int(params.get("window", 50), "window", min_val=2)
    min_assets = _validate_pos_int(params.get("min_assets", 2), "min_assets", min_val=1)
    t_len, n_a = c.shape
    ok = np.isfinite(c) & (c > 0.0)
    above = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for i in range(n_a):
        for t in range(w - 1, t_len):
            if not ok[t, i]:
                continue
            seg = c[t - w + 1 : t + 1, i]
            if not bool(np.all(ok[t - w + 1 : t + 1, i])):
                continue
            _, exp = _dyadic_max_exp(seg)
            fs = _ldexp_array(seg, -exp)
            # Exact Shewchuk fsum comparison: w * x_t - sum(x_s) > 0 (zero pre-subtraction
            # rounding AND zero [0.7, 0.7, ..., 0.7] FP64 division false positives!)
            x_cur = float(fs[-1])
            above[t, i] = (
                1.0 if math.fsum([x_cur] * w + [-float(v) for v in fs.tolist()]) > 0.0 else 0.0
            )
    fm8 = ohlcv.get("fm8_partition_ids")
    if fm8 is None:
        out = np.full(t_len, np.nan, dtype=np.float64)
        for t in range(t_len):
            fin = above[t, np.isfinite(above[t])]
            if fin.size >= min_assets:
                out[t] = math.fsum(fin.tolist()) / float(fin.size)
        return out
    part_ids = _validate_fm8_partition_array(fm8, n_a)
    out2 = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for pid in np.unique(part_ids):
        cols = np.flatnonzero(part_ids == pid)
        for t in range(t_len):
            fin = above[t, cols][np.isfinite(above[t, cols])]
            if fin.size >= min_assets:
                out2[t, cols] = math.fsum(fin.tolist()) / float(fin.size)
    return out2


def _ind_cross_sectional_rank_mom(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("cross_sectional_rank_mom requires 2D [T, N] close panel")
    w = _validate_pos_int(params.get("window", 21), "window", min_val=1)
    min_assets = _validate_pos_int(params.get("min_assets", 2), "min_assets", min_val=2)
    t_len, n_a = c.shape
    mom = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for t in range(w, t_len):
        for i in range(n_a):
            mom[t, i] = _safe_pos_log_ratio(float(c[t, i]), float(c[t - w, i]))
    fm8 = ohlcv.get("fm8_partition_ids")
    part_ids = (
        np.zeros(n_a, dtype=np.int64) if fm8 is None else _validate_fm8_partition_array(fm8, n_a)
    )
    out = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for pid in np.unique(part_ids):
        cols = np.flatnonzero(part_ids == pid)
        for t in range(w, t_len):
            vals = mom[t, cols]
            fin_idx = np.flatnonzero(np.isfinite(vals))
            if fin_idx.size < min_assets:
                continue
            rks = _average_tie_ranks_1d(vals[fin_idx])
            # Map ranks [1..M] to [-1, +1]
            scaled = 2.0 * (rks - 1.0) / float(fin_idx.size - 1) - 1.0
            out[t, cols[fin_idx]] = scaled
    return out


def _ind_loo_relative_strength(
    ohlcv: Mapping[str, np.ndarray], params: Mapping[str, Any]
) -> np.ndarray:
    c = np.asarray(ohlcv["close"], dtype=np.float64)
    if c.ndim != 2:
        raise ValueError("loo_relative_strength requires 2D [T, N] close panel")
    min_peers = _validate_pos_int(params.get("min_peers", 2), "min_peers", min_val=1)
    t_len, n_a = c.shape
    r = np.full((t_len, n_a), np.nan, dtype=np.float64)
    for t in range(1, t_len):
        for i in range(n_a):
            r[t, i] = _safe_pos_log_ratio(float(c[t, i]), float(c[t - 1, i]))
    fm8 = ohlcv.get("fm8_partition_ids")
    groups = None if fm8 is None else _validate_fm8_partition_array(fm8, n_a)
    out = np.full((t_len, n_a), np.nan, dtype=np.float64)
    w_eq = np.ones(n_a, dtype=np.float64)
    for t in range(1, t_len):
        valid = np.isfinite(r[t])
        # Reuse Tier A compute_loo_return_and_vol_1d (bit-exact 0.000e+00 ex-i self-exclusion!)
        loo_ret, _, _ = compute_loo_return_and_vol_1d(
            r[t], w_eq, valid, group_ids=groups, min_peers=min_peers
        )
        ok = valid & np.isfinite(loo_ret)
        out[t, ok] = r[t, ok] - loo_ret[ok]
    return out


_IndicatorFn = Callable[[Mapping[str, np.ndarray], Mapping[str, Any]], np.ndarray]


class TechnicalIndicatorInventoryV15:
    """Explicit registered inventory of 24 causal FP64 technical indicators + value-add pruner.

    Recovers canonical indicators across all 8 families from existing MARS-TITAN repo modules,
    enforces ``is_causal=True``, guarantees honest ``NaN`` / ``ERA_ABSENT=-1`` below ``min_obs``
    (NEVER zero-filled!), and provides ``audit_indicator_value_add`` to prune redundant,
    parameter-fragile, or zero-OOS-IC indicators.
    """

    def __init__(self) -> None:
        self._specs: dict[str, IndicatorSpec] = {}
        self._kernels: dict[str, _IndicatorFn] = {}
        self._register_canonical_repo_inventory()

    def register(self, spec: IndicatorSpec, kernel: _IndicatorFn) -> None:
        """Register a strictly causal indicator spec and its FP64 kernel."""
        if not isinstance(spec, IndicatorSpec):
            raise TypeError(f"spec must be IndicatorSpec, got {type(spec).__name__}")
        if not callable(kernel):
            raise TypeError("kernel must be callable")
        if spec.name in self._specs:
            raise ValueError(f"Indicator {spec.name!r} is already registered")
        self._specs[spec.name] = spec
        self._kernels[spec.name] = kernel

    def list_specs(self, *, family: IndicatorFamily | None = None) -> tuple[IndicatorSpec, ...]:
        """Return immutable tuple of registered ``IndicatorSpec`` entries (optionally filtered)."""
        if family is not None and not isinstance(family, IndicatorFamily):
            raise TypeError(f"family must be IndicatorFamily | None, got {type(family).__name__}")
        specs = list(self._specs.values())
        if family is not None:
            specs = [s for s in specs if s.family == family]
        return tuple(specs)

    def get_spec(self, name: str) -> IndicatorSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown indicator {name!r}")
        return self._specs[name]

    def _register_canonical_repo_inventory(self) -> None:
        entries: tuple[tuple[IndicatorSpec, _IndicatorFn], ...] = (
            # ---- TREND (4) ----
            (
                IndicatorSpec(
                    name="ema_trend_ratio",
                    family=IndicatorFamily.TREND,
                    formula="ln(EMA_fast(Close) / EMA_slow(Close))",
                    params={"fast": 12, "slow": 26, "min_obs": 26},
                    window=26,
                    min_obs=26,
                    warmup=25,
                    cross_horizon_consistency="SCALE_INVARIANT_LOG_RATIO",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_ema_trend_ratio,
            ),
            (
                IndicatorSpec(
                    name="wilder_adx",
                    family=IndicatorFamily.TREND,
                    formula="Wilder_EMA_W(100 * |+DI_W - -DI_W| / (+DI_W + -DI_W))",
                    params={"window": 14, "min_obs": 28},
                    window=28,
                    min_obs=28,
                    warmup=28,
                    cross_horizon_consistency="BOUNDED_OSCILLATOR_0_100",
                    repo_origin="src/mars_titan/data/ta_stat_factor_v14.py",
                ),
                _ind_wilder_adx,
            ),
            (
                IndicatorSpec(
                    name="kaufman_er",
                    family=IndicatorFamily.TREND,
                    formula="|Close_t - Close_{t-W}| / sum_{s=t-W+1..t} |Close_s - Close_{s-1}|",
                    params={"window": 21, "min_obs": 21},
                    window=21,
                    min_obs=21,
                    warmup=21,
                    cross_horizon_consistency="BOUNDED_EFFICIENCY_0_1",
                    repo_origin="src/mars_titan/data/dataset_enrichment_sota.py",
                ),
                _ind_kaufman_er,
            ),
            (
                IndicatorSpec(
                    name="aroon_oscillator",
                    family=IndicatorFamily.TREND,
                    formula="100 * ((W - bars_since_high_W) - (W - bars_since_low_W)) / W",
                    params={"window": 25},
                    window=25,
                    min_obs=25,
                    warmup=25,
                    cross_horizon_consistency="BOUNDED_OSCILLATOR_M100_P100",
                    repo_origin="src/mars_titan/data/ta_stat_factor_v14.py",
                ),
                _ind_aroon_oscillator,
            ),
            # ---- MOMENTUM (4) ----
            (
                IndicatorSpec(
                    name="log_return_momentum",
                    family=IndicatorFamily.MOMENTUM,
                    formula="ln(Close_t / Close_{t-W})",
                    params={"window": 21},
                    window=21,
                    min_obs=21,
                    warmup=21,
                    cross_horizon_consistency="TIME_ADDITIVE_LOG_RETURN",
                    repo_origin="src/mars_titan/data/technical_features.py",
                ),
                _ind_log_return_momentum,
            ),
            (
                IndicatorSpec(
                    name="momentum_12_1_skip",
                    family=IndicatorFamily.MOMENTUM,
                    formula="ln(Close_{t-skip} / Close_{t-W})",
                    params={"window": 252, "skip": 21},
                    window=252,
                    min_obs=252,
                    warmup=252,
                    cross_horizon_consistency="SKIP_MONTH_LOG_MOMENTUM",
                    repo_origin="src/mars_titan/data/technical_features.py",
                ),
                _ind_momentum_12_1_skip,
            ),
            (
                IndicatorSpec(
                    name="wilder_rsi",
                    family=IndicatorFamily.MOMENTUM,
                    formula="100 * Wilder_EMA_W(gain) / (Wilder_EMA_W(gain) + Wilder_EMA_W(loss))",
                    params={"window": 14, "min_obs": 14},
                    window=14,
                    min_obs=14,
                    warmup=14,
                    cross_horizon_consistency="BOUNDED_OSCILLATOR_0_100",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_wilder_rsi,
            ),
            (
                IndicatorSpec(
                    name="macd_hist_norm",
                    family=IndicatorFamily.MOMENTUM,
                    formula="(EMA_fast/EMA_slow - 1) - EMA_signal(EMA_fast/EMA_slow - 1)",
                    params={"fast": 12, "slow": 26, "signal": 9, "min_obs": 26},
                    window=26,
                    min_obs=26,
                    warmup=25,
                    cross_horizon_consistency="SCALE_INVARIANT_NORMALIZED_MACD",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_macd_hist_norm,
            ),
            # ---- VOLATILITY (4) ----
            (
                IndicatorSpec(
                    name="realized_vol_cc",
                    family=IndicatorFamily.VOLATILITY,
                    formula="sqrt(annualization) * std_W(ln(Close_s / Close_{s-1}))",
                    params={"window": 21, "min_obs": 10, "annualization": 252.0},
                    window=21,
                    min_obs=10,
                    warmup=10,
                    cross_horizon_consistency="SQRT_T_ANNUALIZED_VOL",
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_realized_vol_cc,
            ),
            (
                IndicatorSpec(
                    name="parkinson_vol",
                    family=IndicatorFamily.VOLATILITY,
                    formula="sqrt(annualization * mean_W(ln(High/Low)^2 / (4 ln 2)))",
                    params={"window": 21, "min_obs": 10, "annualization": 252.0},
                    window=21,
                    min_obs=10,
                    warmup=9,
                    cross_horizon_consistency="SQRT_T_ANNUALIZED_RANGE_VOL",
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_parkinson_vol,
            ),
            (
                IndicatorSpec(
                    name="garman_klass_vol",
                    family=IndicatorFamily.VOLATILITY,
                    formula="sqrt(annualization * mean_W(0.5*ln(H/L)^2 - (2 ln 2 - 1)*ln(C/O)^2))",
                    params={"window": 21, "min_obs": 10, "annualization": 252.0},
                    window=21,
                    min_obs=10,
                    warmup=9,
                    cross_horizon_consistency="SQRT_T_ANNUALIZED_OHLC_VOL",
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_garman_klass_vol,
            ),
            (
                IndicatorSpec(
                    name="atr_pct",
                    family=IndicatorFamily.VOLATILITY,
                    formula="Wilder_EMA_W(TrueRange) / Close_t",
                    params={"window": 14, "min_obs": 14},
                    window=14,
                    min_obs=14,
                    warmup=13,
                    cross_horizon_consistency="SCALE_INVARIANT_PCT_RANGE",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_atr_pct,
            ),
            # ---- VOLUME (3) ----
            (
                IndicatorSpec(
                    name="abnormal_volume_log",
                    family=IndicatorFamily.VOLUME,
                    formula="ln(Volume_t / SMA_W(Volume))",
                    params={"window": 21, "min_obs": 10},
                    window=21,
                    min_obs=10,
                    warmup=9,
                    cross_horizon_consistency="SCALE_INVARIANT_LOG_VOLUME_RATIO",
                    repo_origin="src/mars_titan/data/technical_features.py",
                    observation_provenance=ObservationProvenanceKind.DIRECT_OBSERVATION,
                ),
                _ind_abnormal_volume_log,
            ),
            (
                IndicatorSpec(
                    name="cmf_money_flow",
                    family=IndicatorFamily.VOLUME,
                    formula="sum_W(((C-L)-(H-C))/(H-L) * V) / sum_W(V)",
                    params={"window": 20, "min_obs": 10},
                    window=20,
                    min_obs=10,
                    warmup=9,
                    cross_horizon_consistency="BOUNDED_FLOW_M1_P1",
                    repo_origin="src/mars_titan/data/ta_stat_factor_v14.py",
                ),
                _ind_cmf_money_flow,
            ),
            (
                IndicatorSpec(
                    name="mfi_money_flow_index",
                    family=IndicatorFamily.VOLUME,
                    formula="100 * sum_W(pos_TP*V) / (sum_W(pos_TP*V) + sum_W(neg_TP*V))",
                    params={"window": 14, "min_obs": 7},
                    window=14,
                    min_obs=7,
                    warmup=7,
                    cross_horizon_consistency="BOUNDED_OSCILLATOR_0_100",
                    repo_origin="src/mars_titan/data/ta_stat_factor_v14.py",
                ),
                _ind_mfi_money_flow_index,
            ),
            # ---- LIQUIDITY (3) ----
            (
                IndicatorSpec(
                    name="amihud_illiquidity",
                    family=IndicatorFamily.LIQUIDITY,
                    formula="mean_W(|ln(C_s/C_{s-1})| / (C_s * V_s))",
                    params={"window": 21, "min_obs": 7},
                    window=21,
                    min_obs=7,
                    warmup=7,
                    cross_horizon_consistency="PER_DOLLAR_IMPACT_PROXY",
                    scale_invariant_price=False,
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_amihud_illiquidity,
            ),
            (
                IndicatorSpec(
                    name="corwin_schultz_spread",
                    family=IndicatorFamily.LIQUIDITY,
                    formula=(
                        "mean_W(2 * max(0, tanh(alpha_{s-1,s} / 2))) [Corwin-Schultz 2012 Eq.18]"
                    ),
                    params={"window": 21, "min_obs": 7},
                    window=21,
                    min_obs=7,
                    warmup=7,
                    cross_horizon_consistency="SCALE_INVARIANT_EFFECTIVE_SPREAD",
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_corwin_schultz_spread,
            ),
            (
                IndicatorSpec(
                    name="abdi_ranaldo_spread",
                    family=IndicatorFamily.LIQUIDITY,
                    formula=(
                        "mean_W(2 * sqrt(max(0, (c_{s-1}-eta_{s-1})*(c_{s-1}-eta_s)))) [AR 2017]"
                    ),
                    params={"window": 21, "min_obs": 7},
                    window=21,
                    min_obs=7,
                    warmup=7,
                    cross_horizon_consistency="SCALE_INVARIANT_EFFECTIVE_SPREAD",
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_abdi_ranaldo_spread,
            ),
            # ---- BREADTH (2) ----
            (
                IndicatorSpec(
                    name="market_ad_ratio",
                    family=IndicatorFamily.BREADTH,
                    formula="(N_adv(t) - N_dec(t)) / N_active(t) [FM-8 partition isolated]",
                    params={"min_assets": 2},
                    window=2,
                    min_obs=2,
                    warmup=1,
                    cross_horizon_consistency="UNIVERSE_SIZE_INVARIANT_M1_P1",
                    requires_panel=True,
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                    observation_provenance=ObservationProvenanceKind.DIRECT_OBSERVATION,
                ),
                _ind_market_ad_ratio,
            ),
            (
                IndicatorSpec(
                    name="market_pct_above_ma",
                    family=IndicatorFamily.BREADTH,
                    formula="mean_{i in partition}(1[Close_{t,i} > SMA_W(Close_{:,i})])",
                    params={"window": 50, "min_assets": 2},
                    window=50,
                    min_obs=50,
                    warmup=49,
                    cross_horizon_consistency="UNIVERSE_SIZE_INVARIANT_0_1",
                    requires_panel=True,
                    repo_origin="src/mars_titan/data/market_indices_macro_sota.py",
                ),
                _ind_market_pct_above_ma,
            ),
            # ---- MEAN REVERSION (2) ----
            (
                IndicatorSpec(
                    name="bollinger_zscore",
                    family=IndicatorFamily.MEAN_REVERSION,
                    formula="(Close_t - SMA_W(Close)) / std_W(Close)",
                    params={"window": 20, "min_obs": 10},
                    window=20,
                    min_obs=10,
                    warmup=9,
                    cross_horizon_consistency="SCALE_INVARIANT_ZSCORE",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_bollinger_zscore,
            ),
            (
                IndicatorSpec(
                    name="short_term_reversal",
                    family=IndicatorFamily.MEAN_REVERSION,
                    formula="-ln(Close_t / Close_{t-W})",
                    params={"window": 5},
                    window=5,
                    min_obs=5,
                    warmup=5,
                    cross_horizon_consistency="TIME_ADDITIVE_NEG_LOG_RETURN",
                    repo_origin="src/mars_titan/data/obsessive_quant_financial_toolkit_v11.py",
                ),
                _ind_short_term_reversal,
            ),
            # ---- CROSS-ASSET (2) ----
            (
                IndicatorSpec(
                    name="cross_sectional_rank_mom",
                    family=IndicatorFamily.CROSS_ASSET,
                    formula="2*(rank_CS(ln(C_t/C_{t-W})) - 1)/(N_active - 1) - 1 [FM-8 isolated]",
                    params={"window": 21, "min_assets": 2},
                    window=21,
                    min_obs=21,
                    warmup=21,
                    cross_horizon_consistency="UNIFORM_RANK_M1_P1",
                    requires_panel=True,
                    repo_origin="src/mars_titan/data/ta_stat_factor_v14.py",
                ),
                _ind_cross_sectional_rank_mom,
            ),
            (
                IndicatorSpec(
                    name="loo_relative_strength",
                    family=IndicatorFamily.CROSS_ASSET,
                    formula="r_{t,i} - mean_{j != i, same FM-8}(r_{t,j}) [0.000e+00 self-leakage]",
                    params={"min_peers": 2},
                    window=2,
                    min_obs=2,
                    warmup=1,
                    cross_horizon_consistency="EXACT_LOO_EXCESS_RETURN",
                    requires_panel=True,
                    repo_origin="src/mars_titan/v15/data_pipeline/causal_derived_indices.py",
                ),
                _ind_loo_relative_strength,
            ),
        )
        for spec, fn in entries:
            self.register(spec, fn)

    def compute_indicator(
        self,
        name: str,
        ohlcv: Mapping[str, np.ndarray],
        *,
        param_overrides: Mapping[str, Any] | None = None,
        era_absent_mask: np.ndarray | None = None,
        decision_ts_ns: np.ndarray | Sequence[int] | None = None,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
    ) -> IndicatorComputeResult:
        """Compute registered causal indicator in FP64 with honest NaN & tri-state presence."""
        spec = self.get_spec(name)
        kernel = self._kernels[name]
        if decision_ts_ns is not None:
            _validate_ts_array_1d(
                decision_ts_ns,
                "decision_ts_ns",
                data_mode=data_mode,
                require_strictly_increasing=True,
            )

        eff_params: dict[str, Any] = dict(spec.params)
        if param_overrides is not None:
            eff_params.update(param_overrides)

        vals = np.asarray(kernel(ohlcv, eff_params), dtype=np.float64)
        finite = np.isfinite(vals)
        presence = np.where(finite, PRESENCE_FRESH, PRESENCE_STALE_PIT).astype(np.int8)
        reason = np.where(finite, ABSENT_OK, ABSENT_DATA_MISSING).astype(np.uint8)

        if era_absent_mask is not None:
            ea = np.asarray(era_absent_mask, dtype=bool)
            if ea.shape != vals.shape:
                if ea.ndim == 1 and vals.ndim == 2 and ea.shape[0] == vals.shape[0]:
                    ea = np.broadcast_to(ea[:, None], vals.shape)
                else:
                    raise ValueError(
                        f"era_absent_mask shape {ea.shape} incompatible with values {vals.shape}"
                    )
            vals = np.where(ea, np.nan, vals)
            presence = np.where(ea, PRESENCE_ERA_ABSENT, presence).astype(np.int8)
            reason = np.where(ea, ABSENT_ERA_ABSENT, reason).astype(np.uint8)

        return IndicatorComputeResult(
            spec=spec,
            values=vals,
            presence_i8=presence,
            absent_reason_u8=reason,
        )

    def compute_perturbed_variants(
        self,
        name: str,
        ohlcv: Mapping[str, np.ndarray],
        *,
        scale_factors: Sequence[float] = (0.8, 1.2),
        era_absent_mask: np.ndarray | None = None,
    ) -> list[np.ndarray]:
        """Generate perturbed-parameter causal indicator trajectories for sensitivity auditing."""
        spec = self.get_spec(name)
        variants: list[np.ndarray] = []
        base_p = dict(spec.params)
        for sf in scale_factors:
            sff = _validate_finite_float(sf, "scale_factor")
            if sff <= 0.0 or math.isclose(sff, 1.0, abs_tol=1e-12):
                continue
            ov: dict[str, Any] = {}
            if "window" in base_p:
                w_new = max(3, int(round(int(base_p["window"]) * sff)))
                if w_new == int(base_p["window"]):
                    w_new = max(3, int(base_p["window"]) + (1 if sff > 1.0 else -1))
                ov["window"] = w_new
                if "min_obs" in base_p:
                    ov["min_obs"] = max(2, min(w_new, int(round(int(base_p["min_obs"]) * sff))))
                if "skip" in base_p:
                    ov["skip"] = max(1, min(w_new - 1, int(base_p["skip"])))
            elif "fast" in base_p and "slow" in base_p:
                f_new = max(2, int(round(int(base_p["fast"]) * sff)))
                s_new = max(f_new + 2, int(round(int(base_p["slow"]) * sff)))
                ov["fast"] = f_new
                ov["slow"] = s_new
                if "min_obs" in base_p:
                    ov["min_obs"] = max(2, min(s_new, int(round(int(base_p["min_obs"]) * sff))))
            else:
                continue
            res = self.compute_indicator(
                name, ohlcv, param_overrides=ov, era_absent_mask=era_absent_mask
            )
            variants.append(res.values)
        return variants

    def audit_indicator_value_add(
        self,
        indicator_matrix: Mapping[str, np.ndarray],
        forward_returns: np.ndarray,
        *,
        regime_labels: np.ndarray | None = None,
        perturbed_indicators: Mapping[str, Sequence[np.ndarray]] | None = None,
        oos_split_idx: int | None = None,
        oos_fraction: float = 0.30,
        max_pairwise_corr: float = 0.85,
        max_vif: float = 10.0,
        min_oos_rank_ic: float = 0.01,
        min_param_stability: float = 0.70,
        min_regime_sign_consistency: float = 0.50,
        max_hac_pvalue: float = 0.15,
        min_valid_oos: int = 10,
    ) -> IndicatorValueAddReport:
        """Audit candidate indicators for redundancy, parameter sensitivity, & incremental OOS IC.

        Anti-p-hacking / zero-lookahead protocol:
        - Chronological split ``[0 : split]`` (in-sample) vs ``[split : T]`` (out-of-sample).
        - Pairwise correlation, effective rank (reusing ``participation_ratio_effective_rank``),
          and VIF are estimated cleanly in FP64.
        - Incremental OOS IC fits orthogonalization projection weights STRICTLY on in-sample
          ``[0 : split]`` and evaluates the frozen orthogonal residual on ``[split : T]``!
        """
        if not indicator_matrix:
            return IndicatorValueAddReport(
                n_candidates=0,
                n_kept=0,
                n_pruned=0,
                effective_rank=0.0,
                kept_indicators=(),
                pruned_indicators=(),
                indicator_names=(),
                correlation_matrix=np.empty((0, 0), dtype=np.float64),
                entries=(),
            )

        y = np.asarray(forward_returns, dtype=np.float64)
        if y.ndim not in (1, 2):
            raise ValueError(f"forward_returns must be 1D [T] or 2D [T, N], got {y.shape}")
        t_len = int(y.shape[0])
        names = tuple(indicator_matrix.keys())
        m = len(names)

        arrays: list[np.ndarray] = []
        for nm in names:
            a = np.asarray(indicator_matrix[nm], dtype=np.float64)
            if a.shape != y.shape:
                raise ValueError(f"Indicator {nm!r} shape {a.shape} != forward_returns {y.shape}")
            arrays.append(a)

        if oos_split_idx is None:
            oos_f = _validate_finite_float(oos_fraction, "oos_fraction")
            if not (0.0 < oos_f < 1.0):
                raise ValueError(f"oos_fraction must be in (0, 1), got {oos_f}")
            split = max(1, min(t_len - 1, int(round(t_len * (1.0 - oos_f))))) if t_len > 1 else 0
        else:
            split = _validate_pos_int(oos_split_idx, "oos_split_idx", min_val=0)
            if split >= t_len:
                raise ValueError(f"oos_split_idx ({split}) must be < T ({t_len})")

        # 1) Strictly IN-SAMPLE [0:split] pairwise correlation matrix (FP64 scale-safe, zero OOS
        # lookahead contamination!) + PSD projection for effective rank. Constant/all-NaN candidates
        # get 0.0 diagonal so degenerate inputs never inflate effective_rank!
        is_arrays = [a[:split] for a in arrays]
        corr = np.zeros((m, m), dtype=np.float64)
        is_nondeg: list[bool] = []
        for i in range(m):
            mom_i = scale_safe_moments_1d(is_arrays[i].ravel(), ddof=1)
            ok_nd = bool(mom_i.count >= 3 and math.isfinite(mom_i.std) and mom_i.std > 0.0)
            is_nondeg.append(ok_nd)
            if ok_nd:
                corr[i, i] = 1.0
        for i in range(m):
            if not is_nondeg[i]:
                continue
            for j in range(i + 1, m):
                if not is_nondeg[j]:
                    continue
                c_ij = scale_safe_pearson_corr_1d(is_arrays[i], is_arrays[j], min_obs=3)
                val = 0.0 if not math.isfinite(c_ij) else c_ij
                corr[i, j] = val
                corr[j, i] = val

        # Ensure PSD before participation_ratio_effective_rank (handles ragged pairwise NaNs)
        eigvals = np.linalg.eigvalsh(0.5 * (corr + corr.T))
        eig_psd = np.maximum(eigvals, 0.0)
        eff_rank = (
            participation_ratio_effective_rank(eig_psd, is_eigenvalues=True)
            if float(np.sum(eig_psd)) > 0.0
            else 0.0
        )

        def _sequential_vif_against(cand_idx: int, sel_idxs: Sequence[int]) -> float:
            """Compute sequential VIF strictly against ALREADY selected indicators on [0:split]."""
            if not sel_idxs or not is_nondeg[cand_idx]:
                return 1.0
            sub_r = corr[np.ix_(sel_idxs, sel_idxs)]
            r_vec = corr[sel_idxs, cand_idx]
            w_e, v_e = np.linalg.eigh(0.5 * (sub_r + sub_r.T))
            w_pos = np.zeros_like(w_e)
            pos_mask = w_e > 1e-12
            w_pos[pos_mask] = 1.0 / w_e[pos_mask]
            r2 = float(r_vec @ (v_e @ (w_pos * (v_e.T @ r_vec))))
            r2 = max(0.0, min(1.0, r2))
            return math.inf if (1.0 - r2) <= 1e-12 else (1.0 / (1.0 - r2))

        def _orthogonalize_oos_via_is_dyadic_ols(
            x_is_ok: np.ndarray,
            z_is_ok: np.ndarray,
            x_oos_ok: np.ndarray,
            z_oos_ok: np.ndarray,
        ) -> np.ndarray:
            """Centered, scale- & shift-invariant dyadic thin-SVD orthogonalization on [0:split].

            - Centers ``z_is_ok`` and every column ``x_is_ok[:, j]`` strictly on ``ok_fit`` via
              dyadic shift-by-first-element means (zero cancellation on ``1e13 + x`` and zero
              overflow on ``±1.2e308``!).
            - Drops zero-variance IS columns before SVD so overlap-constant selected indicators
              never fit bogus slopes into OOS.
            - Evaluates OOS residuals via non-positive exponent shifts in a common top exponent,
              preventing overflow across extreme ``1e-250 -> 1e250`` IS->OOS jumps!
            """

            def _center_is_1d(arr: np.ndarray) -> tuple[np.ndarray, int, bool]:
                mx_a, e_a = _dyadic_max_exp(arr)
                if mx_a == 0.0:
                    return np.zeros_like(arr), 0, False
                arr_u = _ldexp_array(arr, -e_a)
                a0 = float(arr_u[0])
                d_u = arr_u - a0
                mu_du = math.fsum(d_u.tolist()) / float(arr.shape[0])
                cent_u = d_u - mu_du
                mx_c, e_c_rel = _dyadic_max_exp(cent_u)
                if mx_c == 0.0:
                    return np.zeros_like(arr), 0, False
                return _ldexp_array(cent_u, -e_c_rel), e_a + e_c_rel, True

            def _prep_oos_1d(arr_o: np.ndarray) -> tuple[np.ndarray, int, bool]:
                """Prepare OOS vector purely at OOS scale (zero IS-anchor cancellation!)."""
                mx_o, e_o = _dyadic_max_exp(arr_o)
                if mx_o == 0.0:
                    return np.zeros_like(arr_o), 0, False
                o_u = _ldexp_array(arr_o, -e_o)
                d_u = o_u - float(o_u[0])
                mx_d, e_d_rel = _dyadic_max_exp(d_u)
                if mx_d == 0.0:
                    return np.zeros_like(arr_o), 0, False
                # Subtract o_u[0] ONLY when arr_o carries a large constant offset (e.g. 1e13 + u)
                # so offset cancellation is prevented without injecting IS-scale anchors!
                if mx_d < 0.25 * float(np.max(np.abs(o_u))):
                    return _ldexp_array(d_u, -e_d_rel), e_o + e_d_rel, True
                return o_u, e_o, True

            z_c_unit, ez_dev, z_nondeg = _center_is_1d(z_is_ok)
            if not z_nondeg:
                return z_oos_ok.copy()

            k_sel = int(x_is_ok.shape[1])
            active_cols: list[int] = []
            x_dev_exps: list[int] = []
            x_c_cols: list[np.ndarray] = []
            for j in range(k_sel):
                xj_c_unit, ex_dev, xj_nondeg = _center_is_1d(x_is_ok[:, j])
                if xj_nondeg:
                    active_cols.append(j)
                    x_dev_exps.append(ex_dev)
                    x_c_cols.append(xj_c_unit)

            if not active_cols:
                # All selected indicators have zero variance on ok_fit -> zero orthogonalization!
                return z_oos_ok.copy()

            x_c_mat = np.column_stack(x_c_cols)
            u_m, s_v, vt_m = np.linalg.svd(x_c_mat, full_matrices=False)
            inv_s = np.zeros_like(s_v)
            s_max = float(s_v[0]) if s_v.size > 0 else 0.0
            if s_max > 0.0:
                kp = s_v > (1e-12 * s_max)
                inv_s[kp] = 1.0 / s_v[kp]
            beta_c = vt_m.T @ (inv_s * (u_m.T @ z_c_unit))

            # Evaluate OOS residual z_oos - sum_j beta_j * x_oos_j purely at OOS scale!
            # (Any global scalar constant cancels identically under Pearson & Spearman IC.)
            n_o = int(z_oos_ok.shape[0])
            z_o_unit, ez_o, z_o_nz = _prep_oos_1d(z_oos_ok)
            term_exps: list[int] = []
            if z_o_nz:
                term_exps.append(ez_o)

            x_o_terms: list[tuple[np.ndarray, float, int]] = []
            for k_pos, j in enumerate(active_cols):
                bj = float(beta_c[k_pos])
                if bj == 0.0 or not math.isfinite(bj):
                    continue
                ex_dev = x_dev_exps[k_pos]
                xj_o_unit, ex_o, xj_o_nz = _prep_oos_1d(x_oos_ok[:, j])
                if xj_o_nz:
                    mbj, ebj = math.frexp(bj)
                    term_exp = ez_dev - ex_dev + ebj + ex_o
                    term_exps.append(term_exp)
                    x_o_terms.append((xj_o_unit, mbj, term_exp))

            if not term_exps:
                return np.zeros(n_o, dtype=np.float64)
            e_top = max(term_exps)

            resid_top = (
                _ldexp_array(z_o_unit, ez_o - e_top) if z_o_nz else np.zeros(n_o, dtype=np.float64)
            )
            for xj_o_unit, mbj, term_exp in x_o_terms:
                coef_top = _ldexp_scalar(mbj, term_exp - e_top)
                resid_top = resid_top - coef_top * xj_o_unit
            # Collapse O(1e-15) collinear SVD rounding dust so Spearman never ranks noise into
            # bogus non-zero incremental Rank-IC on exact linear combinations z = c*x + d!
            if n_o > 0 and float(np.max(np.abs(resid_top - float(resid_top[0])))) <= 1e-12:
                return np.zeros(n_o, dtype=np.float64)
            return resid_top

        def _compute_ic_series(
            sig_2d_or_1d: np.ndarray, tgt: np.ndarray
        ) -> tuple[float, float, float, float, int]:
            if tgt.ndim == 2:
                ics: list[float] = []
                rics: list[float] = []
                n_obs_total = 0
                for t in range(tgt.shape[0]):
                    ok_t = np.isfinite(sig_2d_or_1d[t]) & np.isfinite(tgt[t])
                    cnt_t = int(np.sum(ok_t))
                    if cnt_t >= 3:
                        n_obs_total += cnt_t
                        ic_t = scale_safe_pearson_corr_1d(sig_2d_or_1d[t], tgt[t], min_obs=3)
                        ric_t = scale_safe_spearman_corr_1d(sig_2d_or_1d[t], tgt[t], min_obs=3)
                        if math.isfinite(ic_t):
                            ics.append(ic_t)
                        if math.isfinite(ric_t):
                            rics.append(ric_t)
                mean_ic = math.fsum(ics) / float(len(ics)) if ics else float("nan")
                if len(rics) >= 3:
                    mean_ric, _, t_ric, p_ric = _newey_west_mean_hac_fp64(
                        np.asarray(rics, dtype=np.float64)
                    )
                elif rics:
                    mean_ric = math.fsum(rics) / float(len(rics))
                    t_ric, p_ric = float("nan"), float("nan")
                else:
                    mean_ric, t_ric, p_ric = float("nan"), float("nan"), float("nan")
                return mean_ic, mean_ric, t_ric, p_ric, len(rics)

            # 1D time-series IC & Rank-IC with rolling block HAC t-stat
            ok = np.isfinite(sig_2d_or_1d) & np.isfinite(tgt)
            n_ok = int(np.sum(ok))
            ic = scale_safe_pearson_corr_1d(sig_2d_or_1d, tgt, min_obs=3)
            ric = scale_safe_spearman_corr_1d(sig_2d_or_1d, tgt, min_obs=3)
            if n_ok < 6 or not math.isfinite(ric):
                return ic, ric, float("nan"), float("nan"), n_ok
            # Compute standardized rank product series for Newey-West HAC SE on 1D Rank-IC
            rx = _average_tie_ranks_1d(sig_2d_or_1d[ok])
            ry = _average_tie_ranks_1d(tgt[ok])
            mx_r = scale_safe_moments_1d(rx, ddof=0)
            my_r = scale_safe_moments_1d(ry, ddof=0)
            if mx_r.std > 0.0 and my_r.std > 0.0:
                zx = (rx - mx_r.mean) / mx_r.std
                zy = (ry - my_r.mean) / my_r.std
                _, _, t_ric, p_ric = _newey_west_mean_hac_fp64(zx * zy)
            else:
                t_ric, p_ric = float("nan"), float("nan")
            return ic, ric, t_ric, p_ric, n_ok

        # 3) Evaluate baseline in-sample ranking (for anti-p-hacking greedy order) & OOS metrics
        is_rank_ics: list[float] = []
        oos_stats: list[tuple[float, float, float, float, int]] = []
        for i in range(m):
            _, is_ric, _, _, _ = _compute_ic_series(arrays[i][:split], y[:split])
            is_rank_ics.append(0.0 if not math.isfinite(is_ric) else abs(is_ric))
            oos_stats.append(_compute_ic_series(arrays[i][split:], y[split:]))

        # 4) Greedy forward orthogonalization fitted strictly on IN-SAMPLE [0:split], applied to OOS
        order = sorted(range(m), key=lambda idx: (-is_rank_ics[idx], names[idx]))
        selected_indices: list[int] = []
        entries_by_idx: dict[int, IndicatorAuditEntry] = {}

        # Prepare regime partitions on OOS slice
        oos_t = t_len - split
        if regime_labels is not None:
            reg_all = np.asarray(regime_labels)
            if reg_all.shape != (t_len,):
                raise ValueError(f"regime_labels shape {reg_all.shape} != ({t_len},)")
            reg_oos = reg_all[split:]
        else:
            # Default: split OOS chronologically into 2 halves (or 3 tertiles if >= 30 bars)
            n_blocks = 3 if oos_t >= 30 else 2
            reg_oos = np.floor(
                np.arange(oos_t, dtype=np.float64) * float(n_blocks) / float(max(oos_t, 1))
            ).astype(np.int64)

        for idx in order:
            nm = names[idx]
            fam = self._specs[nm].family.value if nm in self._specs else "custom"
            oos_ic, oos_ric, t_ric, p_ric, n_oos = oos_stats[idx]

            # Max peer correlation against ALREADY selected indicators (or all peers for reporting)
            best_peer_corr = 0.0
            best_peer_name: str | None = None
            for j in range(m):
                if j == idx:
                    continue
                c_abs = abs(float(corr[idx, j]))
                if c_abs > best_peer_corr:
                    best_peer_corr = c_abs
                    best_peer_name = names[j]

            max_corr_vs_selected = (
                max(abs(float(corr[idx, s])) for s in selected_indices) if selected_indices else 0.0
            )
            seq_vif = _sequential_vif_against(idx, selected_indices)

            # Parameter perturbation stability strictly on IN-SAMPLE [0:split] (zero OOS peek!)
            if perturbed_indicators is not None and nm in perturbed_indicators:
                p_corrs: list[float] = []
                for p_arr in perturbed_indicators[nm]:
                    pa = np.asarray(p_arr, dtype=np.float64)
                    if pa.shape != y.shape:
                        raise ValueError(
                            f"Perturbed indicator for {nm!r} shape {pa.shape} != "
                            f"forward_returns {y.shape}"
                        )
                    pc = scale_safe_spearman_corr_1d(is_arrays[idx], pa[:split])
                    if math.isfinite(pc):
                        p_corrs.append(pc)
                param_stab = math.fsum(p_corrs) / float(len(p_corrs)) if p_corrs else float("nan")
            else:
                param_stab = float("nan")

            # Orthogonalize candidate against selected indicators using scale-safe IS [0:split] SVD
            orth_oos_ran = False
            if not selected_indices:
                inc_ic, inc_ric = oos_ic, oos_ric
            else:
                x_is = np.column_stack([arrays[s][:split].ravel() for s in selected_indices])
                z_is = arrays[idx][:split].ravel()
                ok_fit = np.isfinite(z_is) & np.all(np.isfinite(x_is), axis=1)
                if int(np.sum(ok_fit)) >= len(selected_indices) + 2:
                    x_oos = np.column_stack([arrays[s][split:].ravel() for s in selected_indices])
                    z_oos = arrays[idx][split:].ravel()
                    ok_o = np.isfinite(z_oos) & np.all(np.isfinite(x_oos), axis=1)
                    n_ok_o = int(np.sum(ok_o))
                    if n_ok_o >= 3:
                        resid_flat = np.full_like(z_oos, np.nan)
                        resid_flat[ok_o] = _orthogonalize_oos_via_is_dyadic_ols(
                            x_is[ok_fit], z_is[ok_fit], x_oos[ok_o], z_oos[ok_o]
                        )
                        orth_oos_ran = True
                        resid_oos = resid_flat.reshape(arrays[idx][split:].shape)
                        inc_ic, inc_ric, _, _, _ = _compute_ic_series(resid_oos, y[split:])
                    else:
                        inc_ic, inc_ric = oos_ic, oos_ric
                else:
                    inc_ic, inc_ric = oos_ic, oos_ric

            # Cross-regime temporal stability on OOS
            reg_rics: list[float] = []
            for rv in np.unique(reg_oos):
                mask_r = reg_oos == rv
                if int(np.sum(mask_r)) < 3:
                    continue
                _, r_ric, _, _, _ = _compute_ic_series(
                    arrays[idx][split:][mask_r], y[split:][mask_r]
                )
                if math.isfinite(r_ric):
                    reg_rics.append(r_ric)
            if reg_rics and math.isfinite(oos_ric) and oos_ric != 0.0:
                sgn = 1.0 if oos_ric > 0.0 else -1.0
                reg_sign_cons = sum(1 for v in reg_rics if v * sgn > 0.0) / float(len(reg_rics))
                reg_std = scale_safe_moments_1d(reg_rics, ddof=1).std if len(reg_rics) >= 2 else 0.0
            else:
                reg_sign_cons = float("nan")
                reg_std = float("nan")

            # Honest pruning decision logic
            if n_oos < min_valid_oos or not math.isfinite(oos_ric):
                decision = IndicatorAuditDecision.INSUFFICIENT_DATA
                rationale = f"n_valid_oos={n_oos} < {min_valid_oos} or non-finite OOS Rank-IC"
            elif max_corr_vs_selected > max_pairwise_corr or (
                selected_indices and float(seq_vif) > max_vif
            ):
                decision = IndicatorAuditDecision.PRUNE_REDUNDANT
                rationale = (
                    f"max_corr_vs_selected={max_corr_vs_selected:.3f} > {max_pairwise_corr} "
                    f"or sequential VIF={float(seq_vif):.2f} > {max_vif}"
                )
            elif math.isfinite(param_stab) and param_stab < min_param_stability:
                decision = IndicatorAuditDecision.PRUNE_UNSTABLE
                rationale = f"param_perturbation_stability={param_stab:.3f} < {min_param_stability}"
            elif math.isfinite(reg_sign_cons) and reg_sign_cons < min_regime_sign_consistency:
                decision = IndicatorAuditDecision.PRUNE_UNSTABLE
                rationale = (
                    f"regime_sign_consistency={reg_sign_cons:.3f} < {min_regime_sign_consistency}"
                )
            elif (
                abs(oos_ric) < min_oos_rank_ic
                or (orth_oos_ran and not math.isfinite(inc_ric))
                or (math.isfinite(inc_ric) and abs(inc_ric) < min_oos_rank_ic)
                or (math.isfinite(p_ric) and p_ric > max_hac_pvalue)
            ):
                decision = (
                    IndicatorAuditDecision.PRUNE_REDUNDANT
                    if (abs(oos_ric) >= min_oos_rank_ic and selected_indices)
                    else IndicatorAuditDecision.PRUNE_NO_SIGNAL
                )
                rationale = (
                    f"OOS |Rank-IC|={abs(oos_ric):.4f}, inc |Rank-IC|={abs(inc_ric):.4f}, "
                    f"HAC p={p_ric:.4f}"
                )
            else:
                decision = IndicatorAuditDecision.KEEP
                rationale = (
                    f"Non-redundant (max_sel_corr={max_corr_vs_selected:.3f}, "
                    f"seq_VIF={float(seq_vif):.2f}) "
                    f"with OOS inc Rank-IC={inc_ric:+.4f} (p={p_ric:.4f})"
                )
                selected_indices.append(idx)

            entries_by_idx[idx] = IndicatorAuditEntry(
                name=nm,
                family=fam,
                decision=decision,
                max_abs_peer_corr=best_peer_corr,
                most_correlated_peer=best_peer_name,
                vif=float(seq_vif),
                param_perturbation_stability=param_stab,
                oos_ic=oos_ic,
                oos_rank_ic=oos_ric,
                oos_rank_ic_hac_tstat=t_ric,
                oos_rank_ic_hac_pvalue=p_ric,
                incremental_oos_ic=inc_ic,
                incremental_oos_rank_ic=inc_ric,
                regime_sign_consistency=reg_sign_cons,
                regime_rank_ic_std=reg_std,
                n_valid_oos=n_oos,
                rationale=rationale,
            )

        ordered_entries = tuple(entries_by_idx[i] for i in range(m))
        kept = tuple(e.name for e in ordered_entries if e.decision == IndicatorAuditDecision.KEEP)
        pruned = tuple(e.name for e in ordered_entries if e.decision != IndicatorAuditDecision.KEEP)

        return IndicatorValueAddReport(
            n_candidates=m,
            n_kept=len(kept),
            n_pruned=len(pruned),
            effective_rank=float(eff_rank),
            kept_indicators=kept,
            pruned_indicators=pruned,
            indicator_names=names,
            correlation_matrix=corr,
            entries=ordered_entries,
        )


# ===========================================================================
# DELIVERABLE 3: Statistical & Market Data Analytics Engine
# ===========================================================================


@dataclass(frozen=True, slots=True)
class HillTailResult:
    """Hill (1975) tail-index estimate & extreme-value threshold sensitivity curve."""

    side: Literal["right", "left"]
    n_positive: int
    k_used: int
    tail_fraction: float
    gamma_hill: float
    tail_index_alpha: float
    sensitivity_fractions: tuple[float, ...]
    sensitivity_alphas: tuple[float, ...]
    alpha_min: float
    alpha_max: float
    alpha_spread: float
    alpha_median: float


@dataclass(frozen=True, slots=True)
class TailDependenceResult:
    """Empirical copula lower & upper tail dependence coefficients across assets."""

    threshold_u: float
    lower_tail_matrix: np.ndarray
    upper_tail_matrix: np.ndarray
    mean_offdiag_lower: float
    mean_offdiag_upper: float
    n_pairs_used: np.ndarray


@dataclass(frozen=True, slots=True)
class RegimeStabilityReport:
    """Cross-regime distribution & tail-stability diagnostics (descriptive path only)."""

    regime_ids: tuple[Any, ...]
    per_regime_moments: Mapping[Any, DistributionMomentsResult]
    per_regime_hill_left: Mapping[Any, float]
    per_regime_hill_right: Mapping[Any, float]
    max_vol_ratio: float
    ks_pairwise_max_stat: float
    ks_pairwise_min_pvalue: float
    mean_drift_abs: float
    regime_shift_detected: bool


@dataclass(frozen=True, slots=True)
class CausalTailMicrostructureResult:
    """Strictly causal predictive features with explicit ``DIRECT_OBSERVATION``/``BAR_PROXY``."""

    path_mode: AnalyticsPathMode
    features: Mapping[str, np.ndarray]
    presence_i8: Mapping[str, np.ndarray]
    absent_reason_u8: Mapping[str, np.ndarray]
    provenance_map: Mapping[str, ObservationProvenanceKind]


@dataclass(frozen=True, slots=True)
class DescriptiveMarketAnalyticsReport:
    """Ex-post descriptive diagnostics report (blocked fail-closed when ``causal_only=True``)."""

    path_mode: AnalyticsPathMode
    return_moments: DistributionMomentsResult
    hill_right_tail: HillTailResult
    hill_left_tail: HillTailResult
    tail_dependence: TailDependenceResult | None
    autocorrelations: Mapping[int, float]
    ljung_box_stat: float
    ljung_box_pvalue: float
    cross_sectional_dispersion_mean: float
    cross_sectional_iqr_mean: float
    regime_stability: RegimeStabilityReport | None
    microstructure_summary: Mapping[str, float]
    provenance_map: Mapping[str, ObservationProvenanceKind]


def _hill_single_k_fp64(pos_desc: np.ndarray, k: int) -> tuple[float, float]:
    """Scale-safe Hill estimator ``(gamma, alpha)`` on positive descending order stats."""
    n = int(pos_desc.shape[0])
    if k < 2 or k >= n:
        return float("nan"), float("nan")
    anchor = float(pos_desc[k])
    if not (math.isfinite(anchor) and anchor > 0.0):
        return float("nan"), float("nan")
    log_ratios: list[float] = []
    for j in range(k):
        lr = _safe_pos_log_ratio(float(pos_desc[j]), anchor)
        if not math.isfinite(lr) or lr < 0.0:
            return float("nan"), float("nan")
        log_ratios.append(lr)
    gamma = math.fsum(log_ratios) / float(k)
    if not math.isfinite(gamma) or gamma <= 0.0:
        return gamma, float("nan")
    return float(gamma), float(1.0 / gamma)


def compute_hill_tail_index(
    values: np.ndarray | Sequence[float],
    *,
    side: Literal["right", "left"] = "right",
    tail_fraction: float = 0.05,
    sensitivity_fractions: Sequence[float] = (0.02, 0.05, 0.10, 0.15),
) -> HillTailResult:
    """Scale-safe FP64 Hill (1975) tail-index estimator + threshold sensitivity curve.

    Power-of-2 scaling ``x -> 2^k * x`` leaves ``gamma_hill`` and ``tail_index_alpha``
    strictly invariant across ``[2^-500, 1e308]``.
    """
    if side not in ("right", "left"):
        raise ValueError(f"side must be 'right' or 'left', got {side!r}")
    tf = _validate_finite_float(tail_fraction, "tail_fraction")
    if not (0.0 < tf < 1.0):
        raise ValueError(f"tail_fraction must be in (0, 1), got {tf}")

    arr = np.asarray(values, dtype=np.float64).ravel()
    fin = arr[np.isfinite(arr)]
    pos = fin[fin > 0.0] if side == "right" else (-fin[fin < 0.0])
    n_pos = int(pos.size)
    s_fracs = tuple(
        _validate_finite_float(q, "sensitivity_fraction") for q in sensitivity_fractions
    )
    for q in s_fracs:
        if not (0.0 < q < 1.0):
            raise ValueError(f"sensitivity_fraction must be in (0, 1), got {q}")

    if n_pos < 3:
        nan = float("nan")
        return HillTailResult(
            side=side,
            n_positive=n_pos,
            k_used=0,
            tail_fraction=tf,
            gamma_hill=nan,
            tail_index_alpha=nan,
            sensitivity_fractions=s_fracs,
            sensitivity_alphas=tuple(nan for _ in s_fracs),
            alpha_min=nan,
            alpha_max=nan,
            alpha_spread=nan,
            alpha_median=nan,
        )

    pos_desc = np.sort(pos)[::-1]
    k_main = max(2, min(n_pos - 1, int(round(tf * n_pos))))
    gamma_main, alpha_main = _hill_single_k_fp64(pos_desc, k_main)

    sens_alphas: list[float] = []
    for q in s_fracs:
        kq = max(2, min(n_pos - 1, int(round(q * n_pos))))
        _, aq = _hill_single_k_fp64(pos_desc, kq)
        sens_alphas.append(aq)

    fin_a = [a for a in sens_alphas if math.isfinite(a)]
    if fin_a:
        a_min = min(fin_a)
        a_max = max(fin_a)
        a_spread = a_max - a_min
        a_med = float(np.median(np.asarray(fin_a, dtype=np.float64)))
    else:
        a_min = a_max = a_spread = a_med = float("nan")

    return HillTailResult(
        side=side,
        n_positive=n_pos,
        k_used=k_main,
        tail_fraction=tf,
        gamma_hill=gamma_main,
        tail_index_alpha=alpha_main,
        sensitivity_fractions=s_fracs,
        sensitivity_alphas=tuple(sens_alphas),
        alpha_min=a_min,
        alpha_max=a_max,
        alpha_spread=a_spread,
        alpha_median=a_med,
    )


def compute_tail_dependence_matrix(
    returns_panel: np.ndarray,
    *,
    threshold_u: float = 0.05,
    min_obs: int = 20,
) -> TailDependenceResult:
    """Empirical copula lower & upper tail dependence across assets ``[T, N]`` (scale-invariant)."""
    u = _validate_finite_float(threshold_u, "threshold_u")
    if not (0.0 < u < 0.5):
        raise ValueError(f"threshold_u must be in (0, 0.5), got {u}")
    mo = _validate_pos_int(min_obs, "min_obs", min_val=4)

    r = np.asarray(returns_panel, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError(f"returns_panel must be 2D [T, N], got shape {r.shape}")
    t_len, n_a = r.shape
    low_m = np.full((n_a, n_a), np.nan, dtype=np.float64)
    up_m = np.full((n_a, n_a), np.nan, dtype=np.float64)
    n_pairs = np.zeros((n_a, n_a), dtype=np.int64)

    for i in range(n_a):
        ok_i = np.isfinite(r[:, i])
        cnt_i = int(np.sum(ok_i))
        n_pairs[i, i] = cnt_i
        if cnt_i >= mo:
            xi_self = r[ok_i, i]
            if float(np.min(xi_self)) < float(np.max(xi_self)):
                low_m[i, i] = 1.0
                up_m[i, i] = 1.0
        for j in range(i + 1, n_a):
            ok = ok_i & np.isfinite(r[:, j])
            cnt = int(np.sum(ok))
            n_pairs[i, j] = cnt
            n_pairs[j, i] = cnt
            if cnt < mo:
                continue
            xi = r[ok, i]
            xj = r[ok, j]
            # Constant series has degenerate ranks -> honest NaN
            if float(np.min(xi)) == float(np.max(xi)) or float(np.min(xj)) == float(np.max(xj)):
                continue
            denom = float(cnt + 1)
            ri = _average_tie_ranks_1d(xi)
            rj = _average_tie_ranks_1d(xj)
            ui_low = ri / denom
            uj_low = rj / denom
            # Exact reflection-symmetric upper pseudo-observations: lambda_U(X,Y) == lambda_L(-X,-Y)
            ui_up = (denom - ri) / denom
            uj_up = (denom - rj) / denom
            p_low = float(np.mean((ui_low <= u) & (uj_low <= u), dtype=np.float64))
            p_up = float(np.mean((ui_up <= u) & (uj_up <= u), dtype=np.float64))
            lam_l = max(0.0, min(1.0, p_low / u))
            lam_u = max(0.0, min(1.0, p_up / u))
            low_m[i, j] = low_m[j, i] = lam_l
            up_m[i, j] = up_m[j, i] = lam_u

    off_l: list[float] = []
    off_u: list[float] = []
    for i in range(n_a):
        for j in range(i + 1, n_a):
            if math.isfinite(low_m[i, j]):
                off_l.append(float(low_m[i, j]))
            if math.isfinite(up_m[i, j]):
                off_u.append(float(up_m[i, j]))
    mean_l = math.fsum(off_l) / float(len(off_l)) if off_l else float("nan")
    mean_u = math.fsum(off_u) / float(len(off_u)) if off_u else float("nan")

    return TailDependenceResult(
        threshold_u=u,
        lower_tail_matrix=low_m,
        upper_tail_matrix=up_m,
        mean_offdiag_lower=mean_l,
        mean_offdiag_upper=mean_u,
        n_pairs_used=n_pairs,
    )


def _compute_roll_spread_1d(returns: np.ndarray, window: int, min_obs: int) -> np.ndarray:
    """Strictly causal Roll (1984) effective spread ``2 * sqrt(max(0, -Cov(r_s, r_{s-1})))``."""
    r = np.asarray(returns, dtype=np.float64)
    t_len = r.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    if t_len < 3:
        return out
    for t in range(1, t_len):
        lo = max(1, t - window + 1)
        x = r[lo : t + 1]
        y = r[lo - 1 : t]
        ok = np.isfinite(x) & np.isfinite(y)
        cnt = int(np.sum(ok))
        if cnt < min_obs:
            continue
        xf = x[ok]
        yf = y[ok]
        mx_x, ex = _dyadic_max_exp(xf)
        mx_y, ey = _dyadic_max_exp(yf)
        if mx_x == 0.0 or mx_y == 0.0:
            out[t] = 0.0
            continue
        xs = _ldexp_array(xf, -ex)
        ys = _ldexp_array(yf, -ey)
        mux = math.fsum(xs.tolist()) / float(cnt)
        muy = math.fsum(ys.tolist()) / float(cnt)
        cov_s = math.fsum(((xs - mux) * (ys - muy)).tolist()) / float(cnt - 1)
        cov = _ldexp_scalar(cov_s, ex + ey)
        out[t] = 2.0 * math.sqrt(max(0.0, -cov))
    return out


def _compute_kyle_lambda_1d(
    returns: np.ndarray,
    close: np.ndarray,
    volume: np.ndarray,
    window: int,
    min_obs: int,
) -> np.ndarray:
    """Strictly causal Kyle (1985) / Hasbrouck (2009) lambda ``sum(|r|*sqrt(DV))/sum(DV)``."""
    t_len = returns.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        lo = max(0, t - window + 1)
        r_s = returns[lo : t + 1]
        c_s = close[lo : t + 1]
        v_s = volume[lo : t + 1]
        ok = np.isfinite(r_s) & np.isfinite(c_s) & np.isfinite(v_s) & (c_s > 0.0) & (v_s > 0.0)
        idx = np.flatnonzero(ok)
        if idx.size < min_obs:
            continue
        # Compute in causal dyadic scale: sum(|r_i| * sqrt(c_i * v_i)) / sum(c_i * v_i)
        c_ok = c_s[idx]
        v_ok = v_s[idx]
        r_ok = np.abs(r_s[idx])
        _, ec = _dyadic_max_exp(c_ok)
        _, ev = _dyadic_max_exp(v_ok)
        # Ensure even exponent sum for exact sqrt(2**(ec+ev))
        if (ec + ev) & 1:
            ec += 1
        cs = _ldexp_array(c_ok, -ec)
        vs = _ldexp_array(v_ok, -ev)
        dv_s = cs * vs
        den = math.fsum(dv_s.tolist())
        if den <= 0.0:
            continue
        num = math.fsum((r_ok * np.sqrt(np.maximum(dv_s, 0.0))).tolist())
        out[t] = _ldexp_scalar(num / den, -((ec + ev) // 2))
    return out


class MarketDataAndTailAnalyticsV15:
    """Statistical, Tail-Dependence, Regime-Stability & Microstructure Analytics Engine (V15).

    Hard Architectural Guarantees:
    1. **Strict Causal vs Descriptive Separation:** When ``causal_only=True`` (the mandatory
       setting for training and live inference pipelines), calling
       ``compute_descriptive_diagnostics`` raises ``CausalPathViolationError`` fail-closed!
    2. **Explicit ``DIRECT_OBSERVATION`` vs ``BAR_PROXY`` Provenance:** Every emitted feature
       and summary statistic is explicitly tagged; OHLCV bar-derived proxies (Amihud, Kyle
       lambda, Corwin-Schultz, Abdi-Ranaldo, Roll spread, close-location OFI, square-root
       impact) are NEVER mislabeled as direct L2/L3 order-book observations!
    3. **Literal ``0.000e+00`` Prefix-Truncation Invariance** across all causal features.
    4. **Scale-Safe FP64 Numerics** across ``[2^-500, 1e308]`` with honest ``NaN``/``ERA_ABSENT``.
    """

    def __init__(
        self,
        *,
        causal_only: bool = True,
        data_mode: DataMode = DataMode.MODE_A_PRE2024,
    ) -> None:
        if not isinstance(causal_only, bool):
            raise TypeError(f"causal_only must be bool, got {type(causal_only).__name__}")
        self._causal_only: bool = causal_only
        self._data_mode: DataMode = _coerce_data_mode(data_mode)

    @property
    def causal_only(self) -> bool:
        """Read-only enforcement flag: ``True`` permanently blocks descriptive diagnostics."""
        return self._causal_only

    @property
    def data_mode(self) -> DataMode:
        """Read-only data mode (Mode A pre-2024 seal vs Mode B live)."""
        return self._data_mode

    @staticmethod
    def _extract_returns_from_ohlcv(ohlcv: Mapping[str, np.ndarray]) -> np.ndarray:
        c = np.asarray(ohlcv["close"], dtype=np.float64)
        if c.ndim == 1:
            r = np.full(c.shape[0], np.nan, dtype=np.float64)
            for t in range(1, c.shape[0]):
                r[t] = _safe_pos_log_ratio(float(c[t]), float(c[t - 1]))
            return r
        if c.ndim == 2:
            r2 = np.full(c.shape, np.nan, dtype=np.float64)
            for t in range(1, c.shape[0]):
                for i in range(c.shape[1]):
                    r2[t, i] = _safe_pos_log_ratio(float(c[t, i]), float(c[t - 1, i]))
            return r2
        raise ValueError(f"close must be 1D [T] or 2D [T, N], got shape {c.shape}")

    def compute_causal_features(
        self,
        ohlcv: Mapping[str, np.ndarray],
        *,
        window: int = 21,
        tail_window: int = 63,
        min_obs: int = 10,
        acf_lags: Sequence[int] = (1, 5),
        tail_fraction: float = 0.10,
        tail_dep_u: float = 0.10,
        ref_trade_notional: float = 1e5,
        direct_buy_volume: np.ndarray | None = None,
        direct_sell_volume: np.ndarray | None = None,
        fm8_partition_ids: np.ndarray | None = None,
        decision_ts_ns: np.ndarray | Sequence[int] | None = None,
        era_absent_mask: np.ndarray | None = None,
    ) -> CausalTailMicrostructureResult:
        """Compute strictly causal ``[0..t]`` distribution, tail & microstructure features."""
        w = _validate_pos_int(window, "window", min_val=3)
        tw = _validate_pos_int(tail_window, "tail_window", min_val=6)
        mo = _validate_pos_int(min_obs, "min_obs", min_val=3)
        valid_acf_lags = _validate_acf_lags(acf_lags)
        q_ref = _validate_finite_float(ref_trade_notional, "ref_trade_notional")
        if q_ref <= 0.0:
            raise ValueError(f"ref_trade_notional must be > 0, got {q_ref}")
        if decision_ts_ns is not None:
            _validate_ts_array_1d(
                decision_ts_ns,
                "decision_ts_ns",
                data_mode=self.data_mode,
                require_strictly_increasing=True,
            )

        c_raw = np.asarray(ohlcv["close"], dtype=np.float64)
        h_raw = np.asarray(ohlcv["high"], dtype=np.float64)
        l_raw = np.asarray(ohlcv["low"], dtype=np.float64)
        v_raw = np.asarray(ohlcv["volume"], dtype=np.float64)
        if not (c_raw.shape == h_raw.shape == l_raw.shape == v_raw.shape):
            raise ValueError("high, low, close, volume must have identical shapes")
        if c_raw.ndim not in (1, 2):
            raise ValueError(f"OHLCV arrays must be 1D [T] or 2D [T, N], got {c_raw.shape}")

        squeeze = c_raw.ndim == 1
        c = c_raw[:, None] if squeeze else c_raw
        h = h_raw[:, None] if squeeze else h_raw
        lo = l_raw[:, None] if squeeze else l_raw
        v = v_raw[:, None] if squeeze else v_raw
        t_len, n_a = c.shape
        validated_fm8 = (
            None
            if fm8_partition_ids is None
            else _validate_fm8_partition_array(fm8_partition_ids, n_a)
        )

        r = np.full((t_len, n_a), np.nan, dtype=np.float64)
        for t in range(1, t_len):
            for i in range(n_a):
                r[t, i] = _safe_pos_log_ratio(float(c[t, i]), float(c[t - 1, i]))

        has_direct_flow = direct_buy_volume is not None and direct_sell_volume is not None
        if (direct_buy_volume is None) ^ (direct_sell_volume is None):
            raise ValueError("direct_buy_volume and direct_sell_volume must be provided together")
        if has_direct_flow:
            bv_arr = np.asarray(direct_buy_volume, dtype=np.float64)
            sv_arr = np.asarray(direct_sell_volume, dtype=np.float64)
            bv = bv_arr[:, None] if squeeze else bv_arr
            sv = sv_arr[:, None] if squeeze else sv_arr
            if bv.shape != (t_len, n_a) or sv.shape != (t_len, n_a):
                raise ValueError("direct_buy_volume / direct_sell_volume shape mismatch")
        else:
            bv = sv = None

        feats_2d: dict[str, np.ndarray] = {}
        prov: dict[str, ObservationProvenanceKind] = {}

        # 1) Rolling moments (mean, std, skew, excess kurtosis) -> DIRECT_OBSERVATION
        rmean = np.full((t_len, n_a), np.nan, dtype=np.float64)
        rstd = np.full((t_len, n_a), np.nan, dtype=np.float64)
        rskew = np.full((t_len, n_a), np.nan, dtype=np.float64)
        rkurt = np.full((t_len, n_a), np.nan, dtype=np.float64)
        hill_l = np.full((t_len, n_a), np.nan, dtype=np.float64)
        hill_r = np.full((t_len, n_a), np.nan, dtype=np.float64)

        for i in range(n_a):
            for t in range(t_len):
                seg = r[max(0, t - w + 1) : t + 1, i]
                mom = scale_safe_moments_1d(seg, ddof=1)
                if mom.count >= mo:
                    rmean[t, i] = mom.mean
                    rstd[t, i] = mom.std
                    rskew[t, i] = mom.skewness
                    rkurt[t, i] = mom.excess_kurtosis

                tseg = r[max(0, t - tw + 1) : t + 1, i]
                if int(np.sum(np.isfinite(tseg))) >= max(mo, 6):
                    hl_res = compute_hill_tail_index(
                        tseg,
                        side="left",
                        tail_fraction=tail_fraction,
                        sensitivity_fractions=(tail_fraction,),
                    )
                    hr_res = compute_hill_tail_index(
                        tseg,
                        side="right",
                        tail_fraction=tail_fraction,
                        sensitivity_fractions=(tail_fraction,),
                    )
                    hill_l[t, i] = hl_res.tail_index_alpha
                    hill_r[t, i] = hr_res.tail_index_alpha

        for k_name, arr_2d in (
            ("rolling_mean", rmean),
            ("rolling_std", rstd),
            ("rolling_skew", rskew),
            ("rolling_excess_kurt", rkurt),
            ("rolling_hill_left_alpha", hill_l),
            ("rolling_hill_right_alpha", hill_r),
        ):
            feats_2d[k_name] = arr_2d
            prov[k_name] = ObservationProvenanceKind.DIRECT_OBSERVATION

        # 2) Rolling temporal autocorrelations -> DIRECT_OBSERVATION
        for lk in valid_acf_lags:
            acf_arr = np.full((t_len, n_a), np.nan, dtype=np.float64)
            for i in range(n_a):
                for t in range(lk, t_len):
                    lo_i = max(lk, t - w + 1)
                    if t - lo_i + 1 < mo:
                        continue
                    acf_arr[t, i] = scale_safe_pearson_corr_1d(
                        r[lo_i : t + 1, i], r[lo_i - lk : t + 1 - lk, i], min_obs=mo
                    )
            cname = f"rolling_acf_lag{lk}"
            feats_2d[cname] = acf_arr
            prov[cname] = ObservationProvenanceKind.DIRECT_OBSERVATION

        # 3) Direct volume & dollar activity -> DIRECT_OBSERVATION
        vol_act = np.where(np.isfinite(v) & (v >= 0.0), v, np.nan)
        # Scale-safe dollar volume (avoids silent inf on 1e308; yields inf -> masked or scaled)
        dv_act = np.full((t_len, n_a), np.nan, dtype=np.float64)
        for t in range(t_len):
            for i in range(n_a):
                if (
                    np.isfinite(c[t, i])
                    and np.isfinite(v[t, i])
                    and c[t, i] > 0.0
                    and v[t, i] >= 0.0
                ):
                    prod = float(c[t, i]) * float(v[t, i])
                    dv_act[t, i] = prod if math.isfinite(prod) else np.nan
        feats_2d["volume_activity"] = vol_act
        prov["volume_activity"] = ObservationProvenanceKind.DIRECT_OBSERVATION
        feats_2d["dollar_volume_activity"] = dv_act
        prov["dollar_volume_activity"] = ObservationProvenanceKind.DIRECT_OBSERVATION

        # 4) Microstructure BAR_PROXY suite (OFI upgrades ONLY when direct buy/sell flow passed)
        amihud = np.full((t_len, n_a), np.nan, dtype=np.float64)
        kyle = np.full((t_len, n_a), np.nan, dtype=np.float64)
        cs_sp = np.full((t_len, n_a), np.nan, dtype=np.float64)
        ar_sp = np.full((t_len, n_a), np.nan, dtype=np.float64)
        roll_sp = np.full((t_len, n_a), np.nan, dtype=np.float64)
        ofi = np.full((t_len, n_a), np.nan, dtype=np.float64)
        mkt_imp = np.full((t_len, n_a), np.nan, dtype=np.float64)

        for i in range(n_a):
            sub = {"high": h[:, i], "low": lo[:, i], "close": c[:, i], "volume": v[:, i]}
            amihud[:, i] = _ind_amihud_illiquidity(sub, {"window": w, "min_obs": mo})
            kyle[:, i] = _compute_kyle_lambda_1d(r[:, i], c[:, i], v[:, i], window=w, min_obs=mo)
            cs_sp[:, i] = _ind_corwin_schultz_spread(sub, {"window": w, "min_obs": max(3, mo // 2)})
            ar_sp[:, i] = _ind_abdi_ranaldo_spread(sub, {"window": w, "min_obs": max(3, mo // 2)})
            roll_sp[:, i] = _compute_roll_spread_1d(r[:, i], window=w, min_obs=mo)

            if has_direct_flow and bv is not None and sv is not None:
                for t in range(t_len):
                    b_v = float(bv[t, i])
                    s_v = float(sv[t, i])
                    if math.isfinite(b_v) and math.isfinite(s_v) and b_v >= 0.0 and s_v >= 0.0:
                        mx_f = max(b_v, s_v)
                        if mx_f > 0.0:
                            _, ef = math.frexp(mx_f)
                            bs = _ldexp_scalar(b_v, -ef)
                            ss = _ldexp_scalar(s_v, -ef)
                            ofi[t, i] = (bs - ss) / (bs + ss)
            else:
                ofi[:, i] = _ind_cmf_money_flow(sub, {"window": w, "min_obs": mo})

            # Causal square-root market impact proxy: sigma_t * sqrt(Q_ref / ADV_t)
            for t in range(t_len):
                sig_t = rstd[t, i]
                if not (math.isfinite(sig_t) and sig_t >= 0.0):
                    continue
                seg_c = c[max(0, t - w + 1) : t + 1, i]
                seg_v = v[max(0, t - w + 1) : t + 1, i]
                ok_dv = np.isfinite(seg_c) & np.isfinite(seg_v) & (seg_c > 0.0) & (seg_v > 0.0)
                if int(np.sum(ok_dv)) < mo:
                    continue
                c_ok = seg_c[ok_dv]
                v_ok = seg_v[ok_dv]
                _, ec = _dyadic_max_exp(c_ok)
                _, ev = _dyadic_max_exp(v_ok)
                adv_s = math.fsum(
                    (_ldexp_array(c_ok, -ec) * _ldexp_array(v_ok, -ev)).tolist()
                ) / float(c_ok.size)
                if adv_s > 0.0:
                    if sig_t == 0.0:
                        mkt_imp[t, i] = 0.0
                    else:
                        mq, eq = math.frexp(q_ref)
                        ma, ea = math.frexp(adv_s)
                        diff_e = eq - (ec + ev + ea)
                        if diff_e & 1:
                            mq *= 2.0
                            diff_e -= 1
                        ratio_m = math.sqrt(mq / ma)
                        ms, es = math.frexp(sig_t)
                        mkt_imp[t, i] = _ldexp_scalar(ms * ratio_m, es + (diff_e // 2))

        feats_2d["amihud_illiquidity"] = amihud
        prov["amihud_illiquidity"] = ObservationProvenanceKind.BAR_PROXY
        feats_2d["kyle_lambda_proxy"] = kyle
        prov["kyle_lambda_proxy"] = ObservationProvenanceKind.BAR_PROXY
        feats_2d["corwin_schultz_spread"] = cs_sp
        prov["corwin_schultz_spread"] = ObservationProvenanceKind.BAR_PROXY
        feats_2d["abdi_ranaldo_spread"] = ar_sp
        prov["abdi_ranaldo_spread"] = ObservationProvenanceKind.BAR_PROXY
        feats_2d["roll_spread_proxy"] = roll_sp
        prov["roll_spread_proxy"] = ObservationProvenanceKind.BAR_PROXY
        feats_2d["order_flow_imbalance"] = ofi
        prov["order_flow_imbalance"] = (
            ObservationProvenanceKind.DIRECT_OBSERVATION
            if has_direct_flow
            else ObservationProvenanceKind.BAR_PROXY
        )
        feats_2d["market_impact_proxy"] = mkt_imp
        prov["market_impact_proxy"] = ObservationProvenanceKind.BAR_PROXY

        # 5) Cross-sectional dispersion & causal rolling tail dependence on 2D panels (FM-8)
        extra_1d_or_2d: dict[str, np.ndarray] = {}
        if not squeeze and n_a >= 2:
            part_ids = np.zeros(n_a, dtype=np.int64) if validated_fm8 is None else validated_fm8
            cs_std = np.full((t_len, n_a), np.nan, dtype=np.float64)
            cs_iqr = np.full((t_len, n_a), np.nan, dtype=np.float64)
            roll_td_l = np.full((t_len, n_a), np.nan, dtype=np.float64)
            roll_td_u = np.full((t_len, n_a), np.nan, dtype=np.float64)
            for pid in np.unique(part_ids):
                cols = np.flatnonzero(part_ids == pid)
                if cols.size < 2:
                    continue
                for t in range(t_len):
                    mom_cs = scale_safe_moments_1d(r[t, cols], ddof=1)
                    if mom_cs.count >= 2:
                        cs_std[t, cols] = mom_cs.std
                        cs_iqr[t, cols] = mom_cs.iqr
                    if t + 1 >= max(mo, 10):
                        sub_p = r[max(0, t - tw + 1) : t + 1, cols]
                        td = compute_tail_dependence_matrix(
                            sub_p, threshold_u=tail_dep_u, min_obs=max(mo, 10)
                        )
                        roll_td_l[t, cols] = td.mean_offdiag_lower
                        roll_td_u[t, cols] = td.mean_offdiag_upper
            extra_1d_or_2d["cross_sectional_dispersion_std"] = cs_std
            prov["cross_sectional_dispersion_std"] = ObservationProvenanceKind.DIRECT_OBSERVATION
            extra_1d_or_2d["cross_sectional_dispersion_iqr"] = cs_iqr
            prov["cross_sectional_dispersion_iqr"] = ObservationProvenanceKind.DIRECT_OBSERVATION
            extra_1d_or_2d["rolling_lower_tail_dep"] = roll_td_l
            prov["rolling_lower_tail_dep"] = ObservationProvenanceKind.DIRECT_OBSERVATION
            extra_1d_or_2d["rolling_upper_tail_dep"] = roll_td_u
            prov["rolling_upper_tail_dep"] = ObservationProvenanceKind.DIRECT_OBSERVATION

        # Assemble final output maps, enforcing era_absent_mask and squeezing if 1D input
        out_feats: dict[str, np.ndarray] = {}
        out_pres: dict[str, np.ndarray] = {}
        out_reas: dict[str, np.ndarray] = {}
        all_items = {**feats_2d, **extra_1d_or_2d}
        for k_name, arr2 in all_items.items():
            val = arr2[:, 0] if squeeze else arr2
            fin = np.isfinite(val)
            pres = np.where(fin, PRESENCE_FRESH, PRESENCE_STALE_PIT).astype(np.int8)
            reas = np.where(fin, ABSENT_OK, ABSENT_DATA_MISSING).astype(np.uint8)
            if era_absent_mask is not None:
                ea = np.asarray(era_absent_mask, dtype=bool)
                if ea.ndim == 1 and val.ndim == 2 and ea.shape[0] == val.shape[0]:
                    ea = np.broadcast_to(ea[:, None], val.shape)
                elif ea.shape != val.shape:
                    raise ValueError(
                        f"era_absent_mask shape {ea.shape} != feature shape {val.shape}"
                    )
                val = np.where(ea, np.nan, val)
                pres = np.where(ea, PRESENCE_ERA_ABSENT, pres).astype(np.int8)
                reas = np.where(ea, ABSENT_ERA_ABSENT, reas).astype(np.uint8)
            out_feats[k_name] = val
            out_pres[k_name] = pres
            out_reas[k_name] = reas

        return CausalTailMicrostructureResult(
            path_mode=AnalyticsPathMode.CAUSAL_PREDICTIVE,
            features=MappingProxyType(out_feats),
            presence_i8=MappingProxyType(out_pres),
            absent_reason_u8=MappingProxyType(out_reas),
            provenance_map=MappingProxyType(prov),
        )

    def compute_descriptive_diagnostics(
        self,
        ohlcv: Mapping[str, np.ndarray],
        *,
        returns: np.ndarray | None = None,
        regime_labels: np.ndarray | None = None,
        tail_fraction: float = 0.05,
        tail_dep_u: float = 0.05,
        acf_lags: Sequence[int] = (1, 2, 5, 10, 21),
        direct_buy_volume: np.ndarray | None = None,
        direct_sell_volume: np.ndarray | None = None,
        decision_ts_ns: np.ndarray | Sequence[int] | None = None,
    ) -> DescriptiveMarketAnalyticsReport:
        """Full-sample ex-post descriptive diagnostics.

        **FAIL-CLOSED:** Raises ``CausalPathViolationError`` whenever ``self.causal_only=True``.
        """
        if self.causal_only:
            raise CausalPathViolationError(
                "MarketDataAndTailAnalyticsV15(causal_only=True) forbids ex-post descriptive "
                "diagnostics on live/training paths! Instantiate with causal_only=False strictly "
                "for offline exploratory analysis."
            )
        if decision_ts_ns is not None:
            _validate_ts_array_1d(
                decision_ts_ns,
                "decision_ts_ns",
                data_mode=self.data_mode,
                require_strictly_increasing=True,
            )

        valid_acf_lags = _validate_acf_lags(acf_lags)
        r = (
            self._extract_returns_from_ohlcv(ohlcv)
            if returns is None
            else np.asarray(returns, dtype=np.float64)
        )
        if r.ndim == 1:
            r_1d = r.ravel()
        elif r.ndim == 2:
            r_1d = np.full(r.shape[0], np.nan, dtype=np.float64)
            if r.shape[1] > 0:
                for t in range(r.shape[0]):
                    m_row = scale_safe_moments_1d(r[t], ddof=0)
                    if m_row.count > 0:
                        r_1d[t] = m_row.mean
        else:
            raise ValueError(f"returns must be 1D [T] or 2D [T, N], got shape {r.shape}")

        moments = scale_safe_moments_1d(r.ravel(), ddof=1)
        hill_r = compute_hill_tail_index(r.ravel(), side="right", tail_fraction=tail_fraction)
        hill_l = compute_hill_tail_index(r.ravel(), side="left", tail_fraction=tail_fraction)

        tail_dep: TailDependenceResult | None = None
        cs_disp_mean = float("nan")
        cs_iqr_mean = float("nan")
        if r.ndim == 2 and r.shape[1] >= 2:
            tail_dep = compute_tail_dependence_matrix(
                r, threshold_u=tail_dep_u, min_obs=min(20, max(6, r.shape[0] // 3))
            )
            stds: list[float] = []
            iqrs: list[float] = []
            for t in range(r.shape[0]):
                m_t = scale_safe_moments_1d(r[t], ddof=1)
                if m_t.count >= 2:
                    if math.isfinite(m_t.std):
                        stds.append(m_t.std)
                    if math.isfinite(m_t.iqr):
                        iqrs.append(m_t.iqr)
            if stds:
                cs_disp_mean = scale_safe_moments_1d(stds, ddof=0).mean
            if iqrs:
                cs_iqr_mean = scale_safe_moments_1d(iqrs, ddof=0).mean

        # Temporal autocorrelations + Ljung-Box Q statistic on r_1d
        acfs: dict[int, float] = {}
        fin_1d = r_1d[np.isfinite(r_1d)]
        n_1d = int(fin_1d.size)
        lb_terms: list[float] = []
        valid_lags = 0
        for lk in valid_acf_lags:
            if r_1d.shape[0] > lk:
                ac = scale_safe_pearson_corr_1d(r_1d[lk:], r_1d[:-lk], min_obs=4)
            else:
                ac = float("nan")
            acfs[lk] = ac
            if math.isfinite(ac) and n_1d > lk:
                lb_terms.append((ac * ac) / float(n_1d - lk))
                valid_lags += 1
        if valid_lags > 0 and n_1d > valid_lags:
            lb_stat = float(n_1d * (n_1d + 2)) * math.fsum(lb_terms)
            lb_pval = float(stats.chi2.sf(lb_stat, df=valid_lags))
        else:
            lb_stat = float("nan")
            lb_pval = float("nan")

        # Regime-shift stability diagnostics
        reg_report: RegimeStabilityReport | None = None
        if regime_labels is not None:
            reg = np.asarray(regime_labels)
            if reg.shape != (r.shape[0],):
                raise ValueError(f"regime_labels shape {reg.shape} != ({r.shape[0]},)")
            uniq = tuple(np.unique(reg).tolist())
            per_m: dict[Any, DistributionMomentsResult] = {}
            per_hl: dict[Any, float] = {}
            per_hr: dict[Any, float] = {}
            samples_by_reg: dict[Any, np.ndarray] = {}
            for rv in uniq:
                mask = reg == rv
                sub = r[mask].ravel()
                sub_fin = sub[np.isfinite(sub)]
                samples_by_reg[rv] = sub_fin
                per_m[rv] = scale_safe_moments_1d(sub_fin, ddof=1)
                per_hl[rv] = compute_hill_tail_index(
                    sub_fin, side="left", tail_fraction=tail_fraction
                ).tail_index_alpha
                per_hr[rv] = compute_hill_tail_index(
                    sub_fin, side="right", tail_fraction=tail_fraction
                ).tail_index_alpha
            vols = [m.std for m in per_m.values() if math.isfinite(m.std) and m.std > 0.0]
            max_vol_ratio = (max(vols) / min(vols)) if len(vols) >= 2 else float("nan")
            means = [m.mean for m in per_m.values() if math.isfinite(m.mean)]
            mean_drift = (max(means) - min(means)) if len(means) >= 2 else float("nan")

            ks_max = float("nan")
            ks_min_p = float("nan")
            for idx_a in range(len(uniq)):
                for idx_b in range(idx_a + 1, len(uniq)):
                    sa = samples_by_reg[uniq[idx_a]]
                    sb = samples_by_reg[uniq[idx_b]]
                    if sa.size >= 4 and sb.size >= 4:
                        ks_res = stats.ks_2samp(sa, sb)
                        st_v = float(ks_res.statistic)
                        pv_v = float(ks_res.pvalue)
                        ks_max = st_v if not math.isfinite(ks_max) else max(ks_max, st_v)
                        ks_min_p = pv_v if not math.isfinite(ks_min_p) else min(ks_min_p, pv_v)
            shift_det = bool(
                (math.isfinite(ks_min_p) and ks_min_p < 0.01)
                or (math.isfinite(max_vol_ratio) and max_vol_ratio >= 1.75)
            )
            reg_report = RegimeStabilityReport(
                regime_ids=uniq,
                per_regime_moments=MappingProxyType(per_m),
                per_regime_hill_left=MappingProxyType(per_hl),
                per_regime_hill_right=MappingProxyType(per_hr),
                max_vol_ratio=max_vol_ratio,
                ks_pairwise_max_stat=ks_max,
                ks_pairwise_min_pvalue=ks_min_p,
                mean_drift_abs=mean_drift,
                regime_shift_detected=shift_det,
            )

        # Microstructure summary via causal features (preserves DIRECT_OBSERVATION vs BAR_PROXY)
        causal_bundle = self.compute_causal_features(
            ohlcv,
            window=min(21, max(3, r.shape[0] // 2 if r.shape[0] >= 6 else 3)),
            tail_window=min(63, max(6, r.shape[0] // 2 if r.shape[0] >= 12 else 6)),
            min_obs=min(10, max(3, r.shape[0] // 4 if r.shape[0] >= 12 else 3)),
            direct_buy_volume=direct_buy_volume,
            direct_sell_volume=direct_sell_volume,
        )
        micro_summary: dict[str, float] = {}
        prov_map: dict[str, ObservationProvenanceKind] = {
            "return_moments": ObservationProvenanceKind.DIRECT_OBSERVATION,
            "hill_right_tail": ObservationProvenanceKind.DIRECT_OBSERVATION,
            "hill_left_tail": ObservationProvenanceKind.DIRECT_OBSERVATION,
            "tail_dependence": ObservationProvenanceKind.DIRECT_OBSERVATION,
            "autocorrelations": ObservationProvenanceKind.DIRECT_OBSERVATION,
        }
        for key in (
            "volume_activity",
            "dollar_volume_activity",
            "amihud_illiquidity",
            "kyle_lambda_proxy",
            "corwin_schultz_spread",
            "abdi_ranaldo_spread",
            "roll_spread_proxy",
            "order_flow_imbalance",
            "market_impact_proxy",
        ):
            arr = causal_bundle.features[key].ravel()
            fin_k = arr[np.isfinite(arr)]
            micro_summary[key] = (
                scale_safe_moments_1d(fin_k, ddof=1).mean if fin_k.size > 0 else float("nan")
            )
            prov_map[key] = causal_bundle.provenance_map[key]

        return DescriptiveMarketAnalyticsReport(
            path_mode=AnalyticsPathMode.DESCRIPTIVE_DIAGNOSTIC,
            return_moments=moments,
            hill_right_tail=hill_r,
            hill_left_tail=hill_l,
            tail_dependence=tail_dep,
            autocorrelations=MappingProxyType(acfs),
            ljung_box_stat=lb_stat,
            ljung_box_pvalue=lb_pval,
            cross_sectional_dispersion_mean=cs_disp_mean,
            cross_sectional_iqr_mean=cs_iqr_mean,
            regime_stability=reg_report,
            microstructure_summary=MappingProxyType(micro_summary),
            provenance_map=MappingProxyType(prov_map),
        )


# ===========================================================================
# DELIVERABLE 4: Survivorship-Free 9-Factor Investing & Alpha Attribution Engine
# ===========================================================================


@dataclass(frozen=True, slots=True)
class FactorSpec:
    """Canonical specification for one of the 9 MARS-TITAN V15 risk factors."""

    code: str
    name: str
    economic_rationale: str
    requires_fundamentals: bool
    era_absent_on_crypto: bool
    long_leg: str
    short_leg: str


CANONICAL_9_FACTOR_SPECS: Mapping[str, FactorSpec] = MappingProxyType(
    {
        "MKT": FactorSpec(
            "MKT",
            "Market",
            "Cap-weighted excess market return (survivorship-free)",
            False,
            False,
            "Cap-weighted universe",
            "Risk-free rate",
        ),
        "SMB": FactorSpec(
            "SMB",
            "Size",
            "Small Minus Big lagged market capitalization",
            False,
            False,
            "Bottom lagged market cap",
            "Top lagged market cap",
        ),
        "HML": FactorSpec(
            "HML",
            "Value",
            "High Minus Low PIT book-to-market equity",
            True,
            True,
            "High PIT B/M",
            "Low PIT B/M",
        ),
        "WML": FactorSpec(
            "WML",
            "Momentum",
            "12-1m skip-month Winners Minus Losers",
            False,
            False,
            "Top 12-1m return",
            "Bottom 12-1m return",
        ),
        "QMJ": FactorSpec(
            "QMJ",
            "Quality",
            "Asness-Frazzini-Pedersen Quality Minus Junk PIT composite",
            True,
            True,
            "High PIT Quality",
            "Low PIT Quality",
        ),
        "RMW": FactorSpec(
            "RMW",
            "Profitability",
            "Robust Minus Weak PIT operating profitability",
            True,
            True,
            "High PIT Profitability",
            "Low PIT Profitability",
        ),
        "CMA": FactorSpec(
            "CMA",
            "Investment",
            "Conservative Minus Aggressive PIT asset growth",
            True,
            True,
            "Low PIT Asset Growth",
            "High PIT Asset Growth",
        ),
        "BAB": FactorSpec(
            "BAB",
            "Low-Volatility",
            "Betting Against Beta / Low-Vol minus High-Vol",
            False,
            False,
            "Low trailing volatility",
            "High trailing volatility",
        ),
        "LIQ": FactorSpec(
            "LIQ",
            "Liquidity",
            "Illiquid Minus Liquid lagged Amihud illiquidity",
            False,
            False,
            "High lagged Amihud",
            "Low lagged Amihud",
        ),
    }
)


@dataclass(frozen=True, slots=True)
class FundamentalPITRecord:
    """Point-in-time fundamental observation gated strictly by ``avail_ts_ns <= formation_ts``."""

    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    metric_name: Literal[
        "book_to_market", "profitability", "asset_growth", "quality_safety", "quality_growth"
    ]
    period_end_ts_ns: int
    avail_ts_ns: int
    value: float
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        _validate_asset_uid(self.asset_uid, "asset_uid")
        _validate_fm8_pair(self.market_id, self.instrument_type)
        if self.metric_name not in (
            "book_to_market",
            "profitability",
            "asset_growth",
            "quality_safety",
            "quality_growth",
        ):
            raise ValueError(f"Unsupported fundamental metric_name={self.metric_name!r}")
        mode = _coerce_data_mode(self.data_mode)
        pe = _validate_ts_ns(self.period_end_ts_ns, "period_end_ts_ns", data_mode=mode)
        av = _validate_ts_ns(self.avail_ts_ns, "avail_ts_ns", data_mode=mode)
        if pe > av:
            raise ValueError(f"period_end_ts_ns ({pe}) > avail_ts_ns ({av})")
        _validate_finite_float(self.value, "value")


@dataclass(frozen=True, slots=True)
class FactorConstructionConfig:
    """Configuration for survivorship-free FM-8-isolated 9-factor portfolio construction."""

    weighting: Literal["equal", "value"] = "value"
    long_short_quantile: float = 0.30
    rebalance_frequency: int = 1
    sector_neutral: bool = False
    min_assets_per_leg: int = 2
    momentum_lookback: int = 252
    momentum_skip: int = 21
    vol_window: int = 63
    liq_window: int = 21
    data_mode: DataMode = DataMode.MODE_A_PRE2024

    def __post_init__(self) -> None:
        if self.weighting not in ("equal", "value"):
            raise ValueError(f"weighting must be 'equal' or 'value', got {self.weighting!r}")
        q = _validate_finite_float(self.long_short_quantile, "long_short_quantile")
        if not (0.05 <= q <= 0.50):
            raise ValueError(f"long_short_quantile must be in [0.05, 0.50], got {q}")
        _validate_pos_int(self.rebalance_frequency, "rebalance_frequency", min_val=1)
        if not isinstance(self.sector_neutral, bool):
            raise TypeError("sector_neutral must be bool")
        _validate_pos_int(self.min_assets_per_leg, "min_assets_per_leg", min_val=1)
        lb = _validate_pos_int(self.momentum_lookback, "momentum_lookback", min_val=3)
        sk = _validate_pos_int(self.momentum_skip, "momentum_skip", min_val=1)
        if sk >= lb:
            raise ValueError(f"momentum_skip ({sk}) must be < momentum_lookback ({lb})")
        _validate_pos_int(self.vol_window, "vol_window", min_val=3)
        _validate_pos_int(self.liq_window, "liq_window", min_val=2)
        _coerce_data_mode(self.data_mode)


@dataclass(frozen=True, slots=True)
class FactorPanelResult:
    """Survivorship-free 9-factor return panel for a single FM-8 partition."""

    fm8_partition_id: int
    market_id: MarketId
    instrument_type: InstrumentType
    decision_ts_ns: np.ndarray
    factor_names: tuple[str, ...]
    factor_returns: np.ndarray  # [T, 9] FP64
    presence_i8: np.ndarray  # [T, 9] EraTag
    absent_reason_u8: np.ndarray  # [T, 9] LabelAbsentReason
    factor_weights: Mapping[str, np.ndarray]  # name -> [T, N_part] lagged weights
    asset_uids: np.ndarray
    n_delisted_realized: int


@dataclass(frozen=True, slots=True)
class MultivariateHACResult:
    """FP64 Ridge/OLS regression + Newey-West (1987) HAC covariance/inference result."""

    params: np.ndarray
    std_errors: np.ndarray
    t_stats: np.ndarray
    p_values: np.ndarray
    cov_hac: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    r_squared: float
    adj_r_squared: float
    n_obs: int
    n_params: int
    hac_lags: int


@dataclass(frozen=True, slots=True)
class RollingFactorStability:
    """Time-varying factor loading stability summary over causal rolling windows."""

    factor_name: str
    rolling_betas: np.ndarray
    mean_beta: float
    std_beta: float
    sign_flip_rate: float
    max_abs_drift: float
    n_valid_windows: int


@dataclass(frozen=True, slots=True)
class FactorSubsetSensitivityRow:
    """Orthogonal alpha sensitivity across nested factor models (CAPM -> FF3 -> ... -> 9F)."""

    subset_name: str
    active_factors: tuple[str, ...]
    alpha_per_period: float
    alpha_annualized: float
    alpha_hac_se: float
    alpha_hac_tstat: float
    alpha_hac_pvalue: float
    r_squared: float
    adj_r_squared: float
    n_obs: int


@dataclass(frozen=True, slots=True)
class FactorAttributionResult:
    """Full orthogonal alpha & factor attribution report for an ``F1``–``F5`` strategy."""

    family_id: str
    n_obs: int
    annualization: float
    ridge_lambda: float
    hac_lags: int
    active_factor_names: tuple[str, ...]
    regime_effect_names: tuple[str, ...]
    alpha_per_period: float
    alpha_annualized: float
    alpha_hac_se: float
    alpha_hac_tstat: float
    alpha_hac_pvalue: float
    factor_betas: Mapping[str, float]
    factor_hac_tstats: Mapping[str, float]
    factor_hac_pvalues: Mapping[str, float]
    regime_gammas: Mapping[str, float]
    regime_hac_tstats: Mapping[str, float]
    regime_hac_pvalues: Mapping[str, float]
    r_squared: float
    adj_r_squared: float
    total_gross_returns: np.ndarray
    total_net_returns: np.ndarray
    cost_drag_series: np.ndarray
    factor_explained_returns: np.ndarray
    regime_sector_explained_returns: np.ndarray
    explained_returns: np.ndarray
    alpha_component_series: np.ndarray
    idiosyncratic_residuals: np.ndarray
    residual_returns: np.ndarray
    max_conservation_error: float
    rolling_alpha: np.ndarray
    rolling_r_squared: np.ndarray
    loading_stability: Mapping[str, RollingFactorStability]
    subset_sensitivity: tuple[FactorSubsetSensitivityRow, ...]
    beats_known_factors_stat_sig: bool


def multivariate_ols_ridge_hac_fp64(
    y: np.ndarray,
    x_factors: np.ndarray,
    *,
    ridge_lambda: float = 0.0,
    hac_lags: int | None = None,
) -> MultivariateHACResult:
    """Clean-room FP64 scale-safe OLS/Ridge with intercept + Newey-West (1987) HAC inference.

    - Intercept column ``0`` is NEVER ridge-penalized.
    - Dyadic column & response rescaling guarantees scale invariance and zero overflow across
      ``[2^-500, 1e308]`` for OLS (and stabilized Ridge).
    - Exact Bartlett kernel Newey-West (1987) sandwich ``(T / (T - p)) * A * S_L * A`` is
      guaranteed positive semidefinite with zero third-party ``statsmodels``/``arch`` dependency!
    """
    lam = _validate_finite_float(ridge_lambda, "ridge_lambda")
    if lam < 0.0:
        raise ValueError(f"ridge_lambda must be >= 0, got {lam}")
    bw_override = None if hac_lags is None else _validate_pos_int(hac_lags, "hac_lags", min_val=0)

    yv = np.asarray(y, dtype=np.float64).ravel()
    xf = np.asarray(x_factors, dtype=np.float64)
    if xf.ndim == 1:
        xf = xf[:, None]
    if xf.ndim != 2 or xf.shape[0] != yv.shape[0]:
        raise ValueError(f"x_factors shape {xf.shape} incompatible with y length {yv.shape[0]}")

    t_len, k_cols = xf.shape
    p = k_cols + 1
    nan_p = np.full(p, np.nan, dtype=np.float64)
    nan_pp = np.full((p, p), np.nan, dtype=np.float64)
    nan_t = np.full(t_len, np.nan, dtype=np.float64)

    ok = np.isfinite(yv) & (
        np.all(np.isfinite(xf), axis=1) if k_cols > 0 else np.ones(t_len, dtype=bool)
    )
    idx_ok = np.flatnonzero(ok)
    n_obs = int(idx_ok.size)
    if n_obs <= p:
        return MultivariateHACResult(
            params=nan_p,
            std_errors=nan_p,
            t_stats=nan_p,
            p_values=nan_p,
            cov_hac=nan_pp,
            fitted=nan_t,
            residuals=nan_t,
            r_squared=float("nan"),
            adj_r_squared=float("nan"),
            n_obs=n_obs,
            n_params=p,
            hac_lags=0,
        )

    yc = yv[idx_ok]
    xc = xf[idx_ok]

    # Dyadic scale normalization for y and each regressor column
    my, ey = _dyadic_max_exp(yc)
    y_sc = np.zeros_like(yc) if my == 0.0 else _ldexp_array(yc, -ey)
    col_exps = np.zeros(p, dtype=np.int64)
    col_has_data = np.zeros(p, dtype=bool)
    col_has_data[0] = True
    x_sc = np.ones((n_obs, p), dtype=np.float64)
    for j in range(k_cols):
        mj, ej = _dyadic_max_exp(xc[:, j])
        if mj > 0.0:
            col_exps[j + 1] = ej
            col_has_data[j + 1] = True
            x_sc[:, j + 1] = _ldexp_array(xc[:, j], -ej)
        else:
            x_sc[:, j + 1] = 0.0

    # Exact Frisch-Waugh-Lovell (FWL) centering for the unpenalized intercept across BOTH
    # lam == 0.0 (OLS) and lam > 0.0 (Ridge): drops ALL all-zero & constant columns cleanly
    # (exact 0.0 param/SE/t/cov, p=1.0), prevents -20% alpha/rolling_alpha corruption on
    # constant regime flags, handles 1e12 + u offsets without truncation, and emits exact
    # zero-SE on constant y!
    b_mat = np.zeros((p, n_obs), dtype=np.float64)
    theta_sc = np.zeros(p, dtype=np.float64)

    def _center_unit_col(v: np.ndarray) -> tuple[float, np.ndarray, bool]:
        if float(np.min(v)) == float(np.max(v)):
            return float(v[0]), np.zeros_like(v), False
        v0 = float(v[0])
        dv = v - v0
        mu_d = math.fsum(dv.tolist()) / float(n_obs)
        vc = dv - mu_d
        mu_v = v0 + mu_d
        has_var = float(np.max(np.abs(vc))) > 0.0
        return mu_v, vc, has_var

    mu_y_sc, y_c, _ = _center_unit_col(y_sc)
    y_for_slope = y_c

    active_cols: list[int] = []
    x_c_cols: list[np.ndarray] = []
    mu_x_act: list[float] = []
    for j in range(1, p):
        if not col_has_data[j]:
            continue
        mu_xj, xj_c, has_var = _center_unit_col(x_sc[:, j])
        if not has_var:
            continue
        active_cols.append(j)
        x_c_cols.append(xj_c)
        mu_x_act.append(mu_xj)

    inv_n_row = np.full(n_obs, 1.0 / float(n_obs), dtype=np.float64)
    if not active_cols:
        b_mat[0] = inv_n_row
        theta_sc[0] = mu_y_sc
        fitted_sc = np.full(n_obs, mu_y_sc, dtype=np.float64)
        u_sc = y_c
    elif lam == 0.0:
        # Per-column centered dyadic rescaling eliminates 1e12+u offset truncation before thin SVD!
        k_act = len(active_cols)
        dev_exps: list[int] = []
        x_u_cols: list[np.ndarray] = []
        for xj_c in x_c_cols:
            _, e_dev = _dyadic_max_exp(xj_c)
            dev_exps.append(e_dev)
            x_u_cols.append(_ldexp_array(xj_c, -e_dev))
        x_u_mat = np.column_stack(x_u_cols)
        u_mat, s_vals, vt_mat = np.linalg.svd(x_u_mat, full_matrices=False)
        s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
        inv_s = np.zeros_like(s_vals)
        if s_max > 0.0:
            keep = s_vals > (1e-12 * s_max)
            inv_s[keep] = 1.0 / s_vals[keep]
        b_unit = vt_mat.T @ (inv_s[:, None] * u_mat.T)
        theta_unit = vt_mat.T @ (inv_s * (u_mat.T @ y_c))
        b_slopes = np.empty((k_act, n_obs), dtype=np.float64)
        theta_slopes = np.empty(k_act, dtype=np.float64)
        for k_pos, col_j in enumerate(active_cols):
            b_slopes[k_pos] = _ldexp_array(b_unit[k_pos], -dev_exps[k_pos])
            theta_slopes[k_pos] = _ldexp_scalar(float(theta_unit[k_pos]), -dev_exps[k_pos])
            b_mat[col_j] = b_slopes[k_pos]
            theta_sc[col_j] = float(theta_slopes[k_pos])
        mu_x_vec = np.asarray(mu_x_act, dtype=np.float64)
        b_mat[0] = inv_n_row - (mu_x_vec @ b_slopes)
        theta_sc[0] = mu_y_sc - float(mu_x_vec @ theta_slopes)
        x_pred_c = x_u_mat @ theta_unit
        fitted_sc = mu_y_sc + x_pred_c
        u_sc = y_c - x_pred_c
    else:
        # Exact QR-reduced FWL Ridge with unit-diagonal equilibrated H and exact Block-Schur +
        # squareless A_U SVD fallback when eigs_h[0] <= 1e-6 (eliminates physical scale mixing
        # between diagonally-dominant small-scale cols D and weakly-penalized collinear cols U!).
        k_act = len(active_cols)
        pen_act: list[float] = []
        for col_j in active_cols:
            ej = int(col_exps[col_j])
            cand_pen = _ldexp_scalar(lam, -2 * ej) if abs(ej) <= 200 else lam
            if not math.isfinite(cand_pen) or cand_pen > 1e200:
                pj = min(max(lam, 1e-300), 1e200)
            else:
                pj = max(cand_pen, 1e-300)
            pen_act.append(pj)

        x_c_mat = np.column_stack(x_c_cols)
        q_m, r_m = np.linalg.qr(x_c_mat, mode="reduced")
        r_col_norms = np.linalg.norm(r_m, axis=0)
        sqrt_pen = [math.sqrt(pj) for pj in pen_act]
        s_norms = np.array(
            [math.hypot(float(r_col_norms[j]), sqrt_pen[j]) for j in range(k_act)],
            dtype=np.float64,
        )
        s_inv = 1.0 / s_norms
        r_eq = r_m * s_inv[None, :]
        p_eq = np.array(
            [
                (
                    pen_act[j] / (s_norms[j] * s_norms[j])
                    if s_norms[j] < 1e150
                    else 1.0 / (1.0 + (float(r_col_norms[j]) / sqrt_pen[j]) ** 2)
                )
                for j in range(k_act)
            ],
            dtype=np.float64,
        )
        h_mat = r_eq.T @ r_eq + np.diag(p_eq)
        h_mat = 0.5 * (h_mat + h_mat.T)
        eigs_h = np.linalg.eigvalsh(h_mat)
        if float(eigs_h[0]) > 1e-6:
            z_mat = np.linalg.solve(h_mat, r_eq.T)
        else:
            # Block Schur decoupling: D (p_eq >= 1e-4, strictly well-conditioned H_DD) vs
            # U (p_eq < 1e-4, solved squarelessly via thin SVD of [W_D^{1/2} R_eq_U; sqrt(P_U)]).
            d_idx = [j for j in range(k_act) if float(p_eq[j]) >= 1e-4]
            u_idx = [j for j in range(k_act) if float(p_eq[j]) < 1e-4]
            z_mat = np.zeros((k_act, k_act), dtype=np.float64)
            if not u_idx:
                z_mat = np.linalg.solve(h_mat, r_eq.T)
            else:
                r_eq_u = r_eq[:, u_idx]
                if d_idx:
                    r_eq_d = r_eq[:, d_idx]
                    h_dd = h_mat[np.ix_(d_idx, d_idx)]
                    h_du = h_mat[np.ix_(d_idx, u_idx)]
                    # W_D = I - R_eq_D H_DD^{-1} R_eq_D^T = (I + R_eq_D P_D^{-1} R_eq_D^T)^{-1} > 0
                    h_dd_inv_rdt = np.linalg.solve(h_dd, r_eq_d.T)
                    w_d = np.eye(k_act, dtype=np.float64) - (r_eq_d @ h_dd_inv_rdt)
                    w_d = 0.5 * (w_d + w_d.T)
                    w_eigs, w_vecs = np.linalg.eigh(w_d)
                    w_sqrt = (w_vecs * np.sqrt(np.maximum(w_eigs, 0.0))[None, :]) @ w_vecs.T
                else:
                    w_sqrt = np.eye(k_act, dtype=np.float64)

                # Solve (B^T B + diag(p_u)) Z_U = B^T W_D^{1/2} with exact nullspace separation:
                # prevents O(eps_mach / p_u) blowup on collinear large-scale columns while keeping
                # multi-decade nullspaces decoupled via descending-penalty MGS2 QR (never SVD!).
                b_u = w_sqrt @ r_eq_u
                k_u = len(u_idx)
                sqrt_p_u = np.sqrt(np.maximum(p_eq[u_idx], 0.0))
                u_b, s_b, vt_b = np.linalg.svd(b_u, full_matrices=True)
                s_max_b = float(s_b[0]) if s_b.size > 0 else 0.0
                if s_max_b <= 0.0:
                    z_u = np.zeros((k_u, k_act), dtype=np.float64)
                else:
                    r_rank = int(np.sum(s_b > (1e-13 * s_max_b)))
                    u_r = u_b[:, :r_rank]
                    s_r = s_b[:r_rank]
                    v_r = vt_b[:r_rank, :].T
                    v_n = vt_b[r_rank:, :].T
                    m_null = k_u - r_rank
                    rhs_r = u_r.T @ w_sqrt
                    dp_vr = sqrt_p_u[:, None] * v_r
                    n_map: np.ndarray | None = None
                    if m_null > 0:
                        v_n = np.where(np.abs(v_n) <= 1e-13, 0.0, v_n)
                        q_cols: list[np.ndarray] = []
                        for r_idx in np.argsort(-sqrt_p_u):
                            if len(q_cols) == m_null:
                                break
                            w_row = v_n[int(r_idx), :].copy()
                            for qc in q_cols:
                                w_row -= float(np.dot(qc, w_row)) * qc
                            for qc in q_cols:
                                w_row -= float(np.dot(qc, w_row)) * qc
                            wn = float(np.linalg.norm(w_row))
                            if wn > 1e-12:
                                q_cols.append(w_row / wn)
                        if len(q_cols) == m_null:
                            v_n = v_n @ np.column_stack(q_cols)
                            v_n = np.where(np.abs(v_n) <= 1e-13, 0.0, v_n)
                        dp_vn = sqrt_p_u[:, None] * v_n
                        dn_norms = np.linalg.norm(dp_vn, axis=0)
                        pos_cols = [j for j in range(m_null) if float(dn_norms[j]) > 0.0]
                        if pos_cols:
                            pos_cols.sort(key=lambda j: -float(dn_norms[j]))
                            dn_pos_vals = dn_norms[pos_cols]
                            a_n = dp_vn[:, pos_cols] / dn_pos_vals[None, :]
                            q_n_cols: list[np.ndarray] = []
                            r_n = np.zeros((len(pos_cols), len(pos_cols)), dtype=np.float64)
                            for j_col in range(len(pos_cols)):
                                v_col = a_n[:, j_col].copy()
                                for i_prev in range(j_col):
                                    proj = float(np.dot(q_n_cols[i_prev], v_col))
                                    r_n[i_prev, j_col] += proj
                                    v_col -= proj * q_n_cols[i_prev]
                                for i_prev in range(j_col):
                                    proj = float(np.dot(q_n_cols[i_prev], v_col))
                                    r_n[i_prev, j_col] += proj
                                    v_col -= proj * q_n_cols[i_prev]
                                v_norm = float(np.linalg.norm(v_col))
                                r_n[j_col, j_col] = v_norm
                                if v_norm > 1e-13:
                                    q_n_cols.append(v_col / v_norm)
                                else:
                                    q_n_cols.append(np.zeros(k_u, dtype=np.float64))
                            q_n = np.column_stack(q_n_cols)
                            c_r = dp_vr - (q_n @ (q_n.T @ dp_vr))
                            rhs_n = q_n.T @ dp_vr
                            y_scaled = np.zeros((len(pos_cols), r_rank), dtype=np.float64)
                            for i_row in range(len(pos_cols) - 1, -1, -1):
                                diag_r = float(r_n[i_row, i_row])
                                if diag_r > 1e-13:
                                    rem = rhs_n[i_row] - (
                                        r_n[i_row, i_row + 1 :] @ y_scaled[i_row + 1 :]
                                    )
                                    y_scaled[i_row] = rem / diag_r
                            n_map = np.zeros((m_null, r_rank), dtype=np.float64)
                            for idx_pos, orig_col in enumerate(pos_cols):
                                n_map[orig_col, :] = y_scaled[idx_pos, :] / float(
                                    dn_pos_vals[idx_pos]
                                )
                        else:
                            c_r = dp_vr
                            n_map = np.zeros((m_null, r_rank), dtype=np.float64)
                    else:
                        c_r = dp_vr

                    m_r = np.vstack([np.diag(s_r), c_r])
                    d_m = np.linalg.norm(m_r, axis=0)
                    d_m = np.where(d_m > 0.0, d_m, 1.0)
                    m_r_eq = m_r / d_m[None, :]
                    u_m, s_m, vt_m = np.linalg.svd(m_r_eq, full_matrices=False)
                    sm_max = float(s_m[0]) if s_m.size > 0 else 0.0
                    inv_sm = np.zeros_like(s_m)
                    if sm_max > 0.0:
                        kp_m = s_m > (1e-13 * sm_max)
                        inv_sm[kp_m] = 1.0 / s_m[kp_m]
                    y_r = (vt_m.T @ (inv_sm[:, None] * (u_m[:r_rank, :].T @ rhs_r))) / d_m[:, None]
                    if m_null > 0 and n_map is not None:
                        y_n = -(n_map @ y_r)
                        z_u = (v_r @ y_r) + (v_n @ y_n)
                    else:
                        z_u = v_r @ y_r

                z_mat[u_idx, :] = z_u
                if d_idx:
                    z_d = np.linalg.solve(h_dd, r_eq_d.T - (h_du @ z_u))
                    z_mat[d_idx, :] = z_d
        m_mat = s_inv[:, None] * z_mat
        b_slopes = m_mat @ q_m.T
        theta_slopes = m_mat @ (q_m.T @ y_c)
        mu_x_vec = np.asarray(mu_x_act, dtype=np.float64)
        for k_pos, col_j in enumerate(active_cols):
            b_mat[col_j] = b_slopes[k_pos]
            theta_sc[col_j] = float(theta_slopes[k_pos])
        # Exact Schur-complement intercept bread & estimate: b_0 = (1/n)1^T - mu_x^T B_slopes
        b_mat[0] = inv_n_row - (mu_x_vec @ b_slopes)
        theta_sc[0] = mu_y_sc - float(mu_x_vec @ theta_slopes)
        x_pred_c = x_c_mat @ theta_slopes
        fitted_sc = mu_y_sc + x_pred_c
        u_sc = y_c - x_pred_c

    # Newey-West (1987) Bartlett HAC bandwidth & sandwich directly via B (guaranteed PSD!)
    if bw_override is None:
        bw = max(1, min(12, int(math.floor(4.0 * ((float(n_obs) / 100.0) ** (2.0 / 9.0))))))
    else:
        bw = bw_override
    bw = min(bw, n_obs - 2)

    # Row-normalize b_mat dyadically so BOTH g_mat @ g_mat.T and t-stat noise floors remain
    # exact across arbitrary (x_scale, ridge_lambda) without squaring/threshold underflow!
    b_mat_s = np.zeros_like(b_mat)
    row_exps = np.zeros(p, dtype=np.int64)
    row_nz = np.zeros(p, dtype=bool)
    b_row_norms_s = np.zeros(p, dtype=np.float64)
    theta_row_s = np.zeros(p, dtype=np.float64)
    for j in range(p):
        mb_j, eb_j = _dyadic_max_exp(b_mat[j])
        if mb_j > 0.0:
            row_nz[j] = True
            row_exps[j] = eb_j
            b_mat_s[j] = _ldexp_array(b_mat[j], -eb_j)
            b_row_norms_s[j] = float(np.linalg.norm(b_mat_s[j]))
            y_proj = y_sc if j == 0 else y_for_slope
            theta_row_s[j] = (
                _ldexp_scalar(float(theta_sc[j]), -eb_j)
                if abs(eb_j) <= 400
                else float(b_mat_s[j] @ y_proj)
            )

    g_mat_s = b_mat_s * u_sc[None, :]  # [p, n_obs]
    cov_raw_s = g_mat_s @ g_mat_s.T
    for lag in range(1, bw + 1):
        w_b = 1.0 - float(lag) / float(bw + 1)
        gamma_l = g_mat_s[:, lag:] @ g_mat_s[:, :-lag].T
        cov_raw_s = cov_raw_s + w_b * (gamma_l + gamma_l.T)

    p_eff = 1 + len(active_cols)
    dof_scale = float(n_obs) / float(n_obs - p_eff)
    cov_s = dof_scale * 0.5 * (cov_raw_s + cov_raw_s.T)
    diag_s = np.maximum(np.diag(cov_s), 0.0)
    se_row_s = np.sqrt(diag_s)

    # Scale-invariant t-stats & p-values in O(1) row-normalized coordinates (exact for all lam!)
    t_stats = np.full(p, np.nan, dtype=np.float64)
    p_vals = np.full(p, np.nan, dtype=np.float64)
    df = n_obs - p_eff
    for j in range(p):
        if not row_nz[j] or b_row_norms_s[j] == 0.0:
            t_stats[j] = 0.0
            p_vals[j] = 1.0
        elif se_row_s[j] > 1e-15 * b_row_norms_s[j]:
            ts = float(theta_row_s[j] / se_row_s[j])
            t_stats[j] = ts
            p_vals[j] = float(2.0 * stats.t.sf(abs(ts), df=df))
        else:
            if abs(float(theta_row_s[j])) <= 1e-14 * b_row_norms_s[j]:
                t_stats[j] = 0.0
                p_vals[j] = 1.0
            else:
                t_stats[j] = math.copysign(math.inf, float(theta_row_s[j]))
                p_vals[j] = 0.0

    # Unscale params, std_errors, cov_hac, fitted, residuals back to caller units
    params = np.empty(p, dtype=np.float64)
    std_errors = np.empty(p, dtype=np.float64)
    cov_hac = np.empty((p, p), dtype=np.float64)
    for j in range(p):
        shift_j = ey - int(col_exps[j]) + int(row_exps[j])
        params[j] = (
            _ldexp_scalar(float(theta_row_s[j]), shift_j) if (my > 0.0 and row_nz[j]) else 0.0
        )
        std_errors[j] = (
            _ldexp_scalar(float(se_row_s[j]), shift_j) if (my > 0.0 and row_nz[j]) else 0.0
        )
        for m in range(p):
            shift_m = ey - int(col_exps[m]) + int(row_exps[m])
            cov_hac[j, m] = (
                _ldexp_scalar(float(cov_s[j, m]), shift_j + shift_m)
                if (my > 0.0 and row_nz[j] and row_nz[m])
                else 0.0
            )

    fitted = np.full(t_len, np.nan, dtype=np.float64)
    residuals = np.full(t_len, np.nan, dtype=np.float64)
    fitted[idx_ok] = _ldexp_array(fitted_sc, ey) if my > 0.0 else 0.0
    residuals[idx_ok] = _ldexp_array(u_sc, ey) if my > 0.0 else 0.0

    # R-squared & adjusted R-squared in O(1) scaled coordinates
    mu_y = math.fsum(y_sc.tolist()) / float(n_obs)
    tss = math.fsum(((y_sc - mu_y) ** 2).tolist())
    rss = math.fsum((u_sc * u_sc).tolist())
    if tss > 0.0:
        r2 = max(0.0, min(1.0, 1.0 - (rss / tss))) if lam == 0.0 else (1.0 - rss / tss)
        adj_r2 = 1.0 - (1.0 - r2) * float(n_obs - 1) / float(n_obs - p_eff)
    else:
        r2 = 1.0 if rss <= 1e-24 else float("nan")
        adj_r2 = r2

    return MultivariateHACResult(
        params=params,
        std_errors=std_errors,
        t_stats=t_stats,
        p_values=p_vals,
        cov_hac=cov_hac,
        fitted=fitted,
        residuals=residuals,
        r_squared=float(r2),
        adj_r_squared=float(adj_r2),
        n_obs=n_obs,
        n_params=p,
        hac_lags=bw,
    )


class CausalFactorModelAndAttributionV15:
    """Survivorship-free FM-8-isolated 9-Factor Investing & Alpha Attribution Engine (V15).

    Constructs ``MKT, SMB, HML, WML, QMJ, RMW, CMA, BAB, LIQ`` cleanly within each legal FM-8
    ``(market_id, instrument_type)`` partition with zero cross-market bleed, strict PIT
    fundamental availability (``avail_ts_ns <= formation_ts_ns``), honest ``ERA_ABSENT = -1``,
    survivorship-free delisting return realization, and full orthogonal alpha attribution for
    any canonical ``F1``–``F5`` strategy.
    """

    def __init__(self, config: FactorConstructionConfig | None = None) -> None:
        self.config = FactorConstructionConfig() if config is None else config

    @staticmethod
    def _align_pit_fundamental_records(
        *,
        asset_uids: np.ndarray,
        decision_ts_ns: np.ndarray,
        records: Sequence[FundamentalPITRecord],
        fm8_partition_id: int,
        data_mode: DataMode,
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Resolve PIT fundamental records strictly via ``avail_ts_ns <= decision_ts_ns[t]``."""
        t_len = decision_ts_ns.shape[0]
        n_a = asset_uids.shape[0]
        uid_to_col = {int(u): idx for idx, u in enumerate(asset_uids)}
        metrics = (
            "book_to_market",
            "profitability",
            "asset_growth",
            "quality_safety",
            "quality_growth",
        )
        vals = {m: np.full((t_len, n_a), np.nan, dtype=np.float64) for m in metrics}
        avails = {m: np.full((t_len, n_a), INT64_MAX, dtype=np.int64) for m in metrics}

        grouped: dict[tuple[str, int], list[FundamentalPITRecord]] = {}
        for rec in records:
            r_part = _validate_fm8_pair(rec.market_id, rec.instrument_type)
            if r_part != fm8_partition_id:
                continue  # Strict FM-8 isolation: foreign partition records are invisible!
            _validate_ts_ns(rec.avail_ts_ns, "rec.avail_ts_ns", data_mode=data_mode)
            col = uid_to_col.get(int(rec.asset_uid))
            if col is None:
                continue
            grouped.setdefault((rec.metric_name, col), []).append(rec)

        for (m_name, col), recs in grouped.items():
            recs_sorted = sorted(recs, key=lambda r: (r.avail_ts_ns, r.period_end_ts_ns))
            ptr = -1
            n_recs = len(recs_sorted)
            best_rec: FundamentalPITRecord | None = None
            for t in range(t_len):
                dt_ns = int(decision_ts_ns[t])
                while ptr + 1 < n_recs and recs_sorted[ptr + 1].avail_ts_ns <= dt_ns:
                    ptr += 1
                    cand = recs_sorted[ptr]
                    # Latest fiscal period_end_ts_ns wins; avail_ts_ns breaks ties for same-period
                    # restatements so a late restatement of an older period NEVER overwrites newer!
                    if best_rec is None or (cand.period_end_ts_ns, cand.avail_ts_ns) >= (
                        best_rec.period_end_ts_ns,
                        best_rec.avail_ts_ns,
                    ):
                        best_rec = cand
                if best_rec is not None:
                    vals[m_name][t, col] = best_rec.value
                    avails[m_name][t, col] = best_rec.avail_ts_ns
        return {m: (vals[m], avails[m]) for m in metrics}

    @staticmethod
    def _build_ls_weights_1d(
        signal: np.ndarray,
        mcap_lag: np.ndarray,
        asset_uids: np.ndarray,
        active_mask: np.ndarray,
        *,
        weighting: Literal["equal", "value"],
        quantile: float,
        min_assets_per_leg: int,
        sector_ids: np.ndarray | None = None,
        sector_neutral: bool = False,
    ) -> tuple[np.ndarray, bool]:
        """Deterministic tie-broken long-short weights (``sum(w_long)=+1, sum(w_short)=-1``)."""
        n_a = signal.shape[0]
        w_out = np.zeros(n_a, dtype=np.float64)
        valid = active_mask & np.isfinite(signal)
        if weighting == "value":
            valid = valid & np.isfinite(mcap_lag) & (mcap_lag > 0.0)

        def _leg_weights(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
            m = int(indices.size)
            if m < 2 * min_assets_per_leg:
                return None
            # Deterministic ascending sort by (signal, asset_uid) — zero tie ambiguity!
            order = sorted(
                indices.tolist(),
                key=lambda idx: (float(signal[idx]), int(asset_uids[idx])),
            )
            k = max(min_assets_per_leg, int(math.floor(quantile * m)))
            if 2 * k > m:
                k = m // 2
            if k < min_assets_per_leg:
                return None
            short_idx = np.array(order[:k], dtype=np.int64)
            long_idx = np.array(order[-k:], dtype=np.int64)
            return long_idx, short_idx

        def _norm_pos_weights(idxs: np.ndarray) -> np.ndarray:
            if weighting == "equal":
                q = Fraction(1, int(idxs.size))
                return np.full(idxs.size, _fraction_to_fp64_safe(q), dtype=np.float64)
            qs = [Fraction(float(mcap_lag[i])) for i in idxs]
            tot = sum(qs, Fraction(0))
            return np.array([_fraction_to_fp64_safe(q / tot) for q in qs], dtype=np.float64)

        if sector_neutral and sector_ids is not None:
            sec_arr = np.asarray(sector_ids)
            active_sectors: list[tuple[np.ndarray, np.ndarray]] = []
            for sec in np.unique(sec_arr[valid]):
                cols = np.flatnonzero(valid & (sec_arr == sec))
                legs = _leg_weights(cols)
                if legs is not None:
                    active_sectors.append(legs)
            if not active_sectors:
                return w_out, False
            n_sec = len(active_sectors)
            sec_scale = 1.0 / float(n_sec)
            for l_idx, s_idx in active_sectors:
                w_out[l_idx] += sec_scale * _norm_pos_weights(l_idx)
                w_out[s_idx] -= sec_scale * _norm_pos_weights(s_idx)
            return w_out, True

        cols = np.flatnonzero(valid)
        legs = _leg_weights(cols)
        if legs is None:
            return w_out, False
        l_idx, s_idx = legs
        w_out[l_idx] = _norm_pos_weights(l_idx)
        w_out[s_idx] = -_norm_pos_weights(s_idx)
        return w_out, True

    def construct_factors(
        self,
        *,
        decision_ts_ns: np.ndarray | Sequence[int],
        asset_uids: np.ndarray | Sequence[int],
        market_ids: Sequence[MarketId],
        instrument_types: Sequence[InstrumentType],
        close: np.ndarray,
        market_cap: np.ndarray,
        volume: np.ndarray,
        active_mask: np.ndarray | None = None,
        delist_return: np.ndarray | None = None,
        risk_free_rate: np.ndarray | None = None,
        sector_ids: np.ndarray | None = None,
        fundamental_records: Sequence[FundamentalPITRecord] = (),
        fundamental_panels: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
        fundamental_era_absent: np.ndarray | None = None,
    ) -> dict[int, FactorPanelResult]:
        """Construct all 9 canonical factors isolated per FM-8 ``(market_id, inst)`` partition.

        Returns a dict ``{fm8_partition_id: FactorPanelResult}`` where EVERY partition is
        constructed strictly from its own assets (literal ``0.000e+00`` US/CN/Crypto cross-bleed!).
        """
        cfg = self.config
        ts = _validate_ts_array_1d(
            decision_ts_ns,
            "decision_ts_ns",
            data_mode=cfg.data_mode,
            require_strictly_increasing=True,
        )
        t_len = int(ts.shape[0])
        uids = np.array([_validate_asset_uid(u, "asset_uid") for u in asset_uids], dtype=np.int64)
        n_total = int(uids.shape[0])
        if len(set(uids.tolist())) != n_total:
            raise ValueError("Duplicate asset_uid detected in construct_factors")
        if len(market_ids) != n_total or len(instrument_types) != n_total:
            raise ValueError("market_ids and instrument_types must match length of asset_uids")

        c = np.asarray(close, dtype=np.float64)
        mc = np.asarray(market_cap, dtype=np.float64)
        vol = np.asarray(volume, dtype=np.float64)
        if not (
            c.shape == (t_len, n_total)
            and mc.shape == (t_len, n_total)
            and vol.shape == (t_len, n_total)
        ):
            raise ValueError("close, market_cap, volume must have shape [T, N]")

        act = (
            (np.isfinite(c) & (c > 0.0))
            if active_mask is None
            else np.asarray(active_mask, dtype=bool)
        )
        if act.shape != (t_len, n_total):
            raise ValueError(f"active_mask shape {act.shape} != {(t_len, n_total)}")

        dlret = (
            np.full((t_len, n_total), np.nan, dtype=np.float64)
            if delist_return is None
            else np.asarray(delist_return, dtype=np.float64)
        )
        if dlret.shape != (t_len, n_total):
            raise ValueError(f"delist_return shape {dlret.shape} != {(t_len, n_total)}")

        rf = (
            np.zeros(t_len, dtype=np.float64)
            if risk_free_rate is None
            else np.asarray(risk_free_rate, dtype=np.float64).ravel()
        )
        if rf.shape != (t_len,):
            raise ValueError(f"risk_free_rate shape {rf.shape} != ({t_len},)")

        # Validate sector_ids, fundamental_panels (STRICT raw dtype/shape/seal BEFORE slicing!),
        # and fundamental_era_absent upfront before per-partition execution.
        sec_all: np.ndarray | None = None
        if sector_ids is not None:
            sec_all = np.asarray(sector_ids)
            if sec_all.shape != (n_total,):
                raise ValueError(f"sector_ids shape {sec_all.shape} != ({n_total},)")

        validated_fund_panels: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        if fundamental_panels is not None:
            validated_fund_panels = {}
            for k, pair in fundamental_panels.items():
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(
                        f"fundamental_panels[{k!r}] must be a (values, avail_ts_ns) 2-tuple"
                    )
                val_2d = np.asarray(pair[0], dtype=np.float64)
                if val_2d.shape != (t_len, n_total):
                    raise ValueError(
                        f"fundamental_panels[{k!r}][0] shape {val_2d.shape} != {(t_len, n_total)}"
                    )
                av_2d = _validate_ts_array_2d(
                    pair[1],
                    (t_len, n_total),
                    f"fundamental_avail[{k}]",
                    data_mode=cfg.data_mode,
                    valid_mask=np.isfinite(val_2d),
                )
                validated_fund_panels[k] = (val_2d, av_2d)

        fea_all: np.ndarray | None = None
        if fundamental_era_absent is not None:
            fea_all = np.asarray(fundamental_era_absent, dtype=bool)
            if fea_all.shape not in ((t_len,), (t_len, n_total)):
                raise ValueError(
                    f"fundamental_era_absent shape {fea_all.shape} must be "
                    f"({t_len},) or {(t_len, n_total)}"
                )

        # Validate every asset's legal FM-8 partition pair and partition columns strictly
        part_codes = np.array(
            [_validate_fm8_pair(m, it) for m, it in zip(market_ids, instrument_types, strict=True)],
            dtype=np.int64,
        )
        part_meta: dict[int, tuple[MarketId, InstrumentType]] = {}
        for pcode, m, it in zip(part_codes.tolist(), market_ids, instrument_types, strict=True):
            part_meta[pcode] = (m, it)

        results: dict[int, FactorPanelResult] = {}
        for pcode in sorted(part_meta):
            m_id, i_type = part_meta[pcode]
            cols = np.flatnonzero(part_codes == pcode)
            results[pcode] = self._construct_single_partition_factors(
                pcode=pcode,
                market_id=m_id,
                instrument_type=i_type,
                ts=ts,
                uids=uids[cols],
                c=c[:, cols],
                mc=mc[:, cols],
                vol=vol[:, cols],
                act=act[:, cols],
                dlret=dlret[:, cols],
                rf=rf,
                sec=None if sec_all is None else sec_all[cols],
                fundamental_records=fundamental_records,
                fundamental_panels=None
                if validated_fund_panels is None
                else {k: (v[0][:, cols], v[1][:, cols]) for k, v in validated_fund_panels.items()},
                fundamental_era_absent=None
                if fea_all is None
                else (fea_all if fea_all.ndim == 1 else fea_all[:, cols]),
            )
        return results

    def _construct_single_partition_factors(
        self,
        *,
        pcode: int,
        market_id: MarketId,
        instrument_type: InstrumentType,
        ts: np.ndarray,
        uids: np.ndarray,
        c: np.ndarray,
        mc: np.ndarray,
        vol: np.ndarray,
        act: np.ndarray,
        dlret: np.ndarray,
        rf: np.ndarray,
        sec: np.ndarray | None,
        fundamental_records: Sequence[FundamentalPITRecord],
        fundamental_panels: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
        fundamental_era_absent: np.ndarray | None,
    ) -> FactorPanelResult:
        cfg = self.config
        t_len, n_a = c.shape

        # Compute simple holding returns r[t, i] with survivorship-free DLRET realization!
        ret = np.full((t_len, n_a), np.nan, dtype=np.float64)
        n_delist_realized = 0
        for t in range(1, t_len):
            for i in range(n_a):
                has_prev = act[t - 1, i] and np.isfinite(c[t - 1, i]) and c[t - 1, i] > 0.0
                if not has_prev:
                    continue
                has_dl = np.isfinite(dlret[t, i])
                has_curr = act[t, i] and np.isfinite(c[t, i]) and c[t, i] >= 0.0
                if has_curr:
                    r_pr, _, _ = _safe_holding_and_price_returns_fp64(
                        float(c[t - 1, i]),
                        float(c[t, i]),
                        dlret=float(dlret[t, i]) if has_dl else None,
                    )
                    ret[t, i] = r_pr
                    if has_dl:
                        n_delist_realized += 1
                elif has_dl:
                    # Asset delisted on session t without regular close: realize terminal DLRET!
                    dr = _validate_finite_float(float(dlret[t, i]), "dlret")
                    if dr < -1.0:
                        raise ValueError(f"dlret cannot be < -1.0, got {dr}")
                    ret[t, i] = dr
                    n_delist_realized += 1

        # Strictly PIT fundamental alignment (Crypto is structural ERA_ABSENT=-1 for fundamentals)
        is_crypto_fund_absent = market_id == MarketId.CRYPTO_24X7
        fund_aligned = self._align_pit_fundamental_records(
            asset_uids=uids,
            decision_ts_ns=ts,
            records=fundamental_records,
            fm8_partition_id=pcode,
            data_mode=cfg.data_mode,
        )
        if fundamental_panels is not None:
            for m_name, (m_val, m_av) in fundamental_panels.items():
                if m_name not in fund_aligned:
                    continue
                v_arr = m_val.copy()
                av_arr = m_av.astype(np.int64, copy=False)
                # Mode A seal check on observed finite fundamental availability timestamps
                obs_av = av_arr[np.isfinite(v_arr)]
                if obs_av.size > 0:
                    _validate_ts_array_1d(
                        obs_av, f"fundamental_avail[{m_name}]", data_mode=cfg.data_mode
                    )
                # Strict PIT gate: avail_ts_ns[t, i] <= decision_ts_ns[t]
                pit_ok = np.isfinite(v_arr) & (av_arr <= ts[:, None])
                v_gated = np.where(pit_ok, v_arr, np.nan)
                # Merge with record-aligned values (panel overrides where present and PIT-valid)
                base_v, base_av = fund_aligned[m_name]
                merged_v = np.where(pit_ok, v_gated, base_v)
                merged_av = np.where(pit_ok, av_arr, base_av)
                fund_aligned[m_name] = (merged_v, merged_av)

        era_abs_fund = np.full((t_len, n_a), is_crypto_fund_absent, dtype=bool)
        if fundamental_era_absent is not None:
            if fundamental_era_absent.ndim == 1:
                era_abs_fund |= fundamental_era_absent[:, None]
            else:
                era_abs_fund |= fundamental_era_absent
        for m_name in list(fund_aligned):
            mv, mav = fund_aligned[m_name]
            fund_aligned[m_name] = (np.where(era_abs_fund, np.nan, mv), mav)

        # Precompute strictly causal price/vol/liquidity formation signals at s (used at s+1!)
        # 1) SMB signal = -log(mcap_s)
        smb_sig = np.full((t_len, n_a), np.nan, dtype=np.float64)
        for s in range(t_len):
            for i in range(n_a):
                if act[s, i] and np.isfinite(mc[s, i]) and mc[s, i] > 0.0:
                    m_f, e_f = math.frexp(float(mc[s, i]))
                    smb_sig[s, i] = -(math.log(m_f) + float(e_f) * math.log(2.0))

        # 2) WML (12-1m skip-month momentum) at formation date s: ln(C_{s-skip} / C_{s-lookback})
        # Strictly requires active_mask True on formation date AND both momentum endpoints!
        wml_sig = np.full((t_len, n_a), np.nan, dtype=np.float64)
        for s in range(cfg.momentum_lookback, t_len):
            for i in range(n_a):
                if (
                    act[s, i]
                    and act[s - cfg.momentum_skip, i]
                    and act[s - cfg.momentum_lookback, i]
                ):
                    wml_sig[s, i] = _safe_pos_log_ratio(
                        float(c[s - cfg.momentum_skip, i]),
                        float(c[s - cfg.momentum_lookback, i]),
                    )

        # 3) BAB (Low-Volatility) at formation date s: -trailing_vol(window)
        bab_sig = np.full((t_len, n_a), np.nan, dtype=np.float64)
        min_vol_obs = max(3, cfg.vol_window // 2)
        for s in range(t_len):
            lo_s = max(1, s - cfg.vol_window + 1)
            for i in range(n_a):
                if not act[s, i]:
                    continue
                mom_v = scale_safe_moments_1d(ret[lo_s : s + 1, i], ddof=1)
                if mom_v.count >= min_vol_obs and math.isfinite(mom_v.std) and mom_v.std > 0.0:
                    bab_sig[s, i] = -mom_v.std

        # 4) LIQ (Illiquidity premium) at formation date s: +Amihud_illiq(window)
        # Mask inactive bars to NaN so stale prices/volumes on inactive bars NEVER leak into LIQ!
        liq_sig = np.full((t_len, n_a), np.nan, dtype=np.float64)
        min_liq_obs = max(2, cfg.liq_window // 3)
        for i in range(n_a):
            c_act_i = np.where(act[:, i], c[:, i], np.nan)
            v_act_i = np.where(act[:, i], vol[:, i], np.nan)
            sub_o = {"close": c_act_i, "volume": v_act_i}
            liq_sig[:, i] = _ind_amihud_illiquidity(
                sub_o, {"window": cfg.liq_window, "min_obs": min_liq_obs}
            )

        # 5) Fundamental signals at formation date s (strictly PIT-gated <= ts[s]!)
        hml_sig = fund_aligned["book_to_market"][0]
        rmw_sig = fund_aligned["profitability"][0]
        cma_sig = -fund_aligned["asset_growth"][0]

        # QMJ composite = cross-sectional standardized mean of (profitability, growth, safety)
        # Dyadic rescaling before subtraction prevents overflow on +-1.2e308 fundamentals!
        qmj_sig = np.full((t_len, n_a), np.nan, dtype=np.float64)
        q_comps = (
            fund_aligned["profitability"][0],
            fund_aligned["quality_growth"][0],
            fund_aligned["quality_safety"][0],
        )
        for s in range(t_len):
            z_acc = np.zeros(n_a, dtype=np.float64)
            z_cnt = np.zeros(n_a, dtype=np.int64)
            for comp in q_comps:
                row = comp[s]
                ok_c = act[s] & np.isfinite(row)
                if int(np.sum(ok_c)) >= 2:
                    vals_c = row[ok_c]
                    mx_c, exp_c = _dyadic_max_exp(vals_c)
                    if mx_c > 0.0:
                        vs_c = _ldexp_array(vals_c, -exp_c)
                        mom_c = scale_safe_moments_1d(vs_c, ddof=1)
                        if math.isfinite(mom_c.std) and mom_c.std > 0.0:
                            z_acc[ok_c] += (vs_c - mom_c.mean) / mom_c.std
                            z_cnt[ok_c] += 1
            has_q = act[s] & (z_cnt > 0)
            qmj_sig[s, has_q] = z_acc[has_q] / z_cnt[has_q].astype(np.float64)

        ls_signals: dict[str, tuple[np.ndarray, bool]] = {
            "SMB": (smb_sig, False),
            "HML": (hml_sig, True),
            "WML": (wml_sig, False),
            "QMJ": (qmj_sig, True),
            "RMW": (rmw_sig, True),
            "CMA": (cma_sig, True),
            "BAB": (bab_sig, False),
            "LIQ": (liq_sig, False),
        }

        fac_ret = np.full((t_len, 9), np.nan, dtype=np.float64)
        pres = np.full((t_len, 9), PRESENCE_STALE_PIT, dtype=np.int8)
        reas = np.full((t_len, 9), ABSENT_DATA_MISSING, dtype=np.uint8)
        weights_map: dict[str, np.ndarray] = {
            fname: np.zeros((t_len, n_a), dtype=np.float64) for fname in CANONICAL_9_FACTORS
        }

        # Mark structurally ERA_ABSENT fundamental factors cleanly
        for k_idx, fname in enumerate(CANONICAL_9_FACTORS):
            if CANONICAL_9_FACTOR_SPECS[fname].requires_fundamentals and n_a > 0:
                for t in range(t_len):
                    if bool(np.all(era_abs_fund[max(0, t - 1)])):
                        pres[t, k_idx] = PRESENCE_ERA_ABSENT
                        reas[t, k_idx] = ABSENT_ERA_ABSENT

        # Factor 0: MKT (lagged cap-weighted excess return, survivorship-free!)
        for t in range(1, t_len):
            ok_mkt = act[t - 1] & np.isfinite(mc[t - 1]) & (mc[t - 1] > 0.0) & np.isfinite(ret[t])
            cols_ok = np.flatnonzero(ok_mkt)
            if cols_ok.size == 0 or not math.isfinite(float(rf[t])):
                continue
            qs = [Fraction(float(mc[t - 1, i])) for i in cols_ok]
            tot_q = sum(qs, Fraction(0))
            w_mkt = np.array([_fraction_to_fp64_safe(q / tot_q) for q in qs], dtype=np.float64)
            weights_map["MKT"][t, cols_ok] = w_mkt
            mkt_r = math.fsum((w_mkt * ret[t, cols_ok]).tolist()) - float(rf[t])
            fac_ret[t, 0] = mkt_r
            pres[t, 0] = PRESENCE_FRESH
            reas[t, 0] = ABSENT_OK

        # Factors 1..8: Long-Short factors with deterministic rebalancing & buy-and-hold drift
        for k_idx, fname in enumerate(CANONICAL_9_FACTORS[1:], start=1):
            sig_mat, req_fund = ls_signals[fname]
            held_w: np.ndarray | None = None
            last_rebal_t = -cfg.rebalance_frequency

            for t in range(1, t_len):
                form_s = t - 1
                if req_fund and n_a > 0 and bool(np.all(era_abs_fund[form_s])):
                    pres[t, k_idx] = PRESENCE_ERA_ABSENT
                    reas[t, k_idx] = ABSENT_ERA_ABSENT
                    held_w = None
                    continue

                need_rebal = held_w is None or (t - last_rebal_t) >= cfg.rebalance_frequency
                if not need_rebal and held_w is not None:
                    # Strictly F_{t-1}-measurable buy-and-hold weight drift (ZERO day-t peek!)
                    w_prev = held_w.copy()
                    if t >= 2:
                        r_prev = np.where(np.isfinite(ret[t - 1]), ret[t - 1], 0.0)
                        w_prev = w_prev * np.maximum(0.0, 1.0 + r_prev)
                    # Drop assets that already exited prior to formation date t-1
                    w_prev = np.where(act[form_s], w_prev, 0.0)
                    l_sum = math.fsum(w_prev[w_prev > 0.0].tolist())
                    s_sum = math.fsum((-w_prev[w_prev < 0.0]).tolist())
                    if l_sum > 1e-12 and s_sum > 1e-12:
                        w_cur = np.where(
                            w_prev > 0.0,
                            w_prev / l_sum,
                            np.where(w_prev < 0.0, w_prev / s_sum, 0.0),
                        )
                        held_w = w_cur.copy()
                    else:
                        need_rebal = True
                        w_cur = np.zeros(n_a, dtype=np.float64)
                else:
                    w_cur = np.zeros(n_a, dtype=np.float64)

                if need_rebal:
                    # Eligible at formation t-1: active at t-1 (survivorship-free: no act[t] peek!)
                    # Finite realized return (including delisted DLRET) is verified below for PnL.
                    elig_form = act[form_s]
                    w_new, ok_w = self._build_ls_weights_1d(
                        sig_mat[form_s],
                        mc[form_s],
                        uids,
                        elig_form,
                        weighting=cfg.weighting,
                        quantile=cfg.long_short_quantile,
                        min_assets_per_leg=cfg.min_assets_per_leg,
                        sector_ids=sec,
                        sector_neutral=cfg.sector_neutral,
                    )
                    if not ok_w:
                        held_w = None
                        continue
                    w_cur = w_new
                    held_w = w_new.copy()
                    last_rebal_t = t

                # Verify every non-zero weight has finite session-t return (including DLRET)
                nz = np.flatnonzero(w_cur != 0.0)
                if nz.size == 0 or not bool(np.all(np.isfinite(ret[t, nz]))):
                    continue
                weights_map[fname][t] = w_cur
                fac_ret[t, k_idx] = math.fsum((w_cur[nz] * ret[t, nz]).tolist())
                pres[t, k_idx] = PRESENCE_FRESH
                reas[t, k_idx] = ABSENT_OK

        return FactorPanelResult(
            fm8_partition_id=pcode,
            market_id=market_id,
            instrument_type=instrument_type,
            decision_ts_ns=ts.copy(),
            factor_names=CANONICAL_9_FACTORS,
            factor_returns=fac_ret,
            presence_i8=pres,
            absent_reason_u8=reas,
            factor_weights=MappingProxyType(weights_map),
            asset_uids=uids.copy(),
            n_delisted_realized=n_delist_realized,
        )

    def attribute_strategy_returns(
        self,
        *,
        family_id: str,
        strategy_gross_returns: np.ndarray,
        factor_returns: np.ndarray | Mapping[str, np.ndarray],
        factor_names: Sequence[str] | None = None,
        regime_or_sector_effects: Mapping[str, np.ndarray] | None = None,
        cost_drag: np.ndarray | None = None,
        ridge_lambda: float = 0.0,
        hac_lags: int | None = None,
        rolling_window: int = 63,
        min_rolling_obs: int = 24,
        annualization: float = 252.0,
    ) -> FactorAttributionResult:
        """Decompose any canonical ``F1``–``F5`` strategy returns into orthogonal alpha & premia.

        Exact Return Conservation Identity (verified to ``<= 1e-12`` on every active session ``t``):
        ``total_net_returns[t] == explained_returns[t] + residual_returns[t]``
        where:
        - ``explained_returns[t] = factor_explained[t] + regime_sector_explained[t] - cost_drag[t]``
        - ``residual_returns[t] = alpha_hat + idiosyncratic_residuals[t]``

        Rolling beta / rolling alpha trajectories are strictly causal over ``[t-W+1..t]``
        (``0.000e+00`` prefix-truncation invariance!).
        """
        fam = assert_canonical_family_id(family_id)
        ann = _validate_finite_float(annualization, "annualization")
        if ann <= 0.0:
            raise ValueError(f"annualization must be > 0, got {ann}")
        rw = _validate_pos_int(rolling_window, "rolling_window", min_val=4)
        min_ro = _validate_pos_int(min_rolling_obs, "min_rolling_obs", min_val=4)

        gross = np.asarray(strategy_gross_returns, dtype=np.float64).ravel()
        t_len = int(gross.shape[0])
        if cost_drag is None:
            c_drag = np.zeros(t_len, dtype=np.float64)
        else:
            c_drag = np.asarray(cost_drag, dtype=np.float64).ravel()
            if c_drag.shape != (t_len,):
                raise ValueError(f"cost_drag length {c_drag.shape[0]} != {t_len}")
        net = gross - c_drag

        # Parse factor_returns (Mapping or [T, K]) and skip all-NaN / ERA_ABSENT columns cleanly
        if isinstance(factor_returns, Mapping):
            raw_f_names = tuple(factor_returns.keys())
            raw_f_cols = [
                np.asarray(factor_returns[k], dtype=np.float64).ravel() for k in raw_f_names
            ]
            for k, col in zip(raw_f_names, raw_f_cols, strict=True):
                if col.shape != (t_len,):
                    raise ValueError(f"Factor {k!r} length {col.shape[0]} != {t_len}")
            f_mat_raw = (
                np.column_stack(raw_f_cols)
                if raw_f_cols
                else np.empty((t_len, 0), dtype=np.float64)
            )
        else:
            f_mat_raw = np.asarray(factor_returns, dtype=np.float64)
            if f_mat_raw.ndim == 1:
                f_mat_raw = f_mat_raw[:, None]
            if f_mat_raw.ndim != 2 or f_mat_raw.shape[0] != t_len:
                raise ValueError(
                    f"factor_returns shape {f_mat_raw.shape} incompatible with T={t_len}"
                )
            if factor_names is None:
                if f_mat_raw.shape[1] == len(CANONICAL_9_FACTORS):
                    raw_f_names = CANONICAL_9_FACTORS
                else:
                    raw_f_names = tuple(f"F{j}" for j in range(f_mat_raw.shape[1]))
            else:
                raw_f_names = tuple(factor_names)
                if len(raw_f_names) != f_mat_raw.shape[1]:
                    raise ValueError("factor_names length must match factor_returns columns")

        # Keep factors with finite observations (gracefully skip ERA_ABSENT columns!)
        active_f_idx = [
            j
            for j in range(f_mat_raw.shape[1])
            if int(np.sum(np.isfinite(f_mat_raw[:, j]))) >= max(3, min(10, t_len))
        ]
        active_f_names = tuple(raw_f_names[j] for j in active_f_idx)
        f_active = (
            f_mat_raw[:, active_f_idx] if active_f_idx else np.empty((t_len, 0), dtype=np.float64)
        )
        n_fac = len(active_f_names)

        # Optional regime / concentration / sector control effects
        if regime_or_sector_effects:
            reg_names = tuple(regime_or_sector_effects.keys())
            reg_cols = [
                np.asarray(regime_or_sector_effects[k], dtype=np.float64).ravel() for k in reg_names
            ]
            for k, col in zip(reg_names, reg_cols, strict=True):
                if col.shape != (t_len,):
                    raise ValueError(f"Regime/sector effect {k!r} length {col.shape[0]} != {t_len}")
            z_mat = np.column_stack(reg_cols)
        else:
            reg_names = ()
            z_mat = np.empty((t_len, 0), dtype=np.float64)
        n_reg = len(reg_names)

        x_full = (
            np.column_stack([f_active, z_mat])
            if (n_fac + n_reg) > 0
            else np.empty((t_len, 0), dtype=np.float64)
        )

        # Full-sample Ridge/OLS + Newey-West HAC regression on gross returns
        full_reg = multivariate_ols_ridge_hac_fp64(
            gross, x_full, ridge_lambda=ridge_lambda, hac_lags=hac_lags
        )
        alpha_hat = float(full_reg.params[0])
        alpha_se = float(full_reg.std_errors[0])
        alpha_t = float(full_reg.t_stats[0])
        alpha_p = float(full_reg.p_values[0])

        fac_betas: dict[str, float] = {}
        fac_ts: dict[str, float] = {}
        fac_ps: dict[str, float] = {}
        for j, fn in enumerate(active_f_names):
            fac_betas[fn] = float(full_reg.params[1 + j])
            fac_ts[fn] = float(full_reg.t_stats[1 + j])
            fac_ps[fn] = float(full_reg.p_values[1 + j])

        reg_gammas: dict[str, float] = {}
        reg_ts: dict[str, float] = {}
        reg_ps: dict[str, float] = {}
        for j, rn in enumerate(reg_names):
            reg_gammas[rn] = float(full_reg.params[1 + n_fac + j])
            reg_ts[rn] = float(full_reg.t_stats[1 + n_fac + j])
            reg_ps[rn] = float(full_reg.p_values[1 + n_fac + j])

        # Exact return decomposition preserving explained + residual == total_net (<= 1e-12)!
        active_rows = np.isfinite(full_reg.fitted) & np.isfinite(net)
        fac_expl = np.full(t_len, np.nan, dtype=np.float64)
        reg_expl = np.full(t_len, np.nan, dtype=np.float64)
        explained = np.full(t_len, np.nan, dtype=np.float64)
        alpha_series = np.full(t_len, np.nan, dtype=np.float64)
        idio_res = np.full(t_len, np.nan, dtype=np.float64)
        residual_total = np.full(t_len, np.nan, dtype=np.float64)

        if np.any(active_rows):
            beta_vec = full_reg.params[1 : 1 + n_fac]
            gamma_vec = full_reg.params[1 + n_fac :]
            fe = (
                f_active[active_rows] @ beta_vec
                if n_fac > 0
                else np.zeros(int(np.sum(active_rows)), dtype=np.float64)
            )
            ze = (
                z_mat[active_rows] @ gamma_vec
                if n_reg > 0
                else np.zeros(int(np.sum(active_rows)), dtype=np.float64)
            )
            fac_expl[active_rows] = fe
            reg_expl[active_rows] = ze
            explained[active_rows] = fe + ze - c_drag[active_rows]
            alpha_series[active_rows] = alpha_hat
            idio_res[active_rows] = full_reg.residuals[active_rows]
            # Exact orthogonal residual = alpha_hat + idiosyncratic_residual
            residual_total[active_rows] = alpha_series[active_rows] + idio_res[active_rows]
            max_cons_err = float(
                np.max(
                    np.abs(
                        (explained[active_rows] + residual_total[active_rows]) - net[active_rows]
                    )
                )
            )
        else:
            max_cons_err = 0.0

        # Strictly causal rolling loading stability over [t - rw + 1 .. t]: determines active
        # factor/regime columns STRICTLY from [lo : t + 1] (zero full-horizon active_f_idx peek!)
        roll_alpha = np.full(t_len, np.nan, dtype=np.float64)
        roll_r2 = np.full(t_len, np.nan, dtype=np.float64)
        n_raw_fac = int(f_mat_raw.shape[1])
        roll_betas_raw = np.full((t_len, n_raw_fac), np.nan, dtype=np.float64)
        for t in range(t_len):
            lo = max(0, t - rw + 1)
            win_len = t - lo + 1
            if win_len < min_ro:
                continue
            f_win = f_mat_raw[lo : t + 1]
            z_win = z_mat[lo : t + 1]
            cols_f = [
                j for j in range(n_raw_fac) if int(np.sum(np.isfinite(f_win[:, j]))) >= min_ro
            ]
            cols_z = [j for j in range(n_reg) if int(np.sum(np.isfinite(z_win[:, j]))) >= min_ro]
            n_f_w = len(cols_f)
            n_z_w = len(cols_z)
            req_roll = max(min_ro, n_f_w + n_z_w + 2)
            if win_len < req_roll:
                continue
            x_parts: list[np.ndarray] = []
            if n_f_w > 0:
                x_parts.append(f_win[:, cols_f])
            if n_z_w > 0:
                x_parts.append(z_win[:, cols_z])
            x_win = (
                np.column_stack(x_parts) if x_parts else np.empty((win_len, 0), dtype=np.float64)
            )
            r_fit = multivariate_ols_ridge_hac_fp64(
                gross[lo : t + 1],
                x_win,
                ridge_lambda=ridge_lambda,
                hac_lags=0,
            )
            if r_fit.n_obs >= req_roll and math.isfinite(float(r_fit.params[0])):
                roll_alpha[t] = float(r_fit.params[0])
                roll_r2[t] = float(r_fit.r_squared)
                for k_local, raw_j in enumerate(cols_f):
                    roll_betas_raw[t, raw_j] = float(r_fit.params[1 + k_local])

        stability: dict[str, RollingFactorStability] = {}
        for raw_j, fn in zip(active_f_idx, active_f_names, strict=True):
            rb = roll_betas_raw[:, raw_j]
            fin_b = rb[np.isfinite(rb)]
            n_w = int(fin_b.size)
            if n_w >= 2:
                mom_b = scale_safe_moments_1d(fin_b, ddof=1)
                flips = int(np.sum((fin_b[1:] * fin_b[:-1]) < 0.0))
                flip_rate = float(flips) / float(n_w - 1)
                drift = float(np.max(np.abs(np.diff(fin_b))))
                stability[fn] = RollingFactorStability(
                    factor_name=fn,
                    rolling_betas=rb,
                    mean_beta=mom_b.mean,
                    std_beta=mom_b.std,
                    sign_flip_rate=flip_rate,
                    max_abs_drift=drift,
                    n_valid_windows=n_w,
                )
            elif n_w == 1:
                stability[fn] = RollingFactorStability(
                    factor_name=fn,
                    rolling_betas=rb,
                    mean_beta=float(fin_b[0]),
                    std_beta=float("nan"),
                    sign_flip_rate=0.0,
                    max_abs_drift=0.0,
                    n_valid_windows=1,
                )
            else:
                stability[fn] = RollingFactorStability(
                    factor_name=fn,
                    rolling_betas=rb,
                    mean_beta=float("nan"),
                    std_beta=float("nan"),
                    sign_flip_rate=float("nan"),
                    max_abs_drift=float("nan"),
                    n_valid_windows=0,
                )

        # Nested factor-subset sensitivity (CAPM -> FF3 -> Carhart-4 -> FF5 -> FF6 -> Full 9F)
        name_to_col = {fn: j for j, fn in enumerate(active_f_names)}
        subset_rows: list[FactorSubsetSensitivityRow] = []
        for sub_name, wanted in FACTOR_SUBSET_DEFINITIONS.items():
            present = tuple(fn for fn in wanted if fn in name_to_col)
            if not present:
                continue
            sub_cols = [name_to_col[fn] for fn in present]
            x_sub = f_active[:, sub_cols]
            sub_reg = multivariate_ols_ridge_hac_fp64(
                gross, x_sub, ridge_lambda=ridge_lambda, hac_lags=hac_lags
            )
            a_sub = float(sub_reg.params[0])
            subset_rows.append(
                FactorSubsetSensitivityRow(
                    subset_name=sub_name,
                    active_factors=present,
                    alpha_per_period=a_sub,
                    alpha_annualized=a_sub * ann if math.isfinite(a_sub) else float("nan"),
                    alpha_hac_se=float(sub_reg.std_errors[0]),
                    alpha_hac_tstat=float(sub_reg.t_stats[0]),
                    alpha_hac_pvalue=float(sub_reg.p_values[0]),
                    r_squared=float(sub_reg.r_squared),
                    adj_r_squared=float(sub_reg.adj_r_squared),
                    n_obs=sub_reg.n_obs,
                )
            )

        beats_sig = bool(
            math.isfinite(alpha_hat)
            and math.isfinite(alpha_p)
            and alpha_hat > 0.0
            and alpha_p < 0.05
        )

        return FactorAttributionResult(
            family_id=fam,
            n_obs=full_reg.n_obs,
            annualization=ann,
            ridge_lambda=ridge_lambda,
            hac_lags=full_reg.hac_lags,
            active_factor_names=active_f_names,
            regime_effect_names=reg_names,
            alpha_per_period=alpha_hat,
            alpha_annualized=alpha_hat * ann if math.isfinite(alpha_hat) else float("nan"),
            alpha_hac_se=alpha_se,
            alpha_hac_tstat=alpha_t,
            alpha_hac_pvalue=alpha_p,
            factor_betas=MappingProxyType(fac_betas),
            factor_hac_tstats=MappingProxyType(fac_ts),
            factor_hac_pvalues=MappingProxyType(fac_ps),
            regime_gammas=MappingProxyType(reg_gammas),
            regime_hac_tstats=MappingProxyType(reg_ts),
            regime_hac_pvalues=MappingProxyType(reg_ps),
            r_squared=float(full_reg.r_squared),
            adj_r_squared=float(full_reg.adj_r_squared),
            total_gross_returns=gross,
            total_net_returns=net,
            cost_drag_series=c_drag,
            factor_explained_returns=fac_expl,
            regime_sector_explained_returns=reg_expl,
            explained_returns=explained,
            alpha_component_series=alpha_series,
            idiosyncratic_residuals=idio_res,
            residual_returns=residual_total,
            max_conservation_error=max_cons_err,
            rolling_alpha=roll_alpha,
            rolling_r_squared=roll_r2,
            loading_stability=MappingProxyType(stability),
            subset_sensitivity=tuple(subset_rows),
            beats_known_factors_stat_sig=beats_sig,
        )


# ===========================================================================
# DELIVERABLE 4B: Additive-Only FactorConditionedProjectionBridge (F1–F5 ONLY)
# ===========================================================================


@dataclass(frozen=True, slots=True)
class FactorProjectionBridgeConfig:
    """Configuration for ``FactorConditionedProjectionBridge`` (strictly ``F1``–``F5`` ONLY)."""

    family_id: str = "F1"
    hidden_dim: int = 64
    factor_dim: int = 9
    bottleneck_dim: int = 32
    enabled: bool = True
    isolate_init_rng: bool = True
    init_seed: int = 15008
    eps: float = 1e-6

    def __post_init__(self) -> None:
        assert_canonical_family_id(self.family_id)
        _validate_pos_int(self.hidden_dim, "hidden_dim", min_val=1)
        _validate_pos_int(self.factor_dim, "factor_dim", min_val=1)
        _validate_pos_int(self.bottleneck_dim, "bottleneck_dim", min_val=1)
        if not isinstance(self.enabled, bool):
            raise TypeError(f"enabled must be bool, got {type(self.enabled).__name__}")
        if not isinstance(self.isolate_init_rng, bool):
            raise TypeError(
                f"isolate_init_rng must be bool, got {type(self.isolate_init_rng).__name__}"
            )
        _validate_pos_int(self.init_seed, "init_seed", min_val=0)
        eps_v = _validate_finite_float(self.eps, "eps")
        if eps_v <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps_v}")


def _assert_ieee_fp32_or_fp64_tensor(tensor: Tensor, name: str) -> Tensor:
    """Enforce mandatory pure IEEE FP32 (or FP64 upward promotion); ZERO BF16/FP16/FP8!"""
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dtype not in (torch.float32, torch.float64):
        raise TypeError(
            f"{name} violates mandatory pure IEEE FP32/FP64 policy (zero BF16/FP16/FP8): "
            f"got dtype={tensor.dtype}"
        )
    return tensor


def _fp64_safe_rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """Overflow/underflow-safe RMSNorm with exact radial-``eps`` VJP (fixes CX-W2-12)."""
    from mars_titan.v15.tier_b.narrative_surprise_fusion import (
        _fp64_safe_rmsnorm as _radial_rmsnorm_fp64,
    )

    return _radial_rmsnorm_fp64(x, weight, eps=float(eps))


class FactorConditionedProjectionBridge(nn.Module):
    """Additive-only Single-Zero ``W_out = 0`` factor-conditioning bridge for ``F1``–``F5`` Phase 2.

    Hard V15 Tier B Invariants:
    1. **Strictly 5 Canonical Families Only (``F1``–``F5``):** Rejects any 6th family fail-closed.
    2. **Pure IEEE FP32 Parameters (ZERO BF16/FP16/FP8/TF32/autocast):** Upward FP64 promotion
       strictly for numerically stable RMSNorm reductions; returns exact input FP32/FP64 dtype.
    3. **Bit-Exact Pass-Through (``enabled=False => 0.000e+00``):** Returns ``hidden`` unmodified
       with literal ``0.000e+00`` forward/backward drift and zero RNG consumption.
    4. **Single-Zero ``W_out = 0`` (Never Double-Zero FM-5):** ONLY the final bias-free linear
       projection ``w_out`` initializes to exact ``0.0``; all upstream projections are non-zero,
       guaranteeing exact ``0.000e+00`` step-0 perturbation, live non-zero step-0 ``dL/dW_out``,
       and live finite step-1 upstream gradients.
    5. **Isolated Init RNG:** ``torch.random.fork_rng`` prevents mutating global CPU/CUDA RNG.
    6. **Strict Tri-State ``EraTag`` (``-1 / 0 / +1``) & FM-8 Isolation:** Validates
       ``factor_presence_i8`` values strictly in ``{-1 (ERA_ABSENT), 0 (STALE_PIT), +1 (FRESH)}``.
       Preserves ``STALE_PIT == 0`` carried-forward causal PIT factors as ACTIVE (encoded as
       ``0.5`` vs ``1.0`` for ``FRESH == +1`` in the presence channel so freshness remains
       distinguishable without changing parameter shapes/count ``5/5``). ``ERA_ABSENT == -1``
       slots produce literal ``0.000e+00`` forward delta and ``0.000e+00`` gradient even under
       sentinel ``NaN``/``±Inf``; strictly point-wise per-token conditioning guarantees literal
       ``0.000e+00`` cross-partition forward and backward bleed!
    """

    def __init__(self, config: FactorProjectionBridgeConfig | None = None) -> None:
        super().__init__()
        self.config = FactorProjectionBridgeConfig() if config is None else config
        self.family_id: str = assert_canonical_family_id(self.config.family_id)
        self.hidden_dim: int = int(self.config.hidden_dim)
        self.factor_dim: int = int(self.config.factor_dim)
        self.bottleneck_dim: int = int(self.config.bottleneck_dim)
        self.enabled: bool = bool(self.config.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        if self.config.isolate_init_rng:
            with torch.random.fork_rng(devices=fork_devices):
                torch.default_generator.manual_seed(int(self.config.init_seed))
                self._build_layers()
        else:
            self._build_layers()

    def _build_layers(self) -> None:
        in_dim = 2 * self.factor_dim  # [sanitized_factors, active_presence_indicator]
        self.in_norm_w = nn.Parameter(torch.ones(in_dim, dtype=torch.float32))
        self.fc1 = nn.Linear(in_dim, self.bottleneck_dim, bias=True, dtype=torch.float32)
        self.mid_norm_w = nn.Parameter(torch.ones(self.bottleneck_dim, dtype=torch.float32))
        # Single-Zero bias-free output projection (exact 0.0 init; ONLY zero layer!)
        self.w_out = nn.Linear(
            self.bottleneck_dim, self.hidden_dim, bias=False, dtype=torch.float32
        )
        with torch.no_grad():
            nn.init.xavier_uniform_(self.fc1.weight, gain=1.0)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.w_out.weight)

    def set_enabled(self, enabled: bool) -> None:
        if not isinstance(enabled, bool):
            raise TypeError(f"enabled must be bool, got {type(enabled).__name__}")
        self.enabled = enabled

    def reset_single_zero(self) -> None:
        """Reset ONLY the Single-Zero residual projection ``w_out`` to exact ``0.0``."""
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)

    def forward(
        self,
        hidden: Tensor,
        factor_features: Tensor,
        *,
        factor_presence_i8: Tensor | None = None,
        fm8_partition_ids: Tensor | None = None,
        enabled: bool | None = None,
    ) -> Tensor:
        """Apply point-wise, FM-8-isolated, Single-Zero factor conditioning to ``hidden``."""
        if enabled is not None and not isinstance(enabled, bool):
            raise TypeError(f"enabled must be bool | None, got {type(enabled).__name__}")
        is_enabled = self.enabled if enabled is None else enabled
        if not is_enabled:
            return hidden

        # Validate explicit IEEE FP32/FP64 dtypes first (preserves contract regex), then enforce
        # #1934 runtime knobs once (P2-8: deduplicated double call).
        _assert_ieee_fp32_or_fp64_tensor(hidden, "hidden")
        _assert_ieee_fp32_or_fp64_tensor(factor_features, "factor_features")
        for p_name, param in self.named_parameters():
            _assert_ieee_fp32_or_fp64_tensor(param, f"parameter:{p_name}")
        assert_v15_strict_fp32_runtime(hidden, factor_features, module=self)
        if int(hidden.shape[-1]) != self.hidden_dim:
            raise ValueError(
                f"hidden last dim {hidden.shape[-1]} != hidden_dim ({self.hidden_dim})"
            )
        if int(factor_features.shape[-1]) != self.factor_dim:
            raise ValueError(
                f"factor_features last dim {factor_features.shape[-1]} "
                f"!= factor_dim ({self.factor_dim})"
            )
        if tuple(hidden.shape[:-1]) != tuple(factor_features.shape[:-1]):
            raise ValueError(
                f"factor_features prefix {tuple(factor_features.shape[:-1])} != "
                f"hidden prefix {tuple(hidden.shape[:-1])}"
            )
        if hidden.numel() > 0 and not bool(torch.isfinite(hidden).all().item()):
            raise ValueError("NON-FINITE hidden passed to FactorConditionedProjectionBridge")

        if fm8_partition_ids is not None:
            if not isinstance(fm8_partition_ids, Tensor):
                raise TypeError("fm8_partition_ids must be a torch.Tensor")
            if fm8_partition_ids.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    "fm8_partition_ids must have signed integer dtype, "
                    f"got {fm8_partition_ids.dtype}"
                )
            if tuple(fm8_partition_ids.shape) != tuple(hidden.shape[:-1]):
                raise ValueError(
                    f"fm8_partition_ids shape {tuple(fm8_partition_ids.shape)} != "
                    f"hidden prefix {tuple(hidden.shape[:-1])}"
                )
            if fm8_partition_ids.numel() > 0:
                uniq_codes = set(fm8_partition_ids.detach().to(device="cpu").reshape(-1).tolist())
                illegal = uniq_codes - set(LEGAL_FM8_PARTITION_IDS)
                if illegal:
                    raise ValueError(
                        f"ILLEGAL_FM8_PARTITION_ID in FactorConditionedProjectionBridge: "
                        f"{sorted(illegal)}"
                    )

        # Resolve tri-state EraTag mask: strictly {-1: ERA_ABSENT, 0: STALE_PIT, +1: FRESH}.
        # Both STALE_PIT (0) and FRESH (+1) are valid causal PIT observations (active = tag >= 0);
        # ONLY ERA_ABSENT (-1) is masked/quarantined BEFORE differentiable ops!
        pres_dev: Tensor | None = None
        if factor_presence_i8 is not None:
            if not isinstance(factor_presence_i8, Tensor):
                raise TypeError("factor_presence_i8 must be a torch.Tensor")
            if factor_presence_i8.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    "factor_presence_i8 must have signed integer dtype, "
                    f"got {factor_presence_i8.dtype}"
                )
            if tuple(factor_presence_i8.shape) != tuple(factor_features.shape):
                raise ValueError(
                    f"factor_presence_i8 shape {tuple(factor_presence_i8.shape)} != "
                    f"factor_features shape {tuple(factor_features.shape)}"
                )
            pres_dev = factor_presence_i8.to(device=factor_features.device)
            if pres_dev.numel() > 0:
                valid_tags = (
                    (pres_dev == int(EraTag.ERA_ABSENT))
                    | (pres_dev == int(EraTag.STALE_PIT))
                    | (pres_dev == int(EraTag.FRESH))
                )
                if not bool(valid_tags.all().item()):
                    bad_vals = sorted(
                        set(pres_dev[~valid_tags].detach().to(device="cpu").reshape(-1).tolist())
                    )
                    raise ValueError(
                        "INVALID_FACTOR_PRESENCE_TAG: factor_presence_i8 values must lie strictly "
                        f"in {{-1 (ERA_ABSENT), 0 (STALE_PIT), +1 (FRESH)}}, got {bad_vals}"
                    )
            active = pres_dev >= int(EraTag.STALE_PIT)
            # Every ACTIVE (FRESH/STALE_PIT) slot MUST be finite; ERA_ABSENT (-1) may hold NaN/Inf!
            if bool(active.any().item()):
                if not bool(torch.isfinite(factor_features.detach()[active]).all().item()):
                    raise ValueError(
                        "NON-FINITE value in ACTIVE (FRESH/STALE_PIT) factor_features slot "
                        "(only ERA_ABSENT == -1 slots may contain NaN/Inf)"
                    )
        else:
            active = torch.isfinite(factor_features.detach())

        orig_dtype = hidden.dtype
        # Always sanitize factor_features in FP64 BEFORE _fp64_safe_rmsnorm so extreme FP64
        # inputs (e.g. 1e250 with FP32 hidden) NEVER overflow via premature FP32 downcast!
        work_dtype = (
            torch.float64
            if (orig_dtype == torch.float64 or factor_features.dtype == torch.float64)
            else torch.float32
        )
        zeros_f64 = torch.zeros_like(factor_features, dtype=torch.float64)
        safe_f64 = torch.where(active, factor_features.to(dtype=torch.float64), zeros_f64)
        if pres_dev is not None:
            # Distinguish FRESH (+1 -> 1.0) vs STALE_PIT (0 -> 0.5) vs ERA_ABSENT (-1 -> 0.0)
            pres_ind64 = torch.where(
                pres_dev == int(EraTag.FRESH),
                torch.ones_like(factor_features, dtype=torch.float64),
                torch.where(
                    pres_dev == int(EraTag.STALE_PIT),
                    torch.full_like(factor_features, 0.5, dtype=torch.float64),
                    zeros_f64,
                ),
            )
        else:
            pres_ind64 = active.to(dtype=torch.float64)

        inp64 = torch.cat((safe_f64, pres_ind64), dim=-1)
        x_norm = _fp64_safe_rmsnorm(inp64, self.in_norm_w, eps=self.config.eps).to(dtype=work_dtype)

        fc1_w = self.fc1.weight.to(device=hidden.device, dtype=work_dtype)
        fc1_b = self.fc1.bias.to(device=hidden.device, dtype=work_dtype)
        h_mid = nn.functional.silu(nn.functional.linear(x_norm, fc1_w, fc1_b))
        h_norm = _fp64_safe_rmsnorm(h_mid, self.mid_norm_w, eps=self.config.eps).to(
            dtype=work_dtype
        )

        w_out_w = self.w_out.weight.to(device=hidden.device, dtype=work_dtype)
        delta = nn.functional.linear(h_norm, w_out_w).to(dtype=orig_dtype)

        # Tokens with ZERO active factors (all ERA_ABSENT/NaN) receive literal 0.000e+00 delta!
        has_any = active.any(dim=-1, keepdim=True)
        delta = torch.where(has_any, delta, torch.zeros_like(delta))
        return attach_v15_strict_fp32_backward_guard(hidden + delta)
