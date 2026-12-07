"""V15 Tier B Mejora D (Part 2): Live 3-Layer Causal Economic & Supply-Chain Graph Engine.

Clean-room FP64 + PyTorch implementation of Wall 3 (Part 2) for ``F4`` & ``CS-SSA``:
1. ``DynamicEconomicGraphV15``:
   Maintains and materializes a strictly causal, time-stamped **3-layer directed/weighted
   economic graph** with hard ``MODE_A_PRE2024`` (``< 2024-01-01T00:00:00Z``) seal enforcement:
   - **Layer 1 (Fundamental / Supply-Chain / Co-Mention):** explicit PIT supplier-customer &
     co-mention edges from SEC ``10-K``/``8-K`` & ``CNINFO`` filings stamped with
     ``filing_avail_ts_ns`` (edge strictly inactive until ``filing_avail_ts_ns <= decision_ts_ns``,
     with continuous exponential staleness decay).
   - **Layer 2 (Statistical RMT-Denoised Lead-Lag):** strictly trailing cross-asset correlation
     and lagged lead-lag adjacency computed exclusively on ``bar_avail_ts_ns <= decision_ts_ns``
     using FP64 Wishart Marchenko-Pastur denoising (``df_eff = T_eff - 1``,
     ``lambda_+ = (1 + sqrt(N_act / (T_eff - 1)))^2``) inside hard ``FM-8``
     ``(market_id, instrument_type)`` partitions for contemporaneous correlation, plus strictly
     lagged rectangular RMT lead-lag (``src_bar_avail < dst_bar_avail <= decision_ts_ns``).
   - **Layer 3 (Macro-Factor Bipartite Transmission):** shared causal exposure edges through
     rates (``RATES_10Y_2Y``), ``DXY``, ``HY_OAS``, ``CNY_USD``, and ``COMMODITIES`` shocks
     (``avail_ts_ns <= decision_ts_ns``), using node-local normalization (zero global cross-clock
     denominator bleed!) to enable **strict UTC cross-market propagation** (e.g., Taiwan/CN
     semiconductor factory delay at ``02:00Z`` -> US chip designer at ``14:30Z``; US close
     ``21:00Z`` day ``d-1`` -> CN open ``01:30Z`` day ``d``) while strictly honoring ``FM-8``
     same-clock isolation (``source_avail_ts_ns < target_decision_ts_ns`` across distinct
     ``(market_id, instrument_type)`` partitions) and rejecting ANY reverse-time edge
     (``source_avail_ts_ns > target_decision_ts_ns``).
   - Canonical ``(weight DESC, src_asset_uid ASC)`` neighbor ordering guaranteeing exact
     ``0.000e+00`` permutation equivariance even under identical tied edge weights.
2. ``CausalSupplyChainMessagePasser``:
   - Edge-conditioned multi-head PyTorch graph attention residual layer over the 3-layer causal
     snapshot, running node canonicalization (``asset_uid ASC``), overflow-safe FP64 RMSNorm,
     FP64 softcap, autograd-safe FP64 masked softmax, and FP64 message aggregation.
   - ``enabled=False => 0.000e+00`` bit-exact identity, isolated init RNG via
     ``torch.random.fork_rng``, and Single-Zero ``w_out = 0`` residual initialization.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from mars_titan.ops.blackwell_async_concurrency import (
    assert_strict_ieee_fp32_runtime_policy,
    attach_strict_ieee_fp32_backward_guard,
)
from mars_titan.v15.contracts.asset_uid import ASSET_UID_MASK_62
from mars_titan.v15.contracts.types import (
    EARLIEST_VALID_TS_NS,
    PADDING_ASSET_UID,
    SEAL_CUTOFF_TS_NS,
    DataMode,
    InstrumentType,
    MarketId,
    SealViolationError,
    assert_finite_fp64,
    assert_utc_ns_int64,
)
from mars_titan.v15.kernels.exact_numerics import (
    neumaier_sum_fp64,
    softcap_fp64_torch,
)
from mars_titan.v15.tier_b.narrative_surprise_fusion import (
    _SIGNED_INT_TORCH_DTYPES,
    _assert_ieee_float_tensor,
    _assert_int64_ts_tensor,
    _exact_fraction_to_fp64,
    _exact_sfrac_terms_div_sqrt_to_fp64,
    _exact_sqrt_sfrac_to_fp64,
    _fp64_safe_rmsnorm,
    _freeze_ndarray_immutable,
    _resolve_instrument_type_for_market,
    _resolve_market_id,
    _safe_masked_softmax_fp64_torch,
    _scaled_attention_logits_fp64_torch,
    _ScaledFrac,
    _sfrac_decay_pow2,
    _sfrac_from_float,
    _sfrac_from_fraction,
    _sfrac_mul,
    _sfrac_terms_to_fp64,
    resolve_data_mode,
)

__all__ = [
    "CANONICAL_MACRO_FACTORS",
    "EDGE_FEATURE_DIM",
    "NS_PER_DAY",
    "NS_PER_HOUR",
    "CausalDirectedEdge",
    "CausalGraphSnapshot",
    "CausalSupplyChainMessagePasser",
    "DynamicEconomicGraphConfig",
    "DynamicEconomicGraphV15",
    "FM8IsolationViolationError",
    "FundamentalEdgeRecord",
    "GraphNodeState",
    "MacroFactorExposureRecord",
    "MacroShockRecord",
    "MessagePasserDiagnostics",
    "ReverseTimeEdgeError",
    "RMTLayerDiagnostics",
    "StatisticalBarPanel",
    "SupplyChainMessagePasserConfig",
    "rmt_marchenko_pastur_denoise_corr_fp64",
    "rmt_rectangular_lead_lag_fp64",
    "skew_symmetric_lead_lag_fp64",
]

NS_PER_SECOND: int = 1_000_000_000
NS_PER_HOUR: int = 3_600 * NS_PER_SECOND
NS_PER_DAY: int = 86_400 * NS_PER_SECOND

CANONICAL_MACRO_FACTORS: tuple[str, ...] = (
    "RATES_10Y_2Y",
    "DXY",
    "HY_OAS",
    "CNY_USD",
    "COMMODITIES",
)

# Edge feature layout per directed causal neighbor slot:
# [w_total_mag, w_l1_signed, w_l2_signed, w_l3_signed, |w_l1|, |w_l2|, |w_l3|, is_cross_market]
EDGE_FEATURE_DIM: int = 8

_LEGAL_MARKET_INSTRUMENT_PAIRS: frozenset[tuple[int, int]] = frozenset(
    {
        (int(MarketId.US_EQ), int(InstrumentType.SINGLE_STOCK_US)),
        (int(MarketId.US_EQ), int(InstrumentType.CRSP_PORTFOLIO_1926)),
        (int(MarketId.US_EQ), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.US_EQ), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CN_A), int(InstrumentType.SINGLE_STOCK_CN)),
        (int(MarketId.CN_A), int(InstrumentType.INDEX_ETF_HEDGE)),
        (int(MarketId.CN_A), int(InstrumentType.INDEX_FUTURE_HEDGE)),
        (int(MarketId.CRYPTO_24X7), int(InstrumentType.CRYPTO_SPOT)),
        (int(MarketId.CRYPTO_24X7), int(InstrumentType.CRYPTO_PERP)),
    }
)


class ReverseTimeEdgeError(ValueError):
    """Raised when an edge violates causality (source_avail_ts_ns > target_decision_ts_ns)."""


class FM8IsolationViolationError(ValueError):
    """Raised when a same-clock cross-market/instrument edge violates FM-8 isolation."""


_FOREIGN_INSTRUMENT_ENUM_ALIASES: dict[str, InstrumentType] = {
    "SINGLE_STOCK_US": InstrumentType.SINGLE_STOCK_US,
    "STOCK_US": InstrumentType.SINGLE_STOCK_US,
    "SINGLE_STOCK_CN": InstrumentType.SINGLE_STOCK_CN,
    "CRSP_PORTFOLIO_1926": InstrumentType.CRSP_PORTFOLIO_1926,
    "CRYPTO_SPOT": InstrumentType.CRYPTO_SPOT,
    "SPOT": InstrumentType.CRYPTO_SPOT,
    "CRYPTO_PERP": InstrumentType.CRYPTO_PERP,
    "PERP": InstrumentType.CRYPTO_PERP,
    "UM_PERP": InstrumentType.CRYPTO_PERP,
    "INDEX_ETF_HEDGE": InstrumentType.INDEX_ETF_HEDGE,
    "ETF": InstrumentType.INDEX_ETF_HEDGE,
    "INDEX_FUTURE_HEDGE": InstrumentType.INDEX_FUTURE_HEDGE,
    "FUTURE": InstrumentType.INDEX_FUTURE_HEDGE,
}


def _decode_bytes_if_needed(value: Any) -> Any:
    """Decode fixed-width NumPy/Python byte strings cleanly before market/instrument resolution."""
    if isinstance(value, (bytes, bytearray, np.bytes_)):
        try:
            return bytes(value).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid non-UTF-8 byte string {value!r}") from exc
    return value


def _resolve_instrument_type(
    value: InstrumentType | Enum | int | str | bytes,
    *,
    market_id: MarketId | None = None,
) -> InstrumentType:
    """Resolve graph instrument type consistently across Enum, IntEnum, str, bytes, and int.

    When ``market_id`` is provided, delegates to the canonical market-aware resolver
    ``_resolve_instrument_type_for_market`` and raises ``FM8IsolationViolationError`` for any
    illegal ``(market_id, instrument_type)`` pairing across string, byte-string, canonical enum,
    and foreign ``IntEnum`` representations identically.
    """
    value = _decode_bytes_if_needed(value)
    if value is None:
        raise TypeError("instrument_type cannot be None on graph records")
    if isinstance(value, bool):
        raise TypeError("instrument_type cannot be bool")
    if market_id is not None:
        if not isinstance(value, (InstrumentType, Enum, int, str)):
            raise TypeError(
                "instrument_type must be InstrumentType, Enum, str, or int, "
                f"got {type(value).__name__}"
            )
        try:
            return _resolve_instrument_type_for_market(market_id, value)
        except ValueError as exc:
            if "Illegal FM-8 pairing" in str(exc):
                raise FM8IsolationViolationError(str(exc)) from exc
            raise
    if isinstance(value, InstrumentType):
        return value
    if isinstance(value, Enum):
        raw = str(value.name).strip().upper()
        if raw in _FOREIGN_INSTRUMENT_ENUM_ALIASES:
            return _FOREIGN_INSTRUMENT_ENUM_ALIASES[raw]
        raise ValueError(f"Invalid instrument_type enum {value!r}")
    if isinstance(value, int):
        try:
            return InstrumentType(int(value))
        except ValueError as exc:
            raise ValueError(f"Invalid instrument_type={value!r}") from exc
    if isinstance(value, str):
        raw = value.strip().upper()
        if raw in _FOREIGN_INSTRUMENT_ENUM_ALIASES:
            return _FOREIGN_INSTRUMENT_ENUM_ALIASES[raw]
        raise ValueError(f"Invalid instrument_type={value!r}")
    raise TypeError(
        f"instrument_type must be InstrumentType, Enum, str, or int, got {type(value).__name__}"
    )


def _safe_int_repr_deg(val: int) -> str:
    if val.bit_length() > 128:
        sign = "-" if val < 0 else "+"
        return f"<int sign={sign} bit_length={val.bit_length()}>"
    return str(val)


def _validate_active_uid(uid: Any, name: str = "asset_uid") -> int:
    if type(uid) is int:
        iv = uid
    elif (
        isinstance(uid, np.signedinteger)
        and not isinstance(uid, (np.timedelta64, np.datetime64, np.bool_))
        and uid.dtype.kind == "i"
    ):
        iv = int(uid)
    else:
        raise TypeError(f"{name} must be int, got {type(uid).__name__}")
    if iv == PADDING_ASSET_UID:
        raise ValueError(f"{name} cannot be PADDING_ASSET_UID (-1) on active graph node/edge")
    if not (0 <= iv <= ASSET_UID_MASK_62):
        raise ValueError(
            f"{name}={_safe_int_repr_deg(iv)} out of canonical 62-bit range "
            f"[0, {ASSET_UID_MASK_62}]"
        )
    return iv


def _validate_market_instrument_pair(mkt: MarketId, inst: InstrumentType) -> None:
    if (int(mkt), int(inst)) not in _LEGAL_MARKET_INSTRUMENT_PAIRS:
        raise FM8IsolationViolationError(
            f"Illegal FM-8 pairing: (market_id={mkt.name}, instrument_type={inst.name})"
        )


def _normalize_factor_name(factor_name: str) -> str:
    norm = str(factor_name).strip().upper().replace(" ", "_").replace("/", "_").replace("-", "_")
    if not norm:
        raise ValueError("factor_name must be non-empty")
    return norm


def _is_real_signed_int_np_dtype(dtype: np.dtype[Any]) -> bool:
    """Return True strictly for genuine fixed-width signed integer dtypes (int8/16/32/64).

    Rejects NumPy ``timedelta64`` (which inherits from ``SignedInteger`` with ``kind=='m'``),
    ``datetime64`` (``kind=='M'``), unsigned integers (``kind=='u'``), bool, float, and object.
    """
    return bool(dtype.kind == "i" and dtype.itemsize in (1, 2, 4, 8))


def _apply_exponential_decay_fp64(magnitude: float, age: float, half_life: float) -> float:
    """Compute exact ``magnitude * 2^(-age / half_life)`` via continuous-exponent ``_ScaledFrac``.

    Supports extreme magnitudes and ages (e.g. ``1e308 * 2^(-1200)``) without exponent-cap
    distortion or premature intermediate underflow.
    """
    mag = assert_finite_fp64(magnitude, "magnitude")
    age_f = assert_finite_fp64(age, "age")
    hl_f = assert_finite_fp64(half_life, "half_life")
    if hl_f <= 0.0:
        raise ValueError(f"half_life must be > 0.0, got {hl_f}")
    if age_f < 0.0:
        raise ValueError(f"age must be >= 0.0, got {age_f}")
    if mag == 0.0 or age_f == 0.0:
        return float(mag)
    h = Fraction(age_f) / Fraction(hl_f)
    q_int = h.numerator // h.denominator
    f_rem = h - q_int
    mag_sf = _sfrac_from_float(mag)
    shifted_sf = (mag_sf[0], mag_sf[1] - q_int)
    if f_rem != 0:
        shifted_sf = _sfrac_mul(shifted_sf, _sfrac_from_float(math.pow(2.0, -float(f_rem))))
    return _sfrac_terms_to_fp64((shifted_sf,), "_apply_exponential_decay_fp64")


# ---------------------------------------------------------------------------
# Strictly Validated 3-Layer PIT Data Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GraphNodeState:
    """Strictly typed node state with dual UTC clocks (observable time & decision time)."""

    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    avail_ts_ns: int
    decision_ts_ns: int
    signal_value: float = 0.0

    def __post_init__(self) -> None:
        uid = _validate_active_uid(self.asset_uid, "asset_uid")
        mkt = _resolve_market_id(self.market_id)
        inst = _resolve_instrument_type(self.instrument_type, market_id=mkt)
        _validate_market_instrument_pair(mkt, inst)
        avail = assert_utc_ns_int64(self.avail_ts_ns, "avail_ts_ns")
        dec = assert_utc_ns_int64(self.decision_ts_ns, "decision_ts_ns")
        sig = assert_finite_fp64(self.signal_value, "signal_value")
        object.__setattr__(self, "asset_uid", uid)
        object.__setattr__(self, "market_id", mkt)
        object.__setattr__(self, "instrument_type", inst)
        object.__setattr__(self, "avail_ts_ns", avail)
        object.__setattr__(self, "decision_ts_ns", dec)
        object.__setattr__(self, "signal_value", sig)

    @property
    def fm8_partition(self) -> tuple[int, int]:
        return (int(self.market_id), int(self.instrument_type))


@dataclass(frozen=True, slots=True)
class FundamentalEdgeRecord:
    """Layer 1 PIT supply-chain / co-mention edge from SEC 10-K/8-K or CNINFO filings."""

    src_asset_uid: int
    dst_asset_uid: int
    filing_avail_ts_ns: int
    base_weight: float
    relation_type: str = "supplier_to_customer"
    source_filing: str = "sec_10k"
    half_life_days: float = 180.0
    sign: float = 1.0
    period_end_ts_ns: int | None = None

    def __post_init__(self) -> None:
        src = _validate_active_uid(self.src_asset_uid, "src_asset_uid")
        dst = _validate_active_uid(self.dst_asset_uid, "dst_asset_uid")
        if src == dst:
            raise ValueError(f"Self-loop edge forbidden: src_asset_uid == dst_asset_uid == {src}")
        f_avail = assert_utc_ns_int64(self.filing_avail_ts_ns, "filing_avail_ts_ns")
        if self.period_end_ts_ns is not None:
            p_end = assert_utc_ns_int64(self.period_end_ts_ns, "period_end_ts_ns")
            if p_end > f_avail:
                raise ValueError(
                    f"PIT violation: period_end_ts_ns ({p_end}) > filing_avail_ts_ns ({f_avail})"
                )
        else:
            p_end = None
        w = assert_finite_fp64(self.base_weight, "base_weight")
        if w <= 0.0:
            raise ValueError(f"base_weight must be > 0.0, got {w}")
        hl = assert_finite_fp64(self.half_life_days, "half_life_days")
        if hl <= 0.0:
            raise ValueError(f"half_life_days must be > 0.0, got {hl}")
        sgn = assert_finite_fp64(self.sign, "sign")
        if sgn == 0.0 or abs(sgn) > 1.0:
            raise ValueError(f"sign must lie in [-1.0, 1.0] and be non-zero, got {sgn}")
        rel = str(self.relation_type).strip().lower()
        if not rel:
            raise ValueError("relation_type must be non-empty")
        src_f = str(self.source_filing).strip().lower()
        if not src_f:
            raise ValueError("source_filing must be non-empty")

        object.__setattr__(self, "src_asset_uid", src)
        object.__setattr__(self, "dst_asset_uid", dst)
        object.__setattr__(self, "filing_avail_ts_ns", f_avail)
        object.__setattr__(self, "period_end_ts_ns", p_end)
        object.__setattr__(self, "base_weight", w)
        object.__setattr__(self, "relation_type", rel)
        object.__setattr__(self, "source_filing", src_f)
        object.__setattr__(self, "half_life_days", hl)
        object.__setattr__(self, "sign", sgn)


@dataclass(frozen=True)
class StatisticalBarPanel:
    """Layer 2 strictly timestamped return panel for trailing RMT-denoised lead-lag."""

    bar_avail_ts_ns: np.ndarray  # int64 (T,) or (T, N)
    returns: np.ndarray  # float64 (T, N)
    asset_uids: np.ndarray  # int64 (N,)
    market_ids: np.ndarray  # int64 (N,)
    instrument_types: np.ndarray  # int64 (N,)
    valid_mask: np.ndarray | None = None  # bool (T, N)

    def __post_init__(self) -> None:
        rets = np.asarray(self.returns, dtype=np.float64)
        if rets.ndim != 2 or rets.shape[0] < 1 or rets.shape[1] < 1:
            raise ValueError(f"returns must be non-empty 2-D (T, N), got {rets.shape}")
        t_len, n_assets = rets.shape

        raw_ts = np.asarray(self.bar_avail_ts_ns)
        if not _is_real_signed_int_np_dtype(raw_ts.dtype):
            raise TypeError(
                "bar_avail_ts_ns must have real signed integer dtype (int8/16/32/64) to prevent "
                f"unsigned/timedelta wrap, got {raw_ts.dtype}"
            )
        ts_arr = raw_ts.astype(np.int64, copy=True)
        if ts_arr.ndim == 1:
            if ts_arr.shape != (t_len,):
                raise ValueError(f"1-D bar_avail_ts_ns shape {ts_arr.shape} != ({t_len},)")
            ts_2d = np.broadcast_to(ts_arr[:, None], (t_len, n_assets)).copy()
        elif ts_arr.ndim == 2:
            if ts_arr.shape != (t_len, n_assets):
                raise ValueError(
                    f"2-D bar_avail_ts_ns shape {ts_arr.shape} != ({t_len}, {n_assets})"
                )
            ts_2d = ts_arr
        else:
            raise ValueError(f"bar_avail_ts_ns must be 1-D or 2-D, got shape {ts_arr.shape}")

        if int(ts_2d.min()) < EARLIEST_VALID_TS_NS:
            raise ValueError(
                f"bar_avail_ts_ns contains timestamp {int(ts_2d.min())} < EARLIEST_VALID_TS_NS"
            )
        # Direct adjacent comparison avoids signed int64 subtraction overflow on wide spans!
        if t_len > 1 and bool(np.any(ts_2d[1:] < ts_2d[:-1])):
            raise ValueError(
                "StatisticalBarPanel bar_avail_ts_ns must be monotonically non-decreasing along T"
            )

        # Validate asset_uids strictly as real signed integers (rejects uint64/float/bool/timedelta)
        raw_u = np.asarray(self.asset_uids)
        if not _is_real_signed_int_np_dtype(raw_u.dtype):
            raise TypeError(
                f"asset_uids must have real signed integer dtype (int8/16/32/64), got {raw_u.dtype}"
            )
        uids = raw_u.astype(np.int64, copy=True)
        if uids.shape != (n_assets,):
            raise ValueError(f"asset_uids must have shape ({n_assets},), got {uids.shape}")

        # Resolve market_ids and instrument_types BEFORE NumPy integer coercion whenever the caller
        # passes Python sequences / object / string arrays containing Enum/IntEnum/str elements,
        # while keeping fast signed-integer NumPy arrays fully supported (rejecting uint/float/bool)
        def _extract_1d_elements(raw_val: Any, name: str) -> list[Any]:
            if isinstance(raw_val, np.ndarray):
                if raw_val.shape != (n_assets,):
                    raise ValueError(f"{name} must have shape ({n_assets},), got {raw_val.shape}")
                if _is_real_signed_int_np_dtype(raw_val.dtype):
                    return [int(v) for v in raw_val.tolist()]
                if raw_val.dtype.kind in ("O", "U", "S"):
                    return list(raw_val.tolist())
                raise TypeError(
                    f"{name} must have real signed integer dtype (int8/16/32/64), "
                    f"got {raw_val.dtype}"
                )
            if isinstance(raw_val, Tensor):
                if tuple(raw_val.shape) != (n_assets,):
                    raise ValueError(
                        f"{name} must have shape ({n_assets},), got {tuple(raw_val.shape)}"
                    )
                if raw_val.dtype not in _SIGNED_INT_TORCH_DTYPES:
                    raise TypeError(
                        f"{name} must have signed integer dtype (int8/16/32/64), "
                        f"got {raw_val.dtype}"
                    )
                return [int(v) for v in raw_val.detach().cpu().tolist()]
            if isinstance(raw_val, Sequence) and not isinstance(raw_val, (str, bytes)):
                elems = list(raw_val)
                if len(elems) != n_assets:
                    raise ValueError(f"{name} length {len(elems)} != ({n_assets},)")
                for elem in elems:
                    if isinstance(elem, (np.floating, float, bool, np.bool_, np.unsignedinteger)):
                        raise TypeError(
                            f"{name} element must be canonical enum, alias, or signed int, "
                            f"got {type(elem).__name__}"
                        )
                return elems
            raise TypeError(
                f"{name} must be a 1-D signed-int array or sequence, got {type(raw_val).__name__}"
            )

        raw_mkt_elems = _extract_1d_elements(self.market_ids, "market_ids")
        raw_inst_elems = _extract_1d_elements(self.instrument_types, "instrument_types")

        resolved_mkts: list[int] = []
        resolved_insts: list[int] = []
        if len(set(uids.tolist())) != n_assets:
            raise ValueError("Duplicate asset_uid in StatisticalBarPanel")
        for u_val, m_raw, i_raw in zip(uids.tolist(), raw_mkt_elems, raw_inst_elems, strict=True):
            _validate_active_uid(int(u_val))
            m_elem = _decode_bytes_if_needed(
                int(m_raw) if isinstance(m_raw, np.signedinteger) else m_raw
            )
            i_elem = _decode_bytes_if_needed(
                int(i_raw) if isinstance(i_raw, np.signedinteger) else i_raw
            )
            mkt_obj = _resolve_market_id(m_elem)
            inst_obj = _resolve_instrument_type(i_elem, market_id=mkt_obj)
            _validate_market_instrument_pair(mkt_obj, inst_obj)
            resolved_mkts.append(int(mkt_obj))
            resolved_insts.append(int(inst_obj))

        mkts = np.asarray(resolved_mkts, dtype=np.int64)
        insts = np.asarray(resolved_insts, dtype=np.int64)

        if self.valid_mask is None:
            vm = np.isfinite(rets)
        else:
            vm = np.asarray(self.valid_mask, dtype=bool).copy()
            if vm.shape != (t_len, n_assets):
                raise ValueError(f"valid_mask shape {vm.shape} != ({t_len}, {n_assets})")
            if bool(vm.any()) and not bool(np.isfinite(rets[vm]).all()):
                raise ValueError("returns contains non-finite values where valid_mask is True")

        object.__setattr__(self, "bar_avail_ts_ns", _freeze_ndarray_immutable(ts_2d))
        object.__setattr__(self, "returns", _freeze_ndarray_immutable(rets))
        object.__setattr__(self, "asset_uids", _freeze_ndarray_immutable(uids))
        object.__setattr__(self, "market_ids", _freeze_ndarray_immutable(mkts))
        object.__setattr__(self, "instrument_types", _freeze_ndarray_immutable(insts))
        object.__setattr__(self, "valid_mask", _freeze_ndarray_immutable(vm))


@dataclass(frozen=True, slots=True)
class MacroFactorExposureRecord:
    """Layer 3 PIT causal macro-factor loading for one asset."""

    asset_uid: int
    market_id: MarketId
    instrument_type: InstrumentType
    factor_name: str
    exposure_beta: float
    avail_ts_ns: int

    def __post_init__(self) -> None:
        uid = _validate_active_uid(self.asset_uid, "asset_uid")
        mkt = _resolve_market_id(self.market_id)
        inst = _resolve_instrument_type(self.instrument_type, market_id=mkt)
        _validate_market_instrument_pair(mkt, inst)
        fname = _normalize_factor_name(self.factor_name)
        beta = assert_finite_fp64(self.exposure_beta, "exposure_beta")
        avail = assert_utc_ns_int64(self.avail_ts_ns, "avail_ts_ns")
        object.__setattr__(self, "asset_uid", uid)
        object.__setattr__(self, "market_id", mkt)
        object.__setattr__(self, "instrument_type", inst)
        object.__setattr__(self, "factor_name", fname)
        object.__setattr__(self, "exposure_beta", beta)
        object.__setattr__(self, "avail_ts_ns", avail)


@dataclass(frozen=True, slots=True)
class MacroShockRecord:
    """Layer 3 PIT macro shock print (rates, DXY, HY OAS, CNY/USD, commodities)."""

    factor_name: str
    shock_zscore: float
    avail_ts_ns: int
    half_life_hours: float = 48.0

    def __post_init__(self) -> None:
        fname = _normalize_factor_name(self.factor_name)
        z = assert_finite_fp64(self.shock_zscore, "shock_zscore")
        avail = assert_utc_ns_int64(self.avail_ts_ns, "avail_ts_ns")
        hl = assert_finite_fp64(self.half_life_hours, "half_life_hours")
        if hl <= 0.0:
            raise ValueError(f"half_life_hours must be > 0.0, got {hl}")
        object.__setattr__(self, "factor_name", fname)
        object.__setattr__(self, "shock_zscore", z)
        object.__setattr__(self, "avail_ts_ns", avail)
        object.__setattr__(self, "half_life_hours", hl)


# ---------------------------------------------------------------------------
# Layer 2 FP64 RMT Marchenko-Pastur Denoising Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RMTLayerDiagnostics:
    """Numerical RMT spectral diagnostics for one denoised correlation block."""

    n_assets_active: int
    n_obs_effective: int
    wishart_df: int
    q_ratio: float
    lambda_plus: float
    n_signal_eigenvalues: int
    max_eigenvalue: float


def _standardize_columns_scale_first_fp64(
    mat: np.ndarray,
    *,
    min_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Power-of-2 prescaled, anchor-differenced FP64 column standardization.

    1. Rejects exact constant columns (``v_min == v_max``) BEFORE taking any mean.
    2. Prescales each column by exact power-of-2 ``2^(-exp_v)`` (zero mantissa rounding), subtracts
       column anchor ``col_s[0]`` FIRST, rescales the differences by exact ``2^(-exp_d)``, and
       ONLY THEN centers the differences — preserving exact correlation and exact sample std even
       for high-offset low-variance series like alternating ``2^53 - 1, 2^53`` AND ``+-1e308``!
    3. Tests ``sample_std > min_std`` in exact ``(exponent, mantissa)`` representation via
       ``math.frexp`` (zero overflow/underflow across the entire IEEE FP64 exponent range).
    """
    t_len, n_cols = mat.shape
    z = np.zeros((t_len, n_cols), dtype=np.float64)
    active = np.zeros((n_cols,), dtype=bool)
    if t_len < 2 or n_cols == 0:
        return z, active
    df = float(t_len - 1)
    t_f = float(t_len)
    m_th, e_th = math.frexp(min_std) if min_std > 0.0 else (0.0, 0)
    min_std_sq_scaled = (
        t_len * (t_len - 1) * (Fraction(min_std) ** 2) if min_std > 0.0 else Fraction(0)
    )
    for j in range(n_cols):
        col = mat[:, j]
        v_min = float(np.min(col))
        v_max = float(np.max(col))
        if v_min == v_max:
            continue
        v_abs_max = max(abs(v_min), abs(v_max))
        if v_abs_max == 0.0:
            continue
        # Step 1: exact power-of-2 prescale (entries in [-1, 1], zero bit loss) + anchor difference
        _, exp_v = math.frexp(v_abs_max)
        col_s = np.ldexp(col, -exp_v)
        diff = col_s - col_s[0]
        d_abs_max = float(np.max(np.abs(diff)))
        if d_abs_max == 0.0:
            continue
        # Step 2: exact power-of-2 rescale of differences BEFORE centering (eliminates 2^53 bias!)
        _, exp_d = math.frexp(d_abs_max)
        d_u = np.ldexp(diff, -exp_d)
        mu_d = float(neumaier_sum_fp64(d_u)) / t_f
        c = d_u - mu_d
        c_max = float(np.max(np.abs(c)))
        if c_max == 0.0:
            continue
        _, exp_c = math.frexp(c_max)
        w = np.ldexp(c, -exp_c)
        sd_w = math.sqrt(max(float(neumaier_sum_fp64(w * w)) / df, 0.0))
        if sd_w == 0.0 or not math.isfinite(sd_w):
            continue
        # Exact sample std == m_sd * 2^(e_sd + exp_v + exp_d + exp_c).
        # Whenever close to min_std cutoff (within 1 binade), resolve strictly in exact Fraction
        # arithmetic (n*sum(d^2) - (sum(d))^2 > n*(n-1)*min_std^2) for 100% row-order invariance!
        if min_std > 0.0:
            m_sd, e_sd = math.frexp(sd_w)
            sd_exp_tot = e_sd + exp_v + exp_d + exp_c
            if abs(sd_exp_tot - e_th) <= 1:
                c0 = Fraction(float(col[0]))
                diffs_f = [Fraction(float(v)) - c0 for v in col.tolist()]
                s1_f = sum(diffs_f)
                s2_f = sum(d * d for d in diffs_f)
                n_tss = t_len * s2_f - s1_f * s1_f
                if not (n_tss > min_std_sq_scaled):
                    continue
            elif not ((sd_exp_tot, m_sd) > (e_th, m_th)):
                continue
        z_col = w / sd_w
        if not bool(np.isfinite(z_col).all()):
            raise ArithmeticError(
                f"Scale-first standardization produced non-finite values on column {j}"
            )
        z[:, j] = z_col
        active[j] = True
    return z, active


def rmt_marchenko_pastur_denoise_corr_fp64(
    returns_2d: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    min_obs: int = 3,
    min_std: float = 1e-12,
    strip_market_mode: bool = False,
) -> tuple[np.ndarray, RMTLayerDiagnostics]:
    """Exact FP64 Wishart Marchenko-Pastur correlation denoiser (trace-preserving clipping).

    Uses exact Wishart effective degrees of freedom ``df_eff = T_eff - 1`` and
    ``q = N_active / df_eff`` -> ``lambda_+ = (1 + sqrt(q))^2`` on mean-centered returns.
    Optionally strips the dominant common market eigenmode (``strip_market_mode=True``)
    so market beta does not flood sector/supply-chain edges.
    All reductions use scale-first cancellation-free Neumaier FP64 summation.
    """
    min_std_f = assert_finite_fp64(min_std, "min_std")
    if min_std_f < 0.0:
        raise ValueError(f"min_std must be >= 0.0, got {min_std_f}")
    arr = np.asarray(returns_2d, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D array (T, N), got {arr.shape}")
    t_len, n_assets = arr.shape
    vm = (
        np.isfinite(arr)
        if valid_mask is None
        else (np.asarray(valid_mask, dtype=bool) & np.isfinite(arr))
    )
    if vm.shape != arr.shape:
        raise ValueError(f"valid_mask shape {vm.shape} != returns shape {arr.shape}")

    min_req = max(3, min_obs)
    eye = np.eye(n_assets, dtype=np.float64)
    if n_assets == 0:
        return eye, RMTLayerDiagnostics(
            n_assets_active=0,
            n_obs_effective=0,
            wishart_df=0,
            q_ratio=0.0,
            lambda_plus=0.0,
            n_signal_eigenvalues=0,
            max_eigenvalue=0.0,
        )

    col_counts = vm.sum(axis=0)
    if t_len < min_req:
        # Compute effective observation counts strictly from validity mask vm (all-NaN -> 0!)
        nonempty_cols = np.flatnonzero(col_counts > 0)
        t_valid = int(np.all(vm[:, nonempty_cols], axis=1).sum()) if nonempty_cols.size > 0 else 0
        return eye, RMTLayerDiagnostics(
            n_assets_active=0,
            n_obs_effective=t_valid,
            wishart_df=max(0, t_valid - 1),
            q_ratio=0.0,
            lambda_plus=0.0,
            n_signal_eigenvalues=0,
            max_eigenvalue=1.0,
        )

    # Identify usable candidate columns and compute effective counts BEFORE any n_act < 2 fallback
    # so 1 varying column (alone or alongside missing/constant columns) reports exact q = 1 / df!
    cand_cols = np.flatnonzero(col_counts >= min_req)
    if cand_cols.size == 0:
        return eye, RMTLayerDiagnostics(
            n_assets_active=0,
            n_obs_effective=0,
            wishart_df=0,
            q_ratio=0.0,
            lambda_plus=0.0,
            n_signal_eigenvalues=0,
            max_eigenvalue=1.0,
        )

    complete_rows = np.all(vm[:, cand_cols], axis=1)
    t_eff = int(complete_rows.sum())
    if t_eff < min_req:
        return eye, RMTLayerDiagnostics(
            n_assets_active=0,
            n_obs_effective=t_eff,
            wishart_df=max(0, t_eff - 1),
            q_ratio=0.0,
            lambda_plus=0.0,
            n_signal_eigenvalues=0,
            max_eigenvalue=1.0,
        )

    x_sub = arr[complete_rows][:, cand_cols]
    df_eff = t_eff - 1
    z_cand, non_const = _standardize_columns_scale_first_fp64(x_sub, min_std=min_std_f)
    active_cols = cand_cols[non_const]
    n_act = int(active_cols.size)
    if n_act < 2:
        q_ratio = float(n_act) / float(df_eff) if df_eff > 0 else 0.0
        lambda_plus = (1.0 + math.sqrt(q_ratio)) ** 2 if (n_act > 0 and df_eff > 0) else 0.0
        return np.eye(n_assets, dtype=np.float64), RMTLayerDiagnostics(
            n_assets_active=n_act,
            n_obs_effective=t_eff,
            wishart_df=df_eff,
            q_ratio=q_ratio,
            lambda_plus=lambda_plus,
            n_signal_eigenvalues=0,
            max_eigenvalue=1.0 if n_act > 0 else 0.0,
        )

    z = z_cand[:, non_const]
    corr = (z.T @ z) / float(df_eff)
    if not bool(np.isfinite(corr).all()):
        raise ArithmeticError("RMT sample correlation matrix contains non-finite entries")
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    corr = np.clip(corr, -1.0, 1.0)

    q_ratio = float(n_act) / float(df_eff)
    lambda_plus = (1.0 + math.sqrt(q_ratio)) ** 2

    evals, evecs = np.linalg.eigh(corr)
    evals = np.maximum(evals, 0.0)
    sig_mask = evals > lambda_plus
    n_sig = int(sig_mask.sum())
    max_ev = float(evals[-1]) if evals.size > 0 else 0.0

    if n_sig == 0 or (strip_market_mode and n_sig == 1):
        # Pure noise spectrum, OR single common market mode stripped leaving zero peer signal:
        # exact identity residual correlation (0.0 off-diagonal)!
        c_clean = np.eye(n_act, dtype=np.float64)
    else:
        noise_mask = ~sig_mask
        evals_clean = evals.copy()
        n_noise = int(noise_mask.sum())
        if n_noise > 0:
            bulk_mean = float(neumaier_sum_fp64(evals[noise_mask])) / float(n_noise)
            evals_clean[noise_mask] = bulk_mean
        if strip_market_mode and n_sig >= 2:
            # Strip dominant common market mode (largest eigenvalue) to expose peer structure
            repl = (
                float(neumaier_sum_fp64(evals[noise_mask])) / float(n_noise) if n_noise > 0 else 1.0
            )
            evals_clean[-1] = repl
        c_raw = (evecs * evals_clean[None, :]) @ evecs.T
        c_raw = 0.5 * (c_raw + c_raw.T)
        diag = np.maximum(np.diag(c_raw), 1e-15)
        inv_sd = 1.0 / np.sqrt(diag)
        c_clean = c_raw * np.outer(inv_sd, inv_sd)
        c_clean = np.clip(0.5 * (c_clean + c_clean.T), -1.0, 1.0)
        np.fill_diagonal(c_clean, 1.0)

    out = np.eye(n_assets, dtype=np.float64)
    out[np.ix_(active_cols, active_cols)] = c_clean
    return out, RMTLayerDiagnostics(
        n_assets_active=n_act,
        n_obs_effective=t_eff,
        wishart_df=df_eff,
        q_ratio=q_ratio,
        lambda_plus=lambda_plus,
        n_signal_eigenvalues=n_sig,
        max_eigenvalue=max_ev,
    )


def rmt_rectangular_lead_lag_fp64(
    src_returns: np.ndarray,
    dst_returns: np.ndarray,
    *,
    min_obs: int = 4,
    min_std: float = 1e-12,
) -> np.ndarray:
    """FP64 rectangular RMT singular-value denoised lagged cross-correlation ``M[src, dst]``.

    ``src_returns`` (``[T_lag, N_src]``) MUST already strictly precede ``dst_returns``
    (``[T_lag, N_dst]``) in UTC availability time. Singular values ``<= s_+ = sqrt(q1) +
    sqrt(q2) + sqrt(q1 * q2)`` (with ``df = T_lag - 1``) are thresholded to zero.
    """
    min_std_f = assert_finite_fp64(min_std, "min_std")
    if min_std_f < 0.0:
        raise ValueError(f"min_std must be >= 0.0, got {min_std_f}")
    x = np.asarray(src_returns, dtype=np.float64)
    y = np.asarray(dst_returns, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Expected matched 2-D arrays (T, N1) and (T, N2), got {x.shape}, {y.shape}"
        )
    if not (bool(np.isfinite(x).all()) and bool(np.isfinite(y).all())):
        raise ValueError(
            "rmt_rectangular_lead_lag_fp64 inputs contain non-finite (NaN/Inf) entries"
        )
    t_lag, n1 = x.shape
    n2 = y.shape[1]
    out = np.zeros((n1, n2), dtype=np.float64)
    if t_lag < max(4, min_obs) or n1 < 1 or n2 < 1:
        return out

    df = t_lag - 1
    zx_all, act1_mask = _standardize_columns_scale_first_fp64(x, min_std=min_std_f)
    zy_all, act2_mask = _standardize_columns_scale_first_fp64(y, min_std=min_std_f)
    act1 = np.flatnonzero(act1_mask)
    act2 = np.flatnonzero(act2_mask)
    if act1.size == 0 or act2.size == 0:
        return out

    m_raw = (zx_all[:, act1].T @ zy_all[:, act2]) / float(df)
    if not bool(np.isfinite(m_raw).all()):
        raise ArithmeticError(
            "Rectangular lead-lag sample cross-correlation contains non-finite entries"
        )

    q1 = float(act1.size) / float(df)
    q2 = float(act2.size) / float(df)
    s_plus = math.sqrt(q1) + math.sqrt(q2) + math.sqrt(q1 * q2)

    u, s, vt = np.linalg.svd(m_raw, full_matrices=False)
    s_clean = np.where(s > s_plus, s, 0.0)
    if float(np.max(s_clean)) == 0.0:
        return out
    m_clean = (u * s_clean[None, :]) @ vt
    m_clean = np.clip(m_clean, -1.0, 1.0)
    out[np.ix_(act1, act2)] = m_clean
    return out


def skew_symmetric_lead_lag_fp64(
    src_returns: np.ndarray,
    dst_returns: np.ndarray,
    *,
    min_obs: int = 4,
    min_std: float = 1e-12,
) -> np.ndarray:
    """Directed skew-symmetric lead-lag ``A_ij = 0.5 * (L_ij - L_ji)`` (Cucuringu et al.).

    Isolates asymmetric leader -> laggard propagation (``A^T = -A``) on rectangular-RMT
    denoised lagged cross-correlations for matched-dimension square panels ``(T_lag, N)``.
    """
    l_mat = rmt_rectangular_lead_lag_fp64(
        src_returns, dst_returns, min_obs=min_obs, min_std=min_std
    )
    if l_mat.shape[0] != l_mat.shape[1]:
        raise ValueError(f"skew_symmetric_lead_lag_fp64 requires square N x N, got {l_mat.shape}")
    asym = 0.5 * (l_mat - l_mat.T)
    np.fill_diagonal(asym, 0.0)
    return asym


# ---------------------------------------------------------------------------
# 3-Layer Dynamic Causal Economic & Supply-Chain Graph Engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CausalDirectedEdge:
    """Resolved strictly causal directed edge ``src -> dst`` across all 3 graph layers.

    ``weight`` is the canonical non-negative ranking magnitude under
    ``DynamicEconomicGraphConfig.edge_ranking_mode``:
      - ``"gross_layer_strength"`` (default): ``|w_l1| + |w_l2| + |w_l3|`` (preserves multi-layer
        edges with offsetting signed layers so edge-conditioned neural layers see all 3 layers).
      - ``"abs_net_signed"``: ``|w_l1 + w_l2 + w_l3|`` (pure net scalar transmission magnitude).
    ``gross_weight`` always records ``|w_l1| + |w_l2| + |w_l3|``.
    """

    src_asset_uid: int
    dst_asset_uid: int
    weight: float  # non-negative ranking magnitude for canonical (weight DESC, src_asset_uid ASC)
    signed_weight: float
    w_l1_signed: float
    w_l2_signed: float
    w_l3_signed: float
    is_cross_market: bool
    source_avail_ts_ns: int
    target_decision_ts_ns: int
    gross_weight: float = 0.0

    def edge_feature_tuple(self) -> tuple[float, ...]:
        return (
            float(self.weight),
            float(self.w_l1_signed),
            float(self.w_l2_signed),
            float(self.w_l3_signed),
            abs(float(self.w_l1_signed)),
            abs(float(self.w_l2_signed)),
            abs(float(self.w_l3_signed)),
            1.0 if self.is_cross_market else 0.0,
        )


@dataclass(frozen=True)
class CausalGraphSnapshot:
    """Immutable 3-layer graph snapshot in canonical ``asset_uid ASC`` & ``(-w, src_uid)`` order."""

    canonical_node_uids: tuple[int, ...]
    neighbors_by_dst: Mapping[int, tuple[CausalDirectedEdge, ...]]
    nbr_indices: np.ndarray  # int64 (N, K), -1 for invalid slots
    nbr_weights: np.ndarray  # float64 (N, K), non-negative
    nbr_signed_weights: np.ndarray  # float64 (N, K)
    nbr_edge_features: np.ndarray  # float64 (N, K, 8)
    nbr_valid: np.ndarray  # bool (N, K)
    n_active_edges: int
    n_rejected_reverse_time: int
    n_rejected_fm8_same_clock: int
    n_rejected_future_filing: int
    n_cross_market_edges: int
    rmt_diagnostics: Mapping[tuple[int, int, int], RMTLayerDiagnostics] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.neighbors_by_dst, MappingProxyType):
            object.__setattr__(
                self, "neighbors_by_dst", MappingProxyType(dict(self.neighbors_by_dst))
            )
        if not isinstance(self.rmt_diagnostics, MappingProxyType):
            object.__setattr__(
                self, "rmt_diagnostics", MappingProxyType(dict(self.rmt_diagnostics))
            )
        for field_name in (
            "nbr_indices",
            "nbr_weights",
            "nbr_signed_weights",
            "nbr_edge_features",
            "nbr_valid",
        ):
            object.__setattr__(
                self, field_name, _freeze_ndarray_immutable(getattr(self, field_name))
            )


@dataclass(frozen=True, slots=True)
class DynamicEconomicGraphConfig:
    """Configuration for ``DynamicEconomicGraphV15``."""

    data_mode: DataMode = DataMode.MODE_A_PRE2024
    layer1_weight: float = 1.0
    layer2_weight: float = 0.75
    layer3_weight: float = 0.65
    layer2_contemp_weight: float = 0.60
    layer2_lag_weight: float = 0.40
    layer2_lookback_bars: int = 120
    layer2_min_abs_corr: float = 0.10
    layer2_lags: tuple[int, ...] = (1,)
    layer2_strip_market_mode: bool = False
    layer2_use_skew_symmetric_lead_lag: bool = True
    max_neighbors: int = 32
    edge_eps: float = 1e-12
    allow_cross_market_strict_utc: bool = True
    macro_base_coupling: float = 1.0
    edge_ranking_mode: str = "gross_layer_strength"

    def __post_init__(self) -> None:
        for _bname in (
            "layer2_strip_market_mode",
            "layer2_use_skew_symmetric_lead_lag",
            "allow_cross_market_strict_utc",
        ):
            _bval = getattr(self, _bname)
            if type(_bval) is not bool:
                raise TypeError(
                    f"DynamicEconomicGraphConfig.{_bname} must be strict bool, "
                    f"got {type(_bval).__name__}"
                )
        mode = resolve_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        rank_mode = str(self.edge_ranking_mode).strip().lower()
        if rank_mode not in ("gross_layer_strength", "abs_net_signed"):
            raise ValueError(
                "edge_ranking_mode must be 'gross_layer_strength' or 'abs_net_signed', "
                f"got {self.edge_ranking_mode!r}"
            )
        object.__setattr__(self, "edge_ranking_mode", rank_mode)
        for name in (
            "layer1_weight",
            "layer2_weight",
            "layer3_weight",
            "layer2_contemp_weight",
            "layer2_lag_weight",
            "layer2_min_abs_corr",
            "edge_eps",
            "macro_base_coupling",
        ):
            val = assert_finite_fp64(getattr(self, name), name)
            if val < 0.0:
                raise ValueError(f"{name} must be >= 0.0, got {val}")
        for name in ("layer2_lookback_bars", "max_neighbors"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be int >= 1, got {val!r}")
        for lag in self.layer2_lags:
            if isinstance(lag, bool) or not isinstance(lag, int) or lag < 1:
                raise ValueError(
                    f"layer2_lags must contain strictly positive integers, got {self.layer2_lags!r}"
                )
        lags = tuple(sorted(set(self.layer2_lags)))
        object.__setattr__(self, "layer2_lags", lags)


class DynamicEconomicGraphV15:
    """Strictly causal 3-layer economic & supply-chain graph engine (FP64).

    Layer 1: PIT SEC ``10-K``/``8-K`` & ``CNINFO`` filings with exponential staleness decay.
    Layer 2: Strictly trailing RMT Marchenko-Pastur denoised correlation + lagged lead-lag.
    Layer 3: Macro-factor bipartite transmission (rates, DXY, HY OAS, CNY/USD, commodities).
    """

    def __init__(self, config: DynamicEconomicGraphConfig | None = None) -> None:
        self.config = config if config is not None else DynamicEconomicGraphConfig()
        self._fundamental_edges: list[FundamentalEdgeRecord] = []
        self._stat_panel: StatisticalBarPanel | None = None
        self._macro_exposures: list[MacroFactorExposureRecord] = []
        self._macro_shocks: list[MacroShockRecord] = []

    def _check_mode_a_ts(self, ts_ns: int, name: str, *, data_mode: DataMode) -> None:
        assert_utc_ns_int64(ts_ns, name, data_mode=data_mode)

    def add_fundamental_edge(
        self,
        edge: FundamentalEdgeRecord,
        *,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        """Register a Layer 1 PIT supply-chain / co-mention filing edge."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        self._check_mode_a_ts(edge.filing_avail_ts_ns, "filing_avail_ts_ns", data_mode=mode)
        if edge.period_end_ts_ns is not None:
            self._check_mode_a_ts(edge.period_end_ts_ns, "period_end_ts_ns", data_mode=mode)
        self._fundamental_edges.append(edge)

    def add_fundamental_edges(
        self,
        edges: Sequence[FundamentalEdgeRecord],
        *,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        for edge in edges:
            self.add_fundamental_edge(edge, data_mode=data_mode)

    def _validate_uid_partition_consistency(
        self,
        nodes: Sequence[GraphNodeState] | None = None,
        *,
        candidate_panel: StatisticalBarPanel | None = None,
        candidate_exposure: MacroFactorExposureRecord | None = None,
    ) -> None:
        """Enforce a 1-to-1 ``asset_uid -> (market_id, instrument_type)`` FM-8 bijection."""
        uid_partition: dict[int, tuple[int, int, str]] = {}

        def _check(uid: int, mkt_i: int, inst_i: int, source: str) -> None:
            prev = uid_partition.get(uid)
            if prev is None:
                uid_partition[uid] = (mkt_i, inst_i, source)
                return
            if (prev[0], prev[1]) != (mkt_i, inst_i):
                raise FM8IsolationViolationError(
                    f"FM-8 partition conflict for asset_uid={uid}: {prev[2]} has "
                    f"(market={prev[0]}, inst={prev[1]}) vs {source} has "
                    f"(market={mkt_i}, inst={inst_i})"
                )

        panel = candidate_panel if candidate_panel is not None else self._stat_panel
        if panel is not None:
            for c_idx in range(panel.asset_uids.shape[0]):
                _check(
                    int(panel.asset_uids[c_idx]),
                    int(panel.market_ids[c_idx]),
                    int(panel.instrument_types[c_idx]),
                    "StatisticalBarPanel",
                )
        for exp in self._macro_exposures:
            _check(
                exp.asset_uid,
                int(exp.market_id),
                int(exp.instrument_type),
                "MacroFactorExposureRecord",
            )
        if candidate_exposure is not None:
            _check(
                candidate_exposure.asset_uid,
                int(candidate_exposure.market_id),
                int(candidate_exposure.instrument_type),
                "MacroFactorExposureRecord",
            )
        if nodes is not None:
            for nd in nodes:
                _check(
                    nd.asset_uid,
                    int(nd.market_id),
                    int(nd.instrument_type),
                    "GraphNodeState",
                )

    def set_statistical_panel(
        self,
        panel: StatisticalBarPanel,
        *,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        """Attach Layer 2 strictly time-stamped bar panel (validated against Mode A seal)."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        if mode == DataMode.MODE_A_PRE2024 and panel.bar_avail_ts_ns.size > 0:
            max_ts = int(panel.bar_avail_ts_ns.max())
            if max_ts >= SEAL_CUTOFF_TS_NS:
                raise SealViolationError(
                    f"MODE_A_PRE2024 SEAL VIOLATION in StatisticalBarPanel: "
                    f"bar_avail_ts_ns={max_ts} >= {SEAL_CUTOFF_TS_NS}"
                )
        self._validate_uid_partition_consistency(candidate_panel=panel)
        self._stat_panel = panel

    def add_macro_exposure(
        self,
        record: MacroFactorExposureRecord,
        *,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        """Register a Layer 3 PIT asset-to-macro-factor exposure record."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        self._check_mode_a_ts(record.avail_ts_ns, "macro_exposure.avail_ts_ns", data_mode=mode)
        self._validate_uid_partition_consistency(candidate_exposure=record)
        self._macro_exposures.append(record)

    def add_macro_shock(
        self,
        shock: MacroShockRecord,
        *,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        """Register a Layer 3 PIT macro shock record."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        self._check_mode_a_ts(shock.avail_ts_ns, "macro_shock.avail_ts_ns", data_mode=mode)
        self._macro_shocks.append(shock)

    def assert_causal_edge_allowed(
        self,
        *,
        src_node: GraphNodeState,
        dst_node: GraphNodeState,
        edge_avail_ts_ns: int | None = None,
        data_mode: DataMode | Enum | str | None = None,
    ) -> None:
        """Fail-closed verifier rejecting reverse-time, future-filing, and FM-8 same-clock edges."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        self._check_mode_a_ts(src_node.avail_ts_ns, "src_node.avail_ts_ns", data_mode=mode)
        self._check_mode_a_ts(dst_node.decision_ts_ns, "dst_node.decision_ts_ns", data_mode=mode)
        if src_node.asset_uid == dst_node.asset_uid:
            raise ValueError("Self-loop edge is forbidden")
        if edge_avail_ts_ns is not None:
            e_ts = assert_utc_ns_int64(edge_avail_ts_ns, "edge_avail_ts_ns", data_mode=mode)
            if e_ts > dst_node.decision_ts_ns:
                raise ReverseTimeEdgeError(
                    f"Future edge availability: edge_avail_ts_ns ({e_ts}) > "
                    f"target_decision_ts_ns ({dst_node.decision_ts_ns})"
                )
        if src_node.avail_ts_ns > dst_node.decision_ts_ns:
            raise ReverseTimeEdgeError(
                f"Reverse-time edge rejected: source_avail_ts_ns ({src_node.avail_ts_ns}) > "
                f"target_decision_ts_ns ({dst_node.decision_ts_ns})"
            )
        cross_fm8 = src_node.fm8_partition != dst_node.fm8_partition
        if cross_fm8:
            if not self.config.allow_cross_market_strict_utc:
                raise FM8IsolationViolationError(
                    f"Cross-FM-8 disabled: {src_node.fm8_partition} -> {dst_node.fm8_partition}"
                )
            if src_node.avail_ts_ns >= dst_node.decision_ts_ns:
                raise FM8IsolationViolationError(
                    "FM-8 same-clock cross-market edge rejected: cross-partition propagation "
                    f"requires strict UTC precedence source_avail ({src_node.avail_ts_ns}) < "
                    f"target_decision ({dst_node.decision_ts_ns})"
                )

    def _compute_layer1_for_target(
        self,
        dst_uid: int,
        target_decision_ts_ns: int,
        allowed_src_uids: set[int],
        *,
        layer1_weight: float = 1.0,
    ) -> tuple[dict[int, float], int]:
        """Compute active Layer 1 signed weights into ``dst_uid`` with exact rational scaling."""
        # Supersede by (src_uid, relation_type, source_filing): latest active PIT filing wins!
        latest_by_key: dict[tuple[int, str, str], FundamentalEdgeRecord] = {}
        n_future_filings = 0
        for rec in self._fundamental_edges:
            if rec.dst_asset_uid != dst_uid or rec.src_asset_uid not in allowed_src_uids:
                continue
            if rec.filing_avail_ts_ns > target_decision_ts_ns:
                n_future_filings += 1
                continue
            key = (rec.src_asset_uid, rec.relation_type, rec.source_filing)
            prev = latest_by_key.get(key)
            if prev is None or (
                rec.filing_avail_ts_ns,
                rec.base_weight,
                rec.sign,
                rec.half_life_days,
            ) > (
                prev.filing_avail_ts_ns,
                prev.base_weight,
                prev.sign,
                prev.half_life_days,
            ):
                latest_by_key[key] = rec

        if layer1_weight == 0.0:
            return {}, n_future_filings

        # Carry continuous-exponent _ScaledFrac decay through layer1_weight multiplication and
        # exact banded summation BEFORE final IEEE binary64 rounding!
        w1_sf = _sfrac_from_float(layer1_weight)
        by_src: dict[int, list[_ScaledFrac]] = {}
        for key in sorted(latest_by_key):
            rec = latest_by_key[key]
            hl_ns_f = Fraction(rec.half_life_days) * NS_PER_DAY
            dec_sf = _sfrac_decay_pow2(
                rec.base_weight, target_decision_ts_ns - rec.filing_avail_ts_ns, hl_ns_f
            )
            term_sf = _sfrac_mul(_sfrac_mul(w1_sf, _sfrac_from_float(rec.sign)), dec_sf)
            by_src.setdefault(rec.src_asset_uid, []).append(term_sf)

        out: dict[int, float] = {}
        for src_uid in sorted(by_src):
            out[src_uid] = _sfrac_terms_to_fp64(
                by_src[src_uid], f"Layer 1 edge ({src_uid} -> {dst_uid})"
            )
        return out, n_future_filings

    def _compute_layer2_partition_cache(
        self,
        nodes_canon: Sequence[GraphNodeState],
        *,
        layer2_weight: float = 1.0,
    ) -> tuple[
        dict[tuple[int, int, int], dict[tuple[int, int], Fraction]],
        dict[tuple[int, int, int], RMTLayerDiagnostics],
    ]:
        """Build strictly causal RMT-denoised Layer 2 adjacency cached per (FM-8, decision_ts)."""
        panel = self._stat_panel
        if panel is None:
            return {}, {}

        cfg = self.config
        panel_key_to_col = {
            (int(u), int(m), int(i)): idx
            for idx, (u, m, i) in enumerate(
                zip(
                    panel.asset_uids.tolist(),
                    panel.market_ids.tolist(),
                    panel.instrument_types.tolist(),
                    strict=True,
                )
            )
        }
        # Group requested (partition, target_decision_ts_ns) pairs
        groups: dict[tuple[int, int, int], list[int]] = {}
        for nd in nodes_canon:
            nkey = (nd.asset_uid, int(nd.market_id), int(nd.instrument_type))
            if nkey in panel_key_to_col:
                gkey = (int(nd.market_id), int(nd.instrument_type), int(nd.decision_ts_ns))
                groups.setdefault(gkey, []).append(nd.asset_uid)

        adj_cache: dict[tuple[int, int, int], dict[tuple[int, int], Fraction]] = {}
        diag_cache: dict[tuple[int, int, int], RMTLayerDiagnostics] = {}

        for gkey in sorted(groups):
            mkt_i, inst_i, cut_ts = gkey
            # Canonical asset_uid ASC columns strictly within this FM-8 partition!
            part_cols = [
                (int(panel.asset_uids[c]), c)
                for c in range(panel.asset_uids.shape[0])
                if int(panel.market_ids[c]) == mkt_i and int(panel.instrument_types[c]) == inst_i
            ]
            part_cols.sort(key=lambda pair: pair[0])
            if len(part_cols) < 2:
                continue
            p_uids = [u for u, _ in part_cols]
            p_cidx = np.asarray([c for _, c in part_cols], dtype=np.int64)

            ts_sub = panel.bar_avail_ts_ns[:, p_cidx]  # (T, N_p)
            rets_sub = panel.returns[:, p_cidx]
            vm_sub = panel.valid_mask[:, p_cidx]

            # Strict causal filter: ONLY bars with bar_avail_ts_ns <= cut_ts!
            causal_cell = vm_sub & (ts_sub <= cut_ts)
            row_any = np.any(causal_cell, axis=1)
            row_idx = np.flatnonzero(row_any)
            if row_idx.size > cfg.layer2_lookback_bars:
                row_idx = row_idx[-cfg.layer2_lookback_bars :]
            if row_idx.size < 3:
                continue

            r_win = rets_sub[row_idx]
            m_win = causal_cell[row_idx]
            t_win = ts_sub[row_idx]

            # 2A: Contemporaneous intra-FM-8 RMT Marchenko-Pastur denoised correlation
            c_clean, rmt_diag = rmt_marchenko_pastur_denoise_corr_fp64(
                r_win, valid_mask=m_win, strip_market_mode=cfg.layer2_strip_market_mode
            )
            diag_cache[gkey] = rmt_diag

            # 2B: Strictly lagged intra-FM-8 RMT lead-lag (src bar < dst bar <= cut)
            n_p = len(p_uids)
            lag_accum = np.zeros((n_p, n_p), dtype=np.float64)
            n_lags_used = 0
            complete_rows = np.all(m_win, axis=1)
            if int(complete_rows.sum()) >= 5:
                r_comp = r_win[complete_rows]
                t_comp = t_win[complete_rows]
                t_c = r_comp.shape[0]
                for lag in cfg.layer2_lags:
                    if t_c - lag < 4:
                        continue
                    # Enforce strict cross-column UTC precedence: latest source bar in row i
                    # MUST strictly precede earliest destination bar in row i + lag!
                    strict_prec = np.max(t_comp[:-lag], axis=1) < np.min(t_comp[lag:], axis=1)
                    if int(strict_prec.sum()) < 4:
                        continue
                    lag_fn = (
                        skew_symmetric_lead_lag_fp64
                        if cfg.layer2_use_skew_symmetric_lead_lag
                        else rmt_rectangular_lead_lag_fp64
                    )
                    l_mat = lag_fn(
                        r_comp[:-lag][strict_prec],
                        r_comp[lag:][strict_prec],
                    )
                    lag_accum += l_mat
                    n_lags_used += 1
            if n_lags_used > 0:
                lag_accum /= float(n_lags_used)

            if layer2_weight == 0.0:
                adj_cache[gkey] = {}
                continue
            w2_f = Fraction(layer2_weight)
            cw_f = Fraction(cfg.layer2_contemp_weight)
            lw_f = Fraction(cfg.layer2_lag_weight)
            pair_weights: dict[tuple[int, int], Fraction] = {}
            for i_src, u_src in enumerate(p_uids):
                for j_dst, u_dst in enumerate(p_uids):
                    if i_src == j_dst:
                        continue
                    c_val = float(c_clean[i_src, j_dst])
                    l_val = float(lag_accum[i_src, j_dst])
                    if abs(c_val) < cfg.layer2_min_abs_corr:
                        c_val = 0.0
                    if abs(l_val) < cfg.layer2_min_abs_corr:
                        l_val = 0.0
                    if c_val == 0.0 and l_val == 0.0:
                        continue
                    comb_f = w2_f * (cw_f * Fraction(c_val) + lw_f * Fraction(l_val))
                    if comb_f != 0:
                        pair_weights[(u_src, u_dst)] = comb_f
            adj_cache[gkey] = pair_weights

        return adj_cache, diag_cache

    def _compute_layer2_cross_market_lagged(
        self,
        src_node: GraphNodeState,
        dst_node: GraphNodeState,
        *,
        layer2_weight: float = 1.0,
    ) -> float:
        """Strictly lagged cross-market lead-lag via causal backward asof (src_ts < dst_ts)."""
        panel = self._stat_panel
        if panel is None or not self.config.allow_cross_market_strict_utc:
            return 0.0
        key_to_col = {
            (int(u), int(m), int(i)): idx
            for idx, (u, m, i) in enumerate(
                zip(
                    panel.asset_uids.tolist(),
                    panel.market_ids.tolist(),
                    panel.instrument_types.tolist(),
                    strict=True,
                )
            )
        }
        c_src = key_to_col.get(
            (src_node.asset_uid, int(src_node.market_id), int(src_node.instrument_type))
        )
        c_dst = key_to_col.get(
            (dst_node.asset_uid, int(dst_node.market_id), int(dst_node.instrument_type))
        )
        if c_src is None or c_dst is None:
            return 0.0
        cut_src = min(src_node.avail_ts_ns, dst_node.decision_ts_ns - 1)
        cut_dst = dst_node.decision_ts_ns

        ts_s_all = panel.bar_avail_ts_ns[:, c_src]
        ts_d_all = panel.bar_avail_ts_ns[:, c_dst]
        vm_s = panel.valid_mask[:, c_src] & (ts_s_all <= cut_src)
        vm_d = panel.valid_mask[:, c_dst] & (ts_d_all <= cut_dst)

        s_rows = np.flatnonzero(vm_s)
        d_rows = np.flatnonzero(vm_d)
        if s_rows.size < 6 or d_rows.size < 6:
            return 0.0

        # Canonical chronological order for backward asof join
        s_ord = s_rows[np.argsort(ts_s_all[s_rows], kind="mergesort")]
        d_ord = d_rows[np.argsort(ts_d_all[d_rows], kind="mergesort")]
        ts_s = ts_s_all[s_ord]
        ts_d = ts_d_all[d_ord]
        ret_s = panel.returns[s_ord, c_src]
        ret_d = panel.returns[d_ord, c_dst]

        # For each target bar t_d, find latest strictly prior source bar ts_s < t_d (1-to-1)
        pos = np.searchsorted(ts_s, ts_d, side="left") - 1
        matched_x: list[float] = []
        matched_y: list[float] = []
        last_s = -1
        for d_i, s_i in enumerate(pos.tolist()):
            if s_i < 0 or s_i <= last_s:
                continue
            matched_x.append(float(ret_s[s_i]))
            matched_y.append(float(ret_d[d_i]))
            last_s = s_i

        if len(matched_x) > self.config.layer2_lookback_bars:
            matched_x = matched_x[-self.config.layer2_lookback_bars :]
            matched_y = matched_y[-self.config.layer2_lookback_bars :]
        n = len(matched_x)
        if n < 6:
            return 0.0

        # Exact rational centered covariance & variances preserve exact +-1.0 for proportional
        # series (e.g. 64-row 2^53-1, 2^53) and exact cutoff comparisons at 1 - 2^-53!
        x0 = Fraction(matched_x[0])
        y0 = Fraction(matched_y[0])
        dx = [Fraction(v) - x0 for v in matched_x]
        dy = [Fraction(v) - y0 for v in matched_y]
        sx = sum(dx)
        sy = sum(dy)
        cx = [n * d - sx for d in dx]
        cy = [n * d - sy for d in dy]
        vxx = sum(c * c for c in cx)
        vyy = sum(c * c for c in cy)
        if vxx == 0 or vyy == 0:
            return 0.0
        cov = sum(a * b for a, b in zip(cx, cy, strict=True))
        if cov == 0:
            return 0.0
        cov_sq = cov * cov
        v_prod = vxx * vyy
        # Exact finite-sample and configured noise cutoffs: |corr| > max(min_abs_corr, 2/sqrt(n-1))
        min_c_f = Fraction(self.config.layer2_min_abs_corr)
        if cov_sq <= (min_c_f * min_c_f) * v_prod:
            return 0.0
        if cov_sq * (n - 1) <= 4 * v_prod:
            return 0.0
        scale_f = Fraction(layer2_weight) * Fraction(self.config.layer2_lag_weight)
        if scale_f == 0:
            return 0.0
        if cov_sq == v_prod:
            return _exact_fraction_to_fp64(
                scale_f if cov > 0 else -scale_f, "Layer 2 cross-market edge weight"
            )
        mag = _exact_sqrt_sfrac_to_fp64(
            ((scale_f * scale_f * cov_sq) / v_prod, 0), "Layer 2 cross-market edge weight"
        )
        return mag if cov > 0 else -mag

    def _active_raw_exposures(
        self,
        asset_uid: int,
        market_id: MarketId,
        instrument_type: InstrumentType,
        cutoff_ts_ns: int,
    ) -> tuple[dict[str, Fraction], Fraction]:
        """Return exact ``(raw_betas_by_factor, norm_sq)`` at ``<= cutoff_ts_ns``.

        Retaining exact raw loadings and exact squared norm preserves extreme mixed-scale
        directions (e.g. ``[2^700, 2^-500]``) through Layer 3 shock multiplication without
        prematurely underflowing tiny nonzero exposures to zero.
        """
        latest: dict[str, MacroFactorExposureRecord] = {}
        for rec in self._macro_exposures:
            if (
                rec.asset_uid != asset_uid
                or rec.market_id != market_id
                or rec.instrument_type != instrument_type
                or rec.avail_ts_ns > cutoff_ts_ns
            ):
                continue
            prev = latest.get(rec.factor_name)
            if prev is None or (rec.avail_ts_ns, rec.exposure_beta) > (
                prev.avail_ts_ns,
                prev.exposure_beta,
            ):
                latest[rec.factor_name] = rec
        if not latest:
            return {}, Fraction(0)
        betas_f = {f: Fraction(latest[f].exposure_beta) for f in sorted(latest)}
        norm_sq = sum(b * b for b in betas_f.values())
        if norm_sq == 0:
            return {}, Fraction(0)
        return betas_f, norm_sq

    def _active_macro_shock_terms(
        self, target_decision_ts_ns: int
    ) -> dict[str, tuple[_ScaledFrac, ...]]:
        """Collect strictly causal per-factor decayed shock terms at ``<= decision_ts``.

        Stores each decayed shock as continuous-exponent ``_ScaledFrac`` (preserving aged shocks
        through ``layer3_weight`` multiplication!) and keeps shocks un-summed per factor so an
        unexposed factor (``beta == 0``) never overflows raw amplitude.
        """
        by_factor: dict[str, list[_ScaledFrac]] = {}
        for sh in self._macro_shocks:
            if sh.avail_ts_ns > target_decision_ts_ns:
                continue
            hl_ns_f = Fraction(sh.half_life_hours) * NS_PER_HOUR
            dec_sf = _sfrac_decay_pow2(
                abs(sh.shock_zscore), target_decision_ts_ns - sh.avail_ts_ns, hl_ns_f
            )
            if dec_sf[0] > 0:
                by_factor.setdefault(sh.factor_name, []).append(dec_sf)
        return {
            fname: tuple(sorted(by_factor[fname], key=lambda t: (t[1], t[0])))
            for fname in sorted(by_factor)
        }

    def _compute_layer3_edge(
        self,
        src_exp: tuple[dict[str, Fraction], Fraction],
        dst_exp: tuple[dict[str, Fraction], Fraction],
        shock_terms_by_factor: Mapping[str, tuple[_ScaledFrac, ...]],
        *,
        layer3_weight: float = 1.0,
    ) -> float:
        """Compute exact-exponent Layer 3 bipartite macro weight with single-rounded sqrt."""
        if layer3_weight == 0.0:
            return 0.0
        src_betas, src_norm_sq = src_exp
        dst_betas, dst_norm_sq = dst_exp
        if src_norm_sq == 0 or dst_norm_sq == 0:
            return 0.0
        shared = sorted(set(src_betas) & set(dst_betas))
        if not shared:
            return 0.0
        base_sf = _sfrac_from_float(self.config.macro_base_coupling)
        w3_sf = _sfrac_from_float(layer3_weight)
        scaled_terms: list[_ScaledFrac] = []
        for fname in shared:
            sb = src_betas[fname]
            db = dst_betas[fname]
            if sb == 0 or db == 0:
                continue
            w3_sb_db_sf = _sfrac_mul(w3_sf, _sfrac_from_fraction(sb * db))
            if base_sf[0] != 0:
                scaled_terms.append(_sfrac_mul(w3_sb_db_sf, base_sf))
            for sh_sf in shock_terms_by_factor.get(fname, ()):
                scaled_terms.append(_sfrac_mul(w3_sb_db_sf, sh_sf))
        if not scaled_terms:
            return 0.0
        return _exact_sfrac_terms_div_sqrt_to_fp64(
            scaled_terms, src_norm_sq * dst_norm_sq, "Layer 3 macro edge weight"
        )

    def _sort_candidate_edges(self, cand_edges: list[CausalDirectedEdge]) -> None:
        """Exact total order ``(weight DESC, src_asset_uid ASC)`` for tied-weight determinism."""
        cand_edges.sort(key=lambda e: (-e.weight, e.src_asset_uid))

    def build_causal_snapshot(
        self,
        nodes: Sequence[GraphNodeState],
        *,
        max_neighbors: int | None = None,
        data_mode: DataMode | Enum | str | None = None,
    ) -> CausalGraphSnapshot:
        """Materialize a strictly causal, canonically ordered 3-layer graph snapshot."""
        mode = self.config.data_mode if data_mode is None else resolve_data_mode(data_mode)
        if max_neighbors is None:
            k_max = self.config.max_neighbors
        else:
            if (
                isinstance(max_neighbors, bool)
                or not isinstance(max_neighbors, int)
                or max_neighbors < 1
            ):
                raise ValueError(f"max_neighbors must be int >= 1, got {max_neighbors!r}")
            k_max = max_neighbors

        # Validate Mode A seal on all registered state + incoming nodes
        if mode == DataMode.MODE_A_PRE2024:
            for nd in nodes:
                self._check_mode_a_ts(nd.avail_ts_ns, "node.avail_ts_ns", data_mode=mode)
                self._check_mode_a_ts(nd.decision_ts_ns, "node.decision_ts_ns", data_mode=mode)
            for rec in self._fundamental_edges:
                self._check_mode_a_ts(rec.filing_avail_ts_ns, "filing_avail_ts_ns", data_mode=mode)
                if rec.period_end_ts_ns is not None:
                    self._check_mode_a_ts(rec.period_end_ts_ns, "period_end_ts_ns", data_mode=mode)
            for exp in self._macro_exposures:
                self._check_mode_a_ts(exp.avail_ts_ns, "macro_exposure.avail_ts_ns", data_mode=mode)
            for sh in self._macro_shocks:
                self._check_mode_a_ts(sh.avail_ts_ns, "macro_shock.avail_ts_ns", data_mode=mode)
            if self._stat_panel is not None and self._stat_panel.bar_avail_ts_ns.size > 0:
                max_b = int(self._stat_panel.bar_avail_ts_ns.max())
                if max_b >= SEAL_CUTOFF_TS_NS:
                    raise SealViolationError(
                        f"MODE_A_PRE2024 SEAL VIOLATION in StatisticalBarPanel: {max_b}"
                    )

        # Reject duplicate asset_uid, enforce 1-to-1 FM-8 UID bijection, and canonicalize!
        seen_uids: set[int] = set()
        for nd in nodes:
            if nd.asset_uid in seen_uids:
                raise ValueError(f"Duplicate asset_uid={nd.asset_uid} in graph node list")
            seen_uids.add(nd.asset_uid)
        self._validate_uid_partition_consistency(nodes)
        nodes_canon = tuple(sorted(nodes, key=lambda n: n.asset_uid))
        n_nodes = len(nodes_canon)
        uid_to_cidx = {nd.asset_uid: idx for idx, nd in enumerate(nodes_canon)}

        if n_nodes == 0:
            return CausalGraphSnapshot(
                canonical_node_uids=(),
                neighbors_by_dst={},
                nbr_indices=np.full((0, k_max), -1, dtype=np.int64),
                nbr_weights=np.zeros((0, k_max), dtype=np.float64),
                nbr_signed_weights=np.zeros((0, k_max), dtype=np.float64),
                nbr_edge_features=np.zeros((0, k_max, EDGE_FEATURE_DIM), dtype=np.float64),
                nbr_valid=np.zeros((0, k_max), dtype=bool),
                n_active_edges=0,
                n_rejected_reverse_time=0,
                n_rejected_fm8_same_clock=0,
                n_rejected_future_filing=0,
                n_cross_market_edges=0,
            )

        # Precompute Layer 2 intra-FM-8 RMT caches and Layer 3 node-local exposure caches
        l2_cache, rmt_diags = self._compute_layer2_partition_cache(
            nodes_canon, layer2_weight=self.config.layer2_weight
        )
        src_beta_cache: dict[tuple[int, int], tuple[dict[str, Fraction], Fraction]] = {}
        dst_beta_cache: dict[tuple[int, int], tuple[dict[str, Fraction], Fraction]] = {}
        macro_shock_cache: dict[int, dict[str, tuple[_ScaledFrac, ...]]] = {}

        for nd in nodes_canon:
            src_beta_cache[(nd.asset_uid, nd.avail_ts_ns)] = self._active_raw_exposures(
                nd.asset_uid, nd.market_id, nd.instrument_type, nd.avail_ts_ns
            )
            dst_beta_cache[(nd.asset_uid, nd.decision_ts_ns)] = self._active_raw_exposures(
                nd.asset_uid, nd.market_id, nd.instrument_type, nd.decision_ts_ns
            )
            if nd.decision_ts_ns not in macro_shock_cache:
                macro_shock_cache[nd.decision_ts_ns] = self._active_macro_shock_terms(
                    nd.decision_ts_ns
                )

        cfg = self.config
        nbr_indices = np.full((n_nodes, k_max), -1, dtype=np.int64)
        nbr_weights = np.zeros((n_nodes, k_max), dtype=np.float64)
        nbr_signed = np.zeros((n_nodes, k_max), dtype=np.float64)
        nbr_feats = np.zeros((n_nodes, k_max, EDGE_FEATURE_DIM), dtype=np.float64)
        nbr_valid = np.zeros((n_nodes, k_max), dtype=bool)
        neighbors_by_dst: dict[int, tuple[CausalDirectedEdge, ...]] = {}

        n_active_edges = 0
        n_rej_rev = 0
        n_rej_fm8 = 0
        n_rej_filing = 0
        n_cross_mkt = 0

        for dst_i, dst_nd in enumerate(nodes_canon):
            allowed_srcs: list[GraphNodeState] = []
            for src_nd in nodes_canon:
                if src_nd.asset_uid == dst_nd.asset_uid:
                    continue
                if src_nd.avail_ts_ns > dst_nd.decision_ts_ns:
                    n_rej_rev += 1
                    continue
                is_cross = src_nd.fm8_partition != dst_nd.fm8_partition
                if is_cross:
                    if not cfg.allow_cross_market_strict_utc or (
                        src_nd.avail_ts_ns >= dst_nd.decision_ts_ns
                    ):
                        n_rej_fm8 += 1
                        continue
                allowed_srcs.append(src_nd)

            allowed_src_uids = {s.asset_uid for s in allowed_srcs}
            l1_map, fut_f = self._compute_layer1_for_target(
                dst_nd.asset_uid,
                dst_nd.decision_ts_ns,
                allowed_src_uids,
                layer1_weight=cfg.layer1_weight,
            )
            n_rej_filing += fut_f

            gkey = (int(dst_nd.market_id), int(dst_nd.instrument_type), int(dst_nd.decision_ts_ns))
            l2_intra = l2_cache.get(gkey, {})
            dst_betas = dst_beta_cache[(dst_nd.asset_uid, dst_nd.decision_ts_ns)]
            m_shocks = macro_shock_cache[dst_nd.decision_ts_ns]

            cand_edges: list[CausalDirectedEdge] = []
            for src_nd in allowed_srcs:
                is_cross = src_nd.fm8_partition != dst_nd.fm8_partition
                w1 = 0.0 if cfg.layer1_weight == 0.0 else l1_map.get(src_nd.asset_uid, 0.0)
                if cfg.layer2_weight == 0.0:
                    w2 = 0.0
                elif not is_cross:
                    w2_f = l2_intra.get((src_nd.asset_uid, dst_nd.asset_uid))
                    w2 = (
                        0.0
                        if w2_f is None or w2_f == 0
                        else _exact_fraction_to_fp64(
                            w2_f,
                            f"Layer 2 intra-FM-8 edge ({src_nd.asset_uid} -> {dst_nd.asset_uid})",
                        )
                    )
                else:
                    w2 = self._compute_layer2_cross_market_lagged(
                        src_nd, dst_nd, layer2_weight=cfg.layer2_weight
                    )
                if cfg.layer3_weight == 0.0:
                    w3 = 0.0
                else:
                    src_betas = src_beta_cache[(src_nd.asset_uid, src_nd.avail_ts_ns)]
                    w3 = self._compute_layer3_edge(
                        src_betas, dst_betas, m_shocks, layer3_weight=cfg.layer3_weight
                    )

                w_sgn = _exact_fraction_to_fp64(
                    Fraction(w1) + Fraction(w2) + Fraction(w3),
                    f"Combined signed edge weight ({src_nd.asset_uid} -> {dst_nd.asset_uid})",
                )
                if cfg.edge_ranking_mode == "abs_net_signed":
                    w_rank = abs(w_sgn)
                    if w_rank <= cfg.edge_eps:
                        continue
                    w_gross = _exact_fraction_to_fp64(
                        Fraction(abs(w1)) + Fraction(abs(w2)) + Fraction(abs(w3)),
                        f"Combined gross edge weight ({src_nd.asset_uid} -> {dst_nd.asset_uid})",
                    )
                else:
                    w_gross = _exact_fraction_to_fp64(
                        Fraction(abs(w1)) + Fraction(abs(w2)) + Fraction(abs(w3)),
                        f"Combined gross edge weight ({src_nd.asset_uid} -> {dst_nd.asset_uid})",
                    )
                    w_rank = w_gross
                    if w_rank <= cfg.edge_eps:
                        continue
                cand_edges.append(
                    CausalDirectedEdge(
                        src_asset_uid=src_nd.asset_uid,
                        dst_asset_uid=dst_nd.asset_uid,
                        weight=w_rank,
                        signed_weight=w_sgn,
                        w_l1_signed=w1,
                        w_l2_signed=w2,
                        w_l3_signed=w3,
                        is_cross_market=is_cross,
                        source_avail_ts_ns=src_nd.avail_ts_ns,
                        target_decision_ts_ns=dst_nd.decision_ts_ns,
                        gross_weight=w_gross,
                    )
                )

            # EXACT Canonical Neighbor Order: (weight DESC, src_asset_uid ASC) — strict total order!
            self._sort_candidate_edges(cand_edges)
            selected = tuple(cand_edges[:k_max])
            neighbors_by_dst[dst_nd.asset_uid] = selected

            for slot, edge in enumerate(selected):
                nbr_indices[dst_i, slot] = uid_to_cidx[edge.src_asset_uid]
                nbr_weights[dst_i, slot] = edge.weight
                nbr_signed[dst_i, slot] = edge.signed_weight
                nbr_feats[dst_i, slot] = edge.edge_feature_tuple()
                nbr_valid[dst_i, slot] = True
                n_active_edges += 1
                if edge.is_cross_market:
                    n_cross_mkt += 1

        return CausalGraphSnapshot(
            canonical_node_uids=tuple(nd.asset_uid for nd in nodes_canon),
            neighbors_by_dst=neighbors_by_dst,
            nbr_indices=nbr_indices,
            nbr_weights=nbr_weights,
            nbr_signed_weights=nbr_signed,
            nbr_edge_features=nbr_feats,
            nbr_valid=nbr_valid,
            n_active_edges=n_active_edges,
            n_rejected_reverse_time=n_rej_rev,
            n_rejected_fm8_same_clock=n_rej_fm8,
            n_rejected_future_filing=n_rej_filing,
            n_cross_market_edges=n_cross_mkt,
            rmt_diagnostics=rmt_diags,
        )

    def propagate_signals_fp64(
        self,
        nodes: Sequence[GraphNodeState],
        *,
        max_neighbors: int | None = None,
        data_mode: DataMode | Enum | str | None = None,
        use_signed_weights: bool = True,
    ) -> tuple[dict[int, float], CausalGraphSnapshot]:
        """Exact FP64 causal signal propagation across the 3-layer economic graph.

        For each target node ``v``, accumulates normalized incoming messages strictly in canonical
        ``(weight DESC, src_asset_uid ASC)`` order using Neumaier FP64 summation:
        ``prop(v) = sum_{u -> v} (w_signed(u->v) / (1 + sum_k |w(u_k->v)|)) * signal(u)``.
        """
        snap = self.build_causal_snapshot(nodes, max_neighbors=max_neighbors, data_mode=data_mode)
        sig_by_uid = {nd.asset_uid: nd.signal_value for nd in nodes}
        propagated: dict[int, float] = {}
        for dst_uid in snap.canonical_node_uids:
            edges = snap.neighbors_by_dst[dst_uid]
            if not edges:
                propagated[dst_uid] = 0.0
                continue
            # Exact rational weighted average eliminates signed-product cancellation loss
            # (M=2^27, [M+1,M]·[M-1,-M] = -1), DBL_MAX boundary overflow (3x1.4*2^100, 11x1e308),
            # and unequal-scale underflow ([2^900, 2^-200]·[0, 2^900] -> 2^-200)!
            denom_f = Fraction(1) + sum(Fraction(e.weight) for e in edges)
            num_f = sum(
                Fraction(e.signed_weight if use_signed_weights else e.weight)
                * Fraction(sig_by_uid[e.src_asset_uid])
                for e in edges
            )
            propagated[dst_uid] = (
                0.0
                if num_f == 0
                else _exact_fraction_to_fp64(
                    num_f / denom_f, f"propagate_signals_fp64(dst_uid={dst_uid})"
                )
            )
        return propagated, snap


# ---------------------------------------------------------------------------
# PyTorch Edge-Conditioned Causal Message Passing Residual Layer
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SupplyChainMessagePasserConfig:
    """Configuration for ``CausalSupplyChainMessagePasser``."""

    d_model: int = 64
    n_heads: int = 4
    edge_feat_dim: int = EDGE_FEATURE_DIM
    max_neighbors: int = 32
    softcap: float = 30.0
    data_mode: DataMode = DataMode.MODE_A_PRE2024
    enabled: bool = True
    init_seed: int | None = 15032

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise TypeError(
                f"SupplyChainMessagePasserConfig.enabled must be strict bool, "
                f"got {type(self.enabled).__name__}"
            )
        mode = resolve_data_mode(self.data_mode)
        object.__setattr__(self, "data_mode", mode)
        for name in ("d_model", "n_heads", "edge_feat_dim", "max_neighbors"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be positive int, got {val!r}")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.edge_feat_dim != EDGE_FEATURE_DIM:
            raise ValueError(
                f"edge_feat_dim must equal canonical EDGE_FEATURE_DIM ({EDGE_FEATURE_DIM}), "
                f"got {self.edge_feat_dim}"
            )
        cap = assert_finite_fp64(self.softcap, "softcap")
        if cap <= 0.0:
            raise ValueError(f"softcap must be > 0.0, got {cap}")
        if self.init_seed is not None and (
            isinstance(self.init_seed, bool) or not isinstance(self.init_seed, int)
        ):
            raise TypeError("init_seed must be int or None")


@dataclass(frozen=True)
class MessagePasserDiagnostics:
    """Audit diagnostics returned when ``return_diagnostics=True``."""

    enabled: bool
    snapshot: CausalGraphSnapshot | None
    attention_weights_fp64: Tensor | None  # (N_canon, H, K) float64
    active_edge_count: int


class CausalSupplyChainMessagePasser(nn.Module):
    """Edge-conditioned causal PyTorch message-passing layer over ``DynamicEconomicGraphV15``.

    Guarantees:
    - Exact ``0.000e+00`` permutation equivariance under tied edge weights via canonical
      ``asset_uid ASC`` node ordering + canonical ``(weight DESC, src_asset_uid ASC)`` neighbors.
    - ``enabled=False => 0.000e+00`` bit-exact identity (zero RNG, zero buffer mutation).
    - Isolated initialization RNG via ``torch.random.fork_rng``.
    - Single-Zero ``w_out = 0`` initialization (exact ``0.000e+00`` step-0 perturbation, live
      non-zero ``dL/dW_out`` at step 0, and active gradients on all internal weights at step 1).
    - Full FP64 support (``.double()``) for ``torch.autograd.gradcheck``.
    """

    def __init__(self, config: SupplyChainMessagePasserConfig) -> None:
        super().__init__()
        self.config = config
        self.d_model = int(config.d_model)
        self.n_heads = int(config.n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.edge_feat_dim = int(config.edge_feat_dim)
        self.max_neighbors = int(config.max_neighbors)
        self.softcap = float(config.softcap)
        self.data_mode = config.data_mode
        self.enabled = bool(config.enabled)

        fork_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
        with torch.random.fork_rng(devices=fork_devices):
            if config.init_seed is not None:
                torch.default_generator.manual_seed(int(config.init_seed))
            self._build_layers()
            self._reset_parameters()

    def _build_layers(self) -> None:
        d = self.d_model
        self.pre_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.msg_norm_weight = nn.Parameter(torch.ones(d, dtype=torch.float32))

        self.w_q = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.w_k = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.w_v = nn.Linear(d, d, bias=False, dtype=torch.float32)

        self.w_edge_bias = nn.Linear(
            self.edge_feat_dim, self.n_heads, bias=True, dtype=torch.float32
        )
        self.w_edge_val = nn.Linear(self.edge_feat_dim, d, bias=False, dtype=torch.float32)

        self.gate_proj = nn.Linear(2 * d, d, bias=True, dtype=torch.float32)
        # Single-Zero residual output projection (exact 0.0 init!)
        self.w_out = nn.Linear(d, d, bias=False, dtype=torch.float32)

    def _reset_parameters(self) -> None:
        with torch.no_grad():
            for lin in (
                self.w_q,
                self.w_k,
                self.w_v,
                self.w_edge_bias,
                self.w_edge_val,
                self.gate_proj,
            ):
                nn.init.xavier_uniform_(lin.weight)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            nn.init.zeros_(self.w_out.weight)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def reset_single_zero(self) -> None:
        with torch.no_grad():
            nn.init.zeros_(self.w_out.weight)

    def forward(
        self,
        node_states: Tensor,
        *,
        asset_uid: Tensor,
        market_id: Tensor,
        instrument_type: Tensor,
        avail_ts_ns: Tensor,
        decision_ts_ns: Tensor,
        graph: DynamicEconomicGraphV15,
        dest_node_states: Tensor | None = None,
        dest_state_avail_ts_ns: Tensor | None = None,
        node_valid: Tensor | None = None,
        enabled: bool | None = None,
        data_mode: DataMode | Enum | str | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, MessagePasserDiagnostics]:
        """Run strictly causal 3-layer economic graph message passing over ``(N, D)`` states.

        Causal dual-state contract:
        - ``node_states`` (clocked at ``avail_ts_ns``) supply **source broadcast** keys/values to
          strictly downstream destinations (``src.avail_ts_ns <= dst.decision_ts_ns``, and
          strictly ``<`` across distinct FM-8 partitions).
        - ``dest_node_states`` (clocked at ``dest_state_avail_ts_ns``) supply each destination's
          own causal query and residual base state (defaulting to ``node_states`` / ``avail_ts_ns``
          when omitted). Every active node MUST satisfy ``dest_state_avail_ts_ns <= decision_ts_ns``
          or ``ReverseTimeEdgeError`` is raised fail-closed.
        - Padded / masked rows (``node_valid == False`` or ``asset_uid == PADDING_ASSET_UID``) are
          excluded prior to finiteness validation and projection, and deterministically output exact
          ``0.0`` with zero gradient contamination.
        """
        if (dest_node_states is None) != (dest_state_avail_ts_ns is None):
            raise ValueError(
                "dest_node_states and dest_state_avail_ts_ns must either both be provided or "
                "both be omitted"
            )
        query_states = node_states if dest_node_states is None else dest_node_states

        if enabled is not None and type(enabled) is not bool:
            raise TypeError(f"enabled must be strict bool or None, got {type(enabled).__name__}")
        if type(return_diagnostics) is not bool:
            raise TypeError(
                f"return_diagnostics must be strict bool, got {type(return_diagnostics).__name__}"
            )
        assert_strict_ieee_fp32_runtime_policy(device=node_states.device)
        is_enabled = self.enabled if enabled is None else enabled
        mode = self.data_mode if data_mode is None else resolve_data_mode(data_mode)
        _assert_ieee_float_tensor(node_states, "node_states")
        if node_states.ndim != 2 or node_states.shape[1] != self.d_model:
            raise ValueError(
                f"node_states must have shape (N, {self.d_model}), got {tuple(node_states.shape)}"
            )
        n_total = int(node_states.shape[0])
        dev = node_states.device
        if dest_node_states is not None:
            _assert_ieee_float_tensor(dest_node_states, "dest_node_states")
            if dest_node_states.shape != (n_total, self.d_model):
                raise ValueError(
                    f"dest_node_states must have shape ({n_total}, {self.d_model}), got "
                    f"{tuple(dest_node_states.shape)}"
                )
            if dest_node_states.device != dev:
                raise ValueError(
                    f"dest_node_states device {dest_node_states.device} != node_states device {dev}"
                )

        orig_dtype = query_states.dtype
        param_dtype = self.w_out.weight.dtype

        if n_total == 0:
            if not is_enabled:
                if return_diagnostics:
                    return query_states, MessagePasserDiagnostics(
                        enabled=False,
                        snapshot=None,
                        attention_weights_fp64=None,
                        active_edge_count=0,
                    )
                return query_states
            empty_snap = graph.build_causal_snapshot(
                (), max_neighbors=self.max_neighbors, data_mode=mode
            )
            if return_diagnostics:
                return query_states, MessagePasserDiagnostics(
                    enabled=True,
                    snapshot=empty_snap,
                    attention_weights_fp64=torch.zeros(
                        (0, self.n_heads, self.max_neighbors), dtype=torch.float64, device=dev
                    ),
                    active_edge_count=0,
                )
            return query_states

        for name, t in (
            ("asset_uid", asset_uid),
            ("market_id", market_id),
            ("instrument_type", instrument_type),
        ):
            if not isinstance(t, Tensor) or t.shape != (n_total,):
                raise ValueError(f"{name} must be 1-D Tensor of shape ({n_total},)")
            if t.dtype not in _SIGNED_INT_TORCH_DTYPES:
                raise TypeError(
                    f"{name} must have signed integer dtype (int8/16/32/64) to prevent "
                    f"unsigned wrap, got {t.dtype}"
                )

        uid_t = asset_uid.to(device=dev, dtype=torch.int64)
        mkt_t = market_id.to(device=dev, dtype=torch.int64)
        inst_t = instrument_type.to(device=dev, dtype=torch.int64)

        # Resolve active node mask FIRST — ALWAYS intersect caller node_valid with
        # uid_t != PADDING_ASSET_UID so an explicit all-True mask NEVER reactivates padding!
        uid_valid = uid_t != PADDING_ASSET_UID
        if node_valid is None:
            v_mask = uid_valid
        else:
            if not isinstance(node_valid, Tensor) or node_valid.shape != (n_total,):
                raise ValueError(f"node_valid shape {tuple(node_valid.shape)} != ({n_total},)")
            v_mask = node_valid.to(device=dev, dtype=torch.bool) & uid_valid

        avail_t = _assert_int64_ts_tensor(
            avail_ts_ns.to(device=dev), "avail_ts_ns", data_mode=mode, active_mask=v_mask
        )
        dec_t = _assert_int64_ts_tensor(
            decision_ts_ns.to(device=dev), "decision_ts_ns", data_mode=mode, active_mask=v_mask
        )
        if avail_t.shape != (n_total,) or dec_t.shape != (n_total,):
            raise ValueError(
                f"avail_ts_ns and decision_ts_ns must have shape ({n_total},), got "
                f"{tuple(avail_t.shape)}, {tuple(dec_t.shape)}"
            )
        if dest_state_avail_ts_ns is not None:
            query_avail_t = _assert_int64_ts_tensor(
                dest_state_avail_ts_ns.to(device=dev),
                "dest_state_avail_ts_ns",
                data_mode=mode,
                active_mask=v_mask,
            )
            if query_avail_t.shape != (n_total,):
                raise ValueError(
                    f"dest_state_avail_ts_ns shape {tuple(query_avail_t.shape)} != ({n_total},)"
                )
        else:
            query_avail_t = avail_t

        # Hard P0 destination-clock causality gate AHEAD OF BOTH enabled AND disabled return paths!
        # Neither enabled nor disabled mode may ever echo a destination's own future state!
        if bool(((query_avail_t > dec_t) & v_mask).any().item()):
            raise ReverseTimeEdgeError(
                "Destination query/residual state clock exceeds decision_ts_ns: a node cannot "
                "consume its own future state. Supply causal dest_node_states + "
                "dest_state_avail_ts_ns <= decision_ts_ns when node_states holds a later "
                "broadcast observation."
            )

        if not is_enabled:
            if return_diagnostics:
                return query_states, MessagePasserDiagnostics(
                    enabled=False,
                    snapshot=None,
                    attention_weights_fp64=None,
                    active_edge_count=0,
                )
            return query_states

        # Extract valid nodes BEFORE finiteness validation or any linear layer!
        valid_orig_idx = torch.nonzero(v_mask, as_tuple=False).squeeze(-1)
        n_valid = int(valid_orig_idx.numel())
        if n_valid == 0:
            empty_snap = graph.build_causal_snapshot(
                (), max_neighbors=self.max_neighbors, data_mode=mode
            )
            # Differentiable zero output anchored via empty index_select so backward produces
            # exact finite 0.0 gradients even if every padded entry is NaN / +-Inf!
            empty_idx = torch.empty((0,), dtype=torch.int64, device=dev)
            zero_anchor = (
                query_states.index_select(0, empty_idx).sum()
                + node_states.index_select(0, empty_idx).sum()
            ).to(dtype=orig_dtype)
            zero_out = torch.zeros_like(query_states) + zero_anchor
            if return_diagnostics:
                return zero_out, MessagePasserDiagnostics(
                    enabled=True,
                    snapshot=empty_snap,
                    attention_weights_fp64=torch.zeros(
                        (0, self.n_heads, self.max_neighbors), dtype=torch.float64, device=dev
                    ),
                    active_edge_count=0,
                )
            return zero_out

        valid_uids = uid_t[valid_orig_idx]
        ord_uid = torch.argsort(valid_uids, stable=True)
        canon_orig_idx = valid_orig_idx[ord_uid]

        # Select ONLY active canonical rows and validate finiteness strictly on active rows!
        x_src_c = node_states.index_select(0, canon_orig_idx)
        x_dst_c = query_states.index_select(0, canon_orig_idx)
        if not bool(torch.isfinite(x_src_c).all().item()):
            raise ValueError("node_states contains non-finite (NaN/Inf) entries on active nodes")
        if dest_node_states is not None and not bool(torch.isfinite(x_dst_c).all().item()):
            raise ValueError(
                "dest_node_states contains non-finite (NaN/Inf) entries on active nodes"
            )

        # Build strictly validated GraphNodeState objects in canonical asset_uid ASC order
        c_uids_list = uid_t[canon_orig_idx].detach().cpu().tolist()
        c_mkts_list = mkt_t[canon_orig_idx].detach().cpu().tolist()
        c_insts_list = inst_t[canon_orig_idx].detach().cpu().tolist()
        c_avail_list = avail_t[canon_orig_idx].detach().cpu().tolist()
        c_dec_list = dec_t[canon_orig_idx].detach().cpu().tolist()

        node_objs = [
            GraphNodeState(
                asset_uid=int(u),
                market_id=_resolve_market_id(int(m)),
                instrument_type=_resolve_instrument_type(int(it)),
                avail_ts_ns=int(av),
                decision_ts_ns=int(dc),
            )
            for u, m, it, av, dc in zip(
                c_uids_list, c_mkts_list, c_insts_list, c_avail_list, c_dec_list, strict=True
            )
        ]

        snap = graph.build_causal_snapshot(
            node_objs, max_neighbors=self.max_neighbors, data_mode=mode
        )
        k_slots = int(snap.nbr_indices.shape[1])

        # Move canonical snapshot tensors onto device and verify param_dtype representability!
        nbr_idx_t = torch.from_numpy(snap.nbr_indices.copy()).to(device=dev, dtype=torch.int64)
        nbr_valid_t = torch.from_numpy(snap.nbr_valid.copy()).to(device=dev, dtype=torch.bool)
        nbr_w_t = torch.from_numpy(snap.nbr_weights.copy()).to(device=dev, dtype=torch.float64)
        nbr_ef_t = torch.from_numpy(snap.nbr_edge_features.copy()).to(device=dev, dtype=param_dtype)
        if bool(nbr_valid_t.any().item()) and not bool(
            torch.isfinite(nbr_ef_t[nbr_valid_t]).all().item()
        ):
            raise ValueError(
                f"Active graph edge features overflow finite range of projection dtype "
                f"{param_dtype}"
            )

        # Canonical RMSNorm: queries & residual from causal destination state; K/V from source!
        h_norm_dst = _fp64_safe_rmsnorm(x_dst_c, self.pre_norm_weight).to(dtype=param_dtype)
        h_norm_src = (
            h_norm_dst
            if dest_node_states is None
            else _fp64_safe_rmsnorm(x_src_c, self.pre_norm_weight).to(dtype=param_dtype)
        )
        if not bool(torch.isfinite(h_norm_dst).all().item()) or not bool(
            torch.isfinite(h_norm_src).all().item()
        ):
            raise ValueError(
                f"Normalized node states overflow finite range of projection dtype {param_dtype}"
            )

        q = self.w_q(h_norm_dst).view(n_valid, self.n_heads, self.head_dim)
        k_all = self.w_k(h_norm_src).view(n_valid, self.n_heads, self.head_dim)
        v_all = self.w_v(h_norm_src).view(n_valid, self.n_heads, self.head_dim)
        if (
            not bool(torch.isfinite(q).all().item())
            or not bool(torch.isfinite(k_all).all().item())
            or not bool(torch.isfinite(v_all).all().item())
        ):
            raise ValueError(
                f"Active graph Q/K/V projection overflowed finite range of dtype {param_dtype}"
            )

        safe_nbr_idx = torch.where(nbr_valid_t, nbr_idx_t, torch.zeros_like(nbr_idx_t))
        k_nbr = k_all[safe_nbr_idx]  # (N_valid, K, H, D_h)
        v_nbr = v_all[safe_nbr_idx]  # (N_valid, K, H, D_h)
        k_nbr = torch.where(nbr_valid_t.unsqueeze(-1).unsqueeze(-1), k_nbr, torch.zeros_like(k_nbr))
        v_nbr = torch.where(nbr_valid_t.unsqueeze(-1).unsqueeze(-1), v_nbr, torch.zeros_like(v_nbr))

        ef_clean = torch.where(nbr_valid_t.unsqueeze(-1), nbr_ef_t, torch.zeros_like(nbr_ef_t))
        edge_bias = self.w_edge_bias(ef_clean)  # (N_valid, K, H)
        edge_val = self.w_edge_val(ef_clean).view(n_valid, k_slots, self.n_heads, self.head_dim)
        if bool(nbr_valid_t.any().item()) and (
            not bool(torch.isfinite(edge_bias[nbr_valid_t]).all().item())
            or not bool(torch.isfinite(edge_val[nbr_valid_t]).all().item())
        ):
            raise ValueError(
                f"Active graph edge projection overflowed finite range of dtype {param_dtype}"
            )
        edge_val = torch.where(
            nbr_valid_t.unsqueeze(-1).unsqueeze(-1), edge_val, torch.zeros_like(edge_val)
        )

        # Scaled dot-product attention + edge bias + structural weight prior strictly in FP64
        # (promote v_nbr & edge_val to FP64 BEFORE addition so FP32 2e38 + 2e38 never overflows!)
        inv_sqrt_d = 1.0 / math.sqrt(float(self.head_dim))
        q_64 = q.to(torch.float64)  # (N, H, D_h)
        k_64 = k_nbr.permute(0, 2, 1, 3).to(torch.float64)  # (N, H, K, D_h)
        v_64 = (v_nbr.to(torch.float64) + edge_val.to(torch.float64)).permute(
            0, 2, 1, 3
        )  # (N, H, K, D_h)
        eb_64 = edge_bias.permute(0, 2, 1).to(torch.float64)  # (N, H, K)
        prior_64 = torch.log1p(torch.clamp(nbr_w_t, min=0.0)).unsqueeze(1)  # (N, 1, K)
        if not bool(torch.isfinite(v_64).all().item()):
            raise ValueError("Graph value addition overflowed finite IEEE FP64 range")

        # Component-product exponent-scaled FP64 attention dot + head scaling + edge bias:
        # prevents both premature Q@K overflow (q=2^512, k=2^511, eb=-2^1023 -> 0) and disjoint-
        # extreme product erasure (q=[2^600,0,1,0], k=[0,2^600,2,0] -> 1.0), failing closed before
        # softcap if any active logit genuinely overflows FP64!
        logits_raw = (
            _scaled_attention_logits_fp64_torch(q_64, k_64, inv_sqrt_d, eb_64=eb_64) + prior_64
        )
        mask_h = nbr_valid_t.unsqueeze(1).expand(n_valid, self.n_heads, k_slots)
        if bool(mask_h.any().item()) and not bool(torch.isfinite(logits_raw[mask_h]).all().item()):
            raise ValueError("Graph attention logits overflowed finite IEEE FP64 range")
        logits_64 = softcap_fp64_torch(
            torch.where(mask_h, logits_raw, torch.zeros_like(logits_raw)), cap=self.softcap
        )
        attn_64 = _safe_masked_softmax_fp64_torch(logits_64, mask_h, dim=-1)

        # Canonical-order FP64 message aggregation (weights sorted DESC, src_uid ASC!)
        msg_64 = torch.einsum("nhk,nhkd->nhd", attn_64, v_64).reshape(n_valid, self.d_model)
        if not bool(torch.isfinite(msg_64).all().item()):
            raise ValueError("Graph message aggregation overflowed finite IEEE FP64 range")
        has_nbr = nbr_valid_t.any(dim=-1, keepdim=True)
        # Normalize message smoothly only when neighbors exist (exact 0.0 when isolated!)
        msg_normed = _fp64_safe_rmsnorm(msg_64, self.msg_norm_weight).to(dtype=param_dtype)
        if not bool(torch.isfinite(msg_normed).all().item()):
            raise ValueError(
                f"Normalized graph message overflowed finite range of dtype {param_dtype}"
            )
        msg_clean = torch.where(has_nbr, msg_normed, torch.zeros_like(msg_normed))

        total_w = torch.sum(
            torch.where(nbr_valid_t, nbr_w_t, torch.zeros_like(nbr_w_t)), dim=-1, keepdim=True
        )
        degree_strength = torch.tanh(total_w).to(dtype=param_dtype)
        gate = (
            torch.sigmoid(self.gate_proj(torch.cat([h_norm_dst, msg_clean], dim=-1)))
            * has_nbr.to(dtype=param_dtype)
            * degree_strength
        )

        # Single-Zero additive residual projection (exact 0.000e+00 at init!)
        delta_c = self.w_out(gate * msg_clean).to(dtype=orig_dtype)
        if not bool(torch.isfinite(delta_c).all().item()):
            raise ValueError(
                f"Graph residual projection overflowed finite range of dtype {orig_dtype}"
            )
        out_c = x_dst_c + delta_c
        if not bool(torch.isfinite(out_c).all().item()):
            raise ValueError(
                f"Final graph residual sum overflowed finite range of dtype {orig_dtype}"
            )

        # Scatter active canonical outputs onto a clean zero tensor (padded rows = exact 0.0!)
        out = torch.zeros_like(query_states).index_put((canon_orig_idx,), out_c)
        out = attach_strict_ieee_fp32_backward_guard(out)

        if return_diagnostics:
            return out, MessagePasserDiagnostics(
                enabled=True,
                snapshot=snap,
                attention_weights_fp64=attn_64.detach(),
                active_edge_count=snap.n_active_edges,
            )
        return out
