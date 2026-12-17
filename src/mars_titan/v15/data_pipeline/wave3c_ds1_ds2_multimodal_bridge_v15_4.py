#!/usr/bin/env python3
"""Wave 3C Additive Companion: DS1/DS2 Multimodal & Intraday Bridge V15.4.

Clean additive companion to ``DS1_DS2_Sanitizer_V15.3`` and ``.v15b`` (`#970` / `#969`),
preserving 100% byte-immutability of both V15.3 and `.v15b` while implementing all four
audited Mode-A upgrades with strict ``NO SOBREINGENIES`` discipline:

  - **Pillar A1:** Exact ``bitpack_mask=True`` uint8 unpacker
    (``np.unpackbits(..., bitorder="little")``) unlocking all 6 clean Tier-(a)
    ``blocks/CRYPTO/*`` blocks (195/195 pre-2021 assets incl. 11 dead tokens) +
    market-scoped source provenance validator (``validate_source_names_market_scoped``)
    unconditionally banning all 7 newly audited Tier-(c) survivor/EVAL/non-PIT traps
    while allowing ``blocks/CRYPTO/intraday_{10tf,traj}_v2`` and ``quantmind_*_CN``.
  - **Pillar A2:** Unified ``sanitize_market_broadcast_overlay_session`` + Astra B10
    train-gradient support gate (``<= 17149``) packing Encyclopedia (330), Wave-2 (927),
    ALFRED PIT (52), Ken French (1926+), and 1m market-session RV/BV/JV/OFI/Kyle-lambda
    into zero-duplication ``[T, M_ctx]`` ``market_broadcast_fp32`` + tri-state ``era_i8``
    (``12,240x`` RAM savings vs naive ``[T, N, M_ctx]`` at ``N=15,300``) + ``HIST_0``
    preservation (``asset_ids >= 0``).
  - **Pillar A3:** Unified exact causal EWM ``compute_causal_multiscale_ohlcv_6tf``
    (``1d / 7d / O20 / 21d / 63d / 1y``) + ``O(N)`` streaming state (``<= 12 MiB`` @
    ``N=15,300``, exact ``0-ULP`` batch == streaming parity) + strict ``[T, H]``
    ``horizon_maturity_mask_u8`` (``exit_epoch_day <= eff_cap`` + ``H_O2O`` ``t+2``
    calendar binding) + unclipped IEEE FP64 ``cpu_eval_tape`` returns.
  - **Pillar A4:** Compact sanitized causal bridges to ``DenoisedCandleVisualSignalBridge``
    (sanitized ``o/h/l/c_clean`` + strict positive FP32 range) and
    ``CausalNarrativeMicrostructureFuser`` (CNINFO 4 unsigned statutory channels only).

Hard Runtime Invariants (Fail-Closed, Zero Bare Asserts, Zero Top-Level Torch):
  1. ZERO Mode B (``>= 19723``), ZERO EVAL (``> 18627``), ZERO Reserve (``13149..14609``),
     ZERO ``scaler_train.json``, ZERO ``np.ma.MaskedArray`` smuggling.
  2. Strict IEEE-754 ``FP32`` / ``FP64`` only (``0`` FP16 / BF16 / FP8 / complex / object).
  3. Exact ``0-ULP`` OFF parity (``enabled=False``) and exact ``0-ULP`` FM-8 partition
     isolation across closed canonical ``LEGAL_FM8_PARTITION_IDS``.
  4. Exact ``0-ULP`` prefix causality (``<= t``) on all rolling/streaming features.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, is_dataclass
from dataclasses import fields as dataclass_fields
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np

# ---------------------------------------------------------------------------
# Immutable Governance Seals, Constants & Canonical Registries
# ---------------------------------------------------------------------------

BRIDGE_VERSION: str = "DS1_DS2_MultimodalBridge_V15.4"

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1

MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 inclusive (DS1 Century floor)
DAY_NS: int = 86_400_000_000_000
MIN_VALID_TS_NS: int = MIN_VALID_EPOCH_DAY * DAY_NS
MAX_SEGMENT_GAP_DAYS: int = 30  # Hard causal reset across Reserve / >30d gaps
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-30 inclusive
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 inclusive (Discovery cap)
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 inclusive
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 inclusive
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 strictly sealed
CN_QUANTMIND_STATUTORY_START_EPOCH_DAY: int = 14610  # 2010-01-04 inclusive

# Closed canonical 9 FM-8 partition IDs: (MarketId << 4) | InstrumentType
FM8_US_SINGLE_STOCK: int = 17
FM8_US_CRSP_PORTFOLIO_1926: int = 18
FM8_US_INDEX_ETF_HEDGE: int = 22
FM8_US_INDEX_FUTURE_HEDGE: int = 23
FM8_CN_SINGLE_STOCK: int = 35
FM8_CN_INDEX_ETF_HEDGE: int = 38
FM8_CN_INDEX_FUTURE_HEDGE: int = 39
FM8_CRYPTO_SPOT: int = 52
FM8_CRYPTO_PERP: int = 53

LEGAL_FM8_PARTITION_IDS: frozenset[int] = frozenset(
    {
        FM8_US_SINGLE_STOCK,
        FM8_US_CRSP_PORTFOLIO_1926,
        FM8_US_INDEX_ETF_HEDGE,
        FM8_US_INDEX_FUTURE_HEDGE,
        FM8_CN_SINGLE_STOCK,
        FM8_CN_INDEX_ETF_HEDGE,
        FM8_CN_INDEX_FUTURE_HEDGE,
        FM8_CRYPTO_SPOT,
        FM8_CRYPTO_PERP,
    }
)
CRYPTO_FM8_PARTITION_IDS: frozenset[int] = frozenset({FM8_CRYPTO_SPOT, FM8_CRYPTO_PERP})
DS1_LEGACY_TO_CANONICAL_FM8: Mapping[int, int] = {
    101: FM8_US_SINGLE_STOCK,
    102: FM8_US_CRSP_PORTFOLIO_1926,
    201: FM8_CN_SINGLE_STOCK,
}

# Tri-state missingness encoding (honest NMAR, zero synthetic fabrication)
ERA_ABSENT: int = -1
ERA_MISSING: int = 0
ERA_FRESH: int = 1
VALID_TRISTATE_ERA: frozenset[int] = frozenset({ERA_ABSENT, ERA_MISSING, ERA_FRESH})

# Quality-flag constants (bit 12 bankruptcy/delisting MUST NEVER be masked out!)
QF_BIT_DECIMAL_SHIFT_QUARANTINED: int = 4
QF_BIT_UNADJUSTED_SPLIT_CANDIDATE: int = 10
QF_BIT_BANKRUPTCY_DELIST_PRESERVED: int = 12
QF_BIT_UNPHYSICAL_QUOTE_QUARANTINED: int = 15
BANKRUPTCY_DELIST_QF_BIT_MASK: int = 1 << QF_BIT_BANKRUPTCY_DELIST_PRESERVED
NONEXEC_CORRUPT_TARGET_QF_MASK: int = (
    (1 << QF_BIT_DECIMAL_SHIFT_QUARANTINED)
    | (1 << QF_BIT_UNADJUSTED_SPLIT_CANDIDATE)
    | (1 << QF_BIT_UNPHYSICAL_QUOTE_QUARANTINED)
)

# Canonical 6-timescale OHLCV grid (never conflates O20 <-> H_O2O or 1m <-> 1mo)
MULTISCALE_6TF_NAMES: tuple[str, ...] = ("1d", "7d", "O20", "21d", "63d", "1y")
MULTISCALE_6TF_EQUITY_WINDOWS: tuple[int, ...] = (1, 5, 20, 21, 63, 252)
MULTISCALE_6TF_CRYPTO_WINDOWS: tuple[int, ...] = (1, 7, 20, 21, 63, 365)
MULTISCALE_6TF_FEAT_NAMES: tuple[str, ...] = (
    "log_return",
    "realized_vol",
    "range_vol_pk_gk",
    "downside_semivar_ratio",
    "amihud_illiquidity",
    "trailing_drawdown",
    "efficiency_ratio",
    "bar_completeness_frac",
)
FORBIDDEN_AMBIGUOUS_HORIZON_TOKENS: frozenset[str] = frozenset(
    {"H_1M", "h_1m", "1M", "H_3M", "h_3m", "3M"}
)

# Canonical Tier-(a) CRYPTO block specifications (all 6 pass INV-85-R2 on 195/195 pre-2021)
CRYPTO_BLOCK_SPECS: Mapping[str, Mapping[str, Any]] = {
    "intraday_10tf_v2": {
        "feat_shape": (6, 16),
        "n_groups": 6,
        "group_width": 16,
        "bitpack_mask": True,
        "market_context": False,
    },
    "intraday_traj_v2": {
        "feat_shape": (12, 6),
        "n_groups": 12,
        "group_width": 6,
        "bitpack_mask": True,
        "market_context": False,
    },
    "crypto_asset_derivs_v14": {
        "feat_shape": (8,),
        "n_groups": 8,
        "group_width": 1,
        "bitpack_mask": True,
        "market_context": False,
    },
    "quant34_v2": {
        "feat_shape": (32,),
        "n_groups": 32,
        "group_width": 1,
        "bitpack_mask": True,
        "market_context": False,
    },
    "ta_stat_factor_v14": {
        "feat_shape": (67,),
        "n_groups": 67,
        "group_width": 1,
        "bitpack_mask": True,
        "market_context": False,
    },
    "crypto_context_v2": {
        "feat_shape": (48,),
        "n_groups": 48,
        "group_width": 1,
        "bitpack_mask": False,
        "market_context": True,
    },
}

# Canonical 4 unsigned CNINFO statutory channels (INV-85-R2 PASS: cov 0.893-0.985, AUC 0.513)
CN_STATUTORY_QM_CHANNELS: tuple[str, ...] = (
    "raw_qm_filing_8k_disclosure_intensity",
    "raw_qm_earnings_surprise_intensity",
    "raw_qm_mna_distress_intensity",
    "raw_qm_regulatory_policy_shock_intensity",
)
CN_BANNED_QM_CHANNELS: frozenset[str] = frozenset(
    {
        "raw_qm_earnings_surprise_signed",
        "z_qm_earnings_surprise_signed",
        "raw_qm_macro_central_bank_shock_signed",
        "z_qm_macro_central_bank_shock_signed",
        "raw_qm_regulatory_policy_shock_signed",
        "z_qm_regulatory_policy_shock_signed",
        "raw_qm_mna_distress_signed",
        "z_qm_mna_distress_signed",
        "raw_qm_sentiment_dispersion",
        "z_qm_sentiment_dispersion",
        "raw_qm_net_materiality_sentiment",
        "z_qm_net_materiality_sentiment",
        "raw_qm_decay_sentiment_1d",
        "z_qm_decay_sentiment_1d",
        "raw_qm_decay_sentiment_5d",
        "z_qm_decay_sentiment_5d",
        "raw_qm_decay_sentiment_21d",
        "z_qm_decay_sentiment_21d",
        "raw_qm_decay_attention_5d",
        "raw_qm_decay_attention_21d",
    }
)

# Preflight memory guard (prevents hostile np.broadcast_to((15000, 15000)) OOM attacks)
DEFAULT_MAX_PREFLIGHT_ELEMENTS: int = 32_000_000
US_UNIVERSE_ASSETS: int = 15300

# Forbidden low-precision dtype tokens
_FORBIDDEN_DTYPE_TOKENS: tuple[str, ...] = (
    "float16",
    "bfloat16",
    "float8",
    "f16",
    "bf16",
    "e4m3",
    "e5m2",
)
_VALID_MARKETS: frozenset[str] = frozenset({"US", "CN", "CRYPTO", "GLOBAL"})
_EXPECTED_MARKET_HIGH_NIBBLE: Mapping[str, int] = {"US": 1, "CN": 2, "CRYPTO": 3}
_CRYPTO_ONLY_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "blocks/crypto",
    "crypto_context_v2",
    "crypto_asset_derivs_v14",
    "quant34_v2",
    "ta_stat_factor_v14",
)
_FP32_MIN_POS_F64: float = float(np.finfo(np.float32).tiny)
_MAX_CONTAINER_DEPTH: int = 8
_EWM_DEN_FLOOR: float = 1e-100
_STRICT_HORIZON_ASCII_RE = re.compile(r"^[A-Za-z0-9_]+$")
_STRICT_FEATURE_ASCII_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Unconditionally banned source patterns (ALL markets, BEFORE any market exemption!)
_FP32_MAX_F64: float = float(np.finfo(np.float32).max)
_UNCONDITIONAL_BANNED_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train",
    "mode_b",
    "modeb",
    "holdout_2024",
    "lake_2024",
    "sector_taxonomy",
    "company_tickers",
    "fund_compact",
    "20sym",
    "funding_per_symbol",
    "binance_um_funding_per_symbol",
    # All 7 newly caught Tier-(c) traps from #969 audit:
    "per_asset_session_rescued",
    "rescued_fp32",
    "crypto_1m_causal_prefix",
    "crypto_binance_vision_1m_30m",
    "us_revised_proxy_macro_non_pit",
    "em_cn_buybacks_outcome",
    "vix1d",
    "bamlc0a0cm",
    "bamlh0a0hym2",
)
_LABEL_ONLY_BANNED_SUBSTRINGS: tuple[str, ...] = ("delisting_post_exit_sec_followups",)
_BANNED_EXACT_TOKENS: frozenset[str] = frozenset({"amex", "gics", "sic"})
_INTRADAY_V2_SUBSTRINGS: tuple[str, ...] = ("intraday_10tf_v2", "intraday_traj_v2")
_CRYPTO_BLOCK_EXEMPT_FULL_RE = re.compile(
    r"^(?:[a-z0-9_.-]+/)*blocks/crypto/intraday_(?:10tf|traj)_v2(?:/[a-z0-9_.-]+)?$"
)
_CN_QUANTMIND_EXEMPT_FULL_RE = re.compile(
    r"^(?:(?:[a-z0-9_.-]+/)*quantmind_v15_dual_mask_csr_cn(?:\.parquet)?|"
    r"cninfo_statutory_4ch_inv85_verified)$"
)


# ---------------------------------------------------------------------------
# Explicit Fail-Closed Typed Exceptions (ZERO Bare Asserts)
# ---------------------------------------------------------------------------


class BridgeSealBreachError(ValueError):
    """Raised pre-materialization on Mode-B, EVAL, Reserve, PIT, FM-8, or source breach."""


class BridgeContractError(ValueError):
    """Raised on precision (#1934), MaskedArray, bitpack, shape, or memory budget breach."""


# ---------------------------------------------------------------------------
# Pre-Materialization Validation & Exact FP64 Numerical Primitives
# ---------------------------------------------------------------------------


def iso_date_to_epoch_day(iso_str: str) -> int:
    """Convert YYYY-MM-DD ISO string to integer UTC days since 1970-01-01."""
    if type(iso_str) is not str:
        raise BridgeContractError(f"iso_str must be str, got {type(iso_str).__name__}")
    raw = iso_str.strip()
    if len(raw) < 10:
        raise BridgeContractError(f"Invalid ISO date string: {iso_str!r}")
    d = date.fromisoformat(raw[:10])
    return int((d - date(1970, 1, 1)).days)


def _normalize_closed_input_tree(
    obj: Any,
    name: str,
    *,
    mode: str,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
    _depth: int = 0,
    _count: list[int] | None = None,
) -> Any:
    """Validate & normalize numeric/mask inputs via a CLOSED concrete-type allowlist.

    Permits ONLY exact ``np.ndarray`` (never ``MaskedArray`` or subclasses), exact ``list`` /
    ``tuple`` (never ``UserList``, ``list`` subclasses, ``Sequence`` wrappers with ``__array__``
    / ``__array_interface__`` / ``__array_struct__`` / ``__buffer__``, ``deque``, ``memoryview``,
    ``bytearray``, ``array.array``, or ``ctypes``), and exact allowed scalar leaves, while
    enforcing pre-materialization leaf-cardinality preflight BEFORE ``np.asarray`` with zero
    temporary container copies and bounded DAG memoization (anti-aliasing DoS guard).
    """
    cnt = [0] if _count is None else _count
    memo: dict[int, tuple[int, int]] = {}
    memo_cap = 4096

    def _walk(node: Any, depth: int) -> tuple[int, int]:
        if isinstance(node, np.ma.MaskedArray):
            raise BridgeSealBreachError(
                f"MASKED_ARRAY_FORBIDDEN[{name}]: np.ma.MaskedArray is forbidden because "
                "masked entries can smuggle sealed Reserve/EVAL/Mode-B values"
            )
        if isinstance(node, memoryview):
            raise BridgeSealBreachError(
                f"MEMORYVIEW_FORBIDDEN[{name}]: memoryview is forbidden because it can strip "
                "MaskedArray seals or wrap forbidden dtypes"
            )

        t_node = type(node)
        if t_node in (list, tuple, np.ndarray):
            cached = memo.get(id(node))
            if cached is not None:
                sub_count, sub_h = cached
                if depth + sub_h > _MAX_CONTAINER_DEPTH:
                    raise BridgeContractError(
                        f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                    )
                cnt[0] += sub_count
                if cnt[0] > max_elements:
                    raise BridgeContractError(
                        f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: "
                        f"({cnt[0]:,} > {max_elements:,})"
                    )
                return sub_count, sub_h

        if t_node is np.ndarray:
            n_el = int(math.prod(node.shape)) if node.ndim > 0 else 1
            cnt[0] += n_el
            if cnt[0] > max_elements:
                raise BridgeContractError(
                    f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: ({cnt[0]:,} > {max_elements:,})"
                )
            if node.dtype == np.dtype(object):
                if depth >= _MAX_CONTAINER_DEPTH:
                    raise BridgeContractError(
                        f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                    )
                # Inspect small object arrays so nested MaskedArray/bool still reports exact cause
                for elem in node.flat:
                    _walk(elem, depth + 1)
                raise BridgeContractError(
                    f"OBJECT_ARRAY_FORBIDDEN[{name}]: object ndarray is forbidden"
                )
            if mode == "float":
                if node.dtype.kind == "b":
                    raise BridgeContractError(
                        f"BOOL_DISGUISED_AS_FLOAT[{name}]: boolean ndarray leaf forbidden"
                    )
                dt_name = str(node.dtype.name).lower()
                for tok in _FORBIDDEN_DTYPE_TOKENS:
                    if tok in dt_name:
                        raise BridgeContractError(
                            f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {node.dtype}; "
                            "strict FP32/FP64 only"
                        )
                if node.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                    raise BridgeContractError(
                        f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: got leaf dtype={node.dtype}"
                    )
            elif mode == "int":
                if node.dtype.kind == "b":
                    raise BridgeContractError(
                        f"BOOL_DISGUISED_AS_INT[{name}]: boolean ndarray leaf forbidden"
                    )
                if node.dtype.kind not in ("i", "u"):
                    raise BridgeContractError(
                        f"INTEGER_ARRAY_REQUIRED[{name}]: got leaf dtype={node.dtype}"
                    )
            elif mode == "bool":
                if node.dtype not in (np.dtype(np.bool_), np.dtype(np.uint8)):
                    raise BridgeContractError(
                        f"STRICT_BOOL_MASK_REQUIRED[{name}]: expected bool/{{0,1}} uint8, "
                        f"got {node.dtype}"
                    )
            elif mode != "mask":
                raise BridgeContractError(f"Unknown validation mode={mode!r}")
            if len(memo) < memo_cap:
                memo[id(node)] = (n_el, 0)
            return n_el, 0

        if t_node in (list, tuple):
            if depth >= _MAX_CONTAINER_DEPTH:
                raise BridgeContractError(
                    f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                )
            if len(node) > max_elements:
                raise BridgeContractError(
                    f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: "
                    f"container length ({len(node):,} > {max_elements:,})"
                )
            sub_count = 0
            max_child_h = 0
            for elem in node:
                c, h = _walk(elem, depth + 1)
                sub_count += c
                max_child_h = max(max_child_h, h)
            sub_h = 1 + max_child_h
            if len(memo) < memo_cap:
                memo[id(node)] = (sub_count, sub_h)
            return sub_count, sub_h

        # Exact scalar leaves only (NO custom subclasses, NO buffer/array protocol wrappers!)
        cnt[0] += 1
        if cnt[0] > max_elements:
            raise BridgeContractError(
                f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: ({cnt[0]:,} > {max_elements:,})"
            )
        if mode == "float":
            if t_node in (bool, np.bool_):
                raise BridgeContractError(
                    f"BOOL_DISGUISED_AS_FLOAT[{name}]: boolean element forbidden"
                )
            if t_node in (float, np.float32, np.float64):
                return 1, 0
            if isinstance(node, np.generic):
                dt = np.dtype(t_node)
                dt_name = str(dt.name).lower()
                for tok in _FORBIDDEN_DTYPE_TOKENS:
                    if tok in dt_name:
                        raise BridgeContractError(
                            f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {dt}; "
                            "strict FP32/FP64 only"
                        )
                raise BridgeContractError(
                    f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: got scalar dtype={dt}"
                )
            raise BridgeContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} not in closed allowlist"
            )

        if mode == "int":
            if t_node in (bool, np.bool_):
                raise BridgeContractError(
                    f"BOOL_DISGUISED_AS_INT[{name}]: boolean element forbidden"
                )
            if t_node is int or (isinstance(node, np.integer) and t_node is not np.bool_):
                return 1, 0
            raise BridgeContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} not in closed int allowlist"
            )

        if mode in ("bool", "mask"):
            if t_node in (bool, np.bool_, np.uint8):
                return 1, 0
            raise BridgeContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} "
                "not in closed mask allowlist"
            )
        raise BridgeContractError(f"Unknown validation mode={mode!r}")

    _walk(obj, _depth)
    return obj


def _require_strict_bool(val: Any, name: str) -> bool:
    """Accept only exact Python ``bool`` or ``np.bool_``."""
    if type(val) in (bool, np.bool_):
        return bool(val)
    raise BridgeContractError(f"{name} must be a strict bool, got {type(val).__name__}")


def _require_strict_int(val: Any, name: str) -> int:
    """Accept only exact integer scalars (rejecting ``bool``, float, complex, str, subclasses)."""
    if type(val) in (bool, np.bool_) or not (type(val) is int or isinstance(val, np.integer)):
        raise BridgeContractError(f"{name} must be an integer scalar, got {type(val).__name__}")
    out = int(val)
    if out < INT64_MIN or out > INT64_MAX:
        raise BridgeSealBreachError(f"INT64_RANGE_EXCEEDED[{name}]: {out}")
    return out


def _check_preflight_budget(
    arr: np.ndarray,
    name: str,
    *,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
) -> None:
    """Check element count BEFORE any copy/cast to stop broadcast-strided OOM traps."""
    n_elem = int(math.prod(arr.shape)) if arr.ndim > 0 else 1
    if n_elem > max_elements:
        raise BridgeContractError(
            f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: shape={arr.shape} "
            f"({n_elem:,} > {max_elements:,})"
        )


def _as_strict_ieee_float_array(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    min_ndim: int | None = None,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
) -> np.ndarray:
    """Validate strictly IEEE-754 ``float32`` or ``float64`` array pre-materialization (#1934)."""
    clean = _normalize_closed_input_tree(raw, name, mode="float", max_elements=max_elements)
    arr = clean if type(clean) is np.ndarray else np.asarray(clean)
    dt_name = str(arr.dtype.name).lower()
    for tok in _FORBIDDEN_DTYPE_TOKENS:
        if tok in dt_name:
            raise BridgeContractError(
                f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {arr.dtype}; strict FP32/FP64 only"
            )
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise BridgeContractError(f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: got dtype={arr.dtype}")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise BridgeContractError(
            f"INVALID_NDIM[{name}]: expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    if min_ndim is not None and arr.ndim < min_ndim:
        raise BridgeContractError(
            f"INVALID_NDIM[{name}]: expected ndim>={min_ndim}, got shape={arr.shape}"
        )
    _check_preflight_budget(arr, name, max_elements=max_elements)
    return arr


def _as_strict_int_array(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
) -> np.ndarray:
    """Validate signed/unsigned integer array pre-materialization (closed allowlist)."""
    clean = _normalize_closed_input_tree(raw, name, mode="int", max_elements=max_elements)
    arr = clean if type(clean) is np.ndarray else np.asarray(clean)
    if arr.dtype.kind not in ("i", "u"):
        raise BridgeContractError(f"INTEGER_ARRAY_REQUIRED[{name}]: got dtype={arr.dtype}")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise BridgeContractError(
            f"INVALID_NDIM[{name}]: expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    if expected_shape is not None and tuple(arr.shape) != expected_shape:
        raise BridgeContractError(
            f"SHAPE_MISMATCH[{name}]: expected {expected_shape}, got {arr.shape}"
        )
    _check_preflight_budget(arr, name, max_elements=max_elements)
    if arr.dtype.kind == "u" and arr.size > 0 and int(arr.max()) > INT64_MAX:
        raise BridgeSealBreachError(f"UINT64_OVERFLOW_INT64[{name}]")
    return arr.astype(np.int64, copy=False)


def _as_strict_bool_array(
    raw: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
) -> np.ndarray:
    """Validate strict boolean mask (closed allowlist: ``bool`` or ``uint8`` in ``{0, 1}``)."""
    clean = _normalize_closed_input_tree(raw, name, mode="bool", max_elements=max_elements)
    arr = clean if type(clean) is np.ndarray else np.asarray(clean)
    if expected_shape is not None and tuple(arr.shape) != expected_shape:
        raise BridgeContractError(
            f"MASK_SHAPE_MISMATCH[{name}]: expected {expected_shape}, got {arr.shape}"
        )
    _check_preflight_budget(arr, name, max_elements=max_elements)
    if arr.dtype == np.bool_:
        return arr
    if arr.dtype == np.uint8:
        if arr.size > 0 and int(arr.max()) > 1:
            raise BridgeContractError(
                f"NON_BINARY_UINT8_MASK[{name}]: max={int(arr.max())} > 1 "
                "(likely bitpack_mask=True passed without unpack_bitpacked_block_mask!)"
            )
        return arr.astype(np.bool_, copy=False)
    raise BridgeContractError(
        f"STRICT_BOOL_MASK_REQUIRED[{name}]: expected bool or {{0,1}} uint8, got {arr.dtype}"
    )


def _validate_strict_ts_ns_scalar(
    ts_val: Any,
    name: str,
    *,
    require_positive: bool = True,
) -> int:
    """Reject NaT (``INT64_MIN``), ``0``, pre-1926, and non-positive modern timestamps."""
    v = _require_strict_int(ts_val, name)
    if v == INT64_MIN or v == 0 or v < MIN_VALID_TS_NS or (require_positive and v <= 0):
        raise BridgeSealBreachError(f"NAT_OR_NONPOSITIVE_TIMESTAMP_FORBIDDEN[{name}]: ts_ns={v}")
    return v


def _validate_strict_ts_ns_array(
    raw: Any,
    name: str,
    *,
    expected_shape: tuple[int, ...] | None = None,
    require_positive: bool = True,
) -> np.ndarray:
    """Reject ``MaskedArray``, bool leaves, NaT, ``0``, invalid clocks, and Reserve timestamps."""
    arr = _as_strict_int_array(raw, name, expected_shape=expected_shape)
    if arr.size > 0:
        bad = (arr == INT64_MIN) | (arr == 0) | (arr < MIN_VALID_TS_NS)
        if require_positive:
            bad = bad | (arr <= 0)
        if bool(np.any(bad)):
            bad_v = int(arr[bad][0])
            raise BridgeSealBreachError(
                f"NAT_OR_NONPOSITIVE_TIMESTAMP_FORBIDDEN[{name}]: ts_ns={bad_v}"
            )
        ts_days = arr // DAY_NS
        in_res = (ts_days >= RESERVE_START_EPOCH_DAY) & (ts_days <= RESERVE_END_EPOCH_DAY)
        if bool(np.any(in_res)):
            bad_v = int(arr[in_res][0])
            raise BridgeSealBreachError(
                f"RESERVE_TIMESTAMP[{name}]: ts_ns={bad_v} (day={bad_v // DAY_NS}) in sealed "
                f"Reserve [{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
            )
        in_mode_b = ts_days >= MODE_B_EPOCH_DAY
        if bool(np.any(in_mode_b)):
            bad_v = int(arr[in_mode_b][0])
            raise BridgeSealBreachError(
                f"MODE_B_TIMESTAMP[{name}]: ts_ns={bad_v} (day={bad_v // DAY_NS}) >= "
                f"MODE_B_EPOCH_DAY ({MODE_B_EPOCH_DAY})"
            )
    return arr


def _validate_decision_ts_aligned_1d(
    dec_ts_raw: Any,
    days: np.ndarray,
    label: str = "decision_ts_ns",
) -> np.ndarray:
    """Validate 1-D nanosecond decision clocks and bind each row to its declared UTC epoch day."""
    dec_ts = _validate_strict_ts_ns_array(
        dec_ts_raw,
        label,
        expected_shape=days.shape,
        require_positive=False,
    )
    if dec_ts.size > 0:
        if bool(np.any((days >= 1) & (dec_ts <= 0))):
            bad_i = int(np.flatnonzero((days >= 1) & (dec_ts <= 0))[0])
            raise BridgeSealBreachError(
                f"INVALID_MODERN_CLOCK[{label}]: day={int(days[bad_i])} ts_ns={int(dec_ts[bad_i])}"
            )
        ts_days = dec_ts // DAY_NS
        mismatch = ts_days != days
        if bool(np.any(mismatch)):
            bad_i = int(np.flatnonzero(mismatch)[0])
            raise BridgeSealBreachError(
                f"DECISION_SESSION_MISMATCH[{label}]: row={bad_i} "
                f"ts_day={int(ts_days[bad_i])} != declared_day={int(days[bad_i])}"
            )
    return dec_ts


def validate_epoch_day_scalar(
    day_val: Any,
    *,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    label: str = "epoch_day",
) -> int:
    """Fail-closed validation of a single epoch day against Mode-B, EVAL, NaT & Reserve seals."""
    d = _require_strict_int(day_val, label)
    cap = _require_strict_int(max_allowed_epoch_day, "max_allowed_epoch_day")
    en_disc = _require_strict_bool(enforce_discovery_seal, "enforce_discovery_seal")
    no_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    if not en_disc or not no_res:
        raise BridgeSealBreachError(
            "DISCOVERY_SEALS_REQUIRED: enforce_discovery_seal and forbid_reserve must both be True"
        )
    if cap >= MODE_B_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"MODE_B_CAP_FORBIDDEN: max_allowed_epoch_day={cap} >= {MODE_B_EPOCH_DAY}"
        )
    if cap > DEV_END_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"DISCOVERY_CAP_FORBIDDEN: max_allowed_epoch_day={cap} > {DEV_END_EPOCH_DAY}"
        )
    if d == INT64_MIN or d < MIN_VALID_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"INVALID_EPOCH_DAY_BELOW_1926_OR_NAT[{label}]: {d} < {MIN_VALID_EPOCH_DAY}"
        )
    if d >= MODE_B_EPOCH_DAY:
        raise BridgeSealBreachError(f"MODE_B_SEAL_BREACH[{label}]: {d} >= {MODE_B_EPOCH_DAY}")
    if d > cap:
        raise BridgeSealBreachError(f"DISCOVERY_SEAL_BREACH[{label}]: {d} > {cap}")
    if RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"RESERVE_2006_2009_BREACH[{label}]: {d} in "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    return d


def validate_epoch_days_1d(
    epoch_days: Any,
    *,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    require_strictly_increasing: bool = True,
    label: str = "epoch_days",
) -> np.ndarray:
    """Fail-closed validation of 1-D integer epoch days BEFORE any downstream processing."""
    cap = _require_strict_int(max_allowed_epoch_day, "max_allowed_epoch_day")
    en_disc = _require_strict_bool(enforce_discovery_seal, "enforce_discovery_seal")
    no_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    req_mono = _require_strict_bool(require_strictly_increasing, "require_strictly_increasing")
    if not en_disc or not no_res:
        raise BridgeSealBreachError(
            "DISCOVERY_SEALS_REQUIRED: enforce_discovery_seal and forbid_reserve must both be True"
        )
    if cap >= MODE_B_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"MODE_B_CAP_FORBIDDEN: max_allowed_epoch_day={cap} >= {MODE_B_EPOCH_DAY}"
        )
    if cap > DEV_END_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"DISCOVERY_CAP_FORBIDDEN: max_allowed_epoch_day={cap} > {DEV_END_EPOCH_DAY}"
        )
    days = _as_strict_int_array(epoch_days, label, expected_ndim=1)
    if days.size == 0:
        raise BridgeSealBreachError(f"EMPTY_EPOCH_DAYS[{label}]: size must be >= 1")
    min_d = int(days.min())
    if min_d == INT64_MIN or min_d < MIN_VALID_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"INVALID_EPOCH_DAY_BELOW_1926_OR_NAT[{label}]: min={min_d} < {MIN_VALID_EPOCH_DAY}"
        )
    if req_mono and days.size > 1 and bool(np.any(np.diff(days) <= 0)):
        raise BridgeSealBreachError(f"NON_MONOTONIC_EPOCH_DAYS[{label}]")
    max_d = int(days.max())
    if max_d >= MODE_B_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"MODE_B_SEAL_BREACH[{label}]: max={max_d} >= {MODE_B_EPOCH_DAY}"
        )
    if max_d > cap:
        raise BridgeSealBreachError(f"DISCOVERY_SEAL_BREACH[{label}]: max={max_d} > {cap}")
    in_res = (days >= RESERVE_START_EPOCH_DAY) & (days <= RESERVE_END_EPOCH_DAY)
    if bool(np.any(in_res)):
        bad = int(days[in_res][0])
        raise BridgeSealBreachError(
            f"RESERVE_2006_2009_BREACH[{label}]: day={bad} in "
            f"[{RESERVE_START_EPOCH_DAY}, {RESERVE_END_EPOCH_DAY}]"
        )
    return days


def map_ds1_legacy_fm8_to_canonical(pid: Any) -> int:
    """Map DS1 legacy partition codes (101/102/201) to closed canonical FM-8 IDs (17/18/35)."""
    p = _require_strict_int(pid, "fm8_partition_id")
    if p in LEGAL_FM8_PARTITION_IDS:
        return p
    if p in DS1_LEGACY_TO_CANONICAL_FM8:
        return int(DS1_LEGACY_TO_CANONICAL_FM8[p])
    raise BridgeSealBreachError(
        f"ILLEGAL_FM8_PARTITION_ID: {p} not in canonical {sorted(LEGAL_FM8_PARTITION_IDS)}"
    )


def validate_fm8_partition_ids_1d(
    fm8_partition_ids: Any,
    expected_len: int,
    *,
    allowed_ids: frozenset[int] = LEGAL_FM8_PARTITION_IDS,
    label: str = "fm8_partition_ids",
) -> np.ndarray:
    """Validate 1-D FM-8 partition IDs against closed canonical ``LEGAL_FM8_PARTITION_IDS``."""
    arr = _as_strict_int_array(fm8_partition_ids, label, expected_shape=(expected_len,))
    if arr.size > 0:
        uniq = {int(v) for v in np.unique(arr)}
        illegal = uniq - set(allowed_ids)
        if illegal:
            raise BridgeSealBreachError(
                f"ILLEGAL_FM8_PARTITION_IDS[{label}]: {sorted(illegal)} not in "
                f"{sorted(allowed_ids)}"
            )
    return arr


def _inv_norm_cdf_fp64(p: np.ndarray) -> np.ndarray:
    """Vectorized Acklam rational approximation to ``Phi^{-1}(p)`` in IEEE FP64 (< 1.15e-9 err)."""
    p64 = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low = 0.02425
    p_high = 1.0 - p_low
    out = np.zeros_like(p64, dtype=np.float64)

    lo = p64 < p_low
    hi = p64 > p_high
    mid = (~lo) & (~hi)

    if bool(np.any(lo)):
        q = np.sqrt(-2.0 * np.log(p64[lo]))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        out[lo] = num / den
    if bool(np.any(mid)):
        q = p64[mid] - 0.5
        r = q * q
        num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        out[mid] = num / den
    if bool(np.any(hi)):
        q = np.sqrt(-2.0 * np.log(1.0 - p64[hi]))
        num = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5])
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        out[hi] = num / den
    return out


def blom_normal_scores_1d_fm8(
    values: Any,
    valid_mask: Any,
    fm8_partition_ids: Any,
    *,
    preserve_inactive_values: Any | None = None,
) -> np.ndarray:
    """Compute exact FP64 -> FP32 cross-sectional Blom scores with 0-ULP FM-8 isolation.

    Perturbing any asset in FM-8 partition A produces exact 0-ULP change in partition B.
    Invalid or non-finite entries are strictly excluded from tie-averaged ranks and receive
    ``+0.0f`` (or exact bit-preserved ``preserve_inactive_values`` when supplied).
    """
    vals = _as_strict_ieee_float_array(values, "values", expected_ndim=1)
    n = int(vals.shape[0])
    vm = _as_strict_bool_array(valid_mask, "valid_mask", expected_shape=(n,))
    pids = validate_fm8_partition_ids_1d(fm8_partition_ids, n, label="fm8_partition_ids")

    out = np.zeros((n,), dtype=np.float32)
    if preserve_inactive_values is not None:
        piv = _as_strict_ieee_float_array(
            preserve_inactive_values, "preserve_inactive_values", expected_ndim=1
        )
        if int(piv.shape[0]) != n:
            raise BridgeContractError(
                f"SHAPE_MISMATCH[preserve_inactive_values]: expected ({n},), got {piv.shape}"
            )
        inv_src = piv.astype(np.float32, copy=False)
        inactive = ~vm
        out[inactive] = inv_src[inactive]
    if n == 0:
        return out

    v64 = vals.astype(np.float64, copy=False)
    eff_valid = vm & np.isfinite(v64)
    if not bool(np.any(eff_valid)):
        return out

    for pid in np.unique(pids[eff_valid]):
        idx = np.flatnonzero(eff_valid & (pids == pid))
        m = int(idx.size)
        if m <= 1:
            out[idx] = np.float32(0.0)
            continue
        sub = v64[idx]
        order = np.argsort(sub, kind="mergesort")
        s_sorted = sub[order]
        # Exact mid-ranks for ties in FP64 (coalescing 1e-12 relative ULP drift)
        ranks_sorted = np.empty((m,), dtype=np.float64)
        i = 0
        while i < m:
            j = i + 1
            ref_v = float(s_sorted[i])
            tol_v = 1e-12 * max(1.0, abs(ref_v))
            while j < m and abs(float(s_sorted[j]) - ref_v) <= tol_v:
                j += 1
            mid_rank = 0.5 * (float(i + 1) + float(j))
            ranks_sorted[i:j] = mid_rank
            i = j
        u = (ranks_sorted - 0.375) / (float(m) + 0.25)
        z_sorted = _inv_norm_cdf_fp64(u)
        z_out = np.empty((m,), dtype=np.float64)
        z_out[order] = z_sorted
        out[idx] = z_out.astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# PILLAR A1: Market-Scoped Source Provenance Validator & CRYPTO Bitpack Unpacker
# ---------------------------------------------------------------------------


def _canonicalize_feature_name(raw_s: Any, label: str) -> str:
    """Canonicalize feature/channel IDs via iterative NFKC + URL decode + strict ASCII grammar."""
    if type(raw_s) is not str:
        raise BridgeContractError(f"{label} entries must be str, got {type(raw_s).__name__}")
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in raw_s):
        raise BridgeSealBreachError(f"INVALID_FEATURE_IDENTIFIER[{label}]: {raw_s!r}")
    decoded = unicodedata.normalize("NFKC", raw_s)
    if not decoded.strip():
        raise BridgeContractError(f"EMPTY_FEATURE_NAME[{label}]: identifier must be non-empty")
    if any(unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in decoded):
        raise BridgeSealBreachError(f"INVALID_FEATURE_IDENTIFIER[{label}]: {raw_s!r}")
    for _ in range(8):
        try:
            unq = unquote(decoded, errors="strict")
        except UnicodeDecodeError as exc:
            raise BridgeSealBreachError(f"INVALID_UTF8_URL_ESCAPE[{label}]: {raw_s!r}") from exc
        nxt = unicodedata.normalize("NFKC", unq)
        if any(unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in nxt):
            raise BridgeSealBreachError(f"INVALID_FEATURE_IDENTIFIER[{label}]: {raw_s!r}")
        if not nxt.strip():
            raise BridgeContractError(f"EMPTY_FEATURE_NAME[{label}]: identifier must be non-empty")
        if nxt == decoded:
            break
        decoded = nxt
    try:
        probe = unicodedata.normalize("NFKC", unquote(decoded, errors="strict"))
    except UnicodeDecodeError as exc:
        raise BridgeSealBreachError(f"INVALID_UTF8_URL_ESCAPE[{label}]: {raw_s!r}") from exc
    if probe != decoded or "%" in decoded:
        raise BridgeSealBreachError(f"URL_ENCODING_UNSTABLE_OR_RESIDUAL_PCT[{label}]: {raw_s!r}")
    canon = decoded.strip()
    if _STRICT_FEATURE_ASCII_RE.fullmatch(canon) is None:
        raise BridgeSealBreachError(
            f"INVALID_FEATURE_IDENTIFIER[{label}]: non-ASCII/homograph/whitespace in {raw_s!r}"
        )
    return canon


def validate_source_names_market_scoped(
    source_names: Sequence[str | Path],
    *,
    market: str | None = None,
    allow_label_only: bool = False,
) -> tuple[str, ...]:
    """Fail-closed market-scoped provenance validator unlocking CRYPTO 6-blocks & CNINFO CN.

    Unconditionally rejects ``scaler_train``, Mode-B, path traversal (``..`` / ``%2e`` /
    null bytes), banned provenance tokens (``amex``, ``gics``, ``sic``), and ALL 7 newly
    audited Tier-(c) traps from ``#969``. Allows ``blocks/CRYPTO/intraday_{10tf,traj}_v2``
    strictly for ``market='CRYPTO'`` and ``quantmind_v15_dual_mask_csr_CN`` strictly for
    ``market='CN'``.
    """
    if isinstance(source_names, (str, bytes, Path)):
        raise BridgeContractError(
            "source_names must be a sequence of str/Path, not a scalar str/bytes/Path"
        )
    allow_lbl = _require_strict_bool(allow_label_only, "allow_label_only")
    mkt_norm: str | None = None
    if market is not None:
        if type(market) is not str:
            raise BridgeContractError(f"market must be str or None, got {type(market).__name__}")
        mkt_norm = market.strip().upper()
        if mkt_norm not in _VALID_MARKETS:
            raise BridgeContractError(
                f"UNKNOWN_MARKET: {market!r}; expected one of {sorted(_VALID_MARKETS)}"
            )

    raw_items = list(source_names)
    if not raw_items:
        raise BridgeSealBreachError("SOURCE_PROVENANCE_MISSING: source_names must be non-empty")

    cleaned: list[str] = []
    for item in raw_items:
        if isinstance(item, Path):
            raw_s = str(item)
        elif type(item) is str:
            raw_s = item
        else:
            raise BridgeContractError(
                f"source_names entries must be str/Path, got {type(item).__name__}"
            )
        if any(unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in raw_s):
            raise BridgeSealBreachError(f"INVALID_SOURCE_IDENTIFIER: {raw_s!r}")
        decoded = unicodedata.normalize("NFKC", raw_s)
        if not decoded.strip() or any(
            unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in decoded
        ):
            raise BridgeSealBreachError(f"INVALID_SOURCE_IDENTIFIER: {raw_s!r}")

        # Decode URL-encoding & canonicalize NFKC + control/mark/blank checks AFTER EVERY pass!
        for _ in range(8):
            try:
                unq = unquote(decoded, errors="strict")
            except UnicodeDecodeError as exc:
                raise BridgeSealBreachError(f"INVALID_UTF8_URL_ESCAPE: {raw_s!r}") from exc
            nxt = unicodedata.normalize("NFKC", unq)
            if not nxt.strip() or any(
                unicodedata.category(ch) in {"Cc", "Cf", "Mn", "Mc", "Me"} for ch in nxt
            ):
                raise BridgeSealBreachError(f"INVALID_SOURCE_IDENTIFIER: {raw_s!r}")
            if nxt == decoded:
                break
            decoded = nxt
        try:
            probe = unicodedata.normalize("NFKC", unquote(decoded, errors="strict"))
        except UnicodeDecodeError as exc:
            raise BridgeSealBreachError(f"INVALID_UTF8_URL_ESCAPE: {raw_s!r}") from exc
        if probe != decoded or "%" in decoded:
            raise BridgeSealBreachError(f"URL_ENCODING_UNSTABLE_OR_RESIDUAL_PCT: {raw_s!r}")
        canonical_s = decoded.strip()
        if any(not ch.isascii() or ch.isspace() for ch in canonical_s):
            raise BridgeSealBreachError(
                f"INVALID_SOURCE_IDENTIFIER: non-ASCII/homograph/whitespace in {raw_s!r}"
            )
        raw_slash = canonical_s.replace("\\", "/").lower()
        raw_parts = raw_slash.split("/")
        if any(seg == ".." for seg in raw_parts) or ".." in raw_slash:
            raise BridgeSealBreachError(f"PATH_TRAVERSAL_FORBIDDEN: {raw_s!r}")
        # Collapse empty ('//') and current-dir ('/./', '/%2e/') segments to kill path aliases!
        path_parts = [seg for seg in raw_parts if seg and seg != "."]
        if not path_parts:
            raise BridgeSealBreachError(f"INVALID_SOURCE_IDENTIFIER: {raw_s!r}")
        slash_path = "/".join(path_parts)

        norm = _TOKEN_SPLIT_RE.sub("_", slash_path).strip("_")
        tokens = {t for t in _TOKEN_SPLIT_RE.split(slash_path) if t}

        # 1. Unconditional bans (ALL markets, BEFORE any exemption!)
        for sub in _UNCONDITIONAL_BANNED_SUBSTRINGS:
            if sub in slash_path or sub in norm:
                raise BridgeSealBreachError(
                    f"BANNED_TIER_C_SOURCE_REJECTED: {raw_s!r} matched {sub!r}"
                )
        if not allow_lbl:
            for sub in _LABEL_ONLY_BANNED_SUBSTRINGS:
                if sub in slash_path or sub in norm:
                    raise BridgeSealBreachError(
                        f"LABEL_ONLY_SOURCE_REJECTED_AS_FEATURE: {raw_s!r} matched {sub!r}"
                    )
        bad_tok = tokens & _BANNED_EXACT_TOKENS
        if bad_tok:
            raise BridgeSealBreachError(
                f"BANNED_SOURCE_TOKEN_REJECTED: {raw_s!r} matched {sorted(bad_tok)}"
            )

        # 2. Anchored market-scoped intraday_10tf_v2 / intraday_traj_v2 rule
        if any(sub in slash_path or sub in norm for sub in _INTRADAY_V2_SUBSTRINGS):
            crypto_ok = (
                mkt_norm == "CRYPTO"
                and slash_path.count("intraday_") == 1
                and not (tokens & {"us", "cn"})
                and bool(_CRYPTO_BLOCK_EXEMPT_FULL_RE.fullmatch(slash_path))
            )
            if not crypto_ok:
                raise BridgeSealBreachError(
                    f"QUARANTINED_INTRADAY_V2_SOURCE: {raw_s!r} forbidden for market={mkt_norm!r} "
                    "(only canonical blocks/CRYPTO/intraday_{10tf,traj}_v2 allowed under CRYPTO)"
                )

        # 3. Market-scoped isolation for ALL CRYPTO-only blocks (prevents US/CN cross-smuggling)
        if any(sub in slash_path or sub in norm for sub in _CRYPTO_ONLY_SOURCE_SUBSTRINGS) and (
            mkt_norm != "CRYPTO" or bool(tokens & {"us", "cn"})
        ):
            raise BridgeSealBreachError(
                f"CROSS_MARKET_CRYPTO_SOURCE_FORBIDDEN: {raw_s!r} forbidden for market={mkt_norm!r}"
            )

        # 4. Anchored market-scoped quantmind & CNINFO rule (ONLY canonical CN 4ch under CN!)
        if (
            "quantmind" in slash_path
            or "quantmind" in norm
            or "cninfo" in slash_path
            or "cninfo" in norm
        ):
            cn_ok = (
                mkt_norm == "CN"
                and slash_path.count("quantmind") <= 1
                and not (tokens & {"us", "crypto"})
                and bool(_CN_QUANTMIND_EXEMPT_FULL_RE.fullmatch(slash_path))
            )
            if not cn_ok:
                raise BridgeSealBreachError(
                    f"QUARANTINED_QUANTMIND_SOURCE: {raw_s!r} forbidden for market={mkt_norm!r} "
                    "(only canonical CN statutory quantmind/cninfo allowed under market='CN')"
                )

        cleaned.append(canonical_s)
    return tuple(cleaned)


def unpack_bitpacked_block_mask(
    raw_mask: Any,
    *,
    n_groups: int,
    group_width: int = 1,
    bitpack_mask: bool = True,
    bitorder: str = "little",
) -> np.ndarray:
    """Unpack ``bitpack_mask=True`` ``uint8`` masks via ``np.unpackbits(..., bitorder='little')``.

    Cures the live ``5/6`` ``blocks/CRYPTO/*`` bug where ``mask.npy`` stores bit-packed bytes
    (mean 49.7..251.6) rather than ``{0, 1}`` booleans.
    """
    clean_mask = _normalize_closed_input_tree(raw_mask, "raw_mask", mode="mask")
    ng = _require_strict_int(n_groups, "n_groups")
    gw = _require_strict_int(group_width, "group_width")
    bp = _require_strict_bool(bitpack_mask, "bitpack_mask")
    if ng <= 0 or gw <= 0:
        raise BridgeContractError(f"n_groups and group_width must be > 0; got ({ng}, {gw})")
    if bitorder not in ("little", "big"):
        raise BridgeContractError(f"bitorder must be 'little' or 'big', got {bitorder!r}")

    if type(clean_mask) in (list, tuple) and (
        len(clean_mask) * ng * gw > DEFAULT_MAX_PREFLIGHT_ELEMENTS
    ):
        raise BridgeContractError(
            f"UNPACKED_MASK_BUDGET_EXCEEDED: ({len(clean_mask)}, {ng * gw}) exceeds limit"
        )

    arr = clean_mask if type(clean_mask) is np.ndarray else np.asarray(clean_mask)
    if arr.ndim != 2:
        raise BridgeContractError(f"raw_mask must be 2D, got shape={arr.shape}")
    _check_preflight_budget(arr, "raw_mask")
    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    total_feats = ng * gw
    if n_rows * total_feats > DEFAULT_MAX_PREFLIGHT_ELEMENTS:
        raise BridgeContractError(
            f"UNPACKED_MASK_BUDGET_EXCEEDED: ({n_rows}, {total_feats}) exceeds limit"
        )

    if bp:
        if arr.dtype != np.dtype(np.uint8):
            raise BridgeContractError(
                f"BITPACK_MASK_REQUIRES_UINT8: got dtype={arr.dtype} with bitpack_mask=True"
            )
        expected_bytes = (ng + 7) // 8
        if n_cols != expected_bytes:
            raise BridgeContractError(
                f"BITPACK_WIDTH_MISMATCH: expected {expected_bytes} uint8 bytes for "
                f"n_groups={ng}, got shape={arr.shape}"
            )
        unpacked = np.unpackbits(arr, axis=1, bitorder=bitorder)[:, :ng].astype(np.bool_)
        if gw > 1:
            return np.repeat(unpacked, gw, axis=1)
        return unpacked

    # Unpacked boolean or strictly binary {0, 1} uint8 mask (e.g., crypto_context_v2)
    if n_cols == ng:
        b = _as_strict_bool_array(arr, "raw_mask", expected_shape=(n_rows, ng))
        return np.repeat(b, gw, axis=1) if gw > 1 else b
    if n_cols == total_feats:
        return _as_strict_bool_array(arr, "raw_mask", expected_shape=(n_rows, total_feats))
    raise BridgeContractError(
        f"UNPACKED_MASK_WIDTH_MISMATCH: expected cols in ({ng}, {total_feats}), got {arr.shape}"
    )


def sanitize_crypto_block_v15_4(
    *,
    day_int: int,
    decision_ts_ns: int,
    raw_block_features: Any,
    raw_block_mask: Any,
    block_name: str,
    fm8_partition_ids: Any | None = None,
    session_epochs: Any | None = None,
    source_paths: Sequence[str | Path] = (),
    bitpack_mask: bool | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    enabled: bool = True,
) -> dict[str, Any]:
    """Tier-(a) CRYPTO 6-block sanitizer curing ``bitpack_mask=True`` & FM-8 isolation.

    Handles all 6 verified ``blocks/CRYPTO/*`` blocks (``intraday_10tf_v2 [6,16]``,
    ``intraday_traj_v2 [12,6]``, ``crypto_asset_derivs_v14 [8]``, ``quant34_v2 [32]``,
    ``ta_stat_factor_v14 [67]``, ``crypto_context_v2 [48]``) strictly without
    ``scaler_train.json``. When ``enabled=False``, preserves ``0-ULP`` exact passthrough.
    """
    en = _require_strict_bool(enabled, "enabled")
    d_i = validate_epoch_day_scalar(
        day_int,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        label="day_int",
    )
    d_ts = _validate_strict_ts_ns_scalar(
        decision_ts_ns, "decision_ts_ns", require_positive=(d_i >= 1)
    )
    if (d_ts // DAY_NS) != d_i:
        raise BridgeSealBreachError(
            f"DECISION_SESSION_MISMATCH[decision_ts_ns]: ts_day={d_ts // DAY_NS} != day_int={d_i}"
        )
    if type(block_name) is not str or block_name not in CRYPTO_BLOCK_SPECS:
        raise BridgeContractError(
            f"UNKNOWN_CRYPTO_BLOCK: {block_name!r}; expected one of {sorted(CRYPTO_BLOCK_SPECS)}"
        )
    if isinstance(source_paths, (str, bytes, Path)):
        raise BridgeContractError(
            "source_paths must be a sequence of str/Path, not a scalar str/bytes/Path"
        )
    if source_paths:
        validated_sources = validate_source_names_market_scoped(source_paths, market="CRYPTO")
    else:
        validated_sources = (f"dataset_v14_complete/blocks/CRYPTO/{block_name}",)
        validate_source_names_market_scoped(validated_sources, market="CRYPTO")

    spec = CRYPTO_BLOCK_SPECS[block_name]
    use_bp = (
        bool(spec["bitpack_mask"])
        if bitpack_mask is None
        else _require_strict_bool(bitpack_mask, "bitpack_mask")
    )
    feat_shape: tuple[int, ...] = tuple(spec["feat_shape"])
    n_groups = int(spec["n_groups"])
    group_width = int(spec["group_width"])
    flat_f = n_groups * group_width

    feats = _as_strict_ieee_float_array(raw_block_features, "raw_block_features", min_ndim=2)
    n_rows = int(feats.shape[0])
    if tuple(feats.shape[1:]) == feat_shape:
        feats_2d = feats.reshape(n_rows, flat_f)
    elif feats.ndim == 2 and int(feats.shape[1]) == flat_f:
        feats_2d = feats
    else:
        raise BridgeContractError(
            f"CRYPTO_BLOCK_SHAPE_MISMATCH[{block_name}]: expected (N, *{feat_shape}) or "
            f"(N, {flat_f}), got {feats.shape}"
        )

    unpacked_mask = unpack_bitpacked_block_mask(
        raw_block_mask,
        n_groups=n_groups,
        group_width=group_width,
        bitpack_mask=use_bp,
        bitorder="little",
    )
    if int(unpacked_mask.shape[0]) != n_rows:
        raise BridgeContractError(
            f"CRYPTO_MASK_ROW_MISMATCH[{block_name}]: mask rows={unpacked_mask.shape[0]} "
            f"!= feature rows={n_rows}"
        )

    is_mkt_ctx = bool(spec["market_context"])
    if is_mkt_ctx and n_rows > 1:
        if session_epochs is None:
            raise BridgeSealBreachError(
                "CRYPTO_CONTEXT_SESSION_EPOCHS_REQUIRED: multi-row crypto_context_v2 must "
                "supply sealed session_epochs <= day_int to prevent EVAL row smuggling"
            )
        ctx_epochs = validate_epoch_days_1d(
            session_epochs,
            max_allowed_epoch_day=d_i,
            enforce_discovery_seal=enforce_discovery_seal,
            forbid_reserve=forbid_reserve,
            require_strictly_increasing=True,
            label="session_epochs",
        )
        if int(ctx_epochs.shape[0]) != n_rows:
            raise BridgeContractError(
                f"CRYPTO_CONTEXT_EPOCH_LEN_MISMATCH: len(session_epochs)={ctx_epochs.shape[0]} "
                f"!= n_rows={n_rows}"
            )
    elif session_epochs is not None:
        ctx_epochs = validate_epoch_days_1d(
            session_epochs,
            max_allowed_epoch_day=d_i,
            enforce_discovery_seal=enforce_discovery_seal,
            forbid_reserve=forbid_reserve,
            require_strictly_increasing=False,
            label="session_epochs",
        )
        if int(ctx_epochs.shape[0]) != n_rows:
            raise BridgeContractError(
                f"SESSION_EPOCHS_LEN_MISMATCH: {ctx_epochs.shape[0]} != {n_rows}"
            )

    if fm8_partition_ids is not None:
        pids = validate_fm8_partition_ids_1d(
            fm8_partition_ids,
            n_rows,
            allowed_ids=CRYPTO_FM8_PARTITION_IDS,
            label="fm8_partition_ids",
        )
    else:
        pids = np.full((n_rows,), FM8_CRYPTO_SPOT, dtype=np.int64)

    if not en:
        return {
            "enabled": False,
            "day_int": d_i,
            "block_name": block_name,
            "features": feats,
            "valid_mask": unpacked_mask,
            "bitpack_mask_unpacked": use_bp,
            "source_names": validated_sources,
        }

    # Demote any non-finite (or FP32-overflowing on market_context) claimed-valid entries
    finite_mask = np.isfinite(feats_2d)
    if is_mkt_ctx:
        fp32_safe = np.zeros_like(finite_mask)
        if bool(np.any(finite_mask)):
            fp32_safe[finite_mask] = np.abs(feats_2d[finite_mask]) <= _FP32_MAX_F64
        finite_mask = finite_mask & fp32_safe
    nonfinite_demoted = int(np.sum(unpacked_mask & (~finite_mask)))
    eff_mask = unpacked_mask & finite_mask

    era_i8 = np.where(eff_mask, ERA_FRESH, ERA_MISSING).astype(np.int8)
    if is_mkt_ctx:
        # Market context (T, 48): preserve exact finite FP32 values (no cross-sectional rank!)
        out_f32 = np.zeros((n_rows, flat_f), dtype=np.float32)
        if bool(np.any(eff_mask)):
            out_f32[eff_mask] = feats_2d[eff_mask].astype(np.float32)
    else:
        out_f32 = np.zeros((n_rows, flat_f), dtype=np.float32)
        for j in range(flat_f):
            out_f32[:, j] = blom_normal_scores_1d_fm8(feats_2d[:, j], eff_mask[:, j], pids)

    return {
        "enabled": True,
        "day_int": d_i,
        "block_name": block_name,
        "blom_features": out_f32,
        "valid_mask": eff_mask,
        "era_i8": era_i8,
        "fm8_partition_ids": pids.astype(np.int16),
        "nonfinite_demoted_count": nonfinite_demoted,
        "bitpack_mask_unpacked": use_bp,
        "source_names": validated_sources,
    }


# ---------------------------------------------------------------------------
# PILLAR A2: Zero-Duplication [T, M_ctx] Market Broadcast + Astra B10 Gate + HIST_0 Fix
# ---------------------------------------------------------------------------


def filter_active_asset_ids_preserve_hist0(
    asset_ids: Any,
    valid_mask: Any | None = None,
) -> np.ndarray:
    """Return active-asset boolean mask preserving ``HIST_0`` (``asset_id == 0``).

    Cures ``run_phase2_5family_campaign.py:L2829`` where ``(aids > 0)`` silently dropped
    ``asset_id == 0`` on DS1! Only negative padding sentinels (``asset_id < 0``) are excluded.
    """
    aids = _as_strict_int_array(asset_ids, "asset_ids", expected_ndim=1)
    active = aids >= 0
    if valid_mask is not None:
        vm = _as_strict_bool_array(valid_mask, "valid_mask", expected_shape=aids.shape)
        active = active & vm
    return active


@dataclass(frozen=True)
class MarketBroadcastSlabV15_4:
    """Zero-duplication ``[T, M_ctx]`` market-level broadcast slab with Astra B10 audit."""

    enabled: bool
    market: str
    fm8_partition_id: int
    epoch_days: np.ndarray
    market_broadcast_fp32: np.ndarray  # [T, M_ctx] float32 (or passthrough when OFF)
    era_i8: np.ndarray  # [T, M_ctx] int8 in {-1, 0, +1}
    observed_mask: np.ndarray  # [T, M_ctx] bool == (era_i8 == +1)
    feature_names: tuple[str, ...]
    b10_demoted_columns: tuple[str, ...]
    train_fresh_counts: tuple[int, ...]
    nonfinite_demoted_count: int
    pit_masked_count: int
    bytes_compact: int
    bytes_naive_us_15300: int
    compression_ratio_vs_15300: float
    source_names: tuple[str, ...]


def sanitize_market_broadcast_overlay_session(
    *,
    epoch_days: Any,
    decision_ts_ns: Any,
    avail_ts_ns: Any,
    feature_values: Any,
    feature_names: Sequence[str],
    era_i8: Any | None = None,
    source_paths: Sequence[str | Path] = (),
    market: str = "US",
    fm8_partition_id: int = FM8_US_SINGLE_STOCK,
    actual_train_end_day: int = TRAIN_END_EPOCH_DAY,
    min_train_support_rows: int = 63,
    train_admitted_columns: Sequence[str] | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    strict_pit: bool = True,
    enabled: bool = True,
) -> MarketBroadcastSlabV15_4:
    """Sanitize market/macro/intraday-1m/Encyclopedia/Wave-2 overlays into ``[T, M_ctx]``.

    Enforces:
      - Pre-materialization Mode-A Discovery (``<= 18627``), Reserve, Mode-B, and market-scoped
        source seals.
      - Strict PIT clock (``avail_ts_ns <= decision_ts_ns``) with NaT (``INT64_MIN``) rejection.
      - Honest tri-state ``era_i8`` in ``{-1=ERA_ABSENT, 0=MISSING, +1=FRESH}`` with ZERO
        active non-finite values and ZERO inactive finite leaks.
      - **Astra B10 Train-Gradient Support Gate (``<= 17149``):** ``actual_train_end_day`` is
        strictly capped at ``TRAIN_END_EPOCH_DAY (17149)``. DEV-only slices require explicit
        ``train_admitted_columns`` from the TRAIN fit so valid features are never wiped out.
      - Exact zero-duplication ``[T, M_ctx]`` layout (``12,240x`` RAM reduction vs ``[T,N,M]``
        at ``N=15,300``).
    """
    en = _require_strict_bool(enabled, "enabled")
    spit = _require_strict_bool(strict_pit, "strict_pit")
    if type(market) is not str or market.strip().upper() not in _VALID_MARKETS:
        raise BridgeContractError(f"Invalid market={market!r}")
    mkt = market.strip().upper()
    fm8_pid = map_ds1_legacy_fm8_to_canonical(fm8_partition_id)
    if mkt != "GLOBAL" and (fm8_pid >> 4) != _EXPECTED_MARKET_HIGH_NIBBLE[mkt]:
        raise BridgeSealBreachError(
            f"MARKET_PID_CONFLICT: market={mkt!r} incompatible with fm8_partition_id={fm8_pid}"
        )
    train_end = validate_epoch_day_scalar(
        actual_train_end_day,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        label="actual_train_end_day",
    )
    if train_end > TRAIN_END_EPOCH_DAY:
        raise BridgeSealBreachError(
            f"B10_TRAIN_END_EXCEEDS_TRAIN_CAP: actual_train_end_day={train_end} "
            f"> TRAIN_END_EPOCH_DAY={TRAIN_END_EPOCH_DAY}"
        )
    min_supp = _require_strict_int(min_train_support_rows, "min_train_support_rows")
    if min_supp < 1:
        raise BridgeContractError(
            f"INVALID_B10_SUPPORT: min_train_support_rows must be >= 1, got {min_supp}"
        )

    admitted_set: set[str] | None = None
    if train_admitted_columns is not None:
        if isinstance(train_admitted_columns, (str, bytes)):
            raise BridgeContractError(
                "train_admitted_columns must be a sequence of str, not scalar str/bytes"
            )
        admitted_list: list[str] = []
        for col in train_admitted_columns:
            canon_col = _canonicalize_feature_name(col, "train_admitted_columns")
            canon_col_lo = canon_col.lower()
            if canon_col_lo in CN_BANNED_QM_CHANNELS:
                raise BridgeSealBreachError(f"BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN: [{col!r}]")
            if canon_col_lo in CN_STATUTORY_QM_CHANNELS:
                raise BridgeSealBreachError(
                    "CNINFO_CONTRACT_REQUIRED: CNINFO statutory channel must use "
                    f"build_cninfo_narrative_bridge_payload ({col!r})"
                )
            admitted_list.append(canon_col)
        admitted_set = set(admitted_list)

    if isinstance(source_paths, (str, bytes, Path)):
        raise BridgeContractError(
            "source_paths must be a sequence of str/Path, not a scalar str/bytes/Path"
        )
    validated_sources = (
        validate_source_names_market_scoped(source_paths, market=mkt)
        if source_paths
        else (f"encyclopedia_overlays/modeA_pre2024/{mkt.lower()}",)
    )
    for src in validated_sources:
        src_lo = src.lower()
        if "quantmind" in src_lo or "cninfo" in src_lo:
            raise BridgeSealBreachError(
                "CNINFO_CONTRACT_REQUIRED: CNINFO/QuantMind sources must use "
                f"build_cninfo_narrative_bridge_payload, not generic broadcast ({src!r})"
            )

    days = validate_epoch_days_1d(
        epoch_days,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        require_strictly_increasing=True,
        label="epoch_days",
    )
    n_t = int(days.shape[0])
    dec_ts = _validate_decision_ts_aligned_1d(decision_ts_ns, days, label="decision_ts_ns")
    vals = _as_strict_ieee_float_array(feature_values, "feature_values", expected_ndim=2)
    if int(vals.shape[0]) != n_t:
        raise BridgeContractError(
            f"FEATURE_ROW_MISMATCH: feature_values rows={vals.shape[0]} != T={n_t}"
        )
    n_m = int(vals.shape[1])

    if isinstance(feature_names, (str, bytes)):
        raise BridgeContractError("feature_names must be a sequence of str, not scalar str")
    fnames = tuple(_canonicalize_feature_name(nm, "feature_names") for nm in feature_names)
    if len(fnames) != n_m:
        raise BridgeContractError(
            f"FEATURE_NAME_COUNT_MISMATCH: {len(fnames)} names != M_ctx={n_m}"
        )
    if len(set(fnames)) != len(fnames):
        raise BridgeContractError(f"DUPLICATE_FEATURE_NAMES: {fnames}")
    for nm in fnames:
        nm_lo = nm.lower()
        if nm_lo in CN_BANNED_QM_CHANNELS:
            raise BridgeSealBreachError(f"BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN: [{nm!r}]")
        if nm_lo in CN_STATUTORY_QM_CHANNELS:
            raise BridgeSealBreachError(
                "CNINFO_CONTRACT_REQUIRED: CNINFO statutory channel must use "
                f"build_cninfo_narrative_bridge_payload ({nm!r})"
            )

    av_clean = _normalize_closed_input_tree(avail_ts_ns, "avail_ts_ns", mode="int")
    av_raw = av_clean if type(av_clean) is np.ndarray else np.asarray(av_clean)
    if av_raw.ndim == 1:
        av_ts = _validate_strict_ts_ns_array(
            av_raw,
            "avail_ts_ns",
            expected_shape=(n_t,),
            require_positive=False,
        )[:, None]
        av_ts_2d = np.broadcast_to(av_ts, (n_t, n_m))
    elif av_raw.ndim == 2:
        av_ts_2d = _validate_strict_ts_ns_array(
            av_raw,
            "avail_ts_ns",
            expected_shape=(n_t, n_m),
            require_positive=False,
        )
    else:
        raise BridgeContractError(
            f"avail_ts_ns must be 1D (T,) or 2D (T, M_ctx), got shape={av_raw.shape}"
        )
    if av_ts_2d.size > 0 and bool(np.any((days[:, None] >= 1) & (av_ts_2d <= 0))):
        r0, c0 = np.argwhere((days[:, None] >= 1) & (av_ts_2d <= 0))[0]
        raise BridgeSealBreachError(
            f"INVALID_MODERN_CLOCK[avail_ts_ns]: day={int(days[int(r0)])} "
            f"col={fnames[int(c0)]!r} ts_ns={int(av_ts_2d[int(r0), int(c0)])}"
        )

    if era_i8 is not None:
        era_in = _as_strict_int_array(era_i8, "era_i8", expected_shape=(n_t, n_m))
        bad_vals = {int(v) for v in np.unique(era_in)} - set(VALID_TRISTATE_ERA)
        if bad_vals:
            raise BridgeContractError(
                f"INVALID_TRISTATE_ERA_I8: {sorted(bad_vals)} not in {{-1, 0, +1}}"
            )
        era_arr = era_in.astype(np.int8)
    else:
        era_arr = np.where(np.isfinite(vals), ERA_FRESH, ERA_MISSING).astype(np.int8)

    # 1. Strict PIT & pure-DEV B10 manifest checks BEFORE OFF return!
    is_train_row = days <= train_end
    has_train_rows = bool(np.any(is_train_row))
    if admitted_set is None and not has_train_rows:
        raise BridgeContractError(
            "B10_DEV_SLICE_REQUIRES_TRAIN_ADMITTED_COLUMNS: pure DEV slice has 0 train rows "
            f"<= {train_end}; pass train_admitted_columns from the TRAIN fit to prevent wiping "
            "valid features or bypassing Astra B10"
        )

    era_clean = era_arr.copy()
    pit_breach = (era_clean == ERA_FRESH) & (av_ts_2d > dec_ts[:, None])
    pit_masked_count = int(np.sum(pit_breach))
    if pit_masked_count > 0:
        if spit:
            r0, c0 = np.argwhere(pit_breach)[0]
            raise BridgeSealBreachError(
                f"PIT_CLOCK_VIOLATION: col={fnames[int(c0)]!r} day={int(days[int(r0)])} "
                f"avail_ts_ns={int(av_ts_2d[int(r0), int(c0)])} > "
                f"decision_ts_ns={int(dec_ts[int(r0)])}"
            )
        era_clean[pit_breach] = ERA_MISSING

    if not en:
        obs_off = era_clean == ERA_FRESH
        b_comp = int(vals.nbytes + era_clean.nbytes + obs_off.nbytes + days.nbytes)
        b_naive = int(n_t * US_UNIVERSE_ASSETS * n_m * 5) if n_m > 0 else 0
        ratio = float(b_naive) / float(max(b_comp, 1)) if b_naive > 0 else 1.0
        return MarketBroadcastSlabV15_4(
            enabled=False,
            market=mkt,
            fm8_partition_id=fm8_pid,
            epoch_days=days,
            market_broadcast_fp32=vals,
            era_i8=era_clean,
            observed_mask=obs_off,
            feature_names=fnames,
            b10_demoted_columns=(),
            train_fresh_counts=tuple(0 for _ in range(n_m)),
            nonfinite_demoted_count=0,
            pit_masked_count=pit_masked_count,
            bytes_compact=b_comp,
            bytes_naive_us_15300=b_naive,
            compression_ratio_vs_15300=ratio,
            source_names=validated_sources,
        )

    # 2. Enforce 0 active non-finite (incl. FP32 overflow) and 0 inactive finite leak
    finite_mask = np.isfinite(vals)
    fp32_ok = np.zeros_like(finite_mask)
    if bool(np.any(finite_mask)):
        fp32_ok[finite_mask] = np.abs(vals[finite_mask]) <= _FP32_MAX_F64
    usable_mask = finite_mask & fp32_ok
    nonfinite_active = (era_clean == ERA_FRESH) & (~usable_mask)
    nonfinite_demoted = int(np.sum(nonfinite_active))
    if nonfinite_demoted > 0:
        era_clean[nonfinite_active] = ERA_MISSING

    # 3. Astra B10 Train-Gradient Support Gate (<= TRAIN_END_EPOCH_DAY)
    train_fresh_counts: list[int] = []
    b10_demoted: list[str] = []
    for j in range(n_m):
        cnt = int(np.sum(is_train_row & (era_clean[:, j] == ERA_FRESH)))
        train_fresh_counts.append(cnt)
        if admitted_set is not None:
            if fnames[j] not in admitted_set:
                era_clean[:, j] = ERA_ABSENT
                b10_demoted.append(fnames[j])
        elif cnt < min_supp:
            era_clean[:, j] = ERA_ABSENT
            b10_demoted.append(fnames[j])

    obs_mask = era_clean == ERA_FRESH
    out_f32 = np.zeros((n_t, n_m), dtype=np.float32)
    if bool(np.any(obs_mask)):
        out_f32[obs_mask] = vals[obs_mask].astype(np.float32)

    b_compact = int(out_f32.nbytes + era_clean.nbytes + obs_mask.nbytes + days.nbytes)
    b_naive = int(n_t * US_UNIVERSE_ASSETS * n_m * (4 + 1)) if n_m > 0 else 0
    ratio = float(b_naive) / float(max(b_compact, 1)) if b_naive > 0 else 1.0

    return MarketBroadcastSlabV15_4(
        enabled=True,
        market=mkt,
        fm8_partition_id=fm8_pid,
        epoch_days=days,
        market_broadcast_fp32=out_f32,
        era_i8=era_clean,
        observed_mask=obs_mask,
        feature_names=fnames,
        b10_demoted_columns=tuple(b10_demoted),
        train_fresh_counts=tuple(train_fresh_counts),
        nonfinite_demoted_count=nonfinite_demoted,
        pit_masked_count=pit_masked_count,
        bytes_compact=b_compact,
        bytes_naive_us_15300=b_naive,
        compression_ratio_vs_15300=ratio,
        source_names=validated_sources,
    )


# ---------------------------------------------------------------------------
# PILLAR A3: Symmetric 6TF OHLCV + O(N) Streaming + Horizon Maturity + Unclipped FP64 Tape
# ---------------------------------------------------------------------------


def assert_no_horizon_conflation(horizon_names: Sequence[str]) -> tuple[str, ...]:
    """Enforce strict ASCII horizon grammar ``^[A-Za-z0-9_]+$``, reject aliases & case dups."""
    if isinstance(horizon_names, (str, bytes)):
        raise BridgeContractError("horizon_names must be a sequence of str")
    raw_list = list(horizon_names)
    if not raw_list:
        raise BridgeContractError("horizon_names must be non-empty")
    names: list[str] = []
    seen_upper: set[str] = set()
    for raw_h in raw_list:
        if type(raw_h) is not str or _STRICT_HORIZON_ASCII_RE.fullmatch(raw_h) is None:
            raise BridgeContractError(
                f"INVALID_HORIZON_ID: {raw_h!r} must match strict ASCII ^[A-Za-z0-9_]+$"
            )
        up = raw_h.upper()
        if raw_h in FORBIDDEN_AMBIGUOUS_HORIZON_TOKENS or up in {"H_1M", "1M", "H_3M", "3M"}:
            raise BridgeContractError(
                f"AMBIGUOUS_HORIZON_TOKEN: {raw_h!r} conflates minute vs month"
            )
        if up == "H_O2O" and raw_h != "H_O2O":
            raise BridgeContractError(
                f"NON_CANONICAL_HORIZON_NAME: {raw_h!r} must be exact 'H_O2O'"
            )
        if up in seen_upper:
            raise BridgeContractError(f"DUPLICATE_HORIZON_NAMES: {raw_list!r}")
        seen_upper.add(up)
        names.append(raw_h)
    return tuple(names)


@dataclass(frozen=True)
class MultiscaleOHLCV6TFOutput:
    """Output bundle from ``compute_causal_multiscale_ohlcv_6tf``."""

    enabled: bool
    market: str
    horizon_names: tuple[str, ...]
    window_sessions: tuple[int, ...]
    feature_names: tuple[str, ...]
    features_fp32: np.ndarray  # [T, N, 6, 8] float32 (or passthrough close when OFF)
    valid_mask: np.ndarray  # [T, N] bool
    fm8_partition_ids: np.ndarray  # [N] int16


def compute_causal_multiscale_ohlcv_6tf(
    *,
    epoch_days: Any,
    o_clean: Any,
    h_clean: Any,
    l_clean: Any,
    c_clean: Any,
    dv_clean: Any,
    valid_mask: Any,
    intraday_range_valid: Any,
    fm8_partition_ids: Any,
    market: str = "US",
    normalize_cs_blom: bool = True,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    enabled: bool = True,
) -> MultiscaleOHLCV6TFOutput:
    """Compute 100%-symmetric causal ``(1d, 7d, O20, 21d, 63d, 1y)`` × 8 OHLCV features.

    Strictly ``<= t`` causal (0-ULP prefix cut invariance), computed in IEEE FP64 and emitted
    in FP32. Respects ``intraday_range_valid`` so ``H==L`` flat bars never inject fake zero
    range volatility. Enforces exact 0-ULP FM-8 isolation across ``LEGAL_FM8_PARTITION_IDS``.
    """
    en = _require_strict_bool(enabled, "enabled")
    do_blom = _require_strict_bool(normalize_cs_blom, "normalize_cs_blom")
    if type(market) is not str or market.strip().upper() not in _VALID_MARKETS:
        raise BridgeContractError(f"Invalid market={market!r}")
    mkt = market.strip().upper()
    windows = MULTISCALE_6TF_CRYPTO_WINDOWS if mkt == "CRYPTO" else MULTISCALE_6TF_EQUITY_WINDOWS

    days = validate_epoch_days_1d(
        epoch_days,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        require_strictly_increasing=True,
        label="epoch_days",
    )
    n_t = int(days.shape[0])

    o_arr = _as_strict_ieee_float_array(o_clean, "o_clean", expected_ndim=2)
    n_t_arr, n_a = int(o_arr.shape[0]), int(o_arr.shape[1])
    if n_t_arr != n_t:
        raise BridgeContractError(f"OHLCV T={n_t_arr} != len(epoch_days)={n_t}")
    shape_tn = (n_t, n_a)
    h_arr = _as_strict_ieee_float_array(h_clean, "h_clean", expected_ndim=2)
    l_arr = _as_strict_ieee_float_array(l_clean, "l_clean", expected_ndim=2)
    c_arr = _as_strict_ieee_float_array(c_clean, "c_clean", expected_ndim=2)
    dv_arr = _as_strict_ieee_float_array(dv_clean, "dv_clean", expected_ndim=2)
    for nm, a in (
        ("h_clean", h_arr),
        ("l_clean", l_arr),
        ("c_clean", c_arr),
        ("dv_clean", dv_arr),
    ):
        if tuple(a.shape) != shape_tn:
            raise BridgeContractError(f"SHAPE_MISMATCH[{nm}]: expected {shape_tn}, got {a.shape}")

    vm = _as_strict_bool_array(valid_mask, "valid_mask", expected_shape=shape_tn)
    rv_ok = _as_strict_bool_array(
        intraday_range_valid, "intraday_range_valid", expected_shape=shape_tn
    )
    pids = validate_fm8_partition_ids_1d(fm8_partition_ids, n_a, label="fm8_partition_ids")

    if n_t * n_a * 6 * 8 > DEFAULT_MAX_PREFLIGHT_ELEMENTS:
        raise BridgeContractError(
            f"MULTISCALE_6TF_BUDGET_EXCEEDED: ({n_t}, {n_a}, 6, 8) exceeds preflight cap; "
            "use CausalMultiscale6TFStreamingState for full-history N=15,300 streaming!"
        )

    if not en:
        return MultiscaleOHLCV6TFOutput(
            enabled=False,
            market=mkt,
            horizon_names=MULTISCALE_6TF_NAMES,
            window_sessions=windows,
            feature_names=MULTISCALE_6TF_FEAT_NAMES,
            features_fp32=c_arr,
            valid_mask=vm,
            fm8_partition_ids=pids.astype(np.int16),
        )

    # Unified exact causal EWM 6TF kernel: batch literally drives the streaming state ->
    # exact 0-ULP bit-for-bit parity between training (batch) and inference (streaming),
    # exact 0-ULP segment-local reset across >30d/Reserve gaps, and scale-invariant drawdown!
    o64 = o_arr.astype(np.float64, copy=False)
    h64 = h_arr.astype(np.float64, copy=False)
    l64 = l_arr.astype(np.float64, copy=False)
    c64 = c_arr.astype(np.float64, copy=False)
    dv64 = dv_arr.astype(np.float64, copy=False)

    px_ok = vm & np.isfinite(c64) & (c64 > 0.0)
    state = CausalMultiscale6TFStreamingState(
        n_a,
        pids,
        market=mkt,
        max_allowed_epoch_day=max_allowed_epoch_day,
        forbid_reserve=forbid_reserve,
    )
    out_f32 = np.zeros((n_t, n_a, 6, 8), dtype=np.float32)
    for t in range(n_t):
        out_f32[t] = state._step_validated(
            day_int=int(days[t]),
            o64=o64[t],
            h64=h64[t],
            l64=l64[t],
            c64=c64[t],
            dv64=dv64[t],
            vm=vm[t],
            rv_ok=rv_ok[t],
            do_blom=do_blom,
        )

    return MultiscaleOHLCV6TFOutput(
        enabled=True,
        market=mkt,
        horizon_names=MULTISCALE_6TF_NAMES,
        window_sessions=windows,
        feature_names=MULTISCALE_6TF_FEAT_NAMES,
        features_fp32=out_f32,
        valid_mask=px_ok,
        fm8_partition_ids=pids.astype(np.int16),
    )


def _exact_log_ratio_fp64(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Compute ``log(num / den)`` with exact power-of-2 scale invariance across near & far."""
    with np.errstate(over="ignore", invalid="ignore"):
        delta = num - den
        near = np.isfinite(delta) & (np.abs(delta) <= 0.5 * den)
    out = np.empty_like(num, dtype=np.float64)
    if bool(np.any(near)):
        out[near] = np.log1p(delta[near] / den[near])
    if bool(np.any(~near)):
        mn, en = np.frexp(num[~near])
        md, ed = np.frexp(den[~near])
        out[~near] = np.log(mn / md) + (en - ed).astype(np.float64) * math.log(2.0)
    return out


class CausalMultiscale6TFStreamingState:
    """``O(N)`` unified exact causal EWM 6TF OHLCV state strictly ``<= 12 MiB`` at ``N = 15,300``.

    Shared single mathematical kernel for BOTH ``compute_causal_multiscale_ohlcv_6tf`` (batch)
    and online inference (streaming), guaranteeing exact ``0-ULP`` batch == streaming parity,
    hard segment reset across ``>30d``/Reserve discontinuities, exact power-of-2 scale-invariant
    log-returns/ER/drawdown, dedicated Amihud liquidity weight, and ``~7.95 MiB <= 12 MiB`` RAM
    at ``N=15,300``.
    """

    def __init__(
        self,
        n_assets: int,
        fm8_partition_ids: Any,
        *,
        market: str = "US",
        max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
        forbid_reserve: bool = True,
    ) -> None:
        self.n_assets = _require_strict_int(n_assets, "n_assets")
        if self.n_assets <= 0:
            raise BridgeContractError(f"n_assets must be > 0, got {self.n_assets}")
        if type(market) is not str or market.strip().upper() not in _VALID_MARKETS:
            raise BridgeContractError(f"Invalid market={market!r}")
        self.market = market.strip().upper()
        self.max_allowed_epoch_day = _require_strict_int(
            max_allowed_epoch_day, "max_allowed_epoch_day"
        )
        self.forbid_reserve = _require_strict_bool(forbid_reserve, "forbid_reserve")
        if not self.forbid_reserve:
            raise BridgeSealBreachError("DISCOVERY_SEALS_REQUIRED: forbid_reserve must be True")
        if self.max_allowed_epoch_day >= MODE_B_EPOCH_DAY:
            raise BridgeSealBreachError(
                f"MODE_B_CAP_FORBIDDEN: {self.max_allowed_epoch_day} >= {MODE_B_EPOCH_DAY}"
            )
        if self.max_allowed_epoch_day > DEV_END_EPOCH_DAY:
            raise BridgeSealBreachError(
                f"DISCOVERY_CAP_FORBIDDEN: {self.max_allowed_epoch_day} > {DEV_END_EPOCH_DAY}"
            )
        # Defensive read-only copy prevents external caller mutation bypassing FM-8 validation!
        self.fm8_partition_ids = np.array(
            validate_fm8_partition_ids_1d(
                fm8_partition_ids, self.n_assets, label="fm8_partition_ids"
            ),
            dtype=np.int64,
            copy=True,
        )
        self.fm8_partition_ids.setflags(write=False)
        self.windows = (
            MULTISCALE_6TF_CRYPTO_WINDOWS
            if self.market == "CRYPTO"
            else MULTISCALE_6TF_EQUITY_WINDOWS
        )
        self.alphas = np.array([2.0 / (float(w) + 1.0) for w in self.windows], dtype=np.float64)
        self.decays = 1.0 - self.alphas
        self.peak_decays = np.array(
            [0.0 if w <= 1 else (1.0 - 0.1 * (2.0 / (float(w) + 1.0))) for w in self.windows],
            dtype=np.float64,
        )
        self._last_day: int | None = None

        # Exact O(N) compact FP64 state: 11*(6,N) + 2*(N,) arrays = ~7.95 MiB @ 15,300
        self._prev_c = np.zeros((self.n_assets,), dtype=np.float64)
        self._has_prev = np.zeros((self.n_assets,), dtype=np.bool_)
        self._ewm_ret = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_abs_ret = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_r2 = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_neg_r2 = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_ami = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_w_ami = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_w_r = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_rng_v = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_w_rng = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_w_px = np.zeros((6, self.n_assets), dtype=np.float64)
        self._ewm_peak_c = np.zeros((6, self.n_assets), dtype=np.float64)

    def reset_state(self) -> None:
        """Hard-reset all causal streaming buffers (exact segment boundary on >30d / Reserve)."""
        self._prev_c.fill(0.0)
        self._has_prev.fill(False)
        self._ewm_ret.fill(0.0)
        self._ewm_abs_ret.fill(0.0)
        self._ewm_r2.fill(0.0)
        self._ewm_neg_r2.fill(0.0)
        self._ewm_ami.fill(0.0)
        self._ewm_w_ami.fill(0.0)
        self._ewm_w_r.fill(0.0)
        self._ewm_rng_v.fill(0.0)
        self._ewm_w_rng.fill(0.0)
        self._ewm_w_px.fill(0.0)
        self._ewm_peak_c.fill(0.0)

    def state_nbytes(self) -> int:
        """Exact byte footprint of all persistent live streaming arrays."""
        return int(
            self.fm8_partition_ids.nbytes
            + self.alphas.nbytes
            + self.decays.nbytes
            + self.peak_decays.nbytes
            + self._prev_c.nbytes
            + self._has_prev.nbytes
            + self._ewm_ret.nbytes
            + self._ewm_abs_ret.nbytes
            + self._ewm_r2.nbytes
            + self._ewm_neg_r2.nbytes
            + self._ewm_ami.nbytes
            + self._ewm_w_ami.nbytes
            + self._ewm_w_r.nbytes
            + self._ewm_rng_v.nbytes
            + self._ewm_w_rng.nbytes
            + self._ewm_w_px.nbytes
            + self._ewm_peak_c.nbytes
        )

    def _step_validated(
        self,
        *,
        day_int: int,
        o64: np.ndarray,
        h64: np.ndarray,
        l64: np.ndarray,
        c64: np.ndarray,
        dv64: np.ndarray,
        vm: np.ndarray,
        rv_ok: np.ndarray,
        do_blom: bool,
    ) -> np.ndarray:
        """Execute one validated causal 6TF step (shared bit-for-bit by batch & streaming)."""
        if self._last_day is not None and (day_int - self._last_day) > MAX_SEGMENT_GAP_DAYS:
            self.reset_state()

        self._last_day = day_int
        px_ok = vm & np.isfinite(c64) & (c64 > 0.0)
        has_px_any = bool(np.any(px_ok))
        both = px_ok & self._has_prev
        has_both_any = bool(np.any(both))
        r1 = np.zeros((self.n_assets,), dtype=np.float64)
        if has_both_any:
            # Exact power-of-2 scale-invariant & overflow-free log-return!
            r1[both] = _exact_log_ratio_fp64(c64[both], self._prev_c[both])

        rng_ok = (
            px_ok
            & rv_ok
            & np.isfinite(o64)
            & np.isfinite(h64)
            & np.isfinite(l64)
            & (o64 > 0.0)
            & (h64 > 0.0)
            & (l64 > 0.0)
            & (h64 > l64)
            & (h64 >= np.maximum(o64, c64))
            & (l64 <= np.minimum(o64, c64))
        )
        # Garman-Klass + Parkinson range variance strictly masked by intraday_range_valid & h > l!
        r_var = np.zeros((self.n_assets,), dtype=np.float64)
        if bool(np.any(rng_ok)):
            hl_log = _exact_log_ratio_fp64(h64[rng_ok], l64[rng_ok])
            co_log = _exact_log_ratio_fp64(c64[rng_ok], o64[rng_ok])
            gk = 0.5 * (hl_log * hl_log) - (2.0 * math.log(2.0) - 1.0) * (co_log * co_log)
            pk = (hl_log * hl_log) / (4.0 * math.log(2.0))
            r_var[rng_ok] = np.maximum(0.5 * (np.maximum(gk, 0.0) + pk), 0.0)

        # Split-invariant Amihud illiquidity (1e6 scaled): ONLY update when dv is finite & > 0!
        dv_ok = px_ok & np.isfinite(dv64) & (dv64 > 0.0)
        ami_ok = both & dv_ok
        ami = np.zeros((self.n_assets,), dtype=np.float64)
        abs_r = np.zeros((self.n_assets,), dtype=np.float64)
        r2 = np.zeros((self.n_assets,), dtype=np.float64)
        nr2 = np.zeros((self.n_assets,), dtype=np.float64)
        if has_both_any:
            rb = r1[both]
            arb = np.abs(rb)
            abs_r[both] = arb
            r2[both] = rb * rb
            neg_b = both & (r1 < 0.0)
            if bool(np.any(neg_b)):
                rnb = r1[neg_b]
                nr2[neg_b] = rnb * rnb
        if bool(np.any(ami_ok)):
            dv_eff = np.maximum(dv64[ami_ok], 1.0)
            ami[ami_ok] = np.log1p((1e6 * abs_r[ami_ok]) / dv_eff)

        if has_px_any:
            rng_px = rng_ok[px_ok]
            rvar_px = r_var[px_ok]
            c_px = c64[px_ok]
            ami_both = ami_ok[both] if has_both_any else np.empty((0,), dtype=np.bool_)
            has_ret_innov = (abs_r[both] > 0.0) if has_both_any else np.empty((0,), dtype=np.bool_)
            has_r2_innov = (r2[both] > 0.0) if has_both_any else np.empty((0,), dtype=np.bool_)
            for k in range(6):
                a_k = float(self.alphas[k])
                d_k = float(self.decays[k])
                if has_both_any:
                    # Pause joint num/den decay on zero-innovation quiet periods when den <= 1e-100
                    # (d_k > 0 only; 1d d_0 == 0 still resets immediately!) so ratios never stall
                    # to subnormal 4.94e-324 / 4.94e-324 == 1.0 over 1,900+ quiet sessions!
                    if d_k > 0.0:
                        abs_prev = self._ewm_abs_ret[k, both]
                        eff_d_er = np.where(
                            (~has_ret_innov) & (abs_prev > 0.0) & (abs_prev <= _EWM_DEN_FLOOR),
                            1.0,
                            d_k,
                        )
                        r2_prev = self._ewm_r2[k, both]
                        eff_d_r2 = np.where(
                            (~has_r2_innov) & (r2_prev > 0.0) & (r2_prev <= _EWM_DEN_FLOOR),
                            1.0,
                            d_k,
                        )
                        wami_prev = self._ewm_w_ami[k, both]
                        eff_d_ami = np.where(
                            (~ami_both) & (wami_prev > 0.0) & (wami_prev <= _EWM_DEN_FLOOR),
                            1.0,
                            d_k,
                        )
                    else:
                        eff_d_er = d_k
                        eff_d_r2 = d_k
                        eff_d_ami = d_k

                    self._ewm_ret[k, both] = eff_d_er * self._ewm_ret[k, both] + a_k * r1[both]
                    self._ewm_abs_ret[k, both] = (
                        eff_d_er * self._ewm_abs_ret[k, both] + a_k * abs_r[both]
                    )
                    self._ewm_r2[k, both] = eff_d_r2 * self._ewm_r2[k, both] + a_k * r2[both]
                    self._ewm_neg_r2[k, both] = (
                        eff_d_r2 * self._ewm_neg_r2[k, both] + a_k * nr2[both]
                    )
                    self._ewm_w_r[k, both] = d_k * self._ewm_w_r[k, both] + a_k
                    # Dedicated Amihud effective weight: invalid dv NEVER becomes fake $1 volume!
                    self._ewm_ami[k, both] = eff_d_ami * self._ewm_ami[k, both] + np.where(
                        ami_both, a_k * ami[both], 0.0
                    )
                    self._ewm_w_ami[k, both] = eff_d_ami * self._ewm_w_ami[k, both] + np.where(
                        ami_both, a_k, 0.0
                    )

                # Range-vol decays jointly with weight so flat bars NEVER dilute range_vol,
                # pauses before subnormal collapse (d_k > 0), and 1d (d_0 == 0) resets immediately!
                if d_k > 0.0:
                    wrng_prev = self._ewm_w_rng[k, px_ok]
                    eff_d_rng = np.where(
                        (~rng_px) & (wrng_prev > 0.0) & (wrng_prev <= _EWM_DEN_FLOOR),
                        1.0,
                        d_k,
                    )
                else:
                    eff_d_rng = d_k
                self._ewm_rng_v[k, px_ok] = eff_d_rng * self._ewm_rng_v[k, px_ok] + np.where(
                    rng_px, a_k * rvar_px, 0.0
                )
                self._ewm_w_rng[k, px_ok] = eff_d_rng * self._ewm_w_rng[k, px_ok] + np.where(
                    rng_px, a_k, 0.0
                )

                # Exact power-of-2 scale-invariant price-unit causal peak: peak = max(c, peak * d)
                if k == 0:
                    self._ewm_peak_c[0, px_ok] = c_px
                else:
                    had_px = self._ewm_w_px[k, px_ok] > 0.0
                    decayed_pk = self._ewm_peak_c[k, px_ok] * float(self.peak_decays[k])
                    self._ewm_peak_c[k, px_ok] = np.where(
                        had_px, np.maximum(decayed_pk, c_px), c_px
                    )
                self._ewm_w_px[k, px_ok] = d_k * self._ewm_w_px[k, px_ok] + a_k

            self._prev_c[px_ok] = c_px
            self._has_prev[px_ok] = True

        raw = np.zeros((self.n_assets, 6, 8), dtype=np.float64)
        if has_px_any:
            c_px = c64[px_ok]
            for k in range(6):
                w_r = self._ewm_w_r[k, px_ok]
                w_r_pos = w_r > 0.0
                w_r_safe = np.where(w_r_pos, w_r, 1.0)

                w_ami = self._ewm_w_ami[k, px_ok]
                w_ami_pos = w_ami > 0.0
                w_ami_safe = np.where(w_ami_pos, w_ami, 1.0)

                w_rng = self._ewm_w_rng[k, px_ok]
                w_rng_pos = w_rng > 0.0
                w_rng_safe = np.where(w_rng_pos, w_rng, 1.0)

                w_px = self._ewm_w_px[k, px_ok]
                w_px_pos = w_px > 0.0
                w_px_safe = np.where(w_px_pos, w_px, 1.0)

                er_den = self._ewm_abs_ret[k, px_ok]
                er_pos = er_den > 0.0
                r2_k = self._ewm_r2[k, px_ok]
                r2_pos = r2_k > 0.0
                pk_k = self._ewm_peak_c[k, px_ok]
                pk_pos = pk_k > 0.0

                raw[px_ok, k, 0] = np.where(w_r_pos, self._ewm_ret[k, px_ok] / w_r_safe, 0.0)
                raw[px_ok, k, 1] = np.sqrt(np.maximum(np.where(w_r_pos, r2_k / w_r_safe, 0.0), 0.0))
                raw[px_ok, k, 2] = np.sqrt(
                    np.maximum(
                        np.where(w_rng_pos, self._ewm_rng_v[k, px_ok] / w_rng_safe, 0.0),
                        0.0,
                    )
                )
                raw[px_ok, k, 3] = np.where(
                    r2_pos,
                    np.clip(
                        self._ewm_neg_r2[k, px_ok] / np.where(r2_pos, r2_k, 1.0),
                        0.0,
                        1.0,
                    ),
                    0.5,
                )
                raw[px_ok, k, 4] = np.where(w_ami_pos, self._ewm_ami[k, px_ok] / w_ami_safe, 0.0)
                raw[px_ok, k, 5] = np.where(
                    pk_pos,
                    np.minimum((c_px - pk_k) / np.where(pk_pos, pk_k, 1.0), 0.0),
                    0.0,
                )
                raw[px_ok, k, 6] = np.where(
                    er_pos,
                    np.minimum(
                        np.abs(self._ewm_ret[k, px_ok]) / np.where(er_pos, er_den, 1.0),
                        1.0,
                    ),
                    0.0,
                )
                raw[px_ok, k, 7] = np.where(w_px_pos, np.clip(w_rng / w_px_safe, 0.0, 1.0), 0.0)

        out = np.zeros((self.n_assets, 6, 8), dtype=np.float32)
        if do_blom:
            if has_px_any:
                for k in range(6):
                    rng_supp = px_ok & (self._ewm_w_rng[k] > 0.0)
                    ami_supp = px_ok & (self._ewm_w_ami[k] > 0.0)
                    for fi in range(8):
                        if fi == 2:
                            fi_mask = rng_supp
                        elif fi == 4:
                            fi_mask = ami_supp
                        else:
                            fi_mask = px_ok
                        out[:, k, fi] = blom_normal_scores_1d_fm8(
                            raw[:, k, fi], fi_mask, self.fm8_partition_ids
                        )
        elif has_px_any:
            out[px_ok] = raw[px_ok].astype(np.float32)
        return out

    def step(
        self,
        *,
        day_int: int,
        o_clean: Any,
        h_clean: Any,
        l_clean: Any,
        c_clean: Any,
        dv_clean: Any,
        valid_mask: Any,
        intraday_range_valid: Any,
        normalize_cs_blom: bool = True,
    ) -> np.ndarray:
        """Ingest one session ``t`` strictly causally and emit ``[N, 6, 8]`` FP32 features."""
        d_i = validate_epoch_day_scalar(
            day_int,
            max_allowed_epoch_day=self.max_allowed_epoch_day,
            forbid_reserve=self.forbid_reserve,
            label="day_int",
        )
        if self._last_day is not None and d_i <= self._last_day:
            raise BridgeSealBreachError(f"NON_MONOTONIC_STREAM_DAY: {d_i} <= {self._last_day}")
        do_blom = _require_strict_bool(normalize_cs_blom, "normalize_cs_blom")

        o64 = _as_strict_ieee_float_array(o_clean, "o_clean", expected_ndim=1).astype(
            np.float64, copy=False
        )
        h64 = _as_strict_ieee_float_array(h_clean, "h_clean", expected_ndim=1).astype(
            np.float64, copy=False
        )
        l64 = _as_strict_ieee_float_array(l_clean, "l_clean", expected_ndim=1).astype(
            np.float64, copy=False
        )
        c64 = _as_strict_ieee_float_array(c_clean, "c_clean", expected_ndim=1).astype(
            np.float64, copy=False
        )
        dv64 = _as_strict_ieee_float_array(dv_clean, "dv_clean", expected_ndim=1).astype(
            np.float64, copy=False
        )
        for nm, arr in (
            ("o_clean", o64),
            ("h_clean", h64),
            ("l_clean", l64),
            ("c_clean", c64),
            ("dv_clean", dv64),
        ):
            if int(arr.shape[0]) != self.n_assets:
                raise BridgeContractError(f"LEN_MISMATCH[{nm}]: {arr.shape[0]} != {self.n_assets}")
        vm = _as_strict_bool_array(valid_mask, "valid_mask", expected_shape=(self.n_assets,))
        rv_ok = _as_strict_bool_array(
            intraday_range_valid,
            "intraday_range_valid",
            expected_shape=(self.n_assets,),
        )
        return self._step_validated(
            day_int=d_i,
            o64=o64,
            h64=h64,
            l64=l64,
            c64=c64,
            dv64=dv64,
            vm=vm,
            rv_ok=rv_ok,
            do_blom=do_blom,
        )


@dataclass(frozen=True)
class HorizonMaturityResult:
    """Strict ``[T, H]`` horizon maturity mask curing ``shifted_h1y_calendars.json`` EVAL leak."""

    horizon_names: tuple[str, ...]
    maturity_mask_u8: np.ndarray  # [T, H] uint8 in {0, 1}
    eff_cap_epoch_day: int
    censored_eval_breach_count: int
    censored_mode_b_count: int
    censored_reserve_exit_count: int
    matured_counts_by_horizon: Mapping[str, int]


def compute_strict_horizon_maturity_mask_u8(
    *,
    decision_epoch_days: Any,
    exit_epoch_days: Any,
    horizon_names: Sequence[str],
    exit_valid_mask: Any | None = None,
    trading_calendar_epoch_days: Any | None = None,
    expected_o2o_exit_days: Any | None = None,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve_exit: bool = True,
) -> HorizonMaturityResult:
    """Compute exact ``[T, H]`` ``uint8`` maturity mask enforcing ``exit_epoch_day <= eff_cap``.

    Preserves negative DS1 (1926-1969, ``-16071..-1``) epoch days cleanly (using
    ``INT64_MIN`` or ``< MIN_VALID_EPOCH_DAY`` as absent sentinel), censors ALL
    ``shifted_h1y_calendars.json`` ``EVAL > 18627`` exits, censors EVERY horizon whose
    ``[dec, exit]`` interval intersects sealed Reserve ``13149..14609``, and prevents
    premature ``H_O2O`` maturity at entry ``t+1`` (enforcing ``session_index + 2`` when
    ``trading_calendar_epoch_days`` / ``expected_o2o_exit_days`` is supplied and always
    enforcing the universal ``exit >= dec + 2`` lower bound for ``H_O2O``).
    """
    hnames = assert_no_horizon_conflation(horizon_names)
    cap = _require_strict_int(max_allowed_epoch_day, "max_allowed_epoch_day")
    en_disc = _require_strict_bool(enforce_discovery_seal, "enforce_discovery_seal")
    no_res = _require_strict_bool(forbid_reserve_exit, "forbid_reserve_exit")
    if not en_disc or not no_res:
        raise BridgeSealBreachError(
            "DISCOVERY_SEALS_REQUIRED: enforce_discovery_seal and forbid_reserve_exit must be True"
        )
    if cap >= MODE_B_EPOCH_DAY:
        raise BridgeSealBreachError(f"MODE_B_CAP_FORBIDDEN: {cap} >= {MODE_B_EPOCH_DAY}")
    if cap > DEV_END_EPOCH_DAY:
        raise BridgeSealBreachError(f"DISCOVERY_CAP_FORBIDDEN: {cap} > {DEV_END_EPOCH_DAY}")

    dec = validate_epoch_days_1d(
        decision_epoch_days,
        max_allowed_epoch_day=cap,
        enforce_discovery_seal=en_disc,
        forbid_reserve=no_res,
        require_strictly_increasing=True,
        label="decision_epoch_days",
    )
    n_t = int(dec.shape[0])
    n_h = len(hnames)
    ex = _as_strict_int_array(exit_epoch_days, "exit_epoch_days", expected_shape=(n_t, n_h))

    cal_o2o: np.ndarray | None = None
    cal_has_t2: np.ndarray | None = None
    if trading_calendar_epoch_days is not None:
        cal = validate_epoch_days_1d(
            trading_calendar_epoch_days,
            max_allowed_epoch_day=DEV_END_EPOCH_DAY,
            enforce_discovery_seal=en_disc,
            forbid_reserve=no_res,
            require_strictly_increasing=True,
            label="trading_calendar_epoch_days",
        )
        pos = np.searchsorted(cal, dec)
        found = (pos < cal.size) & (cal[np.minimum(pos, cal.size - 1)] == dec)
        if not bool(np.all(found)):
            bad_i = int(np.flatnonzero(~found)[0])
            raise BridgeContractError(
                f"DECISION_DAY_NOT_IN_TRADING_CALENDAR: day={int(dec[bad_i])} missing from calendar"
            )
        cal_has_t2 = (pos + 2) < cal.size
        cal_o2o = np.where(cal_has_t2, cal[np.minimum(pos + 2, cal.size - 1)], INT64_MIN)

    exp_o2o: np.ndarray | None = None
    if expected_o2o_exit_days is not None:
        exp_o2o = _as_strict_int_array(
            expected_o2o_exit_days, "expected_o2o_exit_days", expected_shape=(n_t,)
        )
        exp_present = (exp_o2o != INT64_MIN) & (exp_o2o >= MIN_VALID_EPOCH_DAY)
        if bool(np.any(exp_present & (exp_o2o < (dec + 2)))):
            bad_i = int(np.flatnonzero(exp_present & (exp_o2o < (dec + 2)))[0])
            raise BridgeContractError(
                f"INVALID_EXPECTED_O2O_EXIT_DAY: row={bad_i} expected={int(exp_o2o[bad_i])} "
                f"< decision+2 ({int(dec[bad_i]) + 2})"
            )
        exp_valid_vals = exp_o2o[exp_present]
        if exp_valid_vals.size > 1 and bool(np.any(np.diff(exp_valid_vals) <= 0)):
            raise BridgeContractError(
                "NON_MONOTONIC_EXPECTED_O2O_EXIT_DAYS: certified O2O exits must strictly increase"
            )
        if cal_o2o is not None and cal_has_t2 is not None:
            cal_conflict = (cal_has_t2 & (exp_o2o != cal_o2o)) | ((~cal_has_t2) & exp_present)
            if bool(np.any(cal_conflict)):
                raise BridgeContractError(
                    "EXPECTED_O2O_CALENDAR_MISMATCH: expected_o2o_exit_days disagrees with "
                    "trading_calendar_epoch_days[session_index + 2]"
                )

    # Preserve DS1 1926-1969 negative epoch days (>= -16071); INT64_MIN / < -16071 is absent!
    present = (ex != INT64_MIN) & (ex >= MIN_VALID_EPOCH_DAY)
    if exit_valid_mask is not None:
        ev_m = _as_strict_bool_array(exit_valid_mask, "exit_valid_mask", expected_shape=(n_t, n_h))
        present = present & ev_m

    causal_order = present & (ex > dec[:, None])
    mode_b_hits = present & (ex >= MODE_B_EPOCH_DAY)
    eval_hits = present & (ex > cap) & (ex < MODE_B_EPOCH_DAY)
    # Interval intersection with sealed Reserve [13149, 14609] (catches endpoints AND spanning!)
    res_hits = present & (dec[:, None] <= RESERVE_END_EPOCH_DAY) & (ex >= RESERVE_START_EPOCH_DAY)

    matured = causal_order & (~mode_b_hits) & (~eval_hits) & (~res_hits)
    # H_O2O enters at open(t+1) and exits at open(t+2): REQUIRES authorized calendar t+2 or
    # independently certified expected_o2o_exit_days; fails closed (censored) without evidence!
    for h_idx, h_nm in enumerate(hnames):
        if h_nm == "H_O2O":
            matured[:, h_idx] &= ex[:, h_idx] >= (dec + 2)
            if cal_o2o is not None and cal_has_t2 is not None:
                matured[:, h_idx] &= cal_has_t2 & (ex[:, h_idx] == cal_o2o)
            elif exp_o2o is not None:
                exp_ok = (exp_o2o != INT64_MIN) & (exp_o2o >= MIN_VALID_EPOCH_DAY)
                matured[:, h_idx] &= exp_ok & (ex[:, h_idx] == exp_o2o)
            else:
                matured[:, h_idx] = False
    mask_u8 = matured.astype(np.uint8)
    counts = {hnames[h]: int(mask_u8[:, h].sum()) for h in range(n_h)}

    return HorizonMaturityResult(
        horizon_names=hnames,
        maturity_mask_u8=mask_u8,
        eff_cap_epoch_day=cap,
        censored_eval_breach_count=int(np.sum(eval_hits)),
        censored_mode_b_count=int(np.sum(mode_b_hits)),
        censored_reserve_exit_count=int(np.sum(res_hits)),
        matured_counts_by_horizon=counts,
    )


@dataclass(frozen=True)
class UnclippedEvalTapeResult:
    """Exact unclipped IEEE FP64 ``cpu_eval_tape`` returns (ZERO ``±0.35`` amputation!)."""

    enabled: bool
    unclipped_eval_returns_fp64: np.ndarray  # [T, N, H] float64
    eval_valid_mask: np.ndarray  # [T, N, H] bool
    extreme_gt_35pct_preserved_count: int
    terminal_delist_applied_count: int
    nonexec_corrupt_masked_count: int


def build_unclipped_eval_tape_fp64(
    *,
    entry_prices: Any,
    exit_prices: Any,
    horizon_maturity_mask_u8: Any,
    asset_valid_mask: Any,
    quality_flags_u16: Any | None = None,
    terminal_delist_returns: Any | None = None,
    terminal_delist_mask: Any | None = None,
    nonexec_qf_mask: int = NONEXEC_CORRUPT_TARGET_QF_MASK,
    enabled: bool = True,
) -> UnclippedEvalTapeResult:
    """Compute exact unclipped IEEE FP64 returns preserving bankruptcies & M&A jumps.

    Cures ``run_phase2_5family_campaign.py:L1224..7623`` (which clipped real returns to
    ``±0.35``). Strictly preserves ``bit 12`` bankruptcy/delisting outcomes and forbids
    ``bit 12`` from ever appearing in ``nonexec_qf_mask``.
    """
    en = _require_strict_bool(enabled, "enabled")
    qf_mask = _require_strict_int(nonexec_qf_mask, "nonexec_qf_mask")
    if qf_mask < 0 or qf_mask > 65535:
        raise BridgeContractError(
            f"UINT16_RANGE_EXCEEDED[nonexec_qf_mask]: must be in [0, 65535], got {qf_mask}"
        )
    if (qf_mask & BANKRUPTCY_DELIST_QF_BIT_MASK) != 0:
        raise BridgeSealBreachError(
            "BANKRUPTCY_BIT12_MASK_FORBIDDEN: bit 12 (QF_BIT_BANKRUPTCY_DELIST_PRESERVED) "
            "must NEVER be included in nonexec_qf_mask"
        )

    ent = _as_strict_ieee_float_array(entry_prices, "entry_prices", expected_ndim=2)
    ex = _as_strict_ieee_float_array(exit_prices, "exit_prices", expected_ndim=3)
    n_t, n_a = int(ent.shape[0]), int(ent.shape[1])
    if int(ex.shape[0]) != n_t or int(ex.shape[1]) != n_a:
        raise BridgeContractError(f"EXIT_PRICE_SHAPE_MISMATCH: entry={ent.shape}, exit={ex.shape}")
    n_h = int(ex.shape[2])

    mat = _as_strict_bool_array(
        horizon_maturity_mask_u8, "horizon_maturity_mask_u8", expected_shape=(n_t, n_h)
    )
    avm = _as_strict_bool_array(asset_valid_mask, "asset_valid_mask", expected_shape=(n_t, n_a))

    # Validate quality_flags_u16 ([0, 65535]) & terminal_delist (#1934) BEFORE enabled=False!
    nonexec_bad = np.zeros((n_t, n_a), dtype=np.bool_)
    if quality_flags_u16 is not None:
        qf = _as_strict_int_array(quality_flags_u16, "quality_flags_u16", expected_shape=(n_t, n_a))
        if qf.size > 0 and (int(qf.min()) < 0 or int(qf.max()) > 65535):
            raise BridgeContractError(
                f"UINT16_RANGE_EXCEEDED[quality_flags_u16]: "
                f"range=[{int(qf.min())}, {int(qf.max())}]"
            )
        # Bit 12 genuine bankruptcy/delisting ALWAYS takes precedence over nonexec_qf_mask!
        protected_b12 = (qf & BANKRUPTCY_DELIST_QF_BIT_MASK) != 0
        nonexec_bad = ((qf & qf_mask) != 0) & (~protected_b12)

    td_ret: np.ndarray | None = None
    td_msk: np.ndarray | None = None
    if terminal_delist_returns is not None or terminal_delist_mask is not None:
        if terminal_delist_returns is None or terminal_delist_mask is None:
            raise BridgeContractError(
                "Both terminal_delist_returns and terminal_delist_mask must be provided together"
            )
        td_ret = _as_strict_ieee_float_array(
            terminal_delist_returns, "terminal_delist_returns", expected_ndim=3
        ).astype(np.float64, copy=False)
        if tuple(td_ret.shape) != (n_t, n_a, n_h):
            raise BridgeContractError(
                f"terminal_delist_returns shape={td_ret.shape} != {(n_t, n_a, n_h)}"
            )
        td_msk = _as_strict_bool_array(
            terminal_delist_mask, "terminal_delist_mask", expected_shape=(n_t, n_a, n_h)
        )

    ent64 = ent.astype(np.float64, copy=False)
    ex64 = ex.astype(np.float64, copy=False)
    ent_ok = avm & (~nonexec_bad) & np.isfinite(ent64) & (ent64 > 0.0)
    base_ok = ent_ok[:, :, None] & mat[:, None, :] & np.isfinite(ex64) & (ex64 >= 0.0)

    td_val_ok: np.ndarray | None = None
    if td_ret is not None and td_msk is not None:
        td_val_ok = np.isfinite(td_ret) & (td_ret >= -1.0)
        # Unknown/corrupt terminal delist return (NaN or < -1.0) invalidates stale exit prices
        # in BOTH ON and OFF modes so stale prices NEVER become valid 0.0!
        base_ok = base_ok & (~(td_msk & (~td_val_ok)))
        if en:
            # In ON mode, certified terminal delist overrides stale prices without quotient overflow
            base_ok = base_ok & (~td_msk)

    ret64 = np.zeros((n_t, n_a, n_h), dtype=np.float64)
    if bool(np.any(base_ok)):
        denom = np.broadcast_to(ent64[:, :, None], (n_t, n_a, n_h))
        with np.errstate(over="ignore", invalid="ignore"):
            ret64[base_ok] = (ex64[base_ok] - denom[base_ok]) / denom[base_ok]
        fin_ret = np.isfinite(ret64)
        base_ok = base_ok & fin_ret
        ret64[~base_ok] = 0.0

    if not en:
        # Legacy OFF path strictly enforces horizon maturity AND excludes unknown terminal delists
        ret_legacy = np.zeros((n_t, n_a, n_h), dtype=np.float64)
        if bool(np.any(base_ok)):
            ret_legacy[base_ok] = np.clip(ret64[base_ok], -0.35, 0.35)
        return UnclippedEvalTapeResult(
            enabled=False,
            unclipped_eval_returns_fp64=ret_legacy,
            eval_valid_mask=base_ok.copy(),
            extreme_gt_35pct_preserved_count=0,
            terminal_delist_applied_count=0,
            nonexec_corrupt_masked_count=int(np.sum(avm & nonexec_bad)),
        )

    valid3d = base_ok.copy()
    delist_applied = 0
    if td_ret is not None and td_msk is not None and td_val_ok is not None:
        # Valid genuine terminal delisting returns (>= -1.0, finite) override stale prices
        apply_td = td_msk & ent_ok[:, :, None] & mat[:, None, :] & td_val_ok
        delist_applied = int(np.sum(apply_td))
        if delist_applied > 0:
            ret64[apply_td] = td_ret[apply_td]
            valid3d[apply_td] = True
        bad_td = td_msk & (~td_val_ok)
        if bool(np.any(bad_td)):
            ret64[bad_td] = 0.0
            valid3d[bad_td] = False

    extreme_cnt = int(np.sum(valid3d & (np.abs(ret64) > 0.35)))
    nonexec_cnt = int(np.sum(avm & nonexec_bad))
    return UnclippedEvalTapeResult(
        enabled=True,
        unclipped_eval_returns_fp64=ret64,
        eval_valid_mask=valid3d,
        extreme_gt_35pct_preserved_count=extreme_cnt,
        terminal_delist_applied_count=delist_applied,
        nonexec_corrupt_masked_count=nonexec_cnt,
    )


# ---------------------------------------------------------------------------
# PILLAR A4: Compact Sanitized Causal Bridges (Candle Visual + CNINFO Statutory Narrative)
# ---------------------------------------------------------------------------


def build_candle_visual_bridge_payload(
    *,
    o_clean: Any,
    h_clean: Any,
    l_clean: Any,
    c_clean: Any,
    dv_clean: Any,
    intraday_range_valid: Any,
    valid_mask: Any,
    fm8_partition_ids: Any,
    timestamps_ns: Any,
    epoch_days: Any,
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    enabled: bool = True,
) -> dict[str, Any]:
    """Build compact FP32 causal payload for ``DenoisedCandleVisualSignalBridge.forward``.

    Expects ``(*prefix, W_bars)`` sanitized OHLCV windows (``W_bars >= 2``). Materializes
    packed ``(*prefix, W_bars, 5)`` FP32 channels and honest tri-state ``ohlc_presence_i8``
    marking flat bars (``H <= L`` or FP32-collapsed range) and FP32-underflowing prices as
    ``0 (MISSING)`` rather than ``+1 (FRESH)``.
    """
    en = _require_strict_bool(enabled, "enabled")
    o_arr = _as_strict_ieee_float_array(o_clean, "o_clean", min_ndim=2)
    shape = tuple(int(s) for s in o_arr.shape)
    w_bars = shape[-1]
    if w_bars < 2:
        raise BridgeContractError(f"Candle visual window requires W_bars >= 2, got {w_bars}")
    prefix_shape = shape[:-1]
    n_prefix = int(math.prod(prefix_shape))

    days = validate_epoch_days_1d(
        epoch_days,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        require_strictly_increasing=True,
        label="epoch_days",
    )
    if int(days.shape[0]) != w_bars:
        raise BridgeContractError(f"len(epoch_days)={days.shape[0]} != W_bars={w_bars}")
    ts = _validate_decision_ts_aligned_1d(timestamps_ns, days, label="timestamps_ns")
    if w_bars > 1 and bool(np.any(np.diff(ts) <= 0)):
        raise BridgeSealBreachError("NON_MONOTONIC_TIMESTAMPS_NS")

    h_arr = _as_strict_ieee_float_array(h_clean, "h_clean", expected_ndim=o_arr.ndim)
    l_arr = _as_strict_ieee_float_array(l_clean, "l_clean", expected_ndim=o_arr.ndim)
    c_arr = _as_strict_ieee_float_array(c_clean, "c_clean", expected_ndim=o_arr.ndim)
    dv_arr = _as_strict_ieee_float_array(dv_clean, "dv_clean", expected_ndim=o_arr.ndim)
    for nm, a in (
        ("h_clean", h_arr),
        ("l_clean", l_arr),
        ("c_clean", c_arr),
        ("dv_clean", dv_arr),
    ):
        if tuple(a.shape) != shape:
            raise BridgeContractError(f"SHAPE_MISMATCH[{nm}]: expected {shape}, got {a.shape}")

    vm = _as_strict_bool_array(valid_mask, "valid_mask", expected_shape=shape)
    rv = _as_strict_bool_array(intraday_range_valid, "intraday_range_valid", expected_shape=shape)
    pids_clean = _normalize_closed_input_tree(fm8_partition_ids, "fm8_partition_ids", mode="int")
    pids_raw = pids_clean if type(pids_clean) is np.ndarray else np.asarray(pids_clean)
    if tuple(pids_raw.shape) != prefix_shape:
        raise BridgeContractError(
            f"FM8_SHAPE_MISMATCH: expected {prefix_shape}, got {pids_raw.shape}"
        )
    _check_preflight_budget(pids_raw, "fm8_partition_ids")
    pids = validate_fm8_partition_ids_1d(
        pids_raw.reshape(-1),
        n_prefix,
        label="fm8_partition_ids",
    ).reshape(prefix_shape)

    if not en:
        return {
            "enabled": False,
            "ohlcv_window": None,
            "presence_i8": None,
            "ohlc_presence_i8": None,
            "volume_presence_i8": None,
            "fm8_partition_ids": pids.astype(np.int64),
            "timestamps_ns": ts,
            "data_mode": "mode_a_pre2024",
        }

    o64 = o_arr.astype(np.float64, copy=False)
    h64 = h_arr.astype(np.float64, copy=False)
    l64 = l_arr.astype(np.float64, copy=False)
    c64 = c_arr.astype(np.float64, copy=False)
    dv64 = dv_arr.astype(np.float64, copy=False)

    px_fin = (
        vm
        & np.isfinite(o64)
        & np.isfinite(h64)
        & np.isfinite(l64)
        & np.isfinite(c64)
        & (o64 >= _FP32_MIN_POS_F64)
        & (h64 >= _FP32_MIN_POS_F64)
        & (l64 >= _FP32_MIN_POS_F64)
        & (c64 >= _FP32_MIN_POS_F64)
        & (o64 <= _FP32_MAX_F64)
        & (h64 <= _FP32_MAX_F64)
        & (l64 <= _FP32_MAX_F64)
        & (c64 <= _FP32_MAX_F64)
        & (h64 >= np.maximum(o64, c64))
        & (l64 <= np.minimum(o64, c64))
    )
    o32 = np.zeros(shape, dtype=np.float32)
    h32 = np.zeros(shape, dtype=np.float32)
    l32 = np.zeros(shape, dtype=np.float32)
    c32 = np.zeros(shape, dtype=np.float32)
    if bool(np.any(px_fin)):
        o32[px_fin] = o64[px_fin].astype(np.float32)
        h32[px_fin] = h64[px_fin].astype(np.float32)
        l32[px_fin] = l64[px_fin].astype(np.float32)
        c32[px_fin] = c64[px_fin].astype(np.float32)
        px_fin = (
            px_fin
            & np.isfinite(o32)
            & np.isfinite(h32)
            & np.isfinite(l32)
            & np.isfinite(c32)
            & (o32 > 0.0)
            & (h32 > 0.0)
            & (l32 > 0.0)
            & (c32 > 0.0)
            & (h32 >= np.maximum(o32, c32))
            & (l32 <= np.minimum(o32, c32))
        )
    vol_fin = vm & np.isfinite(dv64) & (dv64 >= 0.0)
    # Require strictly positive intraday range in BOTH FP64 and emitted FP32!
    ohlc_fresh = px_fin & rv & (h64 > l64) & (h32 > l32)

    presence_i8 = np.where(px_fin, ERA_FRESH, np.where(vm, ERA_MISSING, ERA_ABSENT)).astype(np.int8)
    ohlc_presence_i8 = np.where(
        ohlc_fresh, ERA_FRESH, np.where(vm, ERA_MISSING, ERA_ABSENT)
    ).astype(np.int8)
    volume_presence_i8 = np.where(vol_fin, ERA_FRESH, np.where(vm, ERA_MISSING, ERA_ABSENT)).astype(
        np.int8
    )

    ohlcv = np.zeros((*shape, 5), dtype=np.float32)
    if bool(np.any(px_fin)):
        ohlcv[..., 0][px_fin] = o32[px_fin]
        ohlcv[..., 3][px_fin] = c32[px_fin]
        flat_px = px_fin & (~ohlc_fresh)
        if bool(np.any(ohlc_fresh)):
            ohlcv[..., 1][ohlc_fresh] = h32[ohlc_fresh]
            ohlcv[..., 2][ohlc_fresh] = l32[ohlc_fresh]
        if bool(np.any(flat_px)):
            ohlcv[..., 1][flat_px] = c32[flat_px]
            ohlcv[..., 2][flat_px] = c32[flat_px]
    if bool(np.any(vol_fin)):
        ohlcv[..., 4][vol_fin] = np.log1p(dv64[vol_fin]).astype(np.float32)

    return {
        "enabled": True,
        "ohlcv_window": ohlcv,
        "presence_i8": presence_i8,
        "ohlc_presence_i8": ohlc_presence_i8,
        "volume_presence_i8": volume_presence_i8,
        "fm8_partition_ids": pids.astype(np.int64),
        "timestamps_ns": ts,
        "flat_bars_masked_count": int(np.sum(px_fin & (~ohlc_fresh))),
        "data_mode": "mode_a_pre2024",
    }


def build_cninfo_narrative_bridge_payload(
    *,
    session_epochs: Any,
    asset_ids: Any,
    avail_ts_ns: Any,
    decision_ts_ns: Any,
    raw_channel_values: Any,
    channel_names: Sequence[str],
    pub_ts_ns: Any | None = None,
    fm8_partition_ids: Any | None = None,
    source_paths: Sequence[str | Path] = (),
    max_allowed_epoch_day: int = DEV_END_EPOCH_DAY,
    enforce_discovery_seal: bool = True,
    forbid_reserve: bool = True,
    enabled: bool = True,
) -> dict[str, Any]:
    """Build compact FP32 causal payload for ``CausalNarrativeMicrostructureFuser`` (CNINFO 4ch).

    Enforces:
      - Market-scoped source allowlist (``quantmind_v15_dual_mask_csr_CN`` allowed under ``CN``;
        ``quantmind_v15_dual_mask_csr_US`` permanently rejected!).
      - Strict 4-channel unsigned CNINFO statutory allowlist (rejects ALL biased signed/media
        channels in ``CN_BANNED_QM_CHANNELS``).
      - Session-bound dual causal clock ``pub_ts_ns <= avail_ts_ns <= decision_ts_ns``
        (enforced BEFORE OFF return!).
      - ``HIST_0`` preservation (``asset_ids >= 0``), canonical ``FM8 == 35``, and honest
        ``ERA_ABSENT (-1)`` pre-2010 (``session_epoch < 14610``).
    """
    en = _require_strict_bool(enabled, "enabled")
    if isinstance(source_paths, (str, bytes, Path)):
        raise BridgeContractError(
            "source_paths must be a sequence of str/Path, not a scalar str/bytes/Path"
        )
    validated_sources = (
        validate_source_names_market_scoped(source_paths, market="CN")
        if source_paths
        else ("v15_clean_data_layer/full_dataset_overlays/quantmind_v15_dual_mask_csr_CN.parquet",)
    )
    validate_source_names_market_scoped(validated_sources, market="CN")

    if isinstance(channel_names, (str, bytes)):
        raise BridgeContractError("channel_names must be a sequence of str")
    cnames = tuple(_canonicalize_feature_name(c, "channel_names") for c in channel_names)
    banned_present = [c for c in cnames if c.lower() in CN_BANNED_QM_CHANNELS]
    if banned_present:
        raise BridgeSealBreachError(f"BIASED_CN_QUANTMIND_CHANNELS_FORBIDDEN: {banned_present}")
    if cnames != CN_STATUTORY_QM_CHANNELS:
        raise BridgeContractError(
            f"CN_STATUTORY_CHANNEL_CONTRACT_MISMATCH: expected exact 4 unsigned channels "
            f"{CN_STATUTORY_QM_CHANNELS}, got {cnames}"
        )

    epochs = validate_epoch_days_1d(
        session_epochs,
        max_allowed_epoch_day=max_allowed_epoch_day,
        enforce_discovery_seal=enforce_discovery_seal,
        forbid_reserve=forbid_reserve,
        require_strictly_increasing=False,
        label="session_epochs",
    )
    n_k = int(epochs.shape[0])
    aids = _as_strict_int_array(asset_ids, "asset_ids", expected_shape=(n_k,))
    active_aids = filter_active_asset_ids_preserve_hist0(aids)
    av_ts = _validate_strict_ts_ns_array(
        avail_ts_ns, "avail_ts_ns", expected_shape=(n_k,), require_positive=False
    )
    dec_ts = _validate_decision_ts_aligned_1d(decision_ts_ns, epochs, label="decision_ts_ns")
    pub_ts = (
        av_ts
        if pub_ts_ns is None
        else _validate_strict_ts_ns_array(
            pub_ts_ns, "pub_ts_ns", expected_shape=(n_k,), require_positive=False
        )
    )
    if n_k > 0:
        if bool(np.any((epochs >= 1) & (av_ts <= 0))):
            i0 = int(np.flatnonzero((epochs >= 1) & (av_ts <= 0))[0])
            raise BridgeSealBreachError(
                f"INVALID_MODERN_CLOCK[avail_ts_ns]: day={int(epochs[i0])} ts_ns={int(av_ts[i0])}"
            )
        if bool(np.any((epochs >= 1) & (pub_ts <= 0))):
            i0 = int(np.flatnonzero((epochs >= 1) & (pub_ts <= 0))[0])
            raise BridgeSealBreachError(
                f"INVALID_MODERN_CLOCK[pub_ts_ns]: day={int(epochs[i0])} ts_ns={int(pub_ts[i0])}"
            )
    vals = _as_strict_ieee_float_array(raw_channel_values, "raw_channel_values", expected_ndim=2)
    if tuple(vals.shape) != (n_k, 4):
        raise BridgeContractError(
            f"CN_STATUTORY_VALUES_SHAPE_MISMATCH: expected ({n_k}, 4), got {vals.shape}"
        )

    if fm8_partition_ids is not None:
        pids = validate_fm8_partition_ids_1d(
            fm8_partition_ids,
            n_k,
            allowed_ids=frozenset({FM8_CN_SINGLE_STOCK}),
            label="fm8_partition_ids",
        )
    else:
        pids = np.full((n_k,), FM8_CN_SINGLE_STOCK, dtype=np.int64)

    # Strict dual-clock causality BEFORE OFF return: pub_ts_ns <= arrival_ts_ns <= decision_ts_ns!
    if bool(np.any(pub_ts > av_ts)):
        i0 = int(np.flatnonzero(pub_ts > av_ts)[0])
        raise BridgeSealBreachError(
            f"DUAL_CLOCK_VIOLATION: pub_ts_ns={int(pub_ts[i0])} > arrival_ts_ns={int(av_ts[i0])}"
        )
    if bool(np.any(av_ts > dec_ts)):
        i0 = int(np.flatnonzero(av_ts > dec_ts)[0])
        raise BridgeSealBreachError(
            f"PIT_CLOCK_VIOLATION: arrival_ts_ns={int(av_ts[i0])} > "
            f"decision_ts_ns={int(dec_ts[i0])}"
        )

    if not en:
        return {
            "enabled": False,
            "surprise_scalars": vals,
            "event_valid": active_aids,
            "era_i8": np.full((n_k,), ERA_ABSENT, dtype=np.int8),
            "pub_ts_ns": pub_ts,
            "arrival_ts_ns": av_ts,
            "decision_ts_ns": dec_ts,
            "fm8_partition_ids": pids.astype(np.int16),
            "source_names": validated_sources,
        }

    in_era = epochs >= CN_QUANTMIND_STATUTORY_START_EPOCH_DAY
    v64 = vals.astype(np.float64, copy=False)
    row_finite = np.all(np.isfinite(v64), axis=1)
    row_nonneg = np.all(v64 >= 0.0, axis=1)
    event_valid = active_aids & in_era & row_finite & row_nonneg
    era_i8 = np.where(~in_era, ERA_ABSENT, np.where(event_valid, ERA_FRESH, ERA_MISSING)).astype(
        np.int8
    )

    scalars_f32 = np.zeros((n_k, 4), dtype=np.float32)
    if bool(np.any(event_valid)):
        scalars_f32[event_valid] = np.log1p(np.maximum(v64[event_valid], 0.0)).astype(np.float32)

    return {
        "enabled": True,
        "surprise_scalars": scalars_f32,
        "event_valid": event_valid,
        "era_i8": era_i8,
        "asset_ids": aids,
        "pub_ts_ns": pub_ts,
        "arrival_ts_ns": av_ts,
        "decision_ts_ns": dec_ts,
        "fm8_partition_ids": pids.astype(np.int16),
        "channel_names": CN_STATUTORY_QM_CHANNELS,
        "source_names": validated_sources,
    }


def _hash_framed_bytes(h: Any, tag: bytes, raw: bytes) -> None:
    """Append canonical type-tag + big-endian uint64 length + payload bytes."""
    h.update(tag)
    h.update(struct.pack(">Q", len(raw)))
    h.update(raw)


def _hash_canonical_value(h: Any, val: Any) -> None:
    """Recursively hash receipt values with injective type + length framing (ZERO repr!)."""
    if isinstance(val, np.ma.MaskedArray):
        raise BridgeSealBreachError(
            "MASKED_ARRAY_FORBIDDEN[receipt]: np.ma.MaskedArray is forbidden in bridge receipts"
        )
    if isinstance(val, memoryview):
        raise BridgeSealBreachError(
            "MEMORYVIEW_FORBIDDEN[receipt]: memoryview is forbidden in bridge receipts"
        )
    if val is None:
        _hash_framed_bytes(h, b"N", b"")
    elif isinstance(val, (bool, np.bool_)):
        _hash_framed_bytes(h, b"B", b"\x01" if bool(val) else b"\x00")
    elif isinstance(val, (int, np.integer)):
        _hash_framed_bytes(h, b"I", str(int(val)).encode("ascii"))
    elif isinstance(val, (float, np.floating)):
        _hash_framed_bytes(h, b"F", struct.pack(">d", float(val)))
    elif type(val) is str:
        _hash_framed_bytes(h, b"S", val.encode("utf-8"))
    elif isinstance(val, (bytes, bytearray)):
        _hash_framed_bytes(h, b"Y", bytes(val))
    elif isinstance(val, Path):
        _hash_framed_bytes(h, b"P", str(val).encode("utf-8"))
    elif isinstance(val, np.ndarray):
        if val.dtype == np.dtype(object):
            raise BridgeContractError(
                "UNSUPPORTED_RECEIPT_VALUE_TYPE: object ndarray cannot be canonically hashed"
            )
        h.update(b"A")
        _hash_framed_bytes(h, b"D", str(val.dtype).encode("utf-8"))
        h.update(struct.pack(">Q", val.ndim))
        for dim in val.shape:
            h.update(struct.pack(">Q", int(dim)))
        raw_b = np.ascontiguousarray(val).view(np.uint8).tobytes()
        _hash_framed_bytes(h, b"V", raw_b)
    elif isinstance(val, tuple):
        h.update(b"T")
        h.update(struct.pack(">Q", len(val)))
        for item in val:
            _hash_canonical_value(h, item)
    elif isinstance(val, list):
        h.update(b"L")
        h.update(struct.pack(">Q", len(val)))
        for item in val:
            _hash_canonical_value(h, item)
    elif isinstance(val, Mapping):
        h.update(b"M")
        h.update(struct.pack(">Q", len(val)))
        for k in sorted(val.keys(), key=lambda x: (type(x).__qualname__, str(x))):
            _hash_canonical_value(h, k)
            _hash_canonical_value(h, val[k])
    elif is_dataclass(val) and not isinstance(val, type):
        cls_tag = f"{type(val).__module__}.{type(val).__qualname__}".encode()
        flds = dataclass_fields(val)
        h.update(b"C")
        _hash_framed_bytes(h, b"N", cls_tag)
        h.update(struct.pack(">Q", len(flds)))
        for fld in flds:
            _hash_framed_bytes(h, b"S", fld.name.encode("utf-8"))
            _hash_canonical_value(h, getattr(val, fld.name))
    else:
        raise BridgeContractError(
            f"UNSUPPORTED_RECEIPT_VALUE_TYPE: {type(val).__qualname__} cannot be canonically hashed"
        )


def compute_bridge_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical injective length/type-framed SHA-256 over scalar/array/dataclass data."""
    if not isinstance(payload, Mapping):
        raise BridgeContractError(
            f"Receipt payload must be a Mapping, got {type(payload).__name__}"
        )
    h = hashlib.sha256()
    _hash_framed_bytes(h, b"V", BRIDGE_VERSION.encode("utf-8"))
    _hash_canonical_value(h, payload)
    return h.hexdigest()


__all__ = [
    "BANKRUPTCY_DELIST_QF_BIT_MASK",
    "BRIDGE_VERSION",
    "CN_BANNED_QM_CHANNELS",
    "CN_QUANTMIND_STATUTORY_START_EPOCH_DAY",
    "CN_STATUTORY_QM_CHANNELS",
    "CRYPTO_BLOCK_SPECS",
    "CRYPTO_FM8_PARTITION_IDS",
    "DAY_NS",
    "DEV_END_EPOCH_DAY",
    "DS1_LEGACY_TO_CANONICAL_FM8",
    "ERA_ABSENT",
    "ERA_FRESH",
    "ERA_MISSING",
    "FM8_CN_INDEX_ETF_HEDGE",
    "FM8_CN_INDEX_FUTURE_HEDGE",
    "FM8_CN_SINGLE_STOCK",
    "FM8_CRYPTO_PERP",
    "FM8_CRYPTO_SPOT",
    "FM8_US_CRSP_PORTFOLIO_1926",
    "FM8_US_INDEX_ETF_HEDGE",
    "FM8_US_INDEX_FUTURE_HEDGE",
    "FM8_US_SINGLE_STOCK",
    "LEGAL_FM8_PARTITION_IDS",
    "MAX_SEGMENT_GAP_DAYS",
    "MIN_VALID_EPOCH_DAY",
    "MIN_VALID_TS_NS",
    "MODE_B_EPOCH_DAY",
    "MULTISCALE_6TF_CRYPTO_WINDOWS",
    "MULTISCALE_6TF_EQUITY_WINDOWS",
    "MULTISCALE_6TF_FEAT_NAMES",
    "MULTISCALE_6TF_NAMES",
    "NONEXEC_CORRUPT_TARGET_QF_MASK",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "TRAIN_END_EPOCH_DAY",
    "BridgeContractError",
    "BridgeSealBreachError",
    "CausalMultiscale6TFStreamingState",
    "HorizonMaturityResult",
    "MarketBroadcastSlabV15_4",
    "MultiscaleOHLCV6TFOutput",
    "UnclippedEvalTapeResult",
    "assert_no_horizon_conflation",
    "blom_normal_scores_1d_fm8",
    "build_candle_visual_bridge_payload",
    "build_cninfo_narrative_bridge_payload",
    "build_unclipped_eval_tape_fp64",
    "compute_bridge_receipt_sha256",
    "compute_causal_multiscale_ohlcv_6tf",
    "compute_strict_horizon_maturity_mask_u8",
    "filter_active_asset_ids_preserve_hist0",
    "iso_date_to_epoch_day",
    "map_ds1_legacy_fm8_to_canonical",
    "sanitize_crypto_block_v15_4",
    "sanitize_market_broadcast_overlay_session",
    "unpack_bitpacked_block_mask",
    "validate_epoch_day_scalar",
    "validate_epoch_days_1d",
    "validate_fm8_partition_ids_1d",
    "validate_source_names_market_scoped",
]
