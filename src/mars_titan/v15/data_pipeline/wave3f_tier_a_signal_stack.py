#!/usr/bin/env python3
"""Wave 3F Tier-A Causal Signal Stack & Block-Coherent SSL Interleaver (`#1371`).

Implements the verified Wave 3F Part (c2) (`#1368`/`#1370`) and RC-3 (`#1366`) upgrades:
1. Clean `15 -> 36 -> 43` Channel-A builder restoring Wave 3C's `36`-dim `Sym-ChA-v2` +
   `A16..A17` + `size_resid_amihud` baseline and appending:
   - `5` Diamond Tier-A orthogonal `100%`-`INV-85-R2`-symmetric causal signals (`0` static GICS,
     `0` survivorship, `100%` B10 `2010..2016`, `0-ULP` FM-8 & Core/Tail isolation):
     `w3f_sec_idio_oc_1d`, `w3f_gk_vs_c2c_21d`, `w3f_neg_overnight_jump_share_21d`,
     `w3f_clv_1d_rev`, `w3f_sec_idio_mom_126_21`;
   - `2` causal `1m` market-broadcast regime-conditioned reversal interactions (`0`-XOR
     preserved because market scalars are cross-sectionally uniform):
     `w3f_inter_1m_roll_x_idio_rev5`, `w3f_inter_neg_1m_jv_x_idio_oc1`;
   - Dedicated `[T, 5]` orthogonal `1m` market-mode vector (`mean_bv_1m`, `w2_us_1m_jv_share`,
     `w2_us_1m_ofi`, `w2_us_1m_smart_money`, `w2_us_mkt_dd_252`) + full `[T, 7]` market context.
2. PyArrow pre-filtered (`<= 18627`, `0` Reserve) Tier-A `1m` market-broadcast loader with
   strict PIT UTC clock validation (`avail_ts_ns <= O_{t+1}` open cutoff `13:00 UTC`), Astra
   B10 train-support gating (`<= 17149`), and fail-closed rejection of Tier-B FINRA RegSHO and
   all Tier-C survivorship/non-PIT sources.
3. Block-coherent SSL interleaver `interleave_ds1_ds2_blocks_v3f` (`accum_steps`-aligned
   contiguous blocks curing Wave 3C's `99.90%` [`5,035/5,040`] SSL memory reset bug).
4. Session-dict enrichment helper `enrich_splits_with_wave3f_tier_a_signals` for zero-friction
   Wave 3F campaign runner integration.

Hard Seals:
- Zero top-level `torch` imports, zero bare `assert`s, strict IEEE-754 FP32/FP64 (`#1934`).
- Exact `0-ULP` reversible OFF (`enabled=False` -> bit-exact passthrough preserving `-0.0`,
  `0` params, `0` buffers, `0` RNG calls).
- Zero Mode B (`>= 19723`), zero EVAL (`> 18627`), zero Reserve (`13149..14609`), zero
  `scaler_train.json`, zero Tier-B FINRA, zero Tier-C survivorship sources.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import numpy as np
from scipy import stats

# ---------------------------------------------------------------------------
# Canonical Mode-A Seal Constants & Feature Schemas
# ---------------------------------------------------------------------------

MIN_MODE_A_EPOCH_DAY: int = -16071  # 1926-01-01 UTC (MIN MODE-A FLOOR)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (SEALED MODE B)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (MAX MODE-A DISCOVERY DAY)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC (EXACT TRAIN CUTOFF FOR ASTRA B10)
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 UTC (SEALED RESERVE START)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 UTC (SEALED RESERVE END)
DAY_NS: int = 86_400_000_000_000
# Strictly before NYSE/Nasdaq 09:28 ET (13:28/14:28 UTC) MOO auction cutoff on t+1:
# 13:00 UTC on t+1 admits 20:00 UTC (t) and 00:00 UTC (t+1) while blocking FINRA 13:30 UTC (t+1).
H_O2O_OPEN_CUTOFF_OFFSET_NS: int = 13 * 3600 * 1_000_000_000

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
DEFAULT_MAX_PREFLIGHT_ELEMENTS: int = 536_870_912
_PREFLIGHT_CHUNK_ELEMENTS: int = 8_388_608
_MAX_CONTAINER_DEPTH: int = 8
_EWM_DEN_FLOOR: float = 1e-100
_GAP_RESET_DEFAULT_DAYS: int = 30
_FP32_MAX_F64: float = float(np.finfo(np.float32).max)

_FORBIDDEN_DTYPE_TOKENS: tuple[str, ...] = (
    "float16",
    "bfloat16",
    "float8",
    "f16",
    "bf16",
    "e4m3",
    "e5m2",
)
_STRICT_ASCII_SOURCE_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_FORBIDDEN_SEALED_YEAR_RE = re.compile(
    r"(?<![a-z0-9])(200[6-9]|202[1-9])(?:(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])?)?(?![0-9])"
)
_COMPACT_SEALED_YYYYMMDD_RE = re.compile(
    r"(?<!\d)(?:200[6-9]|202[1-9])(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"
)
_FIVE_DIGIT_EPOCH_RE = re.compile(r"(?<![0-9])([1-9][0-9]{4})(?![0-9])")

CHANNEL_A_BASE_15_NAMES: tuple[str, ...] = tuple(f"sym_cha_base_{i:02d}" for i in range(15))

WAVE3C_EXTRA_21_NAMES: tuple[str, ...] = (
    "sym_oc_minus_mkt_oc_vol",
    "sym_r_id_5d",
    "sym_cmf_5d",
    "sym_pk_vs_rv_5d",
    "sym_gk_vs_c2c_21d",
    "sym_signed_semivar_21d",
    "sym_vol_surp_x_r1_5d",
    "sym_idio_rev5_x_amihud21",
    "sym_clv1_x_noise_er10",
    "sym_ffd_centered_035_64",
    "sym_on_id_spread_21d",
    "sym_np_vr_log_5d",
    "sym_np_kaufman_eff_10d",
    "sym_np_spec_entropy_32d",
    "amihud_21d_size_resid",
    "rel_peer_resid_rev_5d",
    "rel_bellwether_lead_1d",
    "rel_peer_mom_5d",
    "rel_peer_mom_21d",
    "rel_disp_gated_rev_1d",
    "rel_asymmetric_rect_rmt_lead_1d",
)

WAVE3F_MICRO5_NAMES: tuple[str, ...] = (
    "w3f_sec_idio_oc_1d",
    "w3f_gk_vs_c2c_21d",
    "w3f_neg_overnight_jump_share_21d",
    "w3f_clv_1d_rev",
    "w3f_sec_idio_mom_126_21",
)

WAVE3F_INTER2_NAMES: tuple[str, ...] = (
    "w3f_inter_1m_roll_x_idio_rev5",
    "w3f_inter_neg_1m_jv_x_idio_oc1",
)

WAVE3F_EXTRA_7_NAMES: tuple[str, ...] = WAVE3F_MICRO5_NAMES + WAVE3F_INTER2_NAMES

CHANNEL_A_43_NAMES: tuple[str, ...] = (
    CHANNEL_A_BASE_15_NAMES + WAVE3C_EXTRA_21_NAMES + WAVE3F_EXTRA_7_NAMES
)

WAVE3F_MKT_1M_5_NAMES: tuple[str, ...] = (
    "mean_bv_1m",
    "w2_us_1m_jv_share",
    "w2_us_1m_ofi",
    "w2_us_1m_smart_money",
    "w2_us_mkt_dd_252",
)

WAVE3F_MKT_1M_GATE2_NAMES: tuple[str, ...] = (
    "w2_us_1m_roll_spread",
    "mean_rs_neg",
)

WAVE3F_MKT_1M_7_NAMES: tuple[str, ...] = WAVE3F_MKT_1M_5_NAMES + WAVE3F_MKT_1M_GATE2_NAMES

# Fail-closed banned provenance substrings (delimiter-collapsed AND separator-free checked!)
_BANNED_SOURCE_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    # Mode B / EVAL / OMNI / non-PIT / precomputed train scalers
    ("scaler_train", "PRECOMPUTED_SCALER_TRAIN_BANNED"),
    ("mode_b", "MODE_B_SEALED_SOURCE_BANNED"),
    ("modeb", "MODE_B_SEALED_SOURCE_BANNED"),
    ("holdout_2024", "MODE_B_HOLDOUT_2024_BANNED"),
    ("lake_2024", "MODE_B_LAKE_2024_BANNED"),
    ("preds_eval", "EVAL_PREDS_SOURCE_BANNED"),
    ("eval_holdout", "EVAL_HOLDOUT_SOURCE_BANNED"),
    ("omni_5fam", "OMNI_ENSEMBLE_SOURCE_BANNED"),
    ("omni_panel", "OMNI_ENSEMBLE_SOURCE_BANNED"),
    # Tier-B Deferred FINRA RegSHO (B10=FAIL: 0 train obs <= 17149 + MOO PIT lag1 kills alpha)
    ("finra_cnms_symbol_daily", "TIER_B_FINRA_B10_FAIL_AND_MOO_PIT_BANNED"),
    ("finra_cnms_market_breadth", "TIER_B_FINRA_B10_FAIL_BANNED"),
    ("finra_shortflow", "TIER_B_FINRA_B10_FAIL_BANNED"),
    ("finra_regsho", "TIER_B_FINRA_B10_FAIL_BANNED"),
    # Tier-C Hard-Banned Survivorship / Non-PIT Traps
    ("intraday_10tf_v2", "TIER_C_P0_SURV_1_INTRADAY_10TF_V2_BANNED"),
    ("intraday_traj_v2", "TIER_C_P0_SURV_1_INTRADAY_TRAJ_V2_BANNED"),
    ("per_asset_session_rescued", "TIER_C_PER_ASSET_1M_RESCUED_SURVIVORSHIP_BANNED"),
    ("us_2000_2023_rescued", "TIER_C_US_1M_RESCUED_150SYM_SURVIVORSHIP_BANNED"),
    ("cn_2006_2023_rescued", "TIER_C_CN_1M_RESCUED_SURVIVORSHIP_BANNED"),
    ("rescued_fp32", "TIER_C_RESCUED_FP32_SURVIVORSHIP_BANNED"),
    ("static_gics", "TIER_C_STATIC_GICS_NON_PIT_BANNED"),
    ("static_sic", "TIER_C_STATIC_SIC_NON_PIT_BANNED"),
    ("sector_taxonomy", "TIER_C_STATIC_SECTOR_ORACLE_BANNED"),
    ("company_tickers", "TIER_C_SEC_CURRENT_SNAPSHOT_TICKER_RECYCLING_BANNED"),
    ("etf_fund_other", "TIER_C_DELISTED_FALLBACK_ORACLE_BANNED"),
    ("quantmind_v15_dual_mask_csr", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("quantmind_csr", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("quantmind", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("raw_qm", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("z_qm", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("price_raw", "TIER_C_PRICE_RAW_SPLIT_SURVIVORSHIP_BANNED"),
    ("v14_fund_compact", "TIER_C_ZERO_PADDED_FUNDAMENTALS_BANNED"),
    ("fund_compact", "TIER_C_ZERO_PADDED_FUNDAMENTALS_BANNED"),
    ("vix1d", "TIER_C_VIX1D_B10_FAIL_BANNED"),
    ("bamlc0a0cm", "TIER_C_BAML_IG_B10_FAIL_BANNED"),
    ("bamlh0a0hym2", "TIER_C_BAML_HY_B10_FAIL_BANNED"),
    ("crypto_1m_causal_prefix", "TIER_C_CRYPTO_1M_PREFIX_BANNED"),
    ("crypto_binance_vision_1m_30m", "TIER_C_CRYPTO_BVISION_BANNED"),
    ("funding_per_symbol", "TIER_C_20SYM_SURVIVOR_FUNDING_BANNED"),
    ("20sym", "TIER_C_20SYM_SURVIVOR_BANNED"),
    ("us_revised_proxy_macro_non_pit", "TIER_C_NON_PIT_MACRO_BANNED"),
    ("em_cn_buybacks_outcome", "TIER_C_BUYBACK_OUTCOME_LEAK_BANNED"),
    ("delisting_post_exit_sec_followups", "TIER_C_POST_EXIT_LABEL_ONLY_BANNED"),
    # Unsealed / proprietary / non-PIT external feeds
    ("optionmetrics", "TIER_C_OPTIONMETRICS_NON_PIT_BANNED"),
    ("polygon", "TIER_C_POLYGON_UNVERIFIED_SOURCE_BANNED"),
    ("bloomberg", "TIER_C_BLOOMBERG_PROPRIETARY_BANNED"),
    ("taq", "TIER_C_TAQ_UNSEALED_BANNED"),
)

_BANNED_EXACT_TOKENS: frozenset[str] = frozenset(
    {
        "amex",
        "bloomberg",
        "eval",
        "finra",
        "gics",
        "modeb",
        "omni",
        "optionmetrics",
        "polygon",
        "reserve",
        "sic",
        "taq",
    }
)

__all__ = [
    "CHANNEL_A_43_NAMES",
    "CHANNEL_A_BASE_15_NAMES",
    "DEV_END_EPOCH_DAY",
    "MIN_MODE_A_EPOCH_DAY",
    "MODE_B_EPOCH_DAY",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "TRAIN_END_EPOCH_DAY",
    "WAVE3C_EXTRA_21_NAMES",
    "WAVE3F_EXTRA_7_NAMES",
    "WAVE3F_INTER2_NAMES",
    "WAVE3F_MICRO5_NAMES",
    "WAVE3F_MKT_1M_5_NAMES",
    "WAVE3F_MKT_1M_7_NAMES",
    "WAVE3F_MKT_1M_GATE2_NAMES",
    "BlockInterleaveReceipt",
    "BlockInterleaveResult",
    "Wave3FSignalContractError",
    "Wave3FSignalSealError",
    "Wave3FTierASignalConfig",
    "Wave3FTierASignalResult",
    "build_wave3f_tier_a_signal_stack",
    "enrich_splits_with_wave3f_tier_a_signals",
    "interleave_ds1_ds2_blocks_v3f",
    "load_tier_a_1m_market_overlays_mode_a",
    "validate_mode_a_epochs",
    "validate_wave3f_source_names",
]


# ---------------------------------------------------------------------------
# Typed Fail-Closed Exceptions (ZERO Bare Asserts)
# ---------------------------------------------------------------------------


class Wave3FSignalSealError(ValueError):
    """Raised pre-materialization on Mode-B, EVAL, Reserve, PIT, B10, or source breaches."""


class Wave3FSignalContractError(ValueError):
    """Raised on precision (#1934), MaskedArray, wrapper, shape, or budget violations."""


# ---------------------------------------------------------------------------
# Strict Pre-Materialization Closed-Allowlist Validators
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) in (bool, np.bool_):
        return bool(val)
    raise Wave3FSignalContractError(f"{name} must be a strict bool, got {type(val).__name__}")


def _require_strict_int(val: Any, name: str) -> int:
    if type(val) in (bool, np.bool_) or not (type(val) is int or isinstance(val, np.integer)):
        raise Wave3FSignalContractError(
            f"{name} must be a strict integer scalar, got {type(val).__name__}"
        )
    out = int(val)
    if out < INT64_MIN or out > INT64_MAX:
        raise Wave3FSignalSealError(f"INT64_RANGE_EXCEEDED[{name}]: {out}")
    return out


def _normalize_closed_input_tree(
    obj: Any,
    name: str,
    *,
    mode: str,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
) -> Any:
    """Zero-copy closed concrete-type allowlist with bounded DAG memoization.

    Rejects `MaskedArray`, `memoryview`, `object` arrays, custom `Sequence`/`__array__`/buffer
    wrappers, low-precision floats (`float16`/`bfloat16`/`float8`), `bool` disguised as numbers,
    and oversized inputs BEFORE `np.asarray` materialization.
    """
    cnt = [0]
    memo: dict[int, tuple[int, int]] = {}
    memo_cap = 4096

    def _walk(node: Any, depth: int) -> tuple[int, int]:
        if isinstance(node, np.ma.MaskedArray):
            raise Wave3FSignalSealError(
                f"MASKED_ARRAY_FORBIDDEN[{name}]: MaskedArray can smuggle sealed values"
            )
        if isinstance(node, memoryview):
            raise Wave3FSignalSealError(
                f"MEMORYVIEW_FORBIDDEN[{name}]: memoryview bypasses MaskedArray/dtype seals"
            )
        t_node = type(node)
        if t_node in (list, tuple, np.ndarray):
            cached = memo.get(id(node))
            if cached is not None:
                sub_count, sub_h = cached
                if depth + sub_h > _MAX_CONTAINER_DEPTH:
                    raise Wave3FSignalContractError(
                        f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                    )
                cnt[0] += sub_count
                if cnt[0] > max_elements:
                    raise Wave3FSignalContractError(
                        f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: "
                        f"({cnt[0]:,} > {max_elements:,})"
                    )
                return sub_count, sub_h

        if t_node is np.ndarray:
            n_el = int(math.prod(node.shape)) if node.ndim > 0 else 1
            cnt[0] += n_el
            if cnt[0] > max_elements:
                raise Wave3FSignalContractError(
                    f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: ({cnt[0]:,} > {max_elements:,})"
                )
            if node.dtype == np.dtype(object):
                if depth >= _MAX_CONTAINER_DEPTH:
                    raise Wave3FSignalContractError(
                        f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                    )
                for elem in node.flat:
                    _walk(elem, depth + 1)
                raise Wave3FSignalContractError(
                    f"OBJECT_ARRAY_FORBIDDEN[{name}]: object ndarray is forbidden"
                )
            if mode == "float":
                if node.dtype.kind == "b":
                    raise Wave3FSignalContractError(
                        f"BOOL_DISGUISED_AS_FLOAT[{name}]: boolean ndarray forbidden"
                    )
                dt_name = str(node.dtype.name).lower()
                for tok in _FORBIDDEN_DTYPE_TOKENS:
                    if tok in dt_name:
                        raise Wave3FSignalContractError(
                            f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {node.dtype}; "
                            "strict FP32/FP64 only"
                        )
                if node.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                    raise Wave3FSignalContractError(
                        f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: got {node.dtype}"
                    )
            elif mode == "int":
                if node.dtype.kind == "b":
                    raise Wave3FSignalContractError(
                        f"BOOL_DISGUISED_AS_INT[{name}]: boolean ndarray forbidden"
                    )
                if node.dtype.kind not in ("i", "u"):
                    raise Wave3FSignalContractError(
                        f"INTEGER_ARRAY_REQUIRED[{name}]: got {node.dtype}"
                    )
            elif mode == "bool":
                if node.dtype not in (np.dtype(np.bool_), np.dtype(np.uint8)):
                    raise Wave3FSignalContractError(
                        f"STRICT_BOOL_MASK_REQUIRED[{name}]: expected bool/uint8, got {node.dtype}"
                    )
            else:
                raise Wave3FSignalContractError(f"Unknown validation mode={mode!r}")
            if len(memo) < memo_cap:
                memo[id(node)] = (n_el, 0)
            return n_el, 0

        if t_node in (list, tuple):
            if depth >= _MAX_CONTAINER_DEPTH:
                raise Wave3FSignalContractError(
                    f"CONTAINER_NESTING_TOO_DEEP[{name}]: depth > {_MAX_CONTAINER_DEPTH}"
                )
            if len(node) > max_elements:
                raise Wave3FSignalContractError(
                    f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: "
                    f"length ({len(node):,} > {max_elements:,})"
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

        cnt[0] += 1
        if cnt[0] > max_elements:
            raise Wave3FSignalContractError(
                f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: ({cnt[0]:,} > {max_elements:,})"
            )
        if mode == "float":
            if t_node in (bool, np.bool_):
                raise Wave3FSignalContractError(
                    f"BOOL_DISGUISED_AS_FLOAT[{name}]: boolean element forbidden"
                )
            if t_node in (float, np.float32, np.float64):
                return 1, 0
            if isinstance(node, np.generic):
                dt = np.dtype(t_node)
                dt_name = str(dt.name).lower()
                for tok in _FORBIDDEN_DTYPE_TOKENS:
                    if tok in dt_name:
                        raise Wave3FSignalContractError(
                            f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {dt}; "
                            "strict FP32/FP64 only"
                        )
                raise Wave3FSignalContractError(
                    f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: got scalar {dt}"
                )
            raise Wave3FSignalContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} not in closed allowlist"
            )
        if mode == "int":
            if t_node in (bool, np.bool_):
                raise Wave3FSignalContractError(
                    f"BOOL_DISGUISED_AS_INT[{name}]: boolean element forbidden"
                )
            if t_node is int or (isinstance(node, np.integer) and t_node is not np.bool_):
                return 1, 0
            raise Wave3FSignalContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} not in closed int allowlist"
            )
        if mode == "bool":
            if t_node in (bool, np.bool_, np.uint8):
                return 1, 0
            raise Wave3FSignalContractError(
                f"UNSUPPORTED_INPUT_TYPE[{name}]: {t_node.__qualname__} "
                "not in closed bool allowlist"
            )
        raise Wave3FSignalContractError(f"Unknown validation mode={mode!r}")

    _walk(obj, 0)
    return obj


def _as_strict_fp64(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    clean = _normalize_closed_input_tree(raw, name, mode="float")
    arr = clean if type(clean) is np.ndarray else np.asarray(clean, dtype=np.float64)
    if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise Wave3FSignalContractError(
            f"STRICT_IEEE_FP32_FP64_REQUIRED[{name}]: materialized {arr.dtype}"
        )
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3FSignalContractError(
            f"{name} expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3FSignalContractError(
            f"{name} expected shape={expected_shape}, got shape={arr.shape}"
        )
    return arr.astype(np.float64, copy=False)


def _chunked_uint64_exceeds_int64_max(arr: np.ndarray) -> bool:
    """Bounded-RAM `8M`-element chunked uint64 range check (`<= INT64_MAX`)."""
    flat = arr.ravel()
    n = int(flat.size)
    for start in range(0, n, _PREFLIGHT_CHUNK_ELEMENTS):
        chunk = flat[start : start + _PREFLIGHT_CHUNK_ELEMENTS]
        if chunk.size > 0 and int(np.max(chunk)) > INT64_MAX:
            return True
    return False


def _chunked_has_non_binary_uint8(arr: np.ndarray) -> bool:
    """Bounded-RAM `8M`-element chunked check that uint8 mask lies strictly in `{0, 1}`."""
    flat = arr.ravel()
    n = int(flat.size)
    for start in range(0, n, _PREFLIGHT_CHUNK_ELEMENTS):
        chunk = flat[start : start + _PREFLIGHT_CHUNK_ELEMENTS]
        if chunk.size > 0 and bool(np.any(chunk > 1)):
            return True
    return False


def _chunked_any_nonfinite(arr: np.ndarray) -> bool:
    """Bounded-RAM `8M`-element chunked non-finite detector for full Mode-A panels."""
    flat = arr.ravel()
    n = int(flat.size)
    for start in range(0, n, _PREFLIGHT_CHUNK_ELEMENTS):
        chunk = flat[start : start + _PREFLIGHT_CHUNK_ELEMENTS]
        if chunk.size > 0 and not bool(np.all(np.isfinite(chunk))):
            return True
    return False


def _as_strict_int64(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    clean = _normalize_closed_input_tree(raw, name, mode="int")
    arr = clean if type(clean) is np.ndarray else np.asarray(clean, dtype=np.int64)
    if arr.dtype.kind not in ("i", "u"):
        raise Wave3FSignalContractError(f"INTEGER_ARRAY_REQUIRED[{name}]: got {arr.dtype}")
    if arr.dtype == np.dtype(np.uint64) and _chunked_uint64_exceeds_int64_max(arr):
        raise Wave3FSignalSealError(f"INT64_OVERFLOW[{name}]: uint64 value exceeds INT64_MAX")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3FSignalContractError(
            f"{name} expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3FSignalContractError(
            f"{name} expected shape={expected_shape}, got shape={arr.shape}"
        )
    return arr.astype(np.int64, copy=False)


def _as_strict_bool(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    clean = _normalize_closed_input_tree(raw, name, mode="bool")
    arr = clean if type(clean) is np.ndarray else np.asarray(clean)
    if arr.dtype == np.dtype(np.uint8):
        if _chunked_has_non_binary_uint8(arr):
            raise Wave3FSignalContractError(
                f"NON_BINARY_UINT8_MASK[{name}]: values outside {{0, 1}}"
            )
        arr = arr.astype(np.bool_, copy=False)
    elif arr.dtype != np.dtype(np.bool_):
        raise Wave3FSignalContractError(f"STRICT_BOOL_MASK_REQUIRED[{name}]: got {arr.dtype}")
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3FSignalContractError(
            f"{name} expected ndim={expected_ndim}, got shape={arr.shape}"
        )
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3FSignalContractError(
            f"{name} expected shape={expected_shape}, got shape={arr.shape}"
        )
    return arr


# ---------------------------------------------------------------------------
# Strict Source Provenance & Mode-A Temporal / PIT Validators
# ---------------------------------------------------------------------------


def _canonicalize_ascii_source(raw: Any, label: str) -> str:
    if type(raw) is not str:
        raise Wave3FSignalContractError(f"{label} must be str, got {type(raw).__name__}")
    cur = raw.strip()
    if not cur:
        raise Wave3FSignalContractError(f"{label} must be non-empty")
    for _ in range(8):
        try:
            nxt = unquote(cur, errors="strict")
        except UnicodeDecodeError as exc:
            raise Wave3FSignalSealError(
                f"INVALID_PERCENT_ENCODING[{label}]: malformed UTF-8"
            ) from exc
        if nxt == cur:
            break
        cur = nxt
    cur = unicodedata.normalize("NFKC", cur).strip()
    for ch in cur:
        if unicodedata.category(ch) in ("Cc", "Cf", "Mn", "Mc", "Me"):
            raise Wave3FSignalSealError(
                f"FORBIDDEN_UNICODE_CONTROL_OR_COMBINING[{label}]: U+{ord(ch):04X}"
            )
    if "~" in cur:
        raise Wave3FSignalSealError(f"HOME_TILDE_PATH_BANNED[{label}]: {cur!r}")
    if not _STRICT_ASCII_SOURCE_RE.fullmatch(cur):
        raise Wave3FSignalSealError(f"NON_ASCII_OR_UNSAFE_SOURCE_NAME[{label}]: {cur!r}")
    if ".." in cur:
        raise Wave3FSignalSealError(f"PATH_TRAVERSAL_BANNED[{label}]: {cur!r}")
    return cur


def validate_wave3f_source_names(source_names: Sequence[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Fail-closed source validator banning Mode B, EVAL, OMNI, Tier-B FINRA, and Tier-C traps."""
    if type(source_names) not in (list, tuple):
        raise Wave3FSignalContractError(
            f"source_names must be list or tuple of str, got {type(source_names).__name__}"
        )
    if len(source_names) == 0:
        raise Wave3FSignalContractError("source_names must be non-empty")
    cleaned: list[str] = []
    for idx, raw in enumerate(source_names):
        canon = _canonicalize_ascii_source(raw, f"source_names[{idx}]")
        low = canon.lower()
        collapsed = _TOKEN_SPLIT_RE.sub("_", low).strip("_")
        nosep = _TOKEN_SPLIT_RE.sub("", low)
        tokens = set(collapsed.split("_")) if collapsed else set()
        if "eval_" in low or "omni_" in low:
            raise Wave3FSignalSealError(
                f"BANNED_EVAL_OR_OMNI_PREFIX_SOURCE: banned source {canon!r}"
            )
        for pat, code in _BANNED_SOURCE_SUBSTRINGS:
            pat_nosep = pat.replace("_", "")
            if pat in collapsed or pat_nosep in nosep:
                raise Wave3FSignalSealError(f"{code}: banned source {canon!r}")
        for tok in _BANNED_EXACT_TOKENS:
            if tok in tokens:
                raise Wave3FSignalSealError(
                    f"BANNED_EXACT_SOURCE_TOKEN[{tok.upper()}]: banned source {canon!r}"
                )
        if _COMPACT_SEALED_YYYYMMDD_RE.search(low):
            raise Wave3FSignalSealError(f"BANNED_COMPACT_SEALED_DATE: banned source {canon!r}")
        yr_m = _FORBIDDEN_SEALED_YEAR_RE.search(low)
        if yr_m is not None:
            raise Wave3FSignalSealError(
                f"BANNED_SEALED_YEAR_SOURCE[{yr_m.group(1)}]: banned source {canon!r}"
            )
        for ep_m in _FIVE_DIGIT_EPOCH_RE.finditer(low):
            ep_val = int(ep_m.group(1))
            if (RESERVE_START_EPOCH_DAY <= ep_val <= RESERVE_END_EPOCH_DAY) or (
                ep_val > DEV_END_EPOCH_DAY
            ):
                raise Wave3FSignalSealError(
                    f"BANNED_SEALED_EPOCH_SOURCE[{ep_val}]: banned source {canon!r}"
                )
        cleaned.append(canon)
    return tuple(cleaned)


def validate_mode_a_epochs(
    session_epochs: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    forbid_reserve_bridging: bool = True,
) -> np.ndarray:
    """Validate strictly increasing Mode-A days (`[-16071..18627]`, `0` Reserve/EVAL/Mode B)."""
    max_d = _require_strict_int(max_allowed_day, "max_allowed_day")
    forbid_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    forbid_bridge = _require_strict_bool(forbid_reserve_bridging, "forbid_reserve_bridging")
    if not forbid_res:
        raise Wave3FSignalSealError("RESERVE_SEAL_CANNOT_BE_DISABLED: forbid_reserve must be True")
    if max_d < MIN_MODE_A_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"MIN_EPOCH_FLOOR_BREACH: max_allowed_day={max_d} < {MIN_MODE_A_EPOCH_DAY}"
        )
    if RESERVE_START_EPOCH_DAY <= max_d <= RESERVE_END_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"RESERVE_CAP_BREACH: max_allowed_day={max_d} inside Reserve "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if max_d >= MODE_B_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"MODE_B_SEAL_BREACH: max_allowed_day={max_d} >= {MODE_B_EPOCH_DAY}"
        )
    if max_d > DEV_END_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"EVAL_SEAL_BREACH: max_allowed_day={max_d} > {DEV_END_EPOCH_DAY}"
        )
    ep = _as_strict_int64(session_epochs, "session_epochs", expected_ndim=1)
    if ep.size < 2:
        raise Wave3FSignalContractError(f"session_epochs requires >= 2 sessions, got {ep.size}")
    if bool(np.any(np.diff(ep) <= 0)):
        raise Wave3FSignalContractError("session_epochs must be strictly increasing")
    min_obs = int(ep[0])
    if min_obs < MIN_MODE_A_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"MIN_EPOCH_FLOOR_BREACH: min day {min_obs} < {MIN_MODE_A_EPOCH_DAY}"
        )
    max_obs = int(ep[-1])
    if max_obs >= MODE_B_EPOCH_DAY:
        raise Wave3FSignalSealError(f"MODE_B_EPOCH_BREACH: max day {max_obs} >= 19723")
    if max_obs > max_d:
        raise Wave3FSignalSealError(f"MODE_A_CAP_BREACH: max day {max_obs} > {max_d}")
    if bool(np.any((ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY))):
        raise Wave3FSignalSealError("RESERVE_2006_2009_SEAL_BREACH: forbidden Reserve epoch")
    if (
        forbid_bridge
        and bool(np.any(ep < RESERVE_START_EPOCH_DAY))
        and bool(np.any(ep > RESERVE_END_EPOCH_DAY))
    ):
        raise Wave3FSignalSealError(
            "RESERVE_BRIDGING_SEAL_BREACH: epochs bridge across sealed Reserve "
            "[13149..14609] without explicit gap-reset handling"
        )
    return ep


# ---------------------------------------------------------------------------
# Numerical Primitives (`INV-85-R2` Exact Scale Invariance + Subnormal Guard)
# ---------------------------------------------------------------------------


def _exact_log_ratio_fp64(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Scale-exact `log(num / den)` via `frexp` + `log1p` (`0-ULP` for `2^k` scales)."""
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    n_s = np.where(ok, num, 1.0)
    d_s = np.where(ok, den, 1.0)
    mn, en = np.frexp(n_s)
    md, ed = np.frexp(d_s)
    # mn, md in [0.5, 1.0) -> ratio in (0.5, 2.0), log1p((mn - md)/md) maximizes precision!
    res = (en - ed).astype(np.float64) * math.log(2.0) + np.log1p((mn - md) / md)
    return np.where(ok, res, np.nan)


def _exact_clv_fp64(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray) -> np.ndarray:
    """Scale-exact Close Location Value `((C - L) - (H - C)) / (H - L)` in `[-1, 1]`."""
    ok = (
        np.isfinite(hi)
        & np.isfinite(lo)
        & np.isfinite(cl)
        & (hi > 0.0)
        & (lo > 0.0)
        & (cl > 0.0)
        & (hi >= lo)
    )
    h_s = np.where(ok, hi, 1.0)
    l_s = np.where(ok, lo, 1.0)
    c_s = np.where(ok, cl, 1.0)
    _, eh = np.frexp(h_s)
    # Rescale by 2^(-eh) so hi in [0.5, 1.0) — prevents overflow/underflow at 1e±150!
    mh = np.ldexp(h_s, -eh)
    ml = np.ldexp(l_s, -eh)
    mc = np.ldexp(c_s, -eh)
    rng = mh - ml
    non_flat = ok & (rng > 1e-12)
    val = np.where(non_flat, ((mc - ml) - (mh - mc)) / np.where(non_flat, rng, 1.0), 0.0)
    return np.where(ok, np.clip(val, -1.0, 1.0), np.nan)


def _ewm_causal_subnormal_safe(
    arr: np.ndarray,
    session_epochs: np.ndarray,
    *,
    halflife: float,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
) -> np.ndarray:
    """Strictly causal EWM with gap reset (>30d) and `_EWM_DEN_FLOOR` subnormal decay pause."""
    n_t, n_a = arr.shape
    alpha = 1.0 - math.exp(-math.log(2.0) / float(halflife))
    decay = 1.0 - alpha
    out = np.full((n_t, n_a), np.nan, dtype=np.float64)
    num = np.zeros(n_a, dtype=np.float64)
    den = np.zeros(n_a, dtype=np.float64)
    for t in range(n_t):
        if t > 0 and int(session_epochs[t] - session_epochs[t - 1]) > gap_reset_days:
            num.fill(0.0)
            den.fill(0.0)
        row = arr[t]
        ok = np.isfinite(row)
        # Pause decay when den <= _EWM_DEN_FLOOR on missing bars to prevent subnormal stall
        do_decay = ok | (den > _EWM_DEN_FLOOR)
        num = np.where(do_decay, num * decay, num)
        den = np.where(do_decay, den * decay, den)
        num = np.where(ok, num + alpha * np.where(ok, row, 0.0), num)
        den = np.where(ok, den + alpha, den)
        valid = den > 0.0
        out[t] = np.where(valid, num / np.where(valid, den, 1.0), np.nan)
    return out


def _rolling_sum_gap_safe(
    arr: np.ndarray,
    session_epochs: np.ndarray,
    *,
    window: int,
    min_obs: int,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
) -> np.ndarray:
    """Strictly causal trailing sum resetting cleanly across calendar gaps > `gap_reset_days`."""
    n_t, n_a = arr.shape
    out = np.full((n_t, n_a), np.nan, dtype=np.float64)
    seg_start = 0
    for t in range(n_t):
        if t > 0 and int(session_epochs[t] - session_epochs[t - 1]) > gap_reset_days:
            seg_start = t
        lo = max(seg_start, t - window + 1)
        win = arr[lo : t + 1]
        ok = np.isfinite(win)
        cnt = ok.sum(axis=0)
        s = np.where(ok, win, 0.0).sum(axis=0)
        out[t] = np.where(cnt >= min_obs, s, np.nan)
    return out


def _rolling_mean_std_gap_safe(
    arr: np.ndarray,
    session_epochs: np.ndarray,
    *,
    window: int,
    min_obs: int,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal gap-safe trailing (sum, std) pair for residual momentum."""
    n_t, n_a = arr.shape
    out_sum = np.full((n_t, n_a), np.nan, dtype=np.float64)
    out_std = np.full((n_t, n_a), np.nan, dtype=np.float64)
    seg_start = 0
    for t in range(n_t):
        if t > 0 and int(session_epochs[t] - session_epochs[t - 1]) > gap_reset_days:
            seg_start = t
        lo = max(seg_start, t - window + 1)
        win = arr[lo : t + 1]
        ok = np.isfinite(win)
        cnt = ok.sum(axis=0)
        w_clean = np.where(ok, win, 0.0)
        s1 = w_clean.sum(axis=0)
        mu = s1 / np.maximum(cnt, 1)
        diff = np.where(ok, win - mu[None, :], 0.0)
        var = (diff * diff).sum(axis=0) / np.maximum(cnt, 1)
        valid = cnt >= min_obs
        out_sum[t] = np.where(valid, s1, np.nan)
        out_std[t] = np.where(valid, np.sqrt(np.maximum(var, 0.0)), np.nan)
    return out_sum, out_std


def _collapse_non_chaining_ties(vals: np.ndarray, *, tol: float = 1e-11) -> np.ndarray:
    """Collapse non-chaining IEEE-754 near-ties so `P -> c * P` never splits identical ranks."""
    n = vals.size
    if n < 2:
        return vals.copy()
    order = np.argsort(vals, kind="mergesort")
    sv = vals[order].copy()
    i = 0
    while i < n:
        j = i + 1
        base = sv[i]
        while j < n:
            scale = max(1.0, abs(base), abs(sv[j]))
            if abs(sv[j] - base) <= tol * scale:
                j += 1
            else:
                break
        if j - i > 1:
            sv[i:j] = base
        i = j
    out = np.empty_like(vals)
    out[order] = sv
    return out


def _tie_safe_blom_row_fm8(
    row: np.ndarray,
    valid: np.ndarray,
    fm8_ids: np.ndarray,
    core_mask: np.ndarray | None,
    *,
    enforce_core_anchor: bool,
) -> np.ndarray:
    """FM-8 partition-isolated & Core-anchored Blom Rank-Gauss (`0-ULP` Core/Tail & FM-8)."""
    n_a = row.size
    out = np.zeros(n_a, dtype=np.float64)
    uniq_pids = np.unique(fm8_ids[fm8_ids >= 0])
    for pid in uniq_pids:
        p_m = (fm8_ids == pid) & valid & np.isfinite(row)
        if not bool(np.any(p_m)):
            continue
        if enforce_core_anchor and core_mask is not None:
            c_m = p_m & core_mask
            t_m = p_m & (~core_mask)
            n_c = int(c_m.sum())
            if n_c >= 2:
                v_c = _collapse_non_chaining_ties(row[c_m])
                r_c = stats.rankdata(v_c, method="average")
                p_c = (r_c - 0.375) / (float(n_c) + 0.25)
                out[c_m] = stats.norm.ppf(np.clip(p_c, 1e-6, 1.0 - 1e-6))
                if bool(np.any(t_m)):
                    # Map Tail strictly against frozen sorted Core anchor (0-ULP Core isolation!)
                    sv_c = np.sort(v_c)
                    v_t = row[t_m]
                    eps_t = 1e-11 * np.maximum(1.0, np.abs(v_t))
                    lo_idx = np.searchsorted(sv_c, v_t - eps_t, side="left")
                    hi_idx = np.searchsorted(sv_c, v_t + eps_t, side="right")
                    r_t = 0.5 * (lo_idx + hi_idx) + 0.5
                    p_t = (r_t - 0.375) / (float(n_c) + 0.25)
                    out[t_m] = stats.norm.ppf(np.clip(p_t, 1e-6, 1.0 - 1e-6))
            # Never fall back to p_m when enforce_core_anchor=True (0-ULP Core isolation!)
            continue
        n_p = int(p_m.sum())
        if n_p < 5:
            continue
        v_p = _collapse_non_chaining_ties(row[p_m])
        r_p = stats.rankdata(v_p, method="average")
        p_p = (r_p - 0.375) / (float(n_p) + 0.25)
        out[p_m] = stats.norm.ppf(np.clip(p_p, 1e-6, 1.0 - 1e-6))
    return out


# ---------------------------------------------------------------------------
# Configuration & Typed Result Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Wave3FTierASignalConfig:
    """Configuration for Wave 3F Tier-A signal builder (strictly Mode-A & `0-ULP` OFF)."""

    enabled: bool = True
    pca_window: int = 63
    pca_k: int = 10
    pca_stride: int = 5
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    max_allowed_day: int = DEV_END_EPOCH_DAY
    min_train_obs: int = 252
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS
    enforce_core_anchor: bool = True
    attach_wave3c_21_if_15: bool = True
    forbid_reserve: bool = True

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pw = _require_strict_int(self.pca_window, "config.pca_window")
        pk = _require_strict_int(self.pca_k, "config.pca_k")
        ps = _require_strict_int(self.pca_stride, "config.pca_stride")
        tc = _require_strict_int(self.train_cutoff_day, "config.train_cutoff_day")
        md = _require_strict_int(self.max_allowed_day, "config.max_allowed_day")
        mt = _require_strict_int(self.min_train_obs, "config.min_train_obs")
        gr = _require_strict_int(self.gap_reset_days, "config.gap_reset_days")
        _require_strict_bool(self.enforce_core_anchor, "config.enforce_core_anchor")
        _require_strict_bool(self.attach_wave3c_21_if_15, "config.attach_wave3c_21_if_15")
        forbid_res = _require_strict_bool(self.forbid_reserve, "config.forbid_reserve")
        if not forbid_res:
            raise Wave3FSignalSealError(
                "RESERVE_SEAL_CANNOT_BE_DISABLED: config.forbid_reserve must be True"
            )
        if pw < 10 or pk < 1 or pk >= pw:
            raise Wave3FSignalContractError(
                f"Invalid PCA config: pca_window={pw}, pca_k={pk} (need 1 <= k < window, w >= 10)"
            )
        if ps < 1:
            raise Wave3FSignalContractError(f"pca_stride must be >= 1, got {ps}")
        if tc < MIN_MODE_A_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"MIN_EPOCH_FLOOR_BREACH: train_cutoff_day={tc} < {MIN_MODE_A_EPOCH_DAY}"
            )
        if RESERVE_START_EPOCH_DAY <= tc <= RESERVE_END_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"RESERVE_CAP_BREACH: train_cutoff_day={tc} inside Reserve "
                f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
            )
        if tc > TRAIN_END_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"TRAIN_CUTOFF_BREACH: train_cutoff_day={tc} > {TRAIN_END_EPOCH_DAY}"
            )
        if md < MIN_MODE_A_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"MIN_EPOCH_FLOOR_BREACH: max_allowed_day={md} < {MIN_MODE_A_EPOCH_DAY}"
            )
        if RESERVE_START_EPOCH_DAY <= md <= RESERVE_END_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"RESERVE_CAP_BREACH: max_allowed_day={md} inside Reserve "
                f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
            )
        if md > DEV_END_EPOCH_DAY or md >= MODE_B_EPOCH_DAY:
            raise Wave3FSignalSealError(
                f"MODE_A_CAP_BREACH: max_allowed_day={md} > {DEV_END_EPOCH_DAY}"
            )
        if mt < 1:
            raise Wave3FSignalContractError(f"min_train_obs must be >= 1, got {mt}")
        if gr < 1:
            raise Wave3FSignalContractError(f"gap_reset_days must be >= 1, got {gr}")


@dataclass(frozen=True)
class Wave3FTierASignalResult:
    """Output bundle of `build_wave3f_tier_a_signal_stack`."""

    enabled: bool
    channel_a_out: np.ndarray | None  # [T, N, 43] FP32 (or exact untouched base when OFF)
    wave3f_extra_7: np.ndarray | None  # [T, N, 7] FP32 (None when OFF)
    market_1m_head_5: np.ndarray | None  # [T, 5] FP32 (None when OFF)
    market_1m_all_7: np.ndarray | None  # [T, 7] FP32 (None when OFF)
    causal_yz_sigma: np.ndarray | None  # [T, N] FP32 lagged O2O Yang-Zhang vol (None when OFF)
    feature_names_out: tuple[str, ...]
    receipt: Mapping[str, Any]


@dataclass(frozen=True)
class BlockInterleaveReceipt:
    """Telemetry receipt for `interleave_ds1_ds2_blocks_v3f`."""

    enabled: bool
    n_ds1: int
    n_ds2: int
    accum_steps: int
    block_size: int
    n_domain_switches: int
    reset_rate: float
    mean_contiguous_run_len: float
    min_full_block_run_len: int
    chronological_preserved: bool
    bijection_verified: bool
    step_boundary_aligned: bool
    schedule_sha256: str


@dataclass(frozen=True)
class BlockInterleaveResult:
    """Output of `interleave_ds1_ds2_blocks_v3f`."""

    schedule: list[tuple[str, int]]
    receipt: BlockInterleaveReceipt


# ---------------------------------------------------------------------------
# Tier-A `1m` Market-Broadcast Overlay Sanitizer & Disk Loader (Strict PIT + B10)
# ---------------------------------------------------------------------------


def _sanitize_and_standardize_1m_overlays(
    market_1m_overlays: Mapping[str, Any],
    session_epochs: np.ndarray,
    *,
    train_cutoff_day: int,
    min_train_obs: int,
    avail_ts_ns_by_key: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Validate PIT + Astra B10 support and apply causal expanding-Welford TRAIN scaling.

    Inside `session_epochs <= train_cutoff_day`, each session `t` uses strictly causal FP64
    expanding Welford statistics accumulated over `0..t` (resetting cleanly across any
    pre-Reserve -> post-Reserve jump), guaranteeing `0-ULP` prefix causality inside `TRAIN`!
    After `train_cutoff_day`, end-of-`TRAIN` `(mean, scale)` remain frozen (`0` DEV leak).
    """
    if not isinstance(market_1m_overlays, Mapping):
        raise Wave3FSignalContractError(
            f"market_1m_overlays must be a Mapping, got {type(market_1m_overlays).__name__}"
        )
    n_t = int(session_epochs.size)
    tc_i = int(train_cutoff_day)
    tr_mask = session_epochs <= tc_i
    n_tr_days = int(tr_mask.sum())
    if n_tr_days < min_train_obs:
        raise Wave3FSignalSealError(
            f"ASTRA_B10_TRAIN_WINDOW_TOO_SHORT: only {n_tr_days} sessions <= {train_cutoff_day} "
            f"(need >= {min_train_obs})"
        )

    if avail_ts_ns_by_key is not None and not isinstance(avail_ts_ns_by_key, Mapping):
        raise Wave3FSignalContractError(
            f"avail_ts_ns_by_key must be a Mapping or None, got {type(avail_ts_ns_by_key).__name__}"
        )

    # Strict PIT deadline for H_O2O entry at O_{t+1}: next calendar day 13:00 UTC
    pit_deadlines_ns = (session_epochs + 1) * DAY_NS + H_O2O_OPEN_CUTOFF_OFFSET_NS
    out_7 = np.zeros((n_t, len(WAVE3F_MKT_1M_7_NAMES)), dtype=np.float64)
    b10_counts: dict[str, int] = {}
    train_stats: dict[str, dict[str, float]] = {}
    pit_keys_verified = 0
    ep_list = session_epochs.tolist()

    for col_i, key in enumerate(WAVE3F_MKT_1M_7_NAMES):
        if key not in market_1m_overlays:
            raise Wave3FSignalContractError(
                f"MISSING_TIER_A_1M_OVERLAY[{key}]: required keys={WAVE3F_MKT_1M_7_NAMES}"
            )
        vec = _as_strict_fp64(
            market_1m_overlays[key], f"market_1m_overlays[{key}]", expected_shape=(n_t,)
        )
        if avail_ts_ns_by_key is not None:
            if key not in avail_ts_ns_by_key:
                raise Wave3FSignalSealError(
                    f"MISSING_PIT_AVAIL_TS[{key}]: avail_ts_ns_by_key must verify all "
                    f"{len(WAVE3F_MKT_1M_7_NAMES)}/{len(WAVE3F_MKT_1M_7_NAMES)} Tier-A keys"
                )
            av = _as_strict_int64(
                avail_ts_ns_by_key[key], f"avail_ts_ns[{key}]", expected_shape=(n_t,)
            )
            fin_v = np.isfinite(vec)
            if bool(np.any(fin_v & (av > pit_deadlines_ns))):
                bad_i = int(np.flatnonzero(fin_v & (av > pit_deadlines_ns))[0])
                raise Wave3FSignalSealError(
                    f"PIT_CLOCK_BREACH[{key}]: day={int(session_epochs[bad_i])} "
                    f"avail_ts_ns={int(av[bad_i])} > H_O2O open cutoff "
                    f"{int(pit_deadlines_ns[bad_i])}"
                )
            pit_keys_verified += 1

        tr_fin = tr_mask & np.isfinite(vec)
        n_tr_fin = int(tr_fin.sum())
        if n_tr_fin < min_train_obs:
            raise Wave3FSignalSealError(
                f"ASTRA_B10_TRAIN_SUPPORT_FAIL[{key}]: {n_tr_fin} finite obs <= "
                f"{train_cutoff_day} (required >= {min_train_obs})"
            )
        b10_counts[key] = n_tr_fin

        # Strictly causal FP64 expanding Welford inside TRAIN; frozen end-of-TRAIN on CAL/DEV!
        count = 0
        mean = 0.0
        m2 = 0.0
        tr_count = 0
        tr_mean = 0.0
        tr_m2 = 0.0
        for t in range(n_t):
            day_t = int(ep_list[t])
            val = float(vec[t])
            if day_t <= tc_i:
                if (
                    t > 0
                    and int(ep_list[t - 1]) < RESERVE_START_EPOCH_DAY
                    and day_t > RESERVE_END_EPOCH_DAY
                ):
                    count = 0
                    mean = 0.0
                    m2 = 0.0
                if math.isfinite(val):
                    count += 1
                    delta = val - mean
                    mean += delta / float(count)
                    delta2 = val - mean
                    m2 += delta * delta2
                    if count >= 2:
                        sd_t = math.sqrt(max(m2 / float(count - 1), 0.0)) + 1e-9
                        z_t = (val - mean) / sd_t
                        out_7[t, col_i] = min(4.0, max(-4.0, z_t))
                    else:
                        out_7[t, col_i] = 0.0
                else:
                    out_7[t, col_i] = 0.0
                tr_count = count
                tr_mean = mean
                tr_m2 = m2
            else:
                if math.isfinite(val) and tr_count >= 2:
                    sd_tr = math.sqrt(max(tr_m2 / float(tr_count - 1), 0.0)) + 1e-9
                    z_t = (val - tr_mean) / sd_tr
                    out_7[t, col_i] = min(4.0, max(-4.0, z_t))
                else:
                    out_7[t, col_i] = 0.0

        sd_final = math.sqrt(max(tr_m2 / float(tr_count - 1), 0.0)) + 1e-9 if tr_count >= 2 else 1.0
        if not (math.isfinite(tr_mean) and math.isfinite(sd_final) and sd_final > 0.0):
            raise Wave3FSignalContractError(f"NON_FINITE_TRAIN_STATS[{key}]")
        train_stats[key] = {
            "mean": tr_mean,
            "scale": sd_final,
            "count": float(tr_count),
        }

    out_7_fp32 = np.ascontiguousarray(out_7, dtype=np.float32)
    head_5_fp32 = np.ascontiguousarray(out_7_fp32[:, :5], dtype=np.float32)
    meta = {
        "b10_train_counts": b10_counts,
        "train_stats": train_stats,
        "train_cutoff_day": int(train_cutoff_day),
        "pit_verified": bool(pit_keys_verified == len(WAVE3F_MKT_1M_7_NAMES)),
        "standardization_mode": "causal_expanding_welford_train_frozen_dev",
    }
    return head_5_fp32, out_7_fp32, meta


def load_tier_a_1m_market_overlays_mode_a(
    sealed_root: str | Path,
    session_epochs: Any,
    *,
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    min_train_obs: int = 252,
    forbid_reserve: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read-only PyArrow Mode-A loader for the `7` certified Tier-A US `1m` market overlays.

    Applies pre-materialization PyArrow DNF temporal filters (`[-16071..max_allowed_day]`
    excluding Reserve `13149..14609` so `0` Reserve rows are ever materialized), verifies exact
    PIT UTC timestamps (`avail_ts_ns <= t+1 13:00 UTC`), and verifies Astra B10 train-support
    (`<= train_cutoff_day`). Returns `(values_by_key, avail_ts_ns_by_key)` aligned to
    `session_epochs`.
    """
    import pyarrow.parquet as pq

    ep = validate_mode_a_epochs(
        session_epochs,
        max_allowed_day=max_allowed_day,
        forbid_reserve=forbid_reserve,
        forbid_reserve_bridging=False,
    )
    tc = _require_strict_int(train_cutoff_day, "train_cutoff_day")
    mt = _require_strict_int(min_train_obs, "min_train_obs")
    if tc < MIN_MODE_A_EPOCH_DAY:
        raise Wave3FSignalSealError(f"MIN_EPOCH_FLOOR_BREACH: {tc} < {MIN_MODE_A_EPOCH_DAY}")
    if RESERVE_START_EPOCH_DAY <= tc <= RESERVE_END_EPOCH_DAY:
        raise Wave3FSignalSealError(
            f"RESERVE_CAP_BREACH: train_cutoff_day={tc} inside Reserve "
            f"[{RESERVE_START_EPOCH_DAY}..{RESERVE_END_EPOCH_DAY}]"
        )
    if tc > TRAIN_END_EPOCH_DAY:
        raise Wave3FSignalSealError(f"TRAIN_CUTOFF_BREACH: {tc} > {TRAIN_END_EPOCH_DAY}")

    root = Path(sealed_root)
    rel_1m = (
        "v15_clean_data_layer/intraday_1m_rescued/modeA_pre2024/"
        "market_session_1m_rescued_fp64.parquet"
    )
    rel_w2 = "wave2_overlays/modeA_pre2024/w2_us_equity_physics_intraday.parquet"
    validate_wave3f_source_names((rel_1m, rel_w2))

    p_1m = root / rel_1m
    p_w2 = root / rel_w2
    if not p_1m.is_file() or not p_w2.is_file():
        raise Wave3FSignalContractError(
            f"MISSING_TIER_A_OVERLAY_PARQUET: p_1m={p_1m.is_file()}, p_w2={p_w2.is_file()}"
        )

    ep_to_pos = {int(d): idx for idx, d in enumerate(ep.tolist())}
    n_t = int(ep.size)
    vals_out: dict[str, np.ndarray] = {
        k: np.full(n_t, np.nan, dtype=np.float64) for k in WAVE3F_MKT_1M_7_NAMES
    }
    av_out: dict[str, np.ndarray] = {
        k: np.zeros(n_t, dtype=np.int64) for k in WAVE3F_MKT_1M_7_NAMES
    }

    # 0. Optional close-window sentinel repair table (US 1996-01-08 -1 sentinel guard)
    ord_epoch = date(1970, 1, 1).toordinal()
    min_iso = date.fromordinal(ord_epoch + MIN_MODE_A_EPOCH_DAY).isoformat()
    res_start_iso = date.fromordinal(ord_epoch + RESERVE_START_EPOCH_DAY).isoformat()
    res_end_iso = date.fromordinal(ord_epoch + RESERVE_END_EPOCH_DAY).isoformat()
    max_d_int = int(max_allowed_day)
    max_iso = date.fromordinal(ord_epoch + max_d_int).isoformat()
    if max_d_int < RESERVE_START_EPOCH_DAY:
        filters_date_us: list[list[tuple[str, str, Any]]] = [
            [
                ("market", "==", "US"),
                ("session_date", ">=", min_iso),
                ("session_date", "<=", max_iso),
            ]
        ]
    else:
        filters_date_us = [
            [
                ("market", "==", "US"),
                ("session_date", ">=", min_iso),
                ("session_date", "<", res_start_iso),
            ],
            [
                ("market", "==", "US"),
                ("session_date", ">", res_end_iso),
                ("session_date", "<=", max_iso),
            ],
        ]
    unsafe_cw_days: set[int] = set()
    rel_cw_guard = "wave2_overlays/repairs/intraday_1m_close_window_guard_modeA.parquet"
    p_cw_guard = root / rel_cw_guard
    if p_cw_guard.is_file():
        validate_wave3f_source_names((rel_cw_guard,))
        tcw = pq.read_table(
            p_cw_guard,
            columns=["market", "session_date", "close_window_safe_flag"],
            filters=filters_date_us,
        )
        cw_dates = tcw["session_date"].to_pylist()
        cw_safes = np.asarray(
            tcw["close_window_safe_flag"].to_numpy(zero_copy_only=False), dtype=np.bool_
        )
        for ds_cw, is_safe in zip(cw_dates, cw_safes.tolist(), strict=True):
            if not is_safe:
                day_cw = date.fromisoformat(str(ds_cw)[:10]).toordinal() - ord_epoch
                if not (RESERVE_START_EPOCH_DAY <= day_cw <= RESERVE_END_EPOCH_DAY):
                    unsafe_cw_days.add(int(day_cw))

    # 1. market_session_1m_rescued_fp64.parquet (DNF filter: 0 Reserve rows ever materialized!)
    if max_d_int < RESERVE_START_EPOCH_DAY:
        filters_1m: list[list[tuple[str, str, Any]]] = [
            [
                ("market", "==", "US"),
                ("session_epoch_day", ">=", MIN_MODE_A_EPOCH_DAY),
                ("session_epoch_day", "<=", max_d_int),
            ]
        ]
    else:
        filters_1m = [
            [
                ("market", "==", "US"),
                ("session_epoch_day", ">=", MIN_MODE_A_EPOCH_DAY),
                ("session_epoch_day", "<", RESERVE_START_EPOCH_DAY),
            ],
            [
                ("market", "==", "US"),
                ("session_epoch_day", ">", RESERVE_END_EPOCH_DAY),
                ("session_epoch_day", "<=", max_d_int),
            ],
        ]
    pf_1m_cols = set(pq.ParquetFile(p_1m).schema_arrow.names)
    read_1m_cols = [
        "market",
        "session_epoch_day",
        "avail_ts_ns",
        "intraday_1m_avail",
        "mean_bv_1m",
        "mean_rs_neg",
    ]
    has_cw_ts = "close_window_avail_ts_ns" in pf_1m_cols
    has_cw_flag = "close_window_avail_flag" in pf_1m_cols
    if has_cw_ts:
        read_1m_cols.append("close_window_avail_ts_ns")
    if has_cw_flag:
        read_1m_cols.append("close_window_avail_flag")
    t1m = pq.read_table(p_1m, columns=read_1m_cols, filters=filters_1m)
    d_1m = t1m["session_epoch_day"].to_numpy().astype(np.int64)
    av_1m = t1m["avail_ts_ns"].to_numpy().astype(np.int64)
    flag_1m = t1m["intraday_1m_avail"].to_numpy().astype(np.int64)
    bv_1m = t1m["mean_bv_1m"].to_numpy().astype(np.float64)
    rsn_1m = t1m["mean_rs_neg"].to_numpy().astype(np.float64)
    cw_ts_1m = t1m["close_window_avail_ts_ns"].to_numpy().astype(np.int64) if has_cw_ts else None
    cw_flag_1m = t1m["close_window_avail_flag"].to_numpy().astype(np.int64) if has_cw_flag else None
    for idx_r in range(d_1m.size):
        day_r = int(d_1m[idx_r])
        if RESERVE_START_EPOCH_DAY <= day_r <= RESERVE_END_EPOCH_DAY:
            continue
        if cw_ts_1m is not None and int(cw_ts_1m[idx_r]) <= 0:
            unsafe_cw_days.add(day_r)
            continue
        if cw_flag_1m is not None and int(cw_flag_1m[idx_r]) <= 0:
            unsafe_cw_days.add(day_r)
            continue
        if day_r in unsafe_cw_days:
            continue
        pos = ep_to_pos.get(day_r)
        if pos is None or int(flag_1m[idx_r]) <= 0 or int(av_1m[idx_r]) <= 0:
            continue
        vals_out["mean_bv_1m"][pos] = float(bv_1m[idx_r])
        vals_out["mean_rs_neg"][pos] = float(rsn_1m[idx_r])
        av_out["mean_bv_1m"][pos] = int(av_1m[idx_r])
        av_out["mean_rs_neg"][pos] = int(av_1m[idx_r])

    # 2. w2_us_equity_physics_intraday.parquet (DNF filter: 0 Reserve rows ever materialized!)
    filters_w2 = filters_date_us
    w2_cols = [
        "w2_us_1m_jv_share",
        "w2_us_1m_ofi",
        "w2_us_1m_smart_money",
        "w2_us_mkt_dd_252",
        "w2_us_1m_roll_spread",
    ]
    tw2 = pq.read_table(
        p_w2,
        columns=["market", "session_date", "avail_ts_ns", *w2_cols],
        filters=filters_w2,
    )
    dates_w2 = tw2["session_date"].to_pylist()
    av_w2 = tw2["avail_ts_ns"].to_numpy().astype(np.int64)
    arrs_w2 = {c: tw2[c].to_numpy().astype(np.float64) for c in w2_cols}
    for idx_r, ds in enumerate(dates_w2):
        day_r = date.fromisoformat(str(ds)[:10]).toordinal() - ord_epoch
        if day_r < MIN_MODE_A_EPOCH_DAY or day_r > max_d_int:
            continue
        if RESERVE_START_EPOCH_DAY <= day_r <= RESERVE_END_EPOCH_DAY:
            continue
        pos = ep_to_pos.get(day_r)
        if pos is None:
            continue
        av_val = int(av_w2[idx_r])
        if av_val <= 0:
            continue
        is_unsafe_cw = day_r in unsafe_cw_days
        for c in w2_cols:
            # Mask ALL 1m-derived columns on unsafe close-window sessions (e.g. US 1996-01-08 9503)
            # while preserving daily-bar `w2_us_mkt_dd_252`!
            if is_unsafe_cw and c.startswith("w2_us_1m_"):
                continue
            vals_out[c][pos] = float(arrs_w2[c][idx_r])
            av_out[c][pos] = av_val

    # Run preflight PIT + B10 check right on load so bad disk data fails closed immediately
    _sanitize_and_standardize_1m_overlays(
        vals_out, ep, train_cutoff_day=tc, min_train_obs=mt, avail_ts_ns_by_key=av_out
    )
    return vals_out, av_out


# ---------------------------------------------------------------------------
# Core Wave 3F `5` Diamond Orthogonal Signals + `2` 1m Regime Interactions
# ---------------------------------------------------------------------------


def _compute_wave3f_micro5_and_inter2(
    *,
    session_epochs: np.ndarray,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    active_mask: np.ndarray,
    fm8_partition_ids: np.ndarray,
    core_mask: np.ndarray | None,
    market_1m_all_7: np.ndarray,
    config: Wave3FTierASignalConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal `[T, N, 7]` FP32 Wave 3F signals + `[T, N]` causal YZ sigma."""
    n_t, n_a = close_adj.shape
    gap_d = int(config.gap_reset_days)
    pos_ohlc = (
        active_mask
        & np.isfinite(open_adj)
        & np.isfinite(high_adj)
        & np.isfinite(low_adj)
        & np.isfinite(close_adj)
        & (open_adj > 0.0)
        & (high_adj > 0.0)
        & (low_adj > 0.0)
        & (close_adj > 0.0)
        & (high_adj >= low_adj)
        & (fm8_partition_ids[None, :] >= 0)
    )

    op = np.where(pos_ohlc, open_adj, np.nan)
    hi = np.where(pos_ohlc, high_adj, np.nan)
    lo = np.where(pos_ohlc, low_adj, np.nan)
    cl = np.where(pos_ohlc, close_adj, np.nan)

    # Scale-exact log ratios (0-ULP for 2^k scales, < 1e-12 for arbitrary c*P!)
    r_oc = np.clip(_exact_log_ratio_fp64(cl, op), -1.0, 1.0)
    hl = np.maximum(_exact_log_ratio_fp64(hi, lo), 0.0)
    r_c2c = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_co = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 1:
        r_c2c[1:] = np.clip(_exact_log_ratio_fp64(cl[1:], cl[:-1]), -1.0, 1.0)
        r_co[1:] = np.clip(_exact_log_ratio_fp64(op[1:], cl[:-1]), -1.0, 1.0)
        # Zero out cross-gap returns (>30d) so post-Reserve sessions never bleed pre-Reserve prices!
        gap_rows = np.diff(session_epochs) > gap_d
        if bool(np.any(gap_rows)):
            g_idx = np.flatnonzero(gap_rows) + 1
            r_c2c[g_idx] = np.nan
            r_co[g_idx] = np.nan

    # Causal Yang-Zhang overnight-inclusive lagged volatility sigma_{i,t-1}
    pk_var = (hl * hl) / (4.0 * math.log(2.0))
    gk_var = np.maximum(0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (r_oc * r_oc), 0.0)
    rv_c2c_21 = _ewm_causal_subnormal_safe(
        r_c2c * r_c2c, session_epochs, halflife=14.0, gap_reset_days=gap_d
    )
    gk_21 = _ewm_causal_subnormal_safe(gk_var, session_epochs, halflife=14.0, gap_reset_days=gap_d)
    yz_day = np.where(np.isfinite(r_co) & np.isfinite(pk_var), r_co * r_co + pk_var, r_c2c * r_c2c)
    yz_var_21 = _ewm_causal_subnormal_safe(
        yz_day, session_epochs, halflife=14.0, gap_reset_days=gap_d
    )
    sig_curr = np.sqrt(np.maximum(0.5 * rv_c2c_21 + 0.5 * yz_var_21, 1e-8))

    sig_lag = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 1:
        sig_lag[1:] = sig_curr[:-1]
        gap_rows = np.diff(session_epochs) > gap_d
        if bool(np.any(gap_rows)):
            sig_lag[np.flatnonzero(gap_rows) + 1] = np.nan
    sigma = np.clip(np.where(np.isfinite(sig_lag) & (sig_lag > 1e-4), sig_lag, 0.02), 0.003, 0.50)

    z_c2c = np.clip(r_c2c / sigma, -5.0, 5.0)
    z_oc = np.clip(r_oc / sigma, -5.0, 5.0)

    # --- Signal 2: w3f_gk_vs_c2c_21d (log((GK_21 + 1e-8) / (RV_c2c_21 + 1e-8))) ---
    raw_gk_vs_c2c = _exact_log_ratio_fp64(gk_21 + 1e-8, rv_c2c_21 + 1e-8)

    # --- Signal 3: w3f_neg_overnight_jump_share_21d (-CO^2_21 / (CO^2_21 + PK_21 + 1e-8)) ---
    co2_21 = _rolling_sum_gap_safe(
        r_co * r_co, session_epochs, window=21, min_obs=12, gap_reset_days=gap_d
    )
    pk_21 = _rolling_sum_gap_safe(
        pk_var, session_epochs, window=21, min_obs=12, gap_reset_days=gap_d
    )
    raw_neg_on_share = -co2_21 / (co2_21 + pk_21 + 1e-8)

    # --- Signal 4: w3f_clv_1d_rev (-CLV_t) ---
    raw_clv_rev = -_exact_clv_fp64(hi, lo, cl)

    # --- Signals 1 & 5 (plus rev5 for Inter-1): FM-8 Isolated & Core-Anchored Spectral PCA ---
    # Strictly lagged [t - pca_window : t] (<= t-1) Dual-Gram K=pca_k PCA per FM-8 partition!
    e_c2c = np.full((n_t, n_a), np.nan, dtype=np.float64)
    e_oc = np.full((n_t, n_a), np.nan, dtype=np.float64)
    pw = int(config.pca_window)
    pk = int(config.pca_k)
    pstride = int(config.pca_stride)
    uniq_pids = np.unique(fm8_partition_ids[fm8_partition_ids >= 0])

    for pid in uniq_pids:
        p_idx = np.flatnonzero(fm8_partition_ids == pid)
        n_p = p_idx.size
        if n_p == 0:
            continue
        p_core_local = (
            core_mask[p_idx]
            if (config.enforce_core_anchor and core_mask is not None)
            else np.ones(n_p, dtype=bool)
        )
        core_l_idx = np.flatnonzero(p_core_local)
        tail_l_idx = np.flatnonzero(~p_core_local)
        # Never fall back to mixing Tail into Core when enforce_core_anchor=True!
        use_core_split = bool(config.enforce_core_anchor and core_mask is not None)
        anchor_idx = core_l_idx if use_core_split else np.arange(n_p, dtype=np.int64)
        n_anc = anchor_idx.size
        min_anc_obs = 2 if use_core_split else 5

        zc_p = np.where(np.isfinite(z_c2c[:, p_idx]), z_c2c[:, p_idx], 0.0)
        zoc_p = np.where(np.isfinite(z_oc[:, p_idx]), z_oc[:, p_idx], 0.0)
        m_c_p = pos_ohlc[:, p_idx] & np.isfinite(z_c2c[:, p_idx])
        m_oc_p = pos_ohlc[:, p_idx] & np.isfinite(z_oc[:, p_idx])

        u_anc = np.zeros((n_anc, min(pk, max(1, n_anc - 1))), dtype=np.float64)
        u_tail = np.zeros((tail_l_idx.size, u_anc.shape[1]), dtype=np.float64)
        has_basis = False
        seg_start = 0

        for t in range(n_t):
            if t > 0 and int(session_epochs[t] - session_epochs[t - 1]) > gap_d:
                seg_start = t
                has_basis = False
            seg_age = t - seg_start
            if seg_age >= pw and (not has_basis or ((seg_age - pw) % pstride == 0)):
                # Strictly lagged anchor window [t - pw : t] stripped to active-only columns:
                # 0-ULP invariant to inactive future-IPO columns AND 0-ULP Core/Tail isolated!
                m_anc_win = m_c_p[t - pw : t][:, anchor_idx]
                active_anc_local = np.flatnonzero(np.any(m_anc_win, axis=0))
                n_anc_act = int(active_anc_local.size)
                if n_anc_act >= max(10, pk + 2):
                    m_act_win = m_anc_win[:, active_anc_local]
                    z_act_raw = zc_p[t - pw : t][:, anchor_idx[active_anc_local]]
                    cnt_row = np.sum(m_act_win, axis=1, keepdims=True)
                    sum_row = np.sum(np.where(m_act_win, z_act_raw, 0.0), axis=1, keepdims=True)
                    mean_anc = np.where(cnt_row > 0, sum_row / np.maximum(cnt_row, 1), 0.0)
                    w_act = np.where(m_act_win, z_act_raw - mean_anc, 0.0)
                    gram = w_act @ w_act.T  # (pw, pw)
                    evals, evecs = np.linalg.eigh(gram)
                    k_eff = min(pk, pw - 1, n_anc_act - 1)
                    idx_top = np.argsort(evals)[::-1][:k_eff]
                    ev_top = evals[idx_top]
                    # Guard degenerate all-zero / rank-deficient windows
                    if float(ev_top[0]) > 1e-12:
                        ev_pos = np.maximum(ev_top, 1e-12)
                        v_act = (w_act.T @ evecs[:, idx_top]) / np.sqrt(ev_pos)[None, :]
                        q_act, _ = np.linalg.qr(v_act, mode="reduced")
                        # Canonical eigenvector sign lock (largest-abs entry positive)
                        for kk in range(q_act.shape[1]):
                            col_k = q_act[:, kk]
                            pivot = int(np.argmax(np.abs(col_k)))
                            if col_k[pivot] < 0.0:
                                q_act[:, kk] = -col_k
                        u_anc = np.zeros((n_anc, q_act.shape[1]), dtype=np.float64)
                        u_anc[active_anc_local, :] = q_act
                        has_basis = True
                        # Infer Tail loadings strictly from lagged Core factors (0 Core feedback!)
                        if use_core_split and tail_l_idx.size > 0:
                            f_lag = w_act @ q_act  # (pw, k_eff)
                            f_norm2 = np.sum(f_lag * f_lag, axis=0) + 1e-6  # (k_eff,)
                            m_tail_win = m_c_p[t - pw : t][:, tail_l_idx]
                            w_tail_raw = zc_p[t - pw : t][:, tail_l_idx]
                            # Active-only masked demeaning against anchor mean (0-ULP Core/IPO!)
                            w_tail = np.where(m_tail_win, w_tail_raw - mean_anc, 0.0)
                            u_tail = (w_tail.T @ f_lag) / f_norm2[None, :]
                            # Bound Tail loading norm to prevent leverage blow-up on thin stocks
                            tn2 = np.sum(u_tail * u_tail, axis=1, keepdims=True)
                            u_tail = np.where(
                                tn2 > 0.75,
                                u_tail * np.sqrt(0.75 / np.maximum(tn2, 1e-12)),
                                u_tail,
                            )

            mc_anc = m_c_p[t, anchor_idx]
            moc_anc = m_oc_p[t, anchor_idx]
            act_c_pos = np.flatnonzero(mc_anc)
            if int(act_c_pos.size) >= min_anc_obs:
                mkt_c = float(np.mean(zc_p[t, anchor_idx[act_c_pos]]))
                zc_act = zc_p[t, anchor_idx[act_c_pos]] - mkt_c
                if has_basis:
                    # Slice strictly to active anchor columns so BLAS dgemv is 0-ULP IPO-invariant!
                    u_act = u_anc[act_c_pos, :]
                    fk_c = u_act.T @ zc_act
                    u2_act = np.sum(u_act * u_act, axis=1)
                    denom_act = np.maximum(1.0 - u2_act, 0.25)
                    sec_act = (u_act @ fk_c - u2_act * zc_act) / denom_act
                    e_act = zc_act - sec_act
                else:
                    fk_c = None
                    e_act = zc_act
                e_c2c[t, p_idx[anchor_idx[act_c_pos]]] = e_act

                if use_core_split and tail_l_idx.size > 0:
                    mc_tail = m_c_p[t, tail_l_idx]
                    act_t_pos = np.flatnonzero(mc_tail)
                    if act_t_pos.size > 0:
                        zc_tail_act = zc_p[t, tail_l_idx[act_t_pos]] - mkt_c
                        sec_t_act = (
                            (u_tail[act_t_pos, :] @ fk_c)
                            if (has_basis and fk_c is not None)
                            else 0.0
                        )
                        e_c2c[t, p_idx[tail_l_idx[act_t_pos]]] = zc_tail_act - sec_t_act

            act_oc_pos = np.flatnonzero(moc_anc)
            if int(act_oc_pos.size) >= min_anc_obs:
                mkt_oc = float(np.mean(zoc_p[t, anchor_idx[act_oc_pos]]))
                zoc_act = zoc_p[t, anchor_idx[act_oc_pos]] - mkt_oc
                if has_basis:
                    u_act = u_anc[act_oc_pos, :]
                    fk_oc = u_act.T @ zoc_act
                    u2_act = np.sum(u_act * u_act, axis=1)
                    denom_act = np.maximum(1.0 - u2_act, 0.25)
                    sec_oc_act = (u_act @ fk_oc - u2_act * zoc_act) / denom_act
                    e_oc_act = zoc_act - sec_oc_act
                else:
                    fk_oc = None
                    e_oc_act = zoc_act
                e_oc[t, p_idx[anchor_idx[act_oc_pos]]] = e_oc_act

                if use_core_split and tail_l_idx.size > 0:
                    moc_tail = m_oc_p[t, tail_l_idx]
                    act_toc_pos = np.flatnonzero(moc_tail)
                    if act_toc_pos.size > 0:
                        zoc_tail_act = zoc_p[t, tail_l_idx[act_toc_pos]] - mkt_oc
                        sec_oc_t_act = (
                            (u_tail[act_toc_pos, :] @ fk_oc)
                            if (has_basis and fk_oc is not None)
                            else 0.0
                        )
                        e_oc[t, p_idx[tail_l_idx[act_toc_pos]]] = zoc_tail_act - sec_oc_t_act

    raw_sec_idio_oc_1d = -e_oc
    raw_sec_idio_rev_5d = -_rolling_sum_gap_safe(
        e_c2c, session_epochs, window=5, min_obs=3, gap_reset_days=gap_d
    ) / math.sqrt(5.0)

    # Signal 5: Blitz-Huij-Martens causal residual momentum (105d skipping most recent 21d)
    e_sum105, e_sd105 = _rolling_mean_std_gap_safe(
        e_c2c, session_epochs, window=105, min_obs=60, gap_reset_days=gap_d
    )
    raw_sec_idio_mom_126_21 = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 21:
        # Enforce gap-safe 21-session shift (do not reach across >30d Reserve gap!)
        seg_ids = np.zeros(n_t, dtype=np.int64)
        for t in range(1, n_t):
            seg_ids[t] = seg_ids[t - 1] + (
                1 if int(session_epochs[t] - session_epochs[t - 1]) > gap_d else 0
            )
        same_seg = seg_ids[21:] == seg_ids[:-21]
        ratio_105 = e_sum105[:-21] / np.maximum(e_sd105[:-21] * math.sqrt(105.0), 0.1)
        raw_sec_idio_mom_126_21[21:] = np.where(same_seg[:, None], ratio_105, np.nan)

    # Cross-sectional FM-8-isolated & Core-anchored Blom Rank-Gauss per session
    raw_list = [
        raw_sec_idio_oc_1d,
        raw_gk_vs_c2c,
        raw_neg_on_share,
        raw_clv_rev,
        raw_sec_idio_mom_126_21,
        raw_sec_idio_rev_5d,  # internal base for Inter-1
    ]
    blom_6 = np.zeros((n_t, n_a, 6), dtype=np.float64)
    for fi, raw_mat in enumerate(raw_list):
        for t in range(n_t):
            blom_6[t, :, fi] = _tie_safe_blom_row_fm8(
                raw_mat[t],
                pos_ohlc[t],
                fm8_partition_ids,
                core_mask,
                enforce_core_anchor=bool(config.enforce_core_anchor),
            )

    # Assemble [T, N, 7]: 5 Diamond orthogonal + 2 causal 1m regime-conditioned interactions!
    # market_1m_all_7 col 5 = w2_us_1m_roll_spread; col 1 = w2_us_1m_jv_share
    roll_z = market_1m_all_7[:, 5].astype(np.float64)  # (T,)
    jv_z = market_1m_all_7[:, 1].astype(np.float64)  # (T,)

    extra_7 = np.zeros((n_t, n_a, 7), dtype=np.float64)
    extra_7[:, :, 0:5] = blom_6[:, :, 0:5]
    extra_7[:, :, 5] = roll_z[:, None] * blom_6[:, :, 5]  # w3f_inter_1m_roll_x_idio_rev5
    extra_7[:, :, 6] = (-jv_z)[:, None] * blom_6[:, :, 0]  # w3f_inter_neg_1m_jv_x_idio_oc1

    # Strict finite & inactive-row 0.0 hygiene
    extra_7 = np.where(pos_ohlc[:, :, None] & np.isfinite(extra_7), extra_7, 0.0)
    extra_7 = np.clip(extra_7, -8.0, 8.0)
    extra_7_fp32 = np.ascontiguousarray(extra_7, dtype=np.float32)
    sigma_fp32 = np.ascontiguousarray(np.where(pos_ohlc, sigma, 0.02), dtype=np.float32)
    return extra_7_fp32, sigma_fp32


def _extract_wave3c_21_bridge(
    *,
    session_epochs: np.ndarray,
    open_adj: np.ndarray,
    high_adj: np.ndarray,
    low_adj: np.ndarray,
    close_adj: np.ndarray,
    dollar_vol_raw: np.ndarray,
    active_mask: np.ndarray,
    fm8_partition_ids: np.ndarray,
    core_mask: np.ndarray | None,
    enforce_core_anchor: bool,
    train_cutoff_day: int,
    max_allowed_day: int,
    gap_reset_days: int,
) -> np.ndarray:
    """Lazy read-only FM-8 & Core-isolated bridge restoring Wave 3C's 21-dim (`14+1+6`) block."""
    w3c_mod = importlib.import_module(
        "mars_titan.v15.data_pipeline.wave3c_symmetric_sector_and_signals"
    )
    scr_cfg = w3c_mod.SCRV15Config(enabled=True, prototype_fit_end_day=int(train_cutoff_day))
    sig_cfg = w3c_mod.Wave3CSignalBundleConfig(
        enabled=True,
        scr=scr_cfg,
        enable_sym_cha_v2=True,
        enable_charts_geom_8=False,
        enable_size_resid_amihud=True,
        enable_relational_a16_a17=True,
        enable_a18_levy_area=False,
        enable_chb_contagion_2=False,
        blom_mode_cha_v2="full_n",
        gap_reset_days=int(gap_reset_days),
        max_allowed_epoch_day=int(max_allowed_day),
        enforce_discovery_seal=True,
    )

    def _run_slice(cols: np.ndarray) -> np.ndarray:
        res = w3c_mod.extract_wave3c_symmetric_sector_and_signals(
            open_adj=open_adj[:, cols],
            high_adj=high_adj[:, cols],
            low_adj=low_adj[:, cols],
            close_adj=close_adj[:, cols],
            dollar_vol_raw=dollar_vol_raw[:, cols],
            active_mask=active_mask[:, cols],
            session_days=session_epochs,
            config=sig_cfg,
        )
        parts = [
            np.nan_to_num(res.sym_cha_v2_extra, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(res.amihud_21d_size_resid[:, :, None], nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(res.rel_cha, nan=0.0, posinf=0.0, neginf=0.0),
        ]
        sl_21 = np.ascontiguousarray(np.concatenate(parts, axis=-1), dtype=np.float32)
        if sl_21.shape[-1] != 21:
            raise Wave3FSignalContractError(
                f"WAVE3C_21_BRIDGE_DIM_MISMATCH: expected 21, got {sl_21.shape[-1]}"
            )
        return sl_21

    n_t, n_a = open_adj.shape
    out_21 = np.zeros((n_t, n_a, 21), dtype=np.float32)
    uniq_pids = np.unique(fm8_partition_ids[fm8_partition_ids >= 0])
    for pid in uniq_pids:
        p_idx = np.flatnonzero(fm8_partition_ids == pid)
        if p_idx.size == 0:
            continue
        if enforce_core_anchor and core_mask is not None:
            c_local = core_mask[p_idx]
            p_core = p_idx[c_local]
            p_tail = p_idx[~c_local]
            if p_core.size > 0:
                # Extract Core strictly on Core columns alone -> exact 0-ULP Core/Tail isolation!
                out_21[:, p_core, :] = _run_slice(p_core)
            if p_tail.size > 0:
                # Extract Tail strictly inside its legal FM-8 partition (0-ULP FM-8/padding seal!)
                part_21 = _run_slice(p_idx) if p_core.size > 0 else _run_slice(p_tail)
                out_21[:, p_tail, :] = part_21[:, ~c_local, :] if p_core.size > 0 else part_21
        else:
            out_21[:, p_idx, :] = _run_slice(p_idx)
    return out_21


def build_wave3f_tier_a_signal_stack(
    *,
    session_epochs: Any,
    open_adj: Any,
    high_adj: Any,
    low_adj: Any,
    close_adj: Any,
    active_mask: Any,
    fm8_partition_ids: Any,
    market_1m_overlays: Mapping[str, Any] | None = None,
    avail_ts_ns_by_key: Mapping[str, Any] | None = None,
    base_channel_a: Any = None,
    wave3c_extra_21: Any = None,
    dollar_vol_raw: Any = None,
    core_mask: Any = None,
    source_names: Sequence[str] = ("sealed_v15_mode_a_us",),
    config: Wave3FTierASignalConfig | None = None,
) -> Wave3FTierASignalResult:
    """Build strictly causal Wave 3F `15 -> 36 -> 43` Channel-A + `[T, 5]` `1m` market head.

    - `enabled=False`: exact `0-ULP` reversible passthrough (`base_channel_a` untouched,
      preserving exact `-0.0` bits; `0` RNG calls; still enforces source/seal hygiene!).
    - `enabled=True`: validates Mode-A seals, PIT, Astra B10, strict FP32/FP64, computes the
      `5` Diamond orthogonal signals + `2` `1m` regime interactions, restores `15 -> 36` if
      needed, and returns `[T, N, 43]` FP32 Channel-A + `[T, 5]` FP32 market head.
    """
    cfg = Wave3FTierASignalConfig() if config is None else config
    if not isinstance(cfg, Wave3FTierASignalConfig):
        raise Wave3FSignalContractError(
            f"config must be Wave3FTierASignalConfig, got {type(cfg).__name__}"
        )
    cfg.validate()
    clean_sources = validate_wave3f_source_names(source_names)

    # Exact 0-ULP reversible OFF path (still checks seals on session_epochs & base_channel_a!)
    if not cfg.enabled:
        ep_off = validate_mode_a_epochs(
            session_epochs,
            max_allowed_day=cfg.max_allowed_day,
            forbid_reserve=cfg.forbid_reserve,
            forbid_reserve_bridging=False,
        )
        base_out = None
        fnames_off: tuple[str, ...] = ()
        if base_channel_a is not None:
            clean_b = _normalize_closed_input_tree(base_channel_a, "base_channel_a", mode="float")
            if type(clean_b) is np.ndarray:
                base_out = clean_b.copy()  # exact bit-for-bit copy preserving -0.0!
            else:
                base_out = np.asarray(clean_b, dtype=np.float32)
            if base_out.ndim != 3:
                raise Wave3FSignalContractError(
                    f"base_channel_a must be 3D [T, N, C], got {base_out.shape}"
                )
            c_dim = int(base_out.shape[-1])
            fnames_off = (
                CHANNEL_A_BASE_15_NAMES
                if c_dim == 15
                else (
                    CHANNEL_A_BASE_15_NAMES + WAVE3C_EXTRA_21_NAMES
                    if c_dim == 36
                    else tuple(f"base_cha_{i:02d}" for i in range(c_dim))
                )
            )
        rec_off = {
            "enabled": False,
            "zero_ulp_off": True,
            "n_sessions": int(ep_off.size),
            "channel_a_dim_out": int(base_out.shape[-1]) if base_out is not None else 0,
            "sources_verified": clean_sources,
        }
        return Wave3FTierASignalResult(
            enabled=False,
            channel_a_out=base_out,
            wave3f_extra_7=None,
            market_1m_head_5=None,
            market_1m_all_7=None,
            causal_yz_sigma=None,
            feature_names_out=fnames_off,
            receipt=rec_off,
        )

    ep = validate_mode_a_epochs(
        session_epochs,
        max_allowed_day=cfg.max_allowed_day,
        forbid_reserve=cfg.forbid_reserve,
        forbid_reserve_bridging=False,
    )
    n_t = int(ep.size)
    op = _as_strict_fp64(open_adj, "open_adj", expected_ndim=2)
    if int(op.shape[0]) != n_t:
        raise Wave3FSignalContractError(f"open_adj T={op.shape[0]} != len(session_epochs)={n_t}")
    n_a = int(op.shape[1])
    if n_a < 1:
        raise Wave3FSignalContractError("Asset dimension N must be >= 1")
    hi = _as_strict_fp64(high_adj, "high_adj", expected_shape=(n_t, n_a))
    lo = _as_strict_fp64(low_adj, "low_adj", expected_shape=(n_t, n_a))
    cl = _as_strict_fp64(close_adj, "close_adj", expected_shape=(n_t, n_a))
    act = _as_strict_bool(active_mask, "active_mask", expected_shape=(n_t, n_a))
    pids = _as_strict_int64(fm8_partition_ids, "fm8_partition_ids", expected_shape=(n_a,))
    cmask = (
        _as_strict_bool(core_mask, "core_mask", expected_shape=(n_a,))
        if core_mask is not None
        else None
    )

    if market_1m_overlays is None:
        raise Wave3FSignalContractError(
            "market_1m_overlays is required when enabled=True (7 Tier-A 1m market scalars)"
        )
    mkt_head_5, mkt_all_7, ov_meta = _sanitize_and_standardize_1m_overlays(
        market_1m_overlays,
        ep,
        train_cutoff_day=cfg.train_cutoff_day,
        min_train_obs=cfg.min_train_obs,
        avail_ts_ns_by_key=avail_ts_ns_by_key,
    )

    extra_7, yz_sigma = _compute_wave3f_micro5_and_inter2(
        session_epochs=ep,
        open_adj=op,
        high_adj=hi,
        low_adj=lo,
        close_adj=cl,
        active_mask=act,
        fm8_partition_ids=pids,
        core_mask=cmask,
        market_1m_all_7=mkt_all_7,
        config=cfg,
    )

    # Assemble Channel-A output: None -> [T, N, 7], 15 -> 36 -> 43, 36 -> 43!
    ch_a_out: np.ndarray
    fnames_out: tuple[str, ...]
    restored_w3c_21 = False
    if base_channel_a is None:
        ch_a_out = extra_7
        fnames_out = WAVE3F_EXTRA_7_NAMES
    else:
        base_f = _as_strict_fp64(base_channel_a, "base_channel_a", expected_ndim=3)
        if tuple(base_f.shape[:2]) != (n_t, n_a):
            raise Wave3FSignalContractError(
                f"base_channel_a shape[:2]={base_f.shape[:2]} != {(n_t, n_a)}"
            )
        if bool(np.any(np.abs(base_f[np.isfinite(base_f)]) > _FP32_MAX_F64)):
            raise Wave3FSignalContractError("base_channel_a exceeds FP32 representable range")
        base_fp32 = np.ascontiguousarray(
            np.nan_to_num(base_f, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32
        )
        c_in = int(base_fp32.shape[-1])
        if c_in == 36:
            ch_a_out = np.ascontiguousarray(
                np.concatenate([base_fp32, extra_7], axis=-1), dtype=np.float32
            )
            fnames_out = CHANNEL_A_43_NAMES
        elif c_in == 15 and cfg.attach_wave3c_21_if_15:
            if wave3c_extra_21 is not None:
                w3c_f = _as_strict_fp64(
                    wave3c_extra_21, "wave3c_extra_21", expected_shape=(n_t, n_a, 21)
                )
                w3c_21 = np.ascontiguousarray(
                    np.nan_to_num(w3c_f, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32
                )
            elif dollar_vol_raw is not None:
                dv = _as_strict_fp64(dollar_vol_raw, "dollar_vol_raw", expected_shape=(n_t, n_a))
                w3c_21 = _extract_wave3c_21_bridge(
                    session_epochs=ep,
                    open_adj=op,
                    high_adj=hi,
                    low_adj=lo,
                    close_adj=cl,
                    dollar_vol_raw=dv,
                    active_mask=act,
                    fm8_partition_ids=pids,
                    core_mask=cmask,
                    enforce_core_anchor=bool(cfg.enforce_core_anchor),
                    train_cutoff_day=cfg.train_cutoff_day,
                    max_allowed_day=cfg.max_allowed_day,
                    gap_reset_days=cfg.gap_reset_days,
                )
            else:
                raise Wave3FSignalContractError(
                    "BASE_15_REQUIRES_WAVE3C_21_OR_DOLLAR_VOL_RAW: pass wave3c_extra_21 "
                    "[T, N, 21] or dollar_vol_raw [T, N] (or set attach_wave3c_21_if_15=False)"
                )
            restored_w3c_21 = True
            ch_a_out = np.ascontiguousarray(
                np.concatenate([base_fp32, w3c_21, extra_7], axis=-1), dtype=np.float32
            )
            fnames_out = CHANNEL_A_43_NAMES
        elif c_in == 15:
            ch_a_out = np.ascontiguousarray(
                np.concatenate([base_fp32, extra_7], axis=-1), dtype=np.float32
            )
            fnames_out = CHANNEL_A_BASE_15_NAMES + WAVE3F_EXTRA_7_NAMES
        else:
            raise Wave3FSignalContractError(
                f"UNSUPPORTED_BASE_CHANNEL_A_DIM: expected 15 or 36, got {c_in}"
            )

    digest = hashlib.sha256(
        extra_7.tobytes() + mkt_all_7.tobytes() + ch_a_out.tobytes()
    ).hexdigest()
    receipt = {
        "enabled": True,
        "n_sessions": n_t,
        "n_assets": n_a,
        "min_day": int(ep[0]),
        "max_day": int(ep[-1]),
        "channel_a_dim_out": int(ch_a_out.shape[-1]),
        "wave3c_21_restored": restored_w3c_21,
        "market_1m_head_dim": 5,
        "market_1m_all_dim": 7,
        "active_fm8_codes": [int(x) for x in np.unique(pids[pids >= 0]).tolist()],
        "core_anchor_enforced": bool(cfg.enforce_core_anchor and cmask is not None),
        "b10_verified": True,
        "b10_train_counts": ov_meta["b10_train_counts"],
        "pit_verified": ov_meta["pit_verified"],
        "overlay_standardization_mode": ov_meta["standardization_mode"],
        "zero_surv_verified": True,
        "inv85_ready": True,
        "sources_verified": clean_sources,
        "payload_sha256": digest,
    }
    return Wave3FTierASignalResult(
        enabled=True,
        channel_a_out=ch_a_out,
        wave3f_extra_7=extra_7,
        market_1m_head_5=mkt_head_5,
        market_1m_all_7=mkt_all_7,
        causal_yz_sigma=yz_sigma,
        feature_names_out=fnames_out,
        receipt=receipt,
    )


# ---------------------------------------------------------------------------
# Session-Dict Enrichment Adapter for Wave 3F Campaign Runner (`#1374`)
# ---------------------------------------------------------------------------


def _to_numpy_lazy(val: Any, *, kind: str, name: str) -> tuple[np.ndarray, bool]:
    """Convert strict numpy array or torch.Tensor (lazy) without top-level torch import."""
    if isinstance(val, np.ma.MaskedArray):
        raise Wave3FSignalSealError(f"MASKED_ARRAY_FORBIDDEN[{name}]")
    if type(val) is np.ndarray:
        arr = val
        is_t = False
    elif type(val).__module__.startswith("torch") and hasattr(val, "detach"):
        arr = val.detach().cpu().numpy()
        is_t = True
    else:
        raise Wave3FSignalContractError(
            f"Expected exact np.ndarray or torch.Tensor for {name}, got {type(val).__qualname__}"
        )
    dt_name = str(arr.dtype.name).lower()
    for tok in _FORBIDDEN_DTYPE_TOKENS:
        if tok in dt_name:
            raise Wave3FSignalContractError(
                f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {arr.dtype}"
            )
    if kind == "fp":
        if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise Wave3FSignalContractError(
                f"STRICT_FP32_FP64_REQUIRED[{name}]: expected float32/float64, got {arr.dtype}"
            )
    elif kind == "int":
        if arr.dtype == np.dtype(np.bool_) or arr.dtype.kind not in ("i", "u"):
            raise Wave3FSignalContractError(
                f"STRICT_NON_BOOL_INT_REQUIRED[{name}]: expected integer dtype, got {arr.dtype}"
            )
        if arr.dtype.kind == "u" and arr.size > 0 and int(np.max(arr)) > INT64_MAX:
            raise Wave3FSignalContractError(f"INT64_OVERFLOW[{name}]: unsigned value > INT64_MAX")
    else:
        raise Wave3FSignalContractError(f"Unsupported tensor kind={kind!r} for {name}")
    return arr, is_t


def enrich_splits_with_wave3f_tier_a_signals(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    enabled: bool = True,
    sealed_root: str | Path | None = None,
    market_1m_overlays: Mapping[str, Any] | None = None,
    avail_ts_ns_by_key: Mapping[str, Any] | None = None,
    panel_ohlc_by_day: Mapping[str, Any] | None = None,
    source_names: Sequence[str] = ("sealed_v15_mode_a_us",),
    config: Wave3FTierASignalConfig | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Runner-friendly `15 -> 43` Channel-A & `1m` market context split enricher (`0-ULP` OFF).

    When `enabled=False`, returns untouched shallow dict of original session lists with zero
    tensor mutations (`0-ULP` OFF parity).
    When `enabled=True`, requires dense OHLC arrays (either via `panel_ohlc_by_day` containing
    `session_epochs`, `open_adj`, `high_adj`, `low_adj`, `close_adj`, `active_mask`,
    `fm8_partition_ids`, optional `dollar_vol_raw`, `wave3c_extra_21`, `core_mask`, `asset_ids`),
    builds the `[T, U, 43]` stack strictly causally, and returns cloned session dicts with
    `channel_a_features` (`[N, 43]` FP32), `market_1m_head_5` (`[5]` FP32), and
    `market_1m_all_7` (`[7]` FP32) attached.
    """
    _require_strict_bool(enabled, "enabled")
    if not isinstance(splits, Mapping):
        raise Wave3FSignalContractError("splits must be a Mapping[str, Sequence[Mapping]]")
    validate_wave3f_source_names(source_names)

    if not enabled:
        # Preserve exact existing channel_a_dim without mutating any session dict or tensor
        ch_dim = 15
        for slist in splits.values():
            if slist and "channel_a_features" in slist[0]:
                arr0, _ = _to_numpy_lazy(
                    slist[0]["channel_a_features"], kind="fp", name="channel_a_features"
                )
                ch_dim = int(arr0.shape[-1])
                break
        return (
            {k: list(v) for k, v in splits.items()},
            {
                "wave3f_signals_enabled": False,
                "zero_ulp_off": True,
                "channel_a_dim": ch_dim,
            },
        )

    if panel_ohlc_by_day is None or not isinstance(panel_ohlc_by_day, Mapping):
        raise Wave3FSignalContractError("panel_ohlc_by_day mapping is required when enabled=True")
    cfg = Wave3FTierASignalConfig(enabled=True) if config is None else config
    if not cfg.enabled:
        raise Wave3FSignalContractError("enabled=True conflicts with config.enabled=False")
    cfg.validate()

    ep_panel = validate_mode_a_epochs(
        panel_ohlc_by_day["session_epochs"],
        max_allowed_day=cfg.max_allowed_day,
        forbid_reserve=cfg.forbid_reserve,
        forbid_reserve_bridging=False,
    )
    ov_vals = market_1m_overlays
    ov_av = avail_ts_ns_by_key
    if ov_vals is None:
        if sealed_root is None:
            raise Wave3FSignalContractError(
                "Provide either market_1m_overlays or sealed_root when enabled=True"
            )
        ov_vals, ov_av = load_tier_a_1m_market_overlays_mode_a(
            sealed_root,
            ep_panel,
            train_cutoff_day=cfg.train_cutoff_day,
            max_allowed_day=cfg.max_allowed_day,
            min_train_obs=cfg.min_train_obs,
            forbid_reserve=cfg.forbid_reserve,
        )

    stack_res = build_wave3f_tier_a_signal_stack(
        session_epochs=ep_panel,
        open_adj=panel_ohlc_by_day["open_adj"],
        high_adj=panel_ohlc_by_day["high_adj"],
        low_adj=panel_ohlc_by_day["low_adj"],
        close_adj=panel_ohlc_by_day["close_adj"],
        active_mask=panel_ohlc_by_day["active_mask"],
        fm8_partition_ids=panel_ohlc_by_day["fm8_partition_ids"],
        market_1m_overlays=ov_vals,
        avail_ts_ns_by_key=ov_av,
        base_channel_a=panel_ohlc_by_day.get("base_channel_a"),
        wave3c_extra_21=panel_ohlc_by_day.get("wave3c_extra_21"),
        dollar_vol_raw=panel_ohlc_by_day.get("dollar_vol_raw"),
        core_mask=panel_ohlc_by_day.get("core_mask"),
        source_names=source_names,
        config=cfg,
    )
    day_to_t = {int(d): i for i, d in enumerate(ep_panel.tolist())}
    panel_uids = (
        _as_strict_int64(
            panel_ohlc_by_day["asset_ids"], "panel_ohlc_by_day[asset_ids]", expected_ndim=1
        )
        if "asset_ids" in panel_ohlc_by_day
        else np.arange(0, int(stack_res.wave3f_extra_7.shape[1]), dtype=np.int64)
    )
    uid_to_u = {int(u): idx for idx, u in enumerate(panel_uids.tolist())}
    w3c_21_arr = None
    if (
        bool(stack_res.receipt.get("wave3c_21_restored"))
        and stack_res.channel_a_out is not None
        and int(stack_res.channel_a_out.shape[-1]) == 43
    ):
        w3c_21_arr = stack_res.channel_a_out[:, :, 15:36]
    elif panel_ohlc_by_day.get("base_channel_a") is None and cfg.attach_wave3c_21_if_15:
        if panel_ohlc_by_day.get("wave3c_extra_21") is not None:
            w3c_21_arr = _as_strict_fp64(
                panel_ohlc_by_day["wave3c_extra_21"], "wave3c_extra_21", expected_ndim=3
            ).astype(np.float32, copy=False)
        elif panel_ohlc_by_day.get("dollar_vol_raw") is not None:
            pids_panel = _as_strict_int64(
                panel_ohlc_by_day["fm8_partition_ids"], "fm8_partition_ids", expected_ndim=1
            )
            cmask_panel = (
                _as_strict_bool(panel_ohlc_by_day["core_mask"], "core_mask", expected_ndim=1)
                if panel_ohlc_by_day.get("core_mask") is not None
                else None
            )
            w3c_21_arr = _extract_wave3c_21_bridge(
                session_epochs=ep_panel,
                open_adj=_as_strict_fp64(panel_ohlc_by_day["open_adj"], "open_adj"),
                high_adj=_as_strict_fp64(panel_ohlc_by_day["high_adj"], "high_adj"),
                low_adj=_as_strict_fp64(panel_ohlc_by_day["low_adj"], "low_adj"),
                close_adj=_as_strict_fp64(panel_ohlc_by_day["close_adj"], "close_adj"),
                dollar_vol_raw=_as_strict_fp64(
                    panel_ohlc_by_day["dollar_vol_raw"], "dollar_vol_raw"
                ),
                active_mask=_as_strict_bool(panel_ohlc_by_day["active_mask"], "active_mask"),
                fm8_partition_ids=pids_panel,
                core_mask=cmask_panel,
                enforce_core_anchor=bool(cfg.enforce_core_anchor),
                train_cutoff_day=cfg.train_cutoff_day,
                max_allowed_day=cfg.max_allowed_day,
                gap_reset_days=cfg.gap_reset_days,
            )

    torch_mod = None
    out_splits: dict[str, list[dict[str, Any]]] = {}
    final_dim = 0
    for split_name, slist in splits.items():
        new_list: list[dict[str, Any]] = []
        for sess in slist:
            s_new = dict(sess)
            d_i = _require_strict_int(sess["day_int"], f"{split_name}.day_int")
            t_pos = day_to_t.get(d_i)
            if t_pos is None:
                raise Wave3FSignalSealError(
                    f"SESSION_DAY_MISSING_FROM_PANEL: split={split_name} day_int={d_i}"
                )
            aids_np, is_torch = _to_numpy_lazy(
                sess["asset_ids"], kind="int", name=f"{split_name}.asset_ids"
            )
            if aids_np.ndim != 1:
                raise Wave3FSignalContractError(
                    f"{split_name}.asset_ids expected 1D, got shape={aids_np.shape}"
                )
            aids_1d = aids_np.astype(np.int64, copy=False)
            n_s = aids_1d.size

            # Gather wave3f_extra_7 (+ optional wave3c_21) cleanly with zero-padded missing UIDs
            add_7 = np.zeros((n_s, 7), dtype=np.float32)
            add_21 = np.zeros((n_s, 21), dtype=np.float32) if w3c_21_arr is not None else None
            for row_i, uid in enumerate(aids_1d.tolist()):
                u_pos = uid_to_u.get(int(uid))
                if u_pos is not None:
                    add_7[row_i] = stack_res.wave3f_extra_7[t_pos, u_pos]
                    if add_21 is not None and w3c_21_arr is not None:
                        add_21[row_i] = w3c_21_arr[t_pos, u_pos]

            if "channel_a_features" in sess and sess["channel_a_features"] is not None:
                base_np, base_is_torch = _to_numpy_lazy(
                    sess["channel_a_features"],
                    kind="fp",
                    name=f"{split_name}.channel_a_features",
                )
                if base_np.ndim != 2 or int(base_np.shape[0]) != n_s:
                    raise Wave3FSignalContractError(
                        f"{split_name}.channel_a_features expected shape ({n_s}, C), "
                        f"got {base_np.shape}"
                    )
                is_torch = is_torch or base_is_torch
                base_32 = np.ascontiguousarray(base_np, dtype=np.float32)
                c_b = int(base_32.shape[-1])
                if c_b == 36:
                    merged = np.ascontiguousarray(
                        np.concatenate([base_32, add_7], axis=-1), dtype=np.float32
                    )
                elif c_b == 15 and add_21 is not None:
                    merged = np.ascontiguousarray(
                        np.concatenate([base_32, add_21, add_7], axis=-1), dtype=np.float32
                    )
                elif c_b == 15 and not cfg.attach_wave3c_21_if_15:
                    merged = np.ascontiguousarray(
                        np.concatenate([base_32, add_7], axis=-1), dtype=np.float32
                    )
                else:
                    raise Wave3FSignalContractError(
                        f"Session channel_a_features dim={c_b} incompatible "
                        f"(attach_wave3c_21_if_15={cfg.attach_wave3c_21_if_15}, "
                        f"has_w3c_21={add_21 is not None})"
                    )
            else:
                merged = add_7

            final_dim = int(merged.shape[-1])
            m5 = stack_res.market_1m_head_5[t_pos].copy()
            m7 = stack_res.market_1m_all_7[t_pos].copy()
            if is_torch:
                if torch_mod is None:
                    torch_mod = importlib.import_module("torch")
                s_new["channel_a_features"] = torch_mod.from_numpy(merged)
                s_new["market_1m_head_5"] = torch_mod.from_numpy(m5)
                s_new["market_1m_all_7"] = torch_mod.from_numpy(m7)
            else:
                s_new["channel_a_features"] = merged
                s_new["market_1m_head_5"] = m5
                s_new["market_1m_all_7"] = m7
            new_list.append(s_new)
        out_splits[split_name] = new_list

    meta = {
        "wave3f_signals_enabled": True,
        "channel_a_dim": final_dim,
        "market_1m_head_dim": 5,
        "market_1m_all_dim": 7,
        "stack_receipt": dict(stack_res.receipt),
    }
    return out_splits, meta


# ---------------------------------------------------------------------------
# Block-Coherent SSL Interleaver (`RC-3` Cure — `#1366` / `#1371`)
# ---------------------------------------------------------------------------


def _normalize_index_sequence_or_count(raw: Any, name: str) -> list[int]:
    """Accept non-negative strict int count `n` OR exact `list`/`tuple`/`ndarray` of ints."""
    if type(raw) in (bool, np.bool_):
        raise Wave3FSignalContractError(f"{name} must not be bool")
    if type(raw) is int or isinstance(raw, np.integer):
        n = _require_strict_int(raw, name)
        if n < 0:
            raise Wave3FSignalContractError(f"{name} count must be >= 0, got {n}")
        if n > DEFAULT_MAX_PREFLIGHT_ELEMENTS:
            raise Wave3FSignalContractError(
                f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: {n:,} > "
                f"{DEFAULT_MAX_PREFLIGHT_ELEMENTS:,}"
            )
        return list(range(n))
    arr = _as_strict_int64(raw, name, expected_ndim=1)
    if arr.size > 0 and int(np.min(arr)) < 0:
        raise Wave3FSignalContractError(f"{name} indices must be >= 0")
    return [int(v) for v in arr.tolist()]


def interleave_ds1_ds2_blocks_v3f(
    ds1_indices: Any,
    ds2_indices: Any,
    *,
    accum_steps: int = 8,
    min_block_len: int | None = None,
    enabled: bool = True,
) -> BlockInterleaveResult:
    """Block-coherent DS1/DS2 SSL interleaver curing Wave 3C's `99.90%` memory reset bug.

    - `enabled=False`: exact bit-for-bit legacy 1-by-1 Bresenham interleaving (`0-ULP` OFF).
    - `enabled=True`: groups DS1 and DS2 into contiguous chronological blocks of length
      `block_size = max(accum_steps, min_block_len or accum_steps)` and interleaves blocks
      proportionally via Bresenham, guaranteeing:
      1. Exact bijection (every DS1 and DS2 index appears once, zero drops/duplicates),
      2. Exact chronological order preserved within DS1 and within DS2,
      3. Continuous memory horizon `T_eff >= accum_steps` on all full blocks (slashing switches
         on `(2520, 2520)` from `5,039/5,040` [`99.98%`] to `<= 1/block_size`!).
    """
    _require_strict_bool(enabled, "enabled")
    acc = _require_strict_int(accum_steps, "accum_steps")
    if acc < 1:
        raise Wave3FSignalContractError(f"accum_steps must be >= 1, got {acc}")
    if min_block_len is not None:
        mbl = _require_strict_int(min_block_len, "min_block_len")
        if mbl < 1:
            raise Wave3FSignalContractError(f"min_block_len must be >= 1, got {mbl}")
        block_size = max(acc, mbl)
    else:
        block_size = acc

    a1 = _normalize_index_sequence_or_count(ds1_indices, "ds1_indices")
    a2 = _normalize_index_sequence_or_count(ds2_indices, "ds2_indices")
    n1, n2 = len(a1), len(a2)

    schedule: list[tuple[str, int]] = []
    if n1 == 0:
        schedule = [("ds2", i) for i in a2]
    elif n2 == 0:
        schedule = [("ds1", i) for i in a1]
    elif not enabled:
        # Exact legacy `wave3c_symmetric_sector_and_signals.interleave_ds1_ds2_indices` parity!
        i1 = 0
        i2 = 0
        total = n1 + n2
        for _ in range(total):
            want_ds1 = (i1 < n1) and (i2 >= n2 or (i1 + 0.5) / float(n1) < (i2 + 0.5) / float(n2))
            if want_ds1:
                schedule.append(("ds1", a1[i1]))
                i1 += 1
            else:
                schedule.append(("ds2", a2[i2]))
                i2 += 1
    else:
        # Partition into contiguous chronological blocks of length `block_size`
        blocks_1 = [a1[i : i + block_size] for i in range(0, n1, block_size)]
        blocks_2 = [a2[i : i + block_size] for i in range(0, n2, block_size)]
        b1, b2 = len(blocks_1), len(blocks_2)
        j1 = 0
        j2 = 0
        for _ in range(b1 + b2):
            want_1 = (j1 < b1) and (j2 >= b2 or (j1 + 0.5) / float(b1) < (j2 + 0.5) / float(b2))
            if want_1:
                for idx in blocks_1[j1]:
                    schedule.append(("ds1", idx))
                j1 += 1
            else:
                for idx in blocks_2[j2]:
                    schedule.append(("ds2", idx))
                j2 += 1

    # Compute exact telemetry & bijection/chronology verification
    total_len = len(schedule)
    n_switches = 0
    runs: list[tuple[str, int]] = []
    cur_len = 0
    prev_tag: str | None = None
    step_aligned = True
    for pos, (tag, _idx) in enumerate(schedule):
        if prev_tag is None:
            cur_len = 1
        elif tag == prev_tag:
            cur_len += 1
        else:
            n_switches += 1
            runs.append((prev_tag, cur_len))
            if (pos % acc) != 0:
                step_aligned = False
            cur_len = 1
        prev_tag = tag
    if cur_len > 0 and prev_tag is not None:
        runs.append((prev_tag, cur_len))

    out_1 = [idx for tag, idx in schedule if tag == "ds1"]
    out_2 = [idx for tag, idx in schedule if tag == "ds2"]
    chrono_ok = (out_1 == a1) and (out_2 == a2)
    unique_ok = (len(set(a1)) == n1) and (len(set(a2)) == n2)
    bij_ok = (len(schedule) == n1 + n2) and chrono_ok and unique_ok
    reset_rate = float(n_switches) / float(max(total_len, 1))
    run_lens = [rl for _, rl in runs]
    mean_run = float(sum(run_lens)) / float(max(len(run_lens), 1)) if run_lens else 0.0
    # Exclude each stream's final remainder run when computing min full-block run length
    last_idx_by_tag: dict[str, int] = {}
    for r_i, (tg, _) in enumerate(runs):
        last_idx_by_tag[tg] = r_i
    full_runs = [rl for r_i, (tg, rl) in enumerate(runs) if r_i != last_idx_by_tag[tg]]
    if not full_runs:
        full_runs = run_lens
    min_full_run = int(min(full_runs)) if full_runs else 0
    sched_json = json.dumps(schedule, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sched_sha = hashlib.sha256(sched_json).hexdigest()

    receipt = BlockInterleaveReceipt(
        enabled=bool(enabled),
        n_ds1=n1,
        n_ds2=n2,
        accum_steps=acc,
        block_size=int(block_size) if enabled else 1,
        n_domain_switches=n_switches,
        reset_rate=reset_rate,
        mean_contiguous_run_len=mean_run,
        min_full_block_run_len=min_full_run,
        chronological_preserved=chrono_ok,
        bijection_verified=bij_ok,
        step_boundary_aligned=step_aligned,
        schedule_sha256=sched_sha,
    )
    return BlockInterleaveResult(schedule=schedule, receipt=receipt)
