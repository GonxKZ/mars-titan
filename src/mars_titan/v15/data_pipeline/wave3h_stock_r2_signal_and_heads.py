#!/usr/bin/env python3
"""Wave 3H High-R^2 Stock-Prediction Signals, Cross-Market Lead-Lag & Decoupled Heads (`#1481`).

Turns the empirically verified First-Principles Mode-A R^2 breakthroughs (`#1468`, `#1471`, `#1474`)
into a single, strictly additive, reversible (`enabled=False` `0-ULP` OFF) production module:
1. Decoupled 2-Head Causal Overnight (`C_t -> O_{t+1}`) + Intraday (`O_{t+1} -> C_{t+1}`)
   decomposition, pure-FP64 decoupled precision engine (`DecoupledOvernightIntradayEngine3H`), and
   lazy PyTorch `nn.Module` head (`build_decoupled_overnight_intraday_head_torch`) eliminating the
   `50%–67%` ON/ID sign-cancellation tug-of-war (`#1468`: `3.6x–13x` OOS R^2!).
2. Strict-UTC Cross-Market Lead-Lag Builder (`build_cross_market_lead_lag_features_utc`) enforcing
   exact `avail_ts_ns <= target_cutoff_ns` (`US 20:00Z -> CN 01:00Z` `+26.9%` ON / `26.7x` H_O2O;
   `CN 07:00Z -> US 13:00Z` `+6.55%` ON / `2.0x` H_O2O; `CRYPTO 24/7 -> Mon` asymmetric crash gap)
   with fail-closed `+1 ns` lookahead rejection and honest `ERA_ABSENT` pre-2014-09 masking.
3. Linear-HAR Skip + Bounded Nonlinear Residual Structural Heads
   (`LinearSkipHARStructuralEngine3H`, `build_linear_skip_har_structural_head_torch`,
   `build_har_cj_features_fp64`) guaranteeing exact linear extrapolation under out-of-domain
   2020 COVID volatility shocks (`0.90–0.96+` R^2 on `log(RV)` & `log(DollarVol)`, zero leaf-clip!).
4. Causal `log1p(asset_age_sessions)` IPO Conditioning (`#1471`/`#1474`: `+272 bps` IPO R^2 &
   cures seasoned `RankIC` dilution), `12` Causal CN `+-10%` Limit-Hit Physics Features + Open-Lock
   Mask (`#1471`: `5.37x` executable CN R^2, strictly FM-8 CN-only!), and Strictly Additive
   Multi-View Denoising (`MP-RMT` lagged `T_w=63` + `Kalman-EMA` `K=0.32` + `Vol-Clock` `1/sigma_YZ`
   + `#1474` Huber `c=1.5` `amihud_21d_size_resid` & `3*tanh(roll_z/3)` `roll_x_rev5` stabilizers).

Hard Seals:
- Zero top-level `torch` imports (`PURE_NUMPY_OK=True`), zero bare `assert`s, strict FP32/FP64
  (`#1934`), zero hot-path PyTorch host syncs, `#419` strict standalone `F1..F5`.
- Exact `0-ULP` reversible OFF (`enabled=False`: preserves exact `-0.0` sign bits, `0` params,
  `0` buffers, `0` RNG calls, still enforces source/seal/precision hygiene!).
- Strict Mode-A (`[-16071..18627]`, `0` Reserve `13149..14609`, `0` EVAL, `0` Mode B `>= 19723`,
  `0` `scaler_train.json`, `0` Tier-B FINRA / Tier-C survivorship sources).
"""

from __future__ import annotations

import hashlib
import importlib
import itertools
import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import unquote

import numpy as np

# ---------------------------------------------------------------------------
# Canonical Mode-A Seal, UTC Clock & Schema Constants
# ---------------------------------------------------------------------------

MIN_MODE_A_EPOCH_DAY: int = -16071  # 1926-01-01 UTC
RESERVE_START_EPOCH_DAY: int = 13149  # 2006-01-01 UTC (SEALED RESERVE)
RESERVE_END_EPOCH_DAY: int = 14609  # 2009-12-31 UTC (SEALED RESERVE)
TRAIN_END_EPOCH_DAY: int = 17149  # 2016-12-14 UTC (TRAIN CUTOFF)
DEV_END_EPOCH_DAY: int = 18627  # 2020-12-31 UTC (MAX MODE-A DAY)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 UTC (SEALED MODE B)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_3H: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)
CHINEXT_20PCT_REFORM_EPOCH_DAY: int = 18498  # 2020-08-24 UTC

DAY_NS: int = 86_400_000_000_000
US_MOO_CUTOFF_OFFSET_NS: int = 13 * 3600 * 1_000_000_000  # 13:00 UTC (< 09:28 ET MOO)
CN_MOO_CUTOFF_OFFSET_NS: int = 1 * 3600 * 1_000_000_000  # 01:00 UTC (< 09:15 CST call)
US_CLOSE_UTC_OFFSET_NS: int = 20 * 3600 * 1_000_000_000  # 20:00 UTC (16:00 EDT close)
CN_CLOSE_UTC_OFFSET_NS: int = 7 * 3600 * 1_000_000_000  # 07:00 UTC (15:00 CST close)
CRYPTO_CLOSE_UTC_OFFSET_NS: int = DAY_NS  # 00:00 UTC next calendar day

FM8_LEGAL_CODES: tuple[int, ...] = (17, 18, 22, 23, 35, 38, 39, 52, 53)
FM8_US_CODE: int = 17
FM8_CN_CODE: int = 35
FM8_CN_CODES: tuple[int, ...] = (35, 38, 39)
FM8_CRYPTO_CODE: int = 52
CANONICAL_FAMILIES: tuple[str, ...] = ("F1", "F2", "F3", "F4", "F5")

INT64_MIN: int = -(1 << 63)
INT64_MAX: int = (1 << 63) - 1
DEFAULT_MAX_PREFLIGHT_ELEMENTS: int = 32_000_000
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
_ALPHA_DIGIT_SPLIT_RE = re.compile(r"[^a-z0-9]+|(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")

_BANNED_SOURCE_SUBSTRINGS: tuple[tuple[str, str], ...] = (
    ("scaler_train", "PRECOMPUTED_SCALER_TRAIN_BANNED"),
    ("mode_b", "MODE_B_SEALED_SOURCE_BANNED"),
    ("modeb", "MODE_B_SEALED_SOURCE_BANNED"),
    ("holdout_2024", "MODE_B_HOLDOUT_2024_BANNED"),
    ("lake_2024", "MODE_B_LAKE_2024_BANNED"),
    ("reserve_2006", "RESERVE_2006_2009_SOURCE_BANNED"),
    ("preds_eval", "EVAL_PREDS_SOURCE_BANNED"),
    ("eval_holdout", "EVAL_HOLDOUT_SOURCE_BANNED"),
    ("omni_5fam", "OMNI_ENSEMBLE_SOURCE_BANNED"),
    ("omni_panel", "OMNI_ENSEMBLE_SOURCE_BANNED"),
    ("finra_cnms", "TIER_B_FINRA_B10_BANNED"),
    ("finra_shortflow", "TIER_B_FINRA_B10_BANNED"),
    ("finra_regsho", "TIER_B_FINRA_B10_BANNED"),
    ("intraday_10tf_v2", "TIER_C_P0_SURV_1_INTRADAY_10TF_V2_BANNED"),
    ("per_asset_session_rescued", "TIER_C_PER_ASSET_1M_RESCUED_BANNED"),
    ("rescued_fp32", "TIER_C_RESCUED_FP32_BANNED"),
    ("static_gics", "TIER_C_STATIC_GICS_BANNED"),
    ("static_sic", "TIER_C_STATIC_SIC_BANNED"),
    ("quantmind", "TIER_C_QUANTMIND_US_SURVIVORSHIP_BANNED"),
    ("price_raw", "TIER_C_PRICE_RAW_BANNED"),
)
_BANNED_EXACT_TOKENS: frozenset[str] = frozenset(
    {"amex", "eval", "finra", "gics", "holdout", "modeb", "omni", "reserve", "sic"}
)
_BANNED_TOKEN_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("intraday", "10"),
        ("lake", "2024"),
        ("mode", "b"),
        ("post", "2020"),
        ("preds", "eval"),
        ("price", "raw"),
        ("scaler", "train"),
    }
)

CROSS_MARKET_US_8_NAMES: tuple[str, ...] = (
    "xmk_cn_r_cc_utc07",
    "xmk_cn_r_oc_utc07",
    "xmk_cn_breadth_utc07",
    "xmk_cn_log_rv_utc07",
    "xmk_cry_btc_ret1d_utc00",
    "xmk_cry_btc_weekend_2d_utc00",
    "xmk_cry_btc_mon_crash_flag",
    "xmk_cry_era_avail",
)

CROSS_MARKET_CN_8_NAMES: tuple[str, ...] = (
    "xmk_us_r_cc_utc20",
    "xmk_us_r_oc_utc20",
    "xmk_us_breadth_utc20",
    "xmk_us_log_rv_utc20",
    "xmk_cry_btc_ret1d_utc00",
    "xmk_cry_btc_weekend_2d_utc00",
    "xmk_cry_btc_mon_crash_flag",
    "xmk_cry_era_avail",
)

IPO_AGE_4_NAMES: tuple[str, ...] = (
    "w3h_log1p_age",
    "w3h_is_first_year",
    "w3h_age_x_rev1d",
    "w3h_age_x_vol21d",
)

CN_LIMIT_PHYSICS_12_NAMES: tuple[str, ...] = (
    "cn_hit_lim_up_1d",
    "cn_hit_lim_dn_1d",
    "cn_locked_up_1d",
    "cn_locked_dn_1d",
    "cn_broken_up_zhaban_1d",
    "cn_broken_dn_1d",
    "cn_near_lim_up_magnet_1d",
    "cn_near_lim_dn_magnet_1d",
    "cn_lim_up_cnt_5d",
    "cn_lim_dn_cnt_5d",
    "cn_lim_up_x_vol_surp",
    "cn_lim_dn_x_vol_surp",
)

MULTIVIEW_DENOISE_3_NAMES: tuple[str, ...] = (
    "w3h_denoise_rmt_idio",
    "w3h_denoise_kalman_ema",
    "w3h_denoise_vol_clock",
)

__all__ = [
    "CANONICAL_FAMILIES",
    "CHINEXT_20PCT_REFORM_EPOCH_DAY",
    "CN_CLOSE_UTC_OFFSET_NS",
    "CN_LIMIT_PHYSICS_12_NAMES",
    "CN_MOO_CUTOFF_OFFSET_NS",
    "CROSS_MARKET_CN_8_NAMES",
    "CROSS_MARKET_US_8_NAMES",
    "CRYPTO_CLOSE_UTC_OFFSET_NS",
    "DAY_NS",
    "DEV_END_EPOCH_DAY",
    "FM8_CN_CODE",
    "FM8_CN_CODES",
    "FM8_CRYPTO_CODE",
    "FM8_LEGAL_CODES",
    "FM8_US_CODE",
    "IPO_AGE_4_NAMES",
    "MIN_MODE_A_EPOCH_DAY",
    "MODE_B_EPOCH_DAY",
    "MULTIVIEW_DENOISE_3_NAMES",
    "PROTOCOL_MODE_CONTINUOUS_EXPANDING",
    "PROTOCOL_MODE_RESERVE_SEALED",
    "RESERVE_END_EPOCH_DAY",
    "RESERVE_START_EPOCH_DAY",
    "VALID_PROTOCOL_MODES_3H",
    "TRAIN_END_EPOCH_DAY",
    "US_CLOSE_UTC_OFFSET_NS",
    "US_MOO_CUTOFF_OFFSET_NS",
    "AdditiveDenoiseResult3H",
    "CNLimitPhysicsResult3H",
    "CrossMarketLeadLagConfig3H",
    "CrossMarketLeadLagResult3H",
    "CrossMarketStream3H",
    "DecoupledOvernightIntradayConfig3H",
    "DecoupledOvernightIntradayEngine3H",
    "DecoupledOvernightIntradayFitResult3H",
    "IPOAgeResult3H",
    "LinearSkipHARConfig3H",
    "LinearSkipHARFitResult3H",
    "LinearSkipHARStructuralEngine3H",
    "Wave3HBundleConfig",
    "Wave3HBundleResult",
    "Wave3HContractError",
    "Wave3HSealError",
    "build_additive_multiview_denoising_fp64",
    "build_causal_ipo_age_features_fp64",
    "build_cn_limit_hit_physics_12_fp64",
    "build_cross_market_lead_lag_features_utc",
    "build_decoupled_overnight_intraday_head_torch",
    "build_har_cj_features_fp64",
    "build_linear_skip_har_structural_head_torch",
    "build_wave3h_stock_r2_bundle",
    "decompose_o2o_and_c2c_legs_fp64",
    "stabilize_wave3f_anomalous_channels_fp64",
    "validate_mode_a_epochs_3h",
    "validate_wave3h_source_names",
    "verify_utc_aligned_timestamps",
]


# ---------------------------------------------------------------------------
# Typed Fail-Closed Exceptions (ZERO Bare Asserts)
# ---------------------------------------------------------------------------


class Wave3HSealError(ValueError):
    """Raised pre-materialization on Mode-B, EVAL, Reserve, UTC/PIT, or banned source breaches."""


class Wave3HContractError(ValueError):
    """Raised on `#1934` precision, `#419` family, MaskedArray, shape, or budget violations."""


# ---------------------------------------------------------------------------
# Pre-Materialization Closed-Allowlist Validators (`#1934`, Zero OOM, Zero Subclass)
# ---------------------------------------------------------------------------


def _require_strict_bool(val: Any, name: str) -> bool:
    if type(val) is bool:
        return val
    if type(val) is np.bool_:
        return bool(val)
    raise Wave3HContractError(f"{name} must be strict bool, got {type(val).__qualname__}")


def _require_strict_int(val: Any, name: str) -> int:
    if type(val) in (bool, np.bool_):
        raise Wave3HContractError(f"{name} must be strict int (not bool)")
    if type(val) is int:
        out = val
    elif isinstance(val, np.integer) and not isinstance(val, np.bool_):
        out = int(val)
    else:
        raise Wave3HContractError(f"{name} must be strict int, got {type(val).__qualname__}")
    if out < INT64_MIN or out > INT64_MAX:
        raise Wave3HContractError(f"INT64_OVERFLOW[{name}]: {out} outside int64 range")
    return out


def _require_strict_float(val: Any, name: str) -> float:
    if type(val) in (bool, np.bool_):
        raise Wave3HContractError(f"{name} must be float (not bool)")
    if type(val) in (int, float):
        out = float(val)
    elif isinstance(val, (np.floating, np.integer)) and not isinstance(val, np.bool_):
        dt_name = str(np.dtype(type(val)).name).lower()
        for tok in _FORBIDDEN_DTYPE_TOKENS:
            if tok in dt_name:
                raise Wave3HContractError(f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: {dt_name}")
        out = float(val)
    else:
        raise Wave3HContractError(f"{name} must be finite float, got {type(val).__qualname__}")
    if not math.isfinite(out):
        raise Wave3HContractError(f"{name} must be finite, got {out!r}")
    return out


def _require_canonical_family(family: Any, name: str = "family") -> str:
    if type(family) is not str or family not in CANONICAL_FAMILIES:
        raise Wave3HContractError(
            f"STANDALONE_FAMILY_VIOLATION[{name}]: expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r}"
        )
    return family


def _check_ndarray_dtype_strict(arr: np.ndarray, name: str, *, mode: str) -> None:
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave3HSealError(f"MASKED_ARRAY_FORBIDDEN[{name}]")
    if type(arr) is not np.ndarray:
        raise Wave3HContractError(
            f"NDARRAY_SUBCLASS_FORBIDDEN[{name}]: expected exact np.ndarray, "
            f"got {type(arr).__qualname__}"
        )
    dt_name = str(arr.dtype.name).lower()
    for tok in _FORBIDDEN_DTYPE_TOKENS:
        if tok in dt_name:
            raise Wave3HContractError(f"FORBIDDEN_LOW_PRECISION_DTYPE[{name}]: got {arr.dtype}")
    if mode == "float":
        if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise Wave3HContractError(f"STRICT_FP32_FP64_REQUIRED[{name}]: got dtype={arr.dtype}")
    elif mode == "int":
        if arr.dtype == np.dtype(np.bool_) or arr.dtype.kind not in ("i", "u"):
            raise Wave3HContractError(f"STRICT_INT_REQUIRED[{name}]: got dtype={arr.dtype}")
        if arr.dtype.kind == "u" and arr.size > 0 and int(np.max(arr)) > INT64_MAX:
            raise Wave3HContractError(f"INT64_OVERFLOW[{name}]: unsigned > INT64_MAX")
    elif mode == "bool":
        if arr.dtype != np.dtype(np.bool_):
            raise Wave3HContractError(f"STRICT_BOOL_REQUIRED[{name}]: got dtype={arr.dtype}")
    else:
        raise Wave3HContractError(f"Internal invalid mode={mode!r}")


def _preflight_inspect_closed(
    obj: Any,
    name: str,
    *,
    mode: str,
    max_elements: int = DEFAULT_MAX_PREFLIGHT_ELEMENTS,
    depth: int = 0,
    memo: dict[int, tuple[tuple[int, ...], int]] | None = None,
) -> tuple[tuple[int, ...], int]:
    """Zero-copy DAG-memoized closed-allowlist preflight (`< 8 MiB` OOM & wrapper firewall)."""
    if depth > _MAX_CONTAINER_DEPTH:
        raise Wave3HContractError(f"MAX_CONTAINER_DEPTH_EXCEEDED[{name}]")
    if memo is None:
        memo = {}
    if isinstance(obj, np.ma.MaskedArray):
        raise Wave3HSealError(f"MASKED_ARRAY_FORBIDDEN[{name}]")
    if isinstance(obj, memoryview):
        raise Wave3HContractError(f"MEMORYVIEW_FORBIDDEN[{name}]")
    if type(obj) is np.ndarray:
        _check_ndarray_dtype_strict(obj, name, mode=mode)
        n_el = int(obj.size)
        if n_el > max_elements:
            raise Wave3HContractError(
                f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: {n_el:,} > {max_elements:,}"
            )
        return tuple(int(s) for s in obj.shape), n_el
    if isinstance(obj, np.ndarray):
        raise Wave3HContractError(
            f"NDARRAY_SUBCLASS_FORBIDDEN[{name}]: got {type(obj).__qualname__}"
        )
    if type(obj) in (list, tuple):
        oid = id(obj)
        if oid in memo:
            return memo[oid]
        n = len(obj)
        if n == 0:
            res = ((0,), 0)
            memo[oid] = res
            return res
        if n > max_elements:
            raise Wave3HContractError(
                f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: {n:,} > {max_elements:,}"
            )
        first_shape: tuple[int, ...] | None = None
        total = 0
        for item in obj:
            s_i, c_i = _preflight_inspect_closed(
                item, name, mode=mode, max_elements=max_elements, depth=depth + 1, memo=memo
            )
            if first_shape is None:
                first_shape = s_i
            elif s_i != first_shape:
                raise Wave3HContractError(
                    f"JAGGED_SEQUENCE_FORBIDDEN[{name}]: {first_shape} vs {s_i}"
                )
            total += c_i
            if total > max_elements:
                raise Wave3HContractError(
                    f"PREFLIGHT_ELEMENT_BUDGET_EXCEEDED[{name}]: {total:,} > {max_elements:,}"
                )
        res = ((n, *(first_shape or ())), total)
        memo[oid] = res
        return res
    # Scalar leaf validation
    if mode == "float":
        if type(obj) is float or (
            isinstance(obj, np.floating) and type(obj) in (np.float32, np.float64)
        ):
            return (), 1
        raise Wave3HContractError(
            f"STRICT_FP_SCALAR_REQUIRED[{name}]: got {type(obj).__qualname__}"
        )
    if mode == "int":
        if type(obj) is int:
            if obj < INT64_MIN or obj > INT64_MAX:
                raise Wave3HContractError(f"INT64_OVERFLOW[{name}]")
            return (), 1
        if isinstance(obj, np.integer) and not isinstance(obj, np.bool_):
            if int(obj) < INT64_MIN or int(obj) > INT64_MAX:
                raise Wave3HContractError(f"INT64_OVERFLOW[{name}]")
            return (), 1
        raise Wave3HContractError(
            f"STRICT_INT_SCALAR_REQUIRED[{name}]: got {type(obj).__qualname__}"
        )
    if mode == "bool":
        if type(obj) in (bool, np.bool_):
            return (), 1
        raise Wave3HContractError(
            f"STRICT_BOOL_SCALAR_REQUIRED[{name}]: got {type(obj).__qualname__}"
        )
    raise Wave3HContractError(f"UNSUPPORTED_INPUT_TYPE[{name}]: {type(obj).__qualname__}")


def _as_strict_fp64(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _preflight_inspect_closed(raw, name, mode="float")
    arr = np.asarray(raw, dtype=np.float64)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3HContractError(f"{name} expected ndim={expected_ndim}, got shape={arr.shape}")
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3HContractError(f"{name} expected shape={expected_shape}, got shape={arr.shape}")
    return arr


def _as_strict_int64(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _preflight_inspect_closed(raw, name, mode="int")
    arr = np.asarray(raw, dtype=np.int64)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3HContractError(f"{name} expected ndim={expected_ndim}, got shape={arr.shape}")
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3HContractError(f"{name} expected shape={expected_shape}, got shape={arr.shape}")
    return arr


def _as_strict_bool(
    raw: Any,
    name: str,
    *,
    expected_ndim: int | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    _preflight_inspect_closed(raw, name, mode="bool")
    arr = np.asarray(raw, dtype=np.bool_)
    if expected_ndim is not None and arr.ndim != expected_ndim:
        raise Wave3HContractError(f"{name} expected ndim={expected_ndim}, got shape={arr.shape}")
    if expected_shape is not None and tuple(arr.shape) != tuple(expected_shape):
        raise Wave3HContractError(f"{name} expected shape={expected_shape}, got shape={arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# Strict Source Provenance, Mode-A Epoch & UTC/PIT Clock Seals
# ---------------------------------------------------------------------------


def _canonicalize_ascii_source(raw: Any, label: str) -> str:
    if type(raw) is not str:
        raise Wave3HContractError(f"{label} must be str, got {type(raw).__name__}")
    if "\x00" in raw:
        raise Wave3HSealError(f"RAW_NUL_FORBIDDEN[{label}]")
    cur = raw.strip()
    if not cur:
        raise Wave3HContractError(f"{label} must be non-empty")
    for _ in range(16):
        cur = unicodedata.normalize("NFKC", cur)
        try:
            nxt = unquote(cur, errors="strict")
        except UnicodeDecodeError as exc:
            raise Wave3HSealError(f"INVALID_PERCENT_ENCODING[{label}]") from exc
        if nxt == cur:
            break
        cur = nxt
    else:
        if unquote(unicodedata.normalize("NFKC", cur), errors="strict") != cur:
            raise Wave3HSealError(f"EXCESSIVE_PERCENT_ENCODING[{label}]")
    cur = unicodedata.normalize("NFKC", cur).strip()
    for ch in cur:
        if unicodedata.category(ch) in ("Cc", "Cf", "Mn", "Mc", "Me"):
            raise Wave3HSealError(f"FORBIDDEN_UNICODE_CONTROL[{label}]: U+{ord(ch):04X}")
    if not _STRICT_ASCII_SOURCE_RE.fullmatch(cur):
        raise Wave3HSealError(f"NON_ASCII_OR_UNSAFE_SOURCE[{label}]: {cur!r}")
    if ".." in cur:
        raise Wave3HSealError(f"PATH_TRAVERSAL_BANNED[{label}]: {cur!r}")
    return cur


def validate_wave3h_source_names(source_names: Sequence[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Fail-closed source validator banning Mode B, EVAL, OMNI, FINRA, and Tier-C traps."""
    if type(source_names) not in (list, tuple) or len(source_names) == 0:
        raise Wave3HContractError("source_names must be non-empty list or tuple of str")
    cleaned: list[str] = []
    for idx, raw in enumerate(source_names):
        canon = _canonicalize_ascii_source(raw, f"source_names[{idx}]")
        low = canon.lower()
        collapsed = _TOKEN_SPLIT_RE.sub("_", low).strip("_")
        nosep = _TOKEN_SPLIT_RE.sub("", low)
        ad_seq = [t for t in _ALPHA_DIGIT_SPLIT_RE.split(low) if t]
        tokens = (set(collapsed.split("_")) if collapsed else set()) | set(ad_seq)
        pairs = set(itertools.pairwise(ad_seq))
        if "eval_" in low or "omni_" in low:
            raise Wave3HSealError(f"BANNED_EVAL_OR_OMNI_SOURCE: {canon!r}")
        for pat, code in _BANNED_SOURCE_SUBSTRINGS:
            if pat in collapsed or pat.replace("_", "") in nosep:
                raise Wave3HSealError(f"{code}: {canon!r}")
        for tok in _BANNED_EXACT_TOKENS:
            if tok in tokens:
                raise Wave3HSealError(f"BANNED_EXACT_SOURCE_TOKEN[{tok.upper()}]: {canon!r}")
        for pair in _BANNED_TOKEN_PAIRS:
            if pair in pairs:
                raise Wave3HSealError(
                    f"BANNED_SOURCE_TOKEN_PAIR[{pair[0].upper()}_{pair[1].upper()}]: {canon!r}"
                )
        cleaned.append(canon)
    return tuple(cleaned)


def _validate_protocol_mode_3h(protocol_mode: Any) -> str:
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_3H:
        raise Wave3HSealError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_3H}"
        )
    return protocol_mode


def _validate_single_mode_a_day(
    day_val: int,
    label: str,
    max_cap: int = DEV_END_EPOCH_DAY,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> int:
    pm = _validate_protocol_mode_3h(protocol_mode)
    d = _require_strict_int(day_val, label)
    if d < MIN_MODE_A_EPOCH_DAY:
        raise Wave3HSealError(f"MIN_EPOCH_FLOOR_BREACH[{label}]: {d} < {MIN_MODE_A_EPOCH_DAY}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and RESERVE_START_EPOCH_DAY <= d <= RESERVE_END_EPOCH_DAY:
        raise Wave3HSealError(
            f"RESERVE_2006_2009_SEAL_BREACH[{label}]: {d} in [{RESERVE_START_EPOCH_DAY}.."
            f"{RESERVE_END_EPOCH_DAY}]"
        )
    if d >= MODE_B_EPOCH_DAY:
        raise Wave3HSealError(f"MODE_B_SEAL_BREACH[{label}]: {d} >= {MODE_B_EPOCH_DAY}")
    if d > max_cap:
        raise Wave3HSealError(f"MODE_A_CAP_BREACH[{label}]: {d} > {max_cap}")
    return d


def validate_mode_a_epochs_3h(
    session_epochs: Any,
    *,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    forbid_reserve: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Validate Mode-A epoch days (`mode_a_reserve_sealed` default or `continuous_expanding`)."""
    forbid_res = _require_strict_bool(forbid_reserve, "forbid_reserve")
    if not forbid_res:
        raise Wave3HSealError("RESERVE_SEAL_CANNOT_BE_DISABLED: forbid_reserve must be True")
    pm = _validate_protocol_mode_3h(protocol_mode)
    max_d = _validate_single_mode_a_day(
        max_allowed_day, "max_allowed_day", DEV_END_EPOCH_DAY, protocol_mode=pm
    )
    ep = _as_strict_int64(session_epochs, "session_epochs", expected_ndim=1)
    if ep.size < 2:
        raise Wave3HContractError(f"session_epochs requires >= 2 sessions, got {ep.size}")
    if bool(np.any(np.diff(ep) <= 0)):
        raise Wave3HContractError("session_epochs must be strictly increasing")
    if int(ep[0]) < MIN_MODE_A_EPOCH_DAY:
        raise Wave3HSealError(
            f"MIN_EPOCH_FLOOR_BREACH: min day {int(ep[0])} < {MIN_MODE_A_EPOCH_DAY}"
        )
    if int(ep[-1]) >= MODE_B_EPOCH_DAY:
        raise Wave3HSealError(f"MODE_B_EPOCH_BREACH: max day {int(ep[-1])} >= {MODE_B_EPOCH_DAY}")
    if int(ep[-1]) > max_d:
        raise Wave3HSealError(f"MODE_A_CAP_BREACH: max day {int(ep[-1])} > {max_d}")
    if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
        np.any((ep >= RESERVE_START_EPOCH_DAY) & (ep <= RESERVE_END_EPOCH_DAY))
    ):
        raise Wave3HSealError("RESERVE_2006_2009_SEAL_BREACH: forbidden Reserve epoch")
    return ep


def verify_utc_aligned_timestamps(
    source_avail_ts_ns: Any,
    target_cutoff_ts_ns: Any,
    *,
    valid_mask: Any = None,
    label: str = "utc_align",
) -> None:
    """Fail-closed `+1 ns` UTC causality check: `source_avail_ts_ns <= target_cutoff_ts_ns`."""
    av = _as_strict_int64(source_avail_ts_ns, f"{label}.source_avail_ts_ns", expected_ndim=1)
    cut = _as_strict_int64(
        target_cutoff_ts_ns, f"{label}.target_cutoff_ts_ns", expected_shape=av.shape
    )
    if valid_mask is not None:
        vm = _as_strict_bool(valid_mask, f"{label}.valid_mask", expected_shape=av.shape)
    else:
        vm = np.ones(av.shape, dtype=np.bool_)
    breach = vm & (av > cut)
    if bool(np.any(breach)):
        idx = int(np.flatnonzero(breach)[0])
        raise Wave3HSealError(
            f"UTC_PIT_LOOKAHEAD_BREACH[{label}]: idx={idx} source_avail_ts_ns={int(av[idx])} "
            f"> target_cutoff_ts_ns={int(cut[idx])} (delta=+{int(av[idx] - cut[idx])} ns)"
        )


def _validate_fm8_ids(fm8_partition_ids: Any, n_a: int) -> np.ndarray:
    pids = _as_strict_int64(fm8_partition_ids, "fm8_partition_ids", expected_shape=(n_a,))
    legal = set(FM8_LEGAL_CODES)
    bad = [int(x) for x in np.unique(pids[pids >= 0]).tolist() if int(x) not in legal]
    if bad:
        raise Wave3HContractError(f"INVALID_FM8_CODES: {bad} not in {FM8_LEGAL_CODES}")
    return pids


# ---------------------------------------------------------------------------
# Scale-Exact Numerical Primitives (`INV-85-R2` 0-ULP for `2^k` + Gap Reset)
# ---------------------------------------------------------------------------


def _exact_log_ratio_fp64(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Exact `log(num / den)` via `frexp` (`0-ULP` invariant under `2^k` price scaling)."""
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    n_s = np.where(ok, num, 1.0)
    d_s = np.where(ok, den, 1.0)
    mn, en = np.frexp(n_s)
    md, ed = np.frexp(d_s)
    res = (en - ed).astype(np.float64) * math.log(2.0) + np.log1p((mn - md) / md)
    return np.where(ok, res, np.nan)


def _exact_simple_return_fp64(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Exact `(num / den) - 1` via `frexp`/`ldexp` (`0-ULP` invariant under `2^k` scaling)."""
    ok = np.isfinite(num) & np.isfinite(den) & (num > 0.0) & (den > 0.0)
    n_s = np.where(ok, num, 1.0)
    d_s = np.where(ok, den, 1.0)
    mn, en = np.frexp(n_s)
    md, ed = np.frexp(d_s)
    ratio = np.ldexp(mn / md, en - ed)
    return np.where(ok, ratio - 1.0, np.nan)


def _is_gap_or_reserve_bridge(
    prev_ep: int,
    cur_ep: int,
    gap_reset_days: int,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> bool:
    """True if `(prev_ep -> cur_ep)` exceeds `gap_reset_days` OR spans sealed Reserve."""
    return (cur_ep - prev_ep > gap_reset_days) or (
        protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
        and prev_ep < RESERVE_START_EPOCH_DAY
        and cur_ep > RESERVE_END_EPOCH_DAY
    )


def _gap_or_reserve_bridge_mask(
    ep: np.ndarray,
    gap_reset_days: int,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Vectorized adjacent-session gap OR sealed-Reserve-spanning mask (`[T-1]` bool)."""
    gap = np.diff(ep) > gap_reset_days
    if protocol_mode == PROTOCOL_MODE_RESERVE_SEALED:
        return gap | ((ep[:-1] < RESERVE_START_EPOCH_DAY) & (ep[1:] > RESERVE_END_EPOCH_DAY))
    return gap


def _ewm_causal_gap_safe(
    arr: np.ndarray,
    session_epochs: np.ndarray,
    *,
    alpha: float,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Strictly causal subnormal-safe EWM resetting across `> gap_reset_days` or sealed Reserve."""
    n_t, n_a = arr.shape
    decay = 1.0 - float(alpha)
    out = np.full((n_t, n_a), np.nan, dtype=np.float64)
    num = np.zeros(n_a, dtype=np.float64)
    den = np.zeros(n_a, dtype=np.float64)
    for t in range(n_t):
        if t > 0 and _is_gap_or_reserve_bridge(
            int(session_epochs[t - 1]),
            int(session_epochs[t]),
            gap_reset_days,
            protocol_mode=protocol_mode,
        ):
            num.fill(0.0)
            den.fill(0.0)
        row = arr[t]
        ok = np.isfinite(row)
        do_decay = ok | (den > _EWM_DEN_FLOOR)
        num = np.where(do_decay, num * decay, num)
        den = np.where(do_decay, den * decay, den)
        num = np.where(ok, num + float(alpha) * np.where(ok, row, 0.0), num)
        den = np.where(ok, den + float(alpha), den)
        valid = den > 0.0
        out[t] = np.where(valid, num / np.where(valid, den, 1.0), np.nan)
    return out


def _rolling_sum_gap_safe_2d(
    arr: np.ndarray,
    session_epochs: np.ndarray,
    *,
    window: int,
    min_obs: int,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Strictly causal trailing sum resetting across `> gap_reset_days` or sealed Reserve."""
    n_t, n_a = arr.shape
    out = np.full((n_t, n_a), np.nan, dtype=np.float64)
    seg_start = 0
    for t in range(n_t):
        if t > 0 and _is_gap_or_reserve_bridge(
            int(session_epochs[t - 1]),
            int(session_epochs[t]),
            gap_reset_days,
            protocol_mode=protocol_mode,
        ):
            seg_start = t
        lo = max(seg_start, t - window + 1)
        win = arr[lo : t + 1]
        ok = np.isfinite(win)
        cnt = ok.sum(axis=0)
        s = np.where(ok, win, 0.0).sum(axis=0)
        out[t] = np.where(cnt >= min_obs, s, np.nan)
    return out


def _rolling_mean_gap_safe_1d(
    vec: np.ndarray,
    session_epochs: np.ndarray,
    *,
    window: int,
    min_obs: int,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Strictly causal 1D trailing mean resetting across `> gap_reset_days` or sealed Reserve."""
    n_t = vec.size
    out = np.full(n_t, np.nan, dtype=np.float64)
    seg_start = 0
    for t in range(n_t):
        if t > 0 and _is_gap_or_reserve_bridge(
            int(session_epochs[t - 1]),
            int(session_epochs[t]),
            gap_reset_days,
            protocol_mode=protocol_mode,
        ):
            seg_start = t
        lo = max(seg_start, t - window + 1)
        win = vec[lo : t + 1]
        ok = np.isfinite(win)
        cnt = int(ok.sum())
        if cnt >= min_obs:
            out[t] = float(np.mean(win[ok]))
    return out


# ===========================================================================
# PILLAR 1: Decoupled 2-Head Causal Overnight + Intraday Module (`#1468`)
# ===========================================================================


def decompose_o2o_and_c2c_legs_fp64(
    *,
    session_epochs: Any,
    open_adj: Any,
    close_adj: Any,
    active_mask: Any,
    return_space: str = "log",
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, np.ndarray]:
    """Exact algebraic Overnight (`ON0`/`ON1`) + Intraday (`ID1`) leg decomposition (`#1468`).

    Aligned strictly to decision day `t` (enter `O_{t+1}` for `H_O2O`, or `C_t` for `H_C2C`):
    - `r_id1[t]`: Intraday leg `O_{t+1} -> C_{t+1}`
    - `r_on1[t]`: Subsequent Overnight leg `C_{t+1} -> O_{t+2}`
    - `r_o2o[t]`: Executable `H_O2O` leg `O_{t+1} -> O_{t+2}`
      (in `log`: `r_id1 + r_on1 == r_o2o`; in `simple`: `(1+r_id1)*(1+r_on1)-1 == r_o2o`!)
    - `r_on0[t]`: MOC-executable Overnight leg `C_t -> O_{t+1}`
    - `r_c2c[t]`: `C_t -> C_{t+1}` (`r_on0 + r_id1 == r_c2c` in log space)
    Zeroes cross-gap (`> gap_reset_days`, e.g., Reserve `2006-2009`) targets to `NaN`!
    """
    pm = _validate_protocol_mode_3h(protocol_mode)
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=max_allowed_day, protocol_mode=pm
    )
    gr = _require_strict_int(gap_reset_days, "gap_reset_days")
    if gr < 1:
        raise Wave3HContractError(f"gap_reset_days must be >= 1, got {gr}")
    if return_space not in ("log", "simple"):
        raise Wave3HContractError(f"return_space must be 'log' or 'simple', got {return_space!r}")

    op = _as_strict_fp64(open_adj, "open_adj", expected_ndim=2)
    n_t, n_a = op.shape
    if n_t != ep.size:
        raise Wave3HContractError(f"open_adj T={n_t} != session_epochs T={ep.size}")
    cl = _as_strict_fp64(close_adj, "close_adj", expected_shape=(n_t, n_a))
    act = _as_strict_bool(active_mask, "active_mask", expected_shape=(n_t, n_a))
    ok = act & np.isfinite(op) & np.isfinite(cl) & (op > 0.0) & (cl > 0.0)

    fn = _exact_log_ratio_fp64 if return_space == "log" else _exact_simple_return_fp64
    r_on0 = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_id1 = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_on1 = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_o2o = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_c2c = np.full((n_t, n_a), np.nan, dtype=np.float64)

    gap_next = _gap_or_reserve_bridge_mask(ep, gr, protocol_mode=pm)
    if n_t >= 2:
        ok01 = ok[:-1] & ok[1:] & (~gap_next[:, None])
        r_on0[:-1] = np.where(ok01, fn(op[1:], cl[:-1]), np.nan)
        r_id1[:-1] = np.where(ok01, fn(cl[1:], op[1:]), np.nan)
        r_c2c[:-1] = np.where(ok01, fn(cl[1:], cl[:-1]), np.nan)
    if n_t >= 3:
        ok12 = ok[:-2] & ok[1:-1] & ok[2:] & (~gap_next[:-1, None]) & (~gap_next[1:, None])
        r_on1[:-2] = np.where(ok12, fn(op[2:], cl[1:-1]), np.nan)
        r_o2o[:-2] = np.where(ok12, fn(op[2:], op[1:-1]), np.nan)
    return {
        "r_on0": r_on0,
        "r_id1": r_id1,
        "r_on1": r_on1,
        "r_o2o": r_o2o,
        "r_c2c": r_c2c,
    }


@dataclass(frozen=True)
class DecoupledOvernightIntradayConfig3H:
    """Configuration for Decoupled 2-Head Causal Overnight + Intraday Engine/Head."""

    enabled: bool = True
    family: str = "F1"
    lam_id: float = 15000.0
    lam_on: float = 3000.0
    recombine_mode: str = "additive"  # "additive" (log/linear) | "compound" ((1+id)*(1+on)-1)
    prior_n_sessions: float = 126.0
    weight_min: float = 0.0
    weight_max: float = 2.0
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    max_allowed_day: int = DEV_END_EPOCH_DAY
    enforce_train_cutoff: bool = True
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        _require_strict_bool(self.enforce_train_cutoff, "config.enforce_train_cutoff")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        li = _require_strict_float(self.lam_id, "config.lam_id")
        lo = _require_strict_float(self.lam_on, "config.lam_on")
        pn = _require_strict_float(self.prior_n_sessions, "config.prior_n_sessions")
        wmin = _require_strict_float(self.weight_min, "config.weight_min")
        wmax = _require_strict_float(self.weight_max, "config.weight_max")
        if li <= 0.0 or lo <= 0.0:
            raise Wave3HContractError(f"lam_id and lam_on must be > 0, got {li}, {lo}")
        if self.recombine_mode not in ("additive", "compound"):
            raise Wave3HContractError(
                f"recombine_mode must be 'additive' or 'compound', got {self.recombine_mode!r}"
            )
        if pn < 0.0 or wmin < 0.0 or wmax <= wmin:
            raise Wave3HContractError("Invalid weight bounds or prior_n_sessions")
        tr_d = _validate_single_mode_a_day(
            self.train_cutoff_day,
            "config.train_cutoff_day",
            TRAIN_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        mx_d = _validate_single_mode_a_day(
            self.max_allowed_day,
            "config.max_allowed_day",
            DEV_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        if tr_d > mx_d:
            raise Wave3HContractError(f"train_cutoff_day {tr_d} > max_allowed_day {mx_d}")


@dataclass(frozen=True)
class DecoupledOvernightIntradayFitResult3H:
    """Fit receipt for `DecoupledOvernightIntradayEngine3H`."""

    enabled: bool
    n_features: int
    n_train_id: int
    n_train_on: int
    sign_flip_fraction: float
    cosine_similarity_id_on: float
    weight_id: float
    weight_on: float
    train_cutoff_day: int


class DecoupledOvernightIntradayEngine3H:
    """Pure-FP64 Decoupled 2-Head Causal Overnight + Intraday Predictor (`#1468`).

    Fits independent regularized heads (`lam_id` vs `lam_on`) on `ID1` (`O_{t+1}->C_{t+1}`) and
    `ON1` (`C_{t+1}->O_{t+2}`) strictly on matured `<= train_cutoff_day` observations, plus
    EB-shrunk non-negative recombination weights `(w_id, w_on)` strictly on matured
    `mat_day < cur_day` calibration days. When `enabled=False`, `predict(...)` returns bit-exact
    `0-ULP` fallback!
    """

    def __init__(self, config: DecoupledOvernightIntradayConfig3H | None = None) -> None:
        self.config = DecoupledOvernightIntradayConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._mu_x: np.ndarray | None = None
        self._sd_x: np.ndarray | None = None
        self._b_id: float = 0.0
        self._b_on: float = 0.0
        self._w_id_vec: np.ndarray | None = None
        self._w_on_vec: np.ndarray | None = None
        self._comb_w_id: float = 1.0
        self._comb_w_on: float = 1.0
        self._fit_receipt: DecoupledOvernightIntradayFitResult3H | None = None

    def fit(
        self,
        x_train: Any,
        y_id_train: Any,
        y_on_train: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        cur_day: int,
        sample_weights: Any = None,
    ) -> DecoupledOvernightIntradayFitResult3H:
        """Fit decoupled ID1 & ON1 heads strictly on matured Mode-A observations."""
        pm = self.config.protocol_mode
        cd = _validate_single_mode_a_day(
            cur_day, "cur_day", self.config.max_allowed_day, protocol_mode=pm
        )
        od = _as_strict_int64(origin_days, "origin_days", expected_ndim=1)
        md = _as_strict_int64(mat_days, "mat_days", expected_shape=od.shape)
        x = _as_strict_fp64(x_train, "x_train", expected_ndim=2)
        n_obs, n_f = x.shape
        if od.size != n_obs:
            raise Wave3HContractError(f"origin_days len={od.size} != x_train rows={n_obs}")
        y_id = _as_strict_fp64(y_id_train, "y_id_train", expected_shape=(n_obs,))
        y_on = _as_strict_fp64(y_on_train, "y_on_train", expected_shape=(n_obs,))
        sw = (
            _as_strict_fp64(sample_weights, "sample_weights", expected_shape=(n_obs,))
            if sample_weights is not None
            else np.ones(n_obs, dtype=np.float64)
        )
        if bool(np.any((~np.isfinite(sw)) | (sw < 0.0))):
            raise Wave3HContractError("sample_weights must be finite and >= 0")

        if bool(np.any(od < MIN_MODE_A_EPOCH_DAY)) or bool(np.any(md < MIN_MODE_A_EPOCH_DAY)):
            raise Wave3HSealError("MIN_EPOCH_FLOOR_BREACH in DecoupledOvernightIntradayEngine3H")
        if bool(np.any(md > self.config.max_allowed_day)) or bool(np.any(od >= MODE_B_EPOCH_DAY)):
            raise Wave3HSealError("MODE_A_CAP_BREACH in DecoupledOvernightIntradayEngine3H")
        if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
            np.any((od >= RESERVE_START_EPOCH_DAY) & (od <= RESERVE_END_EPOCH_DAY))
            | np.any((md >= RESERVE_START_EPOCH_DAY) & (md <= RESERVE_END_EPOCH_DAY))
            | np.any((od < RESERVE_START_EPOCH_DAY) & (md > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError(
                "RESERVE_OR_SPANNING_BREACH in DecoupledOvernightIntradayEngine3H"
            )
        if bool(np.any(md < od)):
            raise Wave3HSealError("NEGATIVE_MATURITY_BREACH: mat_day < origin_day")
        if bool(np.any(md >= cd)):
            raise Wave3HSealError(
                f"CAUSALITY_BREACH: mat_day >= cur_day ({cd}); strict mat_day < cur_day required"
            )
        if self.config.enforce_train_cutoff and bool(np.any(md > self.config.train_cutoff_day)):
            raise Wave3HSealError(
                f"TRAIN_CUTOFF_BREACH: mat_day > train_cutoff_day ({self.config.train_cutoff_day})"
            )

        if not self.config.enabled:
            self._fitted = False
            rec = DecoupledOvernightIntradayFitResult3H(
                enabled=False,
                n_features=n_f,
                n_train_id=0,
                n_train_on=0,
                sign_flip_fraction=0.0,
                cosine_similarity_id_on=1.0,
                weight_id=1.0,
                weight_on=1.0,
                train_cutoff_day=int(self.config.train_cutoff_day),
            )
            self._fit_receipt = rec
            return rec

        fin_x = np.all(np.isfinite(x), axis=1) & (sw > 0.0)
        m_id = fin_x & np.isfinite(y_id)
        m_on = fin_x & np.isfinite(y_on)
        m_any = m_id | m_on
        if int(m_id.sum()) < 10 or int(m_on.sum()) < 10:
            raise Wave3HContractError("Need >= 10 valid ID and ON samples to fit decoupled heads")

        x_ref = x[m_any]
        mu_x = np.mean(x_ref, axis=0)
        sd_x = np.std(x_ref, axis=0)
        sd_x = np.where(sd_x > 1e-12, sd_x, 1.0)
        z_all = np.clip((x - mu_x[None, :]) / sd_x[None, :], -5.0, 5.0)

        # Independent precision-weighted Ridge WITH unregularized intercepts (b_id, b_on)
        # via weighted centering -> preserves Lou-Polk-Skouras overnight/intraday drift wedge!
        def _fit_leg(
            z_leg: np.ndarray, y_leg: np.ndarray, sw_leg: np.ndarray, lam: float
        ) -> tuple[float, np.ndarray]:
            sw_sum = float(np.sum(sw_leg))
            if sw_sum <= 1e-18:
                raise Wave3HContractError("Sum of sample_weights on valid leg samples must be > 0")
            sw_norm = sw_leg / sw_sum
            mu_z = sw_norm @ z_leg
            mu_y = float(sw_norm @ y_leg)
            zc = z_leg - mu_z[None, :]
            yc = y_leg - mu_y
            w_vec = np.linalg.solve(
                (zc * sw_leg[:, None]).T @ zc + float(lam) * np.eye(n_f),
                (zc * sw_leg[:, None]).T @ yc,
            )
            b_leg = mu_y - float(np.dot(mu_z, w_vec))
            return b_leg, w_vec

        b_id, w_id_vec = _fit_leg(z_all[m_id], y_id[m_id], sw[m_id], float(self.config.lam_id))
        b_on, w_on_vec = _fit_leg(z_all[m_on], y_on[m_on], sw[m_on], float(self.config.lam_on))

        # Measure exact ON/ID tug-of-war sign-flip fraction (noise-floor guarded against 1-ULP 0)
        prod = w_id_vec * w_on_vec
        sign_flip = float(np.mean(prod < -1e-24))
        denom = float(np.linalg.norm(w_id_vec) * np.linalg.norm(w_on_vec))
        cos_sim = float(np.dot(w_id_vec, w_on_vec) / denom) if denom > 1e-15 else 0.0

        self._mu_x = mu_x
        self._sd_x = sd_x
        self._b_id = b_id
        self._b_on = b_on
        self._w_id_vec = w_id_vec
        self._w_on_vec = w_on_vec
        self._comb_w_id = 1.0
        self._comb_w_on = 1.0
        self._fitted = True
        rec = DecoupledOvernightIntradayFitResult3H(
            enabled=True,
            n_features=n_f,
            n_train_id=int(m_id.sum()),
            n_train_on=int(m_on.sum()),
            sign_flip_fraction=sign_flip,
            cosine_similarity_id_on=cos_sim,
            weight_id=1.0,
            weight_on=1.0,
            train_cutoff_day=int(self.config.train_cutoff_day),
        )
        self._fit_receipt = rec
        return rec

    def calibrate_recombination_weights(
        self,
        x_cal: Any,
        y_o2o_cal: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        cur_day: int,
    ) -> tuple[float, float]:
        """EB-shrunk non-negative recombination `(w_id, w_on)` strictly `mat_day < cur_day`."""
        pm = self.config.protocol_mode
        cd = _validate_single_mode_a_day(
            cur_day, "cur_day", self.config.max_allowed_day, protocol_mode=pm
        )
        od = _as_strict_int64(origin_days, "origin_days", expected_ndim=1)
        md = _as_strict_int64(mat_days, "mat_days", expected_shape=od.shape)
        x = _as_strict_fp64(x_cal, "x_cal", expected_ndim=2)
        if od.size != x.shape[0]:
            raise Wave3HContractError(f"origin_days len={od.size} != x_cal rows={x.shape[0]}")
        y = _as_strict_fp64(y_o2o_cal, "y_o2o_cal", expected_shape=(x.shape[0],))
        if bool(np.any(od < MIN_MODE_A_EPOCH_DAY)) or bool(np.any(md < MIN_MODE_A_EPOCH_DAY)):
            raise Wave3HSealError("MIN_EPOCH_FLOOR_BREACH in calibrate_recombination_weights")
        if bool(np.any(md > self.config.max_allowed_day)) or bool(np.any(od >= MODE_B_EPOCH_DAY)):
            raise Wave3HSealError("MODE_A_CAP_BREACH in calibrate_recombination_weights")
        if bool(np.any(md >= cd)) or bool(np.any(md < od)):
            raise Wave3HSealError("CAUSALITY_BREACH in calibrate_recombination_weights")
        if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
            np.any((od >= RESERVE_START_EPOCH_DAY) & (od <= RESERVE_END_EPOCH_DAY))
            | np.any((md >= RESERVE_START_EPOCH_DAY) & (md <= RESERVE_END_EPOCH_DAY))
            | np.any((od < RESERVE_START_EPOCH_DAY) & (md > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError("RESERVE_SEAL_BREACH in calibrate_recombination_weights")
        if not self.config.enabled:
            return 1.0, 1.0
        if not self._fitted:
            raise Wave3HContractError("Must call fit() before calibrate_recombination_weights()")

        p_id, p_on, _ = self.predict(x)
        ok = np.isfinite(y) & np.isfinite(p_id) & np.isfinite(p_on)
        if int(ok.sum()) < 10:
            return self._comb_w_id, self._comb_w_on
        m_mat = np.column_stack([p_id[ok], p_on[ok]])
        n_eff = float(np.unique(od[ok]).size)
        # Session-scaled prior precision toward (1.0, 1.0) matching M1/M4 EB unit law!
        diag_scale = float(np.mean(np.sum(m_mat * m_mat, axis=0))) / max(n_eff, 1.0)
        lam_eb = float(self.config.prior_n_sessions) * max(diag_scale, 1e-12)
        a_mat = m_mat.T @ m_mat + lam_eb * np.eye(2)
        b_vec = m_mat.T @ y[ok] + lam_eb * np.ones(2)
        w = np.linalg.solve(a_mat, b_vec)
        self._comb_w_id = float(np.clip(w[0], self.config.weight_min, self.config.weight_max))
        self._comb_w_on = float(np.clip(w[1], self.config.weight_min, self.config.weight_max))
        return self._comb_w_id, self._comb_w_on

    def predict(
        self,
        x_eval: Any,
        *,
        fallback_mu: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(mu_id1, mu_on1, mu_o2o)`; `0-ULP` fallback passthrough when `enabled=False`."""
        x = _as_strict_fp64(x_eval, "x_eval", expected_ndim=2)
        n_obs = x.shape[0]
        if not self.config.enabled:
            if fallback_mu is not None:
                _preflight_inspect_closed(fallback_mu, "fallback_mu", mode="float")
                fb = fallback_mu if type(fallback_mu) is np.ndarray else np.asarray(fallback_mu)
                if fb.shape != (n_obs,):
                    raise Wave3HContractError(f"fallback_mu shape {fb.shape} != {(n_obs,)}")
                z_out = np.zeros(n_obs, dtype=fb.dtype)
                return z_out, z_out.copy(), fb.copy()
            z64 = np.zeros(n_obs, dtype=np.float64)
            return z64, z64.copy(), z64.copy()
        if not self._fitted or self._mu_x is None or self._sd_x is None:
            raise Wave3HContractError("DecoupledOvernightIntradayEngine3H is not fitted")
        if self._w_id_vec is None or self._w_on_vec is None:
            raise Wave3HContractError("DecoupledOvernightIntradayEngine3H weights missing")
        if x.shape[1] != self._mu_x.size:
            raise Wave3HContractError(
                f"x_eval feature dim {x.shape[1]} != trained dim {self._mu_x.size}"
            )
        z = np.clip(
            np.where(np.isfinite(x), (x - self._mu_x[None, :]) / self._sd_x[None, :], 0.0),
            -5.0,
            5.0,
        )
        mu_id = self._b_id + z @ self._w_id_vec
        mu_on = self._b_on + z @ self._w_on_vec
        if self.config.recombine_mode == "compound":
            mu_comb = (1.0 + self._comb_w_id * mu_id) * (1.0 + self._comb_w_on * mu_on) - 1.0
        else:
            mu_comb = self._comb_w_id * mu_id + self._comb_w_on * mu_on
        return mu_id, mu_on, mu_comb


def build_decoupled_overnight_intraday_head_torch(
    *,
    d_in: int,
    hidden_dim: int = 32,
    family: str = "F1",
    recombine_mode: str = "additive",
    enabled: bool = True,
) -> Any:
    """Lazy PyTorch `nn.Module` factory (`0` top-level `torch`, `0` syncs, `0-ULP` OFF).

    When `enabled=False`: allocates ZERO parameters & ZERO buffers and returns `fallback_mu`
    bit-exact (`-0.0` preserved, `0` RNG calls!).
    When `enabled=True`: independent `id_branch` & `on_branch` (zero-init output projections ->
    step-0 `0-ULP` residual identity + strictly nonzero step-1 gradients on both legs!).
    """
    _require_strict_bool(enabled, "enabled")
    fam = _require_canonical_family(family, "family")
    din = _require_strict_int(d_in, "d_in")
    hdim = _require_strict_int(hidden_dim, "hidden_dim")
    if din < 1 or hdim < 4:
        raise Wave3HContractError(f"Invalid dims: d_in={din}, hidden_dim={hdim}")
    if recombine_mode not in ("additive", "compound"):
        raise Wave3HContractError(f"Invalid recombine_mode={recombine_mode!r}")

    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")

    def _validate_torch_fp(t: Any, name: str) -> None:
        if not isinstance(t, torch.Tensor):
            raise Wave3HContractError(f"{name} must be torch.Tensor, got {type(t).__qualname__}")
        if t.dtype not in (torch.float32, torch.float64):
            raise Wave3HContractError(f"STRICT_FP32_FP64_REQUIRED[{name}]: got {t.dtype}")

    class DecoupledOvernightIntradayHead3H(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enabled = bool(enabled)
            self.family = fam
            self.recombine_mode = recombine_mode
            self.d_in = din
            if self.enabled:
                self.id_norm = nn.LayerNorm(din)
                self.id_fc1 = nn.Linear(din, hdim)
                self.id_out = nn.Linear(hdim, 1)
                self.on_norm = nn.LayerNorm(din)
                self.on_fc1 = nn.Linear(din, hdim)
                self.on_out = nn.Linear(hdim, 1)
                # Zero-init residual projections -> step-0 exact identity + live step-1 grads!
                nn.init.zeros_(self.id_out.weight)
                nn.init.zeros_(self.id_out.bias)
                nn.init.zeros_(self.on_out.weight)
                nn.init.zeros_(self.on_out.bias)
                self.log_w_id = nn.Parameter(torch.zeros(()))
                self.log_w_on = nn.Parameter(torch.zeros(()))

        def forward(
            self,
            h: Any,
            *,
            fallback_mu: Any = None,
            fm8_partition_ids: Any = None,
        ) -> dict[str, Any]:
            _validate_torch_fp(h, "h")
            if h.ndim != 2 or int(h.shape[1]) != self.d_in:
                raise Wave3HContractError(
                    f"h expected shape (N, {self.d_in}), got {tuple(h.shape)}"
                )
            if fallback_mu is not None:
                _validate_torch_fp(fallback_mu, "fallback_mu")
                if fallback_mu.shape != (h.shape[0],):
                    raise Wave3HContractError(
                        f"fallback_mu shape {tuple(fallback_mu.shape)} != ({h.shape[0]},)"
                    )
            if fm8_partition_ids is not None and (
                not isinstance(fm8_partition_ids, torch.Tensor)
                or fm8_partition_ids.dtype
                not in (
                    torch.int8,
                    torch.int16,
                    torch.int32,
                    torch.int64,
                )
                or tuple(fm8_partition_ids.shape) != (int(h.shape[0]),)
            ):
                raise Wave3HContractError(
                    "fm8_partition_ids must be 1D strict integer tensor matching batch size"
                )
            if not self.enabled:
                out_mu = fallback_mu if fallback_mu is not None else torch.zeros_like(h[:, 0])
                zeros = torch.zeros_like(out_mu)
                return {"mu_id1": zeros, "mu_on1": zeros, "mu_o2o": out_mu}

            with torch.amp.autocast(device_type=h.device.type, enabled=False):
                fn = torch.nn.functional
                dt = h.dtype
                row_ok = torch.all(torch.isfinite(h), dim=1)
                if fm8_partition_ids is not None:
                    legal_m = torch.zeros_like(fm8_partition_ids, dtype=torch.bool)
                    for code in FM8_LEGAL_CODES:
                        legal_m = legal_m | (fm8_partition_ids == code)
                    row_ok = row_ok & legal_m
                # Sanitize masked / non-finite rows BEFORE any layer -> ZERO NaN grads!
                h_safe = torch.where(row_ok.unsqueeze(-1), h, torch.zeros_like(h))
                h_id_n = fn.layer_norm(
                    h_safe,
                    self.id_norm.normalized_shape,
                    self.id_norm.weight.to(dt),
                    self.id_norm.bias.to(dt),
                    self.id_norm.eps,
                )
                h_id = fn.silu(
                    fn.linear(h_id_n, self.id_fc1.weight.to(dt), self.id_fc1.bias.to(dt))
                )
                mu_id = fn.linear(h_id, self.id_out.weight.to(dt), self.id_out.bias.to(dt)).squeeze(
                    -1
                )
                h_on_n = fn.layer_norm(
                    h_safe,
                    self.on_norm.normalized_shape,
                    self.on_norm.weight.to(dt),
                    self.on_norm.bias.to(dt),
                    self.on_norm.eps,
                )
                h_on = fn.silu(
                    fn.linear(h_on_n, self.on_fc1.weight.to(dt), self.on_fc1.bias.to(dt))
                )
                mu_on = fn.linear(h_on, self.on_out.weight.to(dt), self.on_out.bias.to(dt)).squeeze(
                    -1
                )
                w_id = torch.exp(torch.clamp(self.log_w_id.to(dt), -2.0, 0.7))
                w_on = torch.exp(torch.clamp(self.log_w_on.to(dt), -2.0, 0.7))
                if self.recombine_mode == "compound":
                    delta = (1.0 + w_id * mu_id) * (1.0 + w_on * mu_on) - 1.0
                else:
                    delta = w_id * mu_id + w_on * mu_on
                zeros_out = torch.zeros_like(mu_id)
                mu_id = torch.where(row_ok, mu_id, zeros_out)
                mu_on = torch.where(row_ok, mu_on, zeros_out)
                if fallback_mu is not None:
                    fb_cast = fallback_mu.to(dt)
                    fb_safe = torch.where(row_ok & torch.isfinite(fb_cast), fb_cast, zeros_out)
                    mu_o2o = torch.where(row_ok, fb_safe + delta, fb_cast)
                else:
                    mu_o2o = torch.where(row_ok, delta, zeros_out)
                return {"mu_id1": mu_id, "mu_on1": mu_on, "mu_o2o": mu_o2o}

        def compute_decoupled_loss(
            self,
            out: Mapping[str, Any],
            y_id1: Any,
            y_on1: Any,
            y_o2o: Any,
            *,
            valid_mask: Any = None,
            gamma_comb: float = 0.5,
        ) -> Any:
            """Zero-sync precision-clean decoupled loss: `L_id + L_on + gamma_comb * L_o2o`."""
            if not isinstance(out, Mapping):
                raise Wave3HContractError("out must be a Mapping with mu_id1, mu_on1, mu_o2o")
            for k_out in ("mu_id1", "mu_on1", "mu_o2o"):
                if k_out not in out:
                    raise Wave3HContractError(f"Missing key {k_out!r} in decoupled head output")
                _validate_torch_fp(out[k_out], f"out[{k_out!r}]")
            _validate_torch_fp(y_id1, "y_id1")
            _validate_torch_fp(y_on1, "y_on1")
            _validate_torch_fp(y_o2o, "y_o2o")
            gc = _require_strict_float(gamma_comb, "gamma_comb")
            if gc < 0.0:
                raise Wave3HContractError(f"gamma_comb must be >= 0, got {gc}")
            with torch.amp.autocast(device_type=y_id1.device.type, enabled=False):
                mu_id = out["mu_id1"].to(torch.float64)
                mu_on = out["mu_on1"].to(torch.float64)
                mu_o2o = out["mu_o2o"].to(torch.float64)
                if (
                    tuple(y_id1.shape) != tuple(mu_id.shape)
                    or tuple(y_on1.shape) != tuple(mu_on.shape)
                    or tuple(y_o2o.shape) != tuple(mu_o2o.shape)
                ):
                    raise Wave3HContractError(
                        "Target shapes must match decoupled head output shapes"
                    )
                yid = y_id1.to(torch.float64)
                yon = y_on1.to(torch.float64)
                yo2o = y_o2o.to(torch.float64)

                base_m = torch.ones_like(yid, dtype=torch.bool)
                if valid_mask is not None:
                    if (
                        not isinstance(valid_mask, torch.Tensor)
                        or valid_mask.dtype != torch.bool
                        or tuple(valid_mask.shape) != tuple(mu_id.shape)
                    ):
                        raise Wave3HContractError(
                            "valid_mask must be torch.bool tensor matching outputs"
                        )
                    base_m = base_m & valid_mask

                def _masked_mse(pred: Any, targ: Any) -> Any:
                    m = base_m & torch.isfinite(targ) & torch.isfinite(pred)
                    p_s = torch.where(m, pred, torch.zeros_like(pred))
                    t_s = torch.where(m, targ, torch.zeros_like(targ))
                    diff = p_s - t_s
                    cnt = m.to(torch.float64).sum().clamp_min(1.0)
                    return (diff * diff).sum() / cnt

                return (
                    _masked_mse(mu_id, yid)
                    + _masked_mse(mu_on, yon)
                    + gc * _masked_mse(mu_o2o, yo2o)
                )

    return DecoupledOvernightIntradayHead3H()


# ===========================================================================
# PILLAR 2: Strict-UTC Cross-Market Lead-Lag Builder (`#1471`)
# ===========================================================================


@dataclass(frozen=True)
class CrossMarketStream3H:
    """Validated Mode-A market stream with explicit UTC `avail_ts_ns` timestamps."""

    market: str  # "US" | "CN" | "CRYPTO"
    session_epochs: Any  # [T_s] int64
    avail_ts_ns: Any  # [T_s] int64 UTC availability timestamps
    r_cc: Any  # [T_s] float
    r_oc: Any = None  # [T_s] float (required for US/CN)
    breadth: Any = None  # [T_s] float (required for US/CN)
    log_rv: Any = None  # [T_s] float (required for US/CN)


@dataclass(frozen=True)
class CrossMarketLeadLagConfig3H:
    """Configuration for strict-UTC cross-market lead-lag builder (`#1471`)."""

    enabled: bool = True
    target_market: str = "US"  # "US" | "CN"
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    max_allowed_day: int = DEV_END_EPOCH_DAY
    max_stale_days: int = 7
    clip_z: float = 4.0
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        if self.target_market not in ("US", "CN"):
            raise Wave3HContractError(
                f"target_market must be 'US' or 'CN', got {self.target_market!r}"
            )
        tr_d = _validate_single_mode_a_day(
            self.train_cutoff_day,
            "config.train_cutoff_day",
            TRAIN_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        mx_d = _validate_single_mode_a_day(
            self.max_allowed_day,
            "config.max_allowed_day",
            DEV_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        if tr_d > mx_d:
            raise Wave3HContractError(f"train_cutoff_day {tr_d} > max_allowed_day {mx_d}")
        msd = _require_strict_int(self.max_stale_days, "config.max_stale_days")
        cz = _require_strict_float(self.clip_z, "config.clip_z")
        if msd < 1 or cz <= 0.0:
            raise Wave3HContractError(f"Invalid max_stale_days={msd} or clip_z={cz}")


@dataclass(frozen=True)
class CrossMarketLeadLagResult3H:
    """Output of `build_cross_market_lead_lag_features_utc`."""

    enabled: bool
    target_market: str
    features_8: np.ndarray | None  # [T, 8] FP32 (None when OFF)
    feature_names: tuple[str, ...]
    target_cutoff_ts_ns: np.ndarray  # [T] int64
    matched_peer_avail_ts_ns: np.ndarray | None
    matched_crypto_avail_ts_ns: np.ndarray | None
    receipt: Mapping[str, Any]


def _validate_stream_strict(
    stream: CrossMarketStream3H,
    max_allowed_day: int,
    *,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> dict[str, Any]:
    if not isinstance(stream, CrossMarketStream3H):
        raise Wave3HContractError(f"Expected CrossMarketStream3H, got {type(stream).__qualname__}")
    if stream.market not in ("US", "CN", "CRYPTO"):
        raise Wave3HContractError(f"Invalid stream.market={stream.market!r}")
    ep = validate_mode_a_epochs_3h(
        stream.session_epochs, max_allowed_day=max_allowed_day, protocol_mode=protocol_mode
    )
    n_s = ep.size
    av = _as_strict_int64(stream.avail_ts_ns, f"{stream.market}.avail_ts_ns", expected_shape=(n_s,))
    if bool(np.any(np.diff(av) < 0)):
        raise Wave3HContractError(f"{stream.market}.avail_ts_ns must be non-decreasing")
    # Sanity floor: source availability cannot predate the session epoch itself!
    if bool(np.any(av < ep * DAY_NS)):
        bad = int(np.flatnonzero(av < ep * DAY_NS)[0])
        raise Wave3HSealError(
            f"INVALID_SOURCE_AVAIL_TS[{stream.market}]: idx={bad} avail_ts_ns={int(av[bad])} "
            f"< epoch start {int(ep[bad] * DAY_NS)}"
        )
    r_cc = _as_strict_fp64(stream.r_cc, f"{stream.market}.r_cc", expected_shape=(n_s,))
    out: dict[str, Any] = {"market": stream.market, "ep": ep, "av": av, "r_cc": r_cc}
    if stream.market in ("US", "CN"):
        out["r_oc"] = (
            _as_strict_fp64(stream.r_oc, f"{stream.market}.r_oc", expected_shape=(n_s,))
            if stream.r_oc is not None
            else np.zeros(n_s, dtype=np.float64)
        )
        out["breadth"] = (
            _as_strict_fp64(stream.breadth, f"{stream.market}.breadth", expected_shape=(n_s,))
            if stream.breadth is not None
            else np.full(n_s, 0.5, dtype=np.float64)
        )
        out["log_rv"] = (
            _as_strict_fp64(stream.log_rv, f"{stream.market}.log_rv", expected_shape=(n_s,))
            if stream.log_rv is not None
            else np.full(n_s, np.nan, dtype=np.float64)
        )
    return out


def build_cross_market_lead_lag_features_utc(
    *,
    target_session_epochs: Any,
    peer_equity_stream: CrossMarketStream3H,
    crypto_stream: CrossMarketStream3H | None = None,
    source_names: Sequence[str] = ("sealed_v15_mode_a_cross_market",),
    config: CrossMarketLeadLagConfig3H | None = None,
) -> CrossMarketLeadLagResult3H:
    """Strictly UTC-causal cross-market lead-lag feature builder (`#1471`).

    For decision day `t` entering target open `O_{t+1}`:
    - `target_market == "US"`: `target_cutoff_ns[t] = ep_{t+1} * DAY_NS + 13:00 UTC`
      -> admits `CN(t+1)` closed `07:00 UTC` (`-6h`) & `CRYPTO(t)` closed `00:00 UTC` (`-13h`).
    - `target_market == "CN"`: `target_cutoff_ns[t] = ep_{t+1} * DAY_NS + 01:00 UTC`
      -> admits `US(t)` closed `20:00 UTC` (`-5h`) & `CRYPTO(t)` closed `00:00 UTC` (`-1h`).
    Every matched observation is formally checked by `verify_utc_aligned_timestamps` (`<= cutoff`).
    TRAIN-only robust median/MAD scaling (`<= train_cutoff_day`), zero DEV leakage!
    """
    cfg = CrossMarketLeadLagConfig3H() if config is None else config
    cfg.validate()
    pm = cfg.protocol_mode
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    clean_sources = validate_wave3h_source_names(source_names)
    ep_t = validate_mode_a_epochs_3h(
        target_session_epochs, max_allowed_day=cfg.max_allowed_day, protocol_mode=pm
    )
    n_t = ep_t.size

    # Expected peer equity market (CN -> US or US -> CN)
    expected_peer = "CN" if cfg.target_market == "US" else "US"
    peer = _validate_stream_strict(peer_equity_stream, cfg.max_allowed_day, protocol_mode=pm)
    if peer["market"] != expected_peer:
        raise Wave3HContractError(
            f"target_market={cfg.target_market} requires peer={expected_peer}, got {peer['market']}"
        )
    cry = (
        _validate_stream_strict(crypto_stream, cfg.max_allowed_day, protocol_mode=pm)
        if crypto_stream is not None
        else None
    )
    if cry is not None and cry["market"] != "CRYPTO":
        raise Wave3HContractError(f"crypto_stream must have market='CRYPTO', got {cry['market']}")

    # Decision day t enters target O_{t+1} at ep_next[t] + MOO cutoff offset.
    # Clamp ep_next/cutoffs strictly inside Mode-A whenever ep_next_raw enters Reserve,
    # exceeds max_allowed_day (e.g., terminal 18627 -> 18628 EVAL), spans Reserve, or >14d gap.
    ep_next_raw = np.empty(n_t, dtype=np.int64)
    if n_t > 1:
        ep_next_raw[:-1] = ep_t[1:]
    ep_next_raw[-1] = ep_t[-1] + 1
    big_or_reserve_gap = ((ep_next_raw - ep_t) > 14) | (ep_next_raw > int(cfg.max_allowed_day))
    if reserve_sealed:
        big_or_reserve_gap = (
            big_or_reserve_gap
            | ((ep_t < RESERVE_START_EPOCH_DAY) & (ep_next_raw > RESERVE_END_EPOCH_DAY))
            | ((ep_next_raw >= RESERVE_START_EPOCH_DAY) & (ep_next_raw <= RESERVE_END_EPOCH_DAY))
        )
    ep_next = np.where(big_or_reserve_gap, ep_t, ep_next_raw)
    cutoff_off = US_MOO_CUTOFF_OFFSET_NS if cfg.target_market == "US" else CN_MOO_CUTOFF_OFFSET_NS
    cutoffs_ns = np.where(
        big_or_reserve_gap,
        ep_t * DAY_NS + (DAY_NS - 1),
        ep_next * DAY_NS + cutoff_off,
    )
    fnames = CROSS_MARKET_US_8_NAMES if cfg.target_market == "US" else CROSS_MARKET_CN_8_NAMES

    if not cfg.enabled:
        return CrossMarketLeadLagResult3H(
            enabled=False,
            target_market=cfg.target_market,
            features_8=None,
            feature_names=(),
            target_cutoff_ts_ns=cutoffs_ns,
            matched_peer_avail_ts_ns=None,
            matched_crypto_avail_ts_ns=None,
            receipt={
                "enabled": False,
                "zero_ulp_off": True,
                "target_market": cfg.target_market,
                "sources_verified": clean_sources,
            },
        )

    max_stale_ns = int(cfg.max_stale_days) * DAY_NS
    raw_8 = np.full((n_t, 8), np.nan, dtype=np.float64)
    raw_8[:, 7] = 0.0

    # 1. Strict UTC as-of alignment for peer equity stream (CN->US or US->CN)
    p_av = peer["av"]
    p_pos = np.searchsorted(p_av, cutoffs_ns, side="right") - 1
    p_matched_av = np.where(p_pos >= 0, p_av[np.maximum(p_pos, 0)], -1)
    p_valid = (p_pos >= 0) & ((cutoffs_ns - p_matched_av) <= max_stale_ns)
    verify_utc_aligned_timestamps(p_matched_av, cutoffs_ns, valid_mask=p_valid, label="peer_equity")
    # Also ensure peer never bridges across Reserve gap into post-Reserve target!
    p_ep_matched = np.where(p_pos >= 0, peer["ep"][np.maximum(p_pos, 0)], MIN_MODE_A_EPOCH_DAY)
    if reserve_sealed:
        p_valid = p_valid & (
            ~((p_ep_matched < RESERVE_START_EPOCH_DAY) & (ep_t > RESERVE_END_EPOCH_DAY))
        )
    idx_p = np.maximum(p_pos, 0)
    raw_8[:, 0] = np.where(p_valid, peer["r_cc"][idx_p], np.nan)
    raw_8[:, 1] = np.where(p_valid, peer["r_oc"][idx_p], np.nan)
    raw_8[:, 2] = np.where(p_valid, peer["breadth"][idx_p], np.nan)
    raw_8[:, 3] = np.where(p_valid, peer["log_rv"][idx_p], np.nan)

    # 2. Strict UTC as-of alignment for 24/7 CRYPTO stream + Monday weekend crash asymmetry
    c_matched_av: np.ndarray | None = None
    c_valid = np.zeros(n_t, dtype=np.bool_)
    c_ep_matched = np.full(n_t, MIN_MODE_A_EPOCH_DAY, dtype=np.int64)
    is_post_weekend = (~big_or_reserve_gap) & ((ep_next - ep_t) >= 3)
    if cry is not None:
        c_av = cry["av"]
        c_pos = np.searchsorted(c_av, cutoffs_ns, side="right") - 1
        c_matched_av = np.where(c_pos >= 0, c_av[np.maximum(c_pos, 0)], -1)
        c_valid = (c_pos >= 0) & ((cutoffs_ns - c_matched_av) <= max_stale_ns)
        verify_utc_aligned_timestamps(c_matched_av, cutoffs_ns, valid_mask=c_valid, label="crypto")
        c_ep_matched = np.where(c_pos >= 0, cry["ep"][np.maximum(c_pos, 0)], MIN_MODE_A_EPOCH_DAY)
        if reserve_sealed:
            c_valid = c_valid & (
                ~((c_ep_matched < RESERVE_START_EPOCH_DAY) & (ep_t > RESERVE_END_EPOCH_DAY))
            )
        idx_c = np.maximum(c_pos, 0)
        c_r1 = cry["r_cc"]
        # 2-day weekend cumulative return (Sat + Sun ending Sun 23:59 UTC before Mon open!)
        c_r2 = np.full_like(c_r1, np.nan)
        c_r2[0] = c_r1[0]
        if c_r1.size > 1:
            consec = np.diff(cry["ep"]) == 1
            c_r2[1:] = np.where(
                consec & np.isfinite(c_r1[1:]) & np.isfinite(c_r1[:-1]),
                (1.0 + np.clip(c_r1[1:], -0.8, 2.0)) * (1.0 + np.clip(c_r1[:-1], -0.8, 2.0)) - 1.0,
                c_r1[1:],
            )
        raw_8[:, 4] = np.where(c_valid, c_r1[idx_c], np.nan)
        wk_ret = np.where(c_valid & is_post_weekend, c_r2[idx_c], np.nan)
        raw_8[:, 5] = wk_ret
        raw_8[:, 6] = np.where(np.isfinite(wk_ret), np.minimum(wk_ret, 0.0), np.nan)
        raw_8[:, 7] = c_valid.astype(np.float64)

    # 3. TRAIN-only robust median/MAD scaling strictly gated on matched source epochs & avail_ts
    #    <= train_cutoff_day (ZERO 17149->17150 peer or Fri->Mon crypto DEV-into-TRAIN leak!).
    tr_cut = int(cfg.train_cutoff_day)
    tr_mask = ep_t <= tr_cut
    tr_peer = (
        tr_mask & p_valid & (p_ep_matched <= tr_cut) & (((p_matched_av - 1) // DAY_NS) <= tr_cut)
    )
    if cry is not None and c_matched_av is not None:
        tr_cry = (
            tr_mask
            & c_valid
            & (c_ep_matched <= tr_cut)
            & (((c_matched_av - 1) // DAY_NS) <= tr_cut)
        )
    else:
        tr_cry = np.zeros(n_t, dtype=np.bool_)

    out_8 = np.zeros((n_t, 8), dtype=np.float64)
    scale_stats: dict[str, dict[str, float]] = {}
    clip_lim = float(cfg.clip_z)
    for col_i in range(5):
        col_v = raw_8[:, col_i]
        src_tr = tr_peer if col_i < 4 else tr_cry
        tr_fin = src_tr & np.isfinite(col_v)
        n_tr_col = int(tr_fin.sum())
        if n_tr_col >= 10:
            v_tr = col_v[tr_fin]
            med = float(np.median(v_tr))
            mad = float(np.median(np.abs(v_tr - med))) * 1.4826
            sc = mad if mad > 1e-9 else (float(np.std(v_tr)) + 1e-9)
            z = np.where(np.isfinite(col_v), (col_v - med) / sc, 0.0)
            out_8[:, col_i] = np.clip(z, -clip_lim, clip_lim)
            scale_stats[fnames[col_i]] = {"median": med, "scale": sc, "n_train": n_tr_col}
        else:
            out_8[:, col_i] = 0.0
            scale_stats[fnames[col_i]] = {"median": 0.0, "scale": 1.0, "n_train": n_tr_col}

    # Post-weekend crypto columns (5: weekend 2d return, 6: asymmetric weekend crash):
    # Fit robust median/MAD strictly on active post-weekend TRAIN rows (prevents 80% Mon-Thu
    # exact-zero MAD==0 breakdown -> std fallback outlier blowup!).
    col_5 = raw_8[:, 5]
    col_6 = raw_8[:, 6]
    tr_wk = tr_cry & is_post_weekend & np.isfinite(col_5)
    n_tr_wk = int(tr_wk.sum())
    if n_tr_wk >= 5:
        v_wk = col_5[tr_wk]
        med_5 = float(np.median(v_wk))
        mad_5 = float(np.median(np.abs(v_wk - med_5))) * 1.4826
        sc_5 = mad_5 if mad_5 > 1e-9 else (float(np.std(v_wk)) + 1e-9)
        wk_act = c_valid & is_post_weekend & np.isfinite(col_5)
        z_5 = np.where(wk_act, (col_5 - med_5) / sc_5, 0.0)
        out_8[:, 5] = np.clip(z_5, -clip_lim, clip_lim)
        scale_stats[fnames[5]] = {"median": med_5, "scale": sc_5, "n_train": n_tr_wk}

        # Asymmetric crash flag anchored at 0.0 (non-crash stays exact 0.0) with robust scale sc_5
        z_6 = np.where(wk_act & np.isfinite(col_6), col_6 / sc_5, 0.0)
        out_8[:, 6] = np.clip(z_6, -clip_lim, 0.0)
        scale_stats[fnames[6]] = {"median": 0.0, "scale": sc_5, "n_train": n_tr_wk}
    else:
        out_8[:, 5] = 0.0
        out_8[:, 6] = 0.0
        scale_stats[fnames[5]] = {"median": 0.0, "scale": 1.0, "n_train": n_tr_wk}
        scale_stats[fnames[6]] = {"median": 0.0, "scale": 1.0, "n_train": n_tr_wk}

    out_8[:, 7] = raw_8[:, 7]  # Exact binary ERA_ABSENT availability indicator in {0.0, 1.0}
    out_fp32 = np.ascontiguousarray(out_8, dtype=np.float32)

    same_day_t1_hits = int(np.sum(p_valid & (~big_or_reserve_gap) & (p_ep_matched == ep_next)))
    receipt = {
        "enabled": True,
        "target_market": cfg.target_market,
        "peer_market": expected_peer,
        "n_sessions": n_t,
        "peer_valid_count": int(p_valid.sum()),
        "peer_same_day_t1_utc_hits": same_day_t1_hits,
        "crypto_valid_count": int(c_valid.sum()),
        "utc_pit_verified": True,
        "train_cutoff_day": tr_cut,
        "scale_stats": scale_stats,
        "sources_verified": clean_sources,
        "payload_sha256": hashlib.sha256(out_fp32.tobytes()).hexdigest(),
    }
    return CrossMarketLeadLagResult3H(
        enabled=True,
        target_market=cfg.target_market,
        features_8=out_fp32,
        feature_names=fnames,
        target_cutoff_ts_ns=cutoffs_ns,
        matched_peer_avail_ts_ns=p_matched_av,
        matched_crypto_avail_ts_ns=c_matched_av,
        receipt=receipt,
    )


# ===========================================================================
# PILLAR 3: Linear-HAR Skip + Bounded Nonlinear Residual Structural Heads
# ===========================================================================


def build_har_cj_features_fp64(
    *,
    session_epochs: Any,
    log_rv_1m: Any,
    log_bv_1m: Any = None,
    log_jv_1m: Any = None,
    log_rs_neg: Any = None,
    ret_cc: Any = None,
    open_30m_log_rv: Any = None,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal `(X_har_3, X_extra)` for Linear-Skip HAR-CJ structural heads.

    - `X_har_3`: `[T, 3]` exact `(1d, 5d, 21d)` HAR lags of `log_rv_1m` (reset across `> 30d` gaps!)
    - `X_extra`: `[T, K]` causal BV/JV/RS_neg/leverage/`open_30m` nonlinear residual context.
    """
    pm = _validate_protocol_mode_3h(protocol_mode)
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=max_allowed_day, protocol_mode=pm
    )
    gr = _require_strict_int(gap_reset_days, "gap_reset_days")
    if gr < 1:
        raise Wave3HContractError(f"gap_reset_days must be >= 1, got {gr}")
    n_t = ep.size
    rv = _as_strict_fp64(log_rv_1m, "log_rv_1m", expected_shape=(n_t,))
    har_1 = rv.copy()
    har_5 = _rolling_mean_gap_safe_1d(
        rv, ep, window=5, min_obs=1, gap_reset_days=gr, protocol_mode=pm
    )
    har_21 = _rolling_mean_gap_safe_1d(
        rv, ep, window=21, min_obs=1, gap_reset_days=gr, protocol_mode=pm
    )
    x_har = np.column_stack([har_1, har_5, har_21])

    extras: list[np.ndarray] = [har_1 - har_5, har_5 - har_21]
    if log_bv_1m is not None:
        bv = _as_strict_fp64(log_bv_1m, "log_bv_1m", expected_shape=(n_t,))
        extras.append(bv)
        extras.append(
            _rolling_mean_gap_safe_1d(
                bv, ep, window=5, min_obs=1, gap_reset_days=gr, protocol_mode=pm
            )
        )
    if log_jv_1m is not None:
        extras.append(_as_strict_fp64(log_jv_1m, "log_jv_1m", expected_shape=(n_t,)))
    if log_rs_neg is not None:
        rn = _as_strict_fp64(log_rs_neg, "log_rs_neg", expected_shape=(n_t,))
        extras.append(rn)
        extras.append(
            _rolling_mean_gap_safe_1d(
                rn, ep, window=5, min_obs=1, gap_reset_days=gr, protocol_mode=pm
            )
        )
    if ret_cc is not None:
        rc = _as_strict_fp64(ret_cc, "ret_cc", expected_shape=(n_t,))
        extras.append(rc)
        extras.append(np.minimum(np.where(np.isfinite(rc), rc, 0.0), 0.0))  # Leverage effect!
    if open_30m_log_rv is not None:
        extras.append(_as_strict_fp64(open_30m_log_rv, "open_30m_log_rv", expected_shape=(n_t,)))
    x_extra = np.column_stack(extras)
    return x_har, x_extra


@dataclass(frozen=True)
class LinearSkipHARConfig3H:
    """Configuration for Extrapolation-Proof Linear-HAR Skip + Bounded Nonlinear Residual Head."""

    enabled: bool = True
    family: str = "F1"
    lam_har: float = 5.0
    lam_res: float = 100.0
    residual_bound_rmax: float = 0.75  # Strict tanh cap preventing COVID leaf-clip blowup!
    use_quadratic_residual: bool = True
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    max_allowed_day: int = DEV_END_EPOCH_DAY
    enforce_train_cutoff: bool = True
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        _require_strict_bool(self.enforce_train_cutoff, "config.enforce_train_cutoff")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        _require_canonical_family(self.family, "config.family")
        lh = _require_strict_float(self.lam_har, "config.lam_har")
        lr = _require_strict_float(self.lam_res, "config.lam_res")
        rm = _require_strict_float(self.residual_bound_rmax, "config.residual_bound_rmax")
        _require_strict_bool(self.use_quadratic_residual, "config.use_quadratic_residual")
        if lh <= 0.0 or lr <= 0.0 or rm <= 0.0:
            raise Wave3HContractError("lam_har, lam_res, residual_bound_rmax must be > 0")
        tr_d = _validate_single_mode_a_day(
            self.train_cutoff_day,
            "config.train_cutoff_day",
            TRAIN_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        mx_d = _validate_single_mode_a_day(
            self.max_allowed_day,
            "config.max_allowed_day",
            DEV_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        if tr_d > mx_d:
            raise Wave3HContractError(f"train_cutoff_day {tr_d} > max_allowed_day {mx_d}")


@dataclass(frozen=True)
class LinearSkipHARFitResult3H:
    """Fit receipt for `LinearSkipHARStructuralEngine3H`."""

    enabled: bool
    n_train: int
    har_dim: int
    extra_dim: int
    har_weight_sum: float
    residual_bound_rmax: float
    train_r2_har_only: float
    train_r2_combined: float


class LinearSkipHARStructuralEngine3H:
    """Extrapolation-Proof Linear-HAR Skip + Bounded Nonlinear Residual Engine (`#1468`/`#1471`).

    Formula: `yhat = (b_har + w_har^T x_har) + R_max * tanh(g_res(z_extra) / R_max)`.
    Guarantees linear extrapolation under arbitrary `+c` COVID-scale regime shifts while capturing
    bounded nonlinear microstructure/jump/leverage curvature!
    """

    def __init__(self, config: LinearSkipHARConfig3H | None = None) -> None:
        self.config = LinearSkipHARConfig3H() if config is None else config
        self.config.validate()
        self._fitted: bool = False
        self._b_har: float = 0.0
        self._w_har: np.ndarray | None = None
        self._mu_ext: np.ndarray | None = None
        self._sd_ext: np.ndarray | None = None
        self._w_res: np.ndarray | None = None

    def _expand_extra(self, z_ext: np.ndarray) -> np.ndarray:
        if self.config.use_quadratic_residual:
            # Smooth bounded nonlinear basis: [z, z^2 - 1, tanh(z)] (pure NumPy FP64!)
            return np.hstack([z_ext, np.clip(z_ext * z_ext - 1.0, -4.0, 4.0), np.tanh(z_ext)])
        return z_ext

    def fit(
        self,
        x_har: Any,
        x_extra: Any,
        y_target: Any,
        *,
        origin_days: Any,
        mat_days: Any,
        cur_day: int,
    ) -> LinearSkipHARFitResult3H:
        pm = self.config.protocol_mode
        cd = _validate_single_mode_a_day(
            cur_day, "cur_day", self.config.max_allowed_day, protocol_mode=pm
        )
        od = _as_strict_int64(origin_days, "origin_days", expected_ndim=1)
        md = _as_strict_int64(mat_days, "mat_days", expected_shape=od.shape)
        xh = _as_strict_fp64(x_har, "x_har", expected_ndim=2)
        xe = _as_strict_fp64(x_extra, "x_extra", expected_ndim=2)
        n_obs = xh.shape[0]
        if xe.shape[0] != n_obs or od.size != n_obs:
            raise Wave3HContractError("Row count mismatch in LinearSkipHARStructuralEngine3H.fit")
        y = _as_strict_fp64(y_target, "y_target", expected_shape=(n_obs,))

        if bool(np.any(md >= cd)) or bool(np.any(md < od)):
            raise Wave3HSealError("CAUSALITY_BREACH in LinearSkipHARStructuralEngine3H.fit")
        if (
            bool(np.any(od < MIN_MODE_A_EPOCH_DAY))
            or bool(np.any(md > self.config.max_allowed_day))
            or bool(np.any(od >= MODE_B_EPOCH_DAY))
        ):
            raise Wave3HSealError("MODE_A_BREACH in LinearSkipHARStructuralEngine3H.fit")
        if pm == PROTOCOL_MODE_RESERVE_SEALED and bool(
            np.any((od >= RESERVE_START_EPOCH_DAY) & (od <= RESERVE_END_EPOCH_DAY))
            | np.any((md >= RESERVE_START_EPOCH_DAY) & (md <= RESERVE_END_EPOCH_DAY))
            | np.any((od < RESERVE_START_EPOCH_DAY) & (md > RESERVE_END_EPOCH_DAY))
        ):
            raise Wave3HSealError("MODE_A_OR_RESERVE_BREACH in LinearSkipHARStructuralEngine3H.fit")
        if self.config.enforce_train_cutoff and bool(np.any(md > self.config.train_cutoff_day)):
            raise Wave3HSealError(
                f"TRAIN_CUTOFF_BREACH in LinearSkipHARStructuralEngine3H.fit: "
                f"max mat_day={int(np.max(md))} > train_cutoff_day={self.config.train_cutoff_day}"
            )

        if not self.config.enabled:
            self._fitted = False
            return LinearSkipHARFitResult3H(
                enabled=False,
                n_train=0,
                har_dim=xh.shape[1],
                extra_dim=xe.shape[1],
                har_weight_sum=0.0,
                residual_bound_rmax=float(self.config.residual_bound_rmax),
                train_r2_har_only=0.0,
                train_r2_combined=0.0,
            )

        ok = np.isfinite(y) & np.all(np.isfinite(xh), axis=1) & np.all(np.isfinite(xe), axis=1)
        if int(ok.sum()) < 15:
            raise Wave3HContractError("Need >= 15 finite samples to fit LinearSkipHAR")
        xh_t, xe_t, y_t = xh[ok], xe[ok], y[ok]

        # Stage 1: Exact unconstrained linear HAR skip (unregularized intercept!)
        mu_xh = np.mean(xh_t, axis=0)
        mu_y = float(np.mean(y_t))
        xh_c = xh_t - mu_xh[None, :]
        y_c = y_t - mu_y
        p_h = xh_t.shape[1]
        w_har = np.linalg.solve(
            xh_c.T @ xh_c + float(self.config.lam_har) * np.eye(p_h), xh_c.T @ y_c
        )
        b_har = mu_y - float(np.dot(mu_xh, w_har))
        yhat_har = b_har + xh_t @ w_har
        resid = y_t - yhat_har

        # Stage 2: Bounded nonlinear residual model on clipped z-scored extra features
        mu_e = np.mean(xe_t, axis=0)
        sd_e = np.std(xe_t, axis=0)
        sd_e = np.where(sd_e > 1e-12, sd_e, 1.0)
        z_e = np.clip((xe_t - mu_e[None, :]) / sd_e[None, :], -4.0, 4.0)
        phi = self._expand_extra(z_e)
        p_r = phi.shape[1]
        w_res = np.linalg.solve(
            phi.T @ phi + float(self.config.lam_res) * np.eye(p_r), phi.T @ resid
        )
        rmax = float(self.config.residual_bound_rmax)
        yhat_comb = yhat_har + rmax * np.tanh((phi @ w_res) / rmax)

        sst = max(float(np.sum((y_t - mu_y) ** 2)), 1e-24)
        r2_har = 1.0 - float(np.sum((y_t - yhat_har) ** 2)) / sst
        r2_comb = 1.0 - float(np.sum((y_t - yhat_comb) ** 2)) / sst

        self._b_har = b_har
        self._w_har = w_har
        self._mu_ext = mu_e
        self._sd_ext = sd_e
        self._w_res = w_res
        self._fitted = True
        return LinearSkipHARFitResult3H(
            enabled=True,
            n_train=int(ok.sum()),
            har_dim=p_h,
            extra_dim=xe.shape[1],
            har_weight_sum=float(np.sum(w_har)),
            residual_bound_rmax=rmax,
            train_r2_har_only=r2_har,
            train_r2_combined=r2_comb,
        )

    def predict(
        self,
        x_har: Any,
        x_extra: Any,
        *,
        fallback_pred: Any = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(yhat_combined, yhat_har_skip, delta_bounded_res)`."""
        xh = _as_strict_fp64(x_har, "x_har", expected_ndim=2)
        xe = _as_strict_fp64(x_extra, "x_extra", expected_ndim=2)
        if xe.shape[0] != xh.shape[0]:
            raise Wave3HContractError("x_har and x_extra row count mismatch")
        n_obs = xh.shape[0]
        if not self.config.enabled:
            if fallback_pred is not None:
                _preflight_inspect_closed(fallback_pred, "fallback_pred", mode="float")
                fb = (
                    fallback_pred
                    if type(fallback_pred) is np.ndarray
                    else np.asarray(fallback_pred)
                )
                if fb.shape != (n_obs,):
                    raise Wave3HContractError(f"fallback_pred shape {fb.shape} != {(n_obs,)}")
                z0 = np.zeros(n_obs, dtype=fb.dtype)
                return fb.copy(), fb.copy(), z0
            z64 = np.zeros(n_obs, dtype=np.float64)
            return z64, z64.copy(), z64.copy()
        if (
            not self._fitted
            or self._w_har is None
            or self._mu_ext is None
            or self._sd_ext is None
            or self._w_res is None
        ):
            raise Wave3HContractError("LinearSkipHARStructuralEngine3H is not fitted")
        if xh.shape[1] != self._w_har.size:
            raise Wave3HContractError(
                f"x_har feature dim {xh.shape[1]} != trained dim {self._w_har.size}"
            )
        if xe.shape[1] != self._mu_ext.size:
            raise Wave3HContractError(
                f"x_extra feature dim {xe.shape[1]} != trained dim {self._mu_ext.size}"
            )
        xh_clean = np.where(np.isfinite(xh), xh, 0.0)
        yhat_har = self._b_har + xh_clean @ self._w_har
        z_e = np.clip(
            np.where(np.isfinite(xe), (xe - self._mu_ext[None, :]) / self._sd_ext[None, :], 0.0),
            -4.0,
            4.0,
        )
        phi = self._expand_extra(z_e)
        rmax = float(self.config.residual_bound_rmax)
        delta = rmax * np.tanh((phi @ self._w_res) / rmax)
        return yhat_har + delta, yhat_har, delta


def build_linear_skip_har_structural_head_torch(
    *,
    har_dim: int,
    extra_dim: int,
    hidden_dim: int = 24,
    residual_bound_rmax: float = 0.75,
    family: str = "F1",
    enabled: bool = True,
) -> Any:
    """Lazy PyTorch Extrapolation-Proof Linear-HAR Skip + Bounded Residual Head (`0` syncs!)."""
    _require_strict_bool(enabled, "enabled")
    fam = _require_canonical_family(family, "family")
    hd = _require_strict_int(har_dim, "har_dim")
    ed = _require_strict_int(extra_dim, "extra_dim")
    hdim = _require_strict_int(hidden_dim, "hidden_dim")
    rmax = _require_strict_float(residual_bound_rmax, "residual_bound_rmax")
    if hd < 1 or ed < 1 or hdim < 4 or rmax <= 0.0:
        raise Wave3HContractError("Invalid dims or residual_bound_rmax")

    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")

    def _check_t(t: Any, name: str) -> None:
        if not isinstance(t, torch.Tensor):
            raise Wave3HContractError(f"{name} must be torch.Tensor")
        if t.dtype not in (torch.float32, torch.float64):
            raise Wave3HContractError(f"STRICT_FP32_FP64_REQUIRED[{name}]: got {t.dtype}")

    class LinearSkipHARStructuralHead3H(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enabled = bool(enabled)
            self.family = fam
            self.har_dim = hd
            self.extra_dim = ed
            self.residual_bound_rmax = rmax
            if self.enabled:
                self.har_linear = nn.Linear(hd, 1, bias=True)
                self.ext_norm = nn.LayerNorm(ed)
                self.ext_fc1 = nn.Linear(ed, hdim)
                self.ext_out = nn.Linear(hdim, 1)
                self.alpha_res = nn.Parameter(torch.zeros(()))
                # Initialize HAR skip to uniform positive persistence (sum = 1.0) for zero-clip!
                nn.init.constant_(self.har_linear.weight, 1.0 / float(hd))
                nn.init.zeros_(self.har_linear.bias)
                nn.init.zeros_(self.ext_out.bias)

        def forward(
            self,
            x_har: Any,
            x_extra: Any,
            *,
            fallback_pred: Any = None,
        ) -> dict[str, Any]:
            _check_t(x_har, "x_har")
            _check_t(x_extra, "x_extra")
            if x_har.ndim != 2 or int(x_har.shape[1]) != self.har_dim:
                raise Wave3HContractError(f"x_har shape mismatch: {tuple(x_har.shape)}")
            if x_extra.ndim != 2 or int(x_extra.shape[1]) != self.extra_dim:
                raise Wave3HContractError(f"x_extra shape mismatch: {tuple(x_extra.shape)}")
            if int(x_har.shape[0]) != int(x_extra.shape[0]):
                raise Wave3HContractError("x_har and x_extra batch size mismatch")
            if fallback_pred is not None:
                _check_t(fallback_pred, "fallback_pred")
                if tuple(fallback_pred.shape) != (int(x_har.shape[0]),):
                    raise Wave3HContractError(
                        f"fallback_pred shape {tuple(fallback_pred.shape)} != ({x_har.shape[0]},)"
                    )
            if not self.enabled:
                out = fallback_pred if fallback_pred is not None else x_har[:, 0]
                z = torch.zeros_like(out)
                return {"pred": out, "har_skip": out, "delta_res": z}

            fn = torch.nn.functional
            dt = x_har.dtype
            with torch.amp.autocast(device_type=x_har.device.type, enabled=False):
                xe_dt = x_extra.to(dt)
                row_ok = torch.all(torch.isfinite(x_har), dim=1) & torch.all(
                    torch.isfinite(xe_dt), dim=1
                )
                xh_safe = torch.where(row_ok.unsqueeze(-1), x_har, torch.zeros_like(x_har))
                xe_safe = torch.where(row_ok.unsqueeze(-1), xe_dt, torch.zeros_like(xe_dt))
                har_skip = fn.linear(
                    xh_safe, self.har_linear.weight.to(dt), self.har_linear.bias.to(dt)
                ).squeeze(-1)
                xe_n = fn.layer_norm(
                    xe_safe,
                    self.ext_norm.normalized_shape,
                    self.ext_norm.weight.to(dt),
                    self.ext_norm.bias.to(dt),
                    self.ext_norm.eps,
                )
                h_e = fn.silu(fn.linear(xe_n, self.ext_fc1.weight.to(dt), self.ext_fc1.bias.to(dt)))
                raw_res = fn.linear(
                    h_e, self.ext_out.weight.to(dt), self.ext_out.bias.to(dt)
                ).squeeze(-1)
                # Bounded residual: strictly inside (-R_max, +R_max) under ALL COVID shifts!
                delta_res = (
                    torch.tanh(self.alpha_res.to(dt))
                    * self.residual_bound_rmax
                    * torch.tanh(raw_res / self.residual_bound_rmax)
                )
                z_out = torch.zeros_like(har_skip)
                har_out = torch.where(row_ok, har_skip, z_out)
                delta_out = torch.where(row_ok, delta_res, z_out)
                return {"pred": har_out + delta_out, "har_skip": har_out, "delta_res": delta_out}

    return LinearSkipHARStructuralHead3H()


# ===========================================================================
# PILLAR 4A: Causal `log1p(asset_age_sessions)` IPO Conditioning (`#1471`/`#1474`)
# ===========================================================================


@dataclass(frozen=True)
class IPOAgeResult3H:
    """Output of `build_causal_ipo_age_features_fp64`."""

    enabled: bool
    features_4: np.ndarray | None  # [T, N, 4] FP32 (None when OFF)
    asset_age_sessions: np.ndarray | None  # [T, N] int32
    feature_names: tuple[str, ...]


def build_causal_ipo_age_features_fp64(
    *,
    session_epochs: Any,
    active_mask: Any,
    fm8_partition_ids: Any,
    rev_1d_signal: Any = None,
    vol_21d_signal: Any = None,
    prior_active_counts: Any = None,
    first_year_cutoff: int = 252,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    enabled: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> IPOAgeResult3H:
    """Causal listing-age features curing US V15.5 IPO 1d sign-inversion (`#1471`/`#1474`)."""
    _require_strict_bool(enabled, "enabled")
    pm = _validate_protocol_mode_3h(protocol_mode)
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=max_allowed_day, protocol_mode=pm
    )
    fyc = _require_strict_int(first_year_cutoff, "first_year_cutoff")
    if fyc < 2:
        raise Wave3HContractError(f"first_year_cutoff must be >= 2, got {fyc}")
    act = _as_strict_bool(active_mask, "active_mask", expected_ndim=2)
    n_t, n_a = act.shape
    if n_t != ep.size:
        raise Wave3HContractError(f"active_mask T={n_t} != session_epochs T={ep.size}")
    pids = _validate_fm8_ids(fm8_partition_ids, n_a)
    prior = (
        _as_strict_int64(prior_active_counts, "prior_active_counts", expected_shape=(n_a,))
        if prior_active_counts is not None
        else np.zeros(n_a, dtype=np.int64)
    )
    if bool(np.any(prior < 0)):
        raise Wave3HContractError("prior_active_counts must be >= 0")
    rev1_in = (
        _as_strict_fp64(rev_1d_signal, "rev_1d_signal", expected_shape=(n_t, n_a))
        if rev_1d_signal is not None
        else None
    )
    vol21_in = (
        _as_strict_fp64(vol_21d_signal, "vol_21d_signal", expected_shape=(n_t, n_a))
        if vol_21d_signal is not None
        else None
    )

    if not enabled:
        return IPOAgeResult3H(
            enabled=False, features_4=None, asset_age_sessions=None, feature_names=()
        )

    rev1 = rev1_in if rev1_in is not None else np.zeros((n_t, n_a), dtype=np.float64)
    vol21 = vol21_in if vol21_in is not None else np.zeros((n_t, n_a), dtype=np.float64)

    legal_col = pids >= 0
    valid = act & legal_col[None, :]
    # Strictly causal cumulative active session count <= t (0 lookahead!)
    age = prior[None, :] + np.cumsum(valid.astype(np.int64), axis=0)
    age_i32 = np.clip(age, 0, (1 << 30) - 1).astype(np.int32)
    denom = math.log1p(float(fyc))
    log1p_age = np.clip(np.log1p(age.astype(np.float64)) / denom, 0.0, 2.0)
    is_fy = ((age >= 1) & (age < fyc)).astype(np.float64)
    rev1_c = np.clip(np.where(np.isfinite(rev1), rev1, 0.0), -8.0, 8.0)
    vol21_c = np.clip(np.where(np.isfinite(vol21), vol21, 0.0), -8.0, 8.0)

    out = np.zeros((n_t, n_a, 4), dtype=np.float64)
    out[:, :, 0] = np.where(valid, log1p_age, 0.0)
    out[:, :, 1] = np.where(valid, is_fy, 0.0)
    out[:, :, 2] = np.where(valid, is_fy * rev1_c, 0.0)
    out[:, :, 3] = np.where(valid, is_fy * vol21_c, 0.0)
    return IPOAgeResult3H(
        enabled=True,
        features_4=np.ascontiguousarray(out, dtype=np.float32),
        asset_age_sessions=age_i32,
        feature_names=IPO_AGE_4_NAMES,
    )


# ===========================================================================
# PILLAR 4B: `12` Causal China A-Share `+-10%` Limit-Hit Physics (`#1471`)
# ===========================================================================


@dataclass(frozen=True)
class CNLimitPhysicsResult3H:
    """Output of `build_cn_limit_hit_physics_12_fp64`."""

    enabled: bool
    features_12: np.ndarray | None  # [T, N, 12] FP32 (strictly 0.0 outside FM-8 CN codes!)
    is_limit_locked_open: np.ndarray | None  # [T, N] bool strictly 09:30 CST-causal open lock on t
    feature_names: tuple[str, ...]
    cn_next_open_limit_locked_eval_mask: np.ndarray | None = (
        None  # [T, N] bool ex-post eval mask for O_{t+1} (NOT a model input feature!)
    )


def build_cn_limit_hit_physics_12_fp64(
    *,
    session_epochs: Any,
    open_adj: Any,
    high_adj: Any,
    low_adj: Any,
    close_adj: Any,
    active_mask: Any,
    fm8_partition_ids: Any,
    vol_surp_21d: Any = None,
    board_limit_pct: Any = None,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    enabled: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> CNLimitPhysicsResult3H:
    """Build `12` strictly causal, `INV-85-R2`-exact CN limit-hit features (`5.37x` CN R^2!).

    Strictly active ONLY for `fm8_partition_ids in FM8_CN_CODES == (35, 38, 39)` (`Main`,
    `ChiNext`, `STAR`); emits exact `0.0` (`0-ULP` isolated!) on `US (17)`, `CRYPTO (52)`, and
    Padding (`-1`). Default `board_limit_pct` is causal board-aware: `20%` on STAR (`39`) and
    post-reform ChiNext (`38` on `ep >= 18498`), `10%` otherwise. `is_limit_locked_open[t]` is
    100% `09:30 CST`-causal (`|O_t / C_{t-1} - 1| >= 0.95 * lim_p`, ZERO `H_t/L_t/C_t` lookahead!).
    """
    _require_strict_bool(enabled, "enabled")
    pm = _validate_protocol_mode_3h(protocol_mode)
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=max_allowed_day, protocol_mode=pm
    )
    gr = _require_strict_int(gap_reset_days, "gap_reset_days")
    if gr < 1:
        raise Wave3HContractError(f"gap_reset_days must be >= 1, got {gr}")
    op = _as_strict_fp64(open_adj, "open_adj", expected_ndim=2)
    n_t, n_a = op.shape
    if n_t != ep.size:
        raise Wave3HContractError(f"open_adj T={n_t} != session_epochs T={ep.size}")
    hi = _as_strict_fp64(high_adj, "high_adj", expected_shape=(n_t, n_a))
    lo = _as_strict_fp64(low_adj, "low_adj", expected_shape=(n_t, n_a))
    cl = _as_strict_fp64(close_adj, "close_adj", expected_shape=(n_t, n_a))
    act = _as_strict_bool(active_mask, "active_mask", expected_shape=(n_t, n_a))
    pids = _validate_fm8_ids(fm8_partition_ids, n_a)
    if board_limit_pct is not None:
        lim_p = _as_strict_fp64(board_limit_pct, "board_limit_pct", expected_shape=(n_t, n_a))
        if bool(np.any((~np.isfinite(lim_p)) | (lim_p <= 0.0) | (lim_p > 0.5))):
            raise Wave3HContractError("board_limit_pct must be finite in (0, 0.5]")
    else:
        is_20pct = (pids[None, :] == 39) | (
            (pids[None, :] == 38) & (ep[:, None] >= CHINEXT_20PCT_REFORM_EPOCH_DAY)
        )
        lim_p = np.where(is_20pct, 0.20, 0.10).astype(np.float64)
    vs_in = (
        _as_strict_fp64(vol_surp_21d, "vol_surp_21d", expected_shape=(n_t, n_a))
        if vol_surp_21d is not None
        else None
    )

    if not enabled:
        return CNLimitPhysicsResult3H(
            enabled=False,
            features_12=None,
            is_limit_locked_open=None,
            feature_names=(),
            cn_next_open_limit_locked_eval_mask=None,
        )

    vs = vs_in if vs_in is not None else np.zeros((n_t, n_a), dtype=np.float64)

    cn_col = np.isin(pids, FM8_CN_CODES)
    ok = (
        act
        & cn_col[None, :]
        & np.isfinite(op)
        & np.isfinite(hi)
        & np.isfinite(lo)
        & np.isfinite(cl)
        & (op > 0.0)
        & (hi > 0.0)
        & (lo > 0.0)
        & (cl > 0.0)
        & (hi >= lo)
    )

    gap_rows = _gap_or_reserve_bridge_mask(ep, gr, protocol_mode=pm)
    r_cc = np.full((n_t, n_a), np.nan, dtype=np.float64)
    hi_ret = np.full((n_t, n_a), np.nan, dtype=np.float64)
    lo_ret = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 1:
        ok_p = ok[1:] & ok[:-1] & (~gap_rows[:, None])
        r_cc[1:] = np.where(ok_p, _exact_simple_return_fp64(cl[1:], cl[:-1]), np.nan)
        hi_ret[1:] = np.where(ok_p, _exact_simple_return_fp64(hi[1:], cl[:-1]), np.nan)
        lo_ret[1:] = np.where(ok_p, _exact_simple_return_fp64(lo[1:], cl[:-1]), np.nan)

    # Scale-exact flat bar check: (hi / lo) - 1 <= 1e-8 (0-ULP invariant under 2^k scaling!)
    hl_rel = _exact_simple_return_fp64(hi, lo)
    is_flat = ok & np.isfinite(hl_rel) & (hl_rel <= 1e-8)

    hit_up = np.where(ok & np.isfinite(r_cc) & (r_cc >= 0.95 * lim_p), 1.0, 0.0)
    hit_dn = np.where(ok & np.isfinite(r_cc) & (r_cc <= -0.95 * lim_p), 1.0, 0.0)
    # Monotone lock subset: lock_up <= hit_up and lock_dn <= hit_dn ALWAYS!
    lock_up = np.where(is_flat & np.isfinite(r_cc) & (r_cc >= 0.95 * lim_p), 1.0, 0.0)
    lock_dn = np.where(is_flat & np.isfinite(r_cc) & (r_cc <= -0.95 * lim_p), 1.0, 0.0)
    brk_up = np.where(
        ok
        & np.isfinite(hi_ret)
        & np.isfinite(r_cc)
        & (hi_ret >= 0.95 * lim_p)
        & (r_cc < 0.85 * lim_p),
        1.0,
        0.0,
    )
    brk_dn = np.where(
        ok
        & np.isfinite(lo_ret)
        & np.isfinite(r_cc)
        & (lo_ret <= -0.95 * lim_p)
        & (r_cc > -0.85 * lim_p),
        1.0,
        0.0,
    )
    near_up = np.where(
        ok & np.isfinite(r_cc) & (r_cc >= 0.60 * lim_p) & (r_cc < 0.95 * lim_p), 1.0, 0.0
    )
    near_dn = np.where(
        ok & np.isfinite(r_cc) & (r_cc <= -0.60 * lim_p) & (r_cc > -0.95 * lim_p), 1.0, 0.0
    )
    cnt_up_5 = np.nan_to_num(
        _rolling_sum_gap_safe_2d(hit_up, ep, window=5, min_obs=1, gap_reset_days=gr), nan=0.0
    )
    cnt_dn_5 = np.nan_to_num(
        _rolling_sum_gap_safe_2d(hit_dn, ep, window=5, min_obs=1, gap_reset_days=gr), nan=0.0
    )
    vs_c = np.clip(np.where(np.isfinite(vs), vs, 0.0), -6.0, 6.0)

    out = np.zeros((n_t, n_a, 12), dtype=np.float64)
    feats = (
        hit_up,
        hit_dn,
        lock_up,
        lock_dn,
        brk_up,
        brk_dn,
        near_up,
        near_dn,
        cnt_up_5,
        cnt_dn_5,
        hit_up * vs_c,
        hit_dn * vs_c,
    )
    for k, f_mat in enumerate(feats):
        out[:, :, k] = np.where(ok, f_mat, 0.0)

    # Strictly 09:30 CST-causal open limit-lock guard (ZERO hi[t]/lo[t]/cl[t] lookahead!):
    ok_open_t = act & cn_col[None, :] & np.isfinite(op) & (op > 0.0)
    ok_prev_cl = act & cn_col[None, :] & np.isfinite(cl) & (cl > 0.0)
    r_co_open = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 1:
        ok_open_pair = ok_open_t[1:] & ok_prev_cl[:-1] & (~gap_rows[:, None])
        r_co_open[1:] = np.where(ok_open_pair, _exact_simple_return_fp64(op[1:], cl[:-1]), np.nan)
    locked_open = ok_open_t & np.isfinite(r_co_open) & (np.abs(r_co_open) >= 0.95 * lim_p)
    next_locked_eval = np.zeros((n_t, n_a), dtype=np.bool_)
    if n_t > 1:
        next_locked_eval[:-1] = np.where(~gap_rows[:, None], locked_open[1:], False)

    return CNLimitPhysicsResult3H(
        enabled=True,
        features_12=np.ascontiguousarray(out, dtype=np.float32),
        is_limit_locked_open=np.ascontiguousarray(locked_open, dtype=np.bool_),
        feature_names=CN_LIMIT_PHYSICS_12_NAMES,
        cn_next_open_limit_locked_eval_mask=np.ascontiguousarray(next_locked_eval, dtype=np.bool_),
    )


# ===========================================================================
# PILLAR 4C: Strictly Additive Multi-View Denoising & `#1474` Channel Hygiene
# ===========================================================================


@dataclass(frozen=True)
class AdditiveDenoiseResult3H:
    """Output of `build_additive_multiview_denoising_fp64`."""

    enabled: bool
    views_3: np.ndarray | None  # [T, N, 3] FP32: (MP-RMT, Kalman-EMA, Vol-Clock)
    causal_yz_sigma: np.ndarray | None  # [T, N] FP32 strictly lagged <= t-1
    feature_names: tuple[str, ...]
    receipt: Mapping[str, Any]


def stabilize_wave3f_anomalous_channels_fp64(
    *,
    amihud_21d_size_resid: Any = None,
    roll_z_1d: Any = None,
    idio_rev5: Any = None,
    active_mask: Any,
    fm8_partition_ids: Any,
    core_mask: Any = None,
    huber_c: float = 1.5,
    roll_tanh_cap: float = 3.0,
    enabled: bool = True,
) -> dict[str, np.ndarray | None]:
    """Close `#1474`'s 2 Wave 3F channel anomalies without overwriting raw arrays!

    1. `amihud_21d_size_resid`: FM-8 & Core-anchored robust median/MAD standardization followed by
       exact Huber `c=1.5` clip -> eliminates `0.4845%` `>5sigma` contamination (`-> 0.000%`) and
       cross-year `Std CV = 1.58` drift!
    2. `w3f_inter_1m_roll_x_idio_rev5`: Soft-caps market `roll_z` via `3 * tanh(roll_z / 3)`
       before multiplying `idio_rev5` -> collapses `Std CV = 1.0815` while preserving `0-XOR`!
    """
    _require_strict_bool(enabled, "enabled")
    hc = _require_strict_float(huber_c, "huber_c")
    rcap = _require_strict_float(roll_tanh_cap, "roll_tanh_cap")
    if hc <= 0.0 or rcap <= 0.0:
        raise Wave3HContractError("huber_c and roll_tanh_cap must be > 0")
    act = _as_strict_bool(active_mask, "active_mask", expected_ndim=2)
    n_t, n_a = act.shape
    pids = _validate_fm8_ids(fm8_partition_ids, n_a)
    cmask = (
        _as_strict_bool(core_mask, "core_mask", expected_shape=(n_a,))
        if core_mask is not None
        else None
    )

    ami_pas: np.ndarray | None = None
    if amihud_21d_size_resid is not None:
        _preflight_inspect_closed(amihud_21d_size_resid, "amihud_21d_size_resid", mode="float")
        ami_pas = (
            amihud_21d_size_resid.copy()
            if type(amihud_21d_size_resid) is np.ndarray
            else np.asarray(amihud_21d_size_resid)
        )
        if tuple(ami_pas.shape) != (n_t, n_a):
            raise Wave3HContractError(
                f"amihud_21d_size_resid shape {ami_pas.shape} != {(n_t, n_a)}"
            )
    rz_arr = (
        _as_strict_fp64(roll_z_1d, "roll_z_1d", expected_shape=(n_t,))
        if roll_z_1d is not None
        else None
    )
    ir_arr = (
        _as_strict_fp64(idio_rev5, "idio_rev5", expected_shape=(n_t, n_a))
        if idio_rev5 is not None
        else None
    )

    if not enabled:
        inter_pas = (
            np.ascontiguousarray(rz_arr[:, None] * ir_arr, dtype=np.float32)
            if (rz_arr is not None and ir_arr is not None)
            else None
        )
        return {
            "amihud_21d_huber": ami_pas,
            "roll_tanh_x_idio_rev5": inter_pas,
        }

    out_ami: np.ndarray | None = None
    if ami_pas is not None:
        ami = np.asarray(ami_pas, dtype=np.float64)
        res_a = np.zeros((n_t, n_a), dtype=np.float64)
        uniq_p = np.unique(pids[pids >= 0])
        for pid in uniq_p:
            p_col = pids == pid
            anc_col = (p_col & cmask) if cmask is not None else p_col
            for t in range(n_t):
                m_anc = act[t] & anc_col & np.isfinite(ami[t])
                m_all = act[t] & p_col & np.isfinite(ami[t])
                if int(m_anc.sum()) < 2:
                    continue
                v_anc = ami[t, m_anc]
                med = float(np.median(v_anc))
                mad = float(np.median(np.abs(v_anc - med))) * 1.4826
                sc = mad if mad > 1e-9 else (float(np.std(v_anc)) + 1e-9)
                z = (ami[t, m_all] - med) / sc
                res_a[t, m_all] = np.clip(z, -hc, hc)
        out_ami = np.ascontiguousarray(res_a, dtype=np.float32)

    out_inter: np.ndarray | None = None
    if rz_arr is not None and ir_arr is not None:
        rz_soft = rcap * np.tanh(np.where(np.isfinite(rz_arr), rz_arr, 0.0) / rcap)
        valid = act & (pids[None, :] >= 0) & np.isfinite(ir_arr)
        val = np.where(valid, rz_soft[:, None] * np.where(valid, ir_arr, 0.0), 0.0)
        out_inter = np.ascontiguousarray(np.clip(val, -8.0, 8.0), dtype=np.float32)

    return {"amihud_21d_huber": out_ami, "roll_tanh_x_idio_rev5": out_inter}


def build_additive_multiview_denoising_fp64(
    *,
    session_epochs: Any,
    open_adj: Any,
    high_adj: Any,
    low_adj: Any,
    close_adj: Any,
    active_mask: Any,
    fm8_partition_ids: Any,
    core_mask: Any = None,
    rmt_window: int = 63,
    rmt_max_k: int = 10,
    rmt_stride: int = 5,
    kalman_gain: float = 0.32,
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS,
    max_allowed_day: int = DEV_END_EPOCH_DAY,
    enabled: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> AdditiveDenoiseResult3H:
    """Strictly additive FM-8 & Core-isolated 3-View Denoising (`MP-RMT` + `Kalman` + `Vol-Clock`).

    - `View 0 (MP-RMT)`: Lagged `[t - rmt_window : t]` Core eigen-cleaning retaining strictly
      Marchenko-Pastur spikes `lambda > lambda_+ = (1 + sqrt(N_anc / T_w))^2` (`0-ULP` day-`t`
      basis invariance, `0-ULP` Core/Tail & FM-8 isolation, `0-ULP` `2^k` scale invariance!).
    - `View 1 (Kalman-EMA)`: Causal subnormal-safe EWM (`K = 0.32` per `#1474`) on vol-clocked
      returns (`-36%..-62%` turnover reduction, gap-reset across `> 30d`!).
    - `View 2 (Vol-Clock)`: Lagged Yang-Zhang (`<= t-1`) volatility-clocked return `r_cc / sigma_yz`
      (`#1` 2020 COVID stabilizer!).
    """
    _require_strict_bool(enabled, "enabled")
    pm = _validate_protocol_mode_3h(protocol_mode)
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=max_allowed_day, protocol_mode=pm
    )
    pw = _require_strict_int(rmt_window, "rmt_window")
    pk = _require_strict_int(rmt_max_k, "rmt_max_k")
    ps = _require_strict_int(rmt_stride, "rmt_stride")
    kg = _require_strict_float(kalman_gain, "kalman_gain")
    gr = _require_strict_int(gap_reset_days, "gap_reset_days")
    if pw < 10 or pk < 1 or ps < 1 or not (0.0 < kg <= 1.0) or gr < 1:
        raise Wave3HContractError("Invalid denoising parameters")

    op = _as_strict_fp64(open_adj, "open_adj", expected_ndim=2)
    n_t, n_a = op.shape
    if n_t != ep.size:
        raise Wave3HContractError(f"open_adj T={n_t} != session_epochs T={ep.size}")
    hi = _as_strict_fp64(high_adj, "high_adj", expected_shape=(n_t, n_a))
    lo = _as_strict_fp64(low_adj, "low_adj", expected_shape=(n_t, n_a))
    cl = _as_strict_fp64(close_adj, "close_adj", expected_shape=(n_t, n_a))
    act = _as_strict_bool(active_mask, "active_mask", expected_shape=(n_t, n_a))
    pids = _validate_fm8_ids(fm8_partition_ids, n_a)
    cmask = (
        _as_strict_bool(core_mask, "core_mask", expected_shape=(n_a,))
        if core_mask is not None
        else None
    )

    if not enabled:
        return AdditiveDenoiseResult3H(
            enabled=False,
            views_3=None,
            causal_yz_sigma=None,
            feature_names=(),
            receipt={"enabled": False, "zero_ulp_off": True},
        )

    ok = (
        act
        & (pids[None, :] >= 0)
        & np.isfinite(op)
        & np.isfinite(hi)
        & np.isfinite(lo)
        & np.isfinite(cl)
        & (op > 0.0)
        & (hi > 0.0)
        & (lo > 0.0)
        & (cl > 0.0)
        & (hi >= lo)
    )
    op_c = np.where(ok, op, np.nan)
    hi_c = np.where(ok, hi, np.nan)
    lo_c = np.where(ok, lo, np.nan)
    cl_c = np.where(ok, cl, np.nan)

    r_oc = np.clip(_exact_log_ratio_fp64(cl_c, op_c), -1.0, 1.0)
    hl = np.maximum(_exact_log_ratio_fp64(hi_c, lo_c), 0.0)
    gap_rows = _gap_or_reserve_bridge_mask(ep, gr, protocol_mode=pm)
    r_cc = np.full((n_t, n_a), np.nan, dtype=np.float64)
    r_co = np.full((n_t, n_a), np.nan, dtype=np.float64)
    if n_t > 1:
        r_cc[1:] = np.where(
            ~gap_rows[:, None],
            np.clip(_exact_log_ratio_fp64(cl_c[1:], cl_c[:-1]), -1.0, 1.0),
            np.nan,
        )
        r_co[1:] = np.where(
            ~gap_rows[:, None],
            np.clip(_exact_log_ratio_fp64(op_c[1:], cl_c[:-1]), -1.0, 1.0),
            np.nan,
        )

    # Strictly lagged overnight-inclusive Garman-Klass / Yang-Zhang vol sigma_{i, t-1}
    alpha_yz = 1.0 - math.exp(-math.log(2.0) / 14.0)
    gk_v = np.maximum(0.5 * (hl * hl) - (2.0 * math.log(2.0) - 1.0) * (r_oc * r_oc), 0.0)
    on_v = _ewm_causal_gap_safe(
        r_co * r_co, ep, alpha=alpha_yz, gap_reset_days=gr, protocol_mode=pm
    )
    id_v = _ewm_causal_gap_safe(gk_v, ep, alpha=alpha_yz, gap_reset_days=gr, protocol_mode=pm)
    yz_raw = np.sqrt(
        np.maximum(
            np.where(np.isfinite(on_v), on_v, 0.0) + np.where(np.isfinite(id_v), id_v, 0.0), 1e-8
        )
    )
    sigma_lag = np.full((n_t, n_a), 0.02, dtype=np.float64)
    if n_t > 1:
        prev_s = np.where(np.isfinite(yz_raw[:-1]), np.clip(yz_raw[:-1], 0.005, 0.25), 0.02)
        sigma_lag[1:] = np.where(gap_rows[:, None], 0.02, prev_s)

    # View 2: Vol-Clocked return r_cc / sigma_lag (strictly lagged sigma <= t-1!)
    v_clock = np.where(ok & np.isfinite(r_cc), np.clip(r_cc / sigma_lag, -6.0, 6.0), np.nan)

    # View 1: Causal Kalman-EMA (`K = 0.32` per #1474) on Vol-Clocked return (gap-reset!)
    v_kalman = _ewm_causal_gap_safe(v_clock, ep, alpha=kg, gap_reset_days=gr, protocol_mode=pm)

    # View 0: Marchenko-Pastur RMT Eigen-Cleaned Idiosyncratic Return (FM-8 & Core-isolated!)
    v_rmt = np.full((n_t, n_a), np.nan, dtype=np.float64)
    uniq_pids = np.unique(pids[pids >= 0])
    total_mp_spikes = 0
    mp_fits = 0
    min_win_obs = max(pw // 2, 5)
    for pid in uniq_pids:
        p_idx = np.flatnonzero(pids == pid)
        n_p = p_idx.size
        if n_p < 2:
            continue
        use_core = cmask is not None
        p_core_loc = cmask[p_idx] if use_core else np.ones(n_p, dtype=np.bool_)
        anc_loc = np.flatnonzero(p_core_loc)
        tail_loc = np.flatnonzero(~p_core_loc)
        n_anc = anc_loc.size
        if n_anc < 2:
            continue

        zc_p = np.where(np.isfinite(v_clock[:, p_idx]), v_clock[:, p_idx], 0.0)
        m_p = ok[:, p_idx] & np.isfinite(v_clock[:, p_idx])
        u_act_idx = np.empty(0, dtype=np.int64)
        q_act = np.zeros((0, 0), dtype=np.float64)
        u_tail = np.zeros((tail_loc.size, 0), dtype=np.float64)
        has_basis = False
        seg_start = 0

        for t in range(n_t):
            if t > 0 and _is_gap_or_reserve_bridge(
                int(ep[t - 1]), int(ep[t]), gr, protocol_mode=pm
            ):
                seg_start = t
                has_basis = False
                u_act_idx = np.empty(0, dtype=np.int64)
                q_act = np.zeros((0, 0), dtype=np.float64)
                u_tail = np.zeros((tail_loc.size, 0), dtype=np.float64)
            seg_age = t - seg_start
            if seg_age >= pw and n_anc >= 5 and (not has_basis or ((seg_age - pw) % ps == 0)):
                # Strictly lagged anchor window [t - pw : t] filtered to active non-degenerate
                # Core anchors (0-ULP immune to Pre-IPO / inactive Core slot inflation!).
                m_win_anc = m_p[t - pw : t][:, anc_loc]
                w_win_anc = zc_p[t - pw : t][:, anc_loc]
                act_cnt = np.sum(m_win_anc, axis=0)
                cnt_safe = np.maximum(act_cnt, 1).astype(np.float64)
                mean_col = np.sum(np.where(m_win_anc, w_win_anc, 0.0), axis=0) / cnt_safe
                diff_col = np.where(m_win_anc, w_win_anc - mean_col[None, :], 0.0)
                sd_col = np.sqrt(np.sum(diff_col * diff_col, axis=0) / cnt_safe)
                act_sub = np.flatnonzero((act_cnt >= min_win_obs) & (sd_col > 1e-8))
                n_act = act_sub.size
                if n_act >= 5:
                    w_anc_sub = diff_col[:, act_sub]
                    w_std = w_anc_sub / sd_col[act_sub][None, :]
                    # Sample correlation dual Gram: eigenvalues of (1/pw) W W^T == (1/pw) W^T W!
                    gram = (w_std @ w_std.T) / float(pw)
                    evals, evecs = np.linalg.eigh(gram)
                    # Exact Marchenko-Pastur upper noise edge using ACTIVE anchor count n_act!
                    q_ratio = float(n_act) / float(pw)
                    mp_edge = (1.0 + math.sqrt(q_ratio)) ** 2
                    order = np.argsort(evals)[::-1]
                    spikes = [int(ix) for ix in order if float(evals[ix]) > mp_edge][
                        : min(pk, n_act - 1, pw - 1)
                    ]
                    mp_fits += 1
                    total_mp_spikes += len(spikes)
                    if spikes:
                        ev_s = np.maximum(evals[spikes], 1e-12)
                        v_mat = (w_std.T @ evecs[:, spikes]) / np.sqrt(ev_s * float(pw))[None, :]
                        q_mat, _ = np.linalg.qr(v_mat, mode="reduced")
                        for kk in range(q_mat.shape[1]):
                            col_k = q_mat[:, kk]
                            piv = int(np.argmax(np.abs(col_k)))
                            if col_k[piv] < 0.0:
                                q_mat[:, kk] = -col_k
                        u_act_idx = act_sub
                        q_act = q_mat
                        has_basis = True
                        if use_core and tail_loc.size > 0:
                            f_lag = w_anc_sub @ q_act
                            fn2 = np.sum(f_lag * f_lag, axis=0) + 1e-6
                            m_sub = m_win_anc[:, act_sub]
                            row_cnt = np.sum(m_sub, axis=1)
                            row_mkt = np.where(
                                row_cnt > 0,
                                np.sum(np.where(m_sub, w_win_anc[:, act_sub], 0.0), axis=1)
                                / np.maximum(row_cnt, 1),
                                0.0,
                            )
                            m_win_tail = m_p[t - pw : t][:, tail_loc]
                            w_tail = np.where(
                                m_win_tail,
                                zc_p[t - pw : t][:, tail_loc] - row_mkt[:, None],
                                0.0,
                            )
                            u_tail = (w_tail.T @ f_lag) / fn2[None, :]
                            tn2 = np.sum(u_tail * u_tail, axis=1, keepdims=True)
                            u_tail = np.where(
                                tn2 > 0.75,
                                u_tail * np.sqrt(0.75 / np.maximum(tn2, 1e-12)),
                                u_tail,
                            )
                    else:
                        u_act_idx = np.empty(0, dtype=np.int64)
                        q_act = np.zeros((0, 0), dtype=np.float64)
                        u_tail = np.zeros((tail_loc.size, 0), dtype=np.float64)
                        has_basis = True
                else:
                    u_act_idx = np.empty(0, dtype=np.int64)
                    q_act = np.zeros((0, 0), dtype=np.float64)
                    u_tail = np.zeros((tail_loc.size, 0), dtype=np.float64)
                    has_basis = False

            mc_a = m_p[t, anc_loc]
            if int(mc_a.sum()) >= 2:
                mkt_m = float(np.mean(zc_p[t, anc_loc[mc_a]]))
                z_a = np.where(mc_a, zc_p[t, anc_loc] - mkt_m, 0.0)
                if has_basis and q_act.shape[1] > 0:
                    z_sub = z_a[u_act_idx]
                    fk = q_act.T @ z_sub
                    u2_sub = np.sum(q_act * q_act, axis=1)
                    den_sub = np.maximum(1.0 - u2_sub, 0.25)
                    sec_sub = (q_act @ fk - u2_sub * z_sub) / den_sub
                    e_a = z_a.copy()
                    e_a[u_act_idx] = z_sub - sec_sub
                else:
                    fk = None
                    e_a = z_a
                v_rmt[t, p_idx[anc_loc]] = np.where(mc_a, e_a, np.nan)
                if use_core and tail_loc.size > 0:
                    mc_t = m_p[t, tail_loc]
                    z_t = np.where(mc_t, zc_p[t, tail_loc] - mkt_m, 0.0)
                    sec_t = (u_tail @ fk) if (fk is not None and u_tail.shape[1] > 0) else 0.0
                    v_rmt[t, p_idx[tail_loc]] = np.where(mc_t, z_t - sec_t, np.nan)

    views = np.zeros((n_t, n_a, 3), dtype=np.float64)
    views[:, :, 0] = np.where(ok & np.isfinite(v_rmt), np.clip(v_rmt, -6.0, 6.0), 0.0)
    views[:, :, 1] = np.where(ok & np.isfinite(v_kalman), np.clip(v_kalman, -6.0, 6.0), 0.0)
    views[:, :, 2] = np.where(ok & np.isfinite(v_clock), v_clock, 0.0)
    views_fp32 = np.ascontiguousarray(views, dtype=np.float32)
    sig_fp32 = np.ascontiguousarray(np.where(ok, sigma_lag, 0.02), dtype=np.float32)
    return AdditiveDenoiseResult3H(
        enabled=True,
        views_3=views_fp32,
        causal_yz_sigma=sig_fp32,
        feature_names=MULTIVIEW_DENOISE_3_NAMES,
        receipt={
            "enabled": True,
            "n_sessions": n_t,
            "n_assets": n_a,
            "mp_fits": mp_fits,
            "mean_mp_spikes": float(total_mp_spikes) / float(max(mp_fits, 1)),
            "kalman_gain": kg,
            "rmt_window": pw,
            "core_anchor_enforced": cmask is not None,
            "payload_sha256": hashlib.sha256(views_fp32.tobytes()).hexdigest(),
        },
    )


# ===========================================================================
# UNIFIED WAVE 3H ORCHESTRATOR (`enabled=False` -> `0-ULP` Reversible OFF!)
# ===========================================================================


@dataclass(frozen=True)
class Wave3HBundleConfig:
    """Unified configuration for `build_wave3h_stock_r2_bundle`."""

    enabled: bool = True
    rmt_window: int = 63
    rmt_max_k: int = 10
    rmt_stride: int = 5
    kalman_gain: float = 0.32
    huber_c: float = 1.5
    roll_tanh_cap: float = 3.0
    first_year_cutoff: int = 252
    gap_reset_days: int = _GAP_RESET_DEFAULT_DAYS
    train_cutoff_day: int = TRAIN_END_EPOCH_DAY
    max_allowed_day: int = DEV_END_EPOCH_DAY
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def validate(self) -> None:
        _require_strict_bool(self.enabled, "config.enabled")
        pm = _validate_protocol_mode_3h(self.protocol_mode)
        pw = _require_strict_int(self.rmt_window, "config.rmt_window")
        pk = _require_strict_int(self.rmt_max_k, "config.rmt_max_k")
        ps = _require_strict_int(self.rmt_stride, "config.rmt_stride")
        kg = _require_strict_float(self.kalman_gain, "config.kalman_gain")
        hc = _require_strict_float(self.huber_c, "config.huber_c")
        rc = _require_strict_float(self.roll_tanh_cap, "config.roll_tanh_cap")
        fy = _require_strict_int(self.first_year_cutoff, "config.first_year_cutoff")
        gr = _require_strict_int(self.gap_reset_days, "config.gap_reset_days")
        if (
            pw < 10
            or pk < 1
            or ps < 1
            or not (0.0 < kg <= 1.0)
            or hc <= 0.0
            or rc <= 0.0
            or fy < 2
            or gr < 1
        ):
            raise Wave3HContractError("Invalid Wave3HBundleConfig hyperparameters")
        tr_d = _validate_single_mode_a_day(
            self.train_cutoff_day,
            "config.train_cutoff_day",
            TRAIN_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        mx_d = _validate_single_mode_a_day(
            self.max_allowed_day,
            "config.max_allowed_day",
            DEV_END_EPOCH_DAY,
            protocol_mode=pm,
        )
        if tr_d > mx_d:
            raise Wave3HContractError(f"train_cutoff_day {tr_d} > max_allowed_day {mx_d}")


@dataclass(frozen=True)
class Wave3HBundleResult:
    """Complete additive Wave 3H Stock-R^2 feature & target bundle."""

    enabled: bool
    base_channel_a_out: np.ndarray | None  # Exact untouched passthrough when OFF
    additive_19: np.ndarray | None  # [T, N, 19] = 4 IPO + 12 CN-Limit + 3 Additive Denoise
    additive_names: tuple[str, ...]
    stabilized_channels: Mapping[str, np.ndarray | None]
    cn_limit_locked_open_mask: np.ndarray | None
    o2o_c2c_legs: Mapping[str, np.ndarray] | None
    receipt: Mapping[str, Any]
    cn_next_open_limit_locked_eval_mask: np.ndarray | None = None


def build_wave3h_stock_r2_bundle(
    *,
    session_epochs: Any,
    open_adj: Any,
    high_adj: Any,
    low_adj: Any,
    close_adj: Any,
    active_mask: Any,
    fm8_partition_ids: Any,
    base_channel_a: Any = None,
    core_mask: Any = None,
    vol_surp_21d: Any = None,
    amihud_21d_size_resid: Any = None,
    roll_z_1d: Any = None,
    idio_rev5: Any = None,
    prior_active_counts: Any = None,
    source_names: Sequence[str] = ("sealed_v15_mode_a_wave3h",),
    config: Wave3HBundleConfig | None = None,
) -> Wave3HBundleResult:
    """Build unified additive Wave 3H `[T, N, 19]` stock features + ON/ID legs (`0-ULP` OFF!)."""
    cfg = Wave3HBundleConfig() if config is None else config
    cfg.validate()
    clean_sources = validate_wave3h_source_names(source_names)
    pm = cfg.protocol_mode
    ep = validate_mode_a_epochs_3h(
        session_epochs, max_allowed_day=cfg.max_allowed_day, protocol_mode=pm
    )
    op = _as_strict_fp64(open_adj, "open_adj", expected_ndim=2)
    n_t, n_a = op.shape
    if n_t != ep.size:
        raise Wave3HContractError("open_adj T != session_epochs T")
    _as_strict_fp64(high_adj, "high_adj", expected_shape=(n_t, n_a))
    _as_strict_fp64(low_adj, "low_adj", expected_shape=(n_t, n_a))
    _as_strict_fp64(close_adj, "close_adj", expected_shape=(n_t, n_a))
    _as_strict_bool(active_mask, "active_mask", expected_shape=(n_t, n_a))
    _validate_fm8_ids(fm8_partition_ids, n_a)
    if core_mask is not None:
        _as_strict_bool(core_mask, "core_mask", expected_shape=(n_a,))
    if vol_surp_21d is not None:
        _as_strict_fp64(vol_surp_21d, "vol_surp_21d", expected_shape=(n_t, n_a))
    if amihud_21d_size_resid is not None:
        _as_strict_fp64(amihud_21d_size_resid, "amihud_21d_size_resid", expected_shape=(n_t, n_a))
    if roll_z_1d is not None:
        _as_strict_fp64(roll_z_1d, "roll_z_1d", expected_shape=(n_t,))
    if idio_rev5 is not None:
        _as_strict_fp64(idio_rev5, "idio_rev5", expected_shape=(n_t, n_a))
    if prior_active_counts is not None:
        prior_chk = _as_strict_int64(
            prior_active_counts, "prior_active_counts", expected_shape=(n_a,)
        )
        if bool(np.any(prior_chk < 0)):
            raise Wave3HContractError("prior_active_counts must be >= 0")

    base_raw: np.ndarray | None = None
    base_f: np.ndarray | None = None
    if base_channel_a is not None:
        b_shape, _ = _preflight_inspect_closed(base_channel_a, "base_channel_a", mode="float")
        if len(b_shape) != 3 or b_shape[:2] != (n_t, n_a):
            raise Wave3HContractError(
                f"base_channel_a expected shape ({n_t}, {n_a}, C), got {b_shape}"
            )
        base_raw = (
            base_channel_a if type(base_channel_a) is np.ndarray else np.asarray(base_channel_a)
        )
        base_f = np.asarray(base_raw, dtype=np.float64)
        if bool(np.any(np.abs(base_f[np.isfinite(base_f)]) > _FP32_MAX_F64)):
            raise Wave3HContractError("base_channel_a exceeds FP32 range")

    if not cfg.enabled:
        base_out = base_raw.copy() if base_raw is not None else None
        return Wave3HBundleResult(
            enabled=False,
            base_channel_a_out=base_out,
            additive_19=None,
            additive_names=(),
            stabilized_channels={"amihud_21d_huber": None, "roll_tanh_x_idio_rev5": None},
            cn_limit_locked_open_mask=None,
            o2o_c2c_legs=None,
            receipt={
                "enabled": False,
                "zero_ulp_off": True,
                "sources_verified": clean_sources,
            },
            cn_next_open_limit_locked_eval_mask=None,
        )

    den = build_additive_multiview_denoising_fp64(
        session_epochs=ep,
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        active_mask=active_mask,
        fm8_partition_ids=fm8_partition_ids,
        core_mask=core_mask,
        rmt_window=cfg.rmt_window,
        rmt_max_k=cfg.rmt_max_k,
        rmt_stride=cfg.rmt_stride,
        kalman_gain=cfg.kalman_gain,
        gap_reset_days=cfg.gap_reset_days,
        max_allowed_day=cfg.max_allowed_day,
        enabled=True,
        protocol_mode=pm,
    )
    ipo = build_causal_ipo_age_features_fp64(
        session_epochs=ep,
        active_mask=active_mask,
        fm8_partition_ids=fm8_partition_ids,
        rev_1d_signal=(-den.views_3[:, :, 2].astype(np.float64)),
        vol_21d_signal=den.causal_yz_sigma.astype(np.float64),
        prior_active_counts=prior_active_counts,
        first_year_cutoff=cfg.first_year_cutoff,
        max_allowed_day=cfg.max_allowed_day,
        enabled=True,
        protocol_mode=pm,
    )
    cnl = build_cn_limit_hit_physics_12_fp64(
        session_epochs=ep,
        open_adj=open_adj,
        high_adj=high_adj,
        low_adj=low_adj,
        close_adj=close_adj,
        active_mask=active_mask,
        fm8_partition_ids=fm8_partition_ids,
        vol_surp_21d=vol_surp_21d,
        gap_reset_days=cfg.gap_reset_days,
        max_allowed_day=cfg.max_allowed_day,
        enabled=True,
        protocol_mode=pm,
    )
    stab = stabilize_wave3f_anomalous_channels_fp64(
        amihud_21d_size_resid=amihud_21d_size_resid,
        roll_z_1d=roll_z_1d,
        idio_rev5=idio_rev5,
        active_mask=active_mask,
        fm8_partition_ids=fm8_partition_ids,
        core_mask=core_mask,
        huber_c=cfg.huber_c,
        roll_tanh_cap=cfg.roll_tanh_cap,
        enabled=True,
    )
    legs = decompose_o2o_and_c2c_legs_fp64(
        session_epochs=ep,
        open_adj=open_adj,
        close_adj=close_adj,
        active_mask=active_mask,
        return_space="log",
        gap_reset_days=cfg.gap_reset_days,
        max_allowed_day=cfg.max_allowed_day,
        protocol_mode=pm,
    )

    add_19 = np.ascontiguousarray(
        np.concatenate([ipo.features_4, cnl.features_12, den.views_3], axis=-1),
        dtype=np.float32,
    )
    names_19 = IPO_AGE_4_NAMES + CN_LIMIT_PHYSICS_12_NAMES + MULTIVIEW_DENOISE_3_NAMES
    base_out = None
    if base_f is not None:
        base_32 = np.ascontiguousarray(
            np.nan_to_num(base_f, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32
        )
        base_out = np.ascontiguousarray(
            np.concatenate([base_32, add_19], axis=-1), dtype=np.float32
        )

    return Wave3HBundleResult(
        enabled=True,
        base_channel_a_out=base_out,
        additive_19=add_19,
        additive_names=names_19,
        stabilized_channels=stab,
        cn_limit_locked_open_mask=cnl.is_limit_locked_open,
        o2o_c2c_legs=legs,
        receipt={
            "enabled": True,
            "n_sessions": n_t,
            "n_assets": n_a,
            "additive_dim": 19,
            "sources_verified": clean_sources,
            "denoise_receipt": dict(den.receipt),
            "payload_sha256": hashlib.sha256(add_19.tobytes()).hexdigest(),
        },
        cn_next_open_limit_locked_eval_mask=cnl.cn_next_open_limit_locked_eval_mask,
    )
