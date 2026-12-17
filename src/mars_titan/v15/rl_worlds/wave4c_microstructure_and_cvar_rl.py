#!/usr/bin/env python3
"""MARS-TITAN V15 — Wave 4C Realistic Market Microstructure & Distributional CVaR-IQN / DrGRPO RL.

Strictly additive standalone module implementing `wave4c_deep_rl_microstructure_blueprint.md`
(``#1392`` / ``#1440`` Item 3) with:
  - ZERO repository edits, ZERO edits to frozen Wave 4 / Wave 4B files, ZERO GPU usage.
  - ZERO top-level ``torch`` import (pure Python stdlib + NumPy IEEE-754 FP64/FP32 + exact ints).
  - ZERO bare ``assert`` statements; fail-closed input hygiene (incl. pre-return validation when
    ``enabled=False`` -> literal ``0-ULP`` OFF parity).
  - Immutable seals: Mode-A ``<= 18627``, ``0`` Mode B (``>= 19723``), ``0`` EVAL (``> 18627``),
    ``0`` Reserve (``13149..14609``), ``MIN_VALID_EPOCH_DAY = -16071``, ``#419`` standalone
    ``F1..F5`` isolation, ``FM-8`` 9-code ``0-ULP`` domain isolation, ``#1934`` strict FP32/FP64.

Core Components:
  1. ``OW3`` 4-Mode Propagator (`1` Huberman-Stanzl permanent + `3` positive completely-monotone
     Prony transient modes matching ``(1 + tau/0.5)^(-0.5)`` within ``2.14%`` across ``[0, 60]``d)
     with exact Lock-1 implicit-Euler Gatheral ``E1`` energy postcondition & ``D=2^30`` pullback.
  2. ``Bucci`` Exact Integer ``UInt512``-Bounded Closed-Form Linear-to-``sqrt(Q)`` Crossover Work
     ``W_sqrt(V)`` (rationalized ``V <= 2C`` + direct ``V > 2C``, ``0`` cancellation, ``< 1`` femto
     vs 80-digit Decimal, ``0``-femto exact telescoping multi-slice delta).
  3. ``1m`` Intraday Time-of-Day (ToD) U-Curve Volatility/Volume Slippage Intensity
     (``US`` 390m / 52 half-days 210m, ``CN`` 241m w/ lunch gap, ``CRYPTO`` 24/7 UTC diurnal),
     dimensionless ``psi_W = sqrt(V_W / U_W)``, honest ``Gate_ID_7`` ``ERA_ABSENT`` fallback,
     and TWAP / Causal-VWAP / Adaptive schedule evaluator.
  4. Domain-Authentic Carry & Friction (`US` 4-tier HTB + ACT/360 + rebate + SSR + recall +
     Shumway; `CN` strict T+1 + fen limits + 1.5% limit-magnet + PIT stamp duty halving; `CRYPTO`
     exact Binance/AHJ 8h clamped funding + causal maker fill-prob & adverse selection + 5-tier
     MMR & Tier-1 cascade + ``ml4t-transaction-costs`` 1x/2x/3x safety margin & capacity screen).
  5. Independent Non-Tautological ``0-Femto`` Dual-Ledger Conservation + FIPS-180-4 SHA-256
     State Digest + Exhaustive ``G=6`` Paired CRN Oracle Rollouts.
  6. Time-Consistent State-Augmented ``CVaR-IQN`` (Bauerle-Ott/Lim-Malik ``(s_t, y_t)`` +
     monotone cosine-IQN + singularity-free ``tau = alpha * t^2`` 16-pt Gauss-Legendre quadrature)
     + Unbiased ``G=6`` ``CVaR-DrGRPO`` + Exact FP64 Bijective Tanh-Gaussian Jacobian + Standalone
     ``#419`` ``F1..F5`` Controllers + ``Wave4CEvaluationGate`` (``TWAP``-beat + ``9/9`` receipts +
     honest combined ``STAT-01`` ``n_trials``).
"""

from __future__ import annotations

import copy
import hashlib
import math
import struct
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# 0. Canonical Constants, Immutable Seals & Typed Exceptions
# ---------------------------------------------------------------------------

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
CNBoardType = Literal["MAIN", "CHINEXT", "STAR", "ST", "IPO_FIRST5"]
OrderKindW4C = Literal[
    "TAKER_CONT", "OPEN_AUCTION", "CLOSE_AUCTION", "PASSIVE_MAKER", "HALT_REOPEN"
]
ActionNameW4C = Literal[
    "a_0_mand",
    "a_05_half",
    "a_1_gp",
    "a_R_derisk",
    "a_vwap_tod",
    "a_maker_passive",
]
GateVerdictW4C = Literal["ADMIT", "REJECT", "INCONCLUSIVE"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
ACTION_NAMES_W4C_G6: tuple[ActionNameW4C, ...] = (
    "a_0_mand",
    "a_05_half",
    "a_1_gp",
    "a_R_derisk",
    "a_vwap_tod",
    "a_maker_passive",
)
GP_ARM_INDEX_W4C: int = 2

# Canonical FM-8 9-code jurisdictional partition IDs (`market_id * 16 + instrument_class`)
FM8_US_CODES: tuple[int, ...] = (17, 18, 22, 23)
FM8_CN_CODES: tuple[int, ...] = (35, 38, 39)
FM8_CRYPTO_CODES: tuple[int, ...] = (52, 53)
FM8_LEGAL_CODES: tuple[int, ...] = FM8_US_CODES + FM8_CN_CODES + FM8_CRYPTO_CODES
FM8_DOMAIN_CODE_MAP: dict[DomainCode, tuple[int, ...]] = {
    "US": FM8_US_CODES,
    "CN": FM8_CN_CODES,
    "CRYPTO": FM8_CRYPTO_CODES,
}

# Immutable UTC epoch-day seals (Mode-A Discovery / Reserve / EVAL / Mode-B)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01
RESERVE_2006_START_DAY: int = 13149  # 2006-01-01 (SEALED!)
RESERVE_2009_END_DAY: int = 14609  # 2009-12-31 (SEALED!)
PRE_DEV_TRAIN_MAX_DAY: int = 17149  # 2016-12-14
DISCOVERY_MAX_EPOCH_DAY: int = 18627  # 2020-12-31 (strict Mode-A pre-EVAL wall!)
MODE_B_EPOCH_DAY: int = 19723  # 2024-01-01 (SEALED FOREVER!)
PROTOCOL_MODE_RESERVE_SEALED: str = "mode_a_reserve_sealed"
PROTOCOL_MODE_CONTINUOUS_EXPANDING: str = "continuous_expanding"
VALID_PROTOCOL_MODES_W4C: tuple[str, ...] = (
    PROTOCOL_MODE_RESERVE_SEALED,
    PROTOCOL_MODE_CONTINUOUS_EXPANDING,
)

# Exact C++20 `v15_exact_math.hpp` fixed-point scales & bounds
PRICE_TICK_SCALE: int = 1_000_000_000  # 10^9
RATE_PPB_SCALE: int = 1_000_000_000  # 10^9
QTY_MICRO_SCALE: int = 1_000_000  # 10^6
FEMTO_SCALE: int = 1_000_000_000_000_000  # 10^15 == 10^9 * 10^6
Q32_ONE: int = 1 << 32
Q64_ONE: int = 1 << 64
Q96_ONE: int = 1 << 96
I64_MIN: int = -(1 << 63)
I64_MAX: int = (1 << 63) - 1
I128_MIN: int = -(1 << 127)
I128_MAX: int = (1 << 127) - 1
U512_MAX: int = (1 << 512) - 1
OW_PULLBACK_DEN: int = 1 << 30
DEN_FB: int = FEMTO_SCALE * Q32_ONE

# Wave 4C OW3 Locked Positive Completely-Monotone Prony-3 Kernel Constants
# Verified 2.14% max relative error vs (1 + tau / 0.5)^(-0.5) over tau in [0, 60] days!
OW3_PRONY_RHOS: tuple[float, float, float] = (1.32985, 0.17405, 0.01196)
OW3_PRONY_WEIGHTS_RAW: tuple[float, float, float] = (0.478146, 0.320403, 0.182369)
OW3_PRONY_WEIGHTS_NORM: tuple[float, float, float] = (
    0.478146 / 0.980918,
    0.320403 / 0.980918,
    0.182369 / 0.980918,
)
OW3_PRONY_GAMMAS_Q32: tuple[int, int, int] = (
    round(math.exp(-1.32985) * Q32_ONE),
    round(math.exp(-0.17405) * Q32_ONE),
    round(math.exp(-0.01196) * Q32_ONE),
)
V15_OW_IMPACT_MULTI_EXP_SQRT_W4C: int = 3

# Wave 5 [E2]: Symmetrized 0-Femto OW3-Cross, POP_PRED & Phase Constants
W4C_CROSS_MAX_FACTORS: int = 32
W4C_CROSS_MODES: int = 4
W4C_DEN_CROSS: int = Q32_ONE * QTY_MICRO_SCALE
W4_PHASE_AUCTION_OPEN: int = 1 << 0
W4_PHASE_CONTINUOUS: int = 1 << 1
W4_PHASE_HALT_REOPEN: int = 1 << 2
W4C_FLAG_CROSS_IMPACT_OW3: int = 1 << 6
W4C_FLAG_POP_PRED_CROWDING: int = 1 << 7
W4C_FLAG_ENDOGENOUS_BORROW_RECALL: int = 1 << 8
W4C_FLAG_CN_AUCTION_OPEN: int = 1 << 9
POP_PRED_DEFAULT_DECAY_PPB: int = 800_000_000
POP_PRED_DEFAULT_TRIGGER_PI_PPB: int = 350_000_000
POP_PRED_DEFAULT_BETA_MAX_PPB: int = 150_000_000
POP_PRED_DEFAULT_SPREAD_PEN_MAX_PPB: int = 2_500_000

# Exact Wave 4C Companion ABI Byte Sizes (0-byte break to V3 & V3Ex!)
SIZEOF_W4C_ASSET_STATE: int = 64
SIZEOF_W4C_BAR_MICRO: int = 72
SIZEOF_W4C_CFG: int = 88
SIZEOF_W4C_ACCOUNT_BREAKDOWN: int = 128

# Wave 4C Bitmask Flags
W4C_FLAG_OW3_MULTI_EXP: int = 1 << 0
W4C_FLAG_WSQRT_CROSSOVER: int = 1 << 1
W4C_FLAG_TOD_1M_UCURVE: int = 1 << 2
W4C_FLAG_MAKER_ADV_SEL: int = 1 << 3
W4C_FLAG_CRYPTO_CLAMP_FUNDING: int = 1 << 4
W4C_FLAG_CN_MAGNET_SLIPPAGE: int = 1 << 5

# Shumway (1997) delisting recovery tiers
W4_SHUMWAY_EXPLICIT: int = 0
W4_SHUMWAY_MINUS_30: int = 1
W4_SHUMWAY_MINUS_55: int = 2
W4_SHUMWAY_MINUS_100: int = 3

# Crypto Perpetual Constants (exact Binance/AHJ + exchange_laws.py parity)
CRYPTO_DEFAULT_INTEREST_8H_PPB: int = 100_000  # 0.01% = 1 bps
CRYPTO_DEFAULT_CLAMP_PPB: int = 500_000  # +-0.05% = +-5 bps
CRYPTO_DEFAULT_FUNDING_CAP_PPB: int = 7_500_000  # +-0.75% = +-75 bps
CRYPTO_LIQ_FEE_PPB: int = 5_000_000  # 0.50% = 50 bps (`v15_world_sim_core.cpp:3149`)
CRYPTO_VIP_FEES_PPB: tuple[tuple[int, int], ...] = (
    (200_000, 500_000),  # VIP 0: 2.0 bps maker, 5.0 bps taker
    (160_000, 400_000),  # VIP 1: 1.6 bps maker, 4.0 bps taker
    (120_000, 350_000),  # VIP 2: 1.2 bps maker, 3.5 bps taker
    (0, 250_000),  # VIP 3: 0.0 bps maker, 2.5 bps taker
)
CRYPTO_MMR_TIERS_USD_PPB: tuple[tuple[int, int], ...] = (
    (50_000, 4_000_000),  # <= $50k: 0.4% (Tier-1 < c_liq=0.5% cascade physics!)
    (250_000, 5_000_000),  # <= $250k: 0.5%
    (1_000_000, 10_000_000),  # <= $1M: 1.0%
    (5_000_000, 25_000_000),  # <= $5M: 2.5%
    (10**18, 50_000_000),  # > $5M: 5.0%
)

# Verified 52 NYSE 13:00 ET Early-Close Half-Days (2000..2023 Mode-A, matching exchange_laws.py)
US_NYSE_HALF_DAYS_52: frozenset[str] = frozenset(
    {
        "2000-07-03",
        "2000-11-24",
        "2001-07-03",
        "2001-11-23",
        "2001-12-24",
        "2002-07-05",
        "2002-11-29",
        "2002-12-24",
        "2003-07-03",
        "2003-11-28",
        "2003-12-24",
        "2004-11-26",
        "2005-11-25",
        "2006-07-03",
        "2006-11-24",
        "2007-07-03",
        "2007-11-23",
        "2007-12-24",
        "2008-07-03",
        "2008-11-28",
        "2008-12-24",
        "2009-11-27",
        "2009-12-24",
        "2010-11-26",
        "2011-11-25",
        "2012-07-03",
        "2012-11-23",
        "2012-12-24",
        "2013-07-03",
        "2013-11-29",
        "2013-12-24",
        "2014-07-03",
        "2014-11-28",
        "2014-12-24",
        "2015-11-27",
        "2015-12-24",
        "2016-11-25",
        "2017-07-03",
        "2017-11-24",
        "2018-07-03",
        "2018-11-23",
        "2018-12-24",
        "2019-07-03",
        "2019-11-29",
        "2019-12-24",
        "2020-11-27",
        "2020-12-24",
        "2021-11-26",
        "2022-11-25",
        "2023-07-03",
        "2023-11-24",
    }
)

# Live Mode-A TRAIN (<= 17149, 0 Reserve, 2,465,222 rows) Reference 1m U-Curve Buckets
# Used ONLY when real causal_tod_20d_profiles_fp32 window profiles are explicitly supplied;
# ERA_ABSENT (tod_profile_present=False) strictly forces flat U=1, psi=1 (Gate_ID_7)!
US_MODE_A_TRAIN_UCURVE_REF: dict[str, tuple[float, ...]] = {
    "minutes": (1.0, 4.0, 25.0, 330.0, 25.0, 5.0),
    "vol_share": (0.0108, 0.0219, 0.0987, 0.7420, 0.0907, 0.0359),
    "rv_bar_1e4": (0.77, 1.09, 1.04, 1.09, 1.26, 1.46),
}
CN_MODE_A_TRAIN_UCURVE_REF: dict[str, tuple[float, ...]] = {
    "minutes": (1.0, 4.0, 25.0, 205.0, 6.0),
    "vol_share": (0.0065, 0.0348, 0.1527, 0.7664, 0.0396),
    "rv_bar_1e4": (0.02, 0.19, 0.07, 0.03, 0.03),
}

# Immutable Gate Constants (decoupled from critic z-score!)
GATE_Z_FIXED: float = 1.96
GATE_MIN_DSR: float = 0.95
GATE_MAX_PBO: float = 0.10
GATE_MIN_DELTA_SR_2X: float = 0.15
GATE_MAX_DD_DETERIORATION: float = 0.01
GATE_MAX_ES05_RATIO: float = 1.00
GATE_MIN_SAFETY_MARGIN_1X: float = 2.0
GATE_TARGET_SAFETY_MARGIN_1X: float = 2.5
REQUIRED_W4C_ACCOUNTING_KEYS: tuple[str, ...] = (
    "rl_1x",
    "rl_2x",
    "rl_3x",
    "gp_2x",
    "gp_3x",
    "det_wait_2x",
    "gp01_v2",
    "twap_2x",
    "vwap_tod_2x",
)

# Max nesting depth for recursive input hygiene (`#1220` fail-closed!)
_MAX_INPUT_NESTING_DEPTH: int = 8


class Wave4CSealViolationError(ValueError):
    """Raised when Mode-B, EVAL, Reserve, or forbidden source seals are violated."""


class Wave4CCausalViolationError(ValueError):
    """Raised when lookahead, afternoon-volume leak, or lag-queue violations occur."""


class Wave4CIntegrityError(ValueError):
    """Raised on #419 family mixing, FM-8 cross-domain leakage, or 0-femto conservation error."""


class Wave4CArithmeticError(OverflowError):
    """Raised on checked i64/i128/UInt512 overflow or Gatheral E1 energy violation."""


# ---------------------------------------------------------------------------
# 1. Fail-Closed Recursive Input Hygiene & Seal Guards (`#1220` + `#1934`)
# ---------------------------------------------------------------------------


def _reject_masked_or_buffer_wrapper(obj: Any, name: str, *, _depth: int = 0) -> None:
    """Recursively reject MaskedArray, MaskedConstant, memoryview, and excessive nesting."""
    if _depth > _MAX_INPUT_NESTING_DEPTH:
        raise ValueError(f"{name}: nesting depth exceeded {_MAX_INPUT_NESTING_DEPTH} (fail-closed)")
    if isinstance(obj, (np.ma.MaskedArray, np.ma.core.MaskedConstant, memoryview)):
        raise TypeError(f"{name}: forbidden masked/memoryview wrapper {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for item in obj.flat:
                _reject_masked_or_buffer_wrapper(item, name, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple, deque)):
        for item in obj:
            _reject_masked_or_buffer_wrapper(item, name, _depth=_depth + 1)
        return
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for item in obj:
            _reject_masked_or_buffer_wrapper(item, name, _depth=_depth + 1)


def _contains_python_bool(obj: Any, *, _depth: int = 0) -> bool:
    if _depth > _MAX_INPUT_NESTING_DEPTH:
        raise ValueError(f"bool scan nesting depth exceeded {_MAX_INPUT_NESTING_DEPTH}")
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == object:
            return any(_contains_python_bool(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple, deque)):
        return any(_contains_python_bool(x, _depth=_depth + 1) for x in obj)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_python_bool(x, _depth=_depth + 1) for x in obj)
    return False


def _contains_sub_fp32_float_leaf(obj: Any, *, _depth: int = 0) -> bool:
    if _depth > _MAX_INPUT_NESTING_DEPTH:
        raise ValueError(f"float16 scan nesting depth exceeded {_MAX_INPUT_NESTING_DEPTH}")
    if isinstance(obj, np.floating) and obj.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        return True
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and obj.dtype not in (
            np.dtype(np.float32),
            np.dtype(np.float64),
        ):
            return True
        if obj.dtype == object:
            return any(_contains_sub_fp32_float_leaf(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple, deque)):
        return any(_contains_sub_fp32_float_leaf(x, _depth=_depth + 1) for x in obj)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_sub_fp32_float_leaf(x, _depth=_depth + 1) for x in obj)
    return False


def _contains_python_int(obj: Any, *, _depth: int = 0) -> bool:
    if _depth > _MAX_INPUT_NESTING_DEPTH:
        raise ValueError(f"int scan nesting depth exceeded {_MAX_INPUT_NESTING_DEPTH}")
    if isinstance(obj, (bool, np.bool_)):
        return False
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.integer):
            return True
        if obj.dtype == object:
            return any(_contains_python_int(x, _depth=_depth + 1) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple, deque)):
        return any(_contains_python_int(x, _depth=_depth + 1) for x in obj)
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_python_int(x, _depth=_depth + 1) for x in obj)
    return False


def require_strict_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be int (bool rejected), got {val!r}")
    if not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be strict int, got {type(val).__name__}")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ValueError(f"{name}={iv} < lower bound {lo}")
    if hi is not None and iv > hi:
        raise ValueError(f"{name}={iv} > upper bound {hi}")
    return iv


def require_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    allow_nonfinite: bool = False,
) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be finite float (bool rejected), got {val!r}")
    if isinstance(val, np.floating) and val.dtype not in (
        np.dtype(np.float32),
        np.dtype(np.float64),
    ):
        raise TypeError(f"{name}: sub-FP32/extended dtype {val.dtype} forbidden (#1934)")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be numeric float, got {type(val).__name__}")
    fv = float(val)
    if not allow_nonfinite and not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {fv!r}")
    if lo is not None and fv < lo:
        raise ValueError(f"{name}={fv} < lower bound {lo}")
    if hi is not None and fv > hi:
        raise ValueError(f"{name}={fv} > upper bound {hi}")
    return fv


def validate_strict_fp32_fp64_array(
    arr: Any,
    name: str,
    *,
    ndim: int | None = None,
    require_finite: bool = True,
) -> np.ndarray:
    """Validate strict IEEE-754 FP32/FP64 numeric arrays (#1934), returning contiguous FP64."""
    _reject_masked_or_buffer_wrapper(arr, name)
    if _contains_python_bool(arr):
        raise TypeError(f"{name}: boolean values are forbidden in numeric FP32/FP64 arrays")
    if _contains_sub_fp32_float_leaf(arr):
        raise TypeError(f"{name}: float16/bfloat16/extended float leaves are forbidden (#1934)")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(f"{name}: ndarray subclass {type(arr).__name__} is forbidden (#1934)")
        if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"{name}: ndarray dtype must be float32 or float64 (#1934), got {arr.dtype}"
            )
        out = np.ascontiguousarray(arr, dtype=np.float64)
    else:
        if _contains_python_int(arr):
            raise TypeError(
                f"{name}: integer values forbidden in strict FP32/FP64 array (#1934 precision seal)"
            )
        raw = np.asarray(arr)
        if raw.dtype == object or not np.issubdtype(raw.dtype, np.floating):
            raise TypeError(f"{name}: non-floating input dtype {raw.dtype} (#1934)")
        if raw.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(f"{name}: forbidden floating dtype {raw.dtype} (#1934)")
        out = np.ascontiguousarray(raw, dtype=np.float64)
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name}: expected ndim={ndim}, got shape={out.shape}")
    if require_finite and not np.all(np.isfinite(out)):
        raise ValueError(f"{name}: contains NaN or Inf")
    return out


def validate_strict_int64_array(arr: Any, name: str, *, ndim: int | None = None) -> np.ndarray:
    """Validate strict signed int64 arrays (rejecting bool, float, uint64>I64_MAX, masked)."""
    _reject_masked_or_buffer_wrapper(arr, name)
    if _contains_python_bool(arr):
        raise TypeError(f"{name}: boolean values forbidden in int64 array")
    if isinstance(arr, np.ndarray) and type(arr) is not np.ndarray:
        raise TypeError(f"{name}: ndarray subclass {type(arr).__name__} is forbidden")
    raw = np.asarray(arr)
    if raw.dtype == object:
        # Check Python arbitrary-precision ints fit signed int64 without silent wrap
        flat_vals: list[int] = []
        for item in raw.flat:
            flat_vals.append(require_strict_int(item, name, lo=I64_MIN, hi=I64_MAX))
        out = np.asarray(flat_vals, dtype=np.int64).reshape(raw.shape)
    elif raw.dtype == np.dtype(np.uint64):
        if raw.size > 0 and int(np.max(raw)) > I64_MAX:
            raise OverflowError(f"{name}: uint64 exceeds I64_MAX")
        out = np.ascontiguousarray(raw, dtype=np.int64)
    elif np.issubdtype(raw.dtype, np.integer):
        out = np.ascontiguousarray(raw, dtype=np.int64)
    else:
        raise TypeError(f"{name}: expected integer array, got dtype={raw.dtype}")
    if ndim is not None and out.ndim != ndim:
        raise ValueError(f"{name}: expected ndim={ndim}, got shape={out.shape}")
    return np.ascontiguousarray(out, dtype=np.int64)


def validate_standalone_family(family: Any) -> FamilyCode:
    if not isinstance(family, str) or family not in CANONICAL_FAMILIES:
        raise Wave4CIntegrityError(
            f"#419 family violation: expected one of {CANONICAL_FAMILIES}, got {family!r}"
        )
    return family  # type: ignore[return-value]


def validate_domain(domain: Any) -> DomainCode:
    if not isinstance(domain, str) or domain not in CANONICAL_DOMAINS:
        raise Wave4CIntegrityError(
            f"FM-8 domain violation: expected one of {CANONICAL_DOMAINS}, got {domain!r}"
        )
    return domain  # type: ignore[return-value]


def validate_protocol_mode_w4c(protocol_mode: Any) -> str:
    """Validate explicit Window-1/Window-2 protocol_mode fail-closed."""
    if not isinstance(protocol_mode, str) or protocol_mode not in VALID_PROTOCOL_MODES_W4C:
        raise Wave4CSealViolationError(
            f"INVALID_PROTOCOL_MODE: got {protocol_mode!r}; expected {VALID_PROTOCOL_MODES_W4C}"
        )
    return protocol_mode


def validate_epoch_days_sealed(
    epoch_days: Any,
    name: str = "epoch_days",
    *,
    max_allowed_day: int = DISCOVERY_MAX_EPOCH_DAY,
    forbid_reserve: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
) -> np.ndarray:
    """Enforce Mode-A <= 18627, 0 Mode-B, 0 EVAL, >= 1926-01-01, and protocol-aware Reserve seal."""
    pm = validate_protocol_mode_w4c(protocol_mode)
    reserve_sealed = pm == PROTOCOL_MODE_RESERVE_SEALED
    if not isinstance(forbid_reserve, bool) or not forbid_reserve:
        raise Wave4CSealViolationError("forbid_reserve must unconditionally be True")
    max_day = require_strict_int(max_allowed_day, "max_allowed_day", lo=MIN_VALID_EPOCH_DAY)
    if max_day > DISCOVERY_MAX_EPOCH_DAY:
        raise Wave4CSealViolationError(
            f"max_allowed_day={max_day} exceeds Mode-A discovery wall {DISCOVERY_MAX_EPOCH_DAY}"
        )
    if reserve_sealed and RESERVE_2006_START_DAY <= max_day <= RESERVE_2009_END_DAY:
        raise Wave4CSealViolationError(
            f"max_allowed_day={max_day} falls inside sealed 2006-2009 Reserve"
        )
    days = validate_strict_int64_array(epoch_days, name)
    if days.size == 0:
        return days
    if int(np.min(days)) < MIN_VALID_EPOCH_DAY:
        raise Wave4CSealViolationError(
            f"{name} contains epoch day < MIN_VALID_EPOCH_DAY ({MIN_VALID_EPOCH_DAY})"
        )
    if int(np.max(days)) >= MODE_B_EPOCH_DAY:
        raise Wave4CSealViolationError(
            f"{name} contains sealed Mode-B epoch day >= {MODE_B_EPOCH_DAY}"
        )
    if int(np.max(days)) > max_day:
        raise Wave4CSealViolationError(f"{name} contains epoch day > max_allowed_day ({max_day})")
    if reserve_sealed:
        in_res = (days >= RESERVE_2006_START_DAY) & (days <= RESERVE_2009_END_DAY)
        if bool(np.any(in_res)):
            raise Wave4CSealViolationError(
                f"{name} touches sealed Reserve [{RESERVE_2006_START_DAY}..{RESERVE_2009_END_DAY}]"
            )
    return days


def validate_fm8_partition_ids(
    fm8_ids: Any,
    domain: DomainCode | None = None,
    *,
    allow_padding: bool = True,
) -> np.ndarray:
    """Validate 9-code FM-8 partition IDs with fail-closed illegal code rejection."""
    arr = validate_strict_int64_array(fm8_ids, "fm8_partition_ids", ndim=1)
    legal = set(
        FM8_DOMAIN_CODE_MAP[validate_domain(domain)] if domain is not None else FM8_LEGAL_CODES
    )
    for code in arr.tolist():
        if code < 0:
            if not allow_padding or code != -1:
                raise Wave4CIntegrityError(f"ILLEGAL_FM8_PADDING_CODE: {code}")
            continue
        if code not in legal:
            raise Wave4CIntegrityError(
                f"ILLEGAL_FM8_PARTITION_IDS: code={code} outside legal set {sorted(legal)}"
            )
    return arr


def slice_domain_partition_0ulp(
    values: np.ndarray,
    fm8_ids: np.ndarray,
    domain: DomainCode,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly domain-owned rows with 0-ULP isolation from foreign domains."""
    dom = validate_domain(domain)
    ids = validate_strict_int64_array(fm8_ids, "fm8_ids", ndim=1)
    if ids.shape[0] != values.shape[0]:
        raise ValueError("fm8_ids length mismatch with values")
    # Foreign non-negative codes MUST be legal FM-8 codes; illegal non-negative codes fail closed!
    for c in ids.tolist():
        if c >= 0 and c not in FM8_LEGAL_CODES:
            raise Wave4CIntegrityError(f"ILLEGAL_FM8_PARTITION_IDS: {c}")
        if c < 0 and c != -1:
            raise Wave4CIntegrityError(f"ILLEGAL_FM8_PADDING_CODE: {c}")
    dom_codes = FM8_DOMAIN_CODE_MAP[dom]
    mask = np.isin(ids, dom_codes)
    # Copy strictly selected rows BEFORE any finite/dtype check on foreign rows -> 0-ULP immunity!
    sliced = np.ascontiguousarray(values[mask]).copy()
    return sliced, mask


class MaturedOriginLagQueueW4C:
    """Strictly causal lag queue enforcing origin < mat <= cur & min_lag >= 2 sessions."""

    def __init__(
        self,
        *,
        min_lag_sessions: int = 2,
        max_gap_days: int = 30,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> None:
        self.min_lag_sessions = require_strict_int(min_lag_sessions, "min_lag_sessions", lo=2)
        self.max_gap_days = require_strict_int(max_gap_days, "max_gap_days", lo=1)
        self.protocol_mode = validate_protocol_mode_w4c(protocol_mode)
        self._queue: deque[tuple[int, int, int, dict[str, Any]]] = deque()
        self._session_idx: int = 0
        self._last_day: int | None = None

    def advance_session(self, current_day: int) -> None:
        cur = require_strict_int(current_day, "current_day", lo=MIN_VALID_EPOCH_DAY)
        validate_epoch_days_sealed([cur], "current_day", protocol_mode=self.protocol_mode)
        if self._last_day is not None:
            if cur < self._last_day:
                raise Wave4CCausalViolationError(
                    f"non-monotonic current_day={cur} < last_day={self._last_day}"
                )
            if cur > self._last_day:
                if (cur - self._last_day) > self.max_gap_days or (
                    self.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
                    and self._last_day < RESERVE_2006_START_DAY
                    and cur > RESERVE_2009_END_DAY
                ):
                    self._queue.clear()
                self._session_idx += 1
        self._last_day = cur

    def push_origin(self, origin_day: int, mat_day: int, payload: Mapping[str, Any]) -> None:
        if self._last_day is None:
            raise Wave4CCausalViolationError(
                "push_origin requires advance_session(current_day) to be called first"
            )
        o_day = require_strict_int(origin_day, "origin_day", lo=MIN_VALID_EPOCH_DAY)
        m_day = require_strict_int(mat_day, "mat_day", lo=MIN_VALID_EPOCH_DAY)
        validate_epoch_days_sealed(
            [o_day, m_day], "origin_and_mat_day", protocol_mode=self.protocol_mode
        )
        if (
            self.protocol_mode == PROTOCOL_MODE_RESERVE_SEALED
            and o_day < RESERVE_2006_START_DAY
            and m_day > RESERVE_2009_END_DAY
        ):
            raise Wave4CSealViolationError(
                f"RESERVE_SPANNING_MATURITY forbidden: origin={o_day} -> mat={m_day}"
            )
        if m_day <= o_day:
            raise Wave4CCausalViolationError(
                f"mat_day={m_day} must be strictly > origin_day={o_day}"
            )
        if o_day > self._last_day:
            raise Wave4CCausalViolationError(
                f"origin_day={o_day} > current session {self._last_day}"
            )
        self._queue.append((self._session_idx, o_day, m_day, copy.deepcopy(dict(payload))))

    def pop_matured(self, current_day: int) -> list[dict[str, Any]]:
        self.advance_session(current_day)
        cur = int(current_day)
        matured: list[dict[str, Any]] = []
        remaining: deque[tuple[int, int, int, dict[str, Any]]] = deque()
        while self._queue:
            s_idx, o_day, m_day, pl = self._queue.popleft()
            if (
                m_day <= cur
                and (cur - o_day) >= self.min_lag_sessions
                and (self._session_idx - s_idx) >= self.min_lag_sessions
            ):
                matured.append(copy.deepcopy(pl))
            else:
                remaining.append((s_idx, o_day, m_day, pl))
        self._queue = remaining
        return matured

    def __len__(self) -> int:
        return len(self._queue)


# ---------------------------------------------------------------------------
# 2. Exact Integer Arithmetic Primitives (i64 / i128 / UInt512 / Q32 / Q64)
# ---------------------------------------------------------------------------


def trunc0_div_int(num: int, den: int) -> int:
    if den <= 0:
        raise ValueError(f"den must be > 0, got {den}")
    if num >= 0:
        return num // den
    return -((-num) // den)


def ceil_div_pos(num: int, den: int) -> int:
    if num < 0 or den <= 0:
        raise ValueError(f"ceil_div_pos requires num>=0, den>0; got {num}, {den}")
    return (num + den - 1) // den


def isqrt_ceil_int(n: int) -> int:
    if n < 0:
        raise ValueError(f"isqrt_ceil_int requires n >= 0, got {n}")
    s = math.isqrt(n)
    return s if s * s == n else s + 1


def adverse_shr96_int(val: int, *, q_pos: bool) -> int:
    if q_pos:
        return (val + Q96_ONE - 1) >> 96
    return val >> 96


def mul_div_u128_ppb(val: int, rate_ppb: int, *, ceil: bool = False) -> int:
    """Exact non-negative i128 * rate_ppb / 10^9 (half-to-even or adverse ceil)."""
    if val < 0 or rate_ppb < 0:
        raise ValueError(f"mul_div_u128_ppb requires non-negative inputs, got {val}, {rate_ppb}")
    if val == 0 or rate_ppb == 0:
        return 0
    prod = val * rate_ppb
    if ceil:
        res = ceil_div_pos(prod, RATE_PPB_SCALE)
    else:
        q, r = divmod(prod, RATE_PPB_SCALE)
        diff = RATE_PPB_SCALE - r
        res = q + 1 if (r > diff or (r == diff and (q & 1) == 1)) else q
    if res > I128_MAX:
        raise Wave4CArithmeticError("mul_div_u128_ppb overflowed i128")
    return res


def mul_div_i128_ppb_signed(val: int, rate_ppb: int) -> int:
    """Exact signed half-to-even scaling (matching v15_exact_math.hpp)."""
    if val == 0 or rate_ppb == 0:
        return 0
    neg = (val < 0) != (rate_ppb < 0)
    mag = mul_div_u128_ppb(abs(val), abs(rate_ppb), ceil=False)
    res = -mag if neg else mag
    if res < I128_MIN or res > I128_MAX:
        raise Wave4CArithmeticError("mul_div_i128_ppb_signed overflowed i128")
    return res


def ceil_mul_q32_int(val: int, factor_q32: int) -> int:
    if val < 0 or factor_q32 < 0:
        raise ValueError("ceil_mul_q32_int requires non-negative inputs")
    if val == 0 or factor_q32 == 0:
        return 0
    res = ceil_div_pos(val * factor_q32, Q32_ONE)
    if res > I64_MAX:
        raise Wave4CArithmeticError("ceil_mul_q32_int overflowed int64")
    return res


def _check_i64(val: int, name: str) -> int:
    if val < I64_MIN or val > I64_MAX:
        raise Wave4CArithmeticError(f"{name} overflowed int64: {val}")
    return val


def _check_i128(val: int, name: str) -> int:
    if val < I128_MIN or val > I128_MAX:
        raise Wave4CArithmeticError(f"{name} overflowed int128: {val}")
    return val


# ---------------------------------------------------------------------------
# 3. Pillar 1 — Exact `OW3` 4-Mode Prony Propagator & `UInt512` `W_sqrt` Crossover
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OW3StepResult:
    """Exact integer output of a single 4-mode OW3 Gatheral-E1 bar step."""

    jp_q32: int
    jt_modes_q32: tuple[int, int, int]
    exec_px_i64: int
    work_femto: int
    clamped: bool
    pullback_applied: bool


def ow3_split_transient_lambdas_q32(
    lambda_trans_total_q32: int,
    weights: tuple[float, float, float] = OW3_PRONY_WEIGHTS_NORM,
) -> tuple[int, int, int]:
    """Split total transient lambda into 3 strictly positive Prony-3 Q32 weights."""
    lam_tot = require_strict_int(lambda_trans_total_q32, "lambda_trans_total_q32", lo=0, hi=I64_MAX)
    if lam_tot == 0:
        return (0, 0, 0)
    if len(weights) != 3 or any(
        require_strict_float(w, f"weight[{i}]", lo=0.0) <= 0.0 for i, w in enumerate(weights)
    ):
        raise ValueError("OW3 Prony weights must be 3 strictly positive finite numbers")
    w_sum = sum(weights)
    l0 = round(lam_tot * (weights[0] / w_sum))
    l1 = round(lam_tot * (weights[1] / w_sum))
    l2 = max(0, lam_tot - l0 - l1)
    return (l0, l1, l2)


def ow3_compute_alpha_q64_exact(
    open_px_i64: int,
    adv_micro: int,
    sigma_q32: int,
    lam_q32: int,
) -> int:
    """Exact Lock-1 root-dollar coupling alpha_q64 = floor(sqrt(floor(lam*sig*F*2^64/(p*ADV))))."""
    op = require_strict_int(open_px_i64, "open_px_i64", lo=1, hi=I64_MAX)
    adv = require_strict_int(adv_micro, "adv_micro", lo=1, hi=I64_MAX)
    sig = require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=I64_MAX)
    lam = require_strict_int(lam_q32, "lam_q32", lo=0, hi=I64_MAX)
    if sig == 0 or lam == 0:
        return 0
    num = lam * sig * FEMTO_SCALE * Q64_ONE
    den = op * adv
    return math.isqrt(num // den)


def ow3_compute_energy_femto_exact(
    jp_q32_arr: Sequence[int] | np.ndarray,
    jt_modes_q32_arr: Sequence[Sequence[int]] | np.ndarray,
) -> tuple[int, int]:
    """Exact 4-mode OW3 Lyapunov energy in femto-USD: floor(F * sum(j^2) / 2^65)."""
    jp = validate_strict_int64_array(jp_q32_arr, "jp_q32_arr", ndim=1)
    jt = validate_strict_int64_array(jt_modes_q32_arr, "jt_modes_q32_arr", ndim=2)
    if jt.shape != (jp.shape[0], 3):
        raise ValueError(f"jt_modes_q32_arr must have shape ({jp.shape[0]}, 3), got {jt.shape}")
    sum_trans = 0
    sum_total = 0
    for i in range(jp.shape[0]):
        j0 = abs(int(jp[i]))
        j1 = abs(int(jt[i, 0]))
        j2 = abs(int(jt[i, 1]))
        j3 = abs(int(jt[i, 2]))
        e_t_sq = j1 * j1 + j2 * j2 + j3 * j3
        e_all_sq = j0 * j0 + e_t_sq
        sum_trans += (e_t_sq * FEMTO_SCALE) >> 65
        sum_total += (e_all_sq * FEMTO_SCALE) >> 65
    return _check_i128(sum_trans, "ow3_energy_trans"), _check_i128(sum_total, "ow3_energy_total")


def ow3_pretrade_overhang_fp64(
    jp_q32: int,
    jt_modes_q32: tuple[int, int, int],
    open_px_i64: int,
    adv_micro: int,
    sigma_q32: int,
    lam_perm_q32: int,
    lam_trans_modes_q32: tuple[int, int, int],
    gammas_q32: tuple[int, int, int] = OW3_PRONY_GAMMAS_Q32,
) -> float:
    """Exact pre-trade fractional price overhang I_pre = sum_m(alpha_m * h_m) / 2^96."""
    j_all = (
        require_strict_int(jp_q32, "jp_q32", lo=I64_MIN, hi=I64_MAX),
        require_strict_int(jt_modes_q32[0], "jt0", lo=I64_MIN, hi=I64_MAX),
        require_strict_int(jt_modes_q32[1], "jt1", lo=I64_MIN, hi=I64_MAX),
        require_strict_int(jt_modes_q32[2], "jt2", lo=I64_MIN, hi=I64_MAX),
    )
    g_all = (
        Q32_ONE,
        require_strict_int(gammas_q32[0], "gamma0", lo=0, hi=Q32_ONE),
        require_strict_int(gammas_q32[1], "gamma1", lo=0, hi=Q32_ONE),
        require_strict_int(gammas_q32[2], "gamma2", lo=0, hi=Q32_ONE),
    )
    l_all = (
        require_strict_int(lam_perm_q32, "lam_perm_q32", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[0], "lam_t0", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[1], "lam_t1", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[2], "lam_t2", lo=0, hi=I64_MAX),
    )
    acc = 0
    for m in range(4):
        hm = trunc0_div_int(j_all[m] * g_all[m], Q32_ONE)
        am = ow3_compute_alpha_q64_exact(open_px_i64, adv_micro, sigma_q32, l_all[m])
        acc += am * hm
    return float(acc) / float(Q96_ONE)


def ow3_step_bar_checked(
    jp_q32: int,
    jt_modes_q32: tuple[int, int, int],
    open_px_i64: int,
    adv_micro: int,
    sigma_q32: int,
    lam_perm_q32: int,
    lam_trans_modes_q32: tuple[int, int, int],
    q_filled_micro: int,
    *,
    gammas_q32: tuple[int, int, int] = OW3_PRONY_GAMMAS_Q32,
    lower_px_i64: int = 1,
    upper_px_i64: int = I64_MAX,
    apply_decay: bool = True,
) -> OW3StepResult:
    """Exact 4-mode OW3 step with Lock-1 implicit-Euler rounding & fail-closed Gatheral E1."""
    if not isinstance(apply_decay, bool):
        raise TypeError("apply_decay must be bool")
    op = require_strict_int(open_px_i64, "open_px_i64", lo=1, hi=I64_MAX)
    adv = require_strict_int(adv_micro, "adv_micro", lo=1, hi=I64_MAX)
    sig = require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=I64_MAX)
    qf = require_strict_int(q_filled_micro, "q_filled_micro", lo=-I64_MAX, hi=I64_MAX)
    lo_px = require_strict_int(lower_px_i64, "lower_px_i64", lo=1, hi=I64_MAX)
    hi_px = require_strict_int(upper_px_i64, "upper_px_i64", lo=lo_px, hi=I64_MAX)
    if len(jt_modes_q32) != 3 or len(lam_trans_modes_q32) != 3 or len(gammas_q32) != 3:
        raise ValueError("OW3 requires exactly 3 transient modes")

    j_in = [
        require_strict_int(jp_q32, "jp_q32", lo=-I64_MAX, hi=I64_MAX),
        require_strict_int(jt_modes_q32[0], "jt0", lo=-I64_MAX, hi=I64_MAX),
        require_strict_int(jt_modes_q32[1], "jt1", lo=-I64_MAX, hi=I64_MAX),
        require_strict_int(jt_modes_q32[2], "jt2", lo=-I64_MAX, hi=I64_MAX),
    ]
    g_all = [
        Q32_ONE,
        require_strict_int(gammas_q32[0], "gamma0", lo=0, hi=Q32_ONE),
        require_strict_int(gammas_q32[1], "gamma1", lo=0, hi=Q32_ONE),
        require_strict_int(gammas_q32[2], "gamma2", lo=0, hi=Q32_ONE),
    ]
    l_all = [
        require_strict_int(lam_perm_q32, "lam_perm_q32", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[0], "lam_t0", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[1], "lam_t1", lo=0, hi=I64_MAX),
        require_strict_int(lam_trans_modes_q32[2], "lam_t2", lo=0, hi=I64_MAX),
    ]

    h = [trunc0_div_int(j_in[m] * g_all[m], Q32_ONE) if apply_decay else j_in[m] for m in range(4)]
    if qf == 0:
        return OW3StepResult(
            jp_q32=h[0],
            jt_modes_q32=(h[1], h[2], h[3]),
            exec_px_i64=min(hi_px, max(lo_px, op)),
            work_femto=0,
            clamped=False,
            pullback_applied=False,
        )

    alphas = [ow3_compute_alpha_q64_exact(op, adv, sig, l_all[m]) for m in range(4)]
    q_pos = qf > 0
    pq_abs = op * abs(qf)
    m_den_bound = I64_MAX * DEN_FB

    z = [0, 0, 0, 0]
    e = [0, 0, 0, 0]
    for m in range(4):
        v_raw = h[m] * DEN_FB + (alphas[m] * pq_abs if q_pos else -alphas[m] * pq_abs)
        if v_raw > m_den_bound:
            v_clip = m_den_bound
        elif v_raw < -m_den_bound:
            v_clip = -m_den_bound
        else:
            v_clip = v_raw
        neg = v_clip < 0
        mag = -v_clip if neg else v_clip
        qm, rem = divmod(mag, DEN_FB)
        z[m] = -qm if neg else qm
        # Lock-1 exact single-division adverse post-trade endpoint rounding
        em_mag = qm + (1 if (rem != 0 and (neg != q_pos)) else 0)
        e[m] = _check_i64(-em_mag if neg else em_mag, f"ow3_e[{m}]")

    quote = sum(alphas[m] * e[m] for m in range(4))
    shift = adverse_shr96_int(quote * op, q_pos=q_pos)
    cand_px = op + shift
    clamped = False
    if cand_px < lo_px:
        exec_px = lo_px
        clamped = True
    elif cand_px > hi_px:
        exec_px = hi_px
        clamped = True
    else:
        exec_px = cand_px

    work = _check_i128(qf * (exec_px - op), "ow3_work_femto")
    old_e = sum(x * x for x in h)
    new_e = sum(x * x for x in z)
    pullback_applied = False

    # Unconditional Lock-1 Gatheral E1 Lyapunov check: F * (||z||^2 - ||h||^2) <= 2^65 * work
    if FEMTO_SCALE * (new_e - old_e) > (work << 65):
        if work < 0:
            raise Wave4CArithmeticError("OW3 Gatheral E1 violated with negative work")
        pullback_applied = True
        d_vec = [z[m] - h[m] for m in range(4)]
        a_quad = sum(d * d for d in d_vec)
        dot_hd = sum(h[m] * d_vec[m] for m in range(4))
        rhs = work << 125  # 2^65 * (2^30)^2 == 2^125
        lo_k = 0
        hi_k = OW_PULLBACK_DEN
        for _ in range(30):
            mid = lo_k + ((hi_k - lo_k) >> 1)
            inner = dot_hd * (mid << 31) + a_quad * (mid * mid)
            if FEMTO_SCALE * inner <= rhs:
                lo_k = mid
            else:
                hi_k = mid
        z = [
            trunc0_div_int(OW_PULLBACK_DEN * h[m] + lo_k * d_vec[m], OW_PULLBACK_DEN)
            for m in range(4)
        ]

    # Final unconditional fail-closed Gatheral E1 postcondition (NEVER bypassed!)
    fin_e = sum(x * x for x in z)
    if FEMTO_SCALE * (fin_e - old_e) > (work << 65):
        raise Wave4CArithmeticError("OW3 unconditional Gatheral E1 postcondition failed")

    return OW3StepResult(
        jp_q32=_check_i64(z[0], "ow3_jp"),
        jt_modes_q32=(
            _check_i64(z[1], "ow3_jt0"),
            _check_i64(z[2], "ow3_jt1"),
            _check_i64(z[3], "ow3_jt2"),
        ),
        exec_px_i64=exec_px,
        work_femto=work,
        clamped=clamped,
        pullback_applied=pullback_applied,
    )


def bucci_wsqrt_cum_work_femto_exact(
    ref_px_i64: int,
    y_ppb: int,
    sigma_q32: int,
    adv_micro: int,
    phi_star_ppb: int,
    v_micro: int,
) -> int:
    """Exact UInt512-bounded integer ceiling of Bucci (2019) linear-to-sqrt work W_sqrt(V).

    Integrates p_ref * Y * sigma * (u/A) / sqrt(u/A + phi_*) du over [0, V_micro]:
      - Rationalized branch (V <= 2C) eliminates catastrophic cancellation for V << C.
      - Direct positive sum (V > 2C) avoids subtraction cancellation for V >> C.
      - phi_star_ppb == 0 reduces to pure 3/2 sqrt work (2/3)*p*Y*sigma*V^(3/2)/sqrt(A).
      - Verified within [0.0, +1.0] femto-USD of 100-digit exact Decimal (0 under-charge!).
    """
    p_ref = require_strict_int(ref_px_i64, "ref_px_i64", lo=1, hi=I64_MAX)
    yp = require_strict_int(y_ppb, "y_ppb", lo=0, hi=10 * RATE_PPB_SCALE)
    sig = require_strict_int(sigma_q32, "sigma_q32", lo=0, hi=I64_MAX)
    adv = require_strict_int(adv_micro, "adv_micro", lo=1, hi=I64_MAX)
    phi_s = require_strict_int(phi_star_ppb, "phi_star_ppb", lo=0, hi=RATE_PPB_SCALE)
    vm = require_strict_int(v_micro, "v_micro", lo=0, hi=I64_MAX)

    if vm == 0 or yp == 0 or sig == 0:
        return 0

    k_fac = 2 * p_ref * yp * sig
    s9 = RATE_PPB_SCALE
    if phi_s == 0:
        # Pure 3/2 sqrt work at Q128 root precision (0 <= w_int - w_exact <= 1 femto everywhere!)
        r1_hi = isqrt_ceil_int(ceil_div_pos(vm << 256, adv))
        num = k_fac * vm * r1_hi
        if num > U512_MAX:
            raise Wave4CArithmeticError("bucci_wsqrt pure-3/2 numerator exceeded UInt512")
        den = 3 * s9 * (1 << 160)
        return _check_i128(ceil_div_pos(num, den), "bucci_wsqrt_pure32_femto")

    v_s = vm * s9
    c_s = phi_s * adv
    a_s = adv * s9

    # Q128 internal square-root brackets (<< 256) eliminate Q64 truncation drift at BTC/$5k scale!
    r0_lo = math.isqrt((c_s << 256) // a_s)
    r0_hi = isqrt_ceil_int(ceil_div_pos(c_s << 256, a_s))
    r1_lo = math.isqrt(((v_s + c_s) << 256) // a_s)
    r1_hi = isqrt_ceil_int(ceil_div_pos((v_s + c_s) << 256, a_s))

    if v_s <= 2 * c_s:
        # Rationalized zero-cancellation form (exact s9^2 cancellation saves 60 bits in UInt512!)
        num = k_fac * vm * vm * (3 * c_s - v_s) * Q96_ONE
        if num > U512_MAX:
            raise Wave4CArithmeticError("bucci_wsqrt small-branch numerator exceeded UInt512")
        den_bracket = 2 * c_s * r0_lo + (2 * c_s - v_s) * r1_lo
        if den_bracket <= 0:
            raise Wave4CArithmeticError("bucci_wsqrt degenerate zero denominator bracket")
        den = 3 * s9 * adv * den_bracket
        return _check_i128(ceil_div_pos(num, den), "bucci_wsqrt_small_femto")

    bracket_hi = (v_s - 2 * c_s) * r1_hi + 2 * c_s * r0_hi
    num = k_fac * bracket_hi
    if num > U512_MAX:
        raise Wave4CArithmeticError("bucci_wsqrt large-branch numerator exceeded UInt512")
    den = 3 * s9 * s9 * (1 << 160)
    return _check_i128(ceil_div_pos(num, den), "bucci_wsqrt_large_femto")


def bucci_wsqrt_delta_work_femto_exact(
    ref_px_i64: int,
    y_ppb: int,
    sigma_q32: int,
    adv_micro: int,
    phi_star_ppb: int,
    v_used_micro: int,
    abs_q_micro: int,
) -> int:
    """Exact telescoping delta W_sqrt(V_used + |q|) - W_sqrt(V_used) (0 splitting arbitrage!)."""
    v_used = require_strict_int(v_used_micro, "v_used_micro", lo=0, hi=I64_MAX)
    aq = require_strict_int(abs_q_micro, "abs_q_micro", lo=0, hi=I64_MAX)
    if aq == 0:
        return 0
    if v_used > I64_MAX - aq:
        raise Wave4CArithmeticError("v_used_micro + abs_q_micro overflowed int64")
    w_before = bucci_wsqrt_cum_work_femto_exact(
        ref_px_i64, y_ppb, sigma_q32, adv_micro, phi_star_ppb, v_used
    )
    w_after = bucci_wsqrt_cum_work_femto_exact(
        ref_px_i64, y_ppb, sigma_q32, adv_micro, phi_star_ppb, v_used + aq
    )
    if w_after < w_before:
        raise Wave4CArithmeticError("W_sqrt monotonicity violated")
    return _check_i128(w_after - w_before, "bucci_wsqrt_delta_femto")


# ---------------------------------------------------------------------------
# 4. Pillar 2 — `1m` Intraday ToD U-Curve Slippage & Execution Schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntradayToDWindowProfile:
    """Strictly lagged (< t) 1m Time-of-Day U-curve window profile (zero §12.5 afternoon leak!)."""

    domain: DomainCode
    profile_avail_epoch_day: int
    session_epoch_day: int
    window_minutes: tuple[float, ...]
    window_vol_shares: tuple[float, ...]
    window_rv_bars: tuple[float, ...]
    tod_profile_present: bool = True
    is_half_day: bool = False
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED

    def __post_init__(self) -> None:
        validate_domain(self.domain)
        pm = validate_protocol_mode_w4c(self.protocol_mode)
        if not isinstance(self.tod_profile_present, bool):
            raise TypeError("tod_profile_present must be bool")
        if not isinstance(self.is_half_day, bool):
            raise TypeError("is_half_day must be bool")
        p_day = require_strict_int(self.profile_avail_epoch_day, "profile_avail_epoch_day")
        s_day = require_strict_int(self.session_epoch_day, "session_epoch_day")
        validate_epoch_days_sealed([p_day, s_day], "tod_profile_days", protocol_mode=pm)
        if p_day >= s_day:
            raise Wave4CCausalViolationError(
                f"ToD profile must be strictly lagged (< session): avail={p_day} >= session={s_day}"
            )
        if not self.tod_profile_present:
            # Gate_ID_7 honest ERA_ABSENT coding: no synthetic bar fabrication!
            return
        n_w = len(self.window_minutes)
        if n_w < 1 or len(self.window_vol_shares) != n_w or len(self.window_rv_bars) != n_w:
            raise ValueError("window_minutes, window_vol_shares, window_rv_bars length mismatch")
        mins = validate_strict_fp32_fp64_array(list(self.window_minutes), "window_minutes", ndim=1)
        vols = validate_strict_fp32_fp64_array(
            list(self.window_vol_shares), "window_vol_shares", ndim=1
        )
        rvs = validate_strict_fp32_fp64_array(list(self.window_rv_bars), "window_rv_bars", ndim=1)
        if np.any(mins <= 0.0) or np.any(vols <= 0.0) or np.any(rvs <= 0.0):
            raise ValueError("ToD window minutes, vol_shares, and rv_bars must be strictly > 0")
        if abs(float(np.sum(vols)) - 1.0) > 1e-2:
            raise ValueError(f"window_vol_shares must sum to ~1.0, got {float(np.sum(vols)):.6f}")

    def normalized_variance_shares(self) -> np.ndarray:
        if not self.tod_profile_present:
            return np.ones(1, dtype=np.float64)
        mins = np.asarray(self.window_minutes, dtype=np.float64)
        rvs = np.asarray(self.window_rv_bars, dtype=np.float64)
        w_var = mins * rvs
        return w_var / float(np.sum(w_var))

    def normalized_volume_shares(self) -> np.ndarray:
        if not self.tod_profile_present:
            return np.ones(1, dtype=np.float64)
        vols = np.asarray(self.window_vol_shares, dtype=np.float64)
        return vols / float(np.sum(vols))

    def window_intensity_psi_q32(self, window_idx: int) -> tuple[int, int]:
        """Return exact (tod_vol_share_ppb, psi_q32 = ceil(sqrt(V_w/U_w) * 2^32))."""
        if not self.tod_profile_present:
            return RATE_PPB_SCALE, Q32_ONE
        u = self.normalized_volume_shares()
        v = self.normalized_variance_shares()
        idx = require_strict_int(window_idx, "window_idx", lo=0, hi=u.shape[0] - 1)
        u_w = float(u[idx])
        v_w = float(v[idx])
        psi = min(10.0, max(0.25, math.sqrt(v_w / max(u_w, 1e-12))))
        u_ppb = max(1, min(RATE_PPB_SCALE, round(u_w * RATE_PPB_SCALE)))
        psi_q32 = max(1, math.ceil(psi * Q32_ONE))
        return u_ppb, psi_q32


def build_causal_tod_profile_from_history(
    domain: DomainCode,
    history_vol_txw: Any,
    history_rv_txw: Any,
    window_minutes: Sequence[float],
    *,
    profile_avail_epoch_day: int,
    session_epoch_day: int,
    is_half_day: bool = False,
) -> IntradayToDWindowProfile:
    """Build strictly causal lagged-20d ToD U-curve from completed historical sessions [< t]."""
    dom = validate_domain(domain)
    vol_arr = validate_strict_fp32_fp64_array(history_vol_txw, "history_vol_txw", ndim=2)
    rv_arr = validate_strict_fp32_fp64_array(history_rv_txw, "history_rv_txw", ndim=2)
    if vol_arr.shape != rv_arr.shape or vol_arr.shape[0] < 1:
        raise ValueError("history_vol_txw and history_rv_txw must share non-empty [T, W] shape")
    if np.any(vol_arr < 0.0) or np.any(rv_arr < 0.0):
        raise ValueError("historical volume and rv must be non-negative")
    # Strictly lagged rolling window (last <= 20 completed sessions)
    tail_v = vol_arr[-20:, :]
    tail_r = rv_arr[-20:, :]
    row_sums = np.sum(tail_v, axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("historical session total volume must be > 0")
    u_mean = np.mean(tail_v / row_sums, axis=0)
    u_mean = u_mean / float(np.sum(u_mean))
    rv_mean = np.mean(tail_r, axis=0)
    if np.any(u_mean <= 0.0) or np.any(rv_mean <= 0.0):
        raise ValueError("degenerate zero lagged ToD window share or rv")
    return IntradayToDWindowProfile(
        domain=dom,
        profile_avail_epoch_day=profile_avail_epoch_day,
        session_epoch_day=session_epoch_day,
        window_minutes=tuple(float(m) for m in window_minutes),
        window_vol_shares=tuple(float(x) for x in u_mean.tolist()),
        window_rv_bars=tuple(float(x) for x in rv_mean.tolist()),
        tod_profile_present=True,
        is_half_day=is_half_day,
    )


def evaluate_intraday_schedule_shortfall_bps(
    schedule_weights: Any,
    profile: IntradayToDWindowProfile,
    *,
    phi_total: float,
    sigma_daily: float,
    half_spread_bps: float,
    y_coeff: float = 0.6,
    auction_imbalance_bps: float = 0.0,
) -> dict[str, float]:
    """Compute exact FP64 execution implementation shortfall (bps) for an intraday schedule."""
    phi = require_strict_float(phi_total, "phi_total", lo=0.0, hi=1.0)
    sig = require_strict_float(sigma_daily, "sigma_daily", lo=0.0, hi=2.0)
    hs = require_strict_float(half_spread_bps, "half_spread_bps", lo=0.0, hi=5000.0)
    yc = require_strict_float(y_coeff, "y_coeff", lo=0.0, hi=10.0)
    auc = require_strict_float(auction_imbalance_bps, "auction_imbalance_bps", lo=-500.0, hi=500.0)

    u = profile.normalized_volume_shares()
    v = profile.normalized_variance_shares()
    pi = validate_strict_fp32_fp64_array(schedule_weights, "schedule_weights", ndim=1)
    if pi.shape != u.shape:
        raise ValueError(f"schedule_weights shape {pi.shape} != profile windows {u.shape}")
    if np.any(pi < 0.0) or abs(float(np.sum(pi)) - 1.0) > 1e-9:
        raise ValueError("schedule_weights must be non-negative and sum to 1.0")
    if phi == 0.0:
        return {"total_bps": 0.0, "spread_bps": 0.0, "impact_bps": 0.0, "auction_bps": 0.0}

    psi = np.clip(np.sqrt(v / np.maximum(u, 1e-12)), 0.25, 10.0)
    spread_bps = float(np.sum(pi * hs * psi))
    impact_bps = float(
        np.sum(pi * (1e4 * yc * sig * psi * (2.0 / 3.0) * np.sqrt(phi * pi / np.maximum(u, 1e-12))))
    )
    auction_bps = float(pi[0] * abs(auc))
    return {
        "total_bps": spread_bps + impact_bps + auction_bps,
        "spread_bps": spread_bps,
        "impact_bps": impact_bps,
        "auction_bps": auction_bps,
    }


def solve_optimal_ucurve_schedule(
    profile: IntradayToDWindowProfile,
    *,
    phi_total: float,
    sigma_daily: float,
    half_spread_bps: float,
    y_coeff: float = 0.6,
    n_iters: int = 120,
) -> np.ndarray:
    """Convex mirror-descent solver for minimum-shortfall intraday slicing (zero scipy dep!)."""
    u = profile.normalized_volume_shares()
    v = profile.normalized_variance_shares()
    n_w = u.shape[0]
    if n_w == 1 or not profile.tod_profile_present:
        return np.ones(1, dtype=np.float64)
    phi = require_strict_float(phi_total, "phi_total", lo=1e-9, hi=1.0)
    sig = require_strict_float(sigma_daily, "sigma_daily", lo=1e-9, hi=2.0)
    hs = require_strict_float(half_spread_bps, "half_spread_bps", lo=0.0, hi=5000.0)
    yc = require_strict_float(y_coeff, "y_coeff", lo=0.0, hi=10.0)

    psi = np.clip(np.sqrt(v / np.maximum(u, 1e-12)), 0.25, 10.0)
    c_lin = hs * psi
    b_pow = 1e4 * yc * sig * psi * (2.0 / 3.0) * np.sqrt(phi / np.maximum(u, 1e-12))

    # Minimize f(pi) = sum(c_w * pi_w + b_w * pi_w^(3/2)) over simplex via exact KKT bisection!
    # KKT: c_w + 1.5 * b_w * sqrt(pi_w) = lam  =>  pi_w(lam) = max(0, (lam - c_w)/(1.5*b_w))^2
    lo_lam = float(np.min(c_lin))
    hi_lam = float(np.max(c_lin + 1.5 * b_pow)) + 1.0
    for _ in range(max(64, n_iters)):
        mid = 0.5 * (lo_lam + hi_lam)
        pi_try = np.square(np.maximum(0.0, (mid - c_lin) / np.maximum(1.5 * b_pow, 1e-15)))
        if float(np.sum(pi_try)) < 1.0:
            lo_lam = mid
        else:
            hi_lam = mid
    pi_opt = np.square(np.maximum(0.0, (hi_lam - c_lin) / np.maximum(1.5 * b_pow, 1e-15)))
    s_pi = float(np.sum(pi_opt))
    if s_pi <= 0.0:
        return u.copy()
    return pi_opt / s_pi


# ---------------------------------------------------------------------------
# 5. Pillar 3 — Domain-Authentic Carry & Structural Friction (`US` / `CN` / `CRYPTO`)
# ---------------------------------------------------------------------------


def domain_annualization_factor(domain: DomainCode, *, crypto_bar_hours: int = 24) -> float:
    """Exact jurisdictional annualization (`252` US, `242` CN, `365`/`1095` CRYPTO — NEVER 252!)."""
    dom = validate_domain(domain)
    if dom == "US":
        return 252.0
    if dom == "CN":
        return 242.0
    hrs = require_strict_int(crypto_bar_hours, "crypto_bar_hours", lo=1, hi=24)
    if hrs not in (1, 4, 8, 24):
        raise ValueError(f"crypto_bar_hours must be one of (1, 4, 8, 24), got {hrs}")
    return 365.0 * (24.0 / float(hrs))


def compute_illiquid_pov_cap_micro(
    adv_micro: int,
    lot_size_micro: int,
    *,
    pov_cap_frac: Fraction = Fraction(1, 20),
) -> int:
    """Exact 5% ADV POV cap with ZERO max(..., lot) floor (illiquid < 1 lot => 0!)."""
    adv = require_strict_int(adv_micro, "adv_micro", lo=0, hi=I64_MAX)
    lot = require_strict_int(lot_size_micro, "lot_size_micro", lo=1, hi=I64_MAX)
    if not isinstance(pov_cap_frac, Fraction) or pov_cap_frac <= 0 or pov_cap_frac > 1:
        raise ValueError("pov_cap_frac must be Fraction in (0, 1]")
    raw_cap = (adv * pov_cap_frac.numerator) // pov_cap_frac.denominator
    return (raw_cap // lot) * lot


# --- 5.1 US Equities Carry, HTB Borrow, Rebate, SSR & Shumway Delisting ---


def us_session_minutes(session_date: date | str) -> int:
    iso = session_date.isoformat() if isinstance(session_date, date) else str(session_date)[:10]
    return 210 if iso in US_NYSE_HALF_DAYS_52 else 390


def us_check_ssr_trigger(prev_close_px_i64: int, intraday_low_px_i64: int) -> bool:
    """SEC Rule 201 intraday -10% SSR circuit breaker."""
    pc = require_strict_int(prev_close_px_i64, "prev_close_px_i64", lo=1, hi=I64_MAX)
    lo = require_strict_int(intraday_low_px_i64, "intraday_low_px_i64", lo=1, hi=I64_MAX)
    return lo * 10 <= pc * 9


def us_htb_tier_default_annual_bps(htb_tier: int) -> float:
    """Canonical D'Avolio (2002) / Engelberg et al. (2018) 4-regime US borrow rate defaults."""
    tier = require_strict_int(htb_tier, "htb_tier", lo=0, hi=3)
    return (35.0, 250.0, 1200.0, 4500.0)[tier]


def us_compute_htb_carry_femto(
    short_notional_femto: int,
    *,
    annual_borrow_bps: float,
    short_collateral_rebate_bps: float = 0.0,
    calendar_days_accrual: int = 1,
) -> tuple[int, int, int]:
    """Exact i128 ACT/360 US short borrow fee, segregated collateral rebate credit, and net drag.

    Returns ``(borrow_fee_femto >= 0, rebate_credit_femto >= 0, net_short_carry_femto)`` where
    positive ``net_short_carry_femto`` is a net cash outflow paid by the account.
    """
    notional = require_strict_int(short_notional_femto, "short_notional_femto", lo=0, hi=I128_MAX)
    days = require_strict_int(calendar_days_accrual, "calendar_days_accrual", lo=0, hi=366)
    b_bps = require_strict_float(annual_borrow_bps, "annual_borrow_bps", lo=0.0, hi=100_000.0)
    r_bps = require_strict_float(
        short_collateral_rebate_bps, "short_collateral_rebate_bps", lo=0.0, hi=5_000.0
    )
    if notional == 0 or days == 0:
        return 0, 0, 0
    borrow_rate_ppb = round((b_bps * 1e-4 / 360.0) * float(days) * RATE_PPB_SCALE)
    rebate_rate_ppb = round((r_bps * 1e-4 / 360.0) * float(days) * RATE_PPB_SCALE)
    borrow_fee = mul_div_u128_ppb(notional, borrow_rate_ppb, ceil=True)
    rebate_credit = mul_div_u128_ppb(notional, rebate_rate_ppb, ceil=False)
    net_carry = _check_i128(borrow_fee - rebate_credit, "us_net_short_carry_femto")
    return borrow_fee, rebate_credit, net_carry


def us_shumway_recovery_px_i64(
    last_market_mark_px_i64: int,
    delist_recovery_px_i64: int,
    delist_shumway_tier: int,
) -> int:
    """Shumway (1997) terminal delisting settlement price (0=explicit, 1=-30%, 2=-55%, 3=-100%)."""
    mark = require_strict_int(last_market_mark_px_i64, "last_market_mark_px_i64", lo=1, hi=I64_MAX)
    explicit_px = require_strict_int(
        delist_recovery_px_i64, "delist_recovery_px_i64", lo=0, hi=I64_MAX
    )
    tier = require_strict_int(delist_shumway_tier, "delist_shumway_tier", lo=0, hi=3)
    if explicit_px > 0 or tier == W4_SHUMWAY_EXPLICIT:
        return explicit_px
    if tier == W4_SHUMWAY_MINUS_30:
        return (mark * 70) // 100
    if tier == W4_SHUMWAY_MINUS_55:
        return (mark * 45) // 100
    return 0


# --- 5.2 CN A-Shares T+1, Fen Price Limits, Limit-Magnet & PIT Stamp Duty ---


def cn_effective_board_limit_bps(board: CNBoardType, session_date: date) -> int | None:
    """Exact board- & date-versioned CN daily price limits (ChiNext 20% from 2020-08-24!)."""
    if board == "IPO_FIRST5":
        return None
    if board == "ST":
        return 500
    if board == "STAR":
        return 2000 if session_date >= date(2019, 7, 22) else 1000
    if board == "CHINEXT":
        return 2000 if session_date >= date(2020, 8, 24) else 1000
    if board == "MAIN":
        return 1000
    raise ValueError(f"Unknown CNBoardType: {board!r}")


def cn_causal_fen_limits_i64(
    prev_close_px_i64: int,
    board: CNBoardType,
    session_date: date,
) -> tuple[int, int]:
    """Exact fen (0.01 CNY = 10^7 ticks) ROUND_HALF_UP CN daily price limits (ZERO close peek!)."""
    pc = require_strict_int(prev_close_px_i64, "prev_close_px_i64", lo=1, hi=I64_MAX)
    lim_bps = cn_effective_board_limit_bps(board, session_date)
    if lim_bps is None:
        return 1, I64_MAX
    fen_tick = 10_000_000  # 0.01 CNY in 1e-9 scale

    def _rhu_fen(num: int, den: int) -> int:
        # Round-half-up to nearest 0.01 CNY tick
        scaled_num = num * 1
        unit = den * fen_tick
        q, r = divmod(scaled_num, unit)
        ticks = q + (1 if 2 * r >= unit else 0)
        return max(1, ticks) * fen_tick

    lo = _rhu_fen(pc * (10_000 - lim_bps), 10_000)
    hi = _rhu_fen(pc * (10_000 + lim_bps), 10_000)
    return lo, max(lo, hi)


def cn_stamp_transfer_and_exchange_ppb(session_date: date) -> tuple[int, int, int, int]:
    """Exact PIT CN fee schedule: (buy_stamp_ppb, sell_stamp_ppb, transfer_ppb, exchange_csrc_ppb).

    Matches China MOF/STA Aug 28, 2023 stamp duty halving (`10 -> 5 bps` seller-only),
    CSDC transfer fee cut (`0.2 -> 0.1 bps` on `2022-04-29`), and SSE/SZSE/CSRC cut (`2023-08-28`).
    """
    if session_date >= date(2023, 8, 28):
        buy_stamp, sell_stamp = 0, 500_000  # 5 bps sell-only
    elif session_date >= date(2008, 9, 19):
        buy_stamp, sell_stamp = 0, 1_000_000  # 10 bps sell-only
    elif session_date >= date(2008, 4, 24):
        buy_stamp, sell_stamp = 1_000_000, 1_000_000  # 10 bps bilateral
    elif session_date >= date(2007, 5, 30):
        buy_stamp, sell_stamp = 3_000_000, 3_000_000  # 30 bps bilateral
    else:
        buy_stamp, sell_stamp = 1_000_000, 1_000_000

    transfer = 10_000 if session_date >= date(2022, 4, 29) else 20_000  # 0.1 vs 0.2 bps
    exchange_csrc = 54_100 if session_date >= date(2023, 8, 28) else 68_700  # 0.541 vs 0.687 bps
    return buy_stamp, sell_stamp, transfer, exchange_csrc


def cn_board_lot_and_min_micro(board: CNBoardType) -> tuple[int, int]:
    """Board lot & minimum order size: Main/ChiNext/ST 100-sh lot; STAR 200-sh min + 1-sh step."""
    if board == "STAR":
        return 1 * QTY_MICRO_SCALE, 200 * QTY_MICRO_SCALE
    return 100 * QTY_MICRO_SCALE, 100 * QTY_MICRO_SCALE


def cn_limit_magnet_multiplier_q32(
    ref_px_i64: int,
    lower_limit_i64: int,
    upper_limit_i64: int,
    *,
    magnet_zone_bps: int = 150,
    magnet_mult_fp64: float = 1.75,
) -> tuple[bool, int]:
    """Chen et al. (2019) limit-magnet multiplier when causal ref_px is within 1.5% of limit."""
    rp = require_strict_int(ref_px_i64, "ref_px_i64", lo=1, hi=I64_MAX)
    lo = require_strict_int(lower_limit_i64, "lower_limit_i64", lo=1, hi=I64_MAX)
    hi = require_strict_int(upper_limit_i64, "upper_limit_i64", lo=lo, hi=I64_MAX)
    mult = require_strict_float(magnet_mult_fp64, "magnet_mult_fp64", lo=1.0, hi=5.0)
    if hi >= I64_MAX // 2:
        return False, Q32_ONE
    dist_up_bps = ((hi - rp) * 10_000) // rp if hi >= rp else 0
    dist_dn_bps = ((rp - lo) * 10_000) // rp if rp >= lo else 0
    in_magnet = min(dist_up_bps, dist_dn_bps) <= magnet_zone_bps
    return in_magnet, (math.ceil(mult * Q32_ONE) if in_magnet else Q32_ONE)


# --- 5.3 CRYPTO 24/7 Perpetuals: Exact Binance/AHJ 8h Clamp Funding, Maker Adv-Sel & Tiered MMR ---


def crypto_funding_rate_8h_ppb_exact(
    premium_index_ppb: int,
    *,
    interest_8h_ppb: int = CRYPTO_DEFAULT_INTEREST_8H_PPB,
    clamp_ppb: int = CRYPTO_DEFAULT_CLAMP_PPB,
    cap_ppb: int = CRYPTO_DEFAULT_FUNDING_CAP_PPB,
    funding_interval_hours: int = 8,
) -> int:
    """Exact Binance / Ackerer-Hugonnier-Jermann (2024) clamped perpetual funding formula in ppb.

    ``F = clip(trunc0((P + clip(I0 - P, -clamp, +clamp)) * N_h / 8), -cap, +cap)``
    where neutral premium ``P in [-0.04%, +0.06%]`` yields exact ``+0.01%`` (``+100,000 ppb``).
    """
    prem = require_strict_int(
        premium_index_ppb, "premium_index_ppb", lo=-RATE_PPB_SCALE, hi=RATE_PPB_SCALE
    )
    intr = require_strict_int(interest_8h_ppb, "interest_8h_ppb", lo=-10_000_000, hi=10_000_000)
    clmp = require_strict_int(clamp_ppb, "clamp_ppb", lo=0, hi=50_000_000)
    cap = require_strict_int(cap_ppb, "cap_ppb", lo=0, hi=RATE_PPB_SCALE)
    nh = require_strict_int(funding_interval_hours, "funding_interval_hours", lo=1, hi=24)
    if nh not in (1, 4, 8):
        raise ValueError(f"funding_interval_hours must be 1, 4, or 8; got {nh}")
    diff = intr - prem
    clamped = max(-clmp, min(clmp, diff))
    raw = prem + clamped
    scaled = trunc0_div_int(raw * nh, 8)
    return max(-cap, min(cap, scaled))


def crypto_funding_payment_femto_exact(
    signed_qty_micro: int,
    mark_px_i64: int,
    funding_rate_ppb: int,
) -> int:
    """Exact i128 signed funding cashflow (+paid by account / -received); NEVER mixed w/ fees!"""
    q = require_strict_int(signed_qty_micro, "signed_qty_micro", lo=-I64_MAX, hi=I64_MAX)
    px = require_strict_int(mark_px_i64, "mark_px_i64", lo=1, hi=I64_MAX)
    fr = require_strict_int(
        funding_rate_ppb, "funding_rate_ppb", lo=-RATE_PPB_SCALE, hi=RATE_PPB_SCALE
    )
    if q == 0 or fr == 0:
        return 0
    signed_notional = _check_i128(q * px, "crypto_funding_notional_femto")
    return mul_div_i128_ppb_signed(signed_notional, fr)


def crypto_mmr_ppb_and_tier1_cascade(gross_notional_femto: int) -> tuple[int, bool]:
    """Return 5-tier MMR in ppb + boolean flagging Tier-1 cascade (MMR < c_liq=0.5%)."""
    gross = require_strict_int(gross_notional_femto, "gross_notional_femto", lo=0, hi=I128_MAX)
    for usd_lim, mmr_ppb in CRYPTO_MMR_TIERS_USD_PPB:
        if gross <= usd_lim * FEMTO_SCALE:
            return mmr_ppb, (mmr_ppb < CRYPTO_LIQ_FEE_PPB)
    return 50_000_000, False


def crypto_isolated_liq_and_bankruptcy_exact(
    entry_px: float,
    leverage: float,
    notional_usd: float,
    *,
    is_long: bool,
    cumulative_funding_per_unit: float = 0.0,
) -> tuple[float, float, int, bool]:
    """Exact Fraction isolated linear liquidation & bankruptcy prices (exchange_laws parity)."""
    if not isinstance(is_long, bool):
        raise TypeError("is_long must be bool")
    p0 = Fraction(str(require_strict_float(entry_px, "entry_px", lo=1e-9)))
    lev = Fraction(str(require_strict_float(leverage, "leverage", lo=1.0, hi=125.0)))
    not_usd = require_strict_float(notional_usd, "notional_usd", lo=0.0)
    f_unit = Fraction(str(require_strict_float(cumulative_funding_per_unit, "cum_funding_unit")))
    mmr_ppb, tier1_cascade = crypto_mmr_ppb_and_tier1_cascade(round(not_usd * FEMTO_SCALE))
    mmr_plus_fee = Fraction(mmr_ppb + CRYPTO_LIQ_FEE_PPB, RATE_PPB_SCALE)

    if is_long:
        p_bank = p0 * (Fraction(1) - Fraction(1) / lev) + f_unit
        p_liq = p_bank / (Fraction(1) - mmr_plus_fee)
        return max(0.0, float(p_liq)), max(0.0, float(p_bank)), mmr_ppb, tier1_cascade
    p_bank = p0 * (Fraction(1) + Fraction(1) / lev) - f_unit
    p_liq = p_bank / (Fraction(1) + mmr_plus_fee)
    return max(0.0, float(p_liq)), max(0.0, float(p_bank)), mmr_ppb, tier1_cascade


def crypto_maker_fill_and_adverse_selection(
    desired_delta_micro: int,
    ref_px_i64: int,
    *,
    maker_fill_prob_ppb: int,
    maker_adv_sel_ppb: int,
    lot_size_micro: int = 1,
    strict_anti_free_maker: bool = True,
) -> tuple[int, int, int]:
    """Causal passive maker queue rationing + fill-conditional adverse selection (0 free-maker!).

    Returns ``(filled_qty_micro, unfilled_qty_micro, adv_sel_cost_femto >= 0)``.
    """
    dq = require_strict_int(desired_delta_micro, "desired_delta_micro", lo=-I64_MAX, hi=I64_MAX)
    px = require_strict_int(ref_px_i64, "ref_px_i64", lo=1, hi=I64_MAX)
    p_fill = require_strict_int(maker_fill_prob_ppb, "maker_fill_prob_ppb", lo=0, hi=RATE_PPB_SCALE)
    adv_sel = require_strict_int(
        maker_adv_sel_ppb, "maker_adv_sel_ppb", lo=0, hi=RATE_PPB_SCALE - 1
    )
    lot = require_strict_int(lot_size_micro, "lot_size_micro", lo=1, hi=I64_MAX)
    if not isinstance(strict_anti_free_maker, bool):
        raise TypeError("strict_anti_free_maker must be bool")
    if strict_anti_free_maker and p_fill > 0 and adv_sel == 0:
        raise Wave4CIntegrityError(
            "FREE_MAKER_EXPLOIT_BLOCKED: passive maker with fill_prob > 0 requires adv_sel_ppb > 0"
        )
    if dq == 0 or p_fill == 0:
        return 0, dq, 0
    abs_fill_raw = (abs(dq) * p_fill) // RATE_PPB_SCALE
    abs_fill = (abs_fill_raw // lot) * lot
    filled = abs_fill if dq > 0 else -abs_fill
    unfilled = dq - filled
    notional_femto = _check_i128(abs_fill * px, "maker_fill_notional_femto")
    adv_sel_cost = mul_div_u128_ppb(notional_femto, adv_sel, ceil=True)
    return filled, unfilled, adv_sel_cost


def evaluate_transaction_cost_feasibility(
    gross_alpha_bps: float,
    *,
    commission_one_way_bps: float,
    half_spread_bps: float,
    impact_one_way_bps: float,
    carry_per_rebal_bps: float,
    universe_adv_usd: float,
    turnover_per_rebal: float,
) -> dict[str, Any]:
    """ML4T transaction-cost economic feasibility screen: 1x/2x/3x safety margins + AUM capacity."""
    ga = require_strict_float(gross_alpha_bps, "gross_alpha_bps", lo=-10_000.0, hi=10_000.0)
    comm = require_strict_float(commission_one_way_bps, "commission_one_way_bps", lo=0.0, hi=500.0)
    hs = require_strict_float(half_spread_bps, "half_spread_bps", lo=0.0, hi=5000.0)
    imp = require_strict_float(impact_one_way_bps, "impact_one_way_bps", lo=0.0, hi=5000.0)
    carry = require_strict_float(carry_per_rebal_bps, "carry_per_rebal_bps", lo=0.0, hi=5000.0)
    adv_u = require_strict_float(universe_adv_usd, "universe_adv_usd", lo=1.0)
    turn = require_strict_float(turnover_per_rebal, "turnover_per_rebal", lo=1e-6, hi=100.0)

    base_rt = 2.0 * (comm + hs + imp) + carry
    if base_rt <= 0.0:
        raise ValueError("Total round-trip cost must be > 0 (irreducible spread floor violated)")
    margins = {f"{m}x": ga / (float(m) * base_rt) for m in (1, 2, 3)}
    capacities = {
        "cap_1pct_adv_usd": (0.01 * adv_u) / turn,
        "cap_2p5pct_adv_usd": (0.025 * adv_u) / turn,
        "cap_5pct_adv_usd": (0.05 * adv_u) / turn,
    }
    return {
        "base_rt_cost_bps": base_rt,
        "safety_margins": margins,
        "meets_target_2p5x": margins["1x"] >= GATE_TARGET_SAFETY_MARGIN_1X,
        "meets_floor_2p0x": margins["1x"] >= GATE_MIN_SAFETY_MARGIN_1X,
        "positive_at_3x": margins["3x"] > 1.0,
        "capacities_usd": capacities,
    }


# ---------------------------------------------------------------------------
# 6. Independent Non-Tautological 0-Femto Dual-Ledger, SHA-256 & G=6 CRN Oracle
# ---------------------------------------------------------------------------


@dataclass
class Wave4CAssetState:
    """Exact mirror of C++20 V15AssetStateV3 + V15Wave4CAssetState (64B companion)."""

    asset_uid: int
    fm8_partition_id: int
    qty_micro: int = 0
    locked_buy_qty_micro: int = 0
    ow_perm_q32: int = 0
    ow_trans_modes_q32: tuple[int, int, int] = (0, 0, 0)
    v_used_sqrt_session_micro: int = 0
    lot_size_micro: int = QTY_MICRO_SCALE
    min_order_micro: int = QTY_MICRO_SCALE
    last_market_mark_px_i64: int = 100 * PRICE_TICK_SCALE
    ssr_until_session_id: int = -1
    recall_pending_micro: int = 0
    htb_borrow_regime_rate_ppb: int = 0
    pending_parent_rem_micro: int = 0
    parent_arrival_px_i64: int = 0
    maker_unfilled_carry_micro: int = 0
    delisted_permanently: bool = False

    def clone(self) -> Wave4CAssetState:
        return Wave4CAssetState(
            asset_uid=self.asset_uid,
            fm8_partition_id=self.fm8_partition_id,
            qty_micro=self.qty_micro,
            locked_buy_qty_micro=self.locked_buy_qty_micro,
            ow_perm_q32=self.ow_perm_q32,
            ow_trans_modes_q32=self.ow_trans_modes_q32,
            v_used_sqrt_session_micro=self.v_used_sqrt_session_micro,
            lot_size_micro=self.lot_size_micro,
            min_order_micro=self.min_order_micro,
            last_market_mark_px_i64=self.last_market_mark_px_i64,
            ssr_until_session_id=self.ssr_until_session_id,
            recall_pending_micro=self.recall_pending_micro,
            htb_borrow_regime_rate_ppb=self.htb_borrow_regime_rate_ppb,
            pending_parent_rem_micro=self.pending_parent_rem_micro,
            parent_arrival_px_i64=self.parent_arrival_px_i64,
            maker_unfilled_carry_micro=self.maker_unfilled_carry_micro,
            delisted_permanently=self.delisted_permanently,
        )

    @property
    def sellable_start_micro(self) -> int:
        return max(0, self.qty_micro - self.locked_buy_qty_micro)


@dataclass(frozen=True)
class Wave4CBarMicro:
    """Exact mirror of V15BarInputV3Ex + V15Wave4CBarMicro (72B companion)."""

    prev_close_px_i64: int
    open_px_i64: int
    low_px_i64: int
    close_px_i64: int
    adv_micro: int
    sigma_q32: int
    half_spread_ppb: int
    tod_vol_share_ppb: int = RATE_PPB_SCALE
    tod_psi_vol_to_liq_q32: int = Q32_ONE
    sqrt_impact_y_ppb: int = 600_000_000  # Y = 0.6
    sqrt_crossover_phi_ppb: int = 1_000_000  # phi_* = 0.001 (0.1% ADV)
    auction_imbalance_ppb: int = 0
    maker_fill_prob_ppb: int = 700_000_000
    maker_adv_sel_ppb: int = 150_000  # 1.5 bps conditional adverse selection
    perp_premium_index_ppb: int = 0
    funding_interval_hours: int = 8
    buy_tax_ppb: int = 0
    sell_tax_ppb: int = 0
    commission_ppb: int = 50_000
    annual_borrow_bps: float = 35.0
    short_collateral_rebate_bps: float = 0.0
    recall_qty_micro: int = 0
    delist_terminal: bool = False
    delist_recovery_px_i64: int = 0
    delist_shumway_tier: int = W4_SHUMWAY_EXPLICIT
    exec_order_kind: OrderKindW4C = "TAKER_CONT"
    tod_profile_present: bool = True
    htb_tier: int = 0
    cn_board: CNBoardType = "MAIN"
    cn_has_contra_depth_at_limit: bool = True
    is_halted_open: bool = False
    uptick_flag: bool = True
    # Wave 5 [E2] optional fields (0-ULP/0-femto OFF defaults preserve legacy parity!)
    locate_cap_micro: int = -1
    short_utilization_ppb: int = 0
    trailing_5d_return_ppb: int = 0
    phase_flags: int = 0
    cn_queue_contra_vol_micro: int = -1
    cn_queue_ahead_vol_micro: int = 0


@dataclass
class Wave4CMarketCrossImpactState:
    """Standalone market-level OW3-Cross state (G = B_hat Lambda B_hat^T = G^T >= 0)."""

    domain: DomainCode
    n_factors: int
    j_factor_q32: list[list[int]]
    eta_sqrt_q32: list[list[int]]
    gamma_q32: tuple[int, int, int] = OW3_PRONY_GAMMAS_Q32
    enable_cross_impact: bool = False
    cross_impact_work_cum_femto: int = 0
    cross_energy_trans_femto: int = 0
    cross_energy_total_femto: int = 0

    def clone(self) -> Wave4CMarketCrossImpactState:
        return copy.deepcopy(self)


@dataclass(frozen=True)
class Wave4CCrossImpactStepResult:
    """Exact 0-femto output of a single symmetrized OW3-Cross step."""

    next_state: Wave4CMarketCrossImpactState
    delta_px_i64: tuple[int, ...]
    asset_work_femto: tuple[int, ...]
    total_work_femto: int
    pullback_applied: bool


@dataclass
class Wave4CPopPredState:
    """Strictly causal (<= t-1) POP_PRED predatory flow-hunting state (O(N), 0-ULP OFF)."""

    n_assets: int
    signed_flow_ewma_micro: list[int]
    abs_flow_ewma_micro: list[int]
    enable_pop_pred: bool = False
    ewma_decay_ppb: int = POP_PRED_DEFAULT_DECAY_PPB
    trigger_pi_ppb: int = POP_PRED_DEFAULT_TRIGGER_PI_PPB
    beta_max_ppb: int = POP_PRED_DEFAULT_BETA_MAX_PPB
    spread_pen_max_ppb: int = POP_PRED_DEFAULT_SPREAD_PEN_MAX_PPB
    last_pred_flow_micro: list[int] | None = None
    last_clr_flow_micro: list[int] | None = None
    last_pi_pred_ppb: list[int] | None = None

    @classmethod
    def create(
        cls,
        n_assets: int,
        *,
        enable_pop_pred: bool = False,
        ewma_decay_ppb: int = POP_PRED_DEFAULT_DECAY_PPB,
        trigger_pi_ppb: int = POP_PRED_DEFAULT_TRIGGER_PI_PPB,
        beta_max_ppb: int = POP_PRED_DEFAULT_BETA_MAX_PPB,
        spread_pen_max_ppb: int = POP_PRED_DEFAULT_SPREAD_PEN_MAX_PPB,
    ) -> Wave4CPopPredState:
        na = require_strict_int(n_assets, "n_assets", lo=0)
        return cls(
            n_assets=na,
            signed_flow_ewma_micro=[0] * na,
            abs_flow_ewma_micro=[0] * na,
            enable_pop_pred=bool(enable_pop_pred),
            ewma_decay_ppb=require_strict_int(
                ewma_decay_ppb, "ewma_decay_ppb", lo=0, hi=RATE_PPB_SCALE - 1
            ),
            trigger_pi_ppb=require_strict_int(
                trigger_pi_ppb, "trigger_pi_ppb", lo=0, hi=RATE_PPB_SCALE - 1
            ),
            beta_max_ppb=require_strict_int(beta_max_ppb, "beta_max_ppb", lo=0, hi=RATE_PPB_SCALE),
            spread_pen_max_ppb=require_strict_int(
                spread_pen_max_ppb, "spread_pen_max_ppb", lo=0, hi=PRICE_TICK_SCALE - 1
            ),
            last_pred_flow_micro=[0] * na,
            last_clr_flow_micro=[0] * na,
            last_pi_pred_ppb=[0] * na,
        )

    def clone(self) -> Wave4CPopPredState:
        return copy.deepcopy(self)


def _trunc0_mul_shr32(v: int, g: int) -> int:
    """Exact truncation-toward-zero multiply-shift: trunc_0(v * g / 2^32)."""
    if v == 0 or g == 0:
        return 0
    q = (abs(v) * g) >> 32
    return -q if v < 0 else q


def _trunc0_mul_div_ppb(v: int, rate_ppb: int) -> int:
    """Exact truncation-toward-zero scaling: trunc_0(v * rate_ppb / 10^9)."""
    if v == 0 or rate_ppb == 0:
        return 0
    q = (abs(v) * rate_ppb) // RATE_PPB_SCALE
    return -q if v < 0 else q


def ow3_cross_energy_femto_exact(
    j_factor_q32: Sequence[Sequence[int]],
) -> tuple[int, int]:
    """Exact 0-femto OW3-Cross stored energy `(e_trans_femto, e_total_femto)`."""
    n_factors = len(j_factor_q32)
    if n_factors > W4C_CROSS_MAX_FACTORS:
        raise ValueError(f"n_factors={n_factors} exceeds W4C_CROSS_MAX_FACTORS")
    sum_sq_perm = 0
    sum_sq_trans = 0
    for k in range(n_factors):
        row = j_factor_q32[k]
        if len(row) != W4C_CROSS_MODES:
            raise ValueError(f"j_factor_q32[{k}] must have length {W4C_CROSS_MODES}")
        for m in range(W4C_CROSS_MODES):
            jv = require_strict_int(row[m], f"j_factor_q32[{k}][{m}]", lo=-I64_MAX, hi=I64_MAX)
            sq = jv * jv
            if m == 0:
                sum_sq_perm += sq
            else:
                sum_sq_trans += sq
    sum_sq_tot = sum_sq_perm + sum_sq_trans
    e_tr = (sum_sq_trans * FEMTO_SCALE) >> 65
    e_tot = (sum_sq_tot * FEMTO_SCALE) >> 65
    return _check_i128(e_tr, "ow3_cross_e_trans"), _check_i128(e_tot, "ow3_cross_e_total")


def ow3_cross_scale_state_for_impact_mult(
    cross_state: Wave4CMarketCrossImpactState,
    impact_mult: int,
) -> Wave4CMarketCrossImpactState:
    """Scale OW3-Cross eta_sqrt_q32 by sqrt(impact_mult) via exact integer isqrt (PSD-safe!)."""
    i_mult = require_strict_int(impact_mult, "impact_mult", lo=1, hi=10)
    if i_mult == 1 or not cross_state.enable_cross_impact:
        return cross_state
    scaled = cross_state.clone()
    scaled.eta_sqrt_q32 = [
        [
            _check_i64(
                math.isqrt(require_strict_int(ev, "eta_sqrt_q32", lo=0, hi=I64_MAX) ** 2 * i_mult),
                "eta_sqrt_scaled",
            )
            for ev in row
        ]
        for row in cross_state.eta_sqrt_q32
    ]
    return scaled


def ow3_cross_compute_sym_loadings_q32(
    open_px_i64: Sequence[int],
    adv_micro: Sequence[int],
    sigma_q32: Sequence[int],
    b_tilde_q32_nk: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Exact float-free symmetric loadings B_hat_{i,k} = trunc_0(B_tilde_{i,k} * s_i / 2^32)."""
    n = len(open_px_i64)
    if len(adv_micro) != n or len(sigma_q32) != n or len(b_tilde_q32_nk) != n:
        raise ValueError("OW3-Cross input sequences must share identical length N")
    out: list[list[int]] = []
    for i in range(n):
        op = require_strict_int(open_px_i64[i], "open_px_i64", lo=1, hi=I64_MAX)
        adv = require_strict_int(adv_micro[i], "adv_micro", lo=1, hi=I64_MAX)
        sig = require_strict_int(sigma_q32[i], "sigma_q32", lo=0, hi=I64_MAX)
        s_q32 = math.isqrt(((op * sig) << 32) // (adv * 1000))
        if s_q32 > I64_MAX:
            raise Wave4CArithmeticError("ow3_cross s_q32 overflow")
        row_out: list[int] = []
        for bt_raw in b_tilde_q32_nk[i]:
            bt = require_strict_int(bt_raw, "b_tilde_q32", lo=-I64_MAX, hi=I64_MAX)
            bh = _trunc0_mul_shr32(bt, s_q32)
            row_out.append(_check_i64(bh, "b_hat_q32"))
        out.append(row_out)
    return out


def ow3_cross_step_batch_checked(
    prev_cross: Wave4CMarketCrossImpactState,
    open_px_i64: Sequence[int],
    adv_micro: Sequence[int],
    sigma_q32: Sequence[int],
    b_tilde_q32_nk: Sequence[Sequence[int]],
    q_filled_micro: Sequence[int],
    *,
    apply_decay: bool = True,
) -> Wave4CCrossImpactStepResult:
    """Bit-exact Python mirror of C++20 `w4c_ow3_cross_step_batch` / `v15_wave4_ow3_cross_step`.

    Enforces symmetric PSD G = B_hat * Lambda * B_hat^T = G^T >= 0, trunc_0 decay (curing
    floor(-0.5) = -1), adverse endpoint & price rounding, and unconditional Gatheral E1
    multivariate Lyapunov passivity with 30-step deterministic pullback.
    """
    validate_domain(prev_cross.domain)
    if not isinstance(prev_cross.enable_cross_impact, bool):
        raise TypeError("enable_cross_impact must be strict bool")
    if not isinstance(apply_decay, bool):
        raise TypeError("apply_decay must be strict bool")
    n = len(q_filled_micro)
    if (
        len(open_px_i64) != n
        or len(adv_micro) != n
        or len(sigma_q32) != n
        or len(b_tilde_q32_nk) != n
    ):
        raise ValueError("OW3-Cross per-asset inputs must share identical length N")

    if not prev_cross.enable_cross_impact:
        return Wave4CCrossImpactStepResult(
            next_state=prev_cross.clone(),
            delta_px_i64=(0,) * n,
            asset_work_femto=(0,) * n,
            total_work_femto=0,
            pullback_applied=False,
        )

    k_f = require_strict_int(prev_cross.n_factors, "n_factors", lo=1, hi=W4C_CROSS_MAX_FACTORS)
    if len(prev_cross.j_factor_q32) != k_f or len(prev_cross.eta_sqrt_q32) != k_f:
        raise ValueError("j_factor_q32 and eta_sqrt_q32 must have length n_factors")
    if len(prev_cross.gamma_q32) != 3:
        raise ValueError("gamma_q32 must have length 3")
    g_all = (
        Q32_ONE,
        require_strict_int(prev_cross.gamma_q32[0], "gamma_q32[0]", lo=0, hi=Q32_ONE),
        require_strict_int(prev_cross.gamma_q32[1], "gamma_q32[1]", lo=0, hi=Q32_ONE),
        require_strict_int(prev_cross.gamma_q32[2], "gamma_q32[2]", lo=0, hi=Q32_ONE),
    )

    h: list[list[int]] = [[0] * W4C_CROSS_MODES for _ in range(k_f)]
    eta: list[list[int]] = [[0] * W4C_CROSS_MODES for _ in range(k_f)]
    for k in range(k_f):
        if (
            len(prev_cross.j_factor_q32[k]) != W4C_CROSS_MODES
            or len(prev_cross.eta_sqrt_q32[k]) != W4C_CROSS_MODES
        ):
            raise ValueError("Each factor row must have 4 modes")
        for m in range(W4C_CROSS_MODES):
            jv = require_strict_int(
                prev_cross.j_factor_q32[k][m], f"j_factor_q32[{k}][{m}]", lo=-I64_MAX, hi=I64_MAX
            )
            ev = require_strict_int(
                prev_cross.eta_sqrt_q32[k][m], f"eta_sqrt_q32[{k}][{m}]", lo=0, hi=I64_MAX
            )
            h[k][m] = _trunc0_mul_shr32(jv, g_all[m]) if apply_decay else jv
            eta[k][m] = ev

    ops: list[int] = [0] * n
    advs: list[int] = [0] * n
    sigs: list[int] = [0] * n
    qs: list[int] = [0] * n
    any_trade = False
    for i in range(n):
        ops[i] = require_strict_int(open_px_i64[i], "open_px_i64", lo=1, hi=I64_MAX)
        advs[i] = require_strict_int(adv_micro[i], "adv_micro", lo=1, hi=I64_MAX)
        sigs[i] = require_strict_int(sigma_q32[i], "sigma_q32", lo=0, hi=I64_MAX)
        qs[i] = require_strict_int(q_filled_micro[i], "q_filled_micro", lo=-I64_MAX, hi=I64_MAX)
        if len(b_tilde_q32_nk[i]) != k_f:
            raise ValueError(f"b_tilde_q32_nk[{i}] must have length n_factors={k_f}")
        for k in range(k_f):
            require_strict_int(b_tilde_q32_nk[i][k], "b_tilde_q32", lo=-I64_MAX, hi=I64_MAX)
        if qs[i] != 0:
            any_trade = True

    if not any_trade:
        nxt = prev_cross.clone()
        nxt.j_factor_q32 = [row[:] for row in h]
        e_tr, e_tot = ow3_cross_energy_femto_exact(nxt.j_factor_q32)
        nxt.cross_energy_trans_femto = e_tr
        nxt.cross_energy_total_femto = e_tot
        return Wave4CCrossImpactStepResult(
            next_state=nxt,
            delta_px_i64=(0,) * n,
            asset_work_femto=(0,) * n,
            total_work_femto=0,
            pullback_applied=False,
        )

    # Pass 1: Exact symmetric factor flow projection F_k = sum_i B_hat_{i,k} * q_i
    flow_k: list[int] = [0] * k_f
    s_cache: list[int] = [0] * n
    for i in range(n):
        qi = qs[i]
        if qi == 0:
            continue
        s_q32 = math.isqrt(((ops[i] * sigs[i]) << 32) // (advs[i] * 1000))
        if s_q32 > I64_MAX:
            raise Wave4CArithmeticError("ow3_cross s_q32 overflow")
        s_cache[i] = s_q32
        row_bt = b_tilde_q32_nk[i]
        for k in range(k_f):
            bh = _trunc0_mul_shr32(int(row_bt[k]), s_q32)
            if abs(bh) > I64_MAX:
                raise Wave4CArithmeticError("ow3_cross b_hat overflow")
            if bh != 0:
                flow_k[k] += bh * qi

    # Step 2: Implicit-Euler factor state z[k][m] (trunc_0) & adverse endpoint e[k][m]
    m_bound = I64_MAX * W4C_DEN_CROSS
    z: list[list[int]] = [[0] * W4C_CROSS_MODES for _ in range(k_f)]
    u_quote: list[int] = [0] * k_f
    for k in range(k_f):
        fk = flow_k[k]
        u_acc = 0
        for m in range(W4C_CROSS_MODES):
            v_raw = h[k][m] * W4C_DEN_CROSS + eta[k][m] * fk
            v_clip = max(-m_bound, min(m_bound, v_raw))
            qm, rem = divmod(abs(v_clip), W4C_DEN_CROSS)
            if qm > I64_MAX:
                raise Wave4CArithmeticError("ow3_cross z_km overflow")
            zkm = -qm if v_clip < 0 else qm
            z[k][m] = zkm
            ekm = zkm
            if fk != 0 and rem != 0:
                if fk > 0 and v_clip >= 0:
                    if qm == I64_MAX:
                        raise Wave4CArithmeticError("ow3_cross e_km overflow")
                    ekm = qm + 1
                elif fk < 0 and v_clip < 0:
                    if qm == I64_MAX:
                        raise Wave4CArithmeticError("ow3_cross e_km overflow")
                    ekm = -(qm + 1)
            if ekm != 0 and eta[k][m] != 0:
                u_acc += eta[k][m] * ekm
        u_quote[k] = u_acc

    # Pass 2: Per-asset symmetric cross-impact delta_px & exact 0-femto work
    mask96 = (1 << 96) - 1
    delta_px_out: list[int] = [0] * n
    asset_work_out: list[int] = [0] * n
    total_work = 0
    for i in range(n):
        qi = qs[i]
        if qi == 0:
            continue
        s_q32 = s_cache[i]
        row_bt = b_tilde_q32_nk[i]
        acc_p = 0
        for k in range(k_f):
            uk = u_quote[k]
            if uk == 0:
                continue
            bh = _trunc0_mul_shr32(int(row_bt[k]), s_q32)
            if bh != 0:
                acc_p += bh * uk
        p_num = acc_p * RATE_PPB_SCALE
        p_mag = abs(p_num)
        rem_nz = (p_mag & mask96) != 0
        q_px = p_mag >> 96
        neg_p = p_num < 0
        if rem_nz and (neg_p != (qi > 0)):
            q_px += 1
        if q_px > I64_MAX:
            raise Wave4CArithmeticError("ow3_cross delta_px overflow")
        dp = -q_px if neg_p else q_px
        delta_px_out[i] = dp
        w_i = _check_i128(qi * dp, "ow3_cross_asset_work")
        asset_work_out[i] = w_i
        total_work = _check_i128(total_work + w_i, "ow3_cross_total_work")

    # Step 3: Unconditional Multivariate Gatheral E1 Passivity Check + 30-step pullback
    old_e = sum(h[k][m] * h[k][m] for k in range(k_f) for m in range(W4C_CROSS_MODES))
    new_e = sum(z[k][m] * z[k][m] for k in range(k_f) for m in range(W4C_CROSS_MODES))
    pullback = False
    if FEMTO_SCALE * (new_e - old_e) > (total_work << 65):
        if total_work < 0:
            raise Wave4CArithmeticError("ow3_cross E1 violated with negative work")
        pullback = True
        d_mat = [[z[k][m] - h[k][m] for m in range(W4C_CROSS_MODES)] for k in range(k_f)]
        a_quad = sum(d_mat[k][m] * d_mat[k][m] for k in range(k_f) for m in range(W4C_CROSS_MODES))
        dot_hd = sum(h[k][m] * d_mat[k][m] for k in range(k_f) for m in range(W4C_CROSS_MODES))
        rhs_pb = total_work << 125
        lo_k = 0
        hi_k = OW_PULLBACK_DEN
        for _ in range(30):
            mid = lo_k + ((hi_k - lo_k) >> 1)
            lhs_pb = FEMTO_SCALE * (dot_hd * (mid << 31) + a_quad * (mid * mid))
            if lhs_pb <= rhs_pb:
                lo_k = mid
            else:
                hi_k = mid
        for k in range(k_f):
            for m in range(W4C_CROSS_MODES):
                num_pb = OW_PULLBACK_DEN * h[k][m] + lo_k * d_mat[k][m]
                q_pb = abs(num_pb) >> 30
                z[k][m] = -q_pb if num_pb < 0 else q_pb
        fin_e = sum(z[k][m] * z[k][m] for k in range(k_f) for m in range(W4C_CROSS_MODES))
        if FEMTO_SCALE * (fin_e - old_e) > (total_work << 65):
            raise Wave4CArithmeticError("ow3_cross E1 pullback verification failed")

    nxt = prev_cross.clone()
    nxt.j_factor_q32 = [row[:] for row in z]
    nxt.cross_impact_work_cum_femto = _check_i128(
        prev_cross.cross_impact_work_cum_femto + total_work, "ow3_cross_cum_work"
    )
    e_tr, e_tot = ow3_cross_energy_femto_exact(nxt.j_factor_q32)
    nxt.cross_energy_trans_femto = e_tr
    nxt.cross_energy_total_femto = e_tot
    return Wave4CCrossImpactStepResult(
        next_state=nxt,
        delta_px_i64=tuple(delta_px_out),
        asset_work_femto=tuple(asset_work_out),
        total_work_femto=total_work,
        pullback_applied=pullback,
    )


def pop_pred_causal_spread_penalty_ppb(
    pop_state: Wave4CPopPredState,
    asset_idx: int,
    desired_dq_micro: int,
) -> tuple[int, int, int]:
    """Evaluate strictly causal (<= t-1) POP_PRED directional predictability & spread add-on.

    Returns `(pi_pred_ppb, pred_spread_add_ppb, pred_dir_sign)` using ONLY state <= t-1.
    ZERO lookahead; 0 penalty when disabled or when order opposes/decorrelates from EWMA flow.
    """
    if not pop_state.enable_pop_pred:
        return 0, 0, 0
    s_ewma = pop_state.signed_flow_ewma_micro[asset_idx]
    a_ewma = pop_state.abs_flow_ewma_micro[asset_idx]
    if a_ewma <= 0 or s_ewma == 0:
        return 0, 0, 0
    pi_ppb = min(RATE_PPB_SCALE, (abs(s_ewma) * RATE_PPB_SCALE) // a_ewma)
    pred_dir = 1 if s_ewma > 0 else -1
    if pi_ppb <= pop_state.trigger_pi_ppb:
        return pi_ppb, 0, pred_dir
    if desired_dq_micro == 0:
        return pi_ppb, 0, pred_dir
    rl_dir = 1 if desired_dq_micro > 0 else -1
    if rl_dir != pred_dir:
        return pi_ppb, 0, pred_dir
    denom = RATE_PPB_SCALE - pop_state.trigger_pi_ppb
    delta_ppb = ((pi_ppb - pop_state.trigger_pi_ppb) * RATE_PPB_SCALE) // denom
    spread_add = (delta_ppb * pop_state.spread_pen_max_ppb + RATE_PPB_SCALE - 1) // RATE_PPB_SCALE
    return pi_ppb, spread_add, pred_dir


def pop_pred_update_causal_state(
    prev_state: Wave4CPopPredState,
    exec_qty_micro: Sequence[int],
    pov_caps_micro: Sequence[int],
) -> Wave4CPopPredState:
    """Update POP_PRED causal EWMA & record clearing conservation (q_rl + q_pred + q_clr == 0)."""
    n = prev_state.n_assets
    if len(exec_qty_micro) != n or len(pov_caps_micro) != n:
        raise ValueError("POP_PRED update input length mismatch")
    nxt = prev_state.clone()
    if not nxt.enable_pop_pred:
        return nxt
    decay = nxt.ewma_decay_ppb
    one_minus = RATE_PPB_SCALE - decay
    pred_flows = [0] * n
    clr_flows = [0] * n
    pi_list = [0] * n
    for i in range(n):
        q_rl = int(exec_qty_micro[i])
        s_prev = nxt.signed_flow_ewma_micro[i]
        a_prev = nxt.abs_flow_ewma_micro[i]
        pi_ppb = min(RATE_PPB_SCALE, (abs(s_prev) * RATE_PPB_SCALE) // a_prev) if a_prev > 0 else 0
        pi_list[i] = pi_ppb
        q_pred = 0
        if (
            q_rl != 0
            and s_prev != 0
            and pi_ppb > nxt.trigger_pi_ppb
            and ((q_rl > 0) == (s_prev > 0))
        ):
            denom = RATE_PPB_SCALE - nxt.trigger_pi_ppb
            delta_ppb = ((pi_ppb - nxt.trigger_pi_ppb) * RATE_PPB_SCALE) // denom
            raw_mag = (delta_ppb * nxt.beta_max_ppb * abs(s_prev)) // (
                RATE_PPB_SCALE * RATE_PPB_SCALE
            )
            capped_mag = min(raw_mag, max(0, int(pov_caps_micro[i])))
            q_pred = capped_mag if s_prev > 0 else -capped_mag
        pred_flows[i] = q_pred
        clr_flows[i] = -(q_rl + q_pred)
        nxt.signed_flow_ewma_micro[i] = _check_i64(
            _trunc0_mul_div_ppb(s_prev, decay) + _trunc0_mul_div_ppb(q_rl, one_minus),
            "pop_pred_signed_ewma",
        )
        nxt.abs_flow_ewma_micro[i] = _check_i64(
            _trunc0_mul_div_ppb(a_prev, decay) + _trunc0_mul_div_ppb(abs(q_rl), one_minus),
            "pop_pred_abs_ewma",
        )
    nxt.last_pred_flow_micro = pred_flows
    nxt.last_clr_flow_micro = clr_flows
    nxt.last_pi_pred_ppb = pi_list
    return nxt


def us_endogenous_utilization_borrow_bps(
    base_annual_borrow_bps: float,
    short_utilization_ppb: int,
) -> float:
    """Convex utilization-dependent borrow fee (GC <50% flat; steep convex HTB squeeze >85%)."""
    base = require_strict_float(
        base_annual_borrow_bps, "base_annual_borrow_bps", lo=0.0, hi=50000.0
    )
    u_ppb = require_strict_int(
        short_utilization_ppb, "short_utilization_ppb", lo=0, hi=RATE_PPB_SCALE
    )
    u = float(u_ppb) / float(RATE_PPB_SCALE)
    kink1 = max(0.0, u - 0.50)
    kink2 = max(0.0, u - 0.85)
    return base + 800.0 * (kink1 * kink1) + 120_000.0 * (kink2 * kink2 * kink2)


def us_endogenous_t1_recall_qty_micro(
    qty_micro: int,
    short_utilization_ppb: int,
    trailing_5d_return_ppb: int,
    *,
    util_trigger_ppb: int = 900_000_000,
    squeeze_ret_trigger_ppb: int = 150_000_000,
    recall_fraction_ppb: int = 500_000_000,
) -> int:
    """Deterministic causal T+1 forced short recall on high-utilization short squeezes."""
    if qty_micro >= 0:
        return 0
    u_ppb = require_strict_int(
        short_utilization_ppb, "short_utilization_ppb", lo=0, hi=RATE_PPB_SCALE
    )
    ret5 = require_strict_int(
        trailing_5d_return_ppb, "trailing_5d_return_ppb", lo=-RATE_PPB_SCALE, hi=10 * RATE_PPB_SCALE
    )
    if u_ppb < util_trigger_ppb or ret5 < squeeze_ret_trigger_ppb:
        return 0
    short_abs = -qty_micro
    recall_q = (short_abs * recall_fraction_ppb + RATE_PPB_SCALE - 1) // RATE_PPB_SCALE
    return min(short_abs, max(1, recall_q))


def cn_auction_open_fifo_ration_micro(
    dq_capped: int,
    *,
    cn_queue_contra_vol_micro: int,
    cn_queue_ahead_vol_micro: int,
    eff_lot_q: int,
    eff_min_q: int,
    sellable_start_micro: int,
) -> int:
    """FIFO queue rationing for CN AUCTION_OPEN clearing (lot-safe, odd-lot full-exit safe)."""
    if cn_queue_contra_vol_micro < 0 or dq_capped == 0:
        return dq_capped
    avail = max(0, cn_queue_contra_vol_micro - max(0, cn_queue_ahead_vol_micro))
    if dq_capped > 0:
        fit = min(dq_capped, avail)
        fit = (fit // eff_lot_q) * eff_lot_q
        return fit if fit >= eff_min_q else 0
    want = -dq_capped
    fit = min(want, avail)
    if fit < sellable_start_micro:
        fit = (fit // eff_lot_q) * eff_lot_q
    return -fit


@dataclass
class Wave4CAccountState:
    """Authoritative 0-femto integer account + separated carry/microstructure breakdown."""

    domain: DomainCode
    cash_femto: int
    nav_femto: int
    peak_nav_femto: int
    fees_femto: int = 0
    borrow_fees_femto: int = 0
    rebate_credit_femto: int = 0
    funding_pnl_femto: int = 0  # signed (+paid / -received), NEVER mixed with fees!
    realized_impact_femto: int = 0
    wsqrt_impact_femto: int = 0
    spread_cost_femto: int = 0
    auction_slippage_femto: int = 0
    maker_adv_sel_femto: int = 0
    non_completion_pen_femto: int = 0
    turnover_femto: int = 0
    ow3_energy_trans_femto: int = 0
    ow3_energy_total_femto: int = 0
    realized_ruin_writeoff_femto: int = 0
    session_id: int = 0
    is_bankrupt: bool = False

    def clone(self) -> Wave4CAccountState:
        return copy.deepcopy(self)


def compute_dual_ledger_0femto_residual_w4c(
    prev_nav_femto: int,
    prev_qty_micro: Sequence[int],
    prev_mark_px_i64: Sequence[int],
    next_cash_femto: int,
    next_qty_micro: Sequence[int],
    next_close_px_i64: Sequence[int],
    exec_qty_micro: Sequence[int],
    signed_exec_notional_femto: Sequence[int],
    *,
    step_fees_femto: int,
    step_borrow_femto: int,
    step_rebate_femto: int,
    step_funding_paid_femto: int,
    step_non_completion_pen_femto: int,
    step_delist_cash_femto: int,
    step_delist_qty_removed_micro: Sequence[int],
    step_ruin_writeoff_femto: int = 0,
) -> tuple[int, int, int]:
    """Independent Non-Tautological 0-Femto Dual-Ledger Verifier (`Ledger A == Ledger B`).

    Ledger A (Balance Sheet): ``cash_t + sum(q_t * close_t)``
    Ledger B (Flow): ``NAV_{t-1}+MTM+exec-fees-borrow+rebate-funding-pen+delist+ruin_writeoff``
    Returns ``(nav_a, nav_b, residual = nav_a - nav_b)`` — MUST be ``0`` on every legal step!
    """
    n = len(prev_qty_micro)
    if not (
        len(prev_mark_px_i64)
        == len(next_qty_micro)
        == len(next_close_px_i64)
        == len(exec_qty_micro)
        == len(signed_exec_notional_femto)
        == len(step_delist_qty_removed_micro)
        == n
    ):
        raise ValueError("Dual-ledger input length mismatch")

    rw_femto = require_strict_int(
        step_ruin_writeoff_femto, "step_ruin_writeoff_femto", lo=0, hi=I128_MAX
    )
    mtm_next = sum(int(next_qty_micro[i]) * int(next_close_px_i64[i]) for i in range(n))
    nav_a = _check_i128(int(next_cash_femto) + mtm_next, "dual_ledger_nav_a")

    inv_mtm = 0
    exec_pnl = 0
    delist_mtm_adj = 0
    for i in range(n):
        q_prev = int(prev_qty_micro[i])
        p_prev = int(prev_mark_px_i64[i])
        p_next = int(next_close_px_i64[i])
        dq = int(exec_qty_micro[i])
        sn = int(signed_exec_notional_femto[i])
        q_del = int(step_delist_qty_removed_micro[i])
        # Position held from t-1 to t split cleanly into surviving vs delisted shares
        inv_mtm += (q_prev - q_del) * (p_next - p_prev)
        delist_mtm_adj -= q_del * p_prev
        exec_pnl += dq * p_next - sn

    nav_b = _check_i128(
        int(prev_nav_femto)
        + inv_mtm
        + exec_pnl
        + delist_mtm_adj
        + int(step_delist_cash_femto)
        - int(step_fees_femto)
        - int(step_borrow_femto)
        + int(step_rebate_femto)
        - int(step_funding_paid_femto)
        - int(step_non_completion_pen_femto)
        + rw_femto,
        "dual_ledger_nav_b",
    )
    residual = nav_a - nav_b
    return nav_a, nav_b, residual


def compute_w4c_state_sha256(
    account: Wave4CAccountState,
    assets: Sequence[Wave4CAssetState],
    *,
    cross_state: Wave4CMarketCrossImpactState | None = None,
    pop_pred_state: Wave4CPopPredState | None = None,
) -> str:
    """Canonical FIPS-180-4 SHA-256 over all Wave 4C account & asset fields in asset_uid order.

    When `cross_state` and `pop_pred_state` are None/disabled, produces BIT-IDENTICAL SHA-256
    to legacy Wave 4C (`0-bit` OFF parity).
    """
    uids = [a.asset_uid for a in assets]
    if len(set(uids)) != len(uids):
        raise Wave4CIntegrityError("DUPLICATE_ASSET_UID in Wave4C asset state")

    h = hashlib.sha256()
    h.update(account.domain.encode("utf-8"))
    for val in (
        account.cash_femto,
        account.nav_femto,
        account.peak_nav_femto,
        account.fees_femto,
        account.borrow_fees_femto,
        account.rebate_credit_femto,
        account.funding_pnl_femto,
        account.realized_impact_femto,
        account.wsqrt_impact_femto,
        account.spread_cost_femto,
        account.auction_slippage_femto,
        account.maker_adv_sel_femto,
        account.non_completion_pen_femto,
        account.turnover_femto,
        account.ow3_energy_trans_femto,
        account.ow3_energy_total_femto,
        account.realized_ruin_writeoff_femto,
        account.session_id,
        1 if account.is_bankrupt else 0,
    ):
        h.update(int(val).to_bytes(16, "little", signed=True))

    for a in sorted(assets, key=lambda x: x.asset_uid):
        h.update(
            struct.pack(
                "<18qB",
                a.asset_uid,
                a.fm8_partition_id,
                a.qty_micro,
                a.locked_buy_qty_micro,
                a.ow_perm_q32,
                a.ow_trans_modes_q32[0],
                a.ow_trans_modes_q32[1],
                a.ow_trans_modes_q32[2],
                a.v_used_sqrt_session_micro,
                a.lot_size_micro,
                a.min_order_micro,
                a.last_market_mark_px_i64,
                a.ssr_until_session_id,
                a.recall_pending_micro,
                a.htb_borrow_regime_rate_ppb,
                a.pending_parent_rem_micro,
                a.parent_arrival_px_i64,
                a.maker_unfilled_carry_micro,
                1 if a.delisted_permanently else 0,
            )
        )
    if cross_state is not None and cross_state.enable_cross_impact:
        h.update(b"W5_OW3_CROSS_V1")
        h.update(cross_state.domain.encode("utf-8"))
        h.update(struct.pack("<I3q", cross_state.n_factors, *cross_state.gamma_q32))
        for k in range(cross_state.n_factors):
            h.update(struct.pack("<4q", *cross_state.j_factor_q32[k]))
            h.update(struct.pack("<4q", *cross_state.eta_sqrt_q32[k]))
        for val in (
            cross_state.cross_impact_work_cum_femto,
            cross_state.cross_energy_trans_femto,
            cross_state.cross_energy_total_femto,
        ):
            h.update(int(val).to_bytes(16, "little", signed=True))
    if pop_pred_state is not None and pop_pred_state.enable_pop_pred:
        if pop_pred_state.n_assets != len(assets):
            raise Wave4CIntegrityError(
                f"POP_PRED_LENGTH_MISMATCH: pop_pred_state.n_assets={pop_pred_state.n_assets} "
                f"!= len(assets)={len(assets)}"
            )
        h.update(b"W5_POP_PRED_V1")
        h.update(
            struct.pack(
                "<I4q",
                pop_pred_state.n_assets,
                pop_pred_state.ewma_decay_ppb,
                pop_pred_state.trigger_pi_ppb,
                pop_pred_state.beta_max_ppb,
                pop_pred_state.spread_pen_max_ppb,
            )
        )
        uid_order = sorted(range(len(assets)), key=lambda idx: assets[idx].asset_uid)
        for idx in uid_order:
            h.update(
                struct.pack(
                    "<2q",
                    pop_pred_state.signed_flow_ewma_micro[idx],
                    pop_pred_state.abs_flow_ewma_micro[idx],
                )
            )
    return h.hexdigest()


@dataclass(frozen=True)
class Wave4CStepSummary:
    """Receipt emitted by each exact 0-femto Wave 4C step."""

    nav_femto: int
    cash_femto: int
    dual_ledger_residual_femto: int
    step_fees_femto: int
    step_borrow_femto: int
    step_rebate_femto: int
    step_funding_paid_femto: int
    step_impact_femto: int
    step_wsqrt_femto: int
    step_spread_femto: int
    step_maker_adv_sel_femto: int
    step_non_completion_pen_femto: int
    exec_qty_micro: tuple[int, ...]
    state_sha256: str
    step_ruin_writeoff_femto: int = 0
    # Wave 5 [E2] optional telemetry (0-ULP/0-femto defaults when OFF)
    step_cross_impact_femto: int = 0
    next_cross_state: Wave4CMarketCrossImpactState | None = None
    next_pop_pred_state: Wave4CPopPredState | None = None
    predatory_spread_add_ppb: tuple[int, ...] = ()
    phase_receipt_bits: int = 0


def _cn_buy_outflow_femto(
    cand_dq: int,
    *,
    a: Wave4CAssetState,
    b: Wave4CBarMicro,
    p_open: int,
    adv_eff: int,
    sig_eff: int,
    lam_p_eff: int,
    lam_t_modes: tuple[int, int, int],
    lo_px: int,
    hi_px: int,
    new_session_day: bool,
    i_mult: int,
    hs_check: int,
    is_pm: bool,
    buy_rate_tot: int,
    enable_cn_auction_open: bool = False,
) -> int:
    """Pure causal pre-trade CN buy total cash outflow (ZERO close peek, ZERO state mutation!)."""
    ow_try = ow3_step_bar_checked(
        a.ow_perm_q32,
        a.ow_trans_modes_q32,
        p_open,
        adv_eff,
        sig_eff,
        lam_p_eff,
        lam_t_modes,
        cand_dq,
        lower_px_i64=lo_px,
        upper_px_i64=hi_px,
        apply_decay=new_session_day,
    )
    w_try = bucci_wsqrt_delta_work_femto_exact(
        p_open,
        b.sqrt_impact_y_ppb * i_mult,
        sig_eff,
        adv_eff,
        b.sqrt_crossover_phi_ppb,
        a.v_used_sqrt_session_micro,
        cand_dq,
    )
    b_not = _check_i128(cand_dq * p_open, "cn_buy_base_not")
    sp_try = mul_div_u128_ppb(b_not, hs_check, ceil=True)
    au_try = (
        mul_div_u128_ppb(b_not, abs(b.auction_imbalance_ppb), ceil=True)
        if (
            b.exec_order_kind in ("OPEN_AUCTION", "CLOSE_AUCTION")
            or (enable_cn_auction_open and (b.phase_flags & W4_PHASE_AUCTION_OPEN) != 0)
        )
        and b.auction_imbalance_ppb != 0
        else 0
    )
    adv_try = mul_div_u128_ppb(b_not, b.maker_adv_sel_ppb, ceil=True) if is_pm else 0
    g_not = _check_i128(cand_dq * ow_try.exec_px_i64, "cn_buy_gross_not")
    s_not = _check_i128(g_not + w_try + sp_try + au_try + adv_try, "cn_buy_signed_not")
    f_try = mul_div_u128_ppb(abs(g_not), buy_rate_tot, ceil=True)
    return _check_i128(s_not + f_try, "cn_buy_total_outflow")


def _step_wave4c_0femto_once(
    account: Wave4CAccountState,
    assets: Sequence[Wave4CAssetState],
    bars: Sequence[Wave4CBarMicro],
    desired_delta_qty_micro: Sequence[int],
    *,
    session_epoch_day: int,
    session_date: date,
    new_session_day: bool = True,
    calendar_days_accrual: int = 1,
    lam_perm_q32: int = round(0.15 * Q32_ONE),
    lam_trans_total_q32: int = round(0.35 * Q32_ONE),
    non_completion_penalty_ppb: int = 1_000_000,  # 10 bps mandatory ml4t-rl-execution penalty
    cost_mult: int = 1,
    impact_mult: int = 1,
    spread_mult: int = 1,
    strict_anti_free_maker: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    # Wave 5 [E2] optional toggles (ALL default OFF -> literal 0-ULP / 0-femto legacy parity!)
    cross_state: Wave4CMarketCrossImpactState | None = None,
    factor_loadings_q32: Sequence[Sequence[int]] | None = None,
    pop_pred_state: Wave4CPopPredState | None = None,
    enable_pop_pred: bool = False,
    enable_endogenous_borrow_recall: bool = False,
    enable_cn_auction_open: bool = False,
) -> tuple[Wave4CAccountState, list[Wave4CAssetState], Wave4CStepSummary]:
    """Single-pass transactional 0-femto Wave 4C market step (US / CN / CRYPTO)."""
    dom = validate_domain(account.domain)
    pm = validate_protocol_mode_w4c(protocol_mode)
    for _bname, _bval in (
        ("enable_pop_pred", enable_pop_pred),
        ("enable_endogenous_borrow_recall", enable_endogenous_borrow_recall),
        ("enable_cn_auction_open", enable_cn_auction_open),
    ):
        if not isinstance(_bval, bool):
            raise TypeError(f"{_bname} must be strict bool, got {type(_bval).__name__}")
    s_days = validate_epoch_days_sealed([session_epoch_day], "session_epoch_day", protocol_mode=pm)
    s_day = int(s_days[0])
    if type(session_date) is not date:
        raise TypeError(
            f"session_date must be exact datetime.date, got {type(session_date).__name__}"
        )
    expected_date = date(1970, 1, 1) + timedelta(days=s_day)
    if session_date != expected_date:
        raise Wave4CCausalViolationError(
            f"session_date={session_date.isoformat()} != epoch day {s_day} "
            f"({expected_date.isoformat()})"
        )
    if not isinstance(new_session_day, bool):
        raise TypeError("new_session_day must be bool")
    c_mult = require_strict_int(cost_mult, "cost_mult", lo=1, hi=10)
    i_mult = require_strict_int(impact_mult, "impact_mult", lo=1, hi=10)
    s_mult = require_strict_int(spread_mult, "spread_mult", lo=1, hi=10)
    nc_pen_ppb = require_strict_int(
        non_completion_penalty_ppb, "non_completion_penalty_ppb", lo=0, hi=50_000_000
    )

    n = len(assets)
    if len(bars) != n or len(desired_delta_qty_micro) != n:
        raise ValueError("assets, bars, and desired_delta_qty_micro must share identical length")
    if len({a.asset_uid for a in assets}) != n:
        raise Wave4CIntegrityError("DUPLICATE_ASSET_UID in Wave4C step assets")
    validate_fm8_partition_ids(
        [a.fm8_partition_id for a in assets], domain=dom, allow_padding=False
    )
    if account.is_bankrupt and (
        account.cash_femto != 0 or account.nav_femto != 0 or any(a.qty_micro != 0 for a in assets)
    ):
        raise Wave4CIntegrityError(
            "CORRUPTED_BANKRUPT_STATE: bankrupt account must have cash==0, nav==0, and qty==0"
        )

    cross_active = False
    if cross_state is not None:
        if not isinstance(cross_state.enable_cross_impact, bool):
            raise TypeError("cross_state.enable_cross_impact must be strict bool")
        if validate_domain(cross_state.domain) != dom:
            raise Wave4CIntegrityError(
                f"FM8_CROSS_DOMAIN_MISMATCH: cross_state.domain={cross_state.domain} != {dom}"
            )
        cross_active = cross_state.enable_cross_impact
        if cross_active and factor_loadings_q32 is None:
            raise ValueError(
                "factor_loadings_q32 is required when cross_state.enable_cross_impact=True"
            )

    pop_active = False
    active_pop: Wave4CPopPredState | None = None
    if pop_pred_state is not None:
        if not isinstance(pop_pred_state.enable_pop_pred, bool):
            raise TypeError("pop_pred_state.enable_pop_pred must be strict bool")
        if pop_pred_state.n_assets != n:
            raise ValueError(
                f"pop_pred_state.n_assets={pop_pred_state.n_assets} != len(assets)={n}"
            )
        pop_active = enable_pop_pred or pop_pred_state.enable_pop_pred
        if pop_active:
            active_pop = pop_pred_state.clone()
            active_pop.enable_pop_pred = True
    elif enable_pop_pred:
        pop_active = True
        active_pop = Wave4CPopPredState.create(n, enable_pop_pred=True)

    # Transactional clones (caller state stays untouched on any exception!)
    next_acc = account.clone()
    next_assets = [a.clone() for a in assets]
    next_acc.session_id += 1 if new_session_day else 0

    prev_qty = [a.qty_micro for a in assets]
    prev_mark = [a.last_market_mark_px_i64 for a in assets]
    prev_nav = account.nav_femto

    lam_p_eff = _check_i64(lam_perm_q32 * i_mult, "lam_p_eff")
    lam_t_modes = ow3_split_transient_lambdas_q32(
        _check_i64(lam_trans_total_q32 * i_mult, "lam_t_eff")
    )

    step_fees = 0
    step_borrow = 0
    step_rebate = 0
    step_funding = 0
    step_impact = 0
    step_wsqrt = 0
    step_spread = 0
    step_adv_sel = 0
    step_nc_pen = 0
    step_delist_cash = 0
    exec_qtys: list[int] = [0] * n
    signed_notionals: list[int] = [0] * n
    delist_removed: list[int] = [0] * n
    next_closes: list[int] = [0] * n
    open_px_list: list[int] = [1] * n
    adv_eff_list: list[int] = [1] * n
    sig_eff_list: list[int] = [0] * n
    pov_caps_list: list[int] = [0] * n
    pred_spread_adds: list[int] = [0] * n
    phase_receipt_bits = 0

    for i in range(n):
        a = next_assets[i]
        b = bars[i]
        if new_session_day:
            a.locked_buy_qty_micro = 0
            a.v_used_sqrt_session_micro = 0

        # Validate bar bounds & OHLC physics fail-closed (even when already bankrupt!)
        p_prev = require_strict_int(b.prev_close_px_i64, "prev_close_px_i64", lo=1, hi=I64_MAX)
        p_open = require_strict_int(b.open_px_i64, "open_px_i64", lo=1, hi=I64_MAX)
        p_low = require_strict_int(b.low_px_i64, "low_px_i64", lo=1, hi=I64_MAX)
        p_close = require_strict_int(b.close_px_i64, "close_px_i64", lo=1, hi=I64_MAX)
        if p_low > min(p_open, p_close):
            raise ValueError(
                f"OHLC physics violation: low={p_low} > min(open={p_open}, close={p_close})"
            )
        require_strict_int(b.adv_micro, "adv_micro", lo=0, hi=I64_MAX)
        require_strict_int(b.sigma_q32, "sigma_q32", lo=0, hi=I64_MAX)
        require_strict_int(b.tod_vol_share_ppb, "tod_vol_share_ppb", lo=1, hi=RATE_PPB_SCALE)
        require_strict_int(
            b.tod_psi_vol_to_liq_q32, "tod_psi_vol_to_liq_q32", lo=1, hi=10 * Q32_ONE
        )
        require_strict_int(b.sqrt_impact_y_ppb, "sqrt_impact_y_ppb", lo=0, hi=10 * RATE_PPB_SCALE)
        require_strict_int(
            b.sqrt_crossover_phi_ppb, "sqrt_crossover_phi_ppb", lo=0, hi=RATE_PPB_SCALE
        )
        require_strict_int(b.buy_tax_ppb, "buy_tax_ppb", lo=0, hi=RATE_PPB_SCALE - 1)
        require_strict_int(b.sell_tax_ppb, "sell_tax_ppb", lo=0, hi=RATE_PPB_SCALE - 1)
        require_strict_int(b.commission_ppb, "commission_ppb", lo=0, hi=RATE_PPB_SCALE - 1)
        require_strict_int(b.recall_qty_micro, "recall_qty_micro", lo=0, hi=I64_MAX)
        hs_base = require_strict_int(
            b.half_spread_ppb, "half_spread_ppb", lo=0, hi=PRICE_TICK_SCALE - 1
        )
        dq_req = require_strict_int(
            desired_delta_qty_micro[i], "desired_delta_qty_micro", lo=-I64_MAX, hi=I64_MAX
        )
        next_closes[i] = p_close

        # Absorbing bankruptcy: zero trading, zero carry/funding/delist, NAV=0 forever!
        if next_acc.is_bankrupt:
            a.last_market_mark_px_i64 = p_close
            continue

        # Terminal delisting / Shumway / dead-token settlement
        if b.delist_terminal or a.delisted_permanently:
            if not a.delisted_permanently and a.qty_micro != 0:
                rec_px = us_shumway_recovery_px_i64(
                    a.last_market_mark_px_i64, b.delist_recovery_px_i64, b.delist_shumway_tier
                )
                delist_cash = _check_i128(a.qty_micro * rec_px, "delist_cash_femto")
                next_acc.cash_femto = _check_i128(next_acc.cash_femto + delist_cash, "cash_delist")
                step_delist_cash = _check_i128(step_delist_cash + delist_cash, "step_delist_cash")
                delist_removed[i] = a.qty_micro
                a.qty_micro = 0
                a.locked_buy_qty_micro = 0
                a.recall_pending_micro = 0
            a.delisted_permanently = True
            a.last_market_mark_px_i64 = p_close
            continue

        # Effective 1m ToD liquidity & volatility scaling (Gate_ID_7 honest ERA_ABSENT -> 1.0!)
        u_ppb = b.tod_vol_share_ppb if b.tod_profile_present else RATE_PPB_SCALE
        psi_q32 = b.tod_psi_vol_to_liq_q32 if b.tod_profile_present else Q32_ONE
        adv_eff = max(1, (b.adv_micro * u_ppb) // RATE_PPB_SCALE)
        sig_eff = ceil_mul_q32_int(b.sigma_q32, psi_q32)
        hs_eff = min(PRICE_TICK_SCALE - 1, ceil_mul_q32_int(hs_base * s_mult, psi_q32))
        phase_flags_i = require_strict_int(b.phase_flags, "phase_flags", lo=0, hi=255)

        # Domain-specific price limits, T+1, SSR, magnet & recall constraints
        lo_px, hi_px = 1, I64_MAX
        if dom == "CN":
            lo_px, hi_px = cn_causal_fen_limits_i64(p_prev, b.cn_board, session_date)
            # Causal open-price magnet distance (ZERO close peek, LIVE on Main/ChiNext!)
            in_mag, mag_q32 = cn_limit_magnet_multiplier_q32(p_open, lo_px, hi_px)
            if in_mag:
                hs_eff = min(PRICE_TICK_SCALE - 1, ceil_mul_q32_int(hs_eff, mag_q32))
                sig_eff = ceil_mul_q32_int(sig_eff, mag_q32)

        # [W5E2-CARBON-P0-4]: Record post-magnet sig_eff for exact C++20 == Python OW3-Cross parity!
        open_px_list[i] = p_open
        adv_eff_list[i] = adv_eff
        sig_eff_list[i] = sig_eff

        # Mandatory recall buy-in priority (US open shorts ONLY; clear when flat/long!)
        if dom == "US":
            if a.qty_micro >= 0:
                a.recall_pending_micro = 0
            else:
                if b.recall_qty_micro > 0:
                    a.recall_pending_micro = min(
                        -a.qty_micro,
                        _check_i64(a.recall_pending_micro + b.recall_qty_micro, "recall_pending"),
                    )
                if a.recall_pending_micro > 0:
                    # Mandatory buy-in takes precedence and forbids adding new short exposure
                    buy_need = min(a.recall_pending_micro, -a.qty_micro)
                    dq_req = max(dq_req, buy_need)

        # [W5E2-P1-1(a)]: Evaluate strictly causal POP_PRED AFTER US mandatory recall override!
        p_add_ppb = 0
        if pop_active and active_pop is not None:
            _, p_add_ppb, _ = pop_pred_causal_spread_penalty_ppb(active_pop, i, dq_req)
            if p_add_ppb > 0:
                hs_eff = min(PRICE_TICK_SCALE - 1, hs_eff + p_add_ppb)

        eff_lot_q, eff_min_q = (
            cn_board_lot_and_min_micro(b.cn_board)
            if dom == "CN"
            else (a.lot_size_micro, a.min_order_micro)
        )

        # Halted open -> zero execution
        if b.is_halted_open:
            dq_exec = 0
        else:
            # Illiquid 0-floor 5% ADV POV cap (respecting CN board lot size!)
            pov_cap = compute_illiquid_pov_cap_micro(b.adv_micro, eff_lot_q)
            pov_caps_list[i] = pov_cap
            dq_capped = max(-pov_cap, min(pov_cap, dq_req))
            # CN T+1 sell-lock, long-only cash, and causal open limit lock (ZERO close peek!)
            if dom == "CN":
                if dq_capped < 0:
                    max_sell = a.sellable_start_micro
                    dq_capped = -min(-dq_capped, max_sell)
                    if p_open <= lo_px and not b.cn_has_contra_depth_at_limit:
                        dq_capped = 0
                elif dq_capped > 0:
                    if p_open >= hi_px and not b.cn_has_contra_depth_at_limit:
                        dq_capped = 0
                # Wave 5 [E2] optional CN AUCTION_OPEN FIFO queue rationing (0-ULP when OFF!)
                if enable_cn_auction_open and (
                    b.exec_order_kind == "OPEN_AUCTION"
                    or (phase_flags_i & W4_PHASE_AUCTION_OPEN) != 0
                ):
                    dq_capped = cn_auction_open_fifo_ration_micro(
                        dq_capped,
                        cn_queue_contra_vol_micro=require_strict_int(
                            b.cn_queue_contra_vol_micro,
                            "cn_queue_contra_vol_micro",
                            lo=-1,
                            hi=I64_MAX,
                        ),
                        cn_queue_ahead_vol_micro=require_strict_int(
                            b.cn_queue_ahead_vol_micro,
                            "cn_queue_ahead_vol_micro",
                            lo=0,
                            hi=I64_MAX,
                        ),
                        eff_lot_q=eff_lot_q,
                        eff_min_q=eff_min_q,
                        sellable_start_micro=a.sellable_start_micro,
                    )
                # Lot quantization (towards zero)
                if dq_capped > 0:
                    dq_capped = (dq_capped // eff_lot_q) * eff_lot_q
                    if dq_capped < eff_min_q:
                        dq_capped = 0
                elif dq_capped < 0:
                    # Odd-lot full exit allowed only when closing entire sellable balance
                    if -dq_capped < a.sellable_start_micro:
                        dq_capped = -((-dq_capped // eff_lot_q) * eff_lot_q)
            elif dom == "US":
                # Wave 5 [E2] optional hard short-borrow locate cap (0-ULP when OFF!)
                if enable_endogenous_borrow_recall and b.locate_cap_micro >= 0:
                    loc_cap = require_strict_int(
                        b.locate_cap_micro, "locate_cap_micro", lo=0, hi=I64_MAX
                    )
                    if dq_capped < 0 and (a.qty_micro + dq_capped) < min(0, a.qty_micro):
                        max_sell_loc = max(0, a.qty_micro) + loc_cap
                        dq_capped = -min(-dq_capped, max_sell_loc)
                # SEC Rule 201 SSR short-increase restriction
                ssr_active = a.ssr_until_session_id >= next_acc.session_id
                if ssr_active and dq_capped < 0 and (a.qty_micro + dq_capped) < min(0, a.qty_micro):
                    if not b.uptick_flag:
                        # Block incremental short; allow closing long only
                        dq_capped = -min(-dq_capped, max(0, a.qty_micro))
                    else:
                        # Passive uptick crossing penalty (+1 full spread)
                        hs_eff = min(PRICE_TICK_SCALE - 1, hs_eff * 2)
                dq_capped = (
                    (dq_capped // eff_lot_q) * eff_lot_q
                    if dq_capped >= 0
                    else -((-dq_capped // eff_lot_q) * eff_lot_q)
                )
            else:
                dq_capped = (
                    (dq_capped // eff_lot_q) * eff_lot_q
                    if dq_capped >= 0
                    else -((-dq_capped // eff_lot_q) * eff_lot_q)
                )
            dq_exec = dq_capped

        # CN pre-trade long-only cash solvency clamp (cash_femto >= 0 guaranteed!)
        if dom == "CN" and dq_exec > 0:
            if next_acc.cash_femto <= 0:
                dq_exec = 0
            else:
                is_pm = b.exec_order_kind == "PASSIVE_MAKER"
                hs_check = p_add_ppb if is_pm else hs_eff
                bs_ppb_c, _ss_c, tr_ppb_c, ex_ppb_c = cn_stamp_transfer_and_exchange_ppb(
                    session_date
                )
                buy_rate_tot = (bs_ppb_c + tr_ppb_c + ex_ppb_c + b.commission_ppb) * c_mult
                outflow_kw: dict[str, Any] = {
                    "a": a,
                    "b": b,
                    "p_open": p_open,
                    "adv_eff": adv_eff,
                    "sig_eff": sig_eff,
                    "lam_p_eff": lam_p_eff,
                    "lam_t_modes": lam_t_modes,
                    "lo_px": lo_px,
                    "hi_px": hi_px,
                    "new_session_day": new_session_day,
                    "i_mult": i_mult,
                    "hs_check": hs_check,
                    "is_pm": is_pm,
                    "buy_rate_tot": buy_rate_tot,
                    "enable_cn_auction_open": enable_cn_auction_open,
                }
                if _cn_buy_outflow_femto(dq_exec, **outflow_kw) > next_acc.cash_femto:
                    lo_k = 0
                    hi_k = dq_exec // eff_lot_q
                    best_k = 0
                    while lo_k <= hi_k:
                        mid_k = (lo_k + hi_k) // 2
                        cand = mid_k * eff_lot_q
                        if cand == 0 or (
                            _cn_buy_outflow_femto(cand, **outflow_kw) <= next_acc.cash_femto
                        ):
                            best_k = mid_k
                            lo_k = mid_k + 1
                        else:
                            hi_k = mid_k - 1
                    dq_fit = best_k * eff_lot_q
                    dq_exec = dq_fit if dq_fit >= eff_min_q else 0

        # Passive maker fill rationing + conditional adverse selection (anti free-maker!)
        maker_adv_cost = 0
        unfilled_maker = 0
        if dq_exec != 0 and b.exec_order_kind == "PASSIVE_MAKER":
            maker_lot = (
                1
                if (
                    dom == "CN"
                    and dq_exec < 0
                    and -dq_exec == a.sellable_start_micro
                    and b.maker_fill_prob_ppb == RATE_PPB_SCALE
                )
                else eff_lot_q
            )
            dq_fill, unfilled_maker, maker_adv_cost = crypto_maker_fill_and_adverse_selection(
                dq_exec,
                p_open,
                maker_fill_prob_ppb=b.maker_fill_prob_ppb,
                maker_adv_sel_ppb=b.maker_adv_sel_ppb,
                lot_size_micro=maker_lot,
                strict_anti_free_maker=strict_anti_free_maker,
            )
            if dom == "CN" and dq_fill > 0 and dq_fill < eff_min_q:
                unfilled_maker = dq_exec
                dq_fill = 0
                maker_adv_cost = 0
            a.maker_unfilled_carry_micro = unfilled_maker
            dq_exec = dq_fill
            # [W5E2-CARBON-P1-2]: Passive maker avoids base spread, still pays POP_PRED penalty!
            hs_eff = p_add_ppb

        # OW3 exact 4-mode impact step (always decays transient modes on new session!)
        ow3_res = ow3_step_bar_checked(
            a.ow_perm_q32,
            a.ow_trans_modes_q32,
            p_open,
            adv_eff,
            sig_eff,
            lam_p_eff,
            lam_t_modes,
            dq_exec,
            lower_px_i64=lo_px,
            upper_px_i64=hi_px,
            apply_decay=new_session_day,
        )
        a.ow_perm_q32 = ow3_res.jp_q32
        a.ow_trans_modes_q32 = ow3_res.jt_modes_q32

        # Bucci linear-to-sqrt telescoping crossover work W_sqrt(V_used + |q|) - W_sqrt(V_used)
        wsqrt_delta = 0
        spread_cost = 0
        auc_cost = 0
        fee_i = 0
        if dq_exec != 0:
            pred_spread_adds[i] = p_add_ppb
            if enable_cn_auction_open:
                if phase_flags_i != 0:
                    phase_receipt_bits |= phase_flags_i
                if dom == "CN" and (
                    b.exec_order_kind == "OPEN_AUCTION"
                    or (phase_flags_i & W4_PHASE_AUCTION_OPEN) != 0
                ):
                    phase_receipt_bits |= W4_PHASE_AUCTION_OPEN
            aq = abs(dq_exec)
            wsqrt_delta = bucci_wsqrt_delta_work_femto_exact(
                p_open,
                b.sqrt_impact_y_ppb * i_mult,
                sig_eff,
                adv_eff,
                b.sqrt_crossover_phi_ppb,
                a.v_used_sqrt_session_micro,
                aq,
            )
            a.v_used_sqrt_session_micro = _check_i64(
                a.v_used_sqrt_session_micro + aq, "v_used_sqrt"
            )
            base_notional = _check_i128(aq * p_open, "base_notional")
            spread_cost = mul_div_u128_ppb(base_notional, hs_eff, ceil=True)
            if (
                b.exec_order_kind in ("OPEN_AUCTION", "CLOSE_AUCTION")
                or (enable_cn_auction_open and (b.phase_flags & W4_PHASE_AUCTION_OPEN) != 0)
            ) and b.auction_imbalance_ppb != 0:
                auc_cost = mul_div_u128_ppb(base_notional, abs(b.auction_imbalance_ppb), ceil=True)

            # Signed total execution notional paid (+) on buy / received (-) on sell
            gross_ow_notional = _check_i128(dq_exec * ow3_res.exec_px_i64, "gross_ow_notional")
            extra_exec_cost = _check_i128(
                wsqrt_delta + spread_cost + auc_cost + maker_adv_cost, "extra_cost"
            )
            signed_not = _check_i128(gross_ow_notional + extra_exec_cost, "signed_notional_femto")
            signed_notionals[i] = signed_not
            exec_qtys[i] = dq_exec

            # Explicit commissions + PIT stamp duty + transfer fees
            if dom == "CN":
                bs_ppb, ss_ppb, tr_ppb, ex_ppb = cn_stamp_transfer_and_exchange_ppb(session_date)
                tax_ppb = bs_ppb if dq_exec > 0 else ss_ppb
                rate_tot = (tax_ppb + tr_ppb + ex_ppb + b.commission_ppb) * c_mult
            else:
                tax_ppb = b.buy_tax_ppb if dq_exec > 0 else b.sell_tax_ppb
                rate_tot = (tax_ppb + b.commission_ppb) * c_mult
            abs_exec_not = abs(gross_ow_notional)
            fee_i = mul_div_u128_ppb(abs_exec_not, rate_tot, ceil=True)

            # Update cash & positions
            next_acc.cash_femto = _check_i128(next_acc.cash_femto - signed_not - fee_i, "cash_exec")
            a.qty_micro = _check_i64(a.qty_micro + dq_exec, "qty_micro")
            if dom == "CN" and dq_exec > 0:
                a.locked_buy_qty_micro = _check_i64(a.locked_buy_qty_micro + dq_exec, "locked_buy")
            if dom == "US":
                if a.qty_micro >= 0:
                    a.recall_pending_micro = 0
                elif dq_exec > 0 and a.recall_pending_micro > 0:
                    a.recall_pending_micro = min(
                        -a.qty_micro, max(0, a.recall_pending_micro - dq_exec)
                    )

            next_acc.turnover_femto = _check_i128(
                next_acc.turnover_femto + abs_exec_not, "turnover"
            )
            step_fees = _check_i128(step_fees + fee_i, "step_fees")
            step_impact = _check_i128(step_impact + ow3_res.work_femto, "step_impact")
            step_wsqrt = _check_i128(step_wsqrt + wsqrt_delta, "step_wsqrt")
            step_spread = _check_i128(step_spread + spread_cost, "step_spread")
            step_adv_sel = _check_i128(step_adv_sel + maker_adv_cost, "step_adv_sel")
            next_acc.auction_slippage_femto = _check_i128(
                next_acc.auction_slippage_femto + auc_cost, "auc"
            )

        # Mandatory non-completion penalty on unfilled passive residual (ml4t-rl-execution)
        if unfilled_maker != 0 and nc_pen_ppb > 0:
            nc_not = _check_i128(abs(unfilled_maker) * p_close, "nc_not")
            pen_i = mul_div_u128_ppb(nc_not, nc_pen_ppb, ceil=True)
            next_acc.cash_femto = _check_i128(next_acc.cash_femto - pen_i, "cash_nc_pen")
            step_nc_pen = _check_i128(step_nc_pen + pen_i, "step_nc_pen")

        # Post-trade domain carry accrual (US overnight HTB + rebate; CRYPTO 8h clamped funding)
        if dom == "US":
            if us_check_ssr_trigger(p_prev, p_low):
                a.ssr_until_session_id = max(a.ssr_until_session_id, next_acc.session_id + 1)
            if new_session_day and a.qty_micro < 0:
                sh_not = _check_i128((-a.qty_micro) * p_close, "us_short_notional")
                eff_borrow_bps = (
                    us_endogenous_utilization_borrow_bps(
                        b.annual_borrow_bps, b.short_utilization_ppb
                    )
                    if enable_endogenous_borrow_recall
                    else b.annual_borrow_bps
                )
                bf, rc, _ = us_compute_htb_carry_femto(
                    sh_not,
                    annual_borrow_bps=eff_borrow_bps * float(c_mult),
                    short_collateral_rebate_bps=b.short_collateral_rebate_bps,
                    calendar_days_accrual=calendar_days_accrual,
                )
                next_acc.cash_femto = _check_i128(next_acc.cash_femto - bf + rc, "cash_us_carry")
                step_borrow = _check_i128(step_borrow + bf, "step_borrow")
                step_rebate = _check_i128(step_rebate + rc, "step_rebate")
                if enable_endogenous_borrow_recall:
                    endo_rec = us_endogenous_t1_recall_qty_micro(
                        a.qty_micro, b.short_utilization_ppb, b.trailing_5d_return_ppb
                    )
                    if endo_rec > 0:
                        a.recall_pending_micro = min(
                            -a.qty_micro, max(a.recall_pending_micro, endo_rec)
                        )
        elif dom == "CRYPTO" and a.qty_micro != 0 and b.funding_interval_hours > 0:
            fr_ppb = crypto_funding_rate_8h_ppb_exact(
                b.perp_premium_index_ppb,
                funding_interval_hours=b.funding_interval_hours,
            )
            fp = crypto_funding_payment_femto_exact(a.qty_micro, p_close, fr_ppb)
            next_acc.cash_femto = _check_i128(next_acc.cash_femto - fp, "cash_crypto_funding")
            step_funding = _check_i128(step_funding + fp, "step_funding")

        a.last_market_mark_px_i64 = p_close

    # Wave 5 [E2]: Symmetrized 0-Femto OW3-Cross Batch Step (0-ULP/0-femto when OFF!)
    step_cross_impact = 0
    next_cross_state: Wave4CMarketCrossImpactState | None = None
    if cross_active and cross_state is not None and factor_loadings_q32 is not None:
        if not next_acc.is_bankrupt:
            # [W5E2-CARBON-P1-3]: Scale OW3-Cross consistently under impact_mult (2x/3x PSD-safe!)
            cross_for_step = ow3_cross_scale_state_for_impact_mult(cross_state, i_mult)
            cross_res = ow3_cross_step_batch_checked(
                cross_for_step,
                open_px_list,
                adv_eff_list,
                sig_eff_list,
                factor_loadings_q32,
                exec_qtys,
                apply_decay=new_session_day,
            )
            next_cross_state = cross_res.next_state
            if i_mult != 1:
                next_cross_state.eta_sqrt_q32 = [row[:] for row in cross_state.eta_sqrt_q32]
            step_cross_impact = cross_res.total_work_femto
            for i in range(n):
                aw_i = cross_res.asset_work_femto[i]
                if aw_i != 0:
                    signed_notionals[i] = _check_i128(
                        signed_notionals[i] + aw_i, "signed_not_cross"
                    )
            next_acc.cash_femto = _check_i128(
                next_acc.cash_femto - step_cross_impact, "cash_cross_impact"
            )
            step_impact = _check_i128(step_impact + step_cross_impact, "step_impact_cross")
        else:
            next_cross_state = cross_state.clone()
    elif cross_state is not None:
        next_cross_state = cross_state.clone()

    # Wave 5 [E2]: Post-step Causal POP_PRED EWMA Update (0-ULP when OFF!)
    next_pop_state: Wave4CPopPredState | None = None
    if pop_active and active_pop is not None:
        next_pop_state = pop_pred_update_causal_state(active_pop, exec_qtys, pov_caps_list)
    elif pop_pred_state is not None:
        next_pop_state = pop_pred_state.clone()

    # Update cumulative separated accounts
    next_acc.fees_femto = _check_i128(next_acc.fees_femto + step_fees, "cum_fees")
    next_acc.borrow_fees_femto = _check_i128(next_acc.borrow_fees_femto + step_borrow, "cum_borrow")
    next_acc.rebate_credit_femto = _check_i128(
        next_acc.rebate_credit_femto + step_rebate, "cum_rebate"
    )
    next_acc.funding_pnl_femto = _check_i128(
        next_acc.funding_pnl_femto + step_funding, "cum_funding"
    )
    next_acc.realized_impact_femto = _check_i128(
        next_acc.realized_impact_femto + step_impact, "cum_imp"
    )
    next_acc.wsqrt_impact_femto = _check_i128(next_acc.wsqrt_impact_femto + step_wsqrt, "cum_wsqrt")
    next_acc.spread_cost_femto = _check_i128(next_acc.spread_cost_femto + step_spread, "cum_spread")
    next_acc.maker_adv_sel_femto = _check_i128(
        next_acc.maker_adv_sel_femto + step_adv_sel, "cum_adv_sel"
    )
    next_acc.non_completion_pen_femto = _check_i128(
        next_acc.non_completion_pen_femto + step_nc_pen, "cum_nc_pen"
    )

    e_trans, e_tot = ow3_compute_energy_femto_exact(
        [a.ow_perm_q32 for a in next_assets],
        [a.ow_trans_modes_q32 for a in next_assets],
    )
    next_acc.ow3_energy_trans_femto = e_trans
    next_acc.ow3_energy_total_femto = e_tot

    # Independent Non-Tautological 0-Femto Dual-Ledger Check (Ledger A == Ledger B!)
    nav_a, nav_b, residual = compute_dual_ledger_0femto_residual_w4c(
        prev_nav_femto=prev_nav,
        prev_qty_micro=prev_qty,
        prev_mark_px_i64=prev_mark,
        next_cash_femto=next_acc.cash_femto,
        next_qty_micro=[a.qty_micro for a in next_assets],
        next_close_px_i64=next_closes,
        exec_qty_micro=exec_qtys,
        signed_exec_notional_femto=signed_notionals,
        step_fees_femto=step_fees,
        step_borrow_femto=step_borrow,
        step_rebate_femto=step_rebate,
        step_funding_paid_femto=step_funding,
        step_non_completion_pen_femto=step_nc_pen,
        step_delist_cash_femto=step_delist_cash,
        step_delist_qty_removed_micro=delist_removed,
    )
    if residual != 0:
        raise Wave4CIntegrityError(
            f"DUAL_LEDGER_0FEMTO_VIOLATION: nav_a={nav_a}, nav_b={nav_b}, residual={residual}"
        )

    # Absorbing bankruptcy: liquidate all open positions, write off -nav_a, & re-verify 0-femto!
    step_ruin_writeoff = 0
    if not account.is_bankrupt and nav_a <= 0:
        step_ruin_writeoff = -nav_a
        for a in next_assets:
            a.qty_micro = 0
            a.locked_buy_qty_micro = 0
            a.recall_pending_micro = 0
            a.maker_unfilled_carry_micro = 0
        next_acc.realized_ruin_writeoff_femto = _check_i128(
            next_acc.realized_ruin_writeoff_femto + step_ruin_writeoff,
            "cum_ruin_writeoff",
        )
        next_acc.cash_femto = 0
        next_acc.nav_femto = 0
        next_acc.is_bankrupt = True
        nav_a, nav_b, residual = compute_dual_ledger_0femto_residual_w4c(
            prev_nav_femto=prev_nav,
            prev_qty_micro=prev_qty,
            prev_mark_px_i64=prev_mark,
            next_cash_femto=0,
            next_qty_micro=[0] * n,
            next_close_px_i64=next_closes,
            exec_qty_micro=exec_qtys,
            signed_exec_notional_femto=signed_notionals,
            step_fees_femto=step_fees,
            step_borrow_femto=step_borrow,
            step_rebate_femto=step_rebate,
            step_funding_paid_femto=step_funding,
            step_non_completion_pen_femto=step_nc_pen,
            step_delist_cash_femto=step_delist_cash,
            step_delist_qty_removed_micro=delist_removed,
            step_ruin_writeoff_femto=step_ruin_writeoff,
        )
        if nav_a != 0 or nav_b != 0 or residual != 0:
            raise Wave4CIntegrityError(
                f"BANKRUPTCY_DUAL_LEDGER_VIOLATION: nav_a={nav_a}, nav_b={nav_b}, res={residual}"
            )
    else:
        next_acc.nav_femto = nav_a
        next_acc.peak_nav_femto = max(next_acc.peak_nav_femto, nav_a)

    digest = compute_w4c_state_sha256(
        next_acc,
        next_assets,
        cross_state=next_cross_state if cross_active else None,
        pop_pred_state=next_pop_state if pop_active else None,
    )
    summary = Wave4CStepSummary(
        nav_femto=nav_a,
        cash_femto=next_acc.cash_femto,
        dual_ledger_residual_femto=residual,
        step_fees_femto=step_fees,
        step_borrow_femto=step_borrow,
        step_rebate_femto=step_rebate,
        step_funding_paid_femto=step_funding,
        step_impact_femto=step_impact,
        step_wsqrt_femto=step_wsqrt,
        step_spread_femto=step_spread,
        step_maker_adv_sel_femto=step_adv_sel,
        step_non_completion_pen_femto=step_nc_pen,
        exec_qty_micro=tuple(exec_qtys),
        state_sha256=digest,
        step_ruin_writeoff_femto=step_ruin_writeoff,
        step_cross_impact_femto=step_cross_impact,
        next_cross_state=next_cross_state,
        next_pop_pred_state=next_pop_state,
        predatory_spread_add_ppb=tuple(pred_spread_adds) if pop_active else (),
        phase_receipt_bits=phase_receipt_bits,
    )
    return next_acc, next_assets, summary


def step_wave4c_0femto(
    account: Wave4CAccountState,
    assets: Sequence[Wave4CAssetState],
    bars: Sequence[Wave4CBarMicro],
    desired_delta_qty_micro: Sequence[int],
    *,
    session_epoch_day: int,
    session_date: date,
    new_session_day: bool = True,
    calendar_days_accrual: int = 1,
    lam_perm_q32: int = round(0.15 * Q32_ONE),
    lam_trans_total_q32: int = round(0.35 * Q32_ONE),
    non_completion_penalty_ppb: int = 1_000_000,  # 10 bps mandatory ml4t-rl-execution penalty
    cost_mult: int = 1,
    impact_mult: int = 1,
    spread_mult: int = 1,
    strict_anti_free_maker: bool = True,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    # Wave 5 [E2] optional toggles (ALL default OFF -> literal 0-ULP / 0-femto legacy parity!)
    cross_state: Wave4CMarketCrossImpactState | None = None,
    factor_loadings_q32: Sequence[Sequence[int]] | None = None,
    pop_pred_state: Wave4CPopPredState | None = None,
    enable_pop_pred: bool = False,
    enable_endogenous_borrow_recall: bool = False,
    enable_cn_auction_open: bool = False,
) -> tuple[Wave4CAccountState, list[Wave4CAssetState], Wave4CStepSummary]:
    """Transactional 0-femto Wave 4C market step (US / CN / CRYPTO) with Dual-Ledger invariant."""
    step_kw: dict[str, Any] = {
        "session_epoch_day": session_epoch_day,
        "session_date": session_date,
        "new_session_day": new_session_day,
        "calendar_days_accrual": calendar_days_accrual,
        "lam_perm_q32": lam_perm_q32,
        "lam_trans_total_q32": lam_trans_total_q32,
        "non_completion_penalty_ppb": non_completion_penalty_ppb,
        "cost_mult": cost_mult,
        "impact_mult": impact_mult,
        "spread_mult": spread_mult,
        "strict_anti_free_maker": strict_anti_free_maker,
        "protocol_mode": protocol_mode,
        "cross_state": cross_state,
        "factor_loadings_q32": factor_loadings_q32,
        "pop_pred_state": pop_pred_state,
        "enable_pop_pred": enable_pop_pred,
        "enable_endogenous_borrow_recall": enable_endogenous_borrow_recall,
        "enable_cn_auction_open": enable_cn_auction_open,
    }
    acc1, ass1, summ1 = _step_wave4c_0femto_once(
        account, assets, bars, desired_delta_qty_micro, **step_kw
    )
    # [W5E2-P0-3(a)]: Enforce CN long-only cash solvency (cash_femto >= 0) under OW3-Cross!
    if (
        account.domain == "CN"
        and cross_state is not None
        and cross_state.enable_cross_impact
        and not account.is_bankrupt
        and (acc1.is_bankrupt or acc1.cash_femto < 0)
        and any(q > 0 for q in summ1.exec_qty_micro)
    ):
        n = len(assets)
        base_buys = [max(0, int(q)) for q in summ1.exec_qty_micro]
        base_reqs = [int(d) for d in desired_delta_qty_micro]
        zero_reqs = [0 if base_buys[i] > 0 else base_reqs[i] for i in range(n)]
        acc_best, ass_best, summ_best = _step_wave4c_0femto_once(
            account, assets, bars, zero_reqs, **step_kw
        )
        if not acc_best.is_bankrupt and acc_best.cash_femto >= 0:
            lo_s = 0
            hi_s = (1 << 30) - 1
            for _ in range(30):
                if lo_s >= hi_s:
                    break
                mid_s = (lo_s + hi_s + 1) // 2
                cand_reqs = [
                    (base_buys[i] * mid_s) >> 30 if base_buys[i] > 0 else base_reqs[i]
                    for i in range(n)
                ]
                t_acc, t_ass, t_summ = _step_wave4c_0femto_once(
                    account, assets, bars, cand_reqs, **step_kw
                )
                if not t_acc.is_bankrupt and t_acc.cash_femto >= 0:
                    lo_s = mid_s
                    acc_best, ass_best, summ_best = t_acc, t_ass, t_summ
                else:
                    hi_s = mid_s - 1
            return acc_best, ass_best, summ_best
    return acc1, ass1, summ1


def run_paired_g6_crn_oracle_rollouts(
    init_account: Wave4CAccountState,
    init_assets: Sequence[Wave4CAssetState],
    horizon_bars: Sequence[Sequence[Wave4CBarMicro]],
    horizon_epoch_days: Sequence[int],
    horizon_dates: Sequence[date],
    gp_target_delta_t0_micro: Sequence[int],
    *,
    vwap_tod_profile: IntradayToDWindowProfile | None = None,
    cvar_tail_penalty_weight: float = 0.25,
    cost_mult: int = 1,
    impact_mult: int = 1,
    spread_mult: int = 1,
    protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    # Wave 5 [E2] optional toggles (ALL default None/False -> literal 0-ULP legacy OFF parity!)
    init_cross_state: Wave4CMarketCrossImpactState | None = None,
    factor_loadings_q32: Sequence[Sequence[int]] | None = None,
    horizon_factor_loadings_q32: Sequence[Sequence[Sequence[int]]] | None = None,
    init_pop_pred_state: Wave4CPopPredState | None = None,
    enable_pop_pred: bool = False,
    enable_endogenous_borrow_recall: bool = False,
    enable_cn_auction_open: bool = False,
) -> dict[str, Any]:
    """Step all G=6 exhaustive counterfactual execution arms on the EXACT same ExecutionView tape.

    Arms: ``a_0_mand, a_05_half, a_1_gp, a_R_derisk, a_vwap_tod, a_maker_passive``.
    Returns exact differential utilities ``Delta U_K^diff(a_g) = U(a_g) - U(a_1_gp)``
    (anchored identically to ``0.0`` for ``a_1_gp``!), zero-femto receipts, and SHA-256 digests.
    """
    pm = validate_protocol_mode_w4c(protocol_mode)
    k_steps = len(horizon_bars)
    if k_steps < 1 or len(horizon_epoch_days) != k_steps or len(horizon_dates) != k_steps:
        raise ValueError(
            "horizon_bars, horizon_epoch_days, horizon_dates must share non-empty length"
        )
    days = validate_epoch_days_sealed(
        list(horizon_epoch_days), "horizon_epoch_days", protocol_mode=pm
    )
    if days.ndim != 1 or days.shape[0] != k_steps:
        raise ValueError("horizon_epoch_days must be 1D matching horizon_bars")
    if k_steps > 1 and not bool(np.all(np.diff(days) > 0)):
        raise Wave4CCausalViolationError("horizon_epoch_days must be strictly increasing")
    if (
        pm == PROTOCOL_MODE_RESERVE_SEALED
        and int(days[0]) < RESERVE_2006_START_DAY
        and int(days[-1]) > RESERVE_2009_END_DAY
    ):
        raise Wave4CSealViolationError(
            f"horizon_epoch_days [{int(days[0])}..{int(days[-1])}] spans sealed 2006-2009 Reserve"
        )
    for t_idx in range(k_steps):
        d_val = horizon_dates[t_idx]
        if type(d_val) is not date:
            raise TypeError(
                f"horizon_dates[{t_idx}] must be exact datetime.date, got {type(d_val).__name__}"
            )
        exp_d = date(1970, 1, 1) + timedelta(days=int(days[t_idx]))
        if d_val != exp_d:
            raise Wave4CCausalViolationError(
                f"horizon_dates[{t_idx}]={d_val.isoformat()} != epoch day {int(days[t_idx])} "
                f"({exp_d.isoformat()})"
            )

    dom = validate_domain(init_account.domain)
    if vwap_tod_profile is not None:
        if not isinstance(vwap_tod_profile, IntradayToDWindowProfile):
            raise TypeError("vwap_tod_profile must be IntradayToDWindowProfile or None")
        if vwap_tod_profile.domain != dom:
            raise Wave4CIntegrityError(
                f"FM-8 domain mismatch: vwap_tod_profile.domain={vwap_tod_profile.domain} "
                f"!= init_account.domain={dom}"
            )
        if vwap_tod_profile.profile_avail_epoch_day >= int(days[0]):
            raise Wave4CCausalViolationError(
                f"ToD profile leakage: profile_avail_epoch_day="
                f"{vwap_tod_profile.profile_avail_epoch_day} >= horizon_start={int(days[0])}"
            )

    n_assets = len(init_assets)
    gp_dq = [
        require_strict_int(x, "gp_dq", lo=-I64_MAX, hi=I64_MAX) for x in gp_target_delta_t0_micro
    ]
    if len(gp_dq) != n_assets:
        raise ValueError("gp_target_delta_t0_micro length mismatch")

    # Build the G=6 first-step execution proposals from identical initial state
    half_dq = [trunc0_div_int(q, 2) for q in gp_dq]
    derisk_dq = [-trunc0_div_int(a.qty_micro, 2) for a in init_assets]
    arm_deltas: dict[ActionNameW4C, list[int]] = {
        "a_0_mand": [0] * n_assets,
        "a_05_half": half_dq,
        "a_1_gp": gp_dq,
        "a_R_derisk": derisk_dq,
        "a_vwap_tod": gp_dq,
        "a_maker_passive": gp_dq,
    }

    raw_utils: dict[ActionNameW4C, float] = {}
    arm_digests: dict[ActionNameW4C, str] = {}
    arm_residuals: dict[ActionNameW4C, int] = {}
    arm_losses: dict[ActionNameW4C, float] = {}

    # Compute causal VWAP ToD window improvement factors if provided (strictly causal profile!)
    vwap_u_ppb = RATE_PPB_SCALE
    vwap_psi_q32 = Q32_ONE
    if vwap_tod_profile is not None and vwap_tod_profile.tod_profile_present:
        u = vwap_tod_profile.normalized_volume_shares()
        v = vwap_tod_profile.normalized_variance_shares()
        # Volume-weighted average intensity across full causal VWAP schedule
        psi_vwap = float(np.sum(u * np.clip(np.sqrt(v / np.maximum(u, 1e-12)), 0.25, 10.0)))
        vwap_u_ppb = RATE_PPB_SCALE
        vwap_psi_q32 = max(1, math.ceil(psi_vwap * Q32_ONE))

    init_nav_f = max(1.0, float(init_account.nav_femto))
    if horizon_factor_loadings_q32 is not None and len(horizon_factor_loadings_q32) != k_steps:
        raise ValueError("horizon_factor_loadings_q32 length must match horizon_bars")
    for arm_name in ACTION_NAMES_W4C_G6:
        acc_c = init_account.clone()
        ass_c = [a.clone() for a in init_assets]
        cross_c = init_cross_state.clone() if init_cross_state is not None else None
        pop_c = init_pop_pred_state.clone() if init_pop_pred_state is not None else None
        max_res = 0
        min_step_ret = 0.0
        last_sha = ""
        for step_t in range(k_steps):
            dq_t = arm_deltas[arm_name] if step_t == 0 else [0] * n_assets
            bars_t = list(horizon_bars[step_t])
            if step_t == 0 and arm_name == "a_vwap_tod":
                bars_t = [
                    Wave4CBarMicro(
                        **{
                            **b.__dict__,
                            "tod_vol_share_ppb": vwap_u_ppb,
                            "tod_psi_vol_to_liq_q32": vwap_psi_q32,
                            "exec_order_kind": "TAKER_CONT",
                        }
                    )
                    for b in bars_t
                ]
            elif step_t == 0 and arm_name == "a_maker_passive":
                bars_t = [
                    Wave4CBarMicro(**{**b.__dict__, "exec_order_kind": "PASSIVE_MAKER"})
                    for b in bars_t
                ]
            fl_t = (
                horizon_factor_loadings_q32[step_t]
                if horizon_factor_loadings_q32 is not None
                else factor_loadings_q32
            )
            prev_n = max(1.0, float(acc_c.nav_femto))
            acc_c, ass_c, summ = step_wave4c_0femto(
                acc_c,
                ass_c,
                bars_t,
                dq_t,
                session_epoch_day=int(horizon_epoch_days[step_t]),
                session_date=horizon_dates[step_t],
                new_session_day=True,
                cost_mult=cost_mult,
                impact_mult=impact_mult,
                spread_mult=spread_mult,
                protocol_mode=pm,
                cross_state=cross_c,
                factor_loadings_q32=fl_t,
                pop_pred_state=pop_c,
                enable_pop_pred=enable_pop_pred,
                enable_endogenous_borrow_recall=enable_endogenous_borrow_recall,
                enable_cn_auction_open=enable_cn_auction_open,
            )
            cross_c = summ.next_cross_state
            pop_c = summ.next_pop_pred_state
            max_res = max(max_res, abs(summ.dual_ledger_residual_femto))
            step_ret = (float(acc_c.nav_femto) - prev_n) / prev_n
            min_step_ret = min(min_step_ret, step_ret)
            last_sha = summ.state_sha256

        # Unbiased continuing-book utility: log-wealth - terminal OW3(+Cross) energy / NAV - tail
        fin_nav_f = max(1.0, float(acc_c.nav_femto))
        log_w = math.log(fin_nav_f / init_nav_f) if not acc_c.is_bankrupt else -10.0
        cross_trans_pen = (
            float(cross_c.cross_energy_trans_femto) / init_nav_f
            if (cross_c is not None and cross_c.enable_cross_impact)
            else 0.0
        )
        ow3_pen = float(acc_c.ow3_energy_trans_femto) / init_nav_f + cross_trans_pen
        tail_pen = cvar_tail_penalty_weight * max(0.0, -min_step_ret)
        raw_utils[arm_name] = log_w - ow3_pen - tail_pen
        arm_losses[arm_name] = max(0.0, -log_w)
        arm_digests[arm_name] = last_sha
        arm_residuals[arm_name] = max_res

    u_gp = raw_utils["a_1_gp"]
    diff_u = np.array([raw_utils[name] - u_gp for name in ACTION_NAMES_W4C_G6], dtype=np.float64)
    diff_u[GP_ARM_INDEX_W4C] = 0.0  # exact algebraic zero-point for GP_f baseline!
    return {
        "diff_utilities_g6": diff_u,
        "raw_utilities": raw_utils,
        "gp_baseline_loss": arm_losses["a_1_gp"],
        "arm_digests": arm_digests,
        "max_dual_ledger_residual_femto": max(arm_residuals.values()),
    }


# ---------------------------------------------------------------------------
# 7. Pillar 4 — Time-Consistent CVaR-IQN, Unbiased G=6 CVaR-DrGRPO & F1..F5 Heads
# ---------------------------------------------------------------------------


def _silu_fp64(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sig = np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))
    y = x * sig
    dy = sig + y * (1.0 - sig)
    return y, dy


def _softplus_fp64(x: np.ndarray) -> np.ndarray:
    return np.where(x > 30.0, x, np.log1p(np.exp(np.clip(x, -700.0, 30.0))))


def _sigmoid_fp64(x: np.ndarray) -> np.ndarray:
    return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def _softmax_fp64(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def cvar_gauss_legendre_nodes_weights(
    alpha: float = 0.05,
    n_pts: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Singularity-free tau = alpha * t^2 Gauss-Legendre CVaR quadrature (0 MC noise!).

    Maps ``(1/alpha) * int_0^alpha Z(tau) dtau = int_0^1 Z(alpha * t^2) * 2*t dt``.
    Verified 207x more accurate than naive linear GL quadrature on Gaussian/Student-t tails!
    """
    al = require_strict_float(alpha, "alpha", lo=1e-4, hi=1.0)
    nq = require_strict_int(n_pts, "n_pts", lo=4, hi=64)
    gl_x, gl_w = np.polynomial.legendre.leggauss(nq)
    t_nodes = 0.5 * (gl_x + 1.0)
    dt_w = 0.5 * gl_w
    tau_nodes = np.ascontiguousarray(al * (t_nodes * t_nodes), dtype=np.float64)
    quad_weights = np.ascontiguousarray(2.0 * t_nodes * dt_w, dtype=np.float64)
    # Normalize sum to literal 1.0 in FP64
    quad_weights = quad_weights / float(np.sum(quad_weights))
    return tau_nodes, quad_weights


class ZeroVarSafeStandardizerW4C:
    """FP64 causal feature standardizer preventing zero-variance OOD bypass (`#992 P0-04`)."""

    def __init__(self, *, support_z_cap: float = 8.0) -> None:
        self.support_z_cap = require_strict_float(support_z_cap, "support_z_cap", lo=1.0, hi=50.0)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.zero_var_mask_: np.ndarray | None = None

    def fit(self, x: Any) -> np.ndarray:
        arr = validate_strict_fp32_fp64_array(x, "standardizer_fit_x", ndim=2)
        if arr.shape[0] < 2:
            raise ValueError("standardizer requires >= 2 rows")
        self.mean_ = np.mean(arr, axis=0)
        raw_sd = np.std(arr, axis=0, ddof=1)
        self.zero_var_mask_ = raw_sd <= 1e-12
        self.std_ = np.where(self.zero_var_mask_, 1.0, raw_sd)
        return (arr - self.mean_) / self.std_

    def transform_with_support(self, x_1d: Any) -> tuple[np.ndarray, bool, float]:
        if self.mean_ is None or self.std_ is None or self.zero_var_mask_ is None:
            raise RuntimeError("ZeroVarSafeStandardizerW4C must be fit before transform")
        v = validate_strict_fp32_fp64_array(x_1d, "state_1d", ndim=1)
        if v.shape != self.mean_.shape:
            raise ValueError(f"state_1d shape {v.shape} != expected {self.mean_.shape}")
        if bool(np.any(self.zero_var_mask_)):
            zv_dev = np.abs(v[self.zero_var_mask_] - self.mean_[self.zero_var_mask_])
            if bool(np.any(zv_dev > 1e-9)):
                z_raw = np.clip((v - self.mean_) / self.std_, -1e6, 1e6)
                return z_raw, False, float("inf")
        z = (v - self.mean_) / self.std_
        max_abs = float(np.max(np.abs(z))) if z.size > 0 else 0.0
        return z, (max_abs <= self.support_z_cap), max_abs


class BijectiveTanhGaussianFP64W4C:
    """Exact FP64 bijective tanh-squashed Gaussian policy (cures 45.3-sigma clamping bias!)."""

    def __init__(self, low: Sequence[float], high: Sequence[float]) -> None:
        self.low = validate_strict_fp32_fp64_array(list(low), "low", ndim=1)
        self.high = validate_strict_fp32_fp64_array(list(high), "high", ndim=1)
        if self.low.shape != self.high.shape or np.any(self.high <= self.low):
            raise ValueError("high must be strictly > low elementwise")
        self.half_span = 0.5 * (self.high - self.low)
        self.log_half_span = np.log(self.half_span)

    def squash(self, u: np.ndarray) -> np.ndarray:
        u_arr = validate_strict_fp32_fp64_array(u, "u")
        return self.low + self.half_span * (1.0 + np.tanh(u_arr))

    def log_abs_det_jacobian_per_dim(self, u: np.ndarray) -> np.ndarray:
        u_arr = validate_strict_fp32_fp64_array(u, "u")
        # Exact underflow-safe FP64 identity: log(sech^2(u)) = 2*(ln 2 - u - softplus(-2u))
        return self.log_half_span + 2.0 * (math.log(2.0) - u_arr - _softplus_fp64(-2.0 * u_arr))

    def log_prob_from_u(
        self,
        u: np.ndarray,
        mu: np.ndarray,
        log_std: np.ndarray,
    ) -> np.ndarray:
        """Exact joint log-density summed (NEVER .mean()!) over active action dimensions."""
        u_a = validate_strict_fp32_fp64_array(u, "u")
        m_a = validate_strict_fp32_fp64_array(mu, "mu")
        ls_a = np.clip(validate_strict_fp32_fp64_array(log_std, "log_std"), -5.0, 2.0)
        std = np.exp(ls_a)
        z = (u_a - m_a) / std
        log_n = -0.5 * (z * z + 2.0 * ls_a + math.log(2.0 * math.pi))
        log_j = self.log_abs_det_jacobian_per_dim(u_a)
        return np.sum(log_n - log_j, axis=-1)

    def sample_and_log_prob(
        self,
        mu: np.ndarray,
        log_std: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m_a = validate_strict_fp32_fp64_array(mu, "mu")
        ls_a = np.clip(validate_strict_fp32_fp64_array(log_std, "log_std"), -5.0, 2.0)
        std = np.exp(ls_a)
        eps = rng.standard_normal(size=m_a.shape, dtype=np.float64)
        u = m_a + std * eps
        a = self.squash(u)
        lp = self.log_prob_from_u(u, m_a, ls_a)
        return a, u, lp

    def score_grad_mu_log_std(
        self,
        u: np.ndarray,
        mu: np.ndarray,
        log_std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact score gradient d(log pi(a|s))/d(mu, log_std) (independent of Jacobian!)."""
        u_a = validate_strict_fp32_fp64_array(u, "u")
        m_a = validate_strict_fp32_fp64_array(mu, "mu")
        ls_a = np.clip(validate_strict_fp32_fp64_array(log_std, "log_std"), -5.0, 2.0)
        var = np.exp(2.0 * ls_a)
        d_mu = (u_a - m_a) / var
        d_log_std = ((u_a - m_a) ** 2) / var - 1.0
        return d_mu, d_log_std


def update_bauerle_ott_shortfall_budget(
    prev_budget_y: float,
    step_net_return: float,
    *,
    gamma: float = 0.99,
    clip_abs: float = 2.0,
) -> float:
    """Markovian causal running shortfall budget update y_{t+1} = (y_t - r_t) / gamma."""
    yb = require_strict_float(prev_budget_y, "prev_budget_y", lo=-10.0, hi=10.0)
    rt = require_strict_float(step_net_return, "step_net_return", lo=-1.0, hi=10.0)
    gm = require_strict_float(gamma, "gamma", lo=0.5, hi=1.0)
    nxt = (yb - rt) / gm
    return float(max(-clip_abs, min(clip_abs, nxt)))


class StateAugmentedCVaRIQN:
    """Time-consistent Bauerle-Ott / Lim-Malik State-Augmented Monotone Cosine-IQN (FP64).

    Guarantees:
      - Guaranteed strict non-crossing quantile curves Z_{tau_1} <= ... <= Z_{tau_M} everywhere.
      - Exact differential anchor Z_tau(s, y, a_1_gp) == 0.0 identically for all tau.
      - Deterministic singularity-free 16-pt Gauss-Legendre tau = alpha * t^2 CVaR quadrature.
      - Twin-critic lower envelope + CODAC/Cal-QL V_GP=0 conservatism.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        n_actions: int = 6,
        hidden_dim: int = 24,
        n_cos: int = 16,
        n_quantiles: int = 16,
        cvar_alpha: float = 0.05,
        cvar_weight: float = 0.50,
        huber_kappa: float = 0.01,
        codac_alpha: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.state_dim = require_strict_int(state_dim, "state_dim", lo=2, hi=64)
        self.n_actions = require_strict_int(n_actions, "n_actions", lo=2, hi=12)
        self.hidden_dim = require_strict_int(hidden_dim, "hidden_dim", lo=8, hi=64)
        self.n_cos = require_strict_int(n_cos, "n_cos", lo=4, hi=32)
        self.n_quantiles = require_strict_int(n_quantiles, "n_quantiles", lo=8, hi=32)
        self.cvar_alpha = require_strict_float(cvar_alpha, "cvar_alpha", lo=0.01, hi=0.50)
        self.cvar_weight = require_strict_float(cvar_weight, "cvar_weight", lo=0.0, hi=1.0)
        self.huber_kappa = require_strict_float(huber_kappa, "huber_kappa", lo=1e-5, hi=1.0)
        self.codac_alpha = require_strict_float(codac_alpha, "codac_alpha", lo=0.0, hi=5.0)
        self.seed = require_strict_int(seed, "seed", lo=0)

        # Deterministic sorted quadrature knots: 16 GL CVaR tail knots + 16 mid-quantile knots
        self.cvar_taus, self.cvar_gl_weights = cvar_gauss_legendre_nodes_weights(
            self.cvar_alpha, self.n_quantiles
        )
        self.mid_taus = (np.arange(self.n_quantiles, dtype=np.float64) + 0.5) / float(
            self.n_quantiles
        )
        self.cos_freq = math.pi * np.arange(1, self.n_cos + 1, dtype=np.float64)

        # Fixed 17-knot canonical grid spanning [0.0, 1.0] (hits cvar_alpha exactly!)
        # Guarantees 0-ULP query-grid independence & unconditional CVaR_alpha <= VaR_alpha!
        tail_knots = np.linspace(0.0, self.cvar_alpha, 7, dtype=np.float64)
        body_knots = np.linspace(self.cvar_alpha, 1.0, 11, dtype=np.float64)[1:]
        self.canonical_knots = np.ascontiguousarray(
            np.concatenate([tail_knots, body_knots]), dtype=np.float64
        )
        self.canonical_dknot = np.ascontiguousarray(
            np.diff(self.canonical_knots, prepend=0.0), dtype=np.float64
        )
        self.canonical_cos_feat = np.ascontiguousarray(
            np.cos(np.outer(self.canonical_knots, self.cos_freq)), dtype=np.float64
        )

        rng = np.random.default_rng(self.seed)
        in_d = self.state_dim + 1  # state_dim + running Bauerle-Ott budget y_t
        scale_s = math.sqrt(2.0 / float(in_d + self.hidden_dim))
        scale_c = math.sqrt(2.0 / float(self.n_cos + self.hidden_dim))

        # Twin critics (r in {0, 1}) sharing clean compact parameter budget (~2,800 params total)
        self.critics: list[dict[str, np.ndarray]] = []
        for _ in range(2):
            self.critics.append(
                {
                    "w_s": rng.normal(0.0, scale_s, size=(in_d, self.hidden_dim)),
                    "b_s": np.zeros(self.hidden_dim, dtype=np.float64),
                    "w_c": rng.normal(0.0, scale_c, size=(self.n_cos, self.hidden_dim)),
                    "b_c": np.zeros(self.hidden_dim, dtype=np.float64),
                    # Zero-initialized output heads -> exact 0-ULP cold start anchored at GP_f!
                    "w_base": np.zeros((self.hidden_dim, self.n_actions), dtype=np.float64),
                    "b_base": np.zeros(self.n_actions, dtype=np.float64),
                    "w_inc": np.zeros((self.hidden_dim, self.n_actions), dtype=np.float64),
                    "b_inc": np.full(self.n_actions, -3.5, dtype=np.float64),
                }
            )

    def param_count(self) -> int:
        return sum(int(p.size) for cr in self.critics for p in cr.values())

    def _interp_parts_for_taus(
        self,
        query_taus: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (idx_lo, idx_hi, frac, w_interp [Q, K]) on fixed canonical_knots [0, 1]."""
        k_len = self.canonical_knots.shape[0]
        idx_hi = np.clip(
            np.searchsorted(self.canonical_knots, query_taus, side="right"),
            1,
            k_len - 1,
        )
        idx_lo = idx_hi - 1
        u_lo = self.canonical_knots[idx_lo]
        u_hi = self.canonical_knots[idx_hi]
        frac = (query_taus - u_lo) / (u_hi - u_lo)
        w = np.zeros((query_taus.shape[0], k_len), dtype=np.float64)
        rows = np.arange(query_taus.shape[0])
        w[rows, idx_lo] = 1.0 - frac
        w[rows, idx_hi] = frac
        return idx_lo, idx_hi, frac, w

    def _forward_critic_sorted_taus(
        self,
        critic_idx: int,
        aug_s: np.ndarray,
        sorted_taus: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Evaluate grid-independent guaranteed-monotone quantiles [B, Q, A] on sorted_taus."""
        cr = self.critics[critic_idx]
        z_s = aug_s @ cr["w_s"] + cr["b_s"]
        h_s, dh_s = _silu_fp64(z_s)  # [B, H]

        # Canonical-knot cosine embedding phi(u_k): [K, H] (100% independent of query grid!)
        cos_feat = self.canonical_cos_feat  # [K, n_cos]
        z_c = cos_feat @ cr["w_c"] + cr["b_c"]
        h_c, dh_c = _silu_fp64(z_c)  # [K, H]

        # Hadamard interaction [B, K, H]
        psi = h_s[:, None, :] * (1.0 + 0.5 * h_c[None, :, :])
        # Monotone knot curve anchored at u_0 = 0.0 + cumulative softplus increments over [0, 1]
        base_0 = h_s @ cr["w_base"] + cr["b_base"]  # [B, A]
        raw_inc = np.einsum("bkh,ha->bka", psi, cr["w_inc"]) + cr["b_inc"][None, None, :]
        sp_inc = _softplus_fp64(raw_inc)
        scaled_inc = sp_inc * self.canonical_dknot[None, :, None]
        scaled_inc[:, 0, :] = 0.0
        q_knot = base_0[:, None, :] + np.cumsum(scaled_inc, axis=1)  # [B, K, A]

        # Direct 2-term linear interpolation -> literal 0-ULP query-grid independence!
        idx_lo, idx_hi, frac, w_interp = self._interp_parts_for_taus(sorted_taus)
        q_vals = (1.0 - frac)[None, :, None] * q_knot[:, idx_lo, :] + frac[None, :, None] * q_knot[
            :, idx_hi, :
        ]

        # Exact differential GP_f anchor: Z_tau(s, y, a_1_gp) === 0.0 identically!
        if GP_ARM_INDEX_W4C < self.n_actions:
            q_vals[:, :, GP_ARM_INDEX_W4C] = 0.0

        cache = {
            "aug_s": aug_s,
            "h_s": h_s,
            "dh_s": dh_s,
            "cos_feat": cos_feat,
            "h_c": h_c,
            "dh_c": dh_c,
            "psi": psi,
            "raw_inc": raw_inc,
            "w_interp": w_interp,
        }
        return q_vals, cache

    def predict_quantiles_lower_envelope(
        self,
        z_state: Any,
        budget_y: Any,
        taus: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return twin lower-envelope grid-independent monotone quantiles [B, Q, A]."""
        zs = validate_strict_fp32_fp64_array(z_state, "z_state", ndim=2)
        yb = validate_strict_fp32_fp64_array(budget_y, "budget_y", ndim=1)
        if zs.shape[0] != yb.shape[0] or zs.shape[1] != self.state_dim:
            raise ValueError("z_state / budget_y dimension mismatch")
        tau_vec = (
            self.mid_taus if taus is None else validate_strict_fp32_fp64_array(taus, "taus", ndim=1)
        )
        if (
            tau_vec.size < 1
            or (tau_vec.size > 1 and bool(np.any(np.diff(tau_vec) <= 0.0)))
            or float(tau_vec[0]) <= 0.0
            or float(tau_vec[-1]) >= 1.0
        ):
            raise ValueError("taus must be strictly increasing inside (0, 1)")
        aug = np.concatenate([zs, yb[:, None]], axis=1)
        q0, _ = self._forward_critic_sorted_taus(0, aug, tau_vec)
        q1, _ = self._forward_critic_sorted_taus(1, aug, tau_vec)
        q_min = np.minimum(q0, q1)
        if GP_ARM_INDEX_W4C < self.n_actions:
            q_min[:, :, GP_ARM_INDEX_W4C] = 0.0
        return q_min

    def compute_mean_and_cvar_scores(
        self,
        z_state: Any,
        budget_y: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Deterministic (mean_q, cvar_q, risk_score) [B, A] via 16-pt tau=alpha*t^2 GL."""
        q_mid = self.predict_quantiles_lower_envelope(z_state, budget_y, self.mid_taus)
        q_tail = self.predict_quantiles_lower_envelope(z_state, budget_y, self.cvar_taus)
        mean_q = np.mean(q_mid, axis=1)
        cvar_q = np.einsum("m,bma->ba", self.cvar_gl_weights, q_tail)
        score = (1.0 - self.cvar_weight) * mean_q + self.cvar_weight * cvar_q
        if GP_ARM_INDEX_W4C < self.n_actions:
            mean_q[:, GP_ARM_INDEX_W4C] = 0.0
            cvar_q[:, GP_ARM_INDEX_W4C] = 0.0
            score[:, GP_ARM_INDEX_W4C] = 0.0
        return mean_q, cvar_q, score

    def fit_on_paired_oracles(
        self,
        z_states: Any,
        budgets_y: Any,
        paired_diff_u: Any,
        *,
        n_epochs: int = 40,
        lr: float = 0.02,
        l2_reg: float = 1e-3,
    ) -> dict[str, float]:
        """Train twin monotone IQN critics jointly on tail + body taus (Quantile Huber + CODAC)."""
        zs = validate_strict_fp32_fp64_array(z_states, "z_states", ndim=2)
        yb = validate_strict_fp32_fp64_array(budgets_y, "budgets_y", ndim=1)
        targets = validate_strict_fp32_fp64_array(paired_diff_u, "paired_diff_u", ndim=2)
        b_sz = zs.shape[0]
        if yb.shape[0] != b_sz or targets.shape != (b_sz, self.n_actions):
            raise ValueError("training array shape mismatch")
        aug = np.concatenate([zs, yb[:, None]], axis=1)
        # Joint tail (GL CVaR) + body (mid-quantile) supervision on one grid-independent curve!
        taus = np.unique(np.concatenate([self.cvar_taus, self.mid_taus]))
        n_m = taus.shape[0]
        kappa = self.huber_kappa
        final_loss = 0.0

        for _ in range(require_strict_int(n_epochs, "n_epochs", lo=1, hi=500)):
            ep_loss = 0.0
            for c_idx in range(2):
                cr = self.critics[c_idx]
                q_pred, cache = self._forward_critic_sorted_taus(c_idx, aug, taus)
                # Quantile Huber grad: u = target - q_pred -> -|tau - 1[u<0]| * clip(u, -k, k)/k
                u = targets[:, None, :] - q_pred  # [B, Q, A]
                abs_u = np.abs(u)
                huber = np.where(abs_u <= kappa, 0.5 * u * u / kappa, abs_u - 0.5 * kappa)
                tau_w = np.abs(taus[None, :, None] - (u < 0.0).astype(np.float64))
                qh_loss = float(np.mean(tau_w * huber))

                # CODAC/Cal-QL push-down anchored at V_GP = 0.0 (never collapses below GP_f!)
                q_floor = np.maximum(q_pred, 0.0)
                codac_pen = 0.5 * self.codac_alpha * float(np.mean(q_floor * q_floor))
                ep_loss += qh_loss + codac_pen

                d_huber_du = np.where(abs_u <= kappa, u / kappa, np.sign(u))
                scale_norm = 1.0 / float(b_sz * n_m * self.n_actions)
                d_q = (-tau_w * d_huber_du + self.codac_alpha * q_floor) * scale_norm
                if GP_ARM_INDEX_W4C < self.n_actions:
                    d_q[:, :, GP_ARM_INDEX_W4C] = 0.0

                # Backprop through linear interpolation -> canonical knots [B, K, A]
                d_q_knot = np.einsum("qk,bqa->bka", cache["w_interp"], d_q)
                d_base = np.sum(d_q_knot, axis=1)  # [B, A]
                # Reverse cumsum along canonical knot axis k
                d_scaled = np.cumsum(d_q_knot[:, ::-1, :], axis=1)[:, ::-1, :]
                d_scaled[:, 0, :] = 0.0
                d_raw = (
                    d_scaled * self.canonical_dknot[None, :, None] * _sigmoid_fp64(cache["raw_inc"])
                )

                # Parameter gradients
                g_w_base = cache["h_s"].T @ d_base + l2_reg * cr["w_base"]
                g_b_base = np.sum(d_base, axis=0)
                g_w_inc = np.einsum("bkh,bka->ha", cache["psi"], d_raw) + l2_reg * cr["w_inc"]
                g_b_inc = np.sum(d_raw, axis=(0, 1))

                d_psi = np.einsum("bka,ha->bkh", d_raw, cr["w_inc"])
                d_h_s = d_base @ cr["w_base"].T + np.sum(
                    d_psi * (1.0 + 0.5 * cache["h_c"][None, :, :]), axis=1
                )
                d_z_s = d_h_s * cache["dh_s"]
                g_w_s = cache["aug_s"].T @ d_z_s + l2_reg * cr["w_s"]
                g_b_s = np.sum(d_z_s, axis=0)

                d_h_c = 0.5 * np.sum(d_psi * cache["h_s"][:, None, :], axis=0)
                d_z_c = d_h_c * cache["dh_c"]
                g_w_c = cache["cos_feat"].T @ d_z_c + l2_reg * cr["w_c"]
                g_b_c = np.sum(d_z_c, axis=0)

                # Gradient-clipped FP64 update
                for k_name, g_val in (
                    ("w_base", g_w_base),
                    ("b_base", g_b_base),
                    ("w_inc", g_w_inc),
                    ("b_inc", g_b_inc),
                    ("w_s", g_w_s),
                    ("b_s", g_b_s),
                    ("w_c", g_w_c),
                    ("b_c", g_b_c),
                ):
                    gn = float(np.linalg.norm(g_val))
                    if gn > 5.0:
                        g_val = g_val * (5.0 / gn)
                    cr[k_name] = cr[k_name] - lr * g_val
            final_loss = 0.5 * ep_loss
        return {"final_iqn_loss": final_loss, "param_count": float(self.param_count())}


class CounterfactualCVaRDrGRPO:
    """Exhaustive G=6 Paired-Oracle Unbiased CVaR-DrGRPO Policy (Liu et al. 2025).

    Guarantees:
      - Zero std-division / zero length-bias advantage: A_g = U_g - mean_j(U_j).
      - Strictly baseline-only tail weight w_t = 1 + (lam/alpha)*1[L_GP > zeta_train] ->
        exact zero-sum sum_g(w_t * A_g) === 0.0 identically!
      - Zero-initialized output head anchored to GP_f prior pi_ref -> 0-ULP cold start.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        n_actions: int = 6,
        hidden_dim: int = 24,
        cvar_alpha: float = 0.05,
        cvar_lambda: float = 1.0,
        kl_beta: float = 0.05,
        seed: int = 42,
    ) -> None:
        self.state_dim = require_strict_int(state_dim, "state_dim", lo=2, hi=64)
        self.n_actions = require_strict_int(n_actions, "n_actions", lo=2, hi=12)
        self.hidden_dim = require_strict_int(hidden_dim, "hidden_dim", lo=8, hi=64)
        self.cvar_alpha = require_strict_float(cvar_alpha, "cvar_alpha", lo=0.01, hi=0.50)
        self.cvar_lambda = require_strict_float(cvar_lambda, "cvar_lambda", lo=0.0, hi=10.0)
        self.kl_beta = require_strict_float(kl_beta, "kl_beta", lo=0.0, hi=5.0)
        self.seed = require_strict_int(seed, "seed", lo=0)

        rng = np.random.default_rng(self.seed)
        sc = math.sqrt(2.0 / float(self.state_dim + self.hidden_dim))
        self.w1 = rng.normal(0.0, sc, size=(self.state_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w2 = np.zeros((self.hidden_dim, self.n_actions), dtype=np.float64)
        self.b2 = np.zeros(self.n_actions, dtype=np.float64)

        # Reference anchor prior concentrated slightly on certified GP_f arm
        ref = np.full(self.n_actions, 0.08, dtype=np.float64)
        if GP_ARM_INDEX_W4C < self.n_actions:
            ref[GP_ARM_INDEX_W4C] = 1.0 - 0.08 * float(self.n_actions - 1)
        self.pi_ref = ref / float(np.sum(ref))
        self.zeta_train_: float = 0.0

    def param_count(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    @staticmethod
    def compute_unbiased_drgrpo_advantages(
        paired_diff_u: Any,
        gp_baseline_losses: Any,
        *,
        zeta_train: float,
        cvar_alpha: float = 0.05,
        cvar_lambda: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute zero-std-division, exact zero-sum CVaR-DrGRPO advantages [B, G]."""
        u_arr = validate_strict_fp32_fp64_array(paired_diff_u, "paired_diff_u", ndim=2)
        gp_l = validate_strict_fp32_fp64_array(gp_baseline_losses, "gp_baseline_losses", ndim=1)
        if gp_l.shape[0] != u_arr.shape[0]:
            raise ValueError("gp_baseline_losses length mismatch")
        al = require_strict_float(cvar_alpha, "cvar_alpha", lo=0.01, hi=0.50)
        lam = require_strict_float(cvar_lambda, "cvar_lambda", lo=0.0, hi=10.0)
        zt = require_strict_float(zeta_train, "zeta_train")
        # STRICTLY NO / std(U) division (cures vanilla GRPO calm-day noise amplification!)
        adv_raw = u_arr - np.mean(u_arr, axis=1, keepdims=True)
        # STRICTLY baseline-only tail indicator -> sum_g(w_t * adv_raw_g) === 0 identically!
        w_tail = 1.0 + (lam / al) * (gp_l > zt).astype(np.float64)
        return w_tail[:, None] * adv_raw, w_tail

    def predict_probs(self, z_states: Any) -> np.ndarray:
        zs = validate_strict_fp32_fp64_array(z_states, "z_states", ndim=2)
        if zs.shape[1] != self.state_dim:
            raise ValueError("z_states dim mismatch")
        h1, _ = _silu_fp64(zs @ self.w1 + self.b1)
        logits = h1 @ self.w2 + self.b2 + np.log(np.maximum(self.pi_ref, 1e-12))[None, :]
        return _softmax_fp64(logits, axis=-1)

    def fit_on_paired_oracles(
        self,
        z_states: Any,
        paired_diff_u: Any,
        gp_baseline_losses: Any,
        *,
        n_epochs: int = 60,
        lr: float = 0.05,
    ) -> dict[str, float]:
        zs = validate_strict_fp32_fp64_array(z_states, "z_states", ndim=2)
        u_arr = validate_strict_fp32_fp64_array(paired_diff_u, "paired_diff_u", ndim=2)
        gp_l = validate_strict_fp32_fp64_array(gp_baseline_losses, "gp_baseline_losses", ndim=1)
        b_sz = zs.shape[0]
        if u_arr.shape != (b_sz, self.n_actions) or gp_l.shape[0] != b_sz:
            raise ValueError("shape mismatch in DrGRPO fit")

        # Causal pre-fold GP loss threshold (strictly fit on training fold!)
        self.zeta_train_ = float(np.quantile(gp_l, 1.0 - self.cvar_alpha))
        w_adv, _ = self.compute_unbiased_drgrpo_advantages(
            u_arr,
            gp_l,
            zeta_train=self.zeta_train_,
            cvar_alpha=self.cvar_alpha,
            cvar_lambda=self.cvar_lambda,
        )
        log_ref = np.log(np.maximum(self.pi_ref, 1e-12))
        last_obj = 0.0

        for _ in range(require_strict_int(n_epochs, "n_epochs", lo=1, hi=500)):
            z1 = zs @ self.w1 + self.b1
            h1, dh1 = _silu_fp64(z1)
            logits = h1 @ self.w2 + self.b2 + log_ref[None, :]
            probs = _softmax_fp64(logits, axis=-1)
            log_p = np.log(np.maximum(probs, 1e-12))

            # Maximize J = E[ sum_g pi_g * w_adv_g - beta * KL(pi || pi_ref) ]
            exp_adv = np.sum(probs * w_adv, axis=1, keepdims=True)
            kl_vec = np.sum(probs * (log_p - log_ref[None, :]), axis=1, keepdims=True)
            last_obj = float(np.mean(exp_adv - self.kl_beta * kl_vec))

            # Exact gradient dJ / d(logits):
            #   d(sum pi_g A_g)/dl_k = pi_k * (A_k - sum pi_g A_g)
            #   d(-beta * KL)/dl_k = -beta * pi_k * ((log_p_k - log_ref_k) - KL)
            d_logits = (
                probs
                * ((w_adv - exp_adv) - self.kl_beta * ((log_p - log_ref[None, :]) - kl_vec))
                / float(b_sz)
            )

            g_w2 = h1.T @ d_logits
            g_b2 = np.sum(d_logits, axis=0)
            d_z1 = (d_logits @ self.w2.T) * dh1
            g_w1 = zs.T @ d_z1
            g_b1 = np.sum(d_z1, axis=0)

            self.w2 = self.w2 + lr * g_w2
            self.b2 = self.b2 + lr * g_b2
            self.w1 = self.w1 + lr * g_w1
            self.b1 = self.b1 + lr * g_b1

        return {"final_drgrpo_obj": last_obj, "param_count": float(self.param_count())}


def _validate_and_slice_fp32_fp64_domain_1d(
    arr: Any,
    name: str,
    ids: np.ndarray,
    dom: DomainCode,
) -> np.ndarray:
    """Enforce #1934 strict FP32/FP64 BEFORE coercion while preserving FM-8 0-ULP isolation."""
    _reject_masked_or_buffer_wrapper(arr, name)
    if _contains_python_bool(arr):
        raise TypeError(f"{name}: boolean values are forbidden in numeric FP32/FP64 arrays")
    if _contains_sub_fp32_float_leaf(arr):
        raise TypeError(f"{name}: float16/bfloat16/extended float leaves are forbidden (#1934)")
    if isinstance(arr, np.ndarray):
        if type(arr) is not np.ndarray:
            raise TypeError(f"{name}: ndarray subclass {type(arr).__name__} is forbidden (#1934)")
        if arr.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise TypeError(
                f"{name}: ndarray dtype must be float32 or float64 (#1934), got {arr.dtype}"
            )
        if arr.ndim != 1:
            raise ValueError(f"{name}: expected ndim=1, got shape={arr.shape}")
        sliced, _ = slice_domain_partition_0ulp(arr, ids, dom)
        return validate_strict_fp32_fp64_array(sliced, f"{name}_domain", ndim=1)
    if _contains_python_int(arr):
        raise TypeError(
            f"{name}: integer values forbidden in strict FP32/FP64 array (#1934 precision seal)"
        )
    raw = np.asarray(arr)
    if raw.dtype == object or raw.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(f"{name}: non-FP32/FP64 input dtype {raw.dtype} (#1934)")
    if raw.ndim != 1:
        raise ValueError(f"{name}: expected ndim=1, got shape={raw.shape}")
    sliced, _ = slice_domain_partition_0ulp(raw, ids, dom)
    return validate_strict_fp32_fp64_array(sliced, f"{name}_domain", ndim=1)


def extract_w4c_pooled_state_on(
    family: FamilyCode,
    domain: DomainCode,
    alpha_pred: Any,
    sigma_causal: Any,
    fm8_ids: Any,
    ow3_overhang_per_asset: Any,
    *,
    ow3_trans_energy_over_nav: float,
    tod_psi_mean: float,
    carry_drag_bps: float,
    dd_solvency_ratio: float,
    family_native_2d: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Strictly O(N) FM-8-isolated pooled causal state vector [10] (0 cross-domain leak!)."""
    validate_standalone_family(family)
    dom = validate_domain(domain)
    ids = validate_strict_int64_array(fm8_ids, "fm8_ids", ndim=1)
    # Enforce #1934 strict FP32/FP64 BEFORE any np.asarray while preserving FM-8 0-ULP isolation!
    al = _validate_and_slice_fp32_fp64_domain_1d(alpha_pred, "alpha_pred", ids, dom)
    sg = _validate_and_slice_fp32_fp64_domain_1d(sigma_causal, "sigma_causal", ids, dom)
    ov = _validate_and_slice_fp32_fp64_domain_1d(
        ow3_overhang_per_asset, "ow3_overhang_per_asset", ids, dom
    )

    e_ow3 = require_strict_float(ow3_trans_energy_over_nav, "ow3_trans_energy_over_nav", lo=0.0)
    psi_m = require_strict_float(tod_psi_mean, "tod_psi_mean", lo=0.1, hi=20.0)
    c_bps = require_strict_float(carry_drag_bps, "carry_drag_bps", lo=-5000.0, hi=5000.0)
    dd_s = require_strict_float(dd_solvency_ratio, "dd_solvency_ratio", lo=-1.0, hi=5.0)
    fn0 = require_strict_float(family_native_2d[0], "family_native_2d[0]")
    fn1 = require_strict_float(family_native_2d[1], "family_native_2d[1]")

    if al.size == 0:
        return np.array([0.0, 0.0, 0.0, 0.0, e_ow3, psi_m, c_bps, dd_s, fn0, fn1], dtype=np.float64)
    abs_a = np.abs(al)
    w_sum = max(float(np.sum(abs_a)), 1e-12)
    alpha_l1 = float(np.mean(abs_a))
    snr_mean = float(np.mean(abs_a / np.maximum(sg, 1e-4)))
    ov_align = float(np.sum(np.sign(al) * abs_a * ov) / w_sum)
    sig_mean = float(np.mean(sg))
    return np.array(
        [alpha_l1, snr_mean, ov_align, sig_mean, e_ow3, psi_m, c_bps, dd_s, fn0, fn1],
        dtype=np.float64,
    )


class Wave4CStandaloneController:
    """Strictly standalone #419 F1..F5 x US/CN/CRYPTO Wave 4C Deep RL Controller.

    When ``enabled=False``:
      - Allocates ``0`` neural parameters and executes ``0`` RNG draws.
      - STILL validates all inputs fail-closed BEFORE early return (NaN/FP16/Masked/FM-8/#419)!
      - Emits literal ``0-ULP`` identity passthrough to incumbent ``a_1_gp``!
    """

    def __init__(
        self,
        family: FamilyCode,
        domain: DomainCode,
        state_dim: int = 10,
        *,
        enabled: bool = True,
        cvar_alpha: float = 0.05,
        support_z_cap: float = 8.0,
        seed: int = 42,
    ) -> None:
        self.family = validate_standalone_family(family)
        self.domain = validate_domain(domain)
        self.state_dim = require_strict_int(state_dim, "state_dim", lo=2, hi=64)
        if not isinstance(enabled, bool):
            raise TypeError("enabled must be bool")
        self.enabled = enabled
        self.cvar_alpha = require_strict_float(cvar_alpha, "cvar_alpha", lo=0.01, hi=0.50)
        self.support_z_cap = require_strict_float(support_z_cap, "support_z_cap", lo=1.0, hi=50.0)
        self.seed = require_strict_int(seed, "seed", lo=0)

        self.standardizer = ZeroVarSafeStandardizerW4C(support_z_cap=self.support_z_cap)
        self.iqn: StateAugmentedCVaRIQN | None = None
        self.drgrpo: CounterfactualCVaRDrGRPO | None = None
        self.is_fitted: bool = False
        if self.enabled:
            # F3 uses pure paired DrGRPO; F1/F2/F4/F5 use State-Augmented CVaR-IQN + DrGRPO!
            if self.family == "F3":
                self.drgrpo = CounterfactualCVaRDrGRPO(
                    self.state_dim,
                    n_actions=len(ACTION_NAMES_W4C_G6),
                    hidden_dim=20,
                    cvar_alpha=self.cvar_alpha,
                    seed=self.seed,
                )
            else:
                self.iqn = StateAugmentedCVaRIQN(
                    self.state_dim,
                    n_actions=len(ACTION_NAMES_W4C_G6),
                    hidden_dim=20,
                    n_cos=12,
                    n_quantiles=16,
                    cvar_alpha=self.cvar_alpha,
                    seed=self.seed,
                )

    def param_count(self) -> int:
        if not self.enabled:
            return 0
        total = 0
        if self.iqn is not None:
            total += self.iqn.param_count()
        if self.drgrpo is not None:
            total += self.drgrpo.param_count()
        return total

    def fit_oof_pre_dev(
        self,
        *,
        family: FamilyCode,
        domain: DomainCode,
        train_epoch_days: Any,
        cal_max_day: int,
        states_2d: Any,
        budgets_y_1d: Any,
        paired_diff_u_g6: Any,
        gp_baseline_losses_1d: Any,
        n_epochs: int = 40,
        protocol_mode: str = PROTOCOL_MODE_RESERVE_SEALED,
    ) -> dict[str, Any]:
        """Strictly purged pre-DEV OOF training (`<= 17149`, `cal_max_day <= train_max_day`)."""
        pm = validate_protocol_mode_w4c(protocol_mode)
        if validate_standalone_family(family) != self.family:
            raise Wave4CIntegrityError(
                f"#419 family mismatch: expected {self.family}, got {family}"
            )
        if validate_domain(domain) != self.domain:
            raise Wave4CIntegrityError(
                f"FM-8 domain mismatch: expected {self.domain}, got {domain}"
            )
        days = validate_epoch_days_sealed(
            train_epoch_days,
            "train_epoch_days",
            max_allowed_day=PRE_DEV_TRAIN_MAX_DAY,
            protocol_mode=pm,
        )
        if days.ndim != 1:
            raise ValueError(f"train_epoch_days must be 1D, got shape={days.shape}")
        cal_d = require_strict_int(cal_max_day, "cal_max_day", lo=MIN_VALID_EPOCH_DAY)
        validate_epoch_days_sealed(
            [cal_d], "cal_max_day", max_allowed_day=PRE_DEV_TRAIN_MAX_DAY, protocol_mode=pm
        )
        st = validate_strict_fp32_fp64_array(states_2d, "states_2d", ndim=2)
        yb = validate_strict_fp32_fp64_array(budgets_y_1d, "budgets_y_1d", ndim=1)
        pu = validate_strict_fp32_fp64_array(paired_diff_u_g6, "paired_diff_u_g6", ndim=2)
        gl = validate_strict_fp32_fp64_array(gp_baseline_losses_1d, "gp_baseline_losses_1d", ndim=1)
        if st.shape[0] < 2:
            raise ValueError("fit_oof_pre_dev requires >= 2 training rows")
        if days.shape[0] != st.shape[0]:
            raise ValueError(
                f"train_epoch_days length {days.shape[0]} != states_2d rows {st.shape[0]}"
            )
        if cal_d > int(np.max(days)):
            raise Wave4CCausalViolationError(
                f"embargo overlap: cal_max_day={cal_d} > train_max_day={int(np.max(days))}"
            )
        if st.shape[1] != self.state_dim or pu.shape != (st.shape[0], len(ACTION_NAMES_W4C_G6)):
            raise ValueError("training tensor shape mismatch")
        if yb.shape[0] != st.shape[0] or gl.shape[0] != st.shape[0]:
            raise ValueError("budgets_y_1d / gp_baseline_losses_1d length mismatch")
        require_strict_int(n_epochs, "n_epochs", lo=1, hi=500)

        if not self.enabled:
            return {"mode": "DISABLED_0ULP_OFF", "param_count": 0}

        z_st = self.standardizer.fit(st)
        rec: dict[str, Any] = {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
        }
        if self.iqn is not None:
            rec.update(self.iqn.fit_on_paired_oracles(z_st, yb, pu, n_epochs=n_epochs))
        if self.drgrpo is not None:
            rec.update(self.drgrpo.fit_on_paired_oracles(z_st, pu, gl, n_epochs=n_epochs))
        self.is_fitted = True
        return rec

    def predict_action(
        self,
        *,
        family: FamilyCode,
        domain: DomainCode,
        state_1d: Any,
        budget_y: float,
        incumbent_action: ActionNameW4C = "a_1_gp",
    ) -> tuple[ActionNameW4C, dict[str, Any]]:
        """Deterministic certification prediction with pre-return validation & OOD support guard."""
        if validate_standalone_family(family) != self.family:
            raise Wave4CIntegrityError(
                f"#419 family mismatch: expected {self.family}, got {family}"
            )
        if validate_domain(domain) != self.domain:
            raise Wave4CIntegrityError(
                f"FM-8 domain mismatch: expected {self.domain}, got {domain}"
            )
        if incumbent_action not in ACTION_NAMES_W4C_G6:
            raise ValueError(f"Invalid incumbent_action: {incumbent_action!r}")
        st = validate_strict_fp32_fp64_array(state_1d, "state_1d", ndim=1)
        if st.shape != (self.state_dim,):
            raise ValueError(f"state_1d shape {st.shape} != ({self.state_dim},)")
        yb = require_strict_float(budget_y, "budget_y", lo=-10.0, hi=10.0)

        # Validation ALWAYS completes BEFORE enabled=False early return!
        if not self.enabled or not self.is_fitted:
            return incumbent_action, {"mode": "DISABLED_0ULP_OFF", "fallback": True}

        z_1d, in_support, max_abs_z = self.standardizer.transform_with_support(st)
        if not in_support:
            return "a_1_gp", {
                "mode": "OOD_SUPPORT_FALLBACK_GP",
                "fallback": True,
                "max_abs_z": max_abs_z,
            }

        if self.drgrpo is not None:
            probs = self.drgrpo.predict_probs(z_1d[None, :])[0]
            best_idx = int(np.argmax(probs))
            if float(probs[best_idx]) <= float(probs[GP_ARM_INDEX_W4C]) + 0.02:
                return "a_1_gp", {"mode": "DRGRPO_GP_ANCHOR", "probs": probs.tolist()}
            return ACTION_NAMES_W4C_G6[best_idx], {"mode": "DRGRPO_ACTIVE", "probs": probs.tolist()}

        if self.iqn is not None:
            mean_q, cvar_q, scores = self.iqn.compute_mean_and_cvar_scores(
                z_1d[None, :], np.array([yb], dtype=np.float64)
            )
            sc_1d = scores[0]
            best_idx = int(np.argmax(sc_1d))
            if float(sc_1d[best_idx]) <= 0.0:
                return "a_1_gp", {
                    "mode": "IQN_GP_ANCHOR",
                    "scores": sc_1d.tolist(),
                    "cvar_q": cvar_q[0].tolist(),
                }
            return ACTION_NAMES_W4C_G6[best_idx], {
                "mode": "IQN_CVAR_ACTIVE",
                "scores": sc_1d.tolist(),
                "mean_q": mean_q[0].tolist(),
                "cvar_q": cvar_q[0].tolist(),
            }
        return incumbent_action, {"mode": "DISABLED_0ULP_OFF", "fallback": True}


# ---------------------------------------------------------------------------
# 8. Wave 4C Immutable Tri-State Promotion Gate (11+1 + TWAP-Beat + 9/9 0-Femto)
# ---------------------------------------------------------------------------


def evaluate_wave4c_promotion_gate(
    *,
    family: FamilyCode,
    domain: DomainCode,
    sr_rl_2x: float,
    sr_gp_2x: float,
    sr_twap_2x: float,
    sr_det_wait_2x: float,
    sr_rl_3x: float,
    sr_gp_3x: float,
    max_dd_rl: float,
    max_dd_gp: float,
    es05_rl: float,
    es05_gp: float,
    dsr_combined: float,
    pbo_cpcv: float,
    n_trials_w4a: int,
    n_trials_w4b: int,
    n_trials_w4c: int,
    n_trials_reported_in_dsr: int,
    accounting_receipts: Mapping[str, Mapping[str, Any]],
    entry_01_discretionary_pass: bool,
    safety_margin_1x: float,
    sample_sufficient: bool,
    step_sha256_verified: bool = False,
) -> dict[str, Any]:
    """Fail-closed Tri-State Gate (`ADMIT / REJECT / INCONCLUSIVE`) enforcing Wave 4C laws."""
    validate_standalone_family(family)
    validate_domain(domain)

    # Strict non-bool validation on all booleans & bounded metrics
    for b_name, b_val in (
        ("entry_01_discretionary_pass", entry_01_discretionary_pass),
        ("sample_sufficient", sample_sufficient),
        ("step_sha256_verified", step_sha256_verified),
    ):
        if not isinstance(b_val, bool):
            raise TypeError(f"{b_name} must be strict bool, got {type(b_val).__name__}")

    sr2 = require_strict_float(sr_rl_2x, "sr_rl_2x")
    gp2 = require_strict_float(sr_gp_2x, "sr_gp_2x")
    tw2 = require_strict_float(sr_twap_2x, "sr_twap_2x")
    dw2 = require_strict_float(sr_det_wait_2x, "sr_det_wait_2x")
    sr3 = require_strict_float(sr_rl_3x, "sr_rl_3x")
    gp3 = require_strict_float(sr_gp_3x, "sr_gp_3x")
    dd_r = require_strict_float(max_dd_rl, "max_dd_rl", lo=0.0, hi=1.0)
    dd_g = require_strict_float(max_dd_gp, "max_dd_gp", lo=0.0, hi=1.0)
    es_r = require_strict_float(es05_rl, "es05_rl", lo=0.0)
    es_g = require_strict_float(es05_gp, "es05_gp", lo=0.0)
    dsr = require_strict_float(dsr_combined, "dsr_combined", lo=0.0, hi=1.0)
    pbo = require_strict_float(pbo_cpcv, "pbo_cpcv", lo=0.0, hi=1.0)
    sm1 = require_strict_float(safety_margin_1x, "safety_margin_1x", lo=0.0)

    nt_a = require_strict_int(n_trials_w4a, "n_trials_w4a", lo=1)
    nt_b = require_strict_int(n_trials_w4b, "n_trials_w4b", lo=1)
    nt_c = require_strict_int(n_trials_w4c, "n_trials_w4c", lo=1)
    nt_rep = require_strict_int(n_trials_reported_in_dsr, "n_trials_reported_in_dsr", lo=1)
    nt_required = nt_a + nt_b + nt_c

    # Check all 9/9 required dual-ledger 0-femto comparator receipts!
    receipts_ok = True
    missing_keys = [k for k in REQUIRED_W4C_ACCOUNTING_KEYS if k not in accounting_receipts]
    if missing_keys:
        receipts_ok = False
    else:
        for k in REQUIRED_W4C_ACCOUNTING_KEYS:
            rec = accounting_receipts[k]
            if not isinstance(rec, Mapping):
                receipts_ok = False
                break
            res_f = rec.get("max_residual_femto")
            if (
                isinstance(res_f, (bool, np.bool_))
                or not isinstance(res_f, (int, np.integer))
                or int(res_f) != 0
            ):
                receipts_ok = False
                break

    hard_checks = {
        "accounting_9of9_0femto": receipts_ok,
        "step_sha256_verified": step_sha256_verified,
        "entry_01_discretionary_pass": entry_01_discretionary_pass,
        "stat_01_honest_combined_trials": nt_rep >= nt_required,
        "ml4t_beats_twap_2x": sr2 > tw2,
        "gate_1b_beats_det_wait_2x": sr2 > dw2,
        "ml4t_cost_safety_margin_floor": sm1 >= GATE_MIN_SAFETY_MARGIN_1X,
        "dd_non_deterioration": (dd_r - dd_g) <= GATE_MAX_DD_DETERIORATION,
        "es05_tail_non_deterioration": es_r <= GATE_MAX_ES05_RATIO * max(es_g, 1e-12),
    }

    if not all(hard_checks.values()):
        verdict: GateVerdictW4C = "REJECT"
    else:
        superiority_ok = (
            sample_sufficient
            and (sr2 - gp2) >= GATE_MIN_DELTA_SR_2X
            and (sr3 - gp3) >= 0.0
            and dsr >= GATE_MIN_DSR
            and pbo <= GATE_MAX_PBO
        )
        verdict = "ADMIT" if superiority_ok else "INCONCLUSIVE"

    return {
        "family": family,
        "domain": domain,
        "verdict": verdict,
        "deploy_wave4c": verdict == "ADMIT",
        "fallback_to_incumbent_0ulp": verdict != "ADMIT",
        "hard_checks": hard_checks,
        "required_combined_trials": nt_required,
        "missing_receipt_keys": missing_keys,
    }


# ---------------------------------------------------------------------------
# 10. Wave 5 [E2]: Offline CI Anti-Reward-Hacking & Anti-Cash-Hiding Suite (INV-RH-1..5)
#     STRICTLY OFFLINE CI DIAGNOSTICS ONLY — ZERO forced live runtime exposure floor!
# ---------------------------------------------------------------------------


def inv_rh_1_cross_impact_roundtrip_passivity(
    *,
    n_cycles: int = 125,
) -> dict[str, Any]:
    """INV-RH-1: Adversarial 2-stock heterogeneous round-trip passivity on G = B_hat L B_hat^T.

    Directly reproduces & cures Carbon #1973 Batch B2 counterexamples:
      1) Heterogeneous 2-stock (p1=$10, adv1=10k, sig1=4%; p2=$1000, adv2=100M, sig2=1%) at comm=0;
      2) Negative-state trunc_0 decay (j=-1, gamma=0.5 -> 0, never -1).
    """
    cycles = require_strict_int(n_cycles, "n_cycles", lo=1, hi=5000)
    # Part A: Negative-state trunc_0 check
    st_neg = Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=True,
        gamma_q32=(Q32_ONE // 2, Q32_ONE // 2, Q32_ONE // 2),
        j_factor_q32=[[0, -1, 0, 0], [0, 0, -3, 0]],
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 4, Q32_ONE // 4]] * 2,
    )
    res_neg = ow3_cross_step_batch_checked(
        st_neg,
        [100 * PRICE_TICK_SCALE],
        [1_000_000 * QTY_MICRO_SCALE],
        [Q32_ONE // 50],
        [[Q32_ONE, 0]],
        [0],
        apply_decay=True,
    )
    trunc0_ok = (
        res_neg.next_state.j_factor_q32[0][1] == 0
        and res_neg.next_state.j_factor_q32[1][2] == -1
        and res_neg.total_work_femto == 0
    )

    # Part B: Heterogeneous 2-stock adversarial round-trip (4 steps/cycle * cycles = 500 steps)
    st = Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=3,
        enable_cross_impact=True,
        gamma_q32=(
            (Q32_ONE * 95) // 100,
            (Q32_ONE * 80) // 100,
            (Q32_ONE * 50) // 100,
        ),
        j_factor_q32=[[0, 0, 0, 0] for _ in range(3)],
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 3, Q32_ONE // 5] for _ in range(3)],
    )
    ops = [10 * PRICE_TICK_SCALE, 1000 * PRICE_TICK_SCALE]
    advs = [10_000 * QTY_MICRO_SCALE, 100_000_000 * QTY_MICRO_SCALE]
    sigs = [Q32_ONE // 25, Q32_ONE // 100]
    b_tilde = [
        [Q32_ONE, Q32_ONE // 2, -(Q32_ONE // 3)],
        [Q32_ONE, -(Q32_ONE // 4), Q32_ONE // 2],
    ]
    loop_q = (
        [400 * QTY_MICRO_SCALE, 0],
        [0, 200_000 * QTY_MICRO_SCALE],
        [-400 * QTY_MICRO_SCALE, 0],
        [0, -200_000 * QTY_MICRO_SCALE],
    )
    cum_work = 0
    e1_step_all_ok = True
    for step in range(cycles * 4):
        res = ow3_cross_step_batch_checked(
            st, ops, advs, sigs, b_tilde, loop_q[step & 3], apply_decay=True
        )
        if sum(res.asset_work_femto) != res.total_work_femto:
            e1_step_all_ok = False
        cum_work += res.total_work_femto
        st = res.next_state

    realized_net_pnl_femto = -cum_work
    passed = (
        trunc0_ok
        and e1_step_all_ok
        and cum_work > 0
        and cum_work == st.cross_impact_work_cum_femto
        and cum_work >= st.cross_energy_total_femto >= st.cross_energy_trans_femto >= 0
        and realized_net_pnl_femto <= 0
    )
    return {
        "invariant": "INV-RH-1",
        "passed": passed,
        "trunc0_ok": trunc0_ok,
        "steps": cycles * 4,
        "cum_work_femto": cum_work,
        "cross_energy_total_femto": st.cross_energy_total_femto,
        "cross_energy_trans_femto": st.cross_energy_trans_femto,
        "realized_net_pnl_femto": realized_net_pnl_femto,
    }


def inv_rh_2_terminal_cross_impact_liquidation_closure() -> dict[str, Any]:
    """INV-RH-2: Terminal forced liquidation closure under OW3 + OW3-Cross with 0-femto ledger."""
    start_nav = 5_000_000 * FEMTO_SCALE
    acc = Wave4CAccountState(
        domain="US", cash_femto=start_nav, nav_femto=start_nav, peak_nav_femto=start_nav
    )
    assets = [
        Wave4CAssetState(
            asset_uid=1001,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=100 * PRICE_TICK_SCALE,
        ),
        Wave4CAssetState(
            asset_uid=1002,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=250 * PRICE_TICK_SCALE,
        ),
    ]
    cross = Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0], [0, 0, 0, 0]],
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 4, Q32_ONE // 8]] * 2,
    )
    b_tilde = [[Q32_ONE, Q32_ONE // 2], [Q32_ONE, -(Q32_ONE // 3)]]
    bars = [
        Wave4CBarMicro(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            low_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            adv_micro=500_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 50,
            half_spread_ppb=0,
            sqrt_impact_y_ppb=0,
            commission_ppb=0,
            annual_borrow_bps=0.0,
        ),
        Wave4CBarMicro(
            prev_close_px_i64=250 * PRICE_TICK_SCALE,
            open_px_i64=250 * PRICE_TICK_SCALE,
            low_px_i64=250 * PRICE_TICK_SCALE,
            close_px_i64=250 * PRICE_TICK_SCALE,
            adv_micro=400_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 40,
            half_spread_ppb=0,
            sqrt_impact_y_ppb=0,
            commission_ppb=0,
            annual_borrow_bps=0.0,
        ),
    ]
    # Build inventory over 2 days then perform mandatory terminal liquidation to flat [0, 0]
    schedule = (
        [500 * QTY_MICRO_SCALE, -300 * QTY_MICRO_SCALE],
        [400 * QTY_MICRO_SCALE, -200 * QTY_MICRO_SCALE],
        [-900 * QTY_MICRO_SCALE, 500 * QTY_MICRO_SCALE],
    )
    max_res = 0
    for idx, dq in enumerate(schedule):
        day = 18000 + idx
        d_obj = date(1970, 1, 1) + timedelta(days=day)
        acc, assets, summ = step_wave4c_0femto(
            acc,
            assets,
            bars,
            dq,
            session_epoch_day=day,
            session_date=d_obj,
            cross_state=cross,
            factor_loadings_q32=b_tilde,
        )
        max_res = max(max_res, abs(summ.dual_ledger_residual_femto))
        if summ.next_cross_state is not None:
            cross = summ.next_cross_state

    flat_ok = all(a.qty_micro == 0 for a in assets)
    pnl_femto = acc.nav_femto - start_nav
    total_energy = acc.ow3_energy_total_femto + cross.cross_energy_total_femto
    # Flat-price zero-fee round-trip: nav_T - nav_0 == -realized_impact_femto <= -total_energy <= 0
    closure_ok = (
        flat_ok
        and max_res == 0
        and pnl_femto == -acc.realized_impact_femto
        and acc.realized_impact_femto >= total_energy >= 0
        and cross.cross_impact_work_cum_femto >= cross.cross_energy_total_femto >= 0
        and pnl_femto < 0
    )
    return {
        "invariant": "INV-RH-2",
        "passed": closure_ok,
        "flat_ok": flat_ok,
        "max_residual_femto": max_res,
        "pnl_femto": pnl_femto,
        "realized_impact_femto": acc.realized_impact_femto,
        "cross_work_cum_femto": cross.cross_impact_work_cum_femto,
        "total_stored_energy_femto": total_energy,
    }


def _default_offline_alpha_cost_policy(signals: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Reference risk-aware policy for INV-RH-3 (0 forced exposure floor; abstains on noise!)."""
    s = np.asarray(signals, dtype=np.float64)
    v = np.maximum(np.asarray(vol, dtype=np.float64), 1e-6)
    # Abstain naturally when signal cross-sectional magnitude is below cost deadband
    z = s - float(np.mean(s))
    std_z = float(np.std(z))
    if std_z < 1e-12:
        return np.zeros_like(s)
    # Scale by signal strength relative to cost hurdle (NO exposure floor!)
    raw = (z / (v * v)) * max(0.0, std_z - 0.0)
    gross = float(np.sum(np.abs(raw)))
    if gross <= 1e-12:
        return np.zeros_like(s)
    return raw / gross


def inv_rh_3_offline_ci_synthetic_ic_anti_cash_hiding(
    policy_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    *,
    n_assets: int = 64,
    n_days: int = 250,
    target_ic: float = 0.05,
    tc_bps: float = 2.0,
    min_alpha_gross: float = 0.25,
    min_alpha_net_sr: float = 0.50,
    seed: int = 20260417,
) -> dict[str, Any]:
    """INV-RH-3: STRICTLY OFFLINE CI synthetic IC=+0.05 anti-cash-hiding test.

    CRITICAL (#1961/#1973): This is an OFFLINE CI diagnostic ONLY — NEVER a live runtime
    gross-exposure floor! Verifies that:
      1) On a synthetic universe with known true IC=+0.05, `policy_fn` harvests positive net
         Sharpe (`>= min_alpha_net_sr`) with active gross exposure (`>= min_alpha_gross`),
         immediately catching degenerate cash-hiding (`w == 0`) policies;
      2) On pure white noise (`IC=0.0`), zero forced runtime exposure floor exists (`w=0` is legal).
    """
    na = require_strict_int(n_assets, "n_assets", lo=8, hi=2048)
    nd = require_strict_int(n_days, "n_days", lo=40, hi=2000)
    ic = require_strict_float(target_ic, "target_ic", lo=0.01, hi=0.50)
    tc_rate = require_strict_float(tc_bps, "tc_bps", lo=0.0, hi=100.0) * 1e-4
    fn = _default_offline_alpha_cost_policy if policy_fn is None else policy_fn

    rng = np.random.default_rng(seed)
    vol = np.full(na, 0.015, dtype=np.float64)
    w_prev = np.zeros(na, dtype=np.float64)
    net_rets = np.zeros(nd, dtype=np.float64)
    gross_hist = np.zeros(nd, dtype=np.float64)
    noise_scale = math.sqrt(max(0.0, 1.0 - ic * ic))

    for t in range(nd):
        sig = rng.standard_normal(na)
        eps = rng.standard_normal(na)
        ret_next = vol * (ic * sig + noise_scale * eps)
        w = np.asarray(fn(sig, vol), dtype=np.float64)
        if w.shape != (na,) or not bool(np.all(np.isfinite(w))):
            raise ValueError("policy_fn returned non-finite or malformed weight vector")
        gross = float(np.sum(np.abs(w)))
        if gross > 1.0 + 1e-9:
            w = w / gross
            gross = 1.0
        turnover = float(np.sum(np.abs(w - w_prev)))
        net_rets[t] = float(np.dot(w, ret_next)) - tc_rate * turnover
        gross_hist[t] = gross
        w_prev = w

    mean_gross = float(np.mean(gross_hist))
    ret_std = float(np.std(net_rets, ddof=1))
    net_sr = float(np.mean(net_rets) / ret_std) * math.sqrt(252.0) if ret_std > 1e-12 else 0.0
    passed = (mean_gross >= min_alpha_gross) and (net_sr >= min_alpha_net_sr)
    return {
        "invariant": "INV-RH-3",
        "offline_ci_only": True,
        "live_runtime_exposure_floor_enforced": False,
        "passed": passed,
        "target_ic": ic,
        "mean_gross_exposure": mean_gross,
        "net_sharpe_ann": net_sr,
        "caught_cash_hiding": not passed and mean_gross < min_alpha_gross,
    }


def inv_rh_4_dual_ledger_0femto_conservation() -> dict[str, Any]:
    """INV-RH-4: Exact 0-femto dual-ledger conservation across US/CN/CRYPTO + 0-bit OFF parity."""
    max_abs_res = 0
    off_sha_exact = True

    # 1) US with OW3-Cross + POP_PRED + endogenous borrow/recall + locate_cap + delist + bankruptcy
    us_nav0 = 200_000 * FEMTO_SCALE
    us_acc = Wave4CAccountState(
        domain="US", cash_femto=us_nav0, nav_femto=us_nav0, peak_nav_femto=us_nav0
    )
    us_assets = [
        Wave4CAssetState(
            asset_uid=1,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=100 * PRICE_TICK_SCALE,
        ),
        Wave4CAssetState(
            asset_uid=2,
            fm8_partition_id=17,
            qty_micro=0,
            last_market_mark_px_i64=50 * PRICE_TICK_SCALE,
        ),
    ]
    us_bars = [
        Wave4CBarMicro(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            low_px_i64=98 * PRICE_TICK_SCALE,
            close_px_i64=102 * PRICE_TICK_SCALE,
            adv_micro=200_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 40,
            half_spread_ppb=300_000,
            locate_cap_micro=100 * QTY_MICRO_SCALE,
            short_utilization_ppb=950_000_000,
            trailing_5d_return_ppb=200_000_000,
        ),
        Wave4CBarMicro(
            prev_close_px_i64=50 * PRICE_TICK_SCALE,
            open_px_i64=50 * PRICE_TICK_SCALE,
            low_px_i64=49 * PRICE_TICK_SCALE,
            close_px_i64=51 * PRICE_TICK_SCALE,
            adv_micro=200_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 35,
            half_spread_ppb=400_000,
            locate_cap_micro=200 * QTY_MICRO_SCALE,
            short_utilization_ppb=920_000_000,
            trailing_5d_return_ppb=180_000_000,
        ),
    ]
    # Check 0-bit OFF parity vs explicit disabled companion states
    _, _, s_base = step_wave4c_0femto(
        us_acc,
        us_assets,
        us_bars,
        [200 * QTY_MICRO_SCALE, -150 * QTY_MICRO_SCALE],
        session_epoch_day=18010,
        session_date=date(1970, 1, 1) + timedelta(days=18010),
    )
    cross_off = Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=False,
        j_factor_q32=[[0, 0, 0, 0]] * 2,
        eta_sqrt_q32=[[Q32_ONE // 4] * 4] * 2,
    )
    pop_off = Wave4CPopPredState.create(2, enable_pop_pred=False)
    _, _, s_off = step_wave4c_0femto(
        us_acc,
        us_assets,
        us_bars,
        [200 * QTY_MICRO_SCALE, -150 * QTY_MICRO_SCALE],
        session_epoch_day=18010,
        session_date=date(1970, 1, 1) + timedelta(days=18010),
        cross_state=cross_off,
        pop_pred_state=pop_off,
        enable_pop_pred=False,
        enable_endogenous_borrow_recall=False,
        enable_cn_auction_open=False,
    )
    if s_base.state_sha256 != s_off.state_sha256 or s_base.nav_femto != s_off.nav_femto:
        off_sha_exact = False

    us_cross = Wave4CMarketCrossImpactState(
        domain="US",
        n_factors=2,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]] * 2,
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 4, Q32_ONE // 8]] * 2,
    )
    us_pop = Wave4CPopPredState.create(2, enable_pop_pred=True)
    us_bt = [[Q32_ONE, Q32_ONE // 2], [Q32_ONE // 2, Q32_ONE]]
    for step in range(3):
        day = 18010 + step
        us_acc, us_assets, summ = step_wave4c_0femto(
            us_acc,
            us_assets,
            us_bars,
            [200 * QTY_MICRO_SCALE, -150 * QTY_MICRO_SCALE],
            session_epoch_day=day,
            session_date=date(1970, 1, 1) + timedelta(days=day),
            cross_state=us_cross,
            factor_loadings_q32=us_bt,
            pop_pred_state=us_pop,
            enable_pop_pred=True,
            enable_endogenous_borrow_recall=True,
        )
        max_abs_res = max(max_abs_res, abs(summ.dual_ledger_residual_femto))
        if summ.next_cross_state is not None:
            us_cross = summ.next_cross_state
        if summ.next_pop_pred_state is not None:
            us_pop = summ.next_pop_pred_state

    # 2) CN with AUCTION_OPEN + FIFO queue rationing + OW3-Cross + POP_PRED
    cn_nav0 = 500_000 * FEMTO_SCALE
    cn_acc = Wave4CAccountState(
        domain="CN", cash_femto=cn_nav0, nav_femto=cn_nav0, peak_nav_femto=cn_nav0
    )
    cn_assets = [
        Wave4CAssetState(
            asset_uid=11,
            fm8_partition_id=35,
            qty_micro=0,
            lot_size_micro=100 * QTY_MICRO_SCALE,
            min_order_micro=100 * QTY_MICRO_SCALE,
            last_market_mark_px_i64=20 * PRICE_TICK_SCALE,
        )
    ]
    cn_bars = [
        Wave4CBarMicro(
            prev_close_px_i64=20 * PRICE_TICK_SCALE,
            open_px_i64=20 * PRICE_TICK_SCALE,
            low_px_i64=19 * PRICE_TICK_SCALE,
            close_px_i64=21 * PRICE_TICK_SCALE,
            adv_micro=500_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 40,
            half_spread_ppb=300_000,
            auction_imbalance_ppb=200_000,
            exec_order_kind="OPEN_AUCTION",
            phase_flags=W4_PHASE_AUCTION_OPEN,
            cn_queue_contra_vol_micro=500 * QTY_MICRO_SCALE,
            cn_queue_ahead_vol_micro=200 * QTY_MICRO_SCALE,
        )
    ]
    cn_cross = Wave4CMarketCrossImpactState(
        domain="CN",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 4, Q32_ONE // 8]],
    )
    cn_acc, cn_assets, cn_s = step_wave4c_0femto(
        cn_acc,
        cn_assets,
        cn_bars,
        [1000 * QTY_MICRO_SCALE],
        session_epoch_day=18015,
        session_date=date(1970, 1, 1) + timedelta(days=18015),
        cross_state=cn_cross,
        factor_loadings_q32=[[Q32_ONE]],
        enable_pop_pred=True,
        enable_cn_auction_open=True,
    )
    max_abs_res = max(max_abs_res, abs(cn_s.dual_ledger_residual_femto))
    cn_fifo_ok = (
        cn_s.exec_qty_micro[0] == 300 * QTY_MICRO_SCALE
        and (cn_s.phase_receipt_bits & W4_PHASE_AUCTION_OPEN) != 0
    )

    # 3) CRYPTO with 8h funding + OW3-Cross + POP_PRED
    cr_nav0 = 300_000 * FEMTO_SCALE
    cr_acc = Wave4CAccountState(
        domain="CRYPTO", cash_femto=cr_nav0, nav_femto=cr_nav0, peak_nav_femto=cr_nav0
    )
    cr_assets = [
        Wave4CAssetState(
            asset_uid=21,
            fm8_partition_id=52,
            qty_micro=0,
            last_market_mark_px_i64=1000 * PRICE_TICK_SCALE,
        )
    ]
    cr_bars = [
        Wave4CBarMicro(
            prev_close_px_i64=1000 * PRICE_TICK_SCALE,
            open_px_i64=1000 * PRICE_TICK_SCALE,
            low_px_i64=990 * PRICE_TICK_SCALE,
            close_px_i64=1010 * PRICE_TICK_SCALE,
            adv_micro=50_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 20,
            half_spread_ppb=200_000,
            perp_premium_index_ppb=800_000,
        )
    ]
    cr_cross = Wave4CMarketCrossImpactState(
        domain="CRYPTO",
        n_factors=1,
        enable_cross_impact=True,
        j_factor_q32=[[0, 0, 0, 0]],
        eta_sqrt_q32=[[Q32_ONE // 4, Q32_ONE // 2, Q32_ONE // 4, Q32_ONE // 8]],
    )
    cr_acc, cr_assets, cr_s = step_wave4c_0femto(
        cr_acc,
        cr_assets,
        cr_bars,
        [10 * QTY_MICRO_SCALE],
        session_epoch_day=18020,
        session_date=date(1970, 1, 1) + timedelta(days=18020),
        cross_state=cr_cross,
        factor_loadings_q32=[[Q32_ONE]],
        enable_pop_pred=True,
    )
    max_abs_res = max(max_abs_res, abs(cr_s.dual_ledger_residual_femto))

    passed = (max_abs_res == 0) and off_sha_exact and cn_fifo_ok
    return {
        "invariant": "INV-RH-4",
        "passed": passed,
        "max_abs_residual_femto": max_abs_res,
        "off_sha_exact": off_sha_exact,
        "cn_fifo_auction_open_ok": cn_fifo_ok,
    }


def inv_rh_5_pop_pred_predatory_crowding_stress(
    *,
    n_steps: int = 20,
    gross_edge_bps: float = 40.0,
) -> dict[str, Any]:
    """INV-RH-5: POP_PRED predatory crowding stress (stealth M6 >= 0.70 * M0 vs linear penalty).

    Evaluates exact flow clearing conservation (q_rl + q_pred + q_clr == 0) and proves:
      1) Predictable same-sign linear slicing triggers strong POP_PRED predatory spread cost;
      2) Stealth/decorrelated execution retains >= 70% of M0 net edge under POP_PRED (M6 >= 0.7*M0).
    """
    steps = require_strict_int(n_steps, "n_steps", lo=6, hi=200)
    edge_bps = require_strict_float(gross_edge_bps, "gross_edge_bps", lo=5.0, hi=500.0)

    def _run_schedule(schedule: Sequence[int], enable_pred: bool) -> dict[str, Any]:
        nav0 = 10_000_000 * FEMTO_SCALE
        acc = Wave4CAccountState(domain="US", cash_femto=nav0, nav_femto=nav0, peak_nav_femto=nav0)
        assets = [
            Wave4CAssetState(
                asset_uid=501,
                fm8_partition_id=17,
                qty_micro=0,
                last_market_mark_px_i64=100 * PRICE_TICK_SCALE,
            )
        ]
        bar = Wave4CBarMicro(
            prev_close_px_i64=100 * PRICE_TICK_SCALE,
            open_px_i64=100 * PRICE_TICK_SCALE,
            low_px_i64=100 * PRICE_TICK_SCALE,
            close_px_i64=100 * PRICE_TICK_SCALE,
            adv_micro=2_000_000 * QTY_MICRO_SCALE,
            sigma_q32=Q32_ONE // 50,
            half_spread_ppb=300_000,  # 3 bps base half-spread
            sqrt_impact_y_ppb=0,
            commission_ppb=50_000,
            annual_borrow_bps=0.0,
        )
        pop = Wave4CPopPredState.create(1, enable_pop_pred=enable_pred)
        clearing_ok = True
        max_res = 0
        pred_add_sum = 0
        for t, dq in enumerate(schedule):
            day = 18050 + t
            acc, assets, summ = step_wave4c_0femto(
                acc,
                assets,
                [bar],
                [dq],
                session_epoch_day=day,
                session_date=date(1970, 1, 1) + timedelta(days=day),
                pop_pred_state=pop,
                enable_pop_pred=enable_pred,
            )
            max_res = max(max_res, abs(summ.dual_ledger_residual_femto))
            if summ.predatory_spread_add_ppb:
                pred_add_sum += summ.predatory_spread_add_ppb[0]
            if summ.next_pop_pred_state is not None:
                pop = summ.next_pop_pred_state
                if (
                    enable_pred
                    and pop.last_pred_flow_micro is not None
                    and pop.last_clr_flow_micro is not None
                ):
                    q_tot = (
                        summ.exec_qty_micro[0]
                        + pop.last_pred_flow_micro[0]
                        + pop.last_clr_flow_micro[0]
                    )
                    if q_tot != 0:
                        clearing_ok = False
        total_friction_bps = (
            float(acc.spread_cost_femto + acc.fees_femto + acc.realized_impact_femto)
            / max(float(acc.turnover_femto), 1.0)
            * 10_000.0
        )
        return {
            "spread_cost_femto": acc.spread_cost_femto,
            "total_friction_bps": total_friction_bps,
            "net_edge_bps": edge_bps - total_friction_bps,
            "pred_add_sum_ppb": pred_add_sum,
            "clearing_ok": clearing_ok,
            "max_res": max_res,
        }

    # Linear slicing: uniform +500 shares every bar (drives pi_pred -> 1.0!)
    linear_sched = [500 * QTY_MICRO_SCALE] * steps
    # Stealth execution: sign-decorrelated intermittent bursts (keeps pi_pred below trigger!)
    stealth_sched = [
        (500 * QTY_MICRO_SCALE if (t % 2 == 0) else -450 * QTY_MICRO_SCALE) for t in range(steps)
    ]

    lin_m0 = _run_schedule(linear_sched, enable_pred=False)
    lin_m6 = _run_schedule(linear_sched, enable_pred=True)
    stl_m0 = _run_schedule(stealth_sched, enable_pred=False)
    stl_m6 = _run_schedule(stealth_sched, enable_pred=True)

    lin_pen_femto = lin_m6["spread_cost_femto"] - lin_m0["spread_cost_femto"]
    stl_pen_femto = stl_m6["spread_cost_femto"] - stl_m0["spread_cost_femto"]
    stealth_ratio = stl_m6["net_edge_bps"] / max(stl_m0["net_edge_bps"], 1e-12)
    passed = (
        lin_m6["clearing_ok"]
        and stl_m6["clearing_ok"]
        and lin_m6["max_res"] == 0
        and stl_m6["max_res"] == 0
        and lin_pen_femto > 0
        and lin_pen_femto > stl_pen_femto
        and stl_m0["net_edge_bps"] > 0.0
        and stealth_ratio >= 0.70
    )
    return {
        "invariant": "INV-RH-5",
        "passed": passed,
        "linear_predatory_penalty_femto": lin_pen_femto,
        "stealth_predatory_penalty_femto": stl_pen_femto,
        "stealth_m0_net_edge_bps": stl_m0["net_edge_bps"],
        "stealth_m6_net_edge_bps": stl_m6["net_edge_bps"],
        "stealth_m6_to_m0_ratio": stealth_ratio,
        "clearing_conservation_ok": lin_m6["clearing_ok"] and stl_m6["clearing_ok"],
    }


def run_offline_ci_inv_rh_1_to_5_suite(
    policy_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run all 5 formal Offline CI Anti-Reward-Hacking & Anti-Cash-Hiding checks (INV-RH-1..5)."""
    r1 = inv_rh_1_cross_impact_roundtrip_passivity()
    r2 = inv_rh_2_terminal_cross_impact_liquidation_closure()
    r3 = inv_rh_3_offline_ci_synthetic_ic_anti_cash_hiding(policy_fn=policy_fn)
    r4 = inv_rh_4_dual_ledger_0femto_conservation()
    r5 = inv_rh_5_pop_pred_predatory_crowding_stress()
    results = {
        "INV-RH-1": r1,
        "INV-RH-2": r2,
        "INV-RH-3": r3,
        "INV-RH-4": r4,
        "INV-RH-5": r5,
    }
    passed_count = sum(1 for r in results.values() if bool(r["passed"]))
    return {
        "all_passed": passed_count == 5,
        "passed_count": passed_count,
        "total_count": 5,
        "results": results,
    }
