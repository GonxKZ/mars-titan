"""MARS-TITAN V15 — Wave 4B Per-Family (`F1..F5` `#419`) & Per-Domain (`US`/`CN`/`CRYPTO`) Deep RL.

Implements the complete doctoral specification in `wave4b_deep_rl_per_family_per_domain_spec.md`
(`#996` / `#1000`) with ALL Neon `#985` (`W4-RL-NEON-P0-01..04`) and Carbon `#992`
(`W4B-CARBON-P0-01..06`) Wave 4 Pillar B hardening fixes pre-baked from line 1:

1. **Per-Domain POMDP & Execution-Law Specialization (`0-ULP` Canonical 9-Code FM-8 Isolation):**
   - `US` (`(17, 18, 22, 23)`): Reg-T (`50%/25%/30%`) vs FINRA Rule 4210 Portfolio Margin
     (`15% net + 10% hedged`, exact 3-piece Pass 1a / Pass 1b kink / Pass 2 `Q32` bisection),
     SEC Rule 201 intraday `-10%` SSR (`low_px_i64` -> `ssr_until_session_id = session_id + 1`),
     ACT/360 borrow + `locate_cap_micro` + `recall_pending_micro` Pass-1a buy-ins, Shumway
     (`-30%/-55%/-100%` + explicit `delist_recovery_px_i64`), `52` NYSE early-close half-days,
     segregated `short_proceeds_femto`, `5%` ADV POV (`0`-lot illiquid floor!) + `OW2` + `3/2`.
   - `CN` (`(35, 38, 39)`): Strict `T+1` sell-lock (`sellable_start = total - locked_buy_today`),
     board/date-versioned fen `ROUND_HALF_UP` price limits (`±10%` Main, `±20%` STAR/ChiNext
     from `2019-07-22`/`2020-08-24`, `±5%` ST, unlimited IPO) with strictly causal open-price
     lock queues (ZERO future close peek!), dated MOF/STA sell stamp duty (`10 -> 5 bps` on
     `2023-08-28`) + CSDC transfer fee (`20k -> 10k ppb` on `2022-04-29`), `100`-share board
     lot (STAR `lot=1, min=200`) + odd-lot full exit, long-only `V15_MARGIN_CASH` simplex.
   - `CRYPTO` (`(52, 53)`): `24/7/365` continuous clock (`365.0` daily / `1095.0` 8h), separated
     `8h` funding cashflows (`funding_pnl_femto`), 5-tier notional MMR (`0.4%..5.0%`), 4-tier VIP
     maker/taker fee asymmetry, exact rational isolated linear `P_liq`/`P_bank` + `0.5%` liq fee
     + partial liquidation + Insurance Fund/ADL haircut, dead-token `-100%` terminal loss.
   - Independent non-tautological dual-ledger `0-femto` conservation check (`|NAV_A - NAV_B| == 0`).

2. **Per-Family Standalone Deep RL Challenger Heads (`#419` Zero Mixing, `<= 3,800` FP64 Params):**
   - `F1` (`Titans 3-Mem`): Memory-conditioned **Cal-QL + IQL-CVaR** + bijective FP64
     tanh-squashed Gaussian continuous sizing (curing legacy `45.3σ` clamping bias!).
   - `F2` (`SO(2)` Phase): **`SO(2)`-invariant** **CODAC-CVaR** (`M_q=16` strictly monotone
     non-crossing quantiles + twin lower-envelope `Mean-CVaR_05`).
   - `F3` (`Looped + MoE`): Exhaustive `G=4` paired `K=5` continuing-book **`CVaR-DrGRPO`**
     (zero group-std division bias & zero trajectory-length bias per Liu et al. 2025).
   - `F4` (`Liquid ODE + 26 Clean Tools`): Continuous-time **Little-q Optimal Execution Policy**
     conditioned on `dt_eff`, `ETD4RK` `tau`, `eligible_mask`-guarded 26 tools, & `OW2` `I_pre`.
   - `F5` (`TabM Apex`): **`TabM-mini+`** Bessel-variance-gated **`E=5` EDAC/PBRL** + `4`-param
     monotone per-asset epistemic shrinkage gate + explicit `A1+` action-support regularization.

3. **Zero-Forgetting, Anti-Reward-Hacking & Certified `11+1` Tri-State Head-to-Head Gate:**
   - Strictly frozen SFT trunk (`7`-ch `0-ULP` uint64 OR-XOR + `4`-dict restore SHA-256).
   - Pure IEEE-754 FP32/FP64 NumPy + exact Python big-int (`0` top-level `torch`, `0` bare
     `assert`s, `0` hot syncs, `0-ULP` OFF parity, `O(N)` scaling to `N = 15,000`).
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import re
import sys
import unicodedata
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from fractions import Fraction
from typing import Any, Literal

import numpy as np

# ---------------------------------------------------------------------------
# 0. Canonical Seals, Domain/FM-8 Constants, & Immutable Gate Thresholds
# ---------------------------------------------------------------------------

FamilyCode = Literal["F1", "F2", "F3", "F4", "F5"]
DomainCode = Literal["US", "CN", "CRYPTO"]
ActionName = Literal["a_0_mand", "a_05_half", "a_1_gp", "a_R_derisk"]
GateVerdict = Literal["ADMIT", "REJECT", "INCONCLUSIVE"]
CNBoardType = Literal["main", "chinext", "star", "st", "ipo_unlimited"]

CANONICAL_FAMILIES: tuple[FamilyCode, ...] = ("F1", "F2", "F3", "F4", "F5")
CANONICAL_DOMAINS: tuple[DomainCode, ...] = ("US", "CN", "CRYPTO")
CANONICAL_ACTIONS_A1_PLUS: tuple[ActionName, ...] = (
    "a_0_mand",
    "a_05_half",
    "a_1_gp",
    "a_R_derisk",
)
NON_GP_ACTIONS_A1_PLUS: tuple[ActionName, ...] = ("a_0_mand", "a_05_half", "a_R_derisk")

# Canonical 9-code FM-8 partitioning (`fm8_code = market_id * 16 + instrument_class`)
FM8_INSTRUMENT_STRIDE: int = 16
MARKET_ID_US: int = 1
MARKET_ID_CN: int = 2
MARKET_ID_CRYPTO: int = 3
FM8_US_CODES: tuple[int, ...] = (17, 18, 22, 23)
FM8_CN_CODES: tuple[int, ...] = (35, 38, 39)
FM8_CRYPTO_CODES: tuple[int, ...] = (52, 53)
FM8_LEGAL_CODES: tuple[int, ...] = FM8_US_CODES + FM8_CN_CODES + FM8_CRYPTO_CODES
_FM8_LEGAL_SET: frozenset[int] = frozenset(FM8_LEGAL_CODES)
DOMAIN_TO_FM8_CODES: Mapping[DomainCode, tuple[int, ...]] = {
    "US": FM8_US_CODES,
    "CN": FM8_CN_CODES,
    "CRYPTO": FM8_CRYPTO_CODES,
}
DOMAIN_TO_MARKET_ID: Mapping[DomainCode, int] = {
    "US": MARKET_ID_US,
    "CN": MARKET_ID_CN,
    "CRYPTO": MARKET_ID_CRYPTO,
}
DOMAIN_ANNUALIZATION_DAILY: Mapping[DomainCode, float] = {
    "US": 252.0,
    "CN": 242.0,
    "CRYPTO": 365.0,
}

# Temporal Discovery Seals (Mode A strictly <= 18627; Pre-DEV <= 17149; Reserve 13149..14609)
MIN_VALID_EPOCH_DAY: int = -16071  # 1926-01-01 (`#992 W4B-CARBON-P0-01c`)
RESERVE_START_DAY: int = 13149  # 2006-01-01
RESERVE_END_DAY: int = 14609  # 2009-12-31
PRE_DEV_TRAIN_MAX_DAY: int = 17149  # 2016-12-14
DEV_END_DAY: int = 18627  # 2020-12-31
EVAL_START_DAY: int = 18628  # 2021-01-01
MODE_B_START_DAY: int = 19723  # 2024-01-01

# Exact C++20 `v15_exact_math.hpp` & Lock-1 `OW2` integer scales
PRICE_TICK_SCALE: int = 1_000_000_000  # 1e9 nano-USD
QTY_MICRO_SCALE: int = 1_000_000  # 1e6 micro-shares
FEMTO_SCALE: int = 1_000_000_000_000_000  # 1e15 femto-USD
RATE_PPB_SCALE: int = 1_000_000_000  # 1e9 ppb
Q32_ONE: int = 1 << 32
Q64_ONE: int = 1 << 64
Q96_ONE: int = 1 << 96
I64_MAX: int = (1 << 63) - 1
I64_MIN: int = -(1 << 63)

# Lock-4 / Exchange-Law Microstructure Constants
SHUMWAY_EXPLICIT: int = 0
SHUMWAY_MINUS_30: int = 1
SHUMWAY_MINUS_55: int = 2
SHUMWAY_MINUS_100: int = 3
CRYPTO_LIQ_FEE_PPB: int = 5_000_000  # 0.50% (`v15_world_sim_core.cpp:1016`)
CN_CHINEXT_20PCT_DATE: date = date(2020, 8, 24)
CN_STAR_LAUNCH_DATE: date = date(2019, 7, 22)
CN_STAMP_CUT_DATE: date = date(2023, 8, 28)
CN_TRANSFER_CUT_DATE: date = date(2022, 4, 29)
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
        "2003-12-26",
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
CRYPTO_MMR_TIERS: tuple[tuple[float, float], ...] = (
    (50_000.0, 0.004),
    (250_000.0, 0.005),
    (1_000_000.0, 0.010),
    (5_000_000.0, 0.025),
    (float("inf"), 0.050),
)
CRYPTO_VIP_FEES_BPS: Mapping[int, tuple[float, float]] = {
    0: (2.0, 5.0),
    1: (1.6, 4.0),
    2: (1.2, 3.5),
    3: (0.0, 2.5),
}

# Frozen SFT Forecast & Restore Verification Keys
FORECAST_7_CHANNELS: tuple[str, ...] = (
    "alpha",
    "sigma",
    "quantiles",
    "epistemic_score",
    "fp_up",
    "fp_down",
    "fp_survive",
)
SFT_4_RESTORE_DICTS: tuple[str, ...] = (
    "model",
    "decoupled",
    "f5_tabm",
    "fp_head_b",
)
REQUIRED_7_ACCOUNTING_KEYS: tuple[str, ...] = (
    "rl_1x",
    "rl_2x",
    "rl_3x",
    "gp_2x",
    "gp_3x",
    "det_wait_2x",
    "gp01_v2",
)

# Immutable Lock-6 `11+1` Tri-State Promotion Gate Constants
GATE_Z_FIXED: float = 1.96
GATE_MIN_DELTA_SR_2X: float = 0.15
GATE_MIN_DELTA_SR_3X: float = 0.0
GATE_MAX_DD_DETERIORATION: float = 0.01
GATE_MAX_ES05_RATIO: float = 1.00
GATE_MIN_DSR: float = 0.95
GATE_MAX_PBO: float = 0.10
GATE_STRESS_FEES: tuple[int, ...] = (1, 2, 3)
GATE_STRESS_IMPACTS: tuple[int, ...] = (1, 2, 4)
GATE_STRESS_SPREADS: tuple[int, ...] = (1, 2, 3)
ENTRY01_MAX_TAU_IDX: int = 4
ENTRY01_MIN_ENTRY_GROSS: float = 0.25
ENTRY01_MIN_MEAN_GROSS: float = 0.50
ENTRY01_MIN_DISC_FILL_FRAC: float = 76.0 / 756.0
ENTRY01_MIN_EXPOSED_FRAC: float = 152.0 / 756.0
MAX_HEAD_PARAMS_PER_FAMILY: int = 3_800

_BANNED_SOURCE_SUBSTRINGS: tuple[str, ...] = (
    "scaler_train",
    "mode_b",
    "modeb",
    "holdout_2024",
    "delisting_post_exit",
    "per_asset_session_rescued",
    "us_revised_proxy_macro_non_pit",
    "em_cn_buybacks_outcome",
    "omni_5fam",
    "static_gics",
    "gics_static",
    "ds2_legacy",
    "legacy_ds2",
)
_BANNED_US_CN_INTRADAY_TOKENS: tuple[str, ...] = (
    "intraday_10tf_v2",
    "intraday_traj_v2",
)
_VALID_CN_BOARD_TYPES: frozenset[str] = frozenset(
    {"main", "chinext", "star", "st", "ipo_unlimited"}
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_EPOCH_ORIGIN_DATE = date(1970, 1, 1)


def _is_strict_fp32_fp64_dtype(dt: np.dtype[Any]) -> bool:
    """True iff `dt` is exact IEEE-754 float32 (`'f'`) or float64 (`'d'`), never `'g'`/`'e'`."""
    return dt.char in ("f", "d") and dt in (np.float32, np.float64)


def _validate_session_date_matches_day_int(
    session_date: Any, day_int: int, *, max_allowed_day: int, label: str
) -> date:
    """Bind `session_date` strictly to Unix epoch `day_int` & discovery seals (`B-P0-05`)."""
    if not isinstance(session_date, date):
        raise TypeError(f"SESSION_DATE_MUST_BE_DATE ({label}): got {type(session_date).__name__}")
    s_day = (session_date - _EPOCH_ORIGIN_DATE).days
    validate_epoch_days_sealed(
        np.array([s_day], dtype=np.int64),
        max_allowed_day=max_allowed_day,
        forbid_reserve=True,
        label=f"{label}_session_date",
    )
    if s_day != int(day_int):
        raise Wave4BSealViolationError(
            f"SESSION_DATE_DAY_INT_MISMATCH ({label}): {session_date.isoformat()} "
            f"(day={s_day}) != day_int={day_int}"
        )
    return session_date


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and bool(_HEX64_RE.fullmatch(val))


class Wave4BSealViolationError(ValueError):
    """Raised fail-closed on Mode B, EVAL, Reserve, MaskedArray, `#1934`, or banned sources."""


class Wave4BCausalViolationError(ValueError):
    """Raised fail-closed on lookahead, embargo overlap, or lag-queue maturity breach."""


class Wave4BIntegrityError(ValueError):
    """Raised fail-closed on `#419`, FM-8 isolation, `OW2 E1`, or `0-femto` accounting breach."""


# ---------------------------------------------------------------------------
# 1. Strict Fail-Closed Validators (All `#985` + `#992` Hardening Baked In!)
# ---------------------------------------------------------------------------


def validate_standalone_family(family: str) -> FamilyCode:
    """Enforce `#419` strict standalone `F1..F5` (zero cross-family mixing / `OMNI_5FAM`)."""
    if not isinstance(family, str):
        raise Wave4BIntegrityError(f"FAMILY_MUST_BE_STR (#419): got {type(family).__name__}")
    fam = family.strip().upper()
    if fam not in CANONICAL_FAMILIES:
        raise Wave4BIntegrityError(
            f"CROSS_FAMILY_MIXING_FORBIDDEN (#419): expected one of {CANONICAL_FAMILIES}, "
            f"got {family!r}"
        )
    return fam  # type: ignore[return-value]


def validate_domain(domain: str) -> DomainCode:
    """Validate canonical trading jurisdiction (`US`, `CN`, `CRYPTO`)."""
    if not isinstance(domain, str):
        raise Wave4BIntegrityError(f"DOMAIN_MUST_BE_STR: got {type(domain).__name__}")
    dom = domain.strip().upper()
    if dom not in CANONICAL_DOMAINS:
        raise Wave4BIntegrityError(
            f"INVALID_DOMAIN: expected one of {CANONICAL_DOMAINS}, got {domain!r}"
        )
    return dom  # type: ignore[return-value]


def _reject_python_bool_elements(
    obj: Any, name: str, *, strict_float_only: bool = False, depth: int = 0
) -> None:
    """Reject Python `bool`, nested `MaskedArray`, `depth > 6`, & non-FP32/FP64 leaves (`#1934`)."""
    if depth > 6:
        raise ValueError(f"MAX_NESTING_DEPTH_EXCEEDED ({name}): depth={depth}")
    if isinstance(obj, np.ma.MaskedArray):
        raise Wave4BSealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(obj, bool | np.bool_):
        raise TypeError(f"BOOL_ELEMENT_FORBIDDEN ({name})")
    if strict_float_only:
        if isinstance(obj, int | np.integer):
            raise Wave4BSealViolationError(
                f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): int leaf {type(obj).__name__}"
            )
        if isinstance(obj, np.floating) and not _is_strict_fp32_fp64_dtype(obj.dtype):
            raise Wave4BSealViolationError(
                f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): forbidden dtype={type(obj).__name__}"
            )
    else:
        if isinstance(obj, float | np.floating):
            raise TypeError(f"STRICT_INT_DTYPE_REQUIRED ({name}): float leaf {type(obj).__name__}")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise TypeError(f"BOOL_ELEMENT_FORBIDDEN ({name})")
        if obj.dtype.hasobject:
            raise ValueError(f"OBJECT_DTYPE_FORBIDDEN ({name})")
        if strict_float_only and not _is_strict_fp32_fp64_dtype(obj.dtype):
            raise Wave4BSealViolationError(
                f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): forbidden element dtype={obj.dtype}"
            )
        if not strict_float_only and obj.dtype.kind not in ("i", "u"):
            raise TypeError(f"STRICT_INT_DTYPE_REQUIRED ({name}): forbidden dtype={obj.dtype}")
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes | bytearray):
        for item in obj:
            _reject_python_bool_elements(
                item, name, strict_float_only=strict_float_only, depth=depth + 1
            )


def validate_strict_fp32_fp64_array(
    arr: Any,
    *,
    name: str,
    ndim: int | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Strict IEEE-754 FP32/FP64 validator (`#1934` + `#992`: rejects int/uint/fp16/longdouble)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave4BSealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(arr, bool | np.bool_):
        raise TypeError(f"BOOL_FORBIDDEN ({name})")
    if not isinstance(arr, np.ndarray):
        _reject_python_bool_elements(arr, name, strict_float_only=True)
        raw = np.asarray(arr)
        if raw.dtype == np.bool_ or not _is_strict_fp32_fp64_dtype(raw.dtype):
            raise Wave4BSealViolationError(
                f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): non-float sequence dtype={raw.dtype}"
            )
    else:
        raw = arr
    if not _is_strict_fp32_fp64_dtype(raw.dtype):
        raise Wave4BSealViolationError(
            f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): forbidden dtype={raw.dtype!r} "
            f"(char={raw.dtype.char!r})"
        )
    if ndim is not None and raw.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {raw.ndim}")
    if not allow_empty and raw.size == 0:
        raise ValueError(f"EMPTY_ARRAY_FORBIDDEN ({name})")
    out = np.asarray(raw, dtype=np.float64)
    if out.size > 0 and not bool(np.all(np.isfinite(out))):
        raise ValueError(f"NON_FINITE_FLOAT_VALUES ({name})")
    return out


def validate_strict_int_array(
    arr: Any,
    *,
    name: str,
    ndim: int | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Strict non-bool integer validator with endian-agnostic unsigned overflow guard."""
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave4BSealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(arr, bool):
        raise TypeError(f"BOOL_FORBIDDEN ({name})")
    if not isinstance(arr, np.ndarray):
        _reject_python_bool_elements(arr, name)
        raw = np.asarray(arr)
    else:
        raw = arr
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u"):
        raise TypeError(f"STRICT_INT_DTYPE_REQUIRED ({name}): got dtype={raw.dtype}")
    if ndim is not None and raw.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {raw.ndim}")
    if not allow_empty and raw.size == 0:
        raise ValueError(f"EMPTY_ARRAY_FORBIDDEN ({name})")
    if raw.dtype.kind == "u" and raw.size > 0:
        max_u = int(np.max(raw))
        if max_u > I64_MAX:
            raise OverflowError(
                f"UNSIGNED_INT64_OVERFLOW ({name}): max={max_u} > I64_MAX={I64_MAX}"
            )
    return np.asarray(raw, dtype=np.int64)


def _require_strict_bool_elements(obj: Any, name: str, *, depth: int = 0) -> None:
    if depth > 6:
        raise ValueError(f"MAX_NESTING_DEPTH_EXCEEDED ({name}): depth={depth}")
    if isinstance(obj, np.ma.MaskedArray):
        raise Wave4BSealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(obj, bool | np.bool_):
        return
    if isinstance(obj, Sequence) and not isinstance(obj, str | bytes | bytearray):
        for item in obj:
            _require_strict_bool_elements(item, name, depth=depth + 1)
        return
    if isinstance(obj, np.ndarray) and obj.dtype == np.bool_:
        return
    raise TypeError(f"STRICT_BOOL_DTYPE_REQUIRED ({name}): non-bool element {type(obj).__name__}")


def validate_strict_bool_array(
    arr: Any,
    *,
    name: str,
    ndim: int | None = None,
    allow_empty: bool = False,
) -> np.ndarray:
    """Strict `np.bool_` validator blocking float `NaN -> True` casts (`#985 P0-02`)."""
    if isinstance(arr, np.ma.MaskedArray):
        raise Wave4BSealViolationError(f"MASKED_ARRAY_FORBIDDEN ({name})")
    if isinstance(arr, np.ndarray):
        raw = arr
    else:
        if isinstance(arr, Sequence) and not isinstance(arr, str | bytes | bytearray):
            _require_strict_bool_elements(arr, name)
        raw = np.asarray(arr)
    if raw.dtype != np.bool_:
        raise TypeError(f"STRICT_BOOL_DTYPE_REQUIRED ({name}): got dtype={raw.dtype}")
    if ndim is not None and raw.ndim != ndim:
        raise ValueError(f"NDIM_MISMATCH ({name}): expected {ndim}, got {raw.ndim}")
    if not allow_empty and raw.size == 0:
        raise ValueError(f"EMPTY_ARRAY_FORBIDDEN ({name})")
    return np.asarray(raw, dtype=np.bool_)


def _require_strict_bigint_scalar(val: Any, name: str) -> int:
    """Validate non-bool arbitrary-precision integer (safe for `i128`/`i256` femto values)."""
    if isinstance(val, bool) or not isinstance(val, int | np.integer):
        raise TypeError(f"STRICT_INT_SCALAR_REQUIRED ({name}): got {type(val).__name__}")
    return int(val)


def _require_strict_int_scalar(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int | np.integer):
        raise TypeError(f"STRICT_INT_SCALAR_REQUIRED ({name}): got {type(val).__name__}")
    iv = int(val)
    if iv < I64_MIN or iv > I64_MAX:
        raise OverflowError(f"INT64_OUT_OF_RANGE ({name}): {iv}")
    return iv


def _require_strict_float_scalar(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if isinstance(val, bool | np.bool_) or not isinstance(
        val, int | float | np.floating | np.integer
    ):
        raise TypeError(f"STRICT_FLOAT_SCALAR_REQUIRED ({name}): got {type(val).__name__}")
    if isinstance(val, np.floating) and not _is_strict_fp32_fp64_dtype(val.dtype):
        raise Wave4BSealViolationError(
            f"STRICT_FP32_FP64_REQUIRED ({name}, #1934): forbidden scalar={type(val).__name__}"
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"NON_FINITE_SCALAR ({name}): {val!r}")
    if lo is not None and fv < lo:
        raise ValueError(f"SCALAR_BELOW_LOWER_BOUND ({name}): {fv} < {lo}")
    if hi is not None and fv > hi:
        raise ValueError(f"SCALAR_ABOVE_UPPER_BOUND ({name}): {fv} > {hi}")
    return fv


def validate_epoch_days_sealed(
    day_ints: Any,
    *,
    max_allowed_day: int = DEV_END_DAY,
    forbid_reserve: bool = True,
    label: str = "day_ints",
) -> np.ndarray:
    """Fail-closed Mode-A epoch-day seal (`#985`/`#992`: unconditional Reserve ban)."""
    if not isinstance(forbid_reserve, bool) or not forbid_reserve:
        raise Wave4BSealViolationError(
            f"DISCOVERY_SEALS_REQUIRED ({label}): forbid_reserve=False is permanently forbidden"
        )
    cap_d = _require_strict_int_scalar(max_allowed_day, "max_allowed_day")
    if cap_d > DEV_END_DAY:
        raise Wave4BSealViolationError(
            f"MAX_ALLOWED_DAY_EXCEEDS_DEV_SEAL ({label}): {cap_d} > {DEV_END_DAY}"
        )
    d_arr = validate_strict_int_array(day_ints, name=label, ndim=1)
    if bool(np.any(d_arr < MIN_VALID_EPOCH_DAY)):
        raise Wave4BSealViolationError(
            f"EPOCH_DAY_BELOW_1926 ({label}): min={int(np.min(d_arr))} < {MIN_VALID_EPOCH_DAY}"
        )
    if bool(np.any(d_arr >= MODE_B_START_DAY)):
        raise Wave4BSealViolationError(
            f"MODE_B_DAY_DETECTED ({label}): max={int(np.max(d_arr))} >= {MODE_B_START_DAY}"
        )
    if bool(np.any(d_arr >= EVAL_START_DAY)):
        raise Wave4BSealViolationError(
            f"EVAL_DAY_DETECTED ({label}): max={int(np.max(d_arr))} >= {EVAL_START_DAY}"
        )
    in_res = (d_arr >= RESERVE_START_DAY) & (d_arr <= RESERVE_END_DAY)
    if bool(np.any(in_res)):
        raise Wave4BSealViolationError(
            f"RESERVE_2006_2009_DAY_DETECTED ({label}): count={int(np.sum(in_res))}"
        )
    if bool(np.any(d_arr > cap_d)):
        raise Wave4BSealViolationError(
            f"EPOCH_DAY_EXCEEDS_CAP ({label}): max={int(np.max(d_arr))} > {cap_d}"
        )
    return d_arr


def validate_source_identifiers(
    source_names: Sequence[str],
    *,
    domain: DomainCode = "US",
) -> tuple[str, ...]:
    """Fail-closed source provenance & path-traversal seal (`#985/#1045/#1049` hardened)."""
    dom = validate_domain(domain)
    if isinstance(source_names, str | bytes | bytearray | os.PathLike) or not isinstance(
        source_names, Sequence
    ):
        raise Wave4BSealViolationError(
            f"SOURCE_IDENTIFIERS_MUST_BE_SEQUENCE: got {type(source_names).__name__}"
        )
    if len(source_names) == 0:
        raise Wave4BSealViolationError("EMPTY_SOURCE_IDENTIFIERS_FORBIDDEN")
    cleaned: list[str] = []
    for raw in source_names:
        if not isinstance(raw, str) or not raw.strip():
            raise Wave4BSealViolationError(f"INVALID_SOURCE_IDENTIFIER: {raw!r}")
        decoded = raw
        for _ in range(8):
            try:
                unq = urllib.parse.unquote(decoded, errors="strict")
            except UnicodeDecodeError as exc:
                raise Wave4BSealViolationError(f"MALFORMED_UTF8_PERCENT_ENCODING: {raw!r}") from exc
            nxt = unicodedata.normalize("NFKC", unq)
            if "\x00" in nxt:
                raise Wave4BSealViolationError(f"PATH_TRAVERSAL_FORBIDDEN: {raw!r}")
            if any(unicodedata.category(ch) == "Cc" for ch in nxt):
                raise Wave4BSealViolationError(f"CONTROL_CHAR_FORBIDDEN: {raw!r}")
            nxt = "".join(ch for ch in nxt if unicodedata.category(ch) != "Cf")
            if nxt == decoded:
                break
            decoded = nxt
        if not decoded.strip():
            raise Wave4BSealViolationError(f"EMPTY_POST_DECODE_SOURCE_IDENTIFIER: {raw!r}")
        low = decoded.lower()
        if "%" in low or "\x00" in low or ".." in low or "%2e" in raw.lower():
            raise Wave4BSealViolationError(f"PATH_TRAVERSAL_FORBIDDEN: {raw!r}")
        norm = re.sub(r"[-./\\\s]+", "_", low)
        for tok in _BANNED_SOURCE_SUBSTRINGS:
            if tok in norm:
                raise Wave4BSealViolationError(f"BANNED_SOURCE_DETECTED ({tok}): {raw!r}")
        has_intraday_tok = any(tok in norm for tok in _BANNED_US_CN_INTRADAY_TOKENS)
        if has_intraday_tok:
            if dom in ("US", "CN"):
                raise Wave4BSealViolationError(
                    f"QUARANTINED_US_CN_INTRADAY_SOURCE (P0-SURV-1): {raw!r}"
                )
            segs = [s for s in low.replace("\\", "/").split("/") if s and s != "."]
            # Under CRYPTO, anchor intraday_10tf_v2/intraday_traj_v2 strictly to blocks/crypto/*
            if (
                len(segs) < 3
                or segs[0] != "blocks"
                or segs[1] != "crypto"
                or "us" in segs
                or "cn" in segs
            ):
                raise Wave4BSealViolationError(
                    f"NON_CANONICAL_OR_CROSS_MARKET_INTRADAY_SOURCE: {raw!r}"
                )
        cleaned.append(raw)
    return tuple(cleaned)


def validate_fm8_partition_ids(
    fm8_partition_ids: Any,
    *,
    expected_n: int,
    domain: DomainCode | None = None,
    allow_negative_padding: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate canonical 9-code FM-8 IDs & return `(pid_i64, legal_active_mask)` (`0-ULP` safe)."""
    pids = validate_strict_int_array(fm8_partition_ids, name="fm8_partition_ids", ndim=1)
    if int(pids.shape[0]) != int(expected_n):
        raise ValueError(f"FM8_LEN_MISMATCH: got {pids.shape[0]}, expected {expected_n}")
    allowed_set = (
        frozenset(DOMAIN_TO_FM8_CODES[validate_domain(domain)])
        if domain is not None
        else _FM8_LEGAL_SET
    )
    legal_mask = np.zeros(int(expected_n), dtype=np.bool_)
    for i in range(int(expected_n)):
        c = int(pids[i])
        if c < 0:
            if not allow_negative_padding:
                raise Wave4BIntegrityError(f"NEGATIVE_FM8_PADDING_FORBIDDEN at idx={i}: {c}")
            legal_mask[i] = False
        elif c in allowed_set:
            legal_mask[i] = True
        else:
            raise Wave4BIntegrityError(
                f"ILLEGAL_FM8_PARTITION_IDS: code={c} at idx={i} not in {sorted(allowed_set)}"
            )
    return pids, legal_mask


def slice_domain_partition_0ulp(
    fm8_partition_ids: Any,
    *,
    target_domain: DomainCode,
) -> np.ndarray:
    """Return strict `np.bool_` mask for `target_domain` across a multi-domain 9-code panel.

    Enforces canonical 9-code FM-8 membership (`FM8_LEGAL_CODES`, rejecting any unknown
    non-negative code fail-closed while allowing negative `< 0` padding sentinels) so callers
    can slice `target_domain` BEFORE touching other domains' tensors (`0-ULP` cross-domain
    isolation even under `+1e6`/`NaN` corruption on peer domains!).
    """
    dom = validate_domain(target_domain)
    pids = validate_strict_int_array(fm8_partition_ids, name="fm8_partition_ids", ndim=1)
    n = int(pids.shape[0])
    target_mkt = DOMAIN_TO_MARKET_ID[dom]
    mask = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        c = int(pids[i])
        if c < 0:
            mask[i] = False
        elif c in _FM8_LEGAL_SET:
            mask[i] = (c // FM8_INSTRUMENT_STRIDE) == target_mkt
        else:
            raise Wave4BIntegrityError(
                f"ILLEGAL_FM8_PARTITION_IDS: code={c} at idx={i} not in {sorted(_FM8_LEGAL_SET)}"
            )
    return mask


# ---------------------------------------------------------------------------
# 2. Session-Indexed MaturedOriginLagQueue, 7-Ch OR-XOR, & HiddenSyncGuard
# ---------------------------------------------------------------------------


@dataclass
class _QueuedOriginV4B:
    origin_day: int
    maturity_day: int
    enq_session_idx: int
    payload: dict[str, Any]


def _deep_copy_value(val: Any) -> Any:
    if isinstance(val, np.ma.MaskedArray):
        raise Wave4BSealViolationError("MASKED_ARRAY_FORBIDDEN (lag_queue_payload)")
    if isinstance(val, np.ndarray):
        if val.dtype.hasobject:
            raise ValueError("OBJECT_DTYPE_ARRAY_FORBIDDEN")
        return val.copy()
    if isinstance(val, Mapping):
        return {str(k): _deep_copy_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_deep_copy_value(x) for x in val]
    if isinstance(val, tuple):
        return tuple(_deep_copy_value(x) for x in val)
    if isinstance(val, set):
        return {_deep_copy_value(x) for x in val}
    if isinstance(val, int | float | str | bytes | bool | type(None)):
        return val
    return copy.deepcopy(val)


def _deep_copy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"PAYLOAD_MUST_BE_MAPPING: got {type(payload).__name__}")
    return {str(k): _deep_copy_value(v) for k, v in payload.items()}


class MaturedOriginLagQueueV4B:
    """Strict session-indexed lag-`>=2` origin queue (`#985/#992/#1045/#1049` hardened!).

    Guarantees:
      - `_session_idx` advances by `+1` STRICTLY when a strictly newer calendar day
        (`day > _last_day`) is observed in `push_origin` or `pop_matured` (NEVER on duplicate
        same-day pushes, blocking 2-push same-day lag-1 leaks!).
      - Enforces `maturity_day <= current_day` AND `(_session_idx - enq_session_idx) >= min_lag`.
      - Rejects Reserve-spanning `[origin_day <= 14609, maturity_day >= 13149]` intervals.
      - Flushes unmatured origins on `> 30`-day calendar gap (e.g. Reserve boundary reset).
      - Recursively deep-copies arbitrarily nested arrays/dicts/lists/tuples on push & pop.
    """

    def __init__(
        self,
        *,
        min_lag_sessions: int = 2,
        gap_flush_days: int = 30,
        max_allowed_day: int = DEV_END_DAY,
    ) -> None:
        ml = _require_strict_int_scalar(min_lag_sessions, "min_lag_sessions")
        if ml < 2:
            raise Wave4BCausalViolationError(f"MIN_LAG_SESSIONS_LT_2: {ml}")
        gf = _require_strict_int_scalar(gap_flush_days, "gap_flush_days")
        if gf < 1 or gf > 30:
            raise ValueError(f"GAP_FLUSH_DAYS_OUT_OF_RANGE: {gf} not in [1, 30]")
        cap_d = _require_strict_int_scalar(max_allowed_day, "max_allowed_day")
        validate_epoch_days_sealed(
            np.array([cap_d], dtype=np.int64),
            max_allowed_day=DEV_END_DAY,
            forbid_reserve=True,
            label="lag_queue_max_allowed_day",
        )
        self.min_lag_sessions: int = ml
        self.gap_flush_days: int = gf
        self.max_allowed_day: int = cap_d
        self._queue: list[_QueuedOriginV4B] = []
        self._session_idx: int = 0
        self._last_day: int | None = None

    def push_origin(
        self,
        origin_day: int,
        maturity_day: int,
        payload: Mapping[str, Any],
    ) -> None:
        od = _require_strict_int_scalar(origin_day, "origin_day")
        md = _require_strict_int_scalar(maturity_day, "maturity_day")
        validate_epoch_days_sealed(
            np.array([od, md], dtype=np.int64),
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=True,
            label="lag_queue_push_days",
        )
        if md < od:
            raise Wave4BCausalViolationError(f"MATURITY_BEFORE_ORIGIN: mat={md} < origin={od}")
        if od <= RESERVE_END_DAY and md >= RESERVE_START_DAY:
            raise Wave4BSealViolationError(
                f"CROSS_RESERVE_SPAN_FORBIDDEN: origin={od}..maturity={md}"
            )
        if (md - od) > self.gap_flush_days:
            raise Wave4BCausalViolationError(
                f"MATURITY_HORIZON_EXCEEDS_GAP_LIMIT: {md - od} > {self.gap_flush_days}"
            )
        if self._last_day is None:
            self._last_day = od
        elif od < self._last_day:
            raise Wave4BCausalViolationError(
                f"NON_MONOTONIC_ORIGIN_DAY: origin={od} < last_day={self._last_day}"
            )
        elif od > self._last_day:
            if (od - self._last_day) > self.gap_flush_days or (
                self._last_day <= RESERVE_END_DAY < od
            ):
                self._queue.clear()
            self._session_idx += 1
            self._last_day = od
        self._queue.append(
            _QueuedOriginV4B(
                origin_day=od,
                maturity_day=md,
                enq_session_idx=self._session_idx,
                payload=_deep_copy_payload(payload),
            )
        )

    def pop_matured(self, current_day: int) -> list[dict[str, Any]]:
        cd = _require_strict_int_scalar(current_day, "current_day")
        validate_epoch_days_sealed(
            np.array([cd], dtype=np.int64),
            max_allowed_day=self.max_allowed_day,
            forbid_reserve=True,
            label="lag_queue_pop_day",
        )
        if self._last_day is None:
            self._last_day = cd
        elif cd < self._last_day:
            raise Wave4BCausalViolationError(
                f"NON_MONOTONIC_POP_DAY: current={cd} < last_day={self._last_day}"
            )
        elif cd > self._last_day:
            if (cd - self._last_day) > self.gap_flush_days or (
                self._last_day <= RESERVE_END_DAY < cd
            ):
                self._queue.clear()
            self._session_idx += 1
            self._last_day = cd
        ready: list[dict[str, Any]] = []
        keep: list[_QueuedOriginV4B] = []
        for item in self._queue:
            if item.origin_day <= RESERVE_END_DAY < cd:
                continue
            lag = self._session_idx - item.enq_session_idx
            if item.maturity_day <= cd and lag >= self.min_lag_sessions:
                ready.append(_deep_copy_payload(item.payload))
            else:
                keep.append(item)
        self._queue = keep
        return ready

    def __len__(self) -> int:
        return len(self._queue)


class HiddenSyncGuardV4B:
    """Zero-sync guard ensuring zero host/CUDA syncs during Wave 4B action inference."""

    def __init__(self) -> None:
        self.violations: list[str] = []
        self._orig_cuda_sync: Any = None
        self._torch_mod: Any = None

    def __enter__(self) -> HiddenSyncGuardV4B:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and hasattr(torch_mod, "cuda"):
            cuda_mod = torch_mod.cuda
            if hasattr(cuda_mod, "synchronize"):
                self._torch_mod = torch_mod
                self._orig_cuda_sync = cuda_mod.synchronize

                def _trap_sync(*args: Any, **kwargs: Any) -> None:
                    self.violations.append("torch.cuda.synchronize")
                    return self._orig_cuda_sync(*args, **kwargs)

                cuda_mod.synchronize = _trap_sync
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._torch_mod is not None and self._orig_cuda_sync is not None:
            self._torch_mod.cuda.synchronize = self._orig_cuda_sync


def _freeze_ro(arr: np.ndarray) -> np.ndarray:
    """Return an owned read-only contiguous NumPy copy for frozen dataclasses."""
    cp = np.ascontiguousarray(arr).copy()
    cp.setflags(write=False)
    return cp


@dataclass(frozen=True)
class FrozenForecastBundleV4B:
    """Sealed 7-channel frozen SFT forecast bundle (`#419` standalone + `0-ULP` OR-XOR)."""

    family: FamilyCode
    domain: DomainCode
    checkpoint_provenance_sha256: str
    day_ints: np.ndarray  # [T] int64
    alpha_seq: np.ndarray  # [T, N] float64
    sigma_seq: np.ndarray  # [T, N] float64
    quantiles_seq: np.ndarray  # [T, N, Q] float64
    epistemic_score_seq: np.ndarray  # [T, N] float64
    fp_up_seq: np.ndarray  # [T, N] float64
    fp_down_seq: np.ndarray  # [T, N] float64
    fp_survive_seq: np.ndarray  # [T, N] float64
    max_allowed_day: int = DEV_END_DAY
    asset_ids: np.ndarray | None = None  # [N] unique int64

    def __post_init__(self) -> None:
        validate_standalone_family(self.family)
        validate_domain(self.domain)
        if not _is_valid_sha256_hex(self.checkpoint_provenance_sha256):
            raise Wave4BIntegrityError("INVALID_CHECKPOINT_PROVENANCE_SHA256")
        cap_d = _require_strict_int_scalar(self.max_allowed_day, "max_allowed_day")
        validate_epoch_days_sealed(
            np.array([cap_d], dtype=np.int64),
            max_allowed_day=DEV_END_DAY,
            forbid_reserve=True,
            label="forecast_bundle_max_allowed_day",
        )
        days = validate_epoch_days_sealed(
            self.day_ints,
            max_allowed_day=cap_d,
            forbid_reserve=True,
            label="forecast_bundle_days",
        )
        if days.shape[0] > 1 and not bool(np.all(np.diff(days) > 0)):
            raise Wave4BCausalViolationError("FORECAST_DAYS_NOT_STRICTLY_INCREASING")
        t_len = int(days.shape[0])
        a = validate_strict_fp32_fp64_array(self.alpha_seq, name="alpha_seq", ndim=2)
        if int(a.shape[0]) != t_len:
            raise ValueError("FORECAST_T_LEN_MISMATCH")
        n_a = int(a.shape[1])
        canon_2d: dict[str, np.ndarray] = {}
        for nm, arr in (
            ("sigma_seq", self.sigma_seq),
            ("epistemic_score_seq", self.epistemic_score_seq),
            ("fp_up_seq", self.fp_up_seq),
            ("fp_down_seq", self.fp_down_seq),
            ("fp_survive_seq", self.fp_survive_seq),
        ):
            v = validate_strict_fp32_fp64_array(arr, name=nm, ndim=2)
            if v.shape != (t_len, n_a):
                raise ValueError(f"FORECAST_SHAPE_MISMATCH ({nm}): {v.shape} != {(t_len, n_a)}")
            canon_2d[nm] = v
        if bool(np.any(canon_2d["sigma_seq"] < 0.0)):
            raise ValueError("FORECAST_NEGATIVE_SIGMA_FORBIDDEN")
        if bool(np.any(canon_2d["epistemic_score_seq"] < 0.0)):
            raise ValueError("FORECAST_NEGATIVE_EPISTEMIC_FORBIDDEN")
        for fp_nm in ("fp_up_seq", "fp_down_seq", "fp_survive_seq"):
            fp_v = canon_2d[fp_nm]
            if bool(np.any(fp_v < 0.0)) or bool(np.any(fp_v > 1.0)):
                raise ValueError(f"FORECAST_PROB_OUT_OF_0_1 ({fp_nm})")
        fp_sum = canon_2d["fp_up_seq"] + canon_2d["fp_down_seq"] + canon_2d["fp_survive_seq"]
        if bool(np.any(fp_sum > 1.0 + 1e-6)):
            raise ValueError("FORECAST_FP_PROB_SUM_EXCEEDS_1")
        q = validate_strict_fp32_fp64_array(self.quantiles_seq, name="quantiles_seq", ndim=3)
        if q.shape[:2] != (t_len, n_a) or q.shape[2] < 3:
            raise ValueError(f"FORECAST_QUANTILES_SHAPE_INVALID: {q.shape}")
        if self.asset_ids is None:
            aids = np.arange(n_a, dtype=np.int64)
        else:
            aids = validate_strict_int_array(self.asset_ids, name="asset_ids", ndim=1)
            if aids.shape != (n_a,) or int(np.unique(aids).shape[0]) != n_a:
                raise ValueError("FORECAST_ASSET_IDS_INVALID_OR_DUPLICATE")
        object.__setattr__(self, "max_allowed_day", cap_d)
        object.__setattr__(self, "day_ints", _freeze_ro(days))
        object.__setattr__(self, "alpha_seq", _freeze_ro(a))
        for nm, v in canon_2d.items():
            object.__setattr__(self, nm, _freeze_ro(v))
        object.__setattr__(self, "quantiles_seq", _freeze_ro(q))
        object.__setattr__(self, "asset_ids", _freeze_ro(aids))

    def channel_map(self) -> dict[str, np.ndarray]:
        return {
            "alpha": np.ascontiguousarray(self.alpha_seq, dtype=np.float64),
            "sigma": np.ascontiguousarray(self.sigma_seq, dtype=np.float64),
            "quantiles": np.ascontiguousarray(self.quantiles_seq, dtype=np.float64),
            "epistemic_score": np.ascontiguousarray(self.epistemic_score_seq, dtype=np.float64),
            "fp_up": np.ascontiguousarray(self.fp_up_seq, dtype=np.float64),
            "fp_down": np.ascontiguousarray(self.fp_down_seq, dtype=np.float64),
            "fp_survive": np.ascontiguousarray(self.fp_survive_seq, dtype=np.float64),
        }

    def content_sha256(self) -> str:
        h = hashlib.sha256()
        h.update(f"{self.family}:{self.domain}:{self.checkpoint_provenance_sha256}".encode())
        h.update(np.ascontiguousarray(self.day_ints, dtype=np.int64).tobytes())
        aids = (
            np.ascontiguousarray(self.asset_ids, dtype=np.int64)
            if self.asset_ids is not None
            else np.arange(int(self.alpha_seq.shape[1]), dtype=np.int64)
        )
        h.update(aids.tobytes())
        for ch in FORECAST_7_CHANNELS:
            h.update(ch.encode())
            h.update(self.channel_map()[ch].tobytes())
        return h.hexdigest()


def verify_7channel_0ulp_xor_and_4dict_restore(
    before: FrozenForecastBundleV4B,
    after: FrozenForecastBundleV4B,
    *,
    restore_before_sha256: Mapping[str, str],
    restore_after_sha256: Mapping[str, str],
) -> dict[str, Any]:
    """Exact `0-ULP` uint64 bitwise OR-XOR across ALL 7 forecast channels + 4-dict SHA-256."""
    if before.family != after.family:
        raise Wave4BIntegrityError(f"XOR_FAMILY_MISMATCH: {before.family} != {after.family}")
    if before.domain != after.domain:
        raise Wave4BIntegrityError(f"XOR_DOMAIN_MISMATCH: {before.domain} != {after.domain}")
    if not np.array_equal(before.day_ints, after.day_ints):
        raise Wave4BIntegrityError("XOR_DAY_INTS_MISMATCH")
    if (
        before.asset_ids is None
        or after.asset_ids is None
        or not np.array_equal(before.asset_ids, after.asset_ids)
    ):
        raise Wave4BIntegrityError("XOR_ASSET_IDS_MISMATCH")
    b_map = before.channel_map()
    a_map = after.channel_map()
    channel_or: dict[str, int] = {}
    for ch in FORECAST_7_CHANNELS:
        bv = b_map[ch]
        av = a_map[ch]
        if bv.shape != av.shape:
            raise Wave4BIntegrityError(f"XOR_SHAPE_MISMATCH ({ch}): {bv.shape} != {av.shape}")
        bu = bv.view(np.uint64)
        au = av.view(np.uint64)
        diff_or = int(np.bitwise_or.reduce(np.bitwise_xor(bu, au).ravel()))
        channel_or[ch] = diff_or
    all_zero = all(v == 0 for v in channel_or.values())
    prov_match = before.checkpoint_provenance_sha256 == after.checkpoint_provenance_sha256
    before_sha = before.content_sha256()
    after_sha = after.content_sha256()
    sha_match = before_sha == after_sha
    restore_ok = True
    missing_dicts: list[str] = []
    for dk in SFT_4_RESTORE_DICTS:
        hb = restore_before_sha256.get(dk)
        ha = restore_after_sha256.get(dk)
        if not _is_valid_sha256_hex(hb) or not _is_valid_sha256_hex(ha) or hb != ha:
            restore_ok = False
            missing_dicts.append(dk)
    return {
        "family": before.family,
        "domain": before.domain,
        "channel_or_u64": channel_or,
        "all_zero": all_zero,
        "provenance_match": prov_match,
        "sha256_match": sha_match,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "all_present_heads_restored": restore_ok,
        "restored_keys": [dk for dk in SFT_4_RESTORE_DICTS if dk not in missing_dicts],
        "missing_or_drifted_dicts": missing_dicts,
    }


# ---------------------------------------------------------------------------
# 3. Exact Integer `OW2` / `3/2` Math, Legal Projection, & `2×`-Aligned GP
# ---------------------------------------------------------------------------


def trunc0_div_int(num: int, den: int) -> int:
    """Exact C++ integer truncation towards zero (`num / den`)."""
    n_i = _require_strict_bigint_scalar(num, "num")
    d_i = _require_strict_bigint_scalar(den, "den")
    if d_i <= 0:
        raise ValueError(f"DENOMINATOR_MUST_BE_POSITIVE: {d_i}")
    if n_i >= 0:
        return n_i // d_i
    return -((-n_i) // d_i)


def _adverse_div_int(num: int, den: int, *, buy: bool) -> int:
    """Exact adverse integer division: ceil for buys, floor for sells."""
    if den <= 0:
        raise ValueError(f"DENOMINATOR_MUST_BE_POSITIVE: {den}")
    if buy:
        return -((-num) // den)
    return num // den


def compute_ow2_alpha_q64_exact(
    open_px_i64: int,
    adv_micro: int,
    sigma_q32: int,
    lam_q32: int,
) -> int:
    """Exact Lock-1 `Q64` liquidity root `isqrt(floor(lam * sigma * F * 2^64 / (p * adv)))`."""
    op_i = _require_strict_int_scalar(open_px_i64, "open_px_i64")
    adv_i = _require_strict_int_scalar(adv_micro, "adv_micro")
    sig_i = _require_strict_int_scalar(sigma_q32, "sigma_q32")
    lam_i = _require_strict_int_scalar(lam_q32, "lam_q32")
    if op_i <= 0 or adv_i <= 0:
        raise ValueError(f"NON_POSITIVE_PRICE_OR_ADV: px={op_i}, adv={adv_i}")
    if sig_i < 0 or lam_i < 0:
        raise ValueError(f"NEGATIVE_OW2_PARAM: sigma={sig_i}, lam={lam_i}")
    if sig_i == 0 or lam_i == 0:
        return 0
    num = lam_i * sig_i * FEMTO_SCALE * Q64_ONE
    den = op_i * adv_i
    return math.isqrt(num // den)


def compute_ow2_energy_usd_and_femto(
    ow_perm_q32: np.ndarray,
    ow_trans_q32: np.ndarray,
) -> tuple[float, int, int]:
    """Exact Lock-1 `OW2` root-dollar energy `(E_trans_USD, E_trans_femto, E_total_femto)`."""
    jp = validate_strict_int_array(ow_perm_q32, name="ow_perm_q32", ndim=1)
    jt = validate_strict_int_array(ow_trans_q32, name="ow_trans_q32", ndim=1)
    if jp.shape != jt.shape:
        raise ValueError("OW2_STATE_LEN_MISMATCH")
    e_trans_femto = 0
    e_total_femto = 0
    e_trans_usd = 0.0
    for i in range(int(jp.shape[0])):
        p_i = int(jp[i])
        t_i = int(jt[i])
        e_trans_femto += (FEMTO_SCALE * (t_i * t_i)) // (2 * Q64_ONE)
        e_total_femto += (FEMTO_SCALE * (p_i * p_i + t_i * t_i)) // (2 * Q64_ONE)
        t_f = float(t_i) / float(Q32_ONE)
        e_trans_usd += 0.5 * t_f * t_f
    return e_trans_usd, e_trans_femto, e_total_femto


def compute_ow2_pretrade_overhang(
    *,
    prev_close_px_i64: np.ndarray,
    adv_micro_causal: np.ndarray,
    sigma_q32_causal: np.ndarray,
    ow_perm_q32: np.ndarray,
    ow_trans_q32: np.ndarray,
    ow_lam_perm_q32: int,
    ow_lam_trans_q32: int,
    ow_gamma_q32: int,
    cost_mult: float = 1.0,
) -> np.ndarray:
    """Exact Lock-1 pre-trade overhang `I_pre = (alpha_P*h_P + alpha_T*h_T) / 2^96`."""
    px = validate_strict_int_array(prev_close_px_i64, name="prev_close_px_i64", ndim=1)
    adv = validate_strict_int_array(adv_micro_causal, name="adv_micro_causal", ndim=1)
    sig = validate_strict_int_array(sigma_q32_causal, name="sigma_q32_causal", ndim=1)
    jp = validate_strict_int_array(ow_perm_q32, name="ow_perm_q32", ndim=1)
    jt = validate_strict_int_array(ow_trans_q32, name="ow_trans_q32", ndim=1)
    n = int(px.shape[0])
    if not (adv.shape == (n,) and sig.shape == (n,) and jp.shape == (n,) and jt.shape == (n,)):
        raise ValueError("OW2_OVERHANG_SHAPE_MISMATCH")
    cm = _require_strict_float_scalar(cost_mult, "cost_mult", lo=0.0)
    lp = round(float(ow_lam_perm_q32) * cm)
    lt = round(float(ow_lam_trans_q32) * cm)
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if int(px[i]) <= 0 or int(adv[i]) <= 0:
            raise ValueError(f"INVALID_POSITIVE_PX_OR_ADV at i={i}")
        hp = int(jp[i])
        ht = trunc0_div_int(int(jt[i]) * int(ow_gamma_q32), Q32_ONE)
        ap = compute_ow2_alpha_q64_exact(int(px[i]), int(adv[i]), int(sig[i]), lp)
        at = compute_ow2_alpha_q64_exact(int(px[i]), int(adv[i]), int(sig[i]), lt)
        out[i] = float(ap * hp + at * ht) / float(Q96_ONE)
    return out


def compute_temp_impact_3_2_delta_femto(
    ref_px_i64: int,
    r_ppb: int,
    adv_micro: int,
    v_used_micro: int,
    abs_q_micro: int,
) -> int:
    """Exact Stage-2 telescoping `3/2`-power temporary work (`[CARBON-T5-R01]`, `0-femto` split)."""
    px_i = _require_strict_bigint_scalar(ref_px_i64, "ref_px_i64")
    r_i = _require_strict_bigint_scalar(r_ppb, "r_ppb")
    adv_i = _require_strict_bigint_scalar(adv_micro, "adv_micro")
    vu_i = _require_strict_bigint_scalar(v_used_micro, "v_used_micro")
    aq_i = _require_strict_bigint_scalar(abs_q_micro, "abs_q_micro")
    if px_i <= 0 or adv_i <= 0 or r_i < 0 or vu_i < 0 or aq_i < 0:
        raise ValueError("INVALID_TEMP_IMPACT_3_2_INPUT")
    if aq_i == 0 or r_i == 0:
        return 0

    def _cum(v_m: int) -> int:
        if v_m == 0:
            return 0
        pr = px_i * r_i
        num = pr * pr * (v_m * v_m * v_m)
        den = adv_i * 1_000_000_000_000_000_000  # adv * 1e18
        q, rem = divmod(num, den)
        root = math.isqrt(q)
        if root * root < q or (root * root == q and rem > 0):
            root += 1
        return root

    return _cum(vu_i + aq_i) - _cum(vu_i)


def solve_gp_3_2_root_exact(a_lin: float, h_quad: float, eta_32: float) -> float:
    """Exact rationalized Stage-2 `3/2` GP root `u = 2A / (sqrt((1.5*eta)^2 + 4HA) + 1.5*eta)`."""
    a_v = _require_strict_float_scalar(a_lin, "a_lin")
    h_v = _require_strict_float_scalar(h_quad, "h_quad", lo=0.0)
    e_v = _require_strict_float_scalar(eta_32, "eta_32", lo=0.0)
    if a_v <= 0.0:
        return 0.0
    if h_v == 0.0 and e_v == 0.0:
        raise ValueError("DEGENERATE_GP_3_2_ZERO_DENOM")
    if e_v == 0.0:
        return a_v / h_v
    b = 1.5 * e_v
    disc = math.sqrt(b * b + 4.0 * h_v * a_v)
    sqrt_u = (2.0 * a_v) / (disc + b)
    return sqrt_u * sqrt_u


def _canonical_pov_cap_fraction(pov_cap: Any) -> tuple[Fraction, float]:
    """Canonicalize FP32/FP64 `pov_cap` to an exact `Fraction` <= `1/20` (`5%` ADV ceiling!)."""
    cap_f = _require_strict_float_scalar(pov_cap, "pov_cap", lo=0.0)
    cap_frac = Fraction(str(pov_cap)) if isinstance(pov_cap, np.float32) else Fraction(str(cap_f))
    if cap_frac > Fraction(1, 20):
        raise ValueError(f"POV_CAP_EXCEEDS_005_LIMIT: {cap_frac} > 1/20")
    return cap_frac, float(cap_frac)


def _canonical_gross_cap_fraction(
    gross_cap: Any, *, domain: DomainCode | None = None
) -> tuple[Fraction, float]:
    """Canonicalize FP32/FP64 `gross_cap` to an exact `Fraction` (`P2-01`: shortest decimal!)."""
    hi_lim = 20.0 if domain == "CRYPTO" else 5.0
    gc_f = _require_strict_float_scalar(gross_cap, "gross_cap", lo=0.0, hi=hi_lim)
    gc_frac = Fraction(str(gross_cap)) if isinstance(gross_cap, np.float32) else Fraction(str(gc_f))
    if gc_frac > Fraction(int(hi_lim), 1):
        raise ValueError(f"GROSS_CAP_EXCEEDS_LIMIT: {gc_frac} > {int(hi_lim)}")
    return gc_frac, float(gc_frac)


def compute_illiquid_pov_cap_micro(
    adv_micro: np.ndarray,
    lot_size_micro: np.ndarray,
    *,
    pov_cap: float = 0.05,
) -> np.ndarray:
    """Exact `5%` ADV POV lot-aligned cap with ZERO `lot` floor (`#985 W4-RL-NEON-P0-01` cured!)."""
    adv = validate_strict_int_array(adv_micro, name="adv_micro", ndim=1)
    lots = validate_strict_int_array(lot_size_micro, name="lot_size_micro", ndim=1)
    if adv.shape != lots.shape:
        raise ValueError("POV_SHAPE_MISMATCH")
    if bool(np.any(adv < 0)) or bool(np.any(lots <= 0)):
        raise ValueError("INVALID_ADV_OR_LOT")
    cap_frac, _ = _canonical_pov_cap_fraction(pov_cap)
    out = np.zeros_like(adv)
    for i in range(int(adv.shape[0])):
        raw_cap = (int(adv[i]) * cap_frac.numerator) // cap_frac.denominator
        lot_i = int(lots[i])
        out[i] = (raw_cap // lot_i) * lot_i
    return out


def project_weights_legal_exact(
    target_w: np.ndarray,
    lo_bound: np.ndarray,
    hi_bound: np.ndarray,
    frozen_mask: np.ndarray,
    frozen_w: np.ndarray,
    *,
    gross_cap: float,
    dollar_neutral: bool = True,
    long_only: bool = False,
    max_iters: int = 80,
) -> tuple[np.ndarray, float]:
    """Exact FP64 coupled `(nu, mu)` box + gross + net/long-only projector (`O(N)`)."""
    if not isinstance(dollar_neutral, bool):
        raise TypeError(f"PROJECT_DOLLAR_NEUTRAL_MUST_BE_BOOL: got {type(dollar_neutral).__name__}")
    if not isinstance(long_only, bool):
        raise TypeError(f"PROJECT_LONG_ONLY_MUST_BE_BOOL: got {type(long_only).__name__}")
    iters = _require_strict_int_scalar(max_iters, "max_iters")
    if iters < 1:
        raise ValueError(f"PROJECT_MAX_ITERS_LT_1: {iters}")
    w_t = validate_strict_fp32_fp64_array(target_w, name="target_w", ndim=1)
    lo = validate_strict_fp32_fp64_array(lo_bound, name="lo_bound", ndim=1)
    hi = validate_strict_fp32_fp64_array(hi_bound, name="hi_bound", ndim=1)
    f_m = validate_strict_bool_array(frozen_mask, name="frozen_mask", ndim=1)
    f_w = validate_strict_fp32_fp64_array(frozen_w, name="frozen_w", ndim=1)
    n = int(w_t.shape[0])
    if not (lo.shape == (n,) and hi.shape == (n,) and f_m.shape == (n,) and f_w.shape == (n,)):
        raise ValueError("PROJECT_WEIGHTS_SHAPE_MISMATCH")
    g_cap = _require_strict_float_scalar(gross_cap, "gross_cap", lo=0.0)
    if long_only:
        if bool(np.any(hi < -1e-12)):
            raise ValueError("INFEASIBLE_LONG_ONLY_NEGATIVE_BOX: hi < 0")
        lo = np.maximum(lo, 0.0)
        hi = np.maximum(hi, 0.0)
        dollar_neutral = False
    if bool(np.any(lo > hi + 1e-12)):
        raise ValueError("INFEASIBLE_BOX_BOUNDS: lo > hi")
    hi = np.maximum(hi, lo)

    # Fold zero-width pinned boxes (`hi == lo`, e.g. zero-lot ADV cap) into effective fixed set!
    eff_frozen = f_m | ((hi - lo) <= 1e-15)
    free = ~eff_frozen
    eff_fixed_w = np.where(f_m, f_w, lo)
    out = np.where(eff_frozen, eff_fixed_w, np.clip(w_t, lo, hi))
    fixed_gross = float(np.sum(np.abs(out[eff_frozen])))
    rem_gross = max(g_cap - fixed_gross, 0.0)
    frozen_neg_res = (
        float(np.max(np.maximum(-out[f_m], 0.0))) if (long_only and bool(np.any(f_m))) else 0.0
    )
    if not bool(np.any(free)):
        gross_res_f = max(0.0, fixed_gross - g_cap)
        net_res_f = abs(float(np.sum(out))) if dollar_neutral else 0.0
        return out, max(gross_res_f, net_res_f, frozen_neg_res)

    # Long-only simplex projection: `sum(w_free) <= rem_gross` with `w_free in [lo_f, hi_f]`
    if long_only:
        wf0 = np.clip(w_t[free], lo[free], hi[free])
        lo_f, hi_f = lo[free], hi[free]
        min_sum = float(np.sum(lo_f))
        if min_sum >= rem_gross:
            out[free] = lo_f
            return out, max(0.0, float(np.sum(np.abs(out))) - g_cap, frozen_neg_res)
        if float(np.sum(wf0)) <= rem_gross:
            out[free] = wf0
            return out, max(0.0, float(np.sum(np.abs(out))) - g_cap, frozen_neg_res)
        lam_lo, lam_hi = 0.0, max(float(np.max(w_t[free] - lo_f)), 0.0) + 1.0
        while float(np.sum(np.clip(w_t[free] - lam_hi, lo_f, hi_f))) > rem_gross and lam_hi < 1e12:
            lam_hi *= 2.0
        for _ in range(iters):
            mid = 0.5 * (lam_lo + lam_hi)
            cand = np.clip(w_t[free] - mid, lo_f, hi_f)
            if float(np.sum(cand)) > rem_gross:
                lam_lo = mid
            else:
                lam_hi = mid
        out[free] = np.clip(w_t[free] - lam_hi, lo_f, hi_f)
        resid = max(0.0, float(np.sum(np.abs(out))) - g_cap, frozen_neg_res)
        return out, resid

    # Long/short coupled `(nu, mu)` dual: `w_i(nu, mu) = clip(soft_thresh(w_t - nu, mu), lo, hi)`
    fixed_net = float(np.sum(out[eff_frozen]))
    target_net = -fixed_net if dollar_neutral else 0.0
    wt_f = w_t[free]
    lo_f = lo[free]
    hi_f = hi[free]

    def _project_infeasible_dn_cap_preserving() -> tuple[np.ndarray, float]:
        # Neutrality incompatible with `rem_gross`: preserve gross cap & never worsen net!
        min_l1_base = np.clip(np.zeros_like(wt_f), lo_f, hi_f)
        eff_net = fixed_net + float(np.sum(min_l1_base))
        if eff_net > 1e-12:
            lo_nw = lo_f
            hi_nw = np.where(lo_f > 0.0, lo_f, np.minimum(hi_f, 0.0))
        elif eff_net < -1e-12:
            lo_nw = np.where(hi_f < 0.0, hi_f, np.maximum(lo_f, 0.0))
            hi_nw = hi_f
        else:
            lo_nw, hi_nw = lo_f, hi_f
        cand_nw = np.clip(wt_f, lo_nw, hi_nw)
        if float(np.sum(np.abs(cand_nw))) > rem_gross + 1e-12:
            min_l1_w = np.clip(np.zeros_like(wt_f), lo_nw, hi_nw)
            if float(np.sum(np.abs(min_l1_w))) >= rem_gross:
                cand_nw = min_l1_w
            else:
                m_lo_nw = 0.0
                m_hi_nw = float(np.max(np.abs(wt_f))) + 2.0
                for _ in range(iters):
                    mid_nw = 0.5 * (m_lo_nw + m_hi_nw)
                    st_nw = np.sign(wt_f) * np.maximum(np.abs(wt_f) - mid_nw, 0.0)
                    c_nw = np.clip(st_nw, lo_nw, hi_nw)
                    if float(np.sum(np.abs(c_nw))) > rem_gross:
                        m_lo_nw = mid_nw
                    else:
                        m_hi_nw = mid_nw
                st_f = np.sign(wt_f) * np.maximum(np.abs(wt_f) - m_hi_nw, 0.0)
                cand_nw = np.clip(st_f, lo_nw, hi_nw)
        out[free] = cand_nw
        net_res_nw = abs(float(np.sum(out)))
        gross_res_nw = max(0.0, float(np.sum(np.abs(out))) - g_cap)
        return out, max(net_res_nw, gross_res_nw)

    if dollar_neutral and abs(target_net) > rem_gross + 1e-12:
        return _project_infeasible_dn_cap_preserving()

    def _eval_nu(mu: float) -> tuple[np.ndarray, float]:
        if not dollar_neutral:
            st = np.sign(wt_f) * np.maximum(np.abs(wt_f) - mu, 0.0)
            return np.clip(st, lo_f, hi_f), 0.0
        # Bisect nu so sum(clip(soft_thresh(wt_f - nu, mu), lo_f, hi_f)) == target_net
        n_lo = float(np.min(wt_f - hi_f)) - mu - 1.0
        n_hi = float(np.max(wt_f - lo_f)) + mu + 1.0
        for _ in range(iters):
            mid = 0.5 * (n_lo + n_hi)
            v = wt_f - mid
            cand = np.clip(np.sign(v) * np.maximum(np.abs(v) - mu, 0.0), lo_f, hi_f)
            if float(np.sum(cand)) > target_net:
                n_lo = mid
            else:
                n_hi = mid
        nu_star = 0.5 * (n_lo + n_hi)
        v = wt_f - nu_star
        cand = np.clip(np.sign(v) * np.maximum(np.abs(v) - mu, 0.0), lo_f, hi_f)
        return cand, abs(float(np.sum(cand)) - target_net)

    cand0, net_res0 = _eval_nu(0.0)
    if float(np.sum(np.abs(cand0))) <= rem_gross + 1e-12:
        out[free] = cand0
        gross_res0 = max(0.0, float(np.sum(np.abs(out))) - g_cap)
        return out, max(net_res0, gross_res0)

    mu_lo, mu_hi = 0.0, float(np.max(np.abs(wt_f))) + 2.0
    for _ in range(iters):
        mid = 0.5 * (mu_lo + mu_hi)
        cand_m, _ = _eval_nu(mid)
        if float(np.sum(np.abs(cand_m))) > rem_gross:
            mu_lo = mid
        else:
            mu_hi = mid
    cand_f, net_res_f = _eval_nu(mu_hi)
    if dollar_neutral and float(np.sum(np.abs(cand_f))) > rem_gross + 1e-9:
        return _project_infeasible_dn_cap_preserving()
    out[free] = cand_f
    gross_res = max(0.0, float(np.sum(np.abs(out))) - g_cap)
    return out, max(net_res_f, gross_res)


@dataclass(frozen=True)
class Wave4BExecutionSpec:
    """Exact domain-aware execution & `OW2` planner specification (`#992` `2×` aligned!)."""

    family: FamilyCode
    domain: DomainCode
    ow_impact_mode: int = 2
    ow_lam_perm_q32: int = 128_849_019  # ~0.03 in Q32
    ow_lam_trans_q32: int = 300_647_711  # ~0.07 in Q32
    ow_gamma_q32: int = 3_435_973_837  # ~0.80 in Q32
    temp_impact_r_ppb: int = 0
    pov_cap: float = 0.05
    gross_cap: float = 1.0
    max_abs_weight: float = 0.15
    risk_aversion: float = 2.0
    cost_mult: float = 1.0
    dollar_neutral: bool = True
    long_only: bool = False

    def __post_init__(self) -> None:
        fam = validate_standalone_family(self.family)
        dom = validate_domain(self.domain)
        if not isinstance(self.dollar_neutral, bool) or not isinstance(self.long_only, bool):
            raise TypeError("EXEC_SPEC_BOOL_REQUIRED")
        if dom == "CN" and not self.long_only:
            raise Wave4BIntegrityError("CN_DOMAIN_REQUIRES_LONG_ONLY_CASH_BASELINE")
        mode_i = _require_strict_int_scalar(self.ow_impact_mode, "ow_impact_mode")
        if mode_i != 2:
            raise ValueError(f"INVALID_OW_IMPACT_MODE: only OW2 mode=2 supported, got {mode_i}")
        lp_i = _require_strict_int_scalar(self.ow_lam_perm_q32, "ow_lam_perm_q32")
        lt_i = _require_strict_int_scalar(self.ow_lam_trans_q32, "ow_lam_trans_q32")
        gm_i = _require_strict_int_scalar(self.ow_gamma_q32, "ow_gamma_q32")
        tr_i = _require_strict_int_scalar(self.temp_impact_r_ppb, "temp_impact_r_ppb")
        if lp_i < 0 or lt_i < 0 or tr_i < 0 or gm_i < 0 or gm_i > Q32_ONE:
            raise ValueError("INVALID_OW2_SPEC_PARAM_BOUNDS")
        _, pov_v = _canonical_pov_cap_fraction(self.pov_cap)
        _, gc_v = _canonical_gross_cap_fraction(self.gross_cap, domain=dom)
        mw_raw = _require_strict_float_scalar(self.max_abs_weight, "max_abs_weight", lo=0.0, hi=1.0)
        mw_v = (
            float(Fraction(str(self.max_abs_weight)))
            if isinstance(self.max_abs_weight, np.float32)
            else mw_raw
        )
        ra_v = _require_strict_float_scalar(self.risk_aversion, "risk_aversion", lo=1e-6)
        cm_v = _require_strict_float_scalar(self.cost_mult, "cost_mult", lo=1e-9)
        object.__setattr__(self, "family", fam)
        object.__setattr__(self, "domain", dom)
        object.__setattr__(self, "ow_impact_mode", mode_i)
        object.__setattr__(self, "ow_lam_perm_q32", lp_i)
        object.__setattr__(self, "ow_lam_trans_q32", lt_i)
        object.__setattr__(self, "ow_gamma_q32", gm_i)
        object.__setattr__(self, "temp_impact_r_ppb", tr_i)
        object.__setattr__(self, "pov_cap", pov_v)
        object.__setattr__(self, "gross_cap", gc_v)
        object.__setattr__(self, "max_abs_weight", mw_v)
        object.__setattr__(self, "risk_aversion", ra_v)
        object.__setattr__(self, "cost_mult", cm_v)

    def recipe_sha256(self) -> str:
        payload = {
            "family": self.family,
            "domain": self.domain,
            "ow_impact_mode": self.ow_impact_mode,
            "ow_lam_perm_q32": self.ow_lam_perm_q32,
            "ow_lam_trans_q32": self.ow_lam_trans_q32,
            "ow_gamma_q32": self.ow_gamma_q32,
            "temp_impact_r_ppb": self.temp_impact_r_ppb,
            "pov_cap": self.pov_cap,
            "gross_cap": self.gross_cap,
            "max_abs_weight": self.max_abs_weight,
            "risk_aversion": self.risk_aversion,
            "cost_mult": self.cost_mult,
            "dollar_neutral": self.dollar_neutral,
            "long_only": self.long_only,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()


def _effective_ow2_lambdas_q32(spec: Wave4BExecutionSpec) -> tuple[int, int]:
    """Single canonical `Q32` `(lam_p, lam_t)` rounding shared by GP planner and stepper."""
    lam_p = round(float(spec.ow_lam_perm_q32) * float(spec.cost_mult))
    lam_t = round(float(spec.ow_lam_trans_q32) * float(spec.cost_mult))
    return lam_p, lam_t


def solve_ow2_repaired_gp_step_v4b(
    *,
    alpha: np.ndarray,
    sigma: np.ndarray,
    w_live: np.ndarray,
    adv_usd: np.ndarray,
    nav_usd: float,
    i_pre_overhang: np.ndarray,
    half_spread_rel: np.ndarray,
    lo_bound: np.ndarray,
    hi_bound: np.ndarray,
    frozen_mask: np.ndarray,
    spec: Wave4BExecutionSpec,
    sigma_impact: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """`OW2`-repaired diagonal KKT `GP_f` with EXACT `#992` `2×` quadratic impact alignment!

    Matches C++20 `ow2_step_bar_checked` post-trade charge `I_pre * dw + 1.0 * lam_q * dw^2`
    when `spec.ow_impact_mode == 2`:
      - Quadratic Hessian: `h_diag = risk_aversion * sigma^2 + 2.0 * lam_q` (NOT `1.0 * lam_q`!)
      - Linear RHS: `r_base = alpha + 2.0 * lam_q * w_live - i_pre_overhang`
      - Optional Stage-2 `3/2` impact uses exact rationalized root `solve_gp_3_2_root_exact`.
    Returns `(w_gp, solver_kkt_residual, gp_net_obj_over_hold)`.
    """
    a_v = validate_strict_fp32_fp64_array(alpha, name="alpha", ndim=1)
    s_v = validate_strict_fp32_fp64_array(sigma, name="sigma", ndim=1)
    s_imp = (
        validate_strict_fp32_fp64_array(sigma_impact, name="sigma_impact", ndim=1)
        if sigma_impact is not None
        else s_v
    )
    wl = validate_strict_fp32_fp64_array(w_live, name="w_live", ndim=1)
    adv = validate_strict_fp32_fp64_array(adv_usd, name="adv_usd", ndim=1)
    ipre = validate_strict_fp32_fp64_array(i_pre_overhang, name="i_pre_overhang", ndim=1)
    hs = validate_strict_fp32_fp64_array(half_spread_rel, name="half_spread_rel", ndim=1)
    lo = validate_strict_fp32_fp64_array(lo_bound, name="lo_bound", ndim=1)
    hi = validate_strict_fp32_fp64_array(hi_bound, name="hi_bound", ndim=1)
    fm = validate_strict_bool_array(frozen_mask, name="frozen_mask", ndim=1)
    nav = _require_strict_float_scalar(nav_usd, "nav_usd", lo=1e-6)
    n = int(a_v.shape[0])
    if not all(x.shape == (n,) for x in (s_v, s_imp, wl, adv, ipre, hs, lo, hi, fm)):
        raise ValueError("GP_SOLVER_SHAPE_MISMATCH")
    if (
        bool(np.any(adv <= 0.0))
        or bool(np.any(s_v < 0.0))
        or bool(np.any(s_imp < 0.0))
        or bool(np.any(hs < 0.0))
    ):
        raise ValueError("GP_SOLVER_INVALID_POS_INPUTS")

    lam_p_q32, lam_t_q32 = _effective_ow2_lambdas_q32(spec)
    lam_tot = float(lam_p_q32 + lam_t_q32) / float(Q32_ONE)
    # Dimensionless quadratic impact coefficient per unit weight squared: lam_q * dw^2
    lam_q = lam_tot * s_imp * (nav / adv)
    d_eff = float(spec.risk_aversion) * (s_v * s_v)
    quad_mult = 2.0
    h_diag = np.maximum(d_eff + quad_mult * lam_q, 1e-12)
    r_base = a_v + quad_mult * lam_q * wl - ipre
    hs_eff = hs * float(spec.cost_mult)
    eta_32_arr = (
        (float(spec.temp_impact_r_ppb) / float(RATE_PPB_SCALE))
        * float(spec.cost_mult)
        * np.sqrt(nav / adv)
        if spec.temp_impact_r_ppb > 0
        else np.zeros(n, dtype=np.float64)
    )

    if spec.long_only and bool(np.any(hi < -1e-12)):
        raise ValueError("INFEASIBLE_LONG_ONLY_NEGATIVE_BOX: hi < 0")
    if bool(np.any(lo > hi + 1e-12)):
        raise ValueError("INFEASIBLE_BOX_BOUNDS: lo > hi")
    hi_c = np.maximum(hi, lo)
    lo_c = np.maximum(lo, 0.0) if spec.long_only else lo
    if spec.long_only and bool(np.any(lo_c > hi_c + 1e-12)):
        raise ValueError("INFEASIBLE_BOX_BOUNDS: lo > hi")
    hi_c = np.maximum(hi_c, lo_c)

    # Fold economically pinned zero-width boxes (`hi == lo`, e.g. zero-lot ADV cap: `B-T05-P1-02`)!
    eff_frozen = fm | ((hi_c - lo_c) <= 1e-15)
    free = ~eff_frozen
    eff_fixed_w = np.where(fm, wl, lo_c)
    w_gp = np.where(eff_frozen, eff_fixed_w, wl).copy()
    fixed_gross = float(np.sum(np.abs(w_gp[eff_frozen])))
    rem_gross = max(float(spec.gross_cap) - fixed_gross, 0.0)
    fixed_net = float(np.sum(w_gp[eff_frozen]))
    target_net = -fixed_net if (spec.dollar_neutral and not spec.long_only) else 0.0

    def _eval_obj(w_vec: np.ndarray) -> float:
        dw = w_vec - wl
        ow_quad_c = (1.0 if int(spec.ow_impact_mode) == 2 else 0.5) * float(
            np.sum(lam_q * (dw * dw))
        )
        temp_32_c = (
            float(np.sum(eta_32_arr * np.power(np.abs(dw), 1.5)))
            if spec.temp_impact_r_ppb > 0
            else 0.0
        )
        return (
            float(np.dot(a_v, w_vec))
            - 0.5 * float(np.sum(d_eff * (w_vec * w_vec)))
            - float(np.dot(ipre, dw))
            - ow_quad_c
            - float(np.sum(hs_eff * np.abs(dw)))
            - temp_32_c
        )

    frozen_neg_res = (
        float(np.max(np.maximum(-w_gp[fm], 0.0))) if (spec.long_only and bool(np.any(fm))) else 0.0
    )
    if not bool(np.any(free)):
        gross_res_f = max(0.0, fixed_gross - float(spec.gross_cap))
        net_res_f = abs(fixed_net) if (spec.dollar_neutral and not spec.long_only) else 0.0
        return (
            w_gp,
            float(max(gross_res_f, net_res_f, frozen_neg_res)),
            float(_eval_obj(w_gp) - _eval_obj(wl)),
        )

    # Exact coupled (nu, mu) Hessian-weighted dual KKT solver (`[W4B-NEON-P0-01]` cured!):
    # Keeps heterogeneous `h_diag[i]`, half-spread deadzone `hs_eff[i]`, and `3/2` root
    # INSIDE the dual bisection so zero-alpha illiquid names NEVER leave their no-trade zone
    # and `net_edge >= 0` holds unconditionally whenever `w_live` is feasible!
    wl_f = wl[free]
    h_f = h_diag[free]
    g0_f = r_base[free] - h_f * wl_f
    hs_f = hs_eff[free]
    eta_f = eta_32_arr[free]
    b_32_f = 1.5 * eta_f
    lo_f = lo_c[free]
    hi_f = hi_c[free]
    has_32 = bool(spec.temp_impact_r_ppb > 0)

    def _solve_vec_tilt(tilt: float, b_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
        g = g0_f - tilt
        abs_g = np.abs(g)
        active = abs_g > hs_f
        a_net = np.where(active, abs_g - hs_f, 0.0)
        if has_32:
            disc = b_32_f * b_32_f + 4.0 * h_f * a_net
            den = b_32_f + np.sqrt(disc)
            u = np.where(active, (2.0 * a_net) / np.maximum(den, 1e-30), 0.0)
            dw_abs = u * u
        else:
            dw_abs = np.where(active, a_net / h_f, 0.0)
        w_unc = wl_f + np.where(active, np.sign(g) * dw_abs, 0.0)
        return np.clip(w_unc, b_lo, b_hi)

    def _lagrangian_1d(w_cand: np.ndarray, nu_v: float, mu_v: float) -> np.ndarray:
        dw = w_cand - wl_f
        abs_dw = np.abs(dw)
        val = (
            g0_f * dw
            - 0.5 * h_f * (dw * dw)
            - hs_f * abs_dw
            - nu_v * w_cand
            - mu_v * np.abs(w_cand)
        )
        if has_32:
            val = val - eta_f * np.power(abs_dw, 1.5)
        return val

    pos_lo = np.maximum(lo_f, 0.0)
    pos_hi = np.maximum(hi_f, 0.0)
    neg_lo = np.minimum(lo_f, 0.0)
    neg_hi = np.minimum(hi_f, 0.0)
    strictly_pos = lo_f >= 0.0
    strictly_neg = hi_f <= 0.0

    def _solve_free_given_nu_mu(nu_v: float, mu_v: float) -> np.ndarray:
        if spec.long_only:
            return _solve_vec_tilt(mu_v, lo_f, hi_f)
        if mu_v <= 0.0:
            return _solve_vec_tilt(nu_v, lo_f, hi_f)
        w_pos = _solve_vec_tilt(nu_v + mu_v, pos_lo, pos_hi)
        w_neg = _solve_vec_tilt(nu_v - mu_v, neg_lo, neg_hi)
        phi_pos = _lagrangian_1d(w_pos, nu_v, mu_v)
        phi_neg = _lagrangian_1d(w_neg, nu_v, mu_v)
        w_straddle = np.where(phi_pos >= phi_neg, w_pos, w_neg)
        return np.where(strictly_pos, w_pos, np.where(strictly_neg, w_neg, w_straddle))

    max_span = np.maximum(np.abs(hi_f - wl_f), np.abs(lo_f - wl_f))
    max_grad_bound = float(
        np.max(np.abs(g0_f) + h_f * max_span + hs_f + b_32_f * np.sqrt(max_span) + 1.0)
    )

    nu_star = 0.0
    mu_star = 0.0

    if spec.long_only:
        w0 = _solve_free_given_nu_mu(0.0, 0.0)
        if float(np.sum(w0)) <= rem_gross + 1e-12:
            wf_sol = w0
        elif float(np.sum(lo_f)) >= rem_gross:
            wf_sol = lo_f.copy()
        else:
            m_lo, m_hi = 0.0, 2.0 * max_grad_bound + 2.0
            while float(np.sum(_solve_free_given_nu_mu(0.0, m_hi))) > rem_gross and m_hi < 1e12:
                m_hi *= 2.0
            for _ in range(60):
                mid = 0.5 * (m_lo + m_hi)
                if float(np.sum(_solve_free_given_nu_mu(0.0, mid))) > rem_gross:
                    m_lo = mid
                else:
                    m_hi = mid
            mu_star = m_hi
            wf_sol = _solve_free_given_nu_mu(0.0, mu_star)
        w_gp[free] = wf_sol
        kkt_res = max(0.0, float(np.sum(np.abs(w_gp))) - float(spec.gross_cap), frozen_neg_res)
    else:

        def _solve_mu_on_box(mu_v: float, b_lo: np.ndarray, b_hi: np.ndarray) -> np.ndarray:
            if mu_v <= 0.0:
                return _solve_vec_tilt(0.0, b_lo, b_hi)
            p_lo = np.maximum(b_lo, 0.0)
            p_hi = np.maximum(b_hi, 0.0)
            n_lo = np.minimum(b_lo, 0.0)
            n_hi = np.minimum(b_hi, 0.0)
            w_p = _solve_vec_tilt(mu_v, p_lo, p_hi)
            w_n = _solve_vec_tilt(-mu_v, n_lo, n_hi)
            phi_p = _lagrangian_1d(w_p, 0.0, mu_v)
            phi_n = _lagrangian_1d(w_n, 0.0, mu_v)
            w_str = np.where(phi_p >= phi_n, w_p, w_n)
            return np.where(b_lo >= 0.0, w_p, np.where(b_hi <= 0.0, w_n, w_str))

        def _solve_infeasible_dn_cap_preserving() -> tuple[np.ndarray, float]:
            # Infeasible frozen/pinned neutrality (`B-T04-P0-01`/`B-T05-P1-02`): cap-safe!
            min_l1_base = np.clip(np.zeros_like(wl_f), lo_f, hi_f)
            eff_net = fixed_net + float(np.sum(min_l1_base))
            if eff_net > 1e-12:
                lo_nw = lo_f
                hi_nw = np.where(lo_f > 0.0, lo_f, np.minimum(hi_f, 0.0))
            elif eff_net < -1e-12:
                lo_nw = np.where(hi_f < 0.0, hi_f, np.maximum(lo_f, 0.0))
                hi_nw = hi_f
            else:
                lo_nw, hi_nw = lo_f, hi_f
            cand_nw = _solve_mu_on_box(0.0, lo_nw, hi_nw)
            if float(np.sum(np.abs(cand_nw))) > rem_gross + 1e-12:
                min_l1_w = np.clip(np.zeros_like(wl_f), lo_nw, hi_nw)
                if float(np.sum(np.abs(min_l1_w))) >= rem_gross:
                    cand_nw = min_l1_w
                else:
                    m_lo_nw, m_hi_nw = 0.0, 2.0 * max_grad_bound + 2.0
                    while (
                        float(np.sum(np.abs(_solve_mu_on_box(m_hi_nw, lo_nw, hi_nw)))) > rem_gross
                        and m_hi_nw < 1e12
                    ):
                        m_hi_nw *= 2.0
                    for _ in range(60):
                        mid_nw = 0.5 * (m_lo_nw + m_hi_nw)
                        c_nw = _solve_mu_on_box(mid_nw, lo_nw, hi_nw)
                        if float(np.sum(np.abs(c_nw))) > rem_gross:
                            m_lo_nw = mid_nw
                        else:
                            m_hi_nw = mid_nw
                    cand_nw = _solve_mu_on_box(m_hi_nw, lo_nw, hi_nw)
            return cand_nw, abs(float(np.sum(cand_nw)) - target_net)

        def _solve_nu_for_mu(mu_v: float) -> tuple[np.ndarray, float, float]:
            if not spec.dollar_neutral:
                cand = _solve_free_given_nu_mu(0.0, mu_v)
                return cand, 0.0, 0.0
            cand_zero = _solve_free_given_nu_mu(0.0, mu_v)
            res_zero = abs(float(np.sum(cand_zero)) - target_net)
            if res_zero <= 1e-12:
                return cand_zero, 0.0, res_zero
            n_lo = -(max_grad_bound + mu_v + 1.0)
            n_hi = max_grad_bound + mu_v + 1.0
            # Ensure bracket covers target_net if feasible within box bounds
            if float(np.sum(lo_f)) >= target_net:
                cand = lo_f.copy()
                return cand, n_hi, abs(float(np.sum(cand)) - target_net)
            if float(np.sum(hi_f)) <= target_net:
                cand = hi_f.copy()
                return cand, n_lo, abs(float(np.sum(cand)) - target_net)
            for _ in range(80):
                mid = 0.5 * (n_lo + n_hi)
                cand_m = _solve_free_given_nu_mu(mid, mu_v)
                s_m = float(np.sum(cand_m))
                if abs(s_m - target_net) <= 1e-12:
                    return cand_m, mid, abs(s_m - target_net)
                if s_m > target_net:
                    n_lo = mid
                else:
                    n_hi = mid
            nu_v = 0.5 * (n_lo + n_hi)
            cand = _solve_free_given_nu_mu(nu_v, mu_v)
            return cand, nu_v, abs(float(np.sum(cand)) - target_net)

        if spec.dollar_neutral and abs(target_net) > rem_gross + 1e-12:
            wf_sol, net_res = _solve_infeasible_dn_cap_preserving()
        else:
            cand0, nu0, net_res0 = _solve_nu_for_mu(0.0)
            if float(np.sum(np.abs(cand0))) <= rem_gross + 1e-12:
                wf_sol = cand0
                nu_star = nu0
                net_res = net_res0
            else:
                m_lo = 0.0
                m_hi = 2.0 * max_grad_bound + 2.0
                for _ in range(8):
                    cand_hi, _, _ = _solve_nu_for_mu(m_hi)
                    if float(np.sum(np.abs(cand_hi))) <= rem_gross + 1e-12:
                        break
                    m_hi *= 2.0
                for _ in range(56):
                    mid = 0.5 * (m_lo + m_hi)
                    cand_m, _, _ = _solve_nu_for_mu(mid)
                    if float(np.sum(np.abs(cand_m))) > rem_gross:
                        m_lo = mid
                    else:
                        m_hi = mid
                mu_star = m_hi
                wf_sol, nu_star, net_res = _solve_nu_for_mu(mu_star)
                if spec.dollar_neutral and float(np.sum(np.abs(wf_sol))) > rem_gross + 1e-9:
                    wf_sol, net_res = _solve_infeasible_dn_cap_preserving()
        w_gp[free] = wf_sol
        gross_res = max(0.0, float(np.sum(np.abs(w_gp))) - float(spec.gross_cap))
        kkt_res = max(net_res, gross_res)

    net_edge = _eval_obj(w_gp) - _eval_obj(wl)
    return w_gp, float(kkt_res), float(net_edge)


# ---------------------------------------------------------------------------
# 4. Per-Domain POMDP, Legal Action Projectors, & Independent 0-Femto Stepper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainDecisionViewV4B:
    """Strict causal `<= t` observation boundary (`0` next-open / halt / limit-queue lookahead!)."""

    domain: DomainCode
    day_int: int
    session_date: date
    session_id: int
    fm8_partition_ids: np.ndarray  # [N] int64
    prev_close_px_i64: np.ndarray  # [N] int64
    adv_usd_causal: np.ndarray  # [N] float64
    adv_micro_causal: np.ndarray  # [N] int64
    sigma_q32_causal: np.ndarray  # [N] int64
    half_spread_rel_causal: np.ndarray  # [N] float64
    lot_size_micro: np.ndarray  # [N] int64
    asof_tradable: np.ndarray  # [N] bool
    active_pit_mask: np.ndarray  # [N] bool
    live_qty_micro: np.ndarray  # [N] int64
    live_cash_femto: int
    live_nav_femto: int
    peak_nav_femto: int
    margin_headroom: float
    ow_perm_q32: np.ndarray  # [N] int64
    ow_trans_q32: np.ndarray  # [N] int64
    stale_age_sessions: np.ndarray  # [N] int64
    # US-specific causal state (<= t)
    us_portfolio_margin: bool = False
    us_ssr_until_session_id: np.ndarray | None = None  # [N] int64
    us_borrow_annual_bps: np.ndarray | None = None  # [N] float64
    us_locate_cap_micro: np.ndarray | None = None  # [N] int64 (<0 = unlimited)
    us_recall_pending_micro: np.ndarray | None = None  # [N] int64 (>=0)
    us_short_proceeds_femto: int = 0
    us_calendar_days_accrual: int = 1
    # CN-specific causal state (<= t)
    cn_locked_buy_today_micro: np.ndarray | None = None  # [N] int64 (>=0)
    cn_board_types: tuple[CNBoardType, ...] | None = None
    # CRYPTO-specific causal state (<= t)
    crypto_funding_rate_8h_ppb: np.ndarray | None = None  # [N] int64
    crypto_entry_px_i64: np.ndarray | None = None  # [N] int64
    crypto_leverage: float = 2.0
    crypto_vip_tier: int = 0
    crypto_bar_hours: int = 24  # 24 -> 365/yr, 8 -> 1095/yr
    # Execution clock interval `dt_eff` (shared across domains for F4 continuous-time head)
    dt_eff: float = 1.0
    max_allowed_day: int = DEV_END_DAY

    def __post_init__(self) -> None:
        dom = validate_domain(self.domain)
        day_i = _require_strict_int_scalar(self.day_int, "day_int")
        cap_d = _require_strict_int_scalar(self.max_allowed_day, "max_allowed_day")
        validate_epoch_days_sealed(
            np.array([day_i], dtype=np.int64),
            max_allowed_day=cap_d,
            forbid_reserve=True,
            label="decision_view_day",
        )
        _validate_session_date_matches_day_int(
            self.session_date, day_i, max_allowed_day=cap_d, label="decision_view"
        )
        sid = _require_strict_int_scalar(self.session_id, "session_id")
        px = validate_strict_int_array(self.prev_close_px_i64, name="prev_close_px_i64", ndim=1)
        n = int(px.shape[0])
        if bool(np.any(px <= 0)):
            raise ValueError("PREV_CLOSE_PX_MUST_BE_POSITIVE")
        fm8_pids, _ = validate_fm8_partition_ids(self.fm8_partition_ids, expected_n=n, domain=dom)
        adv_u = validate_strict_fp32_fp64_array(self.adv_usd_causal, name="adv_usd_causal", ndim=1)
        adv_m = validate_strict_int_array(self.adv_micro_causal, name="adv_micro_causal", ndim=1)
        sig_q = validate_strict_int_array(self.sigma_q32_causal, name="sigma_q32_causal", ndim=1)
        hs_r = validate_strict_fp32_fp64_array(
            self.half_spread_rel_causal, name="half_spread_rel_causal", ndim=1
        )
        lots = validate_strict_int_array(self.lot_size_micro, name="lot_size_micro", ndim=1)
        trad = validate_strict_bool_array(self.asof_tradable, name="asof_tradable", ndim=1)
        pit = validate_strict_bool_array(self.active_pit_mask, name="active_pit_mask", ndim=1)
        qty = validate_strict_int_array(self.live_qty_micro, name="live_qty_micro", ndim=1)
        owp = validate_strict_int_array(self.ow_perm_q32, name="ow_perm_q32", ndim=1)
        owt = validate_strict_int_array(self.ow_trans_q32, name="ow_trans_q32", ndim=1)
        stale = validate_strict_int_array(
            self.stale_age_sessions, name="stale_age_sessions", ndim=1
        )
        req_arrays = (
            ("fm8_partition_ids", fm8_pids),
            ("prev_close_px_i64", px),
            ("adv_usd_causal", adv_u),
            ("adv_micro_causal", adv_m),
            ("sigma_q32_causal", sig_q),
            ("half_spread_rel_causal", hs_r),
            ("lot_size_micro", lots),
            ("asof_tradable", trad),
            ("active_pit_mask", pit),
            ("live_qty_micro", qty),
            ("ow_perm_q32", owp),
            ("ow_trans_q32", owt),
            ("stale_age_sessions", stale),
        )
        for nm, arr in req_arrays:
            if arr.shape != (n,):
                raise ValueError(f"DECISION_VIEW_SHAPE_MISMATCH ({nm}): {arr.shape} != {(n,)}")
        if bool(np.any(adv_u <= 0.0)) or bool(np.any(adv_m <= 0)) or bool(np.any(lots <= 0)):
            raise ValueError("DECISION_VIEW_INVALID_ADV_OR_LOT")
        if bool(np.any(sig_q < 0)) or bool(np.any(hs_r < 0.0)) or bool(np.any(stale < 0)):
            raise ValueError("DECISION_VIEW_NEGATIVE_RISK_FIELD")
        lcash = _require_strict_bigint_scalar(self.live_cash_femto, "live_cash_femto")
        lnav = _require_strict_bigint_scalar(self.live_nav_femto, "live_nav_femto")
        pnav = _require_strict_bigint_scalar(self.peak_nav_femto, "peak_nav_femto")
        if lnav <= 0 or pnav <= 0:
            raise ValueError("DECISION_VIEW_NAV_MUST_BE_POSITIVE")
        lck_canon: np.ndarray | None = None
        if self.cn_locked_buy_today_micro is not None:
            lck_canon = validate_strict_int_array(
                self.cn_locked_buy_today_micro, name="cn_locked_buy_today_micro", ndim=1
            )
            if lck_canon.shape != (n,):
                raise ValueError("CN_T1_LOCKED_INVARIANT_BREACH")
        if dom == "CN":
            if bool(np.any(qty < 0)):
                raise ValueError("CN_LONG_ONLY_FORBIDS_NEGATIVE_QTY")
            if lck_canon is not None and (
                bool(np.any(lck_canon < 0)) or bool(np.any(lck_canon > qty))
            ):
                raise ValueError("CN_T1_LOCKED_INVARIANT_BREACH")
        if not isinstance(self.us_portfolio_margin, bool):
            raise TypeError("US_PORTFOLIO_MARGIN_MUST_BE_BOOL")
        usp = _require_strict_bigint_scalar(self.us_short_proceeds_femto, "us_short_proceeds_femto")
        if usp < 0:
            raise ValueError("US_SHORT_PROCEEDS_NEGATIVE")
        ucda = _require_strict_int_scalar(self.us_calendar_days_accrual, "us_calendar_days_accrual")
        if ucda < 0:
            raise ValueError("US_CALENDAR_DAYS_ACCRUAL_NEGATIVE")
        v_ssr: np.ndarray | None = None
        if self.us_ssr_until_session_id is not None:
            v_ssr = validate_strict_int_array(
                self.us_ssr_until_session_id, name="us_ssr_until_session_id", ndim=1
            )
            if v_ssr.shape != (n,):
                raise ValueError("US_SSR_SHAPE_MISMATCH")
        v_brw: np.ndarray | None = None
        if self.us_borrow_annual_bps is not None:
            v_brw = validate_strict_fp32_fp64_array(
                self.us_borrow_annual_bps, name="us_borrow_annual_bps", ndim=1
            )
            if v_brw.shape != (n,) or bool(np.any(v_brw < 0.0)):
                raise ValueError("US_BORROW_ANNUAL_BPS_INVALID")
        v_loc: np.ndarray | None = None
        if self.us_locate_cap_micro is not None:
            v_loc = validate_strict_int_array(
                self.us_locate_cap_micro, name="us_locate_cap_micro", ndim=1
            )
            if v_loc.shape != (n,):
                raise ValueError("US_LOCATE_CAP_SHAPE_MISMATCH")
        v_rec: np.ndarray | None = None
        if self.us_recall_pending_micro is not None:
            v_rec = validate_strict_int_array(
                self.us_recall_pending_micro, name="us_recall_pending_micro", ndim=1
            )
            if v_rec.shape != (n,) or bool(np.any(v_rec < 0)):
                raise ValueError("US_RECALL_INVALID")
        boards_canon: tuple[CNBoardType, ...] | None = None
        if self.cn_board_types is not None:
            if isinstance(self.cn_board_types, str | bytes) or not isinstance(
                self.cn_board_types, Sequence
            ):
                raise TypeError("CN_BOARD_TYPES_MUST_BE_SEQUENCE")
            if len(self.cn_board_types) != n or any(
                b not in _VALID_CN_BOARD_TYPES for b in self.cn_board_types
            ):
                raise ValueError("CN_BOARD_TYPES_INVALID")
            boards_canon = tuple(self.cn_board_types)
        v_fr: np.ndarray | None = None
        if self.crypto_funding_rate_8h_ppb is not None:
            v_fr = validate_strict_int_array(
                self.crypto_funding_rate_8h_ppb, name="crypto_funding_rate_8h_ppb", ndim=1
            )
            if v_fr.shape != (n,):
                raise ValueError("CRYPTO_FUNDING_8H_SHAPE_MISMATCH")
        v_ep: np.ndarray | None = None
        if self.crypto_entry_px_i64 is not None:
            v_ep = validate_strict_int_array(
                self.crypto_entry_px_i64, name="crypto_entry_px_i64", ndim=1
            )
            if v_ep.shape != (n,) or bool(np.any(v_ep <= 0)):
                raise ValueError("CRYPTO_ENTRY_PX_INVALID")
        clev = _require_strict_float_scalar(
            self.crypto_leverage, "crypto_leverage", lo=1.0, hi=125.0
        )
        cvip = _require_strict_int_scalar(self.crypto_vip_tier, "crypto_vip_tier")
        if cvip not in CRYPTO_VIP_FEES_BPS:
            raise ValueError(f"INVALID_CRYPTO_VIP_TIER: {cvip}")
        cbh = _require_strict_int_scalar(self.crypto_bar_hours, "crypto_bar_hours")
        if cbh <= 0 or (24 % cbh) != 0:
            raise ValueError(f"INVALID_CRYPTO_BAR_HOURS: {cbh}")
        mhead = _require_strict_float_scalar(self.margin_headroom, "margin_headroom", lo=0.0)
        dt_v = _require_strict_float_scalar(self.dt_eff, "dt_eff", lo=0.0, hi=30.0)

        # Write back canonical read-only arrays & scalars (`[W4B-R2-CARBON-P0-03]`)
        object.__setattr__(self, "day_int", day_i)
        object.__setattr__(self, "session_id", sid)
        object.__setattr__(self, "max_allowed_day", cap_d)
        object.__setattr__(self, "live_cash_femto", lcash)
        object.__setattr__(self, "live_nav_femto", lnav)
        object.__setattr__(self, "peak_nav_femto", pnav)
        object.__setattr__(self, "margin_headroom", mhead)
        object.__setattr__(self, "us_short_proceeds_femto", usp)
        object.__setattr__(self, "us_calendar_days_accrual", ucda)
        object.__setattr__(self, "crypto_leverage", clev)
        object.__setattr__(self, "crypto_vip_tier", cvip)
        object.__setattr__(self, "crypto_bar_hours", cbh)
        object.__setattr__(self, "dt_eff", dt_v)
        for nm, arr in req_arrays:
            object.__setattr__(self, nm, _freeze_ro(arr))
        for nm, opt_arr in (
            ("us_ssr_until_session_id", v_ssr),
            ("us_borrow_annual_bps", v_brw),
            ("us_locate_cap_micro", v_loc),
            ("us_recall_pending_micro", v_rec),
            ("cn_locked_buy_today_micro", lck_canon),
            ("crypto_funding_rate_8h_ppb", v_fr),
            ("crypto_entry_px_i64", v_ep),
        ):
            if opt_arr is not None:
                object.__setattr__(self, nm, _freeze_ro(opt_arr))
        if boards_canon is not None:
            object.__setattr__(self, "cn_board_types", boards_canon)


@dataclass(frozen=True)
class DomainExecutionViewV4B:
    """Strictly `t+1` execution realization (`NEVER` passed to policy or forecast heads!)."""

    domain: DomainCode
    exec_day_int: int
    session_date: date
    session_id: int
    open_px_i64: np.ndarray  # [N] int64
    close_px_i64: np.ndarray  # [N] int64
    low_px_i64: np.ndarray  # [N] int64 (for US SEC Rule 201 intraday -10% SSR)
    exec_open_halt_mask: np.ndarray  # [N] bool
    adv_micro_exec: np.ndarray  # [N] int64
    delist_recovery_px_i64: np.ndarray  # [N] int64 (0 = not delisted unless delist_mask True)
    delist_terminal_mask: np.ndarray  # [N] bool
    delist_shumway_tier: np.ndarray  # [N] int64 (0=explicit, 1=-30%, 2=-55%, 3=-100%)
    uptick_flag: np.ndarray  # [N] bool (US Rule 201 short fill gate when SSR active)
    cn_queue_fill_ratio_ppb: np.ndarray | None = None  # [N] int64 (0 = locked limit queue)
    cn_contra_depth_micro: np.ndarray | None = None  # [N] int64
    crypto_funding_rate_ppb: np.ndarray | None = None  # [N] int64 (settled at t+1 bar)
    crypto_is_maker_mask: np.ndarray | None = None  # [N] bool
    crypto_insurance_fund_femto: int = 0
    max_allowed_day: int = DEV_END_DAY
    high_px_i64: np.ndarray | None = None  # [N] int64 optional intrabar high for short P_liq

    def __post_init__(self) -> None:
        validate_domain(self.domain)
        exec_d = _require_strict_int_scalar(self.exec_day_int, "exec_day_int")
        cap_d = _require_strict_int_scalar(self.max_allowed_day, "max_allowed_day")
        validate_epoch_days_sealed(
            np.array([exec_d], dtype=np.int64),
            max_allowed_day=cap_d,
            forbid_reserve=True,
            label="execution_view_day",
        )
        _validate_session_date_matches_day_int(
            self.session_date, exec_d, max_allowed_day=cap_d, label="execution_view"
        )
        sid = _require_strict_int_scalar(self.session_id, "session_id")
        op = validate_strict_int_array(self.open_px_i64, name="open_px_i64", ndim=1)
        n = int(op.shape[0])
        if bool(np.any(op < 0)):
            raise ValueError("EXEC_VIEW_NEGATIVE_OPEN_PX")
        validated_ints: dict[str, np.ndarray] = {"open_px_i64": op}
        for nm, arr in (
            ("close_px_i64", self.close_px_i64),
            ("low_px_i64", self.low_px_i64),
            ("adv_micro_exec", self.adv_micro_exec),
            ("delist_recovery_px_i64", self.delist_recovery_px_i64),
            ("delist_shumway_tier", self.delist_shumway_tier),
        ):
            v = validate_strict_int_array(arr, name=nm, ndim=1)
            if v.shape != (n,):
                raise ValueError(f"EXEC_VIEW_SHAPE_MISMATCH ({nm})")
            validated_ints[nm] = v
        for nm in ("close_px_i64", "low_px_i64", "adv_micro_exec", "delist_recovery_px_i64"):
            if bool(np.any(validated_ints[nm] < 0)):
                raise ValueError(f"EXEC_VIEW_NEGATIVE_FIELD ({nm})")
        tiers = validated_ints["delist_shumway_tier"]
        if bool(np.any((tiers < SHUMWAY_EXPLICIT) | (tiers > SHUMWAY_MINUS_100))):
            raise ValueError("EXEC_VIEW_INVALID_SHUMWAY_TIER")
        validated_bools: dict[str, np.ndarray] = {}
        for nm, arr in (
            ("exec_open_halt_mask", self.exec_open_halt_mask),
            ("delist_terminal_mask", self.delist_terminal_mask),
            ("uptick_flag", self.uptick_flag),
        ):
            b = validate_strict_bool_array(arr, name=nm, ndim=1)
            if b.shape != (n,):
                raise ValueError(f"EXEC_VIEW_BOOL_SHAPE_MISMATCH ({nm})")
            validated_bools[nm] = b
        qfr: np.ndarray | None = None
        if self.cn_queue_fill_ratio_ppb is not None:
            qfr = validate_strict_int_array(
                self.cn_queue_fill_ratio_ppb, name="cn_queue_fill_ratio_ppb", ndim=1
            )
            if qfr.shape != (n,) or bool(np.any((qfr < 0) | (qfr > RATE_PPB_SCALE))):
                raise ValueError("CN_QUEUE_FILL_RATIO_INVALID")
        cdm: np.ndarray | None = None
        if self.cn_contra_depth_micro is not None:
            cdm = validate_strict_int_array(
                self.cn_contra_depth_micro, name="cn_contra_depth_micro", ndim=1
            )
            if cdm.shape != (n,) or bool(np.any(cdm < 0)):
                raise ValueError("CN_CONTRA_DEPTH_INVALID")
        cfr: np.ndarray | None = None
        if self.crypto_funding_rate_ppb is not None:
            cfr = validate_strict_int_array(
                self.crypto_funding_rate_ppb, name="crypto_funding_rate_ppb", ndim=1
            )
            if cfr.shape != (n,):
                raise ValueError("CRYPTO_FUNDING_RATE_SHAPE_MISMATCH")
        cmk: np.ndarray | None = None
        if self.crypto_is_maker_mask is not None:
            cmk = validate_strict_bool_array(
                self.crypto_is_maker_mask, name="crypto_is_maker_mask", ndim=1
            )
            if cmk.shape != (n,):
                raise ValueError("CRYPTO_IS_MAKER_SHAPE_MISMATCH")
        hpx: np.ndarray | None = None
        if self.high_px_i64 is not None:
            hpx = validate_strict_int_array(self.high_px_i64, name="high_px_i64", ndim=1)
            if hpx.shape != (n,) or bool(np.any(hpx < 0)):
                raise ValueError("EXEC_VIEW_INVALID_HIGH_PX")
        ins_f = _require_strict_bigint_scalar(
            self.crypto_insurance_fund_femto, "crypto_insurance_fund_femto"
        )
        if ins_f < 0:
            raise ValueError("CRYPTO_INSURANCE_FUND_NEGATIVE")
        object.__setattr__(self, "exec_day_int", exec_d)
        object.__setattr__(self, "session_id", sid)
        object.__setattr__(self, "max_allowed_day", cap_d)
        object.__setattr__(self, "crypto_insurance_fund_femto", ins_f)
        for nm, arr in validated_ints.items():
            object.__setattr__(self, nm, _freeze_ro(arr))
        for nm, arr in validated_bools.items():
            object.__setattr__(self, nm, _freeze_ro(arr))
        for nm, opt_arr in (
            ("cn_queue_fill_ratio_ppb", qfr),
            ("cn_contra_depth_micro", cdm),
            ("crypto_funding_rate_ppb", cfr),
            ("crypto_is_maker_mask", cmk),
            ("high_px_i64", hpx),
        ):
            if opt_arr is not None:
                object.__setattr__(self, nm, _freeze_ro(opt_arr))


# ---- Exact Jurisdictional Helper Functions (100% Reconciled With `exchange_laws.py`) ----


def cn_effective_board_limit_bps(board: CNBoardType, session_date: date) -> int | None:
    """PIT CN daily price limit in bps (`None` = unlimited IPO)."""
    if board == "ipo_unlimited":
        return None
    if board == "st":
        return 500
    if board == "star":
        return 2000 if session_date >= CN_STAR_LAUNCH_DATE else 1000
    if board == "chinext":
        return 2000 if session_date >= CN_CHINEXT_20PCT_DATE else 1000
    return 1000


def cn_causal_fen_limits_i64(
    prev_close_px_i64: int,
    board: CNBoardType,
    session_date: date,
) -> tuple[int, int]:
    """Exact `ROUND_HALF_UP` to the fen (`0.01 CNY = 10_000_000` in `1e-9` ticks)."""
    if prev_close_px_i64 <= 0:
        raise ValueError(f"INVALID_PREV_CLOSE: {prev_close_px_i64}")
    lim_bps = cn_effective_board_limit_bps(board, session_date)
    if lim_bps is None:
        return I64_MAX, 1
    fen_tick = 10_000_000  # 0.01 * 1e9

    def _rhu_fen(num: int, den: int) -> int:
        # Round (num / den) to nearest fen_tick with exact half-up
        q = (2 * num + den * fen_tick) // (2 * den * fen_tick)
        return max(fen_tick, q * fen_tick)

    upper = _rhu_fen(int(prev_close_px_i64) * (10_000 + lim_bps), 10_000)
    lower = _rhu_fen(int(prev_close_px_i64) * (10_000 - lim_bps), 10_000)
    return upper, lower


def cn_stamp_and_transfer_ppb(session_date: date) -> tuple[int, int, int]:
    """Return exact PIT `(buy_stamp_ppb, sell_stamp_ppb, transfer_ppb)`."""
    if session_date < date(2005, 1, 24):
        b_st, s_st = 2_000_000, 2_000_000
    elif session_date < date(2007, 5, 30):
        b_st, s_st = 1_000_000, 1_000_000
    elif session_date < date(2008, 4, 24):
        b_st, s_st = 3_000_000, 3_000_000
    elif session_date < date(2008, 9, 19):
        b_st, s_st = 1_000_000, 1_000_000
    elif session_date < CN_STAMP_CUT_DATE:
        b_st, s_st = 0, 1_000_000  # 10 bps sell-only pre-2023-08-28
    else:
        b_st, s_st = 0, 500_000  # 5 bps sell-only from 2023-08-28!
    tr_ppb = 10_000 if session_date >= CN_TRANSFER_CUT_DATE else 20_000
    return b_st, s_st, tr_ppb


def cn_board_lot_and_min_micro(board: CNBoardType) -> tuple[int, int]:
    """STAR: `lot=1`, `min=200` shares; Main/ChiNext/ST/IPO: `lot=100`, `min=0`."""
    if board == "star":
        return QTY_MICRO_SCALE, 200 * QTY_MICRO_SCALE
    return 100 * QTY_MICRO_SCALE, 0


def us_session_minutes(session_date: date) -> int:
    """390 regular minutes, 210 on the 52 verified NYSE 13:00 ET half-days."""
    return 210 if session_date.isoformat() in US_NYSE_HALF_DAYS_52 else 390


def us_check_ssr_trigger(prev_close_px_i64: int, intraday_low_px_i64: int) -> bool:
    """SEC Rule 201 intraday `-10%` circuit breaker (`low * 10 <= prev_close * 9`)."""
    if prev_close_px_i64 <= 0 or intraday_low_px_i64 <= 0:
        return False
    return int(intraday_low_px_i64) * 10 <= int(prev_close_px_i64) * 9


def solve_us_pm_3piece_kink_bisection(
    *,
    init_long_usd: float,
    init_short_usd: float,
    equity_usd: float,
    desired_signed_notional: np.ndarray,
    current_signed_notional: np.ndarray | None = None,
) -> np.ndarray:
    """Lock-3 3-Piece Portfolio-Margin (`15% net + 10% hedged`) `Q32` bisection (`P26` exact!).

    Cures both distressed-exit trapping (`[W4B-R2-CARBON-P0-01]`) and `P26` non-monotone PM:
      - Pass 1a (when `current_signed_notional` is given): unconditional per-asset position-closing
        slice strictly reducing `|cur_pos_i|` toward `0`, updating `(cur_l, cur_s)` before gating.
      - Pass 1b splits opposite-side opening basket at the exact net-flat kink
        `alpha_flat = min(1, |cur_l - cur_s| / D_opp)`.
      - Pass 2 runs 32-step `Q32` integer bisection on the strictly monotone expanding residual.
    """
    d_arr = validate_strict_fp32_fp64_array(
        desired_signed_notional, name="desired_notional", ndim=1
    )
    l0 = _require_strict_float_scalar(init_long_usd, "init_long_usd", lo=0.0)
    s0 = _require_strict_float_scalar(init_short_usd, "init_short_usd", lo=0.0)
    eq = _require_strict_float_scalar(equity_usd, "equity_usd")

    def _pm_req(l_v: float, s_v: float) -> float:
        return 0.15 * abs(l_v - s_v) + 0.10 * min(l_v, s_v)

    exec_d = np.zeros_like(d_arr)
    rem_d = d_arr.copy()
    cur_l, cur_s = l0, s0

    # Pass 1a: Unconditional position-closing slice reducing existing per-asset exposures toward 0
    if current_signed_notional is not None:
        cur_arr = validate_strict_fp32_fp64_array(
            current_signed_notional, name="current_signed_notional", ndim=1
        )
        if cur_arr.shape != d_arr.shape:
            raise ValueError("US_PM_CURRENT_NOTIONAL_SHAPE_MISMATCH")
        long_close = (cur_arr > 0.0) & (rem_d < 0.0)
        short_close = (cur_arr < 0.0) & (rem_d > 0.0)
        close_d = np.zeros_like(d_arr)
        close_d = np.where(long_close, np.maximum(rem_d, -cur_arr), close_d)
        close_d = np.where(short_close, np.minimum(rem_d, -cur_arr), close_d)
        closed_l = float(np.sum(-close_d[long_close]))
        closed_s = float(np.sum(close_d[short_close]))
        exec_d += close_d
        rem_d -= close_d
        cur_l = max(0.0, cur_l - closed_l)
        cur_s = max(0.0, cur_s - closed_s)

    # Pass 1b: Net-hedging kink slice toward L == S
    imbalance = cur_l - cur_s
    if abs(imbalance) > 1e-12:
        opp_mask = (rem_d < 0.0) if imbalance > 0.0 else (rem_d > 0.0)
        d_opp = float(np.sum(np.abs(rem_d[opp_mask])))
        if d_opp > 1e-12:
            alpha_flat = min(1.0, abs(imbalance) / d_opp)
            cand_l = cur_l + (alpha_flat * d_opp if imbalance < 0.0 else 0.0)
            cand_s = cur_s + (alpha_flat * d_opp if imbalance > 0.0 else 0.0)
            if _pm_req(cand_l, cand_s) <= eq + 1e-12:
                hedge_slice = np.where(opp_mask, alpha_flat * rem_d, 0.0)
                exec_d += hedge_slice
                rem_d -= hedge_slice
                cur_l, cur_s = cand_l, cand_s

    # Pass 2: Strictly monotone net- & gross-expanding 32-step Q32 bisection
    if _pm_req(cur_l, cur_s) > eq + 1e-12:
        return exec_d
    add_l = float(np.sum(np.maximum(rem_d, 0.0)))
    add_s = float(np.sum(np.maximum(-rem_d, 0.0)))
    if add_l + add_s <= 1e-12:
        return exec_d
    # Exact upper-endpoint fast path (`B-P1-03`): avoid 32-step miss at `frac == 1.0`!
    if _pm_req(cur_l + add_l, cur_s + add_s) <= eq + 1e-12:
        return exec_d + rem_d
    lo_q, hi_q = 0, Q32_ONE
    for _ in range(32):
        mid_q = (lo_q + hi_q + 1) // 2
        frac = float(mid_q) / float(Q32_ONE)
        if _pm_req(cur_l + frac * add_l, cur_s + frac * add_s) <= eq + 1e-12:
            lo_q = mid_q
        else:
            hi_q = mid_q - 1
    exec_d += (float(lo_q) / float(Q32_ONE)) * rem_d
    return exec_d


def crypto_maintenance_margin_rate(notional_usd: float) -> float:
    """5-tier Crypto perpetual MMR (`0.4% / 0.5% / 1.0% / 2.5% / 5.0%`)."""
    nv = _require_strict_float_scalar(notional_usd, "notional_usd", lo=0.0)
    for cap, mmr in CRYPTO_MMR_TIERS:
        if nv <= cap:
            return mmr
    return CRYPTO_MMR_TIERS[-1][1]


def _crypto_isolated_liq_bank_fractions(
    *,
    ep_f: Fraction,
    lev_f: Fraction,
    side: Literal[1, -1],
    notional_usd: float,
    fund_f: Fraction,
    cliq_f: Fraction,
) -> tuple[Fraction, Fraction, float]:
    """Exact rational `(P_liq, P_bank, mmr)` for isolated linear perps (`exchange_laws.py:715`)."""
    mmr = crypto_maintenance_margin_rate(notional_usd)
    mc_f = Fraction(str(mmr)) + cliq_f
    if side == 1:
        den_f = Fraction(1, 1) - mc_f
        if den_f <= 0:
            raise ValueError("NON_POSITIVE_LONG_LIQ_DENOM")
        p_bank = ep_f * (Fraction(1, 1) - Fraction(1, 1) / lev_f) + fund_f
        p_liq = p_bank / den_f
    elif side == -1:
        den_f = Fraction(1, 1) + mc_f
        p_bank = ep_f * (Fraction(1, 1) + Fraction(1, 1) / lev_f) - fund_f
        p_liq = p_bank / den_f
    else:
        raise ValueError(f"INVALID_CRYPTO_SIDE: {side}")
    return p_liq, p_bank, float(mmr)


def crypto_isolated_liq_and_bankruptcy_exact(
    *,
    entry_price: float,
    leverage: float,
    side: Literal[1, -1],
    notional_usd: float,
    funding_paid_per_unit: float = 0.0,
    c_liq: float = 0.005,
) -> tuple[float, float, float]:
    """Exact rational isolated linear perp `(P_liq, P_bank, mmr)` (`exchange_laws.py:715`)."""
    side_i = _require_strict_int_scalar(side, "side")
    if side_i not in (1, -1):
        raise ValueError(f"INVALID_CRYPTO_SIDE: {side_i}")
    ep_f = Fraction(str(_require_strict_float_scalar(entry_price, "entry_price", lo=1e-12)))
    lev_f = Fraction(str(_require_strict_float_scalar(leverage, "leverage", lo=1e-6)))
    fund_f = Fraction(str(_require_strict_float_scalar(funding_paid_per_unit, "funding_paid")))
    cliq_f = Fraction(str(_require_strict_float_scalar(c_liq, "c_liq", lo=0.0)))
    side_lit: Literal[1, -1] = 1 if side_i == 1 else -1
    p_liq, p_bank, mmr = _crypto_isolated_liq_bank_fractions(
        ep_f=ep_f,
        lev_f=lev_f,
        side=side_lit,
        notional_usd=notional_usd,
        fund_f=fund_f,
        cliq_f=cliq_f,
    )
    return float(p_liq), float(p_bank), float(mmr)


def domain_annualization_factor(domain: DomainCode, *, crypto_bar_hours: int = 24) -> float:
    """Exact annualization factor (`252` US, `242` CN, `365` daily / `1095` 8h CRYPTO)."""
    dom = validate_domain(domain)
    if dom == "CRYPTO":
        bh = _require_strict_int_scalar(crypto_bar_hours, "crypto_bar_hours")
        if bh <= 0 or (24 % bh) != 0:
            raise ValueError(f"INVALID_CRYPTO_BAR_HOURS: {bh}")
        return 365.0 * float(24 // bh)
    return float(DOMAIN_ANNUALIZATION_DAILY[dom])


def extract_domain_pomdp_features_6d(
    view: DomainDecisionViewV4B,
    *,
    alpha_t: np.ndarray,
    fp_down_t: np.ndarray,
) -> np.ndarray:
    """Extract strictly causal 6-D domain state `phi_d(t)` (`0-ULP` FM-8 isolated!)."""
    a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
    fpd = validate_strict_fp32_fp64_array(fp_down_t, name="fp_down_t", ndim=1)
    n = int(view.prev_close_px_i64.shape[0])
    if a_v.shape != (n,) or fpd.shape != (n,):
        raise ValueError("DOMAIN_FEATURE_SHAPE_MISMATCH")
    _, legal_m = validate_fm8_partition_ids(
        view.fm8_partition_ids, expected_n=n, domain=view.domain
    )
    active = legal_m & view.active_pit_mask
    px_usd = view.prev_close_px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
    nav_usd = float(view.live_nav_femto) / float(FEMTO_SCALE)
    w_live = np.where(
        active,
        (view.live_qty_micro.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / nav_usd,
        0.0,
    )
    gross = max(float(np.sum(np.abs(w_live))), 1e-6)
    abs_w = np.abs(w_live)
    out = np.zeros(6, dtype=np.float64)

    if view.domain == "US":
        l_sum = float(np.sum(np.maximum(w_live, 0.0)))
        s_sum = float(np.sum(np.maximum(-w_live, 0.0)))
        out[0] = abs(l_sum - s_sum) / max(l_sum + s_sum, 1e-6)
        if view.us_ssr_until_session_id is not None:
            ssr_m = active & (view.us_ssr_until_session_id >= int(view.session_id))
            short_intended = np.where(active & (a_v < 0.0), np.abs(a_v), 0.0)
            out[1] = float(np.sum(short_intended[ssr_m])) / max(float(np.sum(short_intended)), 1e-9)
        if view.us_borrow_annual_bps is not None:
            brw = validate_strict_fp32_fp64_array(
                view.us_borrow_annual_bps, name="us_borrow_annual_bps", ndim=1
            )
            short_w = np.maximum(-w_live, 0.0)
            out[2] = float(np.sum(short_w * brw)) / 360.0
        if view.us_recall_pending_micro is not None:
            rec = validate_strict_int_array(
                view.us_recall_pending_micro, name="us_recall_pending_micro", ndim=1
            )
            rec_usd = np.sum(
                np.where(active, (rec.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd, 0.0)
            )
            out[3] = float(rec_usd) / max(nav_usd, 1e-6)
        distress = np.where(active & (px_usd < 2.0), 1.0, 0.0)
        out[4] = float(np.sum(abs_w * (fpd + 0.25 * distress))) / gross
        out[5] = (float(us_session_minutes(view.session_date)) / 390.0) * (
            float(max(1, view.us_calendar_days_accrual)) / 3.0
        )
        return out

    if view.domain == "CN":
        if view.cn_locked_buy_today_micro is not None:
            lck = validate_strict_int_array(
                view.cn_locked_buy_today_micro, name="cn_locked_buy_today_micro", ndim=1
            )
            lck_usd = float(
                np.sum(
                    np.where(
                        active, (lck.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd, 0.0
                    )
                )
            )
            out[0] = lck_usd / max(nav_usd, 1e-6)
        boards = view.cn_board_types if view.cn_board_types is not None else ("main",) * n
        up_prox = 0.0
        dn_prox = 0.0
        b20_w = 0.0
        lot_drag_num = 0.0
        for i in range(n):
            if not active[i]:
                continue
            lim_bps = cn_effective_board_limit_bps(boards[i], view.session_date)
            if lim_bps is not None and lim_bps >= 2000:
                b20_w += float(abs_w[i])
            if lim_bps is not None:
                # Proximity of prior close to limit band scaled by daily causal vol
                sig_i = float(view.sigma_q32_causal[i]) / float(Q32_ONE)
                lim_f = float(lim_bps) / 10_000.0
                prox = min(1.0, sig_i / max(lim_f, 1e-4))
                if a_v[i] > 0.0:
                    up_prox += float(abs_w[i]) * prox
                else:
                    dn_prox += float(abs_w[i]) * prox
            lot_m, _ = cn_board_lot_and_min_micro(boards[i])
            lot_usd = (float(lot_m) / float(QTY_MICRO_SCALE)) * float(px_usd[i])
            lot_drag_num += min(1.0, lot_usd / max(0.01 * nav_usd, 1e-6))
        out[1] = up_prox / gross
        out[2] = dn_prox / gross
        _, sell_st_ppb, tr_ppb = cn_stamp_and_transfer_ppb(view.session_date)
        out[3] = float(sell_st_ppb + tr_ppb) / 100_000.0  # bps
        out[4] = lot_drag_num / max(float(np.sum(active)), 1.0)
        out[5] = b20_w / gross
        return out

    # CRYPTO (`24/7` perpetuals)
    sig_f = view.sigma_q32_causal.astype(np.float64) / float(Q32_ONE)
    if view.crypto_funding_rate_8h_ppb is not None:
        fr_ppb = validate_strict_int_array(
            view.crypto_funding_rate_8h_ppb, name="crypto_funding_rate_8h_ppb", ndim=1
        )
        fr_bps = fr_ppb.astype(np.float64) / 100_000.0
        out[0] = float(-np.sum(w_live * fr_bps))
        fr_abs = np.abs(fr_bps[active]) if bool(np.any(active)) else np.zeros(1, dtype=np.float64)
        out[5] = float(np.mean(fr_abs) / max(float(np.std(fr_abs)) + 1.0, 1.0))
    entry_px = (
        view.crypto_entry_px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
        if view.crypto_entry_px_i64 is not None
        else px_usd
    )
    min_buf = 10.0
    mmr_req_usd = 0.0
    for i in range(n):
        if not active[i] or abs(float(w_live[i])) <= 1e-9:
            continue
        not_usd = abs(float(w_live[i])) * nav_usd
        side_i: Literal[1, -1] = 1 if float(w_live[i]) > 0.0 else -1
        p_liq, _, mmr_i = crypto_isolated_liq_and_bankruptcy_exact(
            entry_price=max(float(entry_px[i]), 1e-6),
            leverage=max(float(view.crypto_leverage), 1.0),
            side=side_i,
            notional_usd=not_usd,
        )
        mmr_req_usd += mmr_i * not_usd
        # Signed distance in causal sigma units (`< 0` when already past P_liq!)
        signed_gap = float(side_i) * (float(px_usd[i]) - p_liq)
        dist_sig = signed_gap / max(float(px_usd[i]) * max(float(sig_f[i]), 1e-4), 1e-6)
        min_buf = min(min_buf, dist_sig)
    out[1] = float(max(-10.0, min(min_buf, 10.0)))
    out[2] = float(mmr_req_usd / max(nav_usd, 1e-6))
    _, taker_bps = CRYPTO_VIP_FEES_BPS.get(int(view.crypto_vip_tier), CRYPTO_VIP_FEES_BPS[0])
    cost_bps = (
        taker_bps + float(np.mean(view.half_spread_rel_causal[active])) * 10_000.0
        if bool(np.any(active))
        else taker_bps
    )
    edge_bps = float(np.mean(np.abs(a_v[active]))) * 10_000.0 if bool(np.any(active)) else 1.0
    out[3] = float(cost_bps / max(edge_bps, 0.5))
    out[4] = float(np.std(sig_f[active])) if bool(np.any(active)) else 0.0
    return out


def build_domain_legal_bounds_and_proposals(
    *,
    view: DomainDecisionViewV4B,
    alpha_t: np.ndarray,
    sigma_t: np.ndarray,
    epistemic_t: np.ndarray,
    fp_up_t: np.ndarray,
    fp_down_t: np.ndarray,
    spec: Wave4BExecutionSpec,
    epistemic_shrink_gate: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build domain-legal `A1+` weight/qty proposals (`0`-lot illiquid POV, `T+1`, SSR)."""
    a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
    s_v = validate_strict_fp32_fp64_array(sigma_t, name="sigma_t", ndim=1)
    e_v = validate_strict_fp32_fp64_array(epistemic_t, name="epistemic_t", ndim=1)
    fpu = validate_strict_fp32_fp64_array(fp_up_t, name="fp_up_t", ndim=1)
    fpd = validate_strict_fp32_fp64_array(fp_down_t, name="fp_down_t", ndim=1)
    n = int(view.prev_close_px_i64.shape[0])
    if not all(x.shape == (n,) for x in (a_v, s_v, e_v, fpu, fpd)):
        raise ValueError("PROPOSAL_INPUT_SHAPE_MISMATCH")
    if view.domain != spec.domain:
        raise Wave4BIntegrityError(f"DOMAIN_MISMATCH: view={view.domain} != spec={spec.domain}")
    _, legal_m = validate_fm8_partition_ids(
        view.fm8_partition_ids, expected_n=n, domain=view.domain
    )
    if epistemic_shrink_gate is not None:
        g_epi = validate_strict_fp32_fp64_array(
            epistemic_shrink_gate, name="epistemic_shrink_gate", ndim=1
        )
        if g_epi.shape != (n,) or bool(np.any(g_epi <= 0.0)) or bool(np.any(g_epi > 1.0 + 1e-12)):
            raise ValueError("EPISTEMIC_SHRINK_GATE_OUT_OF_0_1")
        a_eff = a_v * g_epi
    else:
        a_eff = a_v

    a_eff = np.where(legal_m, a_eff, 0.0)
    px_usd = view.prev_close_px_i64.astype(np.float64) / float(PRICE_TICK_SCALE)
    nav_usd = float(view.live_nav_femto) / float(FEMTO_SCALE)
    # Strict `0-ULP` FM-8 padding isolation (`B-T03-P0-05`): zero `~legal_m` BEFORE optimization!
    w_live = np.where(
        legal_m,
        (view.live_qty_micro.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / nav_usd,
        0.0,
    )

    # Exact `0`-lot-floor `5%` ADV POV cap (`#985 W4-RL-NEON-P0-01` cured!)
    max_part_micro = np.where(
        legal_m,
        compute_illiquid_pov_cap_micro(
            view.adv_micro_causal, view.lot_size_micro, pov_cap=spec.pov_cap
        ),
        0,
    ).astype(np.int64)
    max_dw_pov = np.where(
        legal_m,
        (max_part_micro.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / nav_usd,
        0.0,
    )
    frozen = (~legal_m) | (~view.asof_tradable)

    # Hard `[pov_lo, pov_hi]` outer envelope so drifted active positions NEVER breach 5% ADV POV!
    pov_lo = w_live - max_dw_pov
    pov_hi = w_live + max_dw_pov
    lo = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)
    max_w = float(spec.max_abs_weight)
    for i in range(n):
        if not legal_m[i]:
            lo[i] = 0.0
            hi[i] = 0.0
            continue
        wl_i = float(w_live[i])
        if wl_i < -max_w:
            # Active short drifted past `-max_w`: cover toward `-max_w` by AT MOST `max_dw_pov`!
            tgt = min(-max_w, float(pov_hi[i]))
            lo[i] = tgt
            hi[i] = tgt
        elif wl_i > max_w:
            # Active long drifted past `+max_w`: trim toward `+max_w` by AT MOST `max_dw_pov`!
            tgt = max(max_w, float(pov_lo[i]))
            lo[i] = tgt
            hi[i] = tgt
        else:
            lo[i] = max(-max_w, float(pov_lo[i]))
            hi[i] = min(max_w, float(pov_hi[i]))
    if spec.long_only or view.domain == "CN":
        lo = np.minimum(np.maximum(lo, 0.0), pov_hi)
        hi = np.maximum(hi, lo)
        if view.domain == "CN" and view.cn_locked_buy_today_micro is not None:
            lck = validate_strict_int_array(
                view.cn_locked_buy_today_micro, name="cn_locked_buy_today_micro", ndim=1
            )
            w_locked = np.where(
                legal_m,
                (lck.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd / nav_usd,
                0.0,
            )
            lo = np.minimum(np.maximum(lo, np.minimum(w_locked, w_live)), pov_hi)
            hi = np.maximum(hi, lo)
    if view.domain == "US":
        if view.us_ssr_until_session_id is not None:
            ssr_act = legal_m & (view.us_ssr_until_session_id >= int(view.session_id))
            lo = np.where(ssr_act, np.minimum(np.maximum(lo, np.minimum(w_live, 0.0)), pov_hi), lo)
            hi = np.maximum(hi, lo)
        if view.us_locate_cap_micro is not None:
            loc = validate_strict_int_array(
                view.us_locate_cap_micro, name="us_locate_cap_micro", ndim=1
            )
            for i in range(n):
                if legal_m[i] and int(loc[i]) >= 0:
                    max_add_short_w = (
                        (float(loc[i]) / float(QTY_MICRO_SCALE)) * float(px_usd[i]) / nav_usd
                    )
                    lo[i] = min(
                        float(pov_hi[i]),
                        max(float(lo[i]), min(float(w_live[i]), 0.0) - max_add_short_w),
                    )
                    hi[i] = max(float(hi[i]), float(lo[i]))
    cn_boards = (
        view.cn_board_types
        if (view.domain == "CN" and view.cn_board_types is not None)
        else ("main",) * n
    )
    # Inactive PIT exits & US short recalls derived ONCE in exact Python ints (`B-T03-P1-02`)!
    pit_exit = (~view.active_pit_mask) & (~frozen)
    w_mand = w_live.copy()
    mand_dq_exact = np.zeros(n, dtype=np.int64)
    mand_pin_mask = np.zeros(n, dtype=np.bool_)
    mand_floor_buy = np.zeros(n, dtype=np.int64)
    for i in range(n):
        if pit_exit[i]:
            q_i = int(view.live_qty_micro[i])
            cap_i = int(max_part_micro[i])
            step_m = min(abs(q_i), cap_i)
            if view.domain == "CN" and q_i > 0:
                lck_i = (
                    int(view.cn_locked_buy_today_micro[i])
                    if view.cn_locked_buy_today_micro is not None
                    else 0
                )
                sellable_i = max(0, q_i - lck_i)
                step_m = min(step_m, sellable_i)
                lot_m, min_m = cn_board_lot_and_min_micro(cn_boards[i])
                if step_m != q_i:
                    step_m = (step_m // lot_m) * lot_m
                    if step_m < min_m:
                        step_m = 0
            elif step_m != abs(q_i):
                lot_i = int(view.lot_size_micro[i])
                step_m = (step_m // lot_i) * lot_i
            dq_m = -step_m if q_i > 0 else (step_m if q_i < 0 else 0)
            mand_dq_exact[i] = dq_m
            mand_pin_mask[i] = True
            w_mand[i] = (
                (float(q_i + dq_m) / float(QTY_MICRO_SCALE)) * float(px_usd[i]) / nav_usd
                if (q_i + dq_m) != 0
                else 0.0
            )
            lo[i] = float(w_mand[i])
            hi[i] = float(w_mand[i])
    # US mandatory short recall Pass-1a buy-in (exact int floor + strongest target merge!)
    if view.domain == "US" and view.us_recall_pending_micro is not None:
        rec = validate_strict_int_array(
            view.us_recall_pending_micro, name="us_recall_pending_micro", ndim=1
        )
        for i in range(n):
            q_i = int(view.live_qty_micro[i])
            if not frozen[i] and int(rec[i]) > 0 and q_i < 0:
                lot_i = int(view.lot_size_micro[i])
                buy_in_m = min(int(rec[i]), int(max_part_micro[i]), abs(q_i))
                if buy_in_m != abs(q_i):
                    buy_in_m = (buy_in_m // lot_i) * lot_i
                mand_floor_buy[i] = buy_in_m
                if mand_pin_mask[i]:
                    mand_dq_exact[i] = max(int(mand_dq_exact[i]), buy_in_m)
                else:
                    mand_dq_exact[i] = buy_in_m
                w_rec_target = (
                    (float(q_i + buy_in_m) / float(QTY_MICRO_SCALE)) * float(px_usd[i]) / nav_usd
                    if (q_i + buy_in_m) != 0
                    else 0.0
                )
                w_mand[i] = max(float(w_mand[i]), w_rec_target)
                lo[i] = min(float(pov_hi[i]), max(float(lo[i]), float(w_mand[i])))
                hi[i] = max(float(hi[i]), float(lo[i]))

    # Final hard POV envelope invariant: `pov_lo <= lo <= hi <= pov_hi` (`0` on padding!)
    lo = np.where(legal_m, np.clip(lo, pov_lo, pov_hi), 0.0)
    hi = np.where(legal_m, np.clip(np.maximum(hi, lo), pov_lo, pov_hi), 0.0)
    w_mand = np.where(legal_m, w_mand, 0.0)
    ow_p_dom = np.where(legal_m, view.ow_perm_q32, 0)
    ow_t_dom = np.where(legal_m, view.ow_trans_q32, 0)
    i_pre = np.where(
        legal_m,
        compute_ow2_pretrade_overhang(
            prev_close_px_i64=view.prev_close_px_i64,
            adv_micro_causal=view.adv_micro_causal,
            sigma_q32_causal=view.sigma_q32_causal,
            ow_perm_q32=ow_p_dom,
            ow_trans_q32=ow_t_dom,
            ow_lam_perm_q32=spec.ow_lam_perm_q32,
            ow_lam_trans_q32=spec.ow_lam_trans_q32,
            ow_gamma_q32=spec.ow_gamma_q32,
            cost_mult=spec.cost_mult,
        ),
        0.0,
    )
    hs_dom = np.where(legal_m, view.half_spread_rel_causal, 0.0)
    sigma_phys = view.sigma_q32_causal.astype(np.float64) / float(Q32_ONE)
    adv_usd_phys = (view.adv_micro_causal.astype(np.float64) / float(QTY_MICRO_SCALE)) * px_usd
    w_gp, kkt_res, gp_net_edge = solve_ow2_repaired_gp_step_v4b(
        alpha=a_eff,
        sigma=s_v,
        sigma_impact=sigma_phys,
        w_live=w_live,
        adv_usd=adv_usd_phys,
        nav_usd=nav_usd,
        i_pre_overhang=i_pre,
        half_spread_rel=hs_dom,
        lo_bound=lo,
        hi_bound=hi,
        frozen_mask=frozen,
        spec=spec,
    )
    w_half, _ = project_weights_legal_exact(
        0.5 * (w_mand + w_gp),
        lo,
        hi,
        frozen,
        w_live,
        gross_cap=spec.gross_cap,
        dollar_neutral=spec.dollar_neutral,
        long_only=spec.long_only,
    )
    lo_r = np.clip(np.maximum(lo, np.minimum(w_mand, 0.0)), lo, hi)
    hi_r = np.clip(np.minimum(hi, np.maximum(w_mand, 0.0)), lo_r, hi)
    w_derisk, _ = project_weights_legal_exact(
        0.5 * w_mand,
        lo_r,
        hi_r,
        frozen,
        w_live,
        gross_cap=spec.gross_cap,
        dollar_neutral=spec.dollar_neutral,
        long_only=spec.long_only,
    )
    # US FINRA Rule 4210 Portfolio Margin 3-piece kink enforcement when `us_portfolio_margin=True`
    if view.domain == "US" and view.us_portfolio_margin:
        cur_signed_not = w_live * nav_usd
        init_l_usd = float(np.sum(np.maximum(cur_signed_not, 0.0)))
        init_s_usd = float(np.sum(np.maximum(-cur_signed_not, 0.0)))

        def _apply_us_pm(w_cand: np.ndarray) -> np.ndarray:
            des_not = np.where(frozen, 0.0, (w_cand - w_live) * nav_usd)
            exec_not = solve_us_pm_3piece_kink_bisection(
                init_long_usd=init_l_usd,
                init_short_usd=init_s_usd,
                equity_usd=nav_usd,
                desired_signed_notional=des_not,
                current_signed_notional=cur_signed_not,
            )
            w_adj = w_live + exec_not / nav_usd
            return np.where(frozen, w_live, np.clip(w_adj, lo, hi))

        w_gp = _apply_us_pm(w_gp)
        w_half = _apply_us_pm(w_half)
        w_derisk = _apply_us_pm(w_derisk)

    dom_6d = extract_domain_pomdp_features_6d(view, alpha_t=a_eff, fp_down_t=fpd)
    # Spec §1.5 L135: mandatory CRYPTO `a_R_derisk` override when buffer < 2.5 sigma or MMR > 0.65!
    crypto_derisk_override = bool(
        view.domain == "CRYPTO" and (float(dom_6d[1]) < 2.5 or float(dom_6d[2]) > 0.65)
    )

    # Private immutable snapshots for `weights_to_dq_fn` (`B-T03-P1-01`: immune to caller mutation!)
    lo_priv = _freeze_ro(lo.copy())
    hi_priv = _freeze_ro(hi.copy())
    frozen_priv = _freeze_ro(frozen.copy())
    w_live_priv = _freeze_ro(w_live.copy())
    max_part_priv = _freeze_ro(max_part_micro.copy())
    mand_dq_priv = _freeze_ro(mand_dq_exact.copy())
    mand_pin_priv = _freeze_ro(mand_pin_mask.copy())
    mand_floor_priv = _freeze_ro(mand_floor_buy.copy())
    px_i64_priv = _freeze_ro(view.prev_close_px_i64.copy())
    lq_priv = _freeze_ro(view.live_qty_micro.copy())
    legal_m_priv = _freeze_ro(legal_m.copy())
    lot_priv = _freeze_ro(view.lot_size_micro.copy())
    dn_active = bool(spec.dollar_neutral and not spec.long_only and view.domain != "CN")
    gross_cap_frac, _ = _canonical_gross_cap_fraction(spec.gross_cap, domain=view.domain)
    gross_cap_femto = (
        int(view.live_nav_femto) * gross_cap_frac.numerator
    ) // gross_cap_frac.denominator

    def _exact_gross_femto(dq_arr: np.ndarray) -> int:
        return sum(
            abs(int(lq_priv[i]) + int(dq_arr[i])) * int(px_i64_priv[i])
            for i in range(n)
            if legal_m_priv[i]
        )

    def _exact_net_femto(dq_arr: np.ndarray) -> int:
        return sum(
            (int(lq_priv[i]) + int(dq_arr[i])) * int(px_i64_priv[i])
            for i in range(n)
            if legal_m_priv[i]
        )

    def _long_only_violation_femto(dq_arr: np.ndarray) -> int:
        if not spec.long_only:
            return 0
        return sum(
            max(0, -(int(lq_priv[i]) + int(dq_arr[i]))) * int(px_i64_priv[i])
            for i in range(n)
            if legal_m_priv[i]
        )

    def _enforce_post_lot_gross_cap_on(dq_in: np.ndarray) -> np.ndarray:
        """Exact `O(N)` post-lot integer gross cap (`T04-P0-01`); preserves mandatory & closes!"""
        dq_c = dq_in.copy()
        post_gross = _exact_gross_femto(dq_c)
        if post_gross <= gross_cap_femto:
            return dq_c
        excess = post_gross - gross_cap_femto
        for i in range(n):
            if excess <= 0:
                break
            if not legal_m_priv[i] or frozen_priv[i] or mand_pin_priv[i]:
                continue
            px_i = int(px_i64_priv[i])
            if px_i <= 0:
                continue
            q_live_i = int(lq_priv[i])
            dq_i = int(dq_c[i])
            q_post_i = q_live_i + dq_i
            exp_mag = abs(q_post_i) - abs(q_live_i)
            if exp_mag <= 0:
                continue
            fl_i = int(mand_floor_priv[i])
            if view.domain == "CN":
                lot_i, min_i = cn_board_lot_and_min_micro(cn_boards[i])
            else:
                lot_i, min_i = int(lot_priv[i]), 0
            max_trim_q = abs(q_post_i) if (q_live_i != 0 and (q_live_i * q_post_i < 0)) else exp_mag
            if fl_i > 0 and q_post_i > 0:
                max_trim_q = min(max_trim_q, max(0, dq_i - fl_i))
            max_lots = max_trim_q // lot_i
            if max_lots <= 0:
                continue
            val_lot = lot_i * px_i
            take_lots = min(max_lots, (excess + val_lot - 1) // val_lot)
            trim_q = take_lots * lot_i
            new_dq_i = dq_i - trim_q if q_post_i > 0 else dq_i + trim_q
            if view.domain == "CN" and 0 < new_dq_i < min_i:
                new_dq_i = 0
            old_abs = abs(q_post_i)
            new_abs = abs(q_live_i + new_dq_i)
            dq_c[i] = new_dq_i
            excess -= (old_abs - new_abs) * px_i
        return dq_c

    def _weights_to_legal_dq_raw(w_target: np.ndarray) -> np.ndarray:
        w_t = validate_strict_fp32_fp64_array(w_target, name="w_target", ndim=1)
        if w_t.shape != (n,):
            raise ValueError(f"WEIGHTS_TO_DQ_SHAPE_MISMATCH: {w_t.shape} != {(n,)}")
        w_clipped = np.where(frozen_priv, w_live_priv, np.clip(w_t, lo_priv, hi_priv))
        dq_out = np.zeros(n, dtype=np.int64)
        for i in range(n):
            if frozen_priv[i]:
                continue
            if mand_pin_priv[i]:
                dq_out[i] = int(mand_dq_priv[i])
                continue
            q_live_i = int(lq_priv[i])
            if float(w_clipped[i]) == 0.0:
                req_dq_int = -q_live_i
            else:
                target_q_f = (float(w_clipped[i]) * nav_usd / float(px_usd[i])) * float(
                    QTY_MICRO_SCALE
                )
                target_q_int = (
                    int(math.floor(target_q_f))
                    if target_q_f >= float(q_live_i)
                    else int(math.ceil(target_q_f))
                )
                req_dq_int = target_q_int - q_live_i
            # Clamp to exact 5% ADV POV in pure Python integers (`B-T04-P1-01`: zero float loss!)
            cap_i = int(max_part_priv[i])
            if req_dq_int > cap_i:
                req_dq_int = cap_i
            elif req_dq_int < -cap_i:
                req_dq_int = -cap_i
            # CN T+1 sell-lock + board lot & STAR `min=200` parity with stepper (`gate_9 == 0`)
            if view.domain == "CN":
                lck_i = (
                    int(view.cn_locked_buy_today_micro[i])
                    if view.cn_locked_buy_today_micro is not None
                    else 0
                )
                sellable_i = max(0, int(view.live_qty_micro[i]) - lck_i)
                lot_m, min_m = cn_board_lot_and_min_micro(cn_boards[i])
                if req_dq_int > 0:
                    dq_int = (req_dq_int // lot_m) * lot_m
                    if dq_int < min_m:
                        dq_int = 0
                elif req_dq_int < 0:
                    sell_mag = min(-req_dq_int, sellable_i)
                    if sellable_i == q_live_i and sell_mag == q_live_i:
                        dq_int = -q_live_i
                    else:
                        dq_int = -((sell_mag // lot_m) * lot_m)
                        if (-dq_int) < min_m:
                            dq_int = 0
                else:
                    dq_int = 0
            else:
                lot_i = int(lot_priv[i])
                if req_dq_int >= 0:
                    dq_int = (req_dq_int // lot_i) * lot_i
                else:
                    dq_int = -(((-req_dq_int) // lot_i) * lot_i)
                fl_i = int(mand_floor_priv[i])
                if fl_i > 0 and dq_int < fl_i:
                    dq_int = fl_i
            dq_out[i] = dq_int
        return _enforce_post_lot_gross_cap_on(dq_out)

    def _apply_grouped_lots(
        dq_r: np.ndarray,
        entries: list[tuple[int, int, int]],
        count_needed: int,
        direction: int,
    ) -> None:
        rem = count_needed
        for pos_e, (idx_e, lot_e, max_k) in enumerate(entries):
            if rem <= 0:
                break
            if max_k <= 0:
                continue
            take = min(rem, max_k)
            dq_r[idx_e] = int(dq_r[idx_e]) + direction * take * lot_e
            entries[pos_e] = (idx_e, lot_e, max_k - take)
            rem -= take

    def _reduce_excess_gross_preserving_dn_on(
        dq_in: np.ndarray, base_gross: int | None = None
    ) -> np.ndarray:
        """Strictly `O(N)` gross reduction preserving DN (`T05-P1-01` paired & full unwind!)."""
        g_now = _exact_gross_femto(dq_in) if base_gross is None else base_gross
        if g_now <= gross_cap_femto:
            return dq_in
        excess = g_now - gross_cap_femto
        dq_r = dq_in.copy()
        if not dn_active:
            for i in range(n):
                if excess <= 0:
                    break
                if not legal_m_priv[i] or frozen_priv[i] or mand_pin_priv[i]:
                    continue
                px_i = int(px_i64_priv[i])
                if px_i <= 0:
                    continue
                q_live_i = int(lq_priv[i])
                dq_i = int(dq_r[i])
                q_post_i = q_live_i + dq_i
                if q_post_i == 0:
                    continue
                cap_i = int(max_part_priv[i])
                if view.domain == "CN":
                    lot_i, min_i = cn_board_lot_and_min_micro(cn_boards[i])
                    lck_i = (
                        int(view.cn_locked_buy_today_micro[i])
                        if view.cn_locked_buy_today_micro is not None
                        else 0
                    )
                    sellable_i = max(0, q_live_i - lck_i)
                    max_q = min(q_post_i, cap_i + dq_i, sellable_i + dq_i) if q_post_i > 0 else 0
                else:
                    lot_i, min_i = int(lot_priv[i]), 0
                    if q_post_i > 0:
                        max_q = min(q_post_i, cap_i + dq_i)
                        fl_i = int(mand_floor_priv[i])
                        if fl_i > 0:
                            max_q = min(max_q, max(0, dq_i - fl_i))
                    else:
                        max_q = min(-q_post_i, cap_i - dq_i)
                max_lots = max_q // lot_i
                if max_lots <= 0:
                    continue
                val_lot = lot_i * px_i
                take_lots = min(max_lots, (excess + val_lot - 1) // val_lot)
                red_q = take_lots * lot_i
                new_dq_i = dq_i - red_q if q_post_i > 0 else dq_i + red_q
                if view.domain == "CN" and 0 < (-new_dq_i) < min_i and (-new_dq_i) != q_live_i:
                    continue
                dq_r[i] = new_dq_i
                excess -= red_q * px_i
            return dq_r

        # Dollar-neutral: paired same-value & bounded LCM long+short reduction preserves `net==0`!
        pos_by_val: dict[int, list[tuple[int, int, int]]] = {}
        pos_cap: dict[int, int] = {}
        neg_by_val: dict[int, list[tuple[int, int, int]]] = {}
        neg_cap: dict[int, int] = {}
        full_red_moves: list[tuple[int, int]] = []
        for i in range(n):
            if not legal_m_priv[i] or frozen_priv[i] or mand_pin_priv[i]:
                continue
            px_i = int(px_i64_priv[i])
            if px_i <= 0:
                continue
            q_live_i = int(lq_priv[i])
            dq_i = int(dq_r[i])
            q_post_i = q_live_i + dq_i
            if q_post_i == 0:
                continue
            cap_i = int(max_part_priv[i])
            lot_i = int(lot_priv[i])
            val_i = lot_i * px_i
            if q_post_i > 0:
                max_q = min(q_post_i, cap_i + dq_i)
                fl_i = int(mand_floor_priv[i])
                if fl_i > 0:
                    max_q = min(max_q, max(0, dq_i - fl_i))
                max_lots = max_q // lot_i
                if max_lots > 0 and val_i > 0:
                    full_red_moves.append((i, -max_lots * lot_i))
                    if val_i not in pos_by_val:
                        pos_by_val[val_i] = [(i, lot_i, max_lots)]
                        pos_cap[val_i] = max_lots
                    else:
                        pos_by_val[val_i].append((i, lot_i, max_lots))
                        pos_cap[val_i] += max_lots
            else:
                max_q = min(-q_post_i, cap_i - dq_i)
                max_lots = max_q // lot_i
                if max_lots > 0 and val_i > 0:
                    full_red_moves.append((i, max_lots * lot_i))
                    if val_i not in neg_by_val:
                        neg_by_val[val_i] = [(i, lot_i, max_lots)]
                        neg_cap[val_i] = max_lots
                    else:
                        neg_by_val[val_i].append((i, lot_i, max_lots))
                        neg_cap[val_i] += max_lots

        for val_v, cap_p in pos_cap.items():
            if excess <= 0:
                break
            cap_n = neg_cap.get(val_v, 0)
            if cap_n <= 0:
                continue
            pair_val = 2 * val_v
            pairs = min(cap_p, cap_n, (excess + pair_val - 1) // pair_val)
            if pairs > 0:
                _apply_grouped_lots(dq_r, pos_by_val[val_v], pairs, -1)
                _apply_grouped_lots(dq_r, neg_by_val[val_v], pairs, 1)
                pos_cap[val_v] -= pairs
                neg_cap[val_v] -= pairs
                excess -= pairs * pair_val
        if excess <= 0:
            return dq_r

        # Bounded `16x16` distinct-step LCM neutral pairs (mismatched prices, zero `sorted()`!)
        pos_keys = [k for k, c in pos_cap.items() if c > 0][:16]
        neg_keys = [k for k, c in neg_cap.items() if c > 0][:16]
        for vp in pos_keys:
            if excess <= 0 or pos_cap[vp] <= 0:
                continue
            for vn in neg_keys:
                if excess <= 0 or pos_cap[vp] <= 0 or neg_cap[vn] <= 0:
                    continue
                g = math.gcd(vp, vn)
                kp_unit = vn // g
                kn_unit = vp // g
                max_units = min(pos_cap[vp] // kp_unit, neg_cap[vn] // kn_unit)
                if max_units <= 0:
                    continue
                unit_red = 2 * kp_unit * vp
                units = min(max_units, (excess + unit_red - 1) // unit_red)
                if units > 0:
                    _apply_grouped_lots(dq_r, pos_by_val[vp], units * kp_unit, -1)
                    _apply_grouped_lots(dq_r, neg_by_val[vn], units * kn_unit, 1)
                    pos_cap[vp] -= units * kp_unit
                    neg_cap[vn] -= units * kn_unit
                    excess -= units * unit_red
        if excess <= 0:
            return dq_r

        # Exact legal full unwind fallback (`O(N)`!)
        dq_full = dq_in.copy()
        for idx_m, delta_m in full_red_moves:
            dq_full[idx_m] = int(dq_full[idx_m]) + delta_m
        if _exact_net_femto(dq_full) == 0 and _exact_gross_femto(dq_full) <= gross_cap_femto:
            return dq_full
        return dq_r

    def _repair_derisk_post_lot_dn_on(
        dq_in: np.ndarray, dq_mand_ref: np.ndarray
    ) -> tuple[np.ndarray, bool, int]:
        """Strictly `O(N)` post-lot DN + gross repair on `a_R_derisk` (`B-T05-P1-01`)."""
        px_i64 = px_i64_priv
        lq = lq_priv
        dq_r = dq_in.copy()
        base_gross_r = _exact_gross_femto(dq_r)
        if not dn_active:
            if base_gross_r > gross_cap_femto:
                dq_r = _reduce_excess_gross_preserving_dn_on(dq_r, base_gross_r)
            return dq_r, True, int(_exact_net_femto(dq_r))

        net_f = _exact_net_femto(dq_r)
        if net_f == 0:
            if base_gross_r > gross_cap_femto:
                dq_r = _reduce_excess_gross_preserving_dn_on(dq_r, base_gross_r)
            return dq_r, True, 0

        # Collect eligible non-frozen, non-PIT-exit assets on offsetting & same sides (`O(N)`)
        step_dir = 1 if net_f < 0 else -1  # +1 covers shorts, -1 trims longs
        need = abs(net_f)
        elig_off: list[tuple[int, int, int, int]] = []  # (idx, lot, val, max_extra_lots)
        elig_same: list[tuple[int, int, int, int]] = []  # further reducing on same side
        rollback_same: list[tuple[int, int, int, int]] = []  # undo discretionary reduction
        for i in range(n):
            if frozen_priv[i] or pit_exit[i]:
                continue
            q_live_i = int(lq[i])
            if q_live_i == 0:
                continue
            lot_i = int(lot_priv[i])
            cap_i = int(max_part_priv[i])
            dq_cur = int(dq_r[i])
            dq_m_i = int(dq_mand_ref[i])
            val_i = lot_i * int(px_i64[i])
            max_dq_mag = min(cap_i, abs(q_live_i))
            if (step_dir == 1 and q_live_i < 0) or (step_dir == -1 and q_live_i > 0):
                cur_mag = dq_cur if step_dir == 1 else -dq_cur
                rem_q = max(0, max_dq_mag - cur_mag)
                max_lots = rem_q // lot_i
                if max_lots > 0 and val_i > 0:
                    elig_off.append((i, lot_i, val_i, max_lots))
            else:
                # Same side (`q_live_i` has sign `step_dir`): reducing moves `-step_dir`
                cur_red = -dq_cur if step_dir == 1 else dq_cur
                mand_red = -dq_m_i if step_dir == 1 else dq_m_i
                rem_red_lots = max(0, max_dq_mag - cur_red) // lot_i
                if rem_red_lots > 0 and val_i > 0:
                    elig_same.append((i, lot_i, val_i, rem_red_lots))
                rb_lots = max(0, cur_red - mand_red) // lot_i
                if rb_lots > 0 and val_i > 0:
                    rollback_same.append((i, lot_i, val_i, rb_lots))

        def _finish_neutral(dq_cand: np.ndarray, gross_after: int) -> tuple[np.ndarray, bool, int]:
            if gross_after > gross_cap_femto:
                dq_cand = _reduce_excess_gross_preserving_dn_on(dq_cand, gross_after)
            return dq_cand, True, 0

        # Pass 1 (`O(N)`): single-asset exact match on offsetting side (`k * val == need`)
        for idx_e, lot_e, val_e, max_k in elig_off:
            if (need % val_e) == 0:
                k_need = need // val_e
                if 1 <= k_need <= max_k:
                    dq_r[idx_e] = int(dq_r[idx_e]) + step_dir * k_need * lot_e
                    return _finish_neutral(dq_r, base_gross_r - need)

        # Pass 2 (`O(N)`): two-asset exact complement hash table (`val_a + val_b == need`)
        seen_val: dict[int, tuple[int, int]] = {}
        for idx_e, lot_e, val_e, _ in elig_off:
            comp = need - val_e
            if comp > 0 and comp in seen_val:
                j_e, lot_j = seen_val[comp]
                dq_r[j_e] = int(dq_r[j_e]) + step_dir * lot_j
                dq_r[idx_e] = int(dq_r[idx_e]) + step_dir * lot_e
                return _finish_neutral(dq_r, base_gross_r - need)
            if val_e not in seen_val:
                seen_val[val_e] = (idx_e, lot_e)

        # Pass 2b (`O(N)`): grouped-by-value exact single-value & 2-value Diophantine solver!
        by_val: dict[int, list[tuple[int, int, int]]] = {}
        cap_by_val: dict[int, int] = {}
        for idx_e, lot_e, val_e, max_k in elig_off:
            if val_e not in by_val:
                by_val[val_e] = [(idx_e, lot_e, max_k)]
                cap_by_val[val_e] = max_k
            else:
                by_val[val_e].append((idx_e, lot_e, max_k))
                cap_by_val[val_e] += max_k
        for val_e, tot_k in cap_by_val.items():
            if (need % val_e) == 0:
                k_need = need // val_e
                if 1 <= k_need <= tot_k:
                    _apply_grouped_lots(dq_r, by_val[val_e], k_need, step_dir)
                    return _finish_neutral(dq_r, base_gross_r - need)
        vals_u = list(cap_by_val.keys())[:64]
        for ui in range(len(vals_u)):
            va = vals_u[ui]
            ca_max = cap_by_val[va]
            for uj in range(ui + 1, len(vals_u)):
                vb = vals_u[uj]
                cb_max = cap_by_val[vb]
                g = math.gcd(va, vb)
                if (need % g) != 0:
                    continue
                a_p = va // g
                b_p = vb // g
                n_p = need // g
                ca0 = (n_p * pow(a_p, -1, b_p)) % b_p
                cb0 = (n_p - a_p * ca0) // b_p
                t_lo = max(-(ca0 // b_p), -((cb_max - cb0) // a_p))
                t_hi = min((ca_max - ca0) // b_p, cb0 // a_p)
                if t_lo <= t_hi:
                    ca_sol = ca0 + t_lo * b_p
                    cb_sol = cb0 - t_lo * a_p
                    if (
                        0 <= ca_sol <= ca_max
                        and 0 <= cb_sol <= cb_max
                        and ca_sol * va + cb_sol * vb == need
                    ):
                        _apply_grouped_lots(dq_r, by_val[va], ca_sol, step_dir)
                        _apply_grouped_lots(dq_r, by_val[vb], cb_sol, step_dir)
                        return _finish_neutral(dq_r, base_gross_r - need)

        # Pass 2c (`O(N)`): two-sided reducing exact match (`val_off - val_same == need`),
        # or `O(1)`-prechecked cap-safe rollback (`base_gross_r + need <= gross_cap_femto`!)
        same_by_val: dict[int, tuple[int, int]] = {}
        for idx_s, lot_s, val_s, _ in elig_same:
            if val_s not in same_by_val:
                same_by_val[val_s] = (idx_s, lot_s)
        for idx_e, lot_e, val_e, _ in elig_off:
            diff_v = val_e - need
            if diff_v > 0 and diff_v in same_by_val:
                j_s, lot_js = same_by_val[diff_v]
                dq_r[idx_e] = int(dq_r[idx_e]) + step_dir * lot_e
                dq_r[j_s] = int(dq_r[j_s]) - step_dir * lot_js
                return _finish_neutral(dq_r, base_gross_r - val_e - diff_v)
        if base_gross_r + need <= gross_cap_femto:
            for idx_rb, lot_rb, val_rb, max_rb in rollback_same:
                if (need % val_rb) == 0:
                    k_rb = need // val_rb
                    if 1 <= k_rb <= max_rb:
                        dq_r[idx_rb] = int(dq_r[idx_rb]) + step_dir * k_rb * lot_rb
                        return dq_r, True, 0

        # Pass 2d (`O(N)`): check full reducing unwind on all non-frozen non-PIT legs (flat == 0!)
        dq_full = dq_r.copy()
        for idx_e, lot_e, _, max_k in elig_off:
            dq_full[idx_e] = int(dq_full[idx_e]) + step_dir * max_k * lot_e
        for idx_s, lot_s, _, max_k in elig_same:
            dq_full[idx_s] = int(dq_full[idx_s]) - step_dir * max_k * lot_s
        if _exact_net_femto(dq_full) == 0 and _exact_gross_femto(dq_full) <= gross_cap_femto:
            return dq_full, True, 0

        # Pass 3 (`O(N)`): monotone greedy reduction without touching mandatory PIT exits
        red_gross_acc = 0
        for idx_e, lot_e, val_e, max_k in elig_off:
            if net_f == 0:
                break
            cur_need = abs(net_f)
            if (net_f < 0 and step_dir == 1) or (net_f > 0 and step_dir == -1):
                k_take = min(max_k, cur_need // val_e)
                if k_take == 0 and abs(cur_need - val_e) < cur_need:
                    k_take = 1
                if k_take > 0:
                    dq_r[idx_e] = int(dq_r[idx_e]) + step_dir * k_take * lot_e
                    net_f += step_dir * k_take * val_e
                    red_gross_acc += k_take * val_e

        final_net = _exact_net_femto(dq_r)
        if final_net == 0:
            return _finish_neutral(dq_r, base_gross_r - red_gross_acc)
        # Certified feasible fallback: if mandatory-only `dq_mand_ref` is neutral & within cap!
        if (
            _exact_net_femto(dq_mand_ref) == 0
            and _exact_gross_femto(dq_mand_ref) <= gross_cap_femto
        ):
            return dq_mand_ref.copy(), True, 0
        return dq_r, False, int(final_net)

    def _repair_arm_post_lot_dn_on(
        dq_raw: np.ndarray,
        dq_mand_ref: np.ndarray,
        dq_derisk_ref: np.ndarray,
        derisk_ok: bool,
    ) -> np.ndarray:
        """Strictly `O(N)` non-expanding DN + gross repair (`B-T05-P1-01`/`T05-P1-01`)."""
        base_gross_raw = _exact_gross_femto(dq_raw)
        if not dn_active:
            if base_gross_raw > gross_cap_femto:
                return _reduce_excess_gross_preserving_dn_on(dq_raw, base_gross_raw)
            return dq_raw
        net_now = _exact_net_femto(dq_raw)
        if net_now == 0:
            if base_gross_raw <= gross_cap_femto:
                return dq_raw
            return _reduce_excess_gross_preserving_dn_on(dq_raw, base_gross_raw)
        if np.array_equal(dq_raw, dq_mand_ref) and derisk_ok:
            return dq_derisk_ref.copy()
        # Trim post-lot positions strictly toward 0 on excess side (`O(1)` gross delta `-need`!)
        step_dir = 1 if net_now < 0 else -1
        need = abs(net_now)
        elig_trim: list[tuple[int, int, int, int]] = []
        for i in range(n):
            if not legal_m_priv[i] or frozen_priv[i] or mand_pin_priv[i]:
                continue
            px_i = int(px_i64_priv[i])
            if px_i <= 0:
                continue
            q_live_i = int(lq_priv[i])
            dq_i = int(dq_raw[i])
            q_post_i = q_live_i + dq_i
            cap_i = int(max_part_priv[i])
            lot_i = int(lot_priv[i])
            val_i = lot_i * px_i
            if step_dir == 1 and q_post_i < 0:
                max_q = min(-q_post_i, cap_i - dq_i)
            elif step_dir == -1 and q_post_i > 0:
                max_q = min(q_post_i, cap_i + dq_i)
                fl_i = int(mand_floor_priv[i])
                if fl_i > 0:
                    max_q = min(max_q, max(0, dq_i - fl_i))
            else:
                continue
            max_lots = max_q // lot_i
            if max_lots > 0 and val_i > 0:
                elig_trim.append((i, lot_i, val_i, max_lots))

        def _finalize_arm_neutral(dq_cand: np.ndarray) -> np.ndarray:
            g_after = base_gross_raw - need
            if g_after > gross_cap_femto:
                dq_cand = _reduce_excess_gross_preserving_dn_on(dq_cand, g_after)
            return dq_cand

        dq_c = dq_raw.copy()
        for idx_e, lot_e, val_e, max_k in elig_trim:
            if (need % val_e) == 0:
                k_need = need // val_e
                if 1 <= k_need <= max_k:
                    dq_c[idx_e] = int(dq_c[idx_e]) + step_dir * k_need * lot_e
                    return _finalize_arm_neutral(dq_c)
        seen_t: dict[int, tuple[int, int]] = {}
        for idx_e, lot_e, val_e, _ in elig_trim:
            comp = need - val_e
            if comp > 0 and comp in seen_t:
                j_e, lot_j = seen_t[comp]
                dq_c[j_e] = int(dq_c[j_e]) + step_dir * lot_j
                dq_c[idx_e] = int(dq_c[idx_e]) + step_dir * lot_e
                return _finalize_arm_neutral(dq_c)
            if val_e not in seen_t:
                seen_t[val_e] = (idx_e, lot_e)
        by_val_t: dict[int, list[tuple[int, int, int]]] = {}
        cap_t: dict[int, int] = {}
        for idx_e, lot_e, val_e, max_k in elig_trim:
            if val_e not in by_val_t:
                by_val_t[val_e] = [(idx_e, lot_e, max_k)]
                cap_t[val_e] = max_k
            else:
                by_val_t[val_e].append((idx_e, lot_e, max_k))
                cap_t[val_e] += max_k
        for val_e, tot_k in cap_t.items():
            if (need % val_e) == 0:
                k_need = need // val_e
                if 1 <= k_need <= tot_k:
                    _apply_grouped_lots(dq_c, by_val_t[val_e], k_need, step_dir)
                    return _finalize_arm_neutral(dq_c)
        vals_t = list(cap_t.keys())[:64]
        for ui in range(len(vals_t)):
            va = vals_t[ui]
            ca_max = cap_t[va]
            for uj in range(ui + 1, len(vals_t)):
                vb = vals_t[uj]
                cb_max = cap_t[vb]
                g = math.gcd(va, vb)
                if (need % g) != 0:
                    continue
                a_p, b_p, n_p = va // g, vb // g, need // g
                ca0 = (n_p * pow(a_p, -1, b_p)) % b_p
                cb0 = (n_p - a_p * ca0) // b_p
                t_lo = max(-(ca0 // b_p), -((cb_max - cb0) // a_p))
                t_hi = min((ca_max - ca0) // b_p, cb0 // a_p)
                if t_lo <= t_hi:
                    ca_sol = ca0 + t_lo * b_p
                    cb_sol = cb0 - t_lo * a_p
                    if (
                        0 <= ca_sol <= ca_max
                        and 0 <= cb_sol <= cb_max
                        and ca_sol * va + cb_sol * vb == need
                    ):
                        _apply_grouped_lots(dq_c, by_val_t[va], ca_sol, step_dir)
                        _apply_grouped_lots(dq_c, by_val_t[vb], cb_sol, step_dir)
                        return _finalize_arm_neutral(dq_c)
        return dq_raw

    def _arm_legality_ok(dq_arr: np.ndarray, *, is_derisk: bool = False) -> bool:
        """Exact `O(N)` per-asset frozen, PIT, POV, recall-floor, & de-risk direction check."""
        for i in range(n):
            if not legal_m_priv[i]:
                continue
            dq_i = int(dq_arr[i])
            if frozen_priv[i] and dq_i != 0:
                return False
            if mand_pin_priv[i] and dq_i != int(mand_dq_priv[i]):
                return False
            if abs(dq_i) > int(max_part_priv[i]):
                return False
            fl_i = int(mand_floor_priv[i])
            if fl_i > 0 and dq_i < fl_i:
                return False
            if is_derisk and not mand_pin_priv[i]:
                q_live_i = int(lq_priv[i])
                q_post_i = q_live_i + dq_i
                if abs(q_post_i) > abs(q_live_i) or (q_live_i * q_post_i < 0):
                    return False
        return True

    dq_mand_legal = mand_dq_exact.copy()
    dq_derisk_rep, dn_derisk_feasible, dn_derisk_res_femto = _repair_derisk_post_lot_dn_on(
        _weights_to_legal_dq_raw(w_derisk), dq_mand_legal
    )
    derisk_fully_feasible = bool(
        _exact_gross_femto(dq_derisk_rep) <= gross_cap_femto
        and (not dn_active or dn_derisk_feasible)
        and _long_only_violation_femto(dq_derisk_rep) == 0
        and _arm_legality_ok(dq_derisk_rep, is_derisk=True)
    )
    crypto_derisk_override_infeasible = bool(crypto_derisk_override and not derisk_fully_feasible)
    if crypto_derisk_override and derisk_fully_feasible:
        w_map: dict[ActionName, np.ndarray] = {
            "a_0_mand": w_derisk.copy(),
            "a_05_half": w_derisk.copy(),
            "a_1_gp": w_derisk.copy(),
            "a_R_derisk": w_derisk.copy(),
        }
        qty_map: dict[ActionName, np.ndarray] = {
            "a_0_mand": dq_derisk_rep.copy(),
            "a_05_half": dq_derisk_rep.copy(),
            "a_1_gp": dq_derisk_rep.copy(),
            "a_R_derisk": dq_derisk_rep.copy(),
        }
    else:
        w_map = {
            "a_0_mand": w_mand.copy(),
            "a_05_half": w_half.copy(),
            "a_1_gp": w_gp.copy(),
            "a_R_derisk": w_derisk.copy(),
        }
        dq_mand_rep = _repair_arm_post_lot_dn_on(
            dq_mand_legal, dq_mand_legal, dq_derisk_rep, derisk_fully_feasible
        )
        dq_half_rep = _repair_arm_post_lot_dn_on(
            _weights_to_legal_dq_raw(w_half),
            dq_mand_legal,
            dq_derisk_rep,
            derisk_fully_feasible,
        )
        dq_gp_rep = _repair_arm_post_lot_dn_on(
            _weights_to_legal_dq_raw(w_gp),
            dq_mand_legal,
            dq_derisk_rep,
            derisk_fully_feasible,
        )
        qty_map = {
            "a_0_mand": dq_mand_rep.copy(),
            "a_05_half": dq_half_rep.copy(),
            "a_1_gp": dq_gp_rep.copy(),
            "a_R_derisk": dq_derisk_rep.copy(),
        }

    # Private immutable snapshots for callback (`B-T06-P1-01`: immune to caller mutation!)
    dq_mand_priv = _freeze_ro(dq_mand_legal.copy())
    dq_derisk_priv = _freeze_ro(dq_derisk_rep.copy())
    mand_fully_feasible = bool(
        _exact_gross_femto(dq_mand_priv) <= gross_cap_femto
        and (not dn_active or _exact_net_femto(dq_mand_priv) == 0)
        and _long_only_violation_femto(dq_mand_priv) == 0
        and _arm_legality_ok(dq_mand_priv, is_derisk=False)
    )

    def _weights_to_legal_dq_public(w_target: np.ndarray) -> np.ndarray:
        """Public callback (`B-T05-P0-01`/`B-T06-P1-01`): immutable, override + feasibility."""
        dq_raw = _weights_to_legal_dq_raw(w_target)
        if crypto_derisk_override:
            if crypto_derisk_override_infeasible:
                raise Wave4BIntegrityError(
                    "CRYPTO_DERISK_OVERRIDE_INFEASIBLE: mandatory de-risk conflicts with "
                    f"DN/gross cap (net_residual_femto={dn_derisk_res_femto})"
                )
            return dq_derisk_priv.copy()
        dq_rep = _repair_arm_post_lot_dn_on(
            dq_raw, dq_mand_priv, dq_derisk_priv, derisk_fully_feasible
        )
        ok_rep = (
            _exact_gross_femto(dq_rep) <= gross_cap_femto
            and (not dn_active or _exact_net_femto(dq_rep) == 0)
            and _long_only_violation_femto(dq_rep) == 0
            and _arm_legality_ok(dq_rep, is_derisk=False)
        )
        if ok_rep:
            return dq_rep
        if mand_fully_feasible:
            return dq_mand_priv.copy()
        if derisk_fully_feasible:
            return dq_derisk_priv.copy()
        raise Wave4BIntegrityError(
            "WEIGHTS_TO_DQ_INFEASIBLE: no executable post-lot order satisfies gross/DN/long-only"
        )

    gross_femto_by_action: dict[ActionName, int] = {
        k: int(_exact_gross_femto(qty_map[k])) for k in CANONICAL_ACTIONS_A1_PLUS
    }
    net_residual_by_action: dict[ActionName, int] = {
        k: int(_exact_net_femto(qty_map[k])) for k in CANONICAL_ACTIONS_A1_PLUS
    }
    long_only_violation_femto_by_action: dict[ActionName, int] = {
        k: int(_long_only_violation_femto(qty_map[k])) for k in CANONICAL_ACTIONS_A1_PLUS
    }
    if crypto_derisk_override_infeasible:
        # Mandatory crypto de-risk conflicts with DN/gross cap -> ZERO normal feasible arms!
        feasible_actions: tuple[ActionName, ...] = ()
    else:
        feasible_actions = tuple(
            k
            for k in CANONICAL_ACTIONS_A1_PLUS
            if gross_femto_by_action[k] <= gross_cap_femto
            and (not dn_active or net_residual_by_action[k] == 0)
            and long_only_violation_femto_by_action[k] == 0
            and _arm_legality_ok(
                qty_map[k], is_derisk=(k == "a_R_derisk" or crypto_derisk_override)
            )
        )
    emergency_fallback_action: ActionName = "a_R_derisk" if crypto_derisk_override else "a_0_mand"

    # Base 6-D causal critic features (`0-ULP` FM-8 isolated from `pid == -1` padding!)
    e_trans_usd, _, _ = compute_ow2_energy_usd_and_femto(ow_p_dom, ow_t_dom)
    w_gp_dom = np.where(legal_m, w_gp, 0.0)
    w_live_dom = np.where(legal_m, w_live, 0.0)
    gross_gp = max(float(np.sum(np.abs(w_gp_dom))), 1e-6)
    epi_num = float(np.sum(np.abs(w_gp_dom) * e_v))
    edge_den = float(np.sum(np.abs(w_gp_dom) * np.abs(a_eff))) + 1e-4
    dd = max(0.0, 1.0 - float(view.live_nav_femto) / float(view.peak_nav_femto))
    adv_fp = float(np.sum(np.abs(w_gp_dom) * np.where(w_gp_dom >= 0.0, fpd, fpu))) / gross_gp
    base_6d = np.array(
        [
            gp_net_edge,
            e_trans_usd / max(nav_usd, 1e-6),
            epi_num / edge_den,
            float(np.sum(np.abs(w_gp_dom - w_live_dom))),
            dd + max(0.0, 1.0 - float(view.margin_headroom)),
            adv_fp,
        ],
        dtype=np.float64,
    )
    return {
        "weights_by_action": {k: v.copy() for k, v in w_map.items()},
        "qty_by_action": {k: v.copy() for k, v in qty_map.items()},
        "lo_bound": lo.copy(),
        "hi_bound": hi.copy(),
        "frozen_mask": frozen.copy(),
        "max_part_micro": max_part_micro.copy(),
        "i_pre_overhang": i_pre.copy(),
        "kkt_residual": kkt_res,
        "base_features_6d": base_6d,
        "domain_features_6d": dom_6d,
        "crypto_derisk_override_active": crypto_derisk_override,
        "crypto_derisk_override_infeasible": crypto_derisk_override_infeasible,
        "dn_derisk_feasible": dn_derisk_feasible,
        "dn_derisk_net_residual_femto": int(dn_derisk_res_femto),
        "gross_cap_femto": int(gross_cap_femto),
        "gross_femto_by_action": gross_femto_by_action,
        "net_residual_by_action": net_residual_by_action,
        "long_only_violation_femto_by_action": long_only_violation_femto_by_action,
        "feasible_actions": feasible_actions,
        "emergency_fallback_action": emergency_fallback_action,
        "weights_to_dq_fn": _weights_to_legal_dq_public,
    }


@dataclass
class DomainBranchStateV4B:
    """Exact integer multi-domain state for `0-femto` dual-ledger counterfactual rollouts."""

    domain: DomainCode
    cash_femto: int
    qty_micro: np.ndarray  # [N] int64
    prev_close_px_i64: np.ndarray  # [N] int64
    ow_perm_q32: np.ndarray  # [N] int64
    ow_trans_q32: np.ndarray  # [N] int64
    peak_nav_femto: int
    cn_locked_buy_today_micro: np.ndarray | None = None  # [N] int64
    us_ssr_until_session_id: np.ndarray | None = None  # [N] int64
    us_short_proceeds_femto: int = 0
    cumulative_fees_femto: int = 0
    cumulative_borrow_femto: int = 0
    cumulative_funding_femto: int = 0
    crypto_entry_px_i64: np.ndarray | None = None  # [N] int64 persisted entry basis
    crypto_cum_funding_femto: tuple[int, ...] | Sequence[int] | np.ndarray | None = None
    last_session_day_int: int | None = None
    daily_consumed_pov_micro: np.ndarray | None = None  # [N] int64 same-day consumed POV

    def __post_init__(self) -> None:
        validate_domain(self.domain)
        self.cash_femto = _require_strict_bigint_scalar(self.cash_femto, "cash_femto")
        if self.domain == "CN" and self.cash_femto < 0:
            raise ValueError("BRANCH_STATE_CN_NEGATIVE_CASH_FORBIDDEN")
        self.peak_nav_femto = _require_strict_bigint_scalar(self.peak_nav_femto, "peak_nav_femto")
        if self.peak_nav_femto <= 0:
            raise ValueError("BRANCH_STATE_PEAK_NAV_MUST_BE_POSITIVE")
        self.us_short_proceeds_femto = _require_strict_bigint_scalar(
            self.us_short_proceeds_femto, "us_short_proceeds_femto"
        )
        if self.us_short_proceeds_femto < 0:
            raise ValueError("BRANCH_STATE_US_SHORT_PROCEEDS_NEGATIVE")
        self.cumulative_fees_femto = _require_strict_bigint_scalar(
            self.cumulative_fees_femto, "cumulative_fees_femto"
        )
        self.cumulative_borrow_femto = _require_strict_bigint_scalar(
            self.cumulative_borrow_femto, "cumulative_borrow_femto"
        )
        self.cumulative_funding_femto = _require_strict_bigint_scalar(
            self.cumulative_funding_femto, "cumulative_funding_femto"
        )
        self.qty_micro = validate_strict_int_array(self.qty_micro, name="qty_micro", ndim=1)
        n = int(self.qty_micro.shape[0])
        self.prev_close_px_i64 = validate_strict_int_array(
            self.prev_close_px_i64, name="prev_close_px_i64", ndim=1
        )
        self.ow_perm_q32 = validate_strict_int_array(self.ow_perm_q32, name="ow_perm_q32", ndim=1)
        self.ow_trans_q32 = validate_strict_int_array(
            self.ow_trans_q32, name="ow_trans_q32", ndim=1
        )
        if not (
            self.prev_close_px_i64.shape == (n,)
            and self.ow_perm_q32.shape == (n,)
            and self.ow_trans_q32.shape == (n,)
        ):
            raise ValueError("BRANCH_STATE_SHAPE_MISMATCH")
        if bool(np.any(self.prev_close_px_i64 <= 0)):
            raise ValueError("BRANCH_STATE_PREV_CLOSE_MUST_BE_POSITIVE")
        if self.cn_locked_buy_today_micro is not None:
            self.cn_locked_buy_today_micro = validate_strict_int_array(
                self.cn_locked_buy_today_micro, name="cn_locked_buy_today_micro", ndim=1
            )
            if self.cn_locked_buy_today_micro.shape != (n,):
                raise ValueError("BRANCH_STATE_CN_LOCK_SHAPE_MISMATCH")
        if self.domain == "CN":
            if bool(np.any(self.qty_micro < 0)):
                raise ValueError("BRANCH_STATE_CN_LONG_ONLY_FORBIDS_NEGATIVE_QTY")
            if self.cn_locked_buy_today_micro is not None and (
                bool(np.any(self.cn_locked_buy_today_micro < 0))
                or bool(np.any(self.cn_locked_buy_today_micro > self.qty_micro))
            ):
                raise ValueError("BRANCH_STATE_CN_T1_LOCKED_INVARIANT_BREACH")
        if self.us_ssr_until_session_id is not None:
            self.us_ssr_until_session_id = validate_strict_int_array(
                self.us_ssr_until_session_id, name="us_ssr_until_session_id", ndim=1
            )
            if self.us_ssr_until_session_id.shape != (n,):
                raise ValueError("BRANCH_STATE_US_SSR_SHAPE_MISMATCH")
        if self.crypto_entry_px_i64 is not None:
            self.crypto_entry_px_i64 = validate_strict_int_array(
                self.crypto_entry_px_i64, name="crypto_entry_px_i64", ndim=1
            )
            if self.crypto_entry_px_i64.shape != (n,) or bool(np.any(self.crypto_entry_px_i64 < 0)):
                raise ValueError("BRANCH_STATE_CRYPTO_ENTRY_PX_INVALID")
        if self.crypto_cum_funding_femto is not None:
            raw_cf = self.crypto_cum_funding_femto
            if isinstance(raw_cf, np.ma.MaskedArray):
                raise Wave4BSealViolationError("MASKED_ARRAY_FORBIDDEN (crypto_cum_funding_femto)")
            if isinstance(raw_cf, np.ndarray):
                if raw_cf.ndim != 1 or not np.issubdtype(raw_cf.dtype, np.integer):
                    raise TypeError("BRANCH_STATE_CRYPTO_FUNDING_INT_REQUIRED")
                cf_tuple = tuple(int(v) for v in raw_cf.tolist())
            elif isinstance(raw_cf, str | bytes) or not isinstance(raw_cf, Sequence):
                raise TypeError("BRANCH_STATE_CRYPTO_FUNDING_SEQUENCE_REQUIRED")
            else:
                cf_tuple = tuple(
                    _require_strict_bigint_scalar(v, f"crypto_cum_funding_femto[{idx_c}]")
                    for idx_c, v in enumerate(raw_cf)
                )
            if len(cf_tuple) != n:
                raise ValueError("BRANCH_STATE_CRYPTO_FUNDING_SHAPE_MISMATCH")
            self.crypto_cum_funding_femto = cf_tuple
        if self.last_session_day_int is not None:
            ld_i = _require_strict_int_scalar(self.last_session_day_int, "last_session_day_int")
            validate_epoch_days_sealed(
                np.array([ld_i], dtype=np.int64),
                max_allowed_day=DEV_END_DAY,
                forbid_reserve=True,
                label="branch_state_last_session_day_int",
            )
            self.last_session_day_int = ld_i
        if self.daily_consumed_pov_micro is not None:
            self.daily_consumed_pov_micro = validate_strict_int_array(
                self.daily_consumed_pov_micro, name="daily_consumed_pov_micro", ndim=1
            )
            if self.daily_consumed_pov_micro.shape != (n,) or bool(
                np.any(self.daily_consumed_pov_micro < 0)
            ):
                raise ValueError("BRANCH_STATE_DAILY_POV_INVALID")

    def clone(self) -> DomainBranchStateV4B:
        return DomainBranchStateV4B(
            domain=self.domain,
            cash_femto=int(self.cash_femto),
            qty_micro=self.qty_micro.copy(),
            prev_close_px_i64=self.prev_close_px_i64.copy(),
            ow_perm_q32=self.ow_perm_q32.copy(),
            ow_trans_q32=self.ow_trans_q32.copy(),
            peak_nav_femto=int(self.peak_nav_femto),
            cn_locked_buy_today_micro=(
                self.cn_locked_buy_today_micro.copy()
                if self.cn_locked_buy_today_micro is not None
                else None
            ),
            us_ssr_until_session_id=(
                self.us_ssr_until_session_id.copy()
                if self.us_ssr_until_session_id is not None
                else None
            ),
            us_short_proceeds_femto=int(self.us_short_proceeds_femto),
            cumulative_fees_femto=int(self.cumulative_fees_femto),
            cumulative_borrow_femto=int(self.cumulative_borrow_femto),
            cumulative_funding_femto=int(self.cumulative_funding_femto),
            crypto_entry_px_i64=(
                self.crypto_entry_px_i64.copy() if self.crypto_entry_px_i64 is not None else None
            ),
            crypto_cum_funding_femto=(
                tuple(int(v) for v in self.crypto_cum_funding_femto)
                if self.crypto_cum_funding_femto is not None
                else None
            ),
            last_session_day_int=self.last_session_day_int,
            daily_consumed_pov_micro=(
                self.daily_consumed_pov_micro.copy()
                if self.daily_consumed_pov_micro is not None
                else None
            ),
        )


def verify_ow2_e1_gatheral_energy_v4b(
    hp: int,
    ht: int,
    zp: int,
    zt: int,
    q_i: int,
    ow_shift: int,
    *,
    asset_idx: int = 0,
) -> None:
    """Unconditional fail-closed `OW2` Gatheral `E1` energy check (`Lock 1.3` / `M4B-24`)."""
    old_e = int(hp) * int(hp) + int(ht) * int(ht)
    new_e = int(zp) * int(zp) + int(zt) * int(zt)
    ow_work_ticks = int(q_i) * int(ow_shift)
    if FEMTO_SCALE * (new_e - old_e) > 2 * ow_work_ticks * Q64_ONE:
        raise Wave4BIntegrityError(f"OW2_E1_ENERGY_VIOLATION at asset={asset_idx}")


def compute_dual_ledger_0femto_residual_v4b(
    *,
    cash_end_femto: int,
    qty_end_micro: np.ndarray,
    eff_close_px_i64: np.ndarray,
    nav_prev_femto: int,
    qty_prev_micro: np.ndarray,
    prev_close_px_i64: np.ndarray,
    exec_fill_to_close_pnl_femto: int,
    bar_fees_femto: int,
    bar_borrow_femto: int,
    bar_funding_femto: int,
    bar_delist_cash_femto: int,
    bar_liq_pnl_femto: int = 0,
    bar_ins_adl_femto: int = 0,
) -> tuple[int, int, int]:
    """Independent non-tautological Ledger A (state MTM) vs Ledger B (flow sum) (`M4B-12`)."""
    c_end = _require_strict_bigint_scalar(cash_end_femto, "cash_end_femto")
    n_prev = _require_strict_bigint_scalar(nav_prev_femto, "nav_prev_femto")
    f2c = _require_strict_bigint_scalar(
        exec_fill_to_close_pnl_femto, "exec_fill_to_close_pnl_femto"
    )
    b_fee = _require_strict_bigint_scalar(bar_fees_femto, "bar_fees_femto")
    b_brw = _require_strict_bigint_scalar(bar_borrow_femto, "bar_borrow_femto")
    b_fnd = _require_strict_bigint_scalar(bar_funding_femto, "bar_funding_femto")
    b_del = _require_strict_bigint_scalar(bar_delist_cash_femto, "bar_delist_cash_femto")
    b_liq = _require_strict_bigint_scalar(bar_liq_pnl_femto, "bar_liq_pnl_femto")
    b_ins = _require_strict_bigint_scalar(bar_ins_adl_femto, "bar_ins_adl_femto")
    q_end = validate_strict_int_array(qty_end_micro, name="qty_end_micro", ndim=1)
    c_px = validate_strict_int_array(eff_close_px_i64, name="eff_close_px_i64", ndim=1)
    q_prev = validate_strict_int_array(qty_prev_micro, name="qty_prev_micro", ndim=1)
    p_px = validate_strict_int_array(prev_close_px_i64, name="prev_close_px_i64", ndim=1)
    n = int(q_end.shape[0])
    if not (c_px.shape == (n,) and q_prev.shape == (n,) and p_px.shape == (n,)):
        raise ValueError("DUAL_LEDGER_SHAPE_MISMATCH")
    mtm_end = sum(int(q_end[i]) * int(c_px[i]) for i in range(n))
    nav_ledger_a = c_end + mtm_end

    hold_mtm_pnl = sum(int(q_prev[i]) * (int(c_px[i]) - int(p_px[i])) for i in range(n))
    nav_ledger_b = n_prev + hold_mtm_pnl + f2c - b_fee - b_brw - b_fnd + b_del + b_liq + b_ins
    return nav_ledger_a, nav_ledger_b, nav_ledger_a - nav_ledger_b


def step_domain_branch_0femto_v4b(
    state: DomainBranchStateV4B,
    order_dq_micro: np.ndarray,
    exec_view: DomainExecutionViewV4B,
    *,
    half_spread_rel: np.ndarray,
    sigma_q32: np.ndarray,
    lot_size_micro: np.ndarray,
    spec: Wave4BExecutionSpec,
    cn_board_types: tuple[CNBoardType, ...] | None = None,
    us_borrow_annual_bps: np.ndarray | None = None,
    us_calendar_days_accrual: int = 1,
    us_portfolio_margin: bool = False,
    us_recall_pending_micro: np.ndarray | None = None,
    us_locate_cap_micro: np.ndarray | None = None,
    crypto_vip_tier: int = 0,
    crypto_entry_px_i64: np.ndarray | None = None,
    crypto_leverage: float | None = None,
    fee_ppb: int = 500_000,
    is_new_session_day: bool = False,
) -> dict[str, Any]:
    """Exact `0-femto` multi-domain stepper with INDEPENDENT dual-ledger check (`#1045/#1049`)."""
    if state.domain != exec_view.domain or state.domain != spec.domain:
        raise Wave4BIntegrityError("STEP_DOMAIN_MISMATCH")
    if not isinstance(us_portfolio_margin, bool) or not isinstance(is_new_session_day, bool):
        raise TypeError("STEP_BOOL_FLAG_REQUIRED")
    fee_ppb_i = _require_strict_int_scalar(fee_ppb, "fee_ppb")
    if fee_ppb_i < 0:
        raise ValueError(f"NEGATIVE_FEE_PPB_FORBIDDEN: {fee_ppb_i}")
    if fee_ppb_i > 100_000_000:
        raise ValueError(f"EXCESSIVE_FEE_PPB_FORBIDDEN: {fee_ppb_i} > 100_000_000")
    accrual_days_i = _require_strict_int_scalar(
        us_calendar_days_accrual, "us_calendar_days_accrual"
    )
    if accrual_days_i < 0:
        raise ValueError(f"NEGATIVE_ACCRUAL_DAYS_FORBIDDEN: {accrual_days_i}")
    vip_tier_i = _require_strict_int_scalar(crypto_vip_tier, "crypto_vip_tier")
    if vip_tier_i not in CRYPTO_VIP_FEES_BPS:
        raise ValueError(f"INVALID_CRYPTO_VIP_TIER: {vip_tier_i}")
    if crypto_leverage is not None:
        _require_strict_float_scalar(crypto_leverage, "crypto_leverage", lo=1.0, hi=125.0)

    st = state.clone()
    dq_req = validate_strict_int_array(order_dq_micro, name="order_dq_micro", ndim=1)
    hs = validate_strict_fp32_fp64_array(half_spread_rel, name="half_spread_rel", ndim=1)
    sig = validate_strict_int_array(sigma_q32, name="sigma_q32", ndim=1)
    lots = validate_strict_int_array(lot_size_micro, name="lot_size_micro", ndim=1)
    n = int(dq_req.shape[0])
    if not (
        st.qty_micro.shape == (n,)
        and hs.shape == (n,)
        and sig.shape == (n,)
        and lots.shape == (n,)
        and exec_view.open_px_i64.shape == (n,)
    ):
        raise ValueError("STEP_BRANCH_SHAPE_MISMATCH")
    if bool(np.any(hs < 0.0)) or bool(np.any(sig < 0)) or bool(np.any(lots <= 0)):
        raise ValueError("STEP_INVALID_COST_OR_LOT")

    brw_arr: np.ndarray | None = None
    if us_borrow_annual_bps is not None:
        brw_arr = validate_strict_fp32_fp64_array(
            us_borrow_annual_bps, name="us_borrow_annual_bps", ndim=1
        )
        if brw_arr.shape != (n,) or bool(np.any(brw_arr < 0.0)):
            raise ValueError("INVALID_US_BORROW_ANNUAL_BPS")
    rec_arr: np.ndarray | None = None
    if us_recall_pending_micro is not None:
        rec_arr = validate_strict_int_array(
            us_recall_pending_micro, name="us_recall_pending_micro", ndim=1
        )
        if rec_arr.shape != (n,) or bool(np.any(rec_arr < 0)):
            raise ValueError("INVALID_US_RECALL_PENDING")
    loc_arr: np.ndarray | None = None
    if us_locate_cap_micro is not None:
        loc_arr = validate_strict_int_array(us_locate_cap_micro, name="us_locate_cap_micro", ndim=1)
        if loc_arr.shape != (n,):
            raise ValueError("INVALID_US_LOCATE_CAP")
    cr_ep_arr: np.ndarray | None = None
    if crypto_entry_px_i64 is not None:
        cr_ep_arr = validate_strict_int_array(
            crypto_entry_px_i64, name="crypto_entry_px_i64", ndim=1
        )
        if cr_ep_arr.shape != (n,) or bool(np.any(cr_ep_arr <= 0)):
            raise ValueError("INVALID_CRYPTO_ENTRY_PX")
    if cn_board_types is not None:
        if isinstance(cn_board_types, str | bytes) or len(cn_board_types) != n:
            raise ValueError("INVALID_CN_BOARD_TYPES")
        if any(b not in _VALID_CN_BOARD_TYPES for b in cn_board_types):
            raise ValueError("UNKNOWN_CN_BOARD_TYPE")
        boards: tuple[CNBoardType, ...] = tuple(cn_board_types)
    else:
        boards = ("main",) * n

    # Pre-step Ledger B baseline NAV_prev & carry-forward mark for halted bars (`close_px == 0`)!
    prev_px_snap = st.prev_close_px_i64.copy()
    nav_prev = int(st.cash_femto) + sum(
        int(st.qty_micro[i]) * int(prev_px_snap[i]) for i in range(n)
    )
    gross_prev_femto = sum(abs(int(st.qty_micro[i])) * int(prev_px_snap[i]) for i in range(n))
    qty_prev = st.qty_micro.copy()

    eff_close_px = np.empty(n, dtype=np.int64)
    for i in range(n):
        cl_raw = int(exec_view.close_px_i64[i])
        eff_close_px[i] = cl_raw if cl_raw > 0 else int(prev_px_snap[i])

    # Chronology, CN T+1 lock reset, & persisted daily POV budget (`B-T03-P0-03`!)
    if st.last_session_day_int is not None and int(exec_view.exec_day_int) < int(
        st.last_session_day_int
    ):
        raise Wave4BCausalViolationError(
            f"NON_MONOTONIC_EXEC_DAY: {exec_view.exec_day_int} < {st.last_session_day_int}"
        )
    verified_new_calendar_day = st.last_session_day_int is not None and int(
        exec_view.exec_day_int
    ) > int(st.last_session_day_int)
    if st.domain == "CN":
        if st.cn_locked_buy_today_micro is None:
            st.cn_locked_buy_today_micro = np.zeros(n, dtype=np.int64)
        if is_new_session_day and verified_new_calendar_day:
            st.cn_locked_buy_today_micro[:] = 0
    if verified_new_calendar_day or st.daily_consumed_pov_micro is None:
        consumed_pov_today: list[int] = [0] * n
    else:
        consumed_pov_today = [int(v) for v in st.daily_consumed_pov_micro.tolist()]

    # Single OW2 decay owner (`Lock 1.3`)
    for i in range(n):
        st.ow_trans_q32[i] = trunc0_div_int(
            int(st.ow_trans_q32[i]) * int(spec.ow_gamma_q32), Q32_ONE
        )

    max_part_exec = compute_illiquid_pov_cap_micro(
        exec_view.adv_micro_exec, lots, pov_cap=spec.pov_cap
    )
    rem_part_exec: list[int] = [
        max(0, int(max_part_exec[i]) - consumed_pov_today[i]) for i in range(n)
    ]
    den_fb = FEMTO_SCALE * Q32_ONE
    lam_p, lam_t = _effective_ow2_lambdas_q32(spec)

    cash = int(st.cash_femto)
    bar_fees_femto = 0
    bar_liq_fee_femto = 0
    bar_borrow_femto = 0
    bar_funding_femto = 0
    bar_delist_cash_femto = 0
    bar_liq_pnl_femto = 0
    bar_ins_adl_femto = 0
    bar_ins_draw_femto = 0
    bar_adl_haircut_femto = 0
    exec_fill_to_close_pnl_femto = 0
    gross_notional_femto = 0
    exec_dq_arr = np.zeros(n, dtype=np.int64)
    fill_raw_px = np.zeros(n, dtype=np.int64)
    liquidated_mask = np.zeros(n, dtype=np.bool_)
    bankruptcy_breached_mask = np.zeros(n, dtype=np.bool_)
    bankruptcy_settled_mask = np.zeros(n, dtype=np.bool_)
    blocked_reasons: list[str] = ["OK"] * n

    def _quote_trade_cost(
        i_idx: int, q_cand: int, op_i: int, adv_m_i: int, sig_i: int, hp_i: int, ht_i: int
    ) -> tuple[int, int, int, int, int, int]:
        buy_c = q_cand > 0
        ap_c = compute_ow2_alpha_q64_exact(op_i, adv_m_i, sig_i, lam_p)
        at_c = compute_ow2_alpha_q64_exact(op_i, adv_m_i, sig_i, lam_t)
        pq_c = op_i * q_cand
        vp_c = hp_i * den_fb + ap_c * pq_c
        vt_c = ht_i * den_fb + at_c * pq_c
        zp_c = trunc0_div_int(vp_c, den_fb)
        zt_c = trunc0_div_int(vt_c, den_fb)
        ep_c = _adverse_div_int(vp_c, den_fb, buy=buy_c)
        et_c = _adverse_div_int(vt_c, den_fb, buy=buy_c)
        ow_sh = _adverse_div_int(op_i * (ap_c * ep_c + at_c * et_c), Q96_ONE, buy=buy_c)
        verify_ow2_e1_gatheral_energy_v4b(hp_i, ht_i, zp_c, zt_c, q_cand, ow_sh, asset_idx=i_idx)
        # Exact rational adverse spread ceiling (`B-P1-07`: zero binary-float +1 tick error!)
        hs_frac = Fraction(str(float(hs[i_idx]))) * Fraction(str(float(spec.cost_mult)))
        sp_num = op_i * hs_frac.numerator
        sp_den = hs_frac.denominator
        sp_t = (sp_num + sp_den - 1) // sp_den if sp_num > 0 else 0
        raw_px = op_i + ow_sh + (sp_t if buy_c else -sp_t)
        if raw_px <= 0:
            raise Wave4BIntegrityError(
                f"ADVERSE_EXEC_PRICE_NON_POSITIVE at asset={i_idx}: px={raw_px}"
            )
        tmp_f = compute_temp_impact_3_2_delta_femto(
            op_i,
            round(float(spec.temp_impact_r_ppb) * float(spec.cost_mult)),
            adv_m_i,
            0,
            abs(q_cand),
        )
        # CRITICAL (`B-P0-01`): temporary work `tmp_f >= 0` ALWAYS worsens signed cashflow!
        # Buys pay `+tmp_f` more (`s_not = +|q|*px + tmp_f`); sells receive `-tmp_f` less
        # (`s_not = -|q|*px + tmp_f`, so `-s_not = +|q|*px - tmp_f`).
        s_not = q_cand * raw_px + tmp_f
        if not buy_c and s_not > 0:
            raise Wave4BIntegrityError(
                f"ADVERSE_SELL_TEMP_IMPACT_EXCEEDS_PROCEEDS at asset={i_idx}"
            )
        a_not = abs(s_not)
        if st.domain == "CN":
            b_st, s_st, tr_ppb = cn_stamp_and_transfer_ppb(exec_view.session_date)
            st_ppb = b_st if buy_c else s_st
            t_fee_ppb = round(float(st_ppb + tr_ppb + fee_ppb_i) * float(spec.cost_mult))
        elif st.domain == "CRYPTO":
            mk_bps, tk_bps = CRYPTO_VIP_FEES_BPS[vip_tier_i]
            is_mk = (
                bool(exec_view.crypto_is_maker_mask[i_idx])
                if exec_view.crypto_is_maker_mask is not None
                else False
            )
            t_fee_ppb = round((mk_bps if is_mk else tk_bps) * 100_000.0 * float(spec.cost_mult))
        else:
            t_fee_ppb = round(float(fee_ppb_i) * float(spec.cost_mult))
        fee_c = (a_not * t_fee_ppb) // RATE_PPB_SCALE
        return s_not, a_not, fee_c, zp_c, zt_c, raw_px

    # Pass A0 (CRYPTO): evaluate carried-position opening-mark breaches BEFORE ordinary fills
    # (`B-T04-P0-03`: an ordinary opening cover MUST NOT preempt carried liquidation/bankruptcy!)
    ep_state = np.zeros(n, dtype=np.int64)
    cum_fund: list[int] = [0] * n
    pre_liquidated_mask = np.zeros(n, dtype=np.bool_)
    if st.domain == "CRYPTO":
        ep_state = (
            st.crypto_entry_px_i64.copy()
            if st.crypto_entry_px_i64 is not None
            else np.where(qty_prev != 0, prev_px_snap, 0).astype(np.int64)
        )
        cum_fund = (
            [int(v) for v in st.crypto_cum_funding_femto]
            if st.crypto_cum_funding_femto is not None
            else [0] * n
        )
        eff_crypto_lev_pre = (
            float(crypto_leverage)
            if crypto_leverage is not None
            else max(1.0, float(gross_prev_femto) / float(max(nav_prev, 1)))
        )
        lev_frac_pre = Fraction(str(eff_crypto_lev_pre))
        cliq_frac_pre = Fraction(CRYPTO_LIQ_FEE_PPB, RATE_PPB_SCALE)
        for i in range(n):
            q_prev_i = int(qty_prev[i])
            if q_prev_i == 0:
                ep_state[i] = 0
                cum_fund[i] = 0
                continue
            if cr_ep_arr is not None:
                if (
                    st.crypto_entry_px_i64 is not None
                    and int(st.crypto_entry_px_i64[i]) > 0
                    and int(cr_ep_arr[i]) != int(st.crypto_entry_px_i64[i])
                ):
                    raise ValueError("CRYPTO_ENTRY_PX_STATE_MISMATCH")
                if st.crypto_entry_px_i64 is None or int(ep_state[i]) <= 0:
                    ep_state[i] = int(cr_ep_arr[i])
            if int(ep_state[i]) <= 0:
                ep_state[i] = int(prev_px_snap[i])
            op_i = int(exec_view.open_px_i64[i])
            if (
                op_i <= 0
                or bool(exec_view.exec_open_halt_mask[i])
                or bool(exec_view.delist_terminal_mask[i])
            ):
                continue
            side_pre: Literal[1, -1] = 1 if q_prev_i > 0 else -1
            if not (eff_crypto_lev_pre > 1.0 + 1e-9 or side_pre == -1):
                continue
            ep_i64 = int(ep_state[i])
            not_usd = (abs(q_prev_i) * ep_i64) / float(FEMTO_SCALE)
            ep_frac = Fraction(ep_i64, PRICE_TICK_SCALE)
            fund_frac = Fraction(cum_fund[i], abs(q_prev_i) * PRICE_TICK_SCALE)
            p_liq_frac, p_bank_frac, _ = _crypto_isolated_liq_bank_fractions(
                ep_f=ep_frac,
                lev_f=lev_frac_pre,
                side=side_pre,
                notional_usd=not_usd,
                fund_f=fund_frac,
                cliq_f=cliq_frac_pre,
            )
            op_frac = Fraction(op_i, PRICE_TICK_SCALE)
            breached_liq_open = op_frac <= p_liq_frac if side_pre == 1 else op_frac >= p_liq_frac
            breached_bank_open = op_frac < p_bank_frac if side_pre == 1 else op_frac > p_bank_frac
            if breached_liq_open:
                cl = int(eff_close_px[i])
                pre_liquidated_mask[i] = True
                if breached_bank_open:
                    bankruptcy_breached_mask[i] = True
                q_liq_mag = min(abs(q_prev_i), rem_part_exec[i])
                if q_liq_mag > 0:
                    consumed_pov_today[i] += q_liq_mag
                    rem_part_exec[i] = max(0, int(max_part_exec[i]) - consumed_pov_today[i])
                    q_liq_signed = q_liq_mag if side_pre == 1 else -q_liq_mag
                    liq_fee = (q_liq_mag * op_i * CRYPTO_LIQ_FEE_PPB) // RATE_PPB_SCALE
                    cash += q_liq_signed * op_i - liq_fee
                    bar_fees_femto += liq_fee
                    bar_liq_fee_femto += liq_fee
                    bar_liq_pnl_femto += q_liq_signed * (op_i - cl)
                    st.qty_micro[i] = q_prev_i - q_liq_signed
                    liquidated_mask[i] = True
                    blocked_reasons[i] = "CRYPTO_LIQUIDATED"
                    if int(st.qty_micro[i]) == 0:
                        ep_state[i] = 0
                        cum_fund[i] = 0
                    else:
                        cum_fund[i] = trunc0_div_int(
                            cum_fund[i] * abs(int(st.qty_micro[i])), abs(q_prev_i)
                        )
                if breached_bank_open and int(st.qty_micro[i]) != 0:
                    q_iso_rem = int(st.qty_micro[i])
                    liq_fee_iso = (abs(q_iso_rem) * op_i * CRYPTO_LIQ_FEE_PPB) // RATE_PPB_SCALE
                    cash += q_iso_rem * op_i - liq_fee_iso
                    bar_fees_femto += liq_fee_iso
                    bar_liq_fee_femto += liq_fee_iso
                    bar_liq_pnl_femto += q_iso_rem * (op_i - cl)
                    st.qty_micro[i] = 0
                    ep_state[i] = 0
                    cum_fund[i] = 0
                    bankruptcy_settled_mask[i] = True
                    blocked_reasons[i] = "CRYPTO_BANKRUPTCY_SETTLED"
    qty_after_pre_liq = st.qty_micro.copy()

    # Pass A1: Resolve all per-asset halts, recall, POV, locate, opening SSR, CN T+1/limits, & lots
    q_cand_arr = np.zeros(n, dtype=np.int64)
    for i in range(n):
        q_i = int(dq_req[i])
        op = int(exec_view.open_px_i64[i])
        if bool(pre_liquidated_mask[i]):
            q_i = 0
        elif (
            bool(exec_view.exec_open_halt_mask[i])
            or bool(exec_view.delist_terminal_mask[i])
            or op <= 0
        ):
            q_i = 0
            if bool(exec_view.exec_open_halt_mask[i]):
                blocked_reasons[i] = "HALTED"
        else:
            # US Pass-1a mandatory short recall buy-in (runs even if order_dq_micro == 0!)
            if (
                st.domain == "US"
                and rec_arr is not None
                and int(rec_arr[i]) > 0
                and int(st.qty_micro[i]) < 0
            ):
                mand_buy = min(int(rec_arr[i]), rem_part_exec[i], abs(int(st.qty_micro[i])))
                if q_i < mand_buy:
                    q_i = mand_buy
                    blocked_reasons[i] = "US_RECALL_FORCED_BUYIN"

        # Enforce exact 0-lot-floor remaining daily 5% ADV POV cap (`B-T03-P0-03`!)
        cap_i = rem_part_exec[i]
        if q_i > cap_i:
            q_i = cap_i
        elif q_i < -cap_i:
            q_i = -cap_i

        # Enforce long-only non-negative inventory floor if spec.long_only
        if spec.long_only and q_i < 0 and (int(st.qty_micro[i]) + q_i) < 0:
            q_i = -max(0, int(st.qty_micro[i]))

        # US locate cap + SEC Rule 201 SSR (including opening-price `-10%` trigger `B-P1-03`!)
        if st.domain == "US" and q_i < 0:
            cur_q = int(st.qty_micro[i])
            if loc_arr is not None and int(loc_arr[i]) >= 0:
                cur_sh = max(0, -cur_q)
                new_sh = max(0, -(cur_q + q_i))
                if (new_sh - cur_sh) > int(loc_arr[i]):
                    allowed_s = max(0, cur_q) + int(loc_arr[i])
                    q_i = -min(-q_i, allowed_s)
                    blocked_reasons[i] = "US_LOCATE_CAPPED"
            open_ssr_hit = op > 0 and us_check_ssr_trigger(int(prev_px_snap[i]), op)
            prior_ssr_hit = st.us_ssr_until_session_id is not None and int(
                st.us_ssr_until_session_id[i]
            ) >= int(exec_view.session_id)
            if (
                q_i < 0
                and (cur_q + q_i) < min(0, cur_q)
                and (prior_ssr_hit or open_ssr_hit)
                and not bool(exec_view.uptick_flag[i])
            ):
                max_cover_or_sell_long = max(0, cur_q)
                q_i = -min(-q_i, max_cover_or_sell_long)
                blocked_reasons[i] = "US_SSR_BLOCKED"

        # CN T+1 sell-lock + causal open-price limit lock + board lot & STAR min-order (`B-P1-04`!)
        if st.domain == "CN" and q_i != 0:
            upper_l, lower_l = cn_causal_fen_limits_i64(
                int(prev_px_snap[i]), boards[i], exec_view.session_date
            )
            q_ratio = (
                int(exec_view.cn_queue_fill_ratio_ppb[i])
                if exec_view.cn_queue_fill_ratio_ppb is not None
                else 0
            )
            c_depth = (
                int(exec_view.cn_contra_depth_micro[i])
                if exec_view.cn_contra_depth_micro is not None
                else 0
            )
            if q_i > 0 and op >= upper_l:
                if c_depth > 0:
                    q_i = min(q_i, c_depth)
                else:
                    q_i = (q_i * max(0, min(q_ratio, RATE_PPB_SCALE))) // RATE_PPB_SCALE
                if q_i == 0:
                    blocked_reasons[i] = "CN_LIMIT_UP_BLOCKED"
            elif q_i < 0 and op <= lower_l:
                want_s = -q_i
                if c_depth > 0:
                    want_s = min(want_s, c_depth)
                else:
                    want_s = (want_s * max(0, min(q_ratio, RATE_PPB_SCALE))) // RATE_PPB_SCALE
                q_i = -want_s
                if q_i == 0:
                    blocked_reasons[i] = "CN_LIMIT_DOWN_BLOCKED"
            if q_i < 0:
                lck_i = (
                    int(st.cn_locked_buy_today_micro[i])
                    if st.cn_locked_buy_today_micro is not None
                    else 0
                )
                sellable_i = max(0, int(st.qty_micro[i]) - lck_i)
                if -q_i > sellable_i:
                    q_i = -sellable_i
                    blocked_reasons[i] = "CN_T1_LOCKED"
            lot_m, min_m = cn_board_lot_and_min_micro(boards[i])
            if q_i > 0:
                q_i = (q_i // lot_m) * lot_m
                if q_i < min_m:
                    q_i = 0
            elif q_i < 0 and (-q_i) != int(st.qty_micro[i]):
                q_i = -(((-q_i) // lot_m) * lot_m)
                if (-q_i) < min_m:
                    q_i = 0
        elif st.domain != "CN" and q_i != 0:
            # Enforce executable lot alignment on US & CRYPTO (`B-P1-03`: no half-lot fills!)
            lot_i = int(lots[i])
            cur_q = int(st.qty_micro[i])
            if not (cur_q != 0 and q_i == -cur_q):
                if q_i > 0:
                    q_i = (q_i // lot_i) * lot_i
                else:
                    q_i = -(((-q_i) // lot_i) * lot_i)

        q_cand_arr[i] = q_i

    # Pass A2 (US Margin Realized Feasibility on fillable trades, opening marks & costs: B-P0-02)
    us_margin_check_fn: Any = None
    us_margin_params: tuple[int, bool, np.ndarray] | None = None
    if st.domain == "US":
        open_marks = np.array(
            [
                int(exec_view.open_px_i64[i])
                if (
                    not bool(exec_view.exec_open_halt_mask[i]) and int(exec_view.open_px_i64[i]) > 0
                )
                else int(prev_px_snap[i])
                for i in range(n)
            ],
            dtype=np.int64,
        )
        eq_open_femto = cash + sum(int(qty_prev[i]) * int(open_marks[i]) for i in range(n))
        q_close_arr = np.zeros(n, dtype=np.int64)
        q_open_arr = np.zeros(n, dtype=np.int64)
        for i in range(n):
            qi = int(q_cand_arr[i])
            qp = int(qty_prev[i])
            if qp > 0 and qi < 0:
                qc = max(qi, -qp)
            elif qp < 0 and qi > 0:
                qc = min(qi, -qp)
            else:
                qc = 0
            q_close_arr[i] = qc
            q_open_arr[i] = qi - qc

        if bool(np.any(q_open_arr != 0)):
            if us_portfolio_margin:
                cur_signed_not = np.array(
                    [
                        (int(qty_prev[i]) * int(open_marks[i])) / float(FEMTO_SCALE)
                        for i in range(n)
                    ],
                    dtype=np.float64,
                )
                init_l_usd = float(np.sum(np.maximum(cur_signed_not, 0.0)))
                init_s_usd = float(np.sum(np.maximum(-cur_signed_not, 0.0)))
                des_not = np.array(
                    [
                        (int(q_cand_arr[i]) * int(open_marks[i])) / float(FEMTO_SCALE)
                        for i in range(n)
                    ],
                    dtype=np.float64,
                )
                pm_not = solve_us_pm_3piece_kink_bisection(
                    init_long_usd=init_l_usd,
                    init_short_usd=init_s_usd,
                    equity_usd=max(float(eq_open_femto) / float(FEMTO_SCALE), 0.0),
                    desired_signed_notional=des_not,
                    current_signed_notional=cur_signed_not,
                )
                for i in range(n):
                    mk_i = int(open_marks[i])
                    if mk_i > 0 and int(q_open_arr[i]) != 0:
                        if abs(float(pm_not[i]) - float(des_not[i])) <= 1e-9 * max(
                            1.0, abs(float(des_not[i]))
                        ):
                            continue
                        max_q_pm = int(
                            math.floor(abs(float(pm_not[i])) * float(FEMTO_SCALE) / float(mk_i))
                        )
                        lot_i = int(lots[i])
                        max_q_pm = (max_q_pm // lot_i) * lot_i
                        # Never shrink Pass-1a closing slice!
                        cl_abs = abs(int(q_close_arr[i]))
                        open_cap = max(0, max_q_pm - cl_abs)
                        if abs(int(q_open_arr[i])) > open_cap:
                            q_open_arr[i] = open_cap if int(q_open_arr[i]) > 0 else -open_cap
                            q_cand_arr[i] = int(q_close_arr[i]) + int(q_open_arr[i])
                            blocked_reasons[i] = "US_PM_CAPPED"

            # Cost-inclusive post-quote feasibility check (PM: 15% net+10% hedged; Reg-T: 50% gross)
            def _us_margin_feasible(q_try_arr: np.ndarray) -> bool:
                cost_f = 0
                l_f = 0
                s_f = 0
                for idx_j in range(n):
                    qt_j = int(q_try_arr[idx_j])
                    mk_j = int(open_marks[idx_j])
                    if qt_j != 0:
                        op_j = int(exec_view.open_px_i64[idx_j])
                        sn_j, _, fee_j, _, _, _ = _quote_trade_cost(
                            idx_j,
                            qt_j,
                            op_j,
                            int(exec_view.adv_micro_exec[idx_j]),
                            int(sig[idx_j]),
                            int(st.ow_perm_q32[idx_j]),
                            int(st.ow_trans_q32[idx_j]),
                        )
                        cost_f += sn_j + fee_j - qt_j * mk_j
                    q_post_j = int(qty_prev[idx_j]) + qt_j
                    not_j = q_post_j * mk_j
                    if not_j >= 0:
                        l_f += not_j
                    else:
                        s_f += -not_j
                eq_post_f = eq_open_femto - cost_f
                if us_portfolio_margin:
                    return (100 * eq_post_f) >= (15 * abs(l_f - s_f) + 10 * min(l_f, s_f))
                return (100 * eq_post_f) >= (50 * (l_f + s_f))

            us_margin_check_fn = _us_margin_feasible
            us_margin_params = (eq_open_femto, us_portfolio_margin, open_marks)
            if bool(np.any(q_open_arr != 0)) and not _us_margin_feasible(q_cand_arr):
                # Binary search scalar scale on expanding slice lots while keeping Pass-1a closes!
                # B-T08-P1-01: Round combined ticket `(closed + open)` before subtracting pinned
                # closing slice so odd-lot reversals never manufacture invalid off-lot tickets.
                lo_s, hi_s = 0.0, 1.0
                best_open = np.zeros(n, dtype=np.int64)
                for _ in range(28):
                    mid_s = 0.5 * (lo_s + hi_s)
                    num_s, den_s = mid_s.as_integer_ratio()
                    trial_open = np.zeros(n, dtype=np.int64)
                    for idx_j in range(n):
                        qo_j = int(q_open_arr[idx_j])
                        if qo_j != 0:
                            lot_j = int(lots[idx_j])
                            closed_j = abs(int(q_close_arr[idx_j]))
                            max_abs_j = closed_j + (abs(qo_j) * num_s) // den_s
                            mag = max(0, (max_abs_j // lot_j) * lot_j - closed_j)
                            trial_open[idx_j] = mag if qo_j > 0 else -mag
                    if _us_margin_feasible(q_close_arr + trial_open):
                        best_open = trial_open
                        lo_s = mid_s
                    else:
                        hi_s = mid_s
                for idx_j in range(n):
                    if int(best_open[idx_j]) != int(q_open_arr[idx_j]):
                        blocked_reasons[idx_j] = (
                            "US_PM_CAPPED" if us_portfolio_margin else "US_REGT_CAPPED"
                        )
                q_cand_arr = q_close_arr + best_open

    # Pass A2.5 (ALL DOMAINS — `T05-P0-01`): Execution-time contractual gross cap & neutrality!
    # Re-enforces `spec.gross_cap` & non-worsening `spec.dollar_neutral` at realized opening marks
    # AFTER halts, POV, and closing/mandatory slices, preserving ALL closing & mandatory orders!
    open_marks_all = np.array(
        [
            int(exec_view.open_px_i64[i])
            if (
                not bool(exec_view.exec_open_halt_mask[i])
                and not bool(exec_view.delist_terminal_mask[i])
                and int(exec_view.open_px_i64[i]) > 0
            )
            else int(prev_px_snap[i])
            for i in range(n)
        ],
        dtype=np.int64,
    )
    nav_open_exec = cash + sum(int(qty_after_pre_liq[i]) * int(open_marks_all[i]) for i in range(n))
    gc_frac_exec, _ = _canonical_gross_cap_fraction(spec.gross_cap, domain=st.domain)
    gross_cap_exec_femto = (
        max(nav_open_exec, 0) * gc_frac_exec.numerator
    ) // gc_frac_exec.denominator

    # Pass A2.5 (`O(N)`): Execution-time gross cap + dollar-neutrality + T08/T09/T10/T11 recovery.
    # Retain pre-trimming fillable orders (`T08-P0-01`), sign-flip flag (`B-T07-P1-01`), and
    # pre-trimming net/gross BEFORE Step 1 so order-invariant recovery (`T11-P1-01`) can run ahead
    # of sequential gross trimming.
    dn_exec = bool(spec.dollar_neutral and not spec.long_only and st.domain != "CN")
    q_pre_trim = q_cand_arr.copy()
    blocked_reasons_pre_a25 = list(blocked_reasons)
    has_sign_flip_exec = False
    has_long_open = False
    has_short_open = False
    pre_trim_gross = 0
    pre_trim_net = 0
    for i in range(n):
        qb_i = int(qty_after_pre_liq[i])
        qc_i = int(q_pre_trim[i])
        qp_i = qb_i + qc_i
        mk_i = int(open_marks_all[i])
        is_sf_i = qb_i != 0 and (qb_i * qp_i < 0)
        if is_sf_i:
            has_sign_flip_exec = True
        if qc_i != 0 and (is_sf_i or abs(qp_i) > abs(qb_i)):
            if qp_i > 0:
                has_long_open = True
            elif qp_i < 0:
                has_short_open = True
        pre_trim_gross += abs(qp_i) * mk_i
        pre_trim_net += qp_i * mk_i

    def _try_stage0_pretrim(
        cur_best_abs_net: int | None = None,
        cur_best_gross: int | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """Stage 0 (`T10-P0-01` + `T11-P1-01`, `O(N)`): single legal discretionary reduction on
        `q_pre_trim` eliminating `pre_trim_net` within `gross_cap_exec_femto` & US margin."""
        if pre_trim_net == 0:
            return None
        exc_pt = 1 if pre_trim_net > 0 else -1
        need_pt = abs(pre_trim_net)
        win_pt: tuple[int, int, int] | None = None
        for i in range(n):
            qb = int(qty_after_pre_liq[i])
            qc_p = int(q_pre_trim[i])
            mk_i = int(open_marks_all[i])
            if qc_p == 0 or mk_i <= 0:
                continue
            qp_p = qb + qc_p
            if (qp_p * exc_pt) <= 0:
                continue
            is_sf_p = qb != 0 and (qb * qp_p < 0)
            open_m = abs(qp_p) if is_sf_p else max(0, abs(qp_p) - abs(qb))
            if open_m <= 0:
                continue
            lot_i = int(lots[i])
            val_l = lot_i * mk_i
            max_l = open_m // lot_i
            cand_q_pt: int | None = None
            cand_g_pt = 0
            if max_l > 0 and val_l > 0 and (need_pt % val_l) == 0:
                k_pt = need_pt // val_l
                if 1 <= k_pt <= max_l:
                    tq_pt = k_pt * lot_i
                    cg_pt = pre_trim_gross - tq_pt * mk_i
                    if cg_pt <= gross_cap_exec_femto:
                        cand_q_pt = qc_p - exc_pt * tq_pt
                        cand_g_pt = cg_pt
            elif is_sf_p and (open_m % lot_i) != 0 and (open_m * mk_i) == need_pt:
                cg_pt = pre_trim_gross - open_m * mk_i
                if cg_pt <= gross_cap_exec_femto:
                    cand_q_pt = -qb
                    cand_g_pt = cg_pt
            if cand_q_pt is not None and (
                cur_best_abs_net is None
                or cur_best_abs_net > 0
                or (cur_best_gross is not None and cand_g_pt < cur_best_gross)
            ):
                if win_pt is None or cand_g_pt < win_pt[2]:
                    win_pt = (i, cand_q_pt, cand_g_pt)
        if win_pt is None:
            return None
        q_pt_cand = q_pre_trim.copy()
        q_pt_cand[win_pt[0]] = win_pt[1]
        if us_margin_check_fn is None or us_margin_check_fn(q_pt_cand):
            return (win_pt[2], q_pt_cand)
        return None

    def _run_order_invariant_grouped_solver() -> tuple[Any, ...] | None:
        """Order-invariant bounded grouped hedge solver over `q_pre_trim` (`T08`..`T11`):
        `q_co_base`, Stage 1 (`O(N)` single-opening), Stage 2a.5 (aggregated signed-lot-notional
        opposite-sign & same-direction 2-bucket Diophantine), Stage 2a.75 (`T11-P0-01` reserved-2-
        largest Diophantine inside `<= 1,024` enumeration), and bounded Stage 2b fallback."""
        q_co_base = np.zeros(n, dtype=np.int64)
        base_gross = 0
        base_net = 0
        for i in range(n):
            qb = int(qty_after_pre_liq[i])
            qc_p = int(q_pre_trim[i])
            mk_i = int(open_marks_all[i])
            qp_p = qb + qc_p
            if qb != 0 and (qb * qp_p < 0):
                q_co_i = -qb
            elif abs(qp_p) > abs(qb):
                q_co_i = 0
            else:
                q_co_i = qc_p
            q_co_base[i] = q_co_i
            qp_co = qb + q_co_i
            base_gross += abs(qp_co) * mk_i
            base_net += qp_co * mk_i
        rem_gross_cap = gross_cap_exec_femto - base_gross
        if rem_gross_cap < 0:
            return None

        # (idx, sgn_op, first_open, lot_i, cnt_levels, mk_i)
        open_cands: list[tuple[int, int, int, int, int, int]] = []
        if rem_gross_cap > 0:
            for i in range(n):
                qb = int(qty_after_pre_liq[i])
                qc_p = int(q_pre_trim[i])
                q_co_i = int(q_co_base[i])
                mk_i = int(open_marks_all[i])
                if qc_p == q_co_i or mk_i <= 0:
                    continue
                qp_p = qb + qc_p
                is_sf_p = qb != 0 and (qb * qp_p < 0)
                open_mag = abs(qp_p) if is_sf_p else abs(qc_p)
                sgn_op = 1 if (qp_p > 0 if is_sf_p else qc_p > 0) else -1
                lot_i = int(lots[i])
                max_q_by_g = rem_gross_cap // mk_i
                if is_sf_p and (abs(qb) % lot_i) != 0:
                    f_op = lot_i - (abs(qb) % lot_i)
                else:
                    f_op = lot_i
                if f_op <= open_mag and f_op <= max_q_by_g:
                    max_s = min((open_mag - f_op) // lot_i, (max_q_by_g - f_op) // lot_i)
                    open_cands.append((i, sgn_op, f_op, lot_i, max_s + 1, mk_i))

        # T09-P1-01: Precompute O(N) closing-only US margin totals ONCE so every candidate
        # evaluates exact margin in O(1) without full N-vector copies or scans!
        us_delta_ctx: (
            tuple[int, bool, int, int, int, list[int], list[int], list[int], np.ndarray] | None
        ) = None
        if us_margin_params is not None:
            eq_op_m, pm_m, om_m = us_margin_params
            bc_list = [0] * n
            bl_list = [0] * n
            bs_list = [0] * n
            bc_tot = 0
            bl_tot = 0
            bs_tot = 0
            for idx_j in range(n):
                qt_j = int(q_co_base[idx_j])
                mk_j = int(om_m[idx_j])
                if qt_j != 0:
                    sn_j, _, fee_j, _, _, _ = _quote_trade_cost(
                        idx_j,
                        qt_j,
                        int(exec_view.open_px_i64[idx_j]),
                        int(exec_view.adv_micro_exec[idx_j]),
                        int(sig[idx_j]),
                        int(st.ow_perm_q32[idx_j]),
                        int(st.ow_trans_q32[idx_j]),
                    )
                    cj = sn_j + fee_j - qt_j * mk_j
                    bc_list[idx_j] = cj
                    bc_tot += cj
                not_j = (int(qty_prev[idx_j]) + qt_j) * mk_j
                if not_j >= 0:
                    bl_list[idx_j] = not_j
                    bl_tot += not_j
                else:
                    bs_list[idx_j] = -not_j
                    bs_tot += -not_j
            us_delta_ctx = (
                eq_op_m,
                pm_m,
                bc_tot,
                bl_tot,
                bs_tot,
                bc_list,
                bl_list,
                bs_list,
                om_m,
            )

        def _us_margin_delta_ok(changes: tuple[tuple[int, int], ...]) -> bool:
            if us_delta_ctx is None:
                return True
            eq_f, pm_f, c_f, l_f, s_f, bc_a, bl_a, bs_a, om_a = us_delta_ctx
            for idx_j, qt_j in changes:
                c_f -= bc_a[idx_j]
                l_f -= bl_a[idx_j]
                s_f -= bs_a[idx_j]
                mk_j = int(om_a[idx_j])
                if qt_j != 0:
                    sn_j, _, fee_j, _, _, _ = _quote_trade_cost(
                        idx_j,
                        qt_j,
                        int(exec_view.open_px_i64[idx_j]),
                        int(exec_view.adv_micro_exec[idx_j]),
                        int(sig[idx_j]),
                        int(st.ow_perm_q32[idx_j]),
                        int(st.ow_trans_q32[idx_j]),
                    )
                    c_f += sn_j + fee_j - qt_j * mk_j
                not_j = (int(qty_prev[idx_j]) + qt_j) * mk_j
                if not_j >= 0:
                    l_f += not_j
                else:
                    s_f += -not_j
            eq_post_f = eq_f - c_f
            if pm_f:
                return (100 * eq_post_f) >= (15 * abs(l_f - s_f) + 10 * min(l_f, s_f))
            return (100 * eq_post_f) >= (50 * (l_f + s_f))

        best_abs_net: int | None = None
        best_gross = 0
        best_changes: tuple[tuple[int, int], ...] | None = None
        best_q_dense: np.ndarray | None = None
        if _us_margin_delta_ok(()):
            best_abs_net = abs(base_net)
            best_gross = base_gross
            best_changes = ()

        min_zero_gross = base_gross + abs(base_net)

        def _is_better(a_n: int, tot_g: int) -> bool:
            return best_abs_net is None or (
                a_n < best_abs_net or (a_n == best_abs_net and tot_g < best_gross)
            )

        # Stage 1 (`O(N)` strict, `O(1)` per candidate): Single-opening hedge test
        if rem_gross_cap > 0 and base_net != 0 and (best_abs_net is None or best_abs_net > 0):
            for i_c, s_op, f_op, l_i, c_i, m_i in open_cands:
                if base_net * s_op >= 0:
                    continue
                s_fl = (abs(base_net) // m_i - f_op) // l_i
                s_lo = max(0, min(c_i - 1, s_fl))
                s_hi = max(0, min(c_i - 1, s_fl + 1))
                for s_try in (s_lo,) if s_lo == s_hi else (s_lo, s_hi):
                    ov = f_op + s_try * l_i
                    cand_g = base_gross + ov * m_i
                    cand_n = base_net + s_op * ov * m_i
                    a_n = abs(cand_n)
                    if _is_better(a_n, cand_g):
                        chg_1 = ((i_c, int(q_co_base[i_c]) + s_op * ov),)
                        if _us_margin_delta_ok(chg_1):
                            best_abs_net = a_n
                            best_gross = cand_g
                            best_changes = chg_1
                            best_q_dense = None

        ran_exact_res1 = False
        ran_full_dfs = False
        m_b = len(open_cands)
        n_pb = 0
        n_nb = 0
        # Stage 2a.5 + Stage 2a.75 (`T09-P0-01`, `T10-P0-01`, `B-T10-P0-01`, `T11-P0-01`):
        # Aggregate regular opening capacities by signed lot notional `(s_op, l_i * m_i)`
        # (preserving singleton odd-lot offsets), solve 2-bucket opposite-sign & same-direction
        # integer Diophantine equations, and when `m_b >= 3` reserve the 2 largest cardinality
        # buckets inside bounded `<= 1,024` enumeration over the remaining buckets!
        if (
            rem_gross_cap > 0
            and len(open_cands) >= 2
            and (best_abs_net is None or best_abs_net > 0 or best_gross > min_zero_gross)
        ):
            # Bucket tuple: (s_op, u_val, step_val, max_x, members, is_odd)
            # Regular member: (idx, lot_i, c_i); Odd-lot singleton member: (idx, f_op, l_i)
            reg_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
            odd_buckets: list[tuple[int, int, int, int, list[tuple[int, int, int]], bool]] = []
            for i_c, s_op, f_op, l_i, c_i, m_i in open_cands:
                sv_c = l_i * m_i
                if f_op == l_i:
                    key_r = (s_op, sv_c)
                    if key_r not in reg_map:
                        reg_map[key_r] = []
                    reg_map[key_r].append((i_c, l_i, c_i))
                else:
                    odd_buckets.append((s_op, f_op * m_i, sv_c, c_i - 1, [(i_c, f_op, l_i)], True))

            pos_buckets: list[tuple[int, int, int, int, list[tuple[int, int, int]], bool]] = []
            neg_buckets: list[tuple[int, int, int, int, list[tuple[int, int, int]], bool]] = []
            for (s_op, sv_c), mems in reg_map.items():
                tot_c = min(sum(m[2] for m in mems), rem_gross_cap // sv_c)
                if tot_c >= 1:
                    b_ent = (s_op, sv_c, sv_c, tot_c - 1, mems, False)
                    if s_op > 0:
                        pos_buckets.append(b_ent)
                    else:
                        neg_buckets.append(b_ent)
            for ob in odd_buckets:
                if ob[0] > 0:
                    pos_buckets.append(ob)
                else:
                    neg_buckets.append(ob)

            all_buckets = pos_buckets + neg_buckets
            n_pb = len(pos_buckets)
            n_nb = len(neg_buckets)
            m_b = len(all_buckets)

            def _expand_bucket(
                bkt: tuple[int, int, int, int, list[tuple[int, int, int]], bool],
                x_idx: int,
            ) -> list[tuple[int, int]]:
                s_b, _, _, _, mems_b, is_odd_b = bkt
                if is_odd_b:
                    i_m, f_m, l_m = mems_b[0]
                    return [(i_m, int(q_co_base[i_m]) + s_b * (f_m + l_m * x_idx))]
                out_ch: list[tuple[int, int]] = []
                rem_k = x_idx + 1
                for i_m, l_m, c_m in mems_b:
                    if rem_k <= 0:
                        break
                    tk = min(c_m, rem_k)
                    out_ch.append((i_m, int(q_co_base[i_m]) + s_b * tk * l_m))
                    rem_k -= tk
                return out_ch

            # Deferred multi-bucket candidate: (tuple[(bucket_idx, x_idx), ...], a_n, tot_g)
            best_deferred: tuple[tuple[tuple[int, int], ...], int, int] | None = None

            def _record_buckets(
                sel_pairs: tuple[tuple[int, int], ...],
                a_n: int,
                tot_g: int,
            ) -> None:
                nonlocal best_abs_net, best_gross, best_changes, best_q_dense, best_deferred
                if not _is_better(a_n, tot_g):
                    return
                tot_mems = sum(len(all_buckets[bi][4]) for bi, _ in sel_pairs)
                if tot_mems <= 64:
                    chg_l: list[tuple[int, int]] = []
                    for bi, xv in sel_pairs:
                        chg_l.extend(_expand_bucket(all_buckets[bi], xv))
                    chg_t = tuple(chg_l)
                    if _us_margin_delta_ok(chg_t):
                        best_abs_net = a_n
                        best_gross = tot_g
                        best_changes = chg_t
                        best_q_dense = None
                elif best_deferred is None or (a_n, tot_g) < (
                    best_deferred[1],
                    best_deferred[2],
                ):
                    best_deferred = (sel_pairs, a_n, tot_g)

            # Single aggregated bucket check (handles multi-asset split of 1 signed lot notional)
            if base_net != 0:
                for bi_1, (s_b1, u_b1, sv_b1, xm_b1, _, _) in enumerate(all_buckets):
                    if (base_net * s_b1) >= 0 or u_b1 > rem_gross_cap:
                        continue
                    x1_lim = min(xm_b1, (rem_gross_cap - u_b1) // sv_b1)
                    x1_fl = (abs(base_net) - u_b1) // sv_b1
                    x1_a = max(0, min(x1_lim, x1_fl))
                    x1_b = max(0, min(x1_lim, x1_fl + 1))
                    for x1_t in (x1_a,) if x1_a == x1_b else (x1_a, x1_b):
                        v1_t = u_b1 + sv_b1 * x1_t
                        _record_buckets(
                            ((bi_1, x1_t),), abs(base_net + s_b1 * v1_t), base_gross + v1_t
                        )

            # (A) Opposite-sign 2-bucket Diophantine: `A*x - B*y = -base_net - u_val + v_val`
            if n_pb >= 1 and n_nb >= 1:
                pb_idxs = (
                    range(n_pb) if (n_pb * n_nb <= 256 or n_pb == 1 or n_nb == 1) else range(16)
                )
                nb_idxs = (
                    range(n_pb, m_b)
                    if (n_pb * n_nb <= 256 or n_pb == 1 or n_nb == 1)
                    else range(n_pb, n_pb + 16)
                )
                for p_bi in pb_idxs:
                    _, up1, a_coef, x_max, _, _ = all_buckets[p_bi]
                    for n_bi in nb_idxs:
                        _, vp2, b_coef, y_max, _, _ = all_buckets[n_bi]
                        g_lim = rem_gross_cap - up1 - vp2
                        if g_lim < 0:
                            continue
                        rhs_c = -base_net - up1 + vp2
                        g_ab = math.gcd(a_coef, b_coef)
                        a_red = a_coef // g_ab
                        b_red = b_coef // g_ab
                        inv_a = 0 if b_red == 1 else pow(a_red, -1, b_red)

                        def _try_opp_xy(
                            xc: int,
                            yc: int,
                            _pbi: int = p_bi,
                            _nbi: int = n_bi,
                            _xm: int = x_max,
                            _ym: int = y_max,
                            _ac: int = a_coef,
                            _bc: int = b_coef,
                            _gl: int = g_lim,
                            _rc: int = rhs_c,
                            _uv: int = up1 + vp2,
                        ) -> None:
                            if xc < 0 or xc > _xm or yc < 0 or yc > _ym:
                                return
                            g_xy = _ac * xc + _bc * yc
                            if g_xy > _gl:
                                return
                            a_n = abs(_ac * xc - _bc * yc - _rc)
                            _record_buckets(((_pbi, xc), (_nbi, yc)), a_n, base_gross + _uv + g_xy)

                        if (rhs_c % g_ab) == 0:
                            r_targets: tuple[int, ...] = (0,)
                        else:
                            r_pos = (-rhs_c) % g_ab
                            r_targets = (r_pos, r_pos - g_ab)
                        hit_exact = False
                        for r_t in r_targets:
                            c_red = (rhs_c + r_t) // g_ab
                            if b_red == 1:
                                x0, y0 = 0, -c_red
                            else:
                                x0 = (c_red * inv_a) % b_red
                                y0 = (a_red * x0 - c_red) // b_red
                            t_lo = max(-(x0 // b_red), -(y0 // a_red))
                            t_hi = min(
                                (x_max - x0) // b_red,
                                (y_max - y0) // a_red,
                                (g_lim - (a_coef * x0 + b_coef * y0)) // (2 * a_coef * b_red),
                            )
                            if t_lo <= t_hi:
                                _try_opp_xy(x0 + b_red * t_lo, y0 + a_red * t_lo)
                                if r_t == 0:
                                    hit_exact = True
                        if not hit_exact and (best_abs_net is None or best_abs_net > 0):
                            for xb in (0, x_max):
                                if a_coef * xb <= g_lim:
                                    ym_x = min(y_max, (g_lim - a_coef * xb) // b_coef)
                                    yf = (a_coef * xb - rhs_c) // b_coef
                                    _try_opp_xy(xb, max(0, min(ym_x, yf)))
                                    _try_opp_xy(xb, max(0, min(ym_x, yf + 1)))
                            for yb in (0, y_max):
                                if b_coef * yb <= g_lim:
                                    xm_y = min(x_max, (g_lim - b_coef * yb) // a_coef)
                                    xf = (b_coef * yb + rhs_c) // a_coef
                                    _try_opp_xy(max(0, min(xm_y, xf)), yb)
                                    _try_opp_xy(max(0, min(xm_y, xf + 1)), yb)
                            x_lim_g = min(x_max, g_lim // a_coef)
                            x_int = (g_lim + rhs_c) // (2 * a_coef)
                            for xb in (
                                max(0, min(x_lim_g, x_int)),
                                max(0, min(x_lim_g, x_int + 1)),
                            ):
                                ym_x = min(y_max, (g_lim - a_coef * xb) // b_coef)
                                yf = (a_coef * xb - rhs_c) // b_coef
                                _try_opp_xy(xb, max(0, min(ym_x, yf)))
                                _try_opp_xy(xb, max(0, min(ym_x, yf + 1)))

            # (B) Same-direction opposing 2-bucket Diophantine (`B-T10-P0-01`):
            # Solves `A*x + B*y = |base_net| - u_val - v_val` with bounded nonnegative `(x, y)`
            if (
                (best_abs_net is None or best_abs_net > 0 or best_gross > min_zero_gross)
                and base_net != 0
                and abs(base_net) <= rem_gross_cap
            ):
                opp_idx_list = list(range(n_pb, m_b)) if base_net > 0 else list(range(n_pb))
                if len(opp_idx_list) > 32:
                    opp_idx_list = opp_idx_list[:24]
                n_ob = len(opp_idx_list)
                target_mag = abs(base_net)
                for idx_a in range(n_ob):
                    if best_abs_net == 0 and best_gross <= min_zero_gross:
                        break
                    bi_1 = opp_idx_list[idx_a]
                    _, u1_v, a_c, xm_1, _, _ = all_buckets[bi_1]
                    for idx_b in range(idx_a + 1, n_ob):
                        bi_2 = opp_idx_list[idx_b]
                        _, v2_v, b_c, ym_2, _, _ = all_buckets[bi_2]
                        c_sum = target_mag - u1_v - v2_v
                        if c_sum < 0:
                            continue
                        g_s = math.gcd(a_c, b_c)
                        if (c_sum % g_s) != 0:
                            continue
                        a1, b1_r, c1_r = a_c // g_s, b_c // g_s, c_sum // g_s
                        x0_s = 0 if b1_r == 1 else (c1_r * pow(a1, -1, b1_r)) % b1_r
                        x_hi_s = min(xm_1, c1_r // a1)
                        if x_hi_s < x0_s:
                            continue
                        rem_r = c1_r - b1_r * ym_2
                        if rem_r <= 0:
                            t_lo_s = 0
                        else:
                            x_lo_s = (rem_r + a1 - 1) // a1
                            t_lo_s = 0 if x_lo_s <= x0_s else ((x_lo_s - x0_s) + b1_r - 1) // b1_r
                        t_hi_s = (x_hi_s - x0_s) // b1_r
                        if t_lo_s > t_hi_s:
                            continue
                        xv_s = x0_s + t_lo_s * b1_r
                        yv_s = (c1_r - a1 * xv_s) // b1_r
                        _record_buckets(((bi_1, xv_s), (bi_2, yv_s)), 0, min_zero_gross)
                        if best_abs_net == 0 and best_gross <= min_zero_gross:
                            break

            # (C) Stage 2a.75 (`T11-P0-01`): Multi-group reserved-2-largest Diophantine inside
            # bounded `<= 1,024` enumeration over the remaining signed-lot-notional buckets!
            if m_b >= 3 and (
                best_abs_net is None or best_abs_net > 0 or best_gross > min_zero_gross
            ):
                # Select 2 largest-cardinality buckets in one O(m_b) scan (zero `sorted()`)
                r1 = -1
                r2 = -1
                c1_max = -1
                c2_max = -1
                for k_b in range(m_b):
                    ck_b = all_buckets[k_b][3] + 2
                    if ck_b > c1_max:
                        r2, c2_max = r1, c1_max
                        r1, c1_max = k_b, ck_b
                    elif ck_b > c2_max:
                        r2, c2_max = k_b, ck_b
                other_idxs = [k_b for k_b in range(m_b) if k_b != r1 and k_b != r2]
                rem_prod = 1
                for k_o in other_idxs:
                    rem_prod *= all_buckets[k_o][3] + 2
                    if rem_prod > 1024:
                        break
                if rem_prod <= 1024:
                    s1_r, u1_r, a1_r_c, xm1_r, _, _ = all_buckets[r1]
                    s2_r, u2_r, b2_r_c, ym2_r, _, _ = all_buckets[r2]
                    opp_res2 = s1_r != s2_r
                    swapped_r = opp_res2 and (s1_r < 0)
                    if swapped_r:
                        up_r, ac_r, xm_r = u2_r, b2_r_c, ym2_r
                        vn_r, bc_r, ym_r = u1_r, a1_r_c, xm1_r
                    else:
                        up_r, ac_r, xm_r = u1_r, a1_r_c, xm1_r
                        vn_r, bc_r, ym_r = u2_r, b2_r_c, ym2_r
                    g_res = math.gcd(ac_r, bc_r)
                    a_res_red = ac_r // g_res
                    b_res_red = bc_r // g_res
                    inv_a_res = 0 if b_res_red == 1 else pow(a_res_red, -1, b_res_red)
                    n_oth = len(other_idxs)
                    chosen_oth = [-1] * n_oth

                    def _emit_res2(x1_v: int, x2_v: int, a_n_v: int, tot_g_v: int) -> None:
                        if not _is_better(a_n_v, tot_g_v):
                            return
                        sel_l: list[tuple[int, int]] = []
                        for pos_o in range(n_oth):
                            xo_v = chosen_oth[pos_o]
                            if xo_v >= 0:
                                sel_l.append((other_idxs[pos_o], xo_v))
                        if x1_v >= 0:
                            sel_l.append((r1, x1_v))
                        if x2_v >= 0:
                            sel_l.append((r2, x2_v))
                        _record_buckets(tuple(sel_l), a_n_v, tot_g_v)

                    def _dfs_res2(pos_o: int, g_used_o: int, net_acc_o: int) -> None:
                        if pos_o == n_oth:
                            res_g_cap = rem_gross_cap - g_used_o
                            g_cur = base_gross + g_used_o
                            # Triangle-inequality bound: any 0-net completion costs >= g_cur + |net|
                            if best_abs_net == 0 and (g_cur + abs(net_acc_o)) >= best_gross:
                                return
                            # Regime 1: (0, 0)
                            _emit_res2(-1, -1, abs(net_acc_o), g_cur)
                            # Regime 2: (>0, 0)
                            if u1_r <= res_g_cap and (net_acc_o * s1_r) < 0:
                                x1_lim = min(xm1_r, (res_g_cap - u1_r) // a1_r_c)
                                x1_fl = (abs(net_acc_o) - u1_r) // a1_r_c
                                x1_a = max(0, min(x1_lim, x1_fl))
                                x1_b = max(0, min(x1_lim, x1_fl + 1))
                                for x1_t in (x1_a,) if x1_a == x1_b else (x1_a, x1_b):
                                    v1_t = u1_r + a1_r_c * x1_t
                                    _emit_res2(x1_t, -1, abs(net_acc_o + s1_r * v1_t), g_cur + v1_t)
                            # Regime 3: (0, >0)
                            if u2_r <= res_g_cap and (net_acc_o * s2_r) < 0:
                                x2_lim = min(ym2_r, (res_g_cap - u2_r) // b2_r_c)
                                x2_fl = (abs(net_acc_o) - u2_r) // b2_r_c
                                x2_a = max(0, min(x2_lim, x2_fl))
                                x2_b = max(0, min(x2_lim, x2_fl + 1))
                                for x2_t in (x2_a,) if x2_a == x2_b else (x2_a, x2_b):
                                    v2_t = u2_r + b2_r_c * x2_t
                                    _emit_res2(-1, x2_t, abs(net_acc_o + s2_r * v2_t), g_cur + v2_t)
                            # Regime 4: (>0, >0)
                            g_lim_12 = res_g_cap - u1_r - u2_r
                            if g_lim_12 < 0:
                                return
                            if opp_res2:
                                rhs_v = -net_acc_o - up_r + vn_r

                                def _try_r2_opp(xc_v: int, yc_v: int) -> None:
                                    if xc_v < 0 or xc_v > xm_r or yc_v < 0 or yc_v > ym_r:
                                        return
                                    g_xy_v = ac_r * xc_v + bc_r * yc_v
                                    if g_xy_v > g_lim_12:
                                        return
                                    a_n_v = abs(ac_r * xc_v - bc_r * yc_v - rhs_v)
                                    tot_g_v = g_cur + up_r + vn_r + g_xy_v
                                    if swapped_r:
                                        _emit_res2(yc_v, xc_v, a_n_v, tot_g_v)
                                    else:
                                        _emit_res2(xc_v, yc_v, a_n_v, tot_g_v)

                                if (rhs_v % g_res) == 0:
                                    rt_res: tuple[int, ...] = (0,)
                                else:
                                    rp_r = (-rhs_v) % g_res
                                    rt_res = (rp_r, rp_r - g_res)
                                hit_ex_r = False
                                for rt_v in rt_res:
                                    cr_v = (rhs_v + rt_v) // g_res
                                    if b_res_red == 1:
                                        x0_v, y0_v = 0, -cr_v
                                    else:
                                        x0_v = (cr_v * inv_a_res) % b_res_red
                                        y0_v = (a_res_red * x0_v - cr_v) // b_res_red
                                    tl_v = max(-(x0_v // b_res_red), -(y0_v // a_res_red))
                                    th_v = min(
                                        (xm_r - x0_v) // b_res_red,
                                        (ym_r - y0_v) // a_res_red,
                                        (g_lim_12 - (ac_r * x0_v + bc_r * y0_v))
                                        // (2 * ac_r * b_res_red),
                                    )
                                    if tl_v <= th_v:
                                        _try_r2_opp(
                                            x0_v + b_res_red * tl_v, y0_v + a_res_red * tl_v
                                        )
                                        if rt_v == 0:
                                            hit_ex_r = True
                                if not hit_ex_r and (best_abs_net is None or best_abs_net > 0):
                                    for xb_v in (0, xm_r):
                                        if ac_r * xb_v <= g_lim_12:
                                            ym_x_v = min(ym_r, (g_lim_12 - ac_r * xb_v) // bc_r)
                                            yf_v = (ac_r * xb_v - rhs_v) // bc_r
                                            _try_r2_opp(xb_v, max(0, min(ym_x_v, yf_v)))
                                            _try_r2_opp(xb_v, max(0, min(ym_x_v, yf_v + 1)))
                                    for yb_v in (0, ym_r):
                                        if bc_r * yb_v <= g_lim_12:
                                            xm_y_v = min(xm_r, (g_lim_12 - bc_r * yb_v) // ac_r)
                                            xf_v = (bc_r * yb_v + rhs_v) // ac_r
                                            _try_r2_opp(max(0, min(xm_y_v, xf_v)), yb_v)
                                            _try_r2_opp(max(0, min(xm_y_v, xf_v + 1)), yb_v)
                                    xl_g_v = min(xm_r, g_lim_12 // ac_r)
                                    xi_v = (g_lim_12 + rhs_v) // (2 * ac_r)
                                    for xb_v in (
                                        max(0, min(xl_g_v, xi_v)),
                                        max(0, min(xl_g_v, xi_v + 1)),
                                    ):
                                        ym_x_v = min(ym_r, (g_lim_12 - ac_r * xb_v) // bc_r)
                                        yf_v = (ac_r * xb_v - rhs_v) // bc_r
                                        _try_r2_opp(xb_v, max(0, min(ym_x_v, yf_v)))
                                        _try_r2_opp(xb_v, max(0, min(ym_x_v, yf_v + 1)))
                            elif (net_acc_o * s1_r) < 0:
                                c_sum_r = abs(net_acc_o) - u1_r - u2_r
                                if c_sum_r < 0:
                                    _emit_res2(0, 0, -c_sum_r, g_cur + u1_r + u2_r)
                                    return
                                if (c_sum_r % g_res) == 0:
                                    rt_s: tuple[int, ...] = (0,)
                                else:
                                    rp_s = (-c_sum_r) % g_res
                                    rt_s = (rp_s, rp_s - g_res)
                                hit_ex_s = False
                                for rt_v in rt_s:
                                    c_tv = c_sum_r + rt_v
                                    if c_tv < 0 or c_tv > g_lim_12:
                                        continue
                                    c1_rv = c_tv // g_res
                                    x0_sv = 0 if b_res_red == 1 else (c1_rv * inv_a_res) % b_res_red
                                    xh_sv = min(xm1_r, c1_rv // a_res_red)
                                    if xh_sv < x0_sv:
                                        continue
                                    rm_rv = c1_rv - b_res_red * ym2_r
                                    if rm_rv <= 0:
                                        tl_sv = 0
                                    else:
                                        xl_sv = (rm_rv + a_res_red - 1) // a_res_red
                                        tl_sv = (
                                            0
                                            if xl_sv <= x0_sv
                                            else ((xl_sv - x0_sv) + b_res_red - 1) // b_res_red
                                        )
                                    th_sv = (xh_sv - x0_sv) // b_res_red
                                    if tl_sv <= th_sv:
                                        xv_sv = x0_sv + tl_sv * b_res_red
                                        yv_sv = (c1_rv - a_res_red * xv_sv) // b_res_red
                                        _emit_res2(
                                            xv_sv, yv_sv, abs(rt_v), g_cur + u1_r + u2_r + c_tv
                                        )
                                        if rt_v == 0:
                                            hit_ex_s = True
                                if not hit_ex_s and (best_abs_net is None or best_abs_net > 0):
                                    for xb_s in (0, min(xm1_r, g_lim_12 // a1_r_c)):
                                        ym_s = min(ym2_r, (g_lim_12 - a1_r_c * xb_s) // b2_r_c)
                                        yf_s = (c_sum_r - a1_r_c * xb_s) // b2_r_c
                                        for yc_s in (
                                            max(0, min(ym_s, yf_s)),
                                            max(0, min(ym_s, yf_s + 1)),
                                        ):
                                            g12_s = a1_r_c * xb_s + b2_r_c * yc_s
                                            if g12_s <= g_lim_12:
                                                _emit_res2(
                                                    xb_s,
                                                    yc_s,
                                                    abs(g12_s - c_sum_r),
                                                    g_cur + u1_r + u2_r + g12_s,
                                                )
                                    for yb_s in (0, min(ym2_r, g_lim_12 // b2_r_c)):
                                        xm_s = min(xm1_r, (g_lim_12 - b2_r_c * yb_s) // a1_r_c)
                                        xf_s = (c_sum_r - b2_r_c * yb_s) // a1_r_c
                                        for xc_s in (
                                            max(0, min(xm_s, xf_s)),
                                            max(0, min(xm_s, xf_s + 1)),
                                        ):
                                            g12_s = a1_r_c * xc_s + b2_r_c * yb_s
                                            if g12_s <= g_lim_12:
                                                _emit_res2(
                                                    xc_s,
                                                    yb_s,
                                                    abs(g12_s - c_sum_r),
                                                    g_cur + u1_r + u2_r + g12_s,
                                                )
                            return

                        k_o_cur = other_idxs[pos_o]
                        so_c, uo_c, sto_c, xmo_c, _, _ = all_buckets[k_o_cur]
                        chosen_oth[pos_o] = -1
                        _dfs_res2(pos_o + 1, g_used_o, net_acc_o)
                        for xo_v in range(xmo_c + 1):
                            vo_v = uo_c + sto_c * xo_v
                            gn_o = g_used_o + vo_v
                            if gn_o > rem_gross_cap:
                                break
                            chosen_oth[pos_o] = xo_v
                            _dfs_res2(pos_o + 1, gn_o, net_acc_o + so_c * vo_v)

                    _dfs_res2(0, 0, base_net)

            if best_deferred is not None and _is_better(best_deferred[1], best_deferred[2]):
                q_def = q_co_base.copy()
                for bi_d, xv_d in best_deferred[0]:
                    for i_d, q_d in _expand_bucket(all_buckets[bi_d], xv_d):
                        q_def[i_d] = q_d
                if us_margin_check_fn is None or us_margin_check_fn(q_def):
                    best_abs_net = best_deferred[1]
                    best_gross = best_deferred[2]
                    best_q_dense = q_def
                    best_changes = None

            # (D) Stage 2a.9 (`B-T13-P1-01`): Exact 1-reserved-coordinate nonzero-residual
            # search inside `<= 1,024` outer-combination budget when exact `$0` net was not hit!
            if m_b >= 2 and (best_abs_net is None or best_abs_net > 0):
                r_big = 0
                c_big = all_buckets[0][3] + 2
                for k_b in range(1, m_b):
                    ck_b = all_buckets[k_b][3] + 2
                    if ck_b > c_big:
                        r_big, c_big = k_b, ck_b
                rem_prod_1 = 1
                for k_b in range(m_b):
                    if k_b == r_big:
                        continue
                    rem_prod_1 *= all_buckets[k_b][3] + 2
                    if rem_prod_1 > 1024:
                        break
                if rem_prod_1 <= 1024:
                    ran_exact_res1 = True
                    best_deferred = None
                    oth1_idxs = [k_b for k_b in range(m_b) if k_b != r_big]
                    sb_1, ub_1, svb_1, xmb_1, _, _ = all_buckets[r_big]
                    n_o1 = len(oth1_idxs)
                    chosen_o1 = [-1] * n_o1

                    def _emit_res1(xb_v: int, a_n_v: int, tot_g_v: int) -> None:
                        if not _is_better(a_n_v, tot_g_v):
                            return
                        sel_l: list[tuple[int, int]] = []
                        for pos_1 in range(n_o1):
                            xo_1 = chosen_o1[pos_1]
                            if xo_1 >= 0:
                                sel_l.append((oth1_idxs[pos_1], xo_1))
                        if xb_v >= 0:
                            sel_l.append((r_big, xb_v))
                        _record_buckets(tuple(sel_l), a_n_v, tot_g_v)

                    def _dfs_res1(pos_1: int, g_used_1: int, net_acc_1: int) -> None:
                        if pos_1 == n_o1:
                            res_g_1 = rem_gross_cap - g_used_1
                            g_cur_1 = base_gross + g_used_1
                            _emit_res1(-1, abs(net_acc_1), g_cur_1)
                            if ub_1 <= res_g_1 and (net_acc_1 * sb_1) < 0:
                                x_lim_1 = min(xmb_1, (res_g_1 - ub_1) // svb_1)
                                x_fl_1 = (abs(net_acc_1) - ub_1) // svb_1
                                x_lo_1 = max(0, min(x_lim_1, x_fl_1))
                                x_hi_1 = max(0, min(x_lim_1, x_fl_1 + 1))
                                for xb_t in (x_lo_1,) if x_lo_1 == x_hi_1 else (x_lo_1, x_hi_1):
                                    vb_t = ub_1 + svb_1 * xb_t
                                    _emit_res1(xb_t, abs(net_acc_1 + sb_1 * vb_t), g_cur_1 + vb_t)
                            return

                        k_o1 = oth1_idxs[pos_1]
                        so_1, uo_1, sto_1, xmo_1, _, _ = all_buckets[k_o1]
                        chosen_o1[pos_1] = -1
                        _dfs_res1(pos_1 + 1, g_used_1, net_acc_1)
                        for xo_1 in range(xmo_1 + 1):
                            vo_1 = uo_1 + sto_1 * xo_1
                            gn_1 = g_used_1 + vo_1
                            if gn_1 > rem_gross_cap:
                                break
                            chosen_o1[pos_1] = xo_1
                            _dfs_res1(pos_1 + 1, gn_1, net_acc_1 + so_1 * vo_1)

                    _dfs_res1(0, 0, base_net)
                    if best_deferred is not None and _is_better(best_deferred[1], best_deferred[2]):
                        q_def1 = q_co_base.copy()
                        for bi_d, xv_d in best_deferred[0]:
                            for i_d, q_d in _expand_bucket(all_buckets[bi_d], xv_d):
                                q_def1[i_d] = q_d
                        if us_margin_check_fn is None or us_margin_check_fn(q_def1):
                            best_abs_net = best_deferred[1]
                            best_gross = best_deferred[2]
                            best_q_dense = q_def1
                            best_changes = None

        # Stage 2b: Compressed bounded `<= 1,024`-combo DFS fallback when `rem_prod_1 > 1,024`
        if (
            rem_gross_cap > 0
            and not ran_exact_res1
            and len(open_cands) >= 2
            and (best_abs_net is None or best_abs_net > 0)
        ):
            val_lists: list[list[int]] = []
            full_prod = 1
            for _, _, _, _, c_i, _ in open_cands:
                full_prod *= c_i + 1
                if full_prod > 1024:
                    break
            if full_prod <= 1024:
                ran_full_dfs = True
                for _, _, f_op, l_i, c_i, _ in open_cands:
                    val_lists.append([0] + [f_op + s * l_i for s in range(c_i)])
            else:
                comp_prod = 1
                for _, s_op, f_op, l_i, c_i, m_i in open_cands:
                    lvl = [0, f_op]
                    if base_net * s_op < 0:
                        s_tgt = (abs(base_net) // m_i - f_op) // l_i
                        for s_c in (s_tgt, s_tgt + 1):
                            if 0 <= s_c < c_i:
                                v_c = f_op + s_c * l_i
                                if v_c not in lvl:
                                    lvl.append(v_c)
                    v_max = f_op + (c_i - 1) * l_i
                    if v_max not in lvl:
                        lvl.append(v_max)
                    comp_prod *= len(lvl)
                    if comp_prod > 1024:
                        val_lists = []
                        break
                    val_lists.append(lvl)
            if val_lists:
                m_oc = len(open_cands)
                chosen_op = [0] * m_oc

                def _dfs_hedge(pos: int, g_used: int, net_acc: int) -> None:
                    nonlocal best_abs_net, best_gross, best_changes, best_q_dense
                    if pos == m_oc:
                        a_net = abs(net_acc)
                        tot_g = base_gross + g_used
                        if _is_better(a_net, tot_g):
                            chg_list: list[tuple[int, int]] = []
                            for k_c in range(m_oc):
                                ok_v = chosen_op[k_c]
                                if ok_v > 0:
                                    i_k = open_cands[k_c][0]
                                    s_k = open_cands[k_c][1]
                                    chg_list.append((i_k, int(q_co_base[i_k]) + s_k * ok_v))
                            chg_t = tuple(chg_list)
                            if _us_margin_delta_ok(chg_t):
                                best_abs_net = a_net
                                best_gross = tot_g
                                best_changes = chg_t
                                best_q_dense = None
                        return
                    _, s_p, _, _, _, m_p = open_cands[pos]
                    for ov in val_lists[pos]:
                        g_next = g_used + ov * m_p
                        if g_next > rem_gross_cap:
                            continue
                        chosen_op[pos] = ov
                        _dfs_hedge(pos + 1, g_next, net_acc + s_p * ov * m_p)

                _dfs_hedge(0, 0, base_net)

        is_exhaustive = (
            (best_abs_net == 0)
            or (len(open_cands) <= 1)
            or (m_b <= 1)
            or ran_exact_res1
            or ran_full_dfs
        )
        return (
            best_abs_net,
            best_gross,
            best_changes,
            best_q_dense,
            q_co_base,
            base_gross,
            base_net,
            rem_gross_cap,
            open_cands,
            is_exhaustive,
        )

    def _materialize_grouped_winner(
        win_chgs: tuple[tuple[int, int], ...] | None,
        win_dense: np.ndarray | None,
        q_co_ref: np.ndarray,
    ) -> np.ndarray | None:
        if win_chgs is not None:
            cand_win = q_co_ref.copy()
            for i_w, q_w in win_chgs:
                cand_win[i_w] = q_w
            if us_margin_check_fn is None or us_margin_check_fn(cand_win):
                return cand_win
            return None
        return win_dense

    # T11-P1-01 + B-T12-P1-01: Whenever dollar-neutral execution breaches gross cap (whether
    # `pre_trim_net` is nonzero OR initially zero!), attempt order-invariant recovery (Stage 0
    # single reduction on `q_pre_trim`, then bounded grouped solver) BEFORE index-dependent Step-1
    # sequential gross trimming, committing pre-Step-1 whenever exact `$0` net is achieved OR the
    # bounded grouped search was exhaustive (preserving Stage 2a fallback for non-exhaustive N).
    pre_step1_solved = False
    grouped_cache: tuple[Any, ...] | None = None
    if dn_exec and pre_trim_gross > gross_cap_exec_femto:
        st0_pre = _try_stage0_pretrim()
        if st0_pre is not None:
            q_cand_arr = st0_pre[1]
            blocked_reasons = list(blocked_reasons_pre_a25)
            for i in range(n):
                if int(q_cand_arr[i]) != int(q_pre_trim[i]):
                    blocked_reasons[i] = "EXEC_DN_CAP_TRIMMED"
            pre_step1_solved = True
        else:
            grouped_cache = _run_order_invariant_grouped_solver()
            if (
                grouped_cache is not None
                and grouped_cache[0] is not None
                and (grouped_cache[0] == 0 or bool(grouped_cache[9]))
            ):
                q_pre_win = _materialize_grouped_winner(
                    grouped_cache[2], grouped_cache[3], grouped_cache[4]
                )
                if q_pre_win is not None:
                    q_cand_arr = q_pre_win
                    blocked_reasons = list(blocked_reasons_pre_a25)
                    for i in range(n):
                        if int(q_cand_arr[i]) != int(q_pre_trim[i]):
                            blocked_reasons[i] = "EXEC_DN_CAP_TRIMMED"
                    pre_step1_solved = True

    # Step 1 (`O(N)`): Cap discretionary expanding slices against remaining execution-time gross!
    post_gross_exec = pre_trim_gross
    if not pre_step1_solved and post_gross_exec > gross_cap_exec_femto:
        excess_g = post_gross_exec - gross_cap_exec_femto
        for i in range(n):
            if excess_g <= 0:
                break
            qb = int(qty_after_pre_liq[i])
            qc = int(q_cand_arr[i])
            mk_i = int(open_marks_all[i])
            if qc == 0 or mk_i <= 0:
                continue
            qp = qb + qc
            is_sign_flip = qb != 0 and (qb * qp < 0)
            open_mag = abs(qp) if is_sign_flip else max(0, abs(qp) - abs(qb))
            if open_mag <= 0:
                continue  # pure closing/reducing slice -> NEVER shrink!
            max_trim_q = open_mag
            if st.domain == "CN":
                lot_i, min_i = cn_board_lot_and_min_micro(boards[i])
            else:
                lot_i, min_i = int(lots[i]), 0
            max_lots = max_trim_q // lot_i
            val_lot = lot_i * mk_i
            new_qc = qc
            if max_lots > 0 and val_lot > 0:
                take_lots = min(max_lots, (excess_g + val_lot - 1) // val_lot)
                trim_q = take_lots * lot_i
                new_qc = qc - trim_q if qp > 0 else qc + trim_q
                if st.domain == "CN" and 0 < new_qc < min_i:
                    new_qc = 0
                excess_g -= (abs(qp) - abs(qb + new_qc)) * mk_i
            # B-T07-P0-01: If an odd-lot sign-flip remainder still breaches gross cap, keep -qb!
            if excess_g > 0 and is_sign_flip:
                qp_rem = qb + new_qc
                if qb * qp_rem < 0:
                    new_qc = -qb
                    excess_g -= abs(qp_rem) * mk_i
            if new_qc != qc:
                q_cand_arr[i] = new_qc
                if st.domain == "CN" and qc > 0 and (qc * mk_i) > max(cash, 0):
                    blocked_reasons[i] = "CN_CASH_CAPPED"
                else:
                    blocked_reasons[i] = "EXEC_GROSS_CAP_TRIMMED"

    # Step 2 (`O(N)`): Re-check execution-time neutrality; prevent discretionary worsening!
    pre_net_exec = 0
    post_net_exec = 0
    net_close_only_exec = 0
    if dn_exec and not pre_step1_solved:
        for i in range(n):
            qb = int(qty_after_pre_liq[i])
            qc = int(q_cand_arr[i])
            mk_i = int(open_marks_all[i])
            qp = qb + qc
            pre_net_exec += qb * mk_i
            post_net_exec += qp * mk_i
            is_sf = qb != 0 and (qb * qp < 0)
            if is_sf:
                has_sign_flip_exec = True
                q_co_i = -qb
            elif abs(qp) > abs(qb):
                q_co_i = 0
            else:
                q_co_i = qc
            net_close_only_exec += (qb + q_co_i) * mk_i
    # B-T07-P1-01: For sign-flip reversals, evaluate neutrality against the executable closing-only
    # baseline so halted hedges cannot reopen unmatched exposure on imbalanced inventory (while
    # preserving ordinary non-reversal recall/locate semantics).
    ref_net_exec = (
        min(abs(pre_net_exec), abs(net_close_only_exec))
        if has_sign_flip_exec
        else abs(pre_net_exec)
    )
    step2_ran = False
    dn_fixed = False
    if (
        dn_exec
        and not pre_step1_solved
        and post_net_exec != 0
        and abs(post_net_exec) > ref_net_exec
    ):
        step2_ran = True
        exc_sgn = 1 if post_net_exec > 0 else -1
        need_dn = abs(post_net_exec)
        # (idx, lot, val_lot, max_lots, is_odd_sf, qb, open_mag, mk_i)
        elig_dn_exp: list[tuple[int, int, int, int, bool, int, int, int]] = []
        for i in range(n):
            qb = int(qty_after_pre_liq[i])
            qc = int(q_cand_arr[i])
            mk_i = int(open_marks_all[i])
            if qc == 0 or mk_i <= 0:
                continue
            qp = qb + qc
            is_sign_flip = qb != 0 and (qb * qp < 0)
            open_mag = abs(qp) if is_sign_flip else max(0, abs(qp) - abs(qb))
            if open_mag <= 0 or (qp * exc_sgn) <= 0:
                continue
            lot_i = int(lots[i])
            max_lots = open_mag // lot_i
            val_lot = lot_i * mk_i
            is_odd_sf = is_sign_flip and (open_mag % lot_i) != 0
            if (max_lots > 0 and val_lot > 0) or is_odd_sf:
                elig_dn_exp.append((i, lot_i, val_lot, max_lots, is_odd_sf, qb, open_mag, mk_i))

        # Exact 1-asset trim on excess-side expansions + odd-lot full closure `-qb` (`T08-P1-01`)
        for idx_e, lot_e, val_e, max_k, is_odd_sf, qb_e, open_m_e, mk_e in elig_dn_exp:
            if max_k > 0 and val_e > 0 and (need_dn % val_e) == 0:
                k_need = need_dn // val_e
                if 1 <= k_need <= max_k:
                    q_cand_arr[idx_e] = int(q_cand_arr[idx_e]) - exc_sgn * k_need * lot_e
                    blocked_reasons[idx_e] = "EXEC_DN_CAP_TRIMMED"
                    post_net_exec = 0
                    dn_fixed = True
                    break
            if is_odd_sf and (open_m_e * mk_e) == need_dn:
                q_cand_arr[idx_e] = -qb_e
                blocked_reasons[idx_e] = "EXEC_DN_CAP_TRIMMED"
                post_net_exec = 0
                dn_fixed = True
                break
        # Exact 2-asset complement hash on excess-side expansions + odd-lot full closures (`O(N)`)
        if not dn_fixed:
            seen_dn: dict[int, tuple[int, int, bool, int]] = {}
            for idx_e, lot_e, val_e, max_k, is_odd_sf, qb_e, open_m_e, mk_e in elig_dn_exp:
                steps_e: list[tuple[int, int, bool]] = []
                if max_k > 0 and val_e > 0:
                    steps_e.append((lot_e, val_e, False))
                if is_odd_sf:
                    steps_e.append((open_m_e, open_m_e * mk_e, True))
                matched_pair = False
                for step_q_e, step_v_e, is_close_e in steps_e:
                    comp = need_dn - step_v_e
                    if comp > 0 and comp in seen_dn:
                        j_e, step_q_j, is_close_j, qb_j = seen_dn[comp]
                        if j_e != idx_e:
                            q_cand_arr[j_e] = (
                                -qb_j if is_close_j else int(q_cand_arr[j_e]) - exc_sgn * step_q_j
                            )
                            q_cand_arr[idx_e] = (
                                -qb_e if is_close_e else int(q_cand_arr[idx_e]) - exc_sgn * step_q_e
                            )
                            blocked_reasons[j_e] = "EXEC_DN_CAP_TRIMMED"
                            blocked_reasons[idx_e] = "EXEC_DN_CAP_TRIMMED"
                            post_net_exec = 0
                            dn_fixed = True
                            matched_pair = True
                            break
                if matched_pair:
                    break
                for step_q_e, step_v_e, is_close_e in steps_e:
                    if step_v_e not in seen_dn:
                        seen_dn[step_v_e] = (idx_e, step_q_e, is_close_e, qb_e)
        # Monotone greedy trim on excess-side expansions + odd-lot full closures (`O(N)`)
        if not dn_fixed:
            rem_need = need_dn
            for idx_e, lot_e, val_e, max_k, is_odd_sf, qb_e, open_m_e, mk_e in elig_dn_exp:
                if rem_need <= 0:
                    break
                k_take = min(max_k, rem_need // val_e) if (max_k > 0 and val_e > 0) else 0
                if k_take > 0:
                    q_cand_arr[idx_e] = int(q_cand_arr[idx_e]) - exc_sgn * k_take * lot_e
                    blocked_reasons[idx_e] = "EXEC_DN_CAP_TRIMMED"
                    rem_need -= k_take * val_e
                if is_odd_sf and k_take == max_k:
                    tail_val = (open_m_e - max_k * lot_e) * mk_e
                    if 0 < tail_val <= rem_need:
                        q_cand_arr[idx_e] = -qb_e
                        blocked_reasons[idx_e] = "EXEC_DN_CAP_TRIMMED"
                        rem_need -= tail_val
            post_net_exec = exc_sgn * rem_need
        # If discretionary openings STILL worsen neutrality, keep closing-only slices!
        if post_net_exec != 0 and abs(post_net_exec) > ref_net_exec:
            q_close_only = q_cand_arr.copy()
            for i in range(n):
                qb = int(qty_after_pre_liq[i])
                qc = int(q_close_only[i])
                qp = qb + qc
                is_sign_flip = qb != 0 and (qb * qp < 0)
                if is_sign_flip or abs(qp) > abs(qb):
                    q_close_only[i] = -qb if is_sign_flip else 0
            net_close_only = sum(
                (int(qty_after_pre_liq[i]) + int(q_close_only[i])) * int(open_marks_all[i])
                for i in range(n)
            )
            if abs(net_close_only) < abs(post_net_exec):
                for i in range(n):
                    if int(q_close_only[i]) != int(q_cand_arr[i]):
                        blocked_reasons[i] = "EXEC_DN_CAP_TRIMMED"
                q_cand_arr = q_close_only
                post_net_exec = net_close_only

    # Post-Step-2 hedge retention recovery fallback (`T08-P0-01` + `B-T14-P0-01` + `B-T15-P0-01` +
    # `B-T15-P1-01` + `#1379`/`#1387`): treats Step-2 greedy outcomes (including exact-zero) as
    # incumbents for order-invariant minimum-gross comparison, and under slack gross caps
    # (`grouped_cache is None`) recovers attainable neutrality across mixed opening directions,
    # crossed opening gaps, zero closing-only non-reversal rotations, and same-sign `<= |net_co|`
    # residuals while strictly preserving `TB:1823`/`TB:1835` recall/locate semantics,
    # `B-T07-P1-01` worsening guards, and Pre-Step-1 exhaustive-commit contracts (`B:5440`/`5389`).
    greedy_incumbent = step2_ran and not dn_fixed
    if (
        dn_exec
        and not pre_step1_solved
        and (
            greedy_incumbent
            or (
                post_net_exec != 0
                and (
                    abs(post_net_exec) > ref_net_exec
                    or (
                        grouped_cache is None
                        and (
                            (has_long_open and has_short_open)
                            or post_net_exec * net_close_only_exec < 0
                            or (not has_sign_flip_exec and net_close_only_exec == 0)
                            or (
                                net_close_only_exec != 0
                                and abs(post_net_exec) <= abs(net_close_only_exec)
                            )
                        )
                    )
                )
            )
        )
    ):
        cur_gross = sum(
            abs(int(qty_after_pre_liq[i]) + int(q_cand_arr[i])) * int(open_marks_all[i])
            for i in range(n)
        )
        best_abs_post = abs(post_net_exec)
        best_gross_post = cur_gross
        best_q_post: np.ndarray | None = None
        if grouped_cache is None:
            st0_post = _try_stage0_pretrim(best_abs_post, best_gross_post)
            if st0_post is not None:
                best_abs_post = 0
                best_gross_post = st0_post[0]
                best_q_post = st0_post[1]
            if best_abs_post > 0 or greedy_incumbent:
                grouped_cache = _run_order_invariant_grouped_solver()
        if grouped_cache is not None:
            (
                g_abs_n,
                g_gross,
                g_chgs,
                g_dense,
                q_co_ref,
                _,
                base_net_ref,
                rem_gc_ref,
                oc_ref,
                _,
            ) = grouped_cache
            if g_abs_n is not None and (
                g_abs_n < best_abs_post or (g_abs_n == best_abs_post and g_gross < best_gross_post)
            ):
                q_gw = _materialize_grouped_winner(g_chgs, g_dense, q_co_ref)
                if q_gw is not None:
                    best_abs_post = g_abs_n
                    best_gross_post = g_gross
                    best_q_post = q_gw
            # Stage 2a (`O(N)`): Greedy opposing multi-opening fallback (handles large N when
            # bounded exact stages could not reach `<= ref_net_exec`)
            if best_abs_post > ref_net_exec and len(oc_ref) >= 2 and base_net_ref != 0:
                q_gr = q_co_ref.copy()
                rem_n = base_net_ref
                rem_g = rem_gc_ref
                for i_c, s_op, f_op, l_i, c_i, m_i in oc_ref:
                    if rem_n == 0 or rem_g <= 0 or (rem_n * s_op) >= 0:
                        continue
                    max_q_g = rem_g // m_i
                    if f_op > max_q_g:
                        continue
                    max_s_g = min(c_i - 1, (max_q_g - f_op) // l_i)
                    s_fl = (abs(rem_n) // m_i - f_op) // l_i
                    best_ov = 0
                    best_rn = abs(rem_n)
                    for s_try in (
                        max(0, min(max_s_g, s_fl)),
                        max(0, min(max_s_g, s_fl + 1)),
                    ):
                        ov = f_op + s_try * l_i
                        rn = abs(rem_n + s_op * ov * m_i)
                        if rn < best_rn:
                            best_rn = rn
                            best_ov = ov
                    if best_ov > 0:
                        q_gr[i_c] = int(q_co_ref[i_c]) + s_op * best_ov
                        rem_n += s_op * best_ov * m_i
                        rem_g -= best_ov * m_i
                gr_g = gross_cap_exec_femto - rem_g
                a_gr = abs(rem_n)
                if a_gr < best_abs_post or (a_gr == best_abs_post and gr_g < best_gross_post):
                    if us_margin_check_fn is None or us_margin_check_fn(q_gr):
                        best_q_post = q_gr
        if best_q_post is not None:
            q_cand_arr = best_q_post
            blocked_reasons = list(blocked_reasons_pre_a25)
            for i in range(n):
                if int(q_cand_arr[i]) != int(q_pre_trim[i]):
                    blocked_reasons[i] = "EXEC_DN_CAP_TRIMMED"

    # Pass A3: Commit fills, terminal delisting, & US borrow/SSR updates
    for i in range(n):
        q_i = int(q_cand_arr[i])
        op = int(exec_view.open_px_i64[i])
        cl = int(eff_close_px[i])

        if q_i != 0:
            adv_m = int(exec_view.adv_micro_exec[i])
            sig_i = int(sig[i])
            hp = int(st.ow_perm_q32[i])
            ht = int(st.ow_trans_q32[i])
            signed_notional, abs_notional, fee_i, zp, zt, raw_px_i = _quote_trade_cost(
                i, q_i, op, adv_m, sig_i, hp, ht
            )
            # CN V15_MARGIN_CASH hard non-negative cash guard on BOTH buys AND sells (`B-P1-04`!)
            if st.domain == "CN" and (signed_notional + fee_i) > cash:
                if q_i > 0:
                    lot_m, min_m = cn_board_lot_and_min_micro(boards[i])
                    avail_cash = max(cash, 0)
                    k_lo = 0
                    k_hi = q_i // lot_m
                    best_q = 0
                    best_tuple: tuple[int, int, int, int, int, int] | None = None
                    while k_lo <= k_hi:
                        k_mid = (k_lo + k_hi) // 2
                        q_try = k_mid * lot_m
                        if q_try < min_m:
                            if k_mid == 0:
                                k_lo = 1
                            else:
                                k_lo = k_mid + 1
                            continue
                        qt = _quote_trade_cost(i, q_try, op, adv_m, sig_i, hp, ht)
                        if (qt[0] + qt[2]) <= avail_cash:
                            best_q = q_try
                            best_tuple = qt
                            k_lo = k_mid + 1
                        else:
                            k_hi = k_mid - 1
                    q_i = best_q
                    blocked_reasons[i] = "CN_CASH_CAPPED"
                    if best_tuple is not None:
                        signed_notional, abs_notional, fee_i, zp, zt, raw_px_i = best_tuple
                else:
                    # Sell proceeds net of fees would push CN cash < 0 -> block fail-closed!
                    q_i = 0
                    blocked_reasons[i] = "CN_CASH_CAPPED"

        if q_i != 0:
            cash -= signed_notional + fee_i
            bar_fees_femto += fee_i
            gross_notional_femto += abs_notional
            st.qty_micro[i] = int(st.qty_micro[i]) + q_i
            if st.domain == "CN" and q_i > 0 and st.cn_locked_buy_today_micro is not None:
                st.cn_locked_buy_today_micro[i] = int(st.cn_locked_buy_today_micro[i]) + q_i
            st.ow_perm_q32[i] = zp
            st.ow_trans_q32[i] = zt
            exec_dq_arr[i] = q_i
            fill_raw_px[i] = raw_px_i
            exec_fill_to_close_pnl_femto += q_i * cl - signed_notional
            consumed_pov_today[i] += abs(q_i)
            rem_part_exec[i] = max(0, int(max_part_exec[i]) - consumed_pov_today[i])

        # Close-of-bar terminal delisting / Shumway / dead-token settlement (`#985 P0-01` cured!)
        if bool(exec_view.delist_terminal_mask[i]) and int(st.qty_micro[i]) != 0:
            tier = int(exec_view.delist_shumway_tier[i])
            if tier == SHUMWAY_EXPLICIT:
                rec_px = int(exec_view.delist_recovery_px_i64[i])
                if rec_px < 0:
                    raise ValueError(f"NEGATIVE_DELIST_RECOVERY_PX at i={i}: {rec_px}")
            elif tier == SHUMWAY_MINUS_30:
                rec_px = (int(prev_px_snap[i]) * 70) // 100
            elif tier == SHUMWAY_MINUS_55:
                rec_px = (int(prev_px_snap[i]) * 45) // 100
            elif tier == SHUMWAY_MINUS_100:
                rec_px = 0
            else:
                raise ValueError(f"INVALID_SHUMWAY_TIER: {tier}")
            q_del = int(st.qty_micro[i])
            settle_cash = q_del * rec_px
            cash += settle_cash
            bar_delist_cash_femto += settle_cash - q_del * cl
            st.qty_micro[i] = 0
            if st.domain == "CN" and st.cn_locked_buy_today_micro is not None:
                st.cn_locked_buy_today_micro[i] = 0

        # US short borrow fee (ACT/360) + intraday `-10%` SEC Rule 201 SSR trigger update
        if st.domain == "US":
            if int(st.qty_micro[i]) < 0 and brw_arr is not None and cl > 0:
                brw_bps = float(brw_arr[i])
                rate_ppb = round((brw_bps * 1e-4 / 360.0) * float(accrual_days_i) * RATE_PPB_SCALE)
                sh_not = abs(int(st.qty_micro[i])) * cl
                b_fee = (sh_not * rate_ppb) // RATE_PPB_SCALE
                cash -= b_fee
                bar_borrow_femto += b_fee
            if us_check_ssr_trigger(int(prev_px_snap[i]), int(exec_view.low_px_i64[i])) or (
                op > 0 and us_check_ssr_trigger(int(prev_px_snap[i]), op)
            ):
                if st.us_ssr_until_session_id is None:
                    st.us_ssr_until_session_id = np.full(n, -1, dtype=np.int64)
                st.us_ssr_until_session_id[i] = max(
                    int(st.us_ssr_until_session_id[i]), int(exec_view.session_id) + 1
                )

    # Committed post-open exposure receipts (`B-T06-P1-02`: computed AFTER final CN cash clipping!)
    exec_post_open_gross_femto = sum(
        abs(int(qty_after_pre_liq[i]) + int(exec_dq_arr[i])) * int(open_marks_all[i])
        for i in range(n)
    )
    exec_post_open_net_femto = sum(
        (int(qty_after_pre_liq[i]) + int(exec_dq_arr[i])) * int(open_marks_all[i]) for i in range(n)
    )

    # Pass B (CRYPTO): persisted entry-price basis + arbitrary-precision cumulative funding,
    # single daily POV budget, exact rational `P_liq`/`P_bank`, & `1x` short liquidation!
    if st.domain == "CRYPTO":
        gross_post_open_femto = sum(
            abs(int(st.qty_micro[i]))
            * int(
                exec_view.open_px_i64[i] if int(exec_view.open_px_i64[i]) > 0 else prev_px_snap[i]
            )
            for i in range(n)
        )
        eff_crypto_lev = (
            float(crypto_leverage)
            if crypto_leverage is not None
            else max(
                1.0,
                float(max(gross_prev_femto, gross_post_open_femto)) / float(max(nav_prev, 1)),
            )
        )
        lev_frac = Fraction(str(eff_crypto_lev))
        cliq_frac = Fraction(CRYPTO_LIQ_FEE_PPB, RATE_PPB_SCALE)
        for i in range(n):
            q_pos = int(st.qty_micro[i])
            if q_pos == 0:
                ep_state[i] = 0
                cum_fund[i] = 0
                continue
            q_prev_i = int(qty_after_pre_liq[i])
            q_exec_i = int(exec_dq_arr[i])
            op_i = int(exec_view.open_px_i64[i])
            op_ref_i = (
                int(fill_raw_px[i])
                if int(fill_raw_px[i]) > 0
                else (op_i if op_i > 0 else int(prev_px_snap[i]))
            )
            # Fresh open or sign flip ALWAYS binds actual execution price (`B-T02-P0-03`)!
            if q_prev_i == 0 or (q_prev_i * q_pos < 0):
                ep_state[i] = op_ref_i
                cum_fund[i] = 0
            else:
                if cr_ep_arr is not None:
                    if (
                        st.crypto_entry_px_i64 is not None
                        and int(st.crypto_entry_px_i64[i]) > 0
                        and int(cr_ep_arr[i]) != int(st.crypto_entry_px_i64[i])
                    ):
                        raise ValueError("CRYPTO_ENTRY_PX_STATE_MISMATCH")
                    if st.crypto_entry_px_i64 is None or int(ep_state[i]) <= 0:
                        ep_state[i] = int(cr_ep_arr[i])
                if int(ep_state[i]) <= 0:
                    ep_state[i] = int(prev_px_snap[i])
                if q_exec_i != 0 and (q_prev_i * q_exec_i > 0):
                    ep_old = int(ep_state[i])
                    ep_state[i] = (abs(q_prev_i) * ep_old + abs(q_exec_i) * op_ref_i) // abs(q_pos)
                elif q_exec_i != 0 and abs(q_pos) < abs(q_prev_i):
                    cum_fund[i] = trunc0_div_int(cum_fund[i] * abs(q_pos), abs(q_prev_i))

            cl = int(eff_close_px[i])
            if exec_view.crypto_funding_rate_ppb is not None and cl > 0:
                fr_ppb = int(exec_view.crypto_funding_rate_ppb[i])
                signed_not = q_pos * cl
                fund_pay = trunc0_div_int(signed_not * fr_ppb, RATE_PPB_SCALE)
                cash -= fund_pay
                bar_funding_femto += fund_pay
                cum_fund[i] = cum_fund[i] + fund_pay

            # Exact rational `P_liq`/`P_bank` check (`> 1x` longs OR ANY short including `1x`!)
            side_i: Literal[1, -1] = 1 if q_pos > 0 else -1
            if eff_crypto_lev > 1.0 + 1e-9 or side_i == -1:
                ep_i64 = int(ep_state[i])
                not_usd = (abs(q_pos) * ep_i64) / float(FEMTO_SCALE)
                ep_frac = Fraction(ep_i64, PRICE_TICK_SCALE)
                fund_frac = Fraction(cum_fund[i], abs(q_pos) * PRICE_TICK_SCALE)
                p_liq_frac, p_bank_frac, _ = _crypto_isolated_liq_bank_fractions(
                    ep_f=ep_frac,
                    lev_f=lev_frac,
                    side=side_i,
                    notional_usd=not_usd,
                    fund_f=fund_frac,
                    cliq_f=cliq_frac,
                )
                low_i = int(exec_view.low_px_i64[i])
                high_i = int(exec_view.high_px_i64[i]) if exec_view.high_px_i64 is not None else 0
                if side_i == 1:
                    cands_l = [x for x in (op_i, low_i, cl) if x > 0]
                    breach_px = min(cands_l) if cands_l else cl
                    breach_f = Fraction(breach_px, PRICE_TICK_SCALE)
                    breached_liq = breach_f <= p_liq_frac
                    breached_bank = breach_f < p_bank_frac
                else:
                    cands_s = [x for x in (op_i, high_i, cl) if x > 0]
                    breach_px = max(cands_s) if cands_s else cl
                    breach_f = Fraction(breach_px, PRICE_TICK_SCALE)
                    breached_liq = breach_f >= p_liq_frac
                    breached_bank = breach_f > p_bank_frac
                if breached_liq:
                    # Record intrabar bankruptcy BEFORE market fill cap (`B-T03-P0-04`)!
                    if breached_bank:
                        bankruptcy_breached_mask[i] = True
                    # Single daily POV budget across open + liquidation (`B-T03-P0-03`)!
                    q_liq_mag = min(abs(q_pos), rem_part_exec[i])
                    if q_liq_mag > 0:
                        consumed_pov_today[i] += q_liq_mag
                        rem_part_exec[i] = max(0, int(max_part_exec[i]) - consumed_pov_today[i])
                        q_liq_signed = q_liq_mag if side_i == 1 else -q_liq_mag
                        liq_fee = (q_liq_mag * breach_px * CRYPTO_LIQ_FEE_PPB) // RATE_PPB_SCALE
                        cash += q_liq_signed * breach_px - liq_fee
                        bar_fees_femto += liq_fee
                        bar_liq_fee_femto += liq_fee
                        bar_liq_pnl_femto += q_liq_signed * (breach_px - cl)
                        st.qty_micro[i] = q_pos - q_liq_signed
                        liquidated_mask[i] = True
                        blocked_reasons[i] = "CRYPTO_LIQUIDATED"
                        if int(st.qty_micro[i]) == 0:
                            ep_state[i] = 0
                            cum_fund[i] = 0
                        else:
                            cum_fund[i] = trunc0_div_int(
                                cum_fund[i] * abs(int(st.qty_micro[i])), abs(q_pos)
                            )
                    # Resolve remaining isolated bankruptcy explicitly when market POV is 0!
                    if breached_bank and int(st.qty_micro[i]) != 0:
                        q_iso_rem = int(st.qty_micro[i])
                        liq_fee_iso = (
                            abs(q_iso_rem) * breach_px * CRYPTO_LIQ_FEE_PPB
                        ) // RATE_PPB_SCALE
                        cash += q_iso_rem * breach_px - liq_fee_iso
                        bar_fees_femto += liq_fee_iso
                        bar_liq_fee_femto += liq_fee_iso
                        bar_liq_pnl_femto += q_iso_rem * (breach_px - cl)
                        st.qty_micro[i] = 0
                        ep_state[i] = 0
                        cum_fund[i] = 0
                        bankruptcy_settled_mask[i] = True
                        blocked_reasons[i] = "CRYPTO_BANKRUPTCY_SETTLED"

        # CRYPTO post-liquidation bankruptcy deficit -> Insurance Fund + explicit ADL settlement!
        post_nav = cash + sum(int(st.qty_micro[i]) * int(eff_close_px[i]) for i in range(n))
        if post_nav < 0:
            for i in range(n):
                q_rem = int(st.qty_micro[i])
                if q_rem != 0:
                    cl_i = int(eff_close_px[i])
                    q_mkt = min(abs(q_rem), rem_part_exec[i])
                    q_adl = abs(q_rem) - q_mkt
                    consumed_pov_today[i] += q_mkt
                    rem_part_exec[i] = max(0, int(max_part_exec[i]) - consumed_pov_today[i])
                    liq_fee = (abs(q_rem) * cl_i * CRYPTO_LIQ_FEE_PPB) // RATE_PPB_SCALE
                    cash += q_rem * cl_i - liq_fee
                    bar_fees_femto += liq_fee
                    bar_liq_fee_femto += liq_fee
                    st.qty_micro[i] = 0
                    ep_state[i] = 0
                    cum_fund[i] = 0
                    bankruptcy_breached_mask[i] = True
                    if q_mkt > 0:
                        liquidated_mask[i] = True
                    if q_adl > 0:
                        bankruptcy_settled_mask[i] = True
                        blocked_reasons[i] = "CRYPTO_BANKRUPTCY_SETTLED"
                    else:
                        blocked_reasons[i] = "CRYPTO_LIQUIDATED"
            deficit = -cash
            if deficit > 0:
                ins_avail = int(exec_view.crypto_insurance_fund_femto)
                bar_ins_draw_femto = min(deficit, ins_avail)
                bar_adl_haircut_femto = deficit - bar_ins_draw_femto
                bar_ins_adl_femto = bar_ins_draw_femto + bar_adl_haircut_femto
                cash += bar_ins_adl_femto
        st.crypto_entry_px_i64 = ep_state
        st.crypto_cum_funding_femto = tuple(cum_fund)

    # US segregated marked short collateral reconciliation
    if st.domain == "US":
        st.us_short_proceeds_femto = sum(
            abs(int(st.qty_micro[i])) * int(eff_close_px[i])
            for i in range(n)
            if int(st.qty_micro[i]) < 0
        )

    # Independent Dual-Ledger `0-Femto` Conservation Proof (`Ledger A` vs `Ledger B`)
    nav_ledger_a, nav_ledger_b, dual_ledger_residual = compute_dual_ledger_0femto_residual_v4b(
        cash_end_femto=cash,
        qty_end_micro=st.qty_micro,
        eff_close_px_i64=eff_close_px,
        nav_prev_femto=nav_prev,
        qty_prev_micro=qty_prev,
        prev_close_px_i64=prev_px_snap,
        exec_fill_to_close_pnl_femto=exec_fill_to_close_pnl_femto,
        bar_fees_femto=bar_fees_femto,
        bar_borrow_femto=bar_borrow_femto,
        bar_funding_femto=bar_funding_femto,
        bar_delist_cash_femto=bar_delist_cash_femto,
        bar_liq_pnl_femto=bar_liq_pnl_femto,
        bar_ins_adl_femto=bar_ins_adl_femto,
    )
    if dual_ledger_residual != 0:
        raise Wave4BIntegrityError(
            f"DUAL_LEDGER_0FEMTO_BREACH: residual={dual_ledger_residual} femto "
            f"(A={nav_ledger_a}, B={nav_ledger_b})"
        )

    st.cash_femto = cash
    st.prev_close_px_i64 = eff_close_px.copy()
    st.peak_nav_femto = max(st.peak_nav_femto, nav_ledger_a)
    st.cumulative_fees_femto += bar_fees_femto
    st.cumulative_borrow_femto += bar_borrow_femto
    st.cumulative_funding_femto += bar_funding_femto
    st.last_session_day_int = int(exec_view.exec_day_int)
    st.daily_consumed_pov_micro = np.array(consumed_pov_today, dtype=np.int64)
    return {
        "next_state": st,
        "nav_close_femto": int(nav_ledger_a),
        "nav_ledger_b_femto": int(nav_ledger_b),
        "dual_ledger_residual_femto": int(dual_ledger_residual),
        "all_0_femto_verified": bool(dual_ledger_residual == 0),
        "exec_dq_micro": exec_dq_arr,
        "gross_notional_femto": int(gross_notional_femto),
        "fees_femto": int(bar_fees_femto),
        "liq_fee_femto": int(bar_liq_fee_femto),
        "insurance_fund_draw_femto": int(bar_ins_draw_femto),
        "adl_haircut_femto": int(bar_adl_haircut_femto),
        "liquidated_mask": liquidated_mask,
        "bankruptcy_breached_mask": bankruptcy_breached_mask,
        "bankruptcy_settled_mask": bankruptcy_settled_mask,
        "borrow_femto": int(bar_borrow_femto),
        "funding_pnl_femto": int(bar_funding_femto),
        "delist_pnl_femto": int(bar_delist_cash_femto),
        "exec_gross_cap_femto": int(gross_cap_exec_femto),
        "exec_post_open_gross_femto": int(exec_post_open_gross_femto),
        "exec_post_open_net_femto": int(exec_post_open_net_femto),
        "blocked_reasons": blocked_reasons,
    }


# ---------------------------------------------------------------------------
# 5. `O(N)` Frozen Family Trunk Telemetry Extractors (`F1..F5` Standalone `#419`)
# ---------------------------------------------------------------------------


def extract_f1_telemetry_on(
    *,
    mem_state: np.ndarray,  # [P, H, d_h, d_h]
    read_gate_act: np.ndarray,  # [N]
    epistemic_leverage: np.ndarray,  # [N]
    rank_budget_ratio: float,
    weights: np.ndarray,  # [N]
    active_mask: np.ndarray,  # [N] bool
    m_max_frob: float = 8.0,
) -> np.ndarray:
    """Extract `6`-D `O(N)` frozen `F1` (`DeltaProduct-2` + Vol-Ortho Leverage) telemetry."""
    ms = validate_strict_fp32_fp64_array(mem_state, name="f1_mem_state", ndim=4)
    rg = validate_strict_fp32_fp64_array(read_gate_act, name="f1_read_gate_act", ndim=1)
    el = validate_strict_fp32_fp64_array(epistemic_leverage, name="f1_epistemic_leverage", ndim=1)
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    am = validate_strict_bool_array(active_mask, name="active_mask", ndim=1)
    rbr = _require_strict_float_scalar(rank_budget_ratio, "rank_budget_ratio", lo=0.0)
    if not (rg.shape == el.shape == w.shape == am.shape):
        raise ValueError("F1_TELEMETRY_SHAPE_MISMATCH")
    head_norms = np.sqrt(np.sum(ms * ms, axis=(2, 3)))  # [P, H]
    norm_mean = float(np.mean(head_norms)) / max(float(m_max_frob), 1e-6)
    norm_disp = float(np.std(head_norms)) / max(float(m_max_frob), 1e-6)
    aw = np.where(am, np.abs(w), 0.0)
    gross = max(float(np.sum(aw)), 1e-6)
    rg_mean = float(np.sum(aw * rg)) / gross
    el_mean = float(np.sum(aw * el)) / gross
    el_act = el[am] if bool(np.any(am)) else np.zeros(1, dtype=np.float64)
    el_p90 = float(np.percentile(el_act, 90.0))
    return np.array([norm_mean, norm_disp, rg_mean, el_mean, el_p90, rbr], dtype=np.float64)


def extract_f2_so2_invariant_telemetry_on(
    *,
    z_next: np.ndarray,  # [N, 2M] SO(2) oscillator pairs
    z_prev: np.ndarray,  # [N, 2M] prior-step SO(2) pairs
    incidence_entropy: float,
    pc_energy_init: float,
    pc_energy_final: float,
    pc_accept_rate: float,
    weights: np.ndarray,  # [N]
    active_mask: np.ndarray,  # [N] bool
) -> np.ndarray:
    """Extract strictly `SO(2)`-invariant `6`-D `O(N)` `F2` phase/regime telemetry (`W4B-FAM-02`).

    Invariant under ANY harmonic rotation `z_{i,k} -> exp(i * phi_k) * z_{i,k}` (`diff <= 1e-12`!).
    """
    zn = validate_strict_fp32_fp64_array(z_next, name="f2_z_next", ndim=2)
    zp = validate_strict_fp32_fp64_array(z_prev, name="f2_z_prev", ndim=2)
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    am = validate_strict_bool_array(active_mask, name="active_mask", ndim=1)
    if (
        zn.shape != zp.shape
        or zn.shape[0] != w.shape[0]
        or am.shape != w.shape
        or (zn.shape[1] % 2) != 0
    ):
        raise ValueError("F2_TELEMETRY_SHAPE_MISMATCH")
    ie = _require_strict_float_scalar(incidence_entropy, "incidence_entropy", lo=0.0)
    e_init = _require_strict_float_scalar(pc_energy_init, "pc_energy_init", lo=0.0)
    e_fin = _require_strict_float_scalar(pc_energy_final, "pc_energy_final", lo=0.0)
    acc = _require_strict_float_scalar(pc_accept_rate, "pc_accept_rate", lo=0.0, hi=1.0)

    u_n, v_n = zn[:, 0::2], zn[:, 1::2]  # [N, M]
    u_p, v_p = zp[:, 0::2], zp[:, 1::2]
    r_n2 = u_n * u_n + v_n * v_n
    r_p2 = u_p * u_p + v_p * v_p
    r_n = np.sqrt(r_n2 + 1e-18)  # invariant amplitudes [N, M]
    # Smooth C^inf amplitude envelope (`B-T02-P0-08`): zero at exact 0, Lipschitz at 1e-12!
    g_n = r_n2 / (r_n2 + 1e-18)
    g_p = r_p2 / (r_p2 + 1e-18)
    aw = np.where(am, np.abs(w) + 1e-6, 0.0)
    w_sum = max(float(np.sum(aw)), 1e-12)
    w_norm = aw / w_sum  # [N]

    # 1-2: Exposure-weighted mean & CV of SO(2)-invariant amplitude
    amp_asset = np.mean(r_n, axis=1)  # [N]
    amp_mean = float(np.sum(w_norm * amp_asset))
    amp_var = float(np.sum(w_norm * np.square(amp_asset - amp_mean)))
    amp_cv = math.sqrt(max(amp_var, 0.0)) / max(amp_mean, 1e-6)

    # 3: Kuramoto cross-sectional phase coherence `R_coh = mean_k |sum_i w_i * g_n * z / r|`
    unit_u = np.where(r_n2 > 0.0, (u_n / r_n) * g_n, 0.0)
    unit_v = np.where(r_n2 > 0.0, (v_n / r_n) * g_n, 0.0)
    mean_u = w_norm @ unit_u  # [M]
    mean_v = w_norm @ unit_v  # [M]
    kuramoto_coh = float(np.mean(np.sqrt(mean_u * mean_u + mean_v * mean_v)))

    # 4: Invariant angular velocity RMS with smooth amplitude damping (`0-ULP` at exact zero!)
    re_prod = u_n * u_p + v_n * v_p
    im_prod = v_n * u_p - u_n * v_p
    raw_dt = np.where((r_n2 > 0.0) & (r_p2 > 0.0), np.arctan2(im_prod, re_prod), 0.0)
    d_theta = (g_n * g_p) * raw_dt
    vel_rms = math.sqrt(float(np.sum(w_norm * np.mean(d_theta * d_theta, axis=1))))

    # 5-6: Student-t PC energy ratio & RMT hypergraph incidence entropy
    pc_ratio = (e_fin / max(e_init, 1e-6)) * (1.0 - 0.5 * acc)
    return np.array([amp_mean, amp_cv, kuramoto_coh, vel_rms, pc_ratio, ie], dtype=np.float64)


def extract_f3_telemetry_on(
    *,
    rls_scalar_pred: np.ndarray,  # [N]
    alpha_t: np.ndarray,  # [N]
    mean_pr: float,
    loops_executed: int,
    num_loops: int,
    moe_z_loss: float,
    completep_scale: float,
    tied_loop_scale: float,
    weights: np.ndarray,  # [N]
    active_mask: np.ndarray,  # [N] bool
) -> np.ndarray:
    """Extract `6`-D `O(N)` frozen `F3` (VFF-RLS + Rank-Floor + Looped MoE) telemetry."""
    rls = validate_strict_fp32_fp64_array(rls_scalar_pred, name="f3_rls_scalar_pred", ndim=1)
    a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    am = validate_strict_bool_array(active_mask, name="active_mask", ndim=1)
    if not (rls.shape == a_v.shape == w.shape == am.shape):
        raise ValueError("F3_TELEMETRY_SHAPE_MISMATCH")
    m_pr = _require_strict_float_scalar(mean_pr, "mean_pr", lo=0.0)
    l_ex = _require_strict_int_scalar(loops_executed, "loops_executed")
    l_tot = _require_strict_int_scalar(num_loops, "num_loops")
    if l_tot <= 0 or l_ex < 0:
        raise ValueError("INVALID_F3_LOOP_COUNTS")
    zl = _require_strict_float_scalar(moe_z_loss, "moe_z_loss", lo=0.0)
    cs = _require_strict_float_scalar(completep_scale, "completep_scale", lo=1e-9)
    ts = _require_strict_float_scalar(tied_loop_scale, "tied_loop_scale", lo=0.0)

    aw = np.where(am, np.abs(w) + 1e-6, 0.0)
    gross = max(float(np.sum(aw)), 1e-12)
    rls_energy = math.sqrt(float(np.sum(aw * (rls * rls))) / gross)
    num_al = float(np.sum(aw * rls * a_v))
    den_al = math.sqrt(max(float(np.sum(aw * rls * rls)) * float(np.sum(aw * a_v * a_v)), 1e-18))
    rls_align = num_al / den_al
    return np.array(
        [rls_energy, rls_align, m_pr, float(l_ex) / float(l_tot), zl, ts / cs],
        dtype=np.float64,
    )


def extract_f4_telemetry_on(
    *,
    ode_tau: np.ndarray,  # [N, D] or [N]
    dt_eff: float,
    sig_32: np.ndarray,  # [N, 32]
    eligible_mask: np.ndarray,  # [32] or [N, 32] bool (ERA_ABSENT T21..T26 strictly False!)
    i_pre_overhang: np.ndarray,  # [N]
    w_gp: np.ndarray,  # [N]
    w_mand: np.ndarray,  # [N]
    active_mask: np.ndarray,  # [N] bool
) -> np.ndarray:
    """Extract `8`-D `O(N)` frozen `F4` (ETD4RK `tau`/`dt_eff` + 26 Clean Tools + `OW2` `I_pre`).

    Strictly masks `ERA_ABSENT` tools (`eligible_mask == False`) BEFORE aggregation (`0-ULP`!).
    """
    tau = validate_strict_fp32_fp64_array(ode_tau, name="f4_ode_tau")
    s32 = validate_strict_fp32_fp64_array(sig_32, name="f4_sig_32", ndim=2)
    elig = validate_strict_bool_array(eligible_mask, name="f4_eligible_mask")
    ipre = validate_strict_fp32_fp64_array(i_pre_overhang, name="i_pre_overhang", ndim=1)
    wg = validate_strict_fp32_fp64_array(w_gp, name="w_gp", ndim=1)
    wm = validate_strict_fp32_fp64_array(w_mand, name="w_mand", ndim=1)
    am = validate_strict_bool_array(active_mask, name="active_mask", ndim=1)
    dt_v = _require_strict_float_scalar(dt_eff, "dt_eff", lo=0.0, hi=30.0)
    n = int(s32.shape[0])
    if s32.shape[1] != 32 or not (ipre.shape == wg.shape == wm.shape == am.shape == (n,)):
        raise ValueError("F4_TELEMETRY_SHAPE_MISMATCH")
    tau_1d = tau if tau.ndim == 1 else np.mean(tau, axis=1)
    if tau_1d.shape != (n,):
        raise ValueError("F4_TAU_SHAPE_MISMATCH")
    if elig.ndim == 1 and elig.shape == (32,):
        elig_2d = np.broadcast_to(elig[None, :], (n, 32))
    elif elig.ndim == 2 and elig.shape == (n, 32):
        elig_2d = elig
    else:
        raise ValueError(f"F4_ELIGIBLE_MASK_SHAPE_INVALID: {elig.shape}")

    aw = np.where(am, np.abs(wg) + 1e-6, 0.0)
    w_norm = aw / max(float(np.sum(aw)), 1e-12)
    tau_mean = float(np.sum(w_norm * tau_1d))
    tau_p10 = float(np.percentile(tau_1d[am], 10.0)) if bool(np.any(am)) else tau_mean

    # Strictly masked 4 super-domain aggregates over eligible clean tools (`0-ULP` on ERA_ABSENT!)
    super_dom = (
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        1,
        1,
        1,
        2,
        2,
        2,
        2,
        3,
        3,
        3,
        3,
        1,
        1,
        1,
        1,
        3,
        3,
        3,
        3,
        2,
        2,
        2,
        2,
    )
    s32_masked = np.where(elig_2d, s32, 0.0)
    dom_vals = np.zeros(4, dtype=np.float64)
    for sd in range(4):
        cols = [j for j, g in enumerate(super_dom) if g == sd]
        m_sub = elig_2d[:, cols]
        cnt = np.maximum(np.sum(m_sub, axis=1), 1)
        row_avg = np.sum(s32_masked[:, cols], axis=1) / cnt
        dom_vals[sd] = float(np.sum(w_norm * row_avg))

    dw = np.where(am, wg - wm, 0.0)
    ow_align = float(np.dot(dw, ipre)) / max(float(np.sum(np.abs(dw))), 1e-6)
    return np.array(
        [tau_mean, tau_p10, dt_v, dom_vals[0], dom_vals[1], dom_vals[2], dom_vals[3], ow_align],
        dtype=np.float64,
    )


def extract_f5_telemetry_on(
    *,
    tabm_epistemic_var: np.ndarray,  # [N] FP64 Bessel variance
    tabm_dir_consensus: np.ndarray,  # [N] in [0, 1]
    alpha_t: np.ndarray,  # [N]
    sigma_t: np.ndarray,  # [N]
    birkhoff_offdiag: float,
    g1_gate_mean: float,
    expert_load: np.ndarray,  # [E_moe]
    weights: np.ndarray,  # [N]
    active_mask: np.ndarray,  # [N] bool
) -> np.ndarray:
    """Extract `6`-D `O(N)` frozen `F5` (`TabM-mini+` Bessel var + `mHC-lite` + MoE) telemetry."""
    ev = validate_strict_fp32_fp64_array(tabm_epistemic_var, name="f5_epistemic_var", ndim=1)
    dc = validate_strict_fp32_fp64_array(tabm_dir_consensus, name="f5_dir_consensus", ndim=1)
    a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
    s_v = validate_strict_fp32_fp64_array(sigma_t, name="sigma_t", ndim=1)
    el = validate_strict_fp32_fp64_array(expert_load, name="f5_expert_load", ndim=1)
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    am = validate_strict_bool_array(active_mask, name="active_mask", ndim=1)
    if not (ev.shape == dc.shape == a_v.shape == s_v.shape == w.shape == am.shape):
        raise ValueError("F5_TELEMETRY_SHAPE_MISMATCH")
    if bool(np.any(ev < 0.0)):
        raise ValueError("NEGATIVE_TABM_EPISTEMIC_VAR")
    boff = _require_strict_float_scalar(birkhoff_offdiag, "birkhoff_offdiag", lo=0.0, hi=1.0)
    g1m = _require_strict_float_scalar(g1_gate_mean, "g1_gate_mean", lo=0.0, hi=2.0)

    aw = np.where(am, np.abs(w) + 1e-6, 0.0)
    w_norm = aw / max(float(np.sum(aw)), 1e-12)
    epi_ratio = float(np.sum(w_norm * (ev / (a_v * a_v + 1e-6))))
    dc_mean = float(np.sum(w_norm * dc))
    std_over_sig = np.sqrt(ev) / np.maximum(s_v, 1e-4)
    tail_dis = float(np.percentile(std_over_sig[am], 90.0)) if bool(np.any(am)) else 0.0
    p_el = np.maximum(el, 0.0)
    p_el = p_el / max(float(np.sum(p_el)), 1e-12)
    nz = p_el > 1e-12
    ent = float(-np.sum(p_el[nz] * np.log(p_el[nz]))) / max(math.log(float(el.shape[0])), 1e-6)
    return np.array([epi_ratio, dc_mean, tail_dis, boff, g1m, ent], dtype=np.float64)


# ---------------------------------------------------------------------------
# 6. Exact FP64 Bijective Tanh-Gaussian, OOD Standardizer & 5 Standalone Heads
# ---------------------------------------------------------------------------


def _sigmoid_fp64(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _silu_fp64(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = _sigmoid_fp64(x)
    y = x * s
    dy = s * (1.0 + x * (1.0 - s))
    return y, dy


def _silu_fp64_with_second(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = _sigmoid_fp64(x)
    y = x * s
    dy = s * (1.0 + x * (1.0 - s))
    d2y = s * (1.0 - s) * (2.0 + x * (1.0 - 2.0 * s))
    return y, dy, d2y


def _softplus_fp64(x: np.ndarray) -> np.ndarray:
    # Numerically exact softplus = max(x, 0) + log1p(exp(-|x|))
    return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))


def _softmax_fp64(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(logits, axis=axis, keepdims=True)
    e = np.exp(logits - m)
    return e / np.sum(e, axis=axis, keepdims=True)


class BijectiveTanhGaussianFP64:
    """Exact IEEE-754 FP64 bijective tanh-squashed Gaussian (`W4B-FAM-01`, cures `45.3σ` bias!).

    Maps unconstrained `u ~ N(mu, diag(sigma^2))` onto `(low, high)^K` via
    `a = low + 0.5*(high - low)*(1 + tanh(u))` with exact log-Jacobian:
      `log |da/du| = log((high - low)/2) + 2*(log(2) - u - softplus(-2*u))`
    summed strictly over active action dims `K` (NEVER `.mean()` over variable `N_t`!).
    """

    def __init__(
        self,
        low: float = 0.0,
        high: float = 1.0,
        min_std: float = 0.05,
        max_std: float = 1.0,
    ) -> None:
        self.low = _require_strict_float_scalar(low, "low")
        self.high = _require_strict_float_scalar(high, "high")
        if self.high <= self.low:
            raise ValueError(f"INVALID_BOUNDS: low={self.low} >= high={self.high}")
        self.half_span = 0.5 * (self.high - self.low)
        self.log_half_span = math.log(self.half_span)
        self.min_std = _require_strict_float_scalar(min_std, "min_std", lo=1e-4)
        self.max_std = _require_strict_float_scalar(max_std, "max_std", lo=self.min_std)

    def squash(self, u: np.ndarray) -> np.ndarray:
        u64 = validate_strict_fp32_fp64_array(u, name="u")
        return self.low + self.half_span * (1.0 + np.tanh(u64))

    def log_abs_det_jacobian_per_dim(self, u: np.ndarray) -> np.ndarray:
        """Exact underflow-free FP64 `log|da_j/du_j|` (`0` `log(0)` collapse even at `|u|=50`)."""
        u64 = validate_strict_fp32_fp64_array(u, name="u")
        return self.log_half_span + 2.0 * (math.log(2.0) - u64 - _softplus_fp64(-2.0 * u64))

    def sample_and_log_prob(
        self,
        mu: np.ndarray,
        log_std: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(a_squashed, u_raw, log_prob_sum)` summed strictly over last axis `K`."""
        mu64 = validate_strict_fp32_fp64_array(mu, name="mu")
        ls64 = validate_strict_fp32_fp64_array(log_std, name="log_std")
        if mu64.shape != ls64.shape:
            raise ValueError("TANH_GAUSS_SHAPE_MISMATCH")
        std = np.clip(np.exp(np.clip(ls64, -10.0, 4.0)), self.min_std, self.max_std)
        eps = rng.standard_normal(size=mu64.shape).astype(np.float64)
        u = mu64 + std * eps
        a = self.squash(u)
        log_p = self.log_prob_from_u(u, mu64, std)
        return a, u, log_p

    def log_prob_from_u(
        self,
        u: np.ndarray,
        mu: np.ndarray,
        std: np.ndarray,
    ) -> np.ndarray:
        """Exact FP64 `log pi(a|s)` evaluated directly at stored `u` (zero `atanh` instability)."""
        z = (u - mu) / std
        log_gauss = -0.5 * (z * z + 2.0 * np.log(std) + math.log(2.0 * math.pi))
        log_jac = self.log_abs_det_jacobian_per_dim(u)
        return np.sum(log_gauss - log_jac, axis=-1)

    def score_grad_mu_log_std(
        self,
        u: np.ndarray,
        mu: np.ndarray,
        std: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact analytical `(d log pi / d mu, d log pi / d log_std)` holding `a = g(u)` fixed!

        Because `u = g^{-1}(a)` is a deterministic function of `a`, `d log|da/du| / d theta == 0`,
        so `d log pi/d mu = (u - mu) / std^2` and `d log pi/d log_std = ((u - mu)/std)^2 - 1`.
        """
        z = (u - mu) / std
        d_mu = z / std
        d_log_std = z * z - 1.0
        return d_mu, d_log_std


@dataclass
class ZeroVarSafeStandardizerV4B:
    """Feature standardizer with `#992 W4B-CARBON-P0-04` zero-variance OOD blindspot closure."""

    support_z_cap: float = 8.0
    zero_var_tol: float = 1e-9
    mean_: np.ndarray | None = field(default=None, init=False)
    std_: np.ndarray | None = field(default=None, init=False)
    zero_var_mask_: np.ndarray | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.support_z_cap = _require_strict_float_scalar(
            self.support_z_cap, "support_z_cap", lo=1e-6
        )
        self.zero_var_tol = _require_strict_float_scalar(self.zero_var_tol, "zero_var_tol", lo=0.0)

    def fit(self, x: np.ndarray) -> np.ndarray:
        x64 = validate_strict_fp32_fp64_array(x, name="std_fit_x", ndim=2)
        mu = np.mean(x64, axis=0)
        raw_sd = np.std(x64, axis=0)
        zv = raw_sd <= 1e-12
        sd = np.where(zv, 1.0, raw_sd)
        self.mean_ = mu
        self.std_ = sd
        self.zero_var_mask_ = zv
        return (x64 - mu) / sd

    def transform_with_support(self, x_1d: np.ndarray) -> tuple[np.ndarray, bool, float]:
        """Return `(z_vec, in_support, max_abs_z)` triggering OOD on ANY zero-var column shock!"""
        if self.mean_ is None or self.std_ is None or self.zero_var_mask_ is None:
            raise RuntimeError("STANDARDIZER_NOT_FITTED")
        x64 = validate_strict_fp32_fp64_array(x_1d, name="state_x", ndim=1)
        if x64.shape != self.mean_.shape:
            raise ValueError(f"STATE_DIM_MISMATCH: got {x64.shape}, expected {self.mean_.shape}")
        if bool(np.any(self.zero_var_mask_)):
            zv_dev = np.abs(x64[self.zero_var_mask_] - self.mean_[self.zero_var_mask_])
            if bool(np.any(zv_dev > self.zero_var_tol)):
                return np.zeros_like(x64), False, float("inf")
        z = (x64 - self.mean_) / self.std_
        max_z = float(np.max(np.abs(z)))
        in_sup = bool(math.isfinite(max_z) and max_z <= float(self.support_z_cap))
        return z, in_sup, max_z


def _mlp1_forward(
    x: np.ndarray, w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-hidden-layer FP64 SiLU MLP forward `(out, h, dh_pre)`."""
    pre = x @ w1 + b1
    h, dh = _silu_fp64(pre)
    out = h @ w2 + b2
    return out, h, dh


def _circular_block_indices(
    n: int, block_len: int, n_boot: int, rng: np.random.Generator
) -> np.ndarray:
    """Exact uniform circular block-bootstrap index matrix `[n_boot, n]` (`M11` exact!)."""
    n_i = _require_strict_int_scalar(n, "n")
    blen = _require_strict_int_scalar(block_len, "block_len")
    nb = _require_strict_int_scalar(n_boot, "n_boot")
    if n_i < 4:
        raise ValueError(f"CIRCULAR_BLOCK_N_TOO_SMALL: {n_i} < 4")
    if blen < 1 or blen >= n_i:
        raise ValueError(f"CIRCULAR_BLOCK_LEN_INVALID: block_len={blen} not in [1, {n_i - 1}]")
    if nb < 1:
        raise ValueError(f"CIRCULAR_BLOCK_N_BOOT_INVALID: {nb} < 1")
    n_blk = (n_i + blen - 1) // blen
    offsets = np.arange(blen, dtype=np.int64)[None, :]
    out = np.empty((nb, n_i), dtype=np.int64)
    for bi in range(nb):
        starts = rng.integers(0, n_i, size=n_blk, dtype=np.int64)[:, None]
        out[bi] = ((starts + offsets) % n_i).reshape(-1)[:n_i]
    return out


# ---- Head 1: `F1` (`Titans 3-Memory`) — Cal-QL + IQL-CVaR + Bijective Tanh-Gaussian ----


class F1CalQLIQLCVaRHead:
    """Standalone `F1` (`#419`) Memory-Conditioned `Cal-QL / IQL-CVaR` + Bijective Tanh-Gaussian.

    - Action space: continuous `a = (eta, rho) in [0, 1]^2` (strict superset of `A1+`).
    - Exact `Cal-QL` push-down clamp `max(Q(s, a'), V_GP(s) = 0.0)` prevents conservative collapse
      below the deterministic `GP_f` baseline.
    - Bijective FP64 tanh-Gaussian actor eliminates legacy `45.3σ` clamping bias.
    - Params: `1,805` FP64 (`<= 3,800`); `enabled=False` -> `0` params & `0-ULP` OFF.
    """

    def __init__(
        self,
        *,
        domain: DomainCode,
        state_dim: int = 18,
        hidden_dim: int = 20,
        tau_iql: float = 0.70,
        alpha_cql: float = 0.25,
        support_z_cap: float = 8.0,
        seed: int = 4101,
        enabled: bool = True,
    ) -> None:
        self.family: FamilyCode = validate_standalone_family("F1")
        self.domain: DomainCode = validate_domain(domain)
        self.state_dim = _require_strict_int_scalar(state_dim, "state_dim")
        self.hidden_dim = _require_strict_int_scalar(hidden_dim, "hidden_dim")
        self.tau_iql = _require_strict_float_scalar(tau_iql, "tau_iql", lo=0.05, hi=0.95)
        self.alpha_cql = _require_strict_float_scalar(alpha_cql, "alpha_cql", lo=0.0)
        self.seed = _require_strict_int_scalar(seed, "seed")
        if not isinstance(enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(enabled).__name__}")
        self.enabled = enabled
        self.dist = BijectiveTanhGaussianFP64(low=0.0, high=1.0)
        self.std_scaler = ZeroVarSafeStandardizerV4B(support_z_cap=support_z_cap)
        self.is_fitted: bool = False
        self._params: dict[str, np.ndarray] = {}
        if self.enabled:
            self._init_params()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h = self.state_dim, self.hidden_dim
        sc_q = 1.0 / math.sqrt(float(d + 2))
        sc_v = 1.0 / math.sqrt(float(d))
        self._params = {
            "q1_w1": rng.normal(0.0, sc_q, (d + 2, h)),
            "q1_b1": np.zeros(h, dtype=np.float64),
            "q1_w2": np.zeros((h, 1), dtype=np.float64),
            "q1_b2": np.zeros(1, dtype=np.float64),
            "q1_skip": np.zeros((d + 2, 1), dtype=np.float64),
            "q2_w1": rng.normal(0.0, sc_q, (d + 2, h)),
            "q2_b1": np.zeros(h, dtype=np.float64),
            "q2_w2": np.zeros((h, 1), dtype=np.float64),
            "q2_b2": np.zeros(1, dtype=np.float64),
            "q2_skip": np.zeros((d + 2, 1), dtype=np.float64),
            "v_w1": rng.normal(0.0, sc_v, (d, h)),
            "v_b1": np.zeros(h, dtype=np.float64),
            "v_w2": np.zeros((h, 1), dtype=np.float64),
            "v_b2": np.zeros(1, dtype=np.float64),
            "v_skip": np.zeros((d, 1), dtype=np.float64),
            "pi_w1": rng.normal(0.0, sc_v, (d, h)),
            "pi_b1": np.zeros(h, dtype=np.float64),
            # Zero-init actor output -> starts near GP neutral (eta ~ 0.9, rho ~ 0.1)
            "pi_w2": np.zeros((h, 4), dtype=np.float64),
            "pi_b2": np.array([1.5, -1.5, -1.2, -1.2], dtype=np.float64),
        }
        if self.param_count() > MAX_HEAD_PARAMS_PER_FAMILY:
            raise ValueError(f"F1_PARAM_BUDGET_EXCEEDED: {self.param_count()}")

    def param_count(self) -> int:
        return sum(int(v.size) for v in self._params.values())

    @staticmethod
    def _gp_action_gate(a_2d: np.ndarray) -> np.ndarray:
        """Smooth gate `g(a) = 1.5 * ||a - a_gp||^2 / (||a - a_gp||^2 + 0.01)` (`g(a_gp)==0`)."""
        d2 = np.square(a_2d[:, 0] - 1.0) + np.square(a_2d[:, 1])
        return 1.5 * d2 / (d2 + 0.01)

    def _q_eval(self, idx: int, z_s: np.ndarray, a_2d: np.ndarray) -> np.ndarray:
        """Exact differential critic `Q_diff(s, a) = Q_raw(a) - Q_raw(a_gp) + g(a)*b2`."""
        xa = np.concatenate([z_s, a_2d], axis=-1)
        a_gp = np.broadcast_to(np.array([[1.0, 0.0]], dtype=np.float64), (z_s.shape[0], 2))
        xa_gp = np.concatenate([z_s, a_gp], axis=-1)
        p = self._params
        k = f"q{idx}"
        out, _, _ = _mlp1_forward(xa, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"])
        out_gp, _, _ = _mlp1_forward(xa_gp, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"])
        g_a = self._gp_action_gate(a_2d)
        return ((out + xa @ p[f"{k}_skip"]) - (out_gp + xa_gp @ p[f"{k}_skip"])).reshape(
            -1
        ) + g_a * p[f"{k}_b2"][0]

    def compute_q_calql_loss_and_grads(
        self,
        idx: int,
        z_s: np.ndarray,
        act: np.ndarray,
        a_pi: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact Cal-QL Eq. 5.1 loss & analytical grads for differential `Q_diff` (`B-T02-P1-04`).

        Objective (Nakamoto et al. 2023 Eq. 5.1 with `V_GP(s) == 0.0` identically):
          `L(theta) = 0.5*mean((Q_diff(s, a) - y)^2)
                    + alpha_cql*mean(max(Q_diff(s, a_pi), 0) - Q_diff(s, a))`
        where `Q_diff(s, a_gp) == 0.0` identically (`0-ULP` GP floor!).
        """
        idx_i = _require_strict_int_scalar(idx, "idx")
        if idx_i not in (1, 2):
            raise ValueError(f"F1_INVALID_CRITIC_IDX: {idx_i}")
        zs64 = validate_strict_fp32_fp64_array(z_s, name="z_s", ndim=2)
        act64 = validate_strict_fp32_fp64_array(act, name="act", ndim=2)
        api64 = validate_strict_fp32_fp64_array(a_pi, name="a_pi", ndim=2)
        y64 = validate_strict_fp32_fp64_array(y, name="y", ndim=1)
        if (
            zs64.shape[1] != self.state_dim
            or act64.shape != (zs64.shape[0], 2)
            or api64.shape != (zs64.shape[0], 2)
            or y64.shape != (zs64.shape[0],)
        ):
            raise ValueError("F1_CALQL_LOSS_SHAPE_MISMATCH")
        if not self.enabled:
            raise RuntimeError("F1_HEAD_DISABLED")
        p = self._params
        k = f"q{idx_i}"
        n_m = float(zs64.shape[0])
        a_gp = np.broadcast_to(np.array([[1.0, 0.0]], dtype=np.float64), (zs64.shape[0], 2))
        xa = np.concatenate([zs64, act64], axis=1)
        xa_pi = np.concatenate([zs64, api64], axis=1)
        xa_gp = np.concatenate([zs64, a_gp], axis=1)

        out_a, h, dh = _mlp1_forward(xa, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"])
        out_pi, h_pi, dh_pi = _mlp1_forward(
            xa_pi, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"]
        )
        out_gp, h_gp, dh_gp = _mlp1_forward(
            xa_gp, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"]
        )
        g_act_a = self._gp_action_gate(act64)
        g_act_pi = self._gp_action_gate(api64)
        q_raw_gp = (out_gp + xa_gp @ p[f"{k}_skip"]).reshape(-1)
        q_pred = (out_a + xa @ p[f"{k}_skip"]).reshape(-1) - q_raw_gp + g_act_a * p[f"{k}_b2"][0]
        q_pi = (out_pi + xa_pi @ p[f"{k}_skip"]).reshape(-1) - q_raw_gp + g_act_pi * p[f"{k}_b2"][0]

        err = q_pred - y64
        loss = float(
            0.5 * np.mean(err * err) + self.alpha_cql * np.mean(np.maximum(q_pi, 0.0) - q_pred)
        )
        cal_active = (q_pi >= 0.0).astype(np.float64)
        g_data = (err - self.alpha_cql) / n_m
        g_ood = (self.alpha_cql * cal_active) / n_m
        g_gp = -(g_data + g_ood)

        w2_snap = p[f"{k}_w2"]
        g_skip = xa.T @ g_data[:, None] + xa_pi.T @ g_ood[:, None] + xa_gp.T @ g_gp[:, None]
        g_w2 = h.T @ g_data[:, None] + h_pi.T @ g_ood[:, None] + h_gp.T @ g_gp[:, None]
        g_b2 = np.array([float(np.sum(g_data * g_act_a + g_ood * g_act_pi))], dtype=np.float64)
        dh_data = (g_data[:, None] @ w2_snap.T) * dh
        dh_ood = (g_ood[:, None] @ w2_snap.T) * dh_pi
        dh_gp_b = (g_gp[:, None] @ w2_snap.T) * dh_gp
        g_w1 = xa.T @ dh_data + xa_pi.T @ dh_ood + xa_gp.T @ dh_gp_b
        g_b1 = np.sum(dh_data + dh_ood + dh_gp_b, axis=0)
        return loss, {"skip": g_skip, "w2": g_w2, "b2": g_b2, "w1": g_w1, "b1": g_b1}

    def _v_eval(self, z_s: np.ndarray) -> np.ndarray:
        p = self._params
        out, _, _ = _mlp1_forward(z_s, p["v_w1"], p["v_b1"], p["v_w2"], p["v_b2"])
        return (out + z_s @ p["v_skip"]).reshape(-1)

    def _actor_params(self, z_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = self._params
        out, _, _ = _mlp1_forward(z_s, p["pi_w1"], p["pi_b1"], p["pi_w2"], p["pi_b2"])
        return out[:, :2], np.clip(out[:, 2:], -3.0, 0.0)

    def fit_oof_pre_dev(
        self,
        states: np.ndarray,  # [M, state_dim]
        actions_2d: np.ndarray,  # [M, 2] in [0, 1]^2
        diff_targets: np.ndarray,  # [M] differential utility vs GP_f (`V_GP = 0.0`)
        *,
        n_steps: int = 80,
        lr: float = 1e-2,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        """Train Cal-QL + IQL-CVaR twin critics & AWR bijective tanh-Gaussian actor."""
        x = validate_strict_fp32_fp64_array(states, name="f1_states", ndim=2)
        act = validate_strict_fp32_fp64_array(actions_2d, name="f1_actions_2d", ndim=2)
        y = validate_strict_fp32_fp64_array(diff_targets, name="f1_diff_targets", ndim=1)
        ns = _require_strict_int_scalar(n_steps, "n_steps")
        lr_v = _require_strict_float_scalar(lr, "lr", lo=1e-9, hi=10.0)
        l2_v = _require_strict_float_scalar(l2_reg, "l2_reg", lo=0.0)
        if ns < 1:
            raise ValueError(f"F1_N_STEPS_LT_1: {ns}")
        if x.shape[1] != self.state_dim or act.shape != (x.shape[0], 2) or y.shape != (x.shape[0],):
            raise ValueError("F1_FIT_SHAPE_MISMATCH")
        if bool(np.any(act < 0.0)) or bool(np.any(act > 1.0)):
            raise ValueError("F1_ACTIONS_OUT_OF_0_1")
        if not self.enabled:
            return {"family": self.family, "mode": "DISABLED_0ULP", "param_count": 0}
        z_s = self.std_scaler.fit(x)
        n_m = float(x.shape[0])
        rng = np.random.default_rng(self.seed + 17)
        a_gp = np.broadcast_to(np.array([[1.0, 0.0]], dtype=np.float64), (x.shape[0], 2))
        p = self._params
        last_q_loss = 0.0
        a_pi = a_gp.copy()
        for _ in range(ns):
            # 1) Twin Q update with exact Cal-QL Eq. 5.1 (`pi U Unif` OOD support + 0-ULP GP floor!)
            mu_pi, ls_pi = self._actor_params(z_s)
            a_pi, _, _ = self.dist.sample_and_log_prob(mu_pi, ls_pi, rng)
            a_det_b = self.dist.squash(mu_pi)
            a_unif = rng.uniform(0.0, 1.0, size=act.shape)
            for qi in (1, 2):
                k = f"q{qi}"
                q_s1 = self._q_eval(qi, z_s, a_pi)
                q_s2 = self._q_eval(qi, z_s, a_det_b)
                q_s3 = self._q_eval(qi, z_s, a_unif)
                q_s4 = self._q_eval(qi, z_s, act)
                a_ood = np.where((q_s2 >= q_s1)[:, None], a_det_b, a_pi)
                q_best = np.maximum(q_s1, q_s2)
                a_ood = np.where((q_s3 > q_best)[:, None], a_unif, a_ood)
                q_best = np.maximum(q_best, q_s3)
                a_ood = np.where((q_s4 >= q_best)[:, None], act, a_ood)
                last_q_loss, gq_map = self.compute_q_calql_loss_and_grads(qi, z_s, act, a_ood, y)
                p[f"{k}_skip"] -= lr_v * (gq_map["skip"] + l2_v * p[f"{k}_skip"])
                p[f"{k}_w2"] -= lr_v * np.clip(gq_map["w2"] + l2_v * p[f"{k}_w2"], -1.0, 1.0)
                p[f"{k}_b2"] -= lr_v * np.clip(gq_map["b2"], -1.0, 1.0)
                p[f"{k}_w1"] -= lr_v * np.clip(gq_map["w1"] + l2_v * p[f"{k}_w1"], -1.0, 1.0)
                p[f"{k}_b1"] -= lr_v * np.clip(gq_map["b1"], -1.0, 1.0)

            # 2) IQL asymmetric expectile value backup (`tau_iql`) with pre-update `v_w2` snapshot!
            q_min = np.minimum(self._q_eval(1, z_s, act), self._q_eval(2, z_s, act))
            pre_v = z_s @ p["v_w1"] + p["v_b1"]
            h_v, dh_v = _silu_fp64(pre_v)
            v_pred = (h_v @ p["v_w2"] + p["v_b2"] + z_s @ p["v_skip"]).reshape(-1)
            diff_v = q_min - v_pred
            asym_w = np.where(diff_v < 0.0, 1.0 - self.tau_iql, self.tau_iql)
            gv = (-2.0 * asym_w * diff_v) / n_m
            v_w2_snap = p["v_w2"].copy()
            dhv = (gv[:, None] @ v_w2_snap.T) * dh_v
            p["v_skip"] -= lr_v * (z_s.T @ gv[:, None] + l2_v * p["v_skip"])
            p["v_w2"] -= lr_v * np.clip(h_v.T @ gv[:, None] + l2_v * v_w2_snap, -1.0, 1.0)
            p["v_b2"] -= lr_v * np.array([float(np.sum(gv))], dtype=np.float64)
            p["v_w1"] -= lr_v * np.clip(z_s.T @ dhv + l2_v * p["v_w1"], -1.0, 1.0)
            p["v_b1"] -= lr_v * np.clip(np.sum(dhv, axis=0), -1.0, 1.0)

            # 3) AWR bijective tanh-Gaussian actor update with pre-update `pi_w2` snapshot!
            adv = np.clip(q_min - v_pred, -5.0, 5.0)
            awr_w = np.exp(np.clip(2.0 * adv, -4.0, 4.0))
            awr_w = awr_w / max(float(np.sum(awr_w)), 1e-12)
            a_int = np.clip(act, 0.02, 0.98)
            u_tgt = np.arctanh(2.0 * a_int - 1.0)
            pre_pi = z_s @ p["pi_w1"] + p["pi_b1"]
            h_pi, dh_pi = _silu_fp64(pre_pi)
            out_pi = h_pi @ p["pi_w2"] + p["pi_b2"]
            mu_c = out_pi[:, :2]
            ls_c = np.clip(out_pi[:, 2:], -3.0, 0.0)
            std_c = np.clip(np.exp(ls_c), self.dist.min_std, self.dist.max_std)
            g_mu, g_ls = self.dist.score_grad_mu_log_std(u_tgt, mu_c, std_c)
            g_out = -awr_w[:, None] * np.concatenate([g_mu, 0.25 * g_ls], axis=1)
            pi_w2_snap = p["pi_w2"].copy()
            dhp = (g_out @ pi_w2_snap.T) * dh_pi
            p["pi_w2"] -= lr_v * np.clip(h_pi.T @ g_out + l2_v * pi_w2_snap, -1.0, 1.0)
            p["pi_b2"] -= lr_v * np.clip(np.sum(g_out, axis=0), -1.0, 1.0)
            p["pi_w1"] -= lr_v * np.clip(z_s.T @ dhp + l2_v * p["pi_w1"], -1.0, 1.0)
            p["pi_b1"] -= lr_v * np.clip(np.sum(dhp, axis=0), -1.0, 1.0)

        self.is_fitted = True
        # Raw un-clamped Cal-QL floor diagnostics (NO tautological np.maximum(..., 0.0)!)
        raw_q_gp_min = float(
            np.min(np.minimum(self._q_eval(1, z_s, a_gp), self._q_eval(2, z_s, a_gp)))
        )
        raw_q_pi_min = float(
            np.min(np.minimum(self._q_eval(1, z_s, a_pi), self._q_eval(2, z_s, a_pi)))
        )
        mean_q_data = float(
            np.mean(np.minimum(self._q_eval(1, z_s, act), self._q_eval(2, z_s, act)))
        )
        return {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
            "final_q_loss": last_q_loss,
            "cal_ql_gp_floor_min": raw_q_gp_min,
            "cal_ql_pi_q_min": raw_q_pi_min,
            "mean_q_data": mean_q_data,
        }

    def predict_continuous_action(
        self,
        state_1d: np.ndarray,
    ) -> tuple[tuple[float, float], dict[str, Any]]:
        """Validate inputs BEFORE OFF early return; return `(eta, rho)` or `GP` `(1.0, 0.0)`."""
        s64 = validate_strict_fp32_fp64_array(state_1d, name="f1_state_1d", ndim=1)
        if s64.shape != (self.state_dim,):
            raise ValueError(f"F1_STATE_DIM_MISMATCH: {s64.shape} != {(self.state_dim,)}")
        if not self.enabled:
            return (1.0, 0.0), {"mode": "DISABLED_0ULP_GP", "in_support": True}
        if not self.is_fitted:
            raise RuntimeError("F1_HEAD_NOT_FITTED")
        z, in_sup, max_z = self.std_scaler.transform_with_support(s64)
        if not in_sup:
            return (1.0, 0.0), {
                "mode": "OOD_SUPPORT_FALLBACK_GP",
                "in_support": False,
                "max_abs_z": max_z,
            }
        z2 = z[None, :]
        mu, _ = self._actor_params(z2)
        a_det = self.dist.squash(mu)[0]
        q1_a = float(self._q_eval(1, z2, a_det[None, :])[0])
        q2_a = float(self._q_eval(2, z2, a_det[None, :])[0])
        # Twin pessimistic lower confidence envelope
        q_act = min(q1_a, q2_a) - 0.5 * abs(q1_a - q2_a)
        q_gp_cal = float(
            max(
                0.0,
                min(
                    self._q_eval(1, z2, np.array([[1.0, 0.0]]))[0],
                    self._q_eval(2, z2, np.array([[1.0, 0.0]]))[0],
                ),
            )
        )
        if q_act <= q_gp_cal + 1e-6:
            return (1.0, 0.0), {
                "mode": "CALQL_CONSERVATIVE_GP",
                "in_support": True,
                "q_act": q_act,
                "q_gp_cal": q_gp_cal,
            }
        return (float(a_det[0]), float(a_det[1])), {
            "mode": "ACTIVE_F1_CALQL",
            "in_support": True,
            "q_act": q_act,
            "q_gp_cal": q_gp_cal,
        }


# ---- Head 2: `F2` (`SO(2)` Phase) — `SO(2)`-Invariant `CODAC-CVaR` (`M_q=16` Monotone) ----


class F2SO2CODACCVaRHead:
    """Standalone `F2` (`#419`) `SO(2)`-Invariant Distributional Quantile Critic (`CODAC-CVaR`).

    - Strictly monotone non-crossing `M_q = 16` quantiles via median anchor + cumulative `softplus`.
    - `a_1_gp` quantiles anchored identically to `0.0` (exact differential zero-point).
    - Twin lower-envelope risk-distorted `Mean-CVaR_05` selection with CODAC OOD penalty.
    - Params: `2,240` FP64 (`<= 3,800`); `enabled=False` -> `0` params & `0-ULP` OFF.
    """

    def __init__(
        self,
        *,
        domain: DomainCode,
        state_dim: int = 18,
        hidden_dim: int = 16,
        n_quantiles: int = 16,
        cvar_weight: float = 0.40,
        alpha_codac: float = 0.20,
        z_critic: float = 1.0,
        huber_kappa: float = 0.01,
        support_z_cap: float = 8.0,
        seed: int = 4202,
        enabled: bool = True,
    ) -> None:
        self.family: FamilyCode = validate_standalone_family("F2")
        self.domain: DomainCode = validate_domain(domain)
        self.state_dim = _require_strict_int_scalar(state_dim, "state_dim")
        self.hidden_dim = _require_strict_int_scalar(hidden_dim, "hidden_dim")
        self.n_quantiles = _require_strict_int_scalar(n_quantiles, "n_quantiles")
        if self.n_quantiles < 8:
            raise ValueError("F2_N_QUANTILES_LT_8")
        self.taus = (np.arange(self.n_quantiles, dtype=np.float64) + 0.5) / float(self.n_quantiles)
        self.cvar_weight = _require_strict_float_scalar(cvar_weight, "cvar_weight", lo=0.0, hi=1.0)
        self.alpha_codac = _require_strict_float_scalar(alpha_codac, "alpha_codac", lo=0.0)
        self.z_critic = _require_strict_float_scalar(z_critic, "z_critic", lo=0.0)
        self.huber_kappa = _require_strict_float_scalar(huber_kappa, "huber_kappa", lo=1e-6)
        self.seed = _require_strict_int_scalar(seed, "seed")
        if not isinstance(enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(enabled).__name__}")
        self.enabled = enabled
        self.std_scaler = ZeroVarSafeStandardizerV4B(support_z_cap=support_z_cap)
        self.is_fitted: bool = False
        self._params: dict[str, np.ndarray] = {}
        if self.enabled:
            self._init_params()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h, o_dim = self.state_dim, self.hidden_dim, 3 * self.n_quantiles
        sc = 1.0 / math.sqrt(float(d))
        self._params = {
            "z1_w1": rng.normal(0.0, sc, (d, h)),
            "z1_b1": np.zeros(h, dtype=np.float64),
            "z1_w2": np.zeros((h, o_dim), dtype=np.float64),
            "z1_b2": np.zeros(o_dim, dtype=np.float64),
            "z2_w1": rng.normal(0.0, sc, (d, h)),
            "z2_b1": np.zeros(h, dtype=np.float64),
            "z2_w2": np.zeros((h, o_dim), dtype=np.float64),
            "z2_b2": np.zeros(o_dim, dtype=np.float64),
        }
        if self.param_count() > MAX_HEAD_PARAMS_PER_FAMILY:
            raise ValueError(f"F2_PARAM_BUDGET_EXCEEDED: {self.param_count()}")

    def param_count(self) -> int:
        return sum(int(v.size) for v in self._params.values())

    def _raw_to_monotone_quantiles(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map `[B, 3, M_q]` logits to strictly non-decreasing quantiles `[B, 3, M_q]`."""
        base = raw[:, :, 0:1]
        inc_raw = raw[:, :, 1:]
        inc = _softplus_fp64(inc_raw - 5.0)  # tight strictly positive increments
        q_mon = np.concatenate([base, base + np.cumsum(inc, axis=-1)], axis=-1)
        q_mon = q_mon - 0.5 * float(self.n_quantiles - 1) * float(
            _softplus_fp64(np.array([-5.0]))[0]
        )
        return q_mon, _sigmoid_fp64(inc_raw - 5.0)

    def _eval_critic(
        self, idx: int, z_s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self._params
        k = f"z{idx}"
        out, h, dh = _mlp1_forward(z_s, p[f"{k}_w1"], p[f"{k}_b1"], p[f"{k}_w2"], p[f"{k}_b2"])
        raw = out.reshape(z_s.shape[0], 3, self.n_quantiles)
        q_mon, d_inc = self._raw_to_monotone_quantiles(raw)
        return q_mon, h, dh, d_inc

    def compute_codac_loss_and_grads(
        self,
        idx: int,
        z_s: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        """Exact scalar Huber-pinball + 4-arm CODAC Jensen loss & exact gradient (`B-P1-09`)."""
        idx_i = _require_strict_int_scalar(idx, "idx")
        if idx_i not in (1, 2):
            raise ValueError(f"F2_INVALID_CRITIC_IDX: {idx_i}")
        zs64 = validate_strict_fp32_fp64_array(z_s, name="z_s", ndim=2)
        y64 = validate_strict_fp32_fp64_array(y, name="y", ndim=2)
        if zs64.shape[1] != self.state_dim or y64.shape != (zs64.shape[0], 3):
            raise ValueError("F2_CODAC_LOSS_SHAPE_MISMATCH")
        if not self.enabled:
            raise RuntimeError("F2_HEAD_DISABLED")
        p = self._params
        k = f"z{idx_i}"
        n_m = float(zs64.shape[0])
        kappa = self.huber_kappa
        taus = self.taus[None, None, :]  # [1, 1, M_q]
        q_mon, h, dh, d_inc = self._eval_critic(idx_i, zs64)
        u = y64[:, :, None] - q_mon  # [M, 3, M_q]
        abs_u = np.abs(u)
        huber = np.where(abs_u <= kappa, 0.5 * u * u / kappa, abs_u - 0.5 * kappa)
        weight_tau = np.abs(taus - (u < 0.0).astype(np.float64))
        q_with_gp = np.concatenate(
            [q_mon, np.zeros((zs64.shape[0], 1, self.n_quantiles), dtype=np.float64)], axis=1
        )
        q_max = np.max(q_with_gp, axis=1, keepdims=True)
        lse = q_max[:, 0, :] + np.log(np.sum(np.exp(q_with_gp - q_max), axis=1))
        codac_term = lse - math.log(4.0) - np.mean(q_with_gp, axis=1)
        denom = n_m * float(self.n_quantiles)
        loss = float((np.sum(weight_tau * huber) + self.alpha_codac * np.sum(codac_term)) / denom)
        dhuber_du = np.where(abs_u <= kappa, u / kappa, np.sign(u))
        sm = _softmax_fp64(q_with_gp, axis=1)[:, :3, :]
        # Exact analytical gradient of `codac_term` wrt `q_mon` is `(sm - 0.25)` (`B-P1-09`)!
        g_q = (-weight_tau * dhuber_du + self.alpha_codac * (sm - 0.25)) / denom
        g_base = np.sum(g_q, axis=-1, keepdims=True)  # [M, 3, 1]
        g_cum = np.cumsum(g_q[:, :, 1:][:, :, ::-1], axis=-1)[:, :, ::-1] * d_inc
        g_raw = np.concatenate([g_base, g_cum], axis=-1).reshape(
            zs64.shape[0], 3 * self.n_quantiles
        )
        gw2 = h.T @ g_raw
        gb2 = np.sum(g_raw, axis=0)
        dh_back = (g_raw @ p[f"{k}_w2"].T) * dh
        gw1 = zs64.T @ dh_back
        gb1 = np.sum(dh_back, axis=0)
        return loss, {"w2": gw2, "b2": gb2, "w1": gw1, "b1": gb1}

    def fit_oof_pre_dev(
        self,
        states: np.ndarray,  # [M, state_dim]
        advantages_3arm: np.ndarray,  # [M, 3] paired differential utilities for NON_GP_ACTIONS
        *,
        n_steps: int = 80,
        lr: float = 1.5e-2,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        """Fit twin monotone quantile critics with CODAC conservative Huber-pinball loss."""
        x = validate_strict_fp32_fp64_array(states, name="f2_states", ndim=2)
        y = validate_strict_fp32_fp64_array(advantages_3arm, name="f2_advantages_3arm", ndim=2)
        ns = _require_strict_int_scalar(n_steps, "n_steps")
        lr_v = _require_strict_float_scalar(lr, "lr", lo=1e-9, hi=10.0)
        l2_v = _require_strict_float_scalar(l2_reg, "l2_reg", lo=0.0)
        if ns < 1:
            raise ValueError(f"F2_N_STEPS_LT_1: {ns}")
        if x.shape[1] != self.state_dim or y.shape != (x.shape[0], 3):
            raise ValueError("F2_FIT_SHAPE_MISMATCH")
        if not self.enabled:
            return {"family": self.family, "mode": "DISABLED_0ULP", "param_count": 0}
        z_s = self.std_scaler.fit(x)
        p = self._params
        last_loss = 0.0
        for _ in range(ns):
            for ci in (1, 2):
                k = f"z{ci}"
                last_loss, g_map = self.compute_codac_loss_and_grads(ci, z_s, y)
                p[f"{k}_w2"] -= lr_v * np.clip(g_map["w2"] + l2_v * p[f"{k}_w2"], -1.0, 1.0)
                p[f"{k}_b2"] -= lr_v * np.clip(g_map["b2"], -1.0, 1.0)
                p[f"{k}_w1"] -= lr_v * np.clip(g_map["w1"] + l2_v * p[f"{k}_w1"], -1.0, 1.0)
                p[f"{k}_b1"] -= lr_v * np.clip(g_map["b1"], -1.0, 1.0)
        self.is_fitted = True
        return {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
            "final_quantile_loss": last_loss,
        }

    def predict_quantiles_and_action(
        self,
        state_1d: np.ndarray,
        *,
        cvar_alpha: float = 0.05,
        feasible_actions: Sequence[ActionName] | None = None,
    ) -> tuple[ActionName, np.ndarray, dict[str, Any]]:
        """Validate inputs BEFORE OFF return; emit monotone `[3, M_q]` quantiles & CVaR action."""
        s64 = validate_strict_fp32_fp64_array(state_1d, name="f2_state_1d", ndim=1)
        if s64.shape != (self.state_dim,):
            raise ValueError(f"F2_STATE_DIM_MISMATCH: {s64.shape} != {(self.state_dim,)}")
        ca = _require_strict_float_scalar(cvar_alpha, "cvar_alpha", lo=1e-3, hi=0.5)
        allowed_set: set[ActionName] | None = None
        if feasible_actions is not None:
            if isinstance(feasible_actions, str | bytes) or not isinstance(
                feasible_actions, Sequence
            ):
                raise TypeError("FEASIBLE_ACTIONS_MUST_BE_SEQUENCE")
            allowed_set = set(feasible_actions)
            if not allowed_set or not allowed_set.issubset(CANONICAL_ACTIONS_A1_PLUS):
                raise ValueError("INVALID_FEASIBLE_ACTIONS")
        fallback_act: ActionName = (
            "a_1_gp"
            if (allowed_set is None or "a_1_gp" in allowed_set)
            else (
                "a_0_mand"
                if "a_0_mand" in allowed_set
                else next(a for a in CANONICAL_ACTIONS_A1_PLUS if a in allowed_set)
            )
        )
        if not self.enabled:
            return (
                fallback_act,
                np.zeros((3, self.n_quantiles), dtype=np.float64),
                {
                    "mode": (
                        "DISABLED_0ULP_GP"
                        if fallback_act == "a_1_gp"
                        else "DISABLED_LEGAL_FALLBACK"
                    ),
                    "in_support": True,
                },
            )
        if not self.is_fitted:
            raise RuntimeError("F2_HEAD_NOT_FITTED")
        z, in_sup, max_z = self.std_scaler.transform_with_support(s64)
        if not in_sup:
            return (
                fallback_act,
                np.zeros((3, self.n_quantiles), dtype=np.float64),
                {
                    "mode": (
                        "OOD_SUPPORT_FALLBACK_GP"
                        if fallback_act == "a_1_gp"
                        else "OOD_SUPPORT_LEGAL_FALLBACK"
                    ),
                    "in_support": False,
                    "max_abs_z": max_z,
                },
            )
        z2 = z[None, :]
        q1, _, _, _ = self._eval_critic(1, z2)
        q2, _, _, _ = self._eval_critic(2, z2)
        q_low = np.minimum(q1[0], q2[0])  # [3, M_q] lower envelope
        # Exact tail integral over lowest `alpha` quantile mass
        tail_mass = ca * float(self.n_quantiles)
        k_full = max(1, math.floor(tail_mass))
        frac = max(0.0, tail_mass - float(k_full))
        cvar = np.zeros(3, dtype=np.float64)
        for a_i in range(3):
            acc = float(np.sum(q_low[a_i, :k_full]))
            if frac > 0.0 and k_full < self.n_quantiles:
                acc += frac * float(q_low[a_i, k_full])
            cvar[a_i] = acc / max(tail_mass, float(k_full))
        q_mean = np.mean(q_low, axis=1)
        # Spec §2.3 L198: twin-disagreement LCB penalty (`- z_critic * SE_twin`)
        se_twin = 0.5 * np.mean(np.abs(q1[0] - q2[0]), axis=1)
        scores = (
            (1.0 - self.cvar_weight) * q_mean + self.cvar_weight * cvar - self.z_critic * se_twin
        )
        eff_scores = scores.copy()
        if allowed_set is not None:
            for a_i, aname in enumerate(NON_GP_ACTIONS_A1_PLUS):
                if aname not in allowed_set:
                    eff_scores[a_i] = -math.inf
        best_i = int(np.argmax(eff_scores))
        chosen: ActionName = (
            NON_GP_ACTIONS_A1_PLUS[best_i] if float(eff_scores[best_i]) > 1e-6 else fallback_act
        )
        return (
            chosen,
            q_low,
            {
                "mode": "ACTIVE_F2_CODAC_CVAR",
                "in_support": True,
                "mean_by_arm": {NON_GP_ACTIONS_A1_PLUS[i]: float(q_mean[i]) for i in range(3)},
                "cvar_by_arm": {NON_GP_ACTIONS_A1_PLUS[i]: float(cvar[i]) for i in range(3)},
                "score_by_arm": {NON_GP_ACTIONS_A1_PLUS[i]: float(scores[i]) for i in range(3)},
            },
        )


# ---- Head 3: `F3` (`Looped + MoE`) — Paired Counterfactual `CVaR-DrGRPO` (Zero Std Bias!) ----


class F3CounterfactualDrGRPOHead:
    """Standalone `F3` (`#419`) Exhaustive `G=4` Paired-Branch `CVaR-DrGRPO` (`arXiv:2503.20783`).

    - Advantage `A_DrGRPO(s_t, a_g) = U_diff(s_t, a_g) - mean_j U_diff(s_t, a_j)` with **ZERO**
      group-std division and **ZERO** trajectory-length normalization (exact scale linearity!).
    - Zero-initialized policy output layer -> `0-ULP` cold start on `a_1_gp` prior `pi_ref`.
    - Parameter count: `628` FP64 params (`<= 3,800`); `enabled=False` -> `0` params & `0-ULP` OFF.
    """

    def __init__(
        self,
        *,
        domain: DomainCode,
        state_dim: int = 18,
        hidden_dim: int = 24,
        beta_kl: float = 0.05,
        cvar_tail_mult: float = 2.0,
        conf_threshold: float = 0.45,
        support_z_cap: float = 8.0,
        seed: int = 4303,
        enabled: bool = True,
    ) -> None:
        self.family: FamilyCode = validate_standalone_family("F3")
        self.domain: DomainCode = validate_domain(domain)
        self.state_dim = _require_strict_int_scalar(state_dim, "state_dim")
        self.hidden_dim = _require_strict_int_scalar(hidden_dim, "hidden_dim")
        self.beta_kl = _require_strict_float_scalar(beta_kl, "beta_kl", lo=0.0)
        self.cvar_tail_mult = _require_strict_float_scalar(cvar_tail_mult, "cvar_tail_mult", lo=0.0)
        self.conf_threshold = _require_strict_float_scalar(
            conf_threshold, "conf_threshold", lo=0.25, hi=0.99
        )
        self.seed = _require_strict_int_scalar(seed, "seed")
        if not isinstance(enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(enabled).__name__}")
        self.enabled = enabled
        self.std_scaler = ZeroVarSafeStandardizerV4B(support_z_cap=support_z_cap)
        self.is_fitted: bool = False
        # Reference prior concentrated softly on `a_1_gp` (index 2 in CANONICAL_ACTIONS_A1_PLUS)
        self.pi_ref = np.array([0.10, 0.10, 0.70, 0.10], dtype=np.float64)
        self._params: dict[str, np.ndarray] = {}
        if self.enabled:
            self._init_params()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h = self.state_dim, self.hidden_dim
        sc = 1.0 / math.sqrt(float(d))
        self._params = {
            "w1": rng.normal(0.0, sc, (d, h)),
            "b1": np.zeros(h, dtype=np.float64),
            "w2": np.zeros((h, 4), dtype=np.float64),
            "b2": np.log(self.pi_ref).copy(),
            "skip": np.zeros((d, 4), dtype=np.float64),
        }
        if self.param_count() > MAX_HEAD_PARAMS_PER_FAMILY:
            raise ValueError(f"F3_PARAM_BUDGET_EXCEEDED: {self.param_count()}")

    def param_count(self) -> int:
        return sum(int(v.size) for v in self._params.values())

    @staticmethod
    def compute_drgrpo_advantages(paired_u_4arm: np.ndarray) -> np.ndarray:
        """Exact unbiased `Dr.GRPO` centered differential advantage (NO `/ std` division!)."""
        u = validate_strict_fp32_fp64_array(paired_u_4arm, name="paired_u_4arm", ndim=2)
        if u.shape[1] != 4:
            raise ValueError(f"EXPECTED_4_PAIRED_ARMS: got {u.shape}")
        return u - np.mean(u, axis=1, keepdims=True)

    def compute_policy_gradient_step(
        self,
        z_s: np.ndarray,
        paired_u_4arm: np.ndarray,
        tail_weights: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Compute exact FP64 `CVaR-DrGRPO` ascent gradient (linear in `paired_u_4arm`!)."""
        if not self.enabled:
            raise RuntimeError("F3_HEAD_DISABLED")
        z_v = validate_strict_fp32_fp64_array(z_s, name="f3_z_s", ndim=2)
        adv = self.compute_drgrpo_advantages(paired_u_4arm)  # [M, 4], ZERO std division!
        tw = validate_strict_fp32_fp64_array(tail_weights, name="f3_tail_weights", ndim=1)
        if (
            z_v.shape[1] != self.state_dim
            or adv.shape[0] != z_v.shape[0]
            or tw.shape != (z_v.shape[0],)
        ):
            raise ValueError("F3_POLICY_GRAD_SHAPE_MISMATCH")
        p = self._params
        out, h, dh = _mlp1_forward(z_v, p["w1"], p["b1"], p["w2"], p["b2"])
        logits = out + z_v @ p["skip"]
        probs = _softmax_fp64(logits, axis=1)  # [M, 4]
        n_m = float(z_v.shape[0])
        # d/d(logits) of sum_g w_t * pi_g * A_g = w_t * pi_g * (A_g - sum_j pi_j A_j)
        exp_a = np.sum(probs * adv, axis=1, keepdims=True)
        g_pg = (tw[:, None] * probs * (adv - exp_a)) / n_m
        # d/d(logits) of -beta_kl * KL(pi || pi_ref)
        log_ratio = np.log(np.maximum(probs, 1e-12)) - np.log(self.pi_ref[None, :])
        e_lr = np.sum(probs * log_ratio, axis=1, keepdims=True)
        g_kl = -(self.beta_kl * probs * (log_ratio - e_lr)) / n_m
        g_logits = g_pg + g_kl  # ascent direction
        dh_back = (g_logits @ p["w2"].T) * dh
        return {
            "w2": h.T @ g_logits,
            "b2": np.sum(g_logits, axis=0),
            "skip": z_v.T @ g_logits,
            "w1": z_v.T @ dh_back,
            "b1": np.sum(dh_back, axis=0),
        }

    def fit_oof_pre_dev(
        self,
        states: np.ndarray,  # [M, state_dim]
        paired_u_4arm: np.ndarray,  # [M, 4] for CANONICAL_ACTIONS_A1_PLUS (col 2 == 0.0 GP)
        gp_losses: np.ndarray,  # [M] causal train-fold GP losses for Rockafellar tail weighting
        *,
        n_steps: int = 80,
        lr: float = 5e-2,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        x = validate_strict_fp32_fp64_array(states, name="f3_states", ndim=2)
        u = validate_strict_fp32_fp64_array(paired_u_4arm, name="f3_paired_u_4arm", ndim=2)
        gl = validate_strict_fp32_fp64_array(gp_losses, name="f3_gp_losses", ndim=1)
        ns = _require_strict_int_scalar(n_steps, "n_steps")
        lr_v = _require_strict_float_scalar(lr, "lr", lo=1e-9, hi=10.0)
        l2_v = _require_strict_float_scalar(l2_reg, "l2_reg", lo=0.0)
        if ns < 1:
            raise ValueError(f"F3_N_STEPS_LT_1: {ns}")
        if x.shape[1] != self.state_dim or u.shape != (x.shape[0], 4) or gl.shape != (x.shape[0],):
            raise ValueError("F3_FIT_SHAPE_MISMATCH")
        if not self.enabled:
            return {"family": self.family, "mode": "DISABLED_0ULP", "param_count": 0}
        z_s = self.std_scaler.fit(x)
        zeta_05 = float(np.quantile(gl, 0.95))
        tail_w = 1.0 + self.cvar_tail_mult * (gl > zeta_05).astype(np.float64)
        p = self._params
        for _ in range(ns):
            grads = self.compute_policy_gradient_step(z_s, u, tail_w)
            for k in ("w1", "b1", "w2", "b2", "skip"):
                reg = l2_v * p[k] if k in ("w1", "w2", "skip") else 0.0
                p[k] += lr_v * np.clip(grads[k] - reg, -1.0, 1.0)
        self.is_fitted = True
        return {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
            "zeta_05_train": zeta_05,
        }

    def predict_action(
        self,
        state_1d: np.ndarray,
        *,
        feasible_actions: Sequence[ActionName] | None = None,
    ) -> tuple[ActionName, dict[str, Any]]:
        s64 = validate_strict_fp32_fp64_array(state_1d, name="f3_state_1d", ndim=1)
        if s64.shape != (self.state_dim,):
            raise ValueError(f"F3_STATE_DIM_MISMATCH: {s64.shape} != {(self.state_dim,)}")
        allowed_set: set[ActionName] | None = None
        if feasible_actions is not None:
            if isinstance(feasible_actions, str | bytes) or not isinstance(
                feasible_actions, Sequence
            ):
                raise TypeError("FEASIBLE_ACTIONS_MUST_BE_SEQUENCE")
            allowed_set = set(feasible_actions)
            if not allowed_set or not allowed_set.issubset(CANONICAL_ACTIONS_A1_PLUS):
                raise ValueError("INVALID_FEASIBLE_ACTIONS")
        fallback_act: ActionName = (
            "a_1_gp"
            if (allowed_set is None or "a_1_gp" in allowed_set)
            else (
                "a_0_mand"
                if "a_0_mand" in allowed_set
                else next(a for a in CANONICAL_ACTIONS_A1_PLUS if a in allowed_set)
            )
        )
        if not self.enabled:
            return fallback_act, {
                "mode": (
                    "DISABLED_0ULP_GP" if fallback_act == "a_1_gp" else "DISABLED_LEGAL_FALLBACK"
                ),
                "in_support": True,
            }
        if not self.is_fitted:
            raise RuntimeError("F3_HEAD_NOT_FITTED")
        z, in_sup, max_z = self.std_scaler.transform_with_support(s64)
        if not in_sup:
            return fallback_act, {
                "mode": (
                    "OOD_SUPPORT_FALLBACK_GP"
                    if fallback_act == "a_1_gp"
                    else "OOD_SUPPORT_LEGAL_FALLBACK"
                ),
                "in_support": False,
                "max_abs_z": max_z,
            }
        z2 = z[None, :]
        p = self._params
        out, _, _ = _mlp1_forward(z2, p["w1"], p["b1"], p["w2"], p["b2"])
        probs = _softmax_fp64(out + z2 @ p["skip"], axis=1)[0]
        eff_probs = probs.copy()
        if allowed_set is not None:
            for a_i, aname in enumerate(CANONICAL_ACTIONS_A1_PLUS):
                if aname not in allowed_set:
                    eff_probs[a_i] = -1.0
        best_i = int(np.argmax(eff_probs))
        chosen: ActionName = (
            CANONICAL_ACTIONS_A1_PLUS[best_i]
            if float(eff_probs[best_i]) >= self.conf_threshold
            else fallback_act
        )
        return chosen, {
            "mode": "ACTIVE_F3_DRGRPO",
            "in_support": True,
            "probs": {CANONICAL_ACTIONS_A1_PLUS[i]: float(probs[i]) for i in range(4)},
        }


# ---- Head 4: `F4` (`Liquid ODE + 26 Tools`) — Continuous-Time Little-`q` Execution Control ----


class F4ContinuousTimeExecHead:
    """Standalone `F4` (`#419`) Continuous-Time Little-`q` (`Jia & Zhou 2023`) Execution Policy.

    - Parameterizes physical trading rate `kappa = 1 - exp(-softplus(g_theta(s)) * dt_eff)` so
      `dt_eff -> 0 => kappa -> 0` continuously (`0` impulse turnover arbitrage!).
    - Params: `1,406` FP64 (`<= 3,800`); `enabled=False` -> `0` params & `0-ULP` OFF.
    """

    def __init__(
        self,
        *,
        domain: DomainCode,
        state_dim: int = 20,  # 6 base + 6 domain + 8 F4 telemetry
        hidden_dim: int = 20,
        support_z_cap: float = 8.0,
        seed: int = 4404,
        enabled: bool = True,
    ) -> None:
        self.family: FamilyCode = validate_standalone_family("F4")
        self.domain: DomainCode = validate_domain(domain)
        self.state_dim = _require_strict_int_scalar(state_dim, "state_dim")
        self.hidden_dim = _require_strict_int_scalar(hidden_dim, "hidden_dim")
        self.seed = _require_strict_int_scalar(seed, "seed")
        if not isinstance(enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(enabled).__name__}")
        self.enabled = enabled
        self.std_scaler = ZeroVarSafeStandardizerV4B(support_z_cap=support_z_cap)
        self.dist = BijectiveTanhGaussianFP64(low=0.0, high=1.0)
        self.is_fitted: bool = False
        self._params: dict[str, np.ndarray] = {}
        if self.enabled:
            self._init_params()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h = self.state_dim, self.hidden_dim
        sc = 1.0 / math.sqrt(float(d))
        sc_q = 1.0 / math.sqrt(float(d + 2))
        self._params = {
            "v_w1": rng.normal(0.0, sc, (d, h)),
            "v_b1": np.zeros(h, dtype=np.float64),
            "v_w2": np.zeros((h, 1), dtype=np.float64),
            "v_b2": np.zeros(1, dtype=np.float64),
            "q_w1": rng.normal(0.0, sc_q, (d + 2, h)),
            "q_b1": np.zeros(h, dtype=np.float64),
            "q_w2": rng.normal(0.0, 0.05, (h, 1)),
            "q_b2": np.zeros(1, dtype=np.float64),
            "q_skip": np.zeros((d + 2, 1), dtype=np.float64),
            "pi_w1": rng.normal(0.0, sc, (d, h)),
            "pi_b1": np.zeros(h, dtype=np.float64),
            "pi_w2": np.zeros((h, 2), dtype=np.float64),
            # Cold-start: high exec rate (g_k=2.5) & low continuous-time derisk rate (g_nu=-2.5)
            "pi_b2": np.array([2.5, -2.5], dtype=np.float64),
        }
        if self.param_count() > MAX_HEAD_PARAMS_PER_FAMILY:
            raise ValueError(f"F4_PARAM_BUDGET_EXCEEDED: {self.param_count()}")

    def param_count(self) -> int:
        return sum(int(v.size) for v in self._params.values())

    def _eval_little_q(self, z_s: np.ndarray, act_2d: np.ndarray) -> np.ndarray:
        p = self._params
        xa = np.concatenate([z_s, act_2d], axis=1)
        q_out, _, _ = _mlp1_forward(xa, p["q_w1"], p["q_b1"], p["q_w2"], p["q_b2"])
        return (q_out + xa @ p["q_skip"]).reshape(-1)

    def fit_oof_pre_dev(
        self,
        states: np.ndarray,  # [M, state_dim]
        actions_2d: np.ndarray,  # [M, 2]: (kappa, nu) in [0, 1]^2
        diff_targets: np.ndarray,  # [M] K-step differential utility
        dt_eff_seq: np.ndarray,  # [M] positive inter-bar time intervals
        *,
        next_states: np.ndarray | None = None,  # optional [M, state_dim] for Jia-Zhou dV/dt
        horizon_k: int = 5,
        n_steps: int = 80,
        lr: float = 1e-2,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        """Fit continuous-time martingale little-`q` critic & rate-controlled actor."""
        x = validate_strict_fp32_fp64_array(states, name="f4_states", ndim=2)
        act = validate_strict_fp32_fp64_array(actions_2d, name="f4_actions_2d", ndim=2)
        y = validate_strict_fp32_fp64_array(diff_targets, name="f4_diff_targets", ndim=1)
        dts = validate_strict_fp32_fp64_array(dt_eff_seq, name="f4_dt_eff_seq", ndim=1)
        hk = _require_strict_int_scalar(horizon_k, "horizon_k")
        ns = _require_strict_int_scalar(n_steps, "n_steps")
        lr_v = _require_strict_float_scalar(lr, "lr", lo=1e-9, hi=10.0)
        l2_v = _require_strict_float_scalar(l2_reg, "l2_reg", lo=0.0)
        if hk < 1 or ns < 1:
            raise ValueError(f"F4_INVALID_HORIZON_OR_STEPS: horizon_k={hk}, n_steps={ns}")
        if (
            x.shape[1] != self.state_dim
            or act.shape != (x.shape[0], 2)
            or y.shape != (x.shape[0],)
            or dts.shape != (x.shape[0],)
        ):
            raise ValueError("F4_FIT_SHAPE_MISMATCH")
        x_next: np.ndarray | None = None
        if next_states is not None:
            x_next = validate_strict_fp32_fp64_array(next_states, name="f4_next_states", ndim=2)
            if x_next.shape != x.shape:
                raise ValueError("F4_NEXT_STATES_SHAPE_MISMATCH")
        if bool(np.any(act < 0.0)) or bool(np.any(act > 1.0)):
            raise ValueError("F4_ACTIONS_OUT_OF_0_1")
        if bool(np.any(dts <= 0.0)):
            raise ValueError("F4_DT_EFF_MUST_BE_POSITIVE")
        if not self.enabled:
            return {"family": self.family, "mode": "DISABLED_0ULP", "param_count": 0}
        z_s = self.std_scaler.fit(x)
        z_next: np.ndarray | None = None
        if (
            x_next is not None
            and self.std_scaler.mean_ is not None
            and self.std_scaler.std_ is not None
        ):
            z_next = (x_next - self.std_scaler.mean_) / self.std_scaler.std_
        n_m = float(x.shape[0])
        base_rate_tgt = y / (float(hk) * dts)  # continuous-time instantaneous advantage rate!
        p = self._params
        xa = np.concatenate([z_s, act], axis=1)
        a_gp = np.broadcast_to(np.array([[1.0, 0.0]], dtype=np.float64), (x.shape[0], 2))
        xa_gp = np.concatenate([z_s, a_gp], axis=1)
        last_loss = 0.0
        for _ in range(ns):
            # 1) Value baseline V(s) (computed pre-update for Jia-Zhou martingale dV/dt!)
            v_out, h_v, dh_v = _mlp1_forward(z_s, p["v_w1"], p["v_b1"], p["v_w2"], p["v_b2"])
            v_cur = v_out.reshape(-1)
            if z_next is not None:
                v_nxt_out, _, _ = _mlp1_forward(z_next, p["v_w1"], p["v_b1"], p["v_w2"], p["v_b2"])
                rate_tgt = (y + v_nxt_out.reshape(-1) - v_cur) / (float(hk) * dts)
            else:
                rate_tgt = base_rate_tgt

            # 2) Little-q martingale regression (`q(s, a) ~ (dU + dV) / (K * dt_eff)`) + GP=0
            q_mlp, h_q, dh_q = _mlp1_forward(xa, p["q_w1"], p["q_b1"], p["q_w2"], p["q_b2"])
            q_pred = (q_mlp + xa @ p["q_skip"]).reshape(-1)
            err_q = q_pred - rate_tgt
            last_loss = float(0.5 * np.mean(err_q * err_q))
            gq = err_q / n_m
            q_gp_mlp, h_qgp, dh_qgp = _mlp1_forward(
                xa_gp, p["q_w1"], p["q_b1"], p["q_w2"], p["q_b2"]
            )
            q_gp_pred = (q_gp_mlp + xa_gp @ p["q_skip"]).reshape(-1)
            g_qgp = (0.5 * q_gp_pred) / n_m
            q_w2_snap = p["q_w2"].copy()
            dhq = (gq[:, None] @ q_w2_snap.T) * dh_q
            dhq_gp = (g_qgp[:, None] @ q_w2_snap.T) * dh_qgp
            p["q_skip"] -= lr_v * np.clip(
                xa.T @ gq[:, None] + xa_gp.T @ g_qgp[:, None] + l2_v * p["q_skip"], -1.0, 1.0
            )
            gw2 = h_q.T @ gq[:, None] + h_qgp.T @ g_qgp[:, None] + l2_v * q_w2_snap
            gb2 = np.array([float(np.sum(gq + g_qgp))], dtype=np.float64)
            gw1 = xa.T @ dhq + xa_gp.T @ dhq_gp + l2_v * p["q_w1"]
            gb1 = np.sum(dhq + dhq_gp, axis=0)
            p["q_w2"] -= lr_v * np.clip(gw2, -1.0, 1.0)
            p["q_b2"] -= lr_v * np.clip(gb2, -1.0, 1.0)
            p["q_w1"] -= lr_v * np.clip(gw1, -1.0, 1.0)
            p["q_b1"] -= lr_v * np.clip(gb1, -1.0, 1.0)

            # Update V(s) with pre-update `v_w2` snapshot (`B-P1-11`)!
            err_v = v_cur - y
            gv = err_v / n_m
            v_w2_snap = p["v_w2"].copy()
            dhv = (gv[:, None] @ v_w2_snap.T) * dh_v
            p["v_w2"] -= lr_v * np.clip(h_v.T @ gv[:, None] + l2_v * v_w2_snap, -1.0, 1.0)
            p["v_b2"] -= lr_v * np.array([float(np.sum(gv))], dtype=np.float64)
            p["v_w1"] -= lr_v * np.clip(z_s.T @ dhv + l2_v * p["v_w1"], -1.0, 1.0)
            p["v_b1"] -= lr_v * np.clip(np.sum(dhv, axis=0), -1.0, 1.0)

            # 3) Advantage-weighted continuous-time actor update with pre-update `pi_w2` snapshot!
            q_val = q_pred * (float(hk) * dts)
            w_awr = np.exp(np.clip(2.0 * (q_val - v_cur), -4.0, 4.0))
            w_awr = w_awr / max(float(np.sum(w_awr)), 1e-12)
            kap_c = np.clip(act[:, 0], 1e-3, 1.0 - 1e-3)
            lam_k_tgt = -np.log(1.0 - kap_c) / dts
            g_k_tgt = np.log(np.expm1(np.clip(lam_k_tgt, 1e-4, 20.0)))
            nu_c = np.clip(act[:, 1], 1e-3, 1.0 - 1e-3)
            lam_nu_tgt = -np.log(1.0 - nu_c) / dts
            g_nu_tgt = np.log(np.expm1(np.clip(lam_nu_tgt, 1e-4, 20.0)))
            out_pi, h_pi, dh_pi = _mlp1_forward(z_s, p["pi_w1"], p["pi_b1"], p["pi_w2"], p["pi_b2"])
            g_out = np.zeros_like(out_pi)
            g_out[:, 0] = w_awr * (out_pi[:, 0] - g_k_tgt)
            g_out[:, 1] = w_awr * (out_pi[:, 1] - g_nu_tgt)
            pi_w2_snap = p["pi_w2"].copy()
            dhp = (g_out @ pi_w2_snap.T) * dh_pi
            p["pi_w2"] -= lr_v * np.clip(h_pi.T @ g_out + l2_v * pi_w2_snap, -1.0, 1.0)
            p["pi_b2"] -= lr_v * np.clip(np.sum(g_out, axis=0), -1.0, 1.0)
            p["pi_w1"] -= lr_v * np.clip(z_s.T @ dhp + l2_v * p["pi_w1"], -1.0, 1.0)
            p["pi_b1"] -= lr_v * np.clip(np.sum(dhp, axis=0), -1.0, 1.0)

        self.is_fitted = True
        return {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
            "final_little_q_loss": last_loss,
        }

    def predict_execution_rate(
        self,
        state_1d: np.ndarray,
        *,
        dt_eff: float,
    ) -> tuple[tuple[float, float], dict[str, Any]]:
        """Return `(kappa, nu)` with continuous `dt_eff -> 0 => (0, 0)` on ALL paths (`B-P0-09`)."""
        s64 = validate_strict_fp32_fp64_array(state_1d, name="f4_state_1d", ndim=1)
        dt_v = _require_strict_float_scalar(dt_eff, "dt_eff", lo=0.0, hi=30.0)
        if s64.shape != (self.state_dim,):
            raise ValueError(f"F4_STATE_DIM_MISMATCH: {s64.shape} != {(self.state_dim,)}")
        if not self.enabled:
            return (1.0, 0.0), {"mode": "DISABLED_0ULP_GP", "in_support": True}
        if not self.is_fitted:
            raise RuntimeError("F4_HEAD_NOT_FITTED")
        z, in_sup, max_z = self.std_scaler.transform_with_support(s64)
        # Exact zero-interval limit BEFORE OOD & critic fallback (`B-P0-09`)!
        if dt_v == 0.0:
            return (0.0, 0.0), {
                "mode": "F4_ZERO_DT_NO_IMPULSE",
                "in_support": in_sup,
                "max_abs_z": max_z,
                "dt_eff": dt_v,
            }
        # Time-consistent GP fallback rate: exact 0.0 at dt=0, 4e-11 at 1e-12, exact 1.0 at dt=1.0!
        gp_kappa_ct = float(-math.expm1(-40.0 * dt_v))
        if not in_sup:
            return (gp_kappa_ct, 0.0), {
                "mode": "OOD_SUPPORT_FALLBACK_GP",
                "in_support": False,
                "max_abs_z": max_z,
                "dt_eff": dt_v,
            }
        z2 = z[None, :]
        p = self._params
        out_pi, _, _ = _mlp1_forward(z2, p["pi_w1"], p["pi_b1"], p["pi_w2"], p["pi_b2"])
        lam_k = float(_softplus_fp64(np.array([out_pi[0, 0]]))[0])
        lam_nu = float(_softplus_fp64(np.array([out_pi[0, 1]]))[0])
        kappa = float(-math.expm1(-lam_k * dt_v))
        nu = float(-math.expm1(-lam_nu * dt_v))
        # Gate active execution control against learned little-`q` critic vs time-consistent GP!
        q_act = float(self._eval_little_q(z2, np.array([[kappa, nu]], dtype=np.float64))[0])
        q_gp = float(max(0.0, float(self._eval_little_q(z2, np.array([[gp_kappa_ct, 0.0]]))[0])))
        if q_act <= q_gp:
            return (gp_kappa_ct, 0.0), {
                "mode": "F4_CRITIC_CONSERVATIVE_GP",
                "in_support": True,
                "q_act": q_act,
                "q_gp": q_gp,
                "dt_eff": dt_v,
            }
        return (kappa, nu), {
            "mode": "ACTIVE_F4_CONT_TIME",
            "in_support": True,
            "lam_rate": lam_k,
            "lam_nu_rate": lam_nu,
            "q_act": q_act,
            "q_gp": q_gp,
            "dt_eff": dt_v,
        }


# ---- Head 5: `F5` (`TabM Apex`) — Epistemic-Gated `E=5` EDAC/PBRL + `A1+` Support Reg ----


class F5TabMEDACSupportHead:
    """Standalone `F5` (`#419`) Epistemic-Uncertainty-Gated `EDAC/PBRL` + `A1+` Support Reg.

    - Monotone `4`-param per-asset `TabM` Bessel epistemic shrinkage gate `g_i in (0, 1]`
      (`c0 = c1 = c2 = 0` -> exact `0-ULP` identity `1.0`).
    - `E = 5` diversified Q-ensemble (`EDAC` cosine gradient-diversity regularizer + `PBRL`
      pessimistic lower-confidence value `mean - beta * std` + `TD3+BC` `A1+` support anchor).
    - Params: `2,207` FP64 (`<= 3,800`); `enabled=False` -> `0` params & `0-ULP` OFF.
    """

    def __init__(
        self,
        *,
        domain: DomainCode,
        state_dim: int = 18,
        hidden_dim: int = 16,
        n_ensemble: int = 5,
        eta_edac: float = 0.25,
        beta_pbrl: float = 1.5,
        lambda_support: float = 0.50,
        ood_std_cap: float = 0.50,
        support_z_cap: float = 8.0,
        seed: int = 4505,
        enabled: bool = True,
    ) -> None:
        self.family: FamilyCode = validate_standalone_family("F5")
        self.domain: DomainCode = validate_domain(domain)
        self.state_dim = _require_strict_int_scalar(state_dim, "state_dim")
        self.hidden_dim = _require_strict_int_scalar(hidden_dim, "hidden_dim")
        self.n_ensemble = _require_strict_int_scalar(n_ensemble, "n_ensemble")
        if self.n_ensemble < 3:
            raise ValueError("F5_EDAC_REQUIRES_GE_3_HEADS")
        self.eta_edac = _require_strict_float_scalar(eta_edac, "eta_edac", lo=0.0)
        self.beta_pbrl = _require_strict_float_scalar(beta_pbrl, "beta_pbrl", lo=0.0)
        self.lambda_support = _require_strict_float_scalar(lambda_support, "lambda_support", lo=0.0)
        self.ood_std_cap = _require_strict_float_scalar(ood_std_cap, "ood_std_cap", lo=1e-4)
        self.seed = _require_strict_int_scalar(seed, "seed")
        if not isinstance(enabled, bool):
            raise TypeError(f"ENABLED_MUST_BE_BOOL: got {type(enabled).__name__}")
        self.enabled = enabled
        self.std_scaler = ZeroVarSafeStandardizerV4B(support_z_cap=support_z_cap)
        self.is_fitted: bool = False
        self._params: dict[str, np.ndarray] = {}
        if self.enabled:
            self._init_params()

    def _init_params(self) -> None:
        rng = np.random.default_rng(self.seed)
        d, h = self.state_dim, self.hidden_dim
        sc_q = 1.0 / math.sqrt(float(d + 2))
        sc_a = 1.0 / math.sqrt(float(d))
        p: dict[str, np.ndarray] = {
            # Monotone per-asset shrinkage params `(c0, c1, c2, tau)` (>= 0 enforced via clamp)
            "gate_params": np.array([0.0, 0.0, 0.0, 1e-3], dtype=np.float64),
            "act_w1": rng.normal(0.0, sc_a, (d, h)),
            "act_b1": np.zeros(h, dtype=np.float64),
            "act_w2": np.zeros((h, 2), dtype=np.float64),
            "act_b2": np.array([2.0, -2.0], dtype=np.float64),
        }
        for e in range(self.n_ensemble):
            p[f"q{e}_w1"] = rng.normal(0.0, sc_q, (d + 2, h))
            p[f"q{e}_b1"] = np.zeros(h, dtype=np.float64)
            p[f"q{e}_w2"] = rng.normal(0.0, 0.02, (h, 1))
            p[f"q{e}_b2"] = np.zeros(1, dtype=np.float64)
            p[f"q{e}_skip"] = np.zeros((d + 2, 1), dtype=np.float64)
        self._params = p
        if self.param_count() > MAX_HEAD_PARAMS_PER_FAMILY:
            raise ValueError(f"F5_PARAM_BUDGET_EXCEEDED: {self.param_count()}")

    def param_count(self) -> int:
        return sum(int(v.size) for v in self._params.values())

    def compute_per_asset_epistemic_shrinkage(
        self,
        *,
        tabm_epistemic_var: np.ndarray,
        tabm_dir_consensus: np.ndarray,
        alpha_t: np.ndarray,
        sigma_t: np.ndarray,
    ) -> np.ndarray:
        """Monotone gate `g_i in (0, 1]` (`c0=c1=c2=0` or `enabled=False` -> `0-ULP` `1.0`)."""
        ev = validate_strict_fp32_fp64_array(tabm_epistemic_var, name="tabm_epistemic_var", ndim=1)
        dc = validate_strict_fp32_fp64_array(tabm_dir_consensus, name="tabm_dir_consensus", ndim=1)
        a_v = validate_strict_fp32_fp64_array(alpha_t, name="alpha_t", ndim=1)
        s_v = validate_strict_fp32_fp64_array(sigma_t, name="sigma_t", ndim=1)
        if not (ev.shape == dc.shape == a_v.shape == s_v.shape):
            raise ValueError("F5_GATE_SHAPE_MISMATCH")
        if bool(np.any(ev < 0.0)) or bool(np.any(dc < 0.0)) or bool(np.any(dc > 1.0 + 1e-12)):
            raise ValueError("F5_GATE_INVALID_EPISTEMIC_DOMAIN")
        if not self.enabled:
            return np.ones_like(ev, dtype=np.float64)
        gp = self._params["gate_params"]
        c0 = max(float(gp[0]), 0.0)
        c1 = max(float(gp[1]), 0.0)
        c2 = max(float(gp[2]), 0.0)
        tau = max(float(gp[3]), 1e-4)
        if c0 == 0.0 and c1 == 0.0 and c2 == 0.0:
            return np.ones_like(ev, dtype=np.float64)
        num = np.power(np.clip(dc, 1e-6, 1.0), c2)
        den = 1.0 + c0 * (ev / (a_v * a_v + tau * tau)) + c1 * (np.sqrt(ev) / np.maximum(s_v, 1e-4))
        return np.clip(num / den, 1e-6, 1.0)

    def _eval_q_head_and_action_grad(
        self, e: int, z_s: np.ndarray, act: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self._params
        xa = np.concatenate([z_s, act], axis=1)
        pre = xa @ p[f"q{e}_w1"] + p[f"q{e}_b1"]
        h, dh, ddh = _silu_fp64_with_second(pre)
        q_v = (h @ p[f"q{e}_w2"] + p[f"q{e}_b2"] + xa @ p[f"q{e}_skip"]).reshape(-1)
        # Exact dQ_e / d(act) [M, 2] for EDAC gradient diversity!
        d_pre = dh * p[f"q{e}_w2"].T  # [M, H]
        grad_a = (
            d_pre @ p[f"q{e}_w1"][self.state_dim :, :].T
            + p[f"q{e}_skip"][self.state_dim :, 0][None, :]
        )
        return q_v, grad_a, h, dh, ddh, xa

    def compute_edac_loss_and_grads(
        self,
        z_s: np.ndarray,
        act: np.ndarray,
    ) -> tuple[
        float,
        float,
        list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        list[dict[str, np.ndarray]],
    ]:
        """Exact scalar EDAC loss & full analytical 2nd-derivative (`phi''`) gradients (`B-P0-10`).

        Scalar objective:
          `L_EDAC = (eta_edac / (2 * (E - 1) * M)) * sum_{m, e != j} <u_e(s_m, a_m), u_j(s_m, a_m)>`
        where `u_e = g_e / sqrt(||g_e||^2 + 1e-12)` and `g_e = dQ_e / da`.
        Propagates the exact `phi''(pre)` curvature term into ALL of `q{e}_w1`, `q{e}_b1`,
        `q{e}_w2`, and `q{e}_skip` (`< 1e-10` vs central finite differences!).
        """
        zs64 = validate_strict_fp32_fp64_array(z_s, name="z_s", ndim=2)
        act64 = validate_strict_fp32_fp64_array(act, name="act", ndim=2)
        if zs64.shape[1] != self.state_dim or act64.shape != (zs64.shape[0], 2):
            raise ValueError("F5_EDAC_LOSS_SHAPE_MISMATCH")
        if not self.enabled:
            raise RuntimeError("F5_HEAD_DISABLED")
        p = self._params
        m_rows = int(zs64.shape[0])
        n_m = float(m_rows)
        grad_a_list: list[np.ndarray] = []
        cache: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        for e in range(self.n_ensemble):
            qv, ga, h, dh, ddh, xa = self._eval_q_head_and_action_grad(e, zs64, act64)
            grad_a_list.append(ga)
            cache.append((qv, ga, h, dh, ddh, xa))
        norms = [np.sqrt(np.sum(ga * ga, axis=1, keepdims=True) + 1e-12) for ga in grad_a_list]
        unit_ga = [ga / nm for ga, nm in zip(grad_a_list, norms, strict=True)]
        cos_sum = 0.0
        scale_edac = self.eta_edac / float(self.n_ensemble - 1)
        grads_by_head: list[dict[str, np.ndarray]] = []
        for e in range(self.n_ensemble):
            _, _, _, dh, ddh, xa = cache[e]
            d_ga_e = np.zeros((m_rows, 2), dtype=np.float64)
            for j in range(self.n_ensemble):
                if j != e:
                    cos_ej = np.sum(unit_ga[e] * unit_ga[j], axis=1, keepdims=True)
                    cos_sum += float(np.mean(cos_ej))
                    d_ga_e += (unit_ga[j] - cos_ej * unit_ga[e]) / norms[e]
            d_ga_e *= scale_edac / n_m
            w2_snap = p[f"q{e}_w2"]  # [H, 1]
            w1_act = p[f"q{e}_w1"][self.state_dim :, :]  # [2, H]
            proj = d_ga_e @ w1_act  # [M, H]
            d_pre_edac = proj * (w2_snap.T * ddh)  # [M, H] exact phi'' term!
            g_edac_skip = np.zeros_like(p[f"q{e}_skip"])
            g_edac_skip[self.state_dim :, 0] = np.sum(d_ga_e, axis=0)
            g_edac_w2 = np.sum(proj * dh, axis=0, keepdims=True).T
            g_edac_w1 = xa.T @ d_pre_edac
            g_edac_w1[self.state_dim :, :] += d_ga_e.T @ (dh * w2_snap.T)
            g_edac_b1 = np.sum(d_pre_edac, axis=0)
            grads_by_head.append(
                {
                    "skip": g_edac_skip,
                    "w2": g_edac_w2,
                    "w1": g_edac_w1,
                    "b1": g_edac_b1,
                }
            )
        mean_edac_cos = cos_sum / float(self.n_ensemble * (self.n_ensemble - 1))
        edac_loss = 0.5 * scale_edac * cos_sum
        return edac_loss, mean_edac_cos, cache, grads_by_head

    def fit_oof_pre_dev(
        self,
        states: np.ndarray,  # [M, state_dim]
        actions_2d: np.ndarray,  # [M, 2] in [0, 1]^2
        a1_plus_anchor_2d: np.ndarray,  # [M, 2] certified A1+ baseline actions
        diff_targets: np.ndarray,  # [M]
        *,
        gate_params_init: tuple[float, float, float, float] | None = None,
        gate_oof_epistemic_var: np.ndarray | None = None,
        gate_oof_dir_consensus: np.ndarray | None = None,
        gate_oof_alpha: np.ndarray | None = None,
        gate_oof_sigma: np.ndarray | None = None,
        gate_oof_realized: np.ndarray | None = None,
        n_steps: int = 80,
        lr: float = 1e-2,
        l2_reg: float = 1e-3,
    ) -> dict[str, Any]:
        x = validate_strict_fp32_fp64_array(states, name="f5_states", ndim=2)
        act = validate_strict_fp32_fp64_array(actions_2d, name="f5_actions_2d", ndim=2)
        anc = validate_strict_fp32_fp64_array(a1_plus_anchor_2d, name="f5_a1_anchor", ndim=2)
        y = validate_strict_fp32_fp64_array(diff_targets, name="f5_diff_targets", ndim=1)
        ns = _require_strict_int_scalar(n_steps, "n_steps")
        lr_v = _require_strict_float_scalar(lr, "lr", lo=1e-9, hi=10.0)
        l2_v = _require_strict_float_scalar(l2_reg, "l2_reg", lo=0.0)
        if ns < 1:
            raise ValueError(f"F5_N_STEPS_LT_1: {ns}")
        if (
            x.shape[1] != self.state_dim
            or act.shape != (x.shape[0], 2)
            or anc.shape != act.shape
            or y.shape != (x.shape[0],)
        ):
            raise ValueError("F5_FIT_SHAPE_MISMATCH")
        if (
            bool(np.any(act < 0.0))
            or bool(np.any(act > 1.0))
            or bool(np.any(anc < 0.0))
            or bool(np.any(anc > 1.0))
        ):
            raise ValueError("F5_ACTIONS_OR_ANCHOR_OUT_OF_0_1")
        # Validate optional gate_params_init and OOF arrays BEFORE OFF early return (`B-T02-P1-05`)!
        init_gate_tuple: tuple[float, float, float, float] | None = None
        if gate_params_init is not None:
            if isinstance(gate_params_init, str | bytes) or not isinstance(
                gate_params_init, Sequence | np.ndarray
            ):
                raise TypeError("F5_GATE_PARAMS_INIT_MUST_BE_LEN4_SEQUENCE")
            if len(gate_params_init) != 4:
                raise ValueError(f"F5_GATE_PARAMS_INIT_LEN_MISMATCH: {len(gate_params_init)} != 4")
            init_gate_tuple = (
                _require_strict_float_scalar(gate_params_init[0], "gate_params_init[0]", lo=0.0),
                _require_strict_float_scalar(gate_params_init[1], "gate_params_init[1]", lo=0.0),
                _require_strict_float_scalar(gate_params_init[2], "gate_params_init[2]", lo=0.0),
                _require_strict_float_scalar(gate_params_init[3], "gate_params_init[3]", lo=1e-4),
            )
        oof_args = (
            gate_oof_epistemic_var,
            gate_oof_dir_consensus,
            gate_oof_alpha,
            gate_oof_sigma,
            gate_oof_realized,
        )
        n_oof_provided = sum(a is not None for a in oof_args)
        if 0 < n_oof_provided < 5:
            raise ValueError("F5_PARTIAL_GATE_OOF_EVIDENCE_FORBIDDEN")
        g_ev = g_dc = g_al = g_sg = g_re = None
        if n_oof_provided == 5:
            g_ev = validate_strict_fp32_fp64_array(
                gate_oof_epistemic_var, name="gate_oof_ev", ndim=1
            )
            g_dc = validate_strict_fp32_fp64_array(
                gate_oof_dir_consensus, name="gate_oof_dc", ndim=1
            )
            g_al = validate_strict_fp32_fp64_array(gate_oof_alpha, name="gate_oof_alpha", ndim=1)
            g_sg = validate_strict_fp32_fp64_array(gate_oof_sigma, name="gate_oof_sigma", ndim=1)
            g_re = validate_strict_fp32_fp64_array(
                gate_oof_realized, name="gate_oof_realized", ndim=1
            )
            if not (g_ev.shape == g_dc.shape == g_al.shape == g_sg.shape == g_re.shape):
                raise ValueError("F5_GATE_OOF_SHAPE_MISMATCH")
            if (
                bool(np.any(g_ev < 0.0))
                or bool(np.any(g_dc < 0.0))
                or bool(np.any(g_dc > 1.0 + 1e-12))
            ):
                raise ValueError("F5_GATE_OOF_INVALID_DOMAIN")
            if int(g_re.shape[0]) < 16:
                raise ValueError(f"F5_GATE_OOF_INSUFFICIENT_SAMPLES: {int(g_re.shape[0])} < 16")
        if not self.enabled:
            return {"family": self.family, "mode": "DISABLED_0ULP", "param_count": 0}
        m_rows = int(x.shape[0])
        if m_rows < 8:
            raise ValueError(f"F5_INSUFFICIENT_SAMPLES: {m_rows} < 8")

        z_s = self.std_scaler.fit(x)
        n_m = float(m_rows)
        p = self._params

        tau_g = init_gate_tuple[3] if init_gate_tuple is not None else 1e-3
        gate_accepted = False
        if (
            g_ev is not None
            and g_dc is not None
            and g_al is not None
            and g_sg is not None
            and g_re is not None
        ):
            g_len = int(g_re.shape[0])
            split_g = g_len // 2
            # Unconditional 7-session purge/embargo (`B-T02-P0-09`): NEVER shrink below 7!
            emb_g = 7
            if (split_g - emb_g) >= 4:
                r_snr = g_ev / (g_al * g_al + tau_g * tau_g)
                r_std = np.sqrt(g_ev) / np.maximum(g_sg, 1e-4)
                dc_c = np.clip(g_dc, 1e-6, 1.0)
                y_gate = g_re
                al_gate = g_al
                tr_sl = slice(0, split_g - emb_g)
                va_sl = slice(split_g, g_len)
                cands: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
                if init_gate_tuple is not None:
                    cands.append((init_gate_tuple[0], init_gate_tuple[1], init_gate_tuple[2]))
                for c0_v in (0.0, 0.25, 0.75, 1.5):
                    for c1_v in (0.0, 0.2, 0.6):
                        for c2_v in (0.0, 0.5):
                            if (c0_v, c1_v, c2_v) not in cands:
                                cands.append((c0_v, c1_v, c2_v))

                def _score_gate(c0_v: float, c1_v: float, c2_v: float, sl: slice) -> float:
                    if c0_v == 0.0 and c1_v == 0.0 and c2_v == 0.0:
                        gv = np.ones(y_gate[sl].shape[0], dtype=np.float64)
                    else:
                        gv = np.clip(
                            np.power(dc_c[sl], c2_v) / (1.0 + c0_v * r_snr[sl] + c1_v * r_std[sl]),
                            1e-6,
                            1.0,
                        )
                    return -float(np.mean((gv * al_gate[sl] - y_gate[sl]) ** 2))

                best_tr = (0.0, 0.0, 0.0)
                best_tr_sc = _score_gate(0.0, 0.0, 0.0, tr_sl)
                for c0_v, c1_v, c2_v in cands[1:]:
                    sc = _score_gate(c0_v, c1_v, c2_v, tr_sl)
                    if sc > best_tr_sc + 1e-12:
                        best_tr_sc = sc
                        best_tr = (c0_v, c1_v, c2_v)
                val_id_sc = _score_gate(0.0, 0.0, 0.0, va_sl)
                val_best_sc = _score_gate(best_tr[0], best_tr[1], best_tr[2], va_sl)
                gate_accepted = bool(best_tr != (0.0, 0.0, 0.0) and val_best_sc > val_id_sc + 1e-9)
                if gate_accepted:
                    p["gate_params"] = np.array(
                        [best_tr[0], best_tr[1], best_tr[2], tau_g], dtype=np.float64
                    )
                else:
                    p["gate_params"] = np.array([0.0, 0.0, 0.0, tau_g], dtype=np.float64)
            else:
                p["gate_params"] = np.array([0.0, 0.0, 0.0, tau_g], dtype=np.float64)
        else:
            p["gate_params"] = np.array([0.0, 0.0, 0.0, tau_g], dtype=np.float64)

        rng = np.random.default_rng(self.seed + 29)
        blk_len = min(8, max(1, m_rows // 4))
        boot_idx = _circular_block_indices(m_rows, blk_len, self.n_ensemble, rng)
        mean_edac_cos = 0.0
        for _ in range(ns):
            # 1) Diversified E=5 Q-ensemble with exact `phi''` EDAC + pre-update `w2` (`B-P0-10`)
            _, mean_edac_cos, cache, edac_grads = self.compute_edac_loss_and_grads(z_s, act)
            for e in range(self.n_ensemble):
                qv, _, h, dh, _, xa = cache[e]
                eg = edac_grads[e]
                b_i = boot_idx[e]
                err = np.zeros(m_rows, dtype=np.float64)
                np.add.at(err, b_i, qv[b_i] - y[b_i])
                gq = err / n_m
                w2_snap = p[f"q{e}_w2"].copy()
                dh_b = (gq[:, None] @ w2_snap.T) * dh
                g_skip = xa.T @ gq[:, None] + eg["skip"] + l2_v * p[f"q{e}_skip"]
                g_w2 = h.T @ gq[:, None] + eg["w2"] + l2_v * w2_snap
                g_w1 = xa.T @ dh_b + eg["w1"] + l2_v * p[f"q{e}_w1"]
                g_b1 = np.sum(dh_b, axis=0) + eg["b1"]
                p[f"q{e}_skip"] -= lr_v * np.clip(g_skip, -1.0, 1.0)
                p[f"q{e}_w2"] -= lr_v * np.clip(g_w2, -1.0, 1.0)
                p[f"q{e}_b2"] -= lr_v * np.array([float(np.sum(gq))], dtype=np.float64)
                p[f"q{e}_w1"] -= lr_v * np.clip(g_w1, -1.0, 1.0)
                p[f"q{e}_b1"] -= lr_v * np.clip(g_b1, -1.0, 1.0)

            # 2) PBRL pessimistic actor + explicit `A1+` action-support L2 anchor (`B-P1-11`)
            out_a, h_a, dh_a = _mlp1_forward(
                z_s, p["act_w1"], p["act_b1"], p["act_w2"], p["act_b2"]
            )
            a_pi = _sigmoid_fp64(out_a)
            da_dout = a_pi * (1.0 - a_pi)
            q_mat = np.zeros((self.n_ensemble, m_rows), dtype=np.float64)
            ga_mat = np.zeros((self.n_ensemble, m_rows, 2), dtype=np.float64)
            for e in range(self.n_ensemble):
                qv_e, ga_e, _, _, _, _ = self._eval_q_head_and_action_grad(e, z_s, a_pi)
                q_mat[e] = qv_e
                ga_mat[e] = ga_e
            q_mean = np.mean(q_mat, axis=0)
            q_std = np.std(q_mat, axis=0, ddof=1) + 1e-8
            w_std = (q_mat - q_mean[None, :]) / (float(self.n_ensemble - 1) * q_std[None, :])
            d_lcb_da = np.mean(ga_mat, axis=0) - self.beta_pbrl * np.sum(
                w_std[:, :, None] * ga_mat, axis=0
            )
            d_obj_da = d_lcb_da - 2.0 * self.lambda_support * (a_pi - anc)
            g_out = -(d_obj_da * da_dout) / n_m
            act_w2_snap = p["act_w2"].copy()
            dha = (g_out @ act_w2_snap.T) * dh_a
            p["act_w2"] -= lr_v * np.clip(h_a.T @ g_out + l2_v * act_w2_snap, -1.0, 1.0)
            p["act_b2"] -= lr_v * np.clip(np.sum(g_out, axis=0), -1.0, 1.0)
            p["act_w1"] -= lr_v * np.clip(z_s.T @ dha + l2_v * p["act_w1"], -1.0, 1.0)
            p["act_b1"] -= lr_v * np.clip(np.sum(dha, axis=0), -1.0, 1.0)

        self.is_fitted = True
        return {
            "family": self.family,
            "domain": self.domain,
            "param_count": self.param_count(),
            "mean_edac_grad_cos": mean_edac_cos,
            "gate_params": tuple(float(v) for v in p["gate_params"]),
            "gate_params_oof_accepted": gate_accepted,
        }

    def predict_action(self, state_1d: np.ndarray) -> tuple[tuple[float, float], dict[str, Any]]:
        """Validate inputs BEFORE OFF return; fallback to `GP` on OOD or high Q-ensemble std."""
        s64 = validate_strict_fp32_fp64_array(state_1d, name="f5_state_1d", ndim=1)
        if s64.shape != (self.state_dim,):
            raise ValueError(f"F5_STATE_DIM_MISMATCH: {s64.shape} != {(self.state_dim,)}")
        if not self.enabled:
            return (1.0, 0.0), {"mode": "DISABLED_0ULP_GP", "in_support": True}
        if not self.is_fitted:
            raise RuntimeError("F5_HEAD_NOT_FITTED")
        z, in_sup, max_z = self.std_scaler.transform_with_support(s64)
        if not in_sup:
            return (1.0, 0.0), {
                "mode": "OOD_SUPPORT_FALLBACK_GP",
                "in_support": False,
                "max_abs_z": max_z,
            }
        z2 = z[None, :]
        p = self._params
        out_a, _, _ = _mlp1_forward(z2, p["act_w1"], p["act_b1"], p["act_w2"], p["act_b2"])
        a_pi = _sigmoid_fp64(out_a)
        qs = np.array(
            [self._eval_q_head_and_action_grad(e, z2, a_pi)[0][0] for e in range(self.n_ensemble)],
            dtype=np.float64,
        )
        q_mean = float(np.mean(qs))
        q_std = float(np.std(qs, ddof=1))
        q_lcb = q_mean - self.beta_pbrl * q_std
        if q_std > self.ood_std_cap or q_lcb <= 0.0:
            return (1.0, 0.0), {
                "mode": "PBRL_UNCERTAINTY_FALLBACK_GP",
                "in_support": True,
                "q_mean": q_mean,
                "q_std": q_std,
                "q_lcb": q_lcb,
            }
        return (float(a_pi[0, 0]), float(a_pi[0, 1])), {
            "mode": "ACTIVE_F5_EDAC_PBRL",
            "in_support": True,
            "q_mean": q_mean,
            "q_std": q_std,
            "q_lcb": q_lcb,
        }


# ---------------------------------------------------------------------------
# 7. Expanding Purged OOF Folds, Certified Tail/Stat Metrics & `11+1` Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PurgedPreDevOOFFoldV4B:
    fold_id: int
    train_start_idx: int
    train_end_idx: int
    train_max_day: int
    cal_max_day: int
    oof_start_idx: int
    oof_end_idx: int
    oof_start_day: int
    oof_end_day: int
    embargo_sessions: int
    train_indices: tuple[int, ...] = ()
    oof_indices: tuple[int, ...] = ()
    purged_reserve_indices: tuple[int, ...] = ()


def build_expanding_purged_oof_pre_dev_folds_v4b(
    day_ints: np.ndarray,
    *,
    n_folds: int = 4,
    min_train_sessions: int = 252,
    horizon_k: int = 5,
    label_maturity_lag: int = 2,
    max_pre_dev_day: int = PRE_DEV_TRAIN_MAX_DAY,
    per_fold_ckpt_train_max_days: Sequence[int] | None = None,
    per_fold_cal_max_days: Sequence[int] | None = None,
) -> list[PurgedPreDevOOFFoldV4B]:
    """Expanding purged OOF folds enforcing `cal_max_day <= train_max_day` (`#985 P0-04` cured!)."""
    cap_d = _require_strict_int_scalar(max_pre_dev_day, "max_pre_dev_day")
    if cap_d > PRE_DEV_TRAIN_MAX_DAY:
        raise Wave4BSealViolationError(
            f"OOF_PRE_DEV_EXCEEDS_17149: {cap_d} > {PRE_DEV_TRAIN_MAX_DAY}"
        )
    days = validate_epoch_days_sealed(
        day_ints, max_allowed_day=cap_d, forbid_reserve=True, label="oof_pre_dev_days"
    )
    if days.shape[0] > 1 and not bool(np.all(np.diff(days) > 0)):
        raise Wave4BCausalViolationError("OOF_DAYS_NOT_STRICTLY_INCREASING")
    lag = _require_strict_int_scalar(label_maturity_lag, "label_maturity_lag")
    hk = _require_strict_int_scalar(horizon_k, "horizon_k")
    if lag < 2:
        raise Wave4BCausalViolationError(f"INSUFFICIENT_LABEL_MATURITY_LAG: {lag} < 2")
    if hk < 1:
        raise Wave4BCausalViolationError(f"INVALID_HORIZON_K: {hk} < 1")
    embargo = lag + hk
    if embargo < 7:
        raise Wave4BCausalViolationError(f"INSUFFICIENT_OOF_EMBARGO: {embargo} < 7")
    nf = _require_strict_int_scalar(n_folds, "n_folds")
    mts = _require_strict_int_scalar(min_train_sessions, "min_train_sessions")
    if nf < 1 or mts < 10:
        raise ValueError("INVALID_OOF_FOLD_PARAMS")
    if per_fold_ckpt_train_max_days is not None:
        if (
            isinstance(per_fold_ckpt_train_max_days, str | bytes)
            or len(per_fold_ckpt_train_max_days) != nf
        ):
            raise ValueError("PER_FOLD_CKPT_MAX_DAYS_LEN_MISMATCH")
        ckpt_days_arr = np.array(
            [_require_strict_int_scalar(v, "ckpt_day") for v in per_fold_ckpt_train_max_days],
            dtype=np.int64,
        )
        validate_epoch_days_sealed(
            ckpt_days_arr,
            max_allowed_day=cap_d,
            forbid_reserve=True,
            label="oof_per_fold_ckpt_train_max_days",
        )
    if per_fold_cal_max_days is not None:
        if isinstance(per_fold_cal_max_days, str | bytes) or len(per_fold_cal_max_days) != nf:
            raise ValueError("PER_FOLD_CAL_MAX_DAYS_LEN_MISMATCH")
        cal_days_arr = np.array(
            [_require_strict_int_scalar(v, "cal_day") for v in per_fold_cal_max_days],
            dtype=np.int64,
        )
        validate_epoch_days_sealed(
            cal_days_arr,
            max_allowed_day=cap_d,
            forbid_reserve=True,
            label="oof_per_fold_cal_max_days",
        )
    t_total = int(days.shape[0])
    usable = t_total - mts - embargo
    if usable < nf * max(int(hk) + 2, 10):
        raise ValueError(f"INSUFFICIENT_PRE_DEV_SESSIONS: usable={usable}, folds={nf}")
    # Identify any pre-Reserve indices whose `(hk + lag - 1)` rollout straddles `2006..2009` Reserve
    reserve_hazard: set[int] = set()
    for t_idx in range(t_total):
        if (
            int(days[t_idx]) < RESERVE_START_DAY
            and int(days[min(t_idx + embargo - 1, t_total - 1)]) > RESERVE_END_DAY
        ):
            reserve_hazard.add(t_idx)
    fold_len = usable // nf
    folds: list[PurgedPreDevOOFFoldV4B] = []
    for k in range(nf):
        oof_start = mts + embargo + k * fold_len
        oof_end = t_total - 1 if k == nf - 1 else min(t_total - 1, oof_start + fold_len - 1)
        raw_train_end = oof_start - embargo - 1
        tr_purged = tuple(t for t in range(0, raw_train_end + 1) if t in reserve_hazard)
        tr_valid = tuple(t for t in range(0, raw_train_end + 1) if t not in reserve_hazard)
        oof_purged = tuple(t for t in range(oof_start, oof_end + 1) if t in reserve_hazard)
        oof_valid = tuple(t for t in range(oof_start, oof_end + 1) if t not in reserve_hazard)
        if len(tr_valid) < 10 or len(oof_valid) < 1:
            raise Wave4BCausalViolationError(
                f"INSUFFICIENT_POST_RESERVE_PURGE_SESSIONS (fold={k}): "
                f"train={len(tr_valid)}, oof={len(oof_valid)}"
            )
        train_end = tr_valid[-1]
        oof_s_eff = oof_valid[0]
        oof_e_eff = oof_valid[-1]
        train_max_d = int(days[train_end])
        oof_start_d = int(days[oof_s_eff])
        oof_end_d = int(days[oof_e_eff])
        if (oof_start_d - train_max_d) < embargo:
            raise Wave4BCausalViolationError(
                f"OOF_DAY_GAP_BELOW_EMBARGO (fold={k}): {oof_start_d - train_max_d} < {embargo}"
            )
        if per_fold_ckpt_train_max_days is not None:
            ckpt_d = _require_strict_int_scalar(per_fold_ckpt_train_max_days[k], "ckpt_day")
            if ckpt_d > train_max_d or ckpt_d >= oof_start_d:
                raise Wave4BCausalViolationError(
                    f"BACKWARD_SFT_LEAK (fold={k}): ckpt={ckpt_d} > train_max={train_max_d}"
                )
        cal_d = train_max_d
        if per_fold_cal_max_days is not None:
            cal_d = _require_strict_int_scalar(per_fold_cal_max_days[k], "cal_day")
            # Strict `#985 P0-04`: calibrator MUST NOT enter the 7-day embargo!
            if cal_d > train_max_d or cal_d >= oof_start_d:
                raise Wave4BCausalViolationError(
                    f"CALIBRATOR_EMBARGO_LEAK (fold={k}): cal={cal_d} > train_max={train_max_d}"
                )
        folds.append(
            PurgedPreDevOOFFoldV4B(
                fold_id=k,
                train_start_idx=tr_valid[0],
                train_end_idx=train_end,
                train_max_day=train_max_d,
                cal_max_day=cal_d,
                oof_start_idx=oof_s_eff,
                oof_end_idx=oof_e_eff,
                oof_start_day=oof_start_d,
                oof_end_day=oof_end_d,
                embargo_sessions=embargo,
                train_indices=tr_valid,
                oof_indices=oof_valid,
                purged_reserve_indices=tuple(sorted(set(tr_purged) | set(oof_purged))),
            )
        )
    return folds


def compute_rockafellar_uryasev_es_v4b(losses: np.ndarray, alpha: float = 0.05) -> float:
    """Exact tie-safe discrete Rockafellar–Uryasev `ES_alpha` (`0.04` on `99x0 + 1x0.20`)."""
    a = _require_strict_float_scalar(alpha, "alpha", lo=1e-6, hi=1.0)
    x = validate_strict_fp32_fp64_array(losses, name="losses", ndim=1)
    n = int(x.shape[0])
    xs = np.sort(x)[::-1]
    tail_mass = a * float(n)
    k_full = math.floor(tail_mass)
    frac = tail_mass - float(k_full)
    acc = float(np.sum(xs[:k_full])) if k_full > 0 else 0.0
    if frac > 0.0 and k_full < n:
        acc += frac * float(xs[k_full])
    return float(acc / tail_mass)


def compute_factor_var05_onk_v4b(
    weights: np.ndarray,
    factor_loadings_b: np.ndarray,
    factor_cov_f: np.ndarray,
    idio_var: np.ndarray,
    *,
    z_alpha: float = 1.6448536269514722,
) -> float:
    """Exact `O(NK + K^2)` causal factor+idio `VaR05` with symmetric PSD check (`#985 P0-04`)."""
    za = _require_strict_float_scalar(z_alpha, "z_alpha", lo=1e-9)
    w = validate_strict_fp32_fp64_array(weights, name="weights", ndim=1)
    b_mat = validate_strict_fp32_fp64_array(factor_loadings_b, name="factor_loadings_b", ndim=2)
    f_cov = validate_strict_fp32_fp64_array(factor_cov_f, name="factor_cov_f", ndim=2)
    d_var = validate_strict_fp32_fp64_array(idio_var, name="idio_var", ndim=1)
    n, k = b_mat.shape
    if w.shape != (n,) or d_var.shape != (n,) or f_cov.shape != (k, k):
        raise ValueError("FACTOR_VAR_SHAPE_MISMATCH")
    if bool(np.any(d_var < 0.0)):
        raise ValueError("NEGATIVE_IDIO_VARIANCE")
    if not bool(np.allclose(f_cov, f_cov.T, rtol=1e-9, atol=1e-12)):
        raise ValueError("ASYMMETRIC_FACTOR_COVARIANCE")
    f_sym = 0.5 * (f_cov + f_cov.T)
    eigs, vecs = np.linalg.eigh(f_sym)
    max_abs_eig = float(np.max(np.abs(eigs))) if eigs.size > 0 else 0.0
    min_eig = float(np.min(eigs))
    if min_eig < -1e-10 * max_abs_eig:
        raise ValueError(f"NON_PSD_FACTOR_COVARIANCE: min_eig={min_eig:.3e}")
    f_exp = b_mat.T @ w
    proj = vecs.T @ f_exp
    fac_var = float(np.sum(np.maximum(eigs, 0.0) * (proj * proj)))
    tot_var = max(fac_var + float(np.sum(d_var * (w * w))), 0.0)
    return float(za * math.sqrt(tot_var))


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _norm_ppf_acklam(p: float) -> float:
    pv = min(max(float(p), 1e-15), 1.0 - 1e-15)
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
    if pv < 0.02425:
        q = math.sqrt(-2.0 * math.log(pv))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if pv <= 1.0 - 0.02425:
        q = pv - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = math.sqrt(-2.0 * math.log(1.0 - pv))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def compute_deflated_sharpe_ratio_v4b(
    returns: np.ndarray,
    *,
    domain: DomainCode,
    n_trials_within: int,
    n_trials_global: int,
    sr_trial_variance: float | None = None,
    crypto_bar_hours: int = 24,
    require_explicit_trial_variance: bool = True,
) -> dict[str, float]:
    """Dual-register `STAT-01` DSR (`n_trials_within >= 2`, `global >= max(5, within)`)."""
    if not isinstance(require_explicit_trial_variance, bool):
        raise TypeError("REQUIRE_EXPLICIT_TRIAL_VARIANCE_MUST_BE_BOOL")
    r = validate_strict_fp32_fp64_array(returns, name="returns", ndim=1)
    t = int(r.shape[0])
    if t < 5:
        raise ValueError(f"INSUFFICIENT_RETURNS_FOR_DSR: {t} < 5")
    nw = _require_strict_int_scalar(n_trials_within, "n_trials_within")
    ng = _require_strict_int_scalar(n_trials_global, "n_trials_global")
    if nw < 2:
        raise ValueError(f"STAT01_ZERO_DEFLATION_FORBIDDEN: n_trials_within={nw} < 2")
    if ng < max(5, nw):
        raise ValueError(f"STAT01_GLOBAL_TRIAL_FLOOR_BREACH: n_trials_global={ng} < max(5, {nw})")
    if sr_trial_variance is not None:
        var_sr = _require_strict_float_scalar(sr_trial_variance, "sr_trial_variance", lo=1e-15)
    else:
        if require_explicit_trial_variance:
            raise ValueError("STAT01_EXPLICIT_TRIAL_VARIANCE_REQUIRED")
        var_sr = 1.0 / float(t)
    ppy = domain_annualization_factor(domain, crypto_bar_hours=crypto_bar_hours)
    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-15:
        return {
            "sr_step": 0.0,
            "sr_ann": 0.0,
            "dsr_within": 0.0,
            "dsr_global": 0.0,
            "periods_per_year": ppy,
        }
    sr_step = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z**3))
    kurt = float(np.mean(z**4))
    denom = math.sqrt(max(1.0 - skew * sr_step + 0.25 * (kurt - 1.0) * sr_step * sr_step, 1e-12))
    euler_g = 0.5772156649015329

    def _dsr_for_n(n_tr: int) -> float:
        e_max = (1.0 - euler_g) * _norm_ppf_acklam(
            1.0 - 1.0 / float(n_tr)
        ) + euler_g * _norm_ppf_acklam(1.0 - 1.0 / (float(n_tr) * math.e))
        sr_star = math.sqrt(var_sr) * max(e_max, 0.0)
        z_stat = (sr_step - sr_star) * math.sqrt(float(t - 1)) / denom
        return float(_norm_cdf(z_stat))

    return {
        "sr_step": float(sr_step),
        "sr_ann": float(sr_step * math.sqrt(ppy)),
        "dsr_within": _dsr_for_n(nw),
        "dsr_global": _dsr_for_n(ng),
        "periods_per_year": float(ppy),
    }


def compute_cpcv_pbo_v4b(
    trial_returns_matrix: np.ndarray,
    *,
    n_blocks: int = 8,
    k_test_blocks: int = 2,
    purge_sessions: int = 7,
    min_purge_sessions: int = 7,
) -> dict[str, Any]:
    """`STAT-02` Purged `8`-block CPCV + `70`-split CSCV PBO (`#985`/`#992` hardened!)."""
    mat = validate_strict_fp32_fp64_array(trial_returns_matrix, name="trial_returns_matrix", ndim=2)
    if bool(np.any(mat <= -1.0)):
        raise ValueError("CPCV_IMPOSSIBLE_RETURN_LE_MINUS_100PCT")
    t_len, n_trials = mat.shape
    nb = _require_strict_int_scalar(n_blocks, "n_blocks")
    kt = _require_strict_int_scalar(k_test_blocks, "k_test_blocks")
    ps = _require_strict_int_scalar(purge_sessions, "purge_sessions")
    mps = _require_strict_int_scalar(min_purge_sessions, "min_purge_sessions")
    if nb % 2 != 0 or nb < 4:
        raise ValueError(f"N_BLOCKS_INVALID: {nb}")
    if kt < 1 or kt >= nb:
        raise ValueError(f"K_TEST_BLOCKS_INVALID: {kt} not in [1, {nb - 1}]")
    if mps < 7:
        raise ValueError(f"STAT02_MIN_PURGE_FLOOR_BELOW_7: {mps} < 7")
    if ps < 0:
        raise ValueError(f"NEGATIVE_PURGE_SESSIONS: {ps}")
    if ps < mps:
        raise ValueError(f"STAT02_INSUFFICIENT_PURGE_SESSIONS: {ps} < {mps}")
    if n_trials < 2:
        raise ValueError(f"CPCV_REQUIRES_GE_2_TRIALS: {n_trials}")
    blk_len = t_len // nb
    if blk_len < 2 * ps + 4:
        raise ValueError(f"BLOCK_LEN_TOO_SHORT: blk_len={blk_len} < 2*purge+4={2 * ps + 4}")

    cpcv_combos = list(itertools.combinations(range(nb), kt))
    cpcv_oos: list[float] = []
    for test_blks in cpcv_combos:
        ts = set(test_blks)
        tr_i: list[int] = []
        te_i: list[int] = []
        for b in range(nb):
            s0, s1 = b * blk_len, (t_len if b == nb - 1 else (b + 1) * blk_len)
            if b in ts:
                te_i.extend(range(s0, s1))
            else:
                lo = s0 + (ps if (b - 1) in ts else 0)
                hi = s1 - (ps if (b + 1) in ts else 0)
                if hi > lo:
                    tr_i.extend(range(lo, hi))
        if len(tr_i) < 4 or len(te_i) < 4:
            raise ValueError("INSUFFICIENT_POST_PURGE_CPCV_ROWS")
        tr_m, te_m = mat[tr_i], mat[te_i]
        tr_sd = np.std(tr_m, axis=0, ddof=1)
        tr_sr = np.divide(
            np.mean(tr_m, axis=0),
            tr_sd,
            out=np.zeros(n_trials, dtype=np.float64),
            where=tr_sd > 1e-12,
        )
        max_tr = float(np.max(tr_sr))
        best_cols = np.flatnonzero(np.abs(tr_sr - max_tr) <= 1e-12)
        te_srs: list[float] = []
        for bj in best_cols:
            te_c = te_m[:, int(bj)]
            te_sd = float(np.std(te_c, ddof=1))
            te_srs.append(float(np.mean(te_c) / te_sd) if te_sd > 1e-12 else 0.0)
        cpcv_oos.append(float(np.mean(te_srs)))

    half = nb // 2
    cscv_combos = list(itertools.combinations(range(nb), half))
    under_med = 0.0
    for is_blks in cscv_combos:
        iset = set(is_blks)
        is_i: list[int] = []
        oos_i: list[int] = []
        for b in range(nb):
            s0, s1 = b * blk_len, (t_len if b == nb - 1 else (b + 1) * blk_len)
            if b in iset:
                lo = s0 + (ps if (b - 1) >= 0 and (b - 1) not in iset else 0)
                hi = s1 - (ps if (b + 1) < nb and (b + 1) not in iset else 0)
                if hi > lo:
                    is_i.extend(range(lo, hi))
            else:
                oos_i.extend(range(s0, s1))
        if len(is_i) < 4 or len(oos_i) < 4:
            raise ValueError("INSUFFICIENT_POST_PURGE_CSCV_ROWS")
        is_m, oos_m = mat[is_i], mat[oos_i]
        is_sd = np.std(is_m, axis=0, ddof=1)
        is_sr = np.divide(
            np.mean(is_m, axis=0),
            is_sd,
            out=np.zeros(n_trials, dtype=np.float64),
            where=is_sd > 1e-12,
        )
        oos_sd = np.std(oos_m, axis=0, ddof=1)
        oos_sr = np.divide(
            np.mean(oos_m, axis=0),
            oos_sd,
            out=np.zeros(n_trials, dtype=np.float64),
            where=oos_sd > 1e-12,
        )
        max_is = float(np.max(is_sr))
        best_cols = np.flatnonzero(np.abs(is_sr - max_is) <= 1e-12)
        tie_hits = 0.0
        for bj in best_cols:
            o_val = float(oos_sr[int(bj)])
            less = float(np.sum(oos_sr < o_val))
            eq = float(np.sum(oos_sr == o_val))
            rk = min(
                max((less + 0.5 * eq) / float(n_trials), 1.0 / float(n_trials + 1)),
                float(n_trials) / float(n_trials + 1),
            )
            if math.log(rk / (1.0 - rk)) <= 0.0:
                tie_hits += 1.0
        under_med += tie_hits / float(len(best_cols))
    cert_max_pbo = 0.10
    pbo = float(under_med) / float(len(cscv_combos))
    return {
        "n_cpcv_combos": len(cpcv_combos),
        "n_cscv_splits": len(cscv_combos),
        "cpcv_mean_oos_sr_step": float(np.mean(cpcv_oos)),
        "pbo": pbo,
        "pbo_pass": bool(pbo <= cert_max_pbo),
    }


def evaluate_entry_01_discretionary_v4b(
    gross_exposure_seq: np.ndarray,
    discretionary_fill_mask: np.ndarray,
    forced_event_fill_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Discretionary-only `ENTRY-01` anti-cash-hiding gate (excludes forced fills!)."""
    g = validate_strict_fp32_fp64_array(gross_exposure_seq, name="gross_exposure_seq", ndim=1)
    if bool(np.any(g < 0.0)):
        raise ValueError("NEGATIVE_GROSS_EXPOSURE_FORBIDDEN")
    disc = validate_strict_bool_array(
        discretionary_fill_mask, name="discretionary_fill_mask", ndim=1
    )
    if g.shape != disc.shape:
        raise ValueError("ENTRY01_SHAPE_MISMATCH")
    if forced_event_fill_mask is not None:
        forced = validate_strict_bool_array(
            forced_event_fill_mask, name="forced_event_fill_mask", ndim=1
        )
        if forced.shape != g.shape:
            raise ValueError("ENTRY01_FORCED_SHAPE_MISMATCH")
        disc_only = disc & (~forced)
    else:
        disc_only = disc
    cert_min_entry_gross = 0.25
    cert_max_tau = 4
    cert_min_mean_gross = 0.50
    cert_min_disc = 76.0 / 756.0
    cert_min_exp = 152.0 / 756.0
    tau_hits = np.flatnonzero(g >= cert_min_entry_gross)
    tau_idx = int(tau_hits[0]) if tau_hits.size > 0 else None
    mean_g = float(np.mean(g))
    disc_frac = float(np.mean(disc_only))
    exp_frac = float(np.mean(g >= 0.05))
    passed = bool(
        tau_idx is not None
        and tau_idx <= cert_max_tau
        and mean_g >= cert_min_mean_gross
        and disc_frac >= cert_min_disc
        and exp_frac >= cert_min_exp
    )
    return {
        "entry_01_pass": passed,
        "tau_entry_idx": tau_idx,
        "mean_gross": mean_g,
        "discretionary_fill_frac": disc_frac,
        "exposed_frac": exp_frac,
    }


def _paired_hac_lcb_v4b(diff_series: np.ndarray, *, z_gate: float = GATE_Z_FIXED) -> float:
    d = validate_strict_fp32_fp64_array(diff_series, name="diff_series", ndim=1)
    t = int(d.shape[0])
    if t < 4:
        return -math.inf
    mu = float(np.mean(d))
    xc = d - mu
    lag = min(max(1, round(4.0 * ((t / 100.0) ** (2.0 / 9.0)))), t - 1)
    lrv = float(np.dot(xc, xc)) / float(t)
    for k in range(1, lag + 1):
        w_k = 1.0 - float(k) / float(lag + 1)
        lrv += 2.0 * w_k * float(np.dot(xc[k:], xc[:-k])) / float(t)
    se = math.sqrt(max(lrv, 0.0) / float(t))
    return float(mu - float(z_gate) * se)


CANONICAL_GATE_HARD_CHECK_KEYS: tuple[str, ...] = (
    "preflight_all_metrics_valid_bounded",
    "preflight_comparator_provenance_match",
    "preflight_step_returns_non_bankrupt",
    "preflight_step_returns_summary_consistent",
    "preflight_stat01_trial_variance_valid",
    "preflight_100pct_calendar_non_censored",
    "preflight_ckpt_4dict_restored",
    "preflight_step_sha256_verified",
    "preflight_a1_plus_valid_0femto",
    "gate_2_delta_sr_3x_ge_0",
    "gate_4_max_dd_deterioration_le_001",
    "gate_5_es05_le_gp",
    "gate_6_gp01_v2_pass",
    "gate_8_7ch_xor_zero_and_family_match",
    "gate_9_zero_state_action_mismatches",
    "gate_10_all_7_comparators_0femto",
    "gate_11_zero_hidden_syncs",
    "stat_02_pbo_le_010",
    "stress_01_27cell_pass",
    "crash_01_no_extra_bankruptcy",
    "entry_01_discretionary_pass",
    "acct_0femto_rl_1x",
    "acct_0femto_rl_2x",
    "acct_0femto_rl_3x",
    "acct_0femto_gp_2x",
    "acct_0femto_gp_3x",
    "acct_0femto_det_wait_2x",
    "acct_0femto_gp01_v2",
)
CANONICAL_GATE_SUPERIORITY_CHECK_KEYS: tuple[str, ...] = (
    "gate_1_delta_sr_2x_ge_015",
    "gate_1b_beats_det_wait_2x",
    "gate_1c_beats_a1_plus_incumbent",
    "gate_3_paired_log_wealth_lcb_gt_0",
    "gate_7_h_frozen_lcb_gt_0",
    "stat_01_dsr_net_ge_095",
    "stat_01_dsr_active_ge_095",
    "crash_01_sample_sufficient",
)


def evaluate_wave4b_head_to_head_gate(
    *,
    family: FamilyCode,
    domain: DomainCode,
    rl_1x: Mapping[str, Any],
    rl_2x: Mapping[str, Any],
    rl_3x: Mapping[str, Any],
    gp_2x: Mapping[str, Any],
    gp_3x: Mapping[str, Any],
    det_wait_2x: Mapping[str, Any],
    gp01_v2: Mapping[str, Any],
    forecast_xor: Mapping[str, Any],
    checkpoint_manifest: Mapping[str, Any],
    stat_01_dsr_net: Any,
    stat_01_dsr_active: Any,
    stat_02_pbo: Any,
    stress_01: Mapping[str, Any],
    crash_01: Mapping[str, Any],
    entry_01: Mapping[str, Any],
    n_eval_bars: int,
    n_calendar_bars: int,
    state_action_mismatches: int,
    hidden_sync_violations: int,
    step_sha256_verified: bool = False,  # FAIL-CLOSED default (`#985 P0-03` + `M4B-23`)!
    a1_plus_2x: Mapping[str, Any] | None = None,
    require_a1_plus_comparison: bool = True,
    stat_01_sr_trial_variance: Any = None,
    stat_01_n_trials_within: Any = None,
    stat_01_n_trials_global: Any = None,
    crypto_bar_hours: int = 24,
    stat_02_trial_returns_matrix: Any = None,
    expected_recipe_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed `11+1` Tri-State Gate comparing Wave 4B vs `GP_f` & `A1+` (`P0-G01..03`)."""
    fam = validate_standalone_family(family)
    dom = validate_domain(domain)
    if not isinstance(require_a1_plus_comparison, bool):
        raise TypeError("REQUIRE_A1_PLUS_MUST_BE_BOOL")

    # Immutable local certification thresholds (`P0-G03`: immune to module-global monkeypatching!)
    cert_z_fixed = 1.96
    cert_min_delta_sr_2x = 0.15
    cert_min_delta_sr_3x = 0.0
    cert_max_dd_det = 0.01
    cert_max_es05_ratio = 1.0
    cert_min_dsr = 0.95
    cert_max_pbo = 0.10
    cert_entry_max_tau = 4
    cert_entry_min_gross = 0.50
    cert_entry_min_disc = 76.0 / 756.0
    cert_entry_min_exp = 152.0 / 756.0
    cert_stress_fees = (1, 2, 3)
    cert_stress_impacts = (1, 2, 4)
    cert_stress_spreads = (1, 2, 3)

    ppy = domain_annualization_factor(dom, crypto_bar_hours=crypto_bar_hours)

    def _bounded_float(
        val: Any, *, lo: float | None = None, hi: float | None = None
    ) -> float | None:
        if isinstance(val, bool):
            return None
        if isinstance(val, np.floating) and not _is_strict_fp32_fp64_dtype(np.dtype(val)):
            return None
        if not isinstance(val, int | float | np.floating | np.integer):
            return None
        fv = float(val)
        if not math.isfinite(fv):
            return None
        if lo is not None and fv < lo:
            return None
        if hi is not None and fv > hi:
            return None
        return fv

    def _strict_nonbool_int(val: Any) -> int | None:
        if isinstance(val, bool) or not isinstance(val, int | np.integer):
            return None
        return int(val)

    def _is_empty_or_absent_drift_list(obj: Mapping[str, Any], key: str) -> bool:
        if key not in obj:
            return True
        val = obj[key]
        return not isinstance(val, str | bytes) and isinstance(val, Sequence) and len(val) == 0

    # Hardcoded 7-tuple accounting receipts (`M19` + `#985 P0-03`) & provenance binding (`P0-G01`)
    receipt_map = {
        "rl_1x": rl_1x,
        "rl_2x": rl_2x,
        "rl_3x": rl_3x,
        "gp_2x": gp_2x,
        "gp_3x": gp_3x,
        "det_wait_2x": det_wait_2x,
        "gp01_v2": gp01_v2,
    }
    acct_checks = {
        f"acct_0femto_{k}": bool(
            isinstance(receipt_map[k], Mapping)
            and receipt_map[k].get("all_0_femto_verified", False) is True
        )
        for k in ("rl_1x", "rl_2x", "rl_3x", "gp_2x", "gp_3x", "det_wait_2x", "gp01_v2")
    }
    all_7_acct = all(acct_checks.values())

    comp_prov_ok = _is_valid_sha256_hex(expected_recipe_sha256)
    if comp_prov_ok:
        for cobj in receipt_map.values():
            if (
                not isinstance(cobj, Mapping)
                or cobj.get("family") != fam
                or cobj.get("domain") != dom
                or cobj.get("recipe_sha256") != expected_recipe_sha256
            ):
                comp_prov_ok = False
                break

    sr_rl_2x = _bounded_float(rl_2x.get("ann_sharpe")) if isinstance(rl_2x, Mapping) else None
    sr_gp_2x = _bounded_float(gp_2x.get("ann_sharpe")) if isinstance(gp_2x, Mapping) else None
    sr_wait_2x = (
        _bounded_float(det_wait_2x.get("ann_sharpe")) if isinstance(det_wait_2x, Mapping) else None
    )
    sr_rl_3x = _bounded_float(rl_3x.get("ann_sharpe")) if isinstance(rl_3x, Mapping) else None
    sr_gp_3x = _bounded_float(gp_3x.get("ann_sharpe")) if isinstance(gp_3x, Mapping) else None
    dd_rl_2x = (
        _bounded_float(rl_2x.get("max_dd"), lo=0.0, hi=1.0) if isinstance(rl_2x, Mapping) else None
    )
    dd_gp_2x = (
        _bounded_float(gp_2x.get("max_dd"), lo=0.0, hi=1.0) if isinstance(gp_2x, Mapping) else None
    )
    es_rl_2x = (
        _bounded_float(rl_2x.get("es05_loss"), lo=0.0) if isinstance(rl_2x, Mapping) else None
    )
    es_gp_2x = (
        _bounded_float(gp_2x.get("es05_loss"), lo=0.0) if isinstance(gp_2x, Mapping) else None
    )
    dsr_net = _bounded_float(stat_01_dsr_net, lo=0.0, hi=1.0)
    dsr_act = _bounded_float(stat_01_dsr_active, lo=0.0, hi=1.0)
    pbo_v = _bounded_float(stat_02_pbo, lo=0.0, hi=1.0)

    all_metrics_valid = all(
        v is not None
        for v in (
            sr_rl_2x,
            sr_gp_2x,
            sr_wait_2x,
            sr_rl_3x,
            sr_gp_3x,
            dd_rl_2x,
            dd_gp_2x,
            es_rl_2x,
            es_gp_2x,
            dsr_net,
            dsr_act,
            pbo_v,
        )
    )

    # Mandatory STAT-01 trial variance & dual-register counts (`P0-G01` + `B-P1-06`)
    var_sr_v = _bounded_float(stat_01_sr_trial_variance, lo=1e-15)
    nw_i = _strict_nonbool_int(stat_01_n_trials_within)
    ng_i = _strict_nonbool_int(stat_01_n_trials_global)
    stat01_var_ok = bool(
        var_sr_v is not None
        and nw_i is not None
        and ng_i is not None
        and nw_i >= 2
        and ng_i >= max(5, nw_i)
    )

    cal_bars_valid = (
        isinstance(n_eval_bars, int)
        and not isinstance(n_eval_bars, bool)
        and isinstance(n_calendar_bars, int)
        and not isinstance(n_calendar_bars, bool)
        and n_calendar_bars > 0
        and n_eval_bars == n_calendar_bars
    )

    def _validate_comp_step_returns(
        comp: Mapping[str, Any], name: str, *, required: bool
    ) -> tuple[bool, np.ndarray | None]:
        if not isinstance(comp, Mapping) or "step_returns" not in comp:
            return (not required), None
        try:
            arr = validate_strict_fp32_fp64_array(
                comp["step_returns"], name=f"{name}_step_returns", ndim=1
            )
        except Wave4BSealViolationError:
            raise
        except (ValueError, TypeError):
            return False, None
        if not bool(np.all(arr > -1.0)):
            return False, None
        if cal_bars_valid and int(arr.shape[0]) != n_calendar_bars:
            return False, None
        return True, arr

    def _recompute_sr_dd_es05(r_arr: np.ndarray) -> tuple[float, float, float]:
        sd_v = float(np.std(r_arr, ddof=1)) if r_arr.shape[0] >= 2 else 0.0
        sr_v = float(np.mean(r_arr) / sd_v * math.sqrt(ppy)) if sd_v > 1e-15 else 0.0
        nav = np.concatenate([np.array([1.0], dtype=np.float64), np.cumprod(1.0 + r_arr)])
        peaks = np.maximum.accumulate(nav)
        max_dd_v = float(np.max(1.0 - nav / np.maximum(peaks, 1e-15)))
        es05_v = compute_rockafellar_uryasev_es_v4b(-r_arr, alpha=0.05)
        return sr_v, max_dd_v, es05_v

    ok_rl2, r_rl = _validate_comp_step_returns(rl_2x, "rl_2x", required=True)
    ok_gp2, r_gp = _validate_comp_step_returns(gp_2x, "gp_2x", required=True)
    ok_rl3, r_rl3 = _validate_comp_step_returns(rl_3x, "rl_3x", required=True)
    ok_gp3, r_gp3 = _validate_comp_step_returns(gp_3x, "gp_3x", required=True)
    ok_wt2, r_wt2 = _validate_comp_step_returns(det_wait_2x, "det_wait_2x", required=True)
    all_comp_returns_ok = ok_rl2 and ok_gp2 and ok_rl3 and ok_gp3 and ok_wt2
    summary_consistent_ok = all_comp_returns_ok
    comp_returns_checked: list[tuple[Mapping[str, Any], np.ndarray]] = []
    for cobj_r, arr_r in (
        (rl_2x, r_rl),
        (gp_2x, r_gp),
        (rl_3x, r_rl3),
        (gp_3x, r_gp3),
        (det_wait_2x, r_wt2),
    ):
        if arr_r is not None:
            comp_returns_checked.append((cobj_r, arr_r))
    for cname, cobj in (("rl_1x", rl_1x), ("gp01_v2", gp01_v2)):
        ok_c, arr_c = _validate_comp_step_returns(cobj, cname, required=False)
        if not ok_c:
            all_comp_returns_ok = False
        elif arr_c is not None:
            comp_returns_checked.append((cobj, arr_c))

    # Recompute exact Sharpe, MaxDD, and ES05 on ALL supplied trajectories (`5.1`!)
    sr_rl_2x_eff: float | None = None
    dd_rl_2x_eff: float | None = None
    es_rl_2x_eff: float | None = None
    sr_gp_2x_eff: float | None = None
    dd_gp_2x_eff: float | None = None
    es_gp_2x_eff: float | None = None
    sr_rl_3x_eff: float | None = None
    sr_gp_3x_eff: float | None = None
    sr_wait_2x_eff: float | None = None
    for cobj, arr_c in comp_returns_checked:
        sr_rec, dd_rec, es_rec = _recompute_sr_dd_es05(arr_c)
        if cobj is rl_2x:
            sr_rl_2x_eff, dd_rl_2x_eff, es_rl_2x_eff = sr_rec, dd_rec, es_rec
        elif cobj is gp_2x:
            sr_gp_2x_eff, dd_gp_2x_eff, es_gp_2x_eff = sr_rec, dd_rec, es_rec
        elif cobj is rl_3x:
            sr_rl_3x_eff = sr_rec
        elif cobj is gp_3x:
            sr_gp_3x_eff = sr_rec
        elif cobj is det_wait_2x:
            sr_wait_2x_eff = sr_rec
        if "ann_sharpe" in cobj:
            m_sr = _bounded_float(cobj.get("ann_sharpe"))
            if m_sr is None or abs(m_sr - sr_rec) > 1e-4:
                summary_consistent_ok = False
        if "max_dd" in cobj:
            m_dd = _bounded_float(cobj.get("max_dd"), lo=0.0, hi=1.0)
            if m_dd is None or abs(m_dd - dd_rec) > 1e-6:
                summary_consistent_ok = False
        if "es05_loss" in cobj:
            m_es = _bounded_float(cobj.get("es05_loss"), lo=0.0)
            if m_es is None or abs(m_es - es_rec) > 1e-6:
                summary_consistent_ok = False

    # Recompute exact `STAT-01` DSR from `r_rl` and `r_rl - r_gp` & bind against submitted values!
    dsr_net_eff: float | None = None
    dsr_act_eff: float | None = None
    step_returns_valid = False
    step_returns_len = -1
    paired_lcb_val = -math.inf
    paired_lcb_gt_0 = False
    if all_comp_returns_ok and r_rl is not None and r_gp is not None and r_rl.shape == r_gp.shape:
        step_returns_valid = True
        step_returns_len = int(r_rl.shape[0])
        diff_log = np.log1p(r_rl) - np.log1p(r_gp)
        paired_lcb_val = _paired_hac_lcb_v4b(diff_log, z_gate=cert_z_fixed)
        paired_lcb_gt_0 = bool(math.isfinite(paired_lcb_val) and paired_lcb_val > 0.0)
        if stat01_var_ok and var_sr_v is not None and nw_i is not None and ng_i is not None:
            if step_returns_len >= 5:
                dsr_net_rec = compute_deflated_sharpe_ratio_v4b(
                    r_rl,
                    domain=dom,
                    n_trials_within=nw_i,
                    n_trials_global=ng_i,
                    sr_trial_variance=var_sr_v,
                    crypto_bar_hours=crypto_bar_hours,
                )["dsr_global"]
                dsr_act_rec = compute_deflated_sharpe_ratio_v4b(
                    r_rl - r_gp,
                    domain=dom,
                    n_trials_within=nw_i,
                    n_trials_global=ng_i,
                    sr_trial_variance=var_sr_v,
                    crypto_bar_hours=crypto_bar_hours,
                )["dsr_global"]
                dsr_net_eff = dsr_net_rec
                dsr_act_eff = dsr_act_rec
                if (
                    dsr_net is None
                    or dsr_act is None
                    or abs(dsr_net - dsr_net_rec) > 1e-4
                    or abs(dsr_act - dsr_act_rec) > 1e-4
                ):
                    summary_consistent_ok = False
            else:
                summary_consistent_ok = False

    # Mandatory STAT-02 CPCV PBO verification against calendar-matched trial matrix (`5.2`)!
    pbo_eff: float | None = None
    if stat_02_trial_returns_matrix is None:
        summary_consistent_ok = False
    else:
        try:
            mat_pbo = validate_strict_fp32_fp64_array(
                stat_02_trial_returns_matrix, name="stat_02_trial_returns_matrix", ndim=2
            )
            if bool(np.any(mat_pbo <= -1.0)):
                raise ValueError("CPCV_IMPOSSIBLE_RETURN_LE_MINUS_100PCT")
            if not cal_bars_valid or int(mat_pbo.shape[0]) != n_calendar_bars:
                raise ValueError("STAT02_MATRIX_CALENDAR_LEN_MISMATCH")
            if r_rl is None:
                raise ValueError("STAT02_MATRIX_MISSING_RL_2X_SERIES")
            r_rl_u64 = np.ascontiguousarray(
                np.where(r_rl == 0.0, 0.0, r_rl), dtype=np.float64
            ).view(np.uint64)
            if not any(
                bool(
                    np.array_equal(
                        np.ascontiguousarray(
                            np.where(mat_pbo[:, j] == 0.0, 0.0, mat_pbo[:, j]),
                            dtype=np.float64,
                        ).view(np.uint64),
                        r_rl_u64,
                    )
                )
                for j in range(int(mat_pbo.shape[1]))
            ):
                raise ValueError("STAT02_MATRIX_MISSING_RL_2X_SERIES")
            pbo_rec = float(compute_cpcv_pbo_v4b(mat_pbo)["pbo"])
        except Wave4BSealViolationError:
            raise
        except (ValueError, TypeError):
            summary_consistent_ok = False
            pbo_eff = None
        else:
            pbo_eff = pbo_rec
            if pbo_v is None or abs(pbo_v - pbo_rec) > 1e-6:
                summary_consistent_ok = False

    cal_100pct_ok = bool(cal_bars_valid and step_returns_len == n_calendar_bars)

    # Full 27-cell `stress_01["cells"]` verification (`cert_stress_fees x impacts x spreads`)!
    stress_cells = stress_01.get("cells") if isinstance(stress_01, Mapping) else None
    stress_27_ok = bool(
        isinstance(stress_01, Mapping)
        and stress_01.get("stress_01_pass", False) is True
        and isinstance(stress_cells, Mapping)
    )
    if stress_27_ok and isinstance(stress_cells, Mapping):
        for f_m, i_m, s_m in itertools.product(
            cert_stress_fees, cert_stress_impacts, cert_stress_spreads
        ):
            cell = stress_cells.get((f_m, i_m, s_m))
            if (
                not isinstance(cell, Mapping)
                or cell.get("zero_physics_violations", False) is not True
                or _bounded_float(cell.get("ann_sharpe")) is None
            ):
                stress_27_ok = False
                break

    # `forecast_xor`: domain/family + 7-ch `== 0` + `before_sha256 == after_sha256` (`P0-G01`)!
    ch_or = forecast_xor.get("channel_or_u64") if isinstance(forecast_xor, Mapping) else None
    xor_7ch_ok = isinstance(ch_or, Mapping) and all(
        (ch in ch_or)
        and not isinstance(ch_or[ch], bool)
        and isinstance(ch_or[ch], int | np.integer)
        and int(ch_or[ch]) == 0
        for ch in FORECAST_7_CHANNELS
    )
    xor_b_sha = forecast_xor.get("before_sha256") if isinstance(forecast_xor, Mapping) else None
    xor_a_sha = forecast_xor.get("after_sha256") if isinstance(forecast_xor, Mapping) else None
    xor_sha_bound = (
        _is_valid_sha256_hex(xor_b_sha)
        and _is_valid_sha256_hex(xor_a_sha)
        and xor_b_sha == xor_a_sha
    )
    gate8_xor_ok = bool(
        isinstance(forecast_xor, Mapping)
        and forecast_xor.get("all_zero", False) is True
        and forecast_xor.get("provenance_match", False) is True
        and forecast_xor.get("sha256_match", False) is True
        and xor_sha_bound
        and forecast_xor.get("all_present_heads_restored", False) is True
        and forecast_xor.get("family") == fam
        and forecast_xor.get("domain") == dom
        and xor_7ch_ok
        and _is_empty_or_absent_drift_list(forecast_xor, "missing_or_drifted_dicts")
        and (
            "restored_keys" not in forecast_xor
            or (
                not isinstance(forecast_xor["restored_keys"], str | bytes)
                and isinstance(forecast_xor["restored_keys"], Sequence)
                and len(forecast_xor["restored_keys"]) == len(SFT_4_RESTORE_DICTS)
                and set(forecast_xor["restored_keys"]) == set(SFT_4_RESTORE_DICTS)
            )
        )
    )

    # `checkpoint_manifest`: domain/family + lowercase 64-hex `sha256` + all 4 `restored_keys`!
    def _has_exact_4_restored_keys(obj: Mapping[str, Any]) -> bool:
        rk = obj.get("restored_keys")
        if isinstance(rk, str | bytes) or not isinstance(rk, Sequence):
            return False
        rk_list = list(rk)
        if len(rk_list) != len(SFT_4_RESTORE_DICTS) or set(rk_list) != set(SFT_4_RESTORE_DICTS):
            return False
        r_shas = obj.get("restored_sha256_by_key")
        if r_shas is not None:
            if not isinstance(r_shas, Mapping) or set(r_shas.keys()) != set(SFT_4_RESTORE_DICTS):
                return False
            if not all(_is_valid_sha256_hex(v) for v in r_shas.values()):
                return False
        return True

    ckpt_ok = bool(
        isinstance(checkpoint_manifest, Mapping)
        and checkpoint_manifest.get("all_present_heads_restored", False) is True
        and checkpoint_manifest.get("family") == fam
        and checkpoint_manifest.get("domain") == dom
        and _is_valid_sha256_hex(checkpoint_manifest.get("sha256"))
        and _has_exact_4_restored_keys(checkpoint_manifest)
        and _is_empty_or_absent_drift_list(checkpoint_manifest, "missing_or_drifted_dicts")
    )

    # `crash_01`: strict non-bool int `extra_bankruptcies_vs_gp == 0`
    eb_raw = crash_01.get("extra_bankruptcies_vs_gp", 1) if isinstance(crash_01, Mapping) else 1
    crash_ok = bool(
        isinstance(crash_01, Mapping)
        and not isinstance(eb_raw, bool)
        and isinstance(eb_raw, int | np.integer)
        and int(eb_raw) == 0
        and crash_01.get("survival_ok", False) is True
    )

    # `entry_01`: require ALL 4 supporting metrics present & passing (`P0-G01`)!
    entry_01_ok = isinstance(entry_01, Mapping) and bool(
        entry_01.get("entry_01_pass", False) is True
    )
    if entry_01_ok:
        tau_raw = entry_01.get("tau_entry_idx")
        if (
            isinstance(tau_raw, bool)
            or not isinstance(tau_raw, int | np.integer)
            or int(tau_raw) < 0
            or int(tau_raw) > cert_entry_max_tau
        ):
            entry_01_ok = False
        if _bounded_float(entry_01.get("mean_gross"), lo=cert_entry_min_gross) is None:
            entry_01_ok = False
        if (
            _bounded_float(entry_01.get("discretionary_fill_frac"), lo=cert_entry_min_disc, hi=1.0)
            is None
        ):
            entry_01_ok = False
        if _bounded_float(entry_01.get("exposed_frac"), lo=cert_entry_min_exp, hi=1.0) is None:
            entry_01_ok = False

    # `a1_plus_2x` incumbent validation (`B-P0-04`): family/domain/admitted/0-femto/returns!
    sr_a1: float | None = None
    a1_valid = False
    if a1_plus_2x is not None:
        if isinstance(a1_plus_2x, Mapping):
            sr_a1 = _bounded_float(a1_plus_2x.get("ann_sharpe"))
            ok_a1_r, arr_a1 = _validate_comp_step_returns(a1_plus_2x, "a1_plus_2x", required=True)
            a1_ret_consistent = ok_a1_r
            if ok_a1_r and arr_a1 is not None:
                sr_a1_rec, dd_a1_rec, es_a1_rec = _recompute_sr_dd_es05(arr_a1)
                if sr_a1 is None or abs(sr_a1 - sr_a1_rec) > 1e-4:
                    a1_ret_consistent = False
                if "max_dd" in a1_plus_2x:
                    m_dd_a1 = _bounded_float(a1_plus_2x.get("max_dd"), lo=0.0, hi=1.0)
                    if m_dd_a1 is None or abs(m_dd_a1 - dd_a1_rec) > 1e-6:
                        a1_ret_consistent = False
                if "es05_loss" in a1_plus_2x:
                    m_es_a1 = _bounded_float(a1_plus_2x.get("es05_loss"), lo=0.0)
                    if m_es_a1 is None or abs(m_es_a1 - es_a1_rec) > 1e-6:
                        a1_ret_consistent = False
                sr_a1 = sr_a1_rec
            a1_recipe_ok = (
                _is_valid_sha256_hex(expected_recipe_sha256)
                and a1_plus_2x.get("recipe_sha256") == expected_recipe_sha256
            )
            a1_valid = bool(
                sr_a1 is not None
                and a1_plus_2x.get("family") == fam
                and a1_plus_2x.get("domain") == dom
                and a1_plus_2x.get("all_0_femto_verified", False) is True
                and a1_plus_2x.get("admitted", False) is True
                and a1_ret_consistent
                and a1_recipe_ok
            )
        a1_hard_ok = a1_valid
    else:
        a1_hard_ok = not require_a1_plus_comparison

    hard_checks: dict[str, bool] = {
        "preflight_all_metrics_valid_bounded": all_metrics_valid,
        "preflight_comparator_provenance_match": comp_prov_ok,
        "preflight_step_returns_non_bankrupt": step_returns_valid,
        "preflight_step_returns_summary_consistent": summary_consistent_ok,
        "preflight_stat01_trial_variance_valid": stat01_var_ok,
        "preflight_100pct_calendar_non_censored": cal_100pct_ok,
        "preflight_ckpt_4dict_restored": ckpt_ok,
        "preflight_step_sha256_verified": bool(step_sha256_verified is True),
        "preflight_a1_plus_valid_0femto": a1_hard_ok,
        "gate_2_delta_sr_3x_ge_0": bool(
            sr_rl_3x_eff is not None
            and sr_gp_3x_eff is not None
            and (sr_rl_3x_eff - sr_gp_3x_eff) >= cert_min_delta_sr_3x
        ),
        "gate_4_max_dd_deterioration_le_001": bool(
            dd_rl_2x_eff is not None
            and dd_gp_2x_eff is not None
            and (dd_rl_2x_eff - dd_gp_2x_eff) <= cert_max_dd_det
        ),
        "gate_5_es05_le_gp": bool(
            es_rl_2x_eff is not None
            and es_gp_2x_eff is not None
            and es_rl_2x_eff <= cert_max_es05_ratio * es_gp_2x_eff
        ),
        "gate_6_gp01_v2_pass": bool(
            isinstance(gp01_v2, Mapping) and gp01_v2.get("gp01_v2_pass", False) is True
        ),
        "gate_8_7ch_xor_zero_and_family_match": gate8_xor_ok,
        "gate_9_zero_state_action_mismatches": (
            not isinstance(state_action_mismatches, bool)
            and isinstance(state_action_mismatches, int | np.integer)
            and int(state_action_mismatches) == 0
        ),
        "gate_10_all_7_comparators_0femto": all_7_acct,
        "gate_11_zero_hidden_syncs": (
            not isinstance(hidden_sync_violations, bool)
            and isinstance(hidden_sync_violations, int | np.integer)
            and int(hidden_sync_violations) == 0
        ),
        "stat_02_pbo_le_010": bool(pbo_eff is not None and pbo_eff <= cert_max_pbo),
        "stress_01_27cell_pass": stress_27_ok,
        "crash_01_no_extra_bankruptcy": crash_ok,
        "entry_01_discretionary_pass": entry_01_ok,
    }
    hard_checks.update(acct_checks)

    # Certified admission ALWAYS requires beating a verified `A1+` incumbent (`B-T03-P0-02`)!
    beats_a1_plus = bool(
        a1_plus_2x is not None
        and sr_rl_2x_eff is not None
        and sr_a1 is not None
        and a1_valid
        and sr_rl_2x_eff > sr_a1
    )

    sup_checks: dict[str, bool] = {
        "gate_1_delta_sr_2x_ge_015": bool(
            sr_rl_2x_eff is not None
            and sr_gp_2x_eff is not None
            and (sr_rl_2x_eff - sr_gp_2x_eff) >= cert_min_delta_sr_2x
        ),
        "gate_1b_beats_det_wait_2x": bool(
            sr_rl_2x_eff is not None
            and sr_wait_2x_eff is not None
            and sr_rl_2x_eff > sr_wait_2x_eff
        ),
        "gate_1c_beats_a1_plus_incumbent": beats_a1_plus,
        "gate_3_paired_log_wealth_lcb_gt_0": paired_lcb_gt_0,
        "gate_7_h_frozen_lcb_gt_0": bool(
            isinstance(gp01_v2, Mapping)
            and gp01_v2.get("material_h_frozen_lcb_gt_0", False) is True
        ),
        "stat_01_dsr_net_ge_095": bool(dsr_net_eff is not None and dsr_net_eff >= cert_min_dsr),
        "stat_01_dsr_active_ge_095": bool(dsr_act_eff is not None and dsr_act_eff >= cert_min_dsr),
        # FAIL-CLOSED on missing `sample_sufficient` (`#985 P0-03` + `#992 P0-06`)!
        "crash_01_sample_sufficient": bool(
            isinstance(crash_01, Mapping) and crash_01.get("sample_sufficient", False) is True
        ),
    }

    failed_hard = [k for k in CANONICAL_GATE_HARD_CHECK_KEYS if not hard_checks[k]]
    failed_sup = [k for k in CANONICAL_GATE_SUPERIORITY_CHECK_KEYS if not sup_checks[k]]
    verdict: GateVerdict = "REJECT" if failed_hard else ("INCONCLUSIVE" if failed_sup else "ADMIT")
    # Never deploy an invalid/unadmitted `RL_A1PLUS` incumbent (`B-P0-04`)!
    incumbent = f"RL_A1PLUS_{fam}_{dom}" if a1_valid else f"REPAIRED_GP_{fam}_{dom}"
    deployed = f"WAVE4B_DEEP_RL_{fam}_{dom}" if verdict == "ADMIT" else incumbent
    return {
        "family": fam,
        "domain": dom,
        "verdict": verdict,
        "admitted": verdict == "ADMIT",
        "deployed_controller": deployed,
        "a1_plus_incumbent_verified": bool(a1_valid),
        "gate_z_fixed": cert_z_fixed,
        "paired_log_wealth_lcb": paired_lcb_val,
        "failed_hard_checks": failed_hard,
        "failed_superiority_checks": failed_sup,
        "hard_checks": hard_checks,
        "superiority_checks": sup_checks,
    }


def evaluate_5family_release_decision_v4b(
    per_family_gates: Mapping[FamilyCode, Mapping[str, Any]],
) -> dict[str, Any]:
    """`#419` standalone per-family deployment with full receipt re-derivation (`P0-G02`)."""
    extra = [k for k in per_family_gates if k not in CANONICAL_FAMILIES]
    if extra:
        raise Wave4BIntegrityError(f"CROSS_FAMILY_OR_EXTRA_KEYS_FORBIDDEN: {extra}")
    missing = [f for f in CANONICAL_FAMILIES if f not in per_family_gates]
    if missing:
        raise ValueError(f"INCOMPLETE_5FAMILY_GATE_SET: missing {missing}")
    verdicts: dict[str, str] = {}
    deployed: dict[str, str] = {}
    admitted: list[str] = []
    domains_seen: set[str] = set()
    valid_verdicts = frozenset({"ADMIT", "INCONCLUSIVE", "REJECT"})
    req_hard_keys = set(CANONICAL_GATE_HARD_CHECK_KEYS)
    req_sup_keys = set(CANONICAL_GATE_SUPERIORITY_CHECK_KEYS)
    for f in CANONICAL_FAMILIES:
        g = per_family_gates[f]
        if not isinstance(g, Mapping):
            raise Wave4BIntegrityError(f"INVALID_FAMILY_GATE_PAYLOAD ({f})")
        if g.get("family") != f:
            raise Wave4BIntegrityError(f"FAMILY_KEY_MISMATCH: key={f}, payload={g.get('family')}")
        dom = validate_domain(g.get("domain", ""))
        domains_seen.add(dom)
        v = g.get("verdict")
        if not isinstance(v, str) or v not in valid_verdicts:
            raise Wave4BIntegrityError(f"INVALID_GATE_VERDICT ({f}): {v!r}")
        gz = g.get("gate_z_fixed")
        if (
            isinstance(gz, bool)
            or not isinstance(gz, int | float | np.floating | np.integer)
            or (isinstance(gz, np.floating) and not _is_strict_fp32_fp64_dtype(np.dtype(gz)))
            or not math.isfinite(float(gz))
            or float(gz) != 1.96
        ):
            raise Wave4BIntegrityError(f"INVALID_GATE_Z_FIXED ({f}): {gz!r}")
        hc = g.get("hard_checks")
        sc = g.get("superiority_checks")
        if not isinstance(hc, Mapping) or set(hc.keys()) != req_hard_keys:
            raise Wave4BIntegrityError(f"INCOMPLETE_OR_FORGED_HARD_CHECKS ({f})")
        if not isinstance(sc, Mapping) or set(sc.keys()) != req_sup_keys:
            raise Wave4BIntegrityError(f"INCOMPLETE_OR_FORGED_SUPERIORITY_CHECKS ({f})")
        if not all(isinstance(val, bool) for val in hc.values()):
            raise Wave4BIntegrityError(f"NON_BOOL_HARD_CHECK_VALUE ({f})")
        if not all(isinstance(val, bool) for val in sc.values()):
            raise Wave4BIntegrityError(f"NON_BOOL_SUPERIORITY_CHECK_VALUE ({f})")
        lcb_raw = g.get("paired_log_wealth_lcb")
        if (
            isinstance(lcb_raw, bool)
            or not isinstance(lcb_raw, int | float | np.floating | np.integer)
            or (
                isinstance(lcb_raw, np.floating)
                and not _is_strict_fp32_fp64_dtype(np.dtype(lcb_raw))
            )
            or math.isnan(float(lcb_raw))
            or float(lcb_raw) == math.inf
        ):
            raise Wave4BIntegrityError(f"INVALID_PAIRED_LOG_WEALTH_LCB ({f}): {lcb_raw!r}")
        lcb_v = float(lcb_raw)
        if (math.isfinite(lcb_v) and lcb_v > 0.0) is not sc["gate_3_paired_log_wealth_lcb_gt_0"]:
            raise Wave4BIntegrityError(
                f"CONTRADICTORY_PAIRED_LOG_WEALTH_LCB ({f}): "
                f"lcb={lcb_v}, gate_3={sc['gate_3_paired_log_wealth_lcb_gt_0']}"
            )
        exp_failed_hard = [k for k in CANONICAL_GATE_HARD_CHECK_KEYS if not hc[k]]
        exp_failed_sup = [k for k in CANONICAL_GATE_SUPERIORITY_CHECK_KEYS if not sc[k]]
        exp_verdict = (
            "REJECT" if exp_failed_hard else ("INCONCLUSIVE" if exp_failed_sup else "ADMIT")
        )
        if v != exp_verdict:
            raise Wave4BIntegrityError(
                f"CONTRADICTORY_VERDICT_VS_CHECKS ({f}): got {v!r}, expected {exp_verdict!r}"
            )
        fh = g.get("failed_hard_checks")
        fs = g.get("failed_superiority_checks")
        if (
            isinstance(fh, str | bytes)
            or not isinstance(fh, Sequence)
            or list(fh) != exp_failed_hard
            or isinstance(fs, str | bytes)
            or not isinstance(fs, Sequence)
            or list(fs) != exp_failed_sup
        ):
            raise Wave4BIntegrityError(
                f"CONTRADICTORY_FAILED_CHECK_LISTS ({f}): hard={fh!r}, sup={fs!r}"
            )
        admitted_flag = g.get("admitted")
        if not isinstance(admitted_flag, bool) or admitted_flag is not (exp_verdict == "ADMIT"):
            raise Wave4BIntegrityError(
                f"CONTRADICTORY_ADMITTED_FLAG ({f}): verdict={v}, admitted={admitted_flag!r}"
            )
        a1_inc_ver = g.get("a1_plus_incumbent_verified")
        if not isinstance(a1_inc_ver, bool):
            raise Wave4BIntegrityError(f"INVALID_A1_PLUS_INCUMBENT_VERIFIED ({f}): {a1_inc_ver!r}")
        if a1_inc_ver and not hc["preflight_a1_plus_valid_0femto"]:
            raise Wave4BIntegrityError(
                f"CONTRADICTORY_A1_PLUS_INCUMBENT_VERIFIED ({f}): "
                "verified=True but preflight_a1_plus_valid_0femto=False"
            )
        if sc["gate_1c_beats_a1_plus_incumbent"] and not a1_inc_ver:
            raise Wave4BIntegrityError(f"CONTRADICTORY_BEATS_UNVERIFIED_A1_PLUS ({f})")
        if exp_verdict == "ADMIT" and not a1_inc_ver:
            raise Wave4BIntegrityError(f"ADMIT_REQUIRES_VERIFIED_A1_PLUS_INCUMBENT ({f})")
        dep_ctrl = g.get("deployed_controller")
        if not isinstance(dep_ctrl, str):
            raise Wave4BIntegrityError(f"INVALID_DEPLOYED_CONTROLLER ({f}): {dep_ctrl!r}")
        expected_rl_ctrl = f"WAVE4B_DEEP_RL_{f}_{dom}"
        allowed_non_admit_ctrls = (
            (f"REPAIRED_GP_{f}_{dom}", f"RL_A1PLUS_{f}_{dom}")
            if a1_inc_ver
            else (f"REPAIRED_GP_{f}_{dom}",)
        )
        if exp_verdict == "ADMIT":
            if dep_ctrl != expected_rl_ctrl:
                raise Wave4BIntegrityError(
                    f"CONTRADICTORY_DEPLOYED_CONTROLLER ({f}): {dep_ctrl!r} != {expected_rl_ctrl!r}"
                )
        else:
            if dep_ctrl not in allowed_non_admit_ctrls:
                raise Wave4BIntegrityError(
                    f"NON_ADMIT_INVALID_CONTROLLER ({f}): "
                    f"{dep_ctrl!r} not in {allowed_non_admit_ctrls}"
                )
        verdicts[f] = exp_verdict
        deployed[f] = dep_ctrl
        if exp_verdict == "ADMIT":
            admitted.append(f)
    if len(domains_seen) != 1:
        raise Wave4BIntegrityError(f"MIXED_DOMAINS_IN_5FAMILY_RELEASE: {sorted(domains_seen)}")
    return {
        "domain": next(iter(domains_seen)),
        "per_family_verdicts": verdicts,
        "standalone_deployed_controllers": deployed,
        "admitted_standalone_families": admitted,
        "global_5of5_universal_wave4b_claim": len(admitted) == len(CANONICAL_FAMILIES),
    }


__all__ = [
    "CANONICAL_ACTIONS_A1_PLUS",
    "CANONICAL_DOMAINS",
    "CANONICAL_FAMILIES",
    "CANONICAL_GATE_HARD_CHECK_KEYS",
    "CANONICAL_GATE_SUPERIORITY_CHECK_KEYS",
    "DOMAIN_TO_FM8_CODES",
    "FM8_CN_CODES",
    "FM8_CRYPTO_CODES",
    "FM8_LEGAL_CODES",
    "FM8_US_CODES",
    "GATE_Z_FIXED",
    "MAX_HEAD_PARAMS_PER_FAMILY",
    "MIN_VALID_EPOCH_DAY",
    "REQUIRED_7_ACCOUNTING_KEYS",
    "BijectiveTanhGaussianFP64",
    "DomainBranchStateV4B",
    "DomainDecisionViewV4B",
    "DomainExecutionViewV4B",
    "F1CalQLIQLCVaRHead",
    "F2SO2CODACCVaRHead",
    "F3CounterfactualDrGRPOHead",
    "F4ContinuousTimeExecHead",
    "F5TabMEDACSupportHead",
    "FrozenForecastBundleV4B",
    "HiddenSyncGuardV4B",
    "MaturedOriginLagQueueV4B",
    "PurgedPreDevOOFFoldV4B",
    "Wave4BCausalViolationError",
    "Wave4BExecutionSpec",
    "Wave4BIntegrityError",
    "Wave4BSealViolationError",
    "ZeroVarSafeStandardizerV4B",
    "build_domain_legal_bounds_and_proposals",
    "build_expanding_purged_oof_pre_dev_folds_v4b",
    "cn_board_lot_and_min_micro",
    "cn_causal_fen_limits_i64",
    "cn_effective_board_limit_bps",
    "cn_stamp_and_transfer_ppb",
    "compute_cpcv_pbo_v4b",
    "compute_deflated_sharpe_ratio_v4b",
    "compute_dual_ledger_0femto_residual_v4b",
    "compute_factor_var05_onk_v4b",
    "compute_illiquid_pov_cap_micro",
    "compute_ow2_alpha_q64_exact",
    "compute_ow2_energy_usd_and_femto",
    "compute_ow2_pretrade_overhang",
    "compute_rockafellar_uryasev_es_v4b",
    "compute_temp_impact_3_2_delta_femto",
    "crypto_isolated_liq_and_bankruptcy_exact",
    "crypto_maintenance_margin_rate",
    "domain_annualization_factor",
    "evaluate_5family_release_decision_v4b",
    "evaluate_entry_01_discretionary_v4b",
    "evaluate_wave4b_head_to_head_gate",
    "extract_domain_pomdp_features_6d",
    "extract_f1_telemetry_on",
    "extract_f2_so2_invariant_telemetry_on",
    "extract_f3_telemetry_on",
    "extract_f4_telemetry_on",
    "extract_f5_telemetry_on",
    "project_weights_legal_exact",
    "slice_domain_partition_0ulp",
    "solve_gp_3_2_root_exact",
    "solve_ow2_repaired_gp_step_v4b",
    "solve_us_pm_3piece_kink_bisection",
    "step_domain_branch_0femto_v4b",
    "us_check_ssr_trigger",
    "us_session_minutes",
    "validate_domain",
    "validate_epoch_days_sealed",
    "validate_fm8_partition_ids",
    "validate_source_identifiers",
    "validate_standalone_family",
    "validate_strict_bool_array",
    "validate_strict_fp32_fp64_array",
    "validate_strict_int_array",
    "verify_7channel_0ulp_xor_and_4dict_restore",
    "verify_ow2_e1_gatheral_energy_v4b",
]
