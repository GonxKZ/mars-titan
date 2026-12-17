"""Exact 0-bit Python mirror of `native/include/v15_exact_math.hpp` & `ctypes` bridge.

Matches C++20 `v15_world_sim_core.cpp` bit-for-bit across:
- `i64`/`i128`/`u256` overflow-checked arithmetic & femto-cash ledger (`FEMTO_SCALE = 1e15`)
- `Philox4x32-10` counter-based PRNG keyed on 64-bit `asset_uid` + exhaustion guard
- `isqrt_muldiv_u256` (exact floor & round-ties-to-even with 256-bit intermediates)
- Guard-precision Q64.64 `exp_neg_q32(x_q32)` (proven `<= 1 ULP` everywhere + 6 golden hex vectors)
- Context-independent IEEE-754 `TwoSum` / `TwoProd` `DD64` double-double accumulator
- Transactional endogenous `(side, price_tick_i64)` LOB depletion + Level-33 overflow bucket
  + side extreme-price crossing purge
- Full `mt_simulation_step_v3` multi-asset world stepper (per-asset frozen dividend receivables,
  canonical tradability bitmask & persistent delisting, non-overlapping committed clocks,
  CN contra-side limit-touch execution) + full-state SHA-256 trajectory digests
- Naturally 8-byte aligned C wire ABI verified at load time via `v15_get_abi_layout`
"""

from __future__ import annotations

import ctypes as ct
import hashlib
import math
import os
import stat
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from mars_titan.v15.contracts.types import is_strict_int

# ---------------------------------------------------------------------------
# Canonical V15 Fixed-Point & Ledger Constants (§12.2 & §17.5.1)
# ---------------------------------------------------------------------------
PRICE_TICK_SCALE: int = 1_000_000_000
QTY_MICRO_SCALE: int = 1_000_000
RATE_PPB_SCALE: int = 1_000_000_000
FEMTO_SCALE: int = 1_000_000_000_000_000
SEAL_CUTOFF_TS_NS: int = 1_704_067_200_000_000_000
EARLIEST_VALID_TS_NS: int = -1_388_534_400_000_000_000

Q32_ONE: int = 0x100000000
LN2_Q32: int = 0xB17217F8
LN2_Q64: int = 0xB17217F7D1CF79AC

BOOK_MAX_LEVELS: int = 10
DEPL_TABLE_SLOTS: int = 32
DIV_RECEIVABLE_SLOTS: int = 8
CORP_EVENT_HISTORY_SLOTS: int = 64

CORP_EV_FLAG_EX_LONG: int = 1 << 0
CORP_EV_FLAG_EX_SHORT_PIL: int = 1 << 1
CORP_EV_FLAG_PAY_SETTLED: int = 1 << 2
CORP_EV_FLAG_EX_FLAT: int = 1 << 3

I64_MIN: int = -(1 << 63)
I64_MAX: int = (1 << 63) - 1
U64_MAX: int = (1 << 64) - 1
I128_MIN: int = -(1 << 127)
I128_MAX: int = (1 << 127) - 1
U128_MAX: int = (1 << 128) - 1
U32_MASK: int = 0xFFFFFFFF

# Market IDs
V15_MARKET_US_EQ: int = 1
V15_MARKET_CN_A: int = 2
V15_MARKET_CRYPTO_24X7: int = 3
V15_MARKET_CRYPTO: int = V15_MARKET_CRYPTO_24X7

# CN Board Types
V15_CN_BOARD_MAIN: int = 0
V15_CN_BOARD_CHINEXT: int = 1
V15_CN_BOARD_STAR: int = 2
V15_CN_BOARD_ST: int = 3
V15_CN_BOARD_IPO_UNLIMITED: int = 4

# Unified Tradability Bitmask (§12.2)
TRAD_BIT_TRADED: int = 1 << 0
TRAD_BIT_BUY_EXEC: int = 1 << 1
TRAD_BIT_SELL_EXEC: int = 1 << 2
TRAD_BIT_SHORTABLE: int = 1 << 3
TRAD_BIT_CN_T1_LOCK: int = 1 << 4
TRAD_BIT_HALTED: int = 1 << 5
TRAD_BIT_LIMIT_UP: int = 1 << 6
TRAD_BIT_LIMIT_DOWN: int = 1 << 7
TRAD_BIT_DELIST_TERMINAL: int = 1 << 8
TRAD_BIT_PARTIAL_BAR: int = 1 << 9
TRAD_BIT_SSR_ACTIVE: int = 1 << 10
TRAD_BIT_RECALL_PENDING: int = 1 << 11
TRAD_BITS_RESERVED_MASK: int = 0xF000
TRAD_BITS_DEFAULT_OPEN: int = (
    TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE
)

# Simulation Status Codes
V15_SIM_OK: int = 0
V15_SIM_INVALID_ARGUMENT: int = 1
V15_SIM_ARITH_OVERFLOW: int = 2
V15_SIM_DIV_BY_ZERO: int = 3
V15_SIM_COUNTER_EXHAUSTED: int = 4
V15_SIM_DEPL_TABLE_OVERFLOW: int = 5
V15_SIM_INFEASIBLE: int = 6
V15_SIM_UNVALUED_HOLDING: int = 7
V15_SIM_ALLOC_FAILED: int = 8
V15_SIM_INTERNAL_ERROR: int = 9

# Execution Reason Codes
V15_EXEC_OK: int = 0
V15_EXEC_NO_ORDER: int = 1
V15_EXEC_HALTED: int = 2
V15_EXEC_LIMIT_UP: int = 3
V15_EXEC_LIMIT_DOWN: int = 4
V15_EXEC_CN_T1_LOCKED: int = 5
V15_EXEC_SSR_BLOCKED: int = 6
V15_EXEC_DELISTED: int = 7
V15_EXEC_LOT_OR_MIN_REJECT: int = 8
V15_EXEC_PARTIAL_CAP: int = 9
V15_EXEC_SIDE_FORBIDDEN: int = 10
V15_EXEC_NOT_SHORTABLE: int = 11
V15_EXEC_INSUFFICIENT_BUYING_POWER: int = 12
V15_EXEC_BANKRUPT_HALT: int = 13
V15_EXEC_MARGIN_LIQUIDATION: int = 14

# Margin & buying-power enforcement modes (mirror of C++20 V15MarginMode)
V15_MARGIN_AUTO: int = 0
V15_MARGIN_CASH: int = 1
V15_MARGIN_REG_T: int = 2
V15_MARGIN_PORTFOLIO: int = 3
V15_MARGIN_CRYPTO_PERP: int = 4

# Versioned Obizhaeva-Wang impact kernel modes (mirror of C++20 V15OwImpactMode)
V15_OW_IMPACT_LEGACY_SQRT: int = 0
V15_OW_IMPACT_LINEAR_GATHERAL: int = 1

DEFAULT_MARGIN_DEBIT_DAILY_PPB: int = 150_000
CRYPTO_LIQ_FEE_PPB: int = 5_000_000

# Legacy degree-11 reference constants (kept for audit provenance)
EXP_NEG_Q32_COEFFS: tuple[int, ...] = (
    4294967296,
    4294967296,
    2147483648,
    715827883,
    178956971,
    35791394,
    5965232,
    852176,
    106522,
    11836,
    1184,
    108,
)

# Active guard-precision Q64.64 degree-15 Horner coefficients (<= 1 ULP everywhere)
EXP_NEG_Q64_COEFFS: tuple[int, ...] = (
    1 << 64,
    1 << 64,
    0x8000000000000000,
    0x2AAAAAAAAAAAAAAB,
    0x0AAAAAAAAAAAAAAB,
    0x0222222222222222,
    0x005B05B05B05B05B,
    0x000D00D00D00D00D,
    0x0001A01A01A01A02,
    0x00002E3BC74AAD8E,
    0x0000049F93EDDE28,
    0x0000006B99159FD5,
    0x00000008F76C77FC,
    0x00000000B092309D,
    0x000000000C9CBA54,
    0x0000000000D73F9F,
)

EXP_NEG_Q32_GOLDEN_VECTORS: tuple[tuple[int, int], ...] = (
    (0x40000000, 0x0C75F7CF6),
    (0x80000000, 0x09B4597E4),
    (0xB17217F8, 0x080000000),
    (0x100000000, 0x05E2D58D9),
    (0x280000000, 0x0150385C1),
    (0x1700000000, 0x000000000),
)

CANONICAL_10STEP_FULL_STATE_GOLDEN_SHA256: str = (
    "08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77"
)

PHILOX_M4X32_0: int = 0xD2511F53
PHILOX_M4X32_1: int = 0xCD9E8D57
PHILOX_W32_0: int = 0x9E3779B9
PHILOX_W32_1: int = 0xBB67AE85

PHILOX4X32_10_KAT_VECTORS: tuple[
    tuple[tuple[int, int, int, int], tuple[int, int], tuple[int, int, int, int]], ...
] = (
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
        (0xFFFFFFFF, 0xFFFFFFFF),
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
)


# ---------------------------------------------------------------------------
# Overflow-Checked Exact Integer Operations (i64 & i128)
# ---------------------------------------------------------------------------
def checked_add_i64(a: int, b: int) -> tuple[bool, int]:
    res = a + b
    if res < I64_MIN or res > I64_MAX:
        return False, 0
    return True, res


def checked_sub_i64(a: int, b: int) -> tuple[bool, int]:
    res = a - b
    if res < I64_MIN or res > I64_MAX:
        return False, 0
    return True, res


def narrow_i128_to_i64(v: int) -> tuple[bool, int]:
    if v < I64_MIN or v > I64_MAX:
        return False, 0
    return True, v


def checked_add_i128(a: int, b: int) -> tuple[bool, int]:
    res = a + b
    if res < I128_MIN or res > I128_MAX:
        return False, 0
    return True, res


def checked_sub_i128(a: int, b: int) -> tuple[bool, int]:
    res = a - b
    if res < I128_MIN or res > I128_MAX:
        return False, 0
    return True, res


def checked_mul_u128(a: int, b: int) -> tuple[bool, int]:
    if a < 0 or b < 0:
        return False, 0
    res = a * b
    if res > U128_MAX:
        return False, 0
    return True, res


def checked_mul_i128(a: int, b: int) -> tuple[bool, int]:
    res = a * b
    if res < I128_MIN or res > I128_MAX:
        return False, 0
    return True, res


def _fmt_int_diag(val: object) -> str:
    """7B-P1-1 + 9B-P2-2: Format ints safely without CPython 4300-digit str ValueError."""
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > 256:
        sign = "-" if val < 0 else ""
        return f"<{sign}int bit_length={val.bit_length()}>"
    return repr(val)


def i128_to_wire(val: int) -> tuple[int, int]:
    if isinstance(val, bool) or not isinstance(val, int) or val < I128_MIN or val > I128_MAX:
        raise OverflowError(f"Value {_fmt_int_diag(val)} out of i128 range")
    uv = val & U128_MAX
    lo = uv & U64_MAX
    hi_u = (uv >> 64) & U64_MAX
    hi = hi_u - (1 << 64) if hi_u >= (1 << 63) else hi_u
    return lo, hi


def wire_to_i128(lo: int, hi: int) -> int:
    uv = ((hi & U64_MAX) << 64) | (lo & U64_MAX)
    return uv - (1 << 128) if uv >= (1 << 127) else uv


def round_ties_even_shr_u128(v: int, shift: int) -> int:
    if shift == 0:
        return v
    if shift >= 128:
        if shift == 128:
            return 1 if v > (1 << 127) else 0
        return 0
    q = v >> shift
    rem = v & ((1 << shift) - 1)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (q & 1) != 0):
        return q + 1
    return q


def round_ties_even_shr_i128(v: int, shift: int) -> int:
    neg = v < 0
    res = round_ties_even_shr_u128(-v if neg else v, shift)
    return -res if neg else res


def round_ties_even_div_u128(num: int, den: int) -> tuple[bool, int]:
    if den <= 0:
        return False, 0
    q, rem = divmod(num, den)
    diff = den - rem
    if rem > diff or (rem == diff and (q & 1) != 0):
        if q >= U128_MAX:
            return False, 0
        return True, q + 1
    return True, q


def round_ties_even_div_i128(num: int, den: int) -> tuple[bool, int]:
    if den == 0:
        return False, 0
    neg = (num < 0) != (den < 0)
    ok, uq = round_ties_even_div_u128(abs(num), abs(den))
    if not ok:
        return False, 0
    if not neg:
        if uq > I128_MAX:
            return False, 0
        return True, uq
    if uq > I128_MAX + 1:
        return False, 0
    return True, -uq


def mul_div_u128_ppb(val: int, rate_ppb: int) -> tuple[bool, int]:
    if val == 0 or rate_ppb == 0:
        return True, 0
    prod = val * rate_ppb
    q, rem = divmod(prod, RATE_PPB_SCALE)
    if q > U128_MAX:
        return False, 0
    diff = RATE_PPB_SCALE - rem
    if rem > diff or (rem == diff and (q & 1) != 0):
        if q >= U128_MAX:
            return False, 0
        q += 1
    return True, q


def mul_div_i128_ppb(val: int, rate_ppb: int) -> tuple[bool, int]:
    if val == 0 or rate_ppb == 0:
        return True, 0
    neg = (val < 0) != (rate_ppb < 0)
    ok, ures = mul_div_u128_ppb(abs(val), abs(rate_ppb))
    if not ok:
        return False, 0
    if not neg:
        if ures > I128_MAX:
            return False, 0
        return True, ures
    if ures > I128_MAX + 1:
        return False, 0
    return True, -ures


# ---------------------------------------------------------------------------
# Exact Primitives Matching v15_exact_math.hpp Bit-for-Bit
# ---------------------------------------------------------------------------
def isqrt_muldiv_u256_py(
    num: int, shift: int, den: int, *, round_nearest: bool | int = False
) -> tuple[int, int]:
    """Exact mirror of C++20 `isqrt_muldiv_u256(num_u128, shift, den_u128, round_nearest)`."""
    if (
        isinstance(num, bool)
        or not isinstance(num, int)
        or isinstance(den, bool)
        or not isinstance(den, int)
        or isinstance(shift, bool)
        or not isinstance(shift, int)
    ):
        return V15_SIM_ARITH_OVERFLOW, 0
    # 7B-P1-1: Enforce exact wire-width bounds (u128 num/den, u32 shift) matching ctypes bridge!
    if num < 0 or num > U128_MAX or den < 0 or den > U128_MAX or shift < 0 or shift > U32_MASK:
        return V15_SIM_ARITH_OVERFLOW, 0
    try:
        rn_flag = _check_u8_flag(round_nearest, "round_nearest")
    except ValueError:
        return V15_SIM_INVALID_ARGUMENT, 0
    if den == 0:
        return V15_SIM_DIV_BY_ZERO, 0
    if num == 0:
        return V15_SIM_OK, 0
    if shift > 255 or num.bit_length() + shift > 256:
        return V15_SIM_ARITH_OVERFLOW, 0
    x = num << shift
    q, r = divmod(x, den)
    root = math.isqrt(q)
    if rn_flag == 0:
        return V15_SIM_OK, root
    rem_q = q - root * root
    round_up = False
    if rem_q > root:
        round_up = True
    elif rem_q == root:
        four_r = r << 2
        if four_r > den or (four_r == den and (root & 1) != 0):
            round_up = True
    if round_up:
        if root >= U128_MAX:
            return V15_SIM_ARITH_OVERFLOW, 0
        return V15_SIM_OK, root + 1
    return V15_SIM_OK, root


def exp_neg_q32_py(x_q32: int) -> int:
    """Exact guard-precision Q64.64 mirror of C++20 `exp_neg_q32(uint64_t)` (`<= 1 ULP`)."""
    # 8B-P1-4: Enforce exact uint64 wire domain matching bridge.exp_neg_q32.
    x = _check_u64(x_q32, "x_q32")
    if x == 0:
        return Q32_ONE
    if x >= 33 * LN2_Q32:
        return 0
    x64 = x << 32
    k = x64 // LN2_Q64
    r64 = x64 - k * LN2_Q64
    p = EXP_NEG_Q64_COEFFS[15]
    for m in range(14, -1, -1):
        p = EXP_NEG_Q64_COEFFS[m] - round_ties_even_shr_u128(p * r64, 64)
    shift = 32 + k
    bias = 5 << (shift - 3)
    return (p + bias) >> shift


def philox4x32_10_raw_py(
    ctr: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Exact Random123 Philox4x32-10 bit-identical mirror with uint32 wire validation."""
    # 9B-P1-10: Enforce exact uint32 wire width matching bridge.philox4x32_10_raw!
    if len(ctr) != 4 or len(key) != 2:
        raise ValueError("Philox4x32-10 requires 4-word counter and 2-word key")
    c0, c1, c2, c3 = (_check_u32(x, "ctr") for x in ctr)
    k0, k1 = _check_u32(key[0], "key[0]"), _check_u32(key[1], "key[1]")
    for r in range(10):
        p0 = PHILOX_M4X32_0 * c0
        p1 = PHILOX_M4X32_1 * c2
        hi0, lo0 = (p0 >> 32) & U32_MASK, p0 & U32_MASK
        hi1, lo1 = (p1 >> 32) & U32_MASK, p1 & U32_MASK
        c0 = (hi1 ^ c1 ^ k0) & U32_MASK
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & U32_MASK
        c3 = lo0
        if r < 9:
            k0 = (k0 + PHILOX_W32_0) & U32_MASK
            k1 = (k1 + PHILOX_W32_1) & U32_MASK
    return (c0, c1, c2, c3)


def philox4x32_10_world_py(
    world_seed: int,
    env_id: int,
    step_idx: int,
    asset_uid: int,
    event_kind: int,
    event_ordinal: int,
) -> tuple[int, tuple[int, int, int, int]]:
    """Injective 64-bit `asset_uid` Philox4x32-10 draw with wire-width & exhaustion checks."""
    # 7B-P1-1: Enforce exact uint32/int64/uint8 wire widths matching ctypes bridge (zero wrap!).
    ws = _check_u32(world_seed, "world_seed")
    eid = _check_u32(env_id, "env_id")
    sidx = _check_u32(step_idx, "step_idx")
    uid = _check_i64(asset_uid, "asset_uid")
    ekind = _check_u8(event_kind, "event_kind")
    eord = _check_u32(event_ordinal, "event_ordinal")
    if sidx == 0xFFFFFFFF or eord >= 0xFFFFFF:
        return V15_SIM_COUNTER_EXHAUSTED, (0, 0, 0, 0)
    uid_bits = uid & U64_MAX
    ctr = (
        sidx,
        (uid_bits >> 32) & U32_MASK,
        uid_bits & U32_MASK,
        ((ekind & 0xFF) << 24) | (eord & 0xFFFFFF),
    )
    return V15_SIM_OK, philox4x32_10_raw_py(ctr, (ws, eid))


# ---------------------------------------------------------------------------
# Exact Context-Independent IEEE-754 TwoSum / TwoProd DD64 Accumulator (P1-2)
# ---------------------------------------------------------------------------
def _exact_fma_f64(a: float, b: float, c: float) -> float:
    """Bit-exact IEEE-754 FMA matching C++20 `std::fma(a, b, c)` (incl. -0.0 & ±inf)."""
    # 8B-P1-2: Under IEEE-754 fma(finite, finite, ±inf), exact product a*b is finite in R even if
    # float(a*b) overflows to ±inf, so (a*b) + (±inf) == c (NEVER NaN)!
    if math.isfinite(a) and math.isfinite(b) and math.isinf(c):
        return c
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    q = Fraction(a) * Fraction(b) + Fraction(c)
    if q == 0:
        if (a == 0.0 or b == 0.0) and c == 0.0:
            sign_ab = math.copysign(1.0, a) * math.copysign(1.0, b)
            sign_c = math.copysign(1.0, c)
            return -0.0 if (sign_ab < 0.0 and sign_c < 0.0) else 0.0
        return 0.0
    try:
        res = float(q)
    except OverflowError:
        return -math.inf if q < 0 else math.inf
    if res == 0.0 and q < 0:
        return -0.0
    return res


@dataclass(frozen=True, slots=True)
class DD64Py:
    hi: float = 0.0
    lo: float = 0.0

    @staticmethod
    def two_sum(a: float, b: float) -> DD64Py:
        s = a + b
        bb = s - a
        e = (a - (s - bb)) + (b - bb)
        return DD64Py(s, e)

    @staticmethod
    def quick_two_sum(a: float, b: float) -> DD64Py:
        s = a + b
        e = b - (s - a)
        return DD64Py(s, e)

    @staticmethod
    def two_prod(a: float, b: float) -> DD64Py:
        p = a * b
        # Context-independent exact IEEE-754 FMA error (bit-identical to C++20 std::fma(a, b, -p))
        e = _exact_fma_f64(a, b, -p)
        return DD64Py(p, e)

    @staticmethod
    def add(a: DD64Py, b: DD64Py) -> DD64Py:
        s = DD64Py.two_sum(a.hi, b.hi)
        t = DD64Py.two_sum(a.lo, b.lo)
        c = DD64Py.quick_two_sum(s.hi, s.lo + t.hi)
        return DD64Py.quick_two_sum(c.hi, c.lo + t.lo)

    @staticmethod
    def add_f64(a: DD64Py, b: float) -> DD64Py:
        s = DD64Py.two_sum(a.hi, b)
        return DD64Py.quick_two_sum(s.hi, s.lo + a.lo)

    @staticmethod
    def mul(a: DD64Py, b: DD64Py) -> DD64Py:
        p = DD64Py.two_prod(a.hi, b.hi)
        err = _exact_fma_f64(a.hi, b.lo, a.lo * b.hi)
        return DD64Py.quick_two_sum(p.hi, p.lo + err)

    def to_float(self) -> float:
        return self.hi + self.lo


def dd64_sum_py(values: Sequence[float]) -> DD64Py:
    acc = DD64Py(0.0, 0.0)
    for v in values:
        acc = DD64Py.add_f64(acc, float(v))
    return acc


# ---------------------------------------------------------------------------
# Endogenous LOB Depletion + Level-33 Overflow Bucket + OW Decay (Python Mirror)
# ---------------------------------------------------------------------------
def make_depl_key(side: int, price_tick_i64: int) -> int:
    return ((side & 1) << 63) | (price_tick_i64 & 0x7FFFFFFFFFFFFFFF)


def depl_key_side(key: int) -> int:
    return (key >> 63) & 1


def depl_key_price(key: int) -> int:
    return key & 0x7FFFFFFFFFFFFFFF


def dt_ns_to_q32_sec(dt_ns: int) -> int:
    if dt_ns <= 0:
        return 0
    if (dt_ns >> 96) != 0:
        return U64_MAX
    num = dt_ns << 32
    ok, q = round_ties_even_div_u128(num, 1_000_000_000)
    if not ok or q > U64_MAX:
        return U64_MAX
    return q


def decay_arg_q32(rho_q32_per_sec: int, dt_ns: int) -> int:
    if rho_q32_per_sec == 0 or dt_ns <= 0:
        return 0
    dt_q32 = dt_ns_to_q32_sec(dt_ns)
    x = round_ties_even_shr_u128(rho_q32_per_sec * dt_q32, 32)
    cap = 33 * LN2_Q32
    return cap if x >= cap else x


def decay_i64_with_exp_neg(val: int, x_q32: int) -> int:
    if val == 0 or x_q32 == 0:
        return val
    mult = exp_neg_q32_py(x_q32)
    if mult == 0:
        return 0
    neg = val < 0
    mag = -val if neg else val
    scaled = round_ties_even_shr_u128(mag * mult, 32)
    if not neg:
        return I64_MAX if scaled > I64_MAX else scaled
    if scaled >= (I64_MAX + 1):
        return I64_MIN
    return -scaled


def decay_i64_trunc_with_exp_neg(val: int, x_q32: int) -> int:
    """Conservative toward-zero (truncating) decay for Gatheral mode-1 transient impact."""
    if val == 0 or x_q32 == 0:
        return val
    mult = exp_neg_q32_py(x_q32)
    if mult == Q32_ONE:
        return val
    if mult == 0:
        return 0
    neg = val < 0
    scaled = (abs(val) * mult) >> 32
    return -scaled if neg else scaled


def _mul3_div_u256_q32_py(a: int, b: int, c: int, adv_micro: int) -> tuple[bool, int, int, int]:
    if adv_micro == 0:
        return False, 0, 0, 0
    den = adv_micro << 32
    if a == 0 or b == 0 or c == 0:
        return True, 0, 0, den
    q_fl, rem = divmod(a * b * c, den)
    if q_fl > U128_MAX:
        return False, 0, 0, 0
    return True, q_fl, rem, den


def _signed_linear_ow_rne_u256_py(
    signed_qty: int, sigma_q32: int, lam_q32: int, adv_micro: int
) -> tuple[bool, int]:
    if signed_qty == 0 or sigma_q32 == 0 or lam_q32 == 0 or adv_micro == 0:
        return True, 0
    ok, q_mag, rem, den = _mul3_div_u256_q32_py(abs(signed_qty), sigma_q32, lam_q32, adv_micro)
    if not ok:
        return False, 0
    diff = den - rem
    if rem > diff or (rem == diff and (q_mag & 1) != 0):
        if q_mag == U128_MAX:
            return False, 0
        q_mag += 1
    if signed_qty > 0:
        if q_mag > I128_MAX:
            return False, 0
        return True, q_mag
    neg_lim = I128_MAX + 1
    if q_mag > neg_lim:
        return False, 0
    return True, (I128_MIN if q_mag == neg_lim else -q_mag)


def _adverse_shr32_i128_py(prod: int, desired: int) -> tuple[bool, int]:
    if desired == 0:
        return True, round_ties_even_shr_i128(prod, 32)
    mask32 = (1 << 32) - 1
    neg = prod < 0
    mag = abs(prod)
    q = mag >> 32
    rem = mag & mask32
    if desired > 0:
        if not neg:
            if rem != 0:
                q += 1
            if q > I128_MAX:
                return False, 0
            return True, q
        return True, -q
    if not neg:
        return True, q
    if rem != 0:
        q += 1
    neg_lim = I128_MAX + 1
    if q > neg_lim:
        return False, 0
    return True, (I128_MIN if q == neg_lim else -q)


@dataclass
class FlatBookL2Py:
    bid_px_i64: list[int] = field(default_factory=lambda: [0] * BOOK_MAX_LEVELS)
    bid_qty_i64: list[int] = field(default_factory=lambda: [0] * BOOK_MAX_LEVELS)
    ask_px_i64: list[int] = field(default_factory=lambda: [0] * BOOK_MAX_LEVELS)
    ask_qty_i64: list[int] = field(default_factory=lambda: [0] * BOOK_MAX_LEVELS)
    depl_key: list[int] = field(default_factory=lambda: [0] * DEPL_TABLE_SLOTS)
    depl_qty_i64: list[int] = field(default_factory=lambda: [0] * DEPL_TABLE_SLOTS)
    depl_ts_ns: list[int] = field(default_factory=lambda: [0] * DEPL_TABLE_SLOTS)
    overflow_shadow_depl_i64: list[int] = field(default_factory=lambda: [0, 0])
    overflow_ts_ns: list[int] = field(default_factory=lambda: [0, 0])
    extreme_px_i64: list[int] = field(default_factory=lambda: [0, 0])
    ow_trans_q32: int = 0
    ow_perm_q32: int = 0
    quote_seq_no: int = 0
    last_ts_ns: int = I64_MIN
    has_committed_ts: int = 0

    def clone(self) -> FlatBookL2Py:
        return FlatBookL2Py(
            bid_px_i64=list(self.bid_px_i64),
            bid_qty_i64=list(self.bid_qty_i64),
            ask_px_i64=list(self.ask_px_i64),
            ask_qty_i64=list(self.ask_qty_i64),
            depl_key=list(self.depl_key),
            depl_qty_i64=list(self.depl_qty_i64),
            depl_ts_ns=list(self.depl_ts_ns),
            overflow_shadow_depl_i64=list(self.overflow_shadow_depl_i64),
            overflow_ts_ns=list(self.overflow_ts_ns),
            extreme_px_i64=list(self.extreme_px_i64),
            ow_trans_q32=self.ow_trans_q32,
            ow_perm_q32=self.ow_perm_q32,
            quote_seq_no=self.quote_seq_no,
            last_ts_ns=self.last_ts_ns,
            has_committed_ts=self.has_committed_ts,
        )

    def copy_from(self, other: FlatBookL2Py) -> None:
        self.bid_px_i64[:] = other.bid_px_i64
        self.bid_qty_i64[:] = other.bid_qty_i64
        self.ask_px_i64[:] = other.ask_px_i64
        self.ask_qty_i64[:] = other.ask_qty_i64
        self.depl_key[:] = other.depl_key
        self.depl_qty_i64[:] = other.depl_qty_i64
        self.depl_ts_ns[:] = other.depl_ts_ns
        self.overflow_shadow_depl_i64[:] = other.overflow_shadow_depl_i64
        self.overflow_ts_ns[:] = other.overflow_ts_ns
        self.extreme_px_i64[:] = other.extreme_px_i64
        self.ow_trans_q32 = other.ow_trans_q32
        self.ow_perm_q32 = other.ow_perm_q32
        self.quote_seq_no = other.quote_seq_no
        self.last_ts_ns = other.last_ts_ns
        self.has_committed_ts = other.has_committed_ts


def book_is_unset_ts_py(book: FlatBookL2Py) -> bool:
    """4B-P1-1 + 5B-P1-1 + NATIVE-P1-1926-01: Unset when uncommitted with sentinel/zero ts state."""
    if book.has_committed_ts != 0:
        return False
    if book.last_ts_ns == I64_MIN:
        return True
    if (
        book.last_ts_ns != 0
        or book.quote_seq_no != 0
        or book.ow_trans_q32 != 0
        or book.ow_perm_q32 != 0
        or book.overflow_shadow_depl_i64[0] != 0
        or book.overflow_shadow_depl_i64[1] != 0
    ):
        return False
    for s in range(DEPL_TABLE_SLOTS):
        if book.depl_key[s] != 0 or book.depl_qty_i64[s] != 0:
            return False
    return True


def book_has_future_timestamp_py(book: FlatBookL2Py, now_ts_ns: int) -> bool:
    """2B-P0-4 + 4B-P1-1: Detect ANY future timestamp in book header, active slots, or overflow."""
    if not book_is_unset_ts_py(book) and book.last_ts_ns > now_ts_ns:
        return True
    for s in range(DEPL_TABLE_SLOTS):
        if (book.depl_key[s] != 0 or book.depl_qty_i64[s] != 0) and book.depl_ts_ns[s] > now_ts_ns:
            return True
    for sd in range(2):
        if book.overflow_shadow_depl_i64[sd] > 0 and book.overflow_ts_ns[sd] > now_ts_ns:
            return True
    return False


def book_has_negative_depletion_py(book: FlatBookL2Py) -> bool:
    """6B-P1-1: Detect negative depletion quantity on any slot or overflow bucket."""
    for s in range(DEPL_TABLE_SLOTS):
        if book.depl_qty_i64[s] < 0:
            return True
    for sd in range(2):
        if book.overflow_shadow_depl_i64[sd] < 0:
            return True
    return False


def _validate_book_wire_ranges_py(book: FlatBookL2Py) -> int:
    """5B-P1-2: Validate ALL book fixed-array lengths, wire ranges, & bool flags identically."""
    if (
        len(book.bid_px_i64) != BOOK_MAX_LEVELS
        or len(book.bid_qty_i64) != BOOK_MAX_LEVELS
        or len(book.ask_px_i64) != BOOK_MAX_LEVELS
        or len(book.ask_qty_i64) != BOOK_MAX_LEVELS
        or len(book.depl_key) != DEPL_TABLE_SLOTS
        or len(book.depl_qty_i64) != DEPL_TABLE_SLOTS
        or len(book.depl_ts_ns) != DEPL_TABLE_SLOTS
        or len(book.overflow_shadow_depl_i64) != 2
        or len(book.overflow_ts_ns) != 2
        or len(book.extreme_px_i64) != 2
    ):
        return V15_SIM_INVALID_ARGUMENT
    try:
        for lv in range(BOOK_MAX_LEVELS):
            _check_i64(book.bid_px_i64[lv], "book.bid_px_i64")
            _check_i64(book.bid_qty_i64[lv], "book.bid_qty_i64")
            _check_i64(book.ask_px_i64[lv], "book.ask_px_i64")
            _check_i64(book.ask_qty_i64[lv], "book.ask_qty_i64")
        for s_idx in range(DEPL_TABLE_SLOTS):
            _check_u64(book.depl_key[s_idx], "book.depl_key")
            _check_i64(book.depl_qty_i64[s_idx], "book.depl_qty_i64")
            _check_i64(book.depl_ts_ns[s_idx], "book.depl_ts_ns")
        for sd in range(2):
            _check_i64(book.overflow_shadow_depl_i64[sd], "book.overflow_shadow_depl_i64")
            _check_i64(book.overflow_ts_ns[sd], "book.overflow_ts_ns")
            _check_i64(book.extreme_px_i64[sd], "book.extreme_px_i64")
        _check_i64(book.ow_trans_q32, "book.ow_trans_q32")
        _check_i64(book.ow_perm_q32, "book.ow_perm_q32")
        _check_u64(book.quote_seq_no, "book.quote_seq_no")
        _check_i64(book.last_ts_ns, "book.last_ts_ns")
    except OverflowError:
        return V15_SIM_ARITH_OVERFLOW
    try:
        _check_u8_flag(book.has_committed_ts, "book.has_committed_ts")
    except ValueError:
        return V15_SIM_INVALID_ARGUMENT
    return V15_SIM_OK


def book_purge_crossed_overflow_py(book: FlatBookL2Py, market_px_i64: int, now_ts_ns: int) -> int:
    """5B-P1-2 + 6B-P1-1: Purge crossed overflow with i64 bounds, non-neg depl, & monotonic ts."""
    bk_st = _validate_book_wire_ranges_py(book)
    if bk_st != V15_SIM_OK:
        return bk_st
    try:
        _check_i64(market_px_i64, "market_px_i64")
        _check_i64(now_ts_ns, "now_ts_ns")
    except OverflowError:
        return V15_SIM_ARITH_OVERFLOW
    if book_has_negative_depletion_py(book) or book_has_future_timestamp_py(book, now_ts_ns):
        return V15_SIM_INVALID_ARGUMENT
    was_unset = book_is_unset_ts_py(book)
    if market_px_i64 > 0:
        if (
            book.overflow_shadow_depl_i64[0] > 0
            and book.extreme_px_i64[0] > 0
            and market_px_i64 < book.extreme_px_i64[0]
        ):
            book.overflow_shadow_depl_i64[0] = 0
            book.extreme_px_i64[0] = 0
            book.overflow_ts_ns[0] = now_ts_ns
        if (
            book.overflow_shadow_depl_i64[1] > 0
            and book.extreme_px_i64[1] > 0
            and market_px_i64 > book.extreme_px_i64[1]
        ):
            book.overflow_shadow_depl_i64[1] = 0
            book.extreme_px_i64[1] = 0
            book.overflow_ts_ns[1] = now_ts_ns
    if was_unset or now_ts_ns > book.last_ts_ns:
        book.last_ts_ns = now_ts_ns
    book.has_committed_ts = 1
    return V15_SIM_OK


def book_peek_effective_level_py(
    book: FlatBookL2Py,
    side: int,
    price_tick_i64: int,
    v_tape_i64: int,
    now_ts_ns: int,
    rho_refill_q32: int,
) -> int:
    """Non-mutating effective volume query mirroring C++20 `book_peek_effective_level`."""
    # 6B-P1-1 + 8B + 9B-P1-11: Validate book AND scalar int64/uint64/uint8 wire bounds -> -1!
    try:
        _check_u8(side, "side")
        _check_i64(price_tick_i64, "price_tick_i64")
        _check_i64(v_tape_i64, "v_tape_i64")
        _check_i64(now_ts_ns, "now_ts_ns")
        _check_u64(rho_refill_q32, "rho_refill_q32")
    except OverflowError:
        return -1
    bk_st = _validate_book_wire_ranges_py(book)
    if (
        bk_st != V15_SIM_OK
        or book_has_negative_depletion_py(book)
        or book_has_future_timestamp_py(book, now_ts_ns)
    ):
        return -1
    if side not in (0, 1) or price_tick_i64 <= 0 or v_tape_i64 <= 0:
        return 0
    key = make_depl_key(side, price_tick_i64)
    current_depl = 0
    found = False
    for s in range(DEPL_TABLE_SLOTS):
        if book.depl_key[s] == key:
            x_q32 = decay_arg_q32(rho_refill_q32, now_ts_ns - book.depl_ts_ns[s])
            current_depl = decay_i64_with_exp_neg(book.depl_qty_i64[s], x_q32)
            found = True
            break
    if not found:
        ov = book.overflow_shadow_depl_i64[side]
        if ov > 0:
            x_ov = decay_arg_q32(rho_refill_q32, now_ts_ns - book.overflow_ts_ns[side])
            ov = decay_i64_with_exp_neg(ov, x_ov)
            current_depl = min(v_tape_i64, ov)
    return v_tape_i64 - current_depl if v_tape_i64 > current_depl else 0


def book_query_and_deplete_level_py(
    book: FlatBookL2Py,
    side: int,
    price_tick_i64: int,
    v_tape_i64: int,
    now_ts_ns: int,
    rho_refill_q32: int,
    exec_fill_i64: int,
    strict_overflow: bool | int = False,
) -> tuple[int, int, int]:
    """Transactional exact mirror of C++20 `book_query_and_deplete_level` (P1-3 + 5B-P1-1)."""
    bk_st = _validate_book_wire_ranges_py(book)
    if bk_st != V15_SIM_OK:
        return bk_st, 0, 0
    try:
        _check_u8(side, "side")
        _check_i64(price_tick_i64, "price_tick_i64")
        _check_i64(v_tape_i64, "v_tape_i64")
        _check_i64(now_ts_ns, "now_ts_ns")
        _check_u64(rho_refill_q32, "rho_refill_q32")
        _check_i64(exec_fill_i64, "exec_fill_i64")
    except OverflowError:
        return V15_SIM_ARITH_OVERFLOW, 0, 0
    try:
        strict_flag = bool(_check_u8_flag(strict_overflow, "strict_overflow"))
    except ValueError:
        return V15_SIM_INVALID_ARGUMENT, 0, 0
    if (
        side not in (0, 1)
        or price_tick_i64 <= 0
        or v_tape_i64 < 0
        or exec_fill_i64 < 0
        or book_has_negative_depletion_py(book)
        or book_has_future_timestamp_py(book, now_ts_ns)
    ):
        return V15_SIM_INVALID_ARGUMENT, 0, 0

    was_unset = book_is_unset_ts_py(book)
    staged = book.clone()
    deducted = 0

    # Cross-side extreme-price purge
    if (
        side == 0
        and staged.overflow_shadow_depl_i64[1] > 0
        and staged.extreme_px_i64[1] > 0
        and price_tick_i64 > staged.extreme_px_i64[1]
    ):
        staged.overflow_shadow_depl_i64[1] = 0
        staged.extreme_px_i64[1] = 0
        staged.overflow_ts_ns[1] = now_ts_ns
    elif (
        side == 1
        and staged.overflow_shadow_depl_i64[0] > 0
        and staged.extreme_px_i64[0] > 0
        and price_tick_i64 < staged.extreme_px_i64[0]
    ):
        staged.overflow_shadow_depl_i64[0] = 0
        staged.extreme_px_i64[0] = 0
        staged.overflow_ts_ns[0] = now_ts_ns

    key = make_depl_key(side, price_tick_i64)
    found_slot = -1
    empty_slot = -1
    for s in range(DEPL_TABLE_SLOTS):
        if staged.depl_key[s] == key:
            found_slot = s
            break
        if empty_slot < 0 and (staged.depl_key[s] == 0 or staged.depl_qty_i64[s] == 0):
            empty_slot = s

    target_slot = found_slot
    current_depl = 0
    if found_slot >= 0:
        x_q32 = decay_arg_q32(rho_refill_q32, now_ts_ns - staged.depl_ts_ns[found_slot])
        current_depl = decay_i64_with_exp_neg(staged.depl_qty_i64[found_slot], x_q32)
        staged.depl_qty_i64[found_slot] = current_depl
        staged.depl_ts_ns[found_slot] = now_ts_ns
    else:
        ov = staged.overflow_shadow_depl_i64[side]
        if ov > 0:
            x_ov = decay_arg_q32(rho_refill_q32, now_ts_ns - staged.overflow_ts_ns[side])
            ov = decay_i64_with_exp_neg(ov, x_ov)
            staged.overflow_ts_ns[side] = now_ts_ns
            deduct = min(v_tape_i64, ov)
            ov -= deduct
            staged.overflow_shadow_depl_i64[side] = ov
            if ov == 0:
                staged.extreme_px_i64[side] = 0
            current_depl = deduct
            deducted = deduct

    v_eff = v_tape_i64 - current_depl if v_tape_i64 > current_depl else 0
    # 10B-P1-9: Direct callers may never deplete beyond available effective depth v_eff!
    if exec_fill_i64 > v_eff:
        return V15_SIM_INVALID_ARGUMENT, 0, 0
    ok_add, new_depl = checked_add_i64(current_depl, exec_fill_i64)
    if not ok_add:
        return V15_SIM_ARITH_OVERFLOW, 0, 0

    if target_slot >= 0:
        staged.depl_qty_i64[target_slot] = new_depl
        staged.depl_ts_ns[target_slot] = now_ts_ns
        if new_depl == 0:
            staged.depl_key[target_slot] = 0
        else:
            if side == 0 and (
                staged.extreme_px_i64[0] == 0 or price_tick_i64 < staged.extreme_px_i64[0]
            ):
                staged.extreme_px_i64[0] = price_tick_i64
            elif side == 1 and price_tick_i64 > staged.extreme_px_i64[1]:
                staged.extreme_px_i64[1] = price_tick_i64
        if was_unset or now_ts_ns > staged.last_ts_ns:
            staged.last_ts_ns = now_ts_ns
        staged.has_committed_ts = 1
        book.copy_from(staged)
        return V15_SIM_OK, v_eff, deducted

    if new_depl == 0:
        if was_unset or now_ts_ns > staged.last_ts_ns:
            staged.last_ts_ns = now_ts_ns
        staged.has_committed_ts = 1
        book.copy_from(staged)
        return V15_SIM_OK, v_eff, deducted

    if empty_slot >= 0:
        target_slot = empty_slot
    else:
        if strict_flag:
            return V15_SIM_DEPL_TABLE_OVERFLOW, 0, 0
        victim = 0
        for s in range(1, DEPL_TABLE_SLOTS):
            if staged.depl_ts_ns[s] < staged.depl_ts_ns[victim]:
                victim = s
        victim_side = depl_key_side(staged.depl_key[victim])
        victim_px = depl_key_price(staged.depl_key[victim])
        x_vic = decay_arg_q32(rho_refill_q32, now_ts_ns - staged.depl_ts_ns[victim])
        victim_rem = decay_i64_with_exp_neg(staged.depl_qty_i64[victim], x_vic)
        if victim_rem > 0:
            ov_v = staged.overflow_shadow_depl_i64[victim_side]
            if ov_v > 0:
                x_ov_v = decay_arg_q32(
                    rho_refill_q32, now_ts_ns - staged.overflow_ts_ns[victim_side]
                )
                ov_v = decay_i64_with_exp_neg(ov_v, x_ov_v)
            ok_ov, merged_ov = checked_add_i64(ov_v, victim_rem)
            if not ok_ov:
                return V15_SIM_ARITH_OVERFLOW, 0, 0
            staged.overflow_shadow_depl_i64[victim_side] = merged_ov
            staged.overflow_ts_ns[victim_side] = now_ts_ns
            if victim_side == 0 and (
                staged.extreme_px_i64[0] == 0 or victim_px < staged.extreme_px_i64[0]
            ):
                staged.extreme_px_i64[0] = victim_px
            elif victim_side == 1 and victim_px > staged.extreme_px_i64[1]:
                staged.extreme_px_i64[1] = victim_px
        target_slot = victim

    staged.depl_key[target_slot] = key
    staged.depl_qty_i64[target_slot] = new_depl
    staged.depl_ts_ns[target_slot] = now_ts_ns
    if side == 0 and (staged.extreme_px_i64[0] == 0 or price_tick_i64 < staged.extreme_px_i64[0]):
        staged.extreme_px_i64[0] = price_tick_i64
    elif side == 1 and price_tick_i64 > staged.extreme_px_i64[1]:
        staged.extreme_px_i64[1] = price_tick_i64

    if was_unset or now_ts_ns > staged.last_ts_ns:
        staged.last_ts_ns = now_ts_ns
    staged.has_committed_ts = 1
    book.copy_from(staged)
    return V15_SIM_OK, v_eff, deducted


# ---------------------------------------------------------------------------
# Full World Stepper V3 Pure-Python Exact Mirror
# ---------------------------------------------------------------------------
@dataclass
class DividendReceivableSlotPy:
    corp_event_id: int = 0
    ex_qty_micro: int = 0
    per_share_px_i64: int = 0
    amount_femto: int = 0
    currency_id: int = 0
    settled: int = 0

    def clone(self) -> DividendReceivableSlotPy:
        return DividendReceivableSlotPy(
            corp_event_id=self.corp_event_id,
            ex_qty_micro=self.ex_qty_micro,
            per_share_px_i64=self.per_share_px_i64,
            amount_femto=self.amount_femto,
            currency_id=self.currency_id,
            settled=self.settled,
        )


@dataclass
class CorpEventRecordPy:
    corp_event_id: int = 0
    currency_id: int = 0
    kind_flags: int = 0

    def clone(self) -> CorpEventRecordPy:
        return CorpEventRecordPy(
            corp_event_id=self.corp_event_id,
            currency_id=self.currency_id,
            kind_flags=self.kind_flags,
        )


def _default_div_slots() -> list[DividendReceivableSlotPy]:
    return [DividendReceivableSlotPy() for _ in range(DIV_RECEIVABLE_SLOTS)]


def _default_corp_history() -> list[CorpEventRecordPy]:
    return [CorpEventRecordPy() for _ in range(CORP_EVENT_HISTORY_SLOTS)]


@dataclass
class AssetStateV3Py:
    asset_uid: int
    qty_micro: int = 0
    locked_buy_qty_micro: int = 0
    sellable_start_micro: int = 0
    ow_trans_q32: int = 0
    ow_perm_q32: int = 0
    lot_size_micro: int = QTY_MICRO_SCALE
    min_order_micro: int = 0
    tradability_bits: int = 0
    market_id: int = V15_MARKET_US_EQ
    board_type: int = V15_CN_BOARD_MAIN
    odd_lot_exit: int = 0
    ssr_countdown: int = 0
    listing_epoch_id: int = 0
    settled_range_lo: int = 0
    settled_range_hi: int = 0
    settled_range_ccy: int = 0
    delisted_permanently: int = 0
    last_valid_mark_px_i64: int = 0
    mark_is_stale: int = 0
    div_receivables: list[DividendReceivableSlotPy] = field(default_factory=_default_div_slots)
    corp_event_history: list[CorpEventRecordPy] = field(default_factory=_default_corp_history)
    corp_event_history_count: int = 0

    def __post_init__(self) -> None:
        if len(self.div_receivables) < DIV_RECEIVABLE_SLOTS:
            self.div_receivables = list(self.div_receivables) + [
                DividendReceivableSlotPy()
                for _ in range(DIV_RECEIVABLE_SLOTS - len(self.div_receivables))
            ]
        elif len(self.div_receivables) > DIV_RECEIVABLE_SLOTS:
            raise ValueError(
                f"div_receivables length {len(self.div_receivables)} > {DIV_RECEIVABLE_SLOTS}"
            )
        if len(self.corp_event_history) < CORP_EVENT_HISTORY_SLOTS:
            self.corp_event_history = list(self.corp_event_history) + [
                CorpEventRecordPy()
                for _ in range(CORP_EVENT_HISTORY_SLOTS - len(self.corp_event_history))
            ]
        elif len(self.corp_event_history) > CORP_EVENT_HISTORY_SLOTS:
            raise ValueError(
                f"corp_event_history length {len(self.corp_event_history)} > "
                f"{CORP_EVENT_HISTORY_SLOTS}"
            )

    def clone(self) -> AssetStateV3Py:
        return AssetStateV3Py(
            asset_uid=self.asset_uid,
            qty_micro=self.qty_micro,
            locked_buy_qty_micro=self.locked_buy_qty_micro,
            sellable_start_micro=self.sellable_start_micro,
            ow_trans_q32=self.ow_trans_q32,
            ow_perm_q32=self.ow_perm_q32,
            lot_size_micro=self.lot_size_micro,
            min_order_micro=self.min_order_micro,
            tradability_bits=self.tradability_bits,
            market_id=self.market_id,
            board_type=self.board_type,
            odd_lot_exit=self.odd_lot_exit,
            ssr_countdown=self.ssr_countdown,
            listing_epoch_id=self.listing_epoch_id,
            settled_range_lo=self.settled_range_lo,
            settled_range_hi=self.settled_range_hi,
            settled_range_ccy=self.settled_range_ccy,
            delisted_permanently=self.delisted_permanently,
            last_valid_mark_px_i64=self.last_valid_mark_px_i64,
            mark_is_stale=self.mark_is_stale,
            div_receivables=[s.clone() for s in self.div_receivables],
            corp_event_history=[r.clone() for r in self.corp_event_history],
            corp_event_history_count=self.corp_event_history_count,
        )

    def _rollback_copy(self) -> AssetStateV3Py:
        """5B-P1-2: Preserve raw slots on INVALID_ARGUMENT rollback without raising/padding."""
        cp = AssetStateV3Py.__new__(AssetStateV3Py)
        cp.asset_uid = self.asset_uid
        cp.qty_micro = self.qty_micro
        cp.locked_buy_qty_micro = self.locked_buy_qty_micro
        cp.sellable_start_micro = self.sellable_start_micro
        cp.ow_trans_q32 = self.ow_trans_q32
        cp.ow_perm_q32 = self.ow_perm_q32
        cp.lot_size_micro = self.lot_size_micro
        cp.min_order_micro = self.min_order_micro
        cp.tradability_bits = self.tradability_bits
        cp.market_id = self.market_id
        cp.board_type = self.board_type
        cp.odd_lot_exit = self.odd_lot_exit
        cp.ssr_countdown = self.ssr_countdown
        cp.listing_epoch_id = self.listing_epoch_id
        cp.settled_range_lo = self.settled_range_lo
        cp.settled_range_hi = self.settled_range_hi
        cp.settled_range_ccy = self.settled_range_ccy
        cp.delisted_permanently = self.delisted_permanently
        cp.last_valid_mark_px_i64 = self.last_valid_mark_px_i64
        cp.mark_is_stale = self.mark_is_stale
        cp.div_receivables = [s.clone() for s in self.div_receivables]
        cp.corp_event_history = [r.clone() for r in self.corp_event_history]
        cp.corp_event_history_count = self.corp_event_history_count
        return cp


@dataclass
class BarInputV3Py:
    prev_close_px_i64: int = 0
    open_px_i64: int = 0
    close_px_i64: int = 0
    adv_micro: int = 0
    sigma_q32: int = 0
    dividend_px_i64: int = 0
    pay_dividend_px_i64: int = 0
    delist_recovery_px_i64: int = 0
    borrow_rate_ppb: int = 0
    funding_rate_ppb: int = 0
    buy_tax_ppb: int = 0
    sell_tax_ppb: int = 0
    commission_ppb: int = 0
    target_delta_qty_micro: int = 0
    max_part_qty_micro: int = 0
    bar_tradability_bits: int = TRAD_BITS_DEFAULT_OPEN
    uptick_flag: int = 1
    new_session_day: int = 1
    has_book_l2: int = 0
    ex_corp_event_id: int = 0
    pay_corp_event_id: int = 0
    currency_id: int = 0
    has_contra_depth_at_limit: int = 0
    allow_relist: int = 0
    low_px_i64: int = 0
    ssr_low_flags: int = 0


@dataclass
class AccountStateV3Py:
    cash_femto: int = 0
    receivable_femto: int = 0
    fees_femto: int = 0
    turnover_femto: int = 0
    nav_femto: int = 0
    realized_impact_femto: int = 0
    last_committed_avail_ts_ns: int = 0
    has_committed_avail_ts: int = 0
    next_philox_step_idx: int = 0
    cfg_rho_ow_step_q32: int = 0
    cfg_rho_refill_q32: int = 0
    cfg_ow_lambda_trans_q32: int = 0
    cfg_ow_lambda_perm_q32: int = 0
    cfg_world_seed: int = 0
    cfg_env_id: int = 0
    cfg_strict_depl_overflow: int = 0
    cfg_enforce_margin_and_bankruptcy: int = 0
    margin_mode: int = 0
    max_leverage_x: int = 0
    is_bankrupt: int = 0
    margin_call_active: int = 0
    cfg_ow_impact_mode: int = V15_OW_IMPACT_LEGACY_SQRT
    funding_pnl_femto: int = 0
    borrow_fees_femto: int = 0
    margin_interest_femto: int = 0
    div_cash_femto: int = 0
    realized_ruin_writeoff_femto: int = 0

    def clone(self) -> AccountStateV3Py:
        return AccountStateV3Py(
            cash_femto=self.cash_femto,
            receivable_femto=self.receivable_femto,
            fees_femto=self.fees_femto,
            turnover_femto=self.turnover_femto,
            nav_femto=self.nav_femto,
            realized_impact_femto=self.realized_impact_femto,
            last_committed_avail_ts_ns=self.last_committed_avail_ts_ns,
            has_committed_avail_ts=self.has_committed_avail_ts,
            next_philox_step_idx=self.next_philox_step_idx,
            cfg_rho_ow_step_q32=self.cfg_rho_ow_step_q32,
            cfg_rho_refill_q32=self.cfg_rho_refill_q32,
            cfg_ow_lambda_trans_q32=self.cfg_ow_lambda_trans_q32,
            cfg_ow_lambda_perm_q32=self.cfg_ow_lambda_perm_q32,
            cfg_world_seed=self.cfg_world_seed,
            cfg_env_id=self.cfg_env_id,
            cfg_strict_depl_overflow=self.cfg_strict_depl_overflow,
            cfg_enforce_margin_and_bankruptcy=self.cfg_enforce_margin_and_bankruptcy,
            margin_mode=self.margin_mode,
            max_leverage_x=self.max_leverage_x,
            is_bankrupt=self.is_bankrupt,
            margin_call_active=self.margin_call_active,
            cfg_ow_impact_mode=self.cfg_ow_impact_mode,
            funding_pnl_femto=self.funding_pnl_femto,
            borrow_fees_femto=self.borrow_fees_femto,
            margin_interest_femto=self.margin_interest_femto,
            div_cash_femto=self.div_cash_femto,
            realized_ruin_writeoff_femto=self.realized_ruin_writeoff_femto,
        )


@dataclass
class TradeOutputV3Py:
    exec_qty_micro: int = 0
    exec_px_i64: int = 0
    fee_femto: int = 0
    notional_femto: int = 0
    reason: int = V15_EXEC_NO_ORDER
    philox_w0: int = 0


@dataclass
class StepConfigV3Py:
    decision_ts_ns: int
    open_ts_ns: int
    close_ts_ns: int
    world_seed: int = 42
    env_id: int = 0
    step_idx: int = 0
    rho_ow_step_q32: int = LN2_Q32
    rho_refill_q32: int = 0
    ow_lambda_trans_q32: int = 0
    ow_lambda_perm_q32: int = 0
    strict_depl_overflow: int = 0
    enforce_margin_and_bankruptcy: int = 0
    margin_mode: int = 0
    max_leverage_x: int = 0
    ow_impact_mode: int = V15_OW_IMPACT_LEGACY_SQRT


WorldConfigV3Py = StepConfigV3Py


def cn_causal_fen_limits_checked_py(
    prev_close_px_i64: int, board_type: int
) -> tuple[bool, int, int]:
    """Checked exact CN price limits; returns `(False, 0, 0)` on `int64_t` overflow."""
    if not is_strict_int(prev_close_px_i64):
        raise TypeError(
            f"prev_close_px_i64 must be strict integer, got {type(prev_close_px_i64).__name__}"
        )
    if not is_strict_int(board_type):
        raise TypeError(f"board_type must be strict integer, got {type(board_type).__name__}")
    prev_px = int(prev_close_px_i64)
    btype = int(board_type)
    if prev_px <= 0 or btype == V15_CN_BOARD_IPO_UNLIMITED:
        return True, I64_MAX, 0
    pct = 10
    if btype in (V15_CN_BOARD_CHINEXT, V15_CN_BOARD_STAR):
        pct = 20
    elif btype == V15_CN_BOARD_ST:
        pct = 5
    fen_tick = 10_000_000
    den = 100 * fen_tick
    half = 50 * fen_tick
    up_fen = (prev_px * (100 + pct) + half) // den
    dn_fen = (prev_px * (100 - pct) + half) // den
    up_px = up_fen * fen_tick
    dn_px = dn_fen * fen_tick
    if up_px > I64_MAX or dn_px > I64_MAX:
        return False, 0, 0
    return True, up_px, dn_px


def cn_causal_fen_limits_py(prev_close_px_i64: int, board_type: int) -> tuple[int, int]:
    ok, up_px, dn_px = cn_causal_fen_limits_checked_py(prev_close_px_i64, board_type)
    if not ok:
        raise OverflowError(
            f"CN fen limit overflow for prev_close_px_i64={_fmt_int_diag(prev_close_px_i64)}, "
            f"board={_fmt_int_diag(board_type)}"
        )
    return up_px, dn_px


def cn_sellable_qty_micro_py(
    want_micro: int,
    held_sellable_micro: int,
    lot_micro: int,
    min_order_micro: int,
    odd_lot_exit: int,
) -> int:
    if want_micro <= 0 or held_sellable_micro <= 0:
        return 0
    lot = lot_micro if lot_micro > 0 else QTY_MICRO_SCALE
    min_lot = max(min_order_micro, lot)
    if odd_lot_exit == 0:
        best = min(held_sellable_micro, (want_micro // lot) * lot)
        return 0 if best < min_lot else best
    if want_micro >= held_sellable_micro:
        return held_sellable_micro
    best = (want_micro // lot) * lot
    if best < min_lot:
        best = 0
    odd = (held_sellable_micro % lot) if lot > QTY_MICRO_SCALE else 0
    if odd != 0 and want_micro >= odd:
        with_odd = odd + ((want_micro - odd) // lot) * lot
        if with_odd > best:
            best = with_odd
    return min(held_sellable_micro, best)


def _book_contra_depth_inside_band_py(
    bk: FlatBookL2Py,
    side: int,
    lower_px: int,
    upper_px: int,
    now_ts_ns: int,
    rho_refill_q32: int,
) -> tuple[bool, int]:
    depth = 0
    lvl_px = bk.ask_px_i64 if side == 1 else bk.bid_px_i64
    lvl_qty = bk.ask_qty_i64 if side == 1 else bk.bid_qty_i64
    for lv in range(BOOK_MAX_LEVELS):
        if lvl_px[lv] <= 0 or lvl_qty[lv] <= 0:
            continue
        # 9B-P1-7: Enforce full two-sided CN band [lower_px, upper_px] on BOTH asks and bids!
        if lvl_px[lv] < lower_px or lvl_px[lv] > upper_px:
            continue
        v_eff = book_peek_effective_level_py(
            bk, side, lvl_px[lv], lvl_qty[lv], now_ts_ns, rho_refill_q32
        )
        if v_eff > 0:
            ok, depth = checked_add_i64(depth, v_eff)
            if not ok:
                return False, 0
    return True, depth


def _apply_ow_impact_checked_py(
    cfg: StepConfigV3Py,
    bar: BarInputV3Py,
    desired: int,
    q_for_ow: int,
    prev_qty_micro: int,
    ow_trans_q32: int,
    ow_perm_q32: int,
) -> tuple[int, int, int, int]:
    if cfg.ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL:
        ow_trans_exec = ow_trans_q32
        if q_for_ow > 0 and bar.adv_micro > 0 and bar.sigma_q32 > 0:
            signed_q = q_for_ow if desired > 0 else -q_for_ow
            ok_nq, next_qty_micro = checked_add_i64(prev_qty_micro, signed_q)
            if not ok_nq:
                return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0

            # 1) Permanent impact: exact position-anchored monotone potential difference
            ok_p0, gp_prev = _signed_linear_ow_rne_u256_py(
                prev_qty_micro, bar.sigma_q32, cfg.ow_lambda_perm_q32, bar.adv_micro
            )
            ok_p1, gp_next = _signed_linear_ow_rne_u256_py(
                next_qty_micro, bar.sigma_q32, cfg.ow_lambda_perm_q32, bar.adv_micro
            )
            if not (ok_p0 and ok_p1):
                return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
            ok_dp, dp = checked_sub_i128(gp_next, gp_prev)
            if not ok_dp:
                return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
            ok_np2, dp_i64 = narrow_i128_to_i64(dp)
            if not ok_np2:
                return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
            ok_padd, np_val = checked_add_i64(ow_perm_q32, dp_i64)
            if not ok_padd:
                return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
            ow_perm_q32 = np_val

            # 2) Transient impact
            zero_decay = (cfg.rho_ow_step_q32 == 0) or (
                exp_neg_q32_py(cfg.rho_ow_step_q32) == Q32_ONE
            )
            if zero_decay:
                ok_t0, gt_prev = _signed_linear_ow_rne_u256_py(
                    prev_qty_micro, bar.sigma_q32, cfg.ow_lambda_trans_q32, bar.adv_micro
                )
                ok_t1, gt_next = _signed_linear_ow_rne_u256_py(
                    next_qty_micro, bar.sigma_q32, cfg.ow_lambda_trans_q32, bar.adv_micro
                )
                if not (ok_t0 and ok_t1):
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                ok_dt, dt = checked_sub_i128(gt_next, gt_prev)
                if not ok_dt:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                ok_nt2, dt_i64 = narrow_i128_to_i64(dt)
                if not ok_nt2:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                ok_tadd, nt_val = checked_add_i64(ow_trans_q32, dt_i64)
                if not ok_tadd:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                ow_trans_q32 = nt_val
                ow_trans_exec = ow_trans_q32
            else:
                ok_m3, u_fl, rem_t, _ = _mul3_div_u256_q32_py(
                    q_for_ow, bar.sigma_q32, cfg.ow_lambda_trans_q32, bar.adv_micro
                )
                if not ok_m3:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                u_cl = u_fl + (1 if rem_t != 0 else 0)
                if u_cl > I128_MAX:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                s_cl = u_cl if desired > 0 else -u_cl
                s_fl = u_fl if desired > 0 else -u_fl
                ok_te, ow_trans_exec = checked_add_i128(ow_trans_q32, s_cl)
                if not ok_te:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                same_dir = (ow_trans_q32 == 0) or ((ow_trans_q32 > 0) == (desired > 0))
                if same_dir:
                    ok_nt, next_t = checked_add_i128(ow_trans_q32, s_fl)
                    if not ok_nt:
                        return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                else:
                    abs_ot = abs(ow_trans_q32)
                    if u_cl <= abs_ot:
                        ok_nt, next_t = checked_add_i128(ow_trans_q32, s_cl)
                        if not ok_nt:
                            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                    else:
                        overshoot = u_fl - abs_ot if u_fl > abs_ot else 0
                        if overshoot > I128_MAX:
                            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                        next_t = overshoot if desired > 0 else -overshoot
                ok_ntn, nt_i64 = narrow_i128_to_i64(next_t)
                if not ok_ntn:
                    return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
                ow_trans_q32 = nt_i64

        ok_tot, tot_ow = checked_add_i128(ow_trans_exec, ow_perm_q32)
        if not ok_tot:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        ok_sh, shift_prod = checked_mul_i128(bar.open_px_i64, tot_ow)
        if not ok_sh:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        ok_sp, shift_px = _adverse_shr32_i128_py(shift_prod, desired)
        if not ok_sp:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        ok_cp, cand_px = checked_add_i128(bar.open_px_i64, shift_px)
        if not ok_cp or cand_px > I64_MAX:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        px_out = cand_px if cand_px > 1 else 1
        return V15_SIM_OK, ow_trans_q32, ow_perm_q32, px_out

    # Legacy mode 0 (V15_OW_IMPACT_LEGACY_SQRT): 100% frozen bit-exact baseline
    if q_for_ow > 0 and bar.adv_micro > 0 and bar.sigma_q32 > 0:
        sst, impact_q32 = isqrt_muldiv_u256_py(q_for_ow, 64, bar.adv_micro, round_nearest=False)
        if sst != V15_SIM_OK:
            return sst, ow_trans_q32, ow_perm_q32, 0
        ok_sig, prod_sig = checked_mul_u128(bar.sigma_q32, impact_q32)
        if not ok_sig:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        d_raw = round_ties_even_shr_u128(prod_sig, 32)
        if d_raw > I128_MAX:
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        s_d = d_raw if desired > 0 else -d_raw
        ok_dt, dt_prod = checked_mul_i128(s_d, cfg.ow_lambda_trans_q32)
        ok_dp, dp_prod = checked_mul_i128(s_d, cfg.ow_lambda_perm_q32)
        if not (ok_dt and ok_dp):
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        dt_imp = round_ties_even_shr_i128(dt_prod, 32)
        dp_imp = round_ties_even_shr_i128(dp_prod, 32)
        ok_n1, dt_i64 = narrow_i128_to_i64(dt_imp)
        ok_n2, dp_i64 = narrow_i128_to_i64(dp_imp)
        if not (ok_n1 and ok_n2):
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        ok_t, nt = checked_add_i64(ow_trans_q32, dt_i64)
        ok_p, np_val = checked_add_i64(ow_perm_q32, dp_i64)
        if not (ok_t and ok_p):
            return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
        ow_trans_q32 = nt
        ow_perm_q32 = np_val

    tot_ow = ow_trans_q32 + ow_perm_q32
    ok_sh, shift_prod = checked_mul_i128(bar.open_px_i64, tot_ow)
    if not ok_sh:
        return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
    shift_px = round_ties_even_shr_i128(shift_prod, 32)
    ok_cp, cand_px = checked_add_i128(bar.open_px_i64, shift_px)
    if not ok_cp or cand_px > I64_MAX:
        return V15_SIM_ARITH_OVERFLOW, ow_trans_q32, ow_perm_q32, 0
    px_out = cand_px if cand_px > 1 else 1
    return V15_SIM_OK, ow_trans_q32, ow_perm_q32, px_out


def _check_i64(val: int, label: str = "i64") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < I64_MIN or val > I64_MAX:
        raise OverflowError(f"{label} out of int64 range: {_fmt_int_diag(val)}")
    return val


def _check_u64(val: int, label: str = "u64") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > U64_MAX:
        raise OverflowError(f"{label} out of uint64 range: {_fmt_int_diag(val)}")
    return val


def _check_u32(val: int, label: str = "u32") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > U32_MASK:
        raise OverflowError(f"{label} out of uint32 range: {_fmt_int_diag(val)}")
    return val


def _check_u16(val: int, label: str = "u16") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 0xFFFF:
        raise OverflowError(f"{label} out of uint16 range: {_fmt_int_diag(val)}")
    return val


def _check_u8(val: int, label: str = "u8") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > 0xFF:
        raise OverflowError(f"{label} out of uint8 range: {_fmt_int_diag(val)}")
    return val


def _check_u8_flag(val: int | bool, label: str = "u8_flag") -> int:
    """4B-P1-2: Accept ONLY bool or int in strict {0, 1} domain across Python & C++20."""
    if isinstance(val, bool):
        return 1 if val else 0
    if not isinstance(val, int) or val not in (0, 1):
        raise ValueError(f"{label} must be in {{0, 1}}, got: {_fmt_int_diag(val)}")
    return val


def _check_i128(val: int, label: str = "i128") -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < I128_MIN or val > I128_MAX:
        raise OverflowError(f"{label} out of int128 range: {_fmt_int_diag(val)}")
    return val


def _validate_step_wire_ranges(
    cfg: StepConfigV3Py,
    prev_assets: Sequence[AssetStateV3Py],
    bars: Sequence[BarInputV3Py],
    prev_account: AccountStateV3Py,
    books: Sequence[FlatBookL2Py] | None,
) -> int:
    """P0-3 + 3B-P2-1: Validate ALL Python wire fields fit exact C ABI widths BEFORE packing."""
    try:
        _check_i64(cfg.decision_ts_ns, "cfg.decision_ts_ns")
        _check_i64(cfg.open_ts_ns, "cfg.open_ts_ns")
        _check_i64(cfg.close_ts_ns, "cfg.close_ts_ns")
        _check_u32(cfg.world_seed, "cfg.world_seed")
        _check_u32(cfg.env_id, "cfg.env_id")
        _check_u32(cfg.step_idx, "cfg.step_idx")
        _check_u32(len(prev_assets), "cfg.n_assets")
        _check_u64(cfg.rho_ow_step_q32, "cfg.rho_ow_step_q32")
        _check_u64(cfg.rho_refill_q32, "cfg.rho_refill_q32")
        _check_u64(cfg.ow_lambda_trans_q32, "cfg.ow_lambda_trans_q32")
        _check_u64(cfg.ow_lambda_perm_q32, "cfg.ow_lambda_perm_q32")
        _check_i128(prev_account.cash_femto, "acc.cash_femto")
        _check_i128(prev_account.receivable_femto, "acc.receivable_femto")
        _check_i128(prev_account.fees_femto, "acc.fees_femto")
        _check_i128(prev_account.turnover_femto, "acc.turnover_femto")
        _check_i128(prev_account.nav_femto, "acc.nav_femto")
        _check_i128(prev_account.realized_impact_femto, "acc.realized_impact_femto")
        _check_i64(prev_account.last_committed_avail_ts_ns, "acc.last_committed_avail_ts_ns")
        _check_u64(prev_account.next_philox_step_idx, "acc.next_philox_step_idx")
        _check_u64(prev_account.cfg_rho_ow_step_q32, "acc.cfg_rho_ow_step_q32")
        _check_u64(prev_account.cfg_rho_refill_q32, "acc.cfg_rho_refill_q32")
        _check_u64(prev_account.cfg_ow_lambda_trans_q32, "acc.cfg_ow_lambda_trans_q32")
        _check_u64(prev_account.cfg_ow_lambda_perm_q32, "acc.cfg_ow_lambda_perm_q32")
        _check_u32(prev_account.cfg_world_seed, "acc.cfg_world_seed")
        _check_u32(prev_account.cfg_env_id, "acc.cfg_env_id")
        _check_i128(prev_account.funding_pnl_femto, "acc.funding_pnl_femto")
        _check_i128(prev_account.borrow_fees_femto, "acc.borrow_fees_femto")
        _check_i128(prev_account.margin_interest_femto, "acc.margin_interest_femto")
        _check_i128(prev_account.div_cash_femto, "acc.div_cash_femto")
        _check_i128(prev_account.realized_ruin_writeoff_femto, "acc.realized_ruin_writeoff_femto")
    except OverflowError:
        return V15_SIM_ARITH_OVERFLOW

    try:
        _check_u8_flag(cfg.strict_depl_overflow, "cfg.strict_depl_overflow")
        _check_u8_flag(cfg.enforce_margin_and_bankruptcy, "cfg.enforce_margin_and_bankruptcy")
        if _check_u8(cfg.margin_mode, "cfg.margin_mode") > V15_MARGIN_CRYPTO_PERP:
            return V15_SIM_INVALID_ARGUMENT
        if _check_u8(cfg.max_leverage_x, "cfg.max_leverage_x") > 125:
            return V15_SIM_INVALID_ARGUMENT
        if _check_u8(cfg.ow_impact_mode, "cfg.ow_impact_mode") > V15_OW_IMPACT_LINEAR_GATHERAL:
            return V15_SIM_INVALID_ARGUMENT
        _check_u8_flag(prev_account.has_committed_avail_ts, "acc.has_committed_avail_ts")
        _check_u8_flag(prev_account.cfg_strict_depl_overflow, "acc.cfg_strict_depl_overflow")
        _check_u8_flag(
            prev_account.cfg_enforce_margin_and_bankruptcy,
            "acc.cfg_enforce_margin_and_bankruptcy",
        )
        if _check_u8(prev_account.margin_mode, "acc.margin_mode") > V15_MARGIN_CRYPTO_PERP:
            return V15_SIM_INVALID_ARGUMENT
        if _check_u8(prev_account.max_leverage_x, "acc.max_leverage_x") > 125:
            return V15_SIM_INVALID_ARGUMENT
        _check_u8_flag(prev_account.is_bankrupt, "acc.is_bankrupt")
        _check_u8_flag(prev_account.margin_call_active, "acc.margin_call_active")
        if (
            _check_u8(prev_account.cfg_ow_impact_mode, "acc.cfg_ow_impact_mode")
            > V15_OW_IMPACT_LINEAR_GATHERAL
        ):
            return V15_SIM_INVALID_ARGUMENT
    except (ValueError, OverflowError):
        return V15_SIM_INVALID_ARGUMENT

    seen_asset_uids: set[int] = set()
    for a in prev_assets:
        if (
            len(a.div_receivables) != DIV_RECEIVABLE_SLOTS
            or len(a.corp_event_history) != CORP_EVENT_HISTORY_SLOTS
        ):
            return V15_SIM_INVALID_ARGUMENT
        try:
            _check_u16(a.tradability_bits, "asset.tradability_bits")
            mid = _check_u8(a.market_id, "asset.market_id")
            btype = _check_u8(a.board_type, "asset.board_type")
            # 10B-P1-6 + 11B-P1-1: Enforce strict market_id in [1..3] & board_type in [0..4]!
            if (
                mid < V15_MARKET_US_EQ
                or mid > V15_MARKET_CRYPTO_24X7
                or btype > V15_CN_BOARD_IPO_UNLIMITED
            ):
                return V15_SIM_INVALID_ARGUMENT
            _check_u8(a.ssr_countdown, "asset.ssr_countdown")
            _check_u8_flag(a.odd_lot_exit, "asset.odd_lot_exit")
            _check_u8_flag(a.delisted_permanently, "asset.delisted_permanently")
            _check_u8_flag(a.mark_is_stale, "asset.mark_is_stale")
            if (
                isinstance(a.corp_event_history_count, bool)
                or not isinstance(a.corp_event_history_count, int)
                or not (0 <= a.corp_event_history_count <= CORP_EVENT_HISTORY_SLOTS)
            ):
                return V15_SIM_INVALID_ARGUMENT
        except (OverflowError, ValueError):
            return V15_SIM_INVALID_ARGUMENT
        try:
            uid = _check_i64(a.asset_uid, "asset.asset_uid")
            if uid in seen_asset_uids:
                return V15_SIM_INVALID_ARGUMENT
            seen_asset_uids.add(uid)
            _check_i64(a.qty_micro, "asset.qty_micro")
            _check_i64(a.locked_buy_qty_micro, "asset.locked_buy_qty_micro")
            _check_i64(a.sellable_start_micro, "asset.sellable_start_micro")
            _check_i64(a.ow_trans_q32, "asset.ow_trans_q32")
            _check_i64(a.ow_perm_q32, "asset.ow_perm_q32")
            _check_i64(a.lot_size_micro, "asset.lot_size_micro")
            _check_i64(a.min_order_micro, "asset.min_order_micro")
            _check_i64(a.last_valid_mark_px_i64, "asset.last_valid_mark_px_i64")
            _check_u64(a.listing_epoch_id, "asset.listing_epoch_id")
            _check_u64(a.settled_range_lo, "asset.settled_range_lo")
            _check_u64(a.settled_range_hi, "asset.settled_range_hi")
            _check_u32(a.settled_range_ccy, "asset.settled_range_ccy")
            for s in a.div_receivables:
                _check_u64(s.corp_event_id, "div_slot.corp_event_id")
                _check_i64(s.ex_qty_micro, "div_slot.ex_qty_micro")
                _check_i64(s.per_share_px_i64, "div_slot.per_share_px_i64")
                _check_i128(s.amount_femto, "div_slot.amount_femto")
                _check_u32(s.currency_id, "div_slot.currency_id")
                try:
                    _check_u8_flag(s.settled, "div_slot.settled")
                except ValueError:
                    return V15_SIM_INVALID_ARGUMENT
            for j in range(a.corp_event_history_count):
                rec = a.corp_event_history[j]
                _check_u64(rec.corp_event_id, "corp_hist.corp_event_id")
                _check_u32(rec.currency_id, "corp_hist.currency_id")
                try:
                    _check_u8(rec.kind_flags, "corp_hist.kind_flags")
                except OverflowError:
                    return V15_SIM_INVALID_ARGUMENT
        except OverflowError:
            return V15_SIM_ARITH_OVERFLOW

    for b in bars:
        try:
            _check_u16(b.bar_tradability_bits, "bar.bar_tradability_bits")
            _check_u8_flag(b.uptick_flag, "bar.uptick_flag")
            _check_u8_flag(b.new_session_day, "bar.new_session_day")
            _check_u8_flag(b.has_book_l2, "bar.has_book_l2")
            _check_u8_flag(b.has_contra_depth_at_limit, "bar.has_contra_depth_at_limit")
            _check_u8_flag(b.allow_relist, "bar.allow_relist")
            if _check_u8(b.ssr_low_flags, "bar.ssr_low_flags") > 2:
                return V15_SIM_INVALID_ARGUMENT
        except (OverflowError, ValueError):
            return V15_SIM_INVALID_ARGUMENT
        try:
            _check_i64(b.prev_close_px_i64, "bar.prev_close_px_i64")
            _check_i64(b.low_px_i64, "bar.low_px_i64")
            _check_i64(b.open_px_i64, "bar.open_px_i64")
            _check_i64(b.close_px_i64, "bar.close_px_i64")
            _check_i64(b.adv_micro, "bar.adv_micro")
            _check_i64(b.sigma_q32, "bar.sigma_q32")
            _check_i64(b.dividend_px_i64, "bar.dividend_px_i64")
            _check_i64(b.pay_dividend_px_i64, "bar.pay_dividend_px_i64")
            _check_i64(b.delist_recovery_px_i64, "bar.delist_recovery_px_i64")
            _check_i64(b.borrow_rate_ppb, "bar.borrow_rate_ppb")
            _check_i64(b.funding_rate_ppb, "bar.funding_rate_ppb")
            _check_i64(b.buy_tax_ppb, "bar.buy_tax_ppb")
            _check_i64(b.sell_tax_ppb, "bar.sell_tax_ppb")
            _check_i64(b.commission_ppb, "bar.commission_ppb")
            _check_i64(b.target_delta_qty_micro, "bar.target_delta_qty_micro")
            _check_i64(b.max_part_qty_micro, "bar.max_part_qty_micro")
            _check_u64(b.ex_corp_event_id, "bar.ex_corp_event_id")
            _check_u64(b.pay_corp_event_id, "bar.pay_corp_event_id")
            _check_u32(b.currency_id, "bar.currency_id")
        except OverflowError:
            return V15_SIM_ARITH_OVERFLOW

    if books is not None:
        for bk in books:
            bk_st = _validate_book_wire_ranges_py(bk)
            if bk_st != V15_SIM_OK:
                return bk_st

    return V15_SIM_OK


def _splitmix64_mix_py(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & U64_MAX
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & U64_MAX
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & U64_MAX
    return (z ^ (z >> 31)) & U64_MAX


def _make_auto_corp_event_id_py(open_ts_ns: int, dividend_px_i64: int, currency_id: int) -> int:
    """P0-4: Exact Python mirror of C++20 `make_auto_corp_event_id` (utc_day + div + ccy)."""
    utc_day = open_ts_ns // 86_400_000_000_000
    h = _splitmix64_mix_py((utc_day & U64_MAX) ^ 0x5631354558444956)
    h = _splitmix64_mix_py(h ^ (dividend_px_i64 & U64_MAX))
    h = _splitmix64_mix_py(h ^ (currency_id & U32_MASK))
    return 1 if h == 0 else h


def _in_settled_range_py(asset: AssetStateV3Py, ev_id: int, ccy: int) -> bool:
    return (
        asset.settled_range_lo != 0
        and asset.settled_range_ccy == ccy
        and asset.settled_range_lo <= ev_id <= asset.settled_range_hi
    )


def _asset_has_pending_dividend_py(asset: AssetStateV3Py) -> bool:
    return any(s.corp_event_id != 0 and s.settled == 0 for s in asset.div_receivables)


def _asset_has_pending_dividend_id_py(asset: AssetStateV3Py, ev_id: int, ccy: int) -> bool:
    return any(
        s.corp_event_id == ev_id and s.currency_id == ccy and s.settled == 0
        for s in asset.div_receivables
    )


def _corp_event_record_is_settled_py(asset: AssetStateV3Py, rec: CorpEventRecordPy) -> bool:
    if rec.corp_event_id == 0:
        return True
    if _asset_has_pending_dividend_id_py(asset, rec.corp_event_id, rec.currency_id):
        return False
    settled_flags = CORP_EV_FLAG_PAY_SETTLED | CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_EX_FLAT
    return (rec.kind_flags & settled_flags) != 0


def _find_corp_event_py(asset: AssetStateV3Py, ev_id: int, ccy: int) -> CorpEventRecordPy | None:
    cnt = min(asset.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS)
    for j in range(cnt):
        rec = asset.corp_event_history[j]
        if rec.corp_event_id == ev_id and rec.currency_id == ccy:
            return rec
    return None


def _cascade_absorb_settled_range_py(asset: AssetStateV3Py) -> None:
    if asset.settled_range_lo == 0:
        return
    progressed = True
    while progressed:
        progressed = False
        j = 0
        while j < asset.corp_event_history_count:
            cand = asset.corp_event_history[j]
            if (
                not _corp_event_record_is_settled_py(asset, cand)
                or cand.corp_event_id == 0
                or cand.currency_id != asset.settled_range_ccy
            ):
                j += 1
                continue
            inside = asset.settled_range_lo <= cand.corp_event_id <= asset.settled_range_hi
            adj_hi = (
                asset.settled_range_hi < U64_MAX
                and cand.corp_event_id == asset.settled_range_hi + 1
            )
            adj_lo = asset.settled_range_lo > 1 and cand.corp_event_id == asset.settled_range_lo - 1
            if not (inside or adj_hi or adj_lo):
                j += 1
                continue
            if adj_hi:
                asset.settled_range_hi = cand.corp_event_id
            elif adj_lo:
                asset.settled_range_lo = cand.corp_event_id
            for m in range(j + 1, asset.corp_event_history_count):
                asset.corp_event_history[m - 1] = asset.corp_event_history[m]
            asset.corp_event_history_count -= 1
            asset.corp_event_history[asset.corp_event_history_count] = CorpEventRecordPy()
            progressed = True


def _try_absorb_incoming_settled_event_py(asset: AssetStateV3Py, ev_id: int, ccy: int) -> bool:
    if ev_id == 0 or asset.settled_range_lo == 0 or ccy != asset.settled_range_ccy:
        return False
    inside = asset.settled_range_lo <= ev_id <= asset.settled_range_hi
    adj_hi = asset.settled_range_hi < U64_MAX and ev_id == asset.settled_range_hi + 1
    adj_lo = asset.settled_range_lo > 1 and ev_id == asset.settled_range_lo - 1
    if not (inside or adj_hi or adj_lo):
        return False
    if adj_hi:
        asset.settled_range_hi = ev_id
    elif adj_lo:
        asset.settled_range_lo = ev_id
    _cascade_absorb_settled_range_py(asset)
    return True


def _find_or_insert_corp_event_py(
    asset: AssetStateV3Py, ev_id: int, ccy: int
) -> tuple[int, CorpEventRecordPy | None]:
    rec = _find_corp_event_py(asset, ev_id, ccy)
    if rec is not None:
        return V15_SIM_OK, rec
    # 3B-P1-2: Compact ONLY exact contiguous settled IDs into closed range [lo, hi] for ccy,
    # cascade-absorbing all newly contiguous resident entries (NEVER covering unseen gaps!).
    if asset.corp_event_history_count >= CORP_EVENT_HISTORY_SLOTS:
        if asset.settled_range_lo == 0:
            victim = -1
            for j in range(CORP_EVENT_HISTORY_SLOTS):
                cand = asset.corp_event_history[j]
                if not _corp_event_record_is_settled_py(asset, cand) or cand.corp_event_id == 0:
                    continue
                if (
                    victim < 0
                    or cand.corp_event_id < asset.corp_event_history[victim].corp_event_id
                ):
                    victim = j
            if victim < 0:
                return V15_SIM_DEPL_TABLE_OVERFLOW, None
            v_rec = asset.corp_event_history[victim]
            asset.settled_range_lo = v_rec.corp_event_id
            asset.settled_range_hi = v_rec.corp_event_id
            asset.settled_range_ccy = v_rec.currency_id
            for j in range(victim + 1, CORP_EVENT_HISTORY_SLOTS):
                asset.corp_event_history[j - 1] = asset.corp_event_history[j]
            asset.corp_event_history[CORP_EVENT_HISTORY_SLOTS - 1] = CorpEventRecordPy()
            asset.corp_event_history_count = CORP_EVENT_HISTORY_SLOTS - 1
            _cascade_absorb_settled_range_py(asset)
        else:
            _cascade_absorb_settled_range_py(asset)
            if asset.corp_event_history_count >= CORP_EVENT_HISTORY_SLOTS:
                return V15_SIM_DEPL_TABLE_OVERFLOW, None
    rec = asset.corp_event_history[asset.corp_event_history_count]
    rec.corp_event_id = ev_id
    rec.currency_id = ccy
    rec.kind_flags = 0
    asset.corp_event_history_count += 1
    return V15_SIM_OK, rec


def _process_pay_dividend_py(
    asset: AssetStateV3Py,
    bar: BarInputV3Py,
    receivable_femto: int,
    cash_femto: int,
) -> tuple[int, int, int]:
    if bar.pay_dividend_px_i64 <= 0 and bar.pay_corp_event_id == 0:
        return V15_SIM_OK, receivable_femto, cash_femto
    if bar.pay_corp_event_id == 0:
        if _asset_has_pending_dividend_py(asset):
            return V15_SIM_INVALID_ARGUMENT, receivable_femto, cash_femto
        return V15_SIM_OK, receivable_femto, cash_femto
    ccy = bar.currency_id & U32_MASK
    pay_ev = bar.pay_corp_event_id & U64_MAX
    # Check active pending receivables FIRST so delayed settlement succeeds cleanly!
    for k in range(DIV_RECEIVABLE_SLOTS):
        slot = asset.div_receivables[k]
        if (
            slot.corp_event_id == 0
            or slot.settled != 0
            or slot.currency_id != ccy
            or slot.corp_event_id != pay_ev
        ):
            continue
        if bar.pay_dividend_px_i64 > 0 and slot.per_share_px_i64 != bar.pay_dividend_px_i64:
            return V15_SIM_INVALID_ARGUMENT, receivable_femto, cash_femto
        rec: CorpEventRecordPy | None = None
        if not _in_settled_range_py(asset, slot.corp_event_id, slot.currency_id):
            hst, rec = _find_or_insert_corp_event_py(asset, slot.corp_event_id, slot.currency_id)
            if hst != V15_SIM_OK or rec is None:
                return hst, receivable_femto, cash_femto
        else:
            rec = _find_corp_event_py(asset, slot.corp_event_id, slot.currency_id)
        settle = slot.amount_femto
        if settle > 0:
            if settle > receivable_femto:
                return V15_SIM_ARITH_OVERFLOW, receivable_femto, cash_femto
            ok1, receivable_femto = checked_sub_i128(receivable_femto, settle)
            ok2, cash_femto = checked_add_i128(cash_femto, settle)
            if not (ok1 and ok2):
                return V15_SIM_ARITH_OVERFLOW, receivable_femto, cash_femto
        if rec is not None:
            rec.kind_flags |= CORP_EV_FLAG_PAY_SETTLED
        settled_id = slot.corp_event_id
        settled_ccy = slot.currency_id
        asset.div_receivables[k] = DividendReceivableSlotPy()
        if rec is None:
            _try_absorb_incoming_settled_event_py(asset, settled_id, settled_ccy)
        else:
            _cascade_absorb_settled_range_py(asset)
        return V15_SIM_OK, receivable_femto, cash_femto
    if _in_settled_range_py(asset, pay_ev, ccy):
        return V15_SIM_OK, receivable_femto, cash_femto
    hist = _find_corp_event_py(asset, pay_ev, ccy)
    if hist is not None and (hist.kind_flags & CORP_EV_FLAG_PAY_SETTLED) != 0:
        return V15_SIM_OK, receivable_femto, cash_femto
    return V15_SIM_OK, receivable_femto, cash_femto


def _process_ex_dividend_py(
    asset: AssetStateV3Py,
    bar: BarInputV3Py,
    open_ts_ns: int,
    receivable_femto: int,
    cash_femto: int,
    immediate_same_bar_pay: bool = False,
) -> tuple[int, int, int, bool, bool]:
    if bar.dividend_px_i64 <= 0:
        return V15_SIM_OK, receivable_femto, cash_femto, False, False
    ccy = bar.currency_id & U32_MASK
    ev_id = bar.ex_corp_event_id & U64_MAX
    ex_flags = CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_EX_FLAT
    if ev_id == 0:
        auto_id = _make_auto_corp_event_id_py(open_ts_ns, bar.dividend_px_i64, ccy)
        if _in_settled_range_py(asset, auto_id, ccy) or _asset_has_pending_dividend_id_py(
            asset, auto_id, ccy
        ):
            return V15_SIM_OK, receivable_femto, cash_femto, False, False
        auto_existing = _find_corp_event_py(asset, auto_id, ccy)
        if auto_existing is not None and (auto_existing.kind_flags & ex_flags) != 0:
            return V15_SIM_OK, receivable_femto, cash_femto, False, False
        if (
            asset.qty_micro < 0
            or _asset_has_pending_dividend_py(asset)
            or asset.corp_event_history_count > 0
            or asset.settled_range_lo != 0
        ):
            return V15_SIM_INVALID_ARGUMENT, receivable_femto, cash_femto, False, False
        ev_id = auto_id
    if _in_settled_range_py(asset, ev_id, ccy) or _asset_has_pending_dividend_id_py(
        asset, ev_id, ccy
    ):
        return V15_SIM_OK, receivable_femto, cash_femto, False, False
    existing = _find_corp_event_py(asset, ev_id, ccy)
    if existing is not None and (existing.kind_flags & ex_flags) != 0:
        return V15_SIM_OK, receivable_femto, cash_femto, False, False

    # P0-4(a) + 3B-P1-2: ALWAYS record flat ex-date event_id (keyed OR auto-ID!), absorbing
    # directly into contiguous settled_range + cascade-absorbing resident entries when adjacent!
    if asset.qty_micro == 0:
        if _try_absorb_incoming_settled_event_py(asset, ev_id, ccy):
            return V15_SIM_OK, receivable_femto, cash_femto, True, False
        hst, rec = _find_or_insert_corp_event_py(asset, ev_id, ccy)
        if hst != V15_SIM_OK or rec is None:
            return hst, receivable_femto, cash_femto, False, False
        rec.kind_flags |= CORP_EV_FLAG_EX_FLAT | CORP_EV_FLAG_PAY_SETTLED
        _cascade_absorb_settled_range_py(asset)
        return V15_SIM_OK, receivable_femto, cash_femto, True, False

    div_femto = asset.qty_micro * bar.dividend_px_i64
    if asset.qty_micro > 0:
        # 3B-P1-2: Same-bar immediate ex+pay credits cash directly (ZERO transient receivable add!)
        # and absorbs straight into contiguous settled_range + cascade-absorbs resident entries.
        if immediate_same_bar_pay:
            if bar.pay_dividend_px_i64 > 0 and bar.pay_dividend_px_i64 != bar.dividend_px_i64:
                return V15_SIM_INVALID_ARGUMENT, receivable_femto, cash_femto, False, False
            ok_c, next_cash = checked_add_i128(cash_femto, div_femto)
            if not ok_c:
                return V15_SIM_ARITH_OVERFLOW, receivable_femto, cash_femto, False, False
            if _try_absorb_incoming_settled_event_py(asset, ev_id, ccy):
                return V15_SIM_OK, receivable_femto, next_cash, True, True
            hst, rec = _find_or_insert_corp_event_py(asset, ev_id, ccy)
            if hst != V15_SIM_OK or rec is None:
                return hst, receivable_femto, cash_femto, False, False
            rec.kind_flags |= CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_PAY_SETTLED
            _cascade_absorb_settled_range_py(asset)
            return V15_SIM_OK, receivable_femto, next_cash, True, True
        free_slot = -1
        for k in range(DIV_RECEIVABLE_SLOTS):
            slot = asset.div_receivables[k]
            if slot.corp_event_id == ev_id and slot.currency_id == ccy:
                return V15_SIM_OK, receivable_femto, cash_femto, False, False
            if free_slot < 0 and slot.corp_event_id == 0:
                free_slot = k
        if free_slot < 0:
            return V15_SIM_DEPL_TABLE_OVERFLOW, receivable_femto, cash_femto, False, False
        hst, rec = _find_or_insert_corp_event_py(asset, ev_id, ccy)
        if hst != V15_SIM_OK or rec is None:
            return hst, receivable_femto, cash_femto, False, False
        ok, receivable_femto = checked_add_i128(receivable_femto, div_femto)
        if not ok:
            return V15_SIM_ARITH_OVERFLOW, receivable_femto, cash_femto, False, False
        asset.div_receivables[free_slot] = DividendReceivableSlotPy(
            corp_event_id=ev_id,
            ex_qty_micro=asset.qty_micro,
            per_share_px_i64=bar.dividend_px_i64,
            amount_femto=div_femto,
            currency_id=ccy,
            settled=0,
        )
        rec.kind_flags |= CORP_EV_FLAG_EX_LONG
        return V15_SIM_OK, receivable_femto, cash_femto, True, False

    ok, next_cash = checked_add_i128(cash_femto, div_femto)
    if not ok:
        return V15_SIM_ARITH_OVERFLOW, receivable_femto, cash_femto, False, False
    if _try_absorb_incoming_settled_event_py(asset, ev_id, ccy):
        return V15_SIM_OK, receivable_femto, next_cash, True, False
    hst, rec = _find_or_insert_corp_event_py(asset, ev_id, ccy)
    if hst != V15_SIM_OK or rec is None:
        return hst, receivable_femto, cash_femto, False, False
    rec.kind_flags |= CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_PAY_SETTLED
    _cascade_absorb_settled_range_py(asset)
    return V15_SIM_OK, receivable_femto, next_cash, True, False


def _checked_add_u128_py(a: int, b: int) -> tuple[bool, int]:
    s = a + b
    if s < 0 or s > U128_MAX:
        return False, 0
    return True, s


def _resolve_asset_margin_mode_py(port_mode: int, market_id: int) -> int:
    if port_mode != V15_MARGIN_AUTO:
        return port_mode
    if market_id == V15_MARKET_CN_A:
        return V15_MARGIN_CASH
    if market_id == V15_MARKET_US_EQ:
        return V15_MARGIN_REG_T
    if market_id == V15_MARKET_CRYPTO_24X7:
        return V15_MARGIN_CRYPTO_PERP
    return V15_MARGIN_CASH


def _resolve_max_leverage_py(mode: int, cfg_max_lev: int) -> int:
    if mode == V15_MARGIN_CASH:
        return 1
    if cfg_max_lev > 0:
        return cfg_max_lev
    if mode == V15_MARGIN_REG_T:
        return 2
    if mode == V15_MARGIN_PORTFOLIO:
        return 6
    if mode == V15_MARGIN_CRYPTO_PERP:
        return 10
    return 1


def _crypto_mmr_ppb_py(gross_femto: int) -> int:
    if gross_femto <= 50_000 * FEMTO_SCALE:
        return 4_000_000
    if gross_femto <= 250_000 * FEMTO_SCALE:
        return 5_000_000
    if gross_femto <= 1_000_000 * FEMTO_SCALE:
        return 10_000_000
    if gross_femto <= 5_000_000 * FEMTO_SCALE:
        return 25_000_000
    return 50_000_000


def _ceil_div_int(num: int, den: int) -> int:
    q, r = divmod(num, den)
    return q + (1 if r != 0 else 0)


def _compute_bucket_init_req_py(
    mode: int, cfg_max_lev: int, long_n: int, short_n: int
) -> tuple[bool, int]:
    ok_g, gross = _checked_add_u128_py(long_n, short_n)
    if not ok_g:
        return False, 0
    if gross == 0:
        return True, 0
    max_lev = _resolve_max_leverage_py(mode, cfg_max_lev)
    if mode == V15_MARGIN_CASH:
        return True, gross
    lev_req = _ceil_div_int(gross, max_lev)
    if mode == V15_MARGIN_PORTFOLIO:
        net = abs(long_n - short_n)
        hedged = min(long_n, short_n)
        t1 = net * 15
        t2 = hedged * 10
        if t1 > U128_MAX or t2 > U128_MAX:
            return False, 0
        ok_n, num = _checked_add_u128_py(t1, t2)
        if not ok_n:
            return False, 0
        pm_req = _ceil_div_int(num, 100)
        return True, max(pm_req, lev_req)
    return True, lev_req


def _compute_bucket_maint_req_py(mode: int, long_n: int, short_n: int) -> tuple[bool, int]:
    ok_g, gross = _checked_add_u128_py(long_n, short_n)
    if not ok_g:
        return False, 0
    if gross == 0 or mode == V15_MARGIN_CASH:
        return True, 0
    if mode == V15_MARGIN_REG_T:
        t1 = long_n * 25
        t2 = short_n * 30
        if t1 > U128_MAX or t2 > U128_MAX:
            return False, 0
        ok_n, num = _checked_add_u128_py(t1, t2)
        if not ok_n:
            return False, 0
        return True, num // 100
    if mode == V15_MARGIN_PORTFOLIO:
        net = abs(long_n - short_n)
        hedged = min(long_n, short_n)
        t1 = net * 15
        t2 = hedged * 10
        if t1 > U128_MAX or t2 > U128_MAX:
            return False, 0
        ok_n, num = _checked_add_u128_py(t1, t2)
        if not ok_n:
            return False, 0
        return True, num // 100
    if mode == V15_MARGIN_CRYPTO_PERP:
        return mul_div_u128_ppb(gross, _crypto_mmr_ppb_py(gross))
    return True, 0


def _compute_portfolio_margin_reqs_py(
    eff_mode: int, eff_max_lev: int, long_by_mkt: list[int], short_by_mkt: list[int]
) -> tuple[bool, int, int]:
    init_tot = 0
    maint_tot = 0
    for m in (V15_MARKET_US_EQ, V15_MARKET_CN_A, V15_MARKET_CRYPTO_24X7):
        amode = _resolve_asset_margin_mode_py(eff_mode, m)
        ok_i, bi = _compute_bucket_init_req_py(amode, eff_max_lev, long_by_mkt[m], short_by_mkt[m])
        ok_m, bm = _compute_bucket_maint_req_py(amode, long_by_mkt[m], short_by_mkt[m])
        if not (ok_i and ok_m):
            return False, 0, 0
        ok_ai, init_tot = _checked_add_u128_py(init_tot, bi)
        ok_am, maint_tot = _checked_add_u128_py(maint_tot, bm)
        if not (ok_ai and ok_am):
            return False, 0, 0
    return True, init_tot, maint_tot


def _is_strictly_risk_reducing_py(q_old: int, delta: int) -> bool:
    if delta == 0:
        return True
    q_new = q_old + delta
    return (q_old > 0 and delta < 0 and q_new >= 0) or (q_old < 0 and delta > 0 and q_new <= 0)


def _simulate_fill_px_py(
    cfg: StepConfigV3Py,
    bar: BarInputV3Py,
    desired: int,
    prev_qty_micro: int,
    ow_trans_q32: int,
    ow_perm_q32: int,
    bk_obj: FlatBookL2Py | None,
    bar_has_book_l2: bool,
    cn_has_band: bool,
    cn_lower_px: int,
    cn_upper_px: int,
    mutate_state: bool,
) -> tuple[int, int, int, int]:
    """Return `(status, exec_px, next_ow_trans, next_ow_perm)` mirroring C++."""
    local_ow_t = ow_trans_q32
    local_ow_p = ow_perm_q32
    use_bk: FlatBookL2Py | None = None
    if bk_obj is not None and bar_has_book_l2:
        use_bk = bk_obj if mutate_state else bk_obj.clone()

    exec_px = bar.open_px_i64
    q_for_ow = abs(desired)

    if use_bk is not None:
        bk = use_bk
        side = 1 if desired > 0 else 0
        lvl_px = bk.ask_px_i64 if side == 1 else bk.bid_px_i64
        lvl_qty = bk.ask_qty_i64 if side == 1 else bk.bid_qty_i64
        rem_q = q_for_ow
        weighted_px_sum = 0
        filled_from_book = 0

        for lv in range(BOOK_MAX_LEVELS):
            if rem_q <= 0:
                break
            if lvl_px[lv] <= 0 or lvl_qty[lv] <= 0:
                continue
            if cn_has_band and (lvl_px[lv] < cn_lower_px or lvl_px[lv] > cn_upper_px):
                continue
            qst, v_eff, _ = book_query_and_deplete_level_py(
                bk,
                side,
                lvl_px[lv],
                lvl_qty[lv],
                cfg.open_ts_ns,
                cfg.rho_refill_q32,
                0,
                bool(cfg.strict_depl_overflow),
            )
            if qst != V15_SIM_OK:
                return qst, 0, ow_trans_q32, ow_perm_q32
            if v_eff <= 0:
                continue
            take = min(rem_q, v_eff)
            dst, _, _ = book_query_and_deplete_level_py(
                bk,
                side,
                lvl_px[lv],
                lvl_qty[lv],
                cfg.open_ts_ns,
                cfg.rho_refill_q32,
                take,
                bool(cfg.strict_depl_overflow),
            )
            if dst != V15_SIM_OK:
                return dst, 0, ow_trans_q32, ow_perm_q32
            ok_w, weighted_px_sum = checked_add_i128(weighted_px_sum, take * lvl_px[lv])
            ok_f, filled_from_book = checked_add_i64(filled_from_book, take)
            if not (ok_w and ok_f):
                return V15_SIM_ARITH_OVERFLOW, 0, ow_trans_q32, ow_perm_q32
            rem_q -= take

        q_for_ow = rem_q
        if rem_q > 0:
            ov_prev_qty = prev_qty_micro
            if filled_from_book > 0:
                signed_bk = filled_from_book if desired > 0 else -filled_from_book
                ok_ovq, ov_prev_qty = checked_add_i64(prev_qty_micro, signed_bk)
                if not ok_ovq:
                    return V15_SIM_ARITH_OVERFLOW, 0, ow_trans_q32, ow_perm_q32
            ow_st, local_ow_t, local_ow_p, ov_px = _apply_ow_impact_checked_py(
                cfg, bar, desired, rem_q, ov_prev_qty, local_ow_t, local_ow_p
            )
            if ow_st != V15_SIM_OK:
                return ow_st, 0, ow_trans_q32, ow_perm_q32
            if cn_has_band:
                if ov_px > cn_upper_px:
                    ov_px = cn_upper_px
                elif ov_px < cn_lower_px:
                    ov_px = cn_lower_px
            bk.ow_trans_q32 = local_ow_t
            bk.ow_perm_q32 = local_ow_p
            ok_w, weighted_px_sum = checked_add_i128(weighted_px_sum, rem_q * ov_px)
            ok_f, filled_from_book = checked_add_i64(filled_from_book, rem_q)
            if not (ok_w and ok_f):
                return V15_SIM_ARITH_OVERFLOW, 0, ow_trans_q32, ow_perm_q32
        if filled_from_book > 0:
            ok_avg, avg_px = round_ties_even_div_i128(weighted_px_sum, filled_from_book)
            if not ok_avg or avg_px > I64_MAX:
                return V15_SIM_ARITH_OVERFLOW, 0, ow_trans_q32, ow_perm_q32
            exec_px = avg_px if avg_px > 1 else 1
    else:
        ow_st, local_ow_t, local_ow_p, exec_px = _apply_ow_impact_checked_py(
            cfg, bar, desired, q_for_ow, prev_qty_micro, local_ow_t, local_ow_p
        )
        if ow_st != V15_SIM_OK:
            return ow_st, 0, ow_trans_q32, ow_perm_q32
        if cn_has_band:
            if exec_px > cn_upper_px:
                exec_px = cn_upper_px
            elif exec_px < cn_lower_px:
                exec_px = cn_lower_px

    if mutate_state:
        return V15_SIM_OK, exec_px, local_ow_t, local_ow_p
    return V15_SIM_OK, exec_px, ow_trans_q32, ow_perm_q32


def _eval_buying_power_cand_py(
    cfg: StepConfigV3Py,
    asset: AssetStateV3Py,
    bar: BarInputV3Py,
    bk_obj: FlatBookL2Py | None,
    bh_l2: bool,
    cn_has_band: bool,
    cn_lower_px: int,
    cn_upper_px: int,
    asset_mode: int,
    eff_margin_mode: int,
    eff_max_lev: int,
    cash_femto: int,
    receivable_femto: int,
    other_mtm: int,
    other_long: list[int],
    other_short: list[int],
    cand_delta: int,
    strict_ovf: bool,
) -> tuple[int, bool]:
    if cand_delta == 0 or _is_strictly_risk_reducing_py(asset.qty_micro, cand_delta):
        return V15_SIM_OK, True
    ok_cq, cand_q = checked_add_i64(asset.qty_micro, cand_delta)
    if not ok_cq:
        return (V15_SIM_ARITH_OVERFLOW, False) if strict_ovf else (V15_SIM_OK, False)
    if asset_mode == V15_MARGIN_CASH and cand_q < 0:
        return V15_SIM_OK, False
    pst, c_px, _, _ = _simulate_fill_px_py(
        cfg,
        bar,
        cand_delta,
        asset.qty_micro,
        asset.ow_trans_q32,
        asset.ow_perm_q32,
        bk_obj,
        bh_l2,
        cn_has_band,
        cn_lower_px,
        cn_upper_px,
        False,
    )
    if pst != V15_SIM_OK:
        return (pst, False) if strict_ovf else (V15_SIM_OK, False)
    c_notional = cand_delta * c_px
    c_abs_not = abs(c_notional)
    stax = bar.buy_tax_ppb if cand_delta > 0 else bar.sell_tax_ppb
    ok_fr, fr_ppb = checked_add_i64(bar.commission_ppb, stax)
    if not ok_fr:
        return V15_SIM_INVALID_ARGUMENT, False
    ok_cf, c_fee = mul_div_u128_ppb(c_abs_not, fr_ppb)
    if not ok_cf or c_fee > I128_MAX:
        return (V15_SIM_ARITH_OVERFLOW, False) if strict_ovf else (V15_SIM_OK, False)
    ok_c1, c_cash = checked_sub_i128(cash_femto, c_notional)
    ok_c2, c_cash = checked_sub_i128(c_cash, c_fee)
    if not (ok_c1 and ok_c2):
        return (V15_SIM_ARITH_OVERFLOW, False) if strict_ovf else (V15_SIM_OK, False)
    c_pos_val = cand_q * bar.open_px_i64
    ok_e1, c_eq = checked_add_i128(c_cash, receivable_femto)
    ok_e2, c_eq = checked_add_i128(c_eq, other_mtm)
    ok_e3, c_eq = checked_add_i128(c_eq, c_pos_val)
    if not (ok_e1 and ok_e2 and ok_e3):
        return (V15_SIM_ARITH_OVERFLOW, False) if strict_ovf else (V15_SIM_OK, False)
    if c_eq <= 0:
        return V15_SIM_OK, False
    if asset_mode == V15_MARGIN_CASH:
        return V15_SIM_OK, c_cash >= 0
    tot_long = list(other_long)
    tot_short = list(other_short)
    apv = abs(c_pos_val)
    if cand_q > 0:
        ok_tl, tot_long[asset.market_id] = _checked_add_u128_py(tot_long[asset.market_id], apv)
        if not ok_tl:
            return V15_SIM_OK, False
    elif cand_q < 0:
        ok_ts, tot_short[asset.market_id] = _checked_add_u128_py(tot_short[asset.market_id], apv)
        if not ok_ts:
            return V15_SIM_OK, False
    ok_mr, init_req, _ = _compute_portfolio_margin_reqs_py(
        eff_margin_mode, eff_max_lev, tot_long, tot_short
    )
    if not ok_mr:
        return V15_SIM_OK, False
    return V15_SIM_OK, c_eq >= init_req


def _bar_intraday_low_breached_ssr_py(bar: BarInputV3Py) -> bool:
    if bar.prev_close_px_i64 <= 0:
        return False
    rhs = bar.prev_close_px_i64 * 9
    if bar.low_px_i64 > 0:
        return bar.low_px_i64 * 10 <= rhs
    if bar.ssr_low_flags == 1:
        return True
    if bar.ssr_low_flags == 2:
        return False
    if bar.open_px_i64 > 0 and bar.close_px_i64 > 0:
        eff_low = min(bar.open_px_i64, bar.close_px_i64)
    else:
        eff_low = max(bar.open_px_i64, bar.close_px_i64)
    if eff_low <= 0:
        return False
    return eff_low * 10 <= rhs


def _apply_forced_close_trade_py(
    asset: AssetStateV3Py,
    bar: BarInputV3Py,
    trade: TradeOutputV3Py,
    liq_qty: int,
    liq_px: int,
    liq_reason: int,
    cash_femto: int,
    fees_femto: int,
    turnover_femto: int,
    mtm_femto: int,
    update_mtm: bool,
) -> tuple[int, int, int, int, int]:
    if liq_qty == 0:
        return V15_SIM_OK, cash_femto, fees_femto, turnover_femto, mtm_femto
    notional = liq_qty * liq_px
    abs_notional = abs(notional)
    side_tax = bar.buy_tax_ppb if liq_qty > 0 else bar.sell_tax_ppb
    ok_fr, fee_rate_ppb = checked_add_i64(bar.commission_ppb, side_tax)
    if not ok_fr:
        return V15_SIM_INVALID_ARGUMENT, cash_femto, fees_femto, turnover_femto, mtm_femto
    tot_rate = fee_rate_ppb
    if asset.market_id == V15_MARKET_CRYPTO_24X7:
        if tot_rate > U64_MAX - CRYPTO_LIQ_FEE_PPB:
            return V15_SIM_ARITH_OVERFLOW, cash_femto, fees_femto, turnover_femto, mtm_femto
        tot_rate += CRYPTO_LIQ_FEE_PPB
    ok_fee, fee_u = mul_div_u128_ppb(abs_notional, tot_rate)
    if not ok_fee or fee_u > I128_MAX:
        return V15_SIM_ARITH_OVERFLOW, cash_femto, fees_femto, turnover_femto, mtm_femto
    fee_i = fee_u
    ok_q, new_qty = checked_add_i64(asset.qty_micro, liq_qty)
    ok_c1, cash_femto = checked_sub_i128(cash_femto, notional)
    ok_c2, cash_femto = checked_sub_i128(cash_femto, fee_i)
    ok_fe, fees_femto = checked_add_i128(fees_femto, fee_i)
    ok_to, turnover_femto = checked_add_i128(turnover_femto, abs_notional)
    if not (ok_q and ok_c1 and ok_c2 and ok_fe and ok_to):
        return V15_SIM_ARITH_OVERFLOW, cash_femto, fees_femto, turnover_femto, mtm_femto
    if update_mtm:
        ok_m, mtm_femto = checked_add_i128(mtm_femto, notional)
        if not ok_m:
            return V15_SIM_ARITH_OVERFLOW, cash_femto, fees_femto, turnover_femto, mtm_femto
    asset.qty_micro = new_qty
    if asset.market_id == V15_MARKET_CN_A:
        if new_qty == 0:
            asset.locked_buy_qty_micro = 0
            asset.sellable_start_micro = 0
        elif liq_qty < 0:
            rem_sell = asset.sellable_start_micro + liq_qty
            asset.sellable_start_micro = rem_sell if rem_sell > 0 else 0
    else:
        asset.sellable_start_micro = new_qty

    ok_eq, next_exec_qty = checked_add_i64(trade.exec_qty_micro, liq_qty)
    ok_nf, next_fee = checked_add_i128(trade.fee_femto, fee_i)
    ok_nn, next_not = checked_add_i128(trade.notional_femto, notional)
    if not (ok_eq and ok_nf and ok_nn):
        return V15_SIM_ARITH_OVERFLOW, cash_femto, fees_femto, turnover_femto, mtm_femto
    if trade.exec_qty_micro == 0:
        trade.exec_px_i64 = liq_px
    trade.exec_qty_micro = next_exec_qty
    trade.fee_femto = next_fee
    trade.notional_femto = next_not
    trade.reason = liq_reason
    return V15_SIM_OK, cash_femto, fees_femto, turnover_femto, mtm_femto


def _exit_fee_ppb_for_asset_py(asset: AssetStateV3Py, bar: BarInputV3Py) -> tuple[bool, int]:
    side_tax = bar.sell_tax_ppb if asset.qty_micro > 0 else bar.buy_tax_ppb
    ok_b, base_ppb = checked_add_i64(bar.commission_ppb, side_tax)
    if not ok_b or base_ppb < 0:
        return False, 0
    tot = base_ppb + (CRYPTO_LIQ_FEE_PPB if asset.market_id == V15_MARKET_CRYPTO_24X7 else 0)
    if tot > U64_MAX:
        return False, 0
    return True, tot


def _ceil_notional_for_deficit_py(deficit: int, net_rate_ppb: int) -> int:
    if net_rate_ppb <= 0:
        return U128_MAX
    if deficit > U128_MAX // 1_000_000_000:
        return U128_MAX
    return _ceil_div_int(deficit * 1_000_000_000, net_rate_ppb)


def _round_liq_qty_py(asset: AssetStateV3Py, want_q: int, abs_q: int) -> int:
    if want_q <= 0 or abs_q <= 0:
        return 0
    close_abs = abs_q if want_q >= abs_q else want_q
    lot_u = (
        asset.lot_size_micro
        if asset.lot_size_micro > 0
        else (QTY_MICRO_SCALE if asset.market_id == V15_MARKET_CN_A else 1)
    )
    if close_abs < abs_q and lot_u > 1:
        rem = close_abs % lot_u
        if rem != 0:
            bump = lot_u - rem
            close_abs = abs_q if bump > abs_q - close_abs else close_abs + bump
    if asset.market_id == V15_MARKET_CN_A:
        close_abs = cn_sellable_qty_micro_py(
            close_abs,
            asset.sellable_start_micro,
            asset.lot_size_micro,
            asset.min_order_micro,
            asset.odd_lot_exit,
        )
    return close_abs


def _absorb_bankruptcy_py(
    work_assets: list[AssetStateV3Py],
    bars: Sequence[BarInputV3Py],
    liq_marks: list[int],
    work_trades: list[TradeOutputV3Py],
    liq_reason: int,
    cash_femto: int,
    receivable_femto: int,
    fees_femto: int,
    turnover_femto: int,
    mtm_femto: int,
    ruin_writeoff_femto: int,
) -> tuple[int, int, int, int, int, int, int]:
    for i, asset in enumerate(work_assets):
        if asset.qty_micro == 0:
            continue
        px = liq_marks[i]
        if px <= 0:
            px = bars[i].close_px_i64 if bars[i].close_px_i64 > 0 else asset.last_valid_mark_px_i64
        if px <= 0:
            return (
                V15_SIM_UNVALUED_HOLDING,
                cash_femto,
                receivable_femto,
                fees_femto,
                turnover_femto,
                mtm_femto,
                ruin_writeoff_femto,
            )
        if asset.qty_micro <= I64_MIN or asset.qty_micro > I64_MAX:
            return (
                V15_SIM_ARITH_OVERFLOW,
                cash_femto,
                receivable_femto,
                fees_femto,
                turnover_femto,
                mtm_femto,
                ruin_writeoff_femto,
            )
        liq_qty = -asset.qty_micro
        lst, cash_femto, fees_femto, turnover_femto, mtm_femto = _apply_forced_close_trade_py(
            asset,
            bars[i],
            work_trades[i],
            liq_qty,
            px,
            liq_reason,
            cash_femto,
            fees_femto,
            turnover_femto,
            mtm_femto,
            False,
        )
        if lst != V15_SIM_OK:
            return (
                lst,
                cash_femto,
                receivable_femto,
                fees_femto,
                turnover_femto,
                mtm_femto,
                ruin_writeoff_femto,
            )
        asset.locked_buy_qty_micro = 0
        asset.sellable_start_micro = 0

    for asset in work_assets:
        for k in range(DIV_RECEIVABLE_SLOTS):
            slot = asset.div_receivables[k]
            if slot.corp_event_id != 0 and slot.settled == 0:
                asset.div_receivables[k] = DividendReceivableSlotPy()

    ok_eq, rem_eq = checked_add_i128(cash_femto, receivable_femto)
    if not ok_eq:
        return (
            V15_SIM_ARITH_OVERFLOW,
            cash_femto,
            receivable_femto,
            fees_femto,
            turnover_femto,
            mtm_femto,
            ruin_writeoff_femto,
        )
    ok_w1, writeoff = checked_sub_i128(0, rem_eq)
    ok_w2, ruin_writeoff_femto = checked_add_i128(ruin_writeoff_femto, writeoff)
    if not (ok_w1 and ok_w2):
        return (
            V15_SIM_ARITH_OVERFLOW,
            cash_femto,
            receivable_femto,
            fees_femto,
            turnover_femto,
            mtm_femto,
            ruin_writeoff_femto,
        )
    return V15_SIM_OK, 0, 0, fees_femto, turnover_femto, 0, ruin_writeoff_femto


def step_world_v3_py(
    cfg: StepConfigV3Py,
    prev_assets: Sequence[AssetStateV3Py],
    bars: Sequence[BarInputV3Py],
    prev_account: AccountStateV3Py,
    books: list[FlatBookL2Py] | None = None,
) -> tuple[int, list[AssetStateV3Py], AccountStateV3Py, list[TradeOutputV3Py]]:
    """Exact bit-for-bit Python mirror of C++20 `v15_step_world_v3_ex`."""
    n_assets = len(prev_assets)
    if n_assets == 0 or len(bars) != n_assets or (books is not None and len(books) != n_assets):
        return (
            V15_SIM_INVALID_ARGUMENT,
            [a._rollback_copy() for a in prev_assets],
            prev_account.clone(),
            [],
        )
    wire_st = _validate_step_wire_ranges(cfg, prev_assets, bars, prev_account, books)
    if wire_st != V15_SIM_OK:
        return wire_st, [a._rollback_copy() for a in prev_assets], prev_account.clone(), []
    if (
        cfg.decision_ts_ns in (I64_MIN, I64_MIN + 1)
        or cfg.open_ts_ns in (I64_MIN, I64_MIN + 1)
        or cfg.close_ts_ns in (I64_MIN, I64_MIN + 1)
        or (
            prev_account.has_committed_avail_ts != 0
            and prev_account.last_committed_avail_ts_ns in (I64_MIN, I64_MIN + 1)
        )
        or cfg.open_ts_ns < cfg.decision_ts_ns
        or cfg.close_ts_ns < cfg.open_ts_ns
        or cfg.step_idx < prev_account.next_philox_step_idx
        or (
            prev_account.has_committed_avail_ts != 0
            and (
                cfg.decision_ts_ns < prev_account.last_committed_avail_ts_ns
                or cfg.close_ts_ns <= prev_account.last_committed_avail_ts_ns
            )
        )
    ):
        return (
            V15_SIM_INVALID_ARGUMENT,
            [a._rollback_copy() for a in prev_assets],
            prev_account.clone(),
            [],
        )

    if prev_account.has_committed_avail_ts != 0:
        if (
            (
                cfg.enforce_margin_and_bankruptcy == 1
                and prev_account.cfg_enforce_margin_and_bankruptcy == 0
            )
            or (cfg.margin_mode != V15_MARGIN_AUTO and cfg.margin_mode != prev_account.margin_mode)
            or (cfg.max_leverage_x != 0 and cfg.max_leverage_x != prev_account.max_leverage_x)
            or (cfg.ow_impact_mode != prev_account.cfg_ow_impact_mode)
        ):
            return (
                V15_SIM_INVALID_ARGUMENT,
                [a._rollback_copy() for a in prev_assets],
                prev_account.clone(),
                [],
            )
    elif (
        prev_account.cfg_ow_impact_mode != 0
        and cfg.ow_impact_mode != prev_account.cfg_ow_impact_mode
    ):
        # #345 Defect 2: Reject uncommitted initial_account mode conflict fail-closed on Step 0.
        return (
            V15_SIM_INVALID_ARGUMENT,
            [a._rollback_copy() for a in prev_assets],
            prev_account.clone(),
            [],
        )

    strict_mode = (cfg.enforce_margin_and_bankruptcy != 0) or (
        prev_account.cfg_enforce_margin_and_bankruptcy != 0
    )
    eff_margin_mode = cfg.margin_mode if cfg.margin_mode != 0 else prev_account.margin_mode
    eff_max_lev = cfg.max_leverage_x if cfg.max_leverage_x != 0 else prev_account.max_leverage_x
    eff_ow_impact_mode = cfg.ow_impact_mode
    eff_cfg = cfg

    work_assets = [a.clone() for a in prev_assets]
    work_trades = [TradeOutputV3Py() for _ in range(n_assets)]
    work_books = [b.clone() for b in books] if books is not None else None

    cash_femto = prev_account.cash_femto
    receivable_femto = prev_account.receivable_femto
    fees_femto = prev_account.fees_femto
    turnover_femto = prev_account.turnover_femto
    impact_femto_total = prev_account.realized_impact_femto
    mtm_femto = 0

    funding_pnl_femto = prev_account.funding_pnl_femto
    borrow_fees_femto = prev_account.borrow_fees_femto
    margin_interest_femto = prev_account.margin_interest_femto
    div_cash_femto = prev_account.div_cash_femto
    ruin_writeoff_femto = prev_account.realized_ruin_writeoff_femto
    is_bankrupt = int(prev_account.is_bankrupt) if strict_mode else 0
    margin_call_active = 0

    def rollback(
        code: int,
    ) -> tuple[int, list[AssetStateV3Py], AccountStateV3Py, list[TradeOutputV3Py]]:
        return code, [a.clone() for a in prev_assets], prev_account.clone(), []

    for i in range(n_assets):
        asset = work_assets[i]
        bar = bars[i]
        if (
            asset.qty_micro == I64_MIN
            or asset.ow_trans_q32 == I64_MIN
            or asset.ow_perm_q32 == I64_MIN
            or bar.funding_rate_ppb == I64_MIN
            or bar.bar_tradability_bits < 0
            or bar.bar_tradability_bits > 0xFFFF
            or (bar.bar_tradability_bits & TRAD_BITS_RESERVED_MASK) != 0
            or asset.tradability_bits < 0
            or asset.tradability_bits > 0xFFFF
            or (asset.tradability_bits & TRAD_BITS_RESERVED_MASK) != 0
            or asset.corp_event_history_count < 0
            or asset.corp_event_history_count > CORP_EVENT_HISTORY_SLOTS
            or ((asset.settled_range_lo == 0) != (asset.settled_range_hi == 0))
            or (asset.settled_range_lo != 0 and asset.settled_range_lo > asset.settled_range_hi)
            or asset.locked_buy_qty_micro < 0
            or (bar.has_book_l2 != 0 and work_books is None)
            or bar.low_px_i64 < 0
            or bar.adv_micro < 0
            or bar.sigma_q32 < 0
            or bar.dividend_px_i64 < 0
            or bar.pay_dividend_px_i64 < 0
            or bar.delist_recovery_px_i64 < 0
            or bar.borrow_rate_ppb < 0
            or bar.buy_tax_ppb < 0
            or bar.sell_tax_ppb < 0
            or bar.commission_ppb < 0
            or (work_books is not None and book_has_negative_depletion_py(work_books[i]))
            or (
                work_books is not None
                and bar.has_book_l2 != 0
                and book_has_future_timestamp_py(work_books[i], cfg.open_ts_ns)
            )
        ):
            return rollback(V15_SIM_INVALID_ARGUMENT)

    if not strict_mode:
        for i in range(n_assets):
            asset = work_assets[i]
            bar = bars[i]
            trade = work_trades[i]

            if bar.target_delta_qty_micro <= I64_MIN or bar.target_delta_qty_micro > I64_MAX:
                return rollback(V15_SIM_ARITH_OVERFLOW)

            bar_has_book_l2 = bool(bar.has_book_l2)

            prng_st, prng_out = philox4x32_10_world_py(
                cfg.world_seed, cfg.env_id, cfg.step_idx, asset.asset_uid, 1, 0
            )
            if prng_st != V15_SIM_OK:
                return rollback(prng_st)
            trade.philox_w0 = prng_out[0]

            if asset.delisted_permanently != 0 and bar.allow_relist != 0:
                if asset.listing_epoch_id >= U64_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                asset.delisted_permanently = 0
                asset.listing_epoch_id += 1
                asset.qty_micro = 0
                asset.locked_buy_qty_micro = 0
                asset.sellable_start_micro = 0
                asset.ow_trans_q32 = 0
                asset.ow_perm_q32 = 0
                asset.last_valid_mark_px_i64 = 0
                asset.mark_is_stale = 0
                asset.ssr_countdown = 0
                if work_books is not None:
                    work_books[i] = FlatBookL2Py()
                bar_has_book_l2 = False

            cash_before_div = cash_femto
            recv_before_div = receivable_femto
            eff_ex_id = (
                (
                    (bar.ex_corp_event_id & U64_MAX)
                    if bar.ex_corp_event_id != 0
                    else _make_auto_corp_event_id_py(
                        cfg.open_ts_ns, bar.dividend_px_i64, bar.currency_id & U32_MASK
                    )
                )
                if bar.dividend_px_i64 > 0
                else 0
            )
            same_bar_same_event = eff_ex_id != 0 and eff_ex_id == (bar.pay_corp_event_id & U64_MAX)
            if not same_bar_same_event:
                pst, receivable_femto, cash_femto = _process_pay_dividend_py(
                    asset, bar, receivable_femto, cash_femto
                )
                if pst != V15_SIM_OK:
                    return rollback(pst)
            est, receivable_femto, cash_femto, ex_div_applied, same_bar_settled = (
                _process_ex_dividend_py(
                    asset, bar, cfg.open_ts_ns, receivable_femto, cash_femto, same_bar_same_event
                )
            )
            if est != V15_SIM_OK:
                return rollback(est)
            if same_bar_same_event and not same_bar_settled:
                pst, receivable_femto, cash_femto = _process_pay_dividend_py(
                    asset, bar, receivable_femto, cash_femto
                )
                if pst != V15_SIM_OK:
                    return rollback(pst)
            ok_dc, dc = checked_sub_i128(cash_femto, cash_before_div)
            ok_dr, dr = checked_sub_i128(receivable_femto, recv_before_div)
            ok_dd, dd = checked_add_i128(dc, dr)
            ok_dv, div_cash_femto = checked_add_i128(div_cash_femto, dd)
            if not (ok_dc and ok_dr and ok_dd and ok_dv):
                return rollback(V15_SIM_ARITH_OVERFLOW)

            if bar.new_session_day != 0:
                asset.locked_buy_qty_micro = 0
            if asset.market_id == V15_MARKET_CN_A:
                diff_qty = asset.qty_micro - asset.locked_buy_qty_micro
                if diff_qty <= 0:
                    asset.sellable_start_micro = 0
                elif diff_qty > I64_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                else:
                    asset.sellable_start_micro = diff_qty
            else:
                asset.sellable_start_micro = asset.qty_micro

            asset.ow_trans_q32 = (
                decay_i64_trunc_with_exp_neg(asset.ow_trans_q32, cfg.rho_ow_step_q32)
                if eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
                else decay_i64_with_exp_neg(asset.ow_trans_q32, cfg.rho_ow_step_q32)
            )
            if work_books is not None and bar_has_book_l2:
                bk = work_books[i]
                bk.ow_trans_q32 = (
                    decay_i64_trunc_with_exp_neg(bk.ow_trans_q32, cfg.rho_ow_step_q32)
                    if eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
                    else decay_i64_with_exp_neg(bk.ow_trans_q32, cfg.rho_ow_step_q32)
                )
                if bar.open_px_i64 > 0:
                    pst = book_purge_crossed_overflow_py(bk, bar.open_px_i64, cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if bk.bid_px_i64[0] > 0:
                    pst = book_purge_crossed_overflow_py(bk, bk.bid_px_i64[0], cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if bk.ask_px_i64[0] > 0:
                    pst = book_purge_crossed_overflow_py(bk, bk.ask_px_i64[0], cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if book_is_unset_ts_py(bk) or cfg.open_ts_ns > bk.last_ts_ns:
                    bk.last_ts_ns = cfg.open_ts_ns
                bk.has_committed_ts = 1

            bits = bar.bar_tradability_bits

            if asset.delisted_permanently != 0:
                if asset.qty_micro != 0:
                    return rollback(V15_SIM_INVALID_ARGUMENT)
                asset.tradability_bits = (
                    bits & ~(TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE)
                ) | TRAD_BIT_DELIST_TERMINAL
                trade.reason = V15_EXEC_DELISTED
                continue
            if (bits & TRAD_BIT_DELIST_TERMINAL) != 0:
                asset.delisted_permanently = 1
                asset.tradability_bits = bits
                trade.reason = V15_EXEC_DELISTED
                if asset.qty_micro != 0:
                    rec_px = bar.delist_recovery_px_i64 if bar.delist_recovery_px_i64 >= 0 else 0
                    ok_c, cash_femto = checked_add_i128(cash_femto, asset.qty_micro * rec_px)
                    if not ok_c:
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    asset.qty_micro = 0
                    asset.locked_buy_qty_micro = 0
                    asset.sellable_start_micro = 0
                asset.last_valid_mark_px_i64 = 0
                asset.mark_is_stale = 0
                continue

            cn_upper_px = I64_MAX
            cn_lower_px = 0
            cn_has_band = False
            cn_limit_ask_depth = -1
            cn_limit_bid_depth = -1
            if (
                asset.market_id == V15_MARKET_CN_A
                and bar.prev_close_px_i64 > 0
                and bar.open_px_i64 > 0
            ):
                ok_lim, cn_upper_px, cn_lower_px = cn_causal_fen_limits_checked_py(
                    bar.prev_close_px_i64, asset.board_type
                )
                if not ok_lim:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                cn_has_band = True
                if bar.open_px_i64 >= cn_upper_px:
                    has_contra = bar.has_contra_depth_at_limit != 0
                    if work_books is not None and bar_has_book_l2:
                        ok_d, depth = _book_contra_depth_inside_band_py(
                            work_books[i],
                            1,
                            cn_lower_px,
                            cn_upper_px,
                            cfg.open_ts_ns,
                            cfg.rho_refill_q32,
                        )
                        if not ok_d:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                        cn_limit_ask_depth = depth
                        if depth > 0:
                            has_contra = True
                    if not has_contra:
                        bits |= TRAD_BIT_LIMIT_UP
                if bar.open_px_i64 <= cn_lower_px:
                    has_contra = bar.has_contra_depth_at_limit != 0
                    if work_books is not None and bar_has_book_l2:
                        ok_d, depth = _book_contra_depth_inside_band_py(
                            work_books[i],
                            0,
                            cn_lower_px,
                            cn_upper_px,
                            cfg.open_ts_ns,
                            cfg.rho_refill_q32,
                        )
                        if not ok_d:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                        cn_limit_bid_depth = depth
                        if depth > 0:
                            has_contra = True
                    if not has_contra:
                        bits |= TRAD_BIT_LIMIT_DOWN
            asset.tradability_bits = bits

            desired = bar.target_delta_qty_micro
            exec_reason = V15_EXEC_NO_ORDER if desired == 0 else V15_EXEC_OK

            if (bits & TRAD_BIT_HALTED) != 0:
                desired = 0
                exec_reason = V15_EXEC_HALTED
            elif desired != 0 and bar.open_px_i64 <= 0:
                desired = 0
                exec_reason = V15_EXEC_HALTED
            elif desired > 0 and (bits & TRAD_BIT_BUY_EXEC) == 0:
                desired = 0
                exec_reason = V15_EXEC_SIDE_FORBIDDEN
            elif desired < 0 and (bits & TRAD_BIT_SELL_EXEC) == 0:
                desired = 0
                exec_reason = V15_EXEC_SIDE_FORBIDDEN
            elif desired != 0:
                if asset.market_id == V15_MARKET_CN_A:
                    if desired > 0 and (bits & TRAD_BIT_LIMIT_UP) != 0:
                        desired = 0
                        exec_reason = V15_EXEC_LIMIT_UP
                    elif desired < 0 and (bits & TRAD_BIT_LIMIT_DOWN) != 0:
                        desired = 0
                        exec_reason = V15_EXEC_LIMIT_DOWN
                    elif desired < 0:
                        want_sell = -desired
                        if cn_limit_bid_depth >= 0 and want_sell > cn_limit_bid_depth:
                            want_sell = cn_limit_bid_depth
                            exec_reason = V15_EXEC_PARTIAL_CAP
                        allowed_sell = want_sell
                        if want_sell > asset.sellable_start_micro:
                            allowed_sell = asset.sellable_start_micro
                            exec_reason = V15_EXEC_CN_T1_LOCKED
                        lot_sold = cn_sellable_qty_micro_py(
                            allowed_sell,
                            asset.sellable_start_micro,
                            asset.lot_size_micro,
                            asset.min_order_micro,
                            asset.odd_lot_exit,
                        )
                        if lot_sold == 0 and exec_reason == V15_EXEC_OK:
                            exec_reason = V15_EXEC_LOT_OR_MIN_REJECT
                        desired = -lot_sold
                    else:
                        buy_cap = desired
                        if cn_limit_ask_depth >= 0 and buy_cap > cn_limit_ask_depth:
                            buy_cap = cn_limit_ask_depth
                            exec_reason = V15_EXEC_PARTIAL_CAP
                        lot = asset.lot_size_micro if asset.lot_size_micro > 0 else QTY_MICRO_SCALE
                        rounded = (buy_cap // lot) * lot
                        if rounded < asset.min_order_micro:
                            rounded = 0
                        if rounded == 0 and exec_reason == V15_EXEC_OK:
                            exec_reason = V15_EXEC_LOT_OR_MIN_REJECT
                        desired = rounded
                elif asset.market_id == V15_MARKET_US_EQ:
                    ssr_on = ((bits & TRAD_BIT_SSR_ACTIVE) != 0) or (asset.ssr_countdown > 0)
                    if ssr_on and bar.uptick_flag == 0 and desired < 0:
                        max_sell = asset.qty_micro if asset.qty_micro > 0 else 0
                        if -desired > max_sell:
                            desired = -max_sell
                            exec_reason = V15_EXEC_SSR_BLOCKED

                if desired < 0 and (bits & TRAD_BIT_SHORTABLE) == 0:
                    if asset.qty_micro + desired < 0:
                        max_close = asset.qty_micro if asset.qty_micro > 0 else 0
                        desired = -max_close
                        exec_reason = V15_EXEC_NOT_SHORTABLE

                if desired != 0 and bar.max_part_qty_micro > 0:
                    abs_d = abs(desired)
                    if abs_d > bar.max_part_qty_micro:
                        capped = bar.max_part_qty_micro
                        if asset.market_id == V15_MARKET_CN_A:
                            lot = (
                                asset.lot_size_micro
                                if asset.lot_size_micro > 0
                                else QTY_MICRO_SCALE
                            )
                            if desired > 0:
                                capped = (capped // lot) * lot
                                if capped < asset.min_order_micro:
                                    capped = 0
                            else:
                                capped = cn_sellable_qty_micro_py(
                                    capped,
                                    asset.sellable_start_micro,
                                    asset.lot_size_micro,
                                    asset.min_order_micro,
                                    asset.odd_lot_exit,
                                )
                        desired = capped if desired > 0 else -capped
                        if exec_reason == V15_EXEC_OK:
                            exec_reason = V15_EXEC_PARTIAL_CAP

            if desired != 0:
                bk_obj = work_books[i] if work_books is not None else None
                fst, exec_px, asset.ow_trans_q32, asset.ow_perm_q32 = _simulate_fill_px_py(
                    eff_cfg,
                    bar,
                    desired,
                    asset.qty_micro,
                    asset.ow_trans_q32,
                    asset.ow_perm_q32,
                    bk_obj,
                    bar_has_book_l2,
                    cn_has_band,
                    cn_lower_px,
                    cn_upper_px,
                    True,
                )
                if fst != V15_SIM_OK:
                    return rollback(fst)

                notional = desired * exec_px
                abs_notional = abs(notional)
                side_tax = bar.buy_tax_ppb if desired > 0 else bar.sell_tax_ppb
                ok_fr, fee_rate_ppb = checked_add_i64(bar.commission_ppb, side_tax)
                if not ok_fr:
                    return rollback(V15_SIM_INVALID_ARGUMENT)
                ok_fee, fee_u = mul_div_u128_ppb(abs_notional, fee_rate_ppb)
                if not ok_fee or fee_u > I128_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                fee_i = fee_u
                ok_q, new_qty = checked_add_i64(asset.qty_micro, desired)
                ok_c1, cash_femto = checked_sub_i128(cash_femto, notional)
                ok_c2, cash_femto = checked_sub_i128(cash_femto, fee_i)
                ok_fe, fees_femto = checked_add_i128(fees_femto, fee_i)
                ok_to, turnover_femto = checked_add_i128(turnover_femto, abs_notional)
                if not (ok_q and ok_c1 and ok_c2 and ok_fe and ok_to):
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                asset.qty_micro = new_qty

                if asset.market_id == V15_MARKET_CN_A:
                    if desired > 0:
                        ok_lk, asset.locked_buy_qty_micro = checked_add_i64(
                            asset.locked_buy_qty_micro, desired
                        )
                        if not ok_lk:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                    else:
                        rem_sell = asset.sellable_start_micro + desired
                        asset.sellable_start_micro = rem_sell if rem_sell > 0 else 0
                else:
                    asset.sellable_start_micro = asset.qty_micro

                px_diff = exec_px - bar.open_px_i64
                ok_ic, impact_cost = checked_mul_i128(desired, px_diff)
                ok_it, impact_femto_total = checked_add_i128(impact_femto_total, impact_cost)
                if not (ok_ic and ok_it):
                    return rollback(V15_SIM_ARITH_OVERFLOW)

                if exec_px > 0:
                    asset.last_valid_mark_px_i64 = exec_px
                trade.exec_qty_micro = desired
                trade.exec_px_i64 = exec_px
                trade.fee_femto = fee_i
                trade.notional_femto = notional
            trade.reason = exec_reason

            if bar.close_px_i64 > 0:
                effective_mark_px = bar.close_px_i64
                asset.last_valid_mark_px_i64 = bar.close_px_i64
                asset.mark_is_stale = 0
            elif asset.qty_micro != 0:
                if ex_div_applied and trade.exec_qty_micro == 0:
                    if bar.open_px_i64 > 0:
                        effective_mark_px = bar.open_px_i64
                        asset.last_valid_mark_px_i64 = bar.open_px_i64
                        asset.mark_is_stale = 1
                    elif asset.last_valid_mark_px_i64 > 0:
                        ok_adj, adj_px = checked_sub_i64(
                            asset.last_valid_mark_px_i64, bar.dividend_px_i64
                        )
                        if not ok_adj or adj_px <= 0:
                            return rollback(V15_SIM_UNVALUED_HOLDING)
                        effective_mark_px = adj_px
                        asset.last_valid_mark_px_i64 = adj_px
                        asset.mark_is_stale = 1
                    else:
                        return rollback(V15_SIM_UNVALUED_HOLDING)
                elif asset.last_valid_mark_px_i64 > 0:
                    effective_mark_px = asset.last_valid_mark_px_i64
                    asset.mark_is_stale = 1
                else:
                    return rollback(V15_SIM_UNVALUED_HOLDING)
            else:
                effective_mark_px = 0
                asset.mark_is_stale = 0

            if asset.qty_micro < 0 and bar.borrow_rate_ppb > 0 and effective_mark_px > 0:
                short_notional = abs(asset.qty_micro * effective_mark_px)
                ok_b, borrow_u = mul_div_u128_ppb(short_notional, bar.borrow_rate_ppb)
                if not ok_b or borrow_u > I128_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                ok_c, cash_femto = checked_sub_i128(cash_femto, borrow_u)
                ok_fe, fees_femto = checked_add_i128(fees_femto, borrow_u)
                ok_bf, borrow_fees_femto = checked_add_i128(borrow_fees_femto, borrow_u)
                if not (ok_c and ok_fe and ok_bf):
                    return rollback(V15_SIM_ARITH_OVERFLOW)

            if (
                asset.market_id == V15_MARKET_CRYPTO_24X7
                and asset.qty_micro != 0
                and bar.funding_rate_ppb != 0
                and effective_mark_px > 0
            ):
                signed_notional = asset.qty_micro * effective_mark_px
                ok_f, funding_i = mul_div_i128_ppb(signed_notional, bar.funding_rate_ppb)
                if not ok_f:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                ok_c, cash_femto = checked_sub_i128(cash_femto, funding_i)
                ok_fe, fees_femto = checked_add_i128(fees_femto, funding_i)
                ok_fp, funding_pnl_femto = checked_add_i128(funding_pnl_femto, funding_i)
                if not (ok_c and ok_fe and ok_fp):
                    return rollback(V15_SIM_ARITH_OVERFLOW)

            if asset.market_id == V15_MARKET_US_EQ:
                if bar.new_session_day != 0 and asset.ssr_countdown > 0:
                    asset.ssr_countdown -= 1
                if bar.prev_close_px_i64 > 0 and bar.close_px_i64 > 0:
                    if bar.close_px_i64 * 10 <= bar.prev_close_px_i64 * 9:
                        asset.ssr_countdown = 2

            if asset.qty_micro != 0:
                ok_m, mtm_femto = checked_add_i128(mtm_femto, asset.qty_micro * effective_mark_px)
                if not ok_m:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
    else:
        # Strict Phase 1 Mode: exact 0-bit mirror of C++20 v15_step_world_v3_ex strict branch
        bar_has_book = [False] * n_assets
        ex_div_flags = [False] * n_assets
        skip_delisted = [False] * n_assets
        cn_has_band_v = [False] * n_assets
        cn_lower_v = [0] * n_assets
        cn_upper_v = [I64_MAX] * n_assets
        cn_ask_depth_v = [-1] * n_assets
        cn_bid_depth_v = [-1] * n_assets
        pre_mark_v = [0] * n_assets
        close_mark_v = [0] * n_assets
        any_new_session_day = False

        for i in range(n_assets):
            asset = work_assets[i]
            bar = bars[i]
            trade = work_trades[i]

            if bar.target_delta_qty_micro <= I64_MIN or bar.target_delta_qty_micro > I64_MAX:
                return rollback(V15_SIM_ARITH_OVERFLOW)
            if bar.new_session_day != 0:
                any_new_session_day = True
            bh_l2 = bool(bar.has_book_l2)

            prng_st, prng_out = philox4x32_10_world_py(
                cfg.world_seed, cfg.env_id, cfg.step_idx, asset.asset_uid, 1, 0
            )
            if prng_st != V15_SIM_OK:
                return rollback(prng_st)
            trade.philox_w0 = prng_out[0]

            if asset.delisted_permanently != 0 and bar.allow_relist != 0:
                if asset.listing_epoch_id >= U64_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                asset.delisted_permanently = 0
                asset.listing_epoch_id += 1
                asset.qty_micro = 0
                asset.locked_buy_qty_micro = 0
                asset.sellable_start_micro = 0
                asset.ow_trans_q32 = 0
                asset.ow_perm_q32 = 0
                asset.last_valid_mark_px_i64 = 0
                asset.mark_is_stale = 0
                asset.ssr_countdown = 0
                if work_books is not None:
                    work_books[i] = FlatBookL2Py()
                bh_l2 = False
            bar_has_book[i] = bh_l2

            cash_before_div = cash_femto
            recv_before_div = receivable_femto
            eff_ex_id = (
                (
                    (bar.ex_corp_event_id & U64_MAX)
                    if bar.ex_corp_event_id != 0
                    else _make_auto_corp_event_id_py(
                        cfg.open_ts_ns, bar.dividend_px_i64, bar.currency_id & U32_MASK
                    )
                )
                if bar.dividend_px_i64 > 0
                else 0
            )
            same_bar_same_event = eff_ex_id != 0 and eff_ex_id == (bar.pay_corp_event_id & U64_MAX)
            if not same_bar_same_event:
                pst, receivable_femto, cash_femto = _process_pay_dividend_py(
                    asset, bar, receivable_femto, cash_femto
                )
                if pst != V15_SIM_OK:
                    return rollback(pst)
            est, receivable_femto, cash_femto, ex_div_applied, same_bar_settled = (
                _process_ex_dividend_py(
                    asset, bar, cfg.open_ts_ns, receivable_femto, cash_femto, same_bar_same_event
                )
            )
            if est != V15_SIM_OK:
                return rollback(est)
            if same_bar_same_event and not same_bar_settled:
                pst, receivable_femto, cash_femto = _process_pay_dividend_py(
                    asset, bar, receivable_femto, cash_femto
                )
                if pst != V15_SIM_OK:
                    return rollback(pst)
            ex_div_flags[i] = ex_div_applied
            ok_dc, dc = checked_sub_i128(cash_femto, cash_before_div)
            ok_dr, dr = checked_sub_i128(receivable_femto, recv_before_div)
            ok_dd, dd = checked_add_i128(dc, dr)
            ok_dv, div_cash_femto = checked_add_i128(div_cash_femto, dd)
            if not (ok_dc and ok_dr and ok_dd and ok_dv):
                return rollback(V15_SIM_ARITH_OVERFLOW)

            if bar.new_session_day != 0:
                asset.locked_buy_qty_micro = 0
            if asset.market_id == V15_MARKET_CN_A:
                diff_qty = asset.qty_micro - asset.locked_buy_qty_micro
                if diff_qty <= 0:
                    asset.sellable_start_micro = 0
                elif diff_qty > I64_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                else:
                    asset.sellable_start_micro = diff_qty
            else:
                asset.sellable_start_micro = asset.qty_micro

            asset.ow_trans_q32 = (
                decay_i64_trunc_with_exp_neg(asset.ow_trans_q32, cfg.rho_ow_step_q32)
                if eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
                else decay_i64_with_exp_neg(asset.ow_trans_q32, cfg.rho_ow_step_q32)
            )
            if work_books is not None and bh_l2:
                bk = work_books[i]
                bk.ow_trans_q32 = (
                    decay_i64_trunc_with_exp_neg(bk.ow_trans_q32, cfg.rho_ow_step_q32)
                    if eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL
                    else decay_i64_with_exp_neg(bk.ow_trans_q32, cfg.rho_ow_step_q32)
                )
                if bar.open_px_i64 > 0:
                    pst = book_purge_crossed_overflow_py(bk, bar.open_px_i64, cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if bk.bid_px_i64[0] > 0:
                    pst = book_purge_crossed_overflow_py(bk, bk.bid_px_i64[0], cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if bk.ask_px_i64[0] > 0:
                    pst = book_purge_crossed_overflow_py(bk, bk.ask_px_i64[0], cfg.open_ts_ns)
                    if pst != V15_SIM_OK:
                        return rollback(pst)
                if book_is_unset_ts_py(bk) or cfg.open_ts_ns > bk.last_ts_ns:
                    bk.last_ts_ns = cfg.open_ts_ns
                bk.has_committed_ts = 1

            bits = bar.bar_tradability_bits

            if asset.delisted_permanently != 0:
                if asset.qty_micro != 0:
                    return rollback(V15_SIM_INVALID_ARGUMENT)
                asset.tradability_bits = (
                    bits & ~(TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE)
                ) | TRAD_BIT_DELIST_TERMINAL
                trade.reason = V15_EXEC_DELISTED
                skip_delisted[i] = True
                continue
            if (bits & TRAD_BIT_DELIST_TERMINAL) != 0:
                asset.delisted_permanently = 1
                asset.tradability_bits = bits
                trade.reason = V15_EXEC_DELISTED
                if asset.qty_micro != 0:
                    rec_px = bar.delist_recovery_px_i64 if bar.delist_recovery_px_i64 >= 0 else 0
                    ok_c, cash_femto = checked_add_i128(cash_femto, asset.qty_micro * rec_px)
                    if not ok_c:
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    asset.qty_micro = 0
                    asset.locked_buy_qty_micro = 0
                    asset.sellable_start_micro = 0
                asset.last_valid_mark_px_i64 = 0
                asset.mark_is_stale = 0
                skip_delisted[i] = True
                continue

            if (
                asset.market_id == V15_MARKET_CN_A
                and bar.prev_close_px_i64 > 0
                and bar.open_px_i64 > 0
            ):
                ok_lim, upper_px, lower_px = cn_causal_fen_limits_checked_py(
                    bar.prev_close_px_i64, asset.board_type
                )
                if not ok_lim:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                cn_has_band_v[i] = True
                cn_upper_v[i] = upper_px
                cn_lower_v[i] = lower_px
                if bar.open_px_i64 >= upper_px:
                    has_contra = bar.has_contra_depth_at_limit != 0
                    if work_books is not None and bh_l2:
                        ok_d, depth = _book_contra_depth_inside_band_py(
                            work_books[i],
                            1,
                            lower_px,
                            upper_px,
                            cfg.open_ts_ns,
                            cfg.rho_refill_q32,
                        )
                        if not ok_d:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                        cn_ask_depth_v[i] = depth
                        if depth > 0:
                            has_contra = True
                    if not has_contra:
                        bits |= TRAD_BIT_LIMIT_UP
                if bar.open_px_i64 <= lower_px:
                    has_contra = bar.has_contra_depth_at_limit != 0
                    if work_books is not None and bh_l2:
                        ok_d, depth = _book_contra_depth_inside_band_py(
                            work_books[i],
                            0,
                            lower_px,
                            upper_px,
                            cfg.open_ts_ns,
                            cfg.rho_refill_q32,
                        )
                        if not ok_d:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                        cn_bid_depth_v[i] = depth
                        if depth > 0:
                            has_contra = True
                    if not has_contra:
                        bits |= TRAD_BIT_LIMIT_DOWN
            asset.tradability_bits = bits

            if bar.open_px_i64 > 0:
                pre_mark_v[i] = bar.open_px_i64
            elif bar.close_px_i64 > 0:
                pre_mark_v[i] = bar.close_px_i64
            elif asset.last_valid_mark_px_i64 > 0:
                pre_mark_v[i] = asset.last_valid_mark_px_i64
            elif bar.prev_close_px_i64 > 0:
                pre_mark_v[i] = bar.prev_close_px_i64

        all_held_pre_valued = True
        pre_mtm = 0
        for i in range(n_assets):
            if work_assets[i].qty_micro != 0:
                if pre_mark_v[i] <= 0:
                    all_held_pre_valued = False
                    break
                ok_pm, pre_mtm = checked_add_i128(pre_mtm, work_assets[i].qty_micro * pre_mark_v[i])
                if not ok_pm:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
        ok_pe1, pre_equity = checked_add_i128(cash_femto, receivable_femto)
        ok_pe2, pre_equity = checked_add_i128(pre_equity, pre_mtm)
        if not (ok_pe1 and ok_pe2):
            return rollback(V15_SIM_ARITH_OVERFLOW)

        if is_bankrupt != 0 or (all_held_pre_valued and pre_equity <= 0):
            newly_bankrupt = is_bankrupt == 0
            is_bankrupt = 1
            margin_call_active = 1 if newly_bankrupt else 0
            (
                ast,
                cash_femto,
                receivable_femto,
                fees_femto,
                turnover_femto,
                mtm_femto,
                ruin_writeoff_femto,
            ) = _absorb_bankruptcy_py(
                work_assets,
                bars,
                pre_mark_v,
                work_trades,
                V15_EXEC_BANKRUPT_HALT,
                cash_femto,
                receivable_femto,
                fees_femto,
                turnover_femto,
                mtm_femto,
                ruin_writeoff_femto,
            )
            if ast != V15_SIM_OK:
                return rollback(ast)
            for i in range(n_assets):
                asset = work_assets[i]
                bar = bars[i]
                if skip_delisted[i]:
                    continue
                if work_trades[i].exec_qty_micro == 0 and bar.target_delta_qty_micro != 0:
                    work_trades[i].reason = V15_EXEC_BANKRUPT_HALT
                if bar.close_px_i64 > 0:
                    asset.last_valid_mark_px_i64 = bar.close_px_i64
                asset.mark_is_stale = 0
                if asset.market_id == V15_MARKET_US_EQ:
                    open_trig = (
                        bar.open_px_i64 > 0
                        and bar.prev_close_px_i64 > 0
                        and bar.open_px_i64 * 10 <= bar.prev_close_px_i64 * 9
                    )
                    low_trig = _bar_intraday_low_breached_ssr_py(bar)
                    close_trig = (
                        bar.prev_close_px_i64 > 0
                        and bar.close_px_i64 > 0
                        and bar.close_px_i64 * 10 <= bar.prev_close_px_i64 * 9
                    )
                    if open_trig or low_trig or close_trig:
                        asset.ssr_countdown = 1
                    elif bar.new_session_day != 0 and asset.ssr_countdown > 0:
                        asset.ssr_countdown -= 1
        else:
            # Phase B1: Strictly causal open-of-bar execution across ALL assets
            open_ssr_v = [False] * n_assets
            for i in range(n_assets):
                if skip_delisted[i]:
                    continue
                asset = work_assets[i]
                bar = bars[i]
                trade = work_trades[i]
                bits = asset.tradability_bits
                bh_l2 = bar_has_book[i]
                cn_has_band = cn_has_band_v[i]
                cn_lower_px = cn_lower_v[i]
                cn_upper_px = cn_upper_v[i]
                cn_limit_ask_depth = cn_ask_depth_v[i]
                cn_limit_bid_depth = cn_bid_depth_v[i]

                open_ssr_trig = (
                    asset.market_id == V15_MARKET_US_EQ
                    and bar.open_px_i64 > 0
                    and bar.prev_close_px_i64 > 0
                    and bar.open_px_i64 * 10 <= bar.prev_close_px_i64 * 9
                )
                open_ssr_v[i] = open_ssr_trig

                desired = bar.target_delta_qty_micro
                exec_reason = V15_EXEC_NO_ORDER if desired == 0 else V15_EXEC_OK

                if (bits & TRAD_BIT_HALTED) != 0:
                    desired = 0
                    exec_reason = V15_EXEC_HALTED
                elif desired != 0 and bar.open_px_i64 <= 0:
                    desired = 0
                    exec_reason = V15_EXEC_HALTED
                elif desired > 0 and (bits & TRAD_BIT_BUY_EXEC) == 0:
                    desired = 0
                    exec_reason = V15_EXEC_SIDE_FORBIDDEN
                elif desired < 0 and (bits & TRAD_BIT_SELL_EXEC) == 0:
                    desired = 0
                    exec_reason = V15_EXEC_SIDE_FORBIDDEN
                elif desired != 0:
                    if asset.market_id == V15_MARKET_CN_A:
                        if desired > 0 and (bits & TRAD_BIT_LIMIT_UP) != 0:
                            desired = 0
                            exec_reason = V15_EXEC_LIMIT_UP
                        elif desired < 0 and (bits & TRAD_BIT_LIMIT_DOWN) != 0:
                            desired = 0
                            exec_reason = V15_EXEC_LIMIT_DOWN
                        elif desired < 0:
                            want_sell = -desired
                            if cn_limit_bid_depth >= 0 and want_sell > cn_limit_bid_depth:
                                want_sell = cn_limit_bid_depth
                                exec_reason = V15_EXEC_PARTIAL_CAP
                            allowed_sell = want_sell
                            if want_sell > asset.sellable_start_micro:
                                allowed_sell = asset.sellable_start_micro
                                exec_reason = V15_EXEC_CN_T1_LOCKED
                            lot_sold = cn_sellable_qty_micro_py(
                                allowed_sell,
                                asset.sellable_start_micro,
                                asset.lot_size_micro,
                                asset.min_order_micro,
                                asset.odd_lot_exit,
                            )
                            if lot_sold == 0 and exec_reason == V15_EXEC_OK:
                                exec_reason = V15_EXEC_LOT_OR_MIN_REJECT
                            desired = -lot_sold
                        else:
                            buy_cap = desired
                            if cn_limit_ask_depth >= 0 and buy_cap > cn_limit_ask_depth:
                                buy_cap = cn_limit_ask_depth
                                exec_reason = V15_EXEC_PARTIAL_CAP
                            lot = (
                                asset.lot_size_micro
                                if asset.lot_size_micro > 0
                                else QTY_MICRO_SCALE
                            )
                            rounded = (buy_cap // lot) * lot
                            if rounded < asset.min_order_micro:
                                rounded = 0
                            if rounded == 0 and exec_reason == V15_EXEC_OK:
                                exec_reason = V15_EXEC_LOT_OR_MIN_REJECT
                            desired = rounded
                    elif asset.market_id == V15_MARKET_US_EQ:
                        ssr_on = (
                            ((bits & TRAD_BIT_SSR_ACTIVE) != 0)
                            or (asset.ssr_countdown > 0)
                            or open_ssr_trig
                        )
                        if ssr_on and bar.uptick_flag == 0 and desired < 0:
                            max_sell = asset.qty_micro if asset.qty_micro > 0 else 0
                            if -desired > max_sell:
                                desired = -max_sell
                                exec_reason = V15_EXEC_SSR_BLOCKED

                    if desired < 0 and (bits & TRAD_BIT_SHORTABLE) == 0:
                        if asset.qty_micro + desired < 0:
                            max_close = asset.qty_micro if asset.qty_micro > 0 else 0
                            desired = -max_close
                            exec_reason = V15_EXEC_NOT_SHORTABLE

                    if desired != 0 and bar.max_part_qty_micro > 0:
                        abs_d = abs(desired)
                        if abs_d > bar.max_part_qty_micro:
                            capped = bar.max_part_qty_micro
                            if asset.market_id == V15_MARKET_CN_A:
                                lot = (
                                    asset.lot_size_micro
                                    if asset.lot_size_micro > 0
                                    else QTY_MICRO_SCALE
                                )
                                if desired > 0:
                                    capped = (capped // lot) * lot
                                    if capped < asset.min_order_micro:
                                        capped = 0
                                else:
                                    capped = cn_sellable_qty_micro_py(
                                        capped,
                                        asset.sellable_start_micro,
                                        asset.lot_size_micro,
                                        asset.min_order_micro,
                                        asset.odd_lot_exit,
                                    )
                            desired = capped if desired > 0 else -capped
                            if exec_reason == V15_EXEC_OK:
                                exec_reason = V15_EXEC_PARTIAL_CAP

                if desired != 0 and not _is_strictly_risk_reducing_py(asset.qty_micro, desired):
                    asset_mode = _resolve_asset_margin_mode_py(eff_margin_mode, asset.market_id)
                    other_mtm = 0
                    other_long = [0, 0, 0, 0]
                    other_short = [0, 0, 0, 0]
                    for j in range(n_assets):
                        if j == i or work_assets[j].qty_micro == 0:
                            continue
                        mj = (
                            pre_mark_v[j]
                            if pre_mark_v[j] > 0
                            else work_assets[j].last_valid_mark_px_i64
                        )
                        if mj <= 0:
                            return rollback(V15_SIM_UNVALUED_HOLDING)
                        pv = work_assets[j].qty_micro * mj
                        ok_om, other_mtm = checked_add_i128(other_mtm, pv)
                        if not ok_om:
                            return rollback(V15_SIM_ARITH_OVERFLOW)
                        mk = work_assets[j].market_id
                        apv = abs(pv)
                        if work_assets[j].qty_micro > 0:
                            ok_ol, other_long[mk] = _checked_add_u128_py(other_long[mk], apv)
                            if not ok_ol:
                                return rollback(V15_SIM_ARITH_OVERFLOW)
                        else:
                            ok_os, other_short[mk] = _checked_add_u128_py(other_short[mk], apv)
                            if not ok_os:
                                return rollback(V15_SIM_ARITH_OVERFLOW)

                    bk_obj = work_books[i] if work_books is not None else None

                    bp_ctx = (
                        eff_cfg,
                        asset,
                        bar,
                        bk_obj,
                        bh_l2,
                        cn_has_band,
                        cn_lower_px,
                        cn_upper_px,
                        asset_mode,
                        eff_margin_mode,
                        eff_max_lev,
                        cash_femto,
                        receivable_femto,
                        other_mtm,
                        other_long,
                        other_short,
                    )
                    full_st, full_ok = _eval_buying_power_cand_py(*bp_ctx, desired, True)
                    if full_st != V15_SIM_OK:
                        return rollback(full_st)
                    if not full_ok:
                        is_buy = desired > 0
                        abs_des = abs(desired)
                        lot_u = (
                            asset.lot_size_micro
                            if asset.lot_size_micro > 0
                            else (QTY_MICRO_SCALE if asset.market_id == V15_MARKET_CN_A else 1)
                        )
                        max_k = abs_des // lot_u
                        lo = 0
                        hi = max_k
                        best_k = 0
                        while lo <= hi:
                            mid = lo + ((hi - lo) >> 1)
                            if mid == 0:
                                lo = 1
                                continue
                            cand_abs = mid * lot_u
                            if cand_abs > I64_MAX:
                                hi = mid - 1
                                continue
                            cand_d = cand_abs if is_buy else -cand_abs
                            mst, mid_ok = _eval_buying_power_cand_py(*bp_ctx, cand_d, False)
                            if mst != V15_SIM_OK:
                                return rollback(mst)
                            if mid_ok:
                                best_k = mid
                                lo = mid + 1
                            else:
                                hi = mid - 1
                        best_abs = best_k * lot_u
                        if asset.market_id == V15_MARKET_CN_A and best_abs > 0:
                            if is_buy and best_abs < asset.min_order_micro:
                                best_abs = 0
                            elif not is_buy:
                                best_abs = cn_sellable_qty_micro_py(
                                    best_abs,
                                    asset.sellable_start_micro,
                                    asset.lot_size_micro,
                                    asset.min_order_micro,
                                    asset.odd_lot_exit,
                                )
                        elif best_abs == 0 and (
                            (asset.qty_micro > 0 and not is_buy) or (asset.qty_micro < 0 and is_buy)
                        ):
                            best_abs = min(abs_des, abs(asset.qty_micro))
                        desired = best_abs if is_buy else -best_abs
                        exec_reason = V15_EXEC_INSUFFICIENT_BUYING_POWER

                if desired != 0:
                    bk_obj = work_books[i] if work_books is not None else None
                    fst, exec_px, asset.ow_trans_q32, asset.ow_perm_q32 = _simulate_fill_px_py(
                        eff_cfg,
                        bar,
                        desired,
                        asset.qty_micro,
                        asset.ow_trans_q32,
                        asset.ow_perm_q32,
                        bk_obj,
                        bh_l2,
                        cn_has_band,
                        cn_lower_px,
                        cn_upper_px,
                        True,
                    )
                    if fst != V15_SIM_OK:
                        return rollback(fst)

                    notional = desired * exec_px
                    abs_notional = abs(notional)
                    side_tax = bar.buy_tax_ppb if desired > 0 else bar.sell_tax_ppb
                    ok_fr, fee_rate_ppb = checked_add_i64(bar.commission_ppb, side_tax)
                    if not ok_fr:
                        return rollback(V15_SIM_INVALID_ARGUMENT)
                    ok_fee, fee_u = mul_div_u128_ppb(abs_notional, fee_rate_ppb)
                    if not ok_fee or fee_u > I128_MAX:
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    fee_i = fee_u
                    ok_q, new_qty = checked_add_i64(asset.qty_micro, desired)
                    ok_c1, cash_femto = checked_sub_i128(cash_femto, notional)
                    ok_c2, cash_femto = checked_sub_i128(cash_femto, fee_i)
                    ok_fe, fees_femto = checked_add_i128(fees_femto, fee_i)
                    ok_to, turnover_femto = checked_add_i128(turnover_femto, abs_notional)
                    if not (ok_q and ok_c1 and ok_c2 and ok_fe and ok_to):
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    asset.qty_micro = new_qty

                    if asset.market_id == V15_MARKET_CN_A:
                        if desired > 0:
                            ok_lk, asset.locked_buy_qty_micro = checked_add_i64(
                                asset.locked_buy_qty_micro, desired
                            )
                            if not ok_lk:
                                return rollback(V15_SIM_ARITH_OVERFLOW)
                        else:
                            rem_sell = asset.sellable_start_micro + desired
                            asset.sellable_start_micro = rem_sell if rem_sell > 0 else 0
                    else:
                        asset.sellable_start_micro = asset.qty_micro

                    px_diff = exec_px - bar.open_px_i64
                    ok_ic, impact_cost = checked_mul_i128(desired, px_diff)
                    ok_it, impact_femto_total = checked_add_i128(impact_femto_total, impact_cost)
                    if not (ok_ic and ok_it):
                        return rollback(V15_SIM_ARITH_OVERFLOW)

                    if exec_px > 0:
                        asset.last_valid_mark_px_i64 = exec_px
                    trade.exec_qty_micro = desired
                    trade.exec_px_i64 = exec_px
                    trade.fee_femto = fee_i
                    trade.notional_femto = notional
                trade.reason = exec_reason

            # Phase B2: Close-of-bar mark, borrow fees, separated funding, SSR & MTM
            for i in range(n_assets):
                if skip_delisted[i]:
                    continue
                asset = work_assets[i]
                bar = bars[i]
                trade = work_trades[i]
                open_ssr_trig = open_ssr_v[i]

                if bar.close_px_i64 > 0:
                    effective_mark_px = bar.close_px_i64
                    asset.last_valid_mark_px_i64 = bar.close_px_i64
                    asset.mark_is_stale = 0
                elif asset.qty_micro != 0:
                    if ex_div_flags[i] and trade.exec_qty_micro == 0:
                        if bar.open_px_i64 > 0:
                            effective_mark_px = bar.open_px_i64
                            asset.last_valid_mark_px_i64 = bar.open_px_i64
                            asset.mark_is_stale = 1
                        elif asset.last_valid_mark_px_i64 > 0:
                            ok_adj, adj_px = checked_sub_i64(
                                asset.last_valid_mark_px_i64, bar.dividend_px_i64
                            )
                            if not ok_adj or adj_px <= 0:
                                return rollback(V15_SIM_UNVALUED_HOLDING)
                            effective_mark_px = adj_px
                            asset.last_valid_mark_px_i64 = adj_px
                            asset.mark_is_stale = 1
                        else:
                            return rollback(V15_SIM_UNVALUED_HOLDING)
                    elif asset.last_valid_mark_px_i64 > 0:
                        effective_mark_px = asset.last_valid_mark_px_i64
                        asset.mark_is_stale = 1
                    else:
                        return rollback(V15_SIM_UNVALUED_HOLDING)
                else:
                    effective_mark_px = 0
                    asset.mark_is_stale = 0
                close_mark_v[i] = effective_mark_px

                if asset.qty_micro < 0 and bar.borrow_rate_ppb > 0 and effective_mark_px > 0:
                    short_notional = abs(asset.qty_micro * effective_mark_px)
                    ok_b, borrow_u = mul_div_u128_ppb(short_notional, bar.borrow_rate_ppb)
                    if not ok_b or borrow_u > I128_MAX:
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    ok_c, cash_femto = checked_sub_i128(cash_femto, borrow_u)
                    ok_fe, fees_femto = checked_add_i128(fees_femto, borrow_u)
                    ok_bf, borrow_fees_femto = checked_add_i128(borrow_fees_femto, borrow_u)
                    if not (ok_c and ok_fe and ok_bf):
                        return rollback(V15_SIM_ARITH_OVERFLOW)

                if (
                    asset.market_id == V15_MARKET_CRYPTO_24X7
                    and asset.qty_micro != 0
                    and bar.funding_rate_ppb != 0
                    and effective_mark_px > 0
                ):
                    signed_notional = asset.qty_micro * effective_mark_px
                    ok_f, funding_i = mul_div_i128_ppb(signed_notional, bar.funding_rate_ppb)
                    if not ok_f:
                        return rollback(V15_SIM_ARITH_OVERFLOW)
                    ok_c, cash_femto = checked_sub_i128(cash_femto, funding_i)
                    ok_fp, funding_pnl_femto = checked_add_i128(funding_pnl_femto, funding_i)
                    if not (ok_c and ok_fp):
                        return rollback(V15_SIM_ARITH_OVERFLOW)

                if asset.market_id == V15_MARKET_US_EQ:
                    low_trig = _bar_intraday_low_breached_ssr_py(bar)
                    close_trig = (
                        bar.prev_close_px_i64 > 0
                        and bar.close_px_i64 > 0
                        and bar.close_px_i64 * 10 <= bar.prev_close_px_i64 * 9
                    )
                    if open_ssr_trig or low_trig or close_trig:
                        asset.ssr_countdown = 1
                    elif bar.new_session_day != 0 and asset.ssr_countdown > 0:
                        asset.ssr_countdown -= 1

                if asset.qty_micro != 0:
                    ok_m, mtm_femto = checked_add_i128(
                        mtm_femto, asset.qty_micro * effective_mark_px
                    )
                    if not ok_m:
                        return rollback(V15_SIM_ARITH_OVERFLOW)

            if cash_femto < 0 and any_new_session_day:
                ok_mi, int_u = mul_div_u128_ppb(abs(cash_femto), DEFAULT_MARGIN_DEBIT_DAILY_PPB)
                if not ok_mi or int_u > I128_MAX:
                    return rollback(V15_SIM_ARITH_OVERFLOW)
                if int_u > 0:
                    ok_c, cash_femto = checked_sub_i128(cash_femto, int_u)
                    ok_fe, fees_femto = checked_add_i128(fees_femto, int_u)
                    ok_m2, margin_interest_femto = checked_add_i128(margin_interest_femto, int_u)
                    if not (ok_c and ok_fe and ok_m2):
                        return rollback(V15_SIM_ARITH_OVERFLOW)

            def _compute_post_maint() -> tuple[bool, int, int, int, list[int], list[int]]:
                ok_e1, eq = checked_add_i128(cash_femto, receivable_femto)
                ok_e2, eq = checked_add_i128(eq, mtm_femto)
                if not (ok_e1 and ok_e2):
                    return False, 0, 0, 0, [0, 0, 0, 0], [0, 0, 0, 0]
                lm = [0, 0, 0, 0]
                sm = [0, 0, 0, 0]
                for j in range(n_assets):
                    if work_assets[j].qty_micro == 0:
                        continue
                    apv = abs(work_assets[j].qty_micro * close_mark_v[j])
                    mk = work_assets[j].market_id
                    if work_assets[j].qty_micro > 0:
                        ok_l, lm[mk] = _checked_add_u128_py(lm[mk], apv)
                        if not ok_l:
                            return False, 0, 0, 0, lm, sm
                    else:
                        ok_s, sm[mk] = _checked_add_u128_py(sm[mk], apv)
                        if not ok_s:
                            return False, 0, 0, 0, lm, sm
                ok_cg, c_gross = _checked_add_u128_py(
                    lm[V15_MARKET_CRYPTO_24X7], sm[V15_MARKET_CRYPTO_24X7]
                )
                if not ok_cg:
                    return False, 0, 0, 0, lm, sm
                ok_mr, _, m_req = _compute_portfolio_margin_reqs_py(
                    eff_margin_mode, eff_max_lev, lm, sm
                )
                return ok_mr, eq, m_req, c_gross, lm, sm

            ok_pm, post_eq, maint_req, crypto_gross, l_mkt, s_mkt = _compute_post_maint()
            if not ok_pm:
                return rollback(V15_SIM_ARITH_OVERFLOW)

            if post_eq <= 0:
                is_bankrupt = 1
                margin_call_active = 1
                (
                    ast,
                    cash_femto,
                    receivable_femto,
                    fees_femto,
                    turnover_femto,
                    mtm_femto,
                    ruin_writeoff_femto,
                ) = _absorb_bankruptcy_py(
                    work_assets,
                    bars,
                    close_mark_v,
                    work_trades,
                    V15_EXEC_MARGIN_LIQUIDATION,
                    cash_femto,
                    receivable_femto,
                    fees_femto,
                    turnover_femto,
                    mtm_femto,
                    ruin_writeoff_femto,
                )
                if ast != V15_SIM_OK:
                    return rollback(ast)
            elif post_eq < maint_req:
                margin_call_active = 1
                max_rounds = 64 + 2 * n_assets
                for rnd in range(max_rounds):
                    if post_eq <= 0 or post_eq >= maint_req:
                        break
                    cands: list[tuple[int, int, int]] = []
                    for j in range(n_assets):
                        aj = work_assets[j]
                        am = _resolve_asset_margin_mode_py(eff_margin_mode, aj.market_id)
                        if (
                            am == V15_MARGIN_CASH
                            or aj.qty_micro == 0
                            or skip_delisted[j]
                            or (aj.tradability_bits & TRAD_BIT_HALTED) != 0
                            or bars[j].close_px_i64 <= 0
                            or close_mark_v[j] <= 0
                        ):
                            continue
                        if aj.market_id == V15_MARKET_CN_A and aj.sellable_start_micro <= 0:
                            continue
                        abs_qj = abs(aj.qty_micro)
                        if _round_liq_qty_py(aj, abs_qj, abs_qj) == 0:
                            continue
                        apv = abs(aj.qty_micro * close_mark_v[j])
                        cands.append((-apv, aj.asset_uid, j))
                    if not cands:
                        break
                    cands.sort()

                    deficit = maint_req - post_eq
                    progressed = False

                    for _, _, c_idx in cands:
                        mk = work_assets[c_idx].market_id
                        amode = _resolve_asset_margin_mode_py(eff_margin_mode, mk)

                        if amode == V15_MARGIN_PORTFOLIO:
                            long_pos = -1
                            short_pos = -1
                            for k, (_, _, k_idx) in enumerate(cands):
                                if work_assets[k_idx].market_id != mk:
                                    continue
                                if work_assets[k_idx].qty_micro > 0 and long_pos < 0:
                                    long_pos = k
                                elif work_assets[k_idx].qty_micro < 0 and short_pos < 0:
                                    short_pos = k
                            long_n = l_mkt[mk]
                            short_n = s_mkt[mk]
                            has_long = long_pos >= 0
                            has_short = short_pos >= 0
                            dom_long = long_n > short_n
                            dom_short = short_n > long_n

                            if (dom_long and has_long) or (dom_short and has_short):
                                cd = cands[long_pos] if dom_long else cands[short_pos]
                                cd_idx = cd[2]
                                ad = work_assets[cd_idx]
                                px_d = close_mark_v[cd_idx]
                                lot_d = (
                                    ad.lot_size_micro
                                    if ad.lot_size_micro > 0
                                    else (QTY_MICRO_SCALE if ad.market_id == V15_MARKET_CN_A else 1)
                                )
                                one_lot_not_d = min(U128_MAX, lot_d * px_d)
                                imb = (long_n - short_n) if dom_long else (short_n - long_n)
                                opp_exists = has_short if dom_long else has_long
                                if imb >= one_lot_not_d or not opp_exists:
                                    ok_f, fee_ppb = _exit_fee_ppb_for_asset_py(ad, bars[cd_idx])
                                    if not ok_f:
                                        return rollback(V15_SIM_INVALID_ARGUMENT)
                                    abs_qd = abs(ad.qty_micro)
                                    pm_net_mmr = 150_000_000
                                    if fee_ppb >= pm_net_mmr or rnd >= 16:
                                        want_q = abs_qd
                                    else:
                                        need_not = _ceil_notional_for_deficit_py(
                                            deficit, pm_net_mmr - fee_ppb
                                        )
                                        if opp_exists and need_not > imb:
                                            k_lots = imb // one_lot_not_d
                                            want_q = min(U128_MAX, k_lots * lot_d)
                                        else:
                                            want_q = _ceil_div_int(need_not, px_d)
                                        if rnd >= 2 and not opp_exists and want_q < abs_qd:
                                            want_q = min(abs_qd, want_q * 2)
                                    close_abs = _round_liq_qty_py(ad, want_q, abs_qd)
                                    if close_abs > 0:
                                        lq = -close_abs if ad.qty_micro > 0 else close_abs
                                        (
                                            lst,
                                            cash_femto,
                                            fees_femto,
                                            turnover_femto,
                                            mtm_femto,
                                        ) = _apply_forced_close_trade_py(
                                            ad,
                                            bars[cd_idx],
                                            work_trades[cd_idx],
                                            lq,
                                            px_d,
                                            V15_EXEC_MARGIN_LIQUIDATION,
                                            cash_femto,
                                            fees_femto,
                                            turnover_femto,
                                            mtm_femto,
                                            True,
                                        )
                                        if lst != V15_SIM_OK:
                                            return rollback(lst)
                                        progressed = True
                                        break

                            if has_long and has_short:
                                cl = cands[long_pos]
                                cs = cands[short_pos]
                                cl_idx, cs_idx = cl[2], cs[2]
                                al, as_ = work_assets[cl_idx], work_assets[cs_idx]
                                px_l, px_s = close_mark_v[cl_idx], close_mark_v[cs_idx]
                                abs_ql, abs_qs = abs(al.qty_micro), abs(as_.qty_micro)
                                ok_fl, fl = _exit_fee_ppb_for_asset_py(al, bars[cl_idx])
                                ok_fs, fs = _exit_fee_ppb_for_asset_py(as_, bars[cs_idx])
                                if not (ok_fl and ok_fs):
                                    return rollback(V15_SIM_INVALID_ARGUMENT)
                                pair_fee = fl + fs
                                pm_hedged_mmr = 100_000_000
                                if pair_fee >= pm_hedged_mmr or rnd >= 16:
                                    want_ql, want_qs = abs_ql, abs_qs
                                else:
                                    pair_not = _ceil_notional_for_deficit_py(
                                        deficit, pm_hedged_mmr - pair_fee
                                    )
                                    max_pair_not = min(-cl[0], -cs[0])
                                    if rnd >= 1:
                                        lot_l = (
                                            al.lot_size_micro
                                            if al.lot_size_micro > 0
                                            else (
                                                QTY_MICRO_SCALE
                                                if al.market_id == V15_MARKET_CN_A
                                                else 1
                                            )
                                        )
                                        lot_s = (
                                            as_.lot_size_micro
                                            if as_.lot_size_micro > 0
                                            else (
                                                QTY_MICRO_SCALE
                                                if as_.market_id == V15_MARKET_CN_A
                                                else 1
                                            )
                                        )
                                        pad = max(
                                            min(U128_MAX, lot_l * px_l),
                                            min(U128_MAX, lot_s * px_s),
                                        )
                                        pair_not = min(U128_MAX, pair_not + pad)
                                    if rnd >= 2 and pair_not < max_pair_not:
                                        pair_not = min(max_pair_not, pair_not * 2)
                                    pair_not = min(pair_not, max_pair_not)
                                    want_ql = _ceil_div_int(pair_not, px_l)
                                    want_qs = _ceil_div_int(pair_not, px_s)
                                q_l = _round_liq_qty_py(al, want_ql, abs_ql)
                                q_s = _round_liq_qty_py(as_, want_qs, abs_qs)
                                if q_l > 0:
                                    (
                                        lst_l,
                                        cash_femto,
                                        fees_femto,
                                        turnover_femto,
                                        mtm_femto,
                                    ) = _apply_forced_close_trade_py(
                                        al,
                                        bars[cl_idx],
                                        work_trades[cl_idx],
                                        -q_l,
                                        px_l,
                                        V15_EXEC_MARGIN_LIQUIDATION,
                                        cash_femto,
                                        fees_femto,
                                        turnover_femto,
                                        mtm_femto,
                                        True,
                                    )
                                    if lst_l != V15_SIM_OK:
                                        return rollback(lst_l)
                                if q_s > 0:
                                    (
                                        lst_s,
                                        cash_femto,
                                        fees_femto,
                                        turnover_femto,
                                        mtm_femto,
                                    ) = _apply_forced_close_trade_py(
                                        as_,
                                        bars[cs_idx],
                                        work_trades[cs_idx],
                                        q_s,
                                        px_s,
                                        V15_EXEC_MARGIN_LIQUIDATION,
                                        cash_femto,
                                        fees_femto,
                                        turnover_femto,
                                        mtm_femto,
                                        True,
                                    )
                                    if lst_s != V15_SIM_OK:
                                        return rollback(lst_s)
                                if q_l > 0 or q_s > 0:
                                    progressed = True
                                    break
                            continue

                        aj = work_assets[c_idx]
                        px = close_mark_v[c_idx]
                        abs_q = abs(aj.qty_micro)
                        ok_f, fee_ppb = _exit_fee_ppb_for_asset_py(aj, bars[c_idx])
                        if not ok_f:
                            return rollback(V15_SIM_INVALID_ARGUMENT)
                        if amode == V15_MARGIN_REG_T:
                            mmr_ppb = 250_000_000 if aj.qty_micro > 0 else 300_000_000
                        elif amode == V15_MARGIN_CRYPTO_PERP:
                            mmr_ppb = _crypto_mmr_ppb_py(crypto_gross)
                        else:
                            mmr_ppb = 0
                        if fee_ppb >= mmr_ppb or rnd >= 16:
                            want_q = abs_q
                        else:
                            target_not = _ceil_notional_for_deficit_py(deficit, mmr_ppb - fee_ppb)
                            want_q = _ceil_div_int(target_not, px)
                            if amode == V15_MARGIN_CRYPTO_PERP:
                                min_partial = _ceil_div_int(abs_q, 4)
                                if want_q < min_partial:
                                    want_q = min_partial
                            if rnd >= 2 and want_q < abs_q:
                                want_q = min(abs_q, want_q * 2)
                        close_abs = _round_liq_qty_py(aj, want_q, abs_q)
                        if close_abs == 0:
                            continue
                        liq_qty = -close_abs if aj.qty_micro > 0 else close_abs
                        lst, cash_femto, fees_femto, turnover_femto, mtm_femto = (
                            _apply_forced_close_trade_py(
                                aj,
                                bars[c_idx],
                                work_trades[c_idx],
                                liq_qty,
                                px,
                                V15_EXEC_MARGIN_LIQUIDATION,
                                cash_femto,
                                fees_femto,
                                turnover_femto,
                                mtm_femto,
                                True,
                            )
                        )
                        if lst != V15_SIM_OK:
                            return rollback(lst)
                        progressed = True
                        break

                    if not progressed:
                        break
                    ok_pm, post_eq, maint_req, crypto_gross, l_mkt, s_mkt = _compute_post_maint()
                    if not ok_pm:
                        return rollback(V15_SIM_ARITH_OVERFLOW)

                if post_eq <= 0:
                    is_bankrupt = 1
                    (
                        ast,
                        cash_femto,
                        receivable_femto,
                        fees_femto,
                        turnover_femto,
                        mtm_femto,
                        ruin_writeoff_femto,
                    ) = _absorb_bankruptcy_py(
                        work_assets,
                        bars,
                        close_mark_v,
                        work_trades,
                        V15_EXEC_MARGIN_LIQUIDATION,
                        cash_femto,
                        receivable_femto,
                        fees_femto,
                        turnover_femto,
                        mtm_femto,
                        ruin_writeoff_femto,
                    )
                    if ast != V15_SIM_OK:
                        return rollback(ast)

    ok_n1, nav_femto = checked_add_i128(cash_femto, receivable_femto)
    ok_n2, nav_femto = checked_add_i128(nav_femto, mtm_femto)
    if not (ok_n1 and ok_n2):
        return rollback(V15_SIM_ARITH_OVERFLOW)

    for wa in work_assets:
        for k in range(DIV_RECEIVABLE_SLOTS):
            if wa.div_receivables[k].corp_event_id == 0:
                wa.div_receivables[k] = DividendReceivableSlotPy()
        hcnt = min(wa.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS)
        for j in range(hcnt, CORP_EVENT_HISTORY_SLOTS):
            wa.corp_event_history[j] = CorpEventRecordPy()

    if books is not None and work_books is not None:
        for i in range(n_assets):
            books[i] = work_books[i]

    next_acc = AccountStateV3Py(
        cash_femto=cash_femto,
        receivable_femto=receivable_femto,
        fees_femto=fees_femto,
        turnover_femto=turnover_femto,
        nav_femto=nav_femto,
        realized_impact_femto=impact_femto_total,
        last_committed_avail_ts_ns=cfg.close_ts_ns,
        has_committed_avail_ts=1,
        next_philox_step_idx=cfg.step_idx + 1,
        cfg_rho_ow_step_q32=cfg.rho_ow_step_q32,
        cfg_rho_refill_q32=cfg.rho_refill_q32,
        cfg_ow_lambda_trans_q32=cfg.ow_lambda_trans_q32,
        cfg_ow_lambda_perm_q32=cfg.ow_lambda_perm_q32,
        cfg_world_seed=cfg.world_seed,
        cfg_env_id=cfg.env_id,
        cfg_strict_depl_overflow=_check_u8_flag(
            cfg.strict_depl_overflow, "cfg.strict_depl_overflow"
        ),
        cfg_enforce_margin_and_bankruptcy=1 if strict_mode else 0,
        margin_mode=eff_margin_mode if strict_mode else 0,
        max_leverage_x=eff_max_lev if strict_mode else 0,
        is_bankrupt=is_bankrupt if strict_mode else 0,
        margin_call_active=margin_call_active if strict_mode else 0,
        cfg_ow_impact_mode=eff_ow_impact_mode,
        funding_pnl_femto=funding_pnl_femto,
        borrow_fees_femto=borrow_fees_femto,
        margin_interest_femto=margin_interest_femto,
        div_cash_femto=div_cash_femto,
        realized_ruin_writeoff_femto=ruin_writeoff_femto,
    )
    return V15_SIM_OK, work_assets, next_acc, work_trades


def sha256_state_digest_py(
    assets: Sequence[AssetStateV3Py],
    account: AccountStateV3Py,
    trades: Sequence[TradeOutputV3Py],
    books: Sequence[FlatBookL2Py] | None = None,
) -> bytes:
    """Bit-for-bit Python mirror of C++20 `v15_sha256_full_state_digest` (P1-1 + 10B-P1-10)."""
    n_assets = len(assets)
    if len(trades) != n_assets:
        raise ValueError(f"trades length {len(trades)} != assets length {n_assets}")
    if books is not None and len(books) != n_assets:
        raise ValueError(f"books length {len(books)} != assets length {n_assets}")
    _check_u32(n_assets, "n_assets")

    h = hashlib.sha256()
    h.update(struct.pack("<IB", n_assets, 1))

    def put_i128(val: int) -> None:
        lo, hi = i128_to_wire(val)
        h.update(struct.pack("<Qq", lo, hi))

    put_i128(account.cash_femto)
    put_i128(account.receivable_femto)
    put_i128(account.fees_femto)
    put_i128(account.turnover_femto)
    put_i128(account.nav_femto)
    put_i128(account.realized_impact_femto)
    h.update(
        struct.pack(
            "<qQQQQQIIBB",
            _check_i64(account.last_committed_avail_ts_ns, "acc.last_committed_avail_ts_ns"),
            _check_u64(account.next_philox_step_idx, "acc.next_philox_step_idx"),
            _check_u64(account.cfg_rho_ow_step_q32, "acc.cfg_rho_ow_step_q32"),
            _check_u64(account.cfg_rho_refill_q32, "acc.cfg_rho_refill_q32"),
            _check_u64(account.cfg_ow_lambda_trans_q32, "acc.cfg_ow_lambda_trans_q32"),
            _check_u64(account.cfg_ow_lambda_perm_q32, "acc.cfg_ow_lambda_perm_q32"),
            _check_u32(account.cfg_world_seed, "acc.cfg_world_seed"),
            _check_u32(account.cfg_env_id, "acc.cfg_env_id"),
            _check_u8_flag(account.cfg_strict_depl_overflow, "acc.cfg_strict_depl_overflow"),
            _check_u8_flag(account.has_committed_avail_ts, "acc.has_committed_avail_ts"),
        )
    )
    if account.cfg_enforce_margin_and_bankruptcy != 0:
        h.update(
            struct.pack(
                "<BBBBB",
                _check_u8_flag(
                    account.cfg_enforce_margin_and_bankruptcy,
                    "acc.cfg_enforce_margin_and_bankruptcy",
                ),
                _check_u8(account.margin_mode, "acc.margin_mode"),
                _check_u8(account.max_leverage_x, "acc.max_leverage_x"),
                _check_u8_flag(account.is_bankrupt, "acc.is_bankrupt"),
                _check_u8_flag(account.margin_call_active, "acc.margin_call_active"),
            )
        )
    if account.cfg_ow_impact_mode != 0:
        h.update(
            struct.pack(
                "<B",
                _check_u8(account.cfg_ow_impact_mode, "acc.cfg_ow_impact_mode"),
            )
        )
    h.update(struct.pack("<B", 1 if books is not None else 0))

    for i in range(n_assets):
        a = assets[i]
        if (
            len(a.div_receivables) != DIV_RECEIVABLE_SLOTS
            or len(a.corp_event_history) != CORP_EVENT_HISTORY_SLOTS
        ):
            raise ValueError(
                f"asset[{i}] has invalid div_receivables/corp_event_history slot count"
            )
        if (
            isinstance(a.corp_event_history_count, bool)
            or not isinstance(a.corp_event_history_count, int)
            or not (0 <= a.corp_event_history_count <= CORP_EVENT_HISTORY_SLOTS)
        ):
            raise OverflowError(
                f"asset[{i}].corp_event_history_count out of range: {a.corp_event_history_count!r}"
            )
        h.update(
            struct.pack(
                "<qqqqqqqqqQQQIHBBBBBB",
                _check_i64(a.asset_uid, "asset.asset_uid"),
                _check_i64(a.qty_micro, "asset.qty_micro"),
                _check_i64(a.locked_buy_qty_micro, "asset.locked_buy_qty_micro"),
                _check_i64(a.sellable_start_micro, "asset.sellable_start_micro"),
                _check_i64(a.ow_trans_q32, "asset.ow_trans_q32"),
                _check_i64(a.ow_perm_q32, "asset.ow_perm_q32"),
                _check_i64(a.lot_size_micro, "asset.lot_size_micro"),
                _check_i64(a.min_order_micro, "asset.min_order_micro"),
                _check_i64(a.last_valid_mark_px_i64, "asset.last_valid_mark_px_i64"),
                _check_u64(a.listing_epoch_id, "asset.listing_epoch_id"),
                _check_u64(a.settled_range_lo, "asset.settled_range_lo"),
                _check_u64(a.settled_range_hi, "asset.settled_range_hi"),
                _check_u32(a.settled_range_ccy, "asset.settled_range_ccy"),
                _check_u16(a.tradability_bits, "asset.tradability_bits"),
                _check_u8(a.market_id, "asset.market_id"),
                _check_u8(a.board_type, "asset.board_type"),
                _check_u8_flag(a.odd_lot_exit, "asset.odd_lot_exit"),
                _check_u8(a.ssr_countdown, "asset.ssr_countdown"),
                _check_u8_flag(a.delisted_permanently, "asset.delisted_permanently"),
                _check_u8_flag(a.mark_is_stale, "asset.mark_is_stale"),
            )
        )
        for k in range(DIV_RECEIVABLE_SLOTS):
            s = a.div_receivables[k]
            h.update(
                struct.pack(
                    "<Qqq",
                    _check_u64(s.corp_event_id, "div_slot.corp_event_id"),
                    _check_i64(s.ex_qty_micro, "div_slot.ex_qty_micro"),
                    _check_i64(s.per_share_px_i64, "div_slot.per_share_px_i64"),
                )
            )
            put_i128(s.amount_femto)
            h.update(
                struct.pack(
                    "<IB",
                    _check_u32(s.currency_id, "div_slot.currency_id"),
                    _check_u8_flag(s.settled, "div_slot.settled"),
                )
            )
        hcnt = a.corp_event_history_count
        h.update(struct.pack("<I", hcnt))
        for j in range(hcnt):
            rec = a.corp_event_history[j]
            h.update(
                struct.pack(
                    "<QIB",
                    _check_u64(rec.corp_event_id, "hist.corp_event_id"),
                    _check_u32(rec.currency_id, "hist.currency_id"),
                    _check_u8(rec.kind_flags, "hist.kind_flags"),
                )
            )

        t = trades[i]
        h.update(
            struct.pack(
                "<qq",
                _check_i64(t.exec_qty_micro, "trade.exec_qty_micro"),
                _check_i64(t.exec_px_i64, "trade.exec_px_i64"),
            )
        )
        put_i128(t.fee_femto)
        put_i128(t.notional_femto)
        h.update(
            struct.pack(
                "<II",
                _check_u32(t.reason, "trade.reason"),
                _check_u32(t.philox_w0, "trade.philox_w0"),
            )
        )

        if books is not None:
            bk = books[i]
            if (
                len(bk.bid_px_i64) != BOOK_MAX_LEVELS
                or len(bk.bid_qty_i64) != BOOK_MAX_LEVELS
                or len(bk.ask_px_i64) != BOOK_MAX_LEVELS
                or len(bk.ask_qty_i64) != BOOK_MAX_LEVELS
                or len(bk.depl_key) != DEPL_TABLE_SLOTS
                or len(bk.depl_qty_i64) != DEPL_TABLE_SLOTS
                or len(bk.depl_ts_ns) != DEPL_TABLE_SLOTS
                or len(bk.overflow_shadow_depl_i64) != 2
                or len(bk.overflow_ts_ns) != 2
                or len(bk.extreme_px_i64) != 2
            ):
                raise ValueError(f"books[{i}] has invalid wire array length")
            for lv in range(BOOK_MAX_LEVELS):
                h.update(
                    struct.pack(
                        "<qqqq",
                        _check_i64(bk.bid_px_i64[lv], "book.bid_px_i64"),
                        _check_i64(bk.bid_qty_i64[lv], "book.bid_qty_i64"),
                        _check_i64(bk.ask_px_i64[lv], "book.ask_px_i64"),
                        _check_i64(bk.ask_qty_i64[lv], "book.ask_qty_i64"),
                    )
                )
            for s_idx in range(DEPL_TABLE_SLOTS):
                h.update(
                    struct.pack(
                        "<Qqq",
                        _check_u64(bk.depl_key[s_idx], "book.depl_key"),
                        _check_i64(bk.depl_qty_i64[s_idx], "book.depl_qty_i64"),
                        _check_i64(bk.depl_ts_ns[s_idx], "book.depl_ts_ns"),
                    )
                )
            for sd in range(2):
                h.update(
                    struct.pack(
                        "<qqq",
                        _check_i64(bk.overflow_shadow_depl_i64[sd], "book.overflow_shadow"),
                        _check_i64(bk.overflow_ts_ns[sd], "book.overflow_ts_ns"),
                        _check_i64(bk.extreme_px_i64[sd], "book.extreme_px_i64"),
                    )
                )
            h.update(
                struct.pack(
                    "<qqQqB",
                    _check_i64(bk.ow_trans_q32, "book.ow_trans_q32"),
                    _check_i64(bk.ow_perm_q32, "book.ow_perm_q32"),
                    _check_u64(bk.quote_seq_no, "book.quote_seq_no"),
                    _check_i64(bk.last_ts_ns, "book.last_ts_ns"),
                    _check_u8_flag(bk.has_committed_ts, "book.has_committed_ts"),
                )
            )

    return h.digest()


# ---------------------------------------------------------------------------
# Naturally 8-Byte Aligned Zero-Copy ctypes Bridge (P0-2)
# ---------------------------------------------------------------------------
class CTypesI128Wire(ct.Structure):
    _fields_ = [("lo", ct.c_uint64), ("hi", ct.c_int64)]

    @classmethod
    def from_int(cls, val: int) -> CTypesI128Wire:
        _check_i128(val, "i128")
        lo, hi = i128_to_wire(val)
        return cls(lo=lo, hi=hi)

    def to_int(self) -> int:
        return wire_to_i128(int(self.lo), int(self.hi))


class CTypesDividendReceivableSlot(ct.Structure):
    _fields_ = [
        ("corp_event_id", ct.c_uint64),
        ("ex_qty_micro", ct.c_int64),
        ("per_share_px_i64", ct.c_int64),
        ("amount_femto", CTypesI128Wire),
        ("currency_id", ct.c_uint32),
        ("settled", ct.c_uint8),
        ("reserved", ct.c_uint8 * 3),
    ]


class CTypesCorpEventRecord(ct.Structure):
    _fields_ = [
        ("corp_event_id", ct.c_uint64),
        ("currency_id", ct.c_uint32),
        ("kind_flags", ct.c_uint8),
        ("reserved", ct.c_uint8 * 3),
    ]


class CTypesFlatBookL2(ct.Structure):
    _fields_ = [
        ("bid_px_i64", ct.c_int64 * BOOK_MAX_LEVELS),
        ("bid_qty_i64", ct.c_int64 * BOOK_MAX_LEVELS),
        ("ask_px_i64", ct.c_int64 * BOOK_MAX_LEVELS),
        ("ask_qty_i64", ct.c_int64 * BOOK_MAX_LEVELS),
        ("depl_key", ct.c_uint64 * DEPL_TABLE_SLOTS),
        ("depl_qty_i64", ct.c_int64 * DEPL_TABLE_SLOTS),
        ("depl_ts_ns", ct.c_int64 * DEPL_TABLE_SLOTS),
        ("overflow_shadow_depl_i64", ct.c_int64 * 2),
        ("overflow_ts_ns", ct.c_int64 * 2),
        ("extreme_px_i64", ct.c_int64 * 2),
        ("ow_trans_q32", ct.c_int64),
        ("ow_perm_q32", ct.c_int64),
        ("quote_seq_no", ct.c_uint64),
        ("last_ts_ns", ct.c_int64),
        ("has_committed_ts", ct.c_uint8),
        ("reserved", ct.c_uint8 * 7),
    ]


class CTypesAssetStateV3(ct.Structure):
    _fields_ = [
        ("asset_uid", ct.c_int64),
        ("qty_micro", ct.c_int64),
        ("locked_buy_qty_micro", ct.c_int64),
        ("sellable_start_micro", ct.c_int64),
        ("ow_trans_q32", ct.c_int64),
        ("ow_perm_q32", ct.c_int64),
        ("lot_size_micro", ct.c_int64),
        ("min_order_micro", ct.c_int64),
        ("last_valid_mark_px_i64", ct.c_int64),
        ("listing_epoch_id", ct.c_uint64),
        ("settled_range_lo", ct.c_uint64),
        ("settled_range_hi", ct.c_uint64),
        ("div_receivables", CTypesDividendReceivableSlot * DIV_RECEIVABLE_SLOTS),
        ("corp_event_history", CTypesCorpEventRecord * CORP_EVENT_HISTORY_SLOTS),
        ("corp_event_history_count", ct.c_uint32),
        ("settled_range_ccy", ct.c_uint32),
        ("tradability_bits", ct.c_uint16),
        ("market_id", ct.c_uint8),
        ("board_type", ct.c_uint8),
        ("odd_lot_exit", ct.c_uint8),
        ("ssr_countdown", ct.c_uint8),
        ("delisted_permanently", ct.c_uint8),
        ("mark_is_stale", ct.c_uint8),
    ]


class CTypesBarInputV3(ct.Structure):
    _fields_ = [
        ("prev_close_px_i64", ct.c_int64),
        ("open_px_i64", ct.c_int64),
        ("close_px_i64", ct.c_int64),
        ("adv_micro", ct.c_int64),
        ("sigma_q32", ct.c_int64),
        ("dividend_px_i64", ct.c_int64),
        ("pay_dividend_px_i64", ct.c_int64),
        ("delist_recovery_px_i64", ct.c_int64),
        ("borrow_rate_ppb", ct.c_int64),
        ("funding_rate_ppb", ct.c_int64),
        ("buy_tax_ppb", ct.c_int64),
        ("sell_tax_ppb", ct.c_int64),
        ("commission_ppb", ct.c_int64),
        ("target_delta_qty_micro", ct.c_int64),
        ("max_part_qty_micro", ct.c_int64),
        ("ex_corp_event_id", ct.c_uint64),
        ("pay_corp_event_id", ct.c_uint64),
        ("currency_id", ct.c_uint32),
        ("bar_tradability_bits", ct.c_uint16),
        ("uptick_flag", ct.c_uint8),
        ("new_session_day", ct.c_uint8),
        ("has_book_l2", ct.c_uint8),
        ("has_contra_depth_at_limit", ct.c_uint8),
        ("allow_relist", ct.c_uint8),
        ("ssr_low_flags", ct.c_uint8),
        ("reserved", ct.c_uint8 * 4),
    ]


class CTypesAccountStateV3(ct.Structure):
    _fields_ = [
        ("cash_femto", CTypesI128Wire),
        ("receivable_femto", CTypesI128Wire),
        ("fees_femto", CTypesI128Wire),
        ("turnover_femto", CTypesI128Wire),
        ("nav_femto", CTypesI128Wire),
        ("realized_impact_femto", CTypesI128Wire),
        ("last_committed_avail_ts_ns", ct.c_int64),
        ("next_philox_step_idx", ct.c_uint64),
        ("cfg_rho_ow_step_q32", ct.c_uint64),
        ("cfg_rho_refill_q32", ct.c_uint64),
        ("cfg_ow_lambda_trans_q32", ct.c_uint64),
        ("cfg_ow_lambda_perm_q32", ct.c_uint64),
        ("cfg_world_seed", ct.c_uint32),
        ("cfg_env_id", ct.c_uint32),
        ("cfg_strict_depl_overflow", ct.c_uint8),
        ("has_committed_avail_ts", ct.c_uint8),
        ("cfg_enforce_margin_and_bankruptcy", ct.c_uint8),
        ("margin_mode", ct.c_uint8),
        ("max_leverage_x", ct.c_uint8),
        ("is_bankrupt", ct.c_uint8),
        ("margin_call_active", ct.c_uint8),
        ("cfg_ow_impact_mode", ct.c_uint8),
    ]


class CTypesAccountExtV3(ct.Structure):
    _fields_ = [
        ("funding_pnl_femto", CTypesI128Wire),
        ("borrow_fees_femto", CTypesI128Wire),
        ("margin_interest_femto", CTypesI128Wire),
        ("div_cash_femto", CTypesI128Wire),
        ("realized_ruin_writeoff_femto", CTypesI128Wire),
    ]


class CTypesTradeOutputV3(ct.Structure):
    _fields_ = [
        ("exec_qty_micro", ct.c_int64),
        ("exec_px_i64", ct.c_int64),
        ("fee_femto", CTypesI128Wire),
        ("notional_femto", CTypesI128Wire),
        ("reason", ct.c_uint32),
        ("philox_w0", ct.c_uint32),
    ]


class CTypesStepConfigV3(ct.Structure):
    _fields_ = [
        ("decision_ts_ns", ct.c_int64),
        ("open_ts_ns", ct.c_int64),
        ("close_ts_ns", ct.c_int64),
        ("world_seed", ct.c_uint32),
        ("env_id", ct.c_uint32),
        ("step_idx", ct.c_uint32),
        ("n_assets", ct.c_uint32),
        ("rho_ow_step_q32", ct.c_uint64),
        ("rho_refill_q32", ct.c_uint64),
        ("ow_lambda_trans_q32", ct.c_uint64),
        ("ow_lambda_perm_q32", ct.c_uint64),
        ("strict_depl_overflow", ct.c_uint8),
        ("enforce_margin_and_bankruptcy", ct.c_uint8),
        ("margin_mode", ct.c_uint8),
        ("max_leverage_x", ct.c_uint8),
        ("ow_impact_mode", ct.c_uint8),
        ("reserved", ct.c_uint8 * 3),
    ]


class CTypesAbiLayout(ct.Structure):
    _fields_ = [
        ("sizeof_i128_wire", ct.c_uint32),
        ("alignof_i128_wire", ct.c_uint32),
        ("sizeof_div_slot", ct.c_uint32),
        ("alignof_div_slot", ct.c_uint32),
        ("sizeof_corp_event_rec", ct.c_uint32),
        ("alignof_corp_event_rec", ct.c_uint32),
        ("sizeof_flat_book", ct.c_uint32),
        ("alignof_flat_book", ct.c_uint32),
        ("sizeof_asset_state", ct.c_uint32),
        ("alignof_asset_state", ct.c_uint32),
        ("sizeof_bar_input", ct.c_uint32),
        ("alignof_bar_input", ct.c_uint32),
        ("sizeof_account_state", ct.c_uint32),
        ("alignof_account_state", ct.c_uint32),
        ("sizeof_trade_output", ct.c_uint32),
        ("alignof_trade_output", ct.c_uint32),
        ("sizeof_step_config", ct.c_uint32),
        ("alignof_step_config", ct.c_uint32),
        ("offsetof_book_extreme_px", ct.c_uint32),
        ("offsetof_asset_div_receivables", ct.c_uint32),
        ("offsetof_asset_corp_history", ct.c_uint32),
        ("offsetof_asset_delisted_perm", ct.c_uint32),
        ("offsetof_bar_tradability_bits", ct.c_uint32),
        ("offsetof_account_last_avail_ts", ct.c_uint32),
        ("offsetof_account_next_step_idx", ct.c_uint32),
        ("offsetof_trade_reason", ct.c_uint32),
        ("offsetof_cfg_strict_overflow", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


# Compile-time ABI size + natural 8-byte alignment verification (LP64 x86-64 & ARM64)
for _abi_cls, _exp_size, _exp_align in (
    (CTypesI128Wire, 16, 8),
    (CTypesDividendReceivableSlot, 48, 8),
    (CTypesCorpEventRecord, 16, 8),
    (CTypesFlatBookL2, 1176, 8),
    (CTypesAssetStateV3, 1520, 8),
    (CTypesBarInputV3, 152, 8),
    (CTypesAccountStateV3, 160, 8),
    (CTypesAccountExtV3, 80, 8),
    (CTypesTradeOutputV3, 56, 8),
    (CTypesStepConfigV3, 80, 8),
    (CTypesAbiLayout, 112, 4),
):
    if ct.sizeof(_abi_cls) != _exp_size or ct.alignment(_abi_cls) != _exp_align:
        raise RuntimeError(
            f"C ABI layout mismatch for {_abi_cls.__name__}: "
            f"sizeof={ct.sizeof(_abi_cls)} (expected {_exp_size}), "
            f"align={ct.alignment(_abi_cls)} (expected {_exp_align})"
        )


def _assert_aligned_ptr(obj: ct._CData, align: int, label: str) -> None:
    addr = ct.addressof(obj)
    if (addr % align) != 0:
        raise RuntimeError(
            f"C ABI alignment violation for {label}: addr=0x{addr:x} not aligned to {align} bytes"
        )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _default_native_build_dir() -> Path:
    return Path(tempfile.gettempdir()) / f"v15_native_build_uid_{os.getuid()}"


DEFAULT_NATIVE_BUILD_DIR: Path = _default_native_build_dir()


def _verify_existing_secure_dir(path: Path) -> None:
    """Fail closed if directory is a symlink, wrong UID, or group/world-writable."""
    uid = os.getuid()
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink native build directory: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Native build path is not a directory: {path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing native build directory not owned by uid={uid}: {path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable native build directory: {path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )


def _ensure_secure_dir(path: Path) -> None:
    """Create private 0o700 directory if absent and verify lstat ownership/mode invariants."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        try:
            parent_st = os.lstat(path.parent)
            if stat.S_ISLNK(parent_st.st_mode):
                raise PermissionError(f"Refusing symlink parent directory: {path.parent}")
        except FileNotFoundError:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(path, 0o700)
            os.chmod(path, 0o700)
        except FileExistsError:
            pass
    _verify_existing_secure_dir(path)


def _verify_secure_so_file(so_path: Path) -> None:
    """Verify parent dir, lstat/fstat owner+mode, non-symlink, and ELF magic before dlopen."""
    uid = os.getuid()
    _verify_existing_secure_dir(so_path.parent)
    st = os.lstat(so_path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"Refusing symlink shared library: {so_path}")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"Refusing non-regular shared library: {so_path}")
    if st.st_uid != uid:
        raise PermissionError(
            f"Refusing shared library not owned by uid={uid}: {so_path} (uid={st.st_uid})"
        )
    if (st.st_mode & 0o022) != 0:
        raise PermissionError(
            f"Refusing group/world-writable shared library: {so_path} "
            f"(mode={oct(st.st_mode & 0o777)})"
        )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(so_path, flags)
    try:
        fst = os.fstat(fd)
        if (
            not stat.S_ISREG(fst.st_mode)
            or fst.st_uid != uid
            or (fst.st_mode & 0o022) != 0
            or fst.st_ino != st.st_ino
            or fst.st_dev != st.st_dev
        ):
            raise PermissionError(f"TOCTOU metadata violation on shared library: {so_path}")
        magic = os.read(fd, 4)
        if magic != b"\x7fELF":
            raise PermissionError(
                f"Refusing non-ELF shared library payload before dlopen: {so_path}"
            )
    finally:
        os.close(fd)


def build_v15_native_library(
    build_dir: Path = DEFAULT_NATIVE_BUILD_DIR,
    *,
    force_rebuild: bool = False,
    sanitize_ubsan: bool = False,
) -> Path:
    """Compile `native/src/v15_world_sim_core.cpp` into UID-scoped `0o700` native build dir."""
    root = _repo_root()
    inc_dir = root / "native" / "include"
    hdr = inc_dir / "v15_exact_math.hpp"
    src = root / "native" / "src" / "v15_world_sim_core.cpp"
    if not hdr.exists() or not src.exists():
        raise FileNotFoundError(f"Missing V15 native sources: {hdr}, {src}")

    _ensure_secure_dir(build_dir)
    suffix = "_ubsan" if sanitize_ubsan else ""
    # 9B-P1-14: Snapshot exact source bytes once, hash those exact bytes, and compile from
    # a private immutable staging copy (zero TOCTOU between digest & compiler read!).
    hdr_bytes = hdr.read_bytes()
    src_bytes = src.read_bytes()
    src_hash = hashlib.sha256(
        hdr_bytes + src_bytes + (b"ubsan_fpco" if sanitize_ubsan else b"o3_fpco")
    ).hexdigest()
    so_path = build_dir / f"libv15_world_sim_core{suffix}_{src_hash[:16]}.so"
    if not force_rebuild:
        try:
            os.lstat(so_path)
        except FileNotFoundError:
            pass
        else:
            _verify_secure_so_file(so_path)
            return so_path

    import shutil
    import uuid

    nonce = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    stage_dir = build_dir / f".stage_{so_path.stem}_{nonce}"
    tmp_so = build_dir / f".{so_path.name}.{nonce}.tmp"
    try:
        _ensure_secure_dir(stage_dir)
        stage_inc = stage_dir / "include"
        stage_src_dir = stage_dir / "src"
        stage_inc.mkdir(parents=True, exist_ok=True)
        stage_src_dir.mkdir(parents=True, exist_ok=True)
        (stage_inc / "v15_exact_math.hpp").write_bytes(hdr_bytes)
        stage_src = stage_src_dir / "v15_world_sim_core.cpp"
        stage_src.write_bytes(src_bytes)

        if sanitize_ubsan:
            cmd = [
                "g++",
                "-O1",
                "-g",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fsanitize=alignment,undefined",
                "-fno-sanitize-recover=all",
                "-fPIC",
                "-shared",
                f"-I{stage_inc}",
                str(stage_src),
                "-o",
                str(tmp_so),
                "-lubsan",
            ]
        else:
            cmd = [
                "g++",
                "-O3",
                "-std=c++20",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                f"-I{stage_inc}",
                str(stage_src),
                "-o",
                str(tmp_so),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"Failed compiling {so_path.name}:\n{res.stderr}\n{res.stdout}")
        os.chmod(tmp_so, 0o700)
        os.replace(tmp_so, so_path)
        _verify_secure_so_file(so_path)
    finally:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
    return so_path


def _py_asset_to_ct(a: AssetStateV3Py) -> CTypesAssetStateV3:
    c_asset = CTypesAssetStateV3(
        asset_uid=_check_i64(a.asset_uid, "asset.asset_uid"),
        qty_micro=_check_i64(a.qty_micro, "asset.qty_micro"),
        locked_buy_qty_micro=_check_i64(a.locked_buy_qty_micro, "asset.locked_buy_qty_micro"),
        sellable_start_micro=_check_i64(a.sellable_start_micro, "asset.sellable_start_micro"),
        ow_trans_q32=_check_i64(a.ow_trans_q32, "asset.ow_trans_q32"),
        ow_perm_q32=_check_i64(a.ow_perm_q32, "asset.ow_perm_q32"),
        lot_size_micro=_check_i64(a.lot_size_micro, "asset.lot_size_micro"),
        min_order_micro=_check_i64(a.min_order_micro, "asset.min_order_micro"),
        last_valid_mark_px_i64=_check_i64(a.last_valid_mark_px_i64, "asset.last_valid_mark_px_i64"),
        listing_epoch_id=_check_u64(a.listing_epoch_id, "asset.listing_epoch_id"),
        settled_range_lo=_check_u64(a.settled_range_lo, "asset.settled_range_lo"),
        settled_range_hi=_check_u64(a.settled_range_hi, "asset.settled_range_hi"),
        corp_event_history_count=_check_u32(
            a.corp_event_history_count, "asset.corp_event_history_count"
        ),
        settled_range_ccy=_check_u32(a.settled_range_ccy, "asset.settled_range_ccy"),
        tradability_bits=_check_u16(a.tradability_bits, "asset.tradability_bits"),
        market_id=_check_u8(a.market_id, "asset.market_id"),
        board_type=_check_u8(a.board_type, "asset.board_type"),
        odd_lot_exit=_check_u8_flag(a.odd_lot_exit, "asset.odd_lot_exit"),
        ssr_countdown=_check_u8(a.ssr_countdown, "asset.ssr_countdown"),
        delisted_permanently=_check_u8_flag(a.delisted_permanently, "asset.delisted_permanently"),
        mark_is_stale=_check_u8_flag(a.mark_is_stale, "asset.mark_is_stale"),
    )
    for k in range(DIV_RECEIVABLE_SLOTS):
        s = a.div_receivables[k]
        c_asset.div_receivables[k] = CTypesDividendReceivableSlot(
            corp_event_id=_check_u64(s.corp_event_id, "div_slot.corp_event_id"),
            ex_qty_micro=_check_i64(s.ex_qty_micro, "div_slot.ex_qty_micro"),
            per_share_px_i64=_check_i64(s.per_share_px_i64, "div_slot.per_share_px_i64"),
            amount_femto=CTypesI128Wire.from_int(s.amount_femto),
            currency_id=_check_u32(s.currency_id, "div_slot.currency_id"),
            settled=_check_u8_flag(s.settled, "div_slot.settled"),
        )
    hcnt = min(a.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS)
    for j in range(hcnt):
        rec = a.corp_event_history[j]
        c_asset.corp_event_history[j] = CTypesCorpEventRecord(
            corp_event_id=_check_u64(rec.corp_event_id, "corp_hist.corp_event_id"),
            currency_id=_check_u32(rec.currency_id, "corp_hist.currency_id"),
            kind_flags=_check_u8(rec.kind_flags, "corp_hist.kind_flags"),
        )
    return c_asset


def _ct_asset_to_py(a: CTypesAssetStateV3) -> AssetStateV3Py:
    slots = [
        DividendReceivableSlotPy(
            corp_event_id=int(a.div_receivables[k].corp_event_id),
            ex_qty_micro=int(a.div_receivables[k].ex_qty_micro),
            per_share_px_i64=int(a.div_receivables[k].per_share_px_i64),
            amount_femto=a.div_receivables[k].amount_femto.to_int(),
            currency_id=int(a.div_receivables[k].currency_id),
            settled=int(a.div_receivables[k].settled),
        )
        for k in range(DIV_RECEIVABLE_SLOTS)
    ]
    hcnt = min(int(a.corp_event_history_count), CORP_EVENT_HISTORY_SLOTS)
    hist = _default_corp_history()
    for j in range(hcnt):
        hist[j] = CorpEventRecordPy(
            corp_event_id=int(a.corp_event_history[j].corp_event_id),
            currency_id=int(a.corp_event_history[j].currency_id),
            kind_flags=int(a.corp_event_history[j].kind_flags),
        )
    return AssetStateV3Py(
        asset_uid=int(a.asset_uid),
        qty_micro=int(a.qty_micro),
        locked_buy_qty_micro=int(a.locked_buy_qty_micro),
        sellable_start_micro=int(a.sellable_start_micro),
        ow_trans_q32=int(a.ow_trans_q32),
        ow_perm_q32=int(a.ow_perm_q32),
        lot_size_micro=int(a.lot_size_micro),
        min_order_micro=int(a.min_order_micro),
        tradability_bits=int(a.tradability_bits),
        market_id=int(a.market_id),
        board_type=int(a.board_type),
        odd_lot_exit=int(a.odd_lot_exit),
        ssr_countdown=int(a.ssr_countdown),
        listing_epoch_id=int(a.listing_epoch_id),
        settled_range_lo=int(a.settled_range_lo),
        settled_range_hi=int(a.settled_range_hi),
        settled_range_ccy=int(a.settled_range_ccy),
        delisted_permanently=int(a.delisted_permanently),
        last_valid_mark_px_i64=int(a.last_valid_mark_px_i64),
        mark_is_stale=int(a.mark_is_stale),
        div_receivables=slots,
        corp_event_history=hist,
        corp_event_history_count=hcnt,
    )


def _py_bar_to_ct(b: BarInputV3Py) -> CTypesBarInputV3:
    return CTypesBarInputV3(
        prev_close_px_i64=_check_i64(b.prev_close_px_i64, "bar.prev_close_px_i64"),
        open_px_i64=_check_i64(b.open_px_i64, "bar.open_px_i64"),
        close_px_i64=_check_i64(b.close_px_i64, "bar.close_px_i64"),
        adv_micro=_check_i64(b.adv_micro, "bar.adv_micro"),
        sigma_q32=_check_i64(b.sigma_q32, "bar.sigma_q32"),
        dividend_px_i64=_check_i64(b.dividend_px_i64, "bar.dividend_px_i64"),
        pay_dividend_px_i64=_check_i64(b.pay_dividend_px_i64, "bar.pay_dividend_px_i64"),
        delist_recovery_px_i64=_check_i64(b.delist_recovery_px_i64, "bar.delist_recovery_px_i64"),
        borrow_rate_ppb=_check_i64(b.borrow_rate_ppb, "bar.borrow_rate_ppb"),
        funding_rate_ppb=_check_i64(b.funding_rate_ppb, "bar.funding_rate_ppb"),
        buy_tax_ppb=_check_i64(b.buy_tax_ppb, "bar.buy_tax_ppb"),
        sell_tax_ppb=_check_i64(b.sell_tax_ppb, "bar.sell_tax_ppb"),
        commission_ppb=_check_i64(b.commission_ppb, "bar.commission_ppb"),
        target_delta_qty_micro=_check_i64(b.target_delta_qty_micro, "bar.target_delta_qty_micro"),
        max_part_qty_micro=_check_i64(b.max_part_qty_micro, "bar.max_part_qty_micro"),
        ex_corp_event_id=_check_u64(b.ex_corp_event_id, "bar.ex_corp_event_id"),
        pay_corp_event_id=_check_u64(b.pay_corp_event_id, "bar.pay_corp_event_id"),
        currency_id=_check_u32(b.currency_id, "bar.currency_id"),
        bar_tradability_bits=_check_u16(b.bar_tradability_bits, "bar.bar_tradability_bits"),
        uptick_flag=_check_u8_flag(b.uptick_flag, "bar.uptick_flag"),
        new_session_day=_check_u8_flag(b.new_session_day, "bar.new_session_day"),
        has_book_l2=_check_u8_flag(b.has_book_l2, "bar.has_book_l2"),
        has_contra_depth_at_limit=_check_u8_flag(
            b.has_contra_depth_at_limit, "bar.has_contra_depth_at_limit"
        ),
        allow_relist=_check_u8_flag(b.allow_relist, "bar.allow_relist"),
        ssr_low_flags=(
            _check_u8(b.ssr_low_flags, "bar.ssr_low_flags")
            if b.ssr_low_flags != 0
            else (
                (1 if b.low_px_i64 * 10 <= b.prev_close_px_i64 * 9 else 2)
                if (b.low_px_i64 > 0 and b.prev_close_px_i64 > 0)
                else 0
            )
        ),
    )


def _py_account_to_ct(acc: AccountStateV3Py) -> CTypesAccountStateV3:
    return CTypesAccountStateV3(
        cash_femto=CTypesI128Wire.from_int(acc.cash_femto),
        receivable_femto=CTypesI128Wire.from_int(acc.receivable_femto),
        fees_femto=CTypesI128Wire.from_int(acc.fees_femto),
        turnover_femto=CTypesI128Wire.from_int(acc.turnover_femto),
        nav_femto=CTypesI128Wire.from_int(acc.nav_femto),
        realized_impact_femto=CTypesI128Wire.from_int(acc.realized_impact_femto),
        last_committed_avail_ts_ns=_check_i64(
            acc.last_committed_avail_ts_ns, "acc.last_committed_avail_ts_ns"
        ),
        next_philox_step_idx=_check_u64(acc.next_philox_step_idx, "acc.next_philox_step_idx"),
        cfg_rho_ow_step_q32=_check_u64(acc.cfg_rho_ow_step_q32, "acc.cfg_rho_ow_step_q32"),
        cfg_rho_refill_q32=_check_u64(acc.cfg_rho_refill_q32, "acc.cfg_rho_refill_q32"),
        cfg_ow_lambda_trans_q32=_check_u64(
            acc.cfg_ow_lambda_trans_q32, "acc.cfg_ow_lambda_trans_q32"
        ),
        cfg_ow_lambda_perm_q32=_check_u64(acc.cfg_ow_lambda_perm_q32, "acc.cfg_ow_lambda_perm_q32"),
        cfg_world_seed=_check_u32(acc.cfg_world_seed, "acc.cfg_world_seed"),
        cfg_env_id=_check_u32(acc.cfg_env_id, "acc.cfg_env_id"),
        cfg_strict_depl_overflow=_check_u8_flag(
            acc.cfg_strict_depl_overflow, "acc.cfg_strict_depl_overflow"
        ),
        has_committed_avail_ts=_check_u8_flag(
            acc.has_committed_avail_ts, "acc.has_committed_avail_ts"
        ),
        cfg_enforce_margin_and_bankruptcy=_check_u8_flag(
            acc.cfg_enforce_margin_and_bankruptcy, "acc.cfg_enforce_margin_and_bankruptcy"
        ),
        margin_mode=_check_u8(acc.margin_mode, "acc.margin_mode"),
        max_leverage_x=_check_u8(acc.max_leverage_x, "acc.max_leverage_x"),
        is_bankrupt=_check_u8_flag(acc.is_bankrupt, "acc.is_bankrupt"),
        margin_call_active=_check_u8_flag(acc.margin_call_active, "acc.margin_call_active"),
        cfg_ow_impact_mode=_check_u8(acc.cfg_ow_impact_mode, "acc.cfg_ow_impact_mode"),
    )


def _py_account_ext_to_ct(acc: AccountStateV3Py) -> CTypesAccountExtV3:
    return CTypesAccountExtV3(
        funding_pnl_femto=CTypesI128Wire.from_int(acc.funding_pnl_femto),
        borrow_fees_femto=CTypesI128Wire.from_int(acc.borrow_fees_femto),
        margin_interest_femto=CTypesI128Wire.from_int(acc.margin_interest_femto),
        div_cash_femto=CTypesI128Wire.from_int(acc.div_cash_femto),
        realized_ruin_writeoff_femto=CTypesI128Wire.from_int(acc.realized_ruin_writeoff_femto),
    )


def _ct_account_to_py(
    acc: CTypesAccountStateV3, ext: CTypesAccountExtV3 | None = None
) -> AccountStateV3Py:
    return AccountStateV3Py(
        cash_femto=acc.cash_femto.to_int(),
        receivable_femto=acc.receivable_femto.to_int(),
        fees_femto=acc.fees_femto.to_int(),
        turnover_femto=acc.turnover_femto.to_int(),
        nav_femto=acc.nav_femto.to_int(),
        realized_impact_femto=acc.realized_impact_femto.to_int(),
        last_committed_avail_ts_ns=int(acc.last_committed_avail_ts_ns),
        has_committed_avail_ts=int(acc.has_committed_avail_ts),
        next_philox_step_idx=int(acc.next_philox_step_idx),
        cfg_rho_ow_step_q32=int(acc.cfg_rho_ow_step_q32),
        cfg_rho_refill_q32=int(acc.cfg_rho_refill_q32),
        cfg_ow_lambda_trans_q32=int(acc.cfg_ow_lambda_trans_q32),
        cfg_ow_lambda_perm_q32=int(acc.cfg_ow_lambda_perm_q32),
        cfg_world_seed=int(acc.cfg_world_seed),
        cfg_env_id=int(acc.cfg_env_id),
        cfg_strict_depl_overflow=int(acc.cfg_strict_depl_overflow),
        cfg_enforce_margin_and_bankruptcy=int(acc.cfg_enforce_margin_and_bankruptcy),
        margin_mode=int(acc.margin_mode),
        max_leverage_x=int(acc.max_leverage_x),
        is_bankrupt=int(acc.is_bankrupt),
        margin_call_active=int(acc.margin_call_active),
        cfg_ow_impact_mode=int(acc.cfg_ow_impact_mode),
        funding_pnl_femto=ext.funding_pnl_femto.to_int() if ext is not None else 0,
        borrow_fees_femto=ext.borrow_fees_femto.to_int() if ext is not None else 0,
        margin_interest_femto=ext.margin_interest_femto.to_int() if ext is not None else 0,
        div_cash_femto=ext.div_cash_femto.to_int() if ext is not None else 0,
        realized_ruin_writeoff_femto=(
            ext.realized_ruin_writeoff_femto.to_int() if ext is not None else 0
        ),
    )


def _ct_trade_to_py(t: CTypesTradeOutputV3) -> TradeOutputV3Py:
    return TradeOutputV3Py(
        exec_qty_micro=int(t.exec_qty_micro),
        exec_px_i64=int(t.exec_px_i64),
        fee_femto=t.fee_femto.to_int(),
        notional_femto=t.notional_femto.to_int(),
        reason=int(t.reason),
        philox_w0=int(t.philox_w0),
    )


def _py_book_to_ct(b: FlatBookL2Py) -> CTypesFlatBookL2:
    if (
        len(b.bid_px_i64) != BOOK_MAX_LEVELS
        or len(b.bid_qty_i64) != BOOK_MAX_LEVELS
        or len(b.ask_px_i64) != BOOK_MAX_LEVELS
        or len(b.ask_qty_i64) != BOOK_MAX_LEVELS
        or len(b.depl_key) != DEPL_TABLE_SLOTS
        or len(b.depl_qty_i64) != DEPL_TABLE_SLOTS
        or len(b.depl_ts_ns) != DEPL_TABLE_SLOTS
        or len(b.overflow_shadow_depl_i64) != 2
        or len(b.overflow_ts_ns) != 2
        or len(b.extreme_px_i64) != 2
    ):
        raise ValueError("FlatBookL2Py array lengths must match C ABI fixed capacities")
    cb = CTypesFlatBookL2()
    for i in range(BOOK_MAX_LEVELS):
        cb.bid_px_i64[i] = _check_i64(b.bid_px_i64[i], "book.bid_px_i64")
        cb.bid_qty_i64[i] = _check_i64(b.bid_qty_i64[i], "book.bid_qty_i64")
        cb.ask_px_i64[i] = _check_i64(b.ask_px_i64[i], "book.ask_px_i64")
        cb.ask_qty_i64[i] = _check_i64(b.ask_qty_i64[i], "book.ask_qty_i64")
    for s in range(DEPL_TABLE_SLOTS):
        cb.depl_key[s] = _check_u64(b.depl_key[s], "book.depl_key")
        cb.depl_qty_i64[s] = _check_i64(b.depl_qty_i64[s], "book.depl_qty_i64")
        cb.depl_ts_ns[s] = _check_i64(b.depl_ts_ns[s], "book.depl_ts_ns")
    for side in range(2):
        cb.overflow_shadow_depl_i64[side] = _check_i64(
            b.overflow_shadow_depl_i64[side], "book.overflow_shadow_depl_i64"
        )
        cb.overflow_ts_ns[side] = _check_i64(b.overflow_ts_ns[side], "book.overflow_ts_ns")
        cb.extreme_px_i64[side] = _check_i64(b.extreme_px_i64[side], "book.extreme_px_i64")
    cb.ow_trans_q32 = _check_i64(b.ow_trans_q32, "book.ow_trans_q32")
    cb.ow_perm_q32 = _check_i64(b.ow_perm_q32, "book.ow_perm_q32")
    cb.quote_seq_no = _check_u64(b.quote_seq_no, "book.quote_seq_no")
    cb.last_ts_ns = _check_i64(b.last_ts_ns, "book.last_ts_ns")
    cb.has_committed_ts = _check_u8_flag(b.has_committed_ts, "book.has_committed_ts")
    return cb


def _ct_book_to_py(cb: CTypesFlatBookL2) -> FlatBookL2Py:
    return FlatBookL2Py(
        bid_px_i64=[int(cb.bid_px_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        bid_qty_i64=[int(cb.bid_qty_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        ask_px_i64=[int(cb.ask_px_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        ask_qty_i64=[int(cb.ask_qty_i64[i]) for i in range(BOOK_MAX_LEVELS)],
        depl_key=[int(cb.depl_key[s]) for s in range(DEPL_TABLE_SLOTS)],
        depl_qty_i64=[int(cb.depl_qty_i64[s]) for s in range(DEPL_TABLE_SLOTS)],
        depl_ts_ns=[int(cb.depl_ts_ns[s]) for s in range(DEPL_TABLE_SLOTS)],
        overflow_shadow_depl_i64=[
            int(cb.overflow_shadow_depl_i64[0]),
            int(cb.overflow_shadow_depl_i64[1]),
        ],
        overflow_ts_ns=[int(cb.overflow_ts_ns[0]), int(cb.overflow_ts_ns[1])],
        extreme_px_i64=[int(cb.extreme_px_i64[0]), int(cb.extreme_px_i64[1])],
        ow_trans_q32=int(cb.ow_trans_q32),
        ow_perm_q32=int(cb.ow_perm_q32),
        quote_seq_no=int(cb.quote_seq_no),
        last_ts_ns=int(cb.last_ts_ns),
        has_committed_ts=int(cb.has_committed_ts),
    )


class V15NativeWorldSimBridge:
    """Zero-copy naturally-aligned ctypes wrapper over `libv15_world_sim_core.so`."""

    def __init__(
        self,
        so_path: Path | None = None,
        *,
        force_rebuild: bool = False,
        sanitize_ubsan: bool = False,
    ) -> None:
        self.so_path = (
            so_path
            if so_path is not None
            else build_v15_native_library(
                force_rebuild=force_rebuild, sanitize_ubsan=sanitize_ubsan
            )
        )
        _verify_secure_so_file(self.so_path)
        self.lib = ct.CDLL(str(self.so_path))
        self._bind_signatures()
        self.abi_layout = self.verify_abi_layout()

    def _bind_signatures(self) -> None:
        self.lib.v15_get_abi_layout.argtypes = [ct.POINTER(CTypesAbiLayout)]
        self.lib.v15_get_abi_layout.restype = None

        self.lib.v15_philox4x32_10.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.POINTER(ct.c_uint32),
        ]
        self.lib.v15_philox4x32_10.restype = ct.c_int32

        self.lib.v15_philox4x32_10_world.argtypes = [
            ct.c_uint32,
            ct.c_uint32,
            ct.c_uint32,
            ct.c_int64,
            ct.c_uint8,
            ct.c_uint32,
            ct.POINTER(ct.c_uint32),
        ]
        self.lib.v15_philox4x32_10_world.restype = ct.c_int32

        self.lib.v15_isqrt_muldiv_u256.argtypes = [
            ct.c_uint64,
            ct.c_uint64,
            ct.c_uint32,
            ct.c_uint64,
            ct.c_uint64,
            ct.c_uint8,
            ct.POINTER(ct.c_uint64),
            ct.POINTER(ct.c_uint64),
        ]
        self.lib.v15_isqrt_muldiv_u256.restype = ct.c_int32

        self.lib.v15_exp_neg_q32.argtypes = [ct.c_uint64]
        self.lib.v15_exp_neg_q32.restype = ct.c_uint64

        self.lib.v15_dd64_sum.argtypes = [
            ct.POINTER(ct.c_double),
            ct.c_size_t,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self.lib.v15_dd64_sum.restype = None

        self.lib.v15_dd64_two_prod.argtypes = [
            ct.c_double,
            ct.c_double,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self.lib.v15_dd64_two_prod.restype = None

        self.lib.v15_dd64_mul.argtypes = [
            ct.c_double,
            ct.c_double,
            ct.c_double,
            ct.c_double,
            ct.POINTER(ct.c_double),
            ct.POINTER(ct.c_double),
        ]
        self.lib.v15_dd64_mul.restype = None

        self.lib.v15_book_purge_crossed_overflow.argtypes = [
            ct.POINTER(CTypesFlatBookL2),
            ct.c_int64,
            ct.c_int64,
        ]
        self.lib.v15_book_purge_crossed_overflow.restype = ct.c_int32

        self.lib.v15_book_query_and_deplete.argtypes = [
            ct.POINTER(CTypesFlatBookL2),
            ct.c_uint8,
            ct.c_int64,
            ct.c_int64,
            ct.c_int64,
            ct.c_uint64,
            ct.c_int64,
            ct.c_uint8,
            ct.POINTER(ct.c_int64),
            ct.POINTER(ct.c_int64),
        ]
        self.lib.v15_book_query_and_deplete.restype = ct.c_int32

        self.lib.v15_step_world_v3.argtypes = [
            ct.POINTER(CTypesStepConfigV3),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesBarInputV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesTradeOutputV3),
        ]
        self.lib.v15_step_world_v3.restype = ct.c_int32

        self.lib.v15_step_world_v3_ex.argtypes = [
            ct.POINTER(CTypesStepConfigV3),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesBarInputV3),
            ct.POINTER(ct.c_int64),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesAccountExtV3),
            ct.POINTER(CTypesTradeOutputV3),
        ]
        self.lib.v15_step_world_v3_ex.restype = ct.c_int32

        self.lib.v15_sha256_state_digest.argtypes = [
            ct.c_uint32,
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesTradeOutputV3),
            ct.POINTER(ct.c_uint8),
        ]
        self.lib.v15_sha256_state_digest.restype = None

        self.lib.v15_sha256_full_state_digest.argtypes = [
            ct.c_uint32,
            ct.POINTER(CTypesAssetStateV3),
            ct.POINTER(CTypesAccountStateV3),
            ct.POINTER(CTypesTradeOutputV3),
            ct.POINTER(CTypesFlatBookL2),
            ct.POINTER(ct.c_uint8),
        ]
        self.lib.v15_sha256_full_state_digest.restype = None

    def verify_abi_layout(self) -> dict[str, int]:
        """Verify runtime C++20 `sizeof`, `alignof`, and field `offsetof` against Python ctypes."""
        lay = CTypesAbiLayout()
        _assert_aligned_ptr(lay, ct.alignment(CTypesAbiLayout), "CTypesAbiLayout")
        self.lib.v15_get_abi_layout(ct.byref(lay))
        checks = [
            ("V15I128Wire", CTypesI128Wire, lay.sizeof_i128_wire, lay.alignof_i128_wire),
            (
                "V15DividendReceivableSlot",
                CTypesDividendReceivableSlot,
                lay.sizeof_div_slot,
                lay.alignof_div_slot,
            ),
            (
                "V15CorpEventRecord",
                CTypesCorpEventRecord,
                lay.sizeof_corp_event_rec,
                lay.alignof_corp_event_rec,
            ),
            ("V15FlatBookL2", CTypesFlatBookL2, lay.sizeof_flat_book, lay.alignof_flat_book),
            (
                "V15AssetStateV3",
                CTypesAssetStateV3,
                lay.sizeof_asset_state,
                lay.alignof_asset_state,
            ),
            ("V15BarInputV3", CTypesBarInputV3, lay.sizeof_bar_input, lay.alignof_bar_input),
            (
                "V15AccountStateV3",
                CTypesAccountStateV3,
                lay.sizeof_account_state,
                lay.alignof_account_state,
            ),
            (
                "V15TradeOutputV3",
                CTypesTradeOutputV3,
                lay.sizeof_trade_output,
                lay.alignof_trade_output,
            ),
            (
                "V15StepConfigV3",
                CTypesStepConfigV3,
                lay.sizeof_step_config,
                lay.alignof_step_config,
            ),
        ]
        for name, cls, cpp_sz, cpp_al in checks:
            if ct.sizeof(cls) != int(cpp_sz) or ct.alignment(cls) != int(cpp_al):
                raise RuntimeError(
                    f"ABI layout mismatch for {name}: py=(size={ct.sizeof(cls)}, "
                    f"align={ct.alignment(cls)}) vs cpp=(size={cpp_sz}, align={cpp_al})"
                )
        offset_checks = [
            (
                "FlatBookL2.extreme_px_i64",
                CTypesFlatBookL2.extreme_px_i64.offset,
                lay.offsetof_book_extreme_px,
            ),
            (
                "AssetStateV3.div_receivables",
                CTypesAssetStateV3.div_receivables.offset,
                lay.offsetof_asset_div_receivables,
            ),
            (
                "AssetStateV3.corp_event_history",
                CTypesAssetStateV3.corp_event_history.offset,
                lay.offsetof_asset_corp_history,
            ),
            (
                "AssetStateV3.delisted_permanently",
                CTypesAssetStateV3.delisted_permanently.offset,
                lay.offsetof_asset_delisted_perm,
            ),
            (
                "BarInputV3.bar_tradability_bits",
                CTypesBarInputV3.bar_tradability_bits.offset,
                lay.offsetof_bar_tradability_bits,
            ),
            (
                "AccountStateV3.last_committed_avail_ts_ns",
                CTypesAccountStateV3.last_committed_avail_ts_ns.offset,
                lay.offsetof_account_last_avail_ts,
            ),
            (
                "AccountStateV3.next_philox_step_idx",
                CTypesAccountStateV3.next_philox_step_idx.offset,
                lay.offsetof_account_next_step_idx,
            ),
            ("TradeOutputV3.reason", CTypesTradeOutputV3.reason.offset, lay.offsetof_trade_reason),
            (
                "StepConfigV3.strict_depl_overflow",
                CTypesStepConfigV3.strict_depl_overflow.offset,
                lay.offsetof_cfg_strict_overflow,
            ),
        ]
        for fname, py_off, cpp_off in offset_checks:
            if int(py_off) != int(cpp_off):
                raise RuntimeError(f"ABI offset mismatch for {fname}: py={py_off} vs cpp={cpp_off}")
        return {name: int(getattr(lay, name)) for name, _ in CTypesAbiLayout._fields_}

    def philox4x32_10(
        self, ctr: tuple[int, int, int, int], key: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        # 10B-P2-1: Enforce exact 4-word counter and 2-word key arity matching Python mirror!
        if len(ctr) != 4 or len(key) != 2:
            raise ValueError("Philox4x32-10 requires 4-word counter and 2-word key")
        out = (ct.c_uint32 * 4)()
        st = self.lib.v15_philox4x32_10(
            _check_u32(ctr[0], "ctr[0]"),
            _check_u32(ctr[1], "ctr[1]"),
            _check_u32(ctr[2], "ctr[2]"),
            _check_u32(ctr[3], "ctr[3]"),
            _check_u32(key[0], "key[0]"),
            _check_u32(key[1], "key[1]"),
            out,
        )
        if st != V15_SIM_OK:
            raise RuntimeError(f"v15_philox4x32_10 failed with status {st}")
        return (int(out[0]), int(out[1]), int(out[2]), int(out[3]))

    def philox4x32_10_world(
        self,
        world_seed: int,
        env_id: int,
        step_idx: int,
        asset_uid: int,
        event_kind: int,
        event_ordinal: int,
    ) -> tuple[int, tuple[int, int, int, int]]:
        out = (ct.c_uint32 * 4)()
        st = self.lib.v15_philox4x32_10_world(
            _check_u32(world_seed, "world_seed"),
            _check_u32(env_id, "env_id"),
            _check_u32(step_idx, "step_idx"),
            _check_i64(asset_uid, "asset_uid"),
            _check_u8(event_kind, "event_kind"),
            _check_u32(event_ordinal, "event_ordinal"),
            out,
        )
        return int(st), (int(out[0]), int(out[1]), int(out[2]), int(out[3]))

    def isqrt_muldiv_u256(
        self, num: int, shift: int, den: int, *, round_nearest: bool | int = False
    ) -> tuple[int, int]:
        if isinstance(num, bool) or not isinstance(num, int) or num < 0 or num > U128_MAX:
            return V15_SIM_ARITH_OVERFLOW, 0
        if isinstance(den, bool) or not isinstance(den, int) or den < 0 or den > U128_MAX:
            return V15_SIM_ARITH_OVERFLOW, 0
        try:
            sh = _check_u32(shift, "shift")
        except OverflowError:
            return V15_SIM_ARITH_OVERFLOW, 0
        try:
            rn_flag = _check_u8_flag(round_nearest, "round_nearest")
        except ValueError:
            return V15_SIM_INVALID_ARGUMENT, 0
        out_lo = ct.c_uint64(0)
        out_hi = ct.c_uint64(0)
        st = self.lib.v15_isqrt_muldiv_u256(
            num & U64_MAX,
            (num >> 64) & U64_MAX,
            sh,
            den & U64_MAX,
            (den >> 64) & U64_MAX,
            rn_flag,
            ct.byref(out_lo),
            ct.byref(out_hi),
        )
        return int(st), (int(out_hi.value) << 64) | int(out_lo.value)

    def exp_neg_q32(self, x_q32: int) -> int:
        return int(self.lib.v15_exp_neg_q32(_check_u64(x_q32, "x_q32")))

    def dd64_sum(self, values: Sequence[float]) -> DD64Py:
        arr = (ct.c_double * len(values))(*values)
        hi = ct.c_double(0.0)
        lo = ct.c_double(0.0)
        self.lib.v15_dd64_sum(arr, len(values), ct.byref(hi), ct.byref(lo))
        return DD64Py(float(hi.value), float(lo.value))

    def dd64_two_prod(self, a: float, b: float) -> DD64Py:
        hi = ct.c_double(0.0)
        lo = ct.c_double(0.0)
        self.lib.v15_dd64_two_prod(float(a), float(b), ct.byref(hi), ct.byref(lo))
        return DD64Py(float(hi.value), float(lo.value))

    def dd64_mul(self, a: DD64Py, b: DD64Py) -> DD64Py:
        hi = ct.c_double(0.0)
        lo = ct.c_double(0.0)
        self.lib.v15_dd64_mul(a.hi, a.lo, b.hi, b.lo, ct.byref(hi), ct.byref(lo))
        return DD64Py(float(hi.value), float(lo.value))

    def book_purge_crossed_overflow(
        self, book: FlatBookL2Py, market_px_i64: int, now_ts_ns: int
    ) -> int:
        try:
            cb = _py_book_to_ct(book)
            c_px = _check_i64(market_px_i64, "market_px_i64")
            c_now = _check_i64(now_ts_ns, "now_ts_ns")
        except ValueError:
            return V15_SIM_INVALID_ARGUMENT
        except OverflowError:
            return V15_SIM_ARITH_OVERFLOW
        _assert_aligned_ptr(cb, 8, "CTypesFlatBookL2")
        st = int(self.lib.v15_book_purge_crossed_overflow(ct.byref(cb), c_px, c_now))
        if st == V15_SIM_OK:
            book.copy_from(_ct_book_to_py(cb))
        return st

    def book_query_and_deplete(
        self,
        book: FlatBookL2Py,
        side: int,
        price_tick_i64: int,
        v_tape_i64: int,
        now_ts_ns: int,
        rho_refill_q32: int,
        exec_fill_i64: int,
        strict_overflow: bool | int = False,
    ) -> tuple[int, int, int]:
        try:
            cb = _py_book_to_ct(book)
            c_side = _check_u8(side, "side")
            c_px = _check_i64(price_tick_i64, "price_tick_i64")
            c_vt = _check_i64(v_tape_i64, "v_tape_i64")
            c_now = _check_i64(now_ts_ns, "now_ts_ns")
            c_rho = _check_u64(rho_refill_q32, "rho_refill_q32")
            c_fill = _check_i64(exec_fill_i64, "exec_fill_i64")
            c_strict = _check_u8_flag(strict_overflow, "strict_overflow")
        except ValueError:
            return V15_SIM_INVALID_ARGUMENT, 0, 0
        except OverflowError:
            return V15_SIM_ARITH_OVERFLOW, 0, 0
        _assert_aligned_ptr(cb, 8, "CTypesFlatBookL2")
        v_eff = ct.c_int64(0)
        ded = ct.c_int64(0)
        st = self.lib.v15_book_query_and_deplete(
            ct.byref(cb),
            c_side,
            c_px,
            c_vt,
            c_now,
            c_rho,
            c_fill,
            c_strict,
            ct.byref(v_eff),
            ct.byref(ded),
        )
        if st == V15_SIM_OK:
            book.copy_from(_ct_book_to_py(cb))
        return int(st), int(v_eff.value), int(ded.value)

    def step_world_v3(
        self,
        cfg: StepConfigV3Py,
        prev_assets: Sequence[AssetStateV3Py],
        bars: Sequence[BarInputV3Py],
        prev_account: AccountStateV3Py,
        books: list[FlatBookL2Py] | None = None,
    ) -> tuple[int, list[AssetStateV3Py], AccountStateV3Py, list[TradeOutputV3Py], bytes]:
        n = len(prev_assets)
        if n == 0 or len(bars) != n or (books is not None and len(books) != n):
            return (
                V15_SIM_INVALID_ARGUMENT,
                [a._rollback_copy() for a in prev_assets],
                prev_account.clone(),
                [],
                b"",
            )
        # P0-3 + 5B-P1-2: Validate ALL Python integer wire fields & preserve raw malformed rollback!
        wire_st = _validate_step_wire_ranges(cfg, prev_assets, bars, prev_account, books)
        if wire_st != V15_SIM_OK:
            return (
                wire_st,
                [a._rollback_copy() for a in prev_assets],
                prev_account.clone(),
                [],
                b"",
            )
        c_cfg = CTypesStepConfigV3(
            decision_ts_ns=_check_i64(cfg.decision_ts_ns, "cfg.decision_ts_ns"),
            open_ts_ns=_check_i64(cfg.open_ts_ns, "cfg.open_ts_ns"),
            close_ts_ns=_check_i64(cfg.close_ts_ns, "cfg.close_ts_ns"),
            world_seed=_check_u32(cfg.world_seed, "cfg.world_seed"),
            env_id=_check_u32(cfg.env_id, "cfg.env_id"),
            step_idx=_check_u32(cfg.step_idx, "cfg.step_idx"),
            n_assets=_check_u32(n, "cfg.n_assets"),
            rho_ow_step_q32=_check_u64(cfg.rho_ow_step_q32, "cfg.rho_ow_step_q32"),
            rho_refill_q32=_check_u64(cfg.rho_refill_q32, "cfg.rho_refill_q32"),
            ow_lambda_trans_q32=_check_u64(cfg.ow_lambda_trans_q32, "cfg.ow_lambda_trans_q32"),
            ow_lambda_perm_q32=_check_u64(cfg.ow_lambda_perm_q32, "cfg.ow_lambda_perm_q32"),
            strict_depl_overflow=_check_u8_flag(
                cfg.strict_depl_overflow, "cfg.strict_depl_overflow"
            ),
            enforce_margin_and_bankruptcy=_check_u8_flag(
                cfg.enforce_margin_and_bankruptcy, "cfg.enforce_margin_and_bankruptcy"
            ),
            margin_mode=_check_u8(cfg.margin_mode, "cfg.margin_mode"),
            max_leverage_x=_check_u8(cfg.max_leverage_x, "cfg.max_leverage_x"),
            ow_impact_mode=_check_u8(cfg.ow_impact_mode, "cfg.ow_impact_mode"),
        )
        c_prev = (CTypesAssetStateV3 * n)(*(_py_asset_to_ct(a) for a in prev_assets))
        c_bars = (CTypesBarInputV3 * n)(*(_py_bar_to_ct(b) for b in bars))
        c_low_px = (ct.c_int64 * n)(*(_check_i64(b.low_px_i64, "bar.low_px_i64") for b in bars))
        c_prev_acc = _py_account_to_ct(prev_account)
        c_prev_ext = _py_account_ext_to_ct(prev_account)
        c_next = (CTypesAssetStateV3 * n)()
        c_next_acc = CTypesAccountStateV3()
        c_next_ext = CTypesAccountExtV3()
        c_trades = (CTypesTradeOutputV3 * n)()

        _assert_aligned_ptr(c_cfg, 8, "CTypesStepConfigV3")
        _assert_aligned_ptr(c_prev, 8, "CTypesAssetStateV3[prev]")
        _assert_aligned_ptr(c_bars, 8, "CTypesBarInputV3")
        _assert_aligned_ptr(c_prev_acc, 8, "CTypesAccountStateV3[prev]")
        _assert_aligned_ptr(c_prev_ext, 8, "CTypesAccountExtV3[prev]")
        _assert_aligned_ptr(c_next, 8, "CTypesAssetStateV3[next]")
        _assert_aligned_ptr(c_next_acc, 8, "CTypesAccountStateV3[next]")
        _assert_aligned_ptr(c_next_ext, 8, "CTypesAccountExtV3[next]")
        _assert_aligned_ptr(c_trades, 8, "CTypesTradeOutputV3")

        c_books_ptr = None
        c_books = None
        if books is not None:
            c_books = (CTypesFlatBookL2 * n)(*(_py_book_to_ct(bk) for bk in books))
            _assert_aligned_ptr(c_books, 8, "CTypesFlatBookL2[]")
            c_books_ptr = c_books

        st = int(
            self.lib.v15_step_world_v3_ex(
                ct.byref(c_cfg),
                c_prev,
                c_bars,
                c_low_px,
                ct.byref(c_prev_acc),
                ct.byref(c_prev_ext),
                c_books_ptr,
                c_next,
                ct.byref(c_next_acc),
                ct.byref(c_next_ext),
                c_trades,
            )
        )
        if st != V15_SIM_OK:
            return st, [a.clone() for a in prev_assets], prev_account.clone(), [], b""

        digest_buf = (ct.c_uint8 * 32)()
        self.lib.v15_sha256_full_state_digest(
            n, c_next, ct.byref(c_next_acc), c_trades, c_books_ptr, digest_buf
        )
        digest_bytes = bytes(digest_buf)

        if books is not None and c_books is not None:
            for i in range(n):
                books[i] = _ct_book_to_py(c_books[i])

        return (
            st,
            [_ct_asset_to_py(c_next[i]) for i in range(n)],
            _ct_account_to_py(c_next_acc, c_next_ext),
            [_ct_trade_to_py(c_trades[i]) for i in range(n)],
            digest_bytes,
        )
