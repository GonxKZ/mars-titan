#ifndef MARS_TITAN_V15_EXACT_MATH_HPP
#define MARS_TITAN_V15_EXACT_MATH_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mars_titan::v15 {

__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

// ---------------------------------------------------------------------------
// Canonical V15 Fixed-Point & Ledger Constants (§12.2 & §17.5.1)
// ---------------------------------------------------------------------------
inline constexpr int64_t PRICE_TICK_SCALE = 1'000'000'000LL;         // 1e-9 currency
inline constexpr int64_t QTY_MICRO_SCALE = 1'000'000LL;              // 1e-6 shares/contracts
inline constexpr int64_t RATE_PPB_SCALE = 1'000'000'000LL;           // 1e-9 (1e-5 bps)
inline constexpr int64_t FEMTO_SCALE = 1'000'000'000'000'000LL;      // 1e-15 currency (PRICE * QTY)
inline constexpr int64_t SEAL_CUTOFF_TS_NS = 1'704'067'200'000'000'000LL;    // 2024-01-01T00:00:00Z
inline constexpr int64_t EARLIEST_VALID_TS_NS = -1'388'534'400'000'000'000LL; // 1926-01-01T00:00:00Z

inline constexpr uint64_t Q32_ONE = 0x100000000ULL;
inline constexpr uint64_t LN2_Q32 = 0xB17217F8ULL;  // round(ln(2) * 2^32) = 2977044472
inline constexpr uint64_t LN2_Q64 = 0xB17217F7D1CF79ACULL;  // round(ln(2) * 2^64)

inline constexpr uint32_t BOOK_MAX_LEVELS = 10U;
inline constexpr uint32_t DEPL_TABLE_SLOTS = 32U;
inline constexpr uint32_t DIV_RECEIVABLE_SLOTS = 8U;
inline constexpr uint32_t CORP_EVENT_HISTORY_SLOTS = 64U;

inline constexpr uint8_t CORP_EV_FLAG_EX_LONG = 1U << 0;
inline constexpr uint8_t CORP_EV_FLAG_EX_SHORT_PIL = 1U << 1;
inline constexpr uint8_t CORP_EV_FLAG_PAY_SETTLED = 1U << 2;
inline constexpr uint8_t CORP_EV_FLAG_EX_FLAT = 1U << 3;

// Market IDs (§12.2 / §12.3)
enum V15MarketId : uint8_t {
    V15_MARKET_US_EQ = 1,
    V15_MARKET_CN_A = 2,
    V15_MARKET_CRYPTO_24X7 = 3,
};

// CN Board Types
enum V15CnBoardType : uint8_t {
    V15_CN_BOARD_MAIN = 0,          // +-10%
    V15_CN_BOARD_CHINEXT = 1,       // +-20% (from 2020-08-24) / +-10% prior
    V15_CN_BOARD_STAR = 2,          // +-20% (lot=1, min=200)
    V15_CN_BOARD_ST = 3,            // +-5%
    V15_CN_BOARD_IPO_UNLIMITED = 4, // 5 IPO sessions no limit
};

// Unified Tradability Bitmask (§12.2)
inline constexpr uint16_t TRAD_BIT_TRADED = 1U << 0;
inline constexpr uint16_t TRAD_BIT_BUY_EXEC = 1U << 1;
inline constexpr uint16_t TRAD_BIT_SELL_EXEC = 1U << 2;
inline constexpr uint16_t TRAD_BIT_SHORTABLE = 1U << 3;
inline constexpr uint16_t TRAD_BIT_CN_T1_LOCK = 1U << 4;
inline constexpr uint16_t TRAD_BIT_HALTED = 1U << 5;
inline constexpr uint16_t TRAD_BIT_LIMIT_UP = 1U << 6;
inline constexpr uint16_t TRAD_BIT_LIMIT_DOWN = 1U << 7;
inline constexpr uint16_t TRAD_BIT_DELIST_TERMINAL = 1U << 8;
inline constexpr uint16_t TRAD_BIT_PARTIAL_BAR = 1U << 9;
inline constexpr uint16_t TRAD_BIT_SSR_ACTIVE = 1U << 10;
inline constexpr uint16_t TRAD_BIT_RECALL_PENDING = 1U << 11;
inline constexpr uint16_t TRAD_BITS_RESERVED_MASK = 0xF000U;
inline constexpr uint16_t TRAD_BITS_DEFAULT_OPEN =
    static_cast<uint16_t>(TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC |
                          TRAD_BIT_SHORTABLE);

// Simulation Status Codes (atomic rollback on any non-OK status)
enum V15SimStatus : int32_t {
    V15_SIM_OK = 0,
    V15_SIM_INVALID_ARGUMENT = 1,
    V15_SIM_ARITH_OVERFLOW = 2,
    V15_SIM_DIV_BY_ZERO = 3,
    V15_SIM_COUNTER_EXHAUSTED = 4,
    V15_SIM_DEPL_TABLE_OVERFLOW = 5,
    V15_SIM_INFEASIBLE = 6,
    V15_SIM_UNVALUED_HOLDING = 7,
    V15_SIM_ALLOC_FAILED = 8,
    V15_SIM_INTERNAL_ERROR = 9,
};

inline constexpr bool is_ts_sentinel_i64(int64_t ts) noexcept {
    return ts == std::numeric_limits<int64_t>::min() ||
           ts == (std::numeric_limits<int64_t>::min() + 1LL);
}

// Execution rejection / block reason codes per asset
enum V15ExecReason : uint32_t {
    V15_EXEC_OK = 0,
    V15_EXEC_NO_ORDER = 1,
    V15_EXEC_HALTED = 2,
    V15_EXEC_LIMIT_UP = 3,
    V15_EXEC_LIMIT_DOWN = 4,
    V15_EXEC_CN_T1_LOCKED = 5,
    V15_EXEC_SSR_BLOCKED = 6,
    V15_EXEC_DELISTED = 7,
    V15_EXEC_LOT_OR_MIN_REJECT = 8,
    V15_EXEC_PARTIAL_CAP = 9,
    V15_EXEC_SIDE_FORBIDDEN = 10,
    V15_EXEC_NOT_SHORTABLE = 11,
    V15_EXEC_INSUFFICIENT_BUYING_POWER = 12,
    V15_EXEC_BANKRUPT_HALT = 13,
    V15_EXEC_MARGIN_LIQUIDATION = 14,
};

// Margin & buying-power enforcement modes (packed into existing 1-byte ABI slots)
enum V15MarginMode : uint8_t {
    V15_MARGIN_AUTO = 0,         // Market default: CN=cash(1x), US=Reg-T(2x), Crypto=perp(10x)
    V15_MARGIN_CASH = 1,         // Cash-only 1x (cash_femto >= 0, no shorting/borrowing)
    V15_MARGIN_REG_T = 2,        // US Reg-T (50% init, 25% long / 30% short maint)
    V15_MARGIN_PORTFOLIO = 3,    // US Portfolio Margin (15% net + 10% hedged init & maint, 6x default)
    V15_MARGIN_CRYPTO_PERP = 4,  // Crypto perp isolated (gross/max_lev init, tiered MMR + 0.5% liq fee)
};

// Versioned Obizhaeva-Wang impact kernel mode (P0-1 Gatheral 2010 No-Dynamic-Arbitrage repair)
enum V15OwImpactMode : uint8_t {
    V15_OW_IMPACT_LEGACY_SQRT = 0,     // Legacy concave sqrt(|q|/ADV) replay (0-bit frozen baseline)
    V15_OW_IMPACT_LINEAR_GATHERAL = 1, // Gatheral (2010) arbitrage-free linear (q/ADV) permanent+transient
};

inline constexpr uint64_t DEFAULT_MARGIN_DEBIT_DAILY_PPB = 150'000ULL;  // 1.5 bps/day (~5.4% ACT/360)
inline constexpr uint64_t CRYPTO_LIQ_FEE_PPB = 5'000'000ULL;            // 0.5% liquidation fee

// ---------------------------------------------------------------------------
// Portable 128-bit Wire Struct for C ABI / Python ctypes (Naturally 8-byte aligned)
// ---------------------------------------------------------------------------
struct V15I128Wire {
    uint64_t lo;
    int64_t hi;

    static constexpr V15I128Wire from_i128(i128 v) noexcept {
        const u128 uv = static_cast<u128>(v);
        return V15I128Wire{
            static_cast<uint64_t>(uv),
            static_cast<int64_t>(uv >> 64U),
        };
    }

    constexpr i128 to_i128() const noexcept {
        const u128 uv = (static_cast<u128>(static_cast<uint64_t>(hi)) << 64U) | static_cast<u128>(lo);
        return static_cast<i128>(uv);
    }
};
static_assert(sizeof(V15I128Wire) == 16);
static_assert(alignof(V15I128Wire) == 8);
static_assert(std::is_standard_layout_v<V15I128Wire>);
static_assert(std::is_trivially_copyable_v<V15I128Wire>);

struct V15U128Wire {
    uint64_t lo;
    uint64_t hi;

    static constexpr V15U128Wire from_u128(u128 v) noexcept {
        return V15U128Wire{
            static_cast<uint64_t>(v),
            static_cast<uint64_t>(v >> 64U),
        };
    }

    constexpr u128 to_u128() const noexcept {
        return (static_cast<u128>(hi) << 64U) | static_cast<u128>(lo);
    }
};
static_assert(sizeof(V15U128Wire) == 16);
static_assert(alignof(V15U128Wire) == 8);

// ---------------------------------------------------------------------------
// Overflow-Checked Exact Integer Operations (i64 & i128)
// ---------------------------------------------------------------------------
inline constexpr i128 I128_MAX = static_cast<i128>((~u128{0}) >> 1U);
inline constexpr i128 I128_MIN = -I128_MAX - 1;
inline constexpr u128 U128_MAX = ~u128{0};

inline bool checked_add_i64(int64_t a, int64_t b, int64_t &out) noexcept {
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checked_sub_i64(int64_t a, int64_t b, int64_t &out) noexcept {
    return !__builtin_sub_overflow(a, b, &out);
}

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t &out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool checked_add_i128(i128 a, i128 b, i128 &out) noexcept {
    if ((b > 0 && a > I128_MAX - b) || (b < 0 && a < I128_MIN - b)) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_sub_i128(i128 a, i128 b, i128 &out) noexcept {
    if ((b < 0 && a > I128_MAX + b) || (b > 0 && a < I128_MIN + b)) {
        return false;
    }
    out = a - b;
    return true;
}

inline bool checked_mul_u128(u128 a, u128 b, u128 &out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > U128_MAX / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline constexpr uint64_t abs_i64_to_u64(int64_t v) noexcept {
    if (v >= 0) {
        return static_cast<uint64_t>(v);
    }
    return static_cast<uint64_t>(-(v + 1)) + 1ULL;
}

inline constexpr bool narrow_i128_to_i64(i128 v, int64_t &out) noexcept {
    if (v < static_cast<i128>(std::numeric_limits<int64_t>::min()) ||
        v > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    out = static_cast<int64_t>(v);
    return true;
}

inline u128 abs_i128_to_u128(i128 v) noexcept {
    if (v >= 0) {
        return static_cast<u128>(v);
    }
    return static_cast<u128>(-(v + 1)) + u128{1};
}

inline bool checked_mul_i128(i128 a, i128 b, i128 &out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    const bool neg = (a < 0) != (b < 0);
    const u128 ua = abs_i128_to_u128(a);
    const u128 ub = abs_i128_to_u128(b);
    u128 prod = 0;
    if (!checked_mul_u128(ua, ub, prod)) {
        return false;
    }
    if (!neg) {
        if (prod > static_cast<u128>(I128_MAX)) {
            return false;
        }
        out = static_cast<i128>(prod);
        return true;
    }
    const u128 neg_limit = static_cast<u128>(I128_MAX) + u128{1};
    if (prod > neg_limit) {
        return false;
    }
    if (prod == neg_limit) {
        out = I128_MIN;
        return true;
    }
    out = -static_cast<i128>(prod);
    return true;
}

inline constexpr i128 mul_i64_to_i128(int64_t a, int64_t b) noexcept {
    return static_cast<i128>(a) * static_cast<i128>(b);
}

inline constexpr u128 round_ties_even_shr_u128(u128 v, uint32_t shift) noexcept {
    if (shift == 0U) {
        return v;
    }
    if (shift >= 128U) {
        if (shift == 128U) {
            const u128 half = u128{1} << 127U;
            return (v > half) ? u128{1} : u128{0};
        }
        return 0;
    }
    const u128 q = v >> shift;
    const u128 mask = (u128{1} << shift) - u128{1};
    const u128 rem = v & mask;
    const u128 half = u128{1} << (shift - 1U);
    if (rem > half || (rem == half && ((q & u128{1}) != 0))) {
        return q + u128{1};
    }
    return q;
}

inline i128 round_ties_even_shr_i128(i128 v, uint32_t shift) noexcept {
    // 7B-P2-3: Early-return v when shift == 0 to avoid INT128_MIN unary-minus UB!
    if (shift == 0U) {
        return v;
    }
    const bool neg = v < 0;
    const u128 mag = abs_i128_to_u128(v);
    const u128 res = round_ties_even_shr_u128(mag, shift);
    return neg ? -static_cast<i128>(res) : static_cast<i128>(res);
}

inline bool round_ties_even_div_u128(u128 num, u128 den, u128 &out) noexcept {
    if (den == 0) {
        return false;
    }
    const u128 q = num / den;
    const u128 rem = num % den;
    // Compare 2*rem vs den without overflowing u128: rem vs (den - rem).
    const u128 diff = den - rem;
    if (rem > diff || (rem == diff && ((q & u128{1}) != 0))) {
        if (q == U128_MAX) {
            return false;
        }
        out = q + u128{1};
    } else {
        out = q;
    }
    return true;
}

inline bool round_ties_even_div_i128(i128 num, i128 den, i128 &out) noexcept {
    if (den == 0) {
        return false;
    }
    const bool neg = (num < 0) != (den < 0);
    const u128 unum = abs_i128_to_u128(num);
    const u128 uden = abs_i128_to_u128(den);
    u128 uq = 0;
    if (!round_ties_even_div_u128(unum, uden, uq)) {
        return false;
    }
    if (!neg) {
        if (uq > static_cast<u128>(I128_MAX)) {
            return false;
        }
        out = static_cast<i128>(uq);
        return true;
    }
    const u128 neg_limit = static_cast<u128>(I128_MAX) + u128{1};
    if (uq > neg_limit) {
        return false;
    }
    out = (uq == neg_limit) ? I128_MIN : -static_cast<i128>(uq);
    return true;
}

// ---------------------------------------------------------------------------
// Exact 256-Bit Unsigned Integer + isqrt_muldiv_u256 (ZERO Float Drift!)
// ---------------------------------------------------------------------------
struct UInt256 {
    std::array<uint64_t, 4> w{0, 0, 0, 0};  // little-endian limbs

    static constexpr UInt256 zero() noexcept { return UInt256{{0, 0, 0, 0}}; }

    static constexpr UInt256 from_u64(uint64_t v) noexcept { return UInt256{{v, 0, 0, 0}}; }

    static constexpr UInt256 from_u128(u128 v) noexcept {
        return UInt256{{static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64U), 0, 0}};
    }

    constexpr bool is_zero() const noexcept {
        return (w[0] | w[1] | w[2] | w[3]) == 0ULL;
    }

    constexpr u128 low_u128() const noexcept {
        return (static_cast<u128>(w[1]) << 64U) | static_cast<u128>(w[0]);
    }

    constexpr bool fits_u128() const noexcept { return w[2] == 0ULL && w[3] == 0ULL; }

    constexpr uint32_t bit_length() const noexcept {
        for (int limb = 3; limb >= 0; --limb) {
            const uint64_t v = w[static_cast<std::size_t>(limb)];
            if (v != 0ULL) {
                return static_cast<uint32_t>(limb * 64 + (64 - __builtin_clzll(v)));
            }
        }
        return 0U;
    }

    constexpr uint64_t get_bit(uint32_t idx) const noexcept {
        return (w[idx >> 6U] >> (idx & 63U)) & 1ULL;
    }

    constexpr void set_bit(uint32_t idx) noexcept {
        w[idx >> 6U] |= (1ULL << (idx & 63U));
    }

    static constexpr int cmp(const UInt256 &a, const UInt256 &b) noexcept {
        for (int i = 3; i >= 0; --i) {
            const auto ui = static_cast<std::size_t>(i);
            if (a.w[ui] < b.w[ui]) {
                return -1;
            }
            if (a.w[ui] > b.w[ui]) {
                return 1;
            }
        }
        return 0;
    }

    static constexpr UInt256 shl(const UInt256 &a, uint32_t shift) noexcept {
        if (shift == 0U) {
            return a;
        }
        if (shift >= 256U) {
            return zero();
        }
        UInt256 res = zero();
        const uint32_t word_shift = shift >> 6U;
        const uint32_t bit_shift = shift & 63U;
        for (uint32_t i = word_shift; i < 4U; ++i) {
            uint64_t val = a.w[i - word_shift] << bit_shift;
            if (bit_shift != 0U && i > word_shift) {
                val |= a.w[i - word_shift - 1U] >> (64U - bit_shift);
            }
            res.w[i] = val;
        }
        return res;
    }

    static constexpr UInt256 sub(const UInt256 &a, const UInt256 &b) noexcept {
        UInt256 res = zero();
        uint64_t borrow = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            const u128 ai = static_cast<u128>(a.w[i]);
            const u128 bi = static_cast<u128>(b.w[i]) + static_cast<u128>(borrow);
            res.w[i] = static_cast<uint64_t>(ai - bi);
            borrow = (ai < bi) ? 1ULL : 0ULL;
        }
        return res;
    }

    static constexpr UInt256 add(const UInt256 &a, const UInt256 &b) noexcept {
        UInt256 res = zero();
        u128 carry = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            const u128 s = static_cast<u128>(a.w[i]) + static_cast<u128>(b.w[i]) + carry;
            res.w[i] = static_cast<uint64_t>(s);
            carry = s >> 64U;
        }
        return res;
    }
};

// Exact 256-bit / 128-bit unsigned division: num = q * den + rem (0 <= rem < den).
inline bool divmod_u256_u128(const UInt256 &num, u128 den, UInt256 &q, u128 &rem) noexcept {
    if (den == 0) {
        return false;
    }
    q = UInt256::zero();
    rem = 0;
    const uint32_t bits = num.bit_length();
    if (bits == 0U) {
        return true;
    }
    bool rem_hi = false;
    for (uint32_t step = bits; step > 0U; --step) {
        const uint32_t idx = step - 1U;
        const bool next_hi = (rem >> 127U) != 0;
        rem = (rem << 1U) | static_cast<u128>(num.get_bit(idx));
        rem_hi = next_hi;
        if (rem_hi || rem >= den) {
            rem -= den;
            rem_hi = false;
            q.set_bit(idx);
        }
    }
    return true;
}

// Exact 256-bit integer square root: returns (root, rem) with root^2 + rem == x and 0 <= rem <= 2*root.
inline void isqrt_u256_with_rem(const UInt256 &x, u128 &root_out, UInt256 &rem_out) noexcept {
    UInt256 res = UInt256::zero();
    UInt256 rem = UInt256::zero();
    const uint32_t blen = x.bit_length();
    if (blen == 0U) {
        root_out = 0;
        rem_out = UInt256::zero();
        return;
    }
    const uint32_t start_pair = (blen - 1U) >> 1U;
    for (uint32_t p = start_pair + 1U; p > 0U; --p) {
        const uint32_t bit_pos = (p - 1U) << 1U;
        const uint64_t two_bits = (x.get_bit(bit_pos + 1U) << 1U) | x.get_bit(bit_pos);
        rem = UInt256::shl(rem, 2U);
        rem.w[0] |= two_bits;
        UInt256 trial = UInt256::shl(res, 2U);
        trial.w[0] |= 1ULL;
        res = UInt256::shl(res, 1U);
        if (UInt256::cmp(rem, trial) >= 0) {
            rem = UInt256::sub(rem, trial);
            res.w[0] |= 1ULL;
        }
    }
    root_out = res.low_u128();
    rem_out = rem;
}

// Exact integer sqrt((num << shift) / den) with full 256-bit intermediate precision.
// round_nearest == false -> exact floor(sqrt((num << shift) / den)).
// round_nearest == true  -> exact round-ties-to-even(sqrt((num << shift) / den)).
inline V15SimStatus isqrt_muldiv_u256(u128 num, uint32_t shift, u128 den, bool round_nearest,
                                      u128 &out) noexcept {
    if (den == 0) {
        return V15_SIM_DIV_BY_ZERO;
    }
    if (num == 0) {
        out = 0;
        return V15_SIM_OK;
    }
    // Exact 0-bit-identical u128 fast path (avoids 256-bit bit-serial divmod & isqrt loops).
    if (shift <= 64U && num <= static_cast<u128>(std::numeric_limits<uint64_t>::max())) {
        const u128 x = num << shift;
        const u128 q = x / den;
        const u128 r = x % den;
        u128 root = 0;
        if (q > 0) {
            if (q <= static_cast<u128>(std::numeric_limits<uint64_t>::max())) {
                const uint64_t q64 = static_cast<uint64_t>(q);
                const uint32_t bits = 64U - static_cast<uint32_t>(__builtin_clzll(q64));
                uint64_t r64 = uint64_t{1} << ((bits + 1U) >> 1U);
                while (true) {
                    const uint64_t nxt = (r64 + q64 / r64) >> 1U;
                    if (nxt >= r64) {
                        break;
                    }
                    r64 = nxt;
                }
                root = static_cast<u128>(r64);
            } else {
                const uint64_t hi = static_cast<uint64_t>(q >> 64U);
                const uint32_t bits = 128U - static_cast<uint32_t>(__builtin_clzll(hi));
                u128 r128 = u128{1} << ((bits + 1U) >> 1U);
                while (true) {
                    const u128 nxt = (r128 + q / r128) >> 1U;
                    if (nxt >= r128) {
                        break;
                    }
                    r128 = nxt;
                }
                root = r128;
            }
        }
        if (!round_nearest) {
            out = root;
            return V15_SIM_OK;
        }
        const u128 rem_q = q - root * root;
        bool round_up = false;
        if (rem_q > root) {
            round_up = true;
        } else if (rem_q == root) {
            if (r > (U128_MAX >> 2U)) {
                round_up = true;
            } else {
                const u128 four_r = r << 2U;
                if (four_r > den || (four_r == den && ((root & u128{1}) != 0))) {
                    round_up = true;
                }
            }
        }
        out = round_up ? (root + u128{1}) : root;
        return V15_SIM_OK;
    }
    const UInt256 base = UInt256::from_u128(num);
    if (shift > 255U || base.bit_length() + shift > 256U) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const UInt256 x = UInt256::shl(base, shift);
    UInt256 q{};
    u128 r = 0;
    if (!divmod_u256_u128(x, den, q, r)) {
        return V15_SIM_DIV_BY_ZERO;
    }
    u128 root = 0;
    UInt256 rem_q{};
    isqrt_u256_with_rem(q, root, rem_q);
    if (!round_nearest) {
        out = root;
        return V15_SIM_OK;
    }
    // Exact half-to-even comparison of sqrt(X / den) against (root + 1/2):
    // 4*X - (2*root + 1)^2 * den == (4*rem_q - 4*root - 1)*den + 4*r.
    // Case 1: rem_q > root  => strictly > 0 => round up.
    // Case 2: rem_q < root  => strictly < 0 => round down.
    // Case 3: rem_q == root => sign determined by (4*r - den).
    const UInt256 root_256 = UInt256::from_u128(root);
    const int c = UInt256::cmp(rem_q, root_256);
    bool round_up = false;
    if (c > 0) {
        round_up = true;
    } else if (c == 0) {
        const UInt256 four_r = UInt256::shl(UInt256::from_u128(r), 2U);
        const UInt256 den_256 = UInt256::from_u128(den);
        const int rc = UInt256::cmp(four_r, den_256);
        if (rc > 0 || (rc == 0 && ((root & u128{1}) != 0))) {
            round_up = true;
        }
    }
    if (round_up) {
        if (root == U128_MAX) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        out = root + u128{1};
    } else {
        out = root;
    }
    return V15_SIM_OK;
}

// ---------------------------------------------------------------------------
// Exact Guard-Precision exp_neg_q32(uint64_t x_q32) (Proven <= 1 ULP, §17.5.1)
// ---------------------------------------------------------------------------
// Legacy degree-11 Q32.32 coefficients retained as reference constants; evaluation uses
// Q64.64 degree-15 Horner with 32 extra guard bits + 5/8 ULP rounding bias so:
//   (1) Error vs round_nearest(2^32 * exp(-x / 2^32)) is mathematically <= 1 ULP over ALL uint64_t
//       (closing the 2-ULP counterexample at x_q32 = 0xB165AB36 -> 0x80063688 = 0 ULP);
//   (2) Monotonically non-increasing everywhere;
//   (3) Preserves all 6 sealed §17.5.1 canonical hex golden vectors bit-for-bit.
inline constexpr std::array<uint64_t, 12> EXP_NEG_Q32_COEFFS = {
    4294967296ULL,
    4294967296ULL,
    2147483648ULL,
    715827883ULL,
    178956971ULL,
    35791394ULL,
    5965232ULL,
    852176ULL,
    106522ULL,
    11836ULL,
    1184ULL,
    108ULL,
};

inline constexpr std::array<u128, 16> EXP_NEG_Q64_COEFFS = {
    u128{1} << 64U,
    u128{1} << 64U,
    u128{0x8000000000000000ULL},
    u128{0x2AAAAAAAAAAAAAABULL},
    u128{0x0AAAAAAAAAAAAAABULL},
    u128{0x0222222222222222ULL},
    u128{0x005B05B05B05B05BULL},
    u128{0x000D00D00D00D00DULL},
    u128{0x0001A01A01A01A02ULL},
    u128{0x00002E3BC74AAD8EULL},
    u128{0x0000049F93EDDE28ULL},
    u128{0x0000006B99159FD5ULL},
    u128{0x00000008F76C77FCULL},
    u128{0x00000000B092309DULL},
    u128{0x000000000C9CBA54ULL},
    u128{0x0000000000D73F9FULL},
};

inline constexpr uint64_t exp_neg_q32(uint64_t x_q32) noexcept {
    if (x_q32 == 0ULL) {
        return Q32_ONE;
    }
    if (x_q32 >= 33ULL * LN2_Q32) {
        return 0ULL;
    }
    const u128 x64 = static_cast<u128>(x_q32) << 32U;
    const uint32_t k = static_cast<uint32_t>(x64 / static_cast<u128>(LN2_Q64));
    const u128 r64 = x64 - static_cast<u128>(k) * static_cast<u128>(LN2_Q64);
    u128 p = EXP_NEG_Q64_COEFFS[15];
    for (int m = 14; m >= 0; --m) {
        const u128 term = round_ties_even_shr_u128(p * r64, 64U);
        p = EXP_NEG_Q64_COEFFS[static_cast<std::size_t>(m)] - term;
    }
    const uint32_t shift = 32U + k;
    const u128 bias = u128{5} << (shift - 3U);  // 5/8 ULP bias: <= 1 ULP everywhere + all 6 golden hex
    return static_cast<uint64_t>((p + bias) >> shift);
}

inline constexpr uint64_t exp_neg_q32_signed(int64_t x_q32) noexcept {
    if (x_q32 <= 0) {
        return Q32_ONE;
    }
    return exp_neg_q32(static_cast<uint64_t>(x_q32));
}

// ---------------------------------------------------------------------------
// Exact Philox4x32-10 Counter-Based PRNG (Random123 Standard + 64-bit UID)
// ---------------------------------------------------------------------------
inline constexpr uint32_t PHILOX_M4x32_0 = 0xD2511F53U;
inline constexpr uint32_t PHILOX_M4x32_1 = 0xCD9E8D57U;
inline constexpr uint32_t PHILOX_W32_0 = 0x9E3779B9U;
inline constexpr uint32_t PHILOX_W32_1 = 0xBB67AE85U;

inline constexpr std::array<uint32_t, 4> philox4x32_10_raw(std::array<uint32_t, 4> ctr,
                                                           std::array<uint32_t, 2> key) noexcept {
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(PHILOX_M4x32_0) * static_cast<uint64_t>(ctr[0]);
        const uint64_t p1 = static_cast<uint64_t>(PHILOX_M4x32_1) * static_cast<uint64_t>(ctr[2]);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32U);
        const uint32_t lo0 = static_cast<uint32_t>(p0);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32U);
        const uint32_t lo1 = static_cast<uint32_t>(p1);
        ctr = {
            hi1 ^ ctr[1] ^ key[0],
            lo1,
            hi0 ^ ctr[3] ^ key[1],
            lo0,
        };
        if (round < 9) {
            key[0] += PHILOX_W32_0;
            key[1] += PHILOX_W32_1;
        }
    }
    return ctr;
}

// Injective world PRNG (§17.5.1): preserves all 64 bits of asset_uid + 24-bit ordinal,
// fail-closed V15_SIM_COUNTER_EXHAUSTED before wraparound.
inline V15SimStatus philox4x32_10_world(uint32_t world_seed, uint32_t env_id, uint32_t step_idx,
                                        int64_t asset_uid, uint8_t event_kind,
                                        uint32_t event_ordinal,
                                        std::array<uint32_t, 4> &out) noexcept {
    if (step_idx == 0xFFFFFFFFU || event_ordinal >= 0xFFFFFFU) {
        return V15_SIM_COUNTER_EXHAUSTED;
    }
    const uint64_t uid_bits = static_cast<uint64_t>(asset_uid);
    const std::array<uint32_t, 4> ctr = {
        step_idx,
        static_cast<uint32_t>(uid_bits >> 32U),
        static_cast<uint32_t>(uid_bits & 0xFFFFFFFFULL),
        (static_cast<uint32_t>(event_kind) << 24U) | (event_ordinal & 0xFFFFFFU),
    };
    const std::array<uint32_t, 2> key = {world_seed, env_id};
    out = philox4x32_10_raw(ctr, key);
    return V15_SIM_OK;
}

// ---------------------------------------------------------------------------
// Exact TwoSum / TwoProd DD64 Double-Double Accumulator (Continuous Stats)
// ---------------------------------------------------------------------------
struct DD64 {
    double hi = 0.0;
    double lo = 0.0;

    static inline DD64 two_sum(double a, double b) noexcept {
        const double s = a + b;
        const double bb = s - a;
        const double e = (a - (s - bb)) + (b - bb);
        return DD64{s, e};
    }

    static inline DD64 quick_two_sum(double a, double b) noexcept {
        const double s = a + b;
        const double e = b - (s - a);
        return DD64{s, e};
    }

    static inline DD64 two_prod(double a, double b) noexcept {
        const double p = a * b;
        const double e = std::fma(a, b, -p);
        return DD64{p, e};
    }

    static inline DD64 add(DD64 a, DD64 b) noexcept {
        const DD64 s = two_sum(a.hi, b.hi);
        const DD64 t = two_sum(a.lo, b.lo);
        const DD64 c = quick_two_sum(s.hi, s.lo + t.hi);
        return quick_two_sum(c.hi, c.lo + t.lo);
    }

    // Unconditionally exact double-double merge using Knuth TwoSum throughout
    // (safe even under total hi cancellation where |s.hi| < |s.lo + t.hi|).
    static inline DD64 merge_robust(DD64 a, DD64 b) noexcept {
        const DD64 s = two_sum(a.hi, b.hi);
        const DD64 t = two_sum(a.lo, b.lo);
        const DD64 c = two_sum(s.hi, s.lo + t.hi);
        return two_sum(c.hi, c.lo + t.lo);
    }

    static inline DD64 add_f64(DD64 a, double b) noexcept {
        const DD64 s = two_sum(a.hi, b);
        return quick_two_sum(s.hi, s.lo + a.lo);
    }

    static inline DD64 mul(DD64 a, DD64 b) noexcept {
        const DD64 p = two_prod(a.hi, b.hi);
        const double err = std::fma(a.hi, b.lo, a.lo * b.hi);
        return quick_two_sum(p.hi, p.lo + err);
    }

    inline double to_double() const noexcept { return hi + lo; }
};

inline DD64 dd64_sum_span(const double *values, std::size_t n) noexcept {
    DD64 acc{0.0, 0.0};
    for (std::size_t i = 0; i < n; ++i) {
        acc = DD64::add_f64(acc, values[i]);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Zero-libm IEEE-754 Bit-Mask Finiteness & Safe-Exponent Primitives (#1934)
// ---------------------------------------------------------------------------
static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8U);

inline constexpr uint64_t IEEE754_F64_EXP_MASK = 0x7FF0000000000000ULL;
inline constexpr uint64_t IEEE754_F64_ABS_MASK = 0x7FFFFFFFFFFFFFFFULL;
inline constexpr uint32_t IEEE754_F64_EXP_INF_NAN = 0x7FFU;
// frexp(x) exponent e in [-900, +900] <=> normal biased exponent in [122, 1922]
// because for normal doubles, frexp_exp == biased_exp - 1022.
inline constexpr uint32_t IEEE754_F64_SAFE_EXP_LO = 122U;
inline constexpr uint32_t IEEE754_F64_SAFE_EXP_SPAN = 1800U; // 1922 - 122
inline constexpr uint32_t IEEE754_F64_SAFE_PROD_SUM_LO = 1144U; // 2044 - 900

inline bool is_finite_f64_bits(double x) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    return (bits & IEEE754_F64_EXP_MASK) != IEEE754_F64_EXP_MASK;
}

inline bool is_zero_f64_bits(double x) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    return (bits & IEEE754_F64_ABS_MASK) == 0ULL;
}

inline uint32_t f64_biased_exp(double x) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    return static_cast<uint32_t>((bits >> 52U) & 0x7FFULL);
}

inline bool is_safe_unscaled_f64_bits(double x) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    const uint64_t mag = bits & IEEE754_F64_ABS_MASK;
    if (mag == 0ULL) {
        return true;
    }
    const uint32_t bexp = static_cast<uint32_t>(mag >> 52U);
    return (bexp - IEEE754_F64_SAFE_EXP_LO) <= IEEE754_F64_SAFE_EXP_SPAN;
}

// Branchless zero-libm check of a pair (x, w): sets nonfinite_flag != 0 if either is NaN/Inf,
// and sets extreme_flag != 0 if both are non-zero and product exponent is outside [-900, +900]
// or either operand is subnormal (requiring exact dyadic prescaling).
inline void check_prod_pair_f64_bits(double x, double w, uint32_t &nonfinite_flag,
                                     uint32_t &extreme_flag) noexcept {
    const uint64_t mx = std::bit_cast<uint64_t>(x) & IEEE754_F64_ABS_MASK;
    const uint64_t mw = std::bit_cast<uint64_t>(w) & IEEE754_F64_ABS_MASK;
    const uint32_t bx = static_cast<uint32_t>(mx >> 52U);
    const uint32_t bw = static_cast<uint32_t>(mw >> 52U);
    const uint32_t nf =
        static_cast<uint32_t>(bx == IEEE754_F64_EXP_INF_NAN || bw == IEEE754_F64_EXP_INF_NAN);
    nonfinite_flag |= nf;
    if (mx != 0ULL && mw != 0ULL) {
        const uint32_t sub = static_cast<uint32_t>(bx == 0U || bw == 0U);
        const uint32_t oor = static_cast<uint32_t>(
            ((bx + bw) - IEEE754_F64_SAFE_PROD_SUM_LO) > IEEE754_F64_SAFE_EXP_SPAN);
        extreme_flag |= (sub | oor);
    }
}

// ---------------------------------------------------------------------------
// Cross-ISA Bit-Exact (0-ULP) W=8 SIMD8-EFT & B=256 K-REPRO-EFT Primitives
// ---------------------------------------------------------------------------
// Requires `-fno-fast-math -ffp-contract=off` (#1934).
// Every backend (Portable scalar, ARM64 NEON, x86-64 AVX2+FMA, x86-64 AVX-512)
// evaluates the exact same IEEE-754 DAG:
//   - Index-anchored superblocks of B=256 elements (32 groups of fixed stride W=8)
//   - Knuth TwoSum + explicit FMA TwoProd per lane
//   - Fixed 8-leaf canonical binary DD64::merge_robust tree
//   - Canonical pairwise binary tree reduction across superblocks
// Guarantee: 0 ULP across T=1, 4, 8, 16 threads AND across portable vs SIMD ISAs!
inline constexpr std::size_t KREPRO_BLOCK_SIZE = 256U;
inline constexpr std::size_t KREPRO_LANES = 8U;

inline DD64 dd64_merge_8lanes(const double hi[8], const double lo[8]) noexcept {
    const DD64 l0 = DD64::two_sum(hi[0], lo[0]);
    const DD64 l1 = DD64::two_sum(hi[1], lo[1]);
    const DD64 l2 = DD64::two_sum(hi[2], lo[2]);
    const DD64 l3 = DD64::two_sum(hi[3], lo[3]);
    const DD64 l4 = DD64::two_sum(hi[4], lo[4]);
    const DD64 l5 = DD64::two_sum(hi[5], lo[5]);
    const DD64 l6 = DD64::two_sum(hi[6], lo[6]);
    const DD64 l7 = DD64::two_sum(hi[7], lo[7]);
    const DD64 m01 = DD64::merge_robust(l0, l1);
    const DD64 m23 = DD64::merge_robust(l2, l3);
    const DD64 m45 = DD64::merge_robust(l4, l5);
    const DD64 m67 = DD64::merge_robust(l6, l7);
    const DD64 m03 = DD64::merge_robust(m01, m23);
    const DD64 m47 = DD64::merge_robust(m45, m67);
    return DD64::merge_robust(m03, m47);
}

inline DD64 simd8_eft_sum_block_portable(const double *x, std::size_t len) noexcept {
    double hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        for (std::size_t r = 0U; r < 8U; ++r) {
            const double v = x[i + r];
            const double s = hi[r] + v;
            const double bb = s - hi[r];
            const double es = (hi[r] - (s - bb)) + (v - bb);
            hi[r] = s;
            lo[r] = lo[r] + es;
        }
    }
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return dd64_merge_8lanes(hi, lo);
}

inline DD64 simd8_eft_sum_block_simd(const double *x, std::size_t len) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t h0 = vdupq_n_f64(0.0), h1 = vdupq_n_f64(0.0);
    float64x2_t h2 = vdupq_n_f64(0.0), h3 = vdupq_n_f64(0.0);
    float64x2_t l0 = vdupq_n_f64(0.0), l1 = vdupq_n_f64(0.0);
    float64x2_t l2 = vdupq_n_f64(0.0), l3 = vdupq_n_f64(0.0);
    auto step2 = [](float64x2_t &h, float64x2_t &l, float64x2_t v) noexcept {
        const float64x2_t s = vaddq_f64(h, v);
        const float64x2_t bb = vsubq_f64(s, h);
        const float64x2_t es = vaddq_f64(vsubq_f64(h, vsubq_f64(s, bb)), vsubq_f64(v, bb));
        h = s;
        l = vaddq_f64(l, es);
    };
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step2(h0, l0, vld1q_f64(x + i + 0U));
        step2(h1, l1, vld1q_f64(x + i + 2U));
        step2(h2, l2, vld1q_f64(x + i + 4U));
        step2(h3, l3, vld1q_f64(x + i + 6U));
    }
    double hi[8], lo[8];
    vst1q_f64(hi + 0U, h0);
    vst1q_f64(hi + 2U, h1);
    vst1q_f64(hi + 4U, h2);
    vst1q_f64(hi + 6U, h3);
    vst1q_f64(lo + 0U, l0);
    vst1q_f64(lo + 2U, l1);
    vst1q_f64(lo + 4U, l2);
    vst1q_f64(lo + 6U, l3);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return dd64_merge_8lanes(hi, lo);
#elif defined(__AVX512F__)
    __m512d h = _mm512_setzero_pd();
    __m512d l = _mm512_setzero_pd();
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m512d v = _mm512_loadu_pd(x + i);
        const __m512d s = _mm512_add_pd(h, v);
        const __m512d bb = _mm512_sub_pd(s, h);
        const __m512d es = _mm512_add_pd(_mm512_sub_pd(h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(v, bb));
        h = s;
        l = _mm512_add_pd(l, es);
    }
    double hi[8], lo[8];
    _mm512_storeu_pd(hi, h);
    _mm512_storeu_pd(lo, l);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return dd64_merge_8lanes(hi, lo);
#elif defined(__AVX2__)
    __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd();
    __m256d l0 = _mm256_setzero_pd(), l1 = _mm256_setzero_pd();
    auto step4 = [](__m256d &h, __m256d &l, __m256d v) noexcept {
        const __m256d s = _mm256_add_pd(h, v);
        const __m256d bb = _mm256_sub_pd(s, h);
        const __m256d es = _mm256_add_pd(_mm256_sub_pd(h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(v, bb));
        h = s;
        l = _mm256_add_pd(l, es);
    };
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step4(h0, l0, _mm256_loadu_pd(x + i + 0U));
        step4(h1, l1, _mm256_loadu_pd(x + i + 4U));
    }
    double hi[8], lo[8];
    _mm256_storeu_pd(hi + 0U, h0);
    _mm256_storeu_pd(hi + 4U, h1);
    _mm256_storeu_pd(lo + 0U, l0);
    _mm256_storeu_pd(lo + 4U, l1);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return dd64_merge_8lanes(hi, lo);
#else
    return simd8_eft_sum_block_portable(x, len);
#endif
}

inline DD64 simd8_eft_dot_block_portable(const double *a, const double *b,
                                         std::size_t len) noexcept {
    double hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        for (std::size_t r = 0U; r < 8U; ++r) {
            const double ar = a[i + r];
            const double br = b[i + r];
            const double p = ar * br;
            const double ep = std::fma(ar, br, -p);
            const double s = hi[r] + p;
            const double bb = s - hi[r];
            const double es = (hi[r] - (s - bb)) + (p - bb);
            hi[r] = s;
            lo[r] = lo[r] + (es + ep);
        }
    }
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r];
        const double br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return dd64_merge_8lanes(hi, lo);
}

inline DD64 simd8_eft_dot_block_simd(const double *a, const double *b, std::size_t len) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t h0 = vdupq_n_f64(0.0), h1 = vdupq_n_f64(0.0);
    float64x2_t h2 = vdupq_n_f64(0.0), h3 = vdupq_n_f64(0.0);
    float64x2_t l0 = vdupq_n_f64(0.0), l1 = vdupq_n_f64(0.0);
    float64x2_t l2 = vdupq_n_f64(0.0), l3 = vdupq_n_f64(0.0);
    auto step2 = [](float64x2_t &h, float64x2_t &l, float64x2_t av, float64x2_t bv) noexcept {
        const float64x2_t p = vmulq_f64(av, bv);
        const float64x2_t ep = vfmaq_f64(vnegq_f64(p), av, bv);
        const float64x2_t s = vaddq_f64(h, p);
        const float64x2_t bb = vsubq_f64(s, h);
        const float64x2_t es = vaddq_f64(vsubq_f64(h, vsubq_f64(s, bb)), vsubq_f64(p, bb));
        h = s;
        l = vaddq_f64(l, vaddq_f64(es, ep));
    };
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step2(h0, l0, vld1q_f64(a + i + 0U), vld1q_f64(b + i + 0U));
        step2(h1, l1, vld1q_f64(a + i + 2U), vld1q_f64(b + i + 2U));
        step2(h2, l2, vld1q_f64(a + i + 4U), vld1q_f64(b + i + 4U));
        step2(h3, l3, vld1q_f64(a + i + 6U), vld1q_f64(b + i + 6U));
    }
    double hi[8], lo[8];
    vst1q_f64(hi + 0U, h0);
    vst1q_f64(hi + 2U, h1);
    vst1q_f64(hi + 4U, h2);
    vst1q_f64(hi + 6U, h3);
    vst1q_f64(lo + 0U, l0);
    vst1q_f64(lo + 2U, l1);
    vst1q_f64(lo + 4U, l2);
    vst1q_f64(lo + 6U, l3);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r];
        const double br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return dd64_merge_8lanes(hi, lo);
#elif defined(__AVX512F__)
    __m512d h = _mm512_setzero_pd();
    __m512d l = _mm512_setzero_pd();
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m512d av = _mm512_loadu_pd(a + i);
        const __m512d bv = _mm512_loadu_pd(b + i);
        const __m512d p = _mm512_mul_pd(av, bv);
        const __m512d ep = _mm512_fmsub_pd(av, bv, p);
        const __m512d s = _mm512_add_pd(h, p);
        const __m512d bb = _mm512_sub_pd(s, h);
        const __m512d es = _mm512_add_pd(_mm512_sub_pd(h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(p, bb));
        h = s;
        l = _mm512_add_pd(l, _mm512_add_pd(es, ep));
    }
    double hi[8], lo[8];
    _mm512_storeu_pd(hi, h);
    _mm512_storeu_pd(lo, l);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r];
        const double br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return dd64_merge_8lanes(hi, lo);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd();
    __m256d l0 = _mm256_setzero_pd(), l1 = _mm256_setzero_pd();
    auto step4 = [](__m256d &h, __m256d &l, __m256d av, __m256d bv) noexcept {
        const __m256d p = _mm256_mul_pd(av, bv);
        const __m256d ep = _mm256_fmsub_pd(av, bv, p);
        const __m256d s = _mm256_add_pd(h, p);
        const __m256d bb = _mm256_sub_pd(s, h);
        const __m256d es = _mm256_add_pd(_mm256_sub_pd(h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(p, bb));
        h = s;
        l = _mm256_add_pd(l, _mm256_add_pd(es, ep));
    };
    std::size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step4(h0, l0, _mm256_loadu_pd(a + i + 0U), _mm256_loadu_pd(b + i + 0U));
        step4(h1, l1, _mm256_loadu_pd(a + i + 4U), _mm256_loadu_pd(b + i + 4U));
    }
    double hi[8], lo[8];
    _mm256_storeu_pd(hi + 0U, h0);
    _mm256_storeu_pd(hi + 4U, h1);
    _mm256_storeu_pd(lo + 0U, l0);
    _mm256_storeu_pd(lo + 4U, l1);
    for (std::size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r];
        const double br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return dd64_merge_8lanes(hi, lo);
#else
    return simd8_eft_dot_block_portable(a, b, len);
#endif
}

// Canonical pairwise binary-tree reduction in-place over blk[0..n_blocks-1].
inline DD64 dd64_pairwise_tree_reduce(DD64 *blk, std::size_t n_blocks) noexcept {
    if (n_blocks == 0U) {
        return DD64{0.0, 0.0};
    }
    for (std::size_t stride = 1U; stride < n_blocks; stride <<= 1U) {
        const std::size_t step = stride << 1U;
        for (std::size_t b = 0U; b + stride < n_blocks; b += step) {
            blk[b] = DD64::merge_robust(blk[b], blk[b + stride]);
        }
    }
    return blk[0];
}

// Streaming O(1)-stack carry tree producing the EXACT 0-ULP identical reduction DAG
// to dd64_pairwise_tree_reduce(blk, n_blocks) with zero heap allocation!
struct DD64CanonicalTreeStack {
    DD64 carry[64]{};
    uint64_t mask = 0ULL;

    inline void push(DD64 cur) noexcept {
        uint32_t level = 0U;
        while ((mask & (1ULL << level)) != 0ULL) {
            cur = DD64::merge_robust(carry[level], cur);
            mask &= ~(1ULL << level);
            ++level;
        }
        carry[level] = cur;
        mask |= (1ULL << level);
    }

    inline DD64 finalize() const noexcept {
        if (mask == 0ULL) {
            return DD64{0.0, 0.0};
        }
        uint64_t m = mask;
        const uint32_t first = static_cast<uint32_t>(std::countr_zero(m));
        DD64 acc = carry[first];
        m &= (m - 1ULL);
        while (m != 0ULL) {
            const uint32_t lvl = static_cast<uint32_t>(std::countr_zero(m));
            acc = DD64::merge_robust(carry[lvl], acc);
            m &= (m - 1ULL);
        }
        return acc;
    }
};

inline DD64 krepro_eft_sum_cold_ieee(const double *x, std::size_t n,
                                     bool force_portable) noexcept {
    bool has_nan = false;
    bool has_pos_inf = false;
    bool has_neg_inf = false;
    double max_abs = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
        const double v = x[i];
        const uint64_t bits = std::bit_cast<uint64_t>(v);
        const uint64_t mag = bits & IEEE754_F64_ABS_MASK;
        if (mag >= IEEE754_F64_EXP_MASK) {
            if (mag > IEEE754_F64_EXP_MASK) {
                has_nan = true;
            } else if ((bits >> 63U) != 0ULL) {
                has_neg_inf = true;
            } else {
                has_pos_inf = true;
            }
        } else {
            const double av = std::bit_cast<double>(mag);
            if (av > max_abs) {
                max_abs = av;
            }
        }
    }
    if (has_nan || (has_pos_inf && has_neg_inf)) {
        return DD64{std::numeric_limits<double>::quiet_NaN(), 0.0};
    }
    if (has_pos_inf) {
        return DD64{std::numeric_limits<double>::infinity(), 0.0};
    }
    if (has_neg_inf) {
        return DD64{-std::numeric_limits<double>::infinity(), 0.0};
    }
    if (max_abs == 0.0) {
        return DD64{0.0, 0.0};
    }
    int max_exp = 0;
    (void)std::frexp(max_abs, &max_exp);
    const int shift = -max_exp - 2;
    const std::size_t n_blocks =
        (n / KREPRO_BLOCK_SIZE) + static_cast<std::size_t>((n % KREPRO_BLOCK_SIZE) != 0U);
    DD64CanonicalTreeStack stack{};
    double sx[KREPRO_BLOCK_SIZE];
    for (std::size_t b = 0U; b < n_blocks; ++b) {
        const std::size_t lo = b * KREPRO_BLOCK_SIZE;
        const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
        for (std::size_t j = 0U; j < len; ++j) {
            sx[j] = std::ldexp(x[lo + j], shift);
        }
        stack.push(force_portable ? simd8_eft_sum_block_portable(sx, len)
                                  : simd8_eft_sum_block_simd(sx, len));
    }
    const DD64 scaled = stack.finalize();
    if (scaled.hi == 0.0 && scaled.lo == 0.0) {
        return DD64{0.0, 0.0};
    }
    const double r_hi = std::ldexp(scaled.hi, -shift);
    if (!is_finite_f64_bits(r_hi)) {
        return DD64{r_hi, 0.0};
    }
    const double r_lo = std::ldexp(scaled.lo, -shift);
    const double r_sum = r_hi + r_lo;
    if (!is_finite_f64_bits(r_lo) || !is_finite_f64_bits(r_sum)) {
        return DD64{r_sum, 0.0};
    }
    return DD64::quick_two_sum(r_hi, r_lo);
}

inline DD64 krepro_eft_dot_cold_ieee(const double *a, const double *b, std::size_t n,
                                     bool force_portable) noexcept {
    bool has_nan = false;
    bool has_pos_inf = false;
    bool has_neg_inf = false;
    double max_abs_a = 0.0;
    double max_abs_b = 0.0;
    for (std::size_t i = 0U; i < n; ++i) {
        const double ai = a[i];
        const double bi = b[i];
        if (!is_finite_f64_bits(ai) || !is_finite_f64_bits(bi)) {
            const double p = ai * bi;
            const uint64_t bits = std::bit_cast<uint64_t>(p);
            const uint64_t mag = bits & IEEE754_F64_ABS_MASK;
            if (mag > IEEE754_F64_EXP_MASK) {
                has_nan = true;
            } else if (mag == IEEE754_F64_EXP_MASK) {
                if ((bits >> 63U) != 0ULL) {
                    has_neg_inf = true;
                } else {
                    has_pos_inf = true;
                }
            }
        } else {
            const double aa = std::bit_cast<double>(std::bit_cast<uint64_t>(ai) & IEEE754_F64_ABS_MASK);
            const double ab = std::bit_cast<double>(std::bit_cast<uint64_t>(bi) & IEEE754_F64_ABS_MASK);
            if (aa > max_abs_a) {
                max_abs_a = aa;
            }
            if (ab > max_abs_b) {
                max_abs_b = ab;
            }
        }
    }
    if (has_nan || (has_pos_inf && has_neg_inf)) {
        return DD64{std::numeric_limits<double>::quiet_NaN(), 0.0};
    }
    if (has_pos_inf) {
        return DD64{std::numeric_limits<double>::infinity(), 0.0};
    }
    if (has_neg_inf) {
        return DD64{-std::numeric_limits<double>::infinity(), 0.0};
    }
    if (max_abs_a == 0.0 || max_abs_b == 0.0) {
        return DD64{0.0, 0.0};
    }
    int exp_a = 0;
    int exp_b = 0;
    (void)std::frexp(max_abs_a, &exp_a);
    (void)std::frexp(max_abs_b, &exp_b);
    const int shift_a = -exp_a - 2;
    const int shift_b = -exp_b - 2;
    const int total_unshift = -(shift_a + shift_b);
    const std::size_t n_blocks =
        (n / KREPRO_BLOCK_SIZE) + static_cast<std::size_t>((n % KREPRO_BLOCK_SIZE) != 0U);
    DD64CanonicalTreeStack stack{};
    double sa[KREPRO_BLOCK_SIZE];
    double sb[KREPRO_BLOCK_SIZE];
    for (std::size_t blk_i = 0U; blk_i < n_blocks; ++blk_i) {
        const std::size_t lo = blk_i * KREPRO_BLOCK_SIZE;
        const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
        for (std::size_t j = 0U; j < len; ++j) {
            sa[j] = std::ldexp(a[lo + j], shift_a);
            sb[j] = std::ldexp(b[lo + j], shift_b);
        }
        stack.push(force_portable ? simd8_eft_dot_block_portable(sa, sb, len)
                                  : simd8_eft_dot_block_simd(sa, sb, len));
    }
    const DD64 scaled = stack.finalize();
    if (scaled.hi == 0.0 && scaled.lo == 0.0) {
        return DD64{0.0, 0.0};
    }
    const double r_hi = std::ldexp(scaled.hi, total_unshift);
    if (!is_finite_f64_bits(r_hi)) {
        return DD64{r_hi, 0.0};
    }
    const double r_lo = std::ldexp(scaled.lo, total_unshift);
    const double r_sum = r_hi + r_lo;
    if (!is_finite_f64_bits(r_lo) || !is_finite_f64_bits(r_sum)) {
        return DD64{r_sum, 0.0};
    }
    return DD64::quick_two_sum(r_hi, r_lo);
}

inline DD64 krepro_eft_sum_dd64(const double *x, std::size_t n, int num_threads = 0,
                                bool force_portable = false) noexcept {
    if (x == nullptr || n == 0U) {
        return DD64{0.0, 0.0};
    }
    const std::size_t n_blocks =
        (n / KREPRO_BLOCK_SIZE) + static_cast<std::size_t>((n % KREPRO_BLOCK_SIZE) != 0U);
    DD64 res{0.0, 0.0};
    if (n_blocks == 1U) {
        res = force_portable ? simd8_eft_sum_block_portable(x, n) : simd8_eft_sum_block_simd(x, n);
    } else {
        bool computed = false;
#if defined(_OPENMP)
        int eff_t = (num_threads > 0) ? num_threads : omp_get_max_threads();
        const int hw = std::max(1, omp_get_num_procs());
        if (eff_t < 1) {
            eff_t = 1;
        } else if (eff_t > hw) {
            eff_t = hw;
        }
        if (eff_t > 1 && n_blocks >= 64U) {
            try {
                std::vector<DD64> blk(n_blocks);
                #pragma omp parallel for schedule(dynamic, 64) num_threads(eff_t)
                for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                    const std::size_t b = static_cast<std::size_t>(bi);
                    const std::size_t lo = b * KREPRO_BLOCK_SIZE;
                    const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
                    blk[b] = force_portable ? simd8_eft_sum_block_portable(x + lo, len)
                                            : simd8_eft_sum_block_simd(x + lo, len);
                }
                res = dd64_pairwise_tree_reduce(blk.data(), n_blocks);
                computed = true;
            } catch (...) {
                // OOM fallback: exact 0-ULP identical O(1)-stack carry tree!
            }
        }
#else
        (void)num_threads;
#endif
        if (!computed) {
            DD64CanonicalTreeStack stack{};
            for (std::size_t b = 0U; b < n_blocks; ++b) {
                const std::size_t lo = b * KREPRO_BLOCK_SIZE;
                const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
                stack.push(force_portable ? simd8_eft_sum_block_portable(x + lo, len)
                                          : simd8_eft_sum_block_simd(x + lo, len));
            }
            res = stack.finalize();
        }
    }
    if (!is_finite_f64_bits(res.hi) || !is_finite_f64_bits(res.lo) ||
        !is_finite_f64_bits(res.to_double())) {
        return krepro_eft_sum_cold_ieee(x, n, force_portable);
    }
    return res;
}

inline DD64 krepro_eft_dot_dd64(const double *a, const double *b, std::size_t n,
                                int num_threads = 0, bool force_portable = false) noexcept {
    if (a == nullptr || b == nullptr || n == 0U) {
        return DD64{0.0, 0.0};
    }
    const std::size_t n_blocks =
        (n / KREPRO_BLOCK_SIZE) + static_cast<std::size_t>((n % KREPRO_BLOCK_SIZE) != 0U);
    DD64 res{0.0, 0.0};
    if (n_blocks == 1U) {
        res = force_portable ? simd8_eft_dot_block_portable(a, b, n)
                             : simd8_eft_dot_block_simd(a, b, n);
    } else {
        bool computed = false;
#if defined(_OPENMP)
        int eff_t = (num_threads > 0) ? num_threads : omp_get_max_threads();
        const int hw = std::max(1, omp_get_num_procs());
        if (eff_t < 1) {
            eff_t = 1;
        } else if (eff_t > hw) {
            eff_t = hw;
        }
        if (eff_t > 1 && n_blocks >= 64U) {
            try {
                std::vector<DD64> blk(n_blocks);
                #pragma omp parallel for schedule(dynamic, 64) num_threads(eff_t)
                for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                    const std::size_t blk_i = static_cast<std::size_t>(bi);
                    const std::size_t lo = blk_i * KREPRO_BLOCK_SIZE;
                    const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
                    blk[blk_i] = force_portable ? simd8_eft_dot_block_portable(a + lo, b + lo, len)
                                                : simd8_eft_dot_block_simd(a + lo, b + lo, len);
                }
                res = dd64_pairwise_tree_reduce(blk.data(), n_blocks);
                computed = true;
            } catch (...) {
                // OOM fallback: exact 0-ULP identical O(1)-stack carry tree!
            }
        }
#else
        (void)num_threads;
#endif
        if (!computed) {
            DD64CanonicalTreeStack stack{};
            for (std::size_t blk_i = 0U; blk_i < n_blocks; ++blk_i) {
                const std::size_t lo = blk_i * KREPRO_BLOCK_SIZE;
                const std::size_t len = std::min(KREPRO_BLOCK_SIZE, n - lo);
                stack.push(force_portable ? simd8_eft_dot_block_portable(a + lo, b + lo, len)
                                          : simd8_eft_dot_block_simd(a + lo, b + lo, len));
            }
            res = stack.finalize();
        }
    }
    if (!is_finite_f64_bits(res.hi) || !is_finite_f64_bits(res.lo) ||
        !is_finite_f64_bits(res.to_double())) {
        return krepro_eft_dot_cold_ieee(a, b, n, force_portable);
    }
    return res;
}

// ---------------------------------------------------------------------------
// Native-SoA9 ([9, N]) Zero-Spill Branchless 9-Register SIMD Sorting Engine
// ---------------------------------------------------------------------------
// Sanitizes non-finites once on ingest (NaN -> +0.0, +Inf -> +0.25, -Inf -> -0.25,
// -0.0 -> +0.0) so branchless min/max sorting networks produce 0-bit identical
// IEEE-754 output across ARM64 NEON, x86-64 AVX2/AVX-512, and Portable scalar!
inline double sanitize_q9_f64_scalar(double v) noexcept {
    const uint64_t bits = std::bit_cast<uint64_t>(v);
    const uint64_t mag = bits & IEEE754_F64_ABS_MASK;
    if (mag >= IEEE754_F64_EXP_MASK) {
        if (mag == IEEE754_F64_EXP_MASK) {
            return (bits >> 63U) != 0ULL ? -0.25 : 0.25;
        }
        return 0.0;
    }
    return v + 0.0; // Canonicalizes -0.0 -> +0.0 in IEEE-754 round-to-nearest-even
}

inline void sort9_clean_scalar_row(double q[9], bool fixed_q50) noexcept {
    auto cswap = [](double &a, double &b) noexcept {
        const double mn = (a < b) ? a : b;
        const double mx = (a < b) ? b : a;
        a = mn;
        b = mx;
    };
    if (fixed_q50) {
        const double q50 = q[4];
        for (int k = 0; k < 4; ++k) {
            q[k] = (q[k] < q50) ? q[k] : q50;
        }
        for (int k = 5; k < 9; ++k) {
            q[k] = (q[k] > q50) ? q[k] : q50;
        }
        cswap(q[0], q[1]);
        cswap(q[2], q[3]);
        cswap(q[0], q[2]);
        cswap(q[1], q[3]);
        cswap(q[1], q[2]);

        cswap(q[5], q[6]);
        cswap(q[7], q[8]);
        cswap(q[5], q[7]);
        cswap(q[6], q[8]);
        cswap(q[6], q[7]);
    } else {
        cswap(q[0], q[1]);
        cswap(q[3], q[4]);
        cswap(q[6], q[7]);
        cswap(q[1], q[2]);
        cswap(q[4], q[5]);
        cswap(q[7], q[8]);
        cswap(q[0], q[1]);
        cswap(q[3], q[4]);
        cswap(q[6], q[7]);
        cswap(q[0], q[3]);
        cswap(q[3], q[6]);
        cswap(q[0], q[3]);
        cswap(q[1], q[4]);
        cswap(q[4], q[7]);
        cswap(q[1], q[4]);
        cswap(q[2], q[5]);
        cswap(q[5], q[8]);
        cswap(q[2], q[5]);
        cswap(q[1], q[3]);
        cswap(q[5], q[7]);
        cswap(q[2], q[6]);
        cswap(q[4], q[6]);
        cswap(q[2], q[4]);
        cswap(q[2], q[3]);
        cswap(q[5], q[6]);
    }
}

inline void native_soa9_tile_scalar(std::size_t lo, std::size_t hi, std::size_t stride,
                                    const double *q_in, double *q_out, bool fixed_q50) noexcept {
    for (std::size_t i = lo; i < hi; ++i) {
        double q[9];
        for (std::size_t k = 0U; k < 9U; ++k) {
            q[k] = sanitize_q9_f64_scalar(q_in[k * stride + i]);
        }
        sort9_clean_scalar_row(q, fixed_q50);
        for (std::size_t k = 0U; k < 9U; ++k) {
            q_out[k * stride + i] = q[k];
        }
    }
}

inline void native_soa9_tile_simd(std::size_t lo, std::size_t hi, std::size_t stride,
                                  const double *q_in, double *q_out, bool fixed_q50) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__AVX512F__) || defined(__AVX2__)
    const double *in0 = q_in + 0U * stride;
    const double *in1 = q_in + 1U * stride;
    const double *in2 = q_in + 2U * stride;
    const double *in3 = q_in + 3U * stride;
    const double *in4 = q_in + 4U * stride;
    const double *in5 = q_in + 5U * stride;
    const double *in6 = q_in + 6U * stride;
    const double *in7 = q_in + 7U * stride;
    const double *in8 = q_in + 8U * stride;

    double *out0 = q_out + 0U * stride;
    double *out1 = q_out + 1U * stride;
    double *out2 = q_out + 2U * stride;
    double *out3 = q_out + 3U * stride;
    double *out4 = q_out + 4U * stride;
    double *out5 = q_out + 5U * stride;
    double *out6 = q_out + 6U * stride;
    double *out7 = q_out + 7U * stride;
    double *out8 = q_out + 8U * stride;
#endif

    std::size_t i = lo;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    const float64x2_t v_pinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
    const float64x2_t v_ninf = vdupq_n_f64(-std::numeric_limits<double>::infinity());
    const float64x2_t v_p025 = vdupq_n_f64(0.25);
    const float64x2_t v_n025 = vdupq_n_f64(-0.25);
    auto sanitize2 = [&](float64x2_t v) noexcept -> float64x2_t {
        const uint64x2_t not_nan = vceqq_f64(v, v);
        const uint64x2_t is_pinf = vceqq_f64(v, v_pinf);
        const uint64x2_t is_ninf = vceqq_f64(v, v_ninf);
        v = vbslq_f64(not_nan, v, v_zero);
        v = vbslq_f64(is_pinf, v_p025, v);
        v = vbslq_f64(is_ninf, v_n025, v);
        return vaddq_f64(v, v_zero);
    };
    auto cswap2 = [](float64x2_t &a, float64x2_t &b) noexcept {
        const float64x2_t mn = vminnmq_f64(a, b);
        const float64x2_t mx = vmaxnmq_f64(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 2U <= hi; i += 2U) {
        float64x2_t q0 = sanitize2(vld1q_f64(in0 + i));
        float64x2_t q1 = sanitize2(vld1q_f64(in1 + i));
        float64x2_t q2 = sanitize2(vld1q_f64(in2 + i));
        float64x2_t q3 = sanitize2(vld1q_f64(in3 + i));
        float64x2_t q4 = sanitize2(vld1q_f64(in4 + i));
        float64x2_t q5 = sanitize2(vld1q_f64(in5 + i));
        float64x2_t q6 = sanitize2(vld1q_f64(in6 + i));
        float64x2_t q7 = sanitize2(vld1q_f64(in7 + i));
        float64x2_t q8 = sanitize2(vld1q_f64(in8 + i));
        if (fixed_q50) {
            q0 = vminnmq_f64(q0, q4);
            q1 = vminnmq_f64(q1, q4);
            q2 = vminnmq_f64(q2, q4);
            q3 = vminnmq_f64(q3, q4);
            q5 = vmaxnmq_f64(q5, q4);
            q6 = vmaxnmq_f64(q6, q4);
            q7 = vmaxnmq_f64(q7, q4);
            q8 = vmaxnmq_f64(q8, q4);
            cswap2(q0, q1);
            cswap2(q2, q3);
            cswap2(q0, q2);
            cswap2(q1, q3);
            cswap2(q1, q2);
            cswap2(q5, q6);
            cswap2(q7, q8);
            cswap2(q5, q7);
            cswap2(q6, q8);
            cswap2(q6, q7);
        } else {
            cswap2(q0, q1);
            cswap2(q3, q4);
            cswap2(q6, q7);
            cswap2(q1, q2);
            cswap2(q4, q5);
            cswap2(q7, q8);
            cswap2(q0, q1);
            cswap2(q3, q4);
            cswap2(q6, q7);
            cswap2(q0, q3);
            cswap2(q3, q6);
            cswap2(q0, q3);
            cswap2(q1, q4);
            cswap2(q4, q7);
            cswap2(q1, q4);
            cswap2(q2, q5);
            cswap2(q5, q8);
            cswap2(q2, q5);
            cswap2(q1, q3);
            cswap2(q5, q7);
            cswap2(q2, q6);
            cswap2(q4, q6);
            cswap2(q2, q4);
            cswap2(q2, q3);
            cswap2(q5, q6);
        }
        vst1q_f64(out0 + i, q0);
        vst1q_f64(out1 + i, q1);
        vst1q_f64(out2 + i, q2);
        vst1q_f64(out3 + i, q3);
        vst1q_f64(out4 + i, q4);
        vst1q_f64(out5 + i, q5);
        vst1q_f64(out6 + i, q6);
        vst1q_f64(out7 + i, q7);
        vst1q_f64(out8 + i, q8);
    }
#elif defined(__AVX512F__)
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_pinf = _mm512_set1_pd(std::numeric_limits<double>::infinity());
    const __m512d v_ninf = _mm512_set1_pd(-std::numeric_limits<double>::infinity());
    const __m512d v_p025 = _mm512_set1_pd(0.25);
    const __m512d v_n025 = _mm512_set1_pd(-0.25);
    auto sanitize8 = [&](__m512d v) noexcept -> __m512d {
        const __mmask8 is_nan = _mm512_cmp_pd_mask(v, v, _CMP_UNORD_Q);
        const __mmask8 is_pinf = _mm512_cmp_pd_mask(v, v_pinf, _CMP_EQ_OQ);
        const __mmask8 is_ninf = _mm512_cmp_pd_mask(v, v_ninf, _CMP_EQ_OQ);
        v = _mm512_mask_mov_pd(v, is_nan, v_zero);
        v = _mm512_mask_mov_pd(v, is_pinf, v_p025);
        v = _mm512_mask_mov_pd(v, is_ninf, v_n025);
        return _mm512_add_pd(v, v_zero);
    };
    // Avoid GCC-12 <avx512fintrin.h> _mm512_undefined_pd() (-Werror=maybe-uninitialized, PR 105593);
    // mask=0xFF lowers to identical unmasked EVEX vminpd/vmaxpd %zmm,%zmm,%zmm.
    auto min8 = [](__m512d a, __m512d b) noexcept -> __m512d {
        return _mm512_mask_min_pd(a, static_cast<__mmask8>(0xFFU), a, b);
    };
    auto max8 = [](__m512d a, __m512d b) noexcept -> __m512d {
        return _mm512_mask_max_pd(a, static_cast<__mmask8>(0xFFU), a, b);
    };
    auto cswap8 = [&](__m512d &a, __m512d &b) noexcept {
        const __m512d mn = min8(a, b);
        const __m512d mx = max8(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 8U <= hi; i += 8U) {
        __m512d q0 = sanitize8(_mm512_loadu_pd(in0 + i));
        __m512d q1 = sanitize8(_mm512_loadu_pd(in1 + i));
        __m512d q2 = sanitize8(_mm512_loadu_pd(in2 + i));
        __m512d q3 = sanitize8(_mm512_loadu_pd(in3 + i));
        __m512d q4 = sanitize8(_mm512_loadu_pd(in4 + i));
        __m512d q5 = sanitize8(_mm512_loadu_pd(in5 + i));
        __m512d q6 = sanitize8(_mm512_loadu_pd(in6 + i));
        __m512d q7 = sanitize8(_mm512_loadu_pd(in7 + i));
        __m512d q8 = sanitize8(_mm512_loadu_pd(in8 + i));
        if (fixed_q50) {
            q0 = min8(q0, q4);
            q1 = min8(q1, q4);
            q2 = min8(q2, q4);
            q3 = min8(q3, q4);
            q5 = max8(q5, q4);
            q6 = max8(q6, q4);
            q7 = max8(q7, q4);
            q8 = max8(q8, q4);
            cswap8(q0, q1);
            cswap8(q2, q3);
            cswap8(q0, q2);
            cswap8(q1, q3);
            cswap8(q1, q2);
            cswap8(q5, q6);
            cswap8(q7, q8);
            cswap8(q5, q7);
            cswap8(q6, q8);
            cswap8(q6, q7);
        } else {
            cswap8(q0, q1);
            cswap8(q3, q4);
            cswap8(q6, q7);
            cswap8(q1, q2);
            cswap8(q4, q5);
            cswap8(q7, q8);
            cswap8(q0, q1);
            cswap8(q3, q4);
            cswap8(q6, q7);
            cswap8(q0, q3);
            cswap8(q3, q6);
            cswap8(q0, q3);
            cswap8(q1, q4);
            cswap8(q4, q7);
            cswap8(q1, q4);
            cswap8(q2, q5);
            cswap8(q5, q8);
            cswap8(q2, q5);
            cswap8(q1, q3);
            cswap8(q5, q7);
            cswap8(q2, q6);
            cswap8(q4, q6);
            cswap8(q2, q4);
            cswap8(q2, q3);
            cswap8(q5, q6);
        }
        _mm512_storeu_pd(out0 + i, q0);
        _mm512_storeu_pd(out1 + i, q1);
        _mm512_storeu_pd(out2 + i, q2);
        _mm512_storeu_pd(out3 + i, q3);
        _mm512_storeu_pd(out4 + i, q4);
        _mm512_storeu_pd(out5 + i, q5);
        _mm512_storeu_pd(out6 + i, q6);
        _mm512_storeu_pd(out7 + i, q7);
        _mm512_storeu_pd(out8 + i, q8);
    }
#elif defined(__AVX2__)
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_pinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    const __m256d v_ninf = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    const __m256d v_p025 = _mm256_set1_pd(0.25);
    const __m256d v_n025 = _mm256_set1_pd(-0.25);
    auto sanitize4 = [&](__m256d v) noexcept -> __m256d {
        const __m256d is_nan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
        const __m256d is_pinf = _mm256_cmp_pd(v, v_pinf, _CMP_EQ_OQ);
        const __m256d is_ninf = _mm256_cmp_pd(v, v_ninf, _CMP_EQ_OQ);
        v = _mm256_blendv_pd(v, v_zero, is_nan);
        v = _mm256_blendv_pd(v, v_p025, is_pinf);
        v = _mm256_blendv_pd(v, v_n025, is_ninf);
        return _mm256_add_pd(v, v_zero);
    };
    auto cswap4 = [](__m256d &a, __m256d &b) noexcept {
        const __m256d mn = _mm256_min_pd(a, b);
        const __m256d mx = _mm256_max_pd(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 4U <= hi; i += 4U) {
        __m256d q0 = sanitize4(_mm256_loadu_pd(in0 + i));
        __m256d q1 = sanitize4(_mm256_loadu_pd(in1 + i));
        __m256d q2 = sanitize4(_mm256_loadu_pd(in2 + i));
        __m256d q3 = sanitize4(_mm256_loadu_pd(in3 + i));
        __m256d q4 = sanitize4(_mm256_loadu_pd(in4 + i));
        __m256d q5 = sanitize4(_mm256_loadu_pd(in5 + i));
        __m256d q6 = sanitize4(_mm256_loadu_pd(in6 + i));
        __m256d q7 = sanitize4(_mm256_loadu_pd(in7 + i));
        __m256d q8 = sanitize4(_mm256_loadu_pd(in8 + i));
        if (fixed_q50) {
            q0 = _mm256_min_pd(q0, q4);
            q1 = _mm256_min_pd(q1, q4);
            q2 = _mm256_min_pd(q2, q4);
            q3 = _mm256_min_pd(q3, q4);
            q5 = _mm256_max_pd(q5, q4);
            q6 = _mm256_max_pd(q6, q4);
            q7 = _mm256_max_pd(q7, q4);
            q8 = _mm256_max_pd(q8, q4);
            cswap4(q0, q1);
            cswap4(q2, q3);
            cswap4(q0, q2);
            cswap4(q1, q3);
            cswap4(q1, q2);
            cswap4(q5, q6);
            cswap4(q7, q8);
            cswap4(q5, q7);
            cswap4(q6, q8);
            cswap4(q6, q7);
        } else {
            cswap4(q0, q1);
            cswap4(q3, q4);
            cswap4(q6, q7);
            cswap4(q1, q2);
            cswap4(q4, q5);
            cswap4(q7, q8);
            cswap4(q0, q1);
            cswap4(q3, q4);
            cswap4(q6, q7);
            cswap4(q0, q3);
            cswap4(q3, q6);
            cswap4(q0, q3);
            cswap4(q1, q4);
            cswap4(q4, q7);
            cswap4(q1, q4);
            cswap4(q2, q5);
            cswap4(q5, q8);
            cswap4(q2, q5);
            cswap4(q1, q3);
            cswap4(q5, q7);
            cswap4(q2, q6);
            cswap4(q4, q6);
            cswap4(q2, q4);
            cswap4(q2, q3);
            cswap4(q5, q6);
        }
        _mm256_storeu_pd(out0 + i, q0);
        _mm256_storeu_pd(out1 + i, q1);
        _mm256_storeu_pd(out2 + i, q2);
        _mm256_storeu_pd(out3 + i, q3);
        _mm256_storeu_pd(out4 + i, q4);
        _mm256_storeu_pd(out5 + i, q5);
        _mm256_storeu_pd(out6 + i, q6);
        _mm256_storeu_pd(out7 + i, q7);
        _mm256_storeu_pd(out8 + i, q8);
    }
#endif
    if (i < hi) {
        native_soa9_tile_scalar(i, hi, stride, q_in, q_out, fixed_q50);
    }
}

inline void native_soa9_clean_and_sort(std::size_t n_rows, const double *q_in_soa9,
                                       double *q_out_soa9, bool fixed_q50, int num_threads = 0,
                                       bool force_portable = false) noexcept {
    if (n_rows == 0U || q_in_soa9 == nullptr || q_out_soa9 == nullptr) {
        return;
    }
    constexpr std::size_t TILE = 64U; // 512 bytes = 4 x 128B L2 cache lines (0 false sharing!)
    const std::size_t n_tiles = (n_rows + TILE - 1U) / TILE;

#if defined(_OPENMP)
    int eff_t = (num_threads > 0) ? num_threads : omp_get_max_threads();
    const int hw = std::max(1, omp_get_num_procs());
    if (eff_t < 1) {
        eff_t = 1;
    } else if (eff_t > hw) {
        eff_t = hw;
    }
    #pragma omp parallel for schedule(dynamic, 16) num_threads(eff_t) if (eff_t > 1 && n_tiles >= 16U)
    for (int64_t ti = 0; ti < static_cast<int64_t>(n_tiles); ++ti) {
        const std::size_t lo = static_cast<std::size_t>(ti) * TILE;
        const std::size_t hi = std::min(lo + TILE, n_rows);
        if (force_portable) {
            native_soa9_tile_scalar(lo, hi, n_rows, q_in_soa9, q_out_soa9, fixed_q50);
        } else {
            native_soa9_tile_simd(lo, hi, n_rows, q_in_soa9, q_out_soa9, fixed_q50);
        }
    }
#else
    (void)num_threads;
    for (std::size_t ti = 0U; ti < n_tiles; ++ti) {
        const std::size_t lo = ti * TILE;
        const std::size_t hi = std::min(lo + TILE, n_rows);
        if (force_portable) {
            native_soa9_tile_scalar(lo, hi, n_rows, q_in_soa9, q_out_soa9, fixed_q50);
        } else {
            native_soa9_tile_simd(lo, hi, n_rows, q_in_soa9, q_out_soa9, fixed_q50);
        }
    }
#endif
}

// ---------------------------------------------------------------------------
// Endogenous LOB Book, Level-33 Overflow Bucket & Obizhaeva-Wang Decay (§17.5.2)
// ---------------------------------------------------------------------------
inline constexpr uint64_t make_depl_key(uint8_t side, int64_t price_tick_i64) noexcept {
    const uint64_t side_bit = static_cast<uint64_t>(side & 1U) << 63U;
    const uint64_t px_bits = static_cast<uint64_t>(price_tick_i64) & 0x7FFFFFFFFFFFFFFFULL;
    return side_bit | px_bits;
}

inline constexpr uint8_t depl_key_side(uint64_t key) noexcept {
    return static_cast<uint8_t>((key >> 63U) & 1ULL);
}

inline constexpr int64_t depl_key_price(uint64_t key) noexcept {
    return static_cast<int64_t>(key & 0x7FFFFFFFFFFFFFFFULL);
}

// Canonical Fixed-Point Flat L2 Book + 32-Slot Depletion Table + Level-33 Overflow Bucket
// Naturally 8-byte aligned C wire struct (alignof == 8, zero hidden padding).
struct V15FlatBookL2 {
    int64_t bid_px_i64[BOOK_MAX_LEVELS];
    int64_t bid_qty_i64[BOOK_MAX_LEVELS];
    int64_t ask_px_i64[BOOK_MAX_LEVELS];
    int64_t ask_qty_i64[BOOK_MAX_LEVELS];
    uint64_t depl_key[DEPL_TABLE_SLOTS];         // 0 = unused; bit63=side (0=bid, 1=ask), bits0..62=px
    int64_t depl_qty_i64[DEPL_TABLE_SLOTS];
    int64_t depl_ts_ns[DEPL_TABLE_SLOTS];
    int64_t overflow_shadow_depl_i64[2];         // Level-33+ conservative shadow depletion per side
    int64_t overflow_ts_ns[2];
    int64_t extreme_px_i64[2];                   // Extreme depleted price per side: [0]=min bid, [1]=max ask
    int64_t ow_trans_q32;                        // Signed Q32.32 transient OW state
    int64_t ow_perm_q32;                         // Signed Q32.32 permanent OW state
    uint64_t quote_seq_no;
    int64_t last_ts_ns;
    uint8_t has_committed_ts;                    // 5B-P1-1: 1 = last_ts_ns committed (even at t=0!)
    uint8_t reserved[7];                         // Explicit zero pad preserving natural alignof==8
};
static_assert(sizeof(V15FlatBookL2) == 1176);
static_assert(alignof(V15FlatBookL2) == 8);
static_assert(offsetof(V15FlatBookL2, has_committed_ts) == 1168);
static_assert(std::is_standard_layout_v<V15FlatBookL2>);
static_assert(std::is_trivially_copyable_v<V15FlatBookL2>);

// Convert non-negative widened nanosecond delta to Q32.32 seconds: round_ties_even(dt_ns * 2^32 / 1e9).
inline uint64_t dt_ns_to_q32_sec(i128 dt_ns) noexcept {
    if (dt_ns <= 0) {
        return 0ULL;
    }
    const u128 udt = static_cast<u128>(dt_ns);
    if ((udt >> 96U) != 0) {
        return std::numeric_limits<uint64_t>::max();
    }
    const u128 num = udt << 32U;
    u128 q = 0;
    if (!round_ties_even_div_u128(num, static_cast<u128>(1'000'000'000ULL), q)) {
        return std::numeric_limits<uint64_t>::max();
    }
    if (q > static_cast<u128>(std::numeric_limits<uint64_t>::max())) {
        return std::numeric_limits<uint64_t>::max();
    }
    return static_cast<uint64_t>(q);
}

inline uint64_t decay_arg_q32(uint64_t rho_q32_per_sec, i128 dt_ns) noexcept {
    if (rho_q32_per_sec == 0ULL || dt_ns <= 0) {
        return 0ULL;
    }
    const uint64_t dt_q32 = dt_ns_to_q32_sec(dt_ns);
    const u128 prod = static_cast<u128>(rho_q32_per_sec) * static_cast<u128>(dt_q32);
    const u128 x = round_ties_even_shr_u128(prod, 32U);
    if (x >= static_cast<u128>(33ULL * LN2_Q32)) {
        return 33ULL * LN2_Q32;
    }
    return static_cast<uint64_t>(x);
}

inline int64_t decay_i64_with_mult(int64_t val, uint64_t mult) noexcept {
    if (val == 0 || mult == Q32_ONE) {
        return val;
    }
    if (mult == 0ULL) {
        return 0;
    }
    const bool neg = val < 0;
    const u128 mag = static_cast<u128>(abs_i64_to_u64(val));
    const u128 scaled = round_ties_even_shr_u128(mag * static_cast<u128>(mult), 32U);
    if (!neg) {
        return (scaled > static_cast<u128>(std::numeric_limits<int64_t>::max()))
                   ? std::numeric_limits<int64_t>::max()
                   : static_cast<int64_t>(scaled);
    }
    const u128 neg_lim = static_cast<u128>(std::numeric_limits<int64_t>::max()) + u128{1};
    if (scaled >= neg_lim) {
        return std::numeric_limits<int64_t>::min();
    }
    return -static_cast<int64_t>(scaled);
}

inline int64_t decay_i64_with_exp_neg(int64_t val, uint64_t x_q32) noexcept {
    if (val == 0 || x_q32 == 0ULL) {
        return val;
    }
    return decay_i64_with_mult(val, exp_neg_q32(x_q32));
}

// Conservative toward-zero (truncating) decay for Gatheral mode-1 transient impact:
// ensures |I_{t^-}^T| <= delta * |I_{t-1}^T| with zero sticky-quantization freeze.
inline int64_t decay_i64_trunc_with_exp_neg(int64_t val, uint64_t x_q32) noexcept {
    if (val == 0 || x_q32 == 0ULL) {
        return val;
    }
    const uint64_t mult = exp_neg_q32(x_q32);
    if (mult == Q32_ONE) {
        return val;
    }
    if (mult == 0ULL) {
        return 0;
    }
    const bool neg = val < 0;
    const u128 mag = static_cast<u128>(abs_i64_to_u64(val));
    const u128 scaled = (mag * static_cast<u128>(mult)) >> 32U;
    return neg ? -static_cast<int64_t>(scaled) : static_cast<int64_t>(scaled);
}

// Exact fused 256-bit division: (a * b * c) / (adv_micro * 2^32) -> (q_floor, rem, den).
// Eliminates all intermediate Q32.32 rounding amplification (a, b, c, adv < 2^63 => num < 2^189).
inline bool mul3_div_u256_q32(uint64_t a, uint64_t b, uint64_t c, uint64_t adv_micro,
                              u128 &q_floor_out, u128 &rem_out, u128 &den_out) noexcept {
    if (adv_micro == 0ULL) {
        return false;
    }
    if (a == 0ULL || b == 0ULL || c == 0ULL) {
        q_floor_out = 0;
        rem_out = 0;
        den_out = static_cast<u128>(adv_micro) << 32U;
        return true;
    }
    const u128 ab = static_cast<u128>(a) * static_cast<u128>(b);
    const uint64_t ab_lo = static_cast<uint64_t>(ab);
    const uint64_t ab_hi = static_cast<uint64_t>(ab >> 64U);
    const u128 p0 = static_cast<u128>(ab_lo) * static_cast<u128>(c);
    const u128 p1 = static_cast<u128>(ab_hi) * static_cast<u128>(c) + (p0 >> 64U);
    const UInt256 num{{static_cast<uint64_t>(p0), static_cast<uint64_t>(p1),
                       static_cast<uint64_t>(p1 >> 64U), 0ULL}};
    const u128 den = static_cast<u128>(adv_micro) << 32U;
    UInt256 q256 = UInt256::zero();
    u128 rem = 0;
    if (!divmod_u256_u128(num, den, q256, rem) || !q256.fits_u128()) {
        return false;
    }
    q_floor_out = q256.low_u128();
    rem_out = rem;
    den_out = den;
    return true;
}

// Monotone non-decreasing signed Q32.32 linear impact potential g(Q) = sign(Q) * rne(|Q|*sig*lam / (ADV*2^32)).
inline bool signed_linear_ow_rne_u256(int64_t signed_qty, uint64_t sigma_q32, uint64_t lam_q32,
                                      uint64_t adv_micro, i128 &out) noexcept {
    if (signed_qty == 0LL || sigma_q32 == 0ULL || lam_q32 == 0ULL || adv_micro == 0ULL) {
        out = 0;
        return true;
    }
    u128 q_mag = 0;
    u128 rem = 0;
    u128 den = 0;
    if (!mul3_div_u256_q32(abs_i64_to_u64(signed_qty), sigma_q32, lam_q32, adv_micro, q_mag, rem,
                           den)) {
        return false;
    }
    const u128 diff = den - rem;
    if (rem > diff || (rem == diff && ((q_mag & u128{1}) != 0))) {
        if (q_mag == U128_MAX) {
            return false;
        }
        q_mag += u128{1};
    }
    if (signed_qty > 0LL) {
        if (q_mag > static_cast<u128>(I128_MAX)) {
            return false;
        }
        out = static_cast<i128>(q_mag);
    } else {
        const u128 neg_lim = static_cast<u128>(I128_MAX) + u128{1};
        if (q_mag > neg_lim) {
            return false;
        }
        out = (q_mag == neg_lim) ? I128_MIN : -static_cast<i128>(q_mag);
    }
    return true;
}

// Adverse directional Q32.32 shift rounding for Gatheral mode-1 execution price:
// desired > 0 (buy) -> ceil(prod / 2^32); desired < 0 (sell) -> floor(prod / 2^32).
inline bool adverse_shr32_i128(i128 prod, int64_t desired, i128 &out) noexcept {
    if (desired == 0LL) {
        out = round_ties_even_shr_i128(prod, 32U);
        return true;
    }
    constexpr u128 MASK32 = (u128{1} << 32U) - u128{1};
    const bool neg = prod < 0;
    const u128 mag = abs_i128_to_u128(prod);
    u128 q = mag >> 32U;
    const u128 rem = mag & MASK32;
    if (desired > 0LL) {
        // Ceiling toward +inf
        if (!neg) {
            if (rem != 0) {
                q += u128{1};
            }
            if (q > static_cast<u128>(I128_MAX)) {
                return false;
            }
            out = static_cast<i128>(q);
        } else {
            out = -static_cast<i128>(q);
        }
    } else {
        // Floor toward -inf
        if (!neg) {
            out = static_cast<i128>(q);
        } else {
            if (rem != 0) {
                q += u128{1};
            }
            const u128 neg_lim = static_cast<u128>(I128_MAX) + u128{1};
            if (q > neg_lim) {
                return false;
            }
            out = (q == neg_lim) ? I128_MIN : -static_cast<i128>(q);
        }
    }
    return true;
}

// 4B-P1-1 + 5B-P1-1: Detect fresh uninitialized L2 book (has_committed_ts==0 AND either INT64_MIN
// sentinel or zero-initialized empty book) so negative pre-1970 timestamps work while a committed
// zero-fill at Unix epoch t=0 rejects subsequent backdated t=-1 ns fail-closed!
inline bool book_is_unset_ts(const V15FlatBookL2 &book) noexcept {
    if (book.has_committed_ts != 0U) {
        return false;
    }
    if (book.last_ts_ns == std::numeric_limits<int64_t>::min()) {
        return true;
    }
    if (book.last_ts_ns != 0LL || book.quote_seq_no != 0ULL || book.ow_trans_q32 != 0LL ||
        book.ow_perm_q32 != 0LL || book.overflow_shadow_depl_i64[0] != 0LL ||
        book.overflow_shadow_depl_i64[1] != 0LL) {
        return false;
    }
    for (uint32_t lv = 0U; lv < BOOK_MAX_LEVELS; ++lv) {
        if (book.bid_px_i64[lv] != 0LL || book.bid_qty_i64[lv] != 0LL ||
            book.ask_px_i64[lv] != 0LL || book.ask_qty_i64[lv] != 0LL) {
            return false;
        }
    }
    for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
        if (book.depl_key[s] != 0ULL || book.depl_qty_i64[s] != 0LL) {
            return false;
        }
    }
    return true;
}

// 2B-P0-4 + 4B-P1-1 + 5B-P1-1: Detect ANY future timestamp across header, active slots, or overflow.
inline bool book_has_future_timestamp(const V15FlatBookL2 &book, int64_t now_ts_ns) noexcept {
    if (!book_is_unset_ts(book) && book.last_ts_ns > now_ts_ns) {
        return true;
    }
    for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
        if ((book.depl_key[s] != 0ULL || book.depl_qty_i64[s] != 0LL) &&
            book.depl_ts_ns[s] > now_ts_ns) {
            return true;
        }
    }
    for (uint32_t sd = 0U; sd < 2U; ++sd) {
        if (book.overflow_shadow_depl_i64[sd] > 0LL && book.overflow_ts_ns[sd] > now_ts_ns) {
            return true;
        }
    }
    return false;
}

// 6B-P1-1: Detect negative depletion quantity on any slot or overflow bucket (fail-closed!).
inline bool book_has_negative_depletion(const V15FlatBookL2 &book) noexcept {
    for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
        if (book.depl_qty_i64[s] < 0LL) {
            return true;
        }
    }
    for (uint32_t sd = 0U; sd < 2U; ++sd) {
        if (book.overflow_shadow_depl_i64[sd] < 0LL) {
            return true;
        }
    }
    return false;
}

// 5B-P1-2 + 6B-P1-1: Purge overflow shadow bucket ONLY when observed market price strictly crosses
// extreme price (§17.5.2), rejecting negative depletion and backdated timestamps fail-closed!
inline V15SimStatus book_purge_crossed_overflow(V15FlatBookL2 &book, int64_t market_px_i64,
                                                int64_t now_ts_ns) noexcept {
    if (book.has_committed_ts > 1U || book_has_negative_depletion(book) ||
        book_has_future_timestamp(book, now_ts_ns)) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const bool was_unset = book_is_unset_ts(book);
    if (market_px_i64 > 0LL) {
        if (book.overflow_shadow_depl_i64[0] > 0LL && book.extreme_px_i64[0] > 0LL &&
            market_px_i64 < book.extreme_px_i64[0]) {
            book.overflow_shadow_depl_i64[0] = 0LL;
            book.extreme_px_i64[0] = 0LL;
            book.overflow_ts_ns[0] = now_ts_ns;
        }
        if (book.overflow_shadow_depl_i64[1] > 0LL && book.extreme_px_i64[1] > 0LL &&
            market_px_i64 > book.extreme_px_i64[1]) {
            book.overflow_shadow_depl_i64[1] = 0LL;
            book.extreme_px_i64[1] = 0LL;
            book.overflow_ts_ns[1] = now_ts_ns;
        }
    }
    if (was_unset || now_ts_ns > book.last_ts_ns) {
        book.last_ts_ns = now_ts_ns;
    }
    book.has_committed_ts = 1U;
    std::memset(book.reserved, 0, sizeof(book.reserved));
    return V15_SIM_OK;
}

// Non-mutating query of effective available volume at (side, price_tick_i64) for contra-depth checks.
// 6B-P1-1 + 8B: Returns literal -1LL on invalid book / negative depletion / future timestamp
// (NEVER returns V15_SIM_INVALID_ARGUMENT==+1 which aliases 1 unit of liquidity, NEVER clamps -1 -> 0!).
inline int64_t book_peek_effective_level(const V15FlatBookL2 &book, uint8_t side,
                                         int64_t price_tick_i64, int64_t v_tape_i64,
                                         int64_t now_ts_ns, uint64_t rho_refill_q32) noexcept {
    if (book.has_committed_ts > 1U || book_has_negative_depletion(book) ||
        book_has_future_timestamp(book, now_ts_ns)) {
        return -1LL;
    }
    if (side > 1U || price_tick_i64 <= 0LL || v_tape_i64 <= 0LL) {
        return 0LL;
    }
    const uint64_t key = make_depl_key(side, price_tick_i64);
    int64_t current_depl = 0LL;
    bool found = false;
    for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
        if (book.depl_key[s] == key) {
            const i128 dt = static_cast<i128>(now_ts_ns) - static_cast<i128>(book.depl_ts_ns[s]);
            const uint64_t x_q32 = decay_arg_q32(rho_refill_q32, dt);
            current_depl = decay_i64_with_exp_neg(book.depl_qty_i64[s], x_q32);
            found = true;
            break;
        }
    }
    if (!found) {
        int64_t ov = book.overflow_shadow_depl_i64[side];
        if (ov > 0LL) {
            const i128 dt_ov =
                static_cast<i128>(now_ts_ns) - static_cast<i128>(book.overflow_ts_ns[side]);
            const uint64_t x_ov = decay_arg_q32(rho_refill_q32, dt_ov);
            ov = decay_i64_with_exp_neg(ov, x_ov);
            current_depl = std::min(v_tape_i64, ov);
        }
    }
    return (v_tape_i64 > current_depl) ? (v_tape_i64 - current_depl) : 0LL;
}

// Query effective available volume at (side, price_tick_i64) and optionally record execution fill_qty.
// Fully transactional: stages ALL mutations on a local copy and commits ONLY on V15_SIM_OK
// (zero mutation on V15_SIM_DEPL_TABLE_OVERFLOW / V15_SIM_ARITH_OVERFLOW / V15_SIM_INVALID_ARGUMENT!).
// Implements exact §17.5.2 Level-33 overflow bucket conservative rule + extreme-price crossing reset.
inline V15SimStatus book_query_and_deplete_level(
    V15FlatBookL2 &book, uint8_t side, int64_t price_tick_i64, int64_t v_tape_i64,
    int64_t now_ts_ns, uint64_t rho_refill_q32, int64_t exec_fill_i64, bool strict_overflow,
    int64_t &v_eff_out, int64_t &deducted_from_overflow_out) noexcept {
    if (side > 1U || price_tick_i64 <= 0LL || v_tape_i64 < 0LL || exec_fill_i64 < 0LL ||
        book.has_committed_ts > 1U || book_has_negative_depletion(book) ||
        book_has_future_timestamp(book, now_ts_ns)) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    const bool was_unset = book_is_unset_ts(book);
    V15FlatBookL2 staged = book;
    int64_t deducted = 0LL;

    // Cross-side extreme-price purge: observing a bid > extreme_ask purges ask overflow [1];
    // observing an ask < extreme_bid purges bid overflow [0].
    if (side == 0U && staged.overflow_shadow_depl_i64[1] > 0LL && staged.extreme_px_i64[1] > 0LL &&
        price_tick_i64 > staged.extreme_px_i64[1]) {
        staged.overflow_shadow_depl_i64[1] = 0LL;
        staged.extreme_px_i64[1] = 0LL;
        staged.overflow_ts_ns[1] = now_ts_ns;
    } else if (side == 1U && staged.overflow_shadow_depl_i64[0] > 0LL &&
               staged.extreme_px_i64[0] > 0LL && price_tick_i64 < staged.extreme_px_i64[0]) {
        staged.overflow_shadow_depl_i64[0] = 0LL;
        staged.extreme_px_i64[0] = 0LL;
        staged.overflow_ts_ns[0] = now_ts_ns;
    }

    const uint64_t key = make_depl_key(side, price_tick_i64);

    // 1. Search existing 32-slot depletion table
    int found_slot = -1;
    int empty_slot = -1;
    for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
        if (staged.depl_key[s] == key) {
            found_slot = static_cast<int>(s);
            break;
        }
        if (empty_slot < 0 && (staged.depl_key[s] == 0ULL || staged.depl_qty_i64[s] == 0LL)) {
            empty_slot = static_cast<int>(s);
        }
    }

    int target_slot = found_slot;
    int64_t current_depl = 0LL;

    if (found_slot >= 0) {
        const auto s = static_cast<uint32_t>(found_slot);
        const i128 dt = static_cast<i128>(now_ts_ns) - static_cast<i128>(staged.depl_ts_ns[s]);
        const uint64_t x_q32 = decay_arg_q32(rho_refill_q32, dt);
        current_depl = decay_i64_with_exp_neg(staged.depl_qty_i64[s], x_q32);
        staged.depl_qty_i64[s] = current_depl;
        staged.depl_ts_ns[s] = now_ts_ns;
    } else {
        // Not resident in 32 slots -> check conservative Level-33 overflow shadow bucket for this side
        int64_t ov = staged.overflow_shadow_depl_i64[side];
        if (ov > 0LL) {
            const i128 dt_ov =
                static_cast<i128>(now_ts_ns) - static_cast<i128>(staged.overflow_ts_ns[side]);
            const uint64_t x_ov = decay_arg_q32(rho_refill_q32, dt_ov);
            ov = decay_i64_with_exp_neg(ov, x_ov);
            staged.overflow_ts_ns[side] = now_ts_ns;
            const int64_t deduct = std::min(v_tape_i64, ov);
            ov -= deduct;
            staged.overflow_shadow_depl_i64[side] = ov;
            if (ov == 0LL) {
                staged.extreme_px_i64[side] = 0LL;
            }
            current_depl = deduct;
            deducted = deduct;
        }
    }

    const int64_t v_eff = (v_tape_i64 > current_depl) ? (v_tape_i64 - current_depl) : 0LL;
    // 10B-P1-9: Direct callers may never deplete beyond available effective depth v_eff!
    if (exec_fill_i64 > v_eff) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    int64_t new_depl = 0LL;
    if (!checked_add_i64(current_depl, exec_fill_i64, new_depl)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    if (target_slot >= 0) {
        staged.depl_qty_i64[target_slot] = new_depl;
        staged.depl_ts_ns[target_slot] = now_ts_ns;
        if (new_depl == 0LL) {
            staged.depl_key[target_slot] = 0ULL;
        } else {
            if (side == 0U && (staged.extreme_px_i64[0] == 0LL || price_tick_i64 < staged.extreme_px_i64[0])) {
                staged.extreme_px_i64[0] = price_tick_i64;
            } else if (side == 1U && price_tick_i64 > staged.extreme_px_i64[1]) {
                staged.extreme_px_i64[1] = price_tick_i64;
            }
        }
        if (was_unset || now_ts_ns > staged.last_ts_ns) {
            staged.last_ts_ns = now_ts_ns;
        }
        staged.has_committed_ts = 1U;
        std::memset(staged.reserved, 0, sizeof(staged.reserved));
        book = staged;
        v_eff_out = v_eff;
        deducted_from_overflow_out = deducted;
        return V15_SIM_OK;
    }

    if (new_depl == 0LL) {
        if (was_unset || now_ts_ns > staged.last_ts_ns) {
            staged.last_ts_ns = now_ts_ns;
        }
        staged.has_committed_ts = 1U;
        std::memset(staged.reserved, 0, sizeof(staged.reserved));
        book = staged;
        v_eff_out = v_eff;
        deducted_from_overflow_out = deducted;
        return V15_SIM_OK;
    }

    // Need to insert (key, new_depl, now_ts_ns) into 32-slot table
    if (empty_slot >= 0) {
        target_slot = empty_slot;
    } else {
        if (strict_overflow) {
            return V15_SIM_DEPL_TABLE_OVERFLOW;
        }
        // Deterministic LRU eviction: oldest depl_ts_ns, tie-break smallest slot index
        uint32_t victim = 0U;
        for (uint32_t s = 1U; s < DEPL_TABLE_SLOTS; ++s) {
            if (staged.depl_ts_ns[s] < staged.depl_ts_ns[victim]) {
                victim = s;
            }
        }
        const uint8_t victim_side = depl_key_side(staged.depl_key[victim]);
        const int64_t victim_px = depl_key_price(staged.depl_key[victim]);
        const i128 dt_vic =
            static_cast<i128>(now_ts_ns) - static_cast<i128>(staged.depl_ts_ns[victim]);
        const uint64_t x_vic = decay_arg_q32(rho_refill_q32, dt_vic);
        const int64_t victim_rem = decay_i64_with_exp_neg(staged.depl_qty_i64[victim], x_vic);
        if (victim_rem > 0LL) {
            int64_t ov_v = staged.overflow_shadow_depl_i64[victim_side];
            if (ov_v > 0LL) {
                const i128 dt_ov_v = static_cast<i128>(now_ts_ns) -
                                     static_cast<i128>(staged.overflow_ts_ns[victim_side]);
                const uint64_t x_ov_v = decay_arg_q32(rho_refill_q32, dt_ov_v);
                ov_v = decay_i64_with_exp_neg(ov_v, x_ov_v);
            }
            int64_t merged_ov = 0LL;
            if (!checked_add_i64(ov_v, victim_rem, merged_ov)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            staged.overflow_shadow_depl_i64[victim_side] = merged_ov;
            staged.overflow_ts_ns[victim_side] = now_ts_ns;
            if (victim_side == 0U &&
                (staged.extreme_px_i64[0] == 0LL || victim_px < staged.extreme_px_i64[0])) {
                staged.extreme_px_i64[0] = victim_px;
            } else if (victim_side == 1U && victim_px > staged.extreme_px_i64[1]) {
                staged.extreme_px_i64[1] = victim_px;
            }
        }
        target_slot = static_cast<int>(victim);
    }

    staged.depl_key[target_slot] = key;
    staged.depl_qty_i64[target_slot] = new_depl;
    staged.depl_ts_ns[target_slot] = now_ts_ns;
    if (side == 0U &&
        (staged.extreme_px_i64[0] == 0LL || price_tick_i64 < staged.extreme_px_i64[0])) {
        staged.extreme_px_i64[0] = price_tick_i64;
    } else if (side == 1U && price_tick_i64 > staged.extreme_px_i64[1]) {
        staged.extreme_px_i64[1] = price_tick_i64;
    }

    if (was_unset || now_ts_ns > staged.last_ts_ns) {
        staged.last_ts_ns = now_ts_ns;
    }
    staged.has_committed_ts = 1U;
    std::memset(staged.reserved, 0, sizeof(staged.reserved));
    book = staged;
    v_eff_out = v_eff;
    deducted_from_overflow_out = deducted;
    return V15_SIM_OK;
}

// ---------------------------------------------------------------------------
// mt_simulation_step_v3 Canonical Structs (Natural alignof == 8, 0-Bit C++<->Python)
// ---------------------------------------------------------------------------
struct V15DividendReceivableSlot {
    uint64_t corp_event_id;      // 0 = empty slot; non-zero = frozen corporate action event ID
    int64_t ex_qty_micro;        // Frozen long quantity on ex-date (> 0)
    int64_t per_share_px_i64;    // Frozen cash dividend per share on ex-date (1e-9)
    V15I128Wire amount_femto;    // Frozen receivable entitlement (1e-15)
    uint32_t currency_id;        // Currency ID (0 = native asset currency)
    uint8_t settled;             // 0 = pending receivable, 1 = settled to cash
    uint8_t reserved[3];
};
static_assert(sizeof(V15DividendReceivableSlot) == 48);
static_assert(alignof(V15DividendReceivableSlot) == 8);
static_assert(std::is_standard_layout_v<V15DividendReceivableSlot>);
static_assert(std::is_trivially_copyable_v<V15DividendReceivableSlot>);

struct V15CorpEventRecord {
    uint64_t corp_event_id;      // 0 = unused; non-zero = unforgettable processed corporate event ID
    uint32_t currency_id;        // Currency ID (0 = native asset currency)
    uint8_t kind_flags;          // Bitmask: EX_LONG | EX_SHORT_PIL | PAY_SETTLED
    uint8_t reserved[3];
};
static_assert(sizeof(V15CorpEventRecord) == 16);
static_assert(alignof(V15CorpEventRecord) == 8);
static_assert(std::is_standard_layout_v<V15CorpEventRecord>);
static_assert(std::is_trivially_copyable_v<V15CorpEventRecord>);

inline uint64_t splitmix64_mix(uint64_t z) noexcept {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

// P0-4: Deterministic non-zero auto-ID for unkeyed ex-date (ex_corp_event_id == 0) derived purely
// from (utc_day, dividend_px_i64, currency_id) — NEVER step_idx!
inline uint64_t make_auto_corp_event_id(int64_t open_ts_ns, int64_t dividend_px_i64,
                                        uint32_t currency_id) noexcept {
    constexpr int64_t DAY_NS = 86'400'000'000'000LL;
    int64_t utc_day = open_ts_ns / DAY_NS;
    if ((open_ts_ns % DAY_NS) < 0LL) {
        utc_day -= 1LL;
    }
    uint64_t h = splitmix64_mix(static_cast<uint64_t>(utc_day) ^ 0x5631354558444956ULL);
    h = splitmix64_mix(h ^ static_cast<uint64_t>(dividend_px_i64));
    h = splitmix64_mix(h ^ static_cast<uint64_t>(currency_id));
    return (h == 0ULL) ? 1ULL : h;
}

struct V15AssetStateV3 {
    int64_t asset_uid;
    int64_t qty_micro;               // Signed total position (shares/contracts * 1e6)
    int64_t locked_buy_qty_micro;    // CN T+1 intraday bought qty not yet sellable
    int64_t sellable_start_micro;    // CN T+1 sellable settled qty = max(0, qty_total - locked_buy)
    int64_t ow_trans_q32;            // Signed Q32.32 Obizhaeva-Wang transient state
    int64_t ow_perm_q32;             // Signed Q32.32 permanent impact state
    int64_t lot_size_micro;          // e.g., 100*1e6 CN Main/ChiNext, 1*1e6 US/STAR/Crypto
    int64_t min_order_micro;         // e.g., 200*1e6 CN STAR, 0 otherwise
    int64_t last_valid_mark_px_i64;         // Last valid positive close/exec mark price (2B-P0-5)
    uint64_t listing_epoch_id;              // Monotonic listing epoch (increments on explicit relist)
    uint64_t settled_range_lo;              // 3B-P1-2: Closed contiguous settled ID range low (0=empty)
    uint64_t settled_range_hi;              // 3B-P1-2: Closed contiguous settled ID range high (0=empty)
    V15DividendReceivableSlot div_receivables[DIV_RECEIVABLE_SLOTS];  // Pending long receivables
    V15CorpEventRecord corp_event_history[CORP_EVENT_HISTORY_SLOTS];  // Unforgettable recent event ledger
    uint32_t corp_event_history_count;                                // Active history entries <= 64
    uint32_t settled_range_ccy;             // 3B-P1-2: Currency ID for contiguous settled range [lo, hi]
    uint16_t tradability_bits;              // Unified §12.2 uint16 mask (bits 12..15 strictly 0)
    uint8_t market_id;                      // V15MarketId (1=US, 2=CN, 3=CRYPTO)
    uint8_t board_type;                     // V15CnBoardType
    uint8_t odd_lot_exit;                   // 1 = CN odd-lot full exit allowed
    uint8_t ssr_countdown;                  // US Rule 201 remaining sessions
    uint8_t delisted_permanently;           // 1 = permanently delisted until explicit allow_relist
    uint8_t mark_is_stale;                  // 1 = latest step carried forward last_valid_mark_px_i64
};
static_assert(sizeof(V15AssetStateV3) == 1520);
static_assert(alignof(V15AssetStateV3) == 8);
static_assert(offsetof(V15AssetStateV3, last_valid_mark_px_i64) == 64);
static_assert(offsetof(V15AssetStateV3, settled_range_lo) == 80);
static_assert(offsetof(V15AssetStateV3, settled_range_hi) == 88);
static_assert(offsetof(V15AssetStateV3, div_receivables) == 96);
static_assert(offsetof(V15AssetStateV3, corp_event_history) == 480);
static_assert(offsetof(V15AssetStateV3, corp_event_history_count) == 1504);
static_assert(offsetof(V15AssetStateV3, settled_range_ccy) == 1508);
static_assert(offsetof(V15AssetStateV3, tradability_bits) == 1512);
static_assert(offsetof(V15AssetStateV3, delisted_permanently) == 1518);
static_assert(offsetof(V15AssetStateV3, mark_is_stale) == 1519);
static_assert(std::is_standard_layout_v<V15AssetStateV3>);
static_assert(std::is_trivially_copyable_v<V15AssetStateV3>);

struct V15BarInputV3 {
    int64_t prev_close_px_i64;       // Prior close price (1e-9); used for causal open limit check
    int64_t open_px_i64;             // Causal execution open price (1e-9); <=0 => missing open
    int64_t close_px_i64;            // Session close price for MTM (1e-9); <=0 => unvalued
    int64_t adv_micro;               // Physical ADV in micro-shares (>=0)
    int64_t sigma_q32;               // Physical daily volatility in Q32.32 (>=0)
    int64_t dividend_px_i64;         // Ex-date cash dividend per share (1e-9), 0 if none
    int64_t pay_dividend_px_i64;     // Pay-date cash dividend settlement per share (1e-9), 0 if none
    int64_t delist_recovery_px_i64;  // Terminal recovery price if TRAD_BIT_DELIST_TERMINAL
    int64_t borrow_rate_ppb;         // Daily short borrow fee rate (1e-9, >=0)
    int64_t funding_rate_ppb;        // Signed perpetual funding rate (1e-9; >0 longs pay shorts)
    int64_t buy_tax_ppb;             // Stamp duty / buy tax (1e-9, >=0)
    int64_t sell_tax_ppb;            // Stamp duty / sell tax (1e-9, >=0)
    int64_t commission_ppb;          // Commission + transfer fee rate (1e-9, >=0)
    int64_t target_delta_qty_micro;  // Signed desired trade quantity (micro-shares)
    int64_t max_part_qty_micro;      // ADV participation cap in micro-shares (<=0 => unlimited)
    uint64_t ex_corp_event_id;       // Explicit ex-date ID (0 => deterministic auto-ID from utc_day+div+ccy; fail-closed on non-empty ledger unless exact replay)
    uint64_t pay_corp_event_id;      // Explicit pay-date ID (0 => rejected fail-closed if any pending slot exists)
    uint32_t currency_id;            // Corporate-action currency tag (0 => asset native)
    uint16_t bar_tradability_bits;   // Session causal tradability bits (bits 12..15 strictly 0)
    uint8_t uptick_flag;             // 1 = NBBO uptick (US SSR allows short)
    uint8_t new_session_day;         // 1 = new T+1 settlement day (unlocks locked_buy_qty_micro)
    uint8_t has_book_l2;             // 1 = walk corresponding V15FlatBookL2
    uint8_t has_contra_depth_at_limit; // 1 = price touches band with executable contra-side depth
    uint8_t allow_relist;            // 1 = explicit new listing epoch transition
    uint8_t ssr_low_flags;           // 0=unset, 1=intraday low <= 0.9*prev_close, 2=intraday low > 0.9*prev_close
    uint8_t reserved[4];
};
static_assert(sizeof(V15BarInputV3) == 152);
static_assert(alignof(V15BarInputV3) == 8);
static_assert(offsetof(V15BarInputV3, ex_corp_event_id) == 120);
static_assert(offsetof(V15BarInputV3, currency_id) == 136);
static_assert(offsetof(V15BarInputV3, bar_tradability_bits) == 140);
static_assert(offsetof(V15BarInputV3, allow_relist) == 146);
static_assert(std::is_standard_layout_v<V15BarInputV3>);
static_assert(std::is_trivially_copyable_v<V15BarInputV3>);

struct V15AccountStateV3 {
    V15I128Wire cash_femto;             // Authoritative cash ledger (1e-15)
    V15I128Wire receivable_femto;       // Sum of unsettled ex-date dividend receivables (1e-15)
    V15I128Wire fees_femto;             // Cumulative fees/taxes/borrow/funding paid (1e-15)
    V15I128Wire turnover_femto;         // Cumulative gross notional traded (1e-15)
    V15I128Wire nav_femto;              // Mark-to-market NAV = cash + receivable + sum(qty*mark)
    V15I128Wire realized_impact_femto;  // Cumulative impact cost in femto-currency
    int64_t last_committed_avail_ts_ns; // Availability timestamp of committed close state
    uint64_t next_philox_step_idx;      // Next Philox step_idx = cfg->step_idx + 1 (P1-1)
    uint64_t cfg_rho_ow_step_q32;       // Committed V15WorldConfig OW decay exponent (P1-1)
    uint64_t cfg_rho_refill_q32;        // Committed V15WorldConfig LOB refill rate (P1-1)
    uint64_t cfg_ow_lambda_trans_q32;   // Committed V15WorldConfig OW transient coeff (P1-1)
    uint64_t cfg_ow_lambda_perm_q32;    // Committed V15WorldConfig OW permanent coeff (P1-1)
    uint32_t cfg_world_seed;            // Committed V15WorldConfig world seed (P1-1)
    uint32_t cfg_env_id;                // Committed V15WorldConfig env_id (P1-1)
    uint8_t cfg_strict_depl_overflow;          // Committed V15WorldConfig strict_depl_overflow (P1-1)
    uint8_t has_committed_avail_ts;            // 1 = reject next step with decision_ts_ns < last_committed_avail_ts_ns
    uint8_t cfg_enforce_margin_and_bankruptcy; // 0=legacy golden ABI, 1=strict Phase 1 margin/bankruptcy/SSR/funding
    uint8_t margin_mode;                       // Committed V15MarginMode (0..4)
    uint8_t max_leverage_x;                    // Committed max leverage override (0=mode default, 1..125)
    uint8_t is_bankrupt;                       // 1 = absorbing ruin state (nav=0 forever, orders halted)
    uint8_t margin_call_active;                // 1 = maintenance margin breach / forced liquidation triggered
    uint8_t cfg_ow_impact_mode;                // Committed V15OwImpactMode (0=legacy sqrt, 1=linear Gatheral)
};
static_assert(sizeof(V15AccountStateV3) == 160);
static_assert(offsetof(V15AccountStateV3, cfg_enforce_margin_and_bankruptcy) == 154);
static_assert(offsetof(V15AccountStateV3, is_bankrupt) == 157);
static_assert(offsetof(V15AccountStateV3, margin_call_active) == 158);
static_assert(offsetof(V15AccountStateV3, cfg_ow_impact_mode) == 159);

// Companion 128-bit accounting breakdown wire struct (naturally 8-byte aligned, preserves 160B V15AccountStateV3)
struct V15AccountExtV3 {
    V15I128Wire funding_pnl_femto;             // Signed cumulative perp funding (+paid / -received)
    V15I128Wire borrow_fees_femto;             // Cumulative short borrow fees (>=0)
    V15I128Wire margin_interest_femto;         // Cumulative margin debit interest (>=0)
    V15I128Wire div_cash_femto;                // Cumulative net dividend accrual (long ex-div - short PIL)
    V15I128Wire realized_ruin_writeoff_femto;  // Cumulative absorbing bankruptcy deficit write-off (>=0)
};
static_assert(sizeof(V15AccountExtV3) == 80);
static_assert(alignof(V15AccountExtV3) == 8);
static_assert(std::is_standard_layout_v<V15AccountExtV3>);
static_assert(std::is_trivially_copyable_v<V15AccountExtV3>);
static_assert(alignof(V15AccountStateV3) == 8);
static_assert(offsetof(V15AccountStateV3, last_committed_avail_ts_ns) == 96);
static_assert(offsetof(V15AccountStateV3, next_philox_step_idx) == 104);
static_assert(offsetof(V15AccountStateV3, cfg_world_seed) == 144);
static_assert(offsetof(V15AccountStateV3, has_committed_avail_ts) == 153);
static_assert(std::is_standard_layout_v<V15AccountStateV3>);
static_assert(std::is_trivially_copyable_v<V15AccountStateV3>);

struct V15TradeOutputV3 {
    int64_t exec_qty_micro;
    int64_t exec_px_i64;
    V15I128Wire fee_femto;
    V15I128Wire notional_femto;
    uint32_t reason;
    uint32_t philox_w0;
};
static_assert(sizeof(V15TradeOutputV3) == 56);
static_assert(alignof(V15TradeOutputV3) == 8);
static_assert(offsetof(V15TradeOutputV3, reason) == 48);
static_assert(std::is_standard_layout_v<V15TradeOutputV3>);
static_assert(std::is_trivially_copyable_v<V15TradeOutputV3>);

struct V15StepConfigV3 {
    int64_t decision_ts_ns;          // Signed UTC ns (negative valid for 1926..1969!)
    int64_t open_ts_ns;
    int64_t close_ts_ns;
    uint32_t world_seed;
    uint32_t env_id;
    uint32_t step_idx;
    uint32_t n_assets;               // UNBOUNDED dynamic asset count (tested >= 10,370)
    uint64_t rho_ow_step_q32;        // OW decay exponent per step (Q32.32)
    uint64_t rho_refill_q32;         // LOB depletion refill rate per sec (Q32.32)
    uint64_t ow_lambda_trans_q32;    // OW transient impact coefficient (Q32.32)
    uint64_t ow_lambda_perm_q32;     // OW permanent impact coefficient (Q32.32)
    uint8_t strict_depl_overflow;          // 1 = fail-closed on level-33 overflow; 0 = overflow bucket
    uint8_t enforce_margin_and_bankruptcy; // 0 = legacy ABI, 1 = strict margin/bankruptcy/SSR/funding
    uint8_t margin_mode;                   // V15MarginMode (0..4)
    uint8_t max_leverage_x;                // 0 = mode default, else 1..125
    uint8_t ow_impact_mode;                // V15OwImpactMode (0=legacy sqrt, 1=linear Gatheral)
    uint8_t reserved[3];
};
using V15WorldConfig = V15StepConfigV3;
static_assert(sizeof(V15StepConfigV3) == 80);
static_assert(alignof(V15StepConfigV3) == 8);
static_assert(offsetof(V15StepConfigV3, strict_depl_overflow) == 72);
static_assert(offsetof(V15StepConfigV3, ow_impact_mode) == 76);
static_assert(std::is_standard_layout_v<V15StepConfigV3>);
static_assert(std::is_trivially_copyable_v<V15StepConfigV3>);

// Runtime ABI layout descriptor exported to Python ctypes for sizeof/alignof/offsetof verification.
struct V15AbiLayout {
    uint32_t sizeof_i128_wire;
    uint32_t alignof_i128_wire;
    uint32_t sizeof_div_slot;
    uint32_t alignof_div_slot;
    uint32_t sizeof_corp_event_rec;
    uint32_t alignof_corp_event_rec;
    uint32_t sizeof_flat_book;
    uint32_t alignof_flat_book;
    uint32_t sizeof_asset_state;
    uint32_t alignof_asset_state;
    uint32_t sizeof_bar_input;
    uint32_t alignof_bar_input;
    uint32_t sizeof_account_state;
    uint32_t alignof_account_state;
    uint32_t sizeof_trade_output;
    uint32_t alignof_trade_output;
    uint32_t sizeof_step_config;
    uint32_t alignof_step_config;
    uint32_t offsetof_book_extreme_px;
    uint32_t offsetof_asset_div_receivables;
    uint32_t offsetof_asset_corp_history;
    uint32_t offsetof_asset_delisted_perm;
    uint32_t offsetof_bar_tradability_bits;
    uint32_t offsetof_account_last_avail_ts;
    uint32_t offsetof_account_next_step_idx;
    uint32_t offsetof_trade_reason;
    uint32_t offsetof_cfg_strict_overflow;
    uint32_t reserved;
};
static_assert(sizeof(V15AbiLayout) == 112);
static_assert(alignof(V15AbiLayout) == 4);
static_assert(std::is_standard_layout_v<V15AbiLayout>);
static_assert(std::is_trivially_copyable_v<V15AbiLayout>);

// ---------------------------------------------------------------------------
// Clean-Room SHA-256 (FIPS 180-4) for Self-Contained 0-Bit Parity Digests
// ---------------------------------------------------------------------------
class Sha256 {
  public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        h_ = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
              0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const void *data, std::size_t len) noexcept {
        if (len == 0U || data == nullptr) {
            return;
        }
        const auto *bytes = static_cast<const uint8_t *>(data);
        total_bytes_ += static_cast<uint64_t>(len);
        std::size_t offset = 0;
        if (buf_len_ > 0) {
            const std::size_t take = std::min(len, 64U - buf_len_);
            std::memcpy(buf_.data() + buf_len_, bytes, take);
            buf_len_ += take;
            offset += take;
            if (buf_len_ == 64U) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
        while (offset + 64U <= len) {
            compress(bytes + offset);
            offset += 64U;
        }
        if (offset < len) {
            buf_len_ = len - offset;
            std::memcpy(buf_.data(), bytes + offset, buf_len_);
        }
    }

    std::array<uint8_t, 32> finalize() noexcept {
        const uint64_t total_bits = total_bytes_ * 8ULL;
        const uint8_t pad_one = 0x80U;
        update(&pad_one, 1U);
        const uint8_t zero = 0x00U;
        while (buf_len_ != 56U) {
            update(&zero, 1U);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>(total_bits >> static_cast<unsigned>((7 - i) * 8));
        }
        update(len_be, 8U);
        std::array<uint8_t, 32> out{};
        for (std::size_t i = 0; i < 8; ++i) {
            out[4 * i + 0] = static_cast<uint8_t>(h_[i] >> 24U);
            out[4 * i + 1] = static_cast<uint8_t>(h_[i] >> 16U);
            out[4 * i + 2] = static_cast<uint8_t>(h_[i] >> 8U);
            out[4 * i + 3] = static_cast<uint8_t>(h_[i]);
        }
        return out;
    }

  private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32U - n));
    }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> K = {
            0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U,
            0x923f82a4U, 0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U,
            0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U,
            0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
            0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U,
            0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U,
            0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
            0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
            0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU,
            0x5b9cca4fU, 0x682e6ff3U, 0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U,
            0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};
        uint32_t w[64];
        for (std::size_t i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[4 * i + 0]) << 24U) |
                   (static_cast<uint32_t>(block[4 * i + 1]) << 16U) |
                   (static_cast<uint32_t>(block[4 * i + 2]) << 8U) |
                   static_cast<uint32_t>(block[4 * i + 3]);
        }
        for (std::size_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7U) ^ rotr(w[i - 15], 18U) ^ (w[i - 15] >> 3U);
            const uint32_t s1 = rotr(w[i - 2], 17U) ^ rotr(w[i - 2], 19U) ^ (w[i - 2] >> 10U);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (std::size_t i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6U) ^ rotr(e, 11U) ^ rotr(e, 25U);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2U) ^ rotr(a, 13U) ^ rotr(a, 22U);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h_[0] += a;
        h_[1] += b;
        h_[2] += c;
        h_[3] += d;
        h_[4] += e;
        h_[5] += f;
        h_[6] += g;
        h_[7] += hh;
    }

    std::array<uint32_t, 8> h_{};
    uint64_t total_bytes_ = 0;
    std::array<uint8_t, 64> buf_{};
    std::size_t buf_len_ = 0;
};

} // namespace mars_titan::v15

// ---------------------------------------------------------------------------
// Extern "C" ABI Exports for Zero-Copy ctypes Bridge
// ---------------------------------------------------------------------------
extern "C" {

int32_t v15_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0,
                          uint32_t k1, uint32_t out[4]);

int32_t v15_philox4x32_10_world(uint32_t world_seed, uint32_t env_id, uint32_t step_idx,
                                int64_t asset_uid, uint8_t event_kind, uint32_t event_ordinal,
                                uint32_t out[4]);

int32_t v15_isqrt_muldiv_u256(uint64_t num_lo, uint64_t num_hi, uint32_t shift, uint64_t den_lo,
                              uint64_t den_hi, uint8_t round_nearest, uint64_t *out_lo,
                              uint64_t *out_hi);

uint64_t v15_exp_neg_q32(uint64_t x_q32);

void v15_get_abi_layout(mars_titan::v15::V15AbiLayout *out_layout);

void v15_dd64_sum(const double *values, size_t count, double *out_hi, double *out_lo);

void v15_dd64_two_prod(double a, double b, double *out_hi, double *out_lo);

void v15_dd64_mul(double a_hi, double a_lo, double b_hi, double b_lo, double *out_hi,
                  double *out_lo);

int32_t v15_book_purge_crossed_overflow(mars_titan::v15::V15FlatBookL2 *book, int64_t market_px_i64,
                                        int64_t now_ts_ns);

int32_t v15_book_query_and_deplete(mars_titan::v15::V15FlatBookL2 *book, uint8_t side,
                                   int64_t price_tick_i64, int64_t v_tape_i64, int64_t now_ts_ns,
                                   uint64_t rho_refill_q32, int64_t exec_fill_i64,
                                   uint8_t strict_overflow, int64_t *v_eff_out,
                                   int64_t *deducted_out);

int32_t v15_step_world_v3(const mars_titan::v15::V15StepConfigV3 *cfg,
                          const mars_titan::v15::V15AssetStateV3 *prev_assets,
                          const mars_titan::v15::V15BarInputV3 *bars,
                          const mars_titan::v15::V15AccountStateV3 *prev_account,
                          mars_titan::v15::V15FlatBookL2 *books,
                          mars_titan::v15::V15AssetStateV3 *next_assets,
                          mars_titan::v15::V15AccountStateV3 *next_account,
                          mars_titan::v15::V15TradeOutputV3 *trades);

int32_t v15_step_world_v3_ex(const mars_titan::v15::V15StepConfigV3 *cfg,
                             const mars_titan::v15::V15AssetStateV3 *prev_assets,
                             const mars_titan::v15::V15BarInputV3 *bars,
                             const int64_t *bar_low_px_i64,
                             const mars_titan::v15::V15AccountStateV3 *prev_account,
                             const mars_titan::v15::V15AccountExtV3 *prev_ext,
                             mars_titan::v15::V15FlatBookL2 *books,
                             mars_titan::v15::V15AssetStateV3 *next_assets,
                             mars_titan::v15::V15AccountStateV3 *next_account,
                             mars_titan::v15::V15AccountExtV3 *next_ext,
                             mars_titan::v15::V15TradeOutputV3 *trades);

int32_t mt_simulation_step_v3(const mars_titan::v15::V15StepConfigV3 *cfg,
                              const mars_titan::v15::V15AssetStateV3 *prev_assets,
                              const mars_titan::v15::V15BarInputV3 *bars,
                              const mars_titan::v15::V15AccountStateV3 *prev_account,
                              mars_titan::v15::V15FlatBookL2 *books,
                              mars_titan::v15::V15AssetStateV3 *next_assets,
                              mars_titan::v15::V15AccountStateV3 *next_account,
                              mars_titan::v15::V15TradeOutputV3 *trades);

void v15_sha256_state_digest(uint32_t n_assets, const mars_titan::v15::V15AssetStateV3 *assets,
                             const mars_titan::v15::V15AccountStateV3 *account,
                             const mars_titan::v15::V15TradeOutputV3 *trades,
                             uint8_t out_digest[32]);

void v15_sha256_full_state_digest(uint32_t n_assets, const mars_titan::v15::V15AssetStateV3 *assets,
                                  const mars_titan::v15::V15AccountStateV3 *account,
                                  const mars_titan::v15::V15TradeOutputV3 *trades,
                                  const mars_titan::v15::V15FlatBookL2 *books,
                                  uint8_t out_digest[32]);

} // extern "C"

#endif // MARS_TITAN_V15_EXACT_MATH_HPP
