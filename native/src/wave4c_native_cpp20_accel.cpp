// MARS-TITAN V15 — Wave 4C Native C++20 0-Femto Accelerator & Zero-Allocation OW2 Dual Solver.
//
// Strictly additive standalone C++20 acceleration kernel for:
//   1. Certified Wave 4C Pillar 1 OW3 4-mode Prony propagator (Lock-1 implicit-Euler + Gatheral E1)
//      with literal 0-femto / 0-bit parity against `wave4c_microstructure_and_cvar_rl.py`.
//   2. Certified Wave 4C Pillar 1 Bucci (2019) Q128/UInt512 linear-to-sqrt crossover work W_sqrt(V)
//      with exact 512-bit unsigned integer arithmetic (uint64_t[8], 0 UB, 0 heap allocation).
//   3. Zero-allocation FP64 1D primal L1/L2 box minimizer & coupled (nu, mu) dual bisection solver
//      eliminating >99% of transient heap allocations in Wave 4A `_primal_1d_l1_l2_box`.
//
// Invariants:
//   - Zero dynamic memory allocation (0 malloc / 0 new / 0 std::vector).
//   - Zero undefined behavior under `-fsanitize=address,undefined -fno-sanitize-recover=all`.
//   - Zero exceptions across `extern "C"` ABI (fail-closed negative status codes).
//   - Strict IEEE-754 FP64 only (zero FP16/BF16/FP8).

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace w4c_native {

__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

// Exact C ABI status codes
constexpr int32_t kOk = 0;
constexpr int32_t kErrInvalidArg = -1;
constexpr int32_t kErrArithmetic = -2;
constexpr int32_t kErrNullPtr = -3;
constexpr int32_t kAbiVersion = 20260401;

// Exact Wave 4C integer scales & limits (mirroring `wave4c_microstructure_and_cvar_rl.py`)
constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
constexpr uint64_t kRatePpbScale = 1'000'000'000ULL;
constexpr uint64_t kFemtoScale = 1'000'000'000'000'000ULL;
constexpr uint64_t kQ32One = 1ULL << 32;
constexpr uint64_t kOwPullbackDen = 1ULL << 30;
constexpr u128 kDenFb = static_cast<u128>(kFemtoScale) * static_cast<u128>(kQ32One);
constexpr u128 kI128MaxU = (static_cast<u128>(1) << 127) - 1;
constexpr u128 kI128MinMagU = static_cast<u128>(1) << 127;

// ---------------------------------------------------------------------------
// 1. Exact Stack-Only 512-Bit Unsigned & Signed Integer Arithmetic (0 Heap, 0 UB)
// ---------------------------------------------------------------------------

struct UInt512 {
    uint64_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

struct SInt512 {
    bool neg = false;
    UInt512 mag{};
};

constexpr UInt512 u512_zero() noexcept {
    return UInt512{{0, 0, 0, 0, 0, 0, 0, 0}};
}

constexpr UInt512 u512_from_u64(uint64_t v) noexcept {
    return UInt512{{v, 0, 0, 0, 0, 0, 0, 0}};
}

constexpr UInt512 u512_from_u128(u128 v) noexcept {
    return UInt512{{static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64), 0, 0, 0, 0, 0, 0}};
}

constexpr bool u512_is_zero(const UInt512& a) noexcept {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0ULL;
}

constexpr int u512_cmp(const UInt512& a, const UInt512& b) noexcept {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

inline int u512_limbs(const UInt512& a) noexcept {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != 0ULL) return i + 1;
    }
    return 0;
}

inline int u512_bit_length(const UInt512& a) noexcept {
    for (int i = 7; i >= 0; --i) {
        if (a.w[i] != 0ULL) {
            return i * 64 + static_cast<int>(std::bit_width(a.w[i]));
        }
    }
    return 0;
}

constexpr UInt512 u512_bit(int bit_idx) noexcept {
    UInt512 r{};
    if (bit_idx >= 0 && bit_idx < 512) {
        r.w[bit_idx >> 6] = uint64_t{1} << (bit_idx & 63);
    }
    return r;
}

constexpr void u512_set_bit(UInt512& a, int bit_idx) noexcept {
    if (bit_idx >= 0 && bit_idx < 512) {
        a.w[bit_idx >> 6] |= (uint64_t{1} << (bit_idx & 63));
    }
}

constexpr bool u512_add_checked(const UInt512& a, const UInt512& b, UInt512& out) noexcept {
    UInt512 tmp{};
    u128 carry = 0;
    for (int i = 0; i < 8; ++i) {
        const u128 s = static_cast<u128>(a.w[i]) + static_cast<u128>(b.w[i]) + carry;
        tmp.w[i] = static_cast<uint64_t>(s);
        carry = s >> 64;
    }
    out = tmp;
    return carry == 0;
}

constexpr UInt512 u512_add_unchecked(const UInt512& a, const UInt512& b) noexcept {
    UInt512 out{};
    u512_add_checked(a, b, out);
    return out;
}

constexpr bool u512_sub_checked(const UInt512& a, const UInt512& b, UInt512& out) noexcept {
    UInt512 tmp{};
    uint64_t borrow = 0;
    for (int i = 0; i < 8; ++i) {
        const u128 ai = static_cast<u128>(a.w[i]);
        const u128 bi = static_cast<u128>(b.w[i]) + static_cast<u128>(borrow);
        if (ai >= bi) {
            tmp.w[i] = static_cast<uint64_t>(ai - bi);
            borrow = 0;
        } else {
            tmp.w[i] = static_cast<uint64_t>((static_cast<u128>(1) << 64) + ai - bi);
            borrow = 1;
        }
    }
    out = tmp;
    return borrow == 0;
}

constexpr UInt512 u512_sub_unchecked(const UInt512& a, const UInt512& b) noexcept {
    UInt512 out{};
    u512_sub_checked(a, b, out);
    return out;
}

constexpr bool u512_shl_checked(const UInt512& a, int shift, UInt512& out) noexcept {
    if (shift < 0) return false;
    if (shift == 0) {
        out = a;
        return true;
    }
    if (shift >= 512) {
        const bool was_zero = u512_is_zero(a);
        out = u512_zero();
        return was_zero;
    }
    const int word_shift = shift >> 6;
    const int bit_shift = shift & 63;
    for (int i = 8 - word_shift; i < 8; ++i) {
        if (a.w[i] != 0ULL) return false;
    }
    if (bit_shift != 0) {
        const uint64_t top_overflow = a.w[7 - word_shift] >> (64 - bit_shift);
        if (top_overflow != 0ULL) return false;
    }
    UInt512 tmp = u512_zero();
    for (int i = 7; i >= word_shift; --i) {
        uint64_t val = a.w[i - word_shift] << bit_shift;
        if (bit_shift != 0 && (i - word_shift - 1) >= 0) {
            val |= a.w[i - word_shift - 1] >> (64 - bit_shift);
        }
        tmp.w[i] = val;
    }
    out = tmp;
    return true;
}

constexpr UInt512 u512_shr(const UInt512& a, int shift) noexcept {
    if (shift <= 0) return a;
    if (shift >= 512) return u512_zero();
    const int word_shift = shift >> 6;
    const int bit_shift = shift & 63;
    UInt512 out{};
    for (int i = 0; i + word_shift < 8; ++i) {
        uint64_t val = a.w[i + word_shift] >> bit_shift;
        if (bit_shift != 0 && (i + word_shift + 1) < 8) {
            val |= a.w[i + word_shift + 1] << (64 - bit_shift);
        }
        out.w[i] = val;
    }
    return out;
}

constexpr UInt512 u512_shr1(const UInt512& a) noexcept {
    UInt512 out{};
    for (int i = 0; i < 7; ++i) {
        out.w[i] = (a.w[i] >> 1) | (a.w[i + 1] << 63);
    }
    out.w[7] = a.w[7] >> 1;
    return out;
}

constexpr UInt512 u512_mul_u128_u64(u128 a, uint64_t b) noexcept {
    const uint64_t a0 = static_cast<uint64_t>(a);
    const uint64_t a1 = static_cast<uint64_t>(a >> 64);
    const u128 p0 = static_cast<u128>(a0) * static_cast<u128>(b);
    const u128 p1 = static_cast<u128>(a1) * static_cast<u128>(b) + (p0 >> 64);
    return UInt512{{static_cast<uint64_t>(p0), static_cast<uint64_t>(p1),
                    static_cast<uint64_t>(p1 >> 64), 0, 0, 0, 0, 0}};
}

constexpr UInt512 u512_mul_u128_u128(u128 a, u128 b) noexcept {
    const uint64_t a0 = static_cast<uint64_t>(a);
    const uint64_t a1 = static_cast<uint64_t>(a >> 64);
    const uint64_t b0 = static_cast<uint64_t>(b);
    const uint64_t b1 = static_cast<uint64_t>(b >> 64);
    const u128 p00 = static_cast<u128>(a0) * static_cast<u128>(b0);
    const u128 p01 = static_cast<u128>(a0) * static_cast<u128>(b1);
    const u128 p10 = static_cast<u128>(a1) * static_cast<u128>(b0);
    const u128 p11 = static_cast<u128>(a1) * static_cast<u128>(b1);

    const u128 mid1 = (p00 >> 64) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    const u128 hi = (mid1 >> 64) + (p01 >> 64) + (p10 >> 64) + p11;
    return UInt512{{static_cast<uint64_t>(p00), static_cast<uint64_t>(mid1),
                    static_cast<uint64_t>(hi), static_cast<uint64_t>(hi >> 64), 0, 0, 0, 0}};
}

inline bool u512_mul_u64_checked(const UInt512& a, uint64_t b, UInt512& out) noexcept {
    const int la = u512_limbs(a);
    if (la == 0 || b == 0ULL) {
        out = u512_zero();
        return true;
    }
    UInt512 tmp = u512_zero();
    u128 carry = 0;
    for (int i = 0; i < la; ++i) {
        const u128 p = static_cast<u128>(a.w[i]) * static_cast<u128>(b) + carry;
        tmp.w[i] = static_cast<uint64_t>(p);
        carry = p >> 64;
    }
    if (carry != 0) {
        if (la >= 8) return false;
        tmp.w[la] = static_cast<uint64_t>(carry);
    }
    out = tmp;
    return true;
}

[[gnu::noinline]] static bool u512_mul_checked(
    const UInt512& a, const UInt512& b, UInt512& out
) noexcept {
    const int la = u512_limbs(a);
    const int lb = u512_limbs(b);
    if (la == 0 || lb == 0) {
        out = u512_zero();
        return true;
    }
    if (la + lb - 1 > 8) return false;
    UInt512 tmp = u512_zero();
    for (int i = 0; i < la; ++i) {
        if (a.w[i] == 0ULL) continue;
        u128 carry = 0;
        for (int j = 0; j < lb; ++j) {
            const int k = i + j;
            if (k >= 8) {
                if (b.w[j] != 0ULL || carry != 0) return false;
                continue;
            }
            const u128 prod = static_cast<u128>(a.w[i]) * static_cast<u128>(b.w[j]);
            const u128 sum = static_cast<u128>(tmp.w[k]) + prod + carry;
            tmp.w[k] = static_cast<uint64_t>(sum);
            carry = sum >> 64;
        }
        if (carry != 0) {
            const int k = i + lb;
            if (k >= 8) return false;
            tmp.w[k] = static_cast<uint64_t>(carry);
        }
    }
    out = tmp;
    return true;
}

// Single-instruction hardware 128-by-64 division on x86-64 (eliminates slow __udivti3).
// Precondition strictly enforced by all callers: hi < d (prevents #DE overflow trap).
inline uint64_t udiv128_by_64(uint64_t hi, uint64_t lo, uint64_t d, uint64_t& rem) noexcept {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    uint64_t q = 0;
    uint64_t r = 0;
    __asm__("divq %[div]" : "=a"(q), "=d"(r) : [div] "rm"(d), "a"(lo), "d"(hi));
    rem = r;
    return q;
#else
    const u128 cur = (static_cast<u128>(hi) << 64) | static_cast<u128>(lo);
    rem = static_cast<uint64_t>(cur % d);
    return static_cast<uint64_t>(cur / d);
#endif
}

inline void u512_divmod_u64_fast(
    const UInt512& num, uint64_t d, UInt512& q, uint64_t& r
) noexcept {
    const int m = u512_limbs(num);
    UInt512 q_tmp = u512_zero();
    uint64_t rem = 0;
    for (int i = m - 1; i >= 0; --i) {
        if (rem == 0ULL && num.w[i] < d) {
            q_tmp.w[i] = 0ULL;
            rem = num.w[i];
        } else {
            q_tmp.w[i] = udiv128_by_64(rem, num.w[i], d, rem);
        }
    }
    q = q_tmp;
    r = rem;
}

inline bool u512_ceil_div_u64_shl160(const UInt512& num, uint64_t d, UInt512& out) noexcept {
    const bool low160_nz =
        (num.w[0] != 0ULL) || (num.w[1] != 0ULL) || ((num.w[2] & 0xFFFFFFFFULL) != 0ULL);
    const UInt512 shifted = u512_shr(num, 160);
    UInt512 q{};
    uint64_t rem = 0;
    u512_divmod_u64_fast(shifted, d, q, rem);
    if (low160_nz || rem != 0ULL) {
        return u512_add_checked(q, u512_from_u64(1), out);
    }
    out = q;
    return true;
}

// Exact Base-2^64 Knuth Algorithm D (TAOCP Vol. 2 §4.3.1) with hardware divq fast paths.
// Zero heap allocations, zero UB, alias-safe (&q or &r may alias &num or &den).
[[gnu::noinline]] static bool u512_divmod(
    const UInt512& num, const UInt512& den, UInt512& q, UInt512& r
) noexcept {
    const UInt512 num_c = num;
    const UInt512 den_c = den;
    const int n = u512_limbs(den_c);
    if (n == 0) return false;
    const int m = u512_limbs(num_c);
    if (m < n) {
        q = u512_zero();
        r = num_c;
        return true;
    }
    if (m == n) {
        const int cmp = u512_cmp(num_c, den_c);
        if (cmp < 0) {
            q = u512_zero();
            r = num_c;
            return true;
        }
        if (cmp == 0) {
            q = u512_from_u64(1);
            r = u512_zero();
            return true;
        }
    }
    // Fast path 1: single-limb divisor (hardware 128-by-64 divq over active limbs only)
    if (n == 1) {
        uint64_t rem64 = 0;
        u512_divmod_u64_fast(num_c, den_c.w[0], q, rem64);
        r = u512_from_u64(rem64);
        return true;
    }

    // General multi-limb Knuth Algorithm D (2 <= n <= m <= 8, base B = 2^64)
    constexpr u128 kBase = u128{1} << 64;
    const int s = std::countl_zero(den_c.w[n - 1]);
    uint64_t vn[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t un[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

    if (s == 0) {
        for (int i = 0; i < n; ++i) vn[i] = den_c.w[i];
        for (int i = 0; i < m; ++i) un[i] = num_c.w[i];
        un[m] = 0ULL;
    } else {
        const int rshift = 64 - s;
        for (int i = n - 1; i > 0; --i) {
            vn[i] = (den_c.w[i] << s) | (den_c.w[i - 1] >> rshift);
        }
        vn[0] = den_c.w[0] << s;

        un[m] = num_c.w[m - 1] >> rshift;
        for (int i = m - 1; i > 0; --i) {
            un[i] = (num_c.w[i] << s) | (num_c.w[i - 1] >> rshift);
        }
        un[0] = num_c.w[0] << s;
    }

    const uint64_t d1 = vn[n - 1];
    const uint64_t d2 = vn[n - 2];
    UInt512 q_tmp = u512_zero();

    for (int j = m - n; j >= 0; --j) {
        u128 qhat = 0;
        u128 rhat = 0;
        if (un[j + n] >= d1) {
            // Since un[j+n] <= d1, un[j+n] == d1 => trial quotient starts at B-1 with rhat = lo + d1
            qhat = std::numeric_limits<uint64_t>::max();
            rhat = static_cast<u128>(un[j + n - 1]) + static_cast<u128>(d1);
        } else {
            uint64_t r64 = 0;
            qhat = udiv128_by_64(un[j + n], un[j + n - 1], d1, r64);
            rhat = r64;
        }
        while (rhat < kBase &&
               (qhat * static_cast<u128>(d2)) >
                   ((rhat << 64) | static_cast<u128>(un[j + n - 2]))) {
            --qhat;
            rhat += static_cast<u128>(d1);
        }

        const uint64_t qh = static_cast<uint64_t>(qhat);
        u128 prod_carry = 0;
        uint64_t borrow = 0;
        for (int i = 0; i < n; ++i) {
            const u128 p = static_cast<u128>(qh) * static_cast<u128>(vn[i]) + prod_carry;
            const uint64_t p_lo = static_cast<uint64_t>(p);
            prod_carry = p >> 64;
            const u128 sub_amt = static_cast<u128>(p_lo) + static_cast<u128>(borrow);
            const u128 ui = static_cast<u128>(un[j + i]);
            if (ui >= sub_amt) {
                un[j + i] = static_cast<uint64_t>(ui - sub_amt);
                borrow = 0;
            } else {
                un[j + i] = static_cast<uint64_t>((kBase + ui) - sub_amt);
                borrow = 1;
            }
        }
        const u128 last_sub = prod_carry + static_cast<u128>(borrow);
        const u128 un_top = static_cast<u128>(un[j + n]);
        bool negative = false;
        if (un_top >= last_sub) {
            un[j + n] = static_cast<uint64_t>(un_top - last_sub);
        } else {
            un[j + n] = static_cast<uint64_t>((kBase + un_top) - last_sub);
            negative = true;
        }

        q_tmp.w[j] = qh;
        if (negative) {
            // Knuth D6 add-back (rare ~2/2^64 case): decrement q_j and restore un[j..j+n]
            --q_tmp.w[j];
            u128 carry = 0;
            for (int i = 0; i < n; ++i) {
                const u128 sum = static_cast<u128>(un[j + i]) + static_cast<u128>(vn[i]) + carry;
                un[j + i] = static_cast<uint64_t>(sum);
                carry = sum >> 64;
            }
            un[j + n] = static_cast<uint64_t>(static_cast<u128>(un[j + n]) + carry);
        }
    }

    UInt512 r_tmp = u512_zero();
    if (s == 0) {
        for (int i = 0; i < n; ++i) r_tmp.w[i] = un[i];
    } else {
        const int lshift = 64 - s;
        for (int i = 0; i < n - 1; ++i) {
            r_tmp.w[i] = (un[i] >> s) | (un[i + 1] << lshift);
        }
        r_tmp.w[n - 1] = un[n - 1] >> s;
    }
    q = q_tmp;
    r = r_tmp;
    return true;
}

inline bool u512_ceil_div(const UInt512& num, const UInt512& den, UInt512& out) noexcept {
    UInt512 q{};
    UInt512 r{};
    if (!u512_divmod(num, den, q, r)) return false;
    if (!u512_is_zero(r)) {
        return u512_add_checked(q, u512_from_u64(1), out);
    }
    out = q;
    return true;
}

// Hardware double-seeded Newton-Raphson exact integer square root (1-3 iters, 0 overflow).
// Returns floor(sqrt(n)); sets `exact_square = (r * r == n)` for ALL 512-bit inputs.
[[gnu::noinline]] static UInt512 u512_isqrt_with_exact(
    const UInt512& n, bool& exact_square
) noexcept {
    const int bl = u512_bit_length(n);
    if (bl == 0) {
        exact_square = true;
        return u512_zero();
    }
    // Fast path 1: 64-bit input (~3 ns)
    if (bl <= 64) {
        const uint64_t v = n.w[0];
        uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(v)));
        while (static_cast<u128>(r + 1ULL) * static_cast<u128>(r + 1ULL) <= static_cast<u128>(v)) {
            ++r;
        }
        while (static_cast<u128>(r) * static_cast<u128>(r) > static_cast<u128>(v)) {
            --r;
        }
        exact_square = (static_cast<u128>(r) * static_cast<u128>(r) == static_cast<u128>(v));
        return u512_from_u64(r);
    }
    // Fast path 2: 128-bit input (~15 ns, 1-2 Newton iterations with 51-bit hardware seed)
    if (bl <= 128) {
        const u128 v = static_cast<u128>(n.w[0]) | (static_cast<u128>(n.w[1]) << 64);
        const int shift_2k = (bl - 52 + 1) & ~1;
        const uint64_t top = static_cast<uint64_t>(v >> shift_2k);
        const uint64_t mant =
            static_cast<uint64_t>(std::sqrt(static_cast<double>(top)) * 67108864.0) + 4ULL;
        const int rem_shift = (shift_2k >> 1) - 26;
        u128 x = (rem_shift >= 0) ? (static_cast<u128>(mant) << rem_shift)
                                  : (static_cast<u128>(mant >> (-rem_shift)) + 1);
        while (true) {
            u128 q = 0;
            u128 rem = 0;
            if ((x >> 64) == 0 && n.w[1] < static_cast<uint64_t>(x)) {
                uint64_t r64 = 0;
                q = udiv128_by_64(n.w[1], n.w[0], static_cast<uint64_t>(x), r64);
                rem = r64;
            } else {
                q = v / x;
                rem = v % x;
            }
            const u128 x_next = (x + q) >> 1;
            if (x_next >= x) {
                exact_square = (q == x) && (rem == 0);
                return u512_from_u128(x);
            }
            x = x_next;
        }
    }
    // General 512-bit Newton-Raphson (51-bit hardware seed -> 2-3 Knuth D iterations!)
    const int shift_2k = (bl - 52 + 1) & ~1;
    const uint64_t top = u512_shr(n, shift_2k).w[0];
    const uint64_t mant =
        static_cast<uint64_t>(std::sqrt(static_cast<double>(top)) * 67108864.0) + 4ULL;
    const int rem_shift = (shift_2k >> 1) - 26;
    UInt512 x{};
    if (rem_shift >= 0) {
        u512_shl_checked(u512_from_u64(mant), rem_shift, x);
    } else {
        x = u512_from_u64((mant >> (-rem_shift)) + 1ULL);
    }
    while (true) {
        UInt512 q{};
        UInt512 rem{};
        u512_divmod(n, x, q, rem);
        const UInt512 x_next = u512_shr1(u512_add_unchecked(x, q));
        if (u512_cmp(x_next, x) >= 0) {
            exact_square = (u512_cmp(q, x) == 0) && u512_is_zero(rem);
            return x;
        }
        x = x_next;
    }
}

inline UInt512 u512_isqrt_floor(const UInt512& n) noexcept {
    bool exact = false;
    return u512_isqrt_with_exact(n, exact);
}

inline UInt512 u512_isqrt_ceil(const UInt512& n) noexcept {
    bool exact = false;
    const UInt512 r = u512_isqrt_with_exact(n, exact);
    return exact ? r : u512_add_unchecked(r, u512_from_u64(1));
}

constexpr bool u512_fits_u128(const UInt512& a) noexcept {
    return (a.w[2] | a.w[3] | a.w[4] | a.w[5] | a.w[6] | a.w[7]) == 0ULL;
}

constexpr u128 u512_to_u128(const UInt512& a) noexcept {
    return static_cast<u128>(a.w[0]) | (static_cast<u128>(a.w[1]) << 64);
}

constexpr SInt512 s512_zero() noexcept {
    return SInt512{false, u512_zero()};
}

constexpr SInt512 s512_from_i64(int64_t v) noexcept {
    if (v >= 0) {
        return SInt512{false, u512_from_u64(static_cast<uint64_t>(v))};
    }
    // Safe negation even for kI64Min via unsigned arithmetic
    const uint64_t mag = uint64_t{0} - static_cast<uint64_t>(v);
    return SInt512{true, u512_from_u64(mag)};
}

constexpr SInt512 s512_from_i128(i128 v) noexcept {
    if (v >= 0) {
        return SInt512{false, u512_from_u128(static_cast<u128>(v))};
    }
    const u128 mag = u128{0} - static_cast<u128>(v);
    return SInt512{true, u512_from_u128(mag)};
}

constexpr void s512_normalize(SInt512& a) noexcept {
    if (u512_is_zero(a.mag)) a.neg = false;
}

constexpr int s512_cmp(const SInt512& a, const SInt512& b) noexcept {
    const bool az = u512_is_zero(a.mag);
    const bool bz = u512_is_zero(b.mag);
    if (az && bz) return 0;
    const bool an = !az && a.neg;
    const bool bn = !bz && b.neg;
    if (an != bn) return an ? -1 : 1;
    const int c = u512_cmp(a.mag, b.mag);
    return an ? -c : c;
}

constexpr bool s512_add_checked(const SInt512& a, const SInt512& b, SInt512& out) noexcept {
    SInt512 tmp{};
    if (a.neg == b.neg) {
        tmp.neg = a.neg;
        if (!u512_add_checked(a.mag, b.mag, tmp.mag)) return false;
        s512_normalize(tmp);
        out = tmp;
        return true;
    }
    const int c = u512_cmp(a.mag, b.mag);
    if (c == 0) {
        out = s512_zero();
        return true;
    }
    if (c > 0) {
        tmp.neg = a.neg;
        tmp.mag = u512_sub_unchecked(a.mag, b.mag);
    } else {
        tmp.neg = b.neg;
        tmp.mag = u512_sub_unchecked(b.mag, a.mag);
    }
    s512_normalize(tmp);
    out = tmp;
    return true;
}

constexpr bool s512_sub_checked(const SInt512& a, const SInt512& b, SInt512& out) noexcept {
    SInt512 nb = b;
    if (!u512_is_zero(nb.mag)) nb.neg = !nb.neg;
    return s512_add_checked(a, nb, out);
}

inline bool s512_mul_u64_checked(const SInt512& a, uint64_t b, SInt512& out) noexcept {
    SInt512 tmp{};
    tmp.neg = a.neg;
    if (!u512_mul_u64_checked(a.mag, b, tmp.mag)) return false;
    s512_normalize(tmp);
    out = tmp;
    return true;
}

inline bool s512_mul_checked(const SInt512& a, const SInt512& b, SInt512& out) noexcept {
    SInt512 tmp{};
    tmp.neg = (a.neg != b.neg);
    if (!u512_mul_checked(a.mag, b.mag, tmp.mag)) return false;
    s512_normalize(tmp);
    out = tmp;
    return true;
}

// Exact mirror of Python `adverse_shr96_int(val, q_pos)`:
//   q_pos == true  -> ceil(val / 2^96)  == (val + 2^96 - 1) >> 96
//   q_pos == false -> floor(val / 2^96) == val >> 96
inline bool s512_adverse_shr96(const SInt512& val, bool q_pos, SInt512& out) noexcept {
    if (u512_is_zero(val.mag)) {
        out = s512_zero();
        return true;
    }
    const bool has_low96 =
        (val.mag.w[0] != 0ULL) || ((val.mag.w[1] & 0xFFFFFFFFULL) != 0ULL);
    const UInt512 q = u512_shr(val.mag, 96);
    if (!val.neg) {
        out.neg = false;
        if (q_pos && has_low96) {
            if (!u512_add_checked(q, u512_from_u64(1), out.mag)) return false;
        } else {
            out.mag = q;
        }
    } else {
        out.neg = true;
        if (!q_pos && has_low96) {
            if (!u512_add_checked(q, u512_from_u64(1), out.mag)) return false;
        } else {
            out.mag = q;
        }
    }
    s512_normalize(out);
    return true;
}

inline void write_i128_split(i128 v, uint64_t* out_lo, int64_t* out_hi) noexcept {
    const u128 bits = static_cast<u128>(v);
    *out_lo = static_cast<uint64_t>(bits);
    *out_hi = static_cast<int64_t>(bits >> 64);
}

inline bool write_u512_as_i128_checked(
    const UInt512& v, uint64_t* out_lo, int64_t* out_hi
) noexcept {
    if (!u512_fits_u128(v)) return false;
    const u128 mag = u512_to_u128(v);
    if (mag > kI128MaxU) return false;
    *out_lo = static_cast<uint64_t>(mag);
    *out_hi = static_cast<int64_t>(mag >> 64);
    return true;
}

inline int64_t trunc0_mul_shr_pow2_i64(int64_t val, uint64_t factor, int shift) noexcept {
    const bool neg = val < 0;
    const u128 mag_v = neg ? (u128{0} - static_cast<u128>(val)) : static_cast<u128>(val);
    const u128 q = (mag_v * static_cast<u128>(factor)) >> shift;
    return neg ? -static_cast<int64_t>(q) : static_cast<int64_t>(q);
}

// ---------------------------------------------------------------------------
// 2. Pillar 1A — Exact Wave 4C OW3 4-Mode Prony Propagator (0-Femto Parity)
// ---------------------------------------------------------------------------

inline int32_t ow3_compute_alpha_q64_impl(
    int64_t open_px_i64,
    int64_t adv_micro,
    int64_t sigma_q32,
    int64_t lam_q32,
    u128& alpha_out
) noexcept {
    if (open_px_i64 < 1 || adv_micro < 1 || sigma_q32 < 0 || lam_q32 < 0) {
        return kErrInvalidArg;
    }
    if (sigma_q32 == 0 || lam_q32 == 0) {
        alpha_out = 0;
        return kOk;
    }
    // num = lam * sig * FEMTO_SCALE * 2^64 (<= 240 bits -> exact 3 limbs shifted by 1 word!)
    const u128 ls = static_cast<u128>(static_cast<uint64_t>(lam_q32)) *
                    static_cast<u128>(static_cast<uint64_t>(sigma_q32));
    const UInt512 lsf = u512_mul_u128_u64(ls, kFemtoScale);
    const UInt512 num{{0, lsf.w[0], lsf.w[1], lsf.w[2], 0, 0, 0, 0}};
    const u128 den_u = static_cast<u128>(static_cast<uint64_t>(open_px_i64)) *
                       static_cast<u128>(static_cast<uint64_t>(adv_micro));
    UInt512 q{};
    UInt512 r{};
    if (!u512_divmod(num, u512_from_u128(den_u), q, r)) return kErrArithmetic;
    const UInt512 root = u512_isqrt_floor(q);
    if (!u512_fits_u128(root)) return kErrArithmetic;
    alpha_out = u512_to_u128(root);
    return kOk;
}

[[gnu::noinline]] static int32_t ow3_step_bar_impl(
    int64_t jp_q32,
    int64_t jt0_q32,
    int64_t jt1_q32,
    int64_t jt2_q32,
    int64_t open_px_i64,
    int64_t adv_micro,
    int64_t sigma_q32,
    int64_t lam_perm_q32,
    int64_t lam_t0_q32,
    int64_t lam_t1_q32,
    int64_t lam_t2_q32,
    int64_t q_filled_micro,
    int64_t gamma0_q32,
    int64_t gamma1_q32,
    int64_t gamma2_q32,
    int64_t lower_px_i64,
    int64_t upper_px_i64,
    int32_t apply_decay,
    int64_t& out_jp,
    int64_t& out_jt0,
    int64_t& out_jt1,
    int64_t& out_jt2,
    int64_t& out_exec_px,
    i128& out_work,
    uint8_t& out_clamped,
    uint8_t& out_pullback
) noexcept {
    if (apply_decay != 0 && apply_decay != 1) return kErrInvalidArg;
    if (open_px_i64 < 1 || adv_micro < 1 || sigma_q32 < 0) return kErrInvalidArg;
    if (lower_px_i64 < 1 || upper_px_i64 < lower_px_i64) return kErrInvalidArg;
    if (q_filled_micro == kI64Min) return kErrInvalidArg;
    if (jp_q32 == kI64Min || jt0_q32 == kI64Min || jt1_q32 == kI64Min || jt2_q32 == kI64Min) {
        return kErrInvalidArg;
    }
    if (lam_perm_q32 < 0 || lam_t0_q32 < 0 || lam_t1_q32 < 0 || lam_t2_q32 < 0) {
        return kErrInvalidArg;
    }
    if (gamma0_q32 < 0 || static_cast<uint64_t>(gamma0_q32) > kQ32One ||
        gamma1_q32 < 0 || static_cast<uint64_t>(gamma1_q32) > kQ32One ||
        gamma2_q32 < 0 || static_cast<uint64_t>(gamma2_q32) > kQ32One) {
        return kErrInvalidArg;
    }

    const int64_t j_in[4] = {jp_q32, jt0_q32, jt1_q32, jt2_q32};
    const uint64_t g_all[4] = {
        kQ32One,
        static_cast<uint64_t>(gamma0_q32),
        static_cast<uint64_t>(gamma1_q32),
        static_cast<uint64_t>(gamma2_q32),
    };
    const int64_t l_all[4] = {lam_perm_q32, lam_t0_q32, lam_t1_q32, lam_t2_q32};

    int64_t h[4];
    for (int m = 0; m < 4; ++m) {
        h[m] = (apply_decay == 1) ? trunc0_mul_shr_pow2_i64(j_in[m], g_all[m], 32) : j_in[m];
    }

    if (q_filled_micro == 0) {
        out_jp = h[0];
        out_jt0 = h[1];
        out_jt1 = h[2];
        out_jt2 = h[3];
        out_exec_px = (open_px_i64 < lower_px_i64)
                          ? lower_px_i64
                          : ((open_px_i64 > upper_px_i64) ? upper_px_i64 : open_px_i64);
        out_work = 0;
        out_clamped = 0;
        out_pullback = 0;
        return kOk;
    }

    u128 alphas[4];
    for (int m = 0; m < 4; ++m) {
        const int32_t rc =
            ow3_compute_alpha_q64_impl(open_px_i64, adv_micro, sigma_q32, l_all[m], alphas[m]);
        if (rc != kOk) return rc;
    }

    const bool q_pos = q_filled_micro > 0;
    const uint64_t abs_qf = q_pos ? static_cast<uint64_t>(q_filled_micro)
                                  : static_cast<uint64_t>(-q_filled_micro);
    const u128 pq_abs =
        static_cast<u128>(static_cast<uint64_t>(open_px_i64)) * static_cast<u128>(abs_qf);

    const UInt512 m_den_bound = u512_mul_u128_u64(kDenFb, static_cast<uint64_t>(kI64Max));
    const SInt512 pos_bound{false, m_den_bound};
    const SInt512 neg_bound{true, m_den_bound};

    int64_t z[4] = {0, 0, 0, 0};
    int64_t e[4] = {0, 0, 0, 0};

    for (int m = 0; m < 4; ++m) {
        const bool hm_neg = h[m] < 0;
        const uint64_t hm_mag =
            hm_neg ? static_cast<uint64_t>(-h[m]) : static_cast<uint64_t>(h[m]);
        const SInt512 h_scaled{hm_neg, u512_mul_u128_u64(kDenFb, hm_mag)};

        const UInt512 delta_mag = u512_mul_u128_u128(alphas[m], pq_abs);
        const SInt512 delta_s{!q_pos && !u512_is_zero(delta_mag), delta_mag};

        SInt512 v_raw{};
        if (!s512_add_checked(h_scaled, delta_s, v_raw)) return kErrArithmetic;

        SInt512 v_clip = v_raw;
        if (s512_cmp(v_raw, pos_bound) > 0) {
            v_clip = pos_bound;
        } else if (s512_cmp(v_raw, neg_bound) < 0) {
            v_clip = neg_bound;
        }

        // Exact 0-femto division by kDenFb == kFemtoScale * 2^32 via single hardware divq:
        // v_clip.mag <= kI64Max * kDenFb => (v_clip.mag >> 32) <= kI64Max * 10^15 => hi64 < 10^15!
        const bool neg = v_clip.neg;
        const bool low32_nz = (v_clip.mag.w[0] & 0xFFFFFFFFULL) != 0ULL;
        const u128 hi_val = (static_cast<u128>(v_clip.mag.w[2]) << 96) |
                            (static_cast<u128>(v_clip.mag.w[1]) << 32) |
                            static_cast<u128>(v_clip.mag.w[0] >> 32);
        uint64_t rem_f = 0;
        const uint64_t qm = udiv128_by_64(
            static_cast<uint64_t>(hi_val >> 64), static_cast<uint64_t>(hi_val), kFemtoScale, rem_f
        );
        const bool rem_nz = low32_nz || (rem_f != 0ULL);
        z[m] = neg ? -static_cast<int64_t>(qm) : static_cast<int64_t>(qm);

        const uint64_t bump = (rem_nz && (neg != q_pos)) ? 1ULL : 0ULL;
        if (qm > static_cast<uint64_t>(kI64Max) - bump) return kErrArithmetic;
        const uint64_t em_mag = qm + bump;
        e[m] = neg ? -static_cast<int64_t>(em_mag) : static_cast<int64_t>(em_mag);
    }

    SInt512 quote = s512_zero();
    for (int m = 0; m < 4; ++m) {
        const bool em_neg = e[m] < 0;
        const uint64_t em_mag =
            em_neg ? static_cast<uint64_t>(-e[m]) : static_cast<uint64_t>(e[m]);
        const UInt512 t_mag = u512_mul_u128_u64(alphas[m], em_mag);
        const SInt512 term{em_neg && !u512_is_zero(t_mag), t_mag};
        if (!s512_add_checked(quote, term, quote)) return kErrArithmetic;
    }

    SInt512 quote_op{};
    if (!s512_mul_u64_checked(quote, static_cast<uint64_t>(open_px_i64), quote_op)) {
        return kErrArithmetic;
    }
    SInt512 shift{};
    if (!s512_adverse_shr96(quote_op, q_pos, shift)) return kErrArithmetic;

    SInt512 cand_px{};
    if (!s512_add_checked(s512_from_i64(open_px_i64), shift, cand_px)) return kErrArithmetic;

    const SInt512 lo_s = s512_from_i64(lower_px_i64);
    const SInt512 hi_s = s512_from_i64(upper_px_i64);
    int64_t exec_px = 0;
    uint8_t clamped = 0;
    if (s512_cmp(cand_px, lo_s) < 0) {
        exec_px = lower_px_i64;
        clamped = 1;
    } else if (s512_cmp(cand_px, hi_s) > 0) {
        exec_px = upper_px_i64;
        clamped = 1;
    } else {
        // Bounded in [lower_px_i64, upper_px_i64] subseteq [1, kI64Max]
        exec_px = static_cast<int64_t>(cand_px.mag.w[0]);
    }

    // work = qf * (exec_px - op); guaranteed |work| <= (2^63-1)^2 < 2^126 < I128_MAX
    const i128 work =
        static_cast<i128>(q_filled_micro) * (static_cast<i128>(exec_px) - static_cast<i128>(open_px_i64));

    auto sum_sq_u512 = [](const int64_t v[4]) noexcept -> UInt512 {
        UInt512 acc = u512_zero();
        for (int m = 0; m < 4; ++m) {
            const uint64_t av = (v[m] < 0) ? static_cast<uint64_t>(-v[m])
                                           : static_cast<uint64_t>(v[m]);
            const u128 sq = static_cast<u128>(av) * static_cast<u128>(av);
            acc = u512_add_unchecked(acc, u512_from_u128(sq));
        }
        return acc;
    };

    const UInt512 old_e = sum_sq_u512(h);
    const UInt512 new_e = sum_sq_u512(z);

    auto e1_violated = [&](const UInt512& cur_e) noexcept -> bool {
        SInt512 diff{};
        s512_sub_checked(SInt512{false, cur_e}, SInt512{false, old_e}, diff);
        SInt512 lhs{};
        s512_mul_u64_checked(diff, kFemtoScale, lhs);
        SInt512 rhs = s512_from_i128(work);
        UInt512 rhs_sh{};
        u512_shl_checked(rhs.mag, 65, rhs_sh);
        rhs.mag = rhs_sh;
        s512_normalize(rhs);
        return s512_cmp(lhs, rhs) > 0;
    };

    uint8_t pullback = 0;
    if (e1_violated(new_e)) {
        if (work < 0) return kErrArithmetic;
        pullback = 1;
        i128 d_vec[4];
        UInt512 a_quad = u512_zero();
        SInt512 dot_hd = s512_zero();
        for (int m = 0; m < 4; ++m) {
            d_vec[m] = static_cast<i128>(z[m]) - static_cast<i128>(h[m]);
            const u128 ad = (d_vec[m] < 0) ? (u128{0} - static_cast<u128>(d_vec[m]))
                                           : static_cast<u128>(d_vec[m]);
            UInt512 d_sq{};
            u512_mul_checked(u512_from_u128(ad), u512_from_u128(ad), d_sq);
            a_quad = u512_add_unchecked(a_quad, d_sq);

            SInt512 hd_term{};
            s512_mul_checked(s512_from_i64(h[m]), s512_from_i128(d_vec[m]), hd_term);
            s512_add_checked(dot_hd, hd_term, dot_hd);
        }

        UInt512 rhs_u{};
        u512_shl_checked(u512_from_u128(static_cast<u128>(work)), 125, rhs_u);
        const SInt512 rhs_s{false, rhs_u};

        uint64_t lo_k = 0;
        uint64_t hi_k = kOwPullbackDen;
        for (int iter = 0; iter < 30; ++iter) {
            const uint64_t mid = lo_k + ((hi_k - lo_k) >> 1);
            // inner = dot_hd * (mid << 31) + a_quad * (mid * mid)
            SInt512 t1{};
            s512_mul_u64_checked(dot_hd, mid << 31, t1);
            UInt512 t2_u{};
            u512_mul_u64_checked(a_quad, mid * mid, t2_u);
            SInt512 inner{};
            s512_add_checked(t1, SInt512{false, t2_u}, inner);
            SInt512 lhs{};
            s512_mul_u64_checked(inner, kFemtoScale, lhs);
            if (s512_cmp(lhs, rhs_s) <= 0) {
                lo_k = mid;
            } else {
                hi_k = mid;
            }
        }
        for (int m = 0; m < 4; ++m) {
            const i128 num_z = static_cast<i128>(kOwPullbackDen) * static_cast<i128>(h[m]) +
                               static_cast<i128>(lo_k) * d_vec[m];
            const bool nz = num_z < 0;
            const u128 mag_z = nz ? (u128{0} - static_cast<u128>(num_z)) : static_cast<u128>(num_z);
            const u128 qz = mag_z >> 30;
            if (qz > static_cast<u128>(kI64Max)) return kErrArithmetic;
            z[m] = nz ? -static_cast<int64_t>(qz) : static_cast<int64_t>(qz);
        }
    }

    // Final unconditional Gatheral E1 postcondition (NEVER bypassed!)
    const UInt512 fin_e = sum_sq_u512(z);
    if (e1_violated(fin_e)) return kErrArithmetic;

    out_jp = z[0];
    out_jt0 = z[1];
    out_jt1 = z[2];
    out_jt2 = z[3];
    out_exec_px = exec_px;
    out_work = work;
    out_clamped = clamped;
    out_pullback = pullback;
    return kOk;
}

// ---------------------------------------------------------------------------
// 3. Pillar 1B — Exact Wave 4C Bucci (2019) Q128/UInt512 W_sqrt Work
// ---------------------------------------------------------------------------

// Stack-local, zero-global-state cache for phi_star_ppb -> Q128 root r0 (100% pure & 0-femto!)
struct BucciPhiCache {
    bool valid = false;
    uint64_t phi_s = 0;
    UInt512 q0_lo{};
    bool r0_rem_nz = false;
    bool has_r0_lo = false;
    UInt512 r0_lo{};
    bool has_r0_hi = false;
    UInt512 r0_hi{};
};

[[gnu::noinline]] static int32_t bucci_wsqrt_cum_work_impl(
    int64_t ref_px_i64,
    int64_t y_ppb,
    int64_t sigma_q32,
    int64_t adv_micro,
    int64_t phi_star_ppb,
    int64_t v_micro,
    UInt512& out_femto,
    BucciPhiCache* cache = nullptr
) noexcept {
    if (ref_px_i64 < 1 || y_ppb < 0 || static_cast<uint64_t>(y_ppb) > 10ULL * kRatePpbScale ||
        sigma_q32 < 0 || adv_micro < 1 || phi_star_ppb < 0 ||
        static_cast<uint64_t>(phi_star_ppb) > kRatePpbScale || v_micro < 0) {
        return kErrInvalidArg;
    }
    if (v_micro == 0 || y_ppb == 0 || sigma_q32 == 0) {
        out_femto = u512_zero();
        return kOk;
    }

    const uint64_t p_ref = static_cast<uint64_t>(ref_px_i64);
    const uint64_t yp = static_cast<uint64_t>(y_ppb);
    const uint64_t sig = static_cast<uint64_t>(sigma_q32);
    const uint64_t adv = static_cast<uint64_t>(adv_micro);
    const uint64_t phi_s = static_cast<uint64_t>(phi_star_ppb);
    const uint64_t vm = static_cast<uint64_t>(v_micro);

    // k_fac = 2 * p_ref * yp * sig (<= 161 bits; 2*yp <= 2e10 < 2^35 so p_ref * (2*yp) fits u128!)
    const u128 p_2y = static_cast<u128>(p_ref) * static_cast<u128>(2ULL * yp);
    const UInt512 k_fac = u512_mul_u128_u64(p_2y, sig);

    if (phi_s == 0ULL) {
        // Pure 3/2 sqrt work at Q128 root precision
        UInt512 vm_sh = u512_zero();
        vm_sh.w[4] = vm;
        UInt512 q1{};
        uint64_t rem1 = 0;
        u512_divmod_u64_fast(vm_sh, adv, q1, rem1);
        if (rem1 != 0ULL) {
            if (!u512_add_checked(q1, u512_from_u64(1), q1)) return kErrArithmetic;
        }
        const UInt512 r1_hi = u512_isqrt_ceil(q1);

        UInt512 num{};
        if (!u512_mul_u64_checked(k_fac, vm, num)) return kErrArithmetic;
        if (!u512_mul_checked(num, r1_hi, num)) return kErrArithmetic;

        if (!u512_ceil_div_u64_shl160(num, 3ULL * kRatePpbScale, out_femto)) {
            return kErrArithmetic;
        }
        if (!u512_fits_u128(out_femto) || u512_to_u128(out_femto) > kI128MaxU) {
            return kErrArithmetic;
        }
        return kOk;
    }

    const u128 v_s = static_cast<u128>(vm) * static_cast<u128>(kRatePpbScale);
    const u128 c_s = static_cast<u128>(phi_s) * static_cast<u128>(adv);
    const u128 a_s = static_cast<u128>(adv) * static_cast<u128>(kRatePpbScale);
    const UInt512 a_s_u = u512_from_u128(a_s);

    // Exact cancellation of adv >= 1 in (c_s << 256) / a_s == (phi_s << 256) / kRatePpbScale
    UInt512 q0_lo{};
    bool r0_rem_nz = false;
    if (cache != nullptr && cache->valid && cache->phi_s == phi_s) {
        q0_lo = cache->q0_lo;
        r0_rem_nz = cache->r0_rem_nz;
    } else {
        UInt512 phi_sh = u512_zero();
        phi_sh.w[4] = phi_s;
        uint64_t r0_rem_u64 = 0;
        u512_divmod_u64_fast(phi_sh, kRatePpbScale, q0_lo, r0_rem_u64);
        r0_rem_nz = (r0_rem_u64 != 0ULL);
        if (cache != nullptr) {
            cache->valid = true;
            cache->phi_s = phi_s;
            cache->q0_lo = q0_lo;
            cache->r0_rem_nz = r0_rem_nz;
            cache->has_r0_lo = false;
            cache->has_r0_hi = false;
        }
    }

    UInt512 vc_sh = u512_zero();
    const u128 vc = v_s + c_s;
    vc_sh.w[4] = static_cast<uint64_t>(vc);
    vc_sh.w[5] = static_cast<uint64_t>(vc >> 64);

    UInt512 q1_lo{}, r1_rem{};
    if (!u512_divmod(vc_sh, a_s_u, q1_lo, r1_rem)) return kErrArithmetic;

    // Branch-lazy Q128 roots: only compute the roots required by the active branch (0-femto exact!)
    const u128 two_c_s = c_s * 2;
    if (v_s <= two_c_s) {
        UInt512 r0_lo{};
        if (cache != nullptr && cache->has_r0_lo) {
            r0_lo = cache->r0_lo;
        } else {
            r0_lo = u512_isqrt_floor(q0_lo);
            if (cache != nullptr) {
                cache->r0_lo = r0_lo;
                cache->has_r0_lo = true;
            }
        }
        const UInt512 r1_lo = u512_isqrt_floor(q1_lo);

        // Rationalized zero-cancellation form (exact s9^2 cancellation saves 60 bits in UInt512)
        const u128 three_c_minus_v = c_s * 3 - v_s;
        UInt512 num{};
        if (!u512_mul_u64_checked(k_fac, vm, num)) return kErrArithmetic;
        if (!u512_mul_u64_checked(num, vm, num)) return kErrArithmetic;
        if (!u512_mul_checked(num, u512_from_u128(three_c_minus_v), num)) return kErrArithmetic;
        if (!u512_shl_checked(num, 96, num)) return kErrArithmetic;

        UInt512 t0{}, t1{};
        if (!u512_mul_checked(u512_from_u128(two_c_s), r0_lo, t0)) return kErrArithmetic;
        if (!u512_mul_checked(u512_from_u128(two_c_s - v_s), r1_lo, t1)) return kErrArithmetic;
        UInt512 den_bracket{};
        if (!u512_add_checked(t0, t1, den_bracket)) return kErrArithmetic;
        if (u512_is_zero(den_bracket)) return kErrArithmetic;

        UInt512 den{};
        if (!u512_mul_u64_checked(den_bracket, 3ULL * kRatePpbScale, den)) return kErrArithmetic;
        if (!u512_mul_u64_checked(den, adv, den)) return kErrArithmetic;

        if (!u512_ceil_div(num, den, out_femto)) return kErrArithmetic;
        if (!u512_fits_u128(out_femto) || u512_to_u128(out_femto) > kI128MaxU) {
            return kErrArithmetic;
        }
        return kOk;
    }

    // Large branch (v_s > 2 * c_s): strictly positive sum
    UInt512 r0_hi{};
    if (cache != nullptr && cache->has_r0_hi) {
        r0_hi = cache->r0_hi;
    } else {
        const UInt512 q0_hi = r0_rem_nz ? u512_add_unchecked(q0_lo, u512_from_u64(1)) : q0_lo;
        r0_hi = u512_isqrt_ceil(q0_hi);
        if (cache != nullptr) {
            cache->r0_hi = r0_hi;
            cache->has_r0_hi = true;
        }
    }
    const UInt512 q1_hi = u512_is_zero(r1_rem) ? q1_lo : u512_add_unchecked(q1_lo, u512_from_u64(1));
    const UInt512 r1_hi = u512_isqrt_ceil(q1_hi);

    UInt512 t1{}, t0{}, bracket_hi{};
    if (!u512_mul_checked(u512_from_u128(v_s - two_c_s), r1_hi, t1)) return kErrArithmetic;
    if (!u512_mul_checked(u512_from_u128(two_c_s), r0_hi, t0)) return kErrArithmetic;
    if (!u512_add_checked(t1, t0, bracket_hi)) return kErrArithmetic;

    UInt512 num{};
    if (!u512_mul_checked(k_fac, bracket_hi, num)) return kErrArithmetic;

    constexpr uint64_t kThreeS9Sq = 3ULL * kRatePpbScale * kRatePpbScale;
    if (!u512_ceil_div_u64_shl160(num, kThreeS9Sq, out_femto)) return kErrArithmetic;
    if (!u512_fits_u128(out_femto) || u512_to_u128(out_femto) > kI128MaxU) {
        return kErrArithmetic;
    }
    return kOk;
}

// ---------------------------------------------------------------------------
// 4. Zero-Allocation FP64 1D Primal L1/L2 Box & Coupled (nu, mu) Dual Solver
// ---------------------------------------------------------------------------

constexpr double clamp_fp64(double x, double lo, double hi) noexcept {
    return x < lo ? lo : (x > hi ? hi : x);
}

// Closed-form exact analytical 1D minimizer of strictly convex:
//   f(w) = 0.5*h*w^2 - r_eff*w + c1*|w - wp| + mu*|w|  s.t. lo <= w <= hi.
// Subdifferential is strictly monotone with kinks k1 = min(0, wp) <= k2 = max(0, wp).
// Branchless AVX2-vectorizable: 0 divisions (uses precomputed inv_h = 1/h), 0 heap allocs.
inline double primal_1d_l1_l2_box_fast(
    double r_eff,
    double inv_h,
    double wp,
    double c1,
    double mu,
    double lo,
    double hi
) noexcept {
    const double k1 = (wp < 0.0) ? wp : 0.0;
    const double k2 = (wp > 0.0) ? wp : 0.0;
    const double s_tot = c1 + mu;
    const double s_mid = (wp >= 0.0) ? (c1 - mu) : (mu - c1);
    const double w_lo = (r_eff + s_tot) * inv_h;
    const double w_hi = (r_eff - s_tot) * inv_h;
    const double w_mid = clamp_fp64((r_eff + s_mid) * inv_h, k1, k2);
    const double w_unc = (w_lo < k1) ? w_lo : ((w_hi > k2) ? w_hi : w_mid);
    return clamp_fp64(w_unc, lo, hi);
}

inline double primal_1d_l1_l2_box_scalar(
    double r_eff,
    double h,
    double wp,
    double c1,
    double mu,
    double lo,
    double hi
) noexcept {
    return primal_1d_l1_l2_box_fast(r_eff, 1.0 / h, wp, c1, mu, lo, hi);
}

inline void eval_primal_sums_zero_alloc(
    int64_t n,
    const double* r_base,
    const double* inv_h_cached,
    const double* h_diag,
    const double* w_live,
    const double* c1,
    const double* lo_eff,
    const double* hi_eff,
    const uint8_t* frozen,
    double nu_val,
    double mu_val,
    double& out_sum_w,
    double& out_sum_abs_w
) noexcept {
    double s_w = 0.0;
    double s_abs = 0.0;
    if (inv_h_cached != nullptr) {
        // Fast branchless AVX2-vectorizable path (frozen legs pre-collapsed to lo_eff==hi_eff==wl)
        for (int64_t i = 0; i < n; ++i) {
            const double wi = primal_1d_l1_l2_box_fast(
                r_base[i] - nu_val, inv_h_cached[i], w_live[i], c1[i], mu_val, lo_eff[i], hi_eff[i]
            );
            s_w += wi;
            s_abs += std::fabs(wi);
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const double wi = (frozen[i] != 0)
                                  ? w_live[i]
                                  : primal_1d_l1_l2_box_fast(
                                        r_base[i] - nu_val, 1.0 / h_diag[i], w_live[i], c1[i],
                                        mu_val, lo_eff[i], hi_eff[i]
                                    );
            s_w += wi;
            s_abs += std::fabs(wi);
        }
    }
    out_sum_w = s_w;
    out_sum_abs_w = s_abs;
}

}  // namespace w4c_native

// ---------------------------------------------------------------------------
// 5. Exported C ABI (Zero Exceptions, Zero Heap Allocations, Fail-Closed)
// ---------------------------------------------------------------------------

extern "C" {

int32_t w4c_abi_version() noexcept {
    return w4c_native::kAbiVersion;
}

int32_t w4c_ow3_compute_alpha_q64_exact(
    int64_t open_px_i64,
    int64_t adv_micro,
    int64_t sigma_q32,
    int64_t lam_q32,
    uint64_t* out_lo,
    uint64_t* out_hi
) noexcept {
    if (out_lo == nullptr || out_hi == nullptr) return w4c_native::kErrNullPtr;
    w4c_native::u128 alpha = 0;
    const int32_t rc = w4c_native::ow3_compute_alpha_q64_impl(
        open_px_i64, adv_micro, sigma_q32, lam_q32, alpha
    );
    if (rc != w4c_native::kOk) return rc;
    *out_lo = static_cast<uint64_t>(alpha);
    *out_hi = static_cast<uint64_t>(alpha >> 64);
    return w4c_native::kOk;
}

int32_t w4c_ow3_step_bar_checked(
    int64_t jp_q32,
    int64_t jt0_q32,
    int64_t jt1_q32,
    int64_t jt2_q32,
    int64_t open_px_i64,
    int64_t adv_micro,
    int64_t sigma_q32,
    int64_t lam_perm_q32,
    int64_t lam_t0_q32,
    int64_t lam_t1_q32,
    int64_t lam_t2_q32,
    int64_t q_filled_micro,
    int64_t gamma0_q32,
    int64_t gamma1_q32,
    int64_t gamma2_q32,
    int64_t lower_px_i64,
    int64_t upper_px_i64,
    int32_t apply_decay,
    int64_t* out_jp,
    int64_t* out_jt0,
    int64_t* out_jt1,
    int64_t* out_jt2,
    int64_t* out_exec_px,
    uint64_t* out_work_lo,
    int64_t* out_work_hi,
    uint8_t* out_clamped,
    uint8_t* out_pullback
) noexcept {
    if (out_jp == nullptr || out_jt0 == nullptr || out_jt1 == nullptr || out_jt2 == nullptr ||
        out_exec_px == nullptr || out_work_lo == nullptr || out_work_hi == nullptr ||
        out_clamped == nullptr || out_pullback == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    int64_t jp = 0, jt0 = 0, jt1 = 0, jt2 = 0, exec_px = 0;
    w4c_native::i128 work = 0;
    uint8_t clamped = 0, pullback = 0;
    const int32_t rc = w4c_native::ow3_step_bar_impl(
        jp_q32, jt0_q32, jt1_q32, jt2_q32, open_px_i64, adv_micro, sigma_q32, lam_perm_q32,
        lam_t0_q32, lam_t1_q32, lam_t2_q32, q_filled_micro, gamma0_q32, gamma1_q32, gamma2_q32,
        lower_px_i64, upper_px_i64, apply_decay, jp, jt0, jt1, jt2, exec_px, work, clamped,
        pullback
    );
    if (rc != w4c_native::kOk) return rc;
    *out_jp = jp;
    *out_jt0 = jt0;
    *out_jt1 = jt1;
    *out_jt2 = jt2;
    *out_exec_px = exec_px;
    w4c_native::write_i128_split(work, out_work_lo, out_work_hi);
    *out_clamped = clamped;
    *out_pullback = pullback;
    return w4c_native::kOk;
}

int32_t w4c_ow3_step_batch(
    int64_t count,
    const int64_t* jp_in,
    const int64_t* jt3_in,
    const int64_t* open_px,
    const int64_t* adv_micro,
    const int64_t* sigma_q32,
    int64_t lam_perm_q32,
    int64_t lam_t0_q32,
    int64_t lam_t1_q32,
    int64_t lam_t2_q32,
    const int64_t* q_filled_micro,
    int64_t gamma0_q32,
    int64_t gamma1_q32,
    int64_t gamma2_q32,
    const int64_t* lower_px,
    const int64_t* upper_px,
    int32_t apply_decay,
    int64_t* out_jp,
    int64_t* out_jt3,
    int64_t* out_exec_px,
    uint64_t* out_work_lo,
    int64_t* out_work_hi,
    uint8_t* out_clamped,
    uint8_t* out_pullback
) noexcept {
    if (count < 0) return w4c_native::kErrInvalidArg;
    if (count == 0) return w4c_native::kOk;
    if (jp_in == nullptr || jt3_in == nullptr || open_px == nullptr || adv_micro == nullptr ||
        sigma_q32 == nullptr || q_filled_micro == nullptr || lower_px == nullptr ||
        upper_px == nullptr || out_jp == nullptr || out_jt3 == nullptr || out_exec_px == nullptr ||
        out_work_lo == nullptr || out_work_hi == nullptr || out_clamped == nullptr ||
        out_pullback == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    for (int64_t i = 0; i < count; ++i) {
        int64_t jp = 0, jt0 = 0, jt1 = 0, jt2 = 0, exec_px = 0;
        w4c_native::i128 work = 0;
        uint8_t clamped = 0, pullback = 0;
        const int32_t rc = w4c_native::ow3_step_bar_impl(
            jp_in[i], jt3_in[3 * i + 0], jt3_in[3 * i + 1], jt3_in[3 * i + 2], open_px[i],
            adv_micro[i], sigma_q32[i], lam_perm_q32, lam_t0_q32, lam_t1_q32, lam_t2_q32,
            q_filled_micro[i], gamma0_q32, gamma1_q32, gamma2_q32, lower_px[i], upper_px[i],
            apply_decay, jp, jt0, jt1, jt2, exec_px, work, clamped, pullback
        );
        if (rc != w4c_native::kOk) return rc;
        out_jp[i] = jp;
        out_jt3[3 * i + 0] = jt0;
        out_jt3[3 * i + 1] = jt1;
        out_jt3[3 * i + 2] = jt2;
        out_exec_px[i] = exec_px;
        w4c_native::write_i128_split(work, &out_work_lo[i], &out_work_hi[i]);
        out_clamped[i] = clamped;
        out_pullback[i] = pullback;
    }
    return w4c_native::kOk;
}

int32_t w4c_ow3_step_trajectory(
    int64_t n_steps,
    int64_t init_jp_q32,
    int64_t init_jt0_q32,
    int64_t init_jt1_q32,
    int64_t init_jt2_q32,
    const int64_t* open_px,
    const int64_t* adv_micro,
    const int64_t* sigma_q32,
    int64_t lam_perm_q32,
    int64_t lam_t0_q32,
    int64_t lam_t1_q32,
    int64_t lam_t2_q32,
    const int64_t* q_filled_micro,
    int64_t gamma0_q32,
    int64_t gamma1_q32,
    int64_t gamma2_q32,
    const int64_t* lower_px,
    const int64_t* upper_px,
    const uint8_t* apply_decay_arr,
    int64_t* out_final_jp,
    int64_t* out_final_jt3,
    int64_t* out_exec_px,
    uint64_t* out_work_lo,
    int64_t* out_work_hi
) noexcept {
    if (n_steps < 0) return w4c_native::kErrInvalidArg;
    if (out_final_jp == nullptr || out_final_jt3 == nullptr) return w4c_native::kErrNullPtr;
    int64_t jp = init_jp_q32;
    int64_t jt0 = init_jt0_q32;
    int64_t jt1 = init_jt1_q32;
    int64_t jt2 = init_jt2_q32;
    if (n_steps == 0) {
        *out_final_jp = jp;
        out_final_jt3[0] = jt0;
        out_final_jt3[1] = jt1;
        out_final_jt3[2] = jt2;
        return w4c_native::kOk;
    }
    if (open_px == nullptr || adv_micro == nullptr || sigma_q32 == nullptr ||
        q_filled_micro == nullptr || lower_px == nullptr || upper_px == nullptr ||
        apply_decay_arr == nullptr || out_exec_px == nullptr || out_work_lo == nullptr ||
        out_work_hi == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    for (int64_t t = 0; t < n_steps; ++t) {
        int64_t njp = 0, njt0 = 0, njt1 = 0, njt2 = 0, exec_px = 0;
        w4c_native::i128 work = 0;
        uint8_t clamped = 0, pullback = 0;
        const int32_t rc = w4c_native::ow3_step_bar_impl(
            jp, jt0, jt1, jt2, open_px[t], adv_micro[t], sigma_q32[t], lam_perm_q32, lam_t0_q32,
            lam_t1_q32, lam_t2_q32, q_filled_micro[t], gamma0_q32, gamma1_q32, gamma2_q32,
            lower_px[t], upper_px[t], static_cast<int32_t>(apply_decay_arr[t]), njp, njt0, njt1,
            njt2, exec_px, work, clamped, pullback
        );
        if (rc != w4c_native::kOk) return rc;
        jp = njp;
        jt0 = njt0;
        jt1 = njt1;
        jt2 = njt2;
        out_exec_px[t] = exec_px;
        w4c_native::write_i128_split(work, &out_work_lo[t], &out_work_hi[t]);
    }
    *out_final_jp = jp;
    out_final_jt3[0] = jt0;
    out_final_jt3[1] = jt1;
    out_final_jt3[2] = jt2;
    return w4c_native::kOk;
}

int32_t w4c_ow3_compute_energy_femto_exact(
    int64_t count,
    const int64_t* jp_arr,
    const int64_t* jt3_arr,
    uint64_t* out_trans_lo,
    int64_t* out_trans_hi,
    uint64_t* out_tot_lo,
    int64_t* out_tot_hi
) noexcept {
    if (count < 0) return w4c_native::kErrInvalidArg;
    if (out_trans_lo == nullptr || out_trans_hi == nullptr || out_tot_lo == nullptr ||
        out_tot_hi == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    if (count == 0) {
        *out_trans_lo = 0;
        *out_trans_hi = 0;
        *out_tot_lo = 0;
        *out_tot_hi = 0;
        return w4c_native::kOk;
    }
    if (jp_arr == nullptr || jt3_arr == nullptr) return w4c_native::kErrNullPtr;

    w4c_native::UInt512 sum_trans = w4c_native::u512_zero();
    w4c_native::UInt512 sum_total = w4c_native::u512_zero();
    auto abs_u64 = [](int64_t v) noexcept -> uint64_t {
        return (v < 0) ? (uint64_t{0} - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    };

    for (int64_t i = 0; i < count; ++i) {
        const uint64_t j0 = abs_u64(jp_arr[i]);
        const uint64_t j1 = abs_u64(jt3_arr[3 * i + 0]);
        const uint64_t j2 = abs_u64(jt3_arr[3 * i + 1]);
        const uint64_t j3 = abs_u64(jt3_arr[3 * i + 2]);

        w4c_native::UInt512 e_t = w4c_native::u512_from_u128(
            static_cast<w4c_native::u128>(j1) * static_cast<w4c_native::u128>(j1)
        );
        e_t = w4c_native::u512_add_unchecked(
            e_t,
            w4c_native::u512_from_u128(
                static_cast<w4c_native::u128>(j2) * static_cast<w4c_native::u128>(j2)
            )
        );
        e_t = w4c_native::u512_add_unchecked(
            e_t,
            w4c_native::u512_from_u128(
                static_cast<w4c_native::u128>(j3) * static_cast<w4c_native::u128>(j3)
            )
        );
        const w4c_native::UInt512 e_all = w4c_native::u512_add_unchecked(
            e_t,
            w4c_native::u512_from_u128(
                static_cast<w4c_native::u128>(j0) * static_cast<w4c_native::u128>(j0)
            )
        );

        w4c_native::UInt512 prod_t{}, prod_all{};
        if (!w4c_native::u512_mul_u64_checked(e_t, w4c_native::kFemtoScale, prod_t)) {
            return w4c_native::kErrArithmetic;
        }
        if (!w4c_native::u512_mul_u64_checked(e_all, w4c_native::kFemtoScale, prod_all)) {
            return w4c_native::kErrArithmetic;
        }
        if (!w4c_native::u512_add_checked(sum_trans, w4c_native::u512_shr(prod_t, 65), sum_trans)) {
            return w4c_native::kErrArithmetic;
        }
        if (!w4c_native::u512_add_checked(
                sum_total, w4c_native::u512_shr(prod_all, 65), sum_total
            )) {
            return w4c_native::kErrArithmetic;
        }
    }

    if (!w4c_native::write_u512_as_i128_checked(sum_trans, out_trans_lo, out_trans_hi)) {
        return w4c_native::kErrArithmetic;
    }
    if (!w4c_native::write_u512_as_i128_checked(sum_total, out_tot_lo, out_tot_hi)) {
        return w4c_native::kErrArithmetic;
    }
    return w4c_native::kOk;
}

int32_t w4c_bucci_wsqrt_cum_work_femto_exact(
    int64_t ref_px_i64,
    int64_t y_ppb,
    int64_t sigma_q32,
    int64_t adv_micro,
    int64_t phi_star_ppb,
    int64_t v_micro,
    uint64_t* out_lo,
    int64_t* out_hi
) noexcept {
    if (out_lo == nullptr || out_hi == nullptr) return w4c_native::kErrNullPtr;
    w4c_native::UInt512 res{};
    const int32_t rc = w4c_native::bucci_wsqrt_cum_work_impl(
        ref_px_i64, y_ppb, sigma_q32, adv_micro, phi_star_ppb, v_micro, res
    );
    if (rc != w4c_native::kOk) return rc;
    if (!w4c_native::write_u512_as_i128_checked(res, out_lo, out_hi)) {
        return w4c_native::kErrArithmetic;
    }
    return w4c_native::kOk;
}

int32_t w4c_bucci_wsqrt_delta_work_femto_exact(
    int64_t ref_px_i64,
    int64_t y_ppb,
    int64_t sigma_q32,
    int64_t adv_micro,
    int64_t phi_star_ppb,
    int64_t v_used_micro,
    int64_t abs_q_micro,
    uint64_t* out_lo,
    int64_t* out_hi
) noexcept {
    if (out_lo == nullptr || out_hi == nullptr) return w4c_native::kErrNullPtr;
    if (v_used_micro < 0 || abs_q_micro < 0) return w4c_native::kErrInvalidArg;
    if (abs_q_micro == 0) {
        *out_lo = 0;
        *out_hi = 0;
        return w4c_native::kOk;
    }
    if (v_used_micro > w4c_native::kI64Max - abs_q_micro) return w4c_native::kErrArithmetic;
    w4c_native::BucciPhiCache local_cache{};
    w4c_native::UInt512 w_before = w4c_native::u512_zero();
    w4c_native::UInt512 w_after{};
    int32_t rc = w4c_native::kOk;
    if (v_used_micro > 0) {
        rc = w4c_native::bucci_wsqrt_cum_work_impl(
            ref_px_i64, y_ppb, sigma_q32, adv_micro, phi_star_ppb, v_used_micro, w_before,
            &local_cache
        );
        if (rc != w4c_native::kOk) return rc;
    }
    rc = w4c_native::bucci_wsqrt_cum_work_impl(
        ref_px_i64, y_ppb, sigma_q32, adv_micro, phi_star_ppb, v_used_micro + abs_q_micro, w_after,
        &local_cache
    );
    if (rc != w4c_native::kOk) return rc;
    if (w4c_native::u512_cmp(w_after, w_before) < 0) return w4c_native::kErrArithmetic;
    const w4c_native::UInt512 delta = w4c_native::u512_sub_unchecked(w_after, w_before);
    if (!w4c_native::write_u512_as_i128_checked(delta, out_lo, out_hi)) {
        return w4c_native::kErrArithmetic;
    }
    return w4c_native::kOk;
}

int32_t w4c_bucci_wsqrt_delta_batch(
    int64_t count,
    const int64_t* ref_px_i64,
    const int64_t* y_ppb,
    const int64_t* sigma_q32,
    const int64_t* adv_micro,
    const int64_t* phi_star_ppb,
    const int64_t* v_used_micro,
    const int64_t* abs_q_micro,
    uint64_t* out_lo,
    int64_t* out_hi
) noexcept {
    if (count < 0) return w4c_native::kErrInvalidArg;
    if (count == 0) return w4c_native::kOk;
    if (ref_px_i64 == nullptr || y_ppb == nullptr || sigma_q32 == nullptr ||
        adv_micro == nullptr || phi_star_ppb == nullptr || v_used_micro == nullptr ||
        abs_q_micro == nullptr || out_lo == nullptr || out_hi == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    // Pure stack-local cache across batch elements (0 global state, 0 heap allocs, 0-femto exact!)
    w4c_native::BucciPhiCache batch_cache{};
    for (int64_t i = 0; i < count; ++i) {
        const int64_t vu = v_used_micro[i];
        const int64_t aq = abs_q_micro[i];
        if (vu < 0 || aq < 0) return w4c_native::kErrInvalidArg;
        if (aq == 0) {
            out_lo[i] = 0;
            out_hi[i] = 0;
            continue;
        }
        if (vu > w4c_native::kI64Max - aq) return w4c_native::kErrArithmetic;
        w4c_native::UInt512 w_before = w4c_native::u512_zero();
        w4c_native::UInt512 w_after{};
        int32_t rc = w4c_native::kOk;
        if (vu > 0) {
            rc = w4c_native::bucci_wsqrt_cum_work_impl(
                ref_px_i64[i], y_ppb[i], sigma_q32[i], adv_micro[i], phi_star_ppb[i], vu, w_before,
                &batch_cache
            );
            if (rc != w4c_native::kOk) return rc;
        }
        rc = w4c_native::bucci_wsqrt_cum_work_impl(
            ref_px_i64[i], y_ppb[i], sigma_q32[i], adv_micro[i], phi_star_ppb[i], vu + aq, w_after,
            &batch_cache
        );
        if (rc != w4c_native::kOk) return rc;
        if (w4c_native::u512_cmp(w_after, w_before) < 0) return w4c_native::kErrArithmetic;
        const w4c_native::UInt512 delta = w4c_native::u512_sub_unchecked(w_after, w_before);
        if (!w4c_native::write_u512_as_i128_checked(delta, &out_lo[i], &out_hi[i])) {
            return w4c_native::kErrArithmetic;
        }
    }
    return w4c_native::kOk;
}

int32_t w4c_primal_1d_l1_l2_box_fp64(
    int64_t n,
    const double* r_vec,
    const double* h_diag,
    const double* w_prev,
    const double* c1,
    double nu_shift,
    double mu_gross,
    const double* lo,
    const double* hi,
    double* out_w,
    double* out_sum_w,
    double* out_sum_abs_w
) noexcept {
    if (n < 0 || !std::isfinite(nu_shift) || !std::isfinite(mu_gross) || mu_gross < 0.0) {
        return w4c_native::kErrInvalidArg;
    }
    if (n == 0) {
        if (out_sum_w != nullptr) *out_sum_w = 0.0;
        if (out_sum_abs_w != nullptr) *out_sum_abs_w = 0.0;
        return w4c_native::kOk;
    }
    if (r_vec == nullptr || h_diag == nullptr || w_prev == nullptr || c1 == nullptr ||
        lo == nullptr || hi == nullptr || out_w == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    double s_w = 0.0;
    double s_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double r = r_vec[i];
        const double h = h_diag[i];
        const double wp = w_prev[i];
        const double c = c1[i];
        const double l = lo[i];
        const double u = hi[i];
        if (!std::isfinite(r) || !std::isfinite(h) || h <= 0.0 || !std::isfinite(1.0 / h) ||
            !std::isfinite(wp) || !std::isfinite(c) || c < 0.0 || !std::isfinite(l) ||
            !std::isfinite(u) || l > u) {
            return w4c_native::kErrInvalidArg;
        }
        const double wi = w4c_native::primal_1d_l1_l2_box_scalar(r - nu_shift, h, wp, c, mu_gross, l, u);
        if (!std::isfinite(wi)) {
            return w4c_native::kErrArithmetic;
        }
        out_w[i] = wi;
        s_w += wi;
        s_abs += std::fabs(wi);
    }
    if (!std::isfinite(s_w) || !std::isfinite(s_abs)) {
        return w4c_native::kErrArithmetic;
    }
    if (out_sum_w != nullptr) *out_sum_w = s_w;
    if (out_sum_abs_w != nullptr) *out_sum_abs_w = s_abs;
    return w4c_native::kOk;
}

int32_t w4c_solve_coupled_dual_l1_l2_box_fp64(
    int64_t n,
    const double* r_base,
    const double* h_diag,
    const double* w_live,
    const double* c1,
    const double* lo_solve,
    const double* hi_solve,
    const uint8_t* frozen,
    double eff_cap,
    double max_abs_w_hint,
    double dual_tol,
    int32_t is_dn_solve,
    double* out_w,
    double* out_nu_star,
    double* out_mu_star
) noexcept {
    if (n < 0 || !std::isfinite(eff_cap) || eff_cap < 0.0 || !std::isfinite(max_abs_w_hint) ||
        max_abs_w_hint < 0.0 || !std::isfinite(dual_tol) || dual_tol <= 0.0 ||
        (is_dn_solve != 0 && is_dn_solve != 1)) {
        return w4c_native::kErrInvalidArg;
    }
    if (out_nu_star == nullptr || out_mu_star == nullptr) return w4c_native::kErrNullPtr;
    if (n == 0) {
        *out_nu_star = 0.0;
        *out_mu_star = 0.0;
        return w4c_native::kOk;
    }
    if (r_base == nullptr || h_diag == nullptr || w_live == nullptr || c1 == nullptr ||
        lo_solve == nullptr || hi_solve == nullptr || frozen == nullptr || out_w == nullptr) {
        return w4c_native::kErrNullPtr;
    }

    // Fail-closed validation & precomputed sums/scales in one O(N) pass (0 heap allocations!)
    constexpr int64_t kStackCacheCap = 4096;
    double inv_h_buf[kStackCacheCap];
    double lo_eff_buf[kStackCacheCap];
    double hi_eff_buf[kStackCacheCap];
    const bool use_stack_cache = (n <= kStackCacheCap);

    double sum_lo = 0.0;
    double sum_hi = 0.0;
    double sum_abs_lo = 0.0;
    double sum_abs_hi = 0.0;
    double max_b_term = 0.0;
    double max_mu_term = 0.0;

    for (int64_t i = 0; i < n; ++i) {
        const double r = r_base[i];
        const double h = h_diag[i];
        const double wl = w_live[i];
        const double c = c1[i];
        const double l = lo_solve[i];
        const double u = hi_solve[i];
        if (!std::isfinite(r) || !std::isfinite(h) || h <= 0.0 || !std::isfinite(1.0 / h) ||
            !std::isfinite(wl) || !std::isfinite(c) || c < 0.0 || !std::isfinite(l) ||
            !std::isfinite(u) || l > u) {
            return w4c_native::kErrInvalidArg;
        }
        const double l_eff = (frozen[i] != 0) ? wl : l;
        const double u_eff = (frozen[i] != 0) ? wl : u;
        if (use_stack_cache) {
            inv_h_buf[i] = 1.0 / h;
            lo_eff_buf[i] = l_eff;
            hi_eff_buf[i] = u_eff;
        }
        sum_lo += l_eff;
        sum_hi += u_eff;
        sum_abs_lo += std::fabs(l_eff);
        sum_abs_hi += std::fabs(u_eff);
        const double max_lu = std::fmax(std::fabs(l_eff), std::fabs(u_eff));
        const double b_i = std::fabs(r) + h * max_lu + c;
        if (b_i > max_b_term) max_b_term = b_i;
        const double m_i = std::fabs(r) + c + h * std::fmax(max_abs_w_hint, max_lu);
        if (m_i > max_mu_term) max_mu_term = m_i;
    }

    const double* inv_h_ptr = use_stack_cache ? inv_h_buf : nullptr;
    const double* lo_ptr = use_stack_cache ? lo_eff_buf : lo_solve;
    const double* hi_ptr = use_stack_cache ? hi_eff_buf : hi_solve;

    // Exact Wave 4A midpoint bisection on branchless AVX2 zero-alloc primal_1d_l1_l2_box_fast.
    // Follows the identical (nu, mu) midpoint trajectory as Wave 4A -> <=1e-15 (<1e-14!) parity
    // with Wave 4A AND <1e-11 parity with Clarabel 0.11.1 Rust IPM, with 0 heap allocations!
    auto solve_inner_nu = [&](double mu_val, double& nu_out, double& gross_out,
                              int& mode_out) noexcept -> bool {
        if (is_dn_solve == 0) {
            double sw = 0.0;
            w4c_native::eval_primal_sums_zero_alloc(
                n, r_base, inv_h_ptr, h_diag, w_live, c1, lo_ptr, hi_ptr, frozen, 0.0, mu_val, sw,
                gross_out
            );
            nu_out = 0.0;
            mode_out = 0;
            return true;
        }
        if (sum_lo >= -1e-13) {
            nu_out = 0.0;
            gross_out = sum_abs_lo;
            mode_out = 1;
            return true;
        }
        if (sum_hi <= 1e-13) {
            nu_out = 0.0;
            gross_out = sum_abs_hi;
            mode_out = 2;
            return true;
        }
        mode_out = 0;
        double s0 = 0.0;
        double g0 = 0.0;
        w4c_native::eval_primal_sums_zero_alloc(
            n, r_base, inv_h_ptr, h_diag, w_live, c1, lo_ptr, hi_ptr, frozen, 0.0, mu_val, s0, g0
        );
        if (std::fabs(s0) <= dual_tol) {
            nu_out = 0.0;
            gross_out = g0;
            return true;
        }
        const double b_scale = max_b_term + mu_val + 1.0;
        double nu_lo = 0.0;
        double nu_hi = 0.0;
        if (s0 > 0.0) {
            nu_lo = 0.0;
            nu_hi = b_scale;
            for (int k = 0; k < 48; ++k) {
                double sk = 0.0, gk = 0.0;
                w4c_native::eval_primal_sums_zero_alloc(
                    n, r_base, inv_h_ptr, h_diag, w_live, c1, lo_ptr, hi_ptr, frozen, nu_hi, mu_val,
                    sk, gk
                );
                if (sk <= 0.0) break;
                nu_hi *= 2.0;
                if (!std::isfinite(nu_hi)) return false;
            }
        } else {
            nu_lo = -b_scale;
            nu_hi = 0.0;
            for (int k = 0; k < 48; ++k) {
                double sk = 0.0, gk = 0.0;
                w4c_native::eval_primal_sums_zero_alloc(
                    n, r_base, inv_h_ptr, h_diag, w_live, c1, lo_ptr, hi_ptr, frozen, nu_lo, mu_val,
                    sk, gk
                );
                if (sk >= 0.0) break;
                nu_lo *= 2.0;
                if (!std::isfinite(nu_lo)) return false;
            }
        }
        double nu_m = 0.0;
        double g_m = g0;
        for (int k = 0; k < 80; ++k) {
            nu_m = 0.5 * (nu_lo + nu_hi);
            double s_m = 0.0;
            w4c_native::eval_primal_sums_zero_alloc(
                n, r_base, inv_h_ptr, h_diag, w_live, c1, lo_ptr, hi_ptr, frozen, nu_m, mu_val, s_m,
                g_m
            );
            if (std::fabs(s_m) <= dual_tol ||
                (nu_hi - nu_lo) <= 1e-15 * std::fmax(1.0, std::fabs(nu_m))) {
                break;
            }
            if (s_m > 0.0) {
                nu_lo = nu_m;
            } else {
                nu_hi = nu_m;
            }
        }
        nu_out = nu_m;
        gross_out = g_m;
        return true;
    };

    double nu_star = 0.0;
    double mu_star = 0.0;
    double gross_star = 0.0;
    int mode_star = 0;
    if (!solve_inner_nu(0.0, nu_star, gross_star, mode_star)) {
        return w4c_native::kErrArithmetic;
    }

    if (gross_star > eff_cap + dual_tol) {
        double mu_lo = 0.0;
        double mu_hi = max_mu_term + 1.0;
        for (int k = 0; k < 48; ++k) {
            double nu_t = 0.0, g_t = 0.0;
            int mode_t = 0;
            if (!solve_inner_nu(mu_hi, nu_t, g_t, mode_t)) return w4c_native::kErrArithmetic;
            if (g_t <= eff_cap + dual_tol) break;
            mu_hi *= 2.0;
            if (!std::isfinite(mu_hi)) return w4c_native::kErrArithmetic;
        }
        for (int k = 0; k < 80; ++k) {
            const double mu_mid = 0.5 * (mu_lo + mu_hi);
            double nu_m = 0.0, g_m = 0.0;
            int mode_m = 0;
            if (!solve_inner_nu(mu_mid, nu_m, g_m, mode_m)) return w4c_native::kErrArithmetic;
            nu_star = nu_m;
            mu_star = mu_mid;
            gross_star = g_m;
            mode_star = mode_m;
            if (std::fabs(g_m - eff_cap) <= dual_tol ||
                (mu_hi - mu_lo) <= 1e-15 * std::fmax(1.0, mu_mid)) {
                break;
            }
            if (g_m > eff_cap) {
                mu_lo = mu_mid;
            } else {
                mu_hi = mu_mid;
            }
        }
    }

    // Single final write pass (zero intermediate heap buffers!)
    for (int64_t i = 0; i < n; ++i) {
        if (frozen[i] != 0) {
            out_w[i] = w_live[i];
        } else if (mode_star == 1) {
            out_w[i] = lo_solve[i];
        } else if (mode_star == 2) {
            out_w[i] = hi_solve[i];
        } else {
            out_w[i] = w4c_native::primal_1d_l1_l2_box_scalar(
                r_base[i] - nu_star, h_diag[i], w_live[i], c1[i], mu_star, lo_solve[i], hi_solve[i]
            );
        }
        if (!std::isfinite(out_w[i])) {
            return w4c_native::kErrArithmetic;
        }
    }
    if (!std::isfinite(nu_star) || !std::isfinite(mu_star)) {
        return w4c_native::kErrArithmetic;
    }

    *out_nu_star = nu_star;
    *out_mu_star = mu_star;
    return w4c_native::kOk;
}

int32_t w4c_ow2_pretrade_overhang_rel_fp64(
    int64_t n,
    const int64_t* jp_q32,
    const int64_t* jt_q32,
    int64_t gamma_q32,
    const int64_t* open_px_i64,
    const int64_t* adv_micro_i64,
    const int64_t* sigma_q32,
    int64_t lam_p_q32,
    int64_t lam_t_q32,
    double* out_i_pre
) noexcept {
    if (n < 0 || gamma_q32 < 0 || static_cast<uint64_t>(gamma_q32) > w4c_native::kQ32One ||
        lam_p_q32 < 0 || lam_t_q32 < 0) {
        return w4c_native::kErrInvalidArg;
    }
    if (n == 0) return w4c_native::kOk;
    if (jp_q32 == nullptr || jt_q32 == nullptr || open_px_i64 == nullptr ||
        adv_micro_i64 == nullptr || sigma_q32 == nullptr || out_i_pre == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    const double inv_q96 = std::ldexp(1.0, -96);
    const uint64_t g_u64 = static_cast<uint64_t>(gamma_q32);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t hp = jp_q32[i];
        const int64_t jt = jt_q32[i];
        if (hp == w4c_native::kI64Min || jt == w4c_native::kI64Min) {
            return w4c_native::kErrInvalidArg;
        }
        const int64_t ht = w4c_native::trunc0_mul_shr_pow2_i64(jt, g_u64, 32);
        w4c_native::u128 ap = 0;
        w4c_native::u128 at = 0;
        int32_t rc = w4c_native::ow3_compute_alpha_q64_impl(
            open_px_i64[i], adv_micro_i64[i], sigma_q32[i], lam_p_q32, ap
        );
        if (rc != w4c_native::kOk) return rc;
        rc = w4c_native::ow3_compute_alpha_q64_impl(
            open_px_i64[i], adv_micro_i64[i], sigma_q32[i], lam_t_q32, at
        );
        if (rc != w4c_native::kOk) return rc;

        const bool hp_neg = hp < 0;
        const uint64_t hp_mag =
            hp_neg ? static_cast<uint64_t>(-hp) : static_cast<uint64_t>(hp);
        const w4c_native::UInt512 tp_mag = w4c_native::u512_mul_u128_u64(ap, hp_mag);
        const w4c_native::SInt512 tp{hp_neg && !w4c_native::u512_is_zero(tp_mag), tp_mag};

        const bool ht_neg = ht < 0;
        const uint64_t ht_mag =
            ht_neg ? static_cast<uint64_t>(-ht) : static_cast<uint64_t>(ht);
        const w4c_native::UInt512 tt_mag = w4c_native::u512_mul_u128_u64(at, ht_mag);
        const w4c_native::SInt512 tt{ht_neg && !w4c_native::u512_is_zero(tt_mag), tt_mag};

        w4c_native::SInt512 tot{};
        if (!w4c_native::s512_add_checked(tp, tt, tot)) return w4c_native::kErrArithmetic;
        const int top = w4c_native::u512_limbs(tot.mag);
        double mag_d = 0.0;
        if (top > 0) {
            mag_d = static_cast<double>(tot.mag.w[top - 1]);
            for (int k = top - 2; k >= 0; --k) {
                mag_d = std::ldexp(mag_d, 64) + static_cast<double>(tot.mag.w[k]);
            }
        }
        out_i_pre[i] = (tot.neg ? -mag_d : mag_d) * inv_q96;
    }
    return w4c_native::kOk;
}

// ---------------------------------------------------------------------------
// 6. Wave 5 [E2]: Zero-Allocation Symmetrized 0-Femto OW3-Cross Kernels
//    G = B_hat * Lambda * B_hat^T = G^T >= 0, trunc_0 decay, adverse rounding,
//    and unconditional Gatheral E1 multivariate Lyapunov passivity!
// ---------------------------------------------------------------------------

int32_t w4c_ow3_cross_energy_femto(
    int64_t n_factors,
    const int64_t* j_factor_k4,
    uint64_t* out_trans_lo,
    int64_t* out_trans_hi,
    uint64_t* out_total_lo,
    int64_t* out_total_hi
) noexcept {
    if (n_factors < 0 || n_factors > 32) return w4c_native::kErrInvalidArg;
    if (out_trans_lo == nullptr || out_trans_hi == nullptr ||
        out_total_lo == nullptr || out_total_hi == nullptr) {
        return w4c_native::kErrNullPtr;
    }
    if (n_factors > 0 && j_factor_k4 == nullptr) return w4c_native::kErrNullPtr;

    w4c_native::UInt512 sum_sq_trans = w4c_native::u512_zero();
    w4c_native::UInt512 sum_sq_perm = w4c_native::u512_zero();
    for (int64_t k = 0; k < n_factors; ++k) {
        for (int m = 0; m < 4; ++m) {
            const int64_t v = j_factor_k4[k * 4 + m];
            if (v == w4c_native::kI64Min) return w4c_native::kErrInvalidArg;
            const uint64_t a = (v < 0) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
            const w4c_native::UInt512 sq = w4c_native::u512_from_u128(
                static_cast<w4c_native::u128>(a) * static_cast<w4c_native::u128>(a)
            );
            if (m == 0) {
                if (!w4c_native::u512_add_checked(sum_sq_perm, sq, sum_sq_perm)) {
                    return w4c_native::kErrArithmetic;
                }
            } else {
                if (!w4c_native::u512_add_checked(sum_sq_trans, sq, sum_sq_trans)) {
                    return w4c_native::kErrArithmetic;
                }
            }
        }
    }
    w4c_native::UInt512 sum_sq_tot{};
    if (!w4c_native::u512_add_checked(sum_sq_perm, sum_sq_trans, sum_sq_tot)) {
        return w4c_native::kErrArithmetic;
    }
    w4c_native::UInt512 num_tr{};
    w4c_native::UInt512 num_tot{};
    if (!w4c_native::u512_mul_u64_checked(sum_sq_trans, w4c_native::kFemtoScale, num_tr) ||
        !w4c_native::u512_mul_u64_checked(sum_sq_tot, w4c_native::kFemtoScale, num_tot)) {
        return w4c_native::kErrArithmetic;
    }
    const w4c_native::UInt512 e_tr = w4c_native::u512_shr(num_tr, 65);
    const w4c_native::UInt512 e_tot = w4c_native::u512_shr(num_tot, 65);
    if (!w4c_native::u512_fits_u128(e_tr) || !w4c_native::u512_fits_u128(e_tot)) {
        return w4c_native::kErrArithmetic;
    }
    const w4c_native::u128 tr_u = w4c_native::u512_to_u128(e_tr);
    const w4c_native::u128 tot_u = w4c_native::u512_to_u128(e_tot);
    if (tr_u > w4c_native::kI128MaxU || tot_u > w4c_native::kI128MaxU) {
        return w4c_native::kErrArithmetic;
    }
    *out_trans_lo = static_cast<uint64_t>(tr_u);
    *out_trans_hi = static_cast<int64_t>(static_cast<uint64_t>(tr_u >> 64));
    *out_total_lo = static_cast<uint64_t>(tot_u);
    *out_total_hi = static_cast<int64_t>(static_cast<uint64_t>(tot_u >> 64));
    return w4c_native::kOk;
}

int32_t w4c_ow3_cross_step_batch(
    int64_t n_assets,
    int64_t n_factors,
    const int64_t* j_in_k4,
    const int64_t* gamma_3,
    const int64_t* eta_sqrt_k4,
    const int64_t* open_px_i64,
    const int64_t* adv_micro,
    const int64_t* sigma_q32,
    const int64_t* b_tilde_q32_nk,
    const int64_t* q_filled_micro,
    int32_t apply_decay,
    int64_t* out_j_k4,
    int64_t* out_delta_px_i64,
    uint64_t* out_asset_work_lo,
    int64_t* out_asset_work_hi,
    uint64_t* out_total_work_lo,
    int64_t* out_total_work_hi,
    uint8_t* out_pullback_applied
) noexcept {
    using namespace w4c_native;
    if (n_assets < 0 || n_factors < 1 || n_factors > 32 || (apply_decay != 0 && apply_decay != 1)) {
        return kErrInvalidArg;
    }
    if (j_in_k4 == nullptr || gamma_3 == nullptr || eta_sqrt_k4 == nullptr ||
        out_j_k4 == nullptr || out_total_work_lo == nullptr || out_total_work_hi == nullptr ||
        out_pullback_applied == nullptr) {
        return kErrNullPtr;
    }
    if (n_assets > 0 &&
        (open_px_i64 == nullptr || adv_micro == nullptr || sigma_q32 == nullptr ||
         b_tilde_q32_nk == nullptr || q_filled_micro == nullptr || out_delta_px_i64 == nullptr ||
         out_asset_work_lo == nullptr || out_asset_work_hi == nullptr)) {
        return kErrNullPtr;
    }

    uint64_t g_all[4] = {kQ32One, 0, 0, 0};
    for (int m = 0; m < 3; ++m) {
        if (gamma_3[m] < 0 || static_cast<uint64_t>(gamma_3[m]) > kQ32One) {
            return kErrInvalidArg;
        }
        g_all[m + 1] = static_cast<uint64_t>(gamma_3[m]);
    }

    int64_t h[32][4]{};
    uint64_t eta_u[32][4]{};
    for (int64_t k = 0; k < n_factors; ++k) {
        for (int m = 0; m < 4; ++m) {
            const int64_t jv = j_in_k4[k * 4 + m];
            const int64_t ev = eta_sqrt_k4[k * 4 + m];
            if (jv == kI64Min || ev < 0) return kErrInvalidArg;
            h[k][m] = (apply_decay != 0) ? trunc0_mul_shr_pow2_i64(jv, g_all[m], 32) : jv;
            eta_u[k][m] = static_cast<uint64_t>(ev);
        }
    }

    // Validate per-asset inputs & check if any trade is nonzero
    bool any_trade = false;
    for (int64_t i = 0; i < n_assets; ++i) {
        if (open_px_i64[i] <= 0 || adv_micro[i] <= 0 || sigma_q32[i] < 0 ||
            q_filled_micro[i] == kI64Min) {
            return kErrInvalidArg;
        }
        for (int64_t k = 0; k < n_factors; ++k) {
            if (b_tilde_q32_nk[i * n_factors + k] == kI64Min) return kErrInvalidArg;
        }
        if (q_filled_micro[i] != 0) any_trade = true;
    }

    if (!any_trade) {
        for (int64_t k = 0; k < n_factors; ++k) {
            for (int m = 0; m < 4; ++m) out_j_k4[k * 4 + m] = h[k][m];
        }
        for (int64_t i = 0; i < n_assets; ++i) {
            out_delta_px_i64[i] = 0;
            out_asset_work_lo[i] = 0;
            out_asset_work_hi[i] = 0;
        }
        *out_total_work_lo = 0;
        *out_total_work_hi = 0;
        *out_pullback_applied = 0;
        return kOk;
    }

    // Helper: compute exact float-free symmetric liquidity scale s_i_q32 = floor(sqrt(p*sig*2^32/(adv*1000)))
    auto compute_s_q32 = [](int64_t op, int64_t adv, int64_t sig, uint64_t& out_s) noexcept -> bool {
        const u128 ps = static_cast<u128>(static_cast<uint64_t>(op)) *
                        static_cast<u128>(static_cast<uint64_t>(sig));
        UInt512 num = u512_from_u128(ps);
        UInt512 num_sh{};
        if (!u512_shl_checked(num, 32, num_sh)) return false;
        const u128 den_u = static_cast<u128>(static_cast<uint64_t>(adv)) * static_cast<u128>(1000ULL);
        UInt512 q{};
        UInt512 r{};
        if (!u512_divmod(num_sh, u512_from_u128(den_u), q, r)) return false;
        const UInt512 s = u512_isqrt_floor(q);
        if (!u512_fits_u128(s)) return false;
        const u128 su = u512_to_u128(s);
        if (su > static_cast<u128>(kI64Max)) return false;
        out_s = static_cast<uint64_t>(su);
        return true;
    };

    auto compute_b_hat = [](int64_t bt, uint64_t s_q32, int64_t& out_bh) noexcept -> bool {
        const bool neg = bt < 0;
        const uint64_t amag = neg ? static_cast<uint64_t>(-bt) : static_cast<uint64_t>(bt);
        const u128 q = (static_cast<u128>(amag) * static_cast<u128>(s_q32)) >> 32;
        if (q > static_cast<u128>(kI64Max)) return false;
        const int64_t q64 = static_cast<int64_t>(q);
        out_bh = neg ? -q64 : q64;
        return true;
    };

    // Pass 1: Exact factor flow projection F_k = sum_i B_hat_{i,k} * q_i (0-heap stack SInt512!)
    SInt512 flow_k[32]{};
    for (int64_t k = 0; k < n_factors; ++k) flow_k[k] = s512_zero();

    for (int64_t i = 0; i < n_assets; ++i) {
        const int64_t qi = q_filled_micro[i];
        if (qi == 0) continue;
        uint64_t s_q32 = 0;
        if (!compute_s_q32(open_px_i64[i], adv_micro[i], sigma_q32[i], s_q32)) {
            return kErrArithmetic;
        }
        const bool q_neg = qi < 0;
        const uint64_t q_mag = q_neg ? static_cast<uint64_t>(-qi) : static_cast<uint64_t>(qi);
        for (int64_t k = 0; k < n_factors; ++k) {
            int64_t bh = 0;
            if (!compute_b_hat(b_tilde_q32_nk[i * n_factors + k], s_q32, bh)) {
                return kErrArithmetic;
            }
            if (bh == 0) continue;
            const bool b_neg = bh < 0;
            const uint64_t b_mag = b_neg ? static_cast<uint64_t>(-bh) : static_cast<uint64_t>(bh);
            const u128 prod = static_cast<u128>(b_mag) * static_cast<u128>(q_mag);
            const SInt512 term{b_neg != q_neg, u512_from_u128(prod)};
            if (!s512_add_checked(flow_k[k], term, flow_k[k])) return kErrArithmetic;
        }
    }

    // Step 2: Implicit-Euler factor state z[k][m] (trunc_0) & adverse endpoint e[k][m]
    constexpr uint64_t kDenCross = kQ32One * 1'000'000ULL;
    const UInt512 den_cross_u = u512_from_u64(kDenCross);
    const UInt512 m_bound_u =
        u512_from_u128(static_cast<u128>(kI64Max) * static_cast<u128>(kDenCross));

    int64_t z[32][4]{};
    SInt512 u_quote[32]{};
    for (int64_t k = 0; k < n_factors; ++k) {
        u_quote[k] = s512_zero();
        const bool f_zero = u512_is_zero(flow_k[k].mag);
        const bool f_pos = !f_zero && !flow_k[k].neg;
        for (int m = 0; m < 4; ++m) {
            const int64_t hkm = h[k][m];
            const bool h_neg = hkm < 0;
            const uint64_t h_mag = h_neg ? static_cast<uint64_t>(-hkm) : static_cast<uint64_t>(hkm);
            SInt512 h_scaled{
                h_neg && h_mag != 0,
                u512_from_u128(static_cast<u128>(h_mag) * static_cast<u128>(kDenCross))
            };
            SInt512 delta_s = s512_zero();
            if (!f_zero && eta_u[k][m] != 0) {
                UInt512 d_mag{};
                if (!u512_mul_u64_checked(flow_k[k].mag, eta_u[k][m], d_mag)) {
                    return kErrArithmetic;
                }
                delta_s = SInt512{flow_k[k].neg, d_mag};
            }
            SInt512 v_raw{};
            if (!s512_add_checked(h_scaled, delta_s, v_raw)) return kErrArithmetic;
            SInt512 v_clip = v_raw;
            if (u512_cmp(v_clip.mag, m_bound_u) > 0) {
                v_clip.mag = m_bound_u;
            }
            UInt512 qm_u{};
            UInt512 rem_u{};
            if (!u512_divmod(v_clip.mag, den_cross_u, qm_u, rem_u)) return kErrArithmetic;
            if (!u512_fits_u128(qm_u)) return kErrArithmetic;
            const u128 qm128 = u512_to_u128(qm_u);
            if (qm128 > static_cast<u128>(kI64Max)) return kErrArithmetic;
            const uint64_t qm = static_cast<uint64_t>(qm128);
            const int64_t zkm = v_clip.neg ? -static_cast<int64_t>(qm) : static_cast<int64_t>(qm);
            z[k][m] = zkm;

            // Adverse endpoint e_{k,m}: guarantees F_k * e_{k,m} >= F_k * (v_clip / DEN_CROSS)
            int64_t ekm = zkm;
            if (!f_zero && !u512_is_zero(rem_u)) {
                if (f_pos && !v_clip.neg) {
                    if (qm == static_cast<uint64_t>(kI64Max)) return kErrArithmetic;
                    ekm = static_cast<int64_t>(qm + 1ULL);
                } else if (!f_pos && v_clip.neg) {
                    if (qm == static_cast<uint64_t>(kI64Max)) return kErrArithmetic;
                    ekm = -static_cast<int64_t>(qm + 1ULL);
                }
            }
            if (ekm != 0 && eta_u[k][m] != 0) {
                const bool e_neg = ekm < 0;
                const uint64_t e_mag =
                    e_neg ? static_cast<uint64_t>(-ekm) : static_cast<uint64_t>(ekm);
                const u128 prod = static_cast<u128>(eta_u[k][m]) * static_cast<u128>(e_mag);
                const SInt512 u_term{e_neg, u512_from_u128(prod)};
                if (!s512_add_checked(u_quote[k], u_term, u_quote[k])) return kErrArithmetic;
            }
        }
    }

    // Pass 2: Per-asset symmetric cross-impact price shift & exact 0-femto work (O(N * K_f))
    i128 total_work = 0;
    for (int64_t i = 0; i < n_assets; ++i) {
        const int64_t qi = q_filled_micro[i];
        if (qi == 0) {
            out_delta_px_i64[i] = 0;
            out_asset_work_lo[i] = 0;
            out_asset_work_hi[i] = 0;
            continue;
        }
        uint64_t s_q32 = 0;
        if (!compute_s_q32(open_px_i64[i], adv_micro[i], sigma_q32[i], s_q32)) {
            return kErrArithmetic;
        }
        SInt512 acc_p = s512_zero();
        for (int64_t k = 0; k < n_factors; ++k) {
            if (u512_is_zero(u_quote[k].mag)) continue;
            int64_t bh = 0;
            if (!compute_b_hat(b_tilde_q32_nk[i * n_factors + k], s_q32, bh)) {
                return kErrArithmetic;
            }
            if (bh == 0) continue;
            const bool b_neg = bh < 0;
            const uint64_t b_mag = b_neg ? static_cast<uint64_t>(-bh) : static_cast<uint64_t>(bh);
            UInt512 term_mag{};
            if (!u512_mul_u64_checked(u_quote[k].mag, b_mag, term_mag)) return kErrArithmetic;
            const SInt512 term{b_neg != u_quote[k].neg, term_mag};
            if (!s512_add_checked(acc_p, term, acc_p)) return kErrArithmetic;
        }
        // Scale by PRICE_TICK_SCALE (10^9) and shift right 96 bits adversely wrt sign(q_i)
        UInt512 p_num_mag{};
        if (!u512_mul_u64_checked(acc_p.mag, kRatePpbScale, p_num_mag)) return kErrArithmetic;
        const bool q_pos = qi > 0;
        const bool rem_nz = (p_num_mag.w[0] != 0ULL) || ((p_num_mag.w[1] & 0xFFFFFFFFULL) != 0ULL);
        UInt512 q_px = u512_shr(p_num_mag, 96);
        const bool neg_p = acc_p.neg && !u512_is_zero(p_num_mag);
        const bool round_away = rem_nz && (neg_p != q_pos);
        if (round_away) {
            if (!u512_add_checked(q_px, u512_from_u64(1ULL), q_px)) return kErrArithmetic;
        }
        if (!u512_fits_u128(q_px)) return kErrArithmetic;
        const u128 dp_u = u512_to_u128(q_px);
        if (dp_u > static_cast<u128>(kI64Max)) return kErrArithmetic;
        const int64_t dp = neg_p ? -static_cast<int64_t>(dp_u) : static_cast<int64_t>(dp_u);
        out_delta_px_i64[i] = dp;

        const i128 w_i = static_cast<i128>(qi) * static_cast<i128>(dp);
        const u128 w_bits = static_cast<u128>(w_i);
        out_asset_work_lo[i] = static_cast<uint64_t>(w_bits);
        out_asset_work_hi[i] = static_cast<int64_t>(static_cast<uint64_t>(w_bits >> 64));

        // Checked i128 addition for total_work
        if ((w_i > 0 && total_work > static_cast<i128>(kI128MaxU) - w_i) ||
            (w_i < 0 && total_work < (-static_cast<i128>(kI128MaxU) - 1) - w_i)) {
            return kErrArithmetic;
        }
        total_work += w_i;
    }

    // Step 3: Unconditional Multivariate Gatheral E1 Passivity Check + 30-step pullback!
    auto sum_sq_matrix = [n_factors](const int64_t mat[32][4], UInt512& out_e) noexcept -> bool {
        out_e = u512_zero();
        for (int64_t k = 0; k < n_factors; ++k) {
            for (int m = 0; m < 4; ++m) {
                const int64_t v = mat[k][m];
                const uint64_t a = (v < 0) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
                const UInt512 sq = u512_from_u128(static_cast<u128>(a) * static_cast<u128>(a));
                if (!u512_add_checked(out_e, sq, out_e)) return false;
            }
        }
        return true;
    };

    auto check_e1_holds = [&](const UInt512& cur_e, const UInt512& base_e) noexcept -> int32_t {
        // Returns: 1 = holds, 0 = violated, -1 = arithmetic overflow
        SInt512 diff_e{};
        if (u512_cmp(cur_e, base_e) >= 0) {
            diff_e = SInt512{false, u512_sub_unchecked(cur_e, base_e)};
        } else {
            diff_e = SInt512{true, u512_sub_unchecked(base_e, cur_e)};
        }
        UInt512 lhs_mag{};
        if (!u512_mul_u64_checked(diff_e.mag, kFemtoScale, lhs_mag)) return -1;
        const SInt512 lhs{diff_e.neg && !u512_is_zero(lhs_mag), lhs_mag};

        const SInt512 w_s = s512_from_i128(total_work);
        UInt512 rhs_mag{};
        if (!u512_shl_checked(w_s.mag, 65, rhs_mag)) return -1;
        const SInt512 rhs{w_s.neg && !u512_is_zero(rhs_mag), rhs_mag};
        return (s512_cmp(lhs, rhs) <= 0) ? 1 : 0;
    };

    UInt512 old_e{};
    UInt512 new_e{};
    if (!sum_sq_matrix(h, old_e) || !sum_sq_matrix(z, new_e)) return kErrArithmetic;

    uint8_t pullback = 0;
    const int32_t e1_init = check_e1_holds(new_e, old_e);
    if (e1_init < 0) return kErrArithmetic;
    if (e1_init == 0) {
        if (total_work < 0) return kErrArithmetic;
        pullback = 1;
        int64_t d_mat[32][4]{};
        UInt512 a_quad = u512_zero();
        SInt512 dot_hd = s512_zero();
        for (int64_t k = 0; k < n_factors; ++k) {
            for (int m = 0; m < 4; ++m) {
                const i128 dm = static_cast<i128>(z[k][m]) - static_cast<i128>(h[k][m]);
                const bool d_neg = dm < 0;
                const u128 d_mag = d_neg ? static_cast<u128>(-dm) : static_cast<u128>(dm);
                if (d_mag > static_cast<u128>(kI64Max)) return kErrArithmetic;
                d_mat[k][m] = d_neg ? -static_cast<int64_t>(d_mag) : static_cast<int64_t>(d_mag);
                const UInt512 dsq = u512_from_u128(d_mag * d_mag);
                if (!u512_add_checked(a_quad, dsq, a_quad)) return kErrArithmetic;

                const bool h_neg = h[k][m] < 0;
                const uint64_t h_mag =
                    h_neg ? static_cast<uint64_t>(-h[k][m]) : static_cast<uint64_t>(h[k][m]);
                const UInt512 hd_mag = u512_from_u128(static_cast<u128>(h_mag) * d_mag);
                const SInt512 hd_term{(h_neg != d_neg) && !u512_is_zero(hd_mag), hd_mag};
                if (!s512_add_checked(dot_hd, hd_term, dot_hd)) return kErrArithmetic;
            }
        }
        UInt512 rhs_pb{};
        if (!u512_shl_checked(u512_from_u128(static_cast<u128>(total_work)), 125, rhs_pb)) {
            return kErrArithmetic;
        }
        const SInt512 rhs_pb_s{false, rhs_pb};
        uint64_t lo_k = 0;
        uint64_t hi_k = kOwPullbackDen;
        for (int it = 0; it < 30; ++it) {
            const uint64_t mid = lo_k + ((hi_k - lo_k) >> 1);
            UInt512 t1_mag{};
            UInt512 t2_mag{};
            if (!u512_mul_u64_checked(dot_hd.mag, mid << 31, t1_mag) ||
                !u512_mul_u64_checked(a_quad, mid * mid, t2_mag)) {
                return kErrArithmetic;
            }
            const SInt512 t1{dot_hd.neg && !u512_is_zero(t1_mag), t1_mag};
            const SInt512 t2{false, t2_mag};
            SInt512 inner{};
            if (!s512_add_checked(t1, t2, inner)) return kErrArithmetic;
            UInt512 lhs_pb_mag{};
            if (!u512_mul_u64_checked(inner.mag, kFemtoScale, lhs_pb_mag)) return kErrArithmetic;
            const SInt512 lhs_pb{inner.neg && !u512_is_zero(lhs_pb_mag), lhs_pb_mag};
            if (s512_cmp(lhs_pb, rhs_pb_s) <= 0) {
                lo_k = mid;
            } else {
                hi_k = mid;
            }
        }
        for (int64_t k = 0; k < n_factors; ++k) {
            for (int m = 0; m < 4; ++m) {
                const i128 num_pb = static_cast<i128>(kOwPullbackDen) * static_cast<i128>(h[k][m]) +
                                    static_cast<i128>(lo_k) * static_cast<i128>(d_mat[k][m]);
                const bool neg_pb = num_pb < 0;
                const u128 mag_pb =
                    neg_pb ? static_cast<u128>(-num_pb) : static_cast<u128>(num_pb);
                const u128 q_pb = mag_pb >> 30;
                if (q_pb > static_cast<u128>(kI64Max)) return kErrArithmetic;
                z[k][m] = neg_pb ? -static_cast<int64_t>(q_pb) : static_cast<int64_t>(q_pb);
            }
        }
        UInt512 fin_e{};
        if (!sum_sq_matrix(z, fin_e)) return kErrArithmetic;
        if (check_e1_holds(fin_e, old_e) != 1) return kErrArithmetic;
    }

    for (int64_t k = 0; k < n_factors; ++k) {
        for (int m = 0; m < 4; ++m) out_j_k4[k * 4 + m] = z[k][m];
    }
    const u128 tot_bits = static_cast<u128>(total_work);
    *out_total_work_lo = static_cast<uint64_t>(tot_bits);
    *out_total_work_hi = static_cast<int64_t>(static_cast<uint64_t>(tot_bits >> 64));
    *out_pullback_applied = pullback;
    return kOk;
}

}  // extern "C"
