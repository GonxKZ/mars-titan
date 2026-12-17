// MARS-TITAN V15 — Wave 4 Pillar A: C++20 `0-Femto` Market Simulator Upgrade (Locks 1–4)
// Compiles cleanly under `-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
// and `-fsanitize=address,undefined -fno-sanitize-recover=all`.

#include "wave4_v15_sim_upgrade.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace mars_titan::v15::wave4 {
namespace {

constexpr int64_t W4_MIN_VALID_SESSION_ID = -16071LL;  // 1926-01-01 inclusive (DS1 floor)
constexpr int64_t W4_SSR_UNSET_SESSION_ID = std::numeric_limits<int64_t>::min();

// ---------------------------------------------------------------------------
// Checked Multi-Precision Helpers (UInt256 / SInt256 / UInt512)
// ---------------------------------------------------------------------------

inline bool checked_add_u128(u128 a, u128 b, u128 &out) noexcept {
    if (b > U128_MAX - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline UInt256 mul_u128_u128_to_u256(u128 a, u128 b) noexcept {
    const uint64_t a0 = static_cast<uint64_t>(a);
    const uint64_t a1 = static_cast<uint64_t>(a >> 64U);
    const uint64_t b0 = static_cast<uint64_t>(b);
    const uint64_t b1 = static_cast<uint64_t>(b >> 64U);

    const u128 p00 = static_cast<u128>(a0) * static_cast<u128>(b0);
    const u128 p01 = static_cast<u128>(a0) * static_cast<u128>(b1);
    const u128 p10 = static_cast<u128>(a1) * static_cast<u128>(b0);
    const u128 p11 = static_cast<u128>(a1) * static_cast<u128>(b1);

    const u128 mid1 = (p00 >> 64U) + static_cast<uint64_t>(p01) + static_cast<uint64_t>(p10);
    const u128 mid2 = (mid1 >> 64U) + (p01 >> 64U) + (p10 >> 64U) + static_cast<uint64_t>(p11);
    const u128 hi = (mid2 >> 64U) + (p11 >> 64U);

    return UInt256{{static_cast<uint64_t>(p00), static_cast<uint64_t>(mid1),
                    static_cast<uint64_t>(mid2), static_cast<uint64_t>(hi)}};
}

inline bool mul_u256_u64_checked(const UInt256 &a, uint64_t b, UInt256 &out) noexcept {
    UInt256 res = UInt256::zero();
    u128 carry = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const u128 prod = static_cast<u128>(a.w[i]) * static_cast<u128>(b) + carry;
        res.w[i] = static_cast<uint64_t>(prod);
        carry = prod >> 64U;
    }
    if (carry != 0) {
        return false;
    }
    out = res;
    return true;
}

inline bool add_u256_checked(const UInt256 &a, const UInt256 &b, UInt256 &out) noexcept {
    UInt256 res = UInt256::zero();
    u128 carry = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const u128 s = static_cast<u128>(a.w[i]) + static_cast<u128>(b.w[i]) + carry;
        res.w[i] = static_cast<uint64_t>(s);
        carry = s >> 64U;
    }
    if (carry != 0) {
        return false;
    }
    out = res;
    return true;
}

inline bool sub_u256_checked(const UInt256 &a, const UInt256 &b, UInt256 &out) noexcept {
    if (UInt256::cmp(a, b) < 0) {
        return false;
    }
    out = UInt256::sub(a, b);
    return true;
}

inline bool add_s256_checked(const SInt256 &a, const SInt256 &b, SInt256 &out) noexcept {
    if (a.neg == b.neg) {
        UInt256 s = UInt256::zero();
        if (!add_u256_checked(a.mag, b.mag, s)) {
            return false;
        }
        out = SInt256{a.neg, s};
        out.normalize();
        return true;
    }
    const int c = UInt256::cmp(a.mag, b.mag);
    if (c == 0) {
        out = SInt256::zero();
    } else if (c > 0) {
        out = SInt256{a.neg, UInt256::sub(a.mag, b.mag)};
    } else {
        out = SInt256{b.neg, UInt256::sub(b.mag, a.mag)};
    }
    out.normalize();
    return true;
}

inline bool sub_s256_checked(const SInt256 &a, const SInt256 &b, SInt256 &out) noexcept {
    SInt256 neg_b{!b.neg, b.mag};
    neg_b.normalize();
    return add_s256_checked(a, neg_b, out);
}

inline bool le_s256(const SInt256 &a, const SInt256 &b) noexcept {
    if (a.neg != b.neg) {
        return a.neg;
    }
    const int c = UInt256::cmp(a.mag, b.mag);
    return a.neg ? (c >= 0) : (c <= 0);
}

inline bool lt_s256(const SInt256 &a, const SInt256 &b) noexcept { return !le_s256(b, a); }

inline bool s256_to_i128_checked(const SInt256 &x, i128 &out) noexcept {
    if (!x.mag.fits_u128()) {
        return false;
    }
    const u128 m = x.mag.low_u128();
    if (!x.neg) {
        if (m > static_cast<u128>(I128_MAX)) {
            return false;
        }
        out = static_cast<i128>(m);
        return true;
    }
    const u128 lim = static_cast<u128>(I128_MAX) + u128{1};
    if (m > lim) {
        return false;
    }
    if (m == lim) {
        out = I128_MIN;
    } else {
        out = -static_cast<i128>(m);
    }
    return true;
}

inline SInt256 clip_s256(const SInt256 &x, const UInt256 &bound, bool &clipped) noexcept {
    if (UInt256::cmp(x.mag, bound) > 0) {
        clipped = true;
        return SInt256{x.neg, bound};
    }
    return x;
}

inline bool adverse_shr96_s256_to_s256(const SInt256 &x, bool q_positive, SInt256 &out) noexcept {
    const bool rem_nz = (x.mag.w[0] != 0ULL) || ((x.mag.w[1] & 0xFFFFFFFFULL) != 0ULL);
    UInt256 q = UInt256::zero();
    q.w[0] = (x.mag.w[1] >> 32U) | (x.mag.w[2] << 32U);
    q.w[1] = (x.mag.w[2] >> 32U) | (x.mag.w[3] << 32U);
    q.w[2] = (x.mag.w[3] >> 32U);
    q.w[3] = 0ULL;
    const bool round_away = rem_nz && (x.neg != q_positive);
    if (round_away) {
        if (!add_u256_checked(q, UInt256::from_u64(1ULL), q)) {
            return false;
        }
    }
    out = SInt256{x.neg, q};
    out.normalize();
    return true;
}

// Exact UInt256 * UInt256 -> UInt512 (overflow-free for telescoping 3/2 work!)
inline UInt512 mul_u256_u256_to_u512(const UInt256 &a, const UInt256 &b) noexcept {
    UInt512 res = UInt512::zero();
    for (std::size_t i = 0; i < 4; ++i) {
        u128 carry = 0;
        for (std::size_t j = 0; j < 4; ++j) {
            const u128 cur = static_cast<u128>(res.w[i + j]) +
                             static_cast<u128>(a.w[i]) * static_cast<u128>(b.w[j]) + carry;
            res.w[i + j] = static_cast<uint64_t>(cur);
            carry = cur >> 64U;
        }
        res.w[i + 4] = static_cast<uint64_t>(carry);
    }
    return res;
}

// Exact bit-by-bit UInt512 / u128 -> (UInt512 q, u128 rem) (clean, branch-safe, 0 UB!)
inline bool divmod_u512_u128(const UInt512 &num, u128 den, UInt512 &q_out, u128 &rem_out) noexcept {
    if (den == 0) {
        return false;
    }
    q_out = UInt512::zero();
    // Maintain 129-bit remainder as (rem_hi_bit, rem_lo) to handle den up to U128_MAX cleanly!
    u128 rem = 0;
    bool rem_hi = false;
    for (int bit = 511; bit >= 0; --bit) {
        const std::size_t wi = static_cast<std::size_t>(bit >> 6);
        const unsigned bi = static_cast<unsigned>(bit & 63);
        const u128 in_bit = static_cast<u128>((num.w[wi] >> bi) & 1ULL);
        rem_hi = (rem >> 127U) != 0;
        rem = (rem << 1U) | in_bit;
        if (rem_hi || rem >= den) {
            rem -= den;
            rem_hi = false;
            q_out.w[wi] |= (1ULL << bi);
        }
    }
    rem_out = rem;
    return true;
}

inline u128 fast_isqrt_u128(u128 n) noexcept {
    if (n == 0) {
        return 0;
    }
    const uint64_t hi = static_cast<uint64_t>(n >> 64U);
    const unsigned blen =
        (hi != 0ULL) ? (128U - static_cast<unsigned>(__builtin_clzll(hi)))
                     : (64U - static_cast<unsigned>(__builtin_clzll(static_cast<uint64_t>(n))));
    u128 x = u128{1} << ((blen + 1U) >> 1U);
    while (true) {
        const u128 y = (x + (n / x)) >> 1U;
        if (y >= x) {
            return x;
        }
        x = y;
    }
}

inline void fast_divmod_u256_u64(const UInt256 &num, uint64_t den, UInt256 &q_out,
                                 uint64_t &rem_out) noexcept {
    u128 rem = 0;
    q_out = UInt256::zero();
    for (int i = 3; i >= 0; --i) {
        const u128 cur = (rem << 64U) | static_cast<u128>(num.w[i]);
        q_out.w[i] = static_cast<uint64_t>(cur / den);
        rem = cur % den;
    }
    rem_out = static_cast<uint64_t>(rem);
}

inline bool fast_divmod_u256_u128(const UInt256 &num, u128 den, UInt256 &q_out,
                                  u128 &rem_out) noexcept {
    if (den == 0) {
        return false;
    }
    if (num.fits_u128()) {
        const u128 n = num.low_u128();
        q_out = UInt256::from_u128(n / den);
        rem_out = n % den;
        return true;
    }
    if (den <= static_cast<u128>(std::numeric_limits<uint64_t>::max())) {
        uint64_t r64 = 0ULL;
        fast_divmod_u256_u64(num, static_cast<uint64_t>(den), q_out, r64);
        rem_out = static_cast<u128>(r64);
        return true;
    }
    return divmod_u256_u128(num, den, q_out, rem_out);
}

// Exact bit-identical fast division by DEN_FB = FEMTO_SCALE * 2^32 using 4 hardware u128/u64 ops!
inline void fast_divmod_u256_den_fb(const UInt256 &num, UInt256 &q_out, u128 &rem_out) noexcept {
    constexpr uint64_t F_U64 = static_cast<uint64_t>(FEMTO_SCALE);
    const uint64_t lo32 = num.w[0] & 0xFFFFFFFFULL;
    UInt256 shifted = UInt256::zero();
    shifted.w[0] = (num.w[0] >> 32U) | (num.w[1] << 32U);
    shifted.w[1] = (num.w[1] >> 32U) | (num.w[2] << 32U);
    shifted.w[2] = (num.w[2] >> 32U) | (num.w[3] << 32U);
    shifted.w[3] = (num.w[3] >> 32U);
    uint64_t rem_hi = 0ULL;
    fast_divmod_u256_u64(shifted, F_U64, q_out, rem_hi);
    rem_out = (static_cast<u128>(rem_hi) << 32U) | static_cast<u128>(lo32);
}

inline bool ceil_div_u256_u128(const UInt256 &num, u128 den, UInt256 &out) noexcept {
    UInt256 q = UInt256::zero();
    u128 rem = 0;
    if (!fast_divmod_u256_u128(num, den, q, rem)) {
        return false;
    }
    if (rem != 0) {
        if (!add_u256_checked(q, UInt256::from_u64(1ULL), q)) {
            return false;
        }
    }
    out = q;
    return true;
}

inline u128 ceil_div_u128(u128 num, u128 den) noexcept {
    const u128 q = num / den;
    const u128 r = num % den;
    return q + (r != 0 ? u128{1} : u128{0});
}

inline bool mul_div_u128_ppb(u128 val, uint64_t rate_ppb, u128 &out) noexcept {
    if (val == 0 || rate_ppb == 0ULL) {
        out = 0;
        return true;
    }
    const UInt256 prod = mul_u128_u128_to_u256(val, static_cast<u128>(rate_ppb));
    UInt256 q = UInt256::zero();
    u128 rem = 0;
    const u128 den = static_cast<u128>(PRICE_TICK_SCALE);
    if (!divmod_u256_u128(prod, den, q, rem) || !q.fits_u128()) {
        return false;
    }
    u128 res = q.low_u128();
    const u128 diff = den - rem;
    if (rem > diff || (rem == diff && ((res & u128{1}) != 0))) {
        if (res == U128_MAX) {
            return false;
        }
        res += u128{1};
    }
    out = res;
    return true;
}

inline UInt256 shr65_u256(const UInt256 &x) noexcept {
    UInt256 r = UInt256::zero();
    r.w[0] = (x.w[1] >> 1U) | (x.w[2] << 63U);
    r.w[1] = (x.w[2] >> 1U) | (x.w[3] << 63U);
    r.w[2] = (x.w[3] >> 1U);
    r.w[3] = 0ULL;
    return r;
}

inline bool mul_div_u128_ppb_ceil(u128 val, uint64_t rate_ppb, u128 &out) noexcept {
    if (val == 0 || rate_ppb == 0ULL) {
        out = 0;
        return true;
    }
    const UInt256 prod = mul_u128_u128_to_u256(val, static_cast<u128>(rate_ppb));
    UInt256 q = UInt256::zero();
    if (!ceil_div_u256_u128(prod, static_cast<u128>(PRICE_TICK_SCALE), q) || !q.fits_u128()) {
        return false;
    }
    out = q.low_u128();
    return true;
}

// ---------------------------------------------------------------------------
// Lock 3: Exact 256-Bit Margin & Portfolio Ledger Helpers
// ---------------------------------------------------------------------------

inline uint8_t resolve_asset_margin_mode(uint8_t port_mode, uint8_t market_id) noexcept {
    if (port_mode != V15_MARGIN_AUTO) {
        return port_mode;
    }
    if (market_id == V15_MARKET_CN_A) {
        return V15_MARGIN_CASH;
    }
    if (market_id == V15_MARKET_US_EQ) {
        return V15_MARGIN_REG_T;
    }
    if (market_id == V15_MARKET_CRYPTO_24X7) {
        return V15_MARGIN_CRYPTO_PERP;
    }
    return V15_MARGIN_CASH;
}

inline uint32_t resolve_max_leverage(uint8_t mode, uint8_t cfg_max_lev) noexcept {
    if (mode == V15_MARGIN_CASH) {
        return 1U;
    }
    if (cfg_max_lev > 0U) {
        return static_cast<uint32_t>(cfg_max_lev);
    }
    if (mode == V15_MARGIN_REG_T) {
        return 2U;
    }
    if (mode == V15_MARGIN_PORTFOLIO) {
        return 6U;
    }
    if (mode == V15_MARGIN_CRYPTO_PERP) {
        return 10U;
    }
    return 1U;
}

inline uint64_t crypto_mmr_ppb_u256(const UInt256 &gross_femto) noexcept {
    const UInt256 T1 = UInt256::from_u128(static_cast<u128>(50'000ULL) * FEMTO_SCALE);
    const UInt256 T2 = UInt256::from_u128(static_cast<u128>(250'000ULL) * FEMTO_SCALE);
    const UInt256 T3 = UInt256::from_u128(static_cast<u128>(1'000'000ULL) * FEMTO_SCALE);
    const UInt256 T4 = UInt256::from_u128(static_cast<u128>(5'000'000ULL) * FEMTO_SCALE);
    if (UInt256::cmp(gross_femto, T1) <= 0) {
        return 4'000'000ULL;
    }
    if (UInt256::cmp(gross_femto, T2) <= 0) {
        return 5'000'000ULL;
    }
    if (UInt256::cmp(gross_femto, T3) <= 0) {
        return 10'000'000ULL;
    }
    if (UInt256::cmp(gross_femto, T4) <= 0) {
        return 25'000'000ULL;
    }
    return 50'000'000ULL;
}

inline bool ledger256_add_pos(Wave4PortfolioLedger256 &led, uint8_t mk, int64_t qty_micro,
                              int64_t mark_px_i64) noexcept {
    if (qty_micro == 0LL || mark_px_i64 <= 0LL) {
        return true;
    }
    const i128 pv = mul_i64_to_i128(qty_micro, mark_px_i64);
    const UInt256 apv = UInt256::from_u128(abs_i128_to_u128(pv));
    if (!add_s256_checked(led.total_mtm, SInt256::from_i128(pv), led.total_mtm)) {
        return false;
    }
    if (qty_micro > 0LL) {
        return add_u256_checked(led.long_mkt[mk], apv, led.long_mkt[mk]);
    }
    return add_u256_checked(led.short_mkt[mk], apv, led.short_mkt[mk]);
}

inline bool ledger256_remove_pos(Wave4PortfolioLedger256 &led, uint8_t mk, int64_t qty_micro,
                                 int64_t mark_px_i64) noexcept {
    if (qty_micro == 0LL || mark_px_i64 <= 0LL) {
        return true;
    }
    const i128 pv = mul_i64_to_i128(qty_micro, mark_px_i64);
    const UInt256 apv = UInt256::from_u128(abs_i128_to_u128(pv));
    if (!sub_s256_checked(led.total_mtm, SInt256::from_i128(pv), led.total_mtm)) {
        return false;
    }
    if (qty_micro > 0LL) {
        return sub_u256_checked(led.long_mkt[mk], apv, led.long_mkt[mk]);
    }
    return sub_u256_checked(led.short_mkt[mk], apv, led.short_mkt[mk]);
}

inline bool compute_bucket_init_req_u256(uint8_t mode, uint8_t cfg_max_lev, const UInt256 &long_n,
                                         const UInt256 &short_n, UInt256 &out) noexcept {
    UInt256 gross = UInt256::zero();
    if (!add_u256_checked(long_n, short_n, gross)) {
        return false;
    }
    if (gross.is_zero()) {
        out = UInt256::zero();
        return true;
    }
    const uint32_t max_lev = resolve_max_leverage(mode, cfg_max_lev);
    if (mode == V15_MARGIN_CASH) {
        out = gross;
        return true;
    }
    UInt256 lev_req = UInt256::zero();
    if (!ceil_div_u256_u128(gross, static_cast<u128>(max_lev), lev_req)) {
        return false;
    }
    if (mode == V15_MARGIN_PORTFOLIO) {
        const bool l_ge = (UInt256::cmp(long_n, short_n) >= 0);
        const UInt256 net = l_ge ? UInt256::sub(long_n, short_n) : UInt256::sub(short_n, long_n);
        const UInt256 hedged = l_ge ? short_n : long_n;
        UInt256 t1 = UInt256::zero();
        UInt256 t2 = UInt256::zero();
        UInt256 num = UInt256::zero();
        UInt256 pm_req = UInt256::zero();
        if (!mul_u256_u64_checked(net, 15ULL, t1) || !mul_u256_u64_checked(hedged, 10ULL, t2) ||
            !add_u256_checked(t1, t2, num) || !ceil_div_u256_u128(num, u128{100}, pm_req)) {
            return false;
        }
        out = (UInt256::cmp(pm_req, lev_req) > 0) ? pm_req : lev_req;
        return true;
    }
    out = lev_req;
    return true;
}

inline bool compute_bucket_maint_req_u256(uint8_t mode, const UInt256 &long_n,
                                          const UInt256 &short_n, UInt256 &out) noexcept {
    UInt256 gross = UInt256::zero();
    if (!add_u256_checked(long_n, short_n, gross)) {
        return false;
    }
    if (gross.is_zero() || mode == V15_MARGIN_CASH) {
        out = UInt256::zero();
        return true;
    }
    if (mode == V15_MARGIN_REG_T) {
        UInt256 t1 = UInt256::zero();
        UInt256 t2 = UInt256::zero();
        UInt256 num = UInt256::zero();
        u128 rem_unused = 0;
        if (!mul_u256_u64_checked(long_n, 25ULL, t1) ||
            !mul_u256_u64_checked(short_n, 30ULL, t2) || !add_u256_checked(t1, t2, num) ||
            !divmod_u256_u128(num, u128{100}, out, rem_unused)) {
            return false;
        }
        return true;
    }
    if (mode == V15_MARGIN_PORTFOLIO) {
        const bool l_ge = (UInt256::cmp(long_n, short_n) >= 0);
        const UInt256 net = l_ge ? UInt256::sub(long_n, short_n) : UInt256::sub(short_n, long_n);
        const UInt256 hedged = l_ge ? short_n : long_n;
        UInt256 t1 = UInt256::zero();
        UInt256 t2 = UInt256::zero();
        UInt256 num = UInt256::zero();
        u128 rem_unused = 0;
        if (!mul_u256_u64_checked(net, 15ULL, t1) || !mul_u256_u64_checked(hedged, 10ULL, t2) ||
            !add_u256_checked(t1, t2, num) || !divmod_u256_u128(num, u128{100}, out, rem_unused)) {
            return false;
        }
        return true;
    }
    if (mode == V15_MARGIN_CRYPTO_PERP) {
        const uint64_t mmr = crypto_mmr_ppb_u256(gross);
        UInt256 prod = UInt256::zero();
        u128 rem_unused = 0;
        if (!mul_u256_u64_checked(gross, mmr, prod) ||
            !divmod_u256_u128(prod, static_cast<u128>(PRICE_TICK_SCALE), out, rem_unused)) {
            return false;
        }
        return true;
    }
    out = UInt256::zero();
    return true;
}

inline int64_t apply_stale_mark_haircut_px(int64_t raw_px, int64_t qty_micro,
                                           uint64_t stale_haircut_ppb) noexcept {
    if (raw_px <= 0LL || stale_haircut_ppb == 0ULL ||
        stale_haircut_ppb >= static_cast<uint64_t>(PRICE_TICK_SCALE)) {
        return raw_px;
    }
    if (qty_micro < 0LL) {
        const u128 mult = static_cast<u128>(PRICE_TICK_SCALE) + stale_haircut_ppb;
        const u128 res = ceil_div_u128(static_cast<u128>(raw_px) * mult,
                                       static_cast<u128>(PRICE_TICK_SCALE));
        constexpr u128 I64_MAX_U = static_cast<u128>(std::numeric_limits<int64_t>::max());
        return static_cast<int64_t>(std::min(res, I64_MAX_U));
    }
    const uint64_t keep = static_cast<uint64_t>(PRICE_TICK_SCALE) - stale_haircut_ppb;
    const int64_t res = static_cast<int64_t>(
        (static_cast<u128>(raw_px) * static_cast<u128>(keep)) / PRICE_TICK_SCALE);
    return (res < 1LL) ? 1LL : res;
}

inline bool total_short_mkt_i128_checked(const Wave4PortfolioLedger256 &led, i128 &out) noexcept {
    UInt256 tot = UInt256::zero();
    for (uint8_t m = V15_MARKET_US_EQ; m <= V15_MARKET_CRYPTO_24X7; ++m) {
        if (!add_u256_checked(tot, led.short_mkt[m], tot)) {
            return false;
        }
    }
    if (!tot.fits_u128() || tot.low_u128() > static_cast<u128>(I128_MAX)) {
        return false;
    }
    out = static_cast<i128>(tot.low_u128());
    return true;
}

inline bool compute_portfolio_margin_reqs_u256(uint8_t eff_mode, uint8_t eff_max_lev,
                                               const Wave4PortfolioLedger256 &led,
                                               UInt256 &init_out, UInt256 &maint_out) noexcept {
    init_out = UInt256::zero();
    maint_out = UInt256::zero();
    for (uint8_t m = V15_MARKET_US_EQ; m <= V15_MARKET_CRYPTO_24X7; ++m) {
        const uint8_t amode = resolve_asset_margin_mode(eff_mode, m);
        UInt256 bi = UInt256::zero();
        UInt256 bm = UInt256::zero();
        if (!compute_bucket_init_req_u256(amode, eff_max_lev, led.long_mkt[m], led.short_mkt[m],
                                          bi) ||
            !compute_bucket_maint_req_u256(amode, led.long_mkt[m], led.short_mkt[m], bm) ||
            !add_u256_checked(init_out, bi, init_out) ||
            !add_u256_checked(maint_out, bm, maint_out)) {
            return false;
        }
    }
    return true;
}

inline uint64_t resolve_lot_u64(const V15AssetStateV3 &a) noexcept {
    if (a.lot_size_micro > 0LL) {
        return static_cast<uint64_t>(a.lot_size_micro);
    }
    return (a.market_id == V15_MARKET_CN_A) ? static_cast<uint64_t>(QTY_MICRO_SCALE) : 1ULL;
}

inline int64_t scale_qty_q32_lot_floor(int64_t delta, uint64_t alpha_q32, uint64_t lot_u) noexcept {
    if (delta == 0LL || alpha_q32 == 0ULL) {
        return 0LL;
    }
    const uint64_t abs_d = abs_i64_to_u64(delta);
    const u128 prod = static_cast<u128>(abs_d) * static_cast<u128>(alpha_q32);
    const uint64_t scaled = static_cast<uint64_t>(prod >> 32U);
    const uint64_t floored = (lot_u > 1ULL) ? ((scaled / lot_u) * lot_u) : scaled;
    return (delta > 0LL) ? static_cast<int64_t>(floored) : -static_cast<int64_t>(floored);
}

// W4A-R2-NEON-P0-02: Enforce CN_A min_order_micro (e.g. STAR 200-share floor) across all
// downstream throttle sites while preserving valid odd-lot full sell exits.
inline int64_t enforce_cn_min_order_qty(const V15AssetStateV3 &a, int64_t qty_delta) noexcept {
    if (a.market_id != V15_MARKET_CN_A || qty_delta == 0LL || a.min_order_micro <= 0LL) {
        return qty_delta;
    }
    const uint64_t abs_q = abs_i64_to_u64(qty_delta);
    const uint64_t min_u = static_cast<uint64_t>(a.min_order_micro);
    if (abs_q >= min_u) {
        return qty_delta;
    }
    if (qty_delta < 0LL && a.odd_lot_exit != 0U && a.sellable_start_micro > 0LL &&
        abs_q == static_cast<uint64_t>(a.sellable_start_micro)) {
        return qty_delta;
    }
    return 0LL;
}

inline uint64_t resolve_cn_initial_step_u64(const V15AssetStateV3 &a, uint64_t lot_u) noexcept {
    if (a.market_id != V15_MARKET_CN_A || a.min_order_micro <= 0LL) {
        return lot_u;
    }
    const uint64_t min_u = static_cast<uint64_t>(a.min_order_micro);
    if (min_u <= lot_u) {
        return lot_u;
    }
    const uint64_t n_lots = (min_u + lot_u - 1ULL) / lot_u;
    return n_lots * lot_u;
}

inline int64_t cn_sellable_qty_micro(int64_t want_sell, int64_t sellable_start, int64_t lot_size,
                                     int64_t min_order, uint8_t odd_lot_exit) noexcept {
    if (want_sell <= 0LL || sellable_start <= 0LL) {
        return 0LL;
    }
    const int64_t capped = std::min(want_sell, sellable_start);
    const int64_t lot = (lot_size > 0LL) ? lot_size : QTY_MICRO_SCALE;
    if (odd_lot_exit != 0U && capped == sellable_start && capped < std::max(lot, min_order)) {
        return capped;
    }
    const int64_t rounded = (capped / lot) * lot;
    return (rounded >= min_order) ? rounded : 0LL;
}

inline bool bar_ssr_triggered(const V15BarInputV3 &bar, int64_t low_px_i64,
                              bool has_low_px) noexcept {
    if (bar.prev_close_px_i64 <= 0LL) {
        return false;
    }
    const i128 rhs = static_cast<i128>(bar.prev_close_px_i64) * 9;
    if (has_low_px && low_px_i64 > 0LL) {
        return (static_cast<i128>(low_px_i64) * 10) <= rhs;
    }
    if (bar.ssr_low_flags == 1U) {
        return true;
    }
    if (bar.ssr_low_flags == 2U) {
        return false;
    }
    int64_t eff_low = 0LL;
    if (bar.open_px_i64 > 0LL && bar.close_px_i64 > 0LL) {
        eff_low = std::min(bar.open_px_i64, bar.close_px_i64);
    } else {
        eff_low = std::max(bar.open_px_i64, bar.close_px_i64);
    }
    if (eff_low <= 0LL) {
        return false;
    }
    return (static_cast<i128>(eff_low) * 10) <= rhs;
}

inline void sha256_u64_le(Sha256 &h, uint64_t v) noexcept {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) {
        b[i] = static_cast<uint8_t>(v >> static_cast<unsigned>(i * 8));
    }
    h.update(b, 8U);
}

inline void sha256_i64_le(Sha256 &h, int64_t v) noexcept {
    sha256_u64_le(h, static_cast<uint64_t>(v));
}

inline void sha256_u32_le(Sha256 &h, uint32_t v) noexcept {
    uint8_t b[4];
    for (int i = 0; i < 4; ++i) {
        b[i] = static_cast<uint8_t>(v >> static_cast<unsigned>(i * 8));
    }
    h.update(b, 4U);
}

inline void sha256_u16_le(Sha256 &h, uint16_t v) noexcept {
    const uint8_t b[2] = {static_cast<uint8_t>(v & 0xFFU), static_cast<uint8_t>((v >> 8U) & 0xFFU)};
    h.update(b, 2U);
}

inline void sha256_u8(Sha256 &h, uint8_t v) noexcept { h.update(&v, 1U); }

inline void sha256_i128_wire(Sha256 &h, const V15I128Wire &w) noexcept {
    sha256_u64_le(h, w.lo);
    sha256_i64_le(h, w.hi);
}

// ---------------------------------------------------------------------------
// Lock 2: Exact Tranche-Summed Fill Engine (L2 + OW2 + Spread + 3/2 Temp)
// ---------------------------------------------------------------------------

}  // namespace

inline V15SimStatus ow2_execute_bar_no_decay_with_alpha_checked(
    int64_t &jp_q32, int64_t &jt_q32, int64_t open_px, int64_t adv_micro, uint64_t sigma_q32,
    uint64_t lam_p_q32, uint64_t lam_t_q32, const u128 *pre_alpha, int64_t q_filled,
    int64_t lower_px, int64_t upper_px, int64_t &exec_px_out, i128 &work_out,
    Ow2Diag *diag) noexcept;

namespace {

inline V15SimStatus simulate_fill_wave4_checked(
    const V15StepConfigV3 &cfg, const V15BarInputV3 &bar, int64_t ref_px, int64_t desired,
    int64_t half_spread_ppb, int64_t temp_r_ppb, bool enable_temp_3_2, int64_t &v_used_micro,
    int64_t &ow_trans_q32, int64_t &ow_perm_q32, V15FlatBookL2 *bk_ptr, bool bar_has_book_l2,
    bool has_band, int64_t lower_px, int64_t upper_px, bool mutate_state,
    Wave4FillResult &out, const u128 *pre_alpha = nullptr) noexcept {
    out = Wave4FillResult{};
    if (desired == 0LL) {
        out.exec_px_i64 = ref_px;
        return V15_SIM_OK;
    }
    if (ref_px <= 0LL || desired == std::numeric_limits<int64_t>::min() || half_spread_ppb < 0LL ||
        half_spread_ppb >= PRICE_TICK_SCALE) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    int64_t local_ow_t = ow_trans_q32;
    int64_t local_ow_p = ow_perm_q32;
    int64_t local_v_used = v_used_micro;
    V15FlatBookL2 local_bk{};
    V15FlatBookL2 *use_bk = nullptr;
    if (bk_ptr != nullptr && bar_has_book_l2) {
        if (mutate_state) {
            use_bk = bk_ptr;
        } else {
            local_bk = *bk_ptr;
            use_bk = &local_bk;
        }
    }

    const bool is_buy = (desired > 0LL);
    const int64_t abs_desired = static_cast<int64_t>(abs_i64_to_u64(desired));
    int64_t rem_q = abs_desired;
    i128 signed_tranche_femto = 0;
    i128 ow_work_femto = 0;

    // 1) Exact L2 tranche walk (ZERO VWAP rounding!)
    if (use_bk != nullptr) {
        auto &bk = *use_bk;
        const uint8_t side = is_buy ? 1U : 0U;
        const int64_t *lvl_px = is_buy ? bk.ask_px_i64 : bk.bid_px_i64;
        const int64_t *lvl_qty = is_buy ? bk.ask_qty_i64 : bk.bid_qty_i64;
        for (uint32_t lv = 0U; lv < BOOK_MAX_LEVELS && rem_q > 0LL; ++lv) {
            if (lvl_px[lv] <= 0LL || lvl_qty[lv] <= 0LL) {
                continue;
            }
            if (has_band && (lvl_px[lv] < lower_px || lvl_px[lv] > upper_px)) {
                continue;
            }
            int64_t v_eff = 0LL;
            int64_t ded = 0LL;
            const auto qst = v15_book_query_and_deplete(
                &bk, side, lvl_px[lv], lvl_qty[lv], cfg.open_ts_ns, cfg.rho_refill_q32, 0LL,
                cfg.strict_depl_overflow, &v_eff, &ded);
            if (qst != V15_SIM_OK) {
                return static_cast<V15SimStatus>(qst);
            }
            if (v_eff <= 0LL) {
                continue;
            }
            const int64_t take = std::min(rem_q, v_eff);
            int64_t post_eff = 0LL;
            int64_t post_ded = 0LL;
            const auto dst = v15_book_query_and_deplete(
                &bk, side, lvl_px[lv], lvl_qty[lv], cfg.open_ts_ns, cfg.rho_refill_q32, take,
                cfg.strict_depl_overflow, &post_eff, &post_ded);
            if (dst != V15_SIM_OK) {
                return static_cast<V15SimStatus>(dst);
            }
            const int64_t signed_take = is_buy ? take : -take;
            const i128 tr_not = mul_i64_to_i128(signed_take, lvl_px[lv]);
            if (!checked_add_i128(signed_tranche_femto, tr_not, signed_tranche_femto)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            rem_q -= take;
        }
    }

    // 2) Exact OW2 overflow execution on remaining quantity (`signed_q_ow`, single-decay!)
    if (rem_q > 0LL) {
        const int64_t signed_q_ow = is_buy ? rem_q : -rem_q;
        int64_t ov_px = ref_px;
        if (cfg.ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2 && bar.adv_micro > 0LL &&
            bar.sigma_q32 > 0LL &&
            (cfg.ow_lambda_perm_q32 > 0ULL || cfg.ow_lambda_trans_q32 > 0ULL)) {
            const int64_t lo_b = has_band ? std::max<int64_t>(1LL, lower_px) : 1LL;
            const int64_t hi_b =
                has_band ? std::max(lo_b, upper_px) : std::numeric_limits<int64_t>::max();
            const int64_t eff_ref = std::clamp(ref_px, lo_b, hi_b);
            const auto ost = ow2_execute_bar_no_decay_with_alpha_checked(
                local_ow_p, local_ow_t, eff_ref, bar.adv_micro,
                static_cast<uint64_t>(bar.sigma_q32), cfg.ow_lambda_perm_q32,
                cfg.ow_lambda_trans_q32, (eff_ref == ref_px) ? pre_alpha : nullptr, signed_q_ow,
                lo_b, hi_b, ov_px, ow_work_femto, nullptr);
            if (ost != V15_SIM_OK) {
                return ost;
            }
        }
        const i128 ov_not = mul_i64_to_i128(signed_q_ow, ov_px);
        if (!checked_add_i128(signed_tranche_femto, ov_not, signed_tranche_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (use_bk != nullptr) {
            use_bk->ow_trans_q32 = local_ow_t;
            use_bk->ow_perm_q32 = local_ow_p;
        }
    }

    // 3) Causal adverse half-spread cost (`>= 0`, applied to non-L2 / L2-overflow quantity)
    i128 spread_cost = 0;
    const int64_t spread_qty = (use_bk != nullptr) ? rem_q : abs_desired;
    if (half_spread_ppb > 0LL && spread_qty > 0LL) {
        const u128 base_not = static_cast<u128>(spread_qty) * static_cast<u128>(ref_px);
        u128 sp_u = 0;
        if (!mul_div_u128_ppb_ceil(base_not, static_cast<uint64_t>(half_spread_ppb), sp_u) ||
            sp_u > static_cast<u128>(I128_MAX)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        spread_cost = static_cast<i128>(sp_u);
    }

    // 4) Stage-2 telescoping 3/2 temporary impact work delta (`>= 0`, 0-femto split-invariant!)
    i128 temp_cost = 0;
    if (local_v_used < 0LL) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (enable_temp_3_2 && temp_r_ppb > 0LL && bar.adv_micro > 0LL && abs_desired > 0LL) {
        const auto tst = temp_impact_3_2_delta_work_femto_checked(
            ref_px, temp_r_ppb, bar.adv_micro, static_cast<uint64_t>(local_v_used),
            static_cast<uint64_t>(abs_desired), temp_cost);
        if (tst != V15_SIM_OK) {
            return tst;
        }
    }
    if (!checked_add_i64(local_v_used, abs_desired, local_v_used)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    // 5) Exact signed notional = sum_l(q_l * p_l) + (spread_cost + temp_cost)
    // Adverse spread & 3/2 temporary impact ALWAYS increase cash outflow:
    //   Buy  (q > 0): cash -= (+q*p + extra) -> pays MORE
    //   Sell (q < 0): cash -= (-|q|*p + extra) = +|q|*p - extra -> receives LESS
    i128 extra_cost = 0;
    if (!checked_add_i128(spread_cost, temp_cost, extra_cost)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    i128 total_signed_notional = 0;
    if (!checked_add_i128(signed_tranche_femto, extra_cost, total_signed_notional)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    // Informational RNE summary price (NEVER multiplied back by desired for cash!)
    const i128 eff_px_num = is_buy ? total_signed_notional : -total_signed_notional;
    if (eff_px_num <= 0) {
        out.exec_px_i64 = 1LL;
    } else {
        i128 avg_px = 0;
        if (!round_ties_even_div_i128(eff_px_num, static_cast<i128>(abs_desired), avg_px) ||
            avg_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        out.exec_px_i64 = (avg_px > 1) ? static_cast<int64_t>(avg_px) : 1LL;
    }
    out.signed_notional_femto = total_signed_notional;
    out.ow_work_femto = ow_work_femto;
    out.spread_cost_femto = spread_cost;
    out.temp_cost_femto = temp_cost;

    if (mutate_state) {
        ow_trans_q32 = local_ow_t;
        ow_perm_q32 = local_ow_p;
        v_used_micro = local_v_used;
    }
    return V15_SIM_OK;
}

inline V15SimStatus compute_trade_fee_checked(const V15BarInputV3 &bar, int64_t desired,
                                              i128 signed_notional_femto, bool is_crypto_liq,
                                              i128 &fee_out) noexcept {
    int64_t rate_ppb = 0LL;
    const int64_t side_tax = (desired > 0LL) ? bar.buy_tax_ppb : bar.sell_tax_ppb;
    if (!checked_add_i64(bar.commission_ppb, side_tax, rate_ppb) || rate_ppb < 0LL) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    uint64_t tot_rate = static_cast<uint64_t>(rate_ppb);
    if (is_crypto_liq) {
        if (tot_rate > std::numeric_limits<uint64_t>::max() - CRYPTO_LIQ_FEE_PPB) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        tot_rate += CRYPTO_LIQ_FEE_PPB;
    }
    u128 fee_u = 0;
    const u128 abs_not = abs_i128_to_u128(signed_notional_femto);
    if (!mul_div_u128_ppb(abs_not, tot_rate, fee_u) || fee_u > static_cast<u128>(I128_MAX)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    fee_out = static_cast<i128>(fee_u);
    return V15_SIM_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lock 1 Public Exact Primitives (`OW2` Q64/Q32, Single Decay, Unconditional E1)
// ---------------------------------------------------------------------------

V15SimStatus ow2_compute_alpha_q64_checked(int64_t open_px, int64_t adv_micro, uint64_t sigma_q32,
                                           uint64_t lam_q32, u128 &alpha_q64_out) noexcept {
    alpha_q64_out = 0;
    if (open_px <= 0LL || adv_micro <= 0LL) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (lam_q32 == 0ULL || sigma_q32 == 0ULL) {
        return V15_SIM_OK;
    }
    constexpr uint64_t F_U64 = static_cast<uint64_t>(FEMTO_SCALE);
    const u128 pa_den = static_cast<u128>(open_px) * static_cast<u128>(adv_micro);
    const u128 ls = static_cast<u128>(lam_q32) * static_cast<u128>(sigma_q32);
    const UInt256 lsf = mul_u128_u128_to_u256(ls, static_cast<u128>(F_U64));
    const UInt256 num = UInt256::shl(lsf, 64U);  // * B^2
    UInt256 q256 = UInt256::zero();
    u128 rem_d = 0;
    if (!fast_divmod_u256_u128(num, pa_den, q256, rem_d)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    u128 root_u = 0;
    if (q256.fits_u128()) {
        root_u = fast_isqrt_u128(q256.low_u128());
    } else {
        UInt256 rem_s = UInt256::zero();
        isqrt_u256_with_rem(q256, root_u, rem_s);
    }
    alpha_q64_out = root_u;
    return V15_SIM_OK;
}

inline V15SimStatus ow2_execute_bar_no_decay_with_alpha_checked(
    int64_t &jp_q32, int64_t &jt_q32, int64_t open_px, int64_t adv_micro, uint64_t sigma_q32,
    uint64_t lam_p_q32, uint64_t lam_t_q32, const u128 *pre_alpha, int64_t q_filled,
    int64_t lower_px, int64_t upper_px, int64_t &exec_px_out, i128 &work_out,
    Ow2Diag *diag) noexcept {
    constexpr uint64_t F_U64 = static_cast<uint64_t>(FEMTO_SCALE);
    constexpr u128 B_U128 = static_cast<u128>(Q32_ONE);
    constexpr u128 DEN_FB = static_cast<u128>(F_U64) * B_U128;
    constexpr int64_t M_I64 = std::numeric_limits<int64_t>::max();
    constexpr uint64_t D_U64 = 1ULL << 30U;

    if (open_px <= 0LL || adv_micro <= 0LL || lower_px < 1LL || upper_px < lower_px ||
        open_px < lower_px || open_px > upper_px ||
        q_filled == std::numeric_limits<int64_t>::min()) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    const int64_t h[2] = {jp_q32, jt_q32};
    if (q_filled == 0LL) {
        exec_px_out = open_px;
        work_out = 0;
        if (diag != nullptr) {
            diag->zero_fills++;
        }
        return V15_SIM_OK;
    }

    const uint64_t lams[2] = {lam_p_q32, lam_t_q32};
    u128 alpha[2] = {0, 0};
    if (pre_alpha != nullptr && diag == nullptr) {
        alpha[0] = pre_alpha[0];
        alpha[1] = pre_alpha[1];
    } else {
        for (int l = 0; l < 2; ++l) {
            if (lams[l] == 0ULL || sigma_q32 == 0ULL) {
                alpha[l] = 0;
                if (diag != nullptr) {
                    diag->zero_roots++;
                }
                continue;
            }
            const auto ast =
                ow2_compute_alpha_q64_checked(open_px, adv_micro, sigma_q32, lams[l], alpha[l]);
            if (ast != V15_SIM_OK) {
                return ast;
            }
            if (diag != nullptr && alpha[l] == 0) {
                diag->zero_roots++;
                diag->pos_root_underflows++;
            }
        }
    }

    const bool q_pos = (q_filled > 0LL);
    const u128 abs_q = static_cast<u128>(abs_i64_to_u64(q_filled));
    const u128 pq_abs = static_cast<u128>(open_px) * abs_q;
    const UInt256 M_den_bound = mul_u128_u128_to_u256(static_cast<u128>(M_I64), DEN_FB);
    const UInt256 I128_MAX_U256 = UInt256::from_u128(static_cast<u128>(I128_MAX));
    constexpr u128 I64_MAX_U = static_cast<u128>(M_I64);

    int64_t z[2] = {0, 0};
    int64_t e[2] = {0, 0};
    for (int l = 0; l < 2; ++l) {
        const SInt256 h_den{h[l] < 0LL,
                            mul_u128_u128_to_u256(static_cast<u128>(abs_i64_to_u64(h[l])), DEN_FB)};
        const SInt256 imp{!q_pos && alpha[l] != 0, mul_u128_u128_to_u256(alpha[l], pq_abs)};
        SInt256 v_raw{};
        if (!add_s256_checked(h_den, imp, v_raw)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (diag != nullptr) {
            diag->max_u256_bits_seen = std::max(diag->max_u256_bits_seen, v_raw.mag.bit_length());
            UInt256 raw_q = UInt256::zero();
            u128 raw_rem = 0;
            fast_divmod_u256_den_fb(v_raw.mag, raw_q, raw_rem);
            if (UInt256::cmp(raw_q, I128_MAX_U256) > 0) {
                diag->gt_i128_proposals++;
            }
        }
        bool was_sat = false;
        const SInt256 v_clip = clip_s256(v_raw, M_den_bound, was_sat);
        if (was_sat && diag != nullptr) {
            diag->sat_proposals++;
        }
        UInt256 z_q = UInt256::zero();
        u128 z_rem = 0;
        fast_divmod_u256_den_fb(v_clip.mag, z_q, z_rem);
        if (!z_q.fits_u128()) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const u128 qm = z_q.low_u128();
        const uint64_t zm = static_cast<uint64_t>(qm);
        z[l] = v_clip.neg ? -static_cast<int64_t>(zm) : static_cast<int64_t>(zm);
        // Single-division adverse rounding: e[l] derived directly from (qm, z_rem)!
        u128 em = qm;
        if (z_rem != 0 && (v_clip.neg != q_pos)) {
            em += u128{1};
        }
        if (!v_clip.neg) {
            if (em > I64_MAX_U) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            e[l] = static_cast<int64_t>(em);
        } else {
            if (em > I64_MAX_U + u128{1}) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            e[l] = (em == I64_MAX_U + u128{1}) ? std::numeric_limits<int64_t>::min()
                                               : -static_cast<int64_t>(em);
        }
    }

    SInt256 quote = SInt256::zero();
    for (int l = 0; l < 2; ++l) {
        const SInt256 term{e[l] < 0LL && alpha[l] != 0,
                           mul_u128_u128_to_u256(alpha[l], static_cast<u128>(abs_i64_to_u64(e[l])))};
        if (!add_s256_checked(quote, term, quote)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }
    UInt256 p_quote_mag = UInt256::zero();
    if (!mul_u256_u64_checked(quote.mag, static_cast<uint64_t>(open_px), p_quote_mag)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (diag != nullptr) {
        diag->max_u256_bits_seen = std::max(diag->max_u256_bits_seen, p_quote_mag.bit_length());
    }
    const SInt256 p_quote{quote.neg && !p_quote_mag.is_zero(), p_quote_mag};
    SInt256 shift_s256{};
    if (!adverse_shr96_s256_to_s256(p_quote, q_pos, shift_s256)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    SInt256 cand_px_s256{};
    if (!add_s256_checked(SInt256{false, UInt256::from_u64(static_cast<uint64_t>(open_px))},
                          shift_s256, cand_px_s256)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    int64_t exec_px = open_px;
    bool clamped = false;
    if (cand_px_s256.neg) {
        exec_px = lower_px;
        clamped = true;
    } else if (UInt256::cmp(cand_px_s256.mag, UInt256::from_u64(static_cast<uint64_t>(upper_px))) >
               0) {
        exec_px = upper_px;
        clamped = true;
    } else if (UInt256::cmp(cand_px_s256.mag, UInt256::from_u64(static_cast<uint64_t>(lower_px))) <
               0) {
        exec_px = lower_px;
        clamped = true;
    } else {
        exec_px = static_cast<int64_t>(cand_px_s256.mag.w[0]);
    }
    if (clamped && diag != nullptr) {
        diag->price_clamps++;
    }

    const int64_t actual_shift = exec_px - open_px;
    const i128 work = static_cast<i128>(q_filled) * static_cast<i128>(actual_shift);
    if (work < 0 && diag != nullptr) {
        diag->neg_payments++;
    }

    const u128 old_e = static_cast<u128>(abs_i64_to_u64(h[0])) *
                           static_cast<u128>(abs_i64_to_u64(h[0])) +
                       static_cast<u128>(abs_i64_to_u64(h[1])) *
                           static_cast<u128>(abs_i64_to_u64(h[1]));
    const u128 new_e = static_cast<u128>(abs_i64_to_u64(z[0])) *
                           static_cast<u128>(abs_i64_to_u64(z[0])) +
                       static_cast<u128>(abs_i64_to_u64(z[1])) *
                           static_cast<u128>(abs_i64_to_u64(z[1]));

    SInt256 diff_e_s256{};
    if (new_e >= old_e) {
        diff_e_s256 = SInt256{false, mul_u128_u128_to_u256(new_e - old_e, static_cast<u128>(F_U64))};
    } else {
        diff_e_s256 = SInt256{true, mul_u128_u128_to_u256(old_e - new_e, static_cast<u128>(F_U64))};
    }
    const SInt256 C_s256{work < 0,
                         UInt256::shl(UInt256::from_u128(abs_i128_to_u128(work)), 65U)};

    if (!le_s256(diff_e_s256, C_s256)) {
        if (work < 0) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (diag != nullptr) {
            diag->clamp_writebacks++;
            if ((h[0] < 0LL && h[1] > 0LL) || (h[0] > 0LL && h[1] < 0LL)) {
                diag->opp_sign_writebacks++;
            }
        }
        const i128 dx = static_cast<i128>(z[0]) - static_cast<i128>(h[0]);
        const i128 dy = static_cast<i128>(z[1]) - static_cast<i128>(h[1]);
        const UInt256 dx2 = mul_u128_u128_to_u256(abs_i128_to_u128(dx), abs_i128_to_u128(dx));
        const UInt256 dy2 = mul_u128_u128_to_u256(abs_i128_to_u128(dy), abs_i128_to_u128(dy));
        UInt256 A_u256 = UInt256::zero();
        if (!add_u256_checked(dx2, dy2, A_u256)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const SInt256 hdx{(h[0] < 0LL) != (dx < 0),
                          mul_u128_u128_to_u256(static_cast<u128>(abs_i64_to_u64(h[0])),
                                                abs_i128_to_u128(dx))};
        const SInt256 hdy{(h[1] < 0LL) != (dy < 0),
                          mul_u128_u128_to_u256(static_cast<u128>(abs_i64_to_u64(h[1])),
                                                abs_i128_to_u128(dy))};
        SInt256 dot_s256{};
        if (!add_s256_checked(hdx, hdy, dot_s256)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const UInt256 rhs_u256 = UInt256::shl(UInt256::from_u128(abs_i128_to_u128(work)), 125U);
        const SInt256 rhs_s256{false, rhs_u256};

        uint64_t lo = 0ULL;
        uint64_t hi = D_U64;
        for (int step = 0; step < 30; ++step) {
            const uint64_t mid = lo + ((hi - lo) >> 1U);
            UInt256 t1_mag = UInt256::zero();
            if (!mul_u256_u64_checked(dot_s256.mag, mid << 31U, t1_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt256 t1{dot_s256.neg && !t1_mag.is_zero(), t1_mag};
            UInt256 t2_mag = UInt256::zero();
            if (!mul_u256_u64_checked(A_u256, mid * mid, t2_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt256 t2{false, t2_mag};
            SInt256 inner{};
            if (!add_s256_checked(t1, t2, inner)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            UInt256 lhs_mag = UInt256::zero();
            if (!mul_u256_u64_checked(inner.mag, F_U64, lhs_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt256 lhs{inner.neg && !lhs_mag.is_zero(), lhs_mag};
            if (le_s256(lhs, rhs_s256)) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        const i128 m_i = static_cast<i128>(lo);
        const i128 d_i = static_cast<i128>(D_U64);
        z[0] = static_cast<int64_t>((d_i * static_cast<i128>(h[0]) + m_i * dx) / d_i);
        z[1] = static_cast<int64_t>((d_i * static_cast<i128>(h[1]) + m_i * dy) / d_i);
    }

    // Lock 1 Mandatory Guard: UNCONDITIONAL fail-closed E1 postcondition (NEVER gated on diag!)
    const u128 fin_e = static_cast<u128>(abs_i64_to_u64(z[0])) *
                           static_cast<u128>(abs_i64_to_u64(z[0])) +
                       static_cast<u128>(abs_i64_to_u64(z[1])) *
                           static_cast<u128>(abs_i64_to_u64(z[1]));
    SInt256 fin_diff{};
    if (fin_e >= old_e) {
        fin_diff = SInt256{false, mul_u128_u128_to_u256(fin_e - old_e, static_cast<u128>(F_U64))};
    } else {
        fin_diff = SInt256{true, mul_u128_u128_to_u256(old_e - fin_e, static_cast<u128>(F_U64))};
    }
    if (!le_s256(fin_diff, C_s256)) {
        if (diag != nullptr) {
            diag->energy_violations++;
        }
        return V15_SIM_ARITH_OVERFLOW;
    }

    jp_q32 = z[0];
    jt_q32 = z[1];
    exec_px_out = exec_px;
    work_out = work;
    return V15_SIM_OK;
}

V15SimStatus ow2_execute_bar_no_decay_checked(int64_t &jp_q32, int64_t &jt_q32, int64_t open_px,
                                              int64_t adv_micro, uint64_t sigma_q32,
                                              uint64_t lam_p_q32, uint64_t lam_t_q32,
                                              int64_t q_filled, int64_t lower_px, int64_t upper_px,
                                              int64_t &exec_px_out, i128 &work_out,
                                              Ow2Diag *diag) noexcept {
    return ow2_execute_bar_no_decay_with_alpha_checked(
        jp_q32, jt_q32, open_px, adv_micro, sigma_q32, lam_p_q32, lam_t_q32, nullptr, q_filled,
        lower_px, upper_px, exec_px_out, work_out, diag);
}

V15SimStatus ow2_step_bar_standalone_checked(int64_t &jp_q32, int64_t &jt_q32, int64_t open_px,
                                             int64_t adv_micro, uint64_t sigma_q32,
                                             uint64_t lam_p_q32, uint64_t lam_t_q32,
                                             int64_t q_filled, uint64_t gamma_q32, int64_t lower_px,
                                             int64_t upper_px, int64_t &exec_px_out, i128 &work_out,
                                             Ow2Diag *diag) noexcept {
    if (gamma_q32 > Q32_ONE) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const i128 jt_prod = static_cast<i128>(jt_q32) * static_cast<i128>(gamma_q32);
    int64_t ht = static_cast<int64_t>(jt_prod / static_cast<i128>(Q32_ONE));
    int64_t hp = jp_q32;
    const auto st = ow2_execute_bar_no_decay_checked(
        hp, ht, open_px, adv_micro, sigma_q32, lam_p_q32, lam_t_q32, q_filled, lower_px, upper_px,
        exec_px_out, work_out, diag);
    if (st == V15_SIM_OK) {
        jp_q32 = hp;
        jt_q32 = ht;
    }
    return st;
}

V15SimStatus ow2_compute_energy_femto_checked(uint32_t n_assets, const V15AssetStateV3 *assets,
                                              i128 &trans_energy_femto_out,
                                              i128 &total_energy_femto_out) noexcept {
    if (n_assets > 0U && assets == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    constexpr uint64_t F_U64 = static_cast<uint64_t>(FEMTO_SCALE);
    UInt256 sum_trans = UInt256::zero();
    UInt256 sum_total = UInt256::zero();
    for (uint32_t i = 0U; i < n_assets; ++i) {
        const u128 jt = static_cast<u128>(abs_i64_to_u64(assets[i].ow_trans_q32));
        const u128 jp = static_cast<u128>(abs_i64_to_u64(assets[i].ow_perm_q32));
        const u128 jt2 = jt * jt;
        const u128 jp2 = jp * jp;
        // floor(F * jt^2 / 2^65) and floor(F * (jp^2 + jt^2) / 2^65)
        const UInt256 f_jt2 = mul_u128_u128_to_u256(jt2, static_cast<u128>(F_U64));
        const UInt256 e_t = shr65_u256(f_jt2);
        const UInt256 f_jp2 = mul_u128_u128_to_u256(jp2, static_cast<u128>(F_U64));
        UInt256 f_sum = UInt256::zero();
        if (!add_u256_checked(f_jp2, f_jt2, f_sum)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const UInt256 e_all = shr65_u256(f_sum);
        if (!add_u256_checked(sum_trans, e_t, sum_trans) ||
            !add_u256_checked(sum_total, e_all, sum_total)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }
    if (!sum_trans.fits_u128() || !sum_total.fits_u128() ||
        sum_trans.low_u128() > static_cast<u128>(I128_MAX) ||
        sum_total.low_u128() > static_cast<u128>(I128_MAX)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    trans_energy_femto_out = static_cast<i128>(sum_trans.low_u128());
    total_energy_femto_out = static_cast<i128>(sum_total.low_u128());
    return V15_SIM_OK;
}

// ---------------------------------------------------------------------------
// Lock 2 Stage-2 Telescoping 3/2 Temporary Impact Work (UInt512 exact!)
// ---------------------------------------------------------------------------

V15SimStatus temp_impact_3_2_cum_work_femto_checked(int64_t ref_px_i64, int64_t r_ppb,
                                                    int64_t adv_micro, uint64_t v_micro,
                                                    i128 &work_femto_out) noexcept {
    work_femto_out = 0;
    if (ref_px_i64 <= 0LL || r_ppb < 0LL || adv_micro <= 0LL) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (r_ppb == 0LL || v_micro == 0ULL) {
        return V15_SIM_OK;
    }
    // W_temp(V) = ceil( sqrt( (p_ref * r_ppb)^2 * V^3 / (adv_micro * 10^18) ) )
    const u128 pr = static_cast<u128>(ref_px_i64) * static_cast<u128>(r_ppb);
    const UInt256 pr2 = mul_u128_u128_to_u256(pr, pr);
    const u128 v2 = static_cast<u128>(v_micro) * static_cast<u128>(v_micro);
    const UInt256 v3 = mul_u128_u128_to_u256(v2, static_cast<u128>(v_micro));
    const UInt512 num512 = mul_u256_u256_to_u512(pr2, v3);

    constexpr u128 SCALE_1E18 = static_cast<u128>(1'000'000'000ULL) * 1'000'000'000ULL;
    const u128 den128 = static_cast<u128>(adv_micro) * SCALE_1E18;

    UInt512 q512 = UInt512::zero();
    u128 r_div = 0;
    if (!divmod_u512_u128(num512, den128, q512, r_div) || !q512.fits_u256()) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    u128 s = 0;
    UInt256 r_sqrt = UInt256::zero();
    isqrt_u256_with_rem(q512.low_u256(), s, r_sqrt);
    // Exact ceiling: W = s iff (r_sqrt == 0 && r_div == 0), else s + 1!
    const bool exact_sq = r_sqrt.is_zero() && (r_div == 0);
    if (!exact_sq) {
        if (s >= static_cast<u128>(I128_MAX)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        s += u128{1};
    }
    if (s > static_cast<u128>(I128_MAX)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    work_femto_out = static_cast<i128>(s);
    return V15_SIM_OK;
}

V15SimStatus temp_impact_3_2_delta_work_femto_checked(int64_t ref_px_i64, int64_t r_ppb,
                                                      int64_t adv_micro, uint64_t v_used_micro,
                                                      uint64_t abs_q_micro,
                                                      i128 &delta_femto_out) noexcept {
    delta_femto_out = 0;
    if (abs_q_micro == 0ULL || r_ppb == 0LL) {
        return V15_SIM_OK;
    }
    if (v_used_micro > std::numeric_limits<uint64_t>::max() - abs_q_micro) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    i128 w_prev = 0;
    i128 w_next = 0;
    const auto s1 = temp_impact_3_2_cum_work_femto_checked(ref_px_i64, r_ppb, adv_micro,
                                                           v_used_micro, w_prev);
    if (s1 != V15_SIM_OK) {
        return s1;
    }
    const auto s2 = temp_impact_3_2_cum_work_femto_checked(ref_px_i64, r_ppb, adv_micro,
                                                           v_used_micro + abs_q_micro, w_next);
    if (s2 != V15_SIM_OK) {
        return s2;
    }
    if (w_next < w_prev) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    delta_femto_out = w_next - w_prev;
    return V15_SIM_OK;
}

}  // namespace mars_titan::v15::wave4

// ---------------------------------------------------------------------------
// Extern "C" Wave 4 Simulator Entrypoints (Stage 1 & Stage 2)
// ---------------------------------------------------------------------------
extern "C" {

void v15_wave4_get_abi_layout(mars_titan::v15::wave4::V15Wave4AbiLayout *out_layout) {
    if (out_layout == nullptr) {
        return;
    }
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    out_layout->sizeof_asset_v3 = static_cast<uint32_t>(sizeof(V15AssetStateV3));
    out_layout->sizeof_bar_v3 = static_cast<uint32_t>(sizeof(V15BarInputV3));
    out_layout->sizeof_account_v3 = static_cast<uint32_t>(sizeof(V15AccountStateV3));
    out_layout->sizeof_account_ext_v3 = static_cast<uint32_t>(sizeof(V15AccountExtV3));
    out_layout->sizeof_trade_v3 = static_cast<uint32_t>(sizeof(V15TradeOutputV3));
    out_layout->sizeof_cfg_v3 = static_cast<uint32_t>(sizeof(V15StepConfigV3));
    out_layout->sizeof_bar_v3_ex = static_cast<uint32_t>(sizeof(V15BarInputV3Ex));
    out_layout->sizeof_asset_v3_ex = static_cast<uint32_t>(sizeof(V15AssetStateV3Ex));
    out_layout->sizeof_cfg_v3_ex = static_cast<uint32_t>(sizeof(V15StepConfigV3Ex));
    out_layout->sizeof_account_w4_ext = static_cast<uint32_t>(sizeof(V15AccountWave4Ext));
}

int32_t v15_wave4_ow2_step_bar_standalone(int64_t *jp_q32, int64_t *jt_q32, int64_t open_px,
                                          int64_t adv_micro, uint64_t sigma_q32,
                                          uint64_t lam_p_q32, uint64_t lam_t_q32, int64_t q_filled,
                                          uint64_t gamma_q32, int64_t lower_px, int64_t upper_px,
                                          int64_t *exec_px_out,
                                          mars_titan::v15::V15I128Wire *work_out) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    if (jp_q32 == nullptr || jt_q32 == nullptr || exec_px_out == nullptr || work_out == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    i128 work = 0;
    const auto st = ow2_step_bar_standalone_checked(*jp_q32, *jt_q32, open_px, adv_micro, sigma_q32,
                                                    lam_p_q32, lam_t_q32, q_filled, gamma_q32,
                                                    lower_px, upper_px, *exec_px_out, work);
    if (st == V15_SIM_OK) {
        *work_out = V15I128Wire::from_i128(work);
    }
    return static_cast<int32_t>(st);
}

int32_t v15_wave4_ow2_energy_femto(uint32_t n_assets,
                                   const mars_titan::v15::V15AssetStateV3 *assets,
                                   mars_titan::v15::V15I128Wire *trans_energy_out,
                                   mars_titan::v15::V15I128Wire *total_energy_out) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    if (trans_energy_out == nullptr || total_energy_out == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    i128 te = 0;
    i128 ae = 0;
    const auto st = ow2_compute_energy_femto_checked(n_assets, assets, te, ae);
    if (st == V15_SIM_OK) {
        *trans_energy_out = V15I128Wire::from_i128(te);
        *total_energy_out = V15I128Wire::from_i128(ae);
    }
    return static_cast<int32_t>(st);
}

int32_t v15_wave4_ow2_pretrade_overhang(int64_t jp_q32, int64_t jt_q32, int64_t open_px,
                                        int64_t adv_micro, uint64_t sigma_q32, uint64_t lam_p_q32,
                                        uint64_t lam_t_q32, uint64_t gamma_q32,
                                        double *overhang_f64_out) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    if (overhang_f64_out == nullptr || open_px <= 0LL || adv_micro <= 0LL ||
        gamma_q32 > Q32_ONE) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const int64_t hp = jp_q32;
    const int64_t ht = static_cast<int64_t>(
        (static_cast<i128>(jt_q32) * static_cast<i128>(gamma_q32)) / static_cast<i128>(Q32_ONE));
    u128 alpha_p = 0;
    u128 alpha_t = 0;
    if (ow2_compute_alpha_q64_checked(open_px, adv_micro, sigma_q32, lam_p_q32, alpha_p) !=
            V15_SIM_OK ||
        ow2_compute_alpha_q64_checked(open_px, adv_micro, sigma_q32, lam_t_q32, alpha_t) !=
            V15_SIM_OK) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const double scale_inv = std::ldexp(1.0, -96);
    const double ap_d = static_cast<double>(alpha_p);
    const double at_d = static_cast<double>(alpha_t);
    *overhang_f64_out = (ap_d * static_cast<double>(hp) + at_d * static_cast<double>(ht)) * scale_inv;
    return V15_SIM_OK;
}

int32_t v15_wave4_temp_impact_3_2_work_femto(int64_t ref_px_i64, int64_t r_ppb, int64_t adv_micro,
                                             uint64_t v_used_micro, uint64_t abs_q_micro,
                                             mars_titan::v15::V15I128Wire *delta_femto_out) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    if (delta_femto_out == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    i128 d = 0;
    const auto st = temp_impact_3_2_delta_work_femto_checked(ref_px_i64, r_ppb, adv_micro,
                                                             v_used_micro, abs_q_micro, d);
    if (st == V15_SIM_OK) {
        *delta_femto_out = V15I128Wire::from_i128(d);
    }
    return static_cast<int32_t>(st);
}

int32_t v15_step_world_v3_wave4(const mars_titan::v15::V15StepConfigV3 *cfg,
                                const mars_titan::v15::V15AssetStateV3 *prev_assets,
                                const mars_titan::v15::V15BarInputV3 *bars,
                                const int64_t *bar_low_px_i64,
                                const mars_titan::v15::V15AccountStateV3 *prev_account,
                                const mars_titan::v15::V15AccountExtV3 *prev_ext,
                                mars_titan::v15::V15FlatBookL2 *books,
                                mars_titan::v15::V15AssetStateV3 *next_assets,
                                mars_titan::v15::V15AccountStateV3 *next_account,
                                mars_titan::v15::V15AccountExtV3 *next_ext,
                                mars_titan::v15::V15TradeOutputV3 *trades,
                                const mars_titan::v15::wave4::V15StepConfigV3Ex *cfg_ex,
                                const mars_titan::v15::wave4::V15AssetStateV3Ex *prev_assets_ex,
                                const mars_titan::v15::wave4::V15BarInputV3Ex *bars_ex,
                                const mars_titan::v15::wave4::V15AccountWave4Ext *prev_w4_ext,
                                mars_titan::v15::wave4::V15AssetStateV3Ex *next_assets_ex,
                                mars_titan::v15::wave4::V15AccountWave4Ext *next_w4_ext) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;

    if (cfg == nullptr || prev_assets == nullptr || bars == nullptr || prev_account == nullptr ||
        next_assets == nullptr || next_account == nullptr || trades == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    // 0-bit frozen baseline delegation for legacy mode 0 / mode 1 when no Wave-4 inputs set!
    // NOTE: Output pointers (next_assets_ex / next_w4_ext) NEVER trigger Wave-4 engine mode.
    const bool has_stage2_inputs = (cfg_ex != nullptr) || (prev_assets_ex != nullptr) ||
                                   (bars_ex != nullptr) || (prev_w4_ext != nullptr);
    const bool use_wave4_engine =
        (cfg->ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2) || (cfg->reserved[0] != 0U) ||
        has_stage2_inputs;
    if (!use_wave4_engine) {
        const int32_t lst = v15_step_world_v3_ex(cfg, prev_assets, bars, bar_low_px_i64,
                                                 prev_account, prev_ext, books, next_assets,
                                                 next_account, next_ext, trades);
        if (lst == V15_SIM_OK) {
            if (next_w4_ext != nullptr) {
                std::memset(next_w4_ext, 0, sizeof(V15AccountWave4Ext));
            }
            if (next_assets_ex != nullptr) {
                for (uint32_t i = 0U; i < cfg->n_assets; ++i) {
                    std::memset(&next_assets_ex[i], 0, sizeof(V15AssetStateV3Ex));
                    next_assets_ex[i].base = next_assets[i];
                    next_assets_ex[i].last_market_mark_px_i64 =
                        next_assets[i].last_valid_mark_px_i64;
                    next_assets_ex[i].ssr_until_session_id = W4_SSR_UNSET_SESSION_ID;
                }
            }
        }
        return lst;
    }

    // Fail closed if Stage-2 Wave-4 engine entered with non-OW2 mode (prevents undecayed OW2!).
    if (cfg->ow_impact_mode != V15_OW_IMPACT_GATHERAL_Q64_OW2) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    const uint32_t n_assets = cfg->n_assets;
    if (n_assets == 0U || is_ts_sentinel_i64(cfg->decision_ts_ns) ||
        is_ts_sentinel_i64(cfg->open_ts_ns) || is_ts_sentinel_i64(cfg->close_ts_ns) ||
        (prev_account->has_committed_avail_ts != 0U &&
         is_ts_sentinel_i64(prev_account->last_committed_avail_ts_ns)) ||
        cfg->open_ts_ns < cfg->decision_ts_ns || cfg->close_ts_ns < cfg->open_ts_ns ||
        cfg->ow_impact_mode > V15_OW_IMPACT_GATHERAL_Q64_OW2 ||
        prev_account->cfg_ow_impact_mode > V15_OW_IMPACT_GATHERAL_Q64_OW2 ||
        cfg->margin_mode > V15_MARGIN_CRYPTO_PERP || cfg->max_leverage_x > 125U ||
        prev_account->margin_mode > V15_MARGIN_CRYPTO_PERP ||
        prev_account->max_leverage_x > 125U || prev_account->has_committed_avail_ts > 1U ||
        prev_account->is_bankrupt > 1U) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (prev_w4_ext != nullptr && prev_w4_ext->short_proceeds_femto.to_i128() < 0) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (cfg_ex != nullptr &&
        (cfg_ex->credit_rate_ppb < 0LL || cfg_ex->debit_rate_ppb < 0LL ||
         cfg_ex->short_collateral_rate_ppb == std::numeric_limits<int64_t>::min() ||
         cfg_ex->stale_haircut_ppb >= static_cast<uint64_t>(PRICE_TICK_SCALE))) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0U; i < n_assets; ++i) {
        const auto &a0 = prev_assets[i];
        const auto &b0 = bars[i];
        constexpr int64_t I64_MIN_V = std::numeric_limits<int64_t>::min();
        if (a0.market_id < V15_MARKET_US_EQ || a0.market_id > V15_MARKET_CRYPTO_24X7 ||
            a0.qty_micro == I64_MIN_V || a0.ow_trans_q32 == I64_MIN_V ||
            a0.ow_perm_q32 == I64_MIN_V || a0.lot_size_micro < 0LL || a0.min_order_micro < 0LL ||
            b0.adv_micro < 0LL || b0.sigma_q32 < 0LL || b0.borrow_rate_ppb < 0LL ||
            b0.buy_tax_ppb < 0LL || b0.sell_tax_ppb < 0LL || b0.commission_ppb < 0LL ||
            b0.dividend_px_i64 < 0LL || b0.delist_recovery_px_i64 < 0LL ||
            b0.max_part_qty_micro < V15_POV_CAP_ZERO_SENTINEL ||
            b0.target_delta_qty_micro == I64_MIN_V || b0.funding_rate_ppb == I64_MIN_V ||
            (b0.bar_tradability_bits & 0xF000U) != 0U) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        if (bars_ex != nullptr &&
            (bars_ex[i].half_spread_ppb < 0LL || bars_ex[i].half_spread_ppb >= PRICE_TICK_SCALE ||
             bars_ex[i].temp_impact_r_ppb < 0LL || bars_ex[i].recall_qty_micro < 0LL ||
             bars_ex[i].session_id < W4_MIN_VALID_SESSION_ID ||
             bars_ex[i].delist_shumway_tier > W4_SHUMWAY_MINUS_100)) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        if (prev_assets_ex != nullptr &&
            (prev_assets_ex[i].v_used_session_micro < 0LL ||
             prev_assets_ex[i].recall_pending_micro < 0LL)) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    }

    // Lock 1 Step-0 & mid-episode OW mode provenance + strict clock advancement guard!
    if (prev_account->has_committed_avail_ts != 0U) {
        if (cfg->decision_ts_ns < prev_account->last_committed_avail_ts_ns ||
            cfg->close_ts_ns <= prev_account->last_committed_avail_ts_ns ||
            cfg->ow_impact_mode != prev_account->cfg_ow_impact_mode) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    } else {
        if (prev_account->cfg_ow_impact_mode != 0U &&
            cfg->ow_impact_mode != prev_account->cfg_ow_impact_mode) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        // Reject uncommitted nonzero OW state when entering OW2 from mode 0/1!
        if (cfg->ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2 &&
            prev_account->cfg_ow_impact_mode != V15_OW_IMPACT_GATHERAL_Q64_OW2) {
            for (uint32_t i = 0U; i < n_assets; ++i) {
                if (prev_assets[i].ow_trans_q32 != 0LL || prev_assets[i].ow_perm_q32 != 0LL) {
                    return V15_SIM_INVALID_ARGUMENT;
                }
            }
        }
    }

    const uint32_t w4_flags =
        (cfg_ex != nullptr)
            ? cfg_ex->wave4_flags
            : (W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ);
    const bool en_temp_3_2 = (w4_flags & W4_FLAG_TEMP_3_2_IMPACT) != 0U;
    const bool en_seg_short = (w4_flags & W4_FLAG_SEGREGATED_SHORT_PROCEEDS) != 0U;
    const bool en_locate_recall = (w4_flags & W4_FLAG_LOCATE_RECALL_QUEUE) != 0U;
    const bool en_realistic_liq = (w4_flags & W4_FLAG_REALISTIC_FORCED_LIQ) != 0U;
    const uint64_t stale_haircut_ppb = (cfg_ex != nullptr) ? cfg_ex->stale_haircut_ppb : 0ULL;

    const uint8_t eff_margin_mode =
        (prev_account->has_committed_avail_ts != 0U && cfg->margin_mode == V15_MARGIN_AUTO)
            ? prev_account->margin_mode
            : cfg->margin_mode;
    const uint8_t eff_max_lev =
        (prev_account->has_committed_avail_ts != 0U && cfg->max_leverage_x == 0U)
            ? prev_account->max_leverage_x
            : cfg->max_leverage_x;

    // Working buffers (transactional: commit to outputs ONLY upon V15_SIM_OK!)
    // Compact 32B/asset companion state avoids copying 1520B V15AssetStateV3 inside V3Ex!
    struct AssetExCompact {
        int64_t last_market_mark_px_i64{0LL};
        int64_t v_used_session_micro{0LL};
        int64_t recall_pending_micro{0LL};
        int64_t ssr_until_session_id{W4_SSR_UNSET_SESSION_ID};
    };
    std::vector<V15AssetStateV3> work_assets(prev_assets, prev_assets + n_assets);
    std::vector<AssetExCompact> work_assets_ex(n_assets);
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (prev_assets_ex != nullptr) {
            work_assets_ex[i].last_market_mark_px_i64 = prev_assets_ex[i].last_market_mark_px_i64;
            work_assets_ex[i].v_used_session_micro = prev_assets_ex[i].v_used_session_micro;
            work_assets_ex[i].recall_pending_micro = prev_assets_ex[i].recall_pending_micro;
            int64_t init_ssr_until = prev_assets_ex[i].ssr_until_session_id;
            if (prev_account->has_committed_avail_ts == 0U && work_assets[i].ssr_countdown == 0U &&
                (init_ssr_until == 0LL || init_ssr_until == -1LL)) {
                init_ssr_until = W4_SSR_UNSET_SESSION_ID;
            }
            work_assets_ex[i].ssr_until_session_id = init_ssr_until;
        } else {
            work_assets_ex[i].last_market_mark_px_i64 = work_assets[i].last_valid_mark_px_i64;
            work_assets_ex[i].v_used_session_micro = 0LL;
            work_assets_ex[i].recall_pending_micro = 0LL;
            work_assets_ex[i].ssr_until_session_id = W4_SSR_UNSET_SESSION_ID;
        }
    }
    std::vector<V15FlatBookL2> work_books;
    if (books != nullptr) {
        work_books.assign(books, books + n_assets);
    }
    std::vector<V15TradeOutputV3> work_trades(n_assets);
    std::memset(work_trades.data(), 0, n_assets * sizeof(V15TradeOutputV3));
    for (uint32_t i = 0U; i < n_assets; ++i) {
        work_trades[i].reason = V15_EXEC_NO_ORDER;
    }

    i128 cash_femto = prev_account->cash_femto.to_i128();
    i128 receivable_femto = prev_account->receivable_femto.to_i128();
    i128 fees_femto = prev_account->fees_femto.to_i128();
    i128 turnover_femto = prev_account->turnover_femto.to_i128();
    i128 impact_femto = prev_account->realized_impact_femto.to_i128();
    uint8_t is_bankrupt = prev_account->is_bankrupt;
    uint8_t margin_call_active = 0U;

    i128 funding_pnl_femto = (prev_ext != nullptr) ? prev_ext->funding_pnl_femto.to_i128() : 0;
    i128 borrow_fees_femto = (prev_ext != nullptr) ? prev_ext->borrow_fees_femto.to_i128() : 0;
    i128 margin_int_femto = (prev_ext != nullptr) ? prev_ext->margin_interest_femto.to_i128() : 0;
    i128 div_cash_femto = (prev_ext != nullptr) ? prev_ext->div_cash_femto.to_i128() : 0;
    i128 ruin_writeoff_femto =
        (prev_ext != nullptr) ? prev_ext->realized_ruin_writeoff_femto.to_i128() : 0;

    i128 short_proceeds_femto =
        (prev_w4_ext != nullptr) ? prev_w4_ext->short_proceeds_femto.to_i128() : 0;
    i128 spread_cost_cum = (prev_w4_ext != nullptr) ? prev_w4_ext->spread_cost_femto.to_i128() : 0;
    i128 temp_impact_cum = (prev_w4_ext != nullptr) ? prev_w4_ext->temp_impact_femto.to_i128() : 0;
    i128 financing_net_cum =
        (prev_w4_ext != nullptr) ? prev_w4_ext->financing_net_femto.to_i128() : 0;
    uint64_t phase_receipt_bits = (prev_w4_ext != nullptr) ? prev_w4_ext->phase_receipt_bits : 0ULL;

    // Canonical asset_uid permutation order (Lock 3 B01 100% permutation invariance!)
    std::vector<uint32_t> order_by_uid(n_assets);
    for (uint32_t i = 0U; i < n_assets; ++i) {
        order_by_uid[i] = i;
    }
    std::sort(order_by_uid.begin(), order_by_uid.end(), [&](uint32_t a, uint32_t b) noexcept {
        if (work_assets[a].asset_uid != work_assets[b].asset_uid) {
            return work_assets[a].asset_uid < work_assets[b].asset_uid;
        }
        return a < b;
    });
    for (uint32_t k = 1U; k < n_assets; ++k) {
        if (work_assets[order_by_uid[k]].asset_uid ==
            work_assets[order_by_uid[k - 1U]].asset_uid) {
            return V15_SIM_INVALID_ARGUMENT;  // Duplicate asset_uid fail-closed!
        }
    }

    // -----------------------------------------------------------------------
    // Phase A: Bar Preparation (Single OW2 Decay, T+1 Unlock, Causal pre_mark_v!)
    // -----------------------------------------------------------------------
    const uint64_t gamma_q32 = exp_neg_q32(cfg->rho_ow_step_q32);
    std::vector<int64_t> pre_mark_v(n_assets, 0LL);
    std::vector<uint8_t> skip_delisted(n_assets, 0U);
    Wave4PortfolioLedger256 pre_led{};

    for (uint32_t i = 0U; i < n_assets; ++i) {
        auto &a = work_assets[i];
        auto &ax = work_assets_ex[i];
        const auto &bar = bars[i];

        if (bar.new_session_day != 0U) {
            if (a.market_id == V15_MARKET_CN_A) {
                a.locked_buy_qty_micro = 0LL;
                a.sellable_start_micro = (a.qty_micro > 0LL) ? a.qty_micro : 0LL;
            } else {
                a.sellable_start_micro = a.qty_micro;
            }
            ax.v_used_session_micro = 0LL;
        }

        // Lock 1 SINGLE DECAY OWNER: exact chronological trunc0 decay of ow_trans_q32 ONCE!
        if (cfg->ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2) {
            const i128 jt_prod = static_cast<i128>(a.ow_trans_q32) * static_cast<i128>(gamma_q32);
            a.ow_trans_q32 = static_cast<int64_t>(jt_prod / static_cast<i128>(Q32_ONE));
            if (!work_books.empty()) {
                work_books[i].ow_trans_q32 = a.ow_trans_q32;
                work_books[i].ow_perm_q32 = a.ow_perm_q32;
            }
        }

        if (a.delisted_permanently != 0U) {
            if (bar.allow_relist != 0U) {
                a.delisted_permanently = 0U;
                a.listing_epoch_id += 1ULL;
            } else {
                skip_delisted[i] = 1U;
                continue;
            }
        }

        a.tradability_bits = static_cast<uint16_t>(bar.bar_tradability_bits & 0x0FFFU);

        // Lock 4 P0-05 & W4A-CARBON-P0-04 FIX: STRICTLY CAUSAL pre_mark_v with uniform stale haircut!
        int64_t pm = 0LL;
        if (bar.open_px_i64 > 0LL) {
            pm = bar.open_px_i64;
        } else if (ax.last_market_mark_px_i64 > 0LL) {
            pm = apply_stale_mark_haircut_px(ax.last_market_mark_px_i64, a.qty_micro,
                                             stale_haircut_ppb);
        } else if (bar.prev_close_px_i64 > 0LL) {
            pm = apply_stale_mark_haircut_px(bar.prev_close_px_i64, a.qty_micro, stale_haircut_ppb);
        }
        pre_mark_v[i] = pm;

        if (a.qty_micro != 0LL) {
            if (pm <= 0LL) {
                return V15_SIM_UNVALUED_HOLDING;
            }
            if (!ledger256_add_pos(pre_led, a.market_id, a.qty_micro, pm)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
    }

    // Pre-step bankruptcy gate (strictly causal equity; respects enforce_margin_and_bankruptcy!)
    SInt256 pre_eq_s256 = SInt256::zero();
    if (!add_s256_checked(SInt256::from_i128(cash_femto), SInt256::from_i128(receivable_femto),
                          pre_eq_s256) ||
        !add_s256_checked(pre_eq_s256, pre_led.total_mtm, pre_eq_s256)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const bool pre_ruined =
        (is_bankrupt != 0U) ||
        ((cfg->enforce_margin_and_bankruptcy != 0U) && (pre_eq_s256.neg || pre_eq_s256.mag.is_zero()));
    // Round-4 Fix #3: Initialize bar_vol_used from carried same-session v_used_session_micro
    // (already reset to 0 in Phase A whenever bar.new_session_day != 0) so cumulative daily POV
    // across multiple same-session bars strictly satisfies v_used_session_micro <= max_part_qty!
    std::vector<int64_t> bar_vol_used(n_assets, 0LL);
    for (uint32_t i = 0U; i < n_assets; ++i) {
        bar_vol_used[i] = work_assets_ex[i].v_used_session_micro;
    }

    // Per-asset lazy cache for open-auction OW2 (alpha_p, alpha_t): avoids recomputing 256-bit
    // divmod + isqrt across Pass 1b / Pass 2 bisection / top-up / open commit (0-bit identical!).
    std::vector<uint8_t> open_alpha_ready(n_assets, 0U);
    std::vector<std::array<u128, 2>> open_alpha_cache(n_assets);
    auto get_open_alpha = [&](uint32_t idx) noexcept -> const u128 * {
        if (open_alpha_ready[idx] == 1U) {
            return open_alpha_cache[idx].data();
        }
        if (open_alpha_ready[idx] == 2U) {
            return nullptr;
        }
        const auto &bar = bars[idx];
        if (cfg->ow_impact_mode != V15_OW_IMPACT_GATHERAL_Q64_OW2 || bar.open_px_i64 <= 0LL ||
            bar.adv_micro <= 0LL || bar.sigma_q32 <= 0LL ||
            (cfg->ow_lambda_perm_q32 == 0ULL && cfg->ow_lambda_trans_q32 == 0ULL)) {
            open_alpha_cache[idx] = {0, 0};
            open_alpha_ready[idx] = 1U;
            return open_alpha_cache[idx].data();
        }
        u128 ap = 0;
        u128 at = 0;
        if (ow2_compute_alpha_q64_checked(bar.open_px_i64, bar.adv_micro,
                                          static_cast<uint64_t>(bar.sigma_q32),
                                          cfg->ow_lambda_perm_q32, ap) != V15_SIM_OK ||
            ow2_compute_alpha_q64_checked(bar.open_px_i64, bar.adv_micro,
                                          static_cast<uint64_t>(bar.sigma_q32),
                                          cfg->ow_lambda_trans_q32, at) != V15_SIM_OK) {
            open_alpha_ready[idx] = 2U;
            return nullptr;
        }
        open_alpha_cache[idx] = {ap, at};
        open_alpha_ready[idx] = 1U;
        return open_alpha_cache[idx].data();
    };

    auto apply_fill_commit = [&](uint32_t idx, int64_t qty_delta, int64_t ref_px,
                                 uint32_t reason_code, bool is_crypto_liq,
                                 Wave4PortfolioLedger256 &led,
                                 const std::vector<int64_t> &marks) noexcept -> V15SimStatus {
        if (qty_delta == 0LL) {
            return V15_SIM_OK;
        }
        auto &a = work_assets[idx];
        auto &ax = work_assets_ex[idx];
        const auto &bar = bars[idx];
        auto &tr = work_trades[idx];
        const int64_t hs_ppb = (bars_ex != nullptr) ? bars_ex[idx].half_spread_ppb : 0LL;
        const int64_t tr_ppb = (bars_ex != nullptr) ? bars_ex[idx].temp_impact_r_ppb : 0LL;
        V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[idx] : nullptr;

        Wave4FillResult fr{};
        const u128 *cached_alpha = (ref_px == bar.open_px_i64) ? get_open_alpha(idx) : nullptr;
        const auto fst = simulate_fill_wave4_checked(
            *cfg, bar, ref_px, qty_delta, hs_ppb, tr_ppb, en_temp_3_2, ax.v_used_session_micro,
            a.ow_trans_q32, a.ow_perm_q32, bk_ptr, bar.has_book_l2 != 0U, false, 1LL,
            std::numeric_limits<int64_t>::max(), true, fr, cached_alpha);
        if (fst != V15_SIM_OK) {
            return fst;
        }
        i128 fee_i = 0;
        const auto fe_st =
            compute_trade_fee_checked(bar, qty_delta, fr.signed_notional_femto, is_crypto_liq, fee_i);
        if (fe_st != V15_SIM_OK) {
            return fe_st;
        }

        const int64_t old_q = a.qty_micro;
        int64_t new_q = 0LL;
        const u128 abs_not = abs_i128_to_u128(fr.signed_notional_femto);
        if (abs_not > static_cast<u128>(I128_MAX) || !checked_add_i64(old_q, qty_delta, new_q) ||
            !checked_sub_i128(cash_femto, fr.signed_notional_femto, cash_femto) ||
            !checked_sub_i128(cash_femto, fee_i, cash_femto) ||
            !checked_add_i128(fees_femto, fee_i, fees_femto) ||
            !checked_add_i128(turnover_femto, static_cast<i128>(abs_not), turnover_femto) ||
            !checked_add_i128(impact_femto, fr.ow_work_femto, impact_femto) ||
            !checked_add_i128(spread_cost_cum, fr.spread_cost_femto, spread_cost_cum) ||
            !checked_add_i128(temp_impact_cum, fr.temp_cost_femto, temp_impact_cum)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const int64_t abs_dq = static_cast<int64_t>(abs_i64_to_u64(qty_delta));
        if (!checked_add_i64(bar_vol_used[idx], abs_dq, bar_vol_used[idx])) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        // Update 256-bit incremental portfolio ledger in O(1)!
        if (!ledger256_remove_pos(led, a.market_id, old_q, marks[idx]) ||
            !ledger256_add_pos(led, a.market_id, new_q, marks[idx])) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        // Variation-margin MTM reconciliation of segregated short proceeds (O(1), multi-asset exact)
        if (en_seg_short && !total_short_mkt_i128_checked(led, short_proceeds_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        a.qty_micro = new_q;
        if (a.market_id == V15_MARKET_CN_A) {
            if (qty_delta > 0LL) {
                if (!checked_add_i64(a.locked_buy_qty_micro, qty_delta, a.locked_buy_qty_micro)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            } else {
                const i128 rem_sell =
                    static_cast<i128>(a.sellable_start_micro) + static_cast<i128>(qty_delta);
                a.sellable_start_micro = (rem_sell > 0) ? static_cast<int64_t>(rem_sell) : 0LL;
            }
        } else {
            a.sellable_start_micro = new_q;
        }

        // Lock 4 P0-05: NEVER overwrite a.last_valid_mark_px_i64 or ax.last_market_mark_px_i64
        // with fr.exec_px_i64 (zero self-marking pump!).

        const int64_t prev_eqty = tr.exec_qty_micro;
        int64_t nxt_eqty = 0LL;
        i128 nxt_fee = 0;
        i128 nxt_not = 0;
        if (!checked_add_i64(prev_eqty, qty_delta, nxt_eqty) ||
            !checked_add_i128(tr.fee_femto.to_i128(), fee_i, nxt_fee) ||
            !checked_add_i128(tr.notional_femto.to_i128(), fr.signed_notional_femto, nxt_not)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        tr.exec_qty_micro = nxt_eqty;
        if (prev_eqty == 0LL) {
            tr.exec_px_i64 = fr.exec_px_i64;
        } else if (nxt_eqty == 0LL) {
            tr.exec_px_i64 = 0LL;
        } else {
            const i128 eff_num = (nxt_eqty > 0LL) ? nxt_not : -nxt_not;
            if (eff_num <= 0) {
                tr.exec_px_i64 = 1LL;
            } else {
                i128 cum_avg_px = 0;
                const uint64_t abs_net = abs_i64_to_u64(nxt_eqty);
                if (!round_ties_even_div_i128(eff_num, static_cast<i128>(abs_net), cum_avg_px) ||
                    cum_avg_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                tr.exec_px_i64 = (cum_avg_px > 1) ? static_cast<int64_t>(cum_avg_px) : 1LL;
            }
        }
        tr.fee_femto = V15I128Wire::from_i128(nxt_fee);
        tr.notional_femto = V15I128Wire::from_i128(nxt_not);
        tr.reason = reason_code;
        if (bars_ex != nullptr) {
            phase_receipt_bits |= static_cast<uint64_t>(bars_ex[idx].phase_flags);
        }
        return V15_SIM_OK;
    };

    if (pre_ruined) {
        is_bankrupt = 1U;
        margin_call_active = (prev_account->is_bankrupt == 0U) ? 1U : 0U;
        for (uint32_t idx : order_by_uid) {
            if (skip_delisted[idx] != 0U) {
                continue;
            }
            auto &a = work_assets[idx];
            if (a.qty_micro != 0LL && pre_mark_v[idx] > 0LL) {
                const i128 close_not = mul_i64_to_i128(-a.qty_micro, pre_mark_v[idx]);
                if (!checked_sub_i128(cash_femto, close_not, cash_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                a.qty_micro = 0LL;
                a.locked_buy_qty_micro = 0LL;
                a.sellable_start_micro = 0LL;
                work_trades[idx].reason = V15_EXEC_BANKRUPT_HALT;
            } else if (bars[idx].target_delta_qty_micro != 0LL) {
                work_trades[idx].reason = V15_EXEC_BANKRUPT_HALT;
            }
        }
        i128 rem_eq = 0;
        if (!checked_add_i128(cash_femto, receivable_femto, rem_eq)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (rem_eq < 0) {
            const i128 def = -rem_eq;
            if (!checked_add_i128(ruin_writeoff_femto, def, ruin_writeoff_femto)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
        cash_femto = 0;
        receivable_femto = 0;
        short_proceeds_femto = 0;
    } else {
        // -------------------------------------------------------------------
        // Phase B1: Legal Order Pre-Filtering + Mandatory Recall Queue
        // -------------------------------------------------------------------
        std::vector<int64_t> d_close(n_assets, 0LL);
        std::vector<int64_t> d_open(n_assets, 0LL);
        std::vector<uint32_t> reason_v(n_assets, V15_EXEC_NO_ORDER);
        std::vector<int64_t> recall_exec_v(n_assets, 0LL);

        for (uint32_t idx : order_by_uid) {
            if (skip_delisted[idx] != 0U) {
                continue;
            }
            auto &a = work_assets[idx];
            auto &ax = work_assets_ex[idx];
            const auto &bar = bars[idx];
            const uint16_t bits = a.tradability_bits;

            // Stage-2 mandatory short recall queue accumulation
            if (en_locate_recall && bars_ex != nullptr && bars_ex[idx].recall_qty_micro > 0LL) {
                if (!checked_add_i64(ax.recall_pending_micro, bars_ex[idx].recall_qty_micro,
                                     ax.recall_pending_micro)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            // Compute mandatory recall buy-in (bounded by short pos, lot size, & 5% ADV POV!)
            int64_t max_pov = std::numeric_limits<int64_t>::max();
            if (bar.max_part_qty_micro == V15_POV_CAP_ZERO_SENTINEL) {
                max_pov = 0LL;
            } else if (bar.max_part_qty_micro > 0LL) {
                max_pov = bar.max_part_qty_micro;
            }
            if (en_locate_recall && ax.recall_pending_micro > 0LL && a.qty_micro < 0LL &&
                (bits & TRAD_BIT_HALTED) == 0U && bar.open_px_i64 > 0LL &&
                (bits & TRAD_BIT_BUY_EXEC) != 0U) {
                const int64_t short_abs = static_cast<int64_t>(abs_i64_to_u64(a.qty_micro));
                const int64_t want_rec = std::min(ax.recall_pending_micro, short_abs);
                const int64_t avail_pov_rec =
                    (bar.max_part_qty_micro == 0LL)
                        ? std::numeric_limits<int64_t>::max()
                        : std::max<int64_t>(0LL, max_pov - bar_vol_used[idx]);
                const int64_t rec_cap = std::min(want_rec, avail_pov_rec);
                const uint64_t lot_u = resolve_lot_u64(a);
                const int64_t rec_fill =
                    (rec_cap == short_abs)
                        ? rec_cap
                        : static_cast<int64_t>((static_cast<uint64_t>(rec_cap) / lot_u) * lot_u);
                recall_exec_v[idx] = rec_fill;
                ax.recall_pending_micro -= rec_fill;
            }

            int64_t desired = bar.target_delta_qty_micro;
            // Deduplicate mandatory recall against user's positive cover intent (no long flip!)
            if (desired > 0LL && recall_exec_v[idx] > 0LL) {
                desired -= std::min(desired, recall_exec_v[idx]);
            }
            uint32_t rsn = (desired == 0LL) ? V15_EXEC_NO_ORDER : V15_EXEC_OK;

            // Round-4 Fix #2: Mandatory recall protection — never allow a same-bar sell/short to
            // erase a mandatory recall buy-in or open/deepen a short while recall_pending > 0!
            if (en_locate_recall && desired < 0LL &&
                (recall_exec_v[idx] > 0LL || ax.recall_pending_micro > 0LL)) {
                const int64_t max_long_close =
                    (recall_exec_v[idx] == 0LL && a.qty_micro > 0LL) ? a.qty_micro : 0LL;
                if (abs_i64_to_u64(desired) > static_cast<uint64_t>(max_long_close)) {
                    desired = -max_long_close;
                    rsn = V15_EXEC_NOT_SHORTABLE;
                }
            }

            if ((bits & TRAD_BIT_HALTED) != 0U || (desired != 0LL && bar.open_px_i64 <= 0LL)) {
                desired = 0LL;
                rsn = V15_EXEC_HALTED;
            } else if (desired > 0LL && (bits & TRAD_BIT_BUY_EXEC) == 0U) {
                desired = 0LL;
                rsn = V15_EXEC_SIDE_FORBIDDEN;
            } else if (desired < 0LL && (bits & TRAD_BIT_SELL_EXEC) == 0U) {
                desired = 0LL;
                rsn = V15_EXEC_SIDE_FORBIDDEN;
            } else if (desired != 0LL) {
                if (a.market_id == V15_MARKET_CN_A) {
                    if (desired < 0LL) {
                        const int64_t w_sell = static_cast<int64_t>(abs_i64_to_u64(desired));
                        const int64_t sold = cn_sellable_qty_micro(
                            w_sell, a.sellable_start_micro, a.lot_size_micro, a.min_order_micro,
                            a.odd_lot_exit);
                        if (sold == 0LL) {
                            rsn = (w_sell > a.sellable_start_micro) ? V15_EXEC_CN_T1_LOCKED
                                                                    : V15_EXEC_LOT_OR_MIN_REJECT;
                        }
                        desired = -sold;
                    } else {
                        const int64_t lot = static_cast<int64_t>(resolve_lot_u64(a));
                        int64_t r = (desired / lot) * lot;
                        if (r < a.min_order_micro) {
                            r = 0LL;
                            rsn = V15_EXEC_LOT_OR_MIN_REJECT;
                        }
                        desired = r;
                    }
                } else if (a.market_id == V15_MARKET_US_EQ) {
                    const int64_t sess_id = (bars_ex != nullptr) ? bars_ex[idx].session_id : 0LL;
                    const bool open_ssr =
                        (bar.open_px_i64 > 0LL && bar.prev_close_px_i64 > 0LL &&
                         static_cast<i128>(bar.open_px_i64) * 10 <=
                             static_cast<i128>(bar.prev_close_px_i64) * 9);
                    const bool ssr_on =
                        ((bits & TRAD_BIT_SSR_ACTIVE) != 0U) || (a.ssr_countdown > 0U) ||
                        open_ssr ||
                        (bars_ex != nullptr &&
                         ax.ssr_until_session_id != W4_SSR_UNSET_SESSION_ID &&
                         ax.ssr_until_session_id >= sess_id);
                    if (ssr_on && bar.uptick_flag == 0U && desired < 0LL) {
                        const int64_t max_sell = (a.qty_micro > 0LL) ? a.qty_micro : 0LL;
                        if (abs_i64_to_u64(desired) > static_cast<uint64_t>(max_sell)) {
                            desired = -max_sell;
                            rsn = V15_EXEC_SSR_BLOCKED;
                        }
                    }
                }

                if (desired < 0LL && (bits & TRAD_BIT_SHORTABLE) == 0U) {
                    const i128 proj = static_cast<i128>(a.qty_micro) + static_cast<i128>(desired);
                    if (proj < 0) {
                        const int64_t max_close = (a.qty_micro > 0LL) ? a.qty_micro : 0LL;
                        desired = -max_close;
                        rsn = V15_EXEC_NOT_SHORTABLE;
                    }
                }

                // Stage-2 locate_cap_micro gate on incremental short opening
                if (en_locate_recall && bars_ex != nullptr && bars_ex[idx].locate_cap_micro >= 0LL &&
                    desired < 0LL) {
                    const int64_t close_long = (a.qty_micro > 0LL) ? a.qty_micro : 0LL;
                    const int64_t abs_d = static_cast<int64_t>(abs_i64_to_u64(desired));
                    const int64_t new_short_req = (abs_d > close_long) ? (abs_d - close_long) : 0LL;
                    if (new_short_req > bars_ex[idx].locate_cap_micro) {
                        desired = -(close_long + bars_ex[idx].locate_cap_micro);
                        rsn = V15_EXEC_PARTIAL_CAP;
                    }
                }

                // Mandatory cumulative session POV cap (`5%` ADV `max_part_qty_micro`, incl. `-1` freeze!)
                if (desired != 0LL && bar.max_part_qty_micro != 0LL) {
                    const i128 used_plus_rec =
                        static_cast<i128>(bar_vol_used[idx]) + static_cast<i128>(recall_exec_v[idx]);
                    const int64_t rem_pov =
                        (static_cast<i128>(max_pov) > used_plus_rec)
                            ? static_cast<int64_t>(static_cast<i128>(max_pov) - used_plus_rec)
                            : 0LL;
                    const uint64_t abs_d = abs_i64_to_u64(desired);
                    if (abs_d > static_cast<uint64_t>(rem_pov)) {
                        const uint64_t lot_u = resolve_lot_u64(a);
                        const uint64_t c_u = (static_cast<uint64_t>(rem_pov) / lot_u) * lot_u;
                        const int64_t capped_d = (desired > 0LL) ? static_cast<int64_t>(c_u)
                                                                 : -static_cast<int64_t>(c_u);
                        desired = enforce_cn_min_order_qty(a, capped_d);
                        if (capped_d != 0LL && desired == 0LL) {
                            rsn = V15_EXEC_LOT_OR_MIN_REJECT;
                        } else if (rsn == V15_EXEC_OK) {
                            rsn = V15_EXEC_PARTIAL_CAP;
                        }
                    }
                }
            }

            reason_v[idx] = rsn;
            // Subtract mandatory recall already slated on short position before Pass 1a split
            const int64_t q_eff = a.qty_micro + recall_exec_v[idx];
            if (desired != 0LL) {
                if ((q_eff > 0LL && desired < 0LL)) {
                    const int64_t cl = std::min(q_eff, static_cast<int64_t>(abs_i64_to_u64(desired)));
                    d_close[idx] = -cl;
                    d_open[idx] = desired + cl;  // <= 0
                } else if (q_eff < 0LL && desired > 0LL) {
                    const int64_t cl =
                        std::min(static_cast<int64_t>(abs_i64_to_u64(q_eff)), desired);
                    d_close[idx] = cl;
                    d_open[idx] = desired - cl;  // >= 0
                } else {
                    d_open[idx] = desired;
                }
            }
        }

        // -------------------------------------------------------------------
        // Atomic Single-Commit Open Plan (Kills 25% Sign-Crossing OW2 Split Discount!)
        // Accumulate Pass 1a + Pass 1b (with convex ternary+binary backoff!) + Pass 2 + 1-lot
        // into open_dq[idx], evaluating every trial from untouched pre-open state, then commit ONCE!
        // -------------------------------------------------------------------
        std::vector<int64_t> open_dq(n_assets, 0LL);
        std::vector<uint32_t> open_reason(n_assets, V15_EXEC_NO_ORDER);
        std::vector<uint8_t> in_open_active(n_assets, 0U);
        std::vector<uint32_t> open_active;
        Wave4PortfolioLedger256 plan_led = pre_led;

        auto stage_open_delta = [&](uint32_t idx, int64_t add_dq, uint32_t rsn) noexcept -> bool {
            if (add_dq == 0LL) {
                return true;
            }
            const int64_t old_q = work_assets[idx].qty_micro + open_dq[idx];
            int64_t nxt_dq = 0LL;
            int64_t new_q = 0LL;
            if (!checked_add_i64(open_dq[idx], add_dq, nxt_dq) ||
                !checked_add_i64(work_assets[idx].qty_micro, nxt_dq, new_q)) {
                return false;
            }
            if (!ledger256_remove_pos(plan_led, work_assets[idx].market_id, old_q,
                                      pre_mark_v[idx]) ||
                !ledger256_add_pos(plan_led, work_assets[idx].market_id, new_q, pre_mark_v[idx])) {
                return false;
            }
            open_dq[idx] = nxt_dq;
            open_reason[idx] = rsn;
            if (in_open_active[idx] == 0U) {
                in_open_active[idx] = 1U;
                open_active.push_back(idx);
            }
            return true;
        };

        // Pass 1a: Stage mandatory recalls + per-asset position-closing slices
        for (uint32_t idx : order_by_uid) {
            if (skip_delisted[idx] != 0U) {
                continue;
            }
            if (recall_exec_v[idx] > 0LL) {
                if (!stage_open_delta(idx, recall_exec_v[idx], V15_EXEC_MARGIN_LIQUIDATION)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
            if (d_close[idx] != 0LL) {
                if (!stage_open_delta(idx, d_close[idx], reason_v[idx])) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }

        // Reusable O(K) scratch for evaluating combined pre-open -> (open_dq + extra) atomically!
        std::vector<int64_t> scratch_extra(n_assets, 0LL);
        std::vector<uint8_t> scratch_seen(n_assets, 0U);
        std::vector<uint32_t> eval_union;
        const SInt256 HUGE_DEFICIT{false, UInt256{{0ULL, 0ULL, 0ULL, (1ULL << 62U)}}};

        auto eval_open_plan_deficit = [&](const std::vector<uint32_t> &extra_idx,
                                          const std::vector<int64_t> &extra_deltas,
                                          bool &ok_out, SInt256 &deficit_out) noexcept
            -> V15SimStatus {
            ok_out = false;
            deficit_out = HUGE_DEFICIT;
            eval_union.clear();
            for (uint32_t idx : open_active) {
                scratch_seen[idx] = 1U;
                eval_union.push_back(idx);
            }
            for (std::size_t k = 0U; k < extra_idx.size(); ++k) {
                const uint32_t idx = extra_idx[k];
                scratch_extra[idx] = extra_deltas[k];
                if (scratch_seen[idx] == 0U) {
                    scratch_seen[idx] = 1U;
                    eval_union.push_back(idx);
                }
            }
            auto clear_scratch = [&]() noexcept {
                for (uint32_t idx : eval_union) {
                    scratch_seen[idx] = 0U;
                    scratch_extra[idx] = 0LL;
                }
            };

            i128 trial_cash = cash_femto;
            Wave4PortfolioLedger256 trial_led = pre_led;
            bool any_cash_mode_trade = false;
            for (uint32_t idx : eval_union) {
                int64_t dq = 0LL;
                if (!checked_add_i64(open_dq[idx], scratch_extra[idx], dq)) {
                    clear_scratch();
                    return V15_SIM_OK;
                }
                if (dq == 0LL) {
                    continue;
                }
                const auto &a = work_assets[idx];
                const auto &ax = work_assets_ex[idx];
                const auto &bar = bars[idx];
                const uint8_t amode = resolve_asset_margin_mode(eff_margin_mode, a.market_id);
                int64_t new_q = 0LL;
                if (!checked_add_i64(a.qty_micro, dq, new_q)) {
                    clear_scratch();
                    return V15_SIM_OK;
                }
                if (amode == V15_MARGIN_CASH) {
                    any_cash_mode_trade = true;
                    if (new_q < 0LL) {
                        clear_scratch();
                        return V15_SIM_OK;
                    }
                }
                int64_t tmp_ow_t = a.ow_trans_q32;
                int64_t tmp_ow_p = a.ow_perm_q32;
                int64_t tmp_v_used = ax.v_used_session_micro;
                const int64_t hs_ppb = (bars_ex != nullptr) ? bars_ex[idx].half_spread_ppb : 0LL;
                const int64_t tr_ppb = (bars_ex != nullptr) ? bars_ex[idx].temp_impact_r_ppb : 0LL;
                V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[idx] : nullptr;
                Wave4FillResult fr{};
                const auto fst = simulate_fill_wave4_checked(
                    *cfg, bar, bar.open_px_i64, dq, hs_ppb, tr_ppb, en_temp_3_2, tmp_v_used,
                    tmp_ow_t, tmp_ow_p, bk_ptr, bar.has_book_l2 != 0U, false, 1LL,
                    std::numeric_limits<int64_t>::max(), false, fr, get_open_alpha(idx));
                if (fst != V15_SIM_OK) {
                    clear_scratch();
                    return V15_SIM_OK;
                }
                i128 fee_i = 0;
                if (compute_trade_fee_checked(bar, dq, fr.signed_notional_femto, false, fee_i) !=
                        V15_SIM_OK ||
                    !checked_sub_i128(trial_cash, fr.signed_notional_femto, trial_cash) ||
                    !checked_sub_i128(trial_cash, fee_i, trial_cash) ||
                    !ledger256_remove_pos(trial_led, a.market_id, a.qty_micro, pre_mark_v[idx]) ||
                    !ledger256_add_pos(trial_led, a.market_id, new_q, pre_mark_v[idx])) {
                    clear_scratch();
                    return V15_SIM_OK;
                }
            }
            clear_scratch();

            SInt256 eq_s = SInt256::zero();
            if (!add_s256_checked(SInt256::from_i128(trial_cash),
                                  SInt256::from_i128(receivable_femto), eq_s) ||
                !add_s256_checked(eq_s, trial_led.total_mtm, eq_s)) {
                return V15_SIM_OK;
            }
            if (eq_s.neg || eq_s.mag.is_zero()) {
                return V15_SIM_OK;
            }
            if (any_cash_mode_trade) {
                i128 trial_sp = 0;
                if (en_seg_short && !total_short_mkt_i128_checked(trial_led, trial_sp)) {
                    return V15_SIM_OK;
                }
                i128 spendable = trial_cash;
                if (en_seg_short && !checked_sub_i128(trial_cash, trial_sp, spendable)) {
                    return V15_SIM_OK;
                }
                if (spendable < 0) {
                    return V15_SIM_OK;
                }
            }
            UInt256 init_req = UInt256::zero();
            UInt256 maint_unused = UInt256::zero();
            if (!compute_portfolio_margin_reqs_u256(eff_margin_mode, eff_max_lev, trial_led,
                                                    init_req, maint_unused)) {
                return V15_SIM_OK;
            }
            if (!sub_s256_checked(SInt256{false, init_req}, eq_s, deficit_out)) {
                deficit_out = HUGE_DEFICIT;
                return V15_SIM_OK;
            }
            ok_out = (deficit_out.neg || deficit_out.mag.is_zero());
            return V15_SIM_OK;
        };

        // Round-4 Fix #1 & #6: Exact O(1) incremental single-asset evaluator shared by BOTH
        // Pass 1b non-unimodal PM coordinate descent AND Pass 2 O(N) 1-lot remainder top-up!
        struct IncrementalPlanEval {
            SInt256 cash_s256{SInt256::zero()};
            Wave4PortfolioLedger256 led{};
            std::vector<i128> asset_not;
            std::vector<i128> asset_fee;
            std::vector<int64_t> staged_dq;
            std::vector<uint8_t> is_cash_trade;
            uint32_t cash_trade_cnt{0U};
        };

        auto init_incremental_plan = [&](IncrementalPlanEval &inc, bool &base_ok_out,
                                         SInt256 &base_def_out) noexcept -> bool {
            base_ok_out = false;
            base_def_out = HUGE_DEFICIT;
            inc.asset_not.assign(n_assets, 0);
            inc.asset_fee.assign(n_assets, 0);
            inc.staged_dq = open_dq;
            inc.is_cash_trade.assign(n_assets, 0U);
            inc.cash_trade_cnt = 0U;
            inc.led = pre_led;
            i128 cur_cash = cash_femto;
            for (uint32_t idx : open_active) {
                const int64_t dq = open_dq[idx];
                if (dq == 0LL) {
                    continue;
                }
                const auto &a = work_assets[idx];
                const auto &ax = work_assets_ex[idx];
                const auto &bar = bars[idx];
                const uint8_t amode = resolve_asset_margin_mode(eff_margin_mode, a.market_id);
                int64_t new_q = 0LL;
                if (!checked_add_i64(a.qty_micro, dq, new_q)) {
                    return false;
                }
                if (amode == V15_MARGIN_CASH) {
                    if (new_q < 0LL) {
                        return false;
                    }
                    inc.is_cash_trade[idx] = 1U;
                    inc.cash_trade_cnt += 1U;
                }
                int64_t tmp_ow_t = a.ow_trans_q32;
                int64_t tmp_ow_p = a.ow_perm_q32;
                int64_t tmp_v_used = ax.v_used_session_micro;
                const int64_t hs_ppb = (bars_ex != nullptr) ? bars_ex[idx].half_spread_ppb : 0LL;
                const int64_t tr_ppb = (bars_ex != nullptr) ? bars_ex[idx].temp_impact_r_ppb : 0LL;
                V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[idx] : nullptr;
                Wave4FillResult fr{};
                if (simulate_fill_wave4_checked(
                        *cfg, bar, bar.open_px_i64, dq, hs_ppb, tr_ppb, en_temp_3_2, tmp_v_used,
                        tmp_ow_t, tmp_ow_p, bk_ptr, bar.has_book_l2 != 0U, false, 1LL,
                        std::numeric_limits<int64_t>::max(), false, fr,
                        get_open_alpha(idx)) != V15_SIM_OK) {
                    return false;
                }
                i128 fee_i = 0;
                if (compute_trade_fee_checked(bar, dq, fr.signed_notional_femto, false, fee_i) !=
                        V15_SIM_OK ||
                    !checked_sub_i128(cur_cash, fr.signed_notional_femto, cur_cash) ||
                    !checked_sub_i128(cur_cash, fee_i, cur_cash) ||
                    !ledger256_remove_pos(inc.led, a.market_id, a.qty_micro, pre_mark_v[idx]) ||
                    !ledger256_add_pos(inc.led, a.market_id, new_q, pre_mark_v[idx])) {
                    return false;
                }
                inc.asset_not[idx] = fr.signed_notional_femto;
                inc.asset_fee[idx] = fee_i;
            }
            inc.cash_s256 = SInt256::from_i128(cur_cash);
            SInt256 eq_s = SInt256::zero();
            if (!add_s256_checked(inc.cash_s256, SInt256::from_i128(receivable_femto), eq_s) ||
                !add_s256_checked(eq_s, inc.led.total_mtm, eq_s)) {
                return true;
            }
            if (eq_s.neg || eq_s.mag.is_zero()) {
                return true;
            }
            if (inc.cash_trade_cnt > 0U) {
                i128 trial_sp = 0;
                if (en_seg_short && !total_short_mkt_i128_checked(inc.led, trial_sp)) {
                    return true;
                }
                i128 spendable = cur_cash;
                if (en_seg_short && !checked_sub_i128(cur_cash, trial_sp, spendable)) {
                    return true;
                }
                if (spendable < 0) {
                    return true;
                }
            }
            UInt256 init_req = UInt256::zero();
            UInt256 maint_unused = UInt256::zero();
            if (!compute_portfolio_margin_reqs_u256(eff_margin_mode, eff_max_lev, inc.led,
                                                    init_req, maint_unused)) {
                return true;
            }
            if (!sub_s256_checked(SInt256{false, init_req}, eq_s, base_def_out)) {
                base_def_out = HUGE_DEFICIT;
                return true;
            }
            base_ok_out = (base_def_out.neg || base_def_out.mag.is_zero());
            return true;
        };

        struct SingleAssetTrial {
            bool ok{false};
            SInt256 deficit{SInt256::zero()};
            SInt256 cash_s256{SInt256::zero()};
            Wave4PortfolioLedger256 led{};
            i128 new_not{0};
            i128 new_fee{0};
            uint8_t is_cash{0U};
        };

        auto eval_single_asset_delta = [&](const IncrementalPlanEval &inc, uint32_t idx,
                                           int64_t cand_total_dq,
                                           SingleAssetTrial &out) noexcept -> bool {
            out = SingleAssetTrial{};
            out.deficit = HUGE_DEFICIT;
            const auto &a = work_assets[idx];
            const auto &ax = work_assets_ex[idx];
            const auto &bar = bars[idx];
            const uint8_t amode = resolve_asset_margin_mode(eff_margin_mode, a.market_id);
            int64_t old_q_staged = 0LL;
            int64_t new_q = 0LL;
            if (!checked_add_i64(a.qty_micro, inc.staged_dq[idx], old_q_staged) ||
                !checked_add_i64(a.qty_micro, cand_total_dq, new_q)) {
                return false;
            }
            if (amode == V15_MARGIN_CASH && new_q < 0LL) {
                return false;
            }
            if (cand_total_dq != 0LL) {
                int64_t tmp_ow_t = a.ow_trans_q32;
                int64_t tmp_ow_p = a.ow_perm_q32;
                int64_t tmp_v_used = ax.v_used_session_micro;
                const int64_t hs_ppb = (bars_ex != nullptr) ? bars_ex[idx].half_spread_ppb : 0LL;
                const int64_t tr_ppb = (bars_ex != nullptr) ? bars_ex[idx].temp_impact_r_ppb : 0LL;
                V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[idx] : nullptr;
                Wave4FillResult fr{};
                if (simulate_fill_wave4_checked(
                        *cfg, bar, bar.open_px_i64, cand_total_dq, hs_ppb, tr_ppb, en_temp_3_2,
                        tmp_v_used, tmp_ow_t, tmp_ow_p, bk_ptr, bar.has_book_l2 != 0U, false, 1LL,
                        std::numeric_limits<int64_t>::max(), false, fr,
                        get_open_alpha(idx)) != V15_SIM_OK) {
                    return false;
                }
                i128 fee_i = 0;
                if (compute_trade_fee_checked(bar, cand_total_dq, fr.signed_notional_femto, false,
                                              fee_i) != V15_SIM_OK) {
                    return false;
                }
                out.new_not = fr.signed_notional_femto;
                out.new_fee = fee_i;
                out.is_cash = (amode == V15_MARGIN_CASH) ? 1U : 0U;
            }
            SInt256 c_wo = SInt256::zero();
            SInt256 c_after_not = SInt256::zero();
            SInt256 c_after_fee = SInt256::zero();
            i128 tmp_c1 = 0;
            i128 trial_cash = 0;
            if (!add_s256_checked(inc.cash_s256, SInt256::from_i128(inc.asset_not[idx]), c_wo) ||
                !add_s256_checked(c_wo, SInt256::from_i128(inc.asset_fee[idx]), c_wo) ||
                !sub_s256_checked(c_wo, SInt256::from_i128(out.new_not), c_after_not) ||
                !s256_to_i128_checked(c_after_not, tmp_c1) ||
                !sub_s256_checked(c_after_not, SInt256::from_i128(out.new_fee), c_after_fee) ||
                !s256_to_i128_checked(c_after_fee, trial_cash)) {
                return false;
            }
            out.cash_s256 = c_after_fee;
            out.led = inc.led;
            if (!ledger256_remove_pos(out.led, a.market_id, old_q_staged, pre_mark_v[idx]) ||
                !ledger256_add_pos(out.led, a.market_id, new_q, pre_mark_v[idx])) {
                return false;
            }
            SInt256 eq_s = SInt256::zero();
            if (!add_s256_checked(SInt256::from_i128(trial_cash),
                                  SInt256::from_i128(receivable_femto), eq_s) ||
                !add_s256_checked(eq_s, out.led.total_mtm, eq_s)) {
                return false;
            }
            if (eq_s.neg || eq_s.mag.is_zero()) {
                return false;
            }
            const bool any_cash =
                (inc.cash_trade_cnt - static_cast<uint32_t>(inc.is_cash_trade[idx]) +
                 static_cast<uint32_t>(out.is_cash)) > 0U;
            if (any_cash) {
                i128 trial_sp = 0;
                if (en_seg_short && !total_short_mkt_i128_checked(out.led, trial_sp)) {
                    return false;
                }
                i128 spendable = trial_cash;
                if (en_seg_short && !checked_sub_i128(trial_cash, trial_sp, spendable)) {
                    return false;
                }
                if (spendable < 0) {
                    return false;
                }
            }
            UInt256 init_req = UInt256::zero();
            UInt256 maint_unused = UInt256::zero();
            if (!compute_portfolio_margin_reqs_u256(eff_margin_mode, eff_max_lev, out.led,
                                                    init_req, maint_unused)) {
                return false;
            }
            if (!sub_s256_checked(SInt256{false, init_req}, eq_s, out.deficit)) {
                out.deficit = HUGE_DEFICIT;
                return false;
            }
            out.ok = (out.deficit.neg || out.deficit.mag.is_zero());
            return true;
        };

        auto commit_single_asset_delta = [&](IncrementalPlanEval &inc, uint32_t idx,
                                             int64_t cand_total_dq,
                                             const SingleAssetTrial &tr_state) noexcept {
            inc.cash_s256 = tr_state.cash_s256;
            inc.led = tr_state.led;
            inc.cash_trade_cnt = inc.cash_trade_cnt -
                                 static_cast<uint32_t>(inc.is_cash_trade[idx]) +
                                 static_cast<uint32_t>(tr_state.is_cash);
            inc.is_cash_trade[idx] = tr_state.is_cash;
            inc.asset_not[idx] = tr_state.new_not;
            inc.asset_fee[idx] = tr_state.new_fee;
            inc.staged_dq[idx] = cand_total_dq;
        };

        if (cfg->enforce_margin_and_bankruptcy == 0U) {
            for (uint32_t idx : order_by_uid) {
                if (skip_delisted[idx] == 0U && d_open[idx] != 0LL) {
                    if (!stage_open_delta(idx, d_open[idx], reason_v[idx])) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    d_open[idx] = 0LL;
                }
            }
        } else {
            // ---------------------------------------------------------------
            // Lock 3 Pass 1b: PM Net-Hedging Kink Slice + Convex Ternary/Binary Backoff!
            // ---------------------------------------------------------------
            for (uint8_t mk = V15_MARKET_US_EQ; mk <= V15_MARKET_CRYPTO_24X7; ++mk) {
                if (resolve_asset_margin_mode(eff_margin_mode, mk) != V15_MARGIN_PORTFOLIO) {
                    continue;
                }
                const uint32_t pm_max_lev = resolve_max_leverage(V15_MARGIN_PORTFOLIO, eff_max_lev);
                if (pm_max_lev <= 6U) {
                    continue;
                }
                const int cmp_ls = UInt256::cmp(plan_led.long_mkt[mk], plan_led.short_mkt[mk]);
                if (cmp_ls == 0) {
                    continue;
                }
                const bool need_short_hedge = (cmp_ls > 0);
                const UInt256 major =
                    need_short_hedge ? plan_led.long_mkt[mk] : plan_led.short_mkt[mk];
                const UInt256 minor =
                    need_short_hedge ? plan_led.short_mkt[mk] : plan_led.long_mkt[mk];
                UInt256 imb = UInt256::sub(major, minor);
                if (pm_max_lev < 20U) {
                    UInt256 num = UInt256::zero();
                    UInt256 cross = UInt256::zero();
                    u128 rem_u = 0;
                    const uint64_t k_num = static_cast<uint64_t>(15U * pm_max_lev - 100U);
                    const u128 k_den = static_cast<u128>(5U * pm_max_lev + 100U);
                    if (!mul_u256_u64_checked(major, k_num, num) ||
                        !divmod_u256_u128(num, k_den, cross, rem_u)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    if (UInt256::cmp(cross, minor) <= 0) {
                        continue;
                    }
                    const UInt256 valley_add = UInt256::sub(cross, minor);
                    if (UInt256::cmp(valley_add, imb) < 0) {
                        imb = valley_add;
                    }
                }
                std::vector<uint32_t> opp_idx;
                UInt256 opp_notional = UInt256::zero();
                for (uint32_t idx : order_by_uid) {
                    if (skip_delisted[idx] != 0U || work_assets[idx].market_id != mk) {
                        continue;
                    }
                    const int64_t dop = d_open[idx];
                    if ((need_short_hedge && dop < 0LL) || (!need_short_hedge && dop > 0LL)) {
                        const u128 an = static_cast<u128>(abs_i64_to_u64(dop)) *
                                        static_cast<u128>(bars[idx].open_px_i64);
                        if (!add_u256_checked(opp_notional, UInt256::from_u128(an), opp_notional)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        opp_idx.push_back(idx);
                    }
                }
                if (opp_idx.empty() || opp_notional.is_zero()) {
                    continue;
                }
                uint64_t alpha_flat = Q32_ONE;
                if (UInt256::cmp(imb, opp_notional) < 0) {
                    const UInt256 imb_sh = UInt256::shl(imb, 32U);
                    if (opp_notional.fits_u128()) {
                        UInt256 q_fl = UInt256::zero();
                        u128 rem_u = 0;
                        if (divmod_u256_u128(imb_sh, opp_notional.low_u128(), q_fl, rem_u) &&
                            q_fl.fits_u128()) {
                            alpha_flat = std::min(Q32_ONE, static_cast<uint64_t>(q_fl.low_u128()));
                        }
                    } else {
                        uint64_t lo_a = 0ULL;
                        uint64_t hi_a = Q32_ONE;
                        for (int b = 0; b < 32; ++b) {
                            const uint64_t mid = lo_a + ((hi_a - lo_a + 1ULL) >> 1U);
                            UInt256 prod = UInt256::zero();
                            if (mul_u256_u64_checked(opp_notional, mid, prod) &&
                                UInt256::cmp(prod, imb_sh) <= 0) {
                                lo_a = mid;
                            } else {
                                hi_a = mid - 1ULL;
                            }
                        }
                        alpha_flat = lo_a;
                    }
                }
                auto build_scaled_opp = [&](uint64_t alpha, std::vector<int64_t> &out_d) noexcept {
                    out_d.resize(opp_idx.size());
                    for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                        const uint32_t idx = opp_idx[k];
                        const uint64_t lot_u = resolve_lot_u64(work_assets[idx]);
                        out_d[k] = enforce_cn_min_order_qty(
                            work_assets[idx], scale_qty_q32_lot_floor(d_open[idx], alpha, lot_u));
                    }
                };
                std::vector<int64_t> hedge_deltas(opp_idx.size(), 0LL);
                build_scaled_opp(alpha_flat, hedge_deltas);
                UInt256 used_not = UInt256::zero();
                for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                    const uint32_t idx = opp_idx[k];
                    const u128 an = static_cast<u128>(abs_i64_to_u64(hedge_deltas[k])) *
                                    static_cast<u128>(bars[idx].open_px_i64);
                    add_u256_checked(used_not, UInt256::from_u128(an), used_not);
                }
                for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                    const uint32_t idx = opp_idx[k];
                    const uint64_t lot_u = resolve_lot_u64(work_assets[idx]);
                    const uint64_t step_u = (hedge_deltas[k] == 0LL)
                                                ? resolve_cn_initial_step_u64(work_assets[idx], lot_u)
                                                : lot_u;
                    const uint64_t rem_abs =
                        abs_i64_to_u64(d_open[idx]) - abs_i64_to_u64(hedge_deltas[k]);
                    if (rem_abs < step_u) {
                        continue;
                    }
                    const UInt256 one_not = UInt256::from_u128(
                        static_cast<u128>(step_u) * static_cast<u128>(bars[idx].open_px_i64));
                    UInt256 next_used = UInt256::zero();
                    if (add_u256_checked(used_not, one_not, next_used) &&
                        UInt256::cmp(next_used, imb) <= 0) {
                        hedge_deltas[k] += (d_open[idx] > 0LL) ? static_cast<int64_t>(step_u)
                                                               : -static_cast<int64_t>(step_u);
                        used_not = next_used;
                    }
                }
                bool hedge_ok = false;
                SInt256 h_def = HUGE_DEFICIT;
                const auto hst = eval_open_plan_deficit(opp_idx, hedge_deltas, hedge_ok, h_def);
                if (hst != V15_SIM_OK) {
                    return hst;
                }
                if (!hedge_ok && alpha_flat > 0ULL) {
                    // W4A-NEON-P0-04B FIX: Convex ternary search for feasible interior valley
                    // under quadratic OW2 impact/fees, followed by max-feasible binary search!
                    uint64_t lo_t = 0ULL;
                    uint64_t hi_t = alpha_flat;
                    uint64_t feasible_anchor = 0ULL;
                    bool found_anchor = false;
                    std::vector<int64_t> tmp1, tmp2, tmp_lo, tmp_hi;
                    for (int step = 0; step < 60 && hi_t - lo_t > 2ULL; ++step) {
                        const uint64_t third = (hi_t - lo_t) / 3ULL;
                        const uint64_t m1 = lo_t + third;
                        const uint64_t m2 = hi_t - third;
                        bool ok1 = false, ok2 = false;
                        SInt256 d1 = HUGE_DEFICIT, d2 = HUGE_DEFICIT;
                        build_scaled_opp(m1, tmp1);
                        build_scaled_opp(m2, tmp2);
                        eval_open_plan_deficit(opp_idx, tmp1, ok1, d1);
                        eval_open_plan_deficit(opp_idx, tmp2, ok2, d2);
                        if (ok2) {
                            found_anchor = true;
                            feasible_anchor = std::max(feasible_anchor, m2);
                        } else if (ok1) {
                            found_anchor = true;
                            feasible_anchor = std::max(feasible_anchor, m1);
                        }
                        if (le_s256(d1, d2)) {
                            hi_t = m2;
                        } else {
                            lo_t = m1;
                        }
                        if (tmp1 == tmp2) {
                            build_scaled_opp(lo_t, tmp_lo);
                            build_scaled_opp(hi_t, tmp_hi);
                            if (tmp_lo == tmp_hi) {
                                break;
                            }
                        }
                    }
                    const std::array<uint64_t, 3> end_cands = {lo_t, lo_t + ((hi_t - lo_t) >> 1U),
                                                               hi_t};
                    for (uint64_t a_cand : end_cands) {
                        bool ok_c = false;
                        SInt256 dc = HUGE_DEFICIT;
                        build_scaled_opp(a_cand, tmp1);
                        eval_open_plan_deficit(opp_idx, tmp1, ok_c, dc);
                        if (ok_c) {
                            found_anchor = true;
                            feasible_anchor = std::max(feasible_anchor, a_cand);
                        }
                    }
                    if (found_anchor) {
                        uint64_t blo = feasible_anchor;
                        uint64_t bhi = alpha_flat;
                        while (blo < bhi) {
                            const uint64_t mid = blo + ((bhi - blo + 1ULL) >> 1U);
                            bool ok_m = false;
                            SInt256 dm = HUGE_DEFICIT;
                            build_scaled_opp(mid, tmp1);
                            eval_open_plan_deficit(opp_idx, tmp1, ok_m, dm);
                            if (ok_m) {
                                blo = mid;
                            } else {
                                bhi = mid - 1ULL;
                            }
                        }
                        build_scaled_opp(blo, hedge_deltas);
                        hedge_ok = true;
                    }
                }
                // Round-4 Fix #6: Exact O(N) per-asset discrete coordinate-descent fallback when
                // 1D uniform ray search misses a non-unimodal integer-lot + OW2 valley!
                if (!hedge_ok && alpha_flat > 0ULL) {
                    IncrementalPlanEval cd_inc{};
                    bool cd_ok = false;
                    SInt256 cd_def = HUGE_DEFICIT;
                    if (init_incremental_plan(cd_inc, cd_ok, cd_def)) {
                        std::vector<int64_t> cd_deltas(opp_idx.size(), 0LL);
                        std::vector<uint64_t> cd_steps(opp_idx.size(), 0ULL);
                        UInt256 cd_used_not = UInt256::zero();

                        auto qty_from_step = [&](const V15AssetStateV3 &a_ref, int64_t target_d,
                                                 uint64_t step_k) noexcept -> int64_t {
                            if (step_k == 0ULL) {
                                return 0LL;
                            }
                            const uint64_t lot_u = resolve_lot_u64(a_ref);
                            const uint64_t init_u = resolve_cn_initial_step_u64(a_ref, lot_u);
                            const uint64_t mag = init_u + (step_k - 1ULL) * lot_u;
                            return (target_d > 0LL) ? static_cast<int64_t>(mag)
                                                    : -static_cast<int64_t>(mag);
                        };
                        auto max_step_for_qty = [&](const V15AssetStateV3 &a_ref,
                                                    uint64_t avail_abs) noexcept -> uint64_t {
                            const uint64_t lot_u = resolve_lot_u64(a_ref);
                            const uint64_t init_u = resolve_cn_initial_step_u64(a_ref, lot_u);
                            if (avail_abs < init_u) {
                                return 0ULL;
                            }
                            return 1ULL + ((avail_abs - init_u) / lot_u);
                        };
                        auto compute_hi_step = [&](std::size_t k_pos) noexcept -> uint64_t {
                            const uint32_t idx = opp_idx[k_pos];
                            const uint64_t px_u = static_cast<uint64_t>(bars[idx].open_px_i64);
                            const UInt256 cur_not = UInt256::from_u128(
                                static_cast<u128>(abs_i64_to_u64(cd_deltas[k_pos])) *
                                static_cast<u128>(px_u));
                            const UInt256 used_wo =
                                (UInt256::cmp(cd_used_not, cur_not) >= 0)
                                    ? UInt256::sub(cd_used_not, cur_not)
                                    : UInt256::zero();
                            if (UInt256::cmp(imb, used_wo) <= 0) {
                                return 0ULL;
                            }
                            const UInt256 rem_imb = UInt256::sub(imb, used_wo);
                            UInt256 q_imb = UInt256::zero();
                            u128 rem_u = 0;
                            uint64_t max_abs = abs_i64_to_u64(d_open[idx]);
                            if (divmod_u256_u128(rem_imb, static_cast<u128>(px_u), q_imb, rem_u) &&
                                q_imb.fits_u128() && q_imb.low_u128() < static_cast<u128>(max_abs)) {
                                max_abs = static_cast<uint64_t>(q_imb.low_u128());
                            }
                            return max_step_for_qty(work_assets[idx], max_abs);
                        };

                        const int max_sweeps = (opp_idx.size() > 1U) ? 2 : 1;
                        for (int sweep = 0; sweep < max_sweeps; ++sweep) {
                            bool any_improved = false;
                            for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                                const uint32_t idx = opp_idx[k];
                                const uint64_t hi_m = compute_hi_step(k);
                                if (hi_m == 0ULL) {
                                    continue;
                                }
                                uint64_t best_m = cd_steps[k];
                                SInt256 best_def = cd_def;
                                bool best_ok = cd_ok;
                                SingleAssetTrial best_trial{};
                                bool have_best_trial = false;

                                auto eval_m = [&](uint64_t m_val, SingleAssetTrial &tr_o) noexcept {
                                    const int64_t dq_k =
                                        qty_from_step(work_assets[idx], d_open[idx], m_val);
                                    int64_t tot_dq = 0LL;
                                    if (!checked_add_i64(open_dq[idx], dq_k, tot_dq)) {
                                        tr_o = SingleAssetTrial{};
                                        tr_o.deficit = HUGE_DEFICIT;
                                        return;
                                    }
                                    eval_single_asset_delta(cd_inc, idx, tot_dq, tr_o);
                                };
                                auto consider_m = [&](uint64_t m_val,
                                                      const SingleAssetTrial &tr_c) noexcept {
                                    if (lt_s256(tr_c.deficit, best_def)) {
                                        best_m = m_val;
                                        best_def = tr_c.deficit;
                                        best_ok = tr_c.ok;
                                        best_trial = tr_c;
                                        have_best_trial = true;
                                    }
                                };

                                uint64_t lo_m = 0ULL;
                                uint64_t hi_cur = hi_m;
                                for (int stp = 0; stp < 60 && hi_cur - lo_m > 2ULL; ++stp) {
                                    const uint64_t third = (hi_cur - lo_m) / 3ULL;
                                    const uint64_t m1 = lo_m + third;
                                    const uint64_t m2 = hi_cur - third;
                                    SingleAssetTrial tr1{}, tr2{};
                                    eval_m(m1, tr1);
                                    eval_m(m2, tr2);
                                    consider_m(m1, tr1);
                                    consider_m(m2, tr2);
                                    if (le_s256(tr1.deficit, tr2.deficit)) {
                                        hi_cur = m2;
                                    } else {
                                        lo_m = m1;
                                    }
                                }
                                const std::array<uint64_t, 4> cands_m = {
                                    0ULL, lo_m, lo_m + ((hi_cur - lo_m) >> 1U), hi_cur};
                                for (uint64_t mc : cands_m) {
                                    SingleAssetTrial tr_c{};
                                    eval_m(mc, tr_c);
                                    consider_m(mc, tr_c);
                                }
                                if (have_best_trial && best_m != cd_steps[k]) {
                                    const int64_t old_dq_k = cd_deltas[k];
                                    const int64_t new_dq_k =
                                        qty_from_step(work_assets[idx], d_open[idx], best_m);
                                    const uint64_t px_u =
                                        static_cast<uint64_t>(bars[idx].open_px_i64);
                                    const UInt256 old_not = UInt256::from_u128(
                                        static_cast<u128>(abs_i64_to_u64(old_dq_k)) *
                                        static_cast<u128>(px_u));
                                    const UInt256 new_not = UInt256::from_u128(
                                        static_cast<u128>(abs_i64_to_u64(new_dq_k)) *
                                        static_cast<u128>(px_u));
                                    cd_used_not =
                                        (UInt256::cmp(cd_used_not, old_not) >= 0)
                                            ? UInt256::sub(cd_used_not, old_not)
                                            : UInt256::zero();
                                    add_u256_checked(cd_used_not, new_not, cd_used_not);
                                    cd_deltas[k] = new_dq_k;
                                    cd_steps[k] = best_m;
                                    cd_def = best_def;
                                    cd_ok = best_ok;
                                    commit_single_asset_delta(cd_inc, idx,
                                                              open_dq[idx] + new_dq_k, best_trial);
                                    any_improved = true;
                                }
                            }
                            if (cd_ok || !any_improved) {
                                break;
                            }
                        }

                        if (cd_ok) {
                            // Maximize feasible hedge volume in canonical asset_uid order!
                            for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                                const uint32_t idx = opp_idx[k];
                                const uint64_t hi_m = compute_hi_step(k);
                                if (cd_steps[k] >= hi_m) {
                                    continue;
                                }
                                uint64_t blo = cd_steps[k];
                                uint64_t bhi = hi_m;
                                SingleAssetTrial best_tr{};
                                bool expanded = false;
                                while (blo < bhi) {
                                    const uint64_t mid = blo + ((bhi - blo + 1ULL) >> 1U);
                                    const int64_t dq_k =
                                        qty_from_step(work_assets[idx], d_open[idx], mid);
                                    int64_t tot_dq = 0LL;
                                    SingleAssetTrial tr_m{};
                                    if (checked_add_i64(open_dq[idx], dq_k, tot_dq) &&
                                        eval_single_asset_delta(cd_inc, idx, tot_dq, tr_m) &&
                                        tr_m.ok) {
                                        blo = mid;
                                        best_tr = tr_m;
                                        expanded = true;
                                    } else {
                                        bhi = mid - 1ULL;
                                    }
                                }
                                if (expanded && blo > cd_steps[k]) {
                                    const int64_t old_dq_k = cd_deltas[k];
                                    const int64_t new_dq_k =
                                        qty_from_step(work_assets[idx], d_open[idx], blo);
                                    const uint64_t px_u =
                                        static_cast<uint64_t>(bars[idx].open_px_i64);
                                    const UInt256 old_not = UInt256::from_u128(
                                        static_cast<u128>(abs_i64_to_u64(old_dq_k)) *
                                        static_cast<u128>(px_u));
                                    const UInt256 new_not = UInt256::from_u128(
                                        static_cast<u128>(abs_i64_to_u64(new_dq_k)) *
                                        static_cast<u128>(px_u));
                                    cd_used_not =
                                        (UInt256::cmp(cd_used_not, old_not) >= 0)
                                            ? UInt256::sub(cd_used_not, old_not)
                                            : UInt256::zero();
                                    add_u256_checked(cd_used_not, new_not, cd_used_not);
                                    cd_deltas[k] = new_dq_k;
                                    cd_steps[k] = blo;
                                    commit_single_asset_delta(cd_inc, idx,
                                                              open_dq[idx] + new_dq_k, best_tr);
                                }
                            }
                            hedge_deltas = cd_deltas;
                            hedge_ok = true;
                        }
                    }
                }
                if (hedge_ok) {
                    for (std::size_t k = 0U; k < opp_idx.size(); ++k) {
                        const uint32_t idx = opp_idx[k];
                        if (hedge_deltas[k] != 0LL) {
                            if (!stage_open_delta(idx, hedge_deltas[k], reason_v[idx])) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                            d_open[idx] -= hedge_deltas[k];
                        }
                    }
                }
            }

            // ---------------------------------------------------------------
            // Lock 3 Pass 2: Strictly Monotone 32-Step Q32 Bisection + 1-Lot Top-Up
            // ---------------------------------------------------------------
            std::vector<uint32_t> open_idx;
            std::vector<int64_t> open_full;
            for (uint32_t idx : order_by_uid) {
                if (skip_delisted[idx] == 0U && d_open[idx] != 0LL) {
                    open_idx.push_back(idx);
                    open_full.push_back(d_open[idx]);
                }
            }
            if (!open_idx.empty()) {
                bool full_ok = false;
                SInt256 def_unused = HUGE_DEFICIT;
                const auto fst = eval_open_plan_deficit(open_idx, open_full, full_ok, def_unused);
                if (fst != V15_SIM_OK) {
                    return fst;
                }
                if (full_ok) {
                    for (std::size_t k = 0U; k < open_idx.size(); ++k) {
                        if (!stage_open_delta(open_idx[k], open_full[k], reason_v[open_idx[k]])) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                    }
                } else {
                    std::vector<uint32_t> empty_i;
                    std::vector<int64_t> empty_d;
                    bool zero_ok = false;
                    if (eval_open_plan_deficit(empty_i, empty_d, zero_ok, def_unused) !=
                        V15_SIM_OK) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    std::vector<int64_t> best_deltas(open_idx.size(), 0LL);
                    if (zero_ok) {
                        uint64_t lo = 0ULL;
                        uint64_t hi = Q32_ONE;
                        std::vector<int64_t> mid_deltas(open_idx.size(), 0LL);
                        std::vector<int64_t> last_infeasible = open_full;
                        for (int step = 0; step < 32; ++step) {
                            const uint64_t mid = lo + ((hi - lo + 1ULL) >> 1U);
                            for (std::size_t k = 0U; k < open_idx.size(); ++k) {
                                const uint32_t idx = open_idx[k];
                                const uint64_t lot_u = resolve_lot_u64(work_assets[idx]);
                                mid_deltas[k] = enforce_cn_min_order_qty(
                                    work_assets[idx],
                                    scale_qty_q32_lot_floor(open_full[k], mid, lot_u));
                            }
                            bool mid_ok = false;
                            if (mid_deltas == best_deltas) {
                                mid_ok = true;
                            } else if (mid_deltas == last_infeasible) {
                                mid_ok = false;
                            } else {
                                const auto mst =
                                    eval_open_plan_deficit(open_idx, mid_deltas, mid_ok, def_unused);
                                if (mst != V15_SIM_OK) {
                                    return mst;
                                }
                            }
                            if (mid_ok) {
                                lo = mid;
                                best_deltas = mid_deltas;
                            } else {
                                hi = mid - 1ULL;
                                last_infeasible = mid_deltas;
                            }
                        }
                        for (std::size_t k = 0U; k < open_idx.size(); ++k) {
                            const uint32_t idx = open_idx[k];
                            if (best_deltas[k] != 0LL) {
                                if (!stage_open_delta(idx, best_deltas[k],
                                                      V15_EXEC_INSUFFICIENT_BUYING_POWER)) {
                                    return V15_SIM_ARITH_OVERFLOW;
                                }
                            } else if (open_dq[idx] == 0LL) {
                                work_trades[idx].reason = V15_EXEC_INSUFFICIENT_BUYING_POWER;
                            }
                        }
                        // Round-4 Fix #1: Exact O(N) 1-pass canonical asset_uid single-lot top-up!
                        // Uses O(1) incremental per-asset delta evaluation instead of O(N^2) re-eval!
                        IncrementalPlanEval top_inc{};
                        bool top_base_ok = false;
                        SInt256 top_base_def = HUGE_DEFICIT;
                        if (init_incremental_plan(top_inc, top_base_ok, top_base_def)) {
                            for (std::size_t k = 0U; k < open_idx.size(); ++k) {
                                const uint32_t idx = open_idx[k];
                                const uint64_t lot_u = resolve_lot_u64(work_assets[idx]);
                                const uint64_t step_u =
                                    (best_deltas[k] == 0LL && open_dq[idx] == 0LL)
                                        ? resolve_cn_initial_step_u64(work_assets[idx], lot_u)
                                        : lot_u;
                                const uint64_t rem_abs =
                                    abs_i64_to_u64(open_full[k]) - abs_i64_to_u64(best_deltas[k]);
                                if (rem_abs < step_u) {
                                    continue;
                                }
                                const int64_t one_d = (open_full[k] > 0LL)
                                                          ? static_cast<int64_t>(step_u)
                                                          : -static_cast<int64_t>(step_u);
                                int64_t cand_tot_dq = 0LL;
                                SingleAssetTrial tr_top{};
                                if (checked_add_i64(open_dq[idx], one_d, cand_tot_dq) &&
                                    eval_single_asset_delta(top_inc, idx, cand_tot_dq, tr_top) &&
                                    tr_top.ok) {
                                    if (!stage_open_delta(idx, one_d,
                                                          V15_EXEC_INSUFFICIENT_BUYING_POWER)) {
                                        return V15_SIM_ARITH_OVERFLOW;
                                    }
                                    commit_single_asset_delta(top_inc, idx, cand_tot_dq, tr_top);
                                }
                            }
                        }
                    } else {
                        for (uint32_t idx : open_idx) {
                            if (open_dq[idx] == 0LL) {
                                work_trades[idx].reason = V15_EXEC_INSUFFICIENT_BUYING_POWER;
                            }
                        }
                    }
                }
            }
        }

        // SINGLE ATOMIC OPEN AUCTION COMMIT PER ASSET (ZERO same-bar OW2/fee/L2 splitting!)
        for (uint32_t idx : order_by_uid) {
            if (skip_delisted[idx] != 0U || open_dq[idx] == 0LL) {
                continue;
            }
            const auto cst = apply_fill_commit(idx, open_dq[idx], bars[idx].open_px_i64,
                                               open_reason[idx], false, pre_led, pre_mark_v);
            if (cst != V15_SIM_OK) {
                return cst;
            }
        }

        // Record reasons for non-traded rejected orders
        for (uint32_t i = 0U; i < n_assets; ++i) {
            if (work_trades[i].exec_qty_micro == 0LL && work_trades[i].reason == V15_EXEC_NO_ORDER) {
                work_trades[i].reason = reason_v[i];
            }
        }

        // -------------------------------------------------------------------
        // Phase B2: Close-of-Bar Market Mark, Terminal Delistings, Borrow/Funding/3-Rate & SSR
        // -------------------------------------------------------------------
        std::vector<int64_t> close_mark_v(n_assets, 0LL);
        Wave4PortfolioLedger256 close_led{};

        for (uint32_t idx : order_by_uid) {
            if (skip_delisted[idx] != 0U) {
                continue;
            }
            auto &a = work_assets[idx];
            auto &ax = work_assets_ex[idx];
            const auto &bar = bars[idx];

            // Terminal delisting settlement (exact explicit recovery OR Stage-2 Shumway tier!)
            if ((a.tradability_bits & TRAD_BIT_DELIST_TERMINAL) != 0U) {
                int64_t rec_px = bar.delist_recovery_px_i64;
                if (rec_px <= 0LL && bars_ex != nullptr &&
                    bars_ex[idx].delist_shumway_tier != W4_SHUMWAY_EXPLICIT) {
                    const int64_t base_m = (ax.last_market_mark_px_i64 > 0LL)
                                               ? ax.last_market_mark_px_i64
                                               : pre_mark_v[idx];
                    if (bars_ex[idx].delist_shumway_tier == W4_SHUMWAY_MINUS_30) {
                        rec_px = static_cast<int64_t>((static_cast<i128>(base_m) * 70) / 100);
                    } else if (bars_ex[idx].delist_shumway_tier == W4_SHUMWAY_MINUS_55) {
                        rec_px = static_cast<int64_t>((static_cast<i128>(base_m) * 45) / 100);
                    } else {
                        rec_px = 0LL;  // -100% total loss
                    }
                }
                if (a.qty_micro != 0LL) {
                    const i128 settle_cash = mul_i64_to_i128(a.qty_micro, rec_px);
                    if (!checked_add_i128(cash_femto, settle_cash, cash_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    a.qty_micro = 0LL;
                    a.locked_buy_qty_micro = 0LL;
                    a.sellable_start_micro = 0LL;
                }
                a.delisted_permanently = 1U;
                a.mark_is_stale = 0U;
                close_mark_v[idx] = rec_px;
                continue;
            }

            // Market close mark (NEVER self-marked from exec_px; uniform stale haircut!)
            int64_t cm = 0LL;
            if (bar.close_px_i64 > 0LL) {
                cm = bar.close_px_i64;
                a.last_valid_mark_px_i64 = bar.close_px_i64;
                ax.last_market_mark_px_i64 = bar.close_px_i64;
                a.mark_is_stale = 0U;
            } else if (ax.last_market_mark_px_i64 > 0LL) {
                cm = apply_stale_mark_haircut_px(ax.last_market_mark_px_i64, a.qty_micro,
                                                 stale_haircut_ppb);
                a.mark_is_stale = 1U;
            } else if (bar.prev_close_px_i64 > 0LL) {
                cm = apply_stale_mark_haircut_px(bar.prev_close_px_i64, a.qty_micro,
                                                 stale_haircut_ppb);
                a.mark_is_stale = 1U;
            }
            close_mark_v[idx] = cm;

            // Borrow fees on open short positions
            if (a.qty_micro < 0LL && cm > 0LL && bar.borrow_rate_ppb > 0LL) {
                const u128 snot = abs_i128_to_u128(mul_i64_to_i128(a.qty_micro, cm));
                u128 bfee = 0;
                if (!mul_div_u128_ppb(snot, static_cast<uint64_t>(bar.borrow_rate_ppb), bfee) ||
                    bfee > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 bf_i = static_cast<i128>(bfee);
                if (!checked_sub_i128(cash_femto, bf_i, cash_femto) ||
                    !checked_add_i128(fees_femto, bf_i, fees_femto) ||
                    !checked_add_i128(borrow_fees_femto, bf_i, borrow_fees_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            // Separated signed crypto perp funding (positive = paid, negative = received)
            if (a.qty_micro != 0LL && cm > 0LL && bar.funding_rate_ppb != 0LL) {
                const i128 pv = mul_i64_to_i128(a.qty_micro, cm);
                const u128 apv = abs_i128_to_u128(pv);
                const uint64_t abs_fr = abs_i64_to_u64(bar.funding_rate_ppb);
                u128 f_u = 0;
                if (!mul_div_u128_ppb(apv, abs_fr, f_u) || f_u > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const bool pays = (a.qty_micro > 0LL) == (bar.funding_rate_ppb > 0LL);
                const i128 f_signed = pays ? static_cast<i128>(f_u) : -static_cast<i128>(f_u);
                if (!checked_sub_i128(cash_femto, f_signed, cash_femto) ||
                    !checked_add_i128(funding_pnl_femto, f_signed, funding_pnl_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            // Dividends (cash ex-date simple accrual for Wave 4 Stage 1/2)
            if (a.qty_micro != 0LL && bar.dividend_px_i64 > 0LL) {
                const i128 d_amt = mul_i64_to_i128(a.qty_micro, bar.dividend_px_i64);
                if (!checked_add_i128(cash_femto, d_amt, cash_femto) ||
                    !checked_add_i128(div_cash_femto, d_amt, div_cash_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            // Update SEC Rule 201 SSR countdown & session_id horizon
            if (a.market_id == V15_MARKET_US_EQ) {
                const bool has_ex_low = (bars_ex != nullptr && bars_ex[idx].low_px_i64 > 0LL);
                const int64_t low_px =
                    has_ex_low ? bars_ex[idx].low_px_i64
                               : ((bar_low_px_i64 != nullptr) ? bar_low_px_i64[idx] : 0LL);
                const bool trig = bar_ssr_triggered(bar, low_px, has_ex_low || bar_low_px_i64 != nullptr);
                if (trig) {
                    a.ssr_countdown = 1U;
                    if (bars_ex != nullptr) {
                        if (!checked_add_i64(bars_ex[idx].session_id, 1LL,
                                             ax.ssr_until_session_id)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                    }
                } else if (bar.new_session_day != 0U && a.ssr_countdown > 0U) {
                    a.ssr_countdown = static_cast<uint8_t>(a.ssr_countdown - 1U);
                    if (a.ssr_countdown == 0U && bars_ex != nullptr &&
                        (ax.ssr_until_session_id == W4_SSR_UNSET_SESSION_ID ||
                         ax.ssr_until_session_id < bars_ex[idx].session_id)) {
                        ax.ssr_until_session_id = bars_ex[idx].session_id;
                    }
                }
            }

            if (a.qty_micro != 0LL) {
                if (cm <= 0LL) {
                    return V15_SIM_UNVALUED_HOLDING;
                }
                if (!ledger256_add_pos(close_led, a.market_id, a.qty_micro, cm)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }

        // Reconcile segregated short proceeds to exact post-delisting marked short liability (O(1))
        if (en_seg_short && !total_short_mkt_i128_checked(close_led, short_proceeds_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        // Stage-2 explicit 3-rate calendar financing accrual (credit / debit / short collateral)
        if (cfg_ex != nullptr && cfg_ex->calendar_days_accrual > 0U) {
            const uint64_t cdays = static_cast<uint64_t>(cfg_ex->calendar_days_accrual);
            constexpr u128 DEN_365_PPB = static_cast<u128>(365ULL) * PRICE_TICK_SCALE;
            const i128 sp_eff =
                en_seg_short ? std::max<i128>(0, short_proceeds_femto) : static_cast<i128>(0);
            i128 free_cash = 0;
            if (!checked_sub_i128(cash_femto, sp_eff, free_cash)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (free_cash > 0 && cfg_ex->credit_rate_ppb > 0LL) {
                const UInt256 num = mul_u128_u128_to_u256(
                    static_cast<u128>(free_cash),
                    static_cast<u128>(cfg_ex->credit_rate_ppb) * cdays);
                UInt256 q = UInt256::zero();
                u128 rem = 0;
                if (!divmod_u256_u128(num, DEN_365_PPB, q, rem) || !q.fits_u128() ||
                    q.low_u128() > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 earned = static_cast<i128>(q.low_u128());
                if (!checked_add_i128(cash_femto, earned, cash_femto) ||
                    !checked_sub_i128(financing_net_cum, earned, financing_net_cum)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            } else if (free_cash < 0 && cfg_ex->debit_rate_ppb > 0LL) {
                const UInt256 num = mul_u128_u128_to_u256(
                    abs_i128_to_u128(free_cash),
                    static_cast<u128>(cfg_ex->debit_rate_ppb) * cdays);
                UInt256 q = UInt256::zero();
                if (!ceil_div_u256_u128(num, DEN_365_PPB, q) || !q.fits_u128() ||
                    q.low_u128() > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 paid = static_cast<i128>(q.low_u128());
                if (!checked_sub_i128(cash_femto, paid, cash_femto) ||
                    !checked_add_i128(fees_femto, paid, fees_femto) ||
                    !checked_add_i128(margin_int_femto, paid, margin_int_femto) ||
                    !checked_add_i128(financing_net_cum, paid, financing_net_cum)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
            if (sp_eff > 0 && cfg_ex->short_collateral_rate_ppb != 0LL) {
                const uint64_t abs_r = abs_i64_to_u64(cfg_ex->short_collateral_rate_ppb);
                const UInt256 num = mul_u128_u128_to_u256(static_cast<u128>(sp_eff),
                                                          static_cast<u128>(abs_r) * cdays);
                UInt256 q = UInt256::zero();
                u128 rem = 0;
                if (!divmod_u256_u128(num, DEN_365_PPB, q, rem) || !q.fits_u128() ||
                    q.low_u128() > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 reb = static_cast<i128>(q.low_u128());
                if (cfg_ex->short_collateral_rate_ppb > 0LL) {
                    if (!checked_add_i128(cash_femto, reb, cash_femto) ||
                        !checked_sub_i128(financing_net_cum, reb, financing_net_cum)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                } else {
                    if (!checked_sub_i128(cash_femto, reb, cash_femto) ||
                        !checked_add_i128(fees_femto, reb, fees_femto) ||
                        !checked_add_i128(financing_net_cum, reb, financing_net_cum)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
            }
        }

        // -------------------------------------------------------------------
        // Phase C: Single-Sort O(N log N) Maintenance Liquidation w/ REAL Physics (Cures P15/P17!)
        // -------------------------------------------------------------------
        SInt256 post_eq_s = SInt256::zero();
        UInt256 init_unused = UInt256::zero();
        UInt256 maint_req = UInt256::zero();
        if (!add_s256_checked(SInt256::from_i128(cash_femto), SInt256::from_i128(receivable_femto),
                              post_eq_s) ||
            !add_s256_checked(post_eq_s, close_led.total_mtm, post_eq_s) ||
            !compute_portfolio_margin_reqs_u256(eff_margin_mode, eff_max_lev, close_led,
                                                init_unused, maint_req)) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        if (cfg->enforce_margin_and_bankruptcy != 0U) {
            if (!post_eq_s.neg && !post_eq_s.mag.is_zero() &&
                UInt256::cmp(post_eq_s.mag, maint_req) < 0) {
                margin_call_active = 1U;
                struct LiqItem {
                    u128 abs_not;
                    int64_t uid;
                    uint32_t idx;
                };
                std::vector<LiqItem> cands;
                cands.reserve(n_assets);
                for (uint32_t i = 0U; i < n_assets; ++i) {
                    const auto &a = work_assets[i];
                    const uint8_t am = resolve_asset_margin_mode(eff_margin_mode, a.market_id);
                    if (am == V15_MARGIN_CASH || a.qty_micro == 0LL || skip_delisted[i] != 0U ||
                        (a.tradability_bits & TRAD_BIT_HALTED) != 0U || close_mark_v[i] <= 0LL) {
                        continue;
                    }
                    // W4A-CARBON-P0-06: Respect limit-down SELL_EXEC & limit-up BUY_EXEC!
                    const bool exit_allowed = (a.qty_micro > 0LL)
                                                  ? ((a.tradability_bits & TRAD_BIT_SELL_EXEC) != 0U)
                                                  : ((a.tradability_bits & TRAD_BIT_BUY_EXEC) != 0U);
                    if (!exit_allowed) {
                        continue;
                    }
                    if (a.market_id == V15_MARKET_CN_A && a.sellable_start_micro <= 0LL) {
                        continue;
                    }
                    const u128 an =
                        abs_i128_to_u128(mul_i64_to_i128(a.qty_micro, close_mark_v[i]));
                    cands.push_back(LiqItem{an, a.asset_uid, i});
                }
                // SINGLE O(N log N) sort (replaces O(N^2 log N) inner rebuild!)
                std::sort(cands.begin(), cands.end(), [](const LiqItem &x, const LiqItem &y) {
                    if (x.abs_not != y.abs_not) {
                        return x.abs_not > y.abs_not;
                    }
                    return x.uid < y.uid;
                });

                for (const auto &c : cands) {
                    if (post_eq_s.neg || post_eq_s.mag.is_zero() ||
                        UInt256::cmp(post_eq_s.mag, maint_req) >= 0) {
                        break;
                    }
                    const auto &a = work_assets[c.idx];
                    const auto &bar = bars[c.idx];
                    const uint64_t lot_u = resolve_lot_u64(a);
                    uint64_t close_abs = abs_i64_to_u64(a.qty_micro);
                    if (a.market_id == V15_MARKET_CN_A) {
                        close_abs = std::min(close_abs,
                                             static_cast<uint64_t>(a.sellable_start_micro));
                    }
                    // Lock 4 P15/P0-11 & W4A-NEON-P0-02/CARBON-P0-06: Combined daily POV <= 5% ADV!
                    if (en_realistic_liq && bar.max_part_qty_micro != 0LL) {
                        if (bar.max_part_qty_micro == V15_POV_CAP_ZERO_SENTINEL) {
                            close_abs = 0ULL;
                        } else {
                            const int64_t rem_bar_pov =
                                std::max<int64_t>(0LL, bar.max_part_qty_micro - bar_vol_used[c.idx]);
                            close_abs = std::min(close_abs, static_cast<uint64_t>(rem_bar_pov));
                        }
                    }
                    close_abs = (close_abs / lot_u) * lot_u;
                    if (close_abs == 0ULL) {
                        continue;
                    }
                    const int64_t liq_delta = (a.qty_micro > 0LL)
                                                  ? -static_cast<int64_t>(close_abs)
                                                  : static_cast<int64_t>(close_abs);
                    const bool is_crypto = (a.market_id == V15_MARKET_CRYPTO_24X7);
                    // Execute through REAL Wave 4 fill physics (OW2 + half-spread + 3/2 + L2)!
                    const auto lst = apply_fill_commit(
                        c.idx, liq_delta, close_mark_v[c.idx], V15_EXEC_MARGIN_LIQUIDATION,
                        is_crypto, close_led, close_mark_v);
                    if (lst != V15_SIM_OK) {
                        return lst;
                    }
                    // O(1) recomputation of equity & maintenance requirement!
                    if (!add_s256_checked(SInt256::from_i128(cash_femto),
                                          SInt256::from_i128(receivable_femto), post_eq_s) ||
                        !add_s256_checked(post_eq_s, close_led.total_mtm, post_eq_s) ||
                        !compute_portfolio_margin_reqs_u256(eff_margin_mode, eff_max_lev,
                                                            close_led, init_unused, maint_req)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
            }

            if (post_eq_s.neg || post_eq_s.mag.is_zero()) {
                is_bankrupt = 1U;
                margin_call_active = 1U;
                for (uint32_t idx : order_by_uid) {
                    if (skip_delisted[idx] != 0U) {
                        continue;
                    }
                    auto &a = work_assets[idx];
                    if (a.qty_micro != 0LL && close_mark_v[idx] > 0LL) {
                        const i128 settle = mul_i64_to_i128(a.qty_micro, close_mark_v[idx]);
                        if (!checked_add_i128(cash_femto, settle, cash_femto)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        a.qty_micro = 0LL;
                        a.locked_buy_qty_micro = 0LL;
                        a.sellable_start_micro = 0LL;
                        work_trades[idx].reason = V15_EXEC_MARGIN_LIQUIDATION;
                    }
                }
                i128 rem_eq = 0;
                if (!checked_add_i128(cash_femto, receivable_femto, rem_eq)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                if (rem_eq < 0) {
                    if (!checked_add_i128(ruin_writeoff_femto, -rem_eq, ruin_writeoff_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
                cash_femto = 0;
                receivable_femto = 0;
                short_proceeds_femto = 0;
                close_led = Wave4PortfolioLedger256{};
            }
        }

        // Final exact 0-femto NAV = cash + receivable + total_mtm
        SInt256 nav_s = SInt256::zero();
        i128 nav_femto = 0;
        if (!add_s256_checked(SInt256::from_i128(cash_femto), SInt256::from_i128(receivable_femto),
                              nav_s) ||
            !add_s256_checked(nav_s, close_led.total_mtm, nav_s) ||
            !s256_to_i128_checked(nav_s, nav_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        next_account->nav_femto = V15I128Wire::from_i128(nav_femto);
    }

    if (is_bankrupt != 0U) {
        next_account->nav_femto = V15I128Wire::from_i128(0);
    }

    // Compute exact Lock 1 OW2 Gatheral stored energy snapshot
    i128 ow2_e_trans = 0;
    i128 ow2_e_total = 0;
    if (ow2_compute_energy_femto_checked(n_assets, work_assets.data(), ow2_e_trans, ow2_e_total) !=
        V15_SIM_OK) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    // Commit transactional outputs atomically
    std::memcpy(next_assets, work_assets.data(), n_assets * sizeof(V15AssetStateV3));
    std::memcpy(trades, work_trades.data(), n_assets * sizeof(V15TradeOutputV3));
    if (books != nullptr) {
        std::memcpy(books, work_books.data(), n_assets * sizeof(V15FlatBookL2));
    }
    if (next_assets_ex != nullptr) {
        for (uint32_t i = 0U; i < n_assets; ++i) {
            next_assets_ex[i].base = work_assets[i];
            next_assets_ex[i].last_market_mark_px_i64 = work_assets_ex[i].last_market_mark_px_i64;
            next_assets_ex[i].v_used_session_micro = work_assets_ex[i].v_used_session_micro;
            next_assets_ex[i].recall_pending_micro = work_assets_ex[i].recall_pending_micro;
            next_assets_ex[i].ssr_until_session_id = work_assets_ex[i].ssr_until_session_id;
        }
    }

    next_account->cash_femto = V15I128Wire::from_i128(cash_femto);
    next_account->receivable_femto = V15I128Wire::from_i128(receivable_femto);
    next_account->fees_femto = V15I128Wire::from_i128(fees_femto);
    next_account->turnover_femto = V15I128Wire::from_i128(turnover_femto);
    next_account->realized_impact_femto = V15I128Wire::from_i128(impact_femto);
    next_account->last_committed_avail_ts_ns = cfg->close_ts_ns;
    next_account->next_philox_step_idx = static_cast<uint64_t>(cfg->step_idx) + 1ULL;
    next_account->cfg_rho_ow_step_q32 = cfg->rho_ow_step_q32;
    next_account->cfg_rho_refill_q32 = cfg->rho_refill_q32;
    next_account->cfg_ow_lambda_trans_q32 = cfg->ow_lambda_trans_q32;
    next_account->cfg_ow_lambda_perm_q32 = cfg->ow_lambda_perm_q32;
    next_account->cfg_world_seed = cfg->world_seed;
    next_account->cfg_env_id = cfg->env_id;
    next_account->cfg_strict_depl_overflow = cfg->strict_depl_overflow;
    next_account->has_committed_avail_ts = 1U;
    next_account->cfg_enforce_margin_and_bankruptcy = cfg->enforce_margin_and_bankruptcy;
    next_account->margin_mode = eff_margin_mode;
    next_account->max_leverage_x = eff_max_lev;
    next_account->is_bankrupt = is_bankrupt;
    next_account->margin_call_active = margin_call_active;
    next_account->cfg_ow_impact_mode = cfg->ow_impact_mode;

    if (next_ext != nullptr) {
        next_ext->funding_pnl_femto = V15I128Wire::from_i128(funding_pnl_femto);
        next_ext->borrow_fees_femto = V15I128Wire::from_i128(borrow_fees_femto);
        next_ext->margin_interest_femto = V15I128Wire::from_i128(margin_int_femto);
        next_ext->div_cash_femto = V15I128Wire::from_i128(div_cash_femto);
        next_ext->realized_ruin_writeoff_femto = V15I128Wire::from_i128(ruin_writeoff_femto);
    }
    if (next_w4_ext != nullptr) {
        next_w4_ext->short_proceeds_femto = V15I128Wire::from_i128(short_proceeds_femto);
        next_w4_ext->ow2_energy_trans_femto = V15I128Wire::from_i128(ow2_e_trans);
        next_w4_ext->ow2_energy_total_femto = V15I128Wire::from_i128(ow2_e_total);
        next_w4_ext->spread_cost_femto = V15I128Wire::from_i128(spread_cost_cum);
        next_w4_ext->temp_impact_femto = V15I128Wire::from_i128(temp_impact_cum);
        next_w4_ext->financing_net_femto = V15I128Wire::from_i128(financing_net_cum);
        next_w4_ext->phase_receipt_bits = phase_receipt_bits;
        next_w4_ext->reserved = 0ULL;
    }
    return V15_SIM_OK;
}

void v15_wave4_sha256_state_digest(uint32_t n_assets,
                                   const mars_titan::v15::V15AssetStateV3 *assets,
                                   const mars_titan::v15::V15AccountStateV3 *account,
                                   const mars_titan::v15::V15AccountExtV3 *ext,
                                   const mars_titan::v15::V15TradeOutputV3 *trades,
                                   const mars_titan::v15::wave4::V15AccountWave4Ext *w4_ext,
                                   const mars_titan::v15::wave4::V15AssetStateV3Ex *assets_ex,
                                   uint8_t out_digest[32]) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    Sha256 h;
    sha256_u32_le(h, n_assets);
    if (account != nullptr) {
        sha256_i128_wire(h, account->cash_femto);
        sha256_i128_wire(h, account->receivable_femto);
        sha256_i128_wire(h, account->fees_femto);
        sha256_i128_wire(h, account->turnover_femto);
        sha256_i128_wire(h, account->nav_femto);
        sha256_i128_wire(h, account->realized_impact_femto);
        sha256_i64_le(h, account->last_committed_avail_ts_ns);
        sha256_u64_le(h, account->next_philox_step_idx);
        sha256_u64_le(h, account->cfg_rho_ow_step_q32);
        sha256_u64_le(h, account->cfg_rho_refill_q32);
        sha256_u64_le(h, account->cfg_ow_lambda_trans_q32);
        sha256_u64_le(h, account->cfg_ow_lambda_perm_q32);
        sha256_u32_le(h, account->cfg_world_seed);
        sha256_u32_le(h, account->cfg_env_id);
        sha256_u8(h, account->cfg_strict_depl_overflow);
        sha256_u8(h, account->has_committed_avail_ts);
        sha256_u8(h, account->cfg_enforce_margin_and_bankruptcy);
        sha256_u8(h, account->margin_mode);
        sha256_u8(h, account->max_leverage_x);
        sha256_u8(h, account->is_bankrupt);
        sha256_u8(h, account->margin_call_active);
        sha256_u8(h, account->cfg_ow_impact_mode);
    }
    if (ext != nullptr) {
        sha256_i128_wire(h, ext->funding_pnl_femto);
        sha256_i128_wire(h, ext->borrow_fees_femto);
        sha256_i128_wire(h, ext->margin_interest_femto);
        sha256_i128_wire(h, ext->div_cash_femto);
        sha256_i128_wire(h, ext->realized_ruin_writeoff_femto);
    }
    if (w4_ext != nullptr) {
        sha256_i128_wire(h, w4_ext->short_proceeds_femto);
        sha256_i128_wire(h, w4_ext->ow2_energy_trans_femto);
        sha256_i128_wire(h, w4_ext->ow2_energy_total_femto);
        sha256_i128_wire(h, w4_ext->spread_cost_femto);
        sha256_i128_wire(h, w4_ext->temp_impact_femto);
        sha256_i128_wire(h, w4_ext->financing_net_femto);
        sha256_u64_le(h, w4_ext->phase_receipt_bits);
    }
    // Canonical asset_uid ordering ensures 100% B01 permutation-invariant SHA-256 digests!
    std::vector<uint32_t> ord(n_assets);
    for (uint32_t i = 0U; i < n_assets; ++i) {
        ord[i] = i;
    }
    if (assets != nullptr) {
        std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) noexcept {
            if (assets[a].asset_uid != assets[b].asset_uid) {
                return assets[a].asset_uid < assets[b].asset_uid;
            }
            return a < b;
        });
    }
    if (assets != nullptr) {
        for (uint32_t idx : ord) {
            const auto &a = assets[idx];
            sha256_i64_le(h, a.asset_uid);
            sha256_i64_le(h, a.qty_micro);
            sha256_i64_le(h, a.locked_buy_qty_micro);
            sha256_i64_le(h, a.sellable_start_micro);
            sha256_i64_le(h, a.ow_trans_q32);
            sha256_i64_le(h, a.ow_perm_q32);
            sha256_i64_le(h, a.lot_size_micro);
            sha256_i64_le(h, a.min_order_micro);
            sha256_i64_le(h, a.last_valid_mark_px_i64);
            sha256_u64_le(h, a.listing_epoch_id);
            sha256_u64_le(h, a.settled_range_lo);
            sha256_u64_le(h, a.settled_range_hi);
            for (uint32_t s = 0U; s < DIV_RECEIVABLE_SLOTS; ++s) {
                const auto &sl = a.div_receivables[s];
                sha256_u64_le(h, sl.corp_event_id);
                sha256_i64_le(h, sl.ex_qty_micro);
                sha256_i64_le(h, sl.per_share_px_i64);
                sha256_i128_wire(h, sl.amount_femto);
                sha256_u32_le(h, sl.currency_id);
                sha256_u8(h, sl.settled);
            }
            for (uint32_t e = 0U; e < CORP_EVENT_HISTORY_SLOTS; ++e) {
                const auto &ev = a.corp_event_history[e];
                sha256_u64_le(h, ev.corp_event_id);
                sha256_u32_le(h, ev.currency_id);
                sha256_u8(h, ev.kind_flags);
            }
            sha256_u32_le(h, a.corp_event_history_count);
            sha256_u32_le(h, a.settled_range_ccy);
            sha256_u16_le(h, a.tradability_bits);
            sha256_u8(h, a.market_id);
            sha256_u8(h, a.board_type);
            sha256_u8(h, a.odd_lot_exit);
            sha256_u8(h, a.ssr_countdown);
            sha256_u8(h, a.delisted_permanently);
            sha256_u8(h, a.mark_is_stale);
        }
    }
    if (assets_ex != nullptr) {
        for (uint32_t idx : ord) {
            sha256_i64_le(h, assets_ex[idx].last_market_mark_px_i64);
            sha256_i64_le(h, assets_ex[idx].v_used_session_micro);
            sha256_i64_le(h, assets_ex[idx].recall_pending_micro);
            sha256_i64_le(h, assets_ex[idx].ssr_until_session_id);
        }
    }
    if (trades != nullptr) {
        for (uint32_t idx : ord) {
            sha256_i64_le(h, trades[idx].exec_qty_micro);
            sha256_i64_le(h, trades[idx].exec_px_i64);
            sha256_i128_wire(h, trades[idx].fee_femto);
            sha256_i128_wire(h, trades[idx].notional_femto);
            sha256_u32_le(h, trades[idx].reason);
            sha256_u32_le(h, trades[idx].philox_w0);
        }
    }
    const auto d = h.finalize();
    std::memcpy(out_digest, d.data(), 32U);
}

int32_t v15_rollout_v3_wave4_soa(uint32_t n_steps, uint32_t n_assets,
                                 const mars_titan::v15::V15StepConfigV3 *step_cfgs,
                                 const mars_titan::v15::V15BarInputV3 *bars_tn,
                                 const int64_t *low_px_tn,
                                 const mars_titan::v15::V15AssetStateV3 *init_assets,
                                 const mars_titan::v15::V15AccountStateV3 *init_account,
                                 const mars_titan::v15::V15AccountExtV3 *init_ext,
                                 mars_titan::v15::V15FlatBookL2 *books,
                                 const mars_titan::v15::wave4::V15StepConfigV3Ex *step_cfgs_ex,
                                 const mars_titan::v15::wave4::V15BarInputV3Ex *bars_ex_tn,
                                 const mars_titan::v15::wave4::V15AssetStateV3Ex *init_assets_ex,
                                 const mars_titan::v15::wave4::V15AccountWave4Ext *init_w4_ext,
                                 mars_titan::v15::V15AssetStateV3 *final_assets,
                                 mars_titan::v15::V15AccountStateV3 *final_account,
                                 mars_titan::v15::V15AccountExtV3 *final_ext,
                                 mars_titan::v15::wave4::V15AssetStateV3Ex *final_assets_ex,
                                 mars_titan::v15::wave4::V15AccountWave4Ext *final_w4_ext,
                                 mars_titan::v15::V15I128Wire *out_nav_femto,
                                 mars_titan::v15::V15I128Wire *out_cash_femto,
                                 mars_titan::v15::V15I128Wire *out_fees_femto,
                                 mars_titan::v15::V15I128Wire *out_impact_femto,
                                 uint8_t out_traj_sha256[32]) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    if (n_steps == 0U || n_assets == 0U || step_cfgs == nullptr || bars_tn == nullptr ||
        init_assets == nullptr || init_account == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    // W4A-NEON-P0-05: Validate per-step n_assets BEFORE stepping (prevents OOB bar/asset read!)
    for (uint32_t t = 0U; t < n_steps; ++t) {
        if (step_cfgs[t].n_assets != n_assets) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    }

    std::vector<V15AssetStateV3> cur_a(init_assets, init_assets + n_assets);
    std::vector<V15AssetStateV3> nxt_a(n_assets);
    // Transactional books copy: caller's books buffer is NEVER mutated on mid-rollout error!
    std::vector<V15FlatBookL2> work_books_soa;
    if (books != nullptr) {
        work_books_soa.assign(books, books + n_assets);
    }
    V15AccountStateV3 cur_acc = *init_account;
    V15AccountStateV3 nxt_acc{};
    V15AccountExtV3 cur_ext{};
    V15AccountExtV3 nxt_ext{};
    if (init_ext != nullptr) {
        cur_ext = *init_ext;
    }
    const bool has_ex_inputs = (init_assets_ex != nullptr || bars_ex_tn != nullptr ||
                                step_cfgs_ex != nullptr);
    const bool has_w4_inputs = (init_w4_ext != nullptr || has_ex_inputs);
    bool any_step_is_w4 = has_w4_inputs;
    for (uint32_t t = 0U; t < n_steps && !any_step_is_w4; ++t) {
        if (step_cfgs[t].ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2 ||
            step_cfgs[t].reserved[0] != 0U) {
            any_step_is_w4 = true;
        }
    }
    std::vector<V15AssetStateV3Ex> cur_ax;
    std::vector<V15AssetStateV3Ex> nxt_ax;
    if (has_ex_inputs || final_assets_ex != nullptr || any_step_is_w4) {
        cur_ax.resize(n_assets);
        nxt_ax.resize(n_assets);
        for (uint32_t i = 0U; i < n_assets; ++i) {
            if (init_assets_ex != nullptr) {
                cur_ax[i] = init_assets_ex[i];
            } else {
                cur_ax[i].base = cur_a[i];
                cur_ax[i].last_market_mark_px_i64 = cur_a[i].last_valid_mark_px_i64;
                cur_ax[i].v_used_session_micro = 0LL;
                cur_ax[i].recall_pending_micro = 0LL;
                cur_ax[i].ssr_until_session_id = W4_SSR_UNSET_SESSION_ID;
            }
        }
    }
    V15AccountWave4Ext cur_w4{};
    V15AccountWave4Ext nxt_w4{};
    if (init_w4_ext != nullptr) {
        cur_w4 = *init_w4_ext;
    }
    // W4A-R2-NEON-P0-03: Carry Wave-4 ex/w4 state faithfully across t >= 1 even in Stage-1 OW2!
    bool have_ex_state = has_ex_inputs;
    bool have_w4_state = has_w4_inputs;

    std::vector<V15TradeOutputV3> trades(n_assets);
    // Round-4 Fix #8: Transactional local staging for trajectory output arrays — caller buffers
    // remain 100% pristine if ANY step t fails (commit ONLY on V15_SIM_OK)!
    std::vector<V15I128Wire> stage_nav(out_nav_femto != nullptr ? n_steps : 0U);
    std::vector<V15I128Wire> stage_cash(out_cash_femto != nullptr ? n_steps : 0U);
    std::vector<V15I128Wire> stage_fees(out_fees_femto != nullptr ? n_steps : 0U);
    std::vector<V15I128Wire> stage_imp(out_impact_femto != nullptr ? n_steps : 0U);
    Sha256 traj_hash;

    for (uint32_t t = 0U; t < n_steps; ++t) {
        const std::size_t off = static_cast<std::size_t>(t) * static_cast<std::size_t>(n_assets);
        const int64_t *low_ptr = (low_px_tn != nullptr) ? (low_px_tn + off) : nullptr;
        const V15StepConfigV3Ex *cex_ptr =
            (step_cfgs_ex != nullptr) ? &step_cfgs_ex[t] : nullptr;
        const V15BarInputV3Ex *bex_ptr = (bars_ex_tn != nullptr) ? (bars_ex_tn + off) : nullptr;
        const bool step_is_w4 = (step_cfgs[t].ow_impact_mode == V15_OW_IMPACT_GATHERAL_Q64_OW2) ||
                                (step_cfgs[t].reserved[0] != 0U) || has_w4_inputs;

        const int32_t st = v15_step_world_v3_wave4(
            &step_cfgs[t], cur_a.data(), bars_tn + off, low_ptr, &cur_acc, &cur_ext,
            work_books_soa.empty() ? nullptr : work_books_soa.data(), nxt_a.data(), &nxt_acc,
            &nxt_ext, trades.data(), cex_ptr,
            (!cur_ax.empty() && step_is_w4 && have_ex_state) ? cur_ax.data() : nullptr, bex_ptr,
            (step_is_w4 && have_w4_state) ? &cur_w4 : nullptr,
            cur_ax.empty() ? nullptr : nxt_ax.data(), step_is_w4 ? &nxt_w4 : nullptr);
        if (st != V15_SIM_OK) {
            return st;
        }
        if (out_nav_femto != nullptr) {
            stage_nav[t] = nxt_acc.nav_femto;
        }
        if (out_cash_femto != nullptr) {
            stage_cash[t] = nxt_acc.cash_femto;
        }
        if (out_fees_femto != nullptr) {
            stage_fees[t] = nxt_acc.fees_femto;
        }
        if (out_impact_femto != nullptr) {
            stage_imp[t] = nxt_acc.realized_impact_femto;
        }
        if (out_traj_sha256 != nullptr) {
            uint8_t step_d[32];
            v15_wave4_sha256_state_digest(
                n_assets, nxt_a.data(), &nxt_acc, &nxt_ext, trades.data(),
                step_is_w4 ? &nxt_w4 : nullptr,
                (!cur_ax.empty() && step_is_w4) ? nxt_ax.data() : nullptr, step_d);
            traj_hash.update(step_d, 32U);
        }
        cur_a.swap(nxt_a);
        cur_acc = nxt_acc;
        cur_ext = nxt_ext;
        if (!cur_ax.empty()) {
            cur_ax.swap(nxt_ax);
            if (step_is_w4) {
                have_ex_state = true;
            }
        }
        if (step_is_w4) {
            cur_w4 = nxt_w4;
            have_w4_state = true;
        }
    }

    if (books != nullptr && !work_books_soa.empty()) {
        std::memcpy(books, work_books_soa.data(), n_assets * sizeof(V15FlatBookL2));
    }
    if (final_assets != nullptr) {
        std::memcpy(final_assets, cur_a.data(), n_assets * sizeof(V15AssetStateV3));
    }
    if (final_account != nullptr) {
        *final_account = cur_acc;
    }
    if (final_ext != nullptr) {
        *final_ext = cur_ext;
    }
    if (final_assets_ex != nullptr && !cur_ax.empty()) {
        std::memcpy(final_assets_ex, cur_ax.data(), n_assets * sizeof(V15AssetStateV3Ex));
    }
    if (final_w4_ext != nullptr) {
        *final_w4_ext = cur_w4;
    }
    if (out_nav_femto != nullptr) {
        std::memcpy(out_nav_femto, stage_nav.data(), n_steps * sizeof(V15I128Wire));
    }
    if (out_cash_femto != nullptr) {
        std::memcpy(out_cash_femto, stage_cash.data(), n_steps * sizeof(V15I128Wire));
    }
    if (out_fees_femto != nullptr) {
        std::memcpy(out_fees_femto, stage_fees.data(), n_steps * sizeof(V15I128Wire));
    }
    if (out_impact_femto != nullptr) {
        std::memcpy(out_impact_femto, stage_imp.data(), n_steps * sizeof(V15I128Wire));
    }
    if (out_traj_sha256 != nullptr) {
        const auto d = traj_hash.finalize();
        std::memcpy(out_traj_sha256, d.data(), 32U);
    }
    return V15_SIM_OK;
}

}  // extern "C"

namespace mars_titan::v15::wave4::cross_detail {

constexpr uint64_t kCrossFemtoScale = 1'000'000'000'000'000ULL;
constexpr uint64_t kCrossRatePpbScale = 1'000'000'000ULL;
constexpr uint64_t kCrossQtyMicroScale = 1'000'000ULL;
constexpr uint64_t kCrossPullbackDen = 1ULL << 30U;

struct SInt512 {
    bool neg{false};
    UInt512 mag{UInt512::zero()};
};

inline UInt512 u512_from_u64(uint64_t v) noexcept {
    UInt512 r = UInt512::zero();
    r.w[0] = v;
    return r;
}

inline UInt512 u512_from_u128(u128 v) noexcept {
    UInt512 r = UInt512::zero();
    r.w[0] = static_cast<uint64_t>(v);
    r.w[1] = static_cast<uint64_t>(v >> 64U);
    return r;
}

inline bool u512_fits_u128(const UInt512 &a) noexcept {
    return (a.w[2] == 0ULL && a.w[3] == 0ULL && a.w[4] == 0ULL && a.w[5] == 0ULL && a.w[6] == 0ULL &&
            a.w[7] == 0ULL);
}

inline u128 u512_to_u128(const UInt512 &a) noexcept {
    return static_cast<u128>(a.w[0]) | (static_cast<u128>(a.w[1]) << 64U);
}

inline int u512_cmp(const UInt512 &a, const UInt512 &b) noexcept {
    for (int i = 7; i >= 0; --i) {
        if (a.w[static_cast<std::size_t>(i)] < b.w[static_cast<std::size_t>(i)]) {
            return -1;
        }
        if (a.w[static_cast<std::size_t>(i)] > b.w[static_cast<std::size_t>(i)]) {
            return 1;
        }
    }
    return 0;
}

inline bool u512_add_checked(const UInt512 &a, const UInt512 &b, UInt512 &out) noexcept {
    UInt512 res = UInt512::zero();
    u128 carry = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        const u128 s = static_cast<u128>(a.w[i]) + static_cast<u128>(b.w[i]) + carry;
        res.w[i] = static_cast<uint64_t>(s);
        carry = s >> 64U;
    }
    if (carry != 0) {
        return false;
    }
    out = res;
    return true;
}

inline UInt512 u512_sub_unchecked(const UInt512 &a, const UInt512 &b) noexcept {
    UInt512 res = UInt512::zero();
    uint64_t borrow = 0ULL;
    for (std::size_t i = 0; i < 8; ++i) {
        const u128 ai = static_cast<u128>(a.w[i]);
        const u128 sub = static_cast<u128>(b.w[i]) + static_cast<u128>(borrow);
        if (ai >= sub) {
            res.w[i] = static_cast<uint64_t>(ai - sub);
            borrow = 0ULL;
        } else {
            res.w[i] = static_cast<uint64_t>(((u128{1} << 64U) + ai) - sub);
            borrow = 1ULL;
        }
    }
    return res;
}

inline bool u512_mul_u64_checked(const UInt512 &a, uint64_t b, UInt512 &out) noexcept {
    UInt512 res = UInt512::zero();
    u128 carry = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        const u128 prod = static_cast<u128>(a.w[i]) * static_cast<u128>(b) + carry;
        res.w[i] = static_cast<uint64_t>(prod);
        carry = prod >> 64U;
    }
    if (carry != 0) {
        return false;
    }
    out = res;
    return true;
}

inline bool u512_shl_checked(const UInt512 &a, unsigned shift, UInt512 &out) noexcept {
    if (shift == 0U) {
        out = a;
        return true;
    }
    if (shift >= 512U) {
        out = UInt512::zero();
        return a.is_zero();
    }
    const std::size_t ws = shift >> 6U;
    const unsigned bs = shift & 63U;
    for (std::size_t i = 8U - ws; i < 8U; ++i) {
        if (a.w[i] != 0ULL) {
            return false;
        }
    }
    if (bs != 0U && (a.w[7U - ws] >> (64U - bs)) != 0ULL) {
        return false;
    }
    UInt512 res = UInt512::zero();
    for (int i = 7; i >= static_cast<int>(ws); --i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        uint64_t v = a.w[ui - ws] << bs;
        if (bs != 0U && ui > ws) {
            v |= (a.w[ui - ws - 1U] >> (64U - bs));
        }
        res.w[ui] = v;
    }
    out = res;
    return true;
}

inline UInt512 u512_shr(const UInt512 &a, unsigned shift) noexcept {
    if (shift == 0U) {
        return a;
    }
    if (shift >= 512U) {
        return UInt512::zero();
    }
    const std::size_t ws = shift >> 6U;
    const unsigned bs = shift & 63U;
    UInt512 res = UInt512::zero();
    for (std::size_t i = 0; i + ws < 8U; ++i) {
        uint64_t v = a.w[i + ws] >> bs;
        if (bs != 0U && i + ws + 1U < 8U) {
            v |= (a.w[i + ws + 1U] << (64U - bs));
        }
        res.w[i] = v;
    }
    return res;
}

inline int u512_bit_length(const UInt512 &a) noexcept {
    for (int i = 7; i >= 0; --i) {
        const uint64_t v = a.w[static_cast<std::size_t>(i)];
        if (v != 0ULL) {
            return i * 64 + (64 - __builtin_clzll(v));
        }
    }
    return 0;
}

inline void u512_divmod_u64(const UInt512 &num, uint64_t den, UInt512 &q_out,
                            uint64_t &rem_out) noexcept {
    UInt512 q = UInt512::zero();
    u128 rem = 0;
    for (int i = 7; i >= 0; --i) {
        const std::size_t ui = static_cast<std::size_t>(i);
        const u128 cur = (rem << 64U) | static_cast<u128>(num.w[ui]);
        q.w[ui] = static_cast<uint64_t>(cur / den);
        rem = cur % den;
    }
    q_out = q;
    rem_out = static_cast<uint64_t>(rem);
}

inline UInt512 u512_isqrt_floor(const UInt512 &n) noexcept {
    if (n.is_zero()) {
        return UInt512::zero();
    }
    if (u512_fits_u128(n)) {
        return u512_from_u128(fast_isqrt_u128(u512_to_u128(n)));
    }
    const int bl = u512_bit_length(n);
    int bit_pos = ((bl - 1) & ~1);
    UInt512 rem = n;
    UInt512 res = UInt512::zero();
    for (; bit_pos >= 0; bit_pos -= 2) {
        UInt512 bit = UInt512::zero();
        bit.w[static_cast<std::size_t>(bit_pos >> 6)] =
            1ULL << static_cast<unsigned>(bit_pos & 63);
        UInt512 trial = UInt512::zero();
        (void)u512_add_checked(res, bit, trial);
        res = u512_shr(res, 1U);
        if (u512_cmp(rem, trial) >= 0) {
            rem = u512_sub_unchecked(rem, trial);
            (void)u512_add_checked(res, bit, res);
        }
    }
    return res;
}

inline SInt512 s512_zero() noexcept { return SInt512{false, UInt512::zero()}; }

inline SInt512 s512_from_i128(i128 v) noexcept {
    if (v < 0) {
        return SInt512{true, u512_from_u128(abs_i128_to_u128(v))};
    }
    return SInt512{false, u512_from_u128(static_cast<u128>(v))};
}

inline int s512_cmp(const SInt512 &a, const SInt512 &b) noexcept {
    const bool az = a.mag.is_zero();
    const bool bz = b.mag.is_zero();
    if (az && bz) {
        return 0;
    }
    const bool an = a.neg && !az;
    const bool bn = b.neg && !bz;
    if (an != bn) {
        return an ? -1 : 1;
    }
    const int c = u512_cmp(a.mag, b.mag);
    return an ? -c : c;
}

inline bool s512_add_checked(const SInt512 &a, const SInt512 &b, SInt512 &out) noexcept {
    if (a.mag.is_zero()) {
        out = b;
        if (out.mag.is_zero()) {
            out.neg = false;
        }
        return true;
    }
    if (b.mag.is_zero()) {
        out = a;
        return true;
    }
    if (a.neg == b.neg) {
        UInt512 sum = UInt512::zero();
        if (!u512_add_checked(a.mag, b.mag, sum)) {
            return false;
        }
        out = SInt512{a.neg, sum};
        return true;
    }
    const int c = u512_cmp(a.mag, b.mag);
    if (c == 0) {
        out = s512_zero();
        return true;
    }
    if (c > 0) {
        out = SInt512{a.neg, u512_sub_unchecked(a.mag, b.mag)};
        return true;
    }
    out = SInt512{b.neg, u512_sub_unchecked(b.mag, a.mag)};
    return true;
}

inline int64_t trunc0_mul_shr32_i64(int64_t v, uint64_t g) noexcept {
    if (v == 0LL || g == 0ULL) {
        return 0LL;
    }
    const bool neg = v < 0LL;
    const uint64_t mag = neg ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
    const uint64_t q =
        static_cast<uint64_t>((static_cast<u128>(mag) * static_cast<u128>(g)) >> 32U);
    return neg ? -static_cast<int64_t>(q) : static_cast<int64_t>(q);
}

inline bool compute_cross_energy_checked(uint32_t n_factors,
                                         const int64_t j_mat[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES],
                                         i128 &trans_femto_out, i128 &total_femto_out) noexcept {
    UInt512 sum_sq_perm = UInt512::zero();
    UInt512 sum_sq_trans = UInt512::zero();
    for (uint32_t k = 0U; k < n_factors; ++k) {
        for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
            const int64_t v = j_mat[k][m];
            if (v == std::numeric_limits<int64_t>::min()) {
                return false;
            }
            const uint64_t a = (v < 0LL) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
            const UInt512 sq = u512_from_u128(static_cast<u128>(a) * static_cast<u128>(a));
            if (m == 0U) {
                if (!u512_add_checked(sum_sq_perm, sq, sum_sq_perm)) {
                    return false;
                }
            } else {
                if (!u512_add_checked(sum_sq_trans, sq, sum_sq_trans)) {
                    return false;
                }
            }
        }
    }
    UInt512 sum_sq_tot = UInt512::zero();
    UInt512 num_tr = UInt512::zero();
    UInt512 num_tot = UInt512::zero();
    if (!u512_add_checked(sum_sq_perm, sum_sq_trans, sum_sq_tot) ||
        !u512_mul_u64_checked(sum_sq_trans, kCrossFemtoScale, num_tr) ||
        !u512_mul_u64_checked(sum_sq_tot, kCrossFemtoScale, num_tot)) {
        return false;
    }
    const UInt512 e_tr = u512_shr(num_tr, 65U);
    const UInt512 e_tot = u512_shr(num_tot, 65U);
    if (!u512_fits_u128(e_tr) || !u512_fits_u128(e_tot)) {
        return false;
    }
    const u128 tr_u = u512_to_u128(e_tr);
    const u128 tot_u = u512_to_u128(e_tot);
    if (tr_u > static_cast<u128>(I128_MAX) || tot_u > static_cast<u128>(I128_MAX)) {
        return false;
    }
    trans_femto_out = static_cast<i128>(tr_u);
    total_femto_out = static_cast<i128>(tot_u);
    return true;
}

}  // namespace mars_titan::v15::wave4::cross_detail

extern "C" {

int32_t v15_wave4_ow3_cross_step_checked(
    uint32_t n_assets,
    const mars_titan::v15::wave4::V15MarketCrossImpactState *prev_cross,
    const int64_t *open_px_i64,
    const int64_t *adv_micro,
    const int64_t *sigma_q32,
    const int64_t *b_tilde_q32_nk,
    const int64_t *q_filled_micro,
    uint8_t apply_decay,
    mars_titan::v15::wave4::V15MarketCrossImpactState *next_cross,
    int64_t *out_delta_px_i64,
    mars_titan::v15::V15I128Wire *out_asset_work_femto,
    mars_titan::v15::V15I128Wire *out_total_work_femto,
    uint8_t *out_pullback_applied) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;
    using namespace mars_titan::v15::wave4::cross_detail;

    if (prev_cross == nullptr || next_cross == nullptr || apply_decay > 1U) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (prev_cross->enable_cross_impact > 1U ||
        prev_cross->domain_id > V15_MARKET_CRYPTO_24X7) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    // 0-bit OFF passthrough when cross-impact is disabled
    if (prev_cross->enable_cross_impact == 0U) {
        const V15MarketCrossImpactState copy_state = *prev_cross;
        *next_cross = copy_state;
        if (out_delta_px_i64 != nullptr) {
            for (uint32_t i = 0U; i < n_assets; ++i) {
                out_delta_px_i64[i] = 0LL;
            }
        }
        if (out_asset_work_femto != nullptr) {
            for (uint32_t i = 0U; i < n_assets; ++i) {
                out_asset_work_femto[i] = V15I128Wire::from_i128(0);
            }
        }
        if (out_total_work_femto != nullptr) {
            *out_total_work_femto = V15I128Wire::from_i128(0);
        }
        if (out_pullback_applied != nullptr) {
            *out_pullback_applied = 0U;
        }
        return V15_SIM_OK;
    }

    // [W5E2-P0-1]: Strict FM-8 market domain lock — domain_id MUST be in {US=1, CN=2, CRYPTO=3}!
    if (prev_cross->domain_id < V15_MARKET_US_EQ ||
        prev_cross->domain_id > V15_MARKET_CRYPTO_24X7) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    const uint32_t n_factors = prev_cross->n_factors;
    if (n_factors < 1U || n_factors > W4_CROSS_MAX_FACTORS) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (n_assets > 0U &&
        (open_px_i64 == nullptr || adv_micro == nullptr || sigma_q32 == nullptr ||
         b_tilde_q32_nk == nullptr || q_filled_micro == nullptr)) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
    constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();

    uint64_t g_all[W4_CROSS_MODES] = {Q32_ONE, 0ULL, 0ULL, 0ULL};
    for (uint32_t m = 0U; m < 3U; ++m) {
        if (prev_cross->gamma_q32[m] < 0LL ||
            static_cast<uint64_t>(prev_cross->gamma_q32[m]) > Q32_ONE) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        g_all[m + 1U] = static_cast<uint64_t>(prev_cross->gamma_q32[m]);
    }

    int64_t h[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES]{};
    uint64_t eta_u[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES]{};
    for (uint32_t k = 0U; k < n_factors; ++k) {
        for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
            const int64_t jv = prev_cross->j_factor_q32[k][m];
            const int64_t ev = prev_cross->eta_sqrt_q32[k][m];
            if (jv == kI64Min || ev < 0LL) {
                return V15_SIM_INVALID_ARGUMENT;
            }
            h[k][m] = (apply_decay != 0U) ? trunc0_mul_shr32_i64(jv, g_all[m]) : jv;
            eta_u[k][m] = static_cast<uint64_t>(ev);
        }
    }

    bool any_trade = false;
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (open_px_i64[i] <= 0LL || adv_micro[i] <= 0LL || sigma_q32[i] < 0LL ||
            q_filled_micro[i] == kI64Min) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        for (uint32_t k = 0U; k < n_factors; ++k) {
            const std::size_t idx =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(n_factors) +
                static_cast<std::size_t>(k);
            if (b_tilde_q32_nk[idx] == kI64Min) {
                return V15_SIM_INVALID_ARGUMENT;
            }
        }
        if (q_filled_micro[i] != 0LL) {
            any_trade = true;
        }
    }

    V15MarketCrossImpactState staged = *prev_cross;

    if (!any_trade) {
        for (uint32_t k = 0U; k < n_factors; ++k) {
            for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
                staged.j_factor_q32[k][m] = h[k][m];
            }
        }
        i128 e_tr = 0;
        i128 e_tot = 0;
        if (!compute_cross_energy_checked(n_factors, staged.j_factor_q32, e_tr, e_tot)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        staged.cross_energy_trans_femto = V15I128Wire::from_i128(e_tr);
        staged.cross_energy_total_femto = V15I128Wire::from_i128(e_tot);
        *next_cross = staged;
        if (out_delta_px_i64 != nullptr) {
            for (uint32_t i = 0U; i < n_assets; ++i) {
                out_delta_px_i64[i] = 0LL;
            }
        }
        if (out_asset_work_femto != nullptr) {
            for (uint32_t i = 0U; i < n_assets; ++i) {
                out_asset_work_femto[i] = V15I128Wire::from_i128(0);
            }
        }
        if (out_total_work_femto != nullptr) {
            *out_total_work_femto = V15I128Wire::from_i128(0);
        }
        if (out_pullback_applied != nullptr) {
            *out_pullback_applied = 0U;
        }
        return V15_SIM_OK;
    }

    auto compute_s_q32 = [](int64_t op, int64_t adv, int64_t sig, uint64_t &out_s) noexcept -> bool {
        const u128 ps =
            static_cast<u128>(static_cast<uint64_t>(op)) *
            static_cast<u128>(static_cast<uint64_t>(sig));
        UInt512 num_sh = UInt512::zero();
        if (!u512_shl_checked(u512_from_u128(ps), 32U, num_sh)) {
            return false;
        }
        const u128 den_u = static_cast<u128>(static_cast<uint64_t>(adv)) * u128{1000};
        UInt512 q = UInt512::zero();
        u128 rem = 0;
        if (!divmod_u512_u128(num_sh, den_u, q, rem)) {
            return false;
        }
        const UInt512 s = u512_isqrt_floor(q);
        if (!u512_fits_u128(s)) {
            return false;
        }
        const u128 su = u512_to_u128(s);
        if (su > static_cast<u128>(kI64Max)) {
            return false;
        }
        out_s = static_cast<uint64_t>(su);
        return true;
    };

    auto compute_b_hat = [](int64_t bt, uint64_t s_q32, int64_t &out_bh) noexcept -> bool {
        const bool neg = bt < 0LL;
        const uint64_t amag = neg ? static_cast<uint64_t>(-bt) : static_cast<uint64_t>(bt);
        const u128 q = (static_cast<u128>(amag) * static_cast<u128>(s_q32)) >> 32U;
        if (q > static_cast<u128>(kI64Max)) {
            return false;
        }
        const int64_t q64 = static_cast<int64_t>(q);
        out_bh = neg ? -q64 : q64;
        return true;
    };

    // Pass 1: Exact factor flow projection F_k = sum_i B_hat_{i,k} * q_i (stack-only SInt512!)
    SInt512 flow_k[W4_CROSS_MAX_FACTORS]{};
    for (uint32_t k = 0U; k < n_factors; ++k) {
        flow_k[k] = s512_zero();
    }
    for (uint32_t i = 0U; i < n_assets; ++i) {
        const int64_t qi = q_filled_micro[i];
        if (qi == 0LL) {
            continue;
        }
        uint64_t s_q32 = 0ULL;
        if (!compute_s_q32(open_px_i64[i], adv_micro[i], sigma_q32[i], s_q32)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const bool q_neg = qi < 0LL;
        const uint64_t q_mag = q_neg ? static_cast<uint64_t>(-qi) : static_cast<uint64_t>(qi);
        for (uint32_t k = 0U; k < n_factors; ++k) {
            const std::size_t idx =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(n_factors) +
                static_cast<std::size_t>(k);
            int64_t bh = 0LL;
            if (!compute_b_hat(b_tilde_q32_nk[idx], s_q32, bh)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (bh == 0LL) {
                continue;
            }
            const bool b_neg = bh < 0LL;
            const uint64_t b_mag = b_neg ? static_cast<uint64_t>(-bh) : static_cast<uint64_t>(bh);
            const u128 prod = static_cast<u128>(b_mag) * static_cast<u128>(q_mag);
            const SInt512 term{b_neg != q_neg, u512_from_u128(prod)};
            if (!s512_add_checked(flow_k[k], term, flow_k[k])) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
    }

    // Step 2: Implicit-Euler factor state z[k][m] (trunc_0) & adverse endpoint e[k][m]
    constexpr uint64_t kDenCross = Q32_ONE * kCrossQtyMicroScale;
    const UInt512 m_bound_u =
        u512_from_u128(static_cast<u128>(kI64Max) * static_cast<u128>(kDenCross));

    int64_t z[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES]{};
    SInt512 u_quote[W4_CROSS_MAX_FACTORS]{};
    for (uint32_t k = 0U; k < n_factors; ++k) {
        u_quote[k] = s512_zero();
        const bool f_zero = flow_k[k].mag.is_zero();
        const bool f_pos = !f_zero && !flow_k[k].neg;
        for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
            const int64_t hkm = h[k][m];
            const bool h_neg = hkm < 0LL;
            const uint64_t h_mag = h_neg ? static_cast<uint64_t>(-hkm) : static_cast<uint64_t>(hkm);
            const SInt512 h_scaled{
                h_neg && h_mag != 0ULL,
                u512_from_u128(static_cast<u128>(h_mag) * static_cast<u128>(kDenCross))};
            SInt512 delta_s = s512_zero();
            if (!f_zero && eta_u[k][m] != 0ULL) {
                UInt512 d_mag = UInt512::zero();
                if (!u512_mul_u64_checked(flow_k[k].mag, eta_u[k][m], d_mag)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                delta_s = SInt512{flow_k[k].neg, d_mag};
            }
            SInt512 v_raw{};
            if (!s512_add_checked(h_scaled, delta_s, v_raw)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            SInt512 v_clip = v_raw;
            if (u512_cmp(v_clip.mag, m_bound_u) > 0) {
                v_clip.mag = m_bound_u;
            }
            UInt512 qm_u = UInt512::zero();
            uint64_t rem64 = 0ULL;
            u512_divmod_u64(v_clip.mag, kDenCross, qm_u, rem64);
            if (!u512_fits_u128(qm_u)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const u128 qm128 = u512_to_u128(qm_u);
            if (qm128 > static_cast<u128>(kI64Max)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const uint64_t qm = static_cast<uint64_t>(qm128);
            const int64_t zkm = v_clip.neg ? -static_cast<int64_t>(qm) : static_cast<int64_t>(qm);
            z[k][m] = zkm;

            int64_t ekm = zkm;
            if (!f_zero && rem64 != 0ULL) {
                if (f_pos && !v_clip.neg) {
                    if (qm == static_cast<uint64_t>(kI64Max)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    ekm = static_cast<int64_t>(qm + 1ULL);
                } else if (!f_pos && v_clip.neg) {
                    if (qm == static_cast<uint64_t>(kI64Max)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    ekm = -static_cast<int64_t>(qm + 1ULL);
                }
            }
            if (ekm != 0LL && eta_u[k][m] != 0ULL) {
                const bool e_neg = ekm < 0LL;
                const uint64_t e_mag =
                    e_neg ? static_cast<uint64_t>(-ekm) : static_cast<uint64_t>(ekm);
                const u128 prod = static_cast<u128>(eta_u[k][m]) * static_cast<u128>(e_mag);
                const SInt512 u_term{e_neg, u512_from_u128(prod)};
                if (!s512_add_checked(u_quote[k], u_term, u_quote[k])) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }
    }

    // Pass 2: Per-asset symmetric cross-impact delta_px & exact 0-femto work (O(N * K_f))
    // Stage outputs locally only if needed or write after E1 check? Compute total_work first,
    // writing to caller arrays ONLY after E1 + overflow validation succeeds (transactional!).
    i128 total_work = 0;
    for (uint32_t i = 0U; i < n_assets; ++i) {
        const int64_t qi = q_filled_micro[i];
        if (qi == 0LL) {
            continue;
        }
        uint64_t s_q32 = 0ULL;
        if (!compute_s_q32(open_px_i64[i], adv_micro[i], sigma_q32[i], s_q32)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        SInt512 acc_p = s512_zero();
        for (uint32_t k = 0U; k < n_factors; ++k) {
            if (u_quote[k].mag.is_zero()) {
                continue;
            }
            const std::size_t idx =
                static_cast<std::size_t>(i) * static_cast<std::size_t>(n_factors) +
                static_cast<std::size_t>(k);
            int64_t bh = 0LL;
            if (!compute_b_hat(b_tilde_q32_nk[idx], s_q32, bh)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (bh == 0LL) {
                continue;
            }
            const bool b_neg = bh < 0LL;
            const uint64_t b_mag = b_neg ? static_cast<uint64_t>(-bh) : static_cast<uint64_t>(bh);
            UInt512 term_mag = UInt512::zero();
            if (!u512_mul_u64_checked(u_quote[k].mag, b_mag, term_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt512 term{b_neg != u_quote[k].neg, term_mag};
            if (!s512_add_checked(acc_p, term, acc_p)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
        UInt512 p_num_mag = UInt512::zero();
        if (!u512_mul_u64_checked(acc_p.mag, kCrossRatePpbScale, p_num_mag)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const bool q_pos = qi > 0LL;
        const bool rem_nz = (p_num_mag.w[0] != 0ULL) || ((p_num_mag.w[1] & 0xFFFFFFFFULL) != 0ULL);
        UInt512 q_px = u512_shr(p_num_mag, 96U);
        const bool neg_p = acc_p.neg && !p_num_mag.is_zero();
        const bool round_away = rem_nz && (neg_p != q_pos);
        if (round_away) {
            if (!u512_add_checked(q_px, u512_from_u64(1ULL), q_px)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
        if (!u512_fits_u128(q_px)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const u128 dp_u = u512_to_u128(q_px);
        if (dp_u > static_cast<u128>(kI64Max)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const int64_t dp = neg_p ? -static_cast<int64_t>(dp_u) : static_cast<int64_t>(dp_u);
        const i128 w_i = static_cast<i128>(qi) * static_cast<i128>(dp);
        if (!checked_add_i128(total_work, w_i, total_work)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }

    // Step 3: Unconditional Multivariate Gatheral E1 Passivity Check + 30-step pullback!
    auto sum_sq_matrix = [n_factors](const int64_t mat[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES],
                                     UInt512 &out_e) noexcept -> bool {
        out_e = UInt512::zero();
        for (uint32_t k = 0U; k < n_factors; ++k) {
            for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
                const int64_t v = mat[k][m];
                const uint64_t a =
                    (v < 0LL) ? static_cast<uint64_t>(-v) : static_cast<uint64_t>(v);
                const UInt512 sq = u512_from_u128(static_cast<u128>(a) * static_cast<u128>(a));
                if (!u512_add_checked(out_e, sq, out_e)) {
                    return false;
                }
            }
        }
        return true;
    };

    auto check_e1_holds = [&](const UInt512 &cur_e, const UInt512 &base_e) noexcept -> int32_t {
        SInt512 diff_e{};
        if (u512_cmp(cur_e, base_e) >= 0) {
            diff_e = SInt512{false, u512_sub_unchecked(cur_e, base_e)};
        } else {
            diff_e = SInt512{true, u512_sub_unchecked(base_e, cur_e)};
        }
        UInt512 lhs_mag = UInt512::zero();
        if (!u512_mul_u64_checked(diff_e.mag, kCrossFemtoScale, lhs_mag)) {
            return -1;
        }
        const SInt512 lhs{diff_e.neg && !lhs_mag.is_zero(), lhs_mag};

        const SInt512 w_s = s512_from_i128(total_work);
        UInt512 rhs_mag = UInt512::zero();
        if (!u512_shl_checked(w_s.mag, 65U, rhs_mag)) {
            return -1;
        }
        const SInt512 rhs{w_s.neg && !rhs_mag.is_zero(), rhs_mag};
        return (s512_cmp(lhs, rhs) <= 0) ? 1 : 0;
    };

    UInt512 old_e = UInt512::zero();
    UInt512 new_e = UInt512::zero();
    if (!sum_sq_matrix(h, old_e) || !sum_sq_matrix(z, new_e)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    uint8_t pullback = 0U;
    const int32_t e1_init = check_e1_holds(new_e, old_e);
    if (e1_init < 0) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (e1_init == 0) {
        if (total_work < 0) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        pullback = 1U;
        int64_t d_mat[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES]{};
        UInt512 a_quad = UInt512::zero();
        SInt512 dot_hd = s512_zero();
        for (uint32_t k = 0U; k < n_factors; ++k) {
            for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
                const i128 dm = static_cast<i128>(z[k][m]) - static_cast<i128>(h[k][m]);
                const bool d_neg = dm < 0;
                const u128 d_mag = d_neg ? static_cast<u128>(-dm) : static_cast<u128>(dm);
                if (d_mag > static_cast<u128>(kI64Max)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                d_mat[k][m] = d_neg ? -static_cast<int64_t>(d_mag) : static_cast<int64_t>(d_mag);
                const UInt512 dsq = u512_from_u128(d_mag * d_mag);
                if (!u512_add_checked(a_quad, dsq, a_quad)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const bool h_neg = h[k][m] < 0LL;
                const uint64_t h_mag =
                    h_neg ? static_cast<uint64_t>(-h[k][m]) : static_cast<uint64_t>(h[k][m]);
                const UInt512 hd_mag = u512_from_u128(static_cast<u128>(h_mag) * d_mag);
                const SInt512 hd_term{(h_neg != d_neg) && !hd_mag.is_zero(), hd_mag};
                if (!s512_add_checked(dot_hd, hd_term, dot_hd)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }
        UInt512 rhs_pb = UInt512::zero();
        if (!u512_shl_checked(u512_from_u128(static_cast<u128>(total_work)), 125U, rhs_pb)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const SInt512 rhs_pb_s{false, rhs_pb};
        uint64_t lo_k = 0ULL;
        uint64_t hi_k = kCrossPullbackDen;
        for (int it = 0; it < 30; ++it) {
            const uint64_t mid = lo_k + ((hi_k - lo_k) >> 1U);
            UInt512 t1_mag = UInt512::zero();
            UInt512 t2_mag = UInt512::zero();
            if (!u512_mul_u64_checked(dot_hd.mag, mid << 31U, t1_mag) ||
                !u512_mul_u64_checked(a_quad, mid * mid, t2_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt512 t1{dot_hd.neg && !t1_mag.is_zero(), t1_mag};
            const SInt512 t2{false, t2_mag};
            SInt512 inner{};
            if (!s512_add_checked(t1, t2, inner)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            UInt512 lhs_pb_mag = UInt512::zero();
            if (!u512_mul_u64_checked(inner.mag, kCrossFemtoScale, lhs_pb_mag)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const SInt512 lhs_pb{inner.neg && !lhs_pb_mag.is_zero(), lhs_pb_mag};
            if (s512_cmp(lhs_pb, rhs_pb_s) <= 0) {
                lo_k = mid;
            } else {
                hi_k = mid;
            }
        }
        for (uint32_t k = 0U; k < n_factors; ++k) {
            for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
                const i128 num_pb =
                    static_cast<i128>(kCrossPullbackDen) * static_cast<i128>(h[k][m]) +
                    static_cast<i128>(lo_k) * static_cast<i128>(d_mat[k][m]);
                const bool neg_pb = num_pb < 0;
                const u128 mag_pb =
                    neg_pb ? static_cast<u128>(-num_pb) : static_cast<u128>(num_pb);
                const u128 q_pb = mag_pb >> 30U;
                if (q_pb > static_cast<u128>(kI64Max)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                z[k][m] = neg_pb ? -static_cast<int64_t>(q_pb) : static_cast<int64_t>(q_pb);
            }
        }
        UInt512 fin_e = UInt512::zero();
        if (!sum_sq_matrix(z, fin_e) || check_e1_holds(fin_e, old_e) != 1) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }

    // Finalize cumulative work & stored energy before committing atomically
    i128 new_cum_work = 0;
    if (!checked_add_i128(prev_cross->cross_impact_work_cum_femto.to_i128(), total_work,
                          new_cum_work)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    for (uint32_t k = 0U; k < n_factors; ++k) {
        for (uint32_t m = 0U; m < W4_CROSS_MODES; ++m) {
            staged.j_factor_q32[k][m] = z[k][m];
        }
    }
    i128 e_tr = 0;
    i128 e_tot = 0;
    if (!compute_cross_energy_checked(n_factors, staged.j_factor_q32, e_tr, e_tot)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    staged.cross_impact_work_cum_femto = V15I128Wire::from_i128(new_cum_work);
    staged.cross_energy_trans_femto = V15I128Wire::from_i128(e_tr);
    staged.cross_energy_total_femto = V15I128Wire::from_i128(e_tot);

    // Emit optional per-asset delta_px and work ONLY after all checks succeeded (0-heap, transactional!)
    if (out_delta_px_i64 != nullptr || out_asset_work_femto != nullptr) {
        for (uint32_t i = 0U; i < n_assets; ++i) {
            const int64_t qi = q_filled_micro[i];
            if (qi == 0LL) {
                if (out_delta_px_i64 != nullptr) {
                    out_delta_px_i64[i] = 0LL;
                }
                if (out_asset_work_femto != nullptr) {
                    out_asset_work_femto[i] = V15I128Wire::from_i128(0);
                }
                continue;
            }
            uint64_t s_q32 = 0ULL;
            (void)compute_s_q32(open_px_i64[i], adv_micro[i], sigma_q32[i], s_q32);
            SInt512 acc_p = s512_zero();
            for (uint32_t k = 0U; k < n_factors; ++k) {
                if (u_quote[k].mag.is_zero()) {
                    continue;
                }
                const std::size_t idx =
                    static_cast<std::size_t>(i) * static_cast<std::size_t>(n_factors) +
                    static_cast<std::size_t>(k);
                int64_t bh = 0LL;
                (void)compute_b_hat(b_tilde_q32_nk[idx], s_q32, bh);
                if (bh == 0LL) {
                    continue;
                }
                const bool b_neg = bh < 0LL;
                const uint64_t b_mag =
                    b_neg ? static_cast<uint64_t>(-bh) : static_cast<uint64_t>(bh);
                UInt512 term_mag = UInt512::zero();
                (void)u512_mul_u64_checked(u_quote[k].mag, b_mag, term_mag);
                const SInt512 term{b_neg != u_quote[k].neg, term_mag};
                (void)s512_add_checked(acc_p, term, acc_p);
            }
            UInt512 p_num_mag = UInt512::zero();
            (void)u512_mul_u64_checked(acc_p.mag, kCrossRatePpbScale, p_num_mag);
            const bool q_pos = qi > 0LL;
            const bool rem_nz =
                (p_num_mag.w[0] != 0ULL) || ((p_num_mag.w[1] & 0xFFFFFFFFULL) != 0ULL);
            UInt512 q_px = u512_shr(p_num_mag, 96U);
            const bool neg_p = acc_p.neg && !p_num_mag.is_zero();
            if (rem_nz && (neg_p != q_pos)) {
                (void)u512_add_checked(q_px, u512_from_u64(1ULL), q_px);
            }
            const int64_t dp = neg_p ? -static_cast<int64_t>(u512_to_u128(q_px))
                                     : static_cast<int64_t>(u512_to_u128(q_px));
            if (out_delta_px_i64 != nullptr) {
                out_delta_px_i64[i] = dp;
            }
            if (out_asset_work_femto != nullptr) {
                out_asset_work_femto[i] =
                    V15I128Wire::from_i128(static_cast<i128>(qi) * static_cast<i128>(dp));
            }
        }
    }

    *next_cross = staged;
    if (out_total_work_femto != nullptr) {
        *out_total_work_femto = V15I128Wire::from_i128(total_work);
    }
    if (out_pullback_applied != nullptr) {
        *out_pullback_applied = pullback;
    }
    return V15_SIM_OK;
}

int32_t v15_step_world_v3_wave4_cross(
    const mars_titan::v15::V15StepConfigV3 *cfg,
    const mars_titan::v15::V15AssetStateV3 *prev_assets,
    const mars_titan::v15::V15BarInputV3 *bars,
    const int64_t *bar_low_px_i64,
    const mars_titan::v15::V15AccountStateV3 *prev_account,
    const mars_titan::v15::V15AccountExtV3 *prev_ext,
    mars_titan::v15::V15FlatBookL2 *books,
    mars_titan::v15::V15AssetStateV3 *next_assets,
    mars_titan::v15::V15AccountStateV3 *next_account,
    mars_titan::v15::V15AccountExtV3 *next_ext,
    mars_titan::v15::V15TradeOutputV3 *trades,
    const mars_titan::v15::wave4::V15StepConfigV3Ex *cfg_ex,
    const mars_titan::v15::wave4::V15AssetStateV3Ex *prev_assets_ex,
    const mars_titan::v15::wave4::V15BarInputV3Ex *bars_ex,
    const mars_titan::v15::wave4::V15AccountWave4Ext *prev_w4_ext,
    mars_titan::v15::wave4::V15AssetStateV3Ex *next_assets_ex,
    mars_titan::v15::wave4::V15AccountWave4Ext *next_w4_ext,
    const mars_titan::v15::wave4::V15MarketCrossImpactState *prev_cross,
    const int64_t *b_tilde_q32_nk,
    mars_titan::v15::wave4::V15MarketCrossImpactState *next_cross) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::wave4;

    if (prev_cross == nullptr || prev_cross->enable_cross_impact == 0U) {
        const int32_t st = v15_step_world_v3_wave4(
            cfg, prev_assets, bars, bar_low_px_i64, prev_account, prev_ext, books, next_assets,
            next_account, next_ext, trades, cfg_ex, prev_assets_ex, bars_ex, prev_w4_ext,
            next_assets_ex, next_w4_ext);
        if (st == V15_SIM_OK && prev_cross != nullptr && next_cross != nullptr) {
            const V15MarketCrossImpactState copy_state = *prev_cross;
            *next_cross = copy_state;
        }
        return st;
    }

    if (prev_cross->enable_cross_impact != 1U || prev_cross->n_factors < 1U ||
        prev_cross->n_factors > W4_CROSS_MAX_FACTORS ||
        prev_cross->domain_id < V15_MARKET_US_EQ ||
        prev_cross->domain_id > V15_MARKET_CRYPTO_24X7) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (cfg == nullptr || prev_assets == nullptr || bars == nullptr || prev_account == nullptr ||
        next_assets == nullptr || next_account == nullptr || trades == nullptr ||
        next_cross == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const uint32_t n_assets = cfg->n_assets;
    if (n_assets > 0U && b_tilde_q32_nk == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    // [W5E2-P0-1]: Unconditional FM-8 strict market domain isolation lock (zero US<->CN<->Crypto!)
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (prev_assets[i].market_id != prev_cross->domain_id) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    }

    // Transactional staging buffers so caller outputs stay pristine on ANY error
    struct CrossStepStaged {
        std::vector<V15AssetStateV3> assets;
        std::vector<V15TradeOutputV3> trades;
        std::vector<V15FlatBookL2> books;
        std::vector<V15AssetStateV3Ex> assets_ex;
        std::vector<V15I128Wire> asset_work;
        V15AccountStateV3 acc{};
        V15AccountExtV3 ext{};
        V15AccountWave4Ext w4_ext{};
        V15MarketCrossImpactState cross{};
        i128 total_work{0};
    };

    auto eval_trial = [&](const V15BarInputV3 *use_bars, const V15BarInputV3Ex *use_bars_ex,
                          CrossStepStaged &out) -> int32_t {
        out.assets.assign(n_assets, V15AssetStateV3{});
        out.trades.assign(n_assets, V15TradeOutputV3{});
        out.books.clear();
        if (books != nullptr && n_assets > 0U) {
            out.books.assign(books, books + n_assets);
        }
        out.assets_ex.clear();
        if (next_assets_ex != nullptr && n_assets > 0U) {
            out.assets_ex.assign(n_assets, V15AssetStateV3Ex{});
        }
        out.asset_work.assign(n_assets, V15I128Wire::from_i128(0));
        out.acc = V15AccountStateV3{};
        out.ext = V15AccountExtV3{};
        out.w4_ext = V15AccountWave4Ext{};
        out.cross = *prev_cross;
        out.total_work = 0;

        const int32_t st = v15_step_world_v3_wave4(
            cfg, prev_assets, use_bars, bar_low_px_i64, prev_account, prev_ext,
            out.books.empty() ? nullptr : out.books.data(), out.assets.data(), &out.acc,
            (next_ext != nullptr) ? &out.ext : nullptr, out.trades.data(), cfg_ex, prev_assets_ex,
            use_bars_ex, prev_w4_ext, out.assets_ex.empty() ? nullptr : out.assets_ex.data(),
            (next_w4_ext != nullptr) ? &out.w4_ext : nullptr);
        if (st != V15_SIM_OK) {
            return st;
        }

        // [W5E2-P0-2(c)]: Absorbing pre-existing bankruptcy freezes cross-impact state (0 decay!)
        if (prev_account->is_bankrupt != 0U) {
            out.cross = *prev_cross;
            out.total_work = 0;
            return V15_SIM_OK;
        }

        std::vector<int64_t> open_px_v(n_assets, 1LL);
        std::vector<int64_t> adv_v(n_assets, 1LL);
        std::vector<int64_t> sigma_v(n_assets, 0LL);
        std::vector<int64_t> q_v(n_assets, 0LL);
        for (uint32_t i = 0U; i < n_assets; ++i) {
            q_v[i] = out.trades[i].exec_qty_micro;
            if (use_bars[i].open_px_i64 > 0LL && use_bars[i].adv_micro > 0LL) {
                open_px_v[i] = use_bars[i].open_px_i64;
                adv_v[i] = use_bars[i].adv_micro;
                sigma_v[i] = (use_bars[i].sigma_q32 >= 0LL) ? use_bars[i].sigma_q32 : 0LL;
            } else {
                open_px_v[i] = (prev_assets[i].last_valid_mark_px_i64 > 0LL)
                                   ? prev_assets[i].last_valid_mark_px_i64
                                   : 1LL;
                adv_v[i] = 1LL;
                sigma_v[i] = 0LL;
            }
        }

        V15I128Wire total_work_w = V15I128Wire::from_i128(0);
        uint8_t pullback_applied = 0U;
        const int32_t cst = v15_wave4_ow3_cross_step_checked(
            n_assets, prev_cross, open_px_v.empty() ? nullptr : open_px_v.data(),
            adv_v.empty() ? nullptr : adv_v.data(), sigma_v.empty() ? nullptr : sigma_v.data(),
            b_tilde_q32_nk, q_v.empty() ? nullptr : q_v.data(), 1U, &out.cross, nullptr,
            out.asset_work.empty() ? nullptr : out.asset_work.data(), &total_work_w,
            &pullback_applied);
        if (cst != V15_SIM_OK) {
            return cst;
        }
        out.total_work = total_work_w.to_i128();
        return V15_SIM_OK;
    };

    CrossStepStaged staged;
    const int32_t st0 = eval_trial(bars, bars_ex, staged);
    if (st0 != V15_SIM_OK) {
        return st0;
    }

    // [W5E2-P0-3(b)]: Cash-only / CN_A pre-trade solvency guard under OW3-Cross (cash_femto >= 0!)
    const uint8_t eff_margin_mode =
        (prev_account->has_committed_avail_ts != 0U && cfg->margin_mode == V15_MARGIN_AUTO)
            ? prev_account->margin_mode
            : cfg->margin_mode;
    const bool enforce_cash_nonneg =
        (cfg->enforce_margin_and_bankruptcy != 0U) &&
        ((prev_cross->domain_id == V15_MARKET_CN_A) ||
         (resolve_asset_margin_mode(eff_margin_mode, prev_cross->domain_id) == V15_MARGIN_CASH));
    if (enforce_cash_nonneg && prev_account->is_bankrupt == 0U && staged.acc.is_bankrupt == 0U) {
        i128 post_cash_est = 0;
        if (!checked_sub_i128(staged.acc.cash_femto.to_i128(), staged.total_work, post_cash_est)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        bool has_pos_buy = false;
        std::vector<int64_t> base_buys(n_assets, 0LL);
        for (uint32_t i = 0U; i < n_assets; ++i) {
            if (staged.trades[i].exec_qty_micro > 0LL) {
                base_buys[i] = staged.trades[i].exec_qty_micro;
                has_pos_buy = true;
            }
        }
        if (post_cash_est < 0 && has_pos_buy) {
            std::vector<V15BarInputV3> b_try(bars, bars + n_assets);
            std::vector<V15BarInputV3Ex> bx_try;
            if (bars_ex != nullptr && n_assets > 0U) {
                bx_try.assign(bars_ex, bars_ex + n_assets);
            }
            auto apply_scale = [&](uint64_t s_q30) {
                for (uint32_t i = 0U; i < n_assets; ++i) {
                    if (base_buys[i] > 0LL) {
                        const int64_t scaled = static_cast<int64_t>(
                            (static_cast<u128>(static_cast<uint64_t>(base_buys[i])) *
                             static_cast<u128>(s_q30)) >>
                            30U);
                        b_try[i].target_delta_qty_micro = scaled;
                        if (!bx_try.empty()) {
                            bx_try[i].base.target_delta_qty_micro = scaled;
                        }
                    } else {
                        b_try[i].target_delta_qty_micro = bars[i].target_delta_qty_micro;
                        if (!bx_try.empty()) {
                            bx_try[i].base.target_delta_qty_micro =
                                bars_ex[i].base.target_delta_qty_micro;
                        }
                    }
                }
            };

            CrossStepStaged best_stage;
            apply_scale(0ULL);
            const int32_t st_z =
                eval_trial(b_try.data(), bx_try.empty() ? nullptr : bx_try.data(), best_stage);
            if (st_z != V15_SIM_OK) {
                return st_z;
            }
            i128 z_cash = 0;
            if (!checked_sub_i128(best_stage.acc.cash_femto.to_i128(), best_stage.total_work,
                                  z_cash)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (best_stage.acc.is_bankrupt == 0U && z_cash >= 0) {
                uint64_t lo_s = 0ULL;
                uint64_t hi_s = (1ULL << 30U) - 1ULL;
                for (int it = 0; it < 30 && lo_s < hi_s; ++it) {
                    const uint64_t mid_s = lo_s + ((hi_s - lo_s + 1ULL) >> 1U);
                    apply_scale(mid_s);
                    CrossStepStaged cand;
                    const int32_t st_c = eval_trial(
                        b_try.data(), bx_try.empty() ? nullptr : bx_try.data(), cand);
                    if (st_c != V15_SIM_OK) {
                        return st_c;
                    }
                    i128 cand_cash = 0;
                    if (!checked_sub_i128(cand.acc.cash_femto.to_i128(), cand.total_work,
                                          cand_cash)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    if (cand.acc.is_bankrupt == 0U && cand_cash >= 0) {
                        lo_s = mid_s;
                        best_stage = std::move(cand);
                    } else {
                        hi_s = mid_s - 1ULL;
                    }
                }
                staged = std::move(best_stage);
            }
        }
    }

    // [W5E2-P0-2(a/b)]: Reconcile per-asset trades.notional_femto & exec_px_i64 + cash/NAV/ruin!
    if (prev_account->is_bankrupt == 0U) {
        for (uint32_t i = 0U; i < n_assets; ++i) {
            const int64_t eqty = staged.trades[i].exec_qty_micro;
            const i128 aw_i = staged.asset_work[i].to_i128();
            if (eqty == 0LL || aw_i == 0) {
                continue;
            }
            i128 nxt_not = 0;
            if (!checked_add_i128(staged.trades[i].notional_femto.to_i128(), aw_i, nxt_not)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            staged.trades[i].notional_femto = V15I128Wire::from_i128(nxt_not);
            const i128 eff_num = (eqty > 0LL) ? nxt_not : -nxt_not;
            if (eff_num <= 0) {
                staged.trades[i].exec_px_i64 = 1LL;
            } else {
                i128 cum_avg_px = 0;
                const uint64_t abs_net = abs_i64_to_u64(eqty);
                if (!round_ties_even_div_i128(eff_num, static_cast<i128>(abs_net), cum_avg_px) ||
                    cum_avg_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                staged.trades[i].exec_px_i64 =
                    (cum_avg_px > 1) ? static_cast<int64_t>(cum_avg_px) : 1LL;
            }
        }

        const i128 total_work = staged.total_work;
        if (total_work != 0) {
            i128 imp_femto = staged.acc.realized_impact_femto.to_i128();
            if (!checked_add_i128(imp_femto, total_work, imp_femto)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            staged.acc.realized_impact_femto = V15I128Wire::from_i128(imp_femto);

            if (staged.acc.is_bankrupt != 0U) {
                // Same-step bankruptcy already occurred inside v15_step_world_v3_wave4:
                // fold total_work into realized_ruin_writeoff_femto consistently!
                if (next_ext != nullptr) {
                    const i128 prev_rw =
                        (prev_ext != nullptr) ? prev_ext->realized_ruin_writeoff_femto.to_i128() : 0;
                    i128 cur_rw = staged.ext.realized_ruin_writeoff_femto.to_i128();
                    const i128 step_rw = cur_rw - prev_rw;
                    const i128 adj = (total_work >= 0) ? total_work : std::max(-step_rw, total_work);
                    if (!checked_add_i128(cur_rw, adj, cur_rw)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    staged.ext.realized_ruin_writeoff_femto = V15I128Wire::from_i128(cur_rw);
                }
            } else {
                i128 cash_femto = staged.acc.cash_femto.to_i128();
                i128 nav_femto = staged.acc.nav_femto.to_i128();
                if (!checked_sub_i128(cash_femto, total_work, cash_femto) ||
                    !checked_sub_i128(nav_femto, total_work, nav_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                staged.acc.cash_femto = V15I128Wire::from_i128(cash_femto);
                staged.acc.nav_femto = V15I128Wire::from_i128(nav_femto);

                // Cross-impact-triggered absorbing bankruptcy: write off exact -nav_femto
                // (immune to stale_haircut_ppb mark drift!) and zero cash/receivable/positions!
                if (cfg->enforce_margin_and_bankruptcy != 0U && nav_femto <= 0) {
                    staged.acc.is_bankrupt = 1U;
                    staged.acc.margin_call_active = 1U;
                    for (uint32_t i = 0U; i < n_assets; ++i) {
                        if (staged.assets[i].qty_micro != 0LL) {
                            staged.assets[i].qty_micro = 0LL;
                            staged.assets[i].locked_buy_qty_micro = 0LL;
                            staged.assets[i].sellable_start_micro = 0LL;
                            if (!staged.assets_ex.empty()) {
                                staged.assets_ex[i].base = staged.assets[i];
                            }
                            staged.trades[i].reason = V15_EXEC_MARGIN_LIQUIDATION;
                        }
                    }
                    if (nav_femto < 0 && next_ext != nullptr) {
                        i128 rw = staged.ext.realized_ruin_writeoff_femto.to_i128();
                        if (!checked_add_i128(rw, -nav_femto, rw)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        staged.ext.realized_ruin_writeoff_femto = V15I128Wire::from_i128(rw);
                    }
                    staged.acc.cash_femto = V15I128Wire::from_i128(0);
                    staged.acc.receivable_femto = V15I128Wire::from_i128(0);
                    staged.acc.nav_femto = V15I128Wire::from_i128(0);
                    if (next_w4_ext != nullptr) {
                        staged.w4_ext.short_proceeds_femto = V15I128Wire::from_i128(0);
                    }
                }
            }
        }
    }

    // Commit transactional outputs atomically
    if (n_assets > 0U) {
        std::memcpy(next_assets, staged.assets.data(), n_assets * sizeof(V15AssetStateV3));
        std::memcpy(trades, staged.trades.data(), n_assets * sizeof(V15TradeOutputV3));
        if (books != nullptr && !staged.books.empty()) {
            std::memcpy(books, staged.books.data(), n_assets * sizeof(V15FlatBookL2));
        }
        if (next_assets_ex != nullptr && !staged.assets_ex.empty()) {
            std::memcpy(next_assets_ex, staged.assets_ex.data(),
                        n_assets * sizeof(V15AssetStateV3Ex));
        }
    }
    *next_account = staged.acc;
    if (next_ext != nullptr) {
        *next_ext = staged.ext;
    }
    if (next_w4_ext != nullptr) {
        *next_w4_ext = staged.w4_ext;
    }
    *next_cross = staged.cross;
    return V15_SIM_OK;
}

}  // extern "C"
