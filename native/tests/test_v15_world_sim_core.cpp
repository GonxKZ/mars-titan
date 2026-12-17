#include "mars_titan/simulation.h"
#include "v15_exact_math.hpp"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace mars_titan::v15;

namespace {

int g_tests_passed = 0;

void require(bool cond, const char *msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

std::string hex32(const uint8_t digest[32]) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (int i = 0; i < 32; ++i) {
        oss << std::setw(2) << static_cast<unsigned>(digest[i]);
    }
    return oss.str();
}

void test_abi_natural_alignment() {
    V15AbiLayout lay{};
    v15_get_abi_layout(&lay);
    require(lay.sizeof_i128_wire == 16U && lay.alignof_i128_wire == 8U, "I128Wire ABI");
    require(lay.sizeof_div_slot == 48U && lay.alignof_div_slot == 8U, "DivSlot ABI");
    require(lay.sizeof_corp_event_rec == 16U && lay.alignof_corp_event_rec == 8U,
            "CorpEventRec ABI");
    require(lay.sizeof_flat_book == 1176U && lay.alignof_flat_book == 8U, "FlatBookL2 ABI");
    require(lay.sizeof_asset_state == 1520U && lay.alignof_asset_state == 8U, "AssetStateV3 ABI");
    require(lay.sizeof_bar_input == 152U && lay.alignof_bar_input == 8U, "BarInputV3 ABI");
    require(lay.sizeof_account_state == 160U && lay.alignof_account_state == 8U, "AccountState ABI");
    require(lay.sizeof_trade_output == 56U && lay.alignof_trade_output == 8U, "TradeOutput ABI");
    require(lay.sizeof_step_config == 80U && lay.alignof_step_config == 8U, "StepConfig ABI");
    std::cout << "[PASS] C wire ABI natural alignment (all wire structs alignof==8, zero hidden pad)\n";
    ++g_tests_passed;
}

void test_exp_neg_q32_golden_and_ulp() {
    struct Vec {
        uint64_t x;
        uint64_t expected;
    };
    // Exact 6 canonical hex golden vectors from V15 spec §17.5.1
    constexpr std::array<Vec, 6> golden = {{
        {0x40000000ULL, 0x0c75f7cf6ULL},
        {0x80000000ULL, 0x09b4597e4ULL},
        {0xb17217f8ULL, 0x080000000ULL},
        {0x100000000ULL, 0x05e2d58d9ULL},
        {0x280000000ULL, 0x0150385c1ULL},
        {0x1700000000ULL, 0x000000000ULL},
    }};
    for (const auto &v : golden) {
        const uint64_t got = v15_exp_neg_q32(v.x);
        require(got == v.expected, "exp_neg_q32 golden hex mismatch");
    }
    // P0-1 Pass 1B counterexample: exact rounded result is 0x80063688 (was 0x80063686 = 2 ULP!)
    require(v15_exp_neg_q32(0xB165AB36ULL) == 0x80063688ULL,
            "exp_neg_q32(0xB165AB36) must equal exact rounded 0x80063688 (0 ULP)");

    require(v15_exp_neg_q32(0ULL) == Q32_ONE, "exp_neg_q32(0) must be 1.0");
    require(v15_exp_neg_q32(33ULL * LN2_Q32) == 0ULL, "exp_neg_q32(>=33*ln2) must be 0");
    require(v15_exp_neg_q32(std::numeric_limits<uint64_t>::max()) == 0ULL, "exp_neg_q32(max)==0");

    // Dense ULP + monotonicity sweep across [0, 33*ln2] (<= 1 ULP vs long double exp)
    uint64_t max_ulp = 0;
    uint64_t prev_val = Q32_ONE;
    const uint64_t limit = 33ULL * LN2_Q32;
    const uint64_t stride = limit / 100000ULL;
    for (uint64_t x = 0ULL; x <= limit; x += stride) {
        const uint64_t got = v15_exp_neg_q32(x);
        require(got <= prev_val, "exp_neg_q32 must be monotonically non-increasing");
        prev_val = got;
        const long double xd = static_cast<long double>(x) / static_cast<long double>(Q32_ONE);
        const long double exact = std::exp(-xd) * static_cast<long double>(Q32_ONE);
        const uint64_t ref = static_cast<uint64_t>(std::llround(exact));
        const uint64_t ulp = (got >= ref) ? (got - ref) : (ref - got);
        if (ulp > max_ulp) {
            max_ulp = ulp;
        }
        require(ulp <= 1ULL, "exp_neg_q32 exceeded 1 ULP");
    }
    // Fine check near every k * LN2_Q32 boundary and around 0xB165AB36
    for (uint64_t k = 0; k <= 33ULL; ++k) {
        const uint64_t center = k * LN2_Q32;
        const uint64_t lo_x = (center > 32ULL) ? (center - 32ULL) : 0ULL;
        const uint64_t hi_x = center + 32ULL;
        uint64_t p_local = v15_exp_neg_q32(lo_x);
        for (uint64_t x = lo_x; x <= hi_x; ++x) {
            const uint64_t got = v15_exp_neg_q32(x);
            require(got <= p_local, "exp_neg_q32 monotonic near k*ln2");
            p_local = got;
            const long double xd = static_cast<long double>(x) / static_cast<long double>(Q32_ONE);
            const long double exact = std::exp(-xd) * static_cast<long double>(Q32_ONE);
            const uint64_t ref = static_cast<uint64_t>(std::llround(exact));
            const uint64_t ulp = (got >= ref) ? (got - ref) : (ref - got);
            require(ulp <= 1ULL, "exp_neg_q32 <= 1 ULP near k*ln2");
        }
    }
    std::cout << "[PASS] exp_neg_q32 (6/6 golden hex + 0xB165AB36==0x80063688 + 100k sweep max_ulp="
              << max_ulp << ")\n";
    ++g_tests_passed;
}

void test_philox4x32_10_kat_and_exhaustion() {
    uint32_t out[4] = {0, 0, 0, 0};
    require(v15_philox4x32_10(0U, 0U, 0U, 0U, 0U, 0U, out) == V15_SIM_OK, "philox zero call");
    require(out[0] == 0x6627e8d5U && out[1] == 0xe169c58dU && out[2] == 0xbc57ac4cU &&
                out[3] == 0x9b00dbd8U,
            "philox KAT #1 (all zeros) mismatch");

    require(v15_philox4x32_10(0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU,
                              0xffffffffU, out) == V15_SIM_OK,
            "philox ffff call");
    require(out[0] == 0x408f276dU && out[1] == 0x41c83b0eU && out[2] == 0xa20bc7c6U &&
                out[3] == 0x6d5451fdU,
            "philox KAT #2 (all ffff) mismatch");

    require(v15_philox4x32_10(0x243f6a88U, 0x85a308d3U, 0x13198a2eU, 0x03707344U, 0xa4093822U,
                              0x299f31d0U, out) == V15_SIM_OK,
            "philox pi call");
    require(out[0] == 0xd16cfe09U && out[1] == 0x94fdccebU && out[2] == 0x5001e420U &&
                out[3] == 0x24126ea1U,
            "philox KAT #3 (pi digits) mismatch");

    uint32_t a[4]{}, b[4]{};
    const int64_t uid_a = 0x0000000100001234LL;
    const int64_t uid_b = 0x0000000200001234LL;
    require(v15_philox4x32_10_world(42U, 7U, 10U, uid_a, 1U, 0U, a) == V15_SIM_OK, "uid_a");
    require(v15_philox4x32_10_world(42U, 7U, 10U, uid_b, 1U, 0U, b) == V15_SIM_OK, "uid_b");
    require(a[0] != b[0] || a[1] != b[1], "64-bit asset_uid high bits must affect Philox output");

    require(v15_philox4x32_10_world(42U, 7U, 0xFFFFFFFFU, uid_a, 1U, 0U, a) ==
                V15_SIM_COUNTER_EXHAUSTED,
            "step_idx exhaustion must fail-closed");
    require(v15_philox4x32_10_world(42U, 7U, 10U, uid_a, 1U, 0xFFFFFFU, a) ==
                V15_SIM_COUNTER_EXHAUSTED,
            "event_ordinal exhaustion must fail-closed");

    std::cout << "[PASS] Philox4x32-10 (3/3 Random123 KAT + 64-bit UID + exhaustion guard)\n";
    ++g_tests_passed;
}

void test_isqrt_muldiv_u256_edge_cases() {
    uint64_t lo = 0, hi = 0;
    require(v15_isqrt_muldiv_u256(1ULL, 0ULL, 64U, 0ULL, 0ULL, 0U, &lo, &hi) == V15_SIM_DIV_BY_ZERO,
            "div by zero must fail");
    require(v15_isqrt_muldiv_u256(0ULL, 0ULL, 64U, 7ULL, 0ULL, 0U, &lo, &hi) == V15_SIM_OK &&
                lo == 0ULL && hi == 0ULL,
            "zero num -> 0");
    require(v15_isqrt_muldiv_u256(1ULL, 0ULL, 64U, 1ULL, 0ULL, 0U, &lo, &hi) == V15_SIM_OK &&
                lo == Q32_ONE && hi == 0ULL,
            "sqrt(1<<64) == 2^32");
    require(v15_isqrt_muldiv_u256(0ULL, 9ULL, 64U, 0ULL, 1ULL, 0U, &lo, &hi) == V15_SIM_OK &&
                lo == 3ULL * Q32_ONE && hi == 0ULL,
            "u256 huge num >= 2^64 shift=64 exact");
    require(v15_isqrt_muldiv_u256(std::numeric_limits<uint64_t>::max(),
                                  std::numeric_limits<uint64_t>::max(), 128U, 1ULL, 0ULL, 0U, &lo,
                                  &hi) == V15_SIM_OK,
            "max u256 floor ok");
    const u128 max_root = (static_cast<u128>(hi) << 64U) | static_cast<u128>(lo);
    require(max_root == U128_MAX, "floor(sqrt((2^128-1)<<128)) == 2^128-1");
    require(v15_isqrt_muldiv_u256(9ULL, 0ULL, 0U, 4ULL, 0ULL, 0U, &lo, &hi) == V15_SIM_OK &&
                lo == 1ULL,
            "floor(sqrt(9/4)) == 1");
    require(v15_isqrt_muldiv_u256(9ULL, 0ULL, 0U, 4ULL, 0ULL, 1U, &lo, &hi) == V15_SIM_OK &&
                lo == 2ULL,
            "nearest_even(sqrt(9/4)=1.5) == 2");
    require(v15_isqrt_muldiv_u256(25ULL, 0ULL, 0U, 4ULL, 0ULL, 1U, &lo, &hi) == V15_SIM_OK &&
                lo == 2ULL,
            "nearest_even(sqrt(25/4)=2.5) == 2");
    require(v15_isqrt_muldiv_u256(26ULL, 0ULL, 0U, 4ULL, 0ULL, 1U, &lo, &hi) == V15_SIM_OK &&
                lo == 3ULL,
            "nearest(sqrt(26/4)) == 3");
    require(v15_isqrt_muldiv_u256(49ULL, 0ULL, 0U, 4ULL, 0ULL, 1U, &lo, &hi) == V15_SIM_OK &&
                lo == 4ULL,
            "nearest_even(sqrt(49/4)=3.5) == 4");
    require(v15_isqrt_muldiv_u256(0ULL, 1ULL << 63U, 129U, 1ULL, 0ULL, 0U, &lo, &hi) ==
                V15_SIM_ARITH_OVERFLOW,
            "u256 shift overflow detected");

    std::cout << "[PASS] isqrt_muldiv_u256 (u256 huge inputs + exact floor/nearest-even + div0/overflow)\n";
    ++g_tests_passed;
}

void test_dd64_cancellation_and_two_prod() {
    const std::array<double, 4> cancel_vals = {1e16, 1.0, 1.0, -1e16};
    double hi = 0.0, lo = 0.0;
    v15_dd64_sum(cancel_vals.data(), cancel_vals.size(), &hi, &lo);
    require((hi + lo) == 2.0, "DD64 must survive 1e16 + 1 + 1 - 1e16 == 2.0");

    const double a = 1.0 + std::ldexp(1.0, -27);
    double p_hi = 0.0, p_lo = 0.0;
    v15_dd64_two_prod(a, a, &p_hi, &p_lo);
    require(p_lo == std::ldexp(1.0, -54), "DD64 TwoProd exact low limb");

    // P1-2 check: two_prod(1.1, 1.0) MUST have exact zero low limb
    v15_dd64_two_prod(1.1, 1.0, &p_hi, &p_lo);
    require(p_hi == 1.1 && p_lo == 0.0, "DD64 TwoProd(1.1, 1.0) == (1.1, 0.0)");

    std::cout << "[PASS] DD64 TwoSum/TwoProd catastrophic cancellation + exact (1.1, 1.0)\n";
    ++g_tests_passed;
}

void test_level33_transactional_rollback_and_crossing_purge() {
    V15FlatBookL2 book{};
    std::memset(&book, 0, sizeof(book));
    const int64_t t0 = 1'000'000'000'000LL;
    const int64_t tape_vol = 500 * QTY_MICRO_SCALE;
    const int64_t fill_vol = 200 * QTY_MICRO_SCALE;

    for (uint32_t lv = 0; lv < DEPL_TABLE_SLOTS; ++lv) {
        int64_t v_eff = 0, ded = 0;
        const int64_t px = (100 + static_cast<int64_t>(lv)) * PRICE_TICK_SCALE;
        const auto st = v15_book_query_and_deplete(&book, 1U, px, tape_vol, t0 + lv * 1000LL, 0ULL,
                                                   fill_vol, 0U, &v_eff, &ded);
        require(st == V15_SIM_OK && v_eff == tape_vol && ded == 0LL, "slot 0..31 insert");
    }

    // P1-3: Transactional rollback on strict DEPL_TABLE_OVERFLOW with positive pre-existing overflow!
    {
        V15FlatBookL2 strict_book = book;
        strict_book.overflow_shadow_depl_i64[1] = 200LL * QTY_MICRO_SCALE;
        strict_book.overflow_ts_ns[1] = t0;
        const V15FlatBookL2 before = strict_book;

        int64_t v_eff = -1, ded = -1;
        const int64_t px33 = 132LL * PRICE_TICK_SCALE;
        const int64_t small_tape = 150LL * QTY_MICRO_SCALE;
        const auto st1 = v15_book_query_and_deplete(&strict_book, 1U, px33, small_tape,
                                                    t0 + 40000LL, 0ULL, 0LL, 1U, &v_eff, &ded);
        require(st1 == V15_SIM_DEPL_TABLE_OVERFLOW, "strict level-33 overflow must fail-closed");
        require(std::memcmp(&strict_book, &before, sizeof(V15FlatBookL2)) == 0,
                "P1-3: rejected DEPL_TABLE_OVERFLOW MUST NOT mutate book/overflow/timestamps!");

        // Retry produces identical status and still leaves book unchanged
        const auto st2 = v15_book_query_and_deplete(&strict_book, 1U, px33, small_tape,
                                                    t0 + 40000LL, 0ULL, 0LL, 1U, &v_eff, &ded);
        require(st2 == V15_SIM_DEPL_TABLE_OVERFLOW, "retry must also fail identically");
        require(std::memcmp(&strict_book, &before, sizeof(V15FlatBookL2)) == 0,
                "retry leaves book identical");
    }

    // Conservative overflow bucket mode: level 33 evicts oldest slot (px=100, depl=200)
    {
        int64_t v_eff = 0, ded = 0;
        const int64_t px33 = 132LL * PRICE_TICK_SCALE;
        const auto st = v15_book_query_and_deplete(&book, 1U, px33, tape_vol, t0 + 40000LL, 0ULL,
                                                   fill_vol, 0U, &v_eff, &ded);
        require(st == V15_SIM_OK && v_eff == tape_vol && ded == 0LL, "level-33 evict ok");
        require(book.overflow_shadow_depl_i64[1] == fill_vol,
                "evicted positive depletion must enter overflow bucket");
        require(book.extreme_px_i64[1] == px33, "ask extreme_px tracks highest depleted ask");
    }

    // Revisit evicted level (px=100) with zero decay -> deduct = min(150, 200) = 150, V_eff == 0!
    {
        int64_t v_eff = 0, ded = 0;
        const int64_t px0 = 100LL * PRICE_TICK_SCALE;
        const int64_t small_tape = 150 * QTY_MICRO_SCALE;
        const auto st = v15_book_query_and_deplete(&book, 1U, px0, small_tape, t0 + 50000LL, 0ULL,
                                                   0LL, 0U, &v_eff, &ded);
        require(st == V15_SIM_OK && ded == small_tape && v_eff == 0LL, "revisit blocks phantom liq");
        require(book.overflow_shadow_depl_i64[1] == (50 + 200) * QTY_MICRO_SCALE,
                "overflow conservation exact after revisit + eviction");
    }

    // P1-3: Crossing reset — observing a bid STRICTLY ABOVE extreme_px_i64[1] (132) purges ask overflow!
    {
        int64_t v_eff = 0, ded = 0;
        const int64_t crossing_bid = 133LL * PRICE_TICK_SCALE;
        const auto st = v15_book_query_and_deplete(&book, 0U, crossing_bid, tape_vol, t0 + 60000LL,
                                                   0ULL, 0LL, 0U, &v_eff, &ded);
        require(st == V15_SIM_OK, "crossing bid query ok");
        require(book.overflow_shadow_depl_i64[1] == 0LL,
                "P1-3: crossing strictly above extreme ask must purge ask overflow to 0");
    }

    std::cout << "[PASS] Level-33 transactional rollback + overflow conservation + crossing reset\n";
    ++g_tests_passed;
}

void test_p0_3_4_5_6_7_audit_counterexamples() {
    V15StepConfigV3 cfg{};
    cfg.decision_ts_ns = 1'680'000'000'000'000'000LL;
    cfg.open_ts_ns = cfg.decision_ts_ns + 1'000'000'000LL;
    cfg.close_ts_ns = cfg.open_ts_ns + 20'000'000'000'000LL;
    cfg.world_seed = 77U;
    cfg.env_id = 0U;
    cfg.step_idx = 0U;
    cfg.n_assets = 1U;
    cfg.rho_ow_step_q32 = LN2_Q32;

    V15AccountStateV3 acc0{};
    acc0.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);

    // P0-3a: INT64_MIN desired quantity -> V15_SIM_ARITH_OVERFLOW (no UB!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3001LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.target_delta_qty_micro = std::numeric_limits<int64_t>::min();
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_ARITH_OVERFLOW,
                "P0-3: INT64_MIN target_delta_qty_micro must return ARITH_OVERFLOW");
    }

    // P0-3b: CN Main prev_close = open = 9e18 -> V15_SIM_ARITH_OVERFLOW (never wraps negative!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3002LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 9'000'000'000'000'000'000LL;
        b.open_px_i64 = 9'000'000'000'000'000'000LL;
        b.close_px_i64 = 9'000'000'000'000'000'000LL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_ARITH_OVERFLOW,
                "P0-3: CN Main 9e18 upper limit overflow must return ARITH_OVERFLOW");
    }

    // P0-4: Cross-asset dividend receivable isolation & sell-before-pay-date entitlement preservation
    {
        V15StepConfigV3 cfg2 = cfg;
        cfg2.n_assets = 2U;
        std::array<V15AssetStateV3, 2> a{};
        a[0].asset_uid = 0x4001LL;
        a[0].qty_micro = 100LL * QTY_MICRO_SCALE;  // Holds 100 of A
        a[0].market_id = V15_MARKET_US_EQ;
        a[0].lot_size_micro = QTY_MICRO_SCALE;
        a[1].asset_uid = 0x4002LL;
        a[1].qty_micro = 0LL;                      // Holds 0 of B
        a[1].market_id = V15_MARKET_US_EQ;
        a[1].lot_size_micro = QTY_MICRO_SCALE;

        std::array<V15BarInputV3, 2> b{};
        for (auto &bar : b) {
            bar.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
            bar.open_px_i64 = 10LL * PRICE_TICK_SCALE;
            bar.close_px_i64 = 10LL * PRICE_TICK_SCALE;
            bar.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            bar.new_session_day = 1U;
        }
        // Step 0: Asset A goes ex-dividend $1/share -> receivable = 100
        b[0].dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
        b[0].ex_corp_event_id = 9001ULL;
        std::array<V15AssetStateV3, 2> a1{};
        V15AccountStateV3 acc1{};
        std::array<V15TradeOutputV3, 2> tr{};
        require(v15_step_world_v3(&cfg2, a.data(), b.data(), &acc0, nullptr, a1.data(), &acc1,
                                  tr.data()) == V15_SIM_OK,
                "P0-4 step 0 ex-div ok");
        const i128 div100 = static_cast<i128>(100LL) * FEMTO_SCALE;
        require(acc1.receivable_femto.to_i128() == div100, "A receivable == 100");
        require(acc1.cash_femto.to_i128() == acc0.cash_femto.to_i128(), "cash unchanged on ex-div");

        // Step 1: Asset B pays dividend (unheld!) AND Asset A sells all 100 shares before A's pay date!
        cfg2.step_idx = 1U;
        cfg2.decision_ts_ns = cfg.close_ts_ns + 1000LL;
        cfg2.open_ts_ns = cfg2.decision_ts_ns + 1000LL;
        cfg2.close_ts_ns = cfg2.open_ts_ns + 1000LL;
        b[0].dividend_px_i64 = 0LL;
        b[0].ex_corp_event_id = 0ULL;
        b[0].target_delta_qty_micro = -100LL * QTY_MICRO_SCALE;  // Sell all of A!
        b[1].pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;      // Unheld B pays!
        std::array<V15AssetStateV3, 2> a2{};
        V15AccountStateV3 acc2{};
        require(v15_step_world_v3(&cfg2, a1.data(), b.data(), &acc1, nullptr, a2.data(), &acc2,
                                  tr.data()) == V15_SIM_OK,
                "P0-4 step 1 B pay + A sell ok");
        require(acc2.receivable_femto.to_i128() == div100,
                "P0-4: B pay-date MUST NOT release A's receivable!");
        require(a2[0].qty_micro == 0LL, "A sold all shares");

        // Step 2: A's own pay-date arrives while qty_A == 0 -> frozen entitlement 100 settles to cash!
        cfg2.step_idx = 2U;
        cfg2.decision_ts_ns = cfg2.close_ts_ns + 1000LL;
        cfg2.open_ts_ns = cfg2.decision_ts_ns + 1000LL;
        cfg2.close_ts_ns = cfg2.open_ts_ns + 1000LL;
        b[0].target_delta_qty_micro = 0LL;
        b[0].pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
        b[0].pay_corp_event_id = 9001ULL;
        b[1].pay_dividend_px_i64 = 0LL;
        std::array<V15AssetStateV3, 2> a3{};
        V15AccountStateV3 acc3{};
        require(v15_step_world_v3(&cfg2, a2.data(), b.data(), &acc2, nullptr, a3.data(), &acc3,
                                  tr.data()) == V15_SIM_OK,
                "P0-4 step 2 A pay ok");
        require(acc3.receivable_femto.to_i128() == 0, "A receivable settled to 0");
        require(acc3.cash_femto.to_i128() == acc2.cash_femto.to_i128() + div100,
                "P0-4: A frozen entitlement settles even after selling A!");

        // Step 3: Duplicate pay-date for event 9001 settles ZERO (idempotent!)
        cfg2.step_idx = 3U;
        cfg2.decision_ts_ns = cfg2.close_ts_ns + 1000LL;
        cfg2.open_ts_ns = cfg2.decision_ts_ns + 1000LL;
        cfg2.close_ts_ns = cfg2.open_ts_ns + 1000LL;
        std::array<V15AssetStateV3, 2> a4{};
        V15AccountStateV3 acc4{};
        require(v15_step_world_v3(&cfg2, a3.data(), b.data(), &acc3, nullptr, a4.data(), &acc4,
                                  tr.data()) == V15_SIM_OK,
                "P0-4 step 3 dup pay ok");
        require(acc4.cash_femto.to_i128() == acc3.cash_femto.to_i128(),
                "P0-4: duplicate pay-date must NOT double-pay");

        // Pass 2B P0-4a: Book and pay 9 distinct unit dividends (1..9), THEN replay event 1!
        // Must credit EXACTLY 9 units (never 10!), and simultaneous pay-1 + ex-9 when 8 slots full works!
        {
            V15AssetStateV3 sa{};
            sa.asset_uid = 0x4010LL;
            sa.qty_micro = 1LL * QTY_MICRO_SCALE;  // 1 held share
            sa.market_id = V15_MARKET_US_EQ;
            sa.lot_size_micro = QTY_MICRO_SCALE;
            V15AccountStateV3 sacc{};
            const i128 base_cash = static_cast<i128>(1'000LL) * FEMTO_SCALE;
            sacc.cash_femto = V15I128Wire::from_i128(base_cash);
            V15StepConfigV3 scfg = cfg;
            scfg.n_assets = 1U;
            int64_t ts_cur = cfg.decision_ts_ns;

            // Book 8 pending events (IDs 1..8)
            for (uint64_t ev = 1ULL; ev <= 8ULL; ++ev) {
                scfg.step_idx = static_cast<uint32_t>(ev);
                scfg.decision_ts_ns = ts_cur;
                scfg.open_ts_ns = ts_cur + 100LL;
                scfg.close_ts_ns = ts_cur + 200LL;
                ts_cur += 1000LL;
                V15BarInputV3 sb{};
                sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.open_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.ex_corp_event_id = ev;
                sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
                sb.new_session_day = 1U;
                V15AssetStateV3 nsa{};
                V15AccountStateV3 nsacc{};
                V15TradeOutputV3 ntr{};
                require(v15_step_world_v3(&scfg, &sa, &sb, &sacc, nullptr, &nsa, &nsacc, &ntr) ==
                            V15_SIM_OK,
                        "P0-4 8-pending book ok");
                sa = nsa;
                sacc = nsacc;
            }
            // ID-less payment (pay_corp_event_id == 0) with pending slots MUST fail closed!
            {
                scfg.step_idx = 9U;
                scfg.decision_ts_ns = ts_cur;
                scfg.open_ts_ns = ts_cur + 100LL;
                scfg.close_ts_ns = ts_cur + 200LL;
                V15BarInputV3 sb{};
                sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.open_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.pay_corp_event_id = 0ULL;
                sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
                V15AssetStateV3 nsa{};
                V15AccountStateV3 nsacc{};
                V15TradeOutputV3 ntr{};
                require(v15_step_world_v3(&scfg, &sa, &sb, &sacc, nullptr, &nsa, &nsacc, &ntr) ==
                            V15_SIM_INVALID_ARGUMENT,
                        "P0-4: ID-less pay with pending slots must fail closed");
            }
            // Simultaneous pay event 1 AND ex event 9 when 8 pending slots are full MUST succeed!
            {
                scfg.step_idx = 10U;
                scfg.decision_ts_ns = ts_cur;
                scfg.open_ts_ns = ts_cur + 100LL;
                scfg.close_ts_ns = ts_cur + 200LL;
                ts_cur += 1000LL;
                V15BarInputV3 sb{};
                sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.open_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.pay_corp_event_id = 1ULL;
                sb.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.ex_corp_event_id = 9ULL;
                sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
                V15AssetStateV3 nsa{};
                V15AccountStateV3 nsacc{};
                V15TradeOutputV3 ntr{};
                require(v15_step_world_v3(&scfg, &sa, &sb, &sacc, nullptr, &nsa, &nsacc, &ntr) ==
                            V15_SIM_OK,
                        "P0-4: simultaneous pay-1 + ex-9 must succeed");
                sa = nsa;
                sacc = nsacc;
            }
            // Pay remaining events 2..9
            for (uint64_t ev = 2ULL; ev <= 9ULL; ++ev) {
                scfg.step_idx = static_cast<uint32_t>(10ULL + ev);
                scfg.decision_ts_ns = ts_cur;
                scfg.open_ts_ns = ts_cur + 100LL;
                scfg.close_ts_ns = ts_cur + 200LL;
                ts_cur += 1000LL;
                V15BarInputV3 sb{};
                sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.open_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.pay_corp_event_id = ev;
                sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
                V15AssetStateV3 nsa{};
                V15AccountStateV3 nsacc{};
                V15TradeOutputV3 ntr{};
                require(v15_step_world_v3(&scfg, &sa, &sb, &sacc, nullptr, &nsa, &nsacc, &ntr) ==
                            V15_SIM_OK,
                        "P0-4 pay 2..9 ok");
                sa = nsa;
                sacc = nsacc;
            }
            require(sacc.cash_femto.to_i128() == base_cash + static_cast<i128>(9LL) * FEMTO_SCALE,
                    "P0-4: 9 events must credit exactly 9 units");
            require(sacc.receivable_femto.to_i128() == 0, "P0-4: receivables all settled");
            // Replay event 1 (both ex AND pay!) -> MUST be strict idempotent no-op (still 9, NOT 10!)
            {
                scfg.step_idx = 25U;
                scfg.decision_ts_ns = ts_cur;
                scfg.open_ts_ns = ts_cur + 100LL;
                scfg.close_ts_ns = ts_cur + 200LL;
                V15BarInputV3 sb{};
                sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.open_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.close_px_i64 = 100LL * PRICE_TICK_SCALE;
                sb.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.ex_corp_event_id = 1ULL;
                sb.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
                sb.pay_corp_event_id = 1ULL;
                sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
                V15AssetStateV3 nsa{};
                V15AccountStateV3 nsacc{};
                V15TradeOutputV3 ntr{};
                require(v15_step_world_v3(&scfg, &sa, &sb, &sacc, nullptr, &nsa, &nsacc, &ntr) ==
                            V15_SIM_OK,
                        "P0-4 replay-1 step ok");
                require(nsacc.cash_femto.to_i128() ==
                            base_cash + static_cast<i128>(9LL) * FEMTO_SCALE,
                        "P0-4: replaying event 1 after 9 events must NOT credit 10th unit!");
                require(nsacc.receivable_femto.to_i128() == 0,
                        "P0-4: replaying event 1 must NOT re-book receivable!");
            }
        }

        // Pass 2B P0-4b: Short PIL idempotency (replaying same ex_corp_event_id must NOT double-debit!)
        {
            V15AssetStateV3 sh{};
            sh.asset_uid = 0x4020LL;
            sh.qty_micro = -10LL * QTY_MICRO_SCALE;
            sh.market_id = V15_MARKET_US_EQ;
            sh.lot_size_micro = QTY_MICRO_SCALE;
            V15AccountStateV3 sh_acc{};
            const i128 base_cash = static_cast<i128>(10'000LL) * FEMTO_SCALE;
            sh_acc.cash_femto = V15I128Wire::from_i128(base_cash);
            V15StepConfigV3 scfg = cfg;
            scfg.n_assets = 1U;
            V15BarInputV3 sb{};
            sb.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
            sb.open_px_i64 = 99LL * PRICE_TICK_SCALE;
            sb.close_px_i64 = 99LL * PRICE_TICK_SCALE;
            sb.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            sb.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            V15AssetStateV3 nsh{};
            V15AccountStateV3 nsh_acc{};
            V15TradeOutputV3 ntr{};
            // ID-less short PIL MUST fail closed!
            sb.ex_corp_event_id = 0ULL;
            require(v15_step_world_v3(&scfg, &sh, &sb, &sh_acc, nullptr, &nsh, &nsh_acc, &ntr) ==
                        V15_SIM_INVALID_ARGUMENT,
                    "P0-4: ID-less short PIL must fail closed");
            // First short PIL debit with explicit event ID 501
            sb.ex_corp_event_id = 501ULL;
            require(v15_step_world_v3(&scfg, &sh, &sb, &sh_acc, nullptr, &nsh, &nsh_acc, &ntr) ==
                        V15_SIM_OK,
                    "P0-4 short PIL first debit ok");
            require(nsh_acc.cash_femto.to_i128() ==
                        base_cash - static_cast<i128>(10LL) * FEMTO_SCALE,
                    "P0-4 short PIL debits 10 exactly once");
            // Replay event 501 -> MUST NOT double-debit!
            scfg.step_idx += 1U;
            scfg.decision_ts_ns = scfg.close_ts_ns + 1000LL;
            scfg.open_ts_ns = scfg.decision_ts_ns + 1000LL;
            scfg.close_ts_ns = scfg.open_ts_ns + 1000LL;
            V15AssetStateV3 nsh2{};
            V15AccountStateV3 nsh_acc2{};
            require(v15_step_world_v3(&scfg, &nsh, &sb, &nsh_acc, nullptr, &nsh2, &nsh_acc2,
                                      &ntr) == V15_SIM_OK,
                    "P0-4 short PIL replay ok");
            require(nsh_acc2.cash_femto.to_i128() == nsh_acc.cash_femto.to_i128(),
                    "P0-4: short PIL replay must NOT double-debit cash!");
        }
    }

    // Pass 2B 2B-P0-4, 2B-P0-5, 2B-P1-3 native closure tests!
    {
        // 2B-P0-4: Future-stamped L2 book (last_ts_ns > open_ts_ns) rejected BEFORE matching
        V15AssetStateV3 a{};
        a.asset_uid = 0x2B04LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        V15FlatBookL2 bk{};
        bk.ask_px_i64[0] = 100LL * PRICE_TICK_SCALE;
        bk.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk.last_ts_ns = cfg.open_ts_ns + 1LL;  // Future-stamped!
        const V15FlatBookL2 bk_before = bk;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, &bk, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "2B-P0-4: future-stamped L2 book must be rejected");
        require(std::memcmp(&bk, &bk_before, sizeof(V15FlatBookL2)) == 0,
                "2B-P0-4: future book rejection must leave book untouched");

        // 2B-P0-5: Missing close (close_px_i64 == 0) NEVER values held position at 0!
        V15AssetStateV3 m_a{};
        m_a.asset_uid = 0x2B05LL;
        m_a.qty_micro = 1LL * QTY_MICRO_SCALE;
        m_a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        m_a.market_id = V15_MARKET_US_EQ;
        m_a.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 m_acc{};
        m_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(900LL) * FEMTO_SCALE);
        m_acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1'000LL) * FEMTO_SCALE);
        V15BarInputV3 m_b{};
        m_b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        m_b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        m_b.close_px_i64 = 0LL;  // Missing close!
        m_b.target_delta_qty_micro = 0LL;
        m_b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        require(v15_step_world_v3(&cfg, &m_a, &m_b, &m_acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "2B-P0-5: missing close with valid prior mark succeeds");
        require(nacc.nav_femto.to_i128() == static_cast<i128>(1'000LL) * FEMTO_SCALE,
                "2B-P0-5: NAV must stay 1000 (ZERO fabricated -10% crash!)");
        require(na.mark_is_stale == 1U && na.last_valid_mark_px_i64 == 100LL * PRICE_TICK_SCALE,
                "2B-P0-5: stale mark flag set and last valid mark preserved");
        // Without any valid prior mark -> fail closed V15_SIM_UNVALUED_HOLDING!
        m_a.last_valid_mark_px_i64 = 0LL;
        require(v15_step_world_v3(&cfg, &m_a, &m_b, &m_acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_UNVALUED_HOLDING,
                "2B-P0-5: held position with zero valid mark and close<=0 must fail closed");

        // 2B-P1-3: Explicit allow_relist=1 clears prior SSR countdown, OW impact, book depletion & div slots!
        V15AssetStateV3 rl{};
        rl.asset_uid = 0x2B13LL;
        rl.market_id = V15_MARKET_US_EQ;
        rl.lot_size_micro = QTY_MICRO_SCALE;
        rl.ssr_countdown = 2U;
        rl.ow_trans_q32 = static_cast<int64_t>(Q32_ONE / 4ULL);
        rl.ow_perm_q32 = static_cast<int64_t>(Q32_ONE / 8ULL);
        rl.delisted_permanently = 1U;
        rl.corp_event_history_count = 1U;
        rl.corp_event_history[0].corp_event_id = 777ULL;
        rl.corp_event_history[0].kind_flags = CORP_EV_FLAG_EX_LONG;
        V15FlatBookL2 rl_bk{};
        rl_bk.last_ts_ns = cfg.open_ts_ns;
        rl_bk.bid_px_i64[0] = 50LL * PRICE_TICK_SCALE;
        rl_bk.bid_qty_i64[0] = 100LL * QTY_MICRO_SCALE;
        rl_bk.overflow_shadow_depl_i64[0] = 999LL * QTY_MICRO_SCALE;
        rl_bk.depl_key[0] = make_depl_key(0U, 50LL * PRICE_TICK_SCALE);
        rl_bk.depl_qty_i64[0] = 50LL * QTY_MICRO_SCALE;
        V15BarInputV3 rl_b{};
        rl_b.prev_close_px_i64 = 50LL * PRICE_TICK_SCALE;
        rl_b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        rl_b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        rl_b.target_delta_qty_micro = -10LL * QTY_MICRO_SCALE;  // Short on downtick!
        rl_b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        rl_b.uptick_flag = 0U;  // Downtick — would be SSR-blocked if old listing's SSR survived!
        rl_b.allow_relist = 1U;
        rl_b.has_book_l2 = 1U;
        require(v15_step_world_v3(&cfg, &rl, &rl_b, &acc0, &rl_bk, &na, &nacc, &tr) == V15_SIM_OK,
                "2B-P1-3: relist step ok");
        require(na.listing_epoch_id == 1ULL && na.delisted_permanently == 0U,
                "2B-P1-3: relist epoch incremented");
        require(na.ssr_countdown == 0U && tr.reason == V15_EXEC_OK &&
                    tr.exec_qty_micro == -10LL * QTY_MICRO_SCALE,
                "2B-P1-3: relist must clear old SSR so short on new listing executes!");
        require(na.ow_perm_q32 == 0LL && na.corp_event_history_count == 1U &&
                    rl_bk.overflow_shadow_depl_i64[0] == 0LL && rl_bk.bid_px_i64[0] == 0LL &&
                    rl_bk.bid_qty_i64[0] == 0LL &&
                    rl_bk.last_ts_ns == std::numeric_limits<int64_t>::min(),
                "2B-P1-3+P0-4(b): relist clears OW & L2 quotes/overflow while preserving div history");
    }

    // P0-5: BUY_EXEC, SELL_EXEC, SHORTABLE, reserved bits, persistent DELIST_TERMINAL
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x5001LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.new_session_day = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};

        // Reserved bit 12 set -> INVALID_ARGUMENT
        b.bar_tradability_bits = static_cast<uint16_t>(TRAD_BITS_DEFAULT_OPEN | 0x1000U);
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "P0-5: reserved bit 12 must be rejected");

        // BUY_EXEC clear blocks positive buy
        b.bar_tradability_bits = static_cast<uint16_t>(TRAD_BIT_TRADED | TRAD_BIT_SELL_EXEC);
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "buy_exec step ok");
        require(tr.reason == V15_EXEC_SIDE_FORBIDDEN && tr.exec_qty_micro == 0LL,
                "P0-5: BUY_EXEC clear must block buy");

        // SHORTABLE clear blocks opening short
        b.bar_tradability_bits =
            static_cast<uint16_t>(TRAD_BIT_TRADED | TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC);
        b.target_delta_qty_micro = -10LL * QTY_MICRO_SCALE;
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "shortable step ok");
        require(tr.reason == V15_EXEC_NOT_SHORTABLE && tr.exec_qty_micro == 0LL,
                "P0-5: SHORTABLE clear must block opening short");

        // DELIST_TERMINAL persists on subsequent ordinary bar!
        a.qty_micro = 10LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BIT_DELIST_TERMINAL;
        b.delist_recovery_px_i64 = 5LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 0LL;
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "delist step ok");
        require(na.delisted_permanently == 1U && na.qty_micro == 0LL, "delist latched");

        V15StepConfigV3 cfg_after = cfg;
        cfg_after.step_idx = 1U;
        cfg_after.decision_ts_ns = cfg.close_ts_ns + 1000LL;
        cfg_after.open_ts_ns = cfg_after.decision_ts_ns + 1000LL;
        cfg_after.close_ts_ns = cfg_after.open_ts_ns + 1000LL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        V15AssetStateV3 na2{};
        V15AccountStateV3 nacc2{};
        require(v15_step_world_v3(&cfg_after, &na, &b, &nacc, nullptr, &na2, &nacc2, &tr) ==
                    V15_SIM_OK,
                "post-delist step ok");
        require(tr.reason == V15_EXEC_DELISTED && tr.exec_qty_micro == 0LL && na2.qty_micro == 0LL,
                "P0-5: ordinary bar after DELIST_TERMINAL MUST NOT reopen listing!");
    }

    // P0-6: Overlapping windows (10,11,100) then (20,21,22) rejected!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x6001LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 85LL * PRICE_TICK_SCALE;  // Triggers SSR at close=100!
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.new_session_day = 1U;

        V15StepConfigV3 c1 = cfg;
        c1.decision_ts_ns = 10LL;
        c1.open_ts_ns = 11LL;
        c1.close_ts_ns = 100LL;
        V15AssetStateV3 na1{};
        V15AccountStateV3 nacc1{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&c1, &a, &b, &acc0, nullptr, &na1, &nacc1, &tr) == V15_SIM_OK,
                "step (10,11,100) ok");
        require(nacc1.has_committed_avail_ts == 1U && nacc1.last_committed_avail_ts_ns == 100LL,
                "committed avail_ts == 100");

        V15StepConfigV3 c2 = cfg;
        c2.step_idx = 1U;
        c2.decision_ts_ns = 20LL;  // Overlaps close=100!
        c2.open_ts_ns = 21LL;
        c2.close_ts_ns = 22LL;
        V15AssetStateV3 na2{};
        V15AccountStateV3 nacc2{};
        require(v15_step_world_v3(&c2, &na1, &b, &nacc1, nullptr, &na2, &nacc2, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "P0-6: overlapping window (20,21,22) after close=100 MUST be rejected!");

        c2.decision_ts_ns = 100LL;
        c2.open_ts_ns = 101LL;
        c2.close_ts_ns = 200LL;
        require(v15_step_world_v3(&c2, &na1, &b, &nacc1, nullptr, &na2, &nacc2, &tr) == V15_SIM_OK,
                "non-overlapping window (100,101,200) succeeds");
    }

    // P0-7: CN price-band touch with contra-side L2 ask depth executes (NOT falsely locked!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x7001LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.odd_lot_exit = 1U;

        V15FlatBookL2 bk{};
        std::memset(&bk, 0, sizeof(bk));
        bk.ask_px_i64[0] = 11LL * PRICE_TICK_SCALE;  // Resting ask AT +10% limit-up!
        bk.ask_qty_i64[0] = 300LL * QTY_MICRO_SCALE;

        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 11LL * PRICE_TICK_SCALE;   // Touches +10% band WITH contra ask depth!
        b.close_px_i64 = 10'400'000'000LL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        b.new_session_day = 1U;
        b.target_delta_qty_micro = 500LL * QTY_MICRO_SCALE;  // Wants 500, only 300 resting at limit

        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc0, &bk, &na, &nacc, &tr) == V15_SIM_OK,
                "P0-7 contra-depth limit touch ok");
        require(tr.exec_qty_micro == 300LL * QTY_MICRO_SCALE && tr.exec_px_i64 == 11LL * PRICE_TICK_SCALE,
                "P0-7: touching +10% with 300 contra ask depth fills 300 at limit (capped, not locked!)");
    }

    std::cout << "[PASS] Pass 1B P0-3/P0-4/P0-5/P0-6/P0-7 audit counterexamples\n";
    ++g_tests_passed;
}

void test_cn_t1_sellable_start_oddlot_and_d9_causal_open() {
    V15StepConfigV3 cfg{};
    cfg.decision_ts_ns = 1'680'000'000'000'000'000LL;
    cfg.open_ts_ns = cfg.decision_ts_ns + 1'000'000'000LL;
    cfg.close_ts_ns = cfg.open_ts_ns + 20'000'000'000'000LL;
    cfg.world_seed = 123U;
    cfg.env_id = 0U;
    cfg.step_idx = 0U;
    cfg.n_assets = 2U;
    cfg.rho_ow_step_q32 = LN2_Q32;
    cfg.ow_lambda_trans_q32 = 0ULL;
    cfg.ow_lambda_perm_q32 = 0ULL;

    std::array<V15AssetStateV3, 2> prev_assets{};
    prev_assets[0].asset_uid = 0x1001LL;
    prev_assets[0].qty_micro = 110LL * QTY_MICRO_SCALE;
    prev_assets[0].locked_buy_qty_micro = 10LL * QTY_MICRO_SCALE;
    prev_assets[0].sellable_start_micro = 100LL * QTY_MICRO_SCALE;
    prev_assets[0].lot_size_micro = 100LL * QTY_MICRO_SCALE;
    prev_assets[0].min_order_micro = 0LL;
    prev_assets[0].market_id = V15_MARKET_CN_A;
    prev_assets[0].board_type = V15_CN_BOARD_MAIN;
    prev_assets[0].odd_lot_exit = 1U;

    prev_assets[1] = prev_assets[0];
    prev_assets[1].asset_uid = 0x1002LL;
    prev_assets[1].qty_micro = 110LL * QTY_MICRO_SCALE;
    prev_assets[1].locked_buy_qty_micro = 0LL;
    prev_assets[1].sellable_start_micro = 110LL * QTY_MICRO_SCALE;

    V15AccountStateV3 prev_acc{};
    prev_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);

    std::array<V15BarInputV3, 2> bars{};
    for (auto &b : bars) {
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10'200'000'000LL;   // +2.0% open
        b.close_px_i64 = 11'000'000'000LL;  // +10.0% close
        b.adv_micro = 10'000'000LL * QTY_MICRO_SCALE;
        b.sigma_q32 = Q32_ONE / 50ULL;
        b.sell_tax_ppb = 500'000LL;
        b.commission_ppb = 250'000LL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.new_session_day = 0U;
    }

    bars[0].target_delta_qty_micro = -101LL * QTY_MICRO_SCALE;
    bars[1].target_delta_qty_micro = -110LL * QTY_MICRO_SCALE;

    std::array<V15AssetStateV3, 2> next_assets{};
    V15AccountStateV3 next_acc{};
    std::array<V15TradeOutputV3, 2> trades{};
    const auto st = v15_step_world_v3(&cfg, prev_assets.data(), bars.data(), &prev_acc, nullptr,
                                      next_assets.data(), &next_acc, trades.data());
    require(st == V15_SIM_OK, "CN T+1 step ok");
    require(trades[0].reason == V15_EXEC_CN_T1_LOCKED, "selling 101 > 100 sellable flagged T+1");
    require(trades[0].exec_qty_micro == -100LL * QTY_MICRO_SCALE, "only 100 settled sold");
    require(next_assets[0].qty_micro == 10LL * QTY_MICRO_SCALE, "10 intraday shares remain locked");
    require(trades[1].reason == V15_EXEC_OK, "100+10 odd-lot full liquidation allowed");
    require(trades[1].exec_qty_micro == -110LL * QTY_MICRO_SCALE, "all 110 shares sold");
    require(next_assets[1].qty_micro == 0LL, "Asset 1 fully liquidated");

    bars[0].target_delta_qty_micro = 200LL * QTY_MICRO_SCALE;
    bars[1].open_px_i64 = 11'000'000'000LL;
    bars[1].target_delta_qty_micro = 200LL * QTY_MICRO_SCALE;
    const auto st2 = v15_step_world_v3(&cfg, prev_assets.data(), bars.data(), &prev_acc, nullptr,
                                       next_assets.data(), &next_acc, trades.data());
    require(st2 == V15_SIM_OK, "CN D9 step ok");
    require(trades[0].reason == V15_EXEC_OK && trades[0].exec_qty_micro == 200LL * QTY_MICRO_SCALE,
            "D9 fix: open +2% / close +10% MUST execute open buy!");
    require(trades[1].reason == V15_EXEC_LIMIT_UP && trades[1].exec_qty_micro == 0LL,
            "Open AT +10% locked limit-up MUST block open buy!");

    std::cout << "[PASS] CN T+1 sellable_start (100+10), odd-lot exit, & causal D9 open execution\n";
    ++g_tests_passed;
}

void test_unbounded_10370_and_pre1970_and_rollback() {
    constexpr uint32_t N = 10370U;
    V15StepConfigV3 cfg{};
    cfg.decision_ts_ns = -1'372'896'000'000'000'000LL;  // 1926-07-01T00:00:00Z
    cfg.open_ts_ns = cfg.decision_ts_ns + 34'200'000'000'000LL;
    cfg.close_ts_ns = cfg.open_ts_ns + 23'400'000'000'000LL;
    cfg.world_seed = 2026U;
    cfg.env_id = 1U;
    cfg.step_idx = 0U;
    cfg.n_assets = N;
    cfg.rho_ow_step_q32 = LN2_Q32 / 2ULL;
    cfg.ow_lambda_trans_q32 = Q32_ONE / 4ULL;
    cfg.ow_lambda_perm_q32 = Q32_ONE / 8ULL;

    std::vector<V15AssetStateV3> prev_assets(N);
    std::vector<V15BarInputV3> bars(N);
    for (uint32_t i = 0; i < N; ++i) {
        prev_assets[i].asset_uid = static_cast<int64_t>(0x062692a32fc90000ULL + i);
        prev_assets[i].qty_micro = 0LL;
        prev_assets[i].lot_size_micro = QTY_MICRO_SCALE;
        prev_assets[i].market_id = V15_MARKET_US_EQ;
        bars[i].prev_close_px_i64 = (10LL + static_cast<int64_t>(i % 50U)) * PRICE_TICK_SCALE;
        bars[i].open_px_i64 = bars[i].prev_close_px_i64;
        bars[i].close_px_i64 = bars[i].open_px_i64 + 100'000'000LL;
        bars[i].adv_micro = 1'000'000LL * QTY_MICRO_SCALE;
        bars[i].sigma_q32 = Q32_ONE / 50ULL;
        bars[i].commission_ppb = 100'000LL;
        bars[i].target_delta_qty_micro = ((i % 2U == 0U) ? 10LL : -10LL) * QTY_MICRO_SCALE;
        bars[i].bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        bars[i].uptick_flag = 1U;
        bars[i].new_session_day = 1U;
    }

    V15AccountStateV3 prev_acc{};
    prev_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(50'000'000LL) * FEMTO_SCALE);
    std::vector<V15AssetStateV3> next_assets(N);
    V15AccountStateV3 next_acc{};
    std::vector<V15TradeOutputV3> trades(N);

    const auto t0 = std::chrono::steady_clock::now();
    const auto st = v15_step_world_v3(&cfg, prev_assets.data(), bars.data(), &prev_acc, nullptr,
                                      next_assets.data(), &next_acc, trades.data());
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    require(st == V15_SIM_OK, "N=10,370 pre-1970 step must succeed");
    require(next_assets[0].qty_micro == 10LL * QTY_MICRO_SCALE, "asset 0 bought 10");
    require(next_assets[1].qty_micro == -10LL * QTY_MICRO_SCALE, "asset 1 shorted 10");

    V15AccountStateV3 sentinel_acc{};
    sentinel_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(777LL));
    cfg.step_idx = 0xFFFFFFFFU;
    const auto st_err = v15_step_world_v3(&cfg, prev_assets.data(), bars.data(), &prev_acc, nullptr,
                                          next_assets.data(), &sentinel_acc, trades.data());
    require(st_err == V15_SIM_COUNTER_EXHAUSTED, "exhausted step_idx must fail");
    require(sentinel_acc.cash_femto.to_i128() == 777, "atomic rollback preserves destination on error");

    std::cout << "[PASS] Unbounded N=" << N << " pre-1970 step (" << std::fixed
              << std::setprecision(3) << ms << " ms) + atomic rollback\n";
    ++g_tests_passed;
}

void test_canonical_full_state_sha256_trajectory_digest() {
    // P1-1: Full canonical state SHA-256 including books, receivables, lot rules & committed clock!
    constexpr uint32_t N = 3U;
    std::array<V15AssetStateV3, N> state{};
    std::array<V15FlatBookL2, N> books{};
    for (auto &bk : books) {
        std::memset(&bk, 0, sizeof(bk));
    }

    state[0].asset_uid = 0x062692a32fc91f0eLL;
    state[0].lot_size_micro = QTY_MICRO_SCALE;
    state[0].market_id = V15_MARKET_US_EQ;

    state[1].asset_uid = 0x21038f169b17844fLL;
    state[1].lot_size_micro = 100LL * QTY_MICRO_SCALE;
    state[1].market_id = V15_MARKET_CN_A;
    state[1].board_type = V15_CN_BOARD_MAIN;
    state[1].odd_lot_exit = 1U;

    state[2].asset_uid = 0x3f0e9d856d9bd15cLL;
    state[2].lot_size_micro = 1LL;
    state[2].market_id = V15_MARKET_CRYPTO_24X7;

    V15AccountStateV3 acc{};
    acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);

    Sha256 traj_hash;
    for (uint32_t step = 0; step < 10U; ++step) {
        V15StepConfigV3 cfg{};
        cfg.decision_ts_ns =
            1'700'000'000'000'000'000LL + static_cast<int64_t>(step) * 86'400'000'000'000LL;
        cfg.open_ts_ns = cfg.decision_ts_ns + 1'000'000'000LL;
        cfg.close_ts_ns = cfg.open_ts_ns + 23'400'000'000'000LL;
        cfg.world_seed = 42U;
        cfg.env_id = 3U;
        cfg.step_idx = step;
        cfg.n_assets = N;
        cfg.rho_ow_step_q32 = LN2_Q32;
        cfg.rho_refill_q32 = Q32_ONE / 100ULL;
        cfg.ow_lambda_trans_q32 = Q32_ONE / 2ULL;
        cfg.ow_lambda_perm_q32 = Q32_ONE / 4ULL;

        std::array<V15BarInputV3, N> bars{};
        for (uint32_t i = 0; i < N; ++i) {
            const int64_t prev_px = (50LL + static_cast<int64_t>(i * 20U + step)) * PRICE_TICK_SCALE;
            bars[i].prev_close_px_i64 = prev_px;
            bars[i].open_px_i64 = prev_px + 100'000'000LL;
            bars[i].close_px_i64 =
                bars[i].open_px_i64 + ((step % 2U == 0U) ? 250'000'000LL : -150'000'000LL);
            bars[i].adv_micro = 5'000'000LL * QTY_MICRO_SCALE;
            bars[i].sigma_q32 = Q32_ONE / 40ULL;
            bars[i].commission_ppb = 200'000LL;
            bars[i].sell_tax_ppb = (i == 1U) ? 500'000LL : 0LL;
            bars[i].borrow_rate_ppb = (i == 0U) ? 100'000LL : 0LL;
            bars[i].funding_rate_ppb = (i == 2U) ? 100'000LL : 0LL;
            bars[i].dividend_px_i64 = (i == 0U && step == 2U) ? 500'000'000LL : 0LL;
            bars[i].ex_corp_event_id = (i == 0U && step == 2U) ? 7701ULL : 0ULL;
            bars[i].pay_dividend_px_i64 = (i == 0U && step == 5U) ? 500'000'000LL : 0LL;
            bars[i].pay_corp_event_id = (i == 0U && step == 5U) ? 7701ULL : 0ULL;
            bars[i].target_delta_qty_micro =
                ((step % 2U == 0U) ? 200LL : -100LL) * QTY_MICRO_SCALE;
            bars[i].bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            bars[i].uptick_flag = 1U;
            bars[i].new_session_day = 1U;
            bars[i].has_book_l2 = 1U;
            books[i].bid_px_i64[0] = bars[i].open_px_i64 - 10'000'000LL;
            books[i].bid_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
            books[i].ask_px_i64[0] = bars[i].open_px_i64 + 10'000'000LL;
            books[i].ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
            books[i].last_ts_ns = cfg.open_ts_ns;
        }
        std::array<V15AssetStateV3, N> next_state{};
        V15AccountStateV3 next_acc{};
        std::array<V15TradeOutputV3, N> trades{};
        require(v15_step_world_v3(&cfg, state.data(), bars.data(), &acc, books.data(),
                                  next_state.data(), &next_acc, trades.data()) == V15_SIM_OK,
                "canonical trajectory step ok");
        uint8_t step_digest[32];
        v15_sha256_full_state_digest(N, next_state.data(), &next_acc, trades.data(), books.data(),
                                     step_digest);
        traj_hash.update(step_digest, 32U);
        state = next_state;
        acc = next_acc;
    }
    const auto final_digest = traj_hash.finalize();
    const std::string got_hex = hex32(final_digest.data());
    constexpr const char *EXPECTED_GOLDEN_HEX =
        "08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77";
    require(got_hex == EXPECTED_GOLDEN_HEX,
            "P1-1: Canonical 3-market 10-step full-state SHA-256 must match sealed golden digest");

    // Verify full-state digest sensitivity to book, lot, div/history, settled_range, delist, config & next_step_idx
    {
        uint8_t d0[32], d1[32], d2[32], d3[32], d4[32], d5[32], d6[32], d7[32], d8[32], d9[32],
            d10[32];
        std::array<V15TradeOutputV3, N> empty_tr{};
        v15_sha256_full_state_digest(N, state.data(), &acc, empty_tr.data(), books.data(), d0);
        auto books_mut = books;
        books_mut[0].overflow_shadow_depl_i64[1] += 1LL;
        v15_sha256_full_state_digest(N, state.data(), &acc, empty_tr.data(), books_mut.data(), d1);
        require(std::memcmp(d0, d1, 32U) != 0, "P1-1: digest must detect book overflow mutation");
        auto state_mut = state;
        state_mut[1].lot_size_micro += 1LL;
        v15_sha256_full_state_digest(N, state_mut.data(), &acc, empty_tr.data(), books.data(), d2);
        require(std::memcmp(d0, d2, 32U) != 0, "P1-1: digest must detect lot_size mutation");
        auto state_mut_div = state;
        state_mut_div[0].corp_event_history[0].kind_flags ^= CORP_EV_FLAG_PAY_SETTLED;
        v15_sha256_full_state_digest(N, state_mut_div.data(), &acc, empty_tr.data(), books.data(),
                                     d3);
        require(std::memcmp(d0, d3, 32U) != 0,
                "P1-1: digest must detect corp_event_history mutation");
        auto state_mut_del = state;
        state_mut_del[2].delisted_permanently = 1U;
        v15_sha256_full_state_digest(N, state_mut_del.data(), &acc, empty_tr.data(), books.data(),
                                     d4);
        require(std::memcmp(d0, d4, 32U) != 0, "P1-1: digest must detect delisted state mutation");
        auto acc_mut_seed = acc;
        acc_mut_seed.cfg_world_seed += 1U;
        v15_sha256_full_state_digest(N, state.data(), &acc_mut_seed, empty_tr.data(), books.data(),
                                     d5);
        require(std::memcmp(d0, d5, 32U) != 0, "P1-1: digest must detect world_config seed mutation");
        auto acc_mut_step = acc;
        acc_mut_step.next_philox_step_idx += 1ULL;
        v15_sha256_full_state_digest(N, state.data(), &acc_mut_step, empty_tr.data(), books.data(),
                                     d6);
        require(std::memcmp(d0, d6, 32U) != 0,
                "P1-1: digest must detect next_philox_step_idx mutation");
        auto state_mut_mark = state;
        state_mut_mark[0].last_valid_mark_px_i64 += 1LL;
        v15_sha256_full_state_digest(N, state_mut_mark.data(), &acc, empty_tr.data(), books.data(),
                                     d7);
        require(std::memcmp(d0, d7, 32U) != 0,
                "P1-1: digest must detect last_valid_mark_px_i64 mutation");
        auto state_mut_rlo = state;
        state_mut_rlo[0].settled_range_lo = 1ULL;
        v15_sha256_full_state_digest(N, state_mut_rlo.data(), &acc, empty_tr.data(), books.data(),
                                     d8);
        require(std::memcmp(d0, d8, 32U) != 0, "P1-1: digest must detect settled_range_lo mutation");
        auto state_mut_rhi = state;
        state_mut_rhi[0].settled_range_hi = 1ULL;
        v15_sha256_full_state_digest(N, state_mut_rhi.data(), &acc, empty_tr.data(), books.data(),
                                     d9);
        require(std::memcmp(d0, d9, 32U) != 0, "P1-1: digest must detect settled_range_hi mutation");
        auto state_mut_rccy = state;
        state_mut_rccy[0].settled_range_ccy = 1U;
        v15_sha256_full_state_digest(N, state_mut_rccy.data(), &acc, empty_tr.data(), books.data(),
                                     d10);
        require(std::memcmp(d0, d10, 32U) != 0,
                "P1-1: digest must detect settled_range_ccy mutation");
    }

    std::cout << "[PASS] Canonical 3-market 10-step FULL-STATE SHA-256=" << got_hex
              << " (golden asserted)\n";
    ++g_tests_passed;
}

void test_pass3b_counterexamples() {
    // 1) P0-4(a): Flat ex-date (qty==0) records event_id -> later buy + replay creates ZERO dividend!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3B01LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;

        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.world_seed = 31U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 110LL;
        cfg.close_ts_ns = 120LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 51ULL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.new_session_day = 1U;
        V15AssetStateV3 a1{};
        V15AccountStateV3 acc1{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &a1, &acc1, &tr) == V15_SIM_OK,
                "P0-4(a) flat ex-date step ok");
        require(acc1.receivable_femto.to_i128() == 0 && a1.corp_event_history_count == 1U,
                "P0-4(a) flat ex-date recorded in history");

        // Buy 1 share
        cfg.step_idx = 1U;
        cfg.decision_ts_ns = 200LL;
        cfg.open_ts_ns = 210LL;
        cfg.close_ts_ns = 220LL;
        b.dividend_px_i64 = 0LL;
        b.ex_corp_event_id = 0ULL;
        b.target_delta_qty_micro = 1LL * QTY_MICRO_SCALE;
        V15AssetStateV3 a2{};
        V15AccountStateV3 acc2{};
        require(v15_step_world_v3(&cfg, &a1, &b, &acc1, nullptr, &a2, &acc2, &tr) == V15_SIM_OK,
                "P0-4(a) buy ok");

        // Replay event_id=51 while holding 1 share -> MUST be exact idempotent no-op!
        cfg.step_idx = 2U;
        cfg.decision_ts_ns = 300LL;
        cfg.open_ts_ns = 310LL;
        cfg.close_ts_ns = 320LL;
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 51ULL;
        b.target_delta_qty_micro = 0LL;
        V15AssetStateV3 a3{};
        V15AccountStateV3 acc3{};
        require(v15_step_world_v3(&cfg, &a2, &b, &acc2, nullptr, &a3, &acc3, &tr) == V15_SIM_OK,
                "P0-4(a) replay step ok");
        require(acc3.receivable_femto.to_i128() == 0 && acc3.cash_femto.to_i128() == acc2.cash_femto.to_i128(),
                "P0-4(a) replay of flat ex-date MUST NOT create bogus entitlement");
    }

    // 2) P0-4(b) + 2B-P1-3: Relist preserves unpaid receivable (910 stays 910!) AND wipes stale L2 quotes!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3B02LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = 1LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(900LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        V15FlatBookL2 bk{};
        bk.ask_px_i64[0] = 50LL * PRICE_TICK_SCALE;  // Old listing stale quote!
        bk.ask_qty_i64[0] = 1000LL * QTY_MICRO_SCALE;
        bk.last_ts_ns = 110LL;

        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.world_seed = 32U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 110LL;
        cfg.close_ts_ns = 120LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 77ULL;
        b.delist_recovery_px_i64 = 0LL;
        b.bar_tradability_bits =
            static_cast<uint16_t>(TRAD_BITS_DEFAULT_OPEN | TRAD_BIT_DELIST_TERMINAL);
        V15AssetStateV3 a1{};
        V15AccountStateV3 acc1{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &a1, &acc1, &tr) == V15_SIM_OK,
                "P0-4(b) ex+delist ok");
        require(acc1.receivable_femto.to_i128() == static_cast<i128>(10LL) * FEMTO_SCALE &&
                    acc1.nav_femto.to_i128() == static_cast<i128>(910LL) * FEMTO_SCALE,
                "P0-4(b) pre-relist NAV=910 (900 cash + 10 recv)");

        // Relist with old stale L2 book (ask=50) while new listing open=100
        cfg.step_idx = 1U;
        cfg.decision_ts_ns = 200LL;
        cfg.open_ts_ns = 210LL;
        cfg.close_ts_ns = 220LL;
        V15BarInputV3 br{};
        br.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        br.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        br.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        br.target_delta_qty_micro = 1LL * QTY_MICRO_SCALE;
        br.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        br.allow_relist = 1U;
        br.has_book_l2 = 1U;  // Caller forgot to clear flag — relist MUST wipe & ignore stale L2!
        V15AssetStateV3 a2{};
        V15AccountStateV3 acc2{};
        require(v15_step_world_v3(&cfg, &a1, &br, &acc1, &bk, &a2, &acc2, &tr) == V15_SIM_OK,
                "P0-4(b)+2B-P1-3 relist ok");
        require(acc2.receivable_femto.to_i128() == static_cast<i128>(10LL) * FEMTO_SCALE &&
                    acc2.nav_femto.to_i128() == static_cast<i128>(910LL) * FEMTO_SCALE,
                "P0-4(b) relist preserves unpaid receivable & NAV=910");
        require(tr.exec_px_i64 == 100LL * PRICE_TICK_SCALE && bk.ask_px_i64[0] == 0LL &&
                    bk.ask_qty_i64[0] == 0LL &&
                    bk.last_ts_ns == std::numeric_limits<int64_t>::min(),
                "2B-P1-3 relist wipes stale L2 quotes and prices at new open=100 (NOT stale 50!)");

        // Pay-date after relist settles preserved receivable -> cash=810, recv=0, NAV=910!
        cfg.step_idx = 2U;
        cfg.decision_ts_ns = 300LL;
        cfg.open_ts_ns = 310LL;
        cfg.close_ts_ns = 320LL;
        V15BarInputV3 bp{};
        bp.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        bp.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        bp.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        bp.pay_dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        bp.pay_corp_event_id = 77ULL;
        bp.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 a3{};
        V15AccountStateV3 acc3{};
        require(v15_step_world_v3(&cfg, &a2, &bp, &acc2, nullptr, &a3, &acc3, &tr) == V15_SIM_OK,
                "P0-4(b) post-relist pay ok");
        require(acc3.receivable_femto.to_i128() == 0 &&
                    acc3.cash_femto.to_i128() == static_cast<i128>(810LL) * FEMTO_SCALE &&
                    acc3.nav_femto.to_i128() == static_cast<i128>(910LL) * FEMTO_SCALE,
                "P0-4(b) post-relist pay settles receivable cleanly");
    }

    // 3) 3B-P1-2: 105 chronological dividends succeed (>64 cap!) and ALL replays are deduplicated!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3B03LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = 1LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1100LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.world_seed = 33U;
        for (uint32_t d = 1U; d <= 105U; ++d) {
            cfg.step_idx = d - 1U;
            cfg.decision_ts_ns = static_cast<int64_t>(d) * 1000LL;
            cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
            cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
            V15BarInputV3 b{};
            b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.ex_corp_event_id = static_cast<uint64_t>(d);
            b.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.pay_corp_event_id = static_cast<uint64_t>(d);
            b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            V15AssetStateV3 na{};
            V15AccountStateV3 nacc{};
            V15TradeOutputV3 tr{};
            require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                    "3B-P1-2 105-dividend step ok");
            a = na;
            acc = nacc;
        }
        require(acc.cash_femto.to_i128() == static_cast<i128>(1105LL) * FEMTO_SCALE &&
                    a.settled_range_lo == 1ULL && a.settled_range_hi == 105ULL &&
                    a.settled_range_ccy == 0U && a.corp_event_history_count == 0U,
                "3B-P1-2 105 dividends settled and cascade-compacted to [1, 105]");
        const std::array<uint64_t, 4> replays = {1ULL, 41ULL, 42ULL, 105ULL};
        uint32_t step = 105U;
        for (const uint64_t rid : replays) {
            cfg.step_idx = step++;
            cfg.decision_ts_ns = static_cast<int64_t>(step) * 1000LL;
            cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
            cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
            V15BarInputV3 b{};
            b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.ex_corp_event_id = rid;
            b.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.pay_corp_event_id = rid;
            b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            V15AssetStateV3 na{};
            V15AccountStateV3 nacc{};
            V15TradeOutputV3 tr{};
            require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                    "3B-P1-2 replay ok");
            require(nacc.cash_femto.to_i128() == static_cast<i128>(1105LL) * FEMTO_SCALE &&
                        nacc.receivable_femto.to_i128() == 0,
                    "3B-P1-2 replay must be idempotent no-op");
            a = na;
            acc = nacc;
        }
    }

    // 4) 2B-P0-4: Future depletion slot timestamp rejected (both auto-advanced last_ts_ns & forged slot)
    {
        V15FlatBookL2 bk{};
        bk.ask_px_i64[0] = 100LL * PRICE_TICK_SCALE;
        bk.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk.last_ts_ns = 10LL;
        int64_t ve = 0, ded = 0;
        require(book_query_and_deplete_level(bk, 1U, 100LL * PRICE_TICK_SCALE, 500LL * QTY_MICRO_SCALE,
                                             20LL, Q32_ONE, 100LL * QTY_MICRO_SCALE, false, ve,
                                             ded) == V15_SIM_OK,
                "2B-P0-4 deplete at t=20 ok");
        require(bk.last_ts_ns == 20LL, "2B-P0-4 depletion MUST advance book.last_ts_ns to 20");
        // Even if caller manually resets last_ts_ns=10 while depl_ts_ns[0]=20, step at t=10 fails!
        bk.last_ts_ns = 10LL;
        V15AssetStateV3 a{};
        a.asset_uid = 0x3B04LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(10000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 5LL;
        cfg.open_ts_ns = 10LL;
        cfg.close_ts_ns = 15LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "2B-P0-4 future depletion slot ts=20 MUST fail closed at open_ts=10");
    }

    // 5) 2B-P0-5: Ex-date missing close NEVER double-counts dividend (NAV stays exact 1000!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x3B05LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = 1LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(900LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 110LL;
        cfg.close_ts_ns = 120LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 0LL;  // Missing close!
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 88ULL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "2B-P0-5 ex-date missing close with open=90 ok");
        require(nacc.nav_femto.to_i128() == static_cast<i128>(1000LL) * FEMTO_SCALE &&
                    na.last_valid_mark_px_i64 == 90LL * PRICE_TICK_SCALE && na.mark_is_stale == 1U,
                "2B-P0-5 NAV MUST stay exact 1000 (not 1010!)");

        // Halted ex-date (open=0, close=0) adjusts cum-div mark 100 - 10 = 90 -> NAV=1000!
        b.open_px_i64 = 0LL;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "2B-P0-5 halted ex-date missing open+close ok");
        require(nacc.nav_femto.to_i128() == static_cast<i128>(1000LL) * FEMTO_SCALE &&
                    na.last_valid_mark_px_i64 == 90LL * PRICE_TICK_SCALE,
                "2B-P0-5 halted ex-date adjusts cum-div mark to 90 -> NAV=1000");

        // Special dividend >= cum-div mark with open=0, close=0 -> fails closed UNVALUED_HOLDING!
        b.dividend_px_i64 = 100LL * PRICE_TICK_SCALE;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_UNVALUED_HOLDING,
                "2B-P0-5 non-positive adjusted mark fails closed");
    }

    std::cout << "[PASS] Pass 3B P0-4/3B-P1-2/2B-P0-4/2B-P0-5/2B-P1-3 counterexamples\n";
    ++g_tests_passed;
}

void test_pass4b_counterexamples() {
    // 1) P0-4: Unkeyed flat ex-date (ex_corp_event_id==0, qty==0) -> buy 1 -> replay MUST NOT credit!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x4B01LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.world_seed = 41U;
        // All 3 bars on same UTC day (1970-01-01)
        cfg.decision_ts_ns = 1000LL;
        cfg.open_ts_ns = 1100LL;
        cfg.close_ts_ns = 1200LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 90LL * PRICE_TICK_SCALE;
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 0ULL;  // Unkeyed auto-ID!
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 a1{};
        V15AccountStateV3 acc1{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &a1, &acc1, &tr) == V15_SIM_OK,
                "4B P0-4 flat unkeyed ex-date ok");
        require(a1.corp_event_history_count == 1U && acc1.receivable_femto.to_i128() == 0,
                "4B P0-4 flat unkeyed ex-date MUST record deterministic auto-ID");

        // Buy 1 share on same UTC day
        cfg.step_idx = 1U;
        cfg.decision_ts_ns = 2000LL;
        cfg.open_ts_ns = 2100LL;
        cfg.close_ts_ns = 2200LL;
        b.dividend_px_i64 = 0LL;
        b.target_delta_qty_micro = 1LL * QTY_MICRO_SCALE;
        V15AssetStateV3 a2{};
        V15AccountStateV3 acc2{};
        require(v15_step_world_v3(&cfg, &a1, &b, &acc1, nullptr, &a2, &acc2, &tr) == V15_SIM_OK,
                "4B P0-4 buy ok");

        // Same-day unkeyed replay -> exact idempotent no-op (0 credit!)
        cfg.step_idx = 2U;
        cfg.decision_ts_ns = 3000LL;
        cfg.open_ts_ns = 3100LL;
        cfg.close_ts_ns = 3200LL;
        b.dividend_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.ex_corp_event_id = 0ULL;
        b.target_delta_qty_micro = 0LL;
        V15AssetStateV3 a3{};
        V15AccountStateV3 acc3{};
        require(v15_step_world_v3(&cfg, &a2, &b, &acc2, nullptr, &a3, &acc3, &tr) == V15_SIM_OK,
                "4B P0-4 same-day unkeyed replay ok");
        require(acc3.receivable_femto.to_i128() == 0 &&
                    acc3.cash_femto.to_i128() == acc2.cash_femto.to_i128(),
                "4B P0-4 same-day unkeyed replay MUST NOT credit receivable");

        // Next-day unkeyed dividend on non-empty ledger -> fails closed INVALID_ARGUMENT!
        cfg.step_idx = 3U;
        cfg.decision_ts_ns = 86'400'000'000'000LL + 1000LL;
        cfg.open_ts_ns = cfg.decision_ts_ns + 100LL;
        cfg.close_ts_ns = cfg.decision_ts_ns + 200LL;
        require(v15_step_world_v3(&cfg, &a3, &b, &acc3, nullptr, &a2, &acc2, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "4B P0-4 later-day unkeyed ex-date on non-empty ledger fails closed");
    }

    // 2) 3B-P1-2: Settling 1001..1065 MUST NOT suppress unseen ID=1 or other currency!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x4B02LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = 1LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1100LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        uint32_t step = 0U;
        for (uint64_t ev = 1001ULL; ev <= 1065ULL; ++ev) {
            cfg.step_idx = step++;
            cfg.decision_ts_ns = static_cast<int64_t>(step) * 1000LL;
            cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
            cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
            V15BarInputV3 b{};
            b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
            b.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.ex_corp_event_id = ev;
            b.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b.pay_corp_event_id = ev;
            b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            V15AssetStateV3 na{};
            V15AccountStateV3 nacc{};
            V15TradeOutputV3 tr{};
            require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                    "4B 3B-P1-2 1001..1065 step ok");
            a = na;
            acc = nacc;
        }
        require(acc.cash_femto.to_i128() == static_cast<i128>(1065LL) * FEMTO_SCALE &&
                    a.settled_range_lo == 1001ULL && a.settled_range_hi == 1065ULL &&
                    a.corp_event_history_count == 0U,
                "4B 3B-P1-2 settled range cascade-compacted to [1001, 1065]");

        // Unseen event_id = 1 (< 1001!) MUST credit properly!
        cfg.step_idx = step++;
        cfg.decision_ts_ns = static_cast<int64_t>(step) * 1000LL;
        cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
        cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
        V15BarInputV3 b1{};
        b1.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b1.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b1.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b1.dividend_px_i64 = 5LL * PRICE_TICK_SCALE;
        b1.ex_corp_event_id = 1ULL;
        b1.pay_dividend_px_i64 = 5LL * PRICE_TICK_SCALE;
        b1.pay_corp_event_id = 1ULL;
        b1.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b1, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "4B 3B-P1-2 unseen ID=1 ok");
        require(nacc.cash_femto.to_i128() == static_cast<i128>(1070LL) * FEMTO_SCALE &&
                    na.settled_range_lo == 1001ULL && na.settled_range_hi == 1065ULL &&
                    na.corp_event_history_count == 1U,
                "4B 3B-P1-2 unseen ID=1 MUST credit +5 (not silently dropped!)");

        // Non-contiguous IDs {10, 20, ..., 660} fail closed on gap overflow (NEVER silently drop!)
        V15AssetStateV3 ag{};
        ag.asset_uid = 0x4B03LL;
        ag.market_id = V15_MARKET_US_EQ;
        ag.qty_micro = 1LL * QTY_MICRO_SCALE;
        ag.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        V15AccountStateV3 accg{};
        accg.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        accg.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1100LL) * FEMTO_SCALE);
        uint32_t gstep = 0U;
        for (uint64_t k = 1ULL; k <= 65ULL; ++k) {
            cfg.step_idx = gstep++;
            cfg.decision_ts_ns = static_cast<int64_t>(gstep) * 1000LL;
            cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
            cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
            b1.dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b1.pay_dividend_px_i64 = 1LL * PRICE_TICK_SCALE;
            b1.ex_corp_event_id = k * 10ULL;
            b1.pay_corp_event_id = k * 10ULL;
            require(v15_step_world_v3(&cfg, &ag, &b1, &accg, nullptr, &na, &nacc, &tr) ==
                        V15_SIM_OK,
                    "4B 3B-P1-2 first 65 non-contiguous ok (65th initializes [10,10])");
            ag = na;
            accg = nacc;
        }
        cfg.step_idx = gstep++;
        cfg.decision_ts_ns = static_cast<int64_t>(gstep) * 1000LL;
        cfg.open_ts_ns = cfg.decision_ts_ns + 10LL;
        cfg.close_ts_ns = cfg.decision_ts_ns + 20LL;
        b1.ex_corp_event_id = 660ULL;
        b1.pay_corp_event_id = 660ULL;
        require(v15_step_world_v3(&cfg, &ag, &b1, &accg, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_DEPL_TABLE_OVERFLOW,
                "4B 3B-P1-2 66th non-contiguous event fails closed instead of forging gap!");
    }

    // 3) 4B-P1-1: Fresh empty L2 book accepts pre-1970 (1960-01-01) depletion & step!
    {
        constexpr int64_t TS_1960 = -315'619'200'000'000'000LL;
        V15FlatBookL2 bk{};  // Zero-initialized (last_ts_ns == 0)
        int64_t ve = 0, ded = 0;
        require(book_query_and_deplete_level(bk, 1U, 100LL * PRICE_TICK_SCALE,
                                             500LL * QTY_MICRO_SCALE, TS_1960, Q32_ONE,
                                             100LL * QTY_MICRO_SCALE, false, ve, ded) == V15_SIM_OK,
                "4B-P1-1 fresh empty book MUST accept 1960-01-01 depletion");
        require(bk.last_ts_ns == TS_1960, "4B-P1-1 fresh book stamps last_ts_ns == 1960-01-01");
        require(book_query_and_deplete_level(bk, 1U, 100LL * PRICE_TICK_SCALE,
                                             500LL * QTY_MICRO_SCALE, TS_1960 - 1LL, Q32_ONE, 0LL,
                                             false, ve, ded) == V15_SIM_INVALID_ARGUMENT,
                "4B-P1-1 backwards pre-1970 timestamp rejected after stamp");

        // Fresh book with quotes & INT64_MIN sentinel executes cleanly at 1960-01-01!
        V15FlatBookL2 bk2{};
        bk2.last_ts_ns = std::numeric_limits<int64_t>::min();
        bk2.ask_px_i64[0] = 50LL * PRICE_TICK_SCALE;
        bk2.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        V15AssetStateV3 a{};
        a.asset_uid = 0x4B04LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(100'000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = TS_1960;
        cfg.open_ts_ns = TS_1960 + 1000LL;
        cfg.close_ts_ns = TS_1960 + 2000LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk2, &na, &nacc, &tr) == V15_SIM_OK,
                "4B-P1-1 pre-1970 L2 step ok");
        require(tr.exec_qty_micro == 10LL * QTY_MICRO_SCALE && bk2.last_ts_ns == TS_1960 + 1000LL,
                "4B-P1-1 pre-1970 L2 fill executes and stamps 1960 open_ts_ns");
    }

    std::cout << "[PASS] Pass 4B P0-4/3B-P1-2/4B-P1-1 counterexamples\n";
    ++g_tests_passed;
}

void test_pass5b2_counterexamples() {
    // 1) 5B-P0-1: Same-bar ex_corp_event_id=0 + pay_corp_event_id=auto_id creates & settles
    // on the FIRST bar (cash=101, recv=0) and exact replay changes ZERO state!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x5B01LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 50LL * PRICE_TICK_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(100LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(150LL) * FEMTO_SCALE);

        const int64_t t_open = 1'700'000'000'000'000'000LL;
        const int64_t div_px = 1LL * PRICE_TICK_SCALE;
        const uint64_t auto_id = make_auto_corp_event_id(t_open, div_px, 0U);

        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = t_open - 1000LL;
        cfg.open_ts_ns = t_open;
        cfg.close_ts_ns = t_open + 1000LL;

        V15BarInputV3 bar{};
        bar.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        bar.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        bar.dividend_px_i64 = div_px;
        bar.ex_corp_event_id = 0ULL;
        bar.pay_dividend_px_i64 = div_px;
        bar.pay_corp_event_id = auto_id;
        bar.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;

        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &bar, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "5B-P0-1 same-bar ex=0 + pay=auto_id ok");
        require(nacc.cash_femto.to_i128() == static_cast<i128>(101LL) * FEMTO_SCALE,
                "5B-P0-1 cash settled to 101 on FIRST bar");
        require(nacc.receivable_femto.to_i128() == 0, "5B-P0-1 receivable cleared to 0");

        // Exact replay on next bar -> zero change!
        cfg.step_idx = 1U;
        cfg.decision_ts_ns = t_open + 2000LL;
        cfg.open_ts_ns = t_open + 3000LL;
        cfg.close_ts_ns = t_open + 4000LL;
        V15AssetStateV3 na2{};
        V15AccountStateV3 nacc2{};
        require(v15_step_world_v3(&cfg, &na, &bar, &nacc, nullptr, &na2, &nacc2, &tr) == V15_SIM_OK,
                "5B-P0-1 replay ok");
        require(nacc2.cash_femto.to_i128() == nacc.cash_femto.to_i128() &&
                    nacc2.receivable_femto.to_i128() == 0,
                "5B-P0-1 replay exact zero change");
    }

    // 2) 3B-P1-2: [1,1] + resident 3..66 (64 full slots) + incoming settled 2 -> cascades to [1,66]!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x5B02LL;
        a.market_id = V15_MARKET_US_EQ;
        a.settled_range_lo = 1ULL;
        a.settled_range_hi = 1ULL;
        a.settled_range_ccy = 0U;
        a.corp_event_history_count = CORP_EVENT_HISTORY_SLOTS;
        for (uint32_t j = 0U; j < CORP_EVENT_HISTORY_SLOTS; ++j) {
            a.corp_event_history[j].corp_event_id = 3ULL + j;
            a.corp_event_history[j].currency_id = 0U;
            a.corp_event_history[j].kind_flags = CORP_EV_FLAG_EX_FLAT | CORP_EV_FLAG_PAY_SETTLED;
        }
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;

        // Non-adjacent incoming 100 MUST fail closed DEPL_TABLE_OVERFLOW
        V15BarInputV3 b_nonadj{};
        b_nonadj.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b_nonadj.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b_nonadj.dividend_px_i64 = PRICE_TICK_SCALE;
        b_nonadj.ex_corp_event_id = 100ULL;
        b_nonadj.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b_nonadj, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_DEPL_TABLE_OVERFLOW,
                "3B-P1-2 non-adjacent 100 fails closed");

        // Adjacent incoming 2 merges into [1,1] and cascade-absorbs 3..66 -> [1,66], count==0!
        V15BarInputV3 b_bridge = b_nonadj;
        b_bridge.ex_corp_event_id = 2ULL;
        require(v15_step_world_v3(&cfg, &a, &b_bridge, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_OK,
                "3B-P1-2 bridging event 2 cascades cleanly");
        require(na.settled_range_lo == 1ULL && na.settled_range_hi == 66ULL &&
                    na.corp_event_history_count == 0U,
                "3B-P1-2 compacted to [1,66] with 0 resident slots");
    }

    // 3) 4B-P1-2: Strict {0,1} boolean wire flags rejected fail-closed!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x5B03LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        cfg.strict_depl_overflow = 2U;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "4B-P1-2 strict_depl_overflow=2 rejected");
        cfg.strict_depl_overflow = 0U;
        b.has_book_l2 = 2U;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "4B-P1-2 has_book_l2=2 rejected");
        V15FlatBookL2 bk{};
        int64_t ve = 0, ded = 0;
        require(v15_book_query_and_deplete(&bk, 1U, 50LL * PRICE_TICK_SCALE, 100LL, 0LL, Q32_ONE,
                                           0LL, 2U, &ve, &ded) == V15_SIM_INVALID_ARGUMENT,
                "4B-P1-2 query strict_overflow=2 rejected");
    }

    // 4) 5B-P1-1 + 5B-P1-2: Zero-fill at Unix epoch t=0 commits has_committed_ts=1 -> rejects t=-1;
    // book_purge_crossed_overflow rejects backdated timestamps fail-closed with zero mutation!
    {
        V15FlatBookL2 bk{};
        int64_t ve = 0, ded = 0;
        require(v15_book_query_and_deplete(&bk, 1U, 100LL * PRICE_TICK_SCALE, 500LL, 0LL, Q32_ONE,
                                           0LL, 0U, &ve, &ded) == V15_SIM_OK,
                "5B-P1-1 zero-fill at t=0 ok");
        require(bk.has_committed_ts == 1U && bk.last_ts_ns == 0LL,
                "5B-P1-1 has_committed_ts=1 at t=0");
        require(v15_book_query_and_deplete(&bk, 1U, 100LL * PRICE_TICK_SCALE, 500LL, -1LL, Q32_ONE,
                                           10LL, 0U, &ve, &ded) == V15_SIM_INVALID_ARGUMENT,
                "5B-P1-1 backdated t=-1 ns after epoch-0 zero-fill rejected");

        // Seed overflow at t=100, then backdated purge at t=50 MUST fail closed with zero mutation!
        bk.overflow_shadow_depl_i64[1] = 250LL;
        bk.overflow_ts_ns[1] = 100LL;
        bk.extreme_px_i64[1] = 100LL * PRICE_TICK_SCALE;
        bk.last_ts_ns = 100LL;
        require(v15_book_purge_crossed_overflow(&bk, 200LL * PRICE_TICK_SCALE, 50LL) ==
                    V15_SIM_INVALID_ARGUMENT,
                "5B-P1-2 backdated purge rejected");
        require(bk.overflow_shadow_depl_i64[1] == 250LL && bk.last_ts_ns == 100LL,
                "5B-P1-2 backdated purge zero mutation");
        require(v15_book_purge_crossed_overflow(&bk, 200LL * PRICE_TICK_SCALE, 150LL) == V15_SIM_OK,
                "5B-P1-2 forward purge ok");
        require(bk.overflow_shadow_depl_i64[1] == 0LL && bk.last_ts_ns == 150LL &&
                    bk.has_committed_ts == 1U,
                "5B-P1-2 forward purge clears overflow & advances last_ts_ns");
    }

    std::cout << "[PASS] Pass 5B-2 5B-P0-1/3B-P1-2/4B-P1-2/5B-P1-1/5B-P1-2 counterexamples\n";
    ++g_tests_passed;
}

void test_pass6b2_counterexamples() {
    // 1) 3B-P1-2: [1,1] + resident 3..66 (64 full slots) + 1 share + same-bar ex=pay=2 -> [1,66]!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x6B01LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 50LL * PRICE_TICK_SCALE;
        a.settled_range_lo = 1ULL;
        a.settled_range_hi = 1ULL;
        a.settled_range_ccy = 0U;
        a.corp_event_history_count = CORP_EVENT_HISTORY_SLOTS;
        for (uint32_t j = 0U; j < CORP_EVENT_HISTORY_SLOTS; ++j) {
            a.corp_event_history[j].corp_event_id = 3ULL + j;
            a.corp_event_history[j].currency_id = 0U;
            a.corp_event_history[j].kind_flags = CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_PAY_SETTLED;
        }
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1050LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.dividend_px_i64 = PRICE_TICK_SCALE;
        b.ex_corp_event_id = 2ULL;
        b.pay_dividend_px_i64 = PRICE_TICK_SCALE;
        b.pay_corp_event_id = 2ULL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "6B 3B-P1-2 long same-bar ex=pay=2 cascades cleanly");
        require(na.settled_range_lo == 1ULL && na.settled_range_hi == 66ULL &&
                    na.corp_event_history_count == 0U &&
                    nacc.cash_femto.to_i128() == static_cast<i128>(1001LL) * FEMTO_SCALE &&
                    nacc.receivable_femto.to_i128() == 0,
                "6B 3B-P1-2 settled to [1,66] with 0 slots and cash=1001");
        // Replay exact same bar -> zero change!
        cfg.step_idx = 1U;
        cfg.decision_ts_ns = 400LL;
        cfg.open_ts_ns = 500LL;
        cfg.close_ts_ns = 600LL;
        V15AssetStateV3 na2{};
        V15AccountStateV3 nacc2{};
        require(v15_step_world_v3(&cfg, &na, &b, &nacc, nullptr, &na2, &nacc2, &tr) == V15_SIM_OK,
                "6B 3B-P1-2 replay ok");
        require(nacc2.cash_femto.to_i128() == nacc.cash_femto.to_i128(),
                "6B 3B-P1-2 replay zero change");
    }

    // 2) 6B-P1-1: Negative depleted_qty / overflow_shadow_depl rejected fail-closed!
    {
        V15FlatBookL2 bk{};
        bk.depl_key[0] = make_depl_key(1U, 100LL * PRICE_TICK_SCALE);
        bk.depl_qty_i64[0] = -1LL;
        bk.depl_ts_ns[0] = 0LL;
        int64_t ve = 0, ded = 0;
        require(v15_book_query_and_deplete(&bk, 1U, 100LL * PRICE_TICK_SCALE,
                                           std::numeric_limits<int64_t>::max(), 0LL, Q32_ONE, 0LL,
                                           0U, &ve, &ded) == V15_SIM_INVALID_ARGUMENT,
                "6B-P1-1 negative slot depletion rejected in query");
        require(v15_book_purge_crossed_overflow(&bk, 100LL * PRICE_TICK_SCALE, 0LL) ==
                    V15_SIM_INVALID_ARGUMENT,
                "6B-P1-1 negative slot depletion rejected in purge");
        V15FlatBookL2 bk_ov{};
        bk_ov.overflow_shadow_depl_i64[0] = -5LL;
        require(v15_book_query_and_deplete(&bk_ov, 0U, 100LL * PRICE_TICK_SCALE, 100LL, 0LL,
                                           Q32_ONE, 0LL, 0U, &ve, &ded) == V15_SIM_INVALID_ARGUMENT,
                "6B-P1-1 negative overflow depletion rejected");

        V15AssetStateV3 a{};
        a.asset_uid = 0x6B02LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "6B-P1-1 negative depletion rejected in step_world_v3");
    }

    // 3) 6B-P2-1: Non-zero book.reserved zeroed unconditionally even when has_book_l2 == 0!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x6B03LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 0U;
        V15FlatBookL2 bk{};
        std::memset(bk.reserved, 0xAB, sizeof(bk.reserved));
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) == V15_SIM_OK,
                "6B-P2-1 step with has_book_l2=0 ok");
        for (uint8_t rb : bk.reserved) {
            require(rb == 0U, "6B-P2-1 book.reserved zeroed unconditionally");
        }
    }

    // 4) 6B-P2-2: Relist when listing_epoch_id == UINT64_MAX fails closed V15_SIM_ARITH_OVERFLOW!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x6B04LL;
        a.market_id = V15_MARKET_US_EQ;
        a.delisted_permanently = 1U;
        a.listing_epoch_id = std::numeric_limits<uint64_t>::max();
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.allow_relist = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_ARITH_OVERFLOW,
                "6B-P2-2 relist at UINT64_MAX returns V15_SIM_ARITH_OVERFLOW");
    }

    std::cout << "[PASS] Pass 6B-2 3B-P1-2/6B-P1-1/6B-P2-1/6B-P2-2 counterexamples\n";
    ++g_tests_passed;
}

void test_pass7b_rl_counterexamples() {
    // 1) 7B-P2-3: round_ties_even_shr_i128(I128_MIN, 0U) returns I128_MIN with zero UB!
    require(round_ties_even_shr_i128(I128_MIN, 0U) == I128_MIN,
            "7B-P2-3 shift==0 preserves I128_MIN without unary-minus UB");

    // 2) 3B-P1-2: Same-bar immediate ex+pay credits cash directly without transient receivable add!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x7B01LL;
        a.market_id = V15_MARKET_US_EQ;
        a.qty_micro = QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 50LL * PRICE_TICK_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(0);
        acc.receivable_femto = V15I128Wire::from_i128(I128_MAX - static_cast<i128>(100LL) * FEMTO_SCALE);
        // Push receivable_femto right to I128_MAX - 1 while div = 1 * FEMTO_SCALE > 1!
        acc.cash_femto = V15I128Wire::from_i128(-static_cast<i128>(100LL) * FEMTO_SCALE);
        acc.receivable_femto = V15I128Wire::from_i128(I128_MAX - static_cast<i128>(1));
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.dividend_px_i64 = PRICE_TICK_SCALE;
        b.ex_corp_event_id = 77ULL;
        b.pay_dividend_px_i64 = PRICE_TICK_SCALE;
        b.pay_corp_event_id = 77ULL;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "7B 3B-P1-2 same-bar ex+pay succeeds even when receivable_femto == I128_MAX - 1");
        require(nacc.cash_femto.to_i128() == -static_cast<i128>(99LL) * FEMTO_SCALE &&
                    nacc.receivable_femto.to_i128() == (I128_MAX - static_cast<i128>(1)),
                "7B 3B-P1-2 credited directly to cash without touching receivable_femto");
    }

    // 3) 6B-P1-1: Direct peek rejects negative depletion (-1, NOT 100!) & matching step check order
    {
        V15FlatBookL2 bk{};
        bk.depl_key[0] = make_depl_key(1U, 100LL * PRICE_TICK_SCALE);
        bk.depl_qty_i64[0] = -1LL;
        bk.depl_ts_ns[0] = 0LL;
        require(book_peek_effective_level(bk, 1U, 100LL * PRICE_TICK_SCALE, 100LL, 0LL, Q32_ONE) ==
                    -1LL,
                "7B 6B-P1-1 peek rejects negative depletion with literal -1LL");

        V15AssetStateV3 a{};
        a.asset_uid = 0x7B02LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = std::numeric_limits<int64_t>::min();
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "7B 6B-P1-1 neg depl + INT64_MIN delta returns V15_SIM_INVALID_ARGUMENT");
    }

    // 4) 7B-P1-3: CN_A sell re-floors to whole 100-share lots after max_part_qty_micro!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x7B03LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.odd_lot_exit = 1U;
        a.qty_micro = 200LL * QTY_MICRO_SCALE;
        a.sellable_start_micro = 200LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 10LL * PRICE_TICK_SCALE;
        // 7B-P2-2: Dirty reserved bytes in asset slots MUST be zeroed on output!
        std::memset(a.div_receivables[0].reserved, 0xCD, sizeof(a.div_receivables[0].reserved));
        std::memset(a.corp_event_history[0].reserved, 0xEF,
                    sizeof(a.corp_event_history[0].reserved));
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = -100LL * QTY_MICRO_SCALE;
        b.max_part_qty_micro = 1LL;  // 1 microshare cap -> re-floors to 0 lots!
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.new_session_day = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "7B-P1-3 CN sell cap step ok");
        require(tr.exec_qty_micro == 0LL && na.qty_micro == 200LL * QTY_MICRO_SCALE,
                "7B-P1-3 CN sell capped to 1 microshare re-floors to 0 filled");
        for (uint8_t rb : na.div_receivables[0].reserved) {
            require(rb == 0U, "7B-P2-2 div_receivables.reserved zeroed");
        }
        for (uint8_t rb : na.corp_event_history[0].reserved) {
            require(rb == 0U, "7B-P2-2 corp_event_history.reserved zeroed");
        }
    }

    std::cout << "[PASS] Pass 7B-RL 3B-P1-2/6B-P1-1/7B-P1-3/7B-P2-2/7B-P2-3 counterexamples\n";
    ++g_tests_passed;
}

void test_pass8b_rl_counterexamples() {
    // 1) 6B-P1-1: book_peek_effective_level returns literal -1LL (NOT +1 == V15_SIM_INVALID_ARGUMENT!)
    {
        V15FlatBookL2 bk_neg{};
        bk_neg.depl_key[0] = make_depl_key(1U, 100LL * PRICE_TICK_SCALE);
        bk_neg.depl_qty_i64[0] = -1LL;
        bk_neg.depl_ts_ns[0] = 0LL;
        const int64_t r_neg =
            book_peek_effective_level(bk_neg, 1U, 100LL * PRICE_TICK_SCALE, 100LL, 0LL, Q32_ONE);
        require(r_neg == -1LL && r_neg != static_cast<int64_t>(V15_SIM_INVALID_ARGUMENT),
                "8B 6B-P1-1 neg depletion returns literal -1LL");

        V15FlatBookL2 bk_fut{};
        bk_fut.has_committed_ts = 1U;
        bk_fut.last_ts_ns = 500LL;
        const int64_t r_fut =
            book_peek_effective_level(bk_fut, 1U, 100LL * PRICE_TICK_SCALE, 100LL, 100LL, Q32_ONE);
        require(r_fut == -1LL, "8B 6B-P1-1 future timestamp returns literal -1LL");

        V15FlatBookL2 bk_bad{};
        bk_bad.has_committed_ts = 2U;
        const int64_t r_bad =
            book_peek_effective_level(bk_bad, 1U, 100LL * PRICE_TICK_SCALE, 100LL, 100LL, Q32_ONE);
        require(r_bad == -1LL, "8B 6B-P1-1 bad has_committed_ts returns literal -1LL");
    }

    // 2) 8B-P1-2: DD64::two_prod(2^1023, 2.0) => hi=+inf, lo=-inf (IEEE-754 fma, NEVER NaN!)
    {
        const DD64 tp = DD64::two_prod(std::ldexp(1.0, 1023), 2.0);
        require(std::isinf(tp.hi) && tp.hi > 0.0, "8B-P1-2 two_prod overflow hi == +inf");
        require(std::isinf(tp.lo) && tp.lo < 0.0 && !std::isnan(tp.lo),
                "8B-P1-2 two_prod overflow lo == -inf (NOT NaN!)");
    }

    // 3) 8B-P1-3: CN_A STAR sell (lot=1, min_order=200, sellable=300, sell=250, cap=100) => 0 fill!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x8B03LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_STAR;
        a.lot_size_micro = 1LL * QTY_MICRO_SCALE;
        a.min_order_micro = 200LL * QTY_MICRO_SCALE;
        a.odd_lot_exit = 1U;
        a.qty_micro = 300LL * QTY_MICRO_SCALE;
        a.sellable_start_micro = 300LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 10LL * PRICE_TICK_SCALE;
        // 8B-P2-2: Dirty inactive history[count:] and inactive div_receivables[0] MUST be zeroed!
        a.corp_event_history_count = 0U;
        a.corp_event_history[0].corp_event_id = 0xDEADULL;
        a.corp_event_history[0].currency_id = 99U;
        a.corp_event_history[0].kind_flags = 7U;
        a.div_receivables[0].corp_event_id = 0ULL;
        a.div_receivables[0].ex_qty_micro = 777LL;

        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = -250LL * QTY_MICRO_SCALE;
        b.max_part_qty_micro = 100LL * QTY_MICRO_SCALE;  // < 200 STAR min_order!
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.new_session_day = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "8B-P1-3 STAR capped sell step ok");
        require(tr.exec_qty_micro == 0LL && na.qty_micro == 300LL * QTY_MICRO_SCALE &&
                    tr.reason == V15_EXEC_PARTIAL_CAP,
                "8B-P1-3 STAR capped sell < 200 min_order executes 0 shares");
        require(na.corp_event_history[0].corp_event_id == 0ULL &&
                    na.corp_event_history[0].currency_id == 0U &&
                    na.corp_event_history[0].kind_flags == 0U,
                "8B-P2-2 inactive corp_event_history[count:] zeroed on commit");
        require(na.div_receivables[0].ex_qty_micro == 0LL,
                "8B-P2-2 inactive div_receivables slot zeroed on commit");
    }

    std::cout << "[PASS] Pass 8B-RL 6B-P1-1/8B-P1-2/8B-P1-3/8B-P2-2 counterexamples\n";
    ++g_tests_passed;
}

void test_pass9b_rl_counterexamples() {
    // 1) 9B-P1-7: CN analytical impact fill clamped strictly inside daily price band (<= 11.00!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x9B07LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.odd_lot_exit = 1U;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(100'000LL) * FEMTO_SCALE);
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        cfg.ow_lambda_trans_q32 = Q32_ONE;
        cfg.ow_lambda_perm_q32 = 0ULL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10'750'000'000LL;  // 10.75
        b.close_px_i64 = 10'900'000'000LL;
        b.adv_micro = 1600LL * QTY_MICRO_SCALE;
        b.sigma_q32 = static_cast<int64_t>(Q32_ONE / 8ULL);  // 1/8
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "9B-P1-7 CN analytical impact step ok");
        require(tr.exec_qty_micro == 100LL * QTY_MICRO_SCALE &&
                    tr.exec_px_i64 == 11LL * PRICE_TICK_SCALE,
                "9B-P1-7 CN analytical fill clamped to exact 11.00 upper limit");

        // 2) 9B-P1-9: Reusing committed cfg.step_idx=0 with later timestamps MUST fail!
        V15StepConfigV3 cfg_reuse = cfg;
        cfg_reuse.decision_ts_ns = 400LL;
        cfg_reuse.open_ts_ns = 500LL;
        cfg_reuse.close_ts_ns = 600LL;
        cfg_reuse.step_idx = 0U;  // < nacc.next_philox_step_idx (1)
        V15AssetStateV3 na2{};
        V15AccountStateV3 nacc2{};
        V15TradeOutputV3 tr2{};
        require(v15_step_world_v3(&cfg_reuse, &na, &b, &nacc, nullptr, &na2, &nacc2, &tr2) ==
                    V15_SIM_INVALID_ARGUMENT,
                "9B-P1-9 reused Philox step_idx rejected fail-closed");
    }

    // 3) 9B-P1-8: Negative locked_buy_qty_micro MUST be rejected (never creates sellable shares!)
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x9B08LL;
        a.market_id = V15_MARKET_CN_A;
        a.locked_buy_qty_micro = -100LL * QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = -100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "9B-P1-8 negative locked_buy_qty_micro rejected");
    }

    // 4) 9B-P1-20: has_book_l2 == 1 with books == nullptr MUST fail closed!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x9B20LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.has_book_l2 = 1U;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "9B-P1-20 has_book_l2=1 with nullptr books rejected");
    }

    std::cout << "[PASS] Pass 9B-RL 9B-P1-7/9B-P1-8/9B-P1-9/9B-P1-20 counterexamples\n";
    ++g_tests_passed;
}

void test_pass10b_rl_counterexamples() {
    // 1) 9B-P1-7: CN interior open with out-of-band L2 ask (12.00 > 11.00 upper) skips 12.00
    // and fills strictly at legal 11.00 (and symmetrically skips 8.00 < 9.00 lower on sell)!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x10B1LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.min_order_micro = 100LL * QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15FlatBookL2 bk{};
        bk.ask_px_i64[0] = 12LL * PRICE_TICK_SCALE;  // Out-of-band (> 11.00)!
        bk.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk.ask_px_i64[1] = 11LL * PRICE_TICK_SCALE;  // Legal upper limit!
        bk.ask_qty_i64[1] = 500LL * QTY_MICRO_SCALE;
        bk.last_ts_ns = 100LL;
        bk.has_committed_ts = 1U;

        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 105LL * (PRICE_TICK_SCALE / 10LL);  // 10.50 interior!
        b.close_px_i64 = 105LL * (PRICE_TICK_SCALE / 10LL);
        b.adv_micro = 10'000LL * QTY_MICRO_SCALE;
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;

        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) == V15_SIM_OK,
                "10B 9B-P1-7 CN interior L2 buy ok");
        require(tr.exec_qty_micro == 100LL * QTY_MICRO_SCALE &&
                    tr.exec_px_i64 == 11LL * PRICE_TICK_SCALE,
                "10B 9B-P1-7 skips out-of-band 12.00 ask and fills at legal 11.00");
    }

    // 2) 9B-P1-9: Unconditional Philox step_idx >= next_philox_step_idx even with flag=0!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x10B2LL;
        a.market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        acc.has_committed_avail_ts = 0U;
        acc.next_philox_step_idx = 7ULL;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.step_idx = 0U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "10B 9B-P1-9 rejects step_idx=0 < next_philox_step_idx=7 even with flag=0");
    }

    // 3) 10B-P0-2: Two successive steps at identical decision=open=close=T cannot double-credit
    // funding; strictly advancing close_ts_ns > last_committed succeeds!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x10B3LL;
        a.market_id = V15_MARKET_CRYPTO_24X7;
        a.qty_micro = QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1000LL) * FEMTO_SCALE);
        acc.nav_femto = V15I128Wire::from_i128(static_cast<i128>(1100LL) * FEMTO_SCALE);
        constexpr int64_t T_FUND = 1'680'019'200'000'000'000LL;

        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.step_idx = 0U;
        cfg.decision_ts_ns = T_FUND;
        cfg.open_ts_ns = T_FUND;
        cfg.close_ts_ns = T_FUND;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.funding_rate_ppb = -10'000'000LL;  // -1% credit = +10^15 femto
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{}, na2{};
        V15AccountStateV3 nacc{}, nacc2{};
        V15TradeOutputV3 tr{}, tr2{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "10B-P0-2 initial funding instant step ok");
        require(nacc.cash_femto.to_i128() == static_cast<i128>(1001LL) * FEMTO_SCALE,
                "10B-P0-2 first step credits exact 10^15 femto funding");

        cfg.step_idx = 1U;
        require(v15_step_world_v3(&cfg, &na, &b, &nacc, nullptr, &na2, &nacc2, &tr2) ==
                    V15_SIM_INVALID_ARGUMENT,
                "10B-P0-2 repeated zero-advance funding instant MUST be rejected!");

        cfg.close_ts_ns = T_FUND + 1LL;
        require(v15_step_world_v3(&cfg, &na, &b, &nacc, nullptr, &na2, &nacc2, &tr2) == V15_SIM_OK,
                "10B-P0-2 strictly advancing close_ts_ns succeeds");
    }

    // 4) 10B-P1-6: Invalid market_id=255 or board_type=99 rejected fail-closed!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x10B6LL;
        a.market_id = 255U;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "10B-P1-6 unknown market_id=255 rejected");
        a.market_id = V15_MARKET_CN_A;
        a.board_type = 99U;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "10B-P1-6 unknown board_type=99 rejected");
    }

    // 5) 10B-P1-7: Duplicate asset_uid across rows rejected fail-closed!
    {
        V15AssetStateV3 as[2]{};
        as[0].asset_uid = 0x10B7LL;
        as[1].asset_uid = 0x10B7LL;
        as[0].market_id = V15_MARKET_US_EQ;
        as[1].market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 2U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 bs[2]{};
        bs[0].open_px_i64 = 100LL * PRICE_TICK_SCALE;
        bs[0].close_px_i64 = 100LL * PRICE_TICK_SCALE;
        bs[0].bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        bs[1] = bs[0];
        V15AssetStateV3 nas[2]{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 trs[2]{};
        require(v15_step_world_v3(&cfg, as, bs, &acc, nullptr, nas, &nacc, trs) ==
                    V15_SIM_INVALID_ARGUMENT,
                "10B-P1-7 duplicate asset_uid rejected");
    }

    // 6) 10B-P1-9: Direct L2 depletion rejects exec_fill=11 > v_eff=10 and leaves book untouched!
    {
        V15FlatBookL2 bk{};
        int64_t ve = -1, ded = -1;
        require(book_query_and_deplete_level(bk, 1U, 100LL * PRICE_TICK_SCALE, 10LL, 1000LL, 0ULL,
                                             11LL, false, ve, ded) == V15_SIM_INVALID_ARGUMENT,
                "10B-P1-9 direct depletion exec_fill=11 > v_eff=10 rejected");
        require(bk.has_committed_ts == 0U && bk.depl_qty_i64[0] == 0LL,
                "10B-P1-9 failed depletion leaves book completely untouched");
        require(book_query_and_deplete_level(bk, 1U, 100LL * PRICE_TICK_SCALE, 10LL, 1000LL, 0ULL,
                                             10LL, false, ve, ded) == V15_SIM_OK &&
                    ve == 10LL && bk.depl_qty_i64[0] == 10LL,
                "10B-P1-9 exact depletion exec_fill=10 == v_eff=10 succeeds");
    }

    std::cout << "[PASS] Pass 10B-RL 9B-P1-7/9B-P1-9/10B-P0-2/10B-P1-6/7/9 counterexamples\n";
    ++g_tests_passed;
}

void test_pass11b_rl_counterexamples() {
    // 1) 11B-P1-1: board_type == V15_CN_BOARD_IPO_UNLIMITED (4) MUST be accepted and execute
    // even on +50% IPO open jump, while board_type == 5 is rejected!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x11B1LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_IPO_UNLIMITED;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.min_order_micro = 100LL * QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 15LL * PRICE_TICK_SCALE;  // +50% IPO day jump (unlimited band!)
        b.close_px_i64 = 15LL * PRICE_TICK_SCALE;
        b.adv_micro = 100'000LL * QTY_MICRO_SCALE;
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) == V15_SIM_OK,
                "11B-P1-1 V15_CN_BOARD_IPO_UNLIMITED (4) MUST succeed!");
        require(tr.exec_qty_micro == 100LL * QTY_MICRO_SCALE && tr.reason == V15_EXEC_OK,
                "11B-P1-1 IPO unlimited executes +50% open buy cleanly");
        a.board_type = 5U;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "11B-P1-1 invalid board_type=5 rejected");
    }

    // 2) 10B-P1-6: market_id == 0 (and market_id == 4) MUST be rejected fail-closed!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x11B2LL;
        a.market_id = 0U;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "11B 10B-P1-6 market_id=0 MUST be rejected!");
        a.market_id = 4U;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "11B 10B-P1-6 market_id=4 MUST be rejected!");
    }

    // 3) 9B-P1-7: Full two-sided CN band [9.00, 11.00] filters out-of-band ask 8.00 (< 9.00),
    // out-of-band bid 12.00 (> 11.00), AND blocks ask 8.00 from unlocking LIMIT_UP!
    {
        V15AssetStateV3 a{};
        a.asset_uid = 0x11B3LL;
        a.market_id = V15_MARKET_CN_A;
        a.board_type = V15_CN_BOARD_MAIN;
        a.lot_size_micro = 100LL * QTY_MICRO_SCALE;
        a.min_order_micro = 100LL * QTY_MICRO_SCALE;
        V15AccountStateV3 acc{};
        acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;

        // (a) Buy at open=10.00 with ask[0]=8.00 (< 9.00) and ask[1]=10.00 -> MUST skip 8.00!
        V15FlatBookL2 bk_buy{};
        bk_buy.ask_px_i64[0] = 8LL * PRICE_TICK_SCALE;
        bk_buy.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk_buy.ask_px_i64[1] = 10LL * PRICE_TICK_SCALE;
        bk_buy.ask_qty_i64[1] = 500LL * QTY_MICRO_SCALE;
        bk_buy.last_ts_ns = 100LL;
        bk_buy.has_committed_ts = 1U;
        V15BarInputV3 b{};
        b.prev_close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.adv_micro = 100'000LL * QTY_MICRO_SCALE;
        b.target_delta_qty_micro = 100LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk_buy, &na, &nacc, &tr) == V15_SIM_OK &&
                    tr.exec_px_i64 == 10LL * PRICE_TICK_SCALE,
                "11B 9B-P1-7 CN buy skips below-band ask 8.00 and fills at 10.00");

        // (b) Limit-up open=11.00 with ONLY out-of-band ask 8.00 -> MUST stay LIMIT_UP!
        V15FlatBookL2 bk_lu{};
        bk_lu.ask_px_i64[0] = 8LL * PRICE_TICK_SCALE;
        bk_lu.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk_lu.last_ts_ns = 100LL;
        bk_lu.has_committed_ts = 1U;
        b.open_px_i64 = 11LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 11LL * PRICE_TICK_SCALE;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk_lu, &na, &nacc, &tr) == V15_SIM_OK &&
                    tr.exec_qty_micro == 0LL && tr.reason == V15_EXEC_LIMIT_UP,
                "11B 9B-P1-7 out-of-band ask 8.00 CANNOT unlock LIMIT_UP");

        // (c) Sell at open=10.00 with bid[0]=12.00 (> 11.00) and bid[1]=10.00 -> MUST skip 12.00!
        a.qty_micro = 200LL * QTY_MICRO_SCALE;
        a.sellable_start_micro = 200LL * QTY_MICRO_SCALE;
        a.last_valid_mark_px_i64 = 10LL * PRICE_TICK_SCALE;
        V15FlatBookL2 bk_sell{};
        bk_sell.bid_px_i64[0] = 12LL * PRICE_TICK_SCALE;
        bk_sell.bid_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk_sell.bid_px_i64[1] = 10LL * PRICE_TICK_SCALE;
        bk_sell.bid_qty_i64[1] = 500LL * QTY_MICRO_SCALE;
        bk_sell.last_ts_ns = 100LL;
        bk_sell.has_committed_ts = 1U;
        b.open_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 10LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = -100LL * QTY_MICRO_SCALE;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk_sell, &na, &nacc, &tr) == V15_SIM_OK &&
                    tr.exec_px_i64 == 10LL * PRICE_TICK_SCALE,
                "11B 9B-P1-7 CN sell skips above-band bid 12.00 and fills at 10.00");
    }

    // 4) 11B-P1-2: Multi-asset preflight catches asset 1 dup UID / bad market_id BEFORE
    // asset 0 INT64_MIN (returns V15_SIM_INVALID_ARGUMENT=1, matching Python bit-for-bit!)
    {
        V15AssetStateV3 as[2]{};
        as[0].asset_uid = 7LL;
        as[0].market_id = V15_MARKET_US_EQ;
        as[1].asset_uid = 7LL;  // Duplicate asset_uid on asset 1!
        as[1].market_id = V15_MARKET_US_EQ;
        V15AccountStateV3 acc{};
        V15StepConfigV3 cfg{};
        cfg.n_assets = 2U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        V15BarInputV3 bs[2]{};
        bs[0].open_px_i64 = 100LL * PRICE_TICK_SCALE;
        bs[0].close_px_i64 = 100LL * PRICE_TICK_SCALE;
        bs[0].target_delta_qty_micro = std::numeric_limits<int64_t>::min();
        bs[0].bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        bs[1] = bs[0];
        bs[1].target_delta_qty_micro = 0LL;
        V15AssetStateV3 nas[2]{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 trs[2]{};
        require(v15_step_world_v3(&cfg, as, bs, &acc, nullptr, nas, &nacc, trs) ==
                    V15_SIM_INVALID_ARGUMENT,
                "11B-P1-2 dup asset_uid on asset 1 beats INT64_MIN on asset 0");
        as[1].asset_uid = 8LL;
        as[1].market_id = 255U;
        require(v15_step_world_v3(&cfg, as, bs, &acc, nullptr, nas, &nacc, trs) ==
                    V15_SIM_INVALID_ARGUMENT,
                "11B-P1-2 bad market_id on asset 1 beats INT64_MIN on asset 0");
    }

    std::cout << "[PASS] Pass 11B-RL 11B-P1-1/10B-P1-6/9B-P1-7/11B-P1-2 counterexamples\n";
    ++g_tests_passed;
}

void test_w2_sim_obs_and_world_sentinels() {
    // 1. W2 S1-P1-17: mt_simulation_observation_v1 dyadic prescale 1e200 * 2e108 / 1e308 == 2.0f
    {
        const double prices[5] = {2e108, 2e108, 2e108, 2e108, 100.0};
        const double prev_prices[5] = {2e108, 2e108, 2e108, 2e108, 100.0};
        const double scores[1] = {0.5};
        const uint8_t retired[1] = {0U};
        mt_position_v1 pos[1]{};
        pos[0].quantity = 1e200;
        pos[0].target = std::numeric_limits<double>::quiet_NaN();
        pos[0].capacity = 1e200;
        float obs[8]{};
        char err[128]{};
        const int rc = mt_simulation_observation_v1(1U, prices, prev_prices, scores, retired, pos,
                                                    1e308, 0.0, 1.0, obs, err, sizeof(err));
        require(rc == MT_SIM_OK && obs[1] == 2.0f,
                "W2 S1-P1-17: dyadic prescale yields exact obs[1] == 2.0f");

        // Reject nav == 0, nav < 0, nav == NaN, non-finite score
        require(mt_simulation_observation_v1(1U, prices, prev_prices, scores, retired, pos, 0.0,
                                             0.0, 1.0, obs, err, sizeof(err)) != MT_SIM_OK,
                "W2 S1-P1-17: nav == 0 rejected");
        require(mt_simulation_observation_v1(1U, prices, prev_prices, scores, retired, pos, -1.0,
                                             0.0, 1.0, obs, err, sizeof(err)) != MT_SIM_OK,
                "W2 S1-P1-17: nav < 0 rejected");
        require(mt_simulation_observation_v1(1U, prices, prev_prices, scores, retired, pos,
                                             std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0,
                                             obs, err, sizeof(err)) != MT_SIM_OK,
                "W2 S1-P1-17: nav == NaN rejected");
        const double nan_score[1] = {std::numeric_limits<double>::quiet_NaN()};
        require(mt_simulation_observation_v1(1U, prices, prev_prices, nan_score, retired, pos,
                                             1e308, 0.0, 1.0, obs, err, sizeof(err)) != MT_SIM_OK,
                "W2 S1-P1-17: NaN score rejected");
    }

    // 2. W2 S1-P2-13: INT64_MIN+1 clock sentinel & negative delist_recovery_px_i64 rejected
    {
        V15AssetStateV3 a{};
        a.asset_uid = 42LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        a.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AccountStateV3 acc{};
        acc.cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(10'000LL) * static_cast<i128>(1'000'000'000'000'000LL));
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = std::numeric_limits<int64_t>::min() + 1LL;
        cfg.open_ts_ns = 100LL;
        cfg.close_ts_ns = 200LL;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "W2 S1-P2-13: INT64_MIN+1 decision_ts_ns rejected in v15_step_world_v3");
        cfg.decision_ts_ns = 50LL;
        b.delist_recovery_px_i64 = -1LL;
        require(v15_step_world_v3(&cfg, &a, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "W2 S1-P2-13: negative delist_recovery_px_i64 rejected");
    }

    std::cout << "[PASS] W2 S1-P1-17 simulation observation & S1-P2-13 world sentinels\n";
    ++g_tests_passed;
}

void test_native_ubsan_1926_regressions() {
    constexpr int64_t I64_MIN_V = std::numeric_limits<int64_t>::min();
    // 1. NATIVE-P0-UBSAN-01: INT64_MIN qty_micro / ow_trans / ow_perm / funding_rate_ppb
    // must fail closed with V15_SIM_INVALID_ARGUMENT (0 signed-negation UB in bankruptcy/step!).
    {
        V15AccountStateV3 acc{};
        acc.cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(1'000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = 100LL;
        cfg.open_ts_ns = 200LL;
        cfg.close_ts_ns = 300LL;
        cfg.enforce_margin_and_bankruptcy = 1U;
        cfg.margin_mode = V15_MARGIN_REG_T;
        cfg.max_leverage_x = 2U;
        V15BarInputV3 b{};
        b.open_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 100LL * PRICE_TICK_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};

        // 1a. INT64_MIN qty_micro (previously triggered UBSan signed negation in absorb_bankruptcy)
        V15AssetStateV3 a_qty{};
        a_qty.asset_uid = 0x192601LL;
        a_qty.market_id = V15_MARKET_US_EQ;
        a_qty.lot_size_micro = QTY_MICRO_SCALE;
        a_qty.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        a_qty.qty_micro = I64_MIN_V;
        a_qty.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
        require(v15_step_world_v3(&cfg, &a_qty, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "NATIVE-P0-UBSAN-01: INT64_MIN qty_micro rejected fail-closed");

        // 1b. INT64_MIN ow_trans_q32 / ow_perm_q32 / funding_rate_ppb
        V15AssetStateV3 a_ow{};
        a_ow.asset_uid = 0x192602LL;
        a_ow.market_id = V15_MARKET_US_EQ;
        a_ow.lot_size_micro = QTY_MICRO_SCALE;
        a_ow.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        a_ow.ow_trans_q32 = I64_MIN_V;
        require(v15_step_world_v3(&cfg, &a_ow, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "NATIVE-P0-UBSAN-01: INT64_MIN ow_trans_q32 rejected fail-closed");

        a_ow.ow_trans_q32 = 0LL;
        a_ow.ow_perm_q32 = I64_MIN_V;
        require(v15_step_world_v3(&cfg, &a_ow, &b, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "NATIVE-P0-UBSAN-01: INT64_MIN ow_perm_q32 rejected fail-closed");

        a_ow.ow_perm_q32 = 0LL;
        V15BarInputV3 b_fund = b;
        b_fund.funding_rate_ppb = I64_MIN_V;
        require(v15_step_world_v3(&cfg, &a_ow, &b_fund, &acc, nullptr, &na, &nacc, &tr) ==
                    V15_SIM_INVALID_ARGUMENT,
                "NATIVE-P0-UBSAN-01: INT64_MIN funding_rate_ppb rejected fail-closed");
    }

    // 2. NATIVE-P1-1926-01: Zero-initialized V15FlatBookL2 with populated L2 quotes MUST succeed
    // on pre-1970 (1926-01-04) negative timestamps, stamp has_committed_ts=1, then reject backdate!
    {
        constexpr int64_t TS_1926_OPEN = -16068LL * 86'400'000'000'000LL;
        V15FlatBookL2 bk{};  // Zero-initialized: has_committed_ts==0, last_ts_ns==0
        bk.bid_px_i64[0] = 49LL * PRICE_TICK_SCALE;
        bk.bid_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        bk.ask_px_i64[0] = 50LL * PRICE_TICK_SCALE;
        bk.ask_qty_i64[0] = 500LL * QTY_MICRO_SCALE;
        V15AssetStateV3 a{};
        a.asset_uid = 0x192603LL;
        a.market_id = V15_MARKET_US_EQ;
        a.lot_size_micro = QTY_MICRO_SCALE;
        a.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        V15AccountStateV3 acc{};
        acc.cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(100'000LL) * FEMTO_SCALE);
        acc.nav_femto = acc.cash_femto;
        V15StepConfigV3 cfg{};
        cfg.n_assets = 1U;
        cfg.decision_ts_ns = TS_1926_OPEN - 1000LL;
        cfg.open_ts_ns = TS_1926_OPEN;
        cfg.close_ts_ns = TS_1926_OPEN + 1000LL;
        cfg.enforce_margin_and_bankruptcy = 1U;
        cfg.margin_mode = V15_MARGIN_CASH;
        cfg.max_leverage_x = 1U;
        V15BarInputV3 b{};
        b.open_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.close_px_i64 = 50LL * PRICE_TICK_SCALE;
        b.target_delta_qty_micro = 10LL * QTY_MICRO_SCALE;
        b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        b.has_book_l2 = 1U;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        require(v15_step_world_v3(&cfg, &a, &b, &acc, &bk, &na, &nacc, &tr) == V15_SIM_OK,
                "NATIVE-P1-1926-01: zero-init L2 book with quotes executes at 1926-01-04");
        require(tr.exec_qty_micro == 10LL * QTY_MICRO_SCALE && bk.has_committed_ts == 1U &&
                    bk.last_ts_ns == TS_1926_OPEN,
                "NATIVE-P1-1926-01: 1926 L2 fill commits has_committed_ts=1 and last_ts_ns");
        // Backdated query at TS_1926_OPEN - 1 MUST fail closed now that book is committed!
        int64_t ve = 0, ded = 0;
        require(v15_book_query_and_deplete(&bk, 1U, 50LL * PRICE_TICK_SCALE,
                                           500LL * QTY_MICRO_SCALE, TS_1926_OPEN - 1LL, Q32_ONE,
                                           10LL * QTY_MICRO_SCALE, 0U, &ve, &ded) ==
                    V15_SIM_INVALID_ARGUMENT,
                "NATIVE-P1-1926-01: backdated 1926 timestamp rejected after commit");
    }

    std::cout << "[PASS] NATIVE-P0-UBSAN-01 & NATIVE-P1-1926-01 regressions\n";
    ++g_tests_passed;
}

} // namespace

int main() {
    test_abi_natural_alignment();
    test_exp_neg_q32_golden_and_ulp();
    test_philox4x32_10_kat_and_exhaustion();
    test_isqrt_muldiv_u256_edge_cases();
    test_dd64_cancellation_and_two_prod();
    test_level33_transactional_rollback_and_crossing_purge();
    test_p0_3_4_5_6_7_audit_counterexamples();
    test_cn_t1_sellable_start_oddlot_and_d9_causal_open();
    test_unbounded_10370_and_pre1970_and_rollback();
    test_canonical_full_state_sha256_trajectory_digest();
    test_pass3b_counterexamples();
    test_pass4b_counterexamples();
    test_pass5b2_counterexamples();
    test_pass6b2_counterexamples();
    test_pass7b_rl_counterexamples();
    test_pass8b_rl_counterexamples();
    test_pass9b_rl_counterexamples();
    test_pass10b_rl_counterexamples();
    test_pass11b_rl_counterexamples();
    test_w2_sim_obs_and_world_sentinels();
    test_native_ubsan_1926_regressions();
    std::cout << "ALL " << g_tests_passed << " C++20 V15 BARE-METAL SUITES PASSED!\n";
    return 0;
}
