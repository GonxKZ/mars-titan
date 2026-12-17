// MARS-TITAN V15 — Wave 4 Pillar A Native C++20 CTest Suite (Locks 1–4)
// Compiles cleanly under `-std=c++20 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
// AND `-fsanitize=address,undefined -fno-sanitize-recover=all`.

#include "wave4_v15_sim_upgrade.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

using namespace mars_titan::v15;
using namespace mars_titan::v15::wave4;

namespace {

int g_failures = 0;

void check_impl(bool cond, const char *expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr int64_t PX(int64_t dollars) { return dollars * PRICE_TICK_SCALE; }
constexpr int64_t QTY(int64_t shares) { return shares * QTY_MICRO_SCALE; }
constexpr i128 USD(int64_t dollars) { return static_cast<i128>(dollars) * FEMTO_SCALE; }

V15AssetStateV3 make_asset(int64_t uid, uint8_t market_id, int64_t qty_micro,
                           int64_t last_mark_px) {
    V15AssetStateV3 a{};
    std::memset(&a, 0, sizeof(a));
    a.asset_uid = uid;
    a.market_id = market_id;
    a.qty_micro = qty_micro;
    a.sellable_start_micro = (market_id == V15_MARKET_CN_A && qty_micro < 0LL) ? 0LL : qty_micro;
    a.last_valid_mark_px_i64 = last_mark_px;
    a.lot_size_micro = (market_id == V15_MARKET_CN_A) ? QTY_MICRO_SCALE : 1LL;
    a.min_order_micro = a.lot_size_micro;
    a.tradability_bits = TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE;
    return a;
}

V15BarInputV3 make_bar(int64_t prev_close, int64_t open_px, int64_t close_px,
                       int64_t target_delta_micro) {
    V15BarInputV3 b{};
    std::memset(&b, 0, sizeof(b));
    b.prev_close_px_i64 = prev_close;
    b.open_px_i64 = open_px;
    b.close_px_i64 = close_px;
    b.adv_micro = QTY(1'000'000LL);
    b.sigma_q32 = static_cast<int64_t>(Q32_ONE / 50ULL);  // 2% daily vol
    b.target_delta_qty_micro = target_delta_micro;
    b.bar_tradability_bits = TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE;
    b.new_session_day = 1U;
    return b;
}

V15AccountStateV3 make_account(i128 cash_femto, uint8_t margin_mode, uint8_t max_lev,
                               uint8_t ow_mode) {
    V15AccountStateV3 acc{};
    std::memset(&acc, 0, sizeof(acc));
    acc.cash_femto = V15I128Wire::from_i128(cash_femto);
    acc.nav_femto = V15I128Wire::from_i128(cash_femto);
    acc.margin_mode = margin_mode;
    acc.max_leverage_x = max_lev;
    acc.cfg_ow_impact_mode = ow_mode;
    acc.cfg_enforce_margin_and_bankruptcy = 1U;
    return acc;
}

V15StepConfigV3 make_cfg(uint32_t n_assets, uint8_t margin_mode, uint8_t max_lev, uint8_t ow_mode,
                         int64_t step_idx = 0LL) {
    V15StepConfigV3 cfg{};
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.n_assets = n_assets;
    cfg.decision_ts_ns = 1'700'000'000'000'000'000LL + step_idx * 86'400'000'000'000LL;
    cfg.open_ts_ns = cfg.decision_ts_ns + 1'000'000'000LL;
    cfg.close_ts_ns = cfg.open_ts_ns + 23'400'000'000'000LL;
    cfg.step_idx = step_idx;
    cfg.margin_mode = margin_mode;
    cfg.max_leverage_x = max_lev;
    cfg.ow_impact_mode = ow_mode;
    cfg.enforce_margin_and_bankruptcy = 1U;
    cfg.rho_ow_step_q32 = static_cast<uint64_t>(Q32_ONE / 4ULL);  // decay factor exp(-0.25)
    cfg.ow_lambda_trans_q32 = static_cast<uint64_t>(Q32_ONE / 10ULL);
    cfg.ow_lambda_perm_q32 = static_cast<uint64_t>(Q32_ONE / 20ULL);
    return cfg;
}

// Helper for exact 0-femto conservation verification (cash + receivable + sum(qty*mark) == nav)
bool verify_0femto_conservation(uint32_t n_assets, const V15AssetStateV3 *assets,
                                const int64_t *marks, const V15AccountStateV3 &acc) {
    if (acc.is_bankrupt != 0U) {
        return acc.nav_femto.to_i128() == 0 && acc.cash_femto.to_i128() == 0 &&
               acc.receivable_femto.to_i128() == 0;
    }
    i128 mtm = 0;
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (assets[i].qty_micro != 0LL) {
            mtm += mul_i64_to_i128(assets[i].qty_micro, marks[i]);
        }
    }
    const i128 lhs = acc.cash_femto.to_i128() + acc.receivable_femto.to_i128() + mtm;
    return lhs == acc.nav_femto.to_i128();
}

// ---------------------------------------------------------------------------
// Test 1: Exact Stage-1 (0-byte V3 wire) + Stage-2 (V3Ex) ABI Verification
// ---------------------------------------------------------------------------
void test_abi_layout() {
    V15Wave4AbiLayout lay{};
    v15_wave4_get_abi_layout(&lay);
    CHECK(lay.sizeof_asset_v3 == 1520U);
    CHECK(lay.sizeof_bar_v3 == 152U);
    CHECK(lay.sizeof_account_v3 == 160U);
    CHECK(lay.sizeof_account_ext_v3 == 80U);
    CHECK(lay.sizeof_trade_v3 == 56U);
    CHECK(lay.sizeof_cfg_v3 == 80U);
    CHECK(lay.sizeof_bar_v3_ex == 208U);
    CHECK(lay.sizeof_asset_v3_ex == 1552U);
    CHECK(lay.sizeof_cfg_v3_ex == 120U);
    CHECK(lay.sizeof_account_w4_ext == 112U);
    std::printf("[PASS] test_abi_layout (V3=0B break, V3Ex=208/1552/120/112B)\n");
}

// ---------------------------------------------------------------------------
// Test 2: Lock 1 OW2 1,600,000-Bar Adversarial Grid + Single-Decay + Guards
// ---------------------------------------------------------------------------
uint32_t g_ow_seed = 0x572595U;
uint32_t next_ow_u32() noexcept {
    g_ow_seed ^= (g_ow_seed << 13U);
    g_ow_seed ^= (g_ow_seed >> 17U);
    g_ow_seed ^= (g_ow_seed << 5U);
    return g_ow_seed;
}

UInt256 mul_u128_u128(u128 a, u128 b) noexcept {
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

void update_ow_checksum(u128 &H, i128 x) noexcept {
    constexpr u128 MOD = (u128{1} << 127U) - u128{1};
    u128 x_mod = 0;
    if (x >= 0) {
        x_mod = static_cast<u128>(x) % MOD;
    } else {
        const u128 ax = abs_i128_to_u128(x) % MOD;
        x_mod = (ax == 0) ? u128{0} : (MOD - ax);
    }
    const UInt256 prod = mul_u128_u128(H, u128{1000003ULL});
    UInt256 q = UInt256::zero();
    u128 rem = 0;
    divmod_u256_u128(prod, MOD, q, rem);
    H = (rem + x_mod) % MOD;
}

void print_u128_dec(u128 v) {
    char buf[64];
    int idx = 0;
    if (v == 0) {
        std::printf("0");
        return;
    }
    while (v > 0) {
        buf[idx++] = static_cast<char>('0' + static_cast<int>(v % 10));
        v /= 10;
    }
    for (int i = idx - 1; i >= 0; --i) {
        std::putchar(buf[i]);
    }
}

void test_lock1_ow2_1600k_and_guards() {
    // Part A: Exact 1,600,000-bar Astra Turn-05 §24 adversarial grid
    g_ow_seed = 0x572595U;
    constexpr uint64_t B = Q32_ONE;
    constexpr int64_t M = std::numeric_limits<int64_t>::max();
    const uint64_t P_grid[7] = {0ULL, 1ULL, B / 8ULL, B / 4ULL, B - 1ULL,
                                static_cast<uint64_t>(M), std::numeric_limits<uint64_t>::max()};
    const int64_t Z_grid[8] = {1LL,
                               1000LL,
                               1'000'000LL,
                               1'000'000'000LL,
                               100'000'000'000LL,
                               1024LL * 1'000'000'000LL,
                               600'000LL * 1'000'000'000LL,
                               M};
    const uint64_t decays[5] = {0ULL, 1ULL, B / 2ULL, B - 1ULL, B};

    Ow2Diag diag{};
    u128 H = 0;
    uint64_t cum_violations = 0;
    u128 ckpt_1k = 0;
    u128 ckpt_10k = 0;
    u128 ckpt_100k = 0;

    for (uint32_t path = 1U; path <= 100'000U; ++path) {
        const uint64_t lam_p = P_grid[next_ow_u32() % 7U];
        const uint64_t lam_t = P_grid[next_ow_u32() % 7U];
        int64_t jp = 0LL;
        int64_t jt = 0LL;
        bool cum_neg = false;
        UInt256 cum_mag = UInt256::zero();

        for (int bar = 0; bar < 16; ++bar) {
            const int64_t p = Z_grid[next_ow_u32() % 8U];
            const int64_t adv = Z_grid[next_ow_u32() % 8U];
            const uint64_t sigma = P_grid[next_ow_u32() % 7U];
            const uint64_t gamma = decays[next_ow_u32() % 5U];
            const int64_t mag = Z_grid[next_ow_u32() % 8U];
            const bool is_neg = (next_ow_u32() & 1U) == 0U;
            const uint32_t frac = next_ow_u32() % 5U;
            const int64_t q_mag = static_cast<int64_t>((static_cast<u128>(mag) * frac) / 4U);
            const int64_t q_filled = is_neg ? -q_mag : q_mag;
            if (q_filled != 0LL && frac != 4U) {
                diag.nonzero_partial_fills++;
            }

            const uint32_t bmode = next_ow_u32() % 5U;
            int64_t lo_px = 1LL;
            int64_t hi_px = M;
            if (bmode == 1U) {
                const u128 lo_u = (static_cast<u128>(p) * 9U + 9U) / 10U;
                const u128 hi_u = (static_cast<u128>(p) * 11U) / 10U;
                lo_px = std::max<int64_t>(
                    1LL, static_cast<int64_t>(std::min<u128>(lo_u, static_cast<u128>(M))));
                hi_px = static_cast<int64_t>(std::min<u128>(hi_u, static_cast<u128>(M)));
            } else if (bmode == 2U) {
                const u128 lo_u = (static_cast<u128>(p) * 8U + 9U) / 10U;
                const u128 hi_u = (static_cast<u128>(p) * 12U) / 10U;
                lo_px = std::max<int64_t>(
                    1LL, static_cast<int64_t>(std::min<u128>(lo_u, static_cast<u128>(M))));
                hi_px = static_cast<int64_t>(std::min<u128>(hi_u, static_cast<u128>(M)));
            } else if (bmode == 3U) {
                lo_px = p;
                hi_px = M;
            } else if (bmode == 4U) {
                lo_px = 1LL;
                hi_px = p;
            }

            int64_t exec_px = 0LL;
            i128 work = 0;
            const auto st = ow2_step_bar_standalone_checked(
                jp, jt, p, adv, sigma, lam_p, lam_t, q_filled, gamma, lo_px, hi_px, exec_px, work,
                &diag);
            CHECK(st == V15_SIM_OK);

            // Accumulate signed 256-bit cumulative work
            const bool w_neg = (work < 0);
            const UInt256 w_mag = UInt256::from_u128(abs_i128_to_u128(work));
            if (cum_neg == w_neg) {
                cum_mag = UInt256::add(cum_mag, w_mag);
            } else {
                const int cmp = UInt256::cmp(cum_mag, w_mag);
                if (cmp >= 0) {
                    cum_mag = UInt256::sub(cum_mag, w_mag);
                    if (cum_mag.is_zero()) {
                        cum_neg = false;
                    }
                } else {
                    cum_mag = UInt256::sub(w_mag, cum_mag);
                    cum_neg = w_neg;
                }
            }
            update_ow_checksum(H, static_cast<i128>(jp));
            update_ow_checksum(H, static_cast<i128>(jt));
            update_ow_checksum(H, work);
        }
        if (cum_neg && !cum_mag.is_zero()) {
            cum_violations++;
        }
        if (path == 1'000U) {
            ckpt_1k = H;
        } else if (path == 10'000U) {
            ckpt_10k = H;
        } else if (path == 100'000U) {
            ckpt_100k = H;
        }
    }
    CHECK(diag.energy_violations == 0ULL);
    CHECK(cum_violations == 0ULL);
    // Exact Astra Turn-05 §24 1,600,000-bar 127-bit checksum locks!
    auto u128_to_str = [](u128 v) -> std::string {
        if (v == 0) {
            return "0";
        }
        std::string s;
        while (v > 0) {
            s.push_back(static_cast<char>('0' + static_cast<int>(v % 10)));
            v /= 10;
        }
        std::reverse(s.begin(), s.end());
        return s;
    };
    CHECK(u128_to_str(ckpt_1k) == "82525966399670733906655455791495692710");
    CHECK(u128_to_str(ckpt_10k) == "57135316457991262382659174338295916700");
    CHECK(u128_to_str(ckpt_100k) == "44258972126375876700340067056236481611");
    CHECK(diag.price_clamps == 773139ULL);
    CHECK(diag.clamp_writebacks == 597385ULL);
    CHECK(diag.neg_payments == 107722ULL);
    std::printf("  OW2 1.6M-bar ckpt_1k=");
    print_u128_dec(ckpt_1k);
    std::printf(" ckpt_10k=");
    print_u128_dec(ckpt_10k);
    std::printf(" ckpt_100k=");
    print_u128_dec(ckpt_100k);
    std::printf(" (clamps=%llu writebacks=%llu neg_pay=%llu max_bits=%u)\n",
                static_cast<unsigned long long>(diag.price_clamps),
                static_cast<unsigned long long>(diag.clamp_writebacks),
                static_cast<unsigned long long>(diag.neg_payments), diag.max_u256_bits_seen);

    // Part B: Verify SINGLE decay inside v15_step_world_v3_wave4 (jt decays by gamma, NOT gamma^2!)
    V15AssetStateV3 a = make_asset(101LL, V15_MARKET_US_EQ, QTY(1000LL), PX(100LL));
    a.ow_trans_q32 = static_cast<int64_t>(100ULL * Q32_ONE);
    V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);  // zero trade -> pure decay!
    V15AccountStateV3 acc = make_account(USD(1'000'000LL), V15_MARGIN_REG_T, 2U,
                                         V15_OW_IMPACT_GATHERAL_Q64_OW2);
    V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
    cfg.rho_ow_step_q32 = static_cast<uint64_t>(Q32_ONE / 2ULL);  // gamma = exp(-0.5)
    V15AssetStateV3 nxt_a{};
    V15AccountStateV3 nxt_acc{};
    V15AccountExtV3 nxt_ext{};
    V15TradeOutputV3 tr{};
    V15AccountWave4Ext nxt_w4{};
    const int32_t st1 = v15_step_world_v3_wave4(
        &cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &nxt_a, &nxt_acc, &nxt_ext, &tr, nullptr,
        nullptr, nullptr, nullptr, nullptr, &nxt_w4);
    CHECK(st1 == V15_SIM_OK);
    const uint64_t gamma = exp_neg_q32(cfg.rho_ow_step_q32);
    const int64_t expected_jt =
        static_cast<int64_t>((static_cast<i128>(a.ow_trans_q32) * static_cast<i128>(gamma)) /
                             static_cast<i128>(Q32_ONE));
    CHECK(nxt_a.ow_trans_q32 == expected_jt);  // Exactly 1x decay, NEVER gamma^2!

    // Also test single decay WITH non-zero trade!
    b.target_delta_qty_micro = QTY(500LL);
    int64_t ref_jp = a.ow_perm_q32;
    int64_t ref_jt = a.ow_trans_q32;
    int64_t ref_px = 0LL;
    i128 ref_work = 0;
    CHECK(ow2_step_bar_standalone_checked(ref_jp, ref_jt, b.open_px_i64, b.adv_micro,
                                          static_cast<uint64_t>(b.sigma_q32),
                                          cfg.ow_lambda_perm_q32, cfg.ow_lambda_trans_q32,
                                          b.target_delta_qty_micro, gamma, 1LL, M, ref_px,
                                          ref_work, nullptr) == V15_SIM_OK);
    const int32_t st2 = v15_step_world_v3_wave4(
        &cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &nxt_a, &nxt_acc, &nxt_ext, &tr, nullptr,
        nullptr, nullptr, nullptr, nullptr, &nxt_w4);
    CHECK(st2 == V15_SIM_OK);
    CHECK(nxt_a.ow_perm_q32 == ref_jp);
    CHECK(nxt_a.ow_trans_q32 == ref_jt);
    CHECK(tr.exec_px_i64 == ref_px);
    CHECK(nxt_acc.realized_impact_femto.to_i128() == ref_work);

    // Verify exact Gatheral stored energy E_OW2_USD = floor(F * jt^2 / 2^65)
    V15I128Wire e_t{};
    V15I128Wire e_all{};
    CHECK(v15_wave4_ow2_energy_femto(1U, &nxt_a, &e_t, &e_all) == V15_SIM_OK);
    CHECK(e_t.to_i128() == nxt_w4.ow2_energy_trans_femto.to_i128());
    CHECK(e_all.to_i128() == nxt_w4.ow2_energy_total_femto.to_i128());
    CHECK(e_t.to_i128() > 0);
    CHECK(e_all.to_i128() >= e_t.to_i128());

    // Verify pre-trade overhang formula
    double ov_f64 = -1.0;
    CHECK(v15_wave4_ow2_pretrade_overhang(nxt_a.ow_perm_q32, nxt_a.ow_trans_q32, PX(100LL),
                                          b.adv_micro, static_cast<uint64_t>(b.sigma_q32),
                                          cfg.ow_lambda_perm_q32, cfg.ow_lambda_trans_q32, gamma,
                                          &ov_f64) == V15_SIM_OK);
    CHECK(std::isfinite(ov_f64) && ov_f64 > 0.0);

    // Part C: Step-0 provenance veto (entering OW2 with nonzero OW state from mode 0 must FAIL!)
    V15AccountStateV3 acc_m0 = make_account(USD(1'000'000LL), V15_MARGIN_REG_T, 2U, 0U);
    const int32_t st_veto = v15_step_world_v3_wave4(
        &cfg, &a, &b, nullptr, &acc_m0, nullptr, nullptr, &nxt_a, &nxt_acc, &nxt_ext, &tr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(st_veto == V15_SIM_INVALID_ARGUMENT);

    // Mid-episode mode switch veto (committed OW2 -> mode 0 must FAIL!)
    V15StepConfigV3 cfg_m0 = cfg;
    cfg_m0.ow_impact_mode = 0U;
    cfg_m0.decision_ts_ns = nxt_acc.last_committed_avail_ts_ns + 1000LL;
    cfg_m0.open_ts_ns = cfg_m0.decision_ts_ns + 1000LL;
    cfg_m0.close_ts_ns = cfg_m0.open_ts_ns + 1000LL;
    V15AssetStateV3 nxt_a2{};
    V15AccountStateV3 nxt_acc2{};
    const int32_t st_mid_veto = v15_step_world_v3_wave4(
        &cfg_m0, &nxt_a, &b, nullptr, &nxt_acc, &nxt_ext, nullptr, &nxt_a2, &nxt_acc2, &nxt_ext,
        &tr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    CHECK(st_mid_veto == V15_SIM_INVALID_ARGUMENT);

    // Part D: 0-bit legacy mode 0 & mode 1 delegation parity vs frozen v15_step_world_v3_ex!
    for (uint8_t legacy_mode : {uint8_t{0U}, uint8_t{1U}}) {
        V15AssetStateV3 la = make_asset(7LL, V15_MARKET_US_EQ, QTY(100LL), PX(50LL));
        V15BarInputV3 lb = make_bar(PX(50LL), PX(50LL), PX(52LL), QTY(40LL));
        V15AccountStateV3 lacc = make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, legacy_mode);
        V15StepConfigV3 lcfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, legacy_mode);
        V15AssetStateV3 a_ref{};
        V15AccountStateV3 acc_ref{};
        V15AccountExtV3 ext_ref{};
        V15TradeOutputV3 tr_ref{};
        V15AssetStateV3 a_w4{};
        V15AccountStateV3 acc_w4{};
        V15AccountExtV3 ext_w4{};
        V15TradeOutputV3 tr_w4{};
        CHECK(v15_step_world_v3_ex(&lcfg, &la, &lb, nullptr, &lacc, nullptr, nullptr, &a_ref,
                                   &acc_ref, &ext_ref, &tr_ref) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&lcfg, &la, &lb, nullptr, &lacc, nullptr, nullptr, &a_w4,
                                      &acc_w4, &ext_w4, &tr_w4, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(std::memcmp(&a_ref, &a_w4, sizeof(a_ref)) == 0);
        CHECK(std::memcmp(&acc_ref, &acc_w4, sizeof(acc_ref)) == 0);
        CHECK(std::memcmp(&ext_ref, &ext_w4, sizeof(ext_ref)) == 0);
        CHECK(std::memcmp(&tr_ref, &tr_w4, sizeof(tr_ref)) == 0);
    }

    std::printf("[PASS] test_lock1_ow2_1600k_and_guards\n");
}

// ---------------------------------------------------------------------------
// Test 3: Lock 2 P27 806-Grid Closed-Cycle Zero-Arb + 3/2 Telescoping
// ---------------------------------------------------------------------------
void test_lock2_p27_and_telescoping() {
    // Part A: SIM-REAL-04b (P27) — 806-grid Buy +Q then Sell -Q with L2 + OW2 + half-spread!
    const int64_t q_grid[13] = {1LL,        2LL,        3LL,        7LL,        13LL,
                                97LL,       500LL,      1001LL,     5000LL,     12'345LL,
                                100'000LL,  999'999LL,  5'000'000LL};
    const int64_t hs_grid[2] = {0LL, 500'000LL};  // 0 bps & 5 bps half-spread
    const int64_t px_grid[31] = {
        PX(1LL) + 1LL,   PX(1LL) + 3LL,   PX(2LL) + 7LL,    PX(5LL) + 11LL,   PX(10LL) + 13LL,
        PX(17LL) + 19LL, PX(23LL) + 29LL, PX(31LL) + 37LL,  PX(41LL) + 43LL,  PX(53LL) + 59LL,
        PX(67LL) + 71LL, PX(79LL) + 83LL, PX(97LL) + 101LL, PX(100LL) + 3LL,  PX(127LL) + 5LL,
        PX(151LL) + 7LL, PX(199LL) + 11LL, PX(251LL) + 13LL, PX(311LL) + 17LL, PX(401LL) + 19LL,
        PX(503LL) + 23LL, PX(601LL) + 29LL, PX(701LL) + 31LL, PX(809LL) + 37LL, PX(907LL) + 41LL,
        PX(1009LL) + 3LL, PX(1511LL) + 7LL, PX(2003LL) + 11LL, PX(5003LL) + 13LL,
        PX(10007LL) + 17LL, PX(25013LL) + 19LL};
    int grid_count = 0;
    for (int qi = 0; qi < 13; ++qi) {
        for (int hi = 0; hi < 2; ++hi) {
            for (int pi = 0; pi < 31; ++pi) {
                const int64_t q = q_grid[qi];
                const int64_t p0 = px_grid[pi];
                V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, p0);
                V15AccountStateV3 acc = make_account(USD(1'000'000'000LL), V15_MARGIN_REG_T, 2U,
                                                     V15_OW_IMPACT_GATHERAL_Q64_OW2);
                V15AccountExtV3 ext{};
                V15AccountWave4Ext w4{};
                V15FlatBookL2 bk{};
                std::memset(&bk, 0, sizeof(bk));
                // Asymmetric L2 book levels around p0 (strictly bid <= p0 <= ask)
                bk.ask_px_i64[0] = p0;
                bk.ask_qty_i64[0] = q / 3LL + 1LL;
                bk.ask_px_i64[1] = p0 + 7LL;
                bk.ask_qty_i64[1] = q / 3LL + 1LL;
                bk.bid_px_i64[0] = p0;
                bk.bid_qty_i64[0] = q / 3LL + 1LL;
                bk.bid_px_i64[1] = (p0 > 7LL) ? (p0 - 7LL) : 1LL;
                bk.bid_qty_i64[1] = q / 3LL + 1LL;

                V15BarInputV3 b1 = make_bar(p0, p0, p0, q);
                b1.has_book_l2 = 1U;
                V15BarInputV3Ex b1_ex{};
                b1_ex.base = b1;
                b1_ex.half_spread_ppb = hs_grid[hi];
                b1_ex.session_id = 1LL;

                V15StepConfigV3 cfg1 =
                    make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
                cfg1.rho_ow_step_q32 = 0ULL;  // gamma=1
                V15StepConfigV3Ex cfg1_ex{};
                cfg1_ex.base = cfg1;
                cfg1_ex.wave4_flags = W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ;

                V15AssetStateV3 a1{};
                V15AssetStateV3Ex a1_ex{};
                V15AccountStateV3 acc1{};
                V15AccountExtV3 ext1{};
                V15AccountWave4Ext w4_1{};
                V15TradeOutputV3 tr1{};

                CHECK(v15_step_world_v3_wave4(&cfg1, &a, &b1, nullptr, &acc, &ext, &bk, &a1, &acc1,
                                              &ext1, &tr1, &cfg1_ex, nullptr, &b1_ex, &w4, &a1_ex,
                                              &w4_1) == V15_SIM_OK);

                // Immediately unwind Sell -q at same open price p0
                V15BarInputV3 b2 = make_bar(p0, p0, p0, -q);
                b2.has_book_l2 = 1U;
                V15BarInputV3Ex b2_ex = b1_ex;
                b2_ex.base = b2;
                b2_ex.session_id = 2LL;
                V15StepConfigV3 cfg2 =
                    make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1LL);
                cfg2.rho_ow_step_q32 = 0ULL;
                V15StepConfigV3Ex cfg2_ex = cfg1_ex;
                cfg2_ex.base = cfg2;

                V15AssetStateV3 a2{};
                V15AssetStateV3Ex a2_ex{};
                V15AccountStateV3 acc2{};
                V15AccountExtV3 ext2{};
                V15AccountWave4Ext w4_2{};
                V15TradeOutputV3 tr2{};
                CHECK(v15_step_world_v3_wave4(&cfg2, &a1, &b2, nullptr, &acc1, &ext1, &bk, &a2,
                                              &acc2, &ext2, &tr2, &cfg2_ex, &a1_ex, &b2_ex, &w4_1,
                                              &a2_ex, &w4_2) == V15_SIM_OK);

                CHECK(a2.qty_micro == 0LL);
                // Zero VWAP-rounding arbitrage: ending cash MUST be <= starting cash!
                CHECK(acc2.cash_femto.to_i128() <= acc.cash_femto.to_i128());
                CHECK(acc2.nav_femto.to_i128() == acc2.cash_femto.to_i128());
                ++grid_count;
            }
        }
    }
    CHECK(grid_count == 806);

    // Part B: SIM-REAL-05b — Stage-2 Telescoping 3/2 Temporary Impact 0-Femto Split Invariance!
    const int64_t ref_px = PX(187LL) + 123'456'789LL;
    const int64_t r_ppb = 2'500'000LL;  // 25 bps
    const int64_t adv_m = QTY(2'500'000LL);
    const uint64_t total_q = static_cast<uint64_t>(QTY(125'000LL));

    i128 w_single = 0;
    CHECK(temp_impact_3_2_delta_work_femto_checked(ref_px, r_ppb, adv_m, 0ULL, total_q, w_single) ==
          V15_SIM_OK);
    CHECK(w_single > 0);

    // Split into 2, 5, and 13 uneven child orders and verify EXACT 0-femto telescoping sum!
    const std::vector<std::vector<uint64_t>> splits = {
        {total_q / 3ULL, total_q - (total_q / 3ULL)},
        {1ULL, 17ULL, total_q / 7ULL, total_q / 2ULL,
         total_q - 1ULL - 17ULL - (total_q / 7ULL) - (total_q / 2ULL)},
        {100ULL, 200ULL, 333ULL, 1'000ULL, 7'777ULL, 11'111ULL, 50'000ULL, 123'456ULL,
         1'000'000ULL, 5'000'000ULL, 12'345'678ULL, 25'000'000ULL,
         total_q - 100ULL - 200ULL - 333ULL - 1'000ULL - 7'777ULL - 11'111ULL - 50'000ULL -
             123'456ULL - 1'000'000ULL - 5'000'000ULL - 12'345'678ULL - 25'000'000ULL}};
    for (const auto &parts : splits) {
        uint64_t v_used = 0ULL;
        i128 sum_delta = 0;
        for (uint64_t qk : parts) {
            i128 d = 0;
            CHECK(temp_impact_3_2_delta_work_femto_checked(ref_px, r_ppb, adv_m, v_used, qk, d) ==
                  V15_SIM_OK);
            CHECK(d >= 0);
            sum_delta += d;
            v_used += qk;
        }
        CHECK(v_used == total_q);
        CHECK(sum_delta == w_single);  // EXACT 0-femto child-splitting invariance!
    }

    // Stress UInt512 overflow-free boundary (large price * large volume^3!)
    i128 w_huge = 0;
    CHECK(temp_impact_3_2_delta_work_femto_checked(PX(500'000LL), 10'000'000LL, QTY(1'000'000LL),
                                                   0ULL, static_cast<uint64_t>(QTY(50'000LL)),
                                                   w_huge) == V15_SIM_OK);
    CHECK(w_huge > 0);

    std::printf("[PASS] test_lock2_p27_and_telescoping (806/806 zero-arb, 0-femto 3/2 splits)\n");
}

// ---------------------------------------------------------------------------
// Test 4: Lock 3 P26 PM Exact S*=113 + B01 120-Permutations + N=15,000 Scale
// ---------------------------------------------------------------------------
void test_lock3_p26_b01_and_15k_scale() {
    // Part A: SIM-REAL-03b (P26) — L_0=100, S_0=0, E_0=12, d_B=-240, max_lev=20 => EXACT S* = 113!
    {
        std::array<V15AssetStateV3, 2> assets = {
            make_asset(10LL, V15_MARKET_US_EQ, 100LL, PX(1LL)),
            make_asset(20LL, V15_MARKET_US_EQ, 0LL, PX(1LL)),
        };
        assets[0].lot_size_micro = 1LL;
        assets[0].min_order_micro = 1LL;
        assets[1].lot_size_micro = 1LL;
        assets[1].min_order_micro = 1LL;
        std::array<V15BarInputV3, 2> bars = {
            make_bar(PX(1LL), PX(1LL), PX(1LL), 0LL),
            make_bar(PX(1LL), PX(1LL), PX(1LL), -240LL),
        };
        // Cash = -88 micro-dollars => E_0 = -88 + 100 = +12 (in PM deficit since 0.15*100 = 15 > 12!)
        V15AccountStateV3 acc = make_account(-static_cast<i128>(88LL) * PRICE_TICK_SCALE,
                                             V15_MARGIN_PORTFOLIO, 20U,
                                             V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(2U, V15_MARGIN_PORTFOLIO, 20U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = 0ULL;
        cfg.ow_lambda_perm_q32 = 0ULL;

        std::array<V15AssetStateV3, 2> nxt_a{};
        V15AccountStateV3 nxt_acc{};
        V15AccountExtV3 nxt_ext{};
        std::array<V15TradeOutputV3, 2> tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, assets.data(), bars.data(), nullptr, &acc, nullptr,
                                      nullptr, nxt_a.data(), &nxt_acc, &nxt_ext, tr.data(), nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        // Exact integer optimum: M(113) = 11.95 <= 12.00, M(114) = 12.10 > 12.00 => S* == 113!
        CHECK(tr[1].exec_qty_micro == -113LL);
        CHECK(nxt_a[1].qty_micro == -113LL);
        const int64_t marks[2] = {PX(1LL), PX(1LL)};
        CHECK(verify_0femto_conservation(2U, nxt_a.data(), marks, nxt_acc));
    }

    // Also verify intermediate max_lev=10 valley (L=300, S=0, E=40.5, d_B=-300 => valley at S=100!)
    {
        std::array<V15AssetStateV3, 2> assets = {
            make_asset(10LL, V15_MARKET_US_EQ, 300LL, PX(1LL)),
            make_asset(20LL, V15_MARKET_US_EQ, 0LL, PX(1LL)),
        };
        assets[0].lot_size_micro = 1LL;
        assets[1].lot_size_micro = 1LL;
        std::array<V15BarInputV3, 2> bars = {
            make_bar(PX(1LL), PX(1LL), PX(1LL), 0LL),
            make_bar(PX(1LL), PX(1LL), PX(1LL), -300LL),
        };
        // Cash = -259.5 => E_0 = +40.5 (M(0)=45 > 40.5, M(300)=60 > 40.5, M(100)=40 <= 40.5!)
        const i128 cash_v = -(static_cast<i128>(259LL) * PRICE_TICK_SCALE + 500'000'000LL);
        V15AccountStateV3 acc =
            make_account(cash_v, V15_MARGIN_PORTFOLIO, 10U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(2U, V15_MARGIN_PORTFOLIO, 10U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = 0ULL;
        cfg.ow_lambda_perm_q32 = 0ULL;
        std::array<V15AssetStateV3, 2> nxt_a{};
        V15AccountStateV3 nxt_acc{};
        V15AccountExtV3 nxt_ext{};
        std::array<V15TradeOutputV3, 2> tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, assets.data(), bars.data(), nullptr, &acc, nullptr,
                                      nullptr, nxt_a.data(), &nxt_acc, &nxt_ext, tr.data(), nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        // At S=105: lev_req = ceil(405/10) = 40.5 <= 40.5; at S=106: lev_req = 40.6 > 40.5!
        CHECK(tr[1].exec_qty_micro == -105LL);
    }

    // Part B: B01 120-Permutation 0-Bit SHA-256 Invariance (5 assets, 5! = 120 permutations!)
    {
        constexpr uint32_t N = 5U;
        std::array<V15AssetStateV3, N> base_a = {
            make_asset(501LL, V15_MARKET_US_EQ, QTY(200LL), PX(100LL)),
            make_asset(102LL, V15_MARKET_US_EQ, -QTY(50LL), PX(80LL)),
            make_asset(303LL, V15_MARKET_CRYPTO_24X7, QTY(10LL), PX(2000LL)),
            make_asset(204LL, V15_MARKET_US_EQ, 0LL, PX(50LL)),
            make_asset(405LL, V15_MARKET_CN_A, QTY(300LL), PX(20LL)),
        };
        std::array<V15BarInputV3, N> base_b = {
            make_bar(PX(100LL), PX(101LL), PX(103LL), QTY(500LL)),
            make_bar(PX(80LL), PX(79LL), PX(77LL), -QTY(600LL)),
            make_bar(PX(2000LL), PX(2010LL), PX(1980LL), QTY(30LL)),
            make_bar(PX(50LL), PX(51LL), PX(52LL), QTY(900LL)),
            make_bar(PX(20LL), PX(20LL), PX(21LL), -QTY(100LL)),
        };
        base_b[0].commission_ppb = 100'000LL;
        base_b[1].borrow_rate_ppb = 500'000LL;
        base_b[2].funding_rate_ppb = 200'000LL;

        V15AccountStateV3 base_acc = make_account(USD(40'000LL), V15_MARGIN_AUTO, 0U,
                                                  V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(N, V15_MARGIN_AUTO, 0U, V15_OW_IMPACT_GATHERAL_Q64_OW2);

        std::array<uint32_t, N> perm = {0U, 1U, 2U, 3U, 4U};
        uint8_t golden_digest[32] = {0};
        int perm_count = 0;
        do {
            std::array<V15AssetStateV3, N> pa{};
            std::array<V15BarInputV3, N> pb{};
            for (uint32_t i = 0U; i < N; ++i) {
                pa[i] = base_a[perm[i]];
                pb[i] = base_b[perm[i]];
            }
            std::array<V15AssetStateV3, N> na{};
            V15AccountStateV3 nacc{};
            V15AccountExtV3 next{};
            V15AccountWave4Ext nw4{};
            std::array<V15TradeOutputV3, N> ntr{};
            CHECK(v15_step_world_v3_wave4(&cfg, pa.data(), pb.data(), nullptr, &base_acc, nullptr,
                                          nullptr, na.data(), &nacc, &next, ntr.data(), nullptr,
                                          nullptr, nullptr, nullptr, nullptr, &nw4) == V15_SIM_OK);
            uint8_t digest[32] = {0};
            v15_wave4_sha256_state_digest(N, na.data(), &nacc, &next, ntr.data(), &nw4, nullptr,
                                          digest);
            if (perm_count == 0) {
                std::memcpy(golden_digest, digest, 32U);
            } else {
                CHECK(std::memcmp(golden_digest, digest, 32U) == 0);
            }
            ++perm_count;
        } while (std::next_permutation(perm.begin(), perm.end()));
        CHECK(perm_count == 120);
    }

    // Part C: N = 15,000 O(N log N) + SInt256 Large-Universe Scale & Liquidation Benchmark
    {
        constexpr uint32_t N = 15'000U;
        std::vector<V15AssetStateV3> a(N);
        std::vector<V15BarInputV3> b(N);
        for (uint32_t i = 0U; i < N; ++i) {
            const int64_t p0 = PX(100LL + static_cast<int64_t>(i % 50U));
            // Huge positions forcing close-of-bar maintenance liquidation on drop!
            a[i] = make_asset(static_cast<int64_t>(i) + 1LL, V15_MARKET_US_EQ, QTY(100LL), p0);
            const int64_t p_drop = (p0 * 58LL) / 100LL;  // -42% drop triggering maint call!
            b[i] = make_bar(p0, p0, p_drop, (i % 10U == 0U) ? QTY(5LL) : 0LL);
            b[i].max_part_qty_micro = QTY(25LL);
        }
        // Leveraged starting cash (~1.9x gross leverage -> 42% drop pushes below 25% maint!)
        i128 total_init_mtm = 0;
        for (uint32_t i = 0U; i < N; ++i) {
            total_init_mtm += mul_i64_to_i128(a[i].qty_micro, a[i].last_valid_mark_px_i64);
        }
        const i128 init_cash = -(total_init_mtm * 48) / 100;  // 52% equity
        V15AccountStateV3 acc =
            make_account(init_cash, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(N, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);

        std::vector<V15AssetStateV3> na(N);
        std::vector<V15TradeOutputV3> tr(N);
        V15AccountStateV3 nacc{};
        V15AccountExtV3 next{};

        const auto t0 = std::chrono::steady_clock::now();
        const int32_t st = v15_step_world_v3_wave4(
            &cfg, a.data(), b.data(), nullptr, &acc, nullptr, nullptr, na.data(), &nacc, &next,
            tr.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(st == V15_SIM_OK);
        CHECK(nacc.margin_call_active == 1U);
        std::vector<int64_t> close_marks(N);
        for (uint32_t i = 0U; i < N; ++i) {
            close_marks[i] = b[i].close_px_i64;
        }
        CHECK(verify_0femto_conservation(N, na.data(), close_marks.data(), nacc));
        std::printf("  N=15,000 forced-liq step elapsed=%.2f ms (margin_call=%u bankrupt=%u)\n", ms,
                    nacc.margin_call_active, nacc.is_bankrupt);
    }

    std::printf("[PASS] test_lock3_p26_b01_and_15k_scale\n");
}

// ---------------------------------------------------------------------------
// Test 5: Lock 4 Causal Mark, Zero Self-Mark, Shumway, Locate/Recall, SSR, 3-Rate, Liq, SoA
// ---------------------------------------------------------------------------
void test_lock4_realism_and_soa() {
    // 5A. Causal pre_mark_v: perturbing bar.close_px_i64 by +10^6 changes open trade by 0 bits!
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(50LL));
        V15BarInputV3 b_clean = make_bar(PX(50LL), PX(50LL), PX(55LL), QTY(50LL));
        V15BarInputV3 b_corrupt = b_clean;
        b_corrupt.close_px_i64 = PX(50'000'000LL);  // +1,000,000x future close!

        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);

        V15AssetStateV3 na1{}, na2{};
        V15AccountStateV3 nacc1{}, nacc2{};
        V15AccountExtV3 next1{}, next2{};
        V15TradeOutputV3 tr1{}, tr2{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_clean, nullptr, &acc, nullptr, nullptr, &na1,
                                      &nacc1, &next1, &tr1, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_corrupt, nullptr, &acc, nullptr, nullptr, &na2,
                                      &nacc2, &next2, &tr2, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(std::memcmp(&tr1, &tr2, sizeof(tr1)) == 0);  // 0-bit open-fill invariance!
        CHECK(na1.qty_micro == na2.qty_micro);
        CHECK(nacc1.cash_femto.to_i128() == nacc2.cash_femto.to_i128());
    }

    // 5B. Zero Self-Marking: when close_px_i64 == 0, exec_px MUST NOT overwrite last_market_mark!
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL));
        V15AssetStateV3Ex ax{};
        ax.base = a;
        ax.last_market_mark_px_i64 = PX(100LL);
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), 0LL, QTY(50'000LL));  // missing close!
        V15BarInputV3Ex bx{};
        bx.base = b;
        bx.session_id = 1LL;
        V15AccountStateV3 acc =
            make_account(USD(10'000'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3Ex cfg_ex{};
        cfg_ex.base = cfg;
        cfg_ex.wave4_flags = W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ;
        V15AssetStateV3 na{};
        V15AssetStateV3Ex nax{};
        V15AccountStateV3 nacc{};
        V15AccountExtV3 next{};
        V15TradeOutputV3 tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                      &next, &tr, &cfg_ex, &ax, &bx, nullptr, &nax,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr.exec_px_i64 > PX(100LL));  // Impacted upward!
        CHECK(na.last_valid_mark_px_i64 == PX(100LL));  // NEVER self-marked to exec_px!
        CHECK(nax.last_market_mark_px_i64 == PX(100LL));
        CHECK(na.mark_is_stale == 1U);
    }

    // 5C. Shumway Delisting Fallback Tiers (-30%, -55%, -100%)
    for (uint8_t tier : {W4_SHUMWAY_MINUS_30, W4_SHUMWAY_MINUS_55, W4_SHUMWAY_MINUS_100}) {
        V15AssetStateV3 a = make_asset(9LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL));
        V15AssetStateV3Ex ax{};
        ax.base = a;
        ax.last_market_mark_px_i64 = PX(100LL);
        V15BarInputV3 b = make_bar(PX(100LL), 0LL, 0LL, 0LL);
        b.bar_tradability_bits = TRAD_BIT_HALTED | TRAD_BIT_DELIST_TERMINAL;
        V15BarInputV3Ex bx{};
        bx.base = b;
        bx.delist_shumway_tier = tier;
        V15AccountStateV3 acc =
            make_account(USD(1'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3Ex cfg_ex{};
        cfg_ex.base = cfg;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                      nullptr, &tr, &cfg_ex, &ax, &bx, nullptr, nullptr,
                                      nullptr) == V15_SIM_OK);
        CHECK(na.delisted_permanently == 1U);
        CHECK(na.qty_micro == 0LL);
        const i128 expected_rec = (tier == W4_SHUMWAY_MINUS_30)
                                      ? USD(7'000LL)
                                      : ((tier == W4_SHUMWAY_MINUS_55) ? USD(4'500LL) : 0);
        CHECK(nacc.cash_femto.to_i128() == USD(1'000LL) + expected_rec);
        CHECK(nacc.nav_femto.to_i128() == nacc.cash_femto.to_i128());
    }

    // 5D. Locate Cap + Mandatory Recall Queue + Segregated Short Proceeds + 3-Rate Calendar Accrual
    {
        V15AssetStateV3 a = make_asset(55LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3Ex ax{};
        ax.base = a;
        ax.last_market_mark_px_i64 = PX(100LL);
        V15BarInputV3 b1 = make_bar(PX(100LL), PX(100LL), PX(100LL), -QTY(200LL));
        V15BarInputV3Ex b1x{};
        b1x.base = b1;
        b1x.locate_cap_micro = QTY(80LL);  // caps short open to -80!
        b1x.session_id = 10LL;
        b1x.phase_flags = W4_PHASE_AUCTION_OPEN;

        V15AccountStateV3 acc =
            make_account(USD(50'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg1 =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        cfg1.ow_lambda_trans_q32 = 0ULL;
        cfg1.ow_lambda_perm_q32 = 0ULL;
        V15StepConfigV3Ex cfg1x{};
        cfg1x.base = cfg1;
        cfg1x.credit_rate_ppb = 36'500'000LL;            // 3.65% -> 0.01%/day
        cfg1x.short_collateral_rate_ppb = 18'250'000LL;  // 1.825% -> 0.005%/day
        cfg1x.calendar_days_accrual = 3U;                // Friday -> Monday weekend!
        cfg1x.wave4_flags = W4_FLAG_SEGREGATED_SHORT_PROCEEDS | W4_FLAG_LOCATE_RECALL_QUEUE |
                            W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ;

        V15AssetStateV3 na1{};
        V15AssetStateV3Ex nax1{};
        V15AccountStateV3 nacc1{};
        V15AccountExtV3 next1{};
        V15AccountWave4Ext nw4_1{};
        V15TradeOutputV3 tr1{};
        CHECK(v15_step_world_v3_wave4(&cfg1, &a, &b1, nullptr, &acc, nullptr, nullptr, &na1, &nacc1,
                                      &next1, &tr1, &cfg1x, &ax, &b1x, nullptr, &nax1,
                                      &nw4_1) == V15_SIM_OK);
        CHECK(na1.qty_micro == -QTY(80LL));  // Locate cap enforced!
        CHECK(nw4_1.short_proceeds_femto.to_i128() == USD(8'000LL));
        // Free cash = 50,000; 3 days at 0.01%/day = $15.00; Short collateral = 8,000; 3 days at
        // 0.005%/day = $1.20 -> total earned = $16.20!
        const i128 exp_earned =
            USD(15LL) + (static_cast<i128>(120LL) * (FEMTO_SCALE / 100));  // $16.20 exact!
        CHECK(nw4_1.financing_net_femto.to_i128() == -exp_earned);
        CHECK(nacc1.cash_femto.to_i128() == USD(58'000LL) + exp_earned);
        CHECK((nw4_1.phase_receipt_bits & W4_PHASE_AUCTION_OPEN) != 0ULL);

        // Next bar: Mandatory short recall of 60 shares capped at 5% ADV = 40 -> 20 carried over!
        V15BarInputV3 b2 = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);
        b2.max_part_qty_micro = QTY(40LL);
        V15BarInputV3Ex b2x{};
        b2x.base = b2;
        b2x.recall_qty_micro = QTY(60LL);
        b2x.session_id = 11LL;
        V15StepConfigV3 cfg2 =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1LL);
        cfg2.ow_lambda_trans_q32 = 0ULL;
        cfg2.ow_lambda_perm_q32 = 0ULL;
        V15StepConfigV3Ex cfg2x = cfg1x;
        cfg2x.base = cfg2;
        cfg2x.calendar_days_accrual = 0U;

        V15AssetStateV3 na2{};
        V15AssetStateV3Ex nax2{};
        V15AccountStateV3 nacc2{};
        V15AccountExtV3 next2{};
        V15AccountWave4Ext nw4_2{};
        V15TradeOutputV3 tr2{};
        CHECK(v15_step_world_v3_wave4(&cfg2, &na1, &b2, nullptr, &nacc1, &next1, nullptr, &na2,
                                      &nacc2, &next2, &tr2, &cfg2x, &nax1, &b2x, &nw4_1, &nax2,
                                      &nw4_2) == V15_SIM_OK);
        CHECK(tr2.exec_qty_micro == QTY(40LL));
        CHECK(na2.qty_micro == -QTY(40LL));
        CHECK(nax2.recall_pending_micro == QTY(20LL));  // Carryover queued!
    }

    // 5E. Intraday SEC Rule 201 SSR via explicit low_px_i64 & ssr_until_session_id
    {
        V15AssetStateV3 a = make_asset(77LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3Ex ax{};
        ax.base = a;
        ax.last_market_mark_px_i64 = PX(100LL);
        ax.ssr_until_session_id = -1LL;
        // Session 1: open=100, close=98, intraday low=89 (<= 0.9 * 100 = 90) -> triggers SSR!
        V15BarInputV3 b1 = make_bar(PX(100LL), PX(100LL), PX(98LL), 0LL);
        V15BarInputV3Ex b1x{};
        b1x.base = b1;
        b1x.low_px_i64 = PX(89LL);
        b1x.session_id = 1LL;
        V15AccountStateV3 acc =
            make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg1 =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        V15StepConfigV3Ex cfg1x{};
        cfg1x.base = cfg1;

        V15AssetStateV3 na1{};
        V15AssetStateV3Ex nax1{};
        V15AccountStateV3 nacc1{};
        V15TradeOutputV3 tr1{};
        CHECK(v15_step_world_v3_wave4(&cfg1, &a, &b1, nullptr, &acc, nullptr, nullptr, &na1, &nacc1,
                                      nullptr, &tr1, &cfg1x, &ax, &b1x, nullptr, &nax1,
                                      nullptr) == V15_SIM_OK);
        CHECK(na1.ssr_countdown == 1U);
        CHECK(nax1.ssr_until_session_id == 2LL);

        // Session 2: downtick short attempt MUST BE BLOCKED!
        V15BarInputV3 b2 = make_bar(PX(98LL), PX(98LL), PX(98LL), -QTY(50LL));
        b2.uptick_flag = 0U;
        V15BarInputV3Ex b2x{};
        b2x.base = b2;
        b2x.low_px_i64 = PX(97LL);
        b2x.session_id = 2LL;
        V15StepConfigV3 cfg2 =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1LL);
        V15StepConfigV3Ex cfg2x{};
        cfg2x.base = cfg2;
        V15AssetStateV3 na2{};
        V15AssetStateV3Ex nax2{};
        V15AccountStateV3 nacc2{};
        V15TradeOutputV3 tr2{};
        CHECK(v15_step_world_v3_wave4(&cfg2, &na1, &b2, nullptr, &nacc1, nullptr, nullptr, &na2,
                                      &nacc2, nullptr, &tr2, &cfg2x, &nax1, &b2x, nullptr, &nax2,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr2.exec_qty_micro == 0LL);
        CHECK(tr2.reason == V15_EXEC_SSR_BLOCKED);
        CHECK(na2.ssr_countdown == 0U);
    }

    // 5F. Realistic Forced Liquidation (P15/P17): pays REAL OW2 + half-spread + respects 5% ADV!
    {
        V15AssetStateV3 a = make_asset(88LL, V15_MARKET_US_EQ, QTY(1'000LL), PX(100LL));
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(58LL), 0LL);  // -42% drop!
        b.max_part_qty_micro = QTY(250LL);  // 5% ADV cap -> max 250 shares liquidated on this bar!
        V15BarInputV3Ex bx{};
        bx.base = b;
        bx.half_spread_ppb = 2'000'000LL;  // 20 bps half-spread
        bx.session_id = 1LL;
        // Cash = -$48,000 => at close $58: MTM=$58,000, Equity=$10,000 < 25%*$58,000=$14,500!
        V15AccountStateV3 acc =
            make_account(-USD(48'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3Ex cfgx{};
        cfgx.base = cfg;
        cfgx.wave4_flags = W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ;

        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15AccountExtV3 next{};
        V15AccountWave4Ext nw4{};
        V15TradeOutputV3 tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                      &next, &tr, &cfgx, nullptr, &bx, nullptr, nullptr,
                                      &nw4) == V15_SIM_OK);
        CHECK(nacc.margin_call_active == 1U);
        CHECK(tr.reason == V15_EXEC_MARGIN_LIQUIDATION);
        CHECK(tr.exec_qty_micro == -QTY(250LL));  // Strictly capped by max_part_qty_micro!
        CHECK(tr.exec_px_i64 < PX(58LL));          // Paid REAL OW2 impact + half-spread!
        CHECK(nacc.realized_impact_femto.to_i128() > 0);
        CHECK(nw4.spread_cost_femto.to_i128() > 0);
        const int64_t cm = PX(58LL);
        CHECK(verify_0femto_conservation(1U, &na, &cm, nacc));
    }

    // 5G. Multi-Step SoA Runner exporting out_*_femto + deterministic SHA-256
    {
        constexpr uint32_t T = 6U;
        constexpr uint32_t N = 2U;
        std::array<V15AssetStateV3, N> init_a = {
            make_asset(1LL, V15_MARKET_US_EQ, QTY(50LL), PX(100LL)),
            make_asset(2LL, V15_MARKET_CRYPTO_24X7, -QTY(2LL), PX(1000LL)),
        };
        V15AccountStateV3 init_acc = make_account(USD(50'000LL), V15_MARGIN_AUTO, 0U,
                                                  V15_OW_IMPACT_GATHERAL_Q64_OW2);
        std::vector<V15StepConfigV3> cfgs(T);
        std::vector<V15StepConfigV3Ex> cfgs_ex(T);
        std::vector<V15BarInputV3> bars(T * N);
        std::vector<V15BarInputV3Ex> bars_ex(T * N);
        for (uint32_t t = 0U; t < T; ++t) {
            cfgs[t] = make_cfg(N, V15_MARGIN_AUTO, 0U, V15_OW_IMPACT_GATHERAL_Q64_OW2,
                               static_cast<int64_t>(t));
            cfgs_ex[t].base = cfgs[t];
            cfgs_ex[t].wave4_flags = W4_FLAG_TEMP_3_2_IMPACT | W4_FLAG_SEGREGATED_SHORT_PROCEEDS |
                                     W4_FLAG_3PIECE_PM_BISECTION | W4_FLAG_REALISTIC_FORCED_LIQ;
            cfgs_ex[t].calendar_days_accrual = 1U;
            cfgs_ex[t].credit_rate_ppb = 20'000'000LL;
            const int64_t p0 = PX(100LL + static_cast<int64_t>(t));
            const int64_t p1 = PX(1000LL - static_cast<int64_t>(t) * 10LL);
            bars[t * N + 0U] = make_bar(p0, p0, p0 + PX(1LL), (t % 2U == 0U) ? QTY(10LL) : -QTY(5LL));
            bars[t * N + 1U] = make_bar(p1, p1, p1 - PX(5LL), (t == 2U) ? QTY(1LL) : 0LL);
            bars[t * N + 1U].funding_rate_ppb = 100'000LL;
            bars_ex[t * N + 0U].base = bars[t * N + 0U];
            bars_ex[t * N + 0U].half_spread_ppb = 500'000LL;
            bars_ex[t * N + 0U].temp_impact_r_ppb = 1'000'000LL;
            bars_ex[t * N + 0U].session_id = static_cast<int64_t>(t) + 1LL;
            bars_ex[t * N + 1U].base = bars[t * N + 1U];
            bars_ex[t * N + 1U].half_spread_ppb = 300'000LL;
            bars_ex[t * N + 1U].temp_impact_r_ppb = 800'000LL;
            bars_ex[t * N + 1U].session_id = static_cast<int64_t>(t) + 1LL;
        }
        std::array<V15AssetStateV3, N> fa1{}, fa2{};
        V15AccountStateV3 facc1{}, facc2{};
        V15AccountWave4Ext fw4_1{}, fw4_2{};
        std::array<V15I128Wire, T> nav1{}, cash1{}, fees1{}, imp1{};
        uint8_t sha1[32] = {0}, sha2[32] = {0};

        CHECK(v15_rollout_v3_wave4_soa(
                  T, N, cfgs.data(), bars.data(), nullptr, init_a.data(), &init_acc, nullptr,
                  nullptr, cfgs_ex.data(), bars_ex.data(), nullptr, nullptr, fa1.data(), &facc1,
                  nullptr, nullptr, &fw4_1, nav1.data(), cash1.data(), fees1.data(), imp1.data(),
                  sha1) == V15_SIM_OK);
        CHECK(v15_rollout_v3_wave4_soa(
                  T, N, cfgs.data(), bars.data(), nullptr, init_a.data(), &init_acc, nullptr,
                  nullptr, cfgs_ex.data(), bars_ex.data(), nullptr, nullptr, fa2.data(), &facc2,
                  nullptr, nullptr, &fw4_2, nullptr, nullptr, nullptr, nullptr,
                  sha2) == V15_SIM_OK);
        CHECK(std::memcmp(sha1, sha2, 32U) == 0);
        CHECK(nav1[T - 1U].to_i128() == facc1.nav_femto.to_i128());
        CHECK(fw4_1.temp_impact_femto.to_i128() > 0);
        CHECK(fw4_1.spread_cost_femto.to_i128() > 0);
    }

    // 5H. Hostile Input Bounds Validation (market_id OOB, INT64_MIN, bits 12..15, bad tiers)
    {
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};

        // OOB market_id (0 and 4 and 255) MUST fail closed without OOB memory write!
        for (uint8_t bad_mk : {uint8_t{0U}, uint8_t{4U}, uint8_t{255U}}) {
            V15AssetStateV3 bad_a = make_asset(1LL, V15_MARKET_US_EQ, QTY(10LL), PX(100LL));
            bad_a.market_id = bad_mk;
            V15BarInputV3 ok_b = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);
            CHECK(v15_step_world_v3_wave4(&cfg, &bad_a, &ok_b, nullptr, &acc, nullptr, nullptr, &na,
                                          &nacc, nullptr, &tr, nullptr, nullptr, nullptr, nullptr,
                                          nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);
        }
        // INT64_MIN qty & upper tradability bits 0x1000 MUST fail closed!
        V15AssetStateV3 a_min = make_asset(1LL, V15_MARKET_US_EQ, std::numeric_limits<int64_t>::min(),
                                           PX(100LL));
        V15BarInputV3 ok_b = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);
        CHECK(v15_step_world_v3_wave4(&cfg, &a_min, &ok_b, nullptr, &acc, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);
        V15AssetStateV3 ok_a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15BarInputV3 bad_bits = ok_b;
        bad_bits.bar_tradability_bits = 0x1000U;
        CHECK(v15_step_world_v3_wave4(&cfg, &ok_a, &bad_bits, nullptr, &acc, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);
        // Segregated short proceeds MUST NOT fund cash-mode (CN) buy even when Equity > init_req!
        // A0=+200@$100 (+$20k), A1=-100@$100 (-$10k), cash=$10k, short_proceeds=$10k
        // => Equity=$20k (> Reg-T init $15k!), free_cash=$0 => CN buy blocked ONLY when segregated!
        std::array<V15AssetStateV3, 3> sp_a = {
            make_asset(1LL, V15_MARKET_US_EQ, QTY(200LL), PX(100LL)),
            make_asset(2LL, V15_MARKET_US_EQ, -QTY(100LL), PX(100LL)),
            make_asset(3LL, V15_MARKET_CN_A, 0LL, PX(100LL)),
        };
        std::array<V15BarInputV3, 3> sp_b = {
            make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL),
            make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL),
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(50LL)),  // Wants $5,000 cash buy!
        };
        V15AccountStateV3 sp_acc =
            make_account(USD(10'000LL), V15_MARGIN_AUTO, 0U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AccountWave4Ext sp_w4{};
        sp_w4.short_proceeds_femto = V15I128Wire::from_i128(USD(10'000LL));
        V15StepConfigV3 sp_cfg =
            make_cfg(3U, V15_MARGIN_AUTO, 0U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        sp_cfg.ow_lambda_trans_q32 = 0ULL;
        sp_cfg.ow_lambda_perm_q32 = 0ULL;
        V15StepConfigV3Ex sp_cfgx{};
        sp_cfgx.base = sp_cfg;
        sp_cfgx.wave4_flags = W4_FLAG_SEGREGATED_SHORT_PROCEEDS | W4_FLAG_3PIECE_PM_BISECTION;
        std::array<V15AssetStateV3, 3> sp_na{};
        std::array<V15TradeOutputV3, 3> sp_tr{};
        CHECK(v15_step_world_v3_wave4(&sp_cfg, sp_a.data(), sp_b.data(), nullptr, &sp_acc, nullptr,
                                      nullptr, sp_na.data(), &nacc, nullptr, sp_tr.data(), &sp_cfgx,
                                      nullptr, nullptr, &sp_w4, nullptr, nullptr) == V15_SIM_OK);
        CHECK(nacc.is_bankrupt == 0U);
        CHECK(sp_tr[2].exec_qty_micro == 0LL);  // Blocked! Cannot spend segregated short proceeds!
        CHECK(sp_tr[2].reason == V15_EXEC_INSUFFICIENT_BUYING_POWER);
        // Contrast: WITHOUT segregation flag, same $5k cash buy executes cleanly!
        sp_cfgx.wave4_flags = W4_FLAG_3PIECE_PM_BISECTION;
        CHECK(v15_step_world_v3_wave4(&sp_cfg, sp_a.data(), sp_b.data(), nullptr, &sp_acc, nullptr,
                                      nullptr, sp_na.data(), &nacc, nullptr, sp_tr.data(), &sp_cfgx,
                                      nullptr, nullptr, &sp_w4, nullptr, nullptr) == V15_SIM_OK);
        CHECK(sp_tr[2].exec_qty_micro == QTY(50LL));
    }

    std::printf("[PASS] test_lock4_realism_and_soa\n");
}

// ---------------------------------------------------------------------------
// Test 6: Round-2 Neon (#1024) + Carbon (#1029) P0 Closures & C04/C05/C07/C08 Kills
// ---------------------------------------------------------------------------
void test_round2_neon_and_carbon_p0_closures() {
    // 6A. C04 Kill: Exact 0-impact 0-spread asymmetric L2 tranche cost (NOT qty * exec_px!)
    {
        const int64_t p0 = PX(100LL);
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, p0);
        V15FlatBookL2 bk{};
        std::memset(&bk, 0, sizeof(bk));
        bk.ask_px_i64[0] = p0;
        bk.ask_qty_i64[0] = 3LL;
        bk.ask_px_i64[1] = p0 + 7LL;
        bk.ask_qty_i64[1] = 2LL;
        // Exact tranche sum = 3*p0 + 2*(p0 + 7) = 5*p0 + 14; VWAP RNE = p0 + 3 => 5*VWAP = 5*p0 + 15!
        V15BarInputV3 b = make_bar(p0, p0, p0, 5LL);
        b.has_book_l2 = 1U;
        V15AccountStateV3 acc =
            make_account(USD(1'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = 0ULL;
        cfg.ow_lambda_perm_q32 = 0ULL;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, &bk, &na, &nacc,
                                      nullptr, &tr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr) == V15_SIM_OK);
        const i128 exact_tranche = static_cast<i128>(5LL) * p0 + 14;
        CHECK(tr.notional_femto.to_i128() == exact_tranche);
        CHECK(tr.exec_px_i64 == p0 + 3LL);  // RNE(14 / 5) == 3
        CHECK(nacc.cash_femto.to_i128() == USD(1'000LL) - exact_tranche);  // Kills C04!
    }

    // 6B. C05 Kill: Exact 3/2 ceiling inequality (w^2 * den >= num AND (w-1)^2 * den < num!)
    {
        const int64_t ref_px = PX(100LL) + 13LL;
        const int64_t r_ppb = 1'234'567LL;
        const int64_t adv_m = QTY(1'000'000LL);
        const uint64_t q_u = 777'777ULL;
        i128 w = 0;
        CHECK(temp_impact_3_2_cum_work_femto_checked(ref_px, r_ppb, adv_m, q_u, w) == V15_SIM_OK);
        CHECK(w > 1);
        // Verify exact ceiling via UInt256 check on scaled small exact case:
        // ref_px=10, r_ppb=1e9, adv=100, v=3 => num = 10^2 * 10^18 * 27, den = 100 * 10^18
        // => num / den = 27 => ceil(sqrt(27)) = 6 (whereas floor(sqrt(27)) = 5!)
        i128 w_27 = 0;
        CHECK(temp_impact_3_2_cum_work_femto_checked(10LL, PRICE_TICK_SCALE, 100LL, 3ULL, w_27) ==
              V15_SIM_OK);
        CHECK(w_27 == 6);  // Kills C05 (floor gives 5)!
    }

    // 6C. C07 Kill: B01 canonical asset_uid order strictly decides 1-lot remainder top-up!
    {
        // Two assets with lot=100 shares @ $100 ($10,000/lot), cash=$10,000 CASH mode:
        // Only ONE lot can be bought; uid=10 MUST win in BOTH [10,20] and [20,10] orderings!
        V15AssetStateV3 a10 = make_asset(10LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3 a20 = make_asset(20LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        a10.lot_size_micro = QTY(100LL);
        a20.lot_size_micro = QTY(100LL);
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(100LL));
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(2U, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = 0ULL;
        cfg.ow_lambda_perm_q32 = 0ULL;

        std::array<V15AssetStateV3, 2> in1 = {a10, a20}, in2 = {a20, a10};
        std::array<V15BarInputV3, 2> bs = {b, b};
        std::array<V15AssetStateV3, 2> na1{}, na2{};
        V15AccountStateV3 nacc1{}, nacc2{};
        std::array<V15TradeOutputV3, 2> tr1{}, tr2{};
        CHECK(v15_step_world_v3_wave4(&cfg, in1.data(), bs.data(), nullptr, &acc, nullptr, nullptr,
                                      na1.data(), &nacc1, nullptr, tr1.data(), nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg, in2.data(), bs.data(), nullptr, &acc, nullptr, nullptr,
                                      na2.data(), &nacc2, nullptr, tr2.data(), nullptr, nullptr,
                                      nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(na1[0].qty_micro == QTY(100LL) && na1[1].qty_micro == 0LL);  // uid 10 won!
        CHECK(na2[0].qty_micro == 0LL && na2[1].qty_micro == QTY(100LL));  // uid 10 still won!
    }

    // 6D. C08 Kill: Margin-constrained causal pre_mark_v MUST ignore future bar.close_px_i64!
    {
        // Hold +100@$50 (open=$50), cash=-$2,500 => E_open=$2,500 => Reg-T max gross=$5,000 => 0
        // extra shares buyable! If pre_mark_v leaked close=$50M, E would jump & buy +100!
        // If pre_mark_v leaked close=$1, account would go bankrupt!
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(50LL));
        V15BarInputV3 b_hi = make_bar(PX(50LL), PX(50LL), PX(50'000'000LL), QTY(100LL));
        V15BarInputV3 b_lo = make_bar(PX(50LL), PX(50LL), PX(1LL), QTY(100LL));
        V15BarInputV3 b_flat = make_bar(PX(50LL), PX(50LL), PX(50LL), QTY(100LL));
        V15AccountStateV3 acc =
            make_account(-USD(2'500LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = 0ULL;
        cfg.ow_lambda_perm_q32 = 0ULL;
        V15AssetStateV3 na_f{}, na_h{}, na_l{};
        V15AccountStateV3 nacc_f{}, nacc_h{}, nacc_l{};
        V15TradeOutputV3 tr_f{}, tr_h{}, tr_l{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_flat, nullptr, &acc, nullptr, nullptr, &na_f,
                                      &nacc_f, nullptr, &tr_f, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_hi, nullptr, &acc, nullptr, nullptr, &na_h,
                                      &nacc_h, nullptr, &tr_h, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_lo, nullptr, &acc, nullptr, nullptr, &na_l,
                                      &nacc_l, nullptr, &tr_l, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr_f.exec_qty_micro == 0LL);
        CHECK(tr_h.exec_qty_micro == 0LL);  // Kills C08 (close=$50M did NOT unlock buy!)
        CHECK(tr_l.reason != V15_EXEC_BANKRUPT_HALT);  // close=$1 did NOT cause pre-step ruin!
    }

    // 6E. P0-01 Kill: mode=0/1 delegation works EVEN with non-null next_w4_ext; Stage-2 mode!=2 fails closed
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL));
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(500LL));
        V15AccountStateV3 acc0 = make_account(USD(1'000'000LL), V15_MARGIN_REG_T, 2U, 0U);
        V15StepConfigV3 cfg0 = make_cfg(1U, V15_MARGIN_REG_T, 2U, 0U);
        V15AssetStateV3 a_ref{}, a_w4{};
        V15AccountStateV3 acc_ref{}, acc_w4{};
        V15AccountExtV3 ext_ref{}, ext_w4{};
        V15TradeOutputV3 tr_ref{}, tr_w4{};
        V15AccountWave4Ext nw4{};
        CHECK(v15_step_world_v3_ex(&cfg0, &a, &b, nullptr, &acc0, nullptr, nullptr, &a_ref,
                                   &acc_ref, &ext_ref, &tr_ref) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg0, &a, &b, nullptr, &acc0, nullptr, nullptr, &a_w4,
                                      &acc_w4, &ext_w4, &tr_w4, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, &nw4) == V15_SIM_OK);
        CHECK(std::memcmp(&a_ref, &a_w4, sizeof(a_ref)) == 0);
        CHECK(std::memcmp(&acc_ref, &acc_w4, sizeof(acc_ref)) == 0);
        CHECK(std::memcmp(&ext_ref, &ext_w4, sizeof(ext_ref)) == 0);
        CHECK(std::memcmp(&tr_ref, &tr_w4, sizeof(tr_ref)) == 0);
        CHECK(a_w4.ow_trans_q32 == a_ref.ow_trans_q32);

        // mode=1 (LINEAR_GATHERAL) ALSO delegates 0-bit identically even with non-null next_w4_ext!
        V15StepConfigV3 cfg1 = make_cfg(1U, V15_MARGIN_REG_T, 2U, 1U);
        V15AccountStateV3 acc1 = make_account(USD(1'000'000LL), V15_MARGIN_REG_T, 2U, 1U);
        CHECK(v15_step_world_v3_ex(&cfg1, &a, &b, nullptr, &acc1, nullptr, nullptr, &a_ref,
                                   &acc_ref, &ext_ref, &tr_ref) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg1, &a, &b, nullptr, &acc1, nullptr, nullptr, &a_w4,
                                      &acc_w4, &ext_w4, &tr_w4, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, &nw4) == V15_SIM_OK);
        CHECK(std::memcmp(&a_ref, &a_w4, sizeof(a_ref)) == 0);
        CHECK(std::memcmp(&acc_ref, &acc_w4, sizeof(acc_ref)) == 0);
        CHECK(std::memcmp(&tr_ref, &tr_w4, sizeof(tr_ref)) == 0);

        // Stage-2 cfg_ex with mode=1 MUST fail closed!
        V15StepConfigV3Ex cfg1x{};
        cfg1x.base = cfg1;
        CHECK(v15_step_world_v3_wave4(&cfg1, &a, &b, nullptr, &acc1, nullptr, nullptr, &a_w4,
                                      &acc_w4, &ext_w4, &tr_w4, &cfg1x, nullptr, nullptr, nullptr,
                                      nullptr, &nw4) == V15_SIM_INVALID_ARGUMENT);
    }

    // 6F. P0-02 & P0-06 Kill: Sign-crossing single-order OW2 (no 25% discount!), recall dedup &
    //     lot-alignment, combined daily POV <= 5%, Phase C CN limit-down, & -1 zero-POV freeze!
    {
        // Sign-crossing: +100 -> -100 (delta = -200) MUST pay identical OW2 work as 0 -> -200!
        V15AssetStateV3 a_cross = make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL));
        V15AssetStateV3 a_flat = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15BarInputV3 b_s200 = make_bar(PX(100LL), PX(100LL), PX(100LL), -QTY(200LL));
        V15AccountStateV3 acc =
            make_account(USD(500'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AssetStateV3 na_c{}, na_f{};
        V15AccountStateV3 nacc_c{}, nacc_f{};
        V15TradeOutputV3 tr_c{}, tr_f{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a_cross, &b_s200, nullptr, &acc, nullptr, nullptr,
                                      &na_c, &nacc_c, nullptr, &tr_c, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4(&cfg, &a_flat, &b_s200, nullptr, &acc, nullptr, nullptr, &na_f,
                                      &nacc_f, nullptr, &tr_f, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(nacc_c.realized_impact_femto.to_i128() == nacc_f.realized_impact_femto.to_i128());
        CHECK(na_c.ow_trans_q32 == na_f.ow_trans_q32);
        CHECK(tr_c.exec_px_i64 == tr_f.exec_px_i64);

        // Recall + positive cover intent dedup: short -100, recall=60, target=+100 => final qty=0!
        V15AssetStateV3 a_rec = make_asset(2LL, V15_MARKET_US_EQ, -QTY(100LL), PX(100LL));
        a_rec.lot_size_micro = QTY(10LL);
        V15BarInputV3 b_rec = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(100LL));
        V15BarInputV3Ex b_recx{};
        b_recx.base = b_rec;
        b_recx.recall_qty_micro = QTY(60LL);
        b_recx.session_id = 1LL;
        V15StepConfigV3Ex cfg_recx{};
        cfg_recx.base = cfg;
        cfg_recx.wave4_flags = W4_FLAG_LOCATE_RECALL_QUEUE | W4_FLAG_3PIECE_PM_BISECTION;
        V15AssetStateV3 na_r{};
        V15AccountStateV3 nacc_r{};
        V15TradeOutputV3 tr_r{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a_rec, &b_rec, nullptr, &acc, nullptr, nullptr, &na_r,
                                      &nacc_r, nullptr, &tr_r, &cfg_recx, nullptr, &b_recx, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(na_r.qty_micro == 0LL);  // No +60 long flip!
        CHECK(tr_r.exec_qty_micro == QTY(100LL));

        // Combined open + Phase C forced liquidation POV <= max_part_qty_micro (never 2x!)
        V15AssetStateV3 a_pov = make_asset(3LL, V15_MARKET_US_EQ, QTY(1'000LL), PX(100LL));
        V15BarInputV3 b_pov = make_bar(PX(100LL), PX(100LL), PX(52LL), -QTY(250LL));
        b_pov.max_part_qty_micro = QTY(250LL);  // Fully used at open -> Phase C gets 0!
        V15AccountStateV3 acc_pov =
            make_account(-USD(55'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        CHECK(v15_step_world_v3_wave4(&cfg, &a_pov, &b_pov, nullptr, &acc_pov, nullptr, nullptr,
                                      &na_r, &nacc_r, nullptr, &tr_r, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr_r.exec_qty_micro == -QTY(250LL));  // Strictly <= 1x POV!

        // Explicit -1 zero-POV sentinel freezes trading; < -1 fails closed!
        V15BarInputV3 b_z = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(50LL));
        b_z.max_part_qty_micro = V15_POV_CAP_ZERO_SENTINEL;
        CHECK(v15_step_world_v3_wave4(&cfg, &a_flat, &b_z, nullptr, &acc, nullptr, nullptr, &na_r,
                                      &nacc_r, nullptr, &tr_r, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr_r.exec_qty_micro == 0LL);
        b_z.max_part_qty_micro = -2LL;
        CHECK(v15_step_world_v3_wave4(&cfg, &a_flat, &b_z, nullptr, &acc, nullptr, nullptr, &na_r,
                                      &nacc_r, nullptr, &tr_r, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);

        // Phase C forced liq MUST respect SELL_EXEC == 0 (locked limit-down long cannot sell!)
        V15AssetStateV3 a_ld = make_asset(4LL, V15_MARKET_US_EQ, QTY(1'000LL), PX(100LL));
        V15BarInputV3 b_ld = make_bar(PX(100LL), PX(100LL), PX(58LL), 0LL);
        b_ld.bar_tradability_bits = TRAD_BIT_BUY_EXEC;  // SELL_EXEC == 0 (limit-down locked!)
        V15AccountStateV3 acc_ld =
            make_account(-USD(48'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        CHECK(v15_step_world_v3_wave4(&cfg, &a_ld, &b_ld, nullptr, &acc_ld, nullptr, nullptr, &na_r,
                                      &nacc_r, nullptr, &tr_r, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(nacc_r.margin_call_active == 1U);
        CHECK(tr_r.exec_qty_micro == 0LL);  // Locked limit-down NOT illegally sold!
    }

    // 6G. P0-03 & P0-04 & P0-05 Kills: Short delist releases short_proceeds, zero-init V3Ex no
    //     phantom SSR, Pass 1b PM OW2 impact cliff, uniform stale haircut, SHA-256 sensitivity,
    //     enforce_margin=0 survival, and transactional SoA rollback!
    {
        // Terminal short delisting releases short_proceeds_femto -> 0!
        V15AssetStateV3 a_sd = make_asset(1LL, V15_MARKET_US_EQ, -QTY(100LL), PX(100LL));
        V15BarInputV3 b_sd = make_bar(PX(100LL), 0LL, 0LL, 0LL);
        b_sd.bar_tradability_bits = TRAD_BIT_HALTED | TRAD_BIT_DELIST_TERMINAL;
        b_sd.delist_recovery_px_i64 = 0LL;
        V15AccountStateV3 acc_sd =
            make_account(USD(20'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AccountWave4Ext w4_in{}, w4_out{};
        w4_in.short_proceeds_femto = V15I128Wire::from_i128(USD(10'000LL));
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3Ex cfgx{};
        cfgx.base = cfg;
        cfgx.wave4_flags = W4_FLAG_SEGREGATED_SHORT_PROCEEDS | W4_FLAG_3PIECE_PM_BISECTION;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a_sd, &b_sd, nullptr, &acc_sd, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, &cfgx, nullptr, nullptr, &w4_in, nullptr,
                                      &w4_out) == V15_SIM_OK);
        CHECK(na.qty_micro == 0LL);
        CHECK(w4_out.short_proceeds_femto.to_i128() == 0);  // Released!

        // Negative prev short_proceeds_femto MUST fail closed!
        w4_in.short_proceeds_femto = V15I128Wire::from_i128(-USD(100LL));
        CHECK(v15_step_world_v3_wave4(&cfg, &a_sd, &b_sd, nullptr, &acc_sd, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, &cfgx, nullptr, nullptr, &w4_in, nullptr,
                                      &w4_out) == V15_SIM_INVALID_ARGUMENT);

        // Zero-initialized V15AssetStateV3Ex + session_id=0 MUST NOT trigger phantom SSR!
        V15AssetStateV3 a_z = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3Ex ax_z{};
        std::memset(&ax_z, 0, sizeof(ax_z));  // ssr_until_session_id == 0!
        ax_z.base = a_z;
        V15BarInputV3 b_z = make_bar(PX(100LL), PX(100LL), PX(100LL), -QTY(10LL));
        V15BarInputV3Ex bx_z{};
        std::memset(&bx_z, 0, sizeof(bx_z));  // session_id == 0!
        bx_z.base = b_z;
        bx_z.low_px_i64 = PX(99LL);
        CHECK(v15_step_world_v3_wave4(&cfg, &a_z, &b_z, nullptr, &acc_sd, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, nullptr, &ax_z, &bx_z, nullptr, nullptr,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr.exec_qty_micro == -QTY(10LL));  // No phantom SSR block!

        // Pass 1b PM OW2 impact-cliff backoff: L=100@$100, S=0, E=$1,400 < M(0)=$1,500, max_lev=20
        // With strong OW2 impact making -100 infeasible while -60 IS feasible -> fills >= 60!
        std::array<V15AssetStateV3, 2> pm_a = {
            make_asset(10LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL)),
            make_asset(20LL, V15_MARKET_US_EQ, 0LL, PX(100LL)),
        };
        std::array<V15BarInputV3, 2> pm_b = {
            make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL),
            make_bar(PX(100LL), PX(100LL), PX(100LL), -QTY(100LL)),
        };
        pm_b[1].adv_micro = QTY(200LL);
        pm_b[1].sigma_q32 = static_cast<int64_t>(Q32_ONE / 5ULL);  // 20% daily vol -> steep OW2!
        V15AccountStateV3 pm_acc = make_account(-USD(8'600LL), V15_MARGIN_PORTFOLIO, 20U,
                                                V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 pm_cfg =
            make_cfg(2U, V15_MARGIN_PORTFOLIO, 20U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        pm_cfg.ow_lambda_trans_q32 = static_cast<uint64_t>(Q32_ONE / 20ULL);
        pm_cfg.ow_lambda_perm_q32 = static_cast<uint64_t>((Q32_ONE * 4ULL) / 10ULL);
        std::array<V15AssetStateV3, 2> pm_na{};
        std::array<V15TradeOutputV3, 2> pm_tr{};
        CHECK(v15_step_world_v3_wave4(&pm_cfg, pm_a.data(), pm_b.data(), nullptr, &pm_acc, nullptr,
                                      nullptr, pm_na.data(), &nacc, nullptr, pm_tr.data(), nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(pm_tr[1].exec_qty_micro <= -QTY(60LL));  // Convex ternary+binary backoff cured cliff!
        CHECK(pm_tr[1].exec_qty_micro > -QTY(100LL));  // Full -100 was infeasible under OW2!
        CHECK(nacc.margin_call_active == 0U);

        // enforce_margin_and_bankruptcy == 0 survives negative cash cleanly!
        V15AccountStateV3 neg_acc =
            make_account(-USD(100LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 off_cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        off_cfg.enforce_margin_and_bankruptcy = 0U;
        V15BarInputV3 b_hold = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);
        CHECK(v15_step_world_v3_wave4(&off_cfg, &a_z, &b_hold, nullptr, &neg_acc, nullptr, nullptr,
                                      &na, &nacc, nullptr, &tr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_OK);
        CHECK(nacc.is_bankrupt == 0U);
        CHECK(nacc.cash_femto.to_i128() == -USD(100LL));

        // prev_account.margin_mode == 99 MUST fail closed!
        V15AccountStateV3 bad_acc = acc_sd;
        bad_acc.has_committed_avail_ts = 1U;
        bad_acc.margin_mode = 99U;
        CHECK(v15_step_world_v3_wave4(&cfg, &a_z, &b_hold, nullptr, &bad_acc, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);
    }

    // 6H. Round-3 Neon #1086 Kills (W4A-R2-NEON-P0-02 CN STAR min_order & P0-03 Stage-1 SoA Carry)
    {
        // CN STAR (lot=1 sh, min_order=200 sh) MUST NEVER fill < 200 sh under POV, Pass 2
        // bisection, or Pass 2 remainder top-up!
        V15AssetStateV3 star = make_asset(77LL, V15_MARKET_CN_A, 0LL, PX(100LL));
        star.lot_size_micro = QTY(1LL);
        star.min_order_micro = QTY(200LL);
        V15StepConfigV3 cn_cfg = make_cfg(1U, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cn_cfg.ow_lambda_trans_q32 = 0ULL;
        cn_cfg.ow_lambda_perm_q32 = 0ULL;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};

        // (a) POV cap 150 < 200 min_order => 0 executed!
        V15BarInputV3 b_pov150 = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(500LL));
        b_pov150.max_part_qty_micro = QTY(150LL);
        V15AccountStateV3 rich_acc =
            make_account(USD(100'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        CHECK(v15_step_world_v3_wave4(&cn_cfg, &star, &b_pov150, nullptr, &rich_acc, nullptr,
                                      nullptr, &na, &nacc, nullptr, &tr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr.exec_qty_micro == 0LL);
        CHECK(tr.reason == V15_EXEC_LOT_OR_MIN_REJECT);

        // (b) Pass 2 bisection with cash=$15,000 (affords 150 < 200) => 0 executed!
        V15BarInputV3 b_buy500 = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(500LL));
        V15AccountStateV3 acc_15k =
            make_account(USD(15'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        CHECK(v15_step_world_v3_wave4(&cn_cfg, &star, &b_buy500, nullptr, &acc_15k, nullptr,
                                      nullptr, &na, &nacc, nullptr, &tr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr.exec_qty_micro == 0LL);

        // (c) Pass 2 top-up with cash=$150 (affords 1 sh < 200) => 0 executed!
        V15AccountStateV3 acc_150 =
            make_account(USD(150LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        CHECK(v15_step_world_v3_wave4(&cn_cfg, &star, &b_buy500, nullptr, &acc_150, nullptr,
                                      nullptr, &na, &nacc, nullptr, &tr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(tr.exec_qty_micro == 0LL);

        // Stage-1 OW2 SoA rollout (init_assets_ex=nullptr) carries v_used_session_micro across
        // same-day bars: +10 sh then +20 sh (new_session_day=0) => final v_used == 30 sh!
        V15AssetStateV3 s_a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AccountStateV3 s_acc =
            make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        std::array<V15StepConfigV3, 2> s_cfgs = {
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0U),
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1U),
        };
        std::array<V15BarInputV3, 2> s_bars = {
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(10LL)),
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(20LL)),
        };
        s_bars[1].new_session_day = 0U;  // Same trading session!
        V15AssetStateV3 fa{};
        V15AccountStateV3 facc{};
        V15AssetStateV3Ex fax{};
        uint8_t sha[32]{};
        CHECK(v15_rollout_v3_wave4_soa(2U, 1U, s_cfgs.data(), s_bars.data(), nullptr, &s_a, &s_acc,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &fa,
                                       &facc, nullptr, &fax, nullptr, nullptr, nullptr, nullptr,
                                       nullptr, sha) == V15_SIM_OK);
        CHECK(fax.v_used_session_micro == QTY(30LL));
    }

    std::printf("[PASS] test_round2_neon_and_carbon_p0_closures\n");
}

void test_round4_codex_team5_turn03_9defect_closures() {
    // -----------------------------------------------------------------------
    // 7A. Defect #1: O(N^2) -> O(N) Partial-Buy Top-Up at N=15,000 (partial=1)!
    // Tests BOTH Astra's exact L109 benchmark (ow_lambda=0, vs 41,664.59 ms O(N^2)!)
    // AND full OW2-active partial-buy + top-up at N=15,000!
    // -----------------------------------------------------------------------
    {
        constexpr uint32_t N = 15'000U;
        std::vector<V15AssetStateV3> assets(N);
        std::vector<V15BarInputV3> bars(N);
        std::vector<V15AssetStateV3> out_a(N);
        std::vector<V15TradeOutputV3> out_tr(N);
        for (uint32_t i = 0U; i < N; ++i) {
            assets[i] = make_asset(static_cast<int64_t>(i + 1U), V15_MARKET_US_EQ, 0LL, PX(100LL));
            assets[i].lot_size_micro = QTY(1LL);
            bars[i] = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(10LL));
        }

        // (i) Exact Astra L109 benchmark (ow_lambda=0, partial=1, N=15,000 -> 5 sh/asset):
        V15StepConfigV3 cfg0 = make_cfg(N, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg0.ow_lambda_trans_q32 = 0ULL;
        cfg0.ow_lambda_perm_q32 = 0ULL;
        V15AccountStateV3 acc0 = make_account(USD(static_cast<int64_t>(N) * 500LL), V15_MARGIN_CASH,
                                              1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AccountStateV3 nacc0{};
        V15AccountExtV3 next_ext0{};
        const auto l0 = std::chrono::steady_clock::now();
        const int32_t st0 = v15_step_world_v3_wave4(
            &cfg0, assets.data(), bars.data(), nullptr, &acc0, nullptr, nullptr, out_a.data(),
            &nacc0, &next_ext0, out_tr.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr);
        const auto l1 = std::chrono::steady_clock::now();
        const double ms_l109 = std::chrono::duration<double, std::milli>(l1 - l0).count();
        std::printf("  [INFO] Round-4 L109 N=15,000 partial=1 (ow_lambda=0): %.2f ms\n", ms_l109);
        CHECK(st0 == V15_SIM_OK);
        for (uint32_t i = 0U; i < N; ++i) {
            CHECK(out_tr[i].exec_qty_micro == QTY(5LL));
        }

        // (ii) Full OW2-active partial-buy + 500 single-lot remainder top-ups at N=15,000:
        for (uint32_t i = 0U; i < N; ++i) {
            bars[i].target_delta_qty_micro = QTY(5LL);
        }
        V15StepConfigV3 cfg = make_cfg(N, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = Q32_ONE / 10ULL;
        cfg.ow_lambda_perm_q32 = Q32_ONE / 20ULL;
        V15AccountStateV3 acc =
            make_account(USD(3'050'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AccountStateV3 nacc{};
        V15AccountExtV3 next_ext{};
        const auto t0 = std::chrono::steady_clock::now();
        const int32_t st = v15_step_world_v3_wave4(
            &cfg, assets.data(), bars.data(), nullptr, &acc, nullptr, nullptr, out_a.data(), &nacc,
            &next_ext, out_tr.data(), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("  [INFO] Round-4 OW2-active N=15,000 partial=1 top-up: %.2f ms\n", ms);
        CHECK(st == V15_SIM_OK);
        CHECK(nacc.is_bankrupt == 0U);
        CHECK(nacc.cash_femto.to_i128() >= 0);
        int64_t n_three = 0LL;
        int64_t n_two = 0LL;
        for (uint32_t i = 0U; i < N; ++i) {
            if (out_tr[i].exec_qty_micro == QTY(3LL)) {
                ++n_three;
            } else if (out_tr[i].exec_qty_micro == QTY(2LL)) {
                ++n_two;
            }
        }
        CHECK(n_three > 0LL && n_two > 0LL);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
        CHECK(ms_l109 < 200.0);
        CHECK(ms < 200.0);
#endif
    }

    // -----------------------------------------------------------------------
    // 7B. Defect #2: Mandatory Recall Preservation Against Same-Bar Sell/Short
    // -----------------------------------------------------------------------
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(-50LL), PX(100LL));
        a.lot_size_micro = QTY(1LL);
        V15AccountStateV3 acc =
            make_account(USD(20'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        acc.nav_femto = V15I128Wire::from_i128(USD(15'000LL));
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3Ex cex{};
        cex.base = cfg;
        cex.wave4_flags = 28U;  // W4_FLAG_3PIECE_PM | W4_FLAG_LOCATE_RECALL | W4_FLAG_REALISTIC_LIQ

        for (int64_t user_sell : {QTY(-25LL), QTY(-35LL)}) {
            V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), user_sell);
            V15BarInputV3Ex bex{};
            bex.base = b;
            bex.session_id = 1LL;
            bex.recall_qty_micro = QTY(25LL);
            bex.locate_cap_micro = -1LL;
            V15AssetStateV3 na{};
            V15AccountStateV3 nacc{};
            V15TradeOutputV3 tr{};
            V15AssetStateV3Ex nax{};
            CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                          nullptr, &tr, &cex, nullptr, &bex, nullptr, &nax,
                                          nullptr) == V15_SIM_OK);
            CHECK(tr.exec_qty_micro == QTY(25LL));
            CHECK(na.qty_micro == QTY(-25LL));
            CHECK(nax.recall_pending_micro == 0LL);
            CHECK(tr.reason == V15_EXEC_MARGIN_LIQUIDATION);
        }

        // Also block deepening short when recall_pending > 0 carries over (e.g. BUY_EXEC=0)
        V15BarInputV3 b_nobuy = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(-10LL));
        b_nobuy.bar_tradability_bits =
            static_cast<uint16_t>(TRAD_BIT_SELL_EXEC | TRAD_BIT_SHORTABLE);
        V15BarInputV3Ex bex_nb{};
        bex_nb.base = b_nobuy;
        bex_nb.session_id = 1LL;
        bex_nb.recall_qty_micro = QTY(25LL);
        bex_nb.locate_cap_micro = -1LL;
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        V15AssetStateV3Ex nax{};
        CHECK(v15_step_world_v3_wave4(&cfg, &a, &b_nobuy, nullptr, &acc, nullptr, nullptr, &na,
                                      &nacc, nullptr, &tr, &cex, nullptr, &bex_nb, nullptr, &nax,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr.exec_qty_micro == 0LL);
        CHECK(na.qty_micro == QTY(-50LL));
        CHECK(nax.recall_pending_micro == QTY(25LL));
        CHECK(tr.reason == V15_EXEC_NOT_SHORTABLE);
    }

    // -----------------------------------------------------------------------
    // 7C. Defect #3: Cumulative Same-Session Daily POV Cap (40 + 40 under cap=50 => 40 + 10 = 50!)
    // -----------------------------------------------------------------------
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AccountStateV3 acc =
            make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg0 = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0U);
        V15BarInputV3 b0 = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(40LL));
        b0.max_part_qty_micro = QTY(50LL);
        V15BarInputV3Ex bx0{};
        bx0.base = b0;
        bx0.session_id = 17LL;
        V15AssetStateV3 na0{};
        V15AccountStateV3 nacc0{};
        V15AccountExtV3 next0{};
        V15TradeOutputV3 tr0{};
        V15AssetStateV3Ex nax0{};
        V15AccountWave4Ext nw40{};
        CHECK(v15_step_world_v3_wave4(&cfg0, &a, &b0, nullptr, &acc, nullptr, nullptr, &na0, &nacc0,
                                      &next0, &tr0, nullptr, nullptr, &bx0, nullptr, &nax0,
                                      &nw40) == V15_SIM_OK);
        CHECK(tr0.exec_qty_micro == QTY(40LL));
        CHECK(nax0.v_used_session_micro == QTY(40LL));

        V15StepConfigV3 cfg1 = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1U);
        V15BarInputV3 b1 = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(40LL));
        b1.max_part_qty_micro = QTY(50LL);
        b1.new_session_day = 0U;  // Same trading session!
        V15BarInputV3Ex bx1{};
        bx1.base = b1;
        bx1.session_id = 17LL;
        V15AssetStateV3 na1{};
        V15AccountStateV3 nacc1{};
        V15AccountExtV3 next1{};
        V15TradeOutputV3 tr1{};
        V15AssetStateV3Ex nax1{};
        V15AccountWave4Ext nw41{};
        CHECK(v15_step_world_v3_wave4(&cfg1, &na0, &b1, nullptr, &nacc0, &next0, nullptr, &na1,
                                      &nacc1, &next1, &tr1, nullptr, &nax0, &bx1, &nw40, &nax1,
                                      &nw41) == V15_SIM_OK);
        CHECK(tr1.exec_qty_micro == QTY(10LL));
        CHECK(tr1.reason == V15_EXEC_PARTIAL_CAP);
        CHECK(nax1.v_used_session_micro == QTY(50LL));
    }

    // -----------------------------------------------------------------------
    // 7D. Defect #4: Complete Canonical SHA-256 Digest (no omitted field collisions!)
    // -----------------------------------------------------------------------
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(10LL), PX(100LL));
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15AccountExtV3 ext{};
        V15TradeOutputV3 tr{};
        V15AccountWave4Ext w4{};
        V15AssetStateV3Ex ax{};
        ax.base = a;
        uint8_t d0[32]{};
        uint8_t d1[32]{};
        v15_wave4_sha256_state_digest(1U, &a, &acc, &ext, &tr, &w4, &ax, d0);

        // Mutating max_leverage_x MUST change digest!
        acc.max_leverage_x = 2U;
        v15_wave4_sha256_state_digest(1U, &a, &acc, &ext, &tr, &w4, &ax, d1);
        CHECK(std::memcmp(d0, d1, 32U) != 0);
        acc.max_leverage_x = 1U;

        // Mutating philox_w0 MUST change digest!
        tr.philox_w0 = 1U;
        v15_wave4_sha256_state_digest(1U, &a, &acc, &ext, &tr, &w4, &ax, d1);
        CHECK(std::memcmp(d0, d1, 32U) != 0);
        tr.philox_w0 = 0U;

        // Mutating div_receivables[0].corp_event_id & lot_size_micro MUST change digest!
        a.div_receivables[0].corp_event_id = 99ULL;
        v15_wave4_sha256_state_digest(1U, &a, &acc, &ext, &tr, &w4, &ax, d1);
        CHECK(std::memcmp(d0, d1, 32U) != 0);
        a.div_receivables[0].corp_event_id = 0ULL;
        a.lot_size_micro = QTY(100LL);
        v15_wave4_sha256_state_digest(1U, &a, &acc, &ext, &tr, &w4, &ax, d1);
        CHECK(std::memcmp(d0, d1, 32U) != 0);
    }

    // -----------------------------------------------------------------------
    // 7E. Defect #6: Non-Unimodal Portfolio-Margin Search (T=(2,5) witness -> feasible!)
    // -----------------------------------------------------------------------
    {
        const uint64_t lam = Q32_ONE / 4ULL;
        const int64_t nsigma = static_cast<int64_t>(Q32_ONE / 10ULL);
        V15StepConfigV3 cfg =
            make_cfg(3U, V15_MARGIN_PORTFOLIO, 20U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        cfg.ow_lambda_trans_q32 = lam;
        cfg.ow_lambda_perm_q32 = 0ULL;
        std::array<V15AssetStateV3, 3> assets = {
            make_asset(1LL, V15_MARKET_US_EQ, QTY(100LL), PX(100LL)),
            make_asset(2LL, V15_MARKET_US_EQ, 0LL, PX(100LL)),
            make_asset(3LL, V15_MARKET_US_EQ, 0LL, PX(100LL)),
        };
        for (auto &as : assets) {
            as.lot_size_micro = QTY(1LL);
        }
        std::array<V15BarInputV3, 3> bars = {
            make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL),
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(-2LL)),
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(-5LL)),
        };
        bars[0].adv_micro = QTY(1000LL);
        bars[1].adv_micro = QTY(1LL);
        bars[2].adv_micro = QTY(1LL);
        for (auto &b : bars) {
            b.sigma_q32 = nsigma;
        }
        bars[0].bar_tradability_bits = TRAD_BIT_BUY_EXEC;  // Cannot sell long leg

        const i128 offset = static_cast<i128>(-2'500'000'015'000'000LL) + 1;
        V15AccountStateV3 acc =
            make_account(0, V15_MARGIN_PORTFOLIO, 20U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        acc.cash_femto = V15I128Wire::from_i128(USD(-8'500LL) + offset);
        acc.nav_femto = V15I128Wire::from_i128(USD(1'500LL) + offset);

        std::array<V15AssetStateV3, 3> na{};
        V15AccountStateV3 nacc{};
        std::array<V15TradeOutputV3, 3> tr{};
        CHECK(v15_step_world_v3_wave4(&cfg, assets.data(), bars.data(), nullptr, &acc, nullptr,
                                      nullptr, na.data(), &nacc, nullptr, tr.data(), nullptr,
                                      nullptr, nullptr, nullptr, nullptr, nullptr) == V15_SIM_OK);
        CHECK(nacc.margin_call_active == 0U);
        CHECK(tr[0].exec_qty_micro == 0LL);
        CHECK(tr[1].exec_qty_micro < 0LL);
        CHECK(tr[2].exec_qty_micro < 0LL);
        CHECK(tr[1].exec_qty_micro + tr[2].exec_qty_micro == QTY(-3LL));
    }

    // -----------------------------------------------------------------------
    // 7F. Defect #8: Transactional Rollout Staging (pristine buffers on step-1 failure!)
    // -----------------------------------------------------------------------
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        std::array<V15StepConfigV3, 2> cfgs = {
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0U),
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1U),
        };
        std::array<V15BarInputV3, 2> bars = {
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(10LL)),
            make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(20LL)),
        };
        bars[1].max_part_qty_micro = -2LL;  // Invalid on step 1!
        std::array<V15I128Wire, 2> nav_out = {V15I128Wire::from_i128(-123),
                                              V15I128Wire::from_i128(-123)};
        std::array<V15I128Wire, 2> cash_out = nav_out;
        std::array<V15I128Wire, 2> fees_out = nav_out;
        std::array<V15I128Wire, 2> imp_out = nav_out;
        V15AssetStateV3 fa{};
        V15AccountStateV3 facc{};
        uint8_t sha[32]{};
        CHECK(v15_rollout_v3_wave4_soa(2U, 1U, cfgs.data(), bars.data(), nullptr, &a, &acc, nullptr,
                                       nullptr, nullptr, nullptr, nullptr, nullptr, &fa, &facc,
                                       nullptr, nullptr, nullptr, nav_out.data(), cash_out.data(),
                                       fees_out.data(), imp_out.data(),
                                       sha) == V15_SIM_INVALID_ARGUMENT);
        CHECK(nav_out[0].to_i128() == -123 && nav_out[1].to_i128() == -123);
        CHECK(cash_out[0].to_i128() == -123 && fees_out[0].to_i128() == -123 &&
              imp_out[0].to_i128() == -123);
    }

    // -----------------------------------------------------------------------
    // 7G. Defect #9: Extreme half_spread_ppb >= 1_000_000_000 fails closed!
    // -----------------------------------------------------------------------
    {
        V15AssetStateV3 a = make_asset(1LL, V15_MARKET_US_EQ, QTY(5LL), PX(100LL));
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg = make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(-5LL));
        V15AssetStateV3 na{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};
        for (int64_t bad_hs : {PRICE_TICK_SCALE, int64_t{2} * PRICE_TICK_SCALE}) {
            V15BarInputV3Ex bex{};
            bex.base = b;
            bex.half_spread_ppb = bad_hs;
            CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                          nullptr, &tr, nullptr, nullptr, &bex, nullptr, nullptr,
                                          nullptr) == V15_SIM_INVALID_ARGUMENT);
        }
    }

    std::printf("[PASS] test_round4_codex_team5_turn03_9defect_closures\n");
}

// ---------------------------------------------------------------------------
// Test 8: NATIVE-P1-1926-02 / DAY0-03 / CLOCK-04 / SENTINEL-05 Regressions
// ---------------------------------------------------------------------------
void test_native_1926_day0_clock_sentinel_regressions() {
    constexpr int64_t I64_MIN_V = std::numeric_limits<int64_t>::min();

    // 8A. NATIVE-P1-1926-02: Negative pre-1970 session_id >= -16071 succeeds with 0 phantom SSR,
    // while pre-1926 (-16072) and INT64_MIN fail closed!
    {
        V15AssetStateV3 a = make_asset(1926LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3Ex ax_z{};
        std::memset(&ax_z, 0, sizeof(ax_z));  // zero-init: ssr_until_session_id == 0
        ax_z.base = a;
        V15AccountStateV3 acc =
            make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        cfg.decision_ts_ns = -16071LL * 86'400'000'000'000LL;
        cfg.open_ts_ns = cfg.decision_ts_ns + 1'000'000'000LL;
        cfg.close_ts_ns = cfg.open_ts_ns + 23'400'000'000'000LL;
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), -QTY(10LL));
        V15AssetStateV3 na{};
        V15AssetStateV3Ex nax{};
        V15AccountStateV3 nacc{};
        V15TradeOutputV3 tr{};

        for (int64_t ok_sid : {-16071LL, -1LL, 0LL}) {
            V15BarInputV3Ex bx{};
            bx.base = b;
            bx.low_px_i64 = PX(99LL);
            bx.session_id = ok_sid;
            CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                          nullptr, &tr, nullptr, &ax_z, &bx, nullptr, &nax,
                                          nullptr) == V15_SIM_OK);
            CHECK(tr.exec_qty_micro == -QTY(10LL));  // Zero phantom SSR on 1926/-1/0!
            CHECK(nax.ssr_until_session_id == I64_MIN_V);
        }
        for (int64_t bad_sid : std::array<int64_t, 2>{int64_t{-16072}, I64_MIN_V}) {
            V15BarInputV3Ex bx_bad{};
            bx_bad.base = b;
            bx_bad.low_px_i64 = PX(99LL);
            bx_bad.session_id = bad_sid;
            CHECK(v15_step_world_v3_wave4(&cfg, &a, &b, nullptr, &acc, nullptr, nullptr, &na, &nacc,
                                          nullptr, &tr, nullptr, &ax_z, &bx_bad, nullptr, &nax,
                                          nullptr) == V15_SIM_INVALID_ARGUMENT);
        }
    }

    // 8B. NATIVE-P1-DAY0-03: Intraday Rule 201 SSR triggered on session_id in {-16071, -1, 0}
    // enforces V15_EXEC_SSR_BLOCKED on BOTH morning (new_session_day=1) AND afternoon
    // (new_session_day=0) of T+1, and expires cleanly on T+2!
    for (int64_t trig_sid : {-16071LL, -1LL, 0LL}) {
        V15AssetStateV3 a0 = make_asset(201LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15AssetStateV3Ex ax0{};
        std::memset(&ax0, 0, sizeof(ax0));
        ax0.base = a0;
        V15AccountStateV3 acc0 =
            make_account(USD(100'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        const int64_t base_ts = trig_sid * 86'400'000'000'000LL;
        auto mk_ts_cfg = [&](int64_t step_idx, int64_t offset_ns) {
            V15StepConfigV3 c =
                make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, step_idx);
            c.decision_ts_ns = base_ts + offset_ns;
            c.open_ts_ns = c.decision_ts_ns + 1'000'000'000LL;
            c.close_ts_ns = c.open_ts_ns + 3'600'000'000'000LL;
            return c;
        };

        // Step 0 (Day T): intraday low=89 <= 0.9*100 -> triggers SSR through T+1!
        V15StepConfigV3 c0 = mk_ts_cfg(0LL, 0LL);
        V15BarInputV3 b0 = make_bar(PX(100LL), PX(100LL), PX(98LL), 0LL);
        V15BarInputV3Ex bx0{};
        bx0.base = b0;
        bx0.low_px_i64 = PX(89LL);
        bx0.session_id = trig_sid;
        V15AssetStateV3 na0{};
        V15AssetStateV3Ex nax0{};
        V15AccountStateV3 nacc0{};
        V15TradeOutputV3 tr0{};
        CHECK(v15_step_world_v3_wave4(&c0, &a0, &b0, nullptr, &acc0, nullptr, nullptr, &na0, &nacc0,
                                      nullptr, &tr0, nullptr, &ax0, &bx0, nullptr, &nax0,
                                      nullptr) == V15_SIM_OK);
        CHECK(na0.ssr_countdown == 1U);
        CHECK(nax0.ssr_until_session_id == trig_sid + 1LL);

        // Step 1 (Day T+1 morning, new_session_day=1): downtick short BLOCKED; countdown -> 0
        V15StepConfigV3 c1 = mk_ts_cfg(1LL, 86'400'000'000'000LL);
        V15BarInputV3 b1 = make_bar(PX(98LL), PX(98LL), PX(98LL), -QTY(25LL));
        b1.uptick_flag = 0U;
        b1.new_session_day = 1U;
        V15BarInputV3Ex bx1{};
        bx1.base = b1;
        bx1.low_px_i64 = PX(97LL);
        bx1.session_id = trig_sid + 1LL;
        V15AssetStateV3 na1{};
        V15AssetStateV3Ex nax1{};
        V15AccountStateV3 nacc1{};
        V15TradeOutputV3 tr1{};
        CHECK(v15_step_world_v3_wave4(&c1, &na0, &b1, nullptr, &nacc0, nullptr, nullptr, &na1,
                                      &nacc1, nullptr, &tr1, nullptr, &nax0, &bx1, nullptr, &nax1,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr1.exec_qty_micro == 0LL && tr1.reason == V15_EXEC_SSR_BLOCKED);
        CHECK(na1.ssr_countdown == 0U && nax1.ssr_until_session_id == trig_sid + 1LL);

        // Step 2 (Day T+1 afternoon, new_session_day=0): STILL BLOCKED via ssr_until_session_id!
        V15StepConfigV3 c2 = mk_ts_cfg(2LL, 86'400'000'000'000LL + 10'000'000'000'000LL);
        V15BarInputV3 b2 = make_bar(PX(98LL), PX(98LL), PX(98LL), -QTY(25LL));
        b2.uptick_flag = 0U;
        b2.new_session_day = 0U;
        V15BarInputV3Ex bx2{};
        bx2.base = b2;
        bx2.low_px_i64 = PX(97LL);
        bx2.session_id = trig_sid + 1LL;
        V15AssetStateV3 na2{};
        V15AssetStateV3Ex nax2{};
        V15AccountStateV3 nacc2{};
        V15TradeOutputV3 tr2{};
        CHECK(v15_step_world_v3_wave4(&c2, &na1, &b2, nullptr, &nacc1, nullptr, nullptr, &na2,
                                      &nacc2, nullptr, &tr2, nullptr, &nax1, &bx2, nullptr, &nax2,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr2.exec_qty_micro == 0LL && tr2.reason == V15_EXEC_SSR_BLOCKED);

        // Step 3 (Day T+2 morning): SSR expired -> short executes!
        V15StepConfigV3 c3 = mk_ts_cfg(3LL, 2LL * 86'400'000'000'000LL);
        V15BarInputV3 b3 = make_bar(PX(98LL), PX(98LL), PX(98LL), -QTY(25LL));
        b3.uptick_flag = 0U;
        b3.new_session_day = 1U;
        V15BarInputV3Ex bx3{};
        bx3.base = b3;
        bx3.low_px_i64 = PX(97LL);
        bx3.session_id = trig_sid + 2LL;
        V15AssetStateV3 na3{};
        V15AssetStateV3Ex nax3{};
        V15AccountStateV3 nacc3{};
        V15TradeOutputV3 tr3{};
        CHECK(v15_step_world_v3_wave4(&c3, &na2, &b3, nullptr, &nacc2, nullptr, nullptr, &na3,
                                      &nacc3, nullptr, &tr3, nullptr, &nax2, &bx3, nullptr, &nax3,
                                      nullptr) == V15_SIM_OK);
        CHECK(tr3.exec_qty_micro == -QTY(25LL));
    }

    // 8C. NATIVE-P1-CLOCK-04 & NATIVE-P1-SENTINEL-05:
    // Non-advancing close_ts_ns <= last_committed_avail_ts_ns (0->0->0) & committed INT64_MIN
    // / INT64_MIN+1 timestamp sentinels MUST fail closed with V15_SIM_INVALID_ARGUMENT!
    {
        V15AssetStateV3 a = make_asset(404LL, V15_MARKET_US_EQ, 0LL, PX(100LL));
        V15BarInputV3 b = make_bar(PX(100LL), PX(100LL), PX(100LL), 0LL);
        V15AccountStateV3 acc =
            make_account(USD(10'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg0 =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        cfg0.decision_ts_ns = 0LL;
        cfg0.open_ts_ns = 0LL;
        cfg0.close_ts_ns = 0LL;
        V15AssetStateV3 na0{};
        V15AccountStateV3 nacc0{};
        V15TradeOutputV3 tr0{};
        CHECK(v15_step_world_v3_wave4(&cfg0, &a, &b, nullptr, &acc, nullptr, nullptr, &na0, &nacc0,
                                      nullptr, &tr0, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr) == V15_SIM_OK);
        CHECK(nacc0.has_committed_avail_ts == 1U && nacc0.last_committed_avail_ts_ns == 0LL);

        // Step 1 with close_ts_ns == 0 == last_committed_avail_ts_ns MUST fail closed!
        V15StepConfigV3 cfg1 = cfg0;
        cfg1.step_idx = 1LL;
        V15AssetStateV3 na1{};
        V15AccountStateV3 nacc1{};
        V15TradeOutputV3 tr1{};
        CHECK(v15_step_world_v3_wave4(&cfg1, &na0, &b, nullptr, &nacc0, nullptr, nullptr, &na1,
                                      &nacc1, nullptr, &tr1, nullptr, nullptr, nullptr, nullptr,
                                      nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);

        // Committed INT64_MIN / INT64_MIN+1 last_committed_avail_ts_ns MUST fail closed!
        for (int64_t bad_ts : std::array<int64_t, 2>{I64_MIN_V, I64_MIN_V + int64_t{1}}) {
            V15AccountStateV3 bad_acc = nacc0;
            bad_acc.has_committed_avail_ts = 1U;
            bad_acc.last_committed_avail_ts_ns = bad_ts;
            V15StepConfigV3 cfg_ok =
                make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 1LL);
            CHECK(v15_step_world_v3_wave4(&cfg_ok, &na0, &b, nullptr, &bad_acc, nullptr, nullptr,
                                          &na1, &nacc1, nullptr, &tr1, nullptr, nullptr, nullptr,
                                          nullptr, nullptr, nullptr) == V15_SIM_INVALID_ARGUMENT);
        }
    }

    std::printf("[PASS] test_native_1926_day0_clock_sentinel_regressions\n");
}

void test_wave5_e2_ow3_cross_symmetry_passivity_and_abi() {
    // 9A. ABI freeze: V15AssetStateV3Ex stays 1552B untouched; V15MarketCrossImpactState is 2128B!
    CHECK(sizeof(V15AssetStateV3Ex) == 1552U);
    CHECK(sizeof(V15MarketCrossImpactState) == 2128U);
    CHECK(alignof(V15MarketCrossImpactState) == 8U);

    // 9B. Negative-state trunc_0 decay cures #1973 Batch B2 floor(-0.5) == -1 bug!
    {
        V15MarketCrossImpactState st{};
        std::memset(&st, 0, sizeof(st));
        st.n_factors = 2U;
        st.enable_cross_impact = 1U;
        st.domain_id = V15_MARKET_US_EQ;
        st.gamma_q32[0] = static_cast<int64_t>(Q32_ONE / 2ULL);
        st.gamma_q32[1] = static_cast<int64_t>(Q32_ONE / 2ULL);
        st.gamma_q32[2] = static_cast<int64_t>(Q32_ONE / 2ULL);
        st.j_factor_q32[0][1] = -1LL;
        st.j_factor_q32[1][2] = -3LL;
        st.eta_sqrt_q32[0][1] = static_cast<int64_t>(Q32_ONE);
        V15MarketCrossImpactState nxt{};
        V15I128Wire tw = V15I128Wire::from_i128(0);
        uint8_t pb = 1U;
        const int64_t op[1] = {PX(100LL)};
        const int64_t adv[1] = {QTY(1'000'000LL)};
        const int64_t sig[1] = {static_cast<int64_t>(Q32_ONE / 50ULL)};
        const int64_t bt[2] = {static_cast<int64_t>(Q32_ONE), 0LL};
        const int64_t qz[1] = {0LL};
        CHECK(v15_wave4_ow3_cross_step_checked(1U, &st, op, adv, sig, bt, qz, 1U, &nxt, nullptr,
                                               nullptr, &tw, &pb) == V15_SIM_OK);
        CHECK(nxt.j_factor_q32[0][1] == 0LL);   // trunc_0(-0.5) == 0 (NOT -1!)
        CHECK(nxt.j_factor_q32[1][2] == -1LL);  // trunc_0(-1.5) == -1 (NOT -2!)
        CHECK(tw.to_i128() == 0 && pb == 0U);
    }

    // 9C. Heterogeneous 2-stock adversarial round-trip (cures #1973 Batch B2 G != G^T arbitrage!):
    // p1 = $10, adv1 = 10k, sig1 = 4%; p2 = $1000, adv2 = 100M, sig2 = 1%, 500 cycles, comm = 0!
    {
        V15MarketCrossImpactState st{};
        std::memset(&st, 0, sizeof(st));
        st.n_factors = 3U;
        st.enable_cross_impact = 1U;
        st.domain_id = V15_MARKET_US_EQ;
        st.gamma_q32[0] = static_cast<int64_t>((Q32_ONE * 95ULL) / 100ULL);
        st.gamma_q32[1] = static_cast<int64_t>((Q32_ONE * 80ULL) / 100ULL);
        st.gamma_q32[2] = static_cast<int64_t>((Q32_ONE * 50ULL) / 100ULL);
        for (uint32_t k = 0U; k < 3U; ++k) {
            st.eta_sqrt_q32[k][0] = static_cast<int64_t>(Q32_ONE / 4ULL);
            st.eta_sqrt_q32[k][1] = static_cast<int64_t>(Q32_ONE / 2ULL);
            st.eta_sqrt_q32[k][2] = static_cast<int64_t>(Q32_ONE / 3ULL);
            st.eta_sqrt_q32[k][3] = static_cast<int64_t>(Q32_ONE / 5ULL);
        }
        const int64_t op[2] = {PX(10LL), PX(1000LL)};
        const int64_t adv[2] = {QTY(10'000LL), QTY(100'000'000LL)};
        const int64_t sig[2] = {static_cast<int64_t>(Q32_ONE / 25ULL),
                                static_cast<int64_t>(Q32_ONE / 100ULL)};
        const int64_t bt[6] = {
            static_cast<int64_t>(Q32_ONE),        static_cast<int64_t>(Q32_ONE / 2ULL),
            -static_cast<int64_t>(Q32_ONE / 3ULL), static_cast<int64_t>(Q32_ONE),
            -static_cast<int64_t>(Q32_ONE / 4ULL), static_cast<int64_t>(Q32_ONE / 2ULL),
        };
        // 4-step closed round-trip loop (buy 1, buy 2, sell 1, sell 2) repeated 125x = 500 steps!
        const int64_t loop_q[4][2] = {
            {QTY(400LL), 0LL},
            {0LL, QTY(200'000LL)},
            {-QTY(400LL), 0LL},
            {0LL, -QTY(200'000LL)},
        };
        i128 cum_w = 0;
        for (int step = 0; step < 500; ++step) {
            V15MarketCrossImpactState nxt{};
            int64_t dp[2] = {0LL, 0LL};
            V15I128Wire aw[2]{};
            V15I128Wire tw = V15I128Wire::from_i128(0);
            uint8_t pb = 0U;
            CHECK(v15_wave4_ow3_cross_step_checked(2U, &st, op, adv, sig, bt, loop_q[step & 3], 1U,
                                                   &nxt, dp, aw, &tw, &pb) == V15_SIM_OK);
            CHECK(aw[0].to_i128() + aw[1].to_i128() == tw.to_i128());
            cum_w += tw.to_i128();
            st = nxt;
        }
        CHECK(cum_w == st.cross_impact_work_cum_femto.to_i128());
        CHECK(cum_w > 0);
        CHECK(cum_w >= st.cross_energy_total_femto.to_i128());
        CHECK(st.cross_energy_total_femto.to_i128() >= st.cross_energy_trans_femto.to_i128());
    }

    // 9D. v15_step_world_v3_wave4_cross: 0-bit OFF parity, FM-8 domain fail-closed, & ON 0-femto!
    {
        V15AssetStateV3 assets[2] = {
            make_asset(701LL, V15_MARKET_US_EQ, 0LL, PX(100LL)),
            make_asset(702LL, V15_MARKET_US_EQ, 0LL, PX(200LL)),
        };
        V15BarInputV3 bars[2] = {
            make_bar(PX(100LL), PX(100LL), PX(101LL), QTY(500LL)),
            make_bar(PX(200LL), PX(200LL), PX(199LL), -QTY(250LL)),
        };
        V15AccountStateV3 acc =
            make_account(USD(500'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cfg =
            make_cfg(2U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);

        // Baseline v15_step_world_v3_wave4 vs cross wrapper with enable_cross_impact == 0
        V15AssetStateV3 na_base[2]{}, na_off[2]{};
        V15AccountStateV3 acc_base{}, acc_off{};
        V15TradeOutputV3 tr_base[2]{}, tr_off[2]{};
        CHECK(v15_step_world_v3_wave4(&cfg, assets, bars, nullptr, &acc, nullptr, nullptr, na_base,
                                      &acc_base, nullptr, tr_base, nullptr, nullptr, nullptr,
                                      nullptr, nullptr, nullptr) == V15_SIM_OK);

        V15MarketCrossImpactState cross_off{};
        std::memset(&cross_off, 0, sizeof(cross_off));
        cross_off.enable_cross_impact = 0U;
        V15MarketCrossImpactState cross_off_out{};
        CHECK(v15_step_world_v3_wave4_cross(&cfg, assets, bars, nullptr, &acc, nullptr, nullptr,
                                            na_off, &acc_off, nullptr, tr_off, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, &cross_off, nullptr,
                                            &cross_off_out) == V15_SIM_OK);
        CHECK(std::memcmp(na_base, na_off, sizeof(na_base)) == 0);
        CHECK(std::memcmp(&acc_base, &acc_off, sizeof(acc_base)) == 0);
        CHECK(std::memcmp(tr_base, tr_off, sizeof(tr_base)) == 0);

        // FM-8 domain isolation fail-closed: domain_id = CN_A with US_EQ assets MUST fail closed!
        V15MarketCrossImpactState cross_bad{};
        std::memset(&cross_bad, 0, sizeof(cross_bad));
        cross_bad.n_factors = 2U;
        cross_bad.enable_cross_impact = 1U;
        cross_bad.domain_id = V15_MARKET_CN_A;
        const int64_t bt[4] = {
            static_cast<int64_t>(Q32_ONE),
            static_cast<int64_t>(Q32_ONE / 2ULL),
            static_cast<int64_t>(Q32_ONE / 2ULL),
            static_cast<int64_t>(Q32_ONE),
        };
        CHECK(v15_step_world_v3_wave4_cross(&cfg, assets, bars, nullptr, &acc, nullptr, nullptr,
                                            na_off, &acc_off, nullptr, tr_off, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, &cross_bad, bt,
                                            &cross_off_out) == V15_SIM_INVALID_ARGUMENT);

        // ON execution with W4_PHASE_AUCTION_OPEN + locate_cap_micro + cross-impact: 0-femto check!
        V15MarketCrossImpactState cross_on{};
        std::memset(&cross_on, 0, sizeof(cross_on));
        cross_on.n_factors = 2U;
        cross_on.enable_cross_impact = 1U;
        cross_on.domain_id = V15_MARKET_US_EQ;
        cross_on.gamma_q32[0] = static_cast<int64_t>((Q32_ONE * 90ULL) / 100ULL);
        cross_on.gamma_q32[1] = static_cast<int64_t>((Q32_ONE * 70ULL) / 100ULL);
        cross_on.gamma_q32[2] = static_cast<int64_t>((Q32_ONE * 40ULL) / 100ULL);
        for (uint32_t k = 0U; k < 2U; ++k) {
            cross_on.eta_sqrt_q32[k][0] = static_cast<int64_t>(Q32_ONE / 4ULL);
            cross_on.eta_sqrt_q32[k][1] = static_cast<int64_t>(Q32_ONE / 2ULL);
        }
        V15StepConfigV3Ex cfg_ex{};
        std::memset(&cfg_ex, 0, sizeof(cfg_ex));
        cfg_ex.base = cfg;
        cfg_ex.wave4_flags = W4_FLAG_LOCATE_RECALL_QUEUE | W4_FLAG_CROSS_IMPACT_OW3;
        V15BarInputV3Ex bars_ex[2]{};
        for (int i = 0; i < 2; ++i) {
            bars_ex[i].base = bars[i];
            bars_ex[i].low_px_i64 = bars[i].close_px_i64;
            bars_ex[i].locate_cap_micro = (i == 1) ? QTY(100LL) : -1LL;  // caps asset 1 short at 100
            bars_ex[i].session_id = 100LL;
            bars_ex[i].phase_flags = W4_PHASE_AUCTION_OPEN;
        }
        V15AssetStateV3 na_on[2]{};
        V15AssetStateV3Ex nax_on[2]{};
        V15AccountStateV3 acc_on{};
        V15AccountWave4Ext w4_on{};
        V15TradeOutputV3 tr_on[2]{};
        V15MarketCrossImpactState cross_on_out{};
        CHECK(v15_step_world_v3_wave4_cross(&cfg, assets, bars, nullptr, &acc, nullptr, nullptr,
                                            na_on, &acc_on, nullptr, tr_on, &cfg_ex, nullptr,
                                            bars_ex, nullptr, nax_on, &w4_on, &cross_on, bt,
                                            &cross_on_out) == V15_SIM_OK);
        const int64_t marks[2] = {bars[0].close_px_i64, bars[1].close_px_i64};
        CHECK(verify_0femto_conservation(2U, na_on, marks, acc_on));
        CHECK(tr_on[1].exec_qty_micro == -QTY(100LL));  // locate_cap_micro enforced!
        CHECK((w4_on.phase_receipt_bits & W4_PHASE_AUCTION_OPEN) != 0ULL);
        CHECK(cross_on_out.cross_impact_work_cum_femto.to_i128() > 0);
        CHECK(cross_on_out.cross_energy_total_femto.to_i128() > 0);

        // [W5E2-P0-2(a)]: Trade-notional vs cash dual-ledger conservation (exact 0-femto!)
        const i128 cash_drop = acc.cash_femto.to_i128() - acc_on.cash_femto.to_i128();
        const i128 sum_not_fee =
            tr_on[0].notional_femto.to_i128() + tr_on[1].notional_femto.to_i128() +
            tr_on[0].fee_femto.to_i128() + tr_on[1].fee_femto.to_i128();
        CHECK(cash_drop == sum_not_fee);
        CHECK(tr_on[0].exec_px_i64 > 0LL && tr_on[1].exec_px_i64 > 0LL);

        // [W5E2-P0-1]: domain_id == 0U with enable_cross_impact == 1U MUST fail closed!
        V15MarketCrossImpactState cross_zero_dom = cross_on;
        cross_zero_dom.domain_id = 0U;
        V15MarketCrossImpactState cross_z_out{};
        const int64_t op_z[1] = {PX(100LL)};
        const int64_t adv_z[1] = {QTY(1'000'000LL)};
        const int64_t sig_z[1] = {static_cast<int64_t>(Q32_ONE / 50ULL)};
        const int64_t bt_z[2] = {static_cast<int64_t>(Q32_ONE), 0LL};
        const int64_t q_z[1] = {QTY(100LL)};
        CHECK(v15_wave4_ow3_cross_step_checked(1U, &cross_zero_dom, op_z, adv_z, sig_z, bt_z, q_z,
                                               1U, &cross_z_out, nullptr, nullptr, nullptr,
                                               nullptr) == V15_SIM_INVALID_ARGUMENT);
        V15AssetStateV3 mixed_assets[2] = {
            make_asset(711LL, V15_MARKET_US_EQ, 0LL, PX(100LL)),
            make_asset(712LL, V15_MARKET_CN_A, 0LL, PX(200LL)),
        };
        CHECK(v15_step_world_v3_wave4_cross(&cfg, mixed_assets, bars, nullptr, &acc, nullptr,
                                            nullptr, na_on, &acc_on, nullptr, tr_on, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, nullptr,
                                            &cross_zero_dom, bt,
                                            &cross_z_out) == V15_SIM_INVALID_ARGUMENT);

        // [W5E2-P0-2(c)]: Pre-existing absorbing bankruptcy freezes cross state (0 decay!)
        V15AccountStateV3 bk_acc = make_account(0, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        bk_acc.is_bankrupt = 1U;
        V15MarketCrossImpactState cross_bk_in = cross_on_out;
        V15MarketCrossImpactState cross_bk_out{};
        V15AssetStateV3 na_bk[2]{};
        V15AccountStateV3 acc_bk_out{};
        V15TradeOutputV3 tr_bk[2]{};
        CHECK(v15_step_world_v3_wave4_cross(&cfg, assets, bars, nullptr, &bk_acc, nullptr, nullptr,
                                            na_bk, &acc_bk_out, nullptr, tr_bk, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, &cross_bk_in, bt,
                                            &cross_bk_out) == V15_SIM_OK);
        CHECK(std::memcmp(&cross_bk_in, &cross_bk_out, sizeof(V15MarketCrossImpactState)) == 0);
        CHECK(acc_bk_out.is_bankrupt == 1U && acc_bk_out.nav_femto.to_i128() == 0);

        // [W5E2-P0-3(b)]: CN_A / V15_MARGIN_CASH under OW3-Cross NEVER overdrafts cash_femto < 0!
        V15AssetStateV3 cn_a = make_asset(801LL, V15_MARKET_CN_A, 0LL, PX(100LL));
        cn_a.lot_size_micro = QTY(100LL);
        cn_a.min_order_micro = QTY(100LL);
        V15BarInputV3 cn_b = make_bar(PX(100LL), PX(100LL), PX(100LL), QTY(1000LL));
        cn_b.adv_micro = QTY(50'000LL);
        cn_b.sigma_q32 = static_cast<int64_t>(Q32_ONE / 10ULL);
        V15AccountStateV3 cn_acc =
            make_account(USD(100'000LL), V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        V15StepConfigV3 cn_cfg =
            make_cfg(1U, V15_MARGIN_CASH, 1U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        cn_cfg.ow_lambda_trans_q32 = 0ULL;
        cn_cfg.ow_lambda_perm_q32 = 0ULL;
        V15MarketCrossImpactState cn_cross{};
        std::memset(&cn_cross, 0, sizeof(cn_cross));
        cn_cross.n_factors = 1U;
        cn_cross.enable_cross_impact = 1U;
        cn_cross.domain_id = V15_MARKET_CN_A;
        cn_cross.gamma_q32[0] = static_cast<int64_t>(Q32_ONE / 2ULL);
        cn_cross.gamma_q32[1] = static_cast<int64_t>(Q32_ONE / 2ULL);
        cn_cross.gamma_q32[2] = static_cast<int64_t>(Q32_ONE / 2ULL);
        cn_cross.eta_sqrt_q32[0][0] = static_cast<int64_t>(Q32_ONE * 2ULL);
        cn_cross.eta_sqrt_q32[0][1] = static_cast<int64_t>(Q32_ONE * 2ULL);
        const int64_t cn_bt[1] = {static_cast<int64_t>(Q32_ONE)};
        V15AssetStateV3 cn_na{};
        V15AccountStateV3 cn_nacc{};
        V15TradeOutputV3 cn_tr{};
        V15MarketCrossImpactState cn_cross_out{};
        CHECK(v15_step_world_v3_wave4_cross(&cn_cfg, &cn_a, &cn_b, nullptr, &cn_acc, nullptr,
                                            nullptr, &cn_na, &cn_nacc, nullptr, &cn_tr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, nullptr, &cn_cross,
                                            cn_bt, &cn_cross_out) == V15_SIM_OK);
        CHECK(cn_nacc.cash_femto.to_i128() >= 0);  // ZERO CN cash overdraft!
        CHECK(cn_tr.exec_qty_micro > 0LL && cn_tr.exec_qty_micro < QTY(1000LL));
        const int64_t cn_mk[1] = {cn_b.close_px_i64};
        CHECK(verify_0femto_conservation(1U, &cn_na, cn_mk, cn_nacc));
        CHECK(cn_acc.cash_femto.to_i128() - cn_nacc.cash_femto.to_i128() ==
              cn_tr.notional_femto.to_i128() + cn_tr.fee_femto.to_i128());

        // [W5E2-P0-2(b/d)]: Same-step bankruptcy folds cross work into realized_impact & writeoff!
        V15AssetStateV3 bk2_a = make_asset(802LL, V15_MARKET_US_EQ, -QTY(1000LL), PX(100LL));
        V15BarInputV3 bk2_b = make_bar(PX(100LL), PX(100LL), PX(300LL), QTY(50LL));
        V15AccountStateV3 bk2_acc =
            make_account(USD(200'000LL), V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2);
        bk2_acc.nav_femto = V15I128Wire::from_i128(USD(100'000LL));
        V15AccountExtV3 bk2_ext_in{};
        std::memset(&bk2_ext_in, 0, sizeof(bk2_ext_in));
        V15StepConfigV3 bk2_cfg =
            make_cfg(1U, V15_MARGIN_REG_T, 2U, V15_OW_IMPACT_GATHERAL_Q64_OW2, 0LL);
        V15MarketCrossImpactState bk2_cross = cn_cross;
        bk2_cross.domain_id = V15_MARKET_US_EQ;
        V15AssetStateV3 bk2_na_base{}, bk2_na_cross{};
        V15AccountStateV3 bk2_nacc_base{}, bk2_nacc_cross{};
        V15AccountExtV3 bk2_ext_base{}, bk2_ext_cross{};
        V15TradeOutputV3 bk2_tr_base{}, bk2_tr_cross{};
        V15MarketCrossImpactState bk2_cross_out{};
        CHECK(v15_step_world_v3_wave4(&bk2_cfg, &bk2_a, &bk2_b, nullptr, &bk2_acc, &bk2_ext_in,
                                      nullptr, &bk2_na_base, &bk2_nacc_base, &bk2_ext_base,
                                      &bk2_tr_base, nullptr, nullptr, nullptr, nullptr, nullptr,
                                      nullptr) == V15_SIM_OK);
        CHECK(v15_step_world_v3_wave4_cross(&bk2_cfg, &bk2_a, &bk2_b, nullptr, &bk2_acc,
                                            &bk2_ext_in, nullptr, &bk2_na_cross, &bk2_nacc_cross,
                                            &bk2_ext_cross, &bk2_tr_cross, nullptr, nullptr,
                                            nullptr, nullptr, nullptr, nullptr, &bk2_cross, cn_bt,
                                            &bk2_cross_out) == V15_SIM_OK);
        CHECK(bk2_nacc_base.is_bankrupt == 1U && bk2_nacc_cross.is_bankrupt == 1U);
        const i128 cw2 = bk2_cross_out.cross_impact_work_cum_femto.to_i128();
        CHECK(cw2 > 0);
        CHECK(bk2_nacc_cross.realized_impact_femto.to_i128() ==
              bk2_nacc_base.realized_impact_femto.to_i128() + cw2);
        CHECK(bk2_ext_cross.realized_ruin_writeoff_femto.to_i128() ==
              bk2_ext_base.realized_ruin_writeoff_femto.to_i128() + cw2);
    }

    std::printf("[PASS] test_wave5_e2_ow3_cross_symmetry_passivity_and_abi\n");
}

}  // namespace

int main() {
    test_abi_layout();
    test_lock1_ow2_1600k_and_guards();
    test_lock2_p27_and_telescoping();
    test_lock3_p26_b01_and_15k_scale();
    test_lock4_realism_and_soa();
    test_round2_neon_and_carbon_p0_closures();
    test_round4_codex_team5_turn03_9defect_closures();
    test_native_1926_day0_clock_sentinel_regressions();
    test_wave5_e2_ow3_cross_symmetry_passivity_and_abi();
    if (g_failures != 0) {
        std::fprintf(stderr, "WAVE4 C++20 TEST SUITE FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL WAVE4 C++20 SIM UPGRADE TESTS PASSED (0 failures)\n");
    return 0;
}
