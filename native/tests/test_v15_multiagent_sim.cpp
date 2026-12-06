#include "v15_multiagent_sim.hpp"

#include <array>
#include <chrono>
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
using namespace mars_titan::v15::ma;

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

V15MaStepConfig make_default_cfg(uint32_t n_assets = 1U) {
    V15MaStepConfig cfg{};
    cfg.step_ts_ns = 1'700'000'000'000'000'000LL;
    cfg.bar_open_ts_ns = cfg.step_ts_ns;
    cfg.bar_close_ts_ns = cfg.step_ts_ns + 60'000'000'000LL;
    cfg.rho_ow_step_q32 = LN2_Q32 / 2ULL;          // mild transient OW decay
    cfg.ow_lambda_q32 = Q32_ONE / 4ULL;            // 0.25 * sigma * sqrt(q/ADV)
    cfg.ewma_decay_q32 = LN2_Q32 / 2ULL;           // exp(-ln(2)/2) ~= 0.707 per step
    cfg.mm_inv_decay_q32 = LN2_Q32 / 8ULL;         // slow MM inventory reversion
    cfg.mm_toxicity_k_ppb = 8'000'000LL;           // +80 bps per 1.0 ADV OFI
    cfg.mm_inv_skew_k_ppb = 6'000'000LL;           // +60 bps per 1.0 ADV MM inventory
    cfg.pred_impact_k_ppb = 2'500'000LL;           // 25 bps base front-run penalty at detect=1
    cfg.pred_sqrt_mult_q32 = Q32_ONE / 2LL;        // +0.5 * sigma * sqrt(q/ADV) at detect=1
    cfg.pred_detect_thresh_q32 = Q32_ONE / 2LL;    // 0.50 directional persistence trigger
    cfg.mom_breakout_thresh_ppb = 10'000'000LL;    // 1.0% breakout trigger
    cfg.mom_chase_gain_ppb = 150'000'000LL;        // 15% of excess breakout
    cfg.mom_crowd_mult_ppb = 500'000'000LL;        // 0.5x crowding on sigma*sqrt(q/ADV)
    cfg.meanrev_overshoot_thresh_ppb = 10'000'000LL;
    cfg.meanrev_fade_gain_ppb = 120'000'000LL;     // 12% fade of transient overshoot
    cfg.meanrev_max_rebate_ppb = 3'000'000LL;      // max 30 bps fade rebate
    cfg.meanrev_inv_limit_micro = 20'000LL * QTY_MICRO_SCALE;
    cfg.liq_drawdown_trigger_ppb = 50'000'000LL;   // 5% drawdown triggers liquidation cascade
    cfg.liq_linear_gain_ppb = 200'000'000LL;       // linear fire-sale slope
    cfg.liq_quad_gain_ppb = 4'000'000'000LL;       // convex quadratic tail cascade
    cfg.liq_max_cascade_ppb = 80'000'000LL;        // 800 bps max cascade
    cfg.prng_jitter_ppb = 50'000LL;                // +-0.5 bps deterministic Philox jitter
    cfg.world_seed = 1515U;
    cfg.episode_id = 7U;
    cfg.step_idx = 0U;
    cfg.n_assets = n_assets;
    return cfg;
}

V15MaAssetState make_default_asset(int64_t uid, uint32_t pop_mask = POP_MASK_ALL) {
    V15MaAssetState a{};
    std::memset(&a, 0, sizeof(a));
    a.asset_uid = uid;
    a.anchor_px_i64 = 100LL * PRICE_TICK_SCALE;
    a.peak_px_i64 = 100LL * PRICE_TICK_SCALE;
    a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
    a.active_pop_mask = pop_mask;
    a.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
    a.market_id = V15_MARKET_US_EQ;
    return a;
}

V15MaBarInput make_default_bar(int64_t open_px, int64_t close_px, int64_t order_qty_micro,
                               int64_t open_ts_ns) {
    V15MaBarInput b{};
    std::memset(&b, 0, sizeof(b));
    b.prev_close_px_i64 = 100LL * PRICE_TICK_SCALE;
    b.open_px_i64 = open_px;
    b.close_px_i64 = close_px;
    b.adv_micro = 500'000LL * QTY_MICRO_SCALE;
    b.sigma_q32 = static_cast<int64_t>((20ULL * Q32_ONE) / 1000ULL); // 2% daily vol
    b.base_half_spread_ppb = 500'000LL;                              // 5 bps
    b.commission_ppb = 100'000LL;                                    // 1 bps
    b.tape_ofi_micro = 0LL;
    b.tape_avail_ts_ns = open_ts_ns;
    b.prev_close_avail_ts_ns = open_ts_ns;
    b.adv_avail_ts_ns = open_ts_ns;
    b.sigma_avail_ts_ns = open_ts_ns;
    b.agent_order_qty_micro = order_qty_micro;
    b.max_part_qty_micro = 0LL;
    b.clock_presence_flags = V15_MA_CLK_ALL_PRESENT;
    b.bar_tradability_bits = TRAD_BITS_DEFAULT_OPEN;
    return b;
}

V15MaAccountState make_default_account(i128 cash_dollars = 10'000'000) {
    V15MaAccountState acc{};
    std::memset(&acc, 0, sizeof(acc));
    const i128 cash_f = cash_dollars * static_cast<i128>(FEMTO_SCALE);
    acc.cash_femto = V15I128Wire::from_i128(cash_f);
    acc.nav_femto = V15I128Wire::from_i128(cash_f);
    acc.peak_nav_femto = V15I128Wire::from_i128(cash_f);
    return acc;
}

void test_abi_layout_zero_padding() {
    V15MaAbiLayout lay{};
    v15_ma_get_abi_layout(&lay);
    require(lay.sizeof_asset_state == 112ULL && lay.alignof_asset_state == 8ULL, "AssetState ABI");
    require(lay.sizeof_bar_input == 128ULL && lay.alignof_bar_input == 8ULL, "BarInput ABI");
    require(lay.sizeof_account_state == 120ULL && lay.alignof_account_state == 8ULL, "Account ABI");
    require(lay.sizeof_step_output == 152ULL && lay.alignof_step_output == 8ULL, "StepOutput ABI");
    require(lay.sizeof_step_config == 208ULL && lay.alignof_step_config == 8ULL, "StepConfig ABI");
    require(lay.offsetof_asset_active_pop_mask == 104ULL, "offset active_pop_mask");
    require(lay.offsetof_bar_tape_avail_ts == 64ULL, "offset tape_avail_ts");
    require(lay.offsetof_account_has_committed_ts == 112ULL, "offset has_committed_ts");
    require(lay.offsetof_output_mm_spread_ppb == 64ULL, "offset mm_spread_ppb");
    require(lay.offsetof_output_exec_reason == 144ULL, "offset exec_reason");
    require(lay.offsetof_cfg_world_seed == 192ULL, "offset world_seed");
    std::cout << "[PASS] C wire ABI natural alignment (alignof==8, zero padding verified)\n";
    ++g_tests_passed;
}

void test_philox_keying_and_exhaustion() {
    uint32_t out_a[4]{}, out_b[4]{}, out_pop[4]{};
    const int64_t uid_lo = 0x000000010000ABCDLL;
    const int64_t uid_hi = 0x000000020000ABCDLL;
    require(v15_ma_philox4x32_10(1515U, 1U, 0U, uid_lo, POP_MM, 0U, out_a) == V15_MA_OK,
            "philox ok a");
    require(v15_ma_philox4x32_10(1515U, 1U, 0U, uid_hi, POP_MM, 0U, out_b) == V15_MA_OK,
            "philox ok b");
    require(out_a[0] != out_b[0] || out_a[1] != out_b[1], "64-bit asset_uid high bits matter");
    require(v15_ma_philox4x32_10(1515U, 1U, 0U, uid_lo, POP_PREDATOR, 0U, out_pop) == V15_MA_OK,
            "philox ok pop");
    require(out_a[0] != out_pop[0] || out_a[1] != out_pop[1], "pop_id separation");
    require(v15_ma_philox4x32_10(1515U, 1U, 0xFFFFFFFFU, uid_lo, POP_MM, 0U, out_a) ==
                V15_MA_COUNTER_EXHAUSTED,
            "step_idx exhaustion");
    require(v15_ma_philox4x32_10(1515U, 1U, 0U, uid_lo, 5U, 0U, out_a) == V15_MA_INVALID_ARGUMENT,
            "invalid pop_id rejected");
    std::cout << "[PASS] Philox4x32-10 keying (asset_uid, episode_id, step_idx, pop_id) & guards\n";
    ++g_tests_passed;
}

void test_causality_close_px_invariance_and_clocks() {
    auto cfg = make_default_cfg(1U);
    auto a0 = make_default_asset(1001LL);
    auto acc0 = make_default_account();
    auto b1 = make_default_bar(100LL * PRICE_TICK_SCALE, 105LL * PRICE_TICK_SCALE,
                               5'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
    auto b2 = b1;
    b2.close_px_i64 = 50LL * PRICE_TICK_SCALE; // Huge close price mutation!

    V15MaAssetState n1{}, n2{};
    V15MaAccountState acc1{}, acc2{};
    V15MaStepOutput o1{}, o2{};
    require(v15_ma_step_multiagent(&cfg, &a0, &b1, &acc0, &n1, &acc1, &o1) == V15_MA_OK, "step 1");
    require(v15_ma_step_multiagent(&cfg, &a0, &b2, &acc0, &n2, &acc2, &o2) == V15_MA_OK, "step 2");
    require(o1.exec_px_i64 == o2.exec_px_i64, "close_px must NOT affect exec_px");
    require(o1.mm_spread_ppb == o2.mm_spread_ppb && o1.mm_skew_ppb == o2.mm_skew_ppb &&
                o1.predator_frontrun_ppb == o2.predator_frontrun_ppb &&
                o1.momentum_crowd_ppb == o2.momentum_crowd_ppb &&
                o1.meanrev_shift_ppb == o2.meanrev_shift_ppb &&
                o1.liquidator_cascade_ppb == o2.liquidator_cascade_ppb,
            "close_px must NOT affect ANY counterparty population execution pricing!");

    // Future tape availability rejected fail-closed with atomic rollback
    auto bad_bar = b1;
    bad_bar.tape_avail_ts_ns = cfg.bar_open_ts_ns + 1LL;
    V15MaAssetState rb_a = n1;
    V15MaAccountState rb_acc = acc1;
    V15MaStepOutput rb_o = o1;
    require(v15_ma_step_multiagent(&cfg, &a0, &bad_bar, &acc0, &rb_a, &rb_acc, &rb_o) ==
                V15_MA_CAUSALITY_VIOLATION,
            "future tape_avail_ts_ns must fail closed");
    require(std::memcmp(&rb_a, &n1, sizeof(V15MaAssetState)) == 0 &&
                std::memcmp(&rb_acc, &acc1, sizeof(V15MaAccountState)) == 0,
            "atomic rollback on causality violation");

    // Out-of-order clock rejected with atomic rollback
    auto bad_cfg = cfg;
    bad_cfg.step_ts_ns = acc1.last_committed_ts_ns - 1LL;
    bad_cfg.bar_open_ts_ns = bad_cfg.step_ts_ns;
    bad_cfg.bar_close_ts_ns = bad_cfg.step_ts_ns + 1000LL;
    bad_bar.tape_avail_ts_ns = bad_cfg.bar_open_ts_ns;
    require(v15_ma_step_multiagent(&bad_cfg, &n1, &bad_bar, &acc1, &rb_a, &rb_acc, &rb_o) ==
                V15_MA_CLOCK_NON_MONOTONIC,
            "non-monotonic step_ts_ns must fail closed");
    require(std::memcmp(&rb_acc, &acc1, sizeof(V15MaAccountState)) == 0,
            "atomic rollback on clock violation");

    std::cout << "[PASS] Strict causality (0-bit close_px invariance, tape_avail_ts, clock rollback)\n";
    ++g_tests_passed;
}

void test_predator_punishes_naive_twap_vs_adaptive() {
    constexpr int TOTAL_STEPS = 40;
    constexpr int64_t TOTAL_SHARES = 100'000LL * QTY_MICRO_SCALE;
    // Schedule A: Naive uniform TWAP (2,500 shares every single step for 40 steps)
    std::vector<int64_t> twap_sched(TOTAL_STEPS, TOTAL_SHARES / TOTAL_STEPS);
    // Schedule B: Adaptive randomized / paused schedule executing exact same 100,000 shares
    // with pauses breaking same-direction streaks and varied slice sizes.
    std::vector<int64_t> adapt_sched(TOTAL_STEPS, 0LL);
    const std::array<int64_t, 12> chunks = {
        11'000, 3'500, 14'500, 4'000, 12'000, 5'000,
        13'000, 4'500, 11'500, 3'000, 12'500, 5'500};
    int64_t sum_chunks = 0;
    for (std::size_t k = 0; k < chunks.size(); ++k) {
        adapt_sched[k * 3 + 1] = chunks[k] * QTY_MICRO_SCALE; // 2 pause steps between trades!
        sum_chunks += chunks[k] * QTY_MICRO_SCALE;
    }
    require(sum_chunks == TOTAL_SHARES, "adaptive schedule totals 100k shares");

    auto run_sched = [&](const std::vector<int64_t> &sched, i128 &slip_out, int64_t &pred_sum_out) {
        auto cfg = make_default_cfg(1U);
        cfg.prng_jitter_ppb = 0LL; // Pure deterministic comparison
        auto asset = make_default_asset(2026LL, POP_MASK_MM | POP_MASK_PREDATOR);
        auto acc = make_default_account(50'000'000);
        pred_sum_out = 0LL;
        for (int t = 0; t < TOTAL_STEPS; ++t) {
            cfg.step_idx = static_cast<uint32_t>(t);
            cfg.step_ts_ns = 1'700'000'000'000'000'000LL + static_cast<int64_t>(t) * 60'000'000'000LL;
            cfg.bar_open_ts_ns = cfg.step_ts_ns;
            cfg.bar_close_ts_ns = cfg.step_ts_ns + 59'000'000'000LL;
            auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                        sched[static_cast<std::size_t>(t)], cfg.bar_open_ts_ns);
            V15MaAssetState next_a{};
            V15MaAccountState next_acc{};
            V15MaStepOutput out{};
            require(v15_ma_step_multiagent(&cfg, &asset, &bar, &acc, &next_a, &next_acc, &out) ==
                        V15_MA_OK,
                    "sched step ok");
            pred_sum_out += out.predator_frontrun_ppb;
            asset = next_a;
            acc = next_acc;
        }
        require(asset.agent_qty_micro == TOTAL_SHARES, "full 100k shares filled");
        slip_out = acc.realized_slippage_femto.to_i128();
    };

    i128 twap_slip = 0, adapt_slip = 0;
    int64_t twap_pred = 0, adapt_pred = 0;
    run_sched(twap_sched, twap_slip, twap_pred);
    run_sched(adapt_sched, adapt_slip, adapt_pred);

    require(twap_pred > adapt_pred * 2LL, "Predator must heavily front-run naive TWAP");
    require(twap_slip > adapt_slip, "Naive TWAP must incur strictly higher shortfall than adaptive");
    std::cout << "[PASS] POP_PREDATOR front-running: twap_pred_ppb=" << twap_pred
              << " vs adapt_pred_ppb=" << adapt_pred << "\n";
    ++g_tests_passed;
}

void test_momentum_meanrev_liquidator_and_overflow_rollback() {
    auto cfg = make_default_cfg(1U);
    cfg.prng_jitter_ppb = 0LL;

    // 1. Mean-Reversion LP respects strict inventory cap
    {
        cfg.meanrev_inv_limit_micro = 5'000LL * QTY_MICRO_SCALE;
        auto asset = make_default_asset(3001LL, POP_MASK_MEANREV);
        auto acc = make_default_account();
        // +3% upward overshoot vs 100 anchor -> LP sells (negative shift, negative inv delta)
        auto bar = make_default_bar(103LL * PRICE_TICK_SCALE, 103LL * PRICE_TICK_SCALE,
                                    10'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
        V15MaAssetState n1{};
        V15MaAccountState acc1{};
        V15MaStepOutput o1{};
        require(v15_ma_step_multiagent(&cfg, &asset, &bar, &acc, &n1, &acc1, &o1) == V15_MA_OK,
                "meanrev step 1");
        require(o1.meanrev_shift_ppb < 0LL, "LP fades upward overshoot downward");
        require(n1.meanrev_inventory_micro == -5'000LL * QTY_MICRO_SCALE,
                "LP inventory strictly capped at -limit");

        // Second step while LP is saturated at -limit -> LP must step aside (0 shift!)
        cfg.step_idx = 1U;
        cfg.step_ts_ns = acc1.last_committed_ts_ns + 1000LL;
        cfg.bar_open_ts_ns = cfg.step_ts_ns;
        cfg.bar_close_ts_ns = cfg.step_ts_ns + 1000LL;
        bar.tape_avail_ts_ns = cfg.bar_open_ts_ns;
        bar.open_px_i64 = 108LL * PRICE_TICK_SCALE; // still > anchor
        V15MaAssetState n2{};
        V15MaAccountState acc2{};
        V15MaStepOutput o2{};
        require(v15_ma_step_multiagent(&cfg, &n1, &bar, &acc1, &n2, &acc2, &o2) == V15_MA_OK,
                "meanrev step 2");
        require(o2.meanrev_shift_ppb == 0LL, "Saturated LP must supply zero contra-liquidity");
    }

    // 2. Forced Liquidator non-linear convexity on tail drawdown
    {
        auto c2 = make_default_cfg(1U);
        c2.prng_jitter_ppb = 0LL;
        auto asset = make_default_asset(3002LL, POP_MASK_LIQUIDATOR);
        asset.peak_px_i64 = 100LL * PRICE_TICK_SCALE;
        auto acc = make_default_account();

        // 8% drawdown (3% beyond 5% trigger) vs 14% drawdown (9% beyond trigger = 3x excess)
        auto b_mod = make_default_bar(92LL * PRICE_TICK_SCALE, 92LL * PRICE_TICK_SCALE,
                                      -5'000LL * QTY_MICRO_SCALE, c2.bar_open_ts_ns);
        auto b_sev = make_default_bar(86LL * PRICE_TICK_SCALE, 86LL * PRICE_TICK_SCALE,
                                      -5'000LL * QTY_MICRO_SCALE, c2.bar_open_ts_ns);
        V15MaAssetState n_m{}, n_s{};
        V15MaAccountState a_m{}, a_s{};
        V15MaStepOutput o_m{}, o_s{};
        require(v15_ma_step_multiagent(&c2, &asset, &b_mod, &acc, &n_m, &a_m, &o_m) == V15_MA_OK,
                "liq mod");
        require(v15_ma_step_multiagent(&c2, &asset, &b_sev, &acc, &n_s, &a_s, &o_s) == V15_MA_OK,
                "liq sev");
        require(o_m.liquidator_cascade_ppb < 0LL, "liquidator pushes downward");
        // Strictly super-linear: 3x excess drawdown produces > 3x cascade impact!
        require(-o_s.liquidator_cascade_ppb > 3LL * (-o_m.liquidator_cascade_ppb),
                "liquidator cascade must be strictly convex/non-linear");
        require(o_s.mm_spread_ppb > o_m.mm_spread_ppb, "liquidator widens spread in tail stress");
    }

    // 3. Checked overflow rollback (V15_MA_ARITH_OVERFLOW leaves outputs untouched)
    {
        auto c3 = make_default_cfg(1U);
        auto asset = make_default_asset(3003LL);
        asset.agent_qty_micro = std::numeric_limits<int64_t>::max() - 10LL;
        auto acc = make_default_account();
        auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                    100LL * QTY_MICRO_SCALE, c3.bar_open_ts_ns);
        V15MaAssetState sentinel_a = asset;
        V15MaAccountState sentinel_acc = acc;
        V15MaStepOutput sentinel_o{};
        sentinel_o.exec_px_i64 = 123456789LL;
        const auto st = v15_ma_step_multiagent(&c3, &asset, &bar, &acc, &sentinel_a, &sentinel_acc,
                                               &sentinel_o);
        require(st == V15_MA_ARITH_OVERFLOW, "agent_qty overflow must return V15_MA_ARITH_OVERFLOW");
        require(sentinel_o.exec_px_i64 == 123456789LL, "overflow must roll back atomically");
        require(std::memcmp(&sentinel_acc, &acc, sizeof(V15MaAccountState)) == 0,
                "account unchanged on overflow rollback");
    }

    std::cout << "[PASS] POP_MEANREV cap, POP_LIQUIDATOR convex cascade, & overflow atomic rollback\n";
    ++g_tests_passed;
}

void test_mm_toxicity_skew_and_momentum_crowding() {
    auto cfg = make_default_cfg(1U);
    cfg.prng_jitter_ppb = 0LL;

    // 1. POP_MM: OFI toxicity widens spread & negative MM inventory skews quotes upward
    {
        auto asset = make_default_asset(4001LL, POP_MASK_MM);
        auto acc = make_default_account();
        auto b_calm = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                       1'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
        auto b_toxic = b_calm;
        b_toxic.tape_ofi_micro = 80'000LL * QTY_MICRO_SCALE;
        V15MaAssetState nc{}, nt{};
        V15MaAccountState ac{}, at{};
        V15MaStepOutput oc{}, ot{};
        require(v15_ma_step_multiagent(&cfg, &asset, &b_calm, &acc, &nc, &ac, &oc) == V15_MA_OK,
                "mm calm");
        require(v15_ma_step_multiagent(&cfg, &asset, &b_toxic, &acc, &nt, &at, &ot) == V15_MA_OK,
                "mm toxic");
        require(ot.mm_spread_ppb > oc.mm_spread_ppb, "MM widens spread under OFI toxicity");
        require(nc.mm_inventory_micro < 0LL, "MM takes short inventory opposite buyer");

        // Next step: negative MM inventory produces positive quote skew (raising ask against buyer)
        cfg.step_idx = 1U;
        cfg.step_ts_ns = ac.last_committed_ts_ns + 1000LL;
        cfg.bar_open_ts_ns = cfg.step_ts_ns;
        cfg.bar_close_ts_ns = cfg.step_ts_ns + 1000LL;
        b_calm.tape_avail_ts_ns = cfg.bar_open_ts_ns;
        V15MaAssetState nc2{};
        V15MaAccountState ac2{};
        V15MaStepOutput oc2{};
        require(v15_ma_step_multiagent(&cfg, &nc, &b_calm, &ac, &nc2, &ac2, &oc2) == V15_MA_OK,
                "mm step 2");
        require(oc2.mm_skew_ppb > 0LL, "Negative MM inventory produces positive upward quote skew");
    }

    // 2. POP_MOMENTUM: upward breakout induces positive chase & extra crowding when buying WITH it
    {
        auto c2 = make_default_cfg(1U);
        c2.prng_jitter_ppb = 0LL;
        auto asset = make_default_asset(4002LL, POP_MASK_MOMENTUM);
        auto acc = make_default_account();
        auto b_buy = make_default_bar(104LL * PRICE_TICK_SCALE, 104LL * PRICE_TICK_SCALE,
                                      10'000LL * QTY_MICRO_SCALE, c2.bar_open_ts_ns);
        auto b_sell = make_default_bar(104LL * PRICE_TICK_SCALE, 104LL * PRICE_TICK_SCALE,
                                       -10'000LL * QTY_MICRO_SCALE, c2.bar_open_ts_ns);
        V15MaAssetState nb{}, ns{};
        V15MaAccountState ab{}, as{};
        V15MaStepOutput ob{}, os{};
        require(v15_ma_step_multiagent(&c2, &asset, &b_buy, &acc, &nb, &ab, &ob) == V15_MA_OK,
                "mom buy");
        require(v15_ma_step_multiagent(&c2, &asset, &b_sell, &acc, &ns, &as, &os) == V15_MA_OK,
                "mom sell");
        require(ob.momentum_crowd_ppb > os.momentum_crowd_ppb && os.momentum_crowd_ppb > 0LL,
                "Momentum amplifies breakout and adds adverse fill crowding for same-side buyer");
    }

    // 3. INT64_MIN adversarial inputs fail closed cleanly with zero UBSan error
    {
        auto c3 = make_default_cfg(1U);
        auto asset = make_default_asset(4003LL);
        auto acc = make_default_account();
        auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                    std::numeric_limits<int64_t>::min(), c3.bar_open_ts_ns);
        V15MaAssetState na{};
        V15MaAccountState nacc{};
        V15MaStepOutput no{};
        require(v15_ma_step_multiagent(&c3, &asset, &bar, &acc, &na, &nacc, &no) ==
                    V15_MA_ARITH_OVERFLOW,
                "INT64_MIN order rejected");
        bar.agent_order_qty_micro = 1'000LL * QTY_MICRO_SCALE;
        asset.ewma_order_sign_q32 = std::numeric_limits<int64_t>::min();
        require(v15_ma_step_multiagent(&c3, &asset, &bar, &acc, &na, &nacc, &no) ==
                    V15_MA_ARITH_OVERFLOW,
                "INT64_MIN ewma_order_sign rejected");
    }

    std::cout << "[PASS] POP_MM toxicity/skew, POP_MOMENTUM crowding, & INT64_MIN UBSan guards\n";
    ++g_tests_passed;
}

void test_500_step_rollout_throughput_and_digest() {
    constexpr uint32_t N_ASSETS = 4U;
    constexpr uint32_t N_STEPS = 500U;
    auto cfg = make_default_cfg(N_ASSETS);
    std::vector<V15MaAssetState> assets(N_ASSETS);
    for (uint32_t i = 0; i < N_ASSETS; ++i) {
        assets[i] = make_default_asset(10'000LL + static_cast<int64_t>(i));
    }
    auto acc = make_default_account(25'000'000);
    std::vector<V15MaAssetState> next_assets(N_ASSETS);
    std::vector<V15MaStepOutput> outputs(N_ASSETS);
    V15MaAccountState next_acc{};

    Sha256 traj_hash;
    const auto t_start = std::chrono::steady_clock::now();
    for (uint32_t step = 0; step < N_STEPS; ++step) {
        cfg.step_idx = step;
        cfg.step_ts_ns = 1'700'000'000'000'000'000LL + static_cast<int64_t>(step) * 60'000'000'000LL;
        cfg.bar_open_ts_ns = cfg.step_ts_ns;
        cfg.bar_close_ts_ns = cfg.step_ts_ns + 59'000'000'000LL;

        std::vector<V15MaBarInput> bars(N_ASSETS);
        for (uint32_t i = 0; i < N_ASSETS; ++i) {
            const int64_t wave = ((static_cast<int64_t>(step + i * 7U) % 21LL) - 10LL) * 500'000'000LL;
            const int64_t opx = 100LL * PRICE_TICK_SCALE + wave;
            const int64_t cpx = opx + (((step % 3U) == 0U) ? 250'000'000LL : -150'000'000LL);
            const int64_t qty =
                (((step + i) % 5U) == 0U)
                    ? 0LL
                    : ((((step / 4U + i) % 2U) == 0U) ? 1'500LL : -1'200LL) * QTY_MICRO_SCALE;
            bars[i] = make_default_bar(opx, cpx, qty, cfg.bar_open_ts_ns);
            bars[i].tape_ofi_micro = (((step + i) % 2U) == 0U ? 1LL : -1LL) * 4'000LL * QTY_MICRO_SCALE;
        }
        const auto st = v15_ma_step_multiagent(&cfg, assets.data(), bars.data(), &acc,
                                               next_assets.data(), &next_acc, outputs.data());
        require(st == V15_MA_OK, "500-step rollout ok");
        uint8_t step_dig[32]{};
        v15_ma_sha256_state_digest(N_ASSETS, next_assets.data(), &next_acc, outputs.data(),
                                   step_dig);
        traj_hash.update(step_dig, 32U);
        assets.swap(next_assets);
        acc = next_acc;
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double us_per_step =
        static_cast<double>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t_start).count()) /
        (1000.0 * static_cast<double>(N_STEPS));
    const auto final_dig = traj_hash.finalize();
    std::cout << "[PASS] 500-step x 4-asset multi-agent rollout: sha256="
              << hex32(final_dig.data()) << " (" << std::fixed << std::setprecision(2)
              << us_per_step << " us/step)\n";
    ++g_tests_passed;
}

void test_pass1b_abi_reserved_streak_counter_and_2asset_rollback() {
    // 1. P1-B4-1: UINT32_MAX same_dir_streak saturates cleanly to 1,000,000U without wrap
    {
        auto cfg = make_default_cfg(1U);
        auto asset = make_default_asset(6001LL);
        asset.same_dir_streak = std::numeric_limits<uint32_t>::max();
        asset.last_order_sign = 1;
        auto acc = make_default_account();
        auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                    1'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
        V15MaAssetState na{};
        V15MaAccountState nacc{};
        V15MaStepOutput no{};
        require(v15_ma_step_multiagent(&cfg, &asset, &bar, &acc, &na, &nacc, &no) == V15_MA_OK,
                "UINT32_MAX streak step ok");
        require(na.same_dir_streak == 1'000'000U,
                "UINT32_MAX same_dir_streak must saturate to 1,000,000U without wrapping to 0");
    }

    // 2. P1-B4-2: Nonzero reserved padding bytes & non-{0,1} has_committed_ts fail closed
    {
        auto cfg = make_default_cfg(1U);
        auto asset = make_default_asset(6002LL);
        auto acc = make_default_account();
        auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                    1'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
        V15MaAssetState na{};
        V15MaAccountState nacc{};
        V15MaStepOutput no{};

        auto bad_a = asset;
        bad_a.reserved0 = 1U;
        require(v15_ma_step_multiagent(&cfg, &bad_a, &bar, &acc, &na, &nacc, &no) ==
                    V15_MA_INVALID_ARGUMENT,
                "nonzero asset.reserved0 rejected");

        for (std::size_t k = 0; k < sizeof(bar.reserved); ++k) {
            auto bad_b = bar;
            bad_b.reserved[k] = 0x5AU;
            require(v15_ma_step_multiagent(&cfg, &asset, &bad_b, &acc, &na, &nacc, &no) ==
                        V15_MA_INVALID_ARGUMENT,
                    "nonzero bar.reserved[k] rejected");
        }
        for (std::size_t k = 0; k < sizeof(acc.reserved); ++k) {
            auto bad_acc = acc;
            bad_acc.reserved[k] = 0x01U;
            require(v15_ma_step_multiagent(&cfg, &asset, &bar, &bad_acc, &na, &nacc, &no) ==
                        V15_MA_INVALID_ARGUMENT,
                    "nonzero account.reserved[k] rejected");
        }
        auto bad_flag = acc;
        bad_flag.has_committed_ts = 2U;
        require(v15_ma_step_multiagent(&cfg, &asset, &bar, &bad_flag, &na, &nacc, &no) ==
                    V15_MA_INVALID_ARGUMENT,
                "non-boolean has_committed_ts=2 rejected");
    }

    // 3. P1-B4-3: Step counter continuity enforced against prev_account.next_step_idx
    {
        auto cfg = make_default_cfg(1U);
        auto asset = make_default_asset(6003LL);
        auto acc = make_default_account();
        acc.has_committed_ts = 1U;
        acc.last_committed_ts_ns = cfg.step_ts_ns - 1'000LL;
        acc.next_step_idx = 17ULL;
        auto bar = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                    1'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns);
        V15MaAssetState na{};
        V15MaAccountState nacc{};
        V15MaStepOutput no{};
        cfg.step_idx = 0U; // Reused Philox counter!
        require(v15_ma_step_multiagent(&cfg, &asset, &bar, &acc, &na, &nacc, &no) ==
                    V15_MA_CLOCK_NON_MONOTONIC,
                "mismatched step_idx != next_step_idx must fail closed");
        cfg.step_idx = 17U;
        require(v15_ma_step_multiagent(&cfg, &asset, &bar, &acc, &na, &nacc, &no) == V15_MA_OK,
                "exact next_step_idx=17 succeeds");
        require(nacc.next_step_idx == 18ULL, "next_step_idx advances to 18");
    }

    // 4. P1-B4-16: Raw 2-asset atomic rollback (asset 0 succeeds, asset 1 fails -> 0/648B changed)
    {
        auto cfg = make_default_cfg(2U);
        V15MaAssetState prev_a[2] = {make_default_asset(6010LL), make_default_asset(6011LL)};
        prev_a[1].agent_qty_micro = std::numeric_limits<int64_t>::max() - 5LL;
        auto acc = make_default_account();
        V15MaBarInput bars[2] = {
            make_default_bar(100LL * PRICE_TICK_SCALE, 101LL * PRICE_TICK_SCALE,
                             2'000LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns),
            make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                             100LL * QTY_MICRO_SCALE, cfg.bar_open_ts_ns),
        };

        V15MaAssetState out_a[2]{};
        V15MaAccountState out_acc{};
        V15MaStepOutput out_s[2]{};
        std::memset(out_a, 0xA5, sizeof(out_a));
        std::memset(&out_acc, 0xA5, sizeof(out_acc));
        std::memset(out_s, 0xA5, sizeof(out_s));

        V15MaAssetState snap_a[2]{};
        V15MaAccountState snap_acc{};
        V15MaStepOutput snap_s[2]{};
        std::memcpy(snap_a, out_a, sizeof(out_a));
        std::memcpy(&snap_acc, &out_acc, sizeof(out_acc));
        std::memcpy(snap_s, out_s, sizeof(out_s));

        // Failure case A: overflow on asset 1 AFTER asset 0 succeeds
        const auto st1 =
            v15_ma_step_multiagent(&cfg, prev_a, bars, &acc, out_a, &out_acc, out_s);
        require(st1 == V15_MA_ARITH_OVERFLOW, "2-asset overflow on asset 1 fails closed");
        require(std::memcmp(out_a, snap_a, sizeof(out_a)) == 0, "0 asset bytes modified");
        require(std::memcmp(&out_acc, &snap_acc, sizeof(out_acc)) == 0, "0 account bytes modified");
        require(std::memcmp(out_s, snap_s, sizeof(out_s)) == 0, "0 output bytes modified");

        // Failure case B: late tape on asset 1 AFTER asset 0 succeeds
        prev_a[1].agent_qty_micro = 0LL;
        bars[1].tape_avail_ts_ns = cfg.bar_open_ts_ns + 1LL;
        const auto st2 =
            v15_ma_step_multiagent(&cfg, prev_a, bars, &acc, out_a, &out_acc, out_s);
        require(st2 == V15_MA_CAUSALITY_VIOLATION, "2-asset late tape on asset 1 fails closed");
        require(std::memcmp(out_a, snap_a, sizeof(out_a)) == 0, "0 asset bytes modified (tape)");
        require(std::memcmp(&out_acc, &snap_acc, sizeof(out_acc)) == 0, "0 acct bytes modified");
        require(std::memcmp(out_s, snap_s, sizeof(out_s)) == 0, "0 output bytes modified (tape)");
    }

    // 5. Pass 3B P0-B4-2: Explicit presence bits & validated clocks (even at INT64_MAX open/close!)
    {
        auto cfg_max = make_default_cfg(1U);
        cfg_max.step_ts_ns = std::numeric_limits<int64_t>::max();
        cfg_max.bar_open_ts_ns = std::numeric_limits<int64_t>::max();
        cfg_max.bar_close_ts_ns = std::numeric_limits<int64_t>::max();
        auto a = make_default_asset(6020LL);
        auto acc = make_default_account();
        V15MaAssetState na{};
        V15MaAccountState nacc{};
        V15MaStepOutput no{};

        // Missing tape presence bit with nonzero OFI MUST fail even when open/close == INT64_MAX!
        auto b_miss_ofi = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                           100LL * QTY_MICRO_SCALE, cfg_max.bar_open_ts_ns);
        b_miss_ofi.tape_ofi_micro = 50LL * QTY_MICRO_SCALE;
        b_miss_ofi.clock_presence_flags &= ~V15_MA_CLK_TAPE_PRESENT;
        require(v15_ma_step_multiagent(&cfg_max, &a, &b_miss_ofi, &acc, &na, &nacc, &no) ==
                    V15_MA_CAUSALITY_VIOLATION,
                "missing tape presence at INT64_MAX must fail closed");

        // Missing or late prev_close / adv / sigma clocks MUST fail closed!
        auto cfg_norm = make_default_cfg(1U);
        auto b_ok = make_default_bar(100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE,
                                     100LL * QTY_MICRO_SCALE, cfg_norm.bar_open_ts_ns);
        auto b_late_adv = b_ok;
        b_late_adv.adv_avail_ts_ns = cfg_norm.bar_open_ts_ns + 1LL;
        require(v15_ma_step_multiagent(&cfg_norm, &a, &b_late_adv, &acc, &na, &nacc, &no) ==
                    V15_MA_CAUSALITY_VIOLATION,
                "late adv_avail_ts_ns must fail closed");

        auto b_miss_sig = b_ok;
        b_miss_sig.clock_presence_flags &= ~V15_MA_CLK_SIGMA_PRESENT;
        require(v15_ma_step_multiagent(&cfg_norm, &a, &b_miss_sig, &acc, &na, &nacc, &no) ==
                    V15_MA_CAUSALITY_VIOLATION,
                "missing sigma presence bit must fail closed");

        auto b_late_pc = b_ok;
        b_late_pc.prev_close_avail_ts_ns = cfg_norm.bar_open_ts_ns + 1LL;
        require(v15_ma_step_multiagent(&cfg_norm, &a, &b_late_pc, &acc, &na, &nacc, &no) ==
                    V15_MA_CAUSALITY_VIOLATION,
                "late prev_close_avail_ts_ns must fail closed");

        auto b_bad_flag = b_ok;
        b_bad_flag.clock_presence_flags |= (1U << 7);
        require(v15_ma_step_multiagent(&cfg_norm, &a, &b_bad_flag, &acc, &na, &nacc, &no) ==
                    V15_MA_INVALID_ARGUMENT,
                "unknown clock_presence_flags bit must fail closed");
    }

    std::cout << "[PASS] Pass 1B/3B ABI reserved bytes, presence clocks, UINT32_MAX streak, & 2-asset 0/648B rollback\n";
    ++g_tests_passed;
}

} // namespace

int main() {
    test_abi_layout_zero_padding();
    test_philox_keying_and_exhaustion();
    test_causality_close_px_invariance_and_clocks();
    test_predator_punishes_naive_twap_vs_adaptive();
    test_momentum_meanrev_liquidator_and_overflow_rollback();
    test_mm_toxicity_skew_and_momentum_crowding();
    test_500_step_rollout_throughput_and_digest();
    test_pass1b_abi_reserved_streak_counter_and_2asset_rollback();
    std::cout << "ALL " << g_tests_passed << " V15 MULTI-AGENT NATIVE TESTS PASSED!\n";
    return 0;
}
