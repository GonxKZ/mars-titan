#include "v15_rollout_soa.hpp"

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
using namespace mars_titan::v15::rollout;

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

void test_abi_layout_and_openmp_flag() {
    V15RolloutAbiLayout lay{};
    v15_rollout_soa_get_abi_layout(&lay);
    require(lay.sizeof_world_config == 64U && lay.alignof_world_config == 8U,
            "V15RolloutWorldConfig ABI");
    require(lay.sizeof_exec_params == 24U && lay.alignof_exec_params == 4U,
            "V15RolloutExecParams ABI");
    require(lay.sizeof_bar_views == 31U * sizeof(void *), "V15RolloutSoABarViews ABI");
    require(lay.sizeof_policy_views == 5U * sizeof(void *) + 8U, "V15RolloutPolicyViews ABI");
    require(lay.sizeof_outputs == 14U * sizeof(void *), "V15RolloutSoAOutputs ABI");
    require(lay.offsetof_world_cfg_max_w == 32U, "world_cfg max_abs_weight_f64 offset");
    require(lay.offsetof_world_cfg_seed == 48U, "world_cfg world_seed offset");
    require(lay.offsetof_world_cfg_fm8 == 63U, "world_cfg fm8 offset");
    require(lay.offsetof_exec_shared_clocks == 16U, "exec shared_clocks offset");
    require(lay.offsetof_policy_n_features == 5U * sizeof(void *), "policy n_features offset");
    require(lay.offsetof_outputs_sha256 == 4U * sizeof(void *), "outputs sha256 offset");
    require(lay.offsetof_outputs_world_status == 13U * sizeof(void *), "outputs status offset");
#if defined(_OPENMP)
    require(lay.openmp_enabled == 1U, "OpenMP must be reported enabled when compiled with -fopenmp");
#endif
    std::cout << "[PASS] Rollout SoA C ABI natural alignment & OpenMP flag (openmp="
              << lay.openmp_enabled << ")\n";
    ++g_tests_passed;
}

void test_canonical_10step_golden_sha256_parity() {
    constexpr const char *EXPECTED_GOLDEN_HEX =
        "08152b1b39337f940b8b9426778da1e31e140e376241565ee6d422eb0de2fd77";
    constexpr uint32_t B = 8U;
    constexpr uint32_t T = 10U;
    constexpr uint32_t N = 3U;

    // 1. Reference single-step v15_step_world_v3 trajectory
    std::array<V15AssetStateV3, N> ref_state{};
    std::array<V15FlatBookL2, N> ref_books{};
    ref_state[0].asset_uid = 0x062692a32fc91f0eLL;
    ref_state[0].lot_size_micro = QTY_MICRO_SCALE;
    ref_state[0].market_id = V15_MARKET_US_EQ;

    ref_state[1].asset_uid = 0x21038f169b17844fLL;
    ref_state[1].lot_size_micro = 100LL * QTY_MICRO_SCALE;
    ref_state[1].market_id = V15_MARKET_CN_A;
    ref_state[1].board_type = V15_CN_BOARD_MAIN;
    ref_state[1].odd_lot_exit = 1U;

    ref_state[2].asset_uid = 0x3f0e9d856d9bd15cLL;
    ref_state[2].lot_size_micro = 1LL;
    ref_state[2].market_id = V15_MARKET_CRYPTO_24X7;

    V15AccountStateV3 ref_acc{};
    ref_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);

    // Prepare SoA arrays (shared_clocks=1, shared_bars=1, per_world_actions=0)
    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    std::vector<int64_t> prev_px(T * N), open_px(T * N), close_px(T * N);
    std::vector<int64_t> adv(T * N), sigma(T * N), comm(T * N), sell_tax(T * N);
    std::vector<int64_t> borrow(T * N), funding(T * N), div_px(T * N), pay_div_px(T * N);
    std::vector<int64_t> target_qty(T * N);
    std::vector<uint64_t> ex_id(T * N), pay_id(T * N);
    std::vector<uint16_t> trad_bits(T * N, TRAD_BITS_DEFAULT_OPEN);
    std::vector<uint8_t> uptick(T * N, 1U), new_day(T * N, 1U), has_bk(T * N, 1U);
    std::vector<int64_t> bid_px(T * N), bid_qty(T * N), ask_px(T * N), ask_qty(T * N);

    std::vector<V15I128Wire> ref_nav_f(T), ref_cash_f(T), ref_cost_f(T);
    std::vector<int64_t> ref_pos(T * N), ref_exec_qty(T * N);
    std::vector<uint32_t> ref_reason(T * N);

    std::array<V15AssetStateV3, N> cur_ref = ref_state;
    std::array<V15FlatBookL2, N> cur_ref_bk = ref_books;
    V15AccountStateV3 cur_ref_acc = ref_acc;
    Sha256 ref_traj;

    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'700'000'000'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
        open_ts[t] = dec_ts[t] + 1'000'000'000LL;
        close_ts[t] = open_ts[t] + 23'400'000'000'000LL;

        V15StepConfigV3 cfg{};
        cfg.decision_ts_ns = dec_ts[t];
        cfg.open_ts_ns = open_ts[t];
        cfg.close_ts_ns = close_ts[t];
        cfg.world_seed = 42U;
        cfg.env_id = 3U;
        cfg.step_idx = t;
        cfg.n_assets = N;
        cfg.rho_ow_step_q32 = LN2_Q32;
        cfg.rho_refill_q32 = Q32_ONE / 100ULL;
        cfg.ow_lambda_trans_q32 = Q32_ONE / 2ULL;
        cfg.ow_lambda_perm_q32 = Q32_ONE / 4ULL;

        std::array<V15BarInputV3, N> step_b{};
        for (uint32_t i = 0U; i < N; ++i) {
            const std::size_t idx = static_cast<std::size_t>(t) * N + i;
            prev_px[idx] = (50LL + static_cast<int64_t>(i * 20U + t)) * PRICE_TICK_SCALE;
            open_px[idx] = prev_px[idx] + 100'000'000LL;
            close_px[idx] = open_px[idx] + ((t % 2U == 0U) ? 250'000'000LL : -150'000'000LL);
            adv[idx] = 5'000'000LL * QTY_MICRO_SCALE;
            sigma[idx] = Q32_ONE / 40ULL;
            comm[idx] = 200'000LL;
            sell_tax[idx] = (i == 1U) ? 500'000LL : 0LL;
            borrow[idx] = (i == 0U) ? 100'000LL : 0LL;
            funding[idx] = (i == 2U) ? 100'000LL : 0LL;
            div_px[idx] = (i == 0U && t == 2U) ? 500'000'000LL : 0LL;
            ex_id[idx] = (i == 0U && t == 2U) ? 7701ULL : 0ULL;
            pay_div_px[idx] = (i == 0U && t == 5U) ? 500'000'000LL : 0LL;
            pay_id[idx] = (i == 0U && t == 5U) ? 7701ULL : 0ULL;
            target_qty[idx] = ((t % 2U == 0U) ? 200LL : -100LL) * QTY_MICRO_SCALE;
            bid_px[idx] = open_px[idx] - 10'000'000LL;
            bid_qty[idx] = 500LL * QTY_MICRO_SCALE;
            ask_px[idx] = open_px[idx] + 10'000'000LL;
            ask_qty[idx] = 500LL * QTY_MICRO_SCALE;

            step_b[i].prev_close_px_i64 = prev_px[idx];
            step_b[i].open_px_i64 = open_px[idx];
            step_b[i].close_px_i64 = close_px[idx];
            step_b[i].adv_micro = adv[idx];
            step_b[i].sigma_q32 = sigma[idx];
            step_b[i].commission_ppb = comm[idx];
            step_b[i].sell_tax_ppb = sell_tax[idx];
            step_b[i].borrow_rate_ppb = borrow[idx];
            step_b[i].funding_rate_ppb = funding[idx];
            step_b[i].dividend_px_i64 = div_px[idx];
            step_b[i].ex_corp_event_id = ex_id[idx];
            step_b[i].pay_dividend_px_i64 = pay_div_px[idx];
            step_b[i].pay_corp_event_id = pay_id[idx];
            step_b[i].target_delta_qty_micro = target_qty[idx];
            step_b[i].bar_tradability_bits = trad_bits[idx];
            step_b[i].uptick_flag = uptick[idx];
            step_b[i].new_session_day = new_day[idx];
            step_b[i].has_book_l2 = has_bk[idx];

            cur_ref_bk[i].bid_px_i64[0] = bid_px[idx];
            cur_ref_bk[i].bid_qty_i64[0] = bid_qty[idx];
            cur_ref_bk[i].ask_px_i64[0] = ask_px[idx];
            cur_ref_bk[i].ask_qty_i64[0] = ask_qty[idx];
            cur_ref_bk[i].last_ts_ns = open_ts[t];
        }
        std::array<V15AssetStateV3, N> nxt_a{};
        V15AccountStateV3 nxt_acc{};
        std::array<V15TradeOutputV3, N> tr{};
        require(v15_step_world_v3(&cfg, cur_ref.data(), step_b.data(), &cur_ref_acc,
                                  cur_ref_bk.data(), nxt_a.data(), &nxt_acc, tr.data()) ==
                    V15_SIM_OK,
                "reference step ok");
        uint8_t sd[32];
        v15_sha256_full_state_digest(N, nxt_a.data(), &nxt_acc, tr.data(), cur_ref_bk.data(), sd);
        ref_traj.update(sd, 32U);

        ref_nav_f[t] = nxt_acc.nav_femto;
        ref_cash_f[t] = nxt_acc.cash_femto;
        const i128 sc = (nxt_acc.fees_femto.to_i128() - cur_ref_acc.fees_femto.to_i128()) +
                        (nxt_acc.realized_impact_femto.to_i128() -
                         cur_ref_acc.realized_impact_femto.to_i128());
        ref_cost_f[t] = V15I128Wire::from_i128(sc);
        for (uint32_t i = 0U; i < N; ++i) {
            ref_pos[t * N + i] = nxt_a[i].qty_micro;
            ref_exec_qty[t * N + i] = tr[i].exec_qty_micro;
            ref_reason[t * N + i] = tr[i].reason;
        }
        cur_ref = nxt_a;
        cur_ref_acc = nxt_acc;
    }
    const auto ref_dig = ref_traj.finalize();
    require(hex32(ref_dig.data()) == EXPECTED_GOLDEN_HEX, "reference canonical SHA-256 golden");

    // 2. Replicate across B=8 parallel worlds in ONE zero-copy SoA call!
    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15FlatBookL2> init_books(B * N);
    std::vector<V15AccountStateV3> init_accounts(B, ref_acc);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    for (uint32_t w = 0U; w < B; ++w) {
        std::copy(ref_state.begin(), ref_state.end(), init_assets.begin() + w * N);
        std::copy(ref_books.begin(), ref_books.end(), init_books.begin() + w * N);
        wcfgs[w].rho_ow_step_q32 = LN2_Q32;
        wcfgs[w].rho_refill_q32 = Q32_ONE / 100ULL;
        wcfgs[w].ow_lambda_trans_q32 = Q32_ONE / 2ULL;
        wcfgs[w].ow_lambda_perm_q32 = Q32_ONE / 4ULL;
        wcfgs[w].world_seed = 42U;
        wcfgs[w].env_id = 3U;
        wcfgs[w].initial_step_idx = 0U;
        wcfgs[w].strict_depl_overflow = 0U;
        wcfgs[w].action_mode = V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO;
        wcfgs[w].enforce_mode_a_seal = 1U; // 1.7e18 < 1.7040672e18 -> valid Mode A!
        wcfgs[w].enforce_fm8_single_market = 0U;
    }

    V15RolloutExecParams params{};
    params.n_worlds = B;
    params.n_steps = T;
    params.n_assets = N;
    params.num_threads = 8U;
    params.shared_clocks = 1U;
    params.shared_bars = 1U;
    params.per_world_actions = 0U;
    params.book_update_last_ts = 1U;

    V15RolloutSoABarViews bv{};
    bv.decision_ts_ns = dec_ts.data();
    bv.open_ts_ns = open_ts.data();
    bv.close_ts_ns = close_ts.data();
    bv.prev_close_px_i64 = prev_px.data();
    bv.open_px_i64 = open_px.data();
    bv.close_px_i64 = close_px.data();
    bv.adv_micro = adv.data();
    bv.sigma_q32 = sigma.data();
    bv.dividend_px_i64 = div_px.data();
    bv.pay_dividend_px_i64 = pay_div_px.data();
    bv.borrow_rate_ppb = borrow.data();
    bv.funding_rate_ppb = funding.data();
    bv.sell_tax_ppb = sell_tax.data();
    bv.commission_ppb = comm.data();
    bv.target_delta_qty_micro = target_qty.data();
    bv.ex_corp_event_id = ex_id.data();
    bv.pay_corp_event_id = pay_id.data();
    bv.bar_tradability_bits = trad_bits.data();
    bv.uptick_flag = uptick.data();
    bv.new_session_day = new_day.data();
    bv.has_book_l2 = has_bk.data();
    bv.book_top_bid_px_i64 = bid_px.data();
    bv.book_top_bid_qty_i64 = bid_qty.data();
    bv.book_top_ask_px_i64 = ask_px.data();
    bv.book_top_ask_qty_i64 = ask_qty.data();

    std::vector<double> out_nav(B * T), out_cash(B * T), out_costs(B * T);
    std::vector<int64_t> out_pos(B * T * N), out_eq(B * T * N);
    std::vector<uint32_t> out_rsn(B * T * N);
    std::vector<uint8_t> out_sha(B * 32U);
    std::vector<V15I128Wire> out_nav_f(B * T), out_cash_f(B * T), out_cost_f(B * T);
    std::vector<V15AssetStateV3> out_fa(B * N);
    std::vector<V15AccountStateV3> out_facc(B);
    std::vector<V15FlatBookL2> out_fbk(B * N);
    std::vector<int32_t> out_wst(B, -1);

    V15RolloutSoAOutputs outs{};
    outs.out_nav = out_nav.data();
    outs.out_cash = out_cash.data();
    outs.out_positions = out_pos.data();
    outs.out_step_costs = out_costs.data();
    outs.out_sha256_per_world = out_sha.data();
    outs.out_exec_qty_micro = out_eq.data();
    outs.out_exec_reason = out_rsn.data();
    outs.out_nav_femto = out_nav_f.data();
    outs.out_cash_femto = out_cash_f.data();
    outs.out_step_costs_femto = out_cost_f.data();
    outs.out_final_assets = out_fa.data();
    outs.out_final_accounts = out_facc.data();
    outs.out_final_books = out_fbk.data();
    outs.out_world_status = out_wst.data();

    const int32_t st = v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                               init_accounts.data(), init_books.data(), &bv,
                                               nullptr, &outs);
    require(st == V15_SIM_OK, "SoA canonical 10-step rollout returned OK");

    for (uint32_t w = 0U; w < B; ++w) {
        require(out_wst[w] == V15_SIM_OK, "per-world status OK");
        const std::string got_hex = hex32(&out_sha[w * 32U]);
        require(got_hex == EXPECTED_GOLDEN_HEX,
                "0-bit golden SHA-256 08152b1b... mismatch on SoA world!");
        for (uint32_t t = 0U; t < T; ++t) {
            require(out_nav_f[w * T + t].lo == ref_nav_f[t].lo &&
                        out_nav_f[w * T + t].hi == ref_nav_f[t].hi,
                    "0-bit nav_femto parity");
            require(out_cash_f[w * T + t].lo == ref_cash_f[t].lo &&
                        out_cash_f[w * T + t].hi == ref_cash_f[t].hi,
                    "0-bit cash_femto parity");
            require(out_cost_f[w * T + t].lo == ref_cost_f[t].lo &&
                        out_cost_f[w * T + t].hi == ref_cost_f[t].hi,
                    "0-bit step_costs_femto parity");
            for (uint32_t i = 0U; i < N; ++i) {
                const std::size_t off = (w * T + t) * N + i;
                require(out_pos[off] == ref_pos[t * N + i], "0-bit positions parity");
                require(out_eq[off] == ref_exec_qty[t * N + i], "0-bit exec_qty parity");
                require(out_rsn[off] == ref_reason[t * N + i], "0-bit exec_reason parity");
            }
        }
        require(std::memcmp(&out_facc[w], &cur_ref_acc, sizeof(V15AccountStateV3)) == 0,
                "0-bit final account parity");
        require(std::memcmp(&out_fa[w * N], cur_ref.data(), N * sizeof(V15AssetStateV3)) == 0,
                "0-bit final assets parity");
        require(std::memcmp(&out_fbk[w * N], cur_ref_bk.data(), N * sizeof(V15FlatBookL2)) == 0,
                "0-bit final books parity");
    }

    std::cout << "[PASS] Canonical 10-step 0-bit golden SHA-256 parity across B=" << B
              << " worlds (" << EXPECTED_GOLDEN_HEX << ")\n";
    ++g_tests_passed;
}

void test_omp_thread_invariance_mixed_modes() {
    constexpr uint32_t B = 16U;
    constexpr uint32_t T = 64U;
    constexpr uint32_t N = 6U;
    constexpr uint32_t F = 4U;

    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15FlatBookL2> init_books(B * N);
    std::vector<V15AccountStateV3> init_accounts(B);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    std::vector<int32_t> fm8_ids(B * N);

    for (uint32_t w = 0U; w < B; ++w) {
        init_accounts[w].cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(500'000LL + w * 10'000LL) * FEMTO_SCALE);
        init_accounts[w].nav_femto = init_accounts[w].cash_femto;
        wcfgs[w].rho_ow_step_q32 = LN2_Q32;
        wcfgs[w].rho_refill_q32 = Q32_ONE / 100ULL;
        wcfgs[w].ow_lambda_trans_q32 = Q32_ONE / 4ULL;
        wcfgs[w].ow_lambda_perm_q32 = Q32_ONE / 8ULL;
        wcfgs[w].max_abs_weight_f64 = 0.25;
        wcfgs[w].gross_leverage_cap_f64 = 0.80;
        wcfgs[w].world_seed = 100U + w;
        wcfgs[w].env_id = w;
        wcfgs[w].initial_step_idx = w * 10U;
        wcfgs[w].action_mode = static_cast<uint8_t>(w % 3U); // Mix DIRECT, TARGET_W, LINEAR!
        wcfgs[w].enforce_mode_a_seal = 1U;
        for (uint32_t i = 0U; i < N; ++i) {
            auto &a = init_assets[w * N + i];
            const uint8_t m = static_cast<uint8_t>((i % 3U) + 1U);
            a.asset_uid = static_cast<int64_t>((w + 1U) * 1000U + i);
            a.market_id = m;
            a.lot_size_micro = (m == V15_MARKET_CN_A) ? 100LL * QTY_MICRO_SCALE : QTY_MICRO_SCALE;
            a.board_type = (m == V15_MARKET_CN_A) ? static_cast<uint8_t>(V15_CN_BOARD_MAIN) : uint8_t{0U};
            a.odd_lot_exit = (m == V15_MARKET_CN_A) ? 1U : 0U;
            fm8_ids[w * N + i] = static_cast<int32_t>(m);
        }
    }

    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    std::vector<int64_t> prev_px(T * N), open_px(T * N), close_px(T * N);
    std::vector<int64_t> adv(T * N, 2'000'000LL * QTY_MICRO_SCALE);
    std::vector<int64_t> sigma(T * N, Q32_ONE / 50ULL);
    std::vector<int64_t> comm(T * N, 150'000LL);
    std::vector<int64_t> target_qty(B * T * N);
    std::vector<uint8_t> has_bk(T * N, 1U);
    std::vector<int64_t> bid_px(T * N), bid_qty(T * N, 1000LL * QTY_MICRO_SCALE);
    std::vector<int64_t> ask_px(T * N), ask_qty(T * N, 1000LL * QTY_MICRO_SCALE);

    std::vector<double> target_w(B * T * N);
    std::vector<double> features(T * N * F);
    std::vector<double> pol_w(B * F);
    std::vector<double> pol_b(B);

    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
        open_ts[t] = dec_ts[t] + 1'000'000'000LL;
        close_ts[t] = open_ts[t] + 20'000'000'000'000LL;
        for (uint32_t i = 0U; i < N; ++i) {
            const std::size_t idx = t * N + i;
            prev_px[idx] = (40LL + static_cast<int64_t>(i * 15U + (t % 7U))) * PRICE_TICK_SCALE;
            open_px[idx] = prev_px[idx] + 50'000'000LL;
            close_px[idx] = open_px[idx] + ((t % 3U == 0U) ? 200'000'000LL : -100'000'000LL);
            bid_px[idx] = open_px[idx] - 5'000'000LL;
            ask_px[idx] = open_px[idx] + 5'000'000LL;
            for (uint32_t f = 0U; f < F; ++f) {
                features[idx * F + f] = 0.1 * static_cast<double>((t + i + f) % 9U) - 0.4;
            }
        }
    }
    for (uint32_t w = 0U; w < B; ++w) {
        pol_b[w] = 0.01 * static_cast<double>(w) - 0.05;
        for (uint32_t f = 0U; f < F; ++f) {
            pol_w[w * F + f] = 0.25 * static_cast<double>((w + f) % 5U) - 0.5;
        }
        for (uint32_t t = 0U; t < T; ++t) {
            for (uint32_t i = 0U; i < N; ++i) {
                const std::size_t idx = (w * T + t) * N + i;
                target_qty[idx] =
                    (((w + t + i) % 2U == 0U) ? 100LL : -100LL) * QTY_MICRO_SCALE;
                target_w[idx] = 0.12 * static_cast<double>(static_cast<int>((w + t + i) % 5U) - 2);
            }
        }
    }

    auto run_with_threads = [&](uint32_t nt, std::vector<double> &nav, std::vector<double> &cash,
                                std::vector<int64_t> &pos, std::vector<double> &costs,
                                std::vector<uint8_t> &sha) {
        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.num_threads = nt;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;
        params.per_world_actions = 1U;
        params.book_update_last_ts = 1U;

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = prev_px.data();
        bv.open_px_i64 = open_px.data();
        bv.close_px_i64 = close_px.data();
        bv.adv_micro = adv.data();
        bv.sigma_q32 = sigma.data();
        bv.commission_ppb = comm.data();
        bv.target_delta_qty_micro = target_qty.data();
        bv.has_book_l2 = has_bk.data();
        bv.book_top_bid_px_i64 = bid_px.data();
        bv.book_top_bid_qty_i64 = bid_qty.data();
        bv.book_top_ask_px_i64 = ask_px.data();
        bv.book_top_ask_qty_i64 = ask_qty.data();

        V15RolloutPolicyViews pv{};
        pv.target_weights_f64 = target_w.data();
        pv.features_f64 = features.data();
        pv.policy_weights_f64 = pol_w.data();
        pv.policy_bias_f64 = pol_b.data();
        pv.fm8_partition_ids = fm8_ids.data();
        pv.n_features = F;
        pv.use_softsign = 1U;
        pv.shared_features = 1U;

        nav.assign(B * T, 0.0);
        cash.assign(B * T, 0.0);
        pos.assign(B * T * N, 0LL);
        costs.assign(B * T, 0.0);
        sha.assign(B * 32U, 0U);

        V15RolloutSoAOutputs outs{};
        outs.out_nav = nav.data();
        outs.out_cash = cash.data();
        outs.out_positions = pos.data();
        outs.out_step_costs = costs.data();
        outs.out_sha256_per_world = sha.data();

        const int32_t st = v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                                   init_accounts.data(), init_books.data(), &bv,
                                                   &pv, &outs);
        require(st == V15_SIM_OK, "mixed-mode OMP rollout ok");
    };

    std::vector<double> nav1, cash1, costs1, nav8, cash8, costs8;
    std::vector<int64_t> pos1, pos8;
    std::vector<uint8_t> sha1, sha8;
    run_with_threads(1U, nav1, cash1, pos1, costs1, sha1);
    run_with_threads(8U, nav8, cash8, pos8, costs8, sha8);

    require(std::memcmp(nav1.data(), nav8.data(), nav1.size() * sizeof(double)) == 0,
            "OMP=1 vs OMP=8 nav bit-exact");
    require(std::memcmp(cash1.data(), cash8.data(), cash1.size() * sizeof(double)) == 0,
            "OMP=1 vs OMP=8 cash bit-exact");
    require(std::memcmp(pos1.data(), pos8.data(), pos1.size() * sizeof(int64_t)) == 0,
            "OMP=1 vs OMP=8 positions bit-exact");
    require(std::memcmp(costs1.data(), costs8.data(), costs1.size() * sizeof(double)) == 0,
            "OMP=1 vs OMP=8 step_costs bit-exact");
    require(std::memcmp(sha1.data(), sha8.data(), sha1.size()) == 0,
            "OMP=1 vs OMP=8 SHA-256 bit-exact");

    std::cout << "[PASS] OpenMP thread-count invariance (OMP=1 vs OMP=8, B=16, T=64, 0-bit exact)\n";
    ++g_tests_passed;
}

void test_causality_and_fm8_zero_bleed() {
    constexpr uint32_t B = 2U; // w=0 TARGET_WEIGHT, w=1 LINEAR_POLICY
    constexpr uint32_t T = 4U;
    constexpr uint32_t N = 2U; // asset 0 = US_EQ, asset 1 = CRYPTO_24X7
    constexpr uint32_t F = 2U;

    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15AccountStateV3> init_accounts(B);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    for (uint32_t w = 0U; w < B; ++w) {
        init_accounts[w].cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        init_accounts[w].nav_femto = init_accounts[w].cash_femto;
        wcfgs[w].world_seed = 7U;
        wcfgs[w].env_id = w;
        wcfgs[w].max_abs_weight_f64 = 0.8;
        wcfgs[w].gross_leverage_cap_f64 = 0.5;
        wcfgs[w].action_mode =
            (w == 0U) ? V15_ROLLOUT_ACTION_TARGET_WEIGHT : V15_ROLLOUT_ACTION_LINEAR_POLICY;
        wcfgs[w].enforce_mode_a_seal = 1U;
        init_assets[w * N + 0].asset_uid = 101LL;
        init_assets[w * N + 0].market_id = V15_MARKET_US_EQ;
        init_assets[w * N + 0].lot_size_micro = QTY_MICRO_SCALE;
        init_assets[w * N + 1].asset_uid = 202LL;
        init_assets[w * N + 1].market_id = V15_MARKET_CRYPTO_24X7;
        init_assets[w * N + 1].lot_size_micro = 1LL;
    }

    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    std::vector<int64_t> prev_px(T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> open_px(T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> close_px(T * N, 102LL * PRICE_TICK_SCALE);
    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
        open_ts[t] = dec_ts[t] + 1000LL;
        close_ts[t] = open_ts[t] + 1000LL;
    }

    std::vector<double> target_w(B * T * N, 0.25);
    std::vector<double> features(B * T * N * F, 0.5);
    std::vector<double> pol_w(B * F, 0.5);

    auto run_case = [&](const std::vector<int64_t> &cl, const std::vector<double> &tw,
                        const std::vector<double> &ft, std::vector<int64_t> &eq) {
        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = prev_px.data();
        bv.open_px_i64 = open_px.data();
        bv.close_px_i64 = cl.data();

        V15RolloutPolicyViews pv{};
        pv.target_weights_f64 = tw.data();
        pv.features_f64 = ft.data();
        pv.policy_weights_f64 = pol_w.data();
        pv.n_features = F;
        pv.use_softsign = 1U;

        eq.assign(B * T * N, 0LL);
        V15RolloutSoAOutputs outs{};
        outs.out_exec_qty_micro = eq.data();
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_SIM_OK,
                "causality/FM-8 case ok");
    };

    std::vector<int64_t> eq_base, eq_close_shock, eq_crypto_shock;
    run_case(close_px, target_w, features, eq_base);

    // 1. Causality: shock close_px at t=0 by 5x -> step t=0 exec_qty MUST be 0-bit identical!
    auto close_shock = close_px;
    close_shock[0] = 500LL * PRICE_TICK_SCALE;
    close_shock[1] = 500LL * PRICE_TICK_SCALE;
    run_case(close_shock, target_w, features, eq_close_shock);
    for (uint32_t w = 0U; w < B; ++w) {
        for (uint32_t i = 0U; i < N; ++i) {
            require(eq_base[(w * T + 0U) * N + i] == eq_close_shock[(w * T + 0U) * N + i],
                    "ZERO lookahead: close_px[t=0] must not affect exec_qty[t=0]!");
            require(eq_base[(w * T + 0U) * N + i] != 0LL, "sanity: orders actually executed");
        }
    }

    // 2. FM-8 isolation: shock Crypto (asset 1) weight/features at t=0 -> US_EQ (asset 0) exec_qty 0-bit identical!
    auto tw_shock = target_w;
    auto ft_shock = features;
    for (uint32_t w = 0U; w < B; ++w) {
        tw_shock[(w * T + 0U) * N + 1U] = 1000.0;
        ft_shock[((w * T + 0U) * N + 1U) * F + 0U] = 1000.0;
    }
    run_case(close_px, tw_shock, ft_shock, eq_crypto_shock);
    for (uint32_t w = 0U; w < B; ++w) {
        require(eq_base[(w * T + 0U) * N + 0U] == eq_crypto_shock[(w * T + 0U) * N + 0U],
                "FM-8 isolation: Crypto shock must have 0-bit effect on US_EQ step-0 order!");
    }

    std::cout << "[PASS] Policy zero-lookahead causality & FM-8 per-partition isolation\n";
    ++g_tests_passed;
}

void test_fail_closed_guards_and_atomic_rollback() {
    constexpr uint32_t B = 4U;
    constexpr uint32_t T = 4U;
    constexpr uint32_t N = 2U;

    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15AccountStateV3> init_accounts(B);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    for (uint32_t w = 0U; w < B; ++w) {
        init_accounts[w].cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        wcfgs[w].world_seed = 9U;
        wcfgs[w].env_id = w;
        wcfgs[w].enforce_mode_a_seal = 1U;
        for (uint32_t i = 0U; i < N; ++i) {
            init_assets[w * N + i].asset_uid = static_cast<int64_t>(100 + i);
            init_assets[w * N + i].market_id = V15_MARKET_US_EQ;
            init_assets[w * N + i].lot_size_micro = QTY_MICRO_SCALE;
        }
    }

    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 10'000LL;
        open_ts[t] = dec_ts[t] + 1000LL;
        close_ts[t] = open_ts[t] + 1000LL;
    }
    std::vector<int64_t> px(B * T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> qty(B * T * N, 10LL * QTY_MICRO_SCALE);

    V15RolloutExecParams params{};
    params.n_worlds = B;
    params.n_steps = T;
    params.n_assets = N;
    params.shared_clocks = 1U;
    params.shared_bars = 0U;

    V15RolloutSoABarViews bv{};
    bv.decision_ts_ns = dec_ts.data();
    bv.open_ts_ns = open_ts.data();
    bv.close_ts_ns = close_ts.data();
    bv.prev_close_px_i64 = px.data();
    bv.open_px_i64 = px.data();
    bv.close_px_i64 = px.data();
    bv.target_delta_qty_micro = qty.data();

    constexpr double SENTINEL_F64 = -777.25;
    constexpr int64_t SENTINEL_I64 = -999999LL;
    std::vector<double> out_nav(B * T, SENTINEL_F64);
    std::vector<double> out_cash(B * T, SENTINEL_F64);
    std::vector<int64_t> out_pos(B * T * N, SENTINEL_I64);
    std::vector<int32_t> out_wst(B, -42);

    V15RolloutSoAOutputs outs{};
    outs.out_nav = out_nav.data();
    outs.out_cash = out_cash.data();
    outs.out_positions = out_pos.data();
    outs.out_world_status = out_wst.data();

    // 1. Null top-level pointers
    require(v15_rollout_soa_execute(nullptr, wcfgs.data(), init_assets.data(),
                                    init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                V15_SIM_INVALID_ARGUMENT,
            "null params rejected");
    require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                    init_accounts.data(), nullptr, &bv, nullptr, nullptr) ==
                V15_SIM_INVALID_ARGUMENT,
            "null outputs rejected");

    // 2. Buffer aliasing: output-output & partial slice overlap & input-output
    {
        auto alias_outs = outs;
        alias_outs.out_cash = out_nav.data();
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr,
                                        &alias_outs) == V15_ROLLOUT_BUFFER_ALIASING,
                "out_nav == out_cash rejected");

        std::vector<double> big(B * T + 4U, SENTINEL_F64);
        alias_outs.out_nav = big.data();
        alias_outs.out_cash = big.data() + 2U; // Partial overlap!
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr,
                                        &alias_outs) == V15_ROLLOUT_BUFFER_ALIASING,
                "partial slice overlap rejected");

        alias_outs = outs;
        alias_outs.out_positions = px.data(); // Output aliased with input!
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr,
                                        &alias_outs) == V15_ROLLOUT_BUFFER_ALIASING,
                "input-output overlap rejected");
    }

    // 3. Misaligned pointer rejected BEFORE dereference (UBSan safe!)
    {
        alignas(8) std::array<uint8_t, 512> raw{};
        auto mis_outs = outs;
        mis_outs.out_nav = reinterpret_cast<double *>(raw.data() + 1U);
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &mis_outs) ==
                    V15_ROLLOUT_MISALIGNED_POINTER,
                "misaligned double* rejected cleanly");
    }

    // 4. Mode A seal violation (ts == SEAL_CUTOFF_TS_NS)
    {
        auto seal_dec = dec_ts;
        auto seal_open = open_ts;
        auto seal_close = close_ts;
        seal_close[T - 1U] = SEAL_CUTOFF_TS_NS;
        auto seal_bv = bv;
        seal_bv.decision_ts_ns = seal_dec.data();
        seal_bv.open_ts_ns = seal_open.data();
        seal_bv.close_ts_ns = seal_close.data();
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &seal_bv, nullptr, &outs) ==
                    V15_ROLLOUT_SEAL_VIOLATION,
                "Mode A seal cutoff rejected");
    }

    // 5. FM-8 single-market violation
    {
        auto fm8_assets = init_assets;
        fm8_assets[1].market_id = V15_MARKET_CN_A;
        auto fm8_cfgs = wcfgs;
        fm8_cfgs[0].enforce_fm8_single_market = 1U;
        require(v15_rollout_soa_execute(&params, fm8_cfgs.data(), fm8_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_ROLLOUT_FM8_VIOLATION,
                "FM-8 single-market violation rejected");
    }

    // 6. NaN / Inf in target weights & linear policy
    {
        auto nan_cfgs = wcfgs;
        nan_cfgs[1].action_mode = V15_ROLLOUT_ACTION_TARGET_WEIGHT;
        nan_cfgs[1].max_abs_weight_f64 = 1.0;
        nan_cfgs[1].gross_leverage_cap_f64 = 1.0;
        std::vector<double> tw(B * T * N, 0.1);
        tw[(1U * T + 2U) * N + 1U] = std::numeric_limits<double>::quiet_NaN();
        V15RolloutPolicyViews pv{};
        pv.target_weights_f64 = tw.data();
        require(v15_rollout_soa_execute(&params, nan_cfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "NaN target_weight rejected");
        tw[(1U * T + 2U) * N + 1U] = std::numeric_limits<double>::infinity();
        require(v15_rollout_soa_execute(&params, nan_cfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "Inf target_weight rejected");

        // Mixed mode: w=0 DIRECT_QTY, w=1 LINEAR_POLICY with shared_features=1 containing NaN!
        auto mix_cfgs = wcfgs;
        mix_cfgs[0].action_mode = V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO;
        mix_cfgs[1].action_mode = V15_ROLLOUT_ACTION_LINEAR_POLICY;
        mix_cfgs[1].max_abs_weight_f64 = 1.0;
        mix_cfgs[1].gross_leverage_cap_f64 = 1.0;
        std::vector<double> sf(T * N * 2U, 0.25);
        sf[(2U * N + 1U) * 2U + 1U] = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> spw(B * 2U, 0.5);
        V15RolloutPolicyViews mpv{};
        mpv.features_f64 = sf.data();
        mpv.policy_weights_f64 = spw.data();
        mpv.n_features = 2U;
        mpv.shared_features = 1U;
        require(v15_rollout_soa_execute(&params, mix_cfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &mpv, &outs) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "Mixed-mode shared_features NaN on w=1 rejected");
    }

    // 7. Counter exhaustion
    {
        auto exh_cfgs = wcfgs;
        exh_cfgs[2].initial_step_idx = 0xFFFFFFFDU; // + 3 steps hits 0xFFFFFFFFU -> exhausted!
        require(v15_rollout_soa_execute(&params, exh_cfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_SIM_COUNTER_EXHAUSTED,
                "Philox step_idx counter exhaustion rejected");
    }

    // 8. Mid-rollout atomic rollback + OMP-invariant deterministic error reduction!
    // World 1 fails with INT64_MIN (ARITH_OVERFLOW) at step 2; World 3 fails with UNVALUED_HOLDING at step 0
    {
        auto bad_qty = qty;
        bad_qty[(1U * T + 2U) * N + 0U] = std::numeric_limits<int64_t>::min();
        bad_qty[(3U * T + 0U) * N + 0U] = 0LL; // No trade -> held pos stays unvalued when close==0!
        auto bad_assets = init_assets;
        bad_assets[3U * N + 0U].qty_micro = 10LL * QTY_MICRO_SCALE;
        bad_assets[3U * N + 0U].last_valid_mark_px_i64 = 0LL;
        auto bad_close = px;
        bad_close[(3U * T + 0U) * N + 0U] = 0LL; // Missing close with held unvalued position!
        auto bad_bv = bv;
        bad_bv.target_delta_qty_micro = bad_qty.data();
        bad_bv.close_px_i64 = bad_close.data();

        for (uint32_t nt : {1U, 4U}) {
            params.num_threads = nt;
            std::fill(out_nav.begin(), out_nav.end(), SENTINEL_F64);
            std::fill(out_cash.begin(), out_cash.end(), SENTINEL_F64);
            std::fill(out_pos.begin(), out_pos.end(), SENTINEL_I64);
            std::fill(out_wst.begin(), out_wst.end(), -42);

            const int32_t st = v15_rollout_soa_execute(&params, wcfgs.data(), bad_assets.data(),
                                                       init_accounts.data(), nullptr, &bad_bv,
                                                       nullptr, &outs);
            require(st == V15_SIM_ARITH_OVERFLOW,
                    "Deterministic min-world-index status (w=1 ARITH_OVERFLOW < w=3 UNVALUED)");
            require(out_wst[0] == V15_SIM_OK && out_wst[1] == V15_SIM_ARITH_OVERFLOW &&
                        out_wst[2] == V15_SIM_OK && out_wst[3] == V15_SIM_UNVALUED_HOLDING,
                    "Exact per-world status reporting");
            for (double v : out_nav) {
                require(v == SENTINEL_F64, "Atomic rollback: out_nav untouched on failure!");
            }
            for (double v : out_cash) {
                require(v == SENTINEL_F64, "Atomic rollback: out_cash untouched on failure!");
            }
            for (int64_t v : out_pos) {
                require(v == SENTINEL_I64, "Atomic rollback: out_pos untouched on failure!");
            }
        }
    }

    std::cout << "[PASS] Fail-closed guards (null/alias/align/NaN/Inf/seal/FM-8/overflow/atomic rollback)\n";
    ++g_tests_passed;
}

void test_throughput_t252_b16() {
    constexpr uint32_t B = 16U;
    constexpr uint32_t T = 252U;
    constexpr uint32_t N = 3U;

    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15FlatBookL2> init_books(B * N);
    std::vector<V15AccountStateV3> init_accounts(B);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    for (uint32_t w = 0U; w < B; ++w) {
        init_accounts[w].cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        wcfgs[w].rho_ow_step_q32 = LN2_Q32;
        wcfgs[w].rho_refill_q32 = Q32_ONE / 100ULL;
        wcfgs[w].ow_lambda_trans_q32 = Q32_ONE / 2ULL;
        wcfgs[w].ow_lambda_perm_q32 = Q32_ONE / 4ULL;
        wcfgs[w].world_seed = 42U;
        wcfgs[w].env_id = w;
        wcfgs[w].enforce_mode_a_seal = 1U;
        for (uint32_t i = 0U; i < N; ++i) {
            auto &a = init_assets[w * N + i];
            const uint8_t m = static_cast<uint8_t>((i % 3U) + 1U);
            a.asset_uid = 1000LL + static_cast<int64_t>(i);
            a.market_id = m;
            a.lot_size_micro = (m == V15_MARKET_CN_A) ? 100LL * QTY_MICRO_SCALE : QTY_MICRO_SCALE;
            a.board_type = (m == V15_MARKET_CN_A) ? static_cast<uint8_t>(V15_CN_BOARD_MAIN) : uint8_t{0U};
            a.odd_lot_exit = (m == V15_MARKET_CN_A) ? 1U : 0U;
        }
    }

    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    std::vector<int64_t> prev_px(T * N), open_px(T * N), close_px(T * N);
    std::vector<int64_t> adv(T * N, 5'000'000LL * QTY_MICRO_SCALE);
    std::vector<int64_t> sigma(T * N, Q32_ONE / 40ULL);
    std::vector<int64_t> comm(T * N, 200'000LL);
    std::vector<int64_t> qty(T * N);
    std::vector<uint8_t> has_bk(T * N, 1U);
    std::vector<int64_t> bid_px(T * N), bid_qty(T * N, 500LL * QTY_MICRO_SCALE);
    std::vector<int64_t> ask_px(T * N), ask_qty(T * N, 500LL * QTY_MICRO_SCALE);

    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
        open_ts[t] = dec_ts[t] + 1'000'000'000LL;
        close_ts[t] = open_ts[t] + 23'400'000'000'000LL;
        for (uint32_t i = 0U; i < N; ++i) {
            const std::size_t idx = t * N + i;
            prev_px[idx] = (50LL + static_cast<int64_t>(i * 20U + (t % 10U))) * PRICE_TICK_SCALE;
            open_px[idx] = prev_px[idx] + 100'000'000LL;
            close_px[idx] = open_px[idx] + ((t % 2U == 0U) ? 250'000'000LL : -150'000'000LL);
            qty[idx] = ((t % 2U == 0U) ? 200LL : -100LL) * QTY_MICRO_SCALE;
            bid_px[idx] = open_px[idx] - 10'000'000LL;
            ask_px[idx] = open_px[idx] + 10'000'000LL;
        }
    }

    V15RolloutExecParams params{};
    params.n_worlds = B;
    params.n_steps = T;
    params.n_assets = N;
    params.shared_clocks = 1U;
    params.shared_bars = 1U;
    params.per_world_actions = 0U;
    params.book_update_last_ts = 1U;

    V15RolloutSoABarViews bv{};
    bv.decision_ts_ns = dec_ts.data();
    bv.open_ts_ns = open_ts.data();
    bv.close_ts_ns = close_ts.data();
    bv.prev_close_px_i64 = prev_px.data();
    bv.open_px_i64 = open_px.data();
    bv.close_px_i64 = close_px.data();
    bv.adv_micro = adv.data();
    bv.sigma_q32 = sigma.data();
    bv.commission_ppb = comm.data();
    bv.target_delta_qty_micro = qty.data();
    bv.has_book_l2 = has_bk.data();
    bv.book_top_bid_px_i64 = bid_px.data();
    bv.book_top_bid_qty_i64 = bid_qty.data();
    bv.book_top_ask_px_i64 = ask_px.data();
    bv.book_top_ask_qty_i64 = ask_qty.data();

    std::vector<double> out_nav(B * T), out_cash(B * T), out_costs(B * T);
    std::vector<int64_t> out_pos(B * T * N);
    std::vector<uint8_t> sha1(B * 32U), sha8(B * 32U);

    V15RolloutSoAOutputs outs{};
    outs.out_nav = out_nav.data();
    outs.out_cash = out_cash.data();
    outs.out_positions = out_pos.data();
    outs.out_step_costs = out_costs.data();

    // Warmup + OMP=1 vs OMP=8 with SHA-256
    params.num_threads = 1U;
    outs.out_sha256_per_world = sha1.data();
    auto t0 = std::chrono::steady_clock::now();
    require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(), init_accounts.data(),
                                    init_books.data(), &bv, nullptr, &outs) == V15_SIM_OK,
            "T=252 B=16 OMP=1 sha ok");
    auto t1 = std::chrono::steady_clock::now();
    const double us_omp1_sha = std::chrono::duration<double, std::micro>(t1 - t0).count();

    params.num_threads = 8U;
    outs.out_sha256_per_world = sha8.data();
    auto t2 = std::chrono::steady_clock::now();
    require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(), init_accounts.data(),
                                    init_books.data(), &bv, nullptr, &outs) == V15_SIM_OK,
            "T=252 B=16 OMP=8 sha ok");
    auto t3 = std::chrono::steady_clock::now();
    const double us_omp8_sha = std::chrono::duration<double, std::micro>(t3 - t2).count();
    require(std::memcmp(sha1.data(), sha8.data(), sha1.size()) == 0,
            "T=252 B=16 OMP=1 vs OMP=8 SHA-256 identical");

    // Fast RL path (no per-step SHA-256)
    outs.out_sha256_per_world = nullptr;
    auto t4 = std::chrono::steady_clock::now();
    require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(), init_accounts.data(),
                                    init_books.data(), &bv, nullptr, &outs) == V15_SIM_OK,
            "T=252 B=16 OMP=8 fast RL ok");
    auto t5 = std::chrono::steady_clock::now();
    const double us_omp8_fast = std::chrono::duration<double, std::micro>(t5 - t4).count();

    const double denom = static_cast<double>(B * T);
    std::cout << std::fixed << std::setprecision(3) << "[PASS] Throughput T=252, B=16, N=3 ("
              << (B * T) << " world-steps): OMP=1+SHA=" << (us_omp1_sha / denom)
              << " us/step, OMP=8+SHA=" << (us_omp8_sha / denom)
              << " us/step, OMP=8+FAST=" << (us_omp8_fast / denom) << " us/step\n";
    ++g_tests_passed;
}

void test_pass2_audit_regressions() {
    // 1. P0-1: Zero open_px_i64 lookahead when decision_ts_ns < open_ts_ns
    {
        constexpr uint32_t B = 2U; // w=0 TARGET_WEIGHT, w=1 LINEAR_POLICY
        constexpr uint32_t T = 2U;
        constexpr uint32_t N = 1U;
        constexpr uint32_t F = 1U;

        std::vector<V15AssetStateV3> init_assets(B * N);
        std::vector<V15AccountStateV3> init_accounts(B);
        std::vector<V15RolloutWorldConfig> wcfgs(B);
        for (uint32_t w = 0U; w < B; ++w) {
            init_assets[w].asset_uid = 501LL;
            init_assets[w].market_id = V15_MARKET_US_EQ;
            init_assets[w].lot_size_micro = QTY_MICRO_SCALE;
            init_assets[w].qty_micro = 1000LL * QTY_MICRO_SCALE; // 1000 shares @ $100 = $100k
            init_assets[w].last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;

            init_accounts[w].cash_femto =
                V15I128Wire::from_i128(static_cast<i128>(900'000LL) * FEMTO_SCALE);
            init_accounts[w].nav_femto =
                V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);

            wcfgs[w].world_seed = 11U;
            wcfgs[w].env_id = w;
            wcfgs[w].max_abs_weight_f64 = 1.0;
            wcfgs[w].gross_leverage_cap_f64 = 1.0;
            wcfgs[w].action_mode =
                (w == 0U) ? V15_ROLLOUT_ACTION_TARGET_WEIGHT : V15_ROLLOUT_ACTION_LINEAR_POLICY;
            wcfgs[w].enforce_mode_a_seal = 1U;
        }

        std::vector<int64_t> dec_ts = {1'600'000'000'000'000'000LL,
                                       1'600'086'400'000'000'000LL};
        std::vector<int64_t> open_ts = {dec_ts[0] + 60'000'000'000LL,
                                        dec_ts[1] + 60'000'000'000LL};
        std::vector<int64_t> close_ts = {open_ts[0] + 23'400'000'000'000LL,
                                         open_ts[1] + 23'400'000'000'000LL};
        std::vector<int64_t> prev_px = {100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE};
        std::vector<int64_t> close_px = {100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE};

        auto run_open = [&](int64_t open0_dollars, double weight, bool open_at_decision,
                            std::vector<int64_t> &eq_out) {
            auto o_ts = open_ts;
            if (open_at_decision) {
                o_ts[0] = dec_ts[0];
            }
            std::vector<int64_t> open_px = {open0_dollars * PRICE_TICK_SCALE,
                                            100LL * PRICE_TICK_SCALE};
            std::vector<double> tw(B * T * N, weight);
            std::vector<double> feats(B * T * N * F, weight * 2.0);
            std::vector<double> pw(B * F, 0.5);

            V15RolloutExecParams params{};
            params.n_worlds = B;
            params.n_steps = T;
            params.n_assets = N;
            params.shared_clocks = 1U;
            params.shared_bars = 1U;

            V15RolloutSoABarViews bv{};
            bv.decision_ts_ns = dec_ts.data();
            bv.open_ts_ns = o_ts.data();
            bv.close_ts_ns = close_ts.data();
            bv.prev_close_px_i64 = prev_px.data();
            bv.open_px_i64 = open_px.data();
            bv.close_px_i64 = close_px.data();

            V15RolloutPolicyViews pv{};
            pv.target_weights_f64 = tw.data();
            pv.features_f64 = feats.data();
            pv.policy_weights_f64 = pw.data();
            pv.n_features = F;
            pv.use_softsign = 0U;

            eq_out.assign(B * T * N, -1LL);
            V15RolloutSoAOutputs outs{};
            outs.out_exec_qty_micro = eq_out.data();
            require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                            init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                        V15_SIM_OK,
                    "P0-1 causal sizing run ok");
        };

        // Holding 1000 shares @ prev_close=100 (10% of $1M NAV), weight=0.10, decision_ts < open_ts:
        // Future open_px=50, 100, 150 MUST ALL produce exec_qty == 0!
        std::vector<int64_t> eq50, eq100, eq150;
        run_open(50LL, 0.10, false, eq50);
        run_open(100LL, 0.10, false, eq100);
        run_open(150LL, 0.10, false, eq150);
        for (uint32_t w = 0U; w < B; ++w) {
            require(eq50[w * T] == 0LL && eq100[w * T] == 0LL && eq150[w * T] == 0LL,
                    "P0-1: ZERO open_px lookahead at weight=0.10 when decision_ts < open_ts!");
        }

        // Non-zero trade (weight=0.20 -> +1000 shares @ prev_close=100) MUST also be 0-bit invariant!
        std::vector<int64_t> eq50_b, eq150_b;
        run_open(50LL, 0.20, false, eq50_b);
        run_open(150LL, 0.20, false, eq150_b);
        for (uint32_t w = 0U; w < B; ++w) {
            require(eq50_b[w * T] == 1000LL * QTY_MICRO_SCALE &&
                        eq150_b[w * T] == 1000LL * QTY_MICRO_SCALE,
                    "P0-1: non-zero share sizing invariant to future open_px under NEXT_OPEN!");
        }

        // Contrast: when decision_ts == open_ts (open_avail==true), open_px=50 DOES resize (+1000 sh)!
        std::vector<int64_t> eq50_avail;
        run_open(50LL, 0.10, true, eq50_avail);
        for (uint32_t w = 0U; w < B; ++w) {
            require(eq50_avail[w * T] == 1000LL * QTY_MICRO_SCALE,
                    "P0-1: open_px used ONLY when open_ts_ns <= decision_ts_ns");
        }

        // Unvalued initial holding (nav=0, last_valid_mark=0, prev_close=0, open_px=100, dec < open):
        // MUST return V15_SIM_UNVALUED_HOLDING instead of reading future open_px!
        auto unval_assets = init_assets;
        auto unval_accounts = init_accounts;
        unval_assets[0].last_valid_mark_px_i64 = 0LL;
        unval_accounts[0].nav_femto = V15I128Wire::from_i128(0);
        std::vector<int64_t> zero_prev = {0LL, 100LL * PRICE_TICK_SCALE};
        std::vector<int64_t> open_px = {100LL * PRICE_TICK_SCALE, 100LL * PRICE_TICK_SCALE};
        std::vector<double> tw(B * T * N, 0.10);
        std::vector<double> feats(B * T * N * F, 0.20);
        std::vector<double> pw(B * F, 0.5);
        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;
        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = zero_prev.data();
        bv.open_px_i64 = open_px.data();
        bv.close_px_i64 = close_px.data();
        V15RolloutPolicyViews pv{};
        pv.target_weights_f64 = tw.data();
        pv.features_f64 = feats.data();
        pv.policy_weights_f64 = pw.data();
        pv.n_features = F;
        std::vector<int32_t> wst(B, -1);
        V15RolloutSoAOutputs outs{};
        outs.out_world_status = wst.data();
        require(v15_rollout_soa_execute(&params, wcfgs.data(), unval_assets.data(),
                                        unval_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_SIM_UNVALUED_HOLDING,
                "P0-1: unvalued holding at t=0 rejects future open_px fallback!");
        require(wst[0] == V15_SIM_UNVALUED_HOLDING && wst[1] == V15_SIM_OK,
                "P0-1: per-world status reports w=0 UNVALUED_HOLDING");
    }

    // 2. P0-2: fm8_partition_ids merging distinct markets rejected UNCONDITIONALLY
    {
        constexpr uint32_t B = 2U;
        constexpr uint32_t T = 2U;
        constexpr uint32_t N = 2U;
        std::vector<V15AssetStateV3> init_assets(B * N);
        std::vector<V15AccountStateV3> init_accounts(B);
        std::vector<V15RolloutWorldConfig> wcfgs(B);
        for (uint32_t w = 0U; w < B; ++w) {
            init_accounts[w].cash_femto =
                V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
            init_accounts[w].nav_femto = init_accounts[w].cash_femto;
            wcfgs[w].world_seed = 3U;
            wcfgs[w].env_id = w;
            wcfgs[w].max_abs_weight_f64 = 1.0;
            wcfgs[w].gross_leverage_cap_f64 = 0.5;
            wcfgs[w].action_mode = V15_ROLLOUT_ACTION_TARGET_WEIGHT;
            wcfgs[w].enforce_fm8_single_market = 0U; // Even when single-market flag is 0!
            init_assets[w * N + 0].asset_uid = 10LL;
            init_assets[w * N + 0].market_id = V15_MARKET_US_EQ;
            init_assets[w * N + 0].lot_size_micro = QTY_MICRO_SCALE;
            init_assets[w * N + 1].asset_uid = 20LL;
            init_assets[w * N + 1].market_id = V15_MARKET_CRYPTO_24X7;
            init_assets[w * N + 1].lot_size_micro = 1LL;
        }
        std::vector<int64_t> dec_ts = {1'600'000'000'000'000'000LL, 1'600'086'400'000'000'000LL};
        std::vector<int64_t> open_ts = {dec_ts[0] + 1000LL, dec_ts[1] + 1000LL};
        std::vector<int64_t> close_ts = {open_ts[0] + 1000LL, open_ts[1] + 1000LL};
        std::vector<int64_t> px(T * N, 100LL * PRICE_TICK_SCALE);
        std::vector<double> tw(B * T * N, 0.25);
        std::vector<int32_t> bad_parts = {10, 20, 7, 7}; // w=0 clean, w=1 merges US_EQ+CRYPTO!

        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = px.data();
        bv.open_px_i64 = px.data();
        bv.close_px_i64 = px.data();

        V15RolloutPolicyViews pv{};
        pv.target_weights_f64 = tw.data();
        pv.fm8_partition_ids = bad_parts.data();

        std::vector<double> out_nav(B * T, -555.0);
        std::vector<int32_t> out_wst(B, -42);
        V15RolloutSoAOutputs outs{};
        outs.out_nav = out_nav.data();
        outs.out_world_status = out_wst.data();

        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_ROLLOUT_FM8_VIOLATION,
                "P0-2: cross-market fm8_partition_ids collision rejected!");
        require(out_wst[0] == V15_SIM_OK && out_wst[1] == V15_ROLLOUT_FM8_VIOLATION,
                "P0-2 + P1-4: out_world_status identifies offending world w=1");
        for (double v : out_nav) {
            require(v == -555.0, "P0-2: sentinel output untouched on FM-8 rejection");
        }
    }

    // 3. P0-3: Unbounded num_threads rejected cleanly (no signed wraparound, no SIGSEGV!)
    {
        constexpr uint32_t B = 2U;
        constexpr uint32_t T = 2U;
        constexpr uint32_t N = 1U;
        std::vector<V15AssetStateV3> init_assets(B * N);
        std::vector<V15AccountStateV3> init_accounts(B);
        std::vector<V15RolloutWorldConfig> wcfgs(B);
        for (uint32_t w = 0U; w < B; ++w) {
            init_assets[w].asset_uid = 1LL;
            init_assets[w].market_id = V15_MARKET_US_EQ;
            init_assets[w].lot_size_micro = QTY_MICRO_SCALE;
            init_accounts[w].cash_femto =
                V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
            wcfgs[w].world_seed = 1U;
            wcfgs[w].env_id = w;
        }
        std::vector<int64_t> dec_ts = {1'600'000'000'000'000'000LL, 1'600'086'400'000'000'000LL};
        std::vector<int64_t> open_ts = {dec_ts[0] + 1000LL, dec_ts[1] + 1000LL};
        std::vector<int64_t> close_ts = {open_ts[0] + 1000LL, open_ts[1] + 1000LL};
        std::vector<int64_t> px(T * N, 100LL * PRICE_TICK_SCALE);
        std::vector<int64_t> qty(T * N, 0LL);

        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = px.data();
        bv.open_px_i64 = px.data();
        bv.close_px_i64 = px.data();
        bv.target_delta_qty_micro = qty.data();

        V15RolloutSoAOutputs outs{};
        for (uint32_t bad_nt :
             {0x80000000U, 0xFFFFFFFFU, 100000U, V15_ROLLOUT_MAX_THREADS + 1U}) {
            params.num_threads = bad_nt;
            require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                            init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                        V15_SIM_INVALID_ARGUMENT,
                    "P0-3: num_threads > V15_ROLLOUT_MAX_THREADS rejected cleanly");
        }
        // Max allowed num_threads with small B=2 succeeds safely (clamped to min(B, hw_procs))!
        params.num_threads = V15_ROLLOUT_MAX_THREADS;
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_SIM_OK,
                "P0-3: num_threads == V15_ROLLOUT_MAX_THREADS clamped safely for B=2");
    }

    // 4. P1-3: Pre-1970 books + book_update_last_ts=0 AND has_book_l2=0 top-quote gating
    {
        constexpr uint32_t B = 1U;
        constexpr uint32_t T = 3U;
        constexpr uint32_t N = 1U;
        V15AssetStateV3 init_asset{};
        init_asset.asset_uid = 99LL;
        init_asset.market_id = V15_MARKET_US_EQ;
        init_asset.lot_size_micro = QTY_MICRO_SCALE;
        V15AccountStateV3 init_acc{};
        init_acc.cash_femto = V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        V15RolloutWorldConfig wcfg{};
        wcfg.world_seed = 7U;
        wcfg.env_id = 0U;
        wcfg.enforce_mode_a_seal = 1U;

        // 1938-01-01 (negative Unix timestamps!)
        std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
        for (uint32_t t = 0U; t < T; ++t) {
            dec_ts[t] = -1'009'843'200'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
            open_ts[t] = dec_ts[t] + 1'000'000'000LL;
            close_ts[t] = open_ts[t] + 23'400'000'000'000LL;
        }
        std::vector<int64_t> px(T, 100LL * PRICE_TICK_SCALE);
        std::vector<int64_t> qty(T, 10LL * QTY_MICRO_SCALE);
        std::vector<uint8_t> has_bk(T, 1U);
        std::vector<int64_t> bid_px(T, 99LL * PRICE_TICK_SCALE);
        std::vector<int64_t> ask_px(T, 101LL * PRICE_TICK_SCALE);
        std::vector<int64_t> bq(T, 500LL * QTY_MICRO_SCALE);

        V15FlatBookL2 fresh_book{};
        V15FlatBookL2 final_book{};

        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;
        params.book_update_last_ts = 0U; // Fresh zero book + pre-1970 ts + no explicit ts update!

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = px.data();
        bv.open_px_i64 = px.data();
        bv.close_px_i64 = px.data();
        bv.target_delta_qty_micro = qty.data();
        bv.has_book_l2 = has_bk.data();
        bv.book_top_bid_px_i64 = bid_px.data();
        bv.book_top_bid_qty_i64 = bq.data();
        bv.book_top_ask_px_i64 = ask_px.data();
        bv.book_top_ask_qty_i64 = bq.data();

        V15RolloutSoAOutputs outs{};
        outs.out_final_books = &final_book;

        require(v15_rollout_soa_execute(&params, &wcfg, &init_asset, &init_acc, &fresh_book, &bv,
                                        nullptr, &outs) == V15_SIM_OK,
                "P1-3: pre-1970 fresh book + top quotes + book_update_last_ts=0 succeeds!");
        require(final_book.last_ts_ns == open_ts[T - 1U] && final_book.has_committed_ts == 1U,
                "P1-3: pre-1970 book committed last_ts_ns cleanly");

        // has_book_l2 == 0 with future-stamped book MUST succeed and NOT overwrite book!
        V15FlatBookL2 future_book{};
        future_book.bid_px_i64[0] = 77LL * PRICE_TICK_SCALE;
        future_book.last_ts_ns = open_ts[0] + 999'999'999'999LL;
        future_book.has_committed_ts = 1U;
        std::fill(has_bk.begin(), has_bk.end(), 0U);
        params.book_update_last_ts = 1U;
        final_book = V15FlatBookL2{};
        require(v15_rollout_soa_execute(&params, &wcfg, &init_asset, &init_acc, &future_book, &bv,
                                        nullptr, &outs) == V15_SIM_OK,
                "P1-3: has_book_l2=0 ignores future book ts and skips top-quote mutation!");
        require(final_book.bid_px_i64[0] == 77LL * PRICE_TICK_SCALE &&
                    final_book.last_ts_ns == future_book.last_ts_ns,
                "P1-3: has_book_l2=0 left book bit-for-bit untouched");
    }

    // 5. P1-4 + P2-4: Per-world preflight populates out_world_status AND Phase 1 overflow is O(1)
    {
        constexpr uint32_t B = 4U;
        constexpr uint32_t T = 4U;
        constexpr uint32_t N = 1U;
        std::vector<V15AssetStateV3> init_assets(B * N);
        std::vector<V15AccountStateV3> init_accounts(B);
        std::vector<V15RolloutWorldConfig> wcfgs(B);
        for (uint32_t w = 0U; w < B; ++w) {
            init_assets[w].asset_uid = 10LL;
            init_assets[w].market_id = V15_MARKET_US_EQ;
            init_assets[w].lot_size_micro = QTY_MICRO_SCALE;
            init_accounts[w].cash_femto =
                V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
            wcfgs[w].world_seed = 5U;
            wcfgs[w].env_id = w;
            wcfgs[w].enforce_mode_a_seal = 1U;
        }
        std::vector<int64_t> dec_ts(B * T), open_ts(B * T), close_ts(B * T);
        for (uint32_t w = 0U; w < B; ++w) {
            for (uint32_t t = 0U; t < T; ++t) {
                dec_ts[w * T + t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 10'000LL;
                open_ts[w * T + t] = dec_ts[w * T + t] + 1000LL;
                close_ts[w * T + t] = open_ts[w * T + t] + 1000LL;
            }
        }
        close_ts[3U * T + 3U] = SEAL_CUTOFF_TS_NS; // World 3 violates Mode A seal at last step!
        std::vector<int64_t> px(T * N, 100LL * PRICE_TICK_SCALE);
        std::vector<int64_t> qty(T * N, 0LL);

        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.shared_clocks = 0U;
        params.shared_bars = 1U;

        V15RolloutSoABarViews bv{};
        bv.decision_ts_ns = dec_ts.data();
        bv.open_ts_ns = open_ts.data();
        bv.close_ts_ns = close_ts.data();
        bv.prev_close_px_i64 = px.data();
        bv.open_px_i64 = px.data();
        bv.close_px_i64 = px.data();
        bv.target_delta_qty_micro = qty.data();

        std::vector<double> out_nav(B * T, -888.0);
        std::vector<int32_t> out_wst(B, -42);
        V15RolloutSoAOutputs outs{};
        outs.out_nav = out_nav.data();
        outs.out_world_status = out_wst.data();

        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_ROLLOUT_SEAL_VIOLATION,
                "P1-4: Mode A seal violation on w=3 rejected");
        require(out_wst[0] == V15_SIM_OK && out_wst[1] == V15_SIM_OK && out_wst[2] == V15_SIM_OK &&
                    out_wst[3] == V15_ROLLOUT_SEAL_VIOLATION,
                "P1-4: out_world_status deterministically populated on preflight seal failure!");
        for (double v : out_nav) {
            require(v == -888.0, "P1-4: out_nav sentinel preserved on preflight failure");
        }

        // Dual preflight error: w=1 counter exhaustion + w=3 seal violation -> w=1 wins, both reported!
        wcfgs[1].initial_step_idx = 0xFFFFFFFDU;
        std::fill(out_wst.begin(), out_wst.end(), -42);
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_SIM_COUNTER_EXHAUSTED,
                "P1-4: lowest world index error (w=1) returned deterministically");
        require(out_wst[0] == V15_SIM_OK && out_wst[1] == V15_SIM_COUNTER_EXHAUSTED &&
                    out_wst[2] == V15_SIM_OK && out_wst[3] == V15_ROLLOUT_SEAL_VIOLATION,
                "P1-4: all per-world preflight errors reported accurately");

        // P2-4: Byte-size overflow (B*T*N*sizeof(V15AssetStateV3)) fails in Phase 1 O(1) without reading arrays!
        V15RolloutExecParams ovf_params = params;
        ovf_params.n_worlds = 0xFFFFFFFFU;
        ovf_params.n_steps = 0xFFFFFFFFU;
        ovf_params.n_assets = 0xFFFFFFFFU;
        require(v15_rollout_soa_execute(&ovf_params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, nullptr, &outs) ==
                    V15_SIM_ARITH_OVERFLOW,
                "P2-4: dimension/byte-size overflow fails in Phase 1 before reading world_configs!");
    }

    // 6. P2-1: Half-away-from-zero rounding sanity at 0.5 - 2^-54
    {
        const double just_below_half = std::nextafter(0.5, 0.0);
        require(std::round(just_below_half) == 0.0 && std::round(0.5) == 1.0 &&
                    std::round(-0.5) == -1.0,
                "P2-1: std::round exact at 0.5 - 2^-54 and +/-0.5");
    }

    std::cout << "[PASS] Pass 2 audit regressions (P0-1 open_px causality, P0-2 FM-8 partition, "
                 "P0-3 num_threads, P1-3 pre-1970/has_book_l2, P1-4/P2-4 preflight status & O(1) overflow)\n";
    ++g_tests_passed;
}

void test_w2_9plus_fm8_partitions_dd64_and_reserved() {
    // S1-P0-06 + S1-P1-16: 12 assets spanning all 9 canonical FM-8 partitions (exceeds old reserve(8)!)
    // plus DD64 compensated linear policy dot [1e16, 1.0, -1e16] -> 1.0, reserved rejection, INT64_MIN+1.
    constexpr uint32_t B = 1U;
    constexpr uint32_t T = 2U;
    constexpr uint32_t N = 9U;
    constexpr uint32_t F = 3U;
    const int32_t fm8_9[N] = {17, 18, 22, 23, 35, 38, 39, 52, 53};
    const uint8_t mkt_9[N] = {1, 1, 1, 1, 2, 2, 2, 3, 3};

    std::vector<V15AssetStateV3> init_assets(N);
    for (uint32_t i = 0U; i < N; ++i) {
        init_assets[i] = V15AssetStateV3{};
        init_assets[i].asset_uid = 500LL + static_cast<int64_t>(i);
        init_assets[i].market_id = mkt_9[i];
        init_assets[i].lot_size_micro = QTY_MICRO_SCALE;
        init_assets[i].tradability_bits = TRAD_BITS_DEFAULT_OPEN;
        init_assets[i].last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
    }
    V15AccountStateV3 init_acc{};
    init_acc.cash_femto =
        V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * static_cast<i128>(1'000'000'000'000'000LL));
    init_acc.nav_femto = init_acc.cash_femto;

    V15RolloutWorldConfig wcfg{};
    wcfg.max_abs_weight_f64 = 1.0;
    wcfg.gross_leverage_cap_f64 = 0.5;
    wcfg.action_mode = V15_ROLLOUT_ACTION_LINEAR_POLICY;
    wcfg.world_seed = 77U;
    wcfg.env_id = 1U;

    V15RolloutExecParams params{};
    params.n_worlds = B;
    params.n_steps = T;
    params.n_assets = N;
    params.shared_clocks = 1U;
    params.shared_bars = 1U;
    params.book_update_last_ts = 1U;

    const int64_t d_ts[T] = {1'600'000'000'000'000'000LL, 1'600'086'400'000'000'000LL};
    const int64_t o_ts[T] = {d_ts[0], d_ts[1]};
    const int64_t c_ts[T] = {d_ts[0] + 3'600'000'000'000LL, d_ts[1] + 3'600'000'000'000LL};
    std::vector<int64_t> px(T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> adv(T * N, 1'000'000LL * QTY_MICRO_SCALE);
    std::vector<double> feats(T * N * F, 0.0);
    for (uint32_t ti = 0U; ti < T; ++ti) {
        for (uint32_t i = 0U; i < N; ++i) {
            const std::size_t off = (static_cast<std::size_t>(ti) * N + i) * F;
            feats[off + 0U] = 1e16;
            feats[off + 1U] = 0.25;
            feats[off + 2U] = -1e16;
        }
    }
    const double pw[F] = {1.0, 1.0, 1.0};

    V15RolloutSoABarViews bv{};
    bv.decision_ts_ns = d_ts;
    bv.open_ts_ns = o_ts;
    bv.close_ts_ns = c_ts;
    bv.prev_close_px_i64 = px.data();
    bv.open_px_i64 = px.data();
    bv.close_px_i64 = px.data();
    bv.adv_micro = adv.data();

    V15RolloutPolicyViews pv{};
    pv.features_f64 = feats.data();
    pv.policy_weights_f64 = pw;
    pv.fm8_partition_ids = fm8_9;
    pv.n_features = F;

    std::vector<int64_t> exec_q(T * N, 0LL);
    V15RolloutSoAOutputs outs{};
    outs.out_exec_qty_micro = exec_q.data();

    require(v15_rollout_soa_execute(&params, &wcfg, init_assets.data(), &init_acc, nullptr, &bv,
                                    &pv, &outs) == V15_SIM_OK,
            "W2 S1-P0-06: 9 canonical FM-8 partitions succeed without noexcept abort");
    // DD64 dot yields 0.25 (naive dot cancels to 0.0!) => target_qty = 0.25 * 1e6 / 100 = 2500 shares!
    require(exec_q[0] == 2500LL * QTY_MICRO_SCALE,
            "W2 S1-P1-16: DD64 dot preserves 0.25 amidst +/-1e16 cancellation");

    // Non-zero params.reserved & policy.reserved fail closed
    auto bad_params = params;
    bad_params.reserved[0] = 1U;
    require(v15_rollout_soa_execute(&bad_params, &wcfg, init_assets.data(), &init_acc, nullptr, &bv,
                                    &pv, &outs) == V15_SIM_INVALID_ARGUMENT,
            "W2 S1-P1-16: non-zero params.reserved rejected");
    auto bad_pv = pv;
    bad_pv.reserved[1] = 2U;
    require(v15_rollout_soa_execute(&params, &wcfg, init_assets.data(), &init_acc, nullptr, &bv,
                                    &bad_pv, &outs) == V15_SIM_INVALID_ARGUMENT,
            "W2 S1-P1-16: non-zero policy.reserved rejected");

    // INT64_MIN+1 clock sentinel rejected fail-closed
    int64_t bad_d_ts[T] = {std::numeric_limits<int64_t>::min() + 1LL, d_ts[1]};
    auto bad_bv = bv;
    bad_bv.decision_ts_ns = bad_d_ts;
    require(v15_rollout_soa_execute(&params, &wcfg, init_assets.data(), &init_acc, nullptr, &bad_bv,
                                    &pv, &outs) == V15_SIM_INVALID_ARGUMENT,
            "W2 S1-P2-13: INT64_MIN+1 decision_ts_ns rejected");

    // book_update_last_ts=1 sets has_committed_ts=1
    std::vector<V15FlatBookL2> init_books(N);
    std::vector<V15FlatBookL2> final_books(N);
    std::vector<uint8_t> has_l2(T * N, 1U);
    std::vector<int64_t> bpx(T * N, 99LL * PRICE_TICK_SCALE);
    std::vector<int64_t> apx(T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> bqty(T * N, 50'000LL * QTY_MICRO_SCALE);
    for (auto &bk : init_books) {
        bk.last_ts_ns = std::numeric_limits<int64_t>::min();
        bk.has_committed_ts = 0U;
    }
    auto bv_bk = bv;
    bv_bk.has_book_l2 = has_l2.data();
    bv_bk.book_top_bid_px_i64 = bpx.data();
    bv_bk.book_top_bid_qty_i64 = bqty.data();
    bv_bk.book_top_ask_px_i64 = apx.data();
    bv_bk.book_top_ask_qty_i64 = bqty.data();
    outs.out_final_books = final_books.data();
    require(v15_rollout_soa_execute(&params, &wcfg, init_assets.data(), &init_acc, init_books.data(),
                                    &bv_bk, &pv, &outs) == V15_SIM_OK,
            "W2 S1-P1-16: book_update_last_ts ok");
    require(final_books[0].has_committed_ts == 1U && final_books[0].last_ts_ns == o_ts[1],
            "W2 S1-P1-16: has_committed_ts set to 1 on top-book ts update");

    std::cout << "[PASS] W2 9+ FM-8 partitions, DD64 dot, reserved[], INT64_MIN+1, & has_committed_ts\n";
    ++g_tests_passed;
}

} // namespace

int main() {
    test_abi_layout_and_openmp_flag();
    test_canonical_10step_golden_sha256_parity();
    test_omp_thread_invariance_mixed_modes();
    test_causality_and_fm8_zero_bleed();
    test_fail_closed_guards_and_atomic_rollback();
    test_pass2_audit_regressions();
    test_w2_9plus_fm8_partitions_dd64_and_reserved();
    test_throughput_t252_b16();
    std::cout << "ALL " << g_tests_passed << " C++20 SoA ROLLOUT TESTS PASSED!\n";
    return 0;
}
