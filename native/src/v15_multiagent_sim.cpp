#include "v15_multiagent_sim.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace mars_titan::v15::ma {
namespace {

inline constexpr int64_t Q32_ONE_I64 = static_cast<int64_t>(Q32_ONE);
inline constexpr int64_t MAX_BREAKOUT_EXCESS_PPB = 500'000'000LL; // 50% cap on excess breakout
inline constexpr int64_t MIN_TOTAL_ADJ_PPB = -990'000'000LL;      // floor at 1% of open_px

inline UInt256 mul_u128_u64_to_u256(u128 a, uint64_t b) noexcept {
    const u128 lo = static_cast<u128>(static_cast<uint64_t>(a)) * static_cast<u128>(b);
    const u128 hi = static_cast<u128>(static_cast<uint64_t>(a >> 64U)) * static_cast<u128>(b);
    const u128 mid = (lo >> 64U) + static_cast<u128>(static_cast<uint64_t>(hi));
    const u128 top = (hi >> 64U) + (mid >> 64U);
    return UInt256{{
        static_cast<uint64_t>(lo),
        static_cast<uint64_t>(mid),
        static_cast<uint64_t>(top),
        static_cast<uint64_t>(top >> 64U),
    }};
}

inline bool mul_div_u128_u64_by_u128(u128 a, uint64_t b, u128 den, u128 &out) noexcept {
    if (den == 0) {
        return false;
    }
    if (a == 0 || b == 0ULL) {
        out = 0;
        return true;
    }
    const UInt256 prod = mul_u128_u64_to_u256(a, b);
    UInt256 q{};
    u128 rem = 0;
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

inline bool mul_div_u128_ppb(u128 val, uint64_t rate_ppb, u128 &out) noexcept {
    return mul_div_u128_u64_by_u128(val, rate_ppb, static_cast<u128>(RATE_PPB_SCALE), out);
}

inline bool mul_q32_i64_checked(int64_t val, int64_t q32, int64_t &out) noexcept {
    const i128 prod = mul_i64_to_i128(val, q32);
    const i128 scaled = round_ties_even_shr_i128(prod, 32U);
    return narrow_i128_to_i64(scaled, out);
}

inline bool mul_ppb_i64_checked(int64_t val, int64_t rate_ppb, int64_t &out) noexcept {
    const i128 prod = mul_i64_to_i128(val, rate_ppb);
    i128 scaled = 0;
    if (!round_ties_even_div_i128(prod, static_cast<i128>(RATE_PPB_SCALE), scaled)) {
        return false;
    }
    return narrow_i128_to_i64(scaled, out);
}

// Compute round_ties_even((num << 32) / den) for den > 0 without signed left-shift UB.
inline bool div_q32_i64_checked(int64_t num, int64_t den, int64_t &out) noexcept {
    if (den <= 0LL) {
        return false;
    }
    if (num == 0LL) {
        out = 0LL;
        return true;
    }
    const bool neg = num < 0LL;
    const u128 unum = static_cast<u128>(abs_i64_to_u64(num)) << 32U;
    u128 uq = 0;
    if (!round_ties_even_div_u128(unum, static_cast<u128>(den), uq)) {
        return false;
    }
    if (!neg) {
        if (uq > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
        out = static_cast<int64_t>(uq);
        return true;
    }
    const u128 neg_lim = static_cast<u128>(std::numeric_limits<int64_t>::max()) + u128{1};
    if (uq > neg_lim) {
        return false;
    }
    out = (uq == neg_lim) ? std::numeric_limits<int64_t>::min() : -static_cast<int64_t>(uq);
    return true;
}

inline bool div_ppb_i64_checked(int64_t num, int64_t den, int64_t &out) noexcept {
    if (den <= 0LL) {
        return false;
    }
    const i128 prod = mul_i64_to_i128(num, RATE_PPB_SCALE);
    i128 q = 0;
    if (!round_ties_even_div_i128(prod, static_cast<i128>(den), q)) {
        return false;
    }
    return narrow_i128_to_i64(q, out);
}

inline bool ewma_update_i64_checked(int64_t prev_val, int64_t new_val, uint64_t decay_q32,
                                    int64_t &out) noexcept {
    const uint64_t mult = exp_neg_q32(decay_q32);
    const uint64_t one_minus = Q32_ONE - mult;
    const i128 p1 = round_ties_even_shr_i128(
        static_cast<i128>(prev_val) * static_cast<i128>(mult), 32U);
    const i128 p2 = round_ties_even_shr_i128(
        static_cast<i128>(new_val) * static_cast<i128>(one_minus), 32U);
    i128 sum = 0;
    if (!checked_add_i128(p1, p2, sum)) {
        return false;
    }
    return narrow_i128_to_i64(sum, out);
}

// Map uint32_t Philox output into symmetric exact integer range [-max_jitter, +max_jitter].
inline int64_t philox_symmetric_jitter(uint32_t word, int64_t max_jitter_ppb) noexcept {
    if (max_jitter_ppb <= 0LL) {
        return 0LL;
    }
    const uint64_t span = 2ULL * static_cast<uint64_t>(max_jitter_ppb) + 1ULL;
    const uint64_t rem = static_cast<uint64_t>(word) % span;
    return static_cast<int64_t>(rem) - max_jitter_ppb;
}

inline int64_t clamp_i64(int64_t v, int64_t lo, int64_t hi) noexcept {
    if (v < lo) {
        return lo;
    }
    if (v > hi) {
        return hi;
    }
    return v;
}

inline void sha256_update_u64_le(Sha256 &h, uint64_t v) noexcept {
    uint8_t buf[8];
    for (int i = 0; i < 8; ++i) {
        buf[i] = static_cast<uint8_t>(v >> static_cast<unsigned>(i * 8));
    }
    h.update(buf, 8U);
}

inline void sha256_update_i64_le(Sha256 &h, int64_t v) noexcept {
    sha256_update_u64_le(h, static_cast<uint64_t>(v));
}

inline void sha256_update_u32_le(Sha256 &h, uint32_t v) noexcept {
    uint8_t buf[4];
    for (int i = 0; i < 4; ++i) {
        buf[i] = static_cast<uint8_t>(v >> static_cast<unsigned>(i * 8));
    }
    h.update(buf, 4U);
}

inline void sha256_update_i32_le(Sha256 &h, int32_t v) noexcept {
    sha256_update_u32_le(h, static_cast<uint32_t>(v));
}

inline void sha256_update_u16_le(Sha256 &h, uint16_t v) noexcept {
    const uint8_t buf[2] = {static_cast<uint8_t>(v & 0xFFU), static_cast<uint8_t>(v >> 8U)};
    h.update(buf, 2U);
}

inline void sha256_update_u8(Sha256 &h, uint8_t v) noexcept { h.update(&v, 1U); }

inline void sha256_update_i128_wire(Sha256 &h, const V15I128Wire &w) noexcept {
    sha256_update_u64_le(h, w.lo);
    sha256_update_i64_le(h, w.hi);
}

} // namespace
} // namespace mars_titan::v15::ma

extern "C" {

void v15_ma_get_abi_layout(mars_titan::v15::ma::V15MaAbiLayout *out_layout) {
    using namespace mars_titan::v15::ma;
    if (out_layout == nullptr) {
        return;
    }
    out_layout->sizeof_asset_state = static_cast<uint64_t>(sizeof(V15MaAssetState));
    out_layout->alignof_asset_state = static_cast<uint64_t>(alignof(V15MaAssetState));
    out_layout->sizeof_bar_input = static_cast<uint64_t>(sizeof(V15MaBarInput));
    out_layout->alignof_bar_input = static_cast<uint64_t>(alignof(V15MaBarInput));
    out_layout->sizeof_account_state = static_cast<uint64_t>(sizeof(V15MaAccountState));
    out_layout->alignof_account_state = static_cast<uint64_t>(alignof(V15MaAccountState));
    out_layout->sizeof_step_output = static_cast<uint64_t>(sizeof(V15MaStepOutput));
    out_layout->alignof_step_output = static_cast<uint64_t>(alignof(V15MaStepOutput));
    out_layout->sizeof_step_config = static_cast<uint64_t>(sizeof(V15MaStepConfig));
    out_layout->alignof_step_config = static_cast<uint64_t>(alignof(V15MaStepConfig));
    out_layout->offsetof_asset_active_pop_mask =
        static_cast<uint64_t>(offsetof(V15MaAssetState, active_pop_mask));
    out_layout->offsetof_bar_tape_avail_ts =
        static_cast<uint64_t>(offsetof(V15MaBarInput, tape_avail_ts_ns));
    out_layout->offsetof_account_has_committed_ts =
        static_cast<uint64_t>(offsetof(V15MaAccountState, has_committed_ts));
    out_layout->offsetof_output_mm_spread_ppb =
        static_cast<uint64_t>(offsetof(V15MaStepOutput, mm_spread_ppb));
    out_layout->offsetof_output_exec_reason =
        static_cast<uint64_t>(offsetof(V15MaStepOutput, exec_reason));
    out_layout->offsetof_cfg_world_seed =
        static_cast<uint64_t>(offsetof(V15MaStepConfig, world_seed));
}

int32_t v15_ma_philox4x32_10(uint32_t world_seed, uint32_t episode_id, uint32_t step_idx,
                             int64_t asset_uid, uint8_t pop_id, uint32_t draw_ordinal,
                             uint32_t out[4]) {
    using namespace mars_titan::v15::ma;
    if (out == nullptr) {
        return V15_MA_INVALID_ARGUMENT;
    }
    std::array<uint32_t, 4> res{};
    const auto st =
        philox4x32_10_ma(world_seed, episode_id, step_idx, asset_uid, pop_id, draw_ordinal, res);
    if (st != V15_MA_OK) {
        return st;
    }
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = res[i];
    }
    return V15_MA_OK;
}

int32_t v15_ma_step_multiagent(const mars_titan::v15::ma::V15MaStepConfig *cfg,
                               const mars_titan::v15::ma::V15MaAssetState *prev_assets,
                               const mars_titan::v15::ma::V15MaBarInput *bars,
                               const mars_titan::v15::ma::V15MaAccountState *prev_account,
                               mars_titan::v15::ma::V15MaAssetState *next_assets,
                               mars_titan::v15::ma::V15MaAccountState *next_account,
                               mars_titan::v15::ma::V15MaStepOutput *outputs) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::ma;

    try {
    if (cfg == nullptr || prev_assets == nullptr || bars == nullptr || prev_account == nullptr ||
        next_assets == nullptr || next_account == nullptr || outputs == nullptr) {
        return V15_MA_INVALID_ARGUMENT;
    }
    const uint32_t n_assets = cfg->n_assets;
    if (n_assets == 0U) {
        return V15_MA_INVALID_ARGUMENT;
    }
    // Strict ABI canonical boolean & reserved-padding validation (P1-B4-2)
    if (prev_account->has_committed_ts > 1U) {
        return V15_MA_INVALID_ARGUMENT;
    }
    for (uint8_t b : prev_account->reserved) {
        if (b != 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
    }
    // Strict step-counter continuity preventing Philox counter reuse on resume (P1-B4-3)
    if (static_cast<uint64_t>(cfg->step_idx) != prev_account->next_step_idx) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    // Strict clock monotonicity: step_ts_ns >= last_committed_ts_ns and step <= open <= close.
    if (prev_account->has_committed_ts != 0U &&
        cfg->step_ts_ns < prev_account->last_committed_ts_ns) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    if (cfg->bar_open_ts_ns < cfg->step_ts_ns || cfg->bar_close_ts_ns < cfg->bar_open_ts_ns) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    // Validate non-negative config parameters
    if (cfg->mm_toxicity_k_ppb < 0LL || cfg->mm_inv_skew_k_ppb < 0LL ||
        cfg->pred_impact_k_ppb < 0LL || cfg->pred_sqrt_mult_q32 < 0LL ||
        cfg->pred_detect_thresh_q32 < 0LL || cfg->mom_breakout_thresh_ppb < 0LL ||
        cfg->mom_chase_gain_ppb < 0LL || cfg->mom_crowd_mult_ppb < 0LL ||
        cfg->meanrev_overshoot_thresh_ppb < 0LL || cfg->meanrev_fade_gain_ppb < 0LL ||
        cfg->meanrev_max_rebate_ppb < 0LL || cfg->meanrev_inv_limit_micro < 0LL ||
        cfg->liq_drawdown_trigger_ppb < 0LL || cfg->liq_linear_gain_ppb < 0LL ||
        cfg->liq_quad_gain_ppb < 0LL || cfg->liq_max_cascade_ppb < 0LL ||
        cfg->prng_jitter_ppb < 0LL || cfg->prng_jitter_ppb > RATE_PPB_SCALE) {
        return V15_MA_INVALID_ARGUMENT;
    }

    // Staged buffers for strict atomic rollback on any arithmetic/clock/causality error.
    std::vector<V15MaAssetState> work_assets(prev_assets, prev_assets + n_assets);
    std::vector<V15MaStepOutput> work_outputs(n_assets);

    i128 cash_femto = prev_account->cash_femto.to_i128();
    i128 fees_femto = prev_account->fees_femto.to_i128();
    i128 turnover_femto = prev_account->turnover_femto.to_i128();
    i128 slippage_femto_total = prev_account->realized_slippage_femto.to_i128();
    const i128 prev_nav_femto = prev_account->nav_femto.to_i128();
    const i128 prev_peak_nav_raw = prev_account->peak_nav_femto.to_i128();
    const i128 eff_prev_peak_nav = (prev_peak_nav_raw > 0) ? prev_peak_nav_raw : prev_nav_femto;

    // Causal account drawdown BEFORE current step execution (purely <= bar_open_ts_ns).
    int64_t acct_dd_ppb = 0LL;
    if (eff_prev_peak_nav > 0 && eff_prev_peak_nav > prev_nav_femto) {
        i128 dd_diff = 0;
        if (!checked_sub_i128(eff_prev_peak_nav, prev_nav_femto, dd_diff)) {
            return V15_MA_ARITH_OVERFLOW;
        }
        u128 dd_u = 0;
        if (!mul_div_u128_u64_by_u128(static_cast<u128>(dd_diff),
                                      static_cast<uint64_t>(RATE_PPB_SCALE),
                                      static_cast<u128>(eff_prev_peak_nav), dd_u) ||
            dd_u > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
            return V15_MA_ARITH_OVERFLOW;
        }
        acct_dd_ppb = std::min(static_cast<int64_t>(dd_u), RATE_PPB_SCALE);
    }

    i128 mtm_femto = 0;

    for (uint32_t i = 0U; i < n_assets; ++i) {
        auto &asset = work_assets[i];
        const auto &bar = bars[i];
        auto &out = work_outputs[i];
        std::memset(&out, 0, sizeof(V15MaStepOutput));
        out.exec_reason = V15_EXEC_NO_ORDER;

        // Validate bar causality and wire invariants (including reserved zero padding!)
        if (asset.reserved0 != 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
        for (uint8_t rb : bar.reserved) {
            if (rb != 0U) {
                return V15_MA_INVALID_ARGUMENT;
            }
        }
        if ((bar.clock_presence_flags & ~V15_MA_CLK_ALL_PRESENT) != 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
        // P0-B4-2: Explicit execution-time provenance (NO INT64_MAX sentinel overloading!)
        constexpr int64_t kMinTsSentinel = std::numeric_limits<int64_t>::min();
        const bool has_tape_clk = (bar.clock_presence_flags & V15_MA_CLK_TAPE_PRESENT) != 0U;
        const bool has_pc_clk = (bar.clock_presence_flags & V15_MA_CLK_PREV_CLOSE_PRESENT) != 0U;
        const bool has_adv_clk = (bar.clock_presence_flags & V15_MA_CLK_ADV_PRESENT) != 0U;
        const bool has_sig_clk = (bar.clock_presence_flags & V15_MA_CLK_SIGMA_PRESENT) != 0U;
        if (has_tape_clk) {
            if (bar.tape_avail_ts_ns == kMinTsSentinel ||
                bar.tape_avail_ts_ns > cfg->bar_open_ts_ns) {
                return V15_MA_CAUSALITY_VIOLATION;
            }
        } else if (bar.tape_ofi_micro != 0LL) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_pc_clk || bar.prev_close_avail_ts_ns == kMinTsSentinel ||
            bar.prev_close_avail_ts_ns > cfg->bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_adv_clk || bar.adv_avail_ts_ns == kMinTsSentinel ||
            bar.adv_avail_ts_ns > cfg->bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_sig_clk || bar.sigma_avail_ts_ns == kMinTsSentinel ||
            bar.sigma_avail_ts_ns > cfg->bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if ((bar.bar_tradability_bits & TRAD_BITS_RESERVED_MASK) != 0U ||
            (asset.tradability_bits & TRAD_BITS_RESERVED_MASK) != 0U ||
            (asset.active_pop_mask & ~POP_MASK_ALL) != 0U ||
            asset.last_order_sign < -1 || asset.last_order_sign > 1 ||
            bar.prev_close_px_i64 <= 0LL ||
            bar.adv_micro <= 0LL || bar.sigma_q32 < 0LL || bar.base_half_spread_ppb < 0LL ||
            bar.commission_ppb < 0LL) {
            return V15_MA_INVALID_ARGUMENT;
        }
        if (bar.agent_order_qty_micro == std::numeric_limits<int64_t>::min() ||
            asset.ewma_order_sign_q32 == std::numeric_limits<int64_t>::min()) {
            return V15_MA_ARITH_OVERFLOW;
        }

        // 1. Deterministic Philox4x32-10 draws for all 5 reactive counterparty populations
        std::array<std::array<uint32_t, 4>, V15_MA_NUM_POPS> pop_prng{};
        for (uint8_t pid = 0U; pid < static_cast<uint8_t>(V15_MA_NUM_POPS); ++pid) {
            const auto pst = philox4x32_10_ma(cfg->world_seed, cfg->episode_id, cfg->step_idx,
                                              asset.asset_uid, pid, 0U, pop_prng[pid]);
            if (pst != V15_MA_OK) {
                return pst;
            }
        }
        out.philox_w0 = pop_prng[POP_MM][0];

        // 2. Causal state decay BEFORE order arrival (OW transient & MM inventory)
        asset.ow_impact_q32 = decay_i64_with_exp_neg(asset.ow_impact_q32, cfg->rho_ow_step_q32);
        asset.mm_inventory_micro =
            decay_i64_with_exp_neg(asset.mm_inventory_micro, cfg->mm_inv_decay_q32);

        const int64_t eff_anchor_px =
            (asset.anchor_px_i64 > 0LL) ? asset.anchor_px_i64 : bar.prev_close_px_i64;
        const int64_t eff_peak_px =
            (asset.peak_px_i64 > 0LL) ? asset.peak_px_i64 : bar.prev_close_px_i64;

        // 3. Tradability & participation gating (strictly causal)
        const uint16_t bits = bar.bar_tradability_bits;
        asset.tradability_bits = bits;

        int64_t desired = bar.agent_order_qty_micro;
        uint32_t exec_reason = (desired == 0LL) ? V15_EXEC_NO_ORDER : V15_EXEC_OK;

        if ((bits & TRAD_BIT_HALTED) != 0U || bar.open_px_i64 <= 0LL) {
            if (desired != 0LL) {
                exec_reason = V15_EXEC_HALTED;
            }
            desired = 0LL;
        } else if (desired > 0LL && (bits & TRAD_BIT_BUY_EXEC) == 0U) {
            desired = 0LL;
            exec_reason = V15_EXEC_SIDE_FORBIDDEN;
        } else if (desired < 0LL && (bits & TRAD_BIT_SELL_EXEC) == 0U) {
            desired = 0LL;
            exec_reason = V15_EXEC_SIDE_FORBIDDEN;
        } else if (desired != 0LL && bar.max_part_qty_micro > 0LL) {
            const uint64_t abs_d = abs_i64_to_u64(desired);
            if (abs_d > static_cast<uint64_t>(bar.max_part_qty_micro)) {
                desired = (desired > 0LL) ? bar.max_part_qty_micro : -bar.max_part_qty_micro;
                exec_reason = V15_EXEC_PARTIAL_CAP;
            }
        }

        const int32_t cur_sign = (desired > 0LL) ? 1 : ((desired < 0LL) ? -1 : 0);
        const uint64_t abs_exec_u = abs_i64_to_u64(desired);
        const uint32_t mask = asset.active_pop_mask;

        // 4. Causal open-time market observables (NEVER touches bar.close_px_i64!)
        int64_t gap_ret_ppb = 0LL;
        if (bar.open_px_i64 > 0LL && eff_anchor_px > 0LL) {
            int64_t px_delta = 0LL;
            if (!checked_sub_i64(bar.open_px_i64, eff_anchor_px, px_delta) ||
                !div_ppb_i64_checked(px_delta, eff_anchor_px, gap_ret_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        int64_t asset_dd_ppb = 0LL;
        if (bar.open_px_i64 > 0LL && eff_peak_px > bar.open_px_i64) {
            int64_t dd_px = 0LL;
            if (!checked_sub_i64(eff_peak_px, bar.open_px_i64, dd_px) ||
                !div_ppb_i64_checked(dd_px, eff_peak_px, asset_dd_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            asset_dd_ppb = std::min(asset_dd_ppb, RATE_PPB_SCALE);
        }
        const int64_t eff_dd_ppb = std::max(asset_dd_ppb, acct_dd_ppb);
        out.effective_drawdown_ppb = eff_dd_ppb;

        // Exact square-root participation scale: sigma_sqrt_ppb = sigma * sqrt(|q| / ADV) * 1e9
        int64_t sigma_sqrt_ppb = 0LL;
        if (abs_exec_u > 0ULL && bar.sigma_q32 > 0LL) {
            u128 sqrt_part_q32 = 0;
            const auto sst = isqrt_muldiv_u256(static_cast<u128>(abs_exec_u), 64U,
                                               static_cast<u128>(bar.adv_micro), false,
                                               sqrt_part_q32);
            if (sst != V15_SIM_OK) {
                return (sst == V15_SIM_DIV_BY_ZERO) ? V15_MA_DIV_BY_ZERO : V15_MA_ARITH_OVERFLOW;
            }
            u128 prod_sig = 0;
            if (!checked_mul_u128(static_cast<u128>(bar.sigma_q32), sqrt_part_q32, prod_sig)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const u128 s_sp_q32 = round_ties_even_shr_u128(prod_sig, 32U);
            u128 prod_ppb = 0;
            if (!checked_mul_u128(s_sp_q32, static_cast<u128>(RATE_PPB_SCALE), prod_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const u128 sp_ppb = round_ties_even_shr_u128(prod_ppb, 32U);
            if (sp_ppb > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
                return V15_MA_ARITH_OVERFLOW;
            }
            sigma_sqrt_ppb = static_cast<int64_t>(sp_ppb);
        }

        // 5. Evaluate ALL 5 Reactive Counterparty Populations (strictly causal!)
        // -----------------------------------------------------------------------
        // Population 0: POP_MM (Adaptive Market Makers)
        // -----------------------------------------------------------------------
        int64_t mm_spread_ppb = bar.base_half_spread_ppb;
        int64_t mm_skew_ppb = 0LL;
        int64_t total_jitter_ppb = 0LL;
        if ((mask & POP_MASK_MM) != 0U) {
            // Causal OFI toxicity: rolling_ofi + causal tape_ofi + current agent order
            i128 ofi_sum = static_cast<i128>(asset.rolling_ofi_micro) +
                           static_cast<i128>(bar.tape_ofi_micro) + static_cast<i128>(desired);
            int64_t ofi_sum_i64 = 0LL;
            if (!narrow_i128_to_i64(ofi_sum, ofi_sum_i64)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            int64_t tox_q32 = 0LL;
            const int64_t abs_ofi_i64 =
                (ofi_sum_i64 == std::numeric_limits<int64_t>::min())
                    ? std::numeric_limits<int64_t>::max()
                    : static_cast<int64_t>(abs_i64_to_u64(ofi_sum_i64));
            if (!div_q32_i64_checked(abs_ofi_i64, bar.adv_micro, tox_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            tox_q32 = std::min<int64_t>(tox_q32, int64_t{4} * Q32_ONE_I64);
            int64_t spread_add = 0LL;
            if (!mul_q32_i64_checked(cfg->mm_toxicity_k_ppb, tox_q32, spread_add) ||
                !checked_add_i64(bar.base_half_spread_ppb, spread_add, mm_spread_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            // Avellaneda-Stoikov inventory skew: negative MM inventory (agent bought) => positive skew
            int64_t mm_inv_q32 = 0LL;
            if (!div_q32_i64_checked(asset.mm_inventory_micro, bar.adv_micro, mm_inv_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            mm_inv_q32 = clamp_i64(mm_inv_q32, -int64_t{4} * Q32_ONE_I64, int64_t{4} * Q32_ONE_I64);
            int64_t raw_skew = 0LL;
            if (!mul_q32_i64_checked(cfg->mm_inv_skew_k_ppb, mm_inv_q32, raw_skew)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (raw_skew == std::numeric_limits<int64_t>::min()) {
                return V15_MA_ARITH_OVERFLOW;
            }
            mm_skew_ppb = -raw_skew;
            const int64_t j0 = philox_symmetric_jitter(pop_prng[POP_MM][0], cfg->prng_jitter_ppb);
            if (!checked_add_i64(total_jitter_ppb, j0, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // -----------------------------------------------------------------------
        // Population 1: POP_PREDATOR (Predatory Impact Arbitrageurs)
        // -----------------------------------------------------------------------
        int64_t pred_detect_q32 = 0LL;
        int64_t pred_frontrun_ppb = 0LL;
        if ((mask & POP_MASK_PREDATOR) != 0U && cur_sign != 0) {
            const bool same_dir_cont =
                (cur_sign == asset.last_order_sign) && (asset.same_dir_streak >= 1U);
            const int64_t signed_prior_dir =
                (cur_sign > 0) ? asset.ewma_order_sign_q32 : -asset.ewma_order_sign_q32;
            const bool persistent_dir = (signed_prior_dir >= cfg->pred_detect_thresh_q32);

            if (same_dir_cont || persistent_dir) {
                const int64_t dir_comp = clamp_i64(signed_prior_dir, 0LL, Q32_ONE_I64);
                const int64_t streak_raw =
                    static_cast<int64_t>(std::min(asset.same_dir_streak, 4U)) * (Q32_ONE_I64 / 4LL);
                const int64_t streak_comp = clamp_i64(streak_raw, 0LL, Q32_ONE_I64);
                const int64_t ac_comp = clamp_i64(asset.ewma_autocorr_q32, 0LL, Q32_ONE_I64);

                int64_t unif_comp = 0LL;
                if (same_dir_cont && asset.last_agent_order_micro != 0LL) {
                    const uint64_t a1 = abs_exec_u;
                    const uint64_t a0 = abs_i64_to_u64(asset.last_agent_order_micro);
                    const uint64_t mx = std::max(a1, a0);
                    const uint64_t diff = (a1 >= a0) ? (a1 - a0) : (a0 - a1);
                    u128 diff_q32 = 0;
                    if (mx > 0ULL &&
                        round_ties_even_div_u128(static_cast<u128>(diff) << 32U,
                                                 static_cast<u128>(mx), diff_q32)) {
                        if (diff_q32 < static_cast<u128>(Q32_ONE)) {
                            unif_comp = Q32_ONE_I64 - static_cast<int64_t>(diff_q32);
                        }
                    }
                }
                const i128 avg_sum = static_cast<i128>(dir_comp) + static_cast<i128>(streak_comp) +
                                     static_cast<i128>(ac_comp) + static_cast<i128>(unif_comp);
                pred_detect_q32 = clamp_i64(static_cast<int64_t>(avg_sum / 4), 0LL, Q32_ONE_I64);

                int64_t base_fr = 0LL;
                int64_t mult_det_q32 = 0LL;
                int64_t sqrt_fr = 0LL;
                int64_t mag_fr = 0LL;
                if (!mul_q32_i64_checked(cfg->pred_impact_k_ppb, pred_detect_q32, base_fr) ||
                    !mul_q32_i64_checked(cfg->pred_sqrt_mult_q32, pred_detect_q32, mult_det_q32) ||
                    !mul_q32_i64_checked(sigma_sqrt_ppb, mult_det_q32, sqrt_fr) ||
                    !checked_add_i64(base_fr, sqrt_fr, mag_fr)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                pred_frontrun_ppb = (cur_sign > 0) ? mag_fr : -mag_fr;
            }
            const int64_t j1 =
                philox_symmetric_jitter(pop_prng[POP_PREDATOR][0], cfg->prng_jitter_ppb);
            if (!checked_add_i64(total_jitter_ppb, j1, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // -----------------------------------------------------------------------
        // Population 2: POP_MOMENTUM (Momentum Chasers)
        // -----------------------------------------------------------------------
        int64_t mom_crowd_ppb = 0LL;
        if ((mask & POP_MASK_MOMENTUM) != 0U) {
            const int64_t abs_gap = (gap_ret_ppb == std::numeric_limits<int64_t>::min())
                                        ? std::numeric_limits<int64_t>::max()
                                        : static_cast<int64_t>(abs_i64_to_u64(gap_ret_ppb));
            if (abs_gap > cfg->mom_breakout_thresh_ppb) {
                const int32_t mom_dir = (gap_ret_ppb > 0LL) ? 1 : -1;
                const int64_t exc_ppb =
                    std::min(abs_gap - cfg->mom_breakout_thresh_ppb, MAX_BREAKOUT_EXCESS_PPB);
                int64_t chase_ppb = 0LL;
                if (!mul_ppb_i64_checked(exc_ppb, cfg->mom_chase_gain_ppb, chase_ppb)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                int64_t crowd_add = 0LL;
                if (cur_sign == mom_dir && sigma_sqrt_ppb > 0LL) {
                    if (!mul_ppb_i64_checked(sigma_sqrt_ppb, cfg->mom_crowd_mult_ppb, crowd_add)) {
                        return V15_MA_ARITH_OVERFLOW;
                    }
                }
                int64_t mag_mom = 0LL;
                if (!checked_add_i64(chase_ppb, crowd_add, mag_mom)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                mom_crowd_ppb = (mom_dir > 0) ? mag_mom : -mag_mom;
            }
            const int64_t j2 =
                philox_symmetric_jitter(pop_prng[POP_MOMENTUM][0], cfg->prng_jitter_ppb);
            if (!checked_add_i64(total_jitter_ppb, j2, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // -----------------------------------------------------------------------
        // Population 3: POP_MEANREV (Mean-Reversion LPs with Explicit Inventory Cap)
        // -----------------------------------------------------------------------
        int64_t meanrev_shift_ppb = 0LL;
        int64_t meanrev_inv_delta = 0LL;
        if ((mask & POP_MASK_MEANREV) != 0U && cfg->meanrev_inv_limit_micro > 0LL) {
            const int64_t limit = cfg->meanrev_inv_limit_micro;
            const int64_t abs_gap = (gap_ret_ppb == std::numeric_limits<int64_t>::min())
                                        ? std::numeric_limits<int64_t>::max()
                                        : static_cast<int64_t>(abs_i64_to_u64(gap_ret_ppb));
            if (abs_gap > cfg->meanrev_overshoot_thresh_ppb) {
                const int32_t fade_dir = (gap_ret_ppb > 0LL) ? -1 : 1; // Fade overshoot
                // Compute exact remaining headroom inside [-limit, +limit]
                const i128 hr_raw = (fade_dir < 0)
                                        ? (static_cast<i128>(asset.meanrev_inventory_micro) +
                                           static_cast<i128>(limit))
                                        : (static_cast<i128>(limit) -
                                           static_cast<i128>(asset.meanrev_inventory_micro));
                const int64_t headroom =
                    (hr_raw <= 0) ? 0LL : static_cast<int64_t>(std::min<i128>(hr_raw, limit));
                if (headroom > 0LL) {
                    int64_t cap_q32 = 0LL;
                    if (!div_q32_i64_checked(headroom, limit, cap_q32)) {
                        return V15_MA_ARITH_OVERFLOW;
                    }
                    cap_q32 = clamp_i64(cap_q32, 0LL, Q32_ONE_I64);
                    const int64_t exc_ppb = std::min(abs_gap - cfg->meanrev_overshoot_thresh_ppb,
                                                     MAX_BREAKOUT_EXCESS_PPB);
                    int64_t raw_fade = 0LL;
                    int64_t scaled_fade = 0LL;
                    if (!mul_ppb_i64_checked(exc_ppb, cfg->meanrev_fade_gain_ppb, raw_fade) ||
                        !mul_q32_i64_checked(raw_fade, cap_q32, scaled_fade)) {
                        return V15_MA_ARITH_OVERFLOW;
                    }
                    scaled_fade = std::min(scaled_fade, cfg->meanrev_max_rebate_ppb);
                    meanrev_shift_ppb = (fade_dir > 0) ? scaled_fade : -scaled_fade;
                    // LP absorbs contra-side flow up to headroom when agent trades opposite to fade
                    if (cur_sign != 0 && cur_sign == -fade_dir) {
                        const int64_t take =
                            static_cast<int64_t>(std::min<uint64_t>(abs_exec_u,
                                                                    static_cast<uint64_t>(headroom)));
                        meanrev_inv_delta = (fade_dir > 0) ? take : -take;
                    }
                }
            }
            const int64_t j3 =
                philox_symmetric_jitter(pop_prng[POP_MEANREV][0], cfg->prng_jitter_ppb);
            if (!checked_add_i64(total_jitter_ppb, j3, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // -----------------------------------------------------------------------
        // Population 4: POP_LIQUIDATOR (Forced Liquidators / Margin-Call Cascades)
        // -----------------------------------------------------------------------
        int64_t liq_cascade_ppb = 0LL;
        int64_t liq_spread_add_ppb = 0LL;
        if ((mask & POP_MASK_LIQUIDATOR) != 0U) {
            if (eff_dd_ppb > cfg->liq_drawdown_trigger_ppb) {
                const int64_t dd_exc = eff_dd_ppb - cfg->liq_drawdown_trigger_ppb;
                int64_t lin_term = 0LL;
                int64_t dd_sq = 0LL;
                int64_t quad_term = 0LL;
                int64_t cascade_mag = 0LL;
                if (!mul_ppb_i64_checked(dd_exc, cfg->liq_linear_gain_ppb, lin_term) ||
                    !mul_ppb_i64_checked(dd_exc, dd_exc, dd_sq) ||
                    !mul_ppb_i64_checked(dd_sq, cfg->liq_quad_gain_ppb, quad_term) ||
                    !checked_add_i64(lin_term, quad_term, cascade_mag)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                cascade_mag = std::min(cascade_mag, cfg->liq_max_cascade_ppb);
                liq_cascade_ppb = -cascade_mag; // Tail fire-sale pressure is strictly downward
                liq_spread_add_ppb = cascade_mag / 2LL;
            }
            const int64_t j4 =
                philox_symmetric_jitter(pop_prng[POP_LIQUIDATOR][0], cfg->prng_jitter_ppb);
            if (!checked_add_i64(total_jitter_ppb, j4, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // 6. Obizhaeva-Wang Square-Root Impact Update & Execution Pricing
        int64_t ow_step_ppb = 0LL;
        if (desired != 0LL && sigma_sqrt_ppb > 0LL && cfg->ow_lambda_q32 > 0ULL) {
            u128 ow_u = 0;
            if (!checked_mul_u128(static_cast<u128>(sigma_sqrt_ppb),
                                  static_cast<u128>(cfg->ow_lambda_q32), ow_u)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const u128 ow_scaled = round_ties_even_shr_u128(ow_u, 32U);
            if (ow_scaled > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const int64_t ow_mag_ppb = static_cast<int64_t>(ow_scaled);
            ow_step_ppb = (cur_sign > 0) ? ow_mag_ppb : -ow_mag_ppb;

            // Convert ppb delta to Q32.32 and accumulate into asset.ow_impact_q32
            int64_t ow_delta_q32 = 0LL;
            if (!div_q32_i64_checked(ow_step_ppb, RATE_PPB_SCALE, ow_delta_q32) ||
                !checked_add_i64(asset.ow_impact_q32, ow_delta_q32, asset.ow_impact_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }
        int64_t ow_total_ppb = 0LL;
        if (!mul_q32_i64_checked(RATE_PPB_SCALE, asset.ow_impact_q32, ow_total_ppb)) {
            return V15_MA_ARITH_OVERFLOW;
        }

        int64_t total_half_spread_ppb = 0LL;
        if (!checked_add_i64(mm_spread_ppb, liq_spread_add_ppb, total_half_spread_ppb)) {
            return V15_MA_ARITH_OVERFLOW;
        }

        out.mm_spread_ppb = total_half_spread_ppb;
        out.mm_skew_ppb = mm_skew_ppb;
        out.predator_frontrun_ppb = pred_frontrun_ppb;
        out.momentum_crowd_ppb = mom_crowd_ppb;
        out.meanrev_shift_ppb = meanrev_shift_ppb;
        out.liquidator_cascade_ppb = liq_cascade_ppb;
        out.ow_impact_ppb = ow_total_ppb;
        out.prng_jitter_ppb = total_jitter_ppb;
        out.predator_detect_q32 = pred_detect_q32;
        out.exec_reason = exec_reason;

        if (desired != 0LL) {
            const i128 signed_shift_128 =
                static_cast<i128>(mm_skew_ppb) + static_cast<i128>(pred_frontrun_ppb) +
                static_cast<i128>(mom_crowd_ppb) + static_cast<i128>(meanrev_shift_ppb) +
                static_cast<i128>(liq_cascade_ppb) + static_cast<i128>(ow_total_ppb) +
                static_cast<i128>(total_jitter_ppb);
            const i128 spread_signed_128 =
                (cur_sign > 0) ? static_cast<i128>(total_half_spread_ppb)
                               : -static_cast<i128>(total_half_spread_ppb);
            i128 total_adj_128 = 0;
            if (!checked_add_i128(signed_shift_128, spread_signed_128, total_adj_128)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (total_adj_128 < static_cast<i128>(MIN_TOTAL_ADJ_PPB)) {
                total_adj_128 = static_cast<i128>(MIN_TOTAL_ADJ_PPB);
            }
            i128 px_shift_prod = 0;
            i128 px_shift = 0;
            i128 cand_px = 0;
            if (!checked_mul_i128(static_cast<i128>(bar.open_px_i64), total_adj_128,
                                  px_shift_prod) ||
                !round_ties_even_div_i128(px_shift_prod, static_cast<i128>(RATE_PPB_SCALE),
                                          px_shift) ||
                !checked_add_i128(static_cast<i128>(bar.open_px_i64), px_shift, cand_px)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (cand_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const int64_t exec_px = (cand_px > 1) ? static_cast<int64_t>(cand_px) : 1LL;

            const i128 notional = mul_i64_to_i128(desired, exec_px);
            const u128 abs_notional = abs_i128_to_u128(notional);
            u128 fee_u = 0;
            if (!mul_div_u128_ppb(abs_notional, static_cast<uint64_t>(bar.commission_ppb), fee_u) ||
                fee_u > static_cast<u128>(I128_MAX)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const i128 fee_i = static_cast<i128>(fee_u);

            const i128 px_diff = static_cast<i128>(exec_px) - static_cast<i128>(bar.open_px_i64);
            i128 slip_femto = 0;
            int64_t next_agent_qty = 0LL;
            if (!checked_mul_i128(static_cast<i128>(desired), px_diff, slip_femto) ||
                !checked_add_i64(asset.agent_qty_micro, desired, next_agent_qty) ||
                !checked_sub_i128(cash_femto, notional, cash_femto) ||
                !checked_sub_i128(cash_femto, fee_i, cash_femto) ||
                !checked_add_i128(fees_femto, fee_i, fees_femto) ||
                !checked_add_i128(turnover_femto, static_cast<i128>(abs_notional),
                                  turnover_femto) ||
                !checked_add_i128(slippage_femto_total, slip_femto, slippage_femto_total)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            asset.agent_qty_micro = next_agent_qty;
            asset.last_valid_mark_px_i64 = exec_px;

            out.exec_qty_micro = desired;
            out.exec_px_i64 = exec_px;
            out.fee_femto = V15I128Wire::from_i128(fee_i);
            out.notional_femto = V15I128Wire::from_i128(notional);
            out.slippage_femto = V15I128Wire::from_i128(slip_femto);

            // Counterparty inventory absorption (MM absorbs remaining contra-flow not taken by MR)
            if ((mask & POP_MASK_MEANREV) != 0U && meanrev_inv_delta != 0LL) {
                int64_t next_mr = 0LL;
                if (!checked_add_i64(asset.meanrev_inventory_micro, meanrev_inv_delta, next_mr)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                asset.meanrev_inventory_micro = clamp_i64(next_mr, -cfg->meanrev_inv_limit_micro,
                                                          cfg->meanrev_inv_limit_micro);
            }
            if ((mask & POP_MASK_MM) != 0U) {
                int64_t mm_delta = 0LL;
                if (!checked_sub_i64(-desired, meanrev_inv_delta, mm_delta) ||
                    !checked_add_i64(asset.mm_inventory_micro, mm_delta,
                                     asset.mm_inventory_micro)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
            }
        }

        // 7. Causal Post-Execution State Updates for NEXT step (t+1)
        // Update rolling OFI, EWMA order sign, lag-1 autocorrelation, and streak
        {
            int64_t inst_ofi = 0LL;
            if (!checked_add_i64(bar.tape_ofi_micro, desired, inst_ofi) ||
                !ewma_update_i64_checked(asset.rolling_ofi_micro, inst_ofi, cfg->ewma_decay_q32,
                                         asset.rolling_ofi_micro)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const int64_t cur_sign_q32 =
                (cur_sign > 0) ? Q32_ONE_I64 : ((cur_sign < 0) ? -Q32_ONE_I64 : 0LL);
            const int64_t inst_ac_q32 =
                (cur_sign != 0 && asset.last_order_sign != 0)
                    ? ((cur_sign == asset.last_order_sign) ? Q32_ONE_I64 : -Q32_ONE_I64)
                    : 0LL;
            if (!ewma_update_i64_checked(asset.ewma_order_sign_q32, cur_sign_q32,
                                         cfg->ewma_decay_q32, asset.ewma_order_sign_q32) ||
                !ewma_update_i64_checked(asset.ewma_autocorr_q32, inst_ac_q32, cfg->ewma_decay_q32,
                                         asset.ewma_autocorr_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (cur_sign == 0) {
                asset.same_dir_streak = 0U;
            } else if (cur_sign == asset.last_order_sign) {
                // P1-B4-1: saturate BEFORE adding 1U so UINT32_MAX never wraps to 0!
                asset.same_dir_streak =
                    (asset.same_dir_streak >= 1'000'000U) ? 1'000'000U : (asset.same_dir_streak + 1U);
            } else {
                asset.same_dir_streak = 1U;
            }
            asset.last_order_sign = cur_sign;
            asset.last_agent_order_micro = desired;
        }

        // 8. End-of-Step Mark-to-Market (ONLY step where bar.close_px_i64 is read!)
        int64_t mark_px = 0LL;
        if (bar.close_px_i64 > 0LL) {
            mark_px = bar.close_px_i64;
            asset.last_valid_mark_px_i64 = bar.close_px_i64;
        } else if (asset.last_valid_mark_px_i64 > 0LL) {
            mark_px = asset.last_valid_mark_px_i64;
        } else if (asset.agent_qty_micro != 0LL) {
            return V15_MA_INVALID_ARGUMENT;
        }

        if (mark_px > 0LL) {
            if (!ewma_update_i64_checked(eff_anchor_px, mark_px, cfg->ewma_decay_q32,
                                         asset.anchor_px_i64)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            asset.peak_px_i64 = std::max(eff_peak_px, mark_px);
        } else {
            asset.anchor_px_i64 = eff_anchor_px;
            asset.peak_px_i64 = eff_peak_px;
        }

        if (asset.agent_qty_micro != 0LL) {
            const i128 pos_val = mul_i64_to_i128(asset.agent_qty_micro, mark_px);
            if (!checked_add_i128(mtm_femto, pos_val, mtm_femto)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }
        asset.reserved0 = 0U;
    }

    i128 nav_femto = 0;
    if (!checked_add_i128(cash_femto, mtm_femto, nav_femto)) {
        return V15_MA_ARITH_OVERFLOW;
    }
    const i128 next_peak_nav = std::max(eff_prev_peak_nav, nav_femto);

    // Atomic commit to outputs
    std::copy(work_assets.begin(), work_assets.end(), next_assets);
    std::copy(work_outputs.begin(), work_outputs.end(), outputs);
    next_account->cash_femto = V15I128Wire::from_i128(cash_femto);
    next_account->fees_femto = V15I128Wire::from_i128(fees_femto);
    next_account->turnover_femto = V15I128Wire::from_i128(turnover_femto);
    next_account->nav_femto = V15I128Wire::from_i128(nav_femto);
    next_account->peak_nav_femto = V15I128Wire::from_i128(next_peak_nav);
    next_account->realized_slippage_femto = V15I128Wire::from_i128(slippage_femto_total);
    next_account->last_committed_ts_ns = cfg->bar_close_ts_ns;
    next_account->next_step_idx = static_cast<uint64_t>(cfg->step_idx) + 1ULL;
    next_account->has_committed_ts = 1U;
    std::memset(next_account->reserved, 0, sizeof(next_account->reserved));
    return V15_MA_OK;
    } catch (const std::bad_alloc &) {
        return V15_MA_ALLOC_FAILED;
    } catch (...) {
        return V15_MA_INVALID_ARGUMENT;
    }
}

void v15_ma_sha256_state_digest(uint32_t n_assets,
                                const mars_titan::v15::ma::V15MaAssetState *assets,
                                const mars_titan::v15::ma::V15MaAccountState *account,
                                const mars_titan::v15::ma::V15MaStepOutput *outputs,
                                uint8_t out_digest[32]) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::ma;
    if (out_digest == nullptr) {
        return;
    }
    Sha256 h;
    static constexpr char DOMAIN_TAG[12] = {'V', '1', '5', '_', 'M', 'A',
                                            '_', 'D', 'G', 'S', 'T', '1'};
    h.update(DOMAIN_TAG, sizeof(DOMAIN_TAG));
    sha256_update_u32_le(h, n_assets);
    sha256_update_u8(h, account != nullptr ? 1U : 0U);
    if (account != nullptr) {
        sha256_update_i128_wire(h, account->cash_femto);
        sha256_update_i128_wire(h, account->fees_femto);
        sha256_update_i128_wire(h, account->turnover_femto);
        sha256_update_i128_wire(h, account->nav_femto);
        sha256_update_i128_wire(h, account->peak_nav_femto);
        sha256_update_i128_wire(h, account->realized_slippage_femto);
        sha256_update_i64_le(h, account->last_committed_ts_ns);
        sha256_update_u64_le(h, account->next_step_idx);
        sha256_update_u8(h, account->has_committed_ts);
    }
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (assets != nullptr) {
            const auto &a = assets[i];
            sha256_update_i64_le(h, a.asset_uid);
            sha256_update_i64_le(h, a.agent_qty_micro);
            sha256_update_i64_le(h, a.mm_inventory_micro);
            sha256_update_i64_le(h, a.meanrev_inventory_micro);
            sha256_update_i64_le(h, a.rolling_ofi_micro);
            sha256_update_i64_le(h, a.ewma_order_sign_q32);
            sha256_update_i64_le(h, a.last_agent_order_micro);
            sha256_update_i64_le(h, a.ewma_autocorr_q32);
            sha256_update_i64_le(h, a.anchor_px_i64);
            sha256_update_i64_le(h, a.peak_px_i64);
            sha256_update_i64_le(h, a.ow_impact_q32);
            sha256_update_i64_le(h, a.last_valid_mark_px_i64);
            sha256_update_u32_le(h, a.same_dir_streak);
            sha256_update_i32_le(h, a.last_order_sign);
            sha256_update_u32_le(h, a.active_pop_mask);
            sha256_update_u16_le(h, a.tradability_bits);
            sha256_update_u8(h, a.market_id);
        }
        if (outputs != nullptr) {
            const auto &o = outputs[i];
            sha256_update_i64_le(h, o.exec_qty_micro);
            sha256_update_i64_le(h, o.exec_px_i64);
            sha256_update_i128_wire(h, o.fee_femto);
            sha256_update_i128_wire(h, o.notional_femto);
            sha256_update_i128_wire(h, o.slippage_femto);
            sha256_update_i64_le(h, o.mm_spread_ppb);
            sha256_update_i64_le(h, o.mm_skew_ppb);
            sha256_update_i64_le(h, o.predator_frontrun_ppb);
            sha256_update_i64_le(h, o.momentum_crowd_ppb);
            sha256_update_i64_le(h, o.meanrev_shift_ppb);
            sha256_update_i64_le(h, o.liquidator_cascade_ppb);
            sha256_update_i64_le(h, o.ow_impact_ppb);
            sha256_update_i64_le(h, o.prng_jitter_ppb);
            sha256_update_i64_le(h, o.predator_detect_q32);
            sha256_update_i64_le(h, o.effective_drawdown_ppb);
            sha256_update_u32_le(h, o.exec_reason);
            sha256_update_u32_le(h, o.philox_w0);
        }
    }
    const auto digest = h.finalize();
    std::memcpy(out_digest, digest.data(), 32U);
}

} // extern "C"
