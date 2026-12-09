#include "v15_multiagent_sim.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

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
    // Exact 0-bit-identical u128 fast path when a * b fits in 128 bits.
    if (a <= (U128_MAX / static_cast<u128>(b))) {
        return round_ties_even_div_u128(a * static_cast<u128>(b), den, out);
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

inline bool ewma_update_i64_with_mult(int64_t prev_val, int64_t new_val, uint64_t mult,
                                      int64_t &out) noexcept {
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

// Exact unbiased symmetric jitter in [-max_jitter_ppb, +max_jitter_ppb] using
// 64-bit Philox words and Lemire's nearly divisionless rejection sampling (E[jitter] == 0).
inline V15MaStatus philox_symmetric_jitter_unbiased(
    uint32_t world_seed, uint32_t episode_id, uint32_t step_idx, int64_t asset_uid, uint8_t pop_id,
    const std::array<uint32_t, 4> &draw0, int64_t max_jitter_ppb, int64_t &out_jitter) noexcept {
    if (max_jitter_ppb <= 0LL) {
        out_jitter = 0LL;
        return V15_MA_OK;
    }
    const uint64_t span = 2ULL * static_cast<uint64_t>(max_jitter_ppb) + 1ULL;
    uint64_t x = (static_cast<uint64_t>(draw0[1]) << 32U) | static_cast<uint64_t>(draw0[0]);
    u128 m = static_cast<u128>(x) * static_cast<u128>(span);
    uint64_t l = static_cast<uint64_t>(m);
    if (l < span) {
        const uint64_t thresh = (0ULL - span) % span; // == 2^64 mod span
        bool use_hi_half = true;
        uint32_t next_ord = 1U;
        std::array<uint32_t, 4> cur_draw = draw0;
        while (l < thresh) {
            if (use_hi_half) {
                x = (static_cast<uint64_t>(cur_draw[3]) << 32U) |
                    static_cast<uint64_t>(cur_draw[2]);
                use_hi_half = false;
            } else {
                const auto st = philox4x32_10_ma(world_seed, episode_id, step_idx, asset_uid,
                                                 pop_id, next_ord, cur_draw);
                if (st != V15_MA_OK) {
                    return st;
                }
                ++next_ord;
                x = (static_cast<uint64_t>(cur_draw[1]) << 32U) |
                    static_cast<uint64_t>(cur_draw[0]);
                use_hi_half = true;
            }
            m = static_cast<u128>(x) * static_cast<u128>(span);
            l = static_cast<uint64_t>(m);
        }
    }
    const uint64_t idx = static_cast<uint64_t>(m >> 64U);
    out_jitter = static_cast<int64_t>(idx) - max_jitter_ppb;
    return V15_MA_OK;
}

inline bool ma_checked_mul_size(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool ma_is_aligned(const void *ptr, std::size_t align) noexcept {
    if (ptr == nullptr || align <= 1U) {
        return true;
    }
    return (reinterpret_cast<std::uintptr_t>(ptr) % align) == 0U;
}

inline bool ma_ranges_overlap(const void *pa, std::size_t bytes_a, const void *pb,
                              std::size_t bytes_b) noexcept {
    if (pa == nullptr || pb == nullptr || bytes_a == 0U || bytes_b == 0U) {
        return false;
    }
    const auto a0 = reinterpret_cast<std::uintptr_t>(pa);
    const auto b0 = reinterpret_cast<std::uintptr_t>(pb);
    if (bytes_a > std::numeric_limits<std::uintptr_t>::max() - a0 ||
        bytes_b > std::numeric_limits<std::uintptr_t>::max() - b0) {
        return true;
    }
    return (a0 < b0 + bytes_b) && (b0 < a0 + bytes_a);
}

struct MaSpan {
    const void *ptr;
    std::size_t bytes;
};

inline constexpr double MA_FEMTO_SCALE_F64 = 1'000'000'000'000'000.0;
inline constexpr double MA_PX_SCALE_F64 = 1'000'000'000.0;
inline constexpr double MA_QTY_SCALE_F64 = 1'000'000.0;
inline constexpr double MA_Q32_SCALE_F64 = 4294967296.0;

// Compile-time zero-padding verification for fast little-endian contiguous SHA-256 hashing.
static_assert(offsetof(V15MaAccountState, last_committed_ts_ns) == 96U);
static_assert(offsetof(V15MaAccountState, next_step_idx) == 104U);
static_assert(offsetof(V15MaAccountState, has_committed_ts) == 112U);
static_assert(offsetof(V15MaAccountState, reserved) == 113U);
static_assert(offsetof(V15MaAssetState, same_dir_streak) == 96U);
static_assert(offsetof(V15MaAssetState, last_order_sign) == 100U);
static_assert(offsetof(V15MaAssetState, active_pop_mask) == 104U);
static_assert(offsetof(V15MaAssetState, tradability_bits) == 108U);
static_assert(offsetof(V15MaAssetState, market_id) == 110U);
static_assert(offsetof(V15MaAssetState, reserved0) == 111U);
static_assert(offsetof(V15MaStepOutput, fee_femto) == 16U);
static_assert(offsetof(V15MaStepOutput, mm_spread_ppb) == 64U);
static_assert(offsetof(V15MaStepOutput, exec_reason) == 144U);
static_assert(offsetof(V15MaStepOutput, philox_w0) == 148U);
static_assert(sizeof(V15MaStepOutput) == 152U);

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

// Single-source-of-truth zero-allocation step kernel shared by v15_ma_step_multiagent (AoS)
// and v15_ma_rollout_soa_execute (batched SoA), guaranteeing 0-bit SHA-256 parity.
template <typename BarGetter>
inline int32_t step_multiagent_core(const V15MaStepConfig &cfg,
                                    const V15MaAssetState *__restrict__ prev_assets,
                                    BarGetter &&get_bar,
                                    const V15MaAccountState &prev_account,
                                    V15MaAssetState *__restrict__ work_assets,
                                    V15MaStepOutput *__restrict__ work_outputs,
                                    V15MaAccountState &next_account_out,
                                    float *__restrict__ obs_fp32_out) noexcept {
    const uint32_t n_assets = cfg.n_assets;
    if (n_assets == 0U) {
        return V15_MA_INVALID_ARGUMENT;
    }
    // Strict ABI canonical boolean & reserved-padding validation (P1-B4-2)
    if (prev_account.has_committed_ts > 1U) {
        return V15_MA_INVALID_ARGUMENT;
    }
    for (uint8_t b : prev_account.reserved) {
        if (b != 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
    }
    // Strict step-counter continuity preventing Philox counter reuse on resume (P1-B4-3)
    if (static_cast<uint64_t>(cfg.step_idx) != prev_account.next_step_idx) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    // S1-P1-15: Reject INT64_MIN and INT64_MIN+1 (PADDING_TS_NS) sentinels on ALL clock fields!
    if (is_ts_sentinel_i64(cfg.step_ts_ns) || is_ts_sentinel_i64(cfg.bar_open_ts_ns) ||
        is_ts_sentinel_i64(cfg.bar_close_ts_ns) ||
        (prev_account.has_committed_ts != 0U &&
         is_ts_sentinel_i64(prev_account.last_committed_ts_ns))) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    // Strict clock monotonicity: step_ts_ns >= last_committed_ts_ns and step <= open <= close.
    if (prev_account.has_committed_ts != 0U && cfg.step_ts_ns < prev_account.last_committed_ts_ns) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    if (cfg.bar_open_ts_ns < cfg.step_ts_ns || cfg.bar_close_ts_ns < cfg.bar_open_ts_ns) {
        return V15_MA_CLOCK_NON_MONOTONIC;
    }
    // Validate non-negative config parameters
    if (cfg.mm_toxicity_k_ppb < 0LL || cfg.mm_inv_skew_k_ppb < 0LL ||
        cfg.pred_impact_k_ppb < 0LL || cfg.pred_sqrt_mult_q32 < 0LL ||
        cfg.pred_detect_thresh_q32 < 0LL || cfg.mom_breakout_thresh_ppb < 0LL ||
        cfg.mom_chase_gain_ppb < 0LL || cfg.mom_crowd_mult_ppb < 0LL ||
        cfg.meanrev_overshoot_thresh_ppb < 0LL || cfg.meanrev_fade_gain_ppb < 0LL ||
        cfg.meanrev_max_rebate_ppb < 0LL || cfg.meanrev_inv_limit_micro < 0LL ||
        cfg.liq_drawdown_trigger_ppb < 0LL || cfg.liq_linear_gain_ppb < 0LL ||
        cfg.liq_quad_gain_ppb < 0LL || cfg.liq_max_cascade_ppb < 0LL ||
        cfg.prng_jitter_ppb < 0LL || cfg.prng_jitter_ppb > RATE_PPB_SCALE) {
        return V15_MA_INVALID_ARGUMENT;
    }

    i128 cash_femto = prev_account.cash_femto.to_i128();
    i128 fees_femto = prev_account.fees_femto.to_i128();
    i128 turnover_femto = prev_account.turnover_femto.to_i128();
    i128 slippage_femto_total = prev_account.realized_slippage_femto.to_i128();
    const i128 prev_nav_femto = prev_account.nav_femto.to_i128();
    const i128 prev_peak_nav_raw = prev_account.peak_nav_femto.to_i128();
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

    const bool open_avail_obs = (cfg.bar_open_ts_ns <= cfg.step_ts_ns);
    const float nav_obs_f32 =
        (obs_fp32_out != nullptr)
            ? static_cast<float>(static_cast<double>(prev_nav_femto) / MA_FEMTO_SCALE_F64)
            : 0.0f;

    // Hoist step-constant Q32.32 exponential decay factors once per step (0-bit identical).
    const uint64_t rho_ow_mult = exp_neg_q32(cfg.rho_ow_step_q32);
    const uint64_t mm_inv_mult = exp_neg_q32(cfg.mm_inv_decay_q32);
    const uint64_t ewma_mult = exp_neg_q32(cfg.ewma_decay_q32);

    i128 mtm_femto = 0;

    for (uint32_t i = 0U; i < n_assets; ++i) {
        V15MaAssetState asset = prev_assets[i];
        const V15MaBarInput bar = get_bar(i);
        V15MaStepOutput &out = work_outputs[i];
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
        // P0-B4-2 + S1-P1-15: Reject both INT64_MIN and INT64_MIN+1 (PADDING_TS_NS)!
        const bool has_tape_clk = (bar.clock_presence_flags & V15_MA_CLK_TAPE_PRESENT) != 0U;
        const bool has_pc_clk = (bar.clock_presence_flags & V15_MA_CLK_PREV_CLOSE_PRESENT) != 0U;
        const bool has_adv_clk = (bar.clock_presence_flags & V15_MA_CLK_ADV_PRESENT) != 0U;
        const bool has_sig_clk = (bar.clock_presence_flags & V15_MA_CLK_SIGMA_PRESENT) != 0U;
        if (has_tape_clk) {
            if (is_ts_sentinel_i64(bar.tape_avail_ts_ns) ||
                bar.tape_avail_ts_ns > cfg.bar_open_ts_ns) {
                return V15_MA_CAUSALITY_VIOLATION;
            }
        } else if (bar.tape_ofi_micro != 0LL) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_pc_clk || is_ts_sentinel_i64(bar.prev_close_avail_ts_ns) ||
            bar.prev_close_avail_ts_ns > cfg.bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_adv_clk || is_ts_sentinel_i64(bar.adv_avail_ts_ns) ||
            bar.adv_avail_ts_ns > cfg.bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        if (!has_sig_clk || is_ts_sentinel_i64(bar.sigma_avail_ts_ns) ||
            bar.sigma_avail_ts_ns > cfg.bar_open_ts_ns) {
            return V15_MA_CAUSALITY_VIOLATION;
        }
        // S1-P1-15: Enforce FM-8 canonical market_id in {1=US, 2=CN, 3=CRYPTO}!
        if (asset.market_id < V15_MARKET_US_EQ || asset.market_id > V15_MARKET_CRYPTO_24X7 ||
            (bar.bar_tradability_bits & TRAD_BITS_RESERVED_MASK) != 0U ||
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

        // Optional fused strict-IEEE FP32 causal observation writeback (NEVER reads close_px_i64!)
        if (obs_fp32_out != nullptr) {
            float *dst = obs_fp32_out + static_cast<std::size_t>(i) * V15_MA_OBS_FEATURES;
            const bool pc_vis = (bar.prev_close_avail_ts_ns <= cfg.step_ts_ns);
            const bool adv_vis = (bar.adv_avail_ts_ns <= cfg.step_ts_ns);
            const bool sig_vis = (bar.sigma_avail_ts_ns <= cfg.step_ts_ns);
            const bool tape_vis = has_tape_clk && (bar.tape_avail_ts_ns <= cfg.step_ts_ns);
            const int64_t anchor_vis_px =
                (asset.anchor_px_i64 > 0LL)
                    ? asset.anchor_px_i64
                    : (pc_vis ? bar.prev_close_px_i64 : 0LL);
            dst[0] = open_avail_obs ? 1.0f : 0.0f;
            dst[1] = open_avail_obs
                         ? static_cast<float>(static_cast<double>(bar.open_px_i64) / MA_PX_SCALE_F64)
                         : 0.0f;
            dst[2] = pc_vis
                         ? static_cast<float>(static_cast<double>(bar.prev_close_px_i64) /
                                              MA_PX_SCALE_F64)
                         : 0.0f;
            dst[3] = static_cast<float>(static_cast<double>(anchor_vis_px) / MA_PX_SCALE_F64);
            dst[4] = adv_vis
                         ? static_cast<float>(static_cast<double>(bar.adv_micro) / MA_QTY_SCALE_F64)
                         : 0.0f;
            dst[5] = sig_vis
                         ? static_cast<float>(static_cast<double>(bar.sigma_q32) / MA_Q32_SCALE_F64)
                         : 0.0f;
            dst[6] = tape_vis
                         ? static_cast<float>(static_cast<double>(bar.tape_ofi_micro) /
                                              MA_QTY_SCALE_F64)
                         : 0.0f;
            dst[7] = static_cast<float>(static_cast<double>(asset.agent_qty_micro) /
                                        MA_QTY_SCALE_F64);
            dst[8] = static_cast<float>(static_cast<double>(asset.mm_inventory_micro) /
                                        MA_QTY_SCALE_F64);
            dst[9] = static_cast<float>(static_cast<double>(asset.meanrev_inventory_micro) /
                                        MA_QTY_SCALE_F64);
            dst[10] = static_cast<float>(static_cast<double>(asset.rolling_ofi_micro) /
                                         MA_QTY_SCALE_F64);
            dst[11] = static_cast<float>(static_cast<double>(asset.ewma_order_sign_q32) /
                                         MA_Q32_SCALE_F64);
            dst[12] = static_cast<float>(static_cast<double>(asset.ewma_autocorr_q32) /
                                         MA_Q32_SCALE_F64);
            dst[13] =
                static_cast<float>(static_cast<double>(asset.ow_impact_q32) / MA_Q32_SCALE_F64);
            dst[14] = static_cast<float>(asset.same_dir_streak);
            dst[15] = nav_obs_f32;
        }

        // 1. Deterministic Philox4x32-10 draws for all 5 reactive counterparty populations
        std::array<std::array<uint32_t, 4>, V15_MA_NUM_POPS> pop_prng{};
        for (uint8_t pid = 0U; pid < static_cast<uint8_t>(V15_MA_NUM_POPS); ++pid) {
            const auto pst = philox4x32_10_ma(cfg.world_seed, cfg.episode_id, cfg.step_idx,
                                              asset.asset_uid, pid, 0U, pop_prng[pid]);
            if (pst != V15_MA_OK) {
                return pst;
            }
        }
        out.philox_w0 = pop_prng[POP_MM][0];

        // 2. Causal state decay BEFORE order arrival (OW transient & MM inventory)
        asset.ow_impact_q32 = decay_i64_with_mult(asset.ow_impact_q32, rho_ow_mult);
        asset.mm_inventory_micro = decay_i64_with_mult(asset.mm_inventory_micro, mm_inv_mult);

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
        int64_t mm_spread_ppb = bar.base_half_spread_ppb;
        int64_t mm_skew_ppb = 0LL;
        int64_t total_jitter_ppb = 0LL;
        if ((mask & POP_MASK_MM) != 0U) {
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
            if (!mul_q32_i64_checked(cfg.mm_toxicity_k_ppb, tox_q32, spread_add) ||
                !checked_add_i64(bar.base_half_spread_ppb, spread_add, mm_spread_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            int64_t mm_inv_q32 = 0LL;
            if (!div_q32_i64_checked(asset.mm_inventory_micro, bar.adv_micro, mm_inv_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            mm_inv_q32 = clamp_i64(mm_inv_q32, -int64_t{4} * Q32_ONE_I64, int64_t{4} * Q32_ONE_I64);
            int64_t raw_skew = 0LL;
            if (!mul_q32_i64_checked(cfg.mm_inv_skew_k_ppb, mm_inv_q32, raw_skew)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (raw_skew == std::numeric_limits<int64_t>::min()) {
                return V15_MA_ARITH_OVERFLOW;
            }
            mm_skew_ppb = -raw_skew;
            int64_t j0 = 0LL;
            const auto jst = philox_symmetric_jitter_unbiased(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, POP_MM,
                pop_prng[POP_MM], cfg.prng_jitter_ppb, j0);
            if (jst != V15_MA_OK) {
                return jst;
            }
            if (!checked_add_i64(total_jitter_ppb, j0, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        int64_t pred_detect_q32 = 0LL;
        int64_t pred_frontrun_ppb = 0LL;
        if ((mask & POP_MASK_PREDATOR) != 0U && cur_sign != 0) {
            const bool same_dir_cont =
                (cur_sign == asset.last_order_sign) && (asset.same_dir_streak >= 1U);
            const int64_t signed_prior_dir =
                (cur_sign > 0) ? asset.ewma_order_sign_q32 : -asset.ewma_order_sign_q32;
            const bool persistent_dir = (signed_prior_dir >= cfg.pred_detect_thresh_q32);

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
                if (!mul_q32_i64_checked(cfg.pred_impact_k_ppb, pred_detect_q32, base_fr) ||
                    !mul_q32_i64_checked(cfg.pred_sqrt_mult_q32, pred_detect_q32, mult_det_q32) ||
                    !mul_q32_i64_checked(sigma_sqrt_ppb, mult_det_q32, sqrt_fr) ||
                    !checked_add_i64(base_fr, sqrt_fr, mag_fr)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                pred_frontrun_ppb = (cur_sign > 0) ? mag_fr : -mag_fr;
            }
            int64_t j1 = 0LL;
            const auto jst = philox_symmetric_jitter_unbiased(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, POP_PREDATOR,
                pop_prng[POP_PREDATOR], cfg.prng_jitter_ppb, j1);
            if (jst != V15_MA_OK) {
                return jst;
            }
            if (!checked_add_i64(total_jitter_ppb, j1, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        int64_t mom_crowd_ppb = 0LL;
        if ((mask & POP_MASK_MOMENTUM) != 0U) {
            const int64_t abs_gap = (gap_ret_ppb == std::numeric_limits<int64_t>::min())
                                        ? std::numeric_limits<int64_t>::max()
                                        : static_cast<int64_t>(abs_i64_to_u64(gap_ret_ppb));
            if (abs_gap > cfg.mom_breakout_thresh_ppb) {
                const int32_t mom_dir = (gap_ret_ppb > 0LL) ? 1 : -1;
                const int64_t exc_ppb =
                    std::min(abs_gap - cfg.mom_breakout_thresh_ppb, MAX_BREAKOUT_EXCESS_PPB);
                int64_t chase_ppb = 0LL;
                if (!mul_ppb_i64_checked(exc_ppb, cfg.mom_chase_gain_ppb, chase_ppb)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                int64_t crowd_add = 0LL;
                if (cur_sign == mom_dir && sigma_sqrt_ppb > 0LL) {
                    if (!mul_ppb_i64_checked(sigma_sqrt_ppb, cfg.mom_crowd_mult_ppb, crowd_add)) {
                        return V15_MA_ARITH_OVERFLOW;
                    }
                }
                int64_t mag_mom = 0LL;
                if (!checked_add_i64(chase_ppb, crowd_add, mag_mom)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                mom_crowd_ppb = (mom_dir > 0) ? mag_mom : -mag_mom;
            }
            int64_t j2 = 0LL;
            const auto jst = philox_symmetric_jitter_unbiased(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, POP_MOMENTUM,
                pop_prng[POP_MOMENTUM], cfg.prng_jitter_ppb, j2);
            if (jst != V15_MA_OK) {
                return jst;
            }
            if (!checked_add_i64(total_jitter_ppb, j2, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        int64_t meanrev_shift_ppb = 0LL;
        int64_t meanrev_inv_delta = 0LL;
        if ((mask & POP_MASK_MEANREV) != 0U && cfg.meanrev_inv_limit_micro > 0LL) {
            const int64_t limit = cfg.meanrev_inv_limit_micro;
            const int64_t abs_gap = (gap_ret_ppb == std::numeric_limits<int64_t>::min())
                                        ? std::numeric_limits<int64_t>::max()
                                        : static_cast<int64_t>(abs_i64_to_u64(gap_ret_ppb));
            if (abs_gap > cfg.meanrev_overshoot_thresh_ppb) {
                const int32_t fade_dir = (gap_ret_ppb > 0LL) ? -1 : 1;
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
                    const int64_t exc_ppb = std::min(abs_gap - cfg.meanrev_overshoot_thresh_ppb,
                                                     MAX_BREAKOUT_EXCESS_PPB);
                    int64_t raw_fade = 0LL;
                    int64_t scaled_fade = 0LL;
                    if (!mul_ppb_i64_checked(exc_ppb, cfg.meanrev_fade_gain_ppb, raw_fade) ||
                        !mul_q32_i64_checked(raw_fade, cap_q32, scaled_fade)) {
                        return V15_MA_ARITH_OVERFLOW;
                    }
                    scaled_fade = std::min(scaled_fade, cfg.meanrev_max_rebate_ppb);
                    meanrev_shift_ppb = (fade_dir > 0) ? scaled_fade : -scaled_fade;
                    if (cur_sign != 0 && cur_sign == -fade_dir) {
                        const int64_t take =
                            static_cast<int64_t>(std::min<uint64_t>(abs_exec_u,
                                                                    static_cast<uint64_t>(headroom)));
                        meanrev_inv_delta = (fade_dir > 0) ? take : -take;
                    }
                }
            }
            int64_t j3 = 0LL;
            const auto jst = philox_symmetric_jitter_unbiased(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, POP_MEANREV,
                pop_prng[POP_MEANREV], cfg.prng_jitter_ppb, j3);
            if (jst != V15_MA_OK) {
                return jst;
            }
            if (!checked_add_i64(total_jitter_ppb, j3, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        int64_t liq_cascade_ppb = 0LL;
        int64_t liq_spread_add_ppb = 0LL;
        if ((mask & POP_MASK_LIQUIDATOR) != 0U) {
            if (eff_dd_ppb > cfg.liq_drawdown_trigger_ppb) {
                const int64_t dd_exc = eff_dd_ppb - cfg.liq_drawdown_trigger_ppb;
                int64_t lin_term = 0LL;
                int64_t dd_sq = 0LL;
                int64_t quad_term = 0LL;
                int64_t cascade_mag = 0LL;
                if (!mul_ppb_i64_checked(dd_exc, cfg.liq_linear_gain_ppb, lin_term) ||
                    !mul_ppb_i64_checked(dd_exc, dd_exc, dd_sq) ||
                    !mul_ppb_i64_checked(dd_sq, cfg.liq_quad_gain_ppb, quad_term) ||
                    !checked_add_i64(lin_term, quad_term, cascade_mag)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                cascade_mag = std::min(cascade_mag, cfg.liq_max_cascade_ppb);
                liq_cascade_ppb = -cascade_mag;
                liq_spread_add_ppb = cascade_mag / 2LL;
            }
            int64_t j4 = 0LL;
            const auto jst = philox_symmetric_jitter_unbiased(
                cfg.world_seed, cfg.episode_id, cfg.step_idx, asset.asset_uid, POP_LIQUIDATOR,
                pop_prng[POP_LIQUIDATOR], cfg.prng_jitter_ppb, j4);
            if (jst != V15_MA_OK) {
                return jst;
            }
            if (!checked_add_i64(total_jitter_ppb, j4, total_jitter_ppb)) {
                return V15_MA_ARITH_OVERFLOW;
            }
        }

        // 6. Obizhaeva-Wang Square-Root Impact Update & Execution Pricing
        int64_t ow_step_ppb = 0LL;
        if (desired != 0LL && sigma_sqrt_ppb > 0LL && cfg.ow_lambda_q32 > 0ULL) {
            u128 ow_u = 0;
            if (!checked_mul_u128(static_cast<u128>(sigma_sqrt_ppb),
                                  static_cast<u128>(cfg.ow_lambda_q32), ow_u)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const u128 ow_scaled = round_ties_even_shr_u128(ow_u, 32U);
            if (ow_scaled > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const int64_t ow_mag_ppb = static_cast<int64_t>(ow_scaled);
            ow_step_ppb = (cur_sign > 0) ? ow_mag_ppb : -ow_mag_ppb;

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

            if ((mask & POP_MASK_MEANREV) != 0U && meanrev_inv_delta != 0LL) {
                int64_t next_mr = 0LL;
                if (!checked_add_i64(asset.meanrev_inventory_micro, meanrev_inv_delta, next_mr)) {
                    return V15_MA_ARITH_OVERFLOW;
                }
                asset.meanrev_inventory_micro = clamp_i64(next_mr, -cfg.meanrev_inv_limit_micro,
                                                          cfg.meanrev_inv_limit_micro);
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
        {
            int64_t inst_ofi = 0LL;
            if (!checked_add_i64(bar.tape_ofi_micro, desired, inst_ofi) ||
                !ewma_update_i64_with_mult(asset.rolling_ofi_micro, inst_ofi, ewma_mult,
                                           asset.rolling_ofi_micro)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            const int64_t cur_sign_q32 =
                (cur_sign > 0) ? Q32_ONE_I64 : ((cur_sign < 0) ? -Q32_ONE_I64 : 0LL);
            const int64_t inst_ac_q32 =
                (cur_sign != 0 && asset.last_order_sign != 0)
                    ? ((cur_sign == asset.last_order_sign) ? Q32_ONE_I64 : -Q32_ONE_I64)
                    : 0LL;
            if (!ewma_update_i64_with_mult(asset.ewma_order_sign_q32, cur_sign_q32,
                                           ewma_mult, asset.ewma_order_sign_q32) ||
                !ewma_update_i64_with_mult(asset.ewma_autocorr_q32, inst_ac_q32, ewma_mult,
                                           asset.ewma_autocorr_q32)) {
                return V15_MA_ARITH_OVERFLOW;
            }
            if (cur_sign == 0) {
                asset.same_dir_streak = 0U;
            } else if (cur_sign == asset.last_order_sign) {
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
            if (!ewma_update_i64_with_mult(eff_anchor_px, mark_px, ewma_mult,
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
        work_assets[i] = asset;
    }

    i128 nav_femto = 0;
    if (!checked_add_i128(cash_femto, mtm_femto, nav_femto)) {
        return V15_MA_ARITH_OVERFLOW;
    }
    const i128 next_peak_nav = std::max(eff_prev_peak_nav, nav_femto);

    next_account_out.cash_femto = V15I128Wire::from_i128(cash_femto);
    next_account_out.fees_femto = V15I128Wire::from_i128(fees_femto);
    next_account_out.turnover_femto = V15I128Wire::from_i128(turnover_femto);
    next_account_out.nav_femto = V15I128Wire::from_i128(nav_femto);
    next_account_out.peak_nav_femto = V15I128Wire::from_i128(next_peak_nav);
    next_account_out.realized_slippage_femto = V15I128Wire::from_i128(slippage_femto_total);
    next_account_out.last_committed_ts_ns = cfg.bar_close_ts_ns;
    next_account_out.next_step_idx = static_cast<uint64_t>(cfg.step_idx) + 1ULL;
    next_account_out.has_committed_ts = 1U;
    std::memset(next_account_out.reserved, 0, sizeof(next_account_out.reserved));
    return V15_MA_OK;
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

void v15_ma_get_soa_abi_layout(mars_titan::v15::ma::V15MaSoaAbiLayout *out_layout) {
    using namespace mars_titan::v15::ma;
    if (out_layout == nullptr) {
        return;
    }
    out_layout->sizeof_tape = static_cast<uint64_t>(sizeof(V15MaRolloutSoATape));
    out_layout->alignof_tape = static_cast<uint64_t>(alignof(V15MaRolloutSoATape));
    out_layout->offsetof_base_configs =
        static_cast<uint64_t>(offsetof(V15MaRolloutSoATape, base_configs));
    out_layout->offsetof_io_asset_state =
        static_cast<uint64_t>(offsetof(V15MaRolloutSoATape, io_asset_state));
    out_layout->offsetof_out_obs_fp32 =
        static_cast<uint64_t>(offsetof(V15MaRolloutSoATape, out_obs_fp32));
    out_layout->offsetof_out_sha256 =
        static_cast<uint64_t>(offsetof(V15MaRolloutSoATape, out_sha256_per_world));
    out_layout->obs_features = V15_MA_OBS_FEATURES;
#if defined(_OPENMP)
    out_layout->openmp_enabled = 1U;
#else
    out_layout->openmp_enabled = 0U;
#endif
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

int32_t v15_ma_philox_symmetric_jitter(uint32_t world_seed, uint32_t episode_id, uint32_t step_idx,
                                       int64_t asset_uid, uint8_t pop_id, int64_t max_jitter_ppb,
                                       int64_t *out_jitter) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::ma;
    if (out_jitter == nullptr || max_jitter_ppb < 0LL || max_jitter_ppb > RATE_PPB_SCALE) {
        return V15_MA_INVALID_ARGUMENT;
    }
    std::array<uint32_t, 4> draw0{};
    const auto pst = philox4x32_10_ma(world_seed, episode_id, step_idx, asset_uid, pop_id, 0U,
                                      draw0);
    if (pst != V15_MA_OK) {
        return pst;
    }
    int64_t j = 0LL;
    const auto jst = philox_symmetric_jitter_unbiased(world_seed, episode_id, step_idx, asset_uid,
                                                      pop_id, draw0, max_jitter_ppb, j);
    if (jst != V15_MA_OK) {
        return jst;
    }
    *out_jitter = j;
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
        if (cfg == nullptr || prev_assets == nullptr || bars == nullptr ||
            prev_account == nullptr || next_assets == nullptr || next_account == nullptr ||
            outputs == nullptr) {
            return V15_MA_INVALID_ARGUMENT;
        }
        const uint32_t n_assets = cfg->n_assets;
        if (n_assets == 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
        // S1-P1-15: Reject overlapping output spans (prev==next remains safe via staged commit).
        std::size_t na_bytes = 0;
        std::size_t out_bytes = 0;
        if (!ma_checked_mul_size(n_assets, sizeof(V15MaAssetState), na_bytes) ||
            !ma_checked_mul_size(n_assets, sizeof(V15MaStepOutput), out_bytes)) {
            return V15_MA_ARITH_OVERFLOW;
        }
        if (ma_ranges_overlap(next_assets, na_bytes, outputs, out_bytes) ||
            ma_ranges_overlap(next_assets, na_bytes, next_account, sizeof(V15MaAccountState)) ||
            ma_ranges_overlap(outputs, out_bytes, next_account, sizeof(V15MaAccountState))) {
            return V15_MA_INVALID_ARGUMENT;
        }

        auto bar_fn = [bars](uint32_t i) noexcept -> const V15MaBarInput & { return bars[i]; };
        V15MaAccountState staged_acc{};
        int32_t rc = V15_MA_OK;

        constexpr uint32_t kStackCap = 64U;
        if (n_assets <= kStackCap) {
            std::array<V15MaAssetState, kStackCap> stack_assets{};
            std::array<V15MaStepOutput, kStackCap> stack_outputs{};
            rc = step_multiagent_core(*cfg, prev_assets, bar_fn, *prev_account, stack_assets.data(),
                                      stack_outputs.data(), staged_acc, nullptr);
            if (rc != V15_MA_OK) {
                return rc;
            }
            std::memcpy(next_assets, stack_assets.data(), na_bytes);
            std::memcpy(outputs, stack_outputs.data(), out_bytes);
            *next_account = staged_acc;
            return V15_MA_OK;
        }

        std::vector<V15MaAssetState> work_assets(n_assets);
        std::vector<V15MaStepOutput> work_outputs(n_assets);
        rc = step_multiagent_core(*cfg, prev_assets, bar_fn, *prev_account, work_assets.data(),
                                  work_outputs.data(), staged_acc, nullptr);
        if (rc != V15_MA_OK) {
            return rc;
        }
        std::memcpy(next_assets, work_assets.data(), na_bytes);
        std::memcpy(outputs, work_outputs.data(), out_bytes);
        *next_account = staged_acc;
        return V15_MA_OK;
    } catch (const std::bad_alloc &) {
        return V15_MA_ALLOC_FAILED;
    } catch (...) {
        return V15_MA_INVALID_ARGUMENT;
    }
}

int32_t v15_ma_rollout_soa_execute(const mars_titan::v15::ma::V15MaRolloutSoATape *tape) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::ma;

    try {
        if (tape == nullptr || !ma_is_aligned(tape, alignof(V15MaRolloutSoATape))) {
            return V15_MA_INVALID_ARGUMENT;
        }
        const uint32_t B = tape->n_worlds;
        const uint32_t T = tape->n_steps;
        const uint32_t N = tape->n_assets;
        if (B == 0U || T == 0U || N == 0U || tape->num_threads > V15_MA_ROLLOUT_MAX_THREADS ||
            tape->shared_clocks > 1U || tape->shared_bars > 1U || tape->per_world_actions > 1U ||
            tape->digest_mode > 1U || tape->emit_obs_fp32 > 1U || tape->shared_config > 1U ||
            tape->reserved[0] != 0U || tape->reserved[1] != 0U) {
            return V15_MA_INVALID_ARGUMENT;
        }
        if (tape->base_configs == nullptr || tape->step_ts_ns == nullptr ||
            tape->bar_open_ts_ns == nullptr || tape->bar_close_ts_ns == nullptr ||
            tape->prev_close_px_i64 == nullptr || tape->open_px_i64 == nullptr ||
            tape->close_px_i64 == nullptr || tape->adv_micro == nullptr ||
            tape->sigma_q32 == nullptr || tape->base_half_spread_ppb == nullptr ||
            tape->commission_ppb == nullptr || tape->prev_close_avail_ts_ns == nullptr ||
            tape->adv_avail_ts_ns == nullptr || tape->sigma_avail_ts_ns == nullptr ||
            tape->agent_order_qty_micro == nullptr || tape->io_asset_state == nullptr ||
            tape->io_account_state == nullptr) {
            return V15_MA_INVALID_ARGUMENT;
        }
        if (tape->emit_obs_fp32 != 0U && tape->out_obs_fp32 == nullptr) {
            return V15_MA_INVALID_ARGUMENT;
        }
        if (!ma_is_aligned(tape->base_configs, alignof(V15MaStepConfig)) ||
            !ma_is_aligned(tape->step_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->bar_open_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->bar_close_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->prev_close_px_i64, alignof(int64_t)) ||
            !ma_is_aligned(tape->open_px_i64, alignof(int64_t)) ||
            !ma_is_aligned(tape->close_px_i64, alignof(int64_t)) ||
            !ma_is_aligned(tape->adv_micro, alignof(int64_t)) ||
            !ma_is_aligned(tape->sigma_q32, alignof(int64_t)) ||
            !ma_is_aligned(tape->base_half_spread_ppb, alignof(int64_t)) ||
            !ma_is_aligned(tape->commission_ppb, alignof(int64_t)) ||
            !ma_is_aligned(tape->prev_close_avail_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->adv_avail_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->sigma_avail_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->agent_order_qty_micro, alignof(int64_t)) ||
            !ma_is_aligned(tape->tape_ofi_micro, alignof(int64_t)) ||
            !ma_is_aligned(tape->tape_avail_ts_ns, alignof(int64_t)) ||
            !ma_is_aligned(tape->max_part_qty_micro, alignof(int64_t)) ||
            !ma_is_aligned(tape->clock_presence_flags, alignof(uint32_t)) ||
            !ma_is_aligned(tape->bar_tradability_bits, alignof(uint16_t)) ||
            !ma_is_aligned(tape->io_asset_state, alignof(V15MaAssetState)) ||
            !ma_is_aligned(tape->io_account_state, alignof(V15MaAccountState)) ||
            !ma_is_aligned(tape->out_nav_fp64, alignof(double)) ||
            !ma_is_aligned(tape->out_net_pnl_fp64, alignof(double)) ||
            !ma_is_aligned(tape->out_exec_qty_micro, alignof(int64_t)) ||
            !ma_is_aligned(tape->out_exec_px_i64, alignof(int64_t)) ||
            !ma_is_aligned(tape->out_obs_fp32, alignof(float)) ||
            !ma_is_aligned(tape->out_last_outputs, alignof(V15MaStepOutput)) ||
            !ma_is_aligned(tape->out_world_status, alignof(int32_t))) {
            return V15_MA_INVALID_ARGUMENT;
        }

        std::size_t bn = 0, bt = 0, tn = 0, btn = 0, obs_elems = 0;
        if (!ma_checked_mul_size(B, N, bn) || !ma_checked_mul_size(B, T, bt) ||
            !ma_checked_mul_size(T, N, tn) || !ma_checked_mul_size(bt, N, btn)) {
            return V15_MA_ARITH_OVERFLOW;
        }
        if (tape->emit_obs_fp32 != 0U &&
            !ma_checked_mul_size(btn, V15_MA_OBS_FEATURES, obs_elems)) {
            return V15_MA_ARITH_OVERFLOW;
        }
        const std::size_t cfg_elems = (tape->shared_config != 0U) ? 1U : B;
        const std::size_t clk_elems = (tape->shared_clocks != 0U) ? T : bt;
        const std::size_t bar_elems = (tape->shared_bars != 0U) ? tn : btn;
        const std::size_t act_elems =
            (tape->shared_bars != 0U && tape->per_world_actions == 0U) ? tn : btn;

        // Disjoint span validation: outputs/io must never overlap each other or read-only inputs.
        std::array<MaSpan, 24> in_spans{};
        std::size_t n_in = 0U;
        auto add_in = [&](const void *p, std::size_t cnt, std::size_t esz) noexcept -> bool {
            if (p == nullptr || cnt == 0U) {
                return true;
            }
            std::size_t bytes = 0U;
            if (n_in >= in_spans.size() || !ma_checked_mul_size(cnt, esz, bytes)) {
                return false;
            }
            in_spans[n_in++] = MaSpan{p, bytes};
            return true;
        };
        std::array<MaSpan, 12> out_spans{};
        std::size_t n_out = 0U;
        auto add_out = [&](const void *p, std::size_t cnt, std::size_t esz) noexcept -> bool {
            if (p == nullptr || cnt == 0U) {
                return true;
            }
            std::size_t bytes = 0U;
            if (n_out >= out_spans.size() || !ma_checked_mul_size(cnt, esz, bytes)) {
                return false;
            }
            out_spans[n_out++] = MaSpan{p, bytes};
            return true;
        };

        // CN-P1-03: Treat the control struct [tape, tape + sizeof(V15MaRolloutSoATape)) itself as
        // a read-only input span so no output buffer can alias and overwrite tape mid-rollout.
        if (!add_in(tape, 1U, sizeof(V15MaRolloutSoATape)) ||
            !add_in(tape->base_configs, cfg_elems, sizeof(V15MaStepConfig)) ||
            !add_in(tape->step_ts_ns, clk_elems, sizeof(int64_t)) ||
            !add_in(tape->bar_open_ts_ns, clk_elems, sizeof(int64_t)) ||
            !add_in(tape->bar_close_ts_ns, clk_elems, sizeof(int64_t)) ||
            !add_in(tape->prev_close_px_i64, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->open_px_i64, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->close_px_i64, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->adv_micro, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->sigma_q32, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->base_half_spread_ppb, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->commission_ppb, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->prev_close_avail_ts_ns, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->adv_avail_ts_ns, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->sigma_avail_ts_ns, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->agent_order_qty_micro, act_elems, sizeof(int64_t)) ||
            !add_in(tape->tape_ofi_micro, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->tape_avail_ts_ns, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->max_part_qty_micro, bar_elems, sizeof(int64_t)) ||
            !add_in(tape->clock_presence_flags, bar_elems, sizeof(uint32_t)) ||
            !add_in(tape->bar_tradability_bits, bar_elems, sizeof(uint16_t)) ||
            !add_out(tape->io_asset_state, bn, sizeof(V15MaAssetState)) ||
            !add_out(tape->io_account_state, B, sizeof(V15MaAccountState)) ||
            !add_out(tape->out_nav_fp64, bt, sizeof(double)) ||
            !add_out(tape->out_net_pnl_fp64, bt, sizeof(double)) ||
            !add_out(tape->out_exec_qty_micro, btn, sizeof(int64_t)) ||
            !add_out(tape->out_exec_px_i64, btn, sizeof(int64_t)) ||
            !add_out(tape->emit_obs_fp32 != 0U ? tape->out_obs_fp32 : nullptr, obs_elems,
                     sizeof(float)) ||
            !add_out(tape->out_last_outputs, bn, sizeof(V15MaStepOutput)) ||
            !add_out(tape->out_sha256_per_world, B, 32U) ||
            !add_out(tape->out_world_status, B, sizeof(int32_t))) {
            return V15_MA_ARITH_OVERFLOW;
        }
        for (std::size_t oi = 0U; oi < n_out; ++oi) {
            for (std::size_t oj = oi + 1U; oj < n_out; ++oj) {
                if (ma_ranges_overlap(out_spans[oi].ptr, out_spans[oi].bytes, out_spans[oj].ptr,
                                      out_spans[oj].bytes)) {
                    return V15_MA_INVALID_ARGUMENT;
                }
            }
            for (std::size_t ii = 0U; ii < n_in; ++ii) {
                if (ma_ranges_overlap(out_spans[oi].ptr, out_spans[oi].bytes, in_spans[ii].ptr,
                                      in_spans[ii].bytes)) {
                    return V15_MA_INVALID_ARGUMENT;
                }
            }
        }

        // Pre-check uint32 step_idx exhaustion across T steps before launching parallel work.
        std::vector<int32_t> statuses(B, V15_MA_OK);

        const int64_t *__restrict__ p_step_ts = tape->step_ts_ns;
        const int64_t *__restrict__ p_open_ts = tape->bar_open_ts_ns;
        const int64_t *__restrict__ p_close_ts = tape->bar_close_ts_ns;
        const int64_t *__restrict__ p_pc = tape->prev_close_px_i64;
        const int64_t *__restrict__ p_open = tape->open_px_i64;
        const int64_t *__restrict__ p_close = tape->close_px_i64;
        const int64_t *__restrict__ p_adv = tape->adv_micro;
        const int64_t *__restrict__ p_sig = tape->sigma_q32;
        const int64_t *__restrict__ p_hsp = tape->base_half_spread_ppb;
        const int64_t *__restrict__ p_comm = tape->commission_ppb;
        const int64_t *__restrict__ p_pc_ts = tape->prev_close_avail_ts_ns;
        const int64_t *__restrict__ p_adv_ts = tape->adv_avail_ts_ns;
        const int64_t *__restrict__ p_sig_ts = tape->sigma_avail_ts_ns;
        const int64_t *__restrict__ p_act = tape->agent_order_qty_micro;
        const int64_t *__restrict__ p_tape = tape->tape_ofi_micro;
        const int64_t *__restrict__ p_tape_ts = tape->tape_avail_ts_ns;
        const int64_t *__restrict__ p_mpart = tape->max_part_qty_micro;
        const uint32_t *__restrict__ p_clk_flags = tape->clock_presence_flags;
        const uint16_t *__restrict__ p_tbits = tape->bar_tradability_bits;
        const uint32_t default_clk_flags =
            (p_tape_ts != nullptr)
                ? V15_MA_CLK_ALL_PRESENT
                : (V15_MA_CLK_PREV_CLOSE_PRESENT | V15_MA_CLK_ADV_PRESENT |
                   V15_MA_CLK_SIGMA_PRESENT);

#if defined(_OPENMP)
        // Respect explicit caller `num_threads > 0` up to hardware core count even when host
        // frameworks (e.g., PyTorch with OPENBLAS_NUM_THREADS=1) clamp `omp_get_max_threads()`.
        const int hw_limit = (tape->num_threads > 0U)
                                 ? std::max(1, omp_get_num_procs())
                                 : std::max(1, omp_get_max_threads());
        int eff_threads = (tape->num_threads > 0U) ? static_cast<int>(tape->num_threads) : hw_limit;
        const int max_useful =
            static_cast<int>(std::min<uint32_t>(B, static_cast<uint32_t>(hw_limit)));
        if (eff_threads > max_useful) {
            eff_threads = max_useful;
        }
        #pragma omp parallel for schedule(static) if (eff_threads > 1 && B > 1U) num_threads(eff_threads)
#endif
        for (int64_t wi = 0; wi < static_cast<int64_t>(B); ++wi) {
            const uint32_t b = static_cast<uint32_t>(wi);
            try {
                const std::size_t asset_off = static_cast<std::size_t>(b) * N;
                std::vector<V15MaAssetState> cur_assets(tape->io_asset_state + asset_off,
                                                        tape->io_asset_state + asset_off + N);
                std::vector<V15MaAssetState> next_assets(N);
                std::vector<V15MaStepOutput> cur_outputs(N);

                V15MaAccountState cur_acc = tape->io_account_state[b];
                V15MaAccountState next_acc{};
                V15MaStepConfig cfg =
                    (tape->shared_config != 0U) ? tape->base_configs[0] : tape->base_configs[b];
                cfg.n_assets = N;
                const uint64_t start_step_idx = cur_acc.next_step_idx;
                if (start_step_idx >= 0xFFFFFFFFULL ||
                    start_step_idx + static_cast<uint64_t>(T) > 0xFFFFFFFFULL) {
                    statuses[b] = V15_MA_COUNTER_EXHAUSTED;
                    continue;
                }

                const std::size_t clk_w =
                    (tape->shared_clocks != 0U) ? 0U : static_cast<std::size_t>(b) * T;
                const std::size_t bar_w =
                    (tape->shared_bars != 0U) ? 0U : static_cast<std::size_t>(b) * tn;
                const std::size_t act_w =
                    (tape->shared_bars != 0U && tape->per_world_actions == 0U)
                        ? 0U
                        : static_cast<std::size_t>(b) * tn;

                const bool want_sha = (tape->out_sha256_per_world != nullptr);
                const bool chain_sha = want_sha && (tape->digest_mode == 1U);
                Sha256 traj_hash;
                uint8_t step_dig[32]{};

                int32_t w_status = V15_MA_OK;
                for (uint32_t t = 0U; t < T; ++t) {
                    cfg.step_ts_ns = p_step_ts[clk_w + t];
                    cfg.bar_open_ts_ns = p_open_ts[clk_w + t];
                    cfg.bar_close_ts_ns = p_close_ts[clk_w + t];
                    cfg.step_idx = static_cast<uint32_t>(start_step_idx + static_cast<uint64_t>(t));

                    const std::size_t step_bar_off = bar_w + static_cast<std::size_t>(t) * N;
                    const std::size_t step_act_off = act_w + static_cast<std::size_t>(t) * N;

                    auto bar_fn = [=](uint32_t i) noexcept -> V15MaBarInput {
                        const std::size_t bi = step_bar_off + i;
                        V15MaBarInput bar{};
                        bar.prev_close_px_i64 = p_pc[bi];
                        bar.open_px_i64 = p_open[bi];
                        bar.close_px_i64 = p_close[bi];
                        bar.adv_micro = p_adv[bi];
                        bar.sigma_q32 = p_sig[bi];
                        bar.base_half_spread_ppb = p_hsp[bi];
                        bar.commission_ppb = p_comm[bi];
                        bar.tape_ofi_micro = (p_tape != nullptr) ? p_tape[bi] : 0LL;
                        bar.tape_avail_ts_ns =
                            (p_tape_ts != nullptr)
                                ? p_tape_ts[bi]
                                : std::numeric_limits<int64_t>::min();
                        bar.prev_close_avail_ts_ns = p_pc_ts[bi];
                        bar.adv_avail_ts_ns = p_adv_ts[bi];
                        bar.sigma_avail_ts_ns = p_sig_ts[bi];
                        bar.agent_order_qty_micro = p_act[step_act_off + i];
                        bar.max_part_qty_micro = (p_mpart != nullptr) ? p_mpart[bi] : 0LL;
                        bar.clock_presence_flags =
                            (p_clk_flags != nullptr) ? p_clk_flags[bi] : default_clk_flags;
                        bar.bar_tradability_bits =
                            (p_tbits != nullptr) ? p_tbits[bi] : TRAD_BITS_DEFAULT_OPEN;
                        return bar;
                    };

                    const std::size_t bt_idx = static_cast<std::size_t>(b) * T + t;
                    float *obs_ptr =
                        (tape->emit_obs_fp32 != 0U)
                            ? (tape->out_obs_fp32 +
                               bt_idx * static_cast<std::size_t>(N) * V15_MA_OBS_FEATURES)
                            : nullptr;

                    const int32_t st = step_multiagent_core(
                        cfg, cur_assets.data(), bar_fn, cur_acc, next_assets.data(),
                        cur_outputs.data(), next_acc, obs_ptr);
                    if (st != V15_MA_OK) {
                        w_status = st;
                        break;
                    }

                    const i128 next_nav_i = next_acc.nav_femto.to_i128();
                    if (tape->out_nav_fp64 != nullptr) {
                        tape->out_nav_fp64[bt_idx] =
                            static_cast<double>(next_nav_i) / MA_FEMTO_SCALE_F64;
                    }
                    if (tape->out_net_pnl_fp64 != nullptr) {
                        i128 pnl_i = 0;
                        if (!checked_sub_i128(next_nav_i, cur_acc.nav_femto.to_i128(), pnl_i)) {
                            w_status = V15_MA_ARITH_OVERFLOW;
                            break;
                        }
                        tape->out_net_pnl_fp64[bt_idx] =
                            static_cast<double>(pnl_i) / MA_FEMTO_SCALE_F64;
                    }
                    if (tape->out_exec_qty_micro != nullptr) {
                        int64_t *__restrict__ dq =
                            tape->out_exec_qty_micro + bt_idx * static_cast<std::size_t>(N);
                        for (uint32_t i = 0U; i < N; ++i) {
                            dq[i] = cur_outputs[i].exec_qty_micro;
                        }
                    }
                    if (tape->out_exec_px_i64 != nullptr) {
                        int64_t *__restrict__ dp =
                            tape->out_exec_px_i64 + bt_idx * static_cast<std::size_t>(N);
                        for (uint32_t i = 0U; i < N; ++i) {
                            dp[i] = cur_outputs[i].exec_px_i64;
                        }
                    }
                    if (chain_sha) {
                        v15_ma_sha256_state_digest(N, next_assets.data(), &next_acc,
                                                   cur_outputs.data(), step_dig);
                        traj_hash.update(step_dig, 32U);
                    }
                    cur_assets.swap(next_assets);
                    cur_acc = next_acc;
                }

                statuses[b] = w_status;
                if (w_status == V15_MA_OK) {
                    std::memcpy(tape->io_asset_state + asset_off, cur_assets.data(),
                                static_cast<std::size_t>(N) * sizeof(V15MaAssetState));
                    tape->io_account_state[b] = cur_acc;
                    if (tape->out_last_outputs != nullptr) {
                        std::memcpy(tape->out_last_outputs + asset_off, cur_outputs.data(),
                                    static_cast<std::size_t>(N) * sizeof(V15MaStepOutput));
                    }
                    if (want_sha) {
                        uint8_t *dst_dig =
                            tape->out_sha256_per_world + static_cast<std::size_t>(b) * 32U;
                        if (chain_sha) {
                            const auto fin = traj_hash.finalize();
                            std::memcpy(dst_dig, fin.data(), 32U);
                        } else {
                            v15_ma_sha256_state_digest(N, cur_assets.data(), &cur_acc,
                                                       cur_outputs.data(), dst_dig);
                        }
                    }
                }
            } catch (const std::bad_alloc &) {
                statuses[b] = V15_MA_ALLOC_FAILED;
            } catch (...) {
                statuses[b] = V15_MA_INVALID_ARGUMENT;
            }
        }

        int32_t first_err = V15_MA_OK;
        for (uint32_t b = 0U; b < B; ++b) {
            if (tape->out_world_status != nullptr) {
                tape->out_world_status[b] = statuses[b];
            }
            if (first_err == V15_MA_OK && statuses[b] != V15_MA_OK) {
                first_err = statuses[b];
            }
        }
        return first_err;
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
    // S1-P2-13: Hash explicit presence bits for account, assets, and outputs.
    const uint8_t presence[3] = {
        static_cast<uint8_t>(account != nullptr ? 1U : 0U),
        static_cast<uint8_t>(assets != nullptr ? 1U : 0U),
        static_cast<uint8_t>(outputs != nullptr ? 1U : 0U),
    };
    h.update(presence, sizeof(presence));
    if constexpr (std::endian::native == std::endian::little) {
        if (account != nullptr) {
            h.update(account, offsetof(V15MaAccountState, reserved)); // 113 packed LE bytes
        }
        for (uint32_t i = 0U; i < n_assets; ++i) {
            if (assets != nullptr) {
                h.update(&assets[i], offsetof(V15MaAssetState, reserved0)); // 111 packed LE bytes
            }
            if (outputs != nullptr) {
                h.update(&outputs[i], sizeof(V15MaStepOutput)); // 152 packed LE bytes
            }
        }
    } else {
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
    }
    const auto digest = h.finalize();
    std::memcpy(out_digest, digest.data(), 32U);
}

} // extern "C"
