#ifndef MARS_TITAN_V15_MULTIAGENT_SIM_HPP
#define MARS_TITAN_V15_MULTIAGENT_SIM_HPP

#include "v15_exact_math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mars_titan::v15::ma {

// ---------------------------------------------------------------------------
// V15 Tier B (Mejora E) — Bare-Metal C++20 Multi-Agent Adversarial Market Engine
// Pure exact integer arithmetic (int64_t ticks, __int128 femto-cash, Q32.32 fixed-point),
// natural alignof == 8 zero-padding C ABI wire structs, deterministic Philox4x32-10 PRNG.
// ---------------------------------------------------------------------------

inline constexpr uint32_t V15_MA_NUM_POPS = 5U;

enum V15MaPopId : uint8_t {
    POP_MM = 0,          // Adaptive Market Makers (toxicity spread + inventory skew)
    POP_PREDATOR = 1,    // Predatory Impact Arbitrageurs (autocorrelation & TWAP front-running)
    POP_MOMENTUM = 2,    // Momentum Chasers (breakout amplification & fill crowding)
    POP_MEANREV = 3,     // Mean-Reversion Liquidity Providers (bounded contra-liquidity on overshoots)
    POP_LIQUIDATOR = 4,  // Forced Liquidators / Margin-Call Cascades (non-linear tail fire-sale)
};

inline constexpr uint32_t POP_MASK_MM = 1U << POP_MM;
inline constexpr uint32_t POP_MASK_PREDATOR = 1U << POP_PREDATOR;
inline constexpr uint32_t POP_MASK_MOMENTUM = 1U << POP_MOMENTUM;
inline constexpr uint32_t POP_MASK_MEANREV = 1U << POP_MEANREV;
inline constexpr uint32_t POP_MASK_LIQUIDATOR = 1U << POP_LIQUIDATOR;
inline constexpr uint32_t POP_MASK_ALL =
    POP_MASK_MM | POP_MASK_PREDATOR | POP_MASK_MOMENTUM | POP_MASK_MEANREV | POP_MASK_LIQUIDATOR;

// Multi-agent simulation status codes (atomic rollback on any non-OK status)
enum V15MaStatus : int32_t {
    V15_MA_OK = 0,
    V15_MA_INVALID_ARGUMENT = 1,
    V15_MA_ARITH_OVERFLOW = 2,
    V15_MA_DIV_BY_ZERO = 3,
    V15_MA_CLOCK_NON_MONOTONIC = 4,
    V15_MA_CAUSALITY_VIOLATION = 5,
    V15_MA_COUNTER_EXHAUSTED = 6,
    V15_MA_ALLOC_FAILED = 7,
};

// Injective Philox4x32-10 PRNG keyed on (asset_uid, episode_id, step_idx, pop_id) + world_seed.
// Preserves all 64 bits of asset_uid and fails closed before counter wraparound.
inline V15MaStatus philox4x32_10_ma(uint32_t world_seed, uint32_t episode_id, uint32_t step_idx,
                                    int64_t asset_uid, uint8_t pop_id, uint32_t draw_ordinal,
                                    std::array<uint32_t, 4> &out) noexcept {
    if (pop_id >= V15_MA_NUM_POPS) {
        return V15_MA_INVALID_ARGUMENT;
    }
    if (step_idx == 0xFFFFFFFFU || draw_ordinal >= 0xFFFFFFU) {
        return V15_MA_COUNTER_EXHAUSTED;
    }
    const uint64_t uid_bits = static_cast<uint64_t>(asset_uid);
    const std::array<uint32_t, 4> ctr = {
        step_idx,
        static_cast<uint32_t>(uid_bits >> 32U),
        static_cast<uint32_t>(uid_bits & 0xFFFFFFFFULL),
        (static_cast<uint32_t>(pop_id) << 24U) | (draw_ordinal & 0xFFFFFFU),
    };
    const std::array<uint32_t, 2> key = {world_seed, episode_id};
    out = philox4x32_10_raw(ctr, key);
    return V15_MA_OK;
}

// ---------------------------------------------------------------------------
// Canonical Wire Structs (Natural alignof == 8, ZERO Hidden Padding)
// ---------------------------------------------------------------------------

struct V15MaAssetState {
    int64_t asset_uid;
    int64_t agent_qty_micro;         // Signed learning-agent inventory (1e-6 shares)
    int64_t mm_inventory_micro;      // POP_MM signed inventory (1e-6 shares)
    int64_t meanrev_inventory_micro; // POP_MEANREV bounded signed inventory (1e-6 shares)
    int64_t rolling_ofi_micro;       // Causal EWMA signed order flow imbalance (1e-6 shares)
    int64_t ewma_order_sign_q32;     // Causal Q32.32 EWMA of agent order direction [-2^32, +2^32]
    int64_t last_agent_order_micro;  // Prior committed agent executed order (1e-6 shares)
    int64_t ewma_autocorr_q32;       // Causal Q32.32 EWMA of same-direction lag-1 autocorrelation
    int64_t anchor_px_i64;           // Causal EWMA price anchor (1e-9, updated post-close for t+1)
    int64_t peak_px_i64;             // Causal running peak price (1e-9, updated post-close for t+1)
    int64_t ow_impact_q32;           // Signed Q32.32 Obizhaeva-Wang transient impact state
    int64_t last_valid_mark_px_i64;  // Last valid positive close/exec mark price (1e-9)
    uint32_t same_dir_streak;        // Consecutive same-direction agent fills
    int32_t last_order_sign;         // -1, 0, +1
    uint32_t active_pop_mask;        // Bitmask of enabled populations (bits 0..4; 0x1F = all 5)
    uint16_t tradability_bits;       // Unified §12.2 uint16 mask (bits 12..15 strictly 0)
    uint8_t market_id;               // V15MarketId (1=US, 2=CN, 3=CRYPTO)
    uint8_t reserved0;               // Explicit zero byte
};
static_assert(sizeof(V15MaAssetState) == 112);
static_assert(alignof(V15MaAssetState) == 8);
static_assert(offsetof(V15MaAssetState, same_dir_streak) == 96);
static_assert(offsetof(V15MaAssetState, active_pop_mask) == 104);
static_assert(offsetof(V15MaAssetState, tradability_bits) == 108);
static_assert(std::is_standard_layout_v<V15MaAssetState>);
static_assert(std::is_trivially_copyable_v<V15MaAssetState>);

// Explicit bar feature availability presence flags (P0-B4-2: NO INT64_MAX sentinel overloading!)
inline constexpr uint32_t V15_MA_CLK_TAPE_PRESENT = 1U << 0;
inline constexpr uint32_t V15_MA_CLK_PREV_CLOSE_PRESENT = 1U << 1;
inline constexpr uint32_t V15_MA_CLK_ADV_PRESENT = 1U << 2;
inline constexpr uint32_t V15_MA_CLK_SIGMA_PRESENT = 1U << 3;
inline constexpr uint32_t V15_MA_CLK_ALL_PRESENT =
    V15_MA_CLK_TAPE_PRESENT | V15_MA_CLK_PREV_CLOSE_PRESENT | V15_MA_CLK_ADV_PRESENT |
    V15_MA_CLK_SIGMA_PRESENT;

struct V15MaBarInput {
    int64_t prev_close_px_i64;       // Causal prior close price (1e-9, > 0)
    int64_t open_px_i64;             // Causal open execution price (1e-9, > 0 when tradable)
    int64_t close_px_i64;            // End-of-step MTM price (1e-9, NEVER read by execution pricing!)
    int64_t adv_micro;               // Causal trailing ADV (1e-6 shares, > 0)
    int64_t sigma_q32;               // Causal trailing daily volatility in Q32.32 (>= 0)
    int64_t base_half_spread_ppb;    // Baseline half-spread in 1e-9 (>= 0, 1 bps = 100_000 ppb)
    int64_t commission_ppb;          // Explicit fee rate in 1e-9 (>= 0)
    int64_t tape_ofi_micro;          // Causal historical tape OFI observed <= bar_open_ts_ns
    int64_t tape_avail_ts_ns;        // Availability ts of tape_ofi_micro (valid iff CLK_TAPE_PRESENT)
    int64_t prev_close_avail_ts_ns;  // Availability ts of prev_close_px_i64 (MUST <= bar_open_ts_ns)
    int64_t adv_avail_ts_ns;         // Availability ts of adv_micro (MUST <= bar_open_ts_ns)
    int64_t sigma_avail_ts_ns;       // Availability ts of sigma_q32 (MUST <= bar_open_ts_ns)
    int64_t agent_order_qty_micro;   // Signed learning-agent child order at bar_open_ts_ns
    int64_t max_part_qty_micro;      // Optional participation cap (<= 0 => unlimited)
    uint32_t clock_presence_flags;   // Explicit clock presence bits (bits 0..3; bits 4..31 strictly 0)
    uint16_t bar_tradability_bits;   // Session causal tradability bits (bits 12..15 strictly 0)
    uint8_t reserved[10];            // Explicit zero bytes (zero hidden compiler padding!)
};
static_assert(sizeof(V15MaBarInput) == 128);
static_assert(alignof(V15MaBarInput) == 8);
static_assert(offsetof(V15MaBarInput, tape_avail_ts_ns) == 64);
static_assert(offsetof(V15MaBarInput, prev_close_avail_ts_ns) == 72);
static_assert(offsetof(V15MaBarInput, adv_avail_ts_ns) == 80);
static_assert(offsetof(V15MaBarInput, sigma_avail_ts_ns) == 88);
static_assert(offsetof(V15MaBarInput, clock_presence_flags) == 112);
static_assert(offsetof(V15MaBarInput, bar_tradability_bits) == 116);
static_assert(std::is_standard_layout_v<V15MaBarInput>);
static_assert(std::is_trivially_copyable_v<V15MaBarInput>);

struct V15MaAccountState {
    V15I128Wire cash_femto;               // Authoritative cash ledger (1e-15)
    V15I128Wire fees_femto;               // Cumulative explicit fees paid (1e-15)
    V15I128Wire turnover_femto;           // Cumulative gross notional traded (1e-15)
    V15I128Wire nav_femto;                // Mark-to-market NAV = cash + sum(qty * mark_px)
    V15I128Wire peak_nav_femto;           // Causal running peak NAV for liquidation cascade trigger
    V15I128Wire realized_slippage_femto;  // Cumulative signed shortfall sum(q * (exec_px - open_px))
    int64_t last_committed_ts_ns;         // Last committed bar_close_ts_ns (monotonicity guard)
    uint64_t next_step_idx;               // Next step index = cfg->step_idx + 1
    uint8_t has_committed_ts;             // 1 = enforce step_ts_ns >= last_committed_ts_ns
    uint8_t reserved[7];                  // Explicit zero bytes
};
static_assert(sizeof(V15MaAccountState) == 120);
static_assert(alignof(V15MaAccountState) == 8);
static_assert(offsetof(V15MaAccountState, last_committed_ts_ns) == 96);
static_assert(offsetof(V15MaAccountState, has_committed_ts) == 112);
static_assert(std::is_standard_layout_v<V15MaAccountState>);
static_assert(std::is_trivially_copyable_v<V15MaAccountState>);

struct V15MaStepOutput {
    int64_t exec_qty_micro;
    int64_t exec_px_i64;
    V15I128Wire fee_femto;
    V15I128Wire notional_femto;
    V15I128Wire slippage_femto;           // exec_qty * (exec_px - open_px) (>0 = adverse cost)
    int64_t mm_spread_ppb;                // POP_MM effective half-spread (>= base_half_spread_ppb)
    int64_t mm_skew_ppb;                  // POP_MM signed inventory quote skew
    int64_t predator_frontrun_ppb;        // POP_PREDATOR signed front-running shift (adverse to agent)
    int64_t momentum_crowd_ppb;           // POP_MOMENTUM signed breakout chase + crowding shift
    int64_t meanrev_shift_ppb;            // POP_MEANREV signed bounded contra-liquidity shift
    int64_t liquidator_cascade_ppb;       // POP_LIQUIDATOR non-linear fire-sale shift (<= 0)
    int64_t ow_impact_ppb;                // Obizhaeva-Wang square-root + transient impact
    int64_t prng_jitter_ppb;              // Bounded deterministic Philox counterparty jitter
    int64_t predator_detect_q32;          // Predator predictability score in [0, Q32_ONE]
    int64_t effective_drawdown_ppb;       // Max(asset_dd, account_dd) triggering POP_LIQUIDATOR
    uint32_t exec_reason;                 // V15ExecReason
    uint32_t philox_w0;                   // Primary Philox word for audit traceability
};
static_assert(sizeof(V15MaStepOutput) == 152);
static_assert(alignof(V15MaStepOutput) == 8);
static_assert(offsetof(V15MaStepOutput, mm_spread_ppb) == 64);
static_assert(offsetof(V15MaStepOutput, exec_reason) == 144);
static_assert(std::is_standard_layout_v<V15MaStepOutput>);
static_assert(std::is_trivially_copyable_v<V15MaStepOutput>);

struct V15MaStepConfig {
    int64_t step_ts_ns;                   // Policy decision cutoff (observations MUST be <= step_ts_ns!)
    int64_t bar_open_ts_ns;               // Execution auction timestamp (MUST >= step_ts_ns)
    int64_t bar_close_ts_ns;              // Mark-to-market close timestamp (MUST >= bar_open_ts_ns)
    uint64_t rho_ow_step_q32;             // OW transient decay exponent per step (Q32.32)
    uint64_t ow_lambda_q32;               // OW square-root impact multiplier (Q32.32)
    uint64_t ewma_decay_q32;              // Exponential decay for rolling OFI / sign / anchor (Q32.32)
    uint64_t mm_inv_decay_q32;            // POP_MM inventory mean-reversion decay exponent (Q32.32)
    int64_t mm_toxicity_k_ppb;            // POP_MM spread widening per unit normalized OFI (ppb)
    int64_t mm_inv_skew_k_ppb;            // POP_MM quote skew per unit normalized inventory (ppb)
    int64_t pred_impact_k_ppb;            // POP_PREDATOR base front-run penalty at detect=1 (ppb)
    int64_t pred_sqrt_mult_q32;           // POP_PREDATOR multiplier on sigma*sqrt(q/ADV) (Q32.32)
    int64_t pred_detect_thresh_q32;       // POP_PREDATOR directional persistence activation threshold
    int64_t mom_breakout_thresh_ppb;      // POP_MOMENTUM breakout return trigger (ppb)
    int64_t mom_chase_gain_ppb;           // POP_MOMENTUM price chase gain per unit excess breakout (ppb)
    int64_t mom_crowd_mult_ppb;           // POP_MOMENTUM crowding multiplier on sigma*sqrt(q/ADV) (ppb)
    int64_t meanrev_overshoot_thresh_ppb; // POP_MEANREV transient overshoot trigger (ppb)
    int64_t meanrev_fade_gain_ppb;        // POP_MEANREV contra-liquidity fade gain (ppb)
    int64_t meanrev_max_rebate_ppb;       // POP_MEANREV maximum fade magnitude cap (ppb)
    int64_t meanrev_inv_limit_micro;      // POP_MEANREV strict inventory ceiling (> 0, 1e-6 shares)
    int64_t liq_drawdown_trigger_ppb;     // POP_LIQUIDATOR drawdown trigger threshold (ppb)
    int64_t liq_linear_gain_ppb;          // POP_LIQUIDATOR linear fire-sale gain (ppb)
    int64_t liq_quad_gain_ppb;            // POP_LIQUIDATOR quadratic convex tail cascade gain (ppb)
    int64_t liq_max_cascade_ppb;          // POP_LIQUIDATOR maximum cascade price impact cap (ppb)
    int64_t prng_jitter_ppb;              // Max symmetric deterministic Philox jitter bound (ppb)
    uint32_t world_seed;
    uint32_t episode_id;
    uint32_t step_idx;
    uint32_t n_assets;
};
static_assert(sizeof(V15MaStepConfig) == 208);
static_assert(alignof(V15MaStepConfig) == 8);
static_assert(offsetof(V15MaStepConfig, prng_jitter_ppb) == 184);
static_assert(offsetof(V15MaStepConfig, world_seed) == 192);
static_assert(std::is_standard_layout_v<V15MaStepConfig>);
static_assert(std::is_trivially_copyable_v<V15MaStepConfig>);

struct V15MaAbiLayout {
    uint64_t sizeof_asset_state;
    uint64_t alignof_asset_state;
    uint64_t sizeof_bar_input;
    uint64_t alignof_bar_input;
    uint64_t sizeof_account_state;
    uint64_t alignof_account_state;
    uint64_t sizeof_step_output;
    uint64_t alignof_step_output;
    uint64_t sizeof_step_config;
    uint64_t alignof_step_config;
    uint64_t offsetof_asset_active_pop_mask;
    uint64_t offsetof_bar_tape_avail_ts;
    uint64_t offsetof_account_has_committed_ts;
    uint64_t offsetof_output_mm_spread_ppb;
    uint64_t offsetof_output_exec_reason;
    uint64_t offsetof_cfg_world_seed;
};
static_assert(sizeof(V15MaAbiLayout) == 128);
static_assert(alignof(V15MaAbiLayout) == 8);
static_assert(std::is_standard_layout_v<V15MaAbiLayout>);
static_assert(std::is_trivially_copyable_v<V15MaAbiLayout>);

inline constexpr uint32_t V15_MA_OBS_FEATURES = 16U;
inline constexpr uint32_t V15_MA_ROLLOUT_MAX_THREADS = 4096U;

// Zero-copy contiguous SoA batched multi-agent rollout descriptor (0 hidden padding, LP64 align 8).
struct V15MaRolloutSoATape {
    uint32_t n_worlds;            // B >= 1
    uint32_t n_steps;             // T >= 1
    uint32_t n_assets;            // N >= 1
    uint32_t num_threads;         // 0 => OpenMP runtime default; >0 => explicit (<= 4096)
    uint8_t shared_clocks;        // 1 => clocks [T]; 0 => [B, T]
    uint8_t shared_bars;          // 1 => market bars [T, N]; 0 => [B, T, N]
    uint8_t per_world_actions;    // when shared_bars==1: 1 => qty [B, T, N], 0 => [T, N]
    uint8_t digest_mode;          // 0 => terminal step T-1 SHA-256; 1 => chained trajectory SHA-256
    uint8_t emit_obs_fp32;        // 1 => materialize [B, T, N, 16] strict IEEE FP32 causal obs
    uint8_t shared_config;        // 1 => base_configs[1] shared across B; 0 => base_configs[B]
    uint8_t reserved[2];          // Explicit zero padding (non-zero rejected fail-closed)

    const V15MaStepConfig *base_configs;       // [1] if shared_config==1 else [B] (REQUIRED)
    // Clocks: [T] if shared_clocks==1 else [B, T] (REQUIRED)
    const int64_t *step_ts_ns;
    const int64_t *bar_open_ts_ns;
    const int64_t *bar_close_ts_ns;
    // Required bar arrays: [T, N] if shared_bars==1 else [B, T, N]
    const int64_t *prev_close_px_i64;
    const int64_t *open_px_i64;
    const int64_t *close_px_i64;
    const int64_t *adv_micro;
    const int64_t *sigma_q32;
    const int64_t *base_half_spread_ppb;
    const int64_t *commission_ppb;
    // Required explicit availability clocks (P0-B4-2: zero silent timestamp fabrication!)
    const int64_t *prev_close_avail_ts_ns;
    const int64_t *adv_avail_ts_ns;
    const int64_t *sigma_avail_ts_ns;
    // Required action array: [T, N] if (shared_bars==1 && per_world_actions==0) else [B, T, N]
    const int64_t *agent_order_qty_micro;
    // Optional bar arrays (nullable -> 0 / default open flags / explicit clock_presence_flags)
    const int64_t *tape_ofi_micro;
    const int64_t *tape_avail_ts_ns;
    const int64_t *max_part_qty_micro;
    const uint32_t *clock_presence_flags;
    const uint16_t *bar_tradability_bits;
    // In-place mutable initial/terminal state [B, N] and [B] (committed atomically per world on OK)
    V15MaAssetState *io_asset_state;
    V15MaAccountState *io_account_state;
    // Optional pre-allocated outputs (every pointer individually nullable; out_obs_fp32 req iff emit_obs_fp32==1)
    double *out_nav_fp64;               // [B, T]
    double *out_net_pnl_fp64;           // [B, T]
    int64_t *out_exec_qty_micro;        // [B, T, N]
    int64_t *out_exec_px_i64;           // [B, T, N]
    float *out_obs_fp32;                // [B, T, N, 16] strict IEEE FP32
    V15MaStepOutput *out_last_outputs;  // [B, N]
    uint8_t *out_sha256_per_world;      // [B, 32]
    int32_t *out_world_status;          // [B]
};
static_assert(sizeof(V15MaRolloutSoATape) == 24U + 30U * sizeof(void *));
static_assert(alignof(V15MaRolloutSoATape) == alignof(void *));
static_assert(offsetof(V15MaRolloutSoATape, base_configs) == 24U);
static_assert(std::is_standard_layout_v<V15MaRolloutSoATape>);
static_assert(std::is_trivially_copyable_v<V15MaRolloutSoATape>);

struct V15MaSoaAbiLayout {
    uint64_t sizeof_tape;
    uint64_t alignof_tape;
    uint64_t offsetof_base_configs;
    uint64_t offsetof_io_asset_state;
    uint64_t offsetof_out_obs_fp32;
    uint64_t offsetof_out_sha256;
    uint32_t obs_features;
    uint32_t openmp_enabled;
};
static_assert(sizeof(V15MaSoaAbiLayout) == 56U);
static_assert(alignof(V15MaSoaAbiLayout) == 8U);
static_assert(std::is_standard_layout_v<V15MaSoaAbiLayout>);
static_assert(std::is_trivially_copyable_v<V15MaSoaAbiLayout>);

} // namespace mars_titan::v15::ma

extern "C" {

void v15_ma_get_abi_layout(mars_titan::v15::ma::V15MaAbiLayout *out_layout);

void v15_ma_get_soa_abi_layout(mars_titan::v15::ma::V15MaSoaAbiLayout *out_layout);

int32_t v15_ma_philox4x32_10(uint32_t world_seed, uint32_t episode_id, uint32_t step_idx,
                             int64_t asset_uid, uint8_t pop_id, uint32_t draw_ordinal,
                             uint32_t out[4]);

int32_t v15_ma_philox_symmetric_jitter(uint32_t world_seed, uint32_t episode_id, uint32_t step_idx,
                                       int64_t asset_uid, uint8_t pop_id, int64_t max_jitter_ppb,
                                       int64_t *out_jitter);

int32_t v15_ma_step_multiagent(const mars_titan::v15::ma::V15MaStepConfig *cfg,
                               const mars_titan::v15::ma::V15MaAssetState *prev_assets,
                               const mars_titan::v15::ma::V15MaBarInput *bars,
                               const mars_titan::v15::ma::V15MaAccountState *prev_account,
                               mars_titan::v15::ma::V15MaAssetState *next_assets,
                               mars_titan::v15::ma::V15MaAccountState *next_account,
                               mars_titan::v15::ma::V15MaStepOutput *outputs);

int32_t v15_ma_rollout_soa_execute(const mars_titan::v15::ma::V15MaRolloutSoATape *tape);

void v15_ma_sha256_state_digest(uint32_t n_assets,
                                const mars_titan::v15::ma::V15MaAssetState *assets,
                                const mars_titan::v15::ma::V15MaAccountState *account,
                                const mars_titan::v15::ma::V15MaStepOutput *outputs,
                                uint8_t out_digest[32]);

} // extern "C"

#endif // MARS_TITAN_V15_MULTIAGENT_SIM_HPP
