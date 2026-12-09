#ifndef MARS_TITAN_V15_ROLLOUT_SOA_HPP
#define MARS_TITAN_V15_ROLLOUT_SOA_HPP

#include "v15_exact_math.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mars_titan::v15::rollout {

// ---------------------------------------------------------------------------
// V15 Commit 3A — Zero-Copy Contiguous SoA Multi-Step C++20 Rollout Kernel
// ---------------------------------------------------------------------------
// Executes T contiguous simulation steps across B independent parallel worlds
// (N assets/world) via deterministic static-schedule OpenMP, calling the frozen
// v15_step_world_v3 & v15_sha256_full_state_digest C ABI kernels directly for
// guaranteed 0-bit SHA-256 parity with single-step WorldStepperV3.
//
// Portable IEEE-754 determinism across ARM64 (GB10) and x86-64 (RTX PRO 6000):
// Compile strictly with `-O3 -std=c++20 -fopenmp -fno-fast-math -ffp-contract=off`.
// Never use fast-math relaxation or platform-dependent libm transcendentals on hot paths.
// ---------------------------------------------------------------------------

inline constexpr uint32_t V15_ROLLOUT_MAX_THREADS = 4096U;

// Action generation mode per world
enum V15RolloutActionMode : uint8_t {
    V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO = 0,  // Exact bar target_delta_qty_micro (0-bit parity)
    V15_ROLLOUT_ACTION_TARGET_WEIGHT = 1,     // Batched causal target_weights_f64 -> delta qty
    V15_ROLLOUT_ACTION_LINEAR_POLICY = 2,     // Callback-free linear policy features_f64 * w + b
};

// Rollout-specific fail-closed status codes (disjoint from V15SimStatus 0..7)
enum V15RolloutStatus : int32_t {
    V15_ROLLOUT_OK = 0,
    V15_ROLLOUT_BUFFER_ALIASING = 100,
    V15_ROLLOUT_NONFINITE_INPUT = 101,
    V15_ROLLOUT_SEAL_VIOLATION = 102,
    V15_ROLLOUT_FM8_VIOLATION = 103,
    V15_ROLLOUT_MISALIGNED_POINTER = 104,
    V15_ROLLOUT_ALLOC_FAILED = 105,
};

// Per-world immutable configuration (naturally 8-byte aligned, zero hidden padding)
struct V15RolloutWorldConfig {
    uint64_t rho_ow_step_q32;          // OW decay exponent per step (Q32.32)
    uint64_t rho_refill_q32;           // LOB depletion refill rate per sec (Q32.32)
    uint64_t ow_lambda_trans_q32;      // OW transient impact coefficient (Q32.32)
    uint64_t ow_lambda_perm_q32;       // OW permanent impact coefficient (Q32.32)
    double max_abs_weight_f64;         // Per-asset |target_weight| clamp (finite >= 0)
    double gross_leverage_cap_f64;     // Per-FM-8 partition L1 gross cap (finite >= 0; 0 => uncapped)
    uint32_t world_seed;               // Philox world_seed
    uint32_t env_id;                   // Philox env_id
    uint32_t initial_step_idx;         // First step_idx (step t executes initial_step_idx + t)
    uint8_t strict_depl_overflow;      // 0 or 1
    uint8_t action_mode;               // V15RolloutActionMode (0, 1, or 2)
    uint8_t enforce_mode_a_seal;       // 1 => reject any ts >= SEAL_CUTOFF_TS_NS (2024-01-01Z)
    uint8_t enforce_fm8_single_market; // 1 => reject mixed-market assets within this world
};
static_assert(sizeof(V15RolloutWorldConfig) == 64);
static_assert(alignof(V15RolloutWorldConfig) == 8);
static_assert(offsetof(V15RolloutWorldConfig, max_abs_weight_f64) == 32);
static_assert(offsetof(V15RolloutWorldConfig, world_seed) == 48);
static_assert(offsetof(V15RolloutWorldConfig, strict_depl_overflow) == 60);
static_assert(offsetof(V15RolloutWorldConfig, enforce_fm8_single_market) == 63);
static_assert(std::is_standard_layout_v<V15RolloutWorldConfig>);
static_assert(std::is_trivially_copyable_v<V15RolloutWorldConfig>);

// Global execution descriptor (naturally 8-byte aligned, zero hidden padding)
struct V15RolloutExecParams {
    uint32_t n_worlds;            // B >= 1
    uint32_t n_steps;             // T >= 1
    uint32_t n_assets;            // N >= 1
    uint32_t num_threads;         // 0 => OpenMP runtime default (OMP_NUM_THREADS); >0 => explicit
    uint8_t shared_clocks;        // 1 => clocks have shape [T]; 0 => [B, T]
    uint8_t shared_bars;          // 1 => market bar SoA arrays have shape [T, N]; 0 => [B, T, N]
    uint8_t per_world_actions;    // When shared_bars==1 in DIRECT_QTY mode: 1 => qty [B,T,N], 0 => [T,N]
    uint8_t book_update_last_ts;  // 1 => set book.last_ts_ns = open_ts_ns on top-book update
    uint8_t reserved[4];
};
static_assert(sizeof(V15RolloutExecParams) == 24);
static_assert(alignof(V15RolloutExecParams) == 4);
static_assert(offsetof(V15RolloutExecParams, shared_clocks) == 16);
static_assert(offsetof(V15RolloutExecParams, book_update_last_ts) == 19);
static_assert(std::is_standard_layout_v<V15RolloutExecParams>);
static_assert(std::is_trivially_copyable_v<V15RolloutExecParams>);

// Contiguous zero-copy SoA bar & clock input views (naturally 8-byte aligned on LP64)
struct V15RolloutSoABarViews {
    // Clocks: [T] if shared_clocks==1, else [B, T] (REQUIRED non-null)
    const int64_t *decision_ts_ns;
    const int64_t *open_ts_ns;
    const int64_t *close_ts_ns;

    // Required market prices: [T, N] if shared_bars==1, else [B, T, N]
    const int64_t *prev_close_px_i64;
    const int64_t *open_px_i64;
    const int64_t *close_px_i64;

    // Optional bar fields (nullable -> canonical zero / default open flags)
    const int64_t *adv_micro;
    const int64_t *sigma_q32;
    const int64_t *dividend_px_i64;
    const int64_t *pay_dividend_px_i64;
    const int64_t *delist_recovery_px_i64;
    const int64_t *borrow_rate_ppb;
    const int64_t *funding_rate_ppb;
    const int64_t *buy_tax_ppb;
    const int64_t *sell_tax_ppb;
    const int64_t *commission_ppb;
    const int64_t *target_delta_qty_micro;  // Required when any world uses DIRECT_QTY_MICRO
    const int64_t *max_part_qty_micro;
    const uint64_t *ex_corp_event_id;
    const uint64_t *pay_corp_event_id;
    const uint32_t *currency_id;
    const uint16_t *bar_tradability_bits;   // Nullable -> TRAD_BITS_DEFAULT_OPEN
    const uint8_t *uptick_flag;             // Nullable -> 1
    const uint8_t *new_session_day;         // Nullable -> 1
    const uint8_t *has_book_l2;             // Nullable -> 0
    const uint8_t *has_contra_depth_at_limit; // Nullable -> 0
    const uint8_t *allow_relist;            // Nullable -> 0

    // Optional per-step L1 top-of-book quote updates (all 4 non-null or all 4 null)
    const int64_t *book_top_bid_px_i64;
    const int64_t *book_top_bid_qty_i64;
    const int64_t *book_top_ask_px_i64;
    const int64_t *book_top_ask_qty_i64;
};
static_assert(sizeof(V15RolloutSoABarViews) == 31 * sizeof(void *));
static_assert(alignof(V15RolloutSoABarViews) == alignof(void *));
static_assert(std::is_standard_layout_v<V15RolloutSoABarViews>);
static_assert(std::is_trivially_copyable_v<V15RolloutSoABarViews>);

// Contiguous zero-copy policy input views for callback-free TARGET_WEIGHT / LINEAR_POLICY paths
struct V15RolloutPolicyViews {
    const double *target_weights_f64;  // [B, T, N] for TARGET_WEIGHT mode
    const double *features_f64;        // [B, T, N, F] for LINEAR_POLICY mode
    const double *policy_weights_f64;  // [B, F] for LINEAR_POLICY mode
    const double *policy_bias_f64;     // [B] optional bias (nullable -> 0.0)
    const int32_t *fm8_partition_ids;  // [B, N] optional explicit FM-8 partition IDs (nullable -> market_id)
    uint32_t n_features;               // F (> 0 in LINEAR_POLICY mode)
    uint8_t use_softsign;              // 1 => rational softsign x/(1+|x|) in LINEAR_POLICY; 0 => linear
    uint8_t shared_features;           // 1 => features_f64 has shape [T, N, F]; 0 => [B, T, N, F]
    uint8_t reserved[2];
};
static_assert(sizeof(V15RolloutPolicyViews) == 5 * sizeof(void *) + 8);
static_assert(alignof(V15RolloutPolicyViews) == alignof(void *));
static_assert(std::is_standard_layout_v<V15RolloutPolicyViews>);
static_assert(std::is_trivially_copyable_v<V15RolloutPolicyViews>);

// Contiguous zero-copy pre-allocated output views (every pointer individually nullable)
struct V15RolloutSoAOutputs {
    double *out_nav;                         // [B, T] float64 NAV in currency units (nav_femto / 1e15)
    double *out_cash;                        // [B, T] float64 cash in currency units (cash_femto / 1e15)
    int64_t *out_positions;                  // [B, T, N] exact int64 qty_micro at step close
    double *out_step_costs;                  // [B, T] float64 incremental (step_fees + step_impact) / 1e15
    uint8_t *out_sha256_per_world;           // [B, 32] exact trajectory SHA-256 per world (0-bit parity!)
    int64_t *out_exec_qty_micro;             // [B, T, N] optional executed qty_micro
    uint32_t *out_exec_reason;               // [B, T, N] optional V15ExecReason per trade
    V15I128Wire *out_nav_femto;              // [B, T] optional lossless i128 NAV wire
    V15I128Wire *out_cash_femto;             // [B, T] optional lossless i128 cash wire
    V15I128Wire *out_step_costs_femto;       // [B, T] optional lossless i128 step cost wire
    V15AssetStateV3 *out_final_assets;       // [B, N] optional final asset states
    V15AccountStateV3 *out_final_accounts;   // [B] optional final account states
    V15FlatBookL2 *out_final_books;          // [B, N] optional final L2 books (requires initial_books != null)
    int32_t *out_world_status;               // [B] optional per-world status (written on all per-world/runtime outcomes; untouched on global ABI/aliasing/alignment errors)
};
static_assert(sizeof(V15RolloutSoAOutputs) == 14 * sizeof(void *));
static_assert(alignof(V15RolloutSoAOutputs) == alignof(void *));
static_assert(std::is_standard_layout_v<V15RolloutSoAOutputs>);
static_assert(std::is_trivially_copyable_v<V15RolloutSoAOutputs>);

// Runtime ABI layout descriptor exported to Python ctypes for sizeof/alignof/offsetof verification
struct V15RolloutAbiLayout {
    uint32_t sizeof_world_config;
    uint32_t alignof_world_config;
    uint32_t sizeof_exec_params;
    uint32_t alignof_exec_params;
    uint32_t sizeof_bar_views;
    uint32_t alignof_bar_views;
    uint32_t sizeof_policy_views;
    uint32_t alignof_policy_views;
    uint32_t sizeof_outputs;
    uint32_t alignof_outputs;
    uint32_t offsetof_world_cfg_max_w;
    uint32_t offsetof_world_cfg_seed;
    uint32_t offsetof_world_cfg_fm8;
    uint32_t offsetof_exec_shared_clocks;
    uint32_t offsetof_policy_n_features;
    uint32_t offsetof_outputs_sha256;
    uint32_t offsetof_outputs_world_status;
    uint32_t openmp_enabled;
};
static_assert(sizeof(V15RolloutAbiLayout) == 72);
static_assert(alignof(V15RolloutAbiLayout) == 4);
static_assert(std::is_standard_layout_v<V15RolloutAbiLayout>);
static_assert(std::is_trivially_copyable_v<V15RolloutAbiLayout>);

} // namespace mars_titan::v15::rollout

extern "C" {

void v15_rollout_soa_get_abi_layout(mars_titan::v15::rollout::V15RolloutAbiLayout *out_layout);

int32_t v15_rollout_soa_execute(
    const mars_titan::v15::rollout::V15RolloutExecParams *params,
    const mars_titan::v15::rollout::V15RolloutWorldConfig *world_configs,
    const mars_titan::v15::V15AssetStateV3 *initial_assets,
    const mars_titan::v15::V15AccountStateV3 *initial_accounts,
    const mars_titan::v15::V15FlatBookL2 *initial_books,
    const mars_titan::v15::rollout::V15RolloutSoABarViews *bars,
    const mars_titan::v15::rollout::V15RolloutPolicyViews *policy,
    mars_titan::v15::rollout::V15RolloutSoAOutputs *outputs);

// Wave-3B Bare-Metal Multi-Arch 0-ULP C ABI Kernels (SIMD8-EFT, K-REPRO-EFT, FM-8 LUT64, Native-SoA9)
int32_t v15_simd8_eft_dot_checked_f64(double bias, const double *feat, const double *weights,
                                      uint32_t n_feat, uint8_t force_portable, double *out_val);

int32_t v15_krepro_eft_sum_f64(const double *values, size_t count, int32_t num_threads,
                               uint8_t force_portable, double *out_hi, double *out_lo);

int32_t v15_krepro_eft_dot_f64(const double *a, const double *b, size_t count, int32_t num_threads,
                               uint8_t force_portable, double *out_hi, double *out_lo);

int32_t v15_fm8_lut64_center_f64(const double *values, const int32_t *partition_ids,
                                 uint32_t n_assets, uint8_t force_sort_ref, double *out_centered);

int32_t v15_native_soa9_clean_and_sort_f64(int64_t n_rows, const double *q_in_soa9,
                                           double *q_out_soa9, int32_t fixed_q50,
                                           int32_t num_threads, uint8_t force_portable);

} // extern "C"

#endif // MARS_TITAN_V15_ROLLOUT_SOA_HPP
