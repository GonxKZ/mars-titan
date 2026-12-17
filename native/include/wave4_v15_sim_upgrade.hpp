#ifndef MARS_TITAN_WAVE4_V15_SIM_UPGRADE_HPP
#define MARS_TITAN_WAVE4_V15_SIM_UPGRADE_HPP

// MARS-TITAN V15 — Wave 4 Pillar A: C++20 `0-Femto` Market Simulator Upgrade (Locks 1–4)
// 3-Model Locked Master Spec (#844 Astra Team #5 + #855 Neon XHigh + #867 Carbon High).
//
// ZERO edits to frozen `native/` wire structs:
//   - Stage 1 preserves exact 0-byte V3 wire ABI:
//       V15AssetStateV3 (1520B), V15BarInputV3 (152B), V15AccountStateV3 (160B),
//       V15AccountExtV3 (80B), V15TradeOutputV3 (56B), V15StepConfigV3 (80B).
//   - Stage 2 adds optional nullptr-defaulted companion ABI structs:
//       V15BarInputV3Ex (208B), V15AssetStateV3Ex (1552B), V15StepConfigV3Ex (120B).
//   - Strict integer arithmetic (`i64`, `i128`, `UInt256`, `SInt256`, `UInt512`), 0 floats in
//     accounting, 0-femto ledger conservation, 0-bit C++20 <-> Python SHA-256 parity.

#include "v15_exact_math.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mars_titan::v15::wave4 {

// Lock 1: OW2 mode constant (`mode=2`, extending `V15OwImpactMode` without altering frozen header)
inline constexpr uint8_t V15_OW_IMPACT_GATHERAL_Q64_OW2 = 2U;

// Lock 2/4: Explicit sub-lot 0-quantity POV freeze sentinel (`0` = Stage-1 legacy unlimited,
// `-1` = explicit 0-qty POV freeze for illiquid microcaps where 5% ADV < 1 lot, `< -1` rejected!)
inline constexpr int64_t V15_POV_CAP_ZERO_SENTINEL = -1LL;

// Lock 4 Stage 2 wave4_flags bitmask (in V15StepConfigV3Ex::wave4_flags)
inline constexpr uint32_t W4_FLAG_TEMP_3_2_IMPACT = 1U << 0U;
inline constexpr uint32_t W4_FLAG_SEGREGATED_SHORT_PROCEEDS = 1U << 1U;
inline constexpr uint32_t W4_FLAG_3PIECE_PM_BISECTION = 1U << 2U;
inline constexpr uint32_t W4_FLAG_LOCATE_RECALL_QUEUE = 1U << 3U;
inline constexpr uint32_t W4_FLAG_REALISTIC_FORCED_LIQ = 1U << 4U;
inline constexpr uint32_t W4_FLAG_CROSS_IMPACT_OW3 = 1U << 5U;

// Wave 5 [E2]: Symmetrized 0-Femto OW3-Cross Companion Constants (0B break to 1552B AssetV3Ex!)
inline constexpr uint32_t W4_CROSS_MAX_FACTORS = 32U;
inline constexpr uint32_t W4_CROSS_MODES = 4U;  // 0=perm, 1..3=Prony transient

// Lock 4 Stage 2 phase flags (in V15BarInputV3Ex::phase_flags)
inline constexpr uint8_t W4_PHASE_AUCTION_OPEN = 1U << 0U;
inline constexpr uint8_t W4_PHASE_CONTINUOUS = 1U << 1U;
inline constexpr uint8_t W4_PHASE_HALT_REOPEN = 1U << 2U;

// Lock 4 Stage 2 Shumway delisting fallback tiers (when delist_recovery_px_i64 == 0)
//   0 = explicit delist_recovery_px_i64 (0 => -100% total loss)
//   1 = -30% recovery (70% of last market mark)
//   2 = -55% recovery (45% of last market mark)
//   3 = -100% recovery (0)
inline constexpr uint8_t W4_SHUMWAY_EXPLICIT = 0U;
inline constexpr uint8_t W4_SHUMWAY_MINUS_30 = 1U;
inline constexpr uint8_t W4_SHUMWAY_MINUS_55 = 2U;
inline constexpr uint8_t W4_SHUMWAY_MINUS_100 = 3U;

// Stage-1 ABI Lock assertions (0-byte V3 wire break verified at compile time!)
static_assert(sizeof(V15AssetStateV3) == 1520);
static_assert(sizeof(V15BarInputV3) == 152);
static_assert(sizeof(V15AccountStateV3) == 160);
static_assert(sizeof(V15AccountExtV3) == 80);
static_assert(sizeof(V15TradeOutputV3) == 56);
static_assert(sizeof(V15StepConfigV3) == 80);

// ---------------------------------------------------------------------------
// Lock 4 Stage 2 Optional Companion Structs (Exact Locked Byte Sizes!)
// ---------------------------------------------------------------------------

struct V15BarInputV3Ex {
    V15BarInputV3 base;           // 152B (offset 0)
    int64_t low_px_i64;           // 8B (offset 152): explicit intraday low for SEC Rule 201 SSR
    int64_t half_spread_ppb;      // 8B (offset 160): causal <=t-1 21d EDGE half-spread (1e-9, >=0)
    int64_t temp_impact_r_ppb;    // 8B (offset 168): Stage-2 telescoping 3/2 temp impact (1e-9, >=0)
    int64_t locate_cap_micro;     // 8B (offset 176): max incremental short borrow locate (<0=unlim)
    int64_t recall_qty_micro;     // 8B (offset 184): mandatory short recall buy-in qty (>=0)
    int64_t session_id;           // 8B (offset 192): monotonic trading session counter
    uint8_t phase_flags;          // 1B (offset 200): AUCTION_OPEN / CONTINUOUS / HALT_REOPEN
    uint8_t delist_shumway_tier;  // 1B (offset 201): 0=explicit, 1=-30%, 2=-55%, 3=-100%
    uint8_t reserved_ex[6];       // 6B (offset 202..207)
};
static_assert(sizeof(V15BarInputV3Ex) == 208);
static_assert(alignof(V15BarInputV3Ex) == 8);
static_assert(offsetof(V15BarInputV3Ex, low_px_i64) == 152);
static_assert(offsetof(V15BarInputV3Ex, session_id) == 192);
static_assert(std::is_standard_layout_v<V15BarInputV3Ex>);
static_assert(std::is_trivially_copyable_v<V15BarInputV3Ex>);

struct V15AssetStateV3Ex {
    V15AssetStateV3 base;             // 1520B (offset 0)
    int64_t last_market_mark_px_i64;  // 8B (offset 1520): strictly market close mark (never exec_px!)
    int64_t v_used_session_micro;     // 8B (offset 1528): cumulative intra-window |q| for 3/2 work
    int64_t recall_pending_micro;     // 8B (offset 1536): carryover unexecuted mandatory recall qty
    int64_t ssr_until_session_id;     // 8B (offset 1544): session_id through which SSR stays active
};
static_assert(sizeof(V15AssetStateV3Ex) == 1552);
static_assert(alignof(V15AssetStateV3Ex) == 8);
static_assert(offsetof(V15AssetStateV3Ex, last_market_mark_px_i64) == 1520);
static_assert(offsetof(V15AssetStateV3Ex, v_used_session_micro) == 1528);
static_assert(offsetof(V15AssetStateV3Ex, recall_pending_micro) == 1536);
static_assert(offsetof(V15AssetStateV3Ex, ssr_until_session_id) == 1544);
static_assert(std::is_standard_layout_v<V15AssetStateV3Ex>);
static_assert(std::is_trivially_copyable_v<V15AssetStateV3Ex>);

struct V15StepConfigV3Ex {
    V15StepConfigV3 base;            // 80B (offset 0)
    int64_t credit_rate_ppb;         // 8B (offset 80): annual free-cash credit rate (1e-9, >=0)
    int64_t debit_rate_ppb;          // 8B (offset 88): annual margin-debit rate (1e-9, >=0)
    int64_t short_collateral_rate_ppb; // 8B (offset 96): annual short-proceeds rebate rate (1e-9)
    uint32_t calendar_days_accrual;  // 4B (offset 104): calendar days elapsed since prior close
    uint32_t wave4_flags;            // 4B (offset 108): W4_FLAG_* bitmask
    uint64_t stale_haircut_ppb;      // 8B (offset 112): optional stale-mark valuation haircut (1e-9)
};
static_assert(sizeof(V15StepConfigV3Ex) == 120);
static_assert(alignof(V15StepConfigV3Ex) == 8);
static_assert(offsetof(V15StepConfigV3Ex, credit_rate_ppb) == 80);
static_assert(offsetof(V15StepConfigV3Ex, wave4_flags) == 108);
static_assert(std::is_standard_layout_v<V15StepConfigV3Ex>);
static_assert(std::is_trivially_copyable_v<V15StepConfigV3Ex>);

// Optional companion account breakdown for Stage 2 segregated short proceeds & cost attribution
struct V15AccountWave4Ext {
    V15I128Wire short_proceeds_femto;   // Segregated short-sale collateral (>=0)
    V15I128Wire ow2_energy_trans_femto; // Snapshot E_OW2_USD(j_T) in femto-USD
    V15I128Wire ow2_energy_total_femto; // Snapshot E_OW2_USD(j_P, j_T) in femto-USD
    V15I128Wire spread_cost_femto;      // Cumulative adverse half-spread cost (>=0)
    V15I128Wire temp_impact_femto;      // Cumulative telescoping 3/2 temp impact (>=0)
    V15I128Wire financing_net_femto;    // Cumulative signed 3-rate financing (+paid / -earned)
    uint64_t phase_receipt_bits;        // Union of executed W4_PHASE_* bits
    uint64_t reserved;
};
static_assert(sizeof(V15AccountWave4Ext) == 112);
static_assert(alignof(V15AccountWave4Ext) == 8);
static_assert(std::is_standard_layout_v<V15AccountWave4Ext>);
static_assert(std::is_trivially_copyable_v<V15AccountWave4Ext>);

// Wave 5 [E2]: Standalone Market-Level Companion Struct for Symmetrized 0-Femto OW3-Cross
// (G = B_hat * Lambda * B_hat^T = G^T >= 0). Preserves V15AssetStateV3Ex 1552B ABI untouched!
struct V15MarketCrossImpactState {
    uint32_t n_factors;                                          // 4B (0..32)
    uint8_t enable_cross_impact;                                 // 1B (0=OFF 0-bit legacy, 1=ON)
    uint8_t domain_id;                                           // 1B (FM-8 lock: 1=US,2=CN,3=CRYPTO)
    uint8_t reserved_hdr[2];                                     // 2B
    int64_t j_factor_q32[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES];  // 1024B (K<=32 x 4 modes Q32)
    int64_t gamma_q32[3];                                        // 24B (3 Prony decay gammas Q32)
    int64_t eta_sqrt_q32[W4_CROSS_MAX_FACTORS][W4_CROSS_MODES];  // 1024B (sqrt(eta_{k,m}) Q32 >=0)
    V15I128Wire cross_impact_work_cum_femto;                     // 16B (cumulative cross work)
    V15I128Wire cross_energy_trans_femto;                        // 16B (transient factor energy)
    V15I128Wire cross_energy_total_femto;                        // 16B (total factor energy)
};
static_assert(sizeof(V15MarketCrossImpactState) == 2128);
static_assert(alignof(V15MarketCrossImpactState) == 8);
static_assert(offsetof(V15MarketCrossImpactState, j_factor_q32) == 8);
static_assert(offsetof(V15MarketCrossImpactState, gamma_q32) == 1032);
static_assert(offsetof(V15MarketCrossImpactState, eta_sqrt_q32) == 1056);
static_assert(offsetof(V15MarketCrossImpactState, cross_impact_work_cum_femto) == 2080);
static_assert(std::is_standard_layout_v<V15MarketCrossImpactState>);
static_assert(std::is_trivially_copyable_v<V15MarketCrossImpactState>);

// Lock 2 internal FillResult (0 ABI bytes added to V15TradeOutputV3!)
struct Wave4FillResult {
    int64_t exec_px_i64{0};
    i128 signed_notional_femto{0};
    i128 ow_work_femto{0};
    i128 spread_cost_femto{0};
    i128 temp_cost_femto{0};
};

// Runtime ABI verification struct exported to ctypes
struct V15Wave4AbiLayout {
    uint32_t sizeof_asset_v3;
    uint32_t sizeof_bar_v3;
    uint32_t sizeof_account_v3;
    uint32_t sizeof_account_ext_v3;
    uint32_t sizeof_trade_v3;
    uint32_t sizeof_cfg_v3;
    uint32_t sizeof_bar_v3_ex;
    uint32_t sizeof_asset_v3_ex;
    uint32_t sizeof_cfg_v3_ex;
    uint32_t sizeof_account_w4_ext;
};
static_assert(sizeof(V15Wave4AbiLayout) == 40);

// ---------------------------------------------------------------------------
// Lock 1 & Lock 3 Checked Multi-Precision Integer Primitives (UInt256 / SInt256 / UInt512)
// ---------------------------------------------------------------------------

struct SInt256 {
    bool neg{false};
    UInt256 mag{UInt256::zero()};

    static SInt256 zero() noexcept { return SInt256{false, UInt256::zero()}; }

    static SInt256 from_i128(i128 v) noexcept {
        if (v < 0) {
            return SInt256{true, UInt256::from_u128(abs_i128_to_u128(v))};
        }
        return SInt256{false, UInt256::from_u128(static_cast<u128>(v))};
    }

    void normalize() noexcept {
        if (mag.is_zero()) {
            neg = false;
        }
    }
};

struct UInt512 {
    std::array<uint64_t, 8> w{0, 0, 0, 0, 0, 0, 0, 0};

    static UInt512 zero() noexcept { return UInt512{}; }

    bool is_zero() const noexcept {
        for (uint64_t v : w) {
            if (v != 0ULL) {
                return false;
            }
        }
        return true;
    }

    bool fits_u256() const noexcept {
        return (w[4] == 0ULL && w[5] == 0ULL && w[6] == 0ULL && w[7] == 0ULL);
    }

    UInt256 low_u256() const noexcept { return UInt256{{w[0], w[1], w[2], w[3]}}; }
};

// Lock 3: O(1) incremental 256-bit portfolio ledger (9 x 32B-scale accumulators; 0 i128 overflow!)
struct Wave4PortfolioLedger256 {
    SInt256 total_mtm{SInt256::zero()};
    UInt256 long_mkt[4] = {UInt256::zero(), UInt256::zero(), UInt256::zero(), UInt256::zero()};
    UInt256 short_mkt[4] = {UInt256::zero(), UInt256::zero(), UInt256::zero(), UInt256::zero()};
};

// Diagnostics struct for standalone OW2 verification
struct Ow2Diag {
    uint64_t nonzero_partial_fills{0};
    uint64_t zero_fills{0};
    uint64_t price_clamps{0};
    uint64_t neg_payments{0};
    uint64_t clamp_writebacks{0};
    uint64_t opp_sign_writebacks{0};
    uint64_t sat_proposals{0};
    uint64_t gt_i128_proposals{0};
    uint64_t zero_roots{0};
    uint64_t pos_root_underflows{0};
    uint64_t energy_violations{0};
    uint32_t max_u256_bits_seen{0};
};

// C++ API helpers (used by both C++ tests and extern "C" ABI)
V15SimStatus ow2_execute_bar_no_decay_checked(int64_t &jp_q32, int64_t &jt_q32, int64_t open_px,
                                              int64_t adv_micro, uint64_t sigma_q32,
                                              uint64_t lam_p_q32, uint64_t lam_t_q32,
                                              int64_t q_filled, int64_t lower_px, int64_t upper_px,
                                              int64_t &exec_px_out, i128 &work_out,
                                              Ow2Diag *diag = nullptr) noexcept;

V15SimStatus ow2_step_bar_standalone_checked(int64_t &jp_q32, int64_t &jt_q32, int64_t open_px,
                                             int64_t adv_micro, uint64_t sigma_q32,
                                             uint64_t lam_p_q32, uint64_t lam_t_q32,
                                             int64_t q_filled, uint64_t gamma_q32, int64_t lower_px,
                                             int64_t upper_px, int64_t &exec_px_out, i128 &work_out,
                                             Ow2Diag *diag = nullptr) noexcept;

V15SimStatus ow2_compute_energy_femto_checked(uint32_t n_assets, const V15AssetStateV3 *assets,
                                              i128 &trans_energy_femto_out,
                                              i128 &total_energy_femto_out) noexcept;

V15SimStatus ow2_compute_alpha_q64_checked(int64_t open_px, int64_t adv_micro, uint64_t sigma_q32,
                                           uint64_t lam_q32, u128 &alpha_q64_out) noexcept;

V15SimStatus temp_impact_3_2_cum_work_femto_checked(int64_t ref_px_i64, int64_t r_ppb,
                                                    int64_t adv_micro, uint64_t v_micro,
                                                    i128 &work_femto_out) noexcept;

V15SimStatus temp_impact_3_2_delta_work_femto_checked(int64_t ref_px_i64, int64_t r_ppb,
                                                      int64_t adv_micro, uint64_t v_used_micro,
                                                      uint64_t abs_q_micro,
                                                      i128 &delta_femto_out) noexcept;

}  // namespace mars_titan::v15::wave4

// ---------------------------------------------------------------------------
// Extern "C" ABI Exports for Zero-Copy ctypes Bridge & Parity Tests
// ---------------------------------------------------------------------------
extern "C" {

void v15_wave4_get_abi_layout(mars_titan::v15::wave4::V15Wave4AbiLayout *out_layout);

int32_t v15_wave4_ow2_step_bar_standalone(int64_t *jp_q32, int64_t *jt_q32, int64_t open_px,
                                          int64_t adv_micro, uint64_t sigma_q32,
                                          uint64_t lam_p_q32, uint64_t lam_t_q32, int64_t q_filled,
                                          uint64_t gamma_q32, int64_t lower_px, int64_t upper_px,
                                          int64_t *exec_px_out,
                                          mars_titan::v15::V15I128Wire *work_out);

int32_t v15_wave4_ow2_energy_femto(uint32_t n_assets,
                                   const mars_titan::v15::V15AssetStateV3 *assets,
                                   mars_titan::v15::V15I128Wire *trans_energy_out,
                                   mars_titan::v15::V15I128Wire *total_energy_out);

int32_t v15_wave4_ow2_pretrade_overhang(int64_t jp_q32, int64_t jt_q32, int64_t open_px,
                                        int64_t adv_micro, uint64_t sigma_q32, uint64_t lam_p_q32,
                                        uint64_t lam_t_q32, uint64_t gamma_q32,
                                        double *overhang_f64_out);

int32_t v15_wave4_temp_impact_3_2_work_femto(int64_t ref_px_i64, int64_t r_ppb, int64_t adv_micro,
                                             uint64_t v_used_micro, uint64_t abs_q_micro,
                                             mars_titan::v15::V15I128Wire *delta_femto_out);

// Stage 1 (0-byte V3 wire ABI when *_ex pointers are nullptr) & Stage 2 (V3Ex companion structs)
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
                                mars_titan::v15::wave4::V15AccountWave4Ext *next_w4_ext);

// Lock 4 Stage 1/2 Multi-Step SoA Runner exporting exact out_*_femto + FIPS-180-4 SHA-256 digest!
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
                                 uint8_t out_traj_sha256[32]);

void v15_wave4_sha256_state_digest(uint32_t n_assets,
                                   const mars_titan::v15::V15AssetStateV3 *assets,
                                   const mars_titan::v15::V15AccountStateV3 *account,
                                   const mars_titan::v15::V15AccountExtV3 *ext,
                                   const mars_titan::v15::V15TradeOutputV3 *trades,
                                   const mars_titan::v15::wave4::V15AccountWave4Ext *w4_ext,
                                   const mars_titan::v15::wave4::V15AssetStateV3Ex *assets_ex,
                                   uint8_t out_digest[32]);

// Wave 5 [E2]: Exact 0-Femto Symmetrized OW3-Cross (G = B_hat * Lambda * B_hat^T = G^T >= 0)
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
    uint8_t *out_pullback_applied);

// Wave 5 [E2]: Companion World Step with Optional V15MarketCrossImpactState (0-bit OFF parity!)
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
    mars_titan::v15::wave4::V15MarketCrossImpactState *next_cross);

}  // extern "C"

#endif  // MARS_TITAN_WAVE4_V15_SIM_UPGRADE_HPP
