#include "v15_rollout_soa.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace mars_titan::v15::rollout {
namespace {

inline constexpr double FEMTO_SCALE_F64 = 1'000'000'000'000'000.0; // Exact in IEEE-754 double (< 2^53)
inline constexpr double MAX_SAFE_QTY_MICRO_F64 = 4'500'000'000'000'000.0; // < 2^52 (exact integer double)

struct PartAssetEntry {
    uint64_t key;
    uint32_t idx;
};

// Compensated double-double accumulator (Knuth TwoSum + exact std::fma TwoProd).
// Requires `-fno-fast-math -ffp-contract=off` for cross-ISA IEEE-754 determinism.
struct DD64 {
    double hi = 0.0;
    double lo = 0.0;

    inline void add(double b) noexcept {
        const double s = hi + b;
        const double bb = s - hi;
        const double err = (hi - (s - bb)) + (b - bb);
        const double t = lo + err;
        const double nh = s + t;
        lo = t - (nh - s);
        hi = nh;
    }

    inline void add_prod(double a, double b) noexcept {
        const double p = a * b;
        const double e = std::fma(a, b, -p);
        add(p);
        add(e);
    }

    inline double to_double() const noexcept { return hi + lo; }
};

inline bool dd64_dot_checked(double bias, const double *feat, const double *pw, uint32_t n_feat,
                             double &out) noexcept {
    if (!std::isfinite(bias)) {
        return false;
    }
    int max_exp = 0;
    bool have_nz = (bias != 0.0);
    if (have_nz) {
        std::frexp(bias, &max_exp);
    }
    for (uint32_t f = 0U; f < n_feat; ++f) {
        const double xf = feat[f];
        const double wf = pw[f];
        if (!std::isfinite(xf) || !std::isfinite(wf)) {
            return false;
        }
        if (xf != 0.0 && wf != 0.0) {
            int ex = 0;
            int ew = 0;
            std::frexp(xf, &ex);
            std::frexp(wf, &ew);
            const int pe = ex + ew;
            if (!have_nz || pe > max_exp) {
                max_exp = pe;
                have_nz = true;
            }
        }
    }
    if (!have_nz) {
        out = 0.0;
        return true;
    }
    // Dyadic prescale only when products approach overflow/underflow boundaries.
    if (max_exp <= 900 && max_exp >= -900) {
        DD64 acc{};
        acc.add(bias);
        for (uint32_t f = 0U; f < n_feat; ++f) {
            acc.add_prod(feat[f], pw[f]);
        }
        const double val = acc.to_double();
        if (!std::isfinite(val)) {
            return false;
        }
        out = val;
        return true;
    }
    const int half_shift = max_exp / 2;
    const int total_shift = 2 * half_shift;
    DD64 acc{};
    acc.add(std::ldexp(bias, -total_shift));
    for (uint32_t f = 0U; f < n_feat; ++f) {
        const double xf = feat[f];
        const double wf = pw[f];
        if (xf == 0.0 || wf == 0.0) {
            continue;
        }
        int ex = 0;
        int ew = 0;
        const double mx = std::frexp(xf, &ex);
        const double mw = std::frexp(wf, &ew);
        const int rel_exp = (ex + ew) - total_shift;
        const int sx = rel_exp / 2;
        const int sw = rel_exp - sx;
        acc.add_prod(std::ldexp(mx, sx), std::ldexp(mw, sw));
    }
    const double val = std::ldexp(acc.to_double(), total_shift);
    if (!std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

inline bool is_all_zero_bytes(const uint8_t *buf, std::size_t n) noexcept {
    for (std::size_t i = 0U; i < n; ++i) {
        if (buf[i] != 0U) {
            return false;
        }
    }
    return true;
}

struct BufferSpan {
    const void *ptr;
    std::size_t bytes;
};

inline bool checked_mul_size(std::size_t a, std::size_t b, std::size_t &out) noexcept {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool is_aligned_ptr(const void *ptr, std::size_t align) noexcept {
    if (ptr == nullptr || align <= 1U) {
        return true;
    }
    return (reinterpret_cast<std::uintptr_t>(ptr) % align) == 0U;
}

inline bool ranges_overlap(const void *pa, std::size_t bytes_a, const void *pb,
                           std::size_t bytes_b) noexcept {
    if (pa == nullptr || pb == nullptr || bytes_a == 0U || bytes_b == 0U) {
        return false;
    }
    const std::uintptr_t a0 = reinterpret_cast<std::uintptr_t>(pa);
    const std::uintptr_t b0 = reinterpret_cast<std::uintptr_t>(pb);
    if (bytes_a > std::numeric_limits<std::uintptr_t>::max() - a0 ||
        bytes_b > std::numeric_limits<std::uintptr_t>::max() - b0) {
        return true; // Fail closed on address-space wraparound
    }
    const std::uintptr_t a1 = a0 + bytes_a;
    const std::uintptr_t b1 = b0 + bytes_b;
    return (a0 < b1) && (b0 < a1);
}

inline double i128_femto_to_f64(i128 val_femto) noexcept {
    return static_cast<double>(val_femto) / FEMTO_SCALE_F64;
}

// P2-1: IEEE-754 round-half-away-from-zero (exact at 0.5 - 2^-54, independent of FE_ROUND).
inline int64_t portable_round_half_away_f64(double x) noexcept {
    return static_cast<int64_t>(std::round(x));
}

// P0-1: Strictly causal opening NAV (NEVER reads open_px_i64 when decision_ts_ns < open_ts_ns!).
inline int32_t compute_causal_nav_i128(const std::vector<V15AssetStateV3> &cur_assets,
                                       const V15AccountStateV3 &cur_acc,
                                       const std::vector<V15BarInputV3> &step_bars, uint32_t step_t,
                                       int64_t decision_ts_ns, int64_t open_ts_ns,
                                       i128 &nav_out) noexcept {
    const i128 stored_nav = cur_acc.nav_femto.to_i128();
    if (step_t > 0U || cur_acc.has_committed_avail_ts != 0U || stored_nav != 0) {
        nav_out = stored_nav;
        return V15_SIM_OK;
    }
    const bool open_avail = (open_ts_ns <= decision_ts_ns);
    i128 nav = 0;
    if (!checked_add_i128(cur_acc.cash_femto.to_i128(), cur_acc.receivable_femto.to_i128(), nav)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    for (std::size_t i = 0; i < cur_assets.size(); ++i) {
        const int64_t qty = cur_assets[i].qty_micro;
        if (qty == 0LL) {
            continue;
        }
        int64_t mark = cur_assets[i].last_valid_mark_px_i64;
        if (mark <= 0LL) {
            mark = step_bars[i].prev_close_px_i64;
        }
        if (mark <= 0LL && open_avail) {
            mark = step_bars[i].open_px_i64;
        }
        if (mark <= 0LL) {
            return V15_SIM_UNVALUED_HOLDING;
        }
        const i128 pos_val = mul_i64_to_i128(qty, mark);
        if (!checked_add_i128(nav, pos_val, nav)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }
    nav_out = nav;
    return V15_SIM_OK;
}

// P0-1 + P0-2 + S1-P0-06 + S1-P1-16: Strictly causal weight/linear policy sizing & FM-8 isolation.
// Zero heap allocations inside noexcept (caller pre-sizes work_weights, work_orig_weights, work_parts to N).
inline int32_t apply_causal_policy_actions(
    uint32_t world_idx, uint32_t step_t, uint32_t n_steps, uint32_t n_assets,
    int64_t decision_ts_ns, int64_t open_ts_ns, const V15RolloutWorldConfig &wcfg,
    const V15RolloutPolicyViews &pol, const std::vector<V15AssetStateV3> &cur_assets,
    const V15AccountStateV3 &cur_acc, std::vector<V15BarInputV3> &step_bars,
    std::vector<double> &work_weights, std::vector<double> &work_orig_weights,
    std::vector<PartAssetEntry> &work_parts) noexcept {
    const double max_w = wcfg.max_abs_weight_f64;
    const double gross_cap = wcfg.gross_leverage_cap_f64;
    const bool open_avail = (open_ts_ns <= decision_ts_ns);

    if (wcfg.action_mode == V15_ROLLOUT_ACTION_TARGET_WEIGHT) {
        const std::size_t base =
            (static_cast<std::size_t>(world_idx) * static_cast<std::size_t>(n_steps) +
             static_cast<std::size_t>(step_t)) *
            static_cast<std::size_t>(n_assets);
        for (uint32_t i = 0U; i < n_assets; ++i) {
            double w = pol.target_weights_f64[base + i];
            if (!std::isfinite(w)) {
                return V15_ROLLOUT_NONFINITE_INPUT;
            }
            if (w > max_w) {
                w = max_w;
            } else if (w < -max_w) {
                w = -max_w;
            }
            work_weights[i] = w;
        }
    } else {
        // V15_ROLLOUT_ACTION_LINEAR_POLICY: portable deterministic sequential IEEE-754 dot product
        const uint32_t n_feat = pol.n_features;
        const std::size_t f_stride = static_cast<std::size_t>(n_feat);
        const std::size_t feat_world = (pol.shared_features != 0U) ? 0U : world_idx;
        const std::size_t feat_step_base =
            (feat_world * static_cast<std::size_t>(n_steps) + static_cast<std::size_t>(step_t)) *
            static_cast<std::size_t>(n_assets) * f_stride;
        const double *pw = pol.policy_weights_f64 + static_cast<std::size_t>(world_idx) * f_stride;
        const double bias =
            (pol.policy_bias_f64 != nullptr) ? pol.policy_bias_f64[world_idx] : 0.0;
        if (!std::isfinite(bias)) {
            return V15_ROLLOUT_NONFINITE_INPUT;
        }
        for (uint32_t i = 0U; i < n_assets; ++i) {
            const double *feat =
                pol.features_f64 + feat_step_base + static_cast<std::size_t>(i) * f_stride;
            double acc = 0.0;
            if (!dd64_dot_checked(bias, feat, pw, n_feat, acc)) {
                return V15_ROLLOUT_NONFINITE_INPUT;
            }
            if (pol.use_softsign != 0U) {
                acc = acc / (1.0 + std::fabs(acc));
            }
            if (acc > max_w) {
                acc = max_w;
            } else if (acc < -max_w) {
                acc = -max_w;
            }
            work_weights[i] = acc;
        }
    }

    // P0-2 + S1-P0-06 + S1-P1-16: Strict FM-8 per-(market_id, partition_id) L1 gross leverage cap.
    // Supports arbitrarily many partitions (all 9+ canonical FM-8 IDs) in O(N log N) with zero allocs.
    if (gross_cap > 0.0) {
        const std::size_t part_base =
            static_cast<std::size_t>(world_idx) * static_cast<std::size_t>(n_assets);
        bool all_same = true;
        uint64_t first_key = 0ULL;
        for (uint32_t i = 0U; i < n_assets; ++i) {
            const int32_t pid = (pol.fm8_partition_ids != nullptr)
                                    ? pol.fm8_partition_ids[part_base + i]
                                    : static_cast<int32_t>(cur_assets[i].market_id);
            const uint64_t pkey = (static_cast<uint64_t>(cur_assets[i].market_id) << 32U) |
                                  static_cast<uint64_t>(static_cast<uint32_t>(pid));
            work_parts[i] = PartAssetEntry{pkey, i};
            if (i == 0U) {
                first_key = pkey;
            } else if (pkey != first_key) {
                all_same = false;
            }
        }
        if (!all_same) {
            std::sort(work_parts.begin(), work_parts.begin() + static_cast<std::ptrdiff_t>(n_assets),
                      [](const PartAssetEntry &a, const PartAssetEntry &b) noexcept {
                          if (a.key != b.key) {
                              return a.key < b.key;
                          }
                          return a.idx < b.idx;
                      });
        }
        uint32_t run_lo = 0U;
        while (run_lo < n_assets) {
            const uint64_t pkey = work_parts[run_lo].key;
            uint32_t run_hi = run_lo + 1U;
            while (run_hi < n_assets && work_parts[run_hi].key == pkey) {
                ++run_hi;
            }
            double max_abs_w = 0.0;
            for (uint32_t r = run_lo; r < run_hi; ++r) {
                const double aw = std::fabs(work_weights[work_parts[r].idx]);
                if (!std::isfinite(aw)) {
                    return V15_ROLLOUT_NONFINITE_INPUT;
                }
                if (aw > max_abs_w) {
                    max_abs_w = aw;
                }
            }
            if (max_abs_w > 0.0) {
                int w_exp = 0;
                std::frexp(max_abs_w, &w_exp);
                if (w_exp > 900 || w_exp < -900) {
                    // CN-P2-06: Exact 0-ULP dyadic prescaling prevents gross_dd overflow/underflow
                    // (e.g. w = [1e308, 1e308], max_w = 1e308, gross_cap = 1.0 -> [0.5, 0.5]).
                    DD64 gross_s_dd{};
                    for (uint32_t r = run_lo; r < run_hi; ++r) {
                        const uint32_t idx = work_parts[r].idx;
                        gross_s_dd.add(std::ldexp(std::fabs(work_weights[idx]), -w_exp));
                    }
                    const double gross_s = gross_s_dd.to_double();
                    if (!std::isfinite(gross_s) || gross_s <= 0.0) {
                        return V15_ROLLOUT_NONFINITE_INPUT;
                    }
                    int gs_exp = 0;
                    const double gs_m = std::frexp(gross_s, &gs_exp);
                    int cap_exp = 0;
                    const double cap_m = std::frexp(gross_cap, &cap_exp);
                    const int gross_tot_exp = gs_exp + w_exp;
                    const bool exceeds =
                        (gross_cap <= 0.0) || (gross_tot_exp > cap_exp) ||
                        (gross_tot_exp == cap_exp && gs_m > cap_m);
                    if (exceeds) {
                        if (gross_cap <= 0.0) {
                            for (uint32_t r = run_lo; r < run_hi; ++r) {
                                work_weights[work_parts[r].idx] = 0.0;
                            }
                        } else {
                            for (uint32_t r = run_lo; r < run_hi; ++r) {
                                const uint32_t idx = work_parts[r].idx;
                                work_orig_weights[idx] = std::ldexp(work_weights[idx], -w_exp);
                            }
                            double sw_m = cap_m / gs_m;
                            const int sw_exp = cap_exp - gs_exp;
                            for (int adj = 0; adj < 8; ++adj) {
                                DD64 scaled_s_dd{};
                                for (uint32_t r = run_lo; r < run_hi; ++r) {
                                    const uint32_t idx = work_parts[r].idx;
                                    const double sw =
                                        std::ldexp(work_orig_weights[idx] * sw_m, sw_exp);
                                    work_weights[idx] = sw;
                                    scaled_s_dd.add(std::ldexp(std::fabs(sw), -cap_exp));
                                }
                                if (scaled_s_dd.to_double() <= cap_m || sw_m <= 0.0) {
                                    break;
                                }
                                sw_m = std::nextafter(sw_m, 0.0);
                            }
                        }
                    }
                } else {
                    DD64 gross_dd{};
                    for (uint32_t r = run_lo; r < run_hi; ++r) {
                        const uint32_t idx = work_parts[r].idx;
                        gross_dd.add(std::fabs(work_weights[idx]));
                    }
                    const double gross = gross_dd.to_double();
                    if (!std::isfinite(gross)) {
                        return V15_ROLLOUT_NONFINITE_INPUT;
                    }
                    if (gross > gross_cap) {
                        for (uint32_t r = run_lo; r < run_hi; ++r) {
                            const uint32_t idx = work_parts[r].idx;
                            work_orig_weights[idx] = work_weights[idx];
                        }
                        double scale = gross_cap / gross;
                        for (int adj = 0; adj < 8; ++adj) {
                            DD64 scaled_dd{};
                            for (uint32_t r = run_lo; r < run_hi; ++r) {
                                const uint32_t idx = work_parts[r].idx;
                                const double sw = work_orig_weights[idx] * scale;
                                work_weights[idx] = sw;
                                scaled_dd.add(std::fabs(sw));
                            }
                            if (scaled_dd.to_double() <= gross_cap || scale <= 0.0) {
                                break;
                            }
                            scale = std::nextafter(scale, 0.0);
                        }
                    }
                }
            }
            run_lo = run_hi;
        }
    }

    i128 causal_nav_i128 = 0;
    const int32_t nav_st = compute_causal_nav_i128(cur_assets, cur_acc, step_bars, step_t,
                                                   decision_ts_ns, open_ts_ns, causal_nav_i128);
    if (nav_st != V15_SIM_OK) {
        return nav_st;
    }
    const double causal_nav_f64 = i128_femto_to_f64(causal_nav_i128);
    if (!std::isfinite(causal_nav_f64)) {
        return V15_ROLLOUT_NONFINITE_INPUT;
    }

    // P0-1: Under NEXT_OPEN (!open_avail), size shares strictly from causal pre-open reference
    // prices (prev_close_px_i64 -> last_valid_mark_px_i64), NEVER reading future open_px_i64!
    for (uint32_t i = 0U; i < n_assets; ++i) {
        int64_t sizing_px_i64 = 0LL;
        if (open_avail) {
            sizing_px_i64 = step_bars[i].open_px_i64;
        } else {
            sizing_px_i64 = (step_bars[i].prev_close_px_i64 > 0LL)
                                ? step_bars[i].prev_close_px_i64
                                : cur_assets[i].last_valid_mark_px_i64;
        }
        if (sizing_px_i64 <= 0LL) {
            step_bars[i].target_delta_qty_micro = 0LL;
            continue;
        }
        int64_t target_qty_micro = 0LL;
        if (causal_nav_i128 > 0) {
            // S1-P1-16: Exact algebraic cancellation (1e-15 / 1e-9) * 1e6 == 1.0 using __int128 div.
            const u128 nav_u = static_cast<u128>(causal_nav_i128);
            const u128 px_u = static_cast<u128>(sizing_px_i64);
            const u128 q_u = nav_u / px_u;
            const u128 r_u = nav_u % px_u;
            const double shares_per_unit_w =
                static_cast<double>(q_u) +
                static_cast<double>(r_u) / static_cast<double>(sizing_px_i64);
            const double target_qty_f64 = work_weights[i] * shares_per_unit_w;
            if (!std::isfinite(target_qty_f64) ||
                std::fabs(target_qty_f64) > MAX_SAFE_QTY_MICRO_F64) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            target_qty_micro = portable_round_half_away_f64(target_qty_f64);
        }
        int64_t delta_qty = 0LL;
        if (!checked_sub_i64(target_qty_micro, cur_assets[i].qty_micro, delta_qty)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        step_bars[i].target_delta_qty_micro = delta_qty;
    }
    return V15_SIM_OK;
}

struct WorldStagedOutputs {
    std::vector<double> nav;
    std::vector<double> cash;
    std::vector<int64_t> positions;
    std::vector<double> step_costs;
    std::vector<int64_t> exec_qty;
    std::vector<uint32_t> exec_reason;
    std::vector<V15I128Wire> nav_femto;
    std::vector<V15I128Wire> cash_femto;
    std::vector<V15I128Wire> step_costs_femto;
    std::vector<V15AssetStateV3> final_assets;
    V15AccountStateV3 final_account{};
    std::vector<V15FlatBookL2> final_books;
    std::array<uint8_t, 32> digest{};
};

} // namespace
} // namespace mars_titan::v15::rollout

extern "C" {

void v15_rollout_soa_get_abi_layout(mars_titan::v15::rollout::V15RolloutAbiLayout *out_layout) {
    using namespace mars_titan::v15::rollout;
    if (out_layout == nullptr) {
        return;
    }
    out_layout->sizeof_world_config = static_cast<uint32_t>(sizeof(V15RolloutWorldConfig));
    out_layout->alignof_world_config = static_cast<uint32_t>(alignof(V15RolloutWorldConfig));
    out_layout->sizeof_exec_params = static_cast<uint32_t>(sizeof(V15RolloutExecParams));
    out_layout->alignof_exec_params = static_cast<uint32_t>(alignof(V15RolloutExecParams));
    out_layout->sizeof_bar_views = static_cast<uint32_t>(sizeof(V15RolloutSoABarViews));
    out_layout->alignof_bar_views = static_cast<uint32_t>(alignof(V15RolloutSoABarViews));
    out_layout->sizeof_policy_views = static_cast<uint32_t>(sizeof(V15RolloutPolicyViews));
    out_layout->alignof_policy_views = static_cast<uint32_t>(alignof(V15RolloutPolicyViews));
    out_layout->sizeof_outputs = static_cast<uint32_t>(sizeof(V15RolloutSoAOutputs));
    out_layout->alignof_outputs = static_cast<uint32_t>(alignof(V15RolloutSoAOutputs));
    out_layout->offsetof_world_cfg_max_w =
        static_cast<uint32_t>(offsetof(V15RolloutWorldConfig, max_abs_weight_f64));
    out_layout->offsetof_world_cfg_seed =
        static_cast<uint32_t>(offsetof(V15RolloutWorldConfig, world_seed));
    out_layout->offsetof_world_cfg_fm8 =
        static_cast<uint32_t>(offsetof(V15RolloutWorldConfig, enforce_fm8_single_market));
    out_layout->offsetof_exec_shared_clocks =
        static_cast<uint32_t>(offsetof(V15RolloutExecParams, shared_clocks));
    out_layout->offsetof_policy_n_features =
        static_cast<uint32_t>(offsetof(V15RolloutPolicyViews, n_features));
    out_layout->offsetof_outputs_sha256 =
        static_cast<uint32_t>(offsetof(V15RolloutSoAOutputs, out_sha256_per_world));
    out_layout->offsetof_outputs_world_status =
        static_cast<uint32_t>(offsetof(V15RolloutSoAOutputs, out_world_status));
#if defined(_OPENMP)
    out_layout->openmp_enabled = 1U;
#else
    out_layout->openmp_enabled = 0U;
#endif
}

int32_t v15_rollout_soa_execute(
    const mars_titan::v15::rollout::V15RolloutExecParams *params,
    const mars_titan::v15::rollout::V15RolloutWorldConfig *world_configs,
    const mars_titan::v15::V15AssetStateV3 *initial_assets,
    const mars_titan::v15::V15AccountStateV3 *initial_accounts,
    const mars_titan::v15::V15FlatBookL2 *initial_books,
    const mars_titan::v15::rollout::V15RolloutSoABarViews *bars,
    const mars_titan::v15::rollout::V15RolloutPolicyViews *policy,
    mars_titan::v15::rollout::V15RolloutSoAOutputs *outputs) {
    using namespace mars_titan::v15;
    using namespace mars_titan::v15::rollout;

    // -----------------------------------------------------------------------
    // PHASE 1 (Global Structural, Bounds, Alignment & Aliasing — O(1), ZERO array reads!)
    // -----------------------------------------------------------------------
    if (params == nullptr || world_configs == nullptr || initial_assets == nullptr ||
        initial_accounts == nullptr || bars == nullptr || outputs == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if (!is_aligned_ptr(params, alignof(V15RolloutExecParams)) ||
        !is_aligned_ptr(world_configs, alignof(V15RolloutWorldConfig)) ||
        !is_aligned_ptr(initial_assets, alignof(V15AssetStateV3)) ||
        !is_aligned_ptr(initial_accounts, alignof(V15AccountStateV3)) ||
        !is_aligned_ptr(initial_books, alignof(V15FlatBookL2)) ||
        !is_aligned_ptr(bars, alignof(V15RolloutSoABarViews)) ||
        !is_aligned_ptr(policy, alignof(V15RolloutPolicyViews)) ||
        !is_aligned_ptr(outputs, alignof(V15RolloutSoAOutputs))) {
        return V15_ROLLOUT_MISALIGNED_POINTER;
    }

    const uint32_t B = params->n_worlds;
    const uint32_t T = params->n_steps;
    const uint32_t N = params->n_assets;
    // P0-3 + S1-P1-16: Reject unbounded num_threads & non-zero reserved wire padding!
    if (B == 0U || T == 0U || N == 0U || params->num_threads > V15_ROLLOUT_MAX_THREADS ||
        params->shared_clocks > 1U || params->shared_bars > 1U ||
        params->per_world_actions > 1U || params->book_update_last_ts > 1U ||
        !is_all_zero_bytes(params->reserved, sizeof(params->reserved))) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    std::size_t bn = 0, bt = 0, tn = 0, btn = 0;
    if (!checked_mul_size(B, N, bn) || !checked_mul_size(B, T, bt) || !checked_mul_size(T, N, tn) ||
        !checked_mul_size(bt, N, btn)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const std::size_t clk_elems = (params->shared_clocks != 0U) ? static_cast<std::size_t>(T) : bt;
    const std::size_t bar_elems = (params->shared_bars != 0U) ? tn : btn;
    const std::size_t qty_elems =
        (params->shared_bars != 0U && params->per_world_actions == 0U) ? tn : btn;

    if (bars->decision_ts_ns == nullptr || bars->open_ts_ns == nullptr ||
        bars->close_ts_ns == nullptr || bars->prev_close_px_i64 == nullptr ||
        bars->open_px_i64 == nullptr || bars->close_px_i64 == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const int top_book_ptrs_present =
        static_cast<int>(bars->book_top_bid_px_i64 != nullptr) +
        static_cast<int>(bars->book_top_bid_qty_i64 != nullptr) +
        static_cast<int>(bars->book_top_ask_px_i64 != nullptr) +
        static_cast<int>(bars->book_top_ask_qty_i64 != nullptr);
    if (top_book_ptrs_present != 0 && top_book_ptrs_present != 4) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    if ((top_book_ptrs_present == 4 || outputs->out_final_books != nullptr) &&
        initial_books == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    if (!is_aligned_ptr(bars->decision_ts_ns, alignof(int64_t)) ||
        !is_aligned_ptr(bars->open_ts_ns, alignof(int64_t)) ||
        !is_aligned_ptr(bars->close_ts_ns, alignof(int64_t)) ||
        !is_aligned_ptr(bars->prev_close_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->open_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->close_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->adv_micro, alignof(int64_t)) ||
        !is_aligned_ptr(bars->sigma_q32, alignof(int64_t)) ||
        !is_aligned_ptr(bars->dividend_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->pay_dividend_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->delist_recovery_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->borrow_rate_ppb, alignof(int64_t)) ||
        !is_aligned_ptr(bars->funding_rate_ppb, alignof(int64_t)) ||
        !is_aligned_ptr(bars->buy_tax_ppb, alignof(int64_t)) ||
        !is_aligned_ptr(bars->sell_tax_ppb, alignof(int64_t)) ||
        !is_aligned_ptr(bars->commission_ppb, alignof(int64_t)) ||
        !is_aligned_ptr(bars->target_delta_qty_micro, alignof(int64_t)) ||
        !is_aligned_ptr(bars->max_part_qty_micro, alignof(int64_t)) ||
        !is_aligned_ptr(bars->ex_corp_event_id, alignof(uint64_t)) ||
        !is_aligned_ptr(bars->pay_corp_event_id, alignof(uint64_t)) ||
        !is_aligned_ptr(bars->currency_id, alignof(uint32_t)) ||
        !is_aligned_ptr(bars->bar_tradability_bits, alignof(uint16_t)) ||
        !is_aligned_ptr(bars->book_top_bid_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->book_top_bid_qty_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->book_top_ask_px_i64, alignof(int64_t)) ||
        !is_aligned_ptr(bars->book_top_ask_qty_i64, alignof(int64_t)) ||
        !is_aligned_ptr(outputs->out_nav, alignof(double)) ||
        !is_aligned_ptr(outputs->out_cash, alignof(double)) ||
        !is_aligned_ptr(outputs->out_positions, alignof(int64_t)) ||
        !is_aligned_ptr(outputs->out_step_costs, alignof(double)) ||
        !is_aligned_ptr(outputs->out_exec_qty_micro, alignof(int64_t)) ||
        !is_aligned_ptr(outputs->out_exec_reason, alignof(uint32_t)) ||
        !is_aligned_ptr(outputs->out_nav_femto, alignof(V15I128Wire)) ||
        !is_aligned_ptr(outputs->out_cash_femto, alignof(V15I128Wire)) ||
        !is_aligned_ptr(outputs->out_step_costs_femto, alignof(V15I128Wire)) ||
        !is_aligned_ptr(outputs->out_final_assets, alignof(V15AssetStateV3)) ||
        !is_aligned_ptr(outputs->out_final_accounts, alignof(V15AccountStateV3)) ||
        !is_aligned_ptr(outputs->out_final_books, alignof(V15FlatBookL2)) ||
        !is_aligned_ptr(outputs->out_world_status, alignof(int32_t))) {
        return V15_ROLLOUT_MISALIGNED_POINTER;
    }

    std::size_t feat_elems = 0;
    std::size_t pw_elems = 0;
    if (policy != nullptr) {
        if (!is_aligned_ptr(policy->target_weights_f64, alignof(double)) ||
            !is_aligned_ptr(policy->features_f64, alignof(double)) ||
            !is_aligned_ptr(policy->policy_weights_f64, alignof(double)) ||
            !is_aligned_ptr(policy->policy_bias_f64, alignof(double)) ||
            !is_aligned_ptr(policy->fm8_partition_ids, alignof(int32_t))) {
            return V15_ROLLOUT_MISALIGNED_POINTER;
        }
        if (policy->use_softsign > 1U || policy->shared_features > 1U ||
            !is_all_zero_bytes(policy->reserved, sizeof(policy->reserved))) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        if (policy->n_features > 0U) {
            const std::size_t feat_base_elems = (policy->shared_features != 0U) ? tn : btn;
            if (!checked_mul_size(feat_base_elems, policy->n_features, feat_elems) ||
                !checked_mul_size(B, policy->n_features, pw_elems)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
    }

    // P2-4: Byte-span overflow & pointer aliasing validation BEFORE scanning input arrays!
    std::array<BufferSpan, 64> in_spans{};
    std::size_t n_in = 0;
    auto push_in = [&](const void *p, std::size_t count, std::size_t elem_sz) -> bool {
        if (p == nullptr || count == 0U) {
            return true;
        }
        if (n_in >= in_spans.size()) {
            return false;
        }
        std::size_t bytes = 0;
        if (!checked_mul_size(count, elem_sz, bytes)) {
            return false;
        }
        in_spans[n_in++] = BufferSpan{p, bytes};
        return true;
    };

    std::array<BufferSpan, 32> out_spans{};
    std::size_t n_out = 0;
    auto push_out = [&](const void *p, std::size_t count, std::size_t elem_sz) -> bool {
        if (p == nullptr || count == 0U) {
            return true;
        }
        if (n_out >= out_spans.size()) {
            return false;
        }
        std::size_t bytes = 0;
        if (!checked_mul_size(count, elem_sz, bytes)) {
            return false;
        }
        out_spans[n_out++] = BufferSpan{p, bytes};
        return true;
    };

    if (!push_in(params, 1U, sizeof(V15RolloutExecParams)) ||
        !push_in(bars, 1U, sizeof(V15RolloutSoABarViews)) ||
        !push_in(policy, policy != nullptr ? 1U : 0U, sizeof(V15RolloutPolicyViews)) ||
        !push_in(outputs, 1U, sizeof(V15RolloutSoAOutputs)) ||
        !push_in(world_configs, B, sizeof(V15RolloutWorldConfig)) ||
        !push_in(initial_assets, bn, sizeof(V15AssetStateV3)) ||
        !push_in(initial_accounts, B, sizeof(V15AccountStateV3)) ||
        !push_in(initial_books, bn, sizeof(V15FlatBookL2)) ||
        !push_in(bars->decision_ts_ns, clk_elems, sizeof(int64_t)) ||
        !push_in(bars->open_ts_ns, clk_elems, sizeof(int64_t)) ||
        !push_in(bars->close_ts_ns, clk_elems, sizeof(int64_t)) ||
        !push_in(bars->prev_close_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->open_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->close_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->adv_micro, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->sigma_q32, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->dividend_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->pay_dividend_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->delist_recovery_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->borrow_rate_ppb, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->funding_rate_ppb, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->buy_tax_ppb, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->sell_tax_ppb, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->commission_ppb, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->target_delta_qty_micro, qty_elems, sizeof(int64_t)) ||
        !push_in(bars->max_part_qty_micro, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->ex_corp_event_id, bar_elems, sizeof(uint64_t)) ||
        !push_in(bars->pay_corp_event_id, bar_elems, sizeof(uint64_t)) ||
        !push_in(bars->currency_id, bar_elems, sizeof(uint32_t)) ||
        !push_in(bars->bar_tradability_bits, bar_elems, sizeof(uint16_t)) ||
        !push_in(bars->uptick_flag, bar_elems, sizeof(uint8_t)) ||
        !push_in(bars->new_session_day, bar_elems, sizeof(uint8_t)) ||
        !push_in(bars->has_book_l2, bar_elems, sizeof(uint8_t)) ||
        !push_in(bars->has_contra_depth_at_limit, bar_elems, sizeof(uint8_t)) ||
        !push_in(bars->allow_relist, bar_elems, sizeof(uint8_t)) ||
        !push_in(bars->book_top_bid_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->book_top_bid_qty_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->book_top_ask_px_i64, bar_elems, sizeof(int64_t)) ||
        !push_in(bars->book_top_ask_qty_i64, bar_elems, sizeof(int64_t))) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (policy != nullptr) {
        if (!push_in(policy->target_weights_f64, btn, sizeof(double)) ||
            !push_in(policy->features_f64, feat_elems, sizeof(double)) ||
            !push_in(policy->policy_weights_f64, pw_elems, sizeof(double)) ||
            !push_in(policy->policy_bias_f64, B, sizeof(double)) ||
            !push_in(policy->fm8_partition_ids, bn, sizeof(int32_t))) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }

    if (!push_out(outputs->out_nav, bt, sizeof(double)) ||
        !push_out(outputs->out_cash, bt, sizeof(double)) ||
        !push_out(outputs->out_positions, btn, sizeof(int64_t)) ||
        !push_out(outputs->out_step_costs, bt, sizeof(double)) ||
        !push_out(outputs->out_sha256_per_world, B, 32U) ||
        !push_out(outputs->out_exec_qty_micro, btn, sizeof(int64_t)) ||
        !push_out(outputs->out_exec_reason, btn, sizeof(uint32_t)) ||
        !push_out(outputs->out_nav_femto, bt, sizeof(V15I128Wire)) ||
        !push_out(outputs->out_cash_femto, bt, sizeof(V15I128Wire)) ||
        !push_out(outputs->out_step_costs_femto, bt, sizeof(V15I128Wire)) ||
        !push_out(outputs->out_final_assets, bn, sizeof(V15AssetStateV3)) ||
        !push_out(outputs->out_final_accounts, B, sizeof(V15AccountStateV3)) ||
        !push_out(outputs->out_final_books, bn, sizeof(V15FlatBookL2)) ||
        !push_out(outputs->out_world_status, B, sizeof(int32_t))) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    for (std::size_t i = 0; i < n_out; ++i) {
        for (std::size_t j = i + 1; j < n_out; ++j) {
            if (ranges_overlap(out_spans[i].ptr, out_spans[i].bytes, out_spans[j].ptr,
                               out_spans[j].bytes)) {
                return V15_ROLLOUT_BUFFER_ALIASING;
            }
        }
        for (std::size_t k = 0; k < n_in; ++k) {
            if (ranges_overlap(out_spans[i].ptr, out_spans[i].bytes, in_spans[k].ptr,
                               in_spans[k].bytes)) {
                return V15_ROLLOUT_BUFFER_ALIASING;
            }
        }
    }

    // -----------------------------------------------------------------------
    // PHASE 2 (Per-World Preflight: Populates out_world_status deterministically on failure!)
    // -----------------------------------------------------------------------
    std::vector<int32_t> world_statuses;
    std::vector<WorldStagedOutputs> staged;
    std::vector<std::pair<int32_t, uint8_t>> fm8_check_scratch;
    try {
        world_statuses.assign(B, V15_SIM_OK);
        if (policy != nullptr && policy->fm8_partition_ids != nullptr) {
            fm8_check_scratch.reserve(N);
        }
    } catch (const std::bad_alloc &) {
        return V15_ROLLOUT_ALLOC_FAILED;
    }

    int32_t shared_feat_status = -1; // -1 = unchecked, else cached V15_SIM_OK / NONFINITE
    int32_t preflight_first_err = V15_SIM_OK;

    for (uint32_t w = 0U; w < B; ++w) {
        int32_t w_st = V15_SIM_OK;
        const auto &wc = world_configs[w];
        const std::size_t asset_base = static_cast<std::size_t>(w) * static_cast<std::size_t>(N);

        if (wc.strict_depl_overflow > 1U || wc.enforce_mode_a_seal > 1U ||
            wc.enforce_fm8_single_market > 1U ||
            wc.action_mode > V15_ROLLOUT_ACTION_LINEAR_POLICY ||
            initial_accounts[w].has_committed_avail_ts > 1U ||
            initial_accounts[w].cfg_strict_depl_overflow > 1U) {
            w_st = V15_SIM_INVALID_ARGUMENT;
        }
        if (w_st == V15_SIM_OK) {
            const uint64_t last_step_idx =
                static_cast<uint64_t>(wc.initial_step_idx) + static_cast<uint64_t>(T - 1U);
            if (last_step_idx >= 0xFFFFFFFFULL) {
                w_st = V15_SIM_COUNTER_EXHAUSTED;
            } else if (static_cast<uint64_t>(wc.initial_step_idx) <
                       initial_accounts[w].next_philox_step_idx) {
                w_st = V15_SIM_INVALID_ARGUMENT;
            }
        }
        if (w_st == V15_SIM_OK) {
            if (wc.action_mode == V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO) {
                if (bars->target_delta_qty_micro == nullptr) {
                    w_st = V15_SIM_INVALID_ARGUMENT;
                }
            } else {
                if (!std::isfinite(wc.max_abs_weight_f64) ||
                    !std::isfinite(wc.gross_leverage_cap_f64)) {
                    w_st = V15_ROLLOUT_NONFINITE_INPUT;
                } else if (wc.max_abs_weight_f64 < 0.0 || wc.gross_leverage_cap_f64 < 0.0) {
                    w_st = V15_SIM_INVALID_ARGUMENT;
                } else if (wc.action_mode == V15_ROLLOUT_ACTION_TARGET_WEIGHT) {
                    if (policy == nullptr || policy->target_weights_f64 == nullptr) {
                        w_st = V15_SIM_INVALID_ARGUMENT;
                    }
                } else {
                    if (policy == nullptr || policy->features_f64 == nullptr ||
                        policy->policy_weights_f64 == nullptr || policy->n_features == 0U) {
                        w_st = V15_SIM_INVALID_ARGUMENT;
                    }
                }
            }
        }

        // FM-8 checks: single-market check when requested + UNCONDITIONAL cross-market collision check!
        if (w_st == V15_SIM_OK && wc.enforce_fm8_single_market != 0U) {
            const uint8_t m0 = initial_assets[asset_base].market_id;
            if (m0 < V15_MARKET_US_EQ || m0 > V15_MARKET_CRYPTO_24X7) {
                w_st = V15_SIM_INVALID_ARGUMENT;
            } else {
                const int32_t p0 = (policy != nullptr && policy->fm8_partition_ids != nullptr)
                                       ? policy->fm8_partition_ids[asset_base]
                                       : static_cast<int32_t>(m0);
                for (uint32_t i = 1U; i < N; ++i) {
                    const uint8_t mi = initial_assets[asset_base + i].market_id;
                    if (mi != m0) {
                        w_st = V15_ROLLOUT_FM8_VIOLATION;
                        break;
                    }
                    if (policy != nullptr && policy->fm8_partition_ids != nullptr &&
                        policy->fm8_partition_ids[asset_base + i] != p0) {
                        w_st = V15_ROLLOUT_FM8_VIOLATION;
                        break;
                    }
                }
            }
        }
        // P0-2: Regardless of enforce_fm8_single_market, distinct markets may NEVER share an FM-8 ID!
        if (w_st == V15_SIM_OK && policy != nullptr && policy->fm8_partition_ids != nullptr) {
            fm8_check_scratch.clear();
            for (uint32_t i = 0U; i < N; ++i) {
                const uint8_t mi = initial_assets[asset_base + i].market_id;
                if (mi < V15_MARKET_US_EQ || mi > V15_MARKET_CRYPTO_24X7) {
                    w_st = V15_SIM_INVALID_ARGUMENT;
                    break;
                }
                fm8_check_scratch.emplace_back(policy->fm8_partition_ids[asset_base + i], mi);
            }
            if (w_st == V15_SIM_OK) {
                std::sort(fm8_check_scratch.begin(), fm8_check_scratch.end(),
                          [](const auto &a, const auto &b) { return a.first < b.first; });
                for (uint32_t i = 1U; i < N; ++i) {
                    if (fm8_check_scratch[i].first == fm8_check_scratch[i - 1U].first &&
                        fm8_check_scratch[i].second != fm8_check_scratch[i - 1U].second) {
                        w_st = V15_ROLLOUT_FM8_VIOLATION;
                        break;
                    }
                }
            }
        }

        // Per-world clock monotonicity & Mode A seal (< 2024-01-01T00:00:00Z)
        if (w_st == V15_SIM_OK) {
            const std::size_t clk_w =
                (params->shared_clocks != 0U) ? 0U : static_cast<std::size_t>(w) * T;
            const bool seal_a = (wc.enforce_mode_a_seal != 0U);
            int64_t prev_close = 0LL;
            bool has_prev_close = false;
            if (initial_accounts[w].has_committed_avail_ts != 0U) {
                prev_close = initial_accounts[w].last_committed_avail_ts_ns;
                has_prev_close = true;
            }
            for (uint32_t t = 0U; t < T; ++t) {
                const int64_t d_ts = bars->decision_ts_ns[clk_w + t];
                const int64_t o_ts = bars->open_ts_ns[clk_w + t];
                const int64_t c_ts = bars->close_ts_ns[clk_w + t];
                if (o_ts < d_ts || c_ts < o_ts) {
                    w_st = V15_SIM_INVALID_ARGUMENT;
                    break;
                }
                if (has_prev_close && (d_ts < prev_close || c_ts <= prev_close)) {
                    w_st = V15_SIM_INVALID_ARGUMENT;
                    break;
                }
                if (seal_a && (d_ts >= SEAL_CUTOFF_TS_NS || o_ts >= SEAL_CUTOFF_TS_NS ||
                               c_ts >= SEAL_CUTOFF_TS_NS)) {
                    w_st = V15_ROLLOUT_SEAL_VIOLATION;
                    break;
                }
                prev_close = c_ts;
                has_prev_close = true;
            }
        }

        // Per-world float64 policy NaN/Inf validation
        if (w_st == V15_SIM_OK && wc.action_mode == V15_ROLLOUT_ACTION_TARGET_WEIGHT) {
            const std::size_t w_base = static_cast<std::size_t>(w) * tn;
            for (std::size_t idx = 0; idx < tn; ++idx) {
                if (!std::isfinite(policy->target_weights_f64[w_base + idx])) {
                    w_st = V15_ROLLOUT_NONFINITE_INPUT;
                    break;
                }
            }
        } else if (w_st == V15_SIM_OK && wc.action_mode == V15_ROLLOUT_ACTION_LINEAR_POLICY) {
            const uint32_t F = policy->n_features;
            const std::size_t pw_base = static_cast<std::size_t>(w) * F;
            for (uint32_t f = 0U; f < F; ++f) {
                if (!std::isfinite(policy->policy_weights_f64[pw_base + f])) {
                    w_st = V15_ROLLOUT_NONFINITE_INPUT;
                    break;
                }
            }
            if (w_st == V15_SIM_OK && policy->policy_bias_f64 != nullptr &&
                !std::isfinite(policy->policy_bias_f64[w])) {
                w_st = V15_ROLLOUT_NONFINITE_INPUT;
            }
            if (w_st == V15_SIM_OK) {
                if (policy->shared_features != 0U) {
                    if (shared_feat_status < 0) {
                        shared_feat_status = V15_SIM_OK;
                        const std::size_t count = tn * static_cast<std::size_t>(F);
                        for (std::size_t idx = 0; idx < count; ++idx) {
                            if (!std::isfinite(policy->features_f64[idx])) {
                                shared_feat_status = V15_ROLLOUT_NONFINITE_INPUT;
                                break;
                            }
                        }
                    }
                    w_st = shared_feat_status;
                } else {
                    const std::size_t count = tn * static_cast<std::size_t>(F);
                    const std::size_t f_base = static_cast<std::size_t>(w) * count;
                    for (std::size_t idx = 0; idx < count; ++idx) {
                        if (!std::isfinite(policy->features_f64[f_base + idx])) {
                            w_st = V15_ROLLOUT_NONFINITE_INPUT;
                            break;
                        }
                    }
                }
            }
        }

        world_statuses[w] = w_st;
        if (preflight_first_err == V15_SIM_OK && w_st != V15_SIM_OK) {
            preflight_first_err = w_st;
        }
    }

    // P1-4: Always populate out_world_status[0..B-1] on any per-world validation failure!
    if (preflight_first_err != V15_SIM_OK) {
        if (outputs->out_world_status != nullptr) {
            for (uint32_t w = 0U; w < B; ++w) {
                outputs->out_world_status[w] = world_statuses[w];
            }
        }
        return preflight_first_err;
    }

    // -----------------------------------------------------------------------
    // PHASE 3 (Parallel OpenMP Execution with Per-World Atomic Staging)
    // -----------------------------------------------------------------------
    try {
        staged.resize(B);
    } catch (const std::bad_alloc &) {
        if (outputs->out_world_status != nullptr) {
            for (uint32_t w = 0U; w < B; ++w) {
                outputs->out_world_status[w] = V15_ROLLOUT_ALLOC_FAILED;
            }
        }
        return V15_ROLLOUT_ALLOC_FAILED;
    }

    const bool want_nav = (outputs->out_nav != nullptr);
    const bool want_cash = (outputs->out_cash != nullptr);
    const bool want_pos = (outputs->out_positions != nullptr);
    const bool want_costs = (outputs->out_step_costs != nullptr);
    const bool want_sha = (outputs->out_sha256_per_world != nullptr);
    const bool want_exec_qty = (outputs->out_exec_qty_micro != nullptr);
    const bool want_exec_reason = (outputs->out_exec_reason != nullptr);
    const bool want_nav_f = (outputs->out_nav_femto != nullptr);
    const bool want_cash_f = (outputs->out_cash_femto != nullptr);
    const bool want_cost_f = (outputs->out_step_costs_femto != nullptr);
    const bool want_final_assets = (outputs->out_final_assets != nullptr);
    const bool want_final_accounts = (outputs->out_final_accounts != nullptr);
    const bool want_final_books = (outputs->out_final_books != nullptr);
    const bool has_books = (initial_books != nullptr);
    const bool has_top_book_updates = (top_book_ptrs_present == 4);

#if defined(_OPENMP)
    // P0-3: Clamp eff_threads to [1, min(B, omp_get_num_procs(), V15_ROLLOUT_MAX_THREADS)]
    // so neither huge num_threads nor huge OMP_NUM_THREADS env can exhaust OS threads!
    int eff_threads = (params->num_threads > 0U) ? static_cast<int>(params->num_threads)
                                                 : omp_get_max_threads();
    const int hw_procs = std::max(1, omp_get_num_procs());
    const int max_useful = static_cast<int>(
        std::min<uint32_t>(B, std::min<uint32_t>(static_cast<uint32_t>(hw_procs),
                                                 V15_ROLLOUT_MAX_THREADS)));
    if (eff_threads < 1) {
        eff_threads = 1;
    }
    if (eff_threads > max_useful) {
        eff_threads = max_useful;
    }
    #pragma omp parallel for schedule(static) if (eff_threads > 1 && B > 1U) num_threads(eff_threads)
#endif
    for (int64_t wi = 0; wi < static_cast<int64_t>(B); ++wi) {
        const uint32_t w = static_cast<uint32_t>(wi);
        try {
            const auto &wcfg = world_configs[w];
            auto &st_out = staged[w];

            if (want_nav) {
                st_out.nav.resize(T);
            }
            if (want_cash) {
                st_out.cash.resize(T);
            }
            if (want_pos) {
                st_out.positions.resize(tn);
            }
            if (want_costs) {
                st_out.step_costs.resize(T);
            }
            if (want_exec_qty) {
                st_out.exec_qty.resize(tn);
            }
            if (want_exec_reason) {
                st_out.exec_reason.resize(tn);
            }
            if (want_nav_f) {
                st_out.nav_femto.resize(T);
            }
            if (want_cash_f) {
                st_out.cash_femto.resize(T);
            }
            if (want_cost_f) {
                st_out.step_costs_femto.resize(T);
            }

            const std::size_t asset_off = static_cast<std::size_t>(w) * N;
            std::vector<V15AssetStateV3> cur_assets(initial_assets + asset_off,
                                                    initial_assets + asset_off + N);
            std::vector<V15AssetStateV3> next_assets(N);
            std::vector<V15BarInputV3> step_bars(N);
            std::vector<V15TradeOutputV3> trades(N);
            std::vector<V15FlatBookL2> work_books;
            if (has_books) {
                work_books.assign(initial_books + asset_off, initial_books + asset_off + N);
            }

            std::vector<double> work_weights;
            std::vector<double> work_orig_weights;
            std::vector<PartAssetEntry> work_parts;
            if (wcfg.action_mode != V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO) {
                work_weights.resize(N);
                work_orig_weights.resize(N);
                work_parts.resize(N);
            }

            V15AccountStateV3 cur_acc = initial_accounts[w];
            V15AccountStateV3 next_acc{};
            Sha256 traj_hash;

            const std::size_t clk_w =
                (params->shared_clocks != 0U) ? 0U : static_cast<std::size_t>(w) * T;
            const std::size_t bar_w =
                (params->shared_bars != 0U) ? 0U : static_cast<std::size_t>(w) * tn;
            const std::size_t qty_w =
                (params->shared_bars != 0U && params->per_world_actions == 0U)
                    ? 0U
                    : static_cast<std::size_t>(w) * tn;

            int32_t w_status = V15_SIM_OK;

            for (uint32_t t = 0U; t < T; ++t) {
                V15StepConfigV3 cfg{};
                cfg.decision_ts_ns = bars->decision_ts_ns[clk_w + t];
                cfg.open_ts_ns = bars->open_ts_ns[clk_w + t];
                cfg.close_ts_ns = bars->close_ts_ns[clk_w + t];
                cfg.world_seed = wcfg.world_seed;
                cfg.env_id = wcfg.env_id;
                cfg.step_idx = wcfg.initial_step_idx + t;
                cfg.n_assets = N;
                cfg.rho_ow_step_q32 = wcfg.rho_ow_step_q32;
                cfg.rho_refill_q32 = wcfg.rho_refill_q32;
                cfg.ow_lambda_trans_q32 = wcfg.ow_lambda_trans_q32;
                cfg.ow_lambda_perm_q32 = wcfg.ow_lambda_perm_q32;
                cfg.strict_depl_overflow = wcfg.strict_depl_overflow;

                const std::size_t step_bar_off = bar_w + static_cast<std::size_t>(t) * N;
                const std::size_t step_qty_off = qty_w + static_cast<std::size_t>(t) * N;

                for (uint32_t i = 0U; i < N; ++i) {
                    const std::size_t bi = step_bar_off + i;
                    V15BarInputV3 &b = step_bars[i];
                    b = V15BarInputV3{};
                    b.prev_close_px_i64 = bars->prev_close_px_i64[bi];
                    b.open_px_i64 = bars->open_px_i64[bi];
                    b.close_px_i64 = bars->close_px_i64[bi];
                    b.adv_micro = (bars->adv_micro != nullptr) ? bars->adv_micro[bi] : 0LL;
                    b.sigma_q32 = (bars->sigma_q32 != nullptr) ? bars->sigma_q32[bi] : 0LL;
                    b.dividend_px_i64 =
                        (bars->dividend_px_i64 != nullptr) ? bars->dividend_px_i64[bi] : 0LL;
                    b.pay_dividend_px_i64 = (bars->pay_dividend_px_i64 != nullptr)
                                                ? bars->pay_dividend_px_i64[bi]
                                                : 0LL;
                    b.delist_recovery_px_i64 = (bars->delist_recovery_px_i64 != nullptr)
                                                   ? bars->delist_recovery_px_i64[bi]
                                                   : 0LL;
                    b.borrow_rate_ppb =
                        (bars->borrow_rate_ppb != nullptr) ? bars->borrow_rate_ppb[bi] : 0LL;
                    b.funding_rate_ppb =
                        (bars->funding_rate_ppb != nullptr) ? bars->funding_rate_ppb[bi] : 0LL;
                    b.buy_tax_ppb = (bars->buy_tax_ppb != nullptr) ? bars->buy_tax_ppb[bi] : 0LL;
                    b.sell_tax_ppb = (bars->sell_tax_ppb != nullptr) ? bars->sell_tax_ppb[bi] : 0LL;
                    b.commission_ppb =
                        (bars->commission_ppb != nullptr) ? bars->commission_ppb[bi] : 0LL;
                    if (wcfg.action_mode == V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO) {
                        b.target_delta_qty_micro = bars->target_delta_qty_micro[step_qty_off + i];
                    }
                    b.max_part_qty_micro =
                        (bars->max_part_qty_micro != nullptr) ? bars->max_part_qty_micro[bi] : 0LL;
                    b.ex_corp_event_id =
                        (bars->ex_corp_event_id != nullptr) ? bars->ex_corp_event_id[bi] : 0ULL;
                    b.pay_corp_event_id =
                        (bars->pay_corp_event_id != nullptr) ? bars->pay_corp_event_id[bi] : 0ULL;
                    b.currency_id =
                        (bars->currency_id != nullptr) ? bars->currency_id[bi] : 0U;
                    b.bar_tradability_bits = (bars->bar_tradability_bits != nullptr)
                                                 ? bars->bar_tradability_bits[bi]
                                                 : TRAD_BITS_DEFAULT_OPEN;
                    b.uptick_flag =
                        (bars->uptick_flag != nullptr) ? bars->uptick_flag[bi] : 1U;
                    b.new_session_day =
                        (bars->new_session_day != nullptr) ? bars->new_session_day[bi] : 1U;
                    b.has_book_l2 =
                        (bars->has_book_l2 != nullptr) ? bars->has_book_l2[bi] : 0U;
                    b.has_contra_depth_at_limit = (bars->has_contra_depth_at_limit != nullptr)
                                                      ? bars->has_contra_depth_at_limit[bi]
                                                      : 0U;
                    b.allow_relist =
                        (bars->allow_relist != nullptr) ? bars->allow_relist[bi] : 0U;
                }

                if (wcfg.action_mode != V15_ROLLOUT_ACTION_DIRECT_QTY_MICRO) {
                    const int32_t pol_st = apply_causal_policy_actions(
                        w, t, T, N, cfg.decision_ts_ns, cfg.open_ts_ns, wcfg, *policy, cur_assets,
                        cur_acc, step_bars, work_weights, work_orig_weights, work_parts);
                    if (pol_st != V15_SIM_OK) {
                        w_status = pol_st;
                        break;
                    }
                }

                // P1-3: Gate top-quote validation/writes on has_book_l2 != 0 & preserve unset pre-1970 ts!
                if (has_books && has_top_book_updates) {
                    bool book_ts_bad = false;
                    for (uint32_t i = 0U; i < N; ++i) {
                        if (step_bars[i].has_book_l2 == 0U) {
                            continue;
                        }
                        auto &bk = work_books[i];
                        if (bk.has_committed_ts > 1U || book_has_negative_depletion(bk) ||
                            book_has_future_timestamp(bk, cfg.open_ts_ns)) {
                            book_ts_bad = true;
                            break;
                        }
                        const bool was_unset = book_is_unset_ts(bk);
                        const std::size_t bi = step_bar_off + i;
                        bk.bid_px_i64[0] = bars->book_top_bid_px_i64[bi];
                        bk.bid_qty_i64[0] = bars->book_top_bid_qty_i64[bi];
                        bk.ask_px_i64[0] = bars->book_top_ask_px_i64[bi];
                        bk.ask_qty_i64[0] = bars->book_top_ask_qty_i64[bi];
                        if (params->book_update_last_ts != 0U) {
                            bk.last_ts_ns = cfg.open_ts_ns;
                            bk.has_committed_ts = 1U;
                        } else if (was_unset) {
                            bk.last_ts_ns = std::numeric_limits<int64_t>::min();
                        }
                    }
                    if (book_ts_bad) {
                        w_status = V15_SIM_INVALID_ARGUMENT;
                        break;
                    }
                }

                V15FlatBookL2 *books_ptr = has_books ? work_books.data() : nullptr;
                const int32_t step_st =
                    v15_step_world_v3(&cfg, cur_assets.data(), step_bars.data(), &cur_acc,
                                      books_ptr, next_assets.data(), &next_acc, trades.data());
                if (step_st != V15_SIM_OK) {
                    w_status = step_st;
                    break;
                }

                i128 step_fee_femto = 0;
                i128 step_impact_femto = 0;
                i128 step_cost_femto = 0;
                if (!checked_sub_i128(next_acc.fees_femto.to_i128(), cur_acc.fees_femto.to_i128(),
                                      step_fee_femto) ||
                    !checked_sub_i128(next_acc.realized_impact_femto.to_i128(),
                                      cur_acc.realized_impact_femto.to_i128(), step_impact_femto) ||
                    !checked_add_i128(step_fee_femto, step_impact_femto, step_cost_femto)) {
                    w_status = V15_SIM_ARITH_OVERFLOW;
                    break;
                }

                if (want_nav) {
                    st_out.nav[t] = i128_femto_to_f64(next_acc.nav_femto.to_i128());
                }
                if (want_cash) {
                    st_out.cash[t] = i128_femto_to_f64(next_acc.cash_femto.to_i128());
                }
                if (want_costs) {
                    st_out.step_costs[t] = i128_femto_to_f64(step_cost_femto);
                }
                if (want_nav_f) {
                    st_out.nav_femto[t] = next_acc.nav_femto;
                }
                if (want_cash_f) {
                    st_out.cash_femto[t] = next_acc.cash_femto;
                }
                if (want_cost_f) {
                    st_out.step_costs_femto[t] = V15I128Wire::from_i128(step_cost_femto);
                }
                if (want_pos || want_exec_qty || want_exec_reason) {
                    const std::size_t out_off = static_cast<std::size_t>(t) * N;
                    for (uint32_t i = 0U; i < N; ++i) {
                        if (want_pos) {
                            st_out.positions[out_off + i] = next_assets[i].qty_micro;
                        }
                        if (want_exec_qty) {
                            st_out.exec_qty[out_off + i] = trades[i].exec_qty_micro;
                        }
                        if (want_exec_reason) {
                            st_out.exec_reason[out_off + i] = trades[i].reason;
                        }
                    }
                }
                if (want_sha) {
                    uint8_t step_digest[32];
                    v15_sha256_full_state_digest(N, next_assets.data(), &next_acc, trades.data(),
                                                 books_ptr, step_digest);
                    traj_hash.update(step_digest, 32U);
                }

                cur_assets.swap(next_assets);
                cur_acc = next_acc;
            }

            world_statuses[w] = w_status;
            if (w_status == V15_SIM_OK) {
                if (want_sha) {
                    st_out.digest = traj_hash.finalize();
                }
                if (want_final_assets) {
                    st_out.final_assets = std::move(cur_assets);
                }
                if (want_final_accounts) {
                    st_out.final_account = cur_acc;
                }
                if (want_final_books && has_books) {
                    st_out.final_books = std::move(work_books);
                }
            }
        } catch (const std::bad_alloc &) {
            world_statuses[w] = V15_ROLLOUT_ALLOC_FAILED;
        } catch (...) {
            world_statuses[w] = V15_SIM_INVALID_ARGUMENT;
        }
    }

    // -----------------------------------------------------------------------
    // PHASE 4 (Deterministic Status Reduction & Atomic Output Commit)
    // -----------------------------------------------------------------------
    int32_t final_status = V15_SIM_OK;
    for (uint32_t w = 0U; w < B; ++w) {
        if (outputs->out_world_status != nullptr) {
            outputs->out_world_status[w] = world_statuses[w];
        }
        if (final_status == V15_SIM_OK && world_statuses[w] != V15_SIM_OK) {
            final_status = world_statuses[w];
        }
    }
    if (final_status != V15_SIM_OK) {
        return final_status; // Atomic rollback: all trajectory & final-state outputs untouched!
    }

    for (uint32_t w = 0U; w < B; ++w) {
        const auto &s = staged[w];
        const std::size_t wt_off = static_cast<std::size_t>(w) * T;
        const std::size_t wtn_off = static_cast<std::size_t>(w) * tn;
        const std::size_t wn_off = static_cast<std::size_t>(w) * N;

        if (want_nav) {
            std::memcpy(outputs->out_nav + wt_off, s.nav.data(),
                        static_cast<std::size_t>(T) * sizeof(double));
        }
        if (want_cash) {
            std::memcpy(outputs->out_cash + wt_off, s.cash.data(),
                        static_cast<std::size_t>(T) * sizeof(double));
        }
        if (want_costs) {
            std::memcpy(outputs->out_step_costs + wt_off, s.step_costs.data(),
                        static_cast<std::size_t>(T) * sizeof(double));
        }
        if (want_pos) {
            std::memcpy(outputs->out_positions + wtn_off, s.positions.data(),
                        tn * sizeof(int64_t));
        }
        if (want_sha) {
            std::memcpy(outputs->out_sha256_per_world + static_cast<std::size_t>(w) * 32U,
                        s.digest.data(), 32U);
        }
        if (want_exec_qty) {
            std::memcpy(outputs->out_exec_qty_micro + wtn_off, s.exec_qty.data(),
                        tn * sizeof(int64_t));
        }
        if (want_exec_reason) {
            std::memcpy(outputs->out_exec_reason + wtn_off, s.exec_reason.data(),
                        tn * sizeof(uint32_t));
        }
        if (want_nav_f) {
            std::memcpy(outputs->out_nav_femto + wt_off, s.nav_femto.data(),
                        static_cast<std::size_t>(T) * sizeof(V15I128Wire));
        }
        if (want_cash_f) {
            std::memcpy(outputs->out_cash_femto + wt_off, s.cash_femto.data(),
                        static_cast<std::size_t>(T) * sizeof(V15I128Wire));
        }
        if (want_cost_f) {
            std::memcpy(outputs->out_step_costs_femto + wt_off, s.step_costs_femto.data(),
                        static_cast<std::size_t>(T) * sizeof(V15I128Wire));
        }
        if (want_final_assets) {
            std::memcpy(outputs->out_final_assets + wn_off, s.final_assets.data(),
                        static_cast<std::size_t>(N) * sizeof(V15AssetStateV3));
        }
        if (want_final_accounts) {
            outputs->out_final_accounts[w] = s.final_account;
        }
        if (want_final_books && has_books) {
            std::memcpy(outputs->out_final_books + wn_off, s.final_books.data(),
                        static_cast<std::size_t>(N) * sizeof(V15FlatBookL2));
        }
    }

    return V15_SIM_OK;
}

} // extern "C"
