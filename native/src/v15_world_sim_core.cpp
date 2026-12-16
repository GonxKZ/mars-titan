#include "v15_exact_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <unordered_set>
#include <vector>

namespace mars_titan::v15 {
namespace {

inline bool ws_ranges_overlap(const void *pa, std::size_t bytes_a, const void *pb,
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

// Exact round-ties-to-even of (val * rate_ppb) / RATE_PPB_SCALE via 256-bit intermediate.
inline bool mul_div_u128_ppb(u128 val, uint64_t rate_ppb, u128 &out) noexcept {
    if (val == 0 || rate_ppb == 0ULL) {
        out = 0;
        return true;
    }
    const UInt256 prod = mul_u128_u64_to_u256(val, rate_ppb);
    UInt256 q{};
    u128 rem = 0;
    const u128 den = static_cast<u128>(RATE_PPB_SCALE);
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

inline bool mul_div_i128_ppb(i128 val, int64_t rate_ppb, i128 &out) noexcept {
    if (val == 0 || rate_ppb == 0LL) {
        out = 0;
        return true;
    }
    const bool neg = (val < 0) != (rate_ppb < 0);
    const u128 uval = abs_i128_to_u128(val);
    const uint64_t urate = abs_i64_to_u64(rate_ppb);
    u128 ures = 0;
    if (!mul_div_u128_ppb(uval, urate, ures)) {
        return false;
    }
    if (!neg) {
        if (ures > static_cast<u128>(I128_MAX)) {
            return false;
        }
        out = static_cast<i128>(ures);
        return true;
    }
    const u128 neg_limit = static_cast<u128>(I128_MAX) + u128{1};
    if (ures > neg_limit) {
        return false;
    }
    out = (ures == neg_limit) ? I128_MIN : -static_cast<i128>(ures);
    return true;
}

// Exact CN A-share price limits (ROUND_HALF_UP to the fen = 0.01 CNY = 10_000_000 in 1e-9 scale).
// Returns false on int64 overflow (closing the 9e18 narrowing divergence counterexample!).
inline bool cn_causal_fen_limits(int64_t prev_close_px_i64, uint8_t board_type, int64_t &upper_out,
                                 int64_t &lower_out) noexcept {
    upper_out = std::numeric_limits<int64_t>::max();
    lower_out = 0LL;
    if (prev_close_px_i64 <= 0LL || board_type == V15_CN_BOARD_IPO_UNLIMITED) {
        return true;
    }
    uint64_t pct = 10ULL;
    if (board_type == V15_CN_BOARD_CHINEXT || board_type == V15_CN_BOARD_STAR) {
        pct = 20ULL;
    } else if (board_type == V15_CN_BOARD_ST) {
        pct = 5ULL;
    }
    constexpr u128 FEN_TICK = 10'000'000ULL;           // 0.01 * 1e9
    constexpr u128 DEN = 100ULL * FEN_TICK;            // 1e9
    constexpr u128 HALF = 50ULL * FEN_TICK;            // 0.5 * DEN for ROUND_HALF_UP
    const u128 prev = static_cast<u128>(prev_close_px_i64);
    const u128 up_fen = (prev * static_cast<u128>(100ULL + pct) + HALF) / DEN;
    const u128 dn_fen = (prev * static_cast<u128>(100ULL - pct) + HALF) / DEN;
    const u128 up_px = up_fen * FEN_TICK;
    const u128 dn_px = dn_fen * FEN_TICK;
    if (up_px > static_cast<u128>(std::numeric_limits<int64_t>::max()) ||
        dn_px > static_cast<u128>(std::numeric_limits<int64_t>::max())) {
        return false;
    }
    upper_out = static_cast<int64_t>(up_px);
    lower_out = static_cast<int64_t>(dn_px);
    return true;
}

// Exact integer CN sellable quantity with odd-lot full-exit rule (matches simulation.cpp:335).
inline int64_t cn_sellable_qty_micro(int64_t want_micro, int64_t held_sellable_micro,
                                     int64_t lot_micro, int64_t min_order_micro,
                                     uint8_t odd_lot_exit) noexcept {
    if (want_micro <= 0LL || held_sellable_micro <= 0LL) {
        return 0LL;
    }
    const int64_t lot = (lot_micro > 0LL) ? lot_micro : QTY_MICRO_SCALE;
    const int64_t min_lot = std::max(min_order_micro, lot);
    if (odd_lot_exit == 0U) {
        const int64_t best = std::min(held_sellable_micro, (want_micro / lot) * lot);
        return (best < min_lot) ? 0LL : best;
    }
    if (want_micro >= held_sellable_micro) {
        return held_sellable_micro;
    }
    int64_t best = (want_micro / lot) * lot;
    if (best < min_lot) {
        best = 0LL;
    }
    const int64_t odd = (lot > QTY_MICRO_SCALE) ? (held_sellable_micro % lot) : 0LL;
    if (odd != 0LL && want_micro >= odd) {
        const int64_t with_odd = odd + ((want_micro - odd) / lot) * lot;
        if (with_odd > best) {
            best = with_odd;
        }
    }
    return std::min(held_sellable_micro, best);
}

// Non-mutating sum of effective contra-side book depth strictly inside CN daily band [lower, upper].
inline bool book_contra_depth_inside_band(const V15FlatBookL2 &bk, uint8_t side, int64_t lower_px,
                                          int64_t upper_px, int64_t now_ts_ns,
                                          uint64_t rho_refill_q32, int64_t &depth_out) noexcept {
    depth_out = 0LL;
    const int64_t *lvl_px = (side == 1U) ? bk.ask_px_i64 : bk.bid_px_i64;
    const int64_t *lvl_qty = (side == 1U) ? bk.ask_qty_i64 : bk.bid_qty_i64;
    for (uint32_t lv = 0U; lv < BOOK_MAX_LEVELS; ++lv) {
        if (lvl_px[lv] <= 0LL || lvl_qty[lv] <= 0LL) {
            continue;
        }
        // 9B-P1-7: Enforce full two-sided CN band [lower_px, upper_px] on BOTH asks and bids!
        if (lvl_px[lv] < lower_px || lvl_px[lv] > upper_px) {
            continue;
        }
        const int64_t v_eff = book_peek_effective_level(bk, side, lvl_px[lv], lvl_qty[lv],
                                                        now_ts_ns, rho_refill_q32);
        if (v_eff > 0LL) {
            int64_t next_depth = 0LL;
            if (!checked_add_i64(depth_out, v_eff, next_depth)) {
                return false;
            }
            depth_out = next_depth;
        }
    }
    return true;
}

// Apply checked OW transient + permanent impact update and price shift.
// Mode 0 (V15_OW_IMPACT_LEGACY_SQRT): legacy concave sqrt(|q|/ADV) replay (0-bit frozen).
// Mode 1 (V15_OW_IMPACT_LINEAR_GATHERAL): Gatheral (2010) no-dynamic-arbitrage linear propagator
// using exact fused UInt256 arithmetic:
//   - Permanent state uses exact position-anchored monotone potential difference g_P(Q_t) - g_P(Q_{t-1})
//     (guarantees sum_t q_t h(Q_t) >= 0 exactly for ALL closed trajectories even at comm=0!).
//   - Transient state uses sub-envelope flooring state + adverse ceiling execution impact (and exact
//     position-anchored monotone difference when rho == 0 / delta == 1).
//   - Price shift uses adverse directional rounding (ceil for buys, floor for sells).
inline V15SimStatus apply_ow_impact_checked(const V15StepConfigV3 &cfg, const V15BarInputV3 &bar,
                                            int64_t desired, int64_t q_for_ow,
                                            int64_t prev_qty_micro, int64_t &ow_trans_q32,
                                            int64_t &ow_perm_q32, int64_t &px_out) noexcept {
    if (cfg.ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL) {
        i128 ow_trans_exec = static_cast<i128>(ow_trans_q32);
        if (q_for_ow > 0LL && bar.adv_micro > 0LL && bar.sigma_q32 > 0LL) {
            const int64_t signed_q = (desired > 0LL) ? q_for_ow : -q_for_ow;
            int64_t next_qty_micro = 0LL;
            if (!checked_add_i64(prev_qty_micro, signed_q, next_qty_micro)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            const uint64_t sig_u = static_cast<uint64_t>(bar.sigma_q32);
            const uint64_t adv_u = static_cast<uint64_t>(bar.adv_micro);

            // 1) Permanent impact: exact position-anchored monotone potential difference
            i128 gp_prev = 0;
            i128 gp_next = 0;
            if (!signed_linear_ow_rne_u256(prev_qty_micro, sig_u, cfg.ow_lambda_perm_q32, adv_u,
                                           gp_prev) ||
                !signed_linear_ow_rne_u256(next_qty_micro, sig_u, cfg.ow_lambda_perm_q32, adv_u,
                                           gp_next)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            i128 dp = 0;
            int64_t dp_i64 = 0LL;
            int64_t np = 0LL;
            if (!checked_sub_i128(gp_next, gp_prev, dp) || !narrow_i128_to_i64(dp, dp_i64) ||
                !checked_add_i64(ow_perm_q32, dp_i64, np)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            ow_perm_q32 = np;

            // 2) Transient impact
            const bool zero_decay =
                (cfg.rho_ow_step_q32 == 0ULL) || (exp_neg_q32(cfg.rho_ow_step_q32) == Q32_ONE);
            if (zero_decay) {
                i128 gt_prev = 0;
                i128 gt_next = 0;
                if (!signed_linear_ow_rne_u256(prev_qty_micro, sig_u, cfg.ow_lambda_trans_q32,
                                               adv_u, gt_prev) ||
                    !signed_linear_ow_rne_u256(next_qty_micro, sig_u, cfg.ow_lambda_trans_q32,
                                               adv_u, gt_next)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                i128 dt = 0;
                int64_t dt_i64 = 0LL;
                int64_t nt = 0LL;
                if (!checked_sub_i128(gt_next, gt_prev, dt) || !narrow_i128_to_i64(dt, dt_i64) ||
                    !checked_add_i64(ow_trans_q32, dt_i64, nt)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                ow_trans_q32 = nt;
                ow_trans_exec = static_cast<i128>(ow_trans_q32);
            } else {
                u128 u_fl = 0;
                u128 rem_t = 0;
                u128 den_t = 0;
                if (!mul3_div_u256_q32(static_cast<uint64_t>(q_for_ow), sig_u,
                                       cfg.ow_lambda_trans_q32, adv_u, u_fl, rem_t, den_t)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                u128 u_cl = u_fl;
                if (rem_t != 0) {
                    if (u_cl == U128_MAX) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    u_cl += u128{1};
                }
                if (u_cl > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 s_cl = (desired > 0LL) ? static_cast<i128>(u_cl)
                                                  : -static_cast<i128>(u_cl);
                const i128 s_fl = (desired > 0LL) ? static_cast<i128>(u_fl)
                                                  : -static_cast<i128>(u_fl);
                if (!checked_add_i128(static_cast<i128>(ow_trans_q32), s_cl, ow_trans_exec)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                i128 next_t = 0;
                const bool same_dir =
                    (ow_trans_q32 == 0LL) || ((ow_trans_q32 > 0LL) == (desired > 0LL));
                if (same_dir) {
                    if (!checked_add_i128(static_cast<i128>(ow_trans_q32), s_fl, next_t)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                } else {
                    const u128 abs_ot = static_cast<u128>(abs_i64_to_u64(ow_trans_q32));
                    if (u_cl <= abs_ot) {
                        if (!checked_add_i128(static_cast<i128>(ow_trans_q32), s_cl, next_t)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                    } else {
                        const u128 overshoot = (u_fl > abs_ot) ? (u_fl - abs_ot) : u128{0};
                        if (overshoot > static_cast<u128>(I128_MAX)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        next_t = (desired > 0LL) ? static_cast<i128>(overshoot)
                                                 : -static_cast<i128>(overshoot);
                    }
                }
                int64_t nt = 0LL;
                if (!narrow_i128_to_i64(next_t, nt)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                ow_trans_q32 = nt;
            }
        }

        i128 tot_ow = 0;
        if (!checked_add_i128(ow_trans_exec, static_cast<i128>(ow_perm_q32), tot_ow)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        i128 shift_prod = 0;
        if (!checked_mul_i128(static_cast<i128>(bar.open_px_i64), tot_ow, shift_prod)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        i128 shift_px = 0;
        if (!adverse_shr32_i128(shift_prod, desired, shift_px)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        i128 cand_px = 0;
        if (!checked_add_i128(static_cast<i128>(bar.open_px_i64), shift_px, cand_px)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (cand_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        px_out = (cand_px > 1) ? static_cast<int64_t>(cand_px) : 1LL;
        return V15_SIM_OK;
    }

    // Legacy mode 0 (V15_OW_IMPACT_LEGACY_SQRT): 100% frozen bit-exact baseline
    if (q_for_ow > 0LL && bar.adv_micro > 0LL && bar.sigma_q32 > 0LL) {
        u128 impact_q32 = 0;
        const auto sst = isqrt_muldiv_u256(static_cast<u128>(q_for_ow), 64U,
                                           static_cast<u128>(bar.adv_micro), false, impact_q32);
        if (sst != V15_SIM_OK) {
            return sst;
        }
        u128 prod_sig = 0;
        if (!checked_mul_u128(static_cast<u128>(bar.sigma_q32), impact_q32, prod_sig)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const u128 d_raw = round_ties_even_shr_u128(prod_sig, 32U);
        if (d_raw > static_cast<u128>(I128_MAX)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const i128 s_d = (desired > 0LL) ? static_cast<i128>(d_raw) : -static_cast<i128>(d_raw);

        i128 dt_prod = 0;
        i128 dp_prod = 0;
        if (!checked_mul_i128(s_d, static_cast<i128>(cfg.ow_lambda_trans_q32), dt_prod) ||
            !checked_mul_i128(s_d, static_cast<i128>(cfg.ow_lambda_perm_q32), dp_prod)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const i128 dt = round_ties_even_shr_i128(dt_prod, 32U);
        const i128 dp = round_ties_even_shr_i128(dp_prod, 32U);
        int64_t dt_i64 = 0LL;
        int64_t dp_i64 = 0LL;
        int64_t nt = 0LL;
        int64_t np = 0LL;
        if (!narrow_i128_to_i64(dt, dt_i64) || !narrow_i128_to_i64(dp, dp_i64) ||
            !checked_add_i64(ow_trans_q32, dt_i64, nt) ||
            !checked_add_i64(ow_perm_q32, dp_i64, np)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        ow_trans_q32 = nt;
        ow_perm_q32 = np;
    }

    const i128 tot_ow = static_cast<i128>(ow_trans_q32) + static_cast<i128>(ow_perm_q32);
    i128 shift_prod = 0;
    if (!checked_mul_i128(static_cast<i128>(bar.open_px_i64), tot_ow, shift_prod)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const i128 shift_px = round_ties_even_shr_i128(shift_prod, 32U);
    i128 cand_px = 0;
    if (!checked_add_i128(static_cast<i128>(bar.open_px_i64), shift_px, cand_px)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (cand_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    px_out = (cand_px > 1) ? static_cast<int64_t>(cand_px) : 1LL;
    return V15_SIM_OK;
}

inline bool in_settled_range(const V15AssetStateV3 &asset, uint64_t ev_id,
                             uint32_t ccy) noexcept {
    return asset.settled_range_lo != 0ULL && asset.settled_range_ccy == ccy &&
           ev_id >= asset.settled_range_lo && ev_id <= asset.settled_range_hi;
}

inline bool asset_has_pending_dividend(const V15AssetStateV3 &asset) noexcept {
    for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
        if (asset.div_receivables[k].corp_event_id != 0ULL &&
            asset.div_receivables[k].settled == 0U) {
            return true;
        }
    }
    return false;
}

inline bool asset_has_pending_dividend_id(const V15AssetStateV3 &asset, uint64_t ev_id,
                                          uint32_t ccy) noexcept {
    for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
        const auto &slot = asset.div_receivables[k];
        if (slot.corp_event_id == ev_id && slot.currency_id == ccy && slot.settled == 0U) {
            return true;
        }
    }
    return false;
}

inline bool corp_event_record_is_settled(const V15AssetStateV3 &asset,
                                         const V15CorpEventRecord &rec) noexcept {
    if (rec.corp_event_id == 0ULL) {
        return true;
    }
    if (asset_has_pending_dividend_id(asset, rec.corp_event_id, rec.currency_id)) {
        return false;
    }
    return (rec.kind_flags &
            (CORP_EV_FLAG_PAY_SETTLED | CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_EX_FLAT)) != 0U;
}

inline V15CorpEventRecord *find_corp_event_record(V15AssetStateV3 &asset, uint64_t ev_id,
                                                  uint32_t ccy) noexcept {
    const uint32_t cnt = std::min(asset.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS);
    for (uint32_t j = 0U; j < cnt; ++j) {
        if (asset.corp_event_history[j].corp_event_id == ev_id &&
            asset.corp_event_history[j].currency_id == ccy) {
            return &asset.corp_event_history[j];
        }
    }
    return nullptr;
}

inline void cascade_absorb_settled_range(V15AssetStateV3 &asset) noexcept {
    if (asset.settled_range_lo == 0ULL) {
        return;
    }
    bool progressed = true;
    while (progressed) {
        progressed = false;
        uint32_t j = 0U;
        while (j < asset.corp_event_history_count) {
            const auto &cand = asset.corp_event_history[j];
            if (!corp_event_record_is_settled(asset, cand) || cand.corp_event_id == 0ULL ||
                cand.currency_id != asset.settled_range_ccy) {
                ++j;
                continue;
            }
            const bool inside = (cand.corp_event_id >= asset.settled_range_lo &&
                                 cand.corp_event_id <= asset.settled_range_hi);
            const bool adj_hi =
                (asset.settled_range_hi < std::numeric_limits<uint64_t>::max() &&
                 cand.corp_event_id == asset.settled_range_hi + 1ULL);
            const bool adj_lo = (asset.settled_range_lo > 1ULL &&
                                 cand.corp_event_id == asset.settled_range_lo - 1ULL);
            if (!inside && !adj_hi && !adj_lo) {
                ++j;
                continue;
            }
            if (adj_hi) {
                asset.settled_range_hi = cand.corp_event_id;
            } else if (adj_lo) {
                asset.settled_range_lo = cand.corp_event_id;
            }
            for (uint32_t m = j + 1U; m < asset.corp_event_history_count; ++m) {
                asset.corp_event_history[m - 1U] = asset.corp_event_history[m];
            }
            --asset.corp_event_history_count;
            std::memset(&asset.corp_event_history[asset.corp_event_history_count], 0,
                        sizeof(V15CorpEventRecord));
            progressed = true;
        }
    }
}

inline bool try_absorb_incoming_settled_event(V15AssetStateV3 &asset, uint64_t ev_id,
                                              uint32_t ccy) noexcept {
    if (ev_id == 0ULL || asset.settled_range_lo == 0ULL || ccy != asset.settled_range_ccy) {
        return false;
    }
    const bool inside = (ev_id >= asset.settled_range_lo && ev_id <= asset.settled_range_hi);
    const bool adj_hi = (asset.settled_range_hi < std::numeric_limits<uint64_t>::max() &&
                         ev_id == asset.settled_range_hi + 1ULL);
    const bool adj_lo = (asset.settled_range_lo > 1ULL && ev_id == asset.settled_range_lo - 1ULL);
    if (!inside && !adj_hi && !adj_lo) {
        return false;
    }
    if (adj_hi) {
        asset.settled_range_hi = ev_id;
    } else if (adj_lo) {
        asset.settled_range_lo = ev_id;
    }
    cascade_absorb_settled_range(asset);
    return true;
}

inline V15SimStatus find_or_insert_corp_event_record(V15AssetStateV3 &asset, uint64_t ev_id,
                                                     uint32_t ccy,
                                                     V15CorpEventRecord *&out_rec) noexcept {
    out_rec = find_corp_event_record(asset, ev_id, ccy);
    if (out_rec != nullptr) {
        return V15_SIM_OK;
    }
    // 3B-P1-2: Compact ONLY exact contiguous settled IDs into closed range [lo, hi] for ccy,
    // cascade-absorbing all newly contiguous resident entries (NEVER covering unseen gaps!).
    if (asset.corp_event_history_count >= CORP_EVENT_HISTORY_SLOTS) {
        if (asset.settled_range_lo == 0ULL) {
            int victim = -1;
            for (uint32_t j = 0U; j < CORP_EVENT_HISTORY_SLOTS; ++j) {
                const auto &cand = asset.corp_event_history[j];
                if (!corp_event_record_is_settled(asset, cand) || cand.corp_event_id == 0ULL) {
                    continue;
                }
                if (victim < 0 ||
                    cand.corp_event_id <
                        asset.corp_event_history[static_cast<uint32_t>(victim)].corp_event_id) {
                    victim = static_cast<int>(j);
                }
            }
            if (victim < 0) {
                return V15_SIM_DEPL_TABLE_OVERFLOW;
            }
            const auto &v = asset.corp_event_history[static_cast<uint32_t>(victim)];
            asset.settled_range_lo = v.corp_event_id;
            asset.settled_range_hi = v.corp_event_id;
            asset.settled_range_ccy = v.currency_id;
            for (uint32_t j = static_cast<uint32_t>(victim) + 1U; j < CORP_EVENT_HISTORY_SLOTS;
                 ++j) {
                asset.corp_event_history[j - 1U] = asset.corp_event_history[j];
            }
            std::memset(&asset.corp_event_history[CORP_EVENT_HISTORY_SLOTS - 1U], 0,
                        sizeof(V15CorpEventRecord));
            asset.corp_event_history_count = CORP_EVENT_HISTORY_SLOTS - 1U;
            cascade_absorb_settled_range(asset);
        } else {
            cascade_absorb_settled_range(asset);
            if (asset.corp_event_history_count >= CORP_EVENT_HISTORY_SLOTS) {
                return V15_SIM_DEPL_TABLE_OVERFLOW;
            }
        }
    }
    auto &rec = asset.corp_event_history[asset.corp_event_history_count++];
    rec.corp_event_id = ev_id;
    rec.currency_id = ccy;
    rec.kind_flags = 0U;
    rec.reserved[0] = 0U;
    rec.reserved[1] = 0U;
    rec.reserved[2] = 0U;
    out_rec = &rec;
    return V15_SIM_OK;
}

inline V15SimStatus process_pay_dividend_checked(V15AssetStateV3 &asset, const V15BarInputV3 &bar,
                                                 i128 &receivable_femto,
                                                 i128 &cash_femto) noexcept {
    if (bar.pay_dividend_px_i64 <= 0LL && bar.pay_corp_event_id == 0ULL) {
        return V15_SIM_OK;
    }
    // P0-4: Require explicit non-zero pay_corp_event_id whenever any pending slot exists.
    if (bar.pay_corp_event_id == 0ULL) {
        if (asset_has_pending_dividend(asset)) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        return V15_SIM_OK;
    }
    // Check active pending receivables FIRST so delayed settlement succeeds cleanly.
    for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
        auto &slot = asset.div_receivables[k];
        if (slot.corp_event_id == 0ULL || slot.settled != 0U ||
            slot.currency_id != bar.currency_id || slot.corp_event_id != bar.pay_corp_event_id) {
            continue;
        }
        if (bar.pay_dividend_px_i64 > 0LL && slot.per_share_px_i64 != bar.pay_dividend_px_i64) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        V15CorpEventRecord *rec = nullptr;
        if (!in_settled_range(asset, slot.corp_event_id, slot.currency_id)) {
            const auto hst =
                find_or_insert_corp_event_record(asset, slot.corp_event_id, slot.currency_id, rec);
            if (hst != V15_SIM_OK) {
                return hst;
            }
        } else {
            rec = find_corp_event_record(asset, slot.corp_event_id, slot.currency_id);
        }
        const i128 settle = slot.amount_femto.to_i128();
        if (settle > 0) {
            if (settle > receivable_femto ||
                !checked_sub_i128(receivable_femto, settle, receivable_femto) ||
                !checked_add_i128(cash_femto, settle, cash_femto)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
        if (rec != nullptr) {
            rec->kind_flags = static_cast<uint8_t>(rec->kind_flags | CORP_EV_FLAG_PAY_SETTLED);
        }
        // Clear active pending slot cleanly; history / settled_range remembers this ID permanently!
        const uint64_t settled_id = slot.corp_event_id;
        const uint32_t settled_ccy = slot.currency_id;
        std::memset(&slot, 0, sizeof(V15DividendReceivableSlot));
        if (rec == nullptr) {
            (void)try_absorb_incoming_settled_event(asset, settled_id, settled_ccy);
        } else {
            cascade_absorb_settled_range(asset);
        }
        return V15_SIM_OK;
    }
    // Not pending -> idempotent no-op if already settled in contiguous range or history.
    if (in_settled_range(asset, bar.pay_corp_event_id, bar.currency_id)) {
        return V15_SIM_OK;
    }
    V15CorpEventRecord *hist =
        find_corp_event_record(asset, bar.pay_corp_event_id, bar.currency_id);
    if (hist != nullptr && (hist->kind_flags & CORP_EV_FLAG_PAY_SETTLED) != 0U) {
        return V15_SIM_OK;
    }
    return V15_SIM_OK;
}

inline V15SimStatus process_ex_dividend_checked(V15AssetStateV3 &asset, const V15BarInputV3 &bar,
                                                int64_t open_ts_ns, i128 &receivable_femto,
                                                i128 &cash_femto, bool &ex_div_applied_out,
                                                bool immediate_same_bar_pay,
                                                bool &same_bar_settled_out) noexcept {
    ex_div_applied_out = false;
    same_bar_settled_out = false;
    if (bar.dividend_px_i64 <= 0LL) {
        return V15_SIM_OK;
    }
    uint64_t ev_id = bar.ex_corp_event_id;
    if (ev_id == 0ULL) {
        const uint64_t auto_id =
            make_auto_corp_event_id(open_ts_ns, bar.dividend_px_i64, bar.currency_id);
        // Check exact replay of this deterministic auto-ID FIRST (idempotent even after buy!).
        if (in_settled_range(asset, auto_id, bar.currency_id) ||
            asset_has_pending_dividend_id(asset, auto_id, bar.currency_id)) {
            return V15_SIM_OK;
        }
        V15CorpEventRecord *auto_existing =
            find_corp_event_record(asset, auto_id, bar.currency_id);
        if (auto_existing != nullptr &&
            (auto_existing->kind_flags &
             (CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_EX_FLAT)) != 0U) {
            return V15_SIM_OK;
        }
        // Not a replay -> fail closed on short PIL or any non-empty ledger (prevents cross-day bogus credit!).
        if (asset.qty_micro < 0LL || asset_has_pending_dividend(asset) ||
            asset.corp_event_history_count > 0U || asset.settled_range_lo != 0ULL) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        ev_id = auto_id;
    }

    // Check unforgettable contiguous settled range + pending receivables + recent history!
    if (in_settled_range(asset, ev_id, bar.currency_id) ||
        asset_has_pending_dividend_id(asset, ev_id, bar.currency_id)) {
        return V15_SIM_OK;
    }
    V15CorpEventRecord *existing = find_corp_event_record(asset, ev_id, bar.currency_id);
    if (existing != nullptr &&
        (existing->kind_flags &
         (CORP_EV_FLAG_EX_LONG | CORP_EV_FLAG_EX_SHORT_PIL | CORP_EV_FLAG_EX_FLAT)) != 0U) {
        return V15_SIM_OK;
    }

    // P0-4(a) + 3B-P1-2: ALWAYS record flat ex-date event_id (keyed OR auto-ID!), absorbing
    // directly into contiguous settled_range + cascade-absorbing resident entries when adjacent!
    if (asset.qty_micro == 0LL) {
        if (try_absorb_incoming_settled_event(asset, ev_id, bar.currency_id)) {
            ex_div_applied_out = true;
            return V15_SIM_OK;
        }
        V15CorpEventRecord *rec = nullptr;
        const auto hst = find_or_insert_corp_event_record(asset, ev_id, bar.currency_id, rec);
        if (hst != V15_SIM_OK) {
            return hst;
        }
        rec->kind_flags =
            static_cast<uint8_t>(rec->kind_flags | CORP_EV_FLAG_EX_FLAT | CORP_EV_FLAG_PAY_SETTLED);
        cascade_absorb_settled_range(asset);
        ex_div_applied_out = true;
        return V15_SIM_OK;
    }

    const i128 div_femto = mul_i64_to_i128(asset.qty_micro, bar.dividend_px_i64);
    if (asset.qty_micro > 0LL) {
        // 3B-P1-2: Same-bar immediate ex+pay credits cash directly (ZERO transient receivable add!)
        // and absorbs straight into contiguous settled_range + cascade-absorbs resident entries.
        if (immediate_same_bar_pay) {
            if (bar.pay_dividend_px_i64 > 0LL && bar.pay_dividend_px_i64 != bar.dividend_px_i64) {
                return V15_SIM_INVALID_ARGUMENT;
            }
            i128 next_cash = 0;
            if (!checked_add_i128(cash_femto, div_femto, next_cash)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (try_absorb_incoming_settled_event(asset, ev_id, bar.currency_id)) {
                cash_femto = next_cash;
                ex_div_applied_out = true;
                same_bar_settled_out = true;
                return V15_SIM_OK;
            }
            V15CorpEventRecord *rec = nullptr;
            const auto hst = find_or_insert_corp_event_record(asset, ev_id, bar.currency_id, rec);
            if (hst != V15_SIM_OK) {
                return hst;
            }
            cash_femto = next_cash;
            rec->kind_flags =
                static_cast<uint8_t>(rec->kind_flags | CORP_EV_FLAG_EX_LONG |
                                     CORP_EV_FLAG_PAY_SETTLED);
            cascade_absorb_settled_range(asset);
            ex_div_applied_out = true;
            same_bar_settled_out = true;
            return V15_SIM_OK;
        }
        int free_slot = -1;
        for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
            const auto &slot = asset.div_receivables[k];
            if (slot.corp_event_id == ev_id && slot.currency_id == bar.currency_id) {
                return V15_SIM_OK;
            }
            if (free_slot < 0 && slot.corp_event_id == 0ULL) {
                free_slot = static_cast<int>(k);
            }
        }
        if (free_slot < 0) {
            return V15_SIM_DEPL_TABLE_OVERFLOW;
        }
        V15CorpEventRecord *rec = nullptr;
        const auto hst = find_or_insert_corp_event_record(asset, ev_id, bar.currency_id, rec);
        if (hst != V15_SIM_OK) {
            return hst;
        }
        if (!checked_add_i128(receivable_femto, div_femto, receivable_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        auto &dst = asset.div_receivables[static_cast<uint32_t>(free_slot)];
        dst.corp_event_id = ev_id;
        dst.ex_qty_micro = asset.qty_micro;
        dst.per_share_px_i64 = bar.dividend_px_i64;
        dst.amount_femto = V15I128Wire::from_i128(div_femto);
        dst.currency_id = bar.currency_id;
        dst.settled = 0U;
        dst.reserved[0] = 0U;
        dst.reserved[1] = 0U;
        dst.reserved[2] = 0U;
        rec->kind_flags = static_cast<uint8_t>(rec->kind_flags | CORP_EV_FLAG_EX_LONG);
        ex_div_applied_out = true;
    } else {
        // Short position pays PIL immediately in cash, tracked idempotently by corp_event_id!
        i128 next_cash = 0;
        if (!checked_add_i128(cash_femto, div_femto, next_cash)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        if (try_absorb_incoming_settled_event(asset, ev_id, bar.currency_id)) {
            cash_femto = next_cash;
            ex_div_applied_out = true;
            return V15_SIM_OK;
        }
        V15CorpEventRecord *rec = nullptr;
        const auto hst = find_or_insert_corp_event_record(asset, ev_id, bar.currency_id, rec);
        if (hst != V15_SIM_OK) {
            return hst;
        }
        cash_femto = next_cash;
        rec->kind_flags = static_cast<uint8_t>(rec->kind_flags | CORP_EV_FLAG_EX_SHORT_PIL |
                                               CORP_EV_FLAG_PAY_SETTLED);
        cascade_absorb_settled_range(asset);
        ex_div_applied_out = true;
    }
    return V15_SIM_OK;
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

inline void sha256_update_u16_le(Sha256 &h, uint16_t v) noexcept {
    uint8_t buf[2] = {static_cast<uint8_t>(v & 0xFFU), static_cast<uint8_t>(v >> 8U)};
    h.update(buf, 2U);
}

inline void sha256_update_u8(Sha256 &h, uint8_t v) noexcept { h.update(&v, 1U); }

inline void sha256_update_i128_wire(Sha256 &h, const V15I128Wire &w) noexcept {
    sha256_update_u64_le(h, w.lo);
    sha256_update_i64_le(h, w.hi);
}

} // namespace
} // namespace mars_titan::v15


namespace mars_titan::v15 {
namespace {
// ---------------------------------------------------------------------------
// Phase 1 (P0.5) Exact i128/u128 Margin, Buying Power, Liquidation & SSR Helpers
// ---------------------------------------------------------------------------
inline bool checked_add_u128(u128 a, u128 b, u128 &out) noexcept {
    if (b > U128_MAX - a) {
        return false;
    }
    out = a + b;
    return true;
}

inline uint8_t resolve_asset_margin_mode(uint8_t port_mode, uint8_t market_id) noexcept {
    if (port_mode != V15_MARGIN_AUTO) {
        return port_mode;
    }
    if (market_id == V15_MARKET_CN_A) {
        return V15_MARGIN_CASH;
    }
    if (market_id == V15_MARKET_US_EQ) {
        return V15_MARGIN_REG_T;
    }
    if (market_id == V15_MARKET_CRYPTO_24X7) {
        return V15_MARGIN_CRYPTO_PERP;
    }
    return V15_MARGIN_CASH;
}

inline uint32_t resolve_max_leverage(uint8_t mode, uint8_t cfg_max_lev) noexcept {
    if (mode == V15_MARGIN_CASH) {
        return 1U;
    }
    if (cfg_max_lev > 0U) {
        return static_cast<uint32_t>(cfg_max_lev);
    }
    if (mode == V15_MARGIN_REG_T) {
        return 2U;
    }
    if (mode == V15_MARGIN_PORTFOLIO) {
        return 6U;
    }
    if (mode == V15_MARGIN_CRYPTO_PERP) {
        return 10U;
    }
    return 1U;
}

inline uint64_t crypto_mmr_ppb(u128 gross_femto) noexcept {
    constexpr u128 T1 = static_cast<u128>(50'000ULL) * static_cast<u128>(FEMTO_SCALE);
    constexpr u128 T2 = static_cast<u128>(250'000ULL) * static_cast<u128>(FEMTO_SCALE);
    constexpr u128 T3 = static_cast<u128>(1'000'000ULL) * static_cast<u128>(FEMTO_SCALE);
    constexpr u128 T4 = static_cast<u128>(5'000'000ULL) * static_cast<u128>(FEMTO_SCALE);
    if (gross_femto <= T1) {
        return 4'000'000ULL;
    }
    if (gross_femto <= T2) {
        return 5'000'000ULL;
    }
    if (gross_femto <= T3) {
        return 10'000'000ULL;
    }
    if (gross_femto <= T4) {
        return 25'000'000ULL;
    }
    return 50'000'000ULL;
}

inline u128 ceil_div_u128(u128 num, u128 den) noexcept {
    const u128 q = num / den;
    const u128 r = num % den;
    return q + (r != 0U ? u128{1} : u128{0});
}

inline bool compute_bucket_init_req_checked(uint8_t mode, uint8_t cfg_max_lev, u128 long_n,
                                            u128 short_n, u128 &out) noexcept {
    u128 gross = 0;
    if (!checked_add_u128(long_n, short_n, gross)) {
        return false;
    }
    if (gross == 0U) {
        out = 0;
        return true;
    }
    const uint32_t max_lev = resolve_max_leverage(mode, cfg_max_lev);
    if (mode == V15_MARGIN_CASH) {
        out = gross;
        return true;
    }
    const u128 lev_req = ceil_div_u128(gross, static_cast<u128>(max_lev));
    if (mode == V15_MARGIN_PORTFOLIO) {
        const u128 net = (long_n >= short_n) ? (long_n - short_n) : (short_n - long_n);
        const u128 hedged = (long_n <= short_n) ? long_n : short_n;
        u128 t1 = 0;
        u128 t2 = 0;
        u128 num = 0;
        if (!checked_mul_u128(net, u128{15}, t1) || !checked_mul_u128(hedged, u128{10}, t2) ||
            !checked_add_u128(t1, t2, num)) {
            return false;
        }
        const u128 pm_req = ceil_div_u128(num, u128{100});
        out = (pm_req > lev_req) ? pm_req : lev_req;
        return true;
    }
    out = lev_req;
    return true;
}

inline bool compute_bucket_maint_req_checked(uint8_t mode, u128 long_n, u128 short_n,
                                             u128 &out) noexcept {
    u128 gross = 0;
    if (!checked_add_u128(long_n, short_n, gross)) {
        return false;
    }
    if (gross == 0U || mode == V15_MARGIN_CASH) {
        out = 0;
        return true;
    }
    if (mode == V15_MARGIN_REG_T) {
        u128 t1 = 0;
        u128 t2 = 0;
        u128 num = 0;
        if (!checked_mul_u128(long_n, u128{25}, t1) || !checked_mul_u128(short_n, u128{30}, t2) ||
            !checked_add_u128(t1, t2, num)) {
            return false;
        }
        out = num / u128{100};
        return true;
    }
    if (mode == V15_MARGIN_PORTFOLIO) {
        const u128 net = (long_n >= short_n) ? (long_n - short_n) : (short_n - long_n);
        const u128 hedged = (long_n <= short_n) ? long_n : short_n;
        u128 t1 = 0;
        u128 t2 = 0;
        u128 num = 0;
        if (!checked_mul_u128(net, u128{15}, t1) || !checked_mul_u128(hedged, u128{10}, t2) ||
            !checked_add_u128(t1, t2, num)) {
            return false;
        }
        out = num / u128{100};
        return true;
    }
    if (mode == V15_MARGIN_CRYPTO_PERP) {
        return mul_div_u128_ppb(gross, crypto_mmr_ppb(gross), out);
    }
    out = 0;
    return true;
}

inline bool compute_portfolio_margin_reqs_checked(uint8_t eff_mode, uint8_t eff_max_lev,
                                                  const u128 long_by_mkt[4],
                                                  const u128 short_by_mkt[4], u128 &init_out,
                                                  u128 &maint_out) noexcept {
    init_out = 0;
    maint_out = 0;
    for (uint8_t m = V15_MARKET_US_EQ; m <= V15_MARKET_CRYPTO_24X7; ++m) {
        const uint8_t amode = resolve_asset_margin_mode(eff_mode, m);
        u128 bi = 0;
        u128 bm = 0;
        if (!compute_bucket_init_req_checked(amode, eff_max_lev, long_by_mkt[m], short_by_mkt[m],
                                             bi) ||
            !compute_bucket_maint_req_checked(amode, long_by_mkt[m], short_by_mkt[m], bm) ||
            !checked_add_u128(init_out, bi, init_out) ||
            !checked_add_u128(maint_out, bm, maint_out)) {
            return false;
        }
    }
    return true;
}

inline bool is_strictly_risk_reducing(int64_t q_old, int64_t delta) noexcept {
    if (delta == 0LL) {
        return true;
    }
    const i128 q_new = static_cast<i128>(q_old) + static_cast<i128>(delta);
    return (q_old > 0LL && delta < 0LL && q_new >= 0) ||
           (q_old < 0LL && delta > 0LL && q_new <= 0);
}

inline V15SimStatus simulate_fill_px_checked(const V15StepConfigV3 &cfg, const V15BarInputV3 &bar,
                                             int64_t desired, int64_t prev_qty_micro,
                                             int64_t &ow_trans_q32, int64_t &ow_perm_q32,
                                             V15FlatBookL2 *bk_ptr, bool bar_has_book_l2,
                                             bool cn_has_band, int64_t cn_lower_px,
                                             int64_t cn_upper_px, bool mutate_state,
                                             int64_t &exec_px_out) noexcept {
    int64_t local_ow_t = ow_trans_q32;
    int64_t local_ow_p = ow_perm_q32;
    V15FlatBookL2 local_bk{};
    V15FlatBookL2 *use_bk = nullptr;
    if (bk_ptr != nullptr && bar_has_book_l2) {
        if (mutate_state) {
            use_bk = bk_ptr;
        } else {
            local_bk = *bk_ptr;
            use_bk = &local_bk;
        }
    }

    int64_t exec_px = bar.open_px_i64;
    int64_t q_for_ow = static_cast<int64_t>(abs_i64_to_u64(desired));

    if (use_bk != nullptr) {
        auto &bk = *use_bk;
        const uint8_t side = (desired > 0LL) ? 1U : 0U;
        const int64_t *lvl_px = (side == 1U) ? bk.ask_px_i64 : bk.bid_px_i64;
        const int64_t *lvl_qty = (side == 1U) ? bk.ask_qty_i64 : bk.bid_qty_i64;
        int64_t rem_q = q_for_ow;
        i128 weighted_px_sum = 0;
        int64_t filled_from_book = 0LL;

        for (uint32_t lv = 0U; lv < BOOK_MAX_LEVELS && rem_q > 0LL; ++lv) {
            if (lvl_px[lv] <= 0LL || lvl_qty[lv] <= 0LL) {
                continue;
            }
            if (cn_has_band && (lvl_px[lv] < cn_lower_px || lvl_px[lv] > cn_upper_px)) {
                continue;
            }
            int64_t v_eff = 0LL;
            int64_t ded = 0LL;
            const auto qst = book_query_and_deplete_level(
                bk, side, lvl_px[lv], lvl_qty[lv], cfg.open_ts_ns, cfg.rho_refill_q32, 0LL,
                cfg.strict_depl_overflow != 0U, v_eff, ded);
            if (qst != V15_SIM_OK) {
                return qst;
            }
            if (v_eff <= 0LL) {
                continue;
            }
            const int64_t take = std::min(rem_q, v_eff);
            int64_t post_fill_eff = 0LL;
            int64_t post_fill_ded = 0LL;
            const auto dst = book_query_and_deplete_level(
                bk, side, lvl_px[lv], lvl_qty[lv], cfg.open_ts_ns, cfg.rho_refill_q32, take,
                cfg.strict_depl_overflow != 0U, post_fill_eff, post_fill_ded);
            if (dst != V15_SIM_OK) {
                return dst;
            }
            if (!checked_add_i128(weighted_px_sum, mul_i64_to_i128(take, lvl_px[lv]),
                                  weighted_px_sum) ||
                !checked_add_i64(filled_from_book, take, filled_from_book)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            rem_q -= take;
        }
        q_for_ow = rem_q;
        if (rem_q > 0LL) {
            int64_t ov_prev_qty = prev_qty_micro;
            if (filled_from_book > 0LL) {
                const int64_t signed_bk = (desired > 0LL) ? filled_from_book : -filled_from_book;
                if (!checked_add_i64(prev_qty_micro, signed_bk, ov_prev_qty)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
            int64_t ov_px = bar.open_px_i64;
            const auto ow_st = apply_ow_impact_checked(cfg, bar, desired, rem_q, ov_prev_qty,
                                                       local_ow_t, local_ow_p, ov_px);
            if (ow_st != V15_SIM_OK) {
                return ow_st;
            }
            if (cn_has_band) {
                if (ov_px > cn_upper_px) {
                    ov_px = cn_upper_px;
                } else if (ov_px < cn_lower_px) {
                    ov_px = cn_lower_px;
                }
            }
            bk.ow_trans_q32 = local_ow_t;
            bk.ow_perm_q32 = local_ow_p;
            if (!checked_add_i128(weighted_px_sum, mul_i64_to_i128(rem_q, ov_px),
                                  weighted_px_sum) ||
                !checked_add_i64(filled_from_book, rem_q, filled_from_book)) {
                return V15_SIM_ARITH_OVERFLOW;
            }
        }
        if (filled_from_book > 0LL) {
            i128 avg_px = 0;
            if (!round_ties_even_div_i128(weighted_px_sum, static_cast<i128>(filled_from_book),
                                          avg_px) ||
                avg_px > static_cast<i128>(std::numeric_limits<int64_t>::max())) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            exec_px = (avg_px > 1) ? static_cast<int64_t>(avg_px) : 1LL;
        }
    } else {
        const auto ow_st = apply_ow_impact_checked(cfg, bar, desired, q_for_ow, prev_qty_micro,
                                                   local_ow_t, local_ow_p, exec_px);
        if (ow_st != V15_SIM_OK) {
            return ow_st;
        }
        if (cn_has_band) {
            if (exec_px > cn_upper_px) {
                exec_px = cn_upper_px;
            } else if (exec_px < cn_lower_px) {
                exec_px = cn_lower_px;
            }
        }
    }

    if (mutate_state) {
        ow_trans_q32 = local_ow_t;
        ow_perm_q32 = local_ow_p;
    }
    exec_px_out = exec_px;
    return V15_SIM_OK;
}

inline bool bar_intraday_low_breached_ssr(const V15BarInputV3 &bar, int64_t explicit_low_px,
                                          bool has_explicit_low) noexcept {
    if (bar.prev_close_px_i64 <= 0LL) {
        return false;
    }
    const i128 rhs = static_cast<i128>(bar.prev_close_px_i64) * 9;
    if (has_explicit_low && explicit_low_px > 0LL) {
        return (static_cast<i128>(explicit_low_px) * 10) <= rhs;
    }
    if (bar.ssr_low_flags == 1U) {
        return true;
    }
    if (bar.ssr_low_flags == 2U) {
        return false;
    }
    int64_t eff_low = 0LL;
    if (bar.open_px_i64 > 0LL && bar.close_px_i64 > 0LL) {
        eff_low = std::min(bar.open_px_i64, bar.close_px_i64);
    } else {
        eff_low = std::max(bar.open_px_i64, bar.close_px_i64);
    }
    if (eff_low <= 0LL) {
        return false;
    }
    return (static_cast<i128>(eff_low) * 10) <= rhs;
}

inline V15SimStatus apply_forced_close_trade_checked(
    V15AssetStateV3 &asset, const V15BarInputV3 &bar, V15TradeOutputV3 &trade, int64_t liq_qty,
    int64_t liq_px, uint32_t liq_reason, i128 &cash_femto, i128 &fees_femto, i128 &turnover_femto,
    i128 &mtm_femto, bool update_mtm) noexcept {
    if (liq_qty == 0LL) {
        return V15_SIM_OK;
    }
    const i128 notional = mul_i64_to_i128(liq_qty, liq_px);
    const u128 abs_notional = abs_i128_to_u128(notional);
    int64_t fee_rate_ppb = 0LL;
    const int64_t side_tax = (liq_qty > 0LL) ? bar.buy_tax_ppb : bar.sell_tax_ppb;
    if (!checked_add_i64(bar.commission_ppb, side_tax, fee_rate_ppb)) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    uint64_t tot_rate_u = static_cast<uint64_t>(fee_rate_ppb);
    if (asset.market_id == V15_MARKET_CRYPTO_24X7) {
        if (tot_rate_u > std::numeric_limits<uint64_t>::max() - CRYPTO_LIQ_FEE_PPB) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        tot_rate_u += CRYPTO_LIQ_FEE_PPB;
    }
    u128 fee_u = 0;
    if (!mul_div_u128_ppb(abs_notional, tot_rate_u, fee_u) ||
        fee_u > static_cast<u128>(I128_MAX)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    const i128 fee_i = static_cast<i128>(fee_u);
    int64_t new_qty = 0LL;
    if (!checked_add_i64(asset.qty_micro, liq_qty, new_qty) ||
        !checked_sub_i128(cash_femto, notional, cash_femto) ||
        !checked_sub_i128(cash_femto, fee_i, cash_femto) ||
        !checked_add_i128(fees_femto, fee_i, fees_femto) ||
        !checked_add_i128(turnover_femto, static_cast<i128>(abs_notional), turnover_femto)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (update_mtm) {
        if (!checked_add_i128(mtm_femto, notional, mtm_femto)) {
            return V15_SIM_ARITH_OVERFLOW;
        }
    }
    asset.qty_micro = new_qty;
    if (asset.market_id == V15_MARKET_CN_A) {
        if (new_qty == 0LL) {
            asset.locked_buy_qty_micro = 0LL;
            asset.sellable_start_micro = 0LL;
        } else if (liq_qty < 0LL) {
            const i128 rem_sell =
                static_cast<i128>(asset.sellable_start_micro) + static_cast<i128>(liq_qty);
            asset.sellable_start_micro = (rem_sell > 0) ? static_cast<int64_t>(rem_sell) : 0LL;
        }
    } else {
        asset.sellable_start_micro = new_qty;
    }

    // Additive trade receipt so Delta_qty * P_close - trade.notional_femto stays 0-femto exact!
    int64_t next_exec_qty = 0LL;
    i128 next_fee = 0;
    i128 next_notional = 0;
    if (!checked_add_i64(trade.exec_qty_micro, liq_qty, next_exec_qty) ||
        !checked_add_i128(trade.fee_femto.to_i128(), fee_i, next_fee) ||
        !checked_add_i128(trade.notional_femto.to_i128(), notional, next_notional)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (trade.exec_qty_micro == 0LL) {
        trade.exec_px_i64 = liq_px;
    }
    trade.exec_qty_micro = next_exec_qty;
    trade.fee_femto = V15I128Wire::from_i128(next_fee);
    trade.notional_femto = V15I128Wire::from_i128(next_notional);
    trade.reason = liq_reason;
    return V15_SIM_OK;
}

inline uint64_t exit_fee_ppb_for_asset_checked(const V15AssetStateV3 &asset,
                                               const V15BarInputV3 &bar,
                                               bool &ok_out) noexcept {
    int64_t base_ppb = 0LL;
    const int64_t side_tax = (asset.qty_micro > 0LL) ? bar.sell_tax_ppb : bar.buy_tax_ppb;
    if (!checked_add_i64(bar.commission_ppb, side_tax, base_ppb) || base_ppb < 0LL) {
        ok_out = false;
        return 0ULL;
    }
    uint64_t tot = static_cast<uint64_t>(base_ppb);
    if (asset.market_id == V15_MARKET_CRYPTO_24X7) {
        if (tot > std::numeric_limits<uint64_t>::max() - CRYPTO_LIQ_FEE_PPB) {
            ok_out = false;
            return 0ULL;
        }
        tot += CRYPTO_LIQ_FEE_PPB;
    }
    ok_out = true;
    return tot;
}

inline u128 ceil_notional_for_deficit_u128(u128 deficit, uint64_t net_rate_ppb) noexcept {
    if (net_rate_ppb == 0ULL) {
        return U128_MAX;
    }
    constexpr u128 PPB_U128 = static_cast<u128>(1'000'000'000ULL);
    if (deficit > U128_MAX / PPB_U128) {
        return U128_MAX;
    }
    return ceil_div_u128(deficit * PPB_U128, static_cast<u128>(net_rate_ppb));
}

inline uint64_t round_liq_qty_u64(const V15AssetStateV3 &asset, u128 want_q_u,
                                  uint64_t abs_q) noexcept {
    if (want_q_u == 0U || abs_q == 0ULL) {
        return 0ULL;
    }
    uint64_t close_abs =
        (want_q_u >= static_cast<u128>(abs_q)) ? abs_q : static_cast<uint64_t>(want_q_u);
    const uint64_t lot_u = static_cast<uint64_t>(
        (asset.lot_size_micro > 0LL)
            ? asset.lot_size_micro
            : ((asset.market_id == V15_MARKET_CN_A) ? QTY_MICRO_SCALE : 1LL));
    if (close_abs < abs_q && lot_u > 1ULL) {
        const uint64_t rem = close_abs % lot_u;
        if (rem != 0ULL) {
            const uint64_t bump = lot_u - rem;
            close_abs = (bump > abs_q - close_abs) ? abs_q : (close_abs + bump);
        }
    }
    if (asset.market_id == V15_MARKET_CN_A) {
        close_abs = static_cast<uint64_t>(cn_sellable_qty_micro(
            static_cast<int64_t>(close_abs), asset.sellable_start_micro, asset.lot_size_micro,
            asset.min_order_micro, asset.odd_lot_exit));
    }
    return close_abs;
}

inline V15SimStatus absorb_bankruptcy_checked(
    uint32_t n_assets, std::vector<V15AssetStateV3> &work_assets, const V15BarInputV3 *bars,
    const std::vector<int64_t> &liq_marks, std::vector<V15TradeOutputV3> &work_trades,
    uint32_t liq_reason, i128 &cash_femto, i128 &receivable_femto, i128 &fees_femto,
    i128 &turnover_femto, i128 &mtm_femto, i128 &ruin_writeoff_femto) noexcept {
    for (uint32_t i = 0U; i < n_assets; ++i) {
        auto &asset = work_assets[i];
        if (asset.qty_micro == 0LL) {
            continue;
        }
        int64_t px = liq_marks[i];
        if (px <= 0LL) {
            px = (bars[i].close_px_i64 > 0LL) ? bars[i].close_px_i64 : asset.last_valid_mark_px_i64;
        }
        if (px <= 0LL) {
            return V15_SIM_UNVALUED_HOLDING;
        }
        if (asset.qty_micro == std::numeric_limits<int64_t>::min()) {
            return V15_SIM_ARITH_OVERFLOW;
        }
        const int64_t liq_qty = -asset.qty_micro;
        const auto lst = apply_forced_close_trade_checked(
            asset, bars[i], work_trades[i], liq_qty, px, liq_reason, cash_femto, fees_femto,
            turnover_femto, mtm_femto, false);
        if (lst != V15_SIM_OK) {
            return lst;
        }
        asset.locked_buy_qty_micro = 0LL;
        asset.sellable_start_micro = 0LL;
    }
    // Clear unsettled dividend receivables and absorb remaining deficit so terminal NAV == 0 forever!
    for (uint32_t i = 0U; i < n_assets; ++i) {
        for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
            if (work_assets[i].div_receivables[k].corp_event_id != 0ULL &&
                work_assets[i].div_receivables[k].settled == 0U) {
                work_assets[i].div_receivables[k] = V15DividendReceivableSlot{};
            }
        }
    }
    i128 rem_eq = 0;
    if (!checked_add_i128(cash_femto, receivable_femto, rem_eq)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    i128 writeoff = 0;
    if (!checked_sub_i128(i128{0}, rem_eq, writeoff) ||
        !checked_add_i128(ruin_writeoff_femto, writeoff, ruin_writeoff_femto)) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    cash_femto = 0;
    receivable_femto = 0;
    mtm_femto = 0;
    return V15_SIM_OK;
}

} // namespace
} // namespace mars_titan::v15

extern "C" {

void v15_get_abi_layout(mars_titan::v15::V15AbiLayout *out_layout) {
    using namespace mars_titan::v15;
    if (out_layout == nullptr) {
        return;
    }
    out_layout->sizeof_i128_wire = static_cast<uint32_t>(sizeof(V15I128Wire));
    out_layout->alignof_i128_wire = static_cast<uint32_t>(alignof(V15I128Wire));
    out_layout->sizeof_div_slot = static_cast<uint32_t>(sizeof(V15DividendReceivableSlot));
    out_layout->alignof_div_slot = static_cast<uint32_t>(alignof(V15DividendReceivableSlot));
    out_layout->sizeof_corp_event_rec = static_cast<uint32_t>(sizeof(V15CorpEventRecord));
    out_layout->alignof_corp_event_rec = static_cast<uint32_t>(alignof(V15CorpEventRecord));
    out_layout->sizeof_flat_book = static_cast<uint32_t>(sizeof(V15FlatBookL2));
    out_layout->alignof_flat_book = static_cast<uint32_t>(alignof(V15FlatBookL2));
    out_layout->sizeof_asset_state = static_cast<uint32_t>(sizeof(V15AssetStateV3));
    out_layout->alignof_asset_state = static_cast<uint32_t>(alignof(V15AssetStateV3));
    out_layout->sizeof_bar_input = static_cast<uint32_t>(sizeof(V15BarInputV3));
    out_layout->alignof_bar_input = static_cast<uint32_t>(alignof(V15BarInputV3));
    out_layout->sizeof_account_state = static_cast<uint32_t>(sizeof(V15AccountStateV3));
    out_layout->alignof_account_state = static_cast<uint32_t>(alignof(V15AccountStateV3));
    out_layout->sizeof_trade_output = static_cast<uint32_t>(sizeof(V15TradeOutputV3));
    out_layout->alignof_trade_output = static_cast<uint32_t>(alignof(V15TradeOutputV3));
    out_layout->sizeof_step_config = static_cast<uint32_t>(sizeof(V15StepConfigV3));
    out_layout->alignof_step_config = static_cast<uint32_t>(alignof(V15StepConfigV3));
    out_layout->offsetof_book_extreme_px =
        static_cast<uint32_t>(offsetof(V15FlatBookL2, extreme_px_i64));
    out_layout->offsetof_asset_div_receivables =
        static_cast<uint32_t>(offsetof(V15AssetStateV3, div_receivables));
    out_layout->offsetof_asset_corp_history =
        static_cast<uint32_t>(offsetof(V15AssetStateV3, corp_event_history));
    out_layout->offsetof_asset_delisted_perm =
        static_cast<uint32_t>(offsetof(V15AssetStateV3, delisted_permanently));
    out_layout->offsetof_bar_tradability_bits =
        static_cast<uint32_t>(offsetof(V15BarInputV3, bar_tradability_bits));
    out_layout->offsetof_account_last_avail_ts =
        static_cast<uint32_t>(offsetof(V15AccountStateV3, last_committed_avail_ts_ns));
    out_layout->offsetof_account_next_step_idx =
        static_cast<uint32_t>(offsetof(V15AccountStateV3, next_philox_step_idx));
    out_layout->offsetof_trade_reason = static_cast<uint32_t>(offsetof(V15TradeOutputV3, reason));
    out_layout->offsetof_cfg_strict_overflow =
        static_cast<uint32_t>(offsetof(V15StepConfigV3, strict_depl_overflow));
    out_layout->reserved = 0U;
}

int32_t v15_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0,
                          uint32_t k1, uint32_t out[4]) {
    if (out == nullptr) {
        return mars_titan::v15::V15_SIM_INVALID_ARGUMENT;
    }
    const auto res = mars_titan::v15::philox4x32_10_raw({c0, c1, c2, c3}, {k0, k1});
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = res[i];
    }
    return mars_titan::v15::V15_SIM_OK;
}

int32_t v15_philox4x32_10_world(uint32_t world_seed, uint32_t env_id, uint32_t step_idx,
                                int64_t asset_uid, uint8_t event_kind, uint32_t event_ordinal,
                                uint32_t out[4]) {
    if (out == nullptr) {
        return mars_titan::v15::V15_SIM_INVALID_ARGUMENT;
    }
    std::array<uint32_t, 4> res{};
    const auto st = mars_titan::v15::philox4x32_10_world(world_seed, env_id, step_idx, asset_uid,
                                                         event_kind, event_ordinal, res);
    if (st != mars_titan::v15::V15_SIM_OK) {
        return st;
    }
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = res[i];
    }
    return mars_titan::v15::V15_SIM_OK;
}

int32_t v15_isqrt_muldiv_u256(uint64_t num_lo, uint64_t num_hi, uint32_t shift, uint64_t den_lo,
                              uint64_t den_hi, uint8_t round_nearest, uint64_t *out_lo,
                              uint64_t *out_hi) {
    using namespace mars_titan::v15;
    if (out_lo == nullptr || out_hi == nullptr || round_nearest > 1U) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const u128 num = (static_cast<u128>(num_hi) << 64U) | static_cast<u128>(num_lo);
    const u128 den = (static_cast<u128>(den_hi) << 64U) | static_cast<u128>(den_lo);
    u128 res = 0;
    const auto st = isqrt_muldiv_u256(num, shift, den, round_nearest != 0U, res);
    if (st != V15_SIM_OK) {
        return st;
    }
    *out_lo = static_cast<uint64_t>(res);
    *out_hi = static_cast<uint64_t>(res >> 64U);
    return V15_SIM_OK;
}

uint64_t v15_exp_neg_q32(uint64_t x_q32) { return mars_titan::v15::exp_neg_q32(x_q32); }

void v15_dd64_sum(const double *values, size_t count, double *out_hi, double *out_lo) {
    using namespace mars_titan::v15;
    if (values == nullptr || out_hi == nullptr || out_lo == nullptr) {
        return;
    }
    const DD64 res = dd64_sum_span(values, count);
    *out_hi = res.hi;
    *out_lo = res.lo;
}

void v15_dd64_two_prod(double a, double b, double *out_hi, double *out_lo) {
    using namespace mars_titan::v15;
    if (out_hi == nullptr || out_lo == nullptr) {
        return;
    }
    const DD64 res = DD64::two_prod(a, b);
    *out_hi = res.hi;
    *out_lo = res.lo;
}

void v15_dd64_mul(double a_hi, double a_lo, double b_hi, double b_lo, double *out_hi,
                  double *out_lo) {
    using namespace mars_titan::v15;
    if (out_hi == nullptr || out_lo == nullptr) {
        return;
    }
    const DD64 res = DD64::mul(DD64{a_hi, a_lo}, DD64{b_hi, b_lo});
    *out_hi = res.hi;
    *out_lo = res.lo;
}

int32_t v15_book_purge_crossed_overflow(mars_titan::v15::V15FlatBookL2 *book, int64_t market_px_i64,
                                        int64_t now_ts_ns) {
    using namespace mars_titan::v15;
    if (book == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    return book_purge_crossed_overflow(*book, market_px_i64, now_ts_ns);
}

int32_t v15_book_query_and_deplete(mars_titan::v15::V15FlatBookL2 *book, uint8_t side,
                                   int64_t price_tick_i64, int64_t v_tape_i64, int64_t now_ts_ns,
                                   uint64_t rho_refill_q32, int64_t exec_fill_i64,
                                   uint8_t strict_overflow, int64_t *v_eff_out,
                                   int64_t *deducted_out) {
    using namespace mars_titan::v15;
    if (book == nullptr || v_eff_out == nullptr || deducted_out == nullptr ||
        strict_overflow > 1U) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    return book_query_and_deplete_level(*book, side, price_tick_i64, v_tape_i64, now_ts_ns,
                                        rho_refill_q32, exec_fill_i64, strict_overflow != 0U,
                                        *v_eff_out, *deducted_out);
}

int32_t v15_step_world_v3_ex(const mars_titan::v15::V15StepConfigV3 *cfg,
                             const mars_titan::v15::V15AssetStateV3 *prev_assets,
                             const mars_titan::v15::V15BarInputV3 *bars,
                             const int64_t *bar_low_px_i64,
                             const mars_titan::v15::V15AccountStateV3 *prev_account,
                             const mars_titan::v15::V15AccountExtV3 *prev_ext,
                             mars_titan::v15::V15FlatBookL2 *books,
                             mars_titan::v15::V15AssetStateV3 *next_assets,
                             mars_titan::v15::V15AccountStateV3 *next_account,
                             mars_titan::v15::V15AccountExtV3 *next_ext,
                             mars_titan::v15::V15TradeOutputV3 *trades) {
    using namespace mars_titan::v15;
    try {
    if (cfg == nullptr || prev_assets == nullptr || bars == nullptr || prev_account == nullptr ||
        next_assets == nullptr || next_account == nullptr || trades == nullptr) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    const uint32_t n_assets = cfg->n_assets;
    // 4B-P1-2 + S1-P2-13 + Phase 1: Enforce strict flag ranges & reject sentinel clocks!
    if (n_assets == 0U || is_ts_sentinel_i64(cfg->decision_ts_ns) ||
        is_ts_sentinel_i64(cfg->open_ts_ns) || is_ts_sentinel_i64(cfg->close_ts_ns) ||
        (prev_account->has_committed_avail_ts != 0U &&
         is_ts_sentinel_i64(prev_account->last_committed_avail_ts_ns)) ||
        cfg->open_ts_ns < cfg->decision_ts_ns ||
        cfg->close_ts_ns < cfg->open_ts_ns || cfg->strict_depl_overflow > 1U ||
        cfg->enforce_margin_and_bankruptcy > 1U || cfg->margin_mode > V15_MARGIN_CRYPTO_PERP ||
        cfg->max_leverage_x > 125U || cfg->ow_impact_mode > V15_OW_IMPACT_LINEAR_GATHERAL ||
        prev_account->cfg_strict_depl_overflow > 1U ||
        prev_account->has_committed_avail_ts > 1U ||
        prev_account->cfg_enforce_margin_and_bankruptcy > 1U ||
        prev_account->margin_mode > V15_MARGIN_CRYPTO_PERP ||
        prev_account->max_leverage_x > 125U || prev_account->is_bankrupt > 1U ||
        prev_account->margin_call_active > 1U ||
        prev_account->cfg_ow_impact_mode > V15_OW_IMPACT_LINEAR_GATHERAL) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    // Phase 1 Defect 3 + P0-1: Reject mid-episode mutation of committed margin / OW impact config
    // while preserving zero-initialized cfg inheritance for unmodified v15_rollout_soa.cpp.
    if (prev_account->has_committed_avail_ts != 0U) {
        if ((cfg->enforce_margin_and_bankruptcy == 1U &&
             prev_account->cfg_enforce_margin_and_bankruptcy == 0U) ||
            (cfg->margin_mode != V15_MARGIN_AUTO &&
             cfg->margin_mode != prev_account->margin_mode) ||
            (cfg->max_leverage_x != 0U && cfg->max_leverage_x != prev_account->max_leverage_x) ||
            (cfg->ow_impact_mode != prev_account->cfg_ow_impact_mode)) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    } else if (prev_account->cfg_ow_impact_mode != 0U &&
               cfg->ow_impact_mode != prev_account->cfg_ow_impact_mode) {
        // #345 Defect 2: Reject uncommitted initial_account mode conflict fail-closed on Step 0.
        return V15_SIM_INVALID_ARGUMENT;
    }
    std::size_t na_bytes = 0;
    std::size_t tr_bytes = 0;
    std::size_t bk_bytes = 0;
    if (__builtin_mul_overflow(static_cast<std::size_t>(n_assets), sizeof(V15AssetStateV3),
                               &na_bytes) ||
        __builtin_mul_overflow(static_cast<std::size_t>(n_assets), sizeof(V15TradeOutputV3),
                               &tr_bytes) ||
        (books != nullptr &&
         __builtin_mul_overflow(static_cast<std::size_t>(n_assets), sizeof(V15FlatBookL2),
                                &bk_bytes))) {
        return V15_SIM_ARITH_OVERFLOW;
    }
    if (ws_ranges_overlap(next_assets, na_bytes, trades, tr_bytes) ||
        ws_ranges_overlap(next_assets, na_bytes, next_account, sizeof(V15AccountStateV3)) ||
        ws_ranges_overlap(trades, tr_bytes, next_account, sizeof(V15AccountStateV3)) ||
        (books != nullptr &&
         (ws_ranges_overlap(books, bk_bytes, next_assets, na_bytes) ||
          ws_ranges_overlap(books, bk_bytes, trades, tr_bytes) ||
          ws_ranges_overlap(books, bk_bytes, next_account, sizeof(V15AccountStateV3)))) ||
        (next_ext != nullptr &&
         (ws_ranges_overlap(next_ext, sizeof(V15AccountExtV3), next_assets, na_bytes) ||
          ws_ranges_overlap(next_ext, sizeof(V15AccountExtV3), trades, tr_bytes) ||
          ws_ranges_overlap(next_ext, sizeof(V15AccountExtV3), next_account,
                            sizeof(V15AccountStateV3)) ||
          (books != nullptr &&
           ws_ranges_overlap(next_ext, sizeof(V15AccountExtV3), books, bk_bytes))))) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    // 9B-P1-9: Unconditionally reject reused/rewound Philox step_idx counter!
    if (static_cast<uint64_t>(cfg->step_idx) < prev_account->next_philox_step_idx) {
        return V15_SIM_INVALID_ARGUMENT;
    }
    // P0-6 + 10B-P0-2: Reject overlapping timestamps AND zero-advance repeated instant (close <= last)!
    if (prev_account->has_committed_avail_ts != 0U &&
        (cfg->decision_ts_ns < prev_account->last_committed_avail_ts_ns ||
         cfg->close_ts_ns <= prev_account->last_committed_avail_ts_ns)) {
        return V15_SIM_INVALID_ARGUMENT;
    }

    const bool strict_mode = (cfg->enforce_margin_and_bankruptcy != 0U) ||
                             (prev_account->cfg_enforce_margin_and_bankruptcy != 0U);
    const uint8_t eff_margin_mode =
        (cfg->margin_mode != 0U) ? cfg->margin_mode : prev_account->margin_mode;
    const uint8_t eff_max_lev =
        (cfg->max_leverage_x != 0U) ? cfg->max_leverage_x : prev_account->max_leverage_x;
    const uint8_t eff_ow_impact_mode = cfg->ow_impact_mode;
    V15StepConfigV3 eff_cfg = *cfg;
    eff_cfg.ow_impact_mode = eff_ow_impact_mode;

    // Working buffers for atomic rollback semantics on any arithmetic/counter/overflow error.
    std::vector<V15AssetStateV3> work_assets(prev_assets, prev_assets + n_assets);
    std::vector<V15TradeOutputV3> work_trades(n_assets);
    std::vector<V15FlatBookL2> work_books;
    if (books != nullptr) {
        work_books.assign(books, books + n_assets);
    }

    i128 cash_femto = prev_account->cash_femto.to_i128();
    i128 receivable_femto = prev_account->receivable_femto.to_i128();
    i128 fees_femto = prev_account->fees_femto.to_i128();
    i128 turnover_femto = prev_account->turnover_femto.to_i128();
    i128 impact_femto_total = prev_account->realized_impact_femto.to_i128();
    i128 mtm_femto = 0;

    i128 funding_pnl_femto = (prev_ext != nullptr) ? prev_ext->funding_pnl_femto.to_i128() : i128{0};
    i128 borrow_fees_femto = (prev_ext != nullptr) ? prev_ext->borrow_fees_femto.to_i128() : i128{0};
    i128 margin_interest_femto =
        (prev_ext != nullptr) ? prev_ext->margin_interest_femto.to_i128() : i128{0};
    i128 div_cash_femto = (prev_ext != nullptr) ? prev_ext->div_cash_femto.to_i128() : i128{0};
    i128 ruin_writeoff_femto =
        (prev_ext != nullptr) ? prev_ext->realized_ruin_writeoff_femto.to_i128() : i128{0};
    uint8_t is_bankrupt = strict_mode ? prev_account->is_bankrupt : 0U;
    uint8_t margin_call_active = 0U;

    // 11B-P1-2: Full 0..n_assets-1 INVALID_ARGUMENT preflight BEFORE INT64_MIN / execution
    std::unordered_set<int64_t> seen_asset_uids;
    seen_asset_uids.reserve(static_cast<std::size_t>(n_assets) * 2U);

    for (uint32_t i = 0U; i < n_assets; ++i) {
        const auto &asset = work_assets[i];
        const auto &bar = bars[i];

        if (!seen_asset_uids.insert(asset.asset_uid).second) {
            return V15_SIM_INVALID_ARGUMENT;
        }

        constexpr int64_t I64_MIN_V = std::numeric_limits<int64_t>::min();
        if (asset.market_id < V15_MARKET_US_EQ || asset.market_id > V15_MARKET_CRYPTO_24X7 ||
            asset.board_type > V15_CN_BOARD_IPO_UNLIMITED ||
            asset.qty_micro == I64_MIN_V || asset.ow_trans_q32 == I64_MIN_V ||
            asset.ow_perm_q32 == I64_MIN_V || bar.funding_rate_ppb == I64_MIN_V ||
            (bar.bar_tradability_bits & TRAD_BITS_RESERVED_MASK) != 0U ||
            (asset.tradability_bits & TRAD_BITS_RESERVED_MASK) != 0U ||
            asset.corp_event_history_count > CORP_EVENT_HISTORY_SLOTS ||
            ((asset.settled_range_lo == 0ULL) != (asset.settled_range_hi == 0ULL)) ||
            (asset.settled_range_lo != 0ULL && asset.settled_range_lo > asset.settled_range_hi) ||
            asset.odd_lot_exit > 1U || asset.delisted_permanently > 1U ||
            asset.mark_is_stale > 1U || bar.uptick_flag > 1U || bar.new_session_day > 1U ||
            bar.has_book_l2 > 1U || bar.has_contra_depth_at_limit > 1U || bar.allow_relist > 1U ||
            bar.ssr_low_flags > 2U ||
            (bar_low_px_i64 != nullptr && bar_low_px_i64[i] < 0LL) ||
            (books != nullptr && work_books[i].has_committed_ts > 1U) ||
            (bar.has_book_l2 != 0U && books == nullptr) ||
            asset.locked_buy_qty_micro < 0LL ||
            bar.adv_micro < 0LL || bar.sigma_q32 < 0LL || bar.dividend_px_i64 < 0LL ||
            bar.pay_dividend_px_i64 < 0LL || bar.delist_recovery_px_i64 < 0LL ||
            bar.borrow_rate_ppb < 0LL || bar.buy_tax_ppb < 0LL ||
            bar.sell_tax_ppb < 0LL || bar.commission_ppb < 0LL) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
            if (asset.div_receivables[k].settled > 1U) {
                return V15_SIM_INVALID_ARGUMENT;
            }
        }
        if (books != nullptr && book_has_negative_depletion(work_books[i])) {
            return V15_SIM_INVALID_ARGUMENT;
        }
        if (books != nullptr && bar.has_book_l2 != 0U &&
            book_has_future_timestamp(work_books[i], cfg->open_ts_ns)) {
            return V15_SIM_INVALID_ARGUMENT;
        }
    }

    if (!strict_mode) {
        // Legacy ABI mode: bit-for-bit preserved execution path (08152b1b... golden SHA-256)
        for (uint32_t i = 0U; i < n_assets; ++i) {
            auto &asset = work_assets[i];
            const auto &bar = bars[i];
            auto &trade = work_trades[i];
            trade = V15TradeOutputV3{0, 0, V15I128Wire{0, 0}, V15I128Wire{0, 0}, V15_EXEC_NO_ORDER, 0};

            if (bar.target_delta_qty_micro == std::numeric_limits<int64_t>::min()) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            bool bar_has_book_l2 = (bar.has_book_l2 != 0U);

            std::array<uint32_t, 4> prng_out{};
            const auto prng_st = philox4x32_10_world(cfg->world_seed, cfg->env_id, cfg->step_idx,
                                                     asset.asset_uid, 1U, 0U, prng_out);
            if (prng_st != V15_SIM_OK) {
                return prng_st;
            }
            trade.philox_w0 = prng_out[0];

            if (asset.delisted_permanently != 0U && bar.allow_relist != 0U) {
                if (asset.listing_epoch_id == std::numeric_limits<uint64_t>::max()) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                asset.delisted_permanently = 0U;
                asset.listing_epoch_id += 1ULL;
                asset.qty_micro = 0LL;
                asset.locked_buy_qty_micro = 0LL;
                asset.sellable_start_micro = 0LL;
                asset.ow_trans_q32 = 0LL;
                asset.ow_perm_q32 = 0LL;
                asset.last_valid_mark_px_i64 = 0LL;
                asset.mark_is_stale = 0U;
                asset.ssr_countdown = 0U;
                if (books != nullptr) {
                    work_books[i] = V15FlatBookL2{};
                    work_books[i].last_ts_ns = std::numeric_limits<int64_t>::min();
                }
                bar_has_book_l2 = false;
            }

            const i128 cash_before_div = cash_femto;
            const i128 recv_before_div = receivable_femto;
            const uint64_t eff_ex_id =
                (bar.dividend_px_i64 > 0LL)
                    ? (bar.ex_corp_event_id != 0ULL
                           ? bar.ex_corp_event_id
                           : make_auto_corp_event_id(cfg->open_ts_ns, bar.dividend_px_i64,
                                                     bar.currency_id))
                    : 0ULL;
            const bool same_bar_same_event =
                (eff_ex_id != 0ULL && eff_ex_id == bar.pay_corp_event_id);
            if (!same_bar_same_event) {
                const auto pst =
                    process_pay_dividend_checked(asset, bar, receivable_femto, cash_femto);
                if (pst != V15_SIM_OK) {
                    return pst;
                }
            }
            bool ex_div_applied = false;
            bool same_bar_settled = false;
            {
                const auto est = process_ex_dividend_checked(
                    asset, bar, cfg->open_ts_ns, receivable_femto, cash_femto, ex_div_applied,
                    same_bar_same_event, same_bar_settled);
                if (est != V15_SIM_OK) {
                    return est;
                }
            }
            if (same_bar_same_event && !same_bar_settled) {
                const auto pst =
                    process_pay_dividend_checked(asset, bar, receivable_femto, cash_femto);
                if (pst != V15_SIM_OK) {
                    return pst;
                }
            }
            if (next_ext != nullptr) {
                i128 dc = 0;
                i128 dr = 0;
                i128 dd = 0;
                if (!checked_sub_i128(cash_femto, cash_before_div, dc) ||
                    !checked_sub_i128(receivable_femto, recv_before_div, dr) ||
                    !checked_add_i128(dc, dr, dd) ||
                    !checked_add_i128(div_cash_femto, dd, div_cash_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            if (bar.new_session_day != 0U) {
                asset.locked_buy_qty_micro = 0LL;
            }
            if (asset.market_id == V15_MARKET_CN_A) {
                const i128 diff_qty = static_cast<i128>(asset.qty_micro) -
                                      static_cast<i128>(asset.locked_buy_qty_micro);
                if (diff_qty <= 0) {
                    asset.sellable_start_micro = 0LL;
                } else {
                    int64_t sellable_i64 = 0LL;
                    if (!narrow_i128_to_i64(diff_qty, sellable_i64)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    asset.sellable_start_micro = sellable_i64;
                }
            } else {
                asset.sellable_start_micro = asset.qty_micro;
            }

            asset.ow_trans_q32 =
                (eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL)
                    ? decay_i64_trunc_with_exp_neg(asset.ow_trans_q32, cfg->rho_ow_step_q32)
                    : decay_i64_with_exp_neg(asset.ow_trans_q32, cfg->rho_ow_step_q32);
            if (books != nullptr && bar_has_book_l2) {
                auto &bk = work_books[i];
                bk.ow_trans_q32 =
                    (eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL)
                        ? decay_i64_trunc_with_exp_neg(bk.ow_trans_q32, cfg->rho_ow_step_q32)
                        : decay_i64_with_exp_neg(bk.ow_trans_q32, cfg->rho_ow_step_q32);
                if (bar.open_px_i64 > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bar.open_px_i64, cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (bk.bid_px_i64[0] > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bk.bid_px_i64[0], cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (bk.ask_px_i64[0] > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bk.ask_px_i64[0], cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (book_is_unset_ts(bk) || cfg->open_ts_ns > bk.last_ts_ns) {
                    bk.last_ts_ns = cfg->open_ts_ns;
                }
                bk.has_committed_ts = 1U;
                std::memset(bk.reserved, 0, sizeof(bk.reserved));
            }

            uint16_t bits = bar.bar_tradability_bits;

            if (asset.delisted_permanently != 0U) {
                if (asset.qty_micro != 0LL) {
                    return V15_SIM_INVALID_ARGUMENT;
                }
                asset.tradability_bits = static_cast<uint16_t>(
                    (bits & ~static_cast<uint16_t>(TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC |
                                                   TRAD_BIT_SHORTABLE)) |
                    TRAD_BIT_DELIST_TERMINAL);
                trade.reason = V15_EXEC_DELISTED;
                continue;
            }
            if ((bits & TRAD_BIT_DELIST_TERMINAL) != 0U) {
                asset.delisted_permanently = 1U;
                asset.tradability_bits = bits;
                trade.reason = V15_EXEC_DELISTED;
                if (asset.qty_micro != 0LL) {
                    const int64_t rec_px =
                        bar.delist_recovery_px_i64 >= 0LL ? bar.delist_recovery_px_i64 : 0LL;
                    const i128 proceeds = mul_i64_to_i128(asset.qty_micro, rec_px);
                    if (!checked_add_i128(cash_femto, proceeds, cash_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    asset.qty_micro = 0LL;
                    asset.locked_buy_qty_micro = 0LL;
                    asset.sellable_start_micro = 0LL;
                }
                asset.last_valid_mark_px_i64 = 0LL;
                asset.mark_is_stale = 0U;
                continue;
            }

            int64_t cn_upper_px = std::numeric_limits<int64_t>::max();
            int64_t cn_lower_px = 0LL;
            bool cn_has_band = false;
            int64_t cn_limit_ask_depth = -1LL;
            int64_t cn_limit_bid_depth = -1LL;
            if (asset.market_id == V15_MARKET_CN_A && bar.prev_close_px_i64 > 0LL &&
                bar.open_px_i64 > 0LL) {
                if (!cn_causal_fen_limits(bar.prev_close_px_i64, asset.board_type, cn_upper_px,
                                          cn_lower_px)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                cn_has_band = true;
                if (bar.open_px_i64 >= cn_upper_px) {
                    bool has_contra = (bar.has_contra_depth_at_limit != 0U);
                    if (books != nullptr && bar_has_book_l2) {
                        int64_t depth = 0LL;
                        if (!book_contra_depth_inside_band(work_books[i], 1U, cn_lower_px,
                                                           cn_upper_px, cfg->open_ts_ns,
                                                           cfg->rho_refill_q32, depth)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        cn_limit_ask_depth = depth;
                        if (depth > 0LL) {
                            has_contra = true;
                        }
                    }
                    if (!has_contra) {
                        bits = static_cast<uint16_t>(bits | TRAD_BIT_LIMIT_UP);
                    }
                }
                if (bar.open_px_i64 <= cn_lower_px) {
                    bool has_contra = (bar.has_contra_depth_at_limit != 0U);
                    if (books != nullptr && bar_has_book_l2) {
                        int64_t depth = 0LL;
                        if (!book_contra_depth_inside_band(work_books[i], 0U, cn_lower_px,
                                                           cn_upper_px, cfg->open_ts_ns,
                                                           cfg->rho_refill_q32, depth)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        cn_limit_bid_depth = depth;
                        if (depth > 0LL) {
                            has_contra = true;
                        }
                    }
                    if (!has_contra) {
                        bits = static_cast<uint16_t>(bits | TRAD_BIT_LIMIT_DOWN);
                    }
                }
            }
            asset.tradability_bits = bits;

            int64_t desired = bar.target_delta_qty_micro;
            uint32_t exec_reason = (desired == 0LL) ? V15_EXEC_NO_ORDER : V15_EXEC_OK;

            if ((bits & TRAD_BIT_HALTED) != 0U) {
                desired = 0LL;
                exec_reason = V15_EXEC_HALTED;
            } else if (desired != 0LL && bar.open_px_i64 <= 0LL) {
                desired = 0LL;
                exec_reason = V15_EXEC_HALTED;
            } else if (desired > 0LL && (bits & TRAD_BIT_BUY_EXEC) == 0U) {
                desired = 0LL;
                exec_reason = V15_EXEC_SIDE_FORBIDDEN;
            } else if (desired < 0LL && (bits & TRAD_BIT_SELL_EXEC) == 0U) {
                desired = 0LL;
                exec_reason = V15_EXEC_SIDE_FORBIDDEN;
            } else if (desired != 0LL) {
                if (asset.market_id == V15_MARKET_CN_A) {
                    if (desired > 0LL && (bits & TRAD_BIT_LIMIT_UP) != 0U) {
                        desired = 0LL;
                        exec_reason = V15_EXEC_LIMIT_UP;
                    } else if (desired < 0LL && (bits & TRAD_BIT_LIMIT_DOWN) != 0U) {
                        desired = 0LL;
                        exec_reason = V15_EXEC_LIMIT_DOWN;
                    } else if (desired < 0LL) {
                        int64_t want_sell = static_cast<int64_t>(abs_i64_to_u64(desired));
                        if (cn_limit_bid_depth >= 0LL && want_sell > cn_limit_bid_depth) {
                            want_sell = cn_limit_bid_depth;
                            exec_reason = V15_EXEC_PARTIAL_CAP;
                        }
                        int64_t allowed_sell = want_sell;
                        if (want_sell > asset.sellable_start_micro) {
                            allowed_sell = asset.sellable_start_micro;
                            exec_reason = V15_EXEC_CN_T1_LOCKED;
                        }
                        const int64_t lot_sold = cn_sellable_qty_micro(
                            allowed_sell, asset.sellable_start_micro, asset.lot_size_micro,
                            asset.min_order_micro, asset.odd_lot_exit);
                        if (lot_sold == 0LL && exec_reason == V15_EXEC_OK) {
                            exec_reason = V15_EXEC_LOT_OR_MIN_REJECT;
                        }
                        desired = -lot_sold;
                    } else {
                        int64_t buy_cap = desired;
                        if (cn_limit_ask_depth >= 0LL && buy_cap > cn_limit_ask_depth) {
                            buy_cap = cn_limit_ask_depth;
                            exec_reason = V15_EXEC_PARTIAL_CAP;
                        }
                        const int64_t lot =
                            (asset.lot_size_micro > 0LL) ? asset.lot_size_micro : QTY_MICRO_SCALE;
                        int64_t rounded = (buy_cap / lot) * lot;
                        if (rounded < asset.min_order_micro) {
                            rounded = 0LL;
                        }
                        if (rounded == 0LL && exec_reason == V15_EXEC_OK) {
                            exec_reason = V15_EXEC_LOT_OR_MIN_REJECT;
                        }
                        desired = rounded;
                    }
                } else if (asset.market_id == V15_MARKET_US_EQ) {
                    const bool ssr_on =
                        ((bits & TRAD_BIT_SSR_ACTIVE) != 0U) || (asset.ssr_countdown > 0U);
                    if (ssr_on && bar.uptick_flag == 0U && desired < 0LL) {
                        const int64_t max_sell = asset.qty_micro > 0LL ? asset.qty_micro : 0LL;
                        const uint64_t want_sell_u = abs_i64_to_u64(desired);
                        if (want_sell_u > static_cast<uint64_t>(max_sell)) {
                            desired = -max_sell;
                            exec_reason = V15_EXEC_SSR_BLOCKED;
                        }
                    }
                }

                if (desired < 0LL && (bits & TRAD_BIT_SHORTABLE) == 0U) {
                    const i128 projected =
                        static_cast<i128>(asset.qty_micro) + static_cast<i128>(desired);
                    if (projected < 0) {
                        const int64_t max_close = (asset.qty_micro > 0LL) ? asset.qty_micro : 0LL;
                        desired = -max_close;
                        exec_reason = V15_EXEC_NOT_SHORTABLE;
                    }
                }

                if (desired != 0LL && bar.max_part_qty_micro > 0LL) {
                    const uint64_t abs_d = abs_i64_to_u64(desired);
                    if (abs_d > static_cast<uint64_t>(bar.max_part_qty_micro)) {
                        int64_t capped = bar.max_part_qty_micro;
                        if (asset.market_id == V15_MARKET_CN_A) {
                            const int64_t lot = (asset.lot_size_micro > 0LL)
                                                    ? asset.lot_size_micro
                                                    : QTY_MICRO_SCALE;
                            if (desired > 0LL) {
                                capped = (capped / lot) * lot;
                                if (capped < asset.min_order_micro) {
                                    capped = 0LL;
                                }
                            } else {
                                capped = cn_sellable_qty_micro(
                                    capped, asset.sellable_start_micro, asset.lot_size_micro,
                                    asset.min_order_micro, asset.odd_lot_exit);
                            }
                        }
                        desired = desired > 0LL ? capped : -capped;
                        if (exec_reason == V15_EXEC_OK) {
                            exec_reason = V15_EXEC_PARTIAL_CAP;
                        }
                    }
                }
            }

            if (desired != 0LL) {
                int64_t exec_px = bar.open_px_i64;
                V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[i] : nullptr;
                const auto fst = simulate_fill_px_checked(
                    eff_cfg, bar, desired, asset.qty_micro, asset.ow_trans_q32, asset.ow_perm_q32,
                    bk_ptr, bar_has_book_l2, cn_has_band, cn_lower_px, cn_upper_px, true, exec_px);
                if (fst != V15_SIM_OK) {
                    return fst;
                }

                const i128 notional = mul_i64_to_i128(desired, exec_px);
                const u128 abs_notional = abs_i128_to_u128(notional);
                int64_t fee_rate_ppb = 0LL;
                const int64_t side_tax = (desired > 0LL) ? bar.buy_tax_ppb : bar.sell_tax_ppb;
                if (!checked_add_i64(bar.commission_ppb, side_tax, fee_rate_ppb)) {
                    return V15_SIM_INVALID_ARGUMENT;
                }
                u128 fee_u = 0;
                if (!mul_div_u128_ppb(abs_notional, static_cast<uint64_t>(fee_rate_ppb), fee_u) ||
                    fee_u > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 fee_i = static_cast<i128>(fee_u);
                int64_t new_qty = 0LL;
                if (!checked_add_i64(asset.qty_micro, desired, new_qty) ||
                    !checked_sub_i128(cash_femto, notional, cash_femto) ||
                    !checked_sub_i128(cash_femto, fee_i, cash_femto) ||
                    !checked_add_i128(fees_femto, fee_i, fees_femto) ||
                    !checked_add_i128(turnover_femto, static_cast<i128>(abs_notional),
                                      turnover_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                asset.qty_micro = new_qty;

                if (asset.market_id == V15_MARKET_CN_A) {
                    if (desired > 0LL) {
                        if (!checked_add_i64(asset.locked_buy_qty_micro, desired,
                                             asset.locked_buy_qty_micro)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                    } else {
                        const i128 rem_sell = static_cast<i128>(asset.sellable_start_micro) +
                                              static_cast<i128>(desired);
                        asset.sellable_start_micro =
                            (rem_sell > 0) ? static_cast<int64_t>(rem_sell) : 0LL;
                    }
                } else {
                    asset.sellable_start_micro = asset.qty_micro;
                }

                const i128 px_diff = static_cast<i128>(exec_px) - static_cast<i128>(bar.open_px_i64);
                i128 impact_cost = 0;
                if (!checked_mul_i128(static_cast<i128>(desired), px_diff, impact_cost) ||
                    !checked_add_i128(impact_femto_total, impact_cost, impact_femto_total)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }

                if (exec_px > 0LL) {
                    asset.last_valid_mark_px_i64 = exec_px;
                }
                trade.exec_qty_micro = desired;
                trade.exec_px_i64 = exec_px;
                trade.fee_femto = V15I128Wire::from_i128(fee_i);
                trade.notional_femto = V15I128Wire::from_i128(notional);
            }
            trade.reason = exec_reason;

            int64_t effective_mark_px = 0LL;
            if (bar.close_px_i64 > 0LL) {
                effective_mark_px = bar.close_px_i64;
                asset.last_valid_mark_px_i64 = bar.close_px_i64;
                asset.mark_is_stale = 0U;
            } else if (asset.qty_micro != 0LL) {
                if (ex_div_applied && trade.exec_qty_micro == 0LL) {
                    if (bar.open_px_i64 > 0LL) {
                        effective_mark_px = bar.open_px_i64;
                        asset.last_valid_mark_px_i64 = bar.open_px_i64;
                        asset.mark_is_stale = 1U;
                    } else if (asset.last_valid_mark_px_i64 > 0LL) {
                        int64_t adj_px = 0LL;
                        if (!checked_sub_i64(asset.last_valid_mark_px_i64, bar.dividend_px_i64,
                                             adj_px) ||
                            adj_px <= 0LL) {
                            return V15_SIM_UNVALUED_HOLDING;
                        }
                        effective_mark_px = adj_px;
                        asset.last_valid_mark_px_i64 = adj_px;
                        asset.mark_is_stale = 1U;
                    } else {
                        return V15_SIM_UNVALUED_HOLDING;
                    }
                } else if (asset.last_valid_mark_px_i64 > 0LL) {
                    effective_mark_px = asset.last_valid_mark_px_i64;
                    asset.mark_is_stale = 1U;
                } else {
                    return V15_SIM_UNVALUED_HOLDING;
                }
            } else {
                effective_mark_px = 0LL;
                asset.mark_is_stale = 0U;
            }

            if (asset.qty_micro < 0LL && bar.borrow_rate_ppb > 0LL && effective_mark_px > 0LL) {
                const u128 short_notional =
                    abs_i128_to_u128(mul_i64_to_i128(asset.qty_micro, effective_mark_px));
                u128 borrow_u = 0;
                if (!mul_div_u128_ppb(short_notional, static_cast<uint64_t>(bar.borrow_rate_ppb),
                                      borrow_u) ||
                    borrow_u > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 borrow_i = static_cast<i128>(borrow_u);
                if (!checked_sub_i128(cash_femto, borrow_i, cash_femto) ||
                    !checked_add_i128(fees_femto, borrow_i, fees_femto) ||
                    !checked_add_i128(borrow_fees_femto, borrow_i, borrow_fees_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
            if (asset.market_id == V15_MARKET_CRYPTO_24X7 && asset.qty_micro != 0LL &&
                bar.funding_rate_ppb != 0LL && effective_mark_px > 0LL) {
                const i128 signed_notional = mul_i64_to_i128(asset.qty_micro, effective_mark_px);
                i128 funding_i = 0;
                if (!mul_div_i128_ppb(signed_notional, bar.funding_rate_ppb, funding_i)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                if (!checked_sub_i128(cash_femto, funding_i, cash_femto) ||
                    !checked_add_i128(fees_femto, funding_i, fees_femto) ||
                    !checked_add_i128(funding_pnl_femto, funding_i, funding_pnl_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            if (asset.market_id == V15_MARKET_US_EQ) {
                if (bar.new_session_day != 0U && asset.ssr_countdown > 0U) {
                    asset.ssr_countdown = static_cast<uint8_t>(asset.ssr_countdown - 1U);
                }
                if (bar.prev_close_px_i64 > 0LL && bar.close_px_i64 > 0LL) {
                    const i128 lhs = static_cast<i128>(bar.close_px_i64) * 10;
                    const i128 rhs = static_cast<i128>(bar.prev_close_px_i64) * 9;
                    if (lhs <= rhs) {
                        asset.ssr_countdown = 2U;
                    }
                }
            }

            if (asset.qty_micro != 0LL) {
                const i128 pos_val = mul_i64_to_i128(asset.qty_micro, effective_mark_px);
                if (!checked_add_i128(mtm_femto, pos_val, mtm_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }
    } else {
        // -------------------------------------------------------------------
        // Strict Phase 1 Mode: Real Buying Power / Margin / Absorbing Bankruptcy
        // / Intraday -10% SEC Rule 201 SSR (countdown=1) / Monotonic Fees
        // -------------------------------------------------------------------
        std::vector<uint8_t> bar_has_book(n_assets, 0U);
        std::vector<uint8_t> ex_div_flags(n_assets, 0U);
        std::vector<uint8_t> skip_delisted(n_assets, 0U);
        std::vector<uint8_t> cn_has_band_v(n_assets, 0U);
        std::vector<int64_t> cn_lower_v(n_assets, 0LL);
        std::vector<int64_t> cn_upper_v(n_assets, std::numeric_limits<int64_t>::max());
        std::vector<int64_t> cn_ask_depth_v(n_assets, -1LL);
        std::vector<int64_t> cn_bid_depth_v(n_assets, -1LL);
        std::vector<int64_t> pre_mark_v(n_assets, 0LL);
        std::vector<int64_t> close_mark_v(n_assets, 0LL);
        bool any_new_session_day = false;

        // Phase A: Session open prep across all assets (Philox, relist, dividends, T+1, OW, delist, CN limits)
        for (uint32_t i = 0U; i < n_assets; ++i) {
            auto &asset = work_assets[i];
            const auto &bar = bars[i];
            auto &trade = work_trades[i];
            trade = V15TradeOutputV3{0, 0, V15I128Wire{0, 0}, V15I128Wire{0, 0}, V15_EXEC_NO_ORDER, 0};

            if (bar.target_delta_qty_micro == std::numeric_limits<int64_t>::min()) {
                return V15_SIM_ARITH_OVERFLOW;
            }
            if (bar.new_session_day != 0U) {
                any_new_session_day = true;
            }
            bool bh_l2 = (bar.has_book_l2 != 0U);

            std::array<uint32_t, 4> prng_out{};
            const auto prng_st = philox4x32_10_world(cfg->world_seed, cfg->env_id, cfg->step_idx,
                                                     asset.asset_uid, 1U, 0U, prng_out);
            if (prng_st != V15_SIM_OK) {
                return prng_st;
            }
            trade.philox_w0 = prng_out[0];

            if (asset.delisted_permanently != 0U && bar.allow_relist != 0U) {
                if (asset.listing_epoch_id == std::numeric_limits<uint64_t>::max()) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                asset.delisted_permanently = 0U;
                asset.listing_epoch_id += 1ULL;
                asset.qty_micro = 0LL;
                asset.locked_buy_qty_micro = 0LL;
                asset.sellable_start_micro = 0LL;
                asset.ow_trans_q32 = 0LL;
                asset.ow_perm_q32 = 0LL;
                asset.last_valid_mark_px_i64 = 0LL;
                asset.mark_is_stale = 0U;
                asset.ssr_countdown = 0U;
                if (books != nullptr) {
                    work_books[i] = V15FlatBookL2{};
                    work_books[i].last_ts_ns = std::numeric_limits<int64_t>::min();
                }
                bh_l2 = false;
            }
            bar_has_book[i] = bh_l2 ? 1U : 0U;

            const i128 cash_before_div = cash_femto;
            const i128 recv_before_div = receivable_femto;
            const uint64_t eff_ex_id =
                (bar.dividend_px_i64 > 0LL)
                    ? (bar.ex_corp_event_id != 0ULL
                           ? bar.ex_corp_event_id
                           : make_auto_corp_event_id(cfg->open_ts_ns, bar.dividend_px_i64,
                                                     bar.currency_id))
                    : 0ULL;
            const bool same_bar_same_event =
                (eff_ex_id != 0ULL && eff_ex_id == bar.pay_corp_event_id);
            if (!same_bar_same_event) {
                const auto pst =
                    process_pay_dividend_checked(asset, bar, receivable_femto, cash_femto);
                if (pst != V15_SIM_OK) {
                    return pst;
                }
            }
            bool ex_div_applied = false;
            bool same_bar_settled = false;
            {
                const auto est = process_ex_dividend_checked(
                    asset, bar, cfg->open_ts_ns, receivable_femto, cash_femto, ex_div_applied,
                    same_bar_same_event, same_bar_settled);
                if (est != V15_SIM_OK) {
                    return est;
                }
            }
            if (same_bar_same_event && !same_bar_settled) {
                const auto pst =
                    process_pay_dividend_checked(asset, bar, receivable_femto, cash_femto);
                if (pst != V15_SIM_OK) {
                    return pst;
                }
            }
            ex_div_flags[i] = ex_div_applied ? 1U : 0U;
            {
                i128 dc = 0;
                i128 dr = 0;
                i128 dd = 0;
                if (!checked_sub_i128(cash_femto, cash_before_div, dc) ||
                    !checked_sub_i128(receivable_femto, recv_before_div, dr) ||
                    !checked_add_i128(dc, dr, dd) ||
                    !checked_add_i128(div_cash_femto, dd, div_cash_femto)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }

            if (bar.new_session_day != 0U) {
                asset.locked_buy_qty_micro = 0LL;
            }
            if (asset.market_id == V15_MARKET_CN_A) {
                const i128 diff_qty = static_cast<i128>(asset.qty_micro) -
                                      static_cast<i128>(asset.locked_buy_qty_micro);
                if (diff_qty <= 0) {
                    asset.sellable_start_micro = 0LL;
                } else {
                    int64_t sellable_i64 = 0LL;
                    if (!narrow_i128_to_i64(diff_qty, sellable_i64)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    asset.sellable_start_micro = sellable_i64;
                }
            } else {
                asset.sellable_start_micro = asset.qty_micro;
            }

            asset.ow_trans_q32 =
                (eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL)
                    ? decay_i64_trunc_with_exp_neg(asset.ow_trans_q32, cfg->rho_ow_step_q32)
                    : decay_i64_with_exp_neg(asset.ow_trans_q32, cfg->rho_ow_step_q32);
            if (books != nullptr && bh_l2) {
                auto &bk = work_books[i];
                bk.ow_trans_q32 =
                    (eff_ow_impact_mode == V15_OW_IMPACT_LINEAR_GATHERAL)
                        ? decay_i64_trunc_with_exp_neg(bk.ow_trans_q32, cfg->rho_ow_step_q32)
                        : decay_i64_with_exp_neg(bk.ow_trans_q32, cfg->rho_ow_step_q32);
                if (bar.open_px_i64 > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bar.open_px_i64, cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (bk.bid_px_i64[0] > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bk.bid_px_i64[0], cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (bk.ask_px_i64[0] > 0LL) {
                    const auto pst = book_purge_crossed_overflow(bk, bk.ask_px_i64[0], cfg->open_ts_ns);
                    if (pst != V15_SIM_OK) {
                        return pst;
                    }
                }
                if (book_is_unset_ts(bk) || cfg->open_ts_ns > bk.last_ts_ns) {
                    bk.last_ts_ns = cfg->open_ts_ns;
                }
                bk.has_committed_ts = 1U;
                std::memset(bk.reserved, 0, sizeof(bk.reserved));
            }

            uint16_t bits = bar.bar_tradability_bits;

            if (asset.delisted_permanently != 0U) {
                if (asset.qty_micro != 0LL) {
                    return V15_SIM_INVALID_ARGUMENT;
                }
                asset.tradability_bits = static_cast<uint16_t>(
                    (bits & ~static_cast<uint16_t>(TRAD_BIT_BUY_EXEC | TRAD_BIT_SELL_EXEC |
                                                   TRAD_BIT_SHORTABLE)) |
                    TRAD_BIT_DELIST_TERMINAL);
                trade.reason = V15_EXEC_DELISTED;
                skip_delisted[i] = 1U;
                continue;
            }
            if ((bits & TRAD_BIT_DELIST_TERMINAL) != 0U) {
                asset.delisted_permanently = 1U;
                asset.tradability_bits = bits;
                trade.reason = V15_EXEC_DELISTED;
                if (asset.qty_micro != 0LL) {
                    const int64_t rec_px =
                        bar.delist_recovery_px_i64 >= 0LL ? bar.delist_recovery_px_i64 : 0LL;
                    const i128 proceeds = mul_i64_to_i128(asset.qty_micro, rec_px);
                    if (!checked_add_i128(cash_femto, proceeds, cash_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    asset.qty_micro = 0LL;
                    asset.locked_buy_qty_micro = 0LL;
                    asset.sellable_start_micro = 0LL;
                }
                asset.last_valid_mark_px_i64 = 0LL;
                asset.mark_is_stale = 0U;
                skip_delisted[i] = 1U;
                continue;
            }

            if (asset.market_id == V15_MARKET_CN_A && bar.prev_close_px_i64 > 0LL &&
                bar.open_px_i64 > 0LL) {
                int64_t upper_px = std::numeric_limits<int64_t>::max();
                int64_t lower_px = 0LL;
                if (!cn_causal_fen_limits(bar.prev_close_px_i64, asset.board_type, upper_px,
                                          lower_px)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                cn_has_band_v[i] = 1U;
                cn_upper_v[i] = upper_px;
                cn_lower_v[i] = lower_px;
                if (bar.open_px_i64 >= upper_px) {
                    bool has_contra = (bar.has_contra_depth_at_limit != 0U);
                    if (books != nullptr && bh_l2) {
                        int64_t depth = 0LL;
                        if (!book_contra_depth_inside_band(work_books[i], 1U, lower_px, upper_px,
                                                           cfg->open_ts_ns, cfg->rho_refill_q32,
                                                           depth)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        cn_ask_depth_v[i] = depth;
                        if (depth > 0LL) {
                            has_contra = true;
                        }
                    }
                    if (!has_contra) {
                        bits = static_cast<uint16_t>(bits | TRAD_BIT_LIMIT_UP);
                    }
                }
                if (bar.open_px_i64 <= lower_px) {
                    bool has_contra = (bar.has_contra_depth_at_limit != 0U);
                    if (books != nullptr && bh_l2) {
                        int64_t depth = 0LL;
                        if (!book_contra_depth_inside_band(work_books[i], 0U, lower_px, upper_px,
                                                           cfg->open_ts_ns, cfg->rho_refill_q32,
                                                           depth)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        cn_bid_depth_v[i] = depth;
                        if (depth > 0LL) {
                            has_contra = true;
                        }
                    }
                    if (!has_contra) {
                        bits = static_cast<uint16_t>(bits | TRAD_BIT_LIMIT_DOWN);
                    }
                }
            }
            asset.tradability_bits = bits;

            int64_t pm = 0LL;
            if (bar.open_px_i64 > 0LL) {
                pm = bar.open_px_i64;
            } else if (bar.close_px_i64 > 0LL) {
                pm = bar.close_px_i64;
            } else if (asset.last_valid_mark_px_i64 > 0LL) {
                pm = asset.last_valid_mark_px_i64;
            } else if (bar.prev_close_px_i64 > 0LL) {
                pm = bar.prev_close_px_i64;
            }
            pre_mark_v[i] = pm;
        }

        // Phase A.5: Pre-Step Absorbing Bankruptcy Gate
        bool all_held_pre_valued = true;
        i128 pre_mtm = 0;
        for (uint32_t i = 0U; i < n_assets; ++i) {
            if (work_assets[i].qty_micro != 0LL) {
                if (pre_mark_v[i] <= 0LL) {
                    all_held_pre_valued = false;
                    break;
                }
                if (!checked_add_i128(pre_mtm, mul_i64_to_i128(work_assets[i].qty_micro, pre_mark_v[i]),
                                      pre_mtm)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
            }
        }
        i128 pre_equity = 0;
        if (!checked_add_i128(cash_femto, receivable_femto, pre_equity) ||
            !checked_add_i128(pre_equity, pre_mtm, pre_equity)) {
            return V15_SIM_ARITH_OVERFLOW;
        }

        if (is_bankrupt != 0U || (all_held_pre_valued && pre_equity <= 0)) {
            const bool newly_bankrupt = (is_bankrupt == 0U);
            is_bankrupt = 1U;
            margin_call_active = newly_bankrupt ? 1U : 0U;
            const auto ast = absorb_bankruptcy_checked(
                n_assets, work_assets, bars, pre_mark_v, work_trades, V15_EXEC_BANKRUPT_HALT,
                cash_femto, receivable_femto, fees_femto, turnover_femto, mtm_femto,
                ruin_writeoff_femto);
            if (ast != V15_SIM_OK) {
                return ast;
            }
            for (uint32_t i = 0U; i < n_assets; ++i) {
                auto &asset = work_assets[i];
                const auto &bar = bars[i];
                if (skip_delisted[i] != 0U) {
                    continue;
                }
                if (work_trades[i].exec_qty_micro == 0LL && bar.target_delta_qty_micro != 0LL) {
                    work_trades[i].reason = V15_EXEC_BANKRUPT_HALT;
                }
                if (bar.close_px_i64 > 0LL) {
                    asset.last_valid_mark_px_i64 = bar.close_px_i64;
                }
                asset.mark_is_stale = 0U;
                if (asset.market_id == V15_MARKET_US_EQ) {
                    const bool open_trig =
                        (bar.open_px_i64 > 0LL && bar.prev_close_px_i64 > 0LL &&
                         static_cast<i128>(bar.open_px_i64) * 10 <=
                             static_cast<i128>(bar.prev_close_px_i64) * 9);
                    const bool low_trig = bar_intraday_low_breached_ssr(
                        bar, (bar_low_px_i64 != nullptr) ? bar_low_px_i64[i] : 0LL,
                        bar_low_px_i64 != nullptr);
                    const bool close_trig =
                        (bar.prev_close_px_i64 > 0LL && bar.close_px_i64 > 0LL &&
                         static_cast<i128>(bar.close_px_i64) * 10 <=
                             static_cast<i128>(bar.prev_close_px_i64) * 9);
                    if (open_trig || low_trig || close_trig) {
                        asset.ssr_countdown = 1U;
                    } else if (bar.new_session_day != 0U && asset.ssr_countdown > 0U) {
                        asset.ssr_countdown = static_cast<uint8_t>(asset.ssr_countdown - 1U);
                    }
                }
            }
        } else {
            // Phase B1: Strictly Causal Open-of-Bar Orders, Buying Power & Execution (ALL assets)
            // Zero reads of close_px_i64 / low_px_i64 across any asset during open execution!
            std::vector<uint8_t> open_ssr_v(n_assets, 0U);
            for (uint32_t i = 0U; i < n_assets; ++i) {
                if (skip_delisted[i] != 0U) {
                    continue;
                }
                auto &asset = work_assets[i];
                const auto &bar = bars[i];
                auto &trade = work_trades[i];
                const uint16_t bits = asset.tradability_bits;
                const bool bh_l2 = (bar_has_book[i] != 0U);
                const bool cn_has_band = (cn_has_band_v[i] != 0U);
                const int64_t cn_lower_px = cn_lower_v[i];
                const int64_t cn_upper_px = cn_upper_v[i];
                const int64_t cn_limit_ask_depth = cn_ask_depth_v[i];
                const int64_t cn_limit_bid_depth = cn_bid_depth_v[i];

                const bool open_ssr_trig =
                    (asset.market_id == V15_MARKET_US_EQ && bar.open_px_i64 > 0LL &&
                     bar.prev_close_px_i64 > 0LL &&
                     static_cast<i128>(bar.open_px_i64) * 10 <=
                         static_cast<i128>(bar.prev_close_px_i64) * 9);
                open_ssr_v[i] = open_ssr_trig ? 1U : 0U;

                int64_t desired = bar.target_delta_qty_micro;
                uint32_t exec_reason = (desired == 0LL) ? V15_EXEC_NO_ORDER : V15_EXEC_OK;

                if ((bits & TRAD_BIT_HALTED) != 0U) {
                    desired = 0LL;
                    exec_reason = V15_EXEC_HALTED;
                } else if (desired != 0LL && bar.open_px_i64 <= 0LL) {
                    desired = 0LL;
                    exec_reason = V15_EXEC_HALTED;
                } else if (desired > 0LL && (bits & TRAD_BIT_BUY_EXEC) == 0U) {
                    desired = 0LL;
                    exec_reason = V15_EXEC_SIDE_FORBIDDEN;
                } else if (desired < 0LL && (bits & TRAD_BIT_SELL_EXEC) == 0U) {
                    desired = 0LL;
                    exec_reason = V15_EXEC_SIDE_FORBIDDEN;
                } else if (desired != 0LL) {
                    if (asset.market_id == V15_MARKET_CN_A) {
                        if (desired > 0LL && (bits & TRAD_BIT_LIMIT_UP) != 0U) {
                            desired = 0LL;
                            exec_reason = V15_EXEC_LIMIT_UP;
                        } else if (desired < 0LL && (bits & TRAD_BIT_LIMIT_DOWN) != 0U) {
                            desired = 0LL;
                            exec_reason = V15_EXEC_LIMIT_DOWN;
                        } else if (desired < 0LL) {
                            int64_t want_sell = static_cast<int64_t>(abs_i64_to_u64(desired));
                            if (cn_limit_bid_depth >= 0LL && want_sell > cn_limit_bid_depth) {
                                want_sell = cn_limit_bid_depth;
                                exec_reason = V15_EXEC_PARTIAL_CAP;
                            }
                            int64_t allowed_sell = want_sell;
                            if (want_sell > asset.sellable_start_micro) {
                                allowed_sell = asset.sellable_start_micro;
                                exec_reason = V15_EXEC_CN_T1_LOCKED;
                            }
                            const int64_t lot_sold = cn_sellable_qty_micro(
                                allowed_sell, asset.sellable_start_micro, asset.lot_size_micro,
                                asset.min_order_micro, asset.odd_lot_exit);
                            if (lot_sold == 0LL && exec_reason == V15_EXEC_OK) {
                                exec_reason = V15_EXEC_LOT_OR_MIN_REJECT;
                            }
                            desired = -lot_sold;
                        } else {
                            int64_t buy_cap = desired;
                            if (cn_limit_ask_depth >= 0LL && buy_cap > cn_limit_ask_depth) {
                                buy_cap = cn_limit_ask_depth;
                                exec_reason = V15_EXEC_PARTIAL_CAP;
                            }
                            const int64_t lot = (asset.lot_size_micro > 0LL)
                                                    ? asset.lot_size_micro
                                                    : QTY_MICRO_SCALE;
                            int64_t rounded = (buy_cap / lot) * lot;
                            if (rounded < asset.min_order_micro) {
                                rounded = 0LL;
                            }
                            if (rounded == 0LL && exec_reason == V15_EXEC_OK) {
                                exec_reason = V15_EXEC_LOT_OR_MIN_REJECT;
                            }
                            desired = rounded;
                        }
                    } else if (asset.market_id == V15_MARKET_US_EQ) {
                        const bool ssr_on = ((bits & TRAD_BIT_SSR_ACTIVE) != 0U) ||
                                            (asset.ssr_countdown > 0U) || open_ssr_trig;
                        if (ssr_on && bar.uptick_flag == 0U && desired < 0LL) {
                            const int64_t max_sell = asset.qty_micro > 0LL ? asset.qty_micro : 0LL;
                            const uint64_t want_sell_u = abs_i64_to_u64(desired);
                            if (want_sell_u > static_cast<uint64_t>(max_sell)) {
                                desired = -max_sell;
                                exec_reason = V15_EXEC_SSR_BLOCKED;
                            }
                        }
                    }

                    if (desired < 0LL && (bits & TRAD_BIT_SHORTABLE) == 0U) {
                        const i128 projected =
                            static_cast<i128>(asset.qty_micro) + static_cast<i128>(desired);
                        if (projected < 0) {
                            const int64_t max_close = (asset.qty_micro > 0LL) ? asset.qty_micro : 0LL;
                            desired = -max_close;
                            exec_reason = V15_EXEC_NOT_SHORTABLE;
                        }
                    }

                    if (desired != 0LL && bar.max_part_qty_micro > 0LL) {
                        const uint64_t abs_d = abs_i64_to_u64(desired);
                        if (abs_d > static_cast<uint64_t>(bar.max_part_qty_micro)) {
                            int64_t capped = bar.max_part_qty_micro;
                            if (asset.market_id == V15_MARKET_CN_A) {
                                const int64_t lot = (asset.lot_size_micro > 0LL)
                                                        ? asset.lot_size_micro
                                                        : QTY_MICRO_SCALE;
                                if (desired > 0LL) {
                                    capped = (capped / lot) * lot;
                                    if (capped < asset.min_order_micro) {
                                        capped = 0LL;
                                    }
                                } else {
                                    capped = cn_sellable_qty_micro(
                                        capped, asset.sellable_start_micro, asset.lot_size_micro,
                                        asset.min_order_micro, asset.odd_lot_exit);
                                }
                            }
                            desired = desired > 0LL ? capped : -capped;
                            if (exec_reason == V15_EXEC_OK) {
                                exec_reason = V15_EXEC_PARTIAL_CAP;
                            }
                        }
                    }
                }

                // Pre-Trade Buying Power & Initial Margin Gate (pure i128, zero floats)
                if (desired != 0LL && !is_strictly_risk_reducing(asset.qty_micro, desired)) {
                    const uint8_t asset_mode =
                        resolve_asset_margin_mode(eff_margin_mode, asset.market_id);
                    i128 other_mtm = 0;
                    u128 other_long[4] = {0, 0, 0, 0};
                    u128 other_short[4] = {0, 0, 0, 0};
                    for (uint32_t j = 0U; j < n_assets; ++j) {
                        if (j == i || work_assets[j].qty_micro == 0LL) {
                            continue;
                        }
                        const int64_t mj =
                            (pre_mark_v[j] > 0LL) ? pre_mark_v[j] : work_assets[j].last_valid_mark_px_i64;
                        if (mj <= 0LL) {
                            return V15_SIM_UNVALUED_HOLDING;
                        }
                        const i128 pv = mul_i64_to_i128(work_assets[j].qty_micro, mj);
                        if (!checked_add_i128(other_mtm, pv, other_mtm)) {
                            return V15_SIM_ARITH_OVERFLOW;
                        }
                        const uint8_t mk = work_assets[j].market_id;
                        const u128 apv = abs_i128_to_u128(pv);
                        if (work_assets[j].qty_micro > 0LL) {
                            if (!checked_add_u128(other_long[mk], apv, other_long[mk])) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                        } else {
                            if (!checked_add_u128(other_short[mk], apv, other_short[mk])) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                        }
                    }

                    V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[i] : nullptr;
                    auto eval_cand = [&](int64_t cand_delta, bool strict_ovf,
                                         bool &ok_out) noexcept -> V15SimStatus {
                        if (cand_delta == 0LL ||
                            is_strictly_risk_reducing(asset.qty_micro, cand_delta)) {
                            ok_out = true;
                            return V15_SIM_OK;
                        }
                        int64_t cand_q = 0LL;
                        if (!checked_add_i64(asset.qty_micro, cand_delta, cand_q)) {
                            if (strict_ovf) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        if (asset_mode == V15_MARGIN_CASH && cand_q < 0LL) {
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        int64_t c_px = bar.open_px_i64;
                        const auto pst = simulate_fill_px_checked(
                            eff_cfg, bar, cand_delta, asset.qty_micro, asset.ow_trans_q32,
                            asset.ow_perm_q32, bk_ptr, bh_l2, cn_has_band, cn_lower_px,
                            cn_upper_px, false, c_px);
                        if (pst != V15_SIM_OK) {
                            if (strict_ovf) {
                                return pst;
                            }
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        const i128 c_notional = mul_i64_to_i128(cand_delta, c_px);
                        const u128 c_abs_not = abs_i128_to_u128(c_notional);
                        int64_t fr_ppb = 0LL;
                        const int64_t stax = (cand_delta > 0LL) ? bar.buy_tax_ppb : bar.sell_tax_ppb;
                        if (!checked_add_i64(bar.commission_ppb, stax, fr_ppb)) {
                            return V15_SIM_INVALID_ARGUMENT;
                        }
                        u128 c_fee_u = 0;
                        if (!mul_div_u128_ppb(c_abs_not, static_cast<uint64_t>(fr_ppb), c_fee_u) ||
                            c_fee_u > static_cast<u128>(I128_MAX)) {
                            if (strict_ovf) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        const i128 c_fee = static_cast<i128>(c_fee_u);
                        i128 c_cash = 0;
                        if (!checked_sub_i128(cash_femto, c_notional, c_cash) ||
                            !checked_sub_i128(c_cash, c_fee, c_cash)) {
                            if (strict_ovf) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        const i128 c_pos_val = mul_i64_to_i128(cand_q, bar.open_px_i64);
                        i128 c_eq = 0;
                        if (!checked_add_i128(c_cash, receivable_femto, c_eq) ||
                            !checked_add_i128(c_eq, other_mtm, c_eq) ||
                            !checked_add_i128(c_eq, c_pos_val, c_eq)) {
                            if (strict_ovf) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        if (c_eq <= 0) {
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        if (asset_mode == V15_MARGIN_CASH) {
                            ok_out = (c_cash >= 0);
                            return V15_SIM_OK;
                        }
                        u128 tot_long[4] = {other_long[0], other_long[1], other_long[2],
                                            other_long[3]};
                        u128 tot_short[4] = {other_short[0], other_short[1], other_short[2],
                                             other_short[3]};
                        const u128 apv = abs_i128_to_u128(c_pos_val);
                        if (cand_q > 0LL) {
                            if (!checked_add_u128(tot_long[asset.market_id], apv,
                                                  tot_long[asset.market_id])) {
                                ok_out = false;
                                return V15_SIM_OK;
                            }
                        } else if (cand_q < 0LL) {
                            if (!checked_add_u128(tot_short[asset.market_id], apv,
                                                  tot_short[asset.market_id])) {
                                ok_out = false;
                                return V15_SIM_OK;
                            }
                        }
                        u128 init_req = 0;
                        u128 maint_req_unused = 0;
                        if (!compute_portfolio_margin_reqs_checked(
                                eff_margin_mode, eff_max_lev, tot_long, tot_short, init_req,
                                maint_req_unused)) {
                            ok_out = false;
                            return V15_SIM_OK;
                        }
                        ok_out = (static_cast<u128>(c_eq) >= init_req);
                        return V15_SIM_OK;
                    };

                    bool full_ok = false;
                    const auto full_st = eval_cand(desired, true, full_ok);
                    if (full_st != V15_SIM_OK) {
                        return full_st;
                    }
                    if (!full_ok) {
                        const bool is_buy = (desired > 0LL);
                        const uint64_t abs_des = abs_i64_to_u64(desired);
                        const uint64_t lot_u = static_cast<uint64_t>(
                            (asset.lot_size_micro > 0LL)
                                ? asset.lot_size_micro
                                : ((asset.market_id == V15_MARKET_CN_A) ? QTY_MICRO_SCALE : 1LL));
                        const uint64_t max_k = abs_des / lot_u;
                        uint64_t lo = 0ULL;
                        uint64_t hi = max_k;
                        uint64_t best_k = 0ULL;
                        while (lo <= hi) {
                            const uint64_t mid = lo + ((hi - lo) >> 1U);
                            if (mid == 0ULL) {
                                lo = 1ULL;
                                continue;
                            }
                            const uint64_t cand_abs = mid * lot_u;
                            if (cand_abs > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                                hi = mid - 1ULL;
                                continue;
                            }
                            const int64_t cand_d = is_buy ? static_cast<int64_t>(cand_abs)
                                                          : -static_cast<int64_t>(cand_abs);
                            bool mid_ok = false;
                            const auto mst = eval_cand(cand_d, false, mid_ok);
                            if (mst != V15_SIM_OK) {
                                return mst;
                            }
                            if (mid_ok) {
                                best_k = mid;
                                lo = mid + 1ULL;
                            } else {
                                if (mid == 0ULL) {
                                    break;
                                }
                                hi = mid - 1ULL;
                            }
                        }
                        uint64_t best_abs = best_k * lot_u;
                        if (asset.market_id == V15_MARKET_CN_A && best_abs > 0ULL) {
                            if (is_buy && best_abs < static_cast<uint64_t>(asset.min_order_micro)) {
                                best_abs = 0ULL;
                            } else if (!is_buy) {
                                best_abs = static_cast<uint64_t>(cn_sellable_qty_micro(
                                    static_cast<int64_t>(best_abs), asset.sellable_start_micro,
                                    asset.lot_size_micro, asset.min_order_micro,
                                    asset.odd_lot_exit));
                            }
                        } else if (best_abs == 0ULL &&
                                   ((asset.qty_micro > 0LL && !is_buy) ||
                                    (asset.qty_micro < 0LL && is_buy))) {
                            // Risk-reducing close floor when sign-flipping an odd-lot position
                            best_abs = std::min(abs_des, abs_i64_to_u64(asset.qty_micro));
                        }
                        desired = is_buy ? static_cast<int64_t>(best_abs)
                                         : -static_cast<int64_t>(best_abs);
                        exec_reason = V15_EXEC_INSUFFICIENT_BUYING_POWER;
                    }
                }

                if (desired != 0LL) {
                    int64_t exec_px = bar.open_px_i64;
                    V15FlatBookL2 *bk_ptr = (books != nullptr) ? &work_books[i] : nullptr;
                    const auto fst = simulate_fill_px_checked(
                        eff_cfg, bar, desired, asset.qty_micro, asset.ow_trans_q32,
                        asset.ow_perm_q32, bk_ptr, bh_l2, cn_has_band, cn_lower_px, cn_upper_px,
                        true, exec_px);
                    if (fst != V15_SIM_OK) {
                        return fst;
                    }

                    const i128 notional = mul_i64_to_i128(desired, exec_px);
                    const u128 abs_notional = abs_i128_to_u128(notional);
                    int64_t fee_rate_ppb = 0LL;
                    const int64_t side_tax = (desired > 0LL) ? bar.buy_tax_ppb : bar.sell_tax_ppb;
                    if (!checked_add_i64(bar.commission_ppb, side_tax, fee_rate_ppb)) {
                        return V15_SIM_INVALID_ARGUMENT;
                    }
                    u128 fee_u = 0;
                    if (!mul_div_u128_ppb(abs_notional, static_cast<uint64_t>(fee_rate_ppb),
                                          fee_u) ||
                        fee_u > static_cast<u128>(I128_MAX)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    const i128 fee_i = static_cast<i128>(fee_u);
                    int64_t new_qty = 0LL;
                    if (!checked_add_i64(asset.qty_micro, desired, new_qty) ||
                        !checked_sub_i128(cash_femto, notional, cash_femto) ||
                        !checked_sub_i128(cash_femto, fee_i, cash_femto) ||
                        !checked_add_i128(fees_femto, fee_i, fees_femto) ||
                        !checked_add_i128(turnover_femto, static_cast<i128>(abs_notional),
                                          turnover_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    asset.qty_micro = new_qty;

                    if (asset.market_id == V15_MARKET_CN_A) {
                        if (desired > 0LL) {
                            if (!checked_add_i64(asset.locked_buy_qty_micro, desired,
                                                 asset.locked_buy_qty_micro)) {
                                return V15_SIM_ARITH_OVERFLOW;
                            }
                        } else {
                            const i128 rem_sell = static_cast<i128>(asset.sellable_start_micro) +
                                                  static_cast<i128>(desired);
                            asset.sellable_start_micro =
                                (rem_sell > 0) ? static_cast<int64_t>(rem_sell) : 0LL;
                        }
                    } else {
                        asset.sellable_start_micro = asset.qty_micro;
                    }

                    const i128 px_diff =
                        static_cast<i128>(exec_px) - static_cast<i128>(bar.open_px_i64);
                    i128 impact_cost = 0;
                    if (!checked_mul_i128(static_cast<i128>(desired), px_diff, impact_cost) ||
                        !checked_add_i128(impact_femto_total, impact_cost, impact_femto_total)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }

                    if (exec_px > 0LL) {
                        asset.last_valid_mark_px_i64 = exec_px;
                    }
                    trade.exec_qty_micro = desired;
                    trade.exec_px_i64 = exec_px;
                    trade.fee_femto = V15I128Wire::from_i128(fee_i);
                    trade.notional_femto = V15I128Wire::from_i128(notional);
                }
                trade.reason = exec_reason;
            }

            // Phase B2: Close-of-Bar Mark, Short Borrow Fee, Separated Funding, Intraday SSR & MTM
            for (uint32_t i = 0U; i < n_assets; ++i) {
                if (skip_delisted[i] != 0U) {
                    continue;
                }
                auto &asset = work_assets[i];
                const auto &bar = bars[i];
                const auto &trade = work_trades[i];
                const bool open_ssr_trig = (open_ssr_v[i] != 0U);

                int64_t effective_mark_px = 0LL;
                if (bar.close_px_i64 > 0LL) {
                    effective_mark_px = bar.close_px_i64;
                    asset.last_valid_mark_px_i64 = bar.close_px_i64;
                    asset.mark_is_stale = 0U;
                } else if (asset.qty_micro != 0LL) {
                    if (ex_div_flags[i] != 0U && trade.exec_qty_micro == 0LL) {
                        if (bar.open_px_i64 > 0LL) {
                            effective_mark_px = bar.open_px_i64;
                            asset.last_valid_mark_px_i64 = bar.open_px_i64;
                            asset.mark_is_stale = 1U;
                        } else if (asset.last_valid_mark_px_i64 > 0LL) {
                            int64_t adj_px = 0LL;
                            if (!checked_sub_i64(asset.last_valid_mark_px_i64, bar.dividend_px_i64,
                                                 adj_px) ||
                                adj_px <= 0LL) {
                                return V15_SIM_UNVALUED_HOLDING;
                            }
                            effective_mark_px = adj_px;
                            asset.last_valid_mark_px_i64 = adj_px;
                            asset.mark_is_stale = 1U;
                        } else {
                            return V15_SIM_UNVALUED_HOLDING;
                        }
                    } else if (asset.last_valid_mark_px_i64 > 0LL) {
                        effective_mark_px = asset.last_valid_mark_px_i64;
                        asset.mark_is_stale = 1U;
                    } else {
                        return V15_SIM_UNVALUED_HOLDING;
                    }
                } else {
                    effective_mark_px = 0LL;
                    asset.mark_is_stale = 0U;
                }
                close_mark_v[i] = effective_mark_px;

                if (asset.qty_micro < 0LL && bar.borrow_rate_ppb > 0LL && effective_mark_px > 0LL) {
                    const u128 short_notional =
                        abs_i128_to_u128(mul_i64_to_i128(asset.qty_micro, effective_mark_px));
                    u128 borrow_u = 0;
                    if (!mul_div_u128_ppb(short_notional, static_cast<uint64_t>(bar.borrow_rate_ppb),
                                          borrow_u) ||
                        borrow_u > static_cast<u128>(I128_MAX)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    const i128 borrow_i = static_cast<i128>(borrow_u);
                    if (!checked_sub_i128(cash_femto, borrow_i, cash_femto) ||
                        !checked_add_i128(fees_femto, borrow_i, fees_femto) ||
                        !checked_add_i128(borrow_fees_femto, borrow_i, borrow_fees_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }

                // Signed perpetual funding: debits/credits cash & funding_pnl_femto; NEVER mutates fees_femto!
                if (asset.market_id == V15_MARKET_CRYPTO_24X7 && asset.qty_micro != 0LL &&
                    bar.funding_rate_ppb != 0LL && effective_mark_px > 0LL) {
                    const i128 signed_notional =
                        mul_i64_to_i128(asset.qty_micro, effective_mark_px);
                    i128 funding_i = 0;
                    if (!mul_div_i128_ppb(signed_notional, bar.funding_rate_ppb, funding_i)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                    if (!checked_sub_i128(cash_femto, funding_i, cash_femto) ||
                        !checked_add_i128(funding_pnl_femto, funding_i, funding_pnl_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }

                // Exact US SEC Rule 201 intraday -10% SSR (trigger day + 1 next trading day)
                if (asset.market_id == V15_MARKET_US_EQ) {
                    const bool low_trig = bar_intraday_low_breached_ssr(
                        bar, (bar_low_px_i64 != nullptr) ? bar_low_px_i64[i] : 0LL,
                        bar_low_px_i64 != nullptr);
                    const bool close_trig =
                        (bar.prev_close_px_i64 > 0LL && bar.close_px_i64 > 0LL &&
                         static_cast<i128>(bar.close_px_i64) * 10 <=
                             static_cast<i128>(bar.prev_close_px_i64) * 9);
                    if (open_ssr_trig || low_trig || close_trig) {
                        asset.ssr_countdown = 1U;
                    } else if (bar.new_session_day != 0U && asset.ssr_countdown > 0U) {
                        asset.ssr_countdown = static_cast<uint8_t>(asset.ssr_countdown - 1U);
                    }
                }

                if (asset.qty_micro != 0LL) {
                    const i128 pos_val = mul_i64_to_i128(asset.qty_micro, effective_mark_px);
                    if (!checked_add_i128(mtm_femto, pos_val, mtm_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
            }

            // Phase C: Margin Debit Financing Interest + Post-MTM Maintenance Liquidation / Bankruptcy
            if (cash_femto < 0 && any_new_session_day) {
                const u128 debit_u = abs_i128_to_u128(cash_femto);
                u128 int_u = 0;
                if (!mul_div_u128_ppb(debit_u, DEFAULT_MARGIN_DEBIT_DAILY_PPB, int_u) ||
                    int_u > static_cast<u128>(I128_MAX)) {
                    return V15_SIM_ARITH_OVERFLOW;
                }
                const i128 int_i = static_cast<i128>(int_u);
                if (int_i > 0) {
                    if (!checked_sub_i128(cash_femto, int_i, cash_femto) ||
                        !checked_add_i128(fees_femto, int_i, fees_femto) ||
                        !checked_add_i128(margin_interest_femto, int_i, margin_interest_femto)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
            }

            auto compute_post_maint = [&](i128 &eq_out, u128 &maint_out,
                                          u128 &crypto_gross_out, u128 l_mkt_out[4],
                                          u128 s_mkt_out[4]) noexcept -> bool {
                if (!checked_add_i128(cash_femto, receivable_femto, eq_out) ||
                    !checked_add_i128(eq_out, mtm_femto, eq_out)) {
                    return false;
                }
                for (uint32_t m = 0U; m < 4U; ++m) {
                    l_mkt_out[m] = 0;
                    s_mkt_out[m] = 0;
                }
                for (uint32_t j = 0U; j < n_assets; ++j) {
                    if (work_assets[j].qty_micro == 0LL) {
                        continue;
                    }
                    const u128 apv = abs_i128_to_u128(
                        mul_i64_to_i128(work_assets[j].qty_micro, close_mark_v[j]));
                    const uint8_t mk = work_assets[j].market_id;
                    if (work_assets[j].qty_micro > 0LL) {
                        if (!checked_add_u128(l_mkt_out[mk], apv, l_mkt_out[mk])) {
                            return false;
                        }
                    } else {
                        if (!checked_add_u128(s_mkt_out[mk], apv, s_mkt_out[mk])) {
                            return false;
                        }
                    }
                }
                if (!checked_add_u128(l_mkt_out[V15_MARKET_CRYPTO_24X7],
                                      s_mkt_out[V15_MARKET_CRYPTO_24X7], crypto_gross_out)) {
                    return false;
                }
                u128 init_unused = 0;
                return compute_portfolio_margin_reqs_checked(eff_margin_mode, eff_max_lev,
                                                             l_mkt_out, s_mkt_out, init_unused,
                                                             maint_out);
            };

            i128 post_eq = 0;
            u128 maint_req = 0;
            u128 crypto_gross = 0;
            u128 l_mkt[4] = {0, 0, 0, 0};
            u128 s_mkt[4] = {0, 0, 0, 0};
            if (!compute_post_maint(post_eq, maint_req, crypto_gross, l_mkt, s_mkt)) {
                return V15_SIM_ARITH_OVERFLOW;
            }

            if (post_eq <= 0) {
                is_bankrupt = 1U;
                margin_call_active = 1U;
                const auto ast = absorb_bankruptcy_checked(
                    n_assets, work_assets, bars, close_mark_v, work_trades,
                    V15_EXEC_MARGIN_LIQUIDATION, cash_femto, receivable_femto, fees_femto,
                    turnover_femto, mtm_femto, ruin_writeoff_femto);
                if (ast != V15_SIM_OK) {
                    return ast;
                }
            } else if (static_cast<u128>(post_eq) < maint_req) {
                margin_call_active = 1U;
                struct LiqCand {
                    u128 abs_notional;
                    int64_t asset_uid;
                    uint32_t idx;
                };
                const uint32_t max_rounds = 64U + 2U * n_assets;
                for (uint32_t round = 0U; round < max_rounds; ++round) {
                    if (post_eq <= 0 || static_cast<u128>(post_eq) >= maint_req) {
                        break;
                    }
                    std::vector<LiqCand> cands;
                    cands.reserve(n_assets);
                    for (uint32_t j = 0U; j < n_assets; ++j) {
                        const auto &aj = work_assets[j];
                        const uint8_t am = resolve_asset_margin_mode(eff_margin_mode, aj.market_id);
                        if (am == V15_MARGIN_CASH || aj.qty_micro == 0LL ||
                            skip_delisted[j] != 0U ||
                            (aj.tradability_bits & TRAD_BIT_HALTED) != 0U ||
                            bars[j].close_px_i64 <= 0LL || close_mark_v[j] <= 0LL) {
                            continue;
                        }
                        if (aj.market_id == V15_MARKET_CN_A && aj.sellable_start_micro <= 0LL) {
                            continue;
                        }
                        const uint64_t abs_q_j = abs_i64_to_u64(aj.qty_micro);
                        if (round_liq_qty_u64(aj, static_cast<u128>(abs_q_j), abs_q_j) == 0ULL) {
                            continue;
                        }
                        const u128 apv =
                            abs_i128_to_u128(mul_i64_to_i128(aj.qty_micro, close_mark_v[j]));
                        cands.push_back(LiqCand{apv, aj.asset_uid, j});
                    }
                    if (cands.empty()) {
                        break;
                    }
                    std::sort(cands.begin(), cands.end(),
                              [](const LiqCand &a, const LiqCand &b) noexcept {
                                  if (a.abs_notional != b.abs_notional) {
                                      return a.abs_notional > b.abs_notional;
                                  }
                                  return a.asset_uid < b.asset_uid;
                              });

                    const u128 deficit = maint_req - static_cast<u128>(post_eq);
                    bool progressed = false;

                    // Choose first actionable candidate (handling PM hedged pairs cleanly!)
                    for (std::size_t ci = 0U; ci < cands.size(); ++ci) {
                        const auto &c = cands[ci];
                        const uint8_t mk = work_assets[c.idx].market_id;
                        const uint8_t amode = resolve_asset_margin_mode(eff_margin_mode, mk);

                        if (amode == V15_MARGIN_PORTFOLIO) {
                            // Locate largest liquid long & short candidates in market mk
                            int32_t long_pos = -1;
                            int32_t short_pos = -1;
                            for (std::size_t k = 0U; k < cands.size(); ++k) {
                                if (work_assets[cands[k].idx].market_id != mk) {
                                    continue;
                                }
                                if (work_assets[cands[k].idx].qty_micro > 0LL && long_pos < 0) {
                                    long_pos = static_cast<int32_t>(k);
                                } else if (work_assets[cands[k].idx].qty_micro < 0LL &&
                                           short_pos < 0) {
                                    short_pos = static_cast<int32_t>(k);
                                }
                            }
                            const u128 L = l_mkt[mk];
                            const u128 S = s_mkt[mk];
                            const bool has_long = (long_pos >= 0);
                            const bool has_short = (short_pos >= 0);
                            const bool dom_long = (L > S);
                            const bool dom_short = (S > L);

                            // Sub-case PM-1: Unbalanced dominant side liquid -> reduce |L - S| first
                            if ((dom_long && has_long) || (dom_short && has_short)) {
                                const auto &cd =
                                    dom_long ? cands[static_cast<std::size_t>(long_pos)]
                                             : cands[static_cast<std::size_t>(short_pos)];
                                auto &ad = work_assets[cd.idx];
                                const int64_t px_d = close_mark_v[cd.idx];
                                const uint64_t lot_d = static_cast<uint64_t>(
                                    (ad.lot_size_micro > 0LL)
                                        ? ad.lot_size_micro
                                        : ((ad.market_id == V15_MARKET_CN_A) ? QTY_MICRO_SCALE
                                                                             : 1LL));
                                u128 one_lot_not_d = U128_MAX;
                                checked_mul_u128(static_cast<u128>(lot_d),
                                                 static_cast<u128>(px_d), one_lot_not_d);
                                const u128 imb = dom_long ? (L - S) : (S - L);
                                const bool opp_exists = dom_long ? has_short : has_long;
                                if (imb >= one_lot_not_d || !opp_exists) {
                                    bool ok_f = false;
                                    const uint64_t fee_ppb =
                                        exit_fee_ppb_for_asset_checked(ad, bars[cd.idx], ok_f);
                                    if (!ok_f) {
                                        return V15_SIM_INVALID_ARGUMENT;
                                    }
                                    const uint64_t abs_qd = abs_i64_to_u64(ad.qty_micro);
                                    constexpr uint64_t PM_NET_MMR_PPB = 150'000'000ULL;
                                    u128 want_q = 0;
                                    if (fee_ppb >= PM_NET_MMR_PPB || round >= 16U) {
                                        want_q = static_cast<u128>(abs_qd);
                                    } else {
                                        const u128 need_not = ceil_notional_for_deficit_u128(
                                            deficit, PM_NET_MMR_PPB - fee_ppb);
                                        if (opp_exists && need_not > imb) {
                                            // Exact floor lots to eliminate imbalance without flip
                                            const u128 k_lots = imb / one_lot_not_d;
                                            u128 q_fl = U128_MAX;
                                            checked_mul_u128(k_lots, static_cast<u128>(lot_d),
                                                             q_fl);
                                            want_q = q_fl;
                                        } else {
                                            want_q = ceil_div_u128(need_not,
                                                                   static_cast<u128>(px_d));
                                        }
                                        if (round >= 2U && !opp_exists &&
                                            want_q < static_cast<u128>(abs_qd)) {
                                            want_q = std::min(static_cast<u128>(abs_qd),
                                                              want_q * u128{2});
                                        }
                                    }
                                    const uint64_t close_abs =
                                        round_liq_qty_u64(ad, want_q, abs_qd);
                                    if (close_abs > 0ULL) {
                                        const int64_t lq =
                                            (ad.qty_micro > 0LL)
                                                ? -static_cast<int64_t>(close_abs)
                                                : static_cast<int64_t>(close_abs);
                                        const auto lst = apply_forced_close_trade_checked(
                                            ad, bars[cd.idx], work_trades[cd.idx], lq, px_d,
                                            V15_EXEC_MARGIN_LIQUIDATION, cash_femto, fees_femto,
                                            turnover_femto, mtm_femto, true);
                                        if (lst != V15_SIM_OK) {
                                            return lst;
                                        }
                                        progressed = true;
                                        break;
                                    }
                                }
                            }
                            // Sub-case PM-2: Balanced hedged pair -> step down BOTH legs together
                            if (has_long && has_short) {
                                const auto &cl = cands[static_cast<std::size_t>(long_pos)];
                                const auto &cs = cands[static_cast<std::size_t>(short_pos)];
                                auto &al = work_assets[cl.idx];
                                auto &as = work_assets[cs.idx];
                                const int64_t px_l = close_mark_v[cl.idx];
                                const int64_t px_s = close_mark_v[cs.idx];
                                const uint64_t abs_ql = abs_i64_to_u64(al.qty_micro);
                                const uint64_t abs_qs = abs_i64_to_u64(as.qty_micro);
                                bool ok_fl = false;
                                bool ok_fs = false;
                                const uint64_t fl =
                                    exit_fee_ppb_for_asset_checked(al, bars[cl.idx], ok_fl);
                                const uint64_t fs =
                                    exit_fee_ppb_for_asset_checked(as, bars[cs.idx], ok_fs);
                                if (!ok_fl || !ok_fs) {
                                    return V15_SIM_INVALID_ARGUMENT;
                                }
                                const u128 pair_fee_u =
                                    static_cast<u128>(fl) + static_cast<u128>(fs);
                                constexpr u128 PM_HEDGED_MMR_PPB = u128{100'000'000ULL};
                                u128 want_ql = 0;
                                u128 want_qs = 0;
                                if (pair_fee_u >= PM_HEDGED_MMR_PPB || round >= 16U) {
                                    want_ql = static_cast<u128>(abs_ql);
                                    want_qs = static_cast<u128>(abs_qs);
                                } else {
                                    const uint64_t net_pair_ppb =
                                        static_cast<uint64_t>(PM_HEDGED_MMR_PPB - pair_fee_u);
                                    u128 pair_not =
                                        ceil_notional_for_deficit_u128(deficit, net_pair_ppb);
                                    const u128 max_pair_not =
                                        std::min(cl.abs_notional, cs.abs_notional);
                                    if (round >= 1U) {
                                        const uint64_t lot_l = static_cast<uint64_t>(
                                            (al.lot_size_micro > 0LL)
                                                ? al.lot_size_micro
                                                : ((al.market_id == V15_MARKET_CN_A)
                                                       ? QTY_MICRO_SCALE
                                                       : 1LL));
                                        const uint64_t lot_s = static_cast<uint64_t>(
                                            (as.lot_size_micro > 0LL)
                                                ? as.lot_size_micro
                                                : ((as.market_id == V15_MARKET_CN_A)
                                                       ? QTY_MICRO_SCALE
                                                       : 1LL));
                                        u128 not_l1 = U128_MAX;
                                        u128 not_s1 = U128_MAX;
                                        checked_mul_u128(static_cast<u128>(lot_l),
                                                         static_cast<u128>(px_l), not_l1);
                                        checked_mul_u128(static_cast<u128>(lot_s),
                                                         static_cast<u128>(px_s), not_s1);
                                        const u128 pad = std::max(not_l1, not_s1);
                                        pair_not = (pair_not > U128_MAX - pad) ? U128_MAX
                                                                               : (pair_not + pad);
                                    }
                                    if (round >= 2U && pair_not < max_pair_not) {
                                        pair_not =
                                            (pair_not > max_pair_not / u128{2}) ? max_pair_not
                                                                                : (pair_not * u128{2});
                                    }
                                    if (pair_not > max_pair_not) {
                                        pair_not = max_pair_not;
                                    }
                                    want_ql = ceil_div_u128(pair_not, static_cast<u128>(px_l));
                                    want_qs = ceil_div_u128(pair_not, static_cast<u128>(px_s));
                                }
                                const uint64_t q_l = round_liq_qty_u64(al, want_ql, abs_ql);
                                const uint64_t q_s = round_liq_qty_u64(as, want_qs, abs_qs);
                                if (q_l > 0ULL) {
                                    const auto lst_l = apply_forced_close_trade_checked(
                                        al, bars[cl.idx], work_trades[cl.idx],
                                        -static_cast<int64_t>(q_l), px_l,
                                        V15_EXEC_MARGIN_LIQUIDATION, cash_femto, fees_femto,
                                        turnover_femto, mtm_femto, true);
                                    if (lst_l != V15_SIM_OK) {
                                        return lst_l;
                                    }
                                }
                                if (q_s > 0ULL) {
                                    const auto lst_s = apply_forced_close_trade_checked(
                                        as, bars[cs.idx], work_trades[cs.idx],
                                        static_cast<int64_t>(q_s), px_s,
                                        V15_EXEC_MARGIN_LIQUIDATION, cash_femto, fees_femto,
                                        turnover_femto, mtm_femto, true);
                                    if (lst_s != V15_SIM_OK) {
                                        return lst_s;
                                    }
                                }
                                if (q_l > 0ULL || q_s > 0ULL) {
                                    progressed = true;
                                    break;
                                }
                            }
                            // Strictly subordinate hedged leg while dominant side is halted:
                            // closing it would increase maint_req (+5% net), so skip to next cand.
                            continue;
                        }

                        // Single-leg Reg-T / Crypto-Perp liquidation
                        auto &aj = work_assets[c.idx];
                        const int64_t px = close_mark_v[c.idx];
                        const uint64_t abs_q = abs_i64_to_u64(aj.qty_micro);
                        bool ok_f = false;
                        const uint64_t fee_ppb =
                            exit_fee_ppb_for_asset_checked(aj, bars[c.idx], ok_f);
                        if (!ok_f) {
                            return V15_SIM_INVALID_ARGUMENT;
                        }
                        uint64_t mmr_ppb = 0ULL;
                        if (amode == V15_MARGIN_REG_T) {
                            mmr_ppb = (aj.qty_micro > 0LL) ? 250'000'000ULL : 300'000'000ULL;
                        } else if (amode == V15_MARGIN_CRYPTO_PERP) {
                            mmr_ppb = crypto_mmr_ppb(crypto_gross);
                        }
                        u128 want_q_u = 0;
                        if (fee_ppb >= mmr_ppb || round >= 16U) {
                            // Exit fee >= marginal MMR (e.g. Crypto Tier-1 0.4% vs 0.5% liq fee):
                            // partial close widens deficit; close full leg cleanly!
                            want_q_u = static_cast<u128>(abs_q);
                        } else {
                            const u128 target_not =
                                ceil_notional_for_deficit_u128(deficit, mmr_ppb - fee_ppb);
                            want_q_u = ceil_div_u128(target_not, static_cast<u128>(px));
                            if (amode == V15_MARGIN_CRYPTO_PERP) {
                                const u128 min_partial =
                                    ceil_div_u128(static_cast<u128>(abs_q), u128{4});
                                if (want_q_u < min_partial) {
                                    want_q_u = min_partial;
                                }
                            }
                            if (round >= 2U && want_q_u < static_cast<u128>(abs_q)) {
                                want_q_u = std::min(static_cast<u128>(abs_q),
                                                    want_q_u * u128{2});
                            }
                        }
                        const uint64_t close_abs = round_liq_qty_u64(aj, want_q_u, abs_q);
                        if (close_abs == 0ULL) {
                            continue;
                        }
                        const int64_t liq_qty = (aj.qty_micro > 0LL)
                                                    ? -static_cast<int64_t>(close_abs)
                                                    : static_cast<int64_t>(close_abs);
                        const auto lst = apply_forced_close_trade_checked(
                            aj, bars[c.idx], work_trades[c.idx], liq_qty, px,
                            V15_EXEC_MARGIN_LIQUIDATION, cash_femto, fees_femto, turnover_femto,
                            mtm_femto, true);
                        if (lst != V15_SIM_OK) {
                            return lst;
                        }
                        progressed = true;
                        break;
                    }

                    if (!progressed) {
                        break;
                    }
                    if (!compute_post_maint(post_eq, maint_req, crypto_gross, l_mkt, s_mkt)) {
                        return V15_SIM_ARITH_OVERFLOW;
                    }
                }
                if (post_eq <= 0) {
                    is_bankrupt = 1U;
                    const auto ast = absorb_bankruptcy_checked(
                        n_assets, work_assets, bars, close_mark_v, work_trades,
                        V15_EXEC_MARGIN_LIQUIDATION, cash_femto, receivable_femto, fees_femto,
                        turnover_femto, mtm_femto, ruin_writeoff_femto);
                    if (ast != V15_SIM_OK) {
                        return ast;
                    }
                }
            }
        }
    }

    i128 nav_femto = 0;
    if (!checked_add_i128(cash_femto, receivable_femto, nav_femto) ||
        !checked_add_i128(nav_femto, mtm_femto, nav_femto)) {
        return V15_SIM_ARITH_OVERFLOW;
    }

    // Atomic commit to outputs (7B-P2-2 + 8B-P2-2: zero ALL reserved[] bytes & inactive slots!)
    for (auto &wa : work_assets) {
        for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
            if (wa.div_receivables[k].corp_event_id == 0ULL) {
                wa.div_receivables[k] = V15DividendReceivableSlot{};
            } else {
                std::memset(wa.div_receivables[k].reserved, 0,
                            sizeof(wa.div_receivables[k].reserved));
            }
        }
        const uint32_t hcnt = std::min(wa.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS);
        for (uint32_t j = 0U; j < hcnt; ++j) {
            std::memset(wa.corp_event_history[j].reserved, 0,
                        sizeof(wa.corp_event_history[j].reserved));
        }
        for (uint32_t j = hcnt; j < CORP_EVENT_HISTORY_SLOTS; ++j) {
            wa.corp_event_history[j] = V15CorpEventRecord{};
        }
    }
    std::copy(work_assets.begin(), work_assets.end(), next_assets);
    std::copy(work_trades.begin(), work_trades.end(), trades);
    if (books != nullptr) {
        for (auto &bk : work_books) {
            std::memset(bk.reserved, 0, sizeof(bk.reserved));
        }
        std::copy(work_books.begin(), work_books.end(), books);
    }
    next_account->cash_femto = V15I128Wire::from_i128(cash_femto);
    next_account->receivable_femto = V15I128Wire::from_i128(receivable_femto);
    next_account->fees_femto = V15I128Wire::from_i128(fees_femto);
    next_account->turnover_femto = V15I128Wire::from_i128(turnover_femto);
    next_account->nav_femto = V15I128Wire::from_i128(nav_femto);
    next_account->realized_impact_femto = V15I128Wire::from_i128(impact_femto_total);
    next_account->last_committed_avail_ts_ns = cfg->close_ts_ns;
    next_account->next_philox_step_idx = static_cast<uint64_t>(cfg->step_idx) + 1ULL;
    next_account->cfg_rho_ow_step_q32 = cfg->rho_ow_step_q32;
    next_account->cfg_rho_refill_q32 = cfg->rho_refill_q32;
    next_account->cfg_ow_lambda_trans_q32 = cfg->ow_lambda_trans_q32;
    next_account->cfg_ow_lambda_perm_q32 = cfg->ow_lambda_perm_q32;
    next_account->cfg_world_seed = cfg->world_seed;
    next_account->cfg_env_id = cfg->env_id;
    next_account->cfg_strict_depl_overflow = cfg->strict_depl_overflow;
    next_account->has_committed_avail_ts = 1U;
    if (strict_mode) {
        next_account->cfg_enforce_margin_and_bankruptcy = 1U;
        next_account->margin_mode = eff_margin_mode;
        next_account->max_leverage_x = eff_max_lev;
        next_account->is_bankrupt = is_bankrupt;
        next_account->margin_call_active = margin_call_active;
    } else {
        next_account->cfg_enforce_margin_and_bankruptcy = 0U;
        next_account->margin_mode = 0U;
        next_account->max_leverage_x = 0U;
        next_account->is_bankrupt = 0U;
        next_account->margin_call_active = 0U;
    }
    next_account->cfg_ow_impact_mode = eff_ow_impact_mode;
    if (next_ext != nullptr) {
        next_ext->funding_pnl_femto = V15I128Wire::from_i128(funding_pnl_femto);
        next_ext->borrow_fees_femto = V15I128Wire::from_i128(borrow_fees_femto);
        next_ext->margin_interest_femto = V15I128Wire::from_i128(margin_interest_femto);
        next_ext->div_cash_femto = V15I128Wire::from_i128(div_cash_femto);
        next_ext->realized_ruin_writeoff_femto = V15I128Wire::from_i128(ruin_writeoff_femto);
    }
    return V15_SIM_OK;
    } catch (const std::bad_alloc &) {
        return V15_SIM_ALLOC_FAILED;
    } catch (...) {
        return V15_SIM_INTERNAL_ERROR;
    }
}

int32_t v15_step_world_v3(const mars_titan::v15::V15StepConfigV3 *cfg,
                          const mars_titan::v15::V15AssetStateV3 *prev_assets,
                          const mars_titan::v15::V15BarInputV3 *bars,
                          const mars_titan::v15::V15AccountStateV3 *prev_account,
                          mars_titan::v15::V15FlatBookL2 *books,
                          mars_titan::v15::V15AssetStateV3 *next_assets,
                          mars_titan::v15::V15AccountStateV3 *next_account,
                          mars_titan::v15::V15TradeOutputV3 *trades) {
    return v15_step_world_v3_ex(cfg, prev_assets, bars, nullptr, prev_account, nullptr, books,
                                next_assets, next_account, nullptr, trades);
}

int32_t mt_simulation_step_v3(const mars_titan::v15::V15StepConfigV3 *cfg,
                              const mars_titan::v15::V15AssetStateV3 *prev_assets,
                              const mars_titan::v15::V15BarInputV3 *bars,
                              const mars_titan::v15::V15AccountStateV3 *prev_account,
                              mars_titan::v15::V15FlatBookL2 *books,
                              mars_titan::v15::V15AssetStateV3 *next_assets,
                              mars_titan::v15::V15AccountStateV3 *next_account,
                              mars_titan::v15::V15TradeOutputV3 *trades) {
    return v15_step_world_v3(cfg, prev_assets, bars, prev_account, books, next_assets, next_account,
                             trades);
}

void v15_sha256_full_state_digest(uint32_t n_assets, const mars_titan::v15::V15AssetStateV3 *assets,
                                  const mars_titan::v15::V15AccountStateV3 *account,
                                  const mars_titan::v15::V15TradeOutputV3 *trades,
                                  const mars_titan::v15::V15FlatBookL2 *books,
                                  uint8_t out_digest[32]) {
    using namespace mars_titan::v15;
    if (out_digest == nullptr) {
        return;
    }
    Sha256 h;
    sha256_update_u32_le(h, n_assets);
    sha256_update_u8(h, account != nullptr ? 1U : 0U);
    if (account != nullptr) {
        sha256_update_i128_wire(h, account->cash_femto);
        sha256_update_i128_wire(h, account->receivable_femto);
        sha256_update_i128_wire(h, account->fees_femto);
        sha256_update_i128_wire(h, account->turnover_femto);
        sha256_update_i128_wire(h, account->nav_femto);
        sha256_update_i128_wire(h, account->realized_impact_femto);
        sha256_update_i64_le(h, account->last_committed_avail_ts_ns);
        sha256_update_u64_le(h, account->next_philox_step_idx);
        sha256_update_u64_le(h, account->cfg_rho_ow_step_q32);
        sha256_update_u64_le(h, account->cfg_rho_refill_q32);
        sha256_update_u64_le(h, account->cfg_ow_lambda_trans_q32);
        sha256_update_u64_le(h, account->cfg_ow_lambda_perm_q32);
        sha256_update_u32_le(h, account->cfg_world_seed);
        sha256_update_u32_le(h, account->cfg_env_id);
        sha256_update_u8(h, account->cfg_strict_depl_overflow);
        sha256_update_u8(h, account->has_committed_avail_ts);
        if (account->cfg_enforce_margin_and_bankruptcy != 0U) {
            sha256_update_u8(h, account->cfg_enforce_margin_and_bankruptcy);
            sha256_update_u8(h, account->margin_mode);
            sha256_update_u8(h, account->max_leverage_x);
            sha256_update_u8(h, account->is_bankrupt);
            sha256_update_u8(h, account->margin_call_active);
        }
        if (account->cfg_ow_impact_mode != 0U) {
            sha256_update_u8(h, account->cfg_ow_impact_mode);
        }
    }
    sha256_update_u8(h, books != nullptr ? 1U : 0U);
    for (uint32_t i = 0U; i < n_assets; ++i) {
        if (assets != nullptr) {
            const auto &a = assets[i];
            sha256_update_i64_le(h, a.asset_uid);
            sha256_update_i64_le(h, a.qty_micro);
            sha256_update_i64_le(h, a.locked_buy_qty_micro);
            sha256_update_i64_le(h, a.sellable_start_micro);
            sha256_update_i64_le(h, a.ow_trans_q32);
            sha256_update_i64_le(h, a.ow_perm_q32);
            sha256_update_i64_le(h, a.lot_size_micro);
            sha256_update_i64_le(h, a.min_order_micro);
            sha256_update_i64_le(h, a.last_valid_mark_px_i64);
            sha256_update_u64_le(h, a.listing_epoch_id);
            sha256_update_u64_le(h, a.settled_range_lo);
            sha256_update_u64_le(h, a.settled_range_hi);
            sha256_update_u32_le(h, a.settled_range_ccy);
            sha256_update_u16_le(h, a.tradability_bits);
            sha256_update_u8(h, a.market_id);
            sha256_update_u8(h, a.board_type);
            sha256_update_u8(h, a.odd_lot_exit);
            sha256_update_u8(h, a.ssr_countdown);
            sha256_update_u8(h, a.delisted_permanently);
            sha256_update_u8(h, a.mark_is_stale);
            for (uint32_t k = 0U; k < DIV_RECEIVABLE_SLOTS; ++k) {
                const auto &s = a.div_receivables[k];
                sha256_update_u64_le(h, s.corp_event_id);
                sha256_update_i64_le(h, s.ex_qty_micro);
                sha256_update_i64_le(h, s.per_share_px_i64);
                sha256_update_i128_wire(h, s.amount_femto);
                sha256_update_u32_le(h, s.currency_id);
                sha256_update_u8(h, s.settled);
            }
            const uint32_t hcnt = std::min(a.corp_event_history_count, CORP_EVENT_HISTORY_SLOTS);
            sha256_update_u32_le(h, hcnt);
            for (uint32_t j = 0U; j < hcnt; ++j) {
                const auto &r = a.corp_event_history[j];
                sha256_update_u64_le(h, r.corp_event_id);
                sha256_update_u32_le(h, r.currency_id);
                sha256_update_u8(h, r.kind_flags);
            }
        }
        if (trades != nullptr) {
            const auto &t = trades[i];
            sha256_update_i64_le(h, t.exec_qty_micro);
            sha256_update_i64_le(h, t.exec_px_i64);
            sha256_update_i128_wire(h, t.fee_femto);
            sha256_update_i128_wire(h, t.notional_femto);
            sha256_update_u32_le(h, t.reason);
            sha256_update_u32_le(h, t.philox_w0);
        }
        if (books != nullptr) {
            const auto &bk = books[i];
            for (uint32_t lv = 0U; lv < BOOK_MAX_LEVELS; ++lv) {
                sha256_update_i64_le(h, bk.bid_px_i64[lv]);
                sha256_update_i64_le(h, bk.bid_qty_i64[lv]);
                sha256_update_i64_le(h, bk.ask_px_i64[lv]);
                sha256_update_i64_le(h, bk.ask_qty_i64[lv]);
            }
            for (uint32_t s = 0U; s < DEPL_TABLE_SLOTS; ++s) {
                sha256_update_u64_le(h, bk.depl_key[s]);
                sha256_update_i64_le(h, bk.depl_qty_i64[s]);
                sha256_update_i64_le(h, bk.depl_ts_ns[s]);
            }
            for (uint32_t sd = 0U; sd < 2U; ++sd) {
                sha256_update_i64_le(h, bk.overflow_shadow_depl_i64[sd]);
                sha256_update_i64_le(h, bk.overflow_ts_ns[sd]);
                sha256_update_i64_le(h, bk.extreme_px_i64[sd]);
            }
            sha256_update_i64_le(h, bk.ow_trans_q32);
            sha256_update_i64_le(h, bk.ow_perm_q32);
            sha256_update_u64_le(h, bk.quote_seq_no);
            sha256_update_i64_le(h, bk.last_ts_ns);
            sha256_update_u8(h, bk.has_committed_ts);
        }
    }
    const auto digest = h.finalize();
    std::memcpy(out_digest, digest.data(), 32U);
}

void v15_sha256_state_digest(uint32_t n_assets, const mars_titan::v15::V15AssetStateV3 *assets,
                             const mars_titan::v15::V15AccountStateV3 *account,
                             const mars_titan::v15::V15TradeOutputV3 *trades,
                             uint8_t out_digest[32]) {
    v15_sha256_full_state_digest(n_assets, assets, account, trades, nullptr, out_digest);
}

} // extern "C"
