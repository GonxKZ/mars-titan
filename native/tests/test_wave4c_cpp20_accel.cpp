#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            return 1;                                                                         \
        }                                                                                     \
    } while (0)

extern "C" {
int32_t w4c_abi_version() noexcept;
int32_t w4c_primal_1d_l1_l2_box_fp64(
    int64_t n,
    const double* r_vec,
    const double* h_diag,
    const double* w_prev,
    const double* c1,
    double nu_shift,
    double mu_gross,
    const double* lo,
    const double* hi,
    double* out_w,
    double* out_sum_w,
    double* out_sum_abs_w
) noexcept;
int32_t w4c_solve_coupled_dual_l1_l2_box_fp64(
    int64_t n,
    const double* r_base,
    const double* h_diag,
    const double* w_live,
    const double* c1,
    const double* lo_solve,
    const double* hi_solve,
    const uint8_t* frozen,
    double eff_cap,
    double max_abs_w_hint,
    double dual_tol,
    int32_t is_dn_solve,
    double* out_w,
    double* out_nu_star,
    double* out_mu_star
) noexcept;
int32_t w4c_ow3_cross_energy_femto(
    int64_t n_factors,
    const int64_t* j_factor_k4,
    uint64_t* out_trans_lo,
    int64_t* out_trans_hi,
    uint64_t* out_total_lo,
    int64_t* out_total_hi
) noexcept;
int32_t w4c_ow3_cross_step_batch(
    int64_t n_assets,
    int64_t n_factors,
    const int64_t* j_in_k4,
    const int64_t* gamma_3,
    const int64_t* eta_sqrt_k4,
    const int64_t* open_px_i64,
    const int64_t* adv_micro,
    const int64_t* sigma_q32,
    const int64_t* b_tilde_q32_nk,
    const int64_t* q_filled_micro,
    int32_t apply_decay,
    int64_t* out_j_k4,
    int64_t* out_delta_px_i64,
    uint64_t* out_asset_work_lo,
    int64_t* out_asset_work_hi,
    uint64_t* out_total_work_lo,
    int64_t* out_total_work_hi,
    uint8_t* out_pullback_applied
) noexcept;
}

static __int128 from_u64_i64(uint64_t lo, int64_t hi) noexcept {
    return (static_cast<__int128>(hi) << 64) | static_cast<__int128>(lo);
}

int main() {
    REQUIRE(w4c_abi_version() == 20260401);

    // 1. Subnormal h=1e-320 must fail closed (kErrInvalidArg == -1) on both primal & dual!
    double z2[2] = {0.0, 0.0};
    double h_sub[2] = {1e-320, 1.0};
    double lo2[2] = {-0.1, -0.1};
    double hi2[2] = {0.1, 0.1};
    double ow2[2] = {0.0, 0.0};
    uint8_t frz2[2] = {0, 0};
    double nu = 99.0, mu = 99.0, sw = 0.0, sa = 0.0;

    REQUIRE(w4c_primal_1d_l1_l2_box_fp64(2, z2, h_sub, z2, z2, 0.0, 0.0, lo2, hi2, ow2, &sw, &sa) == -1);
    REQUIRE(w4c_solve_coupled_dual_l1_l2_box_fp64(2, z2, h_sub, z2, z2, lo2, hi2, frz2, 1.0, 0.1, 1e-11, 1, ow2, &nu, &mu) == -1);

    // 2. Invalid is_dn_solve=2 fails closed (-1); empty n=0 succeeds with nu=0, mu=0!
    double h_ok[2] = {1.0, 1.0};
    REQUIRE(w4c_solve_coupled_dual_l1_l2_box_fp64(2, z2, h_ok, z2, z2, lo2, hi2, frz2, 1.0, 0.1, 1e-11, 2, ow2, &nu, &mu) == -1);
    REQUIRE(w4c_solve_coupled_dual_l1_l2_box_fp64(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 1.0, 0.1, 1e-11, 1, nullptr, &nu, &mu) == 0);
    REQUIRE(nu == 0.0 && mu == 0.0);

    // 3. Large-scale N=15,000 coupled dollar-neutral + gross-cap dual solve with frozen legs!
    constexpr int64_t N = 15000;
    std::vector<double> rb(N), hd(N), wl(N, 0.0), c1(N, 0.0002), lo(N, -0.002), hi(N, 0.002), ow(N, 0.0);
    std::vector<uint8_t> frz(N, 0);
    for (int64_t i = 0; i < N; ++i) {
        rb[i] = static_cast<double>((i % 17) - 8) * 0.0015;
        hd[i] = 0.25 + static_cast<double>(i % 11) * 0.1;
        frz[i] = (i % 29 == 0) ? 1 : 0;
    }
    const int32_t rc = w4c_solve_coupled_dual_l1_l2_box_fp64(
        N, rb.data(), hd.data(), wl.data(), c1.data(), lo.data(), hi.data(), frz.data(),
        0.9, 0.002, 1e-11, 1, ow.data(), &nu, &mu
    );
    REQUIRE(rc == 0);
    double sum_w = 0.0, gross = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        REQUIRE(std::isfinite(ow[i]));
        if (frz[i] != 0) REQUIRE(ow[i] == wl[i]);
        REQUIRE(ow[i] >= lo[i] - 1e-15 && ow[i] <= hi[i] + 1e-15);
        sum_w += ow[i];
        gross += std::fabs(ow[i]);
    }
    REQUIRE(std::fabs(sum_w) <= 1e-9);
    REQUIRE(gross <= 0.9 + 1e-9);

    // 4. Wave 5 [E2] OW3-Cross: trunc_0 negative decay + heterogeneous 2-stock 500-step passivity!
    constexpr int64_t kQ32 = 1LL << 32;
    {
        int64_t j_in[8] = {0, -1, 0, 0, 0, 0, -3, 0};
        int64_t j_out[8] = {0};
        int64_t gam[3] = {kQ32 / 2, kQ32 / 2, kQ32 / 2};
        int64_t eta[8] = {kQ32 / 4, kQ32 / 2, kQ32 / 4, kQ32 / 4,
                          kQ32 / 4, kQ32 / 2, kQ32 / 4, kQ32 / 4};
        int64_t op[1] = {100LL * 1'000'000'000LL};
        int64_t adv[1] = {1'000'000LL * 1'000'000LL};
        int64_t sig[1] = {kQ32 / 50};
        int64_t bt[2] = {kQ32, 0};
        int64_t qz[1] = {0};
        int64_t dp[1] = {0};
        uint64_t aw_lo[1] = {0}, tw_lo = 0;
        int64_t aw_hi[1] = {0}, tw_hi = 0;
        uint8_t pb = 1;
        REQUIRE(w4c_ow3_cross_step_batch(1, 2, j_in, gam, eta, op, adv, sig, bt, qz, 1, j_out, dp,
                                         aw_lo, aw_hi, &tw_lo, &tw_hi, &pb) == 0);
        REQUIRE(j_out[1] == 0);   // trunc_0(-0.5) == 0
        REQUIRE(j_out[6] == -1);  // trunc_0(-1.5) == -1
        REQUIRE(tw_lo == 0 && tw_hi == 0 && pb == 0);
    }

    {
        constexpr int64_t Kf = 3;
        int64_t j_cur[Kf * 4] = {0};
        int64_t j_nxt[Kf * 4] = {0};
        int64_t gam[3] = {(kQ32 * 95) / 100, (kQ32 * 80) / 100, (kQ32 * 50) / 100};
        int64_t eta[Kf * 4]{};
        for (int64_t k = 0; k < Kf; ++k) {
            eta[k * 4 + 0] = kQ32 / 4;
            eta[k * 4 + 1] = kQ32 / 2;
            eta[k * 4 + 2] = kQ32 / 3;
            eta[k * 4 + 3] = kQ32 / 5;
        }
        int64_t op[2] = {10LL * 1'000'000'000LL, 1000LL * 1'000'000'000LL};
        int64_t adv[2] = {10'000LL * 1'000'000LL, 100'000'000LL * 1'000'000LL};
        int64_t sig[2] = {kQ32 / 25, kQ32 / 100};
        int64_t bt[6] = {kQ32, kQ32 / 2, -kQ32 / 3, kQ32, -kQ32 / 4, kQ32 / 2};
        const int64_t loop_q[4][2] = {
            {400LL * 1'000'000LL, 0},
            {0, 200'000LL * 1'000'000LL},
            {-400LL * 1'000'000LL, 0},
            {0, -200'000LL * 1'000'000LL},
        };
        __int128 cum_w = 0;
        for (int s = 0; s < 500; ++s) {
            int64_t dp[2] = {0};
            uint64_t aw_lo[2] = {0}, tw_lo = 0;
            int64_t aw_hi[2] = {0}, tw_hi = 0;
            uint8_t pb = 0;
            REQUIRE(w4c_ow3_cross_step_batch(2, Kf, j_cur, gam, eta, op, adv, sig, bt,
                                             loop_q[s & 3], 1, j_nxt, dp, aw_lo, aw_hi, &tw_lo,
                                             &tw_hi, &pb) == 0);
            const __int128 w0 = from_u64_i64(aw_lo[0], aw_hi[0]);
            const __int128 w1 = from_u64_i64(aw_lo[1], aw_hi[1]);
            const __int128 tw = from_u64_i64(tw_lo, tw_hi);
            REQUIRE(w0 + w1 == tw);
            cum_w += tw;
            for (int idx = 0; idx < Kf * 4; ++idx) j_cur[idx] = j_nxt[idx];
        }
        uint64_t etr_lo = 0, etot_lo = 0;
        int64_t etr_hi = 0, etot_hi = 0;
        REQUIRE(w4c_ow3_cross_energy_femto(Kf, j_cur, &etr_lo, &etr_hi, &etot_lo, &etot_hi) == 0);
        const __int128 e_tr = from_u64_i64(etr_lo, etr_hi);
        const __int128 e_tot = from_u64_i64(etot_lo, etot_hi);
        REQUIRE(cum_w > 0);
        REQUIRE(cum_w >= e_tot);
        REQUIRE(e_tot >= e_tr && e_tr >= 0);
    }

    // 5. Large-scale N = 15,300, K_f = 16 zero-heap OW3-Cross + exact permutation invariance!
    {
        constexpr int64_t N_BIG = 15300;
        constexpr int64_t K_BIG = 16;
        std::vector<int64_t> op(N_BIG), adv(N_BIG), sig(N_BIG), q(N_BIG), dp1(N_BIG), dp2(N_BIG);
        std::vector<int64_t> bt(N_BIG * K_BIG), bt_rev(N_BIG * K_BIG);
        std::vector<int64_t> op_rev(N_BIG), adv_rev(N_BIG), sig_rev(N_BIG), q_rev(N_BIG);
        std::vector<uint64_t> aw_lo(N_BIG);
        std::vector<int64_t> aw_hi(N_BIG);
        for (int64_t i = 0; i < N_BIG; ++i) {
            op[i] = (5LL + (i % 400)) * 1'000'000'000LL;
            adv[i] = (50'000LL + (i % 5000) * 1'000LL) * 1'000'000LL;
            sig[i] = (kQ32 * (10 + (i % 40))) / 1000;
            q[i] = ((i % 7) - 3) * 100LL * 1'000'000LL;
            for (int64_t k = 0; k < K_BIG; ++k) {
                bt[i * K_BIG + k] = (kQ32 * (((i + k * 7) % 11) - 5)) / 10;
            }
        }
        for (int64_t i = 0; i < N_BIG; ++i) {
            const int64_t r = N_BIG - 1 - i;
            op_rev[i] = op[r];
            adv_rev[i] = adv[r];
            sig_rev[i] = sig[r];
            q_rev[i] = q[r];
            for (int64_t k = 0; k < K_BIG; ++k) bt_rev[i * K_BIG + k] = bt[r * K_BIG + k];
        }
        int64_t j0[K_BIG * 4] = {0}, j1[K_BIG * 4] = {0}, j2[K_BIG * 4] = {0};
        int64_t gam[3] = {(kQ32 * 9) / 10, (kQ32 * 7) / 10, (kQ32 * 4) / 10};
        int64_t eta[K_BIG * 4]{};
        for (int64_t k = 0; k < K_BIG; ++k) {
            for (int m = 0; m < 4; ++m) eta[k * 4 + m] = kQ32 / (m + 2);
        }
        uint64_t tw1_lo = 0, tw2_lo = 0;
        int64_t tw1_hi = 0, tw2_hi = 0;
        uint8_t pb1 = 0, pb2 = 0;
        REQUIRE(w4c_ow3_cross_step_batch(N_BIG, K_BIG, j0, gam, eta, op.data(), adv.data(),
                                         sig.data(), bt.data(), q.data(), 1, j1, dp1.data(),
                                         aw_lo.data(), aw_hi.data(), &tw1_lo, &tw1_hi, &pb1) == 0);
        REQUIRE(w4c_ow3_cross_step_batch(N_BIG, K_BIG, j0, gam, eta, op_rev.data(), adv_rev.data(),
                                         sig_rev.data(), bt_rev.data(), q_rev.data(), 1, j2,
                                         dp2.data(), aw_lo.data(), aw_hi.data(), &tw2_lo, &tw2_hi,
                                         &pb2) == 0);
        for (int64_t idx = 0; idx < K_BIG * 4; ++idx) REQUIRE(j1[idx] == j2[idx]);
        REQUIRE(tw1_lo == tw2_lo && tw1_hi == tw2_hi);
        REQUIRE(from_u64_i64(tw1_lo, tw1_hi) > 0);
    }

    std::puts("V15_WAVE4C_CPP20_ACCEL_CTEST_OK");
    return 0;
}
