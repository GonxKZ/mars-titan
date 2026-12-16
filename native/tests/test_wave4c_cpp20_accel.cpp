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
    std::puts("V15_WAVE4C_CPP20_ACCEL_CTEST_OK");
    return 0;
}
