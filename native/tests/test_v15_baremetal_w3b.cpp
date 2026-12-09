#include "accurate_sum.hpp"
#include "v15_exact_math.hpp"
#include "v15_rollout_soa.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace mars_titan::v15;
using namespace mars_titan::v15::rollout;
using mars_titan::simulation::AccurateSum;
using mars_titan::simulation::CashMovements;

namespace {

int g_tests_passed = 0;

void require(bool cond, const char *msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

uint64_t f64_bits(double v) noexcept { return std::bit_cast<uint64_t>(v); }

void test_ieee754_bitmask_checks() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const double sub = std::numeric_limits<double>::denorm_min();
    const double dmax = std::numeric_limits<double>::max();
    const double dmin = std::numeric_limits<double>::min();

    require(!is_finite_f64_bits(qnan), "NaN non-finite");
    require(!is_finite_f64_bits(pinf), "+Inf non-finite");
    require(!is_finite_f64_bits(ninf), "-Inf non-finite");
    require(is_finite_f64_bits(0.0) && is_finite_f64_bits(-0.0), "+-0 finite");
    require(is_finite_f64_bits(sub) && is_finite_f64_bits(-sub), "subnormal finite");
    require(is_finite_f64_bits(dmax) && is_finite_f64_bits(dmin), "DBL_MAX/MIN finite");

    require(is_zero_f64_bits(0.0) && is_zero_f64_bits(-0.0), "+-0 zero");
    require(!is_zero_f64_bits(sub) && !is_zero_f64_bits(1.0), "nonzero not zero");

    require(is_safe_unscaled_f64_bits(0.0) && is_safe_unscaled_f64_bits(-0.0), "zero safe");
    require(!is_safe_unscaled_f64_bits(sub), "subnormal needs prescale");
    require(!is_safe_unscaled_f64_bits(dmax), "DBL_MAX needs prescale");
    require(!is_safe_unscaled_f64_bits(dmin), "DBL_MIN needs prescale");

    // Exact frexp boundary sweep: frexp(ldexp(0.75, e)) == e
    for (int e = -905; e <= 905; ++e) {
        const double v = std::ldexp(0.75, e);
        int fe = 0;
        std::frexp(v, &fe);
        require(fe == e, "frexp sanity");
        const bool expected_safe = (e >= -900 && e <= 900);
        require(is_safe_unscaled_f64_bits(v) == expected_safe,
                "bit-mask safe_exp exact match to frexp in [-900, 900]");
        require(is_safe_unscaled_f64_bits(-v) == expected_safe,
                "negative bit-mask safe_exp exact match");
    }

    // Product pair check: 0.0 * NaN must still flag nonfinite!
    uint32_t nf = 0U, ex = 0U;
    check_prod_pair_f64_bits(0.0, qnan, nf, ex);
    require(nf != 0U, "0.0 * NaN flags nonfinite");
    nf = 0U;
    ex = 0U;
    check_prod_pair_f64_bits(pinf, 0.0, nf, ex);
    require(nf != 0U, "Inf * 0.0 flags nonfinite");
    nf = 0U;
    ex = 0U;
    check_prod_pair_f64_bits(std::ldexp(0.75, 500), std::ldexp(0.75, 401), nf, ex);
    require(nf == 0U && ex != 0U, "product exp 901 flags extreme");
    nf = 0U;
    ex = 0U;
    check_prod_pair_f64_bits(std::ldexp(0.75, 500), std::ldexp(0.75, 400), nf, ex);
    require(nf == 0U && ex == 0U, "product exp 900 safe");

    std::cout << "[PASS] Zero-libm IEEE-754 bit-mask finiteness & safe-exponent checks\n";
    ++g_tests_passed;
}

void test_simd8_eft_dot_cross_isa_and_edge_cases() {
    // 1. Portable vs SIMD bit-exactness across diverse feature lengths
    for (uint32_t len : {0U, 1U, 3U, 7U, 8U, 9U, 15U, 16U, 63U, 64U, 255U, 256U, 257U, 513U}) {
        std::vector<double> a(len), b(len);
        for (uint32_t i = 0U; i < len; ++i) {
            a[i] = std::sin(static_cast<double>(i) * 0.13 + 0.7) * 17.25;
            b[i] = std::cos(static_cast<double>(i) * 0.29 - 0.3) * 3.125;
        }
        double out_simd = 0.0, out_port = 0.0;
        const double bias = 0.015625;
        require(v15_simd8_eft_dot_checked_f64(bias, a.data(), b.data(), len, 0U, &out_simd) ==
                    V15_SIM_OK,
                "simd8_eft_dot simd ok");
        require(v15_simd8_eft_dot_checked_f64(bias, a.data(), b.data(), len, 1U, &out_port) ==
                    V15_SIM_OK,
                "simd8_eft_dot portable ok");
        require(f64_bits(out_simd) == f64_bits(out_port),
                "0-ULP bit-exact parity between SIMD and Portable SIMD8-EFT dot!");
    }

    // 2. Catastrophic cancellation (1e16 + 0.25 - 1e16) AND within-lane cancellation
    {
        const double a3[3] = {1e16, 0.25, -1e16};
        const double b3[3] = {1.0, 1.0, 1.0};
        double v_s = 0.0, v_p = 0.0;
        require(v15_simd8_eft_dot_checked_f64(0.0, a3, b3, 3U, 0U, &v_s) == V15_SIM_OK, "3-cancel s");
        require(v15_simd8_eft_dot_checked_f64(0.0, a3, b3, 3U, 1U, &v_p) == V15_SIM_OK, "3-cancel p");
        require(v_s == 0.25 && f64_bits(v_s) == f64_bits(v_p), "exact 0.25 cancellation");

        std::array<double, 24> a24{}, b24{};
        b24.fill(1.0);
        a24[0] = 1e16;
        a24[8] = 1.75;
        a24[16] = -1e16;
        require(v15_simd8_eft_dot_checked_f64(0.0, a24.data(), b24.data(), 24U, 0U, &v_s) ==
                    V15_SIM_OK,
                "same-lane cancel s");
        require(v15_simd8_eft_dot_checked_f64(0.0, a24.data(), b24.data(), 24U, 1U, &v_p) ==
                    V15_SIM_OK,
                "same-lane cancel p");
        require(v_s == 1.75 && f64_bits(v_s) == f64_bits(v_p), "same-lane exact 1.75 cancellation");
    }

    // 3. Extreme dyadic prescaling (1e200 * 1e-200, 1e200 * 2e100, subnormal * 1e300)
    {
        const double a_ext[2] = {1e200, -1e200};
        const double b_ext[2] = {1e200, 1e200};
        double out_e = -1.0;
        require(v15_simd8_eft_dot_checked_f64(0.0, a_ext, b_ext, 2U, 0U, &out_e) == V15_SIM_OK,
                "dyadic prescale cancellation 1e400 - 1e400 == 0 ok");
        require(out_e == 0.0, "dyadic prescale exact 0.0");

        const double sub = std::ldexp(1.0, -1050);
        const double big = std::ldexp(1.0, 1000);
        double out_sub = 0.0;
        require(v15_simd8_eft_dot_checked_f64(0.0, &sub, &big, 1U, 0U, &out_sub) == V15_SIM_OK,
                "subnormal * 2^1000 ok");
        require(out_sub == std::ldexp(1.0, -50), "subnormal * 2^1000 == 2^-50 exact");
    }

    // 4. Fail-closed NaN / Inf / 0*NaN / misaligned pointer
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double zero = 0.0;
        double out_bad = 7.0;
        require(v15_simd8_eft_dot_checked_f64(0.0, &zero, &qnan, 1U, 0U, &out_bad) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "0.0 * NaN rejected");
        require(v15_simd8_eft_dot_checked_f64(qnan, &zero, &zero, 1U, 0U, &out_bad) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "NaN bias rejected");
        require(out_bad == 7.0, "out_val untouched on error");
    }

    std::cout << "[PASS] SIMD8-EFT checked dot (0-ULP SIMD==Portable, cancellation, dyadic, fail-closed)\n";
    ++g_tests_passed;
}

void test_krepro_eft_thread_invariance_and_kappa_5p8e17() {
    // 1. Extreme kappa = 5.8e17 cancellation counterexample (n = 262,144, exact sum = 2.0)
    //    65,536 terms of +2^43, 65,536 terms of -2^43, and 131,072 terms of 2^-16:
    //    sum(|x_i|) / |sum(x_i)| = (131072 * 2^43 + 2.0) / 2.0 = 5.7646e17 (~5.8e17)!
    //    Naive FP64 wipes out every 2^-16 term (gap 59 > 53 bits) -> returns 0.0 (100% loss!).
    {
        constexpr std::size_t N = 262'144U;
        std::vector<double> x(N, 0.0);
        const double big = std::ldexp(1.0, 43);   // 8.796093022208e12
        const double tiny = std::ldexp(1.0, -16); // 131,072 * 2^-16 == 2.0 exact!
        for (std::size_t i = 0U; i < N / 4U; ++i) {
            x[i] = big;
        }
        for (std::size_t i = N / 4U; i < (3U * N) / 4U; ++i) {
            x[i] = tiny;
        }
        for (std::size_t i = (3U * N) / 4U; i < N; ++i) {
            x[i] = -big;
        }
        // Verify naive FP64 fails completely (exact 0.0 = 100% cancellation loss!)
        double naive = 0.0;
        for (std::size_t i = 0U; i < N; ++i) {
            naive += x[i];
        }
        require(naive == 0.0, "sanity: naive FP64 returns 0.0 (100% loss) at kappa=5.8e17");

        // Also verify harder same-lane cancellation (all terms in lane 0: +2^43, tiny, -2^43)
        std::vector<double> x_same_lane(N, 0.0);
        x_same_lane[0] = big;
        for (std::size_t i = 8U; i < N - 8U; i += 8U) {
            x_same_lane[i] = std::ldexp(1.0, -14); // 32,766 terms
        }
        x_same_lane[N - 8U] = -big;
        double sl_hi = 0.0, sl_lo = 0.0;
        require(v15_krepro_eft_sum_f64(x_same_lane.data(), N, 4, 0U, &sl_hi, &sl_lo) == V15_SIM_OK,
                "same-lane kappa sum ok");
        const double expected_sl = 32766.0 * std::ldexp(1.0, -14);
        require((sl_hi + sl_lo) == expected_sl, "same-lane K-REPRO-EFT exact 0-ULP recovery!");

        // Verify K-REPRO-EFT recovers EXACT 2.000000000000000 (0 ULP!) across T=1,4,8,16 & SIMD==Portable!
        double ref_hi = 0.0, ref_lo = 0.0;
        require(v15_krepro_eft_sum_f64(x.data(), N, 1, 1U, &ref_hi, &ref_lo) == V15_SIM_OK,
                "krepro sum T=1 portable ok");
        require((ref_hi + ref_lo) == 2.0, "K-REPRO-EFT recovers exact 2.0 at kappa=5.8e17 (0 ULP!)");

        for (int32_t nt : {1, 4, 8, 16}) {
            for (uint8_t fp : {uint8_t{0U}, uint8_t{1U}}) {
                double hi = 0.0, lo = 0.0;
                require(v15_krepro_eft_sum_f64(x.data(), N, nt, fp, &hi, &lo) == V15_SIM_OK,
                        "krepro sum ok");
                require(f64_bits(hi) == f64_bits(ref_hi) && f64_bits(lo) == f64_bits(ref_lo),
                        "K-REPRO-EFT sum 0-ULP invariant across T=1/4/8/16 and Portable/SIMD!");
            }
        }

        // Also test K-REPRO-EFT dot with b[i] = 1.0 across T=1,4,8,16 & Portable/SIMD
        std::vector<double> ones(N, 1.0);
        double dref_hi = 0.0, dref_lo = 0.0;
        require(v15_krepro_eft_dot_f64(x.data(), ones.data(), N, 1, 1U, &dref_hi, &dref_lo) ==
                    V15_SIM_OK,
                "krepro dot T=1 portable ok");
        require((dref_hi + dref_lo) == 2.0, "K-REPRO-EFT dot recovers exact 2.0 at kappa=5.8e17");
        for (int32_t nt : {1, 4, 8, 16}) {
            for (uint8_t fp : {uint8_t{0U}, uint8_t{1U}}) {
                double hi = 0.0, lo = 0.0;
                require(v15_krepro_eft_dot_f64(x.data(), ones.data(), N, nt, fp, &hi, &lo) ==
                            V15_SIM_OK,
                        "krepro dot ok");
                require(f64_bits(hi) == f64_bits(dref_hi) && f64_bits(lo) == f64_bits(dref_lo),
                        "K-REPRO-EFT dot 0-ULP invariant across T=1/4/8/16 and Portable/SIMD!");
            }
        }
    }

    // 2. Non-power-of-two block counts (testing carry-stack == pairwise-tree 0-ULP equivalence!)
    for (std::size_t n : {1U, 7U, 255U, 256U, 257U, 769U, 16384U, 16385U, 50000U, 65537U}) {
        std::vector<double> a(n), b(n);
        for (std::size_t i = 0U; i < n; ++i) {
            a[i] = std::sin(static_cast<double>(i) * 0.017) * 1e5 + ((i & 1U) ? 1e-4 : -1e-4);
            b[i] = std::cos(static_cast<double>(i) * 0.031) * 3.7;
        }
        double sh1 = 0, sl1 = 0, sh8 = 0, sl8 = 0, sh16p = 0, sl16p = 0;
        require(v15_krepro_eft_sum_f64(a.data(), n, 1, 0U, &sh1, &sl1) == V15_SIM_OK, "sum1");
        require(v15_krepro_eft_sum_f64(a.data(), n, 8, 0U, &sh8, &sl8) == V15_SIM_OK, "sum8");
        require(v15_krepro_eft_sum_f64(a.data(), n, 16, 1U, &sh16p, &sl16p) == V15_SIM_OK, "sum16p");
        require(f64_bits(sh1) == f64_bits(sh8) && f64_bits(sl1) == f64_bits(sl8),
                "carry stack T=1 == pairwise tree T=8 0-ULP");
        require(f64_bits(sh1) == f64_bits(sh16p) && f64_bits(sl1) == f64_bits(sl16p),
                "SIMD T=1 == Portable T=16 0-ULP");

        double dh1 = 0, dl1 = 0, dh8 = 0, dl8 = 0;
        require(v15_krepro_eft_dot_f64(a.data(), b.data(), n, 1, 0U, &dh1, &dl1) == V15_SIM_OK,
                "dot1");
        require(v15_krepro_eft_dot_f64(a.data(), b.data(), n, 8, 1U, &dh8, &dl8) == V15_SIM_OK,
                "dot8p");
        require(f64_bits(dh1) == f64_bits(dh8) && f64_bits(dl1) == f64_bits(dl8),
                "dot SIMD T=1 == Portable T=8 0-ULP");
    }

    std::cout << "[PASS] K-REPRO-EFT (kappa=5.8e17 exact 2.0, 0-ULP across T=1/4/8/16 & SIMD==Portable)\n";
    ++g_tests_passed;
}

void test_fm8_lut64_exact_parity_and_isolation() {
    constexpr uint32_t N = 1024U;
    const int32_t canon[9] = {17, 18, 22, 23, 35, 38, 39, 52, 53};
    std::vector<int32_t> pids(N);
    std::vector<double> vals(N), out_lut(N), out_sort(N);
    for (uint32_t i = 0U; i < N; ++i) {
        pids[i] = canon[i % 9U];
        vals[i] = std::sin(static_cast<double>(i) * 0.23) * 100.0 + static_cast<double>(pids[i]);
    }
    require(v15_fm8_lut64_center_f64(vals.data(), pids.data(), N, 0U, out_lut.data()) == V15_SIM_OK,
            "lut64 center ok");
    require(v15_fm8_lut64_center_f64(vals.data(), pids.data(), N, 1U, out_sort.data()) == V15_SIM_OK,
            "sort ref center ok");
    for (uint32_t i = 0U; i < N; ++i) {
        require(f64_bits(out_lut[i]) == f64_bits(out_sort[i]),
                "FM-8 LUT64 0-bit identical to std::sort reference!");
    }

    // Zero cross-partition bleed: shock partition 52 by +1e12 -> all other partitions 0-bit identical!
    auto vals_shock = vals;
    for (uint32_t i = 0U; i < N; ++i) {
        if (pids[i] == 52) {
            vals_shock[i] += 1e12;
        }
    }
    std::vector<double> out_shock(N);
    require(v15_fm8_lut64_center_f64(vals_shock.data(), pids.data(), N, 0U, out_shock.data()) ==
                V15_SIM_OK,
            "lut64 shock ok");
    for (uint32_t i = 0U; i < N; ++i) {
        if (pids[i] != 52) {
            require(f64_bits(out_lut[i]) == f64_bits(out_shock[i]),
                    "FM-8 LUT64 0.000e+00 cross-partition bleed!");
        }
    }

    // Exotic partition IDs outside [0, 63] fallback cleanly to exact sort reference!
    auto exotic_pids = pids;
    exotic_pids[0] = -7;
    exotic_pids[1] = 64;
    exotic_pids[2] = 999999;
    require(v15_fm8_lut64_center_f64(vals.data(), exotic_pids.data(), N, 0U, out_lut.data()) ==
                V15_SIM_OK,
            "exotic lut64 fallback ok");
    require(v15_fm8_lut64_center_f64(vals.data(), exotic_pids.data(), N, 1U, out_sort.data()) ==
                V15_SIM_OK,
            "exotic sort ref ok");
    for (uint32_t i = 0U; i < N; ++i) {
        require(f64_bits(out_lut[i]) == f64_bits(out_sort[i]),
                "exotic partition ID fallback 0-bit exact");
    }

    std::cout << "[PASS] FM-8 64-slot O(N) LUT (0-bit parity vs std::sort, 0 bleed, exotic fallback)\n";
    ++g_tests_passed;
}

void test_native_soa9_exhaustive_01_principle_and_edge_cases() {
    // 1. Exhaustive 0-1 principle proof: ALL 2^9 = 512 bitstrings!
    // By Knuth's 0-1 Principle, passing all 512 proves sorting on all 9! = 362,880 permutations!
    {
        constexpr int64_t N = 512;
        std::vector<double> in(9U * N), out_simd(9U * N), out_port(9U * N);
        for (int64_t m = 0; m < N; ++m) {
            for (int k = 0; k < 9; ++k) {
                in[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(m)] =
                    ((m >> k) & 1) ? 1.0 : 0.0;
            }
        }
        require(v15_native_soa9_clean_and_sort_f64(N, in.data(), out_simd.data(), 0, 1, 0U) ==
                    V15_SIM_OK,
                "soa9 512 simd ok");
        require(v15_native_soa9_clean_and_sort_f64(N, in.data(), out_port.data(), 0, 1, 1U) ==
                    V15_SIM_OK,
                "soa9 512 port ok");
        for (int64_t m = 0; m < N; ++m) {
            int ones = 0;
            for (int k = 0; k < 9; ++k) {
                ones += static_cast<int>((m >> k) & 1);
            }
            for (int k = 0; k < 9; ++k) {
                const std::size_t idx = static_cast<std::size_t>(k) * N + static_cast<std::size_t>(m);
                const double expected = (k >= 9 - ones) ? 1.0 : 0.0;
                require(out_simd[idx] == expected, "0-1 principle exact sort!");
                require(f64_bits(out_simd[idx]) == f64_bits(out_port[idx]),
                        "0-1 principle SIMD == Portable 0-bit");
            }
        }
    }

    // 2. NaN / +Inf / -Inf / -0.0 / subnormals + fixed_q50 in {0, 1} + T=1/4/8/16 + in-place
    {
        constexpr int64_t N = 4099; // non-multiple of 2, 4, 8, 64!
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -std::numeric_limits<double>::infinity();
        const double sub = std::numeric_limits<double>::denorm_min();
        std::vector<double> in(9U * N);
        for (int64_t i = 0; i < N; ++i) {
            for (int k = 0; k < 9; ++k) {
                double v = std::sin(static_cast<double>(i * 9 + (8 - k)) * 0.17);
                if ((i + k) % 19 == 0) v = qnan;
                else if ((i + k) % 23 == 0) v = pinf;
                else if ((i + k) % 29 == 0) v = ninf;
                else if ((i + k) % 31 == 0) v = -0.0;
                else if ((i + k) % 37 == 0) v = -sub;
                in[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(i)] = v;
            }
        }
        for (int32_t fq50 : {0, 1}) {
            std::vector<double> ref(9U * N);
            require(v15_native_soa9_clean_and_sort_f64(N, in.data(), ref.data(), fq50, 1, 1U) ==
                        V15_SIM_OK,
                    "soa9 ref ok");
            for (int32_t nt : {1, 4, 8, 16}) {
                std::vector<double> got(9U * N);
                require(v15_native_soa9_clean_and_sort_f64(N, in.data(), got.data(), fq50, nt, 0U) ==
                            V15_SIM_OK,
                        "soa9 simd ok");
                require(std::memcmp(ref.data(), got.data(), ref.size() * sizeof(double)) == 0,
                        "Native-SoA9 0-bit parity across Portable==SIMD and T=1/4/8/16!");
            }
            // Verify monotonicity & fixed q50 & zero -0.0 / non-finite outputs
            for (int64_t i = 0; i < N; ++i) {
                for (int k = 0; k < 9; ++k) {
                    const double v = ref[static_cast<std::size_t>(k) * N + static_cast<std::size_t>(i)];
                    require(is_finite_f64_bits(v), "output strictly finite");
                    require(f64_bits(v) != 0x8000000000000000ULL, "no -0.0 in canonicalized output");
                    if (k > 0) {
                        const double prev =
                            ref[static_cast<std::size_t>(k - 1) * N + static_cast<std::size_t>(i)];
                        require(prev <= v, "monotone non-decreasing quantiles");
                    }
                }
                if (fq50 == 1) {
                    const double orig_q50 =
                        sanitize_q9_f64_scalar(in[4U * N + static_cast<std::size_t>(i)]);
                    require(f64_bits(ref[4U * N + static_cast<std::size_t>(i)]) ==
                                f64_bits(orig_q50),
                            "fixed_q50 preserves median q[4] bit-for-bit");
                }
            }
            // In-place test
            auto inplace = in;
            require(v15_native_soa9_clean_and_sort_f64(N, inplace.data(), inplace.data(), fq50, 4,
                                                       0U) == V15_SIM_OK,
                    "soa9 in-place ok");
            require(std::memcmp(ref.data(), inplace.data(), ref.size() * sizeof(double)) == 0,
                    "Native-SoA9 in-place 0-bit parity");
        }
    }

    std::cout << "[PASS] Native-SoA9 (exhaustive 512 0-1 proof, NaN/+-Inf/-0/subnormal, 0-bit T=1..16)\n";
    ++g_tests_passed;
}

void test_accurate_sum_zero_copy_parity_and_rollback() {
    AccurateSum s{};
    require(s.add(1e16), "add 1e16");
    require(s.add(1.0), "add 1.0");
    require(s.add(1.0), "add 1.0");
    require(s.add(-1e16), "add -1e16");
    require(s.value() == 2.0, "AccurateSum cancellation == 2.0");

    // NaN / Inf rollback leaves value bit-identical
    require(!s.add(std::numeric_limits<double>::quiet_NaN()), "NaN rejected");
    require(!s.add(std::numeric_limits<double>::infinity()), "Inf rejected");
    require(s.value() == 2.0, "AccurateSum state untouched after rejected add");

    // CashMovements atomic rollback when magnitude overflows but balance did not
    CashMovements cm{};
    require(cm.add(1e308), "cm +1e308");
    require(!cm.add(-1e308), "cm -1e308 overflows magnitude (2e308 > DBL_MAX) -> atomic rollback!");
    require(cm.balance.value() == 1e308 && cm.magnitude.value() == 1e308,
            "CashMovements atomic rollback preserved both balance and magnitude!");

    std::cout << "[PASS] Zero-copy AccurateSum & CashMovements (exact Shewchuk + atomic rollback)\n";
    ++g_tests_passed;
}

void test_rollout_soa_dynomp_align128_invariance() {
    constexpr uint32_t B = 32U, T = 8U, N = 32U, F = 256U;
    const int32_t canon[8] = {17, 18, 22, 23, 35, 38, 39, 52};
    const uint8_t mkts[8] = {1, 1, 1, 1, 2, 2, 2, 3};

    std::vector<V15AssetStateV3> init_assets(B * N);
    std::vector<V15AccountStateV3> init_accounts(B);
    std::vector<V15RolloutWorldConfig> wcfgs(B);
    std::vector<int32_t> fm8_ids(B * N);
    for (uint32_t w = 0U; w < B; ++w) {
        init_accounts[w].cash_femto =
            V15I128Wire::from_i128(static_cast<i128>(1'000'000LL) * FEMTO_SCALE);
        init_accounts[w].nav_femto = init_accounts[w].cash_femto;
        wcfgs[w].rho_ow_step_q32 = LN2_Q32;
        wcfgs[w].rho_refill_q32 = Q32_ONE / 100ULL;
        wcfgs[w].ow_lambda_trans_q32 = Q32_ONE / 4ULL;
        wcfgs[w].ow_lambda_perm_q32 = Q32_ONE / 8ULL;
        wcfgs[w].max_abs_weight_f64 = 0.25;
        wcfgs[w].gross_leverage_cap_f64 = 0.60;
        wcfgs[w].world_seed = 77U + w;
        wcfgs[w].env_id = w;
        wcfgs[w].action_mode = V15_ROLLOUT_ACTION_LINEAR_POLICY;
        wcfgs[w].enforce_mode_a_seal = 1U;
        for (uint32_t i = 0U; i < N; ++i) {
            auto &a = init_assets[w * N + i];
            const uint32_t g = i & 7U;
            a.asset_uid = static_cast<int64_t>(5000U + w * 64U + i);
            a.market_id = mkts[g];
            a.lot_size_micro = (a.market_id == V15_MARKET_CN_A) ? 100LL * QTY_MICRO_SCALE : QTY_MICRO_SCALE;
            a.board_type = (a.market_id == V15_MARKET_CN_A)
                               ? static_cast<uint8_t>(V15_CN_BOARD_MAIN)
                               : uint8_t{0U};
            a.odd_lot_exit = (a.market_id == V15_MARKET_CN_A) ? 1U : 0U;
            a.tradability_bits = TRAD_BITS_DEFAULT_OPEN;
            a.last_valid_mark_px_i64 = 100LL * PRICE_TICK_SCALE;
            fm8_ids[w * N + i] = canon[g];
        }
    }
    std::vector<int64_t> dec_ts(T), open_ts(T), close_ts(T);
    std::vector<int64_t> px(T * N, 100LL * PRICE_TICK_SCALE);
    std::vector<int64_t> adv(T * N, 5'000'000LL * QTY_MICRO_SCALE);
    std::vector<int64_t> sigma(T * N, Q32_ONE / 40ULL);
    std::vector<double> feats(T * N * F), pw(B * F), pb(B, 0.005);
    for (uint32_t t = 0U; t < T; ++t) {
        dec_ts[t] = 1'600'000'000'000'000'000LL + static_cast<int64_t>(t) * 86'400'000'000'000LL;
        open_ts[t] = dec_ts[t] + 1000LL;
        close_ts[t] = open_ts[t] + 1000LL;
    }
    for (std::size_t idx = 0U; idx < feats.size(); ++idx) {
        feats[idx] = std::sin(static_cast<double>(idx) * 0.019) * 0.5;
    }
    for (std::size_t idx = 0U; idx < pw.size(); ++idx) {
        pw[idx] = std::cos(static_cast<double>(idx) * 0.023) * 0.05;
    }

    V15RolloutSoABarViews bv{};
    bv.decision_ts_ns = dec_ts.data();
    bv.open_ts_ns = open_ts.data();
    bv.close_ts_ns = close_ts.data();
    bv.prev_close_px_i64 = px.data();
    bv.open_px_i64 = px.data();
    bv.close_px_i64 = px.data();
    bv.adv_micro = adv.data();
    bv.sigma_q32 = sigma.data();
    V15RolloutPolicyViews pv{};
    pv.features_f64 = feats.data();
    pv.policy_weights_f64 = pw.data();
    pv.policy_bias_f64 = pb.data();
    pv.fm8_partition_ids = fm8_ids.data();
    pv.n_features = F;
    pv.use_softsign = 1U;
    pv.shared_features = 1U;

    std::vector<double> nav_ref(B * T);
    std::vector<uint8_t> sha_ref(B * 32U);
    for (uint32_t nt : {1U, 4U, 8U, 16U}) {
        V15RolloutExecParams params{};
        params.n_worlds = B;
        params.n_steps = T;
        params.n_assets = N;
        params.num_threads = nt;
        params.shared_clocks = 1U;
        params.shared_bars = 1U;
        std::vector<double> nav(B * T);
        std::vector<uint8_t> sha(B * 32U);
        V15RolloutSoAOutputs outs{};
        outs.out_nav = nav.data();
        outs.out_sha256_per_world = sha.data();
        require(v15_rollout_soa_execute(&params, wcfgs.data(), init_assets.data(),
                                        init_accounts.data(), nullptr, &bv, &pv, &outs) ==
                    V15_SIM_OK,
                "dynomp rollout ok");
        if (nt == 1U) {
            nav_ref = nav;
            sha_ref = sha;
        } else {
            require(std::memcmp(nav.data(), nav_ref.data(), nav.size() * sizeof(double)) == 0,
                    "dynomp NAV 0-bit invariant across T=1/4/8/16");
            require(std::memcmp(sha.data(), sha_ref.data(), sha.size()) == 0,
                    "dynomp SHA-256 0-bit invariant across T=1/4/8/16");
        }
    }

    std::cout << "[PASS] SIMD8-EFT-LUT-DynOMP rollout (alignas(128) + dynamic,1 0-bit across T=1..16)\n";
    ++g_tests_passed;
}

void test_w3b_p2_ieee_overflow_and_fm8_atomicity() {
    // 1. W3B-CPP-01: C++ krepro_eft_{sum,dot}_dd64 preserves IEEE +-Inf (never NaN) & recovers
    //    exact finite values via dyadic prescaling on cancelling >1e154 / >1e308 inputs.
    {
        const double ov_sum[2] = {1e308, 1e308};
        const DD64 s_pos = krepro_eft_sum_dd64(ov_sum, 2U, 1, false);
        require(std::isinf(s_pos.hi) && s_pos.hi > 0.0 && s_pos.lo == 0.0,
                "krepro_eft_sum([1e308,1e308]) == +Inf");
        const double neg_ov_sum[2] = {-1e308, -1e308};
        const DD64 s_neg = krepro_eft_sum_dd64(neg_ov_sum, 2U, 1, false);
        require(std::isinf(s_neg.hi) && s_neg.hi < 0.0 && s_neg.lo == 0.0,
                "krepro_eft_sum([-1e308,-1e308]) == -Inf");
        const double pos_inf_mix[2] = {std::numeric_limits<double>::infinity(), 1.0};
        const DD64 s_inf = krepro_eft_sum_dd64(pos_inf_mix, 2U, 1, false);
        require(std::isinf(s_inf.hi) && s_inf.hi > 0.0, "krepro_eft_sum([+Inf,1]) == +Inf");

        // C ABI v15_krepro_eft_{sum,dot}_f64 fails closed with rc=101 without mutating outputs!
        double hi = 123.0, lo = 456.0;
        require(v15_krepro_eft_sum_f64(ov_sum, 2U, 1, 0U, &hi, &lo) == V15_ROLLOUT_NONFINITE_INPUT,
                "v15_krepro_eft_sum_f64([1e308,1e308]) fail-closed rc=101");
        require(hi == 123.0 && lo == 456.0, "v15_krepro_eft_sum_f64 output untouched on overflow");

        const double da_ov[1] = {1e155}, db_ov[1] = {1e155};
        const DD64 d_pos = krepro_eft_dot_dd64(da_ov, db_ov, 1U, 1, false);
        require(std::isinf(d_pos.hi) && d_pos.hi > 0.0 && d_pos.lo == 0.0,
                "krepro_eft_dot([1e155],[1e155]) == +Inf");
        require(v15_krepro_eft_dot_f64(da_ov, db_ov, 1U, 1, 0U, &hi, &lo) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "v15_krepro_eft_dot_f64([1e155],[1e155]) fail-closed rc=101");
        require(hi == 123.0 && lo == 456.0, "v15_krepro_eft_dot_f64 output untouched on overflow");

        // Cancelling huge dot [1e155, -1e155, 1e140] . [1e155, 1e155, 1e140] == exact 1e280!
        const double da_c[3] = {1e155, -1e155, 1e140};
        const double db_c[3] = {1e155, 1e155, 1e140};
        for (uint8_t fp : {uint8_t{0U}, uint8_t{1U}}) {
            double r_hi = 0.0, r_lo = 0.0;
            require(v15_krepro_eft_dot_f64(da_c, db_c, 3U, 1, fp, &r_hi, &r_lo) == V15_SIM_OK,
                    "cancelling 1e155 dot succeeds via dyadic prescaling");
            require(std::fabs((r_hi + r_lo) - 1e280) <= 1e265,
                    "cancelling 1e155 dot recovers exact 1e280");
        }
    }

    // 2. F-01 / W3B-CPP-02: v15_fm8_lut64_center_f64 atomic rollback & post-subtraction overflow
    {
        const double vals_ov[4] = {1.0, 3.0, 1e308, 1e308};
        const int32_t pids_lut[4] = {0, 0, 1, 1};
        const int32_t pids_fb[4] = {0, 0, 64, 64};
        double out_lut[4] = {77.0, 77.0, 77.0, 77.0};
        double out_fb[4] = {77.0, 77.0, 77.0, 77.0};
        require(v15_fm8_lut64_center_f64(vals_ov, pids_lut, 4U, 0U, out_lut) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "FM8 LUT64 overflow rc=101");
        require(v15_fm8_lut64_center_f64(vals_ov, pids_fb, 4U, 0U, out_fb) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "FM8 sort fallback overflow rc=101");
        for (int i = 0; i < 4; ++i) {
            require(out_lut[i] == 77.0 && out_fb[i] == 77.0,
                    "FM8 out_centered untouched on overflow (LUT64 & sort fallback)");
        }
        // In-place sort fallback atomicity
        double ip_fb[4] = {1.0, 3.0, 1e308, 1e308};
        require(v15_fm8_lut64_center_f64(ip_fb, pids_fb, 4U, 0U, ip_fb) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "FM8 in-place sort fallback overflow rc=101");
        require(ip_fb[0] == 1.0 && ip_fb[1] == 3.0, "FM8 in-place fallback untouched on overflow");

        // Post-subtraction overflow {1.5e308, -1.5e308, -1.5e308} -> mean=-0.5e308, 1.5e308-(-0.5e308)=+Inf
        const double vals_sub[3] = {1.5e308, -1.5e308, -1.5e308};
        const int32_t pids_sub_lut[3] = {0, 0, 0};
        const int32_t pids_sub_fb[3] = {64, 64, 64};
        double out_sub_lut[3] = {99.0, 99.0, 99.0};
        double out_sub_fb[3] = {99.0, 99.0, 99.0};
        require(v15_fm8_lut64_center_f64(vals_sub, pids_sub_lut, 3U, 0U, out_sub_lut) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "FM8 LUT64 post-subtraction overflow rc=101");
        require(v15_fm8_lut64_center_f64(vals_sub, pids_sub_fb, 3U, 0U, out_sub_fb) ==
                    V15_ROLLOUT_NONFINITE_INPUT,
                "FM8 sort fallback post-subtraction overflow rc=101");
        for (int i = 0; i < 3; ++i) {
            require(out_sub_lut[i] == 99.0 && out_sub_fb[i] == 99.0,
                    "FM8 out_centered untouched on post-subtraction overflow");
        }
    }

    std::cout << "[PASS] W3B Pass-2 P2 hardening (IEEE overflow/Inf preservation & FM-8 atomicity)\n";
    ++g_tests_passed;
}

} // namespace

int main() {
    test_ieee754_bitmask_checks();
    test_simd8_eft_dot_cross_isa_and_edge_cases();
    test_krepro_eft_thread_invariance_and_kappa_5p8e17();
    test_fm8_lut64_exact_parity_and_isolation();
    test_native_soa9_exhaustive_01_principle_and_edge_cases();
    test_accurate_sum_zero_copy_parity_and_rollback();
    test_rollout_soa_dynomp_align128_invariance();
    test_w3b_p2_ieee_overflow_and_fm8_atomicity();
    std::cout << "ALL " << g_tests_passed << " WAVE-3B BARE-METAL C++20 TESTS PASSED!\n";
    return 0;
}
