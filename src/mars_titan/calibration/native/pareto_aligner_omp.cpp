/*
 * Portable deterministic C++17 + OpenMP bare-metal kernels for MARS-TITAN V14
 * Stage-3 Pareto Conformal Post-Training Aligner.
 *
 * Strict invariants:
 * - Compiled with `-O3 -fno-fast-math -ffp-contract=off -fopenmp -shared -fPIC -std=c++17`
 *   (strict IEEE-754 arithmetic; portable across ARM64 Grace & x86-64).
 * - Same-binary 0.0 ULP determinism across thread counts (`1..N`): every parallel
 *   loop writes to disjoint outputs or accumulates into fixed-count per-chunk
 *   buffers reduced sequentially in chunk order (NEVER dynamic float reduction).
 * - Zero quantile crossings AND immutable median `q50` via split 4-element
 *   in-register sorting networks (`q[0..3] <= q50 <= q[5..8]`).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

thread_local int32_t g_pareto_last_error = 0;

inline void set_pareto_error(int32_t code) noexcept {
    g_pareto_last_error = code;
}

inline double clamp_d(double x, double lo, double hi) noexcept {
    if (std::isnan(x)) return x;
    return x < lo ? lo : (x > hi ? hi : x);
}

inline bool total_lt_f64(double a, double b) noexcept {
    const bool an = std::isnan(a);
    const bool bn = std::isnan(b);
    if (an || bn) return !an && bn;
    return a < b;
}

inline double safe_midpoint_f64(double a, double b) noexcept {
    if (std::fabs(a) > 1e300 || std::fabs(b) > 1e300) {
        return 0.5 * a + 0.5 * b;
    }
    return 0.5 * (a + b);
}

inline double cdf_straddle_frac_f64(double q_lo, double q_hi) noexcept {
    // C12-FIN-P2-1: Half-scale extreme straddling quantiles (e.g. [-1e308, +1e308]) so
    // q_hi - q_lo never overflows binary64 to +inf (which collapsed frac to 0.0).
    if (std::fabs(q_lo) > 1e300 || std::fabs(q_hi) > 1e300) {
        const double h_lo = 0.5 * q_lo;
        const double h_hi = 0.5 * q_hi;
        const double span = std::max(h_hi - h_lo, 1e-30);
        return clamp_d((0.0 - h_lo) / span, 0.0, 1.0);
    }
    const double span = std::max(q_hi - q_lo, 1e-30);
    return clamp_d((0.0 - q_lo) / span, 0.0, 1.0);
}

inline double kahan_det2_f64(double a, double b, double c, double d) noexcept {
    const double cd = c * d;
    const double err = std::fma(-c, d, cd);
    return std::fma(a, b, -cd) + err;
}

inline bool valid_disjoint_bounds(const int64_t* bounds, int64_t n_sess, int64_t n_rows) noexcept {
    if (n_rows < 0 || n_sess < 0) return false;
    if (n_sess == 0) return true;
    if (bounds == nullptr) return false;
    int64_t prev_hi = 0;
    for (int64_t s = 0; s < n_sess; ++s) {
        const int64_t lo = bounds[2 * s];
        const int64_t hi = bounds[2 * s + 1];
        if (lo < 0 || hi < lo || hi > n_rows) return false;
        if (s > 0 && lo < prev_hi) return false;
        prev_hi = hi;
    }
    return true;
}

inline bool safe_mul_i64_fits_size(int64_t a, int64_t b) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) return true;
    const uint64_t ua = static_cast<uint64_t>(a);
    const uint64_t ub = static_cast<uint64_t>(b);
    const uint64_t lim_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t lim_sz = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t lim = (lim_i64 < lim_sz) ? lim_i64 : lim_sz;
    return ua <= lim / ub;
}

inline int effective_threads(int n_threads) {
#ifdef _OPENMP
    const int max_t = std::max(1, omp_get_max_threads());
#else
    const int max_t = 1;
#endif
    if (n_threads < 1) return 1;
    return n_threads > max_t ? max_t : n_threads;
}

/* Exact Peter J. Acklam inverse standard normal CDF + 1 Halley polish
 * for full IEEE FP64 accuracy (< 1e-14 error across [1e-12, 1 - 1e-12]). */
inline double acklam_norm_ppf_scalar(double p) {
    if (std::isnan(p)) return p;
    if (!(p > 0.0)) return -37.519379;
    if (!(p < 1.0)) return 37.519379;

    static constexpr double a1 = -3.969683028665376e+01;
    static constexpr double a2 =  2.209460984245205e+02;
    static constexpr double a3 = -2.759285104469687e+02;
    static constexpr double a4 =  1.383577518672690e+02;
    static constexpr double a5 = -3.066479806614716e+01;
    static constexpr double a6 =  2.506628277459239e+00;

    static constexpr double b1 = -5.447609879822406e+01;
    static constexpr double b2 =  1.615858368580409e+02;
    static constexpr double b3 = -1.556989798598866e+02;
    static constexpr double b4 =  6.680131188771972e+01;
    static constexpr double b5 = -1.328068155288572e+01;

    static constexpr double c1 = -7.784894002430293e-03;
    static constexpr double c2 = -3.223964580411365e-01;
    static constexpr double c3 = -2.400758277161838e+00;
    static constexpr double c4 = -2.549732539343734e+00;
    static constexpr double c5 =  4.374664141464968e+00;
    static constexpr double c6 =  2.938163982698783e+00;

    static constexpr double d1 =  7.784695709041462e-03;
    static constexpr double d2 =  3.224671290700398e-01;
    static constexpr double d3 =  2.445134137142996e+00;
    static constexpr double d4 =  3.754408661907416e+00;

    static constexpr double p_low  = 0.02425;
    static constexpr double p_high = 1.0 - p_low;

    double x = 0.0;
    if (p < p_low) {
        double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } else if (p <= p_high) {
        double q = p - 0.5;
        double r = q * q;
        x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
             ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }

    static constexpr double inv_sqrt2 = 0.70710678118654752440;
    static constexpr double inv_sqrt2pi = 0.39894228040143267794;
    double err = (p <= 0.5)
                     ? (0.5 * std::erfc(-x * inv_sqrt2) - p)
                     : ((1.0 - p) - 0.5 * std::erfc(x * inv_sqrt2));
    double pdf = inv_sqrt2pi * std::exp(-0.5 * x * x);
    if (pdf > 1e-300) {
        double step = err / pdf;
        x -= step / (1.0 + 0.5 * x * step);
    }
    return x;
}

inline double sorted_quantile_lin(const double* s, int64_t n, double q) {
    if (n <= 0) return 0.0;
    if (std::isnan(q)) return std::numeric_limits<double>::quiet_NaN();
    if (n == 1) return s[0];
    double pos = q * static_cast<double>(n - 1);
    int64_t lo = static_cast<int64_t>(std::floor(pos));
    int64_t hi = static_cast<int64_t>(std::ceil(pos));
    if (lo < 0) lo = 0;
    if (hi >= n) hi = n - 1;
    if (lo == hi || s[lo] == s[hi]) return s[lo];
    double frac = pos - static_cast<double>(lo);
    double diff = s[hi] - s[lo];
    if (!std::isfinite(diff)) {
        return (1.0 - frac) * s[lo] + frac * s[hi];
    }
    return s[lo] + frac * diff;
}

#define CSWAP_D(arr, i, j)                       \
    do {                                         \
        double _u = (arr)[(i)];                  \
        double _v = (arr)[(j)];                  \
        const bool _lt = total_lt_f64(_u, _v);   \
        (arr)[(i)] = _lt ? _u : _v;              \
        (arr)[(j)] = _lt ? _v : _u;              \
    } while (0)

/* Optimal 4-element in-register sorting network (5 compare-swaps). */
inline void sort4_in_register(double a[4]) {
    CSWAP_D(a, 0, 1); CSWAP_D(a, 2, 3);
    CSWAP_D(a, 0, 2); CSWAP_D(a, 1, 3);
    CSWAP_D(a, 1, 2);
}

/* Optimal 9-element in-register sorting network (25 compare-swaps). */
inline void sort9_in_register(double a[9]) {
    CSWAP_D(a, 0, 1); CSWAP_D(a, 3, 4); CSWAP_D(a, 6, 7);
    CSWAP_D(a, 1, 2); CSWAP_D(a, 4, 5); CSWAP_D(a, 7, 8);
    CSWAP_D(a, 0, 1); CSWAP_D(a, 3, 4); CSWAP_D(a, 6, 7);
    CSWAP_D(a, 0, 3); CSWAP_D(a, 3, 6); CSWAP_D(a, 0, 3);
    CSWAP_D(a, 1, 4); CSWAP_D(a, 4, 7); CSWAP_D(a, 1, 4);
    CSWAP_D(a, 2, 5); CSWAP_D(a, 5, 8); CSWAP_D(a, 2, 5);
    CSWAP_D(a, 1, 3); CSWAP_D(a, 5, 7);
    CSWAP_D(a, 2, 6); CSWAP_D(a, 4, 6); CSWAP_D(a, 2, 4);
    CSWAP_D(a, 2, 3); CSWAP_D(a, 5, 6);
}

/* Monotone projection holding q[4] (`q50`) strictly FIXED:
 * clamps lower wings <= q50 and sorts q[0..3], clamps upper wings >= q50 and sorts q[5..8]. */
inline void project_monotone_fixed_q50(double q[9]) {
    double q50 = q[4];
    double lo4[4] = {
        std::min(q[0], q50), std::min(q[1], q50), std::min(q[2], q50), std::min(q[3], q50)
    };
    double hi4[4] = {
        std::max(q[5], q50), std::max(q[6], q50), std::max(q[7], q50), std::max(q[8], q50)
    };
    sort4_in_register(lo4);
    sort4_in_register(hi4);
    q[0] = lo4[0]; q[1] = lo4[1]; q[2] = lo4[2]; q[3] = lo4[3];
    q[4] = q50;
    q[5] = hi4[0]; q[6] = hi4[1]; q[7] = hi4[2]; q[8] = hi4[3];
}

#undef CSWAP_D

/* ============================================================================
 * Wave-3B Bare-Metal Multi-Arch 0-ULP Primitives (C++17 Strict IEEE-754):
 * - Zero-libm bit-mask finiteness & q9 ingest sanitization (NaN->0, ±Inf->±0.25, -0->+0)
 * - Branchless finite 9-element & fixed-q50 sorting networks (AoS & Native-SoA9)
 * - K-REPRO-EFT: Index-anchored B=256, W=8 canonical EFT superblocks (0 ULP across
 *   T=1/4/8/16 threads AND Portable vs ARM64 NEON / x86-64 AVX2-AVX512!)
 * ============================================================================ */
inline uint64_t f64_to_u64_bits(double v) noexcept {
    uint64_t bits = 0ULL;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline bool is_finite_f64_bits(double v) noexcept {
    constexpr uint64_t EXP_MASK = 0x7FF0000000000000ULL;
    return (f64_to_u64_bits(v) & EXP_MASK) != EXP_MASK;
}

inline double sanitize_q9_f64(double v) noexcept {
    constexpr uint64_t ABS_MASK = 0x7FFFFFFFFFFFFFFFULL;
    constexpr uint64_t EXP_MASK = 0x7FF0000000000000ULL;
    const uint64_t bits = f64_to_u64_bits(v);
    const uint64_t mag = bits & ABS_MASK;
    if (mag >= EXP_MASK) {
        if (mag == EXP_MASK) {
            return (bits >> 63U) != 0ULL ? -0.25 : 0.25;
        }
        return 0.0;
    }
    return v + 0.0; /* Canonicalizes -0.0 -> +0.0 for cross-ISA 0-bit min/max parity */
}

inline void sort9_clean_branchless(double q[9]) noexcept {
    auto cs = [](double& a, double& b) noexcept {
        const double mn = (a < b) ? a : b;
        const double mx = (a < b) ? b : a;
        a = mn;
        b = mx;
    };
    cs(q[0], q[1]); cs(q[3], q[4]); cs(q[6], q[7]);
    cs(q[1], q[2]); cs(q[4], q[5]); cs(q[7], q[8]);
    cs(q[0], q[1]); cs(q[3], q[4]); cs(q[6], q[7]);
    cs(q[0], q[3]); cs(q[3], q[6]); cs(q[0], q[3]);
    cs(q[1], q[4]); cs(q[4], q[7]); cs(q[1], q[4]);
    cs(q[2], q[5]); cs(q[5], q[8]); cs(q[2], q[5]);
    cs(q[1], q[3]); cs(q[5], q[7]);
    cs(q[2], q[6]); cs(q[4], q[6]); cs(q[2], q[4]);
    cs(q[2], q[3]); cs(q[5], q[6]);
}

inline void project_monotone_fixed_q50_clean(double q[9]) noexcept {
    auto cs = [](double& a, double& b) noexcept {
        const double mn = (a < b) ? a : b;
        const double mx = (a < b) ? b : a;
        a = mn;
        b = mx;
    };
    const double q50 = q[4];
    for (int k = 0; k < 4; ++k) {
        q[k] = (q[k] < q50) ? q[k] : q50;
    }
    for (int k = 5; k < 9; ++k) {
        q[k] = (q[k] > q50) ? q[k] : q50;
    }
    cs(q[0], q[1]); cs(q[2], q[3]);
    cs(q[0], q[2]); cs(q[1], q[3]);
    cs(q[1], q[2]);
    cs(q[5], q[6]); cs(q[7], q[8]);
    cs(q[5], q[7]); cs(q[6], q[8]);
    cs(q[6], q[7]);
}

inline uint32_t ctz64_u64(uint64_t m) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(__builtin_ctzll(m));
#else
    uint32_t c = 0U;
    while ((m & 1ULL) == 0ULL) {
        m >>= 1U;
        ++c;
    }
    return c;
#endif
}

struct ParetoDD64 {
    double hi = 0.0;
    double lo = 0.0;

    static inline ParetoDD64 two_sum(double a, double b) noexcept {
        const double s = a + b;
        const double bb = s - a;
        const double e = (a - (s - bb)) + (b - bb);
        return ParetoDD64{s, e};
    }

    static inline ParetoDD64 merge_robust(ParetoDD64 a, ParetoDD64 b) noexcept {
        const ParetoDD64 s = two_sum(a.hi, b.hi);
        const ParetoDD64 t = two_sum(a.lo, b.lo);
        const ParetoDD64 c = two_sum(s.hi, s.lo + t.hi);
        return two_sum(c.hi, c.lo + t.lo);
    }

    inline double to_double() const noexcept { return hi + lo; }
};

inline constexpr int64_t KREPRO_BLOCK_SIZE = 256;

inline size_t krepro_block_count_i64(int64_t n) noexcept {
    if (n <= 0) return 0U;
    return static_cast<size_t>((n - 1) / KREPRO_BLOCK_SIZE + 1);
}

inline bool pareto_ranges_overlap(const void* a, size_t a_bytes,
                                  const void* b, size_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0U || b_bytes == 0U) return false;
    const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
    const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
    return (ua <= ub) ? ((ub - ua) < a_bytes) : ((ua - ub) < b_bytes);
}

inline ParetoDD64 pareto_merge_8lanes(const double hi[8], const double lo[8]) noexcept {
    const ParetoDD64 l0 = ParetoDD64::two_sum(hi[0], lo[0]);
    const ParetoDD64 l1 = ParetoDD64::two_sum(hi[1], lo[1]);
    const ParetoDD64 l2 = ParetoDD64::two_sum(hi[2], lo[2]);
    const ParetoDD64 l3 = ParetoDD64::two_sum(hi[3], lo[3]);
    const ParetoDD64 l4 = ParetoDD64::two_sum(hi[4], lo[4]);
    const ParetoDD64 l5 = ParetoDD64::two_sum(hi[5], lo[5]);
    const ParetoDD64 l6 = ParetoDD64::two_sum(hi[6], lo[6]);
    const ParetoDD64 l7 = ParetoDD64::two_sum(hi[7], lo[7]);
    const ParetoDD64 m01 = ParetoDD64::merge_robust(l0, l1);
    const ParetoDD64 m23 = ParetoDD64::merge_robust(l2, l3);
    const ParetoDD64 m45 = ParetoDD64::merge_robust(l4, l5);
    const ParetoDD64 m67 = ParetoDD64::merge_robust(l6, l7);
    const ParetoDD64 m03 = ParetoDD64::merge_robust(m01, m23);
    const ParetoDD64 m47 = ParetoDD64::merge_robust(m45, m67);
    return ParetoDD64::merge_robust(m03, m47);
}

inline ParetoDD64 pareto_pairwise_tree_reduce(ParetoDD64* blk, size_t n_blocks) noexcept {
    if (n_blocks == 0U) return ParetoDD64{0.0, 0.0};
    for (size_t stride = 1U; stride < n_blocks; stride <<= 1U) {
        const size_t step = stride << 1U;
        for (size_t b = 0U; b + stride < n_blocks; b += step) {
            blk[b] = ParetoDD64::merge_robust(blk[b], blk[b + stride]);
        }
    }
    return blk[0];
}

struct ParetoDD64TreeStack {
    ParetoDD64 carry[64]{};
    uint64_t mask = 0ULL;

    inline void push(ParetoDD64 cur) noexcept {
        uint32_t lvl = 0U;
        while ((mask & (1ULL << lvl)) != 0ULL) {
            cur = ParetoDD64::merge_robust(carry[lvl], cur);
            mask &= ~(1ULL << lvl);
            ++lvl;
        }
        carry[lvl] = cur;
        mask |= (1ULL << lvl);
    }

    inline ParetoDD64 finalize() const noexcept {
        if (mask == 0ULL) return ParetoDD64{0.0, 0.0};
        uint64_t m = mask;
        const uint32_t first = ctz64_u64(m);
        ParetoDD64 acc = carry[first];
        m &= (m - 1ULL);
        while (m != 0ULL) {
            const uint32_t lvl = ctz64_u64(m);
            acc = ParetoDD64::merge_robust(carry[lvl], acc);
            m &= (m - 1ULL);
        }
        return acc;
    }
};

inline ParetoDD64 pareto_eft_sum_block_portable(const double* x, size_t len) noexcept {
    double hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        for (size_t r = 0U; r < 8U; ++r) {
            const double v = x[i + r];
            const double s = hi[r] + v;
            const double bb = s - hi[r];
            const double es = (hi[r] - (s - bb)) + (v - bb);
            hi[r] = s;
            lo[r] = lo[r] + es;
        }
    }
    for (size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return pareto_merge_8lanes(hi, lo);
}

inline ParetoDD64 pareto_eft_sum_block_simd(const double* x, size_t len) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t h0 = vdupq_n_f64(0.0), h1 = vdupq_n_f64(0.0);
    float64x2_t h2 = vdupq_n_f64(0.0), h3 = vdupq_n_f64(0.0);
    float64x2_t l0 = vdupq_n_f64(0.0), l1 = vdupq_n_f64(0.0);
    float64x2_t l2 = vdupq_n_f64(0.0), l3 = vdupq_n_f64(0.0);
    auto step2 = [](float64x2_t& h, float64x2_t& l, float64x2_t v) noexcept {
        const float64x2_t s = vaddq_f64(h, v);
        const float64x2_t bb = vsubq_f64(s, h);
        const float64x2_t es = vaddq_f64(vsubq_f64(h, vsubq_f64(s, bb)), vsubq_f64(v, bb));
        h = s;
        l = vaddq_f64(l, es);
    };
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step2(h0, l0, vld1q_f64(x + i + 0U));
        step2(h1, l1, vld1q_f64(x + i + 2U));
        step2(h2, l2, vld1q_f64(x + i + 4U));
        step2(h3, l3, vld1q_f64(x + i + 6U));
    }
    double hi[8], lo[8];
    vst1q_f64(hi + 0U, h0); vst1q_f64(hi + 2U, h1);
    vst1q_f64(hi + 4U, h2); vst1q_f64(hi + 6U, h3);
    vst1q_f64(lo + 0U, l0); vst1q_f64(lo + 2U, l1);
    vst1q_f64(lo + 4U, l2); vst1q_f64(lo + 6U, l3);
    for (size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return pareto_merge_8lanes(hi, lo);
#elif defined(__AVX512F__)
    __m512d h = _mm512_setzero_pd();
    __m512d l = _mm512_setzero_pd();
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m512d v = _mm512_loadu_pd(x + i);
        const __m512d s = _mm512_add_pd(h, v);
        const __m512d bb = _mm512_sub_pd(s, h);
        const __m512d es = _mm512_add_pd(_mm512_sub_pd(h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(v, bb));
        h = s;
        l = _mm512_add_pd(l, es);
    }
    double hi[8], lo[8];
    _mm512_storeu_pd(hi, h);
    _mm512_storeu_pd(lo, l);
    for (size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return pareto_merge_8lanes(hi, lo);
#elif defined(__AVX2__)
    __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd();
    __m256d l0 = _mm256_setzero_pd(), l1 = _mm256_setzero_pd();
    auto step4 = [](__m256d& h, __m256d& l, __m256d v) noexcept {
        const __m256d s = _mm256_add_pd(h, v);
        const __m256d bb = _mm256_sub_pd(s, h);
        const __m256d es = _mm256_add_pd(_mm256_sub_pd(h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(v, bb));
        h = s;
        l = _mm256_add_pd(l, es);
    };
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step4(h0, l0, _mm256_loadu_pd(x + i + 0U));
        step4(h1, l1, _mm256_loadu_pd(x + i + 4U));
    }
    double hi[8], lo[8];
    _mm256_storeu_pd(hi + 0U, h0); _mm256_storeu_pd(hi + 4U, h1);
    _mm256_storeu_pd(lo + 0U, l0); _mm256_storeu_pd(lo + 4U, l1);
    for (size_t r = 0U; i + r < len; ++r) {
        const double v = x[i + r];
        const double s = hi[r] + v;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (v - bb);
        hi[r] = s;
        lo[r] = lo[r] + es;
    }
    return pareto_merge_8lanes(hi, lo);
#else
    return pareto_eft_sum_block_portable(x, len);
#endif
}

inline ParetoDD64 pareto_eft_dot_block_portable(const double* a, const double* b, size_t len) noexcept {
    double hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        for (size_t r = 0U; r < 8U; ++r) {
            const double ar = a[i + r], br = b[i + r];
            const double p = ar * br;
            const double ep = std::fma(ar, br, -p);
            const double s = hi[r] + p;
            const double bb = s - hi[r];
            const double es = (hi[r] - (s - bb)) + (p - bb);
            hi[r] = s;
            lo[r] = lo[r] + (es + ep);
        }
    }
    for (size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r], br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return pareto_merge_8lanes(hi, lo);
}

inline ParetoDD64 pareto_eft_dot_block_simd(const double* a, const double* b, size_t len) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    float64x2_t h0 = vdupq_n_f64(0.0), h1 = vdupq_n_f64(0.0);
    float64x2_t h2 = vdupq_n_f64(0.0), h3 = vdupq_n_f64(0.0);
    float64x2_t l0 = vdupq_n_f64(0.0), l1 = vdupq_n_f64(0.0);
    float64x2_t l2 = vdupq_n_f64(0.0), l3 = vdupq_n_f64(0.0);
    auto step2 = [](float64x2_t& h, float64x2_t& l, float64x2_t av, float64x2_t bv) noexcept {
        const float64x2_t p = vmulq_f64(av, bv);
        const float64x2_t ep = vfmaq_f64(vnegq_f64(p), av, bv);
        const float64x2_t s = vaddq_f64(h, p);
        const float64x2_t bb = vsubq_f64(s, h);
        const float64x2_t es = vaddq_f64(vsubq_f64(h, vsubq_f64(s, bb)), vsubq_f64(p, bb));
        h = s;
        l = vaddq_f64(l, vaddq_f64(es, ep));
    };
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step2(h0, l0, vld1q_f64(a + i + 0U), vld1q_f64(b + i + 0U));
        step2(h1, l1, vld1q_f64(a + i + 2U), vld1q_f64(b + i + 2U));
        step2(h2, l2, vld1q_f64(a + i + 4U), vld1q_f64(b + i + 4U));
        step2(h3, l3, vld1q_f64(a + i + 6U), vld1q_f64(b + i + 6U));
    }
    double hi[8], lo[8];
    vst1q_f64(hi + 0U, h0); vst1q_f64(hi + 2U, h1);
    vst1q_f64(hi + 4U, h2); vst1q_f64(hi + 6U, h3);
    vst1q_f64(lo + 0U, l0); vst1q_f64(lo + 2U, l1);
    vst1q_f64(lo + 4U, l2); vst1q_f64(lo + 6U, l3);
    for (size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r], br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return pareto_merge_8lanes(hi, lo);
#elif defined(__AVX512F__)
    __m512d h = _mm512_setzero_pd();
    __m512d l = _mm512_setzero_pd();
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        const __m512d av = _mm512_loadu_pd(a + i);
        const __m512d bv = _mm512_loadu_pd(b + i);
        const __m512d p = _mm512_mul_pd(av, bv);
        const __m512d ep = _mm512_fmsub_pd(av, bv, p);
        const __m512d s = _mm512_add_pd(h, p);
        const __m512d bb = _mm512_sub_pd(s, h);
        const __m512d es = _mm512_add_pd(_mm512_sub_pd(h, _mm512_sub_pd(s, bb)), _mm512_sub_pd(p, bb));
        h = s;
        l = _mm512_add_pd(l, _mm512_add_pd(es, ep));
    }
    double hi[8], lo[8];
    _mm512_storeu_pd(hi, h);
    _mm512_storeu_pd(lo, l);
    for (size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r], br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return pareto_merge_8lanes(hi, lo);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d h0 = _mm256_setzero_pd(), h1 = _mm256_setzero_pd();
    __m256d l0 = _mm256_setzero_pd(), l1 = _mm256_setzero_pd();
    auto step4 = [](__m256d& h, __m256d& l, __m256d av, __m256d bv) noexcept {
        const __m256d p = _mm256_mul_pd(av, bv);
        const __m256d ep = _mm256_fmsub_pd(av, bv, p);
        const __m256d s = _mm256_add_pd(h, p);
        const __m256d bb = _mm256_sub_pd(s, h);
        const __m256d es = _mm256_add_pd(_mm256_sub_pd(h, _mm256_sub_pd(s, bb)), _mm256_sub_pd(p, bb));
        h = s;
        l = _mm256_add_pd(l, _mm256_add_pd(es, ep));
    };
    size_t i = 0U;
    for (; i + 8U <= len; i += 8U) {
        step4(h0, l0, _mm256_loadu_pd(a + i + 0U), _mm256_loadu_pd(b + i + 0U));
        step4(h1, l1, _mm256_loadu_pd(a + i + 4U), _mm256_loadu_pd(b + i + 4U));
    }
    double hi[8], lo[8];
    _mm256_storeu_pd(hi + 0U, h0); _mm256_storeu_pd(hi + 4U, h1);
    _mm256_storeu_pd(lo + 0U, l0); _mm256_storeu_pd(lo + 4U, l1);
    for (size_t r = 0U; i + r < len; ++r) {
        const double ar = a[i + r], br = b[i + r];
        const double p = ar * br;
        const double ep = std::fma(ar, br, -p);
        const double s = hi[r] + p;
        const double bb = s - hi[r];
        const double es = (hi[r] - (s - bb)) + (p - bb);
        hi[r] = s;
        lo[r] = lo[r] + (es + ep);
    }
    return pareto_merge_8lanes(hi, lo);
#else
    return pareto_eft_dot_block_portable(a, b, len);
#endif
}

inline double pareto_krepro_sum_cold_ieee(const double* x, int64_t n,
                                          bool force_portable) noexcept {
    constexpr uint64_t ABS_MASK = 0x7FFFFFFFFFFFFFFFULL;
    constexpr uint64_t EXP_MASK = 0x7FF0000000000000ULL;
    bool has_nan = false;
    bool has_pos_inf = false;
    bool has_neg_inf = false;
    double max_abs = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = x[i];
        const uint64_t bits = f64_to_u64_bits(v);
        const uint64_t mag = bits & ABS_MASK;
        if (mag >= EXP_MASK) {
            if (mag > EXP_MASK) {
                has_nan = true;
            } else if ((bits >> 63U) != 0ULL) {
                has_neg_inf = true;
            } else {
                has_pos_inf = true;
            }
        } else {
            const double av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
    }
    if (has_nan || (has_pos_inf && has_neg_inf)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (has_pos_inf) return std::numeric_limits<double>::infinity();
    if (has_neg_inf) return -std::numeric_limits<double>::infinity();
    if (max_abs == 0.0) return 0.0;

    int max_exp = 0;
    (void)std::frexp(max_abs, &max_exp);
    const int shift = -max_exp - 2;
    const size_t n_blocks = krepro_block_count_i64(n);
    ParetoDD64TreeStack st{};
    double sx[KREPRO_BLOCK_SIZE];
    for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
        const int64_t lo = bi * KREPRO_BLOCK_SIZE;
        const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
        for (size_t j = 0U; j < len; ++j) {
            sx[j] = std::ldexp(x[lo + static_cast<int64_t>(j)], shift);
        }
        st.push(force_portable ? pareto_eft_sum_block_portable(sx, len)
                               : pareto_eft_sum_block_simd(sx, len));
    }
    const ParetoDD64 scaled = st.finalize();
    if (scaled.hi == 0.0 && scaled.lo == 0.0) return 0.0;
    const double r_hi = std::ldexp(scaled.hi, -shift);
    if (!is_finite_f64_bits(r_hi)) return r_hi;
    const double r_lo = std::ldexp(scaled.lo, -shift);
    return r_hi + r_lo;
}

inline double pareto_krepro_dot_cold_ieee(const double* a, const double* b, int64_t n,
                                          bool force_portable) noexcept {
    constexpr uint64_t ABS_MASK = 0x7FFFFFFFFFFFFFFFULL;
    constexpr uint64_t EXP_MASK = 0x7FF0000000000000ULL;
    bool has_nan = false;
    bool has_pos_inf = false;
    bool has_neg_inf = false;
    double max_abs_a = 0.0;
    double max_abs_b = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double ai = a[i];
        const double bi = b[i];
        if (!is_finite_f64_bits(ai) || !is_finite_f64_bits(bi)) {
            const double p = ai * bi;
            const uint64_t bits = f64_to_u64_bits(p);
            const uint64_t mag = bits & ABS_MASK;
            if (mag > EXP_MASK) {
                has_nan = true;
            } else if (mag == EXP_MASK) {
                if ((bits >> 63U) != 0ULL) {
                    has_neg_inf = true;
                } else {
                    has_pos_inf = true;
                }
            }
        } else {
            const double aa = std::fabs(ai);
            const double ab = std::fabs(bi);
            if (aa > max_abs_a) max_abs_a = aa;
            if (ab > max_abs_b) max_abs_b = ab;
        }
    }
    if (has_nan || (has_pos_inf && has_neg_inf)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (has_pos_inf) return std::numeric_limits<double>::infinity();
    if (has_neg_inf) return -std::numeric_limits<double>::infinity();
    if (max_abs_a == 0.0 || max_abs_b == 0.0) return 0.0;

    int exp_a = 0;
    int exp_b = 0;
    (void)std::frexp(max_abs_a, &exp_a);
    (void)std::frexp(max_abs_b, &exp_b);
    const int shift_a = -exp_a - 2;
    const int shift_b = -exp_b - 2;
    const int total_unshift = -(shift_a + shift_b);
    const size_t n_blocks = krepro_block_count_i64(n);
    ParetoDD64TreeStack st{};
    double sa[KREPRO_BLOCK_SIZE];
    double sb[KREPRO_BLOCK_SIZE];
    for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
        const int64_t lo = bi * KREPRO_BLOCK_SIZE;
        const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
        for (size_t j = 0U; j < len; ++j) {
            sa[j] = std::ldexp(a[lo + static_cast<int64_t>(j)], shift_a);
            sb[j] = std::ldexp(b[lo + static_cast<int64_t>(j)], shift_b);
        }
        st.push(force_portable ? pareto_eft_dot_block_portable(sa, sb, len)
                               : pareto_eft_dot_block_simd(sa, sb, len));
    }
    const ParetoDD64 scaled = st.finalize();
    if (scaled.hi == 0.0 && scaled.lo == 0.0) return 0.0;
    const double r_hi = std::ldexp(scaled.hi, total_unshift);
    if (!is_finite_f64_bits(r_hi)) return r_hi;
    const double r_lo = std::ldexp(scaled.lo, total_unshift);
    return r_hi + r_lo;
}

inline void pareto_soa9_tile_scalar(size_t lo, size_t hi, size_t stride,
                                    const double* q_in, double* q_out, bool fixed_q50) noexcept {
    for (size_t i = lo; i < hi; ++i) {
        double q[9];
        for (size_t k = 0U; k < 9U; ++k) {
            q[k] = sanitize_q9_f64(q_in[k * stride + i]);
        }
        if (fixed_q50) {
            project_monotone_fixed_q50_clean(q);
        } else {
            sort9_clean_branchless(q);
        }
        for (size_t k = 0U; k < 9U; ++k) {
            q_out[k * stride + i] = q[k];
        }
    }
}

inline void pareto_soa9_tile_simd(size_t lo, size_t hi, size_t stride,
                                  const double* q_in, double* q_out, bool fixed_q50) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__AVX512F__) || defined(__AVX2__)
    const double* in0 = q_in + 0U * stride;
    const double* in1 = q_in + 1U * stride;
    const double* in2 = q_in + 2U * stride;
    const double* in3 = q_in + 3U * stride;
    const double* in4 = q_in + 4U * stride;
    const double* in5 = q_in + 5U * stride;
    const double* in6 = q_in + 6U * stride;
    const double* in7 = q_in + 7U * stride;
    const double* in8 = q_in + 8U * stride;

    double* out0 = q_out + 0U * stride;
    double* out1 = q_out + 1U * stride;
    double* out2 = q_out + 2U * stride;
    double* out3 = q_out + 3U * stride;
    double* out4 = q_out + 4U * stride;
    double* out5 = q_out + 5U * stride;
    double* out6 = q_out + 6U * stride;
    double* out7 = q_out + 7U * stride;
    double* out8 = q_out + 8U * stride;
#endif

    size_t i = lo;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float64x2_t v_zero = vdupq_n_f64(0.0);
    const float64x2_t v_pinf = vdupq_n_f64(std::numeric_limits<double>::infinity());
    const float64x2_t v_ninf = vdupq_n_f64(-std::numeric_limits<double>::infinity());
    const float64x2_t v_p025 = vdupq_n_f64(0.25);
    const float64x2_t v_n025 = vdupq_n_f64(-0.25);
    auto san2 = [&](float64x2_t v) noexcept -> float64x2_t {
        const uint64x2_t not_nan = vceqq_f64(v, v);
        const uint64x2_t is_pinf = vceqq_f64(v, v_pinf);
        const uint64x2_t is_ninf = vceqq_f64(v, v_ninf);
        v = vbslq_f64(not_nan, v, v_zero);
        v = vbslq_f64(is_pinf, v_p025, v);
        v = vbslq_f64(is_ninf, v_n025, v);
        return vaddq_f64(v, v_zero);
    };
    auto cs2 = [](float64x2_t& a, float64x2_t& b) noexcept {
        const float64x2_t mn = vminnmq_f64(a, b);
        const float64x2_t mx = vmaxnmq_f64(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 2U <= hi; i += 2U) {
        float64x2_t q0 = san2(vld1q_f64(in0 + i));
        float64x2_t q1 = san2(vld1q_f64(in1 + i));
        float64x2_t q2 = san2(vld1q_f64(in2 + i));
        float64x2_t q3 = san2(vld1q_f64(in3 + i));
        float64x2_t q4 = san2(vld1q_f64(in4 + i));
        float64x2_t q5 = san2(vld1q_f64(in5 + i));
        float64x2_t q6 = san2(vld1q_f64(in6 + i));
        float64x2_t q7 = san2(vld1q_f64(in7 + i));
        float64x2_t q8 = san2(vld1q_f64(in8 + i));
        if (fixed_q50) {
            q0 = vminnmq_f64(q0, q4); q1 = vminnmq_f64(q1, q4);
            q2 = vminnmq_f64(q2, q4); q3 = vminnmq_f64(q3, q4);
            q5 = vmaxnmq_f64(q5, q4); q6 = vmaxnmq_f64(q6, q4);
            q7 = vmaxnmq_f64(q7, q4); q8 = vmaxnmq_f64(q8, q4);
            cs2(q0, q1); cs2(q2, q3); cs2(q0, q2); cs2(q1, q3); cs2(q1, q2);
            cs2(q5, q6); cs2(q7, q8); cs2(q5, q7); cs2(q6, q8); cs2(q6, q7);
        } else {
            cs2(q0, q1); cs2(q3, q4); cs2(q6, q7);
            cs2(q1, q2); cs2(q4, q5); cs2(q7, q8);
            cs2(q0, q1); cs2(q3, q4); cs2(q6, q7);
            cs2(q0, q3); cs2(q3, q6); cs2(q0, q3);
            cs2(q1, q4); cs2(q4, q7); cs2(q1, q4);
            cs2(q2, q5); cs2(q5, q8); cs2(q2, q5);
            cs2(q1, q3); cs2(q5, q7);
            cs2(q2, q6); cs2(q4, q6); cs2(q2, q4);
            cs2(q2, q3); cs2(q5, q6);
        }
        vst1q_f64(out0 + i, q0); vst1q_f64(out1 + i, q1); vst1q_f64(out2 + i, q2);
        vst1q_f64(out3 + i, q3); vst1q_f64(out4 + i, q4); vst1q_f64(out5 + i, q5);
        vst1q_f64(out6 + i, q6); vst1q_f64(out7 + i, q7); vst1q_f64(out8 + i, q8);
    }
#elif defined(__AVX512F__)
    const __m512d v_zero = _mm512_setzero_pd();
    const __m512d v_pinf = _mm512_set1_pd(std::numeric_limits<double>::infinity());
    const __m512d v_ninf = _mm512_set1_pd(-std::numeric_limits<double>::infinity());
    const __m512d v_p025 = _mm512_set1_pd(0.25);
    const __m512d v_n025 = _mm512_set1_pd(-0.25);
    auto san8 = [&](__m512d v) noexcept -> __m512d {
        const __mmask8 is_nan = _mm512_cmp_pd_mask(v, v, _CMP_UNORD_Q);
        const __mmask8 is_pinf = _mm512_cmp_pd_mask(v, v_pinf, _CMP_EQ_OQ);
        const __mmask8 is_ninf = _mm512_cmp_pd_mask(v, v_ninf, _CMP_EQ_OQ);
        v = _mm512_mask_mov_pd(v, is_nan, v_zero);
        v = _mm512_mask_mov_pd(v, is_pinf, v_p025);
        v = _mm512_mask_mov_pd(v, is_ninf, v_n025);
        return _mm512_add_pd(v, v_zero);
    };
    // GCC-12 <avx512fintrin.h> defines _mm512_{min,max}_pd via _mm512_undefined_pd(),
    // which triggers -Werror=maybe-uninitialized under -O3 -march=native.
    // All-ones masked _mm512_mask_{min,max}_pd(a, 0xFFU, a, b) passes initialized `a`
    // as merge-src and lowers to identical unmasked EVEX vminpd/vmaxpd.
    auto min8 = [](__m512d a, __m512d b) noexcept -> __m512d {
        return _mm512_mask_min_pd(a, static_cast<__mmask8>(0xFFU), a, b);
    };
    auto max8 = [](__m512d a, __m512d b) noexcept -> __m512d {
        return _mm512_mask_max_pd(a, static_cast<__mmask8>(0xFFU), a, b);
    };
    auto cs8 = [&](__m512d& a, __m512d& b) noexcept {
        const __m512d mn = min8(a, b);
        const __m512d mx = max8(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 8U <= hi; i += 8U) {
        __m512d q0 = san8(_mm512_loadu_pd(in0 + i));
        __m512d q1 = san8(_mm512_loadu_pd(in1 + i));
        __m512d q2 = san8(_mm512_loadu_pd(in2 + i));
        __m512d q3 = san8(_mm512_loadu_pd(in3 + i));
        __m512d q4 = san8(_mm512_loadu_pd(in4 + i));
        __m512d q5 = san8(_mm512_loadu_pd(in5 + i));
        __m512d q6 = san8(_mm512_loadu_pd(in6 + i));
        __m512d q7 = san8(_mm512_loadu_pd(in7 + i));
        __m512d q8 = san8(_mm512_loadu_pd(in8 + i));
        if (fixed_q50) {
            q0 = min8(q0, q4); q1 = min8(q1, q4);
            q2 = min8(q2, q4); q3 = min8(q3, q4);
            q5 = max8(q5, q4); q6 = max8(q6, q4);
            q7 = max8(q7, q4); q8 = max8(q8, q4);
            cs8(q0, q1); cs8(q2, q3); cs8(q0, q2); cs8(q1, q3); cs8(q1, q2);
            cs8(q5, q6); cs8(q7, q8); cs8(q5, q7); cs8(q6, q8); cs8(q6, q7);
        } else {
            cs8(q0, q1); cs8(q3, q4); cs8(q6, q7);
            cs8(q1, q2); cs8(q4, q5); cs8(q7, q8);
            cs8(q0, q1); cs8(q3, q4); cs8(q6, q7);
            cs8(q0, q3); cs8(q3, q6); cs8(q0, q3);
            cs8(q1, q4); cs8(q4, q7); cs8(q1, q4);
            cs8(q2, q5); cs8(q5, q8); cs8(q2, q5);
            cs8(q1, q3); cs8(q5, q7);
            cs8(q2, q6); cs8(q4, q6); cs8(q2, q4);
            cs8(q2, q3); cs8(q5, q6);
        }
        _mm512_storeu_pd(out0 + i, q0); _mm512_storeu_pd(out1 + i, q1); _mm512_storeu_pd(out2 + i, q2);
        _mm512_storeu_pd(out3 + i, q3); _mm512_storeu_pd(out4 + i, q4); _mm512_storeu_pd(out5 + i, q5);
        _mm512_storeu_pd(out6 + i, q6); _mm512_storeu_pd(out7 + i, q7); _mm512_storeu_pd(out8 + i, q8);
    }
#elif defined(__AVX2__)
    const __m256d v_zero = _mm256_setzero_pd();
    const __m256d v_pinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    const __m256d v_ninf = _mm256_set1_pd(-std::numeric_limits<double>::infinity());
    const __m256d v_p025 = _mm256_set1_pd(0.25);
    const __m256d v_n025 = _mm256_set1_pd(-0.25);
    auto san4 = [&](__m256d v) noexcept -> __m256d {
        const __m256d is_nan = _mm256_cmp_pd(v, v, _CMP_UNORD_Q);
        const __m256d is_pinf = _mm256_cmp_pd(v, v_pinf, _CMP_EQ_OQ);
        const __m256d is_ninf = _mm256_cmp_pd(v, v_ninf, _CMP_EQ_OQ);
        v = _mm256_blendv_pd(v, v_zero, is_nan);
        v = _mm256_blendv_pd(v, v_p025, is_pinf);
        v = _mm256_blendv_pd(v, v_n025, is_ninf);
        return _mm256_add_pd(v, v_zero);
    };
    auto cs4 = [](__m256d& a, __m256d& b) noexcept {
        const __m256d mn = _mm256_min_pd(a, b);
        const __m256d mx = _mm256_max_pd(a, b);
        a = mn;
        b = mx;
    };
    for (; i + 4U <= hi; i += 4U) {
        __m256d q0 = san4(_mm256_loadu_pd(in0 + i));
        __m256d q1 = san4(_mm256_loadu_pd(in1 + i));
        __m256d q2 = san4(_mm256_loadu_pd(in2 + i));
        __m256d q3 = san4(_mm256_loadu_pd(in3 + i));
        __m256d q4 = san4(_mm256_loadu_pd(in4 + i));
        __m256d q5 = san4(_mm256_loadu_pd(in5 + i));
        __m256d q6 = san4(_mm256_loadu_pd(in6 + i));
        __m256d q7 = san4(_mm256_loadu_pd(in7 + i));
        __m256d q8 = san4(_mm256_loadu_pd(in8 + i));
        if (fixed_q50) {
            q0 = _mm256_min_pd(q0, q4); q1 = _mm256_min_pd(q1, q4);
            q2 = _mm256_min_pd(q2, q4); q3 = _mm256_min_pd(q3, q4);
            q5 = _mm256_max_pd(q5, q4); q6 = _mm256_max_pd(q6, q4);
            q7 = _mm256_max_pd(q7, q4); q8 = _mm256_max_pd(q8, q4);
            cs4(q0, q1); cs4(q2, q3); cs4(q0, q2); cs4(q1, q3); cs4(q1, q2);
            cs4(q5, q6); cs4(q7, q8); cs4(q5, q7); cs4(q6, q8); cs4(q6, q7);
        } else {
            cs4(q0, q1); cs4(q3, q4); cs4(q6, q7);
            cs4(q1, q2); cs4(q4, q5); cs4(q7, q8);
            cs4(q0, q1); cs4(q3, q4); cs4(q6, q7);
            cs4(q0, q3); cs4(q3, q6); cs4(q0, q3);
            cs4(q1, q4); cs4(q4, q7); cs4(q1, q4);
            cs4(q2, q5); cs4(q5, q8); cs4(q2, q5);
            cs4(q1, q3); cs4(q5, q7);
            cs4(q2, q6); cs4(q4, q6); cs4(q2, q4);
            cs4(q2, q3); cs4(q5, q6);
        }
        _mm256_storeu_pd(out0 + i, q0); _mm256_storeu_pd(out1 + i, q1); _mm256_storeu_pd(out2 + i, q2);
        _mm256_storeu_pd(out3 + i, q3); _mm256_storeu_pd(out4 + i, q4); _mm256_storeu_pd(out5 + i, q5);
        _mm256_storeu_pd(out6 + i, q6); _mm256_storeu_pd(out7 + i, q7); _mm256_storeu_pd(out8 + i, q8);
    }
#endif
    if (i < hi) {
        pareto_soa9_tile_scalar(i, hi, stride, q_in, q_out, fixed_q50);
    }
}

/* Column-pivoted Householder QR least-squares solver for A (m x p, col-major) * x = y (m).
 * Avoids normal equations B^T B (no condition-number squaring cond(B) -> cond(B)^2) and uses
 * dyadic scale-safe column norms + relative numerical rank threshold. */
inline void solve_ls_pivoted_qr(
    size_t m,
    size_t p,
    std::vector<double>& a_col,
    std::vector<double>& y_rhs,
    std::vector<double>& v_buf,
    std::vector<size_t>& perm,
    std::vector<double>& z_buf,
    std::vector<double>& x_out
) {
    x_out.assign(p, 0.0);
    if (m == 0 || p == 0) return;
    perm.resize(p);
    for (size_t j = 0; j < p; ++j) perm[j] = j;
    v_buf.resize(m);

    auto col_norm_from = [&](size_t col, size_t start_row) noexcept -> double {
        const double* cptr = a_col.data() + col * m;
        double scale = 0.0;
        for (size_t i = start_row; i < m; ++i) {
            double av = std::fabs(cptr[i]);
            if (av > scale) scale = av;
        }
        if (!(scale > 0.0) || !std::isfinite(scale)) return scale;
        int exp_s = 0;
        std::frexp(scale, &exp_s);
        double ss = 0.0;
        for (size_t i = start_row; i < m; ++i) {
            double d = std::ldexp(cptr[i], -exp_s);
            ss += d * d;
        }
        return std::ldexp(std::sqrt(ss), exp_s);
    };

    const size_t k_lim = std::min(m, p);
    for (size_t k = 0; k < k_lim; ++k) {
        size_t piv = k;
        double best_norm = col_norm_from(k, k);
        for (size_t j = k + 1; j < p; ++j) {
            double cn = col_norm_from(j, k);
            if (cn > best_norm) {
                best_norm = cn;
                piv = j;
            }
        }
        if (piv != k) {
            double* ck = a_col.data() + k * m;
            double* cp = a_col.data() + piv * m;
            for (size_t i = 0; i < m; ++i) std::swap(ck[i], cp[i]);
            std::swap(perm[k], perm[piv]);
        }
        if (!(best_norm > 0.0) || !std::isfinite(best_norm)) {
            a_col[k * m + k] = 0.0;
            continue;
        }
        double* ck = a_col.data() + k * m;
        const double x0 = ck[k];
        const double alpha = (x0 >= 0.0) ? -best_norm : best_norm;
        const double v0 = x0 - alpha;
        if (v0 == 0.0 || !std::isfinite(v0)) {
            ck[k] = alpha;
            continue;
        }
        const size_t sub_len = m - k;
        v_buf[0] = 1.0;
        for (size_t r = 1; r < sub_len; ++r) {
            v_buf[r] = ck[k + r] / v0;
        }
        const double tau = -v0 / alpha;
        ck[k] = alpha;
        for (size_t r = 1; r < sub_len; ++r) ck[k + r] = 0.0;

        for (size_t j = k + 1; j < p; ++j) {
            double* cj = a_col.data() + j * m;
            double dot = cj[k];
            for (size_t r = 1; r < sub_len; ++r) dot += v_buf[r] * cj[k + r];
            const double s = tau * dot;
            cj[k] -= s;
            for (size_t r = 1; r < sub_len; ++r) cj[k + r] -= s * v_buf[r];
        }
        double ydot = y_rhs[k];
        for (size_t r = 1; r < sub_len; ++r) ydot += v_buf[r] * y_rhs[k + r];
        const double ys = tau * ydot;
        y_rhs[k] -= ys;
        for (size_t r = 1; r < sub_len; ++r) y_rhs[k + r] -= ys * v_buf[r];
    }

    const double max_diag = std::fabs(a_col[0]);
    if (!(max_diag > 0.0) || !std::isfinite(max_diag)) return;
    const double tol = static_cast<double>(std::max(m, p)) *
                       std::numeric_limits<double>::epsilon() * max_diag;
    size_t rk = 0;
    while (rk < k_lim && std::isfinite(a_col[rk * m + rk]) &&
           std::fabs(a_col[rk * m + rk]) > tol) {
        ++rk;
    }
    if (rk == 0) return;

    z_buf.assign(p, 0.0);
    for (size_t step = rk; step-- > 0;) {
        double sum = y_rhs[step];
        for (size_t j = step + 1; j < rk; ++j) {
            sum -= a_col[j * m + step] * z_buf[j];
        }
        const double diag = a_col[step * m + step];
        const double val = sum / diag;
        z_buf[step] = std::isfinite(val) ? val : 0.0;
    }
    for (size_t j = 0; j < rk; ++j) {
        x_out[perm[j]] = z_buf[j];
    }
}

/* Exact IEEE-754 0.0-ULP parity with Python `argsort(v, kind="mergesort") + cumsum(w_s)`:
 * sums weights strictly in stable-sorted value order (`VW`), then binary-searches
 * normalized cumulative weights `cdf[i] / total_w >= qc` (side='left'). */
struct VW {
    double v;
    double w;
};

inline void prepare_sorted_weighted_cdf(std::vector<VW>& vw, std::vector<double>& cdf_norm, double& total_w) {
    std::stable_sort(vw.begin(), vw.end(), [](const VW& a, const VW& b) {
        return total_lt_f64(a.v, b.v);
    });
    const size_t n = vw.size();
    cdf_norm.resize(n);
    double max_w = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (vw[i].w > max_w) max_w = vw[i].w;
    }
    if (!(max_w > 0.0) || !std::isfinite(max_w)) {
        total_w = 0.0;
        return;
    }
    /* Exact power-of-2 rescaling via frexp/ldexp: ZERO mantissa rounding (0.0 ULP!)
     * while preventing overflow on 1e308 weights AND underflow on 1e-300 weights! */
    int exp_max = 0;
    std::frexp(max_w, &exp_max);
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) {
        acc += std::ldexp(vw[i].w, -exp_max);
        cdf_norm[i] = acc;
    }
    total_w = acc;
    if (total_w > 0.0) {
        for (size_t i = 0; i < n; ++i) {
            cdf_norm[i] /= total_w;
        }
    }
}

inline double lookup_weighted_quantile_sorted(
    const std::vector<VW>& vw,
    const std::vector<double>& cdf_norm,
    double qc
) {
    if (std::isnan(qc)) return std::numeric_limits<double>::quiet_NaN();
    if (vw.empty()) return 0.0;
    auto it = std::lower_bound(cdf_norm.begin(), cdf_norm.end(), qc);
    size_t idx = static_cast<size_t>(it - cdf_norm.begin());
    if (idx >= vw.size()) idx = vw.size() - 1;
    return vw[idx].v;
}

struct F32Idx {
    float val;
    int64_t idx;
};

struct F64Idx {
    double val;
    int64_t idx;
};

/* Exact FP32 average-rank RankIC matching `_fast_rank_ic_prepped` (FP64 accumulation). */
inline double fast_rank_ic_prepped_cpp(
    int64_t n,
    const double* pred,
    const double* ly,
    double n_y,
    std::vector<F32Idx>& sbuf,
    std::vector<double>& ranks
) {
    if (n < 2 || n_y <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    sbuf.resize(static_cast<size_t>(n));
    ranks.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        sbuf[static_cast<size_t>(i)] = {static_cast<float>(pred[i]), i};
    }
    std::sort(sbuf.begin(), sbuf.end(), [](const F32Idx& a, const F32Idx& b) {
        bool an = std::isnan(a.val);
        bool bn = std::isnan(b.val);
        if (an != bn) return !an;
        if (an && bn) return a.idx < b.idx;
        if (a.val != b.val) return a.val < b.val;
        return a.idx < b.idx;
    });

    int64_t i = 0;
    double sum_r = 0.0;
    while (i < n) {
        int64_t j = i + 1;
        bool i_nan = std::isnan(sbuf[static_cast<size_t>(i)].val);
        if (!i_nan) {
            float v0 = sbuf[static_cast<size_t>(i)].val;
            while (j < n && !std::isnan(sbuf[static_cast<size_t>(j)].val) &&
                   sbuf[static_cast<size_t>(j)].val == v0) {
                ++j;
            }
        }
        double avg_r = static_cast<double>(
            static_cast<float>(0.5 * (static_cast<double>(i + 1) + static_cast<double>(j)))
        );
        for (int64_t k = i; k < j; ++k) {
            ranks[static_cast<size_t>(sbuf[static_cast<size_t>(k)].idx)] = avg_r;
        }
        sum_r += avg_r * static_cast<double>(j - i);
        i = j;
    }

    double mean_r = sum_r / static_cast<double>(n);
    double dot = 0.0;
    double ss = 0.0;
    for (int64_t k = 0; k < n; ++k) {
        double cx = ranks[static_cast<size_t>(k)] - mean_r;
        dot += cx * ly[k];
        ss += cx * cx;
    }
    double denom = std::sqrt(ss) * std::sqrt(n_y);
    if (denom <= 0.0 || !std::isfinite(denom)) return std::numeric_limits<double>::quiet_NaN();
    double val = dot / denom;
    return std::isfinite(val) ? clamp_d(val, -1.0, 1.0) : std::numeric_limits<double>::quiet_NaN();
}

}  // namespace

extern "C" {

int pareto_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

int32_t pareto_last_error_code(void) {
    return g_pareto_last_error;
}

void acklam_norm_ppf_array_f64(int64_t n, const double* p, double* out, int n_threads) {
    set_pareto_error(0);
    if (n <= 0 || p == nullptr || out == nullptr) {
        if (n < 0 || (n > 0 && (p == nullptr || out == nullptr))) set_pareto_error(1);
        return;
    }
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 1024) num_threads(nt) if (n >= 4096 && nt > 1)
    for (int64_t i = 0; i < n; ++i) {
        out[i] = acklam_norm_ppf_scalar(clamp_d(p[i], 1e-12, 1.0 - 1e-12));
    }
}

void wns_geo_session_transform_f64(
    int64_t n_rows,
    int64_t n_sess,
    const int64_t* bounds,
    const double* pred,
    double c_tanh,
    double* out_h_geo,
    double* out_z_blom,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || n_sess <= 0 || bounds == nullptr || pred == nullptr ||
        out_h_geo == nullptr || out_z_blom == nullptr ||
        !valid_disjoint_bounds(bounds, n_sess, n_rows)) {
        if (n_rows < 0 || n_sess < 0 || (n_sess > 0 && !valid_disjoint_bounds(bounds, n_sess, n_rows))) {
            set_pareto_error(1);
        }
        return;
    }
    if (!(c_tanh > 0.0) || !std::isfinite(c_tanh)) c_tanh = 3.0;
    int nt = effective_threads(n_threads);

    #pragma omp parallel num_threads(nt) if (n_sess >= 2 && nt > 1)
    {
        std::vector<double> clean;
        std::vector<double> svals;
        std::vector<double> abs_dev;
        std::vector<F64Idx> pairs;

        #pragma omp for schedule(static)
        for (int64_t s = 0; s < n_sess; ++s) {
            int64_t lo = bounds[2 * s];
            int64_t hi = bounds[2 * s + 1];
            int64_t n = hi - lo;
            if (n <= 0) continue;
            if (n < 2) {
                out_h_geo[lo] = 0.0;
                out_z_blom[lo] = 0.0;
                continue;
            }
            try {
                svals.clear();
                svals.reserve(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    double v = pred[lo + i];
                    if (std::isfinite(v)) svals.push_back(v);
                }
                double med = 0.0;
                if (!svals.empty()) {
                    std::sort(svals.begin(), svals.end());
                    med = sorted_quantile_lin(svals.data(), static_cast<int64_t>(svals.size()), 0.5);
                }

                clean.resize(static_cast<size_t>(n));
                pairs.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    double v = pred[lo + i];
                    if (!std::isfinite(v)) v = med;
                    clean[static_cast<size_t>(i)] = v;
                    pairs[static_cast<size_t>(i)] = {v, i};
                }

                std::sort(pairs.begin(), pairs.end(), [](const F64Idx& a, const F64Idx& b) {
                    if (a.val != b.val) return a.val < b.val;
                    return a.idx < b.idx;
                });

                svals.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) svals[static_cast<size_t>(i)] = pairs[static_cast<size_t>(i)].val;
                double m_raw = sorted_quantile_lin(svals.data(), n, 0.5);
                double q25_raw = sorted_quantile_lin(svals.data(), n, 0.25);
                double q75_raw = sorted_quantile_lin(svals.data(), n, 0.75);
                // C1-P2-1: Dyadically prescale when core quartiles exceed 1e100 (e.g. +-1e308)
                // so q75 - q25, svals - m, and variance sums never overflow to +inf / NaN.
                double core_max = std::max(
                    std::fabs(m_raw), std::max(std::fabs(q25_raw), std::fabs(q75_raw))
                );
                int exp_w = 0;
                if (core_max > 1e100) {
                    std::frexp(core_max, &exp_w);
                }
                double m = (exp_w == 0) ? m_raw : std::ldexp(m_raw, -exp_w);
                double q25 = (exp_w == 0) ? q25_raw : std::ldexp(q25_raw, -exp_w);
                double q75 = (exp_w == 0) ? q75_raw : std::ldexp(q75_raw, -exp_w);
                double iqr = q75 - q25;

                abs_dev.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    double sv = (exp_w == 0) ? svals[static_cast<size_t>(i)]
                                             : std::ldexp(svals[static_cast<size_t>(i)], -exp_w);
                    abs_dev[static_cast<size_t>(i)] = std::fabs(sv - m);
                }
                std::sort(abs_dev.begin(), abs_dev.end(), total_lt_f64);
                double mad = sorted_quantile_lin(abs_dev.data(), n, 0.5);

                double sig = std::max(1.4826 * mad, iqr / 1.3489795003921634);
                const double tol_1e8 = (exp_w == 0) ? 1e-8 : std::ldexp(1e-8, -exp_w);
                const double tol_1e12 = (exp_w == 0) ? 1e-12 : std::ldexp(1e-12, -exp_w);
                if (sig <= tol_1e8) {
                    double max_c = std::max(std::fabs(svals.front()), std::fabs(svals.back()));
                    int exp_sd = 0;
                    if (max_c > 1e100) {
                        std::frexp(max_c, &exp_sd);
                    }
                    double mu_off = 0.0;
                    double m_sd = (exp_sd == 0) ? m_raw : std::ldexp(m_raw, -exp_sd);
                    for (int64_t i = 0; i < n; ++i) {
                        double cv = (exp_sd == 0) ? clean[static_cast<size_t>(i)]
                                                  : std::ldexp(clean[static_cast<size_t>(i)], -exp_sd);
                        mu_off += (cv - m_sd);
                    }
                    mu_off /= static_cast<double>(n);
                    double vv = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double cv = (exp_sd == 0) ? clean[static_cast<size_t>(i)]
                                                  : std::ldexp(clean[static_cast<size_t>(i)], -exp_sd);
                        double d = (cv - m_sd) - mu_off;
                        vv += d * d;
                    }
                    double sig_sd = std::sqrt(vv / static_cast<double>(n));
                    exp_w = exp_sd;
                    m = m_sd;
                    sig = sig_sd;
                }
                const double eff_tol_1e12 = (exp_w == 0) ? 1e-12 : std::ldexp(1e-12, -exp_w);
                (void)tol_1e12;

                if (!(sig > eff_tol_1e12) || !std::isfinite(sig)) {
                    for (int64_t i = 0; i < n; ++i) out_h_geo[lo + i] = 0.0;
                } else {
                    double h_sum = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double cv = (exp_w == 0) ? clean[static_cast<size_t>(i)]
                                                 : std::ldexp(clean[static_cast<size_t>(i)], -exp_w);
                        double arg = ((cv - m) / sig) / c_tanh;
                        double hv = c_tanh * std::tanh(arg);
                        out_h_geo[lo + i] = hv;
                        h_sum += hv;
                    }
                    double h_mu = h_sum / static_cast<double>(n);
                    double h_ss = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double d = out_h_geo[lo + i] - h_mu;
                        out_h_geo[lo + i] = d;
                        h_ss += d * d;
                    }
                    double h_sd = std::sqrt(h_ss / static_cast<double>(n));
                    if (h_sd > 1e-12) {
                        double inv_sd = 1.0 / h_sd;
                        for (int64_t i = 0; i < n; ++i) out_h_geo[lo + i] *= inv_sd;
                    } else {
                        for (int64_t i = 0; i < n; ++i) out_h_geo[lo + i] = 0.0;
                    }
                }

                double inv_denom = 1.0 / (static_cast<double>(n) + 0.25);
                double z_sum = 0.0;
                int64_t i = 0;
                while (i < n) {
                    int64_t j = i + 1;
                    double v0 = pairs[static_cast<size_t>(i)].val;
                    while (j < n && pairs[static_cast<size_t>(j)].val == v0) ++j;
                    double r_mid = 0.5 * (static_cast<double>(i + 1) + static_cast<double>(j));
                    double p = clamp_d((r_mid - 0.375) * inv_denom, 1e-12, 1.0 - 1e-12);
                    double g = acklam_norm_ppf_scalar(p);
                    for (int64_t k = i; k < j; ++k) {
                        out_z_blom[lo + pairs[static_cast<size_t>(k)].idx] = g;
                    }
                    z_sum += g * static_cast<double>(j - i);
                    i = j;
                }
                double z_mu = z_sum / static_cast<double>(n);
                double z_ss = 0.0;
                for (int64_t k = 0; k < n; ++k) {
                    double d = out_z_blom[lo + k] - z_mu;
                    out_z_blom[lo + k] = d;
                    z_ss += d * d;
                }
                double z_sd = std::sqrt(z_ss / static_cast<double>(n));
                if (z_sd > 1e-12) {
                    double inv_zsd = 1.0 / z_sd;
                    for (int64_t k = 0; k < n; ++k) out_z_blom[lo + k] *= inv_zsd;
                } else {
                    for (int64_t k = 0; k < n; ++k) out_z_blom[lo + k] = 0.0;
                }
            } catch (...) {
                for (int64_t i = 0; i < n; ++i) {
                    out_h_geo[lo + i] = 0.0;
                    out_z_blom[lo + i] = 0.0;
                }
            }
        }
    }
}

void neutralize_sessions_f64(
    int64_t n_rows,
    int64_t n_exp,
    int64_t n_sess,
    const int64_t* bounds,
    const double* score,
    const double* exposures,
    double ridge_lambda,
    double gamma,
    int include_intercept,
    double* out,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || n_sess <= 0 || n_exp < 0 || bounds == nullptr || score == nullptr ||
        out == nullptr || !std::isfinite(gamma) || !std::isfinite(ridge_lambda) ||
        ridge_lambda < 0.0 || !valid_disjoint_bounds(bounds, n_sess, n_rows) ||
        (n_exp > 0 && !safe_mul_i64_fits_size(n_rows, n_exp))) {
        set_pareto_error(1);
        return;
    }
    int nt = effective_threads(n_threads);

    #pragma omp parallel num_threads(nt) if (n_sess >= 2 && nt > 1)
    {
        std::vector<double> s_seg;
        std::vector<double> col_fin;
        std::vector<double> b_mat;
        std::vector<double> qr_a;
        std::vector<double> qr_y;
        std::vector<double> qr_v;
        std::vector<size_t> qr_perm;
        std::vector<double> qr_z;
        std::vector<double> beta;
        std::vector<double> s_perp;

        #pragma omp for schedule(static)
        for (int64_t s = 0; s < n_sess; ++s) {
            int64_t lo = bounds[2 * s];
            int64_t hi = bounds[2 * s + 1];
            int64_t n = hi - lo;
            if (n <= 0) continue;

            try {
                s_seg.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    double v = score[lo + i];
                    s_seg[static_cast<size_t>(i)] = std::isfinite(v) ? v : 0.0;
                }
                if (gamma <= 0.0 || n <= 2 || n_exp <= 0 || exposures == nullptr ||
                    n_exp > static_cast<int64_t>(std::numeric_limits<int>::max() - 1)) {
                    std::memcpy(out + lo, s_seg.data(), static_cast<size_t>(n) * sizeof(double));
                    continue;
                }

                const size_t max_p = static_cast<size_t>(n_exp) + (include_intercept ? 1u : 0u);
                b_mat.assign(static_cast<size_t>(n) * max_p, 0.0);
                int p = 0;
                if (include_intercept) {
                    for (int64_t i = 0; i < n; ++i) b_mat[static_cast<size_t>(i) * max_p] = 1.0;
                    p = 1;
                }

                int n_active_exp = 0;
                for (int64_t j = 0; j < n_exp; ++j) {
                    col_fin.clear();
                    col_fin.reserve(static_cast<size_t>(n));
                    for (int64_t i = 0; i < n; ++i) {
                        double v = exposures[(lo + i) * n_exp + j];
                        if (std::isfinite(v)) col_fin.push_back(v);
                    }
                    if (col_fin.empty()) continue;
                    std::sort(col_fin.begin(), col_fin.end());
                    double med = sorted_quantile_lin(col_fin.data(), static_cast<int64_t>(col_fin.size()), 0.5);
                    // C1-P2-1: Dyadic prescaling of extreme finite columns (e.g. +-1e308) prevents
                    // fv - med overflow to +-inf -> NaN before standardization.
                    double col_max = std::max(std::fabs(col_fin.front()), std::fabs(col_fin.back()));
                    int exp_col = 0;
                    if (col_max > 1e100) {
                        std::frexp(col_max, &exp_col);
                    }
                    const double med_s = (exp_col == 0) ? med : std::ldexp(med, -exp_col);

                    double mean_off = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double v = exposures[(lo + i) * n_exp + j];
                        double fv = std::isfinite(v) ? v : med;
                        double fv_s = (exp_col == 0) ? fv : std::ldexp(fv, -exp_col);
                        mean_off += (fv_s - med_s);
                    }
                    mean_off /= static_cast<double>(n);

                    double max_dev = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double v = exposures[(lo + i) * n_exp + j];
                        double fv = std::isfinite(v) ? v : med;
                        double fv_s = (exp_col == 0) ? fv : std::ldexp(fv, -exp_col);
                        double ad = std::fabs((fv_s - med_s) - mean_off);
                        if (ad > max_dev) max_dev = ad;
                    }
                    double sd = 0.0;
                    if (max_dev > 0.0 && std::isfinite(max_dev)) {
                        int exp_d = 0;
                        std::frexp(max_dev, &exp_d);
                        double ss = 0.0;
                        for (int64_t i = 0; i < n; ++i) {
                            double v = exposures[(lo + i) * n_exp + j];
                            double fv = std::isfinite(v) ? v : med;
                            double fv_s = (exp_col == 0) ? fv : std::ldexp(fv, -exp_col);
                            double d = std::ldexp((fv_s - med_s) - mean_off, -exp_d);
                            ss += d * d;
                        }
                        sd = std::ldexp(std::sqrt(ss / static_cast<double>(n)), exp_d);
                    }
                    const double sd_tol = (exp_col == 0) ? 1e-12 : std::ldexp(1e-12, -exp_col);
                    if (sd > sd_tol && std::isfinite(sd)) {
                        int exp_sd = 0;
                        std::frexp(sd, &exp_sd);
                        const double inv_sd_scaled = 1.0 / std::ldexp(sd, -exp_sd);
                        bool any_nz = false;
                        for (int64_t i = 0; i < n; ++i) {
                            double v = exposures[(lo + i) * n_exp + j];
                            double fv = std::isfinite(v) ? v : med;
                            double fv_s = (exp_col == 0) ? fv : std::ldexp(fv, -exp_col);
                            double d = std::ldexp((fv_s - med_s) - mean_off, -exp_sd);
                            double z = clamp_d(d * inv_sd_scaled, -5.0, 5.0);
                            b_mat[static_cast<size_t>(i) * max_p + p] = z;
                            if (z != 0.0) any_nz = true;
                        }
                        if (any_nz) {
                            ++p;
                            ++n_active_exp;
                        }
                    }
                }

                if (n_active_exp == 0) {
                    std::memcpy(out + lo, s_seg.data(), static_cast<size_t>(n) * sizeof(double));
                    continue;
                }

                const size_t pu = static_cast<size_t>(p);
                const size_t nu = static_cast<size_t>(n);

                // C12-FIN-P1-2: Dyadically prescale s_seg (exact 0-ULP radix-2 shift) before
                // QR Householder dot products, residual subtraction, and 0 < gamma < 1 variance
                // blending so finite |score| across [2^-1000, DBL_MAX] never overflows/underflows.
                double score_max = 0.0;
                for (size_t i = 0; i < nu; ++i) {
                    double av = std::fabs(s_seg[i]);
                    if (av > score_max) score_max = av;
                }
                if (!(score_max > 0.0) || !std::isfinite(score_max)) {
                    std::memset(out + lo, 0, nu * sizeof(double));
                    continue;
                }
                int exp_s = 0;
                std::frexp(score_max, &exp_s);
                for (size_t i = 0; i < nu; ++i) {
                    s_seg[i] = std::ldexp(s_seg[i], -exp_s);
                }

                const size_t start_pen = include_intercept ? 1u : 0u;
                const bool use_ridge = (ridge_lambda > 0.0 && pu > start_pen);
                const size_t n_pen = use_ridge ? (pu - start_pen) : 0u;
                const size_t m_aug = nu + n_pen;
                // CN-P2-02: Compute sqrt_pen without multiplying ridge_lambda * n (avoids +inf at
                // ridge=1e308, n=10); in the asymptotic ridge limit (sqrt_pen > 1e40 vs |b|<=5),
                // penalized slopes shrink to < 1e-76 (exact 0.0 in FP64) while intercept stays exact.
                const double sqrt_pen =
                    use_ridge ? (std::sqrt(ridge_lambda) * std::sqrt(static_cast<double>(n) / 100.0))
                              : 0.0;
                if (use_ridge && (!std::isfinite(sqrt_pen) || sqrt_pen > 1e40)) {
                    beta.assign(pu, 0.0);
                    if (include_intercept) {
                        double ssum = 0.0;
                        for (size_t i = 0; i < nu; ++i) {
                            ssum += s_seg[i];
                        }
                        beta[0] = ssum / static_cast<double>(n);
                    }
                } else {
                    qr_a.assign(m_aug * pu, 0.0);
                    qr_y.assign(m_aug, 0.0);
                    for (size_t i = 0; i < nu; ++i) {
                        qr_y[i] = s_seg[i];
                        const double* bi = &b_mat[i * max_p];
                        for (size_t c = 0; c < pu; ++c) {
                            qr_a[c * m_aug + i] = bi[c];
                        }
                    }
                    if (use_ridge) {
                        for (size_t k = 0; k < n_pen; ++k) {
                            const size_t col = start_pen + k;
                            qr_a[col * m_aug + (nu + k)] = sqrt_pen;
                        }
                    }
                    solve_ls_pivoted_qr(m_aug, pu, qr_a, qr_y, qr_v, qr_perm, qr_z, beta);
                }

                s_perp.resize(nu);
                double max_abs_perp = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    const double* bi = &b_mat[static_cast<size_t>(i) * max_p];
                    double fit = 0.0;
                    for (int r = 0; r < p; ++r) fit += bi[r] * beta[static_cast<size_t>(r)];
                    const double rp = s_seg[static_cast<size_t>(i)] - fit;
                    s_perp[static_cast<size_t>(i)] = rp;
                    const double ar = std::fabs(rp);
                    if (ar > max_abs_perp) max_abs_perp = ar;
                }

                if (gamma >= 1.0) {
                    // Rescale exact 0-ULP radix-2 shift back to score units. If a mathematical
                    // residual exceeds DBL_MAX (e.g. [-1.5e308 - 0.75e308 = -2.25e308]), apply
                    // the minimal uniform dyadic back-off shift so every output stays finite while
                    // preserving exact zero-mean orthogonality and cross-sectional ratios.
                    int eff_exp = exp_s;
                    if (max_abs_perp > 0.0 && std::isfinite(max_abs_perp)) {
                        while (eff_exp > -1074 && !std::isfinite(std::ldexp(max_abs_perp, eff_exp))) {
                            --eff_exp;
                        }
                    }
                    for (size_t i = 0; i < nu; ++i) {
                        out[lo + static_cast<int64_t>(i)] = std::ldexp(s_perp[i], eff_exp);
                    }
                } else {
                    double mb = 0.0, mp = 0.0;
                    for (size_t i = 0; i < nu; ++i) {
                        mb += s_seg[i];
                        mp += s_perp[i];
                    }
                    mb /= static_cast<double>(n);
                    mp /= static_cast<double>(n);
                    double max_db = 0.0, max_dp = 0.0;
                    for (size_t i = 0; i < nu; ++i) {
                        double adb = std::fabs(s_seg[i] - mb);
                        double adp = std::fabs(s_perp[i] - mp);
                        if (adb > max_db) max_db = adb;
                        if (adp > max_dp) max_dp = adp;
                    }
                    double sdb = 0.0, sdp = 0.0;
                    if (max_db > 0.0 && std::isfinite(max_db)) {
                        int eb = 0;
                        std::frexp(max_db, &eb);
                        double vb = 0.0;
                        for (size_t i = 0; i < nu; ++i) {
                            double d = std::ldexp(s_seg[i] - mb, -eb);
                            vb += d * d;
                        }
                        sdb = std::ldexp(std::sqrt(vb / static_cast<double>(n)), eb);
                    }
                    if (max_dp > 0.0 && std::isfinite(max_dp)) {
                        int ep = 0;
                        std::frexp(max_dp, &ep);
                        double vp = 0.0;
                        for (size_t i = 0; i < nu; ++i) {
                            double d = std::ldexp(s_perp[i] - mp, -ep);
                            vp += d * d;
                        }
                        sdp = std::ldexp(std::sqrt(vp / static_cast<double>(n)), ep);
                    }
                    if (sdb > 1e-12 && sdp > 1e-12 && std::isfinite(sdb) && std::isfinite(sdp)) {
                        // Scale-invariant standardized blend (exp_s cancels identically).
                        double w1 = (1.0 - gamma) / sdb;
                        double w2 = gamma / sdp;
                        for (size_t i = 0; i < nu; ++i) {
                            out[lo + static_cast<int64_t>(i)] = w1 * s_seg[i] + w2 * s_perp[i];
                        }
                    } else {
                        double max_bl = 0.0;
                        for (size_t i = 0; i < nu; ++i) {
                            double bval = (1.0 - gamma) * s_seg[i] + gamma * s_perp[i];
                            s_perp[i] = bval;
                            double ab = std::fabs(bval);
                            if (ab > max_bl) max_bl = ab;
                        }
                        int eff_exp = exp_s;
                        if (max_bl > 0.0 && std::isfinite(max_bl)) {
                            while (eff_exp > -1074 && !std::isfinite(std::ldexp(max_bl, eff_exp))) {
                                --eff_exp;
                            }
                        }
                        for (size_t i = 0; i < nu; ++i) {
                            out[lo + static_cast<int64_t>(i)] = std::ldexp(s_perp[i], eff_exp);
                        }
                    }
                }
            } catch (...) {
                for (int64_t i = 0; i < n; ++i) {
                    double v = score[lo + i];
                    out[lo + i] = std::isfinite(v) ? v : 0.0;
                }
            }
        }
    }
}

void score_pareto_grid_batch_f64(
    int64_t n_rows,
    int64_t n_sess,
    int64_t n_unique,
    int64_t n_cfg,
    const int64_t* bounds,
    const int64_t* aid_codes,
    const double* raw_std,
    const double* rnk_std,
    const double* neut_std,
    const double* neut_rnk_std,
    const double* v_rel,
    const double* a_rel,
    const double* y,
    const double* ly,
    const double* n_y,
    const uint8_t* inv_mask,
    const double* aum_over_adv,
    const double* eta_vol,
    const double* spread_arr,
    const double* stamp_arr,
    const uint8_t* locked_mask,
    double spread_scalar,
    double stamp_scalar,
    double lock_slip_rate,
    double periods_per_year,
    const int64_t* ex_offsets,
    const int64_t* ex_codes,
    const double* ex_eta_vol,
    const double* ex_aum_over_adv,
    const double* ex_spread,
    const double* ex_stamp,
    const double* cfgs,
    double* out_metrics,
    int n_threads
) {
    set_pareto_error(0);
    if (n_cfg <= 0 || out_metrics == nullptr || cfgs == nullptr) {
        if (n_cfg < 0 || (n_cfg > 0 && (out_metrics == nullptr || cfgs == nullptr))) {
            set_pareto_error(1);
        }
        return;
    }
    if (!safe_mul_i64_fits_size(n_cfg, 6)) {
        set_pareto_error(2);
        return;
    }
    if (n_sess <= 0 || n_rows <= 0 || n_unique <= 0 || bounds == nullptr || aid_codes == nullptr ||
        raw_std == nullptr || rnk_std == nullptr || v_rel == nullptr || a_rel == nullptr ||
        y == nullptr || ly == nullptr || n_y == nullptr || aum_over_adv == nullptr ||
        eta_vol == nullptr || ex_offsets == nullptr || !std::isfinite(periods_per_year) ||
        periods_per_year < 0.0 || !valid_disjoint_bounds(bounds, n_sess, n_rows)) {
        set_pareto_error(1);
        std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
        return;
    }
    int64_t max_sess_n = 0;
    for (int64_t s = 0; s < n_sess; ++s) {
        const int64_t lo = bounds[2 * s];
        const int64_t hi = bounds[2 * s + 1];
        const int64_t len = hi - lo;
        if (len > max_sess_n) max_sess_n = len;
        for (int64_t i = lo; i < hi; ++i) {
            const int64_t code = aid_codes[i];
            if (code < 0 || code >= n_unique) {
                set_pareto_error(1);
                std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
                return;
            }
        }
        const int64_t ex_lo = ex_offsets[s];
        const int64_t ex_hi = ex_offsets[s + 1];
        if (ex_lo < 0 || ex_hi < ex_lo) {
            set_pareto_error(1);
            std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
            return;
        }
        if (ex_hi > ex_lo) {
            if (ex_codes == nullptr || ex_eta_vol == nullptr || ex_aum_over_adv == nullptr ||
                ex_spread == nullptr || (stamp_scalar > 0.0 && ex_stamp == nullptr)) {
                set_pareto_error(1);
                std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
                return;
            }
            for (int64_t e = ex_lo; e < ex_hi; ++e) {
                const int64_t ec = ex_codes[e];
                if (ec < 0 || ec >= n_unique) {
                    set_pareto_error(1);
                    std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
                    return;
                }
            }
        }
    }
    int nt = effective_threads(n_threads);
    const double sqrt_ppy = std::sqrt(periods_per_year);
    const bool has_neut = (neut_std != nullptr && neut_rnk_std != nullptr);

    #pragma omp parallel num_threads(nt) if (n_cfg >= 2 && nt > 1)
    {
        std::vector<double> prev_u;
        std::vector<uint8_t> has_prev;
        std::vector<double> prev_w;
        std::vector<double> u_s;
        std::vector<double> wt;
        std::vector<double> g_arr;
        std::vector<double> c_arr;
        std::vector<F32Idx> sbuf;
        std::vector<double> ranks;
        bool alloc_ok = true;
        try {
            prev_u.assign(static_cast<size_t>(std::max<int64_t>(n_unique, 1)), 0.0);
            has_prev.assign(static_cast<size_t>(std::max<int64_t>(n_unique, 1)), 0);
            prev_w.assign(static_cast<size_t>(std::max<int64_t>(n_unique, 1)), 0.0);
            u_s.resize(static_cast<size_t>(std::max<int64_t>(max_sess_n, 1)));
            wt.resize(static_cast<size_t>(std::max<int64_t>(max_sess_n, 1)));
            g_arr.resize(static_cast<size_t>(n_sess));
            c_arr.resize(static_cast<size_t>(n_sess));
            sbuf.reserve(static_cast<size_t>(std::max<int64_t>(max_sess_n, 1)));
            ranks.reserve(static_cast<size_t>(std::max<int64_t>(max_sess_n, 1)));
        } catch (...) {
            alloc_ok = false;
        }

        #pragma omp for schedule(static)
        for (int64_t g = 0; g < n_cfg; ++g) {
            if (!alloc_ok) {
                out_metrics[4 * g + 0] = 0.0;
                out_metrics[4 * g + 1] = 0.0;
                out_metrics[4 * g + 2] = 0.0;
                out_metrics[4 * g + 3] = 0.0;
                continue;
            }
            try {
            const double mix_rank   = cfgs[6 * g + 0];
            const double alpha0     = cfgs[6 * g + 1];
            const double psi_adv    = cfgs[6 * g + 2];
            const double psi_vol    = cfgs[6 * g + 3];
            const double deadband   = cfgs[6 * g + 4];
            const double gamma_neut = cfgs[6 * g + 5];

            const bool use_neut = has_neut && (gamma_neut > 0.5);
            const double* pz_src = use_neut ? neut_std : raw_std;
            const double* rz_src = use_neut ? neut_rnk_std : rnk_std;
            const double one_m_mix = 1.0 - mix_rank;
            const bool flat_psi = (psi_adv == 0.0 && psi_vol == 0.0);
            const double flat_speed = clamp_d(alpha0, 0.12, 1.0);

            std::fill(prev_u.begin(), prev_u.end(), 0.0);
            std::fill(has_prev.begin(), has_prev.end(), 0);
            std::fill(prev_w.begin(), prev_w.end(), 0.0);

            double ic_sum = 0.0;
            int64_t ic_cnt = 0;

            for (int64_t s = 0; s < n_sess; ++s) {
                const int64_t lo = bounds[2 * s];
                const int64_t hi = bounds[2 * s + 1];
                const int64_t n = hi - lo;

                if (n > 0) {
                    double sm_sum = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double target = (mix_rank == 0.0)
                                            ? pz_src[lo + i]
                                            : (one_m_mix * pz_src[lo + i] + mix_rank * rz_src[lo + i]);
                        double speed = flat_psi
                                           ? flat_speed
                                           : clamp_d(alpha0 * std::pow(a_rel[lo + i], psi_adv) *
                                                         std::pow(v_rel[lo + i], -psi_vol),
                                                     0.12, 1.0);
                        int64_t code = aid_codes[lo + i];
                        double smoothed;
                        if (speed >= 1.0 && deadband == 0.0) {
                            smoothed = target;
                            has_prev[static_cast<size_t>(code)] = 1;
                        } else if (has_prev[static_cast<size_t>(code)]) {
                            double pv = prev_u[static_cast<size_t>(code)];
                            double step = speed * (target - pv);
                            if (deadband > 0.0) {
                                double ast = std::fabs(step) - deadband;
                                step = ast > 0.0 ? (step > 0.0 ? ast : -ast) : 0.0;
                            }
                            smoothed = pv + step;
                        } else {
                            smoothed = target;
                            has_prev[static_cast<size_t>(code)] = 1;
                        }
                        prev_u[static_cast<size_t>(code)] = smoothed;
                        u_s[static_cast<size_t>(i)] = smoothed;
                        sm_sum += smoothed;
                    }
                    double sm_mean = sm_sum / static_cast<double>(n);
                    for (int64_t i = 0; i < n; ++i) u_s[static_cast<size_t>(i)] -= sm_mean;
                }

                if (n >= 10 && n_y[s] > 0.0) {
                    double ric = fast_rank_ic_prepped_cpp(n, u_s.data(), ly + lo, n_y[s], sbuf, ranks);
                    if (std::isfinite(ric)) {
                        ic_sum += ric;
                        ++ic_cnt;
                    }
                }

                if (n > 0) {
                    if (inv_mask != nullptr) {
                        double sum_p = 0.0;
                        int64_t cnt_inv = 0;
                        for (int64_t i = 0; i < n; ++i) {
                            if (inv_mask[lo + i]) {
                                sum_p += u_s[static_cast<size_t>(i)];
                                ++cnt_inv;
                            }
                        }
                        if (cnt_inv > 0) {
                            double mean_p = sum_p / static_cast<double>(cnt_inv);
                            double s_abs = 0.0;
                            for (int64_t i = 0; i < n; ++i) {
                                if (inv_mask[lo + i]) {
                                    double z = u_s[static_cast<size_t>(i)] - mean_p;
                                    wt[static_cast<size_t>(i)] = z;
                                    s_abs += std::fabs(z);
                                } else {
                                    wt[static_cast<size_t>(i)] = 0.0;
                                }
                            }
                            if (s_abs > 1e-12) {
                                double inv_sabs = 1.0 / s_abs;
                                for (int64_t i = 0; i < n; ++i) wt[static_cast<size_t>(i)] *= inv_sabs;
                            } else {
                                std::fill(wt.begin(), wt.begin() + n, 0.0);
                            }
                        } else {
                            std::fill(wt.begin(), wt.begin() + n, 0.0);
                        }
                    } else {
                        double sum_p = 0.0;
                        for (int64_t i = 0; i < n; ++i) sum_p += u_s[static_cast<size_t>(i)];
                        double mean_p = sum_p / static_cast<double>(n);
                        double s_abs = 0.0;
                        for (int64_t i = 0; i < n; ++i) {
                            double z = u_s[static_cast<size_t>(i)] - mean_p;
                            wt[static_cast<size_t>(i)] = z;
                            s_abs += std::fabs(z);
                        }
                        if (s_abs > 1e-12) {
                            double inv_sabs = 1.0 / s_abs;
                            for (int64_t i = 0; i < n; ++i) wt[static_cast<size_t>(i)] *= inv_sabs;
                        } else {
                            std::fill(wt.begin(), wt.begin() + n, 0.0);
                        }
                    }
                }

                double c_spread = 0.0, c_stamp = 0.0, c_imp = 0.0, c_lock = 0.0;
                const int64_t ex_lo = ex_offsets[s];
                const int64_t ex_hi = ex_offsets[s + 1];
                for (int64_t e = ex_lo; e < ex_hi; ++e) {
                    int64_t ec = ex_codes[e];
                    double ew = prev_w[static_cast<size_t>(ec)];
                    prev_w[static_cast<size_t>(ec)] = 0.0;
                    if (ew != 0.0) {
                        double edw = std::fabs(ew);
                        double epart = clamp_d(edw * ex_aum_over_adv[e], 0.0, 1.0);
                        c_spread += edw * ex_spread[e];
                        if (stamp_scalar > 0.0 && ew > 0.0) c_stamp += ew * ex_stamp[e];
                        c_imp += edw * ex_eta_vol[e] * std::sqrt(epart);
                    }
                }

                double gross = 0.0;
                for (int64_t i = 0; i < n; ++i) {
                    double w_cur = wt[static_cast<size_t>(i)];
                    gross += w_cur * y[lo + i];
                    int64_t code = aid_codes[lo + i];
                    double w_old = prev_w[static_cast<size_t>(code)];
                    prev_w[static_cast<size_t>(code)] = w_cur;

                    double dw = std::fabs(w_cur - w_old);
                    if (dw > 0.0) {
                        double sp = (spread_arr != nullptr) ? spread_arr[lo + i] : spread_scalar;
                        c_spread += dw * sp;
                        if (stamp_scalar > 0.0 && w_old > w_cur) {
                            double st_r = (stamp_arr != nullptr) ? stamp_arr[lo + i] : stamp_scalar;
                            c_stamp += (w_old - w_cur) * st_r;
                        }
                        if (locked_mask != nullptr && lock_slip_rate > 0.0 && locked_mask[lo + i]) {
                            c_lock += dw * lock_slip_rate;
                        }
                        double part = clamp_d(dw * aum_over_adv[lo + i], 0.0, 1.0);
                        c_imp += dw * eta_vol[lo + i] * std::sqrt(part);
                    }
                }
                g_arr[static_cast<size_t>(s)] = gross;
                c_arr[static_cast<size_t>(s)] = c_spread + c_stamp + c_lock + c_imp;
            }

            double ric_mean = (ic_cnt > 0) ? (ic_sum / static_cast<double>(ic_cnt)) : 0.0;
            double m1 = 0.0, m2 = 0.0;
            for (int64_t s = 0; s < n_sess; ++s) {
                m1 += g_arr[static_cast<size_t>(s)] - c_arr[static_cast<size_t>(s)];
                m2 += g_arr[static_cast<size_t>(s)] - 2.0 * c_arr[static_cast<size_t>(s)];
            }
            m1 /= static_cast<double>(n_sess);
            m2 /= static_cast<double>(n_sess);

            double sr1 = 0.0, sr2 = 0.0;
            if (n_sess > 1) {
                double v1 = 0.0, v2 = 0.0;
                for (int64_t s = 0; s < n_sess; ++s) {
                    double d1 = (g_arr[static_cast<size_t>(s)] - c_arr[static_cast<size_t>(s)]) - m1;
                    double d2 = (g_arr[static_cast<size_t>(s)] - 2.0 * c_arr[static_cast<size_t>(s)]) - m2;
                    v1 += d1 * d1;
                    v2 += d2 * d2;
                }
                double sd1 = std::sqrt(v1 / static_cast<double>(n_sess - 1));
                double sd2 = std::sqrt(v2 / static_cast<double>(n_sess - 1));
                if (sd1 > 1e-12) sr1 = (m1 / sd1) * sqrt_ppy;
                if (sd2 > 1e-12) sr2 = (m2 / sd2) * sqrt_ppy;
            }

            double log_w = 0.0, log_w_comp = 0.0, peak_log_w = 0.0, max_dd = 0.0;
            for (int64_t s = 0; s < n_sess; ++s) {
                double r1_raw = g_arr[static_cast<size_t>(s)] - c_arr[static_cast<size_t>(s)];
                if (!std::isfinite(r1_raw)) r1_raw = 0.0;
                double r1 = clamp_d(r1_raw, -0.95, 5.0);
                double dlw = std::log1p(r1);
                double t_sum = log_w + dlw;
                if (std::fabs(log_w) >= std::fabs(dlw)) {
                    log_w_comp += (log_w - t_sum) + dlw;
                } else {
                    log_w_comp += (dlw - t_sum) + log_w;
                }
                log_w = t_sum;
                double cur_lw = log_w + log_w_comp;
                if (cur_lw > peak_log_w) peak_log_w = cur_lw;
                double dd = -std::expm1(cur_lw - peak_log_w);
                if (dd > max_dd) max_dd = dd;
            }

            out_metrics[4 * g + 0] = ric_mean;
            out_metrics[4 * g + 1] = sr1;
            out_metrics[4 * g + 2] = sr2;
            out_metrics[4 * g + 3] = max_dd;
            } catch (...) {
                out_metrics[4 * g + 0] = 0.0;
                out_metrics[4 * g + 1] = 0.0;
                out_metrics[4 * g + 2] = 0.0;
                out_metrics[4 * g + 3] = 0.0;
            }
        }
    }
}

void weighted_quantiles_batch_f64(
    int64_t n_cols,
    int64_t n_rows,
    const double* vals_mat,
    const double* weights,
    const double* q_levels,
    double* out_q,
    int n_threads
) {
    set_pareto_error(0);
    if (n_cols <= 0 || out_q == nullptr) return;
    if (n_rows <= 0 || vals_mat == nullptr || weights == nullptr || q_levels == nullptr ||
        !safe_mul_i64_fits_size(n_cols, n_rows)) {
        std::memset(out_q, 0, static_cast<size_t>(n_cols) * sizeof(double));
        return;
    }
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(static) num_threads(nt) if (n_cols >= 2 && nt > 1)
    for (int64_t k = 0; k < n_cols; ++k) {
        try {
            const double* col = vals_mat + k * n_rows;
            std::vector<VW> vw;
            std::vector<double> cdf_norm;
            vw.reserve(static_cast<size_t>(n_rows));
            for (int64_t i = 0; i < n_rows; ++i) {
                double vi = col[i];
                double wi = weights[i];
                if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                    vw.push_back({vi, wi});
                }
            }
            if (vw.empty()) {
                out_q[k] = 0.0;
                continue;
            }
            double total_w = 0.0;
            prepare_sorted_weighted_cdf(vw, cdf_norm, total_w);
            double qc = clamp_d(q_levels[k], 1e-4, 1.0 - 1e-4);
            if (std::isnan(qc)) {
                out_q[k] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            if (!(total_w > 0.0)) {
                size_t m = vw.size();
                out_q[k] = (m % 2 == 1) ? vw[m / 2].v : safe_midpoint_f64(vw[m / 2 - 1].v, vw[m / 2].v);
                continue;
            }
            out_q[k] = lookup_weighted_quantile_sorted(vw, cdf_norm, qc);
        } catch (...) {
            out_q[k] = 0.0;
        }
    }
}

void weighted_quantiles_1d_multi_f64(
    int64_t n_rows,
    int64_t n_q,
    const double* vals,
    const double* weights,
    const double* q_levels,
    double* out_q,
    int n_threads
) {
    set_pareto_error(0);
    if (n_q <= 0 || out_q == nullptr) return;
    if (n_rows <= 0 || vals == nullptr || weights == nullptr || q_levels == nullptr) {
        std::memset(out_q, 0, static_cast<size_t>(n_q) * sizeof(double));
        return;
    }
    std::vector<VW> vw;
    std::vector<double> cdf_norm;
    double total_w = 0.0;
    try {
        vw.reserve(static_cast<size_t>(n_rows));
        for (int64_t i = 0; i < n_rows; ++i) {
            double vi = vals[i];
            double wi = weights[i];
            if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                vw.push_back({vi, wi});
            }
        }
        if (vw.empty()) {
            std::memset(out_q, 0, static_cast<size_t>(n_q) * sizeof(double));
            return;
        }
        prepare_sorted_weighted_cdf(vw, cdf_norm, total_w);
    } catch (...) {
        std::memset(out_q, 0, static_cast<size_t>(n_q) * sizeof(double));
        return;
    }
    if (!(total_w > 0.0)) {
        size_t m = vw.size();
        double med = (m % 2 == 1) ? vw[m / 2].v : safe_midpoint_f64(vw[m / 2 - 1].v, vw[m / 2].v);
        for (int64_t k = 0; k < n_q; ++k) {
            out_q[k] = std::isnan(q_levels[k]) ? std::numeric_limits<double>::quiet_NaN() : med;
        }
        return;
    }
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(static) num_threads(nt) if (n_q >= 64 && nt > 1)
    for (int64_t k = 0; k < n_q; ++k) {
        double qc = clamp_d(q_levels[k], 1e-4, 1.0 - 1e-4);
        out_q[k] = lookup_weighted_quantile_sorted(vw, cdf_norm, qc);
    }
}

void cdf_implied_prob_up_sorted_f64(
    int64_t n_rows,
    int64_t n_levels,
    const double* q_mat,
    const double* taus,
    int already_sorted,
    double* out_prob,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || n_levels < 2 || q_mat == nullptr || taus == nullptr || out_prob == nullptr ||
        !safe_mul_i64_fits_size(n_rows, n_levels)) {
        return;
    }
    int nt = effective_threads(n_threads);
    #pragma omp parallel num_threads(nt) if (n_rows >= 4096 && nt > 1)
    {
        std::vector<double> q_dyn;
        bool alloc_ok = true;
        if (!already_sorted && n_levels > 16) {
            try {
                q_dyn.resize(static_cast<size_t>(n_levels));
            } catch (...) {
                alloc_ok = false;
            }
        }

        #pragma omp for schedule(dynamic, 1024)
        for (int64_t i = 0; i < n_rows; ++i) {
            if (!already_sorted && n_levels > 16 && !alloc_ok) {
                out_prob[i] = 0.5;
                continue;
            }
            const double* row_ptr = q_mat + static_cast<size_t>(i) * static_cast<size_t>(n_levels);
            double q_local[16];
            const double* q = row_ptr;
            if (!already_sorted) {
                if (n_levels <= 16) {
                    for (int64_t k = 0; k < n_levels; ++k) q_local[k] = row_ptr[k];
                    if (n_levels == 9) {
                        sort9_in_register(q_local);
                    } else {
                        std::sort(q_local, q_local + n_levels, total_lt_f64);
                    }
                    q = q_local;
                } else {
                    for (int64_t k = 0; k < n_levels; ++k) q_dyn[static_cast<size_t>(k)] = row_ptr[k];
                    std::sort(q_dyn.begin(), q_dyn.end(), total_lt_f64);
                    q = q_dyn.data();
                }
            }

            int64_t cnt = 0;
            for (int64_t k = 0; k < n_levels; ++k) cnt += (q[k] <= 0.0) ? 1 : 0;

            double f0 = 0.5;
            if (cnt >= 1 && cnt < n_levels) {
                double q_lo = q[cnt - 1];
                double q_hi = q[cnt];
                double frac = cdf_straddle_frac_f64(q_lo, q_hi);
                f0 = taus[cnt - 1] + frac * (taus[cnt] - taus[cnt - 1]);
            } else if (cnt == 0) {
                double slope = (taus[1] - taus[0]) / std::max(q[1] - q[0], 1e-30);
                f0 = clamp_d(taus[0] + slope * (0.0 - q[0]), 1e-4, taus[0]);
            } else {
                double slope = (taus[n_levels - 1] - taus[n_levels - 2]) /
                               std::max(q[n_levels - 1] - q[n_levels - 2], 1e-30);
                f0 = clamp_d(taus[n_levels - 1] + slope * (0.0 - q[n_levels - 1]),
                             taus[n_levels - 1], 1.0 - 1e-4);
            }
            out_prob[i] = clamp_d(1.0 - f0, 1e-4, 1.0 - 1e-4);
        }
    }
}

void fit_newton_platt_2d_f64(
    int64_t n_rows,
    const double* z,
    const double* y_bin,
    const double* weights,
    double l2_a,
    int max_iter,
    double* out_a,
    double* out_b,
    int n_threads
) {
    set_pareto_error(0);
    if (out_a == nullptr || out_b == nullptr) return;
    if (n_rows < 20 || z == nullptr || y_bin == nullptr ||
        !std::isfinite(l2_a) || l2_a < 0.0 || max_iter <= 0) {
        *out_a = 0.0;
        *out_b = 0.0;
        if (!std::isfinite(l2_a) || l2_a < 0.0) {
            set_pareto_error(1);
        }
        return;
    }
    int nt = effective_threads(n_threads);
    const size_t n_blocks = krepro_block_count_i64(n_rows);
    bool use_omp = (nt > 1 && n_blocks >= 64U);

    double max_w = 0.0;
    if (use_omp) {
        try {
            std::vector<double> blk_wmax(n_blocks, 0.0);
            #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                const int64_t lo = bi * KREPRO_BLOCK_SIZE;
                const int64_t hi = std::min(lo + KREPRO_BLOCK_SIZE, n_rows);
                double lm = 0.0;
                for (int64_t i = lo; i < hi; ++i) {
                    const double zi = z[i];
                    const double yi = y_bin[i];
                    const double wi = (weights != nullptr) ? weights[i] : 1.0;
                    if (is_finite_f64_bits(zi) && is_finite_f64_bits(yi) &&
                        is_finite_f64_bits(wi) && wi > lm) {
                        lm = wi;
                    }
                }
                blk_wmax[static_cast<size_t>(bi)] = lm;
            }
            for (size_t bi = 0U; bi < n_blocks; ++bi) {
                if (blk_wmax[bi] > max_w) max_w = blk_wmax[bi];
            }
        } catch (const std::bad_alloc&) {
            use_omp = false;
            max_w = 0.0;
        }
    }
    if (!use_omp) {
        for (int64_t i = 0; i < n_rows; ++i) {
            const double zi = z[i];
            const double yi = y_bin[i];
            const double wi = (weights != nullptr) ? weights[i] : 1.0;
            if (is_finite_f64_bits(zi) && is_finite_f64_bits(yi) &&
                is_finite_f64_bits(wi) && wi > max_w) {
                max_w = wi;
            }
        }
    }
    if (!(max_w > 0.0) || !is_finite_f64_bits(max_w)) {
        *out_a = 0.0;
        *out_b = 0.0;
        return;
    }
    int exp_w = 0;
    std::frexp(max_w, &exp_w);
    const int w_shift = -exp_w;

    auto eval_w_y_block = [&](int64_t bi, int64_t& lc_out, ParetoDD64& sw_out, ParetoDD64& sy_out) noexcept {
        const int64_t lo = bi * KREPRO_BLOCK_SIZE;
        const int64_t hi = std::min(lo + KREPRO_BLOCK_SIZE, n_rows);
        double w_hi[8] = {0}, w_lo[8] = {0};
        double y_hi[8] = {0}, y_lo[8] = {0};
        int64_t lc = 0;
        for (int64_t i = lo; i < hi; ++i) {
            const double zi = z[i];
            const double yi = y_bin[i];
            const double wi_raw = (weights != nullptr) ? weights[i] : 1.0;
            if (is_finite_f64_bits(zi) && is_finite_f64_bits(yi) &&
                is_finite_f64_bits(wi_raw) && wi_raw > 0.0) {
                const size_t r = static_cast<size_t>(i - lo) & 7U;
                const double wi = std::ldexp(wi_raw, w_shift);
                ++lc;
                const double sw = w_hi[r] + wi;
                const double bw = sw - w_hi[r];
                w_lo[r] += (w_hi[r] - (sw - bw)) + (wi - bw);
                w_hi[r] = sw;

                const double py = wi * yi;
                const double epy = std::fma(wi, yi, -py);
                const double sy = y_hi[r] + py;
                const double by = sy - y_hi[r];
                y_lo[r] += ((y_hi[r] - (sy - by)) + (py - by)) + epy;
                y_hi[r] = sy;
            }
        }
        lc_out = lc;
        sw_out = pareto_merge_8lanes(w_hi, w_lo);
        sy_out = pareto_merge_8lanes(y_hi, y_lo);
    };

    int64_t n_fin = 0;
    ParetoDD64 sum_w_dd{}, sum_y_dd{};
    if (use_omp) {
        try {
            std::vector<int64_t> blk_cnt(n_blocks, 0);
            std::vector<ParetoDD64> blk_sw(n_blocks), blk_sy(n_blocks);
            #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                eval_w_y_block(bi, blk_cnt[static_cast<size_t>(bi)],
                               blk_sw[static_cast<size_t>(bi)], blk_sy[static_cast<size_t>(bi)]);
            }
            for (size_t bi = 0U; bi < n_blocks; ++bi) n_fin += blk_cnt[bi];
            sum_w_dd = pareto_pairwise_tree_reduce(blk_sw.data(), n_blocks);
            sum_y_dd = pareto_pairwise_tree_reduce(blk_sy.data(), n_blocks);
        } catch (const std::bad_alloc&) {
            use_omp = false;
            n_fin = 0;
        }
    }
    if (!use_omp) {
        ParetoDD64TreeStack sw_st{}, sy_st{};
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            int64_t lc = 0;
            ParetoDD64 sw{}, sy{};
            eval_w_y_block(bi, lc, sw, sy);
            n_fin += lc;
            sw_st.push(sw);
            sy_st.push(sy);
        }
        sum_w_dd = sw_st.finalize();
        sum_y_dd = sy_st.finalize();
    }
    const double sum_w = sum_w_dd.to_double();
    const double sum_y = sum_y_dd.to_double();
    if (n_fin < 20 || !(sum_w > 0.0) || !is_finite_f64_bits(sum_w) || !is_finite_f64_bits(sum_y)) {
        *out_a = 0.0;
        *out_b = 0.0;
        return;
    }
    double p_bar = clamp_d(sum_y / sum_w, 1e-4, 1.0 - 1e-4);
    double a = 0.05;
    double b = std::log(p_bar / (1.0 - p_bar));
    double inv_w = 1.0 / sum_w;

    std::vector<ParetoDD64> blk_ga, blk_gb, blk_haa, blk_hab, blk_hbb;
    if (use_omp) {
        try {
            blk_ga.resize(n_blocks);
            blk_gb.resize(n_blocks);
            blk_haa.resize(n_blocks);
            blk_hab.resize(n_blocks);
            blk_hbb.resize(n_blocks);
        } catch (const std::bad_alloc&) {
            blk_ga.clear();
            blk_gb.clear();
            blk_haa.clear();
            blk_hab.clear();
            blk_hbb.clear();
            use_omp = false;
        }
    }

    auto eft_add_lane = [](double& h, double& l, double v) noexcept {
        const double s = h + v;
        const double bb = s - h;
        l += (h - (s - bb)) + (v - bb);
        h = s;
    };

    for (int it = 0; it < max_iter; ++it) {
        auto eval_newton_block = [&](int64_t bi, ParetoDD64& o_ga, ParetoDD64& o_gb,
                                     ParetoDD64& o_haa, ParetoDD64& o_hab, ParetoDD64& o_hbb) noexcept {
            const int64_t lo = bi * KREPRO_BLOCK_SIZE;
            const int64_t hi = std::min(lo + KREPRO_BLOCK_SIZE, n_rows);
            double ga_h[8] = {0}, ga_l[8] = {0};
            double gb_h[8] = {0}, gb_l[8] = {0};
            double haa_h[8] = {0}, haa_l[8] = {0};
            double hab_h[8] = {0}, hab_l[8] = {0};
            double hbb_h[8] = {0}, hbb_l[8] = {0};
            for (int64_t i = lo; i < hi; ++i) {
                const double zi = z[i];
                const double yi = y_bin[i];
                const double wi_raw = (weights != nullptr) ? weights[i] : 1.0;
                if (is_finite_f64_bits(zi) && is_finite_f64_bits(yi) &&
                    is_finite_f64_bits(wi_raw) && wi_raw > 0.0) {
                    const size_t r = static_cast<size_t>(i - lo) & 7U;
                    const double wi = std::ldexp(wi_raw, w_shift);
                    const double zc = clamp_d(zi, -12.0, 12.0);
                    const double eta = clamp_d(a * zc + b, -30.0, 30.0);
                    const double p = 1.0 / (1.0 + std::exp(-eta));
                    const double wt_i = wi * std::max(p * (1.0 - p), 1e-9);
                    const double wd = wi * (p - yi);
                    eft_add_lane(ga_h[r], ga_l[r], wd * zc);
                    eft_add_lane(gb_h[r], gb_l[r], wd);
                    eft_add_lane(haa_h[r], haa_l[r], wt_i * zc * zc);
                    eft_add_lane(hab_h[r], hab_l[r], wt_i * zc);
                    eft_add_lane(hbb_h[r], hbb_l[r], wt_i);
                }
            }
            o_ga = pareto_merge_8lanes(ga_h, ga_l);
            o_gb = pareto_merge_8lanes(gb_h, gb_l);
            o_haa = pareto_merge_8lanes(haa_h, haa_l);
            o_hab = pareto_merge_8lanes(hab_h, hab_l);
            o_hbb = pareto_merge_8lanes(hbb_h, hbb_l);
        };

        double s_ga = 0.0, s_gb = 0.0, s_haa = 0.0, s_hab = 0.0, s_hbb = 0.0;
        if (use_omp) {
            #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                const size_t u = static_cast<size_t>(bi);
                eval_newton_block(bi, blk_ga[u], blk_gb[u], blk_haa[u], blk_hab[u], blk_hbb[u]);
            }
            s_ga = pareto_pairwise_tree_reduce(blk_ga.data(), n_blocks).to_double();
            s_gb = pareto_pairwise_tree_reduce(blk_gb.data(), n_blocks).to_double();
            s_haa = pareto_pairwise_tree_reduce(blk_haa.data(), n_blocks).to_double();
            s_hab = pareto_pairwise_tree_reduce(blk_hab.data(), n_blocks).to_double();
            s_hbb = pareto_pairwise_tree_reduce(blk_hbb.data(), n_blocks).to_double();
        } else {
            ParetoDD64TreeStack st_ga{}, st_gb{}, st_haa{}, st_hab{}, st_hbb{};
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                ParetoDD64 o_ga{}, o_gb{}, o_haa{}, o_hab{}, o_hbb{};
                eval_newton_block(bi, o_ga, o_gb, o_haa, o_hab, o_hbb);
                st_ga.push(o_ga);
                st_gb.push(o_gb);
                st_haa.push(o_haa);
                st_hab.push(o_hab);
                st_hbb.push(o_hbb);
            }
            s_ga = st_ga.finalize().to_double();
            s_gb = st_gb.finalize().to_double();
            s_haa = st_haa.finalize().to_double();
            s_hab = st_hab.finalize().to_double();
            s_hbb = st_hbb.finalize().to_double();
        }

        double g_a = s_ga * inv_w + l2_a * a;
        double g_b = s_gb * inv_w;
        double h_aa = s_haa * inv_w + l2_a + 1e-8;
        double h_ab = s_hab * inv_w;
        double h_bb = s_hbb * inv_w + 1e-8;
        double det = kahan_det2_f64(h_aa, h_bb, h_ab, h_ab);
        if (!std::isfinite(det) || std::fabs(det) < 1e-18) break;
        double da = kahan_det2_f64(h_bb, g_a, h_ab, g_b) / det;
        double db = kahan_det2_f64(h_aa, g_b, h_ab, g_a) / det;
        if (!std::isfinite(da) || !std::isfinite(db)) break;
        a -= clamp_d(da, -2.0, 2.0);
        b -= clamp_d(db, -2.0, 2.0);
        if (std::fabs(da) < 1e-10 && std::fabs(db) < 1e-10) break;
    }

    if (a < 0.0) {
        a = 0.0;
        b = std::log(p_bar / (1.0 - p_bar));
    }
    *out_a = a;
    *out_b = b;
}

/* ============================================================================
 * 8. Online PID + Complete-Wing Variance Targeting + Fixed-q50 Monotone Projection
 *    Strictly causal (uses ONLY matured sessions s < t).
 *    Holds q[4] (`q50`) strictly FIXED; applies m_cur to FULL wing distance
 *    `(base_q[k] - q50) + (c[k] + delta[k]) * scale`.
 * ============================================================================ */
void online_pid_conformal_f64(
    int64_t n_rows,
    int64_t n_sess,
    const int64_t* bounds,
    const double* base_q,          /* [n_rows, 9] with base_q[:, 4] = final q50 */
    const double* scale,           /* [n_rows] */
    const double* y,               /* [n_rows], nullable when !use_pid */
    const double* c_levels,        /* [9] with c_levels[4] = 0.0 when freeze_median_pid */
    const double* taus,            /* [9] */
    const double* shift_mult,      /* [n_sess] nullable */
    const uint8_t* active_mask,    /* [n_rows] nullable */
    double pid_kp,
    double pid_ki,
    int use_pid,
    int freeze_median_pid,
    int use_var_target,
    double var_target_r2,
    double var_ema_lam,
    double var_m_lo,
    double var_m_hi,
    double* out_q,                 /* [n_rows, 9] */
    int n_threads
) {
    set_pareto_error(0);
    if (out_q == nullptr) {
        set_pareto_error(1);
        return;
    }
    if (n_rows < 0 || !safe_mul_i64_fits_size(n_rows, 9)) {
        set_pareto_error(2);
        return;
    }
    if (n_rows == 0 || n_sess <= 0 || bounds == nullptr || base_q == nullptr || scale == nullptr ||
        c_levels == nullptr || taus == nullptr || !valid_disjoint_bounds(bounds, n_sess, n_rows)) {
        if (n_sess < 0 || (n_sess > 0 && !valid_disjoint_bounds(bounds, n_sess, n_rows))) {
            set_pareto_error(1);
        }
        if (n_rows > 0) {
            int nt0 = effective_threads(n_threads);
            #pragma omp parallel for schedule(static) num_threads(nt0) if (n_rows >= 4096 && nt0 > 1)
            for (int64_t i = 0; i < n_rows * 9; ++i) out_q[i] = 0.0;
        }
        return;
    }
    int nt = effective_threads(n_threads);

    /* Fast parallel zero-init only when masked or bounds leave uncovered rows. */
    bool full_cover = (active_mask == nullptr && bounds[0] == 0 && bounds[2 * (n_sess - 1) + 1] == n_rows);
    if (full_cover) {
        for (int64_t s = 1; s < n_sess; ++s) {
            if (bounds[2 * s] != bounds[2 * (s - 1) + 1]) {
                full_cover = false;
                break;
            }
        }
    }
    if (!full_cover) {
        #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
        for (int64_t i = 0; i < n_rows * 9; ++i) out_q[i] = 0.0;
    }

    double err_int[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double delta[9]   = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double m2_ema = 1.0;
    double m_cur  = 1.0;
    const double target_r2 = std::max(var_target_r2, 1e-4);

    for (int64_t s = 0; s < n_sess; ++s) {
        const int64_t lo = bounds[2 * s];
        const int64_t hi = bounds[2 * s + 1];
        const int64_t n = hi - lo;
        if (n <= 0) continue;

        double c_plus_d[9];
        for (int k = 0; k < 9; ++k) {
            double dk = (freeze_median_pid && k == 4) ? 0.0 : delta[k];
            c_plus_d[k] = c_levels[k] + dk;
        }
        const double m_eff = use_var_target ? m_cur : 1.0;

        #pragma omp parallel for schedule(static) num_threads(nt) if (n >= 1024 && nt > 1)
        for (int64_t i = lo; i < hi; ++i) {
            if (active_mask != nullptr && !active_mask[i]) continue;
            const double si = scale[i];
            const double* bq = base_q + i * 9;
            const double q50 = bq[4] + (freeze_median_pid ? 0.0 : (c_plus_d[4] * si));
            double qv[9];
            if (m_eff == 1.0) {
                /* Direct arithmetic when m_eff == 1.0 (avoids (bq - q50) + q50 cancellation). */
                for (int k = 0; k < 9; ++k) {
                    qv[k] = (k == 4) ? q50 : (bq[k] + c_plus_d[k] * si);
                }
            } else {
                for (int k = 0; k < 9; ++k) {
                    if (k == 4) {
                        qv[4] = q50;
                    } else {
                        /* Scale COMPLETE wing distance `(bq[k] - bq[4]) + (c_k + delta_k) * s` by m_eff! */
                        double wing = (bq[k] - bq[4]) + c_plus_d[k] * si;
                        qv[k] = q50 + m_eff * wing;
                    }
                }
            }
            if (freeze_median_pid) {
                project_monotone_fixed_q50(qv);
            } else {
                sort9_in_register(qv);
            }
            double* dst = out_q + i * 9;
            for (int k = 0; k < 9; ++k) dst[k] = qv[k];
        }

        if (use_pid && y != nullptr) {
            const double sm_raw = (shift_mult != nullptr) ? shift_mult[s] : 1.0;
            const double gain = std::isfinite(sm_raw) ? clamp_d(sm_raw, 0.5, 4.0) : 1.0;
            const double kp_eff = pid_kp * gain;
            const double ki_eff = pid_ki * gain;

            int64_t cnt = 0;
            int64_t below_cnt[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            double r2_sum = 0.0;
            int64_t r2_cnt = 0;

            for (int64_t i = lo; i < hi; ++i) {
                if (active_mask != nullptr && !active_mask[i]) continue;
                double yi = y[i];
                if (!std::isfinite(yi)) continue;
                ++cnt;
                const double* qo = out_q + i * 9;
                for (int k = 0; k < 9; ++k) {
                    if (yi <= qo[k]) ++below_cnt[k];
                }
                if (use_var_target && std::isfinite(scale[i]) && std::isfinite(qo[4])) {
                    double si = std::max(scale[i], 1e-5);
                    double z = (yi - qo[4]) / si;
                    if (std::isfinite(z)) {
                        r2_sum += std::min(z * z, 25.0);
                        ++r2_cnt;
                    }
                }
            }

            if (cnt >= 5) {
                const double cnt_d = static_cast<double>(cnt);
                for (int k = 0; k < 9; ++k) {
                    if (freeze_median_pid && k == 4) {
                        err_int[4] = 0.0;
                        delta[4] = 0.0;
                        continue;
                    }
                    double cov = static_cast<double>(below_cnt[k]) / cnt_d;
                    double cov_err = cov - taus[k];
                    err_int[k] = 0.92 * err_int[k] + cov_err;
                    double step = -kp_eff * cov_err - ki_eff * std::tanh(0.8 * err_int[k]);
                    delta[k] = clamp_d(delta[k] + step, -2.5, 2.5);
                }
            }
            if (use_var_target && r2_cnt >= 5) {
                double mean_r2 = r2_sum / static_cast<double>(r2_cnt);
                double ratio = clamp_d(mean_r2 / target_r2, var_m_lo * var_m_lo, var_m_hi * var_m_hi);
                m2_ema = (1.0 - var_ema_lam) * m2_ema + var_ema_lam * ratio;
                m_cur = clamp_d(std::sqrt(std::max(m2_ema, 1e-6)), var_m_lo, var_m_hi);
            }
        }
    }
}

/* ============================================================================
 * 9. Parallel nan_to_num + branchless 9-element row sort (dynamic OpenMP)
 * ============================================================================ */
void clean_and_sort_q9_f64(
    int64_t n_rows,
    const double* q_in,
    double* q_out,
    int fixed_q50,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) || q_in == nullptr || q_out == nullptr) return;
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(dynamic, 1024) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        const double* src = q_in + i * 9;
        double qv[9];
        for (int k = 0; k < 9; ++k) {
            qv[k] = sanitize_q9_f64(src[k]);
        }
        if (fixed_q50) {
            project_monotone_fixed_q50_clean(qv);
        } else {
            sort9_clean_branchless(qv);
        }
        double* dst = q_out + i * 9;
        for (int k = 0; k < 9; ++k) dst[k] = qv[k];
    }
}

/* ============================================================================
 * 10. Deterministic Parallel Discrete Pinball CRPS (`2 * mean(pinball)`)
 *     K-REPRO-EFT: Index-anchored B=256, W=8 canonical EFT superblocks +
 *     schedule(dynamic, 64) -> 0.0 ULP deterministic across 1..N threads & ISAs!
 * ============================================================================ */
double pinball_crps_q9_f64(
    int64_t n_rows,
    const double* q_mat,
    const double* y,
    const double* taus,
    int already_sorted,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) || q_mat == nullptr || y == nullptr || taus == nullptr) return 0.0;
    int nt = effective_threads(n_threads);
    const size_t n_blocks = krepro_block_count_i64(n_rows);

    auto eval_block = [&](int64_t bi, ParetoDD64& sum_out, int64_t& cnt_out) noexcept {
        const int64_t lo = bi * KREPRO_BLOCK_SIZE;
        const int64_t hi = std::min(lo + KREPRO_BLOCK_SIZE, n_rows);
        double lane_hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double lane_lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int64_t cnt = 0;
        for (int64_t i = lo; i < hi; ++i) {
            const double yi = y[i];
            if (!is_finite_f64_bits(yi)) continue;
            const double* row = q_mat + i * 9;
            double qv[9];
            const double* q = row;
            if (!already_sorted) {
                for (int k = 0; k < 9; ++k) qv[k] = row[k];
                sort9_in_register(qv);
                q = qv;
            }
            const size_t r = static_cast<size_t>(i - lo) & 7U;
            double h = lane_hi[r];
            double l = lane_lo[r];
            for (int k = 0; k < 9; ++k) {
                const double diff = yi - q[k];
                const double tk = taus[k];
                const double term = (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
                const double s = h + term;
                const double bb = s - h;
                l += (h - (s - bb)) + (term - bb);
                h = s;
            }
            lane_hi[r] = h;
            lane_lo[r] = l;
            ++cnt;
        }
        sum_out = pareto_merge_8lanes(lane_hi, lane_lo);
        cnt_out = cnt;
    };

    ParetoDD64 tot_dd{};
    int64_t tot_cnt = 0;
    if (nt > 1 && n_blocks >= 64U) {
        try {
            std::vector<ParetoDD64> blk_sum(n_blocks);
            std::vector<int64_t> blk_cnt(n_blocks, 0);
            #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                eval_block(bi, blk_sum[static_cast<size_t>(bi)], blk_cnt[static_cast<size_t>(bi)]);
            }
            for (size_t bi = 0U; bi < n_blocks; ++bi) tot_cnt += blk_cnt[bi];
            tot_dd = pareto_pairwise_tree_reduce(blk_sum.data(), n_blocks);
        } catch (...) {
            ParetoDD64TreeStack st{};
            tot_cnt = 0;
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                ParetoDD64 bs{};
                int64_t bc = 0;
                eval_block(bi, bs, bc);
                st.push(bs);
                tot_cnt += bc;
            }
            tot_dd = st.finalize();
        }
    } else {
        ParetoDD64TreeStack st{};
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            ParetoDD64 bs{};
            int64_t bc = 0;
            eval_block(bi, bs, bc);
            st.push(bs);
            tot_cnt += bc;
        }
        tot_dd = st.finalize();
    }
    if (tot_cnt <= 0) return 0.0;
    const double tot_val = tot_dd.to_double();
    if (is_finite_f64_bits(tot_dd.hi) && is_finite_f64_bits(tot_dd.lo) &&
        is_finite_f64_bits(tot_val)) {
        return 2.0 * tot_val / (static_cast<double>(tot_cnt) * 9.0);
    }
    /* Cold IEEE overflow/non-finite fallback: preserve exact +Inf (never TwoSum Inf-Inf=NaN) */
    double plain_sum = 0.0;
    int64_t plain_cnt = 0;
    for (int64_t i = 0; i < n_rows; ++i) {
        const double yi = y[i];
        if (!is_finite_f64_bits(yi)) continue;
        const double* row = q_mat + i * 9;
        double qv[9];
        const double* q = row;
        if (!already_sorted) {
            for (int k = 0; k < 9; ++k) qv[k] = row[k];
            sort9_in_register(qv);
            q = qv;
        }
        for (int k = 0; k < 9; ++k) {
            const double diff = yi - q[k];
            const double tk = taus[k];
            plain_sum += (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
        }
        ++plain_cnt;
    }
    if (plain_cnt <= 0) return 0.0;
    return 2.0 * plain_sum / (static_cast<double>(plain_cnt) * 9.0);
}

/* ============================================================================
 * 11. Fused Zero-Copy Conformal Residual Quantiles (eliminates [N, 9] allocs!)
 *     Computes all 9 weighted quantiles directly from (y, q50_anchor, q_raw, scale).
 *     When s_med != nullptr, uses s_med for k == 4 (median offset).
 * ============================================================================ */
void weighted_quantiles_resid_q9_f64(
    int64_t n_rows,
    const double* y,
    const double* q50_anchor,
    const double* q_raw_sorted,  /* nullable when q_beta <= 0 */
    double q_beta,
    const double* scale,
    const double* s_med,         /* nullable */
    const double* weights,
    const double* taus,          /* [9] */
    double* out_c9,              /* [9] */
    int n_threads
) {
    set_pareto_error(0);
    if (out_c9 == nullptr) return;
    if (n_rows <= 0 || y == nullptr || q50_anchor == nullptr || scale == nullptr ||
        weights == nullptr || taus == nullptr) {
        std::memset(out_c9, 0, 9 * sizeof(double));
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (std::isfinite(q_beta) && q_beta > 0.0 && q_raw_sorted != nullptr);
    if (use_raw && !safe_mul_i64_fits_size(n_rows, 9)) {
        set_pareto_error(2);
        std::memset(out_c9, 0, 9 * sizeof(double));
        return;
    }

    if (!use_raw) {
        /* Single residual vector shared across wings; optional s_med for k == 4. */
        std::vector<VW> vw_main;
        std::vector<double> cdf_main;
        double total_w = 0.0;
        try {
            vw_main.reserve(static_cast<size_t>(n_rows));
            for (int64_t i = 0; i < n_rows; ++i) {
                double vi = (y[i] - q50_anchor[i]) / scale[i];
                double wi = weights[i];
                if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                    vw_main.push_back({vi, wi});
                }
            }
            if (!vw_main.empty()) {
                prepare_sorted_weighted_cdf(vw_main, cdf_main, total_w);
            }
        } catch (...) {
            std::memset(out_c9, 0, 9 * sizeof(double));
            return;
        }
        #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
        for (int k = 0; k < 9; ++k) {
            try {
                double qc = clamp_d(taus[k], 1e-4, 1.0 - 1e-4);
                if (k == 4 && s_med != nullptr) {
                    std::vector<VW> vw_m;
                    std::vector<double> cdf_m;
                    vw_m.reserve(static_cast<size_t>(n_rows));
                    for (int64_t i = 0; i < n_rows; ++i) {
                        /* Exclude zero-investable sessions where s_med[i] <= 0.0! */
                        if (!(s_med[i] > 0.0) || !std::isfinite(s_med[i])) continue;
                        double sm = std::max(s_med[i], 1e-4);
                        double vi = (y[i] - q50_anchor[i]) / sm;
                        double wi = weights[i];
                        if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                            vw_m.push_back({vi, wi});
                        }
                    }
                    if (vw_m.empty()) {
                        out_c9[k] = 0.0;
                    } else {
                        double tw = 0.0;
                        prepare_sorted_weighted_cdf(vw_m, cdf_m, tw);
                        if (!(tw > 0.0)) {
                            size_t m = vw_m.size();
                            out_c9[k] = (m % 2 == 1) ? vw_m[m / 2].v : safe_midpoint_f64(vw_m[m / 2 - 1].v, vw_m[m / 2].v);
                        } else {
                            out_c9[k] = lookup_weighted_quantile_sorted(vw_m, cdf_m, qc);
                        }
                    }
                } else if (vw_main.empty()) {
                    out_c9[k] = 0.0;
                } else if (!(total_w > 0.0)) {
                    size_t m = vw_main.size();
                    out_c9[k] = (m % 2 == 1) ? vw_main[m / 2].v : safe_midpoint_f64(vw_main[m / 2 - 1].v, vw_main[m / 2].v);
                } else {
                    out_c9[k] = lookup_weighted_quantile_sorted(vw_main, cdf_main, qc);
                }
            } catch (...) {
                out_c9[k] = 0.0;
            }
        }
        return;
    }

    #pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int k = 0; k < 9; ++k) {
        try {
            std::vector<VW> vw;
            std::vector<double> cdf_norm;
            vw.reserve(static_cast<size_t>(n_rows));
            if (k == 4 && s_med != nullptr) {
                for (int64_t i = 0; i < n_rows; ++i) {
                    /* Exclude zero-investable sessions where s_med[i] <= 0.0! */
                    if (!(s_med[i] > 0.0) || !std::isfinite(s_med[i])) continue;
                    double sm = std::max(s_med[i], 1e-4);
                    double vi = (y[i] - q50_anchor[i]) / sm;
                    double wi = weights[i];
                    if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                        vw.push_back({vi, wi});
                    }
                }
            } else {
                for (int64_t i = 0; i < n_rows; ++i) {
                    const double* qr = q_raw_sorted + i * 9;
                    double spread = qr[k] - qr[4];
                    double vi = (y[i] - (q50_anchor[i] + q_beta * spread)) / scale[i];
                    double wi = weights[i];
                    if (std::isfinite(vi) && std::isfinite(wi) && wi > 0.0) {
                        vw.push_back({vi, wi});
                    }
                }
            }
            if (vw.empty()) {
                out_c9[k] = 0.0;
                continue;
            }
            double total_w = 0.0;
            prepare_sorted_weighted_cdf(vw, cdf_norm, total_w);
            double qc = clamp_d(taus[k], 1e-4, 1.0 - 1e-4);
            if (!(total_w > 0.0)) {
                size_t m = vw.size();
                out_c9[k] = (m % 2 == 1) ? vw[m / 2].v : safe_midpoint_f64(vw[m / 2 - 1].v, vw[m / 2].v);
                continue;
            }
            out_c9[k] = lookup_weighted_quantile_sorted(vw, cdf_norm, qc);
        } catch (...) {
            out_c9[k] = 0.0;
        }
    }
}

/* ============================================================================
 * 12. Fused Zero-Copy Conformal CRPS Evaluator (K-REPRO-EFT B=256, W=8 reduce)
 * ============================================================================ */
double eval_conformal_crps_q9_f64(
    int64_t n_rows,
    const double* y,
    const double* q50_anchor,
    const double* q_raw_sorted,  /* nullable when q_beta <= 0 */
    double q_beta,
    const double* scale,
    const double* s_med,         /* nullable */
    const double* c_levels,      /* [9] */
    const double* taus,          /* [9] */
    int fixed_q50,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) || y == nullptr || q50_anchor == nullptr ||
        scale == nullptr || c_levels == nullptr || taus == nullptr) {
        return 0.0;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (is_finite_f64_bits(q_beta) && q_beta > 0.0 && q_raw_sorted != nullptr);
    const size_t n_blocks = krepro_block_count_i64(n_rows);

    auto eval_block = [&](int64_t bi, ParetoDD64& sum_out, int64_t& cnt_out) noexcept {
        const int64_t lo = bi * KREPRO_BLOCK_SIZE;
        const int64_t hi = std::min(lo + KREPRO_BLOCK_SIZE, n_rows);
        double lane_hi[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double lane_lo[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        int64_t cnt = 0;
        for (int64_t i = lo; i < hi; ++i) {
            const double yi = y[i];
            if (!is_finite_f64_bits(yi)) continue;
            const double a50 = q50_anchor[i];
            const double si = scale[i];
            double qv[9];
            if (use_raw) {
                const double* qr = q_raw_sorted + i * 9;
                const double qr4 = qr[4];
                for (int k = 0; k < 9; ++k) {
                    qv[k] = sanitize_q9_f64(a50 + q_beta * (qr[k] - qr4) + c_levels[k] * si);
                }
            } else {
                for (int k = 0; k < 9; ++k) {
                    qv[k] = sanitize_q9_f64(a50 + c_levels[k] * si);
                }
            }
            if (s_med != nullptr) {
                qv[4] = sanitize_q9_f64(a50 + c_levels[4] * s_med[i]);
            }
            if (fixed_q50) {
                project_monotone_fixed_q50_clean(qv);
            } else {
                sort9_clean_branchless(qv);
            }
            const size_t r = static_cast<size_t>(i - lo) & 7U;
            double h = lane_hi[r];
            double l = lane_lo[r];
            for (int k = 0; k < 9; ++k) {
                const double diff = yi - qv[k];
                const double tk = taus[k];
                const double term = (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
                const double s = h + term;
                const double bb = s - h;
                l += (h - (s - bb)) + (term - bb);
                h = s;
            }
            lane_hi[r] = h;
            lane_lo[r] = l;
            ++cnt;
        }
        sum_out = pareto_merge_8lanes(lane_hi, lane_lo);
        cnt_out = cnt;
    };

    ParetoDD64 tot_dd{};
    int64_t tot_cnt = 0;
    if (nt > 1 && n_blocks >= 64U) {
        try {
            std::vector<ParetoDD64> blk_sum(n_blocks);
            std::vector<int64_t> blk_cnt(n_blocks, 0);
            #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                eval_block(bi, blk_sum[static_cast<size_t>(bi)], blk_cnt[static_cast<size_t>(bi)]);
            }
            for (size_t bi = 0U; bi < n_blocks; ++bi) tot_cnt += blk_cnt[bi];
            tot_dd = pareto_pairwise_tree_reduce(blk_sum.data(), n_blocks);
        } catch (...) {
            ParetoDD64TreeStack st{};
            tot_cnt = 0;
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                ParetoDD64 bs{};
                int64_t bc = 0;
                eval_block(bi, bs, bc);
                st.push(bs);
                tot_cnt += bc;
            }
            tot_dd = st.finalize();
        }
    } else {
        ParetoDD64TreeStack st{};
        for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
            ParetoDD64 bs{};
            int64_t bc = 0;
            eval_block(bi, bs, bc);
            st.push(bs);
            tot_cnt += bc;
        }
        tot_dd = st.finalize();
    }
    if (tot_cnt <= 0) return 0.0;
    const double tot_val = tot_dd.to_double();
    if (is_finite_f64_bits(tot_dd.hi) && is_finite_f64_bits(tot_dd.lo) &&
        is_finite_f64_bits(tot_val)) {
        return 2.0 * tot_val / (static_cast<double>(tot_cnt) * 9.0);
    }
    /* Cold IEEE overflow/non-finite fallback: preserve exact +Inf (never TwoSum Inf-Inf=NaN) */
    double plain_sum = 0.0;
    int64_t plain_cnt = 0;
    for (int64_t i = 0; i < n_rows; ++i) {
        const double yi = y[i];
        if (!is_finite_f64_bits(yi)) continue;
        const double a50 = q50_anchor[i];
        const double si = scale[i];
        double qv[9];
        if (use_raw) {
            const double* qr = q_raw_sorted + i * 9;
            const double qr4 = qr[4];
            for (int k = 0; k < 9; ++k) {
                qv[k] = sanitize_q9_f64(a50 + q_beta * (qr[k] - qr4) + c_levels[k] * si);
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                qv[k] = sanitize_q9_f64(a50 + c_levels[k] * si);
            }
        }
        if (s_med != nullptr) {
            qv[4] = sanitize_q9_f64(a50 + c_levels[4] * s_med[i]);
        }
        if (fixed_q50) {
            project_monotone_fixed_q50_clean(qv);
        } else {
            sort9_clean_branchless(qv);
        }
        for (int k = 0; k < 9; ++k) {
            const double diff = yi - qv[k];
            const double tk = taus[k];
            plain_sum += (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
        }
        ++plain_cnt;
    }
    if (plain_cnt <= 0) return 0.0;
    return 2.0 * plain_sum / (static_cast<double>(plain_cnt) * 9.0);
}

/* ============================================================================
 * 13. Fused Zero-Copy Conformal -> CDF Implied P(Y > 0) (for 3-fold Platt/IVAP CV)
 * ============================================================================ */
void conformal_cdf_prob_up_q9_f64(
    int64_t n_rows,
    const double* q50_anchor,
    const double* q_raw_sorted,  /* nullable when q_beta <= 0 */
    double q_beta,
    const double* scale,
    const double* s_med,
    const double* c_levels,      /* [9] */
    const double* taus,          /* [9] */
    double* out_prob,            /* [n_rows] */
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) || q50_anchor == nullptr ||
        scale == nullptr || s_med == nullptr || c_levels == nullptr || taus == nullptr ||
        out_prob == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (std::isfinite(q_beta) && q_beta > 0.0 && q_raw_sorted != nullptr);

    #pragma omp parallel for schedule(dynamic, 1024) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        const double a50 = q50_anchor[i];
        const double si = scale[i];
        double qv[9];
        if (use_raw) {
            const double* qr = q_raw_sorted + i * 9;
            const double qr4 = qr[4];
            for (int k = 0; k < 9; ++k) {
                qv[k] = sanitize_q9_f64(a50 + q_beta * (qr[k] - qr4) + c_levels[k] * si);
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                qv[k] = sanitize_q9_f64(a50 + c_levels[k] * si);
            }
        }
        qv[4] = sanitize_q9_f64(a50 + c_levels[4] * s_med[i]);
        project_monotone_fixed_q50_clean(qv);

        int cnt = 0;
        for (int k = 0; k < 9; ++k) cnt += (qv[k] <= 0.0) ? 1 : 0;

        double f0 = 0.5;
        if (cnt >= 1 && cnt < 9) {
            double q_lo = qv[cnt - 1];
            double q_hi = qv[cnt];
            double frac = cdf_straddle_frac_f64(q_lo, q_hi);
            f0 = taus[cnt - 1] + frac * (taus[cnt] - taus[cnt - 1]);
        } else if (cnt == 0) {
            double slope = (taus[1] - taus[0]) / std::max(qv[1] - qv[0], 1e-30);
            f0 = clamp_d(taus[0] + slope * (0.0 - qv[0]), 1e-4, taus[0]);
        } else {
            double slope = (taus[8] - taus[7]) / std::max(qv[8] - qv[7], 1e-30);
            f0 = clamp_d(taus[8] + slope * (0.0 - qv[8]), taus[8], 1.0 - 1e-4);
        }
        out_prob[i] = clamp_d(1.0 - f0, 1e-4, 1.0 - 1e-4);
    }
}

/* ============================================================================
 * 14. Fused Parallel Builder for base_q_shifted + optional q_static (zero NumPy copies!)
 * ============================================================================ */
void build_base_and_static_q9_f64(
    int64_t n_rows,
    const double* q50_base,
    const double* q_raw_sorted,  /* nullable when q_beta <= 0 */
    double q_beta,
    const double* scale,
    const double* s_med,
    const double* c_levels,      /* [9] */
    double* out_base_q_shifted,  /* [n_rows, 9] */
    double* out_q_static,        /* [n_rows, 9], nullable */
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) || q50_base == nullptr ||
        scale == nullptr || s_med == nullptr || c_levels == nullptr ||
        out_base_q_shifted == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (std::isfinite(q_beta) && q_beta > 0.0 && q_raw_sorted != nullptr);

    #pragma omp parallel for schedule(dynamic, 1024) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        const double a50 = q50_base[i];
        const double si = scale[i];
        const double q50_sh = a50 + c_levels[4] * s_med[i];
        double* dst_b = out_base_q_shifted + i * 9;
        double qs[9];

        if (use_raw) {
            const double* qr = q_raw_sorted + i * 9;
            const double qr4 = qr[4];
            for (int k = 0; k < 9; ++k) {
                double bk = (k == 4) ? q50_sh : (a50 + q_beta * (qr[k] - qr4));
                dst_b[k] = bk;
                if (out_q_static != nullptr) {
                    qs[k] = sanitize_q9_f64((k == 4) ? q50_sh : (bk + c_levels[k] * si));
                }
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                double bk = (k == 4) ? q50_sh : a50;
                dst_b[k] = bk;
                if (out_q_static != nullptr) {
                    qs[k] = sanitize_q9_f64((k == 4) ? q50_sh : (bk + c_levels[k] * si));
                }
            }
        }

        if (out_q_static != nullptr) {
            project_monotone_fixed_q50_clean(qs);
            double* dst_s = out_q_static + i * 9;
            for (int k = 0; k < 9; ++k) dst_s[k] = qs[k];
        }
    }
}

/* ============================================================================
 * 15. Parallel Exact Inductive Venn-Abers Minimax Prediction (0.0 ULP vs NumPy!)
 * ============================================================================ */
void venn_abers_predict_minimax_f64(
    int64_t n_rows,
    int64_t u_count,
    const double* unique_x,
    const double* gap_p0,
    const double* gap_p1,
    const double* tie_p0,
    const double* tie_p1,
    const double* scores,
    double* out_p_minimax,
    int n_threads
) {
    set_pareto_error(0);
    if (n_rows <= 0 || u_count <= 0 || unique_x == nullptr || gap_p0 == nullptr ||
        gap_p1 == nullptr || tie_p0 == nullptr || tie_p1 == nullptr || scores == nullptr ||
        out_p_minimax == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const double* ux_end = unique_x + u_count;

    #pragma omp parallel for schedule(dynamic, 1024) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        double x = scores[i];
        if (!std::isfinite(x)) {
            out_p_minimax[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        const double* it = std::lower_bound(unique_x, ux_end, x);
        int64_t pos = static_cast<int64_t>(it - unique_x);
        double p0, p1;
        if (pos < u_count && unique_x[pos] == x) {
            p0 = tie_p0[pos];
            p1 = tie_p1[pos];
        } else {
            p0 = gap_p0[pos];
            p1 = gap_p1[pos];
        }
        if (std::isnan(p0) || std::isnan(p1)) {
            out_p_minimax[i] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        p0 = clamp_d(p0, 0.0, 1.0);
        p1 = clamp_d(p1 < p0 ? p0 : p1, 0.0, 1.0);
        double denom = 1.0 - p0 + p1;
        out_p_minimax[i] = std::isnan(denom) ? std::numeric_limits<double>::quiet_NaN()
                                             : ((denom > 0.0) ? (p1 / denom) : 0.5);
    }
}

/* ============================================================================
 * 16. Wave-3B K-REPRO-EFT (B=256, W=8) & Native-SoA9 ([9, N] SIMD) Exports
 * ============================================================================ */
double krepro_eft_sum_f64(
    int64_t n,
    const double* x,
    int n_threads,
    int force_portable
) {
    set_pareto_error(0);
    if (n <= 0 || x == nullptr) {
        if (n < 0 || (n > 0 && x == nullptr)) set_pareto_error(1);
        return 0.0;
    }
    const int nt = effective_threads(n_threads);
    const size_t n_blocks = krepro_block_count_i64(n);
    ParetoDD64 res{};
    if (n_blocks == 1U) {
        res = force_portable ? pareto_eft_sum_block_portable(x, static_cast<size_t>(n))
                             : pareto_eft_sum_block_simd(x, static_cast<size_t>(n));
    } else {
        bool computed = false;
        if (nt > 1 && n_blocks >= 64U) {
            try {
                std::vector<ParetoDD64> blk(n_blocks);
                #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
                for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                    const int64_t lo = bi * KREPRO_BLOCK_SIZE;
                    const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
                    blk[static_cast<size_t>(bi)] =
                        force_portable ? pareto_eft_sum_block_portable(x + lo, len)
                                       : pareto_eft_sum_block_simd(x + lo, len);
                }
                res = pareto_pairwise_tree_reduce(blk.data(), n_blocks);
                computed = true;
            } catch (...) {
                /* OOM fallback: exact 0-ULP stack carry tree */
            }
        }
        if (!computed) {
            ParetoDD64TreeStack st{};
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                const int64_t lo = bi * KREPRO_BLOCK_SIZE;
                const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
                st.push(force_portable ? pareto_eft_sum_block_portable(x + lo, len)
                                       : pareto_eft_sum_block_simd(x + lo, len));
            }
            res = st.finalize();
        }
    }
    const double out = res.to_double();
    if (!is_finite_f64_bits(res.hi) || !is_finite_f64_bits(res.lo) || !is_finite_f64_bits(out)) {
        return pareto_krepro_sum_cold_ieee(x, n, force_portable != 0);
    }
    return out;
}

double krepro_eft_dot_f64(
    int64_t n,
    const double* a,
    const double* b,
    int n_threads,
    int force_portable
) {
    set_pareto_error(0);
    if (n <= 0 || a == nullptr || b == nullptr) {
        if (n < 0 || (n > 0 && (a == nullptr || b == nullptr))) set_pareto_error(1);
        return 0.0;
    }
    const int nt = effective_threads(n_threads);
    const size_t n_blocks = krepro_block_count_i64(n);
    ParetoDD64 res{};
    if (n_blocks == 1U) {
        res = force_portable ? pareto_eft_dot_block_portable(a, b, static_cast<size_t>(n))
                             : pareto_eft_dot_block_simd(a, b, static_cast<size_t>(n));
    } else {
        bool computed = false;
        if (nt > 1 && n_blocks >= 64U) {
            try {
                std::vector<ParetoDD64> blk(n_blocks);
                #pragma omp parallel for schedule(dynamic, 64) num_threads(nt)
                for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                    const int64_t lo = bi * KREPRO_BLOCK_SIZE;
                    const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
                    blk[static_cast<size_t>(bi)] =
                        force_portable ? pareto_eft_dot_block_portable(a + lo, b + lo, len)
                                       : pareto_eft_dot_block_simd(a + lo, b + lo, len);
                }
                res = pareto_pairwise_tree_reduce(blk.data(), n_blocks);
                computed = true;
            } catch (...) {
                /* OOM fallback: exact 0-ULP stack carry tree */
            }
        }
        if (!computed) {
            ParetoDD64TreeStack st{};
            for (int64_t bi = 0; bi < static_cast<int64_t>(n_blocks); ++bi) {
                const int64_t lo = bi * KREPRO_BLOCK_SIZE;
                const size_t len = static_cast<size_t>(std::min<int64_t>(KREPRO_BLOCK_SIZE, n - lo));
                st.push(force_portable ? pareto_eft_dot_block_portable(a + lo, b + lo, len)
                                       : pareto_eft_dot_block_simd(a + lo, b + lo, len));
            }
            res = st.finalize();
        }
    }
    const double out = res.to_double();
    if (!is_finite_f64_bits(res.hi) || !is_finite_f64_bits(res.lo) || !is_finite_f64_bits(out)) {
        return pareto_krepro_dot_cold_ieee(a, b, n, force_portable != 0);
    }
    return out;
}

void clean_and_sort_q9_soa9_f64(
    int64_t n_rows,
    const double* q_in_soa9,
    double* q_out_soa9,
    int fixed_q50,
    int n_threads,
    int force_portable
) {
    set_pareto_error(0);
    if (n_rows <= 0 || !safe_mul_i64_fits_size(n_rows, 9) ||
        !safe_mul_i64_fits_size(n_rows * 9, static_cast<int64_t>(sizeof(double))) ||
        q_in_soa9 == nullptr || q_out_soa9 == nullptr) {
        if (n_rows < 0 || !safe_mul_i64_fits_size(n_rows, 9) ||
            !safe_mul_i64_fits_size(n_rows * 9, static_cast<int64_t>(sizeof(double))) ||
            (n_rows > 0 && (q_in_soa9 == nullptr || q_out_soa9 == nullptr))) {
            set_pareto_error(1);
        }
        return;
    }
    const size_t n = static_cast<size_t>(n_rows);
    const size_t bytes = n * 9U * sizeof(double);
    if (q_out_soa9 != q_in_soa9 && pareto_ranges_overlap(q_out_soa9, bytes, q_in_soa9, bytes)) {
        set_pareto_error(1);
        return;
    }
    const int nt = effective_threads(n_threads);
    constexpr size_t TILE = 64U;
    const size_t n_tiles = (n - 1U) / TILE + 1U;
    const bool fq50 = (fixed_q50 != 0);
    const bool port = (force_portable != 0);

    #pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if (nt > 1 && n_tiles >= 16U)
    for (int64_t ti = 0; ti < static_cast<int64_t>(n_tiles); ++ti) {
        const size_t lo = static_cast<size_t>(ti) * TILE;
        const size_t hi = std::min(lo + TILE, n);
        if (port) {
            pareto_soa9_tile_scalar(lo, hi, n, q_in_soa9, q_out_soa9, fq50);
        } else {
            pareto_soa9_tile_simd(lo, hi, n, q_in_soa9, q_out_soa9, fq50);
        }
    }
}

}  // extern "C"
