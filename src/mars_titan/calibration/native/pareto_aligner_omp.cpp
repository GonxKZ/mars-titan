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
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double clamp_d(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

inline int effective_threads(int n_threads) {
    return n_threads < 1 ? 1 : n_threads;
}

/* Overflow-safe balanced chunk range for fixed-order deterministic reductions. */
inline void chunk_bounds(int64_t n_rows, int n_chunks, int ch, int64_t& lo, int64_t& hi) {
    int64_t q = n_rows / static_cast<int64_t>(n_chunks);
    int64_t r = n_rows % static_cast<int64_t>(n_chunks);
    int64_t c = static_cast<int64_t>(ch);
    lo = c * q + (c < r ? c : r);
    hi = lo + q + (c < r ? 1 : 0);
}

/* Exact Peter J. Acklam inverse standard normal CDF + 1 Halley polish
 * for full IEEE FP64 accuracy (< 1e-14 error across [1e-12, 1 - 1e-12]). */
inline double acklam_norm_ppf_scalar(double p) {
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
    if (n == 1) return s[0];
    double pos = q * static_cast<double>(n - 1);
    int64_t lo = static_cast<int64_t>(std::floor(pos));
    int64_t hi = static_cast<int64_t>(std::ceil(pos));
    if (lo < 0) lo = 0;
    if (hi >= n) hi = n - 1;
    double frac = pos - static_cast<double>(lo);
    return s[lo] + frac * (s[hi] - s[lo]);
}

#define CSWAP_D(arr, i, j)            \
    do {                              \
        double _u = (arr)[(i)];       \
        double _v = (arr)[(j)];       \
        (arr)[(i)] = _u < _v ? _u : _v; \
        (arr)[(j)] = _u < _v ? _v : _u; \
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

bool solve_dense_linear(int p_in, double* A, double* b, double* x) {
    if (p_in <= 0 || A == nullptr || b == nullptr || x == nullptr) return false;
    const size_t p = static_cast<size_t>(p_in);
    for (size_t col = 0; col < p; ++col) {
        size_t piv = col;
        double max_abs = std::fabs(A[col * p + col]);
        for (size_t row = col + 1; row < p; ++row) {
            double v = std::fabs(A[row * p + col]);
            if (v > max_abs) {
                max_abs = v;
                piv = row;
            }
        }
        if (max_abs < 1e-14 || !std::isfinite(max_abs)) return false;
        if (piv != col) {
            for (size_t k = col; k < p; ++k) std::swap(A[col * p + k], A[piv * p + k]);
            std::swap(b[col], b[piv]);
        }
        double diag = A[col * p + col];
        for (size_t row = col + 1; row < p; ++row) {
            double factor = A[row * p + col] / diag;
            A[row * p + col] = 0.0;
            for (size_t k = col + 1; k < p; ++k) A[row * p + k] -= factor * A[col * p + k];
            b[row] -= factor * b[col];
        }
    }
    for (int64_t row_s = static_cast<int64_t>(p) - 1; row_s >= 0; --row_s) {
        size_t row = static_cast<size_t>(row_s);
        double sum = b[row];
        for (size_t k = row + 1; k < p; ++k) sum -= A[row * p + k] * x[k];
        double diag = A[row * p + row];
        if (std::fabs(diag) < 1e-14 || !std::isfinite(diag)) return false;
        x[row] = sum / diag;
    }
    return true;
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
        return a.v < b.v;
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
    double denom = std::sqrt(ss * n_y);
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

void acklam_norm_ppf_array_f64(int64_t n, const double* p, double* out, int n_threads) {
    if (n <= 0 || p == nullptr || out == nullptr) return;
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(static) num_threads(nt) if (n >= 4096 && nt > 1)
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
    if (n_rows <= 0 || n_sess <= 0 || bounds == nullptr || pred == nullptr ||
        out_h_geo == nullptr || out_z_blom == nullptr) {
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
                double m = sorted_quantile_lin(svals.data(), n, 0.5);
                double q25 = sorted_quantile_lin(svals.data(), n, 0.25);
                double q75 = sorted_quantile_lin(svals.data(), n, 0.75);
                double iqr = q75 - q25;

                abs_dev.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) abs_dev[static_cast<size_t>(i)] = std::fabs(svals[static_cast<size_t>(i)] - m);
                std::sort(abs_dev.begin(), abs_dev.end());
                double mad = sorted_quantile_lin(abs_dev.data(), n, 0.5);

                double sig = std::max(1.4826 * mad, iqr / 1.3489795003921634);
                if (sig <= 1e-8) {
                    double mu = 0.0;
                    for (int64_t i = 0; i < n; ++i) mu += clean[static_cast<size_t>(i)];
                    mu /= static_cast<double>(n);
                    double vv = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double d = clean[static_cast<size_t>(i)] - mu;
                        vv += d * d;
                    }
                    sig = std::sqrt(vv / static_cast<double>(n));
                }

                if (sig <= 1e-12) {
                    for (int64_t i = 0; i < n; ++i) out_h_geo[lo + i] = 0.0;
                } else {
                    double inv_sc = 1.0 / (sig * c_tanh);
                    double h_sum = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double hv = c_tanh * std::tanh((clean[static_cast<size_t>(i)] - m) * inv_sc);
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
    if (n_rows <= 0 || n_sess <= 0 || bounds == nullptr || score == nullptr || out == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);

    #pragma omp parallel num_threads(nt) if (n_sess >= 2 && nt > 1)
    {
        std::vector<double> s_seg;
        std::vector<double> col_fin;
        std::vector<double> b_mat;
        std::vector<double> gram;
        std::vector<double> rhs;
        std::vector<double> gram_copy;
        std::vector<double> rhs_copy;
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

                    double mean = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double v = exposures[(lo + i) * n_exp + j];
                        mean += std::isfinite(v) ? v : med;
                    }
                    mean /= static_cast<double>(n);

                    double ss = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double v = exposures[(lo + i) * n_exp + j];
                        double d = (std::isfinite(v) ? v : med) - mean;
                        ss += d * d;
                    }
                    double sd = std::sqrt(ss / static_cast<double>(n));
                    if (sd > 1e-12) {
                        double inv_sd = 1.0 / sd;
                        bool any_nz = false;
                        for (int64_t i = 0; i < n; ++i) {
                            double v = exposures[(lo + i) * n_exp + j];
                            double z = clamp_d(((std::isfinite(v) ? v : med) - mean) * inv_sd, -5.0, 5.0);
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

                gram.assign(static_cast<size_t>(p) * static_cast<size_t>(p), 0.0);
                rhs.assign(static_cast<size_t>(p), 0.0);
                for (int64_t i = 0; i < n; ++i) {
                    const double* bi = &b_mat[static_cast<size_t>(i) * max_p];
                    double si = s_seg[static_cast<size_t>(i)];
                    for (int r = 0; r < p; ++r) {
                        double br = bi[r];
                        rhs[static_cast<size_t>(r)] += br * si;
                        for (int c = r; c < p; ++c) gram[static_cast<size_t>(r) * p + c] += br * bi[c];
                    }
                }
                for (int r = 0; r < p; ++r) {
                    for (int c = 0; c < r; ++c) gram[static_cast<size_t>(r) * p + c] = gram[static_cast<size_t>(c) * p + r];
                }
                if (ridge_lambda > 0.0) {
                    double pen = ridge_lambda * static_cast<double>(n) / 100.0;
                    int start_pen = include_intercept ? 1 : 0;
                    for (int r = start_pen; r < p; ++r) gram[static_cast<size_t>(r) * p + r] += pen;
                }

                beta.assign(static_cast<size_t>(p), 0.0);
                gram_copy = gram;
                rhs_copy = rhs;
                if (!solve_dense_linear(p, gram_copy.data(), rhs_copy.data(), beta.data())) {
                    gram_copy = gram;
                    rhs_copy = rhs;
                    for (int r = 0; r < p; ++r) gram_copy[static_cast<size_t>(r) * p + r] += 1e-10;
                    if (!solve_dense_linear(p, gram_copy.data(), rhs_copy.data(), beta.data())) {
                        beta.assign(static_cast<size_t>(p), 0.0);
                    }
                }

                s_perp.resize(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    const double* bi = &b_mat[static_cast<size_t>(i) * max_p];
                    double fit = 0.0;
                    for (int r = 0; r < p; ++r) fit += bi[r] * beta[static_cast<size_t>(r)];
                    s_perp[static_cast<size_t>(i)] = s_seg[static_cast<size_t>(i)] - fit;
                }

                if (gamma >= 1.0) {
                    std::memcpy(out + lo, s_perp.data(), static_cast<size_t>(n) * sizeof(double));
                } else {
                    double mb = 0.0, mp = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        mb += s_seg[static_cast<size_t>(i)];
                        mp += s_perp[static_cast<size_t>(i)];
                    }
                    mb /= static_cast<double>(n);
                    mp /= static_cast<double>(n);
                    double vb = 0.0, vp = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        double db = s_seg[static_cast<size_t>(i)] - mb;
                        double dp = s_perp[static_cast<size_t>(i)] - mp;
                        vb += db * db;
                        vp += dp * dp;
                    }
                    double sdb = std::sqrt(vb / static_cast<double>(n));
                    double sdp = std::sqrt(vp / static_cast<double>(n));
                    if (sdb > 1e-12 && sdp > 1e-12) {
                        double w1 = (1.0 - gamma) / sdb;
                        double w2 = gamma / sdp;
                        for (int64_t i = 0; i < n; ++i) {
                            out[lo + i] = w1 * s_seg[static_cast<size_t>(i)] + w2 * s_perp[static_cast<size_t>(i)];
                        }
                    } else {
                        for (int64_t i = 0; i < n; ++i) {
                            out[lo + i] = (1.0 - gamma) * s_seg[static_cast<size_t>(i)] +
                                          gamma * s_perp[static_cast<size_t>(i)];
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
    if (n_cfg <= 0 || out_metrics == nullptr || cfgs == nullptr) return;
    if (n_sess <= 0 || n_rows <= 0 || bounds == nullptr || aid_codes == nullptr ||
        raw_std == nullptr || rnk_std == nullptr || v_rel == nullptr || a_rel == nullptr ||
        y == nullptr || ly == nullptr || n_y == nullptr || aum_over_adv == nullptr ||
        eta_vol == nullptr || ex_offsets == nullptr) {
        std::memset(out_metrics, 0, static_cast<size_t>(n_cfg) * 4 * sizeof(double));
        return;
    }
    int nt = effective_threads(n_threads);
    const double sqrt_ppy = std::sqrt(periods_per_year);
    const bool has_neut = (neut_std != nullptr && neut_rnk_std != nullptr);

    int64_t max_sess_n = 0;
    for (int64_t s = 0; s < n_sess; ++s) {
        int64_t len = bounds[2 * s + 1] - bounds[2 * s];
        if (len > max_sess_n) max_sess_n = len;
    }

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

            double w_c = 1.0, peak = 1.0, max_dd = 0.0;
            for (int64_t s = 0; s < n_sess; ++s) {
                double r1 = clamp_d(g_arr[static_cast<size_t>(s)] - c_arr[static_cast<size_t>(s)], -0.95, 5.0);
                w_c *= (1.0 + r1);
                if (w_c > peak) peak = w_c;
                double dd = (peak - w_c) / std::max(peak, 1e-12);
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
    if (n_cols <= 0 || out_q == nullptr) return;
    if (n_rows <= 0 || vals_mat == nullptr || weights == nullptr || q_levels == nullptr) {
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
            if (!(total_w > 0.0)) {
                size_t m = vw.size();
                out_q[k] = (m % 2 == 1) ? vw[m / 2].v : 0.5 * (vw[m / 2 - 1].v + vw[m / 2].v);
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
        double med = (m % 2 == 1) ? vw[m / 2].v : 0.5 * (vw[m / 2 - 1].v + vw[m / 2].v);
        for (int64_t k = 0; k < n_q; ++k) out_q[k] = med;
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
    if (n_rows <= 0 || n_levels < 2 || q_mat == nullptr || taus == nullptr || out_prob == nullptr) {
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

        #pragma omp for schedule(static)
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
                        std::sort(q_local, q_local + n_levels);
                    }
                    q = q_local;
                } else {
                    for (int64_t k = 0; k < n_levels; ++k) q_dyn[static_cast<size_t>(k)] = row_ptr[k];
                    std::sort(q_dyn.begin(), q_dyn.end());
                    q = q_dyn.data();
                }
            }

            int64_t cnt = 0;
            for (int64_t k = 0; k < n_levels; ++k) cnt += (q[k] <= 0.0) ? 1 : 0;

            double f0 = 0.5;
            if (cnt >= 1 && cnt < n_levels) {
                double q_lo = q[cnt - 1];
                double q_hi = q[cnt];
                double span = std::max(q_hi - q_lo, 1e-30);
                double frac = clamp_d((0.0 - q_lo) / span, 0.0, 1.0);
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
    if (out_a == nullptr || out_b == nullptr) return;
    if (n_rows < 20 || z == nullptr || y_bin == nullptr) {
        *out_a = 0.0;
        *out_b = 0.0;
        return;
    }
    int nt = effective_threads(n_threads);
    const int n_chunks = 32;

    int64_t c_cnt[32] = {0};
    double c_wsum[32] = {0.0};
    double c_ysum[32] = {0.0};

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 8192 && nt > 1)
    for (int ch = 0; ch < n_chunks; ++ch) {
        int64_t lo = 0, hi = 0;
        chunk_bounds(n_rows, n_chunks, ch, lo, hi);
        int64_t lc = 0;
        double lw = 0.0, ly = 0.0;
        for (int64_t i = lo; i < hi; ++i) {
            double zi = z[i];
            double yi = y_bin[i];
            double wi = (weights != nullptr) ? weights[i] : 1.0;
            if (std::isfinite(zi) && std::isfinite(yi) && std::isfinite(wi) && wi > 0.0) {
                ++lc;
                lw += wi;
                ly += wi * yi;
            }
        }
        c_cnt[static_cast<size_t>(ch)] = lc;
        c_wsum[static_cast<size_t>(ch)] = lw;
        c_ysum[static_cast<size_t>(ch)] = ly;
    }

    int64_t n_fin = 0;
    double sum_w = 0.0, sum_y = 0.0;
    for (int ch = 0; ch < n_chunks; ++ch) {
        n_fin += c_cnt[static_cast<size_t>(ch)];
        sum_w += c_wsum[static_cast<size_t>(ch)];
        sum_y += c_ysum[static_cast<size_t>(ch)];
    }
    if (n_fin < 20 || !(sum_w > 0.0)) {
        *out_a = 0.0;
        *out_b = 0.0;
        return;
    }
    double p_bar = clamp_d(sum_y / sum_w, 1e-4, 1.0 - 1e-4);
    double a = 0.05;
    double b = std::log(p_bar / (1.0 - p_bar));
    double inv_w = 1.0 / sum_w;

    double acc[32 * 5] = {0.0};

    for (int it = 0; it < max_iter; ++it) {
        #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 8192 && nt > 1)
        for (int ch = 0; ch < n_chunks; ++ch) {
            int64_t lo = 0, hi = 0;
            chunk_bounds(n_rows, n_chunks, ch, lo, hi);
            double ga = 0.0, gb = 0.0, haa = 0.0, hab = 0.0, hbb = 0.0;
            for (int64_t i = lo; i < hi; ++i) {
                double zi = z[i];
                double yi = y_bin[i];
                double wi = (weights != nullptr) ? weights[i] : 1.0;
                if (std::isfinite(zi) && std::isfinite(yi) && std::isfinite(wi) && wi > 0.0) {
                    double zc = clamp_d(zi, -12.0, 12.0);
                    double eta = clamp_d(a * zc + b, -30.0, 30.0);
                    double p = 1.0 / (1.0 + std::exp(-eta));
                    double wt_i = wi * std::max(p * (1.0 - p), 1e-9);
                    double wd = wi * (p - yi);
                    ga += wd * zc;
                    gb += wd;
                    haa += wt_i * zc * zc;
                    hab += wt_i * zc;
                    hbb += wt_i;
                }
            }
            double* dst = &acc[static_cast<size_t>(ch) * 5];
            dst[0] = ga; dst[1] = gb; dst[2] = haa; dst[3] = hab; dst[4] = hbb;
        }

        double s_ga = 0.0, s_gb = 0.0, s_haa = 0.0, s_hab = 0.0, s_hbb = 0.0;
        for (int ch = 0; ch < n_chunks; ++ch) {
            const double* src = &acc[static_cast<size_t>(ch) * 5];
            s_ga += src[0]; s_gb += src[1]; s_haa += src[2]; s_hab += src[3]; s_hbb += src[4];
        }

        double g_a = s_ga * inv_w + l2_a * a;
        double g_b = s_gb * inv_w;
        double h_aa = s_haa * inv_w + l2_a + 1e-8;
        double h_ab = s_hab * inv_w;
        double h_bb = s_hbb * inv_w + 1e-8;
        double det = h_aa * h_bb - h_ab * h_ab;
        if (std::fabs(det) < 1e-18) break;
        double da = (h_bb * g_a - h_ab * g_b) / det;
        double db = (-h_ab * g_a + h_aa * g_b) / det;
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
    if (out_q == nullptr) return;
    if (n_rows <= 0 || n_sess <= 0 || bounds == nullptr || base_q == nullptr || scale == nullptr ||
        c_levels == nullptr || taus == nullptr) {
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
            const double gain = (shift_mult != nullptr) ? clamp_d(shift_mult[s], 0.5, 4.0) : 1.0;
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
                if (use_var_target) {
                    double si = std::max(scale[i], 1e-5);
                    double z = (yi - qo[4]) / si;
                    r2_sum += std::min(z * z, 25.0);
                    ++r2_cnt;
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
 * 9. Parallel nan_to_num + in-register 9-element row sort (replaces 15.7s NumPy!)
 * ============================================================================ */
void clean_and_sort_q9_f64(
    int64_t n_rows,
    const double* q_in,
    double* q_out,
    int fixed_q50,
    int n_threads
) {
    if (n_rows <= 0 || q_in == nullptr || q_out == nullptr) return;
    int nt = effective_threads(n_threads);
    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        const double* src = q_in + i * 9;
        double qv[9];
        for (int k = 0; k < 9; ++k) {
            double v = src[k];
            if (std::isnan(v)) {
                v = 0.0;
            } else if (std::isinf(v)) {
                v = (v > 0.0) ? 0.25 : -0.25;
            }
            qv[k] = v;
        }
        if (fixed_q50) {
            project_monotone_fixed_q50(qv);
        } else {
            sort9_in_register(qv);
        }
        double* dst = q_out + i * 9;
        for (int k = 0; k < 9; ++k) dst[k] = qv[k];
    }
}

/* ============================================================================
 * 10. Deterministic Parallel Discrete Pinball CRPS (`2 * mean(pinball)`)
 *     Fixed 32-chunk reduction -> 0.0 ULP deterministic across 1..N threads!
 * ============================================================================ */
double pinball_crps_q9_f64(
    int64_t n_rows,
    const double* q_mat,
    const double* y,
    const double* taus,
    int already_sorted,
    int n_threads
) {
    if (n_rows <= 0 || q_mat == nullptr || y == nullptr || taus == nullptr) return 0.0;
    int nt = effective_threads(n_threads);
    const int n_chunks = 32;
    double chunk_sum[32] = {0.0};
    int64_t chunk_cnt[32] = {0};

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int ch = 0; ch < n_chunks; ++ch) {
        int64_t lo = 0, hi = 0;
        chunk_bounds(n_rows, n_chunks, ch, lo, hi);
        double acc = 0.0;
        int64_t cnt = 0;
        for (int64_t i = lo; i < hi; ++i) {
            double yi = y[i];
            if (!std::isfinite(yi)) continue;
            const double* row = q_mat + i * 9;
            double qv[9];
            const double* q = row;
            if (!already_sorted) {
                for (int k = 0; k < 9; ++k) qv[k] = row[k];
                sort9_in_register(qv);
                q = qv;
            }
            for (int k = 0; k < 9; ++k) {
                double diff = yi - q[k];
                double tk = taus[k];
                acc += (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
            }
            ++cnt;
        }
        chunk_sum[ch] = acc;
        chunk_cnt[ch] = cnt;
    }

    double tot = 0.0;
    int64_t tot_cnt = 0;
    for (int ch = 0; ch < n_chunks; ++ch) {
        tot += chunk_sum[ch];
        tot_cnt += chunk_cnt[ch];
    }
    if (tot_cnt <= 0) return 0.0;
    return 2.0 * tot / (static_cast<double>(tot_cnt) * 9.0);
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
    if (out_c9 == nullptr) return;
    if (n_rows <= 0 || y == nullptr || q50_anchor == nullptr || scale == nullptr ||
        weights == nullptr || taus == nullptr) {
        std::memset(out_c9, 0, 9 * sizeof(double));
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (q_beta > 0.0 && q_raw_sorted != nullptr);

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
                            out_c9[k] = (m % 2 == 1) ? vw_m[m / 2].v : 0.5 * (vw_m[m / 2 - 1].v + vw_m[m / 2].v);
                        } else {
                            out_c9[k] = lookup_weighted_quantile_sorted(vw_m, cdf_m, qc);
                        }
                    }
                } else if (vw_main.empty()) {
                    out_c9[k] = 0.0;
                } else if (!(total_w > 0.0)) {
                    size_t m = vw_main.size();
                    out_c9[k] = (m % 2 == 1) ? vw_main[m / 2].v : 0.5 * (vw_main[m / 2 - 1].v + vw_main[m / 2].v);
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
                out_c9[k] = (m % 2 == 1) ? vw[m / 2].v : 0.5 * (vw[m / 2 - 1].v + vw[m / 2].v);
                continue;
            }
            out_c9[k] = lookup_weighted_quantile_sorted(vw, cdf_norm, qc);
        } catch (...) {
            out_c9[k] = 0.0;
        }
    }
}

/* ============================================================================
 * 12. Fused Zero-Copy Conformal CRPS Evaluator (deterministic 32-chunk reduce)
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
    if (n_rows <= 0 || y == nullptr || q50_anchor == nullptr || scale == nullptr ||
        c_levels == nullptr || taus == nullptr) {
        return 0.0;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (q_beta > 0.0 && q_raw_sorted != nullptr);
    const int n_chunks = 32;
    double chunk_sum[32] = {0.0};
    int64_t chunk_cnt[32] = {0};

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int ch = 0; ch < n_chunks; ++ch) {
        int64_t lo = 0, hi = 0;
        chunk_bounds(n_rows, n_chunks, ch, lo, hi);
        double acc = 0.0;
        int64_t cnt = 0;
        for (int64_t i = lo; i < hi; ++i) {
            double yi = y[i];
            if (!std::isfinite(yi)) continue;
            const double a50 = q50_anchor[i];
            const double si = scale[i];
            double qv[9];
            if (use_raw) {
                const double* qr = q_raw_sorted + i * 9;
                const double qr4 = qr[4];
                for (int k = 0; k < 9; ++k) {
                    double v = a50 + q_beta * (qr[k] - qr4) + c_levels[k] * si;
                    qv[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
                }
            } else {
                for (int k = 0; k < 9; ++k) {
                    double v = a50 + c_levels[k] * si;
                    qv[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
                }
            }
            if (s_med != nullptr) {
                double v4 = a50 + c_levels[4] * s_med[i];
                qv[4] = std::isfinite(v4) ? v4 : (std::isnan(v4) ? 0.0 : (v4 > 0.0 ? 0.25 : -0.25));
            }
            if (fixed_q50) {
                project_monotone_fixed_q50(qv);
            } else {
                sort9_in_register(qv);
            }
            for (int k = 0; k < 9; ++k) {
                double diff = yi - qv[k];
                double tk = taus[k];
                acc += (diff >= 0.0) ? (tk * diff) : ((tk - 1.0) * diff);
            }
            ++cnt;
        }
        chunk_sum[ch] = acc;
        chunk_cnt[ch] = cnt;
    }

    double tot = 0.0;
    int64_t tot_cnt = 0;
    for (int ch = 0; ch < n_chunks; ++ch) {
        tot += chunk_sum[ch];
        tot_cnt += chunk_cnt[ch];
    }
    if (tot_cnt <= 0) return 0.0;
    return 2.0 * tot / (static_cast<double>(tot_cnt) * 9.0);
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
    if (n_rows <= 0 || q50_anchor == nullptr || scale == nullptr || s_med == nullptr ||
        c_levels == nullptr || taus == nullptr || out_prob == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (q_beta > 0.0 && q_raw_sorted != nullptr);

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        const double a50 = q50_anchor[i];
        const double si = scale[i];
        double qv[9];
        if (use_raw) {
            const double* qr = q_raw_sorted + i * 9;
            const double qr4 = qr[4];
            for (int k = 0; k < 9; ++k) {
                double v = a50 + q_beta * (qr[k] - qr4) + c_levels[k] * si;
                qv[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                double v = a50 + c_levels[k] * si;
                qv[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
            }
        }
        double v4 = a50 + c_levels[4] * s_med[i];
        qv[4] = std::isfinite(v4) ? v4 : (std::isnan(v4) ? 0.0 : (v4 > 0.0 ? 0.25 : -0.25));
        project_monotone_fixed_q50(qv);

        int cnt = 0;
        for (int k = 0; k < 9; ++k) cnt += (qv[k] <= 0.0) ? 1 : 0;

        double f0 = 0.5;
        if (cnt >= 1 && cnt < 9) {
            double q_lo = qv[cnt - 1];
            double q_hi = qv[cnt];
            double span = std::max(q_hi - q_lo, 1e-30);
            double frac = clamp_d((0.0 - q_lo) / span, 0.0, 1.0);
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
    if (n_rows <= 0 || q50_base == nullptr || scale == nullptr || s_med == nullptr ||
        c_levels == nullptr || out_base_q_shifted == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const bool use_raw = (q_beta > 0.0 && q_raw_sorted != nullptr);

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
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
                    double v = (k == 4) ? q50_sh : (bk + c_levels[k] * si);
                    qs[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
                }
            }
        } else {
            for (int k = 0; k < 9; ++k) {
                double bk = (k == 4) ? q50_sh : a50;
                dst_b[k] = bk;
                if (out_q_static != nullptr) {
                    double v = (k == 4) ? q50_sh : (bk + c_levels[k] * si);
                    qs[k] = std::isfinite(v) ? v : (std::isnan(v) ? 0.0 : (v > 0.0 ? 0.25 : -0.25));
                }
            }
        }

        if (out_q_static != nullptr) {
            project_monotone_fixed_q50(qs);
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
    if (n_rows <= 0 || u_count <= 0 || unique_x == nullptr || gap_p0 == nullptr ||
        gap_p1 == nullptr || tie_p0 == nullptr || tie_p1 == nullptr || scores == nullptr ||
        out_p_minimax == nullptr) {
        return;
    }
    int nt = effective_threads(n_threads);
    const double* ux_end = unique_x + u_count;

    #pragma omp parallel for schedule(static) num_threads(nt) if (n_rows >= 4096 && nt > 1)
    for (int64_t i = 0; i < n_rows; ++i) {
        double x = scores[i];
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
        p0 = clamp_d(p0, 0.0, 1.0);
        p1 = clamp_d(p1 < p0 ? p0 : p1, 0.0, 1.0);
        double denom = 1.0 - p0 + p1;
        out_p_minimax[i] = (denom > 0.0) ? (p1 / denom) : 0.5;
    }
}

}  // extern "C"
