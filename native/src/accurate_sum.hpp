#ifndef MARS_TITAN_ACCURATE_SUM_HPP
#define MARS_TITAN_ACCURATE_SUM_HPP

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <utility>

namespace mars_titan::simulation {
inline constexpr std::size_t partial_capacity = 128;
inline constexpr int binary64_precision = 53;
inline constexpr double cash_roundoff_ulps = 8;

inline bool accurate_sum_is_finite_bits(double v) noexcept {
    constexpr uint64_t exp_mask = 0x7FF0000000000000ULL;
    return (std::bit_cast<uint64_t>(v) & exp_mask) != exp_mask;
}

/* Parciales no solapados mediante TwoSum, con presupuesto fijo para exponentes binary64.
 * Zero-copy fast path: evita inicializar/copiar los 128 doubles completos (1024 B) en cada add()
 * preservando semántica exacta bit-a-bit (0 ULP) y rollback atómico en caso de desbordamiento. */
class AccurateSum {
  public:
    [[nodiscard]] bool add(double value) noexcept {
        if (!accurate_sum_is_finite_bits(value)) {
            return false;
        }
        const std::size_t n = count_;
        if (n == 0U) {
            if (value != 0.0) {
                partials_[0] = value;
                count_ = 1U;
            }
            return true;
        }
        double next_partials[partial_capacity];
        std::size_t retained = 0U;
        for (std::size_t index = 0U; index < n; ++index) {
            double other = partials_[index];
            if (std::abs(value) < std::abs(other)) {
                std::swap(value, other);
            }
            const double high = value + other;
            const double low = other - (high - value);
            if (!accurate_sum_is_finite_bits(high)) {
                return false;
            }
            if (low != 0.0) {
                next_partials[retained++] = low;
            }
            value = high;
        }
        if (value != 0.0) {
            if (retained == partial_capacity) {
                return false;
            }
            next_partials[retained++] = value;
        }
        for (std::size_t i = 0U; i < retained; ++i) {
            partials_[i] = next_partials[i];
        }
        count_ = retained;
        return true;
    }

    // Fast atomic rollback snapshot (copies only active count_ partials, typically 1..4 doubles).
    [[nodiscard]] std::size_t save_active(double (&out_buf)[partial_capacity]) const noexcept {
        const std::size_t n = count_;
        for (std::size_t i = 0U; i < n; ++i) {
            out_buf[i] = partials_[i];
        }
        return n;
    }

    void restore_active(const double (&in_buf)[partial_capacity], std::size_t n) noexcept {
        for (std::size_t i = 0U; i < n; ++i) {
            partials_[i] = in_buf[i];
        }
        count_ = n;
    }

    [[nodiscard]] double value() const noexcept {
        if (count_ == 0U) {
            return 0.0;
        }
        auto remaining = count_ - 1U;
        const std::span partials{partials_};
        double high = partials[remaining];
        double low = 0.0;
        while (remaining != 0U) {
            const double previous = high;
            const double following = partials[--remaining];
            high = previous + following;
            low = following - (high - previous);
            if (low != 0.0) {
                break;
            }
        }
        // Redondear al par cuando los parciales restantes están en el mismo lado del empate.
        if (remaining != 0U && ((low < 0.0 && partials[remaining - 1U] < 0.0) ||
                                (low > 0.0 && partials[remaining - 1U] > 0.0))) {
            const double adjustment = low * 2.0;
            const double rounded = high + adjustment;
            if (rounded - high == adjustment) {
                high = rounded;
            }
        }
        return high;
    }

  private:
    std::array<double, partial_capacity> partials_{};
    std::size_t count_ = 0U;
};

struct CashMovements {
    AccurateSum balance;
    AccurateSum magnitude;

    [[nodiscard]] bool add(double value) noexcept {
        if (!accurate_sum_is_finite_bits(value)) {
            return false;
        }
        double saved_bal[partial_capacity];
        const std::size_t saved_cnt = balance.save_active(saved_bal);
        if (!balance.add(value)) {
            return false;
        }
        if (!magnitude.add(std::abs(value))) {
            balance.restore_active(saved_bal, saved_cnt);
            return false;
        }
        return true;
    }

    [[nodiscard]] double reconciled() const noexcept {
        const double result = balance.value();
        const double size = magnitude.value();
        int exponent = 0;
        std::frexp(size, &exponent);
        const double ulp = size == 0 ? std::numeric_limits<double>::denorm_min()
                                     : std::max(std::numeric_limits<double>::denorm_min(),
                                                std::ldexp(1.0, exponent - binary64_precision));
        return std::abs(result) <= cash_roundoff_ulps * ulp ? 0 : result;
    }
};
} // namespace mars_titan::simulation

#endif
