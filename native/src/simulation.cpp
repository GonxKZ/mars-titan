#include "mars_titan/simulation.h"
#include "accurate_sum.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
// V15 dynamic asset sizing ceiling: removes hardcoded 4096/8192 cap (supports N=10,370..65,536+)
// while still rejecting pathological UINT32_MAX fuzz counts safely before memory access.
constexpr std::size_t max_assets = 1'048'576;
constexpr std::size_t max_accounts = 32;
constexpr std::size_t max_dynamic_accounts = 4096;
constexpr std::size_t price_width = 5;
constexpr std::size_t observation_width = 6;
constexpr std::size_t close_column = 3;
constexpr std::size_t volume_column = 4;
constexpr std::size_t presence_column = 5;
constexpr int binary64_precision = 53;
constexpr std::size_t position_bytes = 32;
constexpr std::size_t account_bytes = 40;
constexpr std::size_t trade_bytes = 32;
constexpr double maximum_cost_rate = 0.1;
constexpr double observation_limit = 10;
constexpr double volume_log_scale = 20;
constexpr double quantity_tolerance = 1e-12;
constexpr double unknown = std::numeric_limits<double>::quiet_NaN();
constexpr std::size_t rules_bytes = 48;
constexpr std::size_t shortest_characters = 32;
constexpr uint64_t decimal_base = 10;
constexpr int cent_decimals = 2;
constexpr int maximum_band_decimals = 10;
constexpr int maximum_dropped_digits = 30;
constexpr uint64_t exact_integer_limit = uint64_t{1} << binary64_precision;
constexpr double cents_per_unit = 100;
constexpr double approximate_limit_slack = 1e-12;
// Una décima parte de 2^53 céntimos deja holgura frente al rechazo de rounded_cents.
constexpr double approximate_price_limit = 9e12;
static_assert(std::numeric_limits<double>::is_iec559);
static_assert(std::numeric_limits<double>::digits == binary64_precision);
static_assert(sizeof(mt_position_v1) == position_bytes && sizeof(mt_account_v1) == account_bytes);
static_assert(sizeof(mt_trade_v1) == trade_bytes && sizeof(mt_rules_v1) == rules_bytes);
// Producto exacto de hasta 28 cifras decimales para los precios límite.
__extension__ using Wide = unsigned __int128;
static_assert(std::is_standard_layout_v<mt_position_v1>);
static_assert(std::is_trivially_copyable_v<mt_position_v1>);

int failure(int code, std::string_view message, char *error, std::size_t capacity) noexcept {
    if (error != nullptr && capacity != 0) {
        const std::span destination{error, capacity};
        const auto size = std::min(message.size(), capacity - 1);
        std::copy_n(message.begin(), size, destination.begin());
        destination[size] = '\0';
    }
    return code;
}

bool nonnegative(double value) noexcept { return std::isfinite(value) && value >= 0; }

bool spans_overlap(const void *pa, std::size_t bytes_a, const void *pb,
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

double safe_mul_div(double a, double b, double den) noexcept {
    if (a == 0.0 || b == 0.0) {
        return 0.0;
    }
    int ea = 0;
    int eb = 0;
    int ed = 0;
    const double ma = std::frexp(a, &ea);
    const double mb = std::frexp(b, &eb);
    const double md = std::frexp(den, &ed);
    return std::ldexp((ma * mb) / md, ea + eb - ed);
}

double safe_rel_change(double close, double before) noexcept {
    int ec = 0;
    int eb = 0;
    std::frexp(close, &ec);
    std::frexp(before, &eb);
    if (ec - eb > 60) {
        return std::numeric_limits<double>::infinity();
    }
    if (eb - ec > 60) {
        return safe_mul_div(close, 1.0, before) - 1.0;
    }
    const int shift = std::max(ec, eb);
    const double cs = std::ldexp(close, -shift);
    const double bs = std::ldexp(before, -shift);
    return (cs - bs) / bs;
}

bool price_or_missing(double value) noexcept {
    return std::isnan(value) || (std::isfinite(value) && value > 0);
}

using mars_titan::simulation::AccurateSum;
using mars_titan::simulation::CashMovements;

struct Execution {
    double quantity;
    double price;
};

bool fill(mt_position_v1 &position, mt_account_v1 &account, mt_trade_v1 &trade,
          CashMovements &movements, AccurateSum &costs_sum, AccurateSum &turnover_sum,
          Execution execution, double rate) noexcept {
    const auto [quantity, price] = execution;
    const double notional = quantity * price;
    const double abs_notional = std::abs(notional);
    const double cost = abs_notional * rate;
    if (!std::isfinite(notional) || !std::isfinite(cost) || !movements.add(-notional) ||
        !movements.add(-cost) || !costs_sum.add(cost) || !turnover_sum.add(abs_notional)) {
        return false;
    }
    position.quantity += quantity;
    if (std::abs(position.quantity) < quantity_tolerance) {
        position.quantity = 0;
    }
    account.costs = costs_sum.value();
    account.turnover = turnover_sum.value();
    trade.quantity = quantity;
    trade.price = price;
    trade.cost = cost;
    return nonnegative(position.quantity) && nonnegative(account.costs) &&
           nonnegative(account.turnover);
}

bool valid_positions(std::span<const mt_position_v1> positions,
                     std::span<const uint32_t> currencies, std::span<const double> lots,
                     std::span<const uint8_t> retired, std::size_t accounts,
                     int64_t previous_close) noexcept {
    for (std::size_t index = 0; index < positions.size(); ++index) {
        const auto &position = positions[index];
        const bool ordered = !std::isnan(position.target);
        if (currencies[index] >= accounts || !std::isfinite(lots[index]) || lots[index] <= 0 ||
            retired[index] > 1 || !nonnegative(position.quantity) ||
            (ordered && (!nonnegative(position.target) || position.decision_at > previous_close)) ||
            (!std::isnan(position.capacity) && !nonnegative(position.capacity)) ||
            (retired[index] != 0 &&
             (position.quantity != 0 || (ordered && position.target != 0)))) {
            return false;
        }
    }
    return true;
}

bool valid_accounts(std::span<const mt_account_v1> accounts) noexcept {
    return std::all_of(accounts.begin(), accounts.end(), [](const auto &account) {
        return nonnegative(account.cash) && nonnegative(account.costs) &&
               nonnegative(account.turnover) && nonnegative(account.receivable) &&
               (std::isnan(account.nav) || nonnegative(account.nav));
    });
}

bool valid_prices(std::span<const double> prices) noexcept {
    for (std::size_t offset = 0; offset < prices.size(); offset += price_width) {
        if (!price_or_missing(prices[offset]) || !price_or_missing(prices[offset + close_column]) ||
            (!std::isnan(prices[offset + volume_column]) &&
             !nonnegative(prices[offset + volume_column]))) {
            return false;
        }
    }
    return true;
}

float clipped(double value) noexcept {
    return static_cast<float>(std::clamp(value, -observation_limit, observation_limit));
}

// Dos comparaciones bastan: NaN no supera ninguna y el infinito queda fuera de [0, 1).
bool rate_below_one(double value) noexcept { return value >= 0 && value < 1; }

bool valid_rules(std::span<const mt_rules_v1> rules) noexcept {
    return std::all_of(rules.begin(), rules.end(), [](const auto &rule) {
        return nonnegative(rule.minimum_order) && !std::isinf(rule.reference) &&
               rate_below_one(rule.band) && rate_below_one(rule.buy_tax) &&
               rate_below_one(rule.sell_tax) && rule.odd_lot_exit <= 1 && rule.reserved == 0;
    });
}

// Valor exacto digits * 10^exponent.
struct DecimalNumber {
    uint64_t digits;
    int exponent;
};

// La representación más corta que recupera el mismo double coincide con repr de Python.
bool shortest_decimal(double value, DecimalNumber &result) noexcept {
    std::array<char, shortest_characters> buffer{};
    const auto written = std::to_chars(std::to_address(buffer.begin()),
                                       std::to_address(buffer.end()), value,
                                       std::chars_format::scientific);
    if (written.ec != std::errc{}) {
        return false;
    }
    const std::string_view text(buffer.data(),
                                static_cast<std::size_t>(written.ptr - buffer.data()));
    const auto marker = text.find('e');
    if (marker == std::string_view::npos) {
        return false;
    }
    uint64_t digits = 0;
    int fraction = 0;
    bool decimals = false;
    for (const char character : text.substr(0, marker)) {
        if (character == '.') {
            decimals = true;
            continue;
        }
        if (character < '0' || character > '9') {
            return false;
        }
        digits = digits * decimal_base + static_cast<uint64_t>(character - '0');
        fraction += decimals ? 1 : 0;
    }
    // to_chars escribe siempre el signo y al menos dos cifras del exponente.
    auto exponent_text = text.substr(marker + 1);
    if (exponent_text.size() < 2 ||
        (exponent_text.front() != '+' && exponent_text.front() != '-')) {
        return false;
    }
    const bool negative = exponent_text.front() == '-';
    exponent_text.remove_prefix(1);
    int exponent = 0;
    for (const char character : exponent_text) {
        if (character < '0' || character > '9') {
            return false;
        }
        exponent = exponent * static_cast<int>(decimal_base) + (character - '0');
    }
    result = {digits, (negative ? -exponent : exponent) - fraction};
    return true;
}

// coefficient * 10^exponent redondeado a céntimos por la mitad hacia arriba, como
// Decimal.quantize(Decimal("0.01"), ROUND_HALF_UP) seguido de float().
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool rounded_cents(Wide coefficient, int exponent, double &result) noexcept {
    const int shift = exponent + cent_decimals;
    Wide cents = coefficient;
    if (shift >= 0) {
        for (int step = 0; step < shift; ++step) {
            if (cents >= exact_integer_limit) {
                return false;
            }
            cents *= decimal_base;
        }
    } else if (-shift > maximum_dropped_digits) {
        // El coeficiente tiene menos de 29 cifras y queda por debajo de medio céntimo.
        cents = 0;
    } else {
        Wide divisor = 1;
        for (int step = 0; step < -shift; ++step) {
            divisor *= decimal_base;
        }
        cents = coefficient / divisor;
        if (2 * (coefficient % divisor) >= divisor) {
            ++cents;
        }
    }
    if (cents >= exact_integer_limit) {
        return false;
    }
    // Un entero exacto entre 100 da el double más cercano al decimal de dos cifras.
    result = static_cast<double>(static_cast<uint64_t>(cents)) / cents_per_unit;
    return true;
}

struct DailyLimits {
    double upper = unknown;
    double lower = unknown;
};

// Banda decimal digits / scale. value conserva el double original para reutilizarla.
struct DecimalBand {
    double value = unknown;
    uint64_t digits = 0;
    uint64_t scale = 1;
    int exponent = 0;
};

bool decimal_band(double band, DecimalBand &result) noexcept {
    DecimalNumber width{};
    if (!shortest_decimal(band, width) || width.exponent >= 0 ||
        -width.exponent > maximum_band_decimals) {
        return false;
    }
    uint64_t scale = 1;
    for (int step = 0; step < -width.exponent; ++step) {
        scale *= decimal_base;
    }
    if (width.digits >= scale) {
        return false;
    }
    result = {band, width.digits, scale, width.exponent};
    return true;
}

// Mismo resultado que Instrument.limits: Decimal(repr(reference)) * (1 ± Decimal(repr(band))).
// Con 17 cifras de referencia y 10 decimales de banda el producto cabe en las 28 cifras del
// contexto decimal de Python, que así no redondea antes de cuantizar.
bool exact_limits(double reference, const DecimalBand &band, DailyLimits &limits) noexcept {
    DecimalNumber base{};
    if (!std::isfinite(reference) || !shortest_decimal(reference, base)) {
        return false;
    }
    const int exponent = base.exponent + band.exponent;
    return rounded_cents(Wide{base.digits} * (band.scale + band.digits), exponent, limits.upper) &&
           rounded_cents(Wide{base.digits} * (band.scale - band.digits), exponent, limits.lower);
}

bool daily_limits(double reference, double band, DailyLimits &limits) noexcept {
    limits = {};
    if (band == 0 || std::isnan(reference) || reference <= 0) {
        return true;
    }
    DecimalBand width{};
    return decimal_band(band, width) && exact_limits(reference, width, limits);
}

/*
 * Motivo de bloqueo de una orden activa con referencia positiva. Cada producto binario difiere
 * de su límite decimal en medio céntimo más menos de 1e-15 veces el límite superior, también con
 * bandas próximas a 1. Con un margen de un céntimo más 1e-12 veces ese límite, una apertura fuera
 * de la franja se decide igual que con el cálculo exacto. Este se usa dentro de la franja y con
 * límites desde una décima parte de 2^53 céntimos, de modo que se conservan los mismos errores.
 */
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
bool limit_reason(double price, double delta, double reference, const DecimalBand &band,
                  int32_t &reason) noexcept {
    reason = MT_ORDER_COMPLETE;
    const double upper = reference * (1 + band.value);
    const double margin = 1 / cents_per_unit + upper * approximate_limit_slack;
    if (upper + margin < approximate_price_limit) {
        const double lower = reference * (1 - band.value);
        const bool near_upper = delta > 0 && std::abs(price - upper) <= margin;
        const bool near_lower = delta < 0 && std::abs(price - lower) <= margin;
        if (!near_upper && !near_lower) {
            if (delta > 0 && price > upper) {
                reason = MT_ORDER_LIMIT_UP;
            } else if (delta < 0 && price < lower) {
                reason = MT_ORDER_LIMIT_DOWN;
            }
            return true;
        }
    }
    DailyLimits limits{};
    if (!exact_limits(reference, band, limits)) {
        return false;
    }
    // Una apertura en el límite no se trata como ejecutable en esa dirección.
    if (delta > 0 && price >= limits.upper) {
        reason = MT_ORDER_LIMIT_UP;
    } else if (delta < 0 && price <= limits.lower) {
        reason = MT_ORDER_LIMIT_DOWN;
    }
    return true;
}

// Mayor venta admitida que no supera la deseada, como Instrument.sellable.
double sellable(double wanted, double held, double lot, const mt_rules_v1 &rule) noexcept {
    if (rule.odd_lot_exit == 0) {
        return std::min(held, std::floor(wanted / lot) * lot);
    }
    if (wanted >= held) {
        return held;
    }
    double best = std::floor(wanted / lot) * lot;
    if (best < std::max(rule.minimum_order, lot)) {
        best = 0;
    }
    double odd = lot > 0 ? std::fmod(held, lot) : 0;
    if (odd < quantity_tolerance || std::abs(odd - lot) < quantity_tolerance) {
        odd = 0;
    }
    if (odd != 0 && wanted >= odd) {
        best = std::max(best, odd + std::floor((wanted - odd) / lot) * lot);
    }
    return best;
}
} // namespace

extern "C" mt_layout_v1 mt_simulation_layout_v1() {
    return {1, sizeof(mt_position_v1), sizeof(mt_account_v1), sizeof(mt_trade_v1)};
}

extern "C" uint32_t mt_simulation_rules_size_v1() { return sizeof(mt_rules_v1); }

extern "C" int mt_simulation_price_limits_v1(double reference, double band, double *upper,
                                             double *lower, char *error,
                                             std::size_t error_capacity) {
    DailyLimits limits{};
    if (upper == nullptr || lower == nullptr || !rate_below_one(band) ||
        std::isinf(reference) || !daily_limits(reference, band, limits)) {
        return failure(MT_SIM_INVALID_ARGUMENT,
                       "La referencia o la banda no admiten un límite decimal exacto", error,
                       error_capacity);
    }
    *upper = limits.upper;
    *lower = limits.lower;
    return failure(MT_SIM_OK, {}, error, error_capacity);
}

namespace {
// Las reglas son opcionales. Sin ellas cada operación conserva la aritmética de v1.
template<std::size_t AccountCapacity> int step_accounts(
    uint32_t asset_count, uint32_t account_count, const uint32_t *currencies, const double *lots,
    const mt_rules_v1 *rules, const uint8_t *retired, const double *prices,
    const mt_position_v1 *previous_positions, const mt_account_v1 *previous_accounts,
    double cost_rate, double participation, int64_t previous_close, int64_t open_at,
    int64_t close_at, mt_position_v1 *next_positions, mt_account_v1 *next_accounts,
    mt_trade_v1 *trades, char *error, std::size_t error_capacity) {
    // Una sola ejecución por sesión, posterior al cierre de decisión, sostiene T+1: lo comprado
    // en esta apertura solo puede venderse en otra apertura posterior al siguiente cierre.
    if (asset_count == 0 || asset_count > max_assets || account_count == 0 ||
        (AccountCapacity != 0 ? account_count > AccountCapacity
                              : account_count > max_dynamic_accounts) || currencies == nullptr || lots == nullptr ||
        retired == nullptr || prices == nullptr || previous_positions == nullptr ||
        previous_accounts == nullptr || next_positions == nullptr || next_accounts == nullptr ||
        trades == nullptr || previous_positions == next_positions ||
        previous_accounts == next_accounts || !nonnegative(cost_rate) ||
        cost_rate > maximum_cost_rate || !std::isfinite(participation) || participation <= 0 ||
        participation > 1 || open_at <= previous_close ||
        close_at <= open_at) {
        return failure(MT_SIM_INVALID_ARGUMENT,
                       "Dimensiones, tiempos o parámetros contables inválidos", error,
                       error_capacity);
    }
    const std::size_t pos_bytes = static_cast<std::size_t>(asset_count) * sizeof(mt_position_v1);
    const std::size_t acc_bytes = static_cast<std::size_t>(account_count) * sizeof(mt_account_v1);
    const std::size_t trd_bytes = static_cast<std::size_t>(asset_count) * sizeof(mt_trade_v1);
    const std::size_t ccy_bytes = static_cast<std::size_t>(asset_count) * sizeof(uint32_t);
    const std::size_t lot_bytes = static_cast<std::size_t>(asset_count) * sizeof(double);
    const std::size_t rul_bytes =
        rules == nullptr ? 0U : static_cast<std::size_t>(asset_count) * sizeof(mt_rules_v1);
    const std::size_t ret_bytes = static_cast<std::size_t>(asset_count) * sizeof(uint8_t);
    const std::size_t px_bytes =
        static_cast<std::size_t>(asset_count) * price_width * sizeof(double);
    auto out_overlaps_any = [&](const void *out_p, std::size_t out_b) noexcept {
        return spans_overlap(out_p, out_b, currencies, ccy_bytes) ||
               spans_overlap(out_p, out_b, lots, lot_bytes) ||
               spans_overlap(out_p, out_b, rules, rul_bytes) ||
               spans_overlap(out_p, out_b, retired, ret_bytes) ||
               spans_overlap(out_p, out_b, prices, px_bytes) ||
               spans_overlap(out_p, out_b, previous_positions, pos_bytes) ||
               spans_overlap(out_p, out_b, previous_accounts, acc_bytes);
    };
    if (out_overlaps_any(next_positions, pos_bytes) ||
        out_overlaps_any(next_accounts, acc_bytes) ||
        out_overlaps_any(trades, trd_bytes) ||
        spans_overlap(next_positions, pos_bytes, next_accounts, acc_bytes) ||
        spans_overlap(next_positions, pos_bytes, trades, trd_bytes) ||
        spans_overlap(next_accounts, acc_bytes, trades, trd_bytes)) {
        return failure(MT_SIM_INVALID_ARGUMENT,
                       "Los buffers de salida se solapan con entradas u otras salidas", error,
                       error_capacity);
    }
    const std::span currency_view{currencies, asset_count};
    const std::span lot_view{lots, asset_count};
    const auto rule_view = rules == nullptr ? std::span<const mt_rules_v1>{}
                                            : std::span{rules, asset_count};
    const std::span retired_view{retired, asset_count};
    const std::span quote_view{prices, static_cast<std::size_t>(asset_count) * price_width};
    const std::span origin_positions{previous_positions, asset_count};
    const std::span origin_accounts{previous_accounts, account_count};
    std::span positions{next_positions, asset_count};
    std::span accounts{next_accounts, account_count};
    std::span operations{trades, asset_count};
    if (!valid_rules(rule_view)) {
        return failure(MT_SIM_INVALID_ARGUMENT, "Las reglas de mercado no son válidas", error,
                       error_capacity);
    }
    if (!valid_positions(origin_positions, currency_view, lot_view, retired_view, account_count,
                         previous_close) ||
        !valid_accounts(origin_accounts) || !valid_prices(quote_view)) {
        return failure(MT_SIM_INVALID_STATE, "Precios o estado contable inválidos", error,
                       error_capacity);
    }
    std::copy(origin_positions.begin(), origin_positions.end(), positions.begin());
    std::copy(origin_accounts.begin(), origin_accounts.end(), accounts.begin());
    // Dynamic buffer sizing when account_count > max_accounts; zero-alloc stack path for <= 32.
    std::array<CashMovements, AccountCapacity> movement_stack{};
    std::array<AccurateSum, AccountCapacity> request_stack{};
    std::array<AccurateSum, AccountCapacity> costs_stack{};
    std::array<AccurateSum, AccountCapacity> turnover_stack{};
    std::vector<CashMovements> movement_heap;
    std::vector<AccurateSum> request_heap;
    std::vector<AccurateSum> costs_heap;
    std::vector<AccurateSum> turnover_heap;
    if constexpr (AccountCapacity == 0) {
        movement_heap.resize(account_count);
        request_heap.resize(account_count);
        costs_heap.resize(account_count);
        turnover_heap.resize(account_count);
    }
    const std::span<CashMovements> movements =
        AccountCapacity == 0 ? std::span{movement_heap} : std::span{movement_stack};
    const std::span<AccurateSum> requested =
        AccountCapacity == 0 ? std::span{request_heap} : std::span{request_stack};
    const std::span<AccurateSum> costs_sums =
        AccountCapacity == 0 ? std::span{costs_heap} : std::span{costs_stack};
    const std::span<AccurateSum> turnover_sums =
        AccountCapacity == 0 ? std::span{turnover_heap} : std::span{turnover_stack};
    for (std::size_t currency = 0; currency < accounts.size(); ++currency) {
        if (!movements[currency].add(accounts[currency].cash) ||
            !costs_sums[currency].add(accounts[currency].costs) ||
            !turnover_sums[currency].add(accounts[currency].turnover)) {
            return failure(MT_SIM_NUMERICAL_ERROR, "El efectivo no admite una suma finita", error,
                           error_capacity);
        }
    }
    // Las bandas se repiten entre activos y se leen una vez mientras no cambian.
    DecimalBand band{};
    for (std::size_t index = 0; index < positions.size(); ++index) {
        auto &position = positions[index];
        auto &trade = operations[index];
        trade = {0, unknown, 0, MT_ORDER_COMPLETE, 0};
        if (std::isnan(position.target)) {
            continue;
        }
        const double price = quote_view[index * price_width];
        if (std::isnan(price)) {
            trade.reason = MT_ORDER_MISSING_OPEN;
            continue;
        }
        if (std::isnan(position.capacity)) {
            trade.reason = MT_ORDER_UNKNOWN_LIQUIDITY;
            continue;
        }
        const double delta = position.target - position.quantity;
        const mt_rules_v1 *rule = rule_view.empty() ? nullptr : &rule_view[index];
        // Una referencia NaN o no positiva y una banda 0 no imponen límite, como en daily_limits.
        if (rule != nullptr && rule->band != 0 && rule->reference > 0) {
            int32_t reason = MT_ORDER_COMPLETE;
            if ((rule->band != band.value && !decimal_band(rule->band, band)) ||
                !limit_reason(price, delta, rule->reference, band, reason)) {
                return failure(MT_SIM_INVALID_ARGUMENT,
                               "La referencia o la banda no admiten un límite decimal exacto",
                               error, error_capacity);
            }
            if (reason != MT_ORDER_COMPLETE) {
                trade.reason = reason;
                continue;
            }
        }
        const double limit = std::min(std::abs(delta), position.capacity);
        const double lot = lot_view[index];
        const double quantity = std::floor(limit / lot) * lot;
        const auto currency = currency_view[index];
        if (!std::isfinite(quantity)) {
            return failure(MT_SIM_NUMERICAL_ERROR, "La cantidad no admite su lote", error,
                           error_capacity);
        }
        if (delta < 0) {
            // Solo se vende lo que ya se tenía al cierre de decisión.
            const double sold = rule == nullptr ? std::min(position.quantity, quantity)
                                                : sellable(limit, position.quantity, lot, *rule);
            const double rate = rule == nullptr ? cost_rate : cost_rate + rule->sell_tax;
            if (sold != 0 && !fill(position, accounts[currency], trade, movements[currency],
                                   costs_sums[currency], turnover_sums[currency],
                                   {.quantity = -sold, .price = price}, rate)) {
                return failure(MT_SIM_NUMERICAL_ERROR, "La venta excede el rango numérico", error,
                               error_capacity);
            }
        } else if (quantity != 0) {
            trade.quantity = quantity;
            trade.price = price;
            // El impuesto de compra se reserva al dimensionar, en el mismo orden que Python.
            const double reserved = rule == nullptr ? quantity * price * (1 + cost_rate)
                                                    : quantity * price *
                                                          (1 + cost_rate + rule->buy_tax);
            if (!requested[currency].add(reserved)) {
                return failure(MT_SIM_NUMERICAL_ERROR, "La compra excede el rango numérico", error,
                               error_capacity);
            }
        }
    }
    std::array<double, AccountCapacity> scale_stack{};
    std::vector<double> scale_heap;
    if constexpr (AccountCapacity == 0) {
        scale_heap.resize(account_count, 0.0);
    }
    const std::span<double> scales =
        AccountCapacity == 0 ? std::span{scale_heap} : std::span{scale_stack};
    for (std::size_t currency = 0; currency < accounts.size(); ++currency) {
        const double required = requested[currency].value();
        const double available = movements[currency].reconciled();
        if (!nonnegative(available)) {
            return failure(MT_SIM_NUMERICAL_ERROR, "Las ventas no conservan efectivo válido", error,
                           error_capacity);
        }
        scales[currency] = required != 0 ? std::min(1.0, available / required) : 0;
    }
    for (std::size_t index = 0; index < positions.size(); ++index) {
        auto &position = positions[index];
        auto &trade = operations[index];
        const auto currency = currency_view[index];
        if (trade.quantity > 0) {
            const mt_rules_v1 *rule = rule_view.empty() ? nullptr : &rule_view[index];
            double quantity =
                std::floor(trade.quantity * scales[currency] / lot_view[index]) * lot_view[index];
            if (rule != nullptr && quantity < rule->minimum_order) {
                quantity = 0;
            }
            const double price = trade.price;
            const double rate = rule == nullptr ? cost_rate : cost_rate + rule->buy_tax;
            trade.quantity = 0;
            trade.price = unknown;
            if (quantity != 0 && !fill(position, accounts[currency], trade, movements[currency],
                                       costs_sums[currency], turnover_sums[currency],
                                       {.quantity = quantity, .price = price}, rate)) {
                return failure(MT_SIM_NUMERICAL_ERROR, "Las compras no conservan importes finitos",
                               error, error_capacity);
            }
        }
        if (!std::isnan(position.target)) {
            if (std::abs(position.target - position.quantity) < quantity_tolerance) {
                position.target = unknown;
                position.capacity = unknown;
                position.decision_at = 0;
                trade.reason = MT_ORDER_COMPLETE;
            } else {
                if (trade.reason == MT_ORDER_COMPLETE) {
                    trade.reason = MT_ORDER_RESTRICTED;
                }
                position.capacity = quote_view[index * price_width + volume_column] * participation;
            }
        }
    }
    std::array<AccurateSum, AccountCapacity> invested_stack{};
    std::array<uint8_t, AccountCapacity> unvalued_stack{};
    std::vector<AccurateSum> invested_heap;
    std::vector<uint8_t> unvalued_heap;
    if constexpr (AccountCapacity == 0) {
        invested_heap.resize(account_count);
        unvalued_heap.resize(account_count, 0U);
    }
    const std::span<AccurateSum> invested =
        AccountCapacity == 0 ? std::span{invested_heap} : std::span{invested_stack};
    const std::span<uint8_t> unvalued =
        AccountCapacity == 0 ? std::span{unvalued_heap} : std::span{unvalued_stack};
    for (std::size_t index = 0; index < positions.size(); ++index) {
        if (positions[index].quantity == 0) {
            continue;
        }
        const auto currency = currency_view[index];
        const double close = quote_view[index * price_width + close_column];
        if (std::isnan(close)) {
            unvalued[currency] = 1U;
        } else if (!invested[currency].add(positions[index].quantity * close)) {
            return failure(MT_SIM_NUMERICAL_ERROR, "La valoración excede el rango numérico", error,
                           error_capacity);
        }
    }
    for (std::size_t currency = 0; currency < accounts.size(); ++currency) {
        auto &account = accounts[currency];
        account.cash = movements[currency].reconciled();
        account.nav = unvalued[currency] != 0U
                          ? unknown
                          : account.cash + invested[currency].value() + account.receivable;
    }
    if (!valid_accounts(accounts)) {
        return failure(MT_SIM_NUMERICAL_ERROR, "La ejecución deja una cuenta fuera de rango", error,
                       error_capacity);
    }
    return failure(MT_SIM_OK, {}, error, error_capacity);
}

int step(uint32_t asset_count, uint32_t account_count, const uint32_t *currencies,
         const double *lots, const mt_rules_v1 *rules, const uint8_t *retired, const double *prices,
         const mt_position_v1 *previous_positions, const mt_account_v1 *previous_accounts,
         double cost_rate, double participation, int64_t previous_close, int64_t open_at,
         int64_t close_at, mt_position_v1 *next_positions, mt_account_v1 *next_accounts,
         mt_trade_v1 *trades, char *error, std::size_t error_capacity) {
    // La cartera habitual tiene una moneda. Evitar inicializar parciales de 31 cuentas ajenas.
    if (account_count == 1) {
        return step_accounts<1>(asset_count, account_count, currencies, lots, rules, retired,
            prices, previous_positions, previous_accounts, cost_rate, participation,
            previous_close, open_at, close_at, next_positions, next_accounts, trades, error,
            error_capacity);
    }
    if (account_count <= max_accounts) {
        return step_accounts<max_accounts>(asset_count, account_count, currencies, lots, rules,
            retired, prices, previous_positions, previous_accounts, cost_rate, participation,
            previous_close, open_at, close_at, next_positions, next_accounts, trades, error,
            error_capacity);
    }
    try {
        return step_accounts<0>(asset_count, account_count, currencies, lots, rules,
            retired, prices, previous_positions, previous_accounts, cost_rate, participation,
            previous_close, open_at, close_at, next_positions, next_accounts, trades, error,
            error_capacity);
    } catch (const std::bad_alloc &) {
        return failure(MT_SIM_NUMERICAL_ERROR, "Sin memoria para cuentas dinámicas", error,
                       error_capacity);
    } catch (...) {
        return failure(MT_SIM_INVALID_STATE, "Error interno en simulación", error, error_capacity);
    }
}
} // namespace

extern "C" int mt_simulation_step_v1(
    uint32_t asset_count, uint32_t account_count, const uint32_t *currencies, const double *lots,
    const uint8_t *retired, const double *prices, const mt_position_v1 *previous_positions,
    const mt_account_v1 *previous_accounts, double cost_rate, double participation,
    int64_t previous_close, int64_t open_at, int64_t close_at, mt_position_v1 *next_positions,
    mt_account_v1 *next_accounts, mt_trade_v1 *trades, char *error, std::size_t error_capacity) {
    return step(asset_count, account_count, currencies, lots, nullptr, retired, prices,
                previous_positions, previous_accounts, cost_rate, participation, previous_close,
                open_at, close_at, next_positions, next_accounts, trades, error, error_capacity);
}

extern "C" int mt_simulation_step_v2(
    uint32_t asset_count, uint32_t account_count, const uint32_t *currencies, const double *lots,
    const mt_rules_v1 *rules, const uint8_t *retired, const double *prices,
    const mt_position_v1 *previous_positions, const mt_account_v1 *previous_accounts,
    double cost_rate, double participation, int64_t previous_close, int64_t open_at,
    int64_t close_at, mt_position_v1 *next_positions, mt_account_v1 *next_accounts,
    mt_trade_v1 *trades, char *error, std::size_t error_capacity) {
    return step(asset_count, account_count, currencies, lots, rules, retired, prices,
                previous_positions, previous_accounts, cost_rate, participation, previous_close,
                open_at, close_at, next_positions, next_accounts, trades, error, error_capacity);
}

extern "C" int mt_simulation_observation_v1(uint32_t asset_count, const double *prices,
                                            const double *previous_prices, const double *scores,
                                            const uint8_t *retired, const mt_position_v1 *positions,
                                            double nav, double cash, double score_scale,
                                            float *observation, char *error,
                                            std::size_t error_capacity) {
    if (asset_count == 0 || asset_count > max_assets || prices == nullptr ||
        previous_prices == nullptr || scores == nullptr || retired == nullptr ||
        positions == nullptr || observation == nullptr || !std::isfinite(score_scale) ||
        score_scale <= 0 || !nonnegative(cash) || !std::isfinite(nav) || nav <= 0.0) {
        return failure(MT_SIM_INVALID_ARGUMENT, "Observación financiera inválida", error,
                       error_capacity);
    }
    const auto quote_count = static_cast<std::size_t>(asset_count) * price_width;
    const auto out_count = static_cast<std::size_t>(asset_count) * observation_width + 2;
    const std::size_t out_bytes = out_count * sizeof(float);
    if (spans_overlap(observation, out_bytes, prices, quote_count * sizeof(double)) ||
        spans_overlap(observation, out_bytes, previous_prices, quote_count * sizeof(double)) ||
        spans_overlap(observation, out_bytes, scores,
                      static_cast<std::size_t>(asset_count) * sizeof(double)) ||
        spans_overlap(observation, out_bytes, retired,
                      static_cast<std::size_t>(asset_count) * sizeof(uint8_t)) ||
        spans_overlap(observation, out_bytes, positions,
                      static_cast<std::size_t>(asset_count) * sizeof(mt_position_v1))) {
        return failure(MT_SIM_INVALID_ARGUMENT, "El buffer de observación se solapa con entradas",
                       error, error_capacity);
    }
    const std::span current{prices, quote_count};
    const std::span previous{previous_prices, quote_count};
    const std::span signals{scores, asset_count};
    const std::span excluded{retired, asset_count};
    const std::span holdings{positions, asset_count};
    const std::span output{observation, out_count};
    if (!valid_prices(current) || !valid_prices(previous)) {
        return failure(MT_SIM_INVALID_STATE, "La observación contiene precios inválidos", error,
                       error_capacity);
    }
    for (std::size_t index = 0; index < holdings.size(); ++index) {
        const auto &held = holdings[index];
        if (!nonnegative(held.quantity) ||
            (!std::isnan(held.target) && !nonnegative(held.target)) ||
            !std::isfinite(signals[index]) || excluded[index] > 1) {
            return failure(MT_SIM_INVALID_STATE,
                           "La observación contiene posiciones o señales inválidas", error,
                           error_capacity);
        }
    }
    AccurateSum invested_sum{};
    bool invested_overflow = false;
    for (std::size_t index = 0; index < holdings.size(); ++index) {
        const auto &held = holdings[index];
        const double close = current[index * price_width + close_column];
        const double before = previous[index * price_width + close_column];
        const double volume = current[index * price_width + volume_column];
        const bool known = !std::isnan(close);
        const double weight = known ? safe_mul_div(held.quantity, close, nav) : 0.0;
        if (!invested_overflow && !invested_sum.add(weight)) {
            invested_overflow = true;
        }
        const auto offset = index * observation_width;
        output[offset] = clipped(signals[index] / score_scale);
        output[offset + 1] = clipped(weight);
        output[offset + 2] =
            clipped(known && !std::isnan(before) ? safe_rel_change(close, before) : 0.0);
        output[offset + 3] =
            clipped(std::isnan(volume) ? 0.0 : std::log1p(volume) / volume_log_scale);
        output[offset + 4] = clipped(
            known && !std::isnan(held.target)
                ? safe_mul_div(held.target - held.quantity, close, nav)
                : 0.0);
        output[offset + presence_column] = (known && excluded[index] == 0) ? 1.0f : 0.0f;
    }
    const auto offset = static_cast<std::size_t>(asset_count) * observation_width;
    const double cash_fraction = cash / nav;
    const double invested =
        invested_overflow ? std::numeric_limits<double>::infinity() : invested_sum.value();
    output[offset] = clipped(cash_fraction);
    output[offset + 1] = clipped(std::max(0.0, (1.0 - cash_fraction) - invested));
    return failure(MT_SIM_OK, {}, error, error_capacity);
}
