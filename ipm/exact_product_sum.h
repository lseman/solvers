#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

namespace ipm_presolve::detail {
// Exact zero and sign tests for sums of binary64 products. Two unsigned accumulators
// use quantum 2^-2148; 4352 bits cover double products plus int32 term counts.
// No floating arithmetic or external multiprecision dependency is required.
class ExactProductSum {
  public:
    void add_product(double a, double b) {
        static_assert(sizeof(double) == 8 && std::numeric_limits< double >::is_iec559 &&
                      std::numeric_limits< double >::digits == 53);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            valid_ = false;
            return;
        }
        const auto left = decode(a), right = decode(b);
        if (left.mantissa == 0 || right.mantissa == 0)
            return;
        const uint32_t x[2] = {static_cast< uint32_t >(left.mantissa),
                               static_cast< uint32_t >(left.mantissa >> 32)};
        const uint32_t y[2] = {static_cast< uint32_t >(right.mantissa),
                               static_cast< uint32_t >(right.mantissa >> 32)};
        uint32_t product[4] = {};
        for (int i = 0; i < 2; ++i) {
            uint64_t carry = 0;
            for (int j = 0; j < 2; ++j) {
                const uint64_t value = uint64_t(x[i]) * y[j] + product[i + j] + carry;
                product[i + j] = static_cast< uint32_t >(value);
                carry = value >> 32;
            }
            product[i + 2] = static_cast< uint32_t >(carry);
        }
        const int shift = left.exponent + right.exponent + 2148;
        auto& digits = left.negative != right.negative ? negative_ : positive_;
        for (int i = 0; i < 4; ++i)
            add_limb(digits, shift / 32 + i, uint64_t(product[i]) << (shift % 32));
    }
    bool is_zero() const {
        return valid_ && positive_ == negative_;
    }
    // Compare the exact sum with zero; invalid input never yields a sign.
    std::optional< int > sign() const {
        if (!valid_)
            return std::nullopt;
        for (int i = static_cast< int >(positive_.size()) - 1; i >= 0; --i) {
            if (positive_[i] > negative_[i])
                return 1;
            if (positive_[i] < negative_[i])
                return -1;
        }
        return 0;
    }

    // Round the exact sum once to binary64, nearest with ties to even.
    // Integer guard/sticky bits avoid dependence on long-double precision
    // and on intermediate floating overflow, underflow, or cancellation.
    double rounded(int exponent_adjust = 0) const {
        // Used to divide an exact bound shift by a binary64 power of two,
        // without first overflowing or underflowing an intermediate double.
        if (exponent_adjust < -1024 || exponent_adjust > 1074)
            return std::numeric_limits< double >::quiet_NaN();
        const auto comparison = sign();
        if (!comparison)
            return std::numeric_limits< double >::quiet_NaN();
        if (*comparison == 0)
            return 0.;
        const bool negative = *comparison < 0;
        const auto& larger = negative ? negative_ : positive_;
        const auto& smaller = negative ? positive_ : negative_;
        std::array< uint32_t, 136 > magnitude{};
        uint64_t borrow = 0;
        for (int i = 0; i < static_cast< int >(magnitude.size()); ++i) {
            const uint64_t subtract = uint64_t(smaller[i]) + borrow;
            magnitude[i] = static_cast< uint32_t >(uint64_t(larger[i]) - subtract);
            borrow = uint64_t(larger[i]) < subtract;
        }
        int highest = -1;
        for (int i = static_cast< int >(magnitude.size()) - 1; i >= 0; --i)
            if (magnitude[i]) {
                highest = 32 * i + 31 - std::countl_zero(magnitude[i]);
                break;
            }
        const uint64_t sign_bit = negative ? uint64_t(1) << 63 : 0;
        if (highest >= 3172 - exponent_adjust) // Scaled magnitude is at least 2^1024.
            return std::bit_cast< double >(sign_bit | (uint64_t(2047) << 52));
        // Normal numbers retain 53 bits; subnormals use quantum 2^-1074.
        int shift = std::max(1074 - exponent_adjust, highest - 52);
        auto bit = [&](int index) { return (magnitude[index / 32] >> (index % 32)) & 1u; };
        uint64_t significand = 0;
        for (int i = 0; i < 53; ++i)
            significand |= uint64_t(bit(shift + i)) << i;
        if (shift > 0) {
            bool sticky = false;
            const int guard_index = shift - 1;
            for (int i = 0; i < guard_index / 32; ++i)
                sticky |= magnitude[i] != 0;
            const uint32_t mask = (uint32_t(1) << (guard_index % 32)) - 1;
            sticky |= (magnitude[guard_index / 32] & mask) != 0;
            if (bit(guard_index) && (sticky || (significand & 1)))
                ++significand;
        }
        if (significand == (uint64_t(1) << 53)) {
            significand >>= 1;
            ++shift;
        }
        uint64_t result = significand; // Subnormal, including signed underflow to zero.
        if (significand >= (uint64_t(1) << 52)) {
            const int exponent = shift - 2148 + exponent_adjust + 52;
            if (exponent > 1023)
                result = uint64_t(2047) << 52;
            else
                result = (uint64_t(exponent + 1023) << 52) | (significand - (uint64_t(1) << 52));
        }
        return std::bit_cast< double >(sign_bit | result);
    }

  private:
    struct Binary {
        uint64_t mantissa;
        int exponent;
        bool negative;
    };
    static Binary decode(double value) {
        const uint64_t bits = std::bit_cast< uint64_t >(value);
        const int exponent = static_cast< int >((bits >> 52) & 2047);
        const uint64_t fraction = bits & ((uint64_t(1) << 52) - 1);
        return {exponent ? fraction | (uint64_t(1) << 52) : fraction,
                exponent ? exponent - 1023 - 52 : -1074, (bits >> 63) != 0};
    }
    void add_limb(std::array< uint32_t, 136 >& digits, int index, uint64_t value) {
        while (value != 0) {
            if (index < 0 || index >= static_cast< int >(digits.size())) {
                valid_ = false;
                return;
            }
            value += digits[index];
            digits[index] = static_cast< uint32_t >(value);
            value >>= 32;
            ++index;
        }
    }
    std::array< uint32_t, 136 > positive_{}, negative_{};
    bool valid_ = true;
};
} // namespace ipm_presolve::detail
