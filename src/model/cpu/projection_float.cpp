#include "model/cpu/projection_float.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace duckinfer::model::cpu {
namespace {
std::uint32_t round_shift_even(std::uint32_t bits, unsigned shift) {
    const auto half = 1U << (shift - 1);
    const auto odd  = (bits >> shift) & 1U;
    return (bits + half - 1U + odd) >> shift;
}

// Round a positive finite float to a smaller binary format. Subnormals
// include the leading significand bit and use the minimum normal exponent.
std::uint32_t encode_magnitude(float magnitude, int bias, int fraction_bits) {
    const auto     bits     = std::bit_cast<std::uint32_t>(magnitude);
    const int      exponent = static_cast<int>(bits >> 23) - 127 + bias;
    const unsigned shift    = 23 - fraction_bits;
    const auto     fraction = bits & 0x7fffffU;
    if (exponent < -fraction_bits) {
        return 0;
    }
    if (exponent <= 0) {
        return round_shift_even(fraction | 0x800000U, shift + 1 - exponent);
    }
    return (exponent << fraction_bits) + round_shift_even(fraction, shift);
}
}  // namespace

std::uint16_t encode_fp16(float value) {
    if (!std::isfinite(value) || std::abs(value) >= 65520.F) {
        throw std::invalid_argument("Projection value outside finite FP16 range");
    }
    const auto sign = std::signbit(value) ? 0x8000U : 0U;
    return static_cast<std::uint16_t>(sign | encode_magnitude(std::abs(value), 15, 10));
}

std::uint16_t encode_bf16(float value) {
    if (!std::isfinite(value)) {
        throw std::invalid_argument("Nonfinite BF16 input");
    }
    const auto bits = round_shift_even(std::bit_cast<std::uint32_t>(value), 16);
    if ((bits & 0x7fff) == 0x7f80) {
        throw std::invalid_argument("BF16 overflow");
    }
    return static_cast<std::uint16_t>(bits);
}

const std::array<float, 256> FP8_VALUES = [] {
    std::array<float, 256> values{};
    for (int code = 0; code < 127; ++code) {
        const int exponent = code >> 3;
        const int fraction = code & 7;
        values[code]       = exponent == 0 ? std::ldexp(float(fraction), -9) :
                                             std::ldexp(float(8 + fraction), exponent - 10);
        values[code + 128] = -values[code];
    }
    values[127] = values[255] = std::numeric_limits<float>::quiet_NaN();
    return values;
}();

float quantize_fp8_row(std::span<const float> weights, std::span<std::uint8_t> bytes) {
    if (weights.empty() || weights.size() != bytes.size()) {
        throw std::invalid_argument("Invalid FP8 row size");
    }
    float peak = 0;
    for (float value : weights) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("Nonfinite FP8 input");
        }
        peak = std::max(peak, std::abs(value));
    }
    const float scale = peak / 448.F;
    for (std::size_t column = 0; column < weights.size(); ++column) {
        const auto  value     = weights[column];
        const float magnitude = scale == 0 ? 0 : std::min(448.F, std::abs(value) / scale);
        bytes[column]         = static_cast<std::uint8_t>(
            (std::signbit(value) ? 128 : 0) | encode_magnitude(magnitude, 7, 3)
        );
    }
    return scale;
}
}  // namespace duckinfer::model::cpu
