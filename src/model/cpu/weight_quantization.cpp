#include "model/cpu/weight_quantization.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace duckinfer::model::cpu {
namespace {

float symmetric_scale(std::span<const float> weights, int limit) {
    float max_abs_weight = 0;
    for (const float weight : weights) {
        if (!std::isfinite(weight)) {
            throw std::invalid_argument("Cannot quantize a nonfinite weight");
        }
        max_abs_weight = std::max(max_abs_weight, std::abs(weight));
    }
    return max_abs_weight / limit;
}

int quantize_value(float weight, float scale, int limit) {
    if (scale == 0) {
        return 0;
    }
    const int rounded = static_cast<int>(std::round(weight / scale));
    return std::clamp(rounded, -limit, limit);
}
}  // namespace

float quantize_int8_row(std::span<const float> weights, std::span<std::uint8_t> bytes) {
    if (weights.empty() || bytes.size() != weights.size()) {
        throw std::invalid_argument("Invalid INT8 row size");
    }
    constexpr int LIMIT = 127;
    const float   scale = symmetric_scale(weights, LIMIT);
    for (std::size_t column = 0; column < weights.size(); ++column) {
        bytes[column] = static_cast<std::uint8_t>(quantize_value(weights[column], scale, LIMIT));
    }
    return scale;
}

float quantize_int4_group(std::span<const float> weights, std::span<std::uint8_t> bytes) {
    if (weights.empty() || weights.size() > INT4_GROUP_SIZE ||
        bytes.size() != int4_bytes(weights.size())) {
        throw std::invalid_argument("Invalid INT4 group size");
    }
    constexpr int LIMIT = 7;
    const float   scale = symmetric_scale(weights, LIMIT);
    for (std::size_t column = 0; column < weights.size(); column += 2) {
        const int first = quantize_value(weights[column], scale, LIMIT);
        const int second =
            column + 1 < weights.size() ? quantize_value(weights[column + 1], scale, LIMIT) : 0;
        bytes[column / 2] = pack_int4(first, second);
    }
    return scale;
}
}  // namespace duckinfer::model::cpu
