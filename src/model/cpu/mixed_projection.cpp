#include "model/cpu/mixed_projection.hpp"

#include "model/cpu/projection_float.hpp"
#include "model/cpu/weight_quantization.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace duckinfer::model::cpu {
namespace {

template <auto Encode, auto Decode>
void project_16bit(
    std::span<const std::uint16_t> weights,
    std::span<const float>         input,
    std::span<float>               output
) {
    std::vector<std::uint16_t> activations(input.size());
    std::ranges::transform(input, activations.begin(), Encode);
    for (float & value : output) {
        float sum = 0;
        for (std::size_t i = 0; i < input.size(); ++i) {
            sum += Decode(weights[i]) * Decode(activations[i]);
        }
        value   = sum;
        weights = weights.subspan(input.size());
    }
}

template <auto Unpack>
float dot_half(std::span<const std::uint16_t> input, const std::uint8_t * weights) {
    float sum = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        sum += decode_fp16(input[i]) * Unpack(weights, i);
    }
    return sum;
}

template <auto Unpack>
float dot_integer(std::span<const std::uint8_t> input, const std::uint8_t * weights) {
    // Split unusually wide rows before the worst-case signed sum can overflow.
    constexpr std::size_t MAX_TERMS = std::numeric_limits<std::int32_t>::max() / (127 * 127);
    float                 total     = 0;
    for (std::size_t start = 0; start < input.size(); start += MAX_TERMS) {
        const auto   end = std::min(input.size(), start + MAX_TERMS);
        std::int32_t sum = 0;
        for (auto i = start; i < end; ++i) {
            sum += unpack_int8(input.data(), i) * Unpack(weights, i);
        }
        total += static_cast<float>(sum);
    }
    return total;
}

float dot_fp8(std::span<const std::uint8_t> input, const std::uint8_t * weights) {
    float sum = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        sum += FP8_VALUES[input[i]] * FP8_VALUES[weights[i]];
    }
    return sum;
}

template <typename Activation, auto Dot>
void project_groups(
    PackedRows                  weights,
    std::span<const Activation> input,
    float                       input_scale,
    std::span<float>            output
) {
    for (std::size_t row = 0; row < output.size(); ++row) {
        const auto * data = weights.bytes.data() + row * weights.row_stride_bytes;
        float        sum  = 0;
        for (std::size_t group = 0; group < weights.groups_per_row; ++group) {
            const auto start = group * weights.group_size;
            const auto values =
                input.subspan(start, std::min(weights.group_size, input.size() - start));
            const auto partial = Dot(values, data + group * weights.group_bytes);
            sum += partial * weights.scales[row * weights.groups_per_row + group];
        }
        output[row] = sum * input_scale;
    }
}
}  // namespace

void project_double(
    std::span<const double> weights,
    std::span<const float>  input,
    std::span<const float>  bias,
    std::span<float>        output
) {
    const std::vector<double> activations(input.begin(), input.end());
    for (std::size_t row = 0; row < output.size(); ++row) {
        double sum = 0;
        for (std::size_t i = 0; i < input.size(); ++i) {
            sum += weights[i] * activations[i];
        }
        if (!bias.empty()) {
            sum += bias[row];
        }
        output[row] = static_cast<float>(sum);
        weights     = weights.subspan(input.size());
    }
}

void project_half(
    WeightFormat                   mode,
    std::span<const std::uint16_t> weights,
    std::span<const float>         input,
    std::span<float>               output
) {
    switch (mode) {
        case WeightFormat::Fp16:
            return project_16bit<encode_fp16, decode_fp16>(weights, input, output);
        case WeightFormat::Bf16:
            return project_16bit<encode_bf16, decode_bf16>(weights, input, output);
        default:
            throw std::invalid_argument("Expected FP16 or BF16");
    }
}

void project_mixed(
    WeightFormat           mode,
    PackedRows             weights,
    std::span<const float> input,
    std::span<float>       output
) {
    if (mode == WeightFormat::W8A16 || mode == WeightFormat::W4A16) {
        std::vector<std::uint16_t> activations(input.size());
        std::ranges::transform(input, activations.begin(), encode_fp16);
        if (mode == WeightFormat::W8A16) {
            return project_groups<std::uint16_t, dot_half<unpack_int8>>(
                weights,
                activations,
                1,
                output
            );
        }
        return project_groups<std::uint16_t, dot_half<unpack_int4>>(
            weights,
            activations,
            1,
            output
        );
    }

    std::vector<std::uint8_t> activations(input.size());
    if (mode == WeightFormat::Fp8) {
        const float scale = quantize_fp8_row(input, activations);
        return project_groups<std::uint8_t, dot_fp8>(weights, activations, scale, output);
    }

    const float scale = quantize_int8_row(input, activations);
    switch (mode) {
        case WeightFormat::W8A8:
            return project_groups<std::uint8_t, dot_integer<unpack_int8>>(
                weights,
                activations,
                scale,
                output
            );
        case WeightFormat::W4A8:
            return project_groups<std::uint8_t, dot_integer<unpack_int4>>(
                weights,
                activations,
                scale,
                output
            );
        default:
            throw std::invalid_argument("Expected a mixed projection mode");
    }
}
}  // namespace duckinfer::model::cpu
