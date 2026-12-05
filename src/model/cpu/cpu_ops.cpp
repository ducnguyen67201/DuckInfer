#include "model/cpu/cpu_ops.hpp"

#include "model/safetensors.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace duckinfer::model::cpu {

std::size_t matrix_size(std::size_t rows, std::size_t columns) {
    if (columns == 0 || rows > std::numeric_limits<std::size_t>::max() / columns) {
        throw std::invalid_argument("CPU tensor dimensions overflow");
    }
    return rows * columns;
}

std::vector<float> read_floats(const TensorView & tensor) {
    std::size_t elements = 1;
    for (const auto dimension : tensor.shape) {
        elements = matrix_size(elements, dimension);
    }
    const auto element_bytes = tensor_element_size(tensor.dtype);
    if (tensor.bytes.size() != matrix_size(elements, element_bytes)) {
        throw std::runtime_error("Unexpected byte count for tensor '" + tensor.name + "'");
    }

    std::vector<float> values(elements);
    for (std::size_t index = 0; index < elements; ++index) {
        values[index] = tensor_value(tensor, index);
    }
    return values;
}

float dot_product(std::span<const float> a, std::span<const float> b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0F);
}

std::vector<float> rms_norm(std::span<const float> input, std::span<const float> weights, float epsilon) {
    const auto         width          = weights.size();
    const auto         width_as_float = static_cast<float>(width);
    std::vector<float> normalized(input.size());

    for (std::size_t offset = 0; offset < input.size(); offset += width) {
        const auto row         = input.subspan(offset, width);
        const auto mean_square = dot_product(row, row) / width_as_float;
        const auto inverse_rms = 1.0F / std::sqrt(mean_square + epsilon);
        for (std::size_t feature = 0; feature < width; ++feature) {
            normalized[offset + feature] = (row[feature] * inverse_rms) * weights[feature];
        }
    }
    return normalized;
}

std::vector<float> project(std::span<const float> input, std::size_t input_width, const Projection & projection) {
    const auto         token_count  = input.size() / input_width;
    const auto         output_width = projection.weights.size() / input_width;
    std::vector<float> output(matrix_size(token_count, output_width));

    for (std::size_t token = 0; token < token_count; ++token) {
        const auto row = input.subspan(token * input_width, input_width);
        for (std::size_t feature = 0; feature < output_width; ++feature) {
            const auto weight_row = projection.weights.subspan(feature * input_width, input_width);
            const auto projected  = dot_product(row, weight_row);
            output[(token * output_width) + feature] =
                projection.bias.empty() ? projected : projected + projection.bias[feature];
        }
    }
    return output;
}

}  // namespace duckinfer::model::cpu
