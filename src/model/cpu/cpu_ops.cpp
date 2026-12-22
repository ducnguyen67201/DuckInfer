#include "model/cpu/cpu_ops.hpp"

#include "model/safetensors.hpp"

#ifdef DUCKINFER_USE_ACCELERATE
#    if defined(__ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__) && \
        __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 130300
#        define ACCELERATE_NEW_LAPACK 1
#    endif
#    include <Accelerate/Accelerate.h>
#elif defined(DUCKINFER_USE_OPENBLAS)
#    include <cblas.h>
#endif

#include <algorithm>
#include <cstddef>
#include <functional>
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

std::vector<float>
project(std::span<const float> input, std::size_t input_width, const Projection & projection) {
    const auto         token_count  = input.size() / input_width;
    const auto         output_width = projection.weights.size() / input_width;
    std::vector<float> output(matrix_size(token_count, output_width));

#if defined(DUCKINFER_USE_ACCELERATE) || defined(DUCKINFER_USE_OPENBLAS)
    constexpr auto BLAS_DIMENSION_LIMIT = static_cast<std::size_t>(std::numeric_limits<int>::max());
    const bool     dimensions_fit_blas =
        std::max({ token_count, input_width, output_width }) <= BLAS_DIMENSION_LIMIT;
    if (token_count != 0 && dimensions_fit_blas) {
        const auto rows    = static_cast<int>(token_count);
        const auto inputs  = static_cast<int>(input_width);
        const auto outputs = static_cast<int>(output_width);

        // Weights are [output, input]. One token uses W * x, a batch uses X * W^T.
        if (rows == 1) {
            cblas_sgemv(
                CblasRowMajor,
                CblasNoTrans,
                outputs,
                inputs,
                1.0F,
                projection.weights.data(),
                inputs,
                input.data(),
                1,
                0.0F,
                output.data(),
                1
            );
        } else {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                rows,
                outputs,
                inputs,
                1.0F,
                input.data(),
                inputs,
                projection.weights.data(),
                inputs,
                0.0F,
                output.data(),
                outputs
            );
        }

        if (!projection.bias.empty()) {
            for (std::size_t token = 0; token < token_count; ++token) {
                auto row = std::span{ output }.subspan(token * output_width, output_width);
                std::ranges::transform(row, projection.bias, row.begin(), std::plus<>{});
            }
        }
        return output;
    }
#endif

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
