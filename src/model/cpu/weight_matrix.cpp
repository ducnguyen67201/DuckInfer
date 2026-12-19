#include "model/cpu/weight_matrix.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/mixed_projection.hpp"
#include "model/cpu/packed_dot.hpp"
#include "model/cpu/projection_float.hpp"
#include "model/cpu/weight_quantization.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace duckinfer::model::cpu {
namespace {
void validate_matrix(const TensorView & tensor) {
    if (tensor.shape.size() != 2 || !tensor.shape[0] || !tensor.shape[1]) {
        throw std::invalid_argument("Expected nonempty weight matrix");
    }
    const auto count = matrix_size(tensor.shape[0], tensor.shape[1]);
    if (tensor.bytes.size() != matrix_size(count, tensor_element_size(tensor.dtype))) {
        throw std::invalid_argument("Wrong weight size for " + tensor.name);
    }
}
}  // namespace

WeightMatrix::WeightMatrix(const TensorView & tensor, WeightFormat format) : format_(format) {
    validate_matrix(tensor);
    rows_  = tensor.shape[0];
    width_ = tensor.shape[1];
    switch (format) {
        case WeightFormat::Fp32:
            dense_ = read_floats(tensor);
            return;
        case WeightFormat::Fp64:
            fp64_weights_.resize(rows_ * width_);
            for (std::size_t i = 0; i < fp64_weights_.size(); ++i) {
                fp64_weights_[i] = tensor_value(tensor, i);
                if (!std::isfinite(fp64_weights_[i])) {
                    throw std::invalid_argument("Nonfinite FP64 weight");
                }
            }
            return;
        case WeightFormat::Fp16:
        case WeightFormat::Bf16:
            {
                const auto encode = format == WeightFormat::Fp16 ? encode_fp16 : encode_bf16;
                weights_16bit_.resize(rows_ * width_);
                for (std::size_t i = 0; i < weights_16bit_.size(); ++i) {
                    weights_16bit_[i] = encode(tensor_value(tensor, i));
                }
                return;
            }
        case WeightFormat::Fp8:
            load_packed(tensor, { width_, width_, width_ }, quantize_fp8_row);
            return;
        case WeightFormat::W8A16:
        case WeightFormat::W8A8:
        case WeightFormat::Int8:
            load_packed(
                tensor,
                { .group_size = width_, .group_bytes = width_, .row_stride_bytes = width_ },
                quantize_int8_row
            );
            return;
        case WeightFormat::W4A16:
        case WeightFormat::W4A8:
        case WeightFormat::Int4:
            load_packed(
                tensor,
                { .group_size       = INT4_GROUP_SIZE,
                  .group_bytes      = int4_bytes(INT4_GROUP_SIZE),
                  .row_stride_bytes = int4_bytes(width_) },
                quantize_int4_group
            );
            return;
    }
    throw std::invalid_argument("Unsupported CPU weight format");
}

void WeightMatrix::load_packed(
    const TensorView & tensor,
    PackedLayout       layout,
    QuantizeGroup      quantize
) {
    layout_               = layout;
    const auto group_size = layout.group_size;
    groups_per_row_       = 1 + (width_ - 1) / group_size;
    packed_.resize(rows_ * layout_.row_stride_bytes);
    scales_.resize(rows_ * groups_per_row_);
    std::vector<float> scratch(group_size);
    for (std::size_t row = 0; row < rows_; ++row) {
        auto remaining =
            std::span(packed_).subspan(row * layout_.row_stride_bytes, layout_.row_stride_bytes);
        for (std::size_t group = 0; group < groups_per_row_; ++group) {
            const auto start   = group * group_size;
            const auto count   = std::min(group_size, width_ - start);
            auto       weights = std::span(scratch).first(count);
            for (std::size_t column = 0; column < count; ++column) {
                weights[column] = tensor_value(tensor, row * width_ + start + column);
            }
            const auto bytes                       = std::min(layout.group_bytes, remaining.size());
            scales_[row * groups_per_row_ + group] = quantize(weights, remaining.first(bytes));
            remaining                              = remaining.subspan(bytes);
        }
    }
}

void WeightMatrix::read_row(std::size_t row, std::span<float> output) const {
    if (row >= rows_ || output.size() != width_) {
        throw std::invalid_argument("Bad embedding row");
    }
    if (format_ == WeightFormat::Fp32) {
        std::copy_n(dense_.data() + row * width_, width_, output.begin());
        return;
    }
    if (format_ == WeightFormat::Fp64) {
        std::copy_n(fp64_weights_.data() + row * width_, width_, output.begin());
        return;
    }
    if (format_ == WeightFormat::Fp16 || format_ == WeightFormat::Bf16) {
        const auto decode = format_ == WeightFormat::Fp16 ? decode_fp16 : decode_bf16;
        std::ranges::transform(
            std::span(weights_16bit_).subspan(row * width_, width_),
            output.begin(),
            decode
        );
        return;
    }
    const auto * data   = packed_.data() + row * layout_.row_stride_bytes;
    const auto * scales = scales_.data() + row * groups_per_row_;
    if (format_ == WeightFormat::Fp8) {
        for (std::size_t i = 0; i < width_; ++i) {
            output[i] = FP8_VALUES[data[i]] * scales[0];
        }
        return;
    }
    if (format_ == WeightFormat::Int8 || format_ == WeightFormat::W8A8 ||
        format_ == WeightFormat::W8A16) {
        for (std::size_t column = 0; column < width_; ++column) {
            output[column] = unpack_int8(data, column) * scales[0];
        }
        return;
    }
    for (std::size_t column = 0; column < width_; ++column) {
        output[column] = unpack_int4(data, column) * scales[column / INT4_GROUP_SIZE];
    }
}

void WeightMatrix::project_token(
    std::span<const float> activation,
    std::span<const float> bias,
    std::span<float>       output
) const {
    if (format_ == WeightFormat::Fp64) {
        return project_double(fp64_weights_, activation, bias, output);
    }
    if (format_ == WeightFormat::Fp16 || format_ == WeightFormat::Bf16) {
        project_half(format_, weights_16bit_, activation, output);
    } else {
        const PackedRows rows{ packed_,
                               scales_,
                               layout_.row_stride_bytes,
                               groups_per_row_,
                               layout_.group_size,
                               layout_.group_bytes };
        project_mixed(format_, rows, activation, output);
    }
    for (std::size_t row = 0; row < bias.size(); ++row) {
        output[row] += bias[row];
    }
}

std::vector<float> WeightMatrix::multiply(std::span<const float> input, std::span<const float> bias)
    const {
    if (input.empty() || input.size() % width_ || (!bias.empty() && bias.size() != rows_)) {
        throw std::invalid_argument("Invalid projection dimensions");
    }
    if (format_ == WeightFormat::Fp32) {
        return project(input, width_, { .weights = dense_, .bias = bias });
    }

    const auto         token_count = input.size() / width_;
    std::vector<float> result(matrix_size(token_count, rows_));
    if (format_ != WeightFormat::Int8 && format_ != WeightFormat::Int4) {
        for (std::size_t token = 0; token < token_count; ++token) {
            const auto activation = input.subspan(token * width_, width_);
            auto       output     = std::span(result).subspan(token * rows_, rows_);
            project_token(activation, bias, output);
        }
        return result;
    }
    const auto dot = format_ == WeightFormat::Int4 ? dot_int4_fp32 : dot_int8_fp32;
    for (std::size_t row = 0; row < rows_; ++row) {
        const auto * weights = packed_.data() + row * layout_.row_stride_bytes;
        const auto * scales  = scales_.data() + row * groups_per_row_;
        for (std::size_t token = 0; token < token_count; ++token) {
            const auto  activation      = input.subspan(token * width_, width_);
            const float value           = dot(activation, weights, scales);
            result[token * rows_ + row] = value + (bias.empty() ? 0 : bias[row]);
        }
    }
    return result;
}
}  // namespace duckinfer::model::cpu
