#include "model/cpu/weight_matrix.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__aarch64__) && defined(__ARM_NEON)
#    include <arm_neon.h>
#endif

namespace duckinfer::model::cpu {
namespace {
// Two's complement, low nibble first. Each row starts at a byte boundary.
template <bool FourBit> int unpack(const std::uint8_t * data, std::size_t col) {
    if constexpr (FourBit) {
        const int nibble = (data[col / 2] >> (4 * (col % 2))) & 15;
        return (nibble ^ 8) - 8;
    }
    return static_cast<std::int8_t>(data[col]);
}
}  // namespace

WeightMatrix::WeightMatrix(const TensorView & tensor, WeightFormat format) : format_(format) {
    if (tensor.shape.size() != 2 || !tensor.shape[0] || !tensor.shape[1]) {
        throw std::invalid_argument("Expected nonempty weight matrix");
    }
    rows_            = tensor.shape[0];
    width_           = tensor.shape[1];
    const auto count = matrix_size(rows_, width_);
    if (tensor.bytes.size() != matrix_size(count, tensor_element_size(tensor.dtype))) {
        throw std::invalid_argument("Wrong weight size for " + tensor.name);
    }
    const bool four = format == WeightFormat::Int4;
    stride_         = four ? width_ / 2 + width_ % 2 : width_;
    group_size_     = four ? 32 : width_;
    groups_         = 1 + (width_ - 1) / group_size_;
    if (format == WeightFormat::Fp32) {
        dense_ = read_floats(tensor);
        return;
    }
    if (!four && format != WeightFormat::Int8) {
        throw std::invalid_argument("Unsupported CPU weight format");
    }
    const int limit = four ? 7 : 127;
    packed_.resize(rows_ * stride_);
    scales_.resize(rows_ * groups_);
    // One group of scratch avoids allocating a floating copy of the checkpoint.
    std::vector<float> values(group_size_);
    for (std::size_t row = 0; row < rows_; ++row) {
        for (std::size_t g = 0; g < groups_; ++g) {
            const auto start = g * group_size_;
            const auto size  = std::min(group_size_, width_ - start);
            float      peak  = 0;
            for (std::size_t i = 0; i < size; ++i) {
                const float value = tensor_value(tensor, row * width_ + start + i);
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Nonfinite weight in " + tensor.name);
                }
                values[i] = value;
                peak      = std::max(peak, std::abs(value));
            }
            const float scale          = peak / limit;
            scales_[row * groups_ + g] = scale;
            for (std::size_t i = 0; i < size; ++i) {
                const int code =
                    scale == 0 ?
                        0 :
                        std::clamp(static_cast<int>(std::round(values[i] / scale)), -limit, limit);
                const auto col = start + i;
                if (four) {
                    packed_[row * stride_ + col / 2] |= (code & 15) << (4 * (col % 2));
                } else {
                    packed_[row * stride_ + col] = static_cast<std::uint8_t>(code);
                }
            }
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
    const auto * data = packed_.data() + row * stride_;
    for (std::size_t i = 0; i < width_; ++i) {
        const int value =
            format_ == WeightFormat::Int4 ? unpack<true>(data, i) : unpack<false>(data, i);
        output[i] = value * scales_[row * groups_ + i / group_size_];
    }
}

template <bool FourBit>
float WeightMatrix::dot(std::span<const float> input, std::size_t row) const {
    const auto * data = packed_.data() + row * stride_;
    float        sum  = 0;
    for (std::size_t g = 0; g < groups_; ++g) {
        const auto start   = g * group_size_;
        const auto end     = start + std::min(group_size_, width_ - start);
        float      partial = 0;
        auto       i       = start;
#if defined(__aarch64__) && defined(__ARM_NEON)
        // Sign-extend eight codes at a time, keeping the running sums in FP32 registers.
        float32x4_t low = vdupq_n_f32(0), high = vdupq_n_f32(0);
        for (; end - i >= 8; i += 8) {
            int8x8_t codes;
            if constexpr (FourBit) {
                // Load four bytes without reading past the last group.
                std::uint32_t word;
                std::memcpy(&word, data + i / 2, sizeof(word));
                const auto bytes = vreinterpret_s8_u32(vdup_n_u32(word));
                const auto even  = vshr_n_s8(vshl_n_s8(bytes, 4), 4);
                codes            = vzip1_s8(even, vshr_n_s8(bytes, 4));
            } else {
                codes = vreinterpret_s8_u8(vld1_u8(data + i));
            }
            const auto widened = vmovl_s8(codes);
            low                = vfmaq_f32(
                low,
                vld1q_f32(input.data() + i),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(widened)))
            );
            high = vfmaq_f32(
                high,
                vld1q_f32(input.data() + i + 4),
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(widened)))
            );
        }
        partial = vaddvq_f32(vaddq_f32(low, high));
#endif
        for (; i < end; ++i) {
            partial += input[i] * unpack<FourBit>(data, i);
        }
        sum += partial * scales_[row * groups_ + g];
    }
    return sum;
}

std::vector<float> WeightMatrix::multiply(std::span<const float> input, std::span<const float> bias)
    const {
    if (input.empty() || input.size() % width_ || (!bias.empty() && bias.size() != rows_)) {
        throw std::invalid_argument("Invalid projection dimensions");
    }
    if (format_ == WeightFormat::Fp32) {
        return project(input, width_, { .weights = dense_, .bias = bias });
    }
    const auto         tokens = input.size() / width_;
    std::vector<float> result(matrix_size(tokens, rows_));
    for (std::size_t row = 0; row < rows_; ++row) {
        for (std::size_t t = 0; t < tokens; ++t) {
            const auto x = input.subspan(t * width_, width_);
            const auto value =
                format_ == WeightFormat::Int4 ? dot<true>(x, row) : dot<false>(x, row);
            result[t * rows_ + row] = value + (bias.empty() ? 0 : bias[row]);
        }
    }
    return result;
}
}  // namespace duckinfer::model::cpu
