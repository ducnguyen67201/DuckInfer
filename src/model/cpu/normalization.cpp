#include "model/cpu/normalization.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/safetensors.hpp"

#include <cmath>
#include <cstddef>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace duckinfer::model::cpu {

Normalization::Normalization(
    Kernel             kernel,
    float              epsilon,
    std::vector<float> scale,
    std::vector<float> bias
) :
    kernel_(kernel),
    epsilon_(epsilon),
    scale_(std::move(scale)),
    bias_(std::move(bias)) {}

std::vector<float> Normalization::apply(std::span<const float> input) const {
    if (scale_.empty() || input.size() % scale_.size() != 0) {
        throw std::invalid_argument("Normalization input width must match the scale tensor");
    }
    return kernel_(input, *this);
}

std::vector<float>
Normalization::rms_norm(std::span<const float> input, const Normalization & norm) {
    const auto         width          = norm.scale_.size();
    const auto         width_as_float = static_cast<float>(width);
    std::vector<float> normalized(input.size());

    for (std::size_t offset = 0; offset < input.size(); offset += width) {
        const auto row         = input.subspan(offset, width);
        const auto mean_square = dot_product(row, row) / width_as_float;
        const auto inverse_rms = 1.0F / std::sqrt(mean_square + norm.epsilon_);
        for (std::size_t feature = 0; feature < width; ++feature) {
            normalized[offset + feature] = (row[feature] * inverse_rms) * norm.scale_[feature];
        }
    }
    return normalized;
}

std::vector<float>
Normalization::layer_norm(std::span<const float> input, const Normalization & norm) {
    const auto         width           = norm.scale_.size();
    const auto         width_as_double = static_cast<double>(width);
    std::vector<float> normalized(input.size());

    for (std::size_t offset = 0; offset < input.size(); offset += width) {
        const auto row        = input.subspan(offset, width);
        const auto mean       = std::accumulate(row.begin(), row.end(), 0.0) / width_as_double;
        double     square_sum = 0.0;
        for (const auto value : row) {
            const auto centered = static_cast<double>(value) - mean;
            square_sum += centered * centered;
        }
        const auto inverse_stddev = 1.0 / std::sqrt((square_sum / width_as_double) + norm.epsilon_);
        for (std::size_t feature = 0; feature < width; ++feature) {
            const auto centered = static_cast<double>(row[feature]) - mean;
            const auto value =
                (centered * inverse_stddev) * norm.scale_[feature] + norm.bias_[feature];
            normalized[offset + feature] = static_cast<float>(value);
        }
    }
    return normalized;
}

Normalization build_norm(NormConfig config, const TensorView & scale, const TensorView * bias) {
    if (!is_positive_float(config.epsilon)) {
        throw std::invalid_argument("Normalization epsilon must be a positive finite float");
    }
    if (scale.shape.size() != 1 || scale.shape.front() == 0) {
        throw std::invalid_argument("Normalization scale must be a nonempty vector");
    }
    const auto epsilon = static_cast<float>(config.epsilon);

    switch (config.kind) {
        case NormKind::RmsNorm:
            if (bias != nullptr) {
                throw std::invalid_argument("RMSNorm does not take a bias tensor");
            }
            return { Normalization::rms_norm, epsilon, read_floats(scale), {} };
        case NormKind::LayerNorm:
            if (bias != nullptr && bias->shape != scale.shape) {
                throw std::invalid_argument("LayerNorm bias shape must match its scale shape");
            }
            return { Normalization::layer_norm,
                     epsilon,
                     read_floats(scale),
                     bias == nullptr ? std::vector<float>(scale.shape.front(), 0.0F) :
                                       read_floats(*bias) };
    }
    throw std::invalid_argument("Unsupported CPU normalization kind");
}

}  // namespace duckinfer::model::cpu
