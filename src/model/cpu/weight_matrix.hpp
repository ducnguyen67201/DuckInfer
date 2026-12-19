#pragma once
#include "model/safetensors.hpp"
#include "model/weight_format.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

class WeightMatrix {
  public:
    WeightMatrix(const TensorView & tensor, WeightFormat format);
    std::vector<float> multiply(std::span<const float> input, std::span<const float> bias = {})
        const;
    void read_row(std::size_t row, std::span<float> output) const;

    std::size_t storage_bytes() const {
        return weights_16bit_.size() * sizeof(std::uint16_t) +
               fp64_weights_.size() * sizeof(double) + packed_.size() +
               sizeof(float) * (dense_.size() + scales_.size());
    }

  private:
    struct PackedLayout {
        std::size_t group_size;
        std::size_t group_bytes;
        std::size_t row_stride_bytes;
    };

    using QuantizeGroup = float(std::span<const float>, std::span<std::uint8_t>);
    void load_packed(const TensorView & tensor, PackedLayout layout, QuantizeGroup quantize);
    void project_token(
        std::span<const float> activation,
        std::span<const float> bias,
        std::span<float>       output
    ) const;

    std::vector<std::uint16_t> weights_16bit_;
    std::vector<double>        fp64_weights_;
    WeightFormat               format_;
    std::size_t                rows_;
    std::size_t                width_;
    PackedLayout               layout_{};
    std::size_t                groups_per_row_ = 0;
    std::vector<float>         dense_;
    std::vector<float>         scales_;
    std::vector<std::uint8_t>  packed_;
};
}  // namespace duckinfer::model::cpu
