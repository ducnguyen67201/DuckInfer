#pragma once
#include "model/cpu/cpu_ops.hpp"
#include "model/weight_format.hpp"

#include <cstdint>

namespace duckinfer::model::cpu {

class WeightMatrix {
  public:
    WeightMatrix(const TensorView & tensor, WeightFormat format);
    std::vector<float> multiply(std::span<const float> input, std::span<const float> bias = {})
        const;
    void read_row(std::size_t row, std::span<float> output) const;

    std::size_t storage_bytes() const {
        return packed_.size() + sizeof(float) * (dense_.size() + scales_.size());
    }

  private:
    template <bool FourBit> float dot(std::span<const float> input, std::size_t row) const;
    WeightFormat                  format_;
    std::size_t                   rows_, width_, stride_, group_size_, groups_;
    std::vector<float>            dense_, scales_;
    std::vector<std::uint8_t>     packed_;
};
}  // namespace duckinfer::model::cpu
