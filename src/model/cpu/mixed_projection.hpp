#pragma once

#include "model/weight_format.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace duckinfer::model::cpu {
struct PackedRows {
    std::span<const std::uint8_t> bytes;
    std::span<const float>        scales;
    std::size_t                   row_stride_bytes;
    std::size_t                   groups_per_row;
    std::size_t                   group_size;
    std::size_t                   group_bytes;
};

// Input and output are one token. Convert its activations once for all output rows.
void project_mixed(
    WeightFormat           mode,
    PackedRows             weights,
    std::span<const float> input,
    std::span<float>       output
);
void project_half(
    WeightFormat                   mode,
    std::span<const std::uint16_t> weights,
    std::span<const float>         input,
    std::span<float>               output
);
void project_double(
    std::span<const double> weights,
    std::span<const float>  input,
    std::span<const float>  bias,
    std::span<float>        output
);
}  // namespace duckinfer::model::cpu
