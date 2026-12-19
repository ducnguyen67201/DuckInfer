#pragma once
#include <cstdint>
#include <span>

namespace duckinfer::model::cpu {

// The caller supplies a packed row matching the input width and one scale per group.
float dot_int8_fp32(std::span<const float> input, const std::uint8_t * row, const float * scales);
float dot_int4_fp32(std::span<const float> input, const std::uint8_t * row, const float * scales);
}  // namespace duckinfer::model::cpu
