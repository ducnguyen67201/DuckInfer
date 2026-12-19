#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace duckinfer::model::cpu {

inline constexpr std::size_t INT4_GROUP_SIZE = 32;

constexpr std::size_t int4_bytes(std::size_t columns) {
    return columns / 2 + columns % 2;
}

// Signed two's complement. The first column occupies the low nibble.
constexpr std::uint8_t pack_int4(int first, int second) {
    return static_cast<std::uint8_t>((first & 0x0f) | ((second & 0x0f) << 4));
}

inline int unpack_int4(const std::uint8_t * bytes, std::size_t column) {
    const int nibble = (bytes[column / 2] >> (4 * (column % 2))) & 0x0f;
    return nibble >= 8 ? nibble - 16 : nibble;
}

inline int unpack_int8(const std::uint8_t * bytes, std::size_t column) {
    return static_cast<std::int8_t>(bytes[column]);
}

// Write one independently scaled row or group and return its FP32 scale.
float quantize_int8_row(std::span<const float> weights, std::span<std::uint8_t> bytes);
float quantize_int4_group(std::span<const float> weights, std::span<std::uint8_t> bytes);

}  // namespace duckinfer::model::cpu
