#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <span>

namespace duckinfer::model::cpu {

std::uint16_t encode_fp16(float value);
std::uint16_t encode_bf16(float value);

inline float decode_bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

inline float decode_fp16(std::uint16_t bits) {
#if defined(__FLT16_MANT_DIG__) && !defined(_MSC_VER)
    return static_cast<float>(std::bit_cast<_Float16>(bits));
#else
    const unsigned magnitude = bits & 0x7fff;
    const auto     sign      = static_cast<std::uint32_t>(bits & 0x8000) << 16;
    if (magnitude < 1024) {
        return (sign ? -1.F : 1.F) * static_cast<float>(magnitude) * 0x1p-24F;
    }
    const unsigned bias = magnitude >= 0x7c00 ? 224 : 112;
    return std::bit_cast<float>(sign | ((magnitude + (bias << 10)) << 13));
#endif
}

// E4M3FN stores finite values up to 448. Each row uses a separate FP32 scale.
extern const std::array<float, 256> FP8_VALUES;
float quantize_fp8_row(std::span<const float> weights, std::span<std::uint8_t> bytes);
}  // namespace duckinfer::model::cpu
