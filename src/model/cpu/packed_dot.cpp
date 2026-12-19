#include "model/cpu/packed_dot.hpp"

#include "model/cpu/weight_quantization.hpp"

#include <cstring>

#if defined(__aarch64__) && defined(__ARM_NEON)
#    include <arm_neon.h>
#endif

namespace duckinfer::model::cpu {
namespace {
#if defined(__aarch64__) && defined(__ARM_NEON)

int8x8_t load_int4x8(const std::uint8_t * group, std::size_t column) {
    // Load exactly four bytes so the last group never reads beyond its row.
    std::uint32_t word;
    std::memcpy(&word, group + column / 2, sizeof(word));
    const auto bytes = vreinterpret_s8_u32(vdup_n_u32(word));
    const auto even  = vshr_n_s8(vshl_n_s8(bytes, 4), 4);
    const auto odd   = vshr_n_s8(bytes, 4);
    return vzip1_s8(even, odd);
}

int8x8_t load_int8x8(const std::uint8_t * row, std::size_t column) {
    return vreinterpret_s8_u8(vld1_u8(row + column));
}

template <auto LoadEight>
float neon_dot(std::span<const float> input, const std::uint8_t * weights) {
    float32x4_t low  = vdupq_n_f32(0);
    float32x4_t high = vdupq_n_f32(0);
    for (std::size_t column = 0; column < input.size(); column += 8) {
        const auto codes  = vmovl_s8(LoadEight(weights, column));
        const auto first  = vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes)));
        const auto second = vcvtq_f32_s32(vmovl_s16(vget_high_s16(codes)));
        low               = vfmaq_f32(low, vld1q_f32(input.data() + column), first);
        high              = vfmaq_f32(high, vld1q_f32(input.data() + column + 4), second);
    }
    return vaddvq_f32(vaddq_f32(low, high));
}
#endif

template <auto Unpack>
float scalar_tail(
    std::span<const float> input,
    const std::uint8_t *   weights,
    std::size_t            column,
    float                  sum
) {
    for (; column < input.size(); ++column) {
        sum += input[column] * Unpack(weights, column);
    }
    return sum;
}

float dot_int4_group(std::span<const float> input, const std::uint8_t * weights) {
    std::size_t columns = 0;
    float       sum     = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    columns = input.size() / 8 * 8;
    sum     = neon_dot<load_int4x8>(input.first(columns), weights);
#endif
    return scalar_tail<unpack_int4>(input, weights, columns, sum);
}
}  // namespace

float dot_int8_fp32(std::span<const float> input, const std::uint8_t * row, const float * scales) {
    std::size_t columns = 0;
    float       sum     = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    columns = input.size() / 8 * 8;
    sum     = neon_dot<load_int8x8>(input.first(columns), row);
#endif
    return scalar_tail<unpack_int8>(input, row, columns, sum) * scales[0];
}

float dot_int4_fp32(std::span<const float> input, const std::uint8_t * row, const float * scales) {
    float       sum   = 0;
    std::size_t group = 0;
    while (input.size() >= INT4_GROUP_SIZE) {
        constexpr auto count = INT4_GROUP_SIZE;
        sum += dot_int4_group(input.first(count), row) * scales[group];
        input = input.subspan(count);
        row += int4_bytes(count);
        ++group;
    }
    if (!input.empty()) {
        sum += dot_int4_group(input, row) * scales[group];
    }
    return sum;
}
}  // namespace duckinfer::model::cpu
