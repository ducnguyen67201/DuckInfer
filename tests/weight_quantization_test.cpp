#include "model/cpu/weight_quantization.hpp"

#include "checkpoint_fixture.hpp"
#include "model/cpu/projection_float.hpp"
#include "model/cpu/weight_matrix.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using duckinfer::test::expect;
using namespace duckinfer::model::cpu;

void test_int4_packing() {
    for (int first = -7; first <= 7; ++first) {
        for (int second = -7; second <= 7; ++second) {
            const std::array bytes{ pack_int4(first, second) };
            expect(unpack_int4(bytes.data(), 0) == first, "Wrong low nibble");
            expect(unpack_int4(bytes.data(), 1) == second, "Wrong high nibble");
        }
    }
    expect(pack_int4(-1, 2) == 0x2f, "Expected first weight in low nibble");
}

void test_int4_group() {
    const std::array            weights{ -14.F, 14.F, 1.F, -1.F, 0.F };
    std::array<std::uint8_t, 3> bytes{ 255, 255, 255 };
    expect(quantize_int4_group(weights, bytes) == 2.F, "Wrong INT4 scale");
    expect(
        bytes == std::array<std::uint8_t, 3>{ 0x79, 0xf1, 0 },
        "INT4 extrema, rounding or padding"
    );
    expect(quantize_int4_group(std::array<float, 5>{}, bytes) == 0.F, "Zero INT4 scale");
    expect(bytes == std::array<std::uint8_t, 3>{}, "Zero INT4 codes");
}

void test_int8_row() {
    const std::array            weights{ -63.5F, 63.5F, 0.25F, -0.25F, 0.F };
    std::array<std::uint8_t, 5> bytes{};
    expect(quantize_int8_row(weights, bytes) == 0.5F, "Wrong INT8 scale");
    expect(bytes == std::array<std::uint8_t, 5>{ 129, 127, 1, 255, 0 }, "INT8 extrema or rounding");
    expect(quantize_int8_row(std::array<float, 5>{}, bytes) == 0.F, "Zero INT8 scale");
    expect(bytes == std::array<std::uint8_t, 5>{}, "Zero INT8 codes");
}

void test_invalid_groups() {
    std::array<std::uint8_t, 1> bytes{};
    const std::array            bad_weight{ std::numeric_limits<float>::quiet_NaN() };
    for (auto quantize : { quantize_int4_group, quantize_int8_row }) {
        bool rejected = false;
        try {
            quantize(bad_weight, bytes);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        expect(rejected, "Expected nonfinite weights to be rejected");
    }
    std::array<float, INT4_GROUP_SIZE + 1>                    oversized{};
    std::array<std::uint8_t, int4_bytes(INT4_GROUP_SIZE + 1)> output{};
    try {
        quantize_int4_group(oversized, output);
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("Accepted an oversized INT4 group");
}

using duckinfer::model::TensorDType;
using duckinfer::model::TensorView;
using duckinfer::model::WeightFormat;

void test_float_encodings() {
    expect(encode_fp16(1.F) == 0x3c00 && encode_fp16(-2.F) == 0xc000, "FP16 normal values");
    expect(encode_fp16(0x1p-24F) == 1 && encode_fp16(0x1p-25F) == 0, "FP16 subnormal rounding");
    expect(
        encode_fp16(1.F + 0x1p-11F) == 0x3c00 && encode_fp16(1.F + 3 * 0x1p-11F) == 0x3c02,
        "FP16 ties to even"
    );
    expect(encode_bf16(1.F + 0x1p-8F) == 0x3f80 && encode_bf16(-2.F) == 0xc000, "BF16 rounding");
    for (unsigned code = 0; code <= 65535; ++code) {
        const auto bits = static_cast<std::uint16_t>(code);
        if ((bits & 0x7c00) != 0x7c00) {
            expect(encode_fp16(decode_fp16(bits)) == bits, "FP16 finite round trip");
        }
        if ((bits & 0x7f80) != 0x7f80) {
            expect(encode_bf16(decode_bf16(bits)) == bits, "BF16 finite round trip");
        }
    }
    const std::array            values{ 448.F, -448.F, 1.F, 1.0625F, 1.1875F, 0x1p-9F, -0.F };
    std::array<std::uint8_t, 7> bytes{};
    expect(quantize_fp8_row(values, bytes) == 1, "FP8 row scale");
    expect(bytes == std::array<std::uint8_t, 7>{ 126, 254, 56, 56, 58, 1, 128 }, "E4M3FN codes");
    expect(
        FP8_VALUES[126] == 448 && FP8_VALUES[1] == 0x1p-9F && FP8_VALUES[184] == -1,
        "E4M3FN decode"
    );
}

// Only the first column contributes. The second controls the dynamic activation scale.
void test_input_precision() {
    const std::array weights{ 1.F, 0.F };
    const TensorView tensor{ "projection",
                             { 1, 2 },
                             TensorDType::FP32,
                             std::as_bytes(std::span(weights)) };
    const std::array inputs{ 1.0012F, 127.F, 0.2F, 254.F };
    const std::array bias{ 0.25F };
    for (const auto mode : duckinfer::model::PROJECTION_MODES) {
        const WeightMatrix matrix(tensor, mode.format);
        const auto         result = matrix.multiply(inputs, bias);
        float              first = inputs[0], second = inputs[2];
        std::size_t        bytes = 8;
        switch (mode.format) {
            case WeightFormat::Fp32:
                break;
            case WeightFormat::Fp64:
                bytes = 16;
                break;
            case WeightFormat::Bf16:
                bytes  = 4;
                first  = 1;
                second = 0.2001953125F;
                break;
            case WeightFormat::Fp16:
                bytes  = 4;
                first  = 1.0009765625F;
                second = 0.199951171875F;
                break;
            case WeightFormat::Int8:
                bytes = 6;
                break;
            case WeightFormat::Int4:
                bytes = 5;
                break;
            case WeightFormat::W8A16:
            case WeightFormat::W4A16:
                bytes  = mode.format == WeightFormat::W8A16 ? 6 : 5;
                first  = 1.0009765625F;
                second = 0.199951171875F;
                break;
            case WeightFormat::W8A8:
            case WeightFormat::W4A8:
                bytes  = mode.format == WeightFormat::W8A8 ? 6 : 5;
                first  = 1;
                second = 0;
                break;
            case WeightFormat::Fp8:
                bytes  = 6;
                first  = 3.5F * 127 / 448;
                second = 0.34375F * 254 / 448;
                break;
        }
        expect(matrix.storage_bytes() == bytes, "Weight payload size");
        expect(
            std::abs(result[0] - first - bias[0]) < 1e-5F &&
                std::abs(result[1] - second - bias[0]) < 1e-5F,
            "Wrong projection input precision"
        );
    }
}

void test_wide_integer_projection() {
    constexpr std::size_t width = 140000;
    std::vector<float>    weights(width, 127.F);
    const TensorView      tensor{ "wide",
                                  { 1, width },
                             TensorDType::FP32,
                             std::as_bytes(std::span(weights)) };
    const WeightMatrix    matrix(tensor, WeightFormat::W8A8);
    const auto            result   = matrix.multiply(weights);
    const auto            expected = static_cast<float>(width * 127 * 127);
    expect(std::abs(result[0] - expected) <= 256.F, "Overflow in wide INT8 projection");
}

void test_double_accumulation() {
    const std::array   weights{ 0x1p25F, 1.F, -0x1p25F };
    const TensorView   tensor{ "projection",
                               { 1, 3 },
                             TensorDType::FP32,
                             std::as_bytes(std::span(weights)) };
    const WeightMatrix matrix(tensor, WeightFormat::Fp64);
    const auto         result = matrix.multiply(std::array{ 1.F, 1.F, 1.F });
    expect(result[0] == 1.F, "FP64 lost a term during cancellation");
}

void test_group_and_row_scales() {
    std::array<float, 66> weights{};
    weights[0]  = 7;
    weights[32] = -14;
    weights[33] = 21;
    weights[65] = 28;
    const TensorView      tensor{ "projection",
                                  { 2, 33 },
                             TensorDType::FP32,
                             std::as_bytes(std::span(weights)) };
    std::array<float, 33> input{};
    input[0]  = 127;
    input[32] = 2;
    for (const auto mode : { WeightFormat::W4A8, WeightFormat::W4A16 }) {
        const WeightMatrix matrix(tensor, mode);
        const auto         result = matrix.multiply(input);
        expect(result[0] == 861 && result[1] == 2723, "INT4 tail or scale indexing");
    }
}
}  // namespace

int main() {
    try {
        test_int4_packing();
        test_int4_group();
        test_int8_row();
        test_invalid_groups();
        test_float_encodings();
        test_input_precision();
        test_double_accumulation();
        test_wide_integer_projection();
        test_group_and_row_scales();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
