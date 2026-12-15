#include "checkpoint_fixture.hpp"
#include "model/cpu/normalization.hpp"
#include "model/safetensors.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <span>
#include <stdexcept>

namespace {

using duckinfer::model::TensorDType;
using duckinfer::model::TensorView;
using duckinfer::model::cpu::build_norm;
using duckinfer::model::cpu::NormKind;
using duckinfer::test::expect;

template <std::size_t N>
std::array<std::byte, N * sizeof(float)> tensor_bytes(const std::array<float, N> & values) {
    std::array<std::byte, N * sizeof(float)> bytes{};
    for (std::size_t index = 0; index < values.size(); ++index) {
        auto bits = std::bit_cast<std::uint32_t>(values[index]);
        for (std::size_t byte = 0; byte < sizeof(float); ++byte) {
            bytes[(index * sizeof(float)) + byte] = static_cast<std::byte>(bits & 0xffU);
            bits >>= 8U;
        }
    }
    return bytes;
}

void expect_values(std::span<const float> actual, std::span<const float> expected) {
    expect(actual.size() == expected.size(), "Unexpected normalization output size");
    for (std::size_t index = 0; index < actual.size(); ++index) {
        expect(std::abs(actual[index] - expected[index]) < 1e-6F, "Unexpected normalized value");
    }
}

void test_normalization_kernels() {
    auto             scale_bytes = tensor_bytes(std::array{ 2.0F, 3.0F });
    auto             bias_bytes  = tensor_bytes(std::array{ 0.5F, -1.0F });
    const TensorView scale{ "scale", { 2 }, TensorDType::FP32, scale_bytes };
    const TensorView bias{ "bias", { 2 }, TensorDType::FP32, bias_bytes };
    const auto       rms     = build_norm({ NormKind::RmsNorm, 3.0 }, scale);
    const auto       layer   = build_norm({ NormKind::LayerNorm, 3.0 }, scale, &bias);
    const auto       no_bias = build_norm({ NormKind::LayerNorm, 3.0 }, scale);

    scale_bytes.fill(std::byte{});
    bias_bytes.fill(std::byte{});
    constexpr std::array INPUT{ 1.0F, 3.0F, 4.0F, 4.0F };
    const std::array     rms_expected{ 2.0F / std::sqrt(8.0F),
                                   9.0F / std::sqrt(8.0F),
                                   8.0F / std::sqrt(19.0F),
                                   12.0F / std::sqrt(19.0F) };
    expect_values(rms.apply(INPUT), rms_expected);
    expect_values(layer.apply(INPUT), std::array{ -0.5F, 0.5F, 0.5F, -1.0F });
    expect_values(no_bias.apply(INPUT), std::array{ -1.0F, 1.5F, 0.0F, 0.0F });
}

template <typename Operation>
void expect_invalid_argument(Operation operation, const char * message) {
    try {
        operation();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error(message);
}

void test_invalid_normalization_inputs() {
    const auto       scale_bytes = tensor_bytes(std::array{ 1.0F, 1.0F });
    const TensorView scale{ "scale", { 2 }, TensorDType::FP32, scale_bytes };
    expect_invalid_argument(
        [&] {
            const auto zero_epsilon = duckinfer::model::cpu::NormConfig{ NormKind::RmsNorm, 0.0 };
            static_cast<void>(build_norm(zero_epsilon, scale));
        },
        "RMSNorm accepted zero epsilon"
    );
    expect_invalid_argument(
        [&] {
            const TensorView matrix{ "matrix", { 1, 2 }, TensorDType::FP32, scale_bytes };
            static_cast<void>(build_norm({ NormKind::RmsNorm, 1e-6 }, matrix));
        },
        "RMSNorm accepted a matrix as its scale"
    );
    expect_invalid_argument(
        [&] {
            const auto       bias_bytes = tensor_bytes(std::array{ 1.0F });
            const TensorView bias{ "bias", { 1 }, TensorDType::FP32, bias_bytes };
            static_cast<void>(build_norm({ NormKind::LayerNorm, 1e-6 }, scale, &bias));
        },
        "LayerNorm accepted a mismatched bias shape"
    );

    const auto layer = build_norm({ NormKind::LayerNorm, 1e-6 }, scale);
    expect_invalid_argument(
        [&] {
            const std::array incomplete_row{ 1.0F };
            static_cast<void>(layer.apply(incomplete_row));
        },
        "LayerNorm accepted an incomplete input row"
    );
}

}  // namespace

int main() {
    try {
        test_normalization_kernels();
        test_invalid_normalization_inputs();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
