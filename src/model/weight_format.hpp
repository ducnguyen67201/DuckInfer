#pragma once
#include <array>
#include <stdexcept>
#include <string_view>

namespace duckinfer::model {
// INT8 and INT4 without an activation suffix retain FP32 projection inputs.
enum class WeightFormat {
    Fp32,
    Fp16,
    Bf16,
    Int8,
    W8A16,
    W8A8,
    Int4,
    W4A16,
    W4A8,
    Fp8,
    Fp64
};

struct ProjectionMode {
    WeightFormat     format;
    std::string_view name;
};

inline constexpr std::array PROJECTION_MODES{
    ProjectionMode{ .format = WeightFormat::Fp32, .name = "fp32" },
    ProjectionMode{ .format = WeightFormat::Fp16, .name = "fp16" },
    ProjectionMode{ .format = WeightFormat::Bf16, .name = "bf16" },
    ProjectionMode{ .format = WeightFormat::Int8, .name = "int8" },
    ProjectionMode{ .format = WeightFormat::W8A16, .name = "w8a16" },
    ProjectionMode{ .format = WeightFormat::W8A8, .name = "w8a8" },
    ProjectionMode{ .format = WeightFormat::Int4, .name = "int4" },
    ProjectionMode{ .format = WeightFormat::W4A16, .name = "w4a16" },
    ProjectionMode{ .format = WeightFormat::W4A8, .name = "w4a8" },
    ProjectionMode{ .format = WeightFormat::Fp8, .name = "fp8" },
    ProjectionMode{ .format = WeightFormat::Fp64, .name = "fp64" },
};

inline std::string_view weight_format_name(WeightFormat format) {
    for (auto mode : PROJECTION_MODES) {
        if (mode.format == format) {
            return mode.name;
        }
    }
    throw std::invalid_argument("Unknown projection mode");
}
}  // namespace duckinfer::model
