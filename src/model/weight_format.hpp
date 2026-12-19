#pragma once

#include <stdexcept>
#include <string_view>

namespace duckinfer::model {
enum class WeightFormat {
    Fp32,
    Int8,
    Int4
};

inline std::string_view weight_format_name(WeightFormat format) {
    switch (format) {
        case WeightFormat::Fp32:
            return "fp32";
        case WeightFormat::Int8:
            return "int8";
        case WeightFormat::Int4:
            return "int4";
    }
    throw std::invalid_argument("Unknown weight format");
}
}  // namespace duckinfer::model
