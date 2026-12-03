#include "model_registry.hpp"

#include "model/qwen2/qwen2_checkpoint.hpp"

#include <map>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>

namespace duckinfer::model {
namespace {

using ModelRegistry = std::map<std::string_view, CheckpointHandler>;

std::string supported_model_types(const ModelRegistry & registry) {
    std::string supported_types;
    for (const auto model_type : registry | std::views::keys) {
        if (!supported_types.empty()) {
            supported_types += ", ";
        }
        supported_types += model_type;
    }
    return supported_types;
}

}  // namespace

const CheckpointHandler & resolve_checkpoint_handler(std::string_view requested_model_type) {
    static const ModelRegistry MODEL_REGISTRY{
        { "qwen2", { .read_config = qwen2::read_config, .validate_weights = qwen2::validate_weights } },
    };

    const auto registered_model = MODEL_REGISTRY.find(requested_model_type);
    if (registered_model == MODEL_REGISTRY.end()) {
        throw std::invalid_argument("Unsupported model_type '" + std::string(requested_model_type) +
                                    "'. Supported: " + supported_model_types(MODEL_REGISTRY));
    }
    return registered_model->second;
}

}  // namespace duckinfer::model
