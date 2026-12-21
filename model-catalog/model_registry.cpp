#include "model_registry.hpp"

#include "model/family_config.hpp"
#include "model/generation_task.hpp"
#include "model/llama/llama_checkpoint.hpp"
#include "model/llama/llama_config.hpp"
#include "model/qwen2/qwen2_checkpoint.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <map>
#include <nlohmann/json_fwd.hpp>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

namespace duckinfer::model {
namespace {

using ModelRegistry = std::map<std::string_view, CheckpointHandler>;

constexpr GenerationTask CHAT_TASKS[]{ GenerationTask::Chat };

template <auto ReadConfig, auto ValidateWeights>
constexpr CheckpointHandler checkpoint_handler(std::span<const GenerationTask> tasks = {}) {
    using Config = std::invoke_result_t<decltype(ReadConfig), const nlohmann::json &>;
    return {
        .read_config = [](const nlohmann::json & config) -> FamilyConfig {
            return ReadConfig(config);
        },
        .validate_weights =
            [](const FamilyConfig & config, std::span<const TensorView> weights) {
                ValidateWeights(std::get<Config>(config), weights);
            },
        .tasks = tasks,
    };
}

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

bool CheckpointHandler::supports(GenerationTask task) const {
    return std::ranges::find(tasks, task) != tasks.end();
}

const CheckpointHandler & resolve_checkpoint_handler(std::string_view requested_model_type) {
    static const ModelRegistry MODEL_REGISTRY{
        {
            qwen2::Qwen2Config::MODEL_TYPE,
            checkpoint_handler<qwen2::read_config, qwen2::validate_weights>(CHAT_TASKS),
        },
        {
            llama::LlamaConfig::MODEL_TYPE,
            checkpoint_handler<llama::read_config, llama::validate_weights>(CHAT_TASKS),
        },
    };

    const auto registered_model = MODEL_REGISTRY.find(requested_model_type);
    if (registered_model == MODEL_REGISTRY.end()) {
        throw std::invalid_argument(
            "Unsupported model_type '" + std::string(requested_model_type) +
            "'. Supported: " + supported_model_types(MODEL_REGISTRY)
        );
    }
    return registered_model->second;
}

}  // namespace duckinfer::model
