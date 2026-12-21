#ifndef DUCKINFER_MODEL_MODEL_REGISTRY_HPP
#define DUCKINFER_MODEL_MODEL_REGISTRY_HPP

#include "model/family_config.hpp"
#include "model/generation_task.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>
#include <string_view>

namespace duckinfer::model {

// Each model family supplies a config parser and a matching weight validator.
struct CheckpointHandler {
    FamilyConfig (*read_config)(const nlohmann::json & config);
    void (*validate_weights)(const FamilyConfig & config, std::span<const TensorView> weights);

    // Task lists live in the static registry. Families opt into serving explicitly.
    std::span<const GenerationTask> tasks{};

    bool supports(GenerationTask task) const;
};

// Look up config.json's model_type in the built-in registry. Unknown types throw.
const CheckpointHandler & resolve_checkpoint_handler(std::string_view requested_model_type);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_MODEL_REGISTRY_HPP
