#ifndef DUCKINFER_MODEL_MODEL_REGISTRY_HPP
#define DUCKINFER_MODEL_MODEL_REGISTRY_HPP

#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>
#include <string_view>

namespace duckinfer::model {

struct CheckpointConfig;

struct CheckpointHandler {
    CheckpointConfig (*read_config)(const nlohmann::json & config);
    void (*validate_weights)(const CheckpointConfig & config, std::span<const TensorView> weights);
};

const CheckpointHandler & resolve_checkpoint_handler(std::string_view requested_model_type);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_MODEL_REGISTRY_HPP
