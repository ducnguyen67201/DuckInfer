#ifndef DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
#define DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP

#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>

namespace duckinfer::model::qwen2 {

CheckpointConfig read_config(const nlohmann::json & json);
void             validate_weights(const CheckpointConfig & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
