#ifndef DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
#define DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP

#include "checkpoint.hpp"
#include "safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>

namespace duckinfer::model {

CheckpointConfig read_qwen2_config(const nlohmann::json & json);
void             validate_qwen2_weights(const CheckpointConfig & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
