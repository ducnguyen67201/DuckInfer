#ifndef DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
#define DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP

#include "model/dense_decoder_config.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>

namespace duckinfer::model::qwen2 {

// Parse Qwen2 settings and check tensor names and shapes, including query, key and value biases.
Qwen2Config read_config(const nlohmann::json & json);
void        validate_weights(const Qwen2Config & config, std::span<const TensorView> weights);

// Group the checkpoint's tensor views by layer. The caller keeps the views and bytes alive.
DenseModelTensors
bind_model_tensors(const Qwen2Config & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
