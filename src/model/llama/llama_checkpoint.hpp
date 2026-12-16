#ifndef DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
#define DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP

#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>

namespace duckinfer::model::llama {

// Parse Llama settings and check tensor names and shapes, including any declared biases.
LlamaConfig read_config(const nlohmann::json & json);
void        validate_weights(const LlamaConfig & config, std::span<const TensorView> weights);

// Group the checkpoint's tensor views by layer. The caller keeps the views and bytes alive.
DenseModelTensors
bind_model_tensors(const LlamaConfig & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
