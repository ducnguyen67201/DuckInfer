#ifndef DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
#define DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP

#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>

namespace duckinfer::model::llama {

LlamaConfig       read_config(const nlohmann::json & json);
void              validate_weights(const LlamaConfig & config, std::span<const TensorView> weights);
DenseModelTensors bind_model_tensors(const LlamaConfig & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
