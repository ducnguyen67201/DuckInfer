#ifndef DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
#define DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP

#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <nlohmann/json_fwd.hpp>
#include <span>
#include <vector>

namespace duckinfer::model::llama {

struct LayerTensors {
    const TensorView & input_norm;
    const TensorView & post_attention_norm;
    const TensorView & query_weight;
    const TensorView & key_weight;
    const TensorView & value_weight;
    const TensorView & attention_output;
    const TensorView & mlp_gate;
    const TensorView & mlp_up;
    const TensorView & mlp_down;
};

struct ModelTensors {
    const TensorView &        token_embedding;
    const TensorView &        output_norm;
    const TensorView &        output_head;
    std::vector<LayerTensors> layers;
};

LlamaConfig  read_config(const nlohmann::json & json);
void         validate_weights(const LlamaConfig & config, std::span<const TensorView> weights);
ModelTensors bind_model_tensors(const LlamaConfig & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_CHECKPOINT_HPP
