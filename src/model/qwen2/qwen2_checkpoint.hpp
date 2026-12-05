#ifndef DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
#define DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP

#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <cstddef>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <vector>

namespace duckinfer::model::qwen2 {

struct LayerTensors {
    const TensorView & input_norm;
    const TensorView & post_attention_norm;
    const TensorView & query_weight;
    const TensorView & query_bias;
    const TensorView & key_weight;
    const TensorView & key_bias;
    const TensorView & value_weight;
    const TensorView & value_bias;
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

Qwen2Config  read_config(const nlohmann::json & json);
void         validate_weights(const Qwen2Config & config, std::span<const TensorView> weights);
ModelTensors bind_model_tensors(const Qwen2Config & config, std::span<const TensorView> weights);

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_CHECKPOINT_HPP
