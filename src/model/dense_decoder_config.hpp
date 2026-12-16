#ifndef DUCKINFER_MODEL_DENSE_DECODER_CONFIG_HPP
#define DUCKINFER_MODEL_DENSE_DECODER_CONFIG_HPP

#include "model/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace duckinfer::model {

// Select the normalization formula and use epsilon for numerical stability.
enum class NormKind : std::uint8_t {
    RmsNorm,
    LayerNorm
};

struct NormConfig {
    NormKind kind;
    double   epsilon;
};

// Dimensions and position settings shared by every transformer layer in the decoder.
struct DenseLayerConfig {
    std::size_t hidden_size;
    std::size_t intermediate_size;
    std::size_t num_attention_heads;
    std::size_t num_key_value_heads;
    std::size_t max_position_embeddings;
    NormConfig  normalization;
    double      rope_theta;
};

// One layer borrows named checkpoint tensors. A null bias means that projection omits it.
struct DenseLayerTensors {
    const TensorView & input_norm;
    const TensorView & post_attention_norm;
    const TensorView & query_weight;
    const TensorView & key_weight;
    const TensorView & value_weight;
    const TensorView & attention_output;
    const TensorView & mlp_gate;
    const TensorView & mlp_up;
    const TensorView & mlp_down;
    const TensorView * query_bias = nullptr;
    const TensorView * key_bias   = nullptr;
    const TensorView * value_bias = nullptr;
};

// The decoder combines the layer settings with model-wide vocabulary and stopping rules.
struct DenseDecoderConfig {
    DenseLayerConfig           layer;
    std::size_t                num_hidden_layers;
    std::size_t                vocab_size;
    bool                       tie_word_embeddings;
    std::vector<std::uint32_t> eos_token_ids;
};

// Convert a family's parsed config into the layout used by both CPU and CUDA decoders.
template <typename FamilyConfig>
DenseDecoderConfig dense_decoder_config(const FamilyConfig & config, NormConfig normalization) {
    return {
        .layer = {
            .hidden_size = config.hidden_size,
            .intermediate_size = config.intermediate_size,
            .num_attention_heads = config.num_attention_heads,
            .num_key_value_heads = config.num_key_value_heads,
            .max_position_embeddings = config.max_position_embeddings,
            .normalization = normalization,
            .rope_theta = config.rope_theta,
        },
        .num_hidden_layers = config.num_hidden_layers,
        .vocab_size = config.vocab_size,
        .tie_word_embeddings = config.tie_word_embeddings,
        .eos_token_ids = config.eos_token_ids,
    };
}

// Tensor views borrow checkpoint storage during decoder construction.
struct DenseModelTensors {
    const TensorView &             token_embedding;
    const TensorView &             output_norm;
    const TensorView &             output_head;
    std::vector<DenseLayerTensors> layers;
};

// Check layer dimensions, attention head grouping and the FP32 range of epsilon and RoPE theta.
void require_dense_support(const DenseDecoderConfig & config, std::string_view model_and_device);

bool is_positive_float(double value);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_DENSE_DECODER_CONFIG_HPP
