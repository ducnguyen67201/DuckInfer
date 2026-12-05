#ifndef DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP

#include "model/cpu/normalization.hpp"
#include "model/safetensors.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

struct DenseLayerConfig {
    std::size_t hidden_size;
    std::size_t intermediate_size;
    std::size_t num_attention_heads;
    std::size_t num_key_value_heads;
    std::size_t max_position_embeddings;
    NormConfig  normalization;
    double      rope_theta;
};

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

struct DenseLayerCache {
    std::vector<float> keys;
    std::vector<float> values;
};

class DenseLayer {
  public:
    DenseLayer(const DenseLayerConfig & config, const DenseLayerTensors & tensors);

    // Input and output are contiguous [token, hidden_size] matrices for one sequence.
    std::vector<float> forward(std::span<const float> input, std::size_t start_position, DenseLayerCache & cache) const;

  private:
    struct Weights {
        Normalization      input_norm;
        Normalization      post_attention_norm;
        std::vector<float> query;
        std::vector<float> query_bias;
        std::vector<float> key;
        std::vector<float> key_bias;
        std::vector<float> value;
        std::vector<float> value_bias;
        std::vector<float> attention_output;
        std::vector<float> mlp_gate;
        std::vector<float> mlp_up;
        std::vector<float> mlp_down;
    };

    static Weights load_weights(NormConfig normalization, const DenseLayerTensors & views);

    std::vector<float> attention(std::span<const float> normalized,
                                 std::size_t            start_position,
                                 DenseLayerCache &      cache) const;
    std::vector<float> feed_forward(std::span<const float> normalized) const;

    DenseLayerConfig   config_;
    Weights            weights_;
    std::vector<float> rotary_frequencies_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP
