#ifndef DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP

#include "model/cpu/normalization.hpp"
#include "model/dense_decoder_config.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

class PagedKVCache;

// One request's rows in the input matrix. Its start position equals the layer's cached length.
struct DenseLayerSequence {
    std::size_t    start_position;
    std::size_t    token_count;
    PagedKVCache & cache;
};

// One transformer layer owns its weights and applies attention and the feed-forward network.
class DenseLayer {
  public:
    DenseLayer(
        std::size_t               layer_index,
        const DenseLayerConfig &  config,
        const DenseLayerTensors & tensors
    );

    // Sequences cover every input row in order. Projections use all rows together.
    // Attention appends keys and values to each sequence's own cache before reading it.
    std::vector<float>
    forward(std::span<const float> input, std::span<const DenseLayerSequence> sequences) const;

  private:
    struct ForwardOperations;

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

    std::vector<float> attention(
        std::span<const float>              normalized,
        std::span<const DenseLayerSequence> sequences
    ) const;
    std::vector<float> feed_forward(std::span<const float> normalized) const;

    std::size_t        layer_index_;
    DenseLayerConfig   config_;
    Weights            weights_;
    std::vector<float> rotary_frequencies_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_LAYER_HPP
