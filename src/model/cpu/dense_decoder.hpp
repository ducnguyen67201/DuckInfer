#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP

#include "model/cpu/dense_layer.hpp"
#include "model/cpu/normalization.hpp"
#include "model/decoder_model.hpp"
#include "model/safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace duckinfer::model::cpu {

struct DenseDecoderConfig {
    DenseLayerConfig           layer;
    std::size_t                num_hidden_layers;
    std::size_t                vocab_size;
    bool                       tie_word_embeddings;
    std::vector<std::uint32_t> eos_token_ids;
};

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

struct DenseModelTensors {
    const TensorView &             token_embedding;
    const TensorView &             output_norm;
    const TensorView &             output_head;
    std::vector<DenseLayerTensors> layers;
};

void require_dense_cpu_support(const DenseDecoderConfig & config, std::string_view family);

// CPU implementation for the dense pre-RMSNorm, standard RoPE, and SwiGLU path.
class DenseDecoder {
  public:
    DenseDecoder(const DenseDecoderConfig & config, const DenseModelTensors & tensors);

    DecoderLimits                   limits() const;
    std::unique_ptr<DecoderRequest> start_request() const;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
