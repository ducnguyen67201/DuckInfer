#include "model/dense_decoder_config.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::model {

bool is_positive_float(double value) {
    return value >= std::numeric_limits<float>::denorm_min() &&
           value <= std::numeric_limits<float>::max();
}

void require_dense_support(const DenseDecoderConfig & config, std::string_view model_and_device) {
    if (config.layer.hidden_size == 0 || config.layer.intermediate_size == 0 ||
        config.num_hidden_layers == 0 || config.layer.max_position_embeddings == 0 ||
        config.vocab_size == 0 || !std::in_range<std::uint32_t>(config.vocab_size - 1)) {
        throw std::invalid_argument(
            std::string(model_and_device) +
            " requires positive dimensions and a vocabulary within the token ID range"
        );
    }

    const auto query_heads = config.layer.num_attention_heads;
    const auto kv_heads    = config.layer.num_key_value_heads;
    if (query_heads == 0 || kv_heads == 0 || config.layer.hidden_size % query_heads != 0 ||
        query_heads % kv_heads != 0 || (config.layer.hidden_size / query_heads) % 2 != 0) {
        throw std::invalid_argument(
            std::string(model_and_device) +
            " attention requires valid head groups and an even head width"
        );
    }
    if (!is_positive_float(config.layer.normalization.epsilon) ||
        !is_positive_float(config.layer.rope_theta)) {
        throw std::invalid_argument(
            std::string(model_and_device) +
            " normalization epsilon and RoPE theta must be positive finite floats"
        );
    }
}

}  // namespace duckinfer::model
