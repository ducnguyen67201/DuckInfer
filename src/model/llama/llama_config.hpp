#ifndef DUCKINFER_MODEL_LLAMA_CONFIG_HPP
#define DUCKINFER_MODEL_LLAMA_CONFIG_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model::llama {

// Llama settings from config.json. The head width determines the attention projection shapes.
struct LlamaConfig {
    static constexpr std::string_view MODEL_TYPE = "llama";

    std::string                torch_dtype;
    std::size_t                hidden_size;
    std::size_t                intermediate_size;
    std::size_t                num_hidden_layers;
    std::size_t                num_attention_heads;
    std::size_t                num_key_value_heads;
    std::size_t                vocab_size;
    std::size_t                max_position_embeddings;
    std::size_t                head_dim;
    double                     rms_norm_eps;
    double                     rope_theta;
    bool                       tie_word_embeddings;
    std::vector<std::uint32_t> eos_token_ids;
    // Preserve variant settings so the decoder can reject unsupported configurations.
    std::string                hidden_act             = "silu";
    std::size_t                pretraining_tp         = 1;
    bool                       attention_bias         = false;
    bool                       mlp_bias               = false;
    bool                       uses_rope_scaling      = false;
    bool                       uses_custom_head_width = false;
    bool                       uses_sliding_attention = false;
    bool                       uses_quantization      = false;
};

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_CONFIG_HPP
