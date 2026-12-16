#ifndef DUCKINFER_MODEL_QWEN2_QWEN2_CONFIG_HPP
#define DUCKINFER_MODEL_QWEN2_QWEN2_CONFIG_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model::qwen2 {

// Qwen2 settings from config.json. Each group of query heads shares a key head and a value head.
struct Qwen2Config {
    static constexpr std::string_view MODEL_TYPE = "qwen2";

    std::string                torch_dtype;
    std::size_t                hidden_size;
    std::size_t                intermediate_size;
    std::size_t                num_hidden_layers;
    std::size_t                num_attention_heads;
    std::size_t                num_key_value_heads;
    std::size_t                vocab_size;
    std::size_t                max_position_embeddings;
    double                     rms_norm_eps;
    double                     rope_theta;
    bool                       tie_word_embeddings;
    std::vector<std::uint32_t> eos_token_ids;
    // Preserve variant settings so the decoder can reject unsupported configurations.
    std::string                hidden_act             = "silu";
    bool                       uses_sliding_attention = false;
    bool                       uses_rope_scaling      = false;
    bool                       uses_custom_head_width = false;
};

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_QWEN2_CONFIG_HPP
