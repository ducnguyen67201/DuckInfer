#ifndef DUCKINFER_MODEL_QWEN3_VL_TEXT_ENCODER_HPP
#define DUCKINFER_MODEL_QWEN3_VL_TEXT_ENCODER_HPP

#include "model/minimax_h3/types.hpp"
#include "model/weight_store.hpp"

#include <cstddef>
#include <filesystem>
#include <stop_token>

namespace duckinfer::model::h3 {

class Qwen3VLTextEncoder {
  public:
    Qwen3VLTextEncoder(
        const std::filesystem::path & component_directory,
        std::size_t                   weight_byte_limit
    );

    // One unpadded prompt. Return the input to block 50, or a shorter stack's pre-norm output.
    PromptFeatures encode(const PromptTokens & tokens, std::stop_token stop);

  private:
    struct Config {
        std::size_t vocab_size;
        std::size_t hidden_size;
        std::size_t intermediate_size;
        std::size_t layers;
        std::size_t max_positions;
        std::size_t head_dim;
        std::size_t query_width;
        std::size_t kv_width;
        float       epsilon;
        float       rope_theta;
    };

    struct Block;
    static Config  read_config(const std::filesystem::path & path);
    PromptFeatures embed(const PromptTokens & tokens, const std::stop_token & stop);

    Config      config_;
    WeightStore weights_;
};

}  // namespace duckinfer::model::h3
#endif  // DUCKINFER_MODEL_QWEN3_VL_TEXT_ENCODER_HPP
