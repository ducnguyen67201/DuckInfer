#include "h3_prompt.hpp"

#include "model/model_config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace duckinfer::model {

std::vector<std::uint32_t> encode_h3_prompt(const Tokenizer & tokenizer, std::string_view prompt) {
    for (const auto * marker : { "<|vision_start|>",
                                 "<|vision_end|>",
                                 "<|vision_pad|>",
                                 "<|image_pad|>",
                                 "<|video_pad|>" }) {
        if (prompt.find(marker) != std::string_view::npos) {
            throw std::runtime_error(
                "H3 prompts are text-only. Vision placeholders require a multimodal processor."
            );
        }
    }

    return tokenizer.encode(prompt);
}

Tokenizer load_h3_prompt_tokenizer(const ModelConfig & config) {
    // The pinned tokenizer may list up to 13 base markers before the seven H3 markers.
    // Their order determines the token IDs assigned to entries missing from tokenizer.json.
    constexpr std::size_t      QWEN_MARKERS = 13;
    constexpr std::string_view H3_MARKERS[] = {
        "<d>",
        "</d>",
        "<|cutoff|>",
        "<|lyrics_start|>",
        "<|lyrics_end|>",
        "<|caption_start|>",
        "<|caption_end|>",
    };
    const auto & markers = config.additional_special_tokens;
    if (markers.size() > QWEN_MARKERS + std::size(H3_MARKERS) ||
        markers.size() < std::size(H3_MARKERS) ||
        !std::equal(std::rbegin(H3_MARKERS), std::rend(H3_MARKERS), markers.rbegin())) {
        throw std::runtime_error(
            "tokenizer_config.json: expected ordered H3 additional_special_tokens"
        );
    }
    for (const auto marker : H3_MARKERS) {
        if (std::ranges::count(markers, marker) != 1) {
            throw std::runtime_error(
                "tokenizer_config.json: duplicate H3 marker in additional_special_tokens"
            );
        }
    }
    constexpr std::uintmax_t MAX_VOCABULARY_BYTES = 32U << 20U;
    return Tokenizer(
        config.checked_pipeline_vocabulary(),
        nlohmann::json(markers).dump(),
        MAX_VOCABULARY_BYTES
    );
}

}  // namespace duckinfer::model
