#include "tokenizer_registry.hpp"

#include "h3_prompt.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace duckinfer::model {
namespace {

Tokenizer load_plain_tokenizer(const ModelConfig & config) {
    return Tokenizer(config.tokenizer_file);
}

std::vector<std::uint32_t> encode_plain_text(const Tokenizer & tokenizer, std::string_view text) {
    return tokenizer.encode(text);
}

}  // namespace

TokenizerRegistry tokenizer_registry() {
    static const TokenizerHandler handlers[] = {
        { PLAIN_TEXT, load_plain_tokenizer, encode_plain_text },
        { H3_TEXT, load_h3_prompt_tokenizer, encode_h3_prompt },
    };
    return handlers;
}

PromptEncoder load_prompt_encoder(const ModelConfig & config, TokenizerRegistry registry) {
    const auto handler =
        std::ranges::find(registry, config.text_profile, &TokenizerHandler::profile);
    if (handler == registry.end()) {
        throw std::runtime_error("Unsupported text profile: " + config.text_profile.name);
    }
    return { handler->load(config), handler->encode };
}

PromptEncoder::PromptEncoder(Tokenizer tokenizer, EncodePrompt encode) :
    tokenizer_(std::move(tokenizer)),
    encode_(encode) {}

std::vector<std::uint32_t> PromptEncoder::encode(std::string_view prompt) const {
    return encode_(tokenizer_, prompt);
}

std::string PromptEncoder::decode(std::span<const std::uint32_t> ids) const {
    return tokenizer_.decode(ids);
}

}  // namespace duckinfer::model
