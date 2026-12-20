#ifndef DUCKINFER_TOKENIZER_REGISTRY_HPP
#define DUCKINFER_TOKENIZER_REGISTRY_HPP

#include "model/model_config.hpp"
#include "tokenizer.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model {

// A vocabulary loader can serve multiple prompt policies.
using EncodePrompt = std::vector<std::uint32_t> (*)(const Tokenizer &, std::string_view);

struct TokenizerHandler {
    TextProfile profile;
    Tokenizer (*load)(const ModelConfig &);
    EncodePrompt encode;
};

using TokenizerRegistry = std::span<const TokenizerHandler>;
TokenizerRegistry tokenizer_registry();

// Own one vocabulary and its selected policy. Neither needs the catalog after loading.
class PromptEncoder {
  public:
    PromptEncoder(Tokenizer tokenizer, EncodePrompt encode);

    std::vector<std::uint32_t> encode(std::string_view prompt) const;
    std::string                decode(std::span<const std::uint32_t> ids) const;

  private:
    Tokenizer    tokenizer_;
    EncodePrompt encode_;
};

PromptEncoder
load_prompt_encoder(const ModelConfig & config, TokenizerRegistry registry = tokenizer_registry());

}  // namespace duckinfer::model

#endif  // DUCKINFER_TOKENIZER_REGISTRY_HPP
