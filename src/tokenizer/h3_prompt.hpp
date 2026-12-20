#ifndef DUCKINFER_TOKENIZER_H3_PROMPT_HPP
#define DUCKINFER_TOKENIZER_H3_PROMPT_HPP

#include "tokenizer.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace duckinfer::model {

struct ModelConfig;

// Install the validated H3 markers in vocabulary order.
Tokenizer load_h3_prompt_tokenizer(const ModelConfig & config);

// The text-to-video conditioner consumes the prompt verbatim without a chat template.
std::vector<std::uint32_t> encode_h3_prompt(const Tokenizer & tokenizer, std::string_view prompt);

}  // namespace duckinfer::model

#endif  // DUCKINFER_TOKENIZER_H3_PROMPT_HPP
