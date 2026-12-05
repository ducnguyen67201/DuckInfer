#ifndef DUCKINFER_MODEL_FAMILY_CONFIG_HPP
#define DUCKINFER_MODEL_FAMILY_CONFIG_HPP

#include "llama/llama_config.hpp"
#include "qwen2/qwen2_config.hpp"

#include <variant>

namespace duckinfer::model {

using FamilyConfig = std::variant<qwen2::Qwen2Config, llama::LlamaConfig>;

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_FAMILY_CONFIG_HPP
