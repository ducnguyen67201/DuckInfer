#include "model/qwen2/qwen2_checkpoint.hpp"

#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace duckinfer::model::qwen2 {
namespace {

using Json        = nlohmann::json;
using TensorIndex = std::unordered_map<std::string_view, const TensorView *>;
using Field       = CheckpointField;

constexpr std::size_t TENSORS_PER_LAYER = 12;

std::size_t read_positive_dimension(const Json & config, Field field) {
    const auto   name  = checkpoint_field_name(field);
    const auto & value = config.at(name);
    if (value.is_number_unsigned()) {
        const auto dimension = value.get<std::uint64_t>();
        if (dimension != 0 && std::in_range<std::size_t>(dimension)) {
            return static_cast<std::size_t>(dimension);
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
}

double read_positive_number(const Json & config, Field field) {
    const auto   name   = checkpoint_field_name(field);
    const auto & number = config.at(name);
    if (number.is_number()) {
        const auto value = number.get<double>();
        if (std::isfinite(value) && value > 0) {
            return value;
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a positive finite number");
}

void require_tensor(const TensorIndex & tensors, const std::string & name, std::initializer_list<std::size_t> shape) {
    const auto tensor = tensors.find(name);
    if (tensor == tensors.end()) {
        throw std::runtime_error("Missing checkpoint tensor '" + name + "'");
    }
    if (!std::ranges::equal(tensor->second->shape, shape)) {
        throw std::runtime_error("Checkpoint tensor '" + name + "' has the wrong shape");
    }
}

}  // namespace

CheckpointConfig read_config(const Json & json) {
    CheckpointConfig config{
        .model_type              = json.at(checkpoint_field_name(Field::ModelType)).get<std::string>(),
        .torch_dtype             = json.at(checkpoint_field_name(Field::TorchDType)).get<std::string>(),
        .hidden_size             = read_positive_dimension(json, Field::HiddenSize),
        .intermediate_size       = read_positive_dimension(json, Field::IntermediateSize),
        .num_hidden_layers       = read_positive_dimension(json, Field::NumHiddenLayers),
        .num_attention_heads     = read_positive_dimension(json, Field::NumAttentionHeads),
        .num_key_value_heads     = read_positive_dimension(json, Field::NumKeyValueHeads),
        .vocab_size              = read_positive_dimension(json, Field::VocabSize),
        .max_position_embeddings = read_positive_dimension(json, Field::MaxPositionEmbeddings),
        .rms_norm_eps            = read_positive_number(json, Field::RmsNormEps),
        .rope_theta              = read_positive_number(json, Field::RopeTheta),
        .tie_word_embeddings     = json.at(checkpoint_field_name(Field::TieWordEmbeddings)).get<bool>(),
    };
    if (config.torch_dtype != "bfloat16" && config.torch_dtype != "float16" && config.torch_dtype != "float32") {
        throw std::invalid_argument("Unsupported checkpoint dtype '" + config.torch_dtype +
                                    "'. Expected bfloat16, float16, or float32");
    }
    if (config.hidden_size % config.num_attention_heads != 0 ||
        config.num_attention_heads % config.num_key_value_heads != 0) {
        throw std::invalid_argument("Invalid attention head dimensions");
    }
    return config;
}

void validate_weights(const CheckpointConfig & config, std::span<const TensorView> weights) {
    const std::size_t shared_tensors = config.tie_word_embeddings ? 2 : 3;
    if (config.num_hidden_layers > weights.size() / TENSORS_PER_LAYER ||
        weights.size() - (config.num_hidden_layers * TENSORS_PER_LAYER) != shared_tensors) {
        throw std::runtime_error("Checkpoint tensor count does not match config.json");
    }

    TensorIndex tensors;
    tensors.reserve(weights.size());
    for (const auto & tensor : weights) {
        tensors.emplace(tensor.name, &tensor);
    }

    const auto hidden       = config.hidden_size;
    const auto intermediate = config.intermediate_size;
    const auto kv_width     = hidden / config.num_attention_heads * config.num_key_value_heads;

    require_tensor(tensors, "model.embed_tokens.weight", { config.vocab_size, hidden });
    require_tensor(tensors, "model.norm.weight", { hidden });
    if (!config.tie_word_embeddings) {
        require_tensor(tensors, "lm_head.weight", { config.vocab_size, hidden });
    }
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        const std::string prefix = "model.layers." + std::to_string(layer) + '.';
        require_tensor(tensors, prefix + "input_layernorm.weight", { hidden });
        require_tensor(tensors, prefix + "post_attention_layernorm.weight", { hidden });
        require_tensor(tensors, prefix + "self_attn.q_proj.weight", { hidden, hidden });
        require_tensor(tensors, prefix + "self_attn.q_proj.bias", { hidden });
        require_tensor(tensors, prefix + "self_attn.k_proj.weight", { kv_width, hidden });
        require_tensor(tensors, prefix + "self_attn.k_proj.bias", { kv_width });
        require_tensor(tensors, prefix + "self_attn.v_proj.weight", { kv_width, hidden });
        require_tensor(tensors, prefix + "self_attn.v_proj.bias", { kv_width });
        require_tensor(tensors, prefix + "self_attn.o_proj.weight", { hidden, hidden });
        require_tensor(tensors, prefix + "mlp.gate_proj.weight", { intermediate, hidden });
        require_tensor(tensors, prefix + "mlp.up_proj.weight", { intermediate, hidden });
        require_tensor(tensors, prefix + "mlp.down_proj.weight", { hidden, intermediate });
    }
}

}  // namespace duckinfer::model::qwen2
