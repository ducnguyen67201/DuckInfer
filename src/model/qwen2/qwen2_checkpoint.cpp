#include "model/qwen2/qwen2_checkpoint.hpp"

#include "model/dense_decoder_config.hpp"
#include "model/qwen2/qwen2_config.hpp"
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
#include <vector>

namespace duckinfer::model::qwen2 {
namespace {

using Json        = nlohmann::json;
using TensorIndex = std::unordered_map<std::string_view, const TensorView *>;

constexpr std::size_t TENSORS_PER_LAYER = 12;

template <class Integer> Integer read_unsigned_integer(const Json & value, std::string_view name) {
    if (value.is_number_unsigned()) {
        const auto number = value.get<std::uint64_t>();
        if (std::in_range<Integer>(number)) {
            return static_cast<Integer>(number);
        }
    } else if (value.is_number_integer()) {
        const auto number = value.get<std::int64_t>();
        if (std::in_range<Integer>(number)) {
            return static_cast<Integer>(number);
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a nonnegative integer within range");
}

std::size_t read_positive_dimension(const Json & config, std::string_view name) {
    const auto dimension = read_unsigned_integer<std::size_t>(config.at(name), name);
    if (dimension == 0) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return dimension;
}

double read_positive_number(const Json & config, std::string_view name) {
    const auto & number = config.at(name);
    if (number.is_number()) {
        const auto value = number.get<double>();
        if (std::isfinite(value) && value > 0) {
            return value;
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a positive finite number");
}

std::vector<std::uint32_t> read_eos_token_ids(const Json & config, std::size_t vocab_size) {
    const auto value = config.find("eos_token_id");
    if (value == config.end() || value->is_null()) {
        return {};
    }
    const auto read_id = [vocab_size](const Json & entry) {
        const auto id = read_unsigned_integer<std::uint32_t>(entry, "eos_token_id");
        if (id >= vocab_size) {
            throw std::invalid_argument("eos_token_id is outside the Qwen2 vocabulary");
        }
        return id;
    };
    if (!value->is_array()) {
        return { read_id(*value) };
    }

    std::vector<std::uint32_t> ids;
    ids.reserve(value->size());
    for (const auto & entry : *value) {
        ids.push_back(read_id(entry));
    }
    return ids;
}

bool uses_sliding_attention(const Json & config) {
    const auto layer_types = config.find("layer_types");
    if (layer_types != config.end() && !layer_types->is_null()) {
        if (!layer_types->is_array() || !std::ranges::all_of(*layer_types, [](const Json & type) {
                return type.is_string();
            })) {
            throw std::invalid_argument("layer_types must be an array of strings");
        }
        if (!std::ranges::all_of(*layer_types, [](const Json & type) {
                return type == "full_attention";
            })) {
            return true;
        }
    }
    return config.value("use_sliding_window", false);
}

bool has_value(const Json & config, std::string_view name) {
    const auto value = config.find(name);
    return value != config.end() && !value->is_null();
}

const TensorView & require_tensor(const TensorIndex &                tensors,
                                  const std::string &                name,
                                  std::initializer_list<std::size_t> shape) {
    const auto tensor = tensors.find(name);
    if (tensor == tensors.end()) {
        throw std::runtime_error("Missing checkpoint tensor '" + name + "'");
    }
    if (!std::ranges::equal(tensor->second->shape, shape)) {
        throw std::runtime_error("Checkpoint tensor '" + name + "' has the wrong shape");
    }
    return *tensor->second;
}

TensorIndex index_tensors(std::span<const TensorView> weights) {
    TensorIndex tensors;
    tensors.reserve(weights.size());
    for (const auto & tensor : weights) {
        tensors.emplace(tensor.name, &tensor);
    }
    return tensors;
}

DenseLayerTensors require_layer_tensors(const Qwen2Config & config, const TensorIndex & tensors, std::size_t index) {
    const auto        hidden       = config.hidden_size;
    const auto        intermediate = config.intermediate_size;
    const auto        kv_width     = hidden / config.num_attention_heads * config.num_key_value_heads;
    const std::string prefix       = "model.layers." + std::to_string(index) + '.';

    return {
        .input_norm          = require_tensor(tensors, prefix + "input_layernorm.weight", { hidden }),
        .post_attention_norm = require_tensor(tensors, prefix + "post_attention_layernorm.weight", { hidden }),
        .query_weight        = require_tensor(tensors, prefix + "self_attn.q_proj.weight", { hidden, hidden }),
        .key_weight          = require_tensor(tensors, prefix + "self_attn.k_proj.weight", { kv_width, hidden }),
        .value_weight        = require_tensor(tensors, prefix + "self_attn.v_proj.weight", { kv_width, hidden }),
        .attention_output    = require_tensor(tensors, prefix + "self_attn.o_proj.weight", { hidden, hidden }),
        .mlp_gate            = require_tensor(tensors, prefix + "mlp.gate_proj.weight", { intermediate, hidden }),
        .mlp_up              = require_tensor(tensors, prefix + "mlp.up_proj.weight", { intermediate, hidden }),
        .mlp_down            = require_tensor(tensors, prefix + "mlp.down_proj.weight", { hidden, intermediate }),
        .query_bias          = &require_tensor(tensors, prefix + "self_attn.q_proj.bias", { hidden }),
        .key_bias            = &require_tensor(tensors, prefix + "self_attn.k_proj.bias", { kv_width }),
        .value_bias          = &require_tensor(tensors, prefix + "self_attn.v_proj.bias", { kv_width }),
    };
}

}  // namespace

Qwen2Config read_config(const Json & json) {
    const auto * model_type = json.at("model_type").get_ptr<const std::string *>();
    if (model_type == nullptr || std::string_view(*model_type) != Qwen2Config::MODEL_TYPE) {
        throw std::invalid_argument("Expected a qwen2 checkpoint config");
    }
    const auto  vocab_size = read_positive_dimension(json, "vocab_size");
    Qwen2Config config{
        .torch_dtype             = json.at("torch_dtype").get<std::string>(),
        .hidden_size             = read_positive_dimension(json, "hidden_size"),
        .intermediate_size       = read_positive_dimension(json, "intermediate_size"),
        .num_hidden_layers       = read_positive_dimension(json, "num_hidden_layers"),
        .num_attention_heads     = read_positive_dimension(json, "num_attention_heads"),
        .num_key_value_heads     = read_positive_dimension(json, "num_key_value_heads"),
        .vocab_size              = vocab_size,
        .max_position_embeddings = read_positive_dimension(json, "max_position_embeddings"),
        .rms_norm_eps            = read_positive_number(json, "rms_norm_eps"),
        .rope_theta              = read_positive_number(json, "rope_theta"),
        .tie_word_embeddings     = json.at("tie_word_embeddings").get<bool>(),
        .eos_token_ids           = read_eos_token_ids(json, vocab_size),
        .hidden_act              = json.value("hidden_act", std::string("silu")),
        .uses_sliding_attention  = uses_sliding_attention(json),
        .uses_rope_scaling =
            has_value(json, "rope_scaling") || has_value(json, "rope_parameters") || json.value("use_mrope", false),
    };
    if (config.torch_dtype != "bfloat16" && config.torch_dtype != "float16" && config.torch_dtype != "float32") {
        throw std::invalid_argument("Unsupported checkpoint dtype '" + config.torch_dtype +
                                    "'. Expected bfloat16, float16, or float32");
    }
    if (config.hidden_size % config.num_attention_heads != 0 ||
        config.num_attention_heads % config.num_key_value_heads != 0) {
        throw std::invalid_argument("Invalid attention head dimensions");
    }
    if (has_value(json, "head_dim")) {
        config.uses_custom_head_width =
            read_positive_dimension(json, "head_dim") != config.hidden_size / config.num_attention_heads;
    }
    return config;
}

DenseModelTensors bind_model_tensors(const Qwen2Config & config, std::span<const TensorView> weights) {
    const std::size_t shared_tensors = config.tie_word_embeddings ? 2 : 3;
    if (config.num_hidden_layers > weights.size() / TENSORS_PER_LAYER ||
        weights.size() - (config.num_hidden_layers * TENSORS_PER_LAYER) != shared_tensors) {
        throw std::runtime_error("Checkpoint tensor count does not match config.json");
    }

    const auto        tensors   = index_tensors(weights);
    const auto        hidden    = config.hidden_size;
    const auto &      embedding = require_tensor(tensors, "model.embed_tokens.weight", { config.vocab_size, hidden });
    DenseModelTensors bound{
        .token_embedding = embedding,
        .output_norm     = require_tensor(tensors, "model.norm.weight", { hidden }),
        .output_head     = config.tie_word_embeddings ?
                               embedding :
                               require_tensor(tensors, "lm_head.weight", { config.vocab_size, hidden }),
        .layers          = {},
    };
    bound.layers.reserve(config.num_hidden_layers);
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        bound.layers.push_back(require_layer_tensors(config, tensors, layer));
    }
    return bound;
}

void validate_weights(const Qwen2Config & config, std::span<const TensorView> weights) {
    static_cast<void>(bind_model_tensors(config, weights));
}

}  // namespace duckinfer::model::qwen2
