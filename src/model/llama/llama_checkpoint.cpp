#include "model/llama/llama_checkpoint.hpp"

#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckinfer::model::llama {
namespace {

using Json        = nlohmann::json;
using TensorIndex = std::unordered_map<std::string_view, const TensorView *>;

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

std::size_t read_positive_dimension(const Json & value, std::string_view name) {
    const auto dimension = read_unsigned_integer<std::size_t>(value, name);
    if (dimension == 0) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return dimension;
}

double read_positive_number(const Json & value, std::string_view name) {
    if (value.is_number()) {
        const auto number = value.get<double>();
        if (std::isfinite(number) && number > 0) {
            return number;
        }
    }
    throw std::invalid_argument(std::string(name) + " must be a positive finite number");
}

bool has_value(const Json & config, std::string_view name) {
    const auto value = config.find(name);
    return value != config.end() && !value->is_null();
}

std::vector<std::uint32_t> read_eos_token_ids(const Json & config, std::size_t vocab_size) {
    const auto value = config.find("eos_token_id");
    if (value == config.end() || value->is_null()) {
        return {};
    }
    const auto read_id = [vocab_size](const Json & entry) {
        const auto id = read_unsigned_integer<std::uint32_t>(entry, "eos_token_id");
        if (id >= vocab_size) {
            throw std::invalid_argument("eos_token_id is outside the Llama vocabulary");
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
    if (has_value(config, "layer_types")) {
        const auto & types = config.at("layer_types");
        if (!types.is_array() || !std::ranges::all_of(types, [](const Json & type) {
                return type.is_string();
            })) {
            throw std::invalid_argument("layer_types must be an array of strings");
        }
        if (!std::ranges::all_of(types, [](const Json & type) {
                return type == "full_attention";
            })) {
            return true;
        }
    }
    return config.value("use_sliding_window", false) || has_value(config, "sliding_window");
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
        if (!tensors.emplace(tensor.name, &tensor).second) {
            throw std::runtime_error("Duplicate checkpoint tensor '" + tensor.name + "'");
        }
    }
    return tensors;
}

DenseLayerTensors require_layer_tensors(const LlamaConfig & config, const TensorIndex & tensors, std::size_t index) {
    const auto        hidden       = config.hidden_size;
    const auto        intermediate = config.intermediate_size;
    const auto        query_width  = config.head_dim * config.num_attention_heads;
    const auto        kv_width     = config.head_dim * config.num_key_value_heads;
    const std::string prefix       = "model.layers." + std::to_string(index) + '.';

    // The checkpoint inspector can validate bias tensors independently of native execution support.
    if (config.attention_bias) {
        require_tensor(tensors, prefix + "self_attn.q_proj.bias", { query_width });
        require_tensor(tensors, prefix + "self_attn.k_proj.bias", { kv_width });
        require_tensor(tensors, prefix + "self_attn.v_proj.bias", { kv_width });
        require_tensor(tensors, prefix + "self_attn.o_proj.bias", { hidden });
    }
    if (config.mlp_bias) {
        require_tensor(tensors, prefix + "mlp.gate_proj.bias", { intermediate });
        require_tensor(tensors, prefix + "mlp.up_proj.bias", { intermediate });
        require_tensor(tensors, prefix + "mlp.down_proj.bias", { hidden });
    }

    return {
        .input_norm          = require_tensor(tensors, prefix + "input_layernorm.weight", { hidden }),
        .post_attention_norm = require_tensor(tensors, prefix + "post_attention_layernorm.weight", { hidden }),
        .query_weight        = require_tensor(tensors, prefix + "self_attn.q_proj.weight", { query_width, hidden }),
        .key_weight          = require_tensor(tensors, prefix + "self_attn.k_proj.weight", { kv_width, hidden }),
        .value_weight        = require_tensor(tensors, prefix + "self_attn.v_proj.weight", { kv_width, hidden }),
        .attention_output    = require_tensor(tensors, prefix + "self_attn.o_proj.weight", { hidden, query_width }),
        .mlp_gate            = require_tensor(tensors, prefix + "mlp.gate_proj.weight", { intermediate, hidden }),
        .mlp_up              = require_tensor(tensors, prefix + "mlp.up_proj.weight", { intermediate, hidden }),
        .mlp_down            = require_tensor(tensors, prefix + "mlp.down_proj.weight", { hidden, intermediate }),
    };
}

}  // namespace

LlamaConfig read_config(const Json & json) {
    const auto * model_type = json.at("model_type").get_ptr<const std::string *>();
    if (model_type == nullptr || std::string_view(*model_type) != LlamaConfig::MODEL_TYPE) {
        throw std::invalid_argument("Expected a llama checkpoint config");
    }

    const auto hidden   = read_positive_dimension(json.at("hidden_size"), "hidden_size");
    const auto heads    = read_positive_dimension(json.at("num_attention_heads"), "num_attention_heads");
    const auto kv_heads = has_value(json, "num_key_value_heads") ?
                              read_positive_dimension(json.at("num_key_value_heads"), "num_key_value_heads") :
                              heads;
    const auto head_dim =
        has_value(json, "head_dim") ? read_positive_dimension(json.at("head_dim"), "head_dim") : hidden / heads;
    if (heads % kv_heads != 0 || head_dim == 0 || heads > std::numeric_limits<std::size_t>::max() / head_dim ||
        (!has_value(json, "head_dim") && hidden % heads != 0)) {
        throw std::invalid_argument("Invalid attention head dimensions");
    }

    const auto   vocab_size  = read_positive_dimension(json.at("vocab_size"), "vocab_size");
    const auto & dtype_value = has_value(json, "dtype") ? json.at("dtype") : json.at("torch_dtype");
    auto         dtype       = dtype_value.get<std::string>();
    if (dtype != "bfloat16" && dtype != "float16" && dtype != "float32") {
        throw std::invalid_argument("Unsupported checkpoint dtype '" + dtype +
                                    "'. Expected bfloat16, float16, or float32");
    }

    return {
        .torch_dtype         = std::move(dtype),
        .hidden_size         = hidden,
        .intermediate_size   = read_positive_dimension(json.at("intermediate_size"), "intermediate_size"),
        .num_hidden_layers   = read_positive_dimension(json.at("num_hidden_layers"), "num_hidden_layers"),
        .num_attention_heads = heads,
        .num_key_value_heads = kv_heads,
        .vocab_size          = vocab_size,
        .max_position_embeddings =
            read_positive_dimension(json.at("max_position_embeddings"), "max_position_embeddings"),
        .head_dim            = head_dim,
        .rms_norm_eps        = read_positive_number(json.value("rms_norm_eps", Json(1e-6)), "rms_norm_eps"),
        .rope_theta          = read_positive_number(json.value("rope_theta", Json(10000.0)), "rope_theta"),
        .tie_word_embeddings = json.value("tie_word_embeddings", false),
        .eos_token_ids       = read_eos_token_ids(json, vocab_size),
        .hidden_act          = json.value("hidden_act", std::string("silu")),
        .pretraining_tp      = read_positive_dimension(json.value("pretraining_tp", Json(1)), "pretraining_tp"),
        .attention_bias      = json.value("attention_bias", false),
        .mlp_bias            = json.value("mlp_bias", false),
        .uses_rope_scaling   = has_value(json, "rope_scaling") || has_value(json, "rope_parameters") ||
                             json.value("use_mrope", false) ||
                             (has_value(json, "partial_rotary_factor") && json.at("partial_rotary_factor") != 1.0),
        .uses_custom_head_width = head_dim * heads != hidden,
        .uses_sliding_attention = uses_sliding_attention(json),
        .uses_quantization      = has_value(json, "quantization_config"),
    };
}

DenseModelTensors bind_model_tensors(const LlamaConfig & config, std::span<const TensorView> weights) {
    constexpr std::size_t WEIGHTS_PER_LAYER = 9;
    const std::size_t     tensors_per_layer =
        WEIGHTS_PER_LAYER + (config.attention_bias ? 4U : 0U) + (config.mlp_bias ? 3U : 0U);
    const std::size_t shared_tensors = config.tie_word_embeddings ? 2U : 3U;
    if (config.num_hidden_layers > weights.size() / tensors_per_layer) {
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
    if (weights.size() - (config.num_hidden_layers * tensors_per_layer) != shared_tensors) {
        throw std::runtime_error("Checkpoint tensor count does not match config.json");
    }
    return bound;
}

void validate_weights(const LlamaConfig & config, std::span<const TensorView> weights) {
    static_cast<void>(bind_model_tensors(config, weights));
}

}  // namespace duckinfer::model::llama
