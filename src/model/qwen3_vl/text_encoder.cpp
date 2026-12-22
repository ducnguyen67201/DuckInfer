#include "model/qwen3_vl/text_encoder.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/normalization.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/dense_layer.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace duckinfer::model::h3 {
namespace {

using Json                             = nlohmann::json;
constexpr std::size_t H3_FEATURE_LAYER = 50;

void check_cancelled(const std::stop_token & stop) {
    if (stop.stop_requested()) {
        throw std::runtime_error("Qwen3-VL text encoding cancelled");
    }
}

void require_finite(std::span<const float> values, std::string_view stage) {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) {
            throw std::runtime_error(
                "Nonfinite Qwen3-VL output at " + std::string(stage) + " index " + std::to_string(i)
            );
        }
    }
}

WeightLease acquire_weight(
    WeightStore &                      weights,
    const std::string &                name,
    std::initializer_list<std::size_t> shape,
    const std::stop_token &            stop
) {
    const auto & tensors = weights.index().tensors;
    const auto   entry   = tensors.find(name);
    if (entry == tensors.end() || !std::ranges::equal(entry->second.shape, shape)) {
        throw std::runtime_error("Missing or incorrectly shaped Qwen3-VL tensor '" + name + "'");
    }
    return weights.acquire(name, stop);
}

std::size_t dimension(const Json & config, std::string_view key) {
    const auto & value = config.at(key);
    if (!value.is_number_unsigned() || value == 0 ||
        !std::in_range<std::size_t>(value.get<std::uint64_t>())) {
        throw std::invalid_argument("Invalid Qwen3-VL dimension " + std::string(key));
    }
    return value.get<std::size_t>();
}

// Text positions agree on all three MRoPE axes, so each pair uses the same token index.
void rotate_positions(std::span<float> rows, std::size_t width, std::size_t head_dim, float theta) {
    const auto half = head_dim / 2;
    for (std::size_t pair = 0; pair < half; ++pair) {
        const auto exponent  = static_cast<float>(pair) / static_cast<float>(half);
        const auto frequency = 1.0F / std::pow(theta, exponent);
        for (std::size_t token = 0; token < rows.size() / width; ++token) {
            const auto angle  = static_cast<float>(token) * frequency;
            const auto cosine = std::cos(angle);
            const auto sine   = std::sin(angle);
            const auto row    = rows.subspan(token * width, width);
            for (std::size_t i = pair; i < width; i += head_dim) {
                const auto left  = row[i];
                const auto right = row[i + half];
                row[i]           = left * cosine - right * sine;
                row[i + half]    = right * cosine + left * sine;
            }
        }
    }
}

}  // namespace

Qwen3VLTextEncoder::Config Qwen3VLTextEncoder::read_config(const std::filesystem::path & path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(fs::symlink_status(path.parent_path())) ||
        !fs::is_regular_file(fs::symlink_status(path))) {
        throw std::runtime_error("Expected a regular Qwen3-VL config without symlinks");
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto    size = static_cast<std::streamoff>(file.tellg());
    if (size <= 0 || size > (1 << 20)) {
        throw std::runtime_error("Missing, empty or oversized Qwen3-VL config");
    }
    std::string contents(static_cast<std::size_t>(size), '\0');
    if (!file.seekg(0) || !file.read(contents.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not read Qwen3-VL config");
    }
    try {
        const auto   root = Json::parse(contents);
        const auto & text = root.at("text_config");
        if (root.at("model_type") != "qwen3_vl" || text.at("model_type") != "qwen3_vl_text" ||
            text.at("hidden_act") != "silu" || text.value("attention_bias", false) ||
            text.value("partial_rotary_factor", 1.0) != 1.0 ||
            (text.contains("rope_scaling") && !text.at("rope_scaling").is_null() &&
             text.at("rope_scaling").value("rope_type", "default") != "default")) {
            throw std::invalid_argument("Unsupported Qwen3-VL text configuration");
        }
        const auto heads    = dimension(text, "num_attention_heads");
        const auto kv_heads = dimension(text, "num_key_value_heads");
        const auto head_dim = dimension(text, "head_dim");
        const auto epsilon  = text.at("rms_norm_eps").get<double>();
        const auto theta    = text.at("rope_theta").get<double>();
        if (heads % kv_heads != 0 || head_dim % 2 != 0 || !is_positive_float(epsilon) ||
            !is_positive_float(theta)) {
            throw std::invalid_argument(
                "Invalid Qwen3-VL head grouping, head width, RMS epsilon or RoPE base"
            );
        }
        return {
            .vocab_size        = dimension(text, "vocab_size"),
            .hidden_size       = dimension(text, "hidden_size"),
            .intermediate_size = dimension(text, "intermediate_size"),
            .layers            = std::min(H3_FEATURE_LAYER, dimension(text, "num_hidden_layers")),
            .max_positions     = dimension(text, "max_position_embeddings"),
            .head_dim          = head_dim,
            .query_width       = cpu::matrix_size(heads, head_dim),
            .kv_width          = cpu::matrix_size(kv_heads, head_dim),
            .epsilon           = static_cast<float>(epsilon),
            .rope_theta        = static_cast<float>(theta),
        };
    } catch (const Json::exception & error) {
        throw std::invalid_argument(std::string("Invalid Qwen3-VL config: ") + error.what());
    }
}

Qwen3VLTextEncoder::Qwen3VLTextEncoder(
    const std::filesystem::path & component_directory,
    std::size_t                   weight_byte_limit
) :
    config_(read_config(component_directory / "config.json")),
    weights_(WeightStore::open(component_directory, weight_byte_limit)) {}

PromptFeatures
Qwen3VLTextEncoder::embed(const PromptTokens & tokens, const std::stop_token & stop) {
    const auto count = tokens.ids.size();
    if (count == 0 || count > config_.max_positions || tokens.mask.size() != count ||
        tokens.modality.size() != count) {
        throw std::invalid_argument("Invalid Qwen3-VL prompt length, mask or modality size");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (tokens.ids[i] >= config_.vocab_size || tokens.mask[i] != 1 || tokens.modality[i] != 0) {
            throw std::invalid_argument("Qwen3-VL expects unpadded text with valid token IDs");
        }
    }
    const auto width     = config_.hidden_size;
    const auto embedding = acquire_weight(
        weights_,
        "model.language_model.embed_tokens.weight",
        { config_.vocab_size, width },
        stop
    );
    const auto &   table = embedding.view();
    PromptFeatures features{ count, width, std::vector<float>(cpu::matrix_size(count, width)) };
    for (std::size_t token = 0; token < count; ++token) {
        check_cancelled(stop);
        const auto start = tokens.ids[token] * width;
        for (std::size_t i = 0; i < width; ++i) {
            features.values[token * width + i] = tensor_value(table, start + i);
        }
    }
    require_finite(features.values, "embed_tokens");
    return features;
}

struct Qwen3VLTextEncoder::Block {
    const Config &          config;
    WeightStore &           weights;
    const std::stop_token & stop;
    std::string             prefix;

    std::vector<float> project(
        std::span<const float> input,
        const char *           name,
        std::size_t            input_width,
        std::size_t            output_width
    ) const {
        const auto lease =
            acquire_weight(weights, prefix + name, { output_width, input_width }, stop);
        const auto matrix = cpu::read_floats(lease.view());
        check_cancelled(stop);
        auto output = cpu::project(input, input_width, { matrix, {} });
        require_finite(output, lease.view().name);
        return output;
    }

    std::vector<float> normalize(std::span<const float> input, const char * name, std::size_t width)
        const {
        const auto scale = acquire_weight(weights, prefix + name, { width }, stop);
        auto       output =
            cpu::build_norm({ NormKind::RmsNorm, config.epsilon }, scale.view()).apply(input);
        require_finite(output, scale.view().name);
        return output;
    }

    std::vector<float> normalize_attention_input(std::span<const float> input) const {
        return normalize(input, "input_layernorm.weight", config.hidden_size);
    }

    std::vector<float> normalize_mlp_input(std::span<const float> input) const {
        return normalize(input, "post_attention_layernorm.weight", config.hidden_size);
    }

    std::vector<float> causal_attention(
        std::span<const float> queries,
        std::span<const float> keys,
        std::span<const float> values
    ) const {
        const auto         width       = config.head_dim;
        const auto         query_heads = config.query_width / width;
        const auto         group_size  = config.query_width / config.kv_width;
        const auto         count       = queries.size() / config.query_width;
        const auto         scale       = 1.0F / std::sqrt(static_cast<float>(width));
        std::vector<float> output(queries.size());
        std::vector<float> scores(count);
        for (std::size_t token = 0; token < count; ++token) {
            check_cancelled(stop);
            const auto visible = std::span(scores).first(token + 1);
            for (std::size_t head = 0; head < query_heads; ++head) {
                const auto offset    = token * config.query_width + head * width;
                const auto query     = queries.subspan(offset, width);
                const auto kv_offset = (head / group_size) * width;
                for (std::size_t j = 0; j < visible.size(); ++j) {
                    const auto key = keys.subspan(j * config.kv_width + kv_offset, width);
                    visible[j]     = cpu::dot_product(query, key) * scale;
                    if (!std::isfinite(visible[j])) {
                        throw std::runtime_error(
                            "Nonfinite Qwen3-VL score at " + prefix + "self_attn token " +
                            std::to_string(token) + " head " + std::to_string(head)
                        );
                    }
                }
                const auto maximum = std::ranges::max(visible);
                float      sum     = 0.0F;
                for (auto & score : visible) {
                    score = std::exp(score - maximum);
                    sum += score;
                }
                auto result = std::span(output).subspan(offset, width);
                for (std::size_t j = 0; j < visible.size(); ++j) {
                    const auto value       = values.subspan(j * config.kv_width + kv_offset, width);
                    const auto probability = visible[j] / sum;
                    for (std::size_t i = 0; i < width; ++i) {
                        result[i] += probability * value[i];
                    }
                }
            }
        }
        return output;
    }

    std::vector<float> attention(std::span<const float> input) const {
        const auto hidden = config.hidden_size;
        auto       query  = project(input, "self_attn.q_proj.weight", hidden, config.query_width);
        auto       key    = project(input, "self_attn.k_proj.weight", hidden, config.kv_width);
        const auto value  = project(input, "self_attn.v_proj.weight", hidden, config.kv_width);
        query             = normalize(query, "self_attn.q_norm.weight", config.head_dim);
        key               = normalize(key, "self_attn.k_norm.weight", config.head_dim);
        rotate_positions(query, config.query_width, config.head_dim, config.rope_theta);
        rotate_positions(key, config.kv_width, config.head_dim, config.rope_theta);
        const auto attended = causal_attention(query, key, value);
        return project(attended, "self_attn.o_proj.weight", config.query_width, hidden);
    }

    std::vector<float> feed_forward(std::span<const float> input) const {
        const auto hidden       = config.hidden_size;
        const auto intermediate = config.intermediate_size;
        auto       gate         = project(input, "mlp.gate_proj.weight", hidden, intermediate);
        const auto up           = project(input, "mlp.up_proj.weight", hidden, intermediate);
        for (std::size_t i = 0; i < gate.size(); ++i) {
            const auto silu = gate[i] / (1.0F + std::exp(-gate[i]));
            gate[i]         = silu * up[i];
        }
        return project(gate, "mlp.down_proj.weight", intermediate, hidden);
    }

    std::vector<float> add_residual(std::span<const float> input, std::vector<float> output) const {
        for (std::size_t i = 0; i < output.size(); ++i) {
            output[i] += input[i];
        }
        require_finite(output, prefix + "residual");
        return output;
    }
};

PromptFeatures Qwen3VLTextEncoder::encode(const PromptTokens & tokens, std::stop_token stop) {
    check_cancelled(stop);
    auto features = embed(tokens, stop);
    for (std::size_t index = 0; index < config_.layers; ++index) {
        const Block block{ config_,
                           weights_,
                           stop,
                           "model.language_model.layers." + std::to_string(index) + "." };
        features.values = forward_dense_layer(std::move(features.values), block);
    }
    check_cancelled(stop);
    return features;
}

}  // namespace duckinfer::model::h3
