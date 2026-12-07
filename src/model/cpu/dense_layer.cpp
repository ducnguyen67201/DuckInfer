#include "model/cpu/dense_layer.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/normalization.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/dense_layer.hpp"
#include "model/safetensors.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace duckinfer::model::cpu {
namespace {

std::vector<float> rotary_frequencies(const DenseLayerConfig & config) {
    const auto         head_width = config.hidden_size / config.num_attention_heads;
    const auto         theta      = static_cast<float>(config.rope_theta);
    std::vector<float> frequencies(head_width / 2);
    for (std::size_t pair = 0; pair < frequencies.size(); ++pair) {
        const auto exponent = static_cast<float>(pair * 2) / static_cast<float>(head_width);
        frequencies[pair]   = 1.0F / std::pow(theta, exponent);
    }
    return frequencies;
}

void rotate_positions(std::span<float>       projected,
                      std::size_t            heads,
                      std::span<const float> frequencies,
                      std::size_t            start_position) {
    const auto half_width  = frequencies.size();
    const auto head_width  = half_width * 2;
    const auto row_width   = heads * head_width;
    const auto token_count = projected.size() / row_width;

    for (std::size_t token = 0; token < token_count; ++token) {
        const auto row = projected.subspan(token * row_width, row_width);
        for (std::size_t pair = 0; pair < half_width; ++pair) {
            const auto angle  = static_cast<float>(start_position + token) * frequencies[pair];
            const auto cosine = std::cos(angle);
            const auto sine   = std::sin(angle);
            for (std::size_t head = 0; head < heads; ++head) {
                const auto first  = (head * head_width) + pair;
                const auto second = first + half_width;
                const auto left   = row[first];
                const auto right  = row[second];
                row[first]        = (left * cosine) - (right * sine);
                row[second]       = (right * cosine) + (left * sine);
            }
        }
    }
}

struct AttentionHead {
    std::span<const float> query;
    std::span<const float> keys;
    std::span<const float> values;
    std::span<float>       output;
};

void attend_head(const AttentionHead & head, std::size_t kv_row_width, std::span<float> scores) {
    const auto width = head.query.size();
    const auto scale = 1.0F / std::sqrt(static_cast<float>(width));

    for (std::size_t position = 0; position < scores.size(); ++position) {
        scores[position] = dot_product(head.query, head.keys.subspan(position * kv_row_width, width)) * scale;
    }
    const auto largest_score = std::ranges::max(scores);
    float      total         = 0;
    for (auto & score : scores) {
        score = std::exp(score - largest_score);
        total += score;
    }

    for (std::size_t position = 0; position < scores.size(); ++position) {
        const auto probability = scores[position] / total;
        const auto value       = head.values.subspan(position * kv_row_width, width);
        for (std::size_t feature = 0; feature < width; ++feature) {
            head.output[feature] += probability * value[feature];
        }
    }
}

std::vector<float> causal_attention(std::span<const float>   queries,
                                    const DenseLayerCache &  cache,
                                    const DenseLayerConfig & config,
                                    std::size_t              start_position) {
    const auto         query_row_width     = config.hidden_size;
    const auto         head_width          = query_row_width / config.num_attention_heads;
    const auto         kv_row_width        = config.num_key_value_heads * head_width;
    const auto         queries_per_kv_head = config.num_attention_heads / config.num_key_value_heads;
    const auto         token_count         = queries.size() / query_row_width;
    std::vector<float> output(queries.size(), 0.0F);
    std::vector<float> scores(start_position + token_count);

    for (std::size_t token = 0; token < token_count; ++token) {
        const auto visible_scores = std::span(scores).first(start_position + token + 1);
        for (std::size_t head = 0; head < config.num_attention_heads; ++head) {
            const auto          offset    = (token * query_row_width) + (head * head_width);
            const auto          kv_offset = (head / queries_per_kv_head) * head_width;
            const AttentionHead attention_head{
                .query  = queries.subspan(offset, head_width),
                .keys   = std::span(cache.keys).subspan(kv_offset),
                .values = std::span(cache.values).subspan(kv_offset),
                .output = std::span(output).subspan(offset, head_width),
            };
            attend_head(attention_head, kv_row_width, visible_scores);
        }
    }
    return output;
}

std::vector<float> read_optional_floats(const TensorView * tensor) {
    return tensor == nullptr ? std::vector<float>{} : read_floats(*tensor);
}

}  // namespace

struct DenseLayer::ForwardOperations {
    const DenseLayer & layer;
    std::size_t        start_position;
    DenseLayerCache &  cache;

    std::vector<float> normalize_attention_input(std::span<const float> input) const {
        return layer.weights_.input_norm.apply(input);
    }

    std::vector<float> attention(std::span<const float> input) const {
        return layer.attention(input, start_position, cache);
    }

    std::vector<float> normalize_mlp_input(std::span<const float> input) const {
        return layer.weights_.post_attention_norm.apply(input);
    }

    std::vector<float> feed_forward(std::span<const float> input) const { return layer.feed_forward(input); }

    static std::vector<float> add_residual(std::span<const float> residual, std::vector<float> output) {
        for (std::size_t index = 0; index < output.size(); ++index) {
            output[index] += residual[index];
        }
        return output;
    }
};

DenseLayer::DenseLayer(const DenseLayerConfig & config, const DenseLayerTensors & tensors) :
    config_(config),
    weights_(load_weights(config.normalization, tensors)),
    rotary_frequencies_(rotary_frequencies(config_)) {}

DenseLayer::Weights DenseLayer::load_weights(NormConfig normalization, const DenseLayerTensors & views) {
    return {
        .input_norm          = build_norm(normalization, views.input_norm),
        .post_attention_norm = build_norm(normalization, views.post_attention_norm),
        .query               = read_floats(views.query_weight),
        .query_bias          = read_optional_floats(views.query_bias),
        .key                 = read_floats(views.key_weight),
        .key_bias            = read_optional_floats(views.key_bias),
        .value               = read_floats(views.value_weight),
        .value_bias          = read_optional_floats(views.value_bias),
        .attention_output    = read_floats(views.attention_output),
        .mlp_gate            = read_floats(views.mlp_gate),
        .mlp_up              = read_floats(views.mlp_up),
        .mlp_down            = read_floats(views.mlp_down),
    };
}

std::vector<float> DenseLayer::attention(std::span<const float> normalized,
                                         std::size_t            start_position,
                                         DenseLayerCache &      cache) const {
    const auto width = config_.hidden_size;
    auto       query = project(normalized, width, { .weights = weights_.query, .bias = weights_.query_bias });
    auto       key   = project(normalized, width, { .weights = weights_.key, .bias = weights_.key_bias });
    const auto value = project(normalized, width, { .weights = weights_.value, .bias = weights_.value_bias });
    rotate_positions(query, config_.num_attention_heads, rotary_frequencies_, start_position);
    rotate_positions(key, config_.num_key_value_heads, rotary_frequencies_, start_position);
    cache.keys.insert(cache.keys.end(), key.begin(), key.end());
    cache.values.insert(cache.values.end(), value.begin(), value.end());
    const auto attended = causal_attention(query, cache, config_, start_position);
    return project(attended, width, { .weights = weights_.attention_output, .bias = {} });
}

std::vector<float> DenseLayer::feed_forward(std::span<const float> normalized) const {
    auto       gate = project(normalized, config_.hidden_size, { .weights = weights_.mlp_gate, .bias = {} });
    const auto up   = project(normalized, config_.hidden_size, { .weights = weights_.mlp_up, .bias = {} });
    for (std::size_t index = 0; index < gate.size(); ++index) {
        const auto value = gate[index];
        const auto silu  = value / (1.0F + std::exp(-value));
        gate[index]      = silu * up[index];
    }
    return project(gate, config_.intermediate_size, { .weights = weights_.mlp_down, .bias = {} });
}

std::vector<float> DenseLayer::forward(std::span<const float> input,
                                       std::size_t            start_position,
                                       DenseLayerCache &      cache) const {
    const auto width = config_.hidden_size;
    if (start_position > config_.max_position_embeddings || input.empty() || input.size() % width != 0 ||
        input.size() / width > config_.max_position_embeddings - start_position) {
        throw std::invalid_argument("CPU decoder input must be a nonempty sequence within the configured dimensions");
    }
    const auto kv_width = (width / config_.num_attention_heads) * config_.num_key_value_heads;
    if (cache.keys.size() != cache.values.size() || cache.keys.size() != matrix_size(start_position, kv_width)) {
        throw std::invalid_argument("CPU decoder layer cache does not match the start position");
    }

    return forward_dense_layer(input, ForwardOperations{ *this, start_position, cache });
}

}  // namespace duckinfer::model::cpu
