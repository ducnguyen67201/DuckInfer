#include "model/cpu/dense_decoder.hpp"

#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/dense_layer.hpp"
#include "model/decoder_model.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace duckinfer::model::cpu {
namespace {

bool is_positive_float(double value) {
    return value >= std::numeric_limits<float>::denorm_min() && value <= std::numeric_limits<float>::max();
}

}  // namespace

void require_dense_cpu_support(const DenseDecoderConfig & config, std::string_view family) {
    if (config.layer.hidden_size == 0 || config.layer.intermediate_size == 0 || config.num_hidden_layers == 0 ||
        config.layer.max_position_embeddings == 0 || config.vocab_size == 0 ||
        !std::in_range<std::uint32_t>(config.vocab_size - 1)) {
        throw std::invalid_argument(std::string(family) +
                                    " CPU requires positive dimensions and a vocabulary within the token ID range");
    }

    const auto query_heads = config.layer.num_attention_heads;
    const auto kv_heads    = config.layer.num_key_value_heads;
    if (query_heads == 0 || kv_heads == 0 || config.layer.hidden_size % query_heads != 0 ||
        query_heads % kv_heads != 0 || (config.layer.hidden_size / query_heads) % 2 != 0) {
        throw std::invalid_argument(std::string(family) +
                                    " CPU attention requires valid head groups and an even head width");
    }
    if (!is_positive_float(config.layer.rms_norm_eps) || !is_positive_float(config.layer.rope_theta)) {
        throw std::invalid_argument(std::string(family) +
                                    " CPU normalization epsilon and RoPE theta must be positive finite floats");
    }
}

struct DenseDecoder::Weights {
    Weights(const DenseDecoderConfig & config, const DenseModelTensors & tensors) :
        config_(config),
        token_embedding_(read_floats(tensors.token_embedding)),
        output_norm_(read_floats(tensors.output_norm)) {
        if (!config.tie_word_embeddings) {
            output_head_ = read_floats(tensors.output_head);
        }

        layers_.reserve(tensors.layers.size());
        for (const auto & layer : tensors.layers) {
            layers_.emplace_back(config.layer, layer);
        }
    }

    std::vector<float> embed(std::span<const std::uint32_t> token_ids) const {
        const auto         hidden_size = config_.layer.hidden_size;
        std::vector<float> hidden(matrix_size(token_ids.size(), hidden_size));
        for (std::size_t token = 0; token < token_ids.size(); ++token) {
            const auto embedding_row = std::span(token_embedding_).subspan(token_ids[token] * hidden_size, hidden_size);
            std::ranges::copy(embedding_row, std::span(hidden).subspan(token * hidden_size, hidden_size).begin());
        }
        return hidden;
    }

    std::vector<float> logits(std::span<const float> hidden) const {
        const auto   last_token = hidden.last(config_.layer.hidden_size);
        const auto   normalized = rms_norm(last_token, output_norm_, static_cast<float>(config_.layer.rms_norm_eps));
        const auto & projection = config_.tie_word_embeddings ? token_embedding_ : output_head_;
        return project(normalized, config_.layer.hidden_size, { .weights = projection, .bias = {} });
    }

    const DenseDecoderConfig & config() const { return config_; }

    std::span<const DenseLayer> layers() const { return layers_; }

  private:
    DenseDecoderConfig      config_;
    std::vector<float>      token_embedding_;
    std::vector<float>      output_norm_;
    std::vector<float>      output_head_;
    std::vector<DenseLayer> layers_;
};

class DenseDecoder::Request final : public DecoderRequest {
  public:
    explicit Request(std::shared_ptr<const Weights> weights) :
        weights_(std::move(weights)),
        layer_caches_(weights_->layers().size()) {}

    std::vector<float> forward(std::span<const std::uint32_t> token_ids) override {
        const auto & config = weights_->config();
        if (token_ids.empty() || token_ids.size() > config.layer.max_position_embeddings - position_) {
            throw std::invalid_argument("Decoder request must append a nonempty sequence within the context length");
        }
        if (std::ranges::any_of(token_ids, [&](std::uint32_t id) { return id >= config.vocab_size; })) {
            throw std::out_of_range("Decoder request token ID is outside the model vocabulary");
        }

        auto       hidden        = weights_->embed(token_ids);
        const auto cached_values = layer_caches_.front().keys.size();
        try {
            const auto layers = weights_->layers();
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                hidden = layers[layer].forward(hidden, position_, layer_caches_[layer]);
            }
            auto logits = weights_->logits(hidden);
            position_ += token_ids.size();
            return logits;
        } catch (...) {
            // A later layer can fail after earlier layers have appended their cache entries.
            for (auto & cache : layer_caches_) {
                cache.keys.resize(cached_values);
                cache.values.resize(cached_values);
            }
            throw;
        }
    }

  private:
    std::shared_ptr<const Weights> weights_;
    std::vector<DenseLayerCache>   layer_caches_;
    std::size_t                    position_ = 0;
};

DenseDecoder::DenseDecoder(const DenseDecoderConfig & config, const DenseModelTensors & tensors) :
    weights_(std::make_shared<Weights>(config, tensors)) {}

DecoderLimits DenseDecoder::limits() const {
    const auto & config = weights_->config();
    return { config.vocab_size, config.layer.max_position_embeddings, config.eos_token_ids };
}

std::unique_ptr<DecoderRequest> DenseDecoder::start_request() const {
    return std::make_unique<Request>(weights_);
}

}  // namespace duckinfer::model::cpu
