#include "model/cpu/dense_decoder.hpp"

#include "model/cacheable_decoder_request.hpp"
#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/dense_layer.hpp"
#include "model/cpu/normalization.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace duckinfer::model::cpu {
namespace {

class CpuKVCacheBlock final : public KVCacheBlock {
  public:
    explicit CpuKVCacheBlock(std::vector<float> values) : values_(std::move(values)) {}

    std::size_t size_bytes() const override { return values_.capacity() * sizeof(float); }

    std::span<const float> values() const { return values_; }

  private:
    std::vector<float> values_;
};

}  // namespace

struct DenseDecoder::Weights {
    Weights(const DenseDecoderConfig & config, const DenseModelTensors & tensors) :
        config_(config),
        token_embedding_(read_floats(tensors.token_embedding)),
        output_norm_(build_norm(config.layer.normalization, tensors.output_norm)) {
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
        const auto   normalized = output_norm_.apply(hidden);
        const auto & projection = config_.tie_word_embeddings ? token_embedding_ : output_head_;
        return project(normalized, config_.layer.hidden_size, { .weights = projection, .bias = {} });
    }

    const DenseDecoderConfig & config() const { return config_; }

    std::span<const DenseLayer> layers() const { return layers_; }

  private:
    DenseDecoderConfig      config_;
    std::vector<float>      token_embedding_;
    Normalization           output_norm_;
    std::vector<float>      output_head_;
    std::vector<DenseLayer> layers_;
};

class DenseDecoder::Request final : public CacheableDecoderRequest {
  public:
    explicit Request(std::shared_ptr<const Weights> weights) :
        weights_(std::move(weights)),
        layer_caches_(weights_->layers().size()) {}

    std::vector<float> forward(std::span<const std::uint32_t> token_ids) override {
        validate_append(token_ids);

        auto       hidden        = weights_->embed(token_ids);
        const auto cached_values = layer_caches_.front().keys.size();
        try {
            const auto layers = weights_->layers();
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                hidden = layers[layer].forward(hidden, position_, layer_caches_[layer]);
            }
            auto logits = weights_->logits(std::span(hidden).last(weights_->config().layer.hidden_size));
            position_ += token_ids.size();
            return logits;
        } catch (...) {
            // A later layer can fail after earlier layers have appended their cache entries.
            truncate_layer_caches(cached_values);
            throw;
        }
    }

    std::unique_ptr<const KVCacheBlock> copy_kv_block(std::size_t start_position,
                                                      std::size_t token_count) const override {
        if (token_count == 0 || start_position > position_ || token_count > position_ - start_position) {
            throw std::invalid_argument("Cannot copy KV outside the computed token range");
        }

        const auto         row_width     = kv_row_width();
        const auto         start         = matrix_size(start_position, row_width);
        const auto         values_per_kv = matrix_size(token_count, row_width);
        std::vector<float> block_values;
        block_values.reserve(matrix_size(layer_caches_.size(), matrix_size(2, values_per_kv)));
        for (const auto & cache : layer_caches_) {
            const auto keys   = std::span(cache.keys).subspan(start, values_per_kv);
            const auto values = std::span(cache.values).subspan(start, values_per_kv);
            block_values.insert(block_values.end(), keys.begin(), keys.end());
            block_values.insert(block_values.end(), values.begin(), values.end());
        }
        return std::make_unique<CpuKVCacheBlock>(std::move(block_values));
    }

    void restore_kv_block(const KVCacheBlock & block, std::size_t token_count) override {
        if (token_count == 0 || token_count > weights_->config().layer.max_position_embeddings - position_) {
            throw std::invalid_argument("Restored KV exceeds the model context limit");
        }

        const auto   values_per_kv    = matrix_size(token_count, kv_row_width());
        const auto   values_per_layer = matrix_size(2, values_per_kv);
        const auto * cpu_block        = dynamic_cast<const CpuKVCacheBlock *>(&block);
        if (cpu_block == nullptr || cpu_block->values().size() != matrix_size(layer_caches_.size(), values_per_layer)) {
            throw std::invalid_argument("KV block does not match the decoder layout");
        }

        const auto cached_values = layer_caches_.front().keys.size();
        try {
            for (std::size_t layer = 0; layer != layer_caches_.size(); ++layer) {
                auto &     cache   = layer_caches_[layer];
                const auto entries = cpu_block->values().subspan(layer * values_per_layer, values_per_layer);
                const auto keys    = entries.first(values_per_kv);
                const auto values  = entries.last(values_per_kv);
                cache.keys.insert(cache.keys.end(), keys.begin(), keys.end());
                cache.values.insert(cache.values.end(), values.begin(), values.end());
            }
            position_ += token_count;
        } catch (...) {
            truncate_layer_caches(cached_values);
            throw;
        }
    }

  private:
    friend class DenseDecoder;

    void validate_append(std::span<const std::uint32_t> token_ids) const {
        const auto & config = weights_->config();
        if (token_ids.empty() || token_ids.size() > config.layer.max_position_embeddings - position_) {
            throw std::invalid_argument("Decoder request must append a nonempty sequence within the context length");
        }
        if (std::ranges::any_of(token_ids, [&](std::uint32_t id) {
                return id >= config.vocab_size;
            })) {
            throw std::out_of_range("Decoder request token ID is outside the model vocabulary");
        }
    }

    std::size_t kv_row_width() const {
        const auto & config = weights_->config().layer;
        return (config.hidden_size / config.num_attention_heads) * config.num_key_value_heads;
    }

    void truncate_layer_caches(std::size_t cached_values) {
        for (auto & cache : layer_caches_) {
            cache.keys.resize(cached_values);
            cache.values.resize(cached_values);
        }
    }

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

std::vector<float> DenseDecoder::forward_decode_batch(std::span<const DecodeBatchRow> rows) const {
    if (rows.empty()) {
        throw std::invalid_argument("CPU decode batch must contain at least one request");
    }

    std::vector<Request *>     requests;
    std::vector<std::uint32_t> tokens;
    requests.reserve(rows.size());
    tokens.reserve(rows.size());
    for (const auto & row : rows) {
        auto * request = dynamic_cast<Request *>(&row.request);
        if (request == nullptr || request->weights_ != weights_) {
            throw std::invalid_argument("CPU decode batch request belongs to a different decoder");
        }
        if (std::ranges::find(requests, request) != requests.end()) {
            throw std::invalid_argument("CPU decode batch cannot append twice to the same request");
        }
        request->validate_append(std::span{ &row.previous_token, 1 });
        requests.push_back(request);
        tokens.push_back(row.previous_token);
    }

    auto                            hidden = weights_->embed(tokens);
    std::vector<DenseLayerSequence> sequences;
    sequences.reserve(requests.size());
    try {
        const auto layers = weights_->layers();
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            sequences.clear();
            for (auto * request : requests) {
                sequences.push_back({ request->position_, 1, request->layer_caches_[layer] });
            }
            hidden = layers[layer].forward(hidden, sequences);
        }

        auto logits = weights_->logits(hidden);
        for (auto * request : requests) {
            ++request->position_;
        }
        return logits;
    } catch (...) {
        // Commit positions only after every row has logits so failure can roll back all KV appends.
        for (auto * request : requests) {
            request->truncate_layer_caches(request->position_ * request->kv_row_width());
        }
        throw;
    }
}

}  // namespace duckinfer::model::cpu
