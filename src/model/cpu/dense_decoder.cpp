#include "model/cpu/dense_decoder.hpp"

#include "model/cacheable_decoder_request.hpp"
#include "model/cpu/cpu_ops.hpp"
#include "model/cpu/dense_layer.hpp"
#include "model/cpu/normalization.hpp"
#include "model/cpu/paged_kv_cache.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace duckinfer::model::cpu {
namespace {

std::size_t kv_row_width(const DenseLayerConfig & config) {
    return (config.hidden_size / config.num_attention_heads) * config.num_key_value_heads;
}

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
            layers_.emplace_back(layers_.size(), config.layer, layer);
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
    Request(std::shared_ptr<const Weights> weights,
            std::shared_ptr<KVPagePool>    pool,
            std::optional<std::size_t>     token_capacity = std::nullopt) :
        weights_(std::move(weights)),
        paged_kv_(std::move(pool), token_capacity) {}

    std::vector<float> forward(std::span<const std::uint32_t> token_ids) override {
        validate_append(token_ids);

        try {
            reserve_kv(token_ids.size());
            auto                     hidden = weights_->embed(token_ids);
            const DenseLayerSequence sequence{ position_, token_ids.size(), paged_kv_ };
            for (const auto & layer : weights_->layers()) {
                hidden = layer.forward(hidden, std::span{ &sequence, 1 });
            }
            auto logits = weights_->logits(std::span(hidden).last(weights_->config().layer.hidden_size));
            position_ += token_ids.size();
            return logits;
        } catch (...) {
            rollback_kv();
            throw;
        }
    }

    std::unique_ptr<const KVCacheBlock> copy_kv_block(std::size_t start_position,
                                                      std::size_t token_count) const override {
        if (token_count == 0 || start_position > position_ || token_count > position_ - start_position) {
            throw std::invalid_argument("Cannot copy KV outside the computed token range");
        }

        const auto         row_width     = paged_kv_.row_width();
        const auto         values_per_kv = matrix_size(token_count, row_width);
        const auto         layer_size    = matrix_size(2, values_per_kv);
        const auto         layer_count   = weights_->layers().size();
        std::vector<float> block_values(matrix_size(layer_count, layer_size));
        for (std::size_t layer = 0; layer < layer_count; ++layer) {
            const auto entries = std::span(block_values).subspan(layer * layer_size, layer_size);
            for (std::size_t copied = 0; copied < token_count;) {
                const auto position  = start_position + copied;
                const auto remaining = token_count - copied;
                const auto rows      = paged_kv_.read(layer, position, remaining);
                const auto offset    = copied * row_width;
                std::ranges::copy(rows.keys, entries.subspan(offset).begin());
                std::ranges::copy(rows.values, entries.subspan(values_per_kv + offset).begin());
                copied += rows.keys.size() / row_width;
            }
        }
        return std::make_unique<CpuKVCacheBlock>(std::move(block_values));
    }

    void restore_kv_block(const KVCacheBlock & block, std::size_t token_count) override {
        if (token_count == 0 || token_count > weights_->config().layer.max_position_embeddings - position_) {
            throw std::invalid_argument("Restored KV exceeds the model context limit");
        }

        const auto   values_per_kv    = matrix_size(token_count, paged_kv_.row_width());
        const auto   values_per_layer = matrix_size(2, values_per_kv);
        const auto   layer_count      = weights_->layers().size();
        const auto * cpu_block        = dynamic_cast<const CpuKVCacheBlock *>(&block);
        if (cpu_block == nullptr || cpu_block->values().size() != matrix_size(layer_count, values_per_layer)) {
            throw std::invalid_argument("KV block does not match the decoder layout");
        }

        try {
            reserve_kv(token_count);
            for (std::size_t layer = 0; layer < layer_count; ++layer) {
                const auto entries = cpu_block->values().subspan(layer * values_per_layer, values_per_layer);
                paged_kv_.append(layer, position_, entries.first(values_per_kv), entries.last(values_per_kv));
            }
            position_ += token_count;
        } catch (...) {
            rollback_kv();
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

    void reserve_kv(std::size_t append_tokens) { paged_kv_.reserve(position_ + append_tokens); }

    void rollback_kv() noexcept { paged_kv_.truncate(position_); }

    std::shared_ptr<const Weights> weights_;
    PagedKVCache                   paged_kv_;
    std::size_t                    position_ = 0;
};

std::size_t DenseDecoder::context_page_capacity(std::size_t context_tokens) {
    const auto pages_per_request = (context_tokens / DenseDecoder::WORKING_KV_PAGE_TOKENS) +
                                   static_cast<std::size_t>(context_tokens % DenseDecoder::WORKING_KV_PAGE_TOKENS != 0);
    return matrix_size(protocol::MAX_ACTIVE_GENERATIONS, pages_per_request);
}

struct DenseDecoder::PoolState {
    std::mutex                  mutex;
    std::shared_ptr<KVPagePool> pages;
};

DenseDecoder::DenseDecoder(const DenseDecoderConfig & config,
                           const DenseModelTensors &  tensors,
                           std::optional<std::size_t> max_kv_pages) :
    weights_(std::make_shared<Weights>(config, tensors)),
    pool_(std::make_shared<PoolState>()) {
    if (max_kv_pages) {
        configure_kv_pool(*max_kv_pages);
    }
}

const DenseDecoderConfig & DenseDecoder::config() const {
    return weights_->config();
}

void DenseDecoder::configure_kv_pool(std::size_t max_pages) {
    static_cast<void>(kv_pool(max_pages));
}

KVPageUsage DenseDecoder::kv_usage() const {
    const std::lock_guard lock(pool_->mutex);
    return pool_->pages ? pool_->pages->usage() : KVPageUsage{};
}

std::shared_ptr<KVPagePool> DenseDecoder::kv_pool(std::optional<std::size_t> max_pages) const {
    // Launch paths configure the pool before readiness. Direct library callers can
    // start without a launch policy and retain the original model context ceiling.
    const std::lock_guard lock(pool_->mutex);
    if (!pool_->pages) {
        const auto capacity = max_pages ? *max_pages : context_page_capacity(config().layer.max_position_embeddings);
        pool_->pages        = std::make_shared<KVPagePool>(weights_->layers().size(), kv_row_width(config().layer),
                                                           WORKING_KV_PAGE_TOKENS, capacity);
    } else if (max_pages) {
        throw std::logic_error("CPU working KV pool has already been configured");
    }
    return pool_->pages;
}

DecoderLimits DenseDecoder::limits() const {
    const auto & config = weights_->config();
    return { config.vocab_size, config.layer.max_position_embeddings, config.eos_token_ids };
}

std::unique_ptr<DecoderRequest> DenseDecoder::start_request() const {
    return std::make_unique<Request>(weights_, kv_pool());
}

bool DenseDecoder::can_start_request(std::size_t token_capacity) const {
    return kv_pool()->can_reserve_tokens(token_capacity);
}

std::unique_ptr<DecoderRequest> DenseDecoder::start_request_with_capacity(std::size_t token_capacity) const {
    return std::make_unique<Request>(weights_, kv_pool(), token_capacity);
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

    std::vector<DenseLayerSequence> sequences;
    sequences.reserve(requests.size());
    try {
        for (auto * request : requests) {
            request->reserve_kv(1);
            sequences.push_back({ request->position_, 1, request->paged_kv_ });
        }
        auto hidden = weights_->embed(tokens);
        for (const auto & layer : weights_->layers()) {
            hidden = layer.forward(hidden, sequences);
        }

        auto logits = weights_->logits(hidden);
        for (auto * request : requests) {
            ++request->position_;
        }
        return logits;
    } catch (...) {
        // Commit positions only after every row has logits so failure can roll back all KV appends.
        for (auto * request : requests) {
            request->rollback_kv();
        }
        throw;
    }
}

}  // namespace duckinfer::model::cpu
