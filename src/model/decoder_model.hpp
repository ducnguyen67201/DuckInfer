#ifndef DUCKINFER_MODEL_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_DECODER_MODEL_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model {

struct DecoderLimits {
    std::size_t                    vocabulary_size;
    std::size_t                    context_length;
    std::span<const std::uint32_t> eos_token_ids;
};

class DecoderRequest {
  public:
    virtual ~DecoderRequest() = default;

    // Appends tokens to this request and returns the logits at the last position.
    virtual std::vector<float> forward(std::span<const std::uint32_t> token_ids) = 0;
};

struct DecodeBatchRow {
    DecoderRequest & request;
    std::uint32_t    previous_token;
};

class DecoderModel {
  public:
    virtual ~DecoderModel() = default;

    virtual DecoderLimits                limits() const                                                             = 0;
    // The engine owns the store. Each request keeps its lease alive through prefill and decode.
    virtual std::unique_ptr<KVPageStore> make_page_store(std::optional<std::size_t> max_pages = std::nullopt) const = 0;
    virtual std::unique_ptr<DecoderRequest> bind_request(std::unique_ptr<KVBlockLease> blocks) const                = 0;

    virtual bool supports_decode_batch() const noexcept { return false; }

    // Appends one token to each request and returns vocabulary logits in row order.
    virtual std::optional<std::vector<float>> forward_decode_batch(std::span<const DecodeBatchRow> /*rows*/) const {
        return std::nullopt;
    }
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_DECODER_MODEL_HPP
