#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_MODEL_HPP

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"

#include <utility>

namespace duckinfer::model::cpu {

// The two families bind different tensors, then share one CPU execution path.
class DenseDecoderModel : public DecoderModel {
  public:
    DecoderLimits limits() const final { return decoder_.limits(); }

    std::unique_ptr<KVPageStore> make_page_store(
        std::optional<std::size_t> max_pages = std::nullopt
    ) const final {
        return decoder_.make_page_store(max_pages);
    }

    std::unique_ptr<DecoderRequest> bind_request(std::unique_ptr<KVBlockLease> blocks) const final {
        return decoder_.bind_request(std::move(blocks));
    }

    bool supports_decode_batch() const noexcept final { return true; }

    std::optional<std::vector<float>> forward_decode_batch(std::span<const DecodeBatchRow> rows
    ) const final {
        return decoder_.forward_decode_batch(rows);
    }

    DenseDecoder & decoder() { return decoder_; }

  protected:
    explicit DenseDecoderModel(DenseDecoder decoder) : decoder_(std::move(decoder)) {}

  private:
    DenseDecoder decoder_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_MODEL_HPP
