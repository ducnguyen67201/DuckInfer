#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_MODEL_HPP

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"

#include <utility>

namespace duckinfer::model::cpu {

// The two families bind different tensors, then share one CPU admission and execution path.
class DenseDecoderModel : public DecoderModel {
  public:
    DecoderLimits limits() const final { return decoder_.limits(); }

    std::unique_ptr<DecoderRequest> start_request() const final { return decoder_.start_request(); }

    bool can_start_request(std::size_t tokens) const final { return decoder_.can_start_request(tokens); }

    std::unique_ptr<DecoderRequest> start_request_with_capacity(std::size_t tokens) const final {
        return decoder_.start_request_with_capacity(tokens);
    }

    bool supports_decode_batch() const noexcept final { return true; }

    std::optional<std::vector<float>> forward_decode_batch(std::span<const DecodeBatchRow> rows) const final {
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
