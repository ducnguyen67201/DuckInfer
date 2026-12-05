#ifndef DUCKINFER_MODEL_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_DECODER_MODEL_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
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

class DecoderModel {
  public:
    virtual ~DecoderModel() = default;

    virtual DecoderLimits                   limits() const        = 0;
    virtual std::unique_ptr<DecoderRequest> start_request() const = 0;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_DECODER_MODEL_HPP
