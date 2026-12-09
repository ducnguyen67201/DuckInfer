#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP

#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"

#include <memory>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

// CPU implementation for the dense pre-RMSNorm, standard RoPE, and SwiGLU path.
class DenseDecoder {
  public:
    DenseDecoder(const DenseDecoderConfig & config, const DenseModelTensors & tensors);

    DecoderLimits                   limits() const;
    std::unique_ptr<DecoderRequest> start_request() const;
    std::vector<float>              forward_decode_batch(std::span<const DecodeBatchRow> rows) const;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
