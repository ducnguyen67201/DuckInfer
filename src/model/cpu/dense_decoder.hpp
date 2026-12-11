#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP

#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

class KVPagePool;

// CPU implementation for the dense pre-RMSNorm, standard RoPE, and SwiGLU path.
class DenseDecoder {
  public:
    DenseDecoder(const DenseDecoderConfig & config,
                 const DenseModelTensors &  tensors,
                 std::optional<std::size_t> max_kv_pages = std::nullopt);

    DecoderLimits                   limits() const;
    std::unique_ptr<DecoderRequest> start_request() const;
    std::vector<float>              forward_decode_batch(std::span<const DecodeBatchRow> rows) const;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
    std::shared_ptr<KVPagePool>    kv_pool_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
