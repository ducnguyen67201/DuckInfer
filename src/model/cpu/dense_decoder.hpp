#ifndef DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
#define DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP

#include "model/cpu/weight_matrix.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

// CPU implementation for the dense pre-RMSNorm, standard RoPE, and SwiGLU path.
class DenseDecoder {
  public:
    static constexpr std::size_t WORKING_KV_PAGE_TOKENS = 16;

    // Round each request's context up to whole KV pages, then count all engine slots.
    static std::size_t context_page_capacity(std::size_t context_tokens);

    DenseDecoder(
        const DenseDecoderConfig & config,
        const DenseModelTensors &  tensors,
        WeightFormat               format = WeightFormat::Fp32
    );

    const DenseDecoderConfig & config() const;
    DecoderLimits              limits() const;

    // The engine owns the page store. Each request takes a lease and shares immutable weights.
    std::unique_ptr<KVPageStore> make_page_store(
        std::optional<std::size_t> max_pages = std::nullopt
    ) const;
    std::unique_ptr<DecoderRequest> bind_request(std::unique_ptr<KVBlockLease> blocks) const;

    // Append one token per distinct request. A failed forward rolls every row back together.
    std::vector<float> forward_decode_batch(std::span<const DecodeBatchRow> rows) const;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
