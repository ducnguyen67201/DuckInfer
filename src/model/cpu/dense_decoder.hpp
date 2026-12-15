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
struct KVPageUsage;

// CPU implementation for the dense pre-RMSNorm, standard RoPE, and SwiGLU path.
class DenseDecoder {
  public:
    static constexpr std::size_t WORKING_KV_PAGE_TOKENS = 16;

    static std::size_t context_page_capacity(std::size_t context_tokens);

    DenseDecoder(const DenseDecoderConfig & config,
                 const DenseModelTensors &  tensors,
                 std::optional<std::size_t> max_kv_pages = std::nullopt);

    const DenseDecoderConfig &      config() const;
    // Finalize a deferred pool once, before publishing this decoder to request handlers.
    void                            configure_kv_pool(std::size_t max_pages);
    KVPageUsage                     kv_usage() const;
    DecoderLimits                   limits() const;
    std::unique_ptr<DecoderRequest> start_request() const;
    bool                            can_start_request(std::size_t token_capacity) const;
    std::unique_ptr<DecoderRequest> start_request_with_capacity(std::size_t token_capacity) const;
    std::vector<float>              forward_decode_batch(std::span<const DecodeBatchRow> rows) const;

  private:
    struct Weights;
    struct PoolState;
    class Request;

    std::shared_ptr<KVPagePool> kv_pool(std::optional<std::size_t> max_pages = std::nullopt) const;

    std::shared_ptr<const Weights> weights_;
    std::shared_ptr<PoolState>     pool_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_DENSE_DECODER_HPP
