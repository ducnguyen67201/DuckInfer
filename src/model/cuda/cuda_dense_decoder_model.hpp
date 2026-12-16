#ifndef DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP

#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/device.hpp"

#include <cstddef>
#include <memory>
#include <optional>

namespace duckinfer::model::cuda {

// Resolve the visible device index and check model features and cuBLAS dimension limits.
int  require_device(DeviceSpec device);
void require_cuda_support(const DenseDecoderConfig & config);

// Requests share weights on one GPU. Each request owns its stream, scratch buffers and KV lease.
class CudaDenseDecoderModel final : public DecoderModel {
  public:
    // The family adapter binds tensor views and validates their shapes.
    CudaDenseDecoderModel(
        const DenseDecoderConfig & config,
        const DenseModelTensors &  tensors,
        int                        device,
        std::optional<std::size_t> kv_budget_bytes = std::nullopt
    );

    DecoderLimits limits() const override;

    // CUDA sizes its store from free VRAM after loading weights. Leave the CPU page cap unset.
    std::unique_ptr<KVPageStore> make_page_store(
        std::optional<std::size_t> max_pages = std::nullopt
    ) const override;

    // The lease must match the selected device, KV layout and page budget.
    std::unique_ptr<DecoderRequest> bind_request(std::unique_ptr<KVBlockLease> blocks
    ) const override;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
    std::size_t                    max_pages_;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
