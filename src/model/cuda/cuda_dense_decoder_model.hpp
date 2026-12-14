#ifndef DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP

#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/device.hpp"

#include <cstddef>
#include <memory>
#include <optional>

namespace duckinfer::model::cuda {

int  require_device(DeviceSpec device);
void require_cuda_support(const DenseDecoderConfig & config);

class CudaKVPagePool;

class CudaDenseDecoderModel final : public DecoderModel {
  public:
    // The family adapter binds tensor views and validates their shapes.
    CudaDenseDecoderModel(const DenseDecoderConfig & config,
                          const DenseModelTensors &  tensors,
                          int                        device,
                          std::optional<std::size_t> kv_budget_bytes = std::nullopt);

    DecoderLimits                   limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;
    bool                            can_start_request(std::size_t token_capacity) const override;
    std::unique_ptr<DecoderRequest> start_request_with_capacity(std::size_t token_capacity) const override;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights>  weights_;
    std::shared_ptr<CudaKVPagePool> kv_pool_;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
