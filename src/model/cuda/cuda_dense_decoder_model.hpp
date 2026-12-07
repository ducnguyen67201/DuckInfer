#ifndef DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
#define DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP

#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/device.hpp"

#include <memory>

namespace duckinfer::model::cuda {

int  require_device(DeviceSpec device);
void require_cuda_support(const DenseDecoderConfig & config);

class CudaDenseDecoderModel final : public DecoderModel {
  public:
    // The family adapter binds tensor views and validates their shapes.
    CudaDenseDecoderModel(const DenseDecoderConfig & config, const DenseModelTensors & tensors, int device);

    DecoderLimits                   limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;

  private:
    struct Weights;
    class Request;

    std::shared_ptr<const Weights> weights_;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_DENSE_DECODER_MODEL_HPP
