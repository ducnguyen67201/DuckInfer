#ifndef DUCKINFER_MODEL_LLAMA_MODEL_HPP
#define DUCKINFER_MODEL_LLAMA_MODEL_HPP

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <memory>
#include <span>
#include <string_view>

namespace duckinfer::model::llama {

void               require_cpu_support(const LlamaConfig & config);
DenseDecoderConfig require_dense_config(const LlamaConfig & config, std::string_view device);

class LlamaModel final : public DecoderModel {
  public:
    LlamaModel(const LlamaConfig & config, std::span<const TensorView> tensors);

    DecoderLimits                   limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;

  private:
    cpu::DenseDecoder decoder_;
};

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_MODEL_HPP
