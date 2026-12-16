#ifndef DUCKINFER_MODEL_LLAMA_MODEL_HPP
#define DUCKINFER_MODEL_LLAMA_MODEL_HPP

#include "model/cpu/dense_decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <span>
#include <string_view>

namespace duckinfer::model::llama {

// Check Llama execution requirements before loading weights. Both backends use the
// same dense configuration for models with bias-free projections and full attention.
void               require_cpu_support(const LlamaConfig & config);
DenseDecoderConfig require_dense_config(const LlamaConfig & config, std::string_view device);

// Build the CPU decoder with its own FP32 weights from the Llama checkpoint.
class LlamaModel final : public cpu::DenseDecoderModel {
  public:
    LlamaModel(const LlamaConfig & config, std::span<const TensorView> tensors);
};

}  // namespace duckinfer::model::llama

#endif  // DUCKINFER_MODEL_LLAMA_MODEL_HPP
