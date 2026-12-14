#ifndef DUCKINFER_MODEL_QWEN2_MODEL_HPP
#define DUCKINFER_MODEL_QWEN2_MODEL_HPP

#include "model/cpu/dense_decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <span>
#include <string_view>

namespace duckinfer::model::qwen2 {

void               require_cpu_support(const Qwen2Config & config);
DenseDecoderConfig require_dense_config(const Qwen2Config & config, std::string_view device);

class Qwen2Model final : public cpu::DenseDecoderModel {
  public:
    Qwen2Model(const Qwen2Config & config, std::span<const TensorView> tensors);
};

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_MODEL_HPP
