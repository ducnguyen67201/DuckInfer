#ifndef DUCKINFER_MODEL_QWEN2_MODEL_HPP
#define DUCKINFER_MODEL_QWEN2_MODEL_HPP

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace duckinfer::model::qwen2 {

void               require_cpu_support(const Qwen2Config & config);
DenseDecoderConfig require_dense_config(const Qwen2Config & config, std::string_view device);

class Qwen2Model final : public DecoderModel {
  public:
    Qwen2Model(const Qwen2Config & config, std::span<const TensorView> tensors);

    DecoderLimits                   limits() const override;
    std::unique_ptr<DecoderRequest> start_request() const override;

    bool supports_decode_batch() const noexcept override { return true; }

    std::optional<std::vector<float>> forward_decode_batch(std::span<const DecodeBatchRow> rows) const override;

  private:
    cpu::DenseDecoder decoder_;
};

}  // namespace duckinfer::model::qwen2

#endif  // DUCKINFER_MODEL_QWEN2_MODEL_HPP
