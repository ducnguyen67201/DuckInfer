#include "model/qwen2/qwen2_model.hpp"

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/qwen2/qwen2_checkpoint.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model::qwen2 {
namespace {

cpu::DenseDecoder build_decoder(const Qwen2Config & config, std::span<const TensorView> tensors) {
    const auto dense_config = require_dense_config(config, "CPU");
    return { dense_config, bind_model_tensors(config, tensors) };
}

}  // namespace

void require_cpu_support(const Qwen2Config & config) {
    static_cast<void>(require_dense_config(config, "CPU"));
}

DenseDecoderConfig require_dense_config(const Qwen2Config & config, std::string_view device) {
    const auto model_and_device = "Qwen2 " + std::string(device);
    if (config.uses_sliding_attention || config.uses_rope_scaling || config.uses_custom_head_width ||
        config.hidden_act != "silu") {
        throw std::invalid_argument(model_and_device +
                                    " requires full attention, standard RoPE, default head width, and SiLU");
    }
    const auto dense_config = dense_decoder_config(config, { NormKind::RmsNorm, config.rms_norm_eps });
    require_dense_support(dense_config, model_and_device);
    return dense_config;
}

Qwen2Model::Qwen2Model(const Qwen2Config & config, std::span<const TensorView> tensors) :
    decoder_(build_decoder(config, tensors)) {}

DecoderLimits Qwen2Model::limits() const {
    return decoder_.limits();
}

std::unique_ptr<DecoderRequest> Qwen2Model::start_request() const {
    return decoder_.start_request();
}

std::optional<std::vector<float>> Qwen2Model::forward_decode_batch(std::span<const DecodeBatchRow> rows) const {
    return decoder_.forward_decode_batch(rows);
}

}  // namespace duckinfer::model::qwen2
