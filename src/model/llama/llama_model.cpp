#include "model/llama/llama_model.hpp"

#include "model/cpu/dense_decoder.hpp"
#include "model/decoder_model.hpp"
#include "model/dense_decoder_config.hpp"
#include "model/llama/llama_checkpoint.hpp"
#include "model/llama/llama_config.hpp"
#include "model/safetensors.hpp"

#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model::llama {
namespace {

cpu::DenseDecoder build_decoder(const LlamaConfig & config, std::span<const TensorView> tensors) {
    const auto dense_config = require_dense_config(config, "CPU");
    return { dense_config, bind_model_tensors(config, tensors) };
}

}  // namespace

void require_cpu_support(const LlamaConfig & config) {
    static_cast<void>(require_dense_config(config, "CPU"));
}

DenseDecoderConfig require_dense_config(const LlamaConfig & config, std::string_view device) {
    const auto model_and_device = "Llama " + std::string(device);
    if (config.uses_sliding_attention || config.uses_rope_scaling || config.uses_custom_head_width ||
        config.hidden_act != "silu" || config.attention_bias || config.mlp_bias || config.pretraining_tp != 1 ||
        config.uses_quantization) {
        throw std::invalid_argument(
            model_and_device +
            " requires an unquantized model with bias-free projections, full attention, standard RoPE, "
            "default head width, SiLU, and pretraining_tp=1");
    }
    const auto dense_config = dense_decoder_config(config, { NormKind::RmsNorm, config.rms_norm_eps });
    require_dense_support(dense_config, model_and_device);
    return dense_config;
}

LlamaModel::LlamaModel(const LlamaConfig & config, std::span<const TensorView> tensors) :
    decoder_(build_decoder(config, tensors)) {}

DecoderLimits LlamaModel::limits() const {
    return decoder_.limits();
}

std::unique_ptr<DecoderRequest> LlamaModel::start_request() const {
    return decoder_.start_request();
}

std::optional<std::vector<float>> LlamaModel::forward_decode_batch(std::span<const DecodeBatchRow> rows) const {
    return decoder_.forward_decode_batch(rows);
}

}  // namespace duckinfer::model::llama
