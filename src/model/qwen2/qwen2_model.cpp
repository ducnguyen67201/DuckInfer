#include "model/qwen2/qwen2_model.hpp"

#include "model/cpu/dense_decoder.hpp"
#include "model/cpu/dense_layer.hpp"
#include "model/cpu/normalization.hpp"
#include "model/decoder_model.hpp"
#include "model/qwen2/qwen2_checkpoint.hpp"
#include "model/qwen2/qwen2_config.hpp"
#include "model/safetensors.hpp"

#include <memory>
#include <span>
#include <stdexcept>

namespace duckinfer::model::qwen2 {
namespace {

cpu::DenseDecoder build_decoder(const Qwen2Config & config, std::span<const TensorView> tensors) {
    require_cpu_support(config);
    const auto             views = bind_model_tensors(config, tensors);
    cpu::DenseModelTensors bound{
        .token_embedding = views.token_embedding,
        .output_norm     = views.output_norm,
        .output_head     = views.output_head,
        .layers          = {},
    };
    bound.layers.reserve(views.layers.size());
    for (const auto & layer : views.layers) {
        bound.layers.push_back(cpu::DenseLayerTensors{
            .input_norm          = layer.input_norm,
            .post_attention_norm = layer.post_attention_norm,
            .query_weight        = layer.query_weight,
            .key_weight          = layer.key_weight,
            .value_weight        = layer.value_weight,
            .attention_output    = layer.attention_output,
            .mlp_gate            = layer.mlp_gate,
            .mlp_up              = layer.mlp_up,
            .mlp_down            = layer.mlp_down,
            .query_bias          = &layer.query_bias,
            .key_bias            = &layer.key_bias,
            .value_bias          = &layer.value_bias,
        });
    }
    return { cpu::dense_decoder_config(config, { cpu::NormKind::RmsNorm, config.rms_norm_eps }), bound };
}

}  // namespace

void require_cpu_support(const Qwen2Config & config) {
    if (config.uses_sliding_attention || config.uses_rope_scaling || config.uses_custom_head_width ||
        config.hidden_act != "silu") {
        throw std::invalid_argument("Qwen2 CPU requires full attention, standard RoPE, default head width, and SiLU");
    }
    const auto dense_config = cpu::dense_decoder_config(config, { cpu::NormKind::RmsNorm, config.rms_norm_eps });
    cpu::require_dense_cpu_support(dense_config, "Qwen2");
}

Qwen2Model::Qwen2Model(const Qwen2Config & config, std::span<const TensorView> tensors) :
    decoder_(build_decoder(config, tensors)) {}

DecoderLimits Qwen2Model::limits() const {
    return decoder_.limits();
}

std::unique_ptr<DecoderRequest> Qwen2Model::start_request() const {
    return decoder_.start_request();
}

}  // namespace duckinfer::model::qwen2
