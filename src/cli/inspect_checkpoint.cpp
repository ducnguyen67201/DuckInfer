#include "inspect_checkpoint.hpp"

#include "checkpoint_source.hpp"
#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace duckinfer::cli {
namespace {

using Json = nlohmann::json;
using model::TensorDType;

float fp16_value(std::uint32_t bits) {
    const auto sign     = (bits & 0x8000U) << 16U;
    const auto exponent = (bits >> 10U) & 0x1fU;
    const auto fraction = bits & 0x3ffU;
    if (exponent == 0) {
        const auto value = std::ldexp(static_cast<float>(fraction), -24);
        return sign == 0U ? value : -value;
    }
    if (exponent == 0x1fU) {
        return std::bit_cast<float>(sign | 0x7f800000U | (fraction << 13U));
    }

    // The FP32 exponent bias is 127, and the FP16 bias is 15.
    return std::bit_cast<float>(sign | ((exponent + 112U) << 23U) | (fraction << 13U));
}

float tensor_value(const model::TensorView & tensor, std::size_t index) {
    const auto    element_size = model::tensor_element_size(tensor.dtype);
    const auto    bytes        = tensor.bytes.subspan(index * element_size, element_size);
    std::uint32_t bits         = 0;
    for (const auto byte : std::views::reverse(bytes)) {
        bits = (bits << 8U) | std::to_integer<std::uint32_t>(byte);
    }
    switch (tensor.dtype) {
        case TensorDType::BF16:
            // BF16 stores the upper 16 bits of the corresponding IEEE 754 float.
            return std::bit_cast<float>(bits << 16U);
        case TensorDType::FP16:
            return fp16_value(bits);
        case TensorDType::FP32:
            return std::bit_cast<float>(bits);
    }
    throw std::logic_error("Unsupported tensor dtype");
}

Json describe_config(const model::CheckpointConfig & config) {
    using Field = model::CheckpointField;

    return Json{
        { model::checkpoint_field_name(Field::ModelType),             config.model_type              },
        { model::checkpoint_field_name(Field::TorchDType),            config.torch_dtype             },
        { model::checkpoint_field_name(Field::HiddenSize),            config.hidden_size             },
        { model::checkpoint_field_name(Field::IntermediateSize),      config.intermediate_size       },
        { model::checkpoint_field_name(Field::NumHiddenLayers),       config.num_hidden_layers       },
        { model::checkpoint_field_name(Field::NumAttentionHeads),     config.num_attention_heads     },
        { model::checkpoint_field_name(Field::NumKeyValueHeads),      config.num_key_value_heads     },
        { model::checkpoint_field_name(Field::VocabSize),             config.vocab_size              },
        { model::checkpoint_field_name(Field::MaxPositionEmbeddings), config.max_position_embeddings },
        { model::checkpoint_field_name(Field::RmsNormEps),            config.rms_norm_eps            },
        { model::checkpoint_field_name(Field::RopeTheta),             config.rope_theta              },
        { model::checkpoint_field_name(Field::TieWordEmbeddings),     config.tie_word_embeddings     },
    };
}

Json describe_tensor(const model::TensorView & tensor) {
    const auto       elements = tensor.bytes.size() / model::tensor_element_size(tensor.dtype);
    const std::array samples{
        tensor_value(tensor, 0),
        tensor_value(tensor, elements / 2),
        tensor_value(tensor, elements - 1),
    };
    return Json{
        { "name",    tensor.name                                 },
        { "shape",   tensor.shape                                },
        { "dtype",   model::safetensors_dtype_name(tensor.dtype) },
        { "samples", samples                                     },
    };
}

}  // namespace

void inspect_checkpoint(const std::filesystem::path & source, std::ostream & out) {
    const auto checkpoint = load_checkpoint(source);
    auto       tensors    = Json::array();
    for (const auto & tensor : checkpoint->tensors()) {
        tensors.push_back(describe_tensor(tensor));
    }
    out << Json{ { "config", describe_config(checkpoint->config()) }, { "tensors", std::move(tensors) } }.dump()
        << '\n';
}

}  // namespace duckinfer::cli
