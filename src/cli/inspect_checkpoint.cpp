#include "inspect_checkpoint.hpp"

#include "checkpoint_source.hpp"
#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"

#include <array>
#include <cstddef>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>
#include <utility>
#include <variant>

namespace duckinfer::cli {
namespace {

using Json = nlohmann::json;

template <typename Config> Json describe_config(const Config & config) {
    using Field = model::CheckpointField;

    return Json{
        { model::checkpoint_field_name(Field::ModelType), Config::MODEL_TYPE },
        { model::checkpoint_field_name(Field::TorchDType), config.torch_dtype },
        { model::checkpoint_field_name(Field::HiddenSize), config.hidden_size },
        { model::checkpoint_field_name(Field::IntermediateSize), config.intermediate_size },
        { model::checkpoint_field_name(Field::NumHiddenLayers), config.num_hidden_layers },
        { model::checkpoint_field_name(Field::NumAttentionHeads), config.num_attention_heads },
        { model::checkpoint_field_name(Field::NumKeyValueHeads), config.num_key_value_heads },
        { model::checkpoint_field_name(Field::VocabSize), config.vocab_size },
        { model::checkpoint_field_name(Field::MaxPositionEmbeddings),
          config.max_position_embeddings },
        { model::checkpoint_field_name(Field::RmsNormEps), config.rms_norm_eps },
        { model::checkpoint_field_name(Field::RopeTheta), config.rope_theta },
        { model::checkpoint_field_name(Field::TieWordEmbeddings), config.tie_word_embeddings },
    };
}

Json describe_tensor(const model::TensorView & tensor) {
    const auto       elements = tensor.bytes.size() / model::tensor_element_size(tensor.dtype);
    const std::array samples{
        model::tensor_value(tensor, 0),
        model::tensor_value(tensor, elements / 2),
        model::tensor_value(tensor, elements - 1),
    };
    return Json{
        { "name", tensor.name },
        { "shape", tensor.shape },
        { "dtype", model::safetensors_dtype_name(tensor.dtype) },
        { "samples", samples },
    };
}

}  // namespace

void inspect_checkpoint(const std::filesystem::path & source, std::ostream & out) {
    const auto checkpoint = load_checkpoint(source);
    auto       tensors    = Json::array();
    for (const auto & tensor : checkpoint->tensors()) {
        tensors.push_back(describe_tensor(tensor));
    }
    const auto config = std::visit(
        [](const auto & family) {
            return describe_config(family);
        },
        checkpoint->family_config()
    );
    out << Json{ { "config", config }, { "tensors", std::move(tensors) } }.dump() << '\n';
}

}  // namespace duckinfer::cli
