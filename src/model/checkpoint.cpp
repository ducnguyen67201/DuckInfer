#include "checkpoint.hpp"

#include "qwen2_checkpoint.hpp"
#include "safetensors.hpp"

#include <array>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::model {
namespace {

using Json = nlohmann::json;

struct CheckpointHandler {
    std::string_view model_type;
    CheckpointConfig (*read_config)(const Json & config);
    void (*validate_weights)(const CheckpointConfig & config, std::span<const TensorView> weights);
};

constexpr std::array MODEL_REGISTRY{
    CheckpointHandler{ "qwen2", read_qwen2_config, validate_qwen2_weights },
};

const CheckpointHandler & resolve_model(const Json & config) {
    const auto field = config.find(checkpoint_field_name(CheckpointField::ModelType));
    if (field == config.end() || !field->is_string()) {
        throw std::invalid_argument("model_type must be a nonempty string");
    }

    const auto & model_type = field->get_ref<const std::string &>();
    if (model_type.empty()) {
        throw std::invalid_argument("model_type must be a nonempty string");
    }

    for (const auto & handler : MODEL_REGISTRY) {
        if (handler.model_type == model_type) {
            return handler;
        }
    }

    std::string supported_types;
    for (const auto & entry : MODEL_REGISTRY) {
        if (!supported_types.empty()) {
            supported_types += ", ";
        }
        supported_types += entry.model_type;
    }
    throw std::invalid_argument("Unsupported model_type '" + model_type + "'. Supported: " + supported_types);
}

}  // namespace

struct Checkpoint::ResolvedConfig {
    const CheckpointHandler & handler;
    CheckpointConfig          values;
};

Checkpoint::ResolvedConfig Checkpoint::read_config(const std::filesystem::path & path) {
    const auto        encoded_path = path.u8string();
    const std::string filename(encoded_path.begin(), encoded_path.end());
    std::ifstream     file(path);
    if (!file) {
        throw std::runtime_error("Could not open checkpoint config '" + filename + "'");
    }

    try {
        const auto   config  = Json::parse(file);
        const auto & handler = resolve_model(config);
        return ResolvedConfig{ handler, handler.read_config(config) };
    } catch (const Json::exception & error) {
        throw std::runtime_error("Invalid checkpoint config '" + filename + "': " + error.what());
    } catch (const std::invalid_argument & error) {
        throw std::runtime_error("Invalid checkpoint config '" + filename + "': " + error.what());
    }
}

std::string_view checkpoint_field_name(CheckpointField field) {
    switch (field) {
        case CheckpointField::ModelType:
            return "model_type";
        case CheckpointField::TorchDType:
            return "torch_dtype";
        case CheckpointField::HiddenSize:
            return "hidden_size";
        case CheckpointField::IntermediateSize:
            return "intermediate_size";
        case CheckpointField::NumHiddenLayers:
            return "num_hidden_layers";
        case CheckpointField::NumAttentionHeads:
            return "num_attention_heads";
        case CheckpointField::NumKeyValueHeads:
            return "num_key_value_heads";
        case CheckpointField::VocabSize:
            return "vocab_size";
        case CheckpointField::MaxPositionEmbeddings:
            return "max_position_embeddings";
        case CheckpointField::RmsNormEps:
            return "rms_norm_eps";
        case CheckpointField::RopeTheta:
            return "rope_theta";
        case CheckpointField::TieWordEmbeddings:
            return "tie_word_embeddings";
    }
    throw std::logic_error("Unknown checkpoint field");
}

Checkpoint::Checkpoint(const std::filesystem::path & directory) :
    Checkpoint(directory, read_config(directory / "config.json")) {}

Checkpoint::Checkpoint(const std::filesystem::path & directory, ResolvedConfig resolved) :
    config_(std::move(resolved.values)),
    weights_(directory / "model.safetensors") {
    resolved.handler.validate_weights(config_, weights_.tensors());
}

const CheckpointConfig & Checkpoint::config() const {
    return config_;
}

std::span<const TensorView> Checkpoint::tensors() const {
    return weights_.tensors();
}

}  // namespace duckinfer::model
