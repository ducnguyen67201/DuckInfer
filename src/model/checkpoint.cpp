#include "checkpoint.hpp"

#include "family_config.hpp"
#include "model_registry.hpp"
#include "safetensors.hpp"
#include "storage/filesystem.hpp"

#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace duckinfer::model {
namespace {

using Json = nlohmann::json;

const std::string & read_model_type(const Json & config) {
    const auto field = config.find(checkpoint_field_name(CheckpointField::ModelType));
    if (field != config.end()) {
        const auto * model_type = field->get_ptr<const std::string *>();
        if (model_type != nullptr && !model_type->empty()) {
            return *model_type;
        }
    }
    throw std::invalid_argument("model_type must be a nonempty string");
}

}  // namespace

struct Checkpoint::ResolvedConfig {
    const CheckpointHandler & handler;
    FamilyConfig              config;
};

Checkpoint::ResolvedConfig Checkpoint::read_config(const std::filesystem::path & path,
                                                   const CheckpointConfigCheck & check) {
    const auto    filename = storage::path_to_utf8(path);
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not open checkpoint config '" + filename + "'");
    }

    auto resolved = [&]() -> ResolvedConfig {
        try {
            const auto   config_json = Json::parse(file);
            const auto & handler     = resolve_checkpoint_handler(read_model_type(config_json));
            return { handler, handler.read_config(config_json) };
        } catch (const Json::exception & error) {
            throw std::runtime_error("Invalid checkpoint config '" + filename + "': " + error.what());
        } catch (const std::invalid_argument & error) {
            throw std::runtime_error("Invalid checkpoint config '" + filename + "': " + error.what());
        }
    }();
    if (check) {
        check(resolved.config);
    }
    return resolved;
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

Checkpoint::Checkpoint(const std::filesystem::path & directory, const CheckpointConfigCheck & check) :
    Checkpoint(directory, read_config(directory / "config.json", check)) {}

void Checkpoint::validate_config(const std::filesystem::path & path, const CheckpointConfigCheck & check) {
    static_cast<void>(read_config(path, check));
}

Checkpoint::Checkpoint(const std::filesystem::path & directory, ResolvedConfig resolved) :
    config_(std::move(resolved.config)),
    weights_(directory / "model.safetensors") {
    resolved.handler.validate_weights(config_, weights_.tensors());
}

std::string_view Checkpoint::model_type() const {
    return std::visit([]<typename Config>(const Config &) { return Config::MODEL_TYPE; }, config_);
}

const FamilyConfig & Checkpoint::family_config() const {
    return config_;
}

std::span<const TensorView> Checkpoint::tensors() const {
    return weights_.tensors();
}

}  // namespace duckinfer::model
