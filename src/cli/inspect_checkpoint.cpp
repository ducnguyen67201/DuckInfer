#include "inspect_checkpoint.hpp"

#include "arguments.hpp"
#include "checkpoint_source.hpp"
#include "model/checkpoint.hpp"
#include "model/safetensors.hpp"
#include "model/tensor_index.hpp"
#include "model/weight_store.hpp"
#include "pipeline_registry.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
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
    const auto elements = tensor.bytes.size() / model::tensor_element_size(tensor.dtype);
    auto       samples  = Json::array();
    if (elements != 0) {
        samples = { model::tensor_value(tensor, 0),
                    model::tensor_value(tensor, elements / 2),
                    model::tensor_value(tensor, elements - 1) };
    }
    return Json{
        { "name", tensor.name },
        { "shape", tensor.shape },
        { "dtype", model::safetensors_dtype_name(tensor.dtype) },
        { "samples", samples },
    };
}

namespace fs = std::filesystem;

constexpr std::streamoff MAX_METADATA_BYTES = 1U << 20U;

// Only catalog paths reach the filesystem. Check the folder and file separately
// because a regular file can still have a symlink as its parent.
Json read_metadata(const fs::path & root, const fs::path & relative) {
    const auto      path     = root / relative;
    const auto      filename = relative.generic_string();
    std::error_code error;
    if ((relative.has_parent_path() &&
         !fs::is_directory(fs::symlink_status(path.parent_path(), error))) ||
        !fs::is_regular_file(fs::symlink_status(path, error))) {
        if (error) {
            throw std::runtime_error("Could not access " + filename + ": " + error.message());
        }
        throw std::runtime_error("Expected a regular file without symlinks: " + filename);
    }

    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("Could not open metadata file " + filename);
    }
    const auto size = static_cast<std::streamoff>(input.tellg());
    if (size < 0) {
        throw std::runtime_error("Could not determine size of " + filename);
    }
    if (size > MAX_METADATA_BYTES) {
        throw std::runtime_error(filename + " exceeds the 1 MiB metadata size limit");
    }

    std::string contents(static_cast<std::size_t>(size), '\0');
    if (!input.seekg(0) || !input.read(contents.data(), static_cast<std::streamsize>(size))) {
        throw std::runtime_error("Could not read metadata file " + filename);
    }
    auto data = Json::parse(contents, nullptr, false);
    if (data.is_discarded()) {
        throw std::runtime_error("Invalid JSON in " + filename);
    }
    if (!data.is_object()) {
        throw std::runtime_error("Expected a JSON object in " + filename);
    }
    return data;
}

void check_declaration(
    const Json &                     index,
    const model::PipelineComponent & spec,
    const std::string &              config_path
) {
    const auto entry = index.find(spec.name);
    const auto diagnostic =
        "model_index.json: " + std::string(spec.name) + " (" + config_path + "): ";
    if (entry == index.end() || !entry->is_array() || entry->size() != 3 ||
        !entry->at(2).is_object()) {
        throw std::runtime_error(diagnostic + "expected [library, class, options]");
    }
    const auto & options = entry->at(2);
    const Json   type    = Json::array({ spec.library, spec.class_name });
    if (entry->at(0) != spec.library || entry->at(1) != spec.class_name ||
        (options.contains("type_hint") && options.at("type_hint") != type)) {
        throw std::runtime_error(diagnostic + "expected library and class " + type.dump());
    }
    if (!options.contains("subfolder") || options.at("subfolder") != spec.name) {
        throw std::runtime_error(
            diagnostic + "expected subfolder '" + std::string(spec.name) + "'"
        );
    }
    if (options.contains("variant") && !options.at("variant").is_null()) {
        throw std::runtime_error(diagnostic + "unsupported variant");
    }
}

void describe_index(Json & report, const model::TensorIndex & index) {
    report["index_checked"]   = index.weight_map_checked;
    report["headers_checked"] = true;
    report["shard_count"]     = index.shard_count;
    report["tensor_count"]    = index.tensors.size();
    report["declared_bytes"]  = index.declared_bytes ? Json(*index.declared_bytes) : Json(nullptr);
    report["weight_bytes"]    = index.weight_bytes;
    report["metadata_bytes_requested"] = index.metadata_bytes_requested;
    report["payload_bytes_requested"]  = index.payload_bytes_requested;
}

void sample_tensor(Json & report, model::WeightStore & store, std::string_view name) {
    const auto   lease    = store.acquire(name);
    const auto & view     = lease.view();
    const auto & entry    = store.index().tensors.at(view.name);
    auto         tensor   = describe_tensor(view);
    tensor["shard"]       = entry.shard;
    tensor["file_offset"] = entry.file_offset;
    tensor["byte_length"] = entry.length;
    report["tensor"]      = std::move(tensor);
}

void add_component_index(
    Json &                      report,
    const model::PipelineSpec & definition,
    const ComponentArguments &  arguments
) {
    const auto components = definition.components;
    const auto spec =
        std::ranges::find(components, arguments.component, &model::PipelineComponent::name);
    if (spec == components.end() || !spec->indexed_safetensors) {
        throw std::runtime_error(
            "Unsupported weight component: " + std::string(arguments.component)
        );
    }
    report["component"]  = spec->name;
    const auto directory = arguments.source / spec->name;
    if (arguments.tensor) {
        auto store =
            model::WeightStore::open(directory, arguments.max_tensor_bytes, *arguments.tensor);
        describe_index(report, store.index());
        sample_tensor(report, store, *arguments.tensor);
        report["max_tensor_bytes"]        = arguments.max_tensor_bytes;
        report["payload_bytes_requested"] = store.payload_bytes_requested();
        report["peak_weight_bytes"]       = store.peak_bytes();
        report["live_weight_bytes"]       = store.live_bytes();
    } else {
        describe_index(report, model::read_tensor_index(directory));
    }
}

Json pipeline_report(const fs::path & source, const ComponentArguments * component) {
    const auto index = read_metadata(source, "model_index.json");
    if (!index.contains("_class_name") || !index.at("_class_name").is_string()) {
        throw std::runtime_error("model_index.json: expected string _class_name");
    }
    const auto pipeline   = index.at("_class_name").get<std::string>();
    const auto definition = model::resolve_pipeline(pipeline);
    if (!index.contains("_blocks_class_name") ||
        index.at("_blocks_class_name") != definition.blocks_class_name) {
        throw std::runtime_error(
            "model_index.json: expected _blocks_class_name = " +
            std::string(definition.blocks_class_name)
        );
    }
    auto components = Json::object();
    for (const auto & spec : definition.components) {
        const auto relative = fs::path(spec.name) / spec.config_file;
        const auto path     = relative.generic_string();
        check_declaration(index, spec, path);
        const auto config = read_metadata(source, relative);
        for (const auto & [field, expected] : spec.required_fields.items()) {
            if (!config.contains(field) || config.at(field) != expected) {
                throw std::runtime_error(path + ": expected " + field + " = " + expected.dump());
            }
        }
        components[spec.name] =
            Json{ { "library", spec.library }, { "class", spec.class_name }, { "config", path } };
    }
    for (const auto & [name, value] : index.items()) {
        if (!components.contains(name) && name != "_class_name" && name != "_blocks_class_name" &&
            name != "_diffusers_version") {
            throw std::runtime_error("model_index.json: unknown component " + Json(name).dump());
        }
    }
    Json report{ { "pipeline", pipeline },
                 { "components", std::move(components) },
                 { "weights_verified", false },
                 { "inference_supported", false } };
    if (component) {
        add_component_index(report, definition, *component);
    }
    return report;
}
}  // namespace

void inspect_pipeline_metadata(const fs::path & source, std::ostream & out) {
    out << pipeline_report(source, nullptr).dump() << '\n';
}

void inspect_pipeline_component(const ComponentArguments & arguments, std::ostream & out) {
    out << pipeline_report(arguments.source, &arguments).dump() << '\n';
}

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
