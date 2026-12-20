#include "model_config.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <ios>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <system_error>

namespace duckinfer::model {
namespace {

using Json   = nlohmann::json;
namespace fs = std::filesystem;

constexpr std::streamoff MAX_METADATA_BYTES = 1U << 20U;

// Only catalog paths reach the filesystem. Check the folder and file separately
// because a regular file can still have a symlink as its parent.
fs::path checked_path(const fs::path & root, const fs::path & relative) {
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

    return path;
}

Json read_metadata(const fs::path & root, const fs::path & relative) {
    const auto    path     = checked_path(root, relative);
    const auto    filename = relative.generic_string();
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
    const Json &              index,
    const PipelineComponent & spec,
    const std::string &       config_path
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

const PipelineSpec & lookup_pipeline(const Json & index, PipelineRegistry registry) {
    if (!index.contains("_class_name") || !index.at("_class_name").is_string()) {
        throw std::runtime_error("model_index.json: expected string _class_name");
    }
    return resolve_pipeline(index.at("_class_name").get_ref<const std::string &>(), registry);
}

}  // namespace

PipelineMetadata::PipelineMetadata(const fs::path & root, PipelineRegistry registry) :
    root_(root),
    index_(read_metadata(root, "model_index.json")),
    spec_(lookup_pipeline(index_, registry)) {
    if (!index_.contains("_blocks_class_name") ||
        index_.at("_blocks_class_name") != spec_.blocks_class_name) {
        throw std::runtime_error(
            "model_index.json: expected _blocks_class_name = " +
            std::string(spec_.blocks_class_name)
        );
    }
}

Json PipelineMetadata::read_component(const PipelineComponent & component) const {
    const auto relative = fs::path(component.name) / component.config_file;
    const auto path     = relative.generic_string();
    check_declaration(index_, component, path);
    auto config = read_metadata(root_, relative);
    for (const auto & [field, expected] : component.required_fields.items()) {
        if (!config.contains(field) || config.at(field) != expected) {
            throw std::runtime_error(path + ": expected " + field + " = " + expected.dump());
        }
    }
    return config;
}

void PipelineMetadata::reject_unknown_components() const {
    for (const auto & [name, value] : index_.items()) {
        if (name == "_class_name" || name == "_blocks_class_name" || name == "_diffusers_version") {
            continue;
        }
        if (std::ranges::find(spec_.components, name, &PipelineComponent::name) ==
            spec_.components.end()) {
            throw std::runtime_error("model_index.json: unknown component " + Json(name).dump());
        }
    }
}

std::filesystem::path ModelConfig::checked_pipeline_vocabulary() const {
    const auto folder = tokenizer_file.parent_path();
    return checked_path(folder.parent_path(), folder.filename() / tokenizer_file.filename());
}

ModelConfig local_tokenization_config(const fs::path & root, PipelineRegistry registry) {
    // symlink_status also sees dangling links. Unreadable declarations must fail closed.
    const auto status = fs::symlink_status(root / "model_index.json");
    if (status.type() == fs::file_type::not_found) {
        return { root / "tokenizer.json", PLAIN_TEXT, {} };
    }

    const PipelineMetadata metadata(root, registry);
    const auto &           pipeline = metadata.spec();
    const auto             component =
        std::ranges::find(pipeline.components, "tokenizer", &PipelineComponent::name);
    if (!pipeline.text_profile || component == pipeline.components.end()) {
        throw std::runtime_error(
            "Tokenization is unsupported for pipeline " + std::string(pipeline.class_name)
        );
    }

    const auto  settings = metadata.read_component(*component);
    ModelConfig config{ root / component->name / "tokenizer.json", *pipeline.text_profile, {} };
    const auto  markers = settings.find("additional_special_tokens");
    if (markers != settings.end()) {
        if (!markers->is_array()) {
            throw std::runtime_error(
                "tokenizer_config.json: expected additional_special_tokens array"
            );
        }
        for (const auto & marker : *markers) {
            if (!marker.is_string() || marker.get_ref<const std::string &>().empty()) {
                throw std::runtime_error(
                    "tokenizer_config.json: expected nonempty additional_special_tokens strings"
                );
            }
            config.additional_special_tokens.push_back(marker.get<std::string>());
        }
    }
    return config;
}

}  // namespace duckinfer::model
