#ifndef DUCKINFER_MODEL_PIPELINE_REGISTRY_HPP
#define DUCKINFER_MODEL_PIPELINE_REGISTRY_HPP

#include <nlohmann/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace duckinfer::model {

// A trusted catalog key. A checkpoint cannot name a tokenizer factory or prompt handler.
struct TextProfile {
    std::string name;

    bool operator==(const TextProfile &) const = default;
};

inline const TextProfile PLAIN_TEXT{ "plain" };
inline const TextProfile H3_TEXT{ "h3-text" };

struct PipelineComponent {
    std::string_view name;
    std::string_view library;
    std::string_view class_name;
    std::string_view config_file;
    nlohmann::json   required_fields;
};

// A pipeline can support inspection without providing a text profile or a runnable model.
struct PipelineSpec {
    std::string_view                   class_name;
    std::string_view                   blocks_class_name;
    std::span<const PipelineComponent> components;
    std::optional<TextProfile>         text_profile = std::nullopt;
};

using PipelineRegistry = std::span<const PipelineSpec>;

// The built-in catalog owns static declarations. Tests can supply a separate immutable catalog.
PipelineRegistry pipeline_registry();

const PipelineSpec &
resolve_pipeline(std::string_view class_name, PipelineRegistry registry = pipeline_registry());

}  // namespace duckinfer::model
#endif
