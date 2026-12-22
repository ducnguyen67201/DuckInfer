#ifndef DUCKINFER_MODEL_PIPELINE_REGISTRY_HPP
#define DUCKINFER_MODEL_PIPELINE_REGISTRY_HPP

#include <cstdint>
#include <nlohmann/json.hpp>
#include <span>
#include <string_view>

namespace duckinfer::model {

// Metadata contracts only. A registered pipeline has no decoder or weight handler.
struct PipelineComponent {
    std::string_view name;
    std::string_view library;
    std::string_view class_name;
    std::string_view config_file;
    nlohmann::json   required_fields;
    // Only explicitly registered components support a model.safetensors.index.json weight map.
    bool             indexed_safetensors = false;
};

struct PipelineSpec {
    std::string_view                   blocks_class_name;
    std::span<const PipelineComponent> components;
    // Ordered suffix of additional_special_tokens absent from the base tokenizer.
    std::uint32_t                      first_marker_id = 0;
    std::span<const std::string_view>  tokenizer_markers{};
};

// Resolve the expected blocks class and component mappings for model_index.json.
PipelineSpec resolve_pipeline(std::string_view class_name);

}  // namespace duckinfer::model
#endif
