#include "pipeline_registry.hpp"

#include <algorithm>
#include <stdexcept>

namespace duckinfer::model {
namespace {

PipelineComponent diffusers_component(
    std::string_view name,
    std::string_view type,
    std::string_view file = "config.json"
) {
    return { name, "diffusers", type, file, { { "_class_name", type } } };
}

}  // namespace

PipelineRegistry pipeline_registry() {
    static const PipelineComponent h3[] = {
        { "text_encoder",
          "transformers",
          "Qwen3VLForConditionalGeneration",
          "config.json",
          { { "model_type", "qwen3_vl" },
            { "architectures", { "Qwen3VLForConditionalGeneration" } } } },
        // The fast tokenizer uses the base tokenizer's serialized class name.
        { "tokenizer",
          "transformers",
          "Qwen2TokenizerFast",
          "tokenizer_config.json",
          { { "tokenizer_class", "Qwen2Tokenizer" } } },
        { "processor",
          "transformers",
          "Qwen3VLProcessor",
          "preprocessor_config.json",
          { { "processor_class", "Qwen3VLProcessor" } } },
        diffusers_component("vae", "AutoencoderKLMiniMaxH3"),
        diffusers_component("audio_vae", "AutoencoderKLMiniMaxH3Audio"),
        diffusers_component("transformer", "MiniMaxH3Transformer3DModel"),
        diffusers_component("transformer_ref", "MiniMaxH3Transformer3DModel"),
        diffusers_component("scheduler", "MiniMaxH3Scheduler", "scheduler_config.json"),
        diffusers_component("audio_scheduler", "MiniMaxH3Scheduler", "scheduler_config.json"),
    };
    static const PipelineSpec pipelines[] = {
        { "MiniMaxH3ModularPipeline", "MiniMaxH3Blocks", h3, H3_TEXT },
    };
    return pipelines;
}

const PipelineSpec & resolve_pipeline(std::string_view class_name, PipelineRegistry registry) {
    const auto found = std::ranges::find(registry, class_name, &PipelineSpec::class_name);
    if (found == registry.end()) {
        throw std::runtime_error(
            "model_index.json: unsupported pipeline " + nlohmann::json(class_name).dump()
        );
    }
    return *found;
}

}  // namespace duckinfer::model
