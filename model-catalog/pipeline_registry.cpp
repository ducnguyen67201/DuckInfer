#include "pipeline_registry.hpp"

#include <cstdint>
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

PipelineSpec resolve_pipeline(std::string_view class_name) {
    if (class_name != "MiniMaxH3ModularPipeline") {
        throw std::runtime_error(
            "model_index.json: unsupported pipeline " + nlohmann::json(class_name).dump()
        );
    }
    static const PipelineComponent h3[] = {
        { "text_encoder",
          "transformers",
          "Qwen3VLForConditionalGeneration",
          "config.json",
          { { "model_type", "qwen3_vl" },
            { "architectures", { "Qwen3VLForConditionalGeneration" } } },
          true },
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

    // Counts from the pinned MiniMax H3 tokenizer.json, before the config-only markers.
    constexpr std::uint32_t H3_BASE_VOCAB_SIZE       = 151'643;
    constexpr std::uint32_t H3_EXISTING_ADDED_TOKENS = 26;

    static constexpr std::string_view MARKERS[] = {
        "<d>",
        "</d>",
        "<|cutoff|>",
        "<|lyrics_start|>",
        "<|lyrics_end|>",
        "<|caption_start|>",
        "<|caption_end|>",
    };
    return {
        .blocks_class_name = "MiniMaxH3Blocks",
        .components        = h3,
        .first_marker_id   = H3_BASE_VOCAB_SIZE + H3_EXISTING_ADDED_TOKENS,
        .tokenizer_markers = MARKERS,
    };
}
}  // namespace duckinfer::model
