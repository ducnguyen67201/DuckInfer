#ifndef DUCKINFER_MODEL_CHECKPOINT_HPP
#define DUCKINFER_MODEL_CHECKPOINT_HPP

#include "family_config.hpp"
#include "safetensors.hpp"
#include "sampling/sampling_config.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>

namespace duckinfer::model {

// Shared field names let checkpoint readers and inspectors refer to the same JSON keys.
enum class CheckpointField : std::uint8_t {
    ModelType,
    TorchDType,
    HiddenSize,
    IntermediateSize,
    NumHiddenLayers,
    NumAttentionHeads,
    NumKeyValueHeads,
    VocabSize,
    MaxPositionEmbeddings,
    RmsNormEps,
    RopeTheta,
    TieWordEmbeddings,
};

std::string_view checkpoint_field_name(CheckpointField field);

// A caller can reject an unsupported model after parsing config.json, before loading weights.
using CheckpointConfigCheck = std::function<void(const FamilyConfig &)>;

// The Read mode loads sampling defaults from generation_config.json when the file exists.
enum class GenerationDefaultsMode : std::uint8_t {
    Skip,
    Read
};

// Owns a local checkpoint's config and host weight buffer. Tensor views borrow
// their bytes from this object.
class Checkpoint {
  public:
    explicit Checkpoint(
        const std::filesystem::path & directory,
        const CheckpointConfigCheck & check    = {},
        GenerationDefaultsMode        defaults = GenerationDefaultsMode::Skip
    );

    // Check individual JSON files before downloading or opening the weight file.
    static void
    validate_config(const std::filesystem::path & path, const CheckpointConfigCheck & check = {});
    static void validate_generation_defaults(const std::filesystem::path & path);

    std::string_view            model_type() const;
    const FamilyConfig &        family_config() const;
    const SamplingConfig &      generation_defaults() const;
    std::span<const TensorView> tensors() const;

  private:
    struct ResolvedConfig;

    static ResolvedConfig
    read_config(const std::filesystem::path & path, const CheckpointConfigCheck & check);
    Checkpoint(
        const std::filesystem::path & directory,
        ResolvedConfig                resolved,
        GenerationDefaultsMode        defaults
    );

    FamilyConfig    config_;
    SamplingConfig  generation_defaults_;
    SafetensorsFile weights_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CHECKPOINT_HPP
