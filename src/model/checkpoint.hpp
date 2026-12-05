#ifndef DUCKINFER_MODEL_CHECKPOINT_HPP
#define DUCKINFER_MODEL_CHECKPOINT_HPP

#include "family_config.hpp"
#include "safetensors.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>

namespace duckinfer::model {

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

using CheckpointConfigCheck = std::function<void(const FamilyConfig &)>;

// Owns a local checkpoint's config and host weight buffer. Tensor views borrow
// their bytes from this object.
class Checkpoint {
  public:
    explicit Checkpoint(const std::filesystem::path & directory, const CheckpointConfigCheck & check = {});

    static void validate_config(const std::filesystem::path & path, const CheckpointConfigCheck & check = {});

    std::string_view            model_type() const;
    const FamilyConfig &        family_config() const;
    std::span<const TensorView> tensors() const;

  private:
    struct ResolvedConfig;

    static ResolvedConfig read_config(const std::filesystem::path & path, const CheckpointConfigCheck & check);
    Checkpoint(const std::filesystem::path & directory, ResolvedConfig resolved);

    FamilyConfig    config_;
    SafetensorsFile weights_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CHECKPOINT_HPP
