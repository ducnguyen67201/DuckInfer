#ifndef DUCKINFER_MODEL_CHECKPOINT_HPP
#define DUCKINFER_MODEL_CHECKPOINT_HPP

#include "safetensors.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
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

struct CheckpointConfig {
    std::string model_type;
    std::string torch_dtype;
    std::size_t hidden_size;
    std::size_t intermediate_size;
    std::size_t num_hidden_layers;
    std::size_t num_attention_heads;
    std::size_t num_key_value_heads;
    std::size_t vocab_size;
    std::size_t max_position_embeddings;
    double      rms_norm_eps;
    double      rope_theta;
    bool        tie_word_embeddings;
};

// Owns a local checkpoint's config and host weight buffer. Tensor views borrow
// their bytes from this object.
class Checkpoint {
  public:
    explicit Checkpoint(const std::filesystem::path & directory);

    static void validate_config(const std::filesystem::path & path);

    const CheckpointConfig &    config() const;
    std::span<const TensorView> tensors() const;

  private:
    struct ResolvedConfig;

    static ResolvedConfig read_config(const std::filesystem::path & path);
    Checkpoint(const std::filesystem::path & directory, ResolvedConfig resolved);

    CheckpointConfig config_;
    SafetensorsFile  weights_;
};

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CHECKPOINT_HPP
