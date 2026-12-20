#ifndef DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
#define DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP

#include "model/checkpoint.hpp"
#include "model/model_config.hpp"

#include <filesystem>
#include <memory>

namespace duckinfer::cli {

// Open a local directory or resolve a Hugging Face model ID through the checkpoint cache.
// Inspection skips generation defaults. Generation loads them when available.
std::unique_ptr<model::Checkpoint> load_checkpoint(
    const std::filesystem::path &        source,
    const model::CheckpointConfigCheck & check = {}
);

std::unique_ptr<model::Checkpoint> load_generation_checkpoint(
    const std::filesystem::path &        source,
    const model::CheckpointConfigCheck & check = {}
);

// Local pipeline discovery stays offline. Hub IDs still fetch only the root tokenizer.
model::ModelConfig resolve_tokenization_config(const std::filesystem::path & source);

std::filesystem::path resolve_chat_tokenizer_snapshot(const std::filesystem::path & source);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
