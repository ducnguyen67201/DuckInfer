#ifndef DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
#define DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP

#include "model/checkpoint.hpp"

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

// Plain tokenization needs tokenizer.json. Chat also needs the snapshot's template settings.
std::filesystem::path resolve_tokenizer_file(const std::filesystem::path & source);

std::filesystem::path resolve_chat_tokenizer_snapshot(const std::filesystem::path & source);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
