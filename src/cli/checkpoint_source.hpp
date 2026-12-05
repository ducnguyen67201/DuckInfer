#ifndef DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
#define DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP

#include "model/checkpoint.hpp"

#include <filesystem>
#include <memory>

namespace duckinfer::cli {

std::unique_ptr<model::Checkpoint> load_checkpoint(const std::filesystem::path &        source,
                                                   const model::CheckpointConfigCheck & check = {});

std::unique_ptr<model::Checkpoint> load_generation_checkpoint(const std::filesystem::path &        source,
                                                              const model::CheckpointConfigCheck & check = {});

std::filesystem::path resolve_tokenizer_file(const std::filesystem::path & source);

std::filesystem::path resolve_chat_tokenizer_snapshot(const std::filesystem::path & source);

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_CHECKPOINT_SOURCE_HPP
