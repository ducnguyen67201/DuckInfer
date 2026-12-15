#ifndef DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP
#define DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP

#include "checkpoint.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>

namespace duckinfer::model {

using CheckpointDownload = std::function<
    void(std::string_view url, const std::filesystem::path & destination, std::optional<std::uint64_t> max_bytes)>;

enum class OptionalDownloadStatus : std::uint8_t {
    Downloaded,
    NotFound,
    Unavailable
};
using OptionalCheckpointDownload = std::function<
    OptionalDownloadStatus(std::string_view url, const std::filesystem::path & destination, std::uint64_t max_bytes)>;

struct CheckpointSnapshot {
    std::unique_ptr<Checkpoint> checkpoint;
    std::filesystem::path       snapshot_path;
};

CheckpointSnapshot load_hugging_face_checkpoint(std::string_view                   repo_id,
                                                const std::filesystem::path &      cache_root,
                                                const CheckpointDownload &         download,
                                                const CheckpointConfigCheck &      check                      = {},
                                                const OptionalCheckpointDownload & download_generation_config = {});

std::filesystem::path load_hugging_face_tokenizer(std::string_view              repo_id,
                                                  const std::filesystem::path & cache_root,
                                                  const CheckpointDownload &    download);

std::filesystem::path load_hugging_face_chat_tokenizer_snapshot(std::string_view              repo_id,
                                                                const std::filesystem::path & cache_root,
                                                                const CheckpointDownload &    download);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP
