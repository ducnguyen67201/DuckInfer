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

// The caller supplies the file downloader, which must respect any byte limit.
using CheckpointDownload = std::function<void(
    std::string_view              url,
    const std::filesystem::path & destination,
    std::optional<std::uint64_t>  max_bytes
)>;

// Cache a missing generation config only for NotFound. Unavailable allows a later retry.
enum class OptionalDownloadStatus : std::uint8_t {
    Downloaded,
    NotFound,
    Unavailable
};
using OptionalCheckpointDownload = std::function<OptionalDownloadStatus(
    std::string_view              url,
    const std::filesystem::path & destination,
    std::uint64_t                 max_bytes
)>;

// The loaded weights and their on-disk snapshot belong to the same repository revision.
struct CheckpointSnapshot {
    std::unique_ptr<Checkpoint> checkpoint;
    std::filesystem::path       snapshot_path;
};

// Reuse the cached revision or resolve main on the first download. Supplying the optional
// downloader also enables reading sampling defaults from the cache.
CheckpointSnapshot load_hugging_face_checkpoint(
    std::string_view                   repo_id,
    const std::filesystem::path &      cache_root,
    const CheckpointDownload &         download,
    const CheckpointConfigCheck &      check                      = {},
    const OptionalCheckpointDownload & download_generation_config = {}
);

// Return the tokenizer.json file path, fetching it independently of the weights.
std::filesystem::path load_hugging_face_tokenizer(
    std::string_view              repo_id,
    const std::filesystem::path & cache_root,
    const CheckpointDownload &    download
);

// Chat needs the directory containing both tokenizer.json and tokenizer_config.json.
// Supply the engine's snapshot to keep both files on its loaded revision even if main moves.
std::filesystem::path load_hugging_face_chat_tokenizer_snapshot(
    std::string_view              repo_id,
    const std::filesystem::path & cache_root,
    const CheckpointDownload &    download,
    const std::filesystem::path & pinned_snapshot = {}
);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP
