#ifndef DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP
#define DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP

#include "checkpoint.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::model {

using CheckpointDownload = std::function<
    void(std::string_view url, const std::filesystem::path & destination, std::optional<std::uint64_t> max_bytes)>;

// Reports (0, total) before deletion, then updates after each removed entry, including the model directory.
using CacheRemovalProgress = std::function<void(std::size_t removed, std::size_t total)>;

struct CheckpointSnapshot {
    std::unique_ptr<Checkpoint> checkpoint;
    std::filesystem::path       snapshot_path;
};

struct CachedModel {
    std::string              model_id;
    std::vector<std::string> revisions;
    std::uintmax_t           size_bytes;
};

bool                  is_hugging_face_model_id(std::string_view source);
std::filesystem::path default_checkpoint_cache();

std::vector<CachedModel> list_cached_models(const std::filesystem::path & cache_root);
bool                     remove_cached_model(std::string_view              model_id,
                                             const std::filesystem::path & cache_root,
                                             const CacheRemovalProgress &  on_progress = {});

CheckpointSnapshot load_hugging_face_checkpoint(std::string_view              repo_id,
                                                const std::filesystem::path & cache_root,
                                                const CheckpointDownload &    download);

}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_HUGGING_FACE_CHECKPOINT_HPP
