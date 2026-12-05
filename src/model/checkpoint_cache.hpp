#ifndef DUCKINFER_MODEL_CHECKPOINT_CACHE_HPP
#define DUCKINFER_MODEL_CHECKPOINT_CACHE_HPP

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer::storage {
class StagingDirectory;
}

namespace duckinfer::model {

// Reports (0, total) before deletion, then updates after each removed entry, including the model directory.
using CacheRemovalProgress = std::function<void(std::size_t removed, std::size_t total)>;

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

namespace checkpoint_cache {

inline constexpr char          MAIN_REVISION_FILENAME[]             = "main";
inline constexpr char          CONFIG_FILENAME[]                    = "config.json";
inline constexpr char          GENERATION_CONFIG_FILENAME[]         = "generation_config.json";
inline constexpr char          GENERATION_CONFIG_MISSING_FILENAME[] = ".generation_config_missing";
inline constexpr char          WEIGHTS_FILENAME[]                   = "model.safetensors";
inline constexpr char          TOKENIZER_FILENAME[]                 = "tokenizer.json";
inline constexpr char          TOKENIZER_CONFIG_FILENAME[]          = "tokenizer_config.json";
inline constexpr std::uint64_t MAX_GENERATION_CONFIG_BYTES          = 1U << 20U;

struct SnapshotPublication {
    std::filesystem::path path;
    bool                  published_from_staging;
};

std::filesystem::path model_directory(const std::filesystem::path & cache_root, std::string_view model_id);
std::optional<std::filesystem::path> cached_snapshot_path(const std::filesystem::path & model_directory);
std::filesystem::path prepare_snapshot_directory(const std::filesystem::path & staging, std::string_view revision);
bool                  has_checkpoint(const std::filesystem::path & snapshot);
bool                  has_tokenizer(const std::filesystem::path & snapshot);

// Returns the active snapshot if another process published the model first.
SnapshotPublication publish_snapshot(const std::filesystem::path & model_directory,
                                     storage::StagingDirectory &   staging,
                                     const std::filesystem::path & staged_snapshot);
void publish_snapshot_file(const std::filesystem::path & staged, const std::filesystem::path & destination);
void publish_checkpoint_files(const std::filesystem::path & staged, const std::filesystem::path & snapshot);

}  // namespace checkpoint_cache
}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CHECKPOINT_CACHE_HPP
