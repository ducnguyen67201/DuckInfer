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

// Removal starts at (0, total) and counts each deleted entry, including the model directory.
using CacheRemovalProgress = std::function<void(std::size_t removed, std::size_t total)>;

// One local model can have several revisions. The byte count covers its entire directory.
struct CachedModel {
    std::string              model_id;
    std::vector<std::string> revisions;
    std::uintmax_t           size_bytes;
};

// Recognize owner/model IDs and locate the cache root, honoring DUCKINFER_CACHE_DIR.
bool                  is_hugging_face_model_id(std::string_view source);
std::filesystem::path default_checkpoint_cache();

// List managed models or remove all revisions of one exact model ID.
std::vector<CachedModel> list_cached_models(const std::filesystem::path & cache_root);
bool                     remove_cached_model(
                        std::string_view              model_id,
                        const std::filesystem::path & cache_root,
                        const CacheRemovalProgress &  on_progress = {}
                    );

namespace checkpoint_cache {

// The main file names the active revision. Each revision has its own snapshot directory.
inline constexpr char          MAIN_REVISION_FILENAME[]             = "main";
inline constexpr char          CONFIG_FILENAME[]                    = "config.json";
inline constexpr char          GENERATION_CONFIG_FILENAME[]         = "generation_config.json";
inline constexpr char          GENERATION_CONFIG_MISSING_FILENAME[] = ".generation_config_missing";
inline constexpr char          WEIGHTS_FILENAME[]                   = "model.safetensors";
inline constexpr char          TOKENIZER_FILENAME[]                 = "tokenizer.json";
inline constexpr char          TOKENIZER_CONFIG_FILENAME[]          = "tokenizer_config.json";
inline constexpr std::uint64_t MAX_GENERATION_CONFIG_BYTES          = 1U << 20U;

// The active snapshot may come from a concurrent download that finished first.
struct SnapshotPublication {
    std::filesystem::path path;
    bool                  published_from_staging;
};

// Resolve the active snapshot or prepare a new one in a temporary directory.
std::filesystem::path
model_directory(const std::filesystem::path & cache_root, std::string_view model_id);
std::optional<std::filesystem::path> cached_snapshot_path(
    const std::filesystem::path & model_directory
);
// Check the loaded revision against the repository's cache directory without consulting main.
void validate_pinned_snapshot(
    const std::filesystem::path & cache_root,
    std::string_view              model_id,
    const std::filesystem::path & snapshot
);
std::filesystem::path
prepare_snapshot_directory(const std::filesystem::path & staging, std::string_view revision);

// Weights and tokenizer files can arrive independently for the same revision.
bool has_checkpoint(const std::filesystem::path & snapshot);
bool has_tokenizer(const std::filesystem::path & snapshot);

// Returns the active snapshot if another process published the model first.
SnapshotPublication publish_snapshot(
    const std::filesystem::path & model_directory,
    storage::StagingDirectory &   staging,
    const std::filesystem::path & staged_snapshot
);

// Fill missing files in an existing snapshot. Publish the weights after the config.
void publish_snapshot_file(
    const std::filesystem::path & staged,
    const std::filesystem::path & destination
);
void publish_checkpoint_files(
    const std::filesystem::path & staged,
    const std::filesystem::path & snapshot
);

}  // namespace checkpoint_cache
}  // namespace duckinfer::model

#endif  // DUCKINFER_MODEL_CHECKPOINT_CACHE_HPP
