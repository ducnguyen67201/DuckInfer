#include "hugging_face_checkpoint.hpp"

#include "checkpoint.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace duckinfer::model {
namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;

constexpr std::string_view HUB_URL             = "https://huggingface.co";
constexpr std::string_view MODEL_KEY_PREFIX    = "models--";
constexpr std::string_view MODEL_KEY_SEPARATOR = "--";
constexpr std::uint64_t    MAX_METADATA_BYTES  = 1U << 20U;
constexpr int              MAX_TEMP_ATTEMPTS   = 16;
constexpr std::size_t      REVISION_LENGTH     = 40;

class CacheStagingDirectory {
  public:
    CacheStagingDirectory(const fs::path & parent, std::string_view prefix) {
        std::random_device suffix;
        for (int attempt = 0; attempt < MAX_TEMP_ATTEMPTS; ++attempt) {
            path_ = parent / (std::string(prefix) + std::to_string(suffix()));
            if (fs::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("Could not create a temporary directory in the checkpoint cache");
    }

    CacheStagingDirectory(const CacheStagingDirectory &)             = delete;
    CacheStagingDirectory & operator=(const CacheStagingDirectory &) = delete;

    ~CacheStagingDirectory() {
        if (!path_.empty()) {
            std::error_code error;
            fs::remove_all(path_, error);
        }
    }

    const fs::path & path() const { return path_; }

    std::error_code publish(const fs::path & destination) {
        std::error_code error;
        fs::rename(path_, destination, error);
        if (!error) {
            path_.clear();
        }
        return error;
    }

  private:
    fs::path path_;
};

bool valid_repo_component(std::string_view component) {
    if (component.empty() || component.size() > 96 || component.starts_with('.') || component.starts_with('-') ||
        component.ends_with('.') || component.ends_with('-') || component.find("..") != std::string_view::npos ||
        component.find("--") != std::string_view::npos) {
        return false;
    }

    return std::ranges::all_of(component, [](char character) {
        return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
               (character >= '0' && character <= '9') || character == '_' || character == '-' || character == '.';
    });
}

std::string model_cache_key(std::string_view model_id) {
    if (!is_hugging_face_model_id(model_id)) {
        throw std::invalid_argument("Expected a Hugging Face model ID in owner/model form");
    }

    const auto separator = model_id.find('/');
    return std::string(MODEL_KEY_PREFIX) + std::string(model_id.substr(0, separator)) +
           std::string(MODEL_KEY_SEPARATOR) + std::string(model_id.substr(separator + 1));
}

std::optional<std::string> model_id_from_key(std::string_view key) {
    if (!key.starts_with(MODEL_KEY_PREFIX)) {
        return std::nullopt;
    }

    key.remove_prefix(MODEL_KEY_PREFIX.size());
    const auto separator = key.find(MODEL_KEY_SEPARATOR);
    if (separator == std::string_view::npos) {
        return std::nullopt;
    }

    auto model_id =
        std::string(key.substr(0, separator)) + '/' + std::string(key.substr(separator + MODEL_KEY_SEPARATOR.size()));
    if (!is_hugging_face_model_id(model_id)) {
        return std::nullopt;
    }
    return model_id;
}

bool valid_revision(std::string_view revision) {
    const auto is_hex = [](char character) {
        return (character >= 'a' && character <= 'f') || (character >= '0' && character <= '9');
    };
    return revision.size() == REVISION_LENGTH && std::ranges::all_of(revision, is_hex);
}

std::string checked_revision(std::string revision) {
    if (!valid_revision(revision)) {
        throw std::runtime_error("Expected a full Hugging Face checkpoint commit hash");
    }
    return revision;
}

std::optional<std::string> cached_revision(const fs::path & reference) {
    if (!fs::exists(reference)) {
        return std::nullopt;
    }

    std::ifstream input(reference);
    std::string   revision;
    if (!std::getline(input, revision)) {
        throw std::runtime_error("Could not read the cached Hugging Face checkpoint revision");
    }
    return checked_revision(std::move(revision));
}

std::string fetch_revision(std::string_view repo_id, const fs::path & file, const CheckpointDownload & download) {
    const auto url = std::string(HUB_URL) + "/api/models/" + std::string(repo_id) + "/revision/main";
    download(url, file, MAX_METADATA_BYTES);

    std::ifstream input(file);
    try {
        return checked_revision(Json::parse(input).at("sha").get<std::string>());
    } catch (const Json::exception &) {
        throw std::runtime_error("Hugging Face did not return a checkpoint revision for " + std::string(repo_id));
    }
}

void write_revision(const fs::path & reference, const std::string & revision) {
    std::ofstream output(reference);
    output << revision << '\n';
    output.close();
    if (!output) {
        throw std::runtime_error("Could not write the cached Hugging Face checkpoint revision");
    }
}

std::optional<CheckpointSnapshot> load_cached_checkpoint(const fs::path & directory) {
    if (const auto revision = cached_revision(directory / "main")) {
        auto path = directory / "snapshots" / *revision;
        return CheckpointSnapshot{ std::make_unique<Checkpoint>(path), std::move(path) };
    }
    return std::nullopt;
}

CheckpointSnapshot download_snapshot(std::string_view              repo_id,
                                     const CacheStagingDirectory & staging,
                                     const CheckpointDownload &    download) {
    const auto reference = staging.path() / "main";
    const auto revision  = fetch_revision(repo_id, reference, download);
    auto       directory = staging.path() / "snapshots" / revision;
    fs::create_directories(directory);
    const auto base_url = std::string(HUB_URL) + '/' + std::string(repo_id) + "/resolve/" + revision + '/';
    const auto config   = directory / "config.json";
    download(base_url + "config.json", config, MAX_METADATA_BYTES);
    Checkpoint::validate_config(config);
    download(base_url + "model.safetensors", directory / "model.safetensors", std::nullopt);

    auto checkpoint = std::make_unique<Checkpoint>(directory);
    write_revision(reference, revision);
    return { std::move(checkpoint), std::move(directory) };
}

std::optional<fs::path> environment_path(const char * name) {
#ifdef _WIN32
    const auto * value = _wgetenv(fs::path(name).c_str());
#else
    const auto * value = std::getenv(name);
#endif
    if (value != nullptr && *value != 0) {
        return fs::path(value);
    }
    return std::nullopt;
}

std::string filename_utf8(const fs::path & path) {
    const auto name = path.filename().u8string();
    return { name.begin(), name.end() };
}

fs::directory_iterator cache_entries(const fs::path & cache_root) {
    std::error_code        error;
    fs::directory_iterator entries(cache_root, error);
    if (error && error != std::errc::no_such_file_or_directory) {
        throw fs::filesystem_error("Could not read the checkpoint cache", cache_root, error);
    }
    return entries;
}

bool is_managed_cache_entry(const fs::directory_entry & entry) {
    if (!fs::is_directory(entry.symlink_status())) {
        return false;
    }

    const auto reference = entry.path() / "main";
    if (!fs::is_regular_file(fs::symlink_status(reference)) ||
        !fs::is_directory(fs::symlink_status(entry.path() / "snapshots"))) {
        return false;
    }

    // DuckInfer publishes the main revision alongside its snapshot directory.
    std::ifstream input(reference);
    if (!input && !fs::exists(reference)) {
        return false;
    }

    std::array<char, REVISION_LENGTH + 2> contents{};
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input.is_open() || input.bad()) {
        throw std::runtime_error("Could not read the cached Hugging Face checkpoint revision: " + reference.string());
    }

    std::string_view revision(contents.data(), static_cast<std::size_t>(input.gcount()));
    if (revision.ends_with('\n')) {
        revision.remove_suffix(1);
    }
    return valid_revision(revision);
}

std::vector<std::string> cached_revisions(const fs::path & model_directory) {
    std::vector<std::string> revisions;
    for (const auto & snapshot : fs::directory_iterator(model_directory / "snapshots")) {
        auto revision = filename_utf8(snapshot.path());
        if (valid_revision(revision) && fs::is_directory(snapshot.symlink_status()) &&
            fs::is_regular_file(fs::symlink_status(snapshot.path() / "config.json")) &&
            fs::is_regular_file(fs::symlink_status(snapshot.path() / "model.safetensors"))) {
            revisions.push_back(std::move(revision));
        }
    }
    std::ranges::sort(revisions);
    return revisions;
}

std::uintmax_t cache_size_bytes(const fs::path & model_directory) {
    std::uintmax_t size_bytes = 0;
    for (const auto & entry : fs::recursive_directory_iterator(model_directory)) {
        if (fs::is_regular_file(entry.symlink_status())) {
            size_bytes += entry.file_size();
        }
    }
    return size_bytes;
}

void remove_with_progress(const fs::path & model_directory, const CacheRemovalProgress & on_progress) {
    std::vector<fs::path> paths{ model_directory };
    if (fs::is_directory(fs::symlink_status(model_directory))) {
        for (const auto & entry : fs::recursive_directory_iterator(model_directory)) {
            paths.push_back(entry.path());
        }
    }

    const auto  total   = paths.size();
    std::size_t removed = 0;
    on_progress(removed, total);
    // Reverse traversal removes children before their directories.
    for (const auto & path : paths | std::views::reverse) {
        fs::remove(path);
        on_progress(++removed, total);
    }
}

}  // namespace

bool is_hugging_face_model_id(std::string_view source) {
    const auto separator = source.find('/');
    return separator != std::string_view::npos && valid_repo_component(source.substr(0, separator)) &&
           valid_repo_component(source.substr(separator + 1));
}

fs::path default_checkpoint_cache() {
    if (const auto cache = environment_path("DUCKINFER_CACHE_DIR")) {
        return *cache;
    }
#ifdef _WIN32
    if (const auto local_app_data = environment_path("LOCALAPPDATA")) {
        return *local_app_data / "DuckInfer" / "Cache";
    }
#elif defined(__APPLE__)
    if (const auto home = environment_path("HOME")) {
        return *home / "Library" / "Caches" / "DuckInfer";
    }
#else
    if (const auto cache = environment_path("XDG_CACHE_HOME")) {
        return *cache / "duckinfer";
    }
    if (const auto home = environment_path("HOME")) {
        return *home / ".cache" / "duckinfer";
    }
#endif
    throw std::runtime_error("Could not find a user cache directory. Set DUCKINFER_CACHE_DIR to a writable path");
}

std::vector<CachedModel> list_cached_models(const fs::path & cache_root) {
    std::vector<CachedModel> models;
    for (const auto & entry : cache_entries(cache_root)) {
        try {
            auto model_id = model_id_from_key(filename_utf8(entry.path()));
            if (!model_id || !is_managed_cache_entry(entry)) {
                continue;
            }

            auto revisions = cached_revisions(entry.path());
            if (!revisions.empty()) {
                models.push_back({ std::move(*model_id), std::move(revisions), cache_size_bytes(entry.path()) });
            }
        } catch (const fs::filesystem_error & error) {
            if (error.code() != std::errc::no_such_file_or_directory) {
                throw;
            }
        }
    }
    std::ranges::sort(models, {}, &CachedModel::model_id);
    return models;
}

bool remove_cached_model(std::string_view             model_id,
                         const fs::path &             cache_root,
                         const CacheRemovalProgress & on_progress) {
    const fs::path model_key = model_cache_key(model_id);
    for (const auto & entry : cache_entries(cache_root)) {
        // Match the directory entry's spelling even on case-insensitive filesystems.
        if (entry.path().filename() != model_key || !is_managed_cache_entry(entry)) {
            continue;
        }

        // Unpublish before deleting files so a new inspection cannot open a partially removed cache entry.
        const CacheStagingDirectory staging(cache_root, ".remove-");
        const auto                  staged_model = staging.path() / model_key;
        std::error_code             error;
        fs::rename(entry.path(), staged_model, error);
        if (error == std::errc::no_such_file_or_directory) {
            return false;
        }
        if (error) {
            throw fs::filesystem_error("Could not remove the cached model", entry.path(), error);
        }
        if (on_progress) {
            remove_with_progress(staged_model, on_progress);
        } else {
            fs::remove_all(staged_model);
        }
        return true;
    }
    return false;
}

CheckpointSnapshot load_hugging_face_checkpoint(std::string_view           repo_id,
                                                const fs::path &           cache_root,
                                                const CheckpointDownload & download) {
    const auto directory = cache_root / model_cache_key(repo_id);
    if (auto checkpoint = load_cached_checkpoint(directory)) {
        return std::move(*checkpoint);
    }

    fs::create_directories(cache_root);
    CacheStagingDirectory staging(cache_root, ".download-");
    auto                  snapshot       = download_snapshot(repo_id, staging, download);
    const auto            published_path = directory / snapshot.snapshot_path.lexically_relative(staging.path());
    const auto            error          = staging.publish(directory);
    if (!error) {
        snapshot.snapshot_path = published_path;
        return snapshot;
    }

    snapshot.checkpoint.reset();
    if (auto published = load_cached_checkpoint(directory)) {
        return std::move(*published);
    }
    throw fs::filesystem_error("Could not publish the checkpoint snapshot", directory, error);
}

}  // namespace duckinfer::model
