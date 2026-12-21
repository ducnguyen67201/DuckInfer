#include "checkpoint_cache.hpp"

#include "storage/filesystem.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <optional>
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

constexpr std::string_view MODEL_KEY_PREFIX    = "models--";
constexpr std::string_view MODEL_KEY_SEPARATOR = "--";
constexpr std::string_view SNAPSHOTS_DIRECTORY = "snapshots";
constexpr std::size_t      REVISION_LENGTH     = 40;

bool valid_repo_component(std::string_view component) {
    if (component.empty() || component.size() > 96 || component.starts_with('.') ||
        component.starts_with('-') || component.ends_with('.') || component.ends_with('-') ||
        component.find("..") != std::string_view::npos ||
        component.find("--") != std::string_view::npos) {
        return false;
    }

    return std::ranges::all_of(component, [](char character) {
        return (character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z') ||
               (character >= '0' && character <= '9') || character == '_' || character == '-' ||
               character == '.';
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

    auto model_id = std::string(key.substr(0, separator)) + '/' +
                    std::string(key.substr(separator + MODEL_KEY_SEPARATOR.size()));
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

std::string_view checked_revision(std::string_view revision) {
    if (!valid_revision(revision)) {
        throw std::runtime_error("Expected a full Hugging Face checkpoint commit hash");
    }
    return revision;
}

std::optional<std::string> read_revision_reference(const fs::path & reference) {
    std::ifstream input(reference);
    if (!input && !fs::exists(reference)) {
        return std::nullopt;
    }

    std::array<char, REVISION_LENGTH + 2> contents{};
    input.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!input.is_open() || input.bad()) {
        throw std::runtime_error(
            "Could not read the cached Hugging Face checkpoint revision: " +
            storage::path_to_utf8(reference)
        );
    }
    return std::string(contents.data(), static_cast<std::size_t>(input.gcount()));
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

    const auto reference = entry.path() / checkpoint_cache::MAIN_REVISION_FILENAME;
    if (!fs::is_regular_file(fs::symlink_status(reference)) ||
        !fs::is_directory(fs::symlink_status(entry.path() / SNAPSHOTS_DIRECTORY))) {
        return false;
    }

    const auto contents = read_revision_reference(reference);
    if (!contents.has_value()) {
        return false;
    }

    std::string_view revision = contents.value();
    if (revision.ends_with('\n')) {
        revision.remove_suffix(1);
    }
    return valid_revision(revision);
}

std::vector<std::string> cached_revisions(const fs::path & model_directory) {
    std::vector<std::string> revisions;
    for (const auto & snapshot : fs::directory_iterator(model_directory / SNAPSHOTS_DIRECTORY)) {
        auto revision = storage::path_to_utf8(snapshot.path().filename());
        if (valid_revision(revision) && fs::is_directory(snapshot.symlink_status()) &&
            (checkpoint_cache::has_checkpoint(snapshot.path()) ||
             checkpoint_cache::has_tokenizer(snapshot.path()))) {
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

void remove_with_progress(
    const fs::path &             model_directory,
    const CacheRemovalProgress & on_progress
) {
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
    return separator != std::string_view::npos &&
           valid_repo_component(source.substr(0, separator)) &&
           valid_repo_component(source.substr(separator + 1));
}

fs::path default_checkpoint_cache() {
    if (const auto cache = storage::environment_path("DUCKINFER_CACHE_DIR")) {
        return *cache;
    }
#ifdef _WIN32
    if (const auto local_app_data = storage::environment_path("LOCALAPPDATA")) {
        return *local_app_data / "DuckInfer" / "Cache";
    }
#elif defined(__APPLE__)
    if (const auto home = storage::environment_path("HOME")) {
        return *home / "Library" / "Caches" / "DuckInfer";
    }
#else
    if (const auto cache = storage::environment_path("XDG_CACHE_HOME")) {
        return *cache / "duckinfer";
    }
    if (const auto home = storage::environment_path("HOME")) {
        return *home / ".cache" / "duckinfer";
    }
#endif
    throw std::runtime_error(
        "Could not find a user cache directory. Set DUCKINFER_CACHE_DIR to a writable path"
    );
}

std::vector<CachedModel> list_cached_models(const fs::path & cache_root) {
    std::vector<CachedModel> models;
    for (const auto & entry : cache_entries(cache_root)) {
        try {
            auto model_id = model_id_from_key(storage::path_to_utf8(entry.path().filename()));
            if (!model_id || !is_managed_cache_entry(entry)) {
                continue;
            }

            auto revisions = cached_revisions(entry.path());
            if (!revisions.empty()) {
                models.push_back(
                    { std::move(*model_id), std::move(revisions), cache_size_bytes(entry.path()) }
                );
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

bool remove_cached_model(
    std::string_view             model_id,
    const fs::path &             cache_root,
    const CacheRemovalProgress & on_progress
) {
    const fs::path model_key = model_cache_key(model_id);
    for (const auto & entry : cache_entries(cache_root)) {
        // Match the directory entry's spelling even on case-insensitive filesystems.
        if (entry.path().filename() != model_key || !is_managed_cache_entry(entry)) {
            continue;
        }

        // Unpublish before deleting files so a new inspection cannot open a partially removed cache entry.
        const storage::StagingDirectory staging(cache_root, ".remove-");
        const auto                      staged_model = staging.path() / model_key;
        std::error_code                 error;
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

namespace checkpoint_cache {

fs::path model_directory(const fs::path & cache_root, std::string_view model_id) {
    return cache_root / model_cache_key(model_id);
}

std::optional<fs::path> cached_snapshot_path(const fs::path & model_directory) {
    const auto contents = read_revision_reference(model_directory / MAIN_REVISION_FILENAME);
    if (!contents.has_value()) {
        return std::nullopt;
    }

    const std::string_view reference = contents.value();
    const auto             revision  = checked_revision(reference.substr(0, reference.find('\n')));
    return model_directory / SNAPSHOTS_DIRECTORY / revision;
}

void validate_pinned_snapshot(
    const fs::path & cache_root,
    std::string_view model_id,
    const fs::path & snapshot
) {
    try {
        const auto revision = storage::path_to_utf8(snapshot.filename());
        const auto expected = model_directory(fs::canonical(cache_root), model_id) /
                              SNAPSHOTS_DIRECTORY / checked_revision(revision);
        if (fs::canonical(snapshot) == expected && fs::is_directory(snapshot)) {
            return;
        }
    } catch (const std::runtime_error & error) {
        throw std::invalid_argument(std::string("Invalid pinned snapshot: ") + error.what());
    }
    throw std::invalid_argument("Pinned snapshot does not match the model cache directory");
}

fs::path prepare_snapshot_directory(const fs::path & staging, std::string_view revision) {
    auto snapshot = staging / SNAPSHOTS_DIRECTORY / checked_revision(revision);
    fs::create_directories(snapshot);

    std::ofstream reference(staging / MAIN_REVISION_FILENAME);
    reference << revision << '\n';
    reference.close();
    if (!reference) {
        throw std::runtime_error("Could not write the cached Hugging Face checkpoint revision");
    }
    return snapshot;
}

bool has_checkpoint(const fs::path & snapshot) {
    return fs::is_regular_file(fs::symlink_status(snapshot / CONFIG_FILENAME)) &&
           fs::is_regular_file(fs::symlink_status(snapshot / WEIGHTS_FILENAME));
}

bool has_tokenizer(const fs::path & snapshot) {
    return fs::is_regular_file(fs::symlink_status(snapshot / TOKENIZER_FILENAME));
}

SnapshotPublication publish_snapshot(
    const fs::path &            model_directory,
    storage::StagingDirectory & staging,
    const fs::path &            staged_snapshot
) {
    auto       destination = model_directory / staged_snapshot.lexically_relative(staging.path());
    const auto error       = staging.publish(model_directory);
    if (!error) {
        return { std::move(destination), true };
    }

    // A concurrent download may have published this model while the files were staged.
    auto published = cached_snapshot_path(model_directory);
    if (!published.has_value()) {
        throw fs::filesystem_error(
            "Could not publish the model cache snapshot",
            model_directory,
            error
        );
    }
    return { std::move(published.value()), false };
}

void publish_snapshot_file(const fs::path & staged, const fs::path & destination) {
    if (fs::is_regular_file(fs::symlink_status(destination))) {
        return;
    }

    std::error_code error;
    fs::rename(staged, destination, error);
    if (error && !fs::is_regular_file(fs::symlink_status(destination))) {
        throw fs::filesystem_error("Could not publish a checkpoint file", destination, error);
    }
}

void publish_checkpoint_files(const fs::path & staged, const fs::path & snapshot) {
    // Publish the weights last so a cache reader sees the matching config first.
    publish_snapshot_file(staged / CONFIG_FILENAME, snapshot / CONFIG_FILENAME);
    for (const auto * optional_file :
         { GENERATION_CONFIG_FILENAME, GENERATION_CONFIG_MISSING_FILENAME }) {
        if (fs::is_regular_file(fs::symlink_status(staged / optional_file))) {
            publish_snapshot_file(staged / optional_file, snapshot / optional_file);
        }
    }
    publish_snapshot_file(staged / WEIGHTS_FILENAME, snapshot / WEIGHTS_FILENAME);
}

}  // namespace checkpoint_cache
}  // namespace duckinfer::model
