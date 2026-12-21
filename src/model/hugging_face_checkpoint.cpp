#include "hugging_face_checkpoint.hpp"

#include "checkpoint.hpp"
#include "checkpoint_cache.hpp"
#include "storage/filesystem.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::model {
namespace {

namespace fs    = std::filesystem;
namespace cache = checkpoint_cache;
using Json      = nlohmann::json;

constexpr std::string_view HUB_URL             = "https://huggingface.co";
constexpr std::string_view DOWNLOAD_PREFIX     = ".download-";
constexpr std::uint64_t    MAX_METADATA_BYTES  = 1U << 20U;
constexpr std::uint64_t    MAX_TOKENIZER_BYTES = 64U << 20U;

struct LoadCallbacks {
    const CheckpointDownload &         download;
    const CheckpointConfigCheck &      check;
    const OptionalCheckpointDownload & download_generation_config;
};

GenerationDefaultsMode generation_defaults_mode(const LoadCallbacks & callbacks) {
    return callbacks.download_generation_config ? GenerationDefaultsMode::Read :
                                                  GenerationDefaultsMode::Skip;
}

std::string fetch_revision(
    std::string_view           repo_id,
    const fs::path &           file,
    const CheckpointDownload & download
) {
    const auto url =
        std::string(HUB_URL) + "/api/models/" + std::string(repo_id) + "/revision/main";
    download(url, file, MAX_METADATA_BYTES);

    std::ifstream input(file);
    try {
        return Json::parse(input).at("sha").get<std::string>();
    } catch (const Json::exception &) {
        throw std::runtime_error(
            "Hugging Face did not return a checkpoint revision for " + std::string(repo_id)
        );
    }
}

fs::path prepare_download_snapshot(
    std::string_view           repo_id,
    const fs::path &           staging,
    const CheckpointDownload & download
) {
    const auto revision =
        fetch_revision(repo_id, staging / cache::MAIN_REVISION_FILENAME, download);
    return cache::prepare_snapshot_directory(staging, revision);
}

std::string snapshot_url(std::string_view repo_id, const fs::path & snapshot) {
    return std::string(HUB_URL) + '/' + std::string(repo_id) + "/resolve/" +
           snapshot.filename().string() + '/';
}

bool has_generation_config_result(const fs::path & snapshot) {
    return fs::is_regular_file(fs::symlink_status(snapshot / cache::GENERATION_CONFIG_FILENAME)) ||
           fs::is_regular_file(
               fs::symlink_status(snapshot / cache::GENERATION_CONFIG_MISSING_FILENAME)
           );
}

void fetch_generation_config(
    const std::string &                base_url,
    const fs::path &                   snapshot,
    const OptionalCheckpointDownload & download
) {
    std::optional<storage::StagingDirectory> staging;
    OptionalDownloadStatus                   status;
    try {
        staging.emplace(snapshot, DOWNLOAD_PREFIX);
        status = download(
            base_url + cache::GENERATION_CONFIG_FILENAME,
            staging->path() / cache::GENERATION_CONFIG_FILENAME,
            cache::MAX_GENERATION_CONFIG_BYTES
        );
    } catch (const std::runtime_error &) {
        // A usable checkpoint does not depend on the optional download or on a writable cache.
        return;
    }
    if (status != OptionalDownloadStatus::Downloaded &&
        status != OptionalDownloadStatus::NotFound) {
        return;
    }

    const auto * filename = cache::GENERATION_CONFIG_FILENAME;
    if (status == OptionalDownloadStatus::Downloaded) {
        Checkpoint::validate_generation_defaults(staging->path() / filename);
    } else {
        filename = cache::GENERATION_CONFIG_MISSING_FILENAME;
        std::ofstream missing(staging->path() / filename);
        missing << "404\n";
        missing.close();
        if (!missing) {
            return;
        }
    }
    try {
        cache::publish_snapshot_file(staging->path() / filename, snapshot / filename);
    } catch (const fs::filesystem_error &) {
        // A failed optional publish leaves the current cache usable and permits a retry.
        return;
    }
}

std::unique_ptr<Checkpoint> download_checkpoint_files(
    const std::string &   base_url,
    const fs::path &      staging,
    const LoadCallbacks & callbacks
) {
    const auto config = staging / cache::CONFIG_FILENAME;
    callbacks.download(base_url + cache::CONFIG_FILENAME, config, MAX_METADATA_BYTES);
    Checkpoint::validate_config(config, callbacks.check);
    if (callbacks.download_generation_config) {
        fetch_generation_config(base_url, staging, callbacks.download_generation_config);
    }
    callbacks.download(
        base_url + cache::WEIGHTS_FILENAME,
        staging / cache::WEIGHTS_FILENAME,
        std::nullopt
    );
    return std::make_unique<Checkpoint>(
        staging,
        CheckpointConfigCheck{},
        generation_defaults_mode(callbacks)
    );
}

void download_tokenizer_file(
    const std::string &        base_url,
    const fs::path &           file,
    const CheckpointDownload & download
) {
    download(base_url + cache::TOKENIZER_FILENAME, file, MAX_TOKENIZER_BYTES);

    std::ifstream input(file, std::ios::binary);
    const auto    json = Json::parse(input, nullptr, false);
    if (!json.contains("model") || !json.at("model").is_object()) {
        throw std::runtime_error(
            "Hugging Face did not return a tokenizer.json with a tokenizer model"
        );
    }
}

CheckpointSnapshot load_checkpoint_from_snapshot(
    std::string_view      repo_id,
    const fs::path &      cache_root,
    const LoadCallbacks & callbacks,
    const fs::path &      snapshot
) {
    if (cache::has_checkpoint(snapshot)) {
        const auto mode = generation_defaults_mode(callbacks);
        if (callbacks.download_generation_config && !has_generation_config_result(snapshot)) {
            Checkpoint::validate_config(snapshot / cache::CONFIG_FILENAME, callbacks.check);
            fetch_generation_config(
                snapshot_url(repo_id, snapshot),
                snapshot,
                callbacks.download_generation_config
            );
            return { std::make_unique<Checkpoint>(snapshot, CheckpointConfigCheck{}, mode),
                     snapshot };
        }
        auto checkpoint = std::make_unique<Checkpoint>(snapshot, callbacks.check, mode);
        return { std::move(checkpoint), snapshot };
    }

    const storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    auto                            checkpoint =
        download_checkpoint_files(snapshot_url(repo_id, snapshot), staging.path(), callbacks);
    cache::publish_checkpoint_files(staging.path(), snapshot);
    return { std::move(checkpoint), snapshot };
}

fs::path ensure_tokenizer_file(
    std::string_view           repo_id,
    const fs::path &           cache_root,
    const CheckpointDownload & download,
    const fs::path &           snapshot
) {
    auto tokenizer = snapshot / cache::TOKENIZER_FILENAME;
    if (cache::has_tokenizer(snapshot)) {
        return tokenizer;
    }

    const storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto                      temporary = staging.path() / cache::TOKENIZER_FILENAME;
    download_tokenizer_file(snapshot_url(repo_id, snapshot), temporary, download);
    cache::publish_snapshot_file(temporary, tokenizer);
    return tokenizer;
}

}  // namespace

CheckpointSnapshot load_hugging_face_checkpoint(
    std::string_view                   repo_id,
    const fs::path &                   cache_root,
    const CheckpointDownload &         download,
    const CheckpointConfigCheck &      check,
    const OptionalCheckpointDownload & download_generation_config
) {
    const LoadCallbacks callbacks{ download, check, download_generation_config };
    const auto          model_cache_directory = cache::model_directory(cache_root, repo_id);
    const auto          cached_path           = cache::cached_snapshot_path(model_cache_directory);
    if (cached_path.has_value()) {
        return load_checkpoint_from_snapshot(repo_id, cache_root, callbacks, cached_path.value());
    }

    fs::create_directories(cache_root);
    storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto staged_snapshot = prepare_download_snapshot(repo_id, staging.path(), download);
    auto       checkpoint      = download_checkpoint_files(
        snapshot_url(repo_id, staged_snapshot),
        staged_snapshot,
        callbacks
    );

    const auto published = cache::publish_snapshot(model_cache_directory, staging, staged_snapshot);
    if (published.published_from_staging) {
        return { std::move(checkpoint), published.path };
    }

    if (published.path.filename() == staged_snapshot.filename()) {
        cache::publish_checkpoint_files(staged_snapshot, published.path);
        return { std::move(checkpoint), published.path };
    }

    checkpoint.reset();
    return load_checkpoint_from_snapshot(repo_id, cache_root, callbacks, published.path);
}

fs::path load_hugging_face_tokenizer(
    std::string_view           repo_id,
    const fs::path &           cache_root,
    const CheckpointDownload & download
) {
    const auto model_cache_directory = cache::model_directory(cache_root, repo_id);
    const auto cached_path           = cache::cached_snapshot_path(model_cache_directory);
    if (cached_path.has_value()) {
        return ensure_tokenizer_file(repo_id, cache_root, download, cached_path.value());
    }

    fs::create_directories(cache_root);
    storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto staged_snapshot  = prepare_download_snapshot(repo_id, staging.path(), download);
    const auto staged_tokenizer = staged_snapshot / cache::TOKENIZER_FILENAME;
    download_tokenizer_file(snapshot_url(repo_id, staged_snapshot), staged_tokenizer, download);

    const auto published = cache::publish_snapshot(model_cache_directory, staging, staged_snapshot);
    if (published.published_from_staging) {
        return published.path / cache::TOKENIZER_FILENAME;
    }

    if (published.path.filename() == staged_snapshot.filename()) {
        const auto tokenizer = published.path / cache::TOKENIZER_FILENAME;
        cache::publish_snapshot_file(staged_tokenizer, tokenizer);
        return tokenizer;
    }
    return ensure_tokenizer_file(repo_id, cache_root, download, published.path);
}

fs::path load_hugging_face_chat_tokenizer_snapshot(
    std::string_view           repo_id,
    const fs::path &           cache_root,
    const CheckpointDownload & download,
    const fs::path &           pinned_snapshot
) {
    fs::path snapshot;
    if (pinned_snapshot.empty()) {
        snapshot = load_hugging_face_tokenizer(repo_id, cache_root, download).parent_path();
    } else {
        cache::validate_pinned_snapshot(cache_root, repo_id, pinned_snapshot);
        snapshot = pinned_snapshot;
        ensure_tokenizer_file(repo_id, cache_root, download, snapshot);
    }
    const auto config = snapshot / cache::TOKENIZER_CONFIG_FILENAME;
    if (fs::is_regular_file(fs::symlink_status(config))) {
        return snapshot;
    }

    const storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto                      temporary = staging.path() / cache::TOKENIZER_CONFIG_FILENAME;
    download(
        snapshot_url(repo_id, snapshot) + cache::TOKENIZER_CONFIG_FILENAME,
        temporary,
        MAX_METADATA_BYTES
    );

    std::ifstream input(temporary, std::ios::binary);
    const auto    json = Json::parse(input, nullptr, false);
    input.close();
    const auto chat_template = json.find("chat_template");
    if (chat_template == json.end() || !chat_template->is_string() ||
        chat_template->get_ref<const std::string &>().empty()) {
        throw std::runtime_error(
            "Hugging Face did not return a tokenizer_config.json with a nonempty chat_template"
        );
    }

    cache::publish_snapshot_file(temporary, config);
    return snapshot;
}

}  // namespace duckinfer::model
