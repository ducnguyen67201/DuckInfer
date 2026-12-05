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

std::string fetch_revision(std::string_view repo_id, const fs::path & file, const CheckpointDownload & download) {
    const auto url = std::string(HUB_URL) + "/api/models/" + std::string(repo_id) + "/revision/main";
    download(url, file, MAX_METADATA_BYTES);

    std::ifstream input(file);
    try {
        return Json::parse(input).at("sha").get<std::string>();
    } catch (const Json::exception &) {
        throw std::runtime_error("Hugging Face did not return a checkpoint revision for " + std::string(repo_id));
    }
}

fs::path prepare_download_snapshot(std::string_view           repo_id,
                                   const fs::path &           staging,
                                   const CheckpointDownload & download) {
    const auto revision = fetch_revision(repo_id, staging / cache::MAIN_REVISION_FILENAME, download);
    return cache::prepare_snapshot_directory(staging, revision);
}

std::string snapshot_url(std::string_view repo_id, const fs::path & snapshot) {
    return std::string(HUB_URL) + '/' + std::string(repo_id) + "/resolve/" + snapshot.filename().string() + '/';
}

std::unique_ptr<Checkpoint> download_checkpoint_files(const std::string &           base_url,
                                                      const fs::path &              staging,
                                                      const CheckpointDownload &    download,
                                                      const CheckpointConfigCheck & check) {
    const auto config = staging / cache::CONFIG_FILENAME;
    download(base_url + cache::CONFIG_FILENAME, config, MAX_METADATA_BYTES);
    Checkpoint::validate_config(config, check);
    download(base_url + cache::WEIGHTS_FILENAME, staging / cache::WEIGHTS_FILENAME, std::nullopt);
    return std::make_unique<Checkpoint>(staging);
}

void download_tokenizer_file(const std::string & base_url, const fs::path & file, const CheckpointDownload & download) {
    download(base_url + cache::TOKENIZER_FILENAME, file, MAX_TOKENIZER_BYTES);

    std::ifstream input(file, std::ios::binary);
    const auto    json = Json::parse(input, nullptr, false);
    if (!json.contains("model") || !json.at("model").is_object()) {
        throw std::runtime_error("Hugging Face did not return a tokenizer.json with a tokenizer model");
    }
}

CheckpointSnapshot load_checkpoint_from_snapshot(std::string_view              repo_id,
                                                 const fs::path &              cache_root,
                                                 const CheckpointDownload &    download,
                                                 const fs::path &              snapshot,
                                                 const CheckpointConfigCheck & check) {
    if (cache::has_checkpoint(snapshot)) {
        auto checkpoint = std::make_unique<Checkpoint>(snapshot, check);
        return { std::move(checkpoint), snapshot };
    }

    const storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    auto checkpoint = download_checkpoint_files(snapshot_url(repo_id, snapshot), staging.path(), download, check);
    cache::publish_checkpoint_files(staging.path(), snapshot);
    return { std::move(checkpoint), snapshot };
}

fs::path ensure_tokenizer_file(std::string_view           repo_id,
                               const fs::path &           cache_root,
                               const CheckpointDownload & download,
                               const fs::path &           snapshot) {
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

CheckpointSnapshot load_hugging_face_checkpoint(std::string_view              repo_id,
                                                const fs::path &              cache_root,
                                                const CheckpointDownload &    download,
                                                const CheckpointConfigCheck & check) {
    const auto model_cache_directory = cache::model_directory(cache_root, repo_id);
    const auto cached_path           = cache::cached_snapshot_path(model_cache_directory);
    if (cached_path.has_value()) {
        return load_checkpoint_from_snapshot(repo_id, cache_root, download, cached_path.value(), check);
    }

    fs::create_directories(cache_root);
    storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto                staged_snapshot = prepare_download_snapshot(repo_id, staging.path(), download);
    auto                      checkpoint =
        download_checkpoint_files(snapshot_url(repo_id, staged_snapshot), staged_snapshot, download, check);

    const auto published = cache::publish_snapshot(model_cache_directory, staging, staged_snapshot);
    if (published.published_from_staging) {
        return { std::move(checkpoint), published.path };
    }

    if (published.path.filename() == staged_snapshot.filename()) {
        cache::publish_checkpoint_files(staged_snapshot, published.path);
        return { std::move(checkpoint), published.path };
    }

    checkpoint.reset();
    return load_checkpoint_from_snapshot(repo_id, cache_root, download, published.path, check);
}

fs::path load_hugging_face_tokenizer(std::string_view           repo_id,
                                     const fs::path &           cache_root,
                                     const CheckpointDownload & download) {
    const auto model_cache_directory = cache::model_directory(cache_root, repo_id);
    const auto cached_path           = cache::cached_snapshot_path(model_cache_directory);
    if (cached_path.has_value()) {
        return ensure_tokenizer_file(repo_id, cache_root, download, cached_path.value());
    }

    fs::create_directories(cache_root);
    storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto                staged_snapshot  = prepare_download_snapshot(repo_id, staging.path(), download);
    const auto                staged_tokenizer = staged_snapshot / cache::TOKENIZER_FILENAME;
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

fs::path load_hugging_face_chat_tokenizer_snapshot(std::string_view           repo_id,
                                                   const fs::path &           cache_root,
                                                   const CheckpointDownload & download) {
    const auto snapshot = load_hugging_face_tokenizer(repo_id, cache_root, download).parent_path();
    const auto config   = snapshot / cache::TOKENIZER_CONFIG_FILENAME;
    if (fs::is_regular_file(fs::symlink_status(config))) {
        return snapshot;
    }

    const storage::StagingDirectory staging(cache_root, DOWNLOAD_PREFIX);
    const auto                      temporary = staging.path() / cache::TOKENIZER_CONFIG_FILENAME;
    download(snapshot_url(repo_id, snapshot) + cache::TOKENIZER_CONFIG_FILENAME, temporary, MAX_METADATA_BYTES);

    std::ifstream input(temporary, std::ios::binary);
    const auto    json = Json::parse(input, nullptr, false);
    input.close();
    const auto chat_template = json.find("chat_template");
    if (chat_template == json.end() || !chat_template->is_string() ||
        chat_template->get_ref<const std::string &>().empty()) {
        throw std::runtime_error("Hugging Face did not return a tokenizer_config.json with a nonempty chat_template");
    }

    cache::publish_snapshot_file(temporary, config);
    return snapshot;
}

}  // namespace duckinfer::model
