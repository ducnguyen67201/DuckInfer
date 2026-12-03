#include "hugging_face_checkpoint.hpp"

#include "checkpoint.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

namespace duckinfer::model {
namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;

constexpr std::string_view HUB_URL            = "https://huggingface.co";
constexpr std::uint64_t    MAX_METADATA_BYTES = 1U << 20U;
constexpr int              MAX_TEMP_ATTEMPTS  = 16;

class DownloadDirectory {
  public:
    explicit DownloadDirectory(const fs::path & parent) {
        std::random_device suffix;
        for (int attempt = 0; attempt < MAX_TEMP_ATTEMPTS; ++attempt) {
            path_ = parent / (".download-" + std::to_string(suffix()));
            if (fs::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("Could not create a temporary checkpoint download directory");
    }

    DownloadDirectory(const DownloadDirectory &)             = delete;
    DownloadDirectory & operator=(const DownloadDirectory &) = delete;

    ~DownloadDirectory() {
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

std::string checked_revision(std::string revision) {
    const auto is_hex = [](char character) {
        return (character >= 'a' && character <= 'f') || (character >= '0' && character <= '9');
    };
    if (revision.size() != 40 || !std::ranges::all_of(revision, is_hex)) {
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

CheckpointSnapshot download_snapshot(std::string_view           repo_id,
                                     const DownloadDirectory &  staging,
                                     const CheckpointDownload & download) {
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

CheckpointSnapshot load_hugging_face_checkpoint(std::string_view           repo_id,
                                                const fs::path &           cache_root,
                                                const CheckpointDownload & download) {
    if (!is_hugging_face_model_id(repo_id)) {
        throw std::invalid_argument("Expected a Hugging Face model ID in owner/model form");
    }

    const auto separator = repo_id.find('/');
    const auto model_key =
        "models--" + std::string(repo_id.substr(0, separator)) + "--" + std::string(repo_id.substr(separator + 1));
    const auto directory = cache_root / model_key;
    if (auto checkpoint = load_cached_checkpoint(directory)) {
        return std::move(*checkpoint);
    }

    fs::create_directories(cache_root);
    DownloadDirectory staging(cache_root);
    auto              snapshot       = download_snapshot(repo_id, staging, download);
    const auto        published_path = directory / snapshot.snapshot_path.lexically_relative(staging.path());
    const auto        error          = staging.publish(directory);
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
