#include "filesystem.hpp"

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace duckinfer::storage {
namespace {

namespace fs = std::filesystem;

constexpr int MAX_TEMP_ATTEMPTS = 16;

}  // namespace

std::string path_to_utf8(const fs::path & path) {
    const auto encoded_path = path.u8string();
    return { encoded_path.begin(), encoded_path.end() };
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

StagingDirectory::StagingDirectory(const fs::path & parent, std::string_view prefix) {
    std::random_device suffix;
    for (int attempt = 0; attempt < MAX_TEMP_ATTEMPTS; ++attempt) {
        path_ = parent / (std::string(prefix) + std::to_string(suffix()));
        if (fs::create_directory(path_)) {
            return;
        }
    }
    throw std::runtime_error(
        "Could not create a temporary directory in '" + path_to_utf8(parent) + "'"
    );
}

StagingDirectory::~StagingDirectory() {
    if (!path_.empty()) {
        std::error_code error;
        fs::remove_all(path_, error);
    }
}

const fs::path & StagingDirectory::path() const {
    return path_;
}

std::error_code StagingDirectory::publish(const fs::path & destination) {
    std::error_code error;
    fs::rename(path_, destination, error);
    if (!error) {
        path_.clear();
    }
    return error;
}

}  // namespace duckinfer::storage
