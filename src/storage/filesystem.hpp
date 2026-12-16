#ifndef DUCKINFER_STORAGE_FILESYSTEM_HPP
#define DUCKINFER_STORAGE_FILESYSTEM_HPP

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>

namespace duckinfer::storage {

// Convert native paths to UTF-8 and read paths from the process environment.
// An empty or unset variable yields no path.
std::string                          path_to_utf8(const std::filesystem::path & path);
std::optional<std::filesystem::path> environment_path(const char * name);

// Holds files in a temporary directory until publication. Destruction cleans up unpublished files.
class StagingDirectory {
  public:
    StagingDirectory(const std::filesystem::path & parent, std::string_view prefix);
    ~StagingDirectory();

    StagingDirectory(const StagingDirectory &)             = delete;
    StagingDirectory & operator=(const StagingDirectory &) = delete;

    const std::filesystem::path & path() const;
    // A successful rename transfers the directory to its destination and clears path().
    std::error_code               publish(const std::filesystem::path & destination);

  private:
    std::filesystem::path path_;
};

}  // namespace duckinfer::storage

#endif  // DUCKINFER_STORAGE_FILESYSTEM_HPP
