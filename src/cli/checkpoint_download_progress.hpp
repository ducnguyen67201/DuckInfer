#ifndef DUCKINFER_CLI_CHECKPOINT_DOWNLOAD_PROGRESS_HPP
#define DUCKINFER_CLI_CHECKPOINT_DOWNLOAD_PROGRESS_HPP

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace duckinfer::cli {

// Downloads checkpoint files and reports progress for recognized filenames on stderr.
// The CLI checks downloaded_files() to decide whether to print the cache location.
class CheckpointDownloadProgress {
  public:
    void download(
        std::string_view              url,
        const std::filesystem::path & destination,
        std::optional<std::uint64_t>  max_bytes
    );
    bool downloaded_files() const;

  private:
    bool downloaded_files_ = false;
};

}  // namespace duckinfer::cli

#endif  // DUCKINFER_CLI_CHECKPOINT_DOWNLOAD_PROGRESS_HPP
