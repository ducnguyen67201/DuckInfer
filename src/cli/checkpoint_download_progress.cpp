#include "checkpoint_download_progress.hpp"

#include "format_bytes.hpp"
#include "model/checkpoint_cache.hpp"
#include "progress_bar.hpp"
#include "storage/filesystem.hpp"
#include "transport/https_download.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace duckinfer::cli {
namespace {

namespace cache = model::checkpoint_cache;

struct ProgressLabel {
    std::string_view filename;
    std::string_view text;
};

constexpr std::array DOWNLOAD_LABELS{
    ProgressLabel{ cache::CONFIG_FILENAME,    "[1/2] config.json"       },
    ProgressLabel{ cache::WEIGHTS_FILENAME,   "[2/2] model.safetensors" },
    ProgressLabel{ cache::TOKENIZER_FILENAME, cache::TOKENIZER_FILENAME },
};

ProgressUpdate describe_download(const transport::DownloadProgress & progress, double seconds, bool complete) {
    std::ostringstream    detail;
    std::optional<double> fraction;
    const double          received = static_cast<double>(progress.bytes_received);
    detail << format_bytes(received);
    const bool total_known = progress.total_bytes && *progress.total_bytes > 0 &&
                             progress.bytes_received <= *progress.total_bytes &&
                             (!complete || progress.bytes_received == *progress.total_bytes);
    if (total_known) {
        const auto total = static_cast<double>(*progress.total_bytes);
        fraction         = received / total;
        detail << " / " << format_bytes(total);
    }
    if (seconds > 0.0 && progress.bytes_received > 0) {
        detail << " at " << format_bytes(received / seconds) << "/s";
    }
    return { .detail = detail.str(), .fraction = fraction };
}

}  // namespace

void CheckpointDownloadProgress::download(std::string_view              url,
                                          const std::filesystem::path & destination,
                                          std::optional<std::uint64_t>  max_bytes) {
    const auto       filename = storage::path_to_utf8(destination.filename());
    std::string_view label;
    for (const auto & entry : DOWNLOAD_LABELS) {
        if (entry.filename == filename) {
            label = entry.text;
            break;
        }
    }

    if (label.empty()) {
        transport::download_https(url, destination, max_bytes);
        return;
    }

    ProgressBar                 bar(std::string(label), " downloading...");
    transport::DownloadProgress latest{};
    transport::download_https(url, destination, max_bytes, [&](const transport::DownloadProgress & progress) {
        latest = progress;
        if (progress.bytes_received > 0 && bar.update_due()) {
            bar.update(describe_download(progress, bar.elapsed_seconds(), false));
        }
    });
    latest.bytes_received = std::filesystem::file_size(destination);
    bar.finish(describe_download(latest, bar.elapsed_seconds(), true));
    downloaded_files_ = true;
}

bool CheckpointDownloadProgress::downloaded_files() const {
    return downloaded_files_;
}

}  // namespace duckinfer::cli
