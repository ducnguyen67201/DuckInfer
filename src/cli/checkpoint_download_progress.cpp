#include "checkpoint_download_progress.hpp"

#include "format_bytes.hpp"
#include "progress_bar.hpp"
#include "transport/https_download.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace duckinfer::cli {
namespace {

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
    const auto       filename = destination.filename();
    std::string_view label;
    if (filename == "config.json") {
        label = "[1/2] config.json";
    } else if (filename == "model.safetensors") {
        label = "[2/2] model.safetensors";
    } else {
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
