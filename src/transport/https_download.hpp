#ifndef DUCKINFER_TRANSPORT_HTTPS_DOWNLOAD_HPP
#define DUCKINFER_TRANSPORT_HTTPS_DOWNLOAD_HPP

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string_view>

namespace duckinfer::transport {

// A snapshot of one HTTPS transfer. The callback borrows this value only while it runs.
struct DownloadProgress {
    std::uint64_t                bytes_received;
    std::optional<std::uint64_t> total_bytes;
};

using DownloadProgressCallback = std::function<void(const DownloadProgress &)>;

// NotFound means HTTP 404. Unavailable covers transfer, size limit and file errors.
enum class OptionalDownloadStatus : std::uint8_t {
    Downloaded,
    NotFound,
    Unavailable
};

// Streams a public HTTPS response to a staging file. A failed download can leave partial bytes.
// Progress is best-effort. The total is absent when libcurl has no positive size.
void download_https(
    std::string_view                 url,
    const std::filesystem::path &    destination,
    std::optional<std::uint64_t>     max_bytes   = std::nullopt,
    const DownloadProgressCallback & on_progress = {}
);

// Bounds the time spent fetching optional metadata. The caller owns the staging file.
OptionalDownloadStatus download_optional_https(
    std::string_view              url,
    const std::filesystem::path & destination,
    std::uint64_t                 max_bytes
);

}  // namespace duckinfer::transport

#endif  // DUCKINFER_TRANSPORT_HTTPS_DOWNLOAD_HPP
