#include "https_download.hpp"

#include "http_message.hpp"
#include "storage/filesystem.hpp"

#include <curl/curl.h>
#include <curl/easy.h>
#include <curl/system.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::transport {
namespace {

namespace fs     = std::filesystem;
using CurlHandle = std::unique_ptr<CURL, decltype(&curl_easy_cleanup)>;

constexpr long CONNECT_TIMEOUT_SECONDS  = 15;
constexpr long STALL_TIMEOUT_SECONDS    = 30;
constexpr long MIN_BYTES_PER_SECOND     = 1;
constexpr long MAX_REDIRECTS            = 10;
constexpr long OPTIONAL_TIMEOUT_SECONDS = 3;

enum class MissingResponse : std::uint8_t {
    Error,
    Allowed
};

void check_curl(CURLcode result, std::string_view action) {
    if (result != CURLE_OK) {
        throw std::runtime_error(std::string(action) + ": " + curl_easy_strerror(result));
    }
}

class CurlRuntime {
  public:
    CurlRuntime() { check_curl(curl_global_init(CURL_GLOBAL_DEFAULT), "Initialize HTTPS downloads"); }

    ~CurlRuntime() { curl_global_cleanup(); }

    CurlRuntime(const CurlRuntime &)             = delete;
    CurlRuntime & operator=(const CurlRuntime &) = delete;
};

template <typename Value> void set_option(CURL * handle, CURLoption option, Value value) {
    check_curl(curl_easy_setopt(handle, option, value), "Configure HTTPS download");
}

CurlHandle create_https_request(std::string_view url) {
    if (url.empty() || url.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected an HTTPS URL");
    }
    static const CurlRuntime runtime;

    CurlHandle handle(curl_easy_init(), curl_easy_cleanup);
    if (!handle) {
        throw std::runtime_error("Could not create an HTTPS download handle");
    }

    const std::string address(url);
    CURL *            request = handle.get();
    set_option(request, CURLOPT_URL, address.c_str());
    set_option(request, CURLOPT_USERAGENT, "DuckInfer");
    set_option(request, CURLOPT_HTTPGET, 1L);

    set_option(request, CURLOPT_PROTOCOLS_STR, "https");
    set_option(request, CURLOPT_REDIR_PROTOCOLS_STR, "https");
    set_option(request, CURLOPT_DISALLOW_USERNAME_IN_URL, 1L);
    set_option(request, CURLOPT_FOLLOWLOCATION, 1L);
    set_option(request, CURLOPT_MAXREDIRS, MAX_REDIRECTS);
    set_option(request, CURLOPT_FAILONERROR, 1L);

    set_option(request, CURLOPT_NOSIGNAL, 1L);
    set_option(request, CURLOPT_CONNECTTIMEOUT, CONNECT_TIMEOUT_SECONDS);
    set_option(request, CURLOPT_LOW_SPEED_LIMIT, MIN_BYTES_PER_SECOND);
    set_option(request, CURLOPT_LOW_SPEED_TIME, STALL_TIMEOUT_SECONDS);
    return handle;
}

struct DownloadOutput {
    std::ofstream &              stream;
    std::optional<std::uint64_t> remaining_bytes;
    bool                         exceeded_limit = false;
};

struct ProgressReporter {
    const DownloadProgressCallback & callback;
};

// NOLINTNEXTLINE(misc-const-correctness, bugprone-easily-swappable-parameters)
int report_progress(void *     context,
                    curl_off_t total_bytes,
                    curl_off_t bytes_received,
                    curl_off_t /*total_upload_bytes*/,
                    curl_off_t /*uploaded_bytes*/) noexcept {
    if (!std::in_range<std::uint64_t>(bytes_received)) {
        return 0;
    }

    DownloadProgress progress{
        .bytes_received = static_cast<std::uint64_t>(bytes_received),
        .total_bytes    = std::nullopt,
    };
    if (total_bytes > 0 && std::in_range<std::uint64_t>(total_bytes)) {
        progress.total_bytes = static_cast<std::uint64_t>(total_bytes);
    }

    const auto & reporter = *static_cast<const ProgressReporter *>(context);
    try {
        reporter.callback(progress);
    } catch (...) {
        // A reporting failure must leave the download running.
        return 0;
    }
    return 0;
}

// libcurl's write callback receives one-byte elements.
// NOLINTNEXTLINE(misc-const-correctness, bugprone-easily-swappable-parameters)
std::size_t write_body(char * data, std::size_t /*element_size*/, std::size_t byte_count, void * context) noexcept {
    auto & output = *static_cast<DownloadOutput *>(context);
    if (output.remaining_bytes && byte_count > *output.remaining_bytes) {
        output.exceeded_limit = true;
        return 0;
    }
    if (byte_count == 0 || !std::in_range<std::streamsize>(byte_count)) {
        return 0;
    }

    try {
        output.stream.write(data, static_cast<std::streamsize>(byte_count));
    } catch (...) {
        return 0;
    }
    if (!output.stream) {
        return 0;
    }

    if (output.remaining_bytes) {
        *output.remaining_bytes -= byte_count;
    }
    return byte_count;
}

long download_to_file(CURL *              request,
                      DownloadOutput &    output,
                      const std::string & filename,
                      MissingResponse     missing_response) {
    set_option(request, CURLOPT_WRITEFUNCTION, write_body);
    set_option(request, CURLOPT_WRITEDATA, &output);
    const auto result = curl_easy_perform(request);

    if (output.exceeded_limit) {
        throw std::runtime_error("HTTPS download exceeds the size limit for '" + filename + "'");
    }
    if (result == CURLE_WRITE_ERROR) {
        throw std::runtime_error("Could not write HTTPS download to '" + filename + "'");
    }

    long       status        = 0;
    const auto status_result = curl_easy_getinfo(request, CURLINFO_RESPONSE_CODE, &status);
    // Some libcurl builds report a receive error after reading the final HTTP status.
    if (status_result == CURLE_OK && status == static_cast<long>(HttpStatus::NotFound) &&
        missing_response == MissingResponse::Allowed) {
        return status;
    }
    const bool http_error = result == CURLE_HTTP_RETURNED_ERROR;
    if (!http_error) {
        check_curl(result, "Download '" + filename + "'");
    }

    check_curl(status_result, "Read HTTPS response status");
    if (http_error || status != static_cast<long>(HttpStatus::Ok)) {
        throw std::runtime_error("Expected HTTP 200 for '" + filename + "', received " + std::to_string(status));
    }
    return status;
}

long download_to_path(CURL *                       request,
                      const fs::path &             destination,
                      std::optional<std::uint64_t> max_bytes,
                      MissingResponse              missing_response) {
    const auto    filename = storage::path_to_utf8(destination);
    std::ofstream file(destination, std::ios::binary | std::ios::trunc);
    if (!file) {
        throw std::runtime_error("Could not open HTTPS download destination '" + filename + "'");
    }

    DownloadOutput output{ file, max_bytes };
    const auto     status = download_to_file(request, output, filename, missing_response);

    file.close();
    if (!file) {
        throw std::runtime_error("Could not flush HTTPS download to '" + filename + "'");
    }
    return status;
}

}  // namespace

void download_https(std::string_view                 url,
                    const fs::path &                 destination,
                    std::optional<std::uint64_t>     max_bytes,
                    const DownloadProgressCallback & on_progress) {
    ProgressReporter reporter{ on_progress };
    const auto       request = create_https_request(url);
    if (on_progress) {
        set_option(request.get(), CURLOPT_XFERINFOFUNCTION, static_cast<curl_xferinfo_callback>(report_progress));
        set_option(request.get(), CURLOPT_XFERINFODATA, static_cast<void *>(&reporter));
        set_option(request.get(), CURLOPT_NOPROGRESS, 0L);
    }

    static_cast<void>(download_to_path(request.get(), destination, max_bytes, MissingResponse::Error));
}

OptionalDownloadStatus download_optional_https(std::string_view url,
                                               const fs::path & destination,
                                               std::uint64_t    max_bytes) {
    try {
        const auto request = create_https_request(url);
        set_option(request.get(), CURLOPT_TIMEOUT, OPTIONAL_TIMEOUT_SECONDS);
        const auto status = download_to_path(request.get(), destination, max_bytes, MissingResponse::Allowed);
        return status == static_cast<long>(HttpStatus::NotFound) ? OptionalDownloadStatus::NotFound :
                                                                   OptionalDownloadStatus::Downloaded;
    } catch (const std::runtime_error &) {
        return OptionalDownloadStatus::Unavailable;
    }
}

}  // namespace duckinfer::transport
