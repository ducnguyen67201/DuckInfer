#ifndef DUCKINFER_GATEWAY_VIDEO_DOWNLOAD_HPP
#define DUCKINFER_GATEWAY_VIDEO_DOWNLOAD_HPP

#include "gateway_endpoint.hpp"

#include <array>
#include <boost/asio/thread_pool.hpp>
#include <boost/beast/core/file.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

namespace duckinfer {

// One reader per HTTP response. Read on the file pool, then borrow the chunk until
// its socket write completes. The first read also verifies and opens the grant.
class VideoFileReader {
  public:
    explicit VideoFileReader(GatewayEndpoint::VideoDownload download);

    bool read_chunk();

    std::uint64_t bytes() const { return download_.bytes; }

    std::string_view chunk() const { return { buffer_.data(), size_ }; }

    bool finished() const { return remaining_ == 0; }

  private:
    // Members are destroyed in reverse order so the file closes before lease release.
    const GatewayEndpoint::VideoDownload download_;
    boost::beast::file                   file_;
    std::array<char, 64 * 1024>          buffer_;
    std::size_t                          size_ = 0;
    std::uint64_t                        remaining_;
};

// Only a failure before the MP4 headers can still produce an HTTP error response.
enum class VideoDelivery : std::uint8_t {
    Unavailable,
    Interrupted,
    Sent,
};

// The completion callback keeps the socket owner alive. The gateway closes the
// socket before stopping its file worker. All socket operations stay on the I/O thread.
void async_send_video(
    boost::beast::tcp_stream &                transport,
    std::optional<boost::asio::thread_pool> & files,
    unsigned int                              version,
    std::chrono::seconds                      write_timeout,
    GatewayEndpoint::VideoDownload            download,
    std::function<void(VideoDelivery)>        complete
);

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_VIDEO_DOWNLOAD_HPP
