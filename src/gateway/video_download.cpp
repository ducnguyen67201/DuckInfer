#include "video_download.hpp"

#include "protocol/messages.hpp"

#include <algorithm>
#include <boost/asio/buffer.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/steady_timer.hpp>
#include <boost/asio/write.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/file.hpp>
#include <boost/beast/http/empty_body.hpp>
#include <boost/beast/http/field.hpp>
#include <boost/beast/http/message.hpp>
#include <boost/beast/http/serializer.hpp>
#include <boost/beast/http/write.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <optional>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace duckinfer {
namespace {

using File = boost::beast::file;

#ifdef _WIN32
// Pin each parent against replacement while opening its child. Reject junctions and
// symbolic links on the opened handles, including the session directory itself.
bool open_component(File & file, const std::filesystem::path & path, bool directory) {
    const DWORD flags = FILE_FLAG_OPEN_REPARSE_POINT |
                        (directory ? FILE_FLAG_BACKUP_SEMANTICS : FILE_FLAG_SEQUENTIAL_SCAN);
    file.native_handle(CreateFileW(
        path.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        flags,
        nullptr
    ));
    BY_HANDLE_FILE_INFORMATION info{};
    return file.is_open() && GetFileType(file.native_handle()) == FILE_TYPE_DISK &&
           GetFileInformationByHandle(file.native_handle(), &info) &&
           (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0 &&
           ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) == directory &&
           (directory || info.nNumberOfLinks == 1);
}
#endif

File open_video(const GatewayEndpoint::VideoDownload & grant) {
    if (grant.session_root.empty() || !protocol::valid_job_id(grant.artifact_id)) {
        return {};
    }
    File session;
    File artifact;
    File file;
#ifdef _WIN32
    const auto directory = grant.session_root / grant.artifact_id;
    if (!open_component(session, grant.session_root, true) ||
        !open_component(artifact, directory, true) ||
        !open_component(file, directory / "video.mp4", false)) {
        return {};
    }
#else
    // Resolve each child against an open directory. O_NONBLOCK prevents a substituted
    // FIFO from holding a worker indefinitely before we can check its type.
    constexpr int FLAGS = O_RDONLY | O_NOFOLLOW | O_CLOEXEC;
    session.native_handle(::open(grant.session_root.c_str(), FLAGS | O_DIRECTORY));
    if (!session.is_open()) {
        return {};
    }
    artifact.native_handle(
        ::openat(session.native_handle(), grant.artifact_id.c_str(), FLAGS | O_DIRECTORY)
    );
    if (!artifact.is_open()) {
        return {};
    }
    file.native_handle(::openat(artifact.native_handle(), "video.mp4", FLAGS | O_NONBLOCK));
    struct stat info = {};
    if (!file.is_open() || ::fstat(file.native_handle(), &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_nlink != 1 || info.st_uid != ::geteuid()) {
        return {};
    }
#endif
    boost::beast::error_code error;
    if (file.size(error) != grant.bytes || error) {
        return {};
    }
    return file;
}

}  // namespace

VideoFileReader::VideoFileReader(GatewayEndpoint::VideoDownload download) :
    download_(std::move(download)),
    remaining_(download_.bytes) {}

bool VideoFileReader::read_chunk() try {
    size_ = 0;
    if (finished() || !download_.lease || std::chrono::steady_clock::now() >= download_.deadline) {
        return false;
    }
    if (!file_.is_open()) {
        file_ = open_video(download_);
        if (!file_.is_open()) {
            return false;
        }
    }
    const auto count =
        static_cast<std::size_t>(std::min<std::uint64_t>(remaining_, buffer_.size()));
    boost::beast::error_code error;
    if (file_.read(buffer_.data(), count, error) != count || error) {
        return false;
    }
    remaining_ -= count;
    size_ = count;
    return true;
} catch (const std::exception &) {
    return false;
}

namespace {
namespace net  = boost::asio;
namespace http = boost::beast::http;
using boost::beast::error_code;
using boost::beast::tcp_stream;

// A pending read or write owns the transfer. A timeout can close the connection
// while the operation still needs its file, buffer and serializer.
class VideoTransfer : public std::enable_shared_from_this<VideoTransfer> {
  public:
    VideoTransfer(
        tcp_stream &                       transport,
        net::thread_pool &                 files,
        unsigned int                       version,
        std::chrono::seconds               write_timeout,
        GatewayEndpoint::VideoDownload     download,
        std::function<void(VideoDelivery)> complete
    ) :
        transport_(transport),
        files_(files),
        write_timeout_(write_timeout),
        complete_(std::move(complete)),
        deadline_(transport.get_executor(), download.deadline),
        header_(http::status::ok, version),
        serializer_(header_),
        reader_(std::move(download)) {
        header_.keep_alive(false);
        header_.set(http::field::content_type, "video/mp4");
        header_.set(http::field::cache_control, "no-store");
        header_.content_length(reader_.bytes());
    }

    void start() {
        deadline_.async_wait([self = shared_from_this()](error_code error) {
            if (!error) {
                self->fail();
            }
        });
        read_next();
    }

  private:
    void read_next() {
        try {
            net::post(files_, [self = shared_from_this(), executor = transport_.get_executor()] {
                const bool ok = self->reader_.read_chunk();
                try {
                    net::post(executor, [self, ok] {
                        self->on_read(ok);
                    });
                } catch (const std::exception &) {
                    // The deadline on the I/O thread still terminates the transfer.
                    return;
                }
            });
        } catch (const std::exception &) {
            fail();
        }
    }

    void on_read(bool ok) {
        if (finished_) {
            return;
        }
        if (!ok || !transport_.socket().is_open() ||
            std::chrono::steady_clock::now() >= deadline_.expiry()) {
            fail();
            return;
        }
        if (started_) {
            write_chunk();
            return;
        }
        // Wait for the first successful disk read before promising a 200 response.
        transport_.expires_after(write_timeout_);
        http::async_write_header(
            transport_,
            serializer_,
            [self = shared_from_this()](error_code error, std::size_t) {
                if (error) {
                    self->fail();
                } else if (!self->finished_) {
                    self->write_chunk();
                }
            }
        );
        started_ = true;
    }

    void write_chunk() {
        transport_.expires_after(write_timeout_);
        net::async_write(
            transport_,
            net::buffer(reader_.chunk()),
            [self = shared_from_this()](error_code error, std::size_t) {
                if (self->finished_) {
                    return;
                }
                if (error || !self->transport_.socket().is_open()) {
                    self->fail();
                } else if (self->reader_.finished()) {
                    self->finish(VideoDelivery::Sent);
                } else {
                    self->read_next();
                }
            }
        );
    }

    void fail() {
        if (!finished_) {
            finish(started_ ? VideoDelivery::Interrupted : VideoDelivery::Unavailable);
        }
    }

    void finish(VideoDelivery result) {
        finished_ = true;
        deadline_.cancel();
        complete_(result);
    }

    tcp_stream &                                transport_;
    net::thread_pool &                          files_;
    std::chrono::seconds                        write_timeout_;
    std::function<void(VideoDelivery)>          complete_;
    net::steady_timer                           deadline_;
    http::response<http::empty_body>            header_;
    http::response_serializer<http::empty_body> serializer_;
    VideoFileReader                             reader_;
    bool                                        started_  = false;
    bool                                        finished_ = false;
};

}  // namespace

void async_send_video(
    tcp_stream &                       transport,
    std::optional<net::thread_pool> &  files,
    unsigned int                       version,
    std::chrono::seconds               write_timeout,
    GatewayEndpoint::VideoDownload     download,
    std::function<void(VideoDelivery)> complete
) {
    if (download.deadline <= std::chrono::steady_clock::now()) {
        complete(VideoDelivery::Unavailable);
        return;
    }
    try {
        if (!files) {
            files.emplace(1);
        }
        auto transfer = std::make_shared<VideoTransfer>(
            transport,
            *files,
            version,
            write_timeout,
            std::move(download),
            complete
        );
        transfer->start();
    } catch (const std::exception &) {
        // Thread creation can fail after the original HTTP request handler returned.
        complete(VideoDelivery::Unavailable);
    }
}

}  // namespace duckinfer
