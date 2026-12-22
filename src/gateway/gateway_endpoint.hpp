#ifndef DUCKINFER_GATEWAY_ENDPOINT_HPP
#define DUCKINFER_GATEWAY_ENDPOINT_HPP

#include "transport/http_message.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace boost::asio {
class io_context;
}

namespace duckinfer {

class VideoReadLease;

// Serves WebSocket /generate and HTTP /v1/chat/completions on one listener.
class GatewayEndpoint {
  public:
    // Only the gateway supplies the session directory and the engine grants an opaque ID.
    // Keep the read lease until all outstanding reads and writes have finished.
    struct VideoDownload {
        std::filesystem::path                 session_root;
        std::string                           artifact_id;
        std::uint64_t                         bytes;
        std::chrono::steady_clock::time_point deadline;
        std::shared_ptr<VideoReadLease>       lease;
    };

    // Each stream belongs to one HTTP session. Stop sending chunks when write returns false.
    // Closing the connection sets cancelled and invokes the registered disconnect callback.
    struct HttpStream {
        std::function<bool(std::string)>           write;
        std::function<void()>                      finish;
        std::shared_ptr<std::atomic_bool>          cancelled;
        std::function<void(std::function<void()>)> watch_disconnect;
        std::function<void(VideoDownload)>         download;
    };

    // Copy the message or request body into a string to keep it after the callback returns.
    using ConnectionId               = std::uint64_t;
    using WebSocketMessageHandler    = std::function<void(ConnectionId, std::string_view)>;
    using WebSocketDisconnectHandler = std::function<void(ConnectionId)>;
    using HttpReply                  = std::function<void(HttpResponse)>;
    // Invoke the reply and stream operations on the endpoint's I/O thread.
    using ChatHandler                = std::function<void(std::string_view, HttpReply, HttpStream)>;

    // The caller owns the I/O context. Port zero lets the OS choose a free loopback port.
    GatewayEndpoint(
        boost::asio::io_context &  io,
        std::uint16_t              port,
        WebSocketMessageHandler    on_websocket_message,
        WebSocketDisconnectHandler on_websocket_disconnect,
        ChatHandler                on_chat
    );
    ~GatewayEndpoint();

    GatewayEndpoint(const GatewayEndpoint &)             = delete;
    GatewayEndpoint & operator=(const GatewayEndpoint &) = delete;

    std::uint16_t port() const;
    void          start();
    // Success means the session queued the message for asynchronous delivery.
    bool          send_websocket(ConnectionId connection, std::string message);

  private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENDPOINT_HPP
