#ifndef DUCKINFER_GATEWAY_ENDPOINT_HPP
#define DUCKINFER_GATEWAY_ENDPOINT_HPP

#include "transport/http_message.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace boost::asio {
class io_context;
}

namespace duckinfer {

// Serves WebSocket /generate and HTTP /v1/chat/completions on one listener.
class GatewayEndpoint {
  public:
    struct HttpStream {
        std::function<bool(std::string)>           write;
        std::function<void()>                      finish;
        std::shared_ptr<std::atomic_bool>          cancelled;
        std::function<void(std::function<void()>)> watch_disconnect;
    };

    using ConnectionId               = std::uint64_t;
    using WebSocketMessageHandler    = std::function<void(ConnectionId, std::string_view)>;
    using WebSocketDisconnectHandler = std::function<void(ConnectionId)>;
    using HttpReply                  = std::function<void(HttpResponse)>;
    // Invoke the reply and stream operations on the endpoint's I/O thread.
    using ChatHandler                = std::function<void(std::string_view, HttpReply, HttpStream)>;

    GatewayEndpoint(boost::asio::io_context &  io,
                    std::uint16_t              port,
                    WebSocketMessageHandler    on_websocket_message,
                    WebSocketDisconnectHandler on_websocket_disconnect,
                    ChatHandler                on_chat);
    ~GatewayEndpoint();

    GatewayEndpoint(const GatewayEndpoint &)             = delete;
    GatewayEndpoint & operator=(const GatewayEndpoint &) = delete;

    std::uint16_t port() const;
    void          start();
    bool          send_websocket(ConnectionId connection, std::string message);

  private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENDPOINT_HPP
