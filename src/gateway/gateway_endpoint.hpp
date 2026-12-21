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

// Serves WebSocket /generate and both HTTP generation APIs on one listener.
class GatewayEndpoint {
  public:
    // Each stream belongs to one HTTP session. Stop sending chunks when write returns false.
    // Closing the connection sets cancelled and invokes the registered disconnect callback.
    struct HttpStream {
        std::function<bool(std::string)>           write;
        std::function<void()>                      finish;
        std::shared_ptr<std::atomic_bool>          cancelled;
        std::function<void(std::function<void()>)> watch_disconnect;
    };

    // Keep the protocol identity with the body until the pipeline normalizes its input.
    enum class HttpApi : std::uint8_t {
        ChatCompletions,
        Generate
    };

    struct GenerationRequest {
        HttpApi          api;
        std::string_view body;
    };

    // Copy the message or request body into a string to keep it after the callback returns.
    using ConnectionId               = std::uint64_t;
    using WebSocketMessageHandler    = std::function<void(ConnectionId, std::string_view)>;
    using WebSocketDisconnectHandler = std::function<void(ConnectionId)>;
    using HttpReply                  = std::function<void(HttpResponse)>;
    // Invoke the reply and stream operations on the endpoint's I/O thread.
    using GenerationHandler = std::function<void(GenerationRequest, HttpReply, HttpStream)>;

    // The caller owns the I/O context. Port zero lets the OS choose a free loopback port.
    GatewayEndpoint(
        boost::asio::io_context &  io,
        std::uint16_t              port,
        WebSocketMessageHandler    on_websocket_message,
        WebSocketDisconnectHandler on_websocket_disconnect,
        GenerationHandler          on_generation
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
