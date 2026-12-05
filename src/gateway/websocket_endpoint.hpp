#ifndef DUCKINFER_GATEWAY_WEBSOCKET_ENDPOINT_HPP
#define DUCKINFER_GATEWAY_WEBSOCKET_ENDPOINT_HPP

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace boost::asio {
class io_context;
}

namespace duckinfer {

class WebSocketEndpoint {
  public:
    struct HttpResponse {
        unsigned int status;
        std::string  body;
    };

    using ConnectionId      = std::uint64_t;
    using MessageHandler    = std::function<void(ConnectionId, std::string_view)>;
    using DisconnectHandler = std::function<void(ConnectionId)>;
    using HttpReply         = std::function<void(HttpResponse)>;
    // Invoke the reply on the endpoint's I/O thread.
    using ChatHandler       = std::function<void(std::string_view, HttpReply)>;

    WebSocketEndpoint(boost::asio::io_context & io,
                      std::uint16_t             port,
                      MessageHandler            on_message,
                      DisconnectHandler         on_disconnect,
                      ChatHandler               on_chat);
    ~WebSocketEndpoint();

    WebSocketEndpoint(const WebSocketEndpoint &)             = delete;
    WebSocketEndpoint & operator=(const WebSocketEndpoint &) = delete;

    std::uint16_t port() const;
    void          start();
    bool          send(ConnectionId connection, std::string message);

  private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_WEBSOCKET_ENDPOINT_HPP
