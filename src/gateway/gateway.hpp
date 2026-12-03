#ifndef DUCKINFER_GATEWAY_GATEWAY_HPP
#define DUCKINFER_GATEWAY_GATEWAY_HPP

#include <chrono>
#include <string>

namespace duckinfer::protocol {
struct Submit;
}

namespace duckinfer {

class WebSocketEndpoint {};

class RequestStreamRouter {};

class EngineClient {
  public:
    explicit EngineClient(std::string endpoint);

    std::string submit(const protocol::Submit & request, std::chrono::milliseconds timeout) const;

  private:
    std::string endpoint_;
};

class Gateway {
  public:
    explicit Gateway(std::string engine_endpoint);

    std::string run(const protocol::Submit & request, std::chrono::milliseconds timeout) const;

  private:
    WebSocketEndpoint   websocket_endpoint_;
    RequestStreamRouter request_stream_router_;
    EngineClient        engine_client_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GATEWAY_HPP
