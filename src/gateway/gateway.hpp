#ifndef DUCKINFER_GATEWAY_GATEWAY_HPP
#define DUCKINFER_GATEWAY_GATEWAY_HPP

namespace duckinfer {

class WebSocketEndpoint {};

class RequestStreamRouter {};

class EngineClient {};

class Gateway {
  private:
    WebSocketEndpoint   websocket_endpoint_;
    RequestStreamRouter request_stream_router_;
    EngineClient        engine_client_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GATEWAY_HPP
