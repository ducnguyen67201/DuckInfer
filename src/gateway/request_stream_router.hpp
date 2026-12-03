#ifndef DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP
#define DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP

#include "../protocol/messages.hpp"
#include "websocket_endpoint.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckinfer {

class ClientRequestId {
  public:
    explicit ClientRequestId(std::string value);

    const std::string & value() const;
    bool                operator==(const ClientRequestId &) const = default;

  private:
    std::string value_;
};

struct RequestRoute {
    WebSocketEndpoint::ConnectionId connection;
    ClientRequestId                 client_request_id;
};

class RequestStreamRouter {
  public:
    protocol::EngineRequestId              register_request(WebSocketEndpoint::ConnectionId connection,
                                                            const ClientRequestId &         request_id);
    std::optional<RequestRoute>            find(const protocol::EngineRequestId & request_id) const;
    void                                   finish(const protocol::EngineRequestId & request_id);
    std::vector<protocol::EngineRequestId> disconnect(WebSocketEndpoint::ConnectionId connection);

  private:
    std::unordered_map<std::string, RequestRoute> routes_;
    std::uint64_t                                 next_request_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP
