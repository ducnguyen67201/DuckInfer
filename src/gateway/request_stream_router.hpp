#ifndef DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP
#define DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP

#include "../protocol/messages.hpp"
#include "gateway_endpoint.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckinfer {

// A WebSocket client chooses this ID. It must be unique among live requests on that connection.
class ClientRequestId {
  public:
    explicit ClientRequestId(std::string value);

    const std::string & value() const;
    bool                operator==(const ClientRequestId &) const = default;

  private:
    std::string value_;
};

// Restore the original client ID when forwarding an engine reply to its WebSocket.
struct RequestRoute {
    GatewayEndpoint::ConnectionId connection;
    ClientRequestId               client_request_id;
};

// Assigns an internal ID to each request so different clients can reuse the same ID.
class RequestStreamRouter {
  public:
    protocol::EngineRequestId
    register_request(GatewayEndpoint::ConnectionId connection, const ClientRequestId & request_id);
    std::optional<RequestRoute>            find(const protocol::EngineRequestId & request_id) const;
    void                                   finish(const protocol::EngineRequestId & request_id);
    // Remove the connection's routes and return the IDs the worker can discard from its queue.
    std::vector<protocol::EngineRequestId> disconnect(GatewayEndpoint::ConnectionId connection);

  private:
    std::unordered_map<std::string, RequestRoute> routes_;
    std::uint64_t                                 next_request_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_REQUEST_STREAM_ROUTER_HPP
