#include "request_stream_router.hpp"

#include "../protocol/messages.hpp"
#include "websocket_endpoint.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace duckinfer {
namespace {

constexpr std::size_t MAX_PENDING_REQUESTS        = 64;
constexpr std::size_t MAX_CLIENT_REQUEST_ID_BYTES = 256;

}  // namespace

ClientRequestId::ClientRequestId(std::string value) : value_(std::move(value)) {
    if (value_.empty() || value_.size() > MAX_CLIENT_REQUEST_ID_BYTES) {
        throw std::invalid_argument("Client request ID must be between 1 and 256 bytes");
    }
}

const std::string & ClientRequestId::value() const {
    return value_;
}

protocol::EngineRequestId RequestStreamRouter::register_request(WebSocketEndpoint::ConnectionId connection,
                                                                const ClientRequestId &         request_id) {
    const auto duplicate = std::ranges::any_of(routes_, [&](const auto & entry) {
        const auto & route = entry.second;
        return route.connection == connection && route.client_request_id == request_id;
    });
    if (duplicate) {
        throw std::invalid_argument("Request ID is already active on this WebSocket");
    }
    if (routes_.size() >= MAX_PENDING_REQUESTS) {
        throw std::runtime_error("The gateway has too many pending requests");
    }

    protocol::EngineRequestId engine_request_id{ std::to_string(next_request_id_++) };
    routes_.emplace(engine_request_id.value(), RequestRoute{ connection, request_id });
    return engine_request_id;
}

std::optional<RequestRoute> RequestStreamRouter::find(const protocol::EngineRequestId & request_id) const {
    const auto route = routes_.find(request_id.value());
    if (route == routes_.end()) {
        return std::nullopt;
    }
    return route->second;
}

void RequestStreamRouter::finish(const protocol::EngineRequestId & request_id) {
    routes_.erase(request_id.value());
}

std::vector<protocol::EngineRequestId> RequestStreamRouter::disconnect(WebSocketEndpoint::ConnectionId connection) {
    std::vector<protocol::EngineRequestId> disconnected;
    std::erase_if(routes_, [&](const auto & entry) {
        if (entry.second.connection != connection) {
            return false;
        }
        disconnected.emplace_back(entry.first);
        return true;
    });
    return disconnected;
}

}  // namespace duckinfer
