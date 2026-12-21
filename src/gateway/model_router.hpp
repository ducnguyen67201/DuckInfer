#ifndef DUCKINFER_GATEWAY_MODEL_ROUTER_HPP
#define DUCKINFER_GATEWAY_MODEL_ROUTER_HPP

#include "gateway_endpoint.hpp"
#include "generation_request.hpp"
#include "model/generation_task.hpp"

#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace duckinfer {

// Bind the handler and its worker callbacks once at startup. An empty dispatch
// reserves the configured pair while its service is unavailable.
struct ServedRoute {
    using Dispatch = std::function<
        void(GenerationRequest, GatewayEndpoint::HttpReply, GatewayEndpoint::HttpStream)>;

    std::string           public_id;
    model::GenerationTask task;
    Dispatch              dispatch;
    // A worker may stop after startup. The binding itself never changes.
    std::function<bool()> available = nullptr;
};

// The gateway owns this table for the lifetime of the server. Request names
// select existing bindings and can never initiate a checkpoint load.
class ModelRouter {
  public:
    explicit ModelRouter(std::vector<ServedRoute> routes);

    // Parse the HTTP body once and hand off the owned request to exactly one handler.
    void reply(
        std::string_view            body,
        GatewayEndpoint::HttpReply  respond,
        GatewayEndpoint::HttpStream stream = {}
    ) const;

  private:
    struct Ready {
        const ServedRoute::Dispatch & dispatch;
    };

    struct Unsupported {
        std::string_view reason;
    };

    struct Unavailable {};

    using RouteResult = std::variant<Ready, Unsupported, Unavailable>;
    RouteResult resolve(const GenerationRequest & request) const;

    using TaskRoutes = std::map<model::GenerationTask, ServedRoute>;

    std::map<std::string, TaskRoutes> routes_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_MODEL_ROUTER_HPP
