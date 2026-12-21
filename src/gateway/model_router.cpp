#include "model_router.hpp"

#include "gateway_endpoint.hpp"
#include "generation_request.hpp"
#include "model/generation_task.hpp"
#include "transport/http_message.hpp"

#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {

ModelRouter::ModelRouter(std::vector<ServedRoute> routes) {
    for (auto & route : routes) {
        if (route.public_id.empty()) {
            throw std::invalid_argument("A served route needs a model ID");
        }
        auto & tasks = routes_[route.public_id];
        if (!tasks.try_emplace(route.task, std::move(route)).second) {
            throw std::invalid_argument("Duplicate model and task route for " + route.public_id);
        }
    }
}

ModelRouter::RouteResult ModelRouter::resolve(const GenerationRequest & request) const {
    const auto model_entry = routes_.find(request.model);
    if (model_entry == routes_.end()) {
        return Unsupported{ "The requested model does not match the served model" };
    }
    const auto   task  = model::parse_generation_task(request.task);
    const auto & tasks = model_entry->second;
    const auto   route = task ? tasks.find(*task) : tasks.end();
    if (route == tasks.end()) {
        return Unsupported{ "Unsupported task for this model" };
    }
    const auto & binding = route->second;
    if (!binding.dispatch || (binding.available && !binding.available())) {
        return Unavailable{};
    }
    return Ready{ binding.dispatch };
}

void ModelRouter::reply(
    std::string_view            body,
    GatewayEndpoint::HttpReply  respond,
    GatewayEndpoint::HttpStream stream
) const {
    if (routes_.empty()) {
        respond(http_error_response(
            HttpStatus::ServiceUnavailable,
            "Chat completions require a served model with a chat tokenizer"
        ));
        return;
    }

    GenerationRequest request;
    try {
        request = parse_generation_request(body);
    } catch (const std::invalid_argument & error) {
        respond(http_error_response(HttpStatus::BadRequest, error.what()));
        return;
    }
    const auto result = resolve(request);
    if (const auto * error = std::get_if<Unsupported>(&result)) {
        respond(http_error_response(HttpStatus::BadRequest, error->reason));
        return;
    }
    if (std::holds_alternative<Unavailable>(result)) {
        respond(
            http_error_response(HttpStatus::ServiceUnavailable, "The requested task is unavailable")
        );
        return;
    }
    std::get<Ready>(result).dispatch(std::move(request), std::move(respond), std::move(stream));
}

}  // namespace duckinfer
