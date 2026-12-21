#ifndef DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP
#define DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP

#include "gateway_endpoint.hpp"

#include <nlohmann/json.hpp>
#include <string_view>

namespace duckinfer {

// One served model can accept requests for the task implemented by its runner.
struct PipelineRoute {
    std::string_view model;
    std::string_view task;
};

// A pipeline receives its own input and options after the gateway checks model and task.
// The JSON fields own their data beyond the HTTP callback's borrowed request body.
struct PipelineInput {
    nlohmann::json input;
    nlohmann::json options;
    bool           stream;
};

// The chat compatibility route implies task "chat". Native requests must name the task.
PipelineInput parse_pipeline_input(GatewayEndpoint::GenerationRequest request, PipelineRoute route);

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GENERATION_REQUEST_HPP
