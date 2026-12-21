#include "generation_request.hpp"

#include "gateway_endpoint.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace duckinfer {

PipelineInput
parse_pipeline_input(GatewayEndpoint::GenerationRequest request, PipelineRoute route) {
    using Json = nlohmann::json;
    auto body  = Json::parse(request.body, nullptr, false);
    if (!body.is_object() || request.body.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected a JSON object");
    }
    const auto model = body.find("model");
    if (model == body.end() || !model->is_string()) {
        throw std::invalid_argument("Expected a string field: model");
    }
    if (model->get_ref<const std::string &>() != route.model) {
        throw std::invalid_argument("The requested model does not match the served model");
    }
    if (body.contains("stream") && !body.at("stream").is_boolean()) {
        throw std::invalid_argument("stream must be a boolean");
    }
    const bool stream = body.value("stream", false);

    if (request.api == GatewayEndpoint::HttpApi::ChatCompletions) {
        if (route.task != "chat") {
            throw std::invalid_argument("This model does not support chat");
        }
        // The compatibility API puts all generation options beside the message array.
        Json input        = Json::object();
        input["messages"] = std::move(body["messages"]);
        body.erase("messages");
        body.erase("stream");
        body.erase("model");
        return { std::move(input), std::move(body), stream };
    }

    const auto task = body.find("task");
    if (task == body.end() || !task->is_string() ||
        task->get_ref<const std::string &>() != route.task) {
        throw std::invalid_argument(
            "Unsupported task for this model. Expected " + std::string(route.task)
        );
    }
    for (const auto & field : body.items()) {
        const auto & name = field.key();
        if (name != "model" && name != "task" && name != "input" && name != "stream" &&
            name != "options") {
            throw std::invalid_argument("Unsupported generation field: " + name);
        }
    }
    if (!body.contains("input") || !body.at("input").is_object()) {
        throw std::invalid_argument("Expected an input object");
    }
    if (body.contains("options") && !body.at("options").is_object()) {
        throw std::invalid_argument("Expected an options object");
    }
    auto options = body.contains("options") ? std::move(body["options"]) : Json::object();
    return { std::move(body["input"]), std::move(options), stream };
}

}  // namespace duckinfer
