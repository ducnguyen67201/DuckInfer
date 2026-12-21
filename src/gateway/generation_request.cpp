#include "generation_request.hpp"

#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer {
namespace {

using Json = nlohmann::json;

std::string required_string(const Json & body, const char * name) {
    const auto field = body.find(name);
    if (field == body.end() || !field->is_string() ||
        field->get_ref<const std::string &>().empty()) {
        throw std::invalid_argument(std::string("Expected a non-empty string field: ") + name);
    }
    return field->get<std::string>();
}

}  // namespace

GenerationRequest parse_generation_request(std::string_view body) {
    auto payload = Json::parse(body, nullptr, false);
    if (!payload.is_object() || body.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected a JSON object");
    }

    GenerationRequest request;
    request.model = required_string(payload, "model");
    if (payload.contains("stream") && !payload.at("stream").is_boolean()) {
        throw std::invalid_argument("stream must be a boolean");
    }
    request.stream = payload.value("stream", false);

    const bool has_messages = payload.contains("messages");
    if (has_messages == payload.contains("input")) {
        throw std::invalid_argument("Provide exactly one of messages or input");
    }
    request.task =
        has_messages && !payload.contains("task") ? "chat" : required_string(payload, "task");
    payload.erase("model");
    payload.erase("task");
    payload.erase("stream");

    if (has_messages) {
        if (payload.contains("options")) {
            throw std::invalid_argument("Place generation options alongside messages");
        }
        request.input["messages"] = std::move(payload.at("messages"));
        payload.erase("messages");
        request.options = std::move(payload);
        return request;
    }

    for (const auto & field : payload.items()) {
        if (field.key() != "input" && field.key() != "options") {
            throw std::invalid_argument("Unsupported generation field: " + field.key());
        }
    }
    if (!payload.at("input").is_object()) {
        throw std::invalid_argument("Expected an input object");
    }
    if (payload.contains("options") && !payload.at("options").is_object()) {
        throw std::invalid_argument("Expected an options object");
    }
    request.input = std::move(payload.at("input"));
    request.options =
        payload.contains("options") ? std::move(payload.at("options")) : Json::object();
    return request;
}

}  // namespace duckinfer
