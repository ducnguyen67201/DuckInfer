#include "chat_completions.hpp"

#include "model/checkpoint_cache.hpp"
#include "tokenizer/tokenizer.hpp"
#include "websocket_endpoint.hpp"

#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer {
namespace {

using Json         = nlohmann::json;
using HttpResponse = WebSocketEndpoint::HttpResponse;

struct ChatRequest {
    std::string model_id;
    Json        messages;
};

std::string read_chat_template(const std::filesystem::path & snapshot) {
    std::ifstream file(snapshot / model::checkpoint_cache::TOKENIZER_CONFIG_FILENAME);
    const auto    config = Json::parse(file, nullptr, false);
    const auto    recipe = config.find("chat_template");
    if (recipe == config.end() || !recipe->is_string() || recipe->get_ref<const std::string &>().empty()) {
        throw std::runtime_error("Expected a non-empty chat_template string in tokenizer_config.json");
    }
    return recipe->get<std::string>();
}

HttpResponse error_response(unsigned int status, std::string_view type, std::string_view message) {
    return { status, Json{ { "error", { { "message", message }, { "type", type } } } }.dump() };
}

std::string_view text_field(const Json & object, const char * name) {
    const auto field = object.find(name);
    if (field == object.end() || !field->is_string()) {
        throw std::invalid_argument(std::string("Expected a string field: ") + name);
    }
    return field->get_ref<const std::string &>();
}

void validate_chat_message(const Json & message) {
    if (!message.is_object() || message.size() != 2) {
        throw std::invalid_argument("Each message must contain only role and text content");
    }
    const auto role = text_field(message, "role");
    if (role != "system" && role != "user" && role != "assistant") {
        throw std::invalid_argument("Message role must be system, user or assistant");
    }
    const auto content = message.find("content");
    if (content == message.end() || !content->is_string()) {
        throw std::invalid_argument("Message content must be text");
    }
}

ChatRequest parse_chat_request(std::string_view body) {
    auto request = Json::parse(body, nullptr, false);
    if (!request.is_object() || body.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected a JSON object");
    }
    const auto model_id = text_field(request, "model");
    const auto messages = request.find("messages");
    if (messages == request.end() || !messages->is_array() || messages->empty()) {
        throw std::invalid_argument("Expected a non-empty messages array");
    }
    const auto stream = request.find("stream");
    if (stream != request.end() && (!stream->is_boolean() || stream->get<bool>())) {
        throw std::invalid_argument("Chat completions require stream to be omitted or false");
    }
    for (const auto & field : request.items()) {
        if (field.key() != "model" && field.key() != "messages" && field.key() != "stream") {
            throw std::invalid_argument("Unsupported chat request field: " + field.key());
        }
    }
    for (const auto & message : *messages) {
        validate_chat_message(message);
    }
    return { std::string(model_id), std::move(*messages) };
}

}  // namespace

ChatCompletions::ChatCompletions(std::string                   model_id,
                                 const std::filesystem::path & tokenizer_snapshot,
                                 Generate                      generate) :
    model_id_(std::move(model_id)),
    chat_template_(read_chat_template(tokenizer_snapshot)),
    tokenizer_(tokenizer_snapshot / model::checkpoint_cache::TOKENIZER_FILENAME),
    generate_(std::move(generate)) {}

WebSocketEndpoint::HttpResponse ChatCompletions::reply(std::string_view body) {
    ChatRequest request;
    try {
        request = parse_chat_request(body);
    } catch (const std::invalid_argument & error) {
        return error_response(400, "invalid_request_error", error.what());
    }
    if (request.model_id != model_id_) {
        return error_response(400, "invalid_request_error", "The requested model does not match the served model");
    }

    try {
        const auto prompt     = chat_template_.render(request.messages.dump());
        const auto token_ids  = tokenizer_.encode(prompt);
        const auto completion = generate_(token_ids);
        const auto created    = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
        const Json message    = {
            { "role",    "assistant" },
            { "content", completion  },
        };
        const Json choice = {
            { "index",         0       },
            { "message",       message },
            { "finish_reason", "stop"  },
        };
        const Json response = {
            { "id",      "chatcmpl-" + std::to_string(next_completion_id_++) },
            { "object",  "chat.completion"                                   },
            { "created", created.time_since_epoch().count()                  },
            { "model",   model_id_                                           },
            { "choices", Json::array({ choice })                             },
        };
        return { 200, response.dump() };
    } catch (const std::exception &) {
        return error_response(500, "server_error", "Could not complete the chat request");
    }
}

WebSocketEndpoint::HttpResponse ChatCompletions::unavailable() {
    return error_response(503, "server_error", "Chat completions require a served model with a chat tokenizer");
}

}  // namespace duckinfer
