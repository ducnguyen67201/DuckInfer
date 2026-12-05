#include "chat_completions.hpp"

#include "model/checkpoint_cache.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/sampling_json.hpp"
#include "tokenizer/tokenizer.hpp"
#include "websocket_endpoint.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace duckinfer {
namespace {

using Json         = nlohmann::json;
using HttpResponse = WebSocketEndpoint::HttpResponse;

constexpr std::uint32_t DEFAULT_GENERATION_TOKENS = 16;

struct ChatRequest {
    std::string    model_id;
    Json           messages;
    std::uint32_t  max_tokens;
    SamplingConfig sampling;
};

HttpResponse error_response(unsigned int status, std::string_view type, std::string_view message) {
    return { status, Json{ { "error", { { "message", message }, { "type", type } } } }.dump() };
}

HttpResponse completion_error() {
    return error_response(500, "server_error", "Could not complete the chat request");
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

std::uint32_t read_max_tokens(const Json & request) {
    const auto field = request.find("max_tokens");
    if (field == request.end()) {
        return DEFAULT_GENERATION_TOKENS;
    }
    if (field->is_number_unsigned()) {
        const auto value = field->get<std::uint64_t>();
        if (value > 0 && value <= protocol::MAX_GENERATION_TOKENS) {
            return static_cast<std::uint32_t>(value);
        }
    }
    throw std::invalid_argument("max_tokens must be an integer between 1 and " +
                                std::to_string(protocol::MAX_GENERATION_TOKENS));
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
    auto sampling_fields = Json::object();
    for (const auto & field : request.items()) {
        const auto & name = field.key();
        if (sampling_json::is_field(name)) {
            sampling_fields[name] = field.value();
        } else if (name != "model" && name != "messages" && name != "stream" && name != "max_tokens") {
            throw std::invalid_argument("Unsupported chat request field: " + name);
        }
    }
    for (const auto & message : *messages) {
        validate_chat_message(message);
    }
    return {
        .model_id   = std::string(model_id),
        .messages   = std::move(*messages),
        .max_tokens = read_max_tokens(request),
        .sampling   = sampling_json::parse(sampling_fields),
    };
}

HttpResponse completion_response(const protocol::GenerationResult & result,
                                 const model::Tokenizer &           tokenizer,
                                 std::string_view                   model_id,
                                 std::uint64_t                      completion_id) {
    try {
        if (const auto * failure = std::get_if<protocol::GenerationFailure>(&result)) {
            return failure->invalid_request ? error_response(400, "invalid_request_error", failure->message) :
                                              error_response(500, "server_error", failure->message);
        }

        const auto & generated = std::get<protocol::Generated>(result);
        auto         tokens    = std::span(generated.token_ids);
        if (generated.reached_eos && !tokens.empty()) {
            tokens = tokens.first(tokens.size() - 1);
        }
        const auto content = tokens.empty() ? std::string{} : tokenizer.decode(tokens);
        const auto created = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
        const Json message = {
            { "role", "assistant" },
            { "content", content },
        };
        const Json choice = {
            { "index", 0 },
            { "message", message },
            { "finish_reason", generated.reached_eos ? "stop" : "length" },
        };
        const Json response = {
            { "id", "chatcmpl-" + std::to_string(completion_id) },
            { "object", "chat.completion" },
            { "created", created.time_since_epoch().count() },
            { "model", model_id },
            { "choices", Json::array({ choice }) },
        };
        return { 200, response.dump() };
    } catch (const std::exception &) {
        return completion_error();
    }
}

}  // namespace

ChatCompletions::ChatCompletions(std::string model_id, const std::filesystem::path & tokenizer_snapshot) :
    model_id_(std::move(model_id)),
    chat_template_(tokenizer_snapshot / model::checkpoint_cache::TOKENIZER_CONFIG_FILENAME),
    tokenizer_(std::make_shared<model::Tokenizer>(tokenizer_snapshot / model::checkpoint_cache::TOKENIZER_FILENAME)) {}

void ChatCompletions::reply(std::string_view body, const Generate & generate, WebSocketEndpoint::HttpReply respond) {
    ChatRequest request;
    try {
        request = parse_chat_request(body);
    } catch (const std::invalid_argument & error) {
        respond(error_response(400, "invalid_request_error", error.what()));
        return;
    }
    if (request.model_id != model_id_) {
        respond(error_response(400, "invalid_request_error", "The requested model does not match the served model"));
        return;
    }

    const auto finish = std::make_shared<const WebSocketEndpoint::HttpReply>(std::move(respond));
    try {
        const auto prompt    = chat_template_.render(request.messages.dump());
        auto       token_ids = tokenizer_->encode(prompt);
        if (generate(std::move(token_ids), request.max_tokens, request.sampling,
                     [finish, tokenizer = tokenizer_, model_id = model_id_,
                      completion_id = next_completion_id_++](const protocol::GenerationResult & result) {
                         (*finish)(completion_response(result, *tokenizer, model_id, completion_id));
                     })) {
            return;
        }
    } catch (const std::exception &) {
        (*finish)(completion_error());
        return;
    }
    (*finish)(error_response(503, "server_error", "The generation queue is unavailable"));
}

WebSocketEndpoint::HttpResponse ChatCompletions::unavailable() {
    return error_response(503, "server_error", "Chat completions require a served model with a chat tokenizer");
}

}  // namespace duckinfer
