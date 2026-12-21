#include "chat_completions_handler.hpp"

#include "gateway_endpoint.hpp"
#include "generation_request.hpp"
#include "model/checkpoint_cache.hpp"
#include "model/generation_task.hpp"
#include "model_router.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "sampling/sampling_json.hpp"
#include "tokenizer/tokenizer.hpp"
#include "transport/http_message.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

using Json = nlohmann::json;

constexpr std::uint32_t DEFAULT_GENERATION_TOKENS = 16;

struct ChatRequest {
    Json           messages;
    std::uint32_t  max_tokens;
    SamplingConfig sampling;
    bool           stream;
    bool           include_usage;
};

HttpResponse completion_error() {
    return http_error_response(
        HttpStatus::InternalServerError,
        "Could not complete the chat request"
    );
}

HttpResponse failure_response(const protocol::GenerationFailure & failure) {
    const auto code =
        failure.invalid_request ? HttpStatus::BadRequest : HttpStatus::InternalServerError;
    return http_error_response(code, failure.message);
}

HttpResponse unavailable_queue() {
    return http_error_response(
        HttpStatus::ServiceUnavailable,
        "The generation queue is unavailable"
    );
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
    throw std::invalid_argument(
        "max_tokens must be an integer between 1 and " +
        std::to_string(protocol::MAX_GENERATION_TOKENS)
    );
}

bool read_include_usage(const Json & request, bool stream) {
    const auto options = request.find("stream_options");
    if (options == request.end() || options->is_null()) {
        return false;
    }
    if (!stream || !options->is_object()) {
        throw std::invalid_argument("stream_options must be an object and requires stream: true");
    }
    for (const auto & option : options->items()) {
        if (option.key() != "include_usage") {
            throw std::invalid_argument("Unsupported stream_options field: " + option.key());
        }
        if (!option.value().is_boolean()) {
            throw std::invalid_argument("stream_options.include_usage must be a boolean");
        }
    }
    return options->value("include_usage", false);
}

ChatRequest prepare_chat_request(GenerationRequest & request) {
    auto & input = request.input;
    if (input.size() != 1 || (!input.contains("text") && !input.contains("messages"))) {
        throw std::invalid_argument("Chat input requires exactly one of text or messages");
    }
    Json messages;
    if (input.contains("text")) {
        messages =
            Json::array({ { { "role", "user" }, { "content", text_field(input, "text") } } });
    } else {
        messages = std::move(input["messages"]);
    }
    if (!messages.is_array() || messages.empty()) {
        throw std::invalid_argument("Expected a non-empty messages array");
    }
    auto sampling_fields = Json::object();
    for (const auto & field : request.options.items()) {
        const auto & name = field.key();
        if (sampling_json::is_field(name)) {
            sampling_fields[name] = field.value();
        } else if (name != "max_tokens" && name != "stream_options") {
            throw std::invalid_argument("Unsupported chat request field: " + name);
        }
    }
    for (const auto & message : messages) {
        validate_chat_message(message);
    }
    return {
        .messages      = std::move(messages),
        .max_tokens    = read_max_tokens(request.options),
        .sampling      = sampling_json::parse(sampling_fields),
        .stream        = request.stream,
        .include_usage = read_include_usage(request.options, request.stream),
    };
}

Json token_usage(std::size_t prompt_token_count, const protocol::Generated & generated) {
    const auto completion_token_count = generated.token_ids.size();
    return {
        { "prompt_tokens", prompt_token_count },
        { "completion_tokens", completion_token_count },
        { "total_tokens", prompt_token_count + completion_token_count },
    };
}

HttpResponse completion_response(
    const protocol::GenerationResult & result,
    const model::Tokenizer &           tokenizer,
    std::string_view                   model_id,
    std::uint64_t                      completion_id,
    std::size_t                        prompt_token_count
) {
    try {
        if (const auto * failure = std::get_if<protocol::GenerationFailure>(&result)) {
            return failure_response(*failure);
        }

        const auto & generated = std::get<protocol::Generated>(result);
        auto         tokens    = std::span(generated.token_ids);
        if (generated.reached_eos && !tokens.empty()) {
            tokens = tokens.first(tokens.size() - 1);
        }
        const auto content = tokens.empty() ? std::string{} : tokenizer.decode(tokens);
        const auto created =
            std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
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
            { "usage", token_usage(prompt_token_count, generated) },
        };
        return { HttpStatus::Ok, response.dump() };
    } catch (const std::exception &) {
        return completion_error();
    }
}

class ChatCompletionStream : public std::enable_shared_from_this<ChatCompletionStream> {
  public:
    ChatCompletionStream(
        GatewayEndpoint::HttpReply   respond,
        GatewayEndpoint::HttpStream  stream,
        model::TokenizerDecodeStream decoder,
        std::string                  model_id,
        std::uint64_t                completion_id,
        std::optional<std::size_t>   usage_prompt_token_count
    ) :
        respond_(std::move(respond)),
        stream_(std::move(stream)),
        decoder_(std::move(decoder)),
        model_id_(std::move(model_id)),
        id_("chatcmpl-" + std::to_string(completion_id)),
        created_(std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now())
                     .time_since_epoch()
                     .count()),
        usage_prompt_token_count_(usage_prompt_token_count) {}

    void start(
        const ChatCompletionsHandler::StreamGenerate & generate,
        const ChatRequest &                            request,
        std::vector<std::uint32_t>                     token_ids
    ) {
        // The connection owns the stream state. Posted worker events keep a weak reference.
        stream_.watch_disconnect([self = shared_from_this()] {
            self->cancel();
        });
        const auto weak = weak_from_this();
        if (!generate(
                std::move(token_ids),
                request.max_tokens,
                request.sampling,
                ChatCompletionsHandler::StreamCallbacks{
                    .token =
                        [weak](std::uint32_t token_id) {
                            if (const auto active = weak.lock()) {
                                active->token(token_id);
                            }
                        },
                    .finish =
                        [weak](const protocol::GenerationResult & result) {
                            if (const auto active = weak.lock()) {
                                active->complete(result);
                            }
                        },
                    .cancelled = stream_.cancelled,
                }
            )) {
            fail(unavailable_queue());
        }
    }

  private:
    void cancel() const noexcept { stream_.cancelled->store(true); }

    void token(std::uint32_t token_id) {
        if (finished_ || stream_.cancelled->load()) {
            return;
        }
        try {
            if (!write_text(decoder_.push(token_id))) {
                cancel();
            }
        } catch (const std::exception &) {
            fail(completion_error());
        }
    }

    void complete(const protocol::GenerationResult & result) {
        if (finished_ || stream_.cancelled->load()) {
            return;
        }
        if (const auto * failure = std::get_if<protocol::GenerationFailure>(&result)) {
            fail(failure_response(*failure));
            return;
        }
        try {
            const auto & generated = std::get<protocol::Generated>(result);
            if (write_text(decoder_.finish()) && begin() &&
                chunk(Json::object(), generated.reached_eos ? "stop" : "length") &&
                (!usage_prompt_token_count_ ||
                 write_chunk(Json::array(), token_usage(*usage_prompt_token_count_, generated))) &&
                stream_.write("data: [DONE]\n\n")) {
                stream_.finish();
            } else {
                cancel();
            }
            finished_ = true;
        } catch (const std::exception &) {
            fail(completion_error());
        }
    }

    void fail(HttpResponse response) {
        if (finished_ || stream_.cancelled->load()) {
            return;
        }
        finished_ = true;
        if (started_) {
            if (stream_.write("data: " + response.body + "\n\n")) {
                stream_.finish();
            }
        } else {
            respond_(std::move(response));
        }
        cancel();
    }

    bool begin() {
        if (!started_) {
            started_ = chunk(Json{ { "role", "assistant" } }, nullptr);
        }
        return started_;
    }

    bool write_text(std::string text) {
        return text.empty() || (begin() && chunk(Json{ { "content", std::move(text) } }, nullptr));
    }

    bool chunk(Json delta, Json finish_reason) {
        const Json choice{
            { "index", 0 },
            { "delta", std::move(delta) },
            { "finish_reason", std::move(finish_reason) },
        };
        return write_chunk(Json::array({ choice }));
    }

    bool write_chunk(Json choices, Json usage = nullptr) {
        Json response{
            { "id", id_ },          { "object", "chat.completion.chunk" }, { "created", created_ },
            { "model", model_id_ }, { "choices", std::move(choices) },
        };
        if (usage_prompt_token_count_) {
            response["usage"] = std::move(usage);
        }
        return stream_.write("data: " + response.dump() + "\n\n");
    }

    GatewayEndpoint::HttpReply   respond_;
    GatewayEndpoint::HttpStream  stream_;
    model::TokenizerDecodeStream decoder_;
    std::string                  model_id_;
    std::string                  id_;
    std::int64_t                 created_;
    std::optional<std::size_t>   usage_prompt_token_count_;
    bool                         started_  = false;
    bool                         finished_ = false;
};

}  // namespace

ChatCompletionsHandler::ChatCompletionsHandler(const std::filesystem::path & tokenizer_snapshot) :
    chat_template_(tokenizer_snapshot / model::checkpoint_cache::TOKENIZER_CONFIG_FILENAME),
    tokenizer_(std::make_shared<model::Tokenizer>(
        tokenizer_snapshot / model::checkpoint_cache::TOKENIZER_FILENAME
    )) {}

ServedRoute ChatCompletionsHandler::bind(
    std::string    public_id,
    Generate       generate,
    StreamGenerate stream_generate
) & {
    return {
        std::move(public_id),
        model::GenerationTask::Chat,
        [this, generate = std::move(generate), stream_generate = std::move(stream_generate)](
            GenerationRequest           request,
            GatewayEndpoint::HttpReply  respond,
            GatewayEndpoint::HttpStream stream
        ) {
            reply(
                std::move(request),
                generate,
                std::move(respond),
                stream_generate,
                std::move(stream)
            );
        },
    };
}

void ChatCompletionsHandler::reply(
    GenerationRequest           incoming,
    const Generate &            generate,
    GatewayEndpoint::HttpReply  respond,
    const StreamGenerate &      stream_generate,
    GatewayEndpoint::HttpStream stream
) {
    ChatRequest request;
    try {
        request = prepare_chat_request(incoming);
    } catch (const std::invalid_argument & error) {
        respond(http_error_response(HttpStatus::BadRequest, error.what()));
        return;
    }

    if (request.stream && (!stream_generate || !stream.write || !stream.finish ||
                           !stream.cancelled || !stream.watch_disconnect)) {
        respond(http_error_response(HttpStatus::ServiceUnavailable, "Streaming chat is unavailable")
        );
        return;
    }
    if (!request.stream && !generate) {
        respond(http_error_response(HttpStatus::ServiceUnavailable, "Chat is unavailable"));
        return;
    }
    const auto finish = std::make_shared<const GatewayEndpoint::HttpReply>(std::move(respond));
    try {
        const auto prompt             = chat_template_.render(request.messages.dump());
        auto       token_ids          = tokenizer_->encode(prompt);
        const auto prompt_token_count = token_ids.size();
        if (request.stream) {
            const auto usage_prompt_token_count =
                request.include_usage ? std::optional{ prompt_token_count } : std::nullopt;
            const auto completion = std::make_shared<ChatCompletionStream>(
                *finish,
                std::move(stream),
                tokenizer_->start_decode_stream(),
                std::move(incoming.model),
                next_completion_id_++,
                usage_prompt_token_count
            );
            completion->start(stream_generate, request, std::move(token_ids));
            return;
        }

        const auto         completion_id = next_completion_id_++;
        GenerationCallback on_complete =
            [finish,
             tokenizer = tokenizer_,
             model_id  = std::move(incoming.model),
             completion_id,
             prompt_token_count](const protocol::GenerationResult & result) {
                auto response = completion_response(
                    result,
                    *tokenizer,
                    model_id,
                    completion_id,
                    prompt_token_count
                );
                (*finish)(std::move(response));
            };

        const bool queued = generate(
            std::move(token_ids),
            request.max_tokens,
            request.sampling,
            std::move(on_complete)
        );
        if (queued) {
            return;
        }
    } catch (const std::exception &) {
        (*finish)(completion_error());
        return;
    }
    (*finish)(unavailable_queue());
}

}  // namespace duckinfer
