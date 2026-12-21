#include "checkpoint_fixture.hpp"
#include "gateway/chat_completions_handler.hpp"
#include "gateway/gateway_endpoint.hpp"
#include "gateway/generation_request.hpp"
#include "gateway/media_handlers.hpp"
#include "gateway/model_router.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "transport/http_message.hpp"

#include <algorithm>
#include <array>
#include <boost/asio/io_context.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using duckinfer::ChatCompletionsHandler;
using duckinfer::GatewayEndpoint;
using duckinfer::HttpResponse;
using duckinfer::HttpStatus;
using duckinfer::SamplingConfig;
using duckinfer::protocol::EngineRequestId;
using duckinfer::protocol::Generated;
using duckinfer::protocol::GenerationFailure;
using duckinfer::test::expect;
using duckinfer::test::Json;
using duckinfer::test::TemporaryDirectory;
using duckinfer::test::write_file;

constexpr std::string_view TINY_TOKENIZER = R"json({
    "pre_tokenizer": {"type": "WhitespaceSplit"},
    "model": {
        "type": "WordLevel",
        "vocab": {"[UNK]": 0, "user": 1, "assistant": 2, "Hello": 3, "Hi!": 4},
        "unk_token": "[UNK]"
    }
})json";

constexpr std::string_view TINY_TEMPLATE =
    "{% for message in messages %}{{ message.role }} {{ message.content }} {% endfor %}"
    "{% if add_generation_prompt %}assistant{% endif %}";

constexpr std::string_view TINY_REQUEST = R"json({
    "model": "test-model",
    "messages": [{"role":"user","content":"Hello"}, {"role":"assistant","content":"Hi!"}]
})json";

HttpResponse reply_now(
    ChatCompletionsHandler &                 chat,
    std::string_view                         body,
    const ChatCompletionsHandler::Generate & generate,
    std::string                              public_id = "test-model"
) {
    std::optional<HttpResponse>  response;
    const duckinfer::ModelRouter router({ chat.bind(std::move(public_id), generate) });
    router.reply(body, [&response](HttpResponse reply) {
        expect(!response, "Chat sent multiple responses");
        response = std::move(reply);
    });
    if (!response) {
        throw std::runtime_error("Expected an immediate test response");
    }
    return std::move(*response);
}

void write_tiny_chat_tokenizer(const std::filesystem::path & fixture) {
    write_file(fixture / "tokenizer.json", TINY_TOKENIZER);
    write_file(
        fixture / "tokenizer_config.json",
        Json{
            { "chat_template", TINY_TEMPLATE },
        }
            .dump()
    );
}

void test_generation_request() {
    const auto flat = duckinfer::parse_generation_request(
        R"({"model":"test-model","messages":[{"role":"user","content":"Hi"}],"temperature":0,"stream":true})"
    );
    const auto task = duckinfer::parse_generation_request(
        R"({"model":"test-model","task":"chat","input":{"messages":[{"role":"user","content":"Hi"}]},
            "options":{"temperature":0},"stream":true})"
    );
    expect(
        flat.model == "test-model" && flat.model == task.model && flat.task == "chat" &&
            flat.task == task.task && flat.input == task.input && flat.options == task.options &&
            flat.options == Json{ { "temperature", 0 } } && flat.stream && task.stream,
        "Equivalent payloads must produce the same generation request"
    );
    // A parsed request describes the client's choice even when no such model is served.
    const auto other = duckinfer::parse_generation_request(
        R"({"model":"other","task":"generate_video","input":{"text":"Hello"}})"
    );
    expect(
        other.model == "other" && other.task == "generate_video" &&
            other.input.at("text") == "Hello" && other.options == Json::object() && !other.stream,
        "The parser must preserve the requested model and task for validation"
    );
}

void test_media_placeholders() {
    const auto check = [](auto reply, std::string_view task) {
        duckinfer::GenerationRequest request;
        request.model = "test-model";
        request.task  = task;
        request.input = { { "text", "Hello" } };
        for (const bool stream : { false, true }) {
            request.stream              = stream;
            const HttpResponse response = reply(request);
            expect(response.status == HttpStatus::BadRequest, "Media placeholder accepted a job");
            const auto   body  = Json::parse(response.body);
            const auto & error = body.at("error");
            expect(
                error.at("type") == "invalid_request_error" &&
                    error.at("message").get<std::string>().find(task) != std::string::npos,
                "Media rejection must identify the unsupported task"
            );
        }
    };
    check(duckinfer::ImageHandler::reply, "generate_image");
    check(duckinfer::VideoHandler::reply, "generate_video");
    check(duckinfer::AudioHandler::reply, "generate_audio");
}

void test_chat_completions(const std::filesystem::path & fixture) {
    write_tiny_chat_tokenizer(fixture);
    unsigned int                           calls = 0;
    ChatCompletionsHandler                 chat(fixture);
    const ChatCompletionsHandler::Generate generate =
        [&calls](
            const std::vector<std::uint32_t> &                 ids,
            std::uint32_t                                      budget,
            const SamplingConfig &                             sampling,
            const ChatCompletionsHandler::GenerationCallback & complete
        ) {
            constexpr std::array<std::uint32_t, 5> EXPECTED{ 1, 3, 2, 4, 2 };
            expect(
                std::ranges::equal(ids, EXPECTED),
                "Unexpected token IDs at the generation boundary"
            );
            expect(budget == 16 && sampling == SamplingConfig{}, "Invalid default request options");
            ++calls;
            complete(Generated{ EngineRequestId("fixture"), { 4 }, false });
            return true;
        };

    const auto response = reply_now(chat, TINY_REQUEST, generate);
    expect(
        response.status == HttpStatus::Ok && calls == 1,
        "The valid chat request did not reach generation"
    );
    const auto payload = Json::parse(response.body);
    expect(payload.at("object") == "chat.completion", "Unexpected response object type");
    expect(payload.at("model") == "test-model", "The response carries the wrong model");
    const auto & message = payload.at("choices").at(0).at("message");
    expect(
        message.at("role") == "assistant" && message.at("content") == "Hi!",
        "Unexpected decoded reply"
    );
    expect(
        payload.at("choices").at(0).at("finish_reason") == "length",
        "A full token budget did not finish with length"
    );
    const Json expected_usage{ { "prompt_tokens", 5 },
                               { "completion_tokens", 1 },
                               { "total_tokens", 6 } };
    expect(
        payload.at("usage") == expected_usage,
        "Usage did not count the template tokens passed to generation"
    );
    expect(
        Json::parse(reply_now(chat, TINY_REQUEST, generate).body).at("id") != payload.at("id"),
        "Completion IDs were reused"
    );

    constexpr std::array<std::string_view, 10> INVALID_REQUESTS{
        "{",
        R"({"model":"test-model","messages":[]})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"options":{}})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"task":42})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"task":"generate_video"})",
        R"({"model":"wrong-model","messages":[{"role":"user","content":"Hello"}]})",
        R"({"model":"test-model","messages":[{"role":"user","content":[]}]})",
        R"({"model":"test-model","messages":[{"role":"tool","content":"Hello"}]})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"stream":"true"})",
        R"({"model":"test-model","messages":[{"role":"user","content":"Hello"}],"tools":[]})",
    };
    for (const auto request : INVALID_REQUESTS) {
        const auto invalid = reply_now(chat, request, generate);
        expect(
            invalid.status == HttpStatus::BadRequest,
            "Invalid chat input did not return HTTP 400"
        );
        expect(
            Json::parse(invalid.body).at("error").at("message").is_string(),
            "Missing JSON error message"
        );
    }
    expect(calls == 2, "Invalid chat input reached generation");

    const Json unified{
        { "model", "test-model" },
        { "task", "chat" },
        { "input", { { "messages", Json::parse(TINY_REQUEST).at("messages") } } },
    };
    expect(
        reply_now(chat, unified.dump(), generate).status == HttpStatus::Ok && calls == 3,
        "Unified chat history did not preserve prompt tokens"
    );
    auto missing_task = unified;
    missing_task.erase("task");
    expect(
        reply_now(chat, missing_task.dump(), generate).status == HttpStatus::BadRequest &&
            calls == 3,
        "Requests with input must name a task before enqueue"
    );
    const auto invalid_fields = Json::parse(R"json([
        {"model":"unconfigured"},
        {"model":42},
        {"model":""},
        {"messages":[{"role":"user","content":"Hello"}]},
        {"max_tokens":12},
        {"temperature":0},
        {"task":"generate_video"},
        {"task":null},
        {"task":""},
        {"task":["chat"]},
        {"input":[]},
        {"input":{"text":42}},
        {"input":{"image":"file.png"}},
        {"input":{"text":"Hello","messages":[]}},
        {"input":{"messages":[{"role":"user","content":[]}]}},
        {"options":{"audio":true}},
        {"options":{"tools":[]}},
        {"options":"chat"},
        {"options":{"stream":true}},
        {"options":{"model":"other"}},
        {"options":{"max_tokens":0}},
        {"options":{"stream_options":{"include_usage":true}}},
        {"stream":"true"},
        {"tools":[]}
    ])json");
    for (const auto & fields : invalid_fields) {
        auto invalid = unified;
        invalid.update(fields);
        expect(
            reply_now(chat, invalid.dump(), generate).status == HttpStatus::BadRequest &&
                calls == 3,
            "Invalid generation request must fail before enqueue: " + fields.dump()
        );
    }
    const auto busy = reply_now(chat, unified.dump(), [](auto &&...) {
        return false;
    });
    expect(
        busy.status == HttpStatus::ServiceUnavailable,
        "Unified generation lost queue backpressure"
    );

    auto streaming_request      = Json::parse(TINY_REQUEST);
    streaming_request["stream"] = true;
    const auto unavailable      = reply_now(chat, streaming_request.dump(), generate);
    expect(
        unavailable.status == HttpStatus::ServiceUnavailable && calls == 3,
        "Unavailable streaming reached generation or returned the wrong status"
    );
    const auto error = Json::parse(unavailable.body).at("error");
    expect(
        error.at("type") == "server_error" &&
            error.at("message") == "Streaming chat is unavailable",
        "Unavailable streaming returned the wrong error"
    );
}

void serve_gated_chat_stream(const std::filesystem::path & fixture) {
    write_tiny_chat_tokenizer(fixture);
    boost::asio::io_context                                io;
    ChatCompletionsHandler                                 chat(fixture);
    std::optional<ChatCompletionsHandler::StreamCallbacks> pending;
    const ChatCompletionsHandler::StreamGenerate           generate =
        [&pending](
            const std::vector<std::uint32_t> &,
            std::uint32_t budget,
            const SamplingConfig &,
            ChatCompletionsHandler::StreamCallbacks callbacks
        ) {
            expect(
                !pending || pending->cancelled->load(),
                "Previous fixture request is still active"
            );
            pending = std::move(callbacks);
            if (budget == 2) {
                pending->token(4);
            }
            return true;
        };

    const duckinfer::ModelRouter router({ chat.bind("test-model", {}, generate) });
    GatewayEndpoint              endpoint(
        io,
        0,
        [](auto, auto) {
        },
        [](auto) {
        },
        [&](std::string_view            body,
            GatewayEndpoint::HttpReply  respond,
            GatewayEndpoint::HttpStream stream) {
            const auto request = Json::parse(body);
            const auto action  = request.value("fixture_action", std::string{});
            if (action == "status") {
                const char * status = "idle";
                if (pending) {
                    status = pending->cancelled->load() ? "cancelled" : "waiting";
                }
                respond({ HttpStatus::Ok, Json{ { "status", status } }.dump() });
                return;
            }
            if (action == "finish" || action == "fail") {
                expect(
                    pending && !pending->cancelled->load(),
                    "Expected a live gated generation request"
                );
                if (action == "fail") {
                    pending->finish(GenerationFailure{ EngineRequestId("gated"),
                                                       false,
                                                       "Gated generation failed" });
                } else {
                    pending->finish(Generated{ EngineRequestId("gated"), { 4 }, false });
                }
                pending.reset();
                respond({ HttpStatus::Ok, "{}" });
                return;
            }
            router.reply(body, std::move(respond), std::move(stream));
        }
    );
    endpoint.start();
    std::cout << "Stream fixture listening on " << endpoint.port() << '\n' << std::flush;
    io.run();
}

void test_mistral_boundary_tokens(const std::filesystem::path & fixture) {
    constexpr std::string_view TOKENIZER = R"json({
        "added_tokens": [
            {"id":1,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":2,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
            {"id":3,"content":"[INST]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false},
            {"id":4,"content":"[/INST]","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":false}
        ],
        "pre_tokenizer": {"type":"WhitespaceSplit"},
        "model": {
            "type":"WordLevel",
            "vocab":{"[UNK]":0,"<s>":1,"</s>":2,"[INST]":3,"[/INST]":4,"Hello":5,"Hi!":6,"Again":7},
            "unk_token":"[UNK]"
        }
    })json";
    constexpr std::string_view TEMPLATE =
        "{{ bos_token }}{% for message in messages %}"
        "{% if message.role == 'user' %}[INST] {{ message.content }} [/INST]"
        "{% elif message.role == 'assistant' %}{{ message.content + eos_token + ' ' }}"
        "{% endif %}{% endfor %}";
    const Json config = {
        { "chat_template", TEMPLATE },
        { "bos_token", "<s>" },
        { "eos_token", { { "__type", "AddedToken" }, { "content", "</s>" } } },
    };
    std::filesystem::create_directory(fixture);
    write_file(fixture / "tokenizer.json", TOKENIZER);
    write_file(fixture / "tokenizer_config.json", config.dump());

    std::vector<std::uint32_t>             received;
    ChatCompletionsHandler                 chat(fixture);
    const ChatCompletionsHandler::Generate generate =
        [&received](
            std::vector<std::uint32_t> ids,
            std::uint32_t,
            const SamplingConfig &,
            const ChatCompletionsHandler::GenerationCallback & complete
        ) {
            received = std::move(ids);
            complete(Generated{ EngineRequestId("mistral"), { 2 }, true });
            return true;
        };

    constexpr std::string_view             SINGLE_TURN = R"json({
        "model": "mistral-test",
        "messages": [{"role":"user","content":"Hello"}]
    })json";
    constexpr std::array<std::uint32_t, 4> SINGLE_TURN_IDS{ 1, 3, 5, 4 };
    expect(
        reply_now(chat, SINGLE_TURN, generate, "mistral-test").status == HttpStatus::Ok,
        "The single-turn Mistral request failed"
    );
    expect(
        std::ranges::equal(received, SINGLE_TURN_IDS),
        "The single-turn Mistral prompt lost the BOS token"
    );

    constexpr std::string_view             MULTI_TURN = R"json({
        "model": "mistral-test",
        "messages": [
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi!"},
            {"role":"user","content":"Again"}
        ]
    })json";
    constexpr std::array<std::uint32_t, 9> MULTI_TURN_IDS{ 1, 3, 5, 4, 6, 2, 3, 7, 4 };
    expect(
        reply_now(chat, MULTI_TURN, generate, "mistral-test").status == HttpStatus::Ok,
        "The multi-turn Mistral request failed"
    );
    expect(
        std::ranges::equal(received, MULTI_TURN_IDS),
        "The multi-turn Mistral prompt has incorrect BOS or EOS tokens"
    );
}

void test_qwen_reference(const std::filesystem::path & fixture) {
    constexpr auto                         REPO_ID = "Qwen/Qwen2.5-0.5B-Instruct";
    constexpr std::string_view             REQUEST = R"json({
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "messages": [
            {"role":"user","content":"Hello"},
            {"role":"assistant","content":"Hi!"},
            {"role":"user","content":"And caf\u00e9?"}
        ]
    })json";
    bool                                   matched = false;
    ChatCompletionsHandler                 chat(fixture);
    const ChatCompletionsHandler::Generate generate =
        [&matched](
            const std::vector<std::uint32_t> & ids,
            std::uint32_t,
            const SamplingConfig &,
            const ChatCompletionsHandler::GenerationCallback & complete
        ) {
            constexpr std::array<std::uint32_t, 45> EXPECTED{
                151644, 8948,   198,   2610,   525,    1207,   16948,  11,     3465,
                553,    54364,  14817, 13,     1446,   525,    264,    10950,  17847,
                13,     151645, 198,   151644, 872,    198,    9707,   151645, 198,
                151644, 77091,  198,   13048,  0,      151645, 198,    151644, 872,
                198,    3036,   51950, 30,     151645, 198,    151644, 77091,  198,
            };
            matched = std::ranges::equal(ids, EXPECTED);
            complete(Generated{ EngineRequestId("qwen"), { 151645 }, true });
            return true;
        };
    expect(
        reply_now(chat, REQUEST, generate, REPO_ID).status == HttpStatus::Ok && matched,
        "Qwen chat input differs from the pinned Hugging Face IDs"
    );
    std::cout << "Matched 45 Qwen chat token IDs against the pinned Hugging Face reference\n";
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::span args(argv, static_cast<std::size_t>(argc));
        if (args.size() == 3 && std::string_view(args[1]) == "--serve-stream-fixture") {
            serve_gated_chat_stream(args[2]);
            return EXIT_SUCCESS;
        }
        const TemporaryDirectory directory;
        test_generation_request();
        test_media_placeholders();
        test_chat_completions(directory.path());
        test_mistral_boundary_tokens(directory.path() / "mistral");
        if (args.size() == 2) {
            test_qwen_reference(args[1]);
        }
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
