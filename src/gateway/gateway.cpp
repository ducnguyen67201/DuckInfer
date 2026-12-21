#include "gateway.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "chat_completions_handler.hpp"
#include "engine_client.hpp"
#include "engine_worker.hpp"
#include "gateway_endpoint.hpp"
#include "request_stream_router.hpp"
#include "sampling/sampling_config.hpp"

#include <uv.h>

#include <atomic>
#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>
#include <boost/asio/signal_set.hpp>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

using Json         = nlohmann::json;
using ConnectionId = GatewayEndpoint::ConnectionId;

struct GenerateRequest {
    ClientRequestId request_id;
    std::string     prompt;
};

std::string read_string(const Json & message, const char * field) {
    const auto value = message.find(field);
    if (value == message.end() || !value->is_string()) {
        throw std::invalid_argument(std::string("Expected a string field: ") + field);
    }
    return value->get<std::string>();
}

GenerateRequest decode_request(std::string_view payload) {
    const auto message = Json::parse(payload, nullptr, false);
    if (!message.is_object() || payload.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected a JSON object");
    }
    if (read_string(message, "type") != "generate") {
        throw std::invalid_argument("Expected a generate request");
    }

    return GenerateRequest{ ClientRequestId{ read_string(message, "request_id") },
                            read_string(message, "prompt") };
}

std::string encode_event(const ClientRequestId & request_id, const protocol::Event & event) {
    if (const auto * delta = std::get_if<protocol::Delta>(&event)) {
        return Json{
            { "type", "delta" },
            { "request_id", request_id.value() },
            { "seq", delta->seq },
            { "text", delta->text },
        }
            .dump();
    }
    const auto & finished = std::get<protocol::Finished>(event);
    return Json{
        { "type", "finished" },
        { "request_id", request_id.value() },
        { "last_seq", finished.last_seq },
    }
        .dump();
}

class GatewayServer {
  public:
    GatewayServer(
        const std::string &                     engine_endpoint,
        std::uint16_t                           port,
        std::optional<ChatCompletionsHandler> & chat_handler
    ) :
        endpoint_(
            io_,
            port,
            [this](ConnectionId connection, std::string_view payload) {
                accept_request(connection, payload);
            },
            [this](ConnectionId connection) {
                engine_worker_.discard(routes_.disconnect(connection));
            },
            [this, &chat_handler](
                GatewayEndpoint::GenerationRequest request,
                GatewayEndpoint::HttpReply         respond,
                GatewayEndpoint::HttpStream        stream
            ) {
                if (!chat_handler.has_value()) {
                    respond(ChatCompletionsHandler::unavailable());
                    return;
                }
                chat_handler->reply(
                    request,
                    [this](
                        std::vector<std::uint32_t>      token_ids,
                        std::uint32_t                   max_new_tokens,
                        SamplingConfig                  sampling,
                        EngineWorker::GenerationHandler deliver
                    ) {
                        return enqueue_chat(
                            std::move(token_ids),
                            max_new_tokens,
                            sampling,
                            std::move(deliver)
                        );
                    },
                    std::move(respond),
                    [this](
                        std::vector<std::uint32_t>              token_ids,
                        std::uint32_t                           max_new_tokens,
                        SamplingConfig                          sampling,
                        ChatCompletionsHandler::StreamCallbacks stream_callbacks
                    ) {
                        return enqueue_chat(
                            std::move(token_ids),
                            max_new_tokens,
                            sampling,
                            std::move(stream_callbacks.finish),
                            std::move(stream_callbacks.token),
                            std::move(stream_callbacks.cancelled)
                        );
                    },
                    std::move(stream)
                );
            }
        ),
        signals_(io_, SIGINT, SIGTERM),
        engine_worker_(
            engine_endpoint,
            [this](protocol::Event event) {
                boost::asio::post(io_, [this, event = std::move(event)] {
                    deliver_event(event);
                });
            },
            [this](protocol::EngineRequestId request_id, std::string error) {
                boost::asio::post(
                    io_,
                    [this, request_id = std::move(request_id), error = std::move(error)] {
                        fail_request(request_id, error);
                    }
                );
            }
        ) {}

    void run() {
        signals_.async_wait([this](const auto & error, int) {
            if (!error) {
                io_.stop();
            }
        });
        endpoint_.start();
        const auto                    port = endpoint_.port();
        const terminal_color::Palette output(stdout);
        std::cout << output.apply(terminal_color::Style::Success, "Gateway ready")
                  << " ws://127.0.0.1:" << port << "/generate\n"
                  << "(Gateway pid=" << uv_os_getpid() << ") "
                  << output.apply(terminal_color::Style::Accent, "HTTP chat")
                  << " POST http://127.0.0.1:" << port << "/v1/chat/completions\n"
                  << "(Gateway pid=" << uv_os_getpid() << ") "
                  << output.apply(terminal_color::Style::Accent, "HTTP generation")
                  << " POST http://127.0.0.1:" << port << "/v1/generate\n"
                  << std::flush;
        io_.run();
    }

  private:
    bool enqueue_chat(
        std::vector<std::uint32_t>              token_ids,
        std::uint32_t                           max_new_tokens,
        const SamplingConfig &                  sampling,
        EngineWorker::GenerationHandler         deliver,
        EngineWorker::TokenHandler              on_token  = {},
        std::shared_ptr<const std::atomic_bool> cancelled = {}
    ) {
        auto request = protocol::Generate{
            protocol::EngineRequestId{ std::string(protocol::CHAT_REQUEST_ID_PREFIX) +
                                       std::to_string(next_chat_id_++) },
            std::move(token_ids),
            max_new_tokens,
            sampling,
            static_cast<bool>(on_token),
        };
        EngineWorker::TokenHandler post_token;
        if (on_token) {
            const auto handler =
                std::make_shared<const EngineWorker::TokenHandler>(std::move(on_token));
            post_token = [this, handler](std::uint32_t token_id) {
                boost::asio::post(io_, [handler, token_id] {
                    (*handler)(token_id);
                });
            };
        }
        return engine_worker_.enqueue_generation(
            std::move(request),
            [this, deliver = std::move(deliver)](protocol::GenerationResult result) mutable {
                boost::asio::post(
                    io_,
                    [deliver = std::move(deliver), result = std::move(result)]() mutable {
                        deliver(std::move(result));
                    }
                );
            },
            std::move(post_token),
            std::move(cancelled)
        );
    }

    void accept_request(ConnectionId connection, std::string_view payload) {
        try {
            auto       request   = decode_request(payload);
            const auto engine_id = routes_.register_request(connection, request.request_id);

            const bool queued =
                engine_worker_.enqueue_request(protocol::Submit{ engine_id,
                                                                 std::move(request.prompt) });
            if (!queued) {
                fail_request(engine_id, "The engine request queue is full");
            }
        } catch (const std::exception & error) {
            endpoint_.send_websocket(
                connection,
                Json{
                    { "type", "error" },
                    { "message", error.what() },
                }
                    .dump()
            );
        }
    }

    void deliver_event(const protocol::Event & event) {
        const auto & engine_id = std::visit(
            [](const auto & reply) -> const protocol::EngineRequestId & {
                return reply.request_id;
            },
            event
        );
        const auto route = routes_.find(engine_id);
        if (!route) {
            return;
        }

        const bool queued = endpoint_.send_websocket(
            route->connection,
            encode_event(route->client_request_id, event)
        );
        if (!queued || std::holds_alternative<protocol::Finished>(event)) {
            routes_.finish(engine_id);
        }
    }

    void fail_request(const protocol::EngineRequestId & engine_id, const std::string & error) {
        if (const auto route = routes_.find(engine_id)) {
            endpoint_.send_websocket(
                route->connection,
                Json{
                    { "type", "error" },
                    { "request_id", route->client_request_id.value() },
                    { "message", error },
                }
                    .dump()
            );
            routes_.finish(engine_id);
        }
    }

    boost::asio::io_context io_;
    RequestStreamRouter     routes_;
    GatewayEndpoint         endpoint_;
    boost::asio::signal_set signals_;
    std::uint64_t           next_chat_id_ = 1;
    EngineWorker            engine_worker_;
};

}  // namespace

Gateway::Gateway(std::string engine_endpoint) : engine_endpoint_(std::move(engine_endpoint)) {
    transport::validate_local_engine_address(engine_endpoint_);
}

std::string Gateway::run(const protocol::Submit & request, std::chrono::milliseconds timeout)
    const {
    EngineClient client(engine_endpoint_);
    return client.submit(request, timeout);
}

void Gateway::serve(std::uint16_t port, std::optional<ChatCompletionsHandler> & chat_handler)
    const {
    GatewayServer server(engine_endpoint_, port, chat_handler);
    server.run();
}

}  // namespace duckinfer
