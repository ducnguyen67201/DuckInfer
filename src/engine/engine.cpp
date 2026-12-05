#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "backend/execution_backend.hpp"
#include "model/safetensors.hpp"
#include "model_runner.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <zmq.hpp>
#include <zmq_addon.hpp>

namespace duckinfer {
namespace {

using terminal_color::Palette;
using terminal_color::Style;

constexpr int              REPLY_SEND_TIMEOUT_MS = 500;
constexpr std::string_view FIXED_REPLY           = "DuckInfer engine reply";

struct ReceivedRequest {
    zmq::message_t    routing_identity;
    protocol::Request request;
};

void discard_remaining_request_frames(zmq::socket_t & socket, zmq::message_t & request_frame) {
    while (request_frame.more()) {
        if (!socket.recv(request_frame)) {
            throw std::runtime_error("Could not finish reading an IPC request");
        }
    }
}

ReceivedRequest receive_request(zmq::socket_t & socket) {
    zmq::message_t routing_identity;
    zmq::message_t request_frame;
    if (!socket.recv(routing_identity) || !routing_identity.more() || !socket.recv(request_frame)) {
        throw std::invalid_argument("Expected a ROUTER identity and IPC request frame");
    }
    if (request_frame.more()) {
        discard_remaining_request_frames(socket, request_frame);
        throw std::invalid_argument("Expected a single IPC request frame");
    }

    return { std::move(routing_identity), protocol::decode_request(request_frame.to_string_view()) };
}

bool send_message(zmq::socket_t & socket, const zmq::message_t & routing_identity, const std::string & payload) {
    const std::array frames{ zmq::buffer(routing_identity.data(), routing_identity.size()), zmq::buffer(payload) };
    return zmq::send_multipart(socket, frames).has_value();
}

protocol::GenerationResult generate(const ModelRunner *               runner,
                                    const protocol::Generate &        request,
                                    const ModelRunner::TokenHandler & on_token) {
    if (runner == nullptr) {
        return protocol::GenerationFailure{ request.request_id, false, "The engine has no loaded model" };
    }
    try {
        auto       tokens = runner->generate(request.token_ids, request.max_new_tokens, request.sampling, on_token);
        const bool reached_eos = runner->is_eos_token(tokens.back());
        return protocol::Generated{ request.request_id, std::move(tokens), reached_eos };
    } catch (const std::invalid_argument & error) {
        return protocol::GenerationFailure{ request.request_id, true, error.what() };
    } catch (const std::out_of_range & error) {
        return protocol::GenerationFailure{ request.request_id, true, error.what() };
    } catch (const zmq::error_t &) {
        throw;
    } catch (const std::exception & error) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' ' << error.what() << '\n';
        return protocol::GenerationFailure{ request.request_id, false, "Model generation failed" };
    }
}

void reply_to_generation(zmq::socket_t &            socket,
                         const zmq::message_t &     routing_identity,
                         const ModelRunner *        model_runner,
                         const protocol::Generate & request) {
    ModelRunner::TokenHandler on_token;
    std::uint32_t             sequence  = 0;
    bool                      delivered = true;
    if (request.stream) {
        on_token = [&](std::uint32_t token_id) {
            const protocol::GeneratedToken token{ request.request_id, ++sequence, token_id };
            delivered = send_message(socket, routing_identity, protocol::encode(token));
            return delivered;
        };
    }
    const auto result = generate(model_runner, request, on_token);
    if (!delivered) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Timed out streaming a generated token") << '\n';
        return;
    }
    const auto payload = std::visit(
        [](const auto & response) {
            return protocol::encode(response);
        },
        result);
    if (!send_message(socket, routing_identity, payload)) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the generation result") << '\n';
    }
}

}  // namespace

EngineEndpoint::EngineEndpoint() {
    bind(transport::AUTOMATIC_ENGINE_BIND_ADDRESS);
}

EngineEndpoint::EngineEndpoint(const std::string & endpoint) {
    transport::validate_ipc_address(endpoint);
    bind(endpoint);
}

std::string EngineEndpoint::bound_address() const {
    return socket_.get(zmq::sockopt::last_endpoint);
}

void EngineEndpoint::bind(std::string_view endpoint) {
    socket_.set(zmq::sockopt::router_mandatory, 1);
    socket_.set(zmq::sockopt::linger, 0);
    socket_.set(zmq::sockopt::sndtimeo, REPLY_SEND_TIMEOUT_MS);
    socket_.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(protocol::MAX_MESSAGE_BYTES));
    socket_.bind(std::string(endpoint));
}

void EngineEndpoint::serve(std::string_view response_text, const ModelRunner * model_runner, bool print_submit) {
    const Palette diagnostics(stderr);
    for (;;) {
        try {
            const auto [routing_identity, request] = receive_request(socket_);
            if (const auto * generation = std::get_if<protocol::Generate>(&request)) {
                reply_to_generation(socket_, routing_identity, model_runner, *generation);
                continue;
            }

            const auto & submit = std::get<protocol::Submit>(request);
            if (print_submit) {
                std::cout << "Submit " << protocol::encode(submit) << '\n' << std::flush;
            }

            const protocol::Delta    delta{ submit.request_id, 1, std::string(response_text) };
            const protocol::Finished finished{ submit.request_id, delta.seq };
            if (!send_message(socket_, routing_identity, protocol::encode(delta)) ||
                !send_message(socket_, routing_identity, protocol::encode(finished))) {
                std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the IPC reply") << '\n';
            }
        } catch (const std::invalid_argument & error) {
            std::cerr << diagnostics.apply(Style::Error, error.what()) << '\n';
        } catch (const zmq::error_t & error) {
            if (error.num() != EHOSTUNREACH) {
                throw;
            }
            std::cerr << diagnostics.apply(Style::Warning, "IPC client disconnected before receiving its reply")
                      << '\n';
        }
    }
}

Engine::Engine(const std::string & endpoint) : engine_endpoint_(endpoint) {}

Engine::Engine(std::optional<ModelRunner> model_runner) : model_runner_(std::move(model_runner)) {}

void Engine::run(bool print_submit) {
    const Palette output(stdout);
    std::cout << output.apply(Style::Success, "Engine ready") << '\n' << std::flush;
    engine_endpoint_.serve(FIXED_REPLY, nullptr, print_submit);
}

void Engine::run_supervised(std::optional<ModelRunner> model_runner) {
    Engine       engine(std::move(model_runner));
    const auto * runner = engine.model_runner_ ? &*engine.model_runner_ : nullptr;
    if (runner != nullptr && runner->has_embedding_weights()) {
        const auto &  weights = runner->embedding_weights();
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Success, "Metal tensor ready:") << ' '
                  << ModelRunner::EMBEDDING_WEIGHT_NAME << " (" << weights.byte_size() << " bytes, "
                  << model::safetensors_dtype_name(weights.dtype()) << ")\n";
    }
    std::cout << "Engine ready " << engine.engine_endpoint_.bound_address() << '\n' << std::flush;
    engine.engine_endpoint_.serve(FIXED_REPLY, runner);
}

}  // namespace duckinfer
