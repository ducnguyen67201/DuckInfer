#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../transport/ipc_address.hpp"
#include "backend/execution_backend.hpp"
#include "model/safetensors.hpp"
#include "model_runner.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <zmq.hpp>
#include <zmq_addon.hpp>

namespace duckinfer {
namespace {

constexpr int              REPLY_SEND_TIMEOUT_MS = 500;
constexpr std::string_view FIXED_REPLY           = "DuckInfer engine reply";

struct ReceivedSubmit {
    zmq::message_t   routing_identity;
    protocol::Submit request;
};

void discard_remaining_request_frames(zmq::socket_t & socket, zmq::message_t & request_frame) {
    while (request_frame.more()) {
        if (!socket.recv(request_frame)) {
            throw std::runtime_error("Could not finish reading an IPC request");
        }
    }
}

ReceivedSubmit receive_submit(zmq::socket_t & socket) {
    zmq::message_t routing_identity;
    zmq::message_t request_frame;
    if (!socket.recv(routing_identity) || !routing_identity.more() || !socket.recv(request_frame)) {
        throw std::invalid_argument("Expected a ROUTER identity and IPC request frame");
    }
    if (request_frame.more()) {
        discard_remaining_request_frames(socket, request_frame);
        throw std::invalid_argument("Expected a single IPC request frame");
    }

    return { std::move(routing_identity), protocol::decode_submit(request_frame.to_string_view()) };
}

bool send_event(zmq::socket_t & socket, const zmq::message_t & routing_identity, const std::string & payload) {
    const std::array frames{ zmq::buffer(routing_identity.data(), routing_identity.size()), zmq::buffer(payload) };
    return zmq::send_multipart(socket, frames).has_value();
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

void EngineEndpoint::serve(std::string_view response_text, bool print_submit) {
    for (;;) {
        try {
            const auto [routing_identity, request] = receive_submit(socket_);
            if (print_submit) {
                std::cout << "Submit " << protocol::encode(request) << '\n' << std::flush;
            }

            const protocol::Delta    delta{ request.request_id, 1, std::string(response_text) };
            const protocol::Finished finished{ request.request_id, delta.seq };
            if (!send_event(socket_, routing_identity, protocol::encode(delta)) ||
                !send_event(socket_, routing_identity, protocol::encode(finished))) {
                std::cerr << "Timed out sending the IPC reply\n";
            }
        } catch (const std::invalid_argument & error) {
            std::cerr << error.what() << '\n';
        } catch (const zmq::error_t & error) {
            if (error.num() != EHOSTUNREACH) {
                throw;
            }
            std::cerr << "IPC client disconnected before receiving its reply\n";
        }
    }
}

Engine::Engine(const std::string & endpoint) : engine_endpoint_(endpoint) {}

Engine::Engine(std::optional<ModelRunner> model_runner) : model_runner_(std::move(model_runner)) {}

void Engine::run(bool print_submit) {
    std::cout << "Engine ready\n" << std::flush;
    engine_endpoint_.serve(FIXED_REPLY, print_submit);
}

void Engine::run_supervised(std::optional<ModelRunner> model_runner) {
    Engine engine(std::move(model_runner));
    if (engine.model_runner_) {
        const auto & weights = engine.model_runner_->embedding_weights();
        std::cerr << "Metal tensor ready: " << ModelRunner::EMBEDDING_WEIGHT_NAME << " (" << weights.byte_size()
                  << " bytes, " << model::safetensors_dtype_name(weights.dtype()) << ")\n";
    }
    std::cout << "Engine ready " << engine.engine_endpoint_.bound_address() << '\n' << std::flush;
    engine.engine_endpoint_.serve(FIXED_REPLY);
}

}  // namespace duckinfer
