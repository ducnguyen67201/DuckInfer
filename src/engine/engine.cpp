#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../transport/ipc_address.hpp"

#include <array>
#include <cerrno>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <zmq.hpp>
#include <zmq_addon.hpp>

namespace duckinfer {
namespace {

constexpr int reply_send_timeout_ms = 500;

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

EngineEndpoint::EngineEndpoint(const std::string & endpoint) : socket_(context_, zmq::socket_type::router) {
    transport::validate_ipc_address(endpoint);
    socket_.set(zmq::sockopt::router_mandatory, 1);
    socket_.set(zmq::sockopt::linger, 0);
    socket_.set(zmq::sockopt::sndtimeo, reply_send_timeout_ms);
    socket_.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(protocol::max_message_bytes));
    socket_.bind(endpoint);
}

void EngineEndpoint::serve(std::string_view response_text, bool print_submit) {
    std::cout << "Engine ready\n" << std::flush;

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

void Engine::run(bool print_submit) {
    engine_endpoint_.serve("DuckInfer engine reply", print_submit);
}

}  // namespace duckinfer
