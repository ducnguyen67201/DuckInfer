#include "gateway.hpp"

#include "../protocol/messages.hpp"
#include "../transport/ipc_address.hpp"

#include <zmq.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <zmq.hpp>

namespace duckinfer {
namespace {

using Clock = std::chrono::steady_clock;

void wait_for_socket(zmq::socket_t & socket, short event, Clock::time_point deadline) {
    const auto                     remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
    std::array<zmq::pollitem_t, 1> items{ { { socket.handle(), 0, event, 0 } } };
    if (remaining.count() <= 0 || zmq::poll(items, remaining) == 0 || items.front().revents != event) {
        throw std::runtime_error("Timed out waiting for the engine");
    }
}

protocol::Event receive_event(zmq::socket_t & socket, Clock::time_point deadline) {
    zmq::message_t message;
    for (;;) {
        wait_for_socket(socket, ZMQ_POLLIN, deadline);
        if (socket.recv(message, zmq::recv_flags::dontwait)) {
            break;
        }
    }
    if (message.more()) {
        throw std::runtime_error("Expected a single frame from the engine");
    }
    return protocol::decode_event(message.to_string_view());
}

}  // namespace

EngineClient::EngineClient(std::string endpoint) : endpoint_(std::move(endpoint)) {
    transport::validate_ipc_address(endpoint_);
}

std::string EngineClient::submit(const protocol::Submit & request, std::chrono::milliseconds timeout) const {
    const auto payload = protocol::encode(request);
    if (payload.size() > protocol::max_message_bytes) {
        throw std::invalid_argument("IPC request exceeds the message size limit");
    }

    zmq::context_t context;
    zmq::socket_t  socket(context, zmq::socket_type::dealer);
    socket.set(zmq::sockopt::immediate, 1);
    socket.set(zmq::sockopt::linger, 0);
    socket.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(protocol::max_message_bytes));

    const auto deadline = Clock::now() + timeout;
    socket.connect(endpoint_);
    for (;;) {
        wait_for_socket(socket, ZMQ_POLLOUT, deadline);
        if (socket.send(zmq::buffer(payload), zmq::send_flags::dontwait)) {
            break;
        }
    }

    const auto   first_event = receive_event(socket, deadline);
    const auto * delta       = std::get_if<protocol::Delta>(&first_event);
    if (delta == nullptr || delta->request_id != request.request_id || delta->seq != 1) {
        throw std::runtime_error("Expected the first Delta for this IPC request");
    }

    const auto   terminal_event = receive_event(socket, deadline);
    const auto * finished       = std::get_if<protocol::Finished>(&terminal_event);
    if (finished == nullptr || finished->request_id != request.request_id || finished->last_seq != delta->seq) {
        throw std::runtime_error("Expected the matching Finished event for this IPC request");
    }
    return delta->text;
}

Gateway::Gateway(std::string engine_endpoint) : engine_client_(std::move(engine_endpoint)) {}

std::string Gateway::run(const protocol::Submit & request, std::chrono::milliseconds timeout) const {
    return engine_client_.submit(request, timeout);
}

}  // namespace duckinfer
