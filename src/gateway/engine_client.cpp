#include "engine_client.hpp"

#include "../protocol/messages.hpp"
#include "../transport/ipc_address.hpp"

#include <zmq.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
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

void send_request(zmq::socket_t & socket, const std::string & payload, Clock::time_point deadline) {
    for (;;) {
        wait_for_socket(socket, ZMQ_POLLOUT, deadline);
        if (socket.send(zmq::buffer(payload), zmq::send_flags::dontwait)) {
            return;
        }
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

void receive_reply(zmq::socket_t &                              socket,
                   const protocol::EngineRequestId &            request_id,
                   Clock::time_point                            deadline,
                   const std::function<void(protocol::Event)> & deliver) {
    auto         first_event = receive_event(socket, deadline);
    const auto * first_delta = std::get_if<protocol::Delta>(&first_event);
    if (first_delta == nullptr || first_delta->request_id != request_id || first_delta->seq != 1) {
        throw std::runtime_error("Expected the first Delta for this IPC request");
    }

    auto last_sequence = first_delta->seq;
    deliver(std::move(first_event));
    for (;;) {
        auto event = receive_event(socket, deadline);
        if (const auto * delta = std::get_if<protocol::Delta>(&event)) {
            if (delta->request_id != request_id || delta->seq - 1 != last_sequence) {
                throw std::runtime_error("Expected the next Delta for this IPC request");
            }

            last_sequence = delta->seq;
            deliver(std::move(event));
            continue;
        }

        const auto & finished = std::get<protocol::Finished>(event);
        if (finished.request_id != request_id || finished.last_seq != last_sequence) {
            throw std::runtime_error("Expected the matching Finished event for this IPC request");
        }
        deliver(std::move(event));
        return;
    }
}

}  // namespace

class EngineClient::Connection {
  public:
    explicit Connection(const std::string & endpoint) {
        socket_.set(zmq::sockopt::immediate, 1);
        socket_.set(zmq::sockopt::linger, 0);
        socket_.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(protocol::MAX_MESSAGE_BYTES));
        socket_.connect(endpoint);
    }

    zmq::socket_t & socket() { return socket_; }

  private:
    zmq::context_t context_;
    zmq::socket_t  socket_{ context_, zmq::socket_type::dealer };
};

EngineClient::EngineClient(std::string endpoint) : endpoint_(std::move(endpoint)) {
    transport::validate_local_engine_address(endpoint_);
}

EngineClient::~EngineClient() = default;

std::string EngineClient::submit(const protocol::Submit & request, std::chrono::milliseconds timeout) {
    std::string reply;
    stream(request, timeout, [&reply](const protocol::Event & event) {
        if (const auto * delta = std::get_if<protocol::Delta>(&event)) {
            if (delta->text.size() > protocol::MAX_MESSAGE_BYTES - reply.size()) {
                throw std::runtime_error("IPC reply exceeds the message size limit");
            }
            reply += delta->text;
        }
    });
    return reply;
}

void EngineClient::stream(const protocol::Submit &                     request,
                          std::chrono::milliseconds                    timeout,
                          const std::function<void(protocol::Event)> & deliver) {
    const auto payload = protocol::encode(request);
    if (payload.size() > protocol::MAX_MESSAGE_BYTES) {
        throw std::invalid_argument("IPC request exceeds the message size limit");
    }

    const auto deadline = Clock::now() + timeout;
    try {
        if (!connection_) {
            connection_ = std::make_unique<Connection>(endpoint_);
        }
        send_request(connection_->socket(), payload, deadline);
        receive_reply(connection_->socket(), request.request_id, deadline, deliver);
    } catch (...) {
        connection_.reset();
        throw;
    }
}

}  // namespace duckinfer
