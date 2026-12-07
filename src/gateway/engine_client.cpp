#include "engine_client.hpp"

#include "../protocol/messages.hpp"
#include "../transport/ipc_address.hpp"

#include <zmq.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>
#include <zmq.hpp>

namespace duckinfer {
namespace {

using Clock = std::chrono::steady_clock;

constexpr auto STOP_POLL_INTERVAL = std::chrono::milliseconds{ 100 };

class StopSignals {
  public:
    StopSignals() = default;

    StopSignals(const std::atomic_bool * worker, const std::atomic_bool * request) :
        worker_(worker),
        request_(request) {}

    bool watching() const { return worker_ != nullptr || request_ != nullptr; }

    bool requested() const {
        return (worker_ != nullptr && worker_->load()) || (request_ != nullptr && request_->load());
    }

  private:
    const std::atomic_bool * worker_  = nullptr;
    const std::atomic_bool * request_ = nullptr;
};

void wait_for_socket(zmq::socket_t & socket, short event, Clock::time_point deadline, StopSignals stop) {
    std::array<zmq::pollitem_t, 1> items{ { { socket.handle(), 0, event, 0 } } };
    for (;;) {
        if (stop.requested()) {
            throw std::runtime_error("Stopped waiting for the engine");
        }
        const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now());
        if (remaining.count() <= 0) {
            break;
        }
        const auto wait = stop.watching() ? std::min(remaining, STOP_POLL_INTERVAL) : remaining;
        if (zmq::poll(items, wait) != 0) {
            if (items.front().revents == event) {
                return;
            }
            break;
        }
        if (!stop.watching()) {
            break;
        }
    }
    throw std::runtime_error("Timed out waiting for the engine");
}

void send_request(zmq::socket_t &     socket,
                  const std::string & payload,
                  Clock::time_point   deadline,
                  StopSignals         stop = {}) {
    for (;;) {
        wait_for_socket(socket, ZMQ_POLLOUT, deadline, stop);
        if (socket.send(zmq::buffer(payload), zmq::send_flags::dontwait)) {
            return;
        }
    }
}

zmq::message_t receive_message(zmq::socket_t & socket, Clock::time_point deadline, StopSignals stop = {}) {
    zmq::message_t message;
    for (;;) {
        wait_for_socket(socket, ZMQ_POLLIN, deadline, stop);
        if (socket.recv(message, zmq::recv_flags::dontwait)) {
            break;
        }
    }
    if (message.more()) {
        throw std::runtime_error("Expected a single frame from the engine");
    }
    return message;
}

protocol::Event receive_event(zmq::socket_t & socket, Clock::time_point deadline) {
    return protocol::decode_event(receive_message(socket, deadline).to_string_view());
}

void receive_reply(zmq::socket_t &                              socket,
                   const protocol::EngineRequestId &            request_id,
                   Clock::time_point                            deadline,
                   const std::function<void(protocol::Event)> & deliver) {
    std::uint64_t last_sequence = 0;
    for (;;) {
        auto event = receive_event(socket, deadline);
        if (const auto * delta = std::get_if<protocol::Delta>(&event)) {
            if (delta->request_id != request_id) {
                throw std::runtime_error("Expected the matching Delta for this IPC request");
            }
            engine_reply::accept_delta(*delta, last_sequence);
            deliver(std::move(event));
            continue;
        }

        const auto & finished = std::get<protocol::Finished>(event);
        if (finished.request_id != request_id) {
            throw std::runtime_error("Expected the matching Finished event for this IPC request");
        }
        engine_reply::check_finished(finished, last_sequence);
        deliver(std::move(event));
        return;
    }
}

protocol::GenerationResult receive_generation(zmq::socket_t &                    socket,
                                              const protocol::Generate &         request,
                                              Clock::time_point                  deadline,
                                              StopSignals                        stop,
                                              const EngineClient::TokenHandler & on_token) {
    std::vector<std::uint32_t> streamed;
    for (;;) {
        auto update = protocol::decode_generation_update(receive_message(socket, deadline, stop).to_string_view());
        const auto & reply_id = std::visit(
            [](const auto & reply) -> const protocol::EngineRequestId & {
                return reply.request_id;
            },
            update);
        if (reply_id != request.request_id) {
            throw std::runtime_error("Expected the matching reply for this IPC generation request");
        }
        if (const auto * token = std::get_if<protocol::GeneratedToken>(&update)) {
            engine_reply::accept_generated_token(request, *token, streamed);
            on_token(token->token_id);
            continue;
        }
        if (auto * generated = std::get_if<protocol::Generated>(&update)) {
            engine_reply::check_generated(request, *generated, streamed);
            return std::move(*generated);
        }
        return std::get<protocol::GenerationFailure>(std::move(update));
    }
}

}  // namespace

namespace engine_reply {

void accept_delta(const protocol::Delta & delta, std::uint64_t & last_sequence) {
    if (delta.seq - 1 != last_sequence) {
        throw std::runtime_error("Unexpected IPC Delta sequence");
    }
    last_sequence = delta.seq;
}

void check_finished(const protocol::Finished & finished, std::uint64_t last_sequence) {
    if (last_sequence == 0 || finished.last_seq != last_sequence) {
        throw std::runtime_error("Unexpected IPC Finished sequence");
    }
}

void accept_generated_token(const protocol::Generate &       request,
                            const protocol::GeneratedToken & token,
                            std::vector<std::uint32_t> &     streamed) {
    if (!request.stream || token.seq != streamed.size() + 1 || streamed.size() >= request.max_new_tokens) {
        throw std::runtime_error("Unexpected IPC generation token sequence");
    }
    streamed.push_back(token.token_id);
}

void check_generated(const protocol::Generate &     request,
                     const protocol::Generated &    generated,
                     std::span<const std::uint32_t> streamed) {
    if (generated.token_ids.size() > request.max_new_tokens) {
        throw std::runtime_error("Engine reply exceeded the generation token budget");
    }
    const auto text_tokens = generated.token_ids.size() - (generated.reached_eos ? 1 : 0);
    if (request.stream && !std::ranges::equal(streamed, std::span(generated.token_ids).first(text_tokens))) {
        throw std::runtime_error("Engine result does not match the streamed tokens");
    }
}

}  // namespace engine_reply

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

EngineClient::Connection & EngineClient::connection() {
    if (!connection_) {
        connection_ = std::make_unique<Connection>(endpoint_);
    }
    return *connection_;
}

bool EngineClient::try_send(std::string_view payload) {
    if (payload.size() > protocol::MAX_MESSAGE_BYTES) {
        throw std::invalid_argument("IPC request exceeds the message size limit");
    }
    return connection().socket().send(zmq::buffer(payload), zmq::send_flags::dontwait).has_value();
}

std::optional<protocol::Reply> EngineClient::receive(std::chrono::milliseconds wait) {
    auto &                         socket = connection().socket();
    std::array<zmq::pollitem_t, 1> items{ { { socket.handle(), 0, ZMQ_POLLIN, 0 } } };
    if (zmq::poll(items, wait) == 0 || items.front().revents != ZMQ_POLLIN) {
        return std::nullopt;
    }

    zmq::message_t message;
    if (!socket.recv(message, zmq::recv_flags::dontwait)) {
        return std::nullopt;
    }
    if (message.more()) {
        do {
            if (!socket.recv(message)) {
                throw std::runtime_error("Could not drain an IPC reply");
            }
        } while (message.more());
        throw std::invalid_argument("Expected a single frame from the engine");
    }
    return protocol::decode_reply(message.to_string_view());
}

void EngineClient::reset() {
    connection_.reset();
}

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
        auto & socket = connection().socket();
        send_request(socket, payload, deadline);
        receive_reply(socket, request.request_id, deadline, deliver);
    } catch (...) {
        reset();
        throw;
    }
}

protocol::GenerationResult EngineClient::generate(const protocol::Generate & request,
                                                  std::chrono::milliseconds  timeout,
                                                  const std::atomic_bool *   stopping,
                                                  const TokenHandler &       on_token,
                                                  const std::atomic_bool *   cancelled) {
    std::string payload;
    try {
        if (request.stream && !on_token) {
            throw std::invalid_argument("Streaming IPC requests require a token handler");
        }
        payload = protocol::encode(request);
    } catch (const std::invalid_argument & error) {
        return protocol::GenerationFailure{ request.request_id, true, error.what() };
    }
    if (payload.size() > protocol::MAX_MESSAGE_BYTES) {
        return protocol::GenerationFailure{ request.request_id, true, "IPC request exceeds the message size limit" };
    }

    const auto deadline = Clock::now() + timeout;
    try {
        auto &            socket = connection().socket();
        const StopSignals stop{ stopping, cancelled };
        send_request(socket, payload, deadline, stop);
        return receive_generation(socket, request, deadline, stop, on_token);
    } catch (...) {
        reset();
        throw;
    }
}

}  // namespace duckinfer
