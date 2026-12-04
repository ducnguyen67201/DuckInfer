#include "protocol/messages.hpp"
#include "stream.hpp"

#include <boost/asio/buffer.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/ip/address_v4.hpp>
#include <boost/asio/ip/tcp.hpp>
#include <boost/beast/core/buffers_to_string.hpp>
#include <boost/beast/core/error.hpp>
#include <boost/beast/core/flat_buffer.hpp>
#include <boost/beast/core/stream_traits.hpp>
#include <boost/beast/core/tcp_stream.hpp>
#include <boost/beast/websocket/stream.hpp>
#include <chrono>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace duckinfer::benchmark {
namespace {

namespace net       = boost::asio;
namespace beast     = boost::beast;
namespace websocket = beast::websocket;

using Clock  = std::chrono::steady_clock;
using Json   = nlohmann::json;
using Stream = websocket::stream<beast::tcp_stream, false>;
using net::ip::tcp;

template <typename Start>
void complete_operation(net::io_context & io, Stream & stream, Clock::time_point deadline, Start start) {
    if (Clock::now() >= deadline) {
        throw std::runtime_error("DuckInfer stream timed out");
    }

    std::optional<beast::error_code> result;
    io.restart();
    start([&result](beast::error_code error, auto...) { result = error; });
    while (!result && io.run_one_until(deadline) != 0) {
    }

    if (!result) {
        // Drain the canceled operation before its completion handler goes out of scope.
        beast::get_lowest_layer(stream).close();
        io.run();
        throw std::runtime_error("DuckInfer stream timed out");
    }
    if (*result) {
        throw std::runtime_error("DuckInfer WebSocket: " + result->message());
    }
}

std::string_view string_field(const Json & message, const char * name) {
    const auto field = message.find(name);
    if (field == message.end() || !field->is_string()) {
        throw std::runtime_error(std::string("Expected a DuckInfer event string field: ") + name);
    }
    return field->get_ref<const std::string &>();
}

std::uint64_t sequence_field(const Json & message, const char * name) {
    const auto field = message.find(name);
    if (field == message.end() || !field->is_number_unsigned()) {
        throw std::runtime_error(std::string("Expected a DuckInfer event sequence field: ") + name);
    }
    return field->get<std::uint64_t>();
}

bool consume_event(const Json & event, std::string_view id, std::uint64_t & last_sequence, const TextSink & on_text) {
    const auto type = string_field(event, "type");
    if (type == "error") {
        throw std::runtime_error("DuckInfer gateway: " + std::string(string_field(event, "message")));
    }
    if (string_field(event, "request_id") != id) {
        throw std::runtime_error("DuckInfer event request ID does not match the submitted request");
    }
    if (type == "delta") {
        const auto sequence = sequence_field(event, "seq");
        if (sequence == 0 || sequence - 1 != last_sequence) {
            throw std::runtime_error("DuckInfer delta sequence is out of order");
        }
        last_sequence = sequence;
        on_text(string_field(event, "text"));
        return false;
    }
    if (type == "finished") {
        if (last_sequence == 0 || sequence_field(event, "last_seq") != last_sequence) {
            throw std::runtime_error("DuckInfer finished event does not match the last delta sequence");
        }
        return true;
    }
    throw std::runtime_error("Unknown DuckInfer WebSocket event");
}

}  // namespace

std::optional<TokenUsage> stream_duckinfer(const StreamRequest & request, const TextSink & on_text) {
    const auto deadline = Clock::now() + request.timeout;
    const auto host     = "127.0.0.1:" + std::to_string(request.port);
    const auto payload =
        Json{
            { "type",       "generate"     },
            { "request_id", request.id     },
            { "prompt",     request.prompt },
    }
            .dump();

    net::io_context     io;
    Stream              stream(io);
    const tcp::endpoint endpoint(net::ip::address_v4::loopback(), request.port);
    complete_operation(io, stream, deadline,
                       [&](auto done) { beast::get_lowest_layer(stream).async_connect(endpoint, done); });
    complete_operation(io, stream, deadline, [&](auto done) { stream.async_handshake(host, "/generate", done); });
    stream.read_message_max(protocol::MAX_MESSAGE_BYTES);
    stream.text(true);
    complete_operation(io, stream, deadline, [&](auto done) { stream.async_write(net::buffer(payload), done); });

    std::uint64_t      last_sequence = 0;
    beast::flat_buffer buffer;
    for (;;) {
        complete_operation(io, stream, deadline, [&](auto done) { stream.async_read(buffer, done); });
        if (!stream.got_text()) {
            throw std::runtime_error("Expected a text message from the DuckInfer WebSocket");
        }
        const auto message = beast::buffers_to_string(buffer.data());
        const auto event   = Json::parse(message, nullptr, false);
        if (!event.is_object() || message.find('\0') != std::string::npos) {
            throw std::runtime_error("Expected a JSON event from the DuckInfer WebSocket");
        }
        if (consume_event(event, request.id, last_sequence, on_text)) {
            return std::nullopt;
        }
        buffer.clear();
    }
}

}  // namespace duckinfer::benchmark
