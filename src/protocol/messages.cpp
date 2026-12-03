#include "messages.hpp"

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace duckinfer::protocol {
namespace {

using Json = nlohmann::json;

constexpr int         PROTOCOL_VERSION     = 1;
constexpr std::size_t MAX_REQUEST_ID_BYTES = 256;

const Json & required_field(const Json & message, const char * key) {
    const auto field = message.find(key);
    if (field == message.end()) {
        throw std::invalid_argument(std::string("Missing IPC message field: ") + key);
    }
    return *field;
}

const std::string & read_string(const Json & message, const char * key) {
    const auto & field = required_field(message, key);
    if (!field.is_string()) {
        throw std::invalid_argument(std::string("Expected a string for IPC message field: ") + key);
    }
    return field.get_ref<const std::string &>();
}

std::uint64_t read_sequence(const Json & message, const char * key) {
    const auto & field = required_field(message, key);
    if (!field.is_number_unsigned()) {
        throw std::invalid_argument(std::string("Expected a nonnegative integer for IPC message field: ") + key);
    }
    return field.get<std::uint64_t>();
}

EngineRequestId read_request_id(const Json & message) {
    return EngineRequestId{ read_string(message, "request_id") };
}

Json parse_message(std::string_view payload) {
    auto message = Json::parse(payload, nullptr, false);
    if (!message.is_object() || payload.find('\0') != std::string_view::npos) {
        throw std::invalid_argument("Expected an IPC message as a JSON object");
    }
    const auto & version = required_field(message, "version");
    if (!version.is_number_integer() || version != PROTOCOL_VERSION) {
        throw std::invalid_argument("Unsupported IPC protocol version");
    }
    return message;
}

Json make_message(const char * type, const EngineRequestId & request_id) {
    return Json{
        { "version",    PROTOCOL_VERSION   },
        { "type",       type               },
        { "request_id", request_id.value() },
    };
}

}  // namespace

EngineRequestId::EngineRequestId(std::string value) : value_(std::move(value)) {
    if (value_.empty() || value_.size() > MAX_REQUEST_ID_BYTES) {
        throw std::invalid_argument("IPC request ID must be between 1 and 256 bytes");
    }
}

const std::string & EngineRequestId::value() const {
    return value_;
}

std::string encode(const Submit & submit) {
    auto message      = make_message("submit", submit.request_id);
    message["prompt"] = submit.prompt;
    return message.dump();
}

std::string encode(const Delta & delta) {
    auto message    = make_message("delta", delta.request_id);
    message["seq"]  = delta.seq;
    message["text"] = delta.text;
    return message.dump();
}

std::string encode(const Finished & finished) {
    auto message        = make_message("finished", finished.request_id);
    message["last_seq"] = finished.last_seq;
    return message.dump();
}

Submit decode_submit(std::string_view payload) {
    const auto message = parse_message(payload);
    if (read_string(message, "type") != "submit") {
        throw std::invalid_argument("Expected a Submit IPC message");
    }
    return Submit{ read_request_id(message), read_string(message, "prompt") };
}

Event decode_event(std::string_view payload) {
    const auto   message = parse_message(payload);
    const auto & type    = read_string(message, "type");
    if (type == "delta") {
        const auto sequence = read_sequence(message, "seq");
        if (sequence == 0) {
            throw std::invalid_argument("Delta IPC sequence must start at 1");
        }
        return Delta{ read_request_id(message), sequence, read_string(message, "text") };
    }
    if (type == "finished") {
        return Finished{ read_request_id(message), read_sequence(message, "last_seq") };
    }
    throw std::invalid_argument("Expected a Delta or Finished IPC message");
}

}  // namespace duckinfer::protocol
