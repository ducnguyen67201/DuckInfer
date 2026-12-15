#include "messages.hpp"

#include "sampling/sampling_config.hpp"
#include "sampling/sampling_json.hpp"

#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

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
        throw std::invalid_argument(
            std::string("Expected a nonnegative integer for IPC message field: ") + key
        );
    }
    return field.get<std::uint64_t>();
}

std::uint32_t read_uint32(const Json & field, const char * key) {
    if (field.is_number_unsigned()) {
        const auto value = field.get<std::uint64_t>();
        if (std::in_range<std::uint32_t>(value)) {
            return static_cast<std::uint32_t>(value);
        }
    } else if (field.is_number_integer()) {
        const auto value = field.get<std::int64_t>();
        if (std::in_range<std::uint32_t>(value)) {
            return static_cast<std::uint32_t>(value);
        }
    }
    throw std::invalid_argument(
        std::string("Expected a uint32 integer for IPC message field: ") + key
    );
}

bool read_bool(const Json & message, const char * key) {
    const auto & field = required_field(message, key);
    if (!field.is_boolean()) {
        throw std::invalid_argument(
            std::string("Expected a boolean for IPC message field: ") + key
        );
    }
    return field.get<bool>();
}

void check_generation_budget(std::uint32_t max_new_tokens) {
    if (max_new_tokens == 0 || max_new_tokens > MAX_GENERATION_TOKENS) {
        throw std::invalid_argument(
            "IPC max_new_tokens must be between 1 and " + std::to_string(MAX_GENERATION_TOKENS)
        );
    }
}

void check_generation_sequence(std::uint32_t sequence) {
    if (sequence == 0 || sequence > MAX_GENERATION_TOKENS) {
        throw std::invalid_argument(
            "Generated token IPC sequence is outside the generation token limit"
        );
    }
}

void check_token_count(std::size_t count, std::size_t max_count) {
    if (count == 0 || count > max_count) {
        throw std::invalid_argument("Invalid IPC token_ids count");
    }
}

std::vector<std::uint32_t> read_token_ids(const Json & message, std::size_t max_count) {
    const auto & field = required_field(message, "token_ids");
    if (!field.is_array()) {
        throw std::invalid_argument("Expected an array for IPC message field: token_ids");
    }
    check_token_count(field.size(), max_count);

    std::vector<std::uint32_t> token_ids;
    token_ids.reserve(field.size());
    for (const auto & token_id : field) {
        token_ids.push_back(read_uint32(token_id, "token_ids"));
    }
    return token_ids;
}

EngineRequestId read_request_id(const Json & message) {
    return EngineRequestId{ read_string(message, "request_id") };
}

Submit read_submit(const Json & message) {
    return Submit{ read_request_id(message), read_string(message, "prompt") };
}

void check_message_size(std::string_view payload) {
    if (payload.size() > MAX_MESSAGE_BYTES) {
        throw std::invalid_argument(
            "IPC message exceeds the " + std::to_string(MAX_MESSAGE_BYTES) + "-byte limit"
        );
    }
}

Json parse_message(std::string_view payload) {
    check_message_size(payload);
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
        { "version", PROTOCOL_VERSION },
        { "type", type },
        { "request_id", request_id.value() },
    };
}

std::string dump_generation_message(const Json & message) {
    auto payload = message.dump();
    check_message_size(payload);
    return payload;
}

template <typename Result>
Result read_generation_result(const Json & message, std::string_view type) {
    if (type == "generated") {
        return Generated{
            .request_id  = read_request_id(message),
            .token_ids   = read_token_ids(message, MAX_GENERATION_TOKENS),
            .reached_eos = read_bool(message, "reached_eos"),
        };
    }
    if (type == "generation_failure") {
        return GenerationFailure{
            .request_id      = read_request_id(message),
            .invalid_request = read_bool(message, "invalid_request"),
            .message         = read_string(message, "message"),
        };
    }
    throw std::invalid_argument("Unexpected IPC generation reply type");
}

template <typename Result> Result read_event(const Json & message, std::string_view type) {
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

template <typename Result>
Result read_generation_update(const Json & message, std::string_view type) {
    if (type == "generated_token") {
        const auto sequence = read_uint32(required_field(message, "seq"), "seq");
        check_generation_sequence(sequence);
        return GeneratedToken{
            .request_id = read_request_id(message),
            .seq        = sequence,
            .token_id   = read_uint32(required_field(message, "token_id"), "token_id"),
        };
    }
    return read_generation_result<Result>(message, type);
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

std::string encode(const Generate & generate) {
    check_generation_budget(generate.max_new_tokens);
    check_token_count(generate.token_ids.size(), MAX_MESSAGE_BYTES);
    auto message              = make_message("generate", generate.request_id);
    message["token_ids"]      = generate.token_ids;
    message["max_new_tokens"] = generate.max_new_tokens;
    auto sampling             = sampling_json::encode(generate.sampling);
    if (!sampling.empty()) {
        message["sampling"] = std::move(sampling);
    }
    if (generate.stream) {
        message["stream"] = true;
    }
    return dump_generation_message(message);
}

std::string encode(const CancelGeneration & cancel) {
    return make_message("cancel_generation", cancel.request_id).dump();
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

std::string encode(const Generated & generated) {
    check_token_count(generated.token_ids.size(), MAX_GENERATION_TOKENS);
    auto message           = make_message("generated", generated.request_id);
    message["token_ids"]   = generated.token_ids;
    message["reached_eos"] = generated.reached_eos;
    return dump_generation_message(message);
}

std::string encode(const GeneratedToken & token) {
    check_generation_sequence(token.seq);
    auto message        = make_message("generated_token", token.request_id);
    message["seq"]      = token.seq;
    message["token_id"] = token.token_id;
    return dump_generation_message(message);
}

std::string encode(const GenerationFailure & failure) {
    auto message               = make_message("generation_failure", failure.request_id);
    message["invalid_request"] = failure.invalid_request;
    message["message"]         = failure.message;
    return dump_generation_message(message);
}

Submit decode_submit(std::string_view payload) {
    const auto message = parse_message(payload);
    if (read_string(message, "type") != "submit") {
        throw std::invalid_argument("Expected a Submit IPC message");
    }
    return read_submit(message);
}

Request decode_request(std::string_view payload) {
    const auto   message = parse_message(payload);
    const auto & type    = read_string(message, "type");
    if (type == "submit") {
        return read_submit(message);
    }
    if (type == "generate") {
        const auto max_new_tokens =
            read_uint32(required_field(message, "max_new_tokens"), "max_new_tokens");
        check_generation_budget(max_new_tokens);
        const auto sampling = message.find("sampling");
        return Generate{
            .request_id     = read_request_id(message),
            .token_ids      = read_token_ids(message, MAX_MESSAGE_BYTES),
            .max_new_tokens = max_new_tokens,
            .sampling =
                sampling == message.end() ? SamplingConfig{} : sampling_json::parse(*sampling),
            .stream = message.contains("stream") && read_bool(message, "stream"),
        };
    }
    if (type == "cancel_generation") {
        return CancelGeneration{ read_request_id(message) };
    }
    throw std::invalid_argument("Expected a Submit, Generate, or CancelGeneration IPC message");
}

Event decode_event(std::string_view payload) {
    const auto message = parse_message(payload);
    return read_event<Event>(message, read_string(message, "type"));
}

Reply decode_reply(std::string_view payload) {
    const auto   message = parse_message(payload);
    const auto & type    = read_string(message, "type");
    if (type == "delta" || type == "finished") {
        return read_event<Reply>(message, type);
    }
    return read_generation_update<Reply>(message, type);
}

GenerationResult decode_generation_result(std::string_view payload) {
    const auto message = parse_message(payload);
    return read_generation_result<GenerationResult>(message, read_string(message, "type"));
}

GenerationUpdate decode_generation_update(std::string_view payload) {
    const auto message = parse_message(payload);
    return read_generation_update<GenerationUpdate>(message, read_string(message, "type"));
}

}  // namespace duckinfer::protocol
