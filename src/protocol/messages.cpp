#include "messages.hpp"

#include "sampling/sampling_config.hpp"
#include "sampling/sampling_json.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer::protocol {
namespace {

using Json = nlohmann::json;

constexpr int         PROTOCOL_VERSION     = 1;
constexpr std::size_t MAX_REQUEST_ID_BYTES = 256;

constexpr std::pair<MediaError, const char *> MEDIA_ERRORS[]{
    { MediaError::Invalid, "invalid" },         { MediaError::Missing, "missing" },
    { MediaError::NotReady, "not_ready" },      { MediaError::Busy, "busy" },
    { MediaError::Unavailable, "unavailable" },
};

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

std::string dump_bounded_message(const Json & message) {
    try {
        auto payload = message.dump();
        check_message_size(payload);
        return payload;
    } catch (const Json::type_error &) {
        throw std::invalid_argument("Expected valid UTF-8 in IPC message");
    }
}

void check_media_fields(const Json & message, std::size_t fields) {
    // version, type and request_id are common to all commands and replies.
    if (message.size() != fields + 3) {
        throw std::invalid_argument("Unexpected fields in media IPC message");
    }
}

void check_media_id(std::string_view id) {
    if (!valid_job_id(id)) {
        throw std::invalid_argument("Invalid IPC media ID");
    }
}

void check_read_grant(const VideoReadGrant & grant) {
    check_media_id(grant.job_id);
    check_media_id(grant.lease_id);
    check_media_id(grant.artifact_id);
    if (grant.bytes == 0) {
        throw std::invalid_argument("Expected a positive IPC video byte count");
    }
}

void check_video_prompt(std::string_view prompt) {
    if (!valid_video_prompt(prompt)) {
        throw std::invalid_argument("Invalid IPC video prompt");
    }
}

void check_snapshot(const VideoSnapshot & snapshot) {
    static constexpr auto STATES = std::to_array<std::string_view>(
        { "queued", "running", "paused", "cancelling", "cancelled", "succeeded", "failed" }
    );
    static constexpr auto ERRORS = std::to_array<std::string_view>({ "memory_limit",
                                                                     "attempt_limit",
                                                                     "start_failed",
                                                                     "step_unavailable",
                                                                     "step_failed",
                                                                     "unsafe_drain",
                                                                     "device_unavailable",
                                                                     "publish_failed",
                                                                     "timeout",
                                                                     "encode_failed" });
    check_media_id(snapshot.job_id);
    if (std::ranges::find(STATES, snapshot.state) == STATES.end()) {
        throw std::invalid_argument("Unknown IPC job state");
    }
    if (snapshot.error_code) {
        if ((snapshot.state != "failed" && snapshot.state != "cancelling") ||
            std::ranges::find(ERRORS, *snapshot.error_code) == ERRORS.end()) {
            throw std::invalid_argument("Invalid IPC job error code");
        }
    } else if (snapshot.state == "failed") {
        throw std::invalid_argument("Missing IPC job error code");
    }
}

std::string encode_control(
    const char *            type,
    const EngineRequestId & id,
    const char *            key,
    const std::string &     media_id
) {
    check_media_id(media_id);
    auto message = make_message(type, id);
    message[key] = media_id;
    return dump_bounded_message(message);
}

const std::string & read_control_id(const Json & message, const char * key) {
    check_media_fields(message, 1);
    const auto & id = read_string(message, key);
    check_media_id(id);
    return id;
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

bool valid_job_id(std::string_view id) {
    return id.size() == 32 && id.find_first_not_of("0123456789abcdef") == std::string_view::npos;
}

bool valid_video_prompt(std::string_view prompt) {
    return prompt.size() < MAX_MESSAGE_BYTES && prompt.find('\0') == std::string_view::npos &&
           prompt.find_first_not_of(" \t\n\r\f\v") != std::string_view::npos;
}

const EngineRequestId & media_command_id(const MediaCommand & command) {
    return std::visit(
        [](const auto & request) -> const EngineRequestId & {
            return request.request_id;
        },
        command
    );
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
    return dump_bounded_message(message);
}

std::string encode(const CancelGeneration & cancel) {
    return make_message("cancel_generation", cancel.request_id).dump();
}

std::string encode(const SubmitVideo & submit) {
    check_video_prompt(submit.prompt);
    auto message      = make_message("submit_video", submit.request_id);
    message["prompt"] = submit.prompt;
    return dump_bounded_message(message);
}

std::string encode(const GetVideoStatus & status) {
    return encode_control("get_video_status", status.request_id, "job_id", status.job_id);
}

std::string encode(const CancelVideo & cancel) {
    return encode_control("cancel_video", cancel.request_id, "job_id", cancel.job_id);
}

std::string encode(const AcquireVideoRead & acquire) {
    return encode_control("acquire_video_read", acquire.request_id, "job_id", acquire.job_id);
}

std::string encode(const ReleaseVideoRead & release) {
    return encode_control("release_video_read", release.request_id, "lease_id", release.lease_id);
}

std::string encode(const VideoSnapshot & snapshot) {
    check_snapshot(snapshot);
    auto message               = make_message("video_snapshot", snapshot.request_id);
    message["job_id"]          = snapshot.job_id;
    message["state"]           = snapshot.state;
    message["revision"]        = snapshot.revision;
    message["completed_steps"] = snapshot.completed_steps;
    if (snapshot.error_code) {
        message["error_code"] = *snapshot.error_code;
    }
    return dump_bounded_message(message);
}

std::string encode(const VideoReadGrant & grant) {
    check_read_grant(grant);
    auto message           = make_message("video_read_grant", grant.request_id);
    message["job_id"]      = grant.job_id;
    message["lease_id"]    = grant.lease_id;
    message["artifact_id"] = grant.artifact_id;
    message["bytes"]       = grant.bytes;
    return dump_bounded_message(message);
}

std::string encode(const VideoReadReleased & released) {
    return encode_control(
        "video_read_released",
        released.request_id,
        "lease_id",
        released.lease_id
    );
}

std::string encode(const MediaFailure & failure) {
    for (const auto & [error, name] : MEDIA_ERRORS) {
        if (error == failure.error) {
            auto message     = make_message("media_failure", failure.request_id);
            message["error"] = name;
            return dump_bounded_message(message);
        }
    }
    throw std::invalid_argument("Unknown media IPC error");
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
    return dump_bounded_message(message);
}

std::string encode(const GeneratedToken & token) {
    check_generation_sequence(token.seq);
    auto message        = make_message("generated_token", token.request_id);
    message["seq"]      = token.seq;
    message["token_id"] = token.token_id;
    return dump_bounded_message(message);
}

std::string encode(const GenerationFailure & failure) {
    auto message               = make_message("generation_failure", failure.request_id);
    message["invalid_request"] = failure.invalid_request;
    message["message"]         = failure.message;
    return dump_bounded_message(message);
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
    if (type == "submit_video") {
        check_media_fields(message, 1);
        const auto & prompt = read_string(message, "prompt");
        check_video_prompt(prompt);
        return SubmitVideo{ read_request_id(message), prompt };
    }
    if (type == "get_video_status") {
        return GetVideoStatus{ read_request_id(message), read_control_id(message, "job_id") };
    }
    if (type == "cancel_video") {
        return CancelVideo{ read_request_id(message), read_control_id(message, "job_id") };
    }
    if (type == "acquire_video_read") {
        return AcquireVideoRead{ read_request_id(message), read_control_id(message, "job_id") };
    }
    if (type == "release_video_read") {
        return ReleaseVideoRead{ read_request_id(message), read_control_id(message, "lease_id") };
    }
    throw std::invalid_argument("Unknown IPC request type");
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
    if (type == "video_snapshot") {
        const bool has_error = message.contains("error_code");
        check_media_fields(message, has_error ? 5 : 4);
        VideoSnapshot snapshot{
            read_request_id(message),
            read_string(message, "job_id"),
            read_string(message, "state"),
            read_sequence(message, "revision"),
            read_sequence(message, "completed_steps"),
            std::nullopt,
        };
        if (has_error) {
            snapshot.error_code = read_string(message, "error_code");
        }
        check_snapshot(snapshot);
        return snapshot;
    }
    if (type == "video_read_grant") {
        check_media_fields(message, 4);
        VideoReadGrant grant{
            read_request_id(message),         read_string(message, "job_id"),
            read_string(message, "lease_id"), read_string(message, "artifact_id"),
            read_sequence(message, "bytes"),
        };
        check_read_grant(grant);
        return grant;
    }
    if (type == "video_read_released") {
        return VideoReadReleased{ read_request_id(message), read_control_id(message, "lease_id") };
    }
    if (type == "media_failure") {
        check_media_fields(message, 1);
        const auto & code = read_string(message, "error");
        for (const auto & [error, name] : MEDIA_ERRORS) {
            if (code == name) {
                return MediaFailure{ read_request_id(message), error };
            }
        }
        throw std::invalid_argument("Unknown media IPC error");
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
