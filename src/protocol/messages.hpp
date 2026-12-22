#ifndef DUCKINFER_PROTOCOL_MESSAGES_HPP
#define DUCKINFER_PROTOCOL_MESSAGES_HPP

#include "sampling/sampling_config.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace duckinfer::protocol {

// The gateway and engine share limits on IPC message size, output tokens and active requests.
inline constexpr std::size_t      MAX_MESSAGE_BYTES      = 65'536;
inline constexpr std::uint32_t    MAX_GENERATION_TOKENS  = 128;
inline constexpr std::size_t      MAX_ACTIVE_GENERATIONS = 5;
inline constexpr std::string_view CHAT_REQUEST_ID_PREFIX = "chat-";
// Bound a single transfer independently of the completed job's retention period.
inline constexpr auto             VIDEO_READ_LIFETIME    = std::chrono::minutes{ 2 };

// Matches commands to replies on one gateway connection, even when replies interleave.
class EngineRequestId {
  public:
    explicit EngineRequestId(std::string value);

    const std::string & value() const;
    bool                operator==(const EngineRequestId &) const = default;

  private:
    std::string value_;
};

// The WebSocket path sends a text prompt and receives Delta events followed by Finished.
struct Submit {
    EngineRequestId request_id;
    std::string     prompt;
};

// HTTP chat sends a tokenized prompt. Streaming requests also receive individual token updates.
struct Generate {
    EngineRequestId            request_id;
    std::vector<std::uint32_t> token_ids;
    std::uint32_t              max_new_tokens;
    SamplingConfig             sampling{};
    bool                       stream = false;
};

// Send cancellation on the same connection as the original Generate command.
struct CancelGeneration {
    EngineRequestId request_id;
};

// One command ID per IPC operation. A job ID is issued by the engine and outlives the HTTP request.
struct SubmitVideo {
    EngineRequestId request_id;
    std::string     prompt;
};

struct GetVideoStatus {
    EngineRequestId request_id;
    std::string     job_id;
};

struct CancelVideo {
    EngineRequestId request_id;
    std::string     job_id;
};

// The gateway requests content by job ID and releases only its own reader.
struct AcquireVideoRead {
    EngineRequestId request_id;
    std::string     job_id;
};

struct ReleaseVideoRead {
    EngineRequestId request_id;
    std::string     lease_id;
};

bool valid_job_id(std::string_view id);
bool valid_video_prompt(std::string_view prompt);

// Text sequences start at one. Finished reports the final sequence number for this request.
struct Delta {
    EngineRequestId request_id;
    std::uint64_t   seq;
    std::string     text;
};

struct Finished {
    EngineRequestId request_id;
    std::uint64_t   last_seq;
};

// The final result contains all generated IDs, including the end token when reached_eos is true.
struct Generated {
    EngineRequestId            request_id;
    std::vector<std::uint32_t> token_ids;
    bool                       reached_eos;
};

// Streamed tokens start at sequence one and omit the end token.
struct GeneratedToken {
    EngineRequestId request_id;
    std::uint32_t   seq;
    std::uint32_t   token_id;
};

// The gateway uses invalid_request to distinguish bad client input from an engine failure.
struct GenerationFailure {
    EngineRequestId request_id;
    bool            invalid_request;
    std::string     message;
};

// Snapshots contain only public job metadata. Neither prompts nor output paths cross back.
struct VideoSnapshot {
    EngineRequestId            request_id;
    std::string                job_id;
    std::string                state;
    std::uint64_t              revision;
    std::uint64_t              completed_steps;
    std::optional<std::string> error_code;
};

// Private to the gateway and engine. The gateway resolves this key under its session root.
struct VideoReadGrant {
    EngineRequestId request_id;
    std::string     job_id;
    std::string     lease_id;
    std::string     artifact_id;
    std::uint64_t   bytes;
};

struct VideoReadReleased {
    EngineRequestId request_id;
    std::string     lease_id;
};

// A command can fail independently of the state of an admitted job.
enum class MediaError : std::uint8_t {
    Invalid,
    Missing,
    NotReady,
    Busy,
    Unavailable,
};

struct MediaFailure {
    EngineRequestId request_id;
    MediaError      error;
};

using MediaCommand =
    std::variant<SubmitVideo, GetVideoStatus, CancelVideo, AcquireVideoRead, ReleaseVideoRead>;
using MediaReply = std::variant<VideoSnapshot, VideoReadGrant, VideoReadReleased, MediaFailure>;

// The socket carries text and control messages. Video bytes stay outside IPC.
using Request = std::variant<
    Submit,
    Generate,
    CancelGeneration,
    SubmitVideo,
    GetVideoStatus,
    CancelVideo,
    AcquireVideoRead,
    ReleaseVideoRead>;
using Event = std::variant<Delta, Finished>;
using Reply = std::variant<
    Delta,
    Finished,
    GeneratedToken,
    Generated,
    GenerationFailure,
    VideoSnapshot,
    VideoReadGrant,
    VideoReadReleased,
    MediaFailure>;

// A result ends generation. An update can also carry a single streamed token.
using GenerationResult = std::variant<Generated, GenerationFailure>;
using GenerationUpdate = std::variant<GeneratedToken, Generated, GenerationFailure>;

// Borrow the ID of the current operation, which is distinct from the job ID.
const EngineRequestId & media_command_id(const MediaCommand & command);

// Encode one versioned JSON message per IPC payload.
std::string encode(const Submit & submit);
std::string encode(const Generate & generate);
std::string encode(const CancelGeneration & cancel);
std::string encode(const SubmitVideo & submit);
std::string encode(const GetVideoStatus & status);
std::string encode(const CancelVideo & cancel);
std::string encode(const AcquireVideoRead & acquire);
std::string encode(const ReleaseVideoRead & release);
std::string encode(const VideoSnapshot & snapshot);
std::string encode(const VideoReadGrant & grant);
std::string encode(const VideoReadReleased & released);
std::string encode(const MediaFailure & failure);
std::string encode(const Delta & delta);
std::string encode(const Finished & finished);
std::string encode(const Generated & generated);
std::string encode(const GeneratedToken & token);
std::string encode(const GenerationFailure & failure);

// A variant uses the same wire format as the concrete message it holds.
template <typename... Messages> std::string encode(const std::variant<Messages...> & message) {
    return std::visit(
        [](const auto & value) {
            return encode(value);
        },
        message
    );
}

// Decoders validate the payload and return messages that own their strings and token IDs.
Submit           decode_submit(std::string_view payload);
Request          decode_request(std::string_view payload);
Event            decode_event(std::string_view payload);
Reply            decode_reply(std::string_view payload);
GenerationResult decode_generation_result(std::string_view payload);
GenerationUpdate decode_generation_update(std::string_view payload);

}  // namespace duckinfer::protocol

#endif  // DUCKINFER_PROTOCOL_MESSAGES_HPP
