#ifndef DUCKINFER_PROTOCOL_MESSAGES_HPP
#define DUCKINFER_PROTOCOL_MESSAGES_HPP

#include "sampling/sampling_config.hpp"

#include <cstddef>
#include <cstdint>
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

// Commands travel to the engine. Replies carry text events or generation updates back.
using Request = std::variant<Submit, Generate, CancelGeneration>;
using Event   = std::variant<Delta, Finished>;
using Reply   = std::variant<Delta, Finished, GeneratedToken, Generated, GenerationFailure>;

// A result ends generation. An update can also carry a single streamed token.
using GenerationResult = std::variant<Generated, GenerationFailure>;
using GenerationUpdate = std::variant<GeneratedToken, Generated, GenerationFailure>;

// Encode one versioned JSON message per IPC payload.
std::string encode(const Submit & submit);
std::string encode(const Generate & generate);
std::string encode(const CancelGeneration & cancel);
std::string encode(const Delta & delta);
std::string encode(const Finished & finished);
std::string encode(const Generated & generated);
std::string encode(const GeneratedToken & token);
std::string encode(const GenerationFailure & failure);

// Decoders validate the payload and return messages that own their strings and token IDs.
Submit           decode_submit(std::string_view payload);
Request          decode_request(std::string_view payload);
Event            decode_event(std::string_view payload);
Reply            decode_reply(std::string_view payload);
GenerationResult decode_generation_result(std::string_view payload);
GenerationUpdate decode_generation_update(std::string_view payload);

}  // namespace duckinfer::protocol

#endif  // DUCKINFER_PROTOCOL_MESSAGES_HPP
