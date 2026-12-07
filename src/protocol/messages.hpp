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

inline constexpr std::size_t      MAX_MESSAGE_BYTES      = 65'536;
inline constexpr std::uint32_t    MAX_GENERATION_TOKENS  = 128;
inline constexpr std::size_t      MAX_ACTIVE_GENERATIONS = 5;
inline constexpr std::string_view CHAT_REQUEST_ID_PREFIX = "chat-";

class EngineRequestId {
  public:
    explicit EngineRequestId(std::string value);

    const std::string & value() const;
    bool                operator==(const EngineRequestId &) const = default;

  private:
    std::string value_;
};

struct Submit {
    EngineRequestId request_id;
    std::string     prompt;
};

struct Generate {
    EngineRequestId            request_id;
    std::vector<std::uint32_t> token_ids;
    std::uint32_t              max_new_tokens;
    SamplingConfig             sampling{};
    bool                       stream = false;
};

struct CancelGeneration {
    EngineRequestId request_id;
};

struct Delta {
    EngineRequestId request_id;
    std::uint64_t   seq;
    std::string     text;
};

struct Finished {
    EngineRequestId request_id;
    std::uint64_t   last_seq;
};

struct Generated {
    EngineRequestId            request_id;
    std::vector<std::uint32_t> token_ids;
    bool                       reached_eos;
};

struct GeneratedToken {
    EngineRequestId request_id;
    std::uint32_t   seq;
    std::uint32_t   token_id;
};

struct GenerationFailure {
    EngineRequestId request_id;
    bool            invalid_request;
    std::string     message;
};

using Request          = std::variant<Submit, Generate, CancelGeneration>;
using Event            = std::variant<Delta, Finished>;
using Reply            = std::variant<Delta, Finished, GeneratedToken, Generated, GenerationFailure>;
using GenerationResult = std::variant<Generated, GenerationFailure>;
using GenerationUpdate = std::variant<GeneratedToken, Generated, GenerationFailure>;

std::string encode(const Submit & submit);
std::string encode(const Generate & generate);
std::string encode(const CancelGeneration & cancel);
std::string encode(const Delta & delta);
std::string encode(const Finished & finished);
std::string encode(const Generated & generated);
std::string encode(const GeneratedToken & token);
std::string encode(const GenerationFailure & failure);

Submit           decode_submit(std::string_view payload);
Request          decode_request(std::string_view payload);
Event            decode_event(std::string_view payload);
Reply            decode_reply(std::string_view payload);
GenerationResult decode_generation_result(std::string_view payload);
GenerationUpdate decode_generation_update(std::string_view payload);

}  // namespace duckinfer::protocol

#endif  // DUCKINFER_PROTOCOL_MESSAGES_HPP
