#ifndef DUCKINFER_PROTOCOL_MESSAGES_HPP
#define DUCKINFER_PROTOCOL_MESSAGES_HPP

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>

namespace duckinfer::protocol {

inline constexpr std::size_t MAX_MESSAGE_BYTES = 65'536;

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

struct Delta {
    EngineRequestId request_id;
    std::uint64_t   seq;
    std::string     text;
};

struct Finished {
    EngineRequestId request_id;
    std::uint64_t   last_seq;
};

using Event = std::variant<Delta, Finished>;

std::string encode(const Submit & submit);
std::string encode(const Delta & delta);
std::string encode(const Finished & finished);

Submit decode_submit(std::string_view payload);
Event  decode_event(std::string_view payload);

}  // namespace duckinfer::protocol

#endif  // DUCKINFER_PROTOCOL_MESSAGES_HPP
