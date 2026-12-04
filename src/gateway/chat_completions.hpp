#ifndef DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP
#define DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP

#include "tokenizer/tokenizer.hpp"
#include "websocket_endpoint.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace duckinfer {

class ChatCompletions {
  public:
    using Generate = std::function<std::string(std::span<const std::uint32_t>)>;

    ChatCompletions(std::string model_id, const std::filesystem::path & tokenizer_snapshot, Generate generate);

    WebSocketEndpoint::HttpResponse        reply(std::string_view body);
    static WebSocketEndpoint::HttpResponse unavailable();

  private:
    std::string         model_id_;
    model::ChatTemplate chat_template_;
    model::Tokenizer    tokenizer_;
    Generate            generate_;
    std::uint64_t       next_completion_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP
