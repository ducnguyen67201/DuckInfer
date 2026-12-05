#ifndef DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP
#define DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP

#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "tokenizer/tokenizer.hpp"
#include "websocket_endpoint.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer {

class ChatCompletions {
  public:
    using GenerationCallback = std::function<void(protocol::GenerationResult)>;
    using Generate = std::function<bool(std::vector<std::uint32_t>, std::uint32_t, SamplingConfig, GenerationCallback)>;

    ChatCompletions(std::string model_id, const std::filesystem::path & tokenizer_snapshot);

    void reply(std::string_view body, const Generate & generate, WebSocketEndpoint::HttpReply respond);
    static WebSocketEndpoint::HttpResponse unavailable();

  private:
    std::string                             model_id_;
    model::ChatTemplate                     chat_template_;
    std::shared_ptr<const model::Tokenizer> tokenizer_;
    std::uint64_t                           next_completion_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HPP
