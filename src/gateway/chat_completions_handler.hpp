#ifndef DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP
#define DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP

#include "gateway_endpoint.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "tokenizer/tokenizer.hpp"
#include "transport/http_message.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer {

// Prepares JSON and SSE chat replies for GatewayEndpoint.
class ChatCompletionsHandler {
  public:
    using GenerationCallback = std::function<void(protocol::GenerationResult)>;
    using Generate = std::function<bool(std::vector<std::uint32_t>, std::uint32_t, SamplingConfig, GenerationCallback)>;

    struct StreamCallbacks {
        std::function<void(std::uint32_t)>      token;
        GenerationCallback                      finish;
        std::shared_ptr<const std::atomic_bool> cancelled;
    };

    using StreamGenerate =
        std::function<bool(std::vector<std::uint32_t>, std::uint32_t, SamplingConfig, StreamCallbacks)>;

    ChatCompletionsHandler(std::string model_id, const std::filesystem::path & tokenizer_snapshot);

    void                reply(std::string_view            body,
                              const Generate &            generate,
                              GatewayEndpoint::HttpReply  respond,
                              const StreamGenerate &      stream_generate = {},
                              GatewayEndpoint::HttpStream stream          = {});
    static HttpResponse unavailable();

  private:
    std::string                             model_id_;
    model::ChatTemplate                     chat_template_;
    std::shared_ptr<const model::Tokenizer> tokenizer_;
    std::uint64_t                           next_completion_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP
