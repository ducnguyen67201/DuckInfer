#ifndef DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP
#define DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP

#include "gateway_endpoint.hpp"
#include "generation_request.hpp"
#include "model_router.hpp"
#include "protocol/messages.hpp"
#include "sampling/sampling_config.hpp"
#include "tokenizer/tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace duckinfer {

// Converts chat messages into prompt tokens and decodes engine results into JSON or SSE replies.
class ChatCompletionsHandler {
  public:
    // A generator takes the prompt and callbacks. Returning false signals a full or closed queue.
    using GenerationCallback = std::function<void(protocol::GenerationResult)>;
    using Generate           = std::function<
                  bool(std::vector<std::uint32_t>, std::uint32_t, SamplingConfig, GenerationCallback)>;

    // Deliver tokens in order on the gateway I/O thread. A disconnect sets the cancellation flag.
    struct StreamCallbacks {
        std::function<void(std::uint32_t)>      token;
        GenerationCallback                      finish;
        std::shared_ptr<const std::atomic_bool> cancelled;
    };

    using StreamGenerate = std::function<
        bool(std::vector<std::uint32_t>, std::uint32_t, SamplingConfig, StreamCallbacks)>;

    explicit ChatCompletionsHandler(const std::filesystem::path & tokenizer_snapshot);

    // The route borrows this handler. Both callbacks must target the same worker.
    ServedRoute
    bind(std::string public_id, Generate generate, StreamGenerate stream_generate = {}) &;

  private:
    void reply(
        GenerationRequest           incoming,
        const Generate &            generate,
        GatewayEndpoint::HttpReply  respond,
        const StreamGenerate &      stream_generate,
        GatewayEndpoint::HttpStream stream
    );
    model::ChatTemplate                     chat_template_;
    std::shared_ptr<const model::Tokenizer> tokenizer_;
    std::uint64_t                           next_completion_id_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_CHAT_COMPLETIONS_HANDLER_HPP
