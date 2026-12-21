#ifndef DUCKINFER_GATEWAY_GATEWAY_HPP
#define DUCKINFER_GATEWAY_GATEWAY_HPP

#include "chat_completions_handler.hpp"

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

namespace duckinfer::protocol {
struct Submit;
}

namespace duckinfer {

class EngineProcess;

// Connects WebSocket prompts and HTTP chat requests to one local engine.
class Gateway {
  public:
    explicit Gateway(std::string engine_endpoint);

    // Send one text request and wait for all of its reply events.
    std::string run(const protocol::Submit & request, std::chrono::milliseconds timeout) const;
    // Borrow the supervised engine and its tokenizer until the server stops.
    static void serve(
        std::uint16_t                           port,
        const EngineProcess &                   engine,
        std::optional<ChatCompletionsHandler> & chat
    );

  private:
    std::string engine_endpoint_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GATEWAY_HPP
