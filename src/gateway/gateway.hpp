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

// Connects WebSocket prompts and HTTP chat requests to one local engine.
class Gateway {
  public:
    explicit Gateway(std::string engine_endpoint);

    // Send one text request and wait for all of its reply events.
    std::string run(const protocol::Submit & request, std::chrono::milliseconds timeout) const;
    // Borrows the handler until the server stops. An empty handler leaves chat unavailable.
    void serve(std::uint16_t port, std::optional<ChatCompletionsHandler> & chat_handler) const;

  private:
    std::string engine_endpoint_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GATEWAY_HPP
