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

class Gateway {
  public:
    explicit Gateway(std::string engine_endpoint);

    std::string run(const protocol::Submit & request, std::chrono::milliseconds timeout) const;
    void        serve(std::uint16_t port, std::optional<ChatCompletionsHandler> & chat_handler) const;

  private:
    std::string engine_endpoint_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_GATEWAY_HPP
