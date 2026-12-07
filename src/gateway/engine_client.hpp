#ifndef DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP
#define DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP

#include "../protocol/messages.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace duckinfer {

namespace engine_reply {

void accept_delta(const protocol::Delta & delta, std::uint64_t & last_sequence);
void check_finished(const protocol::Finished & finished, std::uint64_t last_sequence);
void accept_generated_token(const protocol::Generate &       request,
                            const protocol::GeneratedToken & token,
                            std::vector<std::uint32_t> &     streamed);
void check_generated(const protocol::Generate &     request,
                     const protocol::Generated &    generated,
                     std::span<const std::uint32_t> streamed);

}  // namespace engine_reply

// Owns the gateway-side ZeroMQ connection to the engine. Use it on its owning thread.
class EngineClient {
  public:
    using TokenHandler = std::function<void(std::uint32_t)>;

    explicit EngineClient(std::string endpoint);
    ~EngineClient();

    std::string                submit(const protocol::Submit & request, std::chrono::milliseconds timeout);
    void                       stream(const protocol::Submit &                     request,
                                      std::chrono::milliseconds                    timeout,
                                      const std::function<void(protocol::Event)> & deliver);
    protocol::GenerationResult generate(const protocol::Generate & request,
                                        std::chrono::milliseconds  timeout,
                                        const std::atomic_bool *   stopping  = nullptr,
                                        const TokenHandler &       on_token  = {},
                                        const std::atomic_bool *   cancelled = nullptr);

    bool                           try_send(std::string_view payload);
    std::optional<protocol::Reply> receive(std::chrono::milliseconds wait);
    void                           reset();

  private:
    struct Connection;

    Connection & connection();

    std::string                 endpoint_;
    std::unique_ptr<Connection> connection_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP
