#ifndef DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP
#define DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP

#include "../protocol/messages.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <string>

namespace duckinfer {

// Owns the gateway-side ZeroMQ connection to the engine. Use it on its owning thread.
class EngineClient {
  public:
    explicit EngineClient(std::string endpoint);
    ~EngineClient();

    std::string                submit(const protocol::Submit & request, std::chrono::milliseconds timeout);
    void                       stream(const protocol::Submit &                     request,
                                      std::chrono::milliseconds                    timeout,
                                      const std::function<void(protocol::Event)> & deliver);
    protocol::GenerationResult generate(const protocol::Generate & request,
                                        std::chrono::milliseconds  timeout,
                                        const std::atomic_bool *   stopping = nullptr);

  private:
    struct Connection;

    std::string                 endpoint_;
    std::unique_ptr<Connection> connection_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP
