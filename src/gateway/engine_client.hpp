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

// Both the blocking client and the queued worker check reply order for each request.
namespace engine_reply {

// Each text delta advances the sequence by one. Finished must match the last delta.
void accept_delta(const protocol::Delta & delta, std::uint64_t & last_sequence);
void check_finished(const protocol::Finished & finished, std::uint64_t last_sequence);

// Record streamed IDs and compare them with the final result, excluding a trailing EOS token.
void accept_generated_token(
    const protocol::Generate &       request,
    const protocol::GeneratedToken & token,
    std::vector<std::uint32_t> &     streamed
);
void check_generated(
    const protocol::Generate &     request,
    const protocol::Generated &    generated,
    std::span<const std::uint32_t> streamed
);

}  // namespace engine_reply

// Owns the gateway-side ZeroMQ connection to the engine. Use it on its owning thread.
class EngineClient {
  public:
    using TokenHandler = std::function<void(std::uint32_t)>;

    explicit EngineClient(std::string endpoint);
    ~EngineClient();

    // A blocking Submit call either collects the text or delivers each event to the caller.
    std::string submit(const protocol::Submit & request, std::chrono::milliseconds timeout);
    void        stream(
               const protocol::Submit &                     request,
               std::chrono::milliseconds                    timeout,
               const std::function<void(protocol::Event)> & deliver
           );
    // Streaming requires on_token. Keep any stop flags alive until generate returns.
    protocol::GenerationResult generate(
        const protocol::Generate & request,
        std::chrono::milliseconds  timeout,
        const std::atomic_bool *   stopping  = nullptr,
        const TokenHandler &       on_token  = {},
        const std::atomic_bool *   cancelled = nullptr
    );

    // The worker can retry a send that returns false and poll for replies from any active request.
    bool                           try_send(std::string_view payload);
    std::optional<protocol::Reply> receive(std::chrono::milliseconds wait);
    // Close the current connection. The next send or receive opens a new one.
    void                           reset();

  private:
    struct Connection;

    Connection & connection();

    std::string                 endpoint_;
    std::unique_ptr<Connection> connection_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENGINE_CLIENT_HPP
