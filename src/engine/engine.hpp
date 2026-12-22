#ifndef DUCKINFER_ENGINE_ENGINE_HPP
#define DUCKINFER_ENGINE_ENGINE_HPP

#include "cli/kv_cache_log.hpp"
#include "engine/execution/model_runner.hpp"
#include "model/cpu/memory_options.hpp"
#include "server/served_model.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <zmq.hpp>

namespace duckinfer {

namespace media {
class MediaRuntime;
}

// Owns the ZeroMQ socket that receives gateway commands and routes replies back to each client.
class EngineEndpoint {
  public:
    EngineEndpoint();
    explicit EngineEndpoint(const std::string & endpoint);

    std::string bound_address() const;

    // Run the request loop. Submit uses the fixed reply and Generate borrows the model runner.
    // A zero chunk limit processes the entire uncached prompt in one turn.
    void serve(
        std::string_view    response_text,
        const ModelRunner * model_runner,
        bool                print_submit         = false,
        KVCacheLogging      cache_logging        = KVCacheLogging::Off,
        std::size_t         prefill_chunk_tokens = 0
    );

    // Run on a caller-owned ROUTER socket. The optional media runtime borrows its services
    // until this loop drains the worker and returns. Normal chat servers omit it.
    static void serve_socket(
        zmq::socket_t &       socket,
        std::string_view      response_text,
        const ModelRunner *   model_runner,
        bool                  print_submit         = false,
        KVCacheLogging        cache_logging        = KVCacheLogging::Off,
        std::size_t           prefill_chunk_tokens = 0,
        media::MediaRuntime * media_runtime        = nullptr
    );

  private:
    void bind(std::string_view endpoint);

    zmq::context_t context_;
    zmq::socket_t  socket_{ context_, zmq::socket_type::router };
};

// Runs a standalone endpoint or a supervised engine with an optional loaded model.
class Engine {
  public:
    explicit Engine(const std::string & endpoint);

    // Standalone mode listens at the supplied endpoint and serves fixed replies.
    void run(bool print_submit = false);

    // Keep the identity from the same checkpoint used to construct the runner.
    struct LoadedModel {
        ModelRunner runner;
        ServedModel identity;
    };

    // The gateway starts this mode. Configure KV memory before announcing the bound address.
    static void run_supervised(
        std::optional<LoadedModel> model         = std::nullopt,
        KVCacheLogging             cache_logging = KVCacheLogging::Off,
        model::cpu::MemoryOptions  memory        = {}
    );

  private:
    EngineEndpoint engine_endpoint_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_ENGINE_HPP
