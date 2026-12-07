#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "backend/execution_backend.hpp"
#include "engine/kv_cache/kv_cache_manager.hpp"
#include "model/safetensors.hpp"
#include "model_runner.hpp"

#include <array>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <zmq.hpp>
#include <zmq_addon.hpp>

namespace duckinfer {
namespace {

using terminal_color::Palette;
using terminal_color::Style;

constexpr int              REPLY_SEND_TIMEOUT_MS = 500;
constexpr std::string_view FIXED_REPLY           = "DuckInfer engine reply";
constexpr std::size_t      BYTES_PER_MIB         = std::size_t{ 1024 } * 1024;
constexpr std::size_t      DEFAULT_KV_CACHE_MIB  = 64;

struct ReceivedRequest {
    zmq::message_t    routing_identity;
    protocol::Request request;
};

void discard_remaining_request_frames(zmq::socket_t & socket, zmq::message_t & request_frame) {
    while (request_frame.more()) {
        if (!socket.recv(request_frame)) {
            throw std::runtime_error("Could not finish reading an IPC request");
        }
    }
}

ReceivedRequest receive_request(zmq::socket_t & socket) {
    zmq::message_t routing_identity;
    zmq::message_t request_frame;
    if (!socket.recv(routing_identity) || !routing_identity.more() || !socket.recv(request_frame)) {
        throw std::invalid_argument("Expected a ROUTER identity and IPC request frame");
    }
    if (request_frame.more()) {
        discard_remaining_request_frames(socket, request_frame);
        throw std::invalid_argument("Expected a single IPC request frame");
    }

    return { std::move(routing_identity), protocol::decode_request(request_frame.to_string_view()) };
}

bool send_message(zmq::socket_t & socket, const zmq::message_t & routing_identity, const std::string & payload) {
    const std::array frames{ zmq::buffer(routing_identity.data(), routing_identity.size()), zmq::buffer(payload) };
    return zmq::send_multipart(socket, frames).has_value();
}

bool is_chat_request_id(std::string_view request_id) {
    if (!request_id.starts_with(protocol::CHAT_REQUEST_ID_PREFIX)) {
        return false;
    }
    request_id.remove_prefix(protocol::CHAT_REQUEST_ID_PREFIX.size());
    return !request_id.empty() && request_id.find_first_not_of("0123456789") == std::string_view::npos;
}

std::size_t kv_prefix_cache_bytes() {
    const auto * setting = std::getenv("DUCKINFER_KV_PREFIX_CACHE_MIB");
    if (setting == nullptr) {
        return DEFAULT_KV_CACHE_MIB * BYTES_PER_MIB;
    }
    std::size_t        size_mib = 0;
    const auto * const end      = setting + std::strlen(setting);
    const auto [next, error]    = std::from_chars(setting, end, size_mib);
    if (error != std::errc{} || next != end || size_mib > std::numeric_limits<std::size_t>::max() / BYTES_PER_MIB) {
        throw std::invalid_argument("DUCKINFER_KV_PREFIX_CACHE_MIB must be a nonnegative cache budget in MiB");
    }
    return size_mib * BYTES_PER_MIB;
}

void log_prefix_cache(const std::string &        request_id,
                      std::size_t                prompt_token_count,
                      std::optional<std::size_t> reused_tokens) {
    if (!reused_tokens) {
        std::fprintf(stderr,
                     "INFO: KV prefix cache request_id=%s status=disabled prompt_tokens=%zu "
                     "cached_prompt_tokens=0 hit_pct=n/a\n",
                     request_id.c_str(), prompt_token_count);
        return;
    }
    const auto hit_pct = 100.0 * static_cast<double>(*reused_tokens) / static_cast<double>(prompt_token_count);
    std::fprintf(stderr,
                 "INFO: KV prefix cache request_id=%s status=%s prompt_tokens=%zu "
                 "cached_prompt_tokens=%zu hit_pct=%.1f\n",
                 request_id.c_str(), *reused_tokens > 0 ? "hit" : "miss", prompt_token_count, *reused_tokens, hit_pct);
}

protocol::GenerationResult generate(const ModelRunner *               runner,
                                    const protocol::Generate &        request,
                                    const ModelRunner::TokenHandler & on_token,
                                    KVCacheManager *                  kv_cache) {
    if (runner == nullptr) {
        return protocol::GenerationFailure{ request.request_id, false, "The engine has no loaded model" };
    }
    try {
        const auto &                request_id = request.request_id.value();
        ModelRunner::PrefillHandler on_prefill;
        if (is_chat_request_id(request_id)) {
            on_prefill = [&request_id](std::size_t prompt_token_count, std::optional<std::size_t> reused_tokens) {
                log_prefix_cache(request_id, prompt_token_count, reused_tokens);
            };
        }
        auto       tokens      = runner->generate(request.token_ids, request.max_new_tokens, request.sampling, on_token,
                                                  on_prefill, kv_cache);
        const bool reached_eos = runner->is_eos_token(tokens.back());
        return protocol::Generated{ request.request_id, std::move(tokens), reached_eos };
    } catch (const std::invalid_argument & error) {
        return protocol::GenerationFailure{ request.request_id, true, error.what() };
    } catch (const std::out_of_range & error) {
        return protocol::GenerationFailure{ request.request_id, true, error.what() };
    } catch (const zmq::error_t &) {
        throw;
    } catch (const std::exception & error) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' ' << error.what() << '\n';
        return protocol::GenerationFailure{ request.request_id, false, "Model generation failed" };
    }
}

void reply_to_generation(zmq::socket_t &                     socket,
                         const zmq::message_t &              routing_identity,
                         const ModelRunner *                 model_runner,
                         const protocol::Generate &          request,
                         KVCacheManager *                    kv_cache,
                         const KVCacheManager::DecodeToken & decode_cache_token) {
    ModelRunner::TokenHandler on_token;
    std::uint32_t             sequence  = 0;
    bool                      delivered = true;
    if (request.stream) {
        on_token = [&](std::uint32_t token_id) {
            const protocol::GeneratedToken token{ request.request_id, ++sequence, token_id };
            delivered = send_message(socket, routing_identity, protocol::encode(token));
            return delivered;
        };
    }
    const auto result = generate(model_runner, request, on_token, kv_cache);
    if (!delivered) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Timed out streaming a generated token") << '\n';
        return;
    }
    const auto & request_id = request.request_id.value();
    if (decode_cache_token && kv_cache != nullptr && std::holds_alternative<protocol::Generated>(result) &&
        is_chat_request_id(request_id)) {
        try {
            kv_cache->log_memory(stderr, request_id, decode_cache_token);
        } catch (const std::exception &) {
            std::fprintf(stderr, "WARNING: KV cache preview failed request_id=%s\n", request_id.c_str());
        }
    }
    const auto payload = std::visit(
        [](const auto & response) {
            return protocol::encode(response);
        },
        result);
    if (!send_message(socket, routing_identity, payload)) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the generation result") << '\n';
    }
}

}  // namespace

EngineEndpoint::EngineEndpoint() {
    bind(transport::AUTOMATIC_ENGINE_BIND_ADDRESS);
}

EngineEndpoint::EngineEndpoint(const std::string & endpoint) {
    transport::validate_ipc_address(endpoint);
    bind(endpoint);
}

std::string EngineEndpoint::bound_address() const {
    return socket_.get(zmq::sockopt::last_endpoint);
}

void EngineEndpoint::bind(std::string_view endpoint) {
    socket_.set(zmq::sockopt::router_mandatory, 1);
    socket_.set(zmq::sockopt::linger, 0);
    socket_.set(zmq::sockopt::sndtimeo, REPLY_SEND_TIMEOUT_MS);
    socket_.set(zmq::sockopt::maxmsgsize, static_cast<std::int64_t>(protocol::MAX_MESSAGE_BYTES));
    socket_.bind(std::string(endpoint));
}

void EngineEndpoint::serve(std::string_view                    response_text,
                           const ModelRunner *                 model_runner,
                           bool                                print_submit,
                           KVCacheManager *                    kv_cache,
                           const KVCacheManager::DecodeToken & decode_cache_token) {
    const Palette diagnostics(stderr);
    for (;;) {
        try {
            const auto [routing_identity, request] = receive_request(socket_);
            if (const auto * generation = std::get_if<protocol::Generate>(&request)) {
                reply_to_generation(socket_, routing_identity, model_runner, *generation, kv_cache, decode_cache_token);
                continue;
            }

            const auto & submit = std::get<protocol::Submit>(request);
            if (print_submit) {
                std::cout << "Submit " << protocol::encode(submit) << '\n' << std::flush;
            }

            const protocol::Delta    delta{ submit.request_id, 1, std::string(response_text) };
            const protocol::Finished finished{ submit.request_id, delta.seq };
            if (!send_message(socket_, routing_identity, protocol::encode(delta)) ||
                !send_message(socket_, routing_identity, protocol::encode(finished))) {
                std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the IPC reply") << '\n';
            }
        } catch (const std::invalid_argument & error) {
            std::cerr << diagnostics.apply(Style::Error, error.what()) << '\n';
        } catch (const zmq::error_t & error) {
            if (error.num() != EHOSTUNREACH) {
                throw;
            }
            std::cerr << diagnostics.apply(Style::Warning, "IPC client disconnected before receiving its reply")
                      << '\n';
        }
    }
}

Engine::Engine(const std::string & endpoint) : engine_endpoint_(endpoint) {}

Engine::Engine(std::optional<ModelRunner> model_runner) : model_runner_(std::move(model_runner)) {}

void Engine::run(bool print_submit) {
    const Palette output(stdout);
    std::cout << output.apply(Style::Success, "Engine ready") << '\n' << std::flush;
    engine_endpoint_.serve(FIXED_REPLY, nullptr, print_submit);
}

void Engine::run_supervised(std::optional<ModelRunner>          model_runner,
                            const KVCacheManager::DecodeToken & decode_cache_token) {
    Engine                        engine(std::move(model_runner));
    const auto *                  runner = engine.model_runner_ ? &*engine.model_runner_ : nullptr;
    std::optional<KVCacheManager> kv_cache;
    if (runner != nullptr) {
        const auto cache_bytes = kv_prefix_cache_bytes();
        if (cache_bytes > 0) {
            kv_cache.emplace(cache_bytes);
        }
    }
    if (runner != nullptr && runner->has_embedding_weights()) {
        const auto &  weights = runner->embedding_weights();
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Success, "Metal tensor ready:") << ' '
                  << ModelRunner::EMBEDDING_WEIGHT_NAME << " (" << weights.byte_size() << " bytes, "
                  << model::safetensors_dtype_name(weights.dtype()) << ")\n";
    }
    std::cout << "Engine ready " << engine.engine_endpoint_.bound_address() << '\n' << std::flush;
    engine.engine_endpoint_.serve(FIXED_REPLY, runner, false, kv_cache ? &*kv_cache : nullptr, decode_cache_token);
}

}  // namespace duckinfer
