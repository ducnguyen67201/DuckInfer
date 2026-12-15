#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "backend/execution_backend.hpp"
#include "cli/format_bytes.hpp"
#include "cli/progress_bar.hpp"
#include "engine/kv_cache/kv_cache_manager.hpp"
#include "model/cpu/memory_budget.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/cpu/paged_kv_cache.hpp"
#include "model/safetensors.hpp"
#include "model_runner.hpp"

#include <uv.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>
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
    std::string       routing_identity;
    protocol::Request request;
};

void discard_remaining_request_frames(zmq::socket_t & socket, zmq::message_t & request_frame) {
    while (request_frame.more()) {
        if (!socket.recv(request_frame)) {
            throw std::runtime_error("Could not finish reading an IPC request");
        }
    }
}

std::optional<ReceivedRequest> receive_request(zmq::socket_t & socket, zmq::recv_flags flags) {
    zmq::message_t routing_identity;
    if (!socket.recv(routing_identity, flags)) {
        return std::nullopt;
    }
    // ZeroMQ delivers multipart messages atomically, so the remaining frames are ready.
    zmq::message_t request_frame;
    if (!routing_identity.more() || !socket.recv(request_frame)) {
        throw std::invalid_argument("Expected a ROUTER identity and IPC request frame");
    }
    if (request_frame.more()) {
        discard_remaining_request_frames(socket, request_frame);
        throw std::invalid_argument("Expected a single IPC request frame");
    }

    return ReceivedRequest{ routing_identity.to_string(), protocol::decode_request(request_frame.to_string_view()) };
}

bool send_message(zmq::socket_t &     socket,
                  std::string_view    routing_identity,
                  const std::string & payload,
                  zmq::send_flags     flags) {
    const std::array frames{ zmq::buffer(routing_identity.data(), routing_identity.size()), zmq::buffer(payload) };
    return zmq::send_multipart(socket, frames, flags).has_value();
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

void log_chat_event(const char * event, const std::string & request_id) {
    if (is_chat_request_id(request_id)) {
        std::fprintf(stderr, "(Engine pid=%d) INFO: Chat %s request_id=%s\n", static_cast<int>(uv_os_getpid()), event,
                     request_id.c_str());
    }
}

std::string memory_size(std::optional<std::size_t> bytes) {
    return bytes ? cli::format_bytes(static_cast<double>(*bytes)) : "n/a";
}

std::string engine_rss() {
    std::size_t bytes = 0;
    return uv_resident_set_memory(&bytes) == 0 ? memory_size(bytes) : "n/a";
}

struct MemoryLog {
    const model::cpu::MemoryBudget * startup = nullptr;
    std::string_view                 request_id;
    std::string_view                 phase;
    std::string_view                 hit_pct;
};

void log_cpu_memory(const model::cpu::KVPageUsage & pool, const KVCacheManager * cache, MemoryLog event) {
    const auto rss       = engine_rss();
    const auto active    = memory_size(pool.leased_pages * pool.page_bytes);
    const auto allocated = memory_size(pool.allocated_pages * pool.page_bytes);
    const auto capacity  = memory_size(pool.max_pages * pool.page_bytes);
    const auto prefix    = cache != nullptr ? std::optional(cache->memory_usage()) : std::nullopt;
    const auto prefix_size =
        prefix ? memory_size(prefix->resident_bytes) + "/" + memory_size(prefix->budget_bytes) : "disabled";
    const auto * plan        = event.startup;
    const auto   working_bar = cli::ProgressBar::format_usage(pool.leased_pages, pool.max_pages);

    std::ostringstream line;
    line << "(Engine pid=" << uv_os_getpid() << ") INFO: ";
    if (terminal_color::is_terminal(stderr)) {
        const Palette palette(stderr);
        line << palette.apply(Style::Accent, "Engine RAM " + rss);
        if (plan != nullptr) {
            line << "  startup  " << memory_size(plan->available_bytes) << " available  "
                 << memory_size(plan->inference_bytes) << " budget";
        } else {
            line << "  " << event.request_id << ' ' << (event.phase.empty() ? "completed" : event.phase);
        }
        line << "\n  " << palette.apply(Style::Success, "Working KV   " + working_bar) << "  " << active << '/'
             << capacity << "  " << pool.leased_pages << '/' << pool.max_pages << " pages";
        if (plan != nullptr) {
            line << "  " << plan->binding << " limit";
        } else if (event.phase.empty()) {
            line << "  " << allocated << " allocated";
        } else {
            line << "  " << pool.credited_pages << " reserved";
        }
        line << "\n  ";
        if (prefix) {
            const auto prefix_bar = cli::ProgressBar::format_usage(prefix->resident_bytes, prefix->budget_bytes);
            line << palette.apply(Style::Secondary, "Prefix cache " + prefix_bar) << "  " << prefix_size;
            if (!event.hit_pct.empty() && event.hit_pct != "n/a") {
                line << "  " << event.hit_pct << "% prompt reused";
            }
        } else {
            line << palette.apply(Style::Secondary, "Prefix cache") << "  disabled";
        }
    } else {
        // Keep redirected records on one line with stable field names.
        if (plan != nullptr) {
            line << "CPU RAM startup engine_rss=" << rss << " available=" << memory_size(plan->available_bytes)
                 << " inference_budget=" << memory_size(plan->inference_bytes) << " working_kv=" << allocated << '/'
                 << capacity << " max_pages=" << pool.max_pages << " binding=" << plan->binding;
        } else if (event.phase.empty()) {
            line << "CPU RAM request_id=" << event.request_id << " engine_rss=" << rss << " working_kv=" << allocated
                 << '/' << capacity << " working_in_use=" << active;
        } else {
            line << "CPU KV request_id=" << event.request_id << " phase=" << event.phase << " engine_rss=" << rss
                 << " working_in_use=" << active << " pages=" << pool.leased_pages << '/' << pool.max_pages << ' '
                 << working_bar << " reserved_pages=" << pool.credited_pages;
        }
        line << " prefix_kv=" << prefix_size;
        if (!event.hit_pct.empty()) {
            line << " hit_pct=" << event.hit_pct;
        }
    }
    line << '\n';
    std::cerr << line.str();
}

void log_prefix_cache(const std::string &   request_id,
                      std::size_t           prompt_token_count,
                      std::size_t           reused_tokens,
                      std::optional<double> hit_pct) {
    const auto pid = static_cast<int>(uv_os_getpid());
    if (!hit_pct) {
        std::fprintf(stderr,
                     "(Engine pid=%d) INFO: KV prefix cache request_id=%s status=disabled prompt_tokens=%zu "
                     "cached_prompt_tokens=0 hit_pct=n/a\n",
                     pid, request_id.c_str(), prompt_token_count);
        return;
    }
    std::fprintf(stderr,
                 "(Engine pid=%d) INFO: KV prefix cache request_id=%s status=%s prompt_tokens=%zu "
                 "cached_prompt_tokens=%zu hit_pct=%.1f\n",
                 pid, request_id.c_str(), reused_tokens > 0 ? "hit" : "miss", prompt_token_count, reused_tokens,
                 *hit_pct);
}

class GenerationManager {
  public:
    GenerationManager(zmq::socket_t &     socket,
                      const ModelRunner * model_runner,
                      KVCacheManager *    kv_cache,
                      KVCacheLogging      cache_logging);

    void admit(std::string routing_identity, protocol::Generate request);
    void cancel(std::string_view routing_identity, const protocol::EngineRequestId & request_id);
    void advance();

    bool has_active_requests() const { return !active_.empty(); }

  private:
    struct ActiveGeneration {
        std::string                            routing_identity;
        protocol::Generate                     request;
        std::optional<ModelRunner::Generation> generation;
        std::optional<double>                  prefix_hit_pct;
        std::uint32_t                          sequence = 0;
    };

    using ActiveIterator = std::list<ActiveGeneration>::iterator;
    using Clock          = std::chrono::steady_clock;

    ActiveIterator          find(std::string_view routing_identity, const protocol::EngineRequestId & request_id);
    bool                    send_event(std::string_view routing_identity, const auto & event);
    ModelRunner::Generation prefill(ActiveGeneration & active) const;
    void                    log_kv_progress(const std::string & request_id, std::string_view phase);
    void                    log_cache_memory(const ActiveGeneration & active) const;
    void                    fail_generation(const ActiveGeneration & active, bool invalid_request, std::string message);
    void publish_step(ActiveIterator entry, ModelRunner::Generation & generation, ModelRunner::GenerationStep step);
    bool advance_one(ActiveIterator generation);
    void advance_ready();
    void log_decode_batch(std::span<const ActiveIterator> batch) const;

    zmq::socket_t &             socket_;
    const ModelRunner *         model_runner_;
    KVCacheManager *            kv_cache_;
    KVCacheLogging              cache_logging_;
    std::list<ActiveGeneration> active_;
    bool                        prefill_next_ = true;

    std::optional<Clock::time_point> next_kv_update_;
    std::size_t                      last_leased_pages_ = 0;
};

GenerationManager::GenerationManager(zmq::socket_t &     socket,
                                     const ModelRunner * model_runner,
                                     KVCacheManager *    kv_cache,
                                     KVCacheLogging      cache_logging) :
    socket_(socket),
    model_runner_(model_runner),
    kv_cache_(kv_cache),
    cache_logging_(cache_logging) {}

bool GenerationManager::send_event(std::string_view routing_identity, const auto & event) {
    try {
        if (send_message(socket_, routing_identity, protocol::encode(event), zmq::send_flags::dontwait)) {
            return true;
        }
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Could not queue the IPC generation reply") << '\n';
    } catch (const zmq::error_t & error) {
        if (error.num() != EHOSTUNREACH) {
            throw;
        }
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "IPC client disconnected before receiving its reply") << '\n';
    }
    return false;
}

void GenerationManager::log_kv_progress(const std::string & request_id, std::string_view phase) {
    if (cache_logging_ == KVCacheLogging::Off || !is_chat_request_id(request_id)) {
        return;
    }
    const auto pool = model_runner_->cpu_kv_usage();
    if (!pool) {
        return;
    }
    // All chats share the pool and stderr. Throttle decode across the batch and write complete lines.
    next_kv_update_ = Clock::now() + std::chrono::seconds(2);
    if (phase == "decode" && pool->leased_pages == last_leased_pages_) {
        return;
    }
    last_leased_pages_ = pool->leased_pages;
    log_cpu_memory(*pool, kv_cache_, { .request_id = request_id, .phase = phase });
}

void GenerationManager::log_cache_memory(const ActiveGeneration & active) const {
    const auto & request_id = active.request.request_id.value();
    if (cache_logging_ == KVCacheLogging::Off || !is_chat_request_id(request_id)) {
        return;
    }
    std::array<char, 16> hit_pct_buffer{};
    const char *         hit_pct = "n/a";
    if (active.prefix_hit_pct) {
        std::snprintf(hit_pct_buffer.data(), hit_pct_buffer.size(), "%.1f", *active.prefix_hit_pct);
        hit_pct = hit_pct_buffer.data();
    }
    if (const auto pool = model_runner_->cpu_kv_usage()) {
        log_cpu_memory(*pool, kv_cache_, { .request_id = request_id, .hit_pct = hit_pct });
        if (cache_logging_ != KVCacheLogging::Verbose) {
            return;
        }
    }
    if (kv_cache_ == nullptr) {
        return;
    }
    const auto usage = kv_cache_->memory_usage();
    std::fprintf(stderr,
                 "(Engine pid=%d) INFO: KV cache memory request_id=%s resident_blocks=%zu resident_bytes=%zu "
                 "budget_bytes=%zu block_tokens=%zu hit_pct=%s\n",
                 static_cast<int>(uv_os_getpid()), request_id.c_str(), usage.resident_blocks, usage.resident_bytes,
                 usage.budget_bytes, KVCacheManager::BLOCK_TOKENS, hit_pct);
}

ModelRunner::Generation GenerationManager::prefill(ActiveGeneration & active) const {
    auto &                      request    = active.request;
    const auto &                request_id = request.request_id.value();
    ModelRunner::PrefillHandler on_prefill;
    if (cache_logging_ != KVCacheLogging::Off && is_chat_request_id(request_id)) {
        on_prefill = [this, &active, &request_id](std::size_t                prompt_token_count,
                                                  std::optional<std::size_t> reused_tokens) {
            if (reused_tokens) {
                active.prefix_hit_pct =
                    100.0 * static_cast<double>(*reused_tokens) / static_cast<double>(prompt_token_count);
            }
            if (cache_logging_ == KVCacheLogging::Verbose) {
                log_prefix_cache(request_id, prompt_token_count, reused_tokens.value_or(0), active.prefix_hit_pct);
            }
        };
    }
    // Keep the prompt intact if an atomic credit claim loses a race and prefill must wait.
    auto state = model_runner_->start_generation(request.token_ids, request.max_new_tokens, request.sampling,
                                                 on_prefill, kv_cache_);
    std::vector<std::uint32_t>().swap(request.token_ids);
    return state;
}

void GenerationManager::fail_generation(const ActiveGeneration & active, bool invalid_request, std::string message) {
    const auto & request_id = active.request.request_id;
    log_chat_event("failed", request_id.value());
    send_event(active.routing_identity, protocol::GenerationFailure{ request_id, invalid_request, std::move(message) });
}

void GenerationManager::publish_step(ActiveIterator              entry,
                                     ModelRunner::Generation &   generation,
                                     ModelRunner::GenerationStep step) {
    const auto & active  = *entry;
    const auto & request = active.request;
    if (request.stream && !step.reached_eos) {
        const protocol::GeneratedToken token{ request.request_id, ++entry->sequence, step.token_id };
        if (!send_event(active.routing_identity, token)) {
            active_.erase(entry);
            return;
        }
    }
    if (!step.finished) {
        if (next_kv_update_ && Clock::now() >= *next_kv_update_) {
            log_kv_progress(request.request_id.value(), "decode");
        }
        active_.splice(active_.end(), active_, entry);
        return;
    }

    log_chat_event("completed", request.request_id.value());
    const protocol::Generated result{
        request.request_id,
        std::move(generation).take_tokens(),
        step.reached_eos,
    };
    // Sample after retirement so in-use pages belong only to other active requests.
    entry->generation.reset();
    log_cache_memory(active);
    send_event(active.routing_identity, result);
    active_.erase(entry);
}

bool GenerationManager::advance_one(ActiveIterator generation) {
    auto & active = *generation;
    try {
        if (!active.generation) {
            if (!model_runner_->can_start_generation(active.request.token_ids.size(), active.request.max_new_tokens)) {
                return false;
            }
            active.generation.emplace(prefill(active));
            log_kv_progress(active.request.request_id.value(), "prefilled");
        }
        auto & state = *active.generation;
        publish_step(generation, state, state.advance());
        return true;
    } catch (const model::cpu::KVCapacityBusy &) {
        // Another request acquired the credits after the advisory capacity check.
        return false;
    } catch (const std::invalid_argument & error) {
        fail_generation(active, true, error.what());
    } catch (const std::out_of_range & error) {
        fail_generation(active, true, error.what());
    } catch (const zmq::error_t &) {
        throw;
    } catch (const std::exception & error) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' ' << error.what() << '\n';
        fail_generation(active, false, "Model generation failed");
    }
    active_.erase(generation);
    return true;
}

void GenerationManager::log_decode_batch(std::span<const ActiveIterator> batch) const {
    if (cache_logging_ != KVCacheLogging::Verbose) {
        return;
    }
    std::string request_ids;
    for (const auto generation : batch) {
        const auto & request_id = generation->request.request_id.value();
        if (is_chat_request_id(request_id)) {
            if (!request_ids.empty()) {
                request_ids += ',';
            }
            request_ids += request_id;
        }
    }
    if (!request_ids.empty()) {
        std::fprintf(stderr, "(Engine pid=%d) INFO: CPU decode batch size=%zu request_ids=%s\n",
                     static_cast<int>(uv_os_getpid()), batch.size(), request_ids.c_str());
    }
}

void GenerationManager::advance_ready() {
    std::array<ActiveIterator, protocol::MAX_ACTIVE_GENERATIONS>            selected;
    std::array<ModelRunner::Generation *, protocol::MAX_ACTIVE_GENERATIONS> rows;
    std::size_t                                                             count = 0;
    for (auto generation = active_.begin(); generation != active_.end(); ++generation) {
        if (generation->generation) {
            selected[count] = generation;
            rows[count]     = &*generation->generation;
            ++count;
        }
    }
    if (count == 1) {
        advance_one(selected.front());
        return;
    }

    const auto                                  batch = std::span(selected).first(count);
    std::vector<ModelRunner::DecodeBatchResult> results;
    try {
        results = model_runner_->advance_decode_batch(std::span(rows).first(count));
    } catch (const std::exception & error) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Error, "CPU decode batch failed:") << ' ' << error.what() << '\n';
        for (const auto generation : batch) {
            fail_generation(*generation, false, "Model generation failed");
            active_.erase(generation);
        }
        return;
    }
    log_decode_batch(batch);
    for (std::size_t row = 0; row < batch.size(); ++row) {
        const auto generation = batch[row];
        try {
            if (const auto * error = std::get_if<std::exception_ptr>(&results[row])) {
                std::rethrow_exception(*error);
            }
            publish_step(generation, *rows[row], std::get<ModelRunner::GenerationStep>(results[row]));
        } catch (const zmq::error_t &) {
            throw;
        } catch (const std::exception & error) {
            const Palette diagnostics(stderr);
            std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' ' << error.what() << '\n';
            fail_generation(*generation, false, "Model generation failed");
            active_.erase(generation);
        }
    }
}

GenerationManager::ActiveIterator GenerationManager::find(std::string_view                  routing_identity,
                                                          const protocol::EngineRequestId & request_id) {
    return std::ranges::find_if(active_, [&](const ActiveGeneration & generation) {
        return generation.routing_identity == routing_identity && generation.request.request_id == request_id;
    });
}

void GenerationManager::admit(std::string routing_identity, protocol::Generate request) {
    if (find(routing_identity, request.request_id) != active_.end()) {
        std::fputs("WARNING: Ignoring duplicate active generation request\n", stderr);
        return;
    }
    if (model_runner_ == nullptr) {
        send_event(routing_identity,
                   protocol::GenerationFailure{ request.request_id, false, "The engine has no loaded model" });
        return;
    }
    if (active_.size() == protocol::MAX_ACTIVE_GENERATIONS) {
        send_event(routing_identity,
                   protocol::GenerationFailure{ request.request_id, false, "The engine generation slots are full" });
        return;
    }
    active_.push_back({ std::move(routing_identity), std::move(request), std::nullopt, std::nullopt });
    const auto & request_id = active_.back().request.request_id.value();
    log_chat_event("admitted", request_id);
    log_kv_progress(request_id, "admitted");
}

void GenerationManager::cancel(std::string_view routing_identity, const protocol::EngineRequestId & request_id) {
    const auto generation = find(routing_identity, request_id);
    if (generation == active_.end()) {
        return;
    }
    active_.erase(generation);
    log_chat_event("cancelled", request_id.value());
}

void GenerationManager::advance() {
    if (active_.empty()) {
        return;
    }
    if (!model_runner_->supports_decode_batch()) {
        if (!advance_one(active_.begin())) {
            const auto ready = std::ranges::find_if(active_, [](const ActiveGeneration & active) {
                return active.generation.has_value();
            });
            if (ready != active_.end()) {
                advance_one(ready);
            }
        }
        return;
    }

    const auto pending      = std::ranges::find_if(active_, [](const ActiveGeneration & active) {
        return !active.generation;
    });
    const bool decode_ready = std::ranges::any_of(active_, [](const ActiveGeneration & active) {
        return active.generation.has_value();
    });
    // Give both whole-prompt prefill and ongoing decodes a turn while both are ready.
    if (pending != active_.end() && (prefill_next_ || !decode_ready)) {
        prefill_next_ = false;
        if (advance_one(pending)) {
            return;
        }
        if (!decode_ready) {
            // There is no active owner that could release capacity. Do not poll forever.
            fail_generation(*pending, false, "No CPU working KV capacity available");
            active_.erase(pending);
            return;
        }
        // A busy prefill yields this turn to requests that can release their credits.
    }

    prefill_next_ = true;
    advance_ready();
}

void reply_to_submit(zmq::socket_t &          socket,
                     std::string_view         routing_identity,
                     const protocol::Submit & submit,
                     std::string_view         response_text,
                     bool                     print_submit,
                     zmq::send_flags          flags) {
    if (print_submit) {
        std::cout << "Submit " << protocol::encode(submit) << '\n' << std::flush;
    }
    const protocol::Delta    delta{ submit.request_id, 1, std::string(response_text) };
    const protocol::Finished finished{ submit.request_id, delta.seq };
    if (!send_message(socket, routing_identity, protocol::encode(delta), flags) ||
        !send_message(socket, routing_identity, protocol::encode(finished), flags)) {
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the IPC reply") << '\n';
    }
}

void dispatch_request(zmq::socket_t &     socket,
                      GenerationManager & generations,
                      ReceivedRequest &   incoming,
                      std::string_view    response_text,
                      bool                print_submit) {
    if (auto * request = std::get_if<protocol::Generate>(&incoming.request)) {
        generations.admit(std::move(incoming.routing_identity), std::move(*request));
    } else if (const auto * cancel = std::get_if<protocol::CancelGeneration>(&incoming.request)) {
        generations.cancel(incoming.routing_identity, cancel->request_id);
    } else {
        const auto reply_flags = generations.has_active_requests() ? zmq::send_flags::dontwait : zmq::send_flags::none;
        // clang-format off
        reply_to_submit(
            socket,
            incoming.routing_identity,
            std::get<protocol::Submit>(incoming.request),
            response_text,
            print_submit,
            reply_flags
        );
        // clang-format on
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

void EngineEndpoint::serve(std::string_view    response_text,
                           const ModelRunner * model_runner,
                           bool                print_submit,
                           KVCacheManager *    kv_cache,
                           KVCacheLogging      cache_logging) {
    const Palette     diagnostics(stderr);
    GenerationManager generations(socket_, model_runner, kv_cache, cache_logging);
    for (;;) {
        try {
            // Read at most one command per model turn. Only block when no generation can advance.
            const auto flags = generations.has_active_requests() ? zmq::recv_flags::dontwait : zmq::recv_flags::none;
            if (auto incoming = receive_request(socket_, flags)) {
                dispatch_request(socket_, generations, *incoming, response_text, print_submit);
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

        generations.advance();
    }
}

Engine::Engine(const std::string & endpoint) : engine_endpoint_(endpoint) {}

Engine::Engine(std::optional<ModelRunner> model_runner) : model_runner_(std::move(model_runner)) {}

void Engine::run(bool print_submit) {
    const Palette output(stdout);
    std::cout << output.apply(Style::Success, "Engine ready") << '\n' << std::flush;
    engine_endpoint_.serve(FIXED_REPLY, nullptr, print_submit);
}

void Engine::run_supervised(std::optional<ModelRunner> model_runner,
                            KVCacheLogging             cache_logging,
                            model::cpu::MemoryOptions  memory) {
    Engine                        engine(std::move(model_runner));
    auto *                        runner = engine.model_runner_ ? &*engine.model_runner_ : nullptr;
    std::optional<KVCacheManager> kv_cache;
    if (runner != nullptr) {
        const auto cache_bytes = kv_prefix_cache_bytes();
        const auto plan        = runner->configure_cpu_memory(memory, cache_bytes, true);
        if (cache_bytes > 0) {
            kv_cache.emplace(cache_bytes);
        }
        if (const auto pool = runner->cpu_kv_usage(); plan && pool) {
            log_cpu_memory(*pool, kv_cache ? &*kv_cache : nullptr, { .startup = &*plan });
            if (cache_logging == KVCacheLogging::Verbose || !plan->complete) {
                std::cerr << plan->diagnostics << '\n';
            }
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
    engine.engine_endpoint_.serve(FIXED_REPLY, runner, false, kv_cache ? &*kv_cache : nullptr, cache_logging);
}

}  // namespace duckinfer
