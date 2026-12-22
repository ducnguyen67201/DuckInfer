#include "engine.hpp"

#include "../protocol/messages.hpp"
#include "../terminal_color.hpp"
#include "../transport/ipc_address.hpp"
#include "backend/execution_backend.hpp"
#include "cli/kv_cache_log.hpp"
#include "engine/execution/model_runner.hpp"
#include "engine/execution/step.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/media_job_manager.hpp"
#include "engine/media/media_runtime.hpp"
#include "engine/scheduling/scheduler.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/safetensors.hpp"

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
#include <vector>
#include <zmq.hpp>
#include <zmq_addon.hpp>

namespace duckinfer {
namespace {

using terminal_color::Palette;
using terminal_color::Style;

constexpr int              REPLY_SEND_TIMEOUT_MS        = 500;
constexpr std::string_view FIXED_REPLY                  = "DuckInfer engine reply";
constexpr std::size_t      BYTES_PER_MIB                = std::size_t{ 1024 } * 1024;
constexpr std::size_t      DEFAULT_KV_CACHE_MIB         = 64;
constexpr std::size_t      DEFAULT_PREFILL_CHUNK_TOKENS = 128;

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

    return ReceivedRequest{ routing_identity.to_string(),
                            protocol::decode_request(request_frame.to_string_view()) };
}

bool send_message(
    zmq::socket_t &     socket,
    std::string_view    routing_identity,
    const std::string & payload,
    zmq::send_flags     flags
) {
    const std::array frames{ zmq::buffer(routing_identity.data(), routing_identity.size()),
                             zmq::buffer(payload) };
    return zmq::send_multipart(socket, frames, flags).has_value();
}

std::size_t kv_prefix_cache_bytes() {
    const auto * setting = std::getenv("DUCKINFER_KV_PREFIX_CACHE_MIB");
    if (setting == nullptr) {
        return DEFAULT_KV_CACHE_MIB * BYTES_PER_MIB;
    }
    std::size_t        size_mib = 0;
    const auto * const end      = setting + std::strlen(setting);
    const auto [next, error]    = std::from_chars(setting, end, size_mib);
    if (error != std::errc{} || next != end ||
        size_mib > std::numeric_limits<std::size_t>::max() / BYTES_PER_MIB) {
        throw std::invalid_argument(
            "DUCKINFER_KV_PREFIX_CACHE_MIB must be a nonnegative cache budget in MiB"
        );
    }
    return size_mib * BYTES_PER_MIB;
}

std::size_t cpu_prefill_chunk_tokens() {
    const auto * setting = std::getenv("DUCKINFER_PREFILL_CHUNK_TOKENS");
    if (setting == nullptr) {
        return DEFAULT_PREFILL_CHUNK_TOKENS;
    }
    std::size_t  tokens      = 0;
    const auto * end         = setting + std::strlen(setting);
    const auto [next, error] = std::from_chars(setting, end, tokens);
    if (error != std::errc{} || next != end) {
        throw std::invalid_argument("DUCKINFER_PREFILL_CHUNK_TOKENS must be a nonnegative integer");
    }
    return tokens;
}

class GenerationManager {
  public:
    GenerationManager(
        zmq::socket_t &     socket,
        const ModelRunner * model_runner,
        KVCacheLogging      cache_logging,
        std::size_t         prefill_chunk_tokens
    );

    void admit(std::string routing_identity, protocol::Generate request);
    void fail_unavailable();
    void cancel(std::string_view routing_identity, const protocol::EngineRequestId & request_id);
    std::optional<StepResult> advance();
    void                      publish(const StepResult & result);

    bool has_active_requests() const { return !scheduler_.empty(); }

  private:
    struct ActiveGeneration {
        std::string                            routing_identity;
        protocol::Generate                     request;
        std::optional<ModelRunner::Generation> generation;
        std::optional<double>                  prefix_hit_pct;
        std::uint32_t                          sequence = 0;
    };

    using Slot         = Scheduler::Slot;
    using RequestState = Scheduler::RequestState;

    std::optional<Slot>
    find(std::string_view routing_identity, const protocol::EngineRequestId & request_id) const;
    bool                      send_event(std::string_view routing_identity, const auto & event);
    bool                      try_prepare_prefill(Slot slot);
    StepResult                execute_turn(const Scheduler::Turn & turn);
    void                      fail_generation(Slot slot, bool invalid_request, std::string message);
    ActiveGeneration &        request_at(Slot slot);
    ModelRunner::Generation & running_at(Slot slot);
    void                      retire(Slot slot, RequestState outcome);
    void                      publish_step(Slot slot, GenerationStep step);

    zmq::socket_t &     socket_;
    const ModelRunner * model_runner_;
    cli::KVCacheLog     cache_log_;
    Scheduler           scheduler_;

    std::array<std::optional<ActiveGeneration>, protocol::MAX_ACTIVE_GENERATIONS> requests_;
};

GenerationManager::GenerationManager(
    zmq::socket_t &     socket,
    const ModelRunner * model_runner,
    KVCacheLogging      cache_logging,
    std::size_t         prefill_chunk_tokens
) :
    socket_(socket),
    model_runner_(model_runner),
    cache_log_(model_runner, cache_logging),
    scheduler_(
        model_runner != nullptr && model_runner->supports_decode_batch() ?
            Scheduler::Mode::BatchedDecode :
            Scheduler::Mode::RoundRobin,
        prefill_chunk_tokens
    ) {}

bool GenerationManager::send_event(std::string_view routing_identity, const auto & event) {
    try {
        if (send_message(
                socket_,
                routing_identity,
                protocol::encode(event),
                zmq::send_flags::dontwait
            )) {
            return true;
        }
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Warning, "Could not queue the IPC generation reply")
                  << '\n';
    } catch (const zmq::error_t & error) {
        if (error.num() != EHOSTUNREACH) {
            throw;
        }
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(
                         Style::Warning,
                         "IPC client disconnected before receiving its reply"
                     )
                  << '\n';
    }
    return false;
}

bool GenerationManager::try_prepare_prefill(Slot slot) {
    auto & active     = request_at(slot);
    auto & request    = active.request;
    // The scheduler retries a blocked prompt after a running request makes progress.
    active.generation = model_runner_->try_prepare_generation(
        request.token_ids,
        request.max_new_tokens,
        request.sampling,
        cache_log_.prefill_handler(request.request_id.value(), active.prefix_hit_pct)
    );
    if (!active.generation) {
        return false;
    }
    scheduler_.start_prefill(slot);
    return true;
}

void GenerationManager::fail_generation(Slot slot, bool invalid_request, std::string message) {
    const auto & active     = request_at(slot);
    const auto & request_id = active.request.request_id;
    send_event(
        active.routing_identity,
        protocol::GenerationFailure{ request_id, invalid_request, std::move(message) }
    );
    retire(slot, RequestState::Failed);
}

GenerationManager::ActiveGeneration & GenerationManager::request_at(Slot slot) {
    auto & request = requests_.at(slot);
    if (!request) {
        throw std::logic_error("Scheduler selected a retired request");
    }
    return *request;
}

ModelRunner::Generation & GenerationManager::running_at(Slot slot) {
    auto & generation = request_at(slot).generation;
    if (!generation) {
        throw std::logic_error("Scheduler selected a request before prefill");
    }
    return *generation;
}

void GenerationManager::retire(Slot slot, RequestState outcome) {
    auto & active = request_at(slot);
    if (!scheduler_.retire(slot, outcome)) {
        throw std::logic_error("Invalid request retirement");
    }
    const auto & id = active.request.request_id.value();
    if (outcome == RequestState::Finished) {
        cli::log_chat_event("completed", id);
        // Release this request's KV before sampling the memory still in use.
        active.generation.reset();
        cache_log_.completed(id, active.prefix_hit_pct);
    } else if (outcome == RequestState::Cancelled) {
        cli::log_chat_event("cancelled", id);
    } else {
        cli::log_chat_event("failed", id);
    }
    requests_[slot].reset();
}

void GenerationManager::publish_step(Slot slot, GenerationStep step) {
    auto &       active  = request_at(slot);
    const auto & request = active.request;
    if (request.stream && !step.reached_eos) {
        const protocol::GeneratedToken token{ request.request_id,
                                              ++active.sequence,
                                              step.token_id };
        if (!send_event(active.routing_identity, token)) {
            retire(slot, RequestState::Failed);
            return;
        }
    }
    if (!step.finished) {
        cache_log_.progress(request.request_id.value(), "decode");
        scheduler_.keep_running(slot);
        return;
    }

    const protocol::Generated result{
        request.request_id,
        std::move(running_at(slot)).take_tokens(),
        step.reached_eos,
    };
    const bool sent = send_event(active.routing_identity, result);
    retire(slot, sent ? RequestState::Finished : RequestState::Failed);
}

void GenerationManager::publish(const StepResult & result) {
    for (const auto & row : result.rows) {
        // A cancellation can arrive while the worker is running. Never publish to a reused slot.
        if (!scheduler_.is_current(row.request)) {
            continue;
        }
        const auto slot = row.request.slot;
        try {
            if (const auto * error = std::get_if<std::exception_ptr>(&row.outcome)) {
                std::rethrow_exception(*error);
            }
            const auto step = running_at(slot).commit(row);
            if (!step) {
                // More prompt remains. Keep the request at the queue head and poll again.
                continue;
            }
            if (scheduler_.state(slot) == RequestState::Prefilling) {
                cache_log_.progress(request_at(slot).request.request_id.value(), "prefilled");
            }
            publish_step(slot, *step);
        } catch (const zmq::error_t &) {
            throw;
        } catch (const std::exception & error) {
            const Palette diagnostics(stderr);
            std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' '
                      << error.what() << '\n';
            fail_generation(slot, false, "Model generation failed");
        }
    }
}

std::optional<GenerationManager::Slot> GenerationManager::find(
    std::string_view                  routing_identity,
    const protocol::EngineRequestId & request_id
) const {
    for (Slot slot = 0; slot < requests_.size(); ++slot) {
        const auto & active = requests_[slot];
        if (active && active->routing_identity == routing_identity &&
            active->request.request_id == request_id) {
            return slot;
        }
    }
    return std::nullopt;
}

void GenerationManager::admit(std::string routing_identity, protocol::Generate request) {
    if (find(routing_identity, request.request_id)) {
        std::fputs("WARNING: Ignoring duplicate active generation request\n", stderr);
        return;
    }
    if (model_runner_ == nullptr) {
        send_event(
            routing_identity,
            protocol::GenerationFailure{ request.request_id,
                                         false,
                                         "The engine has no loaded model" }
        );
        return;
    }
    const auto slot = scheduler_.submit();
    if (!slot) {
        send_event(
            routing_identity,
            protocol::GenerationFailure{ request.request_id,
                                         false,
                                         "The engine generation slots are full" }
        );
        return;
    }
    const auto & active =
        requests_[*slot]
            .emplace(std::move(routing_identity), std::move(request), std::nullopt, std::nullopt);
    const auto & request_id = active.request.request_id.value();
    cli::log_chat_event("admitted", request_id);
    cache_log_.progress(request_id, "admitted");
}

void GenerationManager::fail_unavailable() {
    for (Slot slot = 0; slot < requests_.size(); ++slot) {
        if (requests_[slot]) {
            fail_generation(slot, false, "The shared device is unavailable");
        }
    }
}

void GenerationManager::cancel(
    std::string_view                  routing_identity,
    const protocol::EngineRequestId & request_id
) {
    if (const auto slot = find(routing_identity, request_id)) {
        retire(*slot, RequestState::Cancelled);
    }
}

StepResult GenerationManager::execute_turn(const Scheduler::Turn & turn) {
    StepPlan                   plan{ scheduler_.begin_step(), {} };
    ModelRunner::LocalExecutor worker(*model_runner_, plan.id);
    plan.rows.reserve(turn.slot_ids().size());
    for (const auto slot : turn.slot_ids()) {
        plan.rows.push_back(worker.prepare(
            scheduler_.request_key(slot),
            running_at(slot),
            turn.prefill_chunk_tokens()
        ));
    }
    auto result = worker.execute(plan);
    if (!scheduler_.accept(plan, result)) {
        // This synchronous worker cannot deliver a replacement completion.
        throw std::logic_error("Worker returned a mismatched step");
    }
    if (plan.rows.size() > 1 && cache_log_.verbose()) {
        cli::log_decode_batch(turn.slot_ids(), [this](Slot slot) -> std::string_view {
            return request_at(slot).request.request_id.value();
        });
    }
    return result;
}

std::optional<StepResult> GenerationManager::advance() {
    auto turn = scheduler_.next();
    if (turn.slot_ids().empty()) {
        return std::nullopt;
    }

    try {
        const auto first = turn.slot_ids().front();
        // Resumed chunks retain the original prompt, sampler and KV lease.
        if (scheduler_.state(first) == RequestState::Waiting && !try_prepare_prefill(first)) {
            turn = scheduler_.blocked();
            if (turn.slot_ids().empty()) {
                // No other CPU request can return credits. CUDA can retry on a later poll.
                if (model_runner_->supports_decode_batch()) {
                    fail_generation(first, false, "No CPU working KV capacity available");
                }
                return std::nullopt;
            }
        }
        return execute_turn(turn);
    } catch (const zmq::error_t &) {
        throw;
    } catch (const std::exception & error) {
        // Worker destruction rolls back tentative pages before any lease is retired.
        const bool invalid =
            turn.prefill() && (dynamic_cast<const std::invalid_argument *>(&error) != nullptr ||
                               dynamic_cast<const std::out_of_range *>(&error) != nullptr);
        if (!invalid) {
            const Palette diagnostics(stderr);
            std::cerr << diagnostics.apply(Style::Error, "Model generation failed:") << ' '
                      << error.what() << '\n';
        }
        for (const auto slot : turn.slot_ids()) {
            fail_generation(slot, invalid, invalid ? error.what() : "Model generation failed");
        }
    }
    return std::nullopt;
}

// One dispatcher borrows the services for the lifetime of the engine loop.
class RequestDispatcher {
  public:
    RequestDispatcher(
        zmq::socket_t &       socket,
        GenerationManager &   generations,
        media::MediaRuntime * runtime,
        std::string_view      response_text,
        bool                  print_submit
    ) :
        socket_(socket),
        generations_(generations),
        runtime_(runtime),
        response_text_(response_text),
        print_submit_(print_submit) {}

    void dispatch(ReceivedRequest && incoming) const {
        std::visit(
            [&](auto & command) {
                handle(incoming.routing_identity, std::move(command));
            },
            incoming.request
        );
    }

  private:
    void handle(std::string & route, protocol::Generate && command) const {
        generations_.admit(std::move(route), std::move(command));
    }

    void handle(std::string_view route, const protocol::CancelGeneration & command) const {
        generations_.cancel(route, command.request_id);
    }

    void handle(std::string_view route, const protocol::Submit & submit) const {
        if (print_submit_) {
            std::cout << "Submit " << protocol::encode(submit) << '\n' << std::flush;
        }
        const auto flags = runtime_ != nullptr || generations_.has_active_requests() ?
                               zmq::send_flags::dontwait :
                               zmq::send_flags::none;

        const protocol::Delta    delta{ submit.request_id, 1, std::string(response_text_) };
        const protocol::Finished finished{ submit.request_id, delta.seq };
        if (!send_message(socket_, route, protocol::encode(delta), flags) ||
            !send_message(socket_, route, protocol::encode(finished), flags)) {
            const Palette diagnostics(stderr);
            std::cerr << diagnostics.apply(Style::Warning, "Timed out sending the IPC reply")
                      << '\n';
        }
    }

    void handle(std::string_view route, protocol::MediaCommand command) const {
        const protocol::MediaReply reply = runtime_ != nullptr ?
                                               runtime_->dispatch(std::move(command)) :
                                               protocol::MediaFailure{
                                                   protocol::media_command_id(command),
                                                   protocol::MediaError::Unavailable,
                                               };

        // An admitted job survives a lost reply or client disconnect.
        if (!send_message(socket_, route, protocol::encode(reply), zmq::send_flags::dontwait)) {
            std::fputs("WARNING: Could not queue the IPC media reply\n", stderr);
        }
    }

    zmq::socket_t &       socket_;
    GenerationManager &   generations_;
    media::MediaRuntime * runtime_;
    std::string_view      response_text_;
    bool                  print_submit_;
};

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

void EngineEndpoint::serve(
    std::string_view    response_text,
    const ModelRunner * model_runner,
    bool                print_submit,
    KVCacheLogging      cache_logging,
    std::size_t         prefill_chunk_tokens
) {
    serve_socket(
        socket_,
        response_text,
        model_runner,
        print_submit,
        cache_logging,
        prefill_chunk_tokens
    );
}

void EngineEndpoint::serve_socket(
    zmq::socket_t &       socket,
    std::string_view      response_text,
    const ModelRunner *   model_runner,
    bool                  print_submit,
    KVCacheLogging        cache_logging,
    std::size_t           prefill_chunk_tokens,
    media::MediaRuntime * media_runtime
) {
    // A context shutdown can also end the loop by throwing ETERM.
    struct DrainOnExit {
        media::MediaRuntime * runtime;

        ~DrainOnExit() {
            if (runtime != nullptr) {
                runtime->shutdown();
            }
        }
    } drain{ media_runtime };

    const Palette     diagnostics(stderr);
    GenerationManager generations(socket, model_runner, cache_logging, prefill_chunk_tokens);
    const RequestDispatcher
        dispatcher(socket, generations, media_runtime, response_text, print_submit);

    std::optional<StepResult>       completed;
    std::optional<media::TimePoint> next_wake = media::TimePoint::min();
    while (media_runtime == nullptr || media_runtime->wait_for_work(socket, next_wake)) {
        try {
            // Read once per turn. Process a queued cancellation before publishing its result.
            const auto flags = media_runtime != nullptr || generations.has_active_requests() ?
                                   zmq::recv_flags::dontwait :
                                   zmq::recv_flags::none;
            std::optional<ReceivedRequest> incoming;
            try {
                incoming = receive_request(socket, flags);
            } catch (const std::invalid_argument & error) {
                // A malformed command cannot drop an already completed step.
                std::cerr << diagnostics.apply(Style::Error, error.what()) << '\n';
            }
            if (incoming && std::holds_alternative<protocol::CancelGeneration>(incoming->request)) {
                dispatcher.dispatch(std::move(*incoming));
                incoming.reset();
            }
            if (completed) {
                generations.publish(*completed);
                completed.reset();
            }
            if (incoming) {
                dispatcher.dispatch(std::move(*incoming));
            }
        } catch (const zmq::error_t & error) {
            if (error.num() != EHOSTUNREACH) {
                throw;
            }
            std::cerr << diagnostics.apply(
                             Style::Warning,
                             "IPC client disconnected before receiving its reply"
                         )
                      << '\n';
        }
        const bool pending = generations.has_active_requests();
        if (media_runtime != nullptr) {
            const auto demand = pending ? media::ChatDemand::Pending : media::ChatDemand::Quiet;
            const auto turn   = media_runtime->advance(demand);
            next_wake         = turn.next_wake;
            if (turn.chat_gate == media::ChatGate::Unavailable) {
                generations.fail_unavailable();
                continue;
            }
            if (turn.chat_gate == media::ChatGate::Wait) {
                continue;
            }
        }
        if (pending) {
            completed = generations.advance();
            // Publish or retry immediately. A failed turn may also have retired the last chat.
            next_wake = media::TimePoint::min();
        }
    }
}

Engine::Engine(const std::string & endpoint) : engine_endpoint_(endpoint) {}

void Engine::run(bool print_submit) {
    const Palette output(stdout);
    std::cout << output.apply(Style::Success, "Engine ready") << '\n' << std::flush;
    engine_endpoint_.serve(FIXED_REPLY, nullptr, print_submit);
}

void Engine::run_supervised(
    std::optional<LoadedModel> model,
    KVCacheLogging             cache_logging,
    model::cpu::MemoryOptions  memory
) {
    EngineEndpoint endpoint;
    auto *         runner = model ? &model->runner : nullptr;
    const auto     chunk_tokens =
        runner != nullptr && runner->uses_cpu_decoder() ? cpu_prefill_chunk_tokens() : 0;
    if (runner != nullptr) {
        const auto plan = runner->configure_kv_memory(memory, kv_prefix_cache_bytes(), true);
        if (plan) {
            cli::KVCacheLog::startup(*runner, *plan, cache_logging, chunk_tokens);
        }
    }
    if (runner != nullptr && runner->has_embedding_weights()) {
        const auto &  weights = runner->embedding_weights();
        const Palette diagnostics(stderr);
        std::cerr << diagnostics.apply(Style::Success, "Metal tensor ready:") << ' '
                  << ModelRunner::EMBEDDING_WEIGHT_NAME << " (" << weights.byte_size() << " bytes, "
                  << model::safetensors_dtype_name(weights.dtype()) << ")\n";
    }
    // The first line stays compatible with the address-only demo server.
    std::cout << "Engine ready " << endpoint.bound_address() << '\n';
    if (model) {
        std::cout << model->identity.encode() << '\n';
    }
    std::cout << std::flush;
    endpoint.serve(FIXED_REPLY, runner, false, cache_logging, chunk_tokens);
}

}  // namespace duckinfer
