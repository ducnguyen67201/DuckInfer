#ifndef DUCKINFER_GATEWAY_ENGINE_WORKER_HPP
#define DUCKINFER_GATEWAY_ENGINE_WORKER_HPP

#include "../protocol/messages.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace duckinfer {

class EngineClient;

// One worker thread owns the engine client, relays queued requests and invokes result callbacks.
class EngineWorker {
  public:
    using EventHandler      = std::function<void(protocol::Event)>;
    using ErrorHandler      = std::function<void(protocol::EngineRequestId, std::string)>;
    using GenerationHandler = std::function<void(protocol::GenerationResult)>;
    using TokenHandler      = std::function<void(std::uint32_t)>;

    EngineWorker(std::string endpoint, EventHandler on_event, ErrorHandler on_error);
    ~EngineWorker();

    // Both enqueue calls return false if the queue is full or the worker is stopping.
    bool enqueue_request(protocol::Submit request);
    // Generation callbacks run on the worker thread. The gateway posts replies to its I/O thread.
    bool enqueue_generation(
        protocol::Generate                      request,
        GenerationHandler                       deliver,
        TokenHandler                            on_token  = {},
        std::shared_ptr<const std::atomic_bool> cancelled = {}
    );
    // Drop queued WebSocket submissions on disconnect. Chat streams use the shared cancel flag.
    void discard(std::span<const protocol::EngineRequestId> request_ids);

  private:
    // Keep each chat's callbacks and shared cancellation flag with its queued request.
    struct PendingGeneration {
        protocol::Generate                      request;
        GenerationHandler                       deliver;
        TokenHandler                            on_token;
        std::shared_ptr<const std::atomic_bool> cancelled;
    };

    // The timeout starts at enqueue and includes time spent waiting for an engine slot.
    struct PendingRequest {
        std::variant<protocol::Submit, PendingGeneration> request;
        std::chrono::steady_clock::time_point             deadline;

        const protocol::EngineRequestId & id() const;
        bool                              is_generation() const;
        bool                              cancelled() const;
    };

    // Tracks the unsent message and reply sequence for one request on the worker thread.
    struct InFlightRequest;

    bool enqueue(PendingRequest request);
    bool wait_for_work();
    std::optional<PendingRequest>
         take_next_request(bool generation_available, bool submit_available);
    void prepare_requests(std::vector<InFlightRequest> & active, bool admit_generations);
    void retire_requests(
        std::vector<InFlightRequest> &          active,
        std::deque<protocol::EngineRequestId> & cancels
    );
    void deliver_reply(
        std::vector<InFlightRequest> &          active,
        std::deque<protocol::EngineRequestId> & cancels,
        protocol::Reply                         reply
    );
    void fail_request(PendingRequest & pending, std::string error, bool invalid_request = false);
    void exchange_replies(
        EngineClient &                          client,
        std::vector<InFlightRequest> &          active,
        std::deque<protocol::EngineRequestId> & cancels
    );
    void process_requests(std::string endpoint);

    EventHandler               on_event_;
    ErrorHandler               on_error_;
    std::mutex                 mutex_;
    std::condition_variable    request_available_;
    std::deque<PendingRequest> requests_;
    std::atomic_bool           stopping_ = false;
    std::thread                thread_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENGINE_WORKER_HPP
