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

// A dedicated thread relays queued work to the engine and invokes result callbacks.
class EngineWorker {
  public:
    using EventHandler      = std::function<void(protocol::Event)>;
    using ErrorHandler      = std::function<void(protocol::EngineRequestId, std::string)>;
    using GenerationHandler = std::function<void(protocol::GenerationResult)>;
    using TokenHandler      = std::function<void(std::uint32_t)>;

    EngineWorker(std::string endpoint, EventHandler on_event, ErrorHandler on_error);
    ~EngineWorker();

    bool enqueue_request(protocol::Submit request);
    bool enqueue_generation(protocol::Generate                      request,
                            GenerationHandler                       deliver,
                            TokenHandler                            on_token  = {},
                            std::shared_ptr<const std::atomic_bool> cancelled = {});
    void discard(std::span<const protocol::EngineRequestId> request_ids);

  private:
    struct PendingGeneration {
        protocol::Generate                      request;
        GenerationHandler                       deliver;
        TokenHandler                            on_token;
        std::shared_ptr<const std::atomic_bool> cancelled;
    };

    struct PendingRequest {
        std::variant<protocol::Submit, PendingGeneration> request;
        std::chrono::steady_clock::time_point             deadline;

        const protocol::EngineRequestId & id() const;
        bool                              is_generation() const;
        bool                              cancelled() const;
    };

    struct InFlightRequest;

    bool                          enqueue(PendingRequest request);
    bool                          wait_for_work();
    std::optional<PendingRequest> take_next_request(bool generation_available, bool submit_available);
    void                          prepare_requests(std::vector<InFlightRequest> & active, bool admit_generations);
    void retire_requests(std::vector<InFlightRequest> & active, std::deque<protocol::EngineRequestId> & cancels);
    void deliver_reply(std::vector<InFlightRequest> &          active,
                       std::deque<protocol::EngineRequestId> & cancels,
                       protocol::Reply                         reply);
    void fail_request(PendingRequest & pending, std::string error, bool invalid_request = false);
    void exchange_replies(EngineClient &                          client,
                          std::vector<InFlightRequest> &          active,
                          std::deque<protocol::EngineRequestId> & cancels);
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
