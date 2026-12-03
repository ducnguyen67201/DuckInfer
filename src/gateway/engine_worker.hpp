#ifndef DUCKINFER_GATEWAY_ENGINE_WORKER_HPP
#define DUCKINFER_GATEWAY_ENGINE_WORKER_HPP

#include "../protocol/messages.hpp"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>

namespace duckinfer {

// The gateway hands off work through enqueue_request(). A dedicated thread sends
// the requests and invokes the event and error callbacks.
class EngineWorker {
  public:
    using EventHandler = std::function<void(protocol::Event)>;
    using ErrorHandler = std::function<void(protocol::EngineRequestId, std::string)>;

    EngineWorker(std::string endpoint, EventHandler on_event, ErrorHandler on_error);
    ~EngineWorker();

    bool enqueue_request(protocol::Submit request);
    void discard(std::span<const protocol::EngineRequestId> request_ids);

  private:
    struct PendingRequest {
        protocol::Submit                      request;
        std::chrono::steady_clock::time_point deadline;
    };

    std::optional<PendingRequest> wait_for_next_request();
    void                          process_requests(std::string endpoint);

    EventHandler               on_event_;
    ErrorHandler               on_error_;
    std::mutex                 mutex_;
    std::condition_variable    request_available_;
    std::deque<PendingRequest> requests_;
    bool                       stopping_ = false;
    std::thread                thread_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_GATEWAY_ENGINE_WORKER_HPP
