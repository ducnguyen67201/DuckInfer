#ifndef DUCKINFER_ENGINE_MEDIA_MEDIA_RUNTIME_HPP
#define DUCKINFER_ENGINE_MEDIA_MEDIA_RUNTIME_HPP

#include "engine/media/media_job_manager.hpp"
#include "protocol/messages.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <optional>
#include <zmq.hpp>

namespace duckinfer::media {

// The engine thread owns the receiver, job manager and clock. The executor and the
// shutdown caller each get a separate sender. Both senders stay local to this context.
class MediaRuntime {
  public:
    using Clock = std::function<TimePoint()>;

    MediaRuntime(
        zmq::context_t &  context,
        MediaJobManager & manager,
        Clock             clock = std::chrono::steady_clock::now
    );

    // A single worker calls notify only after placing results in its thread-safe mailbox.
    void notify();
    void request_shutdown();

    // The serving loop calls these on the engine thread and drains before returning.
    [[nodiscard]] bool wait_for_work(zmq::socket_t & gateway, std::optional<TimePoint> deadline);
    [[nodiscard]] MediaTurn            advance(ChatDemand demand);
    [[nodiscard]] protocol::MediaReply dispatch(protocol::MediaCommand command);
    void                               shutdown() noexcept;

  private:
    MediaJobManager & manager_;
    Clock             clock_;
    zmq::socket_t     receiver_;
    zmq::socket_t     worker_signal_;
    zmq::socket_t     shutdown_signal_;
    std::atomic_bool  notified_ = false;
    std::atomic_bool  stopping_ = false;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_MEDIA_RUNTIME_HPP
