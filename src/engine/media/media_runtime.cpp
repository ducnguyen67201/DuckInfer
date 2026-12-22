#include "engine/media/media_runtime.hpp"

#include "engine/media/job_lifecycle.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/media_job_manager.hpp"
#include "engine/media/video_executor.hpp"
#include "protocol/messages.hpp"

#include <zmq.h>

#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <zmq.hpp>

namespace duckinfer::media {
namespace {

using Milliseconds = std::chrono::milliseconds;
using protocol::MediaError;
using protocol::MediaFailure;

Milliseconds poll_timeout(TimePoint now, std::optional<TimePoint> deadline) {
    if (!deadline) {
        return Milliseconds{ -1 };
    }
    if (*deadline <= now) {
        return Milliseconds::zero();
    }
    // zmq_poll takes a long, which can be 32 bits. Avoid overflowing a distant deadline.
    constexpr Milliseconds MAX_WAIT{ std::numeric_limits<int>::max() };
    if (*deadline > deadline_after(now, MAX_WAIT)) {
        return MAX_WAIT;
    }
    return std::chrono::ceil<Milliseconds>(*deadline - now);
}

std::string state_name(JobState state) {
    switch (state) {
        case JobState::Queued:
            return "queued";
        case JobState::Running:
            return "running";
        case JobState::Paused:
            return "paused";
        case JobState::Cancelling:
            return "cancelling";
        case JobState::Cancelled:
            return "cancelled";
        case JobState::Succeeded:
            return "succeeded";
        case JobState::Failed:
            return "failed";
    }
    throw std::logic_error("Unknown video job state");
}

std::string error_name(JobError code) {
    switch (code) {
        case JobError::MemoryLimit:
            return "memory_limit";
        case JobError::AttemptLimit:
            return "attempt_limit";
        case JobError::StartFailed:
            return "start_failed";
        case JobError::StepUnavailable:
            return "step_unavailable";
        case JobError::StepFailed:
            return "step_failed";
        case JobError::UnsafeDrain:
            return "unsafe_drain";
        case JobError::DeviceUnavailable:
            return "device_unavailable";
        case JobError::PublishFailed:
            return "publish_failed";
        case JobError::Timeout:
            return "timeout";
        case JobError::EncodeFailed:
            return "encode_failed";
    }
    throw std::logic_error("Unknown video job error");
}

MediaError to_media_error(ReadError error) {
    switch (error) {
        case ReadError::Missing:
            return MediaError::Missing;
        case ReadError::Busy:
            return MediaError::Busy;
        case ReadError::NotReady:
            return MediaError::NotReady;
    }
    throw std::logic_error("Unknown video read error");
}

protocol::VideoSnapshot snapshot(const protocol::EngineRequestId & id, const JobRecord & job) {
    return { id,
             job.id,
             state_name(job.state),
             job.revision,
             job.completed_steps,
             job.error_code ? std::optional{ error_name(*job.error_code) } : std::nullopt };
}

}  // namespace

MediaRuntime::MediaRuntime(zmq::context_t & context, MediaJobManager & manager, Clock clock) :
    manager_(manager),
    clock_(std::move(clock)),
    receiver_(context, zmq::socket_type::pull),
    worker_signal_(context, zmq::socket_type::push),
    shutdown_signal_(context, zmq::socket_type::push) {
    static std::atomic_uint64_t next_id{ 0 };
    const auto endpoint = "inproc://duckinfer-media-" + std::to_string(next_id.fetch_add(1));
    receiver_.bind(endpoint);
    for (auto * sender : { &worker_signal_, &shutdown_signal_ }) {
        sender->set(zmq::sockopt::linger, 0);
        sender->connect(endpoint);
    }
}

void MediaRuntime::notify() {
    if (!stopping_.load() && !notified_.exchange(true)) {
        worker_signal_.send(zmq::message_t{}, zmq::send_flags::none);
    }
}

void MediaRuntime::request_shutdown() {
    if (!stopping_.exchange(true)) {
        shutdown_signal_.send(zmq::message_t{}, zmq::send_flags::none);
    }
}

bool MediaRuntime::wait_for_work(zmq::socket_t & gateway, std::optional<TimePoint> deadline) {
    if (stopping_.load()) {
        return false;
    }
    std::array<zmq::pollitem_t, 2> items{ {
        { gateway.handle(), 0, ZMQ_POLLIN, 0 },
        { receiver_.handle(), 0, ZMQ_POLLIN, 0 },
    } };
    zmq::poll(items, poll_timeout(clock_(), deadline));
    if (items.back().revents == ZMQ_POLLIN) {
        zmq::message_t signal;
        if (receiver_.recv(signal, zmq::recv_flags::dontwait)) {
            // Rearm before draining. Any later completion can wake the next turn.
            notified_.store(false);
        }
    }
    return !stopping_.load();
}

MediaTurn MediaRuntime::advance(ChatDemand demand) {
    return manager_.advance(clock_(), demand);
}

protocol::MediaReply MediaRuntime::dispatch(protocol::MediaCommand command) {
    const auto now = clock_();
    if (auto * submit = std::get_if<protocol::SubmitVideo>(&command)) {
        const auto result = manager_.submit({ std::move(submit->prompt) }, now);
        if (const auto * job = std::get_if<JobRecord>(&result)) {
            return snapshot(submit->request_id, *job);
        }
        return MediaFailure{ submit->request_id,
                             std::holds_alternative<Busy>(result) ? MediaError::Busy :
                                                                    MediaError::Unavailable };
    }
    if (const auto * read = std::get_if<protocol::AcquireVideoRead>(&command)) {
        const auto decision =
            manager_.acquire_read(read->job_id, now, protocol::VIDEO_READ_LIFETIME);
        if (const auto * grant = std::get_if<ReadGrant>(&decision)) {
            return protocol::VideoReadGrant{ read->request_id,
                                             read->job_id,
                                             grant->lease_id,
                                             grant->output.id,
                                             grant->output.bytes };
        }
        return MediaFailure{ read->request_id, to_media_error(std::get<ReadError>(decision)) };
    }
    if (const auto * release = std::get_if<protocol::ReleaseVideoRead>(&command)) {
        manager_.release_read(release->lease_id);
        return protocol::VideoReadReleased{ release->request_id, release->lease_id };
    }
    const auto reply = [](const protocol::EngineRequestId & id,
                          const Status &                    status) -> protocol::MediaReply {
        if (const auto * job = std::get_if<JobRecord>(&status)) {
            return snapshot(id, *job);
        }
        return MediaFailure{ id, MediaError::Missing };
    };
    if (const auto * cancel = std::get_if<protocol::CancelVideo>(&command)) {
        return reply(cancel->request_id, manager_.cancel(cancel->job_id, now));
    }
    const auto & get = std::get<protocol::GetVideoStatus>(command);
    return reply(get.request_id, manager_.status(get.job_id, now));
}

void MediaRuntime::shutdown() noexcept {
    stopping_.store(true);
    // Draining must still run if an injected clock fails during unwinding.
    try {
        manager_.shutdown(clock_());
    } catch (...) {
        manager_.shutdown();
    }
}

}  // namespace duckinfer::media
