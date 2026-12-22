#include "engine/media/media_job_manager.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/video_executor.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

namespace duckinfer::media {
namespace {

// A full mailbox or a temporary reservation conflict should not busy-loop the engine.
constexpr auto        RETRY_DELAY          = std::chrono::milliseconds{ 10 };
constexpr std::size_t MAX_RESULTS_PER_TURN = 8;

}  // namespace

MediaJobManager::MediaJobManager(
    JobStore &            jobs,
    ArtifactStore &       files,
    DeviceMemoryManager & memory,
    VideoExecutor &       worker,
    VideoPolicy           policy,
    Duration              quiet_period,
    Duration              stop_timeout
) :
    jobs_(jobs),
    files_(files),
    memory_(memory),
    worker_(worker),
    policy_(policy),
    quiet_period_(quiet_period),
    stop_timeout_(stop_timeout) {
    if (stop_timeout <= Duration::zero()) {
        throw std::invalid_argument("Media stop timeout must be positive");
    }
    if (quiet_period < Duration::zero()) {
        throw std::invalid_argument("Negative media quiet period");
    }
}

MediaJobManager::~MediaJobManager() {
    shutdown();
}

Admission MediaJobManager::submit(VideoRequest request, TimePoint now) {
    if (closed_ || unsafe_ || policy_ == VideoPolicy::Off) {
        return Reject{ "Video execution is unavailable" };
    }
    jobs_.expire(now, files_);
    return jobs_.enqueue(std::move(request), now);
}

Status MediaJobManager::status(const JobId & id, TimePoint now) const {
    return jobs_.lookup(id, now);
}

ReadDecision MediaJobManager::acquire_read(const JobId & id, TimePoint now, Duration lifetime) {
    if (closed_ || policy_ == VideoPolicy::Off || lifetime <= Duration::zero()) {
        return ReadError::Missing;
    }
    jobs_.expire(now, files_);
    return jobs_.acquire_read(id, deadline_after(now, lifetime));
}

void MediaJobManager::release_read(const std::string & lease_id) {
    jobs_.release_read(lease_id, files_);
}

Status MediaJobManager::cancel(const JobId & id, TimePoint now) {
    jobs_.expire(now, files_);
    auto * job = jobs_.find(id);
    if (job == nullptr) {
        return Missing{};
    }
    if (job->lifecycle.state() == JobState::Queued) {
        jobs_.finish(*job, JobState::Cancelled, now);
    } else if (active_ && &active_->job == job) {
        request_stop(
            *active_,
            now,
            now >= job->deadline ? std::optional{ JobError::Timeout } : std::nullopt
        );
    }
    return job->snapshot();
}

void MediaJobManager::request_stop(
    ActiveVideo &           video,
    TimePoint               now,
    std::optional<JobError> reason
) {
    auto & job = video.job;
    if (!job.lifecycle.try_transition(JobState::Cancelling)) {
        return;
    }
    // Only the first stop request starts the acknowledgement timer. Retries cannot extend it.
    job.deadline   = deadline_after(now, stop_timeout_);
    job.error_code = reason;
    worker_.request_stop(video.attempt);
}

void MediaJobManager::start(JobStore::Entry & job, TimePoint now) {
    // Check before handing the worker a command. Commit Running only after acceptance.
    if (!job.lifecycle.can_transition_to(JobState::Running)) {
        throw std::logic_error("Cannot start this video job");
    }
    try {
        const auto cost     = worker_.estimate(job.request);
        auto       decision = memory_.reserve_start(cost);
        if (std::holds_alternative<Wait>(decision)) {
            return;
        }
        if (std::holds_alternative<Reject>(decision)) {
            jobs_.finish(job, JobState::Failed, now, JobError::MemoryLimit);
            return;
        }
        if (attempt_number_ == std::numeric_limits<std::uint64_t>::max()) {
            jobs_.finish(job, JobState::Failed, now, JobError::AttemptLimit);
            return;
        }
        auto             grant = std::get<StartGrant>(std::move(decision));
        const AttemptKey attempt{ job.id, ++attempt_number_ };
        const StepKey    key{ attempt, 1 };
        // Prepare every owning object before dispatch. Refusal returns both leases by scope exit.
        ActiveVideo      candidate{
            job,
            attempt,
            cost,
            std::move(grant.resident),
            InFlightStep{ key, std::move(grant.scratch) },
        };
        if (worker_.try_submit({ key, job.request })) {
            active_.emplace(std::move(candidate));
            job.request = {};
            job.lifecycle.transition(JobState::Running);
        }
    } catch (const std::exception &) {
        jobs_.finish(job, JobState::Failed, now, JobError::StartFailed);
    }
}

void MediaJobManager::resume(ActiveVideo & video, TimePoint now) {
    auto & job = video.job;
    if (job.lifecycle.state() != JobState::Running &&
        !job.lifecycle.can_transition_to(JobState::Running)) {
        throw std::logic_error("Cannot resume this video job");
    }
    try {
        auto decision = memory_.reserve_step(video.cost.peak_scratch);
        if (std::holds_alternative<Reject>(decision) ||
            job.completed_steps == std::numeric_limits<StepIndex>::max()) {
            request_stop(video, now, JobError::StepUnavailable);
            return;
        }
        if (auto * lease = std::get_if<MemoryLease>(&decision)) {
            InFlightStep step{ { video.attempt, job.completed_steps + 1 }, std::move(*lease) };
            if (worker_.try_submit({ step.key, std::nullopt })) {
                video.pending.emplace(std::move(step));
                job.lifecycle.transition(JobState::Running);
                return;
            }
        }
        job.lifecycle.transition(JobState::Paused);
    } catch (const std::exception &) {
        // The worker still owns persistent tensors from earlier steps.
        request_stop(video, now, JobError::StepFailed);
    }
}

void MediaJobManager::finish_stop(JobStore::Entry & job, TimePoint now) {
    const auto outcome = job.error_code ? JobState::Failed : JobState::Cancelled;
    jobs_.finish(job, outcome, now, job.error_code);
    active_.reset();
}

void MediaJobManager::quarantine(ActiveVideo & video, TimePoint now) {
    if (video.pending) {
        video.pending->scratch.quarantine();
    }
    video.resident.quarantine();
    jobs_.finish(video.job, JobState::Failed, now, JobError::UnsafeDrain);
    active_.reset();
    unsafe_ = true;
    while (auto * job = jobs_.first_waiting()) {
        jobs_.finish(*job, JobState::Failed, now, JobError::DeviceUnavailable);
    }
}

void MediaJobManager::publish(JobStore::Entry & job, StagedOutput output, TimePoint now) {
    // The file must stay private if this attempt can no longer commit a success.
    if (!job.lifecycle.can_transition_to(JobState::Succeeded)) {
        return;
    }
    if (!output) {
        jobs_.finish(job, JobState::Failed, now, JobError::PublishFailed);
        return;
    }
    try {
        job.output = files_.publish(*output);
        jobs_.finish(job, JobState::Succeeded, now);
    } catch (const std::exception &) {
        // The unpublished staging directory cleans itself up on return.
        jobs_.finish(job, JobState::Failed, now, JobError::PublishFailed);
    }
}

void MediaJobManager::consume(VideoResult result, TimePoint now) {
    if (!active_) {
        return;
    }
    auto & video = *active_;
    auto & job   = video.job;
    if (const auto * unsafe = std::get_if<UnsafeDrain>(&result)) {
        if (unsafe->attempt == video.attempt) {
            quarantine(video, now);
        }
        return;
    }
    if (const auto * stopped = std::get_if<Stopped>(&result)) {
        if (stopped->attempt == video.attempt && job.lifecycle.state() == JobState::Cancelling) {
            finish_stop(job, now);
        }
        return;
    }
    auto & step = std::get<StepCompletion>(result);
    if (!video.pending || step.key != video.pending->key) {
        return;
    }
    // An unsafe step must keep both leases charged even if cancellation is pending.
    const auto * failure = std::get_if<Failure>(&step.outcome);
    if (failure != nullptr && failure->code == JobError::UnsafeDrain) {
        quarantine(video, now);
        return;
    }
    video.pending.reset();
    const bool progress = std::holds_alternative<Progress>(step.outcome);
    if (job.lifecycle.state() == JobState::Cancelling) {
        // Progress drained scratch only. A terminal completion also drained the resident state.
        if (!progress) {
            finish_stop(job, now);
        }
        return;
    }
    if (failure != nullptr) {
        jobs_.finish(job, JobState::Failed, now, failure->code);
    } else {
        if (progress) {
            job.lifecycle.record_progress();
            job.completed_steps = step.key.step;
            return;
        }
        job.completed_steps = step.key.step;
        publish(job, std::get<StagedOutput>(std::move(step.outcome)), now);
    }
    active_.reset();
}

bool MediaJobManager::waiting_for_worker() const {
    return active_ && (active_->pending || active_->job.lifecycle.state() == JobState::Cancelling);
}

ChatGate MediaJobManager::chat_gate() const {
    if (policy_ != VideoPolicy::IdleOnly) {
        return ChatGate::Run;
    }
    if (unsafe_) {
        return ChatGate::Unavailable;
    }
    if (waiting_for_worker()) {
        return ChatGate::Wait;
    }
    return ChatGate::Run;
}

// One notification can cover progress, stale results and a stop acknowledgement.
// Return false when we hit the per-turn limit so the caller polls again before sleeping.
bool MediaJobManager::collect_results(TimePoint now) {
    for (std::size_t i = 0; i < MAX_RESULTS_PER_TURN; ++i) {
        auto result = worker_.try_take();
        if (!result) {
            return true;
        }
        consume(std::move(*result), now);
    }
    return false;
}

MediaTurn MediaJobManager::advance(TimePoint now, ChatDemand chat) {
    jobs_.expire(now, files_);
    if (closed_ || policy_ == VideoPolicy::Off) {
        return { chat_gate(), jobs_.next_deadline() };
    }
    if (active_ && now >= active_->job.deadline &&
        active_->job.lifecycle.state() != JobState::Cancelling) {
        request_stop(*active_, now, JobError::Timeout);
    }
    if (chat == ChatDemand::Pending) {
        quiet_since_.reset();
    } else if (!quiet_since_) {
        quiet_since_ = now;
    }

    // A stop acknowledgement can be behind stale results. Check the deadline only
    // after a turn observes an empty mailbox.
    if (!collect_results(now)) {
        return { chat_gate(), now };
    }
    if (active_ && active_->job.lifecycle.state() == JobState::Cancelling &&
        now >= active_->job.deadline) {
        quarantine(*active_, now);
    }
    if (unsafe_ || waiting_for_worker()) {
        return { chat_gate(), jobs_.next_deadline() };
    }
    auto * waiting = jobs_.first_waiting();
    if (!active_ && waiting == nullptr) {
        return { ChatGate::Run, jobs_.next_deadline() };
    }
    const auto resume_at =
        quiet_since_ ? deadline_after(*quiet_since_, quiet_period_) : TimePoint::max();
    if (policy_ == VideoPolicy::IdleOnly && (!quiet_since_ || now < resume_at)) {
        if (active_) {
            active_->job.lifecycle.transition(JobState::Paused);
        }
        auto wake = jobs_.next_deadline();
        if (quiet_since_) {
            wake = std::min(wake.value_or(TimePoint::max()), resume_at);
        }
        return { ChatGate::Run, wake };
    }

    if (active_) {
        resume(*active_, now);
    } else {
        start(*waiting, now);
    }
    auto wake = jobs_.next_deadline();
    if ((active_ && active_->job.lifecycle.state() == JobState::Paused) ||
        (!active_ && jobs_.first_waiting() != nullptr)) {
        wake = std::min(wake.value_or(TimePoint::max()), deadline_after(now, RETRY_DELAY));
    }
    return { chat_gate(), wake };
}

void MediaJobManager::shutdown(TimePoint now) noexcept {
    if (closed_) {
        return;
    }
    closed_ = true;
    while (auto * job = jobs_.first_waiting()) {
        jobs_.finish(*job, JobState::Cancelled, now);
    }
    if (active_) {
        request_stop(*active_, now);
    }
    const bool safe = worker_.drain();
    unsafe_         = unsafe_ || !safe;
    if (active_) {
        if (safe) {
            finish_stop(active_->job, now);
        } else {
            quarantine(*active_, now);
        }
    }
}
}  // namespace duckinfer::media
