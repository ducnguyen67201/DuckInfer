#include "engine/media/h3_video_executor.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/video_executor.hpp"

#include <cstdio>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>
#include <variant>

namespace duckinfer::media {

H3VideoExecutor::H3VideoExecutor(VideoCost cost, Start start, std::function<void()> notify) :
    cost_(cost),
    start_(std::move(start)),
    notify_(std::move(notify)) {
    if (!start_ || !notify_) {
        throw std::invalid_argument("Missing H3 worker callback");
    }
    worker_ = std::thread(&H3VideoExecutor::run, this);
}

H3VideoExecutor::~H3VideoExecutor() {
    drain();
}

bool H3VideoExecutor::try_submit(VideoStep step) {
    const std::lock_guard lock(mutex_);
    if (closed_ || result_) {
        return false;
    }
    const auto & key = step.key;
    if (!active_) {
        // MediaJobManager numbers attempts monotonically across jobs, including retries.
        if (!step.start || key.step != 1 || key.attempt.attempt <= last_attempt_) {
            return false;
        }
        active_.emplace(Attempt{ key.attempt, std::stop_source{}, std::nullopt });
        last_attempt_ = key.attempt.attempt;
    } else {
        if (step.start || active_->cancelling || key.attempt != active_->key ||
            !active_->resume_after || key.step <= 1 || key.step - 1 != *active_->resume_after) {
            return false;
        }
        active_->resume_after.reset();
    }
    pending_.emplace(std::move(step));
    ready_.notify_one();
    return true;
}

std::optional<VideoResult> H3VideoExecutor::try_take() noexcept {
    const std::lock_guard lock(mutex_);
    if (closed_) {
        return std::nullopt;
    }
    return std::exchange(result_, std::nullopt);
}

void H3VideoExecutor::request_stop(const AttemptKey & attempt) noexcept {
    std::stop_source stop(std::nostopstate);
    {
        const std::lock_guard lock(mutex_);
        if (closed_ || !active_ || active_->key != attempt || active_->cancelling) {
            return;
        }
        active_->cancelling = true;
        stop                = active_->stop;
    }
    // A stop callback may run synchronously. Keep it outside the mailbox lock.
    stop.request_stop();
    ready_.notify_one();
}

bool H3VideoExecutor::drain() noexcept {
    std::stop_source stop(std::nostopstate);
    {
        const std::lock_guard lock(mutex_);
        if (closed_) {
            return true;
        }
        closed_ = true;
        if (active_) {
            stop = active_->stop;
        }
    }
    stop.request_stop();
    ready_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
    pending_.reset();
    active_.reset();
    result_.reset();
    return true;
}

StepCompletion
H3VideoExecutor::execute(VideoStep step, Advance & advance, std::stop_token stop) noexcept {
    StepCompletion completion{ std::move(step.key), Progress{} };
    try {
        if (step.start && !stop.stop_requested()) {
            advance = start_(*step.start);
        }
        if (!advance) {
            completion.outcome = Failure{ JobError::StartFailed };
        } else if (!stop.stop_requested()) {
            if (auto output = advance(stop)) {
                completion.outcome = std::move(*output);
            }
        }
    } catch (...) {
        completion.outcome = Failure{ advance ? JobError::StepFailed : JobError::StartFailed };
    }
    return completion;
}

void H3VideoExecutor::run() {
    Advance advance;
    for (;;) {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [this] {
            return closed_ || (active_ && (pending_ || active_->cancelling));
        });
        if (closed_ || !active_) {
            return;
        }
        // Only this worker retires an attempt. Drain joins it before clearing the mailbox.
        auto & attempt = *active_;
        if (attempt.cancelling) {
            pending_.reset();
            lock.unlock();
            advance = nullptr;
            lock.lock();
            if (closed_) {
                return;
            }
            // An unread progress result can be replaced by the stronger stop acknowledgement.
            result_.emplace(Stopped{ std::move(attempt.key) });
            active_.reset();
        } else if (pending_) {
            auto step = std::move(*pending_);
            pending_.reset();
            auto stop = attempt.stop.get_token();
            lock.unlock();
            auto       completion = execute(std::move(step), advance, stop);
            const bool progress   = std::holds_alternative<Progress>(completion.outcome);
            if (!progress) {
                advance = nullptr;
            }
            lock.lock();
            if (closed_ || attempt.cancelling) {
                // Drop any late staging guard before acknowledging the stop on the next turn.
                lock.unlock();
                continue;
            }
            if (progress) {
                attempt.resume_after = completion.key.step;
            } else {
                active_.reset();
            }
            result_.emplace(std::move(completion));
        }
        lock.unlock();
        try {
            notify_();
        } catch (...) {
            // Keep the result available to poll or drain if the engine is shutting down.
            std::fputs("WARNING: Could not notify engine of H3 step completion\n", stderr);
        }
    }
}

}  // namespace duckinfer::media
