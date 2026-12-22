#ifndef DUCKINFER_ENGINE_MEDIA_JOB_LIFECYCLE_HPP
#define DUCKINFER_ENGINE_MEDIA_JOB_LIFECYCLE_HPP

#include <cstdint>
#include <stdexcept>

namespace duckinfer::media {

enum class JobState : std::uint8_t {
    Queued,
    Running,
    Paused,
    Cancelling,
    Cancelled,
    Succeeded,
    Failed,
};

// The engine owns one lifecycle per video job. Terminal jobs cannot be restarted.
class JobLifecycle {
  public:
    JobState state() const noexcept { return state_; }

    std::uint64_t revision() const noexcept { return revision_; }

    static constexpr bool is_terminal(JobState state) noexcept {
        return state == JobState::Succeeded || state == JobState::Failed ||
               state == JobState::Cancelled;
    }

    [[nodiscard]] static constexpr bool can_transition(JobState from, JobState to) noexcept {
        switch (from) {
            case JobState::Queued:
                return to == JobState::Running || to == JobState::Cancelled ||
                       to == JobState::Failed;
            case JobState::Running:
                return to == JobState::Paused || to == JobState::Cancelling ||
                       to == JobState::Succeeded || to == JobState::Failed;
            case JobState::Paused:
                return to == JobState::Running || to == JobState::Cancelling ||
                       to == JobState::Failed;
            case JobState::Cancelling:
                return to == JobState::Cancelled || to == JobState::Failed;
            case JobState::Cancelled:
            case JobState::Succeeded:
            case JobState::Failed:
                return false;
        }
        return false;
    }

    bool can_transition_to(JobState next) const noexcept { return can_transition(state_, next); }

    // Shutdown and cancellation may receive the same event twice.
    [[nodiscard]] bool try_transition(JobState next) noexcept {
        if (!can_transition_to(next)) {
            return false;
        }
        state_ = next;
        ++revision_;
        return true;
    }

    void transition(JobState next) {
        if (state_ != next && !try_transition(next)) {
            throw std::logic_error("Invalid media job transition");
        }
    }

    // A completed intermediate step changes the snapshot even if the job keeps running.
    void record_progress() {
        if (state_ != JobState::Running) {
            throw std::logic_error("Only running jobs can report progress");
        }
        ++revision_;
    }

  private:
    JobState      state_    = JobState::Queued;
    std::uint64_t revision_ = 0;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_JOB_LIFECYCLE_HPP
