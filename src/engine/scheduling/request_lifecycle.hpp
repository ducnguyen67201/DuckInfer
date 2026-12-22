#ifndef DUCKINFER_ENGINE_SCHEDULING_REQUEST_LIFECYCLE_HPP
#define DUCKINFER_ENGINE_SCHEDULING_REQUEST_LIFECYCLE_HPP

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace duckinfer {

// Waiting, Prefilling and Running share the slot limit. Only the queue head may be Prefilling.
enum class RequestState : std::uint8_t {
    Unused,
    Waiting,
    Prefilling,
    Running,
    Finished,
    Cancelled,
    Failed,
};

// One lifecycle per scheduler slot. Reuse changes the generation so old completions are stale.
class RequestLifecycle {
  public:
    RequestState state() const noexcept { return state_; }

    std::uint64_t generation() const noexcept { return generation_; }

    bool active() const noexcept {
        return state_ == RequestState::Waiting || state_ == RequestState::Prefilling ||
               state_ == RequestState::Running;
    }

    static constexpr bool is_terminal(RequestState state) noexcept {
        return state == RequestState::Finished || state == RequestState::Cancelled ||
               state == RequestState::Failed;
    }

    [[nodiscard]] static constexpr bool
    can_transition(RequestState from, RequestState to) noexcept {
        switch (from) {
            case RequestState::Unused:
            case RequestState::Finished:
            case RequestState::Cancelled:
            case RequestState::Failed:
                // Only a new submission can take this slot.
                return to == RequestState::Waiting;
            case RequestState::Waiting:
                return to == RequestState::Prefilling || to == RequestState::Cancelled ||
                       to == RequestState::Failed;
            case RequestState::Prefilling:
                // A one-token reply may finish during prefill.
                return to == RequestState::Running || is_terminal(to);
            case RequestState::Running:
                return is_terminal(to);
        }
        return false;
    }

    [[nodiscard]] bool try_transition(RequestState next) {
        if (!can_transition(state_, next)) {
            return false;
        }
        if (next == RequestState::Waiting) {
            if (generation_ == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("Request generation exhausted");
            }
            ++generation_;
        }
        state_ = next;
        return true;
    }

  private:
    RequestState  state_      = RequestState::Unused;
    std::uint64_t generation_ = 0;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_SCHEDULING_REQUEST_LIFECYCLE_HPP
