#ifndef DUCKINFER_ENGINE_SCHEDULER_HPP
#define DUCKINFER_ENGINE_SCHEDULER_HPP

#include "protocol/messages.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer {

// Single writer. Slots refer to engine request records, never to device resources.
class Scheduler {
  public:
    using Slot = std::size_t;

    enum class Mode : std::uint8_t {
        BatchedDecode,
        RoundRobin
    };

    enum class RequestState : std::uint8_t {
        Unused,
        Waiting,
        Running,
        Finished,
        Cancelled,
        Failed
    };

    // Copy the selected slot IDs so retiring one request cannot shift the others.
    class Turn {
      public:
        Turn() = default;
        explicit Turn(Slot prompt_slot);
        explicit Turn(std::span<const Slot> decode_slots);

        bool prefill() const { return prefill_; }

        std::span<const Slot> slot_ids() const & { return std::span(slots_).first(count_); }

        std::span<const Slot> slot_ids() const && = delete;

      private:
        std::array<Slot, protocol::MAX_ACTIVE_GENERATIONS> slots_{};
        std::size_t                                        count_   = 0;
        bool                                               prefill_ = false;
    };

    explicit Scheduler(Mode mode);

    bool empty() const { return waiting_.empty() && running_.empty(); }

    // A retired slot is immediately reusable. Its outcome remains visible until the next submission there.
    RequestState state(Slot slot) const { return slots_.at(slot).state; }

    std::optional<Slot> submit();
    Turn                next();
    // A blocked prefill stays at the front. Only existing owners can free capacity.
    Turn                blocked();
    void                keep_running(Slot slot);
    [[nodiscard]] bool  retire(Slot slot, RequestState outcome);

  private:
    struct SlotInfo {
        RequestState  state = RequestState::Unused;
        std::uint64_t order = 0;

        bool active() const {
            return state == RequestState::Waiting || state == RequestState::Running;
        }
    };

    Turn select_decode_slots();

    Mode              mode_;
    std::vector<Slot> waiting_;
    std::vector<Slot> running_;
    bool              prefill_next_ = true;

    std::array<SlotInfo, protocol::MAX_ACTIVE_GENERATIONS> slots_{};
    std::uint64_t                                          next_order_ = 1;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_SCHEDULER_HPP
