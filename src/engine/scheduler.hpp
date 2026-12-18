#ifndef DUCKINFER_ENGINE_SCHEDULER_HPP
#define DUCKINFER_ENGINE_SCHEDULER_HPP

#include "engine/step.hpp"
#include "protocol/messages.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer {

// Chooses which requests run next. The engine thread alone updates the queues.
// Each slot indexes a request owned by GenerationManager.
class Scheduler {
  public:
    using Slot = std::size_t;

    // BatchedDecode advances all running requests together. RoundRobin advances one at a time.
    enum class Mode : std::uint8_t {
        BatchedDecode,
        RoundRobin
    };

    // Waiting, Prefilling and Running share the slot limit. Only the queue head may be Prefilling.
    enum class RequestState : std::uint8_t {
        Unused,
        Waiting,
        Prefilling,
        Running,
        Finished,
        Cancelled,
        Failed
    };

    // One turn selects a prompt for prefill or a set of requests for decode.
    // The turn owns a copy of the slot IDs so retirement cannot change the selection.
    class Turn {
      public:
        struct Prefill {
            Slot        slot;
            std::size_t chunk_tokens;
        };

        Turn() = default;
        explicit Turn(Prefill prompt);
        explicit Turn(std::span<const Slot> decode_slots);

        bool prefill() const { return prefill_; }

        // Zero means the full remaining prompt. Decode turns never carry a prompt limit.
        std::size_t prefill_chunk_tokens() const { return prefill_chunk_tokens_; }

        std::span<const Slot> slot_ids() const & { return std::span(slots_).first(count_); }

        std::span<const Slot> slot_ids() const && = delete;

      private:
        std::array<Slot, protocol::MAX_ACTIVE_GENERATIONS> slots_{};
        std::size_t                                        count_                = 0;
        bool                                               prefill_              = false;
        std::size_t                                        prefill_chunk_tokens_ = 0;
    };

    // Only batched CPU serving splits prompts. Round-robin keeps full prefill.
    explicit Scheduler(Mode mode, std::size_t prefill_chunk_tokens = 0);
    Scheduler(const Scheduler &)             = delete;
    Scheduler & operator=(const Scheduler &) = delete;

    bool empty() const { return waiting_.empty() && running_.empty(); }

    // A retired slot keeps its outcome until the next submission there.
    RequestState state(Slot slot) const { return slots_.at(slot).state; }

    // Queue a new request in Waiting. A full scheduler returns nullopt.
    std::optional<Slot> submit();

    // Select work for this turn. If prefill lacks KV credits, blocked() keeps the prompt
    // at the front and selects running requests that can eventually release credits.
    Turn next();
    Turn blocked();

    // Mark the head once its KV reservation succeeds. Resume it until the first token.
    void start_prefill(Slot slot);

    // Keep a request in rotation after a token, or retire it on finish, cancellation or failure.
    void               keep_running(Slot slot);
    [[nodiscard]] bool retire(Slot slot, RequestState outcome);

    // One step may be outstanding. Starting another invalidates any earlier completion.
    StepId     begin_step();
    RequestKey request_key(Slot slot) const;

    // Validate the batch once. Check each row again before publishing in case its slot changed.
    [[nodiscard]] bool accept(const StepPlan & plan, const StepResult & result);
    bool               is_current(RequestKey key) const;

  private:
    // Rotation changes queue order. Only a new request changes the slot's generation.
    struct SlotInfo {
        RequestState  state      = RequestState::Unused;
        std::uint64_t order      = 0;
        std::uint64_t generation = 0;

        bool active() const {
            return state == RequestState::Waiting || state == RequestState::Prefilling ||
                   state == RequestState::Running;
        }
    };

    Turn select_decode_slots();

    Mode              mode_;
    std::size_t       prefill_chunk_tokens_;
    std::vector<Slot> waiting_;
    std::vector<Slot> running_;
    bool              prefill_next_ = true;

    std::array<SlotInfo, protocol::MAX_ACTIVE_GENERATIONS> slots_{};
    std::uint64_t                                          next_order_ = 1;
    StepId                                                 step_;
    bool                                                   step_pending_ = false;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_SCHEDULER_HPP
