#include "scheduler.hpp"

#include "engine/execution/step.hpp"
#include "engine/scheduling/request_lifecycle.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

std::atomic<std::uint64_t> next_scheduler_epoch{ 1 };

}  // namespace

Scheduler::Turn::Turn(Prefill prompt) :
    slots_{ prompt.slot },
    count_(1),
    prefill_(true),
    prefill_chunk_tokens_(prompt.chunk_tokens) {}

Scheduler::Turn::Turn(std::span<const Slot> decode_slots) : count_(decode_slots.size()) {
    if (count_ > slots_.size()) {
        throw std::length_error("Decode batch exceeds the engine slot limit");
    }
    std::ranges::copy(decode_slots, slots_.begin());
}

Scheduler::Scheduler(Mode mode, std::size_t prefill_chunk_tokens) :
    mode_(mode),
    prefill_chunk_tokens_(mode == Mode::BatchedDecode ? prefill_chunk_tokens : 0),
    step_{ next_scheduler_epoch.fetch_add(1, std::memory_order_relaxed), 0 } {
    waiting_.reserve(slots_.size());
    running_.reserve(slots_.size());
}

std::optional<Scheduler::Slot> Scheduler::submit() {
    for (Slot slot = 0; slot < slots_.size(); ++slot) {
        auto & entry = slots_[slot];
        if (entry.lifecycle.try_transition(RequestState::Waiting)) {
            waiting_.push_back(slot);
            entry.order = next_order_++;
            return slot;
        }
    }
    return std::nullopt;
}

RequestKey Scheduler::request_key(Slot slot) const {
    const auto & request = slots_.at(slot).lifecycle;
    if (!request.active()) {
        throw std::logic_error("Cannot plan an inactive request");
    }
    return { slot, request.generation() };
}

bool Scheduler::is_current(RequestKey key) const {
    return key.slot < slots_.size() && slots_[key.slot].lifecycle.active() &&
           slots_[key.slot].lifecycle.generation() == key.generation;
}

StepId Scheduler::begin_step() {
    if (step_.sequence == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("Step sequence exhausted");
    }
    ++step_.sequence;
    step_pending_ = true;
    return step_;
}

bool Scheduler::accept(const StepPlan & plan, const StepResult & result) {
    if (!step_pending_ || plan.id != step_ || result.id != step_ || plan.rows.empty() ||
        plan.rows.size() > slots_.size() || result.rows.size() != plan.rows.size()) {
        return false;
    }
    // A slot can retire while its peers complete. Match the original plan here and let
    // the caller discard cancelled rows independently before delivering their tokens.
    std::array<bool, protocol::MAX_ACTIVE_GENERATIONS> seen{};
    for (std::size_t i = 0; i < plan.rows.size(); ++i) {
        const auto & row       = plan.rows[i];
        const auto & completed = result.rows[i];
        const auto   slot      = row.request.slot;
        if (slot >= slots_.size() || seen[slot] || completed.request != row.request ||
            completed.position != row.position || row.input.empty() ||
            completed.computed != row.input.size()) {
            return false;
        }
        seen[slot]         = true;
        const bool partial = row.operation == StepOperation::PrefillChunk;
        if (row.operation == StepOperation::Decode) {
            if (row.input.size() != 1) {
                return false;
            }
        } else if (plan.rows.size() != 1 ||
                   (prefill_chunk_tokens_ != 0 && row.input.size() > prefill_chunk_tokens_) ||
                   (partial && row.input.size() != prefill_chunk_tokens_)) {
            return false;
        }
        if (const auto * error = std::get_if<std::exception_ptr>(&completed.outcome)) {
            if (!*error) {
                return false;
            }
        } else if (partial != std::holds_alternative<PrefillProgress>(completed.outcome)) {
            return false;
        }
    }
    step_pending_ = false;
    return true;
}

Scheduler::Turn Scheduler::next() {
    if (empty()) {
        return {};
    }
    if (!waiting_.empty()) {
        const auto pending = waiting_.front();
        // Round-robin compares the queue heads in arrival and rotation order.
        const bool prefill =
            running_.empty() ||
            (mode_ == Mode::BatchedDecode ? prefill_next_ :
                                            slots_[pending].order < slots_[running_.front()].order);
        if (prefill) {
            prefill_next_ = false;
            return Turn(Turn::Prefill{ .slot = pending, .chunk_tokens = prefill_chunk_tokens_ });
        }
    }
    return select_decode_slots();
}

Scheduler::Turn Scheduler::blocked() {
    return running_.empty() ? Turn{} : select_decode_slots();
}

Scheduler::Turn Scheduler::select_decode_slots() {
    prefill_next_    = true;
    const auto count = mode_ == Mode::BatchedDecode ? running_.size() : 1;
    return Turn(std::span(running_).first(count));
}

void Scheduler::start_prefill(Slot slot) {
    if (waiting_.empty() || waiting_.front() != slot ||
        !slots_[slot].lifecycle.try_transition(RequestState::Prefilling)) {
        throw std::logic_error("Only the first waiting prompt can start");
    }
}

void Scheduler::keep_running(Slot slot) {
    auto & entry = slots_.at(slot);
    if (entry.lifecycle.state() != RequestState::Running) {
        if (!entry.lifecycle.try_transition(RequestState::Running)) {
            throw std::logic_error("Cannot decode a request before prefill");
        }
        waiting_.erase(waiting_.begin());
        running_.push_back(slot);
    } else if (mode_ == Mode::BatchedDecode) {
        // A batch advances every running request in order. Survivors already have the right order.
        return;
    } else {
        if (running_.empty() || running_.front() != slot) {
            throw std::logic_error("Unexpected round-robin slot");
        }
        std::rotate(running_.begin(), running_.begin() + 1, running_.end());
    }
    entry.order = next_order_++;
}

bool Scheduler::retire(Slot slot, RequestState outcome) {
    if (slot >= slots_.size() || !RequestLifecycle::is_terminal(outcome)) {
        return false;
    }
    auto & entry = slots_[slot];
    auto & queue = entry.lifecycle.state() == RequestState::Running ? running_ : waiting_;
    if (!entry.lifecycle.try_transition(outcome)) {
        return false;
    }
    std::erase(queue, slot);
    return true;
}

}  // namespace duckinfer
