#include "scheduler.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace duckinfer {

Scheduler::Turn::Turn(Slot prompt_slot) : slots_{ prompt_slot }, count_(1), prefill_(true) {}

Scheduler::Turn::Turn(std::span<const Slot> decode_slots) : count_(decode_slots.size()) {
    if (count_ > slots_.size()) {
        throw std::length_error("Decode batch exceeds the engine slot limit");
    }
    std::ranges::copy(decode_slots, slots_.begin());
}

Scheduler::Scheduler(Mode mode) : mode_(mode) {
    waiting_.reserve(slots_.size());
    running_.reserve(slots_.size());
}

std::optional<Scheduler::Slot> Scheduler::submit() {
    for (Slot slot = 0; slot < slots_.size(); ++slot) {
        if (!slots_[slot].active()) {
            waiting_.push_back(slot);
            slots_[slot] = { RequestState::Waiting, next_order_++ };
            return slot;
        }
    }
    return std::nullopt;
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
            return Turn(pending);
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

void Scheduler::keep_running(Slot slot) {
    auto & request = slots_.at(slot);
    if (request.state == RequestState::Waiting) {
        if (waiting_.empty() || waiting_.front() != slot) {
            throw std::logic_error("Only the first waiting prompt can start");
        }
        waiting_.erase(waiting_.begin());
        running_.push_back(slot);
        request.state = RequestState::Running;
    } else if (request.state != RequestState::Running) {
        throw std::logic_error("Cannot advance an inactive request");
    } else if (mode_ == Mode::BatchedDecode) {
        // A batch advances every running request in order. Survivors already have the right order.
        return;
    } else {
        if (running_.empty() || running_.front() != slot) {
            throw std::logic_error("Unexpected round-robin slot");
        }
        std::rotate(running_.begin(), running_.begin() + 1, running_.end());
    }
    request.order = next_order_++;
}

bool Scheduler::retire(Slot slot, RequestState outcome) {
    if (outcome != RequestState::Finished && outcome != RequestState::Cancelled &&
        outcome != RequestState::Failed) {
        return false;
    }
    if (slot >= slots_.size() || !slots_[slot].active()) {
        return false;
    }
    auto & request = slots_[slot];
    auto & queue   = request.state == RequestState::Waiting ? waiting_ : running_;
    std::erase(queue, slot);
    request.state = outcome;
    return true;
}

}  // namespace duckinfer
