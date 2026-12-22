#include "engine/media/device_memory_manager.hpp"

#include <utility>

namespace duckinfer::media {

MemoryLease::MemoryLease(DeviceMemoryManager & owner, Bytes bytes) noexcept :
    owner_(&owner),
    bytes_(bytes) {}

MemoryLease::~MemoryLease() {
    if (owner_ != nullptr) {
        owner_->release(bytes_);
    }
}

MemoryLease::MemoryLease(MemoryLease && other) noexcept :
    owner_(std::exchange(other.owner_, nullptr)),
    bytes_(other.bytes_) {}

MemoryLease & MemoryLease::operator=(MemoryLease && other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr) {
            owner_->release(bytes_);
        }
        owner_ = std::exchange(other.owner_, nullptr);
        bytes_ = other.bytes_;
    }
    return *this;
}

void MemoryLease::quarantine() noexcept {
    if (owner_ != nullptr) {
        owner_->quarantine(bytes_);
        owner_ = nullptr;
    }
}

DeviceMemoryManager::DeviceMemoryManager(Bytes media_limit) : limit_(media_limit) {}

StartDecision DeviceMemoryManager::reserve_start(VideoCost cost) {
    if (poisoned_) {
        return Reject{ "Media device failed to drain" };
    }
    // Check both bounds before adding so even an overflowing estimate is rejected.
    if (cost.resident > limit_ || cost.peak_scratch > limit_ - cost.resident) {
        return Reject{ "Video resident and scratch memory exceed the media limit" };
    }
    const auto total = cost.resident + cost.peak_scratch;
    if (total > limit_ - charged_) {
        return Wait{};
    }
    charged_ += total;
    return StartGrant{ MemoryLease(*this, cost.resident), MemoryLease(*this, cost.peak_scratch) };
}

StepDecision DeviceMemoryManager::reserve_step(Bytes scratch) {
    if (poisoned_) {
        return Reject{ "Media device failed to drain" };
    }
    if (scratch > limit_) {
        return Reject{ "Video scratch memory exceeds the media limit" };
    }
    if (scratch > limit_ - charged_) {
        return Wait{};
    }
    charged_ += scratch;
    return MemoryLease(*this, scratch);
}

void DeviceMemoryManager::release(Bytes bytes) noexcept {
    charged_ -= bytes;
}

void DeviceMemoryManager::quarantine(Bytes bytes) noexcept {
    // Even a step with no scratch allocation can leave the device unsafe.
    poisoned_ = true;
    quarantined_ += bytes;
}

}  // namespace duckinfer::media
