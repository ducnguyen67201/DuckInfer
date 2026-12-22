#ifndef DUCKINFER_ENGINE_MEDIA_DEVICE_MEMORY_MANAGER_HPP
#define DUCKINFER_ENGINE_MEDIA_DEVICE_MEMORY_MANAGER_HPP

#include <cstddef>
#include <string>
#include <variant>

namespace duckinfer::media {

using Bytes = std::size_t;

class DeviceMemoryManager;

// A lease borrows the engine's manager and returns its charge on destruction.
class MemoryLease {
  public:
    ~MemoryLease();
    MemoryLease(MemoryLease && other) noexcept;
    MemoryLease & operator=(MemoryLease && other) noexcept;
    MemoryLease(const MemoryLease &)             = delete;
    MemoryLease & operator=(const MemoryLease &) = delete;

    // Keep these bytes charged if the device cannot confirm that work has stopped.
    void quarantine() noexcept;

  private:
    friend class DeviceMemoryManager;
    MemoryLease(DeviceMemoryManager & owner, Bytes bytes) noexcept;

    DeviceMemoryManager * owner_;
    Bytes                 bytes_;
};

// The executor estimates how much memory persists across steps and how much one step needs.
struct VideoCost {
    Bytes resident;
    Bytes peak_scratch;
};

// A paused job keeps its resident lease and returns scratch after the step drains.
struct StartGrant {
    MemoryLease resident;
    MemoryLease scratch;
};

// Other leases can release enough capacity for a retry.
struct Wait {};

// The request cannot run even after every other lease is returned.
struct Reject {
    std::string reason;
};

using StartDecision = std::variant<StartGrant, Wait, Reject>;
using StepDecision  = std::variant<MemoryLease, Wait, Reject>;

// One manager per physical pool. The engine thread owns the manager and all its leases.
// The media limit already excludes the memory protected for chat.
class DeviceMemoryManager {
  public:
    explicit DeviceMemoryManager(Bytes media_limit);
    DeviceMemoryManager(const DeviceMemoryManager &)             = delete;
    DeviceMemoryManager & operator=(const DeviceMemoryManager &) = delete;

    // Reserve both leases together at startup. Later steps only need scratch.
    [[nodiscard]] StartDecision reserve_start(VideoCost cost);
    [[nodiscard]] StepDecision  reserve_step(Bytes scratch);

    // Charged bytes include quarantined memory for the rest of the manager's lifetime.
    Bytes charged_bytes() const noexcept { return charged_; }

    Bytes quarantined_bytes() const noexcept { return quarantined_; }

  private:
    friend class MemoryLease;
    void release(Bytes bytes) noexcept;
    void quarantine(Bytes bytes) noexcept;

    Bytes limit_;
    Bytes charged_     = 0;
    Bytes quarantined_ = 0;
    bool  poisoned_    = false;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_DEVICE_MEMORY_MANAGER_HPP
