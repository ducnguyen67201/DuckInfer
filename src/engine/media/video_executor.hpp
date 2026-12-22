#ifndef DUCKINFER_ENGINE_MEDIA_VIDEO_EXECUTOR_HPP
#define DUCKINFER_ENGINE_MEDIA_VIDEO_EXECUTOR_HPP

#include "engine/media/device_memory_manager.hpp"
#include "storage/filesystem.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>

namespace duckinfer::media {

using JobId     = std::string;
using StepIndex = std::uint64_t;

// The selected route fixes the model. No borrowed HTTP data crosses the worker boundary.
struct VideoRequest {
    std::string prompt;
};

struct AttemptKey {
    JobId         job;
    std::uint64_t attempt;

    friend bool operator==(const AttemptKey &, const AttemptKey &) = default;
};

struct StepKey {
    AttemptKey attempt;
    StepIndex  step;

    friend bool operator==(const StepKey &, const StepKey &) = default;
};

// Only step one carries input. The executor keeps tensors and random state across pauses.
struct VideoStep {
    StepKey                     key;
    std::optional<VideoRequest> start;
};

struct Artifact {
    std::string id;
    std::string media_type;
    Bytes       bytes;
};

// The worker can attach disk accounting to the staging guard. Dropping a late or cancelled
// completion then cleans up both the unpublished directory and its reservation.
using StagedOutput =
    std::unique_ptr<storage::StagingDirectory, std::function<void(storage::StagingDirectory *)>>;

// The engine controls publication and expiry. Only opaque file identifiers reach job records.
class ArtifactStore {
  public:
    virtual ~ArtifactStore()                                     = default;
    // Publish atomically or throw while the staging directory still owns the files.
    virtual Artifact publish(storage::StagingDirectory & staged) = 0;
    virtual void     discard(const std::string & id) noexcept    = 0;
};

struct Progress {};

// Fixed codes keep device failure and shutdown paths independent of memory allocation.
enum class JobError : std::uint8_t {
    MemoryLimit,
    AttemptLimit,
    StartFailed,
    StepUnavailable,
    StepFailed,
    UnsafeDrain,
    DeviceUnavailable,
    PublishFailed,
    Timeout,
    EncodeFailed,
};

struct Failure {
    JobError code;
};

// A safe completion releases scratch. Progress retains resident tensors for the next step.
// If a step reports UnsafeDrain, the manager must quarantine both allocations.
struct StepCompletion {
    StepKey                                       key;
    std::variant<Progress, StagedOutput, Failure> outcome;
};

// A paused worker can acknowledge a stop without a pending step.
struct Stopped {
    AttemptKey attempt;
};

struct UnsafeDrain {
    AttemptKey attempt;
};

using VideoResult = std::variant<StepCompletion, Stopped, UnsafeDrain>;

// The engine submits at most one step at a time. Only the engine consumes results.
// After request_stop, report a terminal result, a safe stop acknowledgement or UnsafeDrain.
class VideoExecutor {
  public:
    virtual ~VideoExecutor()                                                             = default;
    virtual VideoCost                  estimate(const VideoRequest & request) const      = 0;
    // A refusal or exception leaves the executor unchanged so the caller can retry safely.
    virtual bool                       try_submit(VideoStep step)                        = 0;
    virtual std::optional<VideoResult> try_take() noexcept                               = 0;
    virtual void                       request_stop(const AttemptKey & attempt) noexcept = 0;
    // Stop accepting work and discard undelivered results. False means allocations may still be in use.
    virtual bool                       drain() noexcept                                  = 0;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_VIDEO_EXECUTOR_HPP
