#ifndef DUCKINFER_ENGINE_MEDIA_MEDIA_JOB_MANAGER_HPP
#define DUCKINFER_ENGINE_MEDIA_MEDIA_JOB_MANAGER_HPP

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/video_executor.hpp"

#include <chrono>
#include <cstdint>
#include <optional>

namespace duckinfer::media {

// Pending includes chats waiting for their first turn or for KV credits.
enum class ChatDemand : std::uint8_t {
    Quiet,
    Pending,
};

enum class VideoPolicy : std::uint8_t {
    Off,
    IdleOnly,
    Dedicated,
};

// The caller can sleep until a command, worker completion or next_wake, whichever comes first.
struct MediaTurn {
    bool                     can_run_chat;
    std::optional<TimePoint> next_wake;
};

// One engine-thread writer per store. The four borrowed services must outlive this manager.
// The caller supplies monotonic time so the same loop can run against a manual clock in tests.
class MediaJobManager {
  public:
    MediaJobManager(
        JobStore &            jobs,
        ArtifactStore &       files,
        DeviceMemoryManager & memory,
        VideoExecutor &       worker,
        VideoPolicy           policy,
        Duration              quiet_period
    );
    ~MediaJobManager();
    MediaJobManager(const MediaJobManager &)             = delete;
    MediaJobManager & operator=(const MediaJobManager &) = delete;

    Admission submit(VideoRequest request, TimePoint now);
    // Read the last snapshot. Polling status never advances the executor or required timers.
    Status    status(const JobId & id) const;
    Status    cancel(const JobId & id, TimePoint now);

    // Consume completed work before granting at most one more step.
    [[nodiscard]] MediaTurn advance(TimePoint now, ChatDemand chat);
    void                    shutdown(TimePoint now = std::chrono::steady_clock::now()) noexcept;

  private:
    struct InFlightStep {
        StepKey     key;
        MemoryLease scratch;
    };

    // The job entry stays in the store until its terminal retention period ends.
    struct ActiveVideo {
        JobStore::Entry &           job;
        AttemptKey                  attempt;
        VideoCost                   cost;
        MemoryLease                 resident;
        std::optional<InFlightStep> pending;
    };

    void start(JobStore::Entry & job, TimePoint now);
    void resume(ActiveVideo & video);
    void request_stop(ActiveVideo & video, std::optional<JobError> reason = std::nullopt);
    bool collect_results(TimePoint now);
    void consume(VideoResult result, TimePoint now);
    void finish_stop(JobStore::Entry & job, TimePoint now);
    void quarantine(ActiveVideo & video, TimePoint now);
    void publish(JobStore::Entry & job, StagedOutput output, TimePoint now);
    bool can_run_chat() const;

    JobStore &                 jobs_;
    ArtifactStore &            files_;
    DeviceMemoryManager &      memory_;
    VideoExecutor &            worker_;
    VideoPolicy                policy_;
    Duration                   quiet_period_;
    std::optional<TimePoint>   quiet_since_;
    std::optional<ActiveVideo> active_;
    std::uint64_t              attempt_number_ = 0;
    bool                       unsafe_         = false;
    bool                       closed_         = false;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_MEDIA_JOB_MANAGER_HPP
