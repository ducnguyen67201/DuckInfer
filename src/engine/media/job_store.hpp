#ifndef DUCKINFER_ENGINE_MEDIA_JOB_STORE_HPP
#define DUCKINFER_ENGINE_MEDIA_JOB_STORE_HPP

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/video_executor.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <optional>
#include <string>
#include <variant>

namespace duckinfer::media {

using TimePoint = std::chrono::steady_clock::time_point;
using Duration  = std::chrono::steady_clock::duration;

// All configured delays are nonnegative. Long delays must not wrap into the past.
inline TimePoint deadline_after(TimePoint now, Duration delay) {
    return now > TimePoint::max() - delay ? TimePoint::max() : now + delay;
}

// Callers receive a snapshot. Worker state, prompts and filesystem paths stay private.
struct JobRecord {
    JobId                   id;
    JobState                state           = JobState::Queued;
    std::uint64_t           revision        = 0;
    StepIndex               completed_steps = 0;
    std::optional<Artifact> output;
    std::optional<JobError> error_code;
};

struct Missing {};

struct Busy {};

using Status    = std::variant<JobRecord, Missing>;
using Admission = std::variant<JobRecord, Busy, Reject>;

// A failed download request leaves the job's lifecycle unchanged.
enum class ReadError : std::uint8_t {
    Missing,
    Busy,
    NotReady,
};

// Only the gateway receives this key. Public status replies never contain a file identifier.
struct ReadGrant {
    std::string lease_id;
    Artifact    output;
};

using ReadDecision = std::variant<ReadGrant, ReadError>;

struct JobLimits {
    std::size_t max_waiting;
    std::size_t max_records;
    Duration    timeout;
    Duration    retention   = std::chrono::hours{ 1 };
    std::size_t max_readers = 4;
};

// A single engine loop owns this small FIFO. Live entries keep their address until retirement.
// The record cap includes terminal jobs until their retention period expires.
class JobStore {
  public:
    explicit JobStore(JobLimits limits);
    JobStore(const JobStore &)             = delete;
    JobStore & operator=(const JobStore &) = delete;

    Status lookup(const JobId & id, TimePoint now) const;

  private:
    friend class MediaJobManager;

    struct Entry {
        JobId                    id;
        VideoRequest             request;
        TimePoint                deadline;
        JobLifecycle             lifecycle;
        StepIndex                completed_steps = 0;
        std::optional<Artifact>  output;
        std::optional<JobError>  error_code;
        std::optional<TimePoint> expires_at;

        JobRecord snapshot() const;
    };

    Admission enqueue(VideoRequest request, TimePoint now);
    Entry *   find(const JobId & id);
    // Peek until the worker accepts. A deferred attempt never loses its prompt or FIFO position.
    Entry *   first_waiting();
    void      finish(
             Entry &                 job,
             JobState                outcome,
             TimePoint               now,
             std::optional<JobError> error = std::nullopt
         ) const;
    void                     expire(TimePoint now, ArtifactStore & files);
    std::optional<TimePoint> next_deadline() const;

    // Readers can outlive a job record. The deadline bounds a lost grant or release.
    struct Reader {
        std::string artifact_id;
        TimePoint   deadline;
    };

    using Readers = std::map<std::string, Reader>;
    ReadDecision acquire_read(const JobId & id, TimePoint deadline);
    void         release_read(const std::string & lease_id, ArtifactStore & files);
    void         remove_reader(Readers::iterator reader, ArtifactStore & files);
    bool         in_use(const std::string & artifact_id) const;

    Readers          readers_;
    JobLimits        limits_;
    std::list<Entry> records_;
};

}  // namespace duckinfer::media

#endif  // DUCKINFER_ENGINE_MEDIA_JOB_STORE_HPP
