#include "engine/media/job_store.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/media_id.hpp"
#include "engine/media/video_executor.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace duckinfer::media {

JobStore::JobStore(JobLimits limits) : limits_(limits) {
    if (limits.max_waiting == 0 || limits.max_records <= limits.max_waiting ||
        limits.timeout <= Duration::zero() || limits.retention <= Duration::zero() ||
        limits.max_readers == 0) {
        throw std::invalid_argument(
            "Media jobs need queue, active and history capacity and positive time limits"
        );
    }
}

JobRecord JobStore::Entry::snapshot() const {
    return { id, lifecycle.state(), lifecycle.revision(), completed_steps, output, error_code };
}

Status JobStore::lookup(const JobId & id, TimePoint now) const {
    for (const auto & job : records_) {
        if (job.id == id && (!job.expires_at || now < *job.expires_at)) {
            return job.snapshot();
        }
    }
    return Missing{};
}

JobStore::Entry * JobStore::find(const JobId & id) {
    for (auto & job : records_) {
        if (job.id == id) {
            return &job;
        }
    }
    return nullptr;
}

JobStore::Entry * JobStore::first_waiting() {
    for (auto & job : records_) {
        if (job.lifecycle.state() == JobState::Queued) {
            return &job;
        }
    }
    return nullptr;
}

Admission JobStore::enqueue(VideoRequest request, TimePoint now) {
    if (request.prompt.empty()) {
        return Reject{ "Empty video prompt" };
    }
    const auto waiting = std::ranges::count_if(records_, [](const Entry & job) {
        return job.lifecycle.state() == JobState::Queued;
    });
    if (records_.size() >= limits_.max_records ||
        std::cmp_greater_equal(waiting, limits_.max_waiting)) {
        return Busy{};
    }
    Entry job;
    do {
        job.id = random_id();
    } while (find(job.id) != nullptr);
    job.request  = std::move(request);
    job.deadline = deadline_after(now, limits_.timeout);
    auto record  = job.snapshot();
    records_.push_back(std::move(job));
    return record;
}

void JobStore::finish(Entry & job, JobState outcome, TimePoint now, std::optional<JobError> error)
    const {
    if (!JobLifecycle::is_terminal(outcome) || !job.lifecycle.try_transition(outcome)) {
        return;
    }
    job.request    = {};
    job.error_code = error;
    job.expires_at = deadline_after(now, limits_.retention);
}

ReadDecision JobStore::acquire_read(const JobId & id, TimePoint deadline) {
    const auto * job = find(id);
    if (job == nullptr) {
        return ReadError::Missing;
    }
    if (job->lifecycle.state() != JobState::Succeeded || !job->output ||
        job->output->media_type != "video/mp4" || job->output->bytes == 0) {
        return ReadError::NotReady;
    }
    if (readers_.size() >= limits_.max_readers) {
        return ReadError::Busy;
    }
    ReadGrant grant{ random_id(), *job->output };
    while (!readers_.try_emplace(grant.lease_id, Reader{ job->output->id, deadline }).second) {
        grant.lease_id = random_id();
    }
    return grant;
}

bool JobStore::in_use(const std::string & artifact_id) const {
    return std::ranges::any_of(readers_, [&](const auto & reader) {
        return reader.second.artifact_id == artifact_id;
    });
}

void JobStore::release_read(const std::string & lease_id, ArtifactStore & files) {
    if (const auto reader = readers_.find(lease_id); reader != readers_.end()) {
        remove_reader(reader, files);
    }
}

void JobStore::remove_reader(Readers::iterator reader, ArtifactStore & files) {
    const auto id = std::move(reader->second.artifact_id);
    readers_.erase(reader);
    const bool retained = std::ranges::any_of(records_, [&](const Entry & job) {
        return job.output && job.output->id == id;
    });
    if (!retained && !in_use(id)) {
        files.discard(id);
    }
}

void JobStore::expire(TimePoint now, ArtifactStore & files) {
    for (auto it = readers_.begin(); it != readers_.end();) {
        if (now >= it->second.deadline) {
            const auto expired = it++;
            remove_reader(expired, files);
        } else {
            ++it;
        }
    }
    for (auto it = records_.begin(); it != records_.end();) {
        if (it->expires_at && now >= *it->expires_at) {
            if (it->output && !in_use(it->output->id)) {
                files.discard(it->output->id);
            }
            it = records_.erase(it);
            continue;
        }
        if (it->lifecycle.state() == JobState::Queued && now >= it->deadline) {
            finish(*it, JobState::Failed, now, JobError::Timeout);
        }
        ++it;
    }
}

std::optional<TimePoint> JobStore::next_deadline() const {
    std::optional<TimePoint> next;
    for (const auto & [id, reader] : readers_) {
        if (!next || reader.deadline < *next) {
            next = reader.deadline;
        }
    }
    for (const auto & job : records_) {
        const auto wake = job.expires_at.value_or(job.deadline);
        if (!next || wake < *next) {
            next = wake;
        }
    }
    return next;
}

}  // namespace duckinfer::media
