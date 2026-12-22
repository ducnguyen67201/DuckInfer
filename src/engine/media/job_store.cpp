#include "engine/media/job_store.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/video_executor.hpp"

#include <algorithm>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace duckinfer::media {
namespace {

JobId new_job_id() {
    constexpr auto                          HEX = "0123456789abcdef";
    std::random_device                      random;
    std::uniform_int_distribution<unsigned> digit(0, 15);
    JobId                                   id(32, '0');
    for (auto & character : id) {
        character = HEX[digit(random)];
    }
    return id;
}

}  // namespace

JobStore::JobStore(JobLimits limits) : limits_(limits) {
    if (limits.max_waiting == 0 || limits.max_records <= limits.max_waiting ||
        limits.timeout <= Duration::zero() || limits.retention <= Duration::zero()) {
        throw std::invalid_argument(
            "Media jobs need queue, active and history capacity and positive time limits"
        );
    }
}

JobRecord JobStore::Entry::snapshot() const {
    return { id, lifecycle.state(), lifecycle.revision(), completed_steps, output, error_code };
}

Status JobStore::lookup(const JobId & id) const {
    for (const auto & job : records_) {
        if (job.id == id) {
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
        job.id = new_job_id();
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

void JobStore::expire(TimePoint now, ArtifactStore & files) {
    for (auto it = records_.begin(); it != records_.end();) {
        if (it->expires_at && now >= *it->expires_at) {
            if (it->output) {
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
    for (const auto & job : records_) {
        if (job.lifecycle.state() == JobState::Cancelling) {
            continue;
        }
        const auto wake = job.expires_at.value_or(job.deadline);
        if (!next || wake < *next) {
            next = wake;
        }
    }
    return next;
}

}  // namespace duckinfer::media
