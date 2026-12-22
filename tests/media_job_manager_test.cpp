#include "engine/media/media_job_manager.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/video_executor.hpp"
#include "engine/scheduling/scheduler.hpp"
#include "storage/filesystem.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace std::chrono_literals;
using namespace duckinfer::media;
using duckinfer::Scheduler;
using duckinfer::storage::StagingDirectory;

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <class T> T require_value(const std::optional<T> & value, const char * message) {
    if (!value) {
        throw std::runtime_error(message);
    }
    return *value;
}

// A step stays in flight until the test explicitly delivers a completion.
class TestExecutor final : public VideoExecutor {
  public:
    VideoCost estimate(const VideoRequest & /*request*/) const override { return cost; }

    bool try_submit(VideoStep step) override {
        if (fail_dispatch) {
            throw std::runtime_error("Dispatch failed");
        }
        if (busy) {
            refused = step.key;
            return false;
        }
        steps.push_back(std::move(step));
        return true;
    }

    std::optional<VideoResult> try_take() noexcept override {
        if (results.empty()) {
            return std::nullopt;
        }
        auto result = std::move(results.front());
        results.pop_front();
        return result;
    }

    void request_stop(const AttemptKey & attempt) noexcept override {
        if (!steps.empty() && attempt == current().attempt) {
            ++stops;
        }
    }

    bool drain() noexcept override {
        ++drains;
        results.clear();
        return safe;
    }

    const StepKey & current() const { return steps.back().key; }

    void progress() { results.push_back(StepCompletion{ current(), Progress{} }); }

    VideoCost               cost{ 7, 3 };
    bool                    busy          = false;
    bool                    fail_dispatch = false;
    bool                    safe          = true;
    int                     stops         = 0;
    int                     drains        = 0;
    std::optional<StepKey>  refused;
    std::vector<VideoStep>  steps;
    std::deque<VideoResult> results;
};

// Files contain a sentinel only. Use the real staging guard to verify cleanup after late results.
class TestFiles final : public ArtifactStore {
  public:
    StagedOutput stage() const {
        auto output = std::make_unique<StagingDirectory>(root.path(), "pending-");
        std::ofstream(output->path() / "marker") << 'x';
        return output;
    }

    Artifact publish(StagingDirectory & staged) override {
        if (fail_publish) {
            throw std::runtime_error("Publication failed");
        }
        const auto id = "output-" + std::to_string(++published);
        if (const auto error = staged.publish(root.path() / id)) {
            throw std::system_error(error);
        }
        return { id, "application/octet-stream", 1 };
    }

    void discard(const std::string & id) noexcept override {
        try {
            std::error_code error;
            if (std::filesystem::remove_all(root.path() / id, error) > 0 && !error) {
                ++discarded;
            }
        } catch (const std::exception &) {
            // The cleanup assertion checks that exactly one successful discard was recorded.
            discarded = -1;
        }
    }

    StagingDirectory root{ std::filesystem::temp_directory_path(), "duckinfer-media-" };
    int              published    = 0;
    int              discarded    = 0;
    bool             fail_publish = false;
};

struct Fixture {
    explicit Fixture(
        VideoPolicy policy = VideoPolicy::IdleOnly,
        Duration    quiet  = 0s,
        JobLimits   limits = { 2, 16, 60s, 30s }
    ) :
        jobs(limits),
        manager(jobs, files, memory, worker, policy, quiet) {}

    JobId submit(std::string prompt) {
        const auto   result = manager.submit({ std::move(prompt) }, now);
        const auto & queued = std::get<JobRecord>(result);
        expect(queued.state == JobState::Queued, "Admission bypassed the queue");
        return queued.id;
    }

    JobRecord get(const JobId & id) const { return std::get<JobRecord>(manager.status(id, now)); }

    MediaTurn advance(ChatDemand chat = ChatDemand::Quiet) { return manager.advance(now, chat); }

    TimePoint           now;
    TestExecutor        worker;
    TestFiles           files;
    JobStore            jobs;
    DeviceMemoryManager memory{ 10 };
    MediaJobManager     manager;
};

void job_transition_rules() {
    using enum JobState;
    const auto check = [](JobState from, std::initializer_list<JobState> allowed) {
        for (const auto to :
             { Queued, Running, Paused, Cancelling, Cancelled, Succeeded, Failed }) {
            const bool expected = std::ranges::find(allowed, to) != allowed.end();
            expect(
                JobLifecycle::can_transition(from, to) == expected,
                "Unexpected video job transition"
            );
        }
    };
    check(Queued, { Running, Cancelled, Failed });
    check(Running, { Paused, Cancelling, Succeeded, Failed });
    check(Paused, { Running, Cancelling, Failed });
    check(Cancelling, { Cancelled, Failed });
    check(Cancelled, {});
    check(Succeeded, {});
    check(Failed, {});

    JobLifecycle job;
    job.transition(Running);
    job.record_progress();
    job.transition(Paused);
    const auto revision = job.revision();
    expect(!job.try_transition(Succeeded), "A paused job published output");
    job.transition(Paused);
    expect(job.state() == Paused && job.revision() == revision, "Rejected move changed a job");
    job.transition(Cancelling);
    job.transition(Cancelled);
    try {
        job.transition(Running);
    } catch (const std::logic_error &) {
        expect(
            job.state() == Cancelled && job.revision() == revision + 2,
            "Invalid restart changed a terminal job"
        );
        return;
    }
    throw std::runtime_error("Restarted a cancelled video");
}

void cancel_before_success() {
    Fixture    f(VideoPolicy::IdleOnly, 0s, { 1, 8, 60s, 30s });
    const auto a = f.submit("A");
    f.advance();
    const auto first = f.worker.current();
    const auto b     = f.submit("B");
    expect(
        std::holds_alternative<Busy>(f.manager.submit({ "C" }, f.now)),
        "Exceeded waiting capacity"
    );
    const auto cancelled = std::get<JobRecord>(f.manager.cancel(b, f.now));
    expect(cancelled.state == JobState::Cancelled, "Queued job did not release its place");
    f.manager.cancel(b, f.now);
    expect(
        f.get(b).revision == cancelled.revision && f.worker.stops == 0,
        "Repeated queued cancel changed state"
    );
    const auto c = f.submit("C");

    // Success is already in the mailbox when the engine handles the cancel command.
    f.worker.results.push_back(StepCompletion{ first, f.files.stage() });
    f.manager.cancel(a, f.now);
    f.manager.cancel(a, f.now);
    expect(
        f.get(a).state == JobState::Cancelling && f.worker.stops == 1,
        "Running cancel was not idempotent"
    );
    expect(
        f.memory.charged_bytes() == 10 && f.worker.steps.size() == 1,
        "Cancel returned capacity before drain"
    );
    f.advance();
    const auto terminal = f.get(a);
    expect(
        terminal.state == JobState::Cancelled && !terminal.output,
        "Late success won cancellation"
    );
    expect(
        f.files.published == 0 && std::filesystem::is_empty(f.files.root.path()),
        "Leaked cancelled output"
    );
    expect(
        f.worker.steps.size() == 2 && f.worker.current().attempt.job == c,
        "C did not take B's place"
    );

    f.worker.results.push_back(StepCompletion{ first, f.files.stage() });
    f.worker.results.push_back(Stopped{ first.attempt });
    f.worker.results.push_back(UnsafeDrain{ first.attempt });
    f.advance();
    expect(
        f.get(a).revision == terminal.revision && f.get(c).state == JobState::Running,
        "Stale result changed a job"
    );
    expect(f.files.published == 0 && f.memory.charged_bytes() == 10, "A released C's capacity");
    f.worker.results.push_back(StepCompletion{ f.worker.current(), f.files.stage() });
    const auto done    = f.advance();
    const auto success = f.get(c);
    expect(
        success.state == JobState::Succeeded && success.output && success.output->bytes == 1,
        "C lost its output"
    );
    expect(f.files.published == 1 && f.memory.charged_bytes() == 0, "Incorrect final release");
    expect(
        std::filesystem::exists(
            f.files.root.path() / require_value(success.output, "No published output").id / "marker"
        ),
        "Published file missing"
    );
    f.manager.cancel(c, f.now);
    expect(
        f.get(c).revision == success.revision && done.next_wake == f.now + 30s,
        "Terminal record changed"
    );
    f.now += 30s;
    f.advance();
    expect(
        std::holds_alternative<Missing>(f.manager.status(c, f.now)),
        "Expired record remained visible"
    );
    expect(
        f.files.discarded == 1 && std::filesystem::is_empty(f.files.root.path()),
        "Expired files remained"
    );
}

void yield_to_chat_at_step_twelve() {
    Fixture    f(VideoPolicy::IdleOnly, 5s);
    Scheduler  chat(Scheduler::Mode::BatchedDecode);
    const auto turn = [&] {
        return f.advance(chat.empty() ? ChatDemand::Quiet : ChatDemand::Pending);
    };
    const auto id = f.submit("Long video");
    expect(
        turn().next_wake == f.now + 5s && f.worker.steps.empty(),
        "Skipped initial quiet period"
    );
    f.now += 5s;
    turn();
    for (int completed = 1; completed < 12; ++completed) {
        f.worker.progress();
        turn();
    }
    const auto step = f.worker.current();
    expect(
        step.step == 12 &&
            require_value(f.worker.steps.front().start, "Missing start prompt").prompt ==
                "Long video",
        "Wrong step or prompt"
    );
    const auto slot = require_value(chat.submit(), "Chat admission failed");
    expect(
        turn().chat_gate == ChatGate::Wait && f.memory.charged_bytes() == 10,
        "Chat ran before step 12 drained"
    );
    f.worker.progress();
    expect(
        turn().chat_gate == ChatGate::Run && f.get(id).state == JobState::Paused,
        "Pending chat did not pause video"
    );
    expect(
        f.get(id).completed_steps == 12 && f.memory.charged_bytes() == 7,
        "Pause lost state or held workspace"
    );
    const auto paused_revision = f.get(id).revision;
    expect(chat.next().prefill(), "Chat could not prefill");
    chat.start_prefill(slot);
    chat.keep_running(slot);
    f.now += 6s;
    expect(
        turn().chat_gate == ChatGate::Run && !chat.next().prefill() && f.worker.steps.size() == 12,
        "Running chat lost priority"
    );
    expect(chat.retire(slot, Scheduler::RequestState::Finished), "Failed to finish chat");
    expect(turn().next_wake == f.now + 5s, "Did not restart quiet timer");
    f.now += 4s;
    turn();
    expect(f.worker.steps.size() == 12, "Video resumed too early");
    expect(f.get(id).revision == paused_revision, "Repeated pause changed the job revision");
    f.now += 1s;
    turn();
    expect(f.get(id).revision == paused_revision + 1, "Resume did not advance the revision once");
    expect(
        f.worker.current() == StepKey{ step.attempt, 13 } && !f.worker.steps.back().start,
        "Video restarted"
    );
    expect(f.memory.charged_bytes() == 10, "Resume did not reserve scratch again");
    f.worker.results.push_back(StepCompletion{ step, f.files.stage() });
    turn();
    expect(
        f.get(id).completed_steps == 12 && f.files.published == 0 && f.memory.charged_bytes() == 10,
        "Duplicate step 12 completed step 13"
    );
    f.worker.progress();
    f.advance(ChatDemand::Pending);
    f.manager.cancel(id, f.now);
    expect(
        f.memory.charged_bytes() == 7 && f.worker.stops == 1,
        "Paused cancel released resident memory"
    );
    f.worker.results.push_back(Stopped{ step.attempt });
    f.advance();
    expect(
        f.get(id).state == JobState::Cancelled && f.memory.charged_bytes() == 0,
        "Paused stop did not drain"
    );
}

void retry_without_losing_the_prompt() {
    Fixture    f;
    const auto a = f.submit("First");
    const auto b = f.submit("Second");
    {
        const auto pressure = f.memory.reserve_step(1);
        const auto turn     = f.advance();
        expect(
            turn.next_wake > f.now && turn.next_wake < f.now + 60s,
            "No retry timer for memory pressure"
        );
        expect(
            f.memory.charged_bytes() == 1 && f.worker.steps.empty(),
            "Partial start grant leaked"
        );
        f.now = require_value(turn.next_wake, "No reservation retry");
    }
    f.worker.busy    = true;
    const auto retry = f.advance();
    expect(
        f.memory.charged_bytes() == 0 && f.get(a).state == JobState::Queued,
        "Refusal leaked a grant"
    );
    const auto stale = require_value(f.worker.refused, "No refused step");
    f.now            = require_value(retry.next_wake, "No worker retry");
    f.worker.busy    = false;
    f.advance();
    const auto first = f.worker.current();
    expect(
        first.attempt.job == a && first.attempt != stale.attempt,
        "Retry reused the refused key or reordered jobs"
    );
    expect(
        require_value(f.worker.steps.front().start, "Missing start prompt").prompt == "First",
        "Worker refusal lost the prompt"
    );
    f.worker.results.push_back(StepCompletion{ stale, f.files.stage() });
    f.advance();
    expect(f.files.published == 0 && f.memory.charged_bytes() == 10, "Wrong attempt completed A");

    f.worker.progress();
    f.worker.busy = true;
    f.advance();
    expect(
        f.get(a).state == JobState::Paused && f.memory.charged_bytes() == 7,
        "Refused resume released resident state"
    );
    f.worker.busy = false;
    {
        const auto pressure = f.memory.reserve_step(2);
        f.advance();
        expect(
            f.worker.steps.size() == 1 && f.memory.charged_bytes() == 9,
            "Resume bypassed memory pressure"
        );
    }
    f.advance();
    expect(f.worker.current() == StepKey{ first.attempt, 2 }, "Retry skipped a step");
    f.worker.results.push_back(StepCompletion{
        f.worker.current(),
        Failure{ JobError::EncodeFailed },
    });
    f.advance();
    expect(
        f.get(a).state == JobState::Failed && f.get(a).error_code == JobError::EncodeFailed,
        "Lost worker error"
    );
    expect(f.worker.current().attempt.job == b, "Failure blocked the next job");
}

void deadlines_and_coalesced_wakes() {
    Fixture    f;
    const auto running = f.submit("Running");
    f.advance();
    const auto queued = f.submit("Queued");
    const auto key    = f.worker.current();
    f.now += 60s;
    f.advance();
    expect(
        f.get(queued).state == JobState::Failed && f.get(queued).error_code == JobError::Timeout,
        "Queued timeout missed"
    );
    expect(
        f.get(running).state == JobState::Cancelling && f.worker.stops == 1,
        "Deadline skipped safe stop"
    );
    f.manager.cancel(running, f.now);
    f.worker.progress();
    f.worker.results.push_back(Stopped{ key.attempt });
    f.advance();
    expect(
        f.get(running).state == JobState::Failed && f.get(running).error_code == JobError::Timeout,
        "Coalesced stop was missed or cancel overwrote timeout"
    );
    expect(
        f.memory.charged_bytes() == 0 && f.worker.stops == 1,
        "Timed out twice or leaked memory"
    );

    const auto fresh = f.submit("Fresh");
    f.advance();
    for (int i = 0; i < 20; ++i) {
        f.worker.results.push_back(Stopped{ key.attempt });
    }
    f.worker.progress();
    const auto turn = f.advance();
    expect(
        turn.next_wake == f.now && turn.chat_gate == ChatGate::Wait,
        "A long mailbox must yield and wake again immediately"
    );
    while (!f.worker.results.empty()) {
        const auto count = f.worker.results.size();
        f.advance();
        expect(f.worker.results.size() < count, "Mailbox stopped draining");
    }
    expect(
        f.get(fresh).completed_steps == 1 && f.worker.current().step == 2,
        "Lost completion behind stale events"
    );
}

void stop_acknowledgement_deadline() {
    for (const auto policy : { VideoPolicy::IdleOnly, VideoPolicy::Dedicated }) {
        Fixture    f(policy);
        const auto id = f.submit("No acknowledgement");
        f.advance();
        const auto key = f.worker.current();
        f.manager.cancel(id, f.now);
        const auto deadline = f.now + 5s;
        f.now += 4s;
        f.manager.cancel(id, f.now);
        const auto waiting = f.advance(ChatDemand::Pending);
        const bool shared  = policy == VideoPolicy::IdleOnly;
        expect(
            waiting.next_wake == deadline && f.worker.stops == 1,
            "Repeated cancel extended the deadline"
        );
        expect(
            waiting.chat_gate == (shared ? ChatGate::Wait : ChatGate::Run),
            "Wrong gate during stop"
        );
        f.now              = deadline;
        const auto expired = f.advance(ChatDemand::Pending);
        expect(
            expired.chat_gate == (shared ? ChatGate::Unavailable : ChatGate::Run),
            "Wrong gate after lost stop"
        );
        expect(
            f.memory.quarantined_bytes() == 10 && f.get(id).error_code == JobError::UnsafeDrain,
            "Missing acknowledgement released a lease"
        );
        f.worker.results.push_back(Stopped{ key.attempt });
        f.worker.results.push_back(StepCompletion{ key, f.files.stage() });
        f.advance();
        expect(
            f.memory.charged_bytes() == 10 && f.worker.results.empty() &&
                std::filesystem::is_empty(f.files.root.path()),
            "Late result restored leaked capacity or published output"
        );
        f.now += 30s;
        expect(
            std::holds_alternative<Missing>(f.manager.status(id, f.now)),
            "Status exposed an expired job"
        );
    }

    Fixture    f;
    const auto id = f.submit("Stop just in time");
    f.advance();
    f.manager.cancel(id, f.now);
    f.now += 5s;
    // A full turn of stale results can hide a stop that is already in the mailbox.
    for (int i = 0; i < 20; ++i) {
        f.worker.results.push_back(Stopped{ { "older-job", 1 } });
    }
    f.worker.results.push_back(Stopped{ f.worker.current().attempt });
    auto turn = f.advance(ChatDemand::Pending);
    while (!f.worker.results.empty()) {
        expect(
            turn.chat_gate == ChatGate::Wait && turn.next_wake == f.now,
            "The stop deadline fired before the mailbox was drained"
        );
        const auto count = f.worker.results.size();
        turn             = f.advance(ChatDemand::Pending);
        expect(f.worker.results.size() < count, "Stop acknowledgement stopped draining");
    }
    expect(
        turn.chat_gate == ChatGate::Run && f.get(id).state == JobState::Cancelled &&
            f.memory.charged_bytes() == 0,
        "An acknowledgement ready at the deadline lost to the timer"
    );
}

void fail_closed_on_unsafe_drain() {
    Fixture    f;
    const auto running = f.submit("A");
    f.advance();
    const auto waiting = f.submit("B");
    f.manager.cancel(running, f.now);
    f.worker.results.push_back(UnsafeDrain{ f.worker.current().attempt });
    const auto turn = f.advance(ChatDemand::Pending);
    expect(
        turn.chat_gate == ChatGate::Unavailable &&
            f.get(running).error_code == JobError::UnsafeDrain,
        "Shared device reused after drain failure"
    );
    expect(
        f.get(waiting).state == JobState::Failed && f.worker.steps.size() == 1,
        "Queued job ran on unsafe device"
    );
    expect(
        f.memory.quarantined_bytes() == 10 && f.memory.charged_bytes() == 10,
        "Quarantine returned live bytes"
    );
    expect(
        std::holds_alternative<Reject>(f.manager.submit({ "Blocked" }, f.now)),
        "Unsafe manager accepted more work"
    );
    expect(
        std::holds_alternative<Reject>(f.memory.reserve_step(0)),
        "Poisoned pool granted a lease"
    );
}

void unsafe_step_failure_keeps_leases() {
    for (const bool cancel : { false, true }) {
        Fixture    f;
        const auto id = f.submit("A");
        f.advance();
        if (cancel) {
            f.manager.cancel(id, f.now);
        }
        f.worker.results.push_back(StepCompletion{
            f.worker.current(),
            Failure{ JobError::UnsafeDrain },
        });
        const auto turn = f.advance(ChatDemand::Pending);
        expect(
            turn.chat_gate == ChatGate::Unavailable &&
                f.get(id).error_code == JobError::UnsafeDrain &&
                f.memory.quarantined_bytes() == 10 && f.memory.charged_bytes() == 10,
            "Unsafe step failure released memory or allowed chat to reuse the device"
        );
    }
}

void dispatch_and_publication_errors() {
    Fixture    f;
    const auto large = f.submit("Too large");
    f.worker.cost    = { 8, 3 };
    f.advance();
    expect(
        f.get(large).error_code == JobError::MemoryLimit && f.worker.steps.empty(),
        "Permanent oversize retried"
    );
    f.worker.cost          = { 7, 3 };
    f.worker.fail_dispatch = true;
    const auto failed      = f.submit("Cannot start");
    f.advance();
    expect(
        f.get(failed).error_code == JobError::StartFailed && f.memory.charged_bytes() == 0,
        "Start failure leaked capacity"
    );
    f.worker.fail_dispatch = false;
    const auto live        = f.submit("Cannot resume");
    f.advance();
    f.worker.progress();
    f.worker.fail_dispatch = true;
    f.advance();
    expect(
        f.get(live).state == JobState::Cancelling && f.memory.charged_bytes() == 7,
        "Resume failure leaked scratch"
    );
    f.worker.results.push_back(Stopped{ f.worker.current().attempt });
    f.advance();
    expect(
        f.get(live).error_code == JobError::StepFailed && f.memory.charged_bytes() == 0,
        "Failed resume did not drain"
    );

    f.worker.fail_dispatch = false;
    f.files.fail_publish   = true;
    const auto output      = f.submit("Cannot publish");
    f.advance();
    f.worker.results.push_back(StepCompletion{ f.worker.current(), f.files.stage() });
    f.advance();
    expect(
        f.get(output).error_code == JobError::PublishFailed && !f.get(output).output,
        "Published partial result"
    );
    expect(
        std::filesystem::is_empty(f.files.root.path()) && f.memory.charged_bytes() == 0,
        "Staging or lease leaked"
    );
}

void limits_and_policies() {
    bool invalid = false;
    try {
        const Fixture no_active_slot(VideoPolicy::IdleOnly, 0s, { 2, 2, 60s, 30s });
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    expect(invalid, "Queue limit must leave room for an active record");

    Fixture off(VideoPolicy::Off);
    expect(
        std::holds_alternative<Reject>(off.manager.submit({ "A" }, off.now)),
        "Disabled policy accepted work"
    );
    expect(
        off.advance(ChatDemand::Pending).chat_gate == ChatGate::Run,
        "Disabled video blocked chat"
    );

    Fixture f(VideoPolicy::Dedicated, 10s, { 1, 2, 60s, 30s });
    expect(
        std::holds_alternative<Reject>(f.manager.submit({ "" }, f.now)),
        "Accepted empty prompt"
    );
    expect(
        std::holds_alternative<Missing>(f.manager.cancel("unknown", f.now)),
        "Cancelled an unknown job"
    );
    const auto a = f.submit("A");
    expect(
        f.advance(ChatDemand::Pending).chat_gate == ChatGate::Run && f.worker.steps.size() == 1,
        "Dedicated device stalled"
    );
    const auto b = f.submit("B");
    f.manager.cancel(b, f.now);
    expect(std::holds_alternative<Busy>(f.manager.submit({ "C" }, f.now)), "Exceeded record cap");
    f.now += 30s;
    f.submit("C");
    expect(f.get(a).state == JobState::Running, "History cleanup removed a live job");
    expect(deadline_after(f.now, Duration::max()) == TimePoint::max(), "Deadline overflowed");
}

void shutdown_drains_once() {
    Fixture    f;
    const auto a = f.submit("A");
    f.advance();
    const auto b = f.submit("B");
    f.worker.results.push_back(StepCompletion{ f.worker.current(), f.files.stage() });
    f.manager.shutdown(f.now);
    f.manager.shutdown(f.now);
    expect(
        f.get(a).state == JobState::Cancelled && f.get(b).state == JobState::Cancelled,
        "Shutdown left live jobs"
    );
    expect(
        f.worker.drains == 1 && f.worker.stops == 1 && f.memory.charged_bytes() == 0,
        "Incorrect shutdown ownership"
    );
    expect(std::filesystem::is_empty(f.files.root.path()), "Shutdown leaked undelivered output");
    expect(
        std::holds_alternative<Reject>(f.manager.submit({ "C" }, f.now)),
        "Closed manager accepted a job"
    );
    f.now += 30s;
    expect(
        !f.advance().next_wake && std::holds_alternative<Missing>(f.manager.status(a, f.now)),
        "Shutdown ignored manual time"
    );

    Fixture unsafe;
    unsafe.submit("Unsafe");
    unsafe.advance();
    unsafe.worker.safe = false;
    unsafe.manager.shutdown(unsafe.now);
    expect(
        unsafe.memory.quarantined_bytes() == 10 &&
            unsafe.advance().chat_gate == ChatGate::Unavailable,
        "Unsafe shutdown released capacity"
    );
}

void memory_lease_boundaries() {
    DeviceMemoryManager pool(std::numeric_limits<Bytes>::max());
    expect(
        std::holds_alternative<Reject>(pool.reserve_start({ std::numeric_limits<Bytes>::max(), 1 })
        ),
        "Overflowed combined estimate"
    );
    {
        auto grant     = std::get<StartGrant>(pool.reserve_start({ 7, 3 }));
        grant.resident = std::move(grant.scratch);
        expect(pool.charged_bytes() == 3, "Move assignment leaked the destination charge");
    }
    expect(pool.charged_bytes() == 0, "Moved lease returned twice");
    DeviceMemoryManager empty(0);
    expect(std::holds_alternative<Reject>(empty.reserve_step(1)), "Oversize step was allowed");
    auto zero = std::get<MemoryLease>(empty.reserve_step(0));
    zero.quarantine();
    expect(
        std::holds_alternative<Reject>(empty.reserve_start({ 0, 0 })),
        "Unsafe zero-byte lease allowed device reuse"
    );
}

}  // namespace

int main() {
    try {
        job_transition_rules();
        cancel_before_success();
        yield_to_chat_at_step_twelve();
        retry_without_losing_the_prompt();
        deadlines_and_coalesced_wakes();
        stop_acknowledgement_deadline();
        fail_closed_on_unsafe_drain();
        unsafe_step_failure_keeps_leases();
        dispatch_and_publication_errors();
        limits_and_policies();
        shutdown_drains_once();
        memory_lease_boundaries();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << "Media lifecycle test failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
