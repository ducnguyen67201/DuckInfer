#include "engine/media/h3_video_executor.hpp"

#include "engine/media/device_memory_manager.hpp"
#include "engine/media/job_lifecycle.hpp"
#include "engine/media/job_store.hpp"
#include "engine/media/media_job_manager.hpp"
#include "engine/media/video_executor.hpp"
#include "media_job_fakes.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <optional>
#include <semaphore>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <utility>
#include <variant>

namespace {

using namespace std::chrono_literals;
using namespace duckinfer::media;
using duckinfer::media::test::TestFiles;

constexpr VideoCost COST{ 7, 3 };

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

// A signal orders the two threads. Wall time only bounds a missing wake.
class Signal {
  public:
    void operator()() { ready_.release(); }

    void wait() { expect(ready_.try_acquire_for(4s), "Timed out waiting for H3 worker"); }

    VideoResult take(VideoExecutor & worker) {
        wait();
        auto result = worker.try_take();
        if (!result) {
            throw std::runtime_error("Worker signalled before posting a result");
        }
        return std::move(*result);
    }

  private:
    std::counting_semaphore<> ready_{ 0 };
};

void keyed_steps_and_refusal() {
    TestFiles  files;
    Signal     ready;
    const auto engine = std::this_thread::get_id();
    int        starts = 0;
    const auto start  = [&](const VideoRequest & request) {
        const auto thread = std::this_thread::get_id();
        expect(thread != engine && request.prompt == "rain", "Wrong start thread or prompt");
        ++starts;
        return [&, thread, step = 0](std::stop_token stop) mutable -> std::optional<StagedOutput> {
            expect(thread == std::this_thread::get_id(), "Attempt moved between threads");
            expect(stop.stop_possible() && !stop.stop_requested(), "Stale stop reached attempt");
            if (++step == 1) {
                return std::nullopt;
            }
            return files.stage();
        };
    };
    H3VideoExecutor  worker(COST, start, std::ref(ready));
    const AttemptKey attempt{ "train", 1 };
    const VideoStep  first{ { attempt, 1 }, VideoRequest{ "rain" } };
    const VideoStep  second{ { attempt, 2 }, std::nullopt };
    expect(
        !worker.try_submit({ first.key, std::nullopt }) && !worker.try_submit(second) &&
            !worker.try_submit({ second.key, first.start }),
        "Accepted a missing or misplaced start"
    );
    expect(worker.try_submit(first), "Refusal changed the available slot");
    ready.wait();
    expect(!worker.try_submit(second), "Overwrote unread progress");
    auto result = worker.try_take();
    if (!result) {
        throw std::runtime_error("Lost the first step");
    }
    const auto & progress = std::get<StepCompletion>(*result);
    expect(
        progress.key == first.key && std::holds_alternative<Progress>(progress.outcome) &&
            !worker.try_take(),
        "Wrong or duplicate progress"
    );

    worker.request_stop({ "train", 2 });
    worker.request_stop({ "other", 1 });
    expect(
        !worker.try_submit(first) && !worker.try_submit({ second.key, first.start }) &&
            !worker.try_submit({ { attempt, 3 }, std::nullopt }) &&
            !worker.try_submit({ { { "other", 1 }, 2 }, std::nullopt }) &&
            !worker.try_submit({ { { "train", 2 }, 2 }, std::nullopt }),
        "Accepted a stale, skipped or foreign step"
    );
    expect(worker.try_submit(second), "Refusal consumed the resume grant");
    auto done = std::get<StepCompletion>(ready.take(worker));
    expect(
        done.key == second.key && std::get<StagedOutput>(done.outcome) && starts == 1 &&
            files.published == 0,
        "Worker restarted or published the attempt"
    );
    expect(!worker.try_submit(first) && !worker.try_submit(second), "Replayed a retired attempt");
}

void idle_pause_resume_and_publication() {
    TestFiles  files;
    Signal     ready;
    const auto start = [&](const VideoRequest &) {
        return [&, first = true](std::stop_token) mutable -> std::optional<StagedOutput> {
            if (std::exchange(first, false)) {
                return std::nullopt;
            }
            return files.stage();
        };
    };
    H3VideoExecutor     worker(COST, start, std::ref(ready));
    DeviceMemoryManager memory(10);
    JobStore            jobs({ 2, 8, 60s });
    MediaJobManager     manager(jobs, files, memory, worker, VideoPolicy::IdleOnly, 5s);
    TimePoint           now{};
    const auto          submit = [&] {
        return std::get<JobRecord>(manager.submit({ "rain" }, now)).id;
    };
    const auto turn = [&](ChatDemand demand = ChatDemand::Quiet) {
        return manager.advance(now, demand);
    };
    const auto id     = submit();
    const auto queued = submit();
    expect(
        std::get<JobRecord>(manager.cancel(queued, now)).state == JobState::Cancelled,
        "Queued cancellation needed worker acknowledgement"
    );
    expect(turn().next_wake == now + 5s, "Skipped the initial quiet period");
    now += 5s;
    expect(
        turn().chat_gate == ChatGate::Wait && memory.charged_bytes() == 10,
        "First step did not reserve both leases"
    );
    ready.wait();
    expect(
        turn(ChatDemand::Pending).chat_gate == ChatGate::Run && memory.charged_bytes() == 7,
        "Chat did not regain scratch after progress"
    );
    const auto paused = std::get<JobRecord>(manager.status(id, now));
    expect(
        paused.state == JobState::Paused && paused.completed_steps == 1,
        "Lost the paused cursor"
    );
    expect(turn().next_wake == now + 5s, "Quiet interval did not restart");
    now += 5s;
    expect(
        turn().chat_gate == ChatGate::Wait && memory.charged_bytes() == 10,
        "Resume did not reacquire scratch"
    );
    ready.wait();
    expect(
        files.published == 0 && !std::filesystem::is_empty(files.root.path()),
        "Expected a private result before engine collection"
    );
    turn();
    const auto done = std::get<JobRecord>(manager.status(id, now));
    expect(
        done.state == JobState::Succeeded && done.completed_steps == 2 && done.output &&
            files.published == 1 && memory.charged_bytes() == 0,
        "Engine did not publish the resumed attempt exactly once"
    );

    // The next final result is already staged when the engine receives cancellation.
    const auto late = submit();
    turn();
    ready.wait();
    turn();
    ready.wait();
    manager.cancel(late, now);
    turn();
    const auto cancelled = std::get<JobRecord>(manager.status(late, now));
    expect(
        cancelled.state == JobState::Cancelled && !cancelled.output && files.published == 1 &&
            memory.charged_bytes() == 0,
        "A late staged output won cancellation"
    );
    now += 1h;
    turn();
    expect(
        files.discarded == 1 && std::filesystem::is_empty(files.root.path()),
        "A staged or expired output leaked"
    );
}

void stop_between_steps() {
    Signal             ready;
    std::weak_ptr<int> resident;
    const auto         start = [&](const VideoRequest &) {
        auto state = std::make_shared<int>(0);
        resident   = state;
        return [state](std::stop_token) {
            ++*state;
            return std::nullopt;
        };
    };
    H3VideoExecutor worker(COST, start, std::ref(ready));
    for (const bool paused : { true, false }) {
        const AttemptKey key{ "train", paused ? 1U : 2U };
        expect(worker.try_submit({ { key, 1 }, VideoRequest{ "rain" } }), "Start refused");
        ready.wait();
        if (paused) {
            expect(worker.try_take().has_value(), "Missing progress before pause");
        }
        expect(!resident.expired(), "Released state before the stop");
        worker.request_stop(key);
        worker.request_stop(key);
        const auto stopped = std::get<Stopped>(ready.take(worker));
        expect(
            stopped.attempt == key && resident.expired() && !worker.try_take(),
            "Stop did not release paused state exactly once"
        );
    }
}

void stop_during_step(bool shutdown) {
    TestFiles  files;
    Signal     entered;
    Signal     ready;
    bool       saw_stop = false;
    const auto start    = [&](const VideoRequest &) {
        return [&](std::stop_token stop) -> std::optional<StagedOutput> {
            auto               output = files.stage();
            Signal             cancelled;
            std::stop_callback wake(stop, std::ref(cancelled));
            entered();
            cancelled.wait();
            saw_stop = stop.stop_requested();
            return output;
        };
    };
    H3VideoExecutor  worker(COST, start, std::ref(ready));
    const AttemptKey key{ "train", 1 };
    expect(worker.try_submit({ { key, 1 }, VideoRequest{ "rain" } }), "Start refused");
    entered.wait();
    const VideoStep next{ { { "new", 2 }, 1 }, VideoRequest{ "sun" } };
    expect(
        !worker.try_submit(next) && !worker.try_submit({ { key, 2 }, std::nullopt }),
        "Accepted work during an active step"
    );
    if (shutdown) {
        expect(
            worker.drain() && worker.drain() && !worker.try_submit(next),
            "Drain was unsafe or reopened the worker"
        );
    } else {
        worker.request_stop(key);
        expect(std::get<Stopped>(ready.take(worker)).attempt == key, "Wrong stopped attempt");
    }
    expect(
        saw_stop && !worker.try_take() && std::filesystem::is_empty(files.root.path()),
        "Stop lost the token or leaked a late output"
    );
}

void failure_recovery_and_unread_drain() {
    TestFiles  files;
    Signal     ready;
    const auto start = [&](const VideoRequest & request) -> H3VideoExecutor::Advance {
        if (request.prompt == "start") {
            throw std::runtime_error("Failed to initialize the attempt");
        }
        if (request.prompt == "empty") {
            return {};
        }
        return [&, prompt = request.prompt](std::stop_token) -> std::optional<StagedOutput> {
            if (prompt == "step") {
                throw std::runtime_error("Failed to stage output");
            }
            return files.stage();
        };
    };
    H3VideoExecutor worker(COST, start, [&] {
        ready();
        throw std::runtime_error("Wake transport unavailable");
    });
    std::uint64_t   attempt = 0;
    const auto      submit  = [&](const char * prompt) {
        const StepKey key{ { "train", ++attempt }, 1 };
        expect(worker.try_submit({ key, VideoRequest{ prompt } }), "Worker failed to recover");
        return key;
    };
    const auto fail = [&](const char * prompt, JobError error) {
        const auto key  = submit(prompt);
        const auto done = std::get<StepCompletion>(ready.take(worker));
        expect(
            done.key == key && std::get<Failure>(done.outcome).code == error,
            "Incorrect failure key or code"
        );
    };
    fail("start", JobError::StartFailed);
    fail("empty", JobError::StartFailed);
    fail("step", JobError::StepFailed);
    submit("rain");
    ready.wait();
    expect(!std::filesystem::is_empty(files.root.path()), "No private output to drain");
    expect(
        worker.drain() && !worker.try_take() && std::filesystem::is_empty(files.root.path()),
        "Drain left a pending completion or file"
    );
}

}  // namespace

int main() {
    try {
        keyed_steps_and_refusal();
        idle_pause_resume_and_publication();
        stop_between_steps();
        stop_during_step(false);
        stop_during_step(true);
        failure_recovery_and_unread_drain();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
