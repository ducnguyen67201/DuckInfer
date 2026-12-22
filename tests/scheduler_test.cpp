#include "engine/scheduling/scheduler.hpp"

#include "engine/execution/step.hpp"
#include "engine/scheduling/request_lifecycle.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using duckinfer::GenerationStep;
using duckinfer::PrefillProgress;
using duckinfer::Scheduler;
using duckinfer::StepOperation;
using duckinfer::StepPlan;
using duckinfer::StepResult;
using duckinfer::protocol::MAX_ACTIVE_GENERATIONS;
using Slot         = Scheduler::Slot;
using RequestState = Scheduler::RequestState;

void expect(bool condition, std::string_view message) {
    if (!condition) {
        throw std::runtime_error(std::string(message));
    }
}

Slot submit_request(Scheduler & scheduler) {
    const auto slot = scheduler.submit();
    if (!slot) {
        throw std::runtime_error("A request was rejected with a free engine slot");
    }
    expect(scheduler.state(*slot) == RequestState::Waiting, "New request did not enter Waiting");
    return *slot;
}

// Replay GenerationManager turns without a model, clock or transport.
class FakeWorker {
  public:
    explicit FakeWorker(Scheduler::Mode mode, std::size_t chunk_tokens = 0) :
        scheduler_(mode, chunk_tokens) {}

    Slot submit(char name, std::size_t token_limit, std::size_t fail_at = 0) {
        const auto slot = submit_request(scheduler_);
        expect(requests_.at(slot).name == 0, "A live request lost its slot");
        requests_[slot] = { name, token_limit, fail_at };
        return slot;
    }

    struct Prompt {
        std::size_t uncached_tokens;
        std::size_t token_limit;
    };

    void submit_prompt(char name, Prompt prompt) {
        const auto slot           = submit(name, prompt.token_limit);
        requests_[slot].remaining = prompt.uncached_tokens;
    }

    void cancel(Slot slot) {
        trace_ << "cancel ";
        retire(slot, RequestState::Cancelled);
        trace_ << '\n';
    }

    void advance() { execute(scheduler_.next()); }

    void block_prefill() {
        const auto pending = scheduler_.next();
        expect(
            pending.prefill() && pending.slot_ids().size() == 1,
            "Expected a single waiting request"
        );
        const auto slot = pending.slot_ids().front();
        trace_ << "wait " << requests_.at(slot).name << '\n';
        const auto fallback = scheduler_.blocked();
        expect(scheduler_.state(slot) == RequestState::Waiting, "A blocked prompt left Waiting");
        if (fallback.slot_ids().empty()) {
            trace_ << "fail ";
            retire(slot, RequestState::Failed);
            trace_ << '\n';
            return;
        }
        expect(!fallback.prefill(), "A younger prompt bypassed a blocked prefill");
        execute(fallback);
    }

    void expect_finished(std::string_view expected) {
        if (trace_.str() != expected) {
            throw std::runtime_error(
                "Expected turns and events\n" + std::string(expected) +
                "Actual turns and events\n" + trace_.str()
            );
        }
        expect(scheduler_.empty(), "A retired request still occupies a slot");
        const auto idle = scheduler_.next();
        expect(idle.slot_ids().empty(), "A retired request was selected again");
    }

  private:
    struct Request {
        char        name;
        std::size_t token_limit;
        std::size_t fail_at;
        std::size_t sequence  = 0;
        std::size_t remaining = 1;
    };

    void retire(Slot slot, RequestState outcome) {
        expect(scheduler_.retire(slot, outcome), "A live request could not retire");
        expect(!scheduler_.retire(slot, RequestState::Cancelled), "A request retired twice");
        expect(scheduler_.state(slot) == outcome, "Retirement lost the terminal state");
        trace_ << requests_.at(slot).name;
        requests_[slot] = {};
    }

    void execute(const Scheduler::Turn & turn) {
        expect(!turn.slot_ids().empty(), "Expected work instead of an idle turn");
        expect(!turn.prefill() || turn.slot_ids().size() == 1, "Two prompts shared a prefill");
        trace_ << (turn.prefill() ? "prefill" : "decode");
        for (const auto slot : turn.slot_ids()) {
            auto & request = requests_.at(slot);
            expect(request.name != 0, "Selected a retired request");
            expect(
                turn.prefill() == (request.sequence == 0),
                "Request started twice or skipped prefill"
            );
            if (turn.prefill() && scheduler_.state(slot) == RequestState::Waiting) {
                scheduler_.start_prefill(slot);
            }
            const auto expected = turn.prefill() ? RequestState::Prefilling : RequestState::Running;
            expect(
                scheduler_.state(slot) == expected,
                "Turn selected a request in the wrong state"
            );
            trace_ << ' ';
            const auto cap = turn.prefill_chunk_tokens();
            if (!turn.prefill()) {
                expect(cap == 0, "A decode turn inherited a prefill cap");
            } else if (cap != 0 && request.remaining > cap) {
                request.remaining -= cap;
                trace_ << request.name << '+' << cap;
                continue;
            }
            if (++request.sequence == request.fail_at) {
                trace_ << "fail ";
                retire(slot, RequestState::Failed);
                continue;
            }
            trace_ << request.name << request.sequence;
            if (request.sequence == request.token_limit) {
                trace_ << " done ";
                retire(slot, RequestState::Finished);
            } else {
                scheduler_.keep_running(slot);
                expect(
                    scheduler_.state(slot) == RequestState::Running,
                    "A surviving request left Running"
                );
            }
        }
        trace_ << '\n';
    }

    Scheduler                                   scheduler_;
    std::array<Request, MAX_ACTIVE_GENERATIONS> requests_{};
    std::ostringstream                          trace_;
};

void test_chunked_prefill_turns() {
    FakeWorker worker(Scheduler::Mode::BatchedDecode, 16);
    worker.submit('A', 7);
    worker.advance();
    // B has a 49-token prompt with 16 cached tokens. C ends exactly at the cap.
    worker.submit_prompt('B', { .uncached_tokens = 33, .token_limit = 4 });
    worker.submit_prompt('C', { .uncached_tokens = 32, .token_limit = 1 });
    worker.advance();
    worker.block_prefill();
    for (int turn = 0; turn < 10; ++turn) {
        worker.advance();
    }
    worker.expect_finished(
        "prefill A1\ndecode A2\nwait B\ndecode A3\n"
        "prefill B+16\ndecode A4\nprefill B+16\ndecode A5\nprefill B1\ndecode A6 B2\n"
        "prefill C+16\ndecode A7 done A B3\nprefill C1 done C\ndecode B4 done B\n"
    );
}

void test_cpu_alternation_and_blocked_admission() {
    FakeWorker worker(Scheduler::Mode::BatchedDecode);
    worker.submit('A', 6);
    worker.advance();
    worker.submit('B', 4);
    worker.advance();
    worker.submit('C', 3);
    worker.advance();
    worker.submit('D', 1);
    worker.advance();
    worker.block_prefill();
    worker.block_prefill();
    worker.advance();
    worker.advance();
    worker.advance();
    worker.advance();
    worker.expect_finished(
        "prefill A1\ndecode A2\nprefill B1\ndecode A3 B2\n"
        "wait C\ndecode A4 B3\nwait C\ndecode A5 B4 done B\n"
        "prefill C1\ndecode A6 done A C2\nprefill D1 done D\ndecode C3 done C\n"
    );
}

void test_round_robin_arrivals_and_cancellation() {
    FakeWorker worker(Scheduler::Mode::RoundRobin);
    const auto a = worker.submit('A', 6);
    worker.advance();
    worker.submit('B', 3);
    worker.advance();
    const auto c = worker.submit('C', 2);
    worker.advance();
    worker.submit('D', 2);
    worker.advance();
    worker.block_prefill();
    worker.block_prefill();
    worker.cancel(c);
    worker.advance();
    worker.advance();
    worker.cancel(a);
    worker.advance();
    worker.expect_finished(
        "prefill A1\ndecode A2\nprefill B1\ndecode A3\n"
        "wait C\ndecode B2\nwait C\ndecode A4\ncancel C\n"
        "prefill D1\ndecode B3 done B\ncancel A\ndecode D2 done D\n"
    );
}

void test_cpu_row_failure_and_idle_block() {
    FakeWorker worker(Scheduler::Mode::BatchedDecode);
    worker.submit('A', 4, 3);
    worker.advance();
    worker.submit('B', 3);
    worker.advance();
    worker.advance();
    worker.advance();
    worker.advance();
    worker.submit('C', 1);
    worker.block_prefill();
    worker.submit('D', 1);
    worker.advance();
    worker.expect_finished(
        "prefill A1\ndecode A2\nprefill B1\ndecode fail A B2\ndecode B3 done B\n"
        "wait C\nfail C\nprefill D1 done D\n"
    );
}

void test_round_robin_retry_without_owner() {
    Scheduler  scheduler(Scheduler::Mode::RoundRobin, 16);
    const auto slot    = submit_request(scheduler);
    const auto pending = scheduler.next();
    expect(pending.prefill() && pending.slot_ids().front() == slot, "Expected the waiting prompt");
    expect(pending.prefill_chunk_tokens() == 0, "Round-robin unexpectedly chunked a prompt");
    const auto fallback = scheduler.blocked();
    expect(fallback.slot_ids().empty(), "A blocked single-row prompt should yield an idle turn");
    const auto retry = scheduler.next();
    expect(
        retry.prefill() && retry.slot_ids().front() == slot,
        "An idle turn dropped the waiting prompt"
    );
    expect(
        scheduler.retire(slot, RequestState::Cancelled) && scheduler.empty(),
        "The waiting prompt could not be cancelled"
    );
}

void test_slot_transition_rules() {
    using enum Scheduler::RequestState;
    const auto check = [](RequestState from, std::initializer_list<RequestState> allowed) {
        for (const auto to :
             { Unused, Waiting, Prefilling, Running, Finished, Cancelled, Failed }) {
            const bool expected = std::ranges::find(allowed, to) != allowed.end();
            expect(
                duckinfer::RequestLifecycle::can_transition(from, to) == expected,
                "Unexpected slot transition"
            );
        }
    };
    check(Unused, { Waiting });
    check(Waiting, { Prefilling, Cancelled, Failed });
    check(Prefilling, { Running, Finished, Cancelled, Failed });
    check(Running, { Finished, Cancelled, Failed });
    check(Finished, { Waiting });
    check(Cancelled, { Waiting });
    check(Failed, { Waiting });

    duckinfer::RequestLifecycle request;
    expect(request.try_transition(Waiting), "First submission failed");
    const auto generation = request.generation();
    expect(!request.try_transition(Waiting), "A duplicate submission reused a live slot");
    expect(!request.try_transition(Finished), "Waiting request skipped prefill");
    expect(
        request.state() == Waiting && request.generation() == generation,
        "Invalid transition changed the request identity"
    );
    expect(
        request.try_transition(Cancelled) && request.try_transition(Waiting),
        "A cancelled slot could not be reused"
    );
    expect(request.generation() == generation + 1, "Slot reuse must advance the generation once");
}

void test_request_transitions(Scheduler::Mode mode) {
    Scheduler scheduler(mode);
    expect(scheduler.state(0) == RequestState::Unused, "A new slot already has a request");
    const auto first      = submit_request(scheduler);
    const auto second     = submit_request(scheduler);
    const auto cannot_run = [&](Slot slot) {
        try {
            scheduler.keep_running(slot);
        } catch (const std::logic_error &) {
            return;
        }
        throw std::runtime_error("Invalid move to Running was accepted");
    };
    cannot_run(first);
    cannot_run(second);
    const auto original = scheduler.request_key(first);
    expect(!scheduler.retire(first, RequestState::Finished), "A waiting request skipped prefill");
    expect(scheduler.is_current(original), "Invalid finish released a waiting slot");
    for (const auto state : {
             RequestState::Unused,
             RequestState::Waiting,
             RequestState::Prefilling,
             RequestState::Running,
         }) {
        expect(!scheduler.retire(first, state), "A nonterminal state retired a request");
    }
    const auto prompt = scheduler.next();
    expect(
        prompt.prefill() && prompt.slot_ids().front() == first,
        "Invalid transitions changed queue order"
    );
    expect(prompt.prefill_chunk_tokens() == 0, "Uncapped scheduler limited a prefill");
    scheduler.start_prefill(first);
    expect(
        scheduler.retire(first, RequestState::Finished),
        "A one-token request could not finish at prefill"
    );
    cannot_run(first);
    expect(
        scheduler.state(first) == RequestState::Finished,
        "Retired slot changed state before reuse"
    );
    expect(submit_request(scheduler) == first, "Finished slot was not reusable");
    expect(!scheduler.is_current(original), "New submission reused the prior request identity");
    const auto next = scheduler.next();
    expect(
        next.prefill() && next.slot_ids().front() == second,
        "Reused slot jumped the waiting queue"
    );
    for (const auto outcome : { RequestState::Cancelled, RequestState::Failed }) {
        const auto key = scheduler.request_key(first);
        expect(scheduler.retire(first, outcome), "Waiting request could not retire");
        expect(!scheduler.retire(first, outcome), "Retired a slot twice");
        expect(submit_request(scheduler) == first, "Retired slot could not be reused");
        expect(!scheduler.is_current(key), "Stale request key survived slot reuse");
    }
}

void test_shared_slot_limit() {
    Scheduler                                scheduler(Scheduler::Mode::BatchedDecode);
    std::array<Slot, MAX_ACTIVE_GENERATIONS> slots{};
    for (auto & slot : slots) {
        slot = submit_request(scheduler);
    }
    expect(!scheduler.submit(), "Waiting requests did not count toward the slot limit");
    const auto turn = scheduler.next();
    expect(
        turn.prefill() && turn.slot_ids().size() == 1 && turn.slot_ids().front() == slots.front(),
        "The first prompt lost its place"
    );
    scheduler.start_prefill(slots.front());
    expect(!scheduler.submit(), "A prefilling request did not count toward the slot limit");
    scheduler.keep_running(slots.front());
    expect(!scheduler.submit(), "Running and waiting requests did not share one limit");
    for (const auto slot : { slots.back(), slots.front() }) {
        expect(
            scheduler.retire(slot, RequestState::Cancelled),
            "Could not cancel a full-pool request"
        );
        expect(scheduler.submit() == slot, "The only free slot was unavailable");
        expect(!scheduler.submit(), "Retiring one request freed several slots");
    }
}

StepResult fake_execute(const StepPlan & plan, const std::function<void()> & before_return = {}) {
    StepResult result{ plan.id, {} };
    for (const auto & row : plan.rows) {
        result.rows.push_back({
            row.request,
            row.position,
            row.input.size(),
            GenerationStep{ row.input.back(), false, false },
        });
    }
    if (before_return) {
        before_return();
    }
    return result;
}

void test_prefill_progress_and_cancellation() {
    constexpr std::array<std::uint32_t, 2> CHUNK{ 7, 9 };
    Scheduler                              scheduler(Scheduler::Mode::BatchedDecode, CHUNK.size());
    const auto                             slot      = submit_request(scheduler);
    const auto                             next_slot = submit_request(scheduler);
    const auto                             key       = scheduler.request_key(slot);
    scheduler.start_prefill(slot);
    for (const auto candidate : { slot, next_slot }) {
        try {
            scheduler.start_prefill(candidate);
        } catch (const std::logic_error &) {
            continue;
        }
        throw std::runtime_error("Started another prefill while one was in progress");
    }

    StepPlan plan{ scheduler.begin_step(), { { key, StepOperation::PrefillChunk, 0, CHUNK, {} } } };
    auto     malformed               = plan;
    malformed.rows.front().operation = StepOperation::Decode;
    expect(!scheduler.accept(malformed, fake_execute(malformed)), "Accepted a multi-token decode");
    constexpr std::array<std::uint32_t, 3> OVERSIZED{ 7, 9, 3 };
    malformed.rows.front().operation = StepOperation::Prefill;
    malformed.rows.front().input     = OVERSIZED;
    expect(!scheduler.accept(malformed, fake_execute(malformed)), "Accepted an over-budget prompt");
    auto result = fake_execute(plan);
    expect(!scheduler.accept(plan, result), "Accepted a token before the last prompt slice");
    result.rows.front().outcome = PrefillProgress{};
    expect(scheduler.accept(plan, result), "Rejected prompt progress");
    expect(!scheduler.accept(plan, result), "Committed prompt progress twice");
    expect(scheduler.state(slot) == RequestState::Prefilling, "Partial prefill lost its state");

    const auto resume = scheduler.next();
    expect(resume.prefill() && resume.slot_ids().front() == slot, "Idle or out-of-order resume");
    expect(scheduler.request_key(slot) == key, "Resuming changed request identity");
    plan.id = scheduler.begin_step();
    plan.rows.front().position += CHUNK.size();
    expect(!scheduler.accept(plan, result), "Stale progress advanced another chunk");
    result.id                    = plan.id;
    result.rows.front().position = plan.rows.front().position;
    expect(scheduler.accept(plan, result), "Second chunk was rejected");
    expect(scheduler.retire(slot, RequestState::Cancelled), "Could not cancel before publish");
    expect(submit_request(scheduler) == slot, "Prefilling slot was not reusable");
    expect(!scheduler.is_current(key), "Cancelled progress can still update the replacement");

    const auto next = scheduler.next();
    expect(next.slot_ids().front() == next_slot, "Cancelled prompt stayed at the queue head");
    scheduler.start_prefill(next_slot);
    const StepPlan final_plan{
        scheduler.begin_step(),
        { { scheduler.request_key(next_slot), StepOperation::Prefill, 0, CHUNK, {} } },
    };
    auto final                 = fake_execute(final_plan);
    final.rows.front().outcome = PrefillProgress{};
    expect(!scheduler.accept(final_plan, final), "Final prefill lost its sample");
    expect(
        scheduler.accept(final_plan, fake_execute(final_plan)),
        "Rejected a cap-sized final slice"
    );
}

void test_stale_and_duplicate_results() {
    Scheduler                              scheduler(Scheduler::Mode::RoundRobin);
    const auto                             slot = submit_request(scheduler);
    const auto                             key  = scheduler.request_key(slot);
    constexpr std::array<std::uint32_t, 3> PROMPT{ 7, 9, 11 };
    scheduler.start_prefill(slot);

    const StepPlan plan{
        scheduler.begin_step(),
        { { key, StepOperation::Prefill, 16, PROMPT, {} } },
    };
    const auto result = fake_execute(plan);

    Scheduler      other(Scheduler::Mode::RoundRobin);
    const auto     other_key = other.request_key(submit_request(other));
    const StepPlan other_plan{
        other.begin_step(),
        { { other_key, StepOperation::Prefill, 16, PROMPT, {} } },
    };
    expect(!other.accept(other_plan, result), "Accepted a completion from another engine");

    auto wrong = result;
    ++wrong.rows.front().request.generation;
    expect(!scheduler.accept(plan, wrong), "Accepted another request in the same slot");
    wrong = result;
    ++wrong.rows.front().position;
    expect(!scheduler.accept(plan, wrong), "A mismatched position could advance the request");
    wrong = result;
    --wrong.rows.front().computed;
    expect(!scheduler.accept(plan, wrong), "Partial prefill counted as a full prompt");
    wrong.rows.front().outcome = std::make_exception_ptr(std::runtime_error("sampling failed"));
    expect(!scheduler.accept(plan, wrong), "A sampling failure hid incomplete input rows");
    expect(scheduler.accept(plan, result), "Rejected the valid completion");
    expect(!scheduler.accept(plan, result), "Accepted a completion twice");
    scheduler.keep_running(slot);
    scheduler.keep_running(slot);
    expect(scheduler.request_key(slot) == key, "Rotation changed request identity");

    const StepPlan next{
        scheduler.begin_step(),
        { { key, StepOperation::Decode, 19, std::span(PROMPT).last(1), {} } },
    };
    expect(!scheduler.accept(plan, result), "An old plan displaced the current step");
    wrong    = fake_execute(next);
    wrong.id = plan.id;
    expect(!scheduler.accept(next, wrong), "An old worker result completed the next step");
    expect(scheduler.accept(next, fake_execute(next)), "A stale completion lost a newer step");
}

void test_cancel_during_batch() {
    Scheduler  scheduler(Scheduler::Mode::BatchedDecode);
    const auto a = submit_request(scheduler);
    const auto b = submit_request(scheduler);
    scheduler.start_prefill(a);
    scheduler.keep_running(a);
    scheduler.start_prefill(b);
    scheduler.keep_running(b);
    const auto                             old = scheduler.request_key(a);
    std::vector<std::uint32_t>             first{ 7 };
    constexpr std::array<std::uint32_t, 1> SECOND{ 11 };

    const StepPlan plan{
        scheduler.begin_step(),
        {
            { old, StepOperation::Decode, 32, first, {} },
            { scheduler.request_key(b), StepOperation::Decode, 17, SECOND, {} },
        },
    };
    const auto result = fake_execute(plan, [&] {
        expect(scheduler.retire(a, RequestState::Cancelled), "Cancellation failed during decode");
        std::vector<std::uint32_t>().swap(first);
        expect(!scheduler.is_current(old), "Retired row can still publish");
        expect(submit_request(scheduler) == a, "Could not reuse the cancelled slot");
        expect(!scheduler.is_current(old), "Replacement inherited a stale completion");
    });

    auto wrong = result;
    std::swap(wrong.rows[0], wrong.rows[1]);
    expect(!scheduler.accept(plan, wrong), "Accepted reordered rows");
    wrong.rows.pop_back();
    expect(!scheduler.accept(plan, wrong), "Accepted a missing row");
    expect(scheduler.accept(plan, result), "A cancelled row suppressed a healthy peer");
    std::vector<Slot> published;
    for (const auto & row : result.rows) {
        if (scheduler.is_current(row.request)) {
            published.push_back(row.request.slot);
            scheduler.keep_running(row.request.slot);
        }
    }
    expect(published == std::vector<Slot>{ b }, "The replacement received another request's token");
    expect(scheduler.state(a) == RequestState::Waiting, "A stale result advanced a new request");
}

}  // namespace

int main() {
    try {
        if (MAX_ACTIVE_GENERATIONS >= 4) {
            test_chunked_prefill_turns();
            test_cpu_alternation_and_blocked_admission();
            test_round_robin_arrivals_and_cancellation();
        }
        test_cpu_row_failure_and_idle_block();
        test_round_robin_retry_without_owner();
        test_slot_transition_rules();
        test_request_transitions(Scheduler::Mode::BatchedDecode);
        test_request_transitions(Scheduler::Mode::RoundRobin);
        test_shared_slot_limit();
        test_prefill_progress_and_cancellation();
        test_stale_and_duplicate_results();
        test_cancel_during_batch();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
