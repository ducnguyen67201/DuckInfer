#include "engine/scheduler.hpp"

#include "protocol/messages.hpp"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using duckinfer::Scheduler;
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

// Replay the action order of GenerationManager at f3af369 without a model, clock or transport.
class FakeWorker {
  public:
    explicit FakeWorker(Scheduler::Mode mode) : scheduler_(mode) {}

    Slot submit(char name, std::size_t token_limit, std::size_t fail_at = 0) {
        const auto slot = submit_request(scheduler_);
        expect(requests_.at(slot).name == 0, "A live request lost its slot");
        requests_[slot] = { name, token_limit, fail_at };
        return slot;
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
        std::size_t sequence = 0;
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
            const auto expected = turn.prefill() ? RequestState::Waiting : RequestState::Running;
            expect(
                scheduler_.state(slot) == expected,
                "Turn selected a request in the wrong state"
            );
            trace_ << ' ';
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
    Scheduler  scheduler(Scheduler::Mode::RoundRobin);
    const auto slot    = submit_request(scheduler);
    const auto pending = scheduler.next();
    expect(pending.prefill() && pending.slot_ids().front() == slot, "Expected the waiting prompt");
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
    cannot_run(second);
    for (const auto state :
         { RequestState::Unused, RequestState::Waiting, RequestState::Running }) {
        expect(!scheduler.retire(first, state), "A nonterminal state retired a request");
    }
    const auto prompt = scheduler.next();
    expect(
        prompt.prefill() && prompt.slot_ids().front() == first,
        "Invalid transitions changed queue order"
    );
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
    const auto next = scheduler.next();
    expect(
        next.prefill() && next.slot_ids().front() == second,
        "Reused slot jumped the waiting queue"
    );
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

}  // namespace

int main() {
    try {
        if (MAX_ACTIVE_GENERATIONS >= 4) {
            test_cpu_alternation_and_blocked_admission();
            test_round_robin_arrivals_and_cancellation();
        }
        test_cpu_row_failure_and_idle_block();
        test_round_robin_retry_without_owner();
        test_request_transitions(Scheduler::Mode::BatchedDecode);
        test_request_transitions(Scheduler::Mode::RoundRobin);
        test_shared_slot_limit();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
