#include "engine/kv_cache/kv_block_manager.hpp"

#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <future>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace {

using duckinfer::KVBlockHandle;
using duckinfer::KVBlockManager;
using duckinfer::KVPageStore;

static_assert(!std::is_copy_constructible_v<KVBlockManager::Ready>);

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, const char * message) {
    try {
        operation();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(message);
}

class FakePageStore final : public KVPageStore {
  public:
    FakePageStore() : KVPageStore(16, 3, 1024, "test") {}

    void bind(KVBlockHandle block) override {
        auto & slot = bindings.at(block.id);
        expect(!slot, "Bound an occupied page");
        if (++bind_calls == fail_on_call) {
            throw std::bad_alloc();
        }
        slot = block;
        ++allocated;
    }

    void unbind(KVBlockHandle block) noexcept override {
        if (block.id >= bindings.size() || bindings[block.id] != block) {
            invalid_release = true;
            return;
        }
        bindings[block.id].reset();
        --allocated;
    }

    std::size_t allocated_pages() const noexcept override { return allocated; }

    std::array<std::optional<KVBlockHandle>, 3> bindings;

    std::size_t fail_on_call    = 0;
    bool        invalid_release = false;

  private:
    std::size_t bind_calls = 0;
    std::size_t allocated  = 0;
};

void test_competing_admissions() {
    const KVBlockManager manager(std::make_unique<FakePageStore>());
    std::barrier         start(2);
    const auto           compete = [&] {
        start.arrive_and_wait();
        return manager.reserve(17);
    };
    auto contender = std::async(std::launch::async, compete);
    auto winner    = compete();
    auto other     = contender.get();
    if (std::holds_alternative<KVBlockManager::Wait>(winner)) {
        std::swap(winner, other);
    }
    expect(
        std::holds_alternative<KVBlockManager::Ready>(winner) &&
            std::holds_alternative<KVBlockManager::Wait>(other),
        "Two contenders for the same credits must produce one Ready and one Wait"
    );
    expect(
        std::holds_alternative<KVBlockManager::Reject>(manager.reserve(49)),
        "An impossible reservation waited behind active requests"
    );
    const auto usage = manager.usage();
    expect(
        usage.credited_pages == 2 && usage.leased_pages == 0 && usage.allocated_pages == 0,
        "Admission charged the wrong credits or allocated before prefill"
    );
    std::get<KVBlockManager::Ready>(winner).lease.reset();
    expect(
        std::holds_alternative<KVBlockManager::Ready>(manager.reserve(48)),
        "Cancellation before prefill did not restore the full budget"
    );
}

void test_reader_attaches_during_producer_retirement() {
    const KVBlockManager                    manager(std::make_unique<FakePageStore>(), 1024);
    constexpr std::array<std::uint32_t, 17> PROMPT{};
    auto                                    producer = manager.require(16);
    producer->reserve(16);
    producer->publish_prefix(std::span(PROMPT).first(16));
    const auto   block  = producer->block_table().front();
    auto         reader = manager.require(PROMPT.size());
    std::barrier start(2);
    auto         attach = std::async(std::launch::async, [&] {
        start.arrive_and_wait();
        return reader->attach_prefix(PROMPT);
    });
    start.arrive_and_wait();
    producer.reset();
    expect(
        attach.get() == 16 && reader->block_table().front() == block,
        "A concurrent retirement invalidated a cached handle"
    );
    reader->reserve(PROMPT.size());
    const auto live = manager.usage();
    expect(
        live.credited_pages == 2 && live.leased_pages == 2 && live.cached_only_pages == 0,
        "Producer retirement changed the reader's page counts"
    );
    reader.reset();
    const auto idle = manager.usage();
    expect(
        idle.credited_pages == 0 && idle.leased_pages == 0 && idle.cached_only_pages == 1,
        "Last reader failed to return a shared page to the idle cache"
    );
}

void test_boundaries_and_handle_identity() {
    const KVBlockManager manager(std::make_unique<FakePageStore>());
    const auto           lease = manager.require(33);

    constexpr std::array<std::pair<std::size_t, std::size_t>, 6> CASES{
        { { 15, 1 }, { 16, 1 }, { 17, 2 }, { 31, 2 }, { 32, 2 }, { 33, 3 } }
    };
    for (const auto & [tokens, pages] : CASES) {
        lease->reserve(tokens);
        expect(lease->block_table().size() == pages, "Wrong block count at a page boundary");
    }
    const auto retired = lease->block_table().back();
    lease->truncate(32);
    lease->reserve(33);
    const auto rebound = lease->block_table().back();
    expect(
        rebound.id == retired.id && rebound.generation != retired.generation &&
            rebound.epoch == retired.epoch,
        "Rebinding a released ID must change its generation within the same epoch"
    );
    const KVBlockManager replacement(std::make_unique<FakePageStore>());
    const auto           fresh = replacement.require(1);
    fresh->reserve(1);
    expect(
        fresh->block_table().front().epoch != retired.epoch,
        "A new manager reused a previous epoch"
    );
}

void test_bind_failure(bool admitted) {
    auto                 pages = std::make_unique<FakePageStore>();
    auto *               store = pages.get();
    const KVBlockManager manager(std::move(pages));
    auto                 lease = admitted ? manager.require(33) : manager.direct();
    lease->reserve(16);
    const auto original = lease->block_table().front();
    const auto before   = manager.usage();
    store->fail_on_call = 3;
    expect_error<std::bad_alloc>(
        [&] {
            lease->reserve(33);
        },
        "A later bind failure was swallowed"
    );
    const auto after = manager.usage();
    expect(
        lease->block_table().size() == 1 && lease->block_table().front() == original &&
            store->bindings.at(original.id) == original,
        "Rollback changed the committed prefix"
    );
    expect(
        after.credited_pages == before.credited_pages && after.leased_pages == 1 &&
            after.allocated_pages == 1,
        "Rollback leaked a partially bound page or changed credits"
    );
    lease->reserve(33);
    expect(manager.usage().leased_pages == 3, "Could not reuse the rolled-back slots");
    lease.reset();
    expect(
        !store->invalid_release && store->allocated_pages() == 0 &&
            manager.usage().credited_pages == 0,
        "Retry released a stale handle or leaked pages"
    );
}

void test_failed_drain_quarantines_pages() {
    auto                 pages = std::make_unique<FakePageStore>();
    auto *               store = pages.get();
    const KVBlockManager manager(std::move(pages));
    auto                 lease           = manager.require(17);
    const auto           pending_request = manager.direct();
    lease->reserve(16);
    const auto pending = lease->block_table().front();
    lease->poison();
    lease->truncate(0);
    lease.reset();
    expect(
        store->bindings.at(pending.id) == pending && manager.usage().leased_pages == 1,
        "A page with unfinished device work was released"
    );
    expect_error<std::runtime_error>(
        [&] {
            pending_request->reserve(1);
        },
        "An existing request bound a new page after a failed drain"
    );
    expect_error<std::runtime_error>(
        [&] {
            static_cast<void>(manager.reserve(1));
        },
        "A poisoned manager accepted a reservation"
    );
    expect_error<std::runtime_error>(
        [&] {
            manager.direct();
        },
        "A direct request bypassed quarantine"
    );
}

}  // namespace

int main() {
    try {
        test_competing_admissions();
        test_reader_attaches_during_producer_retirement();
        test_boundaries_and_handle_identity();
        test_bind_failure(true);
        test_bind_failure(false);
        test_failed_drain_quarantines_pages();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
