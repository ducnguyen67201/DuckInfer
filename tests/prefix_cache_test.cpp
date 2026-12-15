#include "engine/kv_cache/prefix_cache.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using duckinfer::KVBlockHandle;
using duckinfer::KVBlockManager;

constexpr auto        BLOCK      = duckinfer::PrefixCache::BLOCK_TOKENS;
constexpr std::size_t PAGE_BYTES = 1024;

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

class TestStore final : public duckinfer::KVPageStore {
  public:
    explicit TestStore(std::size_t count) :
        KVPageStore(BLOCK, count, PAGE_BYTES, "test"),
        bindings(count) {}

    void bind(KVBlockHandle block) override {
        expect(!bindings.at(block.id), "A page was reused while still bound");
        if (++binds == fail_on_bind) {
            throw std::bad_alloc();
        }
        bindings[block.id] = block;
    }

    void unbind(KVBlockHandle block) noexcept override {
        if (bindings[block.id] != block) {
            bad_release = true;
        }
        bindings[block.id].reset();
    }

    std::size_t allocated_pages() const noexcept override {
        return std::ranges::count_if(bindings, [](const auto & slot) {
            return slot.has_value();
        });
    }

    std::vector<std::optional<KVBlockHandle>> bindings;
    std::size_t                               binds        = 0;
    std::size_t                               fail_on_bind = 0;
    bool                                      bad_release  = false;
};

void publish(const KVBlockManager & manager, std::span<const std::uint32_t> prompt) {
    auto lease = manager.require(prompt.size());
    lease->attach_prefix(prompt);
    lease->reserve(prompt.size());
    lease->publish_prefix(prompt);
}

std::size_t match(const KVBlockManager & manager, std::span<const std::uint32_t> prompt) {
    return manager.require(prompt.size())->attach_prefix(prompt);
}

void test_exact_chains_and_final_token() {
    const KVBlockManager       manager(std::make_unique<TestStore>(6), 4 * PAGE_BYTES);
    std::vector<std::uint32_t> prompt((2 * BLOCK) + 1, 1);
    std::ranges::fill(std::span(prompt).subspan(BLOCK), 2);
    publish(manager, prompt);
    expect(manager.usage().cached_only_pages == 2, "The partial final page was cached");
    for (const auto tokens : { 15U, 16U, 17U, 31U, 32U, 33U }) {
        expect(
            match(manager, std::span(prompt).first(tokens)) == ((tokens - 1) / BLOCK) * BLOCK,
            "A hit skipped the final prompt token or returned a partial page"
        );
    }
    auto other    = prompt;
    other.front() = 3;
    publish(manager, std::span(other).first(BLOCK));
    expect(match(manager, other) == BLOCK, "A suffix from a different parent was reused");
    other        = prompt;
    other[BLOCK] = 4;
    expect(match(manager, other) == BLOCK, "A diverging second block matched");
    publish(manager, std::span(prompt).first(2 * BLOCK));
    expect(manager.usage().prefix_pages == 3, "An exact boundary duplicated a retained page");
}

void test_reader_lifetime_and_eviction() {
    auto                             pages = std::make_unique<TestStore>(4);
    auto *                           store = pages.get();
    const KVBlockManager             manager(std::move(pages), PAGE_BYTES);
    const std::vector<std::uint32_t> a(BLOCK + 1, 1);
    const std::vector<std::uint32_t> b(BLOCK + 1, 2);
    auto                             producer = manager.require(a.size());
    producer->reserve(a.size());
    producer->publish_prefix(a);
    const auto shared = producer->block_table().front();
    auto       reader = manager.require(a.size());
    expect(
        reader->attach_prefix(a) == BLOCK && reader->block_table().front() == shared,
        "A hit must reuse the same generation and page"
    );
    reader->reserve(a.size());
    expect(
        manager.usage().leased_pages == 3 && manager.usage().credited_pages == 4 &&
            manager.usage().cached_only_pages == 0 && store->binds == 3,
        "Sharing must bind one page and preserve both reservations"
    );
    producer.reset();
    publish(manager, b);
    expect(
        store->bindings.at(shared.id) == shared && manager.usage().prefix_pages == 1,
        "Publishing over budget evicted a live reader"
    );
    reader.reset();
    expect(
        manager.usage().leased_pages == 0 && manager.usage().cached_only_pages == 1,
        "The last reader failed to release its active reference"
    );
    publish(manager, b);
    expect(
        match(manager, a) == 0 && match(manager, b) == BLOCK && !store->bad_release,
        "A retired page was still matched or released twice"
    );
}

void test_pressure_and_rebinding() {
    const KVBlockManager             manager(std::make_unique<TestStore>(3), 3 * PAGE_BYTES);
    const std::vector<std::uint32_t> a(BLOCK + 1, 1);
    const std::vector<std::uint32_t> b(BLOCK + 1, 2);
    const std::vector<std::uint32_t> c(BLOCK + 1, 3);
    publish(manager, a);
    auto first = manager.require(a.size());
    first->attach_prefix(a);
    const auto original = first->block_table().front();
    first.reset();
    publish(manager, b);
    publish(manager, std::span(c).first(BLOCK));
    expect(manager.usage().cached_only_pages == 3, "Idle entries did not fill the pool");
    expect(match(manager, a) == BLOCK, "Cannot refresh a cached block");
    manager.require(1)->reserve(1);
    expect(
        match(manager, b) == 0 && match(manager, a) == BLOCK,
        "The least recently used idle leaf survived"
    );
    auto full = manager.require(3 * BLOCK);
    full->reserve(3 * BLOCK);
    const auto replacement =
        std::ranges::find(full->block_table(), original.id, &KVBlockHandle::id);
    expect(
        replacement != full->block_table().end() &&
            replacement->generation != original.generation && manager.usage().prefix_pages == 0 &&
            manager.usage().leased_pages == 3,
        "Idle cache pages blocked a full-pool request or a stale handle survived"
    );
}

void test_allocation_failure_reuses_idle_page() {
    auto                             pages = std::make_unique<TestStore>(2);
    auto *                           store = pages.get();
    const KVBlockManager             manager(std::move(pages), PAGE_BYTES);
    const std::vector<std::uint32_t> prompt(BLOCK, 7);
    publish(manager, prompt);
    const auto old      = store->bindings.front();
    store->fail_on_bind = store->binds + 1;
    auto lease          = manager.require(BLOCK);
    lease->reserve(BLOCK);
    const auto page = lease->block_table().front();
    expect(
        old && page.id == old->id && page.generation != old->generation &&
            manager.usage().prefix_pages == 0,
        "A failed allocation ignored an idle cached page"
    );
}

void test_rollback_and_quarantine() {
    auto                             pages = std::make_unique<TestStore>(4);
    auto *                           store = pages.get();
    const KVBlockManager             manager(std::move(pages), PAGE_BYTES);
    const std::vector<std::uint32_t> prompt((2 * BLOCK) + 1, 9);
    publish(manager, std::span(prompt).first(BLOCK));
    auto reader = manager.require(prompt.size());
    reader->attach_prefix(prompt);
    const auto shared   = reader->block_table().front();
    store->fail_on_bind = store->binds + 2;
    bool failed         = false;
    try {
        reader->reserve(prompt.size());
    } catch (const std::bad_alloc &) {
        failed = true;
    }
    expect(
        failed && reader->block_table().size() == 1 && reader->block_table().front() == shared &&
            manager.usage().leased_pages == 1 && manager.usage().credited_pages == 3,
        "A failed bind damaged the shared prefix or leaked private pages"
    );
    reader->reserve(prompt.size());
    reader->poison();
    reader.reset();
    expect(
        store->bindings.at(shared.id) == shared && manager.usage().leased_pages == 3 &&
            !store->bad_release,
        "Failed device drain released a shared page"
    );
}

void test_disabled_and_subpage_caps() {
    const std::vector<std::uint32_t> prompt(BLOCK + 1, 1);
    for (const auto cap : { std::size_t{ 0 }, PAGE_BYTES - 1 }) {
        const KVBlockManager manager(std::make_unique<TestStore>(2), cap);
        auto                 lease = manager.require(prompt.size());
        expect(
            lease->prefix_enabled() == (cap != 0),
            "Disabled reuse must be distinct from a cache miss"
        );
        lease.reset();
        publish(manager, prompt);
        expect(
            match(manager, prompt) == 0 && manager.usage().prefix_pages == 0 &&
                manager.usage().cached_only_pages == 0,
            "A subpage budget retained data"
        );
    }
}

}  // namespace

int main() {
    try {
        test_exact_chains_and_final_token();
        test_reader_lifetime_and_eviction();
        test_pressure_and_rebinding();
        test_allocation_failure_reuses_idle_page();
        test_rollback_and_quarantine();
        test_disabled_and_subpage_caps();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
