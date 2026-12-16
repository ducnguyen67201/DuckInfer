#include "model/cpu/paged_kv_cache.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace {

using duckinfer::KVBlockHandle;
using duckinfer::KVBlockManager;
using duckinfer::KVCapacityBusy;
using duckinfer::model::cpu::CpuPageStore;
using duckinfer::model::cpu::KVRows;
using duckinfer::model::cpu::PagedKVCache;

static_assert(!std::is_copy_constructible_v<PagedKVCache>);
static_assert(!std::is_move_constructible_v<PagedKVCache>);

void expect(bool condition, std::string_view diagnostic) {
    if (!condition) {
        throw std::runtime_error(std::string(diagnostic));
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, std::string_view diagnostic) {
    try {
        operation();
    } catch (const Error &) {
        return;
    }
    throw std::runtime_error(std::string(diagnostic));
}

void expect_rows(
    KVRows                 actual,
    std::span<const float> expected_keys,
    std::span<const float> expected_values,
    std::string_view       diagnostic
) {
    expect(
        std::ranges::equal(actual.keys, expected_keys) &&
            std::ranges::equal(actual.values, expected_values),
        diagnostic
    );
}

void test_rows_cross_page_boundary() {
    constexpr std::size_t LAYERS      = 2;
    constexpr std::size_t ROW_WIDTH   = 2;
    constexpr std::size_t PAGE_TOKENS = 3;
    const KVBlockManager manager(std::make_unique<CpuPageStore>(LAYERS, ROW_WIDTH, PAGE_TOKENS, 3));
    auto                 lease  = manager.direct();
    const auto *         blocks = lease.get();
    PagedKVCache         cache(std::move(lease));
    expect(
        manager.usage().page_bytes == 2 * LAYERS * ROW_WIDTH * PAGE_TOKENS * sizeof(float),
        "Page payload size did not include keys and values for every layer"
    );

    constexpr std::array KEYS{ 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F, 7.0F, 8.0F, 9.0F, 10.0F };
    constexpr std::array VALUES{ 11.0F, 12.0F, 13.0F, 14.0F, 15.0F,
                                 16.0F, 17.0F, 18.0F, 19.0F, 20.0F };
    const std::span      keys(KEYS);
    const std::span      values(VALUES);

    cache.reserve(2);
    cache.append(0, 0, keys.first(4), values.first(4));
    const auto original = cache.read(0, 0, 2);
    cache.reserve(5);
    cache.append(0, 2, keys.subspan(4), values.subspan(4));
    cache.append(1, 0, values.first(4), keys.first(4));

    expect(
        cache.block_table().size() == 2 && manager.usage().leased_pages == 2,
        "A five-token request did not use two pages"
    );
    expect(
        cache.block_table().data() == blocks->block_table().data(),
        "The CPU cache kept a separate copy of the engine block table"
    );
    expect(
        cache.token_count(0) == 5 && cache.token_count(1) == 2,
        "Layer writes did not track their own token counts"
    );
    expect(
        cache.read(0, 0, 2).keys.data() == original.keys.data() &&
            cache.read(0, 0, 2).values.data() == original.values.data(),
        "Growing the request relocated its original KV rows"
    );
    expect_rows(
        cache.read(0, 1, 4),
        keys.subspan(2, 4),
        values.subspan(2, 4),
        "A read did not stop at the physical page boundary"
    );
    expect_rows(
        cache.read(0, 3, 4),
        keys.last(4),
        values.last(4),
        "The next page returned the wrong rows"
    );
    expect_rows(
        cache.read(1, 0, 5),
        values.first(4),
        keys.first(4),
        "The second layer read outside its written rows"
    );
    expect_error<std::out_of_range>(
        [&] {
            static_cast<void>(cache.read(1, 2, 1));
        },
        "A request could read a reserved but unwritten row"
    );
}

void test_shared_prefix_is_read_only() {
    constexpr std::size_t PAGE_TOKENS = 16;
    constexpr std::size_t LAYERS      = 2;

    const std::array<std::uint32_t, PAGE_TOKENS + 1> prompt{};
    const std::vector<float>                         keys(prompt.size(), 1.0F);
    const std::vector<float>                         values(prompt.size(), 2.0F);

    auto                 store         = std::make_unique<CpuPageStore>(LAYERS, 1, PAGE_TOKENS, 4);
    const auto           prefix_budget = store->page_bytes();
    const KVBlockManager manager(std::move(store), prefix_budget);
    auto                 lease    = manager.require(prompt.size());
    auto &               producer = *lease;
    PagedKVCache         first(std::move(lease));
    first.reserve(prompt.size());
    first.append(0, 0, keys, values);
    first.append(1, 0, values, keys);
    producer.publish_prefix(prompt);

    auto hit = manager.require(prompt.size());
    expect(hit->attach_prefix(prompt) == PAGE_TOKENS, "The full page was not shared");
    auto &       reader = *hit;
    PagedKVCache second(std::move(hit));
    auto         suffix = reader.prepare_append(PAGE_TOKENS, 1);
    second.reserve(prompt.size());
    expect(
        first.block_table().front() == second.block_table().front() &&
            first.block_table().back() != second.block_table().back() &&
            suffix.new_blocks().size() == 1 &&
            suffix.new_blocks().front() == second.block_table().back(),
        "Only the prefix may share a block handle"
    );
    for (std::size_t layer = 0; layer < LAYERS; ++layer) {
        const auto from = first.read(layer, 0, PAGE_TOKENS);
        const auto to   = second.read(layer, 0, PAGE_TOKENS);
        expect(
            to.keys.data() == from.keys.data() && to.values.data() == from.values.data(),
            "A shared prefix copied CPU key or value rows"
        );
    }
    constexpr std::array TAIL_KEYS{ 3.0F };
    constexpr std::array TAIL_VALUES{ 4.0F };
    second.append(0, PAGE_TOKENS, TAIL_KEYS, TAIL_VALUES);
    second.append(1, PAGE_TOKENS, TAIL_VALUES, TAIL_KEYS);
    suffix.commit();
    expect_rows(
        first.read(0, PAGE_TOKENS, 1),
        std::span(keys).last(1),
        std::span(values).last(1),
        "A reader overwrote the producer's tail"
    );
    expect_rows(
        second.read(0, PAGE_TOKENS, 1),
        TAIL_KEYS,
        TAIL_VALUES,
        "A reader lost its private tail"
    );

    for (auto * cache : { &first, &second }) {
        cache->truncate(0);
        expect(
            cache->block_table().size() == 1 && cache->token_count(0) == PAGE_TOKENS &&
                cache->token_count(1) == PAGE_TOKENS,
            "Rollback crossed the immutable prefix"
        );
        expect_error<std::invalid_argument>(
            [&] {
                cache->append(0, 0, TAIL_KEYS, TAIL_VALUES);
            },
            "A shared page became writable after rollback"
        );
    }
    expect_rows(
        second.read(0, 0, PAGE_TOKENS),
        std::span(keys).first(PAGE_TOKENS),
        std::span(values).first(PAGE_TOKENS),
        "Rollback changed a shared KV row"
    );
}

void test_pool_capacity_and_page_reuse() {
    constexpr std::array FIRST_KEYS{ 1.0F, 2.0F };
    constexpr std::array FIRST_VALUES{ 3.0F, 4.0F };
    constexpr std::array RETIRED_KEYS{ 5.0F, 6.0F };
    constexpr std::array RETIRED_VALUES{ 7.0F, 8.0F };
    auto                 pages = std::make_unique<CpuPageStore>(1, 1, 2, 3);
    auto *               store = pages.get();
    const KVBlockManager manager(std::move(pages));
    expect(
        manager.usage().allocated_pages == 0 && manager.usage().leased_pages == 0,
        "The pool allocated pages before a reservation"
    );

    {
        PagedKVCache first(manager.direct());
        PagedKVCache other(manager.direct());
        first.reserve(2);
        first.append(0, 0, FIRST_KEYS, FIRST_VALUES);
        other.reserve(2);
        other.append(0, 0, FIRST_VALUES, FIRST_KEYS);
        const auto first_page = first.block_table().front();
        const auto other_page = other.block_table().front();
        expect(first_page.id != other_page.id, "Two live requests leased the same page");

        expect_error<std::length_error>(
            [&] {
                first.reserve(5);
            },
            "A reservation exceeded the pool capacity"
        );
        expect(
            manager.usage().leased_pages == 2 && first.block_table().size() == 1 &&
                first.block_table().front() == first_page,
            "A failed reservation changed the live leases or the request block table"
        );

        KVBlockHandle retired_page{};
        const float * retired_storage = nullptr;
        {
            PagedKVCache retiring(manager.direct());
            retiring.reserve(2);
            retiring.append(0, 0, RETIRED_KEYS, RETIRED_VALUES);
            retired_page    = retiring.block_table().front();
            retired_storage = retiring.read(0, 0, 1).keys.data();
            expect(
                manager.usage().leased_pages == 3,
                "A failed reservation consumed the remaining page"
            );
        }
        expect(manager.usage().leased_pages == 2, "Request retirement did not return its page");

        first.reserve(3);
        const auto table = first.block_table();
        expect(
            table.size() == 2 && table.front() == first_page &&
                table.back().id == retired_page.id && table.back().id != other_page.id,
            "The growing request did not map its next logical block to the reclaimed page"
        );
        expect(
            table.back().generation != retired_page.generation &&
                table.back().epoch == retired_page.epoch,
            "Reusing a page did not give the new binding a fresh generation"
        );
        store->unbind(retired_page);
        expect_error<std::out_of_range>(
            [&] {
                static_cast<void>(first.read(0, 2, 2));
            },
            "The reclaimed page exposed another request's old data"
        );
        first.append(0, 2, std::span(RETIRED_VALUES).first(1), std::span(RETIRED_KEYS).first(1));
        expect(
            first.read(0, 2, 1).keys.data() == retired_storage,
            "Page reuse allocated a new payload"
        );
        expect_rows(
            first.read(0, 0, 2),
            FIRST_KEYS,
            FIRST_VALUES,
            "A failed reservation or page reuse changed live KV"
        );
        expect_rows(
            first.read(0, 2, 2),
            std::span(RETIRED_VALUES).first(1),
            std::span(RETIRED_KEYS).first(1),
            "Reading the reused page included an unwritten row"
        );
        expect_rows(
            other.read(0, 0, 2),
            FIRST_VALUES,
            FIRST_KEYS,
            "Growth changed the adjacent live request's KV"
        );
    }
    expect(manager.usage().leased_pages == 0, "Request destruction left leased pages behind");
    expect(
        manager.usage().allocated_pages == 3,
        "Retirement discarded previously allocated pages instead of retaining them"
    );
}

void test_admission_credits() {
    const KVBlockManager manager(std::make_unique<CpuPageStore>(1, 1, 16, 3));
    expect(
        std::holds_alternative<KVBlockManager::Ready>(manager.reserve(48)),
        "Exactly three pages should fit"
    );
    expect(
        std::holds_alternative<KVBlockManager::Reject>(manager.reserve(0)),
        "An empty request could reserve credits"
    );
    expect(
        std::holds_alternative<KVBlockManager::Reject>(manager.reserve(49)),
        "An impossible request was allowed to wait"
    );
    expect_error<std::invalid_argument>(
        [&] {
            PagedKVCache oversized(manager.require(std::numeric_limits<std::size_t>::max()));
        },
        "Rounding a token budget overflowed the page count"
    );

    {
        PagedKVCache first(manager.require(20));
        expect(
            manager.usage().credited_pages == 2 && manager.usage().leased_pages == 0 &&
                manager.usage().allocated_pages == 0,
            "Admission allocated payload before prefill"
        );
        first.reserve(15);
        expect(
            std::holds_alternative<KVBlockManager::Ready>(manager.reserve(16)),
            "One page should still fit"
        );
        expect(
            std::holds_alternative<KVBlockManager::Wait>(manager.reserve(17)),
            "Admission ignored a request's future page or charged its first page twice"
        );
        expect_error<KVCapacityBusy>(
            [&] {
                PagedKVCache second(manager.require(20));
            },
            "A second reservation overcommitted the pool"
        );
        first.reserve(17);
        expect(
            manager.usage().credited_pages == 2 && manager.usage().leased_pages == 2,
            "Decode charged a reserved page twice"
        );
        expect_error<std::length_error>(
            [&] {
                first.reserve(33);
            },
            "A request exceeded its page credits"
        );
        first.truncate(16);
        expect(
            manager.usage().leased_pages == 1 &&
                std::holds_alternative<KVBlockManager::Wait>(manager.reserve(17)),
            "Rollback gave away a future page"
        );
        first.reserve(17);
    }
    expect(
        manager.usage().credited_pages == 0 && manager.usage().leased_pages == 0 &&
            std::holds_alternative<KVBlockManager::Ready>(manager.reserve(48)),
        "Finishing a request left pages or credits occupied"
    );
    {
        PagedKVCache second(manager.require(20));
        second.reserve(17);
        expect(
            manager.usage().allocated_pages == 2,
            "A later request could not reuse the previous pages"
        );
    }
    {
        PagedKVCache cancelled(manager.require(48));
        expect(
            manager.usage().credited_pages == 3,
            "Expected all three page credits before cancellation"
        );
    }
    expect(
        std::holds_alternative<KVBlockManager::Ready>(manager.reserve(48)),
        "Cancellation before prefill leaked unused credits"
    );
}

void test_direct_requests_share_admission_limit() {
    const KVBlockManager manager(std::make_unique<CpuPageStore>(1, 1, 16, 3));
    PagedKVCache         direct(manager.direct());
    direct.reserve(17);
    expect(
        std::holds_alternative<KVBlockManager::Wait>(manager.reserve(17)),
        "Admission ignored direct page leases"
    );
    direct.truncate(16);
    {
        PagedKVCache admitted(manager.require(32));
        expect_error<std::length_error>(
            [&] {
                direct.reserve(17);
            },
            "Direct growth took a credited page"
        );
        expect(
            direct.block_table().size() == 1 && manager.usage().credited_pages == 3 &&
                manager.usage().leased_pages == 1,
            "A failed direct reservation changed pool accounting"
        );
        admitted.reserve(32);
        admitted.truncate(0);
        expect(
            std::holds_alternative<KVBlockManager::Wait>(manager.reserve(1)),
            "Truncating a live admitted request lost its credits"
        );
    }
    direct.reserve(48);
    direct.truncate(0);
    expect(
        manager.usage().credited_pages == 0 &&
            std::holds_alternative<KVBlockManager::Ready>(manager.reserve(48)),
        "Direct rollback retained page credits"
    );
}

void test_truncation_rolls_back_layers_and_releases_pages() {
    const KVBlockManager manager(std::make_unique<CpuPageStore>(2, 1, 2, 3));
    PagedKVCache         cache(manager.direct());
    constexpr std::array KEYS{ 1.0F, 2.0F, 3.0F, 4.0F, 5.0F };
    constexpr std::array VALUES{ 6.0F, 7.0F, 8.0F, 9.0F, 10.0F };
    const std::span      keys(KEYS);
    const std::span      values(VALUES);

    cache.reserve(5);
    cache.append(0, 0, KEYS, VALUES);
    cache.append(1, 0, keys.first(2), values.first(2));
    cache.truncate(3);
    expect(
        cache.token_count(0) == 3 && cache.token_count(1) == 2,
        "Rollback increased the shorter layer's length"
    );
    expect(
        cache.block_table().size() == 2 && manager.usage().leased_pages == 2,
        "Rollback did not release a page beyond the partial tail"
    );
    expect_rows(
        cache.read(0, 2, 2),
        keys.subspan(2, 1),
        values.subspan(2, 1),
        "Rollback left old rows readable in the retained tail page"
    );

    cache.truncate(2);
    expect(
        cache.token_count(0) == 2 && cache.token_count(1) == 2,
        "Rollback left layer lengths inconsistent"
    );
    expect(
        cache.block_table().size() == 1 && manager.usage().leased_pages == 1,
        "Truncating at a page boundary did not release the next page"
    );
    cache.reserve(3);
    cache.append(0, 2, values.last(1), keys.last(1));
    expect_rows(
        cache.read(0, 2, 1),
        values.last(1),
        keys.last(1),
        "Retry after rollback returned stale KV rows"
    );
    cache.truncate(0);
    expect(
        cache.block_table().empty() && manager.usage().leased_pages == 0 &&
            cache.token_count(0) == 0 && cache.token_count(1) == 0,
        "Truncating the full request left active storage or rows"
    );
}

void test_planned_writes_and_rollback() {
    const KVBlockManager manager(std::make_unique<CpuPageStore>(1, 1, 4, 2));
    auto                 lease  = manager.require(8);
    auto &               blocks = *lease;
    PagedKVCache         cache(std::move(lease));
    constexpr std::array ROWS{ 1.0F, 2.0F, 3.0F, 4.0F };
    const auto           first = std::span(ROWS).first(1);
    {
        auto step = blocks.prepare_append(0, 1);
        cache.reserve(1);
        expect_error<std::invalid_argument>(
            [&] {
                cache.append(0, 0, ROWS, ROWS);
            },
            "A one-token step wrote into the unused capacity of its page"
        );
        cache.append(0, 0, first, first);
        step.commit();
    }
    {
        const auto step = blocks.prepare_append(1, 4);
        cache.reserve(5);
        cache.append(0, 1, ROWS, ROWS);
        cache.truncate(0);
        expect(
            cache.token_count(0) == 1 && step.new_blocks().empty(),
            "Worker rollback discarded previously committed rows"
        );
    }
    expect_rows(cache.read(0, 0, 4), first, first, "Failed step left tentative rows readable");
    auto retry = blocks.prepare_append(1, 1);
    cache.append(0, 1, first, first);
    retry.commit();
    expect(
        cache.token_count(0) == 2 && manager.usage().leased_pages == 1,
        "Retry after rollback leaked a tentative page"
    );
}

void test_invalid_geometry_and_appends() {
    expect_error<std::invalid_argument>(
        [] {
            PagedKVCache cache(nullptr);
        },
        "A CPU request accepted a missing block lease"
    );
    expect_error<std::length_error>(
        [] {
            static_cast<void>(CpuPageStore(2, std::numeric_limits<std::size_t>::max(), 2, 2));
        },
        "A CPU page size overflow went undetected"
    );
    expect_error<std::invalid_argument>(
        [] {
            static_cast<void>(CpuPageStore(1, 0, 2, 2));
        },
        "The pool accepted a zero-width KV row"
    );
    expect_error<std::invalid_argument>(
        [] {
            static_cast<void>(CpuPageStore(1, 2, 0, 2));
        },
        "The pool accepted a zero-token page"
    );

    const KVBlockManager manager(std::make_unique<CpuPageStore>(1, 2, 2, 2));
    PagedKVCache         cache(manager.direct());
    constexpr std::array ROW{ 1.0F, 2.0F };
    constexpr std::array THREE_ROWS{ 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F };
    const auto           partial_row = std::span(ROW).first(1);

    cache.reserve(2);
    expect_error<std::out_of_range>(
        [&] {
            cache.append(1, 0, ROW, ROW);
        },
        "Append accepted an invalid layer"
    );
    expect_error<std::invalid_argument>(
        [&] {
            cache.append(0, 0, ROW, partial_row);
        },
        "Append accepted unequal key and value lengths"
    );
    expect_error<std::invalid_argument>(
        [&] {
            cache.append(0, 0, partial_row, partial_row);
        },
        "Append accepted incomplete token rows"
    );
    expect_error<std::invalid_argument>(
        [&] {
            cache.append(0, 1, ROW, ROW);
        },
        "Append accepted a gap in the cache"
    );
    expect_error<std::invalid_argument>(
        [&] {
            cache.append(0, 0, THREE_ROWS, THREE_ROWS);
        },
        "Append accepted rows past the reserved pages"
    );
    expect(
        cache.token_count(0) == 0 && manager.usage().leased_pages == 1,
        "Invalid appends changed the cache state"
    );
    cache.append(0, 0, ROW, ROW);
    expect_rows(
        cache.read(0, 0, 2),
        ROW,
        ROW,
        "A valid append after invalid operations returned incorrect rows"
    );
}

void test_mixed_length_payload_usage() {
    constexpr std::size_t LAYERS      = 2;
    constexpr std::size_t ROW_WIDTH   = 4;
    constexpr std::size_t PAGE_TOKENS = 16;
    const KVBlockManager manager(std::make_unique<CpuPageStore>(LAYERS, ROW_WIDTH, PAGE_TOKENS, 7));

    const auto append_tokens = [](PagedKVCache & cache, std::size_t token_count) {
        const std::vector<float> keys(token_count * ROW_WIDTH, 1.25F);
        const std::vector<float> values(token_count * ROW_WIDTH, 2.5F);
        cache.reserve(token_count);
        for (std::size_t layer = 0; layer < LAYERS; ++layer) {
            cache.append(layer, 0, keys, values);
        }
    };

    struct PayloadBytes {
        std::size_t live;
        std::size_t leased;
        std::size_t allocated;
    };

    const auto expect_payload = [&](std::string_view                            stage,
                                    std::initializer_list<const PagedKVCache *> requests,
                                    PayloadBytes                                expected) {
        std::size_t live_layer_rows = 0;
        for (const auto * request : requests) {
            for (std::size_t layer = 0; layer < LAYERS; ++layer) {
                live_layer_rows += request->token_count(layer);
            }
        }
        const auto         usage = manager.usage();
        const PayloadBytes actual{
            .live      = live_layer_rows * 2 * ROW_WIDTH * sizeof(float),
            .leased    = usage.leased_pages * usage.page_bytes,
            .allocated = usage.allocated_pages * usage.page_bytes,
        };
        std::cout << "Mixed-length KV " << stage << ": live_token_bytes=" << actual.live
                  << " leased_page_bytes=" << actual.leased
                  << " allocated_page_bytes=" << actual.allocated << '\n';
        expect(
            actual.live == expected.live && actual.leased == expected.leased &&
                actual.allocated == expected.allocated,
            std::string("Unexpected KV payload usage ") + std::string(stage)
        );
    };

    PagedKVCache short_request(manager.direct());
    PagedKVCache partial_page_request(manager.direct());
    append_tokens(short_request, 3);
    append_tokens(partial_page_request, 17);
    {
        PagedKVCache full_page_request(manager.direct());
        PagedKVCache long_request(manager.direct());
        append_tokens(full_page_request, 16);
        append_tokens(long_request, 35);
        expect_payload(
            "before retirement",
            { &short_request, &partial_page_request, &full_page_request, &long_request },
            { .live = 4544, .leased = 7168, .allocated = 7168 }
        );
    }
    expect_payload(
        "after retirement",
        { &short_request, &partial_page_request },
        { .live = 1280, .leased = 3072, .allocated = 7168 }
    );

    PagedKVCache replacement(manager.direct());
    append_tokens(replacement, 49);
    expect_payload(
        "after reuse",
        { &short_request, &partial_page_request, &replacement },
        { .live = 4416, .leased = 7168, .allocated = 7168 }
    );
}

}  // namespace

int main() {
    try {
        test_rows_cross_page_boundary();
        test_shared_prefix_is_read_only();
        test_pool_capacity_and_page_reuse();
        test_admission_credits();
        test_direct_requests_share_admission_limit();
        test_truncation_rolls_back_layers_and_releases_pages();
        test_planned_writes_and_rollback();
        test_invalid_geometry_and_appends();
        test_mixed_length_payload_usage();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
