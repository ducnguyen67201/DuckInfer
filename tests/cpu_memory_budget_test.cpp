#include "model/cpu/available_memory.hpp"
#include "model/cpu/memory_budget.hpp"
#include "model/cpu/memory_options.hpp"
#include "model/dense_decoder_config.hpp"
#include "protocol/messages.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using duckinfer::model::DenseDecoderConfig;
using duckinfer::model::cpu::estimate_memory_costs;
using duckinfer::model::cpu::MemoryCosts;
using duckinfer::model::cpu::MemoryOptions;
using duckinfer::model::cpu::MemorySnapshot;
using duckinfer::model::cpu::plan_memory;

constexpr std::size_t KIB       = 1024;
constexpr std::size_t MIB       = KIB * 1024;
constexpr std::size_t GIB       = 1024 * MIB;
constexpr std::size_t MAX_BYTES = std::numeric_limits<std::size_t>::max();

void expect(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Error, typename Operation>
void expect_error(Operation operation, std::string_view diagnostic) {
    try {
        operation();
    } catch (const Error & error) {
        expect(
            std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
            error.what()
        );
        return;
    }
    throw std::runtime_error("Expected an error containing " + std::string(diagnostic));
}

void test_issue_examples() {
    const MemorySnapshot host{ 10 * GIB, true, "host" };
    MemoryCosts          costs{ 384 * KIB, 32'768, 0, 2 * GIB };
    const auto           defaults = plan_memory(host, {}, costs);
    expect(
        defaults.complete && defaults.available_bytes == 10 * GIB &&
            defaults.inference_bytes == 8 * GIB && defaults.binding == "memory",
        "Startup must distinguish available RAM from the inference budget"
    );
    expect(defaults.working_bytes == 6 * GIB && defaults.max_pages == 16'384, "Default 80% budget");
    const auto reduced = plan_memory(host, { 600'000, std::nullopt }, costs);
    expect(
        reduced.working_bytes == 4 * GIB && reduced.max_pages == 10'922 &&
            reduced.working_bytes % costs.page_bytes == 256 * KIB,
        "60% must round down to complete pages"
    );
    expect(
        plan_memory(host, { std::nullopt, 4 * GIB }, costs).max_pages == reduced.max_pages,
        "Manual KV ceiling"
    );
    expect(
        plan_memory(host, { 600'000, 8 * GIB }, costs).max_pages == reduced.max_pages,
        "Manual cap raised budget"
    );
    costs.context_pages = 8'192;
    expect(plan_memory(host, {}, costs).max_pages == 8'192, "Tighter context ceiling");
}

void test_scratch_can_bind_before_manual_limit() {
    const MemoryCosts costs{ 100, 4, 0, 0, 1'000 };
    const auto        plan = plan_memory({ 1'500, true, "host" }, { 1'000'000, 250 }, costs);
    expect(
        plan.max_pages == 1 && plan.diagnostics.find("binding=memory") != std::string::npos,
        "A larger manual limit would still leave insufficient runtime space"
    );
}

void test_shared_prefix_budget() {
    constexpr std::size_t PAGE_BYTES  = 384 * KIB;
    constexpr std::size_t ENTRY_BYTES = 256;
    constexpr std::size_t THREE_PAGES = 3 * PAGE_BYTES;
    const MemoryOptions   options{ 1'000'000, std::nullopt };
    MemoryCosts           costs{ PAGE_BYTES, 10, PAGE_BYTES - 1, 0 };

    const auto too_small = plan_memory({ THREE_PAGES, true, "host" }, options, costs);
    expect(
        too_small.max_pages == 3 && too_small.runtime_bytes == 0,
        "A prefix cap smaller than a page needs no index entries"
    );

    costs.prefix_cap_bytes = 2 * PAGE_BYTES;
    const auto exact       = THREE_PAGES + (2 * ENTRY_BYTES);
    const auto cached      = plan_memory({ exact, true, "host" }, options, costs);
    expect(
        cached.max_pages == 3 && cached.runtime_bytes == 2 * ENTRY_BYTES,
        "Shared prefix pages only add the index for retainable pages"
    );
    expect(
        plan_memory({ exact - 1, true, "host" }, options, costs).max_pages == 2,
        "An index entry cannot exceed the inference budget"
    );

    costs.prefix_cap_bytes = MAX_BYTES;
    const auto manual = plan_memory({ 10 * MIB, true, "host" }, { 1'000'000, THREE_PAGES }, costs);
    expect(
        manual.max_pages == 3 && manual.runtime_bytes == 3 * ENTRY_BYTES &&
            manual.binding == "manual",
        "The pool size bounds index growth even with a large prefix cap"
    );
}

void test_missing_and_low_memory() {
    const MemoryCosts    costs{ 64, 12, 0, 48 };
    const MemoryOptions  manual{ 1'000'000, 128 };
    const MemorySnapshot missing{ std::nullopt, false, "unknown" };
    expect_error<std::runtime_error>(
        [&] {
            plan_memory(missing, {}, costs);
        },
        "--cpu-kv-cache-mib"
    );
    const auto fallback = plan_memory(missing, manual, costs);
    expect(
        !fallback.complete && !fallback.available_bytes && !fallback.inference_bytes,
        "Unmeasured RAM and budget should remain unknown"
    );
    expect(
        fallback.max_pages == 2 && fallback.diagnostics.find("warning") != std::string::npos,
        "Missing reading needs a warning and a manual ceiling"
    );
    expect(
        plan_memory({ 113, false, "partial" }, manual, costs).max_pages == 1,
        "Known limit lost during fallback"
    );
    expect(
        plan_memory({ 112, true, "host" }, manual, costs).max_pages == 1,
        "Exact fit for one page"
    );
    for (const auto available : { 0U, 31U, 47U, 111U }) {
        expect_error<std::runtime_error>(
            [&] {
                plan_memory({ available, true, "host" }, manual, costs);
            },
            "one CPU working KV page"
        );
    }
}

void test_estimator() {
    DenseDecoderConfig config{};
    config.layer.hidden_size             = 896;
    config.layer.intermediate_size       = 4'864;
    config.layer.num_attention_heads     = 14;
    config.layer.num_key_value_heads     = 2;
    config.layer.max_position_embeddings = 65;
    config.num_hidden_layers             = 24;
    config.vocab_size                    = 1'024;
    const auto direct                    = estimate_memory_costs(config, 0, false);
    const auto served                    = estimate_memory_costs(config, 0, true);
    const auto cached                    = estimate_memory_costs(config, 64 * MIB, true);
    expect(
        served.page_bytes == 384 * KIB &&
            served.context_pages == 5 * duckinfer::protocol::MAX_ACTIVE_GENERATIONS,
        "Page geometry or per-request context rounding"
    );
    expect(
        served.fixed_runtime > direct.fixed_runtime &&
            served.batch_rows == duckinfer::protocol::MAX_ACTIVE_GENERATIONS &&
            direct.batch_rows == 1,
        "Serving must include the gateway and batch state"
    );
    expect(
        cached.prefix_cap_bytes == 64 * MIB && cached.fixed_runtime == served.fixed_runtime,
        "Prefix sharing must not reserve a separate copy buffer"
    );
    config.num_hidden_layers = MAX_BYTES;
    expect_error<std::overflow_error>(
        [&] {
            estimate_memory_costs(config, 0, false);
        },
        "addressable"
    );
    config.num_hidden_layers         = 24;
    config.layer.num_attention_heads = 0;
    expect_error<std::invalid_argument>(
        [&] {
            estimate_memory_costs(config, 0, false);
        },
        "dimensions"
    );
}

std::size_t exhaustive_limit(const MemoryCosts & costs, std::size_t budget) {
    std::size_t expected = 0;
    for (std::size_t pages = 1; pages <= costs.context_pages; ++pages) {
        const auto rows = std::max(costs.batch_rows, std::min(16 * pages, costs.max_prompt_rows));
        const auto scratch = rows * costs.scratch_per_row;
        const auto storage = pages * (costs.page_bytes + costs.metadata_per_page);
        const auto index   = std::min(pages, costs.prefix_cap_bytes / costs.page_bytes) * 256;
        if (costs.fixed_runtime + scratch + storage + index <= budget) {
            expected = pages;
        }
    }
    return expected;
}

void test_capacity_search() {
    const MemoryCosts unit{ 1, MAX_BYTES, 0, 0 };
    expect(
        plan_memory({ MAX_BYTES, true, "host" }, {}, unit).max_pages == (MAX_BYTES / 5) * 4,
        "Scaling a large reading overflowed"
    );
    // Cross both the point where prompt scratch stops growing and the context limit.
    constexpr std::array PROFILES{
        MemoryCosts{ 8, 15, 0, 3, 1, 2, 45, 5 },
        MemoryCosts{ 9, 7, 20, 7, 3, 1, 3, 5 },
    };
    for (const auto & costs : PROFILES) {
        for (std::size_t available = 64; available <= 800; ++available) {
            const auto expected = exhaustive_limit(costs, available * 4 / 5);
            const auto plan     = [&] {
                return plan_memory({ available, true, "host" }, {}, costs);
            };
            if (expected == 0) {
                expect_error<std::runtime_error>(plan, "one CPU working KV page");
            } else {
                expect(
                    plan().max_pages == expected,
                    "Page search disagrees with exhaustive capacity check"
                );
            }
        }
    }
}

}  // namespace

int main() {
    try {
        test_issue_examples();
        test_scratch_can_bind_before_manual_limit();
        test_shared_prefix_budget();
        test_missing_and_low_memory();
        test_estimator();
        test_capacity_search();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
