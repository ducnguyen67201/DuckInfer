#include "engine/kv_cache/prefix_cache.hpp"

#include "model/cacheable_decoder_request.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using duckinfer::PrefixCache;
using duckinfer::model::KVCacheBlock;

constexpr auto BLOCK_TOKENS = PrefixCache::BLOCK_TOKENS;

static_assert(!std::is_copy_constructible_v<PrefixCache::PrefixLease>);

void expect(bool condition, std::string_view diagnostic) {
    if (!condition) {
        throw std::runtime_error(std::string(diagnostic));
    }
}

class FixtureBlock final : public KVCacheBlock {
  public:
    explicit FixtureBlock(std::size_t start_position) : position_(start_position) {}

    std::size_t size_bytes() const override { return sizeof(position_); }

    std::size_t position() const { return position_; }

  private:
    std::size_t position_;
};

std::unique_ptr<const KVCacheBlock> copy_fixture_block(std::size_t position) {
    return std::make_unique<FixtureBlock>(position);
}

std::size_t fixture_block_bytes() {
    return FixtureBlock(0).size_bytes();
}

void test_longest_exact_prefix() {
    PrefixCache                manager(3 * fixture_block_bytes());
    std::vector<std::uint32_t> prompt((2 * BLOCK_TOKENS) + 1, 1);
    std::ranges::fill(std::span(prompt).subspan(BLOCK_TOKENS, BLOCK_TOKENS), 2);
    expect(manager.acquire_prefix(prompt, prompt.size()).blocks().empty(), "An empty cache returned a hit");

    manager.publish_prefill(prompt, copy_fixture_block);
    const auto full_hit = manager.acquire_prefix(prompt, prompt.size());
    expect(full_hit.token_count() == 2 * BLOCK_TOKENS, "The cache did not match both complete blocks");
    expect(dynamic_cast<const FixtureBlock &>(*full_hit.blocks()[1].block).position() == BLOCK_TOKENS,
           "The second block returned the wrong payload");
    expect(manager.acquire_prefix(prompt, (2 * BLOCK_TOKENS) - 1).token_count() == BLOCK_TOKENS,
           "The cache exceeded the caller's reuse cap");
    expect(manager.acquire_prefix(prompt, BLOCK_TOKENS - 1).token_count() == 0, "The cache returned part of a block");

    auto diverged          = prompt;
    diverged[BLOCK_TOKENS] = 3;
    expect(manager.acquire_prefix(diverged, diverged.size()).token_count() == BLOCK_TOKENS,
           "A different second block matched the existing cache");

    auto other_parent = prompt;
    other_parent[0]   = 3;
    manager.publish_prefill(std::span(other_parent).first(BLOCK_TOKENS), copy_fixture_block);
    expect(manager.acquire_prefix(other_parent, other_parent.size()).token_count() == BLOCK_TOKENS,
           "The second block matched despite a different parent");

    manager.publish_prefill(prompt, [](std::size_t) -> std::unique_ptr<const KVCacheBlock> {
        throw std::runtime_error("Publishing an already cached prefix copied data");
    });
}

void test_pins_and_slot_generations() {
    PrefixCache                      manager(2 * fixture_block_bytes());
    const std::vector<std::uint32_t> prefix(2 * BLOCK_TOKENS, 1);
    const std::vector<std::uint32_t> other(BLOCK_TOKENS, 2);
    manager.publish_prefill(prefix, copy_fixture_block);

    PrefixCache::BlockHandle leaf{};
    {
        const auto pinned = manager.acquire_prefix(prefix, prefix.size());
        expect(pinned.blocks().size() == 2, "The published chain is missing");
        leaf = pinned.blocks()[1].handle;
        manager.publish_prefill(other, copy_fixture_block);
        expect(manager.acquire_prefix(other, other.size()).blocks().empty(), "Publication evicted a pinned block");
        expect(manager.acquire_prefix(prefix, prefix.size()).token_count() == prefix.size(),
               "The pinned prefix did not survive pressure");
    }

    manager.publish_prefill(other, copy_fixture_block);
    const auto recycled = manager.acquire_prefix(other, other.size());
    expect(recycled.blocks().size() == 1, "The manager did not reclaim an unpinned slot");
    const auto replacement = recycled.blocks()[0].handle;
    expect(replacement.block_id == leaf.block_id && replacement.generation > leaf.generation,
           "A recycled slot did not advance its generation");
    expect(manager.acquire_prefix(prefix, prefix.size()).token_count() == BLOCK_TOKENS,
           "Eviction broke the retained ancestor or left the evicted leaf reachable");
}

void test_least_recently_used_leaf() {
    PrefixCache                      manager(2 * fixture_block_bytes());
    const std::vector<std::uint32_t> first(BLOCK_TOKENS, 1);
    const std::vector<std::uint32_t> second(BLOCK_TOKENS, 2);
    const std::vector<std::uint32_t> third(BLOCK_TOKENS, 3);
    manager.publish_prefill(first, copy_fixture_block);
    manager.publish_prefill(second, copy_fixture_block);
    expect(manager.acquire_prefix(first, first.size()).token_count() == BLOCK_TOKENS, "The first block was missing");
    manager.publish_prefill(third, copy_fixture_block);
    expect(manager.acquire_prefix(first, first.size()).token_count() == BLOCK_TOKENS, "The newer hit was evicted");
    expect(manager.acquire_prefix(second, second.size()).token_count() == 0, "The oldest leaf was retained");
    expect(manager.acquire_prefix(third, third.size()).token_count() == BLOCK_TOKENS, "The new block was not retained");
}

void test_resident_payload_budget() {
    PrefixCache                      disabled(0);
    PrefixCache                      manager(fixture_block_bytes() - 1);
    const std::vector<std::uint32_t> prompt(BLOCK_TOKENS, 1);
    disabled.publish_prefill(prompt, [](std::size_t) -> std::unique_ptr<const KVCacheBlock> {
        throw std::runtime_error("Disabled caching copied a block");
    });
    expect(!disabled.enabled() && disabled.acquire_prefix(prompt, prompt.size()).blocks().empty(),
           "A zero budget must disable prefix reuse");
    expect(manager.enabled(), "A nonzero budget should enable lookups even when a block cannot fit");
    manager.publish_prefill(prompt, copy_fixture_block);
    expect(manager.acquire_prefix(prompt, prompt.size()).blocks().empty(),
           "The budget did not account for the payload's resident size");
}

}  // namespace

int main() {
    try {
        test_longest_exact_prefix();
        test_pins_and_slot_generations();
        test_least_recently_used_leaf();
        test_resident_payload_budget();
        return EXIT_SUCCESS;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
