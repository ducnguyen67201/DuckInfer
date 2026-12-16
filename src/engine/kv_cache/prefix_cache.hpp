#ifndef DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP
#define DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>

namespace duckinfer {

// Indexes full prompt pages for exact reuse. The page store owns the KV bytes.
// Callers hold the KVBlockManager lock while looking up or changing entries.
class PrefixCache {
  public:
    static constexpr std::size_t BLOCK_TOKENS = 16;
    using Tokens                              = std::span<const std::uint32_t, BLOCK_TOKENS>;

    // A child extends this prefix by one block. Only idle entries without children can be evicted.
    struct Entry {
        KVBlockHandle block;
        std::size_t   children = 0;
        std::uint64_t last_use = 0;
    };

    PrefixCache()                                = default;
    PrefixCache(const PrefixCache &)             = delete;
    PrefixCache & operator=(const PrefixCache &) = delete;

    std::size_t size() const noexcept { return index_.size(); }

    // Start with a null parent, then pass the previous entry with the next 16 token IDs.
    // A lookup returns nullptr on a miss. Insert only after the page is complete.
    Entry * find(Entry * parent, Tokens tokens);
    Entry * insert(Entry * parent, Tokens tokens, KVBlockHandle block);

    // Remove the least recently used eligible leaf and return its handle to the manager.
    std::optional<KVBlockHandle> evict_leaf(const std::function<bool(KVBlockHandle)> & idle);

  private:
    // The parent distinguishes identical token blocks that follow different prompts.
    // Entry addresses survive rehashing, and leaf eviction keeps every referenced parent alive.
    struct Key {
        Entry *                                 parent;
        std::array<std::uint32_t, BLOCK_TOKENS> tokens;

        friend bool operator==(const Key &, const Key &) = default;
    };

    struct Hash {
        std::size_t operator()(const Key & key) const noexcept;
    };

    static Key make_key(Entry * parent, Tokens tokens);

    std::uint64_t                        use_clock_ = 0;
    std::unordered_map<Key, Entry, Hash> index_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP
