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

// An exact index within one KVBlockManager. Its caller holds the manager lock.
// Only the page store owns KV bytes. Each entry retains one complete page.
class PrefixCache {
  public:
    static constexpr std::size_t BLOCK_TOKENS = 16;
    using Tokens                              = std::span<const std::uint32_t, BLOCK_TOKENS>;

    struct Entry {
        KVBlockHandle block;
        std::size_t   children = 0;
        std::uint64_t last_use = 0;
    };

    PrefixCache()                                = default;
    PrefixCache(const PrefixCache &)             = delete;
    PrefixCache & operator=(const PrefixCache &) = delete;

    std::size_t size() const noexcept { return index_.size(); }

    Entry *                      find(Entry * parent, Tokens tokens);
    Entry *                      insert(Entry * parent, Tokens tokens, KVBlockHandle block);
    std::optional<KVBlockHandle> evict_leaf(const std::function<bool(KVBlockHandle)> & idle);

  private:
    // Map entries have stable addresses across rehashes. Only leaves can be
    // removed, so a parent lives at least as long as every key referring to it.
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
