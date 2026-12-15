#ifndef DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP
#define DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP

#include "model/cacheable_decoder_request.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace duckinfer {

// Owns retained KV for one prepared decoder in the serial engine. Request
// working memory is outside this budget.
class PrefixCache {
  public:
    static constexpr std::size_t BLOCK_TOKENS = 16;
    using CopyBlock                           = std::function<std::unique_ptr<const model::KVCacheBlock>(std::size_t)>;

    struct MemoryUsage {
        std::size_t resident_blocks;
        std::size_t resident_bytes;
        std::size_t budget_bytes;
    };

    struct BlockHandle {
        std::size_t   block_id;
        std::uint64_t generation;

        friend bool operator==(const BlockHandle &, const BlockHandle &) = default;
    };

    struct PinnedBlock {
        BlockHandle                                handle;
        std::shared_ptr<const model::KVCacheBlock> block;
    };

    class PrefixLease {
      public:
        PrefixLease()                                    = default;
        PrefixLease(PrefixLease &&) noexcept             = default;
        PrefixLease & operator=(PrefixLease &&) noexcept = default;
        PrefixLease(const PrefixLease &)                 = delete;
        PrefixLease & operator=(const PrefixLease &)     = delete;

        std::size_t                  token_count() const;
        std::span<const PinnedBlock> blocks() const;

      private:
        friend class PrefixCache;
        std::vector<PinnedBlock> blocks_;
    };

    explicit PrefixCache(std::size_t max_resident_bytes);
    PrefixCache(const PrefixCache &)             = delete;
    PrefixCache & operator=(const PrefixCache &) = delete;

    bool enabled() const noexcept { return max_resident_bytes_ != 0; }

    PrefixLease acquire_prefix(std::span<const std::uint32_t> prompt, std::size_t max_reuse_tokens);
    // After successful prefill, copy missing complete blocks at their start positions.
    void        publish_prefill(std::span<const std::uint32_t> prompt, const CopyBlock & copy_block);

    MemoryUsage memory_usage() const;

  private:
    struct PrefixKey {
        std::optional<BlockHandle>              parent;
        std::array<std::uint32_t, BLOCK_TOKENS> tokens;

        friend bool operator==(const PrefixKey &, const PrefixKey &) = default;
    };

    struct PrefixHash {
        std::size_t operator()(const PrefixKey & key) const noexcept;
    };

    struct Slot {
        std::uint64_t                              generation = 0;
        PrefixKey                                  key{};
        std::shared_ptr<const model::KVCacheBlock> block;
        std::size_t                                bytes    = 0;
        std::size_t                                children = 0;
        std::uint64_t                              last_use = 0;
    };

    static PrefixKey           make_key(std::optional<BlockHandle> parent, std::span<const std::uint32_t> tokens);
    Slot *                     resolve(BlockHandle handle);
    std::optional<PinnedBlock> find(const PrefixKey & key);
    std::optional<PinnedBlock> insert(const PrefixKey & key, std::unique_ptr<const model::KVCacheBlock> block);
    bool                       evict_leaf();
    std::size_t                vacant_slot();

    std::size_t                                            max_resident_bytes_;
    std::size_t                                            resident_bytes_ = 0;
    std::uint64_t                                          use_clock_      = 0;
    std::vector<Slot>                                      slots_;
    std::unordered_map<PrefixKey, BlockHandle, PrefixHash> prefix_index_;
};

}  // namespace duckinfer

#endif  // DUCKINFER_ENGINE_KV_CACHE_PREFIX_CACHE_HPP
