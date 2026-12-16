#ifndef DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

// Borrow matching rows of keys and values for one layer within a single CPU page.
struct KVRows {
    std::span<const float> keys;
    std::span<const float> values;
};

// Owns FP32 pages in RAM. Each page holds all layers, with keys followed by values per layer.
class CpuPageStore final : public KVPageStore {
  public:
    CpuPageStore(
        std::size_t layer_count,
        std::size_t row_width,
        std::size_t page_tokens,
        std::size_t max_pages
    );

    std::size_t layer_count() const { return layer_count_; }

    std::size_t row_width() const { return row_width_; }

    static constexpr std::size_t metadata_per_page() { return sizeof(Page); }

    // First use allocates the page. Unbinding keeps its storage available for reuse.
    void bind(KVBlockHandle block) override;
    void unbind(KVBlockHandle block) noexcept override;

    std::size_t allocated_pages() const noexcept override { return allocated_pages_; }

  private:
    friend class PagedKVCache;

    struct Page {
        std::unique_ptr<float[]>     data;
        std::optional<KVBlockHandle> binding;
    };

    std::span<float> layer_storage(KVBlockHandle block, std::size_t layer);

    std::size_t       layer_count_;
    std::size_t       row_width_;
    std::vector<Page> pages_;
    std::size_t       allocated_pages_ = 0;
};

// One request owns a lease that can begin with immutable prefix pages.
// A single worker writes the private tail and tracks the written length of each layer.
class PagedKVCache {
  public:
    explicit PagedKVCache(std::unique_ptr<KVBlockLease> blocks);

    PagedKVCache(const PagedKVCache &)             = delete;
    PagedKVCache & operator=(const PagedKVCache &) = delete;
    PagedKVCache(PagedKVCache &&)                  = delete;
    PagedKVCache & operator=(PagedKVCache &&)      = delete;

    // Reserve the total length before any layer appends. Failure leaves the table unchanged.
    void reserve(std::size_t total_token_count);

    // Append complete rows at the layer's current length, splitting them at page boundaries.
    void append(
        std::size_t            layer,
        std::size_t            start_position,
        std::span<const float> keys,
        std::span<const float> values
    );

    // Roll all layers back together while preserving shared pages.
    void truncate(std::size_t token_count) noexcept;

    // Borrow written rows up to the page boundary. The spans depend on the page lease.
    KVRows      read(std::size_t layer, std::size_t start_position, std::size_t max_tokens) const;
    std::size_t token_count(std::size_t layer) const;

    std::size_t shared_tokens() const noexcept { return blocks_->shared_tokens(); }

    std::size_t row_width() const { return store_.row_width(); }

    // Reacquire this view after any reservation or truncation.
    std::span<const KVBlockHandle> block_table() const { return blocks_->block_table(); }

  private:
    std::unique_ptr<KVBlockLease> blocks_;
    CpuPageStore &                store_;
    std::vector<std::size_t>      layer_token_counts_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP
