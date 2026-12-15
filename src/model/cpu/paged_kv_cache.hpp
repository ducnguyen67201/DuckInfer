#ifndef DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

struct KVRows {
    std::span<const float> keys;
    std::span<const float> values;
};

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

// The lease can begin with immutable prefix pages. A single worker writes the private tail.
class PagedKVCache {
  public:
    explicit PagedKVCache(std::unique_ptr<KVBlockLease> blocks);

    PagedKVCache(const PagedKVCache &)             = delete;
    PagedKVCache & operator=(const PagedKVCache &) = delete;
    PagedKVCache(PagedKVCache &&)                  = delete;
    PagedKVCache & operator=(PagedKVCache &&)      = delete;

    // Reserve the entire new extent before any layer appends. A failed reservation leaves the table unchanged.
    void reserve(std::size_t total_token_count);
    void append(
        std::size_t            layer,
        std::size_t            start_position,
        std::span<const float> keys,
        std::span<const float> values
    );
    void truncate(std::size_t token_count) noexcept;

    // Return only written rows, clipped to a single physical page. The spans borrow the leased page.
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
