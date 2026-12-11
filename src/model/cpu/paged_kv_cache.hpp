#ifndef DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP

#include <cstddef>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace duckinfer::model::cpu {

using KVPageId = std::size_t;

struct KVRows {
    std::span<const float> keys;
    std::span<const float> values;
};

class KVPagePool {
  public:
    KVPagePool(std::size_t layer_count, std::size_t row_width, std::size_t page_tokens, std::size_t max_pages);

    std::size_t layer_count() const { return layer_count_; }

    std::size_t row_width() const { return row_width_; }

    std::size_t page_tokens() const { return page_tokens_; }

    std::size_t page_bytes() const { return page_floats_ * sizeof(float); }

    std::size_t leased_pages() const;
    std::size_t allocated_pages() const;

  private:
    friend class PagedKVCache;

    void             acquire(std::span<KVPageId> ids);
    void             release(std::span<const KVPageId> ids) noexcept;
    std::span<float> layer_storage(KVPageId id, std::size_t layer);

    std::size_t                           layer_count_;
    std::size_t                           row_width_;
    std::size_t                           page_tokens_;
    std::size_t                           page_floats_;
    std::vector<std::unique_ptr<float[]>> pages_;
    std::vector<KVPageId>                 free_pages_;
    std::size_t                           free_page_count_ = 0;
    std::size_t                           allocated_pages_ = 0;
    mutable std::mutex                    mutex_;
};

// One request owns the table and all of its leases. Access a request from one thread at a time.
class PagedKVCache {
  public:
    explicit PagedKVCache(std::shared_ptr<KVPagePool> pool);
    ~PagedKVCache();

    PagedKVCache(const PagedKVCache &)             = delete;
    PagedKVCache & operator=(const PagedKVCache &) = delete;
    PagedKVCache(PagedKVCache &&)                  = delete;
    PagedKVCache & operator=(PagedKVCache &&)      = delete;

    // Reserve the entire new extent before any layer appends. A failed reservation leaves the table unchanged.
    void reserve(std::size_t total_token_count);
    void append(std::size_t            layer,
                std::size_t            start_position,
                std::span<const float> keys,
                std::span<const float> values);
    void truncate(std::size_t token_count) noexcept;

    // Return only written rows, clipped to a single physical page. The spans borrow the leased page.
    KVRows      read(std::size_t layer, std::size_t start_position, std::size_t max_tokens) const;
    std::size_t token_count(std::size_t layer) const;

    std::size_t row_width() const { return pool_->row_width(); }

    // Reacquire this view after any reservation or truncation.
    std::span<const KVPageId> block_table() const { return block_table_; }

  private:
    std::size_t pages_for(std::size_t tokens) const noexcept;

    std::shared_ptr<KVPagePool> pool_;
    std::vector<KVPageId>       block_table_;
    std::vector<std::size_t>    layer_token_counts_;
};

}  // namespace duckinfer::model::cpu

#endif  // DUCKINFER_MODEL_CPU_PAGED_KV_CACHE_HPP
