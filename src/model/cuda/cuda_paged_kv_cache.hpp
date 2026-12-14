#ifndef DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace duckinfer::model::cuda {

class CudaKVPagePool;
struct CudaKVDeviceTable;

// An admission credit reserves capacity without allocating GPU pages.
class CudaKVPageCredit {
  public:
    ~CudaKVPageCredit();

    CudaKVPageCredit(CudaKVPageCredit && other) noexcept;
    CudaKVPageCredit & operator=(CudaKVPageCredit && other) noexcept;
    CudaKVPageCredit(const CudaKVPageCredit &)             = delete;
    CudaKVPageCredit & operator=(const CudaKVPageCredit &) = delete;

  private:
    friend class CudaKVPagePool;
    friend class CudaPagedKVCache;

    CudaKVPageCredit(std::shared_ptr<CudaKVPagePool> pool, std::size_t page_count) noexcept;
    void release() noexcept;

    std::shared_ptr<CudaKVPagePool> pool_;
    std::size_t                     page_count_;
};

class CudaKVPagePool : public std::enable_shared_from_this<CudaKVPagePool> {
  public:
    static constexpr std::size_t PAGE_TOKENS = 16;

    CudaKVPagePool(int         device,
                   std::size_t layer_count,
                   std::size_t row_width,
                   std::size_t max_pages,
                   std::size_t slab_pages = 16);
    ~CudaKVPagePool();

    static std::size_t page_bytes(std::size_t layer_count, std::size_t row_width);

    // Oversized requests throw. Temporary contention is reported as false or nullopt.
    bool                            can_reserve_tokens(std::size_t total_tokens) const;
    std::optional<CudaKVPageCredit> try_reserve_tokens(std::size_t total_tokens);
    bool                            healthy() const;

  private:
    friend class CudaKVPageCredit;
    friend class CudaPagedKVCache;
    friend struct CudaKVDeviceTable;

    struct Page {
        std::size_t id;
        float *     base;
    };

    struct Impl;

    void require_healthy() const;
    void release_credit(std::size_t count) noexcept;
    void acquire_pages(std::span<Page> pages, bool acquire_credit);
    void release_pages(std::span<const Page> pages, bool release_credit) noexcept;
    void quarantine(std::unique_ptr<CudaKVDeviceTable> table) noexcept;

    std::unique_ptr<Impl> impl_;
};

struct CudaKVRows {
    float *     keys;
    float *     values;
    std::size_t token_count;
};

// A CUDA request uses one cache and one stream at a time. A successful drain must precede rollback and destruction.
class CudaPagedKVCache {
  public:
    explicit CudaPagedKVCache(std::shared_ptr<CudaKVPagePool> pool);
    explicit CudaPagedKVCache(CudaKVPageCredit credit);
    ~CudaPagedKVCache();

    CudaPagedKVCache(const CudaPagedKVCache &)             = delete;
    CudaPagedKVCache & operator=(const CudaPagedKVCache &) = delete;
    CudaPagedKVCache(CudaPagedKVCache &&)                  = delete;
    CudaPagedKVCache & operator=(CudaPagedKVCache &&)      = delete;

    // Reserve before submitting stream work. The decoder has selected the pool's device.
    void reserve(std::size_t total_tokens);
    // Uploads the new entries on the request stream. The cache retains their host storage until the caller drains it.
    void upload(cudaStream_t stream);

    float * const * device_page_bases() const noexcept;

    std::size_t leased_page_count() const noexcept { return pages_.size(); }

    bool healthy() const { return pool_->healthy(); }

    // Borrow one page's reserved rows for a device-to-device copy. The caller checks the committed range for reads.
    CudaKVRows rows(std::size_t layer, std::size_t start, std::size_t max_tokens = CudaKVPagePool::PAGE_TOKENS) const;

    void rollback(std::size_t committed_tokens) noexcept;
    // If stream completion is uncertain, none of its storage is safe to lease to a new request.
    void poison() noexcept;

  private:
    std::shared_ptr<CudaKVPagePool>    pool_;
    std::optional<CudaKVPageCredit>    credit_;
    std::vector<CudaKVPagePool::Page>  pages_;
    std::unique_ptr<CudaKVDeviceTable> table_;
    std::size_t                        reserved_tokens_ = 0;
    bool                               poisoned_        = false;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
