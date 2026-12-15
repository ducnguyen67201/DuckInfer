#ifndef DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

namespace duckinfer::model::cuda {

struct CudaKVDeviceTable;

// The manager owns block IDs and credits. Each ID selects a stable offset in a lazily allocated device slab.
class CudaPageStore final : public KVPageStore {
  public:
    static constexpr std::size_t PAGE_TOKENS = 16;

    CudaPageStore(int         device,
                  std::size_t layer_count,
                  std::size_t row_width,
                  std::size_t max_pages,
                  std::size_t slab_pages = 16);
    ~CudaPageStore() override;

    static std::size_t bytes_per_page(std::size_t layer_count, std::size_t row_width);

    void        bind(KVBlockHandle block) override;
    void        unbind(KVBlockHandle block) noexcept override;
    std::size_t allocated_pages() const noexcept override;
    bool        healthy() const noexcept override;

  private:
    friend class CudaPagedKVCache;
    friend struct CudaKVDeviceTable;

    struct Impl;

    float * page_base(KVBlockHandle block) const;
    void    quarantine(std::unique_ptr<CudaKVDeviceTable> table) noexcept;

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
    CudaPagedKVCache(std::unique_ptr<KVBlockLease> blocks, int device, std::size_t layer_count, std::size_t row_width);
    ~CudaPagedKVCache();

    CudaPagedKVCache(const CudaPagedKVCache &)             = delete;
    CudaPagedKVCache & operator=(const CudaPagedKVCache &) = delete;
    CudaPagedKVCache(CudaPagedKVCache &&)                  = delete;
    CudaPagedKVCache & operator=(CudaPagedKVCache &&)      = delete;

    // Reserve before submitting stream work. The decoder has selected the store's device.
    void reserve(std::size_t total_tokens);
    // Uploads the new entries on the request stream. The cache retains their host storage until the caller drains it.
    void upload(cudaStream_t stream);

    float * const * device_page_bases() const noexcept;

    bool healthy() const noexcept { return store_.healthy(); }

    // Borrow one page's reserved rows for a device-to-device copy. The caller checks the committed range for reads.
    CudaKVRows rows(std::size_t layer, std::size_t start, std::size_t max_tokens = CudaPageStore::PAGE_TOKENS) const;

    void rollback(std::size_t committed_tokens) noexcept;
    // If stream completion is uncertain, none of its storage is safe to lease to a new request.
    void poison() noexcept;

  private:
    std::unique_ptr<KVBlockLease>      blocks_;
    CudaPageStore &                    store_;
    std::unique_ptr<CudaKVDeviceTable> table_;
    std::size_t                        reserved_tokens_ = 0;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
