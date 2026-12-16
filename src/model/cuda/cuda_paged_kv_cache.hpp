#ifndef DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
#define DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP

#include "engine/kv_cache/kv_block_manager.hpp"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>

namespace duckinfer::model::cuda {

// Select the CUDA device while preparing or using pages, then restore the caller's device.
class DeviceScope {
  public:
    explicit DeviceScope(int device);
    ~DeviceScope();
    DeviceScope(const DeviceScope &)             = delete;
    DeviceScope & operator=(const DeviceScope &) = delete;

  private:
    int  previous_ = 0;
    bool changed_  = false;
};

// One request's page addresses in logical token order, with host and device copies.
struct CudaKVDeviceTable;

// The manager owns block IDs and credits. The store allocates groups of pages in VRAM on demand.
// Each block ID selects a stable offset within one such group, called a slab.
class CudaPageStore final : public KVPageStore {
  public:
    static constexpr std::size_t PAGE_TOKENS = 16;

    CudaPageStore(
        int         device,
        std::size_t layer_count,
        std::size_t row_width,
        std::size_t max_pages,
        std::size_t slab_pages = 16
    );
    ~CudaPageStore() override;

    static std::size_t bytes_per_page(std::size_t layer_count, std::size_t row_width);

    // Unbinding clears the handle from its slot while the slab stays allocated.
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

// One request owns the lease and address table. Use one stream at a time and wait for
// its work to finish before rolling back or releasing pages.
class CudaPagedKVCache {
  public:
    CudaPagedKVCache(
        std::unique_ptr<KVBlockLease> blocks,
        int                           device,
        std::size_t                   layer_count,
        std::size_t                   row_width
    );
    ~CudaPagedKVCache();

    CudaPagedKVCache(const CudaPagedKVCache &)             = delete;
    CudaPagedKVCache & operator=(const CudaPagedKVCache &) = delete;
    CudaPagedKVCache(CudaPagedKVCache &&)                  = delete;
    CudaPagedKVCache & operator=(CudaPagedKVCache &&)      = delete;

    bool permits_append(std::size_t position, std::size_t count) const noexcept {
        return blocks_->permits_append(position, count);
    }

    // Reserve before submitting stream work.
    void reserve(std::size_t total_tokens);

    // The first upload includes prefix pages. Keep the host table alive until the stream drains.
    void upload(cudaStream_t stream);

    // Kernels borrow the device table. A later upload can replace it as the request grows.
    float * const * device_page_bases() const noexcept;

    bool healthy() const noexcept { return store_.healthy(); }

    std::size_t shared_tokens() const noexcept { return blocks_->shared_tokens(); }

    void rollback(std::size_t committed_tokens) noexcept;

    // If the stream cannot drain, quarantine the table and stop the pool from reusing pages.
    void poison() noexcept;

  private:
    std::unique_ptr<KVBlockLease>      blocks_;
    CudaPageStore &                    store_;
    std::unique_ptr<CudaKVDeviceTable> table_;
};

}  // namespace duckinfer::model::cuda

#endif  // DUCKINFER_MODEL_CUDA_CUDA_PAGED_KV_CACHE_HPP
