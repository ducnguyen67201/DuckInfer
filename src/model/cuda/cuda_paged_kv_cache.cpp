#include "model/cuda/cuda_paged_kv_cache.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace duckinfer::model::cuda {
namespace {

std::size_t pages_for(std::size_t tokens) noexcept {
    constexpr auto PAGE_TOKENS = CudaKVPagePool::PAGE_TOKENS;
    return (tokens / PAGE_TOKENS) + static_cast<std::size_t>(tokens % PAGE_TOKENS != 0);
}

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("CUDA working KV size exceeds the addressable range");
    }
    return left * right;
}

std::size_t expanded_capacity(std::size_t previous, std::size_t required, std::size_t limit) {
    return std::max(required, previous + std::min(previous, limit - previous));
}

void check_cuda(cudaError_t status, const char * action) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
    }
}

struct DeviceMemoryDeleter {
    int device;

    void operator()(void * memory) const noexcept {
        int current = 0;
        if (cudaGetDevice(&current) != cudaSuccess || (current != device && cudaSetDevice(device) != cudaSuccess)) {
            return;
        }
        static_cast<void>(cudaFree(memory));
        if (current != device) {
            static_cast<void>(cudaSetDevice(current));
        }
    }
};

using DeviceAllocation = std::unique_ptr<void, DeviceMemoryDeleter>;

class CudaKVAllocationError final : public std::bad_alloc {
  public:
    const char * what() const noexcept override { return "Allocate CUDA working KV memory: out of memory"; }
};

DeviceAllocation allocate(int device, std::size_t bytes) {
    int current = 0;
    check_cuda(cudaGetDevice(&current), "Query CUDA KV allocation device");
    if (current != device) {
        throw std::logic_error("CUDA working KV allocation requires the pool's current device");
    }

    void *     memory = nullptr;
    const auto status = cudaMalloc(&memory, bytes);
    if (status == cudaErrorMemoryAllocation) {
        const auto last_error = cudaGetLastError();
        if (last_error != cudaErrorMemoryAllocation) {
            check_cuda(last_error, "Get CUDA KV allocation error");
        }
        throw CudaKVAllocationError{};
    }
    check_cuda(status, "Allocate CUDA working KV memory");
    return DeviceAllocation(memory, { device });
}

}  // namespace

struct CudaKVDeviceTable {
    explicit CudaKVDeviceTable(int device) : device_bases(nullptr, { device }) {}

    void upload(cudaStream_t stream, std::span<const CudaKVPagePool::Page> pages, std::size_t max_pages, int device) {
        if (uploaded_pages == pages.size()) {
            return;
        }
        if (capacity < pages.size()) {
            const auto new_capacity = expanded_capacity(capacity, pages.size(), max_pages);
            device_bases            = allocate(device, checked_product(new_capacity, sizeof(float *)));
            capacity                = new_capacity;
            uploaded_pages          = 0;
        }

        host_bases.resize(pages.size());
        for (std::size_t logical_page = uploaded_pages; logical_page < pages.size(); ++logical_page) {
            host_bases[logical_page] = pages[logical_page].base;
        }
        const auto count = pages.size() - uploaded_pages;
        check_cuda(cudaMemcpyAsync(bases() + uploaded_pages, host_bases.data() + uploaded_pages,
                                   checked_product(count, sizeof(float *)), cudaMemcpyHostToDevice, stream),
                   "Upload CUDA working KV page table");
        uploaded_pages = pages.size();
    }

    float ** bases() const noexcept { return static_cast<float **>(device_bases.get()); }

    std::vector<float *>               host_bases;
    DeviceAllocation                   device_bases;
    std::size_t                        capacity       = 0;
    std::size_t                        uploaded_pages = 0;
    std::unique_ptr<CudaKVDeviceTable> next_quarantined;
};

struct CudaKVPagePool::Impl {
    void require_healthy() const {
        if (poisoned) {
            throw std::runtime_error("CUDA working KV pool is unavailable after a failed stream drain");
        }
    }

    std::size_t admission_pages(std::size_t tokens) const {
        const auto pages = pages_for(tokens);
        if (pages == 0 || pages > max_pages) {
            throw std::invalid_argument("CUDA request token budget is outside the working KV pool capacity");
        }
        return pages;
    }

    void allocate_slab() {
        const auto count     = std::min(slab_pages, max_pages - allocated_pages);
        const auto new_total = allocated_pages + count;
        if (new_total > free_pages.capacity()) {
            // Keep room to return every committed page without allocating during rollback.
            free_pages.reserve(expanded_capacity(free_pages.capacity(), new_total, max_pages));
        }

        auto         slab = allocate(device, checked_product(count, page_bytes));
        auto * const base = static_cast<float *>(slab.get());
        slabs.push_back(std::move(slab));
        for (std::size_t page = count; page != 0; --page) {
            const auto offset = page - 1;
            free_pages.push_back({ allocated_pages + offset, base + offset * (page_bytes / sizeof(float)) });
        }
        allocated_pages = new_total;
    }

    int                                device;
    std::size_t                        layer_count;
    std::size_t                        row_width;
    std::size_t                        max_pages;
    std::size_t                        slab_pages;
    std::size_t                        page_bytes;
    std::vector<DeviceAllocation>      slabs;
    std::vector<Page>                  free_pages;
    std::unique_ptr<CudaKVDeviceTable> quarantined_tables;
    std::size_t                        allocated_pages = 0;
    std::size_t                        credited_pages  = 0;
    bool                               poisoned        = false;
    mutable std::mutex                 mutex;
};

CudaKVPageCredit::CudaKVPageCredit(std::shared_ptr<CudaKVPagePool> pool, std::size_t page_count) noexcept :
    pool_(std::move(pool)),
    page_count_(page_count) {}

CudaKVPageCredit::CudaKVPageCredit(CudaKVPageCredit && other) noexcept :
    pool_(std::move(other.pool_)),
    page_count_(std::exchange(other.page_count_, 0)) {}

CudaKVPageCredit & CudaKVPageCredit::operator=(CudaKVPageCredit && other) noexcept {
    if (this != &other) {
        release();
        pool_       = std::move(other.pool_);
        page_count_ = std::exchange(other.page_count_, 0);
    }
    return *this;
}

CudaKVPageCredit::~CudaKVPageCredit() {
    release();
}

void CudaKVPageCredit::release() noexcept {
    if (pool_) {
        pool_->release_credit(page_count_);
        pool_.reset();
    }
}

CudaKVPagePool::CudaKVPagePool(int         device,
                               std::size_t layer_count,
                               std::size_t row_width,
                               std::size_t max_pages,
                               std::size_t slab_pages) :
    impl_(std::make_unique<Impl>()) {
    if (device < 0 || max_pages == 0 || slab_pages == 0) {
        throw std::invalid_argument("CUDA working KV pool requires a valid device and positive page counts");
    }
    impl_->device      = device;
    impl_->layer_count = layer_count;
    impl_->row_width   = row_width;
    impl_->max_pages   = max_pages;
    impl_->slab_pages  = slab_pages;
    impl_->page_bytes  = page_bytes(layer_count, row_width);
}

CudaKVPagePool::~CudaKVPagePool() = default;

std::size_t CudaKVPagePool::page_bytes(std::size_t layer_count, std::size_t row_width) {
    if (layer_count == 0 || row_width == 0) {
        throw std::invalid_argument("CUDA working KV page dimensions must be positive");
    }
    return checked_product(checked_product(layer_count, row_width), 2 * PAGE_TOKENS * sizeof(float));
}

bool CudaKVPagePool::can_reserve_tokens(std::size_t total_tokens) const {
    const auto            pages = impl_->admission_pages(total_tokens);
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
    return pages <= impl_->max_pages - impl_->credited_pages;
}

std::optional<CudaKVPageCredit> CudaKVPagePool::try_reserve_tokens(std::size_t total_tokens) {
    const auto            pages = impl_->admission_pages(total_tokens);
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
    if (pages > impl_->max_pages - impl_->credited_pages) {
        return std::nullopt;
    }
    auto pool = shared_from_this();
    impl_->credited_pages += pages;
    return CudaKVPageCredit(std::move(pool), pages);
}

bool CudaKVPagePool::healthy() const {
    const std::lock_guard lock(impl_->mutex);
    return !impl_->poisoned;
}

void CudaKVPagePool::require_healthy() const {
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
}

void CudaKVPagePool::release_credit(std::size_t count) noexcept {
    const std::lock_guard lock(impl_->mutex);
    impl_->credited_pages -= count;
}

void CudaKVPagePool::acquire_pages(std::span<Page> pages, bool acquire_credit) {
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
    if ((acquire_credit && pages.size() > impl_->max_pages - impl_->credited_pages) ||
        pages.size() > (impl_->max_pages - impl_->allocated_pages) + impl_->free_pages.size()) {
        throw std::length_error("CUDA working KV page pool exhausted");
    }

    std::size_t acquired = 0;
    try {
        for (auto & page : pages) {
            if (impl_->free_pages.empty()) {
                impl_->allocate_slab();
            }
            page = impl_->free_pages.back();
            impl_->free_pages.pop_back();
            ++acquired;
        }
    } catch (...) {
        for (const auto & page : pages.first(acquired)) {
            impl_->free_pages.push_back(page);
        }
        throw;
    }
    if (acquire_credit) {
        impl_->credited_pages += pages.size();
    }
}

void CudaKVPagePool::release_pages(std::span<const Page> pages, bool release_credit) noexcept {
    const std::lock_guard lock(impl_->mutex);
    for (const auto & page : pages) {
        impl_->free_pages.push_back(page);
    }
    if (release_credit) {
        impl_->credited_pages -= pages.size();
    }
}

void CudaKVPagePool::quarantine(std::unique_ptr<CudaKVDeviceTable> table) noexcept {
    const std::lock_guard lock(impl_->mutex);
    impl_->poisoned = true;
    if (table) {
        table->next_quarantined   = std::move(impl_->quarantined_tables);
        impl_->quarantined_tables = std::move(table);
    }
}

CudaPagedKVCache::CudaPagedKVCache(std::shared_ptr<CudaKVPagePool> pool) : pool_(std::move(pool)) {
    if (!pool_) {
        throw std::invalid_argument("CUDA paged KV request requires a pool");
    }
    pool_->require_healthy();
    table_ = std::make_unique<CudaKVDeviceTable>(pool_->impl_->device);
}

CudaPagedKVCache::CudaPagedKVCache(CudaKVPageCredit credit) : CudaPagedKVCache(credit.pool_) {
    credit_.emplace(std::move(credit));
}

CudaPagedKVCache::~CudaPagedKVCache() {
    rollback(0);
}

void CudaPagedKVCache::reserve(std::size_t total_tokens) {
    pool_->require_healthy();
    const auto current_pages = pages_.size();
    const auto needed_pages  = pages_for(total_tokens);
    const auto limit         = credit_ ? credit_->page_count_ : pool_->impl_->max_pages;
    if (needed_pages > limit) {
        throw std::length_error("CUDA working KV request exceeds its page limit");
    }
    if (needed_pages > current_pages) {
        pages_.resize(needed_pages);
        try {
            pool_->acquire_pages(std::span(pages_).subspan(current_pages), !credit_);
        } catch (...) {
            pages_.resize(current_pages);
            throw;
        }
    }
    reserved_tokens_ = std::max(reserved_tokens_, total_tokens);
}

void CudaPagedKVCache::upload(cudaStream_t stream) {
    pool_->require_healthy();
    table_->upload(stream, pages_, pool_->impl_->max_pages, pool_->impl_->device);
}

float * const * CudaPagedKVCache::device_page_bases() const noexcept {
    return table_ ? table_->bases() : nullptr;
}

CudaKVRows CudaPagedKVCache::rows(std::size_t layer, std::size_t start, std::size_t max_tokens) const {
    pool_->require_healthy();
    const auto & pool = *pool_->impl_;
    if (layer >= pool.layer_count || start >= reserved_tokens_) {
        throw std::out_of_range("CUDA working KV copy is outside the reserved rows");
    }

    constexpr auto PAGE_TOKENS = CudaKVPagePool::PAGE_TOKENS;
    const auto     slot        = start % PAGE_TOKENS;
    const auto     side_width  = PAGE_TOKENS * pool.row_width;
    const auto     layer_start = (layer * 2 * side_width) + slot * pool.row_width;
    auto * const   keys        = pages_[start / PAGE_TOKENS].base + layer_start;
    const auto     count       = std::min({ max_tokens, reserved_tokens_ - start, PAGE_TOKENS - slot });
    return { keys, keys + side_width, count };
}

void CudaPagedKVCache::rollback(std::size_t committed_tokens) noexcept {
    if (poisoned_) {
        return;
    }
    const auto keep_pages = pages_for(committed_tokens);
    if (keep_pages < pages_.size()) {
        pool_->release_pages(std::span(pages_).subspan(keep_pages), !credit_);
        pages_.resize(keep_pages);
    }
    reserved_tokens_       = std::min(reserved_tokens_, committed_tokens);
    table_->uploaded_pages = std::min(table_->uploaded_pages, keep_pages);
}

void CudaPagedKVCache::poison() noexcept {
    poisoned_ = true;
    pool_->quarantine(std::move(table_));
}

}  // namespace duckinfer::model::cuda
