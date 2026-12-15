#include "model/cuda/cuda_paged_kv_cache.hpp"

#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace duckinfer::model::cuda {
namespace {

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
        throw std::logic_error("CUDA working KV allocation requires the store's current device");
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

CudaPageStore & cuda_store(const std::unique_ptr<KVBlockLease> & blocks) {
    auto * store = blocks ? dynamic_cast<CudaPageStore *>(&blocks->store()) : nullptr;
    if (store == nullptr) {
        throw std::invalid_argument("CUDA paged KV request requires a CUDA block lease");
    }
    return *store;
}

}  // namespace

struct CudaPageStore::Impl {
    struct Slab {
        DeviceAllocation                          memory;
        std::vector<std::optional<KVBlockHandle>> bindings;
    };

    void require_healthy() const {
        if (poisoned) {
            throw std::runtime_error("CUDA working KV pool is unavailable after a failed stream drain");
        }
    }

    std::optional<KVBlockHandle> & binding(std::size_t id) { return slabs[id / slab_pages].bindings[id % slab_pages]; }

    int                                device;
    std::size_t                        layer_count;
    std::size_t                        row_width;
    std::size_t                        slab_pages;
    std::vector<Slab>                  slabs;
    std::unique_ptr<CudaKVDeviceTable> quarantined_tables;
    std::size_t                        allocated_pages = 0;
    bool                               poisoned        = false;
    // A worker can resolve addresses while a different request grows the slab vector.
    std::mutex                         mutex;
};

struct CudaKVDeviceTable {
    explicit CudaKVDeviceTable(int device) : device_bases(nullptr, { device }) {}

    void upload(cudaStream_t stream, std::span<const KVBlockHandle> pages, const CudaPageStore & store) {
        if (uploaded_pages >= pages.size()) {
            uploaded_pages = pages.size();
            return;
        }
        if (capacity < pages.size()) {
            const auto new_capacity = expanded_capacity(capacity, pages.size(), store.max_pages());
            device_bases            = allocate(store.impl_->device, checked_product(new_capacity, sizeof(float *)));
            capacity                = new_capacity;
            uploaded_pages          = 0;
        }

        host_bases.resize(pages.size());
        for (std::size_t logical_page = uploaded_pages; logical_page < pages.size(); ++logical_page) {
            host_bases[logical_page] = store.page_base(pages[logical_page]);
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

CudaPageStore::CudaPageStore(int         device,
                             std::size_t layer_count,
                             std::size_t row_width,
                             std::size_t max_pages,
                             std::size_t slab_pages) :
    KVPageStore(PAGE_TOKENS, max_pages, bytes_per_page(layer_count, row_width), "CUDA"),
    impl_(std::make_unique<Impl>()) {
    if (device < 0 || slab_pages == 0) {
        throw std::invalid_argument("CUDA working KV requires a valid device and positive slab size");
    }
    impl_->device      = device;
    impl_->layer_count = layer_count;
    impl_->row_width   = row_width;
    impl_->slab_pages  = slab_pages;
}

CudaPageStore::~CudaPageStore() = default;

std::size_t CudaPageStore::bytes_per_page(std::size_t layer_count, std::size_t row_width) {
    if (layer_count == 0 || row_width == 0) {
        throw std::invalid_argument("CUDA working KV page dimensions must be positive");
    }
    return checked_product(checked_product(layer_count, row_width), 2 * PAGE_TOKENS * sizeof(float));
}

void CudaPageStore::bind(KVBlockHandle block) {
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
    if (block.id >= max_pages()) {
        throw std::out_of_range("CUDA working KV block exceeds the store capacity");
    }
    while (block.id >= impl_->allocated_pages) {
        const auto count  = std::min(impl_->slab_pages, max_pages() - impl_->allocated_pages);
        auto       memory = allocate(impl_->device, checked_product(count, page_bytes()));
        impl_->slabs.push_back({ std::move(memory), std::vector<std::optional<KVBlockHandle>>(count) });
        impl_->allocated_pages += count;
    }
    auto & binding = impl_->binding(block.id);
    if (binding) {
        throw std::logic_error("CUDA working KV page is already bound");
    }
    binding = block;
}

void CudaPageStore::unbind(KVBlockHandle block) noexcept {
    const std::lock_guard lock(impl_->mutex);
    if (block.id < impl_->allocated_pages && impl_->binding(block.id) == block) {
        impl_->binding(block.id).reset();
    }
}

std::size_t CudaPageStore::allocated_pages() const noexcept {
    const std::lock_guard lock(impl_->mutex);
    return impl_->allocated_pages;
}

bool CudaPageStore::healthy() const noexcept {
    const std::lock_guard lock(impl_->mutex);
    return !impl_->poisoned;
}

float * CudaPageStore::page_base(KVBlockHandle block) const {
    const std::lock_guard lock(impl_->mutex);
    impl_->require_healthy();
    if (block.id >= impl_->allocated_pages || impl_->binding(block.id) != block) {
        throw std::logic_error("Stale CUDA working KV block handle");
    }
    const auto & slab   = impl_->slabs[block.id / impl_->slab_pages];
    const auto   offset = (block.id % impl_->slab_pages) * (page_bytes() / sizeof(float));
    return static_cast<float *>(slab.memory.get()) + offset;
}

void CudaPageStore::quarantine(std::unique_ptr<CudaKVDeviceTable> table) noexcept {
    const std::lock_guard lock(impl_->mutex);
    impl_->poisoned = true;
    if (table) {
        table->next_quarantined   = std::move(impl_->quarantined_tables);
        impl_->quarantined_tables = std::move(table);
    }
}

CudaPagedKVCache::CudaPagedKVCache(std::unique_ptr<KVBlockLease> blocks,
                                   int                           device,
                                   std::size_t                   layer_count,
                                   std::size_t                   row_width) :
    blocks_(std::move(blocks)),
    store_(cuda_store(blocks_)) {
    if (store_.impl_->device != device || store_.impl_->layer_count != layer_count ||
        store_.impl_->row_width != row_width) {
        throw std::invalid_argument("Working KV lease does not match the CUDA device or decoder layout");
    }
    table_ = std::make_unique<CudaKVDeviceTable>(device);
}

CudaPagedKVCache::~CudaPagedKVCache() = default;

void CudaPagedKVCache::reserve(std::size_t total_tokens) {
    blocks_->reserve(total_tokens);
    reserved_tokens_ = std::max(reserved_tokens_, total_tokens);
}

void CudaPagedKVCache::upload(cudaStream_t stream) {
    if (!healthy()) {
        throw std::runtime_error("Cannot upload CUDA working KV after a failed stream drain");
    }
    table_->upload(stream, blocks_->block_table(), store_);
}

float * const * CudaPagedKVCache::device_page_bases() const noexcept {
    return table_ ? table_->bases() : nullptr;
}

CudaKVRows CudaPagedKVCache::rows(std::size_t layer, std::size_t start, std::size_t max_tokens) const {
    constexpr auto PAGE_TOKENS = CudaPageStore::PAGE_TOKENS;
    const auto &   layout      = *store_.impl_;
    const auto     blocks      = blocks_->block_table();
    const auto     index       = start / PAGE_TOKENS;
    if (layer >= layout.layer_count || start >= reserved_tokens_ || index >= blocks.size()) {
        throw std::out_of_range("CUDA working KV copy is outside the reserved rows");
    }

    const auto   slot        = start % PAGE_TOKENS;
    const auto   side_width  = PAGE_TOKENS * layout.row_width;
    const auto   layer_start = (layer * 2 * side_width) + slot * layout.row_width;
    auto * const keys        = store_.page_base(blocks[index]) + layer_start;
    const auto   count       = std::min({ max_tokens, reserved_tokens_ - start, PAGE_TOKENS - slot });
    return { keys, keys + side_width, count };
}

void CudaPagedKVCache::rollback(std::size_t committed_tokens) noexcept {
    if (!table_) {
        return;
    }
    blocks_->truncate(committed_tokens);
    reserved_tokens_       = std::min(reserved_tokens_, committed_tokens);
    table_->uploaded_pages = std::min(table_->uploaded_pages, blocks_->block_table().size());
}

void CudaPagedKVCache::poison() noexcept {
    store_.quarantine(std::move(table_));
    blocks_->poison();
}

}  // namespace duckinfer::model::cuda
