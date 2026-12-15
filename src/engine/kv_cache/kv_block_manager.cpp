#include "engine/kv_cache/kv_block_manager.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace duckinfer {
namespace {

std::atomic<std::uint64_t> next_epoch{ 1 };

}  // namespace

KVPageStore::KVPageStore(std::size_t      page_tokens,
                         std::size_t      max_pages,
                         std::size_t      page_bytes,
                         std::string_view device) :
    page_tokens_(page_tokens),
    max_pages_(max_pages),
    page_bytes_(page_bytes),
    device_(device) {
    if (page_tokens == 0 || max_pages == 0 || page_bytes == 0) {
        throw std::invalid_argument("Working KV dimensions and capacity must be positive");
    }
}

struct KVBlockTable {
    // Zero means a standalone request that pays on growth.
    std::size_t                credits = 0;
    std::vector<KVBlockHandle> blocks;
    bool                       quarantined = false;
};

struct KVBlockState {
    explicit KVBlockState(std::unique_ptr<KVPageStore> pages) :
        store(std::move(pages)),
        generations(store->max_pages()),
        free_ids(store->max_pages()) {
        // The free suffix starts at leased_pages. Rollback only writes into existing slots.
        std::iota(free_ids.begin(), free_ids.end(), std::size_t{ 0 });
    }

    std::size_t pages_for(std::size_t tokens) const noexcept {
        const auto width = store->page_tokens();
        return (tokens / width) + static_cast<std::size_t>(tokens % width != 0);
    }

    void require_healthy() const {
        if (poisoned || !store->healthy()) {
            throw std::runtime_error("Working KV unavailable after a failed device drain");
        }
    }

    void release_tail(KVBlockTable & table, std::size_t keep) noexcept {
        while (table.blocks.size() > keep) {
            const auto block = table.blocks.back();
            store->unbind(block);
            free_ids[--leased_pages] = block.id;
            table.blocks.pop_back();
            if (table.credits == 0) {
                --credited_pages;
            }
        }
    }

    std::unique_ptr<KVPageStore>                           store;
    const std::uint64_t                                    epoch = next_epoch.fetch_add(1, std::memory_order_relaxed);
    std::vector<std::uint64_t>                             generations;
    std::vector<std::size_t>                               free_ids;
    std::size_t                                            leased_pages = 0;
    std::unordered_map<const KVBlockLease *, KVBlockTable> tables;
    std::size_t                                            credited_pages = 0;
    bool                                                   poisoned       = false;
    std::mutex                                             mutex;
};

KVBlockManager::KVBlockManager(std::unique_ptr<KVPageStore> store) {
    if (!store) {
        throw std::invalid_argument("Working KV requires a page store");
    }
    state_ = std::make_shared<KVBlockState>(std::move(store));
}

KVBlockManager::Admission KVBlockManager::reserve(std::size_t token_capacity) const {
    const auto count = state_->pages_for(token_capacity);
    const auto limit = state_->store->max_pages();
    if (count == 0 || count > limit) {
        return Reject{
            "Request needs " + std::to_string(count) + " " + std::string(state_->store->device_name()) +
                " working KV pages, but the pool holds " + std::to_string(limit),
        };
    }

    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (count > limit - state_->credited_pages) {
        return Wait{};
    }
    return Ready{ std::unique_ptr<KVBlockLease>(new KVBlockLease(state_, count)) };
}

std::unique_ptr<KVBlockLease> KVBlockManager::require(std::size_t token_capacity) const {
    auto result = reserve(token_capacity);
    if (auto * ready = std::get_if<Ready>(&result)) {
        return std::move(ready->lease);
    }
    if (const auto * rejected = std::get_if<Reject>(&result)) {
        throw std::invalid_argument(rejected->reason);
    }
    throw KVCapacityBusy("Other requests hold the required working KV pages");
}

std::unique_ptr<KVBlockLease> KVBlockManager::direct() const {
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    return std::unique_ptr<KVBlockLease>(new KVBlockLease(state_, 0));
}

KVBlockUsage KVBlockManager::usage() const {
    const std::lock_guard lock(state_->mutex);
    const auto &          store = *state_->store;
    return { store.page_bytes(), store.max_pages(), store.allocated_pages(), state_->leased_pages,
             state_->credited_pages };
}

// Called under the manager lock. Register the table before charging any credits.
KVBlockLease::KVBlockLease(std::shared_ptr<KVBlockState> state, std::size_t credits) :
    state_(std::move(state)),
    table_(state_->tables.try_emplace(this).first->second) {
    table_.credits = credits;
    state_->credited_pages += credits;
}

KVBlockLease::~KVBlockLease() {
    const std::lock_guard lock(state_->mutex);
    if (!table_.quarantined) {
        state_->release_tail(table_, 0);
        state_->credited_pages -= table_.credits;
    }
    state_->tables.erase(this);
}

KVPageStore & KVBlockLease::store() const noexcept {
    return *state_->store;
}

std::span<const KVBlockHandle> KVBlockLease::block_table() const noexcept {
    return table_.blocks;
}

void KVBlockLease::reserve(std::size_t total_tokens) {
    const auto            needed = state_->pages_for(total_tokens);
    auto &                blocks = table_.blocks;
    const auto            before = blocks.size();
    const std::lock_guard lock(state_->mutex);
    state_->require_healthy();
    if (needed <= before) {
        return;
    }
    if (table_.credits != 0) {
        if (needed > table_.credits) {
            throw std::length_error("Request exceeded its working KV page credits");
        }
    } else if (needed - before > store().max_pages() - state_->credited_pages) {
        throw std::length_error("Working KV page pool exhausted");
    }

    // Grow before binding. The vector cannot throw while publishing each new handle.
    if (blocks.capacity() < needed) {
        const auto limit = table_.credits != 0 ? table_.credits : store().max_pages();
        blocks.reserve(std::max(needed, before + std::min(before, limit - before)));
    }
    try {
        while (blocks.size() < needed) {
            const auto id         = state_->free_ids[state_->leased_pages];
            auto &     generation = state_->generations[id];
            if (generation == std::numeric_limits<std::uint64_t>::max()) {
                throw std::overflow_error("Working KV block generation exhausted");
            }
            const KVBlockHandle block{ id, ++generation, state_->epoch };
            store().bind(block);
            ++state_->leased_pages;
            blocks.push_back(block);
            if (table_.credits == 0) {
                ++state_->credited_pages;
            }
        }
    } catch (...) {
        state_->release_tail(table_, before);
        throw;
    }
}

void KVBlockLease::truncate(std::size_t committed_tokens) noexcept {
    const std::lock_guard lock(state_->mutex);
    if (!table_.quarantined) {
        state_->release_tail(table_, state_->pages_for(committed_tokens));
    }
}

void KVBlockLease::poison() noexcept {
    const std::lock_guard lock(state_->mutex);
    state_->poisoned   = true;
    table_.quarantined = true;
}

}  // namespace duckinfer
